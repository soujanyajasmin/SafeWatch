"""
SafeWatch Phase 10 — Performance Optimization & System Reliability Test Suite
Validates:
  1. Migration 7 composite SQLite indexes on hot query paths
  2. Public liveness probe (`GET /api/health`) and authenticated diagnostics (`GET /api/diagnostics/system`)
  3. Request timing header (`X-Response-Time-Ms`) on Flask responses
  4. CameraHealthSupervisor exponential backoff, failure escalation, and recovery
  5. BackgroundTaskManager lifecycle registration, heartbeats, error tracking, and clean stop
  6. ErrorRingBuffer bounded capacity (no unbounded memory leak)
  7. Multi-object tracker & tripwire throughput latency benchmark (<5 ms/frame)
"""

from datetime import datetime, timezone
from pathlib import Path
import sqlite3
import sys
import time
import pytest

ROOT_DIR = Path(__file__).resolve().parent.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from app.flask_app import flask_app
from app.db.models import init_schema
from app.db.migrations import run_migrations
from app.db.database import execute_query
from app.api.auth import generate_auth_token
from app.api.health_monitor import (
    BackgroundTaskManager,
    CameraHealthSupervisor,
    ErrorRingBuffer,
    check_database_health,
)
from app.vision.object_tracker import MultiObjectTracker
from app.vision.tripwire import Tripwire, TripwireManager


@pytest.fixture
def isolated_p10_db(tmp_path, monkeypatch):
    db_path = str(tmp_path / "test_phase10.db")
    init_schema(db_path)
    run_migrations(db_path)

    monkeypatch.setattr("app.db.database.DB_PATH", db_path)
    monkeypatch.setattr("app.config.DB_PATH", db_path)
    monkeypatch.setattr("app.api.flask_api.DB_PATH", db_path)
    monkeypatch.setattr("app.api.health_monitor.DB_PATH", db_path)

    now = datetime.now(timezone.utc).isoformat()
    execute_query(
        "INSERT INTO users (id, username, password_hash, role, must_change_password, created_at) VALUES (1, 'Admin', 'h', 'admin', 0, ?)",
        (now,),
        db_path=db_path,
    )
    return db_path


def test_migration7_composite_indexes_present(isolated_p10_db):
    conn = sqlite3.connect(isolated_p10_db)
    try:
        indexes = {
            row[0]
            for row in conn.execute("SELECT name FROM sqlite_master WHERE type='index'")
        }
    finally:
        conn.close()

    expected = {
        "idx_events_type_ts",
        "idx_events_camera_ts",
        "idx_events_status_ts",
        "idx_alerts_status_created",
        "idx_alerts_group_status",
        "idx_audit_log_ts",
    }
    assert expected.issubset(indexes)

    db_health = check_database_health(isolated_p10_db)
    assert db_health["ok"] is True
    assert db_health["schema_version"] >= 7
    assert db_health["custom_index_count"] >= 6


def test_camera_health_supervisor_backoff_and_recovery():
    sup = CameraHealthSupervisor(base_backoff_sec=2.0, max_backoff_sec=16.0)
    t = 100.0

    # First failure -> 2s backoff, status recovering
    f1 = sup.record_failure(1, "rtsp_timeout", now=t)
    assert f1["backoff_sec"] == 2.0
    assert f1["status"] == "recovering"
    assert sup.should_retry(1, now=t + 1.0) is False
    assert sup.should_retry(1, now=t + 2.5) is True

    # Second failure -> 4s backoff
    f2 = sup.record_failure(1, "rtsp_timeout", now=t + 3.0)
    assert f2["backoff_sec"] == 4.0

    # Third failure -> 8s backoff, status degraded
    f3 = sup.record_failure(1, "rtsp_timeout", now=t + 10.0)
    assert f3["backoff_sec"] == 8.0
    assert f3["status"] == "degraded"

    # Recovery resets consecutive failures & increments total_recoveries
    rec = sup.record_success(1, now=t + 20.0)
    assert rec["status"] == "healthy"
    assert rec["consecutive_failures"] == 0
    assert rec["total_recoveries"] == 1


def test_background_task_manager_and_bounded_error_buffer():
    mgr = BackgroundTaskManager()
    mgr.register("vision_pipeline")
    mgr.heartbeat("vision_pipeline")
    mgr.record_error("retention_scheduler", "disk busy")
    mgr.mark_stopped("vision_pipeline")

    tasks = {t["name"]: t for t in mgr.list_tasks()}
    assert tasks["vision_pipeline"]["status"] == "stopped"
    assert tasks["retention_scheduler"]["status"] == "degraded"
    assert tasks["retention_scheduler"]["failure_count"] == 1

    buf = ErrorRingBuffer(max_entries=5)
    for i in range(12):
        buf.record("test", f"err-{i}")
    recent = buf.list_recent(limit=10)
    assert len(recent) == 5
    assert recent[0]["message"] == "err-11"


def test_health_diagnostics_and_timing_header_api(isolated_p10_db):
    admin_tok = generate_auth_token(user_id=1, role="admin", username="Admin")
    headers = {"Authorization": f"Bearer {admin_tok}"}

    flask_app.config["TESTING"] = True
    with flask_app.test_client() as client:
        # Public health probe works without auth
        r_health = client.get("/api/health")
        assert r_health.status_code == 200
        assert "X-Response-Time-Ms" in r_health.headers
        hdata = r_health.get_json()
        assert hdata["status"] == "ok"
        assert hdata["db_ok"] is True
        assert hdata["schema_version"] >= 7

        # Detailed diagnostics requires auth
        assert client.get("/api/diagnostics/system").status_code == 401

        r_diag = client.get("/api/diagnostics/system", headers=headers)
        assert r_diag.status_code == 200
        diag = r_diag.get_json()
        assert diag["database"]["ok"] is True
        assert diag["resources"]["active_threads"] >= 1
        assert isinstance(diag["background_tasks"], list)
        assert isinstance(diag["recent_errors"], list)


def test_tracker_and_tripwire_performance_budget():
    """Ensures pure-Python tracking + tripwire evaluation stays well under 5ms/frame."""
    tracker = MultiObjectTracker()
    tw_mgr = TripwireManager()
    tw_mgr.add_tripwire(Tripwire(tripwire_id=1, camera_id=1, name="Gate", ptA=(0.5, 0.0), ptB=(0.5, 1.0), entry_direction="bidirectional"))

    t0 = time.perf_counter()
    for step in range(50):
        x = 50 + step * 10
        dets = [
            {"bbox": (x, 200, 60, 40), "category": "vehicle", "label": "Car", "confidence": 0.9, "class_id": 2},
            {"bbox": (x, 300, 30, 30), "category": "animal", "label": "Dog", "confidence": 0.8, "class_id": 16},
        ]
        res = tracker.update(dets, current_time=100.0 + step * 0.033, is_fresh=True)
        tw_mgr.evaluate_tracks(res.active_tracks, frame_width=640, frame_height=480, camera_id=1, current_time=100.0 + step * 0.033)
    elapsed_ms = (time.perf_counter() - t0) * 1000.0
    avg_ms = elapsed_ms / 50.0
    assert avg_ms < 5.0, f"Tracking + tripwire avg latency too high: {avg_ms:.2f} ms/frame"
