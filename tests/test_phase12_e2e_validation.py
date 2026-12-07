"""
SafeWatch Phase 12 — Final End-to-End Integration & System Validation Suite
Exercises the unified SafeWatch workflow across Phases 1 through 11 in one isolated lifecycle:
  - Auth & RBAC (Phase 1-2)
  - Camera, Zone & Directional Tripwire creation (Phase 3 & 7)
  - Multi-Object Tracking & Tripwire Crossing -> Events API serialization (Phase 4 & 7)
  - People & Biometric consent preservation (Phase 5 & 6)
  - Smart Alert Classification, Deduplication, Preferences & History (Phase 8)
  - Legal-Hold Protection, 30-Day Retention Cleanup & DB Optimization (Phase 9)
  - Health Liveness, System Diagnostics & Composite Indexes (Phase 10)
  - Security Headers, Production Readiness & Online DB Backup/Restore (Phase 11)
"""

from datetime import datetime, timedelta, timezone
from pathlib import Path
import sys
import pytest

ROOT_DIR = Path(__file__).resolve().parent.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from app.flask_app import flask_app
from app.db.models import init_schema
from app.db.migrations import run_migrations
from app.db.database import execute_query, fetch_all
from app.api.auth import generate_auth_token
from app.api.alert_intelligence import process_intelligent_alert
from app.api.retention import cleanup_expired_events
from app.api.deployment import restore_database_backup
from app.vision.object_tracker import MultiObjectTracker
from app.vision.tripwire import Tripwire, TripwireManager


@pytest.fixture
def isolated_e2e(tmp_path, monkeypatch):
    db_path = tmp_path / "e2e_safewatch.db"
    snap_dir = tmp_path / "snapshots"
    rec_dir = tmp_path / "recordings"
    bkp_dir = tmp_path / "backups"
    snap_dir.mkdir()
    rec_dir.mkdir()
    bkp_dir.mkdir()

    init_schema(str(db_path))
    run_migrations(str(db_path))

    monkeypatch.setattr("app.db.database.DB_PATH", str(db_path))
    monkeypatch.setattr("app.config.DB_PATH", str(db_path))
    monkeypatch.setattr("app.api.flask_api.DB_PATH", str(db_path))
    monkeypatch.setattr("app.api.retention.DB_PATH", str(db_path))
    monkeypatch.setattr("app.api.health_monitor.DB_PATH", str(db_path))
    monkeypatch.setattr("app.api.deployment.DB_PATH", str(db_path))
    monkeypatch.setattr("app.api.flask_api.SNAPSHOTS_DIR", snap_dir)
    monkeypatch.setattr("app.api.retention.SNAPSHOTS_DIR", snap_dir)
    monkeypatch.setattr("app.config.RECORDINGS_DIR", rec_dir)
    monkeypatch.setattr("app.api.retention.RECORDINGS_DIR", rec_dir)
    monkeypatch.setattr("app.api.deployment.BACKUPS_DIR", bkp_dir)

    now = datetime.now(timezone.utc).isoformat()
    execute_query(
        "INSERT INTO users (id, username, password_hash, role, must_change_password, created_at) VALUES (1, 'Admin', 'h', 'admin', 0, ?)",
        (now,),
        db_path=str(db_path),
    )
    execute_query(
        "INSERT INTO users (id, username, password_hash, role, must_change_password, created_at) VALUES (2, 'viewer', 'h', 'viewer', 0, ?)",
        (now,),
        db_path=str(db_path),
    )
    return {
        "db_path": db_path,
        "snap_dir": snap_dir,
        "rec_dir": rec_dir,
        "bkp_dir": bkp_dir,
    }


def test_full_12_phase_system_lifecycle(isolated_e2e, tmp_path, monkeypatch):
    db_path = str(isolated_e2e["db_path"])
    snap_dir = isolated_e2e["snap_dir"]
    rec_dir = isolated_e2e["rec_dir"]

    admin_tok = generate_auth_token(user_id=1, role="admin", username="Admin")
    viewer_tok = generate_auth_token(user_id=2, role="viewer", username="viewer")
    admin_hdr = {"Authorization": f"Bearer {admin_tok}"}
    viewer_hdr = {"Authorization": f"Bearer {viewer_tok}"}

    monkeypatch.setenv("SAFEWATCH_ENV", "production")
    monkeypatch.setenv("SECRET_KEY", "phase12_e2e_validated_production_secret_key_99999")
    monkeypatch.setenv("TRUSTED_ORIGINS", "https://safewatch.example.com")

    flask_app.config["TESTING"] = True
    with flask_app.test_client() as client:
        # Phase 1-2: Auth & RBAC
        assert client.get("/api/cameras").status_code == 401
        assert client.post("/api/cameras", headers=viewer_hdr, json={"name": "Nope", "source": "0"}).status_code == 403

        # Phase 3 & 7: Create camera & directional tripwire zone
        r_cam = client.post("/api/cameras", headers=admin_hdr, json={"name": "Main Entrance", "source": "0"})
        assert r_cam.status_code == 200
        cam_id = r_cam.get_json()["id"]

        r_zone = client.post(
            "/api/zones",
            headers=admin_hdr,
            json={
                "camera_id": cam_id,
                "name": "Driveway Line",
                "zone_type": "tripwire",
                "direction": "left_to_right",
                "polygon": [[0.5, 0.0], [0.5, 1.0]],
            },
        )
        assert r_zone.status_code == 200

        # Phase 7: Simulate Multi-Object Tracking + Directional Tripwire Crossing
        tracker = MultiObjectTracker()
        tw_mgr = TripwireManager()
        tw_mgr.add_tripwire(
            Tripwire(
                tripwire_id=1,
                camera_id=cam_id,
                name="Driveway Line",
                ptA=(0.5, 0.0),
                ptB=(0.5, 1.0),
                entry_direction="left_to_right",
            )
        )
        crossings = []
        for idx, x in enumerate([180, 260, 340, 420]):
            t = 1000.0 + idx * 0.2
            res = tracker.update(
                [{"bbox": (x, 200, 80, 50), "category": "vehicle", "label": "Car", "confidence": 0.91, "class_id": 2}],
                current_time=t,
                is_fresh=True,
            )
            crossings.extend(tw_mgr.evaluate_tracks(res.active_tracks, 640, 480, cam_id, current_time=t))
        assert len(crossings) == 1
        c = crossings[0]
        assert c.direction in ("IN", "OUT")

        # Persist live-format tripwire event + alert and verify Phase 7.4 API serialization
        now_dt = datetime(2026, 11, 20, 12, 0, 0, tzinfo=timezone.utc)
        ev_type = "tripwire_entry" if c.direction == "IN" else "tripwire_exit"
        details = f"Car (Track #{c.track_id}) crossed Driveway Line [{c.direction}]"
        snap_file = snap_dir / "e2e_car.jpg"
        snap_file.write_bytes(b"JPEGDATA" * 64)
        ev_id = execute_query(
            "INSERT INTO events (type, camera_id, confidence, snapshot_path, timestamp, status, details) VALUES (?, ?, 0.91, '/static/snapshots/e2e_car.jpg', ?, 'new', ?)",
            (ev_type, cam_id, now_dt.isoformat(), details),
            db_path=db_path,
        )["lastrowid"]
        al_id = execute_query(
            "INSERT INTO alerts (event_id, severity, status, created_at) VALUES (?, 'important', 'active', ?)",
            (ev_id, now_dt.isoformat()),
            db_path=db_path,
        )["lastrowid"]

        r_ev = client.get("/api/events?category=tripwires", headers=admin_hdr)
        assert r_ev.status_code == 200
        ev_payload = next(e for e in r_ev.get_json()["events"] if e["id"] == ev_id)
        assert ev_payload["is_tripwire"] is True
        assert ev_payload["direction"] == c.direction
        assert ev_payload["entity_category"] == "vehicle"
        assert ev_payload["track_id"] == c.track_id

        # Phase 8: Smart Notification classification, dedup & history
        out = process_intelligent_alert(
            {
                "alert_id": al_id,
                "event_id": ev_id,
                "type": ev_type,
                "camera_id": cam_id,
                "track_id": c.track_id,
                "confidence": 0.91,
                "title": "Tripwire Crossing: Driveway Line",
                "details": details,
            },
            db_path=db_path,
            now_dt=now_dt,
        )
        assert out["classification"] == "movement"
        assert out["suppressed"] is False

        assert client.get("/api/alerts/grouped", headers=admin_hdr).status_code == 200
        assert client.get("/api/notifications/history", headers=admin_hdr).get_json()["total"] == 1

        # Phase 5/6 + Phase 9: Seed biometric person + expired event + protect tripwire event -> run 30-day cleanup
        old_ts = (now_dt - timedelta(days=45)).isoformat()
        execute_query(
            "INSERT INTO persons (name, category, consent, consent_timestamp, created_at) VALUES ('Enrolled User', 'Owner', 1, ?, ?)",
            (old_ts, old_ts),
            db_path=db_path,
        )
        old_ev = execute_query(
            "INSERT INTO events (type, camera_id, confidence, timestamp, status, details) VALUES ('object', ?, 0.80, ?, 'new', 'old bag')",
            (cam_id, old_ts),
            db_path=db_path,
        )["lastrowid"]
        assert client.post(
            f"/api/events/{ev_id}/protect",
            headers=admin_hdr,
            json={"is_protected": True, "reason": "E2E audit hold"},
        ).status_code == 200

        cleanup_res = cleanup_expired_events(
            db_path=db_path,
            retention_days=30,
            now=now_dt,
            snapshots_dir=snap_dir,
            recordings_dir=rec_dir,
        )
        assert cleanup_res["deleted_records"] == 1
        assert cleanup_res["biometrics_preserved"] is True
        assert len(fetch_all("SELECT * FROM persons", (), db_path)) == 1
        assert len(fetch_all("SELECT * FROM events WHERE id = ?", (ev_id,), db_path)) == 1
        assert len(fetch_all("SELECT * FROM events WHERE id = ?", (old_ev,), db_path)) == 0

        # Phase 10: Health & System Diagnostics
        r_health = client.get("/api/health", headers={"X-Forwarded-Proto": "https"})
        assert r_health.status_code == 200
        assert "X-Response-Time-Ms" in r_health.headers
        assert "max-age=31536000" in (r_health.headers.get("Strict-Transport-Security") or "")

        r_diag = client.get("/api/diagnostics/system", headers=admin_hdr)
        assert r_diag.status_code == 200
        assert r_diag.get_json()["database"]["schema_version"] >= 7

        # Phase 11: Backup, Readiness & Verified Restore
        r_bkp = client.post("/api/deployment/backups", headers=admin_hdr, json={"label": "e2e"})
        assert r_bkp.status_code == 201
        bkp_path = Path(r_bkp.get_json()["path"])

        r_ready = client.get("/api/deployment/readiness", headers=admin_hdr)
        assert r_ready.status_code == 200
        assert r_ready.get_json()["ready_for_remote_production"] is True

        restored_db = tmp_path / "e2e_restored.db"
        assert restore_database_backup(bkp_path, restored_db)["success"] is True
