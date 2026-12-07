"""
SafeWatch Phase 9 — Storage Management & 30-Day Retention Test Suite
Validates:
  1. 30-day default retention deletes expired unprotected events, alerts, sessions, snapshots & recordings
  2. Legal-hold / protected events (`is_protected = 1`) and their snapshots are NEVER deleted
  3. Biometric data (`persons`, `face_samples`, `consents`, `models`) is NEVER deleted by retention cleanup
  4. Storage capacity alerting (healthy / warning / critical thresholds)
  5. Cleanup run history (`storage_cleanup_runs`) & database optimization (`optimize_database`)
  6. Phase 9 REST APIs (`/api/events/<id>/protect`, `/api/storage/capacity-alerts`,
     `/api/storage/cleanup-history`, `/api/storage/optimize`, `/api/storage/recordings`)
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
from app.db.database import execute_query, fetch_all, fetch_one
from app.api.auth import generate_auth_token
from app.api.retention import (
    check_storage_capacity,
    cleanup_expired_events,
    get_cleanup_history,
    optimize_database,
    register_video_recording,
    set_event_protection,
)


@pytest.fixture
def isolated_p9(tmp_path, monkeypatch):
    db_path = str(tmp_path / "test_phase9.db")
    snap_dir = tmp_path / "snapshots"
    rec_dir = tmp_path / "recordings"
    snap_dir.mkdir()
    rec_dir.mkdir()

    init_schema(db_path)
    run_migrations(db_path)

    monkeypatch.setattr("app.db.database.DB_PATH", db_path)
    monkeypatch.setattr("app.config.DB_PATH", db_path)
    monkeypatch.setattr("app.api.flask_api.DB_PATH", db_path)
    monkeypatch.setattr("app.api.retention.DB_PATH", db_path)
    monkeypatch.setattr("app.api.flask_api.SNAPSHOTS_DIR", snap_dir)
    monkeypatch.setattr("app.api.retention.SNAPSHOTS_DIR", snap_dir)
    monkeypatch.setattr("app.config.RECORDINGS_DIR", rec_dir)
    monkeypatch.setattr("app.api.retention.RECORDINGS_DIR", rec_dir)

    now = datetime.now(timezone.utc).isoformat()
    execute_query(
        "INSERT INTO users (id, username, password_hash, role, must_change_password, created_at) VALUES (1, 'Admin', 'h', 'admin', 0, ?)",
        (now,),
        db_path=db_path,
    )
    execute_query(
        "INSERT INTO users (id, username, password_hash, role, must_change_password, created_at) VALUES (2, 'viewer', 'h', 'viewer', 0, ?)",
        (now,),
        db_path=db_path,
    )
    execute_query(
        "INSERT INTO cameras (id, name, source, is_active, created_at) VALUES (1, 'Main Gate', '0', 1, ?)",
        (now,),
        db_path=db_path,
    )
    return {"db_path": db_path, "snap_dir": snap_dir, "rec_dir": rec_dir}


def test_30_day_retention_preserves_protected_events_and_biometrics(isolated_p9):
    db_path = isolated_p9["db_path"]
    snap_dir = isolated_p9["snap_dir"]
    rec_dir = isolated_p9["rec_dir"]

    now = datetime(2026, 11, 20, 12, 0, 0, tzinfo=timezone.utc)
    old_ts = (now - timedelta(days=45)).isoformat()
    recent_ts = (now - timedelta(days=5)).isoformat()

    # Seed biometric person + face sample + consent (older than 30 days!)
    pid = execute_query(
        "INSERT INTO persons (name, category, consent, consent_timestamp, created_at) VALUES ('Resident A', 'Tenant', 1, ?, ?)",
        (old_ts, old_ts),
        db_path=db_path,
    )["lastrowid"]
    execute_query(
        "INSERT INTO face_samples (person_id, image_path, created_at) VALUES (?, 'sample_a.jpg', ?)",
        (pid, old_ts),
        db_path=db_path,
    )
    execute_query(
        "INSERT INTO consents (person_id, timestamp, method) VALUES (?, ?, 'web')",
        (pid, old_ts),
        db_path=db_path,
    )

    # Create snapshot & recording files
    old_snap = snap_dir / "old_unprotected.jpg"
    prot_snap = snap_dir / "old_protected.jpg"
    recent_snap = snap_dir / "recent.jpg"
    old_rec = rec_dir / "old_clip.mp4"
    prot_rec = rec_dir / "protected_clip.mp4"
    for f in (old_snap, prot_snap, recent_snap, old_rec, prot_rec):
        f.write_bytes(b"X" * 2048)

    # Insert 3 events: old unprotected, old protected, recent
    ev_old = execute_query(
        "INSERT INTO events (type, camera_id, confidence, snapshot_path, timestamp, status, details) VALUES ('vehicle', 1, 0.90, '/static/snapshots/old_unprotected.jpg', ?, 'new', 'old')",
        (old_ts,),
        db_path=db_path,
    )["lastrowid"]
    ev_prot = execute_query(
        "INSERT INTO events (type, camera_id, confidence, snapshot_path, timestamp, status, details) VALUES ('unknown_person', 1, 0.95, '/static/snapshots/old_protected.jpg', ?, 'new', 'evidence')",
        (old_ts,),
        db_path=db_path,
    )["lastrowid"]
    ev_recent = execute_query(
        "INSERT INTO events (type, camera_id, confidence, snapshot_path, timestamp, status, details) VALUES ('known_person', 1, 0.96, '/static/snapshots/recent.jpg', ?, 'new', 'recent')",
        (recent_ts,),
        db_path=db_path,
    )["lastrowid"]

    set_event_protection(ev_prot, True, reason="Legal preservation hold", db_path=db_path)

    register_video_recording(1, str(old_rec), size_bytes=2048, duration_sec=30.0, started_at=old_ts, is_protected=False, db_path=db_path)
    register_video_recording(1, str(prot_rec), size_bytes=2048, duration_sec=45.0, started_at=old_ts, is_protected=True, db_path=db_path)

    result = cleanup_expired_events(
        db_path=db_path,
        retention_days=30,
        now=now,
        run_type="scheduled",
        snapshots_dir=snap_dir,
        recordings_dir=rec_dir,
    )

    assert result["deleted_records"] == 1
    assert result["deleted_recordings"] == 1
    assert result["protected_skipped"] == 1
    assert result["biometrics_preserved"] is True
    assert result["freed_bytes"] >= 4096

    # Expired unprotected removed; protected & recent kept
    assert fetch_one("SELECT id FROM events WHERE id = ?", (ev_old,), db_path) is None
    assert fetch_one("SELECT id FROM events WHERE id = ?", (ev_prot,), db_path) is not None
    assert fetch_one("SELECT id FROM events WHERE id = ?", (ev_recent,), db_path) is not None

    assert not old_snap.exists()
    assert prot_snap.exists()
    assert recent_snap.exists()
    assert not old_rec.exists()
    assert prot_rec.exists()

    # Biometric tables MUST be completely untouched
    assert len(fetch_all("SELECT * FROM persons", (), db_path)) == 1
    assert len(fetch_all("SELECT * FROM face_samples", (), db_path)) == 1
    assert len(fetch_all("SELECT * FROM consents", (), db_path)) == 1

    # Cleanup history recorded
    history = get_cleanup_history(db_path=db_path)
    assert len(history) == 1
    assert history[0]["protected_skipped"] == 1
    assert history[0]["biometrics_preserved"] == 1


def test_storage_capacity_alerts_and_db_optimization(isolated_p9):
    db_path = isolated_p9["db_path"]
    snap_dir = isolated_p9["snap_dir"]

    # Healthy when thresholds are 99.9 / 100
    healthy = check_storage_capacity(snapshots_dir=snap_dir, warn_pct=99.9, critical_pct=100.0, db_path=db_path)
    assert healthy["status"] == "healthy"
    assert healthy["alerts"] == []

    # Warning when warn threshold is below current disk usage
    warn = check_storage_capacity(snapshots_dir=snap_dir, warn_pct=0.1, critical_pct=100.0, db_path=db_path)
    assert warn["status"] == "warning"
    assert warn["alerts"][0]["code"] == "storage_warning"

    # Critical when critical threshold is below current disk usage
    crit = check_storage_capacity(snapshots_dir=snap_dir, warn_pct=0.1, critical_pct=0.2, db_path=db_path)
    assert crit["status"] == "critical"
    assert crit["alerts"][0]["code"] == "storage_critical"

    # Database optimization succeeds
    opt = optimize_database(db_path=db_path, run_vacuum=True)
    assert opt["success"] is True
    assert opt["vacuumed"] is True


def test_phase9_storage_and_protection_api(isolated_p9):
    db_path = isolated_p9["db_path"]
    now = datetime.now(timezone.utc).isoformat()
    ev_id = execute_query(
        "INSERT INTO events (type, camera_id, confidence, timestamp, status, details) VALUES ('unknown_person', 1, 0.92, ?, 'new', 'test')",
        (now,),
        db_path=db_path,
    )["lastrowid"]

    admin_tok = generate_auth_token(user_id=1, role="admin", username="Admin")
    viewer_tok = generate_auth_token(user_id=2, role="viewer", username="viewer")
    admin_hdr = {"Authorization": f"Bearer {admin_tok}"}
    viewer_hdr = {"Authorization": f"Bearer {viewer_tok}"}

    flask_app.config["TESTING"] = True
    with flask_app.test_client() as client:
        # Viewer blocked from protecting events or optimizing DB
        assert client.post(f"/api/events/{ev_id}/protect", headers=viewer_hdr, json={"is_protected": True}).status_code == 403
        assert client.post("/api/storage/optimize", headers=viewer_hdr, json={}).status_code == 403

        # Admin protects event
        r_prot = client.post(
            f"/api/events/{ev_id}/protect",
            headers=admin_hdr,
            json={"is_protected": True, "reason": "Incident audit"},
        )
        assert r_prot.status_code == 200
        assert r_prot.get_json()["is_protected"] is True

        # Storage stats include protected count & biometrics protection flag
        r_stats = client.get("/api/storage/stats", headers=admin_hdr)
        assert r_stats.status_code == 200
        stats = r_stats.get_json()
        assert stats["protected_events_count"] == 1
        assert stats["biometrics_protected_from_retention"] is True

        # Capacity alerts, recordings, cleanup history & optimize endpoints
        assert client.get("/api/storage/capacity-alerts", headers=admin_hdr).status_code == 200
        assert client.get("/api/storage/recordings", headers=admin_hdr).status_code == 200
        assert client.get("/api/storage/cleanup-history", headers=admin_hdr).status_code == 200
        r_opt = client.post("/api/storage/optimize", headers=admin_hdr, json={"vacuum": False})
        assert r_opt.status_code == 200
        assert r_opt.get_json()["success"] is True


def test_clear_all_data_requires_admin_password_and_wipes_cleanly(isolated_p9, tmp_path, monkeypatch):
    from app.api.auth import hash_secret

    db_path = isolated_p9["db_path"]
    snap_dir = isolated_p9["snap_dir"]
    rec_dir = isolated_p9["rec_dir"]
    samples_dir = tmp_path / "face_samples"
    models_dir = tmp_path / "models"
    dl_dir = models_dir / "dl"
    samples_dir.mkdir()
    dl_dir.mkdir(parents=True)

    monkeypatch.setattr("app.api.flask_api.SAMPLES_DIR", samples_dir)
    monkeypatch.setattr("app.api.flask_api.MODELS_DIR", models_dir)

    # Set real bcrypt password for Admin user in isolated DB
    execute_query(
        "UPDATE users SET password_hash = ? WHERE id = 1",
        (hash_secret("Admin@123"),),
        db_path=db_path,
    )

    now = datetime.now(timezone.utc).isoformat()
    execute_query(
        "INSERT INTO persons (name, category, consent, consent_timestamp, created_at) VALUES ('Alice', 'Tenant', 1, ?, ?)",
        (now, now),
        db_path=db_path,
    )
    execute_query(
        "INSERT INTO events (type, camera_id, confidence, timestamp, status, details) VALUES ('unknown_person', 1, 0.91, ?, 'new', 'test event')",
        (now,),
        db_path=db_path,
    )

    # Create media, sample, user model, and core DL model files
    (snap_dir / "ev1.jpg").write_bytes(b"img")
    (rec_dir / "clip1.mp4").write_bytes(b"vid")
    (samples_dir / "person_1").mkdir()
    (samples_dir / "person_1" / "s1.jpg").write_bytes(b"face")
    (models_dir / "model_v2.pkl").write_bytes(b"user_model")
    core_onnx = dl_dir / "object_detection_yolox_2022nov.onnx"
    core_onnx.write_bytes(b"core_onnx")

    admin_tok = generate_auth_token(user_id=1, role="admin", username="Admin")
    viewer_tok = generate_auth_token(user_id=2, role="viewer", username="viewer")
    admin_hdr = {"Authorization": f"Bearer {admin_tok}"}
    viewer_hdr = {"Authorization": f"Bearer {viewer_tok}"}

    flask_app.config["TESTING"] = True
    with flask_app.test_client() as client:
        # 1. Unauthenticated blocked (401)
        assert client.post("/api/storage/clear-all", json={"password": "Admin@123", "confirm": True, "confirm_text": "CLEAR ALL"}).status_code == 401

        # 2. Viewer blocked (403)
        assert client.post("/api/storage/clear-all", headers=viewer_hdr, json={"password": "Admin@123", "confirm": True, "confirm_text": "CLEAR ALL"}).status_code == 403

        # 3. Admin with missing confirmation blocked (400)
        assert client.post("/api/storage/clear-all", headers=admin_hdr, json={"password": "Admin@123", "confirm": False}).status_code == 400

        # 4. Admin with wrong password blocked (403) and data stays intact
        r_wrong = client.post(
            "/api/storage/clear-all",
            headers=admin_hdr,
            json={"password": "WrongPassword!", "confirm": True, "confirm_text": "CLEAR ALL"},
        )
        assert r_wrong.status_code == 403
        assert len(fetch_all("SELECT * FROM events", (), db_path)) == 1
        assert len(fetch_all("SELECT * FROM persons", (), db_path)) == 1

        # 5. Storage page renders the Clear All Data button & Admin auth modal for logged-in admin
        with client.session_transaction() as sess:
            sess["user_id"] = 1
            sess["username"] = "Admin"
            sess["role"] = "admin"
            sess["must_change_password"] = False
        r_page = client.get("/storage")
        assert r_page.status_code == 200
        html = r_page.get_data(as_text=True)
        assert "btn-open-clear-all" in html
        assert "Clear All Data" in html
        assert "clear-all-password" in html

        # 6. Admin with correct password + confirmation clears all operational data & files
        r_ok = client.post(
            "/api/storage/clear-all",
            headers=admin_hdr,
            json={"password": "Admin@123", "confirm": True, "confirm_text": "CLEAR ALL"},
        )
        assert r_ok.status_code == 200
        body = r_ok.get_json()
        assert body["success"] is True
        assert body["deleted_files"] >= 4

        # Operational tables cleared
        assert len(fetch_all("SELECT * FROM events", (), db_path)) == 0
        assert len(fetch_all("SELECT * FROM persons", (), db_path)) == 0
        # Users, cameras & core ONNX preserved; audit entry logged
        assert len(fetch_all("SELECT * FROM users", (), db_path)) == 2
        assert len(fetch_all("SELECT * FROM cameras", (), db_path)) == 1
        assert core_onnx.exists()
        assert not (models_dir / "model_v2.pkl").exists()
        assert not (snap_dir / "ev1.jpg").exists()
        assert len(fetch_all("SELECT * FROM audit_log WHERE action = 'clear_all_data'", (), db_path)) == 1
