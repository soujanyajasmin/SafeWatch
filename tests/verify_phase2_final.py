"""
SafeWatch Phase 2 Final Independent Verification Test Suite
Automated execution of 10 verification requirements before Phase 3 approval.
"""
import os
import sys
import gc
import json
import time
import shutil
import sqlite3
from unittest.mock import patch
import pytest
from pathlib import Path

ROOT_DIR = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT_DIR))

from app.config import DB_PATH, SNAPSHOTS_DIR, SAMPLES_DIR, MODELS_DIR, BASE_DIR
from app.flask_app import flask_app, TRUSTED_ORIGINS
from app.api.auth import (
    generate_auth_token, verify_auth_token, revoke_auth_token,
    is_token_revoked, _token_serializer, _hash_token, cleanup_expired_tokens
)
from app.db.database import get_db, fetch_one, fetch_all, execute_query
from app.db.migrations import run_migrations, rollback_path_migration
from app.vision.classifier import SafeWatchFaceRecognizer


@pytest.fixture(scope="module")
def client():
    flask_app.config["TESTING"] = True
    with flask_app.test_client() as c:
        yield c


@pytest.fixture(scope="module")
def admin_token():
    return generate_auth_token(user_id=1, role="admin", username="Admin")


@pytest.fixture(scope="module")
def viewer_token():
    return generate_auth_token(user_id=2, role="viewer", username="viewer")


@pytest.fixture(scope="module")
def resident_token():
    # Ensure a resident user exists in the database
    res_user = fetch_one("SELECT id, username, role FROM users WHERE role='resident'")
    created = False
    if not res_user:
        ins = execute_query(
            "INSERT INTO users (username, password_hash, role, must_change_password, created_at) VALUES (?, ?, ?, 0, ?)",
            ("test_resident_user", "placeholder_hash", "resident", "2026-11-05T00:00:00Z")
        )
        user_id = ins["lastrowid"]
        username = "test_resident_user"
        created = True
    else:
        user_id = res_user["id"]
        username = res_user["username"]
    
    token = generate_auth_token(user_id=user_id, role="resident", username=username)
    yield token

    # Cleanup if we created test_resident_user
    if created:
        execute_query("DELETE FROM users WHERE username='test_resident_user'")


# ==============================================================================
# REQUIREMENT 1 & 6: PROTECTED ENDPOINTS ACROSS ROLES & FASTAPI CONSOLIDATION
# ==============================================================================

def test_req1_unauthenticated_requests_blocked(client):
    """Every protected API route must return 401 when accessed without credentials."""
    endpoints = [
        ("GET", "/api/alerts"),
        ("GET", "/api/events"),
        ("GET", "/api/cameras"),
        ("GET", "/api/zones"),
        ("GET", "/api/persons"),
        ("GET", "/api/flats"),
        ("GET", "/api/visitors"),
        ("GET", "/api/models"),
        ("GET", "/api/settings"),
        ("GET", "/api/storage/stats"),
        ("GET", "/api/reports/evaluation"),
        ("GET", "/api/dl-studio/overview"),
        ("GET", "/api/dl-studio/media-history"),
        ("POST", "/api/cameras"),
        ("POST", "/api/zones"),
        ("POST", "/api/persons"),
        ("POST", "/api/dl-studio/config"),
    ]
    for method, path in endpoints:
        if method == "GET":
            res = client.get(path)
        else:
            res = client.post(path, json={})
        assert res.status_code == 401, f"Expected 401 for unauthenticated {method} {path}, got {res.status_code}"


def test_req1_viewer_role_access(client, viewer_token):
    """Viewer can read endpoints but is forbidden (403) from mutating resources."""
    headers = {"Authorization": f"Bearer {viewer_token}"}
    
    # Allowed read endpoints
    read_endpoints = [
        "/api/alerts",
        "/api/events",
        "/api/cameras",
        "/api/zones",
        "/api/persons",
        "/api/flats",
        "/api/visitors",
        "/api/models",
        "/api/settings",
        "/api/storage/stats",
        "/api/dl-studio/overview",
        "/api/dl-studio/media-history",
    ]
    for path in read_endpoints:
        res = client.get(path, headers=headers)
        assert res.status_code in (200, 204), f"Viewer should have read access to {path}, got {res.status_code}"
    
    # Mutating endpoints must be blocked with 403 Forbidden
    forbidden_mutations = [
        ("POST", "/api/cameras", {"name": "TestCam", "source": "0"}),
        ("POST", "/api/zones", {"camera_id": 1, "name": "ZoneTest", "polygon": "[]", "zone_type": "restricted"}),
        ("POST", "/api/dl-studio/config", {}),
        ("POST", "/api/dl-studio/evaluate", {}),
    ]
    for method, path, body in forbidden_mutations:
        res = client.post(path, headers=headers, json=body)
        assert res.status_code == 403, f"Expected 403 for viewer mutation on {path}, got {res.status_code}"


def test_req1_resident_role_access(client, resident_token):
    """Resident role has restricted view and cannot perform admin mutations."""
    headers = {"Authorization": f"Bearer {resident_token}"}
    # Mutating admin endpoints must be rejected with 403
    res_cam = client.post("/api/cameras", headers=headers, json={"name": "Forbidden"})
    assert res_cam.status_code == 403
    res_dl = client.post("/api/dl-studio/config", headers=headers, json={})
    assert res_dl.status_code == 403


def test_req1_admin_role_access(client, admin_token):
    """Admin role has authorized access to read and manage endpoints."""
    headers = {"Authorization": f"Bearer {admin_token}"}
    res = client.get("/api/auth/me", headers=headers)
    assert res.status_code == 200
    data = res.get_json()
    assert data["role"] == "admin"


# ==============================================================================
# REQUIREMENT 2 & 3: TOKEN INVALIDATION, TAMPERING, EXPIRATION, LOGOUT, HEADERS
# ==============================================================================

def test_req2_expired_token_rejected(client):
    """Expired tokens (>7 days old) must fail signature verification and be rejected with 401."""
    # Generate a token with a timestamp 10 days in the past
    past_timestamp = time.time() - (86400 * 10)
    with patch("time.time", return_value=past_timestamp):
        expired_tok = generate_auth_token(user_id=1, role="admin", username="Admin")
    
    # Verify directly fails
    assert verify_auth_token(expired_tok) is None
    
    # Verify through API endpoint returns 401
    res = client.get("/api/auth/me", headers={"Authorization": f"Bearer {expired_tok}"})
    assert res.status_code == 401


def test_req2_tampered_and_invalid_tokens_rejected(client, admin_token):
    """Tampered and malformed tokens must be rejected with 401."""
    # Corrupt the signature bytes
    tampered = admin_token[:-6] + "xxxxxx"
    res = client.get("/api/auth/me", headers={"Authorization": f"Bearer {tampered}"})
    assert res.status_code == 401

    # Completely garbage token
    res2 = client.get("/api/auth/me", headers={"Authorization": "Bearer not_a_real_token_at_all"})
    assert res2.status_code == 401


def test_req3_token_logout_and_revocation(client):
    """Logging out with a Bearer token must blacklist it from subsequent requests."""
    # Ensure distinct username so this token doesn't collide with admin_token fixture
    ins = execute_query(
        "INSERT INTO users (username, password_hash, role, must_change_password, created_at) VALUES (?, ?, ?, 0, ?)",
        ("temp_logout_admin", "placeholder_hash", "admin", "2026-11-05T00:00:00Z")
    )
    uid = ins["lastrowid"]
    temp_token = generate_auth_token(user_id=uid, role="admin", username="temp_logout_admin")
    headers = {"Authorization": f"Bearer {temp_token}"}

    try:
        # Verify token works before logout
        res_before = client.get("/api/auth/me", headers=headers)
        assert res_before.status_code == 200

        # Execute logout
        res_logout = client.post("/api/auth/logout", headers=headers)
        assert res_logout.status_code == 200
        assert is_token_revoked(temp_token) is True

        # Token must now be rejected
        res_after = client.get("/api/auth/me", headers=headers)
        assert res_after.status_code == 401
    finally:
        execute_query("DELETE FROM users WHERE id = ?", (uid,))


def test_req3_mobile_bearer_no_query_param_needed(client, admin_token):
    """Mobile clients authenticate purely via standard Authorization header without query params."""
    res = client.get("/api/cameras", headers={"Authorization": f"Bearer {admin_token}"})
    assert res.status_code == 200
    assert res.is_json
    data = res.get_json()
    assert "cameras" in data
    assert isinstance(data["cameras"], list)


def test_req3_persistent_revocation_survives_restart(client):
    """Token revocation persisted in SQLite must survive in-memory cache purge (simulating restart)."""
    ins = execute_query(
        "INSERT INTO users (username, password_hash, role, must_change_password, created_at) VALUES (?, ?, ?, 0, ?)",
        ("restart_test_user", "placeholder_hash", "admin", "2026-11-05T00:00:00Z")
    )
    uid = ins["lastrowid"]
    token = generate_auth_token(user_id=uid, role="admin", username="restart_test_user")
    headers = {"Authorization": f"Bearer {token}"}

    try:
        # 1. Verify token works initially
        res1 = client.get("/api/auth/me", headers=headers)
        assert res1.status_code == 200

        # 2. Logout to revoke token
        res_logout = client.post("/api/auth/logout", headers=headers)
        assert res_logout.status_code == 200

        # 3. Verify SQLite table holds record
        t_hash = _hash_token(token)
        row = fetch_one("SELECT * FROM revoked_tokens WHERE token_hash = ?", (t_hash,))
        assert row is not None
        assert row["user_id"] == uid

        # 4. SIMULATE FLASK RESTART: purge in-memory cache completely
        from app.api.auth import _revoked_tokens
        _revoked_tokens.clear()
        assert token not in _revoked_tokens
        assert t_hash not in _revoked_tokens

        # 5. Access endpoint with token - must be rejected by consulting SQLite!
        res_after_restart = client.get("/api/auth/me", headers=headers)
        assert res_after_restart.status_code == 401
    finally:
        execute_query("DELETE FROM users WHERE id = ?", (uid,))
        execute_query("DELETE FROM revoked_tokens WHERE user_id = ?", (uid,))


def test_req3_multi_worker_shared_revocation():
    """Worker B (empty process memory) must immediately recognize revocation written by Worker A."""
    from app.api.auth import _revoked_tokens
    worker_token = generate_auth_token(user_id=1, role="admin", username="worker_shared_test")
    t_hash = _hash_token(worker_token)

    try:
        # Worker A revokes token
        revoke_auth_token(worker_token)

        # Worker B starts with empty in-memory cache
        _revoked_tokens.clear()
        assert worker_token not in _revoked_tokens

        # Worker B checks token revocation status
        assert is_token_revoked(worker_token) is True
    finally:
        execute_query("DELETE FROM revoked_tokens WHERE token_hash = ?", (t_hash,))


def test_req3_cleanup_expired_tokens():
    """Expired revocation records are purged from both SQLite and local memory cache."""
    from datetime import datetime, timezone, timedelta
    from app.api.auth import _revoked_tokens
    now = datetime.now(timezone.utc)
    expired_time = (now - timedelta(days=2)).isoformat()
    future_time = (now + timedelta(days=5)).isoformat()

    execute_query(
        "INSERT OR REPLACE INTO revoked_tokens (token_hash, user_id, revoked_at, expires_at) VALUES ('hash_expired', 1, ?, ?)",
        (expired_time, expired_time)
    )
    execute_query(
        "INSERT OR REPLACE INTO revoked_tokens (token_hash, user_id, revoked_at, expires_at) VALUES ('hash_future', 1, ?, ?)",
        (now.isoformat(), future_time)
    )

    # Pre-populate memory cache
    _revoked_tokens.add("hash_expired")
    _revoked_tokens.add("hash_future")

    cleaned = cleanup_expired_tokens()
    assert cleaned >= 1

    # Verified purged from SQLite
    assert fetch_one("SELECT 1 FROM revoked_tokens WHERE token_hash='hash_expired'") is None
    assert fetch_one("SELECT 1 FROM revoked_tokens WHERE token_hash='hash_future'") is not None

    # Verified purged from local memory cache
    assert "hash_expired" not in _revoked_tokens
    assert "hash_future" in _revoked_tokens

    execute_query("DELETE FROM revoked_tokens WHERE token_hash='hash_future'")
    _revoked_tokens.discard("hash_future")


# ==============================================================================
# REQUIREMENT 4: CORS TRUSTED ORIGINS CONFIGURATION
# ==============================================================================

def test_req4_trusted_origins_allowed(client):
    """Trusted origins receive CORS headers and 200 on OPTIONS preflight."""
    for origin in ["http://localhost:5000", "http://127.0.0.1:5000", "http://localhost:8000"]:
        res = client.options("/api/auth/login", headers={"Origin": origin})
        assert res.status_code == 200
        assert res.headers.get("Access-Control-Allow-Origin") == origin
        assert "Authorization" in res.headers.get("Access-Control-Allow-Headers", "")


def test_req4_untrusted_origins_rejected(client):
    """Untrusted origins sending OPTIONS preflight are rejected with 403 Forbidden."""
    untrusted = ["http://malicious-site.com", "http://evil-hacker.org", "http://unknown-domain.io"]
    for origin in untrusted:
        res = client.options("/api/auth/login", headers={"Origin": origin})
        assert res.status_code == 403, f"Untrusted origin {origin} should receive 403 on OPTIONS"


def test_req4_untrusted_origin_on_requests_no_cors_headers(client, admin_token):
    """Untrusted origins sending GET/POST do not receive Access-Control-Allow-Origin headers."""
    res = client.get(
        "/api/auth/me",
        headers={"Origin": "http://evil-tracker.com", "Authorization": f"Bearer {admin_token}"}
    )
    assert res.headers.get("Access-Control-Allow-Origin") is None


# ==============================================================================
# REQUIREMENT 5: CAMERA STREAM AND SNAPSHOT ACCESS CONTROLS
# ==============================================================================

def test_req5_camera_stream_unauthorized_blocked(client):
    """Camera streaming endpoints must reject unauthenticated requests with 401."""
    res_live = client.get("/stream/live")
    assert res_live.status_code == 401
    res_cam1 = client.get("/stream/1")
    assert res_cam1.status_code == 401


def test_req5_camera_stream_authorized(client, viewer_token):
    """Authorized tokens pass stream auth gate (returns 503 if offline pipeline, never 401)."""
    headers = {"Authorization": f"Bearer {viewer_token}"}
    res = client.get("/stream/live", headers=headers)
    assert res.status_code in (200, 503)


def test_req5_snapshots_unauthorized_blocked(client):
    """Snapshot endpoints must reject unauthenticated requests with 401."""
    res_static = client.get("/static/snapshots/audit_security_snapshot.jpg")
    assert res_static.status_code == 401


def test_req5_snapshots_authorized(client, viewer_token):
    """Authorized tokens pass snapshot auth check (returns 404 for missing file, never 401)."""
    headers = {"Authorization": f"Bearer {viewer_token}"}
    res = client.get("/static/snapshots/non_existent_file.jpg", headers=headers)
    assert res.status_code == 404


# ==============================================================================
# REQUIREMENT 7: DATABASE MIGRATION AND ROLLBACK ON SAFE TEST COPY
# ==============================================================================

def test_req7_database_migration_and_rollback_sandbox():
    """Verify database migration and rollback using an isolated test copy."""
    sandbox_db = ROOT_DIR / "test_migration_sandbox.db"
    if sandbox_db.exists():
        try:
            sandbox_db.unlink()
        except Exception:
            pass
    
    # 1. Copy production database to safe test sandbox
    shutil.copy2(DB_PATH, sandbox_db)
    assert sandbox_db.exists()

    try:
        # Check current state in sandbox
        with sqlite3.connect(sandbox_db) as conn:
            conn.row_factory = sqlite3.Row
            ver = conn.execute("SELECT MAX(version) FROM schema_migrations").fetchone()[0]
            assert ver >= 2
            backup_count = conn.execute("SELECT COUNT(*) FROM schema_migration_path_backups").fetchone()[0]
            assert backup_count > 0

        # 2. Test Rollback
        rollback_res = rollback_path_migration(db_path=sandbox_db)
        assert rollback_res["restored"] == backup_count
        
        # Verify rollback in sandbox
        with sqlite3.connect(sandbox_db) as conn:
            conn.row_factory = sqlite3.Row
            m2_exists = conn.execute("SELECT 1 FROM schema_migrations WHERE version=2").fetchone()
            assert m2_exists is None
            has_table = conn.execute(
                "SELECT name FROM sqlite_master WHERE type='table' AND name='schema_migration_path_backups'"
            ).fetchone()
            assert has_table is None

        # 3. Test Re-applying Migration 2
        run_migrations(db_path=sandbox_db)
        
        # Verify Migration 2 re-applied
        with sqlite3.connect(sandbox_db) as conn:
            conn.row_factory = sqlite3.Row
            m2_reapply = conn.execute("SELECT 1 FROM schema_migrations WHERE version=2").fetchone()
            assert m2_reapply is not None
            re_count = conn.execute("SELECT COUNT(*) FROM schema_migration_path_backups").fetchone()[0]
            assert re_count == backup_count

    finally:
        # 4. Clean up sandbox copy
        gc.collect()
        try:
            if sandbox_db.exists():
                sandbox_db.unlink()
        except Exception:
            pass
        
        # 5. Confirm production database remains untouched and has migrations applied
        with sqlite3.connect(DB_PATH) as conn:
            ver = conn.execute("SELECT MAX(version) FROM schema_migrations").fetchone()[0]
            assert ver >= 2


# ==============================================================================
# REQUIREMENT 9: ASSETS, MODELS, FACE SAMPLES, AND WEB VIEWS INTEGRITY
# ==============================================================================

def test_req9_trained_models_integrity():
    """Verify trained model files exist on disk, are active in DB, and load into recognizer."""
    rec = SafeWatchFaceRecognizer()
    m1 = MODELS_DIR / "model_v1.pkl"
    m2 = MODELS_DIR / "model_v2.pkl"
    assert m1.exists(), "model_v1.pkl must exist"
    assert m2.exists(), "model_v2.pkl must exist"
    assert rec.load(str(m2)) is True
    assert rec.model_version == 2
    assert rec.is_trained is True

    # Check database active model
    active = fetch_one("SELECT * FROM models WHERE status='active'")
    assert active is not None
    assert Path(active["path"]).exists()


def test_req9_camera_configurations_intact():
    """Verify camera configurations in database remain intact."""
    cameras = fetch_all("SELECT * FROM cameras")
    assert len(cameras) >= 1
    assert any(c["id"] == 1 for c in cameras)


def test_req9_biometric_samples_intact():
    """Verify enrolled biometric face samples exist in DB and on disk."""
    samples = fetch_all("SELECT id, person_id, image_path FROM face_samples LIMIT 5")
    assert len(samples) > 0
    for s in samples:
        p = Path(s["image_path"])
        assert p.exists(), f"Sample image {s['image_path']} must exist on disk"


def test_req9_web_views_render(client):
    """Verify web views render HTML with CSRF tokens."""
    with client.session_transaction() as sess:
        sess["user_id"] = 1
        sess["username"] = "Admin"
        sess["role"] = "admin"
    
    pages = [
        "/dashboard",
        "/monitor",
        "/camera-settings",
        "/events",
        "/alerts",
        "/calendar",
        "/settings",
        "/storage",
        "/people",
        "/visitors",
        "/models",
        "/appearance",
        "/reports",
    ]
    for path in pages:
        res = client.get(path)
        assert res.status_code == 200, f"Page {path} failed to render (got {res.status_code})"
        assert b"<!DOCTYPE html>" in res.data or b"<html" in res.data


# ==============================================================================
# REQUIREMENT 10: BACKUP INTEGRITY AND RUNNER ENTRYPOINT
# ==============================================================================

def test_req10_backup_integrity():
    """Verify Phase 1 backup directory exists, is populated, and holds backup database."""
    backup_dir = BASE_DIR.parent / "backup_phase1"
    assert backup_dir.exists(), "backup_phase1 must exist"
    db_backup = backup_dir / "safewatch.db"
    assert db_backup.exists(), "Backup of safewatch.db must exist in backup_phase1"
    assert db_backup.stat().st_size > 0
    assert (backup_dir / "flask_app.py").exists()
    assert (backup_dir / "vision").is_dir()
    assert (backup_dir / "api").is_dir()


def test_req10_application_runner_importable():
    """Verify run_flask.py entrypoint is importable and healthy."""
    import run_flask
    assert hasattr(run_flask, "main")
    assert hasattr(run_flask, "flask_app")
