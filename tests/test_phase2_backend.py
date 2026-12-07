"""
SafeWatch Phase 2 Backend Regression Test Suite
Validates:
1. Security & Stream/Snapshot Authentication
2. Token & Session Auth (Web & Mobile API)
3. Database Path Normalization & Integrity
4. Consolidated API Endpoints (Auth, Cameras, Zones, Persons, Flats, Visitors, Rules, DL Studio, Models, Training, Calendar, Reports)
5. Web Frontend Route Rendering
"""
import sys
import os
import json
import sqlite3
import pytest
from pathlib import Path

# Ensure LK root is in python path
ROOT_DIR = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT_DIR))

from app.config import DB_PATH, SNAPSHOTS_DIR, SAMPLES_DIR, MODELS_DIR
from app.flask_app import flask_app
from app.db.database import fetch_all, fetch_one
from app.api.auth import generate_auth_token, verify_auth_token


@pytest.fixture(scope="module")
def client():
    flask_app.config["TESTING"] = True
    with flask_app.test_client() as c:
        yield c


@pytest.fixture(scope="module")
def admin_token(client):
    res = client.post("/api/auth/login", json={"username": "Admin", "password": "Admin@123"})
    assert res.status_code == 200, f"Login failed: {res.data}"
    data = res.get_json()
    assert data["success"] is True
    assert "token" in data
    return data["token"]


# ==================== 1. SECURITY & AUTHENTICATION AUDIT TESTS ====================

def test_stream_unauthorized_blocked(client):
    """Verify unauthenticated stream access is blocked with 401."""
    res = client.get("/stream/live")
    assert res.status_code == 401
    res2 = client.get("/stream/1")
    assert res2.status_code == 401


def test_stream_authorized_with_token(client, admin_token):
    """Verify stream allows access when valid token is provided in query param."""
    res = client.get(f"/stream/live?token={admin_token}")
    # Pipeline is not active in unit test, so status is 503 (auth passed), not 401
    assert res.status_code in (200, 503)
    assert res.status_code != 401


def test_snapshot_unauthorized_blocked():
    """Verify unauthenticated snapshot file access is blocked with 401."""
    with flask_app.test_client() as unauth_client:
        res = unauth_client.get("/static/snapshots/nonexistent.jpg")
        assert res.status_code == 401


def test_snapshot_authorized_with_token(client, admin_token):
    """Verify snapshot access with token passes auth (returns 404 for missing file, not 401)."""
    res = client.get(f"/static/snapshots/nonexistent.jpg?token={admin_token}")
    assert res.status_code == 404


def test_cors_headers_and_options(client):
    """Verify CORS headers are returned and OPTIONS preflight succeeds."""
    res = client.options("/api/auth/login", headers={"Origin": "http://localhost:3000"})
    assert res.status_code in (200, 204)
    assert res.headers.get("Access-Control-Allow-Origin") in ("*", "http://localhost:3000")
    assert "GET, POST" in res.headers.get("Access-Control-Allow-Methods", "")


# ==================== 2. AUTHENTICATION & PIN TESTS ====================

def test_api_login_invalid_password(client):
    res = client.post("/api/auth/login", json={"username": "Admin", "password": "WrongPassword"})
    assert res.status_code == 401
    data = res.get_json()
    assert data["error"] == "Unauthorized"


def test_api_login_success_and_token(client):
    res = client.post("/api/auth/login", json={"username": "Admin", "password": "Admin@123"})
    assert res.status_code == 200
    data = res.get_json()
    assert data["success"] is True
    assert data["user"]["username"] == "Admin"
    assert data["user"]["role"] == "admin"
    token = data["token"]
    payload = verify_auth_token(token)
    assert payload is not None
    assert payload["user_id"] == 1
    assert payload["role"] == "admin"


def test_api_auth_me_authenticated(client, admin_token):
    res = client.get("/api/auth/me", headers={"Authorization": f"Bearer {admin_token}"})
    assert res.status_code == 200
    data = res.get_json()
    assert data["username"] == "Admin"
    assert data["role"] == "admin"


def test_api_auth_me_unauthenticated():
    with flask_app.test_client() as unauth_client:
        res = unauth_client.get("/api/auth/me")
        assert res.status_code == 401


def test_admin_pin_verification(client, admin_token):
    headers = {"Authorization": f"Bearer {admin_token}"}
    # Valid PIN
    res_valid = client.post("/api/auth/verify-pin", json={"pin": "1234"}, headers=headers)
    assert res_valid.status_code == 200
    assert res_valid.get_json()["valid"] is True

    # Invalid PIN
    res_invalid = client.post("/api/auth/verify-pin", json={"pin": "0000"}, headers=headers)
    assert res_invalid.status_code == 403
    assert res_invalid.get_json()["valid"] is False


# ==================== 3. DATABASE PATH NORMALIZATION TESTS ====================

def test_database_normalized_paths():
    """Verify that all database paths point to existing local workspace files."""
    models = fetch_all("SELECT id, version, path FROM models")
    for m in models:
        p = Path(m["path"])
        assert p.exists(), f"Model path does not exist on disk: {p}"

    cameras = fetch_all("SELECT id, name, source FROM cameras WHERE source NOT IN ('0', '1', '2')")
    for c in cameras:
        src = c["source"]
        if src.endswith(".mp4") or src.endswith(".avi"):
            assert Path(src).exists(), f"Camera file source does not exist: {src}"

    samples = fetch_all("SELECT id, person_id, image_path FROM face_samples LIMIT 30")
    for s in samples:
        sp = Path(s["image_path"])
        assert sp.exists(), f"Face sample path does not exist: {sp}"


def test_migration_2_metadata():
    """Verify migration 2 was recorded and backup records exist."""
    conn = sqlite3.connect(DB_PATH)
    cur = conn.cursor()
    cur.execute("SELECT version, applied_at FROM schema_migrations WHERE version=2")
    m2 = cur.fetchone()
    assert m2 is not None, "Migration 2 is not recorded in schema_migrations"

    cur.execute("SELECT COUNT(*) FROM schema_migration_path_backups")
    backup_count = cur.fetchone()[0]
    assert backup_count == 94, f"Expected 94 path backup records, found {backup_count}"
    conn.close()


# ==================== 4. CONSOLIDATED API ENDPOINTS TESTS ====================

def test_pipeline_metrics(client, admin_token):
    res = client.get("/api/pipeline/metrics", headers={"Authorization": f"Bearer {admin_token}"})
    assert res.status_code == 200
    data = res.get_json()
    assert "fps" in data
    assert "latency_ms" in data
    assert "premises_status" in data


def test_alerts_endpoints(client, admin_token):
    headers = {"Authorization": f"Bearer {admin_token}"}
    res = client.get("/api/alerts", headers=headers)
    assert res.status_code == 200
    assert "alerts" in res.get_json()

    res_count = client.get("/api/alerts/active/count", headers=headers)
    assert res_count.status_code == 200
    assert "active_count" in res_count.get_json()


def test_events_and_export_endpoints(client, admin_token):
    headers = {"Authorization": f"Bearer {admin_token}"}
    res = client.get("/api/events?limit=10", headers=headers)
    assert res.status_code == 200
    data = res.get_json()
    assert "events" in data

    # Test event detail
    if data["events"]:
        first_id = data["events"][0]["id"]
        res_det = client.get(f"/api/events/{first_id}", headers=headers)
        assert res_det.status_code == 200
        assert res_det.get_json()["event"]["id"] == first_id

    # Test CSV export on both /events/export and /events/export/csv
    res_exp1 = client.get("/api/events/export", headers=headers)
    assert res_exp1.status_code == 200
    assert res_exp1.mimetype == "text/csv"

    res_exp2 = client.get("/api/events/export/csv", headers=headers)
    assert res_exp2.status_code == 200
    assert res_exp2.mimetype == "text/csv"


def test_camera_crud_and_scalar_id(client, admin_token):
    headers = {"Authorization": f"Bearer {admin_token}"}
    # Create
    create_res = client.post("/api/cameras", json={"name": "Test Cam", "source": "0", "sensitivity": 0.75}, headers=headers)
    assert create_res.status_code == 200
    c_data = create_res.get_json()
    assert isinstance(c_data["id"], int), f"Camera ID should be a scalar int, got {c_data['id']}"
    cam_id = c_data["id"]

    # Update
    up_res = client.put(f"/api/cameras/{cam_id}", json={"name": "Updated Cam", "source": "0", "sensitivity": 0.8}, headers=headers)
    assert up_res.status_code == 200

    # Delete
    del_res = client.delete(f"/api/cameras/{cam_id}", headers=headers)
    assert del_res.status_code == 200


def test_zone_crud_and_scalar_id(client, admin_token):
    headers = {"Authorization": f"Bearer {admin_token}"}
    # Create zone
    poly = [{"x": 10, "y": 10}, {"x": 100, "y": 10}, {"x": 50, "y": 100}]
    create_res = client.post("/api/zones", json={"camera_id": 1, "name": "Test Zone", "zone_type": "restricted", "polygon": poly}, headers=headers)
    assert create_res.status_code == 200
    z_data = create_res.get_json()
    assert isinstance(z_data["id"], int), f"Zone ID should be a scalar int, got {z_data['id']}"
    zone_id = z_data["id"]

    # Delete zone
    del_res = client.delete(f"/api/zones/{zone_id}", headers=headers)
    assert del_res.status_code == 200


def test_settings_and_storage_endpoints(client, admin_token):
    headers = {"Authorization": f"Bearer {admin_token}"}
    # Settings
    res_s = client.get("/api/settings", headers=headers)
    assert res_s.status_code == 200
    assert "settings" in res_s.get_json()

    # Storage stats
    res_st = client.get("/api/storage/stats", headers=headers)
    assert res_st.status_code == 200
    st_data = res_st.get_json()
    assert "disk" in st_data
    assert "breakdown" in st_data
    assert "retention_days" in st_data

    # Storage retention update
    res_ret = client.post("/api/storage/retention", json={"retention_days": 30, "auto_cleanup": True}, headers=headers)
    assert res_ret.status_code == 200

    # Storage cleanup
    res_cl = client.post("/api/storage/cleanup", headers=headers)
    assert res_cl.status_code == 200
    assert res_cl.get_json()["success"] is True


def test_persons_flats_and_rules_crud(client, admin_token):
    headers = {"Authorization": f"Bearer {admin_token}"}
    # 1. Create Flat
    f_res = client.post("/api/flats", json={"block": "T", "number": "101", "pin": "1234"}, headers=headers)
    assert f_res.status_code == 200
    flat_id = f_res.get_json()["flat_id"]

    # 2. Create Person
    p_res = client.post("/api/persons", json={
        "name": "Test Resident", "category": "Owner", "block": "T", "flat_number": "101",
        "phone": "555-0101", "email": "test@safewatch.local", "consent": True, "pin": "1234"
    }, headers=headers)
    assert p_res.status_code == 200
    person_id = p_res.get_json()["person"]["id"]

    # 3. Get Person
    gp_res = client.get(f"/api/persons/{person_id}", headers=headers)
    assert gp_res.status_code == 200
    assert gp_res.get_json()["person"]["name"] == "Test Resident"

    # 4. Access Rules CRUD
    rule_res = client.post(f"/api/persons/{person_id}/access-rules", json={
        "pin": "1234", "camera_id": 1, "allowed_days": [0, 1, 2, 3, 4], "start_time": "08:00", "end_time": "18:00"
    }, headers=headers)
    assert rule_res.status_code == 200
    rule_id = rule_res.get_json()["rule_id"]

    list_rules = client.get(f"/api/persons/{person_id}/access-rules", headers=headers)
    assert list_rules.status_code == 200
    assert len(list_rules.get_json()["rules"]) >= 1

    del_rule = client.delete(f"/api/persons/{person_id}/access-rules/{rule_id}?pin=1234", headers=headers)
    assert del_rule.status_code == 200

    # 5. Delete Person
    dp_res = client.delete(f"/api/persons/{person_id}?pin=1234", headers=headers)
    assert dp_res.status_code == 200

    # 6. Delete Flat
    df_res = client.delete(f"/api/flats/{flat_id}?pin=1234", headers=headers)
    assert df_res.status_code == 200


def test_visitors_crud(client, admin_token):
    headers = {"Authorization": f"Bearer {admin_token}"}
    now = "2026-11-05T10:00:00Z"
    valid_to = "2026-11-06T18:00:00Z"
    create_v = client.post("/api/visitors", json={
        "name": "Guest Test", "block": "A", "flat_number": "201",
        "valid_from": now, "valid_to": valid_to, "consent": True, "pin": "1234"
    }, headers=headers)
    assert create_v.status_code == 200
    v_data = create_v.get_json()
    assert v_data["success"] is True
    vid = v_data["visitor_id"]

    # List visitors
    v_list = client.get("/api/visitors", headers=headers)
    assert v_list.status_code == 200
    assert any(v["id"] == vid for v in v_list.get_json()["visitors"])

    # Extend visitor
    ext_v = client.put(f"/api/visitors/{vid}", json={"valid_to": "2026-11-07T18:00:00Z", "pin": "1234"}, headers=headers)
    assert ext_v.status_code == 200

    # Revoke visitor
    rev_v = client.delete(f"/api/visitors/{vid}?pin=1234", headers=headers)
    assert rev_v.status_code == 200

    # Clean up test person
    client.delete(f"/api/persons/{v_data['person_id']}?pin=1234", headers=headers)


def test_models_and_training_endpoints(client, admin_token):
    headers = {"Authorization": f"Bearer {admin_token}"}
    # List models
    res_m = client.get("/api/models", headers=headers)
    assert res_m.status_code == 200
    assert "models" in res_m.get_json()

    # Training status
    res_ts = client.get("/api/training/status", headers=headers)
    assert res_ts.status_code == 200
    assert "is_trained" in res_ts.get_json()


def test_calendar_and_reports_endpoints(client, admin_token):
    headers = {"Authorization": f"Bearer {admin_token}"}
    # Calendar month
    res_cm = client.get("/api/calendar/month?year=2026&month=11", headers=headers)
    assert res_cm.status_code == 200
    assert "days" in res_cm.get_json()

    # Calendar day
    res_cd = client.get("/api/calendar/day?date=2026-11-05", headers=headers)
    assert res_cd.status_code == 200
    assert "summary" in res_cd.get_json()

    # Audit log
    res_al = client.get("/api/reports/audit?limit=10", headers=headers)
    assert res_al.status_code == 200
    assert "logs" in res_al.get_json()

    # Evaluation report
    res_ev = client.get("/api/reports/evaluation", headers=headers)
    assert res_ev.status_code == 200


def test_dl_studio_endpoints(client, admin_token):
    headers = {"Authorization": f"Bearer {admin_token}"}
    # Overview
    res_ov = client.get("/api/dl-studio/overview", headers=headers)
    assert res_ov.status_code == 200
    ov_data = res_ov.get_json()
    assert "dl_config" in ov_data
    assert "evaluation" in ov_data

    # Config update
    res_cfg = client.post("/api/dl-studio/config", json={
        "confidence_threshold": 0.72,
        "dl_fusion_alpha": 0.85
    }, headers=headers)
    assert res_cfg.status_code == 200
    assert res_cfg.get_json()["success"] is True

    # Media history
    res_hist = client.get("/api/dl-studio/media-history", headers=headers)
    assert res_hist.status_code == 200
    assert "media_outputs" in res_hist.get_json()


# ==================== 5. WEB FRONTEND VIEW RENDERING TESTS ====================

def test_web_routes_rendering():
    """Verify that all core Flask web views render cleanly without 500 errors."""
    with flask_app.test_client() as web_client:
        # 1. Login page without session
        res_login = web_client.get("/login")
        assert res_login.status_code == 200
        assert b"SafeWatch" in res_login.data

        # 2. Authenticate session
        with web_client.session_transaction() as sess:
            sess["user_id"] = 1
            sess["username"] = "Admin"
            sess["role"] = "admin"
            sess["must_change_password"] = False

        # 3. Test core pages
        pages = [
            "/",
            "/dashboard",
            "/monitor",
            "/alerts",
            "/events",
            "/people",
            "/visitors",
            "/models",
            "/camera-settings",
            "/settings",
            "/storage",
            "/appearance",
            "/reports",
            "/calendar"
        ]
        for page in pages:
            res = web_client.get(page)
            assert res.status_code == 200, f"Page {page} returned status {res.status_code}"
