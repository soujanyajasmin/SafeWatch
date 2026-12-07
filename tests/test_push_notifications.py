"""
SafeWatch Firebase Push Notification (FCM) Backend Test Suite
Validates Migration 4 (`device_tokens`), REST API endpoints, auth enforcement,
graceful fallback when firebase-admin or credentials are unconfigured, and mocked dispatch.
"""

from datetime import datetime, timezone
from pathlib import Path
import sys
import types
from unittest.mock import MagicMock, patch
import pytest

ROOT_DIR = Path(__file__).resolve().parent.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from app.flask_app import flask_app
from app.db.models import init_schema
from app.db.migrations import run_migrations
from app.db.database import execute_query, fetch_all
from app.api.auth import generate_auth_token
from app.api import push_notifier


@pytest.fixture
def isolated_push_db(tmp_path, monkeypatch):
    db_file = tmp_path / "test_push.db"
    db_path = str(db_file)
    init_schema(db_path)
    run_migrations(db_path)

    monkeypatch.setattr("app.db.database.DB_PATH", db_path)
    monkeypatch.setattr("app.config.DB_PATH", db_path)
    monkeypatch.setattr("app.api.flask_api.DB_PATH", db_path)
    monkeypatch.setattr(push_notifier, "_firebase_app", None)
    monkeypatch.setattr(push_notifier, "_init_error", None)

    now = datetime.now(timezone.utc).isoformat()
    execute_query(
        "INSERT INTO users (id, username, password_hash, role, must_change_password, created_at) VALUES (1, 'Admin', 'hash', 'admin', 0, ?)",
        (now,),
        db_path=db_path,
    )
    return db_path


@pytest.fixture
def client(isolated_push_db):
    flask_app.config["TESTING"] = True
    with flask_app.test_client() as c:
        yield c


def test_device_token_endpoints_require_auth(client):
    assert client.get("/api/notifications/status").status_code == 401
    assert client.post("/api/notifications/device-token", json={"token": "a" * 32}).status_code == 401
    assert client.delete("/api/notifications/device-token", json={"token": "a" * 32}).status_code == 401


def test_register_status_and_unregister_device_token(client, isolated_push_db):
    token = generate_auth_token(user_id=1, role="admin", username="Admin")
    headers = {"Authorization": f"Bearer {token}"}

    # Register
    fcm_token = "fcm_device_token_example_1234567890"
    res = client.post(
        "/api/notifications/device-token",
        headers=headers,
        json={"token": fcm_token, "platform": "android"},
    )
    assert res.status_code == 201
    data = res.get_json()
    assert data["registered"] is True
    assert data["platform"] == "android"

    # Status reflects 1 registered device
    st = client.get("/api/notifications/status", headers=headers)
    assert st.status_code == 200
    st_data = st.get_json()
    assert st_data["registered_devices"] == 1
    assert "sdk_installed" in st_data

    # Invalid short token rejected
    bad = client.post(
        "/api/notifications/device-token",
        headers=headers,
        json={"token": "short", "platform": "android"},
    )
    assert bad.status_code == 400

    # Invalid platform rejected
    bad_plat = client.post(
        "/api/notifications/device-token",
        headers=headers,
        json={"token": fcm_token, "platform": "blackberry"},
    )
    assert bad_plat.status_code == 400

    # Unregister
    rem = client.delete(
        "/api/notifications/device-token",
        headers=headers,
        json={"token": fcm_token},
    )
    assert rem.status_code == 200
    assert rem.get_json()["removed"] is True

    rows = fetch_all("SELECT * FROM device_tokens", (), isolated_push_db)
    assert len(rows) == 0


def test_send_push_alert_graceful_skip_when_unconfigured(isolated_push_db):
    push_notifier.register_device_token(1, "fcm_token_offline_1234567890", "ios", db_path=isolated_push_db)
    result = push_notifier.send_push_alert(
        {"alert_id": 1, "event_id": 2, "type": "unknown_person", "title": "Alert", "details": "Test"},
        db_path=isolated_push_db,
    )
    assert result["skipped"] is True
    assert result["sent"] == 0


def test_send_push_alert_mocked_firebase_dispatch_and_pruning(isolated_push_db):
    valid_tok = "fcm_valid_token_1234567890"
    stale_tok = "fcm_stale_token_1234567890"
    push_notifier.register_device_token(1, valid_tok, "android", db_path=isolated_push_db)
    push_notifier.register_device_token(1, stale_tok, "android", db_path=isolated_push_db)

    class UnregisteredError(Exception):
        pass

    fake_resp_ok = MagicMock(success=True, exception=None)
    fake_resp_stale = MagicMock(success=False, exception=UnregisteredError("Token unregistered"))
    fake_batch = MagicMock(success_count=1, failure_count=1, responses=[fake_resp_ok, fake_resp_stale])

    fake_messaging = types.SimpleNamespace(
        Notification=lambda title, body: {"title": title, "body": body},
        MulticastMessage=lambda notification, data, tokens: {"notification": notification, "data": data, "tokens": tokens},
        send_each_for_multicast=MagicMock(return_value=fake_batch),
    )
    fake_fb = types.SimpleNamespace(messaging=fake_messaging)

    with patch.object(push_notifier, "initialize_firebase", return_value=True), \
         patch.dict(sys.modules, {"firebase_admin": fake_fb, "firebase_admin.messaging": fake_messaging}):
        res = push_notifier.send_push_alert(
            {
                "alert_id": 7,
                "event_id": 11,
                "type": "tripwire_entry",
                "title": "Tripwire Crossing: Main Gate",
                "severity": "important",
                "details": "Car crossed Main Gate [IN]",
            },
            db_path=isolated_push_db,
        )

    assert res["skipped"] is False
    assert res["sent"] == 1
    assert res["failed"] == 1
    assert res["pruned"] == 1

    remaining = [r["token"] for r in push_notifier.list_active_tokens(isolated_push_db)]
    assert remaining == [valid_tok]
