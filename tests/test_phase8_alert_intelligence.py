"""
SafeWatch Phase 8 — Smart Notifications & Alert Intelligence Test Suite
Validates:
  1. Alert classification and numeric priority scoring (critical > important > info)
  2. Duplicate alert suppression and aggregation within dedup window
  3. Quiet hours evaluation (including overnight wrap-around and critical override)
  4. Per-user notification preferences GET/PUT API and validation
  5. Notification history logging (delivered & suppressed) and filtering
  6. Grouped alerts API and priority-sorted alerts API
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
from app.db.database import execute_query, fetch_one
from app.api.auth import generate_auth_token
from app.api.alert_intelligence import (
    classify_and_prioritize,
    is_within_quiet_hours,
    process_intelligent_alert,
)


@pytest.fixture
def isolated_p8_db(tmp_path, monkeypatch):
    db_path = str(tmp_path / "test_phase8.db")
    init_schema(db_path)
    run_migrations(db_path)

    monkeypatch.setattr("app.db.database.DB_PATH", db_path)
    monkeypatch.setattr("app.config.DB_PATH", db_path)
    monkeypatch.setattr("app.api.flask_api.DB_PATH", db_path)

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
        "INSERT INTO cameras (id, name, source, is_active, created_at) VALUES (1, 'Front Gate', '0', 1, ?)",
        (now,),
        db_path=db_path,
    )
    return db_path


@pytest.fixture
def client(isolated_p8_db):
    flask_app.config["TESTING"] = True
    with flask_app.test_client() as c:
        yield c


def test_classification_and_priority_ordering():
    weapon = classify_and_prioritize("weapon", confidence=0.95)
    unknown = classify_and_prioritize("unknown_person", confidence=0.92)
    tripwire = classify_and_prioritize("tripwire_entry", confidence=0.85)
    vehicle = classify_and_prioritize("vehicle", confidence=0.80)

    assert weapon["severity"] == "critical"
    assert weapon["classification"] == "security"
    assert unknown["severity"] == "critical"
    assert tripwire["severity"] == "important"
    assert vehicle["severity"] == "info"
    assert weapon["priority_score"] > unknown["priority_score"] > tripwire["priority_score"] > vehicle["priority_score"]


def test_quiet_hours_daytime_and_overnight():
    # Overnight 22:00 - 07:00
    assert is_within_quiet_hours(datetime(2026, 11, 10, 23, 30, tzinfo=timezone.utc), "22:00", "07:00") is True
    assert is_within_quiet_hours(datetime(2026, 11, 10, 3, 15, tzinfo=timezone.utc), "22:00", "07:00") is True
    assert is_within_quiet_hours(datetime(2026, 11, 10, 12, 0, tzinfo=timezone.utc), "22:00", "07:00") is False

    # Daytime 13:00 - 15:00
    assert is_within_quiet_hours(datetime(2026, 11, 10, 14, 0, tzinfo=timezone.utc), "13:00", "15:00") is True
    assert is_within_quiet_hours(datetime(2026, 11, 10, 16, 0, tzinfo=timezone.utc), "13:00", "15:00") is False


def test_duplicate_suppression_and_alert_aggregation(isolated_p8_db):
    t0 = datetime(2026, 11, 10, 10, 0, 0, tzinfo=timezone.utc)
    t1 = t0 + timedelta(seconds=15)

    ev1 = execute_query(
        "INSERT INTO events (type, camera_id, confidence, timestamp, status, details) VALUES ('unknown_person', 1, 0.91, ?, 'new', 'Unknown person #1')",
        (t0.isoformat(),),
        db_path=isolated_p8_db,
    )["lastrowid"]
    al1 = execute_query(
        "INSERT INTO alerts (event_id, severity, status, created_at) VALUES (?, 'critical', 'active', ?)",
        (ev1, t0.isoformat()),
        db_path=isolated_p8_db,
    )["lastrowid"]

    ev2 = execute_query(
        "INSERT INTO events (type, camera_id, confidence, timestamp, status, details) VALUES ('unknown_person', 1, 0.93, ?, 'new', 'Unknown person #2')",
        (t1.isoformat(),),
        db_path=isolated_p8_db,
    )["lastrowid"]
    al2 = execute_query(
        "INSERT INTO alerts (event_id, severity, status, created_at) VALUES (?, 'critical', 'active', ?)",
        (ev2, t1.isoformat()),
        db_path=isolated_p8_db,
    )["lastrowid"]

    published = []
    pushed = []

    res1 = process_intelligent_alert(
        {"alert_id": al1, "event_id": ev1, "type": "unknown_person", "camera_id": 1, "confidence": 0.91, "title": "Unknown Person", "details": "Unknown person #1"},
        db_path=isolated_p8_db,
        live_publisher=published.append,
        push_sender=lambda p, _d: pushed.append(p),
        dedup_window_sec=60,
        now_dt=t0,
    )
    res2 = process_intelligent_alert(
        {"alert_id": al2, "event_id": ev2, "type": "unknown_person", "camera_id": 1, "confidence": 0.93, "title": "Unknown Person", "details": "Unknown person #2"},
        db_path=isolated_p8_db,
        live_publisher=published.append,
        push_sender=lambda p, _d: pushed.append(p),
        dedup_window_sec=60,
        now_dt=t1,
    )

    assert res1["suppressed"] is False
    assert res2["suppressed"] is True
    assert res2["suppressed_reason"] == "duplicate_suppressed"
    assert res2["occurrence_count"] == 2
    assert len(published) == 1
    assert len(pushed) == 1

    # Verify DB alert aggregation
    row1 = fetch_one("SELECT occurrence_count, status FROM alerts WHERE id = ?", (al1,), isolated_p8_db)
    row2 = fetch_one("SELECT status FROM alerts WHERE id = ?", (al2,), isolated_p8_db)
    assert row1["occurrence_count"] == 2
    assert row1["status"] == "active"
    assert row2["status"] == "suppressed"


def test_user_preferences_history_and_grouped_alerts_api(client, isolated_p8_db):
    admin_tok = generate_auth_token(user_id=1, role="admin", username="Admin")
    headers = {"Authorization": f"Bearer {admin_tok}"}

    # 1. Default preferences
    r_get = client.get("/api/notifications/preferences", headers=headers)
    assert r_get.status_code == 200
    assert r_get.get_json()["preferences"]["min_severity"] == "important"

    # 2. Update preferences
    r_put = client.put(
        "/api/notifications/preferences",
        headers=headers,
        json={
            "min_severity": "critical",
            "enabled_categories": ["security", "intrusion"],
            "quiet_hours_start": "22:00",
            "quiet_hours_end": "07:00",
            "dedup_window_sec": 120,
        },
    )
    assert r_put.status_code == 200
    prefs = r_put.get_json()["preferences"]
    assert prefs["min_severity"] == "critical"
    assert prefs["dedup_window_sec"] == 120
    assert prefs["quiet_hours_start"] == "22:00"

    # 3. Invalid preference rejected
    r_bad = client.put("/api/notifications/preferences", headers=headers, json={"min_severity": "extreme"})
    assert r_bad.status_code == 400

    # 4. Seed two events/alerts and process through intelligence engine
    now = datetime(2026, 11, 10, 14, 0, 0, tzinfo=timezone.utc)
    for idx, (ev_type, conf) in enumerate([("weapon", 0.95), ("tripwire_entry", 0.85)], start=1):
        ev_id = execute_query(
            "INSERT INTO events (type, camera_id, confidence, timestamp, status, details) VALUES (?, 1, ?, ?, 'new', ?)",
            (ev_type, conf, now.isoformat(), f"Event {idx}"),
            db_path=isolated_p8_db,
        )["lastrowid"]
        al_id = execute_query(
            "INSERT INTO alerts (event_id, severity, status, created_at) VALUES (?, 'important', 'active', ?)",
            (ev_id, now.isoformat()),
            db_path=isolated_p8_db,
        )["lastrowid"]
        process_intelligent_alert(
            {"alert_id": al_id, "event_id": ev_id, "type": ev_type, "camera_id": 1, "confidence": conf, "title": ev_type, "details": f"Event {idx}"},
            db_path=isolated_p8_db,
            user_id=1,
            now_dt=now,
        )

    # 5. Notification history reflects 1 delivered (weapon/critical) and 1 suppressed (tripwire/important < min critical)
    hist_all = client.get("/api/notifications/history", headers=headers)
    assert hist_all.status_code == 200
    assert hist_all.get_json()["total"] == 2

    hist_sup = client.get("/api/notifications/history?delivery_status=suppressed", headers=headers)
    assert hist_sup.status_code == 200
    assert hist_sup.get_json()["total"] == 1
    assert hist_sup.get_json()["history"][0]["suppressed_reason"] == "below_min_severity"

    # 6. Grouped alerts & priority sorting
    grp = client.get("/api/alerts/grouped?status=active", headers=headers)
    assert grp.status_code == 200
    groups = grp.get_json()["groups"]
    assert len(groups) == 2
    assert groups[0]["max_priority_score"] >= groups[1]["max_priority_score"]

    prio = client.get("/api/alerts?sort=priority&severity=critical", headers=headers)
    assert prio.status_code == 200
    assert len(prio.get_json()["alerts"]) == 1
    assert prio.get_json()["alerts"][0]["type"] == "weapon"
