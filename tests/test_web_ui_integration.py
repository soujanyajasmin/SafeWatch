"""
SafeWatch M7.4 Step 3.2: Web UI Integration Test Suite

Validates:
1. Events page renders successfully (HTTP 200).
2. Dedicated Tripwires filter chip exists in HTML.
3. Movement filter remains available.
4. Direction controls exist (All Directions, IN, OUT).
5. Tripwire detail page renders with IN metadata and badge.
6. Tripwire detail page renders with OUT metadata and badge.
7. Polygon event detail renders without a direction badge.
8. Missing optional metadata does not break template rendering.
9. Alphanumeric track IDs render safely without duplicate hashes.
10. Existing event details, snapshot preview, and camera references remain available.

Uses an isolated temporary SQLite database fixture to guarantee zero writes to LK/safewatch.db.
"""

from datetime import datetime, timezone
from pathlib import Path
import sys
import pytest

# Ensure LK root is in python path
ROOT_DIR = Path(__file__).resolve().parent.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from app.flask_app import flask_app
from app.db.models import init_schema
from app.db.migrations import run_migrations
from app.db.database import execute_query


TEST_EVENTS = [
    # 1. Polygon entry
    {
        "id": 1,
        "type": "entry",
        "camera_id": 1,
        "track_id": 101,
        "confidence": 0.95,
        "snapshot_path": "/static/snapshots/entry_1.jpg",
        "timestamp": "2026-11-10T10:00:00+00:00",
        "status": "new",
        "details": "Alice Smith entered through entry/exit zone",
        "person_id": None,
    },
    # 2. Polygon exit
    {
        "id": 2,
        "type": "exit",
        "camera_id": 1,
        "track_id": 102,
        "confidence": 0.90,
        "snapshot_path": "/static/snapshots/exit_1.jpg",
        "timestamp": "2026-11-10T10:05:00+00:00",
        "status": "new",
        "details": "Alice Smith left through entry/exit zone",
        "person_id": None,
    },
    # 3. Tripwire entry (vehicle with alphanumeric ID in details)
    {
        "id": 3,
        "type": "tripwire_entry",
        "camera_id": 1,
        "track_id": None,
        "confidence": 0.88,
        "snapshot_path": "/static/snapshots/tw_entry_veh.jpg",
        "timestamp": "2026-11-10T10:10:00+00:00",
        "status": "new",
        "details": "Tripwire 'Gate Line' crossed [IN] by vehicle (car) Track #VEH-0005 (conf: 0.88)",
        "person_id": None,
    },
    # 4. Tripwire exit (vehicle with alphanumeric ID in details)
    {
        "id": 4,
        "type": "tripwire_exit",
        "camera_id": 1,
        "track_id": None,
        "confidence": 0.84,
        "snapshot_path": "/static/snapshots/tw_exit_veh.jpg",
        "timestamp": "2026-11-10T10:15:00+00:00",
        "status": "new",
        "details": "Tripwire 'Gate Line' crossed [OUT] by vehicle (truck) Track #VEH-0006 (conf: 0.84)",
        "person_id": None,
    },
    # 5. Missing optional metadata
    {
        "id": 5,
        "type": "tampering",
        "camera_id": 1,
        "track_id": None,
        "confidence": 1.0,
        "snapshot_path": None,
        "timestamp": "2026-11-10T10:20:00+00:00",
        "status": "new",
        "details": None,
        "person_id": None,
    },
]


@pytest.fixture
def isolated_web_db(tmp_path, monkeypatch):
    """Sets up an isolated SQLite database and points Flask app DB paths to it."""
    db_file = tmp_path / "test_web_ui.db"
    db_path = str(db_file)
    init_schema(db_path)
    run_migrations(db_path)

    monkeypatch.setattr("app.db.database.DB_PATH", db_path)
    monkeypatch.setattr("app.config.DB_PATH", db_path)
    monkeypatch.setattr("app.api.flask_api.DB_PATH", db_path)

    now = datetime.now(timezone.utc).isoformat()
    execute_query("""
        INSERT INTO users (id, username, password_hash, role, created_at)
        VALUES (1, 'Admin', 'hash', 'admin', ?)
    """, (now,), db_path=db_path)
    execute_query("""
        INSERT INTO cameras (id, name, source, is_active, created_at)
        VALUES (1, 'Primary Gate Camera', '0', 1, ?)
    """, (now,), db_path=db_path)

    for ev in TEST_EVENTS:
        execute_query("""
            INSERT INTO events (id, type, camera_id, track_id, confidence, snapshot_path, timestamp, status, details, person_id)
            VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
        """, (
            ev["id"], ev["type"], ev["camera_id"], ev["track_id"],
            ev["confidence"], ev["snapshot_path"], ev["timestamp"],
            ev["status"], ev["details"], ev["person_id"]
        ), db_path=db_path)

    return db_path


@pytest.fixture
def auth_client(isolated_web_db):
    """Flask test client with an authenticated session."""
    flask_app.config["TESTING"] = True
    with flask_app.test_client() as client:
        with client.session_transaction() as sess:
            sess["user_id"] = 1
            sess["username"] = "Admin"
            sess["role"] = "admin"
            sess["must_change_password"] = False
        yield client


# ==================== TESTS ====================

def test_events_page_renders_successfully(auth_client):
    """Test 1: Events page loads with HTTP 200 and basic structure."""
    res = auth_client.get("/events")
    assert res.status_code == 200
    html = res.get_data(as_text=True)
    assert "Events & Incident History" in html
    assert "events-timeline-container" in html


def test_tripwires_filter_chip_exists(auth_client):
    """Test 2: Dedicated Tripwires category filter exists in HTML."""
    res = auth_client.get("/events")
    assert res.status_code == 200
    html = res.get_data(as_text=True)
    assert "Tripwires" in html
    assert "setCategory('tripwires', this)" in html


def test_movement_filter_remains_available(auth_client):
    """Test 3: Movement category filter remains present and functional."""
    res = auth_client.get("/events")
    assert res.status_code == 200
    html = res.get_data(as_text=True)
    assert "setCategory('movement', this)" in html
    assert "Movement (All)" in html


def test_direction_controls_exist(auth_client):
    """Test 4: Direction controls (All Directions, IN, OUT) exist in HTML."""
    res = auth_client.get("/events")
    assert res.status_code == 200
    html = res.get_data(as_text=True)
    assert "direction-chips-group" in html
    assert "setDirection('all', this)" in html
    assert "setDirection('IN', this)" in html
    assert "setDirection('OUT', this)" in html
    assert "IN (Entry)" in html
    assert "OUT (Exit)" in html


def test_tripwire_detail_renders_with_in_metadata(auth_client):
    """Test 5: Event detail view for tripwire IN renders directional badge and metadata."""
    res = auth_client.get("/events/3")
    assert res.status_code == 200
    html = res.get_data(as_text=True)
    assert "Tripwire Crossing" in html
    assert "detail-direction" in html
    assert "IN (Entry)" in html
    assert "detail-entity-category" in html
    assert "vehicle" in html.lower()


def test_tripwire_detail_renders_with_out_metadata(auth_client):
    """Test 6: Event detail view for tripwire OUT renders directional badge and metadata."""
    res = auth_client.get("/events/4")
    assert res.status_code == 200
    html = res.get_data(as_text=True)
    assert "Tripwire Crossing" in html
    assert "detail-direction" in html
    assert "OUT (Exit)" in html
    assert "detail-entity-category" in html
    assert "vehicle" in html.lower()


def test_polygon_event_detail_renders_without_direction(auth_client):
    """Test 7: Polygon zone entry detail does NOT render a direction badge."""
    res = auth_client.get("/events/1")
    assert res.status_code == 200
    html = res.get_data(as_text=True)
    assert "detail-direction" not in html
    assert "Alice Smith entered" in html


def test_missing_optional_metadata_does_not_break_template(auth_client):
    """Test 8: Missing optional metadata (None values) renders cleanly without crashing."""
    res = auth_client.get("/events/5")
    assert res.status_code == 200
    html = res.get_data(as_text=True)
    assert "Primary Gate Camera" in html
    assert "N/A" in html


def test_alphanumeric_track_ids_render_correctly(auth_client):
    """Test 9: Alphanumeric tracking ID VEH-0005 renders without double hashes."""
    res = auth_client.get("/events/3")
    assert res.status_code == 200
    html = res.get_data(as_text=True)
    assert "#VEH-0005" in html
    assert "##VEH-0005" not in html


def test_existing_event_details_and_snapshot_remain_available(auth_client):
    """Test 10: Existing event details, camera references, and snapshot path are preserved."""
    res = auth_client.get("/events/3")
    assert res.status_code == 200
    html = res.get_data(as_text=True)
    assert "Primary Gate Camera" in html
    assert "/static/snapshots/tw_entry_veh.jpg" in html
    assert "Gate Line" in html
