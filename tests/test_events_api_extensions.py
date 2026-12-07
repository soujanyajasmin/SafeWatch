"""
SafeWatch M7.4 Step 2: Events API & Event Serialization Extensions Test Suite

Validates:
1. Movement filter includes polygon entry/exit events.
2. Movement filter includes tripwire entry/exit events.
3. Dedicated tripwires filter returns only tripwire events.
4. Direction=IN returns tripwire_entry events.
5. Direction=OUT returns tripwire_exit events.
6. Direction filtering works with other existing filters (category, camera_id, search, limit/offset).
7. Unsupported direction values follow the API's established error response (HTTP 400).
8. Existing category filters remain unchanged (people, unknown, vehicles, animals, objects).
9. Existing response fields remain backward compatible and alphanumeric tracking IDs are preserved.
10. Missing optional metadata does not cause serialization failures.
"""

from datetime import datetime, timezone
import json
from pathlib import Path
import sqlite3
import sys
import pytest

# Ensure LK root is in python path
ROOT_DIR = Path(__file__).resolve().parent.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from app.flask_app import flask_app
from app.db.models import init_schema
from app.db.migrations import run_migrations
from app.db.database import execute_query, fetch_all, fetch_one
from app.api.flask_api import serialize_event_dict


SAMPLE_EVENTS = [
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
        "person_id": 1,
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
        "details": "Unknown person left through entry/exit zone",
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
    # 5. Tripwire entry (person with numeric track ID)
    {
        "id": 5,
        "type": "tripwire_entry",
        "camera_id": 2,
        "track_id": 105,
        "confidence": 0.96,
        "snapshot_path": "/static/snapshots/tw_entry_per.jpg",
        "timestamp": "2026-11-10T10:20:00+00:00",
        "status": "new",
        "details": "Tripwire 'Back Gate Line' crossed [IN] by person (person) Track #105 (conf: 0.96)",
        "person_id": None,
    },
    # 6. Tripwire exit (person with numeric track ID)
    {
        "id": 6,
        "type": "tripwire_exit",
        "camera_id": 2,
        "track_id": 106,
        "confidence": 0.92,
        "snapshot_path": "/static/snapshots/tw_exit_per.jpg",
        "timestamp": "2026-11-10T10:25:00+00:00",
        "status": "new",
        "details": "Tripwire 'Back Gate Line' crossed [OUT] by person (person) Track #106 (conf: 0.92)",
        "person_id": None,
    },
    # 7. Known person
    {
        "id": 7,
        "type": "known_person",
        "camera_id": 1,
        "track_id": 107,
        "confidence": 0.98,
        "snapshot_path": "/static/snapshots/alice.jpg",
        "timestamp": "2026-11-10T10:30:00+00:00",
        "status": "new",
        "details": "Recognized Alice Smith (resident)",
        "person_id": 1,
    },
    # 8. Unknown person
    {
        "id": 8,
        "type": "unknown_person",
        "camera_id": 1,
        "track_id": 108,
        "confidence": 0.45,
        "snapshot_path": "/static/snapshots/unknown.jpg",
        "timestamp": "2026-11-10T10:35:00+00:00",
        "status": "new",
        "details": "Unknown person confirmed at 45.0% detection confidence (Track #108)",
        "person_id": None,
    },
    # 9. Vehicle detection (object tracker with numeric ID in col, alphanumeric in details)
    {
        "id": 9,
        "type": "vehicle",
        "camera_id": 1,
        "track_id": 1,
        "confidence": 0.91,
        "snapshot_path": "/static/snapshots/car.jpg",
        "timestamp": "2026-11-10T10:40:00+00:00",
        "status": "new",
        "details": "Detected car (Track #VEH-0001)",
        "person_id": None,
    },
    # 10. Animal detection
    {
        "id": 10,
        "type": "animal",
        "camera_id": 2,
        "track_id": 2,
        "confidence": 0.89,
        "snapshot_path": "/static/snapshots/dog.jpg",
        "timestamp": "2026-11-10T10:45:00+00:00",
        "status": "new",
        "details": "Detected dog (Track #ANM-0002)",
        "person_id": None,
    },
    # 11. Object detection
    {
        "id": 11,
        "type": "object",
        "camera_id": 1,
        "track_id": 3,
        "confidence": 0.83,
        "snapshot_path": "/static/snapshots/bag.jpg",
        "timestamp": "2026-11-10T10:50:00+00:00",
        "status": "new",
        "details": "Detected backpack (Track #OBJ-0003)",
        "person_id": None,
    },
    # 12. Minimal event with missing optional metadata
    {
        "id": 12,
        "type": "tampering",
        "camera_id": 1,
        "track_id": None,
        "confidence": 1.0,
        "snapshot_path": None,
        "timestamp": "2026-11-10T10:55:00+00:00",
        "status": "new",
        "details": None,
        "person_id": None,
    },
]


@pytest.fixture
def isolated_events_db(tmp_path, monkeypatch):
    """Sets up an isolated database populated with sample events and redirects Flask app to it."""
    db_file = tmp_path / "test_events_api.db"
    db_path = str(db_file)
    init_schema(db_path)
    run_migrations(db_path)

    # Monkeypatch all DB_PATH references to point to isolated DB
    monkeypatch.setattr("app.db.database.DB_PATH", db_path)
    monkeypatch.setattr("app.config.DB_PATH", db_path)
    monkeypatch.setattr("app.api.flask_api.DB_PATH", db_path)

    # Insert test admin user, cameras, and persons
    now = datetime.now(timezone.utc).isoformat()
    execute_query("""
        INSERT INTO users (id, username, password_hash, role, created_at)
        VALUES (1, 'admin', 'dummy_hash', 'admin', ?)
    """, (now,), db_path=db_path)
    execute_query("INSERT INTO cameras (id, name, source, is_active, created_at) VALUES (1, 'Front Entrance', '0', 1, ?)", (now,), db_path=db_path)
    execute_query("INSERT INTO cameras (id, name, source, is_active, created_at) VALUES (2, 'Back Gate', '1', 1, ?)", (now,), db_path=db_path)
    execute_query("INSERT INTO persons (id, name, consent_timestamp, created_at, category) VALUES (1, 'Alice Smith', ?, ?, 'resident')", (now, now), db_path=db_path)

    # Insert sample events
    for ev in SAMPLE_EVENTS:
        execute_query("""
            INSERT INTO events (id, type, camera_id, track_id, confidence, snapshot_path, timestamp, status, details, person_id)
            VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
        """, (
            ev["id"], ev["type"], ev["camera_id"], ev["track_id"],
            ev["confidence"], ev["snapshot_path"], ev["timestamp"],
            ev["status"], ev["details"], ev["person_id"]
        ), db_path=db_path)

    return db_path


from app.api.auth import generate_auth_token


class AuthTestClient:
    """Convenience wrapper that automatically injects Bearer token into all requests."""
    def __init__(self, test_client, token):
        self._client = test_client
        self._headers = {"Authorization": f"Bearer {token}"}

    def get(self, *args, **kwargs):
        headers = kwargs.pop("headers", {})
        merged = {**self._headers, **headers}
        return self._client.get(*args, headers=merged, **kwargs)

    def post(self, *args, **kwargs):
        headers = kwargs.pop("headers", {})
        merged = {**self._headers, **headers}
        return self._client.post(*args, headers=merged, **kwargs)


@pytest.fixture
def client(isolated_events_db):
    flask_app.config["TESTING"] = True
    token = generate_auth_token(1, "admin", "admin")
    with flask_app.test_client() as c:
        yield AuthTestClient(c, token)


# ==================== 1. MOVEMENT FILTER INCLUDES POLYGON ENTRY/EXIT ====================

def test_movement_filter_includes_polygon_events(client):
    """Verify category=movement includes polygon entry and exit events."""
    res = client.get("/api/events?category=movement")
    assert res.status_code == 200
    data = res.get_json()
    assert "events" in data
    event_ids = [e["id"] for e in data["events"]]
    event_types = {e["type"] for e in data["events"]}

    # Polygon entry (id 1) and exit (id 2) must be present
    assert 1 in event_ids, "Polygon entry event (ID 1) must be in movement results"
    assert 2 in event_ids, "Polygon exit event (ID 2) must be in movement results"
    assert "entry" in event_types
    assert "exit" in event_types


# ==================== 2. MOVEMENT FILTER INCLUDES TRIPWIRE ENTRY/EXIT ====================

def test_movement_filter_includes_tripwire_events(client):
    """Verify category=movement includes directional tripwire events alongside polygon movement."""
    res = client.get("/api/events?category=movement")
    assert res.status_code == 200
    data = res.get_json()
    event_ids = [e["id"] for e in data["events"]]
    event_types = {e["type"] for e in data["events"]}

    # Tripwire entry (IDs 3, 5) and exit (IDs 4, 6) must be present
    assert 3 in event_ids, "Tripwire vehicle entry (ID 3) must be in movement results"
    assert 4 in event_ids, "Tripwire vehicle exit (ID 4) must be in movement results"
    assert 5 in event_ids, "Tripwire person entry (ID 5) must be in movement results"
    assert 6 in event_ids, "Tripwire person exit (ID 6) must be in movement results"
    assert "tripwire_entry" in event_types
    assert "tripwire_exit" in event_types

    # Non-movement events must NOT be included
    for non_mv_id in [7, 8, 9, 10, 11, 12]:
        assert non_mv_id not in event_ids, f"Non-movement event ID {non_mv_id} should not be in movement results"


# ==================== 3. DEDICATED TRIPWIRES FILTER ====================

def test_tripwires_filter_returns_only_tripwire_events(client):
    """Verify category=tripwires returns ONLY tripwire_entry and tripwire_exit events."""
    res = client.get("/api/events?category=tripwires")
    assert res.status_code == 200
    data = res.get_json()
    event_ids = [e["id"] for e in data["events"]]

    # Must contain all tripwires
    assert set(event_ids) == {3, 4, 5, 6}

    # Polygon entry/exit must NOT be present in tripwires filter
    assert 1 not in event_ids
    assert 2 not in event_ids

    # Singular alias category=tripwire must also work
    res_singular = client.get("/api/events?category=tripwire")
    assert res_singular.status_code == 200
    data_singular = res_singular.get_json()
    assert [e["id"] for e in data_singular["events"]] == event_ids


# ==================== 4. DIRECTION=IN FILTER ====================

def test_direction_in_filter(client):
    """Verify direction=IN returns tripwire_entry events case-insensitively."""
    # Test uppercase
    res_upper = client.get("/api/events?direction=IN")
    assert res_upper.status_code == 200
    data_upper = res_upper.get_json()
    events = data_upper["events"]
    assert len(events) == 2
    assert {e["id"] for e in events} == {3, 5}
    for e in events:
        assert e["type"] == "tripwire_entry"
        assert e["direction"] == "IN"
        assert e["is_tripwire"] is True

    # Test lowercase
    res_lower = client.get("/api/events?direction=in")
    assert res_lower.status_code == 200
    assert {e["id"] for e in res_lower.get_json()["events"]} == {3, 5}

    # Test mixed case with whitespace
    res_mixed = client.get("/api/events?direction=%20In%20")
    assert res_mixed.status_code == 200
    assert {e["id"] for e in res_mixed.get_json()["events"]} == {3, 5}


# ==================== 5. DIRECTION=OUT FILTER ====================

def test_direction_out_filter(client):
    """Verify direction=OUT returns tripwire_exit events case-insensitively."""
    # Test uppercase
    res_upper = client.get("/api/events?direction=OUT")
    assert res_upper.status_code == 200
    data_upper = res_upper.get_json()
    events = data_upper["events"]
    assert len(events) == 2
    assert {e["id"] for e in events} == {4, 6}
    for e in events:
        assert e["type"] == "tripwire_exit"
        assert e["direction"] == "OUT"
        assert e["is_tripwire"] is True

    # Test lowercase
    res_lower = client.get("/api/events?direction=out")
    assert res_lower.status_code == 200
    assert {e["id"] for e in res_lower.get_json()["events"]} == {4, 6}


# ==================== 6. DIRECTION COMBINED WITH EXISTING FILTERS ====================

def test_direction_combined_with_category_and_camera(client):
    """Verify direction filtering composes cleanly with category, camera_id, and search."""
    # Movement + IN -> IDs 3, 5
    res1 = client.get("/api/events?category=movement&direction=IN")
    assert res1.status_code == 200
    assert {e["id"] for e in res1.get_json()["events"]} == {3, 5}

    # Tripwires + OUT -> IDs 4, 6
    res2 = client.get("/api/events?category=tripwires&direction=OUT")
    assert res2.status_code == 200
    assert {e["id"] for e in res2.get_json()["events"]} == {4, 6}

    # Camera 1 + IN -> ID 3 only (ID 5 is on camera 2)
    res3 = client.get("/api/events?camera_id=1&direction=IN")
    assert res3.status_code == 200
    events3 = res3.get_json()["events"]
    assert len(events3) == 1
    assert events3[0]["id"] == 3

    # Camera 2 + OUT -> ID 6 only
    res4 = client.get("/api/events?camera_id=2&direction=OUT")
    assert res4.status_code == 200
    events4 = res4.get_json()["events"]
    assert len(events4) == 1
    assert events4[0]["id"] == 6

    # Search 'truck' + OUT -> ID 4 only
    res5 = client.get("/api/events?search=truck&direction=OUT")
    assert res5.status_code == 200
    events5 = res5.get_json()["events"]
    assert len(events5) == 1
    assert events5[0]["id"] == 4

    # Conflicting filter: type=tripwire_entry & direction=OUT -> 0 results
    res6 = client.get("/api/events?type=tripwire_entry&direction=OUT")
    assert res6.status_code == 200
    assert len(res6.get_json()["events"]) == 0

    # Pagination: limit=1, offset=0 with direction=IN -> 1 event
    res7 = client.get("/api/events?direction=IN&limit=1&offset=0")
    assert res7.status_code == 200
    assert len(res7.get_json()["events"]) == 1


# ==================== 7. UNSUPPORTED DIRECTION VALUES (ERROR 400) ====================

def test_unsupported_direction_values_return_400(client):
    """Verify invalid direction parameters return HTTP 400 Bad Request."""
    invalid_directions = ["LEFT", "RIGHT", "UP", "DOWN", "BIDIRECTIONAL", "123", "none"]
    for bad_dir in invalid_directions:
        res = client.get(f"/api/events?direction={bad_dir}")
        assert res.status_code == 400, f"Expected 400 for direction={bad_dir}, got {res.status_code}"

    # Empty string or omitted direction must NOT error and return all events
    res_empty = client.get("/api/events?direction=")
    assert res_empty.status_code == 200
    assert len(res_empty.get_json()["events"]) == 12

    res_none = client.get("/api/events")
    assert res_none.status_code == 200
    assert len(res_none.get_json()["events"]) == 12


# ==================== 8. EXISTING CATEGORY FILTERS PRESERVATION ====================

def test_existing_category_filters_remain_unchanged(client):
    """Verify people, unknown, vehicles, animals, objects categories continue working exactly as before."""
    # People: known_person (7), unknown_person (8)
    res_people = client.get("/api/events?category=people")
    assert res_people.status_code == 200
    assert {e["id"] for e in res_people.get_json()["events"]} == {7, 8}

    # Unknown: unknown_person (8)
    res_unknown = client.get("/api/events?category=unknown")
    assert res_unknown.status_code == 200
    assert {e["id"] for e in res_unknown.get_json()["events"]} == {8}

    # Vehicles: vehicle (9)
    res_veh = client.get("/api/events?category=vehicles")
    assert res_veh.status_code == 200
    assert {e["id"] for e in res_veh.get_json()["events"]} == {9}

    # Animals: animal (10)
    res_anm = client.get("/api/events?category=animals")
    assert res_anm.status_code == 200
    assert {e["id"] for e in res_anm.get_json()["events"]} == {10}

    # Objects: object (11)
    res_obj = client.get("/api/events?category=objects")
    assert res_obj.status_code == 200
    assert {e["id"] for e in res_obj.get_json()["events"]} == {11}


# ==================== 9. BACKWARD COMPATIBILITY & SERIALIZATION ====================

def test_backward_compatibility_and_metadata_serialization(client):
    """Verify all existing fields are preserved, new metadata is added, and alphanumeric IDs are preserved."""
    res = client.get("/api/events?limit=20")
    assert res.status_code == 200
    events = {e["id"]: e for e in res.get_json()["events"]}

    # Check vehicle tripwire entry (ID 3)
    ev3 = events[3]
    assert ev3["id"] == 3
    assert ev3["type"] == "tripwire_entry"
    assert ev3["camera_id"] == 1
    assert ev3["camera_name"] == "Front Entrance"
    assert ev3["confidence"] == 0.88
    assert ev3["status"] == "new"
    assert ev3["snapshot_path"] == "/static/snapshots/tw_entry_veh.jpg"
    assert ev3["details"] == "Tripwire 'Gate Line' crossed [IN] by vehicle (car) Track #VEH-0005 (conf: 0.88)"
    # Extended metadata:
    assert ev3["is_tripwire"] is True
    assert ev3["direction"] == "IN"
    assert ev3["entity_category"] == "vehicle"
    assert ev3["track_id"] == "VEH-0005", "Alphanumeric tracking ID VEH-0005 must be preserved"

    # Check vehicle tripwire exit (ID 4)
    ev4 = events[4]
    assert ev4["is_tripwire"] is True
    assert ev4["direction"] == "OUT"
    assert ev4["entity_category"] == "vehicle"
    assert ev4["track_id"] == "VEH-0006"

    # Check person tripwire entry (ID 5)
    ev5 = events[5]
    assert ev5["is_tripwire"] is True
    assert ev5["direction"] == "IN"
    assert ev5["entity_category"] == "person"
    assert ev5["track_id"] == 105

    # Check polygon entry (ID 1)
    ev1 = events[1]
    assert ev1["is_tripwire"] is False
    assert ev1["direction"] is None
    assert ev1["entity_category"] == "person"
    assert ev1["track_id"] == 101

    # Check object detection (ID 9)
    ev9 = events[9]
    assert ev9["is_tripwire"] is False
    assert ev9["direction"] is None
    assert ev9["entity_category"] == "vehicle"
    assert ev9["track_id"] == "VEH-0001", "Alphanumeric track ID VEH-0001 must be preserved from details"

    # Test detail endpoint /api/events/<id>
    res_det = client.get("/api/events/3")
    assert res_det.status_code == 200
    det = res_det.get_json()["event"]
    assert det["id"] == 3
    assert det["is_tripwire"] is True
    assert det["direction"] == "IN"
    assert det["entity_category"] == "vehicle"
    assert det["track_id"] == "VEH-0005"


# ==================== 10. ROBUSTNESS WITH MISSING/NULL METADATA ====================

def test_missing_optional_metadata_robustness(client):
    """Verify missing optional metadata (None/null values) does not crash serialization."""
    # ID 12 has details=None, track_id=None, snapshot_path=None
    res = client.get("/api/events/12")
    assert res.status_code == 200
    ev12 = res.get_json()["event"]
    assert ev12["id"] == 12
    assert ev12["type"] == "tampering"
    assert ev12["details"] is None
    assert ev12["is_tripwire"] is False
    assert ev12["direction"] is None
    assert ev12["entity_category"] is None
    assert ev12["track_id"] is None
    assert ev12["confidence"] == 1.0

    # Direct unit test on serialize_event_dict edge cases
    assert serialize_event_dict(None) is None
    assert serialize_event_dict("not-a-dict") == "not-a-dict"
    empty = serialize_event_dict({})
    assert empty["is_tripwire"] is False
    assert empty["direction"] is None
    assert empty["entity_category"] is None
    assert empty["track_id"] is None
    assert empty["confidence"] is None


# ==================== 11. M7.4 STEP 5.2 API-TO-FLUTTER COMPATIBILITY & LIVE PIPELINE FORMAT ====================

def test_live_pipeline_event_format_and_known_limitation(client, isolated_events_db):
    """
    Validates API serialization behavior on actual live vision pipeline event format:
      Car (Track #VEH-0005) crossed Perimeter Line [IN]
      Person (Track #10) crossed Front Gate [OUT]
      Dog (Track #ANI-0002) crossed Back Gate [IN]
      Backpack (Track #OBJ-0003) crossed Side Gate [OUT]

    Verifies:
      - is_tripwire is True
      - direction is 'IN' / 'OUT'
      - track_id is extracted accurately ('VEH-0005', 10, 'ANI-0002', 'OBJ-0003')
      - entity_category is accurately resolved for live pipeline strings
      - Flutter-compatible payload structure
    """
    now = datetime.now(timezone.utc).isoformat()
    # Insert live pipeline formatted events
    live_rows = [
        (201, "tripwire_entry", 1, None, 0.89, "/static/snapshots/tw_car.jpg", now, "new",
         "Car (Track #VEH-0005) crossed Perimeter Line [IN]", None),
        (202, "tripwire_exit", 2, 10, 0.94, "/static/snapshots/tw_per.jpg", now, "new",
         "Person (Track #10) crossed Front Gate [OUT]", None),
        (203, "tripwire_entry", 1, None, 0.85, "/static/snapshots/tw_dog.jpg", now, "new",
         "Dog (Track #ANI-0002) crossed Back Gate [IN]", None),
        (204, "tripwire_exit", 2, None, 0.81, "/static/snapshots/tw_obj.jpg", now, "new",
         "Backpack (Track #OBJ-0003) crossed Side Gate [OUT]", None),
    ]
    for row in live_rows:
        execute_query("""
            INSERT INTO events (id, type, camera_id, track_id, confidence, snapshot_path, timestamp, status, details, person_id)
            VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
        """, row, db_path=isolated_events_db)

    # Query via GET /api/events
    res = client.get("/api/events?category=tripwires")
    assert res.status_code == 200
    events = {e["id"]: e for e in res.get_json()["events"]}
    assert {201, 202, 203, 204}.issubset(events.keys())

    # 1. Car crossing IN
    e201 = events[201]
    assert e201["type"] == "tripwire_entry"
    assert e201["is_tripwire"] is True
    assert e201["direction"] == "IN"
    assert e201["track_id"] == "VEH-0005", "Alphanumeric track ID must be extracted from details"
    assert e201["confidence"] == 0.89
    assert e201["entity_category"] == "vehicle"

    # 2. Person crossing OUT
    e202 = events[202]
    assert e202["type"] == "tripwire_exit"
    assert e202["is_tripwire"] is True
    assert e202["direction"] == "OUT"
    assert e202["track_id"] == 10
    assert e202["confidence"] == 0.94
    assert e202["entity_category"] == "person"

    # 3. Animal crossing IN
    e203 = events[203]
    assert e203["track_id"] == "ANI-0002"
    assert e203["entity_category"] == "animal"

    # 4. Object crossing OUT
    e204 = events[204]
    assert e204["track_id"] == "OBJ-0003"
    assert e204["entity_category"] == "object"


def test_api_payload_flutter_schema_compatibility(client):
    """
    Verifies that every event returned by GET /api/events conforms to the schema expected
    by Flutter EventModel.fromJson():
      - id (int)
      - timestamp (string)
      - type (string)
      - camera_id (int or None)
      - camera_name (string or None)
      - person_id (int or None)
      - person_name (string or None)
      - confidence (float or None)
      - track_id (int, str, or None)
      - snapshot_path (string or None)
      - details (string or None)
      - status (string)
      - is_tripwire (bool)
      - direction ('IN', 'OUT', or None)
      - entity_category (str or None)
    """
    res = client.get("/api/events?limit=50")
    assert res.status_code == 200
    events = res.get_json()["events"]
    assert len(events) > 0

    for ev in events:
        assert isinstance(ev["id"], int)
        assert isinstance(ev["timestamp"], str)
        assert isinstance(ev["type"], str)
        assert ev["camera_id"] is None or isinstance(ev["camera_id"], int)
        assert ev["camera_name"] is None or isinstance(ev["camera_name"], str)
        assert ev["person_id"] is None or isinstance(ev["person_id"], int)
        assert ev["person_name"] is None or isinstance(ev["person_name"], str)
        assert ev["confidence"] is None or isinstance(ev["confidence"], (int, float))
        assert ev["track_id"] is None or isinstance(ev["track_id"], (int, str))
        assert ev["snapshot_path"] is None or isinstance(ev["snapshot_path"], str)
        assert ev["details"] is None or isinstance(ev["details"], str)
        assert isinstance(ev["status"], str)
        assert isinstance(ev["is_tripwire"], bool)
        assert ev["direction"] is None or ev["direction"] in ("IN", "OUT")
        assert ev["entity_category"] is None or isinstance(ev["entity_category"], str)

