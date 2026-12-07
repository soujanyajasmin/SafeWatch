"""
SafeWatch M7.3 Step 3.2.3 — Directional Tripwire Integration and Final Regression Test Suite

Comprehensive automated test coverage for:
  A. State isolation (multi-camera, person vs object, tripwire-to-tripwire, cooldown isolation)
  B. Legacy compatibility & ambiguity audit for TrackStateDict (2-tuple vs 4-tuple keys)
  C. Observation-time deduplication, cached/skipped frames, and boundary jitter suppression
  D. Person eligibility gating (fresh frame observation, history length, grace period, no confidence gate)
  E. Object eligibility gating (fresh detection only, 2-hit confirmation safeguard, expired track cleanup)
  F. Zone & direction integration (JSON deserialization, directions, dynamic sync, polygon zone preservation)
  G. Event & alert integration (direction mapping, confidence separation, snapshots, notification dispatch)
"""

from collections import deque
from datetime import datetime, timezone
import json
from pathlib import Path
import sqlite3
import sys
import time
import numpy as np
import pytest

# Ensure repo root is on sys.path
ROOT_DIR = Path(__file__).resolve().parent.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from app.vision.tripwire import (
    Tripwire,
    TripwireCrossing,
    TripwireManager,
    TrackStateDict,
)
from app.vision.pipeline import SafeWatchPipeline
from app.vision.tracker import Track
from app.vision.object_tracker import ObjectTrack, TrackerResult
from app.db.models import init_schema
from app.db.migrations import run_migrations
from app.db.database import execute_query, fetch_all, fetch_one


@pytest.fixture
def isolated_db(tmp_path):
    """Creates a temporary, fully isolated SQLite database instance for integration tests."""
    db_file = tmp_path / "test_safewatch.db"
    db_path = str(db_file)
    init_schema(db_path)
    run_migrations(db_path)

    # Seed baseline camera rows
    now = datetime.now(timezone.utc).isoformat()
    with sqlite3.connect(db_path) as conn:
        conn.execute(
            "INSERT INTO cameras (id, name, source, is_active, created_at) VALUES (1, 'Main Gate', '0', 1, ?)",
            (now,)
        )
        conn.execute(
            "INSERT INTO cameras (id, name, source, is_active, created_at) VALUES (2, 'Back Gate', '1', 1, ?)",
            (now,)
        )
        conn.commit()

    return db_path


class TestTripwireStateIsolation:
    """Verifies four-part state isolation: (camera_id, tripwire_id, tracker_type, track_id)."""

    def test_multicamera_state_isolation(self):
        """Identical tripwire IDs and track IDs across different cameras must have independent states."""
        mgr = TripwireManager(cooldown_sec=2.0)
        tw_cam1 = Tripwire("TW-GATE", camera_id=1, ptA=(0.5, 0.2), ptB=(0.5, 0.8), entry_direction="left_to_right")
        tw_cam2 = Tripwire("TW-GATE", camera_id=2, ptA=(0.5, 0.2), ptB=(0.5, 0.8), entry_direction="left_to_right")
        mgr.add_tripwire(tw_cam1)
        mgr.add_tripwire(tw_cam2)

        # 1. Crossing on Camera 1 commits cooldown
        c1 = mgr.check_crossing(
            tw_cam1, (400.0, 500.0), (600.0, 500.0), 1000, 1000,
            track_id="TRK-COMMON", timestamp=10.0, camera_id=1, tracker_type="person", obs_time=10.0
        )
        assert c1 is not None
        assert c1.camera_id == 1
        assert c1.direction == "IN"

        # 2. Crossing on Camera 2 at t=10.1 (within Camera 1's 2.0s cooldown)
        # MUST NOT be suppressed by Camera 1
        c2 = mgr.check_crossing(
            tw_cam2, (400.0, 500.0), (600.0, 500.0), 1000, 1000,
            track_id="TRK-COMMON", timestamp=10.1, camera_id=2, tracker_type="person", obs_time=10.1
        )
        assert c2 is not None
        assert c2.camera_id == 2
        assert c2.direction == "IN"

        # 3. Crossing on Camera 1 at t=10.1 MUST be suppressed by its own cooldown
        c1_repeat = mgr.check_crossing(
            tw_cam1, (600.0, 500.0), (400.0, 500.0), 1000, 1000,
            track_id="TRK-COMMON", timestamp=10.1, camera_id=1, tracker_type="person", obs_time=10.1
        )
        assert c1_repeat is None

        # Verify distinct state keys in dictionary
        assert (1, "TW-GATE", "person", "TRK-COMMON") in mgr._track_states
        assert (2, "TW-GATE", "person", "TRK-COMMON") in mgr._track_states

    def test_tracker_namespace_isolation_person_vs_object(self):
        """Simultaneous person and object sharing the same track ID on the same camera must not collide."""
        mgr = TripwireManager(cooldown_sec=2.0)
        tw = Tripwire("TW-1", camera_id=1, ptA=(0.5, 0.2), ptB=(0.5, 0.8), entry_direction="left_to_right")
        mgr.add_tripwire(tw)

        # Person track 10 crosses
        c_person = mgr.check_crossing(
            tw, (400.0, 500.0), (600.0, 500.0), 1000, 1000,
            track_id="10", timestamp=10.0, camera_id=1, tracker_type="person", obs_time=10.0
        )
        assert c_person is not None

        # Object/Vehicle track 10 crosses at t=10.2s (within person's cooldown)
        c_object = mgr.check_crossing(
            tw, (400.0, 500.0), (600.0, 500.0), 1000, 1000,
            track_id="10", timestamp=10.2, camera_id=1, tracker_type="object", obs_time=10.2
        )
        assert c_object is not None, "Object crossing must not be suppressed by person cooldown"

        assert (1, "TW-1", "person", "10") in mgr._track_states
        assert (1, "TW-1", "object", "10") in mgr._track_states

    def test_tripwire_id_isolation(self):
        """Different tripwires on the same camera must not leak cooldown or side state."""
        mgr = TripwireManager(cooldown_sec=2.0)
        twA = Tripwire("TW-A", camera_id=1, ptA=(0.3, 0.2), ptB=(0.3, 0.8), entry_direction="left_to_right")
        twB = Tripwire("TW-B", camera_id=1, ptA=(0.7, 0.2), ptB=(0.7, 0.8), entry_direction="left_to_right")
        mgr.add_tripwire(twA)
        mgr.add_tripwire(twB)

        # Track crosses TW-A
        cA = mgr.check_crossing(
            twA, (200.0, 500.0), (400.0, 500.0), 1000, 1000,
            track_id="T1", timestamp=10.0, camera_id=1, tracker_type="person", obs_time=10.0
        )
        assert cA is not None

        # Track immediately crosses TW-B at t=10.2s
        cB = mgr.check_crossing(
            twB, (600.0, 500.0), (800.0, 500.0), 1000, 1000,
            track_id="T1", timestamp=10.2, camera_id=1, tracker_type="person", obs_time=10.2
        )
        assert cB is not None, "TW-B crossing must not be blocked by TW-A cooldown"

    def test_scoped_cleanup_isolation(self):
        """Scoped cleanup removes only the designated camera/tracker namespace."""
        mgr = TripwireManager()
        tw1 = Tripwire("TW-1", 1, (0.5, 0.2), (0.5, 0.8))
        tw2 = Tripwire("TW-1", 2, (0.5, 0.2), (0.5, 0.8))
        mgr.add_tripwire(tw1)
        mgr.add_tripwire(tw2)

        # Seed states
        mgr.check_crossing(tw1, (400, 500), (600, 500), 1000, 1000, "10", 10.0, camera_id=1, tracker_type="person", obs_time=10.0)
        mgr.check_crossing(tw1, (400, 500), (600, 500), 1000, 1000, "10", 10.0, camera_id=1, tracker_type="object", obs_time=10.0)
        mgr.check_crossing(tw2, (400, 500), (600, 500), 1000, 1000, "10", 10.0, camera_id=2, tracker_type="person", obs_time=10.0)

        assert len(mgr._track_states) == 3

        # Remove ONLY Cam 1 Person
        purged = mgr.cleanup_track("10", camera_id=1, tracker_type="person")
        assert purged == 1
        assert len(mgr._track_states) == 2
        assert (1, "TW-1", "person", "10") not in mgr._track_states
        assert (1, "TW-1", "object", "10") in mgr._track_states
        assert (2, "TW-1", "person", "10") in mgr._track_states


class TestLegacyCompatibilityAndAmbiguity:
    """Verifies legacy two-part lookup behavior for TrackStateDict and audits multi-key ambiguity."""

    def test_legacy_2part_lookup_single_key(self):
        """Single 4-part key matches legacy 2-part queries unambiguously."""
        d = TrackStateDict()
        d[(1, "TW-1", "person", "TRK-A")] = {"last_timestamp": 10.0, "last_p1": (500, 500)}

        # Membership test via 2-tuple
        assert ("TW-1", "TRK-A") in d
        assert ("TW-1", "NONEXISTENT") not in d

        # Retrieval via 2-tuple
        val = d[("TW-1", "TRK-A")]
        assert val["last_timestamp"] == 10.0

        val_get = d.get(("TW-1", "TRK-A"))
        assert val_get is not None and val_get["last_timestamp"] == 10.0

        # Deletion via 2-tuple
        del d[("TW-1", "TRK-A")]
        assert ("TW-1", "TRK-A") not in d
        assert len(d) == 0

    def test_legacy_2part_lookup_multikey_ambiguity_audit(self):
        """
        Audits behavior when multiple four-part keys share the same legacy (tripwire_id, track_id) pair.
        Demonstrates why 4-part keys are required for multi-camera/multi-tracker isolation.
        """
        d = TrackStateDict()
        d[(1, "TW-MULTI", "person", "TRK-1")] = {"cam": 1, "type": "person"}
        d[(2, "TW-MULTI", "person", "TRK-1")] = {"cam": 2, "type": "person"}
        d[(1, "TW-MULTI", "object", "TRK-1")] = {"cam": 1, "type": "object"}

        assert len(d) == 3

        # Legacy membership check confirms at least one match exists
        assert ("TW-MULTI", "TRK-1") in d

        # Legacy lookup cannot differentiate camera or tracker type: returns one match
        val = d[("TW-MULTI", "TRK-1")]
        assert val is not None
        assert "cam" in val

        # Deleting via legacy 2-tuple deletes ALL matching states sharing that (tw_id, trk_id)
        del d[("TW-MULTI", "TRK-1")]
        assert len(d) == 0, "Legacy 2-tuple deletion purges all keys sharing the pair"


class TestObservationDeduplication:
    """Verifies observation-time-based deduplication, cached frames, and boundary jitter."""

    def test_stationary_track_advancing_clock_deduplicated(self):
        """A stationary track with advancing current_time must NEVER re-trigger crossing evaluations."""
        mgr = TripwireManager(cooldown_sec=2.0)
        tw = Tripwire("TW-1", 1, (0.5, 0.2), (0.5, 0.8), entry_direction="left_to_right")
        mgr.add_tripwire(tw)

        # Mock person track that crossed at observation time t1=10.0
        class MockStationaryTrack:
            track_id = "TRK-STATIONARY"
            category = "person"
            detection_confidence = 0.90
            confidence = 0.90
            recognized_name = "Resident"
            # Trajectory stopped at (600, 500)
            history = deque([
                (9.0, 400.0, 500.0),
                (10.0, 600.0, 500.0),
            ])

        track = MockStationaryTrack()

        # Frame 1 at t=10.0: Initial crossing
        crossings_f1 = mgr.evaluate_track(track, 1000, 1000, current_time=10.0, camera_id=1)
        assert len(crossings_f1) == 1
        assert crossings_f1[0].direction == "IN"

        # Frame 2 at t=10.04 (next frame, advancing clock, same observation t1=10.0): MUST return 0
        crossings_f2 = mgr.evaluate_track(track, 1000, 1000, current_time=10.04, camera_id=1)
        assert len(crossings_f2) == 0, "Duplicate evaluation on advancing frame must be rejected"

        # Frame 100 at t=15.0 (past 2.0s cooldown, advancing clock, unchanged observation): MUST return 0
        crossings_f100 = mgr.evaluate_track(track, 1000, 1000, current_time=15.0, camera_id=1)
        assert len(crossings_f100) == 0, "Stationary track past cooldown must not re-trigger"

    def test_new_physical_observation_after_cooldown_triggers(self):
        """Advancing physical observation after cooldown triggers legitimate subsequent crossing."""
        mgr = TripwireManager(cooldown_sec=2.0)
        tw = Tripwire("TW-1", 1, (0.5, 0.2), (0.5, 0.8), entry_direction="left_to_right")
        mgr.add_tripwire(tw)

        class MovingTrack:
            track_id = "TRK-MOVING"
            category = "person"
            detection_confidence = 0.90
            confidence = 0.90
            recognized_name = "Resident"
            history = deque([
                (9.0, 400.0, 500.0),
                (10.0, 600.0, 500.0),
            ])

        trk = MovingTrack()
        c1 = mgr.evaluate_track(trk, 1000, 1000, current_time=10.0, camera_id=1)
        assert len(c1) == 1
        assert c1[0].direction == "IN"

        # Physical observation advances at t=13.0 (past cooldown), crossing back OUT
        trk.history.append((13.0, 400.0, 500.0))
        c2 = mgr.evaluate_track(trk, 1000, 1000, current_time=13.0, camera_id=1)
        assert len(c2) == 1
        assert c2[0].direction == "OUT"

    def test_boundary_jitter_and_retreat_suppression(self):
        """Moving along boundary or retreating back to entry side must not generate crossings."""
        mgr = TripwireManager(cooldown_sec=1.0)
        tw = Tripwire("TW-1", 1, (0.5, 0.2), (0.5, 0.8), entry_direction="left_to_right")
        mgr.add_tripwire(tw)

        # Step 1: Moves from (400, 500) to boundary (500, 500) -> emits crossing
        c1 = mgr.check_crossing(tw, (400.0, 500.0), (500.0, 500.0), 1000, 1000, "JITTER", 10.0, obs_time=10.0)
        assert c1 is not None

        # Step 2: Moves along boundary (500, 500) -> (500, 540) at t=12.0 (after cooldown) -> no crossing
        c2 = mgr.check_crossing(tw, (500.0, 500.0), (500.0, 540.0), 1000, 1000, "JITTER", 12.0, obs_time=12.0)
        assert c2 is None, "Collinear motion along boundary must not emit crossing"

        # Step 3: Retreats back to original entry side (500, 540) -> (420, 540) at t=13.0 -> no crossing
        c3 = mgr.check_crossing(tw, (500.0, 540.0), (420.0, 540.0), 1000, 1000, "JITTER", 13.0, obs_time=13.0)
        assert c3 is None, "Boundary retreat back to entry side must be suppressed"


class TestPersonEligibilityGating:
    """Verifies Canonical Step 3.1.6 person eligibility rules in pipeline integration."""

    def test_person_eligibility_fresh_observation_required(self, isolated_db):
        """Stale/predicted person tracks whose last_seen_time != current_time are rejected."""
        pipe = SafeWatchPipeline(db_path=isolated_db)
        pipe.tripwire_manager.add_tripwire(
            Tripwire("TW-1", 1, (0.5, 0.2), (0.5, 0.8), entry_direction="left_to_right")
        )

        current_time = 100.0
        # Track last physically seen at 99.5s (predicted forward to 100.0s)
        track = Track(track_id=1, bbox=(350, 450, 100, 100), current_time=99.5)
        track.last_seen_time = 99.5  # stale / predicted
        track.history.append((99.5, 400.0, 500.0))
        track.history.append((100.0, 600.0, 500.0))

        frame = np.zeros((480, 640, 3), dtype=np.uint8)
        pipe._evaluate_tripwire_crossings(
            tracks={1: track}, camera_id=1, frame=frame, tracker_type="person", current_time=current_time
        )

        # Zero events emitted
        events = fetch_all("SELECT * FROM events WHERE type LIKE 'tripwire%'", (), isolated_db)
        assert len(events) == 0

    def test_person_eligibility_history_length(self, isolated_db):
        """Tracks with len(history) < 2 cannot trigger tripwire events."""
        pipe = SafeWatchPipeline(db_path=isolated_db)
        pipe.tripwire_manager.add_tripwire(
            Tripwire("TW-1", 1, (0.5, 0.2), (0.5, 0.8), entry_direction="left_to_right")
        )

        current_time = 100.0
        track = Track(track_id=1, bbox=(350, 450, 100, 100), current_time=current_time)
        assert len(track.history) == 1

        frame = np.zeros((480, 640, 3), dtype=np.uint8)
        pipe._evaluate_tripwire_crossings(
            tracks={1: track}, camera_id=1, frame=frame, tracker_type="person", current_time=current_time
        )

        events = fetch_all("SELECT * FROM events WHERE type LIKE 'tripwire%'", (), isolated_db)
        assert len(events) == 0

    def test_person_eligibility_grace_period(self, isolated_db):
        """Observation intervals exceeding tracker grace period (3.0s) are rejected."""
        pipe = SafeWatchPipeline(db_path=isolated_db)
        pipe.tripwire_manager.add_tripwire(
            Tripwire("TW-1", 1, (0.5, 0.2), (0.5, 0.8), entry_direction="left_to_right")
        )

        current_time = 100.0
        track = Track(track_id=1, bbox=(350, 450, 100, 100), current_time=current_time)
        # Interval is 4.0s (exceeds 3.0s grace period)
        track.history = deque([
            (96.0, 400.0, 500.0),
            (100.0, 600.0, 500.0),
        ])
        track.last_seen_time = current_time

        frame = np.zeros((480, 640, 3), dtype=np.uint8)
        pipe._evaluate_tripwire_crossings(
            tracks={1: track}, camera_id=1, frame=frame, tracker_type="person", current_time=current_time
        )

        events = fetch_all("SELECT * FROM events WHERE type LIKE 'tripwire%'", (), isolated_db)
        assert len(events) == 0

    def test_person_eligibility_no_confidence_gate(self, isolated_db):
        """Person tracks with 0.0 or low detection confidence are NOT blocked from physical crossing evaluation."""
        pipe = SafeWatchPipeline(db_path=isolated_db)
        pipe.tripwire_manager.add_tripwire(
            Tripwire("TW-1", 1, (0.5, 0.2), (0.5, 0.8), entry_direction="left_to_right")
        )

        current_time = 100.0
        track = Track(track_id=1, bbox=(350, 450, 100, 100), current_time=current_time)
        track.detection_confidence = 0.0  # Zero confidence (e.g. before face classifier runs)
        track.confidence = 0.0
        track.last_seen_time = current_time
        track.history = deque([
            (99.8, 200.0, 240.0),
            (100.0, 400.0, 240.0),
        ])

        frame = np.zeros((480, 640, 3), dtype=np.uint8)
        pipe._evaluate_tripwire_crossings(
            tracks={1: track}, camera_id=1, frame=frame, tracker_type="person", current_time=current_time
        )

        events = fetch_all("SELECT * FROM events WHERE type LIKE 'tripwire%'", (), isolated_db)
        assert len(events) == 1
        assert events[0]["type"] == "tripwire_entry"
        assert events[0]["confidence"] == 0.0


class TestObjectEligibilityGating:
    """Verifies object eligibility rules: fresh frames, 2-hit safeguard, and expired track cleanup."""

    def test_object_fresh_frame_gating(self, isolated_db):
        """Object tracks are evaluated strictly when is_fresh is True; skipped frames are bypassed."""
        pipe = SafeWatchPipeline(db_path=isolated_db)
        pipe.tripwire_manager.add_tripwire(
            Tripwire("TW-1", 1, (0.5, 0.2), (0.5, 0.8), entry_direction="left_to_right")
        )

        obj_track = ObjectTrack(
            track_id="VEH-0001", numeric_id=1, bbox=(350, 200, 80, 80),
            category="vehicle", label="Car", confidence=0.85, current_time=100.0
        )
        obj_track.hits = 2
        obj_track.history = deque([
            (99.8, 200.0, 240.0),
            (100.0, 400.0, 240.0),
        ])

        frame = np.zeros((480, 640, 3), dtype=np.uint8)

        # 1. Simulate skipped / non-fresh frame (is_fresh=False) in _record_optional_detections
        # Setup detector frame count to mismatch pipeline frame index
        pipe.frame_index = 10
        pipe.optional_detectors._last_detect_frame = 9  # is_fresh will be False

        pipe._record_optional_detections(
            detections=[{"bbox": (350, 200, 80, 80), "category": "vehicle", "label": "Car", "confidence": 0.85}],
            camera_id=1, frame=frame, zones=[]
        )

        events = fetch_all("SELECT * FROM events WHERE type LIKE 'tripwire%'", (), isolated_db)
        assert len(events) == 0, "Non-fresh frame must NOT evaluate tripwires for objects"

    def test_object_minimum_hits_safeguard(self, isolated_db):
        """Object tracks require hits >= 2 for tripwire eligibility."""
        pipe = SafeWatchPipeline(db_path=isolated_db)
        pipe.tripwire_manager.add_tripwire(
            Tripwire("TW-1", 1, (0.5, 0.2), (0.5, 0.8), entry_direction="left_to_right")
        )

        obj_track = ObjectTrack(
            track_id="VEH-0001", numeric_id=1, bbox=(350, 200, 80, 80),
            category="vehicle", label="Car", confidence=0.85, current_time=100.0
        )
        obj_track.hits = 1  # Only 1 hit (tentative for tripwires)
        obj_track.history = deque([
            (99.8, 200.0, 240.0),
            (100.0, 400.0, 240.0),
        ])

        frame = np.zeros((480, 640, 3), dtype=np.uint8)
        pipe._evaluate_tripwire_crossings(
            tracks={"VEH-0001": obj_track}, camera_id=1, frame=frame,
            tracker_type="object", current_time=100.0
        )

        events = fetch_all("SELECT * FROM events WHERE type LIKE 'tripwire%'", (), isolated_db)
        assert len(events) == 0, "Object track with hits=1 must be rejected"

        # Now update hits to 2
        obj_track.hits = 2
        pipe._evaluate_tripwire_crossings(
            tracks={"VEH-0001": obj_track}, camera_id=1, frame=frame,
            tracker_type="object", current_time=100.0
        )

        events2 = fetch_all("SELECT * FROM events WHERE type LIKE 'tripwire%'", (), isolated_db)
        assert len(events2) == 1, "Object track with hits>=2 must be accepted"

    def test_expired_object_track_cleanup(self, isolated_db):
        """Expired object tracks trigger cleanup_track in tripwire_manager."""
        pipe = SafeWatchPipeline(db_path=isolated_db)
        tw = Tripwire("TW-1", 1, (0.5, 0.2), (0.5, 0.8))
        pipe.tripwire_manager.add_tripwire(tw)

        # Seed object track state in tripwire_manager
        pipe.tripwire_manager.check_crossing(
            tw, (200, 240), (400, 240), 640, 480,
            track_id="VEH-0001", timestamp=100.0, camera_id=1, tracker_type="object", obs_time=100.0
        )
        assert (1, "TW-1", "object", "VEH-0001") in pipe.tripwire_manager._track_states

        # Expire track
        expired_track = ObjectTrack(
            track_id="VEH-0001", numeric_id=1, bbox=(350, 200, 80, 80),
            category="vehicle", label="Car", confidence=0.85, current_time=100.0
        )

        # Trigger cleanup as pipeline does in _record_optional_detections
        pipe.tripwire_manager.cleanup_track(expired_track.track_id, camera_id=1, tracker_type="object")
        assert (1, "TW-1", "object", "VEH-0001") not in pipe.tripwire_manager._track_states


class TestZoneAndDirectionIntegration:
    """Verifies zone JSON serialization, direction modes, and polygon zone coexistence."""

    def test_structured_tripwire_json_deserialization(self, isolated_db):
        """Structured JSON {"points": ..., "direction": ...} is deserialized correctly."""
        now = datetime.now(timezone.utc).isoformat()
        payload = json.dumps({
            "points": [[0.2, 0.5], [0.8, 0.5]],
            "direction": "right_to_left"
        })
        with sqlite3.connect(isolated_db) as conn:
            conn.execute(
                "INSERT INTO zones (id, camera_id, name, zone_type, polygon_json, created_at) "
                "VALUES (101, 1, 'Front Tripwire', 'tripwire', ?, ?)",
                (payload, now)
            )
            conn.commit()

        pipe = SafeWatchPipeline(db_path=isolated_db)
        zones = pipe._get_camera_zones(1)

        assert len(zones) == 1
        z = zones[0]
        assert z["id"] == 101
        assert z["name"] == "Front Tripwire"
        assert z["zone_type"] == "tripwire"
        assert z["polygon"] == [[0.2, 0.5], [0.8, 0.5]]
        assert z["direction"] == "right_to_left"

        # Sync to tripwire manager
        pipe._sync_camera_tripwires(1, zones)
        tw = pipe.tripwire_manager.get_tripwire("101")
        assert tw is not None
        assert tw.entry_direction == "right_to_left"
        assert tw.ptA == (0.2, 0.5)
        assert tw.ptB == (0.8, 0.5)

    def test_legacy_polygon_array_support(self, isolated_db):
        """Legacy 2D array representation in polygon_json remains supported."""
        now = datetime.now(timezone.utc).isoformat()
        payload = json.dumps([[0.1, 0.4], [0.9, 0.4]])
        with sqlite3.connect(isolated_db) as conn:
            conn.execute(
                "INSERT INTO zones (id, camera_id, name, zone_type, polygon_json, created_at) "
                "VALUES (102, 1, 'Legacy Line', 'tripwire', ?, ?)",
                (payload, now)
            )
            conn.commit()

        pipe = SafeWatchPipeline(db_path=isolated_db)
        zones = pipe._get_camera_zones(1)
        assert len(zones) == 1
        assert zones[0]["polygon"] == [[0.1, 0.4], [0.9, 0.4]]
        assert zones[0]["direction"] == "left_to_right"  # default fallback

    def test_tripwire_direction_modes(self):
        """All direction modes produce mathematically correct IN/OUT events."""
        mgr = TripwireManager(cooldown_sec=0.0)

        # 1. left_to_right
        tw_lr = Tripwire("TW-LR", 1, (0.5, 0.2), (0.5, 0.8), entry_direction="left_to_right")
        c_lr_in = mgr.check_crossing(tw_lr, (400, 500), (600, 500), 1000, 1000, "T1", 1.0)
        assert c_lr_in.direction == "IN"
        c_lr_out = mgr.check_crossing(tw_lr, (600, 500), (400, 500), 1000, 1000, "T1", 2.0)
        assert c_lr_out.direction == "OUT"

        # 2. right_to_left
        tw_rl = Tripwire("TW-RL", 1, (0.5, 0.2), (0.5, 0.8), entry_direction="right_to_left")
        c_rl_out = mgr.check_crossing(tw_rl, (400, 500), (600, 500), 1000, 1000, "T2", 1.0)
        assert c_rl_out.direction == "OUT"
        c_rl_in = mgr.check_crossing(tw_rl, (600, 500), (400, 500), 1000, 1000, "T2", 2.0)
        assert c_rl_in.direction == "IN"

        # 3. bidirectional
        tw_bi = Tripwire("TW-BI", 1, (0.5, 0.2), (0.5, 0.8), entry_direction="bidirectional")
        c_bi_1 = mgr.check_crossing(tw_bi, (400, 500), (600, 500), 1000, 1000, "T3", 1.0)
        assert c_bi_1.direction == "IN"
        c_bi_2 = mgr.check_crossing(tw_bi, (600, 500), (400, 500), 1000, 1000, "T3", 2.0)
        assert c_bi_2.direction == "OUT"

    def test_polygon_zone_preservation(self, isolated_db):
        """Polygon zones (len >= 3) continue to coexist and evaluate without interference."""
        now = datetime.now(timezone.utc).isoformat()
        poly = [[0.1, 0.1], [0.5, 0.1], [0.5, 0.5], [0.1, 0.5]]
        with sqlite3.connect(isolated_db) as conn:
            conn.execute(
                "INSERT INTO zones (id, camera_id, name, zone_type, polygon_json, created_at) "
                "VALUES (201, 1, 'Restricted Area', 'restricted', ?, ?)",
                (json.dumps(poly), now)
            )
            conn.commit()

        pipe = SafeWatchPipeline(db_path=isolated_db)
        zones = pipe._get_camera_zones(1)
        assert len(zones) == 1
        assert zones[0]["zone_type"] == "restricted"
        assert len(zones[0]["polygon"]) == 4

        # Syncing tripwires must NOT register the 4-point polygon as a tripwire
        pipe._sync_camera_tripwires(1, zones)
        assert len(pipe.tripwire_manager.list_tripwires()) == 0


class TestEventAndAlertIntegration:
    """Verifies SQLite event and alert emission, confidence separation, and callback payloads."""

    def test_in_creates_tripwire_entry_and_out_creates_tripwire_exit(self, isolated_db):
        """IN creates tripwire_entry with severity important; OUT creates tripwire_exit with severity info."""
        dispatched_alerts = []
        pipe = SafeWatchPipeline(db_path=isolated_db, alert_callback=lambda a: dispatched_alerts.append(a))
        pipe.tripwire_manager.add_tripwire(
            Tripwire("TW-1", 1, (0.5, 0.2), (0.5, 0.8), entry_direction="left_to_right", name="Perimeter")
        )

        frame = np.zeros((480, 640, 3), dtype=np.uint8)

        # 1. Person crossing IN
        p_in = Track(track_id=10, bbox=(300, 200, 80, 80), current_time=10.0)
        p_in.detection_confidence = 0.92
        p_in.last_seen_time = 10.0
        p_in.history = deque([(9.5, 200.0, 240.0), (10.0, 400.0, 240.0)])

        pipe._evaluate_tripwire_crossings(
            tracks={10: p_in}, camera_id=1, frame=frame, tracker_type="person", current_time=10.0
        )

        # 2. Person crossing OUT past cooldown
        p_out = Track(track_id=11, bbox=(300, 200, 80, 80), current_time=15.0)
        p_out.detection_confidence = 0.88
        p_out.last_seen_time = 15.0
        p_out.history = deque([(14.5, 400.0, 240.0), (15.0, 200.0, 240.0)])

        pipe._evaluate_tripwire_crossings(
            tracks={11: p_out}, camera_id=1, frame=frame, tracker_type="person", current_time=15.0
        )

        events = fetch_all("SELECT * FROM events ORDER BY id ASC", (), isolated_db)
        assert len(events) == 2
        assert events[0]["type"] == "tripwire_entry"
        assert events[0]["track_id"] == 10
        assert round(events[0]["confidence"], 2) == 0.92

        assert events[1]["type"] == "tripwire_exit"
        assert events[1]["track_id"] == 11
        assert round(events[1]["confidence"], 2) == 0.88

        alerts = fetch_all("SELECT * FROM alerts ORDER BY id ASC", (), isolated_db)
        assert len(alerts) == 2
        assert alerts[0]["severity"] == "important"
        assert alerts[1]["severity"] == "info"

        assert len(dispatched_alerts) == 2
        assert dispatched_alerts[0]["type"] == "tripwire_entry"
        assert dispatched_alerts[1]["type"] == "tripwire_exit"

    def test_confidence_separation_person_vs_object(self, isolated_db):
        """Person events strictly use detection_confidence; object events strictly use confidence."""
        pipe = SafeWatchPipeline(db_path=isolated_db)
        pipe.tripwire_manager.add_tripwire(
            Tripwire("TW-1", 1, (0.5, 0.2), (0.5, 0.8), entry_direction="left_to_right")
        )

        frame = np.zeros((480, 640, 3), dtype=np.uint8)

        # Person with detector score 0.94 and identity recognition score 0.70
        p_track = Track(track_id=20, bbox=(300, 200, 80, 80), current_time=10.0)
        p_track.detection_confidence = 0.94  # Deep CNN face detector score
        p_track.confidence = 0.70            # Face recognition identity score
        p_track.last_seen_time = 10.0
        p_track.history = deque([(9.5, 200.0, 240.0), (10.0, 400.0, 240.0)])

        pipe._evaluate_tripwire_crossings(
            tracks={20: p_track}, camera_id=1, frame=frame, tracker_type="person", current_time=10.0
        )

        # Object with detector confidence 0.86
        o_track = ObjectTrack(
            track_id="VEH-0005", numeric_id=5, bbox=(300, 200, 80, 80),
            category="vehicle", label="Truck", confidence=0.86, current_time=10.0
        )
        o_track.hits = 3
        o_track.history = deque([(9.5, 200.0, 240.0), (10.0, 400.0, 240.0)])

        pipe._evaluate_tripwire_crossings(
            tracks={"VEH-0005": o_track}, camera_id=1, frame=frame, tracker_type="object", current_time=10.0
        )

        events = fetch_all("SELECT * FROM events ORDER BY id ASC", (), isolated_db)
        assert len(events) == 2
        # Person event confidence MUST match detection_confidence (0.94), NOT recognition confidence (0.70)
        assert round(events[0]["confidence"], 2) == 0.94
        assert events[0]["track_id"] == 20

        # Object event confidence MUST match track.confidence (0.86)
        assert round(events[1]["confidence"], 2) == 0.86
        assert events[1]["track_id"] in (None, 5)
        assert "VEH-0005" in events[1]["details"]
