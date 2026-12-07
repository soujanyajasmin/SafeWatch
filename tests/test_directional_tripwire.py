"""
Unit and Integration Test Suite for SafeWatch Directional Tripwire Geometry Engine (M7.3)
Verifies:
  1. Valid and invalid tripwire configuration
  2. Normalized-to-pixel conversion at multiple resolutions
  3. Forward/IN crossing
  4. Reverse/OUT crossing
  5. No crossing when moving on the same side
  6. No crossing for a stationary track
  7. No crossing on first observation
  8. No crossing outside the finite segment
  9. No crossing from a zero-length line
  10. Deadband rejection
  11. Minimum displacement rejection
  12. Cooldown behavior
  13. Duplicate segment evaluation
  14. Independent tracks crossing simultaneously
  15. Independent tripwires and cameras
  16. Invalid frame dimensions and non-finite inputs
  17. Track-state cleanup
"""

from collections import deque
from pathlib import Path
import sys
import math
import pytest

# Ensure repo root is on sys.path
ROOT_DIR = Path(__file__).resolve().parent.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from app.vision.tripwire import (
    Tripwire,
    TripwireCrossing,
    TripwireManager,
    compute_signed_side,
    compute_perpendicular_distance,
    segments_intersect,
)
from app.vision.object_tracker import ObjectTrack


class MockPersonTrack:
    """Mock Track matching tracker.py MultiPersonTracker interface."""
    def __init__(self, track_id, history=None, confidence=0.85):
        self.track_id = track_id
        self.history = history or deque(maxlen=60)
        self.detection_confidence = confidence
        self.confidence = confidence
        self.recognized_name = "Alice Resident"
        self.category = "person"


class TestDirectionalTripwire:

    def test_01_valid_and_invalid_tripwire_configuration(self):
        # 1. Valid configuration
        tw = Tripwire(
            tripwire_id="TW-01",
            camera_id=1,
            ptA=(0.2, 0.5),
            ptB=(0.8, 0.5),
            entry_direction="left_to_right",
            name="Main Entrance Gate",
        )
        assert tw.tripwire_id == "TW-01"
        assert tw.camera_id == 1
        assert tw.ptA == (0.2, 0.5)
        assert tw.ptB == (0.8, 0.5)
        assert tw.entry_direction == "left_to_right"
        assert tw.is_enabled is True

        # 2. Reject out-of-range coordinates (< 0.0 or > 1.0)
        with pytest.raises(ValueError, match="normalized range"):
            Tripwire("TW-BAD", 1, (-0.1, 0.5), (0.8, 0.5))
        with pytest.raises(ValueError, match="normalized range"):
            Tripwire("TW-BAD", 1, (0.2, 1.5), (0.8, 0.5))

        # 3. Reject non-finite coordinates (NaN, Inf)
        with pytest.raises(ValueError, match="non-finite"):
            Tripwire("TW-BAD", 1, (float("nan"), 0.5), (0.8, 0.5))
        with pytest.raises(ValueError, match="non-finite"):
            Tripwire("TW-BAD", 1, (0.2, float("inf")), (0.8, 0.5))

        # 4. Reject zero-length tripwires
        with pytest.raises(ValueError, match="zero length"):
            Tripwire("TW-BAD", 1, (0.5, 0.5), (0.5, 0.5))

        # 5. Reject invalid directions
        with pytest.raises(ValueError, match="Invalid entry_direction"):
            Tripwire("TW-BAD", 1, (0.2, 0.5), (0.8, 0.5), entry_direction="diagonal_upwards")

    def test_02_normalized_to_pixel_conversion_at_multiple_resolutions(self):
        # Tripwire horizontally centered across the frame: ptA=(0.2, 0.5), ptB=(0.8, 0.5)
        tw = Tripwire("TW-SCALE", 1, (0.2, 0.5), (0.8, 0.5))

        # Standard definition: 640x480
        pxA_640, pxB_640 = tw.to_pixel_endpoints(640, 480)
        assert pxA_640 == (128.0, 240.0)
        assert pxB_640 == (512.0, 240.0)

        # High definition: 1280x720
        pxA_720, pxB_720 = tw.to_pixel_endpoints(1280, 720)
        assert pxA_720 == (256.0, 360.0)
        assert pxB_720 == (1024.0, 360.0)

        # Full HD: 1920x1080
        pxA_1080, pxB_1080 = tw.to_pixel_endpoints(1920, 1080)
        assert pxA_1080 == (384.0, 540.0)
        assert pxB_1080 == (1536.0, 540.0)

    def test_03_forward_in_crossing(self):
        # Vertical tripwire running down the center of a 1000x1000 frame:
        # A=(500, 200) to B=(500, 800), directed downwards.
        # Left of line: x < 500. Right of line: x > 500.
        tw = Tripwire("TW-V", 1, (0.5, 0.2), (0.5, 0.8), entry_direction="left_to_right")
        mgr = TripwireManager(min_displacement_px=10.0, deadband_px=10.0, cooldown_sec=1.0)

        # Move from Left (x=300) to Right (x=700) across line at y=500
        p0 = (300.0, 500.0)
        p1 = (700.0, 500.0)

        crossing = mgr.check_crossing(
            tripwire=tw,
            p0=p0,
            p1=p1,
            frame_width=1000,
            frame_height=1000,
            track_id="VEH-0001",
            timestamp=10.0,
            confidence=0.92,
            category="vehicle",
            label="Car",
        )

        assert crossing is not None
        assert crossing.direction == "IN"
        assert crossing.tripwire_id == "TW-V"
        assert crossing.track_id == "VEH-0001"
        assert crossing.category == "vehicle"
        assert crossing.label == "Car"
        assert pytest.approx(crossing.intersection_point[0], abs=1.0) == 500.0
        assert pytest.approx(crossing.intersection_point[1], abs=1.0) == 500.0
        assert pytest.approx(crossing.normalized_intersection_point[0], abs=0.01) == 0.5
        assert pytest.approx(crossing.normalized_intersection_point[1], abs=0.01) == 0.5
        assert crossing.entry_side > 0  # Left
        assert crossing.exit_side < 0   # Right

    def test_04_reverse_out_crossing(self):
        tw = Tripwire("TW-V", 1, (0.5, 0.2), (0.5, 0.8), entry_direction="left_to_right")
        mgr = TripwireManager(min_displacement_px=10.0, deadband_px=10.0, cooldown_sec=1.0)

        # Move from Right (x=700) to Left (x=300) across line at y=500
        p0 = (700.0, 500.0)
        p1 = (300.0, 500.0)

        crossing = mgr.check_crossing(
            tripwire=tw,
            p0=p0,
            p1=p1,
            frame_width=1000,
            frame_height=1000,
            track_id="VEH-0001",
            timestamp=12.0,
            confidence=0.88,
            category="vehicle",
            label="Car",
        )

        assert crossing is not None
        assert crossing.direction == "OUT"
        assert crossing.entry_side < 0  # Right
        assert crossing.exit_side > 0   # Left

    def test_05_no_crossing_when_moving_on_same_side(self):
        tw = Tripwire("TW-V", 1, (0.5, 0.2), (0.5, 0.8), entry_direction="left_to_right")
        mgr = TripwireManager(min_displacement_px=10.0, deadband_px=10.0)

        # Motion entirely on the left side (x=200 to x=350, both < 500)
        p0 = (200.0, 400.0)
        p1 = (350.0, 600.0)

        crossing = mgr.check_crossing(
            tripwire=tw,
            p0=p0,
            p1=p1,
            frame_width=1000,
            frame_height=1000,
            track_id="VEH-0002",
            timestamp=10.0,
        )
        assert crossing is None

    def test_06_no_crossing_for_stationary_track(self):
        tw = Tripwire("TW-V", 1, (0.5, 0.2), (0.5, 0.8))
        mgr = TripwireManager(min_displacement_px=15.0)

        # Zero displacement
        p0 = (500.0, 500.0)
        p1 = (500.0, 500.0)

        crossing = mgr.check_crossing(
            tripwire=tw,
            p0=p0,
            p1=p1,
            frame_width=1000,
            frame_height=1000,
            track_id="OBJ-0001",
            timestamp=10.0,
        )
        assert crossing is None

    def test_07_no_crossing_on_first_observation(self):
        tw = Tripwire("TW-V", 1, (0.5, 0.2), (0.5, 0.8))
        mgr = TripwireManager()
        mgr.add_tripwire(tw)

        # ObjectTrack with exactly 1 observation
        track = ObjectTrack(
            track_id="ANI-0001",
            numeric_id=1,
            bbox=(480, 480, 40, 40),
            category="animal",
            label="Dog",
            confidence=0.85,
            current_time=1.0,
        )
        assert len(track.history) == 1

        crossings = mgr.evaluate_track(track, frame_width=1000, frame_height=1000)
        assert len(crossings) == 0

    def test_08_no_crossing_outside_finite_segment(self):
        # Vertical segment between y=300 and y=700 at x=500
        tw = Tripwire("TW-V", 1, (0.5, 0.3), (0.5, 0.7))
        mgr = TripwireManager(min_displacement_px=10.0, deadband_px=10.0)

        # Move from x=300 to x=700 at y=100 (crosses infinite extension, but outside segment y in [300, 700])
        p0 = (300.0, 100.0)
        p1 = (700.0, 100.0)

        crossing = mgr.check_crossing(
            tripwire=tw,
            p0=p0,
            p1=p1,
            frame_width=1000,
            frame_height=1000,
            track_id="VEH-0003",
            timestamp=10.0,
        )
        assert crossing is None

    def test_09_no_crossing_from_zero_length_line(self):
        # Zero-length line must be rejected at instantiation
        with pytest.raises(ValueError, match="zero length"):
            Tripwire("TW-ZERO", 1, (0.5, 0.5), (0.5, 0.5))

    def test_10_deadband_rejection(self):
        tw = Tripwire("TW-V", 1, (0.5, 0.2), (0.5, 0.8))
        # Deadband set to 20 pixels
        mgr = TripwireManager(min_displacement_px=5.0, deadband_px=20.0)

        # Move from x=485 to x=505 (crosses x=500, but |485-500|=15 < 20 px deadband)
        p0 = (485.0, 500.0)
        p1 = (505.0, 500.0)
        crossing_deadband = mgr.check_crossing(
            tripwire=tw,
            p0=p0,
            p1=p1,
            frame_width=1000,
            frame_height=1000,
            track_id="OBJ-0002",
            timestamp=10.0,
        )
        assert crossing_deadband is None

        # Move from x=470 to x=530 (|470-500|=30 >= 20 and |530-500|=30 >= 20 px)
        p0_valid = (470.0, 500.0)
        p1_valid = (530.0, 500.0)
        crossing_valid = mgr.check_crossing(
            tripwire=tw,
            p0=p0_valid,
            p1=p1_valid,
            frame_width=1000,
            frame_height=1000,
            track_id="OBJ-0002",
            timestamp=11.0,
        )
        assert crossing_valid is not None
        assert crossing_valid.direction == "IN"

    def test_11_minimum_displacement_rejection(self):
        tw = Tripwire("TW-V", 1, (0.5, 0.2), (0.5, 0.8))
        # Minimum displacement set to 50 pixels
        mgr = TripwireManager(min_displacement_px=50.0, deadband_px=2.0)

        # Displacement is 20 pixels (from x=490 to x=510) < 50 pixels
        p0 = (490.0, 500.0)
        p1 = (510.0, 500.0)
        crossing_short = mgr.check_crossing(
            tripwire=tw,
            p0=p0,
            p1=p1,
            frame_width=1000,
            frame_height=1000,
            track_id="VEH-0004",
            timestamp=10.0,
        )
        assert crossing_short is None

        # Displacement of 80 pixels (from x=460 to x=540) >= 50 pixels
        p0_long = (460.0, 500.0)
        p1_long = (540.0, 500.0)
        crossing_long = mgr.check_crossing(
            tripwire=tw,
            p0=p0_long,
            p1=p1_long,
            frame_width=1000,
            frame_height=1000,
            track_id="VEH-0004",
            timestamp=11.0,
        )
        assert crossing_long is not None

    def test_12_cooldown_behavior(self):
        tw = Tripwire("TW-V", 1, (0.5, 0.2), (0.5, 0.8))
        mgr = TripwireManager(min_displacement_px=10.0, deadband_px=5.0, cooldown_sec=2.0)

        # First crossing at t = 10.0 -> Allowed
        c1 = mgr.check_crossing(
            tw, (400.0, 500.0), (600.0, 500.0), 1000, 1000,
            track_id="VEH-0005", timestamp=10.0
        )
        assert c1 is not None

        # Second crossing at t = 11.0 (elapsed 1.0s < 2.0s cooldown) -> Rejected
        c2 = mgr.check_crossing(
            tw, (600.0, 500.0), (400.0, 500.0), 1000, 1000,
            track_id="VEH-0005", timestamp=11.0
        )
        assert c2 is None

        # Third crossing at t = 12.5 (elapsed 2.5s >= 2.0s cooldown) -> Allowed
        c3 = mgr.check_crossing(
            tw, (600.0, 500.0), (400.0, 500.0), 1000, 1000,
            track_id="VEH-0005", timestamp=12.5
        )
        assert c3 is not None
        assert c3.direction == "OUT"

    def test_13_duplicate_segment_evaluation(self):
        tw = Tripwire("TW-V", 1, (0.5, 0.2), (0.5, 0.8))
        mgr = TripwireManager(cooldown_sec=0.0)  # zero cooldown to test exact duplicate detection

        p0 = (400.0, 500.0)
        p1 = (600.0, 500.0)
        t = 100.0

        # First evaluation
        c1 = mgr.check_crossing(tw, p0, p1, 1000, 1000, track_id="VEH-0006", timestamp=t)
        assert c1 is not None

        # Immediate re-evaluation of same segment and timestamp
        c2 = mgr.check_crossing(tw, p0, p1, 1000, 1000, track_id="VEH-0006", timestamp=t)
        assert c2 is None

    def test_14_independent_tracks_crossing_simultaneously(self):
        tw = Tripwire("TW-V", 1, (0.5, 0.2), (0.5, 0.8))
        mgr = TripwireManager(cooldown_sec=5.0)

        # Track 1 crosses at y=400 at t=10.0
        c1 = mgr.check_crossing(tw, (400.0, 400.0), (600.0, 400.0), 1000, 1000, track_id="VEH-0001", timestamp=10.0)
        # Track 2 crosses at y=600 at t=10.0 (simultaneous frame)
        c2 = mgr.check_crossing(tw, (400.0, 600.0), (600.0, 600.0), 1000, 1000, track_id="VEH-0002", timestamp=10.0)

        assert c1 is not None and c1.track_id == "VEH-0001"
        assert c2 is not None and c2.track_id == "VEH-0002"

    def test_15_independent_tripwires_and_cameras(self):
        tw_cam1 = Tripwire("TW-CAM1", camera_id=1, ptA=(0.5, 0.2), ptB=(0.5, 0.8))
        tw_cam2 = Tripwire("TW-CAM2", camera_id=2, ptA=(0.5, 0.2), ptB=(0.5, 0.8))

        mgr = TripwireManager()
        mgr.add_tripwire(tw_cam1)
        mgr.add_tripwire(tw_cam2)

        # Mock track crossing x=500
        history = deque([(1.0, 400.0, 500.0), (1.1, 600.0, 500.0)], maxlen=60)
        track = MockPersonTrack("PERSON-01", history=history)

        # Evaluating for camera 1 only
        crossings_cam1 = mgr.evaluate_track(track, 1000, 1000, camera_id=1)
        assert len(crossings_cam1) == 1
        assert crossings_cam1[0].tripwire_id == "TW-CAM1"

        # Evaluating for camera 2 only
        crossings_cam2 = mgr.evaluate_track(track, 1000, 1000, camera_id=2)
        assert len(crossings_cam2) == 1
        assert crossings_cam2[0].tripwire_id == "TW-CAM2"

    def test_16_invalid_frame_dimensions_and_non_finite_inputs(self):
        tw = Tripwire("TW-V", 1, (0.5, 0.2), (0.5, 0.8))
        mgr = TripwireManager()

        # Zero or negative frame dimensions
        with pytest.raises(ValueError, match="Invalid frame dimensions"):
            tw.to_pixel_endpoints(0, 480)
        with pytest.raises(ValueError, match="Invalid frame dimensions"):
            tw.to_pixel_endpoints(640, -10)

        # Non-finite coordinates in crossing query -> gracefully returns None
        assert mgr.check_crossing(tw, (float("nan"), 100.0), (600.0, 100.0), 1000, 1000, "T-1", 1.0) is None
        assert mgr.check_crossing(tw, (400.0, 100.0), (float("inf"), 100.0), 1000, 1000, "T-1", 1.0) is None

    def test_17_track_state_cleanup(self):
        tw = Tripwire("TW-V", 1, (0.5, 0.2), (0.5, 0.8))
        mgr = TripwireManager(cooldown_sec=5.0)

        # Record crossings for tracks 1, 2, 3
        mgr.check_crossing(tw, (400.0, 500.0), (600.0, 500.0), 1000, 1000, track_id="TRK-1", timestamp=10.0)
        mgr.check_crossing(tw, (400.0, 500.0), (600.0, 500.0), 1000, 1000, track_id="TRK-2", timestamp=10.0)
        mgr.check_crossing(tw, (400.0, 500.0), (600.0, 500.0), 1000, 1000, track_id="TRK-3", timestamp=10.0)

        assert len(mgr._track_states) == 3

        # Inactive tracks within max_age retention window are retained
        purged_early = mgr.cleanup_stale_tracks(active_track_ids={"TRK-2"}, max_age_sec=60.0, current_time=10.5)
        assert purged_early == 0
        assert len(mgr._track_states) == 3

        # Immediate inactive purge when max_age_sec is None (default)
        purged = mgr.cleanup_stale_tracks(active_track_ids={"TRK-2"})
        assert purged == 2
        assert len(mgr._track_states) == 1
        assert ("TW-V", "TRK-2") in mgr._track_states

    def test_18_all_direction_configurations(self):
        """
        Tests all 7 supported directions:
        left_to_right, right_to_left, forward, backward, in, out, bidirectional.
        Verifies both left-to-right motion and right-to-left motion for each configuration.
        """
        directions_expected = {
            "left_to_right": ("IN", "OUT"),
            "right_to_left": ("OUT", "IN"),
            "forward": ("IN", "OUT"),
            "backward": ("OUT", "IN"),
            "in": ("IN", "OUT"),
            "out": ("OUT", "IN"),
            "bidirectional": ("IN", "OUT"),
        }

        for config_dir, (exp_lr, exp_rl) in directions_expected.items():
            tw = Tripwire(
                tripwire_id=f"TW-{config_dir}",
                camera_id=1,
                ptA=(0.5, 0.2),
                ptB=(0.5, 0.8),
                entry_direction=config_dir,
            )
            mgr = TripwireManager(cooldown_sec=0.0)

            # Left to Right motion: (400, 500) -> (600, 500)
            c_lr = mgr.check_crossing(
                tw, (400.0, 500.0), (600.0, 500.0), 1000, 1000,
                track_id="T-LR", timestamp=1.0,
            )
            assert c_lr is not None, f"Failed crossing for {config_dir} (L->R)"
            assert c_lr.direction == exp_lr, f"Expected {exp_lr} for {config_dir} (L->R), got {c_lr.direction}"

            # Right to Left motion: (600, 500) -> (400, 500)
            c_rl = mgr.check_crossing(
                tw, (600.0, 500.0), (400.0, 500.0), 1000, 1000,
                track_id="T-RL", timestamp=1.0,
            )
            assert c_rl is not None, f"Failed crossing for {config_dir} (R->L)"
            assert c_rl.direction == exp_rl, f"Expected {exp_rl} for {config_dir} (R->L), got {c_rl.direction}"

    def test_19_crossing_ending_exactly_on_tripwire(self):
        """
        Tests crossing detection when trajectory endpoint lies exactly on the tripwire line.
        Start point is outside deadband, end point lands exactly on the tripwire.
        """
        tw = Tripwire("TW-ON-END", 1, (0.5, 0.2), (0.5, 0.8), entry_direction="left_to_right")
        mgr = TripwireManager(min_displacement_px=15.0, deadband_px=10.0, cooldown_sec=1.0)

        # p0=(400, 500) dist=100 > deadband(10), p1=(500, 500) on line (dist=0)
        c = mgr.check_crossing(
            tw, (400.0, 500.0), (500.0, 500.0), 1000, 1000,
            track_id="TRK-ON-END", timestamp=10.0,
        )
        assert c is not None
        assert c.direction == "IN"
        assert c.intersection_point == (500.0, 500.0)
        assert c.normalized_intersection_point == (0.5, 0.5)

    def test_20_crossing_starting_exactly_on_tripwire(self):
        """
        Tests crossing detection when trajectory starts exactly on the tripwire line
        and moves across into the other side outside deadband with prior side evidence.
        Also verifies boundary departure alone without prior side evidence returns None.
        """
        tw = Tripwire("TW-ON-START", 1, (0.5, 0.2), (0.5, 0.8), entry_direction="left_to_right")
        mgr = TripwireManager(min_displacement_px=15.0, deadband_px=10.0, cooldown_sec=1.0)

        # 1. Establish prior stable-side evidence on LEFT
        mgr.check_crossing(
            tw, (350.0, 500.0), (400.0, 500.0), 1000, 1000,
            track_id="TRK-ON-START", timestamp=9.0,
        )

        # 2. Starts on tripwire line (500, 500) and moves across to RIGHT (600, 500)
        c = mgr.check_crossing(
            tw, (500.0, 500.0), (600.0, 500.0), 1000, 1000,
            track_id="TRK-ON-START", timestamp=10.0,
        )
        assert c is not None
        assert c.direction == "IN"
        assert c.intersection_point == (500.0, 500.0)

        # 3. Boundary departure alone WITHOUT prior side evidence -> no crossing
        c_no_prior = mgr.check_crossing(
            tw, (500.0, 500.0), (600.0, 500.0), 1000, 1000,
            track_id="TRK-NO-PRIOR", timestamp=10.0,
        )
        assert c_no_prior is None

    def test_21_crossing_through_tripwire_endpoint(self):
        """
        Tests crossing passing through tripwire endpoints ptA and ptB.
        """
        # Tripwire from A(500, 200) to B(500, 800)
        tw = Tripwire("TW-ENDPOINTS", 1, (0.5, 0.2), (0.5, 0.8), entry_direction="left_to_right")
        mgr = TripwireManager(min_displacement_px=15.0, deadband_px=10.0, cooldown_sec=1.0)

        # Trajectory crossing through ptA (500, 200)
        c_a = mgr.check_crossing(
            tw, (400.0, 200.0), (600.0, 200.0), 1000, 1000,
            track_id="TRK-EPT-A", timestamp=10.0,
        )
        assert c_a is not None
        assert c_a.intersection_point == (500.0, 200.0)
        assert c_a.normalized_intersection_point == (0.5, 0.2)

        # Trajectory crossing through ptB (500, 800)
        c_b = mgr.check_crossing(
            tw, (400.0, 800.0), (600.0, 800.0), 1000, 1000,
            track_id="TRK-EPT-B", timestamp=10.0,
        )
        assert c_b is not None
        assert c_b.intersection_point == (500.0, 800.0)
        assert c_b.normalized_intersection_point == (0.5, 0.8)

    def test_22_repeated_boundary_observations(self):
        """
        Tests anti-jitter stability when an entity lands on the boundary line and stays there.
        Verifies only one initial crossing is emitted, and zero duplicate events or jitter events follow.
        """
        tw = Tripwire("TW-BOUNDARY-JITTER", 1, (0.5, 0.2), (0.5, 0.8), entry_direction="left_to_right")
        mgr = TripwireManager(min_displacement_px=10.0, deadband_px=10.0, cooldown_sec=1.0)

        # Step 1: Moves from (400, 500) onto the tripwire line (500, 500)
        c1 = mgr.check_crossing(
            tw, (400.0, 500.0), (500.0, 500.0), 1000, 1000,
            track_id="TRK-JITTER", timestamp=10.0,
        )
        assert c1 is not None

        # Step 2: Moves along the tripwire boundary (500, 500) -> (500, 530)
        c2 = mgr.check_crossing(
            tw, (500.0, 500.0), (500.0, 530.0), 1000, 1000,
            track_id="TRK-JITTER", timestamp=12.0,  # after cooldown
        )
        assert c2 is None, "Collinear motion along boundary must not emit crossing"

        # Step 3: Another movement along boundary (500, 530) -> (500, 560)
        c3 = mgr.check_crossing(
            tw, (500.0, 530.0), (500.0, 560.0), 1000, 1000,
            track_id="TRK-JITTER", timestamp=14.0,
        )
        assert c3 is None, "Continued collinear motion along boundary must not emit crossing"

    def test_23_invalid_timestamps(self):
        """
        Tests that invalid timestamps (negative, NaN, inf) are rejected safely.
        """
        tw = Tripwire("TW-TS", 1, (0.5, 0.2), (0.5, 0.8))
        mgr = TripwireManager()

        p0 = (400.0, 500.0)
        p1 = (600.0, 500.0)

        # Negative timestamp
        assert mgr.check_crossing(tw, p0, p1, 1000, 1000, "T-TS", timestamp=-1.0) is None
        # NaN timestamp
        assert mgr.check_crossing(tw, p0, p1, 1000, 1000, "T-TS", timestamp=float("nan")) is None
        # Inf timestamp
        assert mgr.check_crossing(tw, p0, p1, 1000, 1000, "T-TS", timestamp=float("inf")) is None

    def test_24_malformed_coordinates(self):
        """
        Tests handling of malformed coordinates in both Tripwire configuration and check_crossing queries.
        """
        # Tripwire config malformed coordinates
        with pytest.raises(ValueError, match="must be a 2-element"):
            Tripwire("TW-ERR", 1, (0.5,), (0.5, 0.8))
        with pytest.raises(ValueError, match="must be numeric"):
            Tripwire("TW-ERR", 1, ("bad", 0.2), (0.5, 0.8))
        with pytest.raises(ValueError, match="must be a 2-element"):
            Tripwire("TW-ERR", 1, (0.5, 0.2, 0.1), (0.5, 0.8))

        # Query points malformed -> check_crossing returns None safely
        tw = Tripwire("TW-VALID", 1, (0.5, 0.2), (0.5, 0.8))
        mgr = TripwireManager()

        assert mgr.check_crossing(tw, "not-a-tuple", (600.0, 500.0), 1000, 1000, "T1", 1.0) is None
        assert mgr.check_crossing(tw, (400.0, 500.0), ("bad", 500.0), 1000, 1000, "T1", 1.0) is None
        assert mgr.check_crossing(tw, (400.0,), (600.0, 500.0), 1000, 1000, "T1", 1.0) is None
        assert mgr.check_crossing(tw, (400.0, 500.0, 10.0), (600.0, 500.0), 1000, 1000, "T1", 1.0) is None

    def test_25_individual_track_cleanup(self):
        """
        Tests explicit per-track cleanup via cleanup_track(track_id).
        """
        tw = Tripwire("TW-CLEANUP", 1, (0.5, 0.2), (0.5, 0.8))
        mgr = TripwireManager()

        mgr.check_crossing(tw, (400.0, 500.0), (600.0, 500.0), 1000, 1000, track_id="TRK-A", timestamp=10.0)
        mgr.check_crossing(tw, (400.0, 500.0), (600.0, 500.0), 1000, 1000, track_id="TRK-B", timestamp=10.0)
        mgr.check_crossing(tw, (400.0, 500.0), (600.0, 500.0), 1000, 1000, track_id="TRK-C", timestamp=10.0)

        assert len(mgr._track_states) == 3

        # Clean up only TRK-B
        removed = mgr.cleanup_track("TRK-B")
        assert removed == 1
        assert len(mgr._track_states) == 2
        assert ("TW-CLEANUP", "TRK-A") in mgr._track_states
        assert ("TW-CLEANUP", "TRK-B") not in mgr._track_states
        assert ("TW-CLEANUP", "TRK-C") in mgr._track_states

    def test_26_left_to_online_to_left_retreat(self):
        """
        Tests entity moving LEFT -> ON_LINE -> LEFT:
        Must emit one IN event when reaching the line, and NO false OUT event upon retreating.
        """
        tw = Tripwire("TW-RETREAT-L", 1, (0.5, 0.2), (0.5, 0.8), entry_direction="left_to_right")
        mgr = TripwireManager(min_displacement_px=10.0, deadband_px=10.0, cooldown_sec=1.0)

        # Step 1: Moves LEFT -> ON_LINE (400, 500) -> (500, 500)
        c1 = mgr.check_crossing(
            tw, (400.0, 500.0), (500.0, 500.0), 1000, 1000,
            track_id="TRK-RET-L", timestamp=10.0,
        )
        assert c1 is not None
        assert c1.direction == "IN"

        # Step 2: Retreats ON_LINE -> LEFT (500, 500) -> (400, 500) after cooldown
        c2 = mgr.check_crossing(
            tw, (500.0, 500.0), (400.0, 500.0), 1000, 1000,
            track_id="TRK-RET-L", timestamp=12.0,
        )
        assert c2 is None, "Retreating back to original side must not emit false OUT"

        # Step 3: Continues moving further on LEFT (400, 500) -> (350, 500)
        c3 = mgr.check_crossing(
            tw, (400.0, 500.0), (350.0, 500.0), 1000, 1000,
            track_id="TRK-RET-L", timestamp=13.0,
        )
        assert c3 is None

    def test_27_right_to_online_to_right_retreat(self):
        """
        Tests entity moving RIGHT -> ON_LINE -> RIGHT:
        Must emit one OUT event when reaching the line, and NO false IN event upon retreating.
        """
        tw = Tripwire("TW-RETREAT-R", 1, (0.5, 0.2), (0.5, 0.8), entry_direction="left_to_right")
        mgr = TripwireManager(min_displacement_px=10.0, deadband_px=10.0, cooldown_sec=1.0)

        # Step 1: Moves RIGHT -> ON_LINE (600, 500) -> (500, 500)
        c1 = mgr.check_crossing(
            tw, (600.0, 500.0), (500.0, 500.0), 1000, 1000,
            track_id="TRK-RET-R", timestamp=10.0,
        )
        assert c1 is not None
        assert c1.direction == "OUT"

        # Step 2: Retreats ON_LINE -> RIGHT (500, 500) -> (600, 500) after cooldown
        c2 = mgr.check_crossing(
            tw, (500.0, 500.0), (600.0, 500.0), 1000, 1000,
            track_id="TRK-RET-R", timestamp=12.0,
        )
        assert c2 is None, "Retreating back to original side must not emit false IN"

        # Step 3: Continues moving further on RIGHT (600, 500) -> (650, 500)
        c3 = mgr.check_crossing(
            tw, (600.0, 500.0), (650.0, 500.0), 1000, 1000,
            track_id="TRK-RET-R", timestamp=13.0,
        )
        assert c3 is None

    def test_28_left_to_online_to_right_continuation(self):
        """
        Tests legitimate multi-step crossing LEFT -> ON_LINE -> RIGHT:
        Must emit exactly one IN event across the entire crossing without duplicate emission.
        """
        tw = Tripwire("TW-CONT-LR", 1, (0.5, 0.2), (0.5, 0.8), entry_direction="left_to_right")
        mgr = TripwireManager(min_displacement_px=10.0, deadband_px=10.0, cooldown_sec=1.0)

        # Step 1: Moves LEFT -> ON_LINE (400, 500) -> (500, 500)
        c1 = mgr.check_crossing(
            tw, (400.0, 500.0), (500.0, 500.0), 1000, 1000,
            track_id="TRK-CONT-LR", timestamp=10.0,
        )
        assert c1 is not None
        assert c1.direction == "IN"

        # Step 2: Continues ON_LINE -> RIGHT (500, 500) -> (600, 500) after cooldown
        c2 = mgr.check_crossing(
            tw, (500.0, 500.0), (600.0, 500.0), 1000, 1000,
            track_id="TRK-CONT-LR", timestamp=12.0,
        )
        assert c2 is None, "Completing crossing across boundary must not emit duplicate IN"

    def test_29_right_to_online_to_left_continuation(self):
        """
        Tests legitimate multi-step crossing RIGHT -> ON_LINE -> LEFT:
        Must emit exactly one OUT event across the entire crossing without duplicate emission.
        """
        tw = Tripwire("TW-CONT-RL", 1, (0.5, 0.2), (0.5, 0.8), entry_direction="left_to_right")
        mgr = TripwireManager(min_displacement_px=10.0, deadband_px=10.0, cooldown_sec=1.0)

        # Step 1: Moves RIGHT -> ON_LINE (600, 500) -> (500, 500)
        c1 = mgr.check_crossing(
            tw, (600.0, 500.0), (500.0, 500.0), 1000, 1000,
            track_id="TRK-CONT-RL", timestamp=10.0,
        )
        assert c1 is not None
        assert c1.direction == "OUT"

        # Step 2: Continues ON_LINE -> LEFT (500, 500) -> (400, 500) after cooldown
        c2 = mgr.check_crossing(
            tw, (500.0, 500.0), (400.0, 500.0), 1000, 1000,
            track_id="TRK-CONT-RL", timestamp=12.0,
        )
        assert c2 is None, "Completing crossing across boundary must not emit duplicate OUT"

    def test_30_repeated_boundary_observations_and_jitter(self):
        """
        Tests that lingering on the boundary line or small deadband jitter produces zero false/duplicate events.
        """
        tw = Tripwire("TW-JITTER-ADV", 1, (0.5, 0.2), (0.5, 0.8), entry_direction="left_to_right")
        mgr = TripwireManager(min_displacement_px=10.0, deadband_px=10.0, cooldown_sec=1.0)

        # Step 1: Enters boundary from LEFT
        c1 = mgr.check_crossing(
            tw, (400.0, 500.0), (500.0, 500.0), 1000, 1000,
            track_id="TRK-JIT-ADV", timestamp=10.0,
        )
        assert c1 is not None
        assert c1.direction == "IN"

        # Step 2: Collinear movement along boundary
        c2 = mgr.check_crossing(
            tw, (500.0, 500.0), (500.0, 530.0), 1000, 1000,
            track_id="TRK-JIT-ADV", timestamp=12.0,
        )
        assert c2 is None

        # Step 3: Continued collinear movement on boundary
        c3 = mgr.check_crossing(
            tw, (500.0, 530.0), (500.0, 510.0), 1000, 1000,
            track_id="TRK-JIT-ADV", timestamp=14.0,
        )
        assert c3 is None

        # Step 4: Small jitter within deadband (3px offset < 10px deadband)
        c4 = mgr.check_crossing(
            tw, (500.0, 510.0), (503.0, 525.0), 1000, 1000,
            track_id="TRK-JIT-ADV", timestamp=16.0,
        )
        assert c4 is None

        # Step 5: Jitter back to exact boundary line
        c5 = mgr.check_crossing(
            tw, (503.0, 525.0), (500.0, 500.0), 1000, 1000,
            track_id="TRK-JIT-ADV", timestamp=18.0,
        )
        assert c5 is None

    def test_31_active_track_cleanup_protection_with_old_timestamp(self):
        """
        Tests that an active track whose stored timestamp is very old is strictly protected
        and NEVER purged by cleanup_stale_tracks while present in active_track_ids.
        """
        tw = Tripwire("TW-PROTECT", 1, (0.5, 0.2), (0.5, 0.8))
        mgr = TripwireManager()

        # Register crossing at timestamp t=10.0
        mgr.check_crossing(
            tw, (400.0, 500.0), (600.0, 500.0), 1000, 1000,
            track_id="TRK-IMMORTAL", timestamp=10.0,
        )
        assert ("TW-PROTECT", "TRK-IMMORTAL") in mgr._track_states

        # Time advanced by 2000 seconds (age = 1990s >> max_age_sec = 60s)
        # Because TRK-IMMORTAL is passed in active_track_ids, it MUST NOT be purged
        purged = mgr.cleanup_stale_tracks(
            active_track_ids={"TRK-IMMORTAL"}, max_age_sec=60.0, current_time=2000.0
        )
        assert purged == 0
        assert ("TW-PROTECT", "TRK-IMMORTAL") in mgr._track_states

        # When it is no longer active, cleanup correctly purges it
        purged_inactive = mgr.cleanup_stale_tracks(
            active_track_ids=set(), max_age_sec=60.0, current_time=2000.0
        )
        assert purged_inactive == 1
        assert ("TW-PROTECT", "TRK-IMMORTAL") not in mgr._track_states
