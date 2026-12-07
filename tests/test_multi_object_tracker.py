"""
Unit and Integration Test Suite for SafeWatch MultiObjectTracker (M7.2)
Verifies:
  1. Track creation and category-prefixed IDs (VEH, ANI, OBJ, WPN)
  2. Persistent ID across consecutive fresh detections
  3. Velocity and direction calculation
  4. Category isolation (hard constraint)
  5. Multiple simultaneous objects
  6. Crossing paths and identity-switch resistance
  7. Temporary occlusion and recovery
  8. Track expiration after grace period
  9. Correct lifecycle transitions (TENTATIVE -> CONFIRMED -> LOST -> EXPIRED)
  10. Duplicate cached detections do not increase hit counts
  11. Intermediate frames predict positions without duplicate history entries
  12. One-to-one detection assignment
  13. Thread-safe tracker operations
  14. Existing person tracker regression protection
"""

from pathlib import Path
import sys
import threading
import time
import numpy as np
import pytest

# Ensure repo root is on sys.path
ROOT_DIR = Path(__file__).resolve().parent.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from app.vision.object_tracker import MultiObjectTracker, ObjectTrack, TrackerResult, compute_iou
from app.vision.tracker import MultiPersonTracker, Track


class TestMultiObjectTracker:

    def test_01_track_creation_and_category_prefixed_ids(self):
        tracker = MultiObjectTracker()
        detections = [
            {"bbox": (10, 10, 50, 50), "category": "vehicle", "label": "Car", "confidence": 0.85, "class_id": 2},
            {"bbox": (100, 100, 30, 30), "category": "animal", "label": "Dog", "confidence": 0.80, "class_id": 16},
            {"bbox": (200, 200, 20, 20), "category": "object", "label": "Backpack", "confidence": 0.75, "class_id": 24},
            {"bbox": (300, 300, 15, 15), "category": "weapon", "label": "Knife", "confidence": 0.70, "class_id": 43},
        ]

        result = tracker.update(detections, current_time=1000.0, is_fresh=True)
        assert len(result.new_tracks) == 4
        active = result.active_tracks

        assert "VEH-0001" in active
        assert "ANI-0001" in active
        assert "OBJ-0001" in active
        assert "WPN-0001" in active

        car_track = active["VEH-0001"]
        assert car_track.numeric_id == 1
        assert car_track.category == "vehicle"
        assert car_track.label == "Car"
        assert car_track.confidence == 0.85
        assert car_track.class_id == 2
        assert car_track.hits == 1
        assert car_track.state == "CONFIRMED"

        # Check numeric ID sequencing
        assert active["ANI-0001"].numeric_id == 2
        assert active["OBJ-0001"].numeric_id == 3
        assert active["WPN-0001"].numeric_id == 4

    def test_02_persistent_id_across_consecutive_fresh_detections(self):
        tracker = MultiObjectTracker()
        t = 100.0
        # Object moving 5 pixels right per 0.1s
        for step in range(5):
            dets = [{"bbox": (50 + step * 5, 50, 40, 40), "category": "vehicle", "label": "Car", "confidence": 0.88}]
            res = tracker.update(dets, current_time=t + step * 0.1, is_fresh=True)
            if step == 0:
                assert len(res.new_tracks) == 1
                assert "VEH-0001" in res.active_tracks
            else:
                assert len(res.new_tracks) == 0
                assert len(res.updated_tracks) == 1
                assert res.updated_tracks[0].track_id == "VEH-0001"
                assert res.updated_tracks[0].hits == step + 1

        track = tracker.get_track("VEH-0001")
        assert track is not None
        assert track.hits == 5
        assert len(track.history) == 5

    def test_03_velocity_and_direction_calculation(self):
        tracker = MultiObjectTracker(velocity_alpha=1.0)  # Use alpha=1.0 for exact instant velocity check
        # Initial position at t = 10.0, cx = 100, cy = 100
        tracker.update(
            [{"bbox": (80, 80, 40, 40), "category": "vehicle", "label": "Car", "confidence": 0.9}],
            current_time=10.0,
            is_fresh=True
        )
        # Moved to cx = 130, cy = 100 at t = 10.1 (dx = +30, dt = 0.1s -> vx = 300 px/s)
        res = tracker.update(
            [{"bbox": (110, 80, 40, 40), "category": "vehicle", "label": "Car", "confidence": 0.9}],
            current_time=10.1,
            is_fresh=True
        )

        track = res.updated_tracks[0]
        vx, vy = track.velocity
        assert pytest.approx(vx, rel=1e-2) == 300.0
        assert pytest.approx(vy, abs=1e-2) == 0.0
        assert pytest.approx(track.speed, rel=1e-2) == 300.0

    def test_04_category_isolation_hard_constraint(self):
        tracker = MultiObjectTracker()
        # Initial vehicle detection
        tracker.update(
            [{"bbox": (100, 100, 50, 50), "category": "vehicle", "label": "Car", "confidence": 0.9}],
            current_time=1.0,
            is_fresh=True
        )
        assert "VEH-0001" in tracker.tracks

        # Next frame: Animal detection at identical coordinates
        res = tracker.update(
            [{"bbox": (100, 100, 50, 50), "category": "animal", "label": "Dog", "confidence": 0.85}],
            current_time=1.1,
            is_fresh=True
        )

        # Vehicle must NOT be matched by Animal; Animal must create new track ANI-0001
        assert "ANI-0001" in res.active_tracks
        assert len(res.new_tracks) == 1
        assert res.new_tracks[0].track_id == "ANI-0001"
        # VEH-0001 must be marked as lost
        assert len(res.lost_tracks) == 1
        assert res.lost_tracks[0].track_id == "VEH-0001"
        assert res.lost_tracks[0].state == "LOST"

    def test_05_multiple_simultaneous_objects(self):
        tracker = MultiObjectTracker()
        dets = [
            {"bbox": (10, 10, 40, 40), "category": "vehicle", "label": "Truck", "confidence": 0.9},
            {"bbox": (200, 200, 30, 30), "category": "vehicle", "label": "Car", "confidence": 0.85},
            {"bbox": (400, 300, 25, 25), "category": "animal", "label": "Cat", "confidence": 0.8},
        ]
        res = tracker.update(dets, current_time=10.0, is_fresh=True)
        assert len(res.active_tracks) == 3
        assert "VEH-0001" in res.active_tracks
        assert "VEH-0002" in res.active_tracks
        assert "ANI-0001" in res.active_tracks

        # Update all 3 in next frame
        dets_step2 = [
            {"bbox": (15, 10, 40, 40), "category": "vehicle", "label": "Truck", "confidence": 0.91},
            {"bbox": (205, 200, 30, 30), "category": "vehicle", "label": "Car", "confidence": 0.86},
            {"bbox": (402, 300, 25, 25), "category": "animal", "label": "Cat", "confidence": 0.82},
        ]
        res2 = tracker.update(dets_step2, current_time=10.1, is_fresh=True)
        assert len(res2.updated_tracks) == 3
        assert len(res2.new_tracks) == 0

    def test_06_crossing_paths_and_identity_switch_resistance(self):
        tracker = MultiObjectTracker(velocity_alpha=0.8)
        # Car 1 moves left-to-right at 100 px/s: cx starts at 100, moves +10 per 0.1s
        # Car 2 moves right-to-left at 100 px/s: cx starts at 180, moves -10 per 0.1s
        # They cross around x = 140 at t = 10.4

        # Frames 1-3: Establish velocities
        for i, t in enumerate([10.0, 10.1, 10.2]):
            c1_x = 100 + i * 10
            c2_x = 180 - i * 10
            dets = [
                {"bbox": (c1_x - 15, 100, 30, 30), "category": "vehicle", "label": "Car", "confidence": 0.9},
                {"bbox": (c2_x - 15, 100, 30, 30), "category": "vehicle", "label": "Car", "confidence": 0.9},
            ]
            tracker.update(dets, current_time=t, is_fresh=True)

        assert "VEH-0001" in tracker.tracks
        assert "VEH-0002" in tracker.tracks
        track1 = tracker.get_track("VEH-0001")
        track2 = tracker.get_track("VEH-0002")
        assert track1.velocity[0] > 0  # moving right
        assert track2.velocity[0] < 0  # moving left

        # Crossing frame at t = 10.4 (c1 at 140, c2 at 140)
        dets_cross = [
            {"bbox": (140 - 15, 100, 30, 30), "category": "vehicle", "label": "Car", "confidence": 0.9},
            {"bbox": (140 - 15, 100, 30, 30), "category": "vehicle", "label": "Car", "confidence": 0.9},
        ]
        tracker.update(dets_cross, current_time=10.4, is_fresh=True)

        # Post-crossing frame at t = 10.6 (c1 at 160, c2 at 120)
        dets_post = [
            {"bbox": (160 - 15, 100, 30, 30), "category": "vehicle", "label": "Car", "confidence": 0.9},
            {"bbox": (120 - 15, 100, 30, 30), "category": "vehicle", "label": "Car", "confidence": 0.9},
        ]
        tracker.update(dets_post, current_time=10.6, is_fresh=True)

        # Verify Car 1 is now at 160 and Car 2 is at 120 (no identity swap)
        assert track1.centroid[0] > 150
        assert track2.centroid[0] < 130

    def test_07_temporary_occlusion_and_recovery(self):
        tracker = MultiObjectTracker(grace_period_sec=3.0)
        # Seen at t = 1.0, 1.1
        tracker.update(
            [{"bbox": (100, 100, 40, 40), "category": "vehicle", "label": "Car", "confidence": 0.9}],
            current_time=1.0,
            is_fresh=True
        )
        tracker.update(
            [{"bbox": (105, 100, 40, 40), "category": "vehicle", "label": "Car", "confidence": 0.9}],
            current_time=1.1,
            is_fresh=True
        )

        track = tracker.get_track("VEH-0001")
        assert track.state == "CONFIRMED"

        # Occluded for 2 fresh cycles at t = 1.3, 1.5
        res_occ1 = tracker.update([], current_time=1.3, is_fresh=True)
        assert track.state == "LOST"
        assert track.missed_detections == 1

        res_occ2 = tracker.update([], current_time=1.5, is_fresh=True)
        assert track.state == "LOST"
        assert track.missed_detections == 2

        # Recovered at t = 1.8 nearby
        res_rec = tracker.update(
            [{"bbox": (120, 100, 40, 40), "category": "vehicle", "label": "Car", "confidence": 0.9}],
            current_time=1.8,
            is_fresh=True
        )
        assert len(res_rec.updated_tracks) == 1
        assert res_rec.updated_tracks[0].track_id == "VEH-0001"
        assert track.state == "CONFIRMED"
        assert track.missed_detections == 0

    def test_08_track_expiration_after_grace_period(self):
        tracker = MultiObjectTracker(grace_period_sec=2.0)
        tracker.update(
            [{"bbox": (50, 50, 30, 30), "category": "animal", "label": "Dog", "confidence": 0.8}],
            current_time=10.0,
            is_fresh=True
        )
        assert "ANI-0001" in tracker.tracks

        # Update within grace period (t = 11.5, elapsed = 1.5s < 2.0s)
        res_within = tracker.update([], current_time=11.5, is_fresh=True)
        assert "ANI-0001" in tracker.tracks
        assert len(res_within.expired_tracks) == 0

        # Update beyond grace period (t = 12.5, elapsed = 2.5s > 2.0s)
        res_expired = tracker.update([], current_time=12.5, is_fresh=True)
        assert "ANI-0001" not in tracker.tracks
        assert len(res_expired.expired_tracks) == 1
        assert res_expired.expired_tracks[0].track_id == "ANI-0001"
        assert res_expired.expired_tracks[0].state == "EXPIRED"

    def test_09_correct_lifecycle_transitions(self):
        # min_hits_to_confirm = 2: begins TENTATIVE, confirms on 2nd hit
        tracker = MultiObjectTracker(grace_period_sec=2.0, min_hits_to_confirm=2)
        # Hit 1
        tracker.update(
            [{"bbox": (10, 10, 20, 20), "category": "object", "label": "Backpack", "confidence": 0.7}],
            current_time=1.0,
            is_fresh=True
        )
        track = tracker.get_track("OBJ-0001")
        assert track.state == "TENTATIVE"

        # Hit 2 -> CONFIRMED
        tracker.update(
            [{"bbox": (12, 10, 20, 20), "category": "object", "label": "Backpack", "confidence": 0.75}],
            current_time=1.1,
            is_fresh=True
        )
        assert track.state == "CONFIRMED"

        # Miss -> LOST
        tracker.update([], current_time=1.3, is_fresh=True)
        assert track.state == "LOST"

        # Re-detect -> CONFIRMED
        tracker.update(
            [{"bbox": (14, 10, 20, 20), "category": "object", "label": "Backpack", "confidence": 0.78}],
            current_time=1.5,
            is_fresh=True
        )
        assert track.state == "CONFIRMED"

        # Expiration -> EXPIRED
        tracker.update([], current_time=4.0, is_fresh=True)
        assert track.state == "EXPIRED"
        assert "OBJ-0001" not in tracker.tracks

    def test_10_duplicate_cached_detections_do_not_increase_hit_counts(self):
        tracker = MultiObjectTracker()
        det = [{"bbox": (10, 10, 30, 30), "category": "vehicle", "label": "Car", "confidence": 0.85}]

        # Frame 0: Fresh inference
        res0 = tracker.update(det, current_time=100.0, is_fresh=True)
        track = tracker.get_track("VEH-0001")
        assert track.hits == 1

        # Frames 1, 2, 3: Cached intermediate frames
        for frame in [1, 2, 3]:
            res_cached = tracker.update(det, current_time=100.0 + frame * 0.033, is_fresh=False)
            assert track.hits == 1, f"Hits incremented on cached frame {frame}!"
            assert len(res_cached.new_tracks) == 0
            assert len(res_cached.updated_tracks) == 0

        # Frame 4: Next fresh inference cycle
        res4 = tracker.update(det, current_time=100.133, is_fresh=True)
        assert track.hits == 2

    def test_11_intermediate_frames_predict_positions_without_duplicate_history(self):
        tracker = MultiObjectTracker(velocity_alpha=1.0)
        # Establish velocity moving right at 200 px/s
        tracker.update(
            [{"bbox": (100, 100, 40, 40), "category": "vehicle", "label": "Car", "confidence": 0.9}],
            current_time=10.0,
            is_fresh=True
        )
        tracker.update(
            [{"bbox": (120, 100, 40, 40), "category": "vehicle", "label": "Car", "confidence": 0.9}],
            current_time=10.1,
            is_fresh=True
        )

        track = tracker.get_track("VEH-0001")
        assert len(track.history) == 2

        # 3 cached frames at 10.133, 10.166, 10.200
        cached_det = [{"bbox": (120, 100, 40, 40), "category": "vehicle", "label": "Car", "confidence": 0.9}]
        tracker.update(cached_det, current_time=10.133, is_fresh=False)
        tracker.update(cached_det, current_time=10.166, is_fresh=False)
        tracker.update(cached_det, current_time=10.200, is_fresh=False)

        # History length must remain 2 (no duplicate entries from cached frames)
        assert len(track.history) == 2

        # Predicted bbox must reflect movement
        pred_bbox = track.predict(10.200)
        assert pred_bbox[0] > 120  # Has projected forward based on velocity

    def test_12_one_to_one_detection_assignment(self):
        tracker = MultiObjectTracker()
        # 2 distinct vehicle tracks
        tracker.update([
            {"bbox": (10, 10, 30, 30), "category": "vehicle", "label": "Car", "confidence": 0.9},
            {"bbox": (100, 100, 30, 30), "category": "vehicle", "label": "Car", "confidence": 0.9},
        ], current_time=1.0, is_fresh=True)

        assert len(tracker.tracks) == 2

        # Single detection appears near track 1
        res = tracker.update([
            {"bbox": (12, 10, 30, 30), "category": "vehicle", "label": "Car", "confidence": 0.9},
        ], current_time=1.1, is_fresh=True)

        # Exactly 1 updated, exactly 1 lost
        assert len(res.updated_tracks) == 1
        assert res.updated_tracks[0].track_id == "VEH-0001"
        assert len(res.lost_tracks) == 1
        assert res.lost_tracks[0].track_id == "VEH-0002"

    def test_13_thread_safe_tracker_operations(self):
        tracker = MultiObjectTracker()
        errors = []

        def worker_updates(thread_id):
            try:
                for step in range(50):
                    dets = [
                        {"bbox": (step * 2, 10 + thread_id * 20, 25, 25), "category": "vehicle", "label": "Car", "confidence": 0.8},
                        {"bbox": (100, 50 + thread_id * 10, 15, 15), "category": "animal", "label": "Dog", "confidence": 0.75},
                    ]
                    tracker.update(dets, current_time=100.0 + step * 0.05, is_fresh=(step % 2 == 0))
                    time.sleep(0.001)
            except Exception as e:
                errors.append(e)

        def worker_reads():
            try:
                for _ in range(50):
                    _ = tracker.get_active_tracks()
                    _ = tracker.get_track("VEH-0001")
                    time.sleep(0.001)
            except Exception as e:
                errors.append(e)

        threads = [
            threading.Thread(target=worker_updates, args=(1,)),
            threading.Thread(target=worker_updates, args=(2,)),
            threading.Thread(target=worker_reads),
            threading.Thread(target=worker_reads),
        ]

        for th in threads:
            th.start()
        for th in threads:
            th.join()

        assert len(errors) == 0, f"Thread safety errors encountered: {errors}"
        assert len(tracker.get_active_tracks()) > 0

    def test_14_existing_person_tracker_regression_protection(self):
        # Verify MultiPersonTracker from tracker.py works independently
        person_tracker = MultiPersonTracker(grace_period_sec=3.0)
        boxes = [(50, 50, 60, 120)]
        tracks = person_tracker.update(boxes, current_time=1.0)
        assert len(tracks) == 1
        assert 1 in tracks
        ptrack = tracks[1]
        assert isinstance(ptrack, Track)
        assert ptrack.recognized_name == "Detecting..."

        # Update with vote
        person_tracker.apply_recognition_vote(1, {"is_unknown": False, "person_name": "Resident Alice", "person_id": 42})
        assert ptrack.recognized_name == "Resident Alice"
        assert ptrack.person_id == 42


def test_compute_iou_utility():
    boxA = (0, 0, 10, 10)
    boxB = (0, 0, 10, 10)
    assert compute_iou(boxA, boxB) == 1.0

    boxC = (10, 10, 10, 10)
    assert compute_iou(boxA, boxC) == 0.0

    boxD = (5, 0, 10, 10)
    # Area A = 100, Area D = 100, Intersection = 5x10 = 50, Union = 150 -> IoU = 50/150 = 1/3
    assert pytest.approx(compute_iou(boxA, boxD), rel=1e-3) == 1.0 / 3.0
