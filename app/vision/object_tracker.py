"""
SafeWatch Unified Multi-Object Tracker (M7.2)
Provides high-performance, lightweight multi-object tracking for non-person entities:
  - Vehicles (cars, trucks, motorcycles, buses, bicycles)
  - Animals (dogs, cats, birds, horses, etc.)
  - Objects / Packages (backpacks, suitcases, handbags, bottles)
  - Weapons (flagged items for human review)

Preserves MultiPersonTracker completely untouched in tracker.py.
Runs in pure Python / NumPy with zero heavy dependencies (no PyTorch, no Ultralytics, no DeepSORT).
Incorporates kinematic centroid prediction, IoU-assisted matching, category-hard constraints,
and explicit detection-caching / intermediate-frame prediction awareness.
"""

from collections import deque
from dataclasses import dataclass, field
import math
import threading
import time
from typing import Any, Dict, List, Optional, Tuple
import numpy as np


def compute_iou(boxA: Tuple[int, int, int, int], boxB: Tuple[int, int, int, int]) -> float:
    """Computes Intersection over Union (IoU) for two boxes formatted as (x, y, w, h)."""
    xA = max(boxA[0], boxB[0])
    yA = max(boxA[1], boxB[1])
    xB = min(boxA[0] + boxA[2], boxB[0] + boxB[2])
    yB = min(boxA[1] + boxA[3], boxB[1] + boxB[3])

    interW = max(0, xB - xA)
    interH = max(0, yB - yA)
    interArea = interW * interH

    boxAArea = boxA[2] * boxA[3]
    boxBArea = boxB[2] * boxB[3]

    unionArea = float(boxAArea + boxBArea - interArea)
    if unionArea <= 0.0:
        return 0.0
    return float(interArea / unionArea)


class ObjectTrack:
    """
    State and kinematics container for a single tracked non-person entity.
    Maintains category-prefixed persistent ID, velocity vectors, and bounded trajectory history.
    """

    def __init__(
        self,
        track_id: str,
        numeric_id: int,
        bbox: Tuple[int, int, int, int],
        category: str,
        label: str,
        confidence: float,
        current_time: float,
        class_id: int = -1,
        min_hits_to_confirm: int = 1,
    ):
        self.track_id = track_id  # e.g. "VEH-0001", "ANI-0002"
        self.numeric_id = int(numeric_id)
        self.bbox = tuple(int(v) for v in bbox)  # (x, y, w, h)
        self.centroid = (
            float(self.bbox[0] + self.bbox[2] / 2.0),
            float(self.bbox[1] + self.bbox[3] / 2.0),
        )
        self.category = category.lower()
        self.label = label
        self.class_id = int(class_id)
        self.confidence = float(confidence)

        # Timestamps & observation stats
        self.first_seen_time = float(current_time)
        self.last_seen_time = float(current_time)
        self.last_fresh_seen_time = float(current_time)
        self.hits = 1
        self.missed_detections = 0

        # Lifecycle state: TENTATIVE, CONFIRMED, LOST, EXPIRED
        self.min_hits_to_confirm = max(1, int(min_hits_to_confirm))
        self.state = "CONFIRMED" if self.hits >= self.min_hits_to_confirm else "TENTATIVE"

        # Trajectory history: bounded deque of (timestamp, cx, cy, w, h)
        self.history = deque(maxlen=60)
        self.history.append((
            self.first_seen_time,
            self.centroid[0],
            self.centroid[1],
            self.bbox[2],
            self.bbox[3],
        ))

        # Kinematics: smoothed velocity in pixels/second and scalar speed
        self.velocity = (0.0, 0.0)
        self.speed = 0.0

        # Pipeline integration and alert deduplication
        self.event_logged = False
        self.alert_fired = False
        self.snapshot_path: Optional[str] = None
        self.zone_presence: Dict[Any, bool] = {}

        # Temporary projected bbox for cached frames
        self.predicted_bbox: Optional[Tuple[int, int, int, int]] = None

    @property
    def formatted_id(self) -> str:
        """Alias for category-prefixed persistent track_id."""
        return self.track_id

    def time_since_update(self, current_time: float) -> float:
        """Returns elapsed seconds since last confirmed observation."""
        return max(0.0, float(current_time) - self.last_seen_time)

    def predict(self, current_time: float) -> Tuple[int, int, int, int]:
        """
        Projects track position to current_time using linear velocity kinematics.
        CRITICAL: Does NOT append to trajectory history and does NOT increment hit counts.
        """
        dt = max(0.0, float(current_time) - self.last_seen_time)
        pred_cx = self.centroid[0] + self.velocity[0] * dt
        pred_cy = self.centroid[1] + self.velocity[1] * dt
        pred_w = self.bbox[2]
        pred_h = self.bbox[3]
        pred_x = int(round(pred_cx - pred_w / 2.0))
        pred_y = int(round(pred_cy - pred_h / 2.0))

        self.predicted_bbox = (pred_x, pred_y, pred_w, pred_h)
        return self.predicted_bbox

    def update(
        self,
        bbox: Tuple[int, int, int, int],
        confidence: float,
        current_time: float,
        label: Optional[str] = None,
        class_id: Optional[int] = None,
        velocity_alpha: float = 0.6,
    ) -> None:
        """
        Updates the track with a FRESH detection observation:
        Computes smoothed velocity, updates centroid and bbox, increments hits,
        and appends the true observed position to trajectory history.
        """
        now = float(current_time)
        dt = max(1e-4, now - self.last_seen_time)
        new_bbox = tuple(int(v) for v in bbox)
        new_cx = float(new_bbox[0] + new_bbox[2] / 2.0)
        new_cy = float(new_bbox[1] + new_bbox[3] / 2.0)

        # Compute raw velocity from displacement
        raw_vx = (new_cx - self.centroid[0]) / dt
        raw_vy = (new_cy - self.centroid[1]) / dt

        # Smooth velocity using exponential moving average
        if self.hits == 1 and self.velocity == (0.0, 0.0):
            # First transition: direct assignment
            vx = raw_vx
            vy = raw_vy
        else:
            alpha = float(velocity_alpha)
            vx = alpha * raw_vx + (1.0 - alpha) * self.velocity[0]
            vy = alpha * raw_vy + (1.0 - alpha) * self.velocity[1]

        self.velocity = (float(vx), float(vy))
        self.speed = float(math.hypot(vx, vy))

        # Update spatial attributes
        self.bbox = new_bbox
        self.centroid = (new_cx, new_cy)
        self.confidence = float(confidence)
        if label:
            self.label = label
        if class_id is not None:
            self.class_id = int(class_id)

        self.last_seen_time = now
        self.last_fresh_seen_time = now
        self.hits += 1
        self.missed_detections = 0
        self.predicted_bbox = None

        # Bounded trajectory history update (only on fresh observation)
        self.history.append((now, new_cx, new_cy, new_bbox[2], new_bbox[3]))

        # State transition: TENTATIVE/LOST -> CONFIRMED
        if self.hits >= self.min_hits_to_confirm:
            self.state = "CONFIRMED"

    def mark_missed(self, current_time: float, grace_period_sec: float = 3.0) -> None:
        """
        Marks track as missed during a fresh inference cycle.
        Transitions CONFIRMED -> LOST or EXPIRED if grace period is exceeded.
        """
        self.missed_detections += 1
        now = float(current_time)
        if (now - self.last_seen_time) > grace_period_sec:
            self.state = "EXPIRED"
        elif self.state == "CONFIRMED":
            self.state = "LOST"

    def to_dict(self) -> Dict[str, Any]:
        """Serializes track properties for API endpoints, overlays, and logging."""
        effective_bbox = self.predicted_bbox if self.predicted_bbox is not None else self.bbox
        return {
            "track_id": self.track_id,
            "numeric_id": self.numeric_id,
            "category": self.category,
            "label": self.label,
            "class_id": self.class_id,
            "bbox": effective_bbox,
            "centroid": self.centroid,
            "confidence": self.confidence,
            "state": self.state,
            "hits": self.hits,
            "missed_detections": self.missed_detections,
            "velocity": self.velocity,
            "speed": round(self.speed, 2),
            "first_seen": self.first_seen_time,
            "last_seen": self.last_seen_time,
            "event_logged": self.event_logged,
            "alert_fired": self.alert_fired,
            "zone_presence": self.zone_presence,
        }


@dataclass
class TrackerResult:
    """Structured output returned by MultiObjectTracker.update()."""
    active_tracks: Dict[str, ObjectTrack] = field(default_factory=dict)
    new_tracks: List[ObjectTrack] = field(default_factory=list)
    updated_tracks: List[ObjectTrack] = field(default_factory=list)
    lost_tracks: List[ObjectTrack] = field(default_factory=list)
    expired_tracks: List[ObjectTrack] = field(default_factory=list)


class MultiObjectTracker:
    """
    Dedicated, category-aware Multi-Object Tracker for non-person entities.
    Employs kinematic projected centroid matching with IoU association bonus.
    Thread-safe and CPU-friendly (<0.5ms association overhead).
    """

    PREFIX_MAP = {
        "vehicle": "VEH",
        "animal": "ANI",
        "object": "OBJ",
        "weapon": "WPN",
    }

    DEFAULT_CATEGORY_DISTANCE_THRESHOLDS = {
        "vehicle": 240.0,  # Fast moving
        "animal": 160.0,   # Moderate movement
        "object": 140.0,   # Slower or stationary packages
        "weapon": 140.0,   # Reviewable handheld objects
    }

    def __init__(
        self,
        grace_period_sec: float = 3.0,
        distance_threshold: float = 180.0,
        category_distance_thresholds: Optional[Dict[str, float]] = None,
        min_hits_to_confirm: int = 1,
        iou_boost_weight: float = 80.0,
        velocity_alpha: float = 0.6,
    ):
        self.grace_period_sec = float(grace_period_sec)
        self.distance_threshold = float(distance_threshold)
        self.category_distance_thresholds = dict(self.DEFAULT_CATEGORY_DISTANCE_THRESHOLDS)
        if category_distance_thresholds:
            self.category_distance_thresholds.update(category_distance_thresholds)

        self.min_hits_to_confirm = max(1, int(min_hits_to_confirm))
        self.iou_boost_weight = float(iou_boost_weight)
        self.velocity_alpha = float(velocity_alpha)

        # ID sequencing counters
        self._category_counters: Dict[str, int] = {
            "vehicle": 1,
            "animal": 1,
            "object": 1,
            "weapon": 1,
        }
        self._global_numeric_counter = 1

        # Tracks collection: track_id -> ObjectTrack
        self.tracks: Dict[str, ObjectTrack] = {}

        # Thread synchronization
        self._lock = threading.RLock()

        # Detection caching tracking state
        self._last_received_detections = None
        self._last_update_time = 0.0

    def _generate_track_id(self, category: str) -> Tuple[str, int]:
        """Generates category-prefixed persistent ID and global numeric ID."""
        cat_key = category.lower()
        prefix = self.PREFIX_MAP.get(cat_key, "OBJ")
        seq = self._category_counters.get(cat_key, 1)
        self._category_counters[cat_key] = seq + 1

        formatted_id = f"{prefix}-{seq:04d}"
        numeric_id = self._global_numeric_counter
        self._global_numeric_counter += 1

        return formatted_id, numeric_id

    def reset(self) -> None:
        """Clears all active tracks and resets ID counters."""
        with self._lock:
            self.tracks.clear()
            self._category_counters = {
                "vehicle": 1,
                "animal": 1,
                "object": 1,
                "weapon": 1,
            }
            self._global_numeric_counter = 1
            self._last_received_detections = None
            self._last_update_time = 0.0

    def get_active_tracks(self) -> Dict[str, ObjectTrack]:
        """Thread-safe snapshot of active tracks (TENTATIVE, CONFIRMED, LOST)."""
        with self._lock:
            return dict(self.tracks)

    def get_track(self, track_id: str) -> Optional[ObjectTrack]:
        """Thread-safe single track lookup."""
        with self._lock:
            return self.tracks.get(track_id)

    def update(
        self,
        detections: List[Dict[str, Any]],
        current_time: Optional[float] = None,
        is_fresh: Optional[bool] = None,
    ) -> TrackerResult:
        """
        Updates multi-object tracks given incoming detection dictionaries:
        - If is_fresh=False (intermediate cached frame): predicts track positions without
          incrementing hits or recording duplicate trajectory history.
        - If is_fresh=True (fresh detector cycle): associates observations, computes
          velocities, creates new tracks, updates active tracks, and expires lost tracks.
        """
        with self._lock:
            now = time.time() if current_time is None else float(current_time)

            # Auto-detect fresh vs cached if not explicitly provided
            if is_fresh is None:
                if self._last_received_detections is not None and detections is self._last_received_detections:
                    is_fresh = False
                else:
                    is_fresh = True
            self._last_received_detections = detections
            self._last_update_time = now

            expired_tracks: List[ObjectTrack] = []
            lost_tracks: List[ObjectTrack] = []
            updated_tracks: List[ObjectTrack] = []
            new_tracks: List[ObjectTrack] = []

            # -------------------------------------------------------------
            # Case 1: Intermediate Cached Frame (Inference Skipped)
            # -------------------------------------------------------------
            if not is_fresh:
                for tid, track in list(self.tracks.items()):
                    if (now - track.last_seen_time) > self.grace_period_sec:
                        track.state = "EXPIRED"
                        expired_tracks.append(track)
                        del self.tracks[tid]
                    else:
                        # Kinematic position projection without modifying observation counters
                        track.predict(now)

                return TrackerResult(
                    active_tracks=dict(self.tracks),
                    new_tracks=[],
                    updated_tracks=[],
                    lost_tracks=[],
                    expired_tracks=expired_tracks,
                )

            # -------------------------------------------------------------
            # Case 2: Fresh Inference Observation
            # -------------------------------------------------------------
            # Step A: Purge tracks that exceeded grace period
            for tid, track in list(self.tracks.items()):
                if (now - track.last_seen_time) > self.grace_period_sec:
                    track.state = "EXPIRED"
                    expired_tracks.append(track)
                    del self.tracks[tid]

            # Step B: If no detections on this fresh frame, mark all active tracks as missed
            if not detections:
                for track in self.tracks.values():
                    track.mark_missed(now, self.grace_period_sec)
                    lost_tracks.append(track)
                return TrackerResult(
                    active_tracks=dict(self.tracks),
                    new_tracks=[],
                    updated_tracks=[],
                    lost_tracks=lost_tracks,
                    expired_tracks=expired_tracks,
                )

            # Step C: Partition tracks and detections by category (Hard Constraint)
            categories = set(d["category"].lower() for d in detections if "category" in d)
            for track in self.tracks.values():
                categories.add(track.category)

            all_matched_track_ids = set()
            all_matched_det_indices = set()

            for cat in categories:
                cat_tracks = [
                    t for t in self.tracks.values()
                    if t.category == cat and t.state != "EXPIRED"
                ]
                cat_dets_indexed = [
                    (idx, d) for idx, d in enumerate(detections)
                    if d.get("category", "").lower() == cat
                ]

                if not cat_tracks or not cat_dets_indexed:
                    continue

                # Build cost matrix with kinematic projection
                dist_thresh = self.category_distance_thresholds.get(
                    cat, self.distance_threshold
                )
                cost_pairs: List[Tuple[float, float, int, int]] = []

                for t_idx, track in enumerate(cat_tracks):
                    # Project centroid to current time based on velocity
                    dt = max(0.0, now - track.last_seen_time)
                    pred_cx = track.centroid[0] + track.velocity[0] * dt
                    pred_cy = track.centroid[1] + track.velocity[1] * dt
                    pred_bbox = (
                        int(round(pred_cx - track.bbox[2] / 2.0)),
                        int(round(pred_cy - track.bbox[3] / 2.0)),
                        track.bbox[2],
                        track.bbox[3],
                    )

                    for d_sub_idx, (orig_det_idx, det) in enumerate(cat_dets_indexed):
                        dbox = det["bbox"]
                        dcx = dbox[0] + dbox[2] / 2.0
                        dcy = dbox[1] + dbox[3] / 2.0

                        dist = float(math.hypot(pred_cx - dcx, pred_cy - dcy))
                        iou = compute_iou(pred_bbox, dbox)
                        cost = dist - (iou * self.iou_boost_weight)

                        # Association gating: must be within distance threshold OR have significant IoU
                        if dist <= dist_thresh or iou >= 0.15 or cost <= dist_thresh:
                            # (cost, dist, track_index_in_cat, det_sub_idx)
                            cost_pairs.append((cost, dist, t_idx, d_sub_idx))

                # Deterministic greedy matching: sort by cost ascending, then dist
                cost_pairs.sort(key=lambda item: (item[0], item[1], cat_tracks[item[2]].numeric_id, item[3]))

                matched_cat_tracks = set()
                matched_cat_dets = set()

                for cost, dist, t_idx, d_sub_idx in cost_pairs:
                    if t_idx in matched_cat_tracks or d_sub_idx in matched_cat_dets:
                        continue

                    track = cat_tracks[t_idx]
                    orig_det_idx, det = cat_dets_indexed[d_sub_idx]

                    matched_cat_tracks.add(t_idx)
                    matched_cat_dets.add(d_sub_idx)
                    all_matched_track_ids.add(track.track_id)
                    all_matched_det_indices.add(orig_det_idx)

                    # Update track with fresh observation
                    track.update(
                        bbox=det["bbox"],
                        confidence=det.get("confidence", 0.0),
                        current_time=now,
                        label=det.get("label"),
                        class_id=det.get("class_id"),
                        velocity_alpha=self.velocity_alpha,
                    )

                    # Annotate detection dictionary with matched track ID
                    det["track_id"] = track.track_id
                    det["numeric_id"] = track.numeric_id

                    updated_tracks.append(track)

            # Step D: Process unmatched existing tracks as missed
            for track in self.tracks.values():
                if track.track_id not in all_matched_track_ids:
                    track.mark_missed(now, self.grace_period_sec)
                    lost_tracks.append(track)

            # Step E: Instantiate new tracks for unmatched detections
            for idx, det in enumerate(detections):
                if idx in all_matched_det_indices:
                    continue

                category = det.get("category", "object").lower()
                label = det.get("label", "Object")
                conf = det.get("confidence", 0.0)
                class_id = det.get("class_id", -1)
                bbox = det["bbox"]

                formatted_id, numeric_id = self._generate_track_id(category)
                new_track = ObjectTrack(
                    track_id=formatted_id,
                    numeric_id=numeric_id,
                    bbox=bbox,
                    category=category,
                    label=label,
                    confidence=conf,
                    current_time=now,
                    class_id=class_id,
                    min_hits_to_confirm=self.min_hits_to_confirm,
                )

                self.tracks[new_track.track_id] = new_track
                det["track_id"] = new_track.track_id
                det["numeric_id"] = new_track.numeric_id
                new_tracks.append(new_track)

            return TrackerResult(
                active_tracks=dict(self.tracks),
                new_tracks=new_tracks,
                updated_tracks=updated_tracks,
                lost_tracks=lost_tracks,
                expired_tracks=expired_tracks,
            )
