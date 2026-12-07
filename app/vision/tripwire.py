"""
SafeWatch Directional Tripwire Geometry Engine (M7.3)
Provides a standalone, CPU-only directional virtual tripwire crossing detection system:
  - Directed 2D finite segment representation with normalized coordinates [0.0, 1.0]
  - Dynamic resolution-aware pixel coordinate conversion matching SafeWatch web editor conventions
  - Robust parametric finite segment-segment intersection and signed-side determination
  - Support for trajectory endpoints lying exactly on the tripwire or crossing through endpoints
  - Anti-jitter deadband filtering and minimum displacement gating
  - Per-track/per-tripwire debouncing, cooldown, and duplicate segment suppression
  - Safe, controlled track-state cleanup without accidental state eviction
  - Strict isolation: zero modifications to database, pipeline, or existing trackers

COORDINATE CONVENTION DOCUMENTATION:
  Tripwire endpoints ptA and ptB are defined in normalized range [0.0, 1.0], matching the
  SafeWatch web zone editor (zones_canvas.js) and vision pipeline (pipeline.py).
  Normalized coordinates map directly to absolute frame pixels using width and height:
    pixel_x = normalized_x * frame_width
    pixel_y = normalized_y * frame_height
  Valid pixel coordinates span [0.0, frame_width] horizontally and [0.0, frame_height] vertically.

RECOMMENDED PIPELINE INTEGRATION PATTERN:
  In SafeWatchPipeline.process_frame():
    1. Evaluate crossings for all active tracks:
         crossings = tripwire_manager.evaluate_tracks(
             active_tracks, frame_width=w, frame_height=h, camera_id=cam.camera_id, current_time=now
         )
    2. Handle track expiration without stale state buildup:
         for expired_track in tracker_result.expired_tracks:
             tripwire_manager.cleanup_track(expired_track.track_id)
    3. Periodic safety maintenance (e.g. once every 300 frames):
         tripwire_manager.cleanup_stale_tracks(
             active_track_ids=set(active_tracks.keys()), max_age_sec=60.0, current_time=now
         )
"""

from dataclasses import dataclass, field
import math
import threading
import time
from typing import Any, Dict, List, Optional, Set, Tuple


VALID_DIRECTIONS = {
    "left_to_right",
    "right_to_left",
    "forward",
    "backward",
    "in",
    "out",
    "bidirectional",
}


def compute_signed_side(
    ptA: Tuple[float, float],
    ptB: Tuple[float, float],
    ptP: Tuple[float, float],
) -> float:
    """
    Computes the 2D cross product of vector AB and vector AP.
      Side(P) = (Bx - Ax) * (Py - Ay) - (By - Ay) * (Px - Ax)
    Interpretation:
      > 0: Point P is on the LEFT side of directed line A -> B.
      < 0: Point P is on the RIGHT side of directed line A -> B.
      = 0: Point P is collinear with line A -> B.
    """
    return (ptB[0] - ptA[0]) * (ptP[1] - ptA[1]) - (ptB[1] - ptA[1]) * (ptP[0] - ptA[0])


def compute_perpendicular_distance(
    ptA: Tuple[float, float],
    ptB: Tuple[float, float],
    ptP: Tuple[float, float],
) -> float:
    """
    Computes perpendicular Euclidean distance from point P to the infinite line passing through A and B.
    """
    seg_len = math.hypot(ptB[0] - ptA[0], ptB[1] - ptA[1])
    if seg_len <= 1e-9:
        return math.hypot(ptP[0] - ptA[0], ptP[1] - ptA[1])
    cross = abs((ptB[0] - ptA[0]) * (ptP[1] - ptA[1]) - (ptB[1] - ptA[1]) * (ptP[0] - ptA[0]))
    return cross / seg_len


def segments_intersect(
    ptA: Tuple[float, float],
    ptB: Tuple[float, float],
    ptC: Tuple[float, float],
    ptD: Tuple[float, float],
) -> Tuple[bool, Optional[Tuple[float, float]], float, float]:
    """
    Tests for intersection between finite segment AB and finite segment CD.
    Returns:
      (intersects: bool, intersection_point: Optional[Tuple[float, float]], t: float, u: float)
      where:
        p(t) = A + t * (B - A),  t in [0.0, 1.0]
        q(u) = C + u * (D - C),  u in [0.0, 1.0]
    """
    dx_ab = ptB[0] - ptA[0]
    dy_ab = ptB[1] - ptA[1]
    dx_cd = ptD[0] - ptC[0]
    dy_cd = ptD[1] - ptC[1]

    denom = dx_ab * dy_cd - dy_ab * dx_cd
    if abs(denom) < 1e-12:
        # Parallel or collinear segments
        return False, None, 0.0, 0.0

    dx_ac = ptC[0] - ptA[0]
    dy_ac = ptC[1] - ptA[1]

    t = (dx_ac * dy_cd - dy_ac * dx_cd) / denom
    u = (dx_ac * dy_ab - dy_ac * dx_ab) / denom

    # Intersection occurs within both finite segments (inclusive of endpoints with numerical epsilon)
    eps = 1e-9
    if (-eps <= t <= 1.0 + eps) and (-eps <= u <= 1.0 + eps):
        clamped_t = max(0.0, min(1.0, t))
        ix = ptA[0] + clamped_t * dx_ab
        iy = ptA[1] + clamped_t * dy_ab
        return True, (ix, iy), clamped_t, max(0.0, min(1.0, u))

    return False, None, t, u


class Tripwire:
    """
    Configuration and geometry definition for a virtual directional line sensor.
    Coordinates are defined in normalized range [0.0, 1.0] relative to frame dimensions.
    """

    def __init__(
        self,
        tripwire_id: Any,
        camera_id: int,
        ptA: Tuple[float, float],
        ptB: Tuple[float, float],
        zone_id: Optional[int] = None,
        entry_direction: str = "left_to_right",
        name: str = "",
        is_enabled: bool = True,
        target_categories: Optional[List[str]] = None,
    ):
        self.tripwire_id = str(tripwire_id)
        self.camera_id = int(camera_id)
        self.zone_id = int(zone_id) if zone_id is not None else None
        self.name = str(name or f"Tripwire-{self.tripwire_id}")
        self.is_enabled = bool(is_enabled)
        self.target_categories = [c.lower() for c in target_categories] if target_categories else None

        # Validate entry direction
        norm_dir = entry_direction.lower().strip()
        if norm_dir not in VALID_DIRECTIONS:
            raise ValueError(
                f"Invalid entry_direction '{entry_direction}'. Must be one of {sorted(VALID_DIRECTIONS)}"
            )
        self.entry_direction = norm_dir

        # Validate coordinates
        self.ptA = self._validate_point(ptA, "ptA")
        self.ptB = self._validate_point(ptB, "ptB")

        # Reject zero-length tripwire
        seg_len = math.hypot(self.ptB[0] - self.ptA[0], self.ptB[1] - self.ptA[1])
        if seg_len < 1e-5:
            raise ValueError("Tripwire endpoints ptA and ptB must not be identical (zero length).")

    @staticmethod
    def _validate_point(pt: Any, name: str) -> Tuple[float, float]:
        if not isinstance(pt, (tuple, list)) or len(pt) != 2:
            raise ValueError(f"Endpoint {name} must be a 2-element tuple/list of numbers.")
        try:
            x = float(pt[0])
            y = float(pt[1])
        except (ValueError, TypeError) as e:
            raise ValueError(f"Endpoint {name} coordinates must be numeric: {e}")

        if not (math.isfinite(x) and math.isfinite(y)):
            raise ValueError(f"Endpoint {name} contains non-finite coordinates: ({x}, {y})")

        if not (0.0 <= x <= 1.0 and 0.0 <= y <= 1.0):
            raise ValueError(f"Endpoint {name} coordinates ({x}, {y}) must be in normalized range [0.0, 1.0].")

        return (x, y)

    def to_pixel_endpoints(
        self, frame_width: int, frame_height: int
    ) -> Tuple[Tuple[float, float], Tuple[float, float]]:
        """
        Converts normalized endpoints into absolute pixel coordinates for given frame resolution.
        Maps directly via width and height (x * W, y * H), matching the web zone editor and pipeline.
        """
        if frame_width <= 0 or frame_height <= 0:
            raise ValueError(f"Invalid frame dimensions: width={frame_width}, height={frame_height}")
        if not (math.isfinite(frame_width) and math.isfinite(frame_height)):
            raise ValueError(f"Non-finite frame dimensions: width={frame_width}, height={frame_height}")

        pxA = (float(self.ptA[0] * frame_width), float(self.ptA[1] * frame_height))
        pxB = (float(self.ptB[0] * frame_width), float(self.ptB[1] * frame_height))
        return pxA, pxB

    def to_dict(self) -> Dict[str, Any]:
        """Serializes tripwire configuration to dictionary."""
        return {
            "tripwire_id": self.tripwire_id,
            "camera_id": self.camera_id,
            "zone_id": self.zone_id,
            "name": self.name,
            "ptA": self.ptA,
            "ptB": self.ptB,
            "entry_direction": self.entry_direction,
            "is_enabled": self.is_enabled,
            "target_categories": self.target_categories,
        }


@dataclass
class TripwireCrossing:
    """
    Structured outcome emitted when an entity crosses a virtual tripwire.
    """
    tripwire_id: str
    camera_id: int
    zone_id: Optional[int]
    track_id: str
    direction: str  # "IN" or "OUT"
    timestamp: float
    intersection_point: Tuple[float, float]
    normalized_intersection_point: Tuple[float, float]
    entry_side: float
    exit_side: float
    displacement: float
    confidence: float = 0.0
    category: str = "unknown"
    label: str = ""

    def to_dict(self) -> Dict[str, Any]:
        return {
            "tripwire_id": self.tripwire_id,
            "camera_id": self.camera_id,
            "zone_id": self.zone_id,
            "track_id": self.track_id,
            "direction": self.direction,
            "timestamp": self.timestamp,
            "intersection_point": self.intersection_point,
            "normalized_intersection_point": self.normalized_intersection_point,
            "entry_side": self.entry_side,
            "exit_side": self.exit_side,
            "displacement": round(self.displacement, 2),
            "confidence": round(self.confidence, 4),
            "category": self.category,
            "label": self.label,
        }


class TrackStateDict(dict):
    """
    State dictionary storing 4-tuple keys (camera_id, tripwire_id, tracker_type, track_id).
    Maintains backward compatibility with legacy 2-tuple queries (tripwire_id, track_id).
    """
    def __contains__(self, key: Any) -> bool:
        if super().__contains__(key):
            return True
        if isinstance(key, tuple) and len(key) == 2:
            tw_id, trk_id = str(key[0]), str(key[1])
            for k in self.keys():
                if isinstance(k, tuple) and len(k) == 4 and k[1] == tw_id and k[3] == trk_id:
                    return True
        return False

    def __getitem__(self, key: Any) -> Any:
        try:
            return super().__getitem__(key)
        except KeyError:
            if isinstance(key, tuple) and len(key) == 2:
                tw_id, trk_id = str(key[0]), str(key[1])
                for k in self.keys():
                    if isinstance(k, tuple) and len(k) == 4 and k[1] == tw_id and k[3] == trk_id:
                        return super().__getitem__(k)
            raise

    def __delitem__(self, key: Any) -> None:
        if super().__contains__(key):
            super().__delitem__(key)
            return
        if isinstance(key, tuple) and len(key) == 2:
            tw_id, trk_id = str(key[0]), str(key[1])
            matching = [k for k in self.keys() if isinstance(k, tuple) and len(k) == 4 and k[1] == tw_id and k[3] == trk_id]
            if matching:
                for k in matching:
                    super().__delitem__(k)
                return
        raise KeyError(key)

    def get(self, key: Any, default: Any = None) -> Any:
        if super().__contains__(key):
            return super().get(key, default)
        if isinstance(key, tuple) and len(key) == 2:
            tw_id, trk_id = str(key[0]), str(key[1])
            for k in self.keys():
                if isinstance(k, tuple) and len(k) == 4 and k[1] == tw_id and k[3] == trk_id:
                    return super().get(k, default)
        return default


class TripwireManager:
    """
    Standalone Geometry and State Management Engine for Directional Tripwires.
    Evaluates raw trajectory segments or ObjectTrack/Track histories with anti-jitter debouncing,
    deadband suppression, support for endpoint crossings, and per-track temporal cooldown.
    """

    def __init__(
        self,
        min_displacement_px: float = 15.0,
        deadband_px: float = 10.0,
        cooldown_sec: float = 2.0,
    ):
        self.min_displacement_px = float(min_displacement_px)
        self.deadband_px = float(deadband_px)
        self.cooldown_sec = float(cooldown_sec)

        self._tripwires: Dict[str, Tripwire] = {}
        # Tracking states keyed by 4-tuple (camera_id, tripwire_id, tracker_type, track_id)
        self._track_states: Dict[Tuple[int, str, str, str], Dict[str, Any]] = TrackStateDict()
        self._lock = threading.RLock()

    def add_tripwire(self, tripwire: Tripwire) -> None:
        """Registers a new or updated tripwire."""
        with self._lock:
            self._tripwires[str(tripwire.tripwire_id)] = tripwire

    def remove_tripwire(self, tripwire_id: Any) -> bool:
        """Removes a tripwire by its identifier and cleans up its associated track states."""
        tid = str(tripwire_id)
        with self._lock:
            if tid in self._tripwires:
                del self._tripwires[tid]
                # Clean up associated states (supports both 4-tuple and 2-tuple keys)
                stale_keys = [
                    k for k in list(self._track_states.keys())
                    if (isinstance(k, tuple) and len(k) == 4 and k[1] == tid)
                    or (isinstance(k, tuple) and len(k) == 2 and k[0] == tid)
                ]
                for k in stale_keys:
                    del self._track_states[k]
                return True
            return False

    def get_tripwire(self, tripwire_id: Any) -> Optional[Tripwire]:
        """Retrieves a tripwire by identifier."""
        with self._lock:
            return self._tripwires.get(str(tripwire_id))

    def list_tripwires(self, camera_id: Optional[int] = None) -> List[Tripwire]:
        """Lists active tripwires, optionally filtered by camera."""
        with self._lock:
            if camera_id is None:
                return list(self._tripwires.values())
            return [tw for tw in self._tripwires.values() if tw.camera_id == int(camera_id)]

    def enable_tripwire(self, tripwire_id: Any, enabled: bool = True) -> bool:
        """Enables or disables a tripwire."""
        with self._lock:
            tw = self._tripwires.get(str(tripwire_id))
            if tw:
                tw.is_enabled = bool(enabled)
                return True
            return False

    def clear(self) -> None:
        """Clears all registered tripwires and tracking states."""
        with self._lock:
            self._tripwires.clear()
            self._track_states.clear()

    def cleanup_track(
        self,
        track_id: Any,
        camera_id: Optional[int] = None,
        tracker_type: Optional[str] = None,
    ) -> int:
        """
        Removes internal tracking states for a single expired or deleted track.
        Can be scoped by camera_id and tracker_type.
        Returns the number of state records removed.
        """
        target_tid = str(track_id)
        with self._lock:
            keys_to_remove = []
            for k in list(self._track_states.keys()):
                if isinstance(k, tuple) and len(k) == 4:
                    k_cam, k_tw, k_tracker, k_tid = k
                    if k_tid != target_tid:
                        continue
                    if camera_id is not None and k_cam != int(camera_id):
                        continue
                    if tracker_type is not None and k_tracker != str(tracker_type):
                        continue
                    keys_to_remove.append(k)
                elif isinstance(k, tuple) and len(k) == 2:
                    if k[1] == target_tid:
                        keys_to_remove.append(k)

            for k in keys_to_remove:
                del self._track_states[k]
            return len(keys_to_remove)

    def cleanup_stale_tracks(
        self,
        active_track_ids: Set[Any],
        camera_id: Optional[int] = None,
        tracker_type: Optional[str] = None,
        max_age_sec: Optional[float] = None,
        current_time: Optional[float] = None,
    ) -> int:
        """
        Safely removes tracking states for tracks that are no longer active.
        Can be scoped by camera_id and tracker_type.
        Active tracks (in active_track_ids) are strictly protected and NEVER purged.
        Returns the number of purged states.
        """
        # Flexible handling if called positionally as cleanup_stale_tracks(active_ids, max_age_sec, current_time)
        if isinstance(camera_id, float) and tracker_type is None and max_age_sec is None:
            max_age_sec = camera_id
            camera_id = None

        with self._lock:
            now = time.time() if current_time is None else float(current_time)
            str_active = {str(tid) for tid in active_track_ids}
            stale_keys = []

            for key, state in list(self._track_states.items()):
                if isinstance(key, tuple) and len(key) == 4:
                    k_cam, k_tw, k_tracker, track_id = key
                    if camera_id is not None and k_cam != int(camera_id):
                        continue
                    if tracker_type is not None and k_tracker != str(tracker_type):
                        continue
                elif isinstance(key, tuple) and len(key) == 2:
                    _, track_id = key
                else:
                    continue

                if track_id in str_active:
                    continue  # Active tracks are strictly protected

                if max_age_sec is not None and max_age_sec > 0:
                    last_ts = state.get("last_timestamp", 0.0)
                    if (now - last_ts) > max_age_sec:
                        stale_keys.append(key)
                else:
                    stale_keys.append(key)

            for key in stale_keys:
                del self._track_states[key]

            return len(stale_keys)

    def check_crossing(
        self,
        tripwire: Tripwire,
        p0: Tuple[float, float],
        p1: Tuple[float, float],
        frame_width: int,
        frame_height: int,
        track_id: Any,
        timestamp: float,
        confidence: float = 0.0,
        category: str = "unknown",
        label: str = "",
        min_displacement_px: Optional[float] = None,
        deadband_px: Optional[float] = None,
        camera_id: Optional[int] = None,
        tracker_type: str = "person",
        obs_time: Optional[float] = None,
    ) -> Optional[TripwireCrossing]:
        """
        Evaluates a single motion step from p0 to p1 against a tripwire in pixel space.
        Applies geometric line intersection, endpoint support, deadband filtering, and cooldown debouncing.
        """
        if not tripwire.is_enabled:
            return None

        # Category filter check
        if tripwire.target_categories and category.lower() not in tripwire.target_categories:
            return None

        # Validate timestamp
        if not (math.isfinite(timestamp) and timestamp >= 0.0):
            return None

        # Validate coordinates format
        if not isinstance(p0, (tuple, list)) or len(p0) != 2 or not isinstance(p1, (tuple, list)) or len(p1) != 2:
            return None
        try:
            p0 = (float(p0[0]), float(p0[1]))
            p1 = (float(p1[0]), float(p1[1]))
        except (ValueError, TypeError):
            return None

        if not (math.isfinite(p0[0]) and math.isfinite(p0[1]) and math.isfinite(p1[0]) and math.isfinite(p1[1])):
            return None

        disp = math.hypot(p1[0] - p0[0], p1[1] - p0[1])
        eff_disp_thresh = self.min_displacement_px if min_displacement_px is None else float(min_displacement_px)
        if disp < eff_disp_thresh:
            return None

        pxA, pxB = tripwire.to_pixel_endpoints(frame_width, frame_height)

        # Compute signed sides and perpendicular distances
        side0 = compute_signed_side(pxA, pxB, p0)
        side1 = compute_signed_side(pxA, pxB, p1)
        dist0 = compute_perpendicular_distance(pxA, pxB, p0)
        dist1 = compute_perpendicular_distance(pxA, pxB, p1)

        # Scale-aware numerical tolerance for point lying on the tripwire line
        seg_len = math.hypot(pxB[0] - pxA[0], pxB[1] - pxA[1])
        tol = 1e-4 * max(1.0, seg_len)
        eff_deadband = self.deadband_px if deadband_px is None else float(deadband_px)

        on_line0 = abs(side0) <= tol or dist0 <= tol
        on_line1 = abs(side1) <= tol or dist1 <= tol

        # Stable side determination: +1 (LEFT), -1 (RIGHT), 0 (ON_LINE / DEADBAND)
        s0 = 0 if (on_line0 or dist0 < eff_deadband) else (1 if side0 > 0.0 else -1)
        s1 = 0 if (on_line1 or dist1 < eff_deadband) else (1 if side1 > 0.0 else -1)

        eff_cam_id = tripwire.camera_id if camera_id is None else int(camera_id)
        state_key = (eff_cam_id, str(tripwire.tripwire_id), str(tracker_type), str(track_id))
        with self._lock:
            state = self._track_states.setdefault(state_key, {
                "last_crossing_time": -1e9,
                "last_timestamp": 0.0,
                "last_obs_time": None,
                "last_p1": None,
                "last_side": 0,
                "last_stable_side": 0,
                "pending_crossing_side": 0,
            })

            # Observation-time-based deduplication
            if obs_time is not None and state.get("last_obs_time") == obs_time and state.get("last_p1") == p1:
                return None

            # Duplicate segment evaluation rejection (same point and non-advancing time)
            if state["last_p1"] == p1 and timestamp <= state["last_timestamp"]:
                return None

            state["last_p1"] = p1
            state["last_timestamp"] = timestamp
            if obs_time is not None:
                state["last_obs_time"] = obs_time

            # 1. Finite segment intersection test between AB and P0P1
            intersects, isect_pt, t_ab, u_p = segments_intersect(pxA, pxB, p0, p1)
            if not intersects or isect_pt is None:
                # Segment does not intersect tripwire. Update stable side if stably positioned.
                if s1 != 0:
                    state["last_stable_side"] = s1
                elif s0 != 0 and state["last_stable_side"] == 0:
                    state["last_stable_side"] = s0
                return None

            # Collinear motion along the boundary line is not a crossing
            if on_line0 and on_line1:
                return None

            # Both endpoints are on the same side outside the line
            if not on_line0 and not on_line1 and (side0 * side1) > 0.0:
                if s1 != 0:
                    state["last_stable_side"] = s1
                return None

            # 2. Crossing resolution using stable-side history and deadband
            is_left_to_right = None
            pending = state.get("pending_crossing_side", 0)
            prev_stable = state.get("last_stable_side", 0)

            # Case A: Full crossing across boundary line (P0 on one side, P1 on the other)
            if not on_line0 and not on_line1 and (side0 * side1) < 0.0:
                if dist0 < eff_deadband or dist1 < eff_deadband:
                    return None
                if (timestamp - state["last_crossing_time"]) < self.cooldown_sec:
                    return None
                is_left_to_right = (side0 > 0.0 and side1 < 0.0)
                state["pending_crossing_side"] = 0
                state["last_stable_side"] = s1

            # Case B: Trajectory enters boundary (P0 is off-line, P1 lands on the tripwire)
            elif not on_line0 and on_line1:
                if dist0 < eff_deadband:
                    return None
                if (timestamp - state["last_crossing_time"]) < self.cooldown_sec:
                    return None
                is_left_to_right = (side0 > 0.0)
                state["pending_crossing_side"] = s0
                state["last_stable_side"] = s0

            # Case C: Trajectory starts on boundary (P0 is on line, P1 is off-line)
            elif on_line0 and not on_line1:
                if dist1 < eff_deadband:
                    return None

                # Sub-case C1/C2: Entity previously reached the line and is now departing
                if pending != 0:
                    if s1 == pending:
                        # Entity retreated back to its original entry side: NOT an exit/crossing event
                        state["pending_crossing_side"] = 0
                        state["last_stable_side"] = s1
                        return None
                    elif s1 == -pending:
                        # Entity continued to opposite side: crossing was already emitted upon reaching line
                        state["pending_crossing_side"] = 0
                        state["last_stable_side"] = s1
                        return None
                    else:
                        return None

                # Sub-case C3: No pending entry, but prior stable side exists on the opposite side
                elif prev_stable != 0 and s1 != 0 and prev_stable == -s1:
                    if (timestamp - state["last_crossing_time"]) < self.cooldown_sec:
                        return None
                    is_left_to_right = (prev_stable > 0 and s1 < 0)
                    state["pending_crossing_side"] = 0
                    state["last_stable_side"] = s1

                # Sub-case C4: Boundary departure alone without prior opposite-side evidence -> no crossing
                else:
                    if s1 != 0:
                        state["last_stable_side"] = s1
                    return None

            else:
                return None

            if is_left_to_right is None:
                return None

            ed = tripwire.entry_direction
            if ed in ("left_to_right", "forward", "in"):
                direction = "IN" if is_left_to_right else "OUT"
            elif ed in ("right_to_left", "backward", "out"):
                direction = "OUT" if is_left_to_right else "IN"
            elif ed == "bidirectional":
                direction = "IN" if is_left_to_right else "OUT"
            else:
                direction = "IN" if is_left_to_right else "OUT"

            state["last_crossing_time"] = timestamp
            state["last_side"] = -1 if is_left_to_right else 1

        norm_ix = max(0.0, min(1.0, isect_pt[0] / frame_width))
        norm_iy = max(0.0, min(1.0, isect_pt[1] / frame_height))

        return TripwireCrossing(
            tripwire_id=str(tripwire.tripwire_id),
            camera_id=tripwire.camera_id,
            zone_id=tripwire.zone_id,
            track_id=str(track_id),
            direction=direction,
            timestamp=float(timestamp),
            intersection_point=(round(isect_pt[0], 2), round(isect_pt[1], 2)),
            normalized_intersection_point=(round(norm_ix, 4), round(norm_iy, 4)),
            entry_side=round(side0, 2),
            exit_side=round(side1, 2),
            displacement=round(disp, 2),
            confidence=float(confidence),
            category=str(category),
            label=str(label),
        )

    def evaluate_track(
        self,
        track: Any,
        frame_width: int,
        frame_height: int,
        current_time: Optional[float] = None,
        camera_id: Optional[int] = None,
        tracker_type: Optional[str] = None,
    ) -> List[TripwireCrossing]:
        """
        Evaluates the recent trajectory of an ObjectTrack or Track against all matching tripwires.
        """
        history = getattr(track, "history", None)
        if not history or len(history) < 2:
            return []

        # Extract consecutive points from trajectory deque
        # Convention for both Track and ObjectTrack: entry[0]=time, entry[1]=cx, entry[2]=cy
        prev_entry = history[-2]
        curr_entry = history[-1]

        t0, x0, y0 = float(prev_entry[0]), float(prev_entry[1]), float(prev_entry[2])
        t1, x1, y1 = float(curr_entry[0]), float(curr_entry[1]), float(curr_entry[2])

        p0 = (x0, y0)
        p1 = (x1, y1)

        track_id = getattr(track, "track_id", "unknown")
        trk_type = tracker_type or ("object" if getattr(track, "category", "person") != "person" else "person")

        if trk_type == "person":
            confidence = float(getattr(track, "detection_confidence", getattr(track, "confidence", 0.0)))
        else:
            confidence = float(getattr(track, "confidence", getattr(track, "detection_confidence", 0.0)))

        category = str(getattr(track, "category", "person"))
        label = str(getattr(track, "label", getattr(track, "recognized_name", "")))

        now = t1 if current_time is None else float(current_time)
        crossings: List[TripwireCrossing] = []

        with self._lock:
            for tw in self._tripwires.values():
                if camera_id is not None and tw.camera_id != int(camera_id):
                    continue
                crossing = self.check_crossing(
                    tripwire=tw,
                    p0=p0,
                    p1=p1,
                    frame_width=frame_width,
                    frame_height=frame_height,
                    track_id=track_id,
                    timestamp=now,
                    confidence=confidence,
                    category=category,
                    label=label,
                    camera_id=tw.camera_id,
                    tracker_type=trk_type,
                    obs_time=t1,
                )
                if crossing:
                    crossings.append(crossing)

        return crossings

    def evaluate_tracks(
        self,
        tracks: Any,
        frame_width: int,
        frame_height: int,
        camera_id: Optional[int] = None,
        current_time: Optional[float] = None,
        tracker_type: Optional[str] = None,
    ) -> List[TripwireCrossing]:
        """
        Batch evaluation across a collection of active tracks (list or dict).
        """
        if isinstance(tracks, dict):
            track_list = list(tracks.values())
        elif isinstance(tracks, (list, tuple)):
            track_list = list(tracks)
        else:
            return []

        all_crossings: List[TripwireCrossing] = []
        for trk in track_list:
            res = self.evaluate_track(
                track=trk,
                frame_width=frame_width,
                frame_height=frame_height,
                current_time=current_time,
                camera_id=camera_id,
                tracker_type=tracker_type,
            )
            if res:
                all_crossings.extend(res)

        return all_crossings
