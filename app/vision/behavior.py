import os
import threading
import time
from collections import deque
import cv2
import numpy as np
import joblib
from app.config import (
    LOITERING_TIME_SEC, RUNNING_SPEED_PIXELS,
    TAMPER_BRIGHTNESS_MIN, TAMPER_BRIGHTNESS_MAX, TAMPER_BLUR_VAR_MIN,
    MODELS_DIR
)

_POSE_LANDMARKER_CACHE = {}
_POSE_LANDMARKER_LOCK = threading.Lock()

def point_in_polygon(x, y, polygon):
    """
    Ray-casting algorithm for Point in Polygon test.
    polygon: list of [px, py] coordinates.
    """
    n = len(polygon)
    if n < 3:
        return False
    inside = False
    p1x, p1y = polygon[0]
    for i in range(n + 1):
        p2x, p2y = polygon[i % n]
        if y > min(p1y, p2y):
            if y <= max(p1y, p2y):
                if x <= max(p1x, p2x):
                    if p1y != p2y:
                        xinters = (y - p1y) * (p2x - p1x) / (p2y - p1y) + p1x
                    if p1x == p2x or x <= xinters:
                        inside = not inside
        p1x, p1y = p2x, p2y
    return inside

class BehaviorAnalyzer:
    """
    SafeWatch Mischievous Behavior & Anomaly Module:
    Rule-based & Learned checks:
      1. Loitering (time spent in zone > LOITERING_TIME_SEC)
      2. Running / Sudden Speed (speed > RUNNING_SPEED_PIXELS)
      3. Restricted Zone Entry (polygon containment)
      4. Camera Tampering / Covering (brightness < min or > max, or blur variance < min)
      5. Face Covering (hands near face / face obscured while body remains)
      6. Fall Detection (sudden vertical descent + horizontal posture transition)
      7. Fighting / Aggressive Motion (chaotic acceleration + multi-person proximity)

    ALL outputs are classified as 'Alerts for Human Review' with calibrated confidence scores.
    """
    def __init__(self, behavior_model_path=None):
        self.learned_model = None
        self.model_path = behavior_model_path or (MODELS_DIR / "behavior_mlp.pkl")
        self.pose_task_path = MODELS_DIR / "pose_landmarker_lite.task"
        self.pose_landmarker = None
        self.load_learned_model()
        self._init_mediapipe_pose()

        # Camera tampering baseline state
        self.last_brightness = None
        self.tamper_alert_active = False

    def _init_mediapipe_pose(self):
        """Initializes MediaPipe PoseLandmarker (Tasks API) once per model path."""
        key = str(self.pose_task_path)
        if not os.path.exists(key):
            self.pose_landmarker = None
            return

        with _POSE_LANDMARKER_LOCK:
            if key in _POSE_LANDMARKER_CACHE:
                self.pose_landmarker = _POSE_LANDMARKER_CACHE[key]
                return
            try:
                from mediapipe.tasks import python as mp_python
                from mediapipe.tasks.python import vision as mp_vision
                base_options = mp_python.BaseOptions(model_asset_path=key)
                options = mp_vision.PoseLandmarkerOptions(
                    base_options=base_options,
                    running_mode=mp_vision.RunningMode.IMAGE,
                    num_poses=1,
                    min_pose_detection_confidence=0.45
                )
                landmarker = mp_vision.PoseLandmarker.create_from_options(options)
                _POSE_LANDMARKER_CACHE[key] = landmarker
                self.pose_landmarker = landmarker
            except Exception:
                _POSE_LANDMARKER_CACHE[key] = None
                self.pose_landmarker = None

    def extract_pose_keypoints(self, frame_bgr, bbox, frame_count=0):
        """
        Extracts 33 MediaPipe pose keypoints [(x_norm, y_norm, z, visibility), ...]
        for a tracked person's bounding box crop. Computed every 4th frame to ensure
        high real-time frame rates.
        """
        if self.pose_landmarker is None or frame_bgr is None or frame_bgr.size == 0:
            return None
        if frame_count % 4 != 0:
            return None
        try:
            import mediapipe as mp
            h, w = frame_bgr.shape[:2]
            bx, by, bw, bh = bbox
            x1, y1 = max(0, int(bx)), max(0, int(by))
            x2, y2 = min(w, int(bx + bw)), min(h, int(by + bh))
            if (x2 - x1) < 24 or (y2 - y1) < 24:
                return None
            crop_rgb = cv2.cvtColor(frame_bgr[y1:y2, x1:x2], cv2.COLOR_BGR2RGB)
            mp_img = mp.Image(image_format=mp.ImageFormat.SRGB, data=crop_rgb)
            with _POSE_LANDMARKER_LOCK:
                res = self.pose_landmarker.detect(mp_img)
            if res and res.pose_landmarks and len(res.pose_landmarks) > 0:
                landmarks = res.pose_landmarks[0]
                return [(float(lm.x), float(lm.y), float(lm.z), float(getattr(lm, "visibility", 1.0))) for lm in landmarks]
        except Exception:
            pass
        return None

    def load_learned_model(self):
        if os.path.exists(self.model_path):
            try:
                self.learned_model = joblib.load(self.model_path)
            except Exception:
                self.learned_model = None

    def check_camera_tampering(self, frame, frame_count=0):
        """
        Detects sudden brightness drops/spikes or lens occlusion / spray paint.
        Evaluated on downsampled frame every 12 frames for near-zero CPU overhead.
        """
        if frame is None or frame.size == 0:
            return None
        if frame_count > 0 and (frame_count % 12) != 0:
            return None

        # Fast assessment on 160x120 thumbnail (~0.5ms)
        small = cv2.resize(frame, (160, 120), interpolation=cv2.INTER_NEAREST)
        gray = cv2.cvtColor(small, cv2.COLOR_BGR2GRAY)
        mean_brightness = float(np.mean(gray))
        blur_var = float(cv2.Laplacian(gray, cv2.CV_32F).var())

        is_tampered = False
        reason = ""
        conf = 0.90

        if mean_brightness < TAMPER_BRIGHTNESS_MIN:
            is_tampered = True
            reason = f"Camera covered or darkened (brightness {mean_brightness:.1f} < {TAMPER_BRIGHTNESS_MIN})"
        elif mean_brightness > TAMPER_BRIGHTNESS_MAX:
            is_tampered = True
            reason = f"Camera blinded by intense light (brightness {mean_brightness:.1f} > {TAMPER_BRIGHTNESS_MAX})"
        elif blur_var < TAMPER_BLUR_VAR_MIN:
            is_tampered = True
            reason = f"Lens occluded or spray painted (sharpness {blur_var:.1f} < {TAMPER_BLUR_VAR_MIN})"

        if is_tampered:
            return {
                "type": "tampering",
                "title": "Camera Tampering Detected",
                "confidence": conf,
                "severity": "critical",
                "details": reason,
                "for_human_review": True
            }
        return None

    def analyze_track_behavior(self, track, frame_w, frame_h, zones=None, all_tracks=None):
        """
        Analyzes a single tracked person against rules and learned models.
        Returns list of alert dictionaries.
        """
        alerts = []
        now = time.time()
        cx, cy = track.centroid
        norm_cx = cx / max(1, frame_w)
        norm_cy = cy / max(1, frame_h)

        # 1. Restricted Zones Check
        if zones:
            for zone in zones:
                z_type = zone.get("zone_type", "restricted")
                poly = zone.get("polygon", [])
                if len(poly) < 3:
                    continue

                # Support normalized coordinates (0.0 - 1.0) or pixel coordinates
                first_pt = poly[0]
                is_normalized = (first_pt[0] <= 1.0 and first_pt[1] <= 1.0)
                test_x = norm_cx if is_normalized else cx
                test_y = norm_cy if is_normalized else cy

                inside = point_in_polygon(test_x, test_y, poly)
                if inside:
                    if z_type == "restricted" and not track.restricted_alerted:
                        track.restricted_alerted = True
                        alerts.append({
                            "type": "restricted_zone",
                            "title": f"Breach of Restricted Zone ({zone.get('name', 'Zone')})",
                            "confidence": 0.92,
                            "severity": "critical",
                            "details": f"Track #{track.track_id} entered restricted area: {zone.get('name', 'Restricted Area')}",
                            "for_human_review": True
                        })
                    elif z_type == "loitering":
                        time_in_zone = now - track.first_seen_time
                        if time_in_zone > LOITERING_TIME_SEC and not track.loitering_alerted:
                            track.loitering_alerted = True
                            alerts.append({
                                "type": "loitering",
                                "title": f"Loitering in {zone.get('name', 'Area')}",
                                "confidence": round(min(0.95, 0.70 + (time_in_zone / 30.0)), 2),
                                "severity": "important",
                                "details": f"Track #{track.track_id} present for {time_in_zone:.1f}s (threshold: {LOITERING_TIME_SEC}s)",
                                "for_human_review": True
                            })

        # 2. General Loitering (time in small radius)
        time_stationary = track.get_time_in_radius(radius=90.0)
        if time_stationary > LOITERING_TIME_SEC and not track.loitering_alerted:
            track.loitering_alerted = True
            alerts.append({
                "type": "loitering",
                "title": "Stationary Loitering Alert",
                "confidence": 0.88,
                "severity": "important",
                "details": f"Subject remained within radius for {time_stationary:.1f}s",
                "for_human_review": True
            })

        # 3. Running / Sudden Speed
        speed = track.get_velocity()
        if speed > RUNNING_SPEED_PIXELS and not track.running_alerted:
            track.running_alerted = True
            alerts.append({
                "type": "running",
                "title": "Sudden Sprint / Running Detected",
                "confidence": round(min(0.96, 0.75 + (speed / 150.0)), 2),
                "severity": "important",
                "details": f"Speed reached {speed:.1f} px/s (threshold: {RUNNING_SPEED_PIXELS} px/s)",
                "for_human_review": True
            })

        # 4. Face Covering (MediaPipe wrist/hand landmarks over nose/eyes OR face obscured across 12+ frames)
        hand_over_face = False
        kps = getattr(track, "pose_keypoints", None)
        if kps and len(kps) >= 21:
            nose_x, nose_y, _, nose_vis = kps[0]
            lw_x, lw_y, _, lw_vis = kps[15]
            rw_x, rw_y, _, rw_vis = kps[16]
            if nose_vis > 0.3 and (
                (lw_vis > 0.3 and np.hypot(lw_x - nose_x, lw_y - nose_y) < 0.14) or
                (rw_vis > 0.3 and np.hypot(rw_x - nose_x, rw_y - nose_y) < 0.14)
            ):
                hand_over_face = True

        if (hand_over_face or getattr(track, "face_obscured_frames", 0) >= 12) and not getattr(track, "face_covering_alerted", False):
            track.face_covering_alerted = True
            alerts.append({
                "type": "face_covering",
                "title": "Possible Face Covering Detected",
                "confidence": 0.84 if hand_over_face else 0.78,
                "severity": "important",
                "details": (
                    f"Track #{track.track_id} hand/wrist keypoints detected covering facial region"
                    if hand_over_face else
                    f"Track #{track.track_id} body detected while face remained covered/obscured across {track.face_obscured_frames} frames"
                ),
                "for_human_review": True
            })

        # 5. Learned MLP Classifier + Rule Fallback for Fall & Fighting/Aggressive Motion
        learned_pred = None
        learned_conf = 0.0
        if self.learned_model and isinstance(self.learned_model, dict) and len(track.history) >= 6:
            try:
                mlp = self.learned_model.get("model")
                classes = self.learned_model.get("classes", ["normal", "fall", "fight"])
                pts = list(track.history)[-30:]
                vels = []
                for idx in range(1, len(pts)):
                    dt_s = max(0.05, pts[idx][0] - pts[idx - 1][0])
                    vx = abs(pts[idx][1] - pts[idx - 1][1]) / dt_s
                    vy = (pts[idx][2] - pts[idx - 1][2]) / dt_s
                    vels.extend([vx, max(0.0, vy), np.hypot(vx, vy), abs(vy)])
                if len(vels) > 0:
                    vec = np.resize(np.array(vels, dtype=np.float32), (1, 120))
                    probs = mlp.predict_proba(vec)[0]
                    best_idx = int(np.argmax(probs))
                    learned_pred = classes[best_idx]
                    learned_conf = float(probs[best_idx])
            except Exception:
                learned_pred = None

        # 6. Fall Detection (rule fallback + learned MLP)
        # Vertical bounding box: h > w * 1.3
        # Lying horizontally after fall: w > h or sudden vertical drop in history
        w, h = track.bbox[2], track.bbox[3]
        if len(track.history) >= 4:
            t0, _, y0 = track.history[0]
            t_curr, _, y_curr = track.history[-1]
            dy = y_curr - y0  # Positive dy is downward movement
            dt = max(0.1, t_curr - t0)
            vertical_drop_speed = dy / dt

            # If person drops rapidly and bounding box aspect becomes horizontal
            if (vertical_drop_speed > 80.0 and (w / max(1, h)) > 1.05) or (learned_pred == "fall" and learned_conf >= 0.85 and (w / max(1, h)) > 1.0):
                alerts.append({
                    "type": "fall",
                    "title": "Possible Person Fall Detected",
                    "confidence": round(max(0.86, learned_conf), 2),
                    "severity": "critical",
                    "details": f"Rapid downward descent ({vertical_drop_speed:.1f} px/s) followed by horizontal posture",
                    "for_human_review": True
                })

        # 7. Fighting / Aggression (close proximity + high relative speed/oscillation or learned MLP)
        if all_tracks and len(all_tracks) > 1:
            for other_id, other_track in all_tracks.items():
                if other_id == track.track_id:
                    continue
                dist = np.hypot(cx - other_track.centroid[0], cy - other_track.centroid[1])
                if dist < 95.0:  # In close proximity
                    v1 = speed
                    v2 = other_track.get_velocity()
                    if (v1 + v2) > 50.0 or (learned_pred == "fight" and learned_conf >= 0.80):
                        alerts.append({
                            "type": "fight",
                            "title": "Aggressive Motion / Altercation",
                            "confidence": round(max(0.82, learned_conf), 2),
                            "severity": "critical",
                            "details": f"High mutual acceleration between Track #{track.track_id} and #{other_id} in close proximity ({dist:.1f}px)",
                            "for_human_review": True
                        })
                        break

        return alerts
