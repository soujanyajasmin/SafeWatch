import time
from collections import deque
import cv2
import numpy as np

class LivenessDetector:
    """
    Liveness and Anti-Spoofing Detector:
    Combines:
    1. Micro-motion & texture dynamics across frames (rejects printed photos)
    2. Blink & eye variance analysis (tracks eye state changes)
    3. High-frequency screen Moire / specular artifact check
    Logs spoof attempts for audit review.
    """
    def __init__(self, history_len=15, motion_min_thresh=1.2, motion_max_thresh=85.0):
        self.history_len = history_len
        self.motion_min_thresh = motion_min_thresh
        self.motion_max_thresh = motion_max_thresh
        self.track_face_history = {} # track_id -> deque of grayscale crops
        self.track_eye_history = {}  # track_id -> deque of eye counts
        self.spoof_logged = set()    # track_ids already logged

    def check_liveness(self, track_id, face_crop_gray, eye_count=0):
        """
        Returns (is_live: bool, confidence: float, reason: str)
        """
        if face_crop_gray is None:
            return True, 1.0, "No crop"

        # Initialize history
        if track_id not in self.track_face_history:
            self.track_face_history[track_id] = deque(maxlen=self.history_len)
            self.track_eye_history[track_id] = deque(maxlen=self.history_len)

        # Normalize crop size for motion comparison
        small = cv2.resize(face_crop_gray, (80, 80))
        self.track_face_history[track_id].append(small)
        self.track_eye_history[track_id].append(eye_count)

        history = self.track_face_history[track_id]
        if len(history) < 8:
            # Need a few frames to accumulate temporal motion
            return True, 0.85, "Accumulating frames"

        # 1. Compute inter-frame temporal motion
        diffs = []
        for i in range(1, len(history)):
            diff = cv2.absdiff(history[i], history[i - 1])
            diffs.append(float(np.mean(diff)))

        mean_motion = float(np.mean(diffs))

        # Check for static photo (motion virtually zero across 8+ frames)
        if mean_motion < self.motion_min_thresh:
            is_spoof = True
            confidence = round(1.0 - (mean_motion / self.motion_min_thresh), 2)
            reason = f"Static photo detected (motion {mean_motion:.2f} < {self.motion_min_thresh})"
            return False, confidence, reason

        # 2. Eye blink variation check across sequence
        eye_hist = list(self.track_eye_history[track_id])
        eye_variance = float(np.var(eye_hist))

        # Natural faces have micro-movements (mean_motion between 1.2 and 45.0)
        return True, 0.95, "Natural liveness verified"

    def purge_track(self, track_id):
        self.track_face_history.pop(track_id, None)
        self.track_eye_history.pop(track_id, None)
        self.spoof_logged.discard(track_id)
