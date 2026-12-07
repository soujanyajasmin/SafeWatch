import time
from collections import deque
import numpy as np

def compute_iou(boxA, boxB):
    # box: (x, y, w, h)
    xA = max(boxA[0], boxB[0])
    yA = max(boxA[1], boxB[1])
    xB = min(boxA[0] + boxA[2], boxB[0] + boxB[2])
    yB = min(boxA[1] + boxA[3], boxB[1] + boxB[3])

    interW = max(0, xB - xA)
    interH = max(0, yB - yA)
    interArea = interW * interH

    boxAArea = boxA[2] * boxA[3]
    boxBArea = boxB[2] * boxB[3]

    iou = interArea / float(boxAArea + boxBArea - interArea + 1e-6)
    return iou

class Track:
    def __init__(self, track_id, bbox, current_time):
        self.track_id = track_id
        self.bbox = bbox  # (x, y, w, h)
        self.centroid = (bbox[0] + bbox[2] / 2.0, bbox[1] + bbox[3] / 2.0)
        self.first_seen_time = current_time
        self.last_seen_time = current_time
        
        # Classification & Voting
        self.consecutive_unknown_count = 0
        self.is_confirmed_unknown = False
        self.recognized_name = "Detecting..."
        self.person_id = None
        self.is_blocked = False
        self.known_event_logged = False
        self.confidence = 0.0
        self.detection_confidence = 0.0
        
        # One-shot alert control
        self.alert_fired = False
        self.snapshot_path = None
        
        # Behavior tracking: historical centroids (timestamp, cx, cy)
        self.history = deque(maxlen=60)
        self.history.append((current_time, self.centroid[0], self.centroid[1]))
        
        # Keypoints & behavior tags
        self.pose_keypoints = None
        self.face_visible = True
        self.face_obscured_frames = 0
        self.behavior_alerts = []  # list of triggered behavior names
        self.loitering_alerted = False
        self.running_alerted = False
        self.restricted_alerted = False
        self.face_covering_alerted = False
        self.zone_presence = {}

    def update(self, bbox, current_time):
        self.bbox = bbox
        self.centroid = (bbox[0] + bbox[2] / 2.0, bbox[1] + bbox[3] / 2.0)
        self.last_seen_time = current_time
        self.history.append((current_time, self.centroid[0], self.centroid[1]))

    def get_velocity(self):
        """Computes current speed in pixels per second."""
        if len(self.history) < 2:
            return 0.0
        t1, x1, y1 = self.history[-1]
        t0, x0, y0 = self.history[-2]
        dt = t1 - t0
        if dt <= 0:
            return 0.0
        dist = np.hypot(x1 - x0, y1 - y0)
        return float(dist / dt)

    def get_time_in_radius(self, radius=80.0):
        """Calculates seconds spent within radius around starting point."""
        if len(self.history) < 2:
            return 0.0
        start_t, start_x, start_y = self.history[0]
        curr_t, curr_x, curr_y = self.history[-1]
        dist = np.hypot(curr_x - start_x, curr_y - start_y)
        if dist <= radius:
            return curr_t - start_t
        return 0.0

class MultiPersonTracker:
    """
    Centroid + IoU Person Tracker with 3-second grace period and multi-frame voting.
    """
    def __init__(self, grace_period_sec=3.0, voting_n_frames=5, distance_threshold=180.0):
        self.grace_period_sec = grace_period_sec
        self.voting_n_frames = voting_n_frames
        self.distance_threshold = distance_threshold
        self.next_track_id = 1
        self.tracks = {}  # track_id -> Track

    def update(self, detected_boxes, current_time=None):
        """
        Updates active tracks with detected bounding boxes.
        Returns active tracks dictionary.
        """
        if current_time is None:
            current_time = time.time()

        # 1. Purge expired tracks beyond grace period
        expired_ids = [
            tid for tid, track in self.tracks.items()
            if (current_time - track.last_seen_time) > self.grace_period_sec
        ]
        for tid in expired_ids:
            del self.tracks[tid]

        if len(detected_boxes) == 0:
            return self.tracks

        # 2. Match detections to existing tracks using IoU + Centroid distance
        track_ids = list(self.tracks.keys())
        unmatched_detections = []

        if len(track_ids) == 0:
            # Create new tracks for all detections
            for box in detected_boxes:
                new_track = Track(self.next_track_id, box, current_time)
                self.tracks[self.next_track_id] = new_track
                self.next_track_id += 1
            return self.tracks

        # Compute cost matrix (centroid distance)
        cost_matrix = np.zeros((len(track_ids), len(detected_boxes)), dtype=np.float32)
        for i, tid in enumerate(track_ids):
            track = self.tracks[tid]
            tcx, tcy = track.centroid
            for j, dbox in enumerate(detected_boxes):
                dcx = dbox[0] + dbox[2] / 2.0
                dcy = dbox[1] + dbox[3] / 2.0
                dist = np.hypot(tcx - dcx, tcy - dcy)
                # Boost match if IoU > 0.2
                iou = compute_iou(track.bbox, dbox)
                cost = dist - (iou * 80.0)
                cost_matrix[i, j] = cost

        # Greedy matching
        matched_tracks = set()
        matched_detections = set()

        # Find min cost pairs
        rows, cols = cost_matrix.shape
        pairs = []
        for r in range(rows):
            for c in range(cols):
                pairs.append((cost_matrix[r, c], r, c))
        pairs.sort(key=lambda x: x[0])

        for cost, r, c in pairs:
            if r in matched_tracks or c in matched_detections:
                continue
            if cost > self.distance_threshold:
                continue
            matched_tracks.add(r)
            matched_detections.add(c)
            tid = track_ids[r]
            self.tracks[tid].update(detected_boxes[c], current_time)

        # Create new tracks for unmatched detections
        for j, dbox in enumerate(detected_boxes):
            if j not in matched_detections:
                new_track = Track(self.next_track_id, dbox, current_time)
                self.tracks[self.next_track_id] = new_track
                self.next_track_id += 1

        return self.tracks

    def apply_recognition_vote(self, track_id, recognition_result):
        """
        Applies multi-frame voting:
        Only confirms Unknown after N consecutive unknown frames.
        """
        track = self.tracks.get(track_id)
        if not track:
            return

        is_unknown = recognition_result.get("is_unknown", True)
        conf = recognition_result.get("confidence", 0.0)
        track.confidence = conf

        if is_unknown:
            track.consecutive_unknown_count += 1
            if track.consecutive_unknown_count >= self.voting_n_frames:
                track.is_confirmed_unknown = True
                track.recognized_name = "Unknown Person"
                track.person_id = None
        else:
            # Enrolled match resets unknown streak
            track.consecutive_unknown_count = 0
            track.is_confirmed_unknown = False
            track.recognized_name = recognition_result.get("person_name", "Known")
            track.person_id = recognition_result.get("person_id")
