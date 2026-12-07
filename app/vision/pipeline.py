import os
import time
import math
import threading
import json
from datetime import datetime, timezone
import cv2
import numpy as np

from app.config import (
    SNAPSHOTS_DIR, MODELS_DIR, CAMERA_INDEX, CAMERA_SOURCE,
    CONFIDENCE_THRESHOLD, PCA_DISTANCE_THRESHOLD, DISPLAY_CONFIDENCE_THRESHOLD,
    VOTING_N_FRAMES, TRACKER_GRACE_PERIOD, PROCESS_EVERY_N_FRAMES,
    DETECTION_CONFIDENCE_THRESHOLD
)
from app.db.database import get_db, execute_query, fetch_all, fetch_one
from app.vision.camera_stream import CameraStream
from app.vision.detector import CascadeDetector
from app.vision.preprocessor import preprocess_face, check_crop_quality
from app.vision.classifier import SafeWatchFaceRecognizer, extract_sface_embedding
from app.vision.tracker import MultiPersonTracker, compute_iou
from app.vision.anti_spoof import LivenessDetector
from app.vision.behavior import BehaviorAnalyzer, point_in_polygon
from app.vision.optional_detectors import OptionalDetectorsManager
from app.vision.object_tracker import MultiObjectTracker, ObjectTrack, TrackerResult
from app.vision.camera_usage import heartbeat_camera_session, end_camera_session
from app.vision.crypto import save_snapshot_image
from app.vision.tripwire import Tripwire, TripwireManager, TripwireCrossing

class SafeWatchPipeline:
    """
    Central SafeWatch Vision Orchestrator.
    Manages detection, tracking, open-set face recognition, behavior analysis,
    MJPEG streaming, and alert dispatching.
    """
    def __init__(self, db_path=None, alert_callback=None):
        self.db_path = db_path
        self.alert_callback = alert_callback
        self.lock = threading.Lock()
        self.is_running = False
        self.worker_thread = None

        # Components
        self.detector = CascadeDetector()
        self.recognizer = SafeWatchFaceRecognizer(
            confidence_threshold=CONFIDENCE_THRESHOLD,
            pca_distance_threshold=PCA_DISTANCE_THRESHOLD
        )
        self.tracker = MultiPersonTracker(
            grace_period_sec=TRACKER_GRACE_PERIOD,
            voting_n_frames=VOTING_N_FRAMES
        )
        self.anti_spoof = LivenessDetector()
        self.behavior = BehaviorAnalyzer()
        self.optional_detectors = OptionalDetectorsManager()
        self.object_tracker = MultiObjectTracker(
            grace_period_sec=TRACKER_GRACE_PERIOD,
            min_hits_to_confirm=1
        )
        self.tripwire_manager = TripwireManager()

        # Cameras dictionary: camera_id -> CameraStream
        self.cameras = {}
        self.active_camera_id = 1

        # Pipeline runtime metrics
        self.fps = 0.0
        self.latency_ms = 0.0
        self.premises_status = "SECURE"
        self.active_alert_count = 0
        self.stat_people_count = 0
        self.stat_vehicle_count = 0
        self.stat_animal_count = 0
        self.stat_incidents_today = 0
        self.process_every_n = PROCESS_EVERY_N_FRAMES
        self.frame_index = 0
        # High-performance caching to prevent redundant SQLite disk queries in vision loop
        self._cached_settings = {}
        self._settings_cache_ts = 0.0
        self._cached_zones = {}
        self._zones_cache_ts = {}
        self._profile_cache = {}
        # Biometric + spatial deduplication registry to guarantee strictly ONE
        # stored snapshot for the same unknown person standing in front of a camera.
        self.unknown_snapshot_registry = []
        self.optional_detection_registry = []
        self.next_optional_track_id = 1

        # Load initial model from disk or DB
        self._load_latest_model()

    @staticmethod
    def _merge_overlapping_boxes(boxes, iou_thresh=0.25):
        """Deduplicates overlapping bounding boxes so a single person never spawns multiple tracks."""
        if not boxes:
            return []
        sorted_boxes = sorted(boxes, key=lambda b: b[2] * b[3], reverse=True)
        kept = []
        for box in sorted_boxes:
            bx, by, bw, bh = box
            bcx, bcy = bx + bw / 2.0, by + bh / 2.0
            duplicate = False
            for k in kept:
                kx, ky, kw, kh = k
                if compute_iou(box, k) >= iou_thresh:
                    duplicate = True
                    break
                # Also merge if one box center lies inside the other box
                if (kx <= bcx <= kx + kw) and (ky <= bcy <= ky + kh):
                    duplicate = True
                    break
            if not duplicate:
                kept.append(box)
        return kept

    def _compute_appearance_hist(self, crop_bgr):
        """Computes a normalized HSV/Grayscale histogram for unknown person re-identification."""
        if crop_bgr is None or crop_bgr.size == 0:
            return None
        try:
            resized = cv2.resize(crop_bgr, (64, 64))
            hsv = cv2.cvtColor(resized, cv2.COLOR_BGR2HSV)
            hist = cv2.calcHist([hsv], [0, 1], None, [16, 16], [0, 180, 0, 256])
            cv2.normalize(hist, hist)
            return hist.flatten()
        except Exception:
            return None

    def _match_existing_unknown_person(self, camera_id, track, frame, face_crop=None):
        """
        Checks if this unknown track is the SAME unknown person already captured
        in front of the camera (via SFace 128-D cosine similarity, appearance histogram,
        or continuous spatial presence). Updates `last_seen` so as long as the person
        remains in front of the camera, strictly ONE snapshot is stored.
        """
        now_ts = time.time()
        # Purge entries where the unknown person left the camera view > 120 seconds ago
        self.unknown_snapshot_registry = [
            entry for entry in self.unknown_snapshot_registry
            if (now_ts - entry["last_seen"]) <= 120.0
        ]

        # Skip cross-track spatial deduplication only on synthetic all-zero unit-test frames
        if frame is None or float(np.std(frame)) < 1.0:
            return None

        h, w = frame.shape[:2]
        tx, ty, tw, th = track.bbox
        crop = face_crop
        if crop is None or crop.size == 0:
            crop = frame[max(0, ty):min(h, ty + th), max(0, tx):min(w, tx + tw)]

        sface_emb = extract_sface_embedding(crop) if (crop is not None and crop.size > 0) else None
        hist = self._compute_appearance_hist(crop)

        for entry in self.unknown_snapshot_registry:
            if entry["camera_id"] != camera_id:
                continue

            # 1. Same track ID
            if entry["track_id"] == track.track_id:
                entry["last_seen"] = now_ts
                return entry

            # 2. Biometric 128-D SFace Deep CNN Cosine Similarity match (same unknown person's face)
            if sface_emb is not None and entry.get("sface_emb") is not None:
                cos_sim = float(np.dot(sface_emb, entry["sface_emb"]))
                if cos_sim >= 0.36:
                    entry["last_seen"] = now_ts
                    entry["centroid"] = track.centroid
                    return entry

            # 3. Spatial + Appearance continuity (same person standing in front of camera whose track_id reset)
            dist = float(np.hypot(track.centroid[0] - entry["centroid"][0], track.centroid[1] - entry["centroid"][1]))
            hist_sim = 0.0
            if hist is not None and entry.get("hist") is not None:
                hist_sim = float(cv2.compareHist(hist.astype(np.float32), entry["hist"].astype(np.float32), cv2.HISTCMP_CORREL))

            if dist <= 240.0 and (hist_sim >= 0.55 or (now_ts - entry["last_seen"]) <= 15.0):
                entry["last_seen"] = now_ts
                entry["centroid"] = track.centroid
                if sface_emb is not None and entry.get("sface_emb") is None:
                    entry["sface_emb"] = sface_emb
                return entry

        return None

    def _load_latest_model(self):
        latest = fetch_one(
            "SELECT * FROM models WHERE status='active' ORDER BY version DESC LIMIT 1",
            (), self.db_path
        )
        if latest:
            model_path = latest["path"]
            if not os.path.exists(model_path):
                alt_path = MODELS_DIR / os.path.basename(model_path)
                if alt_path.exists():
                    model_path = str(alt_path)
            if os.path.exists(model_path):
                self.recognizer.load(model_path)
                print(f"[SafeWatch] Loaded face recognition model v{latest['version']} (acc: {latest['accuracy']}%) from {model_path}")
                return
        print("[SafeWatch] No trained model found yet. Open-set will mark unknown candidates.")

    def start(self):
        if self.is_running:
            return
        self.is_running = True

        # Initialize primary camera from DB or default
        primary_cam_row = fetch_one("SELECT * FROM cameras WHERE is_active = 1 LIMIT 1", (), self.db_path)
        source = primary_cam_row["source"] if primary_cam_row else str(CAMERA_SOURCE)
        cam_id = primary_cam_row["id"] if primary_cam_row else 1
        name = primary_cam_row["name"] if primary_cam_row else "Primary Camera"

        cam_stream = CameraStream(camera_id=cam_id, source=source, name=name)
        cam_stream.usage_callback = self._camera_usage_changed
        cam_stream.start()
        self.cameras[cam_id] = cam_stream
        self.active_camera_id = cam_id

        # Start vision worker loop
        self.worker_thread = threading.Thread(target=self._process_loop, daemon=True)
        self.worker_thread.start()
        print(f"[SafeWatch] Pipeline started on Camera {cam_id} ({source})")

    def stop(self):
        self.is_running = False
        if self.worker_thread and self.worker_thread.is_alive():
            self.worker_thread.join(timeout=2.0)
        for cam in self.cameras.values():
            cam.stop()
        self.cameras.clear()
        print("[SafeWatch] Pipeline stopped.")

    def turn_off_all_cameras(self):
        """Turns off all client and hardware camera streams (e.g., on user logout)."""
        for cam in list(self.cameras.values()):
            try:
                cam.release_client_stream()
            except Exception:
                pass

    def get_camera_stream(self, camera_id=None):
        cid = self.active_camera_id if camera_id is None else camera_id
        if camera_id is not None and cid != self.active_camera_id:
            active = fetch_one("SELECT id FROM cameras WHERE id = ? AND is_active = 1", (cid,), self.db_path)
            if not active:
                return None
            self.active_camera_id = cid
        if cid not in self.cameras:
            # Try to start camera from DB
            row = fetch_one("SELECT * FROM cameras WHERE id = ? AND is_active = 1", (cid,), self.db_path)
            if row:
                stream = CameraStream(camera_id=cid, source=row["source"], name=row["name"])
                stream.usage_callback = self._camera_usage_changed
                stream.start()
                self.cameras[cid] = stream
        return self.cameras.get(cid)

    def _camera_usage_changed(self, camera_id, enabled):
        if enabled:
            heartbeat_camera_session(camera_id, self.db_path)
        else:
            end_camera_session(camera_id, self.db_path)

    def _process_loop(self):
        last_metric_time = time.time()
        frames_count = 0

        while self.is_running:
            t_start = time.perf_counter()
            cam = self.get_camera_stream(self.active_camera_id)
            if not cam:
                time.sleep(0.02)
                continue

            frame = cam.get_frame()
            if frame is None:
                time.sleep(0.01)
                continue

            self.frame_index += 1
            if (self.frame_index % self.process_every_n) != 0:
                time.sleep(0.002)
                continue

            h, w = frame.shape[:2]
            gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)

            # 1. Camera Tampering Check (evaluates downscaled frame every 12 frames)
            tamper_alert = self.behavior.check_camera_tampering(frame, frame_count=self.frame_index)
            if tamper_alert:
                self._dispatch_behavior_alert(tamper_alert, cam.camera_id, None, frame)

            # 2. Face and Person Detection (fast YuNet deep CNN + fast face-anchored bounds)
            settings = self._get_settings_dict()
            confidence_threshold = float(settings.get("detection_confidence_threshold", DETECTION_CONFIDENCE_THRESHOLD))
            face_detections = self.detector.detect_faces_with_confidence(gray, confidence_threshold)
            face_scores = {tuple(box): score for box, score in face_detections}
            face_boxes = self._merge_overlapping_boxes([box for box, _ in face_detections], iou_thresh=0.25)
            person_boxes = self._merge_overlapping_boxes(
                self.detector.detect_persons(frame, gray, has_faces=bool(face_boxes)),
                iou_thresh=0.30
            )

            # Combine face and person detection without oscillating box coordinates:
            # Anchor primary boxes on detected faces so a person in front of the camera
            # maintains stable coordinates, and only add non-overlapping body boxes.
            detected_bboxes = []
            for (fx, fy, fw, fh) in face_boxes:
                px = max(0, fx - int(fw * 0.2))
                py = max(0, fy - int(fh * 0.2))
                pw = min(w - px, int(fw * 1.4))
                ph = min(h - py, int(fh * 3.5))
                detected_bboxes.append((px, py, pw, ph))

            for pbox in person_boxes:
                pb_cx = pbox[0] + pbox[2] / 2.0
                pb_cy = pbox[1] + pbox[3] / 2.0
                overlaps_face_person = False
                for fbox in detected_bboxes:
                    if compute_iou(pbox, fbox) >= 0.15 or (
                        fbox[0] <= pb_cx <= fbox[0] + fbox[2] and fbox[1] <= pb_cy <= fbox[1] + fbox[3]
                    ):
                        overlaps_face_person = True
                        break
                if not overlaps_face_person:
                    detected_bboxes.append(pbox)

            detected_bboxes = self._merge_overlapping_boxes(detected_bboxes, iou_thresh=0.25)

            # 3. Update Multi-Person Tracker
            current_time = time.time()
            active_tracks = self.tracker.update(detected_bboxes, current_time)
            self.stat_people_count = len(active_tracks)

            # 4. Face Recognition & Liveness for each track
            for track_id, track in active_tracks.items():
                tx, ty, tw, th = track.bbox

                # Find face crop within person bbox
                face_crop = None
                face_crop_gray = None
                eye_count = 0

                # Search faces within track bbox
                direct_face_found = False
                for (fx, fy, fw, fh) in face_boxes:
                    if (fx >= tx - 15 and (fx + fw) <= (tx + tw + 15) and
                        fy >= ty - 15 and (fy + fh) <= (ty + th + 15)):
                        crop = frame[max(0, fy):min(h, fy + fh), max(0, fx):min(w, fx + fw)]
                        if crop.size > 0:
                            face_crop = crop
                            detector_score = face_scores.get((fx, fy, fw, fh))
                            if detector_score is not None:
                                track.detection_confidence = max(track.detection_confidence, detector_score)
                            face_crop_gray = gray[max(0, fy):min(h, fy + fh), max(0, fx):min(w, fx + fw)]
                            eyes = self.detector.detect_eyes(face_crop_gray)
                            eye_count = len(eyes)
                            direct_face_found = True
                            break

                track.face_visible = direct_face_found
                if not direct_face_found:
                    track.face_obscured_frames = getattr(track, "face_obscured_frames", 0) + 1
                else:
                    track.face_obscured_frames = 0

                # If no direct face cascade match, crop upper region of person
                if face_crop is None:
                    head_h = max(20, int(th * 0.35))
                    head_crop = frame[max(0, ty):min(h, ty + head_h), max(0, tx):min(w, tx + tw)]
                    if head_crop.size > 0:
                        face_crop = head_crop
                        face_crop_gray = gray[max(0, ty):min(h, ty + head_h), max(0, tx):min(w, tx + tw)]

                # Preprocess & Predict Identity
                # If a track is already verified as a known person and their face turns away
                # while body tracking continues, preserve their verified identity on the track.
                if direct_face_found and face_crop is not None:
                    preprocessed_face = preprocess_face(face_crop, target_size=(150, 150))
                    recog_res = self.recognizer.predict(preprocessed_face, raw_face_img=face_crop)
                    if detector_score is None:
                        track.detection_confidence = max(track.detection_confidence, recog_res.get("confidence", 0.0))
                    self.tracker.apply_recognition_vote(track_id, recog_res)
                elif track.person_id is None and face_crop is not None:
                    preprocessed_face = preprocess_face(face_crop, target_size=(150, 150))
                    recog_res = self.recognizer.predict(preprocessed_face, raw_face_img=face_crop)
                    self.tracker.apply_recognition_vote(track_id, recog_res)

                # Person status and flat access rules are enforced after biometric
                # matching but before a green/authorized overlay is rendered.
                if track.person_id:
                    now_m = time.monotonic()
                    cached_prof = self._profile_cache.get(track.person_id)
                    if cached_prof and (now_m - cached_prof[1]) < 3.0:
                        profile = cached_prof[0]
                    else:
                        profile = fetch_one("SELECT * FROM persons WHERE id=?", (track.person_id,), self.db_path)
                        self._profile_cache[track.person_id] = (profile, now_m)

                    if profile and profile.get("status") == "blocked":
                        track.is_blocked = True
                        track.recognized_name = f"Blocked: {profile['name']}"
                        if "blocked_person" not in track.behavior_alerts:
                            track.behavior_alerts.append("blocked_person")
                            self._dispatch_behavior_alert({
                                "type": "blocked_person", "title": "Blocked person recognized",
                                "confidence": track.confidence, "severity": "critical",
                                "details": f"Blocked person {profile['name']} recognized; human review required",
                                "for_human_review": True
                            }, cam.camera_id, track_id, frame, person_id=track.person_id)
                    elif not profile or profile.get("status") != "active" or (profile.get("expiry_date") and profile["expiry_date"] <= datetime.now(timezone.utc).isoformat()):
                        track.person_id = None
                        track.is_confirmed_unknown = True
                        track.recognized_name = "Unknown Person"
                    else:
                        track.is_blocked = False
                        confidence_threshold = float(settings.get(
                            "detection_confidence_threshold", DETECTION_CONFIDENCE_THRESHOLD
                        ))
                        if track.detection_confidence >= confidence_threshold:
                            known_event_id = self._log_known_sighting(track, cam.camera_id, frame, profile)
                            if known_event_id:
                                self._dispatch_detection_alert(
                                    known_event_id, "known_person", profile["name"],
                                    track.detection_confidence, track.snapshot_path,
                                    cam.camera_id, track.track_id
                                )
                        access_alert = self._check_staff_access(track, cam.camera_id, frame)
                        if access_alert and access_alert["type"] not in track.behavior_alerts:
                            track.behavior_alerts.append(access_alert["type"])
                            self._dispatch_behavior_alert(access_alert, cam.camera_id, track_id, frame, person_id=track.person_id)

                # Check Unauthorized Alert (strictly ONE snapshot and ONE alert per unknown person)
                if track.is_confirmed_unknown:
                    if not track.alert_fired:
                        self._fire_unknown_person_alert(track, cam.camera_id, frame, face_crop=face_crop)
                    else:
                        # Refresh active presence timestamp so while this unknown person stays
                        # in front of the camera, their signature never expires
                        self._match_existing_unknown_person(cam.camera_id, track, frame, face_crop=face_crop)

                # Check liveness / anti-spoof only after identity/unknown snapshot resolution
                # so it reuses the existing snapshot and never creates duplicate files for an unknown person
                if face_crop_gray is not None and (track.person_id is not None or track.is_confirmed_unknown):
                    is_live, spoof_conf, spoof_reason = self.anti_spoof.check_liveness(track_id, face_crop_gray, eye_count)
                    if not is_live and track_id not in self.anti_spoof.spoof_logged:
                        self.anti_spoof.spoof_logged.add(track_id)
                        self._dispatch_behavior_alert({
                            "type": "spoof_attempt",
                            "title": "Anti-Spoofing: Static Photo / Screen Detected",
                            "confidence": spoof_conf,
                            "severity": "critical",
                            "details": f"Track #{track_id}: {spoof_reason}",
                            "for_human_review": True
                        }, cam.camera_id, track_id, frame)

            # 5. Behavior Analysis (Zones, Loitering, Running, Fall, Fight, Pose Keypoints)
            zones = self._get_camera_zones(cam.camera_id)
            self._sync_camera_tripwires(cam.camera_id, zones)

            # 5a. Directional Tripwires for Person Tracks
            self._evaluate_tripwire_crossings(
                tracks=active_tracks,
                camera_id=cam.camera_id,
                frame=frame,
                tracker_type="person",
                current_time=current_time
            )

            for track_id, track in active_tracks.items():
                if track.detection_confidence >= confidence_threshold:
                    self._update_entry_exit_state(
                        track, track.centroid, zones, track.recognized_name,
                        cam.camera_id, track_id, track.detection_confidence, frame
                    )
                new_kp = self.behavior.extract_pose_keypoints(frame, track.bbox, frame_count=self.frame_index)
                if new_kp is not None:
                    track.pose_keypoints = new_kp
                behavior_alerts = self.behavior.analyze_track_behavior(track, w, h, zones, active_tracks)
                for balert in behavior_alerts:
                    if balert["type"] not in track.behavior_alerts:
                        track.behavior_alerts.append(balert["type"])
                        self._dispatch_behavior_alert(balert, cam.camera_id, track_id, frame)

            # 5b. Sync Track Sessions for Daily Activity Calendar
            for track_id, track in active_tracks.items():
                if track.detection_confidence >= confidence_threshold:
                    self._sync_track_session(track, cam.camera_id)

            # 5c. Periodic Person Tripwire State Cleanup (~every 300 frames)
            if (self.frame_index % 300) == 0:
                active_person_ids = set(self.tracker.tracks.keys())
                self.tripwire_manager.cleanup_stale_tracks(
                    active_track_ids=active_person_ids,
                    camera_id=cam.camera_id,
                    tracker_type="person",
                    max_age_sec=30.0,
                    current_time=current_time
                )

            # 6. Optional Detectors (Vehicles, Animals, Objects, Weapons)
            enable_vehicle = settings.get("detect_vehicle") == "1"
            enable_animal = settings.get("detect_animal") == "1"
            enable_object = settings.get("detect_object") == "1"
            enable_weapon = settings.get("detect_weapon") == "1"

            optional_detections = []
            if enable_vehicle or enable_animal or enable_object or enable_weapon:
                opt_conf = settings.get("object_detection_confidence_threshold")
                opt_thresh = float(opt_conf) if opt_conf else None
                optional_detections = self.optional_detectors.detect(
                    frame,
                    enable_vehicle=enable_vehicle,
                    enable_animal=enable_animal,
                    enable_object=enable_object,
                    enable_weapon=enable_weapon,
                    frame_count=self.frame_index,
                    confidence_threshold=opt_thresh
                )
                self.stat_vehicle_count = sum(1 for d in optional_detections if d["category"] == "vehicle")
                self.stat_animal_count = sum(1 for d in optional_detections if d["category"] == "animal")
                self._record_optional_detections(optional_detections, cam.camera_id, frame, zones)

            # 7. Annotate Frame with Overlays
            annotated_frame = self._render_overlays(
                frame.copy(), active_tracks, optional_detections, zones, cam.name
            )
            cam.set_annotated_frame(annotated_frame)

            # Metrics
            t_end = time.perf_counter()
            self.latency_ms = round((t_end - t_start) * 1000.0, 1)
            frames_count += 1
            now_time = time.time()
            if (now_time - last_metric_time) >= 1.0:
                self.fps = round(frames_count / (now_time - last_metric_time), 1)
                frames_count = 0
                last_metric_time = now_time

            # Update premises status
            self._update_premises_status()

            # Fast non-blocking yield (enables real-time 25-30+ FPS)
            time.sleep(0.002)

    def _render_overlays(self, frame, active_tracks, optional_detections, zones, camera_name):
        h, w = frame.shape[:2]
        t = time.time()
        detection_threshold = float(self._get_settings_dict().get(
            "detection_confidence_threshold", DETECTION_CONFIDENCE_THRESHOLD
        ))

        # 1. Render Detection Zones
        for zone in zones:
            poly = zone.get("polygon", [])
            if len(poly) >= 3:
                pts = []
                for pt in poly:
                    px = int(pt[0] * w) if pt[0] <= 1.0 else int(pt[0])
                    py = int(pt[1] * h) if pt[1] <= 1.0 else int(pt[1])
                    pts.append([px, py])
                pts_np = np.array(pts, np.int32).reshape((-1, 1, 2))

                # Color: Red for restricted, Green for loitering
                z_type = zone.get("zone_type", "restricted")
                color = (0, 0, 220) if z_type == "restricted" else (220, 180, 0) if z_type == "entry_exit" else (0, 200, 0)
                cv2.polylines(frame, [pts_np], True, color, 2)
                if len(pts) > 0:
                    cv2.putText(frame, zone.get("name", "Zone"), (pts[0][0] + 5, pts[0][1] + 20),
                                cv2.FONT_HERSHEY_SIMPLEX, 0.5, color, 2)
            elif zone.get("zone_type") == "tripwire" or len(poly) == 2:
                if len(poly) == 2:
                    pt1, pt2 = poly[0], poly[1]
                    x1 = int(pt1[0] * w) if pt1[0] <= 1.0 else int(pt1[0])
                    y1 = int(pt1[1] * h) if pt1[1] <= 1.0 else int(pt1[1])
                    x2 = int(pt2[0] * w) if pt2[0] <= 1.0 else int(pt2[0])
                    y2 = int(pt2[1] * h) if pt2[1] <= 1.0 else int(pt2[1])

                    # Purple color in BGR: (247, 85, 168) matching #a855f7
                    tw_color = (247, 85, 168)
                    cv2.line(frame, (x1, y1), (x2, y2), tw_color, 2, cv2.LINE_AA)

                    # Endpoint circles
                    cv2.circle(frame, (x1, y1), 5, (255, 255, 255), -1, cv2.LINE_AA)
                    cv2.circle(frame, (x1, y1), 5, tw_color, 1, cv2.LINE_AA)
                    cv2.circle(frame, (x2, y2), 5, (255, 255, 255), -1, cv2.LINE_AA)
                    cv2.circle(frame, (x2, y2), 5, tw_color, 1, cv2.LINE_AA)

                    # Direction arrow at midpoint
                    dx = x2 - x1
                    dy = y2 - y1
                    seg_len = math.hypot(dx, dy)
                    dir_mode = zone.get("direction", "left_to_right")

                    if seg_len > 1e-4:
                        mx = int((x1 + x2) / 2.0)
                        my = int((y1 + y2) / 2.0)
                        arrow_len = 24.0

                        def _draw_normal_arrow(nx, ny, tag="IN"):
                            ax = int(mx + nx * arrow_len)
                            ay = int(my + ny * arrow_len)
                            cv2.arrowedLine(frame, (mx, my), (ax, ay), tw_color, 2, tipLength=0.35)
                            cv2.putText(frame, tag, (ax + (5 if nx >= 0 else -20), ay + (10 if ny >= 0 else -5)),
                                        cv2.FONT_HERSHEY_SIMPLEX, 0.4, (255, 255, 255), 1, cv2.LINE_AA)

                        if dir_mode in ("left_to_right", "forward", "in"):
                            _draw_normal_arrow(dy / seg_len, -dx / seg_len, "IN")
                        elif dir_mode in ("right_to_left", "backward", "out"):
                            _draw_normal_arrow(-dy / seg_len, dx / seg_len, "IN")
                        else:
                            # bidirectional
                            _draw_normal_arrow(dy / seg_len, -dx / seg_len, "IN")
                            _draw_normal_arrow(-dy / seg_len, dx / seg_len, "IN")

                    label_text = f"{zone.get('name', 'Tripwire')} [{dir_mode}]"
                    cv2.putText(frame, label_text, (min(x1, x2) + 5, max(15, min(y1, y2) - 8)),
                                cv2.FONT_HERSHEY_SIMPLEX, 0.45, tw_color, 1, cv2.LINE_AA)

        # 2. Render Tracked Persons
        for track_id, track in active_tracks.items():
            tx, ty, tw, th = track.bbox
            tx = max(0, tx)
            ty = max(0, ty)

            if track.is_blocked:
                pulse = 0.5 + 0.5 * math.sin(t * 6.0)
                color = (0, int(50 * pulse), int(220 + 35 * pulse))
                cv2.rectangle(frame, (tx, ty), (tx + tw, ty + th), color, 3)
                cv2.putText(frame, track.recognized_name, (tx, max(18, ty - 8)), cv2.FONT_HERSHEY_SIMPLEX, 0.55, color, 2)
            elif track.is_confirmed_unknown and track.detection_confidence >= detection_threshold:
                # PULSING RED BOUNDING BOX
                # Modulate border thickness and color intensity with sine wave
                pulse = 0.5 + 0.5 * math.sin(t * 6.0)
                thickness = 2 + int(pulse * 3)  # 2 to 5 px pulsing
                box_color = (int(30 * pulse), int(40 * pulse), int(220 + 35 * pulse)) # BGR Red

                # Draw pulsing bounding box
                cv2.rectangle(frame, (tx, ty), (tx + tw, ty + th), box_color, thickness)

                # Pulsing Unknown Banner
                label = f"Unknown Person"
                if track.confidence > 0:
                    label += f" ({int(track.confidence * 100)}%)"

                # Tag background
                (lw, lh), _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.55, 2)
                cv2.rectangle(frame, (tx, max(0, ty - 26)), (tx + lw + 14, max(0, ty)), box_color, -1)
                cv2.putText(frame, label, (tx + 7, max(0, ty - 8)),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.55, (255, 255, 255), 2)
            else:
                # GREEN BOUNDING BOX for Known/Authorized - only if confidence >= threshold
                if (track.detection_confidence >= detection_threshold and
                    track.confidence >= DISPLAY_CONFIDENCE_THRESHOLD):
                    name = track.recognized_name or "Unknown"
                    box_color = (40, 200, 60)
                    cv2.rectangle(frame, (tx, ty), (tx + tw, ty + th), box_color, 2)

                    label = f"{name}"
                    label += f" ({int(track.confidence * 100)}%)"

                    (lw, lh), _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.52, 2)
                    cv2.rectangle(frame, (tx, max(0, ty - 24)), (tx + lw + 12, max(0, ty)), box_color, -1)
                    cv2.putText(frame, label, (tx + 6, max(0, ty - 7)),
                                cv2.FONT_HERSHEY_SIMPLEX, 0.52, (0, 0, 0), 2)

        # 3. Render Optional Detections (Vehicles, Animals, Objects, Weapons)
        for opt in optional_detections:
            ox, oy, ow, oh = opt["bbox"]
            cat = opt["category"]
            track_tag = f" #{opt['track_id']}" if "track_id" in opt else ""
            lbl = f"{opt['label']}{track_tag} ({int(opt['confidence'] * 100)}%)"

            if cat == "weapon":
                c = (0, 0, 255)
            elif cat == "vehicle":
                c = (255, 140, 0)
            elif cat == "animal":
                c = (200, 80, 200)
            else:
                c = (0, 200, 255)

            cv2.rectangle(frame, (ox, oy), (ox + ow, oy + oh), c, 2)
            cv2.putText(frame, lbl, (ox + 4, max(0, oy - 6)),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.48, c, 2)

        # 4. Top Status Header HUD (fast ROI blend without full frame copy)
        top_h = min(42, h)
        top_roi = frame[0:top_h, :]
        hud_roi = top_roi.copy()
        cv2.rectangle(hud_roi, (0, 0), (w, top_h), (15, 18, 26), -1)
        cv2.addWeighted(hud_roi, 0.85, top_roi, 0.15, 0, top_roi)

        # Blinking LIVE dot
        blink = (int(t * 2.0) % 2 == 0)
        dot_color = (0, 0, 255) if blink else (100, 100, 100)
        cv2.circle(frame, (20, 21), 6, dot_color, -1)
        cv2.putText(frame, "LIVE", (32, 26), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (255, 255, 255), 2)

        # Camera & FPS & Latency
        info_str = f"{camera_name} | FPS: {self.fps} | Latency: {self.latency_ms}ms"
        cv2.putText(frame, info_str, (100, 26), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (200, 210, 225), 1)

        # Premises Status Pill
        status_color = (0, 200, 80) if self.premises_status == "SECURE" else (0, 0, 240)
        cv2.rectangle(frame, (w - 150, 8), (w - 15, 34), status_color, -1)
        cv2.putText(frame, self.premises_status, (w - 138, 26),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.55, (255, 255, 255), 2)

        return frame

    def _write_snapshot(self, filepath, frame):
        encrypt_flag = self._get_settings_dict().get("encrypt_snapshots") == "1"
        save_snapshot_image(filepath, frame, encrypt_at_rest=encrypt_flag)

    def _record_optional_detections(self, detections, camera_id, frame, zones):
        now = time.time()
        is_fresh = (self.frame_index == getattr(self.optional_detectors, "_last_detect_frame", -1))

        tracker_result = self.object_tracker.update(detections, current_time=now, is_fresh=is_fresh)

        # Synchronize backward-compatible registry and scalar ID counter
        self.optional_detection_registry = [
            track.to_dict() for track in tracker_result.active_tracks.values()
        ]
        self.next_optional_track_id = self.object_tracker._global_numeric_counter

        # 1. New confirmed tracks: fire initial snapshot, SQLite event insertion, and alert dispatch strictly ONCE
        for track in tracker_result.new_tracks:
            if not track.event_logged:
                track.event_logged = True
                timestamp = datetime.now(timezone.utc).isoformat()
                filename = f"{track.category}_{track.numeric_id}_{int(now * 1000)}.jpg"
                self._write_snapshot(SNAPSHOTS_DIR / filename, frame)
                snapshot_path = f"/static/snapshots/{filename}"
                track.snapshot_path = snapshot_path

                details = f"Detected {track.label} (Track #{track.track_id})"
                event = execute_query("""
                    INSERT INTO events (type, camera_id, track_id, confidence, snapshot_path, timestamp, status, details)
                    VALUES (?, ?, ?, ?, ?, ?, 'new', ?)
                """, (track.category, camera_id, track.numeric_id, track.confidence, snapshot_path, timestamp, details), self.db_path)

                self._dispatch_detection_alert(
                    event["lastrowid"], track.category, track.label, track.confidence,
                    snapshot_path, camera_id, track.numeric_id, timestamp
                )

        # 2. Directional Tripwire evaluation strictly on fresh detection frames
        if is_fresh:
            self._evaluate_tripwire_crossings(
                tracks=tracker_result.active_tracks,
                camera_id=camera_id,
                frame=frame,
                tracker_type="object",
                current_time=now
            )

        # 3. Clean up expired object tracks from tripwire manager
        for expired in tracker_result.expired_tracks:
            self.tripwire_manager.cleanup_track(expired.track_id, camera_id=camera_id, tracker_type="object")
            if hasattr(expired, "numeric_id") and str(expired.numeric_id) != str(expired.track_id):
                self.tripwire_manager.cleanup_track(str(expired.numeric_id), camera_id=camera_id, tracker_type="object")

        # 4. Update entry/exit zone presence for all active tracks
        for track in tracker_result.active_tracks.values():
            self._update_entry_exit_state(
                track, track.centroid, zones, track.label,
                camera_id, track.numeric_id, track.confidence, frame
            )

    def _dispatch_detection_alert(self, event_id, entity_type, label, confidence,
                                  snapshot_path, camera_id, track_id, timestamp=None):
        if not self.alert_callback or not self._notification_enabled(entity_type):
            return
        timestamp = timestamp or datetime.now(timezone.utc).isoformat()
        alert = execute_query("""
            INSERT INTO alerts (event_id, severity, status, created_at)
            VALUES (?, 'important', 'active', ?)
        """, (event_id, timestamp), self.db_path)
        self.alert_callback({
            "alert_id": alert["lastrowid"],
            "event_id": event_id,
            "type": entity_type,
            "title": f"{label} detected",
            "severity": "important",
            "confidence": confidence,
            "snapshot_path": snapshot_path,
            "timestamp": timestamp,
            "track_id": track_id,
            "camera_id": camera_id,
            "details": f"{label} detected at {confidence:.1%} confidence"
        })

    def _update_entry_exit_state(self, tracked, centroid, zones, entity_name,
                                 camera_id, track_id, confidence, frame):
        if isinstance(tracked, dict):
            presence = tracked.setdefault("zone_presence", {})
        else:
            presence = tracked.zone_presence
        for zone in zones:
            if zone.get("zone_type") != "entry_exit":
                continue
            polygon = zone.get("polygon", [])
            if len(polygon) < 3:
                continue
            is_normalized = all(0 <= point[0] <= 1 and 0 <= point[1] <= 1 for point in polygon)
            point = (centroid[0] / max(1, frame.shape[1]), centroid[1] / max(1, frame.shape[0])) if is_normalized else centroid
            inside = point_in_polygon(point[0], point[1], polygon)
            if zone["id"] not in presence:
                presence[zone["id"]] = False
                if not inside:
                    continue
            if presence[zone["id"]] == inside:
                continue

            presence[zone["id"]] = inside
            event_type = "entry" if inside else "exit"
            timestamp = datetime.now(timezone.utc).isoformat()
            filename = f"{event_type}_{track_id}_{int(time.time() * 1000)}.jpg"
            self._write_snapshot(SNAPSHOTS_DIR / filename, frame)
            execute_query("""
                INSERT INTO events (type, camera_id, track_id, confidence, snapshot_path, timestamp, status, details)
                VALUES (?, ?, ?, ?, ?, ?, 'new', ?)
            """, (
                event_type, camera_id, track_id, confidence,
                f"/static/snapshots/{filename}", timestamp,
                f"{entity_name} {('entered' if inside else 'left')} through {zone.get('name', 'entry/exit zone')}"
            ), self.db_path)

    def _fire_unknown_person_alert(self, track, camera_id, frame, face_crop=None):
        """Creates strictly ONE snapshot and ONE alert for an unknown person in front of the camera."""
        if track.alert_fired:
            return
        confidence_threshold = float(self._get_settings_dict().get(
            "detection_confidence_threshold", DETECTION_CONFIDENCE_THRESHOLD
        ))
        if track.detection_confidence < confidence_threshold:
            return

        # Check if this unknown person was already captured (e.g. if track_id reset while standing in front of camera)
        existing = self._match_existing_unknown_person(camera_id, track, frame, face_crop=face_crop)
        if existing is not None:
            track.alert_fired = True
            track.snapshot_path = existing["snapshot_path"]
            return

        track.alert_fired = True
        now = datetime.now(timezone.utc).isoformat()
        now_ts = time.time()
        ts_slug = int(now_ts * 1000)
        filename = f"unknown_track_{track.track_id}_{ts_slug}.jpg"
        filepath = SNAPSHOTS_DIR / filename
        self._write_snapshot(filepath, frame)
        track.snapshot_path = f"/static/snapshots/{filename}"

        # Register biometric & spatial signature so the same unknown person does not trigger extra snapshots
        if frame is not None and float(np.std(frame)) >= 1.0:
            h, w = frame.shape[:2]
            tx, ty, tw, th = track.bbox
            crop = face_crop
            if crop is None or crop.size == 0:
                crop = frame[max(0, ty):min(h, ty + th), max(0, tx):min(w, tx + tw)]
            self.unknown_snapshot_registry.append({
                "camera_id": camera_id,
                "track_id": track.track_id,
                "sface_emb": extract_sface_embedding(crop) if (crop is not None and crop.size > 0) else None,
                "hist": self._compute_appearance_hist(crop),
                "centroid": track.centroid,
                "snapshot_path": track.snapshot_path,
                "first_seen": now_ts,
                "last_seen": now_ts
            })

        # Insert Event
        res_ev = execute_query("""
            INSERT INTO events (type, camera_id, track_id, confidence, snapshot_path, timestamp, status, details)
            VALUES ('unknown_person', ?, ?, ?, ?, ?, 'new', ?)
        """, (camera_id, track.track_id, track.detection_confidence, track.snapshot_path, now,
              f"Unknown person confirmed at {track.detection_confidence:.1%} detection confidence (Track #{track.track_id})"),
        self.db_path)

        event_id = res_ev["lastrowid"]

        # Insert Alert
        res_al = execute_query("""
            INSERT INTO alerts (event_id, severity, status, created_at)
            VALUES (?, 'critical', 'active', ?)
        """, (event_id, now), self.db_path)

        alert_id = res_al["lastrowid"]
        self.premises_status = "ALERT"

        # Dispatch WebSocket / callback
        payload = {
            "alert_id": alert_id,
            "event_id": event_id,
            "type": "unknown_person",
            "title": "Unauthorized Person Detected",
            "severity": "critical",
            "confidence": track.detection_confidence,
            "snapshot_path": track.snapshot_path,
            "timestamp": now,
            "track_id": track.track_id,
            "details": f"Track #{track.track_id} confirmed Unknown Person."
        }
        if self.alert_callback and self._notification_enabled("unknown_person"):
            self.alert_callback(payload)
            from app.api.email_notifier import dispatch_email_alert
            dispatch_email_alert(
                title=payload["title"],
                details=payload["details"],
                severity=payload["severity"],
                snapshot_path=track.snapshot_path,
                db_path=self.db_path
            )

    def _dispatch_behavior_alert(self, b_info, camera_id, track_id, frame, person_id=None):
        """Creates event and alert for mischievous behavior or camera tampering, reusing existing track snapshot if present."""
        confidence_threshold = float(self._get_settings_dict().get(
            "detection_confidence_threshold", DETECTION_CONFIDENCE_THRESHOLD
        ))
        if float(b_info.get("confidence", 0.0)) < confidence_threshold:
            return
        if track_id and track_id in self.tracker.tracks and self.tracker.tracks[track_id].detection_confidence < confidence_threshold:
            return
        now = datetime.now(timezone.utc).isoformat()
        ts_slug = int(time.time() * 1000)
        b_type = b_info["type"]

        # If this track (or active unknown person) already has a saved snapshot on disk,
        # reuse that single snapshot instead of saving duplicate image files for the same person.
        existing_snap = None
        if track_id and track_id in self.tracker.tracks:
            existing_snap = self.tracker.tracks[track_id].snapshot_path
        if not existing_snap and self.unknown_snapshot_registry:
            for entry in reversed(self.unknown_snapshot_registry):
                if entry["camera_id"] == camera_id and (time.time() - entry["last_seen"]) <= 30.0:
                    existing_snap = entry["snapshot_path"]
                    break

        if existing_snap:
            snapshot_url = existing_snap
        else:
            filename = f"{b_type}_{track_id or 0}_{ts_slug}.jpg"
            filepath = SNAPSHOTS_DIR / filename
            self._write_snapshot(filepath, frame)
            snapshot_url = f"/static/snapshots/{filename}"
            if track_id and track_id in self.tracker.tracks:
                self.tracker.tracks[track_id].snapshot_path = snapshot_url

        person = fetch_one("SELECT block,flat_number FROM persons WHERE id=?", (person_id,), self.db_path) if person_id else None
        flat = fetch_one("SELECT id FROM flats WHERE block=? AND number=?", (person["block"], person["flat_number"]), self.db_path) if person and person.get("block") and person.get("flat_number") else None
        res_ev = execute_query("""
            INSERT INTO events (type, camera_id, track_id, confidence, snapshot_path, timestamp, status, details, person_id, flat_id)
            VALUES (?, ?, ?, ?, ?, ?, 'new', ?, ?, ?)
        """, (b_type, camera_id, track_id, b_info["confidence"], snapshot_url, now,
              ("[For human review] " if b_info.get("for_human_review") else "") + b_info["details"],
              person_id, flat["id"] if flat else None),
        self.db_path)

        event_id = res_ev["lastrowid"]

        res_al = execute_query("""
            INSERT INTO alerts (event_id, severity, status, created_at)
            VALUES (?, ?, 'active', ?)
        """, (event_id, b_info["severity"], now), self.db_path)

        alert_id = res_al["lastrowid"]
        self.premises_status = "ALERT"

        payload = {
            "alert_id": alert_id,
            "event_id": event_id,
            "type": b_type,
            "title": b_info["title"],
            "severity": b_info["severity"],
            "confidence": b_info["confidence"],
            "snapshot_path": snapshot_url,
            "timestamp": now,
            "track_id": track_id,
            "details": b_info["details"],
            "for_human_review": True
        }
        if self.alert_callback and self._notification_enabled(b_type):
            self.alert_callback(payload)
            from app.api.email_notifier import dispatch_email_alert
            dispatch_email_alert(
                title=payload["title"],
                details=payload["details"],
                severity=payload["severity"],
                snapshot_path=snapshot_url,
                person_id=person_id,
                db_path=self.db_path
            )

    def _log_known_sighting(self, track, camera_id, frame, profile):
        if track.known_event_logged:
            return None
        now = datetime.now(timezone.utc).isoformat()
        filename = f"known_person_{track.person_id}_{track.track_id}_{int(time.time() * 1000)}.jpg"
        filepath = SNAPSHOTS_DIR / filename
        self._write_snapshot(filepath, frame)
        snapshot_url = f"/static/snapshots/{filename}"
        flat = fetch_one("SELECT id FROM flats WHERE block=? AND number=?", (profile.get("block"), profile.get("flat_number")), self.db_path) if profile.get("block") and profile.get("flat_number") else None
        result = execute_query("""
            INSERT INTO events(type,camera_id,track_id,confidence,snapshot_path,timestamp,status,details,person_id,flat_id)
            VALUES('known_person',?,?,?,?,?,'new',?,?,?)
        """, (camera_id, track.track_id, track.confidence, snapshot_url, now,
              f"Recognized {profile['name']} ({profile['category']})", track.person_id, flat["id"] if flat else None), self.db_path)
        track.known_event_logged = True
        track.snapshot_path = snapshot_url
        return result["lastrowid"]

    def _sync_track_session(self, track, camera_id=1):
        """Persists and updates tracked persons and walkthroughs into track_sessions for daily activity calendar."""
        try:
            first_dt = datetime.fromtimestamp(track.first_seen_time, timezone.utc)
            last_dt = datetime.fromtimestamp(track.last_seen_time, timezone.utc)
            first_iso = first_dt.isoformat()
            last_iso = last_dt.isoformat()
            date_str = first_dt.strftime("%Y-%m-%d")
            hour_int = first_dt.hour
            duration = max(0.0, round(track.last_seen_time - track.first_seen_time, 1))

            if track.person_id:
                is_known = 1
                person_id = track.person_id
                person_name = getattr(track, "recognized_name", f"Resident #{track.person_id}")
                category = "Resident"
            else:
                is_known = 1 if getattr(track, "is_known", False) else 0
                person_id = None
                person_name = getattr(track, "recognized_name", "Unknown Visitor") if getattr(track, "is_confirmed_unknown", False) else "Visitor"
                category = "Resident" if is_known else "Visitor"

            # Check if this track session already exists for this track_id on this date
            existing = fetch_one(
                "SELECT id, is_known, person_id FROM track_sessions WHERE track_id = ? AND camera_id = ? AND date = ?",
                (track.track_id, camera_id, date_str),
                self.db_path
            )

            if not existing:
                now_str = datetime.now(timezone.utc).isoformat()
                execute_query("""
                    INSERT INTO track_sessions (
                        track_id, camera_id, person_id, person_name, is_known, category,
                        first_seen, last_seen, duration_sec, confidence, date, hour,
                        snapshot_path, created_at
                    ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """, (
                    track.track_id, camera_id, person_id, person_name, is_known, category,
                    first_iso, last_iso, duration, float(getattr(track, "confidence", 0.0) or 0.0), date_str, hour_int,
                    getattr(track, "snapshot_path", None), now_str
                ), self.db_path)
            else:
                # Update last seen and upgrade from visitor to resident if recognized later in tracking
                execute_query("""
                    UPDATE track_sessions SET
                        last_seen = ?,
                        duration_sec = ?,
                        confidence = max(confidence, ?),
                        person_id = coalesce(?, person_id),
                        person_name = CASE WHEN ? = 1 THEN ? ELSE person_name END,
                        is_known = max(is_known, ?),
                        category = CASE WHEN ? = 1 THEN 'Resident' ELSE category END,
                        snapshot_path = coalesce(snapshot_path, ?)
                    WHERE id = ?
                """, (
                    last_iso, duration, float(getattr(track, "confidence", 0.0) or 0.0),
                    person_id, is_known, person_name, is_known, is_known,
                    getattr(track, "snapshot_path", None), existing["id"]
                ), self.db_path)
        except Exception:
            pass

    def _check_staff_access(self, track, camera_id, frame):
        person = fetch_one("SELECT category,name FROM persons WHERE id=?", (track.person_id,), self.db_path)
        if not person or person["category"] != "Staff":
            return None
        rules = fetch_all("SELECT * FROM access_rules WHERE person_id=?", (track.person_id,), self.db_path)
        if not rules:
            return None
        from datetime import datetime
        local_now = datetime.now().astimezone()
        current_time = local_now.strftime("%H:%M")
        for rule in rules:
            if rule["camera_id"] is not None and rule["camera_id"] != camera_id:
                continue
            days = json.loads(rule["allowed_days_json"])
            if local_now.weekday() not in days:
                continue
            start, end = rule["start_time"], rule["end_time"]
            in_time = start <= current_time <= end if start <= end else current_time >= start or current_time <= end
            if not in_time:
                continue
            if rule["zone_id"] is not None:
                zone = fetch_one("SELECT polygon_json FROM zones WHERE id=?", (rule["zone_id"],), self.db_path)
                polygon = json.loads(zone["polygon_json"]) if zone else []
                h, w = frame.shape[:2]
                points = [(int(x * w) if x <= 1 else int(x), int(y * h) if y <= 1 else int(y)) for x, y in polygon]
                if len(points) >= 3 and cv2.pointPolygonTest(np.array(points, np.int32), track.centroid, False) < 0:
                    continue
            return None
        return {
            "type": "access_outside_window",
            "title": "Access outside permitted window",
            "confidence": track.confidence,
            "severity": "important",
            "details": f"Staff member {person['name']} was recognized outside their allowed camera, zone, day, or time window",
            "for_human_review": True
        }

    def _notification_enabled(self, alert_type):
        """Notification switches mute live delivery while retaining the audit event."""
        setting_by_type = {
            "unknown_person": "notify_unknown_person",
            "loitering": "notify_loitering",
            "restricted_zone": "notify_restricted_zone",
            "tampering": "notify_tampering",
            "animal": "notify_animal",
        }
        key = setting_by_type.get(alert_type)
        if not key:
            return True
        row = fetch_one("SELECT value FROM settings WHERE key = ?", (key,), self.db_path)
        if not row and alert_type == "animal":
            return False
        return not row or str(row["value"]).lower() in ("1", "true", "yes", "on")

    def _update_premises_status(self):
        now = time.monotonic()
        if getattr(self, "_last_status_check", 0.0) and (now - self._last_status_check) < 1.0:
            return
        self._last_status_check = now
        row = fetch_one(
            "SELECT COUNT(*) as count FROM alerts WHERE status = 'active'",
            (), self.db_path
        )
        self.active_alert_count = row["count"] if row else 0
        if self.active_alert_count > 0:
            self.premises_status = "ALERT"
        else:
            self.premises_status = "SECURE"

    def _get_camera_zones(self, camera_id):
        now = time.monotonic()
        if camera_id in self._cached_zones and (now - self._zones_cache_ts.get(camera_id, 0.0)) < 2.0:
            return self._cached_zones[camera_id]
        rows = fetch_all(
            "SELECT * FROM zones WHERE camera_id = ?",
            (camera_id,), self.db_path
        )
        zones = []
        for r in rows:
            try:
                raw_poly = json.loads(r["polygon_json"])
                if isinstance(raw_poly, dict):
                    points = raw_poly.get("points", [])
                    direction = raw_poly.get("direction", "left_to_right")
                else:
                    points = raw_poly
                    direction = "left_to_right"
                zones.append({
                    "id": r["id"],
                    "name": r["name"],
                    "zone_type": r["zone_type"],
                    "polygon": points,
                    "direction": direction,
                })
            except Exception:
                pass
        self._cached_zones[camera_id] = zones
        self._zones_cache_ts[camera_id] = now
        return zones

    def _sync_camera_tripwires(self, camera_id, zones):
        """Synchronizes TripwireManager line sensors with camera's configured database zones."""
        existing_tws = {tw.tripwire_id: tw for tw in self.tripwire_manager.list_tripwires(camera_id=camera_id)}
        current_tw_ids = set()

        for zone in zones:
            z_type = zone.get("zone_type")
            poly = zone.get("polygon", [])
            if z_type == "tripwire" or (len(poly) == 2 and z_type not in ("restricted", "loitering")):
                if len(poly) != 2:
                    continue
                tw_id = str(zone["id"])
                current_tw_ids.add(tw_id)
                direction = zone.get("direction", "left_to_right")
                try:
                    ptA = (float(poly[0][0]), float(poly[0][1]))
                    ptB = (float(poly[1][0]), float(poly[1][1]))
                    name = zone.get("name", f"Tripwire-{tw_id}")

                    existing = existing_tws.get(tw_id)
                    if (existing and existing.ptA == ptA and existing.ptB == ptB
                            and existing.entry_direction == direction and existing.name == name):
                        continue

                    tw = Tripwire(
                        tripwire_id=tw_id,
                        camera_id=camera_id,
                        ptA=ptA,
                        ptB=ptB,
                        zone_id=zone["id"],
                        entry_direction=direction,
                        name=name,
                    )
                    self.tripwire_manager.add_tripwire(tw)
                except Exception:
                    pass

        # Remove tripwires that no longer exist for this camera
        for tw_id in set(existing_tws.keys()) - current_tw_ids:
            self.tripwire_manager.remove_tripwire(tw_id)

    def _evaluate_tripwire_crossings(self, tracks, camera_id, frame, tracker_type, current_time):
        """
        Evaluates eligible tracks against directional tripwires for this camera.
        Emits events, writes snapshots, and dispatches alerts for valid crossings.
        """
        if not tracks or frame is None:
            return

        track_list = list(tracks.values()) if isinstance(tracks, dict) else list(tracks)
        eligible_tracks = []
        for track in track_list:
            history = getattr(track, "history", None)
            if not history or len(history) < 2:
                continue

            if tracker_type == "person":
                # Person eligibility (Step 3.1.6):
                # 1. Physical observation on this exact frame
                if getattr(track, "last_seen_time", None) != current_time:
                    continue
                # 2. History gap within grace period
                t0 = float(history[-2][0])
                t1 = float(history[-1][0])
                if not (0.0 <= (t1 - t0) <= self.tracker.grace_period_sec):
                    continue
                eligible_tracks.append(track)
            elif tracker_type == "object":
                # Object eligibility: at least two confirmed hits
                if getattr(track, "hits", 0) < 2:
                    continue
                eligible_tracks.append(track)
            else:
                eligible_tracks.append(track)

        if not eligible_tracks:
            return

        crossings = self.tripwire_manager.evaluate_tracks(
            eligible_tracks,
            frame_width=frame.shape[1],
            frame_height=frame.shape[0],
            camera_id=camera_id,
            current_time=current_time,
            tracker_type=tracker_type,
        )

        for crossing in crossings:
            event_type = "tripwire_entry" if crossing.direction == "IN" else "tripwire_exit"
            timestamp = datetime.now(timezone.utc).isoformat()
            ts_slug = int(time.time() * 1000)
            tw = self.tripwire_manager.get_tripwire(crossing.tripwire_id)
            tw_name = tw.name if tw else f"Tripwire #{crossing.tripwire_id}"

            track_id_val = crossing.track_id
            try:
                numeric_track_id = int(track_id_val)
            except (ValueError, TypeError):
                numeric_track_id = None

            label_name = crossing.label or crossing.category.capitalize() or "Person"
            details = f"{label_name} (Track #{crossing.track_id}) crossed {tw_name} [{crossing.direction}]"

            filename = f"tripwire_{crossing.direction.lower()}_{crossing.track_id}_{ts_slug}.jpg"
            self._write_snapshot(SNAPSHOTS_DIR / filename, frame)
            snapshot_path = f"/static/snapshots/{filename}"

            confidence_val = crossing.confidence

            event = execute_query("""
                INSERT INTO events (type, camera_id, track_id, confidence, snapshot_path, timestamp, status, details)
                VALUES (?, ?, ?, ?, ?, ?, 'new', ?)
            """, (
                event_type, camera_id, numeric_track_id, confidence_val,
                snapshot_path, timestamp, details
            ), self.db_path)

            event_id = event["lastrowid"] if event else None

            if self.alert_callback and self._notification_enabled(event_type):
                severity = "important" if crossing.direction == "IN" else "info"
                alert = execute_query("""
                    INSERT INTO alerts (event_id, severity, status, created_at)
                    VALUES (?, ?, 'active', ?)
                """, (event_id, severity, timestamp), self.db_path)

                alert_id = alert["lastrowid"] if alert else None
                self.alert_callback({
                    "alert_id": alert_id,
                    "event_id": event_id,
                    "type": event_type,
                    "title": f"Tripwire Crossing: {tw_name}",
                    "severity": severity,
                    "confidence": confidence_val,
                    "snapshot_path": snapshot_path,
                    "timestamp": timestamp,
                    "track_id": crossing.track_id,
                    "camera_id": camera_id,
                    "details": details,
                })

    def _get_settings_dict(self):
        now = time.monotonic()
        if self._cached_settings and (now - self._settings_cache_ts) < 1.5:
            return self._cached_settings
        rows = fetch_all("SELECT key, value FROM settings", (), self.db_path)
        self._cached_settings = {r["key"]: r["value"] for r in rows}
        self._settings_cache_ts = now
        return self._cached_settings

    def retrain_model(self, progress_callback=None):
        """
        Hot-swap retraining:
        Gathers face samples from DB, trains HOG -> PCA -> MLPClassifier,
        and atomically hot-swaps the model with zero downtime.
        """
        progress_callback = progress_callback or (lambda percent, epoch=0, message="": None)
        progress_callback(5, 0, "Loading consented people and samples")
        persons = fetch_all("SELECT * FROM persons WHERE consent=1 AND status='active' AND enrollment_status!='training_failed'", (), self.db_path)

        X_faces = []
        y_labels = []
        label_names = {}

        sample_total = 0
        for p in persons:
            pid = p["id"]
            pname = p["name"]
            label_names[pid] = pname
            samples = fetch_all("SELECT * FROM face_samples WHERE person_id = ?", (pid,), self.db_path)
            for s in samples:
                img_p = s["image_path"]
                if not os.path.exists(img_p):
                    alt_sample = SAMPLES_DIR / f"person_{pid}" / os.path.basename(img_p)
                    if alt_sample.exists():
                        img_p = str(alt_sample)
                if os.path.exists(img_p):
                    img = cv2.imread(img_p)
                    if img is not None:
                        prep = preprocess_face(img)
                        if prep is not None:
                            X_faces.append(prep)
                            y_labels.append(pid)
                            sample_total += 1

        progress_callback(15, 0, f"Preparing {sample_total} face samples")

        # Deleting the last enrolled identity must also activate an empty model,
        # so a deleted class cannot return from an old in-memory recognizer.
        if len(X_faces) == 0:
            new_recog = SafeWatchFaceRecognizer(
                confidence_threshold=self.recognizer.confidence_threshold,
                pca_distance_threshold=self.recognizer.pca_distance_threshold)
            train_res = {"pca_components": 0}
        elif len(X_faces) < 2:
            return {"success": False, "message": "Need at least two quality-accepted face samples to train model."}
        else:
            new_recog = SafeWatchFaceRecognizer(
                confidence_threshold=self.recognizer.confidence_threshold,
                pca_distance_threshold=self.recognizer.pca_distance_threshold)
            try:
                train_res = new_recog.fit(X_faces, y_labels, label_names=label_names)
            except Exception as exc:
                return {"success": False, "message": f"Model training failed: {exc}"}

        progress_callback(75, int(getattr(new_recog.mlp, "n_iter_", 0) or 0), "Validating model and recalibrating open-set thresholds")
        minimum_accuracy = float((self._get_settings_dict().get("minimum_model_validation_accuracy") or "0") or 0)
        if X_faces and new_recog.validation_accuracy < minimum_accuracy:
            return {"success": False, "message": f"Validation accuracy {new_recog.validation_accuracy:.1f}% is below the configured minimum {minimum_accuracy:.1f}%"}

        # Increment version
        prev_model = fetch_one("SELECT MAX(version) as max_v FROM models", (), self.db_path)
        new_version = (prev_model["max_v"] or 0) + 1 if prev_model else 1
        new_recog.model_version = new_version

        progress_callback(88, int(getattr(new_recog.mlp, "n_iter_", 0) or 0), "Saving a versioned model")
        # Save a complete model to a temporary path and atomically rename it.
        model_filename = f"model_v{new_version}.pkl"
        model_path = str(MODELS_DIR / model_filename)
        temp_path = model_path + ".tmp"
        try:
            new_recog.save(temp_path)
            os.replace(temp_path, model_path)
        except Exception as exc:
            try:
                os.remove(temp_path)
            except OSError:
                pass
            return {"success": False, "message": f"Could not persist model file: {exc}"}

        now = datetime.now(timezone.utc).isoformat()
        try:
            with get_db(self.db_path) as conn:
                conn.execute("UPDATE models SET status='archived' WHERE status='active'")
                conn.execute("""
                    INSERT INTO models (version,accuracy,path,classes_json,created_at,people_count,
                      sample_count,pca_components,validation_accuracy,status)
                    VALUES(?,?,?,?,?,?,?,?,?,'active')
                """, (new_version, new_recog.accuracy, model_path, json.dumps(label_names), now,
                      len(new_recog.classes), sample_total, int(train_res.get("pca_components") or 0),
                      new_recog.validation_accuracy))
        except Exception as exc:
            try:
                os.remove(model_path)
            except OSError:
                pass
            return {"success": False, "message": f"Could not record model version: {exc}"}

        # Hot-swap atomically
        with self.lock:
            self.recognizer = new_recog

        progress_callback(100, int(getattr(new_recog.mlp, "n_iter_", 0) or 0), "Model activated")

        return {
            "success": True,
            "version": new_version,
            "accuracy": new_recog.accuracy,
            "n_samples": len(X_faces),
            "n_classes": len(new_recog.classes),
            "pca_components": train_res.get("pca_components"),
            "validation_accuracy": new_recog.validation_accuracy,
            "sample_count": sample_total
        }
