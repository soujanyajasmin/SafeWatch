import os
import cv2
import numpy as np
from app.config import CASCADES_DIR, MODELS_DIR

YUNET_MODEL_PATH = MODELS_DIR / "dl" / "face_detection_yunet_2023mar.onnx"

class CascadeDetector:
    """
    OpenCV Hybrid Face (YuNet Deep CNN + Haar Cascade) and Person Detector.
    Supports tunable scaleFactor and minNeighbors, 5-point landmark detection
    via YuNet ONNX, and body detection when a face turns away.
    """
    def __init__(self, scale_factor=1.1, min_neighbors=5, use_yunet=True):
        self.scale_factor = scale_factor
        self.min_neighbors = min_neighbors
        self.use_yunet = use_yunet

        # Load cascades
        self.face_cascade = self._load_cascade("haarcascade_frontalface_default.xml")
        self.body_cascade = self._load_cascade("haarcascade_fullbody.xml")
        self.upper_cascade = self._load_cascade("haarcascade_upperbody.xml")
        self.eye_cascade = self._load_cascade("haarcascade_eye.xml")

        # Load YuNet Deep CNN 5-Point Landmark Face Detector if available
        self.yunet = None
        if self.use_yunet and YUNET_MODEL_PATH.exists() and hasattr(cv2, "FaceDetectorYN"):
            try:
                self.yunet = cv2.FaceDetectorYN.create(
                    str(YUNET_MODEL_PATH), "", (320, 320), 0.65, 0.3, 5000
                )
            except Exception:
                self.yunet = None

        # Fallback HOG people detector (built into OpenCV)
        self.hog_person_detector = cv2.HOGDescriptor()
        self.hog_person_detector.setSVMDetector(cv2.HOGDescriptor_getDefaultPeopleDetector())

    def _load_cascade(self, filename: str):
        # 1. Try bundled data directory
        bundled = CASCADES_DIR / filename
        if bundled.exists():
            cas = cv2.CascadeClassifier(str(bundled))
            if not cas.empty():
                return cas

        # 2. Try cv2.data.haarcascades
        cv2_path = os.path.join(getattr(cv2.data, "haarcascades", ""), filename)
        if os.path.exists(cv2_path):
            cas = cv2.CascadeClassifier(cv2_path)
            if not cas.empty():
                return cas

        return None

    def detect_faces(self, gray_frame, scale_factor=None, min_neighbors=None):
        """
        High-performance face detector.
        Prioritizes YuNet Deep CNN (fast ONNX ~18ms) when available,
        falling back to fast downsampled Haar Cascade (~20ms).
        """
        results = []

        # 1. High-speed YuNet Deep CNN (preferred: accurate, robust, fast)
        if self.use_yunet and self.yunet is not None:
            yunet_det = self.detect_yunet_landmarks(gray_frame)
            for det in yunet_det:
                x, y, w, h = int(max(0, det[0])), int(max(0, det[1])), int(det[2]), int(det[3])
                if w >= 28 and h >= 28:
                    results.append((x, y, w, h))
            return results

        # 2. Fast downsampled Haar Cascade fallback (used when YuNet is unavailable)
        if self.face_cascade is not None and not self.face_cascade.empty():
            sf = scale_factor or max(1.15, self.scale_factor)
            mn = min_neighbors or self.min_neighbors
            h_orig, w_orig = gray_frame.shape[:2]
            target_w = 320
            target_h = int(h_orig * (target_w / max(1, w_orig)))
            scale_x = w_orig / float(target_w)
            scale_y = h_orig / float(target_h)

            small_gray = cv2.resize(gray_frame, (target_w, target_h), interpolation=cv2.INTER_NEAREST)
            faces = self.face_cascade.detectMultiScale(
                small_gray,
                scaleFactor=sf,
                minNeighbors=mn,
                minSize=(20, 20)
            )
            for (x, y, w, h) in faces:
                results.append((
                    int(x * scale_x),
                    int(y * scale_y),
                    int(w * scale_x),
                    int(h * scale_y)
                ))

        return results

    def detect_faces_with_confidence(self, gray_frame, min_confidence=0.975):
        """Returns face boxes and detector scores when YuNet is available."""
        if self.use_yunet and self.yunet is not None:
            detections = []
            for row in self.detect_yunet_landmarks(gray_frame):
                score = float(row[14])
                x, y, w, h = int(max(0, row[0])), int(max(0, row[1])), int(row[2]), int(row[3])
                if score >= min_confidence and w >= 28 and h >= 28:
                    detections.append(((x, y, w, h), score))
            return detections
        return [(box, None) for box in self.detect_faces(gray_frame)]

    def detect_yunet_landmarks(self, frame):
        """Runs YuNet Deep CNN detector returning 15-element rows [x, y, w, h, 5*(lx, ly), score]."""
        if self.yunet is None:
            return []
        try:
            bgr = cv2.cvtColor(frame, cv2.COLOR_GRAY2BGR) if frame.ndim == 2 else frame
            h, w = bgr.shape[:2]
            self.yunet.setInputSize((w, h))
            _, dets = self.yunet.detect(bgr)
            if dets is None or len(dets) == 0:
                return []
            return [row for row in dets]
        except Exception:
            return []

    def detect_persons(self, frame, gray_frame=None, has_faces=False):
        """
        Fast body/person detection. If faces were already found, person bounds
        are anchored directly from faces, completely bypassing expensive full-body scans.
        """
        if has_faces:
            return []

        if gray_frame is None:
            gray_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)

        persons = []
        h_orig, w_orig = frame.shape[:2]
        target_w = 320
        target_h = int(h_orig * (target_w / max(1, w_orig)))
        scale_x = w_orig / float(target_w)
        scale_y = h_orig / float(target_h)
        small_frame = cv2.resize(frame, (target_w, target_h), interpolation=cv2.INTER_NEAREST)

        # Fast HOG scan with stride 16 on downscaled image
        try:
            boxes, _ = self.hog_person_detector.detectMultiScale(
                small_frame,
                winStride=(16, 16),
                padding=(4, 4),
                scale=1.2
            )
            for (x, y, w, h) in boxes:
                persons.append((
                    int(x * scale_x),
                    int(y * scale_y),
                    int(w * scale_x),
                    int(h * scale_y)
                ))
        except Exception:
            pass

        return persons

    def detect_eyes(self, gray_face_crop):
        """Detects eyes within a face crop."""
        if self.eye_cascade is None or self.eye_cascade.empty():
            return []
        eyes = self.eye_cascade.detectMultiScale(
            gray_face_crop,
            scaleFactor=1.1,
            minNeighbors=3,
            minSize=(15, 15)
        )
        return [(int(x), int(y), int(w), int(h)) for (x, y, w, h) in eyes]
