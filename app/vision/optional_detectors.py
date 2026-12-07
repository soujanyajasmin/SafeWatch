import os
import time
import threading
import logging
from pathlib import Path
import cv2
import numpy as np
from app.config import MODELS_DIR

logger = logging.getLogger(__name__)

# Standard 80 COCO Dataset Class Names (index 0 to 79)
COCO_CLASSES = (
    "person", "bicycle", "car", "motorcycle", "airplane", "bus", "train", "truck", "boat", "traffic light",
    "fire hydrant", "stop sign", "parking meter", "bench", "bird", "cat", "dog", "horse", "sheep", "cow",
    "elephant", "bear", "zebra", "giraffe", "backpack", "umbrella", "handbag", "tie", "suitcase", "frisbee",
    "skis", "snowboard", "sports ball", "kite", "baseball bat", "baseball glove", "skateboard", "surfboard", "tennis racket", "bottle",
    "wine glass", "cup", "fork", "knife", "spoon", "bowl", "banana", "apple", "sandwich", "orange",
    "broccoli", "carrot", "hot dog", "pizza", "donut", "cake", "chair", "couch", "potted plant", "bed",
    "dining table", "toilet", "tv", "laptop", "mouse", "remote", "keyboard", "cell phone", "microwave", "oven",
    "toaster", "sink", "refrigerator", "book", "clock", "vase", "scissors", "teddy bear", "hair drier", "toothbrush"
)

# Configured Target Categories mapped directly to official COCO labels
VEHICLE_CLASSES = {'bicycle', 'car', 'motorcycle', 'airplane', 'bus', 'train', 'truck', 'boat'}
ANIMAL_CLASSES = {'bird', 'cat', 'dog', 'horse', 'sheep', 'cow', 'elephant', 'bear', 'zebra', 'giraffe'}
OBJECT_CLASSES = {'backpack', 'umbrella', 'handbag', 'tie', 'suitcase', 'bottle', 'cup', 'fork', 'knife', 'spoon', 'bowl'}
WEAPON_CLASSES = {'knife', 'scissors'}


class OptionalDetectorsManager:
    """
    Lightweight, CPU-friendly OpenCV DNN object detector for SafeWatch.
    Supports:
      - Vehicles (cars, trucks, motorcycles, bicycles, buses)
      - Animals (dogs, cats, wildlife)
      - Objects / Packages (backpacks, suitcases, handbags, bottles)
      - Weapons (knife, scissors - flagged for human review)

    Strict compliance: NO demographic, age, gender, or ethnic detection.
    Runs via OpenCV native DNN module (ONNX runtime / CPU) with frame-interval caching
    to guarantee zero streaming delay and high framerates.
    """

    DEFAULT_CONF_THRESHOLD = 0.40
    DEFAULT_NMS_THRESHOLD = 0.45
    DEFAULT_INPUT_SIZE = (640, 640)
    PROCESS_EVERY_N_FRAMES = 4

    def __init__(
        self,
        model_path=None,
        conf_threshold=0.40,
        nms_threshold=0.45,
        input_size=(640, 640),
        auto_load=True
    ):
        self.conf_threshold = conf_threshold
        self.nms_threshold = nms_threshold
        self.input_size = input_size
        self.model_path = None
        self.model_name = "None"
        self.net = None
        self.is_loaded = False
        self.status = "uninitialized"
        self.error_message = None
        self.last_latency_ms = 0.0

        self._cached_results = []
        self._last_detect_frame = -1
        self._lock = threading.Lock()
        self._grid_cache = {}

        if auto_load:
            self.load_model(model_path)

    def _resolve_model_path(self, explicit_path=None):
        """Resolves existing ONNX object detection model in SafeWatch models directories."""
        if explicit_path is not None:
            p = Path(explicit_path)
            return p if p.exists() else None

        # Candidate locations in priority order
        candidates = [
            MODELS_DIR / "dl" / "object_detection_yolox_2022nov.onnx",
            MODELS_DIR / "dl" / "yolov8n.onnx",
            MODELS_DIR / "object_detection_yolox_2022nov.onnx",
            MODELS_DIR / "yolov8n.onnx",
        ]

        for cand in candidates:
            if cand.exists() and cand.stat().st_size > 1024:
                return cand

        return None

    def load_model(self, model_path=None):
        """
        Loads the ONNX model using OpenCV DNN on CPU.
        Never silently swallows errors; records detailed diagnostic state.
        """
        resolved = self._resolve_model_path(model_path)
        with self._lock:
            if not resolved or not resolved.exists():
                self.net = None
                self.is_loaded = False
                self.status = "unavailable"
                self.model_path = resolved
                self.model_name = "None"
                self.error_message = f"Model file not found: {model_path or 'checked standard locations'}"
                logger.warning(f"[SafeWatch OptionalDetectors] {self.error_message}")
                return False

            try:
                self.status = "loading"
                net = cv2.dnn.readNet(str(resolved))
                net.setPreferableBackend(cv2.dnn.DNN_BACKEND_OPENCV)
                net.setPreferableTarget(cv2.dnn.DNN_TARGET_CPU)

                self.net = net
                self.model_path = resolved
                self.model_name = resolved.name
                self.is_loaded = True
                self.status = "ready"
                self.error_message = None
                logger.info(f"[SafeWatch OptionalDetectors] Loaded OpenCV DNN model: {self.model_name}")
                return True
            except Exception as e:
                self.net = None
                self.is_loaded = False
                self.status = "error"
                self.error_message = f"OpenCV DNN load failure for {resolved}: {e}"
                logger.error(f"[SafeWatch OptionalDetectors] {self.error_message}")
                return False

    def get_status(self):
        """Returns diagnostics for system health reporting and monitoring."""
        return {
            "loaded": self.is_loaded,
            "status": self.status,
            "model_name": self.model_name,
            "model_path": str(self.model_path) if self.model_path else None,
            "input_size": list(self.input_size),
            "confidence_threshold": self.conf_threshold,
            "nms_threshold": self.nms_threshold,
            "error": self.error_message,
            "last_latency_ms": self.last_latency_ms,
            "supported_classes_count": len(COCO_CLASSES),
        }

    def _get_grid_strides(self, target_w, target_h, strides=(8, 16, 32)):
        """Generates and caches grid-stride offsets for anchor-free YOLOX decoding."""
        key = (target_w, target_h, tuple(strides))
        if key in self._grid_cache:
            return self._grid_cache[key]

        grid_strides = []
        for stride in strides:
            num_grid_y = target_h // stride
            num_grid_x = target_w // stride
            for g1 in range(num_grid_y):
                for g0 in range(num_grid_x):
                    grid_strides.append((g0, g1, stride))
        arr = np.array(grid_strides, dtype=np.float32)
        self._grid_cache[key] = arr
        return arr

    def preprocess(self, frame):
        """
        Preprocesses BGR image to OpenCV DNN blob:
        Resizes to target dimensions, swaps RB to RGB, and extracts scale factors.
        """
        orig_h, orig_w = frame.shape[:2]
        target_w, target_h = self.input_size
        scale_x = orig_w / float(target_w)
        scale_y = orig_h / float(target_h)

        blob = cv2.dnn.blobFromImage(
            frame,
            scalefactor=1.0,
            size=(target_w, target_h),
            mean=(0, 0, 0),
            swapRB=True,
            crop=False
        )
        return blob, scale_x, scale_y

    def decode_predictions(self, output, orig_w, orig_h, scale_x, scale_y, conf_threshold):
        """
        Decodes raw network tensor outputs into bounding boxes, scores, and class IDs.
        Supports both YOLOX-style (1, N, 85) anchor-free and YOLOv8-style (1, 84, N) formats.
        """
        if output is None or output.size == 0:
            return [], [], []

        # Remove batch dim if present
        if output.ndim == 3 and output.shape[0] == 1:
            arr = output[0]
        else:
            arr = output

        # Handle YOLOv8 format: shape (84, N) -> transpose to (N, 84)
        if arr.ndim == 2 and arr.shape[0] < arr.shape[1] and arr.shape[0] in (84, 85):
            arr = arr.T

        if arr.ndim != 2 or arr.shape[0] == 0:
            return [], [], []

        num_anchors, num_features = arr.shape
        target_w, target_h = self.input_size

        boxes = []
        confidences = []
        class_ids = []

        # Case 1: YOLOX format with 85 features [cx, cy, w, h, obj_conf, 80 class probs]
        if num_features == 85:
            gs = self._get_grid_strides(target_w, target_h)
            if len(gs) == num_anchors:
                # Decoded box centers and sizes from anchor-free strides
                cx = (arr[:, 0] + gs[:, 0]) * gs[:, 2]
                cy = (arr[:, 1] + gs[:, 1]) * gs[:, 2]
                w = np.exp(np.clip(arr[:, 2], -10.0, 10.0)) * gs[:, 2]
                h = np.exp(np.clip(arr[:, 3], -10.0, 10.0)) * gs[:, 2]

                # Objectness and class probabilities
                obj_conf = arr[:, 4]
                class_probs = arr[:, 5:85]
                scores = obj_conf[:, None] * class_probs

                best_cls = np.argmax(scores, axis=1)
                best_scores = scores[np.arange(num_anchors), best_cls]

                qualifying = np.where(best_scores >= conf_threshold)[0]
                for idx in qualifying:
                    score = float(best_scores[idx])
                    cls_id = int(best_cls[idx])

                    # Rescale to original frame resolution
                    x1 = int(round((cx[idx] - w[idx] / 2.0) * scale_x))
                    y1 = int(round((cy[idx] - h[idx] / 2.0) * scale_y))
                    bw = int(round(w[idx] * scale_x))
                    bh = int(round(h[idx] * scale_y))

                    # Bounding box constraints
                    x1 = max(0, min(orig_w - 1, x1))
                    y1 = max(0, min(orig_h - 1, y1))
                    bw = max(1, min(orig_w - x1, bw))
                    bh = max(1, min(orig_h - y1, bh))

                    boxes.append([x1, y1, bw, bh])
                    confidences.append(score)
                    class_ids.append(cls_id)

                return boxes, confidences, class_ids

        # Case 2: YOLOv8 format with 84 features [cx, cy, w, h, 80 class scores]
        if num_features >= 84:
            cx = arr[:, 0]
            cy = arr[:, 1]
            w = arr[:, 2]
            h = arr[:, 3]
            class_scores = arr[:, 4:84]

            best_cls = np.argmax(class_scores, axis=1)
            best_scores = class_scores[np.arange(num_anchors), best_cls]

            qualifying = np.where(best_scores >= conf_threshold)[0]
            for idx in qualifying:
                score = float(best_scores[idx])
                cls_id = int(best_cls[idx])

                # Normalized vs pixel values
                if cx.max() <= 1.5:
                    x1 = int(round((cx[idx] - w[idx] / 2.0) * orig_w))
                    y1 = int(round((cy[idx] - h[idx] / 2.0) * orig_h))
                    bw = int(round(w[idx] * orig_w))
                    bh = int(round(h[idx] * orig_h))
                else:
                    x1 = int(round((cx[idx] - w[idx] / 2.0) * scale_x))
                    y1 = int(round((cy[idx] - h[idx] / 2.0) * scale_y))
                    bw = int(round(w[idx] * scale_x))
                    bh = int(round(h[idx] * scale_y))

                x1 = max(0, min(orig_w - 1, x1))
                y1 = max(0, min(orig_h - 1, y1))
                bw = max(1, min(orig_w - x1, bw))
                bh = max(1, min(orig_h - y1, bh))

                boxes.append([x1, y1, bw, bh])
                confidences.append(score)
                class_ids.append(cls_id)

            return boxes, confidences, class_ids

        return [], [], []

    def apply_nms(self, boxes, confidences, class_ids, nms_threshold):
        """Filters redundant overlapping boxes using class-aware OpenCV NMSBoxes."""
        if not boxes:
            return [], [], []

        kept = []
        unique_classes = sorted(set(class_ids))
        for cls in unique_classes:
            cls_indices = [i for i, c in enumerate(class_ids) if c == cls]
            cls_boxes = [boxes[i] for i in cls_indices]
            cls_confs = [confidences[i] for i in cls_indices]

            indices = cv2.dnn.NMSBoxes(
                cls_boxes,
                cls_confs,
                score_threshold=0.0,
                nms_threshold=nms_threshold
            )
            if len(indices) == 0:
                continue

            for local_idx in np.array(indices).flatten():
                orig_idx = cls_indices[int(local_idx)]
                kept.append(orig_idx)

        kept.sort(key=lambda i: confidences[i], reverse=True)
        filtered_boxes = [boxes[i] for i in kept]
        filtered_confs = [confidences[i] for i in kept]
        filtered_classes = [class_ids[i] for i in kept]
        return filtered_boxes, filtered_confs, filtered_classes

    def format_detections(
        self,
        boxes,
        confidences,
        class_ids,
        enable_vehicle=False,
        enable_animal=False,
        enable_object=False,
        enable_weapon=False
    ):
        """
        Formats detections into SafeWatch standard dictionaries:
        Matches category toggles and flags weapons for human review.
        """
        results = []
        for box, conf, cls_id in zip(boxes, confidences, class_ids):
            label = COCO_CLASSES[cls_id] if 0 <= cls_id < len(COCO_CLASSES) else "unknown"

            # Check category matches
            if enable_weapon and label in WEAPON_CLASSES:
                results.append({
                    "bbox": tuple(box),
                    "category": "weapon",
                    "label": f"Potential Weapon ({label})",
                    "confidence": float(conf),
                    "for_human_review": True,
                    "class_id": cls_id
                })
            elif enable_vehicle and label in VEHICLE_CLASSES:
                results.append({
                    "bbox": tuple(box),
                    "category": "vehicle",
                    "label": label.capitalize(),
                    "confidence": float(conf),
                    "for_human_review": False,
                    "class_id": cls_id
                })
            elif enable_animal and label in ANIMAL_CLASSES:
                results.append({
                    "bbox": tuple(box),
                    "category": "animal",
                    "label": label.capitalize(),
                    "confidence": float(conf),
                    "for_human_review": False,
                    "class_id": cls_id
                })
            elif enable_object and label in OBJECT_CLASSES:
                results.append({
                    "bbox": tuple(box),
                    "category": "object",
                    "label": label.capitalize(),
                    "confidence": float(conf),
                    "for_human_review": False,
                    "class_id": cls_id
                })

        return results

    def detect(
        self,
        frame,
        enable_vehicle=False,
        enable_animal=False,
        enable_object=False,
        enable_weapon=False,
        frame_count=0,
        confidence_threshold=None,
        nms_threshold=None
    ):
        """
        Main detection entrypoint called from vision pipeline:
        - Evaluates only when at least one optional category is active.
        - Runs once every N frames, serving cached results between frames.
        - Calibrates confidence thresholds to realistic object detection ranges (0.35 - 0.50).
        """
        if not (enable_vehicle or enable_animal or enable_object or enable_weapon):
            return []

        # Return cached results if between sample frames
        if frame_count > 0 and (frame_count - self._last_detect_frame) < self.PROCESS_EVERY_N_FRAMES:
            return self._cached_results

        if not self.is_loaded or self.net is None:
            return self._cached_results

        # Calibrate confidence threshold:
        # If passed confidence is None or an inherited legacy face threshold (> 0.80),
        # use the calibrated object detection default (0.40).
        if confidence_threshold is None or confidence_threshold > 0.80:
            effective_conf = self.conf_threshold
        else:
            effective_conf = float(confidence_threshold)

        effective_nms = float(nms_threshold) if nms_threshold is not None else self.nms_threshold

        t0 = time.perf_counter()
        self._last_detect_frame = frame_count

        try:
            orig_h, orig_w = frame.shape[:2]
            blob, scale_x, scale_y = self.preprocess(frame)

            with self._lock:
                self.net.setInput(blob)
                output = self.net.forward()

            raw_boxes, raw_confs, raw_classes = self.decode_predictions(
                output, orig_w, orig_h, scale_x, scale_y, conf_threshold=effective_conf
            )

            nms_boxes, nms_confs, nms_classes = self.apply_nms(
                raw_boxes, raw_confs, raw_classes, nms_threshold=effective_nms
            )

            results = self.format_detections(
                nms_boxes, nms_confs, nms_classes,
                enable_vehicle=enable_vehicle,
                enable_animal=enable_animal,
                enable_object=enable_object,
                enable_weapon=enable_weapon
            )

            self._cached_results = results
            self.last_latency_ms = round((time.perf_counter() - t0) * 1000.0, 2)
            return results

        except Exception as e:
            logger.error(f"[SafeWatch OptionalDetectors] Inference error: {e}")
            self.error_message = f"Inference error: {e}"
            return self._cached_results
