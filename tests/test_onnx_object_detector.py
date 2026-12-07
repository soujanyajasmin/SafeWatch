import os
import sys
import time
from pathlib import Path
import numpy as np
import pytest
import cv2

ROOT_DIR = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT_DIR))

from app.vision.optional_detectors import (
    OptionalDetectorsManager,
    COCO_CLASSES,
    VEHICLE_CLASSES,
    ANIMAL_CLASSES,
    OBJECT_CLASSES,
    WEAPON_CLASSES
)
from app.vision.detector import CascadeDetector
from app.config import MODELS_DIR


class TestONNXObjectDetector:
    """Focused test suite for M7.1 Lightweight ONNX Object Detector."""

    def test_manager_initialization_and_status(self):
        manager = OptionalDetectorsManager(auto_load=False)
        assert manager.is_loaded is False
        assert manager.status == "uninitialized"
        assert len(COCO_CLASSES) == 80
        assert "car" in VEHICLE_CLASSES
        assert "dog" in ANIMAL_CLASSES
        assert "backpack" in OBJECT_CLASSES
        assert "knife" in WEAPON_CLASSES
        assert "person" not in VEHICLE_CLASSES

        status = manager.get_status()
        assert status["loaded"] is False
        assert status["status"] == "uninitialized"
        assert status["supported_classes_count"] == 80
        assert status["input_size"] == [640, 640]

    def test_unavailable_model_behavior(self, tmp_path):
        fake_path = tmp_path / "non_existent_model.onnx"
        manager = OptionalDetectorsManager(model_path=fake_path, auto_load=True)

        assert manager.is_loaded is False
        assert manager.status == "unavailable"
        assert manager.error_message is not None
        assert "Model file not found" in manager.error_message

        # detect() should return empty list gracefully and not crash
        dummy_frame = np.zeros((480, 640, 3), dtype=np.uint8)
        results = manager.detect(dummy_frame, enable_vehicle=True)
        assert results == []

    def test_model_loading_actual_onnx(self):
        model_path = MODELS_DIR / "dl" / "object_detection_yolox_2022nov.onnx"
        if not model_path.exists():
            pytest.skip(f"Model file {model_path} not found")

        manager = OptionalDetectorsManager(model_path=model_path, auto_load=True)
        assert manager.is_loaded is True
        assert manager.status == "ready"
        assert manager.model_name == "object_detection_yolox_2022nov.onnx"
        assert manager.error_message is None

        status = manager.get_status()
        assert status["loaded"] is True
        assert status["status"] == "ready"

    def test_preprocessing(self):
        manager = OptionalDetectorsManager(input_size=(416, 416), auto_load=False)
        frame = np.full((720, 1280, 3), 100, dtype=np.uint8)

        blob, scale_x, scale_y = manager.preprocess(frame)
        assert blob.shape == (1, 3, 416, 416)
        assert blob.dtype == np.float32
        assert abs(scale_x - (1280.0 / 416.0)) < 1e-4
        assert abs(scale_y - (720.0 / 416.0)) < 1e-4

    def test_decode_predictions_yolox_format(self):
        manager = OptionalDetectorsManager(input_size=(416, 416), auto_load=False)
        target_w, target_h = 416, 416
        gs = manager._get_grid_strides(target_w, target_h)
        num_anchors = len(gs)

        # Create synthetic output tensor (1, num_anchors, 85)
        raw_out = np.zeros((1, num_anchors, 85), dtype=np.float32)

        # Plant a detection at anchor index 50:
        # raw_x=0.0, raw_y=0.0, raw_w=2.0, raw_h=2.0
        # obj_conf=0.95
        # class_id 2 ("car"): prob=0.90
        raw_out[0, 50, 0] = 0.5  # raw_x
        raw_out[0, 50, 1] = 0.5  # raw_y
        raw_out[0, 50, 2] = 1.0  # raw_w
        raw_out[0, 50, 3] = 1.0  # raw_h
        raw_out[0, 50, 4] = 0.95  # obj_conf
        raw_out[0, 50, 5 + 2] = 0.90  # car prob (total score: 0.95 * 0.90 = 0.855)

        boxes, confs, cls_ids = manager.decode_predictions(
            raw_out, orig_w=640, orig_h=480, scale_x=640.0 / 416.0, scale_y=480.0 / 416.0, conf_threshold=0.40
        )

        assert len(boxes) == 1
        assert len(confs) == 1
        assert len(cls_ids) == 1
        assert cls_ids[0] == 2  # car
        assert abs(confs[0] - 0.855) < 1e-3
        assert len(boxes[0]) == 4
        assert boxes[0][2] > 0 and boxes[0][3] > 0

    def test_decode_predictions_yolov8_format(self):
        manager = OptionalDetectorsManager(input_size=(416, 416), auto_load=False)
        num_anchors = 100

        # YOLOv8 format: shape (1, 84, num_anchors)
        raw_out = np.zeros((1, 84, num_anchors), dtype=np.float32)

        # Plant a detection at index 10: class 16 ("dog")
        # normalized box: cx=0.5, cy=0.5, w=0.2, h=0.3, score=0.88
        raw_out[0, 0, 10] = 0.5
        raw_out[0, 1, 10] = 0.5
        raw_out[0, 2, 10] = 0.2
        raw_out[0, 3, 10] = 0.3
        raw_out[0, 4 + 16, 10] = 0.88  # dog score

        boxes, confs, cls_ids = manager.decode_predictions(
            raw_out, orig_w=640, orig_h=480, scale_x=1.0, scale_y=1.0, conf_threshold=0.40
        )

        assert len(boxes) == 1
        assert cls_ids[0] == 16  # dog
        assert abs(confs[0] - 0.88) < 1e-3
        # Check box center: cx=0.5*640=320, w=0.2*640=128 -> x1=320 - 64 = 256
        assert abs(boxes[0][0] - 256) <= 2
        assert abs(boxes[0][2] - 128) <= 2

    def test_confidence_filtering(self):
        manager = OptionalDetectorsManager(input_size=(416, 416), auto_load=False)
        gs = manager._get_grid_strides(416, 416)
        num_anchors = len(gs)
        raw_out = np.zeros((1, num_anchors, 85), dtype=np.float32)

        # Anchor 10: low score (0.25)
        raw_out[0, 10, 4] = 0.5
        raw_out[0, 10, 5 + 2] = 0.5  # 0.5 * 0.5 = 0.25

        # Anchor 20: high score (0.72)
        raw_out[0, 20, 4] = 0.9
        raw_out[0, 20, 5 + 2] = 0.8  # 0.9 * 0.8 = 0.72

        boxes, confs, cls_ids = manager.decode_predictions(
            raw_out, orig_w=640, orig_h=480, scale_x=1.0, scale_y=1.0, conf_threshold=0.40
        )

        assert len(boxes) == 1
        assert abs(confs[0] - 0.72) < 1e-3

    def test_nms_deduplication(self):
        manager = OptionalDetectorsManager(auto_load=False)
        # Two heavily overlapping boxes
        boxes = [[100, 100, 50, 50], [102, 101, 48, 49], [300, 300, 60, 60]]
        confs = [0.90, 0.85, 0.75]
        classes = [2, 2, 2]

        filtered_b, filtered_c, filtered_cls = manager.apply_nms(
            boxes, confs, classes, nms_threshold=0.45
        )

        # The two overlapping boxes should merge to 1; distinct box remains
        assert len(filtered_b) == 2
        assert filtered_c[0] == 0.90
        assert filtered_c[1] == 0.75

    def test_yolox_640_grid_anchor_count(self):
        manager = OptionalDetectorsManager(auto_load=False)
        gs = manager._get_grid_strides(640, 640)
        # 80*80 + 40*40 + 20*20 = 6400 + 1600 + 400 = 8400 anchors
        assert len(gs) == 8400

    def test_class_aware_nms_preserves_distinct_classes(self):
        manager = OptionalDetectorsManager(auto_load=False)
        # Identical overlapping box for two DIFFERENT classes (car=2, dog=16) plus duplicate car
        boxes = [[100, 100, 50, 50], [101, 101, 49, 49], [100, 100, 50, 50]]
        confs = [0.90, 0.80, 0.85]
        classes = [2, 2, 16]

        filtered_b, filtered_c, filtered_cls = manager.apply_nms(
            boxes, confs, classes, nms_threshold=0.45
        )
        assert len(filtered_b) == 2
        assert filtered_cls == [2, 16]
        assert filtered_c == [0.90, 0.85]

    def test_class_mapping_and_human_review(self):
        manager = OptionalDetectorsManager(auto_load=False)
        boxes = [
            [10, 10, 50, 50],
            [70, 70, 50, 50],
            [130, 130, 50, 50],
            [190, 190, 50, 50],
            [250, 250, 50, 50],
            [310, 310, 50, 50],
        ]
        confs = [0.90, 0.85, 0.80, 0.75, 0.70, 0.92]
        classes = [
            2,   # car -> vehicle
            16,  # dog -> animal
            24,  # backpack -> object
            43,  # knife -> weapon
            76,  # scissors -> weapon
            0,   # person -> excluded from optional detector
        ]

        # Enable all
        res = manager.format_detections(
            boxes, confs, classes,
            enable_vehicle=True,
            enable_animal=True,
            enable_object=True,
            enable_weapon=True
        )

        assert len(res) == 5  # person excluded
        categories = {r["category"] for r in res}
        assert categories == {"vehicle", "animal", "object", "weapon"}

        knife_entry = next(r for r in res if "Knife" in r["label"] or "knife" in r["label"])
        assert knife_entry["for_human_review"] is True
        assert knife_entry["category"] == "weapon"

        scissors_entry = next(r for r in res if "Scissors" in r["label"] or "scissors" in r["label"])
        assert scissors_entry["for_human_review"] is True

        car_entry = next(r for r in res if r["label"] == "Car")
        assert car_entry["for_human_review"] is False
        assert car_entry["category"] == "vehicle"

    def test_category_toggling(self):
        manager = OptionalDetectorsManager(auto_load=False)
        boxes = [[10, 10, 50, 50], [70, 70, 50, 50]]
        confs = [0.90, 0.85]
        classes = [2, 16]  # car, dog

        # Only enable vehicle
        res_vehicle_only = manager.format_detections(
            boxes, confs, classes,
            enable_vehicle=True, enable_animal=False
        )
        assert len(res_vehicle_only) == 1
        assert res_vehicle_only[0]["label"] == "Car"

        # Only enable animal
        res_animal_only = manager.format_detections(
            boxes, confs, classes,
            enable_vehicle=False, enable_animal=True
        )
        assert len(res_animal_only) == 1
        assert res_animal_only[0]["label"] == "Dog"

    def test_frame_skipping_and_caching(self):
        manager = OptionalDetectorsManager(auto_load=False)
        manager.is_loaded = True
        manager.net = "mock_net"
        manager._cached_results = [{"bbox": (10, 10, 20, 20), "category": "vehicle", "label": "Car", "confidence": 0.8}]
        manager._last_detect_frame = 10

        frame = np.zeros((100, 100, 3), dtype=np.uint8)

        # Call on frame 11 (within 4-frame window) -> should return cached immediately
        cached = manager.detect(frame, enable_vehicle=True, frame_count=11)
        assert cached == manager._cached_results

        # Call on frame 13 (still within 4-frame window) -> should return cached
        cached2 = manager.detect(frame, enable_vehicle=True, frame_count=13)
        assert cached2 == manager._cached_results

    def test_invalid_output_handling(self):
        manager = OptionalDetectorsManager(auto_load=False)
        # Empty array
        b, c, cls = manager.decode_predictions(np.array([]), 640, 480, 1.0, 1.0, 0.40)
        assert b == [] and c == [] and cls == []

        # 1D array
        b, c, cls = manager.decode_predictions(np.array([1, 2, 3]), 640, 480, 1.0, 1.0, 0.40)
        assert b == [] and c == [] and cls == []

        # None
        b, c, cls = manager.decode_predictions(None, 640, 480, 1.0, 1.0, 0.40)
        assert b == [] and c == [] and cls == []

    def test_live_inference_on_synthetic_frame(self):
        model_path = MODELS_DIR / "dl" / "object_detection_yolox_2022nov.onnx"
        if not model_path.exists():
            pytest.skip(f"Model file {model_path} not found")

        manager = OptionalDetectorsManager(model_path=model_path, auto_load=True)
        assert manager.is_loaded is True

        frame = np.zeros((360, 640, 3), dtype=np.uint8)
        # Run detection with all categories enabled
        dets = manager.detect(
            frame,
            enable_vehicle=True,
            enable_animal=True,
            enable_object=True,
            enable_weapon=True,
            frame_count=0,
            confidence_threshold=0.40
        )
        assert isinstance(dets, list)
        assert manager.last_latency_ms > 0.0

    def test_existing_face_and_person_detector_regression(self):
        """Verifies that CascadeDetector and HOG person detector remain untouched and functional."""
        detector = CascadeDetector()
        assert detector.face_cascade is not None or detector.yunet is not None
        assert detector.hog_person_detector is not None

        # Test on dummy frame
        gray = np.zeros((100, 100), dtype=np.uint8)
        bgr = np.zeros((100, 100, 3), dtype=np.uint8)

        faces = detector.detect_faces(gray)
        assert isinstance(faces, list)

        conf_faces = detector.detect_faces_with_confidence(gray)
        assert isinstance(conf_faces, list)

        persons = detector.detect_persons(bgr, gray, has_faces=False)
        assert isinstance(persons, list)
