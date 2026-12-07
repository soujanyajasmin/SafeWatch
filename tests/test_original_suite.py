"""
SafeWatch Original Architecture 48-Test Unit & Subsystem Suite
Covers:
- Face Detection (Haar / YuNet) [Tests 1-6]
- Face Recognizer & SFace [Tests 7-16]
- Preprocessor [Tests 17-19]
- Anti-Spoof & Liveness [Tests 20-23]
- Behavior Engine & Zones [Tests 24-28]
- AES-GCM Snapshot Encryption [Tests 29-32]
- Database Helpers & User Models [Tests 33-43]
- Camera Usage, Retention & Event Bus [Tests 44-48]
"""
import os
import sys
import json
import sqlite3
import numpy as np
import cv2
import pytest
from pathlib import Path

ROOT_DIR = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT_DIR))

from app.config import DB_PATH, SNAPSHOTS_DIR, SAMPLES_DIR, MODELS_DIR
from app.vision.detector import CascadeDetector
from app.vision.classifier import SafeWatchFaceRecognizer, extract_sface_embedding
from app.vision.preprocessor import preprocess_face
from app.vision.anti_spoof import LivenessDetector
from app.vision.behavior import BehaviorAnalyzer, point_in_polygon
from app.vision.tracker import Track, MultiPersonTracker
from app.vision.crypto import encrypt_bytes, decrypt_bytes
from app.vision.camera_usage import get_camera_hours_by_day, close_abandoned_camera_sessions
from app.vision.camera_stream import CameraStream
from app.api.retention import cleanup_expired_events
from app.api.live_events import LiveEventManager
from app.db.database import get_db, fetch_one, fetch_all, execute_query
from app.db.models import (
    get_user_by_username, get_user_by_id, record_failed_login,
    reset_failed_login, is_user_locked, get_all_settings, set_setting, log_audit
)


# ==================== 1. FACE DETECTION (1-6) ====================

def test_01_cascade_detector_init():
    det = CascadeDetector()
    assert det is not None
    assert det.face_cascade is not None


def test_02_cascade_detector_defaults():
    det = CascadeDetector()
    assert det.scale_factor == 1.10
    assert det.min_neighbors == 5


def test_03_cascade_eye_detector_loaded():
    det = CascadeDetector()
    assert det.eye_cascade is not None


def test_04_detect_faces_black_image():
    det = CascadeDetector()
    img = np.zeros((200, 200, 3), dtype=np.uint8)
    boxes = det.detect_faces(img)
    assert isinstance(boxes, list)
    assert len(boxes) == 0


def test_05_detect_eyes_empty_image():
    det = CascadeDetector()
    gray = np.zeros((100, 100), dtype=np.uint8)
    eyes = det.detect_eyes(gray)
    assert isinstance(eyes, list)


def test_06_profile_cascade_or_landmarks():
    det = CascadeDetector()
    img = np.zeros((240, 320, 3), dtype=np.uint8)
    landmarks = det.detect_yunet_landmarks(img)
    assert isinstance(landmarks, list)


# ==================== 2. FACE RECOGNIZER & SFACE (7-16) ====================

def test_07_recognizer_init():
    rec = SafeWatchFaceRecognizer()
    assert rec is not None


def test_08_recognizer_default_version():
    rec = SafeWatchFaceRecognizer()
    assert rec.model_version == 0


def test_09_recognizer_confidence_threshold():
    rec = SafeWatchFaceRecognizer(confidence_threshold=0.72)
    assert rec.confidence_threshold == 0.72


def test_10_recognizer_pca_distance_threshold():
    rec = SafeWatchFaceRecognizer(pca_distance_threshold=14.5)
    assert rec.pca_distance_threshold == 14.5


def test_11_recognizer_untrained_properties():
    rec = SafeWatchFaceRecognizer()
    assert rec.is_trained is False
    assert rec.classes == []


def test_12_recognizer_exclude_person():
    rec = SafeWatchFaceRecognizer()
    rec.exclude_person(2)
    assert 2 in rec.excluded_person_ids


def test_13_sface_embedding_dummy():
    dummy = np.zeros((112, 112, 3), dtype=np.uint8)
    emb = extract_sface_embedding(dummy)
    assert emb is None or (isinstance(emb, np.ndarray) and emb.shape == (128,))


def test_14_load_existing_model_v1():
    rec = SafeWatchFaceRecognizer()
    v1_path = MODELS_DIR / "model_v1.pkl"
    assert v1_path.exists(), "model_v1.pkl should exist on disk"
    loaded = rec.load(str(v1_path))
    assert loaded is True
    assert rec.is_trained is True


def test_15_load_existing_model_v2():
    rec = SafeWatchFaceRecognizer()
    v2_path = MODELS_DIR / "model_v2.pkl"
    assert v2_path.exists(), "model_v2.pkl should exist on disk"
    loaded = rec.load(str(v2_path))
    assert loaded is True
    assert rec.model_version == 2


def test_16_recognizer_predict_dummy_features():
    rec = SafeWatchFaceRecognizer()
    v2_path = MODELS_DIR / "model_v2.pkl"
    rec.load(str(v2_path))
    dummy_face = np.ones((150, 150), dtype=np.uint8) * 120
    pred = rec.predict(dummy_face)
    assert "person_id" in pred
    assert "confidence" in pred


# ==================== 3. PREPROCESSOR (17-19) ====================

def test_17_preprocess_face_valid():
    img = np.ones((120, 120, 3), dtype=np.uint8) * 128
    processed = preprocess_face(img, target_size=(150, 150))
    assert processed is not None


def test_18_preprocess_face_empty():
    empty = np.array([], dtype=np.uint8)
    res = preprocess_face(empty)
    assert res is None


def test_19_preprocess_face_clahe_toggle():
    img = np.ones((200, 200, 3), dtype=np.uint8) * 100
    res = preprocess_face(img, apply_clahe=False, target_size=(150, 150))
    assert res is not None
    assert res.shape == (150, 150)


# ==================== 4. ANTI-SPOOF & LIVENESS (20-23) ====================

def test_20_liveness_detector_init():
    ld = LivenessDetector(history_len=10)
    assert ld.history_len == 10


def test_21_liveness_accumulating_frames():
    ld = LivenessDetector(history_len=15)
    gray = np.ones((80, 80), dtype=np.uint8) * 120
    is_live, conf, reason = ld.check_liveness("sess1", gray, eye_count=2)
    assert reason == "Accumulating frames"


def test_22_liveness_reset():
    ld = LivenessDetector(history_len=10)
    gray = np.ones((80, 80), dtype=np.uint8) * 120
    ld.check_liveness("sess_x", gray, eye_count=2)
    assert "sess_x" in ld.track_face_history
    ld.purge_track("sess_x")
    assert "sess_x" not in ld.track_face_history


def test_23_liveness_zero_eyes():
    ld = LivenessDetector(history_len=5)
    gray = np.ones((80, 80), dtype=np.uint8) * 120
    for _ in range(5):
        ld.check_liveness("sess_no_eyes", gray, eye_count=0)
    is_live, conf, reason = ld.check_liveness("sess_no_eyes", gray, eye_count=0)
    assert is_live is False or "blink" in reason.lower() or "eye" in reason.lower() or "frames" in reason.lower()


# ==================== 5. BEHAVIOR ENGINE & ZONES (24-28) ====================

def test_24_behavior_analyzer_init():
    ba = BehaviorAnalyzer()
    assert ba is not None
    assert hasattr(ba, "check_camera_tampering")


def test_25_point_in_polygon_test():
    poly = [(0, 0), (100, 0), (100, 100), (0, 100)]
    assert point_in_polygon(50, 50, poly) is True
    assert point_in_polygon(150, 150, poly) is False


def test_26_track_velocity():
    track = Track(1, (0, 0, 20, 20), current_time=100.0)
    track.update((30, 40, 20, 20), current_time=101.0)
    speed = track.get_velocity()
    assert round(speed, 1) == 50.0


def test_27_multi_person_tracker():
    tracker = MultiPersonTracker()
    tracks = tracker.update([(10, 10, 50, 50)], current_time=1.0)
    assert len(tracks) == 1
    assert tracks[1].track_id == 1


def test_28_camera_tampering_check():
    ba = BehaviorAnalyzer()
    black_frame = np.zeros((240, 320, 3), dtype=np.uint8)
    alert = ba.check_camera_tampering(black_frame, frame_count=12)
    assert alert is not None
    assert alert["type"] == "tampering"


# ==================== 6. AES-GCM CRYPTO (29-32) ====================

def test_29_encrypt_snapshot_bytes():
    raw = b"SafeWatch Test Snapshot Content 12345"
    enc = encrypt_bytes(raw)
    assert enc is not None
    assert enc != raw
    assert len(enc) > len(raw)


def test_30_decrypt_snapshot_bytes():
    raw = b"SafeWatch Decryption Verification 999"
    enc = encrypt_bytes(raw)
    dec = decrypt_bytes(enc)
    assert dec == raw


def test_31_tampered_ciphertext_fails():
    raw = b"Secret data"
    enc = bytearray(encrypt_bytes(raw))
    enc[-5] ^= 0xFF  # Corrupt ciphertext / authentication tag
    with pytest.raises(Exception):
        decrypt_bytes(bytes(enc))


def test_32_empty_bytes_handling():
    enc = encrypt_bytes(b"")
    dec = decrypt_bytes(enc)
    assert dec == b""


# ==================== 7. DATABASE HELPERS & USER MODELS (33-43) ====================

def test_33_get_db_context():
    with get_db() as conn:
        assert isinstance(conn, sqlite3.Connection)
        cur = conn.cursor()
        cur.execute("SELECT 1")
        assert cur.fetchone()[0] == 1


def test_34_fetch_one_helper():
    row = fetch_one("SELECT 42 as num")
    assert row is not None
    assert row["num"] == 42


def test_35_fetch_all_helper():
    rows = fetch_all("SELECT 1 as n UNION SELECT 2 as n")
    assert len(rows) == 2


def test_36_get_user_case_insensitive():
    u1 = get_user_by_username("admin")
    u2 = get_user_by_username("ADMIN")
    assert u1 is not None
    assert u2 is not None
    assert u1["id"] == u2["id"]


def test_37_get_user_by_id_helper():
    user = get_user_by_id(1)
    assert user is not None
    assert user["id"] == 1


def test_38_record_and_reset_failed_login():
    lock_res = record_failed_login("viewer", max_attempts=5, lock_minutes=15)
    assert lock_res is not None
    assert lock_res["failed_attempts"] >= 1
    reset_failed_login(2)
    u = get_user_by_id(2)
    assert u["failed_attempts"] == 0
    assert u["locked_until"] is None


def test_39_is_user_locked_helper():
    unlocked = {"locked_until": None}
    assert is_user_locked(unlocked) is False
    locked = {"locked_until": "2099-01-01T00:00:00Z"}
    assert is_user_locked(locked) is True


def test_40_get_all_settings():
    settings = get_all_settings()
    assert isinstance(settings, dict)
    assert "retention_days" in settings


def test_41_set_setting():
    set_setting("test_suite_key", "verified_val")
    s = get_all_settings()
    assert s.get("test_suite_key") == "verified_val"


def test_42_log_audit():
    log_audit("test_user", "unit_test_action", "Auditing test details")
    row = fetch_one("SELECT * FROM audit_log WHERE action='unit_test_action' ORDER BY id DESC LIMIT 1")
    assert row is not None
    assert row["username"] == "test_user"


def test_43_execute_query_return_structure():
    res = execute_query("INSERT INTO audit_log(username, action, details, timestamp) VALUES('t', 'a', 'd', '2026-11-05')")
    assert "lastrowid" in res
    assert "rowcount" in res
    assert isinstance(res["lastrowid"], int)


# ==================== 8. CAMERA USAGE, RETENTION & EVENT BUS (44-48) ====================

def test_44_camera_hours_empty():
    res = get_camera_hours_by_day(1990, 1)
    assert isinstance(res, dict)


def test_45_close_abandoned_sessions():
    # Should run cleanly without throwing
    close_abandoned_camera_sessions(DB_PATH)


def test_46_cleanup_expired_events_signature():
    res = cleanup_expired_events()
    assert "deleted_records" in res
    assert "deleted_files" in res


def test_47_camera_stream_hardware_power():
    cam = CameraStream(camera_id=99, source="0")
    assert cam.hardware_enabled is False
    cam.set_hardware_power(True)
    assert cam.hardware_enabled is True


def test_48_live_events_publish():
    bus = LiveEventManager()
    bus.publish({"type": "test_broadcast", "msg": "ok"})
    assert bus is not None
