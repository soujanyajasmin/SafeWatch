"""Shared capture and upload quality gates for face enrollment."""
import cv2
import numpy as np

from app.vision.preprocessor import check_crop_quality, preprocess_face

MIN_FACE_SIZE = 70
MIN_BLUR_VARIANCE = 70.0
MIN_BRIGHTNESS = 38.0
MAX_BRIGHTNESS = 220.0
DUPLICATE_DISTANCE = 5


def perceptual_hash(face_crop):
    gray = cv2.cvtColor(face_crop, cv2.COLOR_BGR2GRAY) if face_crop.ndim == 3 else face_crop
    small = cv2.resize(gray, (32, 32), interpolation=cv2.INTER_AREA).astype(np.float32)
    dct = cv2.dct(small)[:8, :8]
    threshold = np.median(dct[1:, 1:])
    bits = dct > threshold
    return "".join("1" if bit else "0" for bit in bits.flatten())


def _is_near_duplicate(image_hash, prior_hashes):
    for previous in prior_hashes or ():
        if not previous or len(previous) != len(image_hash):
            continue
        if sum(a != b for a, b in zip(image_hash, previous)) <= DUPLICATE_DISTANCE:
            return True
    return False


def assess_enrollment_frame(frame, detector, prior_hashes=None, require_liveness=False):
    """Return a human-readable rejection reason or a processed face and score."""
    if frame is None or not isinstance(frame, np.ndarray) or frame.size == 0:
        return {"accepted": False, "reason": "No camera frame available", "quality": "no_frame"}
    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY) if frame.ndim == 3 else frame
    boxes = detector.detect_faces(gray)
    if len(boxes) == 0:
        return {"accepted": False, "reason": "No face detected — look toward the camera", "quality": "no_face"}
    if len(boxes) > 1:
        return {"accepted": False, "reason": "Multiple faces detected — capture one person at a time", "quality": "multiple_faces"}
    x, y, width, height = boxes[0]
    if min(width, height) < MIN_FACE_SIZE:
        return {"accepted": False, "reason": f"Face too far away ({width}×{height}px); move closer", "quality": "too_far"}
    crop = frame[max(0, y):min(frame.shape[0], y + height), max(0, x):min(frame.shape[1], x + width)]
    if crop.size == 0:
        return {"accepted": False, "reason": "Face crop was empty; reposition and try again", "quality": "invalid_crop"}
    crop_gray = cv2.cvtColor(crop, cv2.COLOR_BGR2GRAY) if crop.ndim == 3 else crop
    brightness = float(np.mean(crop_gray))
    if brightness < MIN_BRIGHTNESS:
        return {"accepted": False, "reason": f"Too dark ({brightness:.0f}/255); improve lighting", "quality": "too_dark"}
    if brightness > MAX_BRIGHTNESS:
        return {"accepted": False, "reason": f"Too bright ({brightness:.0f}/255); reduce glare", "quality": "too_bright"}
    blur = float(cv2.Laplacian(crop_gray, cv2.CV_64F).var())
    if blur < MIN_BLUR_VARIANCE:
        return {"accepted": False, "reason": f"Blurry face (sharpness {blur:.1f}); hold still", "quality": "blurry"}
    eyes = detector.detect_eyes(crop_gray) if hasattr(detector, "detect_eyes") else []
    if not eyes:
        return {"accepted": False, "reason": "Face is not frontal — look straight at the camera", "quality": "non_frontal"}
    image_hash = perceptual_hash(crop)
    if _is_near_duplicate(image_hash, prior_hashes):
        return {"accepted": False, "reason": "This frame is too similar to a previous sample; turn slightly", "quality": "duplicate"}
    processed = preprocess_face(crop, target_size=(150, 150))
    score = round(min(1.0, 0.35 + min(blur / 500.0, 0.45) + min(len(eyes), 2) * 0.1), 3)
    return {"accepted": True, "reason": "Good quality — sample accepted", "quality": "good",
            "quality_score": score, "blur_variance": blur, "brightness": brightness,
            "image_hash": image_hash, "processed": processed, "face_crop": crop,
            "liveness_required": bool(require_liveness)}

