import cv2
import numpy as np

def preprocess_face(face_bgr_or_gray, target_size=(150, 150), apply_clahe=True, apply_median=True):
    """
    Step 1 Preprocessing:
    - Grayscale conversion
    - Histogram equalization / CLAHE (Contrast Limited Adaptive Histogram Equalization)
    - 3x3 median filter
    - Resize face to 150x150
    """
    if face_bgr_or_gray is None or face_bgr_or_gray.size == 0:
        return None

    # 1. Grayscale
    if len(face_bgr_or_gray.shape) == 3 and face_bgr_or_gray.shape[2] == 3:
        gray = cv2.cvtColor(face_bgr_or_gray, cv2.COLOR_BGR2GRAY)
    else:
        gray = face_bgr_or_gray.copy()

    # 2. Histogram equalization / CLAHE for dark/cloudy/harsh lighting
    if apply_clahe:
        clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
        enhanced = clahe.apply(gray)
    else:
        enhanced = cv2.equalizeHist(gray)

    # 3. 3x3 Median filter to remove speckle noise while preserving sharp facial edges
    if apply_median:
        filtered = cv2.medianBlur(enhanced, 3)
    else:
        filtered = enhanced

    # 4. Resize face crop to 150x150
    resized = cv2.resize(filtered, target_size, interpolation=cv2.INTER_AREA)
    return resized

def check_crop_quality(face_crop, min_blur_var=80.0, min_size=80, eye_cascade=None):
    """
    Validates face crop quality for enrollment:
    - Rejects blurry crops (Laplacian variance < min_blur_var)
    - Rejects tiny crops (< min_size px)
    - Rejects non-frontal crops (aspect ratio skewed or no eyes detected when eye_cascade provided)
    """
    if face_crop is None or face_crop.size == 0:
        return False, "Empty frame or crop"

    h, w = face_crop.shape[:2]
    if h < min_size or w < min_size:
        return False, f"Face too small ({w}x{h} < {min_size}x{min_size})"

    # Aspect ratio check (frontal faces are ~ 0.75 - 1.35)
    aspect = float(w) / float(h)
    if aspect < 0.70 or aspect > 1.35:
        return False, f"Non-frontal aspect ratio: {aspect:.2f}"

    # Blurriness check
    if len(face_crop.shape) == 3:
        gray = cv2.cvtColor(face_crop, cv2.COLOR_BGR2GRAY)
    else:
        gray = face_crop

    blur_var = cv2.Laplacian(gray, cv2.CV_64F).var()
    if blur_var < min_blur_var:
        return False, f"Blurry face (sharpness {blur_var:.1f} < {min_blur_var:.1f})"

    # Optional eye detection check for frontal alignment
    if eye_cascade is not None:
        eyes = eye_cascade.detectMultiScale(gray, scaleFactor=1.1, minNeighbors=3, minSize=(15, 15))
        if len(eyes) == 0:
            return False, "No eyes detected (turn to face camera)"

    return True, "Quality OK"
