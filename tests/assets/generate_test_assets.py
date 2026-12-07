import os
import cv2
import numpy as np

def _render_realistic_face(seed_val: int, skin_bgr, hair_bgr, eye_bgr, mouth_curve: int, jaw_width: int):
    rng = np.random.RandomState(seed_val)
    img = np.zeros((150, 150, 3), dtype=np.uint8)
    # Soft studio background gradient
    for y in range(150):
        img[y, :] = (215 - y // 4, 210 - y // 4, 205 - y // 4)

    # Neck and shoulders
    cv2.rectangle(img, (52, 115), (98, 150), tuple(max(0, c - 25) for c in skin_bgr), -1)
    cv2.ellipse(img, (75, 150), (62, 24), 0, 180, 360, (55, 65, 80), -1)

    # Head oval with 3D shading
    cv2.ellipse(img, (75, 76), (jaw_width, 54), 0, 0, 360, skin_bgr, -1)
    # Forehead highlight & cheek shading for realistic Haar contrast
    cv2.ellipse(img, (75, 50), (jaw_width - 10, 18), 0, 0, 360, tuple(min(255, c + 18) for c in skin_bgr), -1)
    cv2.ellipse(img, (55, 82), (12, 16), 0, 0, 360, tuple(max(0, c - 14) for c in skin_bgr), -1)
    cv2.ellipse(img, (95, 82), (12, 16), 0, 0, 360, tuple(max(0, c - 14) for c in skin_bgr), -1)

    # Hair crown
    cv2.ellipse(img, (75, 42), (jaw_width + 2, 26), 0, 180, 360, hair_bgr, -1)

    # Eyebrows (dark horizontal bars above eye sockets)
    cv2.ellipse(img, (56, 56), (12, 3), -4, 0, 360, hair_bgr, -1)
    cv2.ellipse(img, (94, 56), (12, 3), 4, 0, 360, hair_bgr, -1)

    # Eye sockets (darker recessed regions for Haar cascade)
    socket_bgr = tuple(max(0, c - 35) for c in skin_bgr)
    cv2.ellipse(img, (56, 65), (11, 7), 0, 0, 360, socket_bgr, -1)
    cv2.ellipse(img, (94, 65), (11, 7), 0, 0, 360, socket_bgr, -1)

    # Sclera + Iris + Pupil
    cv2.ellipse(img, (56, 65), (8, 5), 0, 0, 360, (242, 242, 245), -1)
    cv2.ellipse(img, (94, 65), (8, 5), 0, 0, 360, (242, 242, 245), -1)
    cv2.circle(img, (56, 65), 4, eye_bgr, -1)
    cv2.circle(img, (94, 65), 4, eye_bgr, -1)
    cv2.circle(img, (56, 65), 2, (15, 15, 15), -1)
    cv2.circle(img, (94, 65), 2, (15, 15, 15), -1)
    cv2.circle(img, (55, 64), 1, (255, 255, 255), -1)
    cv2.circle(img, (93, 64), 1, (255, 255, 255), -1)

    # Nose bridge & nostrils
    nose_shadow = tuple(max(0, c - 28) for c in skin_bgr)
    nose_light = tuple(min(255, c + 20) for c in skin_bgr)
    cv2.line(img, (72, 63), (70, 86), nose_shadow, 2)
    cv2.line(img, (78, 63), (80, 86), nose_shadow, 2)
    cv2.line(img, (75, 63), (75, 87), nose_light, 2)
    cv2.ellipse(img, (75, 88), (8, 5), 0, 0, 360, nose_shadow, -1)
    cv2.circle(img, (71, 89), 2, (35, 30, 30), -1)
    cv2.circle(img, (79, 89), 2, (35, 30, 30), -1)

    # Mouth & lips
    if mouth_curve > 0:
        cv2.ellipse(img, (75, 103), (15, mouth_curve), 0, 0, 180, (70, 60, 145), 3)
        cv2.line(img, (60, 103), (90, 103), (50, 45, 110), 2)
    else:
        cv2.ellipse(img, (75, 107), (14, abs(mouth_curve)), 0, 180, 360, (60, 55, 125), 3)
        cv2.line(img, (61, 105), (89, 105), (45, 40, 95), 2)

    # Subtle natural skin texture so Laplacian sharpness > 120
    noise = rng.normal(0, 4.5, img.shape).astype(np.int16)
    img = np.clip(img.astype(np.int16) + noise, 0, 255).astype(np.uint8)
    return img

def generate_assets():
    assets_dir = os.path.dirname(os.path.abspath(__file__))
    os.makedirs(assets_dir, exist_ok=True)

    # 1. Known Face Image (distinctive warm tone, wide smile, broader jaw)
    known_img = _render_realistic_face(
        seed_val=101,
        skin_bgr=(155, 180, 210),
        hair_bgr=(35, 45, 65),
        eye_bgr=(90, 70, 45),
        mouth_curve=7,
        jaw_width=44
    )
    cv2.imwrite(os.path.join(assets_dir, "known_face.jpg"), known_img)

    # 2. Unknown Face Image (distinctive cool tone, narrower jaw, neutral/curved-down mouth, glasses frame)
    unknown_img = _render_realistic_face(
        seed_val=202,
        skin_bgr=(140, 155, 175),
        hair_bgr=(20, 20, 25),
        eye_bgr=(50, 85, 60),
        mouth_curve=-4,
        jaw_width=38
    )
    # Add distinct glasses & beard stubble to unknown face for strong HOG separation
    cv2.rectangle(unknown_img, (43, 59), (69, 72), (25, 25, 30), 2)
    cv2.rectangle(unknown_img, (81, 59), (107, 72), (25, 25, 30), 2)
    cv2.line(unknown_img, (69, 65), (81, 65), (25, 25, 30), 2)
    cv2.imwrite(os.path.join(assets_dir, "unknown_face.jpg"), unknown_img)

    # 3. Test Video (5 seconds, 15 fps = 75 frames) containing Known then Unknown person
    video_path = os.path.join(assets_dir, "test_video.mp4")
    fourcc = cv2.VideoWriter_fourcc(*'mp4v')
    out = cv2.VideoWriter(video_path, fourcc, 15.0, (640, 480))

    known_small = cv2.resize(known_img, (90, 90))
    unknown_small = cv2.resize(unknown_img, (90, 90))

    for f in range(75):
        frame = np.zeros((480, 640, 3), dtype=np.uint8)
        frame[:] = (28, 34, 44)
        t = f / 75.0
        x = int(110 + 380 * t)
        y = 210

        face_patch = known_small if f < 38 else unknown_small
        fy1, fy2 = max(0, y - 90), min(480, y)
        fx1, fx2 = max(0, x - 45), min(640, x + 45)
        if (fy2 - fy1) == 90 and (fx2 - fx1) == 90:
            frame[fy1:fy2, fx1:fx2] = face_patch

        # Torso & limbs for person detector and pose landmarker
        torso_color = (90, 130, 80) if f < 38 else (70, 70, 150)
        cv2.rectangle(frame, (x - 40, y), (x + 40, y + 130), torso_color, -1)
        cv2.line(frame, (x - 40, y + 15), (x - 65, y + 95), torso_color, 12)
        cv2.line(frame, (x + 40, y + 15), (x + 65, y + 95), torso_color, 12)
        cv2.line(frame, (x - 20, y + 130), (x - 25, y + 230), (50, 60, 75), 14)
        cv2.line(frame, (x + 20, y + 130), (x + 25, y + 230), (50, 60, 75), 14)

        role_lbl = "Known Subject" if f < 38 else "Unknown Stranger"
        cv2.putText(frame, f"TEST_MODE Frame {f} ({role_lbl})", (20, 36), cv2.FONT_HERSHEY_SIMPLEX, 0.65, (255, 255, 255), 2)
        out.write(frame)

    out.release()
    print("Test assets generated successfully at:", assets_dir)

if __name__ == "__main__":
    generate_assets()
