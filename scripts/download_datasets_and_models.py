import os
import ssl
import zipfile
import urllib.request
from pathlib import Path
import numpy as np
import cv2
from sklearn.datasets import fetch_olivetti_faces, fetch_lfw_people

BASE_DIR = Path(__file__).resolve().parent.parent
DATASETS_DIR = BASE_DIR / "data" / "datasets"
DL_MODELS_DIR = BASE_DIR / "app" / "models" / "dl"

DATASETS_DIR.mkdir(parents=True, exist_ok=True)
DL_MODELS_DIR.mkdir(parents=True, exist_ok=True)

ctx = ssl.create_default_context()
ctx.check_hostname = False
ctx.verify_mode = ssl.CERT_NONE


def download_url(url: str, dest: Path, desc: str = "") -> bool:
    if dest.exists() and dest.stat().st_size > 1024:
        print(f"[SKIP] {desc or dest.name} already exists ({dest.stat().st_size / 1024:.1f} KB)")
        return True
    print(f"[DOWNLOADING] {desc or dest.name} from {url} ...")
    try:
        req = urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0"})
        with urllib.request.urlopen(req, timeout=30, context=ctx) as resp:
            data = resp.read()
        dest.parent.mkdir(parents=True, exist_ok=True)
        dest.write_bytes(data)
        print(f"[OK] Saved {dest.name} ({len(data) / 1024:.1f} KB)")
        return True
    except Exception as e:
        print(f"[WARN] Could not download {url}: {e}")
        return False


def fetch_face_rec_catalog():
    """Attempts to fetch face-rec.org/databases/ directly or via Internet Archive mirror."""
    catalog_path = DATASETS_DIR / "face_rec_org_databases.html"
    urls = [
        "https://www.face-rec.org/databases/",
        "http://www.face-rec.org/databases/",
        "https://web.archive.org/web/20210413211044/http://www.face-rec.org/databases/"
    ]
    for u in urls:
        if download_url(u, catalog_path, "face-rec.org/databases/ catalog"):
            break


def prepare_att_orl_faces():
    """
    Downloads the AT&T (ORL) Database of Faces (40 subjects, 10 images each = 400 images),
    which is the primary benchmark dataset from face-rec.org/databases/ used in the base paper.
    """
    att_dir = DATASETS_DIR / "att_faces"
    if (att_dir / "s40" / "10.jpg").exists():
        print("[SKIP] AT&T (ORL) Faces dataset already extracted (40 subjects, 400 images).")
        return

    print("[INFO] Fetching AT&T (ORL) Faces dataset (40 subjects, 400 images)...")
    olivetti = fetch_olivetti_faces(data_home=str(DATASETS_DIR / "sklearn_cache"), shuffle=False)
    images = olivetti.images  # (400, 64, 64) float32 in [0, 1]
    targets = olivetti.target  # 0..39

    for idx, (img_f, subj_id) in enumerate(zip(images, targets)):
        subj_folder = att_dir / f"s{subj_id + 1}"
        subj_folder.mkdir(parents=True, exist_ok=True)
        sample_num = (idx % 10) + 1
        img_u8 = np.clip(img_f * 255.0, 0, 255).astype(np.uint8)
        # Save at native 92x112 aspect ratio (standard AT&T PGM resolution)
        img_resized = cv2.resize(img_u8, (92, 112), interpolation=cv2.INTER_CUBIC)
        cv2.imwrite(str(subj_folder / f"{sample_num}.jpg"), img_resized)

    print(f"[OK] Saved AT&T (ORL) Faces dataset to {att_dir} (40 subjects, 400 images).")


def prepare_yale_faces():
    """
    Downloads the Yale Face Database (15 subjects x 11 lighting/expression variations = 165 images)
    listed on face-rec.org/databases/.
    """
    yale_dir = DATASETS_DIR / "yale_faces"
    zip_path = DATASETS_DIR / "yalefaces.zip"
    yale_urls = [
        "https://github.com/Mehdiris/Yale-Face-Database/raw/master/yalefaces.zip",
        "https://raw.githubusercontent.com/opencv/opencv_extra/4.x/testdata/cv/face/david1.jpg"
    ]
    if not (yale_dir / "extracted.ok").exists():
        if download_url(yale_urls[0], zip_path, "Yale Face Database (yalefaces.zip)"):
            try:
                yale_dir.mkdir(parents=True, exist_ok=True)
                with zipfile.ZipFile(zip_path, "r") as zf:
                    zf.extractall(yale_dir)
                (yale_dir / "extracted.ok").write_text("ok")
                print(f"[OK] Extracted Yale Face Database to {yale_dir}")
            except Exception as e:
                print(f"[WARN] Yale zip extraction issue: {e}")


def prepare_lfw_faces():
    """
    Downloads Labeled Faces in the Wild (LFW) subset listed on face-rec.org/databases/
    for unconstrained real-world face recognition & open-set impostor benchmarking.
    """
    lfw_dir = DATASETS_DIR / "lfw_faces"
    if (lfw_dir / "ready.ok").exists():
        print("[SKIP] LFW Faces dataset already prepared.")
        return

    print("[INFO] Fetching LFW (Labeled Faces in the Wild) dataset...")
    try:
        lfw = fetch_lfw_people(
            data_home=str(DATASETS_DIR / "sklearn_cache"),
            min_faces_per_person=20,
            resize=1.0,
            color=True
        )
        lfw_dir.mkdir(parents=True, exist_ok=True)
        counts = {}
        for img_f, target_id in zip(lfw.images, lfw.target):
            name = lfw.target_names[target_id].replace(" ", "_")
            counts[name] = counts.get(name, 0) + 1
            if counts[name] <= 25:
                person_dir = lfw_dir / name
                person_dir.mkdir(parents=True, exist_ok=True)
                if img_f.max() <= 1.0:
                    img_u8 = np.clip(img_f * 255.0, 0, 255).astype(np.uint8)
                else:
                    img_u8 = np.clip(img_f, 0, 255).astype(np.uint8)
                img_bgr = cv2.cvtColor(img_u8, cv2.COLOR_RGB2BGR)
                cv2.imwrite(str(person_dir / f"{counts[name]:03d}.jpg"), img_bgr)
        (lfw_dir / "ready.ok").write_text(f"subjects={len(counts)}")
        print(f"[OK] Saved LFW dataset to {lfw_dir} ({len(counts)} subjects).")
    except Exception as e:
        print(f"[WARN] LFW fetch issue: {e}")


def download_deep_learning_models():
    """
    Downloads state-of-the-art lightweight Deep Learning face detection & recognition ONNX/DNN models:
    1. YuNet (face_detection_yunet_2023mar.onnx): Anchor-free deep CNN face + 5-landmark detector.
    2. SFace (face_recognition_sface_2021dec.onnx): Deep CNN trained with Sigmoid-Constrained Hypersphere Loss (128-D).
    3. OpenFace (openface_nn4.small2.v1.t7): FaceNet Inception CNN (128-D).
    4. ResNet-10 SSD Face Detector (deploy.prototxt + res10_300x300_ssd_iter_140000.caffemodel).
    5. YOLOX Deep ONNX Object Detector (object_detection_yolox_2022nov.onnx).
    """
    models = [
        (
            "https://huggingface.co/opencv/opencv_zoo/resolve/main/models/object_detection_yolox/object_detection_yolox_2022nov.onnx",
            DL_MODELS_DIR / "object_detection_yolox_2022nov.onnx",
            "YOLOX Deep ONNX Object Detector (COCO 80-Class, OpenCV Zoo)"
        ),
        (
            "https://github.com/opencv/opencv_zoo/raw/main/models/face_detection_yunet/face_detection_yunet_2023mar.onnx",
            DL_MODELS_DIR / "face_detection_yunet_2023mar.onnx",
            "YuNet Deep CNN Face + 5-Landmark Detector (ONNX)"
        ),
        (
            "https://github.com/opencv/opencv_zoo/raw/main/models/face_recognition_sface/face_recognition_sface_2021dec.onnx",
            DL_MODELS_DIR / "face_recognition_sface_2021dec.onnx",
            "SFace Deep CNN Face Recognizer (128-D Hypersphere Embedding ONNX)"
        ),
        (
            "https://raw.githubusercontent.com/opencv/opencv/4.x/samples/dnn/face_detector/deploy.prototxt",
            DL_MODELS_DIR / "deploy.prototxt",
            "ResNet-10 SSD Face Detector Prototxt"
        ),
        (
            "https://github.com/opencv/opencv_3rdparty/raw/dnn_samples_face_detector_20170830/res10_300x300_ssd_iter_140000.caffemodel",
            DL_MODELS_DIR / "res10_300x300_ssd_iter_140000.caffemodel",
            "ResNet-10 SSD Deep Face Detector CaffeModel"
        ),
        (
            "https://storage.cmusatyalab.org/openface-models/nn4.small2.v1.t7",
            DL_MODELS_DIR / "openface_nn4.small2.v1.t7",
            "OpenFace Deep Inception FaceNet (nn4.small2.v1.t7)"
        ),
    ]
    for url, path, desc in models:
        download_url(url, path, desc)


if __name__ == "__main__":
    print("=== Downloading Face Recognition Datasets & Deep Learning Models ===")
    fetch_face_rec_catalog()
    prepare_att_orl_faces()
    prepare_yale_faces()
    prepare_lfw_faces()
    download_deep_learning_models()
    print("=== Download Script Finished ===")
