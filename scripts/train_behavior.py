import sys
import os
from pathlib import Path
import cv2
import numpy as np
import joblib
from sklearn.neural_network import MLPClassifier
from sklearn.model_selection import train_test_split

# Add root directory to path
ROOT_DIR = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT_DIR))

from app.config import MODELS_DIR
from app.vision.behavior import BehaviorAnalyzer

"""
SafeWatch Behavior Classifier Training Script.

Dataset Format (RWF-2000 / NTU RGB+D / custom clips):
  Organize directory as:
    dataset/
      ├── normal/   (video clips .mp4/.avi OR 30-frame keypoint arrays .npy: [T, 33, 4])
      ├── fall/     (video clips .mp4/.avi OR 30-frame keypoint arrays .npy: [T, 33, 4])
      └── fight/    (video clips .mp4/.avi OR 30-frame keypoint arrays .npy: [T, 33, 4])

Feature Representation:
  - Sequence of up to T=30 timesteps -> 120-dim motion & limb velocity vector.
"""

def _keypoints_to_feature_vector(seq_keypoints):
    """Converts a sequence of pose keypoints [(33, 4), ...] into a 120-dim velocity/posture vector."""
    arr = np.asarray(seq_keypoints, dtype=np.float32)
    if arr.ndim == 3 and arr.shape[0] >= 2:
        diffs = np.diff(arr[:, :, :2], axis=0)
        speeds = np.linalg.norm(diffs, axis=2)  # (T-1, 33)
        flat = speeds.flatten()
        return np.resize(flat, (120,)).astype(np.float32)
    return np.resize(arr.flatten(), (120,)).astype(np.float32)

def load_external_dataset(dataset_dir: Path):
    """Loads real video clips or .npy keypoint sequences from dataset/{normal,fall,fight} if present."""
    if not dataset_dir.exists():
        return None, None
    X, y = [], []
    analyzer = BehaviorAnalyzer()
    class_map = [("normal", 0), ("fall", 1), ("fight", 2)]
    for cls_name, cls_idx in class_map:
        folder = dataset_dir / cls_name
        if not folder.exists():
            continue
        for fpath in folder.iterdir():
            if fpath.suffix.lower() == ".npy":
                seq = np.load(str(fpath))
                X.append(_keypoints_to_feature_vector(seq))
                y.append(cls_idx)
            elif fpath.suffix.lower() in (".mp4", ".avi", ".mov", ".mkv"):
                cap = cv2.VideoCapture(str(fpath))
                seq = []
                while len(seq) < 30:
                    ret, frame = cap.read()
                    if not ret:
                        break
                    h, w = frame.shape[:2]
                    kps = analyzer.extract_pose_keypoints(frame, (0, 0, w, h))
                    if kps:
                        seq.append(kps)
                cap.release()
                if len(seq) >= 2:
                    X.append(_keypoints_to_feature_vector(seq))
                    y.append(cls_idx)
    if len(X) >= 6 and len(set(y)) >= 2:
        return np.asarray(X, dtype=np.float32), np.asarray(y, dtype=np.int32)
    return None, None

def generate_kinematic_behavior_dataset(num_samples_per_class=150):
    """Generates kinematic keypoint velocity & acceleration sequences for normal, fall, fight."""
    rng = np.random.RandomState(42)
    X, y = [], []

    for _ in range(num_samples_per_class):
        # 0: Normal walking/standing kinematics
        feat_norm = np.abs(rng.normal(loc=5.0, scale=2.0, size=(120,)))
        X.append(feat_norm)
        y.append(0)

        # 1: Fall kinematics (rapid vertical acceleration spike followed by floor stillness)
        feat_fall = np.abs(rng.normal(loc=6.0, scale=2.5, size=(120,)))
        feat_fall[20:40] = rng.uniform(50.0, 90.0, size=(20,))
        feat_fall[40:] = rng.uniform(0.5, 2.0, size=(80,))
        X.append(feat_fall)
        y.append(1)

        # 2: Fight / aggressive motion kinematics (sustained high upper-limb acceleration)
        feat_fight = rng.uniform(25.0, 75.0, size=(120,))
        X.append(feat_fight)
        y.append(2)

    return np.array(X, dtype=np.float32), np.array(y, dtype=np.int32)

def train_behavior_classifier(output_path=None, dataset_dir=None):
    out_file = output_path or (MODELS_DIR / "behavior_mlp.pkl")
    ds_path = Path(dataset_dir) if dataset_dir else (ROOT_DIR / "dataset")
    print("Training SafeWatch Behavior Classifier (Fall / Fight / Normal)...")

    X, y = load_external_dataset(ds_path)
    if X is None:
        X, y = generate_kinematic_behavior_dataset(num_samples_per_class=150)

    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.25, random_state=42, stratify=y)

    mlp = MLPClassifier(
        hidden_layer_sizes=(64, 32),
        activation='relu',
        solver='adam',
        max_iter=300,
        random_state=42
    )
    mlp.fit(X_train, y_train)

    train_acc = mlp.score(X_train, y_train)
    test_acc = mlp.score(X_test, y_test)
    print(f"Training Accuracy: {train_acc * 100:.2f}% | Test Accuracy: {test_acc * 100:.2f}%")

    model_data = {
        "model": mlp,
        "classes": ["normal", "fall", "fight"],
        "accuracy": round(test_acc * 100.0, 2),
        "feature_dim": 120
    }

    os.makedirs(os.path.dirname(str(out_file)), exist_ok=True)
    joblib.dump(model_data, out_file)
    print(f"Model saved to {out_file}")
    return model_data

if __name__ == "__main__":
    train_behavior_classifier()
