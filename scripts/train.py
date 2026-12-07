import sys
import os
from pathlib import Path

# Add root directory to path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from app.config import DB_PATH, MODELS_DIR
from app.vision.pipeline import SafeWatchPipeline
from app.db.database import fetch_all

def main():
    print("SafeWatch Training Utility: Retraining HOG -> PCA -> Feedforward MLP Model")
    pipeline = SafeWatchPipeline(db_path=DB_PATH)
    res = pipeline.retrain_model()
    if res.get("success"):
        print(f"Training Successful!")
        print(f"  Model Version: v{res['version']}")
        print(f"  Validation Accuracy: {res['accuracy']}%")
        print(f"  Enrolled Classes: {res['n_classes']}")
        print(f"  Total Samples: {res['n_samples']}")
        print(f"  PCA Components: {res['pca_components']}")
    else:
        print(f"Training Status: {res.get('message')}")

if __name__ == "__main__":
    main()
