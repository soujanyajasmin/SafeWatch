"""
SafeWatch Data Wipe Utility (scripts/delete_all_data.py)
Deletes all enrolled people, face samples, snapshots, uploaded media outputs,
events, alerts, visitors, trained user face models, and audit logs, while
keeping the default Admin (Admin / Admin@123, PIN: 1234) and Viewer accounts ready.
"""
import os
import sys
import shutil
import sqlite3
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(BASE_DIR))

from app.config import DB_PATH, SNAPSHOTS_DIR, SAMPLES_DIR, MODELS_DIR
from scripts.init_db import init_database


def delete_all_safewatch_data():
    print("=" * 60)
    print("SafeWatch — Deleting All Stored Data, Samples & Snapshots")
    print("=" * 60)

    # 1. Wipe all data tables in SQLite database (safewatch.db)
    db_file = Path(DB_PATH)
    if db_file.exists():
        conn = sqlite3.connect(str(db_file))
        cursor = conn.cursor()
        tables_to_clear = [
            "alerts",
            "events",
            "media_analysis_outputs",
            "face_samples",
            "consents",
            "visitors",
            "access_rules",
            "enrollment_sessions",
            "flats",
            "persons",
            "models",
            "training_jobs",
            "zones",
            "audit_log",
            "admin_pin_attempts",
        ]
        for table in tables_to_clear:
            try:
                cursor.execute(f"DELETE FROM {table};")
                cursor.execute("DELETE FROM sqlite_sequence WHERE name = ?;", (table,))
                print(f"  [DB] Cleared table: {table}")
            except sqlite3.OperationalError:
                pass
        conn.commit()
        conn.close()

    # 2. Delete all snapshot images and uploaded media outputs in app/snapshots/
    snap_deleted = 0
    if SNAPSHOTS_DIR.exists():
        for item in SNAPSHOTS_DIR.iterdir():
            try:
                if item.is_file():
                    item.unlink()
                    snap_deleted += 1
                elif item.is_dir():
                    shutil.rmtree(item)
                    snap_deleted += 1
            except Exception as e:
                print(f"  [Warn] Could not delete {item}: {e}")
    print(f"  [Disk] Deleted {snap_deleted} files/folders from {SNAPSHOTS_DIR}")

    # 3. Delete all enrolled biometric face samples in app/face_samples/
    samples_deleted = 0
    if SAMPLES_DIR.exists():
        for item in SAMPLES_DIR.iterdir():
            try:
                if item.is_file():
                    item.unlink()
                    samples_deleted += 1
                elif item.is_dir():
                    shutil.rmtree(item)
                    samples_deleted += 1
            except Exception as e:
                print(f"  [Warn] Could not delete {item}: {e}")
    print(f"  [Disk] Deleted {samples_deleted} person sample folders/files from {SAMPLES_DIR}")

    # 4. Delete trained user face recognition model versions (model_v*.pkl)
    #    (Preserves core ONNX models in app/models/dl/ and pose/behavior models)
    models_deleted = 0
    if MODELS_DIR.exists():
        for pkl in MODELS_DIR.glob("model_v*.pkl*"):
            try:
                pkl.unlink()
                models_deleted += 1
            except Exception as e:
                print(f"  [Warn] Could not delete {pkl}: {e}")
    print(f"  [Disk] Deleted {models_deleted} trained model version files from {MODELS_DIR}")

    # 5. Re-ensure default Admin (Admin / Admin@123) and Viewer accounts exist
    init_database(force=True)
    print("=" * 60)
    print("SUCCESS: All SafeWatch data has been completely deleted!")
    print("Default Login Ready -> Username: Admin | Password: Admin@123 | PIN: 1234")
    print("=" * 60)


if __name__ == "__main__":
    delete_all_safewatch_data()
