import sys
import os
from pathlib import Path
from datetime import datetime, timezone
import bcrypt

# Add root directory to python path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from app.config import (
    DB_PATH, ADMIN_USERNAME, ADMIN_DEFAULT_PASSWORD, ADMIN_DEFAULT_PIN, CAMERA_SOURCE,
    VIEWER_USERNAME, VIEWER_DEFAULT_PASSWORD, TEST_MODE, BASE_DIR
)
from app.db.database import get_db, execute_query
from app.db.models import init_schema, log_audit

def hash_secret(secret: str) -> str:
    return bcrypt.hashpw(secret.encode("utf-8"), bcrypt.gensalt()).decode("utf-8")

def init_database(db_path=None, force=False):
    target_path = db_path or DB_PATH
    print(f"Initializing database at: {target_path}")

    # Initialize schema
    init_schema(target_path)

    now = datetime.now(timezone.utc).isoformat()

    with get_db(target_path) as conn:
        cursor = conn.cursor()

        # Seed Admin user
        cursor.execute("SELECT id FROM users WHERE LOWER(username) = LOWER(?)", (ADMIN_USERNAME,))
        admin_row = cursor.fetchone()
        must_change_flag = 1 if TEST_MODE else 0
        if not admin_row or force:
            admin_pwd_hash = hash_secret(ADMIN_DEFAULT_PASSWORD)
            admin_pin_hash = hash_secret(ADMIN_DEFAULT_PIN)
            if admin_row and force:
                cursor.execute("""
                    UPDATE users SET username = ?, password_hash = ?, pin_hash = ?, role = 'admin',
                    must_change_password = ?, failed_attempts = 0, locked_until = NULL
                    WHERE id = ?
                """, (ADMIN_USERNAME, admin_pwd_hash, admin_pin_hash, must_change_flag, admin_row["id"]))
                print(f"Reset admin user '{ADMIN_USERNAME}'")
            else:
                cursor.execute("""
                    INSERT INTO users (username, password_hash, role, pin_hash, must_change_password, failed_attempts, created_at)
                    VALUES (?, ?, 'admin', ?, ?, 0, ?)
                """, (ADMIN_USERNAME, admin_pwd_hash, admin_pin_hash, must_change_flag, now))
                print(f"Seeded admin user '{ADMIN_USERNAME}' (must_change_password = {must_change_flag})")

        # Seed Viewer user
        cursor.execute("SELECT id FROM users WHERE username = ?", (VIEWER_USERNAME,))
        viewer_row = cursor.fetchone()
        if not viewer_row or force:
            viewer_pwd_hash = hash_secret(VIEWER_DEFAULT_PASSWORD)
            if viewer_row and force:
                cursor.execute("""
                    UPDATE users SET password_hash = ?, role = 'viewer',
                    must_change_password = 0, failed_attempts = 0, locked_until = NULL
                    WHERE username = ?
                """, (viewer_pwd_hash, VIEWER_USERNAME))
                print(f"Reset viewer user '{VIEWER_USERNAME}'")
            else:
                cursor.execute("""
                    INSERT INTO users (username, password_hash, role, must_change_password, failed_attempts, created_at)
                    VALUES (?, ?, 'viewer', 0, 0, ?)
                """, (VIEWER_USERNAME, viewer_pwd_hash, now))
                print(f"Seeded viewer user '{VIEWER_USERNAME}'")

        # Never bind a physical webcam in test mode. Use the deterministic sample clip.
        camera_source = str(BASE_DIR / "tests" / "assets" / "test_video.mp4") if TEST_MODE else CAMERA_SOURCE
        cursor.execute("SELECT id FROM cameras WHERE source = ?", (camera_source,))
        cam = cursor.fetchone()
        if not cam:
            cursor.execute("""
                INSERT INTO cameras (name, source, sensitivity, snapshot_interval, continuous, is_active, status, created_at)
                VALUES (?, ?, 0.70, 5, 1, 1, 'connected', ?)
            """, ("Test Video Camera" if TEST_MODE else "Laptop Primary Camera", camera_source, now))
            print(f"Seeded default Primary Camera ({camera_source})")
        elif TEST_MODE:
            # Force resets must also replace a pre-existing webcam entry.
            cursor.execute("UPDATE cameras SET name = 'Test Video Camera', source = ?, is_active = 1, status = 'connected' WHERE id = ?", (camera_source, cam['id']))

        # Seed Default Settings
        default_settings = {
            "detect_person": "1",
            "detect_face_recognition": "1",
            "detect_vehicle": "0",
            "detect_animal": "0",
            "detect_object": "0",
            "detect_weapon": "0",
            "notify_unknown_person": "1",
            "notify_loitering": "1",
            "notify_restricted_zone": "1",
            "notify_tampering": "1",
            "detection_confidence_threshold": "0.975",
            "confidence_threshold": "0.70",
            "pca_distance_threshold": "15.0",
            "voting_n_frames": "5",
            "tracker_grace_period": "3.0",
            "minimum_model_validation_accuracy": "55",
            "retention_days": "30",
            "auto_cleanup_enabled": "1",
            "theme": "dark",
            "accent_color": "#3b82f6",
            "font_size": "medium"
        }

        for k, v in default_settings.items():
            cursor.execute("""
                INSERT OR IGNORE INTO settings (key, value, updated_at)
                VALUES (?, ?, ?)
            """, (k, v, now))

        # Log system initialization
        cursor.execute("""
            INSERT INTO audit_log (username, action, details, timestamp, ip_address)
            VALUES ('system', 'database_init', 'SafeWatch database initialized with seed users and settings', ?, '127.0.0.1')
        """, (now,))

    print("Database initialization complete.")

if __name__ == "__main__":
    init_database()
