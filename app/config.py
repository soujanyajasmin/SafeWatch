import os
from pathlib import Path

# Paths
BASE_DIR = Path(__file__).resolve().parent.parent
APP_DIR = Path(__file__).resolve().parent
DATA_DIR = BASE_DIR / "data"
CASCADES_DIR = DATA_DIR / "cascades"
SNAPSHOTS_DIR = Path(os.getenv("SNAPSHOTS_DIR", str(APP_DIR / "snapshots")))
RECORDINGS_DIR = Path(os.getenv("RECORDINGS_DIR", str(APP_DIR / "recordings")))
MODELS_DIR = Path(os.getenv("MODELS_DIR", str(APP_DIR / "models")))
SAMPLES_DIR = Path(os.getenv("SAMPLES_DIR", str(APP_DIR / "face_samples")))
STATIC_DIR = APP_DIR / "static"
TEMPLATES_DIR = APP_DIR / "templates"

for d in [DATA_DIR, CASCADES_DIR, SNAPSHOTS_DIR, RECORDINGS_DIR, MODELS_DIR, SAMPLES_DIR]:
    d.mkdir(parents=True, exist_ok=True)

# Environment settings
SAFEWATCH_ENV = os.getenv("SAFEWATCH_ENV", "development").strip().lower()
IS_PRODUCTION = SAFEWATCH_ENV == "production"
BACKUPS_DIR = Path(os.getenv("BACKUPS_DIR", str(BASE_DIR / "backups")))
BACKUPS_DIR.mkdir(parents=True, exist_ok=True)
DEFAULT_DEV_SECRET_KEY = "safewatch-secure-session-key-dev-2026-xyz789"
SECRET_KEY = os.getenv("SECRET_KEY", DEFAULT_DEV_SECRET_KEY)
DB_PATH = os.getenv("DB_PATH", str(BASE_DIR / "safewatch.db"))
TEST_MODE = os.getenv("TEST_MODE", "false").lower() in ("true", "1", "yes")

# Default credentials
ADMIN_USERNAME = os.getenv("ADMIN_USERNAME", "Admin")
ADMIN_DEFAULT_PASSWORD = os.getenv("ADMIN_DEFAULT_PASSWORD", "Admin@123")
ADMIN_DEFAULT_PIN = os.getenv("ADMIN_DEFAULT_PIN", "1234")

VIEWER_USERNAME = os.getenv("VIEWER_USERNAME", "viewer")
VIEWER_DEFAULT_PASSWORD = os.getenv("VIEWER_DEFAULT_PASSWORD", "viewer123!")

# Server settings
HOST = os.getenv("HOST", "0.0.0.0")
PORT = int(os.getenv("PORT", "8000"))
DEBUG = os.getenv("DEBUG", "false").lower() in ("true", "1", "yes")

# Vision Defaults
# Accept a local device index ("0"), video path, HTTP source, or RTSP URL.
# CAMERA_INDEX remains as a backwards-compatible alias for existing installs.
CAMERA_SOURCE = os.getenv("CAMERA_SOURCE", os.getenv("CAMERA_INDEX", "0")).strip()
try:
    CAMERA_INDEX = int(CAMERA_SOURCE)
except ValueError:
    CAMERA_INDEX = 0
CONFIDENCE_THRESHOLD = float(os.getenv("CONFIDENCE_THRESHOLD", "0.70"))
DISPLAY_CONFIDENCE_THRESHOLD = float(os.getenv("DISPLAY_CONFIDENCE_THRESHOLD", "0.90"))
DETECTION_CONFIDENCE_THRESHOLD = float(os.getenv("DETECTION_CONFIDENCE_THRESHOLD", "0.975"))
PCA_DISTANCE_THRESHOLD = float(os.getenv("PCA_DISTANCE_THRESHOLD", "15.0"))
VOTING_N_FRAMES = int(os.getenv("VOTING_N_FRAMES", "5"))
TRACKER_GRACE_PERIOD = float(os.getenv("TRACKER_GRACE_PERIOD", "3.0"))
PROCESS_EVERY_N_FRAMES = int(os.getenv("PROCESS_EVERY_N_FRAMES", "1"))
RETENTION_DAYS = int(os.getenv("RETENTION_DAYS", "30"))
AUTO_CLEANUP_ENABLED = os.getenv("AUTO_CLEANUP_ENABLED", "true").lower() in ("true", "1", "yes")

# Anti-tamper & Behavior thresholds
LOITERING_TIME_SEC = float(os.getenv("LOITERING_TIME_SEC", "8.0"))
RUNNING_SPEED_PIXELS = float(os.getenv("RUNNING_SPEED_PIXELS", "35.0"))
TAMPER_BRIGHTNESS_MIN = float(os.getenv("TAMPER_BRIGHTNESS_MIN", "12.0"))
TAMPER_BRIGHTNESS_MAX = float(os.getenv("TAMPER_BRIGHTNESS_MAX", "248.0"))
TAMPER_BLUR_VAR_MIN = float(os.getenv("TAMPER_BLUR_VAR_MIN", "15.0"))
