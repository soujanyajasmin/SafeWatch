"""
SafeWatch Production WSGI Entrypoint (Phase 11)
Run with Gunicorn (Linux):
    gunicorn --workers 1 --threads 8 --bind 0.0.0.0:8000 wsgi:application
Run with Waitress (Windows):
    waitress-serve --host=0.0.0.0 --port=8000 --threads=8 wsgi:application
"""

from datetime import datetime, timezone
import os
from pathlib import Path
import sys
import threading

ROOT_DIR = Path(__file__).resolve().parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from werkzeug.middleware.proxy_fix import ProxyFix

from app.api.auth import hash_secret
from app.config import (
    ADMIN_DEFAULT_PASSWORD,
    ADMIN_DEFAULT_PIN,
    ADMIN_USERNAME,
    DB_PATH,
    VIEWER_DEFAULT_PASSWORD,
    VIEWER_USERNAME,
)
from app.db.database import execute_query, fetch_one
from app.db.models import init_schema
from app.flask_app import flask_app
from app.vision.camera_usage import close_abandoned_camera_sessions


def _seed_default_users(db_path):
    """Create default Admin and Viewer accounts if they do not already exist."""
    now_iso = datetime.now(timezone.utc).isoformat()
    defaults = [
        (
            ADMIN_USERNAME,
            ADMIN_DEFAULT_PASSWORD,
            "admin",
            hash_secret(ADMIN_DEFAULT_PIN) if ADMIN_DEFAULT_PIN else None,
            now_iso,
        ),
        (
            VIEWER_USERNAME,
            VIEWER_DEFAULT_PASSWORD,
            "viewer",
            None,
            now_iso,
        ),
    ]
    for username, plain_password, role, pin_hash, created_at in defaults:
        if not username or not plain_password:
            continue
        existing = fetch_one(
            "SELECT id FROM users WHERE username = ?",
            (username,),
            db_path=db_path,
        )
        if not existing:
            execute_query(
                """
                INSERT INTO users (username, password_hash, role, pin_hash, must_change_password, created_at)
                VALUES (?, ?, ?, ?, 0, ?)
                """,
                (username, hash_secret(plain_password), role, pin_hash, created_at),
                db_path=db_path,
            )


def create_production_app(start_background_services: bool = False):
    """Initializes schema, applies reverse-proxy ProxyFix headers, and optionally starts workers."""
    init_schema(DB_PATH)
    _seed_default_users(DB_PATH)
    close_abandoned_camera_sessions(DB_PATH)

    # Trust 1 upstream reverse proxy (e.g., Nginx / Caddy TLS terminator)
    app = ProxyFix(flask_app, x_for=1, x_proto=1, x_host=1, x_prefix=1)

    if start_background_services and getattr(flask_app, "pipeline_instance", None) is None:
        from app.api.health_monitor import background_tasks
        from app.api.retention import run_retention_scheduler
        from app.vision.pipeline import SafeWatchPipeline
        from run_flask import _dispatch_alert

        pipeline = SafeWatchPipeline(db_path=DB_PATH, alert_callback=_dispatch_alert)
        pipeline.start()
        flask_app.pipeline_instance = pipeline
        background_tasks.register("vision_pipeline", status="running")

        stop_evt = threading.Event()
        t = threading.Thread(
            target=run_retention_scheduler,
            args=(stop_evt, DB_PATH),
            daemon=True,
            name="SafeWatchRetention",
        )
        t.start()
        background_tasks.register("retention_scheduler", status="running")

    return app


application = create_production_app(
    start_background_services=os.getenv("SAFEWATCH_WSGI_AUTOSTART", "false").lower() in ("1", "true", "yes")
)