"""
SafeWatch Production WSGI Entrypoint (Phase 11)
Run with Gunicorn (Linux):
    gunicorn --workers 1 --threads 8 --bind 0.0.0.0:8000 wsgi:application
Run with Waitress (Windows):
    waitress-serve --host=0.0.0.0 --port=8000 --threads=8 wsgi:application
"""

import os
from pathlib import Path
import sys
import threading

ROOT_DIR = Path(__file__).resolve().parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from werkzeug.middleware.proxy_fix import ProxyFix

from app.config import DB_PATH
from app.db.models import init_schema
from app.flask_app import flask_app
from app.vision.camera_usage import close_abandoned_camera_sessions


def create_production_app(start_background_services: bool = False):
    """Initializes schema, applies reverse-proxy ProxyFix headers, and optionally starts workers."""
    init_schema(DB_PATH)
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
