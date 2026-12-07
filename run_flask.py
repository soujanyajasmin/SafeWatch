"""
SafeWatch: Pure Flask Application Runner
Usage:
    python run_flask.py
"""
import os
import sys
import threading
from pathlib import Path

# Ensure application directory is in Python path
sys.path.insert(0, str(Path(__file__).resolve().parent))

from app.config import HOST, PORT, DEBUG, DB_PATH
from app.db.models import init_schema
from app.flask_app import flask_app
from app.vision.pipeline import SafeWatchPipeline
from app.api.alert_intelligence import process_intelligent_alert
from app.api.health_monitor import background_tasks
from app.api.live_events import live_events
from app.api.push_notifier import send_push_alert
from app.api.retention import run_retention_scheduler
from app.vision.camera_usage import close_abandoned_camera_sessions


def _dispatch_alert(payload):
    """Runs Phase 8 alert intelligence (classification, dedup, history) then dispatches SSE + FCM push."""
    def _async_push(enriched_payload, db_path):
        threading.Thread(
            target=send_push_alert,
            args=(enriched_payload, db_path),
            daemon=True,
            name="SafeWatchPushDispatch",
        ).start()

    process_intelligent_alert(
        payload,
        db_path=DB_PATH,
        live_publisher=live_events.publish,
        push_sender=_async_push,
    )


def main():
    print("============================================================")
    print("           SafeWatch AI Surveillance (Flask Edition)        ")
    print("============================================================")
    init_schema(DB_PATH)
    close_abandoned_camera_sessions(DB_PATH)

    print("[SafeWatch Flask] Starting vision pipeline...")
    pipeline = SafeWatchPipeline(db_path=DB_PATH, alert_callback=_dispatch_alert)
    pipeline.start()
    background_tasks.register("vision_pipeline", status="running")
    flask_app.pipeline_instance = pipeline
    retention_stop = threading.Event()
    retention_thread = threading.Thread(
        target=run_retention_scheduler,
        args=(retention_stop, DB_PATH),
        daemon=True,
        name="SafeWatchRetention"
    )
    retention_thread.start()
    background_tasks.register("retention_scheduler", status="running")

    print(f"[SafeWatch Flask] Server running at: http://{HOST}:{PORT}/login")
    print(f"[SafeWatch Flask] Primary stream: http://{HOST}:{PORT}/stream/live")
    try:
        flask_app.run(host=HOST, port=PORT, debug=DEBUG, threaded=True)
    finally:
        retention_stop.set()
        retention_thread.join(timeout=2.0)
        background_tasks.mark_stopped("retention_scheduler")
        print("[SafeWatch Flask] Shutting down vision pipeline...")
        pipeline.stop()
        background_tasks.mark_stopped("vision_pipeline")

if __name__ == "__main__":
    main()
