import time
import sqlite3
import os
import cv2
from datetime import datetime, timezone
from fastapi import APIRouter, HTTPException
from pydantic import BaseModel
from app.config import TEST_MODE, DB_PATH, BASE_DIR, SNAPSHOTS_DIR
from app.db.database import execute_query, fetch_one
from scripts.init_db import init_database
from app.api.websocket import ws_manager

__test__ = False  # Prevent pytest from collecting this helper module

router = APIRouter(prefix="/api/test", tags=["test_helpers"])

class TriggerAlertRequest(BaseModel):
    alert_type: str = "unknown_person"
    severity: str = "critical"
    details: str = "Synthetic test alert triggered for automated test"
    confidence: float = 0.88

def verify_test_mode():
    if not TEST_MODE:
        raise HTTPException(status_code=403, detail="Test helper endpoints disabled in production.")

@router.post("/trigger-alert")
def endpoint_trigger_alert(req: TriggerAlertRequest):
    verify_test_mode()
    now = datetime.now(timezone.utc).isoformat()
    snapshot_name = f"test_alert_{time.time_ns()}.jpg"
    snapshot_file = SNAPSHOTS_DIR / snapshot_name
    image = cv2.imread(str(BASE_DIR / "tests" / "assets" / "unknown_face.jpg"))
    if image is None or not cv2.imwrite(str(snapshot_file), image):
        raise HTTPException(status_code=500, detail="Synthetic test snapshot asset is unavailable")
    snapshot_url = f"/static/snapshots/{snapshot_name}"
    camera = fetch_one("SELECT id FROM cameras WHERE is_active = 1 ORDER BY id LIMIT 1")
    if not camera:
        raise HTTPException(status_code=409, detail="No active test camera is configured")

    res_ev = execute_query("""
        INSERT INTO events (type, camera_id, track_id, confidence, snapshot_path, timestamp, status, details)
        VALUES (?, ?, 999, ?, ?, ?, 'new', ?)
    """, (req.alert_type, camera["id"], req.confidence, snapshot_url, now, req.details))

    event_id = res_ev["lastrowid"]

    res_al = execute_query("""
        INSERT INTO alerts (event_id, severity, status, created_at)
        VALUES (?, ?, 'active', ?)
    """, (event_id, req.severity, now))

    alert_id = res_al["lastrowid"]

    # Dispatch WebSocket notification
    payload = {
        "alert_id": alert_id,
        "event_id": event_id,
        "type": req.alert_type,
        "title": "Synthetic Test Alert",
        "severity": req.severity,
        "confidence": req.confidence,
        "snapshot_path": snapshot_url,
        "timestamp": now,
        "track_id": 999,
        "details": req.details
    }
    ws_manager.broadcast_sync(payload)

    return {
        "success": True,
        "alert_id": alert_id,
        "event_id": event_id,
        "snapshot_path": snapshot_url,
        "message": "Synthetic alert injected successfully."
    }

@router.post("/reset-db")
def endpoint_reset_db():
    verify_test_mode()
    # Remove all prior run data before reseeding; force=True alone only resets users.
    with sqlite3.connect(DB_PATH) as conn:
        conn.execute("PRAGMA foreign_keys = OFF")
        sample_paths = [row[0] for row in conn.execute("SELECT image_path FROM face_samples")]
        model_paths = [row[0] for row in conn.execute("SELECT path FROM models")]
        tables = [row[0] for row in conn.execute("SELECT name FROM sqlite_master WHERE type='table' AND name NOT LIKE 'sqlite_%'")]
        for table in tables:
            conn.execute(f'DELETE FROM "{table}"')
        conn.execute("DELETE FROM sqlite_sequence")
        conn.commit()
    for path in sample_paths + model_paths:
        try:
            os.remove(path)
        except FileNotFoundError:
            pass
    if TEST_MODE:
        # Remove only files referenced by the isolated test DB, leaving packaged models intact.
        for candidate in list(SNAPSHOTS_DIR.glob("unknown_track_*.jpg")) + list(SNAPSHOTS_DIR.glob("test_alert_*.jpg")):
            candidate.unlink(missing_ok=True)
    init_database(db_path=DB_PATH, force=True)
    from app.main import pipeline_instance
    if pipeline_instance:
        from app.vision.classifier import SafeWatchFaceRecognizer
        from app.vision.tracker import MultiPersonTracker
        from app.config import CONFIDENCE_THRESHOLD, PCA_DISTANCE_THRESHOLD, VOTING_N_FRAMES, TRACKER_GRACE_PERIOD
        pipeline_instance.recognizer = SafeWatchFaceRecognizer(
            confidence_threshold=CONFIDENCE_THRESHOLD,
            pca_distance_threshold=PCA_DISTANCE_THRESHOLD
        )
        pipeline_instance.tracker = MultiPersonTracker(
            grace_period_sec=TRACKER_GRACE_PERIOD,
            voting_n_frames=VOTING_N_FRAMES
        )
        pipeline_instance.premises_status = "SECURE"
        pipeline_instance.active_alert_count = 0
        pipeline_instance.stat_people_count = 0
        pipeline_instance.stat_vehicle_count = 0
        pipeline_instance.stat_animal_count = 0
    return {"success": True, "message": "Database reset to initial clean seed state."}
