import json
import os
from datetime import datetime, timezone

from fastapi import APIRouter, BackgroundTasks, HTTPException, Request
from pydantic import BaseModel

from app.api.auth import require_admin_pin, require_admin_request
from app.db.database import execute_query, fetch_all, fetch_one
from app.db.models import log_audit

router = APIRouter(prefix="/api/training", tags=["training"])
model_router = APIRouter(prefix="/api/models", tags=["models"])


class RollbackRequest(BaseModel):
    pin: str


def _broadcast_training(data):
    from app.api.websocket import ws_manager
    ws_manager.broadcast_sync({"type": "training_progress", **data})


def _run_training_job(pipeline, job_id: int, user_id: int | None, action: str):
    started = datetime.now(timezone.utc).isoformat()
    execute_query("UPDATE training_jobs SET status='running',progress=1 WHERE id=?", (job_id,))
    def progress(percent, epoch=0, message=""):
        execute_query("UPDATE training_jobs SET progress=?,epoch=? WHERE id=?", (percent, epoch, job_id))
        _broadcast_training({"job_id": job_id, "status": "running", "progress": percent, "epoch": epoch, "message": message})
    try:
        result = pipeline.retrain_model(progress_callback=progress)
        now = datetime.now(timezone.utc).isoformat()
        if result.get("success"):
            execute_query("""
                UPDATE training_jobs SET status='completed',progress=100,validation_accuracy=?,
                  completed_at=?,model_version=? WHERE id=?
            """, (result.get("validation_accuracy", result.get("accuracy", 0)), now, result.get("version"), job_id))
            log_audit("system", action, f"Model v{result.get('version')} validated at {result.get('validation_accuracy', result.get('accuracy', 0))}%", user_id)
            _broadcast_training({"job_id": job_id, "status": "completed", "progress": 100,
                                 "validation_accuracy": result.get("validation_accuracy", result.get("accuracy", 0)),
                                 "model_version": result.get("version")})
        else:
            execute_query("UPDATE training_jobs SET status='failed',error=?,completed_at=? WHERE id=?",
                          (result.get("message", "Training failed"), now, job_id))
            _broadcast_training({"job_id": job_id, "status": "failed", "progress": 100,
                                 "error": result.get("message", "Training failed")})
    except Exception as exc:
        now = datetime.now(timezone.utc).isoformat()
        execute_query("UPDATE training_jobs SET status='failed',error=?,completed_at=? WHERE id=?", (str(exc), now, job_id))
        _broadcast_training({"job_id": job_id, "status": "failed", "progress": 100, "error": str(exc)})


def _schedule(pipeline, background_tasks, user_id, action):
    active = fetch_one("SELECT id FROM training_jobs WHERE status='running' ORDER BY id DESC LIMIT 1")
    if active:
        return {"success": True, "scheduled": False, "job_id": active["id"], "message": "Training is already running"}
    now = datetime.now(timezone.utc).isoformat()
    result = execute_query("INSERT INTO training_jobs(status,progress,started_at) VALUES('queued',0,?)", (now,))
    job_id = result["lastrowid"]
    background_tasks.add_task(_run_training_job, pipeline, job_id, user_id, action)
    return {"success": True, "scheduled": True, "job_id": job_id,
            "previous_version": pipeline.recognizer.model_version,
            "message": "Model training queued in the background"}


@router.post("/retrain")
@model_router.post("/retrain")
def retrain_model_endpoint(background_tasks: BackgroundTasks, request: Request):
    user = require_admin_request(request)
    from app.main import pipeline_instance
    if not pipeline_instance:
        raise HTTPException(status_code=503, detail="Vision pipeline inactive")
    return _schedule(pipeline_instance, background_tasks, user["id"], "manual_retrain")


@router.get("/status")
def get_model_status():
    from app.main import pipeline_instance
    recognizer = pipeline_instance.recognizer if pipeline_instance else None
    job = fetch_one("SELECT * FROM training_jobs ORDER BY id DESC LIMIT 1")
    latest = fetch_one("SELECT * FROM models WHERE status='active' ORDER BY version DESC LIMIT 1")
    return {
        "is_trained": recognizer.is_trained if recognizer else False,
        "model_version": recognizer.model_version if recognizer else (latest["version"] if latest else 0),
        "accuracy": recognizer.accuracy if recognizer else (latest["accuracy"] if latest else 0.0),
        "validation_accuracy": recognizer.validation_accuracy if recognizer else (latest.get("validation_accuracy", latest["accuracy"]) if latest else 0.0),
        "enrolled_persons": len(recognizer.classes) if recognizer else 0,
        "pca_components": int(recognizer.pca.n_components_) if (recognizer and recognizer.pca) else 0,
        "job": job
    }


@model_router.get("")
def list_models():
    return {"models": fetch_all("SELECT id,version,accuracy,validation_accuracy,people_count,sample_count,pca_components,path,created_at,status,failure_reason FROM models ORDER BY version DESC")}


@router.get("/history")
def model_history():
    return list_models()


@model_router.post("/{version}/rollback")
def rollback_model(version: int, payload: RollbackRequest, request: Request):
    user = require_admin_pin(request, payload.pin, "model_rollback")
    target = fetch_one("SELECT * FROM models WHERE version=?", (version,))
    if not target or not os.path.isfile(target["path"]):
        raise HTTPException(status_code=404, detail="Model version is not available")
    classes = json.loads(target["classes_json"] or "{}")
    person_ids = {str(pid) for pid in classes.keys() if str(pid) != "-1"}
    if person_ids:
        placeholders = ",".join("?" for _ in person_ids)
        active = {str(row["id"]) for row in fetch_all(
            f"SELECT id FROM persons WHERE consent=1 AND status='active' AND id IN ({placeholders})", tuple(int(pid) for pid in person_ids))}
        if active != person_ids:
            raise HTTPException(status_code=409, detail="This model contains people who are no longer active; rollback would restore deleted or blocked identities")
    from app.main import pipeline_instance
    if not pipeline_instance:
        raise HTTPException(status_code=503, detail="Vision pipeline inactive")
    from app.vision.classifier import SafeWatchFaceRecognizer
    candidate = SafeWatchFaceRecognizer(
        confidence_threshold=pipeline_instance.recognizer.confidence_threshold,
        pca_distance_threshold=pipeline_instance.recognizer.pca_distance_threshold)
    if not candidate.load(target["path"]):
        raise HTTPException(status_code=500, detail="Could not load model file")
    minimum = float((pipeline_instance._get_settings_dict().get("minimum_model_validation_accuracy") or "0") or 0)
    if candidate.validation_accuracy < minimum:
        raise HTTPException(status_code=409, detail="This model is below the configured minimum validation accuracy")
    now = datetime.now(timezone.utc).isoformat()
    execute_query("UPDATE models SET status='archived' WHERE status='active'")
    execute_query("UPDATE models SET status='active' WHERE version=?", (version,))
    with pipeline_instance.lock:
        pipeline_instance.recognizer = candidate
    log_audit(user["username"], "model_rollback", f"Activated model v{version}", user["id"], request.client.host if request.client else "")
    _broadcast_training({"status": "rollback", "model_version": version, "timestamp": now})
    return {"success": True, "active_version": version}

