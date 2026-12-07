import base64
import os
import uuid
from datetime import datetime, timezone

import cv2
import numpy as np
from fastapi import APIRouter, BackgroundTasks, HTTPException, Request
from pydantic import BaseModel, Field

from app.api.auth import require_admin_pin, require_admin_request
from app.config import SAMPLES_DIR
from app.db.database import execute_query, fetch_all, fetch_one
from app.db.models import log_audit
from app.vision.anti_spoof import LivenessDetector
from app.vision.enrollment_quality import assess_enrollment_frame

router = APIRouter(prefix="/api/enrollment", tags=["enrollment"])
TARGET_SAMPLES_COUNT = 40
MIN_SAMPLES_COUNT = 30
_session_liveness: dict[str, LivenessDetector] = {}


class StartEnrollmentRequest(BaseModel):
    name: str = Field(min_length=1, max_length=120)
    pin: str
    consent: bool
    category: str = "Tenant"
    block: str | None = None
    flat_number: str | None = None
    phone: str | None = None
    email: str | None = None
    expiry_date: str | None = None
    person_id: int | None = None
    duplicate_confirmed: bool = False


class CaptureFrameRequest(BaseModel):
    person_id: int | None = None
    session_id: str | None = None
    image_base64: str | None = None


class FinishEnrollmentRequest(BaseModel):
    person_id: int
    session_id: str | None = None


class CancelEnrollmentRequest(BaseModel):
    session_id: str


class RetakeRequest(BaseModel):
    pin: str


class ConfirmDuplicateRequest(BaseModel):
    session_id: str
    pin: str
    confirm: bool


def _frame_from_request(payload):
    if payload.image_base64:
        try:
            raw = base64.b64decode(payload.image_base64.split(",")[-1], validate=True)
            return cv2.imdecode(np.frombuffer(raw, np.uint8), cv2.IMREAD_COLOR)
        except Exception:
            raise HTTPException(status_code=400, detail="Invalid webcam image data")
    from app.main import pipeline_instance
    camera = pipeline_instance.get_camera_stream() if pipeline_instance else None
    return camera.get_frame() if camera else None


def _duplicate_match(person_id, image_hash):
    previous = fetch_all("""
        SELECT p.id AS person_id,p.name,s.image_hash
        FROM face_samples s JOIN persons p ON p.id=s.person_id
        WHERE p.id!=? AND p.status IN ('active','pending enrollment') AND s.image_hash IS NOT NULL
    """, (person_id,))
    for sample in previous:
        known_hash = sample["image_hash"]
        if known_hash and len(known_hash) == len(image_hash):
            distance = sum(a != b for a, b in zip(known_hash, image_hash))
            if distance <= 5:
                return {"person_id": sample["person_id"], "name": sample["name"], "distance": distance}
    return None


@router.post("/start")
def start_enrollment(payload: StartEnrollmentRequest, request: Request):
    if not payload.consent:
        raise HTTPException(status_code=400, detail="Consent is mandatory to enroll biometric data")
    if payload.category not in ("Owner", "Tenant", "Family Member", "Staff", "Visitor"):
        raise HTTPException(status_code=400, detail="Unsupported person category")
    if payload.category == "Visitor" and not payload.expiry_date:
        raise HTTPException(status_code=400, detail="Visitor expiry date is required")
    user = require_admin_pin(request, payload.pin, "enrollment_started")
    now = datetime.now(timezone.utc).isoformat()
    person = fetch_one("SELECT * FROM persons WHERE id=?", (payload.person_id,)) if payload.person_id else fetch_one("SELECT * FROM persons WHERE name=?", (payload.name.strip(),))
    if person and payload.person_id is None:
        raise HTTPException(status_code=409, detail=f"A person named {person['name']} already exists; use re-enrollment or confirm the duplicate")
    if person:
        person_id = person["id"]
        execute_query("""
            UPDATE persons SET category=?,block=?,flat_number=?,phone=?,email=?,consent=1,
              consent_timestamp=?,consent_recorded_by=?,expiry_date=?,status='active',
              enrollment_status='capturing',updated_at=? WHERE id=?
        """, (payload.category, payload.block, payload.flat_number, payload.phone, payload.email,
              now, user["id"], payload.expiry_date, now, person_id))
    else:
        result = execute_query("""
            INSERT INTO persons(name,category,block,flat_number,phone,email,status,consent,
              consent_timestamp,consent_recorded_by,created_by,created_at,updated_at,expiry_date,enrollment_status)
            VALUES(?,?,?,?,?,?,'active',1,?,?,?,?,?,?, 'capturing')
        """, (payload.name.strip(), payload.category, payload.block, payload.flat_number,
              payload.phone, payload.email, now, user["id"], user["id"], now, now, payload.expiry_date))
        person_id = result["lastrowid"]
    execute_query("INSERT INTO consents(person_id,timestamp,recorded_by,method) VALUES(?,?,?,'live_capture')", (person_id, now, user["id"]))
    person_dir = SAMPLES_DIR / f"person_{person_id}"
    person_dir.mkdir(parents=True, exist_ok=True)
    try:
        os.chmod(person_dir, 0o700)
    except OSError:
        pass
    session_id = uuid.uuid4().hex
    execute_query("INSERT INTO enrollment_sessions(id,person_id,created_by,started_at,target_samples,duplicate_confirmed) VALUES(?,?,?,?,?,?)",
                  (session_id, person_id, user["id"], now, TARGET_SAMPLES_COUNT, int(payload.duplicate_confirmed)))
    _session_liveness[session_id] = LivenessDetector(history_len=15)
    log_audit(user["username"], "enrollment_started", f"Started biometric enrollment for person #{person_id}", user["id"], request.client.host if request.client else "")
    return {"success": True, "session_id": session_id, "person_id": person_id, "name": payload.name.strip(),
            "target_samples": TARGET_SAMPLES_COUNT, "minimum_samples": MIN_SAMPLES_COUNT,
            "guidance": ["look straight", "turn slightly left", "turn slightly right", "look up", "look down", "move closer"]}


@router.post("/frame")
@router.post("/capture")
def capture_frame(payload: CaptureFrameRequest, request: Request):
    user = require_admin_request(request)
    session = fetch_one("SELECT * FROM enrollment_sessions WHERE id=? AND state='capturing'", (payload.session_id,)) if payload.session_id else None
    if not session:
        raise HTTPException(status_code=400, detail="An active enrollment session is required for liveness checks")
    person_id = session["person_id"] if session else payload.person_id
    if session and session["created_by"] != user["id"]:
        raise HTTPException(status_code=403, detail="Enrollment session belongs to another administrator")
    if not person_id:
        raise HTTPException(status_code=400, detail="person_id or session_id is required")
    person = fetch_one("SELECT * FROM persons WHERE id=?", (person_id,))
    if not person or not person["consent"]:
        raise HTTPException(status_code=404, detail="Consented enrollment person not found")
    frame = _frame_from_request(payload)
    from app.main import pipeline_instance
    detector = pipeline_instance.detector if pipeline_instance else None
    if detector is None:
        from app.vision.detector import CascadeDetector
        detector = CascadeDetector()
    existing_hashes = {row["image_hash"] for row in fetch_all("SELECT image_hash FROM face_samples WHERE person_id=? AND image_hash IS NOT NULL", (person_id,))}
    result = assess_enrollment_frame(frame, detector, prior_hashes=existing_hashes)
    if not result["accepted"]:
        if session:
            execute_query("UPDATE enrollment_sessions SET last_quality=? WHERE id=?", (result["quality"], session["id"]))
        return {"accepted": False, "quality": result["quality"], "reason": result["reason"],
                "sample_count": len(existing_hashes), "target_samples": TARGET_SAMPLES_COUNT}

    duplicate = _duplicate_match(person_id, result["image_hash"])
    if duplicate:
        # The administrator must confirm a possible match before the sample is accepted.
        if not session or not session["duplicate_confirmed"]:
            return {"accepted": False, "quality": "duplicate_candidate", "reason": f"This face may already be enrolled as {duplicate['name']}",
                    "duplicate_person": duplicate, "requires_confirmation": True}

    if session:
        liveness = _session_liveness.setdefault(session["id"], LivenessDetector(history_len=15))
        gray = cv2.cvtColor(result["face_crop"], cv2.COLOR_BGR2GRAY)
        eyes = detector.detect_eyes(gray)
        is_live, live_confidence, live_reason = liveness.check_liveness(session["id"], gray, len(eyes))
        if live_reason == "Accumulating frames":
            return {"accepted": False, "quality": "liveness_check", "reason": "Liveness check: blink or move slightly while facing the camera"}
        if not is_live:
            return {"accepted": False, "quality": "liveness_failed", "reason": f"Liveness check failed: {live_reason}"}

    now = datetime.now(timezone.utc).isoformat()
    existing_count = fetch_one("SELECT COUNT(*) AS n FROM face_samples WHERE person_id=?", (person_id,))["n"]
    session_count = session["accepted_samples"] if session else existing_count
    sample_path = SAMPLES_DIR / f"person_{person_id}" / f"sample_{existing_count + 1:03d}.jpg"
    if result["processed"] is None or not cv2.imwrite(str(sample_path), result["processed"]):
        raise HTTPException(status_code=500, detail="Could not save the accepted face sample")
    try:
        os.chmod(sample_path, 0o600)
    except OSError:
        pass
    inserted = execute_query("INSERT INTO face_samples(person_id,image_path,quality_score,image_hash,source,enrollment_session_id,created_at) VALUES(?,?,?,?,?,?,?)",
                  (person_id, str(sample_path), result["quality_score"], result["image_hash"], "live", session["id"] if session else None, now))
    session_count += 1
    progress = min(100, round(session_count / TARGET_SAMPLES_COUNT * 100))
    if session:
        execute_query("UPDATE enrollment_sessions SET accepted_samples=?,last_quality='good' WHERE id=?", (session_count, session["id"]))
    return {"accepted": True, "quality": "good", "quality_score": result["quality_score"],
            "sample_id": inserted["lastrowid"], "sample_count": session_count, "target_samples": TARGET_SAMPLES_COUNT,
            "progress_percent": progress, "liveness": "verified",
            "message": "Quality and liveness verified; sample accepted"}


@router.post("/confirm-duplicate")
def confirm_duplicate(payload: ConfirmDuplicateRequest, request: Request):
    if not payload.confirm:
        raise HTTPException(status_code=400, detail="Explicit duplicate confirmation is required")
    user = require_admin_pin(request, payload.pin, "duplicate_face_confirmed")
    session = fetch_one("SELECT * FROM enrollment_sessions WHERE id=? AND state='capturing'", (payload.session_id,))
    if not session:
        raise HTTPException(status_code=404, detail="Active enrollment session not found")
    if session["created_by"] != user["id"]:
        raise HTTPException(status_code=403, detail="Enrollment session belongs to another administrator")
    execute_query("UPDATE enrollment_sessions SET duplicate_confirmed=1 WHERE id=?", (payload.session_id,))
    return {"success": True, "message": "Possible duplicate confirmed by administrator"}


@router.delete("/sample/{sample_id}")
def retake_sample(sample_id: int, request: Request, background_tasks: BackgroundTasks, pin: str):
    user = require_admin_pin(request, pin, "enrollment_sample_removed")
    sample = fetch_one("""
        SELECT s.*, es.id AS session_id, es.created_by
        FROM face_samples s LEFT JOIN enrollment_sessions es ON es.id=s.enrollment_session_id
        WHERE s.id=?
    """, (sample_id,))
    if not sample:
        raise HTTPException(status_code=404, detail="Sample not found")
    if sample["created_by"] and sample["created_by"] != user["id"]:
        raise HTTPException(status_code=403, detail="Enrollment session belongs to another administrator")
    path = os.path.abspath(sample["image_path"])
    if os.path.commonpath([os.path.abspath(SAMPLES_DIR), path]) == os.path.abspath(SAMPLES_DIR):
        try:
            os.remove(path)
        except FileNotFoundError:
            pass
    execute_query("DELETE FROM face_samples WHERE id=?", (sample_id,))
    if sample["session_id"]:
        count = fetch_one("SELECT COUNT(*) AS n FROM face_samples WHERE enrollment_session_id=?", (sample["session_id"],))["n"]
        execute_query("UPDATE enrollment_sessions SET accepted_samples=? WHERE id=?", (count, sample["session_id"]))
    else:
        from app.main import pipeline_instance
        if pipeline_instance:
            from app.api.training import _schedule
            _schedule(pipeline_instance, background_tasks, user["id"], "face_sample_removed")
    return {"success": True, "sample_id": sample_id}


@router.post("/finish")
def finish_enrollment(payload: FinishEnrollmentRequest, background_tasks: BackgroundTasks, request: Request):
    user = require_admin_request(request)
    person = fetch_one("SELECT * FROM persons WHERE id=?", (payload.person_id,))
    if not person:
        raise HTTPException(status_code=404, detail="Person not found")
    if not person["consent"]:
        raise HTTPException(status_code=400, detail="Consent is required before training")
    session = fetch_one("SELECT * FROM enrollment_sessions WHERE id=? AND person_id=? AND state='capturing'", (payload.session_id, payload.person_id)) if payload.session_id else None
    if session and session["created_by"] != user["id"]:
        raise HTTPException(status_code=403, detail="Enrollment session belongs to another administrator")
    sample_count = session["accepted_samples"] if session else fetch_one("SELECT COUNT(*) AS n FROM face_samples WHERE person_id=?", (payload.person_id,))["n"]
    if sample_count < MIN_SAMPLES_COUNT:
        raise HTTPException(status_code=400, detail=f"At least {MIN_SAMPLES_COUNT} quality-accepted samples are required; got {sample_count}")
    if session:
        execute_query("UPDATE enrollment_sessions SET state='training' WHERE id=?", (session["id"],))
        _session_liveness.pop(session["id"], None)
    execute_query("UPDATE persons SET enrollment_status='training',updated_at=? WHERE id=?", (datetime.now(timezone.utc).isoformat(), payload.person_id))
    from app.main import pipeline_instance
    if not pipeline_instance:
        raise HTTPException(status_code=503, detail="Vision pipeline is not running")
    old_version = pipeline_instance.recognizer.model_version
    background_tasks.add_task(_finish_retraining, pipeline_instance, payload.person_id, payload.session_id, user["id"])
    return {"success": True, "scheduled": True, "previous_version": old_version,
            "sample_count": sample_count, "message": "Samples accepted; model training scheduled in the background"}


def _finish_retraining(pipeline, person_id, session_id, user_id):
    result = pipeline.retrain_model()
    status = "active" if result.get("success") else "training_failed"
    execute_query("UPDATE persons SET enrollment_status=?,updated_at=? WHERE id=?",
                  ("enrolled" if result.get("success") else "training_failed", datetime.now(timezone.utc).isoformat(), person_id))
    if session_id:
        execute_query("UPDATE enrollment_sessions SET state=? WHERE id=?", (status, session_id))
    if result.get("success"):
        log_audit("system", "enrollment_training_completed", f"Person #{person_id}; model v{result.get('version')}", user_id)
    else:
        log_audit("system", "enrollment_training_failed", result.get("message", "Unknown training error"), user_id)


@router.post("/cancel")
def cancel_enrollment(payload: CancelEnrollmentRequest, request: Request):
    user = require_admin_request(request)
    session = fetch_one("SELECT * FROM enrollment_sessions WHERE id=?", (payload.session_id,))
    if not session:
        return {"success": True, "cancelled": False}
    if session["created_by"] != user["id"]:
        raise HTTPException(status_code=403, detail="Enrollment session belongs to another administrator")
    samples = fetch_all("SELECT id,image_path FROM face_samples WHERE enrollment_session_id=?", (payload.session_id,))
    for sample in samples:
        path = os.path.abspath(sample["image_path"])
        if os.path.commonpath([os.path.abspath(SAMPLES_DIR), path]) == os.path.abspath(SAMPLES_DIR):
            try:
                os.remove(path)
            except FileNotFoundError:
                pass
    execute_query("DELETE FROM face_samples WHERE enrollment_session_id=?", (payload.session_id,))
    execute_query("UPDATE enrollment_sessions SET state='cancelled' WHERE id=?", (payload.session_id,))
    remaining = fetch_one("SELECT COUNT(*) AS n FROM face_samples WHERE person_id=?", (session["person_id"],))["n"]
    execute_query("UPDATE persons SET status=?,enrollment_status=?,updated_at=? WHERE id=?",
                  ("active" if remaining else "pending enrollment", "enrolled" if remaining else "pending_enrollment",
                   datetime.now(timezone.utc).isoformat(), session["person_id"]))
    _session_liveness.pop(payload.session_id, None)
    log_audit(user["username"], "enrollment_cancelled", f"Cancelled enrollment session for person #{session['person_id']}", user["id"], request.client.host if request.client else "")
    return {"success": True, "cancelled": True, "person_id": session["person_id"]}
