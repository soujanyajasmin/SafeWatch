from datetime import datetime, timezone
import os

from fastapi import APIRouter, BackgroundTasks, HTTPException, Request
from pydantic import BaseModel, Field

from app.api.auth import require_admin_pin
from app.config import SAMPLES_DIR
from app.db.database import execute_query, fetch_all, fetch_one
from app.db.models import log_audit

router = APIRouter(prefix="/api/visitors", tags=["visitors"])


class VisitorCreate(BaseModel):
    name: str = Field(min_length=1, max_length=120)
    block: str = Field(min_length=1)
    flat_number: str = Field(min_length=1)
    valid_from: str
    valid_to: str
    phone: str | None = None
    email: str | None = None
    consent: bool = False
    pin: str


class VisitorWindowUpdate(BaseModel):
    valid_from: str | None = None
    valid_to: str
    pin: str


def _parse_dt(value):
    result = datetime.fromisoformat(value.replace("Z", "+00:00"))
    return result.replace(tzinfo=timezone.utc) if result.tzinfo is None else result


@router.get("")
def list_visitors(state: str = "all"):
    now = datetime.now(timezone.utc).isoformat()
    where = ""
    if state == "active":
        where = "AND v.revoked_at IS NULL AND v.valid_from<=? AND v.valid_to>? AND p.status='active'"
    elif state == "expired":
        where = "AND (v.revoked_at IS NOT NULL OR v.valid_to<=? OR p.status='expired')"
    params = (now, now) if state == "active" else ((now,) if state == "expired" else ())
    visitors = fetch_all(f"""
        SELECT v.*,p.name,p.block,p.flat_number,p.phone,p.email,p.status,p.enrollment_status
        FROM visitors v JOIN persons p ON p.id=v.person_id WHERE 1=1 {where}
        ORDER BY v.valid_to DESC
    """, params)
    return {"visitors": visitors}


@router.post("")
def create_visitor(payload: VisitorCreate, request: Request):
    if not payload.consent:
        raise HTTPException(status_code=400, detail="Visitor biometric enrollment requires explicit consent")
    user = require_admin_pin(request, payload.pin, "visitor_preapproved")
    try:
        start, end = _parse_dt(payload.valid_from), _parse_dt(payload.valid_to)
    except Exception as exc:
        raise HTTPException(status_code=400, detail="Validity window must use ISO date/time") from exc
    if end <= start:
        raise HTTPException(status_code=400, detail="Visitor end time must be after start time")
    now = datetime.now(timezone.utc).isoformat()
    result = execute_query("""
        INSERT INTO persons(name,category,block,flat_number,phone,email,status,consent,consent_timestamp,
          consent_recorded_by,created_by,created_at,updated_at,expiry_date,enrollment_status)
        VALUES(?, 'Visitor', ?, ?, ?, ?, ?, 1, ?, ?, ?, ?, ?, ?, 'pending_enrollment')
    """, (payload.name.strip(), payload.block, payload.flat_number, payload.phone, payload.email,
          "active" if start <= datetime.now(timezone.utc) < end else "inactive", now, user["id"], user["id"], now, now, end.isoformat()))
    person_id = result["lastrowid"]
    execute_query("INSERT INTO consents(person_id,timestamp,recorded_by,method) VALUES(?,?,?,'visitor_preapproval')", (person_id, now, user["id"]))
    execute_query("INSERT INTO visitors(person_id,valid_from,valid_to,created_by) VALUES(?,?,?,?)", (person_id, start.isoformat(), end.isoformat(), user["id"]))
    flat = fetch_one("SELECT id FROM flats WHERE block=? AND number=?", (payload.block, payload.flat_number))
    if not flat:
        execute_query("INSERT INTO flats(block,number,created_at) VALUES(?,?,?)", (payload.block, payload.flat_number, now))
    log_audit(user["username"], "visitor_preapproved", f"Pre-approved visitor '{payload.name}' for {payload.block}/{payload.flat_number} until {end.isoformat()}", user["id"], request.client.host if request.client else "")
    return {"success": True, "person_id": person_id, "visitor_id": fetch_one("SELECT id FROM visitors WHERE person_id=?", (person_id,))["id"], "status": "pending_enrollment"}


@router.put("/{visitor_id}")
def extend_visitor(visitor_id: int, payload: VisitorWindowUpdate, request: Request):
    user = require_admin_pin(request, payload.pin, "visitor_window_updated")
    visitor = fetch_one("SELECT * FROM visitors WHERE id=?", (visitor_id,))
    if not visitor:
        raise HTTPException(status_code=404, detail="Visitor not found")
    start_value = payload.valid_from or visitor["valid_from"]
    try:
        start, end = _parse_dt(start_value), _parse_dt(payload.valid_to)
    except Exception as exc:
        raise HTTPException(status_code=400, detail="Validity window must use ISO date/time") from exc
    if end <= start:
        raise HTTPException(status_code=400, detail="Visitor end time must be after start time")
    now = datetime.now(timezone.utc).isoformat()
    execute_query("UPDATE visitors SET valid_from=?,valid_to=?,revoked_at=NULL WHERE id=?", (start.isoformat(), end.isoformat(), visitor_id))
    execute_query("UPDATE persons SET expiry_date=?,status=?,updated_at=? WHERE id=?",
                  (end.isoformat(), "active" if start <= datetime.now(timezone.utc) < end else "inactive", now, visitor["person_id"]))
    log_audit(user["username"], "visitor_window_updated", f"Extended visitor #{visitor_id} through {end.isoformat()}", user["id"], request.client.host if request.client else "")
    return {"success": True, "visitor_id": visitor_id, "valid_to": end.isoformat()}


@router.delete("/{visitor_id}")
def revoke_visitor(visitor_id: int, request: Request, background_tasks: BackgroundTasks, pin: str):
    user = require_admin_pin(request, pin, "visitor_revoked")
    visitor = fetch_one("SELECT * FROM visitors WHERE id=?", (visitor_id,))
    if not visitor:
        raise HTTPException(status_code=404, detail="Visitor not found")
    now = datetime.now(timezone.utc).isoformat()
    execute_query("UPDATE visitors SET revoked_at=? WHERE id=?", (now, visitor_id))
    execute_query("UPDATE persons SET status='inactive',updated_at=? WHERE id=?", (now, visitor["person_id"]))
    _remove_samples(visitor["person_id"])
    from app.main import pipeline_instance
    if pipeline_instance:
        background_tasks.add_task(pipeline_instance.retrain_model)
    log_audit(user["username"], "visitor_revoked", f"Revoked visitor #{visitor_id}; biometric samples removed", user["id"], request.client.host if request.client else "")
    return {"success": True, "retraining_scheduled": bool(pipeline_instance)}


def _remove_samples(person_id):
    samples = fetch_all("SELECT image_path FROM face_samples WHERE person_id=?", (person_id,))
    for sample in samples:
        path = os.path.abspath(sample["image_path"])
        if os.path.commonpath([os.path.abspath(SAMPLES_DIR), path]) == os.path.abspath(SAMPLES_DIR):
            try:
                os.remove(path)
            except FileNotFoundError:
                pass
    execute_query("DELETE FROM face_samples WHERE person_id=?", (person_id,))


def expire_due_visitors():
    """Expire visitors at their time window end and remove their biometric samples."""
    now = datetime.now(timezone.utc).isoformat()
    expired = fetch_all("SELECT id,person_id FROM visitors WHERE revoked_at IS NULL AND valid_to<=?", (now,))
    if not expired:
        return {"expired": 0}
    for row in expired:
        execute_query("UPDATE persons SET status='expired',updated_at=? WHERE id=?", (now, row["person_id"]))
        execute_query("UPDATE visitors SET revoked_at=? WHERE id=?", (now, row["id"]))
        _remove_samples(row["person_id"])
    from app.main import pipeline_instance
    if pipeline_instance:
        for row in expired:
            pipeline_instance.recognizer.exclude_person(row["person_id"])
        pipeline_instance.retrain_model()
    return {"expired": len(expired)}
