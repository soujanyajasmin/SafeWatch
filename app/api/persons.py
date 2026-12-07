import csv
import io
import os
import shutil
from datetime import datetime, timezone
from typing import Literal

import cv2
from fastapi import APIRouter, BackgroundTasks, File, Form, HTTPException, Query, Request, UploadFile
from fastapi.responses import FileResponse
from pydantic import BaseModel, Field, model_validator

from app.api.auth import require_admin_pin, require_admin_request, authenticated_request_user, check_secret
from app.config import SAMPLES_DIR, SNAPSHOTS_DIR
from app.db.database import execute_query, fetch_all, fetch_one
from app.db.models import get_user_by_id, log_audit

router = APIRouter(tags=["people"])
PersonCategory = Literal["Owner", "Tenant", "Family Member", "Staff", "Visitor"]
PersonStatus = Literal["active", "expired", "blocked", "inactive", "pending enrollment"]


class PersonPayload(BaseModel):
    name: str = Field(min_length=1, max_length=120)
    category: PersonCategory = "Tenant"
    block: str | None = Field(default=None, max_length=80)
    flat_number: str | None = Field(default=None, max_length=40)
    phone: str | None = Field(default=None, max_length=40)
    email: str | None = Field(default=None, max_length=254)
    profile_photo: str | None = None
    status: PersonStatus = "pending enrollment"
    notes: str = Field(default="", max_length=2000)
    consent: bool = False
    expiry_date: str | None = None
    pin: str

    @model_validator(mode="after")
    def visitor_needs_expiry(self):
        if self.category == "Visitor" and not self.expiry_date:
            raise ValueError("Visitor expiry date is required")
        if self.email and "@" not in self.email:
            raise ValueError("Email address is invalid")
        return self


class PersonUpdate(BaseModel):
    name: str | None = Field(default=None, min_length=1, max_length=120)
    category: PersonCategory | None = None
    block: str | None = None
    flat_number: str | None = None
    phone: str | None = None
    email: str | None = None
    profile_photo: str | None = None
    status: PersonStatus | None = None
    notes: str | None = None
    expiry_date: str | None = None
    pin: str


class PromoteRequest(BaseModel):
    name: str
    snapshot_path: str
    pin: str
    consent: bool = False
    category: PersonCategory = "Tenant"
    block: str | None = None
    flat_number: str | None = None


class BlockRequest(BaseModel):
    pin: str
    reason: str = Field(default="Blocked by administrator", max_length=500)


class FlatPayload(BaseModel):
    block: str = Field(min_length=1, max_length=80)
    number: str = Field(min_length=1, max_length=40)
    primary_contact_id: int | None = None
    pin: str


class ResidentLoginPayload(BaseModel):
    username: str = Field(min_length=3, max_length=80)
    password: str = Field(min_length=8, max_length=200)
    pin: str


def _ensure_flat(block, number, primary_contact_id=None):
    if not block or not number:
        return None
    row = fetch_one("SELECT id FROM flats WHERE block=? AND number=?", (block.strip(), number.strip()))
    if row:
        if primary_contact_id:
            execute_query("UPDATE flats SET primary_contact_id=? WHERE id=?", (primary_contact_id, row["id"]))
        return row["id"]
    result = execute_query("INSERT INTO flats(block,number,primary_contact_id,created_at) VALUES(?,?,?,?)",
                           (block.strip(), number.strip(), primary_contact_id, datetime.now(timezone.utc).isoformat()))
    return result["lastrowid"]


def _person_json(person_id):
    return fetch_one("""
        SELECT p.*, p.name AS full_name, f.id AS flat_id,
               f.primary_contact_id,
               (SELECT COUNT(*) FROM face_samples s WHERE s.person_id=p.id) AS sample_count
        FROM persons p
        LEFT JOIN flats f ON f.block=p.block AND f.number=p.flat_number
        WHERE p.id=?
    """, (person_id,))


@router.get("/api/persons", tags=["people"])
def list_persons(request: Request, search: str = "", block: str | None = None,
                 flat: str | None = None, category: PersonCategory | None = None,
                 status: PersonStatus | None = None, sort: str = "name",
                 page: int = Query(1, ge=1), page_size: int = Query(50, ge=1, le=200),
                 group_by_flat: bool = False):
    user = authenticated_request_user(request)
    where, params = [], []
    if search.strip():
        where.append("(p.name LIKE ? OR p.phone LIKE ? OR p.email LIKE ?)")
        params.extend([f"%{search.strip()}%"] * 3)
    if block:
        where.append("p.block = ?"); params.append(block)
    if flat:
        where.append("p.flat_number = ?"); params.append(flat)
    if category:
        where.append("p.category = ?"); params.append(category)
    if status:
        where.append("p.status = ?"); params.append(status)
    if user and user.get("role") == "resident":
        resident = get_user_by_id(user["id"])
        contact = fetch_one("SELECT block,flat_number FROM persons WHERE id=?", (resident.get("person_id"),)) if resident and resident.get("person_id") else None
        if not contact:
            raise HTTPException(status_code=403, detail="Resident account is not linked to a flat")
        where.extend(["p.block=?", "p.flat_number=?"]); params.extend([contact["block"], contact["flat_number"]])
    order_by = {"name": "p.name COLLATE NOCASE", "category": "p.category", "flat": "p.block,p.flat_number,p.name", "created": "p.created_at DESC", "expiry": "p.expiry_date"}.get(sort, "p.name COLLATE NOCASE")
    where_sql = " WHERE " + " AND ".join(where) if where else ""
    total = fetch_one(f"SELECT COUNT(*) AS n FROM persons p{where_sql}", tuple(params))["n"]
    rows = fetch_all(f"""
        SELECT p.*, p.name AS full_name,
          (SELECT COUNT(*) FROM face_samples s WHERE s.person_id=p.id) AS sample_count,
          f.primary_contact_id, f.id AS flat_id
        FROM persons p LEFT JOIN flats f ON f.block=p.block AND f.number=p.flat_number
        {where_sql} ORDER BY {order_by} LIMIT ? OFFSET ?
    """, tuple(params + [page_size, (page - 1) * page_size]))
    grouped = {}
    for person in rows:
        key = f"{person.get('block') or '—'} / {person.get('flat_number') or '—'}"
        grouped.setdefault(key, []).append(person)
    return {"persons": rows, "total": total, "page": page, "page_size": page_size,
            "groups": grouped if group_by_flat else None}


@router.post("/api/persons", tags=["people"])
def create_person(payload: PersonPayload, request: Request):
    user = require_admin_pin(request, payload.pin, "person_created")
    if payload.status == "active" and not payload.consent:
        raise HTTPException(status_code=400, detail="Consent is mandatory before biometric enrollment")
    if payload.category == "Visitor":
        _validate_visitor_window(payload.expiry_date, None)
    now = datetime.now(timezone.utc).isoformat()
    flat_id = _ensure_flat(payload.block, payload.flat_number)
    try:
        result = execute_query("""
            INSERT INTO persons(name,category,block,flat_number,phone,email,profile_photo,status,notes,
              consent,consent_timestamp,consent_recorded_by,created_by,created_at,updated_at,expiry_date,enrollment_status)
            VALUES(?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?)
        """, (payload.name.strip(), payload.category, payload.block, payload.flat_number, payload.phone,
              payload.email, payload.profile_photo, "active" if payload.consent else "pending enrollment",
              payload.notes, 1 if payload.consent else 0, now if payload.consent else "",
              user["id"] if payload.consent else None, user["id"], now, now, payload.expiry_date,
              "pending_enrollment"))
    except Exception as exc:
        raise HTTPException(status_code=409, detail="A person with this name may already exist") from exc
    pid = result["lastrowid"]
    if payload.consent:
        execute_query("INSERT INTO consents(person_id,timestamp,recorded_by) VALUES(?,?,?)", (pid, now, user["id"]))
    if payload.category == "Visitor":
        valid_from = now
        execute_query("INSERT INTO visitors(person_id,valid_from,valid_to,created_by) VALUES(?,?,?,?)",
                      (pid, valid_from, payload.expiry_date, user["id"]))
    _ensure_flat(payload.block, payload.flat_number, pid if payload.category in ("Owner", "Tenant") else None)
    log_audit(user["username"], "person_created", f"Created {payload.category} '{payload.name}' (flat {payload.block or ''}/{payload.flat_number or ''})", user["id"], request.client.host if request.client else "")
    return {"success": True, "person": _person_json(pid), "flat_id": flat_id}


@router.put("/api/persons/{person_id}", tags=["people"])
def update_person(person_id: int, payload: PersonUpdate, request: Request):
    user = require_admin_pin(request, payload.pin, "person_updated")
    person = fetch_one("SELECT * FROM persons WHERE id=?", (person_id,))
    if not person:
        raise HTTPException(status_code=404, detail="Person not found")
    updates = payload.model_dump(exclude={"pin"}, exclude_unset=True)
    if updates.get("category") == "Visitor" and not updates.get("expiry_date", person.get("expiry_date")):
        raise HTTPException(status_code=400, detail="Visitor expiry date is required")
    if updates.get("status") == "active" and not person["consent"]:
        raise HTTPException(status_code=400, detail="Consent must be recorded before activating a person")
    if "block" in updates or "flat_number" in updates:
        block = updates.get("block", person["block"])
        number = updates.get("flat_number", person["flat_number"])
        _ensure_flat(block, number)
    if updates:
        updates["updated_at"] = datetime.now(timezone.utc).isoformat()
        set_sql = ",".join(f"{key}=?" for key in updates)
        execute_query(f"UPDATE persons SET {set_sql} WHERE id=?", tuple(updates.values()) + (person_id,))
    log_audit(user["username"], "person_updated", f"Updated person #{person_id}", user["id"], request.client.host if request.client else "")
    return {"success": True, "person": _person_json(person_id)}


@router.get("/api/persons/{person_id}", tags=["people"])
def get_person(person_id: int, request: Request):
    user = authenticated_request_user(request)
    person = _person_json(person_id)
    if not person:
        raise HTTPException(status_code=404, detail="Person not found")
    if user and user.get("role") == "resident":
        linked = get_user_by_id(user["id"])
        resident = fetch_one("SELECT block,flat_number FROM persons WHERE id=?", (linked.get("person_id"),)) if linked and linked.get("person_id") else None
        if not resident or (resident["block"], resident["flat_number"]) != (person["block"], person["flat_number"]):
            raise HTTPException(status_code=403, detail="Residents can only view people in their flat")
    samples = fetch_all("SELECT id,person_id,created_at,quality_score,source FROM face_samples WHERE person_id=?", (person_id,))
    history = fetch_all("SELECT id,type,camera_id,confidence,timestamp,status,details FROM events WHERE person_id=? ORDER BY timestamp DESC LIMIT 50", (person_id,))
    rules = fetch_all("SELECT * FROM access_rules WHERE person_id=?", (person_id,))
    for rule in rules:
        import json
        rule["allowed_days"] = json.loads(rule.pop("allowed_days_json"))
    return {"person": person, "samples": samples, "history": history, "access_rules": rules}


@router.get("/api/persons/samples/{sample_id}/image", tags=["people"])
def get_sample_image(sample_id: int, request: Request):
    user = authenticated_request_user(request)
    if not user:
        raise HTTPException(status_code=401, detail="Authentication required")
    sample = fetch_one("SELECT s.image_path,s.person_id,p.block,p.flat_number FROM face_samples s JOIN persons p ON p.id=s.person_id WHERE s.id=?", (sample_id,))
    if not sample:
        raise HTTPException(status_code=404, detail="Sample not found")
    if user.get("role") == "resident":
        linked = get_user_by_id(user["id"])
        resident = fetch_one("SELECT block,flat_number FROM persons WHERE id=?", (linked.get("person_id"),)) if linked and linked.get("person_id") else None
        if not resident or (resident["block"], resident["flat_number"]) != (sample["block"], sample["flat_number"]):
            raise HTTPException(status_code=403, detail="Residents can only view biometric samples for their flat")
    path = os.path.abspath(sample["image_path"])
    root = os.path.abspath(SAMPLES_DIR)
    if os.path.commonpath([root, path]) != root or not os.path.isfile(path):
        raise HTTPException(status_code=404, detail="Sample image not available")
    return FileResponse(path, media_type="image/jpeg", headers={"Cache-Control": "private, no-store"})


def _validate_visitor_window(valid_to, valid_from):
    try:
        end = datetime.fromisoformat(valid_to.replace("Z", "+00:00"))
        start = datetime.fromisoformat(valid_from.replace("Z", "+00:00")) if valid_from else datetime.now(timezone.utc)
    except Exception as exc:
        raise HTTPException(status_code=400, detail="Visitor validity must use ISO date or datetime values") from exc
    if end.tzinfo is None:
        end = end.replace(tzinfo=timezone.utc)
    if start.tzinfo is None:
        start = start.replace(tzinfo=timezone.utc)
    if end <= start:
        raise HTTPException(status_code=400, detail="Visitor expiry must be after the start time")


@router.post("/api/persons/{person_id}/block", tags=["people"])
def block_person(person_id: int, payload: BlockRequest, request: Request):
    user = require_admin_pin(request, payload.pin, "person_blocked")
    person = fetch_one("SELECT * FROM persons WHERE id=?", (person_id,))
    if not person:
        raise HTTPException(status_code=404, detail="Person not found")
    execute_query("UPDATE persons SET status='blocked',updated_at=? WHERE id=?", (datetime.now(timezone.utc).isoformat(), person_id))
    log_audit(user["username"], "person_blocked", f"Blocked '{person['name']}': {payload.reason}", user["id"], request.client.host if request.client else "")
    return {"success": True, "person": _person_json(person_id)}


@router.post("/api/persons/{person_id}/resident-login", tags=["people"])
def create_resident_login(person_id: int, payload: ResidentLoginPayload, request: Request):
    user = require_admin_pin(request, payload.pin, "resident_login_created")
    person = fetch_one("SELECT * FROM persons WHERE id=?", (person_id,))
    if not person:
        raise HTTPException(status_code=404, detail="Person not found")
    if person["category"] not in ("Owner", "Tenant") or not person["block"] or not person["flat_number"]:
        raise HTTPException(status_code=400, detail="Resident logins can only be linked to an Owner or Tenant in a flat")
    if fetch_one("SELECT id FROM users WHERE username=?", (payload.username,)):
        raise HTTPException(status_code=409, detail="Username is already taken")
    from app.api.auth import hash_secret
    now = datetime.now(timezone.utc).isoformat()
    result = execute_query("""
        INSERT INTO users(username,password_hash,role,person_id,must_change_password,failed_attempts,created_at)
        VALUES(?,?, 'resident', ?, 0, 0, ?)
    """, (payload.username, hash_secret(payload.password), person_id, now))
    log_audit(user["username"], "resident_login_created", f"Created resident user for flat {person['block']}/{person['flat_number']}", user["id"], request.client.host if request.client else "")
    return {"success": True, "user_id": result["lastrowid"], "username": payload.username, "flat": f"{person['block']}/{person['flat_number']}"}


@router.delete("/api/persons/{person_id}", tags=["people"])
def delete_person(person_id: int, request: Request, background_tasks: BackgroundTasks,
                  pin: str = Query(..., min_length=1)):
    user = require_admin_pin(request, pin, "person_deleted")
    person = fetch_one("SELECT * FROM persons WHERE id=?", (person_id,))
    if not person:
        raise HTTPException(status_code=404, detail="Person not found")
    samples = fetch_all("SELECT image_path FROM face_samples WHERE person_id=?", (person_id,))
    for sample in samples:
        path = os.path.abspath(sample["image_path"])
        if os.path.commonpath([os.path.abspath(SAMPLES_DIR), path]) == os.path.abspath(SAMPLES_DIR):
            try:
                os.remove(path)
            except FileNotFoundError:
                pass
    execute_query("DELETE FROM persons WHERE id=?", (person_id,))
    log_audit(user["username"], "person_deleted", f"Deleted person '{person['name']}' and {len(samples)} samples", user["id"], request.client.host if request.client else "")
    from app.main import pipeline_instance
    scheduled = False
    if pipeline_instance:
        pipeline_instance.recognizer.exclude_person(person_id)
        background_tasks.add_task(pipeline_instance.retrain_model)
        scheduled = True
    return {"success": True, "scheduled": scheduled, "message": f"Person '{person['name']}' deleted; retraining scheduled"}


@router.post("/api/persons/promote", tags=["people"])
def promote_unknown_to_known(req: PromoteRequest, request: Request, background_tasks: BackgroundTasks):
    if not req.consent:
        raise HTTPException(status_code=400, detail="Consent is strictly required to enroll a person")
    user = require_admin_pin(request, req.pin, "unknown_snapshot_promoted")
    raw_path = req.snapshot_path.removeprefix("/static/snapshots/")
    full_snapshot = (SNAPSHOTS_DIR / raw_path).resolve()
    if SNAPSHOTS_DIR.resolve() not in full_snapshot.parents or not full_snapshot.is_file():
        raise HTTPException(status_code=404, detail="Unknown-person snapshot not found")
    now = datetime.now(timezone.utc).isoformat()
    flat_id = _ensure_flat(req.block, req.flat_number)
    result = execute_query("""
        INSERT INTO persons(name,category,block,flat_number,consent,consent_timestamp,consent_recorded_by,
          created_by,created_at,updated_at,enrollment_status,status)
        VALUES(?,?,?,?,1,?,?,?,?,?,'pending_enrollment','active')
    """, (req.name.strip(), req.category, req.block, req.flat_number, now, user["id"], user["id"], now, now))
    person_id = result["lastrowid"]
    execute_query("INSERT INTO consents(person_id,timestamp,recorded_by,method) VALUES(?,?,?,'unknown_snapshot')", (person_id, now, user["id"]))
    person_dir = SAMPLES_DIR / f"person_{person_id}"
    person_dir.mkdir(parents=True, exist_ok=True)
    target = person_dir / "sample_001.jpg"
    shutil.copyfile(full_snapshot, target)
    execute_query("INSERT INTO face_samples(person_id,image_path,quality_score,source,created_at) VALUES(?,?,0,'unknown_snapshot',?)", (person_id, str(target), now))
    _ensure_flat(req.block, req.flat_number, person_id if req.category in ("Owner", "Tenant") else None)
    log_audit(user["username"], "unknown_snapshot_promoted", f"Promoted snapshot to '{req.name}'", user["id"], request.client.host if request.client else "")
    from app.main import pipeline_instance
    if pipeline_instance:
        background_tasks.add_task(pipeline_instance.retrain_model)
    return {"success": True, "person_id": person_id, "name": req.name, "flat_id": flat_id,
            "message": "Person added from the snapshot; review samples and retrain the model"}


@router.post("/api/persons/{person_id}/samples/upload", tags=["people"])
async def upload_samples(person_id: int, request: Request, background_tasks: BackgroundTasks,
                         pin: str = Form(...), consent: bool = Form(...),
                         images: list[UploadFile] = File(...)):
    user = require_admin_pin(request, pin, "samples_uploaded")
    if not consent:
        raise HTTPException(status_code=400, detail="Consent is required for biometric uploads")
    if not 5 <= len(images) <= 20:
        raise HTTPException(status_code=400, detail="Upload between 5 and 20 photos")
    person = fetch_one("SELECT * FROM persons WHERE id=?", (person_id,))
    if not person:
        raise HTTPException(status_code=404, detail="Person not found")
    from app.main import pipeline_instance
    detector = pipeline_instance.detector if pipeline_instance else None
    if detector is None:
        from app.vision.detector import CascadeDetector
        detector = CascadeDetector()
    reports = []
    accepted = 0
    person_dir = SAMPLES_DIR / f"person_{person_id}"
    person_dir.mkdir(parents=True, exist_ok=True)
    prior_hashes = {row["image_hash"] for row in fetch_all("SELECT image_hash FROM face_samples WHERE person_id=? AND image_hash IS NOT NULL", (person_id,))}
    from app.vision.enrollment_quality import assess_enrollment_frame
    for image in images:
        raw = await image.read()
        decoded = cv2.imdecode(__import__("numpy").frombuffer(raw, dtype=__import__("numpy").uint8), cv2.IMREAD_COLOR)
        quality = assess_enrollment_frame(decoded, detector, prior_hashes=prior_hashes, require_liveness=False)
        if quality["accepted"]:
            accepted += 1
            name = f"upload_{datetime.now(timezone.utc).strftime('%Y%m%d%H%M%S%f')}_{accepted}.jpg"
            target = person_dir / name
            cv2.imwrite(str(target), quality["processed"])
            execute_query("INSERT INTO face_samples(person_id,image_path,quality_score,image_hash,source,created_at) VALUES(?,?,?,?,?,?)",
                          (person_id, str(target), quality["quality_score"], quality["image_hash"], "upload", datetime.now(timezone.utc).isoformat()))
            prior_hashes.add(quality["image_hash"])
        reports.append({"filename": image.filename, "accepted": quality["accepted"], "reason": quality["reason"], "quality_score": quality.get("quality_score")})
    if accepted:
        now = datetime.now(timezone.utc).isoformat()
        execute_query("UPDATE persons SET consent=1,consent_timestamp=?,consent_recorded_by=?,status='active',enrollment_status='training',updated_at=? WHERE id=?",
                      (now, user["id"], now, person_id))
        execute_query("INSERT INTO consents(person_id,timestamp,recorded_by,method) VALUES(?,?,?,'upload')", (person_id, now, user["id"]))
        if pipeline_instance:
            background_tasks.add_task(pipeline_instance.retrain_model)
    log_audit(user["username"], "samples_uploaded", f"Uploaded {len(images)} photos; accepted {accepted}", user["id"], request.client.host if request.client else "")
    return {"accepted_count": accepted, "rejected_count": len(images) - accepted, "results": reports}


@router.post("/api/persons/import", tags=["people"])
async def import_persons(request: Request, file: UploadFile = File(...), dry_run: bool = Form(True), pin: str = Form(...)):
    user = require_admin_pin(request, pin, "people_csv_imported")
    raw = await file.read()
    try:
        text = raw.decode("utf-8-sig")
        reader = csv.DictReader(io.StringIO(text))
    except Exception as exc:
        raise HTTPException(status_code=400, detail="CSV must be UTF-8 encoded") from exc
    required = {"name", "category", "block", "flat"}
    if not reader.fieldnames or not required.issubset({h.strip().lower() for h in reader.fieldnames}):
        raise HTTPException(status_code=400, detail="CSV headers must include name, category, block and flat")
    normalized = [{(key or "").strip().lower(): (value or "").strip() for key, value in row.items()} for row in reader]
    valid_categories = {"owner", "tenant", "family member", "staff", "visitor"}
    preview, valid = [], []
    for line, row in enumerate(normalized, start=2):
        errors = []
        if not row.get("name"):
            errors.append("Name is required")
        if row.get("category", "").casefold() not in valid_categories:
            errors.append("Category must be Owner, Tenant, Family Member, Staff or Visitor")
        if not row.get("block") or not row.get("flat"):
            errors.append("Block and flat are required")
        if row.get("category", "").casefold() == "visitor" and not row.get("expiry_date"):
            errors.append("Visitor expiry_date is required")
        if row.get("email") and "@" not in row["email"]:
            errors.append("Email is invalid")
        row_report = {"line": line, "name": row.get("name"), "valid": not errors, "errors": errors}
        preview.append(row_report)
        if not errors:
            valid.append(row)
    imported = 0
    if not dry_run:
        now = datetime.now(timezone.utc).isoformat()
        for row in valid:
            try:
                result = execute_query("""
                    INSERT INTO persons(name,category,block,flat_number,phone,email,status,consent,
                      consent_timestamp,created_by,created_at,updated_at,expiry_date,enrollment_status)
                    VALUES(?,?,?,?,?,?,'pending enrollment',0,'',?,?,?,?,'pending_enrollment')
                """, (row["name"], row["category"].title(), row["block"], row["flat"], row.get("phone"), row.get("email"), user["id"], now, now, row.get("expiry_date")))
                pid = result["lastrowid"]
                _ensure_flat(row["block"], row["flat"], pid if row["category"].casefold() in ("owner", "tenant") else None)
                if row["category"].casefold() == "visitor":
                    _validate_visitor_window(row["expiry_date"], None)
                    execute_query("INSERT INTO visitors(person_id,valid_from,valid_to,created_by) VALUES(?,?,?,?)", (pid, now, row["expiry_date"], user["id"]))
                imported += 1
            except Exception as exc:
                row_report["valid"] = False
                row_report["errors"] = ["Person already exists or row could not be saved"]
        log_audit(user["username"], "people_csv_imported", f"Imported {imported} pending people", user["id"], request.client.host if request.client else "")
    return {"dry_run": dry_run, "valid_rows": len(valid), "imported": imported, "preview": preview}


@router.get("/api/flats", tags=["flats"])
def list_flats(request: Request, block: str | None = None):
    user = authenticated_request_user(request)
    if user and user.get("role") == "resident":
        linked = get_user_by_id(user["id"])
        person = fetch_one("SELECT block,flat_number FROM persons WHERE id=?", (linked.get("person_id"),)) if linked and linked.get("person_id") else None
        if not person:
            raise HTTPException(status_code=403, detail="Resident account is not linked to a flat")
        block = person["block"]
    rows = fetch_all("""
        SELECT f.*, COUNT(p.id) AS member_count, pc.name AS primary_contact_name
        FROM flats f LEFT JOIN persons p ON p.block=f.block AND p.flat_number=f.number
        LEFT JOIN persons pc ON pc.id=f.primary_contact_id
        WHERE (? IS NULL OR f.block=?) GROUP BY f.id ORDER BY f.block,f.number
    """, (block, block))
    return {"flats": rows}


@router.post("/api/flats", tags=["flats"])
def create_flat(payload: FlatPayload, request: Request):
    user = require_admin_pin(request, payload.pin, "flat_created")
    now = datetime.now(timezone.utc).isoformat()
    try:
        result = execute_query("INSERT INTO flats(block,number,primary_contact_id,created_at) VALUES(?,?,?,?)",
                               (payload.block.strip(), payload.number.strip(), payload.primary_contact_id, now))
    except Exception as exc:
        raise HTTPException(status_code=409, detail="This block and flat already exist") from exc
    log_audit(user["username"], "flat_created", f"Created flat {payload.block}/{payload.number}", user["id"], request.client.host if request.client else "")
    return {"success": True, "flat_id": result["lastrowid"]}


@router.get("/api/flats/{flat_id}/members", tags=["flats"])
def get_flat_members(flat_id: int, request: Request):
    flat = fetch_one("SELECT * FROM flats WHERE id=?", (flat_id,))
    if not flat:
        raise HTTPException(status_code=404, detail="Flat not found")
    return {"flat": flat, "members": fetch_all("SELECT id,name,category,status,phone,email FROM persons WHERE block=? AND flat_number=? ORDER BY name", (flat["block"], flat["number"]))}


@router.put("/api/flats/{flat_id}", tags=["flats"])
def update_flat(flat_id: int, payload: FlatPayload, request: Request):
    user = require_admin_pin(request, payload.pin, "flat_updated")
    old = fetch_one("SELECT * FROM flats WHERE id=?", (flat_id,))
    if not old:
        raise HTTPException(status_code=404, detail="Flat not found")
    if payload.primary_contact_id and not fetch_one("SELECT id FROM persons WHERE id=? AND block=? AND flat_number=?", (payload.primary_contact_id, old["block"], old["number"])):
        raise HTTPException(status_code=400, detail="Primary contact must be a member of this flat")
    try:
        execute_query("UPDATE flats SET block=?,number=?,primary_contact_id=? WHERE id=?",
                      (payload.block.strip(), payload.number.strip(), payload.primary_contact_id, flat_id))
    except Exception as exc:
        raise HTTPException(status_code=409, detail="This block and flat already exist") from exc
    execute_query("UPDATE persons SET block=?,flat_number=?,updated_at=? WHERE block=? AND flat_number=?",
                  (payload.block.strip(), payload.number.strip(), datetime.now(timezone.utc).isoformat(), old["block"], old["number"]))
    log_audit(user["username"], "flat_updated", f"Updated flat {old['block']}/{old['number']}", user["id"], request.client.host if request.client else "")
    return {"success": True, "flat_id": flat_id}


@router.delete("/api/flats/{flat_id}", tags=["flats"])
def delete_flat(flat_id: int, request: Request, pin: str = Query(...)):
    user = require_admin_pin(request, pin, "flat_deleted")
    flat = fetch_one("SELECT * FROM flats WHERE id=?", (flat_id,))
    if not flat:
        raise HTTPException(status_code=404, detail="Flat not found")
    members = fetch_one("SELECT COUNT(*) AS n FROM persons WHERE block=? AND flat_number=?", (flat["block"], flat["number"]))["n"]
    if members:
        raise HTTPException(status_code=409, detail="Move or remove this flat's members before deleting it")
    execute_query("DELETE FROM flats WHERE id=?", (flat_id,))
    log_audit(user["username"], "flat_deleted", f"Deleted flat {flat['block']}/{flat['number']}", user["id"], request.client.host if request.client else "")
    return {"success": True}
