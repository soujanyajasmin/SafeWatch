import json
import re
from datetime import datetime, timezone

from fastapi import APIRouter, HTTPException, Request
from pydantic import BaseModel, Field

from app.api.auth import require_admin_pin
from app.db.database import execute_query, fetch_all, fetch_one
from app.db.models import log_audit

router = APIRouter(prefix="/api/persons", tags=["access rules"])
TIME_RE = re.compile(r"^(?:[01]\d|2[0-3]):[0-5]\d$")


class AccessRulePayload(BaseModel):
    pin: str
    camera_id: int | None = None
    zone_id: int | None = None
    allowed_days: list[int] = Field(default_factory=lambda: list(range(7)))
    start_time: str = "00:00"
    end_time: str = "23:59"

    def validate_values(self):
        if any(day not in range(7) for day in self.allowed_days):
            raise HTTPException(status_code=400, detail="allowed_days values must be 0 (Monday) through 6 (Sunday)")
        if not TIME_RE.fullmatch(self.start_time) or not TIME_RE.fullmatch(self.end_time):
            raise HTTPException(status_code=400, detail="Allowed time must use HH:MM 24-hour format")


@router.get("/{person_id}/access-rules")
def list_access_rules(person_id: int, request: Request):
    if not fetch_one("SELECT id FROM persons WHERE id=?", (person_id,)):
        raise HTTPException(status_code=404, detail="Person not found")
    rules = fetch_all("SELECT * FROM access_rules WHERE person_id=? ORDER BY id", (person_id,))
    for rule in rules:
        rule["allowed_days"] = json.loads(rule.pop("allowed_days_json"))
    return {"rules": rules}


@router.post("/{person_id}/access-rules")
def create_access_rule(person_id: int, payload: AccessRulePayload, request: Request):
    user = require_admin_pin(request, payload.pin, "person_access_rule_added")
    payload.validate_values()
    if not fetch_one("SELECT id FROM persons WHERE id=?", (person_id,)):
        raise HTTPException(status_code=404, detail="Person not found")
    if payload.camera_id and not fetch_one("SELECT id FROM cameras WHERE id=?", (payload.camera_id,)):
        raise HTTPException(status_code=404, detail="Camera not found")
    if payload.zone_id and not fetch_one("SELECT id FROM zones WHERE id=?", (payload.zone_id,)):
        raise HTTPException(status_code=404, detail="Detection zone not found")
    result = execute_query("""
        INSERT INTO access_rules(person_id,camera_id,zone_id,allowed_days_json,start_time,end_time,created_at)
        VALUES(?,?,?,?,?,?,?)
    """, (person_id, payload.camera_id, payload.zone_id, json.dumps(sorted(set(payload.allowed_days))),
          payload.start_time, payload.end_time, datetime.now(timezone.utc).isoformat()))
    log_audit(user["username"], "person_access_rule_added", f"Added access rule #{result['lastrowid']} for person #{person_id}", user["id"], request.client.host if request.client else "")
    return {"success": True, "rule_id": result["lastrowid"]}


@router.delete("/{person_id}/access-rules/{rule_id}")
def delete_access_rule(person_id: int, rule_id: int, request: Request, pin: str):
    user = require_admin_pin(request, pin, "person_access_rule_removed")
    result = execute_query("DELETE FROM access_rules WHERE id=? AND person_id=?", (rule_id, person_id))
    if result["rowcount"] == 0:
        raise HTTPException(status_code=404, detail="Access rule not found")
    log_audit(user["username"], "person_access_rule_removed", f"Removed access rule #{rule_id}", user["id"], request.client.host if request.client else "")
    return {"success": True}
