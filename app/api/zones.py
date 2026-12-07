import json
from datetime import datetime, timezone
from fastapi import APIRouter, HTTPException, Query, Request
from pydantic import BaseModel
from typing import List, Any
from app.db.database import fetch_all, fetch_one, execute_query
from app.db.models import log_audit
from app.api.auth import require_admin_request

router = APIRouter(prefix="/api/zones", tags=["zones"])

class ZoneCreate(BaseModel):
    camera_id: int = 1
    name: str
    zone_type: str = "restricted" # 'restricted' or 'loitering'
    polygon: List[List[float]]   # list of [x, y] coordinates

@router.get("")
def list_zones(camera_id: int = Query(1)):
    rows = fetch_all("SELECT * FROM zones WHERE camera_id = ? ORDER BY id ASC", (camera_id,))
    zones = []
    for r in rows:
        try:
            poly = json.loads(r["polygon_json"])
            zones.append({
                "id": r["id"],
                "camera_id": r["camera_id"],
                "name": r["name"],
                "zone_type": r["zone_type"],
                "polygon": poly,
                "created_at": r["created_at"]
            })
        except Exception:
            pass
    return {"zones": zones}

@router.post("")
def save_zone(zone: ZoneCreate, request: Request):
    require_admin_request(request)
    if len(zone.polygon) < 3:
        raise HTTPException(status_code=400, detail="Polygon must contain at least 3 vertices.")

    now = datetime.now(timezone.utc).isoformat()
    poly_json = json.dumps(zone.polygon)

    res = execute_query("""
        INSERT INTO zones (camera_id, name, zone_type, polygon_json, created_at)
        VALUES (?, ?, ?, ?, ?)
    """, (zone.camera_id, zone.name, zone.zone_type, poly_json, now))

    zone_id = res["lastrowid"]
    log_audit("admin", "zone_created", f"Created zone '{zone.name}' ({zone.zone_type}) for Camera #{zone.camera_id}")
    return {"success": True, "zone_id": zone_id, "message": f"Detection zone '{zone.name}' saved."}

@router.delete("/{zone_id}")
def delete_zone(zone_id: int, request: Request):
    require_admin_request(request)
    exists = fetch_one("SELECT * FROM zones WHERE id = ?", (zone_id,))
    if not exists:
        raise HTTPException(status_code=404, detail="Zone not found")

    execute_query("DELETE FROM zones WHERE id = ?", (zone_id,))
    log_audit("admin", "zone_deleted", f"Deleted zone #{zone_id} '{exists['name']}'")
    return {"success": True, "message": "Zone removed successfully"}
