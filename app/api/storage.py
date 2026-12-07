import os
import shutil
from datetime import datetime, timezone, timedelta
from fastapi import APIRouter, HTTPException, Request
from pydantic import BaseModel
from app.config import SNAPSHOTS_DIR, MODELS_DIR, SAMPLES_DIR, DB_PATH
from app.db.database import fetch_all, fetch_one, execute_query
from app.db.models import get_setting, set_setting, log_audit
from app.api.auth import require_admin_request

router = APIRouter(prefix="/api/storage", tags=["storage"])

class RetentionUpdate(BaseModel):
    retention_days: int
    auto_cleanup: bool = True
    encrypt_snapshots: bool | None = None

def get_dir_size_and_count(directory):
    total_size = 0
    count = 0
    if os.path.exists(directory):
        for root, dirs, files in os.walk(directory):
            for f in files:
                fp = os.path.join(root, f)
                try:
                    total_size += os.path.getsize(fp)
                    count += 1
                except Exception:
                    pass
    return total_size, count

@router.get("/stats")
def get_storage_stats():
    # Disk usage
    total_b, used_b, free_b = shutil.disk_usage(str(SNAPSHOTS_DIR))
    used_pct = round((used_b / max(1, total_b)) * 100.0, 1)

    # Component breakdown
    snapshots_bytes, snapshots_count = get_dir_size_and_count(SNAPSHOTS_DIR)
    models_bytes, models_count = get_dir_size_and_count(MODELS_DIR)
    samples_bytes, samples_count = get_dir_size_and_count(SAMPLES_DIR)

    db_bytes = 0
    if os.path.exists(DB_PATH):
        db_bytes = os.path.getsize(DB_PATH)

    retention_days = int(get_setting("retention_days", "30"))
    auto_cleanup = get_setting("auto_cleanup_enabled", "1") == "1"
    encrypt_snapshots = get_setting("encrypt_snapshots", "0") == "1"

    images_bytes = snapshots_bytes + samples_bytes
    other_bytes = models_bytes + db_bytes

    return {
        "disk": {
            "total_gb": round(total_b / (1024**3), 2),
            "used_gb": round(used_b / (1024**3), 2),
            "free_gb": round(free_b / (1024**3), 2),
            "used_pct": used_pct
        },
        "breakdown": {
            "snapshots_bytes": snapshots_bytes,
            "snapshots_mb": round(snapshots_bytes / (1024**2), 2),
            "snapshots_count": snapshots_count,
            "models_bytes": models_bytes,
            "models_mb": round(models_bytes / (1024**2), 2),
            "models_count": models_count,
            "samples_bytes": samples_bytes,
            "samples_mb": round(samples_bytes / (1024**2), 2),
            "samples_count": samples_count,
            "database_bytes": db_bytes,
            "database_mb": round(db_bytes / (1024**2), 2),
            "images_mb": round(images_bytes / (1024**2), 2),
            "videos_mb": 0.0,
            "other_mb": round(other_bytes / (1024**2), 2)
        },
        "retention_days": retention_days,
        "auto_cleanup_enabled": auto_cleanup,
        "encrypt_snapshots_enabled": encrypt_snapshots
    }

@router.post("/cleanup")
def run_storage_cleanup(request: Request):
    require_admin_request(request)
    retention_days = int(get_setting("retention_days", "30"))
    cutoff = (datetime.now(timezone.utc) - timedelta(days=retention_days)).isoformat()

    # Find expired events with snapshots
    expired = fetch_all("SELECT id, snapshot_path FROM events WHERE timestamp < ?", (cutoff,))
    deleted_files = 0

    for ev in expired:
        sp = ev.get("snapshot_path")
        if sp and sp.startswith("/static/snapshots/"):
            fname = sp.replace("/static/snapshots/", "")
            fpath = SNAPSHOTS_DIR / fname
            try:
                if fpath.exists():
                    os.remove(fpath)
                    deleted_files += 1
            except Exception:
                pass

    # Delete records from alerts and events
    execute_query("""
        DELETE FROM alerts WHERE event_id IN (SELECT id FROM events WHERE timestamp < ?)
    """, (cutoff,))
    del_res = execute_query("DELETE FROM events WHERE timestamp < ?", (cutoff,))

    log_audit("system", "storage_cleanup", f"Auto-cleanup removed {del_res['rowcount']} expired events and {deleted_files} snapshot files (> {retention_days} days)")

    return {
        "success": True,
        "deleted_records": del_res["rowcount"],
        "deleted_files": deleted_files,
        "message": f"Storage cleanup complete. Removed {deleted_files} files older than {retention_days} days."
    }

@router.post("/retention")
def set_retention_period(req: RetentionUpdate, request: Request):
    require_admin_request(request)
    if req.retention_days not in (7, 30, 90):
        raise HTTPException(status_code=400, detail="Retention period must be 7, 30, or 90 days.")

    set_setting("retention_days", str(req.retention_days))
    set_setting("auto_cleanup_enabled", "1" if req.auto_cleanup else "0")
    if req.encrypt_snapshots is not None:
        set_setting("encrypt_snapshots", "1" if req.encrypt_snapshots else "0")

    log_audit("admin", "retention_updated", f"Set snapshot retention period to {req.retention_days} days (auto_cleanup={req.auto_cleanup})")
    return {
        "success": True,
        "retention_days": req.retention_days,
        "auto_cleanup": req.auto_cleanup,
        "encrypt_snapshots": get_setting("encrypt_snapshots", "0") == "1"
    }
