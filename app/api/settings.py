from fastapi import APIRouter, HTTPException, Request
from pydantic import BaseModel
from typing import Dict, Any
from app.db.models import get_all_settings, set_setting, log_audit
from app.api.auth import require_admin_request

router = APIRouter(prefix="/api/settings", tags=["settings"])

class SettingsUpdate(BaseModel):
    settings: Dict[str, Any]

@router.get("")
def list_settings():
    return {"settings": get_all_settings()}

@router.post("")
def update_settings(payload: SettingsUpdate, request: Request):
    require_admin_request(request)
    updates = payload.settings
    validated_updates = {}

    for k, v in updates.items():
        val_str = str(v).strip()

        # Validation rules
        if k == "confidence_threshold":
            try:
                val_f = float(val_str)
                if not (0.1 <= val_f <= 1.0):
                    raise ValueError
                validated_updates[k] = f"{val_f:.2f}"
            except Exception:
                raise HTTPException(status_code=400, detail="Confidence threshold must be a number between 0.10 and 1.00")

        elif k == "pca_distance_threshold":
            try:
                val_f = float(val_str)
                if not (1.0 <= val_f <= 100.0):
                    raise ValueError
                validated_updates[k] = f"{val_f:.1f}"
            except Exception:
                raise HTTPException(status_code=400, detail="PCA distance threshold must be a number between 1.0 and 100.0")

        elif k == "voting_n_frames":
            try:
                val_i = int(val_str)
                if not (1 <= val_i <= 30):
                    raise ValueError
                validated_updates[k] = str(val_i)
            except Exception:
                raise HTTPException(status_code=400, detail="Voting N frames must be an integer between 1 and 30")

        elif k == "tracker_grace_period":
            try:
                val_f = float(val_str)
                if not (0.5 <= val_f <= 10.0):
                    raise ValueError
                validated_updates[k] = f"{val_f:.1f}"
            except Exception:
                raise HTTPException(status_code=400, detail="Tracker grace period must be between 0.5 and 10.0 seconds")

        elif k == "minimum_model_validation_accuracy":
            try:
                val_f = float(val_str)
                if not (0.0 <= val_f <= 100.0):
                    raise ValueError
                validated_updates[k] = f"{val_f:.1f}"
            except Exception:
                raise HTTPException(status_code=400, detail="Minimum model validation accuracy must be between 0 and 100 percent")

        elif k == "retention_days":
            try:
                val_i = int(val_str)
                if val_i not in (7, 30, 90) and val_i <= 0:
                    raise ValueError
                validated_updates[k] = str(val_i)
            except Exception:
                raise HTTPException(status_code=400, detail="Retention days must be 7, 30, or 90 days")

        elif k in ("theme", "accent_color", "font_size", "alert_email_recipient"):
            if k == "alert_email_recipient" and val_str and "@" not in val_str:
                raise HTTPException(status_code=400, detail="Alert email recipient must be a valid email address")
            validated_updates[k] = val_str

        else:
            # Boolean toggles or generic settings
            validated_updates[k] = "1" if val_str in ("1", "true", "True") else "0"

    # Save to database
    for k, v in validated_updates.items():
        set_setting(k, v)

    # Sync into running pipeline instance
    from app.main import pipeline_instance
    if pipeline_instance:
        if "confidence_threshold" in validated_updates:
            pipeline_instance.recognizer.confidence_threshold = float(validated_updates["confidence_threshold"])
        if "pca_distance_threshold" in validated_updates:
            pipeline_instance.recognizer.pca_distance_threshold = float(validated_updates["pca_distance_threshold"])
        if "voting_n_frames" in validated_updates:
            pipeline_instance.tracker.voting_n_frames = int(validated_updates["voting_n_frames"])
        if "tracker_grace_period" in validated_updates:
            pipeline_instance.tracker.grace_period_sec = float(validated_updates["tracker_grace_period"])

    log_audit("admin", "settings_updated", f"Updated {len(validated_updates)} configuration parameters")
    return {"success": True, "message": "Settings updated and applied immediately.", "settings": get_all_settings()}
