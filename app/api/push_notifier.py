"""
SafeWatch Firebase Cloud Messaging (FCM) Push Notifier
Integrates `firebase-admin>=7.8.0` gracefully:
  - Registers/unregisters mobile FCM device tokens in SQLite (`device_tokens`).
  - Initializes Firebase Admin lazily when `FIREBASE_CREDENTIALS_PATH` points to a valid
    service-account JSON file and `firebase-admin` is installed.
  - Safely no-ops when unconfigured so local/offline deployments never fail.
"""

from datetime import datetime, timezone
import importlib.util
import logging
import os
from pathlib import Path
import threading

from app.db.database import execute_query, fetch_all, fetch_one

logger = logging.getLogger(__name__)

VALID_PLATFORMS = {"android", "ios", "web"}
_init_lock = threading.Lock()
_firebase_app = None
_init_error: str | None = None


def is_sdk_installed() -> bool:
    return importlib.util.find_spec("firebase_admin") is not None


def _get_credentials_path() -> Path | None:
    raw = os.getenv("FIREBASE_CREDENTIALS_PATH", "").strip()
    if not raw:
        return None
    p = Path(raw)
    return p if p.exists() and p.is_file() else None


def initialize_firebase() -> bool:
    """Lazily initializes the Firebase Admin SDK if installed and configured."""
    global _firebase_app, _init_error
    with _init_lock:
        if _firebase_app is not None:
            return True

        if not is_sdk_installed():
            _init_error = "firebase-admin package is not installed"
            return False

        cred_path = _get_credentials_path()
        if cred_path is None:
            _init_error = "FIREBASE_CREDENTIALS_PATH is not configured or file not found"
            return False

        try:
            import firebase_admin
            from firebase_admin import credentials

            if firebase_admin._apps:
                _firebase_app = firebase_admin.get_app()
            else:
                cred = credentials.Certificate(str(cred_path))
                _firebase_app = firebase_admin.initialize_app(cred)
            _init_error = None
            logger.info("[SafeWatch Push] Firebase Admin initialized successfully.")
            return True
        except Exception as exc:
            _init_error = str(exc)
            logger.warning(f"[SafeWatch Push] Firebase initialization failed: {exc}")
            return False


def register_device_token(user_id: int, token: str, platform: str = "android", db_path=None) -> dict:
    clean_token = (token or "").strip()
    if len(clean_token) < 16:
        raise ValueError("Invalid device push token.")

    clean_platform = (platform or "android").strip().lower()
    if clean_platform not in VALID_PLATFORMS:
        raise ValueError(f"Unsupported platform '{platform}'. Must be one of {sorted(VALID_PLATFORMS)}.")

    now = datetime.now(timezone.utc).isoformat()
    existing = fetch_one("SELECT id FROM device_tokens WHERE token = ?", (clean_token,), db_path)
    if existing:
        execute_query(
            "UPDATE device_tokens SET user_id = ?, platform = ?, updated_at = ? WHERE id = ?",
            (user_id, clean_platform, now, existing["id"]),
            db_path,
        )
        token_id = existing["id"]
    else:
        res = execute_query(
            "INSERT INTO device_tokens (user_id, token, platform, created_at, updated_at) VALUES (?, ?, ?, ?, ?)",
            (user_id, clean_token, clean_platform, now, now),
            db_path,
        )
        token_id = res["lastrowid"]

    return {
        "id": token_id,
        "user_id": user_id,
        "platform": clean_platform,
        "registered": True,
        "updated_at": now,
    }


def unregister_device_token(user_id: int, token: str, db_path=None) -> dict:
    clean_token = (token or "").strip()
    if not clean_token:
        raise ValueError("Device push token is required.")
    res = execute_query(
        "DELETE FROM device_tokens WHERE token = ? AND user_id = ?",
        (clean_token, user_id),
        db_path,
    )
    return {"removed": bool(res and res.get("rowcount", 0) > 0)}


def list_active_tokens(db_path=None) -> list[dict]:
    return fetch_all("SELECT id, user_id, token, platform, updated_at FROM device_tokens", (), db_path)


def get_push_status(db_path=None) -> dict:
    cred_path = _get_credentials_path()
    row = fetch_one("SELECT COUNT(*) as total FROM device_tokens", (), db_path)
    return {
        "sdk_installed": is_sdk_installed(),
        "credentials_configured": cred_path is not None,
        "initialized": _firebase_app is not None,
        "registered_devices": int(row["total"]) if row else 0,
        "status": "ready" if _firebase_app is not None else ("configured" if (is_sdk_installed() and cred_path is not None) else "unconfigured"),
        "detail": _init_error,
    }


def send_push_alert(alert_payload: dict, db_path=None) -> dict:
    """Dispatches a push notification for a SafeWatch alert to all registered FCM tokens."""
    if not isinstance(alert_payload, dict):
        return {"sent": 0, "failed": 0, "skipped": True, "reason": "invalid_payload"}

    rows = list_active_tokens(db_path)
    tokens = [r["token"] for r in rows if r.get("token")]
    if not tokens:
        return {"sent": 0, "failed": 0, "skipped": True, "reason": "no_registered_devices"}

    if not initialize_firebase():
        return {"sent": 0, "failed": 0, "skipped": True, "reason": _init_error or "firebase_unavailable"}

    try:
        from firebase_admin import messaging

        title = str(alert_payload.get("title") or "SafeWatch Security Alert")
        body = str(alert_payload.get("details") or f"New {alert_payload.get('type', 'security')} event detected")
        data = {
            "alert_id": str(alert_payload.get("alert_id") or ""),
            "event_id": str(alert_payload.get("event_id") or ""),
            "type": str(alert_payload.get("type") or ""),
            "severity": str(alert_payload.get("severity") or "important"),
            "camera_id": str(alert_payload.get("camera_id") or ""),
            "timestamp": str(alert_payload.get("timestamp") or ""),
        }

        message = messaging.MulticastMessage(
            notification=messaging.Notification(title=title, body=body),
            data=data,
            tokens=tokens,
        )
        batch_response = messaging.send_each_for_multicast(message)

        # Prune unregistered tokens if reported by Firebase
        stale_tokens = []
        for idx, resp in enumerate(getattr(batch_response, "responses", [])):
            if not resp.success and resp.exception is not None:
                exc_name = type(resp.exception).__name__.lower()
                if "unregistered" in exc_name or "invalid" in exc_name:
                    stale_tokens.append(tokens[idx])
        for stale in stale_tokens:
            execute_query("DELETE FROM device_tokens WHERE token = ?", (stale,), db_path)

        return {
            "sent": int(getattr(batch_response, "success_count", 0)),
            "failed": int(getattr(batch_response, "failure_count", 0)),
            "pruned": len(stale_tokens),
            "skipped": False,
        }
    except Exception as exc:
        logger.warning(f"[SafeWatch Push] Failed to dispatch push alert: {exc}")
        return {"sent": 0, "failed": len(tokens), "skipped": False, "error": str(exc)}
