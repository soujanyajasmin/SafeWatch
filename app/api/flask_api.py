import os
import json
import base64
import time
import io
import csv
import uuid
import shutil
import re
import threading
from datetime import datetime, timezone, timedelta
import cv2
import numpy as np
from flask import (
    Blueprint, request, jsonify, session, current_app,
    send_file, Response, abort, stream_with_context
)

from app.config import SNAPSHOTS_DIR, SAMPLES_DIR, MODELS_DIR, DB_PATH
from app.db.database import fetch_all, fetch_one, execute_query
from app.db.models import (
    log_audit, get_user_by_id, get_user_by_username, get_all_settings,
    set_setting, is_user_locked, record_failed_login, reset_failed_login
)
from app.api.auth import (
    check_secret, hash_secret, generate_auth_token, verify_auth_token,
    get_authenticated_user, validate_admin_pin, auth_required, admin_required_api,
    revoke_auth_token
)
from app.api.live_events import live_events
from app.api.retention import cleanup_expired_events
from app.vision.camera_usage import get_camera_hours_by_day
from app.vision.anti_spoof import LivenessDetector
from app.vision.enrollment_quality import assess_enrollment_frame
from app.vision.classifier import SafeWatchFaceRecognizer

api_bp = Blueprint("flask_api", __name__, url_prefix="/api")

# Enrollment state
TARGET_SAMPLES_COUNT = 40
MIN_SAMPLES_COUNT = 30
_session_liveness: dict[str, LivenessDetector] = {}
TIME_RE = re.compile(r"^(?:[01]\d|2[0-3]):[0-5]\d$")


# ----------------- Helpers -----------------
def get_current_user():
    return get_authenticated_user()


def is_admin():
    user = get_current_user()
    return user is not None and user.get("role") == "admin"


def require_admin():
    user = get_current_user()
    if not user:
        abort(401, "Authentication required")
    if user.get("role") != "admin":
        abort(403, "Administrator privileges required")
    return user


def get_pipeline():
    return getattr(current_app, "pipeline_instance", None)


def _ensure_flat(block, number, primary_contact_id=None):
    if not block or not number:
        return None
    b = block.strip()
    n = number.strip()
    row = fetch_one("SELECT id FROM flats WHERE block=? AND number=?", (b, n))
    if row:
        if primary_contact_id:
            execute_query("UPDATE flats SET primary_contact_id=? WHERE id=?", (primary_contact_id, row["id"]))
        return row["id"]
    result = execute_query(
        "INSERT INTO flats(block, number, primary_contact_id, created_at) VALUES(?, ?, ?, ?)",
        (b, n, primary_contact_id, datetime.now(timezone.utc).isoformat())
    )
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


def _parse_dt(value):
    result = datetime.fromisoformat(value.replace("Z", "+00:00"))
    return result.replace(tzinfo=timezone.utc) if result.tzinfo is None else result


def _duplicate_match(person_id, image_hash):
    previous = fetch_all("""
        SELECT p.id AS person_id, p.name, s.image_hash
        FROM face_samples s JOIN persons p ON p.id=s.person_id
        WHERE p.id!=? AND p.status IN ('active', 'pending enrollment') AND s.image_hash IS NOT NULL
    """, (person_id,))
    for sample in previous:
        known_hash = sample["image_hash"]
        if known_hash and len(known_hash) == len(image_hash):
            distance = sum(a != b for a, b in zip(known_hash, image_hash))
            if distance <= 5:
                return {"person_id": sample["person_id"], "name": sample["name"], "distance": distance}
    return None


# ----------------- Model Retraining Background Worker -----------------
def _run_training_job_thread(pipeline, job_id: int, user_id: int | None, action: str):
    execute_query("UPDATE training_jobs SET status='running', progress=1 WHERE id=?", (job_id,))

    def progress(percent, epoch=0, message=""):
        execute_query("UPDATE training_jobs SET progress=?, epoch=? WHERE id=?", (percent, epoch, job_id))

    try:
        result = pipeline.retrain_model(progress_callback=progress)
        now = datetime.now(timezone.utc).isoformat()
        if result.get("success"):
            acc = result.get("validation_accuracy", result.get("accuracy", 0))
            execute_query("""
                UPDATE training_jobs SET status='completed', progress=100, validation_accuracy=?,
                  completed_at=?, model_version=? WHERE id=?
            """, (acc, now, result.get("version"), job_id))
            log_audit("system", action, f"Model v{result.get('version')} validated at {acc}%", user_id)
        else:
            execute_query("UPDATE training_jobs SET status='failed', error=?, completed_at=? WHERE id=?",
                          (result.get("message", "Training failed"), now, job_id))
    except Exception as exc:
        now = datetime.now(timezone.utc).isoformat()
        execute_query("UPDATE training_jobs SET status='failed', error=?, completed_at=? WHERE id=?",
                      (str(exc), now, job_id))


def _schedule_retraining(pipeline, user_id: int | None, action: str):
    active = fetch_one("SELECT id FROM training_jobs WHERE status='running' ORDER BY id DESC LIMIT 1")
    if active:
        return {"success": True, "scheduled": False, "job_id": active["id"], "message": "Training is already running"}
    now = datetime.now(timezone.utc).isoformat()
    result = execute_query("INSERT INTO training_jobs(status, progress, started_at) VALUES('queued', 0, ?)", (now,))
    job_id = result["lastrowid"]
    t = threading.Thread(target=_run_training_job_thread, args=(pipeline, job_id, user_id, action), daemon=True)
    t.start()
    prev_version = getattr(pipeline.recognizer, "model_version", 0) if (pipeline and hasattr(pipeline, "recognizer")) else 0
    return {
        "success": True,
        "scheduled": True,
        "job_id": job_id,
        "previous_version": prev_version,
        "message": "Model training queued in the background"
    }


# ==================== AUTHENTICATION & SESSIONS ====================
@api_bp.before_request
def enforce_api_authentication():
    if request.method == "OPTIONS":
        return
    # Public endpoints exempt from auth requirement
    if request.path in ("/api/auth/login", "/api/health"):
        return
    user = get_current_user()
    if not user:
        return jsonify({"error": "Unauthorized", "detail": "Authentication required"}), 401


@api_bp.route("/auth/login", methods=["POST"])
def api_auth_login():
    data = request.get_json() or {}
    username = data.get("username", "").strip()
    password = data.get("password", "").strip()
    client_ip = request.remote_addr or "127.0.0.1"

    if not username or not password:
        return jsonify({"error": "Bad Request", "detail": "Username and password required"}), 400

    user = get_user_by_username(username)
    if not user:
        return jsonify({"error": "Unauthorized", "detail": "Invalid username or password"}), 401

    if is_user_locked(user):
        log_audit(username, "login_blocked", "Account is locked due to excessive failed attempts", user["id"], client_ip)
        return jsonify({"error": "Locked", "detail": f"Account locked until {user['locked_until']}"}), 423

    if not check_secret(password, user["password_hash"]):
        lock_res = record_failed_login(username, max_attempts=5, lock_minutes=15)
        log_audit(username, "login_failed", f"Failed attempt {lock_res['failed_attempts'] if lock_res else '?'}", user["id"], client_ip)
        if lock_res and lock_res.get("locked_until"):
            return jsonify({"error": "Locked", "detail": "Account locked for 15 minutes due to 5 failed attempts."}), 423
        rem = 5 - (lock_res["failed_attempts"] if lock_res else 0)
        return jsonify({"error": "Unauthorized", "detail": f"Invalid username or password. ({rem} attempts remaining)"}), 401

    # Login Success
    reset_failed_login(user["id"])
    session["user_id"] = user["id"]
    session["username"] = user["username"]
    session["role"] = user["role"]
    session["must_change_password"] = bool(user["must_change_password"])

    token = generate_auth_token(user["id"], user["role"], user["username"])
    log_audit(user["username"], "login_success", f"API login successful ({user['role']})", user["id"], client_ip)

    return jsonify({
        "success": True,
        "token": token,
        "user": {
            "id": user["id"],
            "username": user["username"],
            "role": user["role"],
            "must_change_password": bool(user["must_change_password"])
        }
    })


@api_bp.route("/auth/me", methods=["GET"])
def api_auth_me():
    user = get_current_user()
    if not user:
        return jsonify({"error": "Unauthorized", "detail": "Authentication required"}), 401
    return jsonify({
        "id": user["id"],
        "username": user["username"],
        "role": user["role"],
        "must_change_password": bool(user["must_change_password"])
    })


@api_bp.route("/auth/change-password", methods=["POST"])
def api_auth_change_password():
    user = get_current_user()
    if not user:
        return jsonify({"error": "Unauthorized", "detail": "Authentication required"}), 401
    data = request.get_json() or {}
    old_pwd = data.get("old_password", "")
    new_pwd = data.get("new_password", "")
    if not check_secret(old_pwd, user["password_hash"]):
        return jsonify({"error": "Bad Request", "detail": "Current password incorrect"}), 400
    if len(new_pwd) < 6:
        return jsonify({"error": "Bad Request", "detail": "New password must be at least 6 characters"}), 400
    new_hash = hash_secret(new_pwd)
    execute_query("UPDATE users SET password_hash = ?, must_change_password = 0 WHERE id = ?", (new_hash, user["id"]))
    session["must_change_password"] = False
    log_audit(user["username"], "password_changed", "Password updated via API", user["id"])
    return jsonify({"success": True, "message": "Password changed successfully"})


@api_bp.route("/auth/logout", methods=["POST"])
def api_auth_logout():
    # Extract token if present and revoke it
    auth_header = request.headers.get("Authorization", "")
    token = None
    if auth_header.startswith("Bearer "):
        token = auth_header.split(" ", 1)[1].strip()
    elif auth_header.startswith("Token "):
        token = auth_header.split(" ", 1)[1].strip()
    if not token and hasattr(request, "args"):
        token = request.args.get("token") or request.args.get("access_token")
    if token:
        revoke_auth_token(token)

    user = get_current_user()
    username = user["username"] if user else "user"
    session.clear()
    try:
        pipe = get_pipeline()
        if pipe and user and user.get("role") == "admin":
            pipe.turn_off_all_cameras()
    except Exception:
        pass
    log_audit(username, "logout", "API logout and active cameras turned off")
    return jsonify({"success": True, "message": "Logged out successfully"})


@api_bp.route("/auth/verify-pin", methods=["POST"])
def verify_pin():
    user = get_current_user()
    if not user or user.get("role") != "admin":
        return jsonify({"valid": False, "message": "Admin privileges required"}), 403
    data = request.get_json() or {}
    pin = data.get("pin", "")
    ok, err, code = validate_admin_pin(user, pin, "verify_pin", request.remote_addr or "127.0.0.1")
    if not ok:
        return jsonify({"valid": False, "message": err or "Invalid PIN"}), code
    return jsonify({"valid": True, "message": "PIN verified successfully"})


# ==================== LIVE EVENTS & METRICS ====================
@api_bp.route("/live/events", methods=["GET"])
def live_event_stream():
    user = get_current_user()
    if not user:
        abort(401, "Authentication required for live events")
    return Response(
        stream_with_context(live_events.subscribe()),
        mimetype="text/event-stream",
        headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"}
    )


@api_bp.route("/pipeline/metrics", methods=["GET"])
def get_pipeline_metrics():
    camera_id = request.args.get("camera_id", type=int)
    pipe = get_pipeline()
    if not pipe:
        return jsonify({
            "fps": 0.0, "latency_ms": 0.0, "status": "offline", "camera_status": "offline",
            "premises_status": "Secure", "active_alerts": 0, "people_count": 0, "vehicle_count": 0, "animal_count": 0
        })
    camera = pipe.get_camera_stream(camera_id)
    camera_status = camera.status if camera else "offline"
    return jsonify({
        "fps": pipe.fps,
        "latency_ms": pipe.latency_ms,
        "premises_status": pipe.premises_status,
        "active_alerts": pipe.active_alert_count,
        "people_count": pipe.stat_people_count,
        "vehicle_count": pipe.stat_vehicle_count,
        "animal_count": pipe.stat_animal_count,
        "camera_status": camera_status
    })


# ==================== ALERTS ====================
@api_bp.route("/alerts", methods=["GET"])
def list_alerts():
    tab = request.args.get("tab", "all")
    status = request.args.get("status", "all")
    severity = request.args.get("severity", "all")
    classification = request.args.get("classification", "all")
    min_priority = request.args.get("min_priority", type=float)
    sort_by = request.args.get("sort", "recent")
    query = """
        SELECT a.*, e.type, e.camera_id, c.name as camera_name, e.track_id,
               e.confidence, e.snapshot_path, e.details
        FROM alerts a
        JOIN events e ON a.event_id = e.id
        LEFT JOIN cameras c ON e.camera_id = c.id
        WHERE a.status != 'suppressed'
    """
    params = []
    if tab == "important":
        query += " AND a.severity IN ('important', 'critical')"
    elif tab == "info":
        query += " AND a.severity = 'info'"
    if status != "all":
        query += " AND a.status = ?"
        params.append(status)
    if severity != "all":
        query += " AND a.severity = ?"
        params.append(severity)
    if classification != "all":
        query += " AND a.classification = ?"
        params.append(classification)
    if min_priority is not None:
        query += " AND a.priority_score >= ?"
        params.append(min_priority)
    if sort_by == "priority":
        query += " ORDER BY a.priority_score DESC, a.id DESC LIMIT 100"
    else:
        query += " ORDER BY a.id DESC LIMIT 100"
    alerts = fetch_all(query, tuple(params))
    return jsonify({"alerts": alerts})


@api_bp.route("/alerts/grouped", methods=["GET"])
def list_grouped_alerts():
    from app.api.alert_intelligence import get_grouped_alerts
    status = request.args.get("status", "active")
    severity = request.args.get("severity", "all")
    limit = request.args.get("limit", 50, type=int)
    groups = get_grouped_alerts(status=status, severity=severity, limit=limit)
    return jsonify({"groups": groups, "count": len(groups)})


@api_bp.route("/alerts/active/count", methods=["GET"])
def get_active_alerts_count():
    row = fetch_one("SELECT COUNT(*) as count FROM alerts WHERE status = 'active'")
    return jsonify({"active_count": row["count"] if row else 0})


@api_bp.route("/alerts/<int:alert_id>/acknowledge", methods=["POST"])
def acknowledge_alert(alert_id):
    alert = fetch_one("SELECT * FROM alerts WHERE id = ?", (alert_id,))
    if not alert:
        abort(404, "Alert not found")
    user = get_current_user()
    username = user["username"] if user else "admin"
    now = datetime.now(timezone.utc).isoformat()
    execute_query("UPDATE alerts SET status = 'acknowledged', acknowledged_at = ?, acknowledged_by = ? WHERE id = ?", (now, username, alert_id))
    log_audit(user["id"] if user else 1, "acknowledge_alert", f"Acknowledged alert #{alert_id}")
    return jsonify({"status": "acknowledged", "alert_id": alert_id})


@api_bp.route("/alerts/<int:alert_id>/resolve", methods=["POST"])
def resolve_alert(alert_id):
    alert = fetch_one("SELECT * FROM alerts WHERE id = ?", (alert_id,))
    if not alert:
        abort(404, "Alert not found")
    user = get_current_user()
    username = user["username"] if user else "admin"
    now = datetime.now(timezone.utc).isoformat()
    execute_query("UPDATE alerts SET status = 'resolved', resolved_at = ?, resolved_by = ? WHERE id = ?", (now, username, alert_id))
    log_audit(user["id"] if user else 1, "resolve_alert", f"Resolved alert #{alert_id}")
    return jsonify({"status": "resolved", "alert_id": alert_id})


# ==================== EVENTS ====================
def serialize_event_dict(event: dict) -> dict:
    """
    Exposes consistent SafeWatch event metadata for Web and Mobile clients:
    - is_tripwire (bool): True for directional tripwires
    - direction (str | None): 'IN' or 'OUT' derived from tripwire event type
    - entity_category (str | None): 'person', 'unknown', 'vehicle', 'animal', 'object'
    - track_id (int | str | None): Full alphanumeric or integer tracking ID
    - confidence (float | None): Detection/matching confidence
    - Preserves all original columns and details text without modification
    """
    if not isinstance(event, dict):
        return event

    ev_type = (event.get("type") or "").strip().lower()
    details = event.get("details") or ""
    is_tripwire = ev_type in ("tripwire_entry", "tripwire_exit")

    # 1. Direction: strictly derived from tripwire event type; None for non-tripwires
    if ev_type == "tripwire_entry":
        direction = "IN"
    elif ev_type == "tripwire_exit":
        direction = "OUT"
    else:
        direction = None

    # 2. Track ID: preserve full alphanumeric ID if in details; otherwise fallback to column
    raw_track_id = event.get("track_id")
    track_id = raw_track_id
    if details:
        m_trk = re.search(r"Track\s*#([A-Za-z0-9_-]+)", details)
        if m_trk:
            val = m_trk.group(1)
            if not val.isdigit():
                track_id = val
            elif raw_track_id is None:
                try:
                    track_id = int(val)
                except ValueError:
                    track_id = val

    # 3. Entity category: extracted from stored details, track prefix, or deterministic event types
    entity_category = None
    if is_tripwire:
        m = re.search(r"crossed\s+\[(?:IN|OUT)\]\s+by\s+([a-zA-Z0-9_-]+)", details)
        if m:
            entity_category = m.group(1).lower()
        else:
            track_str = str(track_id or "").upper()
            if track_str.startswith("VEH-"):
                entity_category = "vehicle"
            elif track_str.startswith("ANI-"):
                entity_category = "animal"
            elif track_str.startswith("OBJ-"):
                entity_category = "object"
            elif track_str.startswith("WPN-"):
                entity_category = "weapon"
            elif track_str.startswith("PER-"):
                entity_category = "person"
            else:
                # Parse live pipeline format: "<Label> (Track #<id>) crossed <zone> [IN|OUT]"
                m_live = re.match(r"^\s*([^(]+?)\s*\(\s*Track\s*#", details)
                if m_live:
                    lead = m_live.group(1).strip().lower()
                    if lead == "unknown" or lead.startswith("unknown "):
                        entity_category = "unknown"
                    elif lead == "person":
                        entity_category = "person"
                    elif "weapon" in lead:
                        entity_category = "weapon"
                    elif lead in ("vehicle", "car", "truck", "bus", "motorcycle", "bicycle", "train", "boat", "airplane"):
                        entity_category = "vehicle"
                    elif lead in ("animal", "dog", "cat", "bird", "horse", "sheep", "cow", "elephant", "bear", "zebra", "giraffe"):
                        entity_category = "animal"
                    elif lead in ("object", "backpack", "umbrella", "handbag", "tie", "suitcase", "bottle", "cup", "fork", "knife", "spoon", "bowl"):
                        entity_category = "object"
                    elif event.get("person_id") or event.get("person_name") or (track_id is not None and str(track_id).isdigit()):
                        entity_category = "person"
                elif event.get("person_id") or event.get("person_name"):
                    entity_category = "person"
    elif ev_type in ("vehicle", "animal", "object"):
        entity_category = ev_type
    elif ev_type == "weapon":
        entity_category = "object"
    elif ev_type == "unknown_person":
        entity_category = "unknown"
    elif ev_type in ("known_person", "face_covering", "fall", "running", "loitering", "fight", "spoof_attempt", "restricted_zone"):
        entity_category = "person"
    elif ev_type in ("entry", "exit"):
        if event.get("person_id") or event.get("person_name") or ("person" in details.lower()) or ("entered" in details.lower()) or ("left" in details.lower()):
            entity_category = "person"

    # 4. Confidence: ensure clean float if present
    raw_conf = event.get("confidence")
    if raw_conf is not None:
        try:
            confidence = float(raw_conf)
        except (ValueError, TypeError):
            confidence = raw_conf
    else:
        confidence = None

    event["is_tripwire"] = is_tripwire
    event["direction"] = direction
    event["entity_category"] = entity_category
    event["track_id"] = track_id
    event["confidence"] = confidence
    return event


@api_bp.route("/events", methods=["GET"])
def list_events():
    event_type = request.args.get("type", "all")
    camera_id = request.args.get("camera_id")
    timeframe = request.args.get("timeframe", "all")
    category = request.args.get("category", "all")
    direction = request.args.get("direction")
    search = request.args.get("search", "").strip()
    limit = min(max(request.args.get("limit", 100, type=int), 1), 500)
    offset = max(request.args.get("offset", 0, type=int), 0)
    query = """
        SELECT e.*, c.name as camera_name, p.name as person_name
        FROM events e
        LEFT JOIN cameras c ON e.camera_id = c.id
        LEFT JOIN persons p ON e.person_id = p.id
        WHERE 1=1
    """
    params = []
    if event_type != "all":
        query += " AND e.type = ?"
        params.append(event_type)

    if direction is not None and direction.strip() != "":
        direction_norm = direction.strip().upper()
        if direction_norm not in ("IN", "OUT"):
            abort(400, "Invalid direction parameter. Must be 'IN' or 'OUT'.")
        if direction_norm == "IN":
            query += " AND e.type = ?"
            params.append("tripwire_entry")
        else:
            query += " AND e.type = ?"
            params.append("tripwire_exit")

    now = datetime.now(timezone.utc)
    if timeframe == "today":
        query += " AND e.timestamp >= ?"
        params.append(now.replace(hour=0, minute=0, second=0, microsecond=0).isoformat())
    elif timeframe == "yesterday":
        today = now.replace(hour=0, minute=0, second=0, microsecond=0)
        query += " AND e.timestamp >= ? AND e.timestamp < ?"
        params.extend([(today - timedelta(days=1)).isoformat(), today.isoformat()])
    elif timeframe == "week":
        query += " AND e.timestamp >= ?"
        params.append((now - timedelta(days=7)).isoformat())
    elif timeframe == "custom":
        try:
            start = datetime.fromisoformat(request.args["custom_start"]).replace(tzinfo=timezone.utc)
            end = datetime.fromisoformat(request.args["custom_end"]).replace(tzinfo=timezone.utc) + timedelta(days=1)
            if end <= start:
                raise ValueError
        except (KeyError, TypeError, ValueError):
            abort(400, "Custom date range must include valid start and end dates in order.")
        query += " AND e.timestamp >= ? AND e.timestamp < ?"
        params.extend([start.isoformat(), end.isoformat()])
    category_types = {
        "people": ("known_person", "unknown_person", "loitering", "running", "restricted_zone", "fall", "fight", "face_covering"),
        "unknown": ("unknown_person",),
        "vehicles": ("vehicle",),
        "animals": ("animal",),
        "objects": ("object", "weapon"),
        "movement": ("entry", "exit", "tripwire_entry", "tripwire_exit"),
        "tripwires": ("tripwire_entry", "tripwire_exit"),
        "tripwire": ("tripwire_entry", "tripwire_exit"),
    }
    if category in category_types:
        types = category_types[category]
        query += " AND e.type IN (" + ", ".join("?" for _ in types) + ")"
        params.extend(types)
    if search:
        pattern = f"%{search}%"
        query += " AND (e.details LIKE ? OR e.type LIKE ? OR c.name LIKE ? OR p.name LIKE ?)"
        params.extend([pattern, pattern, pattern, pattern])
    if camera_id:
        query += " AND e.camera_id = ?"
        params.append(int(camera_id))
    query += " ORDER BY e.id DESC LIMIT ? OFFSET ?"
    params.extend([limit, offset])
    events = fetch_all(query, tuple(params))
    serialized_events = [serialize_event_dict(dict(e)) for e in events]
    return jsonify({"events": serialized_events})


@api_bp.route("/events/<int:event_id>", methods=["GET"])
def get_event_detail(event_id: int):
    event = fetch_one("""
        SELECT e.*, c.name as camera_name, p.name as person_name
        FROM events e
        LEFT JOIN cameras c ON e.camera_id = c.id
        LEFT JOIN persons p ON e.person_id = p.id
        WHERE e.id = ?
    """, (event_id,))
    if not event:
        return jsonify({"error": "Not Found", "detail": "Event record not found"}), 404
    return jsonify({"event": serialize_event_dict(dict(event))})


@api_bp.route("/events/export", methods=["GET"])
@api_bp.route("/events/export/csv", methods=["GET"])
def export_events_csv():
    rows = fetch_all("""
        SELECT e.id, e.timestamp, e.type, e.camera_id, c.name as camera_name,
               e.person_id, p.name as person_name, e.confidence, e.track_id
        FROM events e
        LEFT JOIN cameras c ON e.camera_id = c.id
        LEFT JOIN persons p ON e.person_id = p.id
        ORDER BY e.id DESC LIMIT 1000
    """)
    output = io.StringIO()
    writer = csv.writer(output)
    writer.writerow(["ID", "Timestamp", "Type", "Camera ID", "Camera Name", "Person ID", "Person Name", "Confidence", "Track ID"])
    for r in rows:
        writer.writerow([r["id"], r["timestamp"], r["type"], r["camera_id"], r["camera_name"], r["person_id"], r["person_name"], r["confidence"], r["track_id"]])
    return Response(output.getvalue(), mimetype="text/csv", headers={"Content-Disposition": "attachment; filename=events.csv"})


# ==================== CAMERAS ====================
@api_bp.route("/cameras", methods=["GET"])
def list_cameras():
    cameras = fetch_all("SELECT * FROM cameras ORDER BY id ASC")
    return jsonify({"cameras": cameras})


@api_bp.route("/cameras", methods=["POST"])
def create_camera():
    require_admin()
    data = request.get_json() or {}
    name = data.get("name", "New Camera")
    source = data.get("source", "0")
    sens = float(data.get("sensitivity", 0.70))
    interval = int(data.get("snapshot_interval", 5))
    cont = 1 if data.get("continuous", True) else 0
    now = datetime.now(timezone.utc).isoformat()
    cid = execute_query(
        "INSERT INTO cameras (name, source, sensitivity, snapshot_interval, continuous, is_active, status, created_at) VALUES (?, ?, ?, ?, ?, 1, 'connected', ?)",
        (name, source, sens, interval, cont, now)
    )
    return jsonify({"id": cid["lastrowid"], "status": "created"})


@api_bp.route("/cameras/<int:camera_id>", methods=["PUT"])
def update_camera(camera_id):
    require_admin()
    data = request.get_json() or {}
    execute_query("""
        UPDATE cameras SET name = ?, source = ?, sensitivity = ?, snapshot_interval = ?, continuous = ?, is_active = ?
        WHERE id = ?
    """, (data.get("name"), data.get("source"), float(data.get("sensitivity", 0.7)), int(data.get("snapshot_interval", 5)),
          1 if data.get("continuous") else 0, 1 if data.get("is_active", True) else 0, camera_id))
    return jsonify({"id": camera_id, "status": "updated"})


@api_bp.route("/cameras/<int:camera_id>", methods=["DELETE"])
def delete_camera(camera_id):
    require_admin()
    execute_query("DELETE FROM cameras WHERE id = ?", (camera_id,))
    return jsonify({"id": camera_id, "status": "deleted"})


@api_bp.route("/cameras/power", methods=["POST"])
def toggle_camera_power():
    data = request.get_json() or {}
    cam_id = data.get("camera_id", 1)
    enabled = bool(data.get("enabled", True))
    pipe = get_pipeline()
    if pipe:
        cam = pipe.get_camera_stream(cam_id)
        if cam:
            cam.set_hardware_power(enabled)
            cam.is_active = enabled
    return jsonify({"camera_id": cam_id, "enabled": enabled})


@api_bp.route("/cameras/client-frame", methods=["POST"])
def client_frame():
    data = request.get_json() or {}
    cam_id = data.get("camera_id", 1)
    b64 = data.get("image_base64", "")
    device_label = data.get("device_label", "Browser Device Camera")
    if "," in b64:
        b64 = b64.split(",", 1)[1]
    pipe = get_pipeline()
    if pipe and b64:
        try:
            raw = base64.b64decode(b64)
            arr = np.frombuffer(raw, dtype=np.uint8)
            frame = cv2.imdecode(arr, cv2.IMREAD_COLOR)
            if frame is not None:
                cam = pipe.get_camera_stream(cam_id)
                if cam:
                    cam.push_client_frame(frame, device_label=device_label)
        except Exception:
            pass
    return jsonify({"status": "ok"})


@api_bp.route("/cameras/client-disconnect", methods=["POST"])
def client_disconnect():
    data = request.get_json() or {}
    cam_id = data.get("camera_id", 1)
    pipe = get_pipeline()
    if pipe:
        cam = pipe.get_camera_stream(cam_id)
        if cam and hasattr(cam, "release_client_stream"):
            cam.release_client_stream()
    return jsonify({"status": "disconnected"})


@api_bp.route("/cameras/client-status", methods=["GET"])
def get_client_camera_status():
    cam_id = request.args.get("camera_id", 1, type=int)
    pipe = get_pipeline()
    if not pipe:
        return jsonify({"camera_id": cam_id, "status": "offline", "client_streaming": False, "hardware_enabled": False, "fps": 0.0})
    cam = pipe.get_camera_stream(cam_id)
    if not cam:
        return jsonify({"camera_id": cam_id, "status": "offline", "client_streaming": False, "hardware_enabled": False, "fps": 0.0})
    return jsonify({
        "camera_id": cam.camera_id,
        "client_streaming": cam.is_client_streaming() if hasattr(cam, "is_client_streaming") else False,
        "hardware_enabled": getattr(cam, "hardware_enabled", True),
        "device_label": getattr(cam, "client_device_label", ""),
        "status": cam.status,
        "fps": cam.fps
    })


# ==================== ZONES ====================
@api_bp.route("/zones", methods=["GET"])
def list_zones():
    cam_id = request.args.get("camera_id", 1, type=int)
    rows = fetch_all("SELECT * FROM zones WHERE camera_id = ? ORDER BY id ASC", (cam_id,))
    zones = []
    for r in rows:
        try:
            raw_poly = json.loads(r["polygon_json"])
            if isinstance(raw_poly, dict):
                points = raw_poly.get("points", [])
                direction = raw_poly.get("direction", "left_to_right")
            else:
                points = raw_poly
                direction = "left_to_right"
            zones.append({
                "id": r["id"], "camera_id": r["camera_id"], "name": r["name"],
                "zone_type": r["zone_type"], "polygon": points, "direction": direction,
                "created_at": r["created_at"]
            })
        except Exception:
            pass
    return jsonify({"zones": zones})


@api_bp.route("/zones", methods=["POST"])
def save_zone():
    require_admin()
    data = request.get_json() or {}
    poly = data.get("polygon", [])
    zone_type = data.get("zone_type", "restricted")
    direction = data.get("direction", "left_to_right")

    VALID_ZONE_TYPES = ("restricted", "loitering", "entry_exit", "tripwire")
    if zone_type not in VALID_ZONE_TYPES:
        abort(400, "Unsupported zone type.")

    VALID_DIRECTIONS = ("left_to_right", "right_to_left", "bidirectional")

    if zone_type == "tripwire":
        if len(poly) != 2:
            abort(400, "Tripwire must contain exactly 2 points.")
        if direction not in VALID_DIRECTIONS:
            abort(400, "Invalid tripwire direction. Must be left_to_right, right_to_left, or bidirectional.")
        # Validate coordinates: each point must be [x, y] or {'x':..., 'y':...} with normalized values in [0.0, 1.0]
        cleaned_points = []
        for pt in poly:
            if isinstance(pt, dict) and "x" in pt and "y" in pt:
                x_val, y_val = pt["x"], pt["y"]
            elif isinstance(pt, (list, tuple)) and len(pt) == 2:
                x_val, y_val = pt[0], pt[1]
            else:
                abort(400, "Tripwire coordinates must be [x, y] pairs or {'x':..., 'y':...} objects.")
            try:
                x, y = float(x_val), float(y_val)
            except (ValueError, TypeError):
                abort(400, "Tripwire coordinates must be numeric.")
            if not (0.0 <= x <= 1.0 and 0.0 <= y <= 1.0):
                abort(400, "Tripwire coordinates must be normalized in range [0.0, 1.0].")
            cleaned_points.append([round(x, 4), round(y, 4)])

        payload_data = {
            "points": cleaned_points,
            "direction": direction
        }
        poly_json = json.dumps(payload_data)
    else:
        if len(poly) < 3:
            abort(400, "Polygon must contain at least 3 points.")
        poly_json = json.dumps(poly)

    now = datetime.now(timezone.utc).isoformat()
    zid = execute_query(
        "INSERT INTO zones (camera_id, name, zone_type, polygon_json, created_at) VALUES (?, ?, ?, ?, ?)",
        (data.get("camera_id", 1), data.get("name", "Zone"), zone_type, poly_json, now)
    )
    return jsonify({"id": zid["lastrowid"], "status": "created"})


@api_bp.route("/zones/<int:zone_id>", methods=["DELETE"])
def delete_zone(zone_id):
    require_admin()
    execute_query("DELETE FROM zones WHERE id = ?", (zone_id,))
    return jsonify({"id": zone_id, "status": "deleted"})


# ==================== SETTINGS ====================
@api_bp.route("/settings", methods=["GET"])
def list_settings():
    return jsonify({"settings": get_all_settings()})


@api_bp.route("/settings", methods=["POST"])
def update_settings():
    require_admin()
    data = request.get_json() or {}
    updates = data.get("settings", {})
    for k, v in updates.items():
        value = str(v).strip()
        if k == "detection_confidence_threshold":
            try:
                threshold = float(value)
            except ValueError:
                abort(400, "Detection confidence must be between 0.970 and 0.990.")
            if not 0.97 <= threshold <= 0.99:
                abort(400, "Detection confidence must be between 0.970 and 0.990.")
            value = f"{threshold:.3f}"
        set_setting(k, value)
    log_audit(session.get("user_id", 1), "update_settings", f"Updated {len(updates)} settings")
    return jsonify({"status": "success", "updated": list(updates.keys())})


# ==================== STORAGE ====================
@api_bp.route("/storage/stats", methods=["GET"])
def storage_stats():
    import shutil
    from app.config import RECORDINGS_DIR
    from app.api.retention import check_storage_capacity

    total, used, free = shutil.disk_usage(str(SNAPSHOTS_DIR))

    def directory_stats(directory):
        if not directory.exists():
            return 0, 0
        files = [path for path in directory.rglob("*") if path.is_file()]
        return sum(path.stat().st_size for path in files), len(files)

    snap_bytes, snap_count = directory_stats(SNAPSHOTS_DIR)
    rec_bytes, rec_count = directory_stats(RECORDINGS_DIR)
    sample_bytes, sample_count = directory_stats(SAMPLES_DIR)
    model_bytes, model_count = directory_stats(MODELS_DIR)
    db_size = os.path.getsize(DB_PATH) if os.path.exists(DB_PATH) else 0
    all_settings = get_all_settings()
    prot_row = fetch_one("SELECT COUNT(*) as total FROM events WHERE COALESCE(is_protected, 0) = 1")
    cap = check_storage_capacity()
    return jsonify({
        "disk": {
            "total_gb": round(total / (1024**3), 2),
            "used_gb": round(used / (1024**3), 2),
            "free_gb": round(free / (1024**3), 2),
            "used_pct": round(used / max(1, total) * 100, 1)
        },
        "breakdown": {
            "snapshots_bytes": snap_bytes,
            "snapshots_mb": round(snap_bytes / (1024**2), 2),
            "snapshots_count": snap_count,
            "recordings_bytes": rec_bytes,
            "recordings_mb": round(rec_bytes / (1024**2), 2),
            "recordings_count": rec_count,
            "samples_bytes": sample_bytes,
            "samples_mb": round(sample_bytes / (1024**2), 2),
            "samples_count": sample_count,
            "models_bytes": model_bytes,
            "models_mb": round(model_bytes / (1024**2), 2),
            "models_count": model_count,
            "database_bytes": db_size,
            "database_mb": round(db_size / (1024**2), 2),
            "images_mb": round((snap_bytes + sample_bytes) / (1024**2), 2),
            "videos_mb": round(rec_bytes / (1024**2), 2),
            "other_mb": round((model_bytes + db_size) / (1024**2), 2)
        },
        "retention_days": int(all_settings.get("retention_days", 30)),
        "auto_cleanup_enabled": str(all_settings.get("auto_cleanup_enabled", "1")).lower() in ("1", "true", "yes", "on"),
        "encrypt_snapshots_enabled": str(all_settings.get("encrypt_snapshots", "0")).lower() in ("1", "true", "yes", "on"),
        "protected_events_count": int(prot_row["total"]) if prot_row else 0,
        "capacity_status": cap["status"],
        "biometrics_protected_from_retention": True
    })


@api_bp.route("/storage/capacity-alerts", methods=["GET"])
def get_storage_capacity_alerts():
    from app.api.retention import check_storage_capacity
    warn_pct = request.args.get("warn_pct", type=float)
    critical_pct = request.args.get("critical_pct", type=float)
    return jsonify(check_storage_capacity(warn_pct=warn_pct, critical_pct=critical_pct))


@api_bp.route("/storage/cleanup-history", methods=["GET"])
def get_storage_cleanup_history():
    from app.api.retention import get_cleanup_history
    limit = request.args.get("limit", 25, type=int)
    runs = get_cleanup_history(limit=limit)
    return jsonify({"runs": runs, "count": len(runs)})


@api_bp.route("/storage/optimize", methods=["POST"])
def optimize_storage_database():
    require_admin()
    from app.api.retention import optimize_database
    data = request.get_json(silent=True) or {}
    res = optimize_database(run_vacuum=bool(data.get("vacuum", False)))
    user = get_current_user()
    log_audit(user["username"] if user else "admin", "storage_optimized", f"Reclaimed {res['reclaimed_bytes']} bytes")
    return jsonify(res)


@api_bp.route("/storage/recordings", methods=["GET"])
def get_storage_recordings():
    from app.api.retention import list_video_recordings
    limit = request.args.get("limit", 50, type=int)
    return jsonify(list_video_recordings(limit=limit))


@api_bp.route("/events/<int:event_id>/protect", methods=["POST"])
def protect_event_from_retention(event_id):
    require_admin()
    from app.api.retention import set_event_protection
    data = request.get_json() or {}
    is_protected = bool(data.get("is_protected", True))
    reason = data.get("reason")
    result = set_event_protection(event_id, is_protected=is_protected, reason=reason)
    if result is None:
        abort(404, "Event not found")
    user = get_current_user()
    action = "event_protected" if is_protected else "event_unprotected"
    log_audit(user["username"] if user else "admin", action, f"Event #{event_id} protection={is_protected} ({reason or ''})")
    return jsonify(result)


@api_bp.route("/storage/retention", methods=["POST"])
def update_storage_retention():
    require_admin()
    data = request.get_json() or {}
    days = data.get("retention_days")
    if days not in (7, 30, 90):
        abort(400, "Retention period must be 7, 30, or 90 days.")
    set_setting("retention_days", str(days))
    set_setting("auto_cleanup_enabled", "1" if data.get("auto_cleanup", True) else "0")
    if "encrypt_snapshots" in data:
        set_setting("encrypt_snapshots", "1" if data["encrypt_snapshots"] else "0")
    log_audit("admin", "retention_updated", f"Set snapshot retention to {days} days")
    return jsonify({"success": True, "retention_days": days, "auto_cleanup": bool(data.get("auto_cleanup", True))})


@api_bp.route("/storage/cleanup", methods=["POST"])
def storage_cleanup():
    require_admin()
    result = cleanup_expired_events()
    result["success"] = True
    result["message"] = (
        f"Removed {result['deleted_records']} expired events, "
        f"{result['deleted_sessions']} track sessions, and {result['deleted_files']} snapshots."
    )
    return jsonify(result)


@api_bp.route("/storage/clear-all", methods=["POST"])
def storage_clear_all_data():
    user = require_admin()
    from app.api.retention import clear_all_safewatch_data
    from app.config import RECORDINGS_DIR

    data = request.get_json(silent=True) or {}
    password = str(data.get("password") or "")
    confirm = bool(data.get("confirm", False))
    confirm_text = str(data.get("confirm_text") or "").strip().upper()

    if not password:
        return jsonify({"success": False, "error": "Administrator password is required."}), 400
    if not confirm or confirm_text != "CLEAR ALL":
        return jsonify({"success": False, "error": "Confirmation required: type 'CLEAR ALL' to proceed."}), 400
    if not check_secret(password, user["password_hash"]):
        log_audit(user["username"], "clear_all_data_denied", "Failed admin password verification for Clear All Data", user["id"])
        return jsonify({"success": False, "error": "Invalid administrator password."}), 403

    result = clear_all_safewatch_data(
        actor_username=user["username"],
        actor_user_id=user["id"],
        db_path=DB_PATH,
        snapshots_dir=SNAPSHOTS_DIR,
        recordings_dir=RECORDINGS_DIR,
        samples_dir=SAMPLES_DIR,
        models_dir=MODELS_DIR,
        pipeline=get_pipeline(),
    )
    return jsonify(result)


# ==================== PERSONS & SAMPLES ====================
@api_bp.route("/persons", methods=["GET"])
def list_persons():
    search = request.args.get("search", "").strip()
    block = request.args.get("block", "").strip()
    flat = request.args.get("flat", "").strip()
    category = request.args.get("category", "").strip()
    status = request.args.get("status", "").strip()
    sort = request.args.get("sort", "name")
    page = max(1, request.args.get("page", 1, type=int))
    page_size = min(max(1, request.args.get("page_size", 50, type=int)), 200)
    group_by_flat = request.args.get("group_by_flat", "false").lower() in ("1", "true")

    user = get_current_user()
    where, params = [], []
    if search:
        where.append("(p.name LIKE ? OR p.phone LIKE ? OR p.email LIKE ?)")
        params.extend([f"%{search}%"] * 3)
    if block:
        where.append("p.block = ?"); params.append(block)
    if flat:
        where.append("p.flat_number = ?"); params.append(flat)
    if category:
        where.append("p.category = ?"); params.append(category)
    if status:
        where.append("p.status = ?"); params.append(status)

    if user and user.get("role") == "resident":
        contact = fetch_one("SELECT block, flat_number FROM persons WHERE id=?", (user.get("person_id"),)) if user.get("person_id") else None
        if not contact:
            abort(403, "Resident account is not linked to a flat")
        where.extend(["p.block = ?", "p.flat_number = ?"])
        params.extend([contact["block"], contact["flat_number"]])

    order_by = {
        "name": "p.name COLLATE NOCASE",
        "category": "p.category",
        "flat": "p.block, p.flat_number, p.name",
        "created": "p.created_at DESC",
        "expiry": "p.expiry_date"
    }.get(sort, "p.name COLLATE NOCASE")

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
    if group_by_flat:
        for person in rows:
            key = f"{person.get('block') or '—'} / {person.get('flat_number') or '—'}"
            grouped.setdefault(key, []).append(person)

    return jsonify({
        "persons": rows,
        "total": total,
        "page": page,
        "page_size": page_size,
        "groups": grouped if group_by_flat else None
    })


@api_bp.route("/persons", methods=["POST"])
def create_person():
    user = require_admin()
    data = request.get_json() or {}
    pin = data.get("pin", "")
    ok, err, code = validate_admin_pin(user, pin, "person_created", request.remote_addr or "127.0.0.1")
    if not ok:
        return jsonify({"detail": err or "Admin PIN required"}), code

    name = data.get("name", "").strip()
    if not name:
        return jsonify({"detail": "Name is required"}), 400

    category = data.get("category", "Tenant")
    block = data.get("block")
    flat_number = data.get("flat_number")
    phone = data.get("phone")
    email = data.get("email")
    consent = bool(data.get("consent", False))
    expiry_date = data.get("expiry_date")
    notes = data.get("notes", "")

    if category not in ("Owner", "Tenant", "Family Member", "Staff", "Visitor"):
        return jsonify({"detail": "Unsupported person category"}), 400
    if category == "Visitor" and not expiry_date:
        return jsonify({"detail": "Visitor expiry date is required"}), 400

    now = datetime.now(timezone.utc).isoformat()
    flat_id = _ensure_flat(block, flat_number)
    try:
        result = execute_query("""
            INSERT INTO persons(name, category, block, flat_number, phone, email, profile_photo, status, notes,
              consent, consent_timestamp, consent_recorded_by, created_by, created_at, updated_at, expiry_date, enrollment_status)
            VALUES(?, ?, ?, ?, ?, ?, NULL, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
        """, (name, category, block, flat_number, phone, email,
              "active" if consent else "pending enrollment", notes,
              1 if consent else 0, now if consent else "",
              user["id"] if consent else None, user["id"], now, now, expiry_date, "pending_enrollment"))
    except Exception as exc:
        return jsonify({"detail": "A person with this name may already exist"}), 409

    pid = result["lastrowid"]
    if consent:
        execute_query("INSERT INTO consents(person_id, timestamp, recorded_by) VALUES(?, ?, ?)", (pid, now, user["id"]))
    if category == "Visitor":
        execute_query("INSERT INTO visitors(person_id, valid_from, valid_to, created_by) VALUES(?, ?, ?, ?)",
                      (pid, now, expiry_date, user["id"]))
    _ensure_flat(block, flat_number, pid if category in ("Owner", "Tenant") else None)
    log_audit(user["username"], "person_created", f"Created {category} '{name}' (flat {block or ''}/{flat_number or ''})", user["id"])
    return jsonify({"success": True, "person": _person_json(pid), "flat_id": flat_id})


@api_bp.route("/persons/<int:person_id>", methods=["GET"])
def get_person(person_id: int):
    user = get_current_user()
    person = _person_json(person_id)
    if not person:
        return jsonify({"detail": "Person not found"}), 404
    if user and user.get("role") == "resident":
        contact = fetch_one("SELECT block, flat_number FROM persons WHERE id=?", (user.get("person_id"),)) if user.get("person_id") else None
        if not contact or (contact["block"], contact["flat_number"]) != (person["block"], person["flat_number"]):
            return jsonify({"detail": "Residents can only view people in their flat"}), 403

    samples = fetch_all("SELECT id, person_id, created_at, quality_score, source FROM face_samples WHERE person_id=?", (person_id,))
    history = fetch_all("SELECT id, type, camera_id, confidence, timestamp, status, details FROM events WHERE person_id=? ORDER BY timestamp DESC LIMIT 50", (person_id,))
    rules = fetch_all("SELECT * FROM access_rules WHERE person_id=?", (person_id,))
    for rule in rules:
        try:
            rule["allowed_days"] = json.loads(rule.pop("allowed_days_json"))
        except Exception:
            rule["allowed_days"] = [0, 1, 2, 3, 4, 5, 6]
    return jsonify({"person": person, "samples": samples, "history": history, "access_rules": rules})


@api_bp.route("/persons/<int:person_id>", methods=["PUT"])
def update_person(person_id: int):
    user = require_admin()
    data = request.get_json() or {}
    pin = data.get("pin", "")
    ok, err, code = validate_admin_pin(user, pin, "person_updated", request.remote_addr or "127.0.0.1")
    if not ok:
        return jsonify({"detail": err or "Admin PIN required"}), code

    person = fetch_one("SELECT * FROM persons WHERE id=?", (person_id,))
    if not person:
        return jsonify({"detail": "Person not found"}), 404

    allowed_fields = ["name", "category", "block", "flat_number", "phone", "email", "profile_photo", "status", "notes", "expiry_date"]
    updates = {}
    for f in allowed_fields:
        if f in data:
            updates[f] = data[f]

    if updates.get("category") == "Visitor" and not updates.get("expiry_date", person.get("expiry_date")):
        return jsonify({"detail": "Visitor expiry date is required"}), 400
    if updates.get("status") == "active" and not person["consent"]:
        return jsonify({"detail": "Consent must be recorded before activating a person"}), 400

    if "block" in updates or "flat_number" in updates:
        b = updates.get("block", person["block"])
        f_num = updates.get("flat_number", person["flat_number"])
        _ensure_flat(b, f_num)

    if updates:
        updates["updated_at"] = datetime.now(timezone.utc).isoformat()
        set_sql = ",".join(f"{k}=?" for k in updates)
        execute_query(f"UPDATE persons SET {set_sql} WHERE id=?", tuple(updates.values()) + (person_id,))

    log_audit(user["username"], "person_updated", f"Updated person #{person_id}", user["id"])
    return jsonify({"success": True, "person": _person_json(person_id)})


@api_bp.route("/persons/<int:person_id>/block", methods=["POST"])
def block_person(person_id: int):
    user = require_admin()
    data = request.get_json() or {}
    pin = data.get("pin", "")
    ok, err, code = validate_admin_pin(user, pin, "person_blocked", request.remote_addr or "127.0.0.1")
    if not ok:
        return jsonify({"detail": err or "Admin PIN required"}), code

    execute_query("UPDATE persons SET status = 'blocked', updated_at = ? WHERE id = ?",
                  (datetime.now(timezone.utc).isoformat(), person_id))
    log_audit(user["username"], "person_blocked", f"Blocked person #{person_id}", user["id"])
    return jsonify({"status": "blocked", "person_id": person_id})


@api_bp.route("/persons/<int:person_id>/unblock", methods=["POST"])
def unblock_person(person_id: int):
    user = require_admin()
    execute_query("UPDATE persons SET status = 'active', updated_at = ? WHERE id = ?",
                  (datetime.now(timezone.utc).isoformat(), person_id))
    log_audit(user["username"], "person_unblocked", f"Unblocked person #{person_id}", user["id"])
    return jsonify({"status": "active", "person_id": person_id})


@api_bp.route("/persons/<int:person_id>", methods=["DELETE"])
def delete_person(person_id: int):
    user = require_admin()
    pin = request.args.get("pin") or (request.get_json() or {}).get("pin", "")
    ok, err, code = validate_admin_pin(user, pin, "person_deleted", request.remote_addr or "127.0.0.1")
    if not ok:
        return jsonify({"detail": err or "Admin PIN required"}), code

    person = fetch_one("SELECT * FROM persons WHERE id=?", (person_id,))
    if not person:
        return jsonify({"detail": "Person not found"}), 404

    samples = fetch_all("SELECT image_path FROM face_samples WHERE person_id=?", (person_id,))
    for sample in samples:
        path = os.path.abspath(sample["image_path"])
        if os.path.commonpath([os.path.abspath(SAMPLES_DIR), path]) == os.path.abspath(SAMPLES_DIR):
            try:
                os.remove(path)
            except FileNotFoundError:
                pass

    execute_query("DELETE FROM face_samples WHERE person_id = ?", (person_id,))
    execute_query("DELETE FROM visitors WHERE person_id = ?", (person_id,))
    execute_query("DELETE FROM consents WHERE person_id = ?", (person_id,))
    execute_query("DELETE FROM access_rules WHERE person_id = ?", (person_id,))
    execute_query("DELETE FROM persons WHERE id = ?", (person_id,))

    log_audit(user["username"], "person_deleted", f"Deleted person '{person['name']}' and {len(samples)} samples", user["id"])
    pipe = get_pipeline()
    if pipe:
        try:
            pipe.recognizer.exclude_person(person_id)
            _schedule_retraining(pipe, user["id"], "person_deleted")
        except Exception:
            pass

    return jsonify({"status": "deleted", "person_id": person_id, "name": person["name"]})


@api_bp.route("/persons/<int:person_id>/resident-login", methods=["POST"])
def create_resident_login(person_id: int):
    user = require_admin()
    data = request.get_json() or {}
    pin = data.get("pin", "")
    ok, err, code = validate_admin_pin(user, pin, "resident_login_created", request.remote_addr or "127.0.0.1")
    if not ok:
        return jsonify({"detail": err or "Admin PIN required"}), code

    person = fetch_one("SELECT * FROM persons WHERE id=?", (person_id,))
    if not person:
        return jsonify({"detail": "Person not found"}), 404
    if person["category"] not in ("Owner", "Tenant") or not person["block"] or not person["flat_number"]:
        return jsonify({"detail": "Resident logins can only be linked to an Owner or Tenant in a flat"}), 400

    username = data.get("username", "").strip()
    password = data.get("password", "").strip()
    if len(username) < 3 or len(password) < 6:
        return jsonify({"detail": "Username must be >= 3 chars and password >= 6 chars"}), 400

    if fetch_one("SELECT id FROM users WHERE username=?", (username,)):
        return jsonify({"detail": "Username is already taken"}), 409

    now = datetime.now(timezone.utc).isoformat()
    result = execute_query("""
        INSERT INTO users(username, password_hash, role, person_id, must_change_password, failed_attempts, created_at)
        VALUES(?, ?, 'resident', ?, 0, 0, ?)
    """, (username, hash_secret(password), person_id, now))
    log_audit(user["username"], "resident_login_created", f"Created resident user for flat {person['block']}/{person['flat_number']}", user["id"])
    return jsonify({"success": True, "user_id": result["lastrowid"], "username": username, "flat": f"{person['block']}/{person['flat_number']}"})


@api_bp.route("/persons/promote", methods=["POST"])
def promote_unknown_to_known():
    user = require_admin()
    data = request.get_json() or {}
    pin = data.get("pin", "")
    ok, err, code = validate_admin_pin(user, pin, "unknown_snapshot_promoted", request.remote_addr or "127.0.0.1")
    if not ok:
        return jsonify({"detail": err or "Admin PIN required"}), code

    if not data.get("consent"):
        return jsonify({"detail": "Consent is strictly required to enroll a person"}), 400

    name = data.get("name", "").strip()
    snapshot_path = data.get("snapshot_path", "")
    if not name or not snapshot_path:
        return jsonify({"detail": "Name and snapshot_path required"}), 400

    raw_path = snapshot_path.removeprefix("/static/snapshots/")
    full_snapshot = (SNAPSHOTS_DIR / raw_path).resolve()
    if SNAPSHOTS_DIR.resolve() not in full_snapshot.parents or not full_snapshot.is_file():
        return jsonify({"detail": "Unknown-person snapshot not found"}), 404

    now = datetime.now(timezone.utc).isoformat()
    category = data.get("category", "Tenant")
    block = data.get("block")
    flat_num = data.get("flat_number")
    flat_id = _ensure_flat(block, flat_num)

    result = execute_query("""
        INSERT INTO persons(name, category, block, flat_number, consent, consent_timestamp, consent_recorded_by,
          created_by, created_at, updated_at, enrollment_status, status)
        VALUES(?, ?, ?, ?, 1, ?, ?, ?, ?, ?, 'pending_enrollment', 'active')
    """, (name, category, block, flat_num, now, user["id"], user["id"], now, now))
    person_id = result["lastrowid"]
    execute_query("INSERT INTO consents(person_id, timestamp, recorded_by, method) VALUES(?, ?, ?, 'unknown_snapshot')",
                  (person_id, now, user["id"]))

    person_dir = SAMPLES_DIR / f"person_{person_id}"
    person_dir.mkdir(parents=True, exist_ok=True)
    target = person_dir / "sample_001.jpg"
    shutil.copyfile(full_snapshot, target)
    execute_query("INSERT INTO face_samples(person_id, image_path, quality_score, source, created_at) VALUES(?, ?, 0, 'unknown_snapshot', ?)",
                  (person_id, str(target), now))
    _ensure_flat(block, flat_num, person_id if category in ("Owner", "Tenant") else None)
    log_audit(user["username"], "unknown_snapshot_promoted", f"Promoted snapshot to '{name}'", user["id"])

    pipe = get_pipeline()
    if pipe:
        _schedule_retraining(pipe, user["id"], "unknown_snapshot_promoted")

    return jsonify({
        "success": True, "person_id": person_id, "name": name, "flat_id": flat_id,
        "message": "Person added from snapshot; retraining scheduled"
    })


@api_bp.route("/persons/<int:person_id>/samples/upload", methods=["POST"])
def upload_person_samples(person_id: int):
    user = require_admin()
    pin = request.form.get("pin", "")
    ok, err, code = validate_admin_pin(user, pin, "samples_uploaded", request.remote_addr or "127.0.0.1")
    if not ok:
        return jsonify({"detail": err or "Admin PIN required"}), code

    consent = str(request.form.get("consent", "")).lower() in ("1", "true", "yes")
    if not consent:
        return jsonify({"detail": "Consent is required for biometric uploads"}), 400

    images = request.files.getlist("images")
    if not (5 <= len(images) <= 20):
        return jsonify({"detail": "Upload between 5 and 20 photos"}), 400

    person = fetch_one("SELECT * FROM persons WHERE id=?", (person_id,))
    if not person:
        return jsonify({"detail": "Person not found"}), 404

    pipe = get_pipeline()
    detector = pipe.detector if pipe else None
    if detector is None:
        from app.vision.detector import CascadeDetector
        detector = CascadeDetector()

    reports = []
    accepted = 0
    person_dir = SAMPLES_DIR / f"person_{person_id}"
    person_dir.mkdir(parents=True, exist_ok=True)
    prior_hashes = {row["image_hash"] for row in fetch_all("SELECT image_hash FROM face_samples WHERE person_id=? AND image_hash IS NOT NULL", (person_id,))}

    for image in images:
        raw = image.read()
        arr = np.frombuffer(raw, dtype=np.uint8)
        decoded = cv2.imdecode(arr, cv2.IMREAD_COLOR)
        if decoded is None:
            reports.append({"filename": image.filename, "accepted": False, "reason": "Could not decode image"})
            continue
        quality = assess_enrollment_frame(decoded, detector, prior_hashes=prior_hashes, require_liveness=False)
        if quality["accepted"]:
            accepted += 1
            name = f"upload_{datetime.now(timezone.utc).strftime('%Y%m%d%H%M%S%f')}_{accepted}.jpg"
            target = person_dir / name
            cv2.imwrite(str(target), quality["processed"])
            execute_query("INSERT INTO face_samples(person_id, image_path, quality_score, image_hash, source, created_at) VALUES(?, ?, ?, ?, 'upload', ?)",
                          (person_id, str(target), quality["quality_score"], quality["image_hash"], datetime.now(timezone.utc).isoformat()))
            prior_hashes.add(quality["image_hash"])
        reports.append({"filename": image.filename, "accepted": quality["accepted"], "reason": quality.get("reason", ""), "quality_score": quality.get("quality_score")})

    if accepted:
        now = datetime.now(timezone.utc).isoformat()
        execute_query("UPDATE persons SET consent=1, consent_timestamp=?, consent_recorded_by=?, status='active', enrollment_status='training', updated_at=? WHERE id=?",
                      (now, user["id"], now, person_id))
        execute_query("INSERT INTO consents(person_id, timestamp, recorded_by, method) VALUES(?, ?, ?, 'upload')",
                      (person_id, now, user["id"]))
        if pipe:
            _schedule_retraining(pipe, user["id"], "samples_uploaded")

    log_audit(user["username"], "samples_uploaded", f"Uploaded {len(images)} photos; accepted {accepted}", user["id"])
    return jsonify({"accepted_count": accepted, "rejected_count": len(images) - accepted, "results": reports})


@api_bp.route("/persons/samples/<int:sample_id>/image", methods=["GET"])
def get_sample_image(sample_id: int):
    user = get_current_user()
    if not user:
        abort(401, "Authentication required")

    sample = fetch_one("SELECT s.image_path, s.person_id, p.block, p.flat_number FROM face_samples s JOIN persons p ON p.id=s.person_id WHERE s.id=?", (sample_id,))
    if not sample:
        abort(404, "Sample not found")

    if user.get("role") == "resident":
        contact = fetch_one("SELECT block, flat_number FROM persons WHERE id=?", (user.get("person_id"),)) if user.get("person_id") else None
        if not contact or (contact["block"], contact["flat_number"]) != (sample["block"], sample["flat_number"]):
            abort(403, "Residents can only view biometric samples for their flat")

    path = os.path.abspath(sample["image_path"])
    root = os.path.abspath(SAMPLES_DIR)
    if os.path.commonpath([root, path]) != root or not os.path.isfile(path):
        abort(404, "Sample image file not found")

    return send_file(path, mimetype="image/jpeg")


@api_bp.route("/persons/import", methods=["POST"])
def import_persons_csv():
    user = require_admin()
    pin = request.form.get("pin", "")
    ok, err, code = validate_admin_pin(user, pin, "people_csv_imported", request.remote_addr or "127.0.0.1")
    if not ok:
        return jsonify({"detail": err or "Admin PIN required"}), code

    file = request.files.get("file")
    if not file:
        return jsonify({"detail": "CSV file required"}), 400

    dry_run = str(request.form.get("dry_run", "true")).lower() in ("1", "true")
    try:
        text = file.read().decode("utf-8-sig")
        reader = csv.DictReader(io.StringIO(text))
    except Exception:
        return jsonify({"detail": "CSV must be UTF-8 encoded"}), 400

    required = {"name", "category", "block", "flat"}
    if not reader.fieldnames or not required.issubset({h.strip().lower() for h in reader.fieldnames}):
        return jsonify({"detail": "CSV headers must include name, category, block and flat"}), 400

    normalized = [{(k or "").strip().lower(): (v or "").strip() for k, v in row.items()} for row in reader]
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
                res = execute_query("""
                    INSERT INTO persons(name, category, block, flat_number, phone, email, status, consent,
                      consent_timestamp, created_by, created_at, updated_at, expiry_date, enrollment_status)
                    VALUES(?, ?, ?, ?, ?, ?, 'pending enrollment', 0, '', ?, ?, ?, ?, 'pending_enrollment')
                """, (row["name"], row["category"].title(), row["block"], row["flat"], row.get("phone"), row.get("email"), user["id"], now, now, row.get("expiry_date")))
                pid = res["lastrowid"]
                _ensure_flat(row["block"], row["flat"], pid if row["category"].casefold() in ("owner", "tenant") else None)
                if row["category"].casefold() == "visitor":
                    execute_query("INSERT INTO visitors(person_id, valid_from, valid_to, created_by) VALUES(?, ?, ?, ?)",
                                  (pid, now, row["expiry_date"], user["id"]))
                imported += 1
            except Exception:
                pass
        log_audit(user["username"], "people_csv_imported", f"Imported {imported} pending people", user["id"])

    return jsonify({"dry_run": dry_run, "valid_rows": len(valid), "imported": imported, "preview": preview})


# ==================== FLATS ====================
@api_bp.route("/flats", methods=["GET"])
def list_flats():
    user = get_current_user()
    block = request.args.get("block")
    if user and user.get("role") == "resident":
        contact = fetch_one("SELECT block, flat_number FROM persons WHERE id=?", (user.get("person_id"),)) if user.get("person_id") else None
        if not contact:
            abort(403, "Resident account is not linked to a flat")
        block = contact["block"]

    rows = fetch_all("""
        SELECT f.*, COUNT(p.id) AS member_count, pc.name AS primary_contact_name
        FROM flats f LEFT JOIN persons p ON p.block=f.block AND p.flat_number=f.number
        LEFT JOIN persons pc ON pc.id=f.primary_contact_id
        WHERE (? IS NULL OR f.block=?) GROUP BY f.id ORDER BY f.block, f.number
    """, (block, block))
    return jsonify({"flats": rows})


@api_bp.route("/flats", methods=["POST"])
def create_flat():
    user = require_admin()
    data = request.get_json() or {}
    pin = data.get("pin", "")
    ok, err, code = validate_admin_pin(user, pin, "flat_created", request.remote_addr or "127.0.0.1")
    if not ok:
        return jsonify({"detail": err or "Admin PIN required"}), code

    block = data.get("block", "").strip()
    number = data.get("number", "").strip()
    primary = data.get("primary_contact_id")
    if not block or not number:
        return jsonify({"detail": "Block and flat number required"}), 400

    now = datetime.now(timezone.utc).isoformat()
    try:
        res = execute_query("INSERT INTO flats(block, number, primary_contact_id, created_at) VALUES(?, ?, ?, ?)",
                            (block, number, primary, now))
    except Exception:
        return jsonify({"detail": "This block and flat already exist"}), 409

    log_audit(user["username"], "flat_created", f"Created flat {block}/{number}", user["id"])
    return jsonify({"success": True, "flat_id": res["lastrowid"]})


@api_bp.route("/flats/<int:flat_id>/members", methods=["GET"])
def get_flat_members(flat_id: int):
    flat = fetch_one("SELECT * FROM flats WHERE id=?", (flat_id,))
    if not flat:
        return jsonify({"detail": "Flat not found"}), 404
    members = fetch_all("SELECT id, name, category, status, phone, email FROM persons WHERE block=? AND flat_number=? ORDER BY name",
                        (flat["block"], flat["number"]))
    return jsonify({"flat": flat, "members": members})


@api_bp.route("/flats/<int:flat_id>", methods=["PUT"])
def update_flat(flat_id: int):
    user = require_admin()
    data = request.get_json() or {}
    pin = data.get("pin", "")
    ok, err, code = validate_admin_pin(user, pin, "flat_updated", request.remote_addr or "127.0.0.1")
    if not ok:
        return jsonify({"detail": err or "Admin PIN required"}), code

    old = fetch_one("SELECT * FROM flats WHERE id=?", (flat_id,))
    if not old:
        return jsonify({"detail": "Flat not found"}), 404

    block = data.get("block", old["block"]).strip()
    number = data.get("number", old["number"]).strip()
    primary = data.get("primary_contact_id", old["primary_contact_id"])

    execute_query("UPDATE flats SET block=?, number=?, primary_contact_id=? WHERE id=?",
                  (block, number, primary, flat_id))
    execute_query("UPDATE persons SET block=?, flat_number=?, updated_at=? WHERE block=? AND flat_number=?",
                  (block, number, datetime.now(timezone.utc).isoformat(), old["block"], old["number"]))
    log_audit(user["username"], "flat_updated", f"Updated flat {old['block']}/{old['number']}", user["id"])
    return jsonify({"success": True, "flat_id": flat_id})


@api_bp.route("/flats/<int:flat_id>", methods=["DELETE"])
def delete_flat(flat_id: int):
    user = require_admin()
    pin = request.args.get("pin") or (request.get_json() or {}).get("pin", "")
    ok, err, code = validate_admin_pin(user, pin, "flat_deleted", request.remote_addr or "127.0.0.1")
    if not ok:
        return jsonify({"detail": err or "Admin PIN required"}), code

    flat = fetch_one("SELECT * FROM flats WHERE id=?", (flat_id,))
    if not flat:
        return jsonify({"detail": "Flat not found"}), 404
    members = fetch_one("SELECT COUNT(*) AS n FROM persons WHERE block=? AND flat_number=?", (flat["block"], flat["number"]))["n"]
    if members:
        return jsonify({"detail": "Move or remove this flat's members before deleting it"}), 409

    execute_query("DELETE FROM flats WHERE id=?", (flat_id,))
    log_audit(user["username"], "flat_deleted", f"Deleted flat {flat['block']}/{flat['number']}", user["id"])
    return jsonify({"success": True})


# ==================== VISITORS ====================
@api_bp.route("/visitors", methods=["GET"])
def list_visitors():
    state = request.args.get("state", "all")
    now = datetime.now(timezone.utc).isoformat()
    where = ""
    params = []
    if state == "active":
        where = "AND v.revoked_at IS NULL AND v.valid_from<=? AND v.valid_to>? AND p.status='active'"
        params = [now, now]
    elif state == "expired":
        where = "AND (v.revoked_at IS NOT NULL OR v.valid_to<=? OR p.status='expired')"
        params = [now]

    visitors = fetch_all(f"""
        SELECT v.*, p.name, p.block, p.flat_number, p.phone, p.email, p.status, p.enrollment_status
        FROM visitors v JOIN persons p ON p.id=v.person_id WHERE 1=1 {where}
        ORDER BY v.valid_to DESC
    """, tuple(params))
    return jsonify({"visitors": visitors})


@api_bp.route("/visitors", methods=["POST"])
def create_visitor():
    user = require_admin()
    data = request.get_json() or {}
    pin = data.get("pin", "")
    ok, err, code = validate_admin_pin(user, pin, "visitor_preapproved", request.remote_addr or "127.0.0.1")
    if not ok:
        return jsonify({"detail": err or "Admin PIN required"}), code

    if not data.get("consent"):
        return jsonify({"detail": "Visitor biometric enrollment requires explicit consent"}), 400

    name = data.get("name", "").strip()
    block = data.get("block", "").strip()
    flat_number = data.get("flat_number", "").strip()
    valid_from = data.get("valid_from", "")
    valid_to = data.get("valid_to", "")

    try:
        start, end = _parse_dt(valid_from), _parse_dt(valid_to)
    except Exception:
        return jsonify({"detail": "Validity window must use ISO date/time"}), 400
    if end <= start:
        return jsonify({"detail": "Visitor end time must be after start time"}), 400

    now = datetime.now(timezone.utc).isoformat()
    existing_p = fetch_one("SELECT id FROM persons WHERE lower(name) = lower(?)", (name,))
    if existing_p:
        person_id = existing_p["id"]
        execute_query("""
            UPDATE persons SET category='Visitor', block=?, flat_number=?, phone=?, email=?,
              status=?, consent=1, consent_timestamp=?, consent_recorded_by=?, expiry_date=?, updated_at=?
            WHERE id=?
        """, (block, flat_number, data.get("phone"), data.get("email"),
              "active" if start <= datetime.now(timezone.utc) < end else "inactive",
              now, user["id"], end.isoformat(), now, person_id))
    else:
        res = execute_query("""
            INSERT INTO persons(name, category, block, flat_number, phone, email, status, consent, consent_timestamp,
              consent_recorded_by, created_by, created_at, updated_at, expiry_date, enrollment_status)
            VALUES(?, 'Visitor', ?, ?, ?, ?, ?, 1, ?, ?, ?, ?, ?, ?, 'pending_enrollment')
        """, (name, block, flat_number, data.get("phone"), data.get("email"),
              "active" if start <= datetime.now(timezone.utc) < end else "inactive",
              now, user["id"], user["id"], now, now, end.isoformat()))
        person_id = res["lastrowid"]

    execute_query("INSERT INTO consents(person_id, timestamp, recorded_by, method) VALUES(?, ?, ?, 'visitor_preapproval')",
                  (person_id, now, user["id"]))

    v_exist = fetch_one("SELECT id FROM visitors WHERE person_id=?", (person_id,))
    if v_exist:
        execute_query("UPDATE visitors SET valid_from=?, valid_to=?, revoked_at=NULL WHERE id=?",
                      (start.isoformat(), end.isoformat(), v_exist["id"]))
        visitor_id = v_exist["id"]
    else:
        v_res = execute_query("INSERT INTO visitors(person_id, valid_from, valid_to, created_by) VALUES(?, ?, ?, ?)",
                              (person_id, start.isoformat(), end.isoformat(), user["id"]))
        visitor_id = v_res["lastrowid"]

    _ensure_flat(block, flat_number)
    log_audit(user["username"], "visitor_preapproved", f"Pre-approved visitor '{name}' for {block}/{flat_number} until {end.isoformat()}", user["id"])
    return jsonify({
        "success": True, "person_id": person_id,
        "visitor_id": visitor_id,
        "status": "pending_enrollment"
    })


@api_bp.route("/visitors/<int:visitor_id>", methods=["PUT"])
def extend_visitor(visitor_id: int):
    user = require_admin()
    data = request.get_json() or {}
    pin = data.get("pin", "")
    ok, err, code = validate_admin_pin(user, pin, "visitor_window_updated", request.remote_addr or "127.0.0.1")
    if not ok:
        return jsonify({"detail": err or "Admin PIN required"}), code

    visitor = fetch_one("SELECT * FROM visitors WHERE id=?", (visitor_id,))
    if not visitor:
        return jsonify({"detail": "Visitor not found"}), 404

    start_val = data.get("valid_from") or visitor["valid_from"]
    try:
        start, end = _parse_dt(start_val), _parse_dt(data["valid_to"])
    except Exception:
        return jsonify({"detail": "Validity window must use ISO date/time"}), 400
    if end <= start:
        return jsonify({"detail": "Visitor end time must be after start time"}), 400

    now = datetime.now(timezone.utc).isoformat()
    execute_query("UPDATE visitors SET valid_from=?, valid_to=?, revoked_at=NULL WHERE id=?",
                  (start.isoformat(), end.isoformat(), visitor_id))
    execute_query("UPDATE persons SET expiry_date=?, status=?, updated_at=? WHERE id=?",
                  (end.isoformat(), "active" if start <= datetime.now(timezone.utc) < end else "inactive", now, visitor["person_id"]))
    log_audit(user["username"], "visitor_window_updated", f"Extended visitor #{visitor_id} through {end.isoformat()}", user["id"])
    return jsonify({"success": True, "visitor_id": visitor_id, "valid_to": end.isoformat()})


@api_bp.route("/visitors/<int:visitor_id>", methods=["DELETE"])
def revoke_visitor(visitor_id: int):
    user = require_admin()
    pin = request.args.get("pin") or (request.get_json() or {}).get("pin", "")
    ok, err, code = validate_admin_pin(user, pin, "visitor_revoked", request.remote_addr or "127.0.0.1")
    if not ok:
        return jsonify({"detail": err or "Admin PIN required"}), code

    visitor = fetch_one("SELECT * FROM visitors WHERE id=?", (visitor_id,))
    if not visitor:
        return jsonify({"detail": "Visitor not found"}), 404

    now = datetime.now(timezone.utc).isoformat()
    execute_query("UPDATE visitors SET revoked_at=? WHERE id=?", (now, visitor_id))
    execute_query("UPDATE persons SET status='inactive', updated_at=? WHERE id=?", (now, visitor["person_id"]))

    samples = fetch_all("SELECT image_path FROM face_samples WHERE person_id=?", (visitor["person_id"],))
    for s in samples:
        path = os.path.abspath(s["image_path"])
        if os.path.commonpath([os.path.abspath(SAMPLES_DIR), path]) == os.path.abspath(SAMPLES_DIR):
            try:
                os.remove(path)
            except FileNotFoundError:
                pass
    execute_query("DELETE FROM face_samples WHERE person_id=?", (visitor["person_id"],))

    pipe = get_pipeline()
    if pipe:
        _schedule_retraining(pipe, user["id"], "visitor_revoked")

    log_audit(user["username"], "visitor_revoked", f"Revoked visitor #{visitor_id}; biometric samples removed", user["id"])
    return jsonify({"success": True, "retraining_scheduled": bool(pipe)})


# ==================== ACCESS RULES ====================
@api_bp.route("/persons/<int:person_id>/access-rules", methods=["GET"])
def list_access_rules(person_id: int):
    if not fetch_one("SELECT id FROM persons WHERE id=?", (person_id,)):
        return jsonify({"detail": "Person not found"}), 404
    rules = fetch_all("SELECT * FROM access_rules WHERE person_id=? ORDER BY id", (person_id,))
    for rule in rules:
        try:
            rule["allowed_days"] = json.loads(rule.pop("allowed_days_json"))
        except Exception:
            rule["allowed_days"] = [0, 1, 2, 3, 4, 5, 6]
    return jsonify({"rules": rules})


@api_bp.route("/persons/<int:person_id>/access-rules", methods=["POST"])
def create_access_rule(person_id: int):
    user = require_admin()
    data = request.get_json() or {}
    pin = data.get("pin", "")
    ok, err, code = validate_admin_pin(user, pin, "person_access_rule_added", request.remote_addr or "127.0.0.1")
    if not ok:
        return jsonify({"detail": err or "Admin PIN required"}), code

    if not fetch_one("SELECT id FROM persons WHERE id=?", (person_id,)):
        return jsonify({"detail": "Person not found"}), 404

    days = data.get("allowed_days", list(range(7)))
    start_t = data.get("start_time", "00:00")
    end_t = data.get("end_time", "23:59")
    if any(d not in range(7) for d in days):
        return jsonify({"detail": "allowed_days values must be 0 (Monday) through 6 (Sunday)"}), 400
    if not TIME_RE.fullmatch(start_t) or not TIME_RE.fullmatch(end_t):
        return jsonify({"detail": "Allowed time must use HH:MM 24-hour format"}), 400

    cam_id = data.get("camera_id")
    zone_id = data.get("zone_id")
    if cam_id and not fetch_one("SELECT id FROM cameras WHERE id=?", (cam_id,)):
        return jsonify({"detail": "Camera not found"}), 404
    if zone_id and not fetch_one("SELECT id FROM zones WHERE id=?", (zone_id,)):
        return jsonify({"detail": "Detection zone not found"}), 404

    res = execute_query("""
        INSERT INTO access_rules(person_id, camera_id, zone_id, allowed_days_json, start_time, end_time, created_at)
        VALUES(?, ?, ?, ?, ?, ?, ?)
    """, (person_id, cam_id, zone_id, json.dumps(sorted(set(days))), start_t, end_t, datetime.now(timezone.utc).isoformat()))
    log_audit(user["username"], "person_access_rule_added", f"Added access rule #{res['lastrowid']} for person #{person_id}", user["id"])
    return jsonify({"success": True, "rule_id": res["lastrowid"]})


@api_bp.route("/persons/<int:person_id>/access-rules/<int:rule_id>", methods=["DELETE"])
def delete_access_rule(person_id: int, rule_id: int):
    user = require_admin()
    pin = request.args.get("pin") or (request.get_json() or {}).get("pin", "")
    ok, err, code = validate_admin_pin(user, pin, "person_access_rule_removed", request.remote_addr or "127.0.0.1")
    if not ok:
        return jsonify({"detail": err or "Admin PIN required"}), code

    res = execute_query("DELETE FROM access_rules WHERE id=? AND person_id=?", (rule_id, person_id))
    if res["rowcount"] == 0:
        return jsonify({"detail": "Access rule not found"}), 404
    log_audit(user["username"], "person_access_rule_removed", f"Removed access rule #{rule_id}", user["id"])
    return jsonify({"success": True})


# ==================== BIOMETRIC ENROLLMENT ====================
@api_bp.route("/enrollment/start", methods=["POST"])
def start_enrollment():
    user = require_admin()
    data = request.get_json() or {}
    pin = data.get("pin", "")
    ok, err, code = validate_admin_pin(user, pin, "enrollment_started", request.remote_addr or "127.0.0.1")
    if not ok:
        return jsonify({"detail": err or "Admin PIN required"}), code

    if not data.get("consent"):
        return jsonify({"detail": "Consent is mandatory to enroll biometric data"}), 400

    name = data.get("name", "").strip()
    if not name:
        return jsonify({"detail": "Name is required"}), 400

    category = data.get("category", "Tenant")
    block = data.get("block")
    flat_number = data.get("flat_number")
    phone = data.get("phone")
    email = data.get("email")
    expiry_date = data.get("expiry_date")
    person_id = data.get("person_id")
    duplicate_confirmed = bool(data.get("duplicate_confirmed", False))

    if category not in ("Owner", "Tenant", "Family Member", "Staff", "Visitor"):
        return jsonify({"detail": "Unsupported person category"}), 400
    if category == "Visitor" and not expiry_date:
        return jsonify({"detail": "Visitor expiry date is required"}), 400

    now = datetime.now(timezone.utc).isoformat()
    person = fetch_one("SELECT * FROM persons WHERE id=?", (person_id,)) if person_id else fetch_one("SELECT * FROM persons WHERE name=?", (name,))
    if person and person_id is None:
        return jsonify({"detail": f"A person named {person['name']} already exists; confirm duplicate or re-enroll"}), 409

    if person:
        pid = person["id"]
        execute_query("""
            UPDATE persons SET category=?, block=?, flat_number=?, phone=?, email=?, consent=1,
              consent_timestamp=?, consent_recorded_by=?, expiry_date=?, status='active',
              enrollment_status='capturing', updated_at=? WHERE id=?
        """, (category, block, flat_number, phone, email, now, user["id"], expiry_date, now, pid))
    else:
        res = execute_query("""
            INSERT INTO persons(name, category, block, flat_number, phone, email, status, consent,
              consent_timestamp, consent_recorded_by, created_by, created_at, updated_at, expiry_date, enrollment_status)
            VALUES(?, ?, ?, ?, ?, ?, 'active', 1, ?, ?, ?, ?, ?, ?, 'capturing')
        """, (name, category, block, flat_number, phone, email, now, user["id"], user["id"], now, now, expiry_date))
        pid = res["lastrowid"]

    execute_query("INSERT INTO consents(person_id, timestamp, recorded_by, method) VALUES(?, ?, ?, 'live_capture')", (pid, now, user["id"]))
    person_dir = SAMPLES_DIR / f"person_{pid}"
    person_dir.mkdir(parents=True, exist_ok=True)

    session_id = uuid.uuid4().hex
    execute_query("INSERT INTO enrollment_sessions(id, person_id, created_by, started_at, target_samples, duplicate_confirmed) VALUES(?, ?, ?, ?, ?, ?)",
                  (session_id, pid, user["id"], now, TARGET_SAMPLES_COUNT, int(duplicate_confirmed)))
    _session_liveness[session_id] = LivenessDetector(history_len=15)
    log_audit(user["username"], "enrollment_started", f"Started biometric enrollment for person #{pid}", user["id"])
    return jsonify({
        "success": True, "session_id": session_id, "person_id": pid, "name": name,
        "target_samples": TARGET_SAMPLES_COUNT, "minimum_samples": MIN_SAMPLES_COUNT,
        "guidance": ["look straight", "turn slightly left", "turn slightly right", "look up", "look down", "move closer"]
    })


@api_bp.route("/enrollment/frame", methods=["POST"])
@api_bp.route("/enrollment/capture", methods=["POST"])
def capture_enrollment_frame():
    user = require_admin()
    data = request.get_json() or {}
    session_id = data.get("session_id")
    sess = fetch_one("SELECT * FROM enrollment_sessions WHERE id=? AND state='capturing'", (session_id,)) if session_id else None
    if not sess:
        return jsonify({"detail": "An active enrollment session is required"}), 400

    pid = sess["person_id"]
    if sess["created_by"] != user["id"]:
        return jsonify({"detail": "Enrollment session belongs to another administrator"}), 403

    person = fetch_one("SELECT * FROM persons WHERE id=?", (pid,))
    if not person or not person["consent"]:
        return jsonify({"detail": "Consented enrollment person not found"}), 404

    # Decode frame
    frame = None
    b64 = data.get("image_base64", "")
    if b64:
        try:
            raw = base64.b64decode(b64.split(",")[-1])
            frame = cv2.imdecode(np.frombuffer(raw, np.uint8), cv2.IMREAD_COLOR)
        except Exception:
            return jsonify({"detail": "Invalid image data"}), 400
    else:
        pipe = get_pipeline()
        camera = pipe.get_camera_stream() if pipe else None
        frame = camera.get_frame() if camera else None

    if frame is None:
        return jsonify({"accepted": False, "quality": "no_frame", "reason": "No frame received"}), 400

    pipe = get_pipeline()
    detector = pipe.detector if pipe else None
    if detector is None:
        from app.vision.detector import CascadeDetector
        detector = CascadeDetector()

    existing_hashes = {row["image_hash"] for row in fetch_all("SELECT image_hash FROM face_samples WHERE person_id=? AND image_hash IS NOT NULL", (pid,))}
    result = assess_enrollment_frame(frame, detector, prior_hashes=existing_hashes)

    if not result["accepted"]:
        execute_query("UPDATE enrollment_sessions SET last_quality=? WHERE id=?", (result["quality"], sess["id"]))
        return jsonify({
            "accepted": False, "quality": result["quality"], "reason": result["reason"],
            "sample_count": len(existing_hashes), "target_samples": TARGET_SAMPLES_COUNT
        })

    duplicate = _duplicate_match(pid, result["image_hash"])
    if duplicate and not sess["duplicate_confirmed"]:
        return jsonify({
            "accepted": False, "quality": "duplicate_candidate",
            "reason": f"This face may already be enrolled as {duplicate['name']}",
            "duplicate_person": duplicate, "requires_confirmation": True
        })

    # Liveness check
    liveness = _session_liveness.setdefault(sess["id"], LivenessDetector(history_len=15))
    gray = cv2.cvtColor(result["face_crop"], cv2.COLOR_BGR2GRAY)
    eyes = detector.detect_eyes(gray)
    is_live, live_conf, live_reason = liveness.check_liveness(sess["id"], gray, len(eyes))
    if live_reason == "Accumulating frames":
        return jsonify({"accepted": False, "quality": "liveness_check", "reason": "Liveness check: blink or move slightly while facing camera"})
    if not is_live:
        return jsonify({"accepted": False, "quality": "liveness_failed", "reason": f"Liveness check failed: {live_reason}"})

    now = datetime.now(timezone.utc).isoformat()
    existing_count = fetch_one("SELECT COUNT(*) AS n FROM face_samples WHERE person_id=?", (pid,))["n"]
    sample_path = SAMPLES_DIR / f"person_{pid}" / f"sample_{existing_count + 1:03d}.jpg"
    if result["processed"] is None or not cv2.imwrite(str(sample_path), result["processed"]):
        return jsonify({"detail": "Could not save accepted face sample"}), 500

    inserted = execute_query(
        "INSERT INTO face_samples(person_id, image_path, quality_score, image_hash, source, enrollment_session_id, created_at) VALUES(?, ?, ?, ?, 'live', ?, ?)",
        (pid, str(sample_path), result["quality_score"], result["image_hash"], sess["id"], now)
    )
    new_count = existing_count + 1
    progress = min(100, round(new_count / TARGET_SAMPLES_COUNT * 100))
    execute_query("UPDATE enrollment_sessions SET accepted_samples=?, last_quality='good' WHERE id=?", (new_count, sess["id"]))

    return jsonify({
        "accepted": True, "quality": "good", "quality_score": result["quality_score"],
        "sample_id": inserted["lastrowid"], "sample_count": new_count, "target_samples": TARGET_SAMPLES_COUNT,
        "progress_percent": progress, "liveness": "verified",
        "message": "Quality and liveness verified; sample accepted"
    })


@api_bp.route("/enrollment/confirm-duplicate", methods=["POST"])
def confirm_enrollment_duplicate():
    user = require_admin()
    data = request.get_json() or {}
    pin = data.get("pin", "")
    ok, err, code = validate_admin_pin(user, pin, "duplicate_face_confirmed", request.remote_addr or "127.0.0.1")
    if not ok:
        return jsonify({"detail": err or "Admin PIN required"}), code

    session_id = data.get("session_id")
    sess = fetch_one("SELECT * FROM enrollment_sessions WHERE id=? AND state='capturing'", (session_id,))
    if not sess:
        return jsonify({"detail": "Active enrollment session not found"}), 404
    if sess["created_by"] != user["id"]:
        return jsonify({"detail": "Enrollment session belongs to another administrator"}), 403

    execute_query("UPDATE enrollment_sessions SET duplicate_confirmed=1 WHERE id=?", (session_id,))
    return jsonify({"success": True, "message": "Possible duplicate confirmed by administrator"})


@api_bp.route("/enrollment/sample/<int:sample_id>", methods=["DELETE"])
def remove_enrollment_sample(sample_id: int):
    user = require_admin()
    pin = request.args.get("pin") or (request.get_json() or {}).get("pin", "")
    ok, err, code = validate_admin_pin(user, pin, "enrollment_sample_removed", request.remote_addr or "127.0.0.1")
    if not ok:
        return jsonify({"detail": err or "Admin PIN required"}), code

    sample = fetch_one("""
        SELECT s.*, es.id AS session_id, es.created_by
        FROM face_samples s LEFT JOIN enrollment_sessions es ON es.id=s.enrollment_session_id
        WHERE s.id=?
    """, (sample_id,))
    if not sample:
        return jsonify({"detail": "Sample not found"}), 404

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
        pipe = get_pipeline()
        if pipe:
            _schedule_retraining(pipe, user["id"], "face_sample_removed")
    return jsonify({"success": True, "sample_id": sample_id})


@api_bp.route("/enrollment/finish", methods=["POST"])
def finish_enrollment():
    user = require_admin()
    data = request.get_json() or {}
    pid = data.get("person_id")
    session_id = data.get("session_id")

    person = fetch_one("SELECT * FROM persons WHERE id=?", (pid,))
    if not person:
        return jsonify({"detail": "Person not found"}), 404
    if not person["consent"]:
        return jsonify({"detail": "Consent is required before training"}), 400

    sess = fetch_one("SELECT * FROM enrollment_sessions WHERE id=? AND person_id=? AND state='capturing'", (session_id, pid)) if session_id else None
    if sess and sess["created_by"] != user["id"]:
        return jsonify({"detail": "Enrollment session belongs to another administrator"}), 403

    sample_count = sess["accepted_samples"] if sess else fetch_one("SELECT COUNT(*) AS n FROM face_samples WHERE person_id=?", (pid,))["n"]
    if sample_count < MIN_SAMPLES_COUNT:
        return jsonify({"detail": f"At least {MIN_SAMPLES_COUNT} quality-accepted samples are required; got {sample_count}"}), 400

    if sess:
        execute_query("UPDATE enrollment_sessions SET state='training' WHERE id=?", (sess["id"],))
        _session_liveness.pop(sess["id"], None)
    execute_query("UPDATE persons SET enrollment_status='training', updated_at=? WHERE id=?",
                  (datetime.now(timezone.utc).isoformat(), pid))

    pipe = get_pipeline()
    if not pipe:
        return jsonify({"detail": "Vision pipeline is not running"}), 503

    old_version = getattr(pipe.recognizer, "model_version", 0)

    def _finish_bg():
        res = pipe.retrain_model()
        execute_query("UPDATE persons SET enrollment_status=?, updated_at=? WHERE id=?",
                      ("enrolled" if res.get("success") else "training_failed", datetime.now(timezone.utc).isoformat(), pid))
        if session_id:
            execute_query("UPDATE enrollment_sessions SET state=? WHERE id=?", ("active" if res.get("success") else "training_failed", session_id))
        log_audit("system", "enrollment_training_completed" if res.get("success") else "enrollment_training_failed",
                  f"Person #{pid}; model v{res.get('version')}" if res.get("success") else res.get("message", "Error"), user["id"])

    threading.Thread(target=_finish_bg, daemon=True).start()
    return jsonify({
        "success": True, "scheduled": True, "previous_version": old_version,
        "sample_count": sample_count, "message": "Samples accepted; model training scheduled in the background"
    })


@api_bp.route("/enrollment/cancel", methods=["POST"])
def cancel_enrollment():
    user = require_admin()
    data = request.get_json() or {}
    session_id = data.get("session_id")
    sess = fetch_one("SELECT * FROM enrollment_sessions WHERE id=?", (session_id,))
    if not sess:
        return jsonify({"success": True, "cancelled": False})

    if sess["created_by"] != user["id"]:
        return jsonify({"detail": "Enrollment session belongs to another administrator"}), 403

    samples = fetch_all("SELECT id, image_path FROM face_samples WHERE enrollment_session_id=?", (session_id,))
    for sample in samples:
        path = os.path.abspath(sample["image_path"])
        if os.path.commonpath([os.path.abspath(SAMPLES_DIR), path]) == os.path.abspath(SAMPLES_DIR):
            try:
                os.remove(path)
            except FileNotFoundError:
                pass

    execute_query("DELETE FROM face_samples WHERE enrollment_session_id=?", (session_id,))
    execute_query("UPDATE enrollment_sessions SET state='cancelled' WHERE id=?", (session_id,))
    remaining = fetch_one("SELECT COUNT(*) AS n FROM face_samples WHERE person_id=?", (sess["person_id"],))["n"]
    execute_query("UPDATE persons SET status=?, enrollment_status=?, updated_at=? WHERE id=?",
                  ("active" if remaining else "pending enrollment", "enrolled" if remaining else "pending_enrollment",
                   datetime.now(timezone.utc).isoformat(), sess["person_id"]))
    _session_liveness.pop(session_id, None)
    log_audit(user["username"], "enrollment_cancelled", f"Cancelled enrollment session for person #{sess['person_id']}", user["id"])
    return jsonify({"success": True, "cancelled": True, "person_id": sess["person_id"]})


# ==================== MODEL MANAGEMENT & TRAINING ====================
@api_bp.route("/models", methods=["GET"])
@api_bp.route("/training/history", methods=["GET"])
def list_models():
    rows = fetch_all("SELECT id, version, accuracy, validation_accuracy, people_count, sample_count, pca_components, path, created_at, status, failure_reason FROM models ORDER BY version DESC")
    return jsonify({"models": rows})


@api_bp.route("/training/status", methods=["GET"])
def get_training_status():
    pipe = get_pipeline()
    recognizer = getattr(pipe, "recognizer", None) if pipe else None
    job = fetch_one("SELECT * FROM training_jobs ORDER BY id DESC LIMIT 1")
    latest = fetch_one("SELECT * FROM models WHERE status='active' ORDER BY version DESC LIMIT 1")
    return jsonify({
        "is_trained": recognizer.is_trained if recognizer else False,
        "model_version": recognizer.model_version if recognizer else (latest["version"] if latest else 0),
        "accuracy": recognizer.accuracy if recognizer else (latest["accuracy"] if latest else 0.0),
        "validation_accuracy": recognizer.validation_accuracy if recognizer else (latest.get("validation_accuracy", latest["accuracy"]) if latest else 0.0),
        "enrolled_persons": len(recognizer.classes) if recognizer else 0,
        "pca_components": int(recognizer.pca.n_components_) if (recognizer and recognizer.pca) else 0,
        "job": job
    })


@api_bp.route("/models/retrain", methods=["POST"])
@api_bp.route("/training/retrain", methods=["POST"])
def retrain_model_endpoint():
    user = require_admin()
    pipe = get_pipeline()
    if not pipe:
        return jsonify({"detail": "Vision pipeline inactive"}), 503
    res = _schedule_retraining(pipe, user["id"] if user else 1, "manual_retrain")
    return jsonify(res)


@api_bp.route("/models/<int:version>/rollback", methods=["POST"])
def rollback_model_endpoint(version: int):
    user = require_admin()
    data = request.get_json() or {}
    pin = data.get("pin", "")
    ok, err, code = validate_admin_pin(user, pin, "model_rollback", request.remote_addr or "127.0.0.1")
    if not ok:
        return jsonify({"detail": err or "Admin PIN required"}), code

    target = fetch_one("SELECT * FROM models WHERE version=?", (version,))
    if not target or not os.path.isfile(target["path"]):
        return jsonify({"detail": "Model version is not available"}), 404

    classes = json.loads(target["classes_json"] or "{}")
    person_ids = {str(pid) for pid in classes.keys() if str(pid) != "-1"}
    if person_ids:
        placeholders = ",".join("?" for _ in person_ids)
        active = {str(row["id"]) for row in fetch_all(
            f"SELECT id FROM persons WHERE consent=1 AND status='active' AND id IN ({placeholders})", tuple(int(pid) for pid in person_ids))}
        if active != person_ids:
            return jsonify({"detail": "This model contains people who are no longer active; rollback would restore deleted or blocked identities"}), 409

    pipe = get_pipeline()
    if not pipe:
        return jsonify({"detail": "Vision pipeline inactive"}), 503

    candidate = SafeWatchFaceRecognizer(
        confidence_threshold=pipe.recognizer.confidence_threshold,
        pca_distance_threshold=pipe.recognizer.pca_distance_threshold)
    if not candidate.load(target["path"]):
        return jsonify({"detail": "Could not load model file"}), 500

    minimum = float((pipe._get_settings_dict().get("minimum_model_validation_accuracy") or "0") or 0)
    if candidate.validation_accuracy < minimum:
        return jsonify({"detail": "This model is below the configured minimum validation accuracy"}), 409

    execute_query("UPDATE models SET status='archived' WHERE status='active'")
    execute_query("UPDATE models SET status='active' WHERE version=?", (version,))
    with pipe.lock:
        pipe.recognizer = candidate
    log_audit(user["username"], "model_rollback", f"Activated model v{version}", user["id"])
    return jsonify({"success": True, "active_version": version})


# ==================== SURVEILLANCE ACTIVITY CALENDAR ====================
@api_bp.route("/calendar/month", methods=["GET"])
def get_calendar_month():
    now = datetime.now(timezone.utc)
    year = request.args.get("year", now.year, type=int)
    month = request.args.get("month", now.month, type=int)
    month_prefix = f"{year:04d}-{month:02d}"
    camera_hours = get_camera_hours_by_day(year, month)

    track_rows = fetch_all("""
        SELECT date,
               COUNT(*) AS total_detections,
               SUM(CASE WHEN is_known = 1 THEN 1 ELSE 0 END) AS residents_count,
               SUM(CASE WHEN is_known = 0 THEN 1 ELSE 0 END) AS visitors_count,
               COUNT(DISTINCT hour) AS hours_active_count
        FROM track_sessions
        WHERE date LIKE ? || '%'
        GROUP BY date
    """, (month_prefix,))

    alert_rows = fetch_all("""
        SELECT substr(e.timestamp, 1, 10) AS alert_date,
               COUNT(*) AS alerts_count
        FROM alerts a
        JOIN events e ON a.event_id = e.id
        WHERE substr(e.timestamp, 1, 7) = ?
        GROUP BY alert_date
    """, (month_prefix,))

    alerts_by_date = {r["alert_date"]: r["alerts_count"] for r in alert_rows}

    days_data = {}
    for r in track_rows:
        d = r["date"]
        days_data[d] = {
            "date": d,
            "total_detections": int(r["total_detections"] or 0),
            "residents_count": int(r["residents_count"] or 0),
            "visitors_count": int(r["visitors_count"] or 0),
            "hours_active_count": int(r["hours_active_count"] or 0),
            "alerts_count": alerts_by_date.get(d, 0)
        }

    for d, ac in alerts_by_date.items():
        if d not in days_data:
            days_data[d] = {
                "date": d,
                "total_detections": 0,
                "residents_count": 0,
                "visitors_count": 0,
                "hours_active_count": 0,
                "alerts_count": ac
            }

    for d, hours in camera_hours.items():
        if d not in days_data:
            days_data[d] = {
                "date": d,
                "total_detections": 0,
                "residents_count": 0,
                "visitors_count": 0,
                "hours_active_count": 0,
                "alerts_count": alerts_by_date.get(d, 0)
            }
        days_data[d]["camera_hours"] = hours

    return jsonify({
        "year": year,
        "month": month,
        "days": days_data
    })


@api_bp.route("/calendar/day", methods=["GET"])
def get_calendar_day():
    today_str = datetime.now(timezone.utc).strftime("%Y-%m-%d")
    date_str = request.args.get("date", today_str).strip()
    try:
        selected_date = datetime.strptime(date_str, "%Y-%m-%d")
    except ValueError:
        abort(400, "Date must use YYYY-MM-DD format.")
    camera_hours = get_camera_hours_by_day(selected_date.year, selected_date.month).get(date_str, 0.0)

    tracks = fetch_all("""
        SELECT id, track_id, camera_id, person_id, person_name, is_known, category,
               first_seen, last_seen, duration_sec, confidence, hour, snapshot_path
        FROM track_sessions
        WHERE date = ?
        ORDER BY first_seen DESC
    """, (date_str,))

    hourly = [0] * 24
    for t in tracks:
        h = t.get("hour")
        if h is not None and 0 <= h <= 23:
            hourly[h] += 1

    resident_counts = fetch_all("""
        SELECT person_name,
               COUNT(*) AS walkthroughs,
               MAX(last_seen) AS last_seen,
               MIN(first_seen) AS first_seen
        FROM track_sessions
        WHERE date = ? AND is_known = 1
        GROUP BY person_name
        ORDER BY walkthroughs DESC
    """, (date_str,))

    alerts = fetch_all("""
        SELECT a.id, a.severity, a.status, a.created_at, e.type, e.details, e.timestamp, e.camera_id
        FROM alerts a
        JOIN events e ON a.event_id = e.id
        WHERE substr(e.timestamp, 1, 10) = ?
        ORDER BY a.id DESC
    """, (date_str,))

    residents_count = sum(1 for t in tracks if t.get("is_known") == 1)
    visitors_count = sum(1 for t in tracks if t.get("is_known") == 0)

    return jsonify({
        "date": date_str,
        "summary": {
            "total_detections": len(tracks),
            "residents_count": residents_count,
            "visitors_count": visitors_count,
            "alerts_count": len(alerts),
            "hours_active_count": camera_hours,
            "camera_hours": camera_hours
        },
        "hourly_detections": hourly,
        "resident_breakdown": resident_counts,
        "tracked_persons": tracks,
        "alerts": alerts
    })


# ==================== REPORTS & AUDIT ====================
@api_bp.route("/reports/evaluation", methods=["GET"])
def get_evaluation_report():
    from app.config import DATA_DIR
    from scripts.evaluate import run_evaluation
    regenerate = request.args.get("regenerate", "false").lower() in ("true", "1")
    rep_path = DATA_DIR / "evaluation_report.json"
    if not rep_path.exists() or regenerate:
        pipe = get_pipeline()
        report = run_evaluation(pipeline=pipe)
        return jsonify(report)

    try:
        with open(rep_path, "r", encoding="utf-8") as f:
            return jsonify(json.load(f))
    except Exception:
        pipe = get_pipeline()
        return jsonify(run_evaluation(pipeline=pipe))


@api_bp.route("/reports/audit", methods=["GET"])
def get_audit_logs():
    limit = request.args.get("limit", 50, type=int)
    offset = request.args.get("offset", 0, type=int)
    logs = fetch_all("""
        SELECT * FROM audit_log ORDER BY id DESC LIMIT ? OFFSET ?
    """, (limit, offset))
    total = fetch_one("SELECT COUNT(*) as total FROM audit_log")
    return jsonify({
        "logs": logs,
        "total": total["total"] if total else len(logs)
    })


# ==================== PUSH NOTIFICATIONS (FIREBASE / FCM) ====================
@api_bp.route("/notifications/status", methods=["GET"])
def get_notifications_status():
    from app.api.push_notifier import get_push_status
    return jsonify(get_push_status())


@api_bp.route("/notifications/device-token", methods=["POST"])
def register_notification_device_token():
    from app.api.push_notifier import register_device_token
    user = get_current_user()
    if not user:
        abort(401, "Authentication required.")
    data = request.get_json() or {}
    token = data.get("token", "")
    platform = data.get("platform", "android")
    try:
        result = register_device_token(user["id"], token, platform=platform)
    except ValueError as exc:
        abort(400, str(exc))
    log_audit(user["username"], "device_token_registered", f"Registered {result['platform']} push token", user["id"])
    return jsonify(result), 201


@api_bp.route("/notifications/device-token", methods=["DELETE"])
def unregister_notification_device_token():
    from app.api.push_notifier import unregister_device_token
    user = get_current_user()
    if not user:
        abort(401, "Authentication required.")
    data = request.get_json(silent=True) or {}
    token = data.get("token") or request.args.get("token", "")
    try:
        result = unregister_device_token(user["id"], token)
    except ValueError as exc:
        abort(400, str(exc))
    return jsonify(result)


@api_bp.route("/notifications/preferences", methods=["GET"])
def get_notification_preferences():
    from app.api.alert_intelligence import get_user_notification_preferences
    user = get_current_user()
    if not user:
        abort(401, "Authentication required.")
    return jsonify({"preferences": get_user_notification_preferences(user["id"])})


@api_bp.route("/notifications/preferences", methods=["PUT", "POST"])
def save_notification_preferences():
    from app.api.alert_intelligence import update_user_notification_preferences
    user = get_current_user()
    if not user:
        abort(401, "Authentication required.")
    data = request.get_json() or {}
    payload = data.get("preferences", data)
    try:
        updated = update_user_notification_preferences(user["id"], payload)
    except ValueError as exc:
        abort(400, str(exc))
    log_audit(user["username"], "notification_preferences_updated", f"min_severity={updated['min_severity']}", user["id"])
    return jsonify({"success": True, "preferences": updated})


@api_bp.route("/notifications/history", methods=["GET"])
def list_notification_history():
    from app.api.alert_intelligence import get_notification_history
    user = get_current_user()
    if not user:
        abort(401, "Authentication required.")
    severity = request.args.get("severity", "all")
    delivery_status = request.args.get("delivery_status", "all")
    limit = request.args.get("limit", 50, type=int)
    offset = request.args.get("offset", 0, type=int)
    uid = None if user.get("role") == "admin" else user["id"]
    return jsonify(get_notification_history(
        user_id=uid,
        severity=severity,
        delivery_status=delivery_status,
        limit=limit,
        offset=offset,
    ))


# ==================== HEALTH & SYSTEM DIAGNOSTICS (PHASE 10) ====================
@api_bp.route("/health", methods=["GET"])
def api_health_check():
    from app.api.health_monitor import get_liveness_status
    status = get_liveness_status(db_path=DB_PATH)
    return jsonify(status), (200 if status["db_ok"] else 503)


@api_bp.route("/diagnostics/system", methods=["GET"])
def api_system_diagnostics():
    from app.api.health_monitor import get_system_diagnostics
    pipe = get_pipeline()
    return jsonify(get_system_diagnostics(pipeline=pipe, db_path=DB_PATH))


# ==================== DEPLOYMENT & BACKUPS (PHASE 11) ====================
@api_bp.route("/deployment/readiness", methods=["GET"])
def api_deployment_readiness():
    require_admin()
    from app.api.deployment import get_deployment_readiness
    return jsonify(get_deployment_readiness(db_path=DB_PATH))


@api_bp.route("/deployment/backups", methods=["GET"])
def api_list_database_backups():
    require_admin()
    from app.api.deployment import list_database_backups
    backups = list_database_backups()
    return jsonify({"backups": backups, "count": len(backups)})


@api_bp.route("/deployment/backups", methods=["POST"])
def api_create_database_backup():
    require_admin()
    from app.api.deployment import create_database_backup
    data = request.get_json(silent=True) or {}
    label = str(data.get("label") or "manual")
    res = create_database_backup(db_path=DB_PATH, label=label)
    user = get_current_user()
    log_audit(user["username"] if user else "admin", "database_backup_created", res["filename"])
    return jsonify(res), 201
