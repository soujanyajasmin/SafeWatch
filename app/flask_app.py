import os
import secrets
from datetime import datetime, timezone
import bcrypt
from flask import (
    Flask, render_template, request, redirect, url_for, session,
    flash, abort, jsonify, g
)
from app.config import (
    SECRET_KEY, TEMPLATES_DIR, STATIC_DIR, DB_PATH, SNAPSHOTS_DIR
)
import cv2
import time
from flask import Response
from app.api.flask_api import api_bp, serialize_event_dict
from app.db.database import fetch_one, fetch_all, execute_query
from app.db.models import (
    get_user_by_username, get_user_by_id, record_failed_login,
    reset_failed_login, is_user_locked, log_audit, get_all_settings
)
from app.api.auth import check_secret, hash_secret, get_authenticated_user

flask_app = Flask(
    __name__,
    template_folder=str(TEMPLATES_DIR),
    static_folder=str(STATIC_DIR),
    static_url_path="/static"
)
flask_app.secret_key = SECRET_KEY
flask_app.config["SESSION_COOKIE_HTTPONLY"] = True
flask_app.config["SESSION_COOKIE_SAMESITE"] = "Lax"
if os.getenv("SAFEWATCH_ENV", "development").strip().lower() == "production":
    flask_app.config["SESSION_COOKIE_SECURE"] = True

# ----------------- CSRF & Security Helpers -----------------
def generate_csrf_token():
    if "_csrf_token" not in session:
        session["_csrf_token"] = secrets.token_hex(24)
    return session["_csrf_token"]

flask_app.jinja_env.globals["csrf_token"] = generate_csrf_token

TRUSTED_ORIGINS = {
    "http://localhost:5000",
    "http://127.0.0.1:5000",
    "http://localhost:8000",
    "http://127.0.0.1:8000",
    "http://localhost:3000",
    "http://127.0.0.1:3000",
    "http://localhost:8080",
    "http://127.0.0.1:8080",
    "http://localhost",
    "http://127.0.0.1",
}

@flask_app.before_request
def check_csrf_and_auth():
    if request.method == "OPTIONS":
        origin = request.headers.get("Origin")
        if origin and origin in TRUSTED_ORIGINS:
            resp = flask_app.make_default_options_response()
            resp.headers["Access-Control-Allow-Origin"] = origin
            resp.headers["Access-Control-Allow-Methods"] = "GET, POST, PUT, DELETE, OPTIONS, HEAD"
            resp.headers["Access-Control-Allow-Headers"] = "Content-Type, Authorization, X-CSRF-Token, X-Requested-With"
            resp.headers["Access-Control-Allow-Credentials"] = "true"
            return resp
        elif not origin:
            return flask_app.make_default_options_response()
        else:
            return abort(403, "Origin not permitted by CORS policy")

    # Intercept snapshot requests to enforce authentication before static file handler
    if request.path.startswith("/static/snapshots/"):
        user = get_authenticated_user()
        if not user:
            abort(401, "Authentication required to access premise snapshots")
        filename = request.path.removeprefix("/static/snapshots/")
        return serve_snapshot_file(filename)

    # 1. CSRF validation on mutating requests
    if request.method in ("POST", "PUT", "DELETE"):
        # Skip API endpoints handled by API blueprints
        if not request.path.startswith("/api/"):
            token = request.form.get("csrf_token") or request.headers.get("X-CSRF-Token")
            if not token or token != session.get("_csrf_token"):
                # Flash or abort
                flash("Invalid or missing CSRF token.", "error")
                return abort(400, "CSRF verification failed.")

    # 2. Forced password change redirect
    if session.get("user_id"):
        if session.get("must_change_password") and request.endpoint not in ("change_password_view", "logout_view", "static", "serve_snapshot_file"):
            return redirect(url_for("change_password_view"))

@flask_app.after_request
def apply_security_headers(response):
    response.headers.setdefault("X-Content-Type-Options", "nosniff")
    response.headers.setdefault("X-Frame-Options", "SAMEORIGIN")
    response.headers.setdefault("X-XSS-Protection", "1; mode=block")
    response.headers.setdefault("Referrer-Policy", "strict-origin-when-cross-origin")

    # CORS support for mobile app / API clients - strictly checked against trusted origins
    origin = request.headers.get("Origin")
    if origin and origin in TRUSTED_ORIGINS:
        response.headers["Access-Control-Allow-Origin"] = origin
        response.headers["Access-Control-Allow-Methods"] = "GET, POST, PUT, DELETE, OPTIONS, HEAD"
        response.headers["Access-Control-Allow-Headers"] = "Content-Type, Authorization, X-CSRF-Token, X-Requested-With"
        response.headers["Access-Control-Allow-Credentials"] = "true"
    return response

# Authentication decorators
def login_required(f):
    def wrapper(*args, **kwargs):
        if "user_id" not in session:
            return redirect(url_for("login_view", next=request.path))
        return f(*args, **kwargs)
    wrapper.__name__ = f.__name__
    return wrapper

def admin_required(f):
    def wrapper(*args, **kwargs):
        if "user_id" not in session:
            return redirect(url_for("login_view", next=request.path))
        if session.get("role") != "admin":
            flash("Administrator permissions required.", "error")
            return abort(403, "Access restricted to Administrators.")
        return f(*args, **kwargs)
    wrapper.__name__ = f.__name__
    return wrapper

# ----------------- Context Processors -----------------
@flask_app.context_processor
def inject_global_data():
    user = None
    if "user_id" in session:
        user = get_user_by_id(session["user_id"])
    settings = get_all_settings()
    
    # Active alert count
    alert_row = fetch_one("SELECT COUNT(*) as count FROM alerts WHERE status = 'active'")
    active_alerts = alert_row["count"] if alert_row else 0
    premises_status = "ALERT" if active_alerts > 0 else "SECURE"

    return {
        "current_user": user,
        "app_settings": settings,
        "active_alerts_count": active_alerts,
        "premises_status": premises_status,
        "theme": settings.get("theme", "dark"),
        "accent_color": settings.get("accent_color", "#3b82f6"),
        "font_size": settings.get("font_size", "medium")
    }

# ----------------- Views -----------------

@flask_app.route("/login", methods=["GET", "POST"])
def login_view():
    if "user_id" in session:
        return redirect(url_for("dashboard_view"))

    error = None
    shake = False
    locked = False

    if request.method == "POST":
        username = request.form.get("username", "").strip()
        password = request.form.get("password", "").strip()
        client_ip = request.remote_addr or "127.0.0.1"

        user = get_user_by_username(username)
        if not user:
            error = "Invalid username or password"
            shake = True
        elif is_user_locked(user):
            error = f"Account locked until {user['locked_until']}. Too many failed attempts."
            locked = True
            shake = True
            log_audit(username, "login_blocked", "Account is locked", user["id"], client_ip)
        elif not check_secret(password, user["password_hash"]):
            lock_res = record_failed_login(username, max_attempts=5, lock_minutes=15)
            log_audit(username, "login_failed", f"Failed attempt {lock_res['failed_attempts'] if lock_res else '?'}", user["id"], client_ip)
            shake = True
            if lock_res and lock_res.get("locked_until"):
                error = "Account locked for 15 minutes due to 5 failed attempts."
                locked = True
            else:
                remaining = 5 - (lock_res["failed_attempts"] if lock_res else 0)
                error = f"Invalid username or password. ({remaining} attempts remaining)"
        else:
            # Login Success
            reset_failed_login(user["id"])
            session["user_id"] = user["id"]
            session["username"] = user["username"]
            session["role"] = user["role"]
            session["must_change_password"] = bool(user["must_change_password"])
            log_audit(user["username"], "login_success", f"User logged in ({user['role']})", user["id"], client_ip)

            if user["must_change_password"]:
                return redirect(url_for("change_password_view"))

            next_url = request.args.get("next") or url_for("dashboard_view")
            return redirect(next_url)

    return render_template("login.html", error=error, shake=shake, locked=locked)

@flask_app.route("/logout")
def logout_view():
    username = session.get("username", "user")
    session.clear()
    try:
        pipe = getattr(flask_app, "pipeline_instance", None)
        if pipe:
            pipe.turn_off_all_cameras()
    except Exception:
        pass
    log_audit(username, "logout", "User logged out and all active cameras turned off")
    resp = redirect(url_for("login_view"))
    resp.delete_cookie("safewatch_session")
    return resp

@flask_app.route("/change-password", methods=["GET", "POST"])
def change_password_view():
    if "user_id" not in session:
        return redirect(url_for("login_view"))

    error = None
    success = None
    user_id = session["user_id"]
    user = get_user_by_id(user_id)

    if request.method == "POST":
        old_pwd = request.form.get("old_password", "")
        new_pwd = request.form.get("new_password", "")
        confirm_pwd = request.form.get("confirm_password", "")

        if not check_secret(old_pwd, user["password_hash"]):
            error = "Current password is incorrect."
        elif len(new_pwd) < 6:
            error = "New password must be at least 6 characters."
        elif new_pwd != confirm_pwd:
            error = "New passwords do not match."
        else:
            new_hash = hash_secret(new_pwd)
            execute_query(
                "UPDATE users SET password_hash = ?, must_change_password = 0 WHERE id = ?",
                (new_hash, user_id)
            )
            session["must_change_password"] = False
            log_audit(user["username"], "password_changed", "Password updated successfully", user_id)
            flash("Password updated successfully! Welcome to SafeWatch.", "success")
            return redirect(url_for("dashboard_view"))

    return render_template("change_password.html", error=error, success=success, user=user)

@flask_app.route("/")
@flask_app.route("/dashboard")
@login_required
def dashboard_view():
    # Fetch count metrics for cards
    people_count = fetch_one("SELECT COUNT(*) as count FROM persons")["count"]
    alerts_row = fetch_one("SELECT COUNT(*) as count FROM alerts WHERE status = 'active'")
    active_alerts = alerts_row["count"] if alerts_row else 0
    cameras_online = fetch_one("SELECT COUNT(*) as count FROM cameras WHERE is_active = 1")["count"]
    
    # Incidents today
    today_start = datetime.now(timezone.utc).replace(hour=0, minute=0, second=0).isoformat()
    incidents_today = fetch_one("SELECT COUNT(*) as count FROM events WHERE timestamp >= ?", (today_start,))["count"]
    vehicles_count = fetch_one("SELECT COUNT(*) as count FROM events WHERE type = 'vehicle' AND timestamp >= ?", (today_start,))["count"]
    animals_count = fetch_one("SELECT COUNT(*) as count FROM events WHERE type = 'animal' AND timestamp >= ?", (today_start,))["count"]
    system_health = 100 if cameras_online > 0 else 85

    # Recent alerts for list
    recent_alerts = fetch_all("""
        SELECT a.*, e.type, e.confidence, e.snapshot_path, e.details, c.name as camera_name
        FROM alerts a
        JOIN events e ON a.event_id = e.id
        LEFT JOIN cameras c ON e.camera_id = c.id
        ORDER BY a.id DESC LIMIT 6
    """)

    primary_camera = fetch_one("SELECT * FROM cameras WHERE is_active = 1 LIMIT 1")

    return render_template(
        "dashboard.html",
        people_count=people_count,
        vehicles_count=vehicles_count,
        animals_count=animals_count,
        active_alerts=active_alerts,
        cameras_online=cameras_online,
        incidents_today=incidents_today,
        system_health=system_health,
        recent_alerts=recent_alerts,
        primary_camera=primary_camera,
        page_title="Dashboard"
    )

@flask_app.route("/monitor")
@login_required
def live_monitor_view():
    cameras = fetch_all("SELECT * FROM cameras WHERE is_active = 1")
    primary_cam = cameras[0] if cameras else None
    
    recent_detections = fetch_all("""
        SELECT * FROM events ORDER BY id DESC LIMIT 12
    """)

    return render_template(
        "live_monitor.html",
        cameras=cameras,
        primary_camera=primary_cam,
        recent_detections=recent_detections,
        settings=get_all_settings(),
        page_title="Live Monitor"
    )

@flask_app.route("/alerts")
@login_required
def alerts_view():
    tab = request.args.get("tab", "all")
    return render_template("alerts.html", current_tab=tab, page_title="Alerts")

@flask_app.route("/events")
@login_required
def events_view():
    return render_template("events.html", page_title="Event History")

@flask_app.route("/events/<int:event_id>")
@flask_app.route("/person-details/<int:event_id>")
@login_required
def person_details_view(event_id: int):
    event = fetch_one("""
        SELECT e.*, c.name as camera_name
        FROM events e
        LEFT JOIN cameras c ON e.camera_id = c.id
        WHERE e.id = ?
    """, (event_id,))
    if not event:
        flash("Event record not found", "error")
        return redirect(url_for("events_view"))

    serialized_event = serialize_event_dict(dict(event))
    return render_template("person_details.html", event=serialized_event, page_title="Person Details")

@flask_app.route("/people")
@login_required
def people_view():
    where, params = [], []
    search = request.args.get("search", "").strip()
    filters = {"block": request.args.get("block", "").strip(),
               "flat_number": request.args.get("flat", "").strip(),
               "category": request.args.get("category", "").strip(),
               "status": request.args.get("status", "").strip()}
    if search:
        where.append("p.name LIKE ?"); params.append(f"%{search}%")
    for column, value in filters.items():
        if value:
            where.append(f"p.{column}=?"); params.append(value)
    role = session.get("role")
    if role == "resident":
        user = get_user_by_id(session["user_id"])
        resident = fetch_one("SELECT block,flat_number FROM persons WHERE id=?", (user.get("person_id"),)) if user and user.get("person_id") else None
        if not resident:
            abort(403)
        where.extend(["p.block=?", "p.flat_number=?"])
        params.extend([resident["block"], resident["flat_number"]])
    where_sql = " WHERE " + " AND ".join(where) if where else ""
    sort = request.args.get("sort", "name")
    order = {"name": "p.name COLLATE NOCASE", "category": "p.category", "flat": "p.block,p.flat_number,p.name", "created": "p.created_at DESC", "expiry": "p.expiry_date"}.get(sort, "p.name COLLATE NOCASE")
    page = max(1, request.args.get("page", 1, type=int))
    page_size = 50
    total = fetch_one(f"SELECT COUNT(*) AS n FROM persons p{where_sql}", tuple(params))["n"]
    persons = fetch_all(f"""
        SELECT p.*, p.name AS full_name,
          (SELECT COUNT(*) FROM face_samples f WHERE f.person_id=p.id) AS sample_count,
          fl.primary_contact_id
        FROM persons p LEFT JOIN flats fl ON fl.block=p.block AND fl.number=p.flat_number
        {where_sql} ORDER BY {order} LIMIT ? OFFSET ?
    """, tuple(params + [page_size, (page - 1) * page_size]))
    models = fetch_all("SELECT * FROM models ORDER BY version DESC LIMIT 20")
    latest_model = fetch_one("SELECT * FROM models WHERE status='active' ORDER BY version DESC LIMIT 1")
    blocks = fetch_all("SELECT DISTINCT block FROM persons WHERE block IS NOT NULL ORDER BY block")
    return render_template("people.html", persons=persons, models=models, latest_model=latest_model,
                           filters=filters, search=search, sort=sort, page=page, page_size=page_size,
                           total=total, pages=max(1,(total+page_size-1)//page_size), blocks=blocks,
                           is_admin=role == "admin", page_title="People Management")


@flask_app.route("/people/<int:person_id>")
@login_required
def person_profile_view(person_id):
    person = fetch_one("SELECT * FROM persons WHERE id=?", (person_id,))
    if not person:
        abort(404)
    if session.get("role") == "resident":
        user = get_user_by_id(session["user_id"])
        resident = fetch_one("SELECT block,flat_number FROM persons WHERE id=?", (user.get("person_id"),)) if user and user.get("person_id") else None
        if not resident or (resident["block"], resident["flat_number"]) != (person["block"], person["flat_number"]):
            abort(403)
    samples = fetch_all("SELECT id,quality_score,source,created_at FROM face_samples WHERE person_id=? ORDER BY id DESC", (person_id,))
    history = fetch_all("SELECT * FROM events WHERE person_id=? ORDER BY timestamp DESC LIMIT 50", (person_id,))
    rules = fetch_all("SELECT * FROM access_rules WHERE person_id=?", (person_id,))
    return render_template("person_profile.html", person=person, samples=samples,
                           history=history, rules=rules, is_admin=session.get("role") == "admin",
                           page_title=person["name"])


@flask_app.route("/visitors")
@admin_required
def visitors_view():
    visitors = fetch_all("""
        SELECT v.*,p.name,p.block,p.flat_number,p.status,p.enrollment_status
        FROM visitors v JOIN persons p ON p.id=v.person_id ORDER BY v.valid_to DESC
    """)
    return render_template("visitors.html", visitors=visitors, page_title="Visitor Pre-Approval")


@flask_app.route("/models")
@admin_required
def models_view():
    models = fetch_all("SELECT * FROM models ORDER BY version DESC")
    status = fetch_one("SELECT * FROM training_jobs ORDER BY id DESC LIMIT 1")
    return render_template("models.html", models=models, training=status, page_title="Model Versions")

@flask_app.route("/camera-settings")
@admin_required
def camera_settings_view():
    cameras = fetch_all("SELECT * FROM cameras ORDER BY id ASC")
    primary_cam = cameras[0] if cameras else None
    return render_template("camera_settings.html", cameras=cameras, primary_camera=primary_cam, page_title="Camera Settings")

@flask_app.route("/settings")
@admin_required
def settings_view():
    settings = get_all_settings()
    return render_template("settings.html", settings=settings, page_title="Settings")

@flask_app.route("/storage")
@admin_required
def storage_view():
    return render_template("storage.html", page_title="Storage Management")

@flask_app.route("/appearance")
@login_required
def appearance_view():
    settings = get_all_settings()
    return render_template("appearance.html", settings=settings, page_title="Appearance")

@flask_app.route("/reports")
@admin_required
def reports_view():
    return render_template("reports.html", page_title="Evaluation Reports & Audit Log")

@flask_app.route("/calendar")
@login_required
def calendar_view():
    today = datetime.now().strftime("%Y-%m-%d")
    return render_template("calendar.html", today=today, page_title="Surveillance Activity Calendar")

# Register Flask API routes
flask_app.register_blueprint(api_bp)
from app.api.dl_studio import dl_studio_bp
flask_app.register_blueprint(dl_studio_bp)


@flask_app.before_request
def _record_request_start_time():
    g._request_start_ts = time.perf_counter()


@flask_app.after_request
def _attach_timing_header(response):
    start_ts = getattr(g, "_request_start_ts", None)
    if start_ts is not None:
        elapsed_ms = (time.perf_counter() - start_ts) * 1000.0
        response.headers["X-Response-Time-Ms"] = f"{elapsed_ms:.2f}"
    # Phase 11 security hardening headers for remote/HTTPS deployment
    response.headers.setdefault("X-Content-Type-Options", "nosniff")
    response.headers.setdefault("X-Frame-Options", "SAMEORIGIN")
    response.headers.setdefault("Referrer-Policy", "strict-origin-when-cross-origin")
    if request.is_secure or request.headers.get("X-Forwarded-Proto", "").lower() == "https":
        response.headers.setdefault(
            "Strict-Transport-Security",
            "max-age=31536000; includeSubDomains",
        )
    return response


@flask_app.errorhandler(500)
def _handle_internal_error(exc):
    from app.api.health_monitor import error_ring_buffer
    error_ring_buffer.record("flask", str(exc), request.path)
    if request.path.startswith("/api/"):
        return jsonify({"error": "Internal Server Error", "detail": "An unexpected server error occurred"}), 500
    return "Internal Server Error", 500

# ----------------- Snapshot Decryption & Serving -----------------
@flask_app.route("/static/snapshots/<path:filename>")
def serve_snapshot_file(filename):
    user = get_authenticated_user()
    if not user:
        abort(401, "Authentication required to access premise snapshots")

    from app.vision.crypto import read_snapshot_bytes
    safe_name = os.path.basename(filename)
    fpath = SNAPSHOTS_DIR / safe_name
    if not fpath.exists():
        abort(404)
    ext = fpath.suffix.lower()
    mime_map = {
        ".mp4": "video/mp4",
        ".webm": "video/webm",
        ".avi": "video/x-msvideo",
        ".png": "image/png",
        ".webp": "image/webp",
        ".jpg": "image/jpeg",
        ".jpeg": "image/jpeg",
    }
    media_type = mime_map.get(ext, "image/jpeg")
    if ext in (".mp4", ".webm", ".avi"):
        return Response(fpath.read_bytes(), mimetype=media_type)
    data = read_snapshot_bytes(fpath)
    return Response(data, mimetype=media_type)

# ----------------- MJPEG Camera Streaming Endpoints -----------------
@flask_app.route("/stream/<int:camera_id>")
@flask_app.route("/stream/live")
def stream_camera(camera_id=None):
    user = get_authenticated_user()
    if not user:
        return Response("Unauthorized: Valid session or token required to view camera stream", status=401, mimetype="text/plain")

    pipe = getattr(flask_app, "pipeline_instance", None)
    if not pipe:
        return Response("Vision pipeline offline", status=503, mimetype="text/plain")

    actual_cam_id = camera_id if camera_id is not None else getattr(pipe, "active_camera_id", 1)
    
    def generate_mjpeg():
        last_version = -1
        while True:
            current_pipe = getattr(flask_app, "pipeline_instance", None)
            if current_pipe:
                cam = current_pipe.get_camera_stream(actual_cam_id)
                if cam:
                    frame_bytes, ver = cam.get_jpeg_bytes() if hasattr(cam, "get_jpeg_bytes") else (None, -1)
                    if frame_bytes is not None and ver != last_version:
                        last_version = ver
                        yield (b'--frame\r\n'
                               b'Content-Type: image/jpeg\r\n'
                               b'Content-Length: ' + str(len(frame_bytes)).encode() + b'\r\n\r\n' +
                               frame_bytes + b'\r\n')
                    elif frame_bytes is None:
                        frame = cam.get_annotated_frame()
                        if frame is not None:
                            ret, buf = cv2.imencode('.jpg', frame, [cv2.IMWRITE_JPEG_QUALITY, 72])
                            if ret:
                                b = buf.tobytes()
                                yield (b'--frame\r\n'
                                       b'Content-Type: image/jpeg\r\n'
                                       b'Content-Length: ' + str(len(b)).encode() + b'\r\n\r\n' +
                                       b + b'\r\n')
            time.sleep(0.02)
    return Response(generate_mjpeg(), mimetype="multipart/x-mixed-replace; boundary=frame")

