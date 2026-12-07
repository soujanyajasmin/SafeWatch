import time
import hashlib
from datetime import datetime, timezone, timedelta
from functools import wraps
import bcrypt
from itsdangerous import URLSafeTimedSerializer, BadSignature, SignatureExpired
from flask import request as flask_request, session as flask_session, jsonify, abort

from app.config import SECRET_KEY
from app.db.database import fetch_one, fetch_all, execute_query
from app.db.models import (
    get_user_by_username, get_user_by_id, record_failed_login,
    reset_failed_login, is_user_locked, log_audit
)

# Serializer for stateless auth tokens (mobile, streaming, snapshots)
_token_serializer = URLSafeTimedSerializer(SECRET_KEY, salt="safewatch-token")
_revoked_tokens: set[str] = set()


def _hash_token(token: str) -> str:
    """Computes fixed-length SHA-256 hash for secure indexing in revoked_tokens table."""
    return hashlib.sha256(token.strip().encode("utf-8")).hexdigest()


def revoke_auth_token(token: str, db_path=None) -> None:
    """
    Revoke an active token so it cannot be used again.
    Persists to SQLite 'revoked_tokens' table so revocation survives restarts
    and is immediately shared across multiple worker processes.
    """
    if not token:
        return
    t = token.strip()
    t_hash = _hash_token(t)
    _revoked_tokens.add(t)
    _revoked_tokens.add(t_hash)

    now = datetime.now(timezone.utc)
    user_id = None
    expires_at = (now + timedelta(days=7)).isoformat()
    try:
        data = _token_serializer.loads_unsafe(t)[1]
        if isinstance(data, dict):
            user_id = data.get("user_id")
            iat = data.get("iat")
            if iat:
                expires_at = datetime.fromtimestamp(iat + (86400 * 7), tz=timezone.utc).isoformat()
    except Exception:
        pass

    try:
        execute_query("""
            INSERT OR REPLACE INTO revoked_tokens (token_hash, user_id, revoked_at, expires_at)
            VALUES (?, ?, ?, ?)
        """, (t_hash, user_id, now.isoformat(), expires_at), db_path=db_path)
    except Exception:
        pass


def is_token_revoked(token: str, db_path=None) -> bool:
    """
    Check whether a token has been revoked.
    Consults in-memory cache first, then checks SQLite 'revoked_tokens' table.
    """
    if not token:
        return False
    t = token.strip()
    t_hash = _hash_token(t)
    if t in _revoked_tokens or t_hash in _revoked_tokens:
        return True

    try:
        row = fetch_one(
            "SELECT 1 FROM revoked_tokens WHERE token_hash = ?",
            (t_hash,),
            db_path=db_path
        )
        if row:
            _revoked_tokens.add(t_hash)
            return True
    except Exception:
        pass

    return False


def cleanup_expired_tokens(db_path=None) -> int:
    """
    Removes tokens from revoked_tokens whose cryptographic lifetime has expired.
    Purges expired entries both from SQLite and from the local memory cache (_revoked_tokens).
    """
    now_iso = datetime.now(timezone.utc).isoformat()
    try:
        # 1. Fetch expired token hashes to remove from local in-memory cache
        expired_rows = fetch_all(
            "SELECT token_hash FROM revoked_tokens WHERE expires_at < ?",
            (now_iso,),
            db_path=db_path
        )
        if expired_rows:
            expired_hashes = {r["token_hash"] for r in expired_rows}
            to_remove = set()
            for item in _revoked_tokens:
                if item in expired_hashes or _hash_token(item) in expired_hashes:
                    to_remove.add(item)
            _revoked_tokens.difference_update(to_remove)

        # 2. Delete expired records from SQLite table
        res = execute_query(
            "DELETE FROM revoked_tokens WHERE expires_at < ?",
            (now_iso,),
            db_path=db_path
        )
        return res.get("rowcount", 0)
    except Exception:
        return 0


def hash_secret(secret: str) -> str:
    """Hash a plaintext password or PIN using bcrypt."""
    return bcrypt.hashpw(secret.encode("utf-8"), bcrypt.gensalt()).decode("utf-8")


def check_secret(plain: str, hashed: str) -> bool:
    """Verify a plaintext secret against a bcrypt hash."""
    if not hashed or not plain:
        return False
    try:
        return bcrypt.checkpw(plain.encode("utf-8"), hashed.encode("utf-8"))
    except Exception:
        return False


def generate_auth_token(user_id: int, role: str, username: str) -> str:
    """Generate a cryptographically signed authentication token with 7-day validity."""
    payload = {
        "user_id": user_id,
        "role": role,
        "username": username,
        "iat": int(time.time())
    }
    return _token_serializer.dumps(payload)


def verify_auth_token(token: str, max_age: int = 86400 * 7) -> dict | None:
    """Validate token signature and expiration. Returns payload dict or None."""
    if not token or is_token_revoked(token):
        return None
    try:
        data = _token_serializer.loads(token, max_age=max_age)
        return data
    except (BadSignature, SignatureExpired, Exception):
        return None


def get_authenticated_user(req=None) -> dict | None:
    """
    Resolve the current user from:
    1. Flask session cookie (session['user_id'])
    2. Authorization: Bearer <token>
    3. Query parameter ?token=<token> or ?access_token=<token>
    4. Signed cookie 'safewatch_session'
    """
    # 1. Flask session
    try:
        if "user_id" in flask_session:
            user = get_user_by_id(flask_session["user_id"])
            if user and not is_user_locked(user):
                return user
    except Exception:
        pass

    # Determine request object
    try:
        r = req if req is not None else flask_request
    except Exception:
        return None

    if not r:
        return None

    # 2. Authorization Header
    token = None
    try:
        auth_header = r.headers.get("Authorization", "")
        if auth_header.startswith("Bearer "):
            token = auth_header.split(" ", 1)[1].strip()
        elif auth_header.startswith("Token "):
            token = auth_header.split(" ", 1)[1].strip()
    except Exception:
        pass

    # 3. Query Parameter
    if not token:
        try:
            if hasattr(r, "args"):
                token = r.args.get("token") or r.args.get("access_token")
            elif hasattr(r, "query_params"):
                token = r.query_params.get("token") or r.query_params.get("access_token")
        except Exception:
            pass

    if token:
        payload = verify_auth_token(token)
        if payload and payload.get("user_id"):
            user = get_user_by_id(payload["user_id"])
            if user and not is_user_locked(user):
                return user

    # 4. Signed cookie 'safewatch_session'
    try:
        if hasattr(r, "cookies"):
            api_cookie = r.cookies.get("safewatch_session", "")
            if api_cookie:
                payload = verify_auth_token(api_cookie)
                if payload and payload.get("user_id"):
                    user = get_user_by_id(payload["user_id"])
                    if user and not is_user_locked(user):
                        return user
                try:
                    from app.flask_app import flask_app
                    serializer = flask_app.session_interface.get_signing_serializer(flask_app)
                    data = serializer.loads(api_cookie) if serializer else {}
                    user_id = data.get("user_id")
                    if user_id:
                        user = get_user_by_id(user_id)
                        if user and not is_user_locked(user):
                            return user
                except Exception:
                    pass
    except Exception:
        pass

    return None


def validate_admin_pin(user: dict, pin: str, action: str, client_ip: str = "127.0.0.1") -> tuple[bool, str | None, int]:
    """
    Validate administrative 2nd factor PIN with 5-attempt lockout and audit logging.
    Returns (success: bool, error_message: str | None, status_code: int).
    """
    if not user or user.get("role") != "admin":
        return False, "Administrator authorization required", 403

    attempt = fetch_one("SELECT * FROM admin_pin_attempts WHERE user_id = ?", (user["id"],))
    if attempt and is_user_locked(attempt):
        return False, "Admin PIN is locked after too many failed attempts (15 min lockout)", 423

    valid = check_secret(pin or "", user.get("pin_hash") or "")
    if not valid:
        failures = (attempt["failed_attempts"] if attempt else 0) + 1
        locked_until = None
        if failures >= 5:
            locked_until = (datetime.now(timezone.utc) + timedelta(minutes=15)).isoformat()
        execute_query("""
            INSERT INTO admin_pin_attempts(user_id, failed_attempts, locked_until) VALUES(?, ?, ?)
            ON CONFLICT(user_id) DO UPDATE SET failed_attempts=excluded.failed_attempts, locked_until=excluded.locked_until
        """, (user["id"], failures, locked_until))
        log_audit(user["username"], "admin_pin_failed", f"PIN required for {action}; attempt {failures}", user["id"], client_ip)
        if locked_until:
            return False, "Admin PIN locked for 15 minutes after 5 failed attempts", 423
        return False, f"Invalid admin PIN. ({5 - failures} attempts remaining)", 403

    # Reset attempts on success
    execute_query("""
        INSERT INTO admin_pin_attempts(user_id, failed_attempts, locked_until) VALUES(?, 0, NULL)
        ON CONFLICT(user_id) DO UPDATE SET failed_attempts=0, locked_until=NULL
    """, (user["id"],))
    log_audit(user["username"], action, "Admin PIN verified", user["id"], client_ip)
    return True, None, 200


def auth_required(f):
    """Decorator ensuring that the request is authenticated via session or token."""
    @wraps(f)
    def decorated(*args, **kwargs):
        user = get_authenticated_user()
        if not user:
            return jsonify({"error": "Unauthorized", "detail": "Authentication required"}), 401
        return f(*args, **kwargs)
    return decorated


def admin_required_api(f):
    """Decorator ensuring that the request is authenticated with admin privileges."""
    @wraps(f)
    def decorated(*args, **kwargs):
        user = get_authenticated_user()
        if not user:
            return jsonify({"error": "Unauthorized", "detail": "Authentication required"}), 401
        if user.get("role") != "admin":
            return jsonify({"error": "Forbidden", "detail": "Administrator privileges required"}), 403
        return f(*args, **kwargs)
    return decorated


# Legacy compatibility functions
def authenticated_request_user(request=None):
    return get_authenticated_user(request)


def require_admin_request(request=None):
    user = get_authenticated_user(request)
    if not user:
        abort(401, "Authentication required")
    if user.get("role") != "admin":
        abort(403, "Admin authorization required")
    return user


def require_admin_pin(request, pin: str, action: str, user=None):
    u = user or require_admin_request(request)
    client_ip = "127.0.0.1"
    try:
        client_ip = getattr(request, "remote_addr", None) or getattr(request.client, "host", "127.0.0.1")
    except Exception:
        pass
    ok, err, code = validate_admin_pin(u, pin, action, client_ip)
    if not ok:
        abort(code, err)
    return u
