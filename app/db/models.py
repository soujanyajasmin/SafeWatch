import json
from datetime import datetime, timezone, timedelta
from app.db.database import get_db, execute_query, fetch_one, fetch_all

def init_schema(db_path=None):
    """Initializes the SQLite schema with WAL mode and indexes."""
    with get_db(db_path) as conn:
        cursor = conn.cursor()
        
        # 1. users
        cursor.execute("""
        CREATE TABLE IF NOT EXISTS users (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            username TEXT UNIQUE NOT NULL,
            password_hash TEXT NOT NULL,
            role TEXT NOT NULL DEFAULT 'viewer',
            pin_hash TEXT,
            must_change_password INTEGER NOT NULL DEFAULT 0,
            failed_attempts INTEGER NOT NULL DEFAULT 0,
            locked_until TEXT,
            created_at TEXT NOT NULL
        );
        """)

        # 2. persons
        cursor.execute("""
        CREATE TABLE IF NOT EXISTS persons (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            name TEXT UNIQUE NOT NULL,
            consent INTEGER NOT NULL DEFAULT 1,
            consent_timestamp TEXT NOT NULL,
            created_at TEXT NOT NULL
        );
        """)

        # 3. face_samples
        cursor.execute("""
        CREATE TABLE IF NOT EXISTS face_samples (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            person_id INTEGER NOT NULL,
            image_path TEXT NOT NULL,
            created_at TEXT NOT NULL,
            FOREIGN KEY (person_id) REFERENCES persons(id) ON DELETE CASCADE
        );
        """)

        # 4. models
        cursor.execute("""
        CREATE TABLE IF NOT EXISTS models (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            version INTEGER NOT NULL,
            accuracy REAL NOT NULL,
            path TEXT NOT NULL,
            classes_json TEXT NOT NULL,
            created_at TEXT NOT NULL
        );
        """)

        # 5. cameras
        cursor.execute("""
        CREATE TABLE IF NOT EXISTS cameras (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            name TEXT NOT NULL,
            source TEXT NOT NULL,
            sensitivity REAL NOT NULL DEFAULT 0.7,
            snapshot_interval INTEGER NOT NULL DEFAULT 5,
            continuous INTEGER NOT NULL DEFAULT 1,
            is_active INTEGER NOT NULL DEFAULT 1,
            status TEXT NOT NULL DEFAULT 'connected',
            created_at TEXT NOT NULL
        );
        """)

        # 6. events
        cursor.execute("""
        CREATE TABLE IF NOT EXISTS events (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            type TEXT NOT NULL,
            camera_id INTEGER NOT NULL,
            track_id INTEGER,
            confidence REAL NOT NULL,
            snapshot_path TEXT,
            timestamp TEXT NOT NULL,
            status TEXT NOT NULL DEFAULT 'new',
            details TEXT,
            FOREIGN KEY (camera_id) REFERENCES cameras(id)
        );
        """)

        # 7. alerts
        cursor.execute("""
        CREATE TABLE IF NOT EXISTS alerts (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            event_id INTEGER NOT NULL,
            severity TEXT NOT NULL DEFAULT 'important',
            status TEXT NOT NULL DEFAULT 'active',
            acknowledged_by TEXT,
            acknowledged_at TEXT,
            resolved_by TEXT,
            resolved_at TEXT,
            created_at TEXT NOT NULL,
            FOREIGN KEY (event_id) REFERENCES events(id) ON DELETE CASCADE
        );
        """)

        # 8. zones
        cursor.execute("""
        CREATE TABLE IF NOT EXISTS zones (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            camera_id INTEGER NOT NULL,
            name TEXT NOT NULL,
            zone_type TEXT NOT NULL DEFAULT 'restricted',
            polygon_json TEXT NOT NULL,
            created_at TEXT NOT NULL,
            FOREIGN KEY (camera_id) REFERENCES cameras(id) ON DELETE CASCADE
        );
        """)

        # 9. settings
        cursor.execute("""
        CREATE TABLE IF NOT EXISTS settings (
            key TEXT PRIMARY KEY,
            value TEXT NOT NULL,
            updated_at TEXT NOT NULL
        );
        """)

        # 10. audit_log
        cursor.execute("""
        CREATE TABLE IF NOT EXISTS audit_log (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            user_id INTEGER,
            username TEXT NOT NULL,
            action TEXT NOT NULL,
            details TEXT,
            timestamp TEXT NOT NULL,
            ip_address TEXT
        );
        """)

        # 11. track_sessions (Daily activity and tracked person movements)
        cursor.execute("""
        CREATE TABLE IF NOT EXISTS track_sessions (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            track_id INTEGER NOT NULL,
            camera_id INTEGER NOT NULL DEFAULT 1,
            person_id INTEGER,
            person_name TEXT DEFAULT 'Unknown Visitor',
            is_known INTEGER DEFAULT 0,
            category TEXT DEFAULT 'Visitor',
            first_seen TEXT NOT NULL,
            last_seen TEXT NOT NULL,
            duration_sec REAL DEFAULT 0,
            confidence REAL DEFAULT 0.0,
            date TEXT NOT NULL,
            hour INTEGER NOT NULL,
            snapshot_path TEXT,
            created_at TEXT NOT NULL
        );
        """)

        # Indexes
        cursor.execute("CREATE INDEX IF NOT EXISTS idx_events_timestamp ON events(timestamp);")
        cursor.execute("CREATE INDEX IF NOT EXISTS idx_events_type ON events(type);")
        cursor.execute("CREATE INDEX IF NOT EXISTS idx_alerts_status ON alerts(status);")
        cursor.execute("CREATE INDEX IF NOT EXISTS idx_alerts_created_at ON alerts(created_at);")
        cursor.execute("CREATE INDEX IF NOT EXISTS idx_audit_timestamp ON audit_log(timestamp);")
        cursor.execute("CREATE INDEX IF NOT EXISTS idx_track_sessions_date ON track_sessions(date);")
        cursor.execute("CREATE INDEX IF NOT EXISTS idx_track_sessions_hour ON track_sessions(hour);")
        cursor.execute("CREATE INDEX IF NOT EXISTS idx_track_sessions_track ON track_sessions(track_id, date);")

    # Keep upgrades explicit and repeatable while allowing older databases to start.
    from app.db.migrations import run_migrations
    run_migrations(db_path)

# ----------------- User Helpers -----------------
def get_user_by_username(username, db_path=None):
    return fetch_one("SELECT * FROM users WHERE LOWER(username) = LOWER(?)", (username,), db_path)

def get_user_by_id(user_id, db_path=None):
    return fetch_one("SELECT * FROM users WHERE id = ?", (user_id,), db_path)

def record_failed_login(username, max_attempts=5, lock_minutes=15, db_path=None):
    user = get_user_by_username(username, db_path)
    if not user:
        return None
    attempts = user["failed_attempts"] + 1
    locked_until = None
    if attempts >= max_attempts:
        lock_time = datetime.now(timezone.utc) + timedelta(minutes=lock_minutes)
        locked_until = lock_time.isoformat()
    execute_query(
        "UPDATE users SET failed_attempts = ?, locked_until = ? WHERE id = ?",
        (attempts, locked_until, user["id"]),
        db_path
    )
    return {"failed_attempts": attempts, "locked_until": locked_until}

def reset_failed_login(user_id, db_path=None):
    execute_query(
        "UPDATE users SET failed_attempts = 0, locked_until = NULL WHERE id = ?",
        (user_id,),
        db_path
    )

def is_user_locked(user):
    if not user.get("locked_until"):
        return False
    try:
        locked_dt = datetime.fromisoformat(user["locked_until"])
        now = datetime.now(timezone.utc)
        return now < locked_dt
    except Exception:
        return False

# ----------------- Settings Helpers -----------------
def get_setting(key, default=None, db_path=None):
    row = fetch_one("SELECT value FROM settings WHERE key = ?", (key,), db_path)
    return row["value"] if row else default

def set_setting(key, value, db_path=None):
    now = datetime.now(timezone.utc).isoformat()
    execute_query("""
        INSERT INTO settings (key, value, updated_at) VALUES (?, ?, ?)
        ON CONFLICT(key) DO UPDATE SET value=excluded.value, updated_at=excluded.updated_at
    """, (key, str(value), now), db_path)

def get_all_settings(db_path=None):
    rows = fetch_all("SELECT key, value FROM settings", (), db_path)
    return {r["key"]: r["value"] for r in rows}

# ----------------- Audit Log Helper -----------------
def log_audit(username, action, details="", user_id=None, ip_address="", db_path=None):
    now = datetime.now(timezone.utc).isoformat()
    execute_query("""
        INSERT INTO audit_log (user_id, username, action, details, timestamp, ip_address)
        VALUES (?, ?, ?, ?, ?, ?)
    """, (user_id, username, action, details, now, ip_address), db_path)
