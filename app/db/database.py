import sqlite3
import threading
from contextlib import contextmanager
from app.config import DB_PATH

_local = threading.local()

def get_db_connection(db_path=None):
    """Returns a thread-local SQLite3 connection with WAL mode enabled."""
    path = db_path or DB_PATH
    conn = sqlite3.connect(path, timeout=10.0, check_same_thread=False)
    conn.row_factory = sqlite3.Row
    conn.execute("PRAGMA journal_mode = WAL;")
    conn.execute("PRAGMA synchronous = NORMAL;")
    conn.execute("PRAGMA foreign_keys = ON;")
    conn.execute("PRAGMA busy_timeout = 5000;")
    return conn

@contextmanager
def get_db(db_path=None):
    """Context manager for SQLite database transactions."""
    conn = get_db_connection(db_path)
    try:
        yield conn
        conn.commit()
    except Exception:
        conn.rollback()
        raise
    finally:
        conn.close()

def execute_query(query, params=(), db_path=None):
    """Executes a non-returning query (INSERT, UPDATE, DELETE)."""
    with get_db(db_path) as conn:
        cursor = conn.cursor()
        cursor.execute(query, params)
        last_id = cursor.lastrowid
        row_count = cursor.rowcount
        return {"lastrowid": last_id, "rowcount": row_count}

def fetch_one(query, params=(), db_path=None):
    """Fetches a single row as a dict."""
    with get_db(db_path) as conn:
        cursor = conn.cursor()
        cursor.execute(query, params)
        row = cursor.fetchone()
        return dict(row) if row else None

def fetch_all(query, params=(), db_path=None):
    """Fetches all matching rows as a list of dicts."""
    with get_db(db_path) as conn:
        cursor = conn.cursor()
        cursor.execute(query, params)
        rows = cursor.fetchall()
        return [dict(r) for r in rows]
