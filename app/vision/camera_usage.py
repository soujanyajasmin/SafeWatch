import threading
import time
from datetime import datetime, timedelta, timezone

from app.db.database import execute_query, fetch_all, fetch_one

_HEARTBEAT_SECONDS = 20
_HEARTBEAT_TIMEOUT_SECONDS = 45
_last_heartbeat = {}
_lock = threading.Lock()


def _now_iso():
    return datetime.now(timezone.utc).isoformat()


def start_camera_session(camera_id, db_path=None):
    now = _now_iso()
    row = fetch_one(
        "SELECT id FROM camera_sessions WHERE camera_id = ? AND ended_at IS NULL ORDER BY id DESC LIMIT 1",
        (camera_id,), db_path
    )
    if row:
        execute_query("UPDATE camera_sessions SET heartbeat_at = ? WHERE id = ?", (now, row["id"]), db_path)
    else:
        execute_query(
            "INSERT INTO camera_sessions(camera_id, started_at, heartbeat_at) VALUES (?, ?, ?)",
            (camera_id, now, now), db_path
        )
    with _lock:
        _last_heartbeat[camera_id] = time.monotonic()


def heartbeat_camera_session(camera_id, db_path=None):
    now_mono = time.monotonic()
    with _lock:
        last = _last_heartbeat.get(camera_id, 0.0)
        if now_mono - last < _HEARTBEAT_SECONDS:
            return
        _last_heartbeat[camera_id] = now_mono

    result = execute_query(
        "UPDATE camera_sessions SET heartbeat_at = ? WHERE camera_id = ? AND ended_at IS NULL",
        (_now_iso(), camera_id), db_path
    )
    if result["rowcount"] == 0:
        start_camera_session(camera_id, db_path)


def end_camera_session(camera_id, db_path=None):
    now = _now_iso()
    execute_query(
        "UPDATE camera_sessions SET ended_at = ?, heartbeat_at = ? WHERE camera_id = ? AND ended_at IS NULL",
        (now, now, camera_id), db_path
    )
    with _lock:
        _last_heartbeat.pop(camera_id, None)


def close_abandoned_camera_sessions(db_path=None):
    execute_query(
        "UPDATE camera_sessions SET ended_at = heartbeat_at WHERE ended_at IS NULL",
        (), db_path
    )
    with _lock:
        _last_heartbeat.clear()


def get_camera_hours_by_day(year, month, db_path=None, now=None):
    start = datetime(year, month, 1, tzinfo=timezone.utc)
    end = datetime(year + (month == 12), 1 if month == 12 else month + 1, 1, tzinfo=timezone.utc)
    current = now or datetime.now(timezone.utc)
    rows = fetch_all(
        "SELECT camera_id, started_at, ended_at, heartbeat_at FROM camera_sessions "
        "WHERE started_at < ? AND (ended_at IS NULL OR ended_at >= ?)",
        (end.isoformat(), start.isoformat()), db_path
    )
    hours = {}
    for row in rows:
        session_start = datetime.fromisoformat(row["started_at"])
        if row["ended_at"]:
            session_end = datetime.fromisoformat(row["ended_at"])
        else:
            heartbeat = datetime.fromisoformat(row["heartbeat_at"])
            session_end = min(current, heartbeat + timedelta(seconds=_HEARTBEAT_TIMEOUT_SECONDS))
        session_start = max(session_start, start)
        session_end = min(session_end, end, current)
        if session_end <= session_start:
            continue
        day_start = session_start.replace(hour=0, minute=0, second=0, microsecond=0)
        while day_start < session_end:
            day_end = min(day_start + timedelta(days=1), session_end)
            day_key = day_start.date().isoformat()
            hours[day_key] = hours.get(day_key, 0.0) + (day_end - max(day_start, session_start)).total_seconds() / 3600
            day_start += timedelta(days=1)
    return {day: round(value, 2) for day, value in hours.items()}
