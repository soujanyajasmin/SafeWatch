"""
SafeWatch Phase 9 — Centralized Storage Management & 30-Day Retention Engine
Guarantees:
  - Configurable retention policy (default 30 days; supports 7 / 30 / 90 days)
  - Event snapshot and video recording cleanup with orphan file detection
  - Protection of legal-hold / important events (`is_protected = 1`)
  - Strict preservation of biometric data (`persons`, `face_samples`, `consents`, `models`)
  - Storage capacity monitoring & warning/critical capacity alerts
  - SQLite WAL checkpoint & database storage optimization
  - Persistent audit log of every retention run (`storage_cleanup_runs`)
"""

from datetime import datetime, timedelta, timezone
import os
from pathlib import Path
import shutil
import sqlite3

from app.config import (
    AUTO_CLEANUP_ENABLED,
    DB_PATH,
    MODELS_DIR,
    RECORDINGS_DIR,
    RETENTION_DAYS,
    SAMPLES_DIR,
    SNAPSHOTS_DIR,
)
from app.db.database import execute_query, fetch_all, fetch_one
from app.db.models import get_setting, log_audit


def set_event_protection(
    event_id: int,
    is_protected: bool,
    reason: str | None = None,
    db_path=None,
) -> dict | None:
    """Marks or unmarks an event as protected from retention deletion."""
    existing = fetch_one("SELECT id FROM events WHERE id = ?", (event_id,), db_path)
    if not existing:
        return None
    flag = 1 if is_protected else 0
    clean_reason = (reason or "").strip() if is_protected else None
    execute_query(
        "UPDATE events SET is_protected = ?, retention_exempt_reason = ? WHERE id = ?",
        (flag, clean_reason, event_id),
        db_path,
    )
    return {
        "event_id": event_id,
        "is_protected": bool(flag),
        "retention_exempt_reason": clean_reason,
    }


def register_video_recording(
    camera_id: int | None,
    file_path: str,
    size_bytes: int = 0,
    duration_sec: float = 0.0,
    started_at: str | None = None,
    ended_at: str | None = None,
    is_protected: bool = False,
    db_path=None,
) -> dict:
    now = datetime.now(timezone.utc).isoformat()
    start_ts = started_at or now
    res = execute_query(
        """
        INSERT INTO video_recordings (
            camera_id, file_path, size_bytes, duration_sec,
            started_at, ended_at, is_protected, created_at
        ) VALUES (?, ?, ?, ?, ?, ?, ?, ?)
        """,
        (
            camera_id,
            file_path,
            int(size_bytes),
            float(duration_sec),
            start_ts,
            ended_at,
            1 if is_protected else 0,
            now,
        ),
        db_path,
    )
    return {"id": res["lastrowid"], "file_path": file_path, "size_bytes": int(size_bytes)}


def list_video_recordings(limit: int = 50, db_path=None) -> dict:
    rows = fetch_all(
        """
        SELECT r.*, c.name AS camera_name
        FROM video_recordings r
        LEFT JOIN cameras c ON r.camera_id = c.id
        ORDER BY r.id DESC LIMIT ?
        """,
        (limit,),
        db_path,
    )
    agg = fetch_one(
        "SELECT COUNT(*) AS count, COALESCE(SUM(size_bytes), 0) AS total_bytes FROM video_recordings",
        (),
        db_path,
    )
    total_bytes = int(agg["total_bytes"]) if agg else 0
    return {
        "recordings": rows,
        "total_count": int(agg["count"]) if agg else len(rows),
        "total_bytes": total_bytes,
        "total_mb": round(total_bytes / (1024 ** 2), 2),
    }


def check_storage_capacity(
    snapshots_dir: Path | None = None,
    warn_pct: float | None = None,
    critical_pct: float | None = None,
    db_path=None,
) -> dict:
    """Evaluates disk capacity and generates structured warning/critical capacity alerts."""
    target_dir = Path(snapshots_dir) if snapshots_dir else SNAPSHOTS_DIR
    target_dir.mkdir(parents=True, exist_ok=True)
    total, used, free = shutil.disk_usage(str(target_dir))
    used_pct = round((used / max(1, total)) * 100.0, 2)

    warn_thresh = float(
        warn_pct if warn_pct is not None else get_setting("storage_warn_pct", "80.0", db_path)
    )
    crit_thresh = float(
        critical_pct if critical_pct is not None else get_setting("storage_critical_pct", "90.0", db_path)
    )

    alerts = []
    status = "healthy"
    if used_pct >= crit_thresh:
        status = "critical"
        alerts.append({
            "severity": "critical",
            "code": "storage_critical",
            "message": f"Disk usage at {used_pct:.1f}% exceeds critical threshold ({crit_thresh:.0f}%).",
        })
    elif used_pct >= warn_thresh:
        status = "warning"
        alerts.append({
            "severity": "important",
            "code": "storage_warning",
            "message": f"Disk usage at {used_pct:.1f}% exceeds warning threshold ({warn_thresh:.0f}%).",
        })

    return {
        "status": status,
        "used_pct": used_pct,
        "total_gb": round(total / (1024 ** 3), 2),
        "used_gb": round(used / (1024 ** 3), 2),
        "free_gb": round(free / (1024 ** 3), 2),
        "warn_threshold_pct": warn_thresh,
        "critical_threshold_pct": crit_thresh,
        "alerts": alerts,
    }


def optimize_database(db_path=None, run_vacuum: bool = False) -> dict:
    """Runs SQLite WAL checkpoint and query optimizer (and optional VACUUM)."""
    target_db = Path(db_path or DB_PATH)
    size_before = target_db.stat().st_size if target_db.exists() else 0

    conn = sqlite3.connect(str(target_db), timeout=30.0)
    try:
        checkpoint = conn.execute("PRAGMA wal_checkpoint(TRUNCATE)").fetchone()
        conn.execute("PRAGMA optimize")
        if run_vacuum:
            conn.execute("VACUUM")
        conn.commit()
    finally:
        conn.close()

    size_after = target_db.stat().st_size if target_db.exists() else 0
    return {
        "success": True,
        "size_before_bytes": size_before,
        "size_after_bytes": size_after,
        "reclaimed_bytes": max(0, size_before - size_after),
        "wal_checkpoint": list(checkpoint) if checkpoint else None,
        "vacuumed": bool(run_vacuum),
    }


def get_cleanup_history(limit: int = 25, db_path=None) -> list[dict]:
    return fetch_all(
        "SELECT * FROM storage_cleanup_runs ORDER BY id DESC LIMIT ?",
        (limit,),
        db_path,
    )


def clear_all_safewatch_data(
    actor_username: str = "Admin",
    actor_user_id: int | None = None,
    db_path=None,
    snapshots_dir: Path | None = None,
    recordings_dir: Path | None = None,
    samples_dir: Path | None = None,
    models_dir: Path | None = None,
    pipeline=None,
) -> dict:
    """
    Admin-authenticated full data wipe.
    Clears all surveillance events, alerts, snapshots, recordings, enrolled people,
    face samples, consents, visitors, access rules, zones, trained user model versions
    (model_v*.pkl*), and audit/notification history.
    Preserves user accounts (`users`), camera definitions (`cameras`), system `settings`,
    `schema_migrations`, and core pretrained DL models (`app/models/dl/`, pose/behavior models).
    """
    target_db = Path(db_path or DB_PATH)
    snap_dir = Path(snapshots_dir) if snapshots_dir else SNAPSHOTS_DIR
    rec_dir = Path(recordings_dir) if recordings_dir else RECORDINGS_DIR
    samp_dir = Path(samples_dir) if samples_dir else SAMPLES_DIR
    mod_dir = Path(models_dir) if models_dir else MODELS_DIR

    tables_to_clear = [
        "alerts",
        "events",
        "track_sessions",
        "camera_sessions",
        "media_analysis_outputs",
        "notification_history",
        "video_recordings",
        "storage_cleanup_runs",
        "face_samples",
        "consents",
        "visitors",
        "access_rules",
        "enrollment_sessions",
        "flats",
        "persons",
        "models",
        "training_jobs",
        "zones",
        "audit_log",
        "admin_pin_attempts",
    ]

    cleared_tables = {}
    conn = sqlite3.connect(str(target_db), timeout=30.0)
    try:
        cur = conn.cursor()
        for table in tables_to_clear:
            try:
                cur.execute(f'DELETE FROM "{table}"')
                cleared_tables[table] = cur.rowcount if cur.rowcount >= 0 else 0
                cur.execute("DELETE FROM sqlite_sequence WHERE name = ?", (table,))
            except sqlite3.OperationalError:
                pass
        conn.commit()
    finally:
        conn.close()

    def _wipe_dir(directory: Path) -> int:
        removed = 0
        if directory.exists():
            for item in list(directory.iterdir()):
                try:
                    if item.is_file() or item.is_symlink():
                        item.unlink()
                        removed += 1
                    elif item.is_dir():
                        shutil.rmtree(item)
                        removed += 1
                except OSError:
                    pass
        return removed

    deleted_snapshots = _wipe_dir(snap_dir)
    deleted_recordings = _wipe_dir(rec_dir)
    deleted_samples = _wipe_dir(samp_dir)

    deleted_models = 0
    if mod_dir.exists():
        for pkl in mod_dir.glob("model_v*.pkl*"):
            try:
                pkl.unlink()
                deleted_models += 1
            except OSError:
                pass

    # Reset in-memory pipeline face recognizer state if active
    if pipeline is not None:
        rec = getattr(pipeline, "recognizer", None)
        if rec is not None:
            try:
                rec.is_trained = False
                rec.model_version = 0
                if hasattr(rec, "label_map"):
                    rec.label_map = {}
            except Exception:
                pass

    total_rows = sum(cleared_tables.values())
    total_files = deleted_snapshots + deleted_recordings + deleted_samples + deleted_models

    log_audit(
        actor_username,
        "clear_all_data",
        f"Admin cleared all operational data ({total_rows} DB rows, {total_files} files/folders removed)",
        user_id=actor_user_id,
        db_path=db_path,
    )

    return {
        "success": True,
        "cleared_rows": total_rows,
        "cleared_tables": cleared_tables,
        "deleted_snapshots": deleted_snapshots,
        "deleted_recordings": deleted_recordings,
        "deleted_samples": deleted_samples,
        "deleted_models": deleted_models,
        "deleted_files": total_files,
        "message": (
            f"All SafeWatch operational data cleared ({total_rows} database records and "
            f"{total_files} media/model files removed). User accounts and cameras preserved."
        ),
    }


def cleanup_expired_events(
    db_path=None,
    retention_days=None,
    now=None,
    run_type: str = "manual",
    snapshots_dir: Path | None = None,
    recordings_dir: Path | None = None,
):
    """
    Executes retention cleanup for expired, unprotected surveillance records & media.
    IMPORTANT:
      - Protected events (`is_protected = 1`) and their snapshots are NEVER deleted.
      - Biometric tables (`persons`, `face_samples`, `consents`, `models`) and `SAMPLES_DIR`
        are NEVER deleted by retention cleanup.
    """
    started_dt = now or datetime.now(timezone.utc)
    started_at = started_dt.isoformat()
    days = int(retention_days or get_setting("retention_days", str(RETENTION_DAYS), db_path))
    cutoff_dt = started_dt - timedelta(days=days)
    cutoff = cutoff_dt.isoformat()

    snap_dir = Path(snapshots_dir) if snapshots_dir else SNAPSHOTS_DIR
    rec_dir = Path(recordings_dir) if recordings_dir else RECORDINGS_DIR

    # Count protected expired events that are explicitly preserved
    prot_row = fetch_one(
        "SELECT COUNT(*) AS cnt FROM events WHERE timestamp < ? AND COALESCE(is_protected, 0) = 1",
        (cutoff,),
        db_path,
    )
    protected_skipped = int(prot_row["cnt"]) if prot_row else 0

    # Eligible expired events (unprotected only)
    expired = fetch_all(
        "SELECT id, snapshot_path FROM events WHERE timestamp < ? AND COALESCE(is_protected, 0) = 0",
        (cutoff,),
        db_path,
    )
    # Active OR protected snapshots must never be unlinked
    retained_paths = {
        row["snapshot_path"]
        for row in fetch_all(
            """
            SELECT DISTINCT snapshot_path FROM events
            WHERE (timestamp >= ? OR COALESCE(is_protected, 0) = 1)
              AND snapshot_path IS NOT NULL
            """,
            (cutoff,),
            db_path,
        )
    }

    deleted_files = 0
    freed_bytes = 0
    expired_paths = {event.get("snapshot_path") for event in expired}

    for snapshot_path in expired_paths:
        if not isinstance(snapshot_path, str) or not snapshot_path.startswith("/static/snapshots/"):
            continue
        if snapshot_path in retained_paths:
            continue
        snapshot_file = snap_dir / Path(snapshot_path).name
        try:
            if snapshot_file.is_file():
                fsize = snapshot_file.stat().st_size
                snapshot_file.unlink()
                deleted_files += 1
                freed_bytes += fsize
        except OSError:
            pass

    cutoff_ts = cutoff_dt.timestamp()
    if snap_dir.exists():
        for snapshot_file in snap_dir.rglob("*"):
            if not snapshot_file.is_file():
                continue
            snapshot_path = f"/static/snapshots/{snapshot_file.name}"
            if snapshot_path in retained_paths:
                continue
            try:
                st = snapshot_file.stat()
                if st.st_mtime < cutoff_ts:
                    snapshot_file.unlink()
                    deleted_files += 1
                    freed_bytes += st.st_size
            except OSError:
                pass

    # Clean up expired unprotected video recordings
    expired_recordings = fetch_all(
        "SELECT id, file_path FROM video_recordings WHERE started_at < ? AND COALESCE(is_protected, 0) = 0",
        (cutoff,),
        db_path,
    )
    protected_rec_files = {
        Path(r["file_path"]).resolve()
        for r in fetch_all(
            "SELECT file_path FROM video_recordings WHERE started_at >= ? OR COALESCE(is_protected, 0) = 1",
            (cutoff,),
            db_path,
        )
        if r.get("file_path")
    }
    for rec in expired_recordings:
        fp = rec.get("file_path")
        if not fp:
            continue
        p = Path(fp)
        if not p.is_absolute():
            p = rec_dir / p.name
        try:
            if p.is_file() and p.resolve() not in protected_rec_files:
                fsize = p.stat().st_size
                p.unlink()
                deleted_files += 1
                freed_bytes += fsize
        except OSError:
            pass

    deleted_recordings = execute_query(
        "DELETE FROM video_recordings WHERE started_at < ? AND COALESCE(is_protected, 0) = 0",
        (cutoff,),
        db_path,
    )["rowcount"]

    execute_query(
        """
        DELETE FROM alerts
        WHERE event_id IN (
            SELECT id FROM events WHERE timestamp < ? AND COALESCE(is_protected, 0) = 0
        )
        """,
        (cutoff,),
        db_path,
    )
    deleted_events = execute_query(
        "DELETE FROM events WHERE timestamp < ? AND COALESCE(is_protected, 0) = 0",
        (cutoff,),
        db_path,
    )["rowcount"]
    deleted_sessions = execute_query(
        "DELETE FROM track_sessions WHERE first_seen < ?",
        (cutoff,),
        db_path,
    )["rowcount"]

    try:
        from app.api.auth import cleanup_expired_tokens
        deleted_tokens = cleanup_expired_tokens(db_path=db_path)
    except Exception:
        deleted_tokens = 0

    completed_at = datetime.now(timezone.utc).isoformat()
    try:
        execute_query(
            """
            INSERT INTO storage_cleanup_runs (
                run_type, retention_days, deleted_events, deleted_sessions,
                deleted_recordings, deleted_files, freed_bytes,
                protected_skipped, biometrics_preserved, started_at, completed_at
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, 1, ?, ?)
            """,
            (
                run_type,
                days,
                deleted_events,
                deleted_sessions,
                deleted_recordings,
                deleted_files,
                freed_bytes,
                protected_skipped,
                started_at,
                completed_at,
            ),
            db_path,
        )
    except Exception:
        pass

    log_audit(
        "system",
        "storage_cleanup",
        (
            f"Removed {deleted_events} events, {deleted_sessions} track sessions, "
            f"{deleted_recordings} recordings, {deleted_tokens} expired tokens, and "
            f"{deleted_files} files ({freed_bytes} bytes freed; {protected_skipped} protected preserved; biometrics untouched) "
            f"older than {days} days"
        ),
        db_path=db_path,
    )
    return {
        "deleted_records": deleted_events,
        "deleted_sessions": deleted_sessions,
        "deleted_recordings": deleted_recordings,
        "deleted_files": deleted_files,
        "freed_bytes": freed_bytes,
        "deleted_revoked_tokens": deleted_tokens,
        "protected_skipped": protected_skipped,
        "biometrics_preserved": True,
        "retention_days": days,
    }


def run_retention_scheduler(stop_event, db_path=None, interval_seconds=86400):
    while not stop_event.is_set():
        try:
            default_enabled = "1" if AUTO_CLEANUP_ENABLED else "0"
            enabled = str(get_setting("auto_cleanup_enabled", default_enabled, db_path)).lower() in ("1", "true", "yes", "on")
            if enabled:
                cleanup_expired_events(db_path=db_path, run_type="scheduled")
        except Exception as exc:
            print(f"[SafeWatch] Scheduled retention cleanup failed: {exc}")
        if stop_event.wait(interval_seconds):
            return
