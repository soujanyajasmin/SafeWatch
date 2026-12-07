"""
SafeWatch Phase 11 — Remote Access, Deployment Readiness & Online Database Backup/Recovery
Provides:
  - Consistent online SQLite backup via `sqlite3.Connection.backup()` (safe under live WAL writes)
  - Verified database restore utility with integrity check
  - Deployment security & configuration readiness report (`get_deployment_readiness`)
"""

from datetime import datetime, timezone
import os
from pathlib import Path
import sqlite3
from typing import Optional

from app.config import (
    BACKUPS_DIR,
    DB_PATH,
    DEFAULT_DEV_SECRET_KEY,
    SAFEWATCH_ENV,
    SECRET_KEY,
)
from app.db.database import fetch_one


def create_database_backup(
    db_path=None,
    backups_dir: Optional[Path] = None,
    label: str = "manual",
) -> dict:
    """Creates a consistent online SQLite snapshot using the native SQLite backup API."""
    src_path = Path(db_path or DB_PATH)
    if not src_path.exists():
        raise FileNotFoundError(f"Database file not found: {src_path}")

    target_dir = Path(backups_dir) if backups_dir else BACKUPS_DIR
    target_dir.mkdir(parents=True, exist_ok=True)

    ts = datetime.now(timezone.utc).strftime("%Y%m%d_%H%M%S")
    safe_label = "".join(ch if ch.isalnum() or ch in ("-", "_") else "_" for ch in (label or "manual"))[:24]
    filename = f"safewatch_backup_{ts}_{safe_label}.db"
    dst_path = target_dir / filename

    src_conn = sqlite3.connect(str(src_path), timeout=30.0)
    dst_conn = sqlite3.connect(str(dst_path), timeout=30.0)
    try:
        src_conn.backup(dst_conn)
        integrity = dst_conn.execute("PRAGMA integrity_check").fetchone()[0]
    finally:
        dst_conn.close()
        src_conn.close()

    if integrity != "ok":
        dst_path.unlink(missing_ok=True)
        raise RuntimeError(f"Backup failed SQLite integrity check: {integrity}")

    return {
        "success": True,
        "filename": filename,
        "path": str(dst_path),
        "size_bytes": dst_path.stat().st_size,
        "size_mb": round(dst_path.stat().st_size / (1024 ** 2), 2),
        "integrity": integrity,
        "created_at": datetime.now(timezone.utc).isoformat(),
    }


def list_database_backups(backups_dir: Optional[Path] = None) -> list[dict]:
    target_dir = Path(backups_dir) if backups_dir else BACKUPS_DIR
    if not target_dir.exists():
        return []
    files = sorted(
        (p for p in target_dir.glob("*.db") if p.is_file()),
        key=lambda p: p.stat().st_mtime,
        reverse=True,
    )
    return [
        {
            "filename": p.name,
            "size_bytes": p.stat().st_size,
            "size_mb": round(p.stat().st_size / (1024 ** 2), 2),
            "modified_at": datetime.fromtimestamp(p.stat().st_mtime, tz=timezone.utc).isoformat(),
        }
        for p in files
    ]


def restore_database_backup(backup_path: Path, target_db_path: Path) -> dict:
    """Restores a verified SQLite backup file safely into `target_db_path`."""
    src = Path(backup_path)
    dst = Path(target_db_path)
    if not src.exists():
        raise FileNotFoundError(f"Backup file not found: {src}")

    # Verify source backup integrity before touching destination
    check_conn = sqlite3.connect(str(src), timeout=15.0)
    try:
        integrity = check_conn.execute("PRAGMA integrity_check").fetchone()[0]
    finally:
        check_conn.close()

    if integrity != "ok":
        raise ValueError(f"Backup integrity check failed: {integrity}")

    src_conn = sqlite3.connect(str(src), timeout=30.0)
    dst_conn = sqlite3.connect(str(dst), timeout=30.0)
    try:
        src_conn.backup(dst_conn)
    finally:
        dst_conn.close()
        src_conn.close()

    return {
        "success": True,
        "restored_from": str(src),
        "target_db": str(dst),
        "integrity": integrity,
        "restored_at": datetime.now(timezone.utc).isoformat(),
    }


def get_deployment_readiness(db_path=None, backups_dir: Optional[Path] = None) -> dict:
    """Evaluates security and operational readiness for remote HTTPS production deployment."""
    env_mode = os.getenv("SAFEWATCH_ENV", SAFEWATCH_ENV).strip().lower()
    active_secret = os.getenv("SECRET_KEY", SECRET_KEY)
    using_default_secret = active_secret == DEFAULT_DEV_SECRET_KEY or len(active_secret) < 24
    trusted_origins = [o.strip() for o in os.getenv("TRUSTED_ORIGINS", "").split(",") if o.strip()]
    has_https_origin = any(o.startswith("https://") for o in trusted_origins)
    backups = list_database_backups(backups_dir)

    admin_row = fetch_one("SELECT must_change_password FROM users WHERE LOWER(role) = 'admin' LIMIT 1", (), db_path)
    admin_pwd_changed = not bool(admin_row["must_change_password"]) if admin_row else True

    checks = [
        {
            "id": "secret_key_hardened",
            "passed": not using_default_secret,
            "severity": "critical",
            "message": "Strong non-default SECRET_KEY configured" if not using_default_secret else "Set a unique >=24-char SECRET_KEY before production exposure",
        },
        {
            "id": "production_env",
            "passed": env_mode == "production",
            "severity": "warning",
            "message": f"SAFEWATCH_ENV={env_mode}",
        },
        {
            "id": "https_trusted_origin",
            "passed": has_https_origin,
            "severity": "warning",
            "message": "HTTPS origin configured in TRUSTED_ORIGINS" if has_https_origin else "Configure TRUSTED_ORIGINS with your HTTPS domain for remote access",
        },
        {
            "id": "admin_credentials_rotated",
            "passed": admin_pwd_changed,
            "severity": "important",
            "message": "Admin password rotated" if admin_pwd_changed else "Rotate default admin password before remote exposure",
        },
        {
            "id": "database_backup_present",
            "passed": len(backups) > 0,
            "severity": "info",
            "message": f"{len(backups)} database backup(s) available" if backups else "Create an initial online database backup",
        },
    ]

    critical_ready = all(c["passed"] for c in checks if c["severity"] == "critical")
    all_ready = all(c["passed"] for c in checks)
    return {
        "environment": env_mode,
        "ready_for_remote_production": all_ready,
        "critical_checks_passed": critical_ready,
        "backups_count": len(backups),
        "checks": checks,
    }
