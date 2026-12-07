"""
SafeWatch Phase 10 — Performance Optimization, Health Monitoring & Reliability Engine
Provides:
  - CameraHealthSupervisor: exponential-backoff failure recovery & circuit-breaker telemetry
  - BackgroundTaskManager: registry & heartbeat tracking for background services
  - ErrorRingBuffer: bounded thread-safe diagnostic error log (zero unbounded memory growth)
  - Database latency & schema health probe
  - Liveness (`/api/health`) and full authenticated diagnostics (`/api/diagnostics/system`)
"""

from collections import deque
from datetime import datetime, timezone
import os
from pathlib import Path
import platform
import sqlite3
import threading
import time
from typing import Any, Optional

from app.config import DB_PATH

_PROCESS_START_MONOTONIC = time.monotonic()
_PROCESS_START_ISO = datetime.now(timezone.utc).isoformat()


class ErrorRingBuffer:
    """Bounded thread-safe ring buffer for recent system errors."""

    def __init__(self, max_entries: int = 50):
        self._lock = threading.Lock()
        self._entries: deque[dict] = deque(maxlen=max_entries)

    def record(self, source: str, message: str, detail: Optional[str] = None) -> None:
        with self._lock:
            self._entries.append({
                "timestamp": datetime.now(timezone.utc).isoformat(),
                "source": source,
                "message": str(message),
                "detail": str(detail) if detail else None,
            })

    def list_recent(self, limit: int = 20) -> list[dict]:
        with self._lock:
            items = list(self._entries)
        return list(reversed(items[-limit:]))

    def clear(self) -> None:
        with self._lock:
            self._entries.clear()


class CameraHealthSupervisor:
    """Tracks per-camera stream health and computes exponential-backoff retry windows."""

    def __init__(self, base_backoff_sec: float = 2.0, max_backoff_sec: float = 60.0):
        self.base_backoff_sec = float(base_backoff_sec)
        self.max_backoff_sec = float(max_backoff_sec)
        self._lock = threading.Lock()
        self._cameras: dict[int, dict[str, Any]] = {}

    def record_success(self, camera_id: int, now: Optional[float] = None) -> dict:
        ts = now if now is not None else time.monotonic()
        with self._lock:
            entry = self._cameras.setdefault(camera_id, {
                "camera_id": camera_id,
                "consecutive_failures": 0,
                "total_failures": 0,
                "total_recoveries": 0,
                "status": "healthy",
                "next_retry_at": 0.0,
                "last_error": None,
                "last_healthy_at": ts,
            })
            if entry["consecutive_failures"] > 0:
                entry["total_recoveries"] += 1
            entry["consecutive_failures"] = 0
            entry["status"] = "healthy"
            entry["next_retry_at"] = 0.0
            entry["last_error"] = None
            entry["last_healthy_at"] = ts
            return dict(entry)

    def record_failure(self, camera_id: int, error: str = "stream_read_failed", now: Optional[float] = None) -> dict:
        ts = now if now is not None else time.monotonic()
        with self._lock:
            entry = self._cameras.setdefault(camera_id, {
                "camera_id": camera_id,
                "consecutive_failures": 0,
                "total_failures": 0,
                "total_recoveries": 0,
                "status": "healthy",
                "next_retry_at": 0.0,
                "last_error": None,
                "last_healthy_at": None,
            })
            entry["consecutive_failures"] += 1
            entry["total_failures"] += 1
            backoff = min(self.max_backoff_sec, self.base_backoff_sec * (2 ** (entry["consecutive_failures"] - 1)))
            entry["next_retry_at"] = ts + backoff
            entry["last_error"] = str(error)
            entry["status"] = "degraded" if entry["consecutive_failures"] >= 3 else "recovering"
            return {**entry, "backoff_sec": backoff}

    def should_retry(self, camera_id: int, now: Optional[float] = None) -> bool:
        ts = now if now is not None else time.monotonic()
        with self._lock:
            entry = self._cameras.get(camera_id)
            if not entry:
                return True
            return ts >= float(entry.get("next_retry_at", 0.0))

    def snapshot(self) -> list[dict]:
        with self._lock:
            return [
                {
                    "camera_id": cid,
                    "status": info["status"],
                    "consecutive_failures": info["consecutive_failures"],
                    "total_failures": info["total_failures"],
                    "total_recoveries": info["total_recoveries"],
                    "last_error": info["last_error"],
                }
                for cid, info in sorted(self._cameras.items())
            ]


class BackgroundTaskManager:
    """Tracks registered background worker tasks, heartbeats, and lifecycle state."""

    def __init__(self):
        self._lock = threading.Lock()
        self._tasks: dict[str, dict[str, Any]] = {}

    def register(self, name: str, status: str = "running") -> None:
        now = datetime.now(timezone.utc).isoformat()
        with self._lock:
            self._tasks[name] = {
                "name": name,
                "status": status,
                "started_at": now,
                "last_heartbeat": now,
                "failure_count": 0,
                "last_error": None,
            }

    def heartbeat(self, name: str, status: str = "running") -> None:
        now = datetime.now(timezone.utc).isoformat()
        with self._lock:
            if name not in self._tasks:
                self._tasks[name] = {
                    "name": name,
                    "status": status,
                    "started_at": now,
                    "last_heartbeat": now,
                    "failure_count": 0,
                    "last_error": None,
                }
            else:
                self._tasks[name]["status"] = status
                self._tasks[name]["last_heartbeat"] = now

    def record_error(self, name: str, error: str) -> None:
        now = datetime.now(timezone.utc).isoformat()
        with self._lock:
            task = self._tasks.setdefault(name, {
                "name": name,
                "status": "degraded",
                "started_at": now,
                "last_heartbeat": now,
                "failure_count": 0,
                "last_error": None,
            })
            task["status"] = "degraded"
            task["failure_count"] += 1
            task["last_error"] = str(error)
            task["last_heartbeat"] = now

    def mark_stopped(self, name: str) -> None:
        with self._lock:
            if name in self._tasks:
                self._tasks[name]["status"] = "stopped"

    def list_tasks(self) -> list[dict]:
        with self._lock:
            return [dict(v) for v in self._tasks.values()]


# Shared singletons
error_ring_buffer = ErrorRingBuffer(max_entries=50)
camera_supervisor = CameraHealthSupervisor()
background_tasks = BackgroundTaskManager()


def check_database_health(db_path=None) -> dict:
    target = Path(db_path or DB_PATH)
    t0 = time.perf_counter()
    try:
        conn = sqlite3.connect(str(target), timeout=5.0)
        try:
            conn.execute("SELECT 1").fetchone()
            mig = conn.execute("SELECT MAX(version) FROM schema_migrations").fetchone()
            idx_count = conn.execute(
                "SELECT COUNT(*) FROM sqlite_master WHERE type='index' AND name NOT LIKE 'sqlite_%'"
            ).fetchone()[0]
            journal_mode = conn.execute("PRAGMA journal_mode").fetchone()[0]
        finally:
            conn.close()
        latency_ms = round((time.perf_counter() - t0) * 1000.0, 2)
        wal_path = Path(str(target) + "-wal")
        return {
            "ok": True,
            "latency_ms": latency_ms,
            "schema_version": int(mig[0]) if mig and mig[0] is not None else 0,
            "custom_index_count": int(idx_count),
            "journal_mode": str(journal_mode),
            "db_size_mb": round(target.stat().st_size / (1024 ** 2), 2) if target.exists() else 0.0,
            "wal_size_mb": round(wal_path.stat().st_size / (1024 ** 2), 2) if wal_path.exists() else 0.0,
        }
    except Exception as exc:
        return {
            "ok": False,
            "error": str(exc),
            "latency_ms": round((time.perf_counter() - t0) * 1000.0, 2),
        }


def get_liveness_status(db_path=None) -> dict:
    db = check_database_health(db_path)
    return {
        "status": "ok" if db["ok"] else "degraded",
        "service": "SafeWatch",
        "uptime_sec": round(time.monotonic() - _PROCESS_START_MONOTONIC, 2),
        "started_at": _PROCESS_START_ISO,
        "db_ok": db["ok"],
        "db_latency_ms": db["latency_ms"],
        "schema_version": db.get("schema_version", 0),
    }


def _collect_resource_metrics() -> dict:
    metrics: dict[str, Any] = {
        "pid": os.getpid(),
        "active_threads": threading.active_count(),
        "python_version": platform.python_version(),
        "platform": platform.system(),
    }
    try:
        import psutil
        proc = psutil.Process(os.getpid())
        metrics["memory_rss_mb"] = round(proc.memory_info().rss / (1024 ** 2), 2)
        metrics["cpu_percent"] = round(proc.cpu_percent(interval=None), 2)
    except Exception:
        metrics["memory_rss_mb"] = None
        metrics["cpu_percent"] = None
    return metrics


def get_system_diagnostics(pipeline=None, db_path=None) -> dict:
    db = check_database_health(db_path)
    pipe_info: dict[str, Any] = {"running": False}
    if pipeline is not None:
        pipe_info = {
            "running": bool(getattr(pipeline, "is_running", False)),
            "fps": round(float(getattr(pipeline, "fps", 0.0)), 2),
            "latency_ms": round(float(getattr(pipeline, "latency_ms", 0.0)), 2),
            "detector": (
                pipeline.optional_detectors.get_status()
                if hasattr(pipeline, "optional_detectors") and pipeline.optional_detectors
                else None
            ),
        }

    return {
        "status": "ok" if db["ok"] else "degraded",
        "uptime_sec": round(time.monotonic() - _PROCESS_START_MONOTONIC, 2),
        "started_at": _PROCESS_START_ISO,
        "database": db,
        "resources": _collect_resource_metrics(),
        "pipeline": pipe_info,
        "camera_supervisor": camera_supervisor.snapshot(),
        "background_tasks": background_tasks.list_tasks(),
        "recent_errors": error_ring_buffer.list_recent(limit=20),
    }
