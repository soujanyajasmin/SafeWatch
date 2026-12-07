"""
SafeWatch Phase 8 — Smart Notifications & Alert Intelligence Engine
Provides:
  - Intelligent alert classification & numeric priority scoring (0-100)
  - Severity normalization ('critical', 'important', 'info')
  - Duplicate alert suppression & grouping/aggregation within configurable windows
  - User-specific notification preferences (severity threshold, categories, quiet hours, channels)
  - Persistent notification delivery & suppression history (`notification_history`)
"""

from datetime import datetime, timezone
import json
import re
from typing import Any, Callable, Optional

from app.db.database import execute_query, fetch_all, fetch_one

SEVERITY_RANK = {"info": 1, "important": 2, "critical": 3}
VALID_SEVERITIES = ("info", "important", "critical")
VALID_CATEGORIES = ("security", "intrusion", "behavior", "movement", "object", "system", "general")

DEFAULT_PREFERENCES = {
    "min_severity": "important",
    "enabled_categories": ["security", "intrusion", "behavior", "movement", "object"],
    "quiet_hours_start": None,
    "quiet_hours_end": None,
    "allow_critical_in_quiet_hours": True,
    "enable_in_app": True,
    "enable_push": True,
    "enable_email": False,
    "dedup_window_sec": 60,
}

# Event type -> (classification, base_severity, base_priority)
_CLASSIFICATION_RULES = {
    "weapon": ("security", "critical", 98.0),
    "fight": ("behavior", "critical", 95.0),
    "fall": ("behavior", "critical", 92.0),
    "spoof_attempt": ("security", "critical", 90.0),
    "restricted_zone": ("intrusion", "critical", 88.0),
    "unknown_person": ("security", "critical", 85.0),
    "tampering": ("system", "important", 78.0),
    "face_covering": ("security", "important", 74.0),
    "loitering": ("behavior", "important", 70.0),
    "running": ("behavior", "important", 66.0),
    "tripwire_entry": ("movement", "important", 64.0),
    "tripwire_exit": ("movement", "info", 42.0),
    "entry": ("movement", "info", 40.0),
    "exit": ("movement", "info", 38.0),
    "animal": ("object", "info", 35.0),
    "vehicle": ("object", "info", 32.0),
    "object": ("object", "info", 30.0),
    "known_person": ("movement", "info", 20.0),
}

_HHMM_RE = re.compile(r"^([01]\d|2[0-3]):([0-5]\d)$")


def classify_and_prioritize(
    event_type: str,
    confidence: Optional[float] = None,
    details: Optional[str] = None,
    severity_hint: Optional[str] = None,
) -> dict:
    """Computes deterministic alert classification, severity, and priority score (0-100)."""
    ev = (event_type or "general").strip().lower()
    classification, severity, base_priority = _CLASSIFICATION_RULES.get(
        ev, ("general", "important", 55.0)
    )

    # Escalate if details mention potential weapon or critical keywords
    details_l = (details or "").lower()
    if "weapon" in details_l or "knife" in details_l:
        classification = "security"
        severity = "critical"
        base_priority = max(base_priority, 96.0)

    # Respect explicit higher severity hint if valid
    hint = (severity_hint or "").strip().lower()
    if hint in SEVERITY_RANK and SEVERITY_RANK[hint] > SEVERITY_RANK[severity]:
        severity = hint
        if hint == "critical":
            base_priority = max(base_priority, 85.0)
        elif hint == "important":
            base_priority = max(base_priority, 60.0)

    # Small confidence adjustment (-4 to +4) clamped to [0, 100]
    conf_adj = 0.0
    if confidence is not None:
        try:
            c = max(0.0, min(1.0, float(confidence)))
            conf_adj = round((c - 0.5) * 8.0, 2)
        except (TypeError, ValueError):
            conf_adj = 0.0

    priority_score = round(max(0.0, min(100.0, base_priority + conf_adj)), 2)
    return {
        "classification": classification,
        "severity": severity,
        "priority_score": priority_score,
    }


def build_group_key(
    event_type: str,
    camera_id: Optional[int],
    classification: str,
    track_id: Any = None,
) -> str:
    ev = (event_type or "general").strip().lower()
    cam = f"cam{camera_id}" if camera_id is not None else "cam0"
    cls = (classification or "general").strip().lower()
    # Group repeated events of same type & camera (include track only for movement/tripwires if present)
    if track_id is not None and ev in ("tripwire_entry", "tripwire_exit"):
        return f"{cam}:{cls}:{ev}:{track_id}"
    return f"{cam}:{cls}:{ev}"


def _parse_iso(ts: Optional[str]) -> Optional[datetime]:
    if not ts:
        return None
    try:
        dt = datetime.fromisoformat(ts.replace("Z", "+00:00"))
        if dt.tzinfo is None:
            dt = dt.replace(tzinfo=timezone.utc)
        return dt
    except Exception:
        return None


def is_within_quiet_hours(
    now_dt: datetime,
    start_hhmm: Optional[str],
    end_hhmm: Optional[str],
) -> bool:
    if not start_hhmm or not end_hhmm:
        return False
    m1 = _HHMM_RE.match(start_hhmm.strip())
    m2 = _HHMM_RE.match(end_hhmm.strip())
    if not m1 or not m2:
        return False

    start_min = int(m1.group(1)) * 60 + int(m1.group(2))
    end_min = int(m2.group(1)) * 60 + int(m2.group(2))
    cur_min = now_dt.hour * 60 + now_dt.minute

    if start_min == end_min:
        return False
    if start_min < end_min:
        return start_min <= cur_min < end_min
    # Overnight window (e.g., 22:00 to 07:00)
    return cur_min >= start_min or cur_min < end_min


def get_user_notification_preferences(user_id: int, db_path=None) -> dict:
    row = fetch_one(
        "SELECT * FROM notification_preferences WHERE user_id = ?",
        (user_id,),
        db_path,
    )
    if not row:
        return {"user_id": user_id, **DEFAULT_PREFERENCES}

    try:
        cats = json.loads(row.get("enabled_categories_json") or "[]")
        if not isinstance(cats, list):
            cats = list(DEFAULT_PREFERENCES["enabled_categories"])
    except Exception:
        cats = list(DEFAULT_PREFERENCES["enabled_categories"])

    return {
        "user_id": user_id,
        "min_severity": row.get("min_severity") or "important",
        "enabled_categories": cats,
        "quiet_hours_start": row.get("quiet_hours_start"),
        "quiet_hours_end": row.get("quiet_hours_end"),
        "allow_critical_in_quiet_hours": bool(row.get("allow_critical_in_quiet_hours", 1)),
        "enable_in_app": bool(row.get("enable_in_app", 1)),
        "enable_push": bool(row.get("enable_push", 1)),
        "enable_email": bool(row.get("enable_email", 0)),
        "dedup_window_sec": int(row.get("dedup_window_sec", 60)),
        "updated_at": row.get("updated_at"),
    }


def update_user_notification_preferences(user_id: int, updates: dict, db_path=None) -> dict:
    current = get_user_notification_preferences(user_id, db_path)

    min_sev = str(updates.get("min_severity", current["min_severity"])).strip().lower()
    if min_sev not in VALID_SEVERITIES:
        raise ValueError(f"min_severity must be one of {VALID_SEVERITIES}")

    cats = updates.get("enabled_categories", current["enabled_categories"])
    if not isinstance(cats, list) or not all(isinstance(c, str) for c in cats):
        raise ValueError("enabled_categories must be a list of category strings")
    clean_cats = [c.strip().lower() for c in cats if c.strip().lower() in VALID_CATEGORIES]

    q_start = updates.get("quiet_hours_start", current["quiet_hours_start"])
    q_end = updates.get("quiet_hours_end", current["quiet_hours_end"])
    for label, val in (("quiet_hours_start", q_start), ("quiet_hours_end", q_end)):
        if val is not None and str(val).strip() != "":
            if not _HHMM_RE.match(str(val).strip()):
                raise ValueError(f"{label} must be formatted as HH:MM (24-hour)")
        else:
            if label == "quiet_hours_start":
                q_start = None
            else:
                q_end = None

    dedup_sec = int(updates.get("dedup_window_sec", current["dedup_window_sec"]))
    if dedup_sec < 0 or dedup_sec > 3600:
        raise ValueError("dedup_window_sec must be between 0 and 3600")

    allow_crit = 1 if updates.get("allow_critical_in_quiet_hours", current["allow_critical_in_quiet_hours"]) else 0
    en_in_app = 1 if updates.get("enable_in_app", current["enable_in_app"]) else 0
    en_push = 1 if updates.get("enable_push", current["enable_push"]) else 0
    en_email = 1 if updates.get("enable_email", current["enable_email"]) else 0

    now = datetime.now(timezone.utc).isoformat()
    execute_query(
        """
        INSERT INTO notification_preferences (
            user_id, min_severity, enabled_categories_json,
            quiet_hours_start, quiet_hours_end, allow_critical_in_quiet_hours,
            enable_in_app, enable_push, enable_email, dedup_window_sec, updated_at
        ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
        ON CONFLICT(user_id) DO UPDATE SET
            min_severity = excluded.min_severity,
            enabled_categories_json = excluded.enabled_categories_json,
            quiet_hours_start = excluded.quiet_hours_start,
            quiet_hours_end = excluded.quiet_hours_end,
            allow_critical_in_quiet_hours = excluded.allow_critical_in_quiet_hours,
            enable_in_app = excluded.enable_in_app,
            enable_push = excluded.enable_push,
            enable_email = excluded.enable_email,
            dedup_window_sec = excluded.dedup_window_sec,
            updated_at = excluded.updated_at
        """,
        (
            user_id,
            min_sev,
            json.dumps(clean_cats),
            q_start,
            q_end,
            allow_crit,
            en_in_app,
            en_push,
            en_email,
            dedup_sec,
            now,
        ),
        db_path,
    )
    return get_user_notification_preferences(user_id, db_path)


def evaluate_user_preference(
    prefs: dict,
    severity: str,
    classification: str,
    now_dt: Optional[datetime] = None,
) -> tuple[bool, Optional[str]]:
    """Returns (should_notify, suppression_reason)."""
    now_dt = now_dt or datetime.now(timezone.utc)
    sev_rank = SEVERITY_RANK.get(severity, 2)
    min_rank = SEVERITY_RANK.get(prefs.get("min_severity", "important"), 2)

    if sev_rank < min_rank:
        return False, "below_min_severity"

    enabled_cats = prefs.get("enabled_categories") or []
    if enabled_cats and classification not in enabled_cats and classification != "general":
        return False, "category_disabled"

    if is_within_quiet_hours(now_dt, prefs.get("quiet_hours_start"), prefs.get("quiet_hours_end")):
        if not (severity == "critical" and prefs.get("allow_critical_in_quiet_hours", True)):
            return False, "quiet_hours"

    return True, None


def process_intelligent_alert(
    payload: dict,
    db_path=None,
    live_publisher: Optional[Callable[[dict], Any]] = None,
    push_sender: Optional[Callable[[dict, Any], Any]] = None,
    user_id: Optional[int] = None,
    dedup_window_sec: Optional[int] = None,
    now_dt: Optional[datetime] = None,
) -> dict:
    """
    Central Phase 8 Alert Intelligence Pipeline:
      1. Classifies and assigns numeric priority score.
      2. Checks for duplicate active alerts within the deduplication window and aggregates them.
      3. Evaluates user preferences (severity threshold, category filter, quiet hours).
      4. Records delivery/suppression outcome in `notification_history`.
      5. Dispatches non-suppressed alerts via SSE (`live_publisher`) and FCM (`push_sender`).
    """
    now_dt = now_dt or datetime.now(timezone.utc)
    now_iso = now_dt.isoformat()

    event_type = payload.get("type") or "general"
    confidence = payload.get("confidence")
    details = payload.get("details") or ""
    camera_id = payload.get("camera_id")
    track_id = payload.get("track_id")
    alert_id = payload.get("alert_id")
    event_id = payload.get("event_id")
    title = str(payload.get("title") or f"SafeWatch Alert: {event_type}")

    intel = classify_and_prioritize(
        event_type=event_type,
        confidence=confidence,
        details=details,
        severity_hint=payload.get("severity"),
    )
    classification = intel["classification"]
    severity = intel["severity"]
    priority_score = intel["priority_score"]
    group_key = build_group_key(event_type, camera_id, classification, track_id)

    prefs = get_user_notification_preferences(user_id, db_path) if user_id is not None else dict(DEFAULT_PREFERENCES)
    effective_dedup = int(dedup_window_sec if dedup_window_sec is not None else prefs.get("dedup_window_sec", 60))

    # 1. Duplicate suppression & alert aggregation check
    suppressed_reason = None
    grouped_alert_id = alert_id
    occurrence_count = 1

    if effective_dedup > 0:
        existing = fetch_one(
            """
            SELECT id, occurrence_count, last_seen_at, created_at
            FROM alerts
            WHERE group_key = ? AND status = 'active' AND (? IS NULL OR id != ?)
            ORDER BY id DESC LIMIT 1
            """,
            (group_key, alert_id, alert_id),
            db_path,
        )
        if existing:
            ref_dt = _parse_iso(existing.get("last_seen_at") or existing.get("created_at"))
            if ref_dt is not None and (now_dt - ref_dt).total_seconds() <= effective_dedup:
                occurrence_count = int(existing.get("occurrence_count") or 1) + 1
                grouped_alert_id = existing["id"]
                execute_query(
                    "UPDATE alerts SET occurrence_count = ?, last_seen_at = ?, priority_score = MAX(priority_score, ?) WHERE id = ?",
                    (occurrence_count, now_iso, priority_score, grouped_alert_id),
                    db_path,
                )
                if alert_id is not None and alert_id != grouped_alert_id:
                    execute_query(
                        "UPDATE alerts SET status = 'suppressed', group_key = ?, classification = ?, priority_score = ?, last_seen_at = ? WHERE id = ?",
                        (group_key, classification, priority_score, now_iso, alert_id),
                        db_path,
                    )
                suppressed_reason = "duplicate_suppressed"

    # Update primary alert metadata if not duplicate-merged
    if suppressed_reason is None and alert_id is not None:
        execute_query(
            """
            UPDATE alerts
            SET severity = ?, priority_score = ?, group_key = ?, classification = ?,
                occurrence_count = COALESCE(occurrence_count, 1), last_seen_at = ?
            WHERE id = ?
            """,
            (severity, priority_score, group_key, classification, now_iso, alert_id),
            db_path,
        )

    # 2. User preference check (if not already duplicate-suppressed)
    if suppressed_reason is None and user_id is not None:
        allowed, pref_reason = evaluate_user_preference(prefs, severity, classification, now_dt)
        if not allowed:
            suppressed_reason = pref_reason

    enriched = {
        **payload,
        "alert_id": grouped_alert_id,
        "severity": severity,
        "classification": classification,
        "priority_score": priority_score,
        "group_key": group_key,
        "occurrence_count": occurrence_count,
        "suppressed": suppressed_reason is not None,
        "suppressed_reason": suppressed_reason,
    }

    delivery_status = "suppressed" if suppressed_reason else "delivered"

    # 3. Record notification history
    execute_query(
        """
        INSERT INTO notification_history (
            alert_id, event_id, user_id, channel, severity, priority_score,
            classification, group_key, occurrence_count, title, message,
            delivery_status, suppressed_reason, created_at
        ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
        """,
        (
            grouped_alert_id,
            event_id,
            user_id,
            "in_app",
            severity,
            priority_score,
            classification,
            group_key,
            occurrence_count,
            title,
            details,
            delivery_status,
            suppressed_reason,
            now_iso,
        ),
        db_path,
    )

    # 4. Real-time dispatch when not suppressed
    if suppressed_reason is None:
        if live_publisher is not None and prefs.get("enable_in_app", True):
            try:
                live_publisher(enriched)
            except Exception:
                pass
        if push_sender is not None and prefs.get("enable_push", True):
            try:
                push_sender(enriched, db_path)
            except Exception:
                pass

    return enriched


def get_grouped_alerts(
    status: str = "active",
    severity: Optional[str] = None,
    limit: int = 50,
    db_path=None,
) -> list[dict]:
    query = """
        SELECT
            COALESCE(a.group_key, 'alert_' || a.id) AS group_key,
            MAX(a.id) AS latest_alert_id,
            MAX(a.priority_score) AS max_priority_score,
            a.severity,
            a.classification,
            SUM(COALESCE(a.occurrence_count, 1)) AS total_occurrences,
            COUNT(*) AS alert_records,
            MAX(COALESCE(a.last_seen_at, a.created_at)) AS last_seen_at,
            MIN(a.created_at) AS first_seen_at,
            e.type,
            e.camera_id,
            c.name AS camera_name,
            MAX(e.details) AS latest_details
        FROM alerts a
        JOIN events e ON a.event_id = e.id
        LEFT JOIN cameras c ON e.camera_id = c.id
        WHERE a.status != 'suppressed'
    """
    params: list[Any] = []
    if status and status != "all":
        query += " AND a.status = ?"
        params.append(status)
    if severity and severity != "all":
        query += " AND a.severity = ?"
        params.append(severity)

    query += """
        GROUP BY COALESCE(a.group_key, 'alert_' || a.id), a.severity, a.classification, e.type, e.camera_id, c.name
        ORDER BY max_priority_score DESC, latest_alert_id DESC
        LIMIT ?
    """
    params.append(limit)
    return fetch_all(query, tuple(params), db_path)


def get_notification_history(
    user_id: Optional[int] = None,
    severity: Optional[str] = None,
    delivery_status: Optional[str] = None,
    limit: int = 50,
    offset: int = 0,
    db_path=None,
) -> dict:
    where = ["1=1"]
    params: list[Any] = []
    if user_id is not None:
        where.append("(user_id IS NULL OR user_id = ?)")
        params.append(user_id)
    if severity and severity != "all":
        where.append("severity = ?")
        params.append(severity)
    if delivery_status and delivery_status != "all":
        where.append("delivery_status = ?")
        params.append(delivery_status)

    where_sql = " AND ".join(where)
    rows = fetch_all(
        f"SELECT * FROM notification_history WHERE {where_sql} ORDER BY id DESC LIMIT ? OFFSET ?",
        tuple(params + [limit, offset]),
        db_path,
    )
    cnt = fetch_one(
        f"SELECT COUNT(*) as total FROM notification_history WHERE {where_sql}",
        tuple(params),
        db_path,
    )
    return {"history": rows, "total": int(cnt["total"]) if cnt else len(rows)}
