from datetime import datetime, timezone
from fastapi import APIRouter, HTTPException, Query, Request
from app.db.database import fetch_all, fetch_one, execute_query
from app.db.models import log_audit, get_user_by_id

router = APIRouter(prefix="/api/alerts", tags=["alerts"])

@router.get("")
def list_alerts(tab: str = Query("all"), status: str = Query("all")):
    query = """
        SELECT a.*, e.type, e.camera_id, c.name as camera_name, e.track_id,
               e.confidence, e.snapshot_path, e.details
        FROM alerts a
        JOIN events e ON a.event_id = e.id
        LEFT JOIN cameras c ON e.camera_id = c.id
        WHERE 1=1
    """
    params = []

    # Tab filter: all / important / info
    if tab == "important":
        query += " AND a.severity IN ('important', 'critical')"
    elif tab == "info":
        query += " AND a.severity = 'info'"

    # Status filter
    if status != "all":
        query += " AND a.status = ?"
        params.append(status)

    query += " ORDER BY a.id DESC LIMIT 100"
    alerts = fetch_all(query, tuple(params))
    return {"alerts": alerts}

@router.post("/{alert_id}/acknowledge")
def acknowledge_alert(alert_id: int, request: Request):
    alert = fetch_one("SELECT * FROM alerts WHERE id = ?", (alert_id,))
    if not alert:
        raise HTTPException(status_code=404, detail="Alert not found")

    cookie = request.cookies.get("safewatch_session")
    username = "admin"
    if cookie:
        user_id = int(cookie.split(":")[0])
        user = get_user_by_id(user_id)
        if user:
            username = user["username"]

    now = datetime.now(timezone.utc).isoformat()
    execute_query("""
        UPDATE alerts
        SET status = 'acknowledged', acknowledged_by = ?, acknowledged_at = ?
        WHERE id = ?
    """, (username, now, alert_id))

    execute_query("""
        UPDATE events SET status = 'acknowledged' WHERE id = ?
    """, (alert["event_id"],))

    log_audit(username, "alert_acknowledged", f"Acknowledged alert #{alert_id}")
    return {"success": True, "message": f"Alert #{alert_id} acknowledged by {username}"}

@router.post("/{alert_id}/resolve")
def resolve_alert(alert_id: int, request: Request):
    alert = fetch_one("SELECT * FROM alerts WHERE id = ?", (alert_id,))
    if not alert:
        raise HTTPException(status_code=404, detail="Alert not found")

    cookie = request.cookies.get("safewatch_session")
    username = "admin"
    if cookie:
        user_id = int(cookie.split(":")[0])
        user = get_user_by_id(user_id)
        if user:
            username = user["username"]

    now = datetime.now(timezone.utc).isoformat()
    execute_query("""
        UPDATE alerts
        SET status = 'resolved', resolved_by = ?, resolved_at = ?
        WHERE id = ?
    """, (username, now, alert_id))

    execute_query("""
        UPDATE events SET status = 'resolved' WHERE id = ?
    """, (alert["event_id"],))

    log_audit(username, "alert_resolved", f"Resolved alert #{alert_id}")
    return {"success": True, "message": f"Alert #{alert_id} marked as resolved"}

@router.get("/active/count")
def get_active_count():
    row = fetch_one("SELECT COUNT(*) as count FROM alerts WHERE status = 'active'")
    return {"active_count": row["count"] if row else 0}
