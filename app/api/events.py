import io
import csv
from datetime import datetime, timezone, timedelta
from fastapi import APIRouter, HTTPException, Query, Response
from app.db.database import fetch_all, fetch_one
from app.db.models import log_audit

router = APIRouter(prefix="/api/events", tags=["events"])

@router.get("")
def list_events(
    timeframe: str = Query("all"),
    category: str = Query("all"),
    search: str = Query(""),
    custom_start: str = Query(""),
    custom_end: str = Query(""),
    limit: int = Query(50),
    offset: int = Query(0)
):
    query = """
        SELECT e.*, c.name as camera_name
        FROM events e
        LEFT JOIN cameras c ON e.camera_id = c.id
        WHERE 1=1
    """
    params = []

    # Timeframe filter
    now = datetime.now(timezone.utc)
    if timeframe == "today":
        start_of_day = now.replace(hour=0, minute=0, second=0, microsecond=0).isoformat()
        query += " AND e.timestamp >= ?"
        params.append(start_of_day)
    elif timeframe == "yesterday":
        yesterday_start = (now - timedelta(days=1)).replace(hour=0, minute=0, second=0, microsecond=0).isoformat()
        today_start = now.replace(hour=0, minute=0, second=0, microsecond=0).isoformat()
        query += " AND e.timestamp >= ? AND e.timestamp < ?"
        params.extend([yesterday_start, today_start])
    elif timeframe == "week":
        week_start = (now - timedelta(days=7)).isoformat()
        query += " AND e.timestamp >= ?"
        params.append(week_start)
    elif timeframe == "custom":
        try:
            start_date = datetime.fromisoformat(custom_start).replace(tzinfo=timezone.utc)
            end_date = datetime.fromisoformat(custom_end).replace(tzinfo=timezone.utc) + timedelta(days=1)
            if end_date <= start_date:
                raise ValueError
        except (TypeError, ValueError):
            raise HTTPException(status_code=400, detail="Custom date range must include valid start and end dates in order")
        query += " AND e.timestamp >= ? AND e.timestamp < ?"
        params.extend([start_date.isoformat(), end_date.isoformat()])

    # Category filter
    if category == "unknown":
        query += " AND e.type = 'unknown_person'"
    elif category == "people":
        query += " AND e.type IN ('unknown_person', 'known_person', 'loitering', 'running', 'restricted_zone', 'fall', 'fight', 'face_covering')"
    elif category == "vehicles":
        query += " AND e.type = 'vehicle'"
    elif category == "animals":
        query += " AND e.type = 'animal'"
    elif category == "objects":
        query += " AND e.type = 'object'"

    # Search filter
    if search:
        query += " AND (e.details LIKE ? OR e.type LIKE ? OR c.name LIKE ?)"
        s_term = f"%{search}%"
        params.extend([s_term, s_term, s_term])

    query += " ORDER BY e.id DESC LIMIT ? OFFSET ?"
    params.extend([limit, offset])

    events = fetch_all(query, tuple(params))
    return {"events": events}

@router.get("/export/csv")
def export_events_csv(timeframe: str = Query("all"), category: str = Query("all")):
    query = """
        SELECT e.id, e.type, e.camera_id, c.name as camera_name, e.track_id, e.confidence, e.snapshot_path, e.timestamp, e.status, e.details
        FROM events e
        LEFT JOIN cameras c ON e.camera_id = c.id
        ORDER BY e.id DESC
    """
    rows = fetch_all(query)
    log_audit("admin", "events_exported", f"Exported {len(rows)} events to CSV")

    output = io.StringIO()
    writer = csv.writer(output)
    writer.writerow(["Event ID", "Type", "Camera ID", "Camera Name", "Track ID", "Confidence", "Snapshot Path", "Timestamp", "Status", "Details"])

    for r in rows:
        writer.writerow([
            r["id"], r["type"], r["camera_id"], r["camera_name"], r["track_id"],
            f"{r['confidence']:.2f}", r["snapshot_path"], r["timestamp"], r["status"], r["details"]
        ])

    csv_data = output.getvalue()
    return Response(
        content=csv_data,
        media_type="text/csv",
        headers={"Content-Disposition": "attachment; filename=safewatch_events_export.csv"}
    )

@router.get("/{event_id}")
def get_event(event_id: int):
    event = fetch_one("""
        SELECT e.*, c.name as camera_name
        FROM events e
        LEFT JOIN cameras c ON e.camera_id = c.id
        WHERE e.id = ?
    """, (event_id,))
    if not event:
        raise HTTPException(status_code=404, detail="Event not found")
    return {"event": event}
