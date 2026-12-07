import os
import json
from fastapi import APIRouter, Query
from app.config import DATA_DIR
from app.db.database import fetch_all, fetch_one
from scripts.evaluate import run_evaluation

router = APIRouter(prefix="/api/reports", tags=["reports"])

@router.get("/evaluation")
def get_evaluation_report(regenerate: bool = False):
    rep_path = DATA_DIR / "evaluation_report.json"
    if not rep_path.exists() or regenerate:
        report = run_evaluation()
        return report

    try:
        with open(rep_path, "r", encoding="utf-8") as f:
            return json.load(f)
    except Exception:
        return run_evaluation()

@router.get("/audit")
def get_audit_logs(limit: int = Query(50), offset: int = Query(0)):
    logs = fetch_all("""
        SELECT * FROM audit_log ORDER BY id DESC LIMIT ? OFFSET ?
    """, (limit, offset))
    total = fetch_one("SELECT COUNT(*) as total FROM audit_log")
    return {
        "logs": logs,
        "total": total["total"] if total else len(logs)
    }
