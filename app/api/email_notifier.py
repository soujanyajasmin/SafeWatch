import os
import smtplib
from datetime import datetime, timezone
from email.message import EmailMessage
from app.config import DATA_DIR
from app.db.database import fetch_one
from app.db.models import log_audit, get_setting

SMTP_HOST = os.getenv("SMTP_HOST", "")
SMTP_PORT = int(os.getenv("SMTP_PORT", "587"))
SMTP_USER = os.getenv("SMTP_USER", "")
SMTP_PASS = os.getenv("SMTP_PASS", "")
SMTP_FROM = os.getenv("SMTP_FROM", "safewatch@localhost")
ALERT_EMAIL_TO = os.getenv("ALERT_EMAIL_TO", "")
OUTBOX_LOG_PATH = DATA_DIR / "email_outbox.log"

def resolve_recipient_email(person_id=None, db_path=None) -> str:
    """Resolves the flat's primary contact email or person's email, falling back to UI setting or ALERT_EMAIL_TO."""
    if person_id:
        person = fetch_one("SELECT email, block, flat_number FROM persons WHERE id = ?", (person_id,), db_path)
        if person:
            if person.get("block") and person.get("flat_number"):
                flat = fetch_one(
                    "SELECT primary_contact_id FROM flats WHERE block = ? AND number = ?",
                    (person["block"], person["flat_number"]),
                    db_path
                )
                if flat and flat.get("primary_contact_id"):
                    contact = fetch_one("SELECT email FROM persons WHERE id = ?", (flat["primary_contact_id"],), db_path)
                    if contact and contact.get("email"):
                        return contact["email"]
            if person.get("email"):
                return person["email"]
    configured = get_setting("alert_email_recipient", "", db_path=db_path)
    return configured or ALERT_EMAIL_TO or "admin@safewatch.local"

def dispatch_email_alert(title: str, details: str, severity: str, snapshot_path: str = "", person_id=None, db_path=None) -> bool:
    """
    Sends an email alert via SMTP (when configured) to the flat's primary contact or admin email,
    writes the RFC-5322 message to data/email_outbox.log for local inspection, and records in audit_log.
    """
    if get_setting("notify_email_enabled", "1", db_path=db_path) != "1":
        return False

    recipient = resolve_recipient_email(person_id=person_id, db_path=db_path)
    now_iso = datetime.now(timezone.utc).isoformat()

    msg = EmailMessage()
    msg["Subject"] = f"[SafeWatch {severity.upper()}] {title}"
    msg["From"] = SMTP_FROM
    msg["To"] = recipient
    msg["Date"] = now_iso
    msg.set_content(
        f"SafeWatch Advisory Security Alert (For Human Review)\n"
        f"----------------------------------------------------\n"
        f"Timestamp : {now_iso}\n"
        f"Title     : {title}\n"
        f"Severity  : {severity}\n"
        f"Details   : {details}\n"
        f"Snapshot  : {snapshot_path}\n"
    )

    sent_smtp = False
    if SMTP_HOST:
        try:
            with smtplib.SMTP(SMTP_HOST, SMTP_PORT, timeout=5) as server:
                if SMTP_USER and SMTP_PASS:
                    server.starttls()
                    server.login(SMTP_USER, SMTP_PASS)
                server.send_message(msg)
                sent_smtp = True
        except Exception:
            sent_smtp = False

    try:
        os.makedirs(os.path.dirname(str(OUTBOX_LOG_PATH)), exist_ok=True)
        with open(OUTBOX_LOG_PATH, "a", encoding="utf-8") as f:
            f.write(str(msg) + "\n" + ("=" * 72) + "\n")
    except Exception:
        pass

    mode = "smtp" if sent_smtp else "local_outbox"
    log_audit("system", "email_alert_dispatched", f"Email alert ({mode}) to {recipient}: {title}", db_path=db_path)
    return True
