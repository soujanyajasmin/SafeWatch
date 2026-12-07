"""
SafeWatch Phase 11 — Remote Access & Deployment Test Suite
Validates:
  1. HTTP security headers (X-Content-Type-Options, X-Frame-Options, Referrer-Policy, HSTS over HTTPS)
  2. Production WSGI entrypoint (`wsgi.py`) importability and Werkzeug ProxyFix wrapping
  3. Online SQLite backup (`create_database_backup`) integrity check & verified restore (`restore_database_backup`)
  4. Deployment readiness report (`GET /api/deployment/readiness`) & backup API RBAC enforcement
  5. Deployment artifacts present and valid (Dockerfile, docker-compose.yml, nginx.conf, .env.production.example, safewatch.service)
"""

from datetime import datetime, timezone
from pathlib import Path
import sqlite3
import sys
import pytest

ROOT_DIR = Path(__file__).resolve().parent.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from app.flask_app import flask_app
from app.db.models import init_schema
from app.db.migrations import run_migrations
from app.db.database import execute_query
from app.api.auth import generate_auth_token
from app.api.deployment import (
    create_database_backup,
    get_deployment_readiness,
    list_database_backups,
    restore_database_backup,
)


@pytest.fixture
def isolated_p11(tmp_path, monkeypatch):
    db_path = tmp_path / "test_phase11.db"
    backups_dir = tmp_path / "backups"
    init_schema(str(db_path))
    run_migrations(str(db_path))

    monkeypatch.setattr("app.db.database.DB_PATH", str(db_path))
    monkeypatch.setattr("app.config.DB_PATH", str(db_path))
    monkeypatch.setattr("app.api.flask_api.DB_PATH", str(db_path))
    monkeypatch.setattr("app.api.deployment.DB_PATH", str(db_path))
    monkeypatch.setattr("app.api.deployment.BACKUPS_DIR", backups_dir)

    now = datetime.now(timezone.utc).isoformat()
    execute_query(
        "INSERT INTO users (id, username, password_hash, role, must_change_password, created_at) VALUES (1, 'Admin', 'h', 'admin', 0, ?)",
        (now,),
        db_path=str(db_path),
    )
    execute_query(
        "INSERT INTO users (id, username, password_hash, role, must_change_password, created_at) VALUES (2, 'viewer', 'h', 'viewer', 0, ?)",
        (now,),
        db_path=str(db_path),
    )
    return {"db_path": db_path, "backups_dir": backups_dir}


def test_security_headers_and_https_hsts(isolated_p11):
    flask_app.config["TESTING"] = True
    with flask_app.test_client() as client:
        res_http = client.get("/api/health")
        assert res_http.status_code == 200
        assert res_http.headers.get("X-Content-Type-Options") == "nosniff"
        assert res_http.headers.get("X-Frame-Options") == "SAMEORIGIN"
        assert res_http.headers.get("Referrer-Policy") == "strict-origin-when-cross-origin"

        res_https = client.get("/api/health", headers={"X-Forwarded-Proto": "https"})
        assert "max-age=31536000" in (res_https.headers.get("Strict-Transport-Security") or "")


def test_wsgi_entrypoint_and_proxy_fix():
    import wsgi
    from werkzeug.middleware.proxy_fix import ProxyFix

    assert hasattr(wsgi, "application")
    assert isinstance(wsgi.application, ProxyFix)
    assert callable(wsgi.create_production_app)


def test_online_database_backup_and_restore(isolated_p11, tmp_path):
    db_path = isolated_p11["db_path"]
    backups_dir = isolated_p11["backups_dir"]

    now = datetime.now(timezone.utc).isoformat()
    execute_query(
        "INSERT INTO cameras (id, name, source, is_active, created_at) VALUES (77, 'Remote Cam', 'rtsp://10.0.0.5/stream', 1, ?)",
        (now,),
        db_path=str(db_path),
    )

    backup = create_database_backup(db_path=db_path, backups_dir=backups_dir, label="pre_deploy")
    assert backup["success"] is True
    assert backup["integrity"] == "ok"
    assert Path(backup["path"]).exists()

    backups = list_database_backups(backups_dir)
    assert len(backups) == 1
    assert backups[0]["filename"] == backup["filename"]

    # Mutate DB then restore into a fresh target and verify camera 77 is preserved
    restore_target = tmp_path / "restored.db"
    rest = restore_database_backup(Path(backup["path"]), restore_target)
    assert rest["success"] is True
    conn = sqlite3.connect(str(restore_target))
    try:
        row = conn.execute("SELECT name FROM cameras WHERE id = 77").fetchone()
        assert row is not None and row[0] == "Remote Cam"
    finally:
        conn.close()


def test_deployment_readiness_and_backup_api_rbac(isolated_p11, monkeypatch):
    admin_tok = generate_auth_token(user_id=1, role="admin", username="Admin")
    viewer_tok = generate_auth_token(user_id=2, role="viewer", username="viewer")
    admin_hdr = {"Authorization": f"Bearer {admin_tok}"}
    viewer_hdr = {"Authorization": f"Bearer {viewer_tok}"}

    monkeypatch.setenv("SAFEWATCH_ENV", "production")
    monkeypatch.setenv("SECRET_KEY", "a_very_strong_random_production_secret_key_2026_xyz")
    monkeypatch.setenv("TRUSTED_ORIGINS", "https://safewatch.example.com")

    flask_app.config["TESTING"] = True
    with flask_app.test_client() as client:
        # Viewer forbidden
        assert client.get("/api/deployment/readiness", headers=viewer_hdr).status_code == 403
        assert client.post("/api/deployment/backups", headers=viewer_hdr).status_code == 403

        # Admin creates backup
        r_bkp = client.post("/api/deployment/backups", headers=admin_hdr, json={"label": "release"})
        assert r_bkp.status_code == 201
        assert r_bkp.get_json()["integrity"] == "ok"

        # Readiness checks all pass now
        r_ready = client.get("/api/deployment/readiness", headers=admin_hdr)
        assert r_ready.status_code == 200
        rdata = r_ready.get_json()
        assert rdata["environment"] == "production"
        assert rdata["ready_for_remote_production"] is True
        assert rdata["backups_count"] == 1


def test_deployment_infrastructure_files_exist():
    required_files = [
        ROOT_DIR / "wsgi.py",
        ROOT_DIR / "Dockerfile",
        ROOT_DIR / "docker-compose.yml",
        ROOT_DIR / "requirements-prod.txt",
        ROOT_DIR / "deploy" / "nginx.conf",
        ROOT_DIR / "deploy" / ".env.production.example",
        ROOT_DIR / "deploy" / "safewatch.service",
    ]
    for f in required_files:
        assert f.exists() and f.stat().st_size > 0, f"Missing deployment artifact: {f}"

    nginx_text = (ROOT_DIR / "deploy" / "nginx.conf").read_text(encoding="utf-8")
    assert "ssl_protocols TLSv1.2 TLSv1.3;" in nginx_text
    assert "proxy_buffering off;" in nginx_text
