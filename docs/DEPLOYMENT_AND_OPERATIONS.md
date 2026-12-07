# SafeWatch — Production Deployment & Operations Guide

## 1. Prerequisites
- Python 3.11+ (tested on Python 3.12 / 3.14)
- Production dependencies: `pip install -r requirements-prod.txt`
- TLS certificate (`fullchain.pem`, `privkey.pem`) for HTTPS termination via Nginx or Caddy
- Optional: Firebase service-account JSON (`FIREBASE_CREDENTIALS_PATH`) for mobile FCM push notifications

## 2. Environment Configuration
1. Copy `deploy/.env.production.example` to `deploy/.env.production`.
2. Set a strong unique `SECRET_KEY` (minimum 24+ random characters):
   ```bash
   python -c "import secrets; print(secrets.token_hex(32))"
   ```
3. Set `SAFEWATCH_ENV=production` and `TRUSTED_ORIGINS=https://your-domain.example.com`.
4. Rotate default `Admin` and `viewer` passwords after initial login.

## 3. Running in Production

### Option A — Docker Compose + Nginx HTTPS Proxy
```bash
cd LK
docker compose up -d --build
```
- Nginx terminates TLS on port `443`, redirects HTTP (`80`) to HTTPS, and disables proxy buffering (`proxy_buffering off`) on `/stream/*` and `/api/live/events` so MJPEG and SSE remain real-time.

### Option B — Direct WSGI (Linux Gunicorn / Windows Waitress)
- **Linux (Gunicorn + systemd):**
  Install `deploy/safewatch.service` to `/etc/systemd/system/safewatch.service` and run:
  ```bash
  sudo systemctl enable --now safewatch
  ```
- **Windows (Waitress):**
  ```powershell
  waitress-serve --host=0.0.0.0 --port=8000 --threads=8 wsgi:application
  ```

## 4. Health Monitoring, Backups & Recovery
- **Liveness Probe (unauthenticated):** `GET /api/health`
- **System Diagnostics (authenticated):** `GET /api/diagnostics/system`
- **Deployment Readiness Audit (admin):** `GET /api/deployment/readiness`
- **Online Consistent SQLite Backup (admin):** `POST /api/deployment/backups` (uses SQLite's online `.backup()` API with `PRAGMA integrity_check` verification)
- **Storage Optimization (admin):** `POST /api/storage/optimize` (WAL checkpoint + `PRAGMA optimize`)

## 5. Connecting the Flutter Mobile App Remotely
1. Open the SafeWatch mobile app and tap the **Server Host** icon on the Login screen or inside **System Settings & Reports (`/settings`)**.
2. Enter your HTTPS server origin (e.g., `https://safewatch.example.com`).
3. Sign in with your SafeWatch account; all API, snapshot, and MJPEG stream requests authenticate via `Authorization: Bearer <token>`.
