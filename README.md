# SafeWatch

SafeWatch is a Flask-based premises monitoring application. It combines live camera streams, computer-vision detections, person recognition, event snapshots, alerts, and configurable storage retention.

## Quick Start

From the project directory, on Windows PowerShell:

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
python scripts/init_db.py
python run_flask.py
```

Open `http://localhost:8000/login` after the server starts. Database initialization seeds users only when they do not already exist. The app runner creates/upgrades the schema but does not seed accounts.

Default development accounts:

| Role | Username | Password |
|---|---|---|
| Admin | `Admin` | `Admin@123` |
| Viewer | `viewer` | `viewer123!` |

Set `ADMIN_USERNAME`, `ADMIN_DEFAULT_PASSWORD`, `VIEWER_USERNAME`, and `VIEWER_DEFAULT_PASSWORD` before initializing a new database to use different seed credentials. Existing accounts are not reset by running `scripts/init_db.py` again. Change default credentials before using the app beyond local development.

## Features

- Live MJPEG monitoring from a webcam, video source, or configured RTSP/HTTP camera source.
- Cameras start in standby. Use **Start Live** on the dashboard or explicitly turn on the camera in Live Monitor; camera-on sessions are tracked and summarized by day in the dashboard and calendar.
- Known and unknown person recognition. Unknown people create a snapshot, event, and high-priority alert.
- A configurable minimum model-confidence cutoff, defaulting to `0.975` (97.5%), filters YuNet face detections and optional YOLO detections. The score is a model confidence, not a measured real-world accuracy rate. Alerts below the configured cutoff are suppressed.
- Optional YOLO detections for supported vehicles, animals, objects, and potential weapons. Qualifying detections create timestamped snapshot events; repeated detections are briefly deduplicated. Animal notifications remain optional.
- Entry/exit events when tracked entities cross a configured **Entry / Exit Zone** polygon. Configure zones in Camera Settings. The system does not infer a building entrance from the whole camera view.
- Real-time in-app alerts delivered to logged-in pages over Server-Sent Events. Unknown-person and suspicious-activity alerts can be delivered immediately; animal alerts are optional and disabled by default. Ordinary vehicle and object detections are recorded without notifying.
- Searchable event history, date/category filters, alert management, and responsive desktop/mobile navigation.
- Configurable retention, defaulting to 30 days. Daily cleanup removes expired events, associated alerts, track sessions, and expired or orphaned snapshot files. The Storage page also supports manual cleanup and 7-, 30-, or 90-day retention settings.

### Optional Object Detection

The optional detector loads YOLOv8 when first needed. Install Ultralytics if it is not already available in your environment:

```powershell
python -m pip install ultralytics
```

Enable the desired detection categories in System Settings. Detection classes are limited to those supported by the configured model; detections are advisory and should be reviewed by a person.

## Configuration

Configuration is read from environment variables in `app/config.py`. Common settings:

| Variable | Default | Purpose |
|---|---|---|
| `CAMERA_SOURCE` | `0` | Webcam index, video path, or camera stream URL |
| `DB_PATH` | `safewatch.db` in the project root | SQLite database location |
| `HOST` | `0.0.0.0` | Flask bind address |
| `PORT` | `8000` | Flask port |
| `SECRET_KEY` | Development fallback | Flask session signing key; set a unique secret for deployment |
| `RETENTION_DAYS` | `30` | Default event and snapshot retention |
| `AUTO_CLEANUP_ENABLED` | `true` | Enable daily automatic cleanup |
| `DETECTION_CONFIDENCE_THRESHOLD` | `0.975` | Minimum model-confidence score |
| `TEST_MODE` | `false` | Use test-mode camera behavior instead of a physical webcam |

The Storage page can override retention settings in the database. Keep the application on a trusted network and configure a strong `SECRET_KEY` and non-default account passwords before deployment.

## Notifications and Limitations

- In-app live alerts require an authenticated browser page to remain open. Web Push subscription/delivery for closed or background browser sessions is not configured.
- SMTP email alerts require SMTP environment variables and notification settings.
- Detection quality and processing speed depend on camera placement, lighting, hardware, and model availability. FPS and latency are displayed, but no universal performance target is guaranteed.
- Face recognition and behavior detections are advisory. Obtain appropriate consent and follow applicable privacy and surveillance laws.

## Architecture

- **Web app and API:** Flask with Jinja templates and JSON routes in `app/flask_app.py`, `app/api/flask_api.py`, and `app/api/dl_studio.py`.
- **Database:** SQLite in WAL mode; schema and idempotent migrations (v1–v7) live under `app/db/`.
- **Video and vision:** OpenCV camera capture, CPU ONNX object detector (`640×640` + class-aware NMS), `MultiObjectTracker`, directional `TripwireManager`, and `SafeWatchPipeline` under `app/vision/`.
- **Smart Notifications & Push (Phase 8):** Alert classification, prioritization, duplicate suppression, per-user preferences, and Firebase Admin FCM support in `app/api/alert_intelligence.py` and `app/api/push_notifier.py`.
- **Storage & 30-Day Retention (Phase 9):** Legal-hold event protection, video recording management, capacity alerts, DB optimization, and strict biometric preservation in `app/api/retention.py`.
- **Reliability & Health (Phase 10):** Composite DB indexes, camera backoff supervisor, background task registry, `/api/health`, and `/api/diagnostics/system` in `app/api/health_monitor.py`.
- **Remote Access & Deployment (Phase 11):** Production WSGI (`wsgi.py` + `ProxyFix`), HTTPS security headers/HSTS, online SQLite backup/restore (`app/api/deployment.py`), Docker/Compose, Nginx TLS proxy, and systemd service under `deploy/`.
- **Documentation (Phase 12):** See `docs/USER_GUIDE.md`, `docs/DEPLOYMENT_AND_OPERATIONS.md`, and `docs/VALIDATION_REPORT_PHASE12.md`.
- **Live video:** Authenticated MJPEG streams at `/stream/live` and `/stream/<camera_id>`.
- **Live alerts:** Authenticated SSE event stream at `/api/live/events`.

## Tests

Run the full backend test suite (200 tests across 15 suites covering Phases 1–12):

```powershell
python -m pytest tests -q --tb=short
```

Run the Flutter mobile test suite and static analysis from `mobile/safewatch_mobile`:

```powershell
flutter analyze --no-pub
flutter test --no-pub
```
