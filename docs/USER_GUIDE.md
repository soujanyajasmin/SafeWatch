# SafeWatch — Operator & Administrator User Guide

## 1. Roles & Access Control
- **Admin:** Full access to cameras, zones/tripwires, people & biometric enrollment, visitor passes, model retraining/rollback, storage retention/cleanup, event protection holds, deployment backups, and system settings.
- **Viewer:** Read-only monitoring across dashboard, live cameras, events, alerts, people, visitors, and models; cannot mutate settings or trigger admin actions.
- **Resident:** Scoped access with no administrative mutation privileges.

## 2. Core Workflows
1. **Live Camera Monitoring (`/monitor` & Mobile `/cameras`):**
   - Cameras start in standby mode. Toggle power to start live MJPEG streaming and AI vision analytics.
2. **Zones & Directional Tripwires (`/camera-settings`):**
   - Draw polygon zones (`restricted`, `entry_exit`) or 2-point directional **Tripwire** lines with normal direction arrows (`left_to_right`, `right_to_left`, `bidirectional`).
   - Crossings by people, vehicles, animals, or objects generate timestamped `tripwire_entry` (`IN`) and `tripwire_exit` (`OUT`) events.
3. **Events & Smart Alerts (`/events`, `/alerts` & Mobile):**
   - Filter events by timeframe, category (`people`, `unknown`, `vehicles`, `animals`, `objects`, `movement`, `tripwires`), and tripwire direction (`IN` / `OUT`).
   - Alerts are automatically classified, prioritized (0–100), deduplicated, and grouped (`/api/alerts/grouped`).
   - Configure per-user notification severity thresholds, categories, deduplication windows, and quiet hours via `/api/notifications/preferences`.
4. **People, Visitors & Biometric Enrollment (`/people`, `/visitors`, `/models` & Mobile):**
   - Enroll identities with quality-checked face captures and explicit consent tracking.
   - Manage time-bounded visitor passes (create, extend, revoke with Admin PIN).
   - Monitor recognition model metrics, trigger retraining, or roll back with Admin PIN.
5. **Storage Management & 30-Day Retention (`/storage` & Mobile `/settings`):**
   - Default retention is **30 days** (configurable to 7, 30, or 90 days) with optional AES-GCM snapshot encryption and automatic daily cleanup.
   - Pin important incident events (`POST /api/events/<id>/protect`) to exempt them from automated deletion.
   - **Biometric Protection:** Enrolled persons, face samples, consent logs, and trained models are strictly exempt from general event retention cleanup.
