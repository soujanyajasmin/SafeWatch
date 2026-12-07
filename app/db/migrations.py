"""Idempotent SQLite migrations for SafeWatch People Management."""
from datetime import datetime, timezone

from app.db.database import get_db


def _columns(conn, table):
    return {row["name"] for row in conn.execute(f'PRAGMA table_info("{table}")')}


def _add_columns(conn, table, columns):
    present = _columns(conn, table)
    for name, declaration in columns.items():
        if name not in present:
            conn.execute(f'ALTER TABLE "{table}" ADD COLUMN "{name}" {declaration}')


def run_migrations(db_path=None):
    """Upgrade old installations without dropping existing rows or samples."""
    now = datetime.now(timezone.utc).isoformat()
    with get_db(db_path) as conn:
        conn.execute("""CREATE TABLE IF NOT EXISTS schema_migrations (
            version INTEGER PRIMARY KEY, applied_at TEXT NOT NULL)""")

        _add_columns(conn, "persons", {
            "category": "TEXT NOT NULL DEFAULT 'Tenant'",
            "block": "TEXT",
            "flat_number": "TEXT",
            "phone": "TEXT",
            "email": "TEXT",
            "profile_photo": "TEXT",
            "status": "TEXT NOT NULL DEFAULT 'active'",
            "notes": "TEXT NOT NULL DEFAULT ''",
            "consent_recorded_by": "INTEGER",
            "created_by": "INTEGER",
            "expiry_date": "TEXT",
            "updated_at": "TEXT",
            "enrollment_status": "TEXT NOT NULL DEFAULT 'pending_enrollment'",
        })
        _add_columns(conn, "face_samples", {
            "quality_score": "REAL NOT NULL DEFAULT 0",
            "image_hash": "TEXT",
            "source": "TEXT NOT NULL DEFAULT 'live'",
            "enrollment_session_id": "TEXT",
        })
        _add_columns(conn, "models", {
            "people_count": "INTEGER NOT NULL DEFAULT 0",
            "sample_count": "INTEGER NOT NULL DEFAULT 0",
            "pca_components": "INTEGER NOT NULL DEFAULT 0",
            "validation_accuracy": "REAL NOT NULL DEFAULT 0",
            "status": "TEXT NOT NULL DEFAULT 'archived'",
            "failure_reason": "TEXT",
        })
        _add_columns(conn, "users", {"person_id": "INTEGER"})
        _add_columns(conn, "events", {"person_id": "INTEGER", "flat_id": "INTEGER"})
        _add_columns(conn, "audit_log", {"user_id": "INTEGER"})

        conn.executescript("""
        CREATE TABLE IF NOT EXISTS flats (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            block TEXT NOT NULL,
            number TEXT NOT NULL,
            primary_contact_id INTEGER,
            created_at TEXT NOT NULL,
            UNIQUE(block, number),
            FOREIGN KEY(primary_contact_id) REFERENCES persons(id) ON DELETE SET NULL
        );
        CREATE TABLE IF NOT EXISTS consents (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            person_id INTEGER NOT NULL,
            timestamp TEXT NOT NULL,
            recorded_by INTEGER,
            method TEXT NOT NULL DEFAULT 'web',
            revoked_at TEXT,
            FOREIGN KEY(person_id) REFERENCES persons(id) ON DELETE CASCADE
        );
        CREATE TABLE IF NOT EXISTS access_rules (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            person_id INTEGER NOT NULL,
            camera_id INTEGER,
            zone_id INTEGER,
            allowed_days_json TEXT NOT NULL DEFAULT '[0,1,2,3,4,5,6]',
            start_time TEXT NOT NULL DEFAULT '00:00',
            end_time TEXT NOT NULL DEFAULT '23:59',
            created_at TEXT NOT NULL,
            FOREIGN KEY(person_id) REFERENCES persons(id) ON DELETE CASCADE,
            FOREIGN KEY(camera_id) REFERENCES cameras(id) ON DELETE CASCADE,
            FOREIGN KEY(zone_id) REFERENCES zones(id) ON DELETE CASCADE
        );
        CREATE TABLE IF NOT EXISTS visitors (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            person_id INTEGER NOT NULL UNIQUE,
            valid_from TEXT NOT NULL,
            valid_to TEXT NOT NULL,
            revoked_at TEXT,
            created_by INTEGER,
            FOREIGN KEY(person_id) REFERENCES persons(id) ON DELETE CASCADE
        );
        CREATE TABLE IF NOT EXISTS admin_pin_attempts (
            user_id INTEGER PRIMARY KEY,
            failed_attempts INTEGER NOT NULL DEFAULT 0,
            locked_until TEXT,
            FOREIGN KEY(user_id) REFERENCES users(id) ON DELETE CASCADE
        );
        CREATE TABLE IF NOT EXISTS enrollment_sessions (
            id TEXT PRIMARY KEY,
            person_id INTEGER NOT NULL,
            created_by INTEGER NOT NULL,
            started_at TEXT NOT NULL,
            state TEXT NOT NULL DEFAULT 'capturing',
            target_samples INTEGER NOT NULL DEFAULT 40,
            accepted_samples INTEGER NOT NULL DEFAULT 0,
            last_quality TEXT,
            duplicate_confirmed INTEGER NOT NULL DEFAULT 0,
            FOREIGN KEY(person_id) REFERENCES persons(id) ON DELETE CASCADE,
            FOREIGN KEY(created_by) REFERENCES users(id)
        );
        CREATE TABLE IF NOT EXISTS training_jobs (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            status TEXT NOT NULL,
            progress INTEGER NOT NULL DEFAULT 0,
            epoch INTEGER NOT NULL DEFAULT 0,
            validation_accuracy REAL,
            error TEXT,
            started_at TEXT NOT NULL,
            completed_at TEXT,
            model_version INTEGER
        );
        CREATE TABLE IF NOT EXISTS camera_sessions (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            camera_id INTEGER NOT NULL,
            started_at TEXT NOT NULL,
            heartbeat_at TEXT NOT NULL,
            ended_at TEXT
        );
        CREATE INDEX IF NOT EXISTS idx_camera_sessions_started ON camera_sessions(started_at);
        CREATE INDEX IF NOT EXISTS idx_camera_sessions_camera_open ON camera_sessions(camera_id, ended_at);
        CREATE TABLE IF NOT EXISTS media_analysis_outputs (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            media_type TEXT NOT NULL,
            original_filename TEXT NOT NULL,
            output_url TEXT NOT NULL,
            thumbnail_url TEXT,
            identified_count INTEGER NOT NULL DEFAULT 0,
            unknown_count INTEGER NOT NULL DEFAULT 0,
            total_faces INTEGER NOT NULL DEFAULT 0,
            identified_people_json TEXT NOT NULL DEFAULT '[]',
            processing_ms REAL NOT NULL DEFAULT 0.0,
            model_info TEXT,
            created_by TEXT,
            created_at TEXT NOT NULL
        );
        CREATE INDEX IF NOT EXISTS idx_persons_flat ON persons(block, flat_number);
        CREATE INDEX IF NOT EXISTS idx_persons_category ON persons(category);
        CREATE INDEX IF NOT EXISTS idx_persons_status ON persons(status);
        CREATE INDEX IF NOT EXISTS idx_persons_expiry ON persons(expiry_date);
        CREATE INDEX IF NOT EXISTS idx_face_samples_person ON face_samples(person_id);
        CREATE INDEX IF NOT EXISTS idx_visitors_window ON visitors(valid_from, valid_to, revoked_at);
        CREATE INDEX IF NOT EXISTS idx_access_rules_person ON access_rules(person_id);
        CREATE INDEX IF NOT EXISTS idx_events_person ON events(person_id, timestamp);
        CREATE UNIQUE INDEX IF NOT EXISTS idx_models_one_active ON models(status) WHERE status = 'active';
        """)

        _add_columns(conn, "enrollment_sessions", {"duplicate_confirmed": "INTEGER NOT NULL DEFAULT 0"})

        # Import pre-migration consent into the auditable consent ledger once.
        conn.execute("""
            INSERT INTO consents(person_id, timestamp, recorded_by, method)
            SELECT p.id, COALESCE(p.consent_timestamp, ?), p.consent_recorded_by, 'legacy'
            FROM persons p WHERE p.consent = 1
              AND NOT EXISTS (SELECT 1 FROM consents c WHERE c.person_id = p.id)
        """, (now,))
        conn.execute("UPDATE models SET status='active' WHERE id=(SELECT id FROM models ORDER BY version DESC LIMIT 1) AND NOT EXISTS (SELECT 1 FROM models WHERE status='active')")
        conn.execute("INSERT OR IGNORE INTO schema_migrations(version, applied_at) VALUES (1, ?)", (now,))

        # ---------------------------------------------------------
        # Migration 2: Safe Database Path Normalization & Rollback Store
        # ---------------------------------------------------------
        v2_applied = conn.execute("SELECT 1 FROM schema_migrations WHERE version = 2").fetchone()
        if not v2_applied:
            conn.execute("""
            CREATE TABLE IF NOT EXISTS schema_migration_path_backups (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                table_name TEXT NOT NULL,
                record_id INTEGER NOT NULL,
                original_path TEXT NOT NULL,
                migrated_at TEXT NOT NULL
            );
            """)

            from app.config import BASE_DIR, MODELS_DIR, SAMPLES_DIR

            # 1. Normalize models paths
            models_rows = conn.execute("SELECT id, path FROM models").fetchall()
            for m in models_rows:
                old_p = m["path"] or ""
                fname = old_p.replace("\\", "/").split("/")[-1]
                local_model = MODELS_DIR / fname
                if local_model.exists():
                    new_p = str(local_model)
                    if new_p != old_p:
                        conn.execute(
                            "INSERT INTO schema_migration_path_backups(table_name, record_id, original_path, migrated_at) VALUES('models', ?, ?, ?)",
                            (m["id"], old_p, now)
                        )
                        conn.execute("UPDATE models SET path = ? WHERE id = ?", (new_p, m["id"]))

            # 2. Normalize cameras source paths (for test video files)
            cam_rows = conn.execute("SELECT id, source FROM cameras").fetchall()
            for cam in cam_rows:
                src = cam["source"] or ""
                if "test_video.mp4" in src.lower():
                    local_vid = BASE_DIR / "tests" / "assets" / "test_video.mp4"
                    if local_vid.exists():
                        new_src = str(local_vid)
                        if new_src != src:
                            conn.execute(
                                "INSERT INTO schema_migration_path_backups(table_name, record_id, original_path, migrated_at) VALUES('cameras', ?, ?, ?)",
                                (cam["id"], src, now)
                            )
                            conn.execute("UPDATE cameras SET source = ? WHERE id = ?", (new_src, cam["id"]))

            # 3. Normalize face_samples image_path
            sample_rows = conn.execute("SELECT id, person_id, image_path FROM face_samples").fetchall()
            for s in sample_rows:
                old_img = s["image_path"] or ""
                fname = old_img.replace("\\", "/").split("/")[-1]
                pid = s["person_id"]
                local_sample = SAMPLES_DIR / f"person_{pid}" / fname
                if local_sample.exists():
                    new_img = str(local_sample)
                    if new_img != old_img:
                        conn.execute(
                            "INSERT INTO schema_migration_path_backups(table_name, record_id, original_path, migrated_at) VALUES('face_samples', ?, ?, ?)",
                            (s["id"], old_img, now)
                        )
                        conn.execute("UPDATE face_samples SET image_path = ? WHERE id = ?", (new_img, s["id"]))

            conn.execute("INSERT OR IGNORE INTO schema_migrations(version, applied_at) VALUES (2, ?)", (now,))

        # ---------------------------------------------------------
        # Migration 3: Persistent Token Revocation
        # ---------------------------------------------------------
        v3_applied = conn.execute("SELECT 1 FROM schema_migrations WHERE version = 3").fetchone()
        if not v3_applied:
            conn.execute("""
            CREATE TABLE IF NOT EXISTS revoked_tokens (
                token_hash TEXT PRIMARY KEY,
                user_id INTEGER,
                revoked_at TEXT NOT NULL,
                expires_at TEXT NOT NULL
            );
            """)
            conn.execute("CREATE INDEX IF NOT EXISTS idx_revoked_tokens_expires ON revoked_tokens(expires_at);")
            conn.execute("INSERT OR IGNORE INTO schema_migrations(version, applied_at) VALUES (3, ?)", (now,))

        # ---------------------------------------------------------
        # Migration 4: Firebase Push Notification Device Tokens
        # ---------------------------------------------------------
        v4_applied = conn.execute("SELECT 1 FROM schema_migrations WHERE version = 4").fetchone()
        if not v4_applied:
            conn.execute("""
            CREATE TABLE IF NOT EXISTS device_tokens (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                user_id INTEGER NOT NULL,
                token TEXT NOT NULL UNIQUE,
                platform TEXT NOT NULL DEFAULT 'android',
                created_at TEXT NOT NULL,
                updated_at TEXT NOT NULL,
                FOREIGN KEY(user_id) REFERENCES users(id) ON DELETE CASCADE
            );
            """)
            conn.execute("CREATE INDEX IF NOT EXISTS idx_device_tokens_user ON device_tokens(user_id);")
            conn.execute("INSERT OR IGNORE INTO schema_migrations(version, applied_at) VALUES (4, ?)", (now,))

        # ---------------------------------------------------------
        # Migration 5: Phase 8 Smart Notifications & Alert Intelligence
        # ---------------------------------------------------------
        v5_applied = conn.execute("SELECT 1 FROM schema_migrations WHERE version = 5").fetchone()
        if not v5_applied:
            _add_columns(conn, "alerts", {
                "priority_score": "REAL NOT NULL DEFAULT 50.0",
                "group_key": "TEXT",
                "occurrence_count": "INTEGER NOT NULL DEFAULT 1",
                "last_seen_at": "TEXT",
                "classification": "TEXT NOT NULL DEFAULT 'general'",
            })
            conn.executescript("""
            CREATE TABLE IF NOT EXISTS notification_preferences (
                user_id INTEGER PRIMARY KEY,
                min_severity TEXT NOT NULL DEFAULT 'important',
                enabled_categories_json TEXT NOT NULL DEFAULT '["security","intrusion","behavior","movement","object"]',
                quiet_hours_start TEXT,
                quiet_hours_end TEXT,
                allow_critical_in_quiet_hours INTEGER NOT NULL DEFAULT 1,
                enable_in_app INTEGER NOT NULL DEFAULT 1,
                enable_push INTEGER NOT NULL DEFAULT 1,
                enable_email INTEGER NOT NULL DEFAULT 0,
                dedup_window_sec INTEGER NOT NULL DEFAULT 60,
                updated_at TEXT NOT NULL,
                FOREIGN KEY(user_id) REFERENCES users(id) ON DELETE CASCADE
            );
            CREATE TABLE IF NOT EXISTS notification_history (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                alert_id INTEGER,
                event_id INTEGER,
                user_id INTEGER,
                channel TEXT NOT NULL DEFAULT 'in_app',
                severity TEXT NOT NULL DEFAULT 'important',
                priority_score REAL NOT NULL DEFAULT 50.0,
                classification TEXT NOT NULL DEFAULT 'general',
                group_key TEXT,
                occurrence_count INTEGER NOT NULL DEFAULT 1,
                title TEXT NOT NULL,
                message TEXT NOT NULL DEFAULT '',
                delivery_status TEXT NOT NULL DEFAULT 'delivered',
                suppressed_reason TEXT,
                created_at TEXT NOT NULL
            );
            CREATE INDEX IF NOT EXISTS idx_notif_history_created ON notification_history(created_at DESC);
            CREATE INDEX IF NOT EXISTS idx_notif_history_group ON notification_history(group_key, created_at DESC);
            """)
            conn.execute("INSERT OR IGNORE INTO schema_migrations(version, applied_at) VALUES (5, ?)", (now,))

        # ---------------------------------------------------------
        # Migration 6: Phase 9 Storage Management & 30-Day Retention
        # ---------------------------------------------------------
        v6_applied = conn.execute("SELECT 1 FROM schema_migrations WHERE version = 6").fetchone()
        if not v6_applied:
            _add_columns(conn, "events", {
                "is_protected": "INTEGER NOT NULL DEFAULT 0",
                "retention_exempt_reason": "TEXT",
            })
            conn.executescript("""
            CREATE TABLE IF NOT EXISTS video_recordings (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                camera_id INTEGER,
                file_path TEXT NOT NULL,
                size_bytes INTEGER NOT NULL DEFAULT 0,
                duration_sec REAL NOT NULL DEFAULT 0.0,
                started_at TEXT NOT NULL,
                ended_at TEXT,
                is_protected INTEGER NOT NULL DEFAULT 0,
                created_at TEXT NOT NULL,
                FOREIGN KEY(camera_id) REFERENCES cameras(id) ON DELETE SET NULL
            );
            CREATE INDEX IF NOT EXISTS idx_recordings_started ON video_recordings(started_at);
            CREATE TABLE IF NOT EXISTS storage_cleanup_runs (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                run_type TEXT NOT NULL DEFAULT 'manual',
                retention_days INTEGER NOT NULL,
                deleted_events INTEGER NOT NULL DEFAULT 0,
                deleted_sessions INTEGER NOT NULL DEFAULT 0,
                deleted_recordings INTEGER NOT NULL DEFAULT 0,
                deleted_files INTEGER NOT NULL DEFAULT 0,
                freed_bytes INTEGER NOT NULL DEFAULT 0,
                protected_skipped INTEGER NOT NULL DEFAULT 0,
                biometrics_preserved INTEGER NOT NULL DEFAULT 1,
                started_at TEXT NOT NULL,
                completed_at TEXT NOT NULL
            );
            """)
            conn.execute("INSERT OR IGNORE INTO schema_migrations(version, applied_at) VALUES (6, ?)", (now,))

        # ---------------------------------------------------------
        # Migration 7: Phase 10 Performance Composite Indexes
        # ---------------------------------------------------------
        v7_applied = conn.execute("SELECT 1 FROM schema_migrations WHERE version = 7").fetchone()
        if not v7_applied:
            conn.executescript("""
            CREATE INDEX IF NOT EXISTS idx_events_type_ts ON events(type, timestamp DESC);
            CREATE INDEX IF NOT EXISTS idx_events_camera_ts ON events(camera_id, timestamp DESC);
            CREATE INDEX IF NOT EXISTS idx_events_status_ts ON events(status, timestamp DESC);
            CREATE INDEX IF NOT EXISTS idx_alerts_status_created ON alerts(status, created_at DESC);
            CREATE INDEX IF NOT EXISTS idx_alerts_group_status ON alerts(group_key, status);
            CREATE INDEX IF NOT EXISTS idx_audit_log_ts ON audit_log(timestamp DESC);
            """)
            conn.execute("INSERT OR IGNORE INTO schema_migrations(version, applied_at) VALUES (7, ?)", (now,))


def rollback_path_migration(db_path=None):
    """Rolls back Migration 2, restoring original stored file paths."""
    with get_db(db_path) as conn:
        has_table = conn.execute("SELECT name FROM sqlite_master WHERE type='table' AND name='schema_migration_path_backups'").fetchone()
        if not has_table:
            return {"restored": 0, "message": "No path backup table exists"}

        backups = conn.execute("SELECT table_name, record_id, original_path FROM schema_migration_path_backups").fetchall()
        restored = 0
        for b in backups:
            tbl = b["table_name"]
            rid = b["record_id"]
            orig = b["original_path"]
            if tbl == "models":
                conn.execute("UPDATE models SET path = ? WHERE id = ?", (orig, rid))
            elif tbl == "cameras":
                conn.execute("UPDATE cameras SET source = ? WHERE id = ?", (orig, rid))
            elif tbl == "face_samples":
                conn.execute("UPDATE face_samples SET image_path = ? WHERE id = ?", (orig, rid))
            restored += 1

        conn.execute("DELETE FROM schema_migrations WHERE version = 2")
        conn.execute("DROP TABLE schema_migration_path_backups")
        return {"restored": restored, "message": f"Successfully rolled back {restored} original file paths"}
