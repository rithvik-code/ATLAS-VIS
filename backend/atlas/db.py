"""SQLite persistence layer with explicit, versioned migrations.

The database is the single source of truth for object memory. Every mutation
that changes remembered state is written through helpers here so the audit
trail stays consistent.
"""

from __future__ import annotations

import json
import sqlite3
import threading
from collections.abc import Iterable, Iterator
from contextlib import contextmanager
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

SCHEMA_VERSION = 6

MIGRATIONS: list[tuple[int, str]] = [
    (
        1,
        """
        CREATE TABLE IF NOT EXISTS sessions (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            name TEXT NOT NULL,
            source_type TEXT NOT NULL,
            source_path TEXT,
            started_at TEXT NOT NULL,
            ended_at TEXT,
            fps REAL,
            width INTEGER,
            height INTEGER,
            frame_count INTEGER,
            processed_frames INTEGER NOT NULL DEFAULT 0,
            status TEXT NOT NULL DEFAULT 'pending',
            detector TEXT,
            embedder TEXT,
            notes TEXT,
            meta_json TEXT
        );

        CREATE TABLE IF NOT EXISTS objects (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            label TEXT NOT NULL,
            canonical_name TEXT NOT NULL,
            first_seen TEXT NOT NULL,
            last_seen TEXT NOT NULL,
            observation_count INTEGER NOT NULL DEFAULT 0,
            session_count INTEGER NOT NULL DEFAULT 0,
            identity_confidence REAL NOT NULL DEFAULT 0.5,
            prototype BLOB,
            embedding_dim INTEGER,
            status TEXT NOT NULL DEFAULT 'active',
            meta_json TEXT
        );

        CREATE TABLE IF NOT EXISTS observations (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            session_id INTEGER NOT NULL REFERENCES sessions(id) ON DELETE CASCADE,
            object_id INTEGER REFERENCES objects(id) ON DELETE SET NULL,
            track_id INTEGER,
            frame_index INTEGER NOT NULL,
            t_sec REAL,
            observed_at TEXT NOT NULL,
            label TEXT NOT NULL,
            confidence REAL NOT NULL,
            identity_confidence REAL NOT NULL DEFAULT 0.0,
            identity_state TEXT NOT NULL DEFAULT 'tentative',
            x1 REAL NOT NULL, y1 REAL NOT NULL, x2 REAL NOT NULL, y2 REAL NOT NULL,
            zone TEXT,
            embedding BLOB,
            embedding_dim INTEGER,
            thumbnail_path TEXT,
            evidence_path TEXT,
            meta_json TEXT
        );

        CREATE TABLE IF NOT EXISTS events (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            session_id INTEGER REFERENCES sessions(id) ON DELETE CASCADE,
            object_id INTEGER REFERENCES objects(id) ON DELETE SET NULL,
            observation_id INTEGER,
            kind TEXT NOT NULL,
            description TEXT NOT NULL,
            confidence REAL NOT NULL,
            occurred_at TEXT NOT NULL,
            frame_index INTEGER,
            t_sec REAL,
            evidence_path TEXT,
            status TEXT NOT NULL DEFAULT 'active',
            supersedes_id INTEGER,
            meta_json TEXT
        );

        CREATE TABLE IF NOT EXISTS relations (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            subject_object_id INTEGER NOT NULL,
            predicate TEXT NOT NULL,
            target_object_id INTEGER,
            target_label TEXT,
            confidence REAL NOT NULL,
            state TEXT NOT NULL DEFAULT 'estimated',
            session_id INTEGER,
            frame_index INTEGER,
            first_seen TEXT NOT NULL,
            last_seen TEXT NOT NULL,
            occurrences INTEGER NOT NULL DEFAULT 1,
            UNIQUE(subject_object_id, predicate, target_object_id, target_label)
        );

        CREATE TABLE IF NOT EXISTS identity_hypotheses (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            observation_id INTEGER NOT NULL,
            candidate_object_id INTEGER NOT NULL,
            score REAL NOT NULL,
            state TEXT NOT NULL DEFAULT 'open',
            reason TEXT,
            created_at TEXT NOT NULL,
            resolved_at TEXT,
            resolution TEXT
        );

        CREATE TABLE IF NOT EXISTS audit_log (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            ts TEXT NOT NULL,
            entity_type TEXT NOT NULL,
            entity_id INTEGER,
            action TEXT NOT NULL,
            before_json TEXT,
            after_json TEXT,
            reason TEXT,
            actor TEXT NOT NULL DEFAULT 'atlas'
        );

        CREATE TABLE IF NOT EXISTS eval_runs (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            created_at TEXT NOT NULL,
            name TEXT,
            dataset TEXT,
            config_json TEXT,
            results_json TEXT,
            duration_sec REAL
        );

        CREATE INDEX IF NOT EXISTS idx_obs_object ON observations(object_id);
        CREATE INDEX IF NOT EXISTS idx_obs_session ON observations(session_id);
        CREATE INDEX IF NOT EXISTS idx_obs_time ON observations(observed_at);
        CREATE INDEX IF NOT EXISTS idx_events_time ON events(occurred_at);
        CREATE INDEX IF NOT EXISTS idx_events_kind ON events(kind);
        CREATE INDEX IF NOT EXISTS idx_rel_subject ON relations(subject_object_id);
        """,
    ),
    (
        2,
        """
        ALTER TABLE observations ADD COLUMN scene_fingerprint BLOB;
        ALTER TABLE sessions ADD COLUMN sampling_json TEXT;
        """,
    ),
    (
        3,
        """
        CREATE TABLE IF NOT EXISTS memory_stats (
            key TEXT PRIMARY KEY,
            value REAL NOT NULL,
            updated_at TEXT NOT NULL
        );
        CREATE INDEX IF NOT EXISTS idx_events_object ON events(object_id);
        CREATE INDEX IF NOT EXISTS idx_hyp_state ON identity_hypotheses(state);
        """,
    ),
    (
        4,
        """
        CREATE TABLE IF NOT EXISTS identity_models (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            version INTEGER NOT NULL UNIQUE,
            created_at TEXT NOT NULL,
            embedder TEXT NOT NULL,
            dim INTEGER NOT NULL,
            weights BLOB NOT NULL,
            high REAL NOT NULL,
            low REAL NOT NULL,
            label_head_json TEXT,
            metrics_json TEXT,
            dataset_json TEXT,
            active INTEGER NOT NULL DEFAULT 0,
            notes TEXT
        );

        CREATE TABLE IF NOT EXISTS enrolled_objects (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            object_id INTEGER NOT NULL UNIQUE,
            created_at TEXT NOT NULL,
            name TEXT NOT NULL,
            label TEXT,
            prototype_bank BLOB NOT NULL,
            bank_dim INTEGER NOT NULL,
            threshold REAL NOT NULL,
            image_count INTEGER NOT NULL DEFAULT 0,
            meta_json TEXT
        );

        CREATE TABLE IF NOT EXISTS training_runs (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            created_at TEXT NOT NULL,
            kind TEXT NOT NULL,
            model_version INTEGER,
            duration_sec REAL,
            metrics_json TEXT,
            status TEXT NOT NULL DEFAULT 'done',
            error TEXT
        );

        CREATE INDEX IF NOT EXISTS idx_models_active ON identity_models(active);
        """,
    ),
    (
        5,
        """
        ALTER TABLE identity_models ADD COLUMN rank INTEGER NOT NULL DEFAULT 0;
        """,
    ),
    (
        6,
        """
        CREATE TABLE IF NOT EXISTS entitlements (
            email TEXT PRIMARY KEY,
            status TEXT NOT NULL,
            customer_id TEXT,
            subscription_id TEXT,
            current_period_end TEXT,
            created_at TEXT NOT NULL,
            updated_at TEXT NOT NULL
        );

        CREATE INDEX IF NOT EXISTS idx_entitlements_customer ON entitlements(customer_id);
        CREATE INDEX IF NOT EXISTS idx_entitlements_subscription ON entitlements(subscription_id);
        """,
    ),
]


def utc_now() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


class Database:
    """Thread-safe SQLite wrapper. One connection per thread, WAL journal."""

    def __init__(self, path: str | Path) -> None:
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self._local = threading.local()
        self._write_lock = threading.RLock()
        self.migrate()

    # -- connection management -------------------------------------------
    def _conn(self) -> sqlite3.Connection:
        conn = getattr(self._local, "conn", None)
        if conn is None:
            conn = sqlite3.connect(self.path, check_same_thread=False, timeout=30)
            conn.row_factory = sqlite3.Row
            conn.execute("PRAGMA journal_mode=WAL")
            conn.execute("PRAGMA synchronous=NORMAL")
            conn.execute("PRAGMA foreign_keys=ON")
            self._local.conn = conn
        return conn

    def close(self) -> None:
        conn = getattr(self._local, "conn", None)
        if conn is not None:
            conn.close()
            self._local.conn = None

    def migrate(self) -> None:
        with self._write_lock:
            conn = self._conn()
            conn.execute(
                "CREATE TABLE IF NOT EXISTS schema_migrations "
                "(version INTEGER PRIMARY KEY, applied_at TEXT NOT NULL)"
            )
            applied = {
                row["version"] for row in conn.execute("SELECT version FROM schema_migrations")
            }
            for version, sql in MIGRATIONS:
                if version in applied:
                    continue
                for statement in _split_sql(sql):
                    conn.execute(statement)
                conn.execute(
                    "INSERT INTO schema_migrations(version, applied_at) VALUES (?, ?)",
                    (version, utc_now()),
                )
                conn.commit()

    # -- query helpers ----------------------------------------------------
    @contextmanager
    def transaction(self) -> Iterator[sqlite3.Connection]:
        with self._write_lock:
            conn = self._conn()
            try:
                yield conn
                conn.commit()
            except Exception:
                conn.rollback()
                raise

    def execute(self, sql: str, params: Iterable[Any] = ()) -> sqlite3.Cursor:
        with self._write_lock:
            conn = self._conn()
            cur = conn.execute(sql, tuple(params))
            conn.commit()
            return cur

    def executemany(self, sql: str, seq: Iterable[Iterable[Any]]) -> None:
        with self._write_lock:
            conn = self._conn()
            conn.executemany(sql, [tuple(p) for p in seq])
            conn.commit()

    def query(self, sql: str, params: Iterable[Any] = ()) -> list[sqlite3.Row]:
        return list(self._conn().execute(sql, tuple(params)))

    def query_one(self, sql: str, params: Iterable[Any] = ()) -> sqlite3.Row | None:
        return self._conn().execute(sql, tuple(params)).fetchone()

    def scalar(self, sql: str, params: Iterable[Any] = (), default: Any = None) -> Any:
        row = self.query_one(sql, params)
        if row is None:
            return default
        value = row[0]
        return default if value is None else value

    # -- audit ------------------------------------------------------------
    def audit(
        self,
        entity_type: str,
        entity_id: int | None,
        action: str,
        *,
        before: Any = None,
        after: Any = None,
        reason: str | None = None,
        actor: str = "atlas",
    ) -> None:
        self.execute(
            "INSERT INTO audit_log(ts, entity_type, entity_id, action, before_json,"
            " after_json, reason, actor) VALUES (?,?,?,?,?,?,?,?)",
            (
                utc_now(),
                entity_type,
                entity_id,
                action,
                json.dumps(before, default=str) if before is not None else None,
                json.dumps(after, default=str) if after is not None else None,
                reason,
                actor,
            ),
        )


def _split_sql(sql: str) -> list[str]:
    """Split a migration on semicolons, ignoring empty fragments."""
    return [stmt.strip() for stmt in sql.split(";") if stmt.strip()]
