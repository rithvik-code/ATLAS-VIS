"""Storage accounting and opt-in cleanup.

ATLAS keeps everything under ``data/`` (see ``Settings.data_dir``): the SQLite
database, evidence JPEGs, uploads and evaluation scratch databases. This module
measures those areas and can delete them, but destructive work is always opt-in:
callers pass ``dry_run=False`` only after the user asked for it.
"""

from __future__ import annotations

import shutil
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any

from atlas.config import Settings
from atlas.db import Database, utc_now


def human_bytes(value: float) -> str:
    size = float(value)
    for unit in ("B", "KB", "MB", "GB"):
        if abs(size) < 1024 or unit == "GB":
            return f"{size:.1f} {unit}" if unit != "B" else f"{int(size)} B"
        size /= 1024
    return f"{size:.1f} GB"


def _area(path: Path) -> tuple[int, int]:
    total, files = 0, 0
    if not path.exists():
        return 0, 0
    for item in path.rglob("*"):
        if not item.is_file():
            continue
        files += 1
        try:
            total += item.stat().st_size
        except OSError:
            continue
    return total, files


def storage_report(db: Database, settings: Settings) -> dict[str, Any]:
    """Sizes and row counts for every place ATLAS writes to disk."""
    areas = {}
    for name, path in (
        ("evidence", settings.evidence_dir),
        ("uploads", settings.uploads_dir),
        ("eval", Path(settings.data_dir) / "eval"),
        ("models", settings.models_dir),
    ):
        size, files = _area(Path(path))
        areas[name] = {"path": str(path), "bytes": size, "files": files, "human": human_bytes(size)}

    database_files = [
        Path(settings.database_path),
        Path(f"{settings.database_path}-wal"),
        Path(f"{settings.database_path}-shm"),
    ]
    db_bytes = sum(p.stat().st_size for p in database_files if p.exists())
    areas["database"] = {
        "path": str(settings.database_path),
        "bytes": db_bytes,
        "files": sum(1 for p in database_files if p.exists()),
        "human": human_bytes(db_bytes),
        "detail": {
            p.name: human_bytes(p.stat().st_size) for p in database_files if p.exists()
        },
    }

    sessions = db.query(
        "SELECT id, name, source_type, started_at, ended_at, status FROM sessions"
        " ORDER BY datetime(started_at) DESC"
    )
    per_session = []
    for row in sessions:
        folder = Path(settings.evidence_dir) / f"session_{int(row['id']):04d}"
        size, files = _area(folder)
        per_session.append(
            {
                "id": int(row["id"]),
                "name": row["name"],
                "source_type": row["source_type"],
                "started_at": row["started_at"],
                "ended_at": row["ended_at"],
                "status": row["status"],
                "evidence_bytes": size,
                "evidence_files": files,
            }
        )

    total = sum(area["bytes"] for area in areas.values())
    return {
        "generated_at": utc_now(),
        "data_dir": str(settings.data_dir),
        "total_bytes": total,
        "total_human": human_bytes(total),
        "areas": areas,
        "sessions": per_session,
        "counts": {
            "sessions": len(sessions),
            "objects": int(db.scalar("SELECT COUNT(*) FROM objects", default=0)),
            "observations": int(db.scalar("SELECT COUNT(*) FROM observations", default=0)),
            "events": int(db.scalar("SELECT COUNT(*) FROM events", default=0)),
            "identity_models": int(db.scalar("SELECT COUNT(*) FROM identity_models", default=0)),
            "enrolled_objects": int(db.scalar("SELECT COUNT(*) FROM enrolled_objects", default=0)),
        },
        "note": (
            "Evidence JPEGs dominate growth. Deleting a session also deletes its observations and"
            " evidence; identities with no remaining evidence are removed unless they are enrolled."
        ),
    }


def _session_targets(
    db: Database,
    *,
    older_than_days: float | None,
    all_sessions: bool,
    session_ids: list[int] | None,
) -> list[dict]:
    if session_ids:
        placeholders = ",".join("?" for _ in session_ids)
        return [
            dict(r)
            for r in db.query(
                f"SELECT id, name, started_at, ended_at FROM sessions WHERE id IN ({placeholders})",
                session_ids,
            )
        ]
    if all_sessions:
        return [
            dict(r)
            for r in db.query("SELECT id, name, started_at, ended_at FROM sessions ORDER BY id")
        ]
    if older_than_days is not None:
        cutoff = (datetime.now(timezone.utc) - timedelta(days=older_than_days)).isoformat(
            timespec="seconds"
        )
        return [
            dict(r)
            for r in db.query(
                "SELECT id, name, started_at, ended_at FROM sessions"
                " WHERE datetime(COALESCE(ended_at, started_at)) < datetime(?) ORDER BY id",
                (cutoff,),
            )
        ]
    return []


def purge(
    db: Database,
    settings: Settings,
    *,
    older_than_days: float | None = None,
    all_sessions: bool = False,
    session_ids: list[int] | None = None,
    include_eval: bool = False,
    include_uploads: bool = False,
    vacuum: bool = False,
    dry_run: bool = True,
) -> dict[str, Any]:
    """Delete remembered sessions (and optionally scratch data).

    Deleting a session removes its observations and events through the schema's
    cascades, removes its evidence folder, and drops identities that are left
    without any observation. Enrolled identities survive because the user
    explicitly taught them.
    """
    targets = _session_targets(
        db,
        older_than_days=older_than_days,
        all_sessions=all_sessions,
        session_ids=session_ids,
    )
    planned = []
    freed = 0
    for row in targets:
        folder = Path(settings.evidence_dir) / f"session_{int(row['id']):04d}"
        size, files = _area(folder)
        planned.append(
            {
                "id": int(row["id"]),
                "name": row["name"],
                "evidence_bytes": size,
                "evidence_files": files,
                "folder": str(folder),
            }
        )
        freed += size

    eval_bytes, eval_files = _area(Path(settings.data_dir) / "eval") if include_eval else (0, 0)
    upload_bytes, upload_files = (
        _area(Path(settings.uploads_dir)) if include_uploads else (0, 0)
    )

    removed_objects = 0
    if not dry_run:
        for row in planned:
            folder = Path(row["folder"])
            if folder.exists():
                shutil.rmtree(folder, ignore_errors=True)
            db.execute("DELETE FROM sessions WHERE id = ?", (row["id"],))

        enrolled = {
            int(r["object_id"]) for r in db.query("SELECT object_id FROM enrolled_objects")
        }
        orphans = [
            int(r["id"])
            for r in db.query(
                "SELECT id FROM objects WHERE id NOT IN"
                " (SELECT object_id FROM observations WHERE object_id IS NOT NULL)"
            )
            if int(r["id"]) not in enrolled
        ]
        if orphans:
            placeholders = ",".join("?" for _ in orphans)
            db.execute(
                f"DELETE FROM identity_hypotheses WHERE candidate_object_id IN ({placeholders})",
                orphans,
            )
            db.execute(
                f"DELETE FROM relations WHERE subject_object_id IN ({placeholders})"
                f" OR target_object_id IN ({placeholders})",
                [*orphans, *orphans],
            )
            db.execute(f"DELETE FROM enrolled_objects WHERE object_id IN ({placeholders})", orphans)
            db.execute(f"DELETE FROM objects WHERE id IN ({placeholders})", orphans)
            removed_objects = len(orphans)
            db.audit(
                "storage",
                None,
                "purge_objects",
                after={"removed": removed_objects},
                reason="sessions were purged",
            )

        if include_eval:
            for item in (Path(settings.data_dir) / "eval").glob("*"):
                if item.is_file():
                    item.unlink(missing_ok=True)
                elif item.is_dir():
                    shutil.rmtree(item, ignore_errors=True)
        if include_uploads:
            for item in Path(settings.uploads_dir).glob("*"):
                if item.is_file():
                    item.unlink(missing_ok=True)

        if vacuum:
            try:
                db.execute("PRAGMA wal_checkpoint(TRUNCATE)")
                db.execute("VACUUM")
            except Exception:  # pragma: no cover - best effort on a busy database
                pass

    return {
        "dry_run": dry_run,
        "sessions": planned,
        "sessions_removed": 0 if dry_run else len(planned),
        "evidence_bytes": freed,
        "objects_removed": removed_objects,
        "eval_bytes": eval_bytes,
        "eval_files": eval_files,
        "upload_bytes": upload_bytes,
        "upload_files": upload_files,
        "reclaimable_bytes": freed + eval_bytes + upload_bytes,
        "reclaimable_human": human_bytes(freed + eval_bytes + upload_bytes),
        "vacuumed": bool(vacuum and not dry_run),
    }
