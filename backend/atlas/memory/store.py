"""Repository functions over the SQLite schema.

All long-term memory reads/writes funnel through here so provenance and the
audit trail stay consistent.
"""

from __future__ import annotations

import json
import sqlite3
from datetime import datetime, timedelta, timezone
from typing import Any, Iterable

import numpy as np

from atlas.db import Database, utc_now


# --------------------------------------------------------------------------
# serialisation helpers
# --------------------------------------------------------------------------
def embedding_to_blob(vec: np.ndarray | None) -> bytes | None:
    if vec is None:
        return None
    return np.asarray(vec, dtype=np.float32).tobytes()


def blob_to_embedding(blob: bytes | None, dim: int | None) -> np.ndarray | None:
    if not blob or not dim:
        return None
    return np.frombuffer(blob, dtype=np.float32).copy()


def as_dict(row: sqlite3.Row | None) -> dict[str, Any] | None:
    return dict(row) if row is not None else None


def parse_iso(value: str | None) -> datetime | None:
    if not value:
        return None
    try:
        return datetime.fromisoformat(value.replace("Z", "+00:00"))
    except ValueError:
        return None


# --------------------------------------------------------------------------
# sessions
# --------------------------------------------------------------------------
def create_session(
    db: Database,
    *,
    name: str,
    source_type: str,
    source_path: str | None = None,
    started_at: str | None = None,
    fps: float | None = None,
    width: int | None = None,
    height: int | None = None,
    frame_count: int | None = None,
    status: str = "pending",
    detector: str | None = None,
    embedder: str | None = None,
    notes: str | None = None,
    meta: dict | None = None,
) -> int:
    cur = db.execute(
        "INSERT INTO sessions(name, source_type, source_path, started_at, fps, width,"
        " height, frame_count, status, detector, embedder, notes, meta_json)"
        " VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?)",
        (
            name,
            source_type,
            source_path,
            started_at or utc_now(),
            fps,
            width,
            height,
            frame_count,
            status,
            detector,
            embedder,
            notes,
            json.dumps(meta) if meta else None,
        ),
    )
    return int(cur.lastrowid)


def update_session(db: Database, session_id: int, **fields: Any) -> None:
    if not fields:
        return
    allowed = {
        "name", "ended_at", "fps", "width", "height", "frame_count",
        "processed_frames", "status", "notes", "detector", "embedder", "sampling_json",
    }
    clean = {k: v for k, v in fields.items() if k in allowed}
    if not clean:
        return
    assignments = ", ".join(f"{key} = ?" for key in clean)
    db.execute(f"UPDATE sessions SET {assignments} WHERE id = ?", [*clean.values(), session_id])


def get_session(db: Database, session_id: int) -> dict | None:
    return as_dict(db.query_one("SELECT * FROM sessions WHERE id = ?", (session_id,)))


def list_sessions(db: Database, limit: int = 100) -> list[dict]:
    rows = db.query(
        "SELECT s.*,"
        " (SELECT COUNT(*) FROM observations o WHERE o.session_id = s.id) AS observation_count,"
        " (SELECT COUNT(DISTINCT o.object_id) FROM observations o WHERE o.session_id = s.id) AS object_count,"
        " (SELECT COUNT(*) FROM events e WHERE e.session_id = s.id) AS event_count"
        " FROM sessions s ORDER BY datetime(s.started_at) DESC LIMIT ?",
        (limit,),
    )
    return [dict(r) for r in rows]


def delete_session(db: Database, session_id: int) -> None:
    db.execute("DELETE FROM sessions WHERE id = ?", (session_id,))
    db.execute("DELETE FROM events WHERE session_id IS NOT NULL AND session_id NOT IN (SELECT id FROM sessions)")


def delete_orphan_objects(db: Database) -> int:
    """Remove object rows that no longer have any observation backing them."""
    orphans = db.query(
        "SELECT id FROM objects WHERE id NOT IN"
        " (SELECT object_id FROM observations WHERE object_id IS NOT NULL)"
    )
    if not orphans:
        return 0
    ids = [int(r["id"]) for r in orphans]
    placeholders = ",".join("?" for _ in ids)
    db.execute(f"DELETE FROM identity_hypotheses WHERE candidate_object_id IN ({placeholders})", ids)
    db.execute(f"DELETE FROM relations WHERE subject_object_id IN ({placeholders})", ids)
    db.execute(f"DELETE FROM objects WHERE id IN ({placeholders})", ids)
    db.audit("object", None, "orphan_cleanup", after={"removed": len(ids)}, reason="no observations remained")
    return len(ids)


# --------------------------------------------------------------------------
# objects
# --------------------------------------------------------------------------
def create_object(
    db: Database,
    *,
    label: str,
    canonical_name: str,
    timestamp: str,
    prototype: np.ndarray | None,
    confidence: float,
    meta: dict | None = None,
) -> int:
    cur = db.execute(
        "INSERT INTO objects(label, canonical_name, first_seen, last_seen,"
        " observation_count, session_count, identity_confidence, prototype,"
        " embedding_dim, meta_json) VALUES (?,?,?,?,0,0,?,?,?,?)",
        (
            label,
            canonical_name,
            timestamp,
            timestamp,
            confidence,
            embedding_to_blob(prototype),
            int(prototype.shape[0]) if prototype is not None else None,
            json.dumps(meta) if meta else None,
        ),
    )
    return int(cur.lastrowid)


def next_canonical_name(db: Database, label: str) -> str:
    count = db.scalar("SELECT COUNT(*) FROM objects WHERE label = ?", (label,), default=0)
    return f"{label.title()} {int(count) + 1}"


def refresh_object_stats(db: Database, object_id: int) -> None:
    row = db.query_one(
        "SELECT COUNT(*) AS n, COUNT(DISTINCT session_id) AS s, MAX(observed_at) AS last,"
        " MIN(observed_at) AS first FROM observations WHERE object_id = ?",
        (object_id,),
    )
    if row is None:
        return
    db.execute(
        "UPDATE objects SET observation_count = ?, session_count = ?, last_seen = COALESCE(?, last_seen),"
        " first_seen = COALESCE(?, first_seen) WHERE id = ?",
        (row["n"], row["s"], row["last"], row["first"], object_id),
    )


def update_object_prototype(
    db: Database, object_id: int, embedding: np.ndarray, count: int, confidence: float
) -> None:
    row = db.query_one("SELECT prototype, embedding_dim FROM objects WHERE id = ?", (object_id,))
    if row is None:
        return
    old = blob_to_embedding(row["prototype"], row["embedding_dim"])
    if old is None or old.shape != embedding.shape:
        merged = embedding
    else:
        weight = 1.0 / max(2, count + 1)
        merged = (1 - weight) * old + weight * embedding
        norm = np.linalg.norm(merged)
        merged = merged / norm if norm > 0 else merged
    db.execute(
        "UPDATE objects SET prototype = ?, embedding_dim = ?, identity_confidence = ?,"
        " last_seen = ? WHERE id = ?",
        (
            embedding_to_blob(merged),
            int(merged.shape[0]),
            float(np.clip(confidence, 0.0, 0.99)),
            utc_now(),
            object_id,
        ),
    )


def get_object(db: Database, object_id: int) -> dict | None:
    return as_dict(db.query_one("SELECT * FROM objects WHERE id = ?", (object_id,)))


def list_objects(db: Database, search: str | None = None, limit: int = 200) -> list[dict]:
    params: list[Any] = []
    clause = ""
    if search:
        clause = " WHERE o.label LIKE ? OR o.canonical_name LIKE ?"
        params.extend([f"%{search}%", f"%{search}%"])
    rows = db.query(
        "SELECT o.*, (SELECT COUNT(*) FROM observations ob WHERE ob.object_id = o.id) AS obs_count"
        " FROM objects o" + clause + " ORDER BY datetime(o.last_seen) DESC LIMIT ?",
        [*params, limit],
    )
    out = []
    for row in rows:
        item = dict(row)
        item.pop("prototype", None)
        thumb = db.query_one(
            "SELECT thumbnail_path FROM observations WHERE object_id = ?"
            " ORDER BY confidence DESC LIMIT 1",
            (row["id"],),
        )
        item["thumbnail_path"] = thumb["thumbnail_path"] if thumb else None
        out.append(item)
    return out


# --------------------------------------------------------------------------
# observations
# --------------------------------------------------------------------------
def add_observation(
    db: Database,
    *,
    session_id: int,
    object_id: int | None,
    track_id: int | None,
    frame_index: int,
    t_sec: float,
    observed_at: str,
    label: str,
    confidence: float,
    identity_confidence: float,
    identity_state: str,
    box: tuple[float, float, float, float],
    embedding: np.ndarray | None,
    thumbnail_path: str | None,
    evidence_path: str | None,
    zone: str | None = None,
    meta: dict | None = None,
) -> int:
    cur = db.execute(
        "INSERT INTO observations(session_id, object_id, track_id, frame_index, t_sec,"
        " observed_at, label, confidence, identity_confidence, identity_state, x1, y1,"
        " x2, y2, zone, embedding, embedding_dim, thumbnail_path, evidence_path, meta_json)"
        " VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?)",
        (
            session_id,
            object_id,
            track_id,
            frame_index,
            t_sec,
            observed_at,
            label,
            confidence,
            identity_confidence,
            identity_state,
            float(box[0]),
            float(box[1]),
            float(box[2]),
            float(box[3]),
            zone,
            embedding_to_blob(embedding),
            int(embedding.shape[0]) if embedding is not None else None,
            thumbnail_path,
            evidence_path,
            json.dumps(meta) if meta else None,
        ),
    )
    return int(cur.lastrowid)


def get_observation(db: Database, observation_id: int) -> dict | None:
    row = as_dict(db.query_one("SELECT * FROM observations WHERE id = ?", (observation_id,)))
    if row:
        row.pop("embedding", None)
    return row


def list_object_observations(db: Database, object_id: int, limit: int = 200) -> list[dict]:
    rows = db.query(
        "SELECT o.*, s.name AS session_name, s.source_type FROM observations o"
        " JOIN sessions s ON s.id = o.session_id WHERE o.object_id = ?"
        " ORDER BY datetime(o.observed_at) DESC LIMIT ?",
        (object_id, limit),
    )
    out = []
    for r in rows:
        item = dict(r)
        item.pop("embedding", None)
        item.pop("scene_fingerprint", None)
        out.append(item)
    return out


def find_recent_object_near(
    db: Database,
    *,
    session_id: int,
    label: str,
    box: tuple[float, float, float, float],
    t_sec: float,
    max_seconds: float = 6.0,
    max_distance: float = 0.20,
) -> tuple[int, float] | None:
    """Find a recently observed object of the same class near a box.

    Used as a spatio-temporal continuity prior when a short-horizon track dies
    and is re-created: the same object should not become a new identity just
    because a detection was missed for a few frames.
    """
    cx = (box[0] + box[2]) / 2.0
    cy = (box[1] + box[3]) / 2.0
    rows = db.query(
        "SELECT object_id, x1, y1, x2, y2, t_sec FROM observations"
        " WHERE session_id = ? AND object_id IS NOT NULL AND label = ? AND t_sec >= ?"
        " ORDER BY t_sec DESC LIMIT 40",
        (session_id, label, t_sec - max_seconds),
    )
    best: tuple[int, float] | None = None
    for row in rows:
        ocx = (float(row["x1"]) + float(row["x2"])) / 2.0
        ocy = (float(row["y1"]) + float(row["y2"])) / 2.0
        distance = ((cx - ocx) ** 2 + (cy - ocy) ** 2) ** 0.5
        if distance > max_distance:
            continue
        if best is None or distance < best[1]:
            best = (int(row["object_id"]), distance)
    return best


def session_embeddings(db: Database) -> tuple[list[int], np.ndarray]:
    rows = db.query(
        "SELECT id, embedding, embedding_dim FROM observations"
        " WHERE embedding IS NOT NULL ORDER BY id"
    )
    ids: list[int] = []
    vectors: list[np.ndarray] = []
    for row in rows:
        vec = blob_to_embedding(row["embedding"], row["embedding_dim"])
        if vec is None:
            continue
        ids.append(int(row["id"]))
        vectors.append(vec)
    if not vectors:
        return [], np.zeros((0, 0), dtype=np.float32)
    return ids, np.vstack(vectors)


# --------------------------------------------------------------------------
# events
# --------------------------------------------------------------------------
def add_event(
    db: Database,
    *,
    session_id: int | None,
    object_id: int | None,
    observation_id: int | None,
    kind: str,
    description: str,
    confidence: float,
    occurred_at: str,
    frame_index: int | None = None,
    t_sec: float | None = None,
    evidence_path: str | None = None,
    status: str = "active",
    meta: dict | None = None,
) -> int:
    cur = db.execute(
        "INSERT INTO events(session_id, object_id, observation_id, kind, description,"
        " confidence, occurred_at, frame_index, t_sec, evidence_path, status, meta_json)"
        " VALUES (?,?,?,?,?,?,?,?,?,?,?,?)",
        (
            session_id,
            object_id,
            observation_id,
            kind,
            description,
            float(confidence),
            occurred_at,
            frame_index,
            t_sec,
            evidence_path,
            status,
            json.dumps(meta) if meta else None,
        ),
    )
    return int(cur.lastrowid)


def list_events(
    db: Database,
    *,
    limit: int = 100,
    session_id: int | None = None,
    object_id: int | None = None,
    kind: str | None = None,
    since: str | None = None,
) -> list[dict]:
    clauses = []
    params: list[Any] = []
    if session_id is not None:
        clauses.append("e.session_id = ?")
        params.append(session_id)
    if object_id is not None:
        clauses.append("e.object_id = ?")
        params.append(object_id)
    if kind:
        clauses.append("e.kind = ?")
        params.append(kind)
    if since:
        clauses.append("datetime(e.occurred_at) >= datetime(?)")
        params.append(since)
    where = f"WHERE {' AND '.join(clauses)}" if clauses else ""
    rows = db.query(
        f"SELECT e.*, o.canonical_name AS object_name, o.label AS object_label,"
        f" s.name AS session_name FROM events e"
        f" LEFT JOIN objects o ON o.id = e.object_id"
        f" LEFT JOIN sessions s ON s.id = e.session_id {where}"
        f" ORDER BY datetime(e.occurred_at) DESC LIMIT ?",
        [*params, limit],
    )
    return [dict(r) for r in rows]


# --------------------------------------------------------------------------
# relations
# --------------------------------------------------------------------------
def upsert_relation(
    db: Database,
    *,
    subject_object_id: int,
    predicate: str,
    target_object_id: int | None,
    target_label: str | None,
    confidence: float,
    state: str,
    session_id: int,
    frame_index: int,
    observed_at: str,
) -> None:
    row = db.query_one(
        "SELECT id, occurrences, confidence FROM relations WHERE subject_object_id = ?"
        " AND predicate = ? AND IFNULL(target_object_id, -1) = ? AND IFNULL(target_label, '') = ?",
        (subject_object_id, predicate, target_object_id if target_object_id is not None else -1,
         target_label or ""),
    )
    if row is None:
        db.execute(
            "INSERT INTO relations(subject_object_id, predicate, target_object_id, target_label,"
            " confidence, state, session_id, frame_index, first_seen, last_seen, occurrences)"
            " VALUES (?,?,?,?,?,?,?,?,?,?,1)",
            (
                subject_object_id,
                predicate,
                target_object_id,
                target_label,
                confidence,
                state,
                session_id,
                frame_index,
                observed_at,
                observed_at,
            ),
        )
        return
    occurrences = int(row["occurrences"]) + 1
    blended = 0.8 * float(row["confidence"]) + 0.2 * confidence
    db.execute(
        "UPDATE relations SET occurrences = ?, confidence = ?, last_seen = ?,"
        " state = CASE WHEN state = 'verified' OR ? = 'verified' THEN 'verified' ELSE 'estimated' END"
        " WHERE id = ?",
        (occurrences, blended, observed_at, state, row["id"]),
    )


def list_relations(db: Database, limit: int = 300, session_id: int | None = None) -> list[dict]:
    where = "WHERE r.session_id = ?" if session_id else ""
    params: list[Any] = [session_id] if session_id else []
    rows = db.query(
        "SELECT r.*, s.canonical_name AS subject_name, s.label AS subject_label,"
        " t.canonical_name AS target_name FROM relations r"
        " JOIN objects s ON s.id = r.subject_object_id"
        " LEFT JOIN objects t ON t.id = r.target_object_id "
        f"{where} ORDER BY r.occurrences DESC, r.confidence DESC LIMIT ?",
        [*params, limit],
    )
    return [dict(r) for r in rows]


# --------------------------------------------------------------------------
# identity hypotheses
# --------------------------------------------------------------------------
def add_hypothesis(
    db: Database,
    *,
    observation_id: int,
    candidate_object_id: int,
    score: float,
    reason: str,
) -> int:
    cur = db.execute(
        "INSERT INTO identity_hypotheses(observation_id, candidate_object_id, score, state,"
        " reason, created_at) VALUES (?,?,?,'open',?,?)",
        (observation_id, candidate_object_id, score, reason, utc_now()),
    )
    return int(cur.lastrowid)


def list_hypotheses(db: Database, state: str | None = "open", limit: int = 100) -> list[dict]:
    where = "WHERE h.state = ?" if state else ""
    params: list[Any] = [state] if state else []
    rows = db.query(
        "SELECT h.*, o.canonical_name AS candidate_name, ob.label AS observation_label,"
        " ob.observed_at, ob.thumbnail_path FROM identity_hypotheses h"
        " JOIN objects o ON o.id = h.candidate_object_id"
        " JOIN observations ob ON ob.id = h.observation_id "
        f"{where} ORDER BY h.score DESC LIMIT ?",
        [*params, limit],
    )
    return [dict(r) for r in rows]


# --------------------------------------------------------------------------
# aggregate views
# --------------------------------------------------------------------------
def overview_stats(db: Database) -> dict:
    sessions = db.scalar("SELECT COUNT(*) FROM sessions", default=0)
    objects = db.scalar("SELECT COUNT(*) FROM objects", default=0)
    observations = db.scalar("SELECT COUNT(*) FROM observations", default=0)
    events = db.scalar("SELECT COUNT(*) FROM events", default=0)
    relations = db.scalar("SELECT COUNT(*) FROM relations", default=0)
    open_hypotheses = db.scalar(
        "SELECT COUNT(*) FROM identity_hypotheses WHERE state = 'open'", default=0
    )
    avg_conf = db.scalar("SELECT AVG(identity_confidence) FROM objects", default=0.0) or 0.0
    obs_bytes = db.scalar(
        "SELECT SUM(LENGTH(embedding)) FROM observations WHERE embedding IS NOT NULL", default=0
    ) or 0
    span = db.query_one(
        "SELECT MIN(observed_at) AS first, MAX(observed_at) AS last FROM observations"
    )
    kinds = db.query(
        "SELECT kind, COUNT(*) AS n FROM events GROUP BY kind ORDER BY n DESC"
    )
    return {
        "sessions": int(sessions),
        "objects": int(objects),
        "observations": int(observations),
        "events": int(events),
        "relations": int(relations),
        "open_hypotheses": int(open_hypotheses),
        "mean_identity_confidence": round(float(avg_conf), 4),
        "embedding_bytes": int(obs_bytes),
        "first_observation": span["first"] if span else None,
        "last_observation": span["last"] if span else None,
        "event_kinds": [dict(r) for r in kinds],
    }


def observations_between(db: Database, start: str, end: str) -> list[dict]:
    rows = db.query(
        "SELECT * FROM observations WHERE datetime(observed_at) BETWEEN datetime(?) AND datetime(?)"
        " ORDER BY datetime(observed_at) ASC",
        (start, end),
    )
    return [dict(r) for r in rows]


def utc_iso(dt: datetime) -> str:
    return dt.astimezone(timezone.utc).isoformat(timespec="seconds")


def day_bounds(day_offset: int = 0) -> tuple[str, str]:
    now = datetime.now(timezone.utc) + timedelta(days=day_offset)
    start = now.replace(hour=0, minute=0, second=0, microsecond=0)
    return utc_iso(start), utc_iso(start + timedelta(days=1))
