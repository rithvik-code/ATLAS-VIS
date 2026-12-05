"""Persistence for trained models and object enrollments."""

from __future__ import annotations

import json

import numpy as np

from atlas.db import Database, utc_now
from atlas.train.metric import LabelHead, MetricModel


def _array_to_blob(array: np.ndarray) -> bytes:
    return np.asarray(array, dtype=np.float32).tobytes()


def blob_to_array(blob: bytes, dim: int) -> np.ndarray:
    return np.frombuffer(blob, dtype=np.float32, count=dim).astype(np.float64)


# --------------------------------------------------------------------------
# identity models
# --------------------------------------------------------------------------
def save_model(
    db: Database,
    *,
    embedder: str,
    projection: np.ndarray,
    rank: int,
    high: float,
    low: float,
    metrics: dict,
    dataset: dict,
    label_head: LabelHead | None,
    notes: str | None = None,
) -> int:
    version = int(db.scalar("SELECT COALESCE(MAX(version), 0) FROM identity_models", default=0)) + 1
    db.execute(
        "INSERT INTO identity_models(version, created_at, embedder, dim, weights, high, low,"
        " label_head_json, metrics_json, dataset_json, active, notes, rank)"
        " VALUES (?,?,?,?,?,?,?,?,?,?,0,?,?)",
        (
            version,
            utc_now(),
            embedder,
            int(projection.shape[0]),
            _array_to_blob(np.asarray(projection).reshape(-1)),
            float(high),
            float(low),
            json.dumps(label_head.to_dict()) if label_head else None,
            json.dumps(metrics, default=str),
            json.dumps(dataset, default=str),
            notes,
            int(rank),
        ),
    )
    return version


def activate_model(db: Database, version: int) -> None:
    db.execute("UPDATE identity_models SET active = 0")
    db.execute("UPDATE identity_models SET active = 1 WHERE version = ?", (version,))
    db.audit("identity_model", None, "activated", after={"version": version})
    from atlas.train.runtime import invalidate

    invalidate(db)


def active_model_row(db: Database) -> dict | None:
    row = db.query_one("SELECT * FROM identity_models WHERE active = 1 ORDER BY version DESC LIMIT 1")
    return dict(row) if row else None


def list_models(db: Database, limit: int = 20) -> list[dict]:
    rows = db.query(
        "SELECT id, version, created_at, embedder, dim, rank, high, low, metrics_json,"
        " dataset_json, active, notes FROM identity_models ORDER BY version DESC LIMIT ?",
        (limit,),
    )
    out = []
    for row in rows:
        item = dict(row)
        item["metrics"] = json.loads(item.pop("metrics_json") or "{}")
        item["dataset"] = json.loads(item.pop("dataset_json") or "{}")
        out.append(item)
    return out


def load_metric(row: dict) -> MetricModel:
    head = None
    if row.get("label_head_json"):
        head = LabelHead.from_dict(json.loads(row["label_head_json"]))
    dim = int(row["dim"])
    rank = int(row.get("rank") or 0)
    flat = np.frombuffer(row["weights"], dtype=np.float32)
    if rank >= 2:
        projection = flat.reshape(dim, rank).astype(np.float64).copy()
    else:
        projection = flat[:dim].astype(np.float64).copy()
    return MetricModel(
        projection=projection,
        high=float(row["high"]),
        low=float(row["low"]),
        version=int(row["version"]),
        rank=rank,
        label_head=head.to_dict() if head else None,
        meta={"embedder": row["embedder"]},
    )


# --------------------------------------------------------------------------
# training runs
# --------------------------------------------------------------------------
def add_run(
    db: Database,
    *,
    kind: str,
    metrics: dict,
    duration_sec: float,
    model_version: int | None = None,
    status: str = "done",
    error: str | None = None,
) -> int:
    cur = db.execute(
        "INSERT INTO training_runs(created_at, kind, model_version, duration_sec, metrics_json,"
        " status, error) VALUES (?,?,?,?,?,?,?)",
        (utc_now(), kind, model_version, round(duration_sec, 2),
         json.dumps(metrics, default=str), status, error),
    )
    return int(cur.lastrowid)


def list_runs(db: Database, limit: int = 20) -> list[dict]:
    rows = db.query("SELECT * FROM training_runs ORDER BY id DESC LIMIT ?", (limit,))
    out = []
    for row in rows:
        item = dict(row)
        item["metrics"] = json.loads(item.pop("metrics_json") or "{}")
        out.append(item)
    return out


# --------------------------------------------------------------------------
# enrollments
# --------------------------------------------------------------------------
def save_enrollment(
    db: Database,
    *,
    object_id: int,
    name: str,
    label: str,
    bank: np.ndarray,
    threshold: float,
    image_count: int,
    meta: dict | None = None,
) -> int:
    existing = db.query_one("SELECT id FROM enrolled_objects WHERE object_id = ?", (object_id,))
    payload = (
        name,
        label,
        bank.astype(np.float32).tobytes(),
        int(bank.shape[1]),
        float(threshold),
        image_count,
        json.dumps(meta) if meta else None,
    )
    if existing:
        db.execute(
            "UPDATE enrolled_objects SET name = ?, label = ?, prototype_bank = ?, bank_dim = ?,"
            " threshold = ?, image_count = ?, meta_json = ? WHERE object_id = ?",
            (*payload, object_id),
        )
        enrollment_id = int(existing["id"])
    else:
        cur = db.execute(
            "INSERT INTO enrolled_objects(object_id, created_at, name, label, prototype_bank,"
            " bank_dim, threshold, image_count, meta_json) VALUES (?,?,?,?,?,?,?,?,?)",
            (object_id, utc_now(), *payload),
        )
        enrollment_id = int(cur.lastrowid)
    from atlas.train.runtime import invalidate

    invalidate(db)
    return enrollment_id


def list_enrollments(db: Database) -> list[dict]:
    rows = db.query(
        "SELECT e.id, e.object_id, e.name, e.label, e.bank_dim, e.threshold, e.image_count,"
        " e.created_at, e.meta_json, (SELECT COUNT(*) FROM observations o WHERE o.object_id = e.object_id)"
        " AS observations, (SELECT thumbnail_path FROM observations o WHERE o.object_id = e.object_id"
        " ORDER BY confidence DESC LIMIT 1) AS thumbnail"
        " FROM enrolled_objects e ORDER BY e.created_at DESC"
    )
    out = []
    for row in rows:
        item = dict(row)
        item["meta"] = json.loads(item.pop("meta_json") or "{}")
        out.append(item)
    return out


def delete_enrollment(db: Database, object_id: int) -> bool:
    cur = db.execute("DELETE FROM enrolled_objects WHERE object_id = ?", (object_id,))
    from atlas.train.runtime import invalidate

    invalidate(db)
    return cur.rowcount > 0
