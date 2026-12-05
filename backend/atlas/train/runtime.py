"""Loading the active learned model inside the live pipeline.

Two caches keep the hot path cheap: the resolver asks for the metric on every
new track, and re-reading a 161-float blob per detection would be wasteful.
Both are keyed by a cheap version marker, so a newly trained model takes effect
without restarting the server.
"""

from __future__ import annotations

import logging

import numpy as np

from atlas.db import Database
from atlas.train.metric import MetricModel

logger = logging.getLogger(__name__)

_METRIC_CACHE: dict[str, tuple[int, MetricModel]] = {}
_BANK_CACHE: dict[str, tuple[tuple[int, int], list[dict]]] = {}
_HEAD_CACHE: dict[str, tuple[int, object]] = {}


def invalidate(db: Database) -> None:
    key = str(db.path)
    _METRIC_CACHE.pop(key, None)
    _BANK_CACHE.pop(key, None)
    _HEAD_CACHE.pop(key, None)


def active_metric(db: Database) -> MetricModel | None:
    """The active trained metric, or ``None`` when the system runs on defaults."""
    from atlas.train import registry

    key = str(db.path)
    row = registry.active_model_row(db)
    if row is None:
        _METRIC_CACHE.pop(key, None)
        return None
    cached = _METRIC_CACHE.get(key)
    if cached and cached[0] == int(row["version"]):
        return cached[1]
    try:
        model = registry.load_metric(row)
    except Exception:  # pragma: no cover - corrupted blob
        logger.exception("Could not load identity model version %s", row.get("version"))
        return None
    _METRIC_CACHE[key] = (int(row["version"]), model)
    return model


def enrolled_bank(db: Database) -> list[dict]:
    """Enrolled object prototypes, with the marker used for cache invalidation."""
    from atlas.train.registry import blob_to_array

    key = str(db.path)
    marker_row = db.query_one(
        "SELECT COUNT(*) AS n, COALESCE(MAX(id), 0) AS m FROM enrolled_objects"
    )
    marker = (int(marker_row["n"]), int(marker_row["m"])) if marker_row else (0, 0)
    cached = _BANK_CACHE.get(key)
    if cached and cached[0] == marker:
        return cached[1]
    if marker[0] == 0:
        _BANK_CACHE[key] = (marker, [])
        return []

    rows = db.query("SELECT * FROM enrolled_objects ORDER BY id")
    bank: list[dict] = []
    for row in rows:
        dim = int(row["bank_dim"])
        raw = np.frombuffer(row["prototype_bank"], dtype=np.float32)
        if raw.size % dim != 0:
            continue
        matrix = raw.reshape(-1, dim).astype(np.float64)
        bank.append(
            {
                "object_id": int(row["object_id"]),
                "name": row["name"],
                "label": row["label"],
                "bank": matrix,
                "threshold": float(row["threshold"]),
            }
        )
    _BANK_CACHE[key] = (marker, bank)
    return bank


def classify_label(db: Database, embedding: np.ndarray) -> tuple[str, float] | None:
    """Use the trained head to name a detection the detector left generic.

    Closed-set: it only returns classes present in the training labels, and the
    caller decides whether the confidence is high enough to use.
    """
    from atlas.train.metric import LabelHead

    metric = active_metric(db)
    if metric is None or not metric.label_head:
        return None
    key = str(db.path)
    cached = _HEAD_CACHE.get(key)
    if cached and cached[0] == metric.version:
        head = cached[1]
    else:
        head = LabelHead.from_dict(metric.label_head)
        _HEAD_CACHE[key] = (metric.version, head)
    if not isinstance(head, LabelHead):  # pragma: no cover - defensive
        return None
    return head.predict(embedding)


def match_enrolled(
    bank: list[dict], embedding: np.ndarray, metric: MetricModel | None
) -> tuple[dict, float] | None:
    """Return the best enrollment whose calibrated threshold is met."""
    if not bank or embedding is None:
        return None
    query = metric.transform(embedding) if metric is not None else embedding
    best: tuple[dict, float] | None = None
    for entry in bank:
        matrix = entry["bank"]
        if matrix.shape[1] != query.shape[0]:
            continue
        if metric is not None:
            transformed = metric.transform_matrix(matrix)
            query_vec = metric.transform(embedding)
        else:
            transformed = matrix
            query_vec = embedding
        score = float(np.max(transformed @ query_vec))
        if score >= entry["threshold"] and (best is None or score > best[1]):
            best = (entry, score)
    return best
