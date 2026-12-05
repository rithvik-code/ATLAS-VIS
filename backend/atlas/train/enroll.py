"""Teach ATLAS a real object from photographs.

Enrollment is the practical form of "know the objects around me": point a
camera at the thing, give it a name, and ATLAS builds a multi-view prototype
bank plus a decision threshold calibrated against everything else it has
already seen. The threshold is measured, not guessed — the accept point is set
above the observed distribution of *other* objects, so a mug does not get
confused with a bottle because of a lucky colour match.

Enrolled objects are recognised across labels: a detector that says "cup" and
a detector that says "object" both resolve to your "mug", because enrollment
overrides the generic class with the name you taught.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np

from atlas.config import Settings
from atlas.db import Database
from atlas.embed import create_embedder
from atlas.embed.base import Embedder
from atlas.memory import store
from atlas.train import registry
from atlas.train.runtime import enrolled_bank

logger = logging.getLogger(__name__)


@dataclass(slots=True)
class EnrollResult:
    object_id: int
    name: str
    label: str
    images: int
    prototypes: int
    threshold: float
    negative_scores: int
    augmented: bool

    def as_dict(self) -> dict:
        return {
            "object_id": self.object_id,
            "name": self.name,
            "label": self.label,
            "images": self.images,
            "prototypes": self.prototypes,
            "threshold": round(self.threshold, 4),
            "negative_scores": self.negative_scores,
            "augmented": self.augmented,
        }


def _load_image(item: Path | str | np.ndarray) -> np.ndarray | None:
    if isinstance(item, np.ndarray):
        return item if item.size else None
    data = cv2.imread(str(item), cv2.IMREAD_COLOR)
    return data if data is not None and data.size else None


def _object_crop(frame: np.ndarray, detector) -> tuple[np.ndarray, float, str]:
    """Pick the object in a photo: best detection, else the centre region."""
    height, width = frame.shape[:2]
    if detector is not None:
        try:
            detections = detector.detect(frame)
        except Exception:  # pragma: no cover - detector must never break enrollment
            logger.exception("detector failed during enrollment")
            detections = []
        if detections:
            best = max(
                detections,
                key=lambda d: (d.box[2] - d.box[0]) * (d.box[3] - d.box[1]) * d.confidence,
            )
            x1, y1, x2, y2 = best.box
            pad_x = (x2 - x1) * 0.08
            pad_y = (y2 - y1) * 0.08
            crop = frame[
                max(0, int(y1 - pad_y)) : min(height, int(y2 + pad_y)),
                max(0, int(x1 - pad_x)) : min(width, int(x2 + pad_x)),
            ]
            if crop.size:
                return crop, float(best.confidence), best.label
    # Centre crop: the user is expected to point at the object.
    margin_x = int(width * 0.14)
    margin_y = int(height * 0.14)
    crop = frame[margin_y : height - margin_y, margin_x : width - margin_x]
    return (crop if crop.size else frame), 0.0, "object"


def _augment_variants(crop: np.ndarray) -> list[np.ndarray]:
    height, width = crop.shape[:2]
    variants = [crop, cv2.flip(crop, 1)]
    for angle in (-8.0, 8.0):
        matrix = cv2.getRotationMatrix2D((width / 2, height / 2), angle, 1.0)
        variants.append(
            cv2.warpAffine(crop, matrix, (width, height), borderMode=cv2.BORDER_REPLICATE)
        )
    for gain in (0.90, 1.10):
        variants.append(np.clip(crop.astype(np.float32) * gain, 0, 255).astype(np.uint8))
    return [v for v in variants if v.size]


def _normalise_bank(vectors: list[np.ndarray], dim: int) -> np.ndarray:
    rows = [v for v in vectors if v is not None and v.shape[0] == dim]
    if not rows:
        raise RuntimeError("no usable descriptors were produced")
    bank = np.stack(rows).astype(np.float64)
    norms = np.linalg.norm(bank, axis=1, keepdims=True)
    return bank / np.clip(norms, 1e-8, None)


def _negative_embeddings(db: Database, limit: int = 800) -> np.ndarray | None:
    rows = db.query(
        "SELECT embedding, embedding_dim FROM observations WHERE embedding IS NOT NULL"
        " ORDER BY id DESC LIMIT ?",
        (limit,),
    )
    vectors = [store.blob_to_embedding(row["embedding"], row["embedding_dim"]) for row in rows]
    vectors = [v for v in vectors if v is not None]
    if not vectors:
        return None
    return np.stack(vectors).astype(np.float64)


def enroll_object(
    db: Database,
    settings: Settings,
    *,
    name: str,
    images: list[Path | str | np.ndarray],
    label: str | None = None,
    detector=None,
    embedder: Embedder | None = None,
) -> EnrollResult:
    embedder = embedder or create_embedder(settings)
    name = name.strip()
    if not name:
        raise ValueError("name is required")
    if not images:
        raise ValueError("at least one image is required")

    vectors: list[np.ndarray] = []
    detected_labels: list[str] = []
    used = 0
    for item in images:
        frame = _load_image(item)
        if frame is None:
            continue
        crop, confidence, detected = _object_crop(frame, detector)
        if crop.size == 0:
            continue
        used += 1
        detected_labels.append(detected)
        for variant in _augment_variants(crop):
            vectors.append(embedder.embed(variant))
    if not vectors:
        raise RuntimeError("no readable images were supplied")

    bank = _normalise_bank(vectors, embedder.dim)
    prototype = bank.mean(axis=0)
    norm = float(np.linalg.norm(prototype))
    prototype = prototype / norm if norm > 0 else prototype

    # Threshold: above everything already in memory, with a margin.
    threshold = 0.80
    negatives = _negative_embeddings(db)
    negative_count = 0
    if negatives is not None and len(negatives):
        from atlas.train.runtime import active_metric

        metric = active_metric(db)
        if metric is not None:
            scaled = metric.transform_matrix(bank)
            neg = metric.transform_matrix(negatives)
            scores = (neg @ scaled.T).max(axis=1)
        else:
            scores = (negatives @ bank.T).max(axis=1)
        negative_count = int(scores.shape[0])
        observed_max = float(scores.max())
        observed_p995 = float(np.percentile(scores, 99.5))
        threshold = max(observed_max + 0.015, observed_p995 + 0.02, 0.55)
        threshold = min(threshold, 0.96)
    threshold = round(threshold, 4)

    resolved_label = (label or (max(set(detected_labels), key=detected_labels.count)
                                if detected_labels else "object")).strip() or "object"
    if resolved_label == "object" and label:
        resolved_label = label

    existing = db.query_one(
        "SELECT id, meta_json FROM objects WHERE lower(canonical_name) = lower(?) AND status = 'active'",
        (name,),
    )
    from atlas.db import utc_now

    previous_bank = None
    if existing is not None:
        object_id = int(existing["id"])
        row = db.query_one("SELECT prototype_bank, bank_dim FROM enrolled_objects WHERE object_id = ?", (object_id,))
        if row is not None:
            dim = int(row["bank_dim"])
            raw = np.frombuffer(row["prototype_bank"], dtype=np.float32)
            if raw.size % dim == 0:
                previous_bank = raw.reshape(-1, dim).astype(np.float64)
    else:
        object_id = store.create_object(
            db,
            label=resolved_label,
            canonical_name=name,
            timestamp=utc_now(),
            prototype=prototype,
            confidence=0.9,
            meta={"enrolled": True, "enrolled_images": used},
        )

    if previous_bank is not None and previous_bank.shape[1] == bank.shape[1]:
        bank = _normalise_bank(
            [*previous_bank.tolist(), *bank.tolist()], bank.shape[1]
        )[-48:]

    registry.save_enrollment(
        db,
        object_id=object_id,
        name=name,
        label=resolved_label,
        bank=bank,
        threshold=threshold,
        image_count=used,
        meta={"detected_labels": sorted(set(detected_labels)), "augmented": True},
    )
    db.execute(
        "UPDATE objects SET prototype = ?, embedding_dim = ?, identity_confidence = ?,"
        " label = ?, meta_json = ? WHERE id = ?",
        (
            store.embedding_to_blob(prototype.astype(np.float32)),
            int(prototype.shape[0]),
            0.95,
            resolved_label,
            '{"enrolled": true, "enrolled_images": %d}' % used,
            object_id,
        ),
    )
    db.audit(
        "object",
        object_id,
        "enrolled",
        after={"name": name, "images": used, "threshold": threshold,
               "prototypes": int(bank.shape[0]), "negatives": negative_count},
        reason="user enrollment",
    )
    logger.info("Enrolled %r as object %s (threshold %.2f)", name, object_id, threshold)
    return EnrollResult(
        object_id=object_id,
        name=name,
        label=resolved_label,
        images=used,
        prototypes=int(bank.shape[0]),
        threshold=threshold,
        negative_scores=negative_count,
        augmented=True,
    )


def enrolled_summary(db: Database) -> dict:
    bank = enrolled_bank(db)
    return {
        "enrolled": registry.list_enrollments(db),
        "prototype_count": int(sum(entry["bank"].shape[0] for entry in bank)),
    }
