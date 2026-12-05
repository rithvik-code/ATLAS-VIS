"""Typed value objects passed between pipeline stages."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

import numpy as np


@dataclass(slots=True)
class Detection:
    """A single detected object in one frame (pixel coordinates)."""

    label: str
    confidence: float
    box: tuple[float, float, float, float]
    class_id: int | None = None
    source: str = "unknown"
    attributes: dict[str, Any] = field(default_factory=dict)

    def as_dict(self) -> dict[str, Any]:
        return {
            "label": self.label,
            "confidence": round(float(self.confidence), 4),
            "box": [round(float(v), 2) for v in self.box],
            "class_id": self.class_id,
            "source": self.source,
            "attributes": self.attributes,
        }


@dataclass(slots=True)
class TrackState:
    """Internal state of a short-horizon track inside one session."""

    track_id: int
    label: str
    box: tuple[float, float, float, float]
    confidence: float
    hits: int = 1
    age: int = 0
    missed: int = 0
    embedding: np.ndarray | None = None
    velocity: tuple[float, float] = (0.0, 0.0)
    first_seen_at: float = 0.0
    last_seen_at: float = 0.0
    observations_saved: int = 0
    best_confidence: float = 0.0
    attributes: dict[str, Any] = field(default_factory=dict)


def iou(a: tuple[float, float, float, float], b: tuple[float, float, float, float]) -> float:
    ax1, ay1, ax2, ay2 = a
    bx1, by1, bx2, by2 = b
    ix1, iy1 = max(ax1, bx1), max(ay1, by1)
    ix2, iy2 = min(ax2, bx2), min(ay2, by2)
    iw, ih = max(0.0, ix2 - ix1), max(0.0, iy2 - iy1)
    inter = iw * ih
    if inter <= 0:
        return 0.0
    area_a = max(0.0, ax2 - ax1) * max(0.0, ay2 - ay1)
    area_b = max(0.0, bx2 - bx1) * max(0.0, by2 - by1)
    union = area_a + area_b - inter
    return float(inter / union) if union > 0 else 0.0


def center(box: tuple[float, float, float, float]) -> tuple[float, float]:
    x1, y1, x2, y2 = box
    return ((x1 + x2) / 2.0, (y1 + y2) / 2.0)


def box_area(box: tuple[float, float, float, float]) -> float:
    x1, y1, x2, y2 = box
    return max(0.0, x2 - x1) * max(0.0, y2 - y1)
