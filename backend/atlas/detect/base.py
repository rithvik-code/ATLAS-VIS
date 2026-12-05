"""Detector interfaces."""

from __future__ import annotations

from typing import Protocol

import numpy as np

from atlas.schemas import Detection


class Detector(Protocol):
    name: str

    def detect(self, frame: np.ndarray) -> list[Detection]:
        """Return detections for one BGR frame."""

    def reset(self) -> None:
        """Reset any temporal state (called at the start of each session)."""
