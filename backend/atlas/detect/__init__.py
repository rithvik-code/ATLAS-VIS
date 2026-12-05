"""Detector factory with graceful degradation."""

from __future__ import annotations

import logging

from atlas.config import Settings
from atlas.detect.base import Detector
from atlas.detect.classical import ClassicalDetector

logger = logging.getLogger(__name__)


def create_detector(settings: Settings, kind: str | None = None) -> Detector:
    """Create a detector. ``auto`` prefers YOLO and falls back to classical."""
    kind = (kind or settings.detector or "auto").lower()
    if kind in {"yolo", "auto"}:
        try:
            import ultralytics  # noqa: F401

            from atlas.detect.yolo import YoloDetector

            return YoloDetector(settings)
        except Exception as exc:  # pragma: no cover - environment dependent
            if kind == "yolo":
                raise
            logger.warning("YOLO unavailable (%s); using classical detector", exc)
    return ClassicalDetector()
