"""Detector factory with graceful degradation."""

from __future__ import annotations

import logging

from atlas.config import Settings
from atlas.detect.base import Detector
from atlas.detect.classical import ClassicalDetector

logger = logging.getLogger(__name__)


def create_detector(settings: Settings, kind: str | None = None) -> Detector:
    """Create a detector.

    Preference order: YOLOv8 through onnxruntime (small, torch-free, fits a
    small host), then Ultralytics (torch), then the classical baseline. The
    classical fallback is a real detector, but it can only label shapes, so the
    dashboard would show generic "object" entries — it is the last resort.
    """
    kind = (kind or settings.detector or "auto").lower()

    if kind in {"auto", "onnx"}:
        try:
            from atlas.detect.onnx_yolo import OnnxYoloDetector

            detector = OnnxYoloDetector(settings)
            if not detector.available():
                raise FileNotFoundError(f"no ONNX weights at {detector.model_path()}")
            logger.info("Detector: YOLOv8 via onnxruntime (%s)", detector.model_path())
            return detector
        except Exception as exc:  # pragma: no cover - environment dependent
            if kind == "onnx":
                raise
            logger.warning("ONNX YOLO unavailable (%s); trying Ultralytics", exc)

    if kind in {"auto", "yolo"}:
        try:
            import ultralytics  # noqa: F401

            from atlas.detect.yolo import YoloDetector

            logger.info("Detector: YOLOv8 via Ultralytics")
            return YoloDetector(settings)
        except Exception as exc:  # pragma: no cover - environment dependent
            if kind == "yolo":
                raise
            logger.warning(
                "YOLO unavailable (%s); using the classical detector, which can "
                "only label generic objects",
                exc,
            )
    # No semantic model: report what foreground subtraction actually supports
    # instead of guessing categories from colour.
    return ClassicalDetector(semantic_labels=False)
