"""YOLO detector adapter (Ultralytics, CPU by default)."""

from __future__ import annotations

import logging
from pathlib import Path

import numpy as np

from atlas.config import Settings
from atlas.schemas import Detection

logger = logging.getLogger(__name__)


class YoloDetector:
    """Wraps a small Ultralytics YOLO model.

    The model is loaded lazily so the API can start without paying the cost
    when no video is being processed.
    """

    name = "yolo"

    def __init__(self, settings: Settings) -> None:
        self.settings = settings
        self._model = None
        self._class_filter: set[int] | None = None

    def _load(self):
        if self._model is not None:
            return self._model
        from ultralytics import YOLO  # imported lazily: heavy dependency

        model_path = self.settings.yolo_model
        local = Path(model_path)
        if not local.exists():
            candidate = self.settings.models_dir / Path(model_path).name
            if candidate.exists():
                model_path = str(candidate)
        logger.info("Loading YOLO model %s (device=%s)", model_path, self.settings.device)
        model = YOLO(model_path)
        names = model.names
        allow = set(self.settings.class_allowlist)
        self._class_filter = {
            int(idx) for idx, label in names.items() if label in allow
        } or None
        self._model = model
        return model

    def detect(self, frame: np.ndarray) -> list[Detection]:
        model = self._load()
        device = self.settings.device
        if device == "auto":
            device = "cpu"
        results = model.predict(
            frame,
            imgsz=self.settings.yolo_imgsz,
            conf=self.settings.yolo_conf,
            device=device,
            verbose=False,
            classes=sorted(self._class_filter) if self._class_filter else None,
        )
        detections: list[Detection] = []
        for result in results:
            names = result.names
            if result.boxes is None:
                continue
            for box in result.boxes:
                cls_id = int(box.cls.item())
                conf = float(box.conf.item())
                xyxy = box.xyxy[0].tolist()
                detections.append(
                    Detection(
                        label=str(names.get(cls_id, f"class_{cls_id}")),
                        confidence=conf,
                        box=(float(xyxy[0]), float(xyxy[1]), float(xyxy[2]), float(xyxy[3])),
                        class_id=cls_id,
                        source="yolo",
                    )
                )
        return detections

    def reset(self) -> None:  # stateless
        return None
