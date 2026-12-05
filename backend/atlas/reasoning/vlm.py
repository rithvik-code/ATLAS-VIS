"""Optional vision-language model adapter.

This is intentionally *not* part of the default path. ATLAS answers questions
from stored memory and cited evidence; a VLM would add free-form description on
top of an evidence crop, which is a different (and much heavier) claim.

The adapter is disabled unless ``ATLAS_VLM_ENABLED=1`` and the model weights are
available locally. When disabled it reports ``available: False`` so the UI can
mark the feature as unavailable instead of faking it.
"""

from __future__ import annotations

import logging

logger = logging.getLogger(__name__)


class VisionLanguageAdapter:
    def __init__(self, model_name: str, enabled: bool = False, device: str = "cpu") -> None:
        self.model_name = model_name
        self.requested = enabled
        self.device = device
        self._pipeline = None
        self._error: str | None = None if enabled else "disabled by configuration"

    @property
    def available(self) -> bool:
        return self._pipeline is not None

    def status(self) -> dict:
        return {
            "requested": self.requested,
            "available": self.available,
            "model": self.model_name,
            "reason": self._error,
            "experimental": True,
        }

    def load(self) -> bool:
        if not self.requested:
            return False
        try:  # pragma: no cover - optional dependency
            from transformers import pipeline

            self._pipeline = pipeline(
                "image-to-text", model=self.model_name, device=-1 if self.device == "cpu" else 0
            )
            self._error = None
            return True
        except Exception as exc:  # pragma: no cover - environment dependent
            self._error = str(exc)
            logger.info("VLM unavailable: %s", exc)
            return False

    def describe(self, image_path: str, question: str) -> dict | None:  # pragma: no cover
        """Return a description for one evidence crop, or None if unavailable."""
        if not self.available:
            return None
        try:
            from PIL import Image

            output = self._pipeline(Image.open(image_path), prompt=question)
            text = output[0].get("generated_text") if output else None
            if not text:
                return None
            return {"text": text, "model": self.model_name, "experimental": True}
        except Exception as exc:
            logger.warning("VLM inference failed: %s", exc)
            return None
