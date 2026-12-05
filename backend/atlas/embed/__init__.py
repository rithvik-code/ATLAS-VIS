"""Embedder factory."""

from __future__ import annotations

import logging

from atlas.config import Settings
from atlas.embed.base import Embedder, l2_normalize
from atlas.embed.local import LocalAppearanceEmbedder

logger = logging.getLogger(__name__)


def create_embedder(settings: Settings, kind: str | None = None) -> Embedder:
    kind = (kind or settings.embedder or "auto").lower()
    if kind in {"clip", "auto"}:
        try:
            from atlas.embed.clip import ClipEmbedder

            return ClipEmbedder(
                settings.clip_model,
                device=settings.device,
                allow_download=settings.allow_model_download,
            )
        except Exception as exc:
            if kind == "clip":
                raise
            logger.info("Using local appearance embeddings (%s)", exc)
    return LocalAppearanceEmbedder()


__all__ = ["create_embedder", "l2_normalize", "Embedder", "LocalAppearanceEmbedder"]
