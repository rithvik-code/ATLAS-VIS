"""CLIP image embedder (optional, transformers backend).

Enable with ``ATLAS_EMBEDDER=clip`` and ``ATLAS_ALLOW_MODEL_DOWNLOAD=1`` the
first time, or pre-populate the Hugging Face cache. On a CPU laptop CLIP
ViT-B/32 costs roughly 40-90 ms per crop, so the pipeline batches crops.
"""

from __future__ import annotations

import logging

import cv2
import numpy as np

from atlas.embed.base import l2_normalize

logger = logging.getLogger(__name__)


class ClipEmbedder:
    name = "clip-vit-b32"

    def __init__(self, model_id: str = "openai/clip-vit-base-patch32", device: str = "cpu",
                 allow_download: bool = False) -> None:
        import torch
        from transformers import CLIPModel, CLIPProcessor

        self._torch = torch
        self.device = device if device != "auto" else "cpu"
        local_only = not allow_download
        try:
            self.model = CLIPModel.from_pretrained(model_id, local_files_only=local_only)
            self.processor = CLIPProcessor.from_pretrained(model_id, local_files_only=local_only)
        except Exception as exc:
            raise RuntimeError(
                f"CLIP model '{model_id}' is not available locally ({exc}). "
                "Set ATLAS_ALLOW_MODEL_DOWNLOAD=1 to fetch ~600 MB, or use ATLAS_EMBEDDER=local."
            ) from exc
        self.model.to(self.device).eval()
        with torch.no_grad():
            probe = self.model.get_image_features(
                **self.processor(images=np.zeros((32, 32, 3), dtype=np.uint8),
                                 return_tensors="pt").to(self.device)
            )
        self.dim = int(probe.shape[-1])
        logger.info("CLIP embedder ready (%s, dim=%d)", self.name, self.dim)

    def embed(self, bgr_crop: np.ndarray) -> np.ndarray:
        if bgr_crop is None or bgr_crop.size == 0:
            return np.zeros(self.dim, dtype=np.float32)
        rgb = cv2.cvtColor(bgr_crop, cv2.COLOR_BGR2RGB)
        inputs = self.processor(images=rgb, return_tensors="pt").to(self.device)
        with self._torch.no_grad():
            features = self.model.get_image_features(**inputs)
        return l2_normalize(features[0].cpu().numpy())
