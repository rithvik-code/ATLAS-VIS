"""Local, dependency-light appearance descriptor.

Used when CLIP weights are unavailable (the default, so ATLAS works fully
offline). The descriptor fuses colour histograms, coarse spatial layout and
edge orientation statistics. It is deliberately cheap: ~0.1 ms per crop on a
laptop CPU.

Note: this is a *baseline* appearance model. It is robust to mild lighting and
scale change but not to large viewpoint change — exactly the limitation the
research direction targets.
"""

from __future__ import annotations

import cv2
import numpy as np

from atlas.embed.base import l2_normalize


class LocalAppearanceEmbedder:
    name = "local-appearance-v1"
    # 24 hue + 12 saturation + 12 value + 12 spatial (4 blocks x HSV)
    # + thumb*thumb grey + 8 edge orientations + 1 aspect ratio.
    # The value is recomputed in ``__init__`` so it can never drift from the
    # actual vector again (a mismatch silently breaks prototype matching).
    dim = 24 + 12 + 12 + 12 + 64 + 8 + 1

    def __init__(self, thumb: int = 8) -> None:
        self.thumb = thumb
        self.dim = int(self.embed(np.full((24, 24, 3), 90, dtype=np.uint8)).shape[0])

    def embed(self, bgr_crop: np.ndarray) -> np.ndarray:
        if bgr_crop is None or bgr_crop.size == 0:
            return np.zeros(self.dim, dtype=np.float32)
        height, width = bgr_crop.shape[:2]
        # The aspect ratio must come from the *original* crop; measuring it
        # after the square resize would always yield 1.0.
        aspect_value = float(width) / max(1.0, float(height))
        # Detector boxes carry background around the object. Trimming the
        # border makes the descriptor describe the object, not the scene, which
        # is what keeps the same physical object similar across sessions.
        margin_x = int(round(0.12 * width))
        margin_y = int(round(0.12 * height))
        inner = bgr_crop
        if width > 10 and height > 10:
            inner = bgr_crop[margin_y : height - margin_y, margin_x : width - margin_x]
        if inner.size == 0:
            inner = bgr_crop
        crop = cv2.resize(inner, (32, 32), interpolation=cv2.INTER_AREA)
        hsv = cv2.cvtColor(crop, cv2.COLOR_BGR2HSV)
        h_hist = cv2.calcHist([hsv], [0], None, [24], [0, 180]).reshape(-1)
        s_hist = cv2.calcHist([hsv], [1], None, [12], [0, 256]).reshape(-1)
        v_hist = cv2.calcHist([hsv], [2], None, [12], [0, 256]).reshape(-1)
        # Square-root (Hellinger) normalisation keeps a single dominant colour
        # bin from flattening the rest of the distribution.
        h_hist = np.sqrt(h_hist / max(h_hist.sum(), 1.0))
        s_hist = np.sqrt(s_hist / max(s_hist.sum(), 1.0))
        v_hist = np.sqrt(v_hist / max(v_hist.sum(), 1.0))

        spatial = []
        for row in range(2):
            for col in range(2):
                patch = hsv[row * 16 : (row + 1) * 16, col * 16 : (col + 1) * 16]
                spatial.extend(
                    [
                        float(patch[:, :, 0].mean()) / 180.0,
                        float(patch[:, :, 1].mean()) / 255.0,
                        float(patch[:, :, 2].mean()) / 255.0,
                    ]
                )
        spatial = np.asarray(spatial, dtype=np.float32)

        gray = cv2.cvtColor(crop, cv2.COLOR_BGR2GRAY)
        thumb = cv2.resize(gray, (self.thumb, self.thumb), interpolation=cv2.INTER_AREA)
        thumb = thumb.astype(np.float32).reshape(-1) / 255.0
        thumb = thumb - thumb.mean()

        gx = cv2.Sobel(gray, cv2.CV_32F, 1, 0, ksize=3)
        gy = cv2.Sobel(gray, cv2.CV_32F, 0, 1, ksize=3)
        magnitude = cv2.magnitude(gx, gy)
        orientation = (np.rad2deg(np.arctan2(gy, gx)) + 180.0) % 180.0
        hist, _ = np.histogram(orientation, bins=8, range=(0, 180), weights=magnitude)
        hist = hist / max(hist.sum(), 1e-6)

        aspect = np.asarray([aspect_value], dtype=np.float32)
        # Colour and shape carry the identity signal; the raw thumbnail is
        # down-weighted because it also encodes residual background texture.
        feature = np.concatenate(
            [h_hist * 2.6, s_hist * 1.3, v_hist * 1.3, spatial * 1.2,
             thumb * 0.30, hist * 1.4, aspect * 0.15]
        )
        return l2_normalize(feature.astype(np.float32))
