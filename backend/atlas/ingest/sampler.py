"""Adaptive frame sampling.

Processing every frame wastes compute and fills memory with near-duplicates.
The sampler scores each frame by global visual change and enforces a minimum
gap, so keyframes cluster around scene changes while quiet periods are skipped.
"""

from __future__ import annotations

import cv2
import numpy as np

from atlas.config import Settings
from atlas.memory.changes import frame_change_score, scene_fingerprint


class AdaptiveSampler:
    def __init__(self, settings: Settings) -> None:
        self.settings = settings
        self._fingerprint: np.ndarray | None = None
        self._last_processed_t = -1e9
        self.skeleton_cache: dict = {}

    def reset(self) -> None:
        self._fingerprint = None
        self._last_processed_t = -1e9

    def score(self, frame: np.ndarray) -> float:
        fingerprint = scene_fingerprint(frame)
        score = frame_change_score(self._fingerprint, fingerprint)
        self._fingerprint = fingerprint
        return score

    def should_process(
        self,
        *,
        t_sec: float,
        score: float,
        confirmed_tracks: int = 0,
        first: bool = False,
    ) -> bool:
        if first:
            self._last_processed_t = t_sec
            return True
        gap = t_sec - self._last_processed_t
        min_gap = self.settings.sample_min_gap_sec
        max_gap = self.settings.sample_max_gap_sec
        changed = score >= self.settings.scene_change_threshold
        if gap < min_gap:
            return False
        if changed or gap >= max_gap:
            self._last_processed_t = t_sec
            return True
        if confirmed_tracks == 0 and score >= self.settings.scene_change_threshold * 0.4:
            self._last_processed_t = t_sec
            return True
        return False

    @staticmethod
    def resize(frame: np.ndarray, width: int) -> np.ndarray:
        h, w = frame.shape[:2]
        if w <= width:
            return frame
        scale = width / float(w)
        return cv2.resize(frame, (width, int(h * scale)), interpolation=cv2.INTER_AREA)
