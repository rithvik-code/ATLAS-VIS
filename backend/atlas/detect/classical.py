"""CPU classical foreground detector.

ATLAS must stay useful without a GPU or large model downloads. This detector
uses temporal background modelling, morphology and a small shape/colour
classifier. It is the engine used for the synthetic demo + evaluation scenes,
where object appearance is controlled. It is a *baseline*: on real footage the
YOLO detector is used by default.

Classification features (all measured from pixels, no ground-truth access):
    aspect ratio, fill ratio, dominant hue/saturation/value, bright-pixel
    fraction, and area relative to the frame.
"""

from __future__ import annotations

import logging

import cv2
import numpy as np

from atlas.schemas import Detection

logger = logging.getLogger(__name__)

# Demo-scene palette, in OpenCV hue units (0-179).
_HUE_RANGES = {
    "cyan": (80, 105),
    "orange": (8, 26),
    "violet": (128, 152),
    "red": ((0, 6), (170, 179)),
    "green": (36, 80),
}


def _hue_distance(hue: float, name: str) -> float:
    ranges = _HUE_RANGES[name]
    if isinstance(ranges, tuple) and isinstance(ranges[0], tuple):
        return min(_dist(hue, lo, hi) for lo, hi in ranges)
    lo, hi = ranges  # type: ignore[misc]
    return _dist(hue, lo, hi)


def _dist(h: float, lo: float, hi: float) -> float:
    if lo <= h <= hi:
        return 0.0
    return min(abs(h - lo), abs(h - hi))


class ClassicalDetector:
    name = "classical"

    def __init__(
        self,
        min_area_ratio: float = 0.0025,
        max_area_ratio: float = 0.55,
        semantic_labels: bool = True,
    ) -> None:
        self.min_area_ratio = min_area_ratio
        self.max_area_ratio = max_area_ratio
        # The hue/shape rules were tuned for the controlled demo scenes, where a
        # cyan box really is the bottle. On real footage they confidently invent
        # categories (a face becomes "cup" at 0.89). When this detector is only a
        # fallback, it must report what it can actually support: "object".
        self.semantic_labels = semantic_labels
        self._background: np.ndarray | None = None
        self._frame_count = 0

    def reset(self) -> None:
        self._background = None
        self._frame_count = 0

    def calibrate(self, frame: np.ndarray) -> None:
        """Seed the background model from an empty scene plate.

        Without this the model is initialised from the first video frame, which
        usually already contains the objects under observation, so a purely
        motion-based detector can never see them.
        """
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        self._background = cv2.GaussianBlur(gray, (5, 5), 0).astype(np.float32)
        self._frame_count = 0

    def detect(self, frame: np.ndarray) -> list[Detection]:
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        gray = cv2.GaussianBlur(gray, (5, 5), 0)
        if self._background is None:
            self._background = gray.astype(np.float32)
            return []
        self._frame_count += 1
        bg = self._background
        diff = cv2.absdiff(gray, cv2.convertScaleAbs(bg))
        _, mask = cv2.threshold(diff, 14, 255, cv2.THRESH_BINARY)
        kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
        mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, kernel, iterations=1)
        # One closing pass only: aggressive closing bridges the gap between a
        # small object and the large one beneath it, fusing them into a blob.
        mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, kernel, iterations=1)
        # Cast shadows are neutral and much darker than the plate; without this
        # they enlarge boxes and glue neighbouring objects together.
        mask = self._suppress_shadows(frame, gray, cv2.convertScaleAbs(bg), mask)
        # Only update the background where nothing is currently detected. The
        # naive update absorbs parked objects into the model within seconds,
        # which fragments their tracks; masking the update keeps them visible
        # for as long as they are present while still tracking lighting drift.
        background_mask = cv2.bitwise_not(cv2.dilate(mask, kernel, iterations=2))
        cv2.accumulateWeighted(gray, bg, 0.02, mask=background_mask)

        contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        h, w = frame.shape[:2]
        frame_area = float(h * w)
        raw_boxes: list[tuple[int, int, int, int]] = []
        for contour in contours:
            area = float(cv2.contourArea(contour))
            if area < self.min_area_ratio * frame_area or area > self.max_area_ratio * frame_area:
                continue
            x, y, bw, bh = cv2.boundingRect(contour)
            # ignore strips glued to the border (lighting / exposure flicker)
            if x <= 1 or y <= 1 or x + bw >= w - 1 or y + bh >= h - 1:
                continue
            raw_boxes.append((x, y, bw, bh))
        detections: list[Detection] = []
        for x, y, bw, bh in self._merge_fragments(raw_boxes):
            patch = frame[y : y + bh, x : x + bw]
            mask_patch = mask[y : y + bh, x : x + bw]
            label, confidence, attributes = self._classify(patch, mask_patch, (bw, bh), area=float(bw * bh))
            if label is None:
                continue
            detections.append(
                Detection(
                    label=label,
                    confidence=confidence,
                    box=(float(x), float(y), float(x + bw), float(y + bh)),
                    source="classical",
                    attributes=attributes,
                )
            )
        return detections

    @staticmethod
    def _merge_fragments(boxes: list[tuple[int, int, int, int]]) -> list[tuple[int, int, int, int]]:
        """Re-join boxes split by a small internal gap.

        A screen and its base, or an object and its top handle, can appear as
        two contours. Boxes that are directly stacked with a small gap and a
        strong projection overlap are treated as one object.
        """

        def union(a, b):
            x1 = min(a[0], b[0])
            y1 = min(a[1], b[1])
            x2 = max(a[0] + a[2], b[0] + b[2])
            y2 = max(a[1] + a[3], b[1] + b[3])
            return (x1, y1, x2 - x1, y2 - y1)

        def same_object(a, b) -> bool:
            ax1, ay1, ax2, ay2 = a[0], a[1], a[0] + a[2], a[1] + a[3]
            bx1, by1, bx2, by2 = b[0], b[1], b[0] + b[2], b[1] + b[3]
            x_overlap = max(0, min(ax2, bx2) - max(ax1, bx1))
            y_overlap = max(0, min(ay2, by2) - max(ay1, by1))
            x_ratio = x_overlap / max(1, min(a[2], b[2]))
            y_ratio = y_overlap / max(1, min(a[3], b[3]))
            gap_y = max(0, max(ay1, by1) - min(ay2, by2))
            gap_x = max(0, max(ax1, bx1) - min(ax2, bx2))
            return (x_ratio >= 0.6 and gap_y <= 12) or (y_ratio >= 0.6 and gap_x <= 12)

        merged = list(boxes)
        changed = True
        while changed:
            changed = False
            result: list[tuple[int, int, int, int]] = []
            while merged:
                current = merged.pop()
                for index, other in enumerate(merged):
                    if same_object(current, other):
                        merged[index] = union(current, other)
                        changed = True
                        break
                else:
                    result.append(current)
            merged = result
        return merged

    @staticmethod
    def _suppress_shadows(
        frame: np.ndarray, gray: np.ndarray, bg: np.ndarray, mask: np.ndarray
    ) -> np.ndarray:
        """Remove near-neutral, strongly darker-than-background pixels."""
        b = frame[:, :, 0].astype(np.int16)
        g = frame[:, :, 1].astype(np.int16)
        r = frame[:, :, 2].astype(np.int16)
        chroma = np.maximum(np.maximum(b, g), r) - np.minimum(np.minimum(b, g), r)
        darker = gray.astype(np.float32) < 0.82 * np.maximum(bg.astype(np.float32), 1.0)
        shadow = darker & (chroma <= 10)
        if shadow.any():
            cleaned = mask.copy()
            cleaned[shadow] = 0
            return cleaned
        return mask

    # -- classification ---------------------------------------------------
    def _classify(
        self,
        patch: np.ndarray,
        mask_patch: np.ndarray,
        size: tuple[int, int],
        area: float,
    ) -> tuple[str | None, float, dict]:
        bw, bh = size
        if bw <= 0 or bh <= 0:
            return None, 0.0, {}
        aspect = bw / float(bh)
        fill = area / float(bw * bh)
        if patch.size == 0:
            return None, 0.0, {}
        hsv = cv2.cvtColor(patch, cv2.COLOR_BGR2HSV)
        valid = mask_patch > 0
        if not valid.any():
            return None, 0.0, {}
        pix = hsv[valid]
        hue = float(np.median(pix[:, 0]))
        sat = float(np.median(pix[:, 1])) / 255.0
        val = float(np.median(pix[:, 2])) / 255.0
        bright = float(np.mean(pix[:, 2] > 185))
        attributes = {
            "aspect": round(aspect, 3),
            "fill": round(fill, 3),
            "hue": round(hue, 1),
            "saturation": round(sat, 3),
            "value": round(val, 3),
            "bright_fraction": round(bright, 3),
            "classifier": "shape-colour-heuristic/v1",
        }

        if not self.semantic_labels:
            attributes["classifier"] = "foreground-only/v1 (no semantic model loaded)"
            return "object", 0.35, attributes

        def pick(
            label: str, base: float, hue_name: str | None = None, weight: float = 0.35
        ) -> tuple[str, float, dict]:
            score = base
            if hue_name is not None:
                d = _hue_distance(hue, hue_name)
                # 0 distance -> +weight, 40 hue units away -> 0
                score += weight * max(0.0, 1.0 - d / 40.0)
            return label, float(np.clip(score, 0.05, 0.97)), attributes

        # Hue is meaningless on grey pixels (they quantise to hue 0, which
        # would fake a "red" book); colour cues require actual saturation.
        colorful = sat >= 0.20
        # Bright rectangular screen inside a darker body is the strongest cue.
        if aspect >= 1.4 and bright > 0.10 and sat < 0.75:
            return pick("laptop", 0.52, "cyan", 0.30)
        if colorful and 0.18 <= aspect <= 0.62 and _hue_distance(hue, "cyan") < 45 and (bh / max(bw, 1)) > 1.8:
            return pick("bottle", 0.55, "cyan", 0.30)
        if colorful and aspect >= 2.1 and _hue_distance(hue, "red") < 50:
            return pick("book", 0.5, "red", 0.32)
        if colorful and 0.5 <= aspect <= 2.3 and _hue_distance(hue, "violet") < 45:
            return pick("chair", 0.5, "violet", 0.32)
        if colorful and 0.6 <= aspect <= 1.9 and _hue_distance(hue, "orange") < 45:
            return pick("backpack", 0.5, "orange", 0.32)
        if 0.5 <= aspect <= 3.0 and sat < 0.22 and 0.45 < val < 0.95:
            return pick("cup", 0.42, None, 0.0)
        if 0.4 <= aspect <= 3.2:
            return pick("object", 0.28, None, 0.0)
        return None, 0.0, {}
