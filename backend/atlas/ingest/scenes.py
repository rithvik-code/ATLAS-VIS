"""Deterministic synthetic scenes used for the offline demo and evaluation.

The renderer is intentionally simple but writes real pixels; the detector has
no access to the ground-truth manifest. Ground truth is exposed separately so
the evaluation harness can score detection, identity consistency and change
detection against known object identities.

Coordinate system: normalised (0..1) centre positions and sizes.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import cv2
import numpy as np

FRAME_W, FRAME_H = 1280, 720
FPS = 12


@dataclass(slots=True)
class SceneObject:
    key: str                 # stable identity across scenes
    label: str
    size: tuple[float, float]
    palette: tuple[tuple[int, int, int], tuple[int, int, int]]  # BGR body, accent
    keyframes: list[tuple[float, float, float]]                 # (t_s, cx, cy)
    visible: list[tuple[float, float]] = field(default_factory=lambda: [(0.0, 1e9)])

    def position(self, t: float) -> tuple[float, float] | None:
        if not any(start <= t <= end for start, end in self.visible):
            return None
        frames = self.keyframes
        if not frames:
            return None
        if t <= frames[0][0]:
            return frames[0][1], frames[0][2]
        for (t0, x0, y0), (t1, x1, y1) in zip(frames, frames[1:]):
            if t0 <= t <= t1:
                alpha = 0.0 if t1 == t0 else (t - t0) / (t1 - t0)
                return x0 + (x1 - x0) * alpha, y0 + (y1 - y0) * alpha
        return frames[-1][1], frames[-1][2]


@dataclass(slots=True)
class SceneSpec:
    name: str
    description: str
    duration: float
    objects: list[SceneObject]
    start_local: str = "2026-12-02T10:00:00"
    brightness: float = 1.0


def build_scenes() -> list[SceneSpec]:
    """Three sessions over two days with moves, arrivals and departures."""
    return [
        SceneSpec(
            name="Study Desk · morning",
            description="Baseline observation of the study desk.",
            duration=24.0,
            start_local="2026-12-02T10:05:00",
            objects=[
                SceneObject(
                    key="laptop",
                    label="laptop",
                    size=(0.215, 0.125),
                    palette=((52, 56, 66), (150, 200, 235)),
                    keyframes=[(0, 0.40, 0.56), (9, 0.40, 0.56), (13, 0.56, 0.55), (24, 0.56, 0.55)],
                ),
                SceneObject(
                    key="bottle",
                    label="bottle",
                    size=(0.032, 0.135),
                    palette=((150, 120, 60), (210, 200, 120)),
                    keyframes=[(0, 0.66, 0.50), (24, 0.66, 0.50)],
                    visible=[(0.0, 13.0)],
                ),
                SceneObject(
                    key="book",
                    label="book",
                    size=(0.10, 0.045),
                    palette=((60, 55, 130), (110, 100, 190)),
                    keyframes=[(0, 0.22, 0.665), (16, 0.22, 0.665), (20, 0.30, 0.67), (24, 0.30, 0.67)],
                ),
                SceneObject(
                    key="chair",
                    label="chair",
                    size=(0.125, 0.165),
                    palette=((105, 62, 82), (150, 95, 120)),
                    keyframes=[(0, 0.80, 0.72), (24, 0.80, 0.72)],
                ),
                SceneObject(
                    key="backpack",
                    label="backpack",
                    size=(0.095, 0.115),
                    palette=((40, 110, 175), (70, 150, 215)),
                    keyframes=[(15, 0.19, 0.70), (24, 0.19, 0.70)],
                    visible=[(15.0, 1e9)],
                ),
            ],
        ),
        SceneSpec(
            name="Study Desk · late afternoon",
            description="Laptop has moved, the bottle is gone, a backpack arrived.",
            duration=20.0,
            start_local="2026-12-02T16:32:00",
            brightness=0.92,
            objects=[
                SceneObject(
                    key="laptop",
                    label="laptop",
                    size=(0.215, 0.125),
                    palette=((52, 56, 66), (150, 200, 235)),
                    keyframes=[(0, 0.575, 0.545), (20, 0.575, 0.545)],
                ),
                SceneObject(
                    key="book",
                    label="book",
                    size=(0.10, 0.045),
                    palette=((60, 55, 130), (110, 100, 190)),
                    keyframes=[(0, 0.30, 0.67), (20, 0.30, 0.67)],
                ),
                SceneObject(
                    key="chair",
                    label="chair",
                    size=(0.125, 0.165),
                    palette=((105, 62, 82), (150, 95, 120)),
                    keyframes=[(0, 0.80, 0.72), (10, 0.80, 0.72), (15, 0.72, 0.74), (20, 0.72, 0.74)],
                ),
                SceneObject(
                    key="backpack",
                    label="backpack",
                    size=(0.095, 0.115),
                    palette=((40, 110, 175), (70, 150, 215)),
                    keyframes=[(0, 0.19, 0.70), (20, 0.19, 0.70)],
                ),
                SceneObject(
                    key="cup",
                    label="cup",
                    size=(0.042, 0.058),
                    palette=((215, 215, 215), (245, 245, 245)),
                    keyframes=[(4, 0.455, 0.665), (20, 0.455, 0.665)],
                    visible=[(4.0, 1e9)],
                ),
            ],
        ),
        SceneSpec(
            name="Living Room · next day",
            description="Different room: chair and backpack re-appear; laptop and cup absent.",
            duration=18.0,
            start_local="2026-12-03T09:15:00",
            brightness=1.05,
            objects=[
                SceneObject(
                    key="chair",
                    label="chair",
                    size=(0.125, 0.165),
                    palette=((105, 62, 82), (150, 95, 120)),
                    keyframes=[(0, 0.36, 0.73), (18, 0.36, 0.73)],
                ),
                SceneObject(
                    key="backpack",
                    label="backpack",
                    size=(0.095, 0.115),
                    palette=((40, 110, 175), (70, 150, 215)),
                    keyframes=[(0, 0.64, 0.70), (18, 0.64, 0.70)],
                ),
                SceneObject(
                    key="book",
                    label="book",
                    size=(0.10, 0.045),
                    palette=((60, 55, 130), (110, 100, 190)),
                    keyframes=[(0, 0.50, 0.66), (18, 0.50, 0.66)],
                ),
            ],
        ),
    ]


# --------------------------------------------------------------------------
# rendering
# --------------------------------------------------------------------------
def _background(brightness: float) -> np.ndarray:
    img = np.zeros((FRAME_H, FRAME_W, 3), np.uint8)
    for y in range(FRAME_H):
        f = y / FRAME_H
        img[y, :] = (
            min(255, int((30 + 16 * f) * brightness)),
            min(255, int((34 + 18 * f) * brightness)),
            min(255, int((40 + 24 * f) * brightness)),
        )
    # wall panel + desk surface
    cv2.rectangle(img, (120, 60), (1160, 520), (46, 48, 58), -1)
    cv2.rectangle(img, (120, 60), (1160, 86), (58, 62, 76), -1)
    cv2.rectangle(img, (60, 470), (1220, 560), (34, 36, 44), -1)
    cv2.rectangle(img, (60, 470), (1220, 486), (72, 78, 94), -1)
    for x in range(90, 1200, 90):
        cv2.line(img, (x, 486), (x, 560), (44, 46, 56), 1)
    return img


def _draw_shadow(img: np.ndarray, x1: int, y1: int, x2: int, y2: int) -> None:
    overlay = img.copy()
    pad = int(0.12 * (x2 - x1)) + 6
    cv2.ellipse(
        overlay,
        ((x1 + x2) // 2, y2 + 4),
        (max(8, (x2 - x1) // 2 + pad), max(4, (y2 - y1) // 10 + 4)),
        0, 0, 360, (18, 18, 22), -1,
    )
    cv2.addWeighted(overlay, 0.55, img, 0.45, 0, img)


def _vgrad(img: np.ndarray, p1: tuple[int, int], p2: tuple[int, int], top, bottom) -> None:
    x1, y1 = p1
    x2, y2 = p2
    h = max(1, y2 - y1)
    for i in range(h):
        alpha = i / h
        color = tuple(int(top[c] * (1 - alpha) + bottom[c] * alpha) for c in range(3))
        cv2.line(img, (x1, y1 + i), (x2, y1 + i), color, 1)


def _draw_object(img: np.ndarray, obj: SceneObject, center: tuple[float, float], sway: tuple[float, float]) -> None:
    cx = int((center[0] + sway[0]) * FRAME_W)
    cy = int((center[1] + sway[1]) * FRAME_H)
    w = max(10, int(obj.size[0] * FRAME_W))
    h = max(8, int(obj.size[1] * FRAME_H))
    x1, y1 = cx - w // 2, cy - h // 2
    x2, y2 = x1 + w, y1 + h
    body, accent = obj.palette
    if not (0 <= x1 < FRAME_W - 5 and 0 <= y1 < FRAME_H - 5):
        return
    _draw_shadow(img, x1, y1, x2, y2)

    if obj.label == "laptop":
        base_h = max(6, h // 4)
        _vgrad(img, (x1, y1), (x2, y2 - base_h), body, tuple(int(c * 0.6) for c in body))
        pad = max(3, w // 22)
        cv2.rectangle(img, (x1 + pad, y1 + pad), (x2 - pad, y2 - base_h - pad), accent, -1)
        for i in range(3):
            cv2.line(
                img,
                (x1 + pad + 6, y1 + pad + 8 + i * 6),
                (x2 - pad - 10 - i * 14, y1 + pad + 8 + i * 6),
                (235, 245, 250), 1,
            )
        cv2.rectangle(img, (x1 - 4, y2 - base_h), (x2 + 4, y2), tuple(min(255, c + 20) for c in body), -1)
    elif obj.label == "bottle":
        _vgrad(img, (x1, y1 + h // 8), (x2, y2), body, tuple(int(c * 0.7) for c in body))
        cv2.ellipse(img, (cx, y1 + h // 8), (w // 2, max(3, w // 6)), 0, 0, 360, accent, -1)
        cv2.rectangle(img, (cx - w // 6, y1), (cx + w // 6, y1 + h // 7), accent, -1)
        cv2.line(img, (x1 + w // 5, y1 + h // 5), (x1 + w // 5, y2 - h // 8), (230, 240, 245), 1)
    elif obj.label == "book":
        cv2.rectangle(img, (x1, y1), (x2, y2), body, -1)
        cv2.rectangle(img, (x1, y1), (x2, y1 + max(2, h // 4)), accent, -1)
        cv2.line(img, (x1 + 6, y2 - 3), (x2 - 6, y2 - 3), (240, 240, 240), 1)
    elif obj.label == "chair":
        back_h = int(h * 0.55)
        _vgrad(img, (x1, y1), (x2, y1 + back_h), accent, body)
        cv2.rectangle(img, (x1 - 4, y1 + back_h), (x2 + 4, y1 + back_h + max(5, h // 8)), body, -1)
        cv2.line(img, (x1 + 3, y2), (x1 + 3, y1 + back_h), body, 2)
        cv2.line(img, (x2 - 3, y2), (x2 - 3, y1 + back_h), body, 2)
    elif obj.label == "backpack":
        cv2.ellipse(img, (cx, y1 + h // 2), (w // 2, h // 2), 0, 0, 360, body, -1)
        cv2.ellipse(img, (cx, y1 + h // 2), (w // 2, h // 2), 0, 0, 360,
                    tuple(min(255, c + 30) for c in body), 2)
        cv2.rectangle(img, (cx - w // 8, y1 + h // 2), (cx + w // 8, y1 + h // 2 + h // 6), accent, -1)
        cv2.ellipse(img, (cx, y1 + h // 3), (w // 4, h // 6), 0, 180, 360, accent, 2)
    elif obj.label == "cup":
        _vgrad(img, (x1, y1), (x2, y2), accent, body)
        cv2.ellipse(img, (x2, cy), (max(3, w // 4), max(3, h // 3)), 0, -90, 90, body, 2)
        cv2.ellipse(img, (cx, y1), (w // 2, max(3, h // 8)), 0, 0, 360, accent, -1)
    else:
        cv2.rectangle(img, (x1, y1), (x2, y2), body, -1)


def render_background(scene: SceneSpec) -> np.ndarray:
    """Return the empty room for a scene.

    Used as a calibration plate for the CPU background-subtraction detector:
    the equivalent of pointing a fixed camera at the same spot before objects
    are placed. It contains no object positions or labels.
    """
    return _background(scene.brightness)


def render_frame(scene: SceneSpec, t: float) -> np.ndarray:
    img = _background(scene.brightness)
    for index, obj in enumerate(scene.objects):
        center = obj.position(t)
        if center is None:
            continue
        # A small, continuous sway keeps objects visible to motion-based
        # detectors and models natural camera/hand jitter.
        phase = index * 1.7
        sway = (0.0045 * np.sin(2 * np.pi * t / 1.9 + phase),
                0.0030 * np.sin(2 * np.pi * t / 2.7 + phase * 1.3))
        _draw_object(img, obj, center, sway)
    # gentle global exposure drift
    drift = 1.0 + 0.03 * np.sin(t / 5.0)
    img = np.clip(img.astype(np.float32) * drift, 0, 255).astype(np.uint8)
    return img


def ground_truth(scene: SceneSpec, t: float) -> list[dict]:
    """Return ground-truth boxes (absolute pixels) for one timestamp."""
    out = []
    for index, obj in enumerate(scene.objects):
        center = obj.position(t)
        if center is None:
            continue
        phase = index * 1.7
        sway = (0.0045 * np.sin(2 * np.pi * t / 1.9 + phase),
                0.0030 * np.sin(2 * np.pi * t / 2.7 + phase * 1.3))
        cx = (center[0] + sway[0]) * FRAME_W
        cy = (center[1] + sway[1]) * FRAME_H
        w = obj.size[0] * FRAME_W
        h = obj.size[1] * FRAME_H
        out.append(
            {
                "key": obj.key,
                "label": obj.label,
                "box": [cx - w / 2, cy - h / 2, cx + w / 2, cy + h / 2],
            }
        )
    return out
