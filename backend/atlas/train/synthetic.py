"""Deterministic labelled view generator.

The training set is rendered, not scraped: each *instance* is a physical
object with a fixed palette and shape, seen from many positions, scales,
rotations, brightnesses and detector-box offsets. Views are cropped the way
the detector would hand them to the embedder, so the learned metric sees the
same kind of noise the live pipeline produces.

Instances, not frames, are the unit of the train/validation split. Held-out
instances are objects the model has never seen — which is the question that
matters: does the metric generalise, or does it memorise?

The renderer is shared with the demo/evaluation scenes, so a strong result
here also holds for the scenes the dashboard shows.
"""

from __future__ import annotations

from dataclasses import dataclass

import cv2
import numpy as np

from atlas.embed.base import Embedder
from atlas.ingest.scenes import FRAME_H, FRAME_W, SceneObject, SceneSpec, render_background

CLASS_SPECS: dict[str, tuple[tuple[float, float], tuple[tuple[int, int, int], tuple[int, int, int]]]] = {
    "laptop": ((0.215, 0.125), ((52, 56, 66), (150, 200, 235))),
    "bottle": ((0.032, 0.135), ((150, 120, 60), (210, 200, 120))),
    "book": ((0.10, 0.045), ((60, 55, 130), (110, 100, 190))),
    "chair": ((0.125, 0.165), ((105, 62, 82), (150, 95, 120))),
    "backpack": ((0.095, 0.115), ((40, 110, 175), (70, 150, 215))),
    "cup": ((0.042, 0.058), ((215, 215, 215), (245, 245, 245))),
}


@dataclass(slots=True)
class ViewSample:
    embedding: np.ndarray
    label: str
    instance: str
    split: str


def _shift_color(color: tuple[int, int, int], rng: np.random.Generator, amount: int = 34) -> tuple[int, int, int]:
    delta = rng.integers(-amount, amount + 1, size=3)
    return tuple(int(np.clip(c + d, 8, 250)) for c, d in zip(color, delta))


def _make_instance(label: str, index: int, rng: np.random.Generator) -> SceneObject:
    (size_w, size_h), (body, accent) = CLASS_SPECS[label]
    # Each instance gets a distinct appearance family, resampled once so all
    # of its views agree.
    body = _shift_color(body, rng, 30 if label != "cup" else 12)
    accent = _shift_color(accent, rng, 26 if label != "cup" else 10)
    scale = float(rng.uniform(0.86, 1.22))
    return SceneObject(
        key=f"{label}-{index}",
        label=label,
        size=(size_w * scale, size_h * scale),
        palette=(body, accent),
        keyframes=[(0.0, 0.5, 0.5)],
    )


def _crop_with_detector_noise(
    frame: np.ndarray, box: tuple[float, float, float, float], rng: np.random.Generator
) -> np.ndarray:
    x1, y1, x2, y2 = box
    width, height = x2 - x1, y2 - y1
    margin_x = width * float(rng.uniform(0.02, 0.18))
    margin_y = height * float(rng.uniform(0.02, 0.18))
    shift_x = width * float(rng.uniform(-0.05, 0.05))
    shift_y = height * float(rng.uniform(-0.05, 0.05))
    cx1 = int(np.clip(x1 - margin_x + shift_x, 0, FRAME_W - 2))
    cy1 = int(np.clip(y1 - margin_y + shift_y, 0, FRAME_H - 2))
    cx2 = int(np.clip(x2 + margin_x + shift_x, cx1 + 4, FRAME_W - 1))
    cy2 = int(np.clip(y2 + margin_y + shift_y, cy1 + 4, FRAME_H - 1))
    return frame[cy1:cy2, cx1:cx2].copy()


def _augment(crop: np.ndarray, rng: np.random.Generator) -> np.ndarray:
    if crop.size == 0:
        return crop
    angle = float(rng.uniform(-11.0, 11.0))
    height, width = crop.shape[:2]
    matrix = cv2.getRotationMatrix2D((width / 2, height / 2), angle, 1.0)
    rotated = cv2.warpAffine(
        crop, matrix, (width, height), flags=cv2.INTER_LINEAR,
        borderMode=cv2.BORDER_REPLICATE,
    )
    gain = float(rng.uniform(0.84, 1.16))
    out = np.clip(rotated.astype(np.float32) * gain, 0, 255)
    noise = rng.normal(0.0, 3.0, size=out.shape)
    out = np.clip(out + noise, 0, 255).astype(np.uint8)
    if rng.random() < 0.5:
        out = cv2.flip(out, 1)
    if rng.random() < 0.25:
        sigma = float(rng.uniform(0.4, 1.1))
        out = cv2.GaussianBlur(out, (0, 0), sigma)
    return out


def build_views(
    embedder: Embedder,
    *,
    instances_per_class: int = 9,
    views_per_instance: int = 22,
    validation_instances: int = 3,
    seed: int = 7,
    classes: list[str] | None = None,
) -> list[ViewSample]:
    """Render labelled object views and embed them."""
    rng = np.random.default_rng(seed)
    labels = classes or list(CLASS_SPECS)
    samples: list[ViewSample] = []
    for label in labels:
        for index in range(instances_per_class):
            obj = _make_instance(label, index, rng)
            split = "val" if index >= instances_per_class - validation_instances else "train"
            brightness = float(rng.uniform(0.88, 1.12))
            plate = render_background(
                SceneSpec(name="train", description="plate", duration=1.0, objects=[], brightness=brightness)
            )
            for _ in range(views_per_instance):
                frame = plate.copy()
                # Place the object near the desk area; the crop keeps the
                # surrounding surface, exactly like a detector box does.
                cx = float(rng.uniform(0.16, 0.84))
                cy = float(rng.uniform(0.42, 0.78))
                phase = float(rng.uniform(0, 6.28))
                sway = (0.004 * np.sin(phase), 0.003 * np.cos(phase))
                from atlas.ingest.scenes import _draw_object  # local import: private helper

                _draw_object(frame, obj, (cx, cy), sway)
                w = obj.size[0] * FRAME_W
                h = obj.size[1] * FRAME_H
                box = (
                    (cx + sway[0]) * FRAME_W - w / 2,
                    (cy + sway[1]) * FRAME_H - h / 2,
                    (cx + sway[0]) * FRAME_W + w / 2,
                    (cy + sway[1]) * FRAME_H + h / 2,
                )
                crop = _crop_with_detector_noise(frame, box, rng)
                crop = _augment(crop, rng)
                if crop.size == 0:
                    continue
                samples.append(
                    ViewSample(
                        embedding=embedder.embed(crop),
                        label=label,
                        instance=obj.key,
                        split=split,
                    )
                )
    return samples


def build_pair_sets(
    samples: list[ViewSample],
    rng: np.random.Generator,
    *,
    positives_per_group: int = 14,
    negatives_per_instance: int = 26,
) -> tuple[np.ndarray, np.ndarray]:
    """Sample same-instance (positive) and different-instance (negative) pairs.

    Negatives are drawn with a preference for *same-class, different-instance*
    pairs, which are the hard cases a merge threshold has to survive.
    """
    by_instance: dict[str, list[np.ndarray]] = {}
    by_label: dict[str, list[str]] = {}
    for sample in samples:
        by_instance.setdefault(sample.instance, []).append(sample.embedding)
        by_label.setdefault(sample.label, [])
        if sample.instance not in by_label[sample.label]:
            by_label[sample.label].append(sample.instance)

    positives: list[float] = []
    negatives: list[float] = []

    def cos(a: np.ndarray, b: np.ndarray) -> float:
        return float(np.dot(a, b))

    instances = list(by_instance)
    for instance in instances:
        bank = by_instance[instance]
        if len(bank) < 2:
            continue
        for _ in range(positives_per_group):
            i, j = rng.integers(0, len(bank), size=2)
            positives.append(cos(bank[i], bank[j]))

    for instance in instances:
        label = instance.rsplit("-", 1)[0]
        same_class = [other for other in by_label.get(label, []) if other != instance]
        others = [other for other in instances if other != instance]
        bank = by_instance[instance]
        for _ in range(negatives_per_instance):
            pool = same_class if same_class and rng.random() < 0.65 else others
            other = pool[int(rng.integers(0, len(pool)))]
            other_bank = by_instance[other]
            negatives.append(cos(bank[int(rng.integers(0, len(bank)))], other_bank[int(rng.integers(0, len(other_bank)))]))

    return np.asarray(positives, dtype=np.float64), np.asarray(negatives, dtype=np.float64)
