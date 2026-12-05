"""Comparison approaches for the evaluation.

Both baselines share detection and embeddings with ATLAS so the comparison
isolates the memory design, which is the contribution under test:

* ``naive_keyframe`` — periodic keyframes; identity is the short-horizon tracker
  id only, so it cannot re-identify across sessions and has no uncertainty.
* ``embedding_retrieval`` — every sampled frame stored; identity is assigned by
  global nearest-neighbour similarity with a single hard threshold, so ambiguous
  matches are merged silently instead of preserved as hypotheses.
"""

from __future__ import annotations

import time

import numpy as np

from atlas.detect.classical import ClassicalDetector
from atlas.embed.base import Embedder
from atlas.ingest.scenes import FPS, SceneSpec, ground_truth, render_background, render_frame
from atlas.schemas import iou
from atlas.track.tracker import MultiObjectTracker, cosine


def _records_for(scene: SceneSpec, stride: int):
    detector = ClassicalDetector()
    detector.calibrate(render_background(scene))
    return detector


def run_naive_keyframe(
    scene: SceneSpec, embedder: Embedder, stride: int = 3, keyframe_gap: float = 1.5
) -> dict:
    detector = _records_for(scene, stride)
    tracker = MultiObjectTracker(iou_threshold=0.25, max_age=max(4, 12 // max(1, stride)), min_hits=2)
    records: list[dict] = []
    events: list[dict] = []
    seen_labels: set[str] = set()
    last_saved: dict[str, float] = {}
    latencies: list[float] = []
    total = int(scene.duration * FPS)
    previous_boxes: dict[str, tuple[float, float, float, float]] = {}

    for index in range(0, total, max(1, stride)):
        t_sec = index / FPS
        frame = render_frame(scene, t_sec)
        start = time.perf_counter()
        detections = detector.detect(frame)
        updates = tracker.update(detections, t_sec)
        latencies.append((time.perf_counter() - start) * 1000.0)
        for update in updates:
            track = update.track
            if track.hits < tracker.min_hits:
                continue
            det = update.detection
            label = det.label
            if label not in seen_labels:
                seen_labels.add(label)
                events.append({"kind": "appear", "label": label, "t_sec": t_sec})
            last = last_saved.get(label, -1e9)
            if t_sec - last >= keyframe_gap:
                last_saved[label] = t_sec
                records.append(
                    {
                        "frame_index": index,
                        "t_sec": t_sec,
                        "label": label,
                        "box": det.box,
                        "identity": f"track-{track.track_id}",
                        "confidence": det.confidence,
                        "embedding": _embed(frame, det.box, embedder),
                    }
                )
            previous_boxes[label] = det.box
    return {
        "records": records,
        "events": events,
        "latencies_ms": latencies,
        "objects": len({r["identity"] for r in records}),
    }


def run_embedding_retrieval(
    scene: SceneSpec, embedder: Embedder, stride: int = 3, threshold: float = 0.72,
    save_every: int = 2,
) -> dict:
    detector = _records_for(scene, stride)
    tracker = MultiObjectTracker(iou_threshold=0.25, max_age=max(4, 12 // max(1, stride)), min_hits=2)
    prototypes: list[tuple[int, str, np.ndarray]] = []
    records: list[dict] = []
    events: list[dict] = []
    latencies: list[float] = []
    total = int(scene.duration * FPS)
    saved_counter = 0

    for index in range(0, total, max(1, stride)):
        t_sec = index / FPS
        frame = render_frame(scene, t_sec)
        start = time.perf_counter()
        detections = detector.detect(frame)
        for det in detections:
            det.attributes["embedding"] = _embed(frame, det.box, embedder)
        updates = tracker.update(detections, t_sec)
        latencies.append((time.perf_counter() - start) * 1000.0)
        for update in updates:
            track = update.track
            if track.hits < tracker.min_hits:
                continue
            det = update.detection
            embedding = det.attributes.get("embedding")
            if embedding is None:
                continue
            best_id, best_score = None, -1.0
            for object_id, label, prototype in prototypes:
                if label != det.label:
                    continue
                score = cosine(prototype, embedding)
                if score > best_score:
                    best_id, best_score = object_id, score
            if best_id is not None and best_score >= threshold:
                identity = best_id
                for i, (object_id, label, prototype) in enumerate(prototypes):
                    if object_id == best_id:
                        blended = 0.8 * prototype + 0.2 * embedding
                        norm = np.linalg.norm(blended)
                        prototypes[i] = (object_id, label, blended / norm if norm > 0 else blended)
                        break
            else:
                identity = (max((p[0] for p in prototypes), default=0) + 1)
                prototypes.append((identity, det.label, embedding))
                events.append({"kind": "appear", "label": det.label, "t_sec": t_sec})
            saved_counter += 1
            if saved_counter % max(1, save_every) == 0:
                records.append(
                    {
                        "frame_index": index,
                        "t_sec": t_sec,
                        "label": det.label,
                        "box": det.box,
                        "identity": f"emb-{identity}",
                        "confidence": det.confidence,
                        "embedding": embedding,
                    }
                )
    return {
        "records": records,
        "events": events,
        "latencies_ms": latencies,
        "objects": len(prototypes),
    }


def _embed(frame, box, embedder: Embedder) -> np.ndarray | None:
    h, w = frame.shape[:2]
    x1, y1, x2, y2 = [int(round(v)) for v in box]
    trim_x = int(0.10 * (x2 - x1))
    trim_y = int(0.10 * (y2 - y1))
    crop = frame[max(0, y1 + trim_y) : min(h, y2 - trim_y), max(0, x1 + trim_x) : min(w, x2 - trim_x)]
    if crop.size == 0:
        crop = frame[max(0, y1) : min(h, y2), max(0, x1) : min(w, x2)]
    if crop.size == 0:
        return None
    return embedder.embed(crop)


def ground_truth_by_frame(scene: SceneSpec, stride: int = 1) -> dict[int, list[dict]]:
    table: dict[int, list[dict]] = {}
    total = int(scene.duration * FPS)
    for index in range(0, total, max(1, stride)):
        table[index] = ground_truth(scene, index / FPS)
    return table


def ground_truth_events(scene: SceneSpec) -> list[dict]:
    events: list[dict] = []
    for obj in scene.objects:
        for start, end in obj.visible:
            if start > 0:
                events.append({"kind": "appear", "label": obj.label, "t_sec": start})
            if end < 1e8:
                events.append({"kind": "disappear", "label": obj.label, "t_sec": end})
        frames = obj.keyframes
        for (t0, x0, y0), (t1, x1, y1) in zip(frames, frames[1:]):
            if t1 > t0 and ((x1 - x0) ** 2 + (y1 - y0) ** 2) ** 0.5 >= 0.02:
                events.append({"kind": "move", "label": obj.label, "t_sec": t1})
    return events


__all__ = [
    "run_naive_keyframe",
    "run_embedding_retrieval",
    "ground_truth_by_frame",
    "ground_truth_events",
]
