"""Short-horizon multi-object tracker.

A ByteTrack-inspired two-stage association: high-confidence detections are
matched first using IoU + appearance similarity, then remaining detections
(including lower-confidence ones) get a second chance. Tracks must survive
``min_hits`` frames before they are allowed into long-term memory, which
removes most one-frame detector noise.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass

import numpy as np

from atlas.schemas import Detection, TrackState, iou

logger = logging.getLogger(__name__)


@dataclass(slots=True)
class TrackUpdate:
    track: TrackState
    detection: Detection
    is_new: bool


def cosine(a: np.ndarray | None, b: np.ndarray | None) -> float:
    if a is None or b is None:
        return 0.0
    denom = float(np.linalg.norm(a) * np.linalg.norm(b))
    if denom <= 1e-8:
        return 0.0
    return float(np.dot(a, b) / denom)


class MultiObjectTracker:
    def __init__(
        self,
        iou_threshold: float = 0.25,
        max_age: int = 12,
        min_hits: int = 2,
        appearance_weight: float = 0.4,
    ) -> None:
        self.iou_threshold = iou_threshold
        self.max_age = max_age
        self.min_hits = min_hits
        self.appearance_weight = appearance_weight
        self.tracks: dict[int, TrackState] = {}
        self._next_id = 1
        self._frame = 0

    def reset(self) -> None:
        self.tracks.clear()
        self._next_id = 1
        self._frame = 0

    # -- association ------------------------------------------------------
    def update(self, detections: list[Detection], t_sec: float = 0.0) -> list[TrackUpdate]:
        self._frame += 1
        updates: list[TrackUpdate] = []
        for track in self.tracks.values():
            track.age += 1
            vx, vy = track.velocity
            x1, y1, x2, y2 = track.box
            track.box = (x1 + vx, y1 + vy, x2 + vx, y2 + vy)

        unmatched = list(range(len(detections)))
        matched_tracks: set[int] = set()

        for stage, conf_floor in enumerate((0.0, 0.05)):
            candidates: list[tuple[float, int, int]] = []
            for tid, track in self.tracks.items():
                if tid in matched_tracks:
                    continue
                for di in unmatched:
                    det = detections[di]
                    if det.label != track.label or det.confidence < conf_floor:
                        continue
                    overlap = iou(track.box, det.box)
                    appearance = cosine(track.embedding, det.attributes.get("embedding"))
                    score = (1 - self.appearance_weight) * overlap + self.appearance_weight * max(
                        0.0, appearance
                    )
                    if overlap >= self.iou_threshold or (stage == 1 and overlap >= 0.05):
                        candidates.append((score, tid, di))
            candidates.sort(reverse=True)
            for score, tid, di in candidates:
                if tid in matched_tracks or di not in unmatched:
                    continue
                track = self.tracks[tid]
                det = detections[di]
                previous = track.box
                track.box = det.box
                track.confidence = det.confidence
                cx, cy = (det.box[0] + det.box[2]) / 2, (det.box[1] + det.box[3]) / 2
                px, py = (previous[0] + previous[2]) / 2, (previous[1] + previous[3]) / 2
                track.velocity = (0.6 * track.velocity[0] + 0.4 * (cx - px),
                                  0.6 * track.velocity[1] + 0.4 * (cy - py))
                track.hits += 1
                track.missed = 0
                track.last_seen_at = t_sec
                track.best_confidence = max(track.best_confidence, det.confidence)
                embedding = det.attributes.get("embedding")
                if embedding is not None:
                    if track.embedding is None:
                        track.embedding = embedding
                    else:
                        blended = 0.7 * track.embedding + 0.3 * embedding
                        norm = np.linalg.norm(blended)
                        track.embedding = blended / norm if norm > 0 else blended
                matched_tracks.add(tid)
                unmatched.remove(di)
                updates.append(TrackUpdate(track=track, detection=det, is_new=False))

        for tid in list(self.tracks):
            track = self.tracks[tid]
            if tid not in matched_tracks:
                track.missed += 1
                if track.missed > self.max_age:
                    del self.tracks[tid]

        for di in unmatched:
            det = detections[di]
            track = TrackState(
                track_id=self._next_id,
                label=det.label,
                box=det.box,
                confidence=det.confidence,
                embedding=det.attributes.get("embedding"),
                first_seen_at=t_sec,
                last_seen_at=t_sec,
                best_confidence=det.confidence,
            )
            self._next_id += 1
            self.tracks[track.track_id] = track
            updates.append(TrackUpdate(track=track, detection=det, is_new=True))
        return updates

    def confirmed(self) -> list[TrackState]:
        return [t for t in self.tracks.values() if t.hits >= self.min_hits]
