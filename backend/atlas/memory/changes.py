"""Change intelligence.

Naive frame differencing reports every lighting flicker and camera nudge as an
"event". ATLAS instead works at the object level:

1. estimate the global camera shift between consecutive frames;
2. compensate remembered object positions by that shift;
3. compare *object sets* (appear / disappear / move) rather than pixels;
4. suppress move events whose displacement is explained by camera motion;
5. require an object to be missing for a wall-clock interval before a
   disappearance is emitted (time-based, so it is independent of the processing
   sample rate);
6. only emit ``appear`` for genuinely new objects or objects returning after a
   real disappearance — never for objects simply re-observed at session start.

All reported changes keep their supporting evidence path and a confidence.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import cv2
import numpy as np

from atlas.schemas import center

MOVE_THRESHOLD = 0.085          # normalised centre displacement from the reference
MOVE_COOLDOWN = 1.5             # seconds before another move for the same object
SMOOTHING = 0.4                 # EMA weight of the newest observation
MISSING_SECONDS = 4.0           # seconds absent before "disappear"
BASELINE_SECONDS = 1.0          # layout at session start is not an "appearance"
CAMERA_SHIFT_SUPPRESS = 0.045   # ignore moves below this after compensation


@dataclass(slots=True)
class ChangeRecord:
    kind: str                    # appear | disappear | move | scene_change
    object_id: int | None
    label: str
    description: str
    confidence: float
    severity: str                # info | notable | high
    meta: dict = field(default_factory=dict)


def scene_fingerprint(frame: np.ndarray) -> np.ndarray:
    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    small = cv2.resize(gray, (32, 18), interpolation=cv2.INTER_AREA).astype(np.float32) / 255.0
    return small.reshape(-1)


def frame_change_score(previous: np.ndarray | None, current: np.ndarray) -> float:
    if previous is None:
        return 1.0
    return float(np.mean(np.abs(previous - current)))


def estimate_global_shift(prev_gray: np.ndarray | None, gray: np.ndarray) -> tuple[float, float]:
    """Estimate (dx, dy) in normalised frame units via phase correlation."""
    if prev_gray is None:
        return (0.0, 0.0)
    a = cv2.resize(prev_gray, (320, 180), interpolation=cv2.INTER_AREA).astype(np.float32)
    b = cv2.resize(gray, (320, 180), interpolation=cv2.INTER_AREA).astype(np.float32)
    a = a - a.mean()
    b = b - b.mean()
    (dx, dy), response = cv2.phaseCorrelate(a, b)
    if not np.isfinite(dx) or not np.isfinite(dy) or response < 0.05:
        return (0.0, 0.0)
    return (float(dx / 320.0), float(dy / 180.0))


class SceneTracker:
    """Tracks the visible object layout for one session."""

    def __init__(self) -> None:
        self.positions: dict[int, tuple[float, float]] = {}
        self.smoothed: dict[int, tuple[float, float]] = {}
        self.last_move_t: dict[int, float] = {}
        self.labels: dict[int, str] = {}
        self.last_seen_t: dict[int, float] = {}
        self.departed: set[int] = set()
        self.last_gray: np.ndarray | None = None
        self.last_fingerprint: np.ndarray | None = None
        self.last_shift: tuple[float, float] = (0.0, 0.0)

    def reset(self) -> None:
        self.__init__()

    def observe(
        self,
        *,
        frame: np.ndarray,
        items: list[dict],
        frame_index: int,
        observed_at: str,
        t_sec: float = 0.0,
        suppress_moves: bool = False,
    ) -> list[ChangeRecord]:
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        self.last_shift = estimate_global_shift(self.last_gray, gray)
        self.last_fingerprint = scene_fingerprint(frame)
        self.last_gray = gray
        shift_x, shift_y = self.last_shift
        camera_moving = abs(shift_x) + abs(shift_y) > 0.02

        changes: list[ChangeRecord] = []
        seen: set[int] = set()
        for item in items:
            object_id = item.get("object_id")
            if object_id is None:
                continue
            object_id = int(object_id)
            seen.add(object_id)
            label = item["label"]
            cx, cy = center(item["box"])
            self.labels[object_id] = label
            previous = self.positions.get(object_id)
            if previous is None:
                # Baseline sightings (an object already in memory that simply
                # starts a new session) are not changes. Only genuinely new
                # objects and objects that had left and come back are.
                description = None
                if t_sec <= BASELINE_SECONDS:
                    # Anything visible when recording starts is the baseline
                    # layout. Reporting it as an appearance would manufacture a
                    # change at the start of every session.
                    description = None
                elif object_id in self.departed and item.get("stable", False):
                    description = f"{item.get('name', label)} reappeared in the scene."
                elif item.get("globally_new") and item.get("stable", False):
                    description = f"{item.get('name', label)} appeared in the scene."
                self.positions[object_id] = (cx, cy)
                if description is not None:
                    self.departed.discard(object_id)
                    changes.append(
                        ChangeRecord(
                            kind="appear",
                            object_id=object_id,
                            label=label,
                            description=description,
                            confidence=float(item["confidence"]),
                            severity="notable",
                            meta={"frame_index": frame_index, "box": item["box"],
                                  "t_sec": round(t_sec, 3)},
                        )
                    )
            else:
                # Compare a smoothed position against a stable reference rather
                # than the previous frame: detector boxes jitter by several
                # percent between frames and would otherwise emit a stream of
                # contradictory left/right move events.
                prior_smooth = self.smoothed.get(object_id, (cx, cy))
                smooth = (
                    (1 - SMOOTHING) * prior_smooth[0] + SMOOTHING * cx,
                    (1 - SMOOTHING) * prior_smooth[1] + SMOOTHING * cy,
                )
                self.smoothed[object_id] = smooth
                predicted = (previous[0] + shift_x, previous[1] + shift_y)
                displacement = ((smooth[0] - predicted[0]) ** 2 + (smooth[1] - predicted[1]) ** 2) ** 0.5
                on_cooldown = (t_sec - self.last_move_t.get(object_id, -1e9)) < MOVE_COOLDOWN
                if displacement >= MOVE_THRESHOLD and not on_cooldown:
                    # A move that a known camera shift fully explains is not an
                    # environmental change; only report the residual.
                    explained = ((shift_x ** 2 + shift_y ** 2) ** 0.5) > 0 and displacement < (
                        MOVE_THRESHOLD + (shift_x ** 2 + shift_y ** 2) ** 0.5
                    )
                    if camera_moving and explained:
                        pass
                    elif suppress_moves:
                        pass
                    else:
                        self.positions[object_id] = smooth
                        self.last_move_t[object_id] = t_sec
                        changes.append(
                            ChangeRecord(
                                kind="move",
                                object_id=object_id,
                                label=label,
                                description=(
                                    f"{item.get('name', label)} moved "
                                    f"{_direction(previous, smooth)}."
                                ),
                                confidence=float(min(0.95, 0.45 + displacement)),
                                severity="notable" if displacement > 0.2 else "info",
                                meta={
                                    "frame_index": frame_index,
                                    "t_sec": round(t_sec, 3),
                                    "from": [round(previous[0], 4), round(previous[1], 4)],
                                    "to": [round(smooth[0], 4), round(smooth[1], 4)],
                                    "camera_shift": [round(shift_x, 4), round(shift_y, 4)],
                                },
                            )
                        )
            self.smoothed.setdefault(object_id, (cx, cy))
            self.last_seen_t[object_id] = t_sec

        for object_id in list(self.positions):
            if object_id in seen:
                continue
            absent_for = t_sec - self.last_seen_t.get(object_id, t_sec)
            if absent_for >= MISSING_SECONDS:
                changes.append(
                    ChangeRecord(
                        kind="disappear",
                        object_id=object_id,
                        label=self.labels.get(object_id, "object"),
                        description=(
                            f"{self.labels.get(object_id, 'object')} is no longer visible "
                            f"(absent for {absent_for:.1f}s)."
                        ),
                        confidence=0.7,
                        severity="notable",
                        meta={"frame_index": frame_index, "t_sec": round(t_sec, 3),
                              "absent_for": round(absent_for, 2),
                              "last_position": list(self.positions[object_id])},
                    )
                )
                self.departed.add(object_id)
                self.positions.pop(object_id, None)
                self.smoothed.pop(object_id, None)
                self.last_move_t.pop(object_id, None)
                self.last_seen_t.pop(object_id, None)
                self.labels.pop(object_id, None)

        if camera_moving and len(changes) == 0:
            changes.append(
                ChangeRecord(
                    kind="scene_change",
                    object_id=None,
                    label="camera",
                    description=(
                        f"Viewpoint shifted ({shift_x:+.2f}, {shift_y:+.2f}); no object-level "
                        "changes detected after compensation."
                    ),
                    confidence=0.55,
                    severity="info",
                    meta={"camera_shift": [round(shift_x, 4), round(shift_y, 4)],
                          "t_sec": round(t_sec, 3)},
                )
            )
        return changes

    def flush(self, frame_index: int) -> list[ChangeRecord]:
        """Emit disappearances for objects still registered at session end."""
        changes = []
        for object_id, position in list(self.positions.items()):
            changes.append(
                ChangeRecord(
                    kind="disappear",
                    object_id=object_id,
                    label=self.labels.get(object_id, "object"),
                    description=f"{self.labels.get(object_id, 'object')} left the scene before the session ended.",
                    confidence=0.6,
                    severity="info",
                    meta={"frame_index": frame_index, "last_position": list(position),
                          "end_of_session": True},
                )
            )
        self.positions.clear()
        self.smoothed.clear()
        self.last_move_t.clear()
        self.labels.clear()
        self.last_seen_t.clear()
        self.departed.clear()
        return changes


def _direction(previous: tuple[float, float], current: tuple[float, float]) -> str:
    dx = current[0] - previous[0]
    dy = current[1] - previous[1]
    if abs(dx) >= abs(dy):
        return "right" if dx > 0 else "left"
    return "down" if dy > 0 else "up"
