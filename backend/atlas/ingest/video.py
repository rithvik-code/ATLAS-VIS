"""Batch ingestion for videos and images."""

from __future__ import annotations

import logging
from datetime import datetime, timezone
from pathlib import Path

import cv2
import numpy as np

from atlas.config import Settings
from atlas.db import Database
from atlas.ingest.sampler import AdaptiveSampler
from atlas.memory import store
from atlas.memory.engine import FrameOutcome, MemoryEngine

logger = logging.getLogger(__name__)


def _parse_start(started_at: str | None) -> datetime:
    if started_at:
        try:
            parsed = datetime.fromisoformat(started_at.replace("Z", "+00:00"))
            return parsed if parsed.tzinfo else parsed.replace(tzinfo=timezone.utc)
        except ValueError:
            pass
    return datetime.now(timezone.utc)


def ingest_video(
    *,
    db: Database,
    engine: MemoryEngine,
    settings: Settings,
    path: str | Path,
    name: str | None = None,
    started_at: str | None = None,
    max_frames: int | None = None,
) -> dict:
    path = Path(path)
    if not path.exists():
        raise FileNotFoundError(f"video not found: {path}")
    cap = cv2.VideoCapture(str(path))
    if not cap.isOpened():
        raise ValueError(f"cannot open video: {path}")
    fps = cap.get(cv2.CAP_PROP_FPS) or 24.0
    if not np.isfinite(fps) or fps <= 0:
        fps = 24.0
    frame_total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH) or 0)
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT) or 0)
    start_dt = _parse_start(started_at)
    session_id = store.create_session(
        db,
        name=name or path.stem,
        source_type="video",
        source_path=str(path),
        started_at=start_dt.isoformat(timespec="seconds"),
        fps=fps,
        width=width,
        height=height,
        frame_count=frame_total or None,
        status="processing",
        detector=getattr(engine.detector, "name", "unknown"),
        embedder=engine.embedder.name,
        meta={"filename": path.name},
    )
    runtime = engine.begin_session(session_id)
    sampler = AdaptiveSampler(settings)
    stride = 1
    limit_frames = max_frames or settings.max_frames_per_video
    if frame_total and frame_total > limit_frames:
        stride = int(np.ceil(frame_total / limit_frames))

    processed = 0
    seen = 0
    index = 0
    last_outcome: FrameOutcome | None = None
    try:
        while True:
            ok, frame = cap.read()
            if not ok:
                break
            if index % stride != 0:
                index += 1
                continue
            t_sec = index / fps
            frame = sampler.resize(frame, settings.process_width)
            score = sampler.score(frame)
            if sampler.should_process(
                t_sec=t_sec,
                score=score,
                confirmed_tracks=len(runtime.tracker.confirmed()),
                first=processed == 0,
            ):
                last_outcome = engine.process_frame(
                    runtime, frame, frame_index=index, t_sec=t_sec
                )
                processed += 1
            seen += 1
            index += 1
    finally:
        cap.release()

    summary = engine.finalize_session(runtime, status="complete")
    summary.update(
        {
            "name": name or path.stem,
            "frames_seen": seen,
            "frames_processed": processed,
            "sampling_ratio": round(processed / max(1, seen), 4),
            "last_outcome": last_outcome.as_dict() if last_outcome else None,
        }
    )
    store.update_session(db, session_id, sampling_json=_json(summary))
    return summary


def ingest_image(
    *,
    db: Database,
    engine: MemoryEngine,
    settings: Settings,
    path: str | Path,
    name: str | None = None,
    started_at: str | None = None,
) -> dict:
    path = Path(path)
    if not path.exists():
        raise FileNotFoundError(f"image not found: {path}")
    image = cv2.imread(str(path))
    if image is None:
        raise ValueError(f"cannot decode image: {path}")
    image = AdaptiveSampler.resize(image, settings.process_width)
    h, w = image.shape[:2]
    start_dt = _parse_start(started_at)
    session_id = store.create_session(
        db,
        name=name or path.stem,
        source_type="image",
        source_path=str(path),
        started_at=start_dt.isoformat(timespec="seconds"),
        fps=None,
        width=w,
        height=h,
        frame_count=1,
        status="processing",
        detector=getattr(engine.detector, "name", "unknown"),
        embedder=engine.embedder.name,
        meta={"filename": path.name},
    )
    runtime = engine.begin_session(session_id)
    # Two passes so temporal differencing has a background model, mimicking a
    # short stationary observation instead of a single instantaneous frame.
    outcome = None
    for _ in range(3):
        outcome = engine.process_frame(runtime, image, frame_index=0, t_sec=0.0)
    summary = engine.finalize_session(runtime, status="complete")
    summary.update(
        {
            "name": name or path.stem,
            "frames_seen": 1,
            "frames_processed": 3,
            "sampling_ratio": 1.0,
            "last_outcome": outcome.as_dict() if outcome else None,
        }
    )
    store.update_session(db, session_id, sampling_json=_json(summary))
    return summary


def _json(payload: dict) -> str:
    import json

    return json.dumps(payload, default=str)
