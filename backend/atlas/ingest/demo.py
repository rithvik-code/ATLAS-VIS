"""Seed ATLAS with synthetic sessions (offline, reproducible).

Scenes are rendered frame by frame and processed by the *real* pipeline using
the classical CPU detector. No observations are fabricated: everything in the
database comes from the detector, tracker and memory engine.
"""

from __future__ import annotations

import logging

import cv2

from atlas.config import Settings
from atlas.db import Database
from atlas.detect.classical import ClassicalDetector
from atlas.ingest.scenes import FPS, build_scenes, render_background, render_frame
from atlas.memory import store
from atlas.memory.engine import MemoryEngine

logger = logging.getLogger(__name__)


def seed_demo(
    *,
    db: Database,
    settings: Settings,
    engine: MemoryEngine | None = None,
    overwrite: bool = False,
    frame_stride: int = 1,
) -> list[dict]:
    existing = store.list_sessions(db, limit=500)
    demo_sessions = [s for s in existing if s["source_type"] == "demo"]
    if demo_sessions and not overwrite:
        logger.info("Demo data already present (%d sessions); skipping", len(demo_sessions))
        return [{"session_id": s["id"], "name": s["name"], "skipped": True} for s in demo_sessions]
    if overwrite:
        for session in demo_sessions:
            store.delete_session(db, session["id"])
        # Removing a session cascades to its observations; objects created by
        # earlier demo runs would otherwise linger with no evidence at all.
        store.delete_orphan_objects(db)

    engine = engine or MemoryEngine(db, settings, ClassicalDetector(), _demo_embedder(settings))
    results = []
    for spec in build_scenes():
        results.append(_run_scene(db, settings, engine, spec, frame_stride=frame_stride))
    return results


def _demo_embedder(settings: Settings):
    from atlas.embed import create_embedder

    return create_embedder(settings)


def _run_scene(
    db: Database, settings: Settings, engine: MemoryEngine, spec, frame_stride: int = 1
) -> dict:
    from datetime import datetime

    start = datetime.fromisoformat(spec.start_local)
    session_id = store.create_session(
        db,
        name=spec.name,
        source_type="demo",
        source_path=None,
        started_at=start.isoformat(timespec="seconds"),
        fps=FPS,
        width=1280,
        height=720,
        frame_count=int(spec.duration * FPS),
        status="processing",
        detector="classical",
        embedder=engine.embedder.name,
        notes=spec.description,
        meta={"scene": spec.name, "synthetic": True},
    )
    runtime = engine.begin_session(session_id)
    # CPU baseline calibration: one empty plate per session, mirroring a fixed
    # camera that is observed before the objects are placed.
    detector = runtime.detector
    if hasattr(detector, "calibrate"):
        detector.calibrate(render_background(spec))
    total = int(spec.duration * FPS)
    processed = 0
    # Process every frame: the synthetic detector relies on temporal motion,
    # and the compression/identity stages are what we want to exercise.
    for index in range(0, total, max(1, frame_stride)):
        t_sec = index / FPS
        frame = render_frame(spec, t_sec)
        engine.process_frame(runtime, frame, frame_index=index, t_sec=t_sec)
        processed += 1
    summary = engine.finalize_session(runtime, status="complete")
    summary.update({"name": spec.name, "scene": spec.name, "frames_processed": processed})
    store.update_session(db, session_id, sampling_json='{"demo": true}')
    logger.info("Demo scene seeded: %s (session %s)", spec.name, session_id)
    return summary


def render_preview(spec, out_path: str) -> None:
    """Utility: dump one frame of a scene (used by tests/scripts)."""
    frame = render_frame(spec, spec.duration / 2)
    cv2.imwrite(out_path, frame)


__all__ = ["seed_demo", "build_scenes", "render_preview"]
