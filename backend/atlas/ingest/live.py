"""Live webcam observation sessions.

The browser posts JPEG frames; the server runs the same detector/tracker/memory
path as batch ingestion and returns boxes plus newly minted events. Memory is
persisted, so a live session is retrievable later like any other.
"""

from __future__ import annotations

import logging
import threading
import time
from dataclasses import dataclass

import cv2
import numpy as np

from atlas.config import Settings
from atlas.db import Database
from atlas.ingest.sampler import AdaptiveSampler
from atlas.memory import store
from atlas.memory.engine import FrameOutcome, MemoryEngine, SessionRuntime

logger = logging.getLogger(__name__)


@dataclass
class LiveState:
    runtime: SessionRuntime
    sampler: AdaptiveSampler
    started: float
    frame_index: int = 0
    last_outcome: FrameOutcome | None = None


class LiveSessionManager:
    def __init__(self, db: Database, engine: MemoryEngine, settings: Settings) -> None:
        self.db = db
        self.engine = engine
        self.settings = settings
        self._sessions: dict[int, LiveState] = {}
        self._lock = threading.RLock()

    def start(self, name: str | None = None) -> dict:
        session_id = store.create_session(
            self.db,
            name=name or f"Live observation {time.strftime('%H:%M:%S')}",
            source_type="webcam",
            started_at=None,
            status="live",
            detector=getattr(self.engine.detector, "name", "unknown"),
            embedder=self.engine.embedder.name,
        )
        runtime = self.engine.begin_session(session_id)
        state = LiveState(runtime=runtime, sampler=AdaptiveSampler(self.settings), started=time.time())
        with self._lock:
            self._sessions[session_id] = state
        return {"session_id": session_id, "status": "live"}

    def process_jpeg(self, session_id: int, jpeg: bytes) -> dict:
        with self._lock:
            state = self._sessions.get(session_id)
        if state is None:
            raise KeyError(f"live session {session_id} is not active")
        buffer = np.frombuffer(jpeg, dtype=np.uint8)
        frame = cv2.imdecode(buffer, cv2.IMREAD_COLOR)
        if frame is None:
            raise ValueError("invalid JPEG payload")
        frame = AdaptiveSampler.resize(frame, self.settings.process_width)
        state.frame_index += 1
        t_sec = time.time() - state.started
        outcome = self.engine.process_frame(
            state.runtime, frame, frame_index=state.frame_index, t_sec=t_sec, live=True
        )
        state.last_outcome = outcome
        return {
            "session_id": session_id,
            "processed_frames": state.runtime.processed_frames,
            "outcome": outcome.as_dict(),
            "objects": len(state.runtime.object_counts),
        }

    def stop(self, session_id: int) -> dict:
        with self._lock:
            state = self._sessions.pop(session_id, None)
        if state is None:
            raise KeyError(f"live session {session_id} is not active")
        summary = self.engine.finalize_session(state.runtime, status="complete")
        summary["duration_sec"] = round(time.time() - state.started, 2)
        return summary

    def active(self) -> list[dict]:
        with self._lock:
            return [
                {
                    "session_id": sid,
                    "processed_frames": st.runtime.processed_frames,
                    "objects": len(st.runtime.object_counts),
                    "duration_sec": round(time.time() - st.started, 2),
                }
                for sid, st in self._sessions.items()
            ]
