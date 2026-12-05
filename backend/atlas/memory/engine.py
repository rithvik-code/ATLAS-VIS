"""The memory engine.

Turns per-frame perception into durable, evidence-backed memory. Used by both
the batch ingestion worker and the live webcam endpoint, so both paths produce
identical memory semantics.
"""

from __future__ import annotations

import json
import logging
import threading
from dataclasses import dataclass, field
from datetime import datetime, timedelta, timezone
from pathlib import Path

import cv2
import numpy as np

from atlas.config import Settings
from atlas.db import Database, utc_now
from atlas.detect.base import Detector
from atlas.embed.base import Embedder
from atlas.memory import store
from atlas.memory.changes import ChangeRecord, SceneTracker
from atlas.memory.identity import IdentityResolver
from atlas.memory.index import VisualIndex
from atlas.memory.spatial import derive_relations
from atlas.schemas import Detection
from atlas.track.tracker import MultiObjectTracker, TrackUpdate

logger = logging.getLogger(__name__)


def _zone(box: tuple[float, float, float, float]) -> str:
    cx = (box[0] + box[2]) / 2
    cy = (box[1] + box[3]) / 2
    horizontal = "left" if cx < 1 / 3 else ("right" if cx > 2 / 3 else "center")
    vertical = "upper" if cy < 1 / 3 else ("lower" if cy > 2 / 3 else "middle")
    return f"{vertical}-{horizontal}"


@dataclass
class FrameOutcome:
    frame_index: int
    t_sec: float
    processed: bool
    detections: int
    new_observations: list[int] = field(default_factory=list)
    changes: list[ChangeRecord] = field(default_factory=list)
    boxes: list[dict] = field(default_factory=list)
    saved_evidence: list[str] = field(default_factory=list)

    def as_dict(self) -> dict:
        return {
            "frame_index": self.frame_index,
            "t_sec": round(self.t_sec, 3),
            "processed": self.processed,
            "detections": self.detections,
            "new_observations": self.new_observations,
            "changes": [
                {
                    "kind": c.kind,
                    "object_id": c.object_id,
                    "label": c.label,
                    "description": c.description,
                    "confidence": round(c.confidence, 3),
                    "severity": c.severity,
                }
                for c in self.changes
            ],
            "boxes": self.boxes,
        }


@dataclass
class SessionRuntime:
    session_id: int
    session_started_at: datetime
    detector: Detector
    tracker: MultiObjectTracker
    scene: SceneTracker
    processed_frames: int = 0
    last_relation_frame: int = -100
    last_processed_t: float = -1.0
    last_fingerprint: np.ndarray | None = None
    object_counts: dict[int, int] = field(default_factory=dict)
    lock: threading.RLock = field(default_factory=threading.RLock)
    save_context: dict[int, float] = field(default_factory=dict)

    def observed_at(self, t_sec: float) -> str:
        moment = self.session_started_at + timedelta(seconds=max(0.0, t_sec))
        return moment.astimezone(timezone.utc).isoformat(timespec="seconds")


class MemoryEngine:
    def __init__(self, db: Database, settings: Settings, detector: Detector, embedder: Embedder) -> None:
        self.db = db
        self.settings = settings
        self.detector = detector
        self.embedder = embedder
        self.identity = IdentityResolver(db, high=settings.reid_high, low=settings.reid_low)
        self.index = VisualIndex(db)

    # ------------------------------------------------------------------
    # session lifecycle
    # ------------------------------------------------------------------
    def begin_session(self, session_id: int) -> SessionRuntime:
        session = store.get_session(self.db, session_id)
        if session is None:
            raise ValueError(f"session {session_id} not found")
        started = store.parse_iso(session["started_at"]) or datetime.now(timezone.utc)
        self.detector.reset()
        runtime = SessionRuntime(
            session_id=session_id,
            session_started_at=started,
            detector=self.detector,
            tracker=MultiObjectTracker(
                iou_threshold=self.settings.track_iou_threshold,
                max_age=self.settings.track_max_age_frames,
                min_hits=self.settings.track_min_hits,
            ),
            scene=SceneTracker(),
        )
        return runtime

    def finalize_session(self, runtime: SessionRuntime, *, status: str = "complete") -> dict:
        with runtime.lock:
            # Objects still present when recording stops have not "left the
            # scene"; flushing only clears tracker state. Emitting disappear
            # events here would manufacture a false change at the end of every
            # session.
            runtime.scene.flush(runtime.processed_frames)
            pruned = self._compress_session(runtime.session_id)
            for object_id in list(runtime.object_counts):
                store.refresh_object_stats(self.db, object_id)
            store.update_session(
                self.db,
                runtime.session_id,
                status=status,
                ended_at=utc_now(),
                processed_frames=runtime.processed_frames,
            )
        summary = {
            "session_id": runtime.session_id,
            "processed_frames": runtime.processed_frames,
            "pruned_observations": pruned,
            "objects": len(runtime.object_counts),
            "status": status,
        }
        logger.info("Session %s finalised: %s", runtime.session_id, summary)
        return summary

    # ------------------------------------------------------------------
    # frame processing
    # ------------------------------------------------------------------
    def process_frame(
        self,
        runtime: SessionRuntime,
        frame: np.ndarray,
        *,
        frame_index: int,
        t_sec: float,
        live: bool = False,
    ) -> FrameOutcome:
        observed_at = runtime.observed_at(t_sec)
        with runtime.lock:
            detections = runtime.detector.detect(frame)
            for det in detections:
                det.attributes["embedding"] = self._embed_crop(frame, det.box)
            updates = runtime.tracker.update(detections, t_sec)
            runtime.processed_frames += 1
            outcome = FrameOutcome(frame_index=frame_index, t_sec=t_sec, processed=True,
                                   detections=len(detections))
            items: list[dict] = []
            for update in updates:
                if update.track.hits < runtime.tracker.min_hits:
                    continue
                item = self._register_update(runtime, update, frame, frame_index, t_sec, observed_at, live)
                if item is not None:
                    items.append(item)
                    outcome.boxes.append(item)
                    if item.get("observation_id"):
                        outcome.new_observations.append(item["observation_id"])
            outcome.saved_evidence = [i["evidence_path"] for i in items if i.get("evidence_path")]

            if len(items) >= 2 and frame_index - runtime.last_relation_frame >= 3:
                runtime.last_relation_frame = frame_index
                self._update_relations(runtime, items, observed_at)

            changes = runtime.scene.observe(
                frame=frame,
                items=items,
                frame_index=frame_index,
                observed_at=observed_at,
                t_sec=t_sec,
            )
            for change in changes:
                evidence = self._save_scene_evidence(runtime, frame, frame_index, change.kind)
                self._persist_change(runtime.session_id, change, observed_at, evidence)
            outcome.changes = changes

            runtime.last_processed_t = t_sec
            runtime.last_fingerprint = runtime.scene.last_fingerprint
            return outcome

    # ------------------------------------------------------------------
    # internals
    # ------------------------------------------------------------------
    def _embed_crop(self, frame: np.ndarray, box: tuple[float, float, float, float]) -> np.ndarray | None:
        h, w = frame.shape[:2]
        x1, y1, x2, y2 = [int(round(v)) for v in box]
        # Trim slightly inside the box so surrounding background contributes less
        # to the appearance descriptor (see LocalAppearanceEmbedder).
        trim_x = int(0.10 * (x2 - x1))
        trim_y = int(0.10 * (y2 - y1))
        crop = frame[
            max(0, y1 + trim_y) : min(h, y2 - trim_y),
            max(0, x1 + trim_x) : min(w, x2 - trim_x),
        ]
        if crop.size == 0:
            crop = frame[max(0, y1) : min(h, y2), max(0, x1) : min(w, x2)]
        if crop.size == 0:
            return None
        return self.embedder.embed(crop)

    def _register_update(
        self,
        runtime: SessionRuntime,
        update: TrackUpdate,
        frame: np.ndarray,
        frame_index: int,
        t_sec: float,
        observed_at: str,
        live: bool,
    ) -> dict | None:
        track = update.track
        det = update.detection
        h, w = frame.shape[:2]
        embedding = det.attributes.get("embedding")
        box_norm = (
            max(0.0, det.box[0] / w), max(0.0, det.box[1] / h),
            min(1.0, det.box[2] / w), min(1.0, det.box[3] / h),
        )

        if "object_id" not in track.attributes:
            # A trained label head can name detections the detector left
            # generic; it only overrides when confident, and records that the
            # label came from a learned model rather than the detector.
            if det.label == "object":
                from atlas.train.runtime import classify_label

                predicted = classify_label(self.db, embedding)
                if predicted is not None and predicted[1] >= 0.55:
                    det.label = predicted[0]
                    det.attributes["label_source"] = f"learned_head:{predicted[1]:.2f}"

            # Spatio-temporal continuity: a track that breaks and restarts a few
            # seconds later in the same place is almost certainly the same
            # physical object. This is the main defence against fragmentation
            # for small objects whose detector boxes flicker.
            spatial_match = store.find_recent_object_near(
                self.db,
                session_id=runtime.session_id,
                label=det.label,
                box=box_norm,
                t_sec=t_sec,
                max_seconds=6.0,
                max_distance=0.20,
            )
            if spatial_match is not None:
                matched_id, distance = spatial_match
                track.attributes["object_id"] = matched_id
                track.attributes["identity_state"] = "confirmed"
                track.attributes["identity_confidence"] = float(max(0.65, 0.92 - distance))
                track.attributes["identity_source"] = "spatial_continuity"
                track.attributes["hypothesis_candidates"] = []
                runtime.object_counts[matched_id] = runtime.object_counts.get(matched_id, 0) + 1
            else:
                decision = self.identity.resolve(
                    label=det.label, embedding=embedding, timestamp=observed_at
                )
                if decision.matched_label:
                    # Generic detections adopt the remembered object's class.
                    det.label = decision.matched_label
                track.attributes["object_id"] = decision.object_id
                track.attributes["identity_state"] = decision.state
                track.attributes["identity_confidence"] = decision.confidence
                track.attributes["hypothesis_candidates"] = decision.candidate_scores or []
                track.attributes["identity_source"] = "appearance"
                runtime.object_counts[decision.object_id] = runtime.object_counts.get(decision.object_id, 0) + 1
        object_id = int(track.attributes["object_id"])
        identity_state = str(track.attributes.get("identity_state", "tentative"))
        identity_conf = float(track.attributes.get("identity_confidence", 0.5))

        object_row = store.get_object(self.db, object_id)
        name = object_row["canonical_name"] if object_row else det.label.title()
        globally_new = bool(object_row is not None and int(object_row["observation_count"]) == 0)

        saved = track.attributes.get("saved", False)
        last_norm = track.attributes.get("last_saved_box")
        moved = False
        if last_norm is not None:
            moved = abs(box_norm[0] - last_norm[0]) + abs(box_norm[1] - last_norm[1]) > 0.05
        seconds_since_save = t_sec - float(track.attributes.get("last_saved_t", -1e9))
        should_save = (
            not saved
            or moved
            or seconds_since_save >= 3.0
            or det.confidence > float(track.attributes.get("last_saved_conf", 0.0)) + 0.10
        )
        count = runtime.object_counts.get(object_id, 0)
        if count >= self.settings.max_observations_per_object_session and not moved:
            should_save = False

        evidence_path = None
        observation_id = None
        if should_save:
            evidence_path = self._save_object_evidence(runtime, frame, det, frame_index, track.track_id)
            observation_id = store.add_observation(
                self.db,
                session_id=runtime.session_id,
                object_id=object_id,
                track_id=track.track_id,
                frame_index=frame_index,
                t_sec=t_sec,
                observed_at=observed_at,
                label=det.label,
                confidence=det.confidence,
                identity_confidence=identity_conf,
                identity_state=identity_state,
                box=box_norm,
                embedding=embedding,
                thumbnail_path=evidence_path,
                evidence_path=evidence_path,
                zone=_zone(box_norm),
                meta={
                    "detector": det.source,
                    "attributes": det.attributes.get("attributes", {}),
                    "identity_source": track.attributes.get("identity_source"),
                    "label_source": det.attributes.get("label_source"),
                    "track_hits": track.hits,
                },
            )
            runtime.object_counts[object_id] = count + 1
            track.attributes["saved"] = True
            track.attributes["last_saved_box"] = box_norm
            track.attributes["last_saved_t"] = t_sec
            track.attributes["last_saved_conf"] = det.confidence
            store.update_object_prototype(
                self.db, object_id, embedding, count, max(identity_conf, det.confidence)
            )
            store.refresh_object_stats(self.db, object_id)
            if identity_state == "hypothesis":
                candidates = track.attributes.get("hypothesis_candidates") or []
                for candidate_id, score in candidates:
                    if score >= self.settings.reid_low:
                        existing = self.db.query_one(
                            "SELECT id FROM identity_hypotheses WHERE observation_id = ?"
                            " AND candidate_object_id = ?",
                            (observation_id, candidate_id),
                        )
                        if existing is None:
                            store.add_hypothesis(
                                self.db,
                                observation_id=observation_id,
                                candidate_object_id=int(candidate_id),
                                score=float(score),
                                reason="ambiguous cross-session appearance match",
                            )
                # One hypothesis per candidate per track: later observations of
                # the same track would otherwise duplicate the same record.
                track.attributes["hypothesis_candidates"] = []

        stable = track.hits >= max(2, runtime.tracker.min_hits)
        return {
            "object_id": object_id,
            "label": det.label,
            "name": name,
            "box": box_norm,
            "confidence": det.confidence,
            "identity_confidence": identity_conf,
            "identity_state": identity_state,
            "observation_id": observation_id,
            "evidence_path": evidence_path,
            "zone": _zone(box_norm),
            "stable": stable,
            "globally_new": globally_new,
            "track_id": track.track_id,
        }

    def _update_relations(self, runtime: SessionRuntime, items: list[dict], observed_at: str) -> None:
        names = {}
        for item in items:
            if item["object_id"] not in names:
                row = store.get_object(self.db, item["object_id"])
                names[item["object_id"]] = row["canonical_name"] if row else item["label"]
        relation_items = [
            {
                "object_id": item["object_id"],
                "label": item["label"],
                "box": item["box"],
                "confidence": item["confidence"],
            }
            for item in items
        ]
        for rel in derive_relations(relation_items):
            store.upsert_relation(
                self.db,
                subject_object_id=rel.subject_object_id,
                predicate=rel.predicate,
                target_object_id=rel.target_object_id,
                target_label=rel.target_label,
                confidence=rel.confidence,
                state=rel.state,
                session_id=runtime.session_id,
                frame_index=runtime.processed_frames,
                observed_at=observed_at,
            )

    def _persist_change(
        self,
        session_id: int,
        change: ChangeRecord,
        observed_at: str,
        evidence_path: str | None = None,
    ) -> None:
        severity_confidence = {
            "appear": change.confidence,
            "disappear": change.confidence,
            "move": change.confidence,
            "scene_change": change.confidence,
        }.get(change.kind, 0.5)
        store.add_event(
            self.db,
            session_id=session_id,
            object_id=change.object_id,
            observation_id=None,
            kind=change.kind,
            description=change.description,
            confidence=severity_confidence,
            occurred_at=observed_at,
            frame_index=change.meta.get("frame_index"),
            t_sec=change.meta.get("t_sec"),
            evidence_path=evidence_path,
            status="active",
            meta=change.meta,
        )

    # ------------------------------------------------------------------
    # evidence files
    # ------------------------------------------------------------------
    def _evidence_dir(self, session_id: int) -> Path:
        directory = self.settings.evidence_dir / f"session_{session_id:04d}"
        directory.mkdir(parents=True, exist_ok=True)
        return directory

    def _relative(self, path: Path) -> str:
        try:
            return path.relative_to(self.settings.data_dir).as_posix()
        except ValueError:
            return path.as_posix()

    def _write_jpeg(self, path: Path, image: np.ndarray, max_width: int) -> None:
        h, w = image.shape[:2]
        if w > max_width:
            scale = max_width / float(w)
            image = cv2.resize(image, (max_width, max(1, int(h * scale))), interpolation=cv2.INTER_AREA)
        cv2.imwrite(
            str(path), image, [int(cv2.IMWRITE_JPEG_QUALITY), int(self.settings.jpeg_quality)]
        )

    def _save_object_evidence(
        self,
        runtime: SessionRuntime,
        frame: np.ndarray,
        det: Detection,
        frame_index: int,
        track_id: int,
    ) -> str:
        h, w = frame.shape[:2]
        x1, y1, x2, y2 = [int(round(v)) for v in det.box]
        pad_x = int(0.18 * (x2 - x1))
        pad_y = int(0.18 * (y2 - y1))
        crop = frame[
            max(0, y1 - pad_y) : min(h, y2 + pad_y),
            max(0, x1 - pad_x) : min(w, x2 + pad_x),
        ]
        if crop.size == 0:
            crop = frame
        path = self._evidence_dir(runtime.session_id) / f"f{frame_index:06d}_t{track_id:03d}.jpg"
        self._write_jpeg(path, crop, self.settings.evidence_width)
        return self._relative(path)

    def _save_scene_evidence(
        self, runtime: SessionRuntime, frame: np.ndarray, frame_index: int, kind: str
    ) -> str:
        path = self._evidence_dir(runtime.session_id) / f"scene_{kind}_{frame_index:06d}.jpg"
        self._write_jpeg(path, frame, self.settings.evidence_width)
        return self._relative(path)

    # ------------------------------------------------------------------
    # compression
    # ------------------------------------------------------------------
    def _compress_session(self, session_id: int) -> int:
        """Adaptive memory compression.

        Keeps the observations that carry the most information per object:
        first sighting, highest-confidence sighting, final sighting, and the
        largest positional jump. Everything else is pruned (with its evidence
        file) once the per-object-session budget is exceeded.
        """
        budget = self.settings.max_observations_per_object_session
        groups = self.db.query(
            "SELECT object_id FROM observations WHERE session_id = ? AND object_id IS NOT NULL"
            " GROUP BY object_id HAVING COUNT(*) > ?",
            (session_id, budget),
        )
        pruned = 0
        for row in groups:
            object_id = int(row["object_id"])
            obs = self.db.query(
                "SELECT * FROM observations WHERE session_id = ? AND object_id = ?"
                " ORDER BY frame_index",
                (session_id, object_id),
            )
            keep: set[int] = {int(obs[0]["id"]), int(obs[-1]["id"])}
            best_conf = max(obs, key=lambda r: r["confidence"])
            keep.add(int(best_conf["id"]))
            jumps = []
            for prev, cur in zip(obs, obs[1:]):
                dist = abs(cur["x1"] - prev["x1"]) + abs(cur["y1"] - prev["y1"])
                jumps.append((dist, int(cur["id"])))
            for dist, obs_id in sorted(jumps, reverse=True)[: max(4, budget // 4)]:
                keep.add(obs_id)
            for row in obs:
                if len(keep) >= budget:
                    break
                keep.add(int(row["id"]))
            for row in obs:
                obs_id = int(row["id"])
                if obs_id in keep:
                    continue
                evidence = row["evidence_path"]
                if evidence:
                    path = self.settings.data_dir / evidence
                    if path.exists():
                        try:
                            path.unlink()
                        except OSError:
                            pass
                self.db.execute("DELETE FROM observations WHERE id = ?", (obs_id,))
                pruned += 1
        if pruned:
            self.db.audit(
                "session",
                session_id,
                "memory_compression",
                after={"pruned_observations": pruned, "budget": budget},
                reason="adaptive per-object evidence budget",
            )
        return pruned

    # ------------------------------------------------------------------
    # maintenance
    # ------------------------------------------------------------------
    def rebuild_index(self) -> str:
        self.index._count = -1
        self.index._ensure_fresh()
        return self.index.backend

    def stats(self) -> dict:
        return {
            **store.overview_stats(self.db),
            "vector_backend": self.index.backend,
            "embedder": self.embedder.name,
            "embedding_dim": self.embedder.dim,
            "detector": getattr(self.detector, "name", "unknown"),
        }
