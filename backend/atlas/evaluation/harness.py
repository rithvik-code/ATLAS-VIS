"""Reproducible evaluation over the deterministic synthetic scenes.

Three approaches are scored on identical frames with identical detection and
embedding code, so the comparison isolates the memory design:

    1. naive_keyframe        - periodic keyframes, tracker-id identity
    2. embedding_retrieval   - per-frame storage, hard-threshold embedding identity
    3. atlas_memory          - object-centric memory with uncertainty and evidence

Reported metrics: detection precision/recall/F1/IoU at 0.5, identity purity and
id switches, change-detection precision/recall, retrieval Recall@5 and measured
latency / storage. Nothing is hard-coded: every number comes from a run.
"""

from __future__ import annotations

import json
import time
from datetime import datetime, timezone
from pathlib import Path

import numpy as np

from atlas.config import Settings
from atlas.db import Database
from atlas.detect.classical import ClassicalDetector
from atlas.embed import create_embedder
from atlas.evaluation import baselines, metrics
from atlas.ingest.demo import seed_demo
from atlas.ingest.scenes import FRAME_H, FRAME_W, FPS, SceneSpec, build_scenes, ground_truth
from atlas.memory import store
from atlas.memory.engine import MemoryEngine
from atlas.schemas import iou


def _gt_lookup(scene: SceneSpec, t_sec: float) -> list[dict]:
    return ground_truth(scene, t_sec)


def _assign_gt(records: list[dict], scene: SceneSpec) -> None:
    """Attach the ground-truth key to each record by IoU matching."""
    for record in records:
        best_key, best_iou = None, 0.5
        for gt in _gt_lookup(scene, float(record["t_sec"])):
            overlap = iou(tuple(record["box"]), tuple(gt["box"]))
            if overlap >= best_iou:
                best_key, best_iou = gt["key"], overlap
        record["gt_key"] = best_key


def _identity_map(records: list[dict]) -> dict[str, str]:
    from collections import Counter, defaultdict

    mapping: dict[str, Counter] = defaultdict(Counter)
    for record in records:
        if record.get("gt_key") is None:
            continue
        mapping[str(record["identity"])][record["gt_key"]] += 1
    return {identity: counter.most_common(1)[0][0] for identity, counter in mapping.items()}


def _retrieval_recall(records: list[dict], k: int = 5, max_queries: int = 40) -> float:
    pool = [r for r in records if r.get("embedding") is not None and r.get("gt_key")]
    if len(pool) < 2:
        return 0.0
    identity_map = _identity_map(records)
    matrix = np.vstack([np.asarray(r["embedding"], dtype=np.float32) for r in pool])
    norms = np.linalg.norm(matrix, axis=1, keepdims=True)
    matrix = matrix / np.maximum(norms, 1e-8)
    keys = [r["gt_key"] for r in pool]
    identities = [str(r["identity"]) for r in pool]
    step = max(1, len(pool) // max_queries)
    hits = 0
    queries = 0
    for index in range(0, len(pool), step):
        if queries >= max_queries:
            break
        queries += 1
        sims = matrix @ matrix[index]
        order = np.argsort(-sims)
        seen: set[str] = set()
        retrieved: list[str] = []
        for candidate in order:
            if candidate == index:
                continue
            identity = identities[candidate]
            if identity in seen:
                continue
            seen.add(identity)
            retrieved.append(identity_map.get(identity, ""))
            if len(retrieved) >= k:
                break
        if keys[index] in retrieved:
            hits += 1
    return hits / max(1, queries)


def _event_records_from_db(db: Database, session_id: int) -> list[dict]:
    rows = store.list_events(db, limit=1000, session_id=session_id)
    out = []
    for row in rows:
        if row["kind"] not in {"appear", "disappear", "move"}:
            # scene_change is an informational camera notice, not an object
            # change, and the ground truth only contains object-level events.
            continue
        out.append(
            {
                "kind": row["kind"],
                "label": row.get("object_label") or "object",
                "t_sec": float(row.get("t_sec") or 0.0),
            }
        )
    return out


def _atlas_records(db: Database, session_name: str, scene: SceneSpec) -> tuple[list[dict], list[dict]]:
    session = db.query_one("SELECT id, started_at FROM sessions WHERE name = ?", (session_name,))
    if session is None:
        return [], []
    rows = db.query(
        "SELECT o.*, s.name AS session_name FROM observations o"
        " JOIN sessions s ON s.id = o.session_id WHERE o.session_id = ? ORDER BY o.frame_index",
        (session["id"],),
    )
    records = []
    for row in rows:
        records.append(
            {
                "frame_index": int(row["frame_index"]),
                "t_sec": float(row["t_sec"] or 0.0),
                "label": row["label"],
                "box": (
                    float(row["x1"]) * FRAME_W,
                    float(row["y1"]) * FRAME_H,
                    float(row["x2"]) * FRAME_W,
                    float(row["y2"]) * FRAME_H,
                ),
                "identity": f"atlas-{row['object_id']}",
                "confidence": float(row["confidence"]),
                "embedding": _decode(row["embedding"], row["embedding_dim"]),
            }
        )
    return records, _event_records_from_db(db, int(session["id"]))


def _decode(blob: bytes | None, dim: int | None) -> np.ndarray | None:
    if not blob or not dim:
        return None
    return np.frombuffer(blob, dtype=np.float32).copy()


def _summarise(
    name: str,
    per_scene: list[dict],
    latencies: list[float],
    stored_observations: int,
    embedding_dim: int,
    wall_sec: float,
) -> dict:
    detection = metrics.DetectionScore()
    switches = 0
    purity_num = 0.0
    identities = 0
    gt_objects = 0
    covered = 0
    events = {"matched": 0, "predicted": 0, "expected": 0}
    recall = []
    for scene in per_scene:
        detection.merge(scene["detection_score"])
        switches += scene["identity"]["id_switches"]
        identities += scene["identity"]["identities"]
        gt_objects += scene["identity"]["ground_truth_objects"]
        purity_num += scene["identity"]["purity"]
        covered += round(scene["identity"]["coverage"] * scene["identity"]["ground_truth_objects"])
        events["matched"] += scene["events"]["matched"]
        events["predicted"] += scene["events"]["predicted"]
        events["expected"] += scene["events"]["expected"]
        recall.append(scene["retrieval_recall_at_5"])
    event_precision = events["matched"] / events["predicted"] if events["predicted"] else 0.0
    event_recall = events["matched"] / events["expected"] if events["expected"] else 0.0
    return {
        "approach": name,
        "detection": detection.as_dict(),
        "identity": {
            "mean_purity": round(purity_num / max(1, len(per_scene)), 4),
            "id_switches": switches,
            "identities": identities,
            "ground_truth_objects": gt_objects,
            "class_coverage": round(covered / max(1, gt_objects), 4),
        },
        "change_detection": {
            "precision": round(event_precision, 4),
            "recall": round(event_recall, 4),
            "f1": round(
                2 * event_precision * event_recall / (event_precision + event_recall), 4
            ) if (event_precision + event_recall) else 0.0,
            "matched": events["matched"],
            "predicted": events["predicted"],
            "expected": events["expected"],
        },
        "retrieval_recall_at_5": round(float(np.mean(recall)) if recall else 0.0, 4),
        "latency_ms_per_frame": {
            "median": round(metrics.percentile(latencies, 50), 2),
            "p95": round(metrics.percentile(latencies, 95), 2),
        },
        "storage": {
            "retained_observations": stored_observations,
            "embedding_kb": round(stored_observations * embedding_dim * 4 / 1024, 1),
        },
        "wall_sec": round(wall_sec, 1),
        "per_scene": [
            {
                "scene": scene["scene"],
                "detection": scene["detection_score"].as_dict(),
                "identity": scene["identity"],
                "events": scene["events"],
                "retrieval_recall_at_5": scene["retrieval_recall_at_5"],
            }
            for scene in per_scene
        ],
    }


def _qa_accuracy(db: Database) -> dict | None:
    """Score a fixed question set against ground-truth visibility windows."""
    from atlas.reasoning.answer import AnswerEngine

    session = db.query_one("SELECT started_at FROM sessions WHERE name = ?", ("Study Desk · morning",))
    if session is None:
        return None
    started = store.parse_iso(session["started_at"])
    if started is None:
        return None
    if started.tzinfo is None:
        # Demo start times are local wall-clock strings; observations are stored
        # in UTC. Attach the machine's local offset before subtracting.
        started = started.astimezone()
    engine = AnswerEngine(db)
    checks = []

    def seconds(answer: dict) -> float | None:
        for item in answer.get("evidence", []):
            stamp = item.get("observed_at")
            if not stamp:
                continue
            moment = store.parse_iso(stamp)
            if moment is not None:
                return (moment - started).total_seconds()
        return None

    last_bottle = engine.answer("when did you last see the bottle")
    delta = seconds(last_bottle)
    checks.append(
        {
            "question": "when did you last see the bottle",
            "expected": "≈13 s after session start",
            "observed": None if delta is None else round(delta, 1),
            "pass": delta is not None and abs(delta - 13.0) <= 6.0,
            "grounded": last_bottle.get("grounded"),
        }
    )

    first_backpack = engine.answer("when did you first see the backpack")
    delta = seconds(first_backpack)
    checks.append(
        {
            "question": "when did you first see the backpack",
            "expected": "≈15 s after session start",
            "observed": None if delta is None else round(delta, 1),
            "pass": delta is not None and abs(delta - 15.0) <= 6.0,
            "grounded": first_backpack.get("grounded"),
        }
    )

    chairs = engine.answer("how many chairs have you seen")
    checks.append(
        {
            "question": "how many chairs have you seen",
            "expected": "1 remembered chair",
            "observed": chairs.get("answer"),
            "pass": chairs.get("grounded") and "1 chair" in (chairs.get("answer") or ""),
            "grounded": chairs.get("grounded"),
        }
    )

    changed = engine.answer("what changed")
    text = (changed.get("answer") or "").lower()
    checks.append(
        {
            "question": "what changed",
            "expected": "mentions an appearance and a disappearance",
            "observed": text[:160],
            "pass": changed.get("grounded") and "appeared" in text and "no longer visible" in text,
            "grounded": changed.get("grounded"),
        }
    )

    where = engine.answer("where is the laptop")
    checks.append(
        {
            "question": "where is the laptop",
            "expected": "grounded location answer with evidence",
            "observed": (where.get("answer") or "")[:160],
            "pass": bool(where.get("grounded") and where.get("evidence")),
            "grounded": where.get("grounded"),
        }
    )

    unknown = engine.answer("what did the cat eat yesterday")
    checks.append(
        {
            "question": "what did the cat eat yesterday",
            "expected": "refuses to answer",
            "observed": (unknown.get("answer") or "")[:120],
            "pass": unknown.get("grounded") is False,
            "grounded": unknown.get("grounded"),
        }
    )

    passed = sum(1 for check in checks if check["pass"])
    return {
        "accuracy": round(passed / len(checks), 4),
        "passed": passed,
        "total": len(checks),
        "checks": checks,
        "note": "Timing tolerance ±6 s; scene start times come from the demo specification.",
    }


def _copy_trained_model(source: Database, target: Database) -> dict | None:
    """Carry the trained identity model into the fresh evaluation database.

    Without this the evaluation would silently score the hand-set defaults and
    the reported numbers would not match what the dashboard is running.
    """
    row = source.query_one(
        "SELECT * FROM identity_models WHERE active = 1 ORDER BY version DESC LIMIT 1"
    )
    if row is None:
        return None
    payload = dict(row)
    target.execute(
        "INSERT INTO identity_models(version, created_at, embedder, dim, weights, high, low,"
        " label_head_json, metrics_json, dataset_json, active, notes, rank)"
        " VALUES (?,?,?,?,?,?,?,?,?,?,1,?,?)",
        (
            payload["version"], payload["created_at"], payload["embedder"], payload["dim"],
            payload["weights"], payload["high"], payload["low"], payload["label_head_json"],
            payload["metrics_json"], payload["dataset_json"], payload["notes"],
            int(payload.get("rank") or 0),
        ),
    )
    return {
        "version": int(payload["version"]),
        "rank": int(payload.get("rank") or 0),
        "high": round(float(payload["high"]), 4),
        "low": round(float(payload["low"]), 4),
        "embedder": payload["embedder"],
    }


def run_evaluation(
    db: Database,
    settings: Settings,
    *,
    frame_stride: int = 3,
    include_baselines: bool = True,
) -> dict:
    started = time.perf_counter()
    scenes = build_scenes()
    embedder = create_embedder(settings)
    eval_dir = Path(settings.data_dir) / "eval"
    eval_dir.mkdir(parents=True, exist_ok=True)
    eval_db = Database(eval_dir / f"atlas_eval_{int(time.time())}.db")
    trained_model = _copy_trained_model(db, eval_db)

    atlas_results: list[dict] = []
    atlas_scene_payloads: list[dict] = []
    atlas_latencies: list[float] = []
    atlas_observations = 0

    engine = MemoryEngine(eval_db, settings, ClassicalDetector(), embedder)
    seed_start = time.perf_counter()
    seed_demo(db=eval_db, settings=settings, engine=engine, overwrite=True, frame_stride=frame_stride)
    seed_wall = time.perf_counter() - seed_start

    processed_frames = 0
    for scene in scenes:
        session = eval_db.query_one("SELECT processed_frames FROM sessions WHERE name = ?", (scene.name,))
        processed_frames += int(session["processed_frames"]) if session else 0
    atlas_per_frame = (seed_wall * 1000.0) / max(1, processed_frames)
    atlas_latencies = [atlas_per_frame] * max(1, processed_frames)

    for scene in scenes:
        records, events = _atlas_records(eval_db, scene.name, scene)
        _assign_gt(records, scene)
        gt_table = baselines.ground_truth_by_frame(scene, stride=max(1, frame_stride))
        detection = metrics.score_detections(records, gt_table)
        identity = metrics.score_identity(detection)
        event_score = metrics.match_events(events, baselines.ground_truth_events(scene))
        atlas_observations += len(records)
        atlas_results.append(
            {
                "scene": scene.name,
                "detection_score": detection,
                "identity": identity,
                "events": event_score,
                "retrieval_recall_at_5": _retrieval_recall(records),
            }
        )

    results = [
        _summarise(
            "atlas_memory", atlas_results, atlas_latencies, atlas_observations,
            embedder.dim, seed_wall,
        )
    ]

    if include_baselines:
        for label, runner in (
            ("naive_keyframe", baselines.run_naive_keyframe),
            ("embedding_retrieval", baselines.run_embedding_retrieval),
        ):
            per_scene = []
            latencies: list[float] = []
            stored = 0
            wall = 0.0
            for scene in scenes:
                scene_start = time.perf_counter()
                payload = runner(scene, embedder, stride=max(1, frame_stride))
                wall += time.perf_counter() - scene_start
                records = payload["records"]
                _assign_gt(records, scene)
                gt_table = baselines.ground_truth_by_frame(scene, stride=max(1, frame_stride))
                detection = metrics.score_detections(records, gt_table)
                per_scene.append(
                    {
                        "scene": scene.name,
                        "detection_score": detection,
                        "identity": metrics.score_identity(detection),
                        "events": metrics.match_events(
                            payload["events"], baselines.ground_truth_events(scene)
                        ),
                        "retrieval_recall_at_5": _retrieval_recall(records),
                    }
                )
                latencies.extend(payload["latencies_ms"])
                stored += len(records)
            results.append(
                _summarise(label, per_scene, latencies, stored, embedder.dim, wall)
            )

    # QA must be scored on the freshly seeded evaluation database. Using the
    # caller's database made the score depend on whatever the user had recorded.
    qa = _qa_accuracy(eval_db)
    duration = time.perf_counter() - started
    results_doc = {
        "dataset": "atlas-synthetic-demo-v1",
        "created_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "frame_stride": frame_stride,
        "frame_size": [FRAME_W, FRAME_H],
        "fps": FPS,
        "embedder": embedder.name,
        "embedding_dim": int(embedder.dim),
        "detector": "classical (CPU background subtraction)",
        "metric_definitions": {
            "detection": "greedy IoU>=0.5 matching per sampled frame",
            "identity": "purity of identity→ground-truth mapping; switches along each track",
            "change_detection": "event match on kind+label within ±5 s",
            "retrieval": "Recall@5 over held-out observation embeddings",
        },
        "trained_identity_model": trained_model,
        "approaches": results,
        "qa": qa,
        "duration_sec": round(duration, 2),
        "limitations": [
            "The demo dataset is synthetic and small (3 sessions, 6 physical objects).",
            "The CPU baseline detector uses a calibrated background plate; moving-camera footage relies on YOLO instead.",
            "QA scoring uses fixed expected facts with a ±6 s timing tolerance.",
        ],
    }
    db.execute(
        "INSERT INTO eval_runs(created_at, name, dataset, config_json, results_json, duration_sec)"
        " VALUES (?,?,?,?,?,?)",
        (
            results_doc["created_at"],
            "ATLAS evaluation",
            results_doc["dataset"],
            json.dumps({"frame_stride": frame_stride, "include_baselines": include_baselines}),
            json.dumps(results_doc),
            duration,
        ),
    )
    return results_doc
