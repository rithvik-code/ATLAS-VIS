"""FastAPI application for ATLAS.

One process serves the JSON API, the evidence images under ``/media`` and (when
built) the dashboard from ``frontend/dist``. Long-running work (demo seeding,
video ingestion, evaluation) runs in worker threads and is polled through
``/api/jobs/{id}`` so the UI never blocks.
"""

from __future__ import annotations

import base64
import json
import logging
import threading
import time
import uuid
from contextlib import asynccontextmanager
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any

from fastapi import FastAPI, HTTPException, Request, Response
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, JSONResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field

from atlas.billing import COOKIE_MAX_AGE, COOKIE_NAME, Billing, BillingUnavailable
from atlas.config import Settings, get_settings
from atlas.db import Database, utc_now
from atlas.detect import create_detector
from atlas.detect.classical import ClassicalDetector
from atlas.embed import create_embedder
from atlas.ingest import live as live_mod
from atlas.ingest import video as video_mod
from atlas.ingest.demo import seed_demo
from atlas.logging_setup import configure_logging
from atlas.memory import store
from atlas.memory.engine import MemoryEngine
from atlas.reasoning.answer import AnswerEngine
from atlas.reasoning.vlm import VisionLanguageAdapter

logger = logging.getLogger(__name__)

PROJECT_ROOT = Path(__file__).resolve().parents[3]


# --------------------------------------------------------------------------
# runtime context
# --------------------------------------------------------------------------
class Runtime:
    def __init__(self, settings: Settings) -> None:
        self.settings = settings
        self.db = Database(settings.database_path)
        self.billing = Billing(settings, self.db)
        self.embedder = create_embedder(settings)
        self.detector = create_detector(settings)
        self.engine = MemoryEngine(self.db, settings, self.detector, self.embedder)
        self.answers = AnswerEngine(self.db, VisionLanguageAdapter(
            settings.vlm_model, enabled=settings.vlm_enabled, device=settings.device
        ))
        self.live = live_mod.LiveSessionManager(self.db, self.engine, settings)
        self.started = time.time()
        self.jobs: dict[str, dict] = {}
        self.jobs_lock = threading.RLock()

    def new_engine(self, classical: bool = False) -> MemoryEngine:
        detector = ClassicalDetector() if classical else self.detector
        return MemoryEngine(self.db, self.settings, detector, self.embedder)


# --------------------------------------------------------------------------
# jobs
# --------------------------------------------------------------------------
def _run_job(runtime: Runtime, job_id: str, label: str, fn) -> None:
    job = runtime.jobs[job_id]
    job.update(status="running", started_at=utc_now())
    try:
        job["result"] = fn()
        job["status"] = "done"
    except Exception as exc:  # pragma: no cover - surfaced to the UI
        logger.exception("Job %s (%s) failed", job_id, label)
        job["status"] = "error"
        job["error"] = f"{type(exc).__name__}: {exc}"
    finally:
        job["finished_at"] = utc_now()
        job["duration_sec"] = round(time.time() - job.get("started_ts", time.time()), 2)


def _submit(runtime: Runtime, kind: str, label: str, fn) -> dict:
    job_id = uuid.uuid4().hex[:12]
    with runtime.jobs_lock:
        runtime.jobs[job_id] = {
            "id": job_id,
            "kind": kind,
            "label": label,
            "status": "queued",
            "queued_at": utc_now(),
            "started_at": None,
            "finished_at": None,
            "started_ts": time.time(),
            "result": None,
            "error": None,
        }
    thread = threading.Thread(
        target=_run_job, args=(runtime, job_id, label, fn), name=f"atlas-{kind}", daemon=True
    )
    thread.start()
    return {"job_id": job_id, "status": "queued", "kind": kind, "label": label}


# --------------------------------------------------------------------------
# request models
# --------------------------------------------------------------------------
class AskRequest(BaseModel):
    question: str = Field(min_length=1, max_length=500)


class DemoRequest(BaseModel):
    overwrite: bool = True


class PathIngest(BaseModel):
    path: str
    name: str | None = None
    max_frames: int | None = None


class MergeRequest(BaseModel):
    winner_id: int
    loser_id: int
    reason: str = "manual merge from dashboard"


class HypothesisResolution(BaseModel):
    action: str  # accept | reject | keep
    reason: str | None = None


class LiveStart(BaseModel):
    name: str | None = None


class LiveFrame(BaseModel):
    image: str  # base64-encoded JPEG (data URL prefix tolerated)


class TrainRequest(BaseModel):
    instances_per_class: int = Field(default=9, ge=3, le=40)
    views_per_instance: int = Field(default=22, ge=6, le=80)
    validation_instances: int = Field(default=3, ge=1, le=12)
    seed: int = 7
    activate: bool = True


class EvalRequest(BaseModel):
    include_baselines: bool = True
    frame_stride: int = 3


class SearchRequest(BaseModel):
    query: str = Field(min_length=1, max_length=300)
    limit: int = Field(default=40, ge=1, le=200)


# --------------------------------------------------------------------------
# serialisation helpers
# --------------------------------------------------------------------------
def _object_payload(obj: dict) -> dict:
    return {
        "id": obj["id"],
        "label": obj["label"],
        "name": obj["canonical_name"],
        "first_seen": obj["first_seen"],
        "last_seen": obj["last_seen"],
        "observations": obj.get("obs_count", obj.get("observation_count", 0)),
        "sessions": obj.get("session_count", 0),
        "identity_confidence": round(float(obj.get("identity_confidence") or 0), 3),
        "status": obj.get("status", "active"),
        "thumbnail": obj.get("thumbnail_path"),
    }


def _observation_payload(row: dict) -> dict:
    return {
        "id": row["id"],
        "object_id": row.get("object_id"),
        "label": row.get("label"),
        "session_id": row.get("session_id"),
        "session": row.get("session_name"),
        "observed_at": row.get("observed_at"),
        "t_sec": row.get("t_sec"),
        "frame_index": row.get("frame_index"),
        "confidence": round(float(row.get("confidence") or 0), 3),
        "identity_confidence": round(float(row.get("identity_confidence") or 0), 3),
        "identity_state": row.get("identity_state"),
        "zone": row.get("zone"),
        "box": [row.get("x1"), row.get("y1"), row.get("x2"), row.get("y2")],
        "image": row.get("evidence_path") or row.get("thumbnail_path"),
    }


def _event_payload(row: dict) -> dict:
    return {
        "id": row["id"],
        "session_id": row.get("session_id"),
        "object_id": row.get("object_id"),
        "object": row.get("object_name") or row.get("object_label"),
        "kind": row.get("kind"),
        "description": row.get("description"),
        "confidence": round(float(row.get("confidence") or 0), 3),
        "occurred_at": row.get("occurred_at"),
        "session": row.get("session_name"),
        "image": row.get("evidence_path"),
    }


def _relation_payload(row: dict) -> dict:
    return {
        "id": row["id"],
        "subject_id": row["subject_object_id"],
        "subject": row.get("subject_name") or row.get("subject_label"),
        "predicate": row["predicate"],
        "target_id": row.get("target_object_id"),
        "target": row.get("target_name") or row.get("target_label"),
        "state": row.get("state"),
        "confidence": round(float(row.get("confidence") or 0), 3),
        "occurrences": row.get("occurrences"),
        "last_seen": row.get("last_seen"),
    }


# --------------------------------------------------------------------------
# app factory
# --------------------------------------------------------------------------
def create_app(settings: Settings | None = None) -> FastAPI:
    settings = settings or get_settings()
    configure_logging(settings.log_level)

    @asynccontextmanager
    async def lifespan(app: FastAPI):
        app.state.runtime = Runtime(settings)
        logger.info(
            "ATLAS API ready (detector=%s, embedder=%s, db=%s)",
            getattr(app.state.runtime.detector, "name", "?"),
            app.state.runtime.embedder.name,
            settings.database_path,
        )
        yield

    app = FastAPI(title="ATLAS", version="1.0.0", lifespan=lifespan)
    app.add_middleware(
        CORSMiddleware,
        allow_origins=list(settings.cors_origins),
        allow_credentials=False,
        allow_methods=["*"],
        allow_headers=["*"],
    )

    def runtime(request: Request) -> Runtime:
        return request.app.state.runtime

    # -- paid access gate ------------------------------------------------
    # Only the memory routes are gated: the dashboard bundle and the paywall
    # itself must load, otherwise a locked-out browser would see nothing.
    @app.middleware("http")
    async def paywall_gate(request: Request, call_next):
        rt = getattr(request.app.state, "runtime", None)
        billing = getattr(rt, "billing", None)
        if billing is None or not billing.enabled or request.method == "OPTIONS":
            return await call_next(request)
        path = request.url.path
        if path == "/api/health" or path.startswith("/api/billing/"):
            return await call_next(request)
        if path.startswith("/api/") or path.startswith("/media/"):
            if not billing.has_access(request):
                return JSONResponse(
                    {"detail": "active subscription required", "paywall": True},
                    status_code=402,
                )
        return await call_next(request)

    def origin(request: Request, settings: Settings) -> str:
        if settings.public_url:
            return settings.public_url
        return str(request.base_url).rstrip("/")

    def grant_cookie(response: Response, billing: Billing, email: str) -> None:
        response.set_cookie(
            COOKIE_NAME,
            billing.issue(email),
            max_age=COOKIE_MAX_AGE,
            httponly=True,
            samesite="lax",
            secure=billing.secure_cookie,
            path="/",
        )

    # -- health / status ------------------------------------------------
    @app.get("/api/health")
    def health(request: Request) -> dict:
        rt = runtime(request)
        return {
            "status": "ok",
            "uptime_sec": round(time.time() - rt.started, 1),
            "detector": getattr(rt.detector, "name", "unknown"),
            "embedder": rt.embedder.name,
            "vector_backend": rt.engine.index.backend,
        }

    # -- billing --------------------------------------------------------
    @app.get("/api/billing/config")
    def billing_config(request: Request) -> dict:
        rt = runtime(request)
        return rt.billing.public_config(origin(request, rt.settings))

    @app.get("/api/billing/status")
    def billing_status(request: Request) -> dict:
        return runtime(request).billing.status(request)

    @app.post("/api/billing/checkout")
    def billing_checkout(request: Request) -> dict:
        rt = runtime(request)
        try:
            return {"url": rt.billing.checkout_url(origin(request, rt.settings))}
        except BillingUnavailable as exc:
            raise HTTPException(status_code=503, detail=str(exc)) from exc
        except Exception as exc:  # stripe.error.* and transport failures
            logger.warning("Stripe checkout failed: %s", exc)
            raise HTTPException(
                status_code=502, detail=f"Stripe rejected the checkout: {exc}"
            ) from exc

    @app.get("/api/billing/session")
    def billing_session(request: Request, session_id: str, response: Response) -> dict:
        rt = runtime(request)
        try:
            email = rt.billing.complete_checkout(session_id)
        except BillingUnavailable as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc
        except Exception as exc:
            logger.warning("Stripe session verification failed: %s", exc)
            raise HTTPException(
                status_code=502, detail=f"could not verify this checkout: {exc}"
            ) from exc
        grant_cookie(response, rt.billing, email)
        return rt.billing.status_from_email(email)

    @app.post("/api/billing/webhook")
    async def billing_webhook(request: Request) -> dict:
        rt = runtime(request)
        payload = await request.body()
        try:
            return rt.billing.handle_webhook(payload, request.headers.get("stripe-signature"))
        except BillingUnavailable as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc

    @app.post("/api/billing/logout")
    def billing_logout(response: Response) -> dict:
        response.delete_cookie(COOKIE_NAME, path="/")
        return {"signed_out": True}

    @app.get("/api/status")
    def status(request: Request) -> dict:
        rt = runtime(request)
        stats = store.overview_stats(rt.db)
        from atlas.train.runtime import active_metric

        metric = active_metric(rt.db)
        return {
            "stats": stats,
            "detector": getattr(rt.detector, "name", "unknown"),
            "embedder": rt.embedder.name,
            "embedding_dim": rt.embedder.dim,
            "vector_backend": rt.engine.index.backend,
            "trained_identity_model": metric.summary() if metric is not None else None,
            "vlm": rt.answers.vlm.status() if rt.answers.vlm else None,
            "live_sessions": rt.live.active(),
            "capabilities": {
                "detection": True,
                "tracking": True,
                "reid": True,
                "retrieval": True,
                "change_detection": True,
                "spatial_relations": True,
                "question_answering": "rule-based, evidence-backed",
                "learned_identity_metric": metric is not None,
                "object_enrollment": True,
                "scene_understanding": True,
                "anomaly_detection": True,
                "monocular_layout_reconstruction": True,
                "explainable_identity": True,
                "open_vocabulary_text_search": False,
                "vlm_captioning": bool(rt.answers.vlm and rt.answers.vlm.available),
                "gpu_required": False,
            },
            "started_at": datetime.fromtimestamp(rt.started, tz=timezone.utc).isoformat(timespec="seconds"),
        }

    # -- sessions -------------------------------------------------------
    @app.get("/api/sessions")
    def sessions(request: Request, limit: int = 50) -> dict:
        rt = runtime(request)
        return {"sessions": store.list_sessions(rt.db, limit=limit)}

    @app.get("/api/sessions/{session_id}")
    def session_detail(request: Request, session_id: int) -> dict:
        rt = runtime(request)
        session = store.get_session(rt.db, session_id)
        if session is None:
            raise HTTPException(status_code=404, detail="session not found")
        observations = rt.db.query(
            "SELECT o.*, s.name AS session_name FROM observations o JOIN sessions s ON s.id = o.session_id"
            " WHERE o.session_id = ? ORDER BY o.frame_index LIMIT 500",
            (session_id,),
        )
        events = store.list_events(rt.db, limit=200, session_id=session_id)
        return {
            "session": session,
            "observations": [_observation_payload(dict(r)) for r in observations],
            "events": [_event_payload(e) for e in events],
        }

    # -- ingestion ------------------------------------------------------
    @app.post("/api/ingest/demo")
    def ingest_demo(request: Request, body: DemoRequest | None = None) -> dict:
        rt = runtime(request)
        overwrite = True if body is None else body.overwrite

        def work() -> dict:
            engine = rt.new_engine(classical=True)
            result = seed_demo(db=rt.db, settings=rt.settings, engine=engine, overwrite=overwrite)
            rt.engine.index._count = -1
            return {"sessions": result, "stats": store.overview_stats(rt.db)}

        return _submit(rt, "demo", "Seed synthetic demo sessions", work)

    @app.post("/api/ingest/path")
    def ingest_path(request: Request, body: PathIngest) -> dict:
        rt = runtime(request)
        path = Path(body.path)
        if not path.exists():
            raise HTTPException(status_code=400, detail=f"path not found: {path}")
        suffix = path.suffix.lower()
        if suffix in {".jpg", ".jpeg", ".png", ".bmp", ".webp"}:
            fn = lambda: video_mod.ingest_image(  # noqa: E731
                db=rt.db, engine=rt.engine, settings=rt.settings, path=path, name=body.name
            )
        else:
            fn = lambda: video_mod.ingest_video(  # noqa: E731
                db=rt.db, engine=rt.engine, settings=rt.settings, path=path,
                name=body.name, max_frames=body.max_frames,
            )
        return _submit(rt, "ingest", f"Ingest {path.name}", fn)

    @app.post("/api/ingest/upload")
    async def ingest_upload(request: Request) -> dict:
        rt = runtime(request)
        form = await request.form()
        upload = form.get("file")
        if upload is None:
            raise HTTPException(status_code=400, detail="multipart field 'file' is required")
        name = str(form.get("name") or getattr(upload, "filename", "upload"))
        suffix = Path(getattr(upload, "filename", "upload")).suffix or ".mp4"
        target = rt.settings.uploads_dir / f"{uuid.uuid4().hex[:10]}{suffix}"
        target.write_bytes(await upload.read())
        is_image = suffix.lower() in {".jpg", ".jpeg", ".png", ".bmp", ".webp"}
        if is_image:
            fn = lambda: video_mod.ingest_image(  # noqa: E731
                db=rt.db, engine=rt.engine, settings=rt.settings, path=target, name=name
            )
        else:
            fn = lambda: video_mod.ingest_video(  # noqa: E731
                db=rt.db, engine=rt.engine, settings=rt.settings, path=target, name=name
            )
        return _submit(rt, "ingest", f"Ingest {name}", fn)

    @app.get("/api/jobs")
    def jobs(request: Request) -> dict:
        rt = runtime(request)
        with rt.jobs_lock:
            ordered = sorted(rt.jobs.values(), key=lambda j: j["started_ts"], reverse=True)
            return {"jobs": [{k: v for k, v in job.items() if k != "started_ts"} for job in ordered[:25]]}

    @app.get("/api/jobs/{job_id}")
    def job_detail(request: Request, job_id: str) -> dict:
        rt = runtime(request)
        with rt.jobs_lock:
            job = rt.jobs.get(job_id)
            if job is None:
                raise HTTPException(status_code=404, detail="job not found")
            return {k: v for k, v in job.items() if k != "started_ts"}

    # -- live observation ----------------------------------------------
    @app.post("/api/live/start")
    def live_start(request: Request, body: LiveStart | None = None) -> dict:
        rt = runtime(request)
        return rt.live.start(body.name if body else None)

    @app.post("/api/live/frame")
    def live_frame(request: Request, body: LiveFrame) -> dict:
        rt = runtime(request)
        payload = body.image.split(",", 1)[-1]
        try:
            raw = base64.b64decode(payload)
        except Exception as exc:
            raise HTTPException(status_code=400, detail=f"invalid base64 image: {exc}") from exc
        try:
            return rt.live.process_jpeg(int(request.query_params.get("session_id", 0)), raw)
        except KeyError as exc:
            raise HTTPException(status_code=404, detail=str(exc)) from exc
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc
        except HTTPException:
            raise
        except Exception as exc:
            # A bare 500 hides the cause from the person watching the camera; the
            # detector/tracker failure is the only useful thing in the response.
            logger.exception("Live frame processing failed")
            raise HTTPException(
                status_code=500, detail=f"frame processing failed: {type(exc).__name__}: {exc}"
            ) from exc

    @app.post("/api/live/stop")
    def live_stop(request: Request, session_id: int) -> dict:
        rt = runtime(request)
        try:
            return rt.live.stop(session_id)
        except KeyError as exc:
            raise HTTPException(status_code=404, detail=str(exc)) from exc

    @app.get("/api/live")
    def live_list(request: Request) -> dict:
        return {"sessions": runtime(request).live.active()}

    # -- objects / observations ----------------------------------------
    @app.get("/api/objects")
    def objects(request: Request, search: str | None = None, limit: int = 200) -> dict:
        rt = runtime(request)
        rows = store.list_objects(rt.db, search=search, limit=limit)
        return {"objects": [_object_payload(o) for o in rows]}

    @app.get("/api/objects/{object_id}")
    def object_detail(request: Request, object_id: int) -> dict:
        rt = runtime(request)
        obj = store.get_object(rt.db, object_id)
        if obj is None:
            raise HTTPException(status_code=404, detail="object not found")
        observations = store.list_object_observations(rt.db, object_id, limit=200)
        relations = [
            r for r in store.list_relations(rt.db, limit=500)
            if r["subject_object_id"] == object_id or r["target_object_id"] == object_id
        ]
        events = store.list_events(rt.db, limit=100, object_id=object_id)
        payload = _object_payload({**obj, "obs_count": len(observations)})
        payload["meta"] = json.loads(obj["meta_json"]) if obj.get("meta_json") else None
        return {
            "object": payload,
            "observations": [_observation_payload(o) for o in observations],
            "relations": [_relation_payload(r) for r in relations],
            "events": [_event_payload(e) for e in events],
        }

    @app.get("/api/observations/{observation_id}")
    def observation_detail(request: Request, observation_id: int) -> dict:
        rt = runtime(request)
        row = store.get_observation(rt.db, observation_id)
        if row is None:
            raise HTTPException(status_code=404, detail="observation not found")
        session = store.get_session(rt.db, row["session_id"])
        row["session_name"] = session["name"] if session else None
        return {"observation": _observation_payload(row)}

    # -- timeline / spatial / graph ------------------------------------
    @app.get("/api/timeline")
    def timeline(request: Request, days: int = 7) -> dict:
        rt = runtime(request)
        since = (datetime.now(timezone.utc) - timedelta(days=days)).isoformat(timespec="seconds")
        events = store.list_events(rt.db, limit=400, since=since)
        by_day: dict[str, dict] = {}
        for event in events:
            day = (event.get("occurred_at") or "")[:10]
            bucket = by_day.setdefault(day, {"date": day, "events": 0, "appear": 0,
                                             "disappear": 0, "move": 0, "other": 0})
            bucket["events"] += 1
            kind = event.get("kind") or "other"
            bucket[kind if kind in {"appear", "disappear", "move"} else "other"] += 1
        observations = rt.db.query(
            "SELECT substr(observed_at, 1, 10) AS day, COUNT(*) AS n,"
            " COUNT(DISTINCT object_id) AS objects FROM observations"
            " WHERE datetime(observed_at) >= datetime(?) GROUP BY day ORDER BY day",
            (since,),
        )
        return {
            "events": [_event_payload(e) for e in events],
            "days": sorted(by_day.values(), key=lambda d: d["date"]),
            "observations": [dict(r) for r in observations],
        }

    @app.get("/api/spatial")
    def spatial(request: Request) -> dict:
        rt = runtime(request)
        relations = store.list_relations(rt.db, limit=300)
        objects = {}
        for row in store.list_objects(rt.db, limit=300):
            payload = _object_payload(row)
            latest = store.list_object_observations(rt.db, row["id"], limit=1)
            if latest:
                payload["zone"] = latest[0].get("zone")
                payload["box"] = [
                    latest[0].get("x1"), latest[0].get("y1"),
                    latest[0].get("x2"), latest[0].get("y2"),
                ]
                payload["observed_at"] = latest[0].get("observed_at")
            objects[row["id"]] = payload
        return {
            "relations": [_relation_payload(r) for r in relations],
            "objects": list(objects.values()),
            "verified": sum(1 for r in relations if r["state"] == "verified"),
            "estimated": sum(1 for r in relations if r["state"] != "verified"),
        }

    @app.get("/api/graph")
    def graph(request: Request) -> dict:
        """Memory network for the 3D view: real objects, relations, hypotheses."""
        rt = runtime(request)
        objects = store.list_objects(rt.db, limit=300)
        nodes = []
        for obj in objects:
            observations = int(obj.get("obs_count") or 0)
            recent = store.list_object_observations(rt.db, obj["id"], limit=1)
            nodes.append(
                {
                    "id": f"o{obj['id']}",
                    "object_id": obj["id"],
                    "label": obj["label"],
                    "name": obj["canonical_name"],
                    "observations": observations,
                    "sessions": obj.get("session_count") or 0,
                    "confidence": round(float(obj["identity_confidence"] or 0), 3),
                    "zone": recent[0].get("zone") if recent else None,
                    "last_seen": obj["last_seen"],
                }
            )
        links = []
        for rel in store.list_relations(rt.db, limit=400):
            links.append(
                {
                    "source": f"o{rel['subject_object_id']}",
                    "target": f"o{rel['target_object_id']}",
                    "kind": "relation",
                    "predicate": rel["predicate"],
                    "state": rel["state"],
                    "confidence": round(float(rel["confidence"]), 3),
                }
            )
        for hyp in store.list_hypotheses(rt.db, state="open", limit=50):
            row = rt.db.query_one(
                "SELECT object_id FROM observations WHERE id = ?", (hyp["observation_id"],)
            )
            if row is None or row["object_id"] is None:
                continue
            links.append(
                {
                    "source": f"o{row['object_id']}",
                    "target": f"o{hyp['candidate_object_id']}",
                    "kind": "hypothesis",
                    "predicate": "possibly same as",
                    "state": "hypothesis",
                    "confidence": round(float(hyp["score"]), 3),
                }
            )
        return {"nodes": nodes, "links": links}

    # -- intelligence (computed, never canned) -------------------------
    @app.get("/api/intelligence")
    def intelligence(request: Request) -> dict:
        from atlas.intel.analytics import scene_report

        return scene_report(runtime(request).db)

    @app.get("/api/intelligence/layout")
    def intelligence_layout(request: Request, session_id: int | None = None) -> dict:
        from atlas.intel.analytics import reconstruct_layout

        return reconstruct_layout(runtime(request).db, session_id=session_id)

    @app.get("/api/objects/{object_id}/explain")
    def object_explain(request: Request, object_id: int) -> dict:
        from atlas.intel.analytics import explain_object

        payload = explain_object(runtime(request).db, object_id)
        if payload is None:
            raise HTTPException(status_code=404, detail="object not found")
        return payload

    @app.post("/api/search")
    def search(request: Request, body: SearchRequest) -> dict:
        from atlas.intel.analytics import visual_search

        return visual_search(runtime(request).db, body.query, limit=body.limit)

    # -- reasoning ------------------------------------------------------
    @app.post("/api/ask")
    def ask(request: Request, body: AskRequest) -> dict:
        return runtime(request).answers.answer(body.question)

    @app.get("/api/hypotheses")
    def hypotheses(request: Request, state: str | None = "open") -> dict:
        rt = runtime(request)
        rows = store.list_hypotheses(rt.db, state=state, limit=100)
        return {"hypotheses": [{k: v for k, v in dict(r).items()} for r in rows]}

    @app.post("/api/hypotheses/{hypothesis_id}/resolve")
    def resolve_hypothesis(request: Request, hypothesis_id: int, body: HypothesisResolution) -> dict:
        rt = runtime(request)
        row = rt.db.query_one("SELECT * FROM identity_hypotheses WHERE id = ?", (hypothesis_id,))
        if row is None:
            raise HTTPException(status_code=404, detail="hypothesis not found")
        action = body.action.lower()
        if action not in {"accept", "reject", "keep"}:
            raise HTTPException(status_code=400, detail="action must be accept, reject or keep")
        if action == "keep":
            return {"hypothesis_id": hypothesis_id, "state": "open", "merged": False}
        state = "accepted" if action == "accept" else "rejected"
        rt.db.execute(
            "UPDATE identity_hypotheses SET state = ?, resolved_at = ?, resolution = ? WHERE id = ?",
            (state, utc_now(), body.reason or f"manual {action}", hypothesis_id),
        )
        rt.db.audit(
            "hypothesis", hypothesis_id, f"hypothesis_{state}",
            before={"score": row["score"]}, after={"resolution": body.reason}, reason=body.reason,
        )
        merged = False
        if action == "accept":
            observation = rt.db.query_one(
                "SELECT object_id FROM observations WHERE id = ?", (row["observation_id"],)
            )
            if observation is not None and observation["object_id"] is not None:
                try:
                    rt.engine.identity.merge(
                        int(row["candidate_object_id"]), int(observation["object_id"]),
                        body.reason or "accepted identity hypothesis",
                    )
                    merged = True
                except ValueError as exc:
                    raise HTTPException(status_code=400, detail=str(exc)) from exc
        return {"hypothesis_id": hypothesis_id, "state": state, "merged": merged}

    @app.post("/api/merge")
    def merge_objects(request: Request, body: MergeRequest) -> dict:
        rt = runtime(request)
        try:
            result = rt.engine.identity.merge(body.winner_id, body.loser_id, body.reason)
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc
        rt.engine.index._count = -1
        return result

    @app.get("/api/audit")
    def audit(request: Request, limit: int = 100) -> dict:
        rt = runtime(request)
        rows = rt.db.query("SELECT * FROM audit_log ORDER BY id DESC LIMIT ?", (limit,))
        return {"audit": [dict(r) for r in rows]}

    # -- evaluation -----------------------------------------------------
    @app.post("/api/eval/run")
    def eval_run(request: Request, body: EvalRequest | None = None) -> dict:
        rt = runtime(request)
        body = body or EvalRequest()

        def work() -> dict:
            from atlas.evaluation.harness import run_evaluation

            return run_evaluation(
                rt.db, rt.settings, frame_stride=body.frame_stride,
                include_baselines=body.include_baselines,
            )

        return _submit(rt, "evaluation", "Run research evaluation", work)

    @app.get("/api/eval/runs")
    def eval_runs(request: Request, limit: int = 20) -> dict:
        rt = runtime(request)
        rows = rt.db.query(
            "SELECT id, created_at, name, dataset, duration_sec, config_json, results_json"
            " FROM eval_runs ORDER BY id DESC LIMIT ?", (limit,)
        )
        return {
            "runs": [
                {
                    "id": r["id"],
                    "created_at": r["created_at"],
                    "name": r["name"],
                    "dataset": r["dataset"],
                    "duration_sec": r["duration_sec"],
                    "config": json.loads(r["config_json"]) if r["config_json"] else None,
                    "results": json.loads(r["results_json"]) if r["results_json"] else None,
                }
                for r in rows
            ]
        }

    # -- training -------------------------------------------------------
    @app.get("/api/training")
    def training(request: Request) -> dict:
        rt = runtime(request)
        from atlas.train.pipeline import training_status

        return training_status(rt.db)

    @app.post("/api/train")
    def train(request: Request, body: TrainRequest | None = None) -> dict:
        rt = runtime(request)
        body = body or TrainRequest()

        def work() -> dict:
            from atlas.train.pipeline import train_identity_model

            return train_identity_model(
                rt.db,
                rt.settings,
                instances_per_class=body.instances_per_class,
                views_per_instance=body.views_per_instance,
                validation_instances=body.validation_instances,
                seed=body.seed,
                activate=body.activate,
            )

        return _submit(rt, "training", "Train identity model", work)

    @app.post("/api/enroll")
    async def enroll(request: Request) -> dict:
        rt = runtime(request)
        form = await request.form()
        name = str(form.get("name") or "").strip()
        if not name:
            raise HTTPException(status_code=400, detail="form field 'name' is required")
        label = form.get("label")
        uploads = list(form.getlist("files"))
        single = form.get("file")
        if single is not None and not uploads:
            uploads = [single]
        if not uploads:
            raise HTTPException(status_code=400, detail="supply at least one image")
        paths: list[Path] = []
        for upload in uploads:
            filename = getattr(upload, "filename", "image.jpg") or "image.jpg"
            suffix = Path(filename).suffix.lower() or ".jpg"
            target = rt.settings.uploads_dir / f"enroll_{uuid.uuid4().hex[:10]}{suffix}"
            target.write_bytes(await upload.read())
            paths.append(target)

        def work() -> dict:
            from atlas.train.enroll import enroll_object

            result = enroll_object(
                rt.db,
                rt.settings,
                name=name,
                images=paths,
                label=str(label) if label else None,
                detector=rt.detector,
                embedder=rt.embedder,
            )
            return result.as_dict()

        return _submit(rt, "enroll", f"Enroll {name}", work)

    @app.delete("/api/enrolled/{object_id}")
    def delete_enrolled(request: Request, object_id: int) -> dict:
        rt = runtime(request)
        from atlas.train import registry

        if not registry.delete_enrollment(rt.db, object_id):
            raise HTTPException(status_code=404, detail="object is not enrolled")
        rt.db.audit("object", object_id, "enrollment_removed", reason="removed from dashboard")
        # An enrollment that never saw the object could otherwise leave an empty
        # object row behind in memory. Anything with evidence is kept.
        seen = rt.db.scalar(
            "SELECT COUNT(*) FROM observations WHERE object_id = ?", (object_id,), default=0
        )
        if int(seen) == 0:
            rt.db.execute("DELETE FROM objects WHERE id = ?", (object_id,))
        return {"removed": True, "object_id": object_id, "object_kept": int(seen) > 0}

    # -- static evidence + dashboard ------------------------------------
    media_root = Path(settings.data_dir)
    media_root.mkdir(parents=True, exist_ok=True)
    app.mount("/media", StaticFiles(directory=str(media_root)), name="media")

    dist = PROJECT_ROOT / "frontend" / "dist"
    if dist.exists():
        app.mount("/assets", StaticFiles(directory=str(dist / "assets")), name="assets")

        # The HTML shell must always be revalidated: its hashed asset names change
        # on every build, and a cached shell keeps a browser running the previous
        # bundle after a redeploy (old bug reports against new code).
        shell_headers = {"Cache-Control": "no-cache, must-revalidate"}

        @app.get("/")
        def index() -> FileResponse:
            return FileResponse(str(dist / "index.html"), headers=shell_headers)

        @app.get("/{path:path}")
        def spa_fallback(path: str) -> Any:
            candidate = dist / path
            if candidate.is_file():
                headers = shell_headers if candidate.name == "index.html" else None
                return FileResponse(str(candidate), headers=headers)
            return FileResponse(str(dist / "index.html"), headers=shell_headers)
    else:
        @app.get("/")
        def root() -> JSONResponse:
            return JSONResponse(
                {
                    "name": "ATLAS",
                    "status": "api-only",
                    "hint": "Build the dashboard with `bun run build` in frontend/, or run its dev server on :5173.",
                    "docs": "/docs",
                }
            )

    return app


app = create_app()
