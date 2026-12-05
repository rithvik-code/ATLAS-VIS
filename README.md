# ATLAS — Persistent, Uncertainty-Aware Visual Memory

ATLAS watches a space, remembers what it saw, and answers questions **only from stored
evidence**. It runs locally on a laptop CPU with no cloud APIs, no API keys and no GPU.

The system is built around one idea: a visual memory is only useful if it knows *what it
does not know*. Identity matches that are neither strong enough to merge nor weak enough to
dismiss become explicit hypotheses with an audit trail — never silent merges, never invented
answers.

![status](https://img.shields.io/badge/runs-CPU%20only-22d3ee) ![status](https://img.shields.io/badge/local--first-yes-a855f7)

---

## What actually works

| Capability | Status | Notes |
| --- | --- | --- |
| Object detection | ✅ | YOLOv8n when installed; built-in CPU background-subtraction baseline otherwise |
| Multi-object tracking | ✅ | Two-stage IoU + appearance association (ByteTrack-inspired) |
| Persistent identity | ✅ | Thresholds, hypotheses, audited merges, spatio-temporal continuity |
| Evidence storage | ✅ | JPEG crops + bounding boxes + confidence for every retained observation |
| Change detection | ✅ | Object-level, camera-shift compensated, time hysteresis, move cooldown |
| Spatial relations | ✅ | left/right/above/below/near/on/under, `verified` vs `estimated` |
| Retrieval | ✅ | FAISS when available, NumPy fallback; rebuilt from SQLite |
| Question answering | ✅ | Rule-based intents over stored rows, with cited evidence; refuses when unsupported |
| Adaptive compression | ✅ | Keeps first, last, best and largest-displacement observations per object |
| Live webcam sessions | ✅ | Browser frames → same pipeline → persistent memory |
| Evaluation harness | ✅ | 3 approaches over the same frames, measured on this machine |
| CLIP embeddings | ⚙️ optional | `ATLAS_EMBEDDER=clip` + weights; otherwise a handcrafted descriptor |
| VLM captioning | 🧪 experimental | Disabled by default; reported as unavailable, never faked |
| Open-vocabulary text search | ❌ | Text search matches labels + measured colour attributes only |

## Quickstart (Windows PowerShell)

```powershell
# 1. Install dependencies (the global Python already had most of them)
cd backend
python -m pip install -r requirements.txt

# 2. Build the offline demo memory (~2 minutes on CPU; real detections, no fixtures)
python -m atlas.cli seed-demo

# 3. Start the API + dashboard
cd ..
python backend/run.py
# -> http://127.0.0.1:8010
```

`setup.ps1` automates the above and `start.ps1` starts the server afterwards.

### Development mode (hot reload)

```powershell
# terminal 1 — API
cd backend
python -m atlas.cli serve --reload

# terminal 2 — dashboard
cd frontend
bun install
bun run dev          # http://127.0.0.1:5175, proxies /api and /media to :8010
```

### Evaluation

```powershell
cd backend
python -m atlas.cli eval --stride 4
```

Results are stored in the `eval_runs` table and rendered in **Research Lab**.

### Training the identity model

```powershell
cd backend
python -m atlas.cli train           # ~20 s on CPU: fit, select, calibrate, activate
python -m atlas.cli models          # active model, metrics, enrolled objects
```

Training fits a regularized LDA projection over labelled object views, selects it against
five candidate metrics on a held-out split, calibrates the accept/hypothesis thresholds
out-of-fold under a false-merge budget, and fits a closed-set label head. Every reported
number is measured on objects that were never fitted. The same action is available in
**Research Lab → Learned identity model**.

### Teaching ATLAS your own objects

```powershell
python -m atlas.cli enroll --name "my mug" --label cup --images photos\mug\
```

or use the upload form in **Research Lab**. ATLAS crops the object out of each photo, builds a
multi-view prototype bank, sets its accept threshold above everything else in memory, and from
then on recognises that object by the name you gave it — across labels and across sessions.
`--images` accepts files or a directory of 2–6 photos from different angles.

## The dashboard

Eight sections, all driven by real API data — no placeholder charts:

1. **Overview** — system status, memory statistics, event composition, live 3D memory network.
2. **Live Observation** — webcam capture, per-frame boxes, change feed, persisted session.
   Fullscreen mode (button, `F`, or double-click the video) fills the viewport for recording.
3. **Intelligence** — scene composition, identity health, anomaly watchlist, multi-session
   memory, an estimated monocular layout canvas, explainable identity decisions and natural
   language evidence search. All computed from the observations in SQLite.
4. **Visual Memory** — object grid, evidence trail, relations, identity hypotheses with accept/reject.
5. **Timeline** — object-level change events grouped by day, with the evidence frame.
6. **Spatial Map** — last known layout, verified vs estimated relations.
7. **Ask ATLAS** — grounded answers with confidence, caveats and the evidence they cite.
8. **Research Lab** — learned identity model (train, held-out metrics, candidate comparison),
   object enrollment, measured comparison of three approaches, QA checks, dataset licences.

Section changes fly through a canvas-rendered corridor (`<canvas>` 2D: projected particles,
hex portal, horizon grid) and the route swaps while the overlay is opaque. `1–8` and
`← / →` navigate from the keyboard. Three performance modes (**Cinematic / Balanced /
Efficient**) control 3D density and particles; `prefers-reduced-motion`, missing WebGL or
Efficient mode skip the transition and the 3D network falls back to SVG.

### What the Intelligence section computes

| Panel | Source of truth | Method |
| --- | --- | --- |
| Scene composition | `objects` × `observations` | grouped counts and mean detector confidence |
| Identity health | `observations.identity_state` | share of confirmed / hypothesis / tentative evidence |
| Anomaly watchlist | observations, relations | fragmentation, duplicate boxes (IoU ≥ 0.6), confidence outliers (median + MAD), unresolved and stale identities |
| Multi-session memory | `objects.session_count` | identities observed in more than one session |
| Estimated layout | latest box per identity | pinhole ground-plane inverse: box bottom gives depth, offset scales with depth |
| Explanation | observations, hypotheses, enrollment | the signals actually stored — no invented per-signal weights |
| Evidence search | observations | parsed label / zone / time / state filters plus a name substring fallback |

These are read-only derivations: nothing is written back and no panel fabricates a value when
the memory is empty. The layout is a monocular estimate, explicitly not metric 3D, and the
activity projection is a seasonal-naive baseline rather than a trained forecaster.

## How it works

```
frame ──► detector ──► tracker ──► identity resolver ──► evidence writer
                                        │                      │
                                        ├── confirmed          ├── SQLite (source of truth)
                                        ├── hypothesis ────────┤
                                        └── tentative          └── FAISS / NumPy index

objects + boxes ──► scene tracker (camera shift, hysteresis) ──► change events
objects + boxes ──► relation builder ─────────────────────────► spatial graph
SQLite ──► query parser ──► intent handler ──► answer + cited evidence
```

Details: [ARCHITECTURE.md](ARCHITECTURE.md) · research context: [RESEARCH.md](RESEARCH.md) ·
measured results: [EXPERIMENTS.md](EXPERIMENTS.md) · plan: [ROADMAP.md](ROADMAP.md).

## Identity policy

| Similarity | Outcome |
| --- | --- |
| ≥ `high` | Confirmed match to the existing object |
| `low` … `high` | **New object** + open hypothesis + audit record. Never merged automatically |
| < `low` | New tentative object |

With no trained model the thresholds are the hand-set `ATLAS_REID_HIGH` / `ATLAS_REID_LOW`
(0.90 / 0.74). After `atlas.cli train` they are the calibrated ones stored with the active
model, applied in the learned projection space. They are per-model, not global: the model
currently active on this machine (v5, `lda_16`, fitted on 9,000 views) uses
0.9587 / 0.9463, and `/api/status` always reports the values actually in use. Tighter
thresholds trade recall for fewer false merges — check the held-out table in the Research Lab
before assuming a new model is better end-to-end.
Enrolled objects carry their own threshold, measured against everything already in memory.

A short-horizon track that dies and restarts within 6 s and 0.20 normalised distance of a
recent observation of the same class reuses that identity (spatio-temporal continuity), which
prevents small objects from fragmenting when a detection is briefly missed.

Merging is always explicit (dashboard action or API call), moves every observation, blends
prototypes, and writes an `identity_merge` audit row and event.

## Memory compression

Adaptive, per object per session (budget `ATLAS_MAX_OBS_PER_OBJECT_SESSION`, default 40):
first sighting, last sighting, highest-confidence sighting and the largest positional jumps
survive; redundant frames and their JPEGs are pruned. The audit log records how many were
pruned.

## Where data is stored

Everything ATLAS writes lives under one directory, `data/` inside the project
(`C:\Users\<you>\Documents\CompVis\data` here). Nothing is sent anywhere; there is no
account and no cloud dependency.

| Path | What it holds | Grows with |
| --- | --- | --- |
| `data/atlas.db` (+ `-wal`, `-shm`) | sessions, objects, observations, embeddings, events, relations, models, audit | every processed frame |
| `data/evidence/session_NNNN/*.jpg` | the actual crop for each observation and scene change | evidence kept, ~8–25 KB per JPEG |
| `data/uploads/` | copies of files you uploaded for ingestion | each upload |
| `data/eval/` | one throwaway SQLite database per evaluation run | each `eval` |
| `data/models/` | reserved for model files (trained weights live in SQLite) | usually empty |

Outside `data/`, the repository also holds `yolov8n.pt` (6.5 MB, the YOLO weights) and
`frontend/node_modules` (~220 MB, build tooling) — development files, not memory.

Check the real numbers at any time:

```powershell
cd backend
python -m atlas.cli storage      # per-area sizes, per-session evidence, row counts
```

### Reclaiming space

Cleanup is explicit and dry-runs by default. Nothing is deleted unless `--yes` is passed.

```powershell
python -m atlas.cli purge --eval --uploads                      # preview scratch cleanup
python -m atlas.cli purge --eval --uploads --yes                # delete eval DBs + uploads
python -m atlas.cli purge --sessions-older-than 7               # preview forgetting old sessions
python -m atlas.cli purge --sessions-older-than 7 --yes --vacuum  # apply, then compact SQLite
python -m atlas.cli purge --session 21 27 --yes                 # forget specific sessions
python -m atlas.cli purge --all-sessions --yes --vacuum         # forget everything recorded
```

Purging a session deletes its observations, events and evidence folder through the schema's
cascades, then removes identities left with no evidence at all. **Enrolled objects are kept**
because you taught those deliberately. Trained identity models live in `identity_models` and
survive any purge, so re-observing an object reuses the same calibrated matcher.

What cannot be recovered: deleted evidence, observations and events. Re-ingesting the footage
rebuilds them, but object/identity IDs will be new. Back up `data/` before a destructive purge
if the memory matters.

### Keeping it out of OneDrive

This project sits inside OneDrive, so every evidence JPEG also syncs to the cloud. To keep
recordings local only, point the data directory somewhere outside OneDrive before starting the
API:

```powershell
$env:ATLAS_DATA_DIR = "C:\atlas-data"
python backend/run.py --port 8010
```

Use the same variable for every command (`storage`, `purge`, `serve`) so they all read the same
database. There is no automatic delete-on-close: persistence is what makes identity, timeline
and QA work, so retention stays an explicit decision.

## Running it on the web

ATLAS is a Python server, so hosting it means a Docker host, not a static one. The
repository ships a `Dockerfile` (bun builds the dashboard, Python serves API + UI)
and a `render.yaml` blueprint for Render's free instance type.

```bash
docker build -t atlas .
docker run --rm -p 8010:8010 -v "$PWD/data:/data" atlas   # http://127.0.0.1:8010
```

The image is CPU-only and leaves out torch/ultralytics so it fits in 512 MB, but
detection is still real: YOLOv8n exported to ONNX (`models/yolov8n.onnx`) runs
through onnxruntime and labels actual classes (`person`, `cup`, `sink`, ...). The
classical baseline is only the last-resort fallback when those weights are
missing. **Render's free disk is
ephemeral** — memory is lost whenever the service redeploys, restarts or sleeps.
For a free host that keeps the memory, use an Oracle Cloud Always Free VM with a
block volume at `/data`. Hosting trade-offs, exact steps, and the reason ATLAS
must not be exposed publicly without auth are in [DEPLOY.md](DEPLOY.md).

### Charging for access (optional)

A hosted instance can be gated behind a Stripe subscription. Nothing is on by
default: the paywall only activates when `ATLAS_STRIPE_SECRET_KEY` and
`ATLAS_STRIPE_PRICE_ID` are set (or `ATLAS_PAYWALL=on`), so a local install stays
unlocked. When it is on, every `/api/*` and `/media/*` route except `/api/health`
and `/api/billing/*` answers `402` without a paid cookie, and the dashboard shows
a paywall instead of memory. Access is a signed httpOnly cookie tied to one
browser — no accounts, no passwords, no email loop. Setup and caveats are in
[DEPLOY.md](DEPLOY.md#option-b--charging-for-access-stripe).

## Project layout

```
backend/
  atlas/
    config.py db.py schemas.py logging_setup.py
    detect/     onnx_yolo.py yolo.py classical.py factory
    track/      tracker.py
    embed/      local.py clip.py factory
    memory/     store.py index.py identity.py spatial.py changes.py engine.py
    ingest/     scenes.py demo.py video.py live.py sampler.py
    reasoning/  query.py answer.py vlm.py
    intel/      analytics.py (scene report, anomalies, layout, explain, search)
    maintenance.py  storage report + opt-in purge
    train/      metric.py synthetic.py pipeline.py enroll.py registry.py runtime.py
    evaluation/ metrics.py baselines.py harness.py
    api/        app.py
    cli.py
  tests/        test_atlas.py
Dockerfile      container image (API + built dashboard)
render.yaml     free Render blueprint
DEPLOY.md       free hosting routes and their trade-offs
  run.py        requirements.txt
frontend/
  src/          App.tsx, pages/, components/, lib/
data/           atlas.db, evidence/, uploads/, eval/
```

## Honest limitations

- **Detector choice decides the labels.** `auto` prefers YOLOv8n on ONNX Runtime
  (`models/yolov8n.onnx`, 80 COCO classes, no torch), then Ultralytics, then the
  CPU baseline. The baseline detects appearance change against a background plate
  and cannot tell a face from a mug. As an automatic fallback it now reports only
  `object` (0.35) instead of guessing categories — if the dashboard shows generic
  `object` entries, the ONNX weights are missing. The tuned hue/shape labels are
  still used by the synthetic demo and evaluation scenes, which is what they were
  built for.
  Regenerate them with
  `yolo export model=yolov8n.pt format=onnx imgsz=640 opset=12 dynamic=True` into
  `models/`. `dynamic=True` matters: a fixed-shape export only accepts the size it
  was made at, so a deployment running `ATLAS_YOLO_IMGSZ=480` would fail every
  frame. The detector now also reads the model's own input shape and prefers it.
- **Nothing here learns new object classes.** YOLO is COCO-pretrained; the identity
  model is trained on your own evidence in the Research Lab. A class outside COCO
  (a specific mug, your own kitchen gadget) is remembered by appearance and
  identity, not by name.
- The **local appearance descriptor** is a handcrafted feature, not a deep embedding. The
  trained projection makes it considerably more separable (see EXPERIMENTS.md), but the same
  object can still split into two identities across sessions. Those splits stay visible as
  hypotheses and high identity counts rather than being merged silently.
- **Training is not a guarantee of zero error.** It measurably improves the identity decision
  on objects the model never saw, and it calibrates confidence. It cannot fix detector misses:
  on the demo corpus the remaining identity error is the small book fragmenting, which is a
  detection problem, not a matching one.
- The **label head** is closed-set: it only names the classes it was trained on
  (laptop, bottle, book, chair, backpack, cup) and only above its confidence floor.
- **Open-vocabulary search** is not supported without CLIP weights. Text search is label +
  colour attribute matching.
- **The evaluation dataset is synthetic** (3 sessions, 6 physical objects, one camera setup).
  The numbers in Research Lab are real for that dataset and should not be extrapolated to
  Ego4D-scale footage.
- The VLM adapter is experimental, disabled by default, and reported as unavailable when it
  is not loaded.

## Data and privacy

Everything is local. `data/` holds SQLite, evidence JPEGs and uploads. Nothing is sent
anywhere. No external dataset is bundled — the demo is generated deterministically by
`atlas/ingest/scenes.py`.
"# ATLAS-VIS" 
