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

Seven sections, all driven by real API data — no placeholder charts:

1. **Overview** — system status, memory statistics, event composition, live 3D memory network.
2. **Live Observation** — webcam capture, per-frame boxes, change feed, persisted session.
3. **Visual Memory** — object grid, evidence trail, relations, identity hypotheses with accept/reject.
4. **Timeline** — object-level change events grouped by day, with the evidence frame.
5. **Spatial Map** — last known layout, verified vs estimated relations.
6. **Ask ATLAS** — grounded answers with confidence, caveats and the evidence they cite.
7. **Research Lab** — learned identity model (train, held-out metrics, candidate comparison),
   object enrollment, measured comparison of three approaches, QA checks, dataset licences.

Three performance modes (**Cinematic / Balanced / Efficient**) control 3D density and
particles. `prefers-reduced-motion` and missing WebGL automatically fall back to a 2D SVG
network.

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
model (0.9144 / 0.8875 for the shipped demo model), applied in the learned projection space.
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

## Project layout

```
backend/
  atlas/
    config.py db.py schemas.py logging_setup.py
    detect/     classical.py yolo.py factory
    track/      tracker.py
    embed/      local.py clip.py factory
    memory/     store.py index.py identity.py spatial.py changes.py engine.py
    ingest/     scenes.py demo.py video.py live.py sampler.py
    reasoning/  query.py answer.py vlm.py
    train/      metric.py synthetic.py pipeline.py enroll.py registry.py runtime.py
    evaluation/ metrics.py baselines.py harness.py
    api/        app.py
    cli.py
  tests/        test_atlas.py
  run.py        requirements.txt
frontend/
  src/          App.tsx, pages/, components/, lib/
data/           atlas.db, evidence/, uploads/, eval/
```

## Honest limitations

- The **CPU baseline detector** needs a static camera and a background plate; it detects
  appearance change, not objects in a single frame. It is the default for the offline demo.
  YOLO is used automatically when `ultralytics` is installed (it is in this environment), but
  it also fails on the flat synthetic render, which is why the demo uses the baseline.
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
