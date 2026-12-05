# ATLAS Architecture

## Design goals

1. **Local and CPU-only.** A laptop with no NVIDIA GPU must run the whole system.
2. **Evidence over assertion.** Every stored fact points at pixels, a box and a confidence.
3. **Uncertainty is first-class.** Weak identity evidence creates hypotheses, never merges.
4. **The database is the truth.** The vector index, change log and graph are derived views.
5. **Honest failure.** Unsupported questions are refused, not answered plausibly.

## Process topology

```
browser (React/Vite)
   │  JSON + JPEG frames
   ▼
FastAPI (backend/atlas/api/app.py)
   ├── ingestion workers (thread per job)
   ├── live session manager
   ├── reasoning engine
   └── static /media  (evidence JPEGs) and /assets (built dashboard)
        │
        ▼
   SQLite (WAL) ──► FAISS / NumPy index (lazy rebuild)
```

One Python process serves the API, the evidence images and the production dashboard. The
dashboard dev server (`:5173`) proxies `/api` and `/media` to `:8000`.

## Data model (SQLite, schema v5)

| Table | Purpose | Notable columns |
| --- | --- | --- |
| `sessions` | One recording (video, image, webcam, demo) | `source_type`, `started_at`, `processed_frames`, `status`, `detector`, `embedder` |
| `objects` | Persistent identities | `label`, `canonical_name`, `prototype` (BLOB), `identity_confidence`, `status` |
| `observations` | Evidence-backed sightings | `object_id`, `frame_index`, `t_sec`, normalised box `x1..y2`, `confidence`, `identity_state`, `embedding`, `evidence_path` |
| `events` | Object-level changes | `kind`, `t_sec`, `confidence`, `evidence_path`, `meta_json` |
| `relations` | Spatial graph edges | `subject_object_id`, `predicate`, `target_object_id`, `state`, `occurrences` |
| `identity_hypotheses` | Ambiguous matches | `observation_id`, `candidate_object_id`, `score`, `state`, `resolution` |
| `audit_log` | Immutable trail | `entity_type`, `action`, `before_json`, `after_json`, `reason` |
| `eval_runs` | Evaluation results | `config_json`, `results_json`, `duration_sec` |

Observations store **normalised** boxes so relations and zones are resolution-independent.
Evidence paths are relative to `data/`.

Migrations are versioned SQL statements applied once and recorded in `schema_migrations`;
there is no ORM. `Database` uses one connection per thread, WAL journaling, and a write lock.

## Perception pipeline

### Detection

- `YoloDetector` — lazy Ultralytics wrapper, class allowlist, CPU by default. Used when
  `ultralytics` imports successfully and a model can be loaded.
- `ClassicalDetector` — CPU baseline:
  1. background plate (one empty frame per session, `calibrate`),
  2. absolute difference → threshold,
  3. shadow suppression (neutral + much darker than the plate),
  4. morphology (one open, one close),
  5. fragment merging (stacked boxes with a small gap),
  6. shape/colour classification with a saturation gate so grey pixels cannot fake a hue.

The background model is updated **only where no foreground is detected**, so parked objects
do not melt into the background.

### Tracking

`MultiObjectTracker` predicts boxes with a constant-velocity model, then associates in two
stages (IoU ≥ threshold, then a relaxed second pass) using a blend of IoU and appearance
cosine. Tracks must reach `min_hits` before entering memory. `max_age` handles short misses.

### Identity

`IdentityResolver.resolve` first checks **enrolled objects** (see Training below), then
retrieves candidates by label (all labels for generic `object` detections), scores them and
applies:

```
score ≥ high            → confirmed
low ≤ score < high      → new object + hypothesis (audited)
score < low             → tentative new object
```

`high` / `low` and the scoring space come from the **active trained model** when one exists
(`atlas/train/runtime.py`): embeddings and prototypes are projected through the learned
matrix before comparison, and the thresholds are the calibrated ones stored with the model.
Without a model the hand-set settings apply unchanged, so training is optional at runtime.

Before appearance matching, the engine tries **spatio-temporal continuity**: a new track whose
centre is within 0.20 normalised distance of a same-class observation in the same session from
the last 6 s adopts that identity. This is the main defence against fragmentation when a
detector box flickers.

`IdentityResolver.merge` moves observations, events and relations to the winner, blends
prototypes by observation count, marks the loser `merged`, closes related hypotheses, and
writes both an audit row and an `identity_merge` event.

### Training (learned identity)

`atlas/train/` turns the hand-set parts of identity into fitted ones:

| Module | Responsibility |
| --- | --- |
| `synthetic.py` | Renders labelled object *views* (position, scale, rotation, brightness, box jitter, flip) with instance-level ids |
| `metric.py` | Fits a regularized LDA projection, calibrates thresholds under a false-merge budget, fits the softmax label head |
| `pipeline.py` | Three-way instance split (train / calibration folds / untouched test), candidate selection, held-out report |
| `registry.py` | Versioned `identity_models` and `enrolled_objects` rows; models are appended, never overwritten |
| `enroll.py` | Builds a multi-view prototype bank from user photos and sets its threshold above everything already in memory |
| `runtime.py` | Version-keyed caches so a new model takes effect without a restart |

The split is by instance, never by view, and the reported number always comes from the
untouched test instances. Thresholds are calibrated per class-balanced fold and reduced with a
75th-percentile rule, because a pooled optimum overfits the calibration set and transferred
poorly (measured: calibration FMR 1.7 % → test FMR 15.8 %).

Enrolled objects are matched before ordinary candidates and may cross labels: a "cup"
detection resolves to the user's "mug". Their accept threshold is measured against the
negative distribution already stored, so enrollment cannot silently claim unrelated objects.

### Evidence and compression

Each saved observation writes a padded JPEG crop. `_compress_session` keeps the first, last,
best-confidence and largest-jump observations per object per session up to the budget,
deletes the rest, and audits the count. The database therefore holds a curated evidence set,
not every frame.

### Change detection

`SceneTracker` reconstructs the scene layout per session:

- estimates global camera shift with phase correlation between consecutive frames;
- compensates remembered positions by that shift before comparing;
- suppresses moves explained by camera motion;
- smooths the observed centre (EMA 0.4) and compares against a **stable reference**, with a
  1.5 s per-object cooldown, so detector jitter cannot emit contradictory moves;
- treats anything visible in the first second as baseline layout, not an appearance;
- emits a disappearance only after 4 s of absence (time-based, independent of frame rate);
- emits an appearance only for genuinely new objects or objects returning after a
  disappearance.

Every change carries its frame, timestamp, confidence and (for events) an evidence image.

### Spatial relations

`derive_relations` works on normalised boxes pairwise: `left of`, `right of`, `above`,
`below`, `near`, plus `on`/`under` when a smaller box overlaps a larger one horizontally with
a small vertical gap. A relation is `verified` when both detections are confident in the same
frame, otherwise `estimated`. Stored relations accumulate occurrences and blend confidence.

### Retrieval

`VisualIndex` lazily rebuilds a FAISS `IndexFlatIP` (or a NumPy matrix) from observation
embeddings whenever the observation count changes. It is a pure accelerator: delete it and
nothing is lost.

`LocalAppearanceEmbedder` (161-d) fuses Hellinger-normalised HSV histograms, 2×2 spatial
colour, an 8×8 grey thumbnail, Sobel orientation statistics and aspect ratio, computed on a
border-trimmed crop. CLIP is available opt-in and changes the descriptor to 512-d.

### Reasoning

`parse()` maps a question onto an intent (`last_seen`, `first_seen`, `count`, `where`,
`relations`, `changes`, `history`, `find`, `summary`) and extracts the object mention and an
optional colour. Handlers read only from `store` and return an `Answer` with:

- `answer` text,
- `grounded` flag,
- `confidence`,
- `evidence[]` (observation/event rows + image paths),
- `objects[]`, `caveats[]`.

No LLM participates. Unknown questions and absent objects produce `grounded: false`. The VLM
adapter exists but is disabled and reported as unavailable.

### Adaptive sampling

`AdaptiveSampler` scores frames by global change and enforces min/max gaps so quiet periods
are skipped. The demo pipeline processes every frame because the synthetic detector relies on
temporal motion; video ingestion uses the sampler.

### Understanding (intelligence)

`backend/atlas/intel/analytics.py` is a read-only layer over the same SQLite memory. It is
split into independent derivations so each can be tested and trusted on its own:

- **Composition and zones** — grouped counts over `objects` and `observations`, with mean
detector and identity confidence per class.
- **Identity health** — the confirmed / hypothesis / tentative split, plus open hypotheses
and enrollment count.
- **Anomalies** — inspectable rules: a label fragmented across identities, two same-label
identities with IoU ≥ 0.6 in the same session, confidence outliers at median ± 2 MAD,
evidence that never resolved (≥ 75 % tentative), and identities quiet for more than a day.
Each rule returns its own metric and the object ids that triggered it.
- **Monocular layout** — the bottom edge of each latest box is treated as the floor contact
point, giving depth up to scale; horizontal offset is scaled by that depth. Documented as an
estimate, never as metric 3D.
- **Explanation** — the stored signals for one identity (recurrence, evidence volume,
confirmed ratio, span, mean detector confidence), its hypothesis history and relations. Per
signal weights are *not* invented because they are not persisted.
- **Visual search** — deterministic filters parsed from a sentence (label, zone, time window,
confirmed state) with a name/label substring fallback. It does not embed the query, so a
paraphrase with no matching filter legitimately returns nothing.

The projection of tomorrow's activity is a seasonal-naive hourly mean rescaled by the most
recent day; it is labelled as a baseline in the response.

## API surface

| Method | Path | Purpose |
| --- | --- | --- |
| GET | `/api/health`, `/api/status` | Liveness, stats, capabilities |
| GET | `/api/sessions`, `/api/sessions/{id}` | Sessions and their observations/events |
| POST | `/api/ingest/demo`, `/api/ingest/path`, `/api/ingest/upload` | Background ingestion jobs |
| GET | `/api/jobs`, `/api/jobs/{id}` | Job polling |
| POST | `/api/live/start`, `/api/live/frame`, `/api/live/stop` | Webcam sessions |
| GET | `/api/objects`, `/api/objects/{id}`, `/api/observations/{id}` | Memory browsing |
| GET | `/api/events`, `/api/timeline`, `/api/spatial`, `/api/graph` | Derived views |
| POST | `/api/ask` | Evidence-backed answer |
| GET/POST | `/api/hypotheses`, `/api/hypotheses/{id}/resolve`, `/api/merge` | Identity decisions |
| GET | `/api/audit` | Audit trail |
| GET | `/api/intelligence`, `/api/intelligence/layout` | Scene report, anomalies, estimated layout |
| GET | `/api/objects/{id}/explain` | Signals behind one identity decision |
| POST | `/api/search` | Natural-language evidence search |
| POST/GET | `/api/eval/run`, `/api/eval/runs` | Evaluation |
| GET | `/media/...` | Evidence JPEGs |

Long-running work runs in daemon threads with status in an in-process job registry. That is
appropriate for a single-user local system; a multi-user deployment would need a real queue.

## Frontend

- React 18 + TypeScript + Vite, Tailwind, Framer Motion, three.js via React Three Fiber/Drei.
- `MemoryNetwork` renders objects as instanced spheres on a Fibonacci sphere, relations as
  line segments, hypotheses as dashed amber links, and a particle shell. Node radius scales
  with observation count; colour is derived from the label.
- Fallbacks: no WebGL, `efficient` mode or `prefers-reduced-motion` → SVG circular layout.
- Data hooks (`useApi`) poll at 20–30 s; jobs are polled every 1.5 s.
- `PageFlyThrough` renders section transitions with the 2D canvas API only: perspective
  projected warp particles, an expanding hex portal and a horizon grid. The route swaps at
  44 % of the 940 ms animation, while the overlay is opaque. A 1.5 s fallback timer in `App`
  completes the navigation even when `requestAnimationFrame` is throttled by a hidden tab.
- `Intelligence` draws the estimated layout on a canvas with pointer orbit and wheel zoom; it
  reads `/api/intelligence` and never stores a local copy of the state.
- Live Observation can take over the viewport through the Fullscreen API with an in-page
  overlay fallback when the API is blocked.
- No client-side mock data: empty states appear until the API returns rows.

## Trade-offs

| Decision | Why | Cost |
| --- | --- | --- |
| SQLite as truth + lazy index | Simple, crash-safe, inspectable | Rebuild cost grows with observations |
| Hypotheses instead of auto-merge | False merges are unrecoverable; hypotheses are audited | More identities than physical objects |
| Handcrafted descriptor by default | No downloads, no GPU, deterministic | Lower re-ID accuracy than CLIP |
| Background-subtraction baseline | Works offline on CPU | Needs a static camera and a plate |
| Rule-based QA | Every answer is traceable; no hallucination | Narrow question coverage |
| Threads + in-process jobs | Zero infrastructure | Not multi-process safe |
