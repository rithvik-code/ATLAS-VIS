# Roadmap

## Phase 0 — Foundation (complete)

- SQLite memory schema with migrations, audit log and eval storage.
- CPU detector baseline + optional YOLO; two-stage tracker; local/CLIP embedder factory.
- Identity resolution with hypotheses and audited merges.
- Object-level change detection with camera compensation and hysteresis.
- Evidence writing, adaptive compression, FAISS/NumPy retrieval.
- FastAPI service, live webcam sessions, background jobs.
- Rule-based, evidence-backed QA; VLM adapter stub (disabled).
- Evaluation harness with two baselines; pytest suite; dashboard; docs.

## Phase 0.5 — Learned identity (complete)

- Regularized LDA projection fitted on labelled object views, selected against six candidates
  on a held-out split (0.876 → 0.966 decision accuracy on unseen objects).
- Thresholds calibrated out-of-fold under a false-merge budget instead of hand-set.
- Closed-set softmax label head for generic detections.
- Versioned model registry, activation without restart, and object enrollment from user photos.
- Training surfaced in Research Lab with before/after held-out metrics and candidate table.

## Phase 1 — Credible memory (next)

**Goal:** make the evaluation defensible on real footage, not just the synthetic demo.

1. **Real dataset slice.** Ego4D/EgoTracks or EPIC-KITCHENS clip set (after accepting terms),
   with a scripted conversion to sessions and a ground-truth adapter for the harness.
2. **HOTA + IDF1.** Replace/augment purity and switches with the standard tracking metrics,
   including an explicit fragmentation penalty.
3. **Calibration report.** Reliability diagram and ECE for identity confidence; conformal
   thresholds so the merge/hypothesis boundary has a stated coverage guarantee.
4. **CLIP descriptor evaluation.** Same harness, `ATLAS_EMBEDDER=clip`, measured delta on
   identity purity and switches.
5. **Fragmentation fix.** The identity matcher is now trained and calibrated (Phase 0.5), and
   the measurement says the remaining fragmentation is detector-driven. Next step is a
   **trained detector** on labelled real footage: manual boxes on a short clip, fine-tune a
   small YOLO/RT-DETR model, and feed those labelled crops back into `atlas.train.synthetic`
   replacements so the projection is fitted on real appearance noise, not just the renderer.
6. **Learning from use.** When the user accepts a hypothesis in the dashboard, harvest it as a
   labelled pair for the next training run (`identity_hypotheses` already stores score and
   resolution), so the model improves on the actual environment.

**Success criteria:** on a real 20-minute clip, identity purity ≥ 0.85 with ≤ 1.5 identities per
physical object, and the harness reproduces the numbers from a clean checkout.

## Phase 2 — Robust perception

- SAM 2 masks for evidence crops and shadow-free descriptors.
- Mask-based change detection (pixel support, not boxes).
- Multi-scale detection for small objects (the current baseline misses thin items).
- Background-plate-free operation via learned segmentation.

## Phase 3 — Spatial and temporal reasoning

- Camera pose estimation (monocular SLAM or VPR + relative pose) so relations become metric.
- Scene graph persistence across sessions with drift correction.
- Event segmentation (episodes) instead of independent change rows.
- Temporal queries ("what was on the desk before the laptop moved").

## Phase 4 — Grounded language

- Optional local VLM captions attached to evidence crops, clearly labelled experimental.
- CLIP text encoder for open-vocabulary retrieval, replacing label/colour search.
- Answer planning that composes multiple intents with a single evidence set.
- Evaluation against EgoSchema-style questions with citation accuracy as the headline metric.

## Phase 5 — Deployment hardening

- Postgres + object storage option; queue-backed ingestion.
- Auth and per-user memory isolation.
- Streaming video ingest (RTSP) instead of browser frames.
- Retention policies and reversible deletion with audit.

## Known debt

| Item | Impact | Plan |
| --- | --- | --- |
| Naive appearance descriptor | Fragmention on viewpoint change | Phase 1 CLIP comparison |
| Fixed continuity radius | Can merge adjacent same-class objects | Phase 1 learned threshold |
| No HOTA/IDF1 | Comparison to literature is weak | Phase 1 |
| Synthetic-only evaluation | Numbers do not transfer | Phase 1 real slice |
| In-process job registry | Not multi-worker safe | Phase 5 |
| Single-camera | No metric geometry | Phase 3 |
