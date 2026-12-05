# Research Context

ATLAS sits at the intersection of multi-object tracking, long-term re-identification,
object-centric scene memory, and evidence-grounded question answering. This document records
the literature the design draws on, what ATLAS contributes, and how the claims are measured.

## 1. Literature

### Tracking and association

- **SORT / ByteTrack** — Bewley et al. (2016); Zhang et al., ECCV 2022. ByteTrack's insight is
  that low-confidence detections still carry association information. ATLAS borrows the
  two-stage association idea but does not reimplement ByteTrack's Kalman formulation.
- **DeepSORT** — Wojke et al., ICIP 2017. Appearance embeddings combined with motion for
  association. ATLAS uses a cheaper appearance term (IoU + cosine) because it runs on CPU.
- **OC-SORT** — Cao et al., CVPR 2023. Observation-centric correction for occlusion. Relevant
  to ATLAS's fragmentation problem, not yet implemented.

### Re-identification and open-vocabulary perception

- **CLIP** — Radford et al., ICML 2021. Joint image-text embedding; the obvious upgrade path
  for ATLAS's handcrafted descriptor.
- **CLIP-ReID** — Li et al., AAAI 2023. Shows CLIP features are strong for person re-ID.
- **SAM 2** — Ravi et al., 2024. Promptable segmentation in images and video; a candidate for
  replacing box-level evidence with masks.
- **DEVA** — Cheng et al., ICLR 2024. Decoupled video segmentation with tracking.
- **OVTrack** — Li et al., ICCV 2023. Open-vocabulary multi-object tracking.

### Long-term and egocentric tracking

- **OxUvA** — Valmadre et al., CVPR 2018. Long-term tracking benchmark that formalises
  presence/absence — the same distinction ATLAS's change engine must make.
- **EgoTracks** — Tang et al., 2023 (Ego4D challenge). Long-term egocentric template tracking;
  the setting where persistent object identity matters most.
- **Visual place recognition (NetVLAD)** — Arandjelovic et al., CVPR 2016. Relevant to
  camera-motion compensation and revisit detection.

### Object-centric and spatial memory

- **ConceptGraphs** — Gu et al., ICRA 2024. Open-vocabulary 3D scene graphs from posed RGB-D.
- **Hydra** — Hughes et al., ICRA 2022. Real-time 3D scene graphs for spatial reasoning.
- **SemExp / Goal-oriented Semantic Exploration** — Chaplot et al., NeurIPS 2020. Semantic
  mapping for embodied agents.

ATLAS differs from these in operating on **unposed monocular frames**, which makes the spatial
graph approximate by construction. That is why every relation carries `verified` vs
`estimated` rather than being presented as metric ground truth.

### Video understanding and QA

- **Ego4D** — Grauman et al., CVPR 2022. Egocentric video benchmark suite, including
  episodic memory queries.
- **EgoSchema** — Mangalam et al., NeurIPS 2023. Long-form video QA requiring minutes of
  context.
- **EPIC-KITCHENS-100** — Damen et al., 2020. Fine-grained action/object annotations.
- **HOI4D** — Liu et al., CVPR 2022. Hand-object interaction with 4D annotations.

Ego4D's episodic-memory task is the closest external analogue of "Ask ATLAS", but it expects
free-form answers. ATLAS deliberately restricts itself to answers traceable to stored rows.

### Uncertainty

- **Conformal prediction** — Vovk et al., 2005; detection-specific variants (e.g. de Grancey
  et al., 2022) provide distribution-free coverage guarantees.
- **Calibration** — Guo et al., ICML 2017 (ECE); Gneiting & Raftery, JASA 2007 (CRPS, NLL).

ATLAS exposes raw detector and identity confidences and labels estimated relations. It does
**not** claim calibrated probabilities; that is future work (see ROADMAP).

### Metrics

- **HOTA** — Luiten et al., IJCV 2020. Joint detection and association accuracy.
- **IDF1** — Ristani et al., ECCV 2016.
- **MOTA** — Bernardin & Stiefelhagen, 2008.
- **COCO mAP** — Lin et al., ECCV 2014.
- **Recall@K** — standard retrieval metric.

The current harness reports detection P/R/F1 at IoU 0.5, identity purity and ID switches, event
precision/recall, Recall@5, latency and storage. HOTA/IDF1 are the right next additions; purity
and switches were chosen because they expose over-fragmentation, which HOTA can hide on tiny
datasets.

## 2. Gap

Existing systems optimise either **per-frame perception** (detectors, trackers) or
**end-to-end answering** (video LLMs). Between them sits the thing a deployed memory actually
needs:

1. identity that persists across sessions without silently merging look-alikes;
2. evidence retained per claim, with compression that keeps the informative frames;
3. changes that survive camera motion and detector flicker;
4. answers that refuse when memory does not support them.

ATLAS is a small, inspectable implementation of exactly that middle layer, built to make the
trade-offs measurable rather than to win a benchmark.

## 3. Contributions

1. **Confidence-aware persistent identity.** Three-way decision (confirmed / hypothesis /
   tentative) with an audit trail, plus a spatio-temporal continuity prior that prevents
   track-restart fragmentation. No automatic merging below the high threshold.
2. **Evidence-first memory with adaptive compression.** Every observation points at a JPEG
   crop; a per-object budget keeps the most informative sightings and audits what was pruned.
3. **Conflict resolution with an audit trail.** Explicit merges move observations, events and
   relations, blend prototypes, and record before/after state. History is preserved.
4. **Object-level change intelligence.** Camera-shift compensation, EMA + reference-position
   comparison, move cooldown, baseline-layout suppression and time-based disappearance.
5. **Grounded QA.** Rule-based intent parsing over stored rows, returning cited evidence and
   refusing unsupported questions.
6. **A reproducible comparison.** Three approaches on identical frames with identical
   detection and embedding code, so the memory design is the only variable.

## 4. What is explicitly not claimed

- No state-of-the-art detection, tracking or re-ID numbers.
- No calibration guarantee on the reported confidences.
- No open-vocabulary retrieval unless CLIP weights are installed.
- No multi-camera fusion, SLAM or metric 3D reconstruction.
- No LLM/VLM reasoning in the default path.

## 5. Datasets and licences

Nothing external is bundled. The demo dataset is generated by `backend/atlas/ingest/scenes.py`.
These are the datasets the roadmap targets; terms are summarised for orientation and **must be
verified with the authors before use**.

| Dataset | Role | Access | Licence (as documented by the authors) |
| --- | --- | --- | --- |
| ATLAS synthetic demo | Bundled evaluation | Generated locally | This project; no third-party data |
| Ego4D | Egocentric episodic memory | Registration + signed agreement | Ego4D License Agreement, non-commercial research |
| EgoTracks | Long-term egocentric tracking | Via Ego4D | Inherits Ego4D terms |
| EgoSchema | Long-form video QA | Accept terms, download | Research use; see official repository |
| EPIC-KITCHENS-100 | Action/object recognition | Public download | CC BY-NC 4.0 |
| HOI4D | Hand-object interaction | Public download | Research use; see repository |
| COCO | Detection pre-training | Public download | Annotations CC BY 4.0; images per-image licences |
| ImageNet | Backbone pre-training | Registration | Research use, non-commercial terms |

## 6. References (selected)

- Zhang, Y. et al. *ByteTrack: Multi-Object Tracking by Associating Every Detection Box.* ECCV 2022.
- Wojke, N., Bewley, A., Paulus, D. *Simple Online and Realtime Tracking with a Deep Association Metric.* ICIP 2017.
- Radford, A. et al. *Learning Transferable Visual Models From Natural Language Supervision.* ICML 2021.
- Ravi, N. et al. *SAM 2: Segment Anything in Images and Videos.* 2024.
- Cheng, H. K. et al. *Tracking Anything with Decoupled Video Segmentation.* ICLR 2024.
- Li, S. et al. *OVTrack: Open-Vocabulary Multiple Object Tracking.* ICCV 2023.
- Valmadre, J. et al. *Long-term Tracking in the Wild: A Benchmark.* CVPR 2018.
- Tang, H. et al. *EgoTracks: A Long-term Egocentric Visual Object Tracking Dataset.* 2023.
- Grauman, K. et al. *Ego4D: Around the World in 3,000 Hours of Egocentric Video.* CVPR 2022.
- Mangalam, K. et al. *EgoSchema: A Diagnostic Benchmark for Very Long-form Video Language Understanding.* NeurIPS 2023.
- Damen, D. et al. *Rescaling Egocentric Vision: EPIC-KITCHENS-100.* 2020.
- Liu, Y. et al. *HOI4D: A 4D Egocentric Dataset for Category-Level Human-Object Interaction.* CVPR 2022.
- Gu, Q. et al. *ConceptGraphs: Open-Vocabulary 3D Scene Graphs for Perception and Planning.* ICRA 2024.
- Hughes, N. et al. *Hydra: A Real-time Spatial Perception System for 3D Scene Graph Construction.* ICRA 2022.
- Chaplot, D. S. et al. *Object Goal Navigation using Goal-Oriented Semantic Exploration.* NeurIPS 2020.
- Luiten, J. et al. *HOTA: A Higher Order Metric for Evaluating Multi-Object Tracking.* IJCV 2020.
- Ristani, E. et al. *Performance Measures and a Data Set for Multi-Target, Multi-Camera Tracking.* ECCV Workshops 2016.
- Guo, C. et al. *On Calibration of Modern Neural Networks.* ICML 2017.
- Vovk, V., Gammerman, A., Shafer, G. *Algorithmic Learning in a Random World.* Springer 2005.
