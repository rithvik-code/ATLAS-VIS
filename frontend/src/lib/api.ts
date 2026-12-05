import { useCallback, useEffect, useRef, useState } from "react";

const BASE = (import.meta.env.VITE_API_BASE as string | undefined) ?? "";

// ---------------------------------------------------------------------------
// types (mirror backend payloads)
// ---------------------------------------------------------------------------
export interface EventKindCount {
  kind: string;
  n: number;
}

export interface OverviewStats {
  sessions: number;
  objects: number;
  observations: number;
  events: number;
  relations: number;
  open_hypotheses: number;
  mean_identity_confidence: number;
  embedding_bytes: number;
  first_observation: string | null;
  last_observation: string | null;
  event_kinds: EventKindCount[];
}

export interface VlmStatus {
  requested: boolean;
  available: boolean;
  model: string;
  reason: string | null;
  experimental: boolean;
}

export interface Status {
  stats: OverviewStats;
  detector: string;
  embedder: string;
  embedding_dim: number;
  vector_backend: string;
  vlm: VlmStatus | null;
  live_sessions: LiveSession[];
  capabilities: Record<string, boolean | string>;
  started_at: string;
}

export interface AtlasObject {
  id: number;
  label: string;
  name: string;
  first_seen: string;
  last_seen: string;
  observations: number;
  sessions: number;
  identity_confidence: number;
  status: string;
  thumbnail: string | null;
  zone?: string | null;
  box?: [number, number, number, number] | null;
  observed_at?: string;
  meta?: Record<string, unknown> | null;
}

export interface Observation {
  id: number;
  object_id: number | null;
  label: string;
  session_id: number;
  session: string | null;
  observed_at: string;
  t_sec: number | null;
  frame_index: number;
  confidence: number;
  identity_confidence: number;
  identity_state: string;
  zone: string | null;
  box: [number, number, number, number];
  image: string | null;
}

export interface AtlasEvent {
  id: number;
  session_id: number | null;
  object_id: number | null;
  object: string | null;
  kind: string;
  description: string;
  confidence: number;
  occurred_at: string;
  session: string | null;
  image: string | null;
}

export interface Relation {
  id: number;
  subject_id: number;
  subject: string;
  predicate: string;
  target_id: number | null;
  target: string | null;
  state: string;
  confidence: number;
  occurrences: number;
  last_seen: string;
}

export interface SessionRow {
  id: number;
  name: string;
  source_type: string;
  started_at: string;
  ended_at: string | null;
  status: string;
  processed_frames: number;
  fps: number | null;
  width: number | null;
  height: number | null;
  frame_count: number | null;
  detector: string | null;
  embedder: string | null;
  notes: string | null;
  observation_count: number;
  object_count: number;
  event_count: number;
}

export interface GraphNode {
  id: string;
  object_id: number;
  label: string;
  name: string;
  observations: number;
  sessions: number;
  confidence: number;
  zone: string | null;
  last_seen: string;
}

export interface GraphLink {
  source: string;
  target: string;
  kind: "relation" | "hypothesis";
  predicate: string;
  state: string;
  confidence: number;
}

export interface Graph {
  nodes: GraphNode[];
  links: GraphLink[];
}

export interface EvidenceItem {
  kind: string;
  observation_id?: number;
  event_id?: number;
  object_id: number | null;
  label?: string;
  object?: string | null;
  observed_at?: string;
  occurred_at?: string;
  session?: string | null;
  confidence: number;
  identity_confidence?: number;
  zone?: string | null;
  box?: number[];
  image: string | null;
  description?: string;
  event_kind?: string;
}

export interface Answer {
  question: string;
  intent: string;
  answer: string;
  grounded: boolean;
  confidence: number;
  evidence: EvidenceItem[];
  objects: AtlasObject[];
  caveats: string[];
  experimental: boolean;
}

export interface Hypothesis {
  id: number;
  observation_id: number;
  candidate_object_id: number;
  score: number;
  state: string;
  reason: string;
  created_at: string;
  candidate_name: string;
  observation_label: string;
  observed_at: string;
  thumbnail_path: string | null;
}

export interface Job {
  id: string;
  kind: string;
  label: string;
  status: "queued" | "running" | "done" | "error";
  queued_at: string;
  started_at: string | null;
  finished_at: string | null;
  result: Record<string, unknown> | null;
  error: string | null;
  duration_sec?: number;
}

export interface EvalRun {
  id: number;
  created_at: string;
  name: string;
  dataset: string;
  duration_sec: number;
  config: Record<string, unknown> | null;
  results: EvalResults | null;
}

export interface EvalApproach {
  approach: string;
  detection: { precision: number; recall: number; f1: number; mean_iou: number; tp: number; fp: number; fn: number };
  identity: {
    mean_purity: number;
    id_switches: number;
    identities: number;
    ground_truth_objects: number;
    class_coverage: number;
  };
  change_detection: {
    precision: number;
    recall: number;
    f1: number;
    matched: number;
    predicted: number;
    expected: number;
  };
  retrieval_recall_at_5: number;
  latency_ms_per_frame: { median: number; p95: number };
  storage: { retained_observations: number; embedding_kb: number };
  wall_sec: number;
  per_scene: Array<{
    scene: string;
    detection: { precision: number; recall: number; f1: number; mean_iou: number };
    identity: { purity: number; id_switches: number; coverage: number; identities: number };
    events: { precision: number; recall: number; f1: number; matched: number; predicted: number; expected: number };
    retrieval_recall_at_5: number;
  }>;
}

export interface QaCheck {
  question: string;
  expected: string;
  observed: string | null;
  pass: boolean;
  grounded: boolean;
}

export interface EvalResults {
  dataset: string;
  created_at: string;
  frame_stride: number;
  frame_size: [number, number];
  fps: number;
  embedder: string;
  embedding_dim: number;
  detector: string;
  metric_definitions: Record<string, string>;
  approaches: EvalApproach[];
  qa: { accuracy: number; passed: number; total: number; checks: QaCheck[]; note: string } | null;
  duration_sec: number;
  limitations: string[];
}

export interface PairMetrics {
  precision: number;
  recall: number;
  f1: number;
  false_merge_rate: number;
  deferred_rate: number;
  decision_accuracy: number;
  accepted: number;
  positives: number;
  negatives: number;
  thresholds: { high: number; low: number };
}

export interface TrainingCandidate {
  candidate: string;
  selection_accuracy: number;
  selection_false_merge_rate: number;
  selection_recall: number;
  high: number;
  low: number;
  separation: number | null;
}

export interface TrainingMetrics {
  identity: {
    baseline: PairMetrics;
    trained: PairMetrics & { metric?: string };
    selection: {
      metric: string;
      thresholds: { high: number; low: number };
      candidates: TrainingCandidate[];
      calibration: Record<string, unknown>;
      split: string;
    };
    held_out: {
      split: string;
      baseline: PairMetrics;
      trained: PairMetrics;
      lift: { decision_accuracy: number; recall: number; false_merge_rate: number };
    };
    evaluated_on: string;
  };
  classes: {
    held_out_accuracy: number;
    train_accuracy: number;
    mean_confidence: number;
    classes: string[];
    closed_set: boolean;
  };
  dataset: Record<string, number | string>;
  model: { metric: string; rank: number; dim: number; thresholds: { high: number; low: number } };
  model_version?: number;
  duration_sec?: number;
  active?: boolean;
}

export interface TrainedModel {
  id: number;
  version: number;
  created_at: string;
  embedder: string;
  dim: number;
  rank: number;
  high: number;
  low: number;
  active: number;
  notes: string | null;
  metrics: TrainingMetrics;
  dataset: Record<string, number | string>;
}

export interface EnrolledObject {
  id: number;
  object_id: number;
  name: string;
  label: string | null;
  bank_dim: number;
  threshold: number;
  image_count: number;
  created_at: string;
  observations: number;
  thumbnail: string | null;
  meta: Record<string, unknown>;
}

export interface TrainingStatus {
  active_model: TrainedModel | null;
  history: TrainedModel[];
  runs: Array<Record<string, unknown>>;
  enrolled: EnrolledObject[];
  corpus: { observations: number; embedded_observations: number; objects: number };
  defaults: { high: number; low: number; source: string };
}

export interface SceneComposition {
  label: string;
  objects: number;
  observations: number;
  mean_confidence: number;
  mean_identity: number;
}

export interface SceneAnomaly {
  kind: string;
  severity: "high" | "medium" | "low";
  title: string;
  detail: string;
  object_ids: number[];
  evidence_object: number | null;
  metric: Record<string, number>;
}

export interface LayoutAnchor {
  object_id: number;
  name: string;
  label: string;
  zone: string | null;
  x: number;
  y: number;
  z: number;
  width: number;
  height: number;
  observed_at: string;
  confidence: number;
}

export interface LayoutData {
  anchors: LayoutAnchor[];
  session_id: number | null;
  camera: { model: string; fov_deg: number; depth_span: number };
  method: string;
  caveat: string;
}

export interface IntelligenceReport {
  generated_at: string;
  totals: { sessions: number; objects: number; observations: number; relations: number; anomalies: number };
  composition: SceneComposition[];
  zones: Array<{ zone: string; observations: number; objects: number }>;
  activity: Array<{ hour: number; observations: number }>;
  forecast: {
    available: boolean;
    method: string;
    days_observed?: number;
    recent_day_factor?: number;
    total_expected_tomorrow?: number;
    caveat: string;
    points: Array<{ hour: number; expected: number }>;
  };
  identity_health: {
    observations: number;
    confirmed: number;
    hypothesis: number;
    tentative: number;
    resolved_ratio: number;
    open_hypotheses: number;
    enrolled_objects: number;
    mean_identity_confidence: number;
  };
  recurrence: Array<{
    object_id: number;
    name: string;
    label: string;
    sessions: number;
    observations: number;
    confidence: number;
    first_seen: string;
    last_seen: string;
  }>;
  anomalies: SceneAnomaly[];
  layout: LayoutData;
  recent_sessions: Array<{
    id: number;
    name: string;
    source_type: string;
    started_at: string;
    status: string;
    observations: number;
  }>;
  empty: boolean;
}

export interface ExplanationSignal {
  name: string;
  value: number | string;
  reading: string;
}

export interface Explanation {
  object: {
    id: number;
    label: string;
    name: string;
    status: string;
    identity_confidence: number;
    observation_count: number;
    session_count: number;
    first_seen: string;
    last_seen: string;
  };
  verdict: {
    state: string;
    confidence: number;
    high_threshold: number | null;
    low_threshold: number | null;
    model_version: number | null;
    enrolled: boolean;
    enrollment_threshold: number | null;
  };
  signals: ExplanationSignal[];
  sources: Array<{ source: string; observations: number }>;
  sessions: number[];
  hypotheses: Array<{
    id: number;
    score: number;
    state: string;
    reason: string;
    created_at: string;
    resolved_at: string | null;
    candidate: string;
  }>;
  relations: Array<{
    predicate: string;
    state: string;
    confidence: number;
    occurrences: number;
    target: string | null;
  }>;
  evidence: Array<{
    observation_id: number;
    observed_at: string;
    confidence: number;
    identity_confidence: number;
    identity_state: string;
    zone: string | null;
    image: string | null;
  }>;
  caveats: string[];
}

export interface SearchMatch {
  observation_id: number;
  object_id: number;
  name: string;
  label: string;
  zone: string | null;
  observed_at: string;
  confidence: number;
  identity_confidence: number;
  identity_state: string;
  image: string | null;
}

export interface SearchResult {
  query: string;
  interpreted: boolean;
  filters: {
    labels: string[];
    zones: string[];
    time_window: string | null;
    identity_state: string | null;
    free_text: string | null;
  };
  total: number;
  matches: SearchMatch[];
  note: string;
}

export interface TimelineData {
  events: AtlasEvent[];
  days: Array<{ date: string; events: number; appear: number; disappear: number; move: number; other: number }>;
  observations: Array<{ day: string; n: number; objects: number }>;
}

export interface SpatialData {
  relations: Relation[];
  objects: AtlasObject[];
  verified: number;
  estimated: number;
}

export interface LiveSession {
  session_id: number;
  processed_frames: number;
  objects: number;
  duration_sec: number;
}

export interface LiveFrameResponse {
  session_id: number;
  processed_frames: number;
  objects: number;
  outcome: {
    frame_index: number;
    t_sec: number;
    processed: boolean;
    detections: number;
    new_observations: number[];
    changes: Array<{
      kind: string;
      object_id: number | null;
      label: string;
      description: string;
      confidence: number;
      severity: string;
    }>;
    boxes: Array<{
      object_id: number;
      label: string;
      name: string;
      box: [number, number, number, number];
      confidence: number;
      identity_confidence: number;
      identity_state: string;
      zone: string;
    }>;
  };
}

export interface BillingStatus {
  enabled: boolean;
  entitled: boolean;
  email: string | null;
  status: string | null;
  current_period_end: string | null;
  price_label: string;
}

export interface BillingConfig {
  enabled: boolean;
  configured: boolean;
  price_label: string;
  origin: string;
  mode: string;
  provider: string;
}

// ---------------------------------------------------------------------------
// transport
// ---------------------------------------------------------------------------
async function request<T>(path: string, init?: RequestInit): Promise<T> {
  const response = await fetch(`${BASE}${path}`, {
    headers: typeof init?.body === "string" ? { "Content-Type": "application/json" } : undefined,
    ...init,
  });
  if (!response.ok) {
    let detail = `${response.status} ${response.statusText}`;
    try {
      const payload = (await response.json()) as { detail?: string };
      if (payload.detail) detail = payload.detail;
    } catch {
      /* non-JSON error body */
    }
    throw new Error(detail);
  }
  return (await response.json()) as T;
}

export const mediaUrl = (path: string | null | undefined): string | null =>
  path ? `${BASE}/media/${path.replace(/^\/+/, "")}` : null;

export const api = {
  billingStatus: () => request<BillingStatus>("/api/billing/status"),
  billingConfig: () => request<BillingConfig>("/api/billing/config"),
  billingCheckout: () => request<{ url: string }>("/api/billing/checkout", { method: "POST" }),
  billingSession: (sessionId: string) =>
    request<BillingStatus>(`/api/billing/session?session_id=${encodeURIComponent(sessionId)}`),
  status: () => request<Status>("/api/status"),
  graph: () => request<Graph>("/api/graph"),
  objects: (search?: string) =>
    request<{ objects: AtlasObject[] }>(`/api/objects?limit=300${search ? `&search=${encodeURIComponent(search)}` : ""}`),
  object: (id: number) =>
    request<{
      object: AtlasObject;
      observations: Observation[];
      relations: Relation[];
      events: AtlasEvent[];
    }>(`/api/objects/${id}`),
  sessions: () => request<{ sessions: SessionRow[] }>("/api/sessions?limit=50"),
  timeline: (days = 30) => request<TimelineData>(`/api/timeline?days=${days}`),
  spatial: () => request<SpatialData>("/api/spatial"),
  ask: (question: string) =>
    request<Answer>("/api/ask", { method: "POST", body: JSON.stringify({ question }) }),
  hypotheses: () =>
    request<{ hypotheses: Hypothesis[] }>("/api/hypotheses?state=open"),
  resolveHypothesis: (id: number, action: "accept" | "reject" | "keep", reason?: string) =>
    request<{ hypothesis_id: number; state: string; merged: boolean }>(
      `/api/hypotheses/${id}/resolve`,
      { method: "POST", body: JSON.stringify({ action, reason }) }
    ),
  audit: () => request<{ audit: Array<Record<string, unknown>> }>("/api/audit?limit=60"),
  evalRuns: () => request<{ runs: EvalRun[] }>("/api/eval/runs?limit=10"),
  intelligence: () => request<IntelligenceReport>("/api/intelligence"),
  explain: (objectId: number) => request<Explanation>(`/api/objects/${objectId}/explain`),
  search: (query: string, limit = 40) =>
    request<SearchResult>("/api/search", {
      method: "POST",
      body: JSON.stringify({ query, limit }),
    }),
  training: () => request<TrainingStatus>("/api/training"),
  train: (params?: Record<string, number | boolean>) =>
    request<{ job_id: string }>("/api/train", {
      method: "POST",
      body: JSON.stringify(params ?? {}),
    }),
  enroll: (name: string, files: File[], label?: string) => {
    const form = new FormData();
    form.append("name", name);
    if (label) form.append("label", label);
    files.forEach((file) => form.append("files", file));
    return request<{ job_id: string }>("/api/enroll", { method: "POST", body: form });
  },
  removeEnrollment: (objectId: number) =>
    request<{ removed: boolean }>(`/api/enrolled/${objectId}`, { method: "DELETE" }),
  evalRun: (frameStride = 4) =>
    request<{ job_id: string }>("/api/eval/run", {
      method: "POST",
      body: JSON.stringify({ include_baselines: true, frame_stride: frameStride }),
    }),
  demo: (overwrite = true) =>
    request<{ job_id: string }>("/api/ingest/demo", {
      method: "POST",
      body: JSON.stringify({ overwrite }),
    }),
  job: (id: string) => request<Job>(`/api/jobs/${id}`),
  liveStart: (name?: string) =>
    request<{ session_id: number; status: string }>("/api/live/start", {
      method: "POST",
      body: JSON.stringify({ name }),
    }),
  liveFrame: (sessionId: number, image: string) =>
    request<LiveFrameResponse>(`/api/live/frame?session_id=${sessionId}`, {
      method: "POST",
      body: JSON.stringify({ image }),
    }),
  liveStop: (sessionId: number) =>
    request<Record<string, unknown>>(`/api/live/stop?session_id=${sessionId}`, { method: "POST" }),
};

// ---------------------------------------------------------------------------
// hooks
// ---------------------------------------------------------------------------
export interface ApiState<T> {
  data: T | null;
  error: string | null;
  loading: boolean;
  reload: () => void;
}

export function useApi<T>(
  loader: () => Promise<T>,
  deps: unknown[] = [],
  intervalMs = 0,
  enabled = true
): ApiState<T> {
  const [data, setData] = useState<T | null>(null);
  const [error, setError] = useState<string | null>(null);
  const [loading, setLoading] = useState(true);
  const [nonce, setNonce] = useState(0);
  const loaderRef = useRef(loader);
  loaderRef.current = loader;

  useEffect(() => {
    let cancelled = false;
    // A gated dashboard must not hammer routes that will answer 402.
    if (!enabled) {
      setLoading(false);
      return;
    }
    const run = async () => {
      try {
        const result = await loaderRef.current();
        if (!cancelled) {
          setData(result);
          setError(null);
        }
      } catch (err) {
        if (!cancelled) setError(err instanceof Error ? err.message : String(err));
      } finally {
        if (!cancelled) setLoading(false);
      }
    };
    void run();
    if (intervalMs > 0) {
      const timer = setInterval(run, intervalMs);
      return () => {
        cancelled = true;
        clearInterval(timer);
      };
    }
    return () => {
      cancelled = true;
    };
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [...deps, nonce, intervalMs, enabled]);

  const reload = useCallback(() => setNonce((value) => value + 1), []);
  return { data, error, loading, reload };
}

export async function waitForJob(
  jobId: string,
  onUpdate?: (job: Job) => void,
  timeoutMs = 15 * 60 * 1000
): Promise<Job> {
  const started = Date.now();
  for (;;) {
    const job = await api.job(jobId);
    onUpdate?.(job);
    if (job.status === "done" || job.status === "error") return job;
    if (Date.now() - started > timeoutMs) throw new Error("job timed out");
    await new Promise((resolve) => setTimeout(resolve, 1500));
  }
}

export function formatTime(iso: string | null | undefined): string {
  if (!iso) return "—";
  const parsed = new Date(iso);
  if (Number.isNaN(parsed.getTime())) return iso;
  return parsed.toLocaleString(undefined, {
    year: "numeric",
    month: "short",
    day: "2-digit",
    hour: "2-digit",
    minute: "2-digit",
  });
}

export function relativeTime(iso: string | null | undefined): string {
  if (!iso) return "—";
  const then = new Date(iso).getTime();
  if (Number.isNaN(then)) return iso;
  const seconds = Math.round((Date.now() - then) / 1000);
  if (Math.abs(seconds) < 60) return `${seconds}s ago`;
  const minutes = Math.round(seconds / 60);
  if (Math.abs(minutes) < 60) return `${minutes}m ago`;
  const hours = Math.round(minutes / 60);
  if (Math.abs(hours) < 48) return `${hours}h ago`;
  return `${Math.round(hours / 24)}d ago`;
}
