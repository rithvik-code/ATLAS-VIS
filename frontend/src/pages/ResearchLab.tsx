import { useState } from "react";
import { api, formatTime, useApi, waitForJob, type EvalApproach, type EvalRun } from "../lib/api";
import { Badge, Empty, ErrorNote, Glass, SectionHeader, Spinner, cx } from "../components/ui";

const DATASETS = [
  {
    name: "ATLAS synthetic demo (bundled)",
    role: "Detection, identity, change and QA scoring in this dashboard",
    access: "Generated locally, deterministic",
    licence: "Created by this project; no third-party data",
  },
  {
    name: "Ego4D / EgoTracks",
    role: "Egocentric tracking and episodic memory research",
    access: "Registration + signed Ego4D licence agreement",
    licence: "Ego4D License Agreement (non-commercial research)",
  },
  {
    name: "EgoSchema",
    role: "Long-form video question answering benchmark",
    access: "Download after accepting terms",
    licence: "Non-commercial research use; see dataset page",
  },
  {
    name: "EPIC-KITCHENS-100",
    role: "Action and object recognition in kitchens",
    access: "Public download",
    licence: "CC BY-NC 4.0 (as stated by the authors)",
  },
  {
    name: "HOI4D",
    role: "Hand-object interaction with 4D annotation",
    access: "Public download",
    licence: "Research use; see repository terms",
  },
];

const METRIC_NOTES = [
  ["Detection P/R/F1", "Greedy IoU ≥ 0.5 matching per sampled frame against ground-truth boxes."],
  ["Identity purity", "For each remembered identity, the share of its matched observations that agree on the ground-truth object."],
  ["ID switches", "How often the identity assigned to one ground-truth object changes along its timeline; lower is better."],
  ["Change detection", "Events matched to ground-truth appearances/disappearances/moves by kind and label within ±5 s."],
  ["Recall@5", "Held-out observation embeddings that retrieve another record of the same ground-truth object in the top 5."],
  ["Latency", "Measured milliseconds per processed frame on this machine, CPU only."],
];

function pct(value: number): string {
  return `${(value * 100).toFixed(1)}%`;
}

function best(values: number[], higherIsBetter = true): number {
  if (values.length === 0) return Number.NaN;
  return higherIsBetter ? Math.max(...values) : Math.min(...values);
}

function ApproachTable({ approaches }: { approaches: EvalApproach[] }) {
  const f1 = approaches.map((item) => item.detection.f1);
  const purity = approaches.map((item) => item.identity.mean_purity);
  const switches = approaches.map((item) => item.identity.id_switches);
  const change = approaches.map((item) => item.change_detection.f1);
  const recall = approaches.map((item) => item.retrieval_recall_at_5);
  const latency = approaches.map((item) => item.latency_ms_per_frame.median);

  const cell = (value: string, isBest: boolean) => (
    <td className={cx("px-3 py-2.5 text-right mono text-[11px]", isBest ? "text-cyan" : "text-slate-300")}>
      {value}
    </td>
  );

  return (
    <div className="overflow-x-auto">
      <table className="w-full min-w-[760px] border-collapse text-left">
        <thead>
          <tr className="border-b border-white/10 text-[10px] uppercase tracking-[0.12em] text-slate-500">
            <th className="px-3 py-2 font-medium">approach</th>
            <th className="px-3 py-2 text-right font-medium">det f1</th>
            <th className="px-3 py-2 text-right font-medium">det iou</th>
            <th className="px-3 py-2 text-right font-medium">purity</th>
            <th className="px-3 py-2 text-right font-medium">id switches</th>
            <th className="px-3 py-2 text-right font-medium">change f1</th>
            <th className="px-3 py-2 text-right font-medium">recall@5</th>
            <th className="px-3 py-2 text-right font-medium">ms / frame</th>
            <th className="px-3 py-2 text-right font-medium">evidence</th>
          </tr>
        </thead>
        <tbody>
          {approaches.map((item) => (
            <tr key={item.approach} className="border-b border-white/5">
              <td className="px-3 py-2.5">
                <div className="text-[12px] font-medium text-white">
                  {item.approach === "atlas_memory" ? "ATLAS object memory" : item.approach.replace(/_/g, " ")}
                </div>
                <div className="text-[10px] text-slate-500">
                  {item.identity.identities} identities · {item.storage.retained_observations} retained
                </div>
              </td>
              {cell(pct(item.detection.f1), item.detection.f1 === best(f1))}
              {cell(item.detection.mean_iou.toFixed(3), item.detection.mean_iou === best(approaches.map((a) => a.detection.mean_iou)))}
              {cell(pct(item.identity.mean_purity), item.identity.mean_purity === best(purity))}
              {cell(String(item.identity.id_switches), item.identity.id_switches === best(switches, false))}
              {cell(pct(item.change_detection.f1), item.change_detection.f1 === best(change))}
              {cell(pct(item.retrieval_recall_at_5), item.retrieval_recall_at_5 === best(recall))}
              {cell(item.latency_ms_per_frame.median.toFixed(1), item.latency_ms_per_frame.median === best(latency, false))}
              <td className="px-3 py-2.5 text-right mono text-[11px] text-slate-400">
                {item.storage.embedding_kb.toFixed(0)} KB
              </td>
            </tr>
          ))}
        </tbody>
      </table>
    </div>
  );
}

function TrainingPanel() {
  const training = useApi(() => api.training(), [], 20000);
  const [busy, setBusy] = useState<string | null>(null);
  const [error, setError] = useState<string | null>(null);
  const [note, setNote] = useState<string | null>(null);
  const [name, setName] = useState("");
  const [label, setLabel] = useState("");
  const [files, setFiles] = useState<File[]>([]);

  const model = training.data?.active_model ?? null;
  const metrics = model?.metrics ?? null;
  const held = metrics?.identity.held_out ?? null;
  const selection = metrics?.identity.selection ?? null;

  const runTraining = async () => {
    setError(null);
    setNote(null);
    setBusy("training");
    try {
      const { job_id } = await api.train({});
      const job = await waitForJob(job_id, undefined, 10 * 60 * 1000);
      if (job.status === "error") throw new Error(job.error ?? "training failed");
      const result = job.result as { model_version?: number } | null;
      setNote(`Model v${result?.model_version ?? "?"} trained and activated.`);
      training.reload();
    } catch (err) {
      setError(err instanceof Error ? err.message : String(err));
    } finally {
      setBusy(null);
    }
  };

  const submitEnroll = async () => {
    if (!name.trim() || files.length === 0) {
      setError("Give the object a name and at least one photo.");
      return;
    }
    setError(null);
    setNote(null);
    setBusy("enroll");
    try {
      const { job_id } = await api.enroll(name.trim(), files, label.trim() || undefined);
      const job = await waitForJob(job_id, undefined, 5 * 60 * 1000);
      if (job.status === "error") throw new Error(job.error ?? "enrollment failed");
      const result = job.result as { name?: string; prototypes?: number; threshold?: number } | null;
      setNote(
        `Enrolled “${result?.name ?? name}” with ${result?.prototypes ?? 0} prototypes; accept threshold ${(
          (result?.threshold ?? 0) * 100
        ).toFixed(1)}%.`
      );
      setName("");
      setLabel("");
      setFiles([]);
      training.reload();
    } catch (err) {
      setError(err instanceof Error ? err.message : String(err));
    } finally {
      setBusy(null);
    }
  };

  const remove = async (objectId: number) => {
    setError(null);
    try {
      await api.removeEnrollment(objectId);
      training.reload();
    } catch (err) {
      setError(err instanceof Error ? err.message : String(err));
    }
  };

  const rows: Array<[string, string, string]> = held
    ? [
        [
          "decision accuracy",
          pct(held.baseline.decision_accuracy),
          pct(held.trained.decision_accuracy),
        ],
        ["recall (same object)", pct(held.baseline.recall), pct(held.trained.recall)],
        [
          "silent false merges",
          pct(held.baseline.false_merge_rate),
          pct(held.trained.false_merge_rate),
        ],
      ]
    : [];

  return (
    <Glass>
      <SectionHeader
        eyebrow="training"
        title="Learned identity model"
        subtitle="The similarity function and its decision thresholds are fitted here, not hand-set. Everything below is scored on objects the model never saw."
        actions={
          <div className="flex items-center gap-2">
            {model ? <Badge tone="mint">v{model.version} active</Badge> : <Badge tone="amber">defaults</Badge>}
            <button className="btn-primary text-xs" onClick={() => void runTraining()} disabled={busy !== null}>
              {busy === "training" ? "Training…" : "Train model"}
            </button>
          </div>
        }
      />

      {error ? <ErrorNote message={error} /> : null}
      {note ? (
        <div className="mb-3 rounded-xl border border-mint/30 bg-mint/5 px-3 py-2 text-[11px] text-mint">
          {note}
        </div>
      ) : null}

      {!model ? (
        <p className="text-[12px] leading-relaxed text-slate-400">
          ATLAS is running on its hand-set cosine thresholds ({training.data?.defaults.high} /{" "}
          {training.data?.defaults.low}). Train the model to fit a projection on labelled object views and
          calibrate the thresholds against measured evidence. Takes about 20 seconds on CPU.
        </p>
      ) : null}

      {held ? (
        <div className="grid gap-4 lg:grid-cols-[1.1fr_1fr]">
          <div>
            <table className="w-full border-collapse text-[11px]">
              <thead>
                <tr className="border-b border-white/10 text-[9px] uppercase tracking-wider text-slate-500">
                  <th className="px-2 py-1.5 text-left font-medium">pair decision</th>
                  <th className="px-2 py-1.5 text-right font-medium">before</th>
                  <th className="px-2 py-1.5 text-right font-medium">trained</th>
                </tr>
              </thead>
              <tbody>
                {rows.map(([term, before, after]) => (
                  <tr key={term} className="border-b border-white/5">
                    <td className="px-2 py-2 text-slate-300">{term}</td>
                    <td className="px-2 py-2 text-right mono text-slate-500">{before}</td>
                    <td className="px-2 py-2 text-right mono text-cyan">{after}</td>
                  </tr>
                ))}
              </tbody>
            </table>
            <p className="mt-2 text-[10px] leading-relaxed text-slate-500">
              {held.split}. {held.trained.positives + held.trained.negatives} object pairs · projection{" "}
              <span className="mono text-slate-400">{selection?.metric}</span> · thresholds{" "}
              <span className="mono text-slate-400">{(model?.high ?? 0).toFixed(3)}</span> /{" "}
              <span className="mono text-slate-400">{(model?.low ?? 0).toFixed(3)}</span>.
            </p>
          </div>
          <div className="space-y-2 text-[11px]">
            <div className="flex items-center justify-between rounded-xl border border-white/10 bg-black/20 px-3 py-2">
              <span className="text-slate-400">class head · held-out</span>
              <span className="mono text-mint">{pct(metrics?.classes.held_out_accuracy ?? 0)}</span>
            </div>
            <div className="flex items-center justify-between rounded-xl border border-white/10 bg-black/20 px-3 py-2">
              <span className="text-slate-400">projection</span>
              <span className="mono text-slate-300">
                {metrics?.model.metric} · {model?.dim ?? 0}d → {model?.rank || "diag"}
              </span>
            </div>
            <div className="flex items-center justify-between rounded-xl border border-white/10 bg-black/20 px-3 py-2">
              <span className="text-slate-400">train / calib / test instances</span>
              <span className="mono text-slate-300">
                {metrics?.dataset.train_instances} / {metrics?.dataset.calibration_instances} /{" "}
                {metrics?.dataset.test_instances}
              </span>
            </div>
            <p className="text-[10px] leading-relaxed text-slate-500">
              The class head is closed-set: {metrics?.classes.classes.join(", ")}. It only names these
              classes, and only when its confidence is high. Training reduces error on held-out objects —
              it cannot make a vision system error-free.
            </p>
          </div>
        </div>
      ) : null}

      {selection ? (
        <details className="mt-3 rounded-xl border border-white/10 bg-black/20 p-3">
          <summary className="cursor-pointer text-[11px] text-slate-300">
            Candidate projections ({selection.candidates.length}) · selected by out-of-fold accuracy
          </summary>
          <table className="mt-2 w-full border-collapse text-[11px]">
            <thead>
              <tr className="text-[9px] uppercase tracking-wider text-slate-500">
                <th className="px-2 py-1 text-left font-medium">candidate</th>
                <th className="px-2 py-1 text-right font-medium">accuracy</th>
                <th className="px-2 py-1 text-right font-medium">false merges</th>
                <th className="px-2 py-1 text-right font-medium">recall</th>
                <th className="px-2 py-1 text-right font-medium">threshold</th>
              </tr>
            </thead>
            <tbody>
              {selection.candidates.map((candidate) => (
                <tr
                  key={candidate.candidate}
                  className={cx(
                    "border-t border-white/5",
                    candidate.candidate === selection.metric ? "text-cyan" : "text-slate-400"
                  )}
                >
                  <td className="px-2 py-1.5">{candidate.candidate}</td>
                  <td className="px-2 py-1.5 text-right mono">{pct(candidate.selection_accuracy)}</td>
                  <td className="px-2 py-1.5 text-right mono">{pct(candidate.selection_false_merge_rate)}</td>
                  <td className="px-2 py-1.5 text-right mono">{pct(candidate.selection_recall)}</td>
                  <td className="px-2 py-1.5 text-right mono">{candidate.high.toFixed(3)}</td>
                </tr>
              ))}
            </tbody>
          </table>
        </details>
      ) : null}

      <div className="mt-4 rounded-xl border border-white/10 bg-black/20 p-3">
        <div className="text-[11px] font-medium text-slate-200">Teach ATLAS one of your objects</div>
        <p className="mt-1 text-[10px] leading-relaxed text-slate-500">
          Upload 2–6 photos of the same object from different angles. ATLAS picks the object out of each
          photo, builds a multi-view prototype bank, and sets its accept threshold above everything else in
          memory. After that it recognises the object by the name you gave it, across sessions.
        </p>
        <div className="mt-2 flex flex-wrap items-center gap-2">
          <input
            className="field w-44 py-1.5 text-[11px]"
            placeholder="name (e.g. my mug)"
            value={name}
            onChange={(event) => setName(event.target.value)}
          />
          <input
            className="field w-32 py-1.5 text-[11px]"
            placeholder="label (cup)"
            value={label}
            onChange={(event) => setLabel(event.target.value)}
          />
          <input
            type="file"
            accept="image/*"
            multiple
            className="text-[11px] text-slate-400"
            onChange={(event) => setFiles(Array.from(event.target.files ?? []))}
          />
          <button
            className="btn-primary text-xs"
            onClick={() => void submitEnroll()}
            disabled={busy !== null}
          >
            {busy === "enroll" ? "Learning…" : "Enroll object"}
          </button>
        </div>
        {training.data?.enrolled.length ? (
          <div className="mt-3 space-y-1">
            {training.data.enrolled.map((item) => (
              <div
                key={item.id}
                className="flex items-center justify-between rounded-lg border border-white/10 px-2 py-1.5 text-[11px]"
              >
                <span className="text-slate-300">
                  {item.name}
                  <span className="ml-2 mono text-[10px] text-slate-500">
                    {item.image_count} photos · {item.observations} sightings · threshold{" "}
                    {(item.threshold * 100).toFixed(0)}%
                  </span>
                </span>
                <button
                  className="text-[10px] text-rose/80 hover:text-rose"
                  onClick={() => void remove(item.object_id)}
                >
                  remove
                </button>
              </div>
            ))}
          </div>
        ) : (
          <p className="mt-2 text-[10px] text-slate-600">No objects enrolled yet.</p>
        )}
      </div>
    </Glass>
  );
}

export default function ResearchLab() {
  const runs = useApi(() => api.evalRuns(), [], 30000);
  const [running, setRunning] = useState(false);
  const [jobStatus, setJobStatus] = useState<string | null>(null);
  const [error, setError] = useState<string | null>(null);
  const [stride, setStride] = useState(4);

  const latest: EvalRun | undefined = runs.data?.runs[0];
  const results = latest?.results ?? null;

  const runEvaluation = async () => {
    setError(null);
    setRunning(true);
    setJobStatus("queued");
    try {
      const { job_id } = await api.evalRun(stride);
      const job = await waitForJob(job_id, (current) => setJobStatus(current.status), 25 * 60 * 1000);
      if (job.status === "error") throw new Error(job.error ?? "evaluation failed");
      runs.reload();
    } catch (err) {
      setError(err instanceof Error ? err.message : String(err));
    } finally {
      setRunning(false);
      setJobStatus(null);
    }
  };

  return (
    <div className="space-y-5">
      <SectionHeader
        eyebrow="research lab"
        title="Measured, not asserted"
        subtitle="Three approaches run over identical frames with identical detection and embedding code, so the comparison isolates the memory design."
        actions={
          <div className="flex flex-wrap items-center gap-2">
            <select
              className="field w-40 py-1.5 text-[11px]"
              value={stride}
              onChange={(event) => setStride(Number(event.target.value))}
              aria-label="Frame stride"
            >
              <option value={2}>every 2nd frame</option>
              <option value={4}>every 4th frame</option>
              <option value={6}>every 6th frame</option>
            </select>
            <button className="btn-primary text-xs" onClick={() => void runEvaluation()} disabled={running}>
              {running ? "Running evaluation…" : "Run evaluation"}
            </button>
          </div>
        }
      />

      <TrainingPanel />

      {error ? <ErrorNote message={error} /> : null}
      {running ? (
        <Glass className="flex items-center justify-between">
          <Spinner label={`Evaluation ${jobStatus ?? "running"} · this re-ingests 3 scenes for each approach`} />
          <span className="text-[11px] text-slate-500">CPU only · no cloud calls</span>
        </Glass>
      ) : null}

      {runs.error ? <ErrorNote message={runs.error} onRetry={runs.reload} /> : null}
      {runs.loading && !runs.data ? <Spinner label="Loading evaluation runs…" /> : null}

      {!runs.loading && !latest ? (
        <Empty
          title="No evaluation run yet"
          description="Running the evaluation ingests the three demo scenes with ATLAS and both baselines, then scores detection, identity, change detection and retrieval. It takes a few minutes on CPU."
          action={
            <button className="btn-primary" onClick={() => void runEvaluation()}>
              Run the evaluation
            </button>
          }
        />
      ) : null}

      {results ? (
        <>
          <Glass>
            <div className="flex flex-wrap items-center gap-2">
              <Badge tone="cyan">{results.dataset}</Badge>
              <Badge tone="slate">stride {results.frame_stride}</Badge>
              <Badge tone="slate">{results.embedder}</Badge>
              <Badge tone="slate">{results.embedding_dim}-d</Badge>
              <Badge tone="slate">{results.detector}</Badge>
              <span className="ml-auto text-[11px] text-slate-500">
                {formatTime(results.created_at)} · {results.duration_sec.toFixed(0)} s wall
              </span>
            </div>
            <div className="mt-4">
              <ApproachTable approaches={results.approaches} />
            </div>
            <p className="mt-3 text-[11px] leading-relaxed text-slate-500">
              Best value per column is highlighted. ATLAS trades storage and latency for persistent
              identity, explicit uncertainty and change semantics; the baselines are faster and smaller
              but cannot re-identify across sessions or report ambiguity.
            </p>
          </Glass>

          <div className="grid gap-4 xl:grid-cols-2">
            <Glass>
              <SectionHeader title="Per-scene breakdown" subtitle="Where each approach loses or gains." />
              <div className="space-y-2">
                {results.approaches.map((approach) => (
                  <details key={approach.approach} className="rounded-xl border border-white/10 bg-black/20 p-3">
                    <summary className="cursor-pointer text-[12px] font-medium text-slate-200">
                      {approach.approach === "atlas_memory" ? "ATLAS object memory" : approach.approach.replace(/_/g, " ")}
                      <span className="ml-2 mono text-[10px] text-slate-500">
                        {approach.per_scene.length} scenes · {approach.wall_sec.toFixed(1)} s
                      </span>
                    </summary>
                    <table className="mt-2 w-full border-collapse text-[11px]">
                      <thead>
                        <tr className="text-[9px] uppercase tracking-wider text-slate-500">
                          <th className="text-left font-medium">scene</th>
                          <th className="text-right font-medium">det f1</th>
                          <th className="text-right font-medium">purity</th>
                          <th className="text-right font-medium">switches</th>
                          <th className="text-right font-medium">change f1</th>
                        </tr>
                      </thead>
                      <tbody>
                        {approach.per_scene.map((scene) => (
                          <tr key={scene.scene} className="border-t border-white/5">
                            <td className="py-1.5 text-slate-300">{scene.scene}</td>
                            <td className="py-1.5 text-right mono text-slate-300">{pct(scene.detection.f1)}</td>
                            <td className="py-1.5 text-right mono text-slate-300">{pct(scene.identity.purity)}</td>
                            <td className="py-1.5 text-right mono text-slate-300">{scene.identity.id_switches}</td>
                            <td className="py-1.5 text-right mono text-slate-300">{pct(scene.events.f1)}</td>
                          </tr>
                        ))}
                      </tbody>
                    </table>
                  </details>
                ))}
              </div>
            </Glass>

            <Glass>
              <SectionHeader
                title="Question answering"
                subtitle="Fixed questions scored against known visibility windows in the demo sessions."
                actions={results.qa ? <Badge tone="mint">{pct(results.qa.accuracy)}</Badge> : undefined}
              />
              {results.qa ? (
                <>
                  <table className="w-full border-collapse text-[11px]">
                    <thead>
                      <tr className="text-[9px] uppercase tracking-wider text-slate-500">
                        <th className="text-left font-medium">question</th>
                        <th className="text-left font-medium">expected</th>
                        <th className="text-right font-medium">result</th>
                      </tr>
                    </thead>
                    <tbody>
                      {results.qa.checks.map((check) => (
                        <tr key={check.question} className="border-t border-white/5 align-top">
                          <td className="py-2 pr-3 text-slate-300">{check.question}</td>
                          <td className="py-2 pr-3 text-slate-500">{check.expected}</td>
                          <td className="py-2 text-right">
                            <span className={cx("mono text-[10px]", check.pass ? "text-mint" : "text-rose")}>
                              {check.pass ? "pass" : "fail"}
                            </span>
                          </td>
                        </tr>
                      ))}
                    </tbody>
                  </table>
                  <p className="mt-2 text-[10px] text-slate-500">{results.qa.note}</p>
                </>
              ) : (
                <p className="text-sm text-slate-500">
                  QA scoring needs the demo sessions in the main database. Seed the demo memory, then run
                  the evaluation.
                </p>
              )}
            </Glass>
          </div>

          <div className="grid gap-4 xl:grid-cols-2">
            <Glass>
              <SectionHeader title="Metric definitions" subtitle="How each number is computed." />
              <dl className="space-y-2 text-[11px]">
                {METRIC_NOTES.map(([term, description]) => (
                  <div key={term} className="grid grid-cols-[130px_1fr] gap-3">
                    <dt className="text-slate-300">{term}</dt>
                    <dd className="text-slate-500">{description}</dd>
                  </div>
                ))}
                {Object.entries(results.metric_definitions).map(([term, description]) => (
                  <div key={term} className="grid grid-cols-[130px_1fr] gap-3">
                    <dt className="mono text-[10px] text-slate-400">{term}</dt>
                    <dd className="text-slate-500">{description}</dd>
                  </div>
                ))}
              </dl>
            </Glass>

            <Glass>
              <SectionHeader title="Limitations" subtitle="Read before quoting any number." />
              <ul className="space-y-1.5 text-[11px] leading-relaxed text-amber/90">
                {results.limitations.map((limitation) => (
                  <li key={limitation}>• {limitation}</li>
                ))}
              </ul>
              <div className="mt-3 rounded-xl border border-white/10 bg-black/20 p-3 text-[11px] leading-relaxed text-slate-500">
                The comparison uses the same CPU detector for every approach. With YOLO enabled the
                absolute detection numbers change, but the memory-design differences remain: identity
                persistence, hypothesis handling and change semantics are independent of the detector.
              </div>
            </Glass>
          </div>

          <Glass>
            <SectionHeader
              title="Datasets and licences"
              subtitle="Nothing external is bundled. These are the datasets the research direction targets and the terms you must accept to use them."
            />
            <div className="overflow-x-auto">
              <table className="w-full min-w-[720px] border-collapse text-left text-[11px]">
                <thead>
                  <tr className="border-b border-white/10 text-[9px] uppercase tracking-wider text-slate-500">
                    <th className="px-2 py-2 font-medium">dataset</th>
                    <th className="px-2 py-2 font-medium">role</th>
                    <th className="px-2 py-2 font-medium">access</th>
                    <th className="px-2 py-2 font-medium">licence</th>
                  </tr>
                </thead>
                <tbody>
                  {DATASETS.map((dataset) => (
                    <tr key={dataset.name} className="border-b border-white/5">
                      <td className="px-2 py-2 text-slate-200">{dataset.name}</td>
                      <td className="px-2 py-2 text-slate-500">{dataset.role}</td>
                      <td className="px-2 py-2 text-slate-500">{dataset.access}</td>
                      <td className="px-2 py-2 text-slate-500">{dataset.licence}</td>
                    </tr>
                  ))}
                </tbody>
              </table>
            </div>
            <p className="mt-2 text-[10px] text-slate-600">
              Licence summaries are provided for orientation only; always confirm the current terms with
              the dataset authors before use.
            </p>
          </Glass>
        </>
      ) : null}
    </div>
  );
}
