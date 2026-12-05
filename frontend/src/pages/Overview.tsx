import { useState } from "react";
import {
  api,
  formatTime,
  relativeTime,
  useApi,
  waitForJob,
  type Graph,
  type GraphNode,
  type Status,
} from "../lib/api";
import type { PerfMode } from "../lib/theme";
import { MemoryNetwork } from "../components/MemoryNetwork";
import {
  Badge,
  Bar,
  Empty,
  ErrorNote,
  Glass,
  SectionHeader,
  Spinner,
  Stat,
  cx,
  kindTone,
} from "../components/ui";

type SectionId = "overview" | "live" | "memory" | "timeline" | "spatial" | "ask" | "research";

export default function Overview({
  status,
  loading,
  graph,
  mode,
  onSelect,
  onNavigate,
  refreshAll,
}: {
  status: Status | null;
  loading: boolean;
  graph: Graph;
  mode: PerfMode;
  onSelect: (node: GraphNode) => void;
  onNavigate: (section: SectionId) => void;
  refreshAll: () => void;
}) {
  const [jobState, setJobState] = useState<string | null>(null);
  const [jobError, setJobError] = useState<string | null>(null);
  const timeline = useApi(() => api.timeline(30), [], 30000);

  const stats = status?.stats;
  const events = timeline.data?.events.slice(0, 7) ?? [];
  const labelCounts = new Map<string, number>();
  for (const node of graph.nodes) {
    labelCounts.set(node.label, (labelCounts.get(node.label) ?? 0) + 1);
  }
  const labels = [...labelCounts.entries()].sort((a, b) => b[1] - a[1]).slice(0, 6);
  const maxEvent = Math.max(1, ...(stats?.event_kinds ?? []).map((item) => item.n));
  const hasMemory = (stats?.objects ?? 0) > 0;

  const seedDemo = async () => {
    setJobError(null);
    setJobState("queued");
    try {
      const { job_id } = await api.demo(true);
      const job = await waitForJob(job_id, (current) => setJobState(current.status));
      if (job.status === "error") throw new Error(job.error ?? "seeding failed");
      setJobState("done");
      refreshAll();
      timeline.reload();
    } catch (error) {
      setJobError(error instanceof Error ? error.message : String(error));
      setJobState(null);
    }
  };

  if (loading && !status) {
    return (
      <Glass className="flex h-72 items-center justify-center">
        <Spinner label="Connecting to ATLAS memory…" />
      </Glass>
    );
  }

  return (
    <div className="space-y-5">
      <Glass className="relative overflow-hidden p-0">
        <div className="grid gap-0 lg:grid-cols-[1.05fr_1fr]">
          <div className="relative z-10 p-6 md:p-8">
            <div className="flex flex-wrap items-center gap-2">
              <Badge tone="cyan">local-first</Badge>
              <Badge tone="violet">CPU capable</Badge>
              <Badge tone="mint">evidence backed</Badge>
              {status?.capabilities?.vlm_captioning ? <Badge tone="amber">vlm experimental</Badge> : null}
            </div>
            <h1 className="mt-5 text-3xl font-semibold leading-tight tracking-tight text-white md:text-[34px]">
              Persistent visual memory,
              <span className="bg-gradient-to-r from-cyan to-violet bg-clip-text text-transparent"> measured.</span>
            </h1>
            <p className="mt-3 max-w-xl text-sm leading-relaxed text-slate-400">
              ATLAS observes a space, keeps object identity with explicit uncertainty, stores the
              evidence for every claim, and answers questions only from what it actually saw.
            </p>

            <div className="mt-6 grid max-w-md grid-cols-3 gap-3">
              <div>
                <div className="label">memory span</div>
                <div className="mono mt-1 text-[11px] leading-tight text-slate-300">
                  {stats?.first_observation ? formatTime(stats.first_observation) : "—"}
                </div>
                <div className="mono text-[11px] leading-tight text-slate-500">
                  → {stats?.last_observation ? formatTime(stats.last_observation) : "—"}
                </div>
              </div>
              <div>
                <div className="label">mean identity</div>
                <div className="mono mt-1 text-[11px] text-slate-300">
                  {(stats?.mean_identity_confidence ?? 0).toFixed(3)}
                </div>
                <div className="mt-1.5 w-16">
                  <Bar value={stats?.mean_identity_confidence ?? 0} tone="mint" />
                </div>
              </div>
              <div>
                <div className="label">vector index</div>
                <div className="mono mt-1 text-[11px] text-slate-300">{status?.vector_backend ?? "—"}</div>
                <div className="mono text-[10px] text-slate-500">
                  {((stats?.embedding_bytes ?? 0) / 1024).toFixed(0)} KB
                </div>
              </div>
            </div>

            <div className="mt-6 flex flex-wrap gap-2">
              <button className="btn-primary" onClick={seedDemo} disabled={jobState === "queued" || jobState === "running"}>
                {jobState === "queued" || jobState === "running"
                  ? "Ingesting demo scenes…"
                  : hasMemory
                    ? "Rebuild demo memory"
                    : "Seed demo memory"}
              </button>
              <button className="btn-ghost" onClick={() => onNavigate("live")}>
                Open live observation
              </button>
              <button className="btn-ghost" onClick={() => onNavigate("ask")}>
                Ask a question
              </button>
            </div>
            {jobState === "done" ? (
              <p className="mt-3 text-[11px] text-mint">Demo memory rebuilt from real detections.</p>
            ) : null}
            {jobError ? <p className="mt-3 text-[11px] text-rose">{jobError}</p> : null}
          </div>

          <div className="relative min-h-[280px]">
            <div className="absolute inset-0">
              <MemoryNetwork
                graph={graph}
                mode={mode}
                selected={null}
                onSelect={onSelect}
                className="h-full w-full rounded-none border-0"
              />
            </div>
            <div className="pointer-events-none absolute right-4 top-4 rounded-lg border border-white/10 bg-black/50 px-3 py-2 text-right backdrop-blur">
              <div className="label">memory network</div>
              <div className="mono text-[11px] text-slate-300">
                {graph.nodes.length} nodes · {graph.links.length} edges
              </div>
            </div>
          </div>
        </div>
      </Glass>

      {stats ? (
        <div className="grid grid-cols-2 gap-3 md:grid-cols-3 xl:grid-cols-6">
          <Stat label="sessions" value={stats.sessions} hint="ingested observations" tone="cyan" />
          <Stat label="objects" value={stats.objects} hint="persistent identities" tone="violet" />
          <Stat label="evidence" value={stats.observations} hint="retained observations" tone="cyan" />
          <Stat label="events" value={stats.events} hint="object-level changes" tone="amber" />
          <Stat label="relations" value={stats.relations} hint="spatial graph edges" tone="mint" />
          <Stat
            label="hypotheses"
            value={stats.open_hypotheses}
            hint="never auto-merged"
            tone={stats.open_hypotheses ? "amber" : "slate"}
          />
        </div>
      ) : null}

      <div className="grid gap-4 xl:grid-cols-[1.25fr_1fr]">
        <Glass>
          <SectionHeader
            title="Recent change events"
            subtitle="Object-level changes after camera-motion compensation, each with supporting evidence."
            actions={
              <button className="btn-ghost text-xs" onClick={() => onNavigate("timeline")}>
                Open timeline
              </button>
            }
          />
          {timeline.loading && !timeline.data ? <Spinner /> : null}
          {timeline.error ? <ErrorNote message={timeline.error} onRetry={timeline.reload} /> : null}
          {!timeline.loading && events.length === 0 ? (
            <Empty
              title="No events yet"
              description="Change events appear after a session is ingested or recorded live."
              action={
                <button className="btn-primary" onClick={seedDemo}>
                  Seed demo memory
                </button>
              }
            />
          ) : (
            <ul className="divide-y divide-white/5">
              {events.map((event) => (
                <li key={event.id} className="flex items-start gap-3 py-3">
                  <span
                    className={cx(
                      "mt-1 h-1.5 w-1.5 shrink-0 rounded-full",
                      event.kind === "appear"
                        ? "bg-mint"
                        : event.kind === "disappear"
                          ? "bg-rose"
                          : event.kind === "move"
                            ? "bg-amber"
                            : "bg-violet"
                    )}
                  />
                  <div className="min-w-0 flex-1">
                    <div className="flex flex-wrap items-center gap-2">
                      <Badge tone={kindTone(event.kind)}>{event.kind}</Badge>
                      <span className="text-[11px] text-slate-500">{relativeTime(event.occurred_at)}</span>
                      <span className="mono text-[10px] text-slate-600">
                        conf {event.confidence.toFixed(2)}
                      </span>
                    </div>
                    <p className="mt-1 truncate text-[13px] text-slate-300" title={event.description}>
                      {event.description}
                    </p>
                    <p className="text-[10px] text-slate-500">{event.session ?? "—"}</p>
                  </div>
                </li>
              ))}
            </ul>
          )}
        </Glass>

        <div className="space-y-4">
          <Glass>
            <SectionHeader title="Event composition" subtitle="All recorded change kinds." />
            {(stats?.event_kinds ?? []).length === 0 ? (
              <p className="text-sm text-slate-500">No events recorded.</p>
            ) : (
              <div className="space-y-3">
                {(stats?.event_kinds ?? []).map((item) => (
                  <div key={item.kind}>
                    <div className="mb-1 flex items-center justify-between text-[11px]">
                      <span className="text-slate-300">{item.kind}</span>
                      <span className="mono text-slate-500">{item.n}</span>
                    </div>
                    <Bar value={item.n / maxEvent} tone={kindTone(item.kind)} />
                  </div>
                ))}
              </div>
            )}
          </Glass>

          <Glass>
            <SectionHeader title="Remembered classes" subtitle="Distinct identities per class." />
            {labels.length === 0 ? (
              <p className="text-sm text-slate-500">No objects yet.</p>
            ) : (
              <div className="flex flex-wrap gap-2">
                {labels.map(([label, count]) => (
                  <span key={label} className="chip">
                    <span className="text-slate-200">{label}</span>
                    <span className="mono text-cyan">{count}</span>
                  </span>
                ))}
              </div>
            )}
            <div className="mt-4 rounded-xl border border-white/10 bg-black/20 p-3 text-[11px] leading-relaxed text-slate-500">
              Counts are distinct remembered identities, not object instances in the scene. Ambiguous
              matches stay separate on purpose and appear as open hypotheses instead of being merged.
            </div>
          </Glass>
        </div>
      </div>
    </div>
  );
}
