import { useEffect, useState } from "react";
import {
  api,
  formatTime,
  relativeTime,
  useApi,
  type AtlasObject,
  type Hypothesis,
} from "../lib/api";
import {
  Badge,
  ConfidenceMeter,
  Empty,
  ErrorNote,
  EvidenceThumb,
  Glass,
  SectionHeader,
  Spinner,
  cx,
  kindTone,
  statusTone,
} from "../components/ui";

export default function VisualMemory({
  selectedId,
  onSelect,
}: {
  selectedId: number | null;
  onSelect: (id: number | null) => void;
  refreshAll: () => void;
}) {
  const [search, setSearch] = useState("");
  const [debounced, setDebounced] = useState("");
  const [lightbox, setLightbox] = useState<string | null>(null);
  const [resolving, setResolving] = useState<number | null>(null);
  const [actionError, setActionError] = useState<string | null>(null);

  useEffect(() => {
    const timer = setTimeout(() => setDebounced(search.trim()), 250);
    return () => clearTimeout(timer);
  }, [search]);

  const objects = useApi(() => api.objects(debounced || undefined), [debounced], 20000);
  const detail = useApi(
    () => (selectedId ? api.object(selectedId) : Promise.resolve(null)),
    [selectedId]
  );
  const hypotheses = useApi(() => api.hypotheses(), [], 20000);

  const list: AtlasObject[] = objects.data?.objects ?? [];
  const active = detail.data?.object ?? null;

  const resolve = async (hypothesis: Hypothesis, action: "accept" | "reject" | "keep") => {
    setResolving(hypothesis.id);
    setActionError(null);
    try {
      await api.resolveHypothesis(hypothesis.id, action, `manual ${action} from dashboard`);
      hypotheses.reload();
      objects.reload();
      if (selectedId) detail.reload();
    } catch (error) {
      setActionError(error instanceof Error ? error.message : String(error));
    } finally {
      setResolving(null);
    }
  };

  return (
    <div className="space-y-5">
      <SectionHeader
        eyebrow="visual memory"
        title="Objects ATLAS remembers"
        subtitle="Every identity is backed by retained evidence. Ambiguous matches stay separate and are surfaced as hypotheses."
        actions={
          <div className="relative">
            <input
              className="field w-64 pl-8"
              placeholder="Search labels or names…"
              value={search}
              onChange={(event) => setSearch(event.target.value)}
              aria-label="Search objects"
            />
            <svg
              className="pointer-events-none absolute left-2.5 top-2.5 h-4 w-4 text-slate-500"
              viewBox="0 0 24 24"
              fill="none"
              stroke="currentColor"
              strokeWidth="1.6"
            >
              <circle cx="11" cy="11" r="7" />
              <path d="m20 20-3.5-3.5" />
            </svg>
          </div>
        }
      />

      {objects.error ? <ErrorNote message={objects.error} onRetry={objects.reload} /> : null}

      <div className="grid gap-4 xl:grid-cols-[1.35fr_1fr]">
        <div className="space-y-4">
          <Glass>
            {objects.loading && list.length === 0 ? <Spinner label="Loading objects…" /> : null}
            {!objects.loading && list.length === 0 ? (
              <Empty
                title="No objects in memory"
                description="Ingest the demo scenes or record a live session; objects appear here with their evidence."
              />
            ) : (
              <div className="grid grid-cols-2 gap-3 sm:grid-cols-3">
                {list.map((object) => {
                  const isActive = object.id === selectedId;
                  return (
                    <button
                      key={object.id}
                      type="button"
                      onClick={() => onSelect(object.id)}
                      className={cx(
                        "group overflow-hidden rounded-xl border text-left transition",
                        isActive
                          ? "border-cyan/60 bg-cyan/10 shadow-glow"
                          : "border-white/10 bg-white/[0.03] hover:border-cyan/40 hover:bg-white/[0.06]"
                      )}
                    >
                      <EvidenceThumb
                        path={object.thumbnail}
                        alt={object.name}
                        className="h-24 w-full rounded-none border-0 object-cover"
                      />
                      <div className="p-2.5">
                        <div className="flex items-center justify-between gap-1">
                          <span className="truncate text-[12px] font-semibold text-white">{object.name}</span>
                          <span className="mono text-[10px] text-slate-500">#{object.id}</span>
                        </div>
                        <div className="mt-1 flex items-center justify-between text-[10px] text-slate-500">
                          <span className="capitalize">{object.label}</span>
                          <span className="mono">{object.observations} obs</span>
                        </div>
                        <div className="mt-2">
                          <ConfidenceMeter value={object.identity_confidence} />
                        </div>
                      </div>
                    </button>
                  );
                })}
              </div>
            )}
          </Glass>

          <Glass>
            <SectionHeader
              title="Identity hypotheses"
              subtitle="Scores between the hypothesis floor and the merge threshold. Nothing here has been merged."
              actions={
                <Badge tone={hypotheses.data?.hypotheses.length ? "amber" : "slate"}>
                  {hypotheses.data?.hypotheses.length ?? 0} open
                </Badge>
              }
            />
            {actionError ? <p className="mb-2 text-[11px] text-rose">{actionError}</p> : null}
            {hypotheses.loading && !hypotheses.data ? <Spinner /> : null}
            {hypotheses.data && hypotheses.data.hypotheses.length === 0 ? (
              <p className="text-sm text-slate-500">
                No ambiguous matches are pending. ATLAS only creates one when appearance similarity
                is too weak to merge and too strong to ignore.
              </p>
            ) : null}
            <ul className="space-y-2.5">
              {(hypotheses.data?.hypotheses ?? []).map((hypothesis) => (
                <li
                  key={hypothesis.id}
                  className="flex flex-wrap items-center gap-3 rounded-xl border border-white/10 bg-black/20 p-3"
                >
                  <EvidenceThumb
                    path={hypothesis.thumbnail_path}
                    alt="hypothesis evidence"
                    className="h-12 w-16"
                    onClick={() => setLightbox(hypothesis.thumbnail_path)}
                  />
                  <div className="min-w-0 flex-1">
                    <div className="text-[12px] text-slate-200">
                      Observed <span className="capitalize text-white">{hypothesis.observation_label}</span> may be{" "}
                      <span className="text-violet">{hypothesis.candidate_name}</span>
                    </div>
                    <div className="mono text-[10px] text-slate-500">
                      score {hypothesis.score.toFixed(3)} · {formatTime(hypothesis.observed_at)}
                    </div>
                  </div>
                  <div className="flex gap-1.5">
                    <button
                      className="btn-ghost px-2.5 py-1 text-[11px]"
                      disabled={resolving === hypothesis.id}
                      onClick={() => void resolve(hypothesis, "accept")}
                      title="Merge the observation into the candidate identity (audited)"
                    >
                      Accept
                    </button>
                    <button
                      className="btn-ghost px-2.5 py-1 text-[11px]"
                      disabled={resolving === hypothesis.id}
                      onClick={() => void resolve(hypothesis, "reject")}
                    >
                      Reject
                    </button>
                  </div>
                </li>
              ))}
            </ul>
          </Glass>
        </div>

        <Glass className="h-fit">
          {detail.error ? <ErrorNote message={detail.error} onRetry={detail.reload} /> : null}
          {!selectedId ? (
            <div className="flex h-64 flex-col items-center justify-center gap-2 text-center">
              <div className="text-sm font-semibold text-white">Select an object</div>
              <p className="max-w-xs text-xs text-slate-500">
                Its evidence trail, relations, change history and identity confidence appear here.
              </p>
            </div>
          ) : detail.loading && !active ? (
            <Spinner label="Loading object…" />
          ) : active ? (
            <div className="space-y-4">
              <div className="flex items-start justify-between gap-3">
                <div>
                  <div className="label">object #{active.id}</div>
                  <h3 className="text-lg font-semibold text-white">{active.name}</h3>
                  <div className="mt-1 flex flex-wrap gap-1.5">
                    <Badge tone="cyan">{active.label}</Badge>
                    <Badge tone={statusTone(active.status)}>{active.status}</Badge>
                  </div>
                </div>
                <button className="btn-ghost px-2 py-1 text-[11px]" onClick={() => onSelect(null)}>
                  Close
                </button>
              </div>

              <div className="grid grid-cols-2 gap-3 text-[11px]">
                <div>
                  <div className="label">first seen</div>
                  <div className="mt-0.5 text-slate-300">{formatTime(active.first_seen)}</div>
                </div>
                <div>
                  <div className="label">last seen</div>
                  <div className="mt-0.5 text-slate-300">{formatTime(active.last_seen)}</div>
                </div>
                <div>
                  <div className="label">sessions</div>
                  <div className="mono mt-0.5 text-slate-300">{active.sessions}</div>
                </div>
                <div>
                  <div className="label">observations</div>
                  <div className="mono mt-0.5 text-slate-300">{active.observations}</div>
                </div>
              </div>

              <ConfidenceMeter value={active.identity_confidence} label="identity confidence" />

              <div>
                <div className="label mb-2">evidence trail</div>
                <div className="scroll-area max-h-64 space-y-2 pr-1">
                  {(detail.data?.observations ?? []).slice(0, 24).map((observation) => (
                    <div key={observation.id} className="flex items-center gap-2.5 rounded-lg border border-white/10 bg-black/20 p-2">
                      <EvidenceThumb
                        path={observation.image}
                        alt={`observation ${observation.id}`}
                        className="h-10 w-14"
                        onClick={() => setLightbox(observation.image)}
                      />
                      <div className="min-w-0 flex-1">
                        <div className="mono text-[10px] text-slate-400">
                          {relativeTime(observation.observed_at)} · {observation.zone ?? "—"}
                        </div>
                        <div className="text-[10px] text-slate-500">{observation.session ?? "—"}</div>
                      </div>
                      <div className="text-right">
                        <div className="mono text-[10px] text-cyan">
                          {observation.confidence.toFixed(2)}
                        </div>
                        <div className="text-[9px] uppercase tracking-wider text-slate-600">
                          {observation.identity_state}
                        </div>
                      </div>
                    </div>
                  ))}
                  {(detail.data?.observations ?? []).length === 0 ? (
                    <p className="text-[11px] text-slate-500">No retained observations (compressed).</p>
                  ) : null}
                </div>
              </div>

              <div>
                <div className="label mb-2">relations</div>
                <div className="flex flex-wrap gap-1.5">
                  {(detail.data?.relations ?? []).slice(0, 10).map((relation) => (
                    <span key={relation.id} className="chip">
                      <span className="text-slate-500">{relation.predicate}</span>
                      <span className="text-slate-200">{relation.target ?? relation.subject}</span>
                      <span className={cx("mono", relation.state === "verified" ? "text-cyan" : "text-amber")}>
                        {relation.confidence.toFixed(2)}
                      </span>
                    </span>
                  ))}
                  {(detail.data?.relations ?? []).length === 0 ? (
                    <p className="text-[11px] text-slate-500">No spatial relations recorded.</p>
                  ) : null}
                </div>
              </div>

              <div>
                <div className="label mb-2">change history</div>
                <ul className="space-y-1.5">
                  {(detail.data?.events ?? []).slice(0, 6).map((event) => (
                    <li key={event.id} className="flex items-center gap-2 text-[11px]">
                      <Badge tone={kindTone(event.kind)}>{event.kind}</Badge>
                      <span className="min-w-0 flex-1 truncate text-slate-400">{event.description}</span>
                    </li>
                  ))}
                  {(detail.data?.events ?? []).length === 0 ? (
                    <p className="text-[11px] text-slate-500">No events for this object.</p>
                  ) : null}
                </ul>
              </div>
            </div>
          ) : null}
        </Glass>
      </div>

      {lightbox ? (
        <div
          className="fixed inset-0 z-50 flex items-center justify-center bg-black/80 p-6 backdrop-blur"
          onClick={() => setLightbox(null)}
          role="dialog"
          aria-modal="true"
        >
          <img
            src={`${import.meta.env.VITE_API_BASE ?? ""}/media/${lightbox.replace(/^\/+/, "")}`}
            alt="evidence"
            className="max-h-[86vh] max-w-[92vw] rounded-xl border border-white/15 object-contain shadow-2xl"
          />
          <button className="absolute right-5 top-5 rounded-lg bg-white/10 px-3 py-1.5 text-xs text-white">
            Close
          </button>
        </div>
      ) : null}
    </div>
  );
}
