import { useMemo, useState } from "react";
import { api, formatTime, useApi, type AtlasEvent } from "../lib/api";
import {
  Badge,
  Bar,
  Empty,
  ErrorNote,
  EvidenceThumb,
  Glass,
  SectionHeader,
  Spinner,
  cx,
  kindTone,
} from "../components/ui";

const KINDS = ["all", "appear", "disappear", "move"] as const;
type KindFilter = (typeof KINDS)[number];

export default function Timeline() {
  const [kind, setKind] = useState<KindFilter>("all");
  const [days, setDays] = useState(60);
  const [lightbox, setLightbox] = useState<string | null>(null);
  const timeline = useApi(() => api.timeline(days), [days], 30000);

  const filtered = useMemo(() => {
    const events = timeline.data?.events ?? [];
    return kind === "all" ? events : events.filter((event) => event.kind === kind);
  }, [timeline.data, kind]);

  const grouped = useMemo(() => {
    const buckets = new Map<string, AtlasEvent[]>();
    for (const event of filtered) {
      const day = (event.occurred_at ?? "").slice(0, 10) || "unknown";
      const list = buckets.get(day) ?? [];
      list.push(event);
      buckets.set(day, list);
    }
    return [...buckets.entries()].sort((a, b) => (a[0] < b[0] ? 1 : -1));
  }, [filtered]);

  const observationsByDay = new Map(
    (timeline.data?.observations ?? []).map((row) => [row.day, row])
  );
  const maxDayEvents = Math.max(1, ...(timeline.data?.days ?? []).map((day) => day.events));
  const counts = {
    appear: filtered.filter((event) => event.kind === "appear").length,
    disappear: filtered.filter((event) => event.kind === "disappear").length,
    move: filtered.filter((event) => event.kind === "move").length,
  };

  return (
    <div className="space-y-5">
      <SectionHeader
        eyebrow="timeline"
        title="What changed, and when"
        subtitle="Object-level changes only: appearances, disappearances and moves that survive camera-motion compensation."
        actions={
          <div className="flex flex-wrap items-center gap-2">
            <div className="flex rounded-xl border border-white/10 bg-black/30 p-0.5">
              {KINDS.map((option) => (
                <button
                  key={option}
                  type="button"
                  onClick={() => setKind(option)}
                  className={cx(
                    "rounded-lg px-2.5 py-1 text-[11px] font-medium capitalize transition",
                    kind === option ? "bg-white/10 text-white" : "text-slate-400 hover:text-slate-200"
                  )}
                >
                  {option}
                </button>
              ))}
            </div>
            <select
              className="field w-32 py-1.5 text-[11px]"
              value={days}
              onChange={(event) => setDays(Number(event.target.value))}
              aria-label="Timeline window"
            >
              <option value={7}>7 days</option>
              <option value={30}>30 days</option>
              <option value={60}>60 days</option>
              <option value={365}>1 year</option>
            </select>
          </div>
        }
      />

      {timeline.error ? <ErrorNote message={timeline.error} onRetry={timeline.reload} /> : null}
      {timeline.loading && !timeline.data ? <Spinner label="Loading timeline…" /> : null}

      <div className="grid gap-4 xl:grid-cols-[1fr_1.7fr]">
        <div className="space-y-4">
          <Glass>
            <SectionHeader title="Event volume" subtitle="Per day, from stored events." />
            {(timeline.data?.days ?? []).length === 0 ? (
              <p className="text-sm text-slate-500">No events in this window.</p>
            ) : (
              <div className="space-y-2.5">
                {(timeline.data?.days ?? []).slice(-10).map((day) => (
                  <div key={day.date}>
                    <div className="mb-1 flex items-center justify-between text-[10px]">
                      <span className="mono text-slate-400">{day.date}</span>
                      <span className="mono text-slate-500">
                        {day.events} events · {(observationsByDay.get(day.date)?.n ?? 0)} obs
                      </span>
                    </div>
                    <Bar value={day.events / maxDayEvents} tone={day.events > 0 ? "violet" : "slate"} />
                  </div>
                ))}
              </div>
            )}
          </Glass>

          <Glass>
            <SectionHeader title="Composition" subtitle="Filtered view." />
            <div className="grid grid-cols-3 gap-3 text-center">
              {(["appear", "disappear", "move"] as const).map((key) => (
                <div key={key} className="rounded-xl border border-white/10 bg-black/20 p-3">
                  <div className="text-xl font-semibold text-white">{counts[key]}</div>
                  <div className="mt-1 text-[10px] uppercase tracking-[0.12em] text-slate-500">{key}</div>
                </div>
              ))}
            </div>
            <p className="mt-3 text-[11px] leading-relaxed text-slate-500">
              Disappearance requires the object to be absent for several seconds, so a single missed
              detection is not reported as a change. Camera panning is compensated before moves are
              emitted.
            </p>
          </Glass>
        </div>

        <Glass>
          {grouped.length === 0 && !timeline.loading ? (
            <Empty
              title="Nothing on the timeline"
              description="Change events are created when sessions are ingested or recorded live."
            />
          ) : (
            <div className="scroll-area max-h-[70vh] space-y-6 pr-1">
              {grouped.map(([day, events]) => (
                <div key={day}>
                  <div className="mb-2 flex items-center gap-3">
                    <span className="mono text-[11px] text-cyan">{day}</span>
                    <span className="h-px flex-1 bg-white/10" />
                    <span className="text-[10px] text-slate-500">{events.length} events</span>
                  </div>
                  <ul className="space-y-2">
                    {events.map((event) => (
                      <li
                        key={event.id}
                        className="flex items-start gap-3 rounded-xl border border-white/10 bg-white/[0.02] p-3"
                      >
                        {event.image ? (
                          <EvidenceThumb
                            path={event.image}
                            alt={event.description}
                            className="h-14 w-20 shrink-0"
                            onClick={() => setLightbox(event.image)}
                          />
                        ) : (
                          <div className="evidence-img flex h-14 w-20 shrink-0 items-center justify-center rounded-lg border border-white/10 text-[9px] uppercase text-slate-600">
                            no frame
                          </div>
                        )}
                        <div className="min-w-0 flex-1">
                          <div className="flex flex-wrap items-center gap-2">
                            <Badge tone={kindTone(event.kind)}>{event.kind}</Badge>
                            <span className="text-[11px] text-slate-500">{formatTime(event.occurred_at)}</span>
                            <span className="mono text-[10px] text-slate-600">
                              conf {event.confidence.toFixed(2)}
                            </span>
                          </div>
                          <p className="mt-1 text-[13px] leading-snug text-slate-200">{event.description}</p>
                          <p className="mt-0.5 text-[10px] text-slate-500">
                            {event.session ?? "—"}
                            {event.object ? ` · ${event.object}` : ""}
                          </p>
                        </div>
                      </li>
                    ))}
                  </ul>
                </div>
              ))}
            </div>
          )}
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
            alt="change evidence"
            className="max-h-[86vh] max-w-[92vw] rounded-xl border border-white/15 object-contain"
          />
        </div>
      ) : null}
    </div>
  );
}
