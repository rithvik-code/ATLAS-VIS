import { useEffect, useMemo, useRef, useState } from "react";
import {
  api,
  formatTime,
  relativeTime,
  useApi,
  type Explanation,
  type IntelligenceReport,
  type LayoutData,
  type SearchResult,
} from "../lib/api";
import { Badge, Bar, Empty, ErrorNote, EvidenceThumb, Glass, SectionHeader, Spinner, cx } from "../components/ui";

const PALETTE = ["#22d3ee", "#a855f7", "#34d399", "#f59e0b", "#fb7185", "#60a5fa", "#f472b6", "#facc15"];

const toneForSeverity = (severity: string) =>
  severity === "high" ? "border-rose/30 bg-rose/10" : severity === "medium" ? "border-amber/30 bg-amber/10" : "border-white/10 bg-white/[0.03]";

const badgeForSeverity = (severity: string) => (severity === "high" ? "rose" : severity === "medium" ? "amber" : "slate") as
  | "rose"
  | "amber"
  | "slate";

// ---------------------------------------------------------------------------
// monocular layout canvas
// ---------------------------------------------------------------------------
function LayoutCanvas({ data }: { data: LayoutData }) {
  const canvasRef = useRef<HTMLCanvasElement | null>(null);
  const [yaw, setYaw] = useState(-0.62);
  const [pitch, setPitch] = useState(0.34);
  const [zoom, setZoom] = useState(1);
  const drag = useRef<{ x: number; y: number } | null>(null);

  useEffect(() => {
    const canvas = canvasRef.current;
    if (!canvas) return;
    const context = canvas.getContext("2d");
    if (!context) return;

    const dpr = Math.min(2, window.devicePixelRatio || 1);
    const rect = canvas.getBoundingClientRect();
    const width = Math.max(320, rect.width);
    const height = 360;
    canvas.width = Math.floor(width * dpr);
    canvas.height = Math.floor(height * dpr);
    canvas.style.height = `${height}px`;
    context.setTransform(dpr, 0, 0, dpr, 0, 0);
    context.clearRect(0, 0, width, height);

    const cosY = Math.cos(yaw);
    const sinY = Math.sin(yaw);
    const cosP = Math.cos(pitch);
    const sinP = Math.sin(pitch);
    const focal = Math.min(width, height) * 0.95 * zoom;

    const project = (x: number, y: number, z: number) => {
      const rx = x * cosY - z * sinY;
      const rz = x * sinY + z * cosY;
      const ry = y * cosP - rz * sinP;
      const depth = (y * sinP + rz * cosP) + 5.4;
      return {
        x: width / 2 + (rx / Math.max(0.2, depth)) * focal,
        y: height * 0.58 - (ry / Math.max(0.2, depth)) * focal,
        depth,
      };
    };

    // floor grid
    context.lineWidth = 1;
    for (let x = -3; x <= 3.001; x += 0.75) {
      const near = project(x, 0, 0.6);
      const far = project(x, 0, 6);
      context.strokeStyle = "rgba(34, 211, 238, 0.10)";
      context.beginPath();
      context.moveTo(near.x, near.y);
      context.lineTo(far.x, far.y);
      context.stroke();
    }
    for (let z = 0.6; z <= 6.001; z += 0.6) {
      const left = project(-3, 0, z);
      const right = project(3, 0, z);
      context.strokeStyle = `rgba(168, 85, 247, ${0.16 - z * 0.018})`;
      context.beginPath();
      context.moveTo(left.x, left.y);
      context.lineTo(right.x, right.y);
      context.stroke();
    }

    const anchors = [...data.anchors].sort((a, b) => b.z - a.z);
    anchors.forEach((anchor) => {
      const base = project(anchor.x, 0, anchor.z);
      const top = project(anchor.x, Math.max(0.25, anchor.height * 1.6), anchor.z);
      if (base.depth <= 0.3) return;
      const color = PALETTE[anchor.label.length % PALETTE.length];
      const fade = Math.max(0.25, Math.min(1, 2.4 / base.depth));

      context.strokeStyle = color;
      context.globalAlpha = fade * 0.9;
      context.lineWidth = Math.max(1.5, 7 / base.depth);
      context.beginPath();
      context.moveTo(base.x, base.y);
      context.lineTo(top.x, top.y);
      context.stroke();

      context.globalAlpha = fade;
      context.fillStyle = color;
      context.beginPath();
      context.ellipse(base.x, base.y, Math.max(2, 10 / base.depth), Math.max(1.4, 4 / base.depth), 0, 0, Math.PI * 2);
      context.fill();

      context.globalAlpha = Math.min(1, fade + 0.15);
      context.fillStyle = "rgba(230, 237, 247, 0.92)";
      context.font = "600 11px Inter, system-ui, sans-serif";
      context.textAlign = "center";
      context.fillText(anchor.name, top.x, top.y - 8);
      context.fillStyle = "rgba(148, 163, 184, 0.85)";
      context.font = "400 9px ui-monospace, SFMono-Regular, Menlo, monospace";
      context.fillText(`${anchor.zone ?? "unzoned"} · ${anchor.confidence.toFixed(2)}`, top.x, top.y + 4);
      context.globalAlpha = 1;
    });
    context.globalAlpha = 1;

    // camera marker
    const cam = project(0, 0, 0.2);
    context.fillStyle = "rgba(34, 211, 238, 0.7)";
    context.beginPath();
    context.arc(cam.x, cam.y, 3, 0, Math.PI * 2);
    context.fill();
    context.fillStyle = "rgba(148, 163, 184, 0.7)";
    context.font = "400 10px ui-monospace, monospace";
    context.textAlign = "left";
    context.fillText("camera", cam.x + 8, cam.y + 3);
  }, [data, yaw, pitch, zoom]);

  return (
    <div>
      <canvas
        ref={canvasRef}
        className="w-full cursor-grab touch-none rounded-xl border border-white/10 bg-black/30 active:cursor-grabbing"
        onPointerDown={(event) => {
          drag.current = { x: event.clientX, y: event.clientY };
          event.currentTarget.setPointerCapture(event.pointerId);
        }}
        onPointerMove={(event) => {
          if (!drag.current) return;
          const dx = event.clientX - drag.current.x;
          const dy = event.clientY - drag.current.y;
          drag.current = { x: event.clientX, y: event.clientY };
          setYaw((value) => value - dx * 0.008);
          setPitch((value) => Math.max(0.06, Math.min(0.95, value + dy * 0.005)));
        }}
        onPointerUp={() => {
          drag.current = null;
        }}
        onPointerLeave={() => {
          drag.current = null;
        }}
        onWheel={(event) => {
          event.preventDefault();
          setZoom((value) => Math.max(0.5, Math.min(2.4, value - event.deltaY * 0.0012)));
        }}
        aria-label="Estimated monocular layout of remembered objects"
      />
      <div className="mt-2 flex items-center justify-between text-[10px] text-slate-500">
        <span>drag to orbit · scroll to zoom</span>
        <button
          type="button"
          className="text-cyan/80 hover:text-cyan"
          onClick={() => {
            setYaw(-0.62);
            setPitch(0.34);
            setZoom(1);
          }}
        >
          reset view
        </button>
      </div>
    </div>
  );
}

// ---------------------------------------------------------------------------
// explain drawer
// ---------------------------------------------------------------------------
function ExplainCard({ explanation, onClose }: { explanation: Explanation; onClose: () => void }) {
  const { object, verdict } = explanation;
  return (
    <Glass className="border-cyan/25">
      <div className="mb-4 flex items-start justify-between gap-3">
        <div>
          <div className="label text-cyan/80">why this identity</div>
          <h3 className="mt-1 text-lg font-semibold text-white">{object.name}</h3>
          <p className="text-xs text-slate-400">
            {object.label} · {object.observation_count} observations across {object.session_count} session(s)
          </p>
        </div>
        <button type="button" className="btn-ghost px-3 py-1 text-xs" onClick={onClose}>
          Close
        </button>
      </div>

      <div className="mb-4 flex flex-wrap items-center gap-2">
        <Badge tone={verdict.state === "confirmed" ? "mint" : verdict.state === "hypothesis" ? "amber" : "slate"}>
          {verdict.state}
        </Badge>
        <span className="chip">
          <span className="text-slate-500">confidence</span>
          <span className="mono text-cyan">{verdict.confidence.toFixed(3)}</span>
        </span>
        {verdict.high_threshold !== null ? (
          <span className="chip">
            <span className="text-slate-500">thresholds</span>
            <span className="mono text-slate-300">
              {verdict.low_threshold?.toFixed(3)} / {verdict.high_threshold.toFixed(3)}
            </span>
          </span>
        ) : null}
        {verdict.model_version !== null ? (
          <span className="chip">
            <span className="text-slate-500">model</span>
            <span className="mono text-violet">v{verdict.model_version}</span>
          </span>
        ) : null}
        {verdict.enrolled ? <Badge tone="violet">enrolled · {verdict.enrollment_threshold?.toFixed(2)}</Badge> : null}
      </div>

      <div className="grid gap-5 lg:grid-cols-2">
        <div>
          <div className="label mb-2">recorded signals</div>
          <ul className="space-y-2">
            {explanation.signals.map((signal) => (
              <li key={signal.name} className="rounded-lg border border-white/10 bg-white/[0.02] px-3 py-2">
                <div className="flex items-center justify-between gap-2">
                  <span className="text-[12px] font-medium text-slate-200">{signal.name}</span>
                  <span className="mono text-cyan">{typeof signal.value === "number" ? signal.value : signal.value}</span>
                </div>
                <p className="mt-0.5 text-[11px] leading-snug text-slate-500">{signal.reading}</p>
              </li>
            ))}
          </ul>
          {explanation.sources.length > 0 ? (
            <div className="mt-3 flex flex-wrap gap-1.5">
              {explanation.sources.map((source) => (
                <span key={source.source} className="chip text-[10px]">
                  {source.source} · {source.observations}
                </span>
              ))}
            </div>
          ) : null}
        </div>

        <div>
          <div className="label mb-2">evidence</div>
          <div className="grid grid-cols-3 gap-2">
            {explanation.evidence.map((item) => (
              <div key={item.observation_id} className="overflow-hidden rounded-lg border border-white/10">
                <EvidenceThumb path={item.image} alt={`${object.name} evidence`} className="h-20 w-full" />
                <div className="mono px-1.5 py-1 text-[9px] text-slate-500">{item.confidence.toFixed(2)}</div>
              </div>
            ))}
          </div>
          {explanation.hypotheses.length > 0 ? (
            <div className="mt-3">
              <div className="label mb-1.5">hypothesis history</div>
              <ul className="space-y-1">
                {explanation.hypotheses.slice(0, 4).map((hypothesis) => (
                  <li key={hypothesis.id} className="flex items-center justify-between gap-2 text-[11px] text-slate-400">
                    <span className="truncate">{hypothesis.reason}</span>
                    <span className={cx("mono", hypothesis.state === "accepted" ? "text-mint" : "text-amber")}>
                      {hypothesis.score.toFixed(2)} {hypothesis.state}
                    </span>
                  </li>
                ))}
              </ul>
            </div>
          ) : null}
          {explanation.relations.length > 0 ? (
            <div className="mt-3">
              <div className="label mb-1.5">spatial claims</div>
              <ul className="space-y-1">
                {explanation.relations.slice(0, 4).map((relation, index) => (
                  <li key={`${relation.predicate}-${index}`} className="text-[11px] text-slate-400">
                    {relation.predicate} {relation.target ?? "?"}{" "}
                    <span className="mono text-slate-500">({relation.state}, {relation.confidence.toFixed(2)})</span>
                  </li>
                ))}
              </ul>
            </div>
          ) : null}
        </div>
      </div>

      <ul className="mt-4 space-y-1 border-t border-white/10 pt-3 text-[10px] leading-relaxed text-slate-500">
        {explanation.caveats.map((caveat) => (
          <li key={caveat}>· {caveat}</li>
        ))}
      </ul>
    </Glass>
  );
}

// ---------------------------------------------------------------------------
// search
// ---------------------------------------------------------------------------
function VisualSearch() {
  const [query, setQuery] = useState("");
  const [result, setResult] = useState<SearchResult | null>(null);
  const [loading, setLoading] = useState(false);
  const [error, setError] = useState<string | null>(null);

  const run = async (value: string) => {
    if (!value.trim()) return;
    setLoading(true);
    setError(null);
    try {
      setResult(await api.search(value.trim(), 60));
    } catch (err) {
      setError(err instanceof Error ? err.message : String(err));
    } finally {
      setLoading(false);
    }
  };

  return (
    <Glass>
      <SectionHeader
        eyebrow="natural language search"
        title="Ask the memory for evidence"
        subtitle="Filters are parsed from the sentence (object label, zone, time window, confirmed state) and applied to stored observations."
      />
      <form
        className="flex flex-wrap gap-2"
        onSubmit={(event) => {
          event.preventDefault();
          void run(query);
        }}
      >
        <input
          className="field flex-1"
          placeholder='e.g. "where was the cup seen today" or "chair in left zone"'
          value={query}
          onChange={(event) => setQuery(event.target.value)}
          aria-label="Visual search query"
        />
        <button className="btn-primary" type="submit" disabled={loading || !query.trim()}>
          {loading ? "Searching…" : "Search memory"}
        </button>
      </form>

      {error ? <div className="mt-3"><ErrorNote message={error} onRetry={() => void run(query)} /></div> : null}

      {result ? (
        <div className="mt-4 space-y-3">
          <div className="flex flex-wrap items-center gap-1.5">
            <span className="chip">
              <span className="text-slate-500">matches</span>
              <span className="mono text-cyan">{result.total}</span>
            </span>
            {result.filters.labels.map((label) => (
              <span key={label} className="chip text-[10px]">label: {label}</span>
            ))}
            {result.filters.zones.map((zone) => (
              <span key={zone} className="chip text-[10px]">zone: {zone}</span>
            ))}
            {result.filters.time_window ? <span className="chip text-[10px]">time: {result.filters.time_window}</span> : null}
            {result.filters.identity_state ? (
              <span className="chip text-[10px]">state: {result.filters.identity_state}</span>
            ) : null}
            {result.filters.free_text ? <span className="chip text-[10px]">text: {result.filters.free_text}</span> : null}
          </div>

          {result.matches.length === 0 ? (
            <p className="text-sm text-slate-500">
              No observation matches those filters. {result.note}
            </p>
          ) : (
            <div className="grid grid-cols-2 gap-2 sm:grid-cols-3 lg:grid-cols-6">
              {result.matches.slice(0, 18).map((match) => (
                <figure key={match.observation_id} className="overflow-hidden rounded-lg border border-white/10 bg-white/[0.02]">
                  <EvidenceThumb path={match.image} alt={match.name} className="h-20 w-full" />
                  <figcaption className="px-1.5 py-1">
                    <div className="truncate text-[11px] font-medium text-slate-200">{match.name}</div>
                    <div className="mono text-[9px] text-slate-500">
                      {match.zone ?? "unzoned"} · {relativeTime(match.observed_at)}
                    </div>
                  </figcaption>
                </figure>
              ))}
            </div>
          )}
          <p className="text-[10px] leading-relaxed text-slate-500">{result.note}</p>
        </div>
      ) : null}
    </Glass>
  );
}

// ---------------------------------------------------------------------------
// page
// ---------------------------------------------------------------------------
export default function Intelligence() {
  const report = useApi(() => api.intelligence(), [], 30000);
  const data: IntelligenceReport | null = report.data;

  const [selectedId, setSelectedId] = useState<number | null>(null);
  const [explanation, setExplanation] = useState<Explanation | null>(null);
  const [explainError, setExplainError] = useState<string | null>(null);
  const [explainLoading, setExplainLoading] = useState(false);

  useEffect(() => {
    if (selectedId === null) {
      setExplanation(null);
      return;
    }
    let cancelled = false;
    setExplainLoading(true);
    setExplainError(null);
    api
      .explain(selectedId)
      .then((payload) => {
        if (!cancelled) setExplanation(payload);
      })
      .catch((err: unknown) => {
        if (!cancelled) setExplainError(err instanceof Error ? err.message : String(err));
      })
      .finally(() => {
        if (!cancelled) setExplainLoading(false);
      });
    return () => {
      cancelled = true;
    };
  }, [selectedId]);

  const compositionMax = useMemo(
    () => Math.max(1, ...(data?.composition.map((item) => item.observations) ?? [1])),
    [data]
  );
  const activityMax = useMemo(() => {
    const observed = data?.activity.map((point) => point.observations) ?? [1];
    const expected = data?.forecast.points.map((point) => point.expected) ?? [1];
    return Math.max(1, ...observed, ...expected);
  }, [data]);

  if (report.loading && !data) {
    return (
      <div className="space-y-5">
        <SectionHeader eyebrow="intelligence" title="What ATLAS understands" />
        <Spinner label="Reading the memory database…" />
      </div>
    );
  }

  if (report.error && !data) {
    return (
      <div className="space-y-5">
        <SectionHeader eyebrow="intelligence" title="What ATLAS understands" />
        <ErrorNote message={report.error} onRetry={report.reload} />
      </div>
    );
  }

  if (!data) return null;

  if (data.empty) {
    return (
      <div className="space-y-5">
        <SectionHeader eyebrow="intelligence" title="What ATLAS understands" />
        <Empty
          title="No evidence to reason over yet"
          description="Record a live session or ingest footage. Scene composition, anomalies, layout and search are all computed from stored observations, so they stay empty until memory exists."
          action={
            <button className="btn-primary" onClick={() => void api.demo(false)}>
              Seed the synthetic demo
            </button>
          }
        />
      </div>
    );
  }

  const health = data.identity_health;
  const resolved = Math.round(health.resolved_ratio * 100);

  return (
    <div className="space-y-5">
      <SectionHeader
        eyebrow="intelligence"
        title="What ATLAS understands"
        subtitle={`Computed at ${formatTime(data.generated_at)} from ${data.totals.observations} observations. Every panel reads the same SQLite memory the rest of the app uses.`}
        actions={
          <button className="btn-ghost" onClick={report.reload}>
            Refresh report
          </button>
        }
      />

      {explainLoading ? <Spinner label="Composing explanation…" /> : null}
      {explainError ? <ErrorNote message={explainError} /> : null}
      {explanation ? <ExplainCard explanation={explanation} onClose={() => setSelectedId(null)} /> : null}

      <div className="grid gap-3 sm:grid-cols-2 xl:grid-cols-4">
        <div className="glass p-4">
          <div className="label">scene classes</div>
          <div className="mt-1 text-2xl font-semibold text-cyan">{data.composition.length}</div>
          <div className="mt-1 text-[11px] text-slate-500">
            {data.totals.objects} identities · {data.recurrence.length} seen across sessions
          </div>
        </div>
        <div className="glass p-4">
          <div className="label">resolved evidence</div>
          <div className="mt-1 text-2xl font-semibold text-mint">{resolved}%</div>
          <div className="mt-2"><Bar value={health.resolved_ratio} tone="mint" /></div>
          <div className="mt-1 text-[11px] text-slate-500">
            {health.confirmed} confirmed · {health.hypothesis} hypothesis · {health.tentative} tentative
          </div>
        </div>
        <div className="glass p-4">
          <div className="label">open anomalies</div>
          <div className={cx("mt-1 text-2xl font-semibold", data.totals.anomalies ? "text-amber" : "text-slate-300")}>
            {data.totals.anomalies}
          </div>
          <div className="mt-1 text-[11px] text-slate-500">fragmentation, duplicates, weak or stale identities</div>
        </div>
        <div className="glass p-4">
          <div className="label">next-day projection</div>
          <div className="mt-1 text-2xl font-semibold text-violet">
            {data.forecast.available ? data.forecast.total_expected_tomorrow : "—"}
          </div>
          <div className="mt-1 text-[11px] leading-snug text-slate-500">{data.forecast.method}</div>
        </div>
      </div>

      <div className="grid gap-4 xl:grid-cols-[1.15fr_1fr]">
        <Glass>
          <SectionHeader title="Scene composition" subtitle="What exists in memory and how much evidence backs each class." />
          <ul className="space-y-3">
            {data.composition.map((item, index) => (
              <li key={item.label}>
                <div className="flex items-center justify-between gap-2 text-[12px]">
                  <span className="flex items-center gap-2 text-slate-200">
                    <span className="h-2 w-2 rounded-full" style={{ background: PALETTE[index % PALETTE.length] }} />
                    {item.label}
                  </span>
                  <span className="mono text-slate-500">
                    {item.objects} obj · {item.observations} obs · det {item.mean_confidence.toFixed(2)}
                  </span>
                </div>
                <div className="mt-1.5">
                  <Bar value={item.observations / compositionMax} tone="cyan" />
                </div>
              </li>
            ))}
          </ul>
          {data.zones.length > 0 ? (
            <div className="mt-4 border-t border-white/10 pt-3">
              <div className="label mb-2">zone occupancy</div>
              <div className="flex flex-wrap gap-1.5">
                {data.zones.map((zone) => (
                  <span key={zone.zone} className="chip text-[10px]">
                    {zone.zone} · {zone.observations}
                  </span>
                ))}
              </div>
            </div>
          ) : null}
        </Glass>

        <Glass>
          <SectionHeader title="Identity health" subtitle="How much of the evidence resolved into a stable identity." />
          <div className="flex h-3 w-full overflow-hidden rounded-full bg-white/10">
            {[
              { key: "confirmed", value: health.confirmed, color: "#34d399" },
              { key: "hypothesis", value: health.hypothesis, color: "#f59e0b" },
              { key: "tentative", value: health.tentative, color: "#64748b" },
            ].map((segment) => (
              <div
                key={segment.key}
                style={{ width: `${(segment.value / Math.max(1, health.observations)) * 100}%`, background: segment.color }}
                title={`${segment.key}: ${segment.value}`}
              />
            ))}
          </div>
          <dl className="mt-4 grid grid-cols-2 gap-3 text-[12px]">
            <div className="rounded-lg border border-white/10 bg-white/[0.02] p-2.5">
              <dt className="text-[10px] uppercase tracking-wider text-slate-500">mean identity confidence</dt>
              <dd className="mono mt-1 text-cyan">{health.mean_identity_confidence.toFixed(3)}</dd>
            </div>
            <div className="rounded-lg border border-white/10 bg-white/[0.02] p-2.5">
              <dt className="text-[10px] uppercase tracking-wider text-slate-500">open hypotheses</dt>
              <dd className="mono mt-1 text-amber">{health.open_hypotheses}</dd>
            </div>
            <div className="rounded-lg border border-white/10 bg-white/[0.02] p-2.5">
              <dt className="text-[10px] uppercase tracking-wider text-slate-500">enrolled objects</dt>
              <dd className="mono mt-1 text-violet">{health.enrolled_objects}</dd>
            </div>
            <div className="rounded-lg border border-white/10 bg-white/[0.02] p-2.5">
              <dt className="text-[10px] uppercase tracking-wider text-slate-500">relations stored</dt>
              <dd className="mono mt-1 text-slate-300">{data.totals.relations}</dd>
            </div>
          </dl>

          <div className="mt-4 border-t border-white/10 pt-3">
            <div className="label mb-1.5">evidence density by hour</div>
            <svg viewBox="0 0 480 84" className="w-full" role="img" aria-label="Observations per hour with day-ahead projection">
              {data.activity.map((point, index) => {
                const barWidth = 480 / 24 - 2;
                const height = (point.observations / activityMax) * 62;
                return (
                  <rect
                    key={point.hour}
                    x={index * (480 / 24)}
                    y={68 - height}
                    width={barWidth}
                    height={height}
                    rx={1.5}
                    fill="rgba(34, 211, 238, 0.55)"
                  />
                );
              })}
              {data.forecast.available ? (
                <polyline
                  fill="none"
                  stroke="rgba(168, 85, 247, 0.9)"
                  strokeWidth={1.4}
                  points={data.forecast.points
                    .map((point, index) => `${index * (480 / 24) + 8},${68 - (point.expected / activityMax) * 62}`)
                    .join(" ")}
                />
              ) : null}
              {[0, 6, 12, 18, 23].map((hour) => (
                <text key={hour} x={hour * (480 / 24) + 2} y={80} fill="rgba(148,163,184,0.7)" fontSize={8}>
                  {String(hour).padStart(2, "0")}
                </text>
              ))}
            </svg>
            <p className="mt-1 text-[10px] leading-relaxed text-slate-500">{data.forecast.caveat}</p>
          </div>
        </Glass>
      </div>

      <div className="grid gap-4 xl:grid-cols-[1.05fr_1fr]">
        <Glass>
          <SectionHeader
            title="Anomaly watchlist"
            subtitle="Rules over stored evidence, each with the objects that triggered it."
            actions={<Badge tone={data.totals.anomalies ? "amber" : "mint"}>{data.totals.anomalies} open</Badge>}
          />
          {data.anomalies.length === 0 ? (
            <p className="text-sm text-slate-500">
              No rule fired. That means no fragmentation, duplicate boxes, weak or stale identities were found in the
              current memory — not that the memory is perfect.
            </p>
          ) : (
            <ul className="space-y-2">
              {data.anomalies.map((anomaly, index) => (
                <li key={`${anomaly.kind}-${index}`} className={cx("rounded-xl border p-3", toneForSeverity(anomaly.severity))}>
                  <div className="flex items-start justify-between gap-2">
                    <div className="min-w-0">
                      <div className="flex items-center gap-2">
                        <Badge tone={badgeForSeverity(anomaly.severity)}>{anomaly.severity}</Badge>
                        <span className="mono text-[10px] text-slate-500">{anomaly.kind}</span>
                      </div>
                      <p className="mt-1 text-[12.5px] font-medium text-slate-100">{anomaly.title}</p>
                      <p className="mt-0.5 text-[11px] leading-snug text-slate-400">{anomaly.detail}</p>
                    </div>
                    {anomaly.evidence_object ? (
                      <button
                        type="button"
                        className="btn-ghost shrink-0 px-2.5 py-1 text-[10px]"
                        onClick={() => setSelectedId(anomaly.evidence_object)}
                      >
                        Explain
                      </button>
                    ) : null}
                  </div>
                </li>
              ))}
            </ul>
          )}
        </Glass>

        <Glass>
          <SectionHeader title="Multi-session memory" subtitle="Identities that survived more than one recording." />
          {data.recurrence.length === 0 ? (
            <p className="text-sm text-slate-500">
              Every identity currently comes from a single session. Re-observing an object in a second session is what
              proves re-identification rather than tracking.
            </p>
          ) : (
            <ul className="divide-y divide-white/5">
              {data.recurrence.map((item) => (
                <li key={item.object_id} className="flex items-center justify-between gap-3 py-2">
                  <button
                    type="button"
                    className="min-w-0 text-left"
                    onClick={() => setSelectedId(item.object_id)}
                  >
                    <div className="truncate text-[12.5px] font-medium text-slate-100 hover:text-cyan">{item.name}</div>
                    <div className="mono text-[10px] text-slate-500">
                      {item.observations} obs · last {relativeTime(item.last_seen)}
                    </div>
                  </button>
                  <div className="flex shrink-0 items-center gap-2">
                    <span className="mono text-[11px] text-violet">{item.sessions}×</span>
                    <span className="block w-14">
                      <Bar value={item.confidence} tone="violet" />
                    </span>
                  </div>
                </li>
              ))}
            </ul>
          )}
        </Glass>
      </div>

      <Glass>
        <SectionHeader
          eyebrow="spatial understanding"
          title="Estimated layout"
          subtitle={`${data.layout.anchors.length} anchors lifted from the latest boxes of each identity.`}
          actions={<Badge tone="amber">estimated, not metric</Badge>}
        />
        {data.layout.anchors.length === 0 ? (
          <p className="text-sm text-slate-500">No boxes stored yet, so there is nothing to place.</p>
        ) : (
          <div className="grid gap-4 lg:grid-cols-[1.4fr_1fr]">
            <LayoutCanvas data={data.layout} />
            <div className="space-y-2">
              <div className="label">anchors</div>
              <ul className="max-h-[320px] space-y-1.5 overflow-y-auto pr-1">
                {data.layout.anchors.map((anchor) => (
                  <li key={anchor.object_id} className="flex items-center justify-between gap-2 rounded-lg border border-white/10 bg-white/[0.02] px-2.5 py-1.5">
                    <button type="button" className="truncate text-left text-[11.5px] text-slate-200 hover:text-cyan" onClick={() => setSelectedId(anchor.object_id)}>
                      {anchor.name}
                    </button>
                    <span className="mono shrink-0 text-[9px] text-slate-500">
                      x {anchor.x.toFixed(2)} · z {anchor.z.toFixed(2)}
                    </span>
                  </li>
                ))}
              </ul>
              <p className="text-[10px] leading-relaxed text-slate-500">{data.layout.caveat}</p>
            </div>
          </div>
        )}
      </Glass>

      <VisualSearch />
    </div>
  );
}
