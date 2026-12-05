import { useMemo, useState } from "react";
import { api, relativeTime, useApi } from "../lib/api";
import {
  Badge,
  ErrorNote,
  Glass,
  SectionHeader,
  Spinner,
  cx,
} from "../components/ui";

const PALETTE = ["#22d3ee", "#a855f7", "#34d399", "#fbbf24", "#fb7185", "#60a5fa", "#f472b6"];

function labelColor(label: string): string {
  let hash = 0;
  for (let i = 0; i < label.length; i += 1) hash = (hash * 31 + label.charCodeAt(i)) >>> 0;
  return PALETTE[hash % PALETTE.length];
}

const W = 1000;
const H = 562;

export default function SpatialMap({ onSelectObject }: { onSelectObject: (id: number) => void }) {
  const spatial = useApi(() => api.spatial(), [], 25000);
  const [showEstimated, setShowEstimated] = useState(true);
  const [hovered, setHovered] = useState<number | null>(null);

  const objects = spatial.data?.objects ?? [];
  const relations = spatial.data?.relations ?? [];
  const byId = useMemo(() => new Map(objects.map((object) => [object.id, object])), [objects]);

  const visibleRelations = useMemo(
    () => relations.filter((relation) => showEstimated || relation.state === "verified"),
    [relations, showEstimated]
  );

  const center = (id: number | null): { x: number; y: number } | null => {
    if (id === null) return null;
    const object = byId.get(id);
    if (!object?.box) return null;
    return {
      x: ((object.box[0] + object.box[2]) / 2) * W,
      y: ((object.box[1] + object.box[3]) / 2) * H,
    };
  };

  return (
    <div className="space-y-5">
      <SectionHeader
        eyebrow="spatial map"
        title="Where things were, relative to each other"
        subtitle="Positions come from the last retained observation. Relations are recomputed per frame; verified means both objects were detected confidently in the same frame."
        actions={
          <button
            type="button"
            className={cx("btn-ghost text-xs", showEstimated && "border-amber/40 text-amber")}
            onClick={() => setShowEstimated((value) => !value)}
          >
            {showEstimated ? "Hiding nothing: estimated shown" : "Estimated hidden"}
          </button>
        }
      />

      {spatial.error ? <ErrorNote message={spatial.error} onRetry={spatial.reload} /> : null}
      {spatial.loading && !spatial.data ? <Spinner label="Loading spatial memory…" /> : null}

      <div className="grid gap-4 xl:grid-cols-[1.4fr_1fr]">
        <Glass padded={false} className="overflow-hidden">
          <div className="flex items-center justify-between border-b border-white/10 px-4 py-3">
            <div className="text-[11px] uppercase tracking-[0.14em] text-slate-400">last known layout</div>
            <div className="flex gap-2 text-[10px] text-slate-500">
              <span className="text-cyan">{spatial.data?.verified ?? 0} verified</span>
              <span className="text-amber">{spatial.data?.estimated ?? 0} estimated</span>
            </div>
          </div>

          <div className="relative aspect-[16/9] w-full bg-[#04070e]">
            {objects.length === 0 ? (
              <div className="flex h-full items-center justify-center text-sm text-slate-500">
                No objects to place yet.
              </div>
            ) : (
              <svg viewBox={`0 0 ${W} ${H}`} className="h-full w-full">
                <defs>
                  <pattern id="map-grid" width="50" height="50" patternUnits="userSpaceOnUse">
                    <path d="M 50 0 L 0 0 0 50" fill="none" stroke="rgba(34,211,238,0.08)" strokeWidth="1" />
                  </pattern>
                </defs>
                <rect width={W} height={H} fill="url(#map-grid)" />

                {visibleRelations.map((relation) => {
                  const from = center(relation.subject_id);
                  const to = center(relation.target_id);
                  if (!from || !to) return null;
                  const active = hovered === relation.id;
                  return (
                    <line
                      key={relation.id}
                      x1={from.x}
                      y1={from.y}
                      x2={to.x}
                      y2={to.y}
                      stroke={relation.state === "verified" ? "#22d3ee" : "#a855f7"}
                      strokeWidth={active ? 2.4 : 1}
                      strokeDasharray={relation.state === "verified" ? undefined : "6 5"}
                      opacity={active ? 0.95 : 0.18 + relation.confidence * 0.35}
                    />
                  );
                })}

                {objects.map((object) => {
                  if (!object.box) return null;
                  const [x1, y1, x2, y2] = object.box;
                  const color = labelColor(object.label);
                  const cx = ((x1 + x2) / 2) * W;
                  return (
                    <g
                      key={object.id}
                      className="cursor-pointer"
                      onClick={() => onSelectObject(object.id)}
                    >
                      <rect
                        x={x1 * W}
                        y={y1 * H}
                        width={Math.max(6, (x2 - x1) * W)}
                        height={Math.max(6, (y2 - y1) * H)}
                        rx={6}
                        fill={color}
                        fillOpacity={0.14}
                        stroke={color}
                        strokeOpacity={0.8}
                        strokeWidth={1.4}
                      />
                      <circle cx={cx} cy={y1 * H - 8} r={3} fill={color} />
                      <text
                        x={cx}
                        y={y1 * H - 14}
                        textAnchor="middle"
                        fontSize={13}
                        fill="#dbeafe"
                        style={{ pointerEvents: "none" }}
                      >
                        {object.name}
                      </text>
                    </g>
                  );
                })}
              </svg>
            )}
          </div>

          <div className="flex flex-wrap items-center gap-4 border-t border-white/10 px-4 py-2.5 text-[10px] uppercase tracking-[0.14em] text-slate-500">
            <span className="text-cyan">— verified in-frame</span>
            <span className="text-violet">--- estimated</span>
            <span className="ml-auto normal-case tracking-normal text-slate-600">
              boxes are the last retained observation, not a live estimate
            </span>
          </div>
        </Glass>

        <div className="space-y-4">
          <Glass>
            <SectionHeader title="Relations" subtitle="Sorted by frequency, then confidence." />
            {visibleRelations.length === 0 ? (
              <p className="text-sm text-slate-500">No relations match this filter.</p>
            ) : (
              <div className="scroll-area max-h-[46vh] space-y-1.5 pr-1">
                {visibleRelations.slice(0, 60).map((relation) => (
                  <div
                    key={relation.id}
                    onMouseEnter={() => setHovered(relation.id)}
                    onMouseLeave={() => setHovered(null)}
                    className={cx(
                      "flex items-center gap-2 rounded-lg border px-2.5 py-1.5 text-[11px] transition",
                      hovered === relation.id
                        ? "border-cyan/40 bg-cyan/5"
                        : "border-white/10 bg-black/20"
                    )}
                  >
                    <span className="truncate text-slate-200">{relation.subject}</span>
                    <span className="text-slate-500">{relation.predicate}</span>
                    <span className="truncate text-slate-200">{relation.target ?? "—"}</span>
                    <span className="ml-auto flex shrink-0 items-center gap-1.5">
                      <Badge tone={relation.state === "verified" ? "cyan" : "violet"}>
                        {relation.state === "verified" ? "verified" : "estimated"}
                      </Badge>
                      <span className="mono text-[10px] text-slate-500">
                        {relation.confidence.toFixed(2)}
                      </span>
                    </span>
                  </div>
                ))}
              </div>
            )}
          </Glass>

          <Glass>
            <SectionHeader title="Objects" subtitle="Click to open its evidence trail." />
            <div className="flex flex-wrap gap-1.5">
              {objects.map((object) => (
                <button
                  key={object.id}
                  type="button"
                  onClick={() => onSelectObject(object.id)}
                  className="chip hover:border-cyan/40"
                >
                  <span
                    className="h-1.5 w-1.5 rounded-full"
                    style={{ background: labelColor(object.label) }}
                  />
                  <span className="text-slate-200">{object.name}</span>
                  <span className="mono text-[10px] text-slate-500">{object.zone ?? "—"}</span>
                </button>
              ))}
              {objects.length === 0 ? <p className="text-sm text-slate-500">No objects.</p> : null}
            </div>
            <p className="mt-3 text-[11px] leading-relaxed text-slate-500">
              Relations are pairwise and independent of capture resolution. “on/under” requires
              horizontal overlap with a small vertical gap, so they are only emitted when the geometry
              supports it. Last update{" "}
              {relativeTime(
                objects.reduce<string | null>(
                  (latest, object) =>
                    object.observed_at && (!latest || object.observed_at > latest)
                      ? object.observed_at
                      : latest,
                  null
                )
              )}
              .
            </p>
          </Glass>
        </div>
      </div>
    </div>
  );
}
