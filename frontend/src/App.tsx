import { useEffect, useMemo, useState } from "react";
import { AnimatePresence, motion } from "framer-motion";
import { api, useApi, type Graph, type GraphNode } from "./lib/api";
import { PERF_DETAIL, PERF_LABELS, usePerfMode, usePrefersReducedMotion, type PerfMode } from "./lib/theme";
import { cx, PerfPill } from "./components/ui";
import Overview from "./pages/Overview";
import LiveObservation from "./pages/LiveObservation";
import VisualMemory from "./pages/VisualMemory";
import Timeline from "./pages/Timeline";
import SpatialMap from "./pages/SpatialMap";
import AskAtlas from "./pages/AskAtlas";
import ResearchLab from "./pages/ResearchLab";

type SectionId = "overview" | "live" | "memory" | "timeline" | "spatial" | "ask" | "research";

const SECTIONS: Array<{
  id: SectionId;
  label: string;
  hint: string;
  path: string;
}> = [
  { id: "overview", label: "Overview", hint: "System state and memory network", path: "M4 10.5 12 4l8 6.5V20H4z" },
  { id: "live", label: "Live Observation", hint: "Webcam into persistent memory", path: "M2 12s3.5-6 10-6 10 6 10 6-3.5 6-10 6S2 12 2 12Zm10 2.5a2.5 2.5 0 1 0 0-5 2.5 2.5 0 0 0 0 5Z" },
  { id: "memory", label: "Visual Memory", hint: "Objects, evidence and identity", path: "M4 5h7v7H4zM13 5h7v7h-7zM4 14h7v5H4zM13 14h7v5h-7z" },
  { id: "timeline", label: "Timeline", hint: "Change events over time", path: "M12 7v5l3 2M12 3a9 9 0 1 0 9 9" },
  { id: "spatial", label: "Spatial Map", hint: "Verified vs estimated relations", path: "M12 4v6m0 4v6M4 12h6m4 0h6M7 7l3 3m4 4 3 3M17 7l-3 3m-4 4-3 3" },
  { id: "ask", label: "Ask ATLAS", hint: "Evidence-backed answers", path: "M4 6h16v9H9l-5 4z" },
  { id: "research", label: "Research Lab", hint: "Measured evaluation", path: "M9 3h6v4l4 10a3 3 0 0 1-3 4H8a3 3 0 0 1-3-4L9 7zM9 13h6" },
];

function NavIcon({ path, className }: { path: string; className?: string }) {
  return (
    <svg
      viewBox="0 0 24 24"
      fill="none"
      stroke="currentColor"
      strokeWidth="1.5"
      strokeLinecap="round"
      strokeLinejoin="round"
      className={className}
      aria-hidden="true"
    >
      <path d={path} />
    </svg>
  );
}

export default function App() {
  const [section, setSection] = useState<SectionId>(() => {
    const hash = window.location.hash.replace("#", "") as SectionId;
    return SECTIONS.some((item) => item.id === hash) ? hash : "overview";
  });
  const [mode, setMode] = usePerfMode();
  const reducedMotion = usePrefersReducedMotion();
  const [selectedObject, setSelectedObject] = useState<number | null>(null);

  const status = useApi(() => api.status(), [], 20000);
  const graphState = useApi(() => api.graph(), [], 25000);

  const graph: Graph = useMemo(
    () => graphState.data ?? { nodes: [], links: [] },
    [graphState.data]
  );

  useEffect(() => {
    window.location.hash = section;
  }, [section]);

  const handleSelectNode = (node: GraphNode) => {
    setSelectedObject(node.object_id);
    setSection("memory");
  };

  const refreshAll = () => {
    status.reload();
    graphState.reload();
  };

  const stats = status.data?.stats;
  const online = Boolean(status.data) && !status.error;

  const pageProps = { refreshAll };

  return (
    <div className="flex h-screen w-screen text-slate-200">
      <div className="app-background" />
      <div className="app-grid" />

      {/* sidebar */}
      <aside className="hidden w-[264px] shrink-0 flex-col border-r border-white/10 bg-black/20 px-4 py-5 backdrop-blur-xl md:flex">
        <div className="flex items-center gap-3 px-1">
          <div className="relative flex h-10 w-10 items-center justify-center">
            <span className="absolute inset-0 rounded-xl bg-gradient-to-br from-cyan/30 to-violet/30 blur-md" />
            <span className="relative flex h-10 w-10 items-center justify-center rounded-xl border border-white/15 bg-black/50">
              <svg viewBox="0 0 24 24" className="h-5 w-5 text-cyan" fill="none" stroke="currentColor" strokeWidth="1.6">
                <path d="M12 3 3.8 7.5v9L12 21l8.2-4.5v-9z" />
                <path d="M12 3v18M3.8 7.5 12 12l8.2-4.5" opacity="0.55" />
              </svg>
            </span>
          </div>
          <div>
            <div className="text-[15px] font-semibold tracking-[0.18em] text-white">ATLAS</div>
            <div className="text-[10px] uppercase tracking-[0.14em] text-slate-500">
              persistent visual memory
            </div>
          </div>
        </div>

        <nav className="mt-7 flex flex-col gap-1" aria-label="Sections">
          {SECTIONS.map((item) => {
            const active = item.id === section;
            return (
              <button
                key={item.id}
                type="button"
                onClick={() => setSection(item.id)}
                className={cx(
                  "group relative flex items-center gap-3 rounded-xl px-3 py-2.5 text-left transition",
                  active ? "text-white" : "text-slate-400 hover:text-slate-200"
                )}
              >
                {active ? (
                  <motion.span
                    layoutId="nav-active"
                    className="absolute inset-0 rounded-xl border border-cyan/25 bg-gradient-to-r from-cyan/10 to-violet/10"
                    transition={{ type: "spring", stiffness: 380, damping: 32 }}
                  />
                ) : null}
                <NavIcon path={item.path} className={cx("relative h-[18px] w-[18px]", active ? "text-cyan" : "")} />
                <span className="relative flex-1">
                  <span className="block text-[13px] font-medium">{item.label}</span>
                  <span className="block text-[10px] text-slate-500">{item.hint}</span>
                </span>
              </button>
            );
          })}
        </nav>

        <div className="mt-auto space-y-3 pt-6">
          <div className="rounded-xl border border-white/10 bg-white/[0.03] p-3">
            <div className="label mb-2">Performance</div>
            <div className="flex gap-1 rounded-lg bg-black/40 p-1">
              {(Object.keys(PERF_LABELS) as PerfMode[]).map((key) => (
                <PerfPill key={key} active={mode === key} onClick={() => setMode(key)} title={PERF_DETAIL[key]}>
                  {PERF_LABELS[key]}
                </PerfPill>
              ))}
            </div>
            <p className="mt-2 text-[10px] leading-relaxed text-slate-500">
              {PERF_DETAIL[mode]}
              {reducedMotion ? " · reduced motion detected" : ""}
            </p>
          </div>

          <div className="space-y-1.5 rounded-xl border border-white/10 bg-white/[0.03] p-3 text-[10px] text-slate-500">
            <div className="flex items-center justify-between">
              <span>detector</span>
              <span className="mono text-slate-300">{status.data?.detector ?? "—"}</span>
            </div>
            <div className="flex items-center justify-between">
              <span>embedder</span>
              <span className="mono truncate pl-2 text-slate-300" title={status.data?.embedder}>
                {status.data?.embedder ?? "—"}
              </span>
            </div>
            <div className="flex items-center justify-between">
              <span>index</span>
              <span className="mono text-slate-300">{status.data?.vector_backend ?? "—"}</span>
            </div>
            <div className="flex items-center justify-between">
              <span>vlm</span>
              <span className={cx("mono", status.data?.vlm?.available ? "text-mint" : "text-slate-500")}>
                {status.data?.vlm?.available ? "active" : "off"}
              </span>
            </div>
          </div>
        </div>
      </aside>

      {/* main */}
      <div className="flex min-w-0 flex-1 flex-col">
        <header className="flex flex-wrap items-center gap-3 border-b border-white/10 bg-black/20 px-4 py-3 backdrop-blur-xl md:px-6">
          <div className="flex items-center gap-2 md:hidden">
            <span className="text-sm font-semibold tracking-[0.18em] text-white">ATLAS</span>
          </div>

          <div className="hidden items-center gap-2 md:flex">
            <span
              className={cx(
                "h-2 w-2 rounded-full",
                online ? "bg-mint animate-pulseSoft" : "bg-rose"
              )}
            />
            <span className="text-[11px] uppercase tracking-[0.16em] text-slate-400">
              {online ? "memory online" : status.loading ? "connecting…" : "backend offline"}
            </span>
          </div>

          <div className="ml-auto flex flex-wrap items-center gap-2">
            <span className="chip">
              <span className="text-slate-500">objects</span>
              <span className="mono text-cyan">{stats?.objects ?? 0}</span>
            </span>
            <span className="chip">
              <span className="text-slate-500">evidence</span>
              <span className="mono text-cyan">{stats?.observations ?? 0}</span>
            </span>
            <span className="chip">
              <span className="text-slate-500">events</span>
              <span className="mono text-violet">{stats?.events ?? 0}</span>
            </span>
            <span className="chip hidden lg:inline-flex">
              <span className="text-slate-500">hypotheses</span>
              <span className="mono text-amber">{stats?.open_hypotheses ?? 0}</span>
            </span>
          </div>
        </header>

        {/* mobile nav */}
        <div className="flex gap-1 overflow-x-auto border-b border-white/10 bg-black/10 px-3 py-2 md:hidden">
          {SECTIONS.map((item) => (
            <button
              key={item.id}
              type="button"
              onClick={() => setSection(item.id)}
              className={cx(
                "whitespace-nowrap rounded-lg px-3 py-1.5 text-[11px] font-medium",
                item.id === section ? "bg-white/10 text-white" : "text-slate-400"
              )}
            >
              {item.label}
            </button>
          ))}
        </div>

        <main className="scroll-area flex-1 px-4 py-5 md:px-7 md:py-6">
          <div className="mx-auto max-w-[1480px]">
            {status.error && !status.data ? (
              <div className="glass mb-4 border-rose/30 p-4 text-sm text-rose">
                Cannot reach the ATLAS API at <span className="mono">/api</span>: {status.error}
                <div className="mt-1 text-rose/80">
                  Start the backend with <span className="mono">python backend/run.py</span>.
                </div>
              </div>
            ) : null}

            <AnimatePresence mode="wait">
              <motion.div
                key={section}
                initial={{ opacity: 0, y: reducedMotion ? 0 : 8 }}
                animate={{ opacity: 1, y: 0 }}
                exit={{ opacity: 0, y: reducedMotion ? 0 : -6 }}
                transition={{ duration: reducedMotion ? 0 : 0.22 }}
              >
                {section === "overview" ? (
                  <Overview
                    status={status.data}
                    loading={status.loading}
                    graph={graph}
                    mode={mode}
                    onSelect={handleSelectNode}
                    onNavigate={setSection}
                    {...pageProps}
                  />
                ) : null}
                {section === "live" ? <LiveObservation {...pageProps} /> : null}
                {section === "memory" ? (
                  <VisualMemory selectedId={selectedObject} onSelect={setSelectedObject} {...pageProps} />
                ) : null}
                {section === "timeline" ? <Timeline /> : null}
                {section === "spatial" ? (
                  <SpatialMap onSelectObject={(id) => { setSelectedObject(id); setSection("memory"); }} />
                ) : null}
                {section === "ask" ? <AskAtlas /> : null}
                {section === "research" ? <ResearchLab /> : null}
              </motion.div>
            </AnimatePresence>
          </div>
        </main>
      </div>
    </div>
  );
}
