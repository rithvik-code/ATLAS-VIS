import { useCallback, useEffect, useMemo, useState } from "react";

export type PerfMode = "cinematic" | "balanced" | "efficient";

const STORAGE_KEY = "atlas.perf-mode";

export const PERF_LABELS: Record<PerfMode, string> = {
  cinematic: "Cinematic",
  balanced: "Balanced",
  efficient: "Efficient",
};

export const PERF_DETAIL: Record<PerfMode, string> = {
  cinematic: "Full 3D network, particles, auto-rotation",
  balanced: "3D network, reduced particles, higher FPS",
  efficient: "No WebGL: SVG network only, minimal animation",
};

export function usePerfMode(): [PerfMode, (mode: PerfMode) => void] {
  const [mode, setMode] = useState<PerfMode>(() => {
    const stored = typeof window !== "undefined" ? window.localStorage.getItem(STORAGE_KEY) : null;
    if (stored === "cinematic" || stored === "balanced" || stored === "efficient") return stored;
    return "balanced";
  });

  const update = useCallback((next: PerfMode) => {
    setMode(next);
    try {
      window.localStorage.setItem(STORAGE_KEY, next);
    } catch {
      /* storage may be disabled */
    }
  }, []);

  return [mode, update];
}

export function usePrefersReducedMotion(): boolean {
  const query = "(prefers-reduced-motion: reduce)";
  const [reduced, setReduced] = useState(() =>
    typeof window !== "undefined" ? window.matchMedia(query).matches : false
  );
  useEffect(() => {
    const media = window.matchMedia(query);
    const handler = () => setReduced(media.matches);
    media.addEventListener("change", handler);
    return () => media.removeEventListener("change", handler);
  }, []);
  return reduced;
}

export function useWebGL(): boolean {
  return useMemo(() => {
    try {
      const canvas = document.createElement("canvas");
      return Boolean(canvas.getContext("webgl2") || canvas.getContext("webgl"));
    } catch {
      return false;
    }
  }, []);
}
