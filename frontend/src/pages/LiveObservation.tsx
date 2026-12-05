import { useCallback, useEffect, useRef, useState } from "react";
import { api, type LiveFrameResponse } from "../lib/api";
import { Badge, EvidenceThumb, Glass, SectionHeader, cx } from "../components/ui";

interface Box {
  object_id: number;
  label: string;
  name: string;
  box: [number, number, number, number];
  confidence: number;
  identity_confidence: number;
  identity_state: string;
  zone: string;
}

interface Change {
  kind: string;
  object_id: number | null;
  label: string;
  description: string;
  confidence: number;
  severity: string;
  at: string;
}

const captureInterval = 1200;

export default function LiveObservation({ refreshAll }: { refreshAll: () => void }) {
  const videoRef = useRef<HTMLVideoElement | null>(null);
  const canvasRef = useRef<HTMLCanvasElement | null>(null);
  const streamRef = useRef<MediaStream | null>(null);
  const timerRef = useRef<number | null>(null);
  const sessionRef = useRef<number | null>(null);
  const busyRef = useRef(false);
  const mounted = useRef(true);
  const shellRef = useRef<HTMLDivElement | null>(null);

  const [fullscreen, setFullscreen] = useState(false);

  const [running, setRunning] = useState(false);
  const [starting, setStarting] = useState(false);
  const [error, setError] = useState<string | null>(null);
  const [boxes, setBoxes] = useState<Box[]>([]);
  const [changes, setChanges] = useState<Change[]>([]);
  const [info, setInfo] = useState({ session: 0, frames: 0, objects: 0, detections: 0 });
  const [lastEvidence, setLastEvidence] = useState<string | null>(null);
  const [notice, setNotice] = useState<string | null>(null);

  const stopTracks = useCallback(() => {
    if (timerRef.current !== null) {
      window.clearInterval(timerRef.current);
      timerRef.current = null;
    }
    streamRef.current?.getTracks().forEach((track) => track.stop());
    streamRef.current = null;
    if (videoRef.current) videoRef.current.srcObject = null;
  }, []);

  const applyResult = useCallback((result: LiveFrameResponse) => {
    setBoxes(result.outcome.boxes);
    setInfo({
      session: result.session_id,
      frames: result.processed_frames,
      objects: result.objects,
      detections: result.outcome.detections,
    });
    if (result.outcome.changes.length > 0) {
      const stamped = result.outcome.changes.map((change) => ({
        ...change,
        at: new Date().toISOString(),
      }));
      setChanges((previous) => [...stamped, ...previous].slice(0, 10));
    }
    const withEvidence = result.outcome.boxes.find((box) => box.object_id);
    if (withEvidence) setLastEvidence(null);
  }, []);

  const capture = useCallback(async () => {
    const video = videoRef.current;
    const canvas = canvasRef.current;
    if (!video || !canvas || sessionRef.current === null || busyRef.current) return;
    if (!video.videoWidth || video.readyState < 2) return;
    busyRef.current = true;
    try {
      const width = 640;
      const height = Math.round((width * video.videoHeight) / video.videoWidth);
      canvas.width = width;
      canvas.height = height;
      const context = canvas.getContext("2d");
      if (!context) return;
      context.drawImage(video, 0, 0, width, height);
      const frame = canvas.toDataURL("image/jpeg", 0.72);
      try {
        const result = await api.liveFrame(sessionRef.current, frame);
        if (!mounted.current) return;
        setNotice(null);
        setError(null);
        applyResult(result);
      } catch (err) {
        // Live sessions live in server memory, so a redeploy, an idle sleep or a
        // restart drops them. Rather than stranding the user on a 404, open a
        // fresh session and retry the frame in it.
        const message = err instanceof Error ? err.message : String(err);
        if (!message.includes("is not active")) throw err;
        const started = await api.liveStart(`Live observation · ${new Date().toLocaleTimeString()}`);
        if (!mounted.current) return;
        sessionRef.current = started.session_id;
        const result = await api.liveFrame(started.session_id, frame);
        if (!mounted.current) return;
        setNotice(
          `The server restarted, so this continues in session ${started.session_id}. ` +
            `Earlier frames are already stored.`
        );
        setError(null);
        applyResult(result);
      }
    } catch (err) {
      if (mounted.current) setError(err instanceof Error ? err.message : String(err));
    } finally {
      busyRef.current = false;
    }
  }, [applyResult]);

  const start = async () => {
    setError(null);
    setStarting(true);
    try {
      const stream = await navigator.mediaDevices.getUserMedia({
        video: { width: { ideal: 1280 }, height: { ideal: 720 } },
        audio: false,
      });
      streamRef.current = stream;
      if (videoRef.current) {
        videoRef.current.srcObject = stream;
        await videoRef.current.play().catch(() => undefined);
      }
      const { session_id } = await api.liveStart(`Live observation · ${new Date().toLocaleTimeString()}`);
      sessionRef.current = session_id;
      setRunning(true);
      setChanges([]);
      setBoxes([]);
      timerRef.current = window.setInterval(() => void capture(), captureInterval);
      await capture();
    } catch (err) {
      stopTracks();
      const message =
        err instanceof DOMException && (err.name === "NotAllowedError" || err.name === "NotFoundError")
          ? "Camera permission was denied or no camera is available. Grant access in the browser and try again."
          : err instanceof Error
            ? err.message
            : String(err);
      setError(message);
    } finally {
      setStarting(false);
    }
  };

  const stop = async () => {
    stopTracks();
    setRunning(false);
    setBoxes([]);
    const sessionId = sessionRef.current;
    sessionRef.current = null;
    if (sessionId !== null) {
      try {
        await api.liveStop(sessionId);
      } catch (err) {
        // A restarted server has nothing to finalise; that is not an error the
        // user needs to see after pressing Stop.
        const message = err instanceof Error ? err.message : String(err);
        if (!message.includes("is not active")) setError(message);
      }
      refreshAll();
    }
  };

  const toggleFullscreen = useCallback(async () => {
    const shell = shellRef.current;
    if (!shell) return;
    if (document.fullscreenElement) {
      await document.exitFullscreen().catch(() => undefined);
      setFullscreen(false);
      return;
    }
    if (fullscreen) {
      setFullscreen(false);
      return;
    }
    // Take over the viewport immediately. Native fullscreen is an enhancement:
    // it can be blocked, or its promise can stay pending without a user gesture,
    // so the in-page overlay must never wait on it.
    setFullscreen(true);
    const request = shell.requestFullscreen?.();
    if (request) {
      await Promise.race([
        request.catch(() => undefined),
        new Promise((resolve) => window.setTimeout(resolve, 400)),
      ]);
    }
  }, [fullscreen]);

  useEffect(() => {
    const handler = () => setFullscreen(Boolean(document.fullscreenElement));
    document.addEventListener("fullscreenchange", handler);
    return () => document.removeEventListener("fullscreenchange", handler);
  }, []);

  useEffect(() => {
    const handler = (event: KeyboardEvent) => {
      const target = event.target as HTMLElement | null;
      if (target && (target.tagName === "INPUT" || target.tagName === "TEXTAREA" || target.isContentEditable)) {
        return;
      }
      if (event.key === "f" || event.key === "F") {
        event.preventDefault();
        void toggleFullscreen();
      }
      if (event.key === "Escape") setFullscreen(false);
    };
    window.addEventListener("keydown", handler);
    return () => window.removeEventListener("keydown", handler);
  }, [toggleFullscreen]);

  useEffect(() => {
    mounted.current = true;
    return () => {
      mounted.current = false;
      stopTracks();
      const sessionId = sessionRef.current;
      sessionRef.current = null;
      if (sessionId !== null) {
        void api.liveStop(sessionId).catch(() => undefined);
      }
    };
  }, [stopTracks]);

  return (
    <div
      ref={shellRef}
      className={cx(
        "space-y-5",
        fullscreen && "fixed inset-0 z-50 overflow-y-auto bg-[#05070f] px-4 py-4 md:px-6"
      )}
    >
      <SectionHeader
        eyebrow="live observation"
        title="Record the space you are in"
        subtitle="Frames are captured from your webcam, processed by the same detector, tracker and memory engine as batch ingestion, and persisted as evidence."
        actions={
          <div className="flex flex-wrap items-center gap-2">
            <button className="btn-ghost" onClick={() => void toggleFullscreen()} title="Toggle fullscreen (F)">
              {fullscreen ? "Exit fullscreen" : "Fullscreen"}
            </button>
            {running ? (
              <button className="btn-ghost" onClick={() => void stop()}>
                Stop and finalise
              </button>
            ) : (
              <button className="btn-primary" onClick={() => void start()} disabled={starting}>
                {starting ? "Starting camera…" : "Start live session"}
              </button>
            )}
          </div>
        }
      />

      {error ? (
        <div className="rounded-xl border border-rose/30 bg-rose/10 p-4 text-sm text-rose">{error}</div>
      ) : null}
      {notice ? (
        <div className="rounded-xl border border-amber/30 bg-amber/10 p-4 text-[12px] text-amber">
          {notice}
        </div>
      ) : null}

      <div className={cx("grid gap-4", fullscreen ? "xl:grid-cols-[1fr_380px]" : "xl:grid-cols-[1.5fr_1fr]")}>
        <Glass padded={false} className="overflow-hidden">
          <div
            className={cx("relative w-full bg-black", fullscreen ? "h-[calc(100vh-220px)] min-h-[320px]" : "aspect-video")}
            onDoubleClick={() => void toggleFullscreen()}
            title="Double-click to toggle fullscreen"
          >
            <video
              ref={videoRef}
              playsInline
              muted
              className="h-full w-full object-contain"
              aria-label="Webcam preview"
            />
            <canvas ref={canvasRef} className="hidden" />

            {boxes.map((box) => (
              <div
                key={`${box.object_id}-${box.label}`}
                className={cx(
                  "pointer-events-none absolute rounded border-2",
                  box.identity_state === "confirmed"
                    ? "border-cyan"
                    : box.identity_state === "hypothesis"
                      ? "border-amber"
                      : "border-violet"
                )}
                style={{
                  left: `${box.box[0] * 100}%`,
                  top: `${box.box[1] * 100}%`,
                  width: `${Math.max(0, box.box[2] - box.box[0]) * 100}%`,
                  height: `${Math.max(0, box.box[3] - box.box[1]) * 100}%`,
                }}
              >
                <span className="absolute -top-5 left-0 whitespace-nowrap rounded bg-black/80 px-1.5 py-0.5 text-[10px] font-medium text-white">
                  {box.name} · {box.confidence.toFixed(2)}
                </span>
              </div>
            ))}

            {!running ? (
              <div className="absolute inset-0 flex flex-col items-center justify-center gap-2 bg-black/60 text-center">
                <div className="text-sm font-semibold text-white">Camera is off</div>
                <p className="max-w-sm text-xs text-slate-400">
                  Starting a live session asks the browser for webcam access. Nothing leaves this
                  machine.
                </p>
              </div>
            ) : null}

            {fullscreen ? (
              <button
                type="button"
                className="absolute right-3 top-3 rounded-full border border-white/15 bg-black/70 px-3 py-1 text-[10px] font-semibold uppercase tracking-wider text-slate-200 hover:border-cyan/50 hover:text-white"
                onClick={() => void toggleFullscreen()}
              >
                exit · esc
              </button>
            ) : null}

            <div className="absolute left-3 top-3 flex gap-2">
              <span
                className={cx(
                  "inline-flex items-center gap-1.5 rounded-full px-2.5 py-1 text-[10px] font-semibold uppercase tracking-wider",
                  running ? "bg-rose/20 text-rose" : "bg-white/10 text-slate-300"
                )}
              >
                <span className={cx("h-1.5 w-1.5 rounded-full", running ? "bg-rose animate-pulseSoft" : "bg-slate-500")} />
                {running ? "recording" : "idle"}
              </span>
              {running ? (
                <span className="rounded-full bg-black/60 px-2.5 py-1 text-[10px] text-slate-300">
                  {(captureInterval / 1000).toFixed(1)} s frame interval
                </span>
              ) : null}
            </div>
          </div>
          <div className="grid grid-cols-2 gap-3 border-t border-white/10 p-4 md:grid-cols-4">
            <div>
              <div className="label">session</div>
              <div className="mono mt-1 text-sm text-slate-200">{info.session || "—"}</div>
            </div>
            <div>
              <div className="label">frames processed</div>
              <div className="mono mt-1 text-sm text-cyan">{info.frames}</div>
            </div>
            <div>
              <div className="label">detections</div>
              <div className="mono mt-1 text-sm text-slate-200">{info.detections}</div>
            </div>
            <div>
              <div className="label">remembered objects</div>
              <div className="mono mt-1 text-sm text-violet">{info.objects}</div>
            </div>
          </div>
        </Glass>

        <div className="space-y-4">
          <Glass>
            <SectionHeader title="Change feed" subtitle="Detected while you record." />
            {changes.length === 0 ? (
              <p className="text-sm text-slate-500">
                No changes yet. Move an object into view to create an appearance event.
              </p>
            ) : (
              <ul className="space-y-2.5">
                {changes.map((change, index) => (
                  <li key={`${change.at}-${index}`} className="flex items-start gap-2.5">
                    <Badge
                      tone={
                        change.kind === "appear"
                          ? "mint"
                          : change.kind === "disappear"
                            ? "rose"
                            : change.kind === "move"
                              ? "amber"
                              : "violet"
                      }
                    >
                      {change.kind}
                    </Badge>
                    <div className="min-w-0 flex-1">
                      <p className="text-[12px] leading-snug text-slate-300">{change.description}</p>
                      <p className="mono text-[10px] text-slate-500">
                        {new Date(change.at).toLocaleTimeString()} · conf {change.confidence.toFixed(2)}
                      </p>
                    </div>
                  </li>
                ))}
              </ul>
            )}
          </Glass>

          <Glass>
            <SectionHeader title="How live memory behaves" />
            <ul className="space-y-2 text-[12px] leading-relaxed text-slate-400">
              <li>
                Every accepted frame goes through detection, tracking, identity resolution and the
                change engine; nothing is simulated.
              </li>
              <li>
                Evidence crops are written to <span className="mono text-slate-300">data/evidence/</span> and
                remain browsable in Visual Memory after you stop.
              </li>
              <li>
                Detection runs on the ONNX YOLO model, so a person standing still is labelled
                `person`. If the model is missing the server falls back to foreground subtraction,
                which can only report generic `object` — `/api/status` shows which one is live.
              </li>
              <li>
                A live session lives in server memory: if the server restarts or sleeps, a new
                session starts automatically and the page tells you, instead of failing.
              </li>
              <li>
                Ambiguous identity matches become hypotheses, never silent merges.
              </li>
            </ul>
            <div className="mt-3">
              <EvidenceThumb path={lastEvidence} alt="latest evidence" className="h-20 w-full" />
            </div>
          </Glass>
        </div>
      </div>
    </div>
  );
}
