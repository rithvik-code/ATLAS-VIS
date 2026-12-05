import { useEffect, useState } from "react";
import { api, type BillingStatus } from "../lib/api";
import { Glass, Spinner, cx } from "../components/ui";

type Stage = "idle" | "redirecting" | "verifying" | "cancelled" | "error";

const INCLUDED = [
  "the full dashboard: objects, evidence, timeline, spatial relations",
  "live observation from your webcam into the same memory",
  "grounded question answering over what was actually observed",
  "the shared demo memory on this instance",
];

export default function Paywall({
  status,
  onRecheck,
}: {
  status: BillingStatus;
  onRecheck: () => void;
}) {
  const [stage, setStage] = useState<Stage>("idle");
  const [error, setError] = useState<string | null>(null);

  // Stripe sends the browser back here with ?checkout=success&session_id=...
  // The session is verified server-side against Stripe before access is given.
  useEffect(() => {
    const params = new URLSearchParams(window.location.search);
    if (params.get("checkout") === "cancelled") setStage("cancelled");
    const sessionId = params.get("session_id");
    if (params.get("checkout") !== "success" || !sessionId) return;
    let cancelled = false;
    setStage("verifying");
    api
      .billingSession(sessionId)
      .then((result) => {
        if (cancelled) return;
        if (result.entitled) {
          window.location.replace("/");
        } else {
          setStage("idle");
          setError("Stripe reported this checkout as incomplete.");
        }
      })
      .catch((err) => {
        if (cancelled) return;
        setStage("error");
        setError(err instanceof Error ? err.message : String(err));
      });
    return () => {
      cancelled = true;
    };
  }, []);

  const subscribe = async () => {
    setError(null);
    setStage("redirecting");
    try {
      const { url } = await api.billingCheckout();
      window.location.assign(url);
    } catch (err) {
      setStage("error");
      setError(err instanceof Error ? err.message : String(err));
    }
  };

  const busy = stage === "redirecting" || stage === "verifying";

  return (
    <div className="relative flex min-h-screen w-screen items-center justify-center px-4 py-10 text-slate-200">
      <div className="app-background" />
      <div className="app-grid" />

      <div className="relative w-full max-w-xl">
        <div className="flex items-center gap-3">
          <span className="relative flex h-10 w-10 items-center justify-center">
            <span className="absolute inset-0 rounded-xl bg-gradient-to-br from-cyan/30 to-violet/30 blur-md" />
            <span className="relative flex h-10 w-10 items-center justify-center rounded-xl border border-white/15 bg-black/50">
              <svg viewBox="0 0 24 24" className="h-5 w-5 text-cyan" fill="none" stroke="currentColor" strokeWidth="1.6">
                <path d="M12 3 3.8 7.5v9L12 21l8.2-4.5v-9z" />
                <path d="M12 3v18M3.8 7.5 12 12l8.2-4.5" opacity="0.55" />
              </svg>
            </span>
          </span>
          <div>
            <div className="text-[15px] font-semibold tracking-[0.18em] text-white">ATLAS</div>
            <div className="text-[10px] uppercase tracking-[0.14em] text-slate-500">
              persistent visual memory
            </div>
          </div>
        </div>

        <Glass className="mt-6 space-y-5">
          <div>
            <div className="label text-cyan/80">paid access</div>
            <h1 className="mt-1 text-xl font-semibold tracking-tight text-white">
              This memory is private
            </h1>
            <p className="mt-2 text-[13px] leading-relaxed text-slate-400">
              ATLAS keeps every object it has seen, with the frames that prove it. This instance is
              gated so only subscribers can read that memory.
            </p>
          </div>

          <div className="rounded-xl border border-white/10 bg-black/25 p-4">
            <div className="flex items-baseline justify-between gap-3">
              <div>
                <div className="label">subscription</div>
                <div className="mt-1 text-2xl font-semibold tracking-tight text-white">
                  {status.price_label || "Set a price"}
                </div>
              </div>
              <span className="chip">
                <span className="text-slate-500">billing</span>
                <span className="mono text-cyan">stripe</span>
              </span>
            </div>
            <ul className="mt-3 space-y-1.5 text-[11px] leading-relaxed text-slate-400">
              {INCLUDED.map((item) => (
                <li key={item} className="flex gap-2">
                  <span className="mt-[3px] h-1 w-1 shrink-0 rounded-full bg-cyan/70" />
                  {item}
                </li>
              ))}
            </ul>
          </div>

          <button
            type="button"
            className={cx("btn-primary w-full", busy && "opacity-70")}
            onClick={() => void subscribe()}
            disabled={busy}
          >
            {stage === "redirecting"
              ? "Opening Stripe…"
              : stage === "verifying"
                ? "Verifying payment…"
                : "Subscribe with Stripe"}
          </button>

          {stage === "cancelled" ? (
            <p className="text-[11px] text-amber">Checkout cancelled — nothing was charged.</p>
          ) : null}
          {error ? <p className="text-[11px] leading-relaxed text-rose">{error}</p> : null}

          {stage === "verifying" ? <Spinner label="Checking the checkout with Stripe…" /> : null}

          <div className="flex flex-wrap items-center justify-between gap-2 border-t border-white/10 pt-3 text-[10px] text-slate-500">
            <span>
              Access is tied to this browser. Already subscribed?{" "}
              <button type="button" className="text-cyan hover:underline" onClick={onRecheck}>
                Re-check access
              </button>
            </span>
            <a className="text-slate-400 hover:text-white" href="/api/health">
              status
            </a>
          </div>

          {!status.enabled ? (
            <p className="text-[11px] text-slate-500">
              Billing is not configured on this server, so this gate is inactive.
            </p>
          ) : null}
        </Glass>

        <p className="mt-4 px-1 text-[10px] leading-relaxed text-slate-600">
          Payments are processed by Stripe; ATLAS never sees your card. Cancelling stops access when
          the current period ends.
        </p>
      </div>
    </div>
  );
}
