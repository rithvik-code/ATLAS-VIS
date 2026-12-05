import type { ReactNode } from "react";
import { useState } from "react";
import { mediaUrl } from "../lib/api";

export const cx = (...parts: Array<string | false | null | undefined>): string =>
  parts.filter(Boolean).join(" ");

export type Tone = "cyan" | "violet" | "mint" | "amber" | "rose" | "slate";

const toneText: Record<Tone, string> = {
  cyan: "text-cyan",
  violet: "text-violet",
  mint: "text-mint",
  amber: "text-amber",
  rose: "text-rose",
  slate: "text-slate-300",
};

const toneBg: Record<Tone, string> = {
  cyan: "bg-cyan/10 border-cyan/30 text-cyan",
  violet: "bg-violet/10 border-violet/30 text-violet",
  mint: "bg-mint/10 border-mint/30 text-mint",
  amber: "bg-amber/10 border-amber/30 text-amber",
  rose: "bg-rose/10 border-rose/30 text-rose",
  slate: "bg-white/5 border-white/10 text-slate-300",
};

const toneBar: Record<Tone, string> = {
  cyan: "from-cyan to-cyan/40",
  violet: "from-violet to-violet/40",
  mint: "from-mint to-mint/40",
  amber: "from-amber to-amber/40",
  rose: "from-rose to-rose/40",
  slate: "from-slate-400 to-slate-500/40",
};

export function Glass({
  children,
  className,
  padded = true,
}: {
  children: ReactNode;
  className?: string;
  padded?: boolean;
}) {
  return <div className={cx("glass", padded && "p-5", className)}>{children}</div>;
}

export function SectionHeader({
  title,
  subtitle,
  actions,
  eyebrow,
}: {
  title: string;
  subtitle?: string;
  actions?: ReactNode;
  eyebrow?: string;
}) {
  return (
    <div className="mb-5 flex flex-wrap items-end justify-between gap-3">
      <div>
        {eyebrow ? <div className="label mb-1 text-cyan/80">{eyebrow}</div> : null}
        <h2 className="text-xl font-semibold tracking-tight text-white">{title}</h2>
        {subtitle ? <p className="mt-1 max-w-2xl text-sm text-slate-400">{subtitle}</p> : null}
      </div>
      {actions ? <div className="flex flex-wrap items-center gap-2">{actions}</div> : null}
    </div>
  );
}

export function Stat({
  label,
  value,
  hint,
  tone = "cyan",
}: {
  label: string;
  value: ReactNode;
  hint?: string;
  tone?: Tone;
}) {
  return (
    <div className="glass glass-hover p-4">
      <div className="label">{label}</div>
      <div className={cx("mt-2 text-2xl font-semibold tracking-tight", toneText[tone])}>{value}</div>
      {hint ? <div className="mt-1 text-[11px] leading-snug text-slate-500">{hint}</div> : null}
    </div>
  );
}

export function Badge({
  children,
  tone = "slate",
  className,
}: {
  children: ReactNode;
  tone?: Tone;
  className?: string;
}) {
  return (
    <span
      className={cx(
        "inline-flex items-center gap-1 rounded-full border px-2 py-0.5 text-[10px] font-semibold uppercase tracking-[0.12em]",
        toneBg[tone],
        className
      )}
    >
      {children}
    </span>
  );
}

export function Bar({ value, tone = "cyan" }: { value: number; tone?: Tone }) {
  const clamped = Math.max(0, Math.min(1, value));
  return (
    <div className="h-1.5 w-full overflow-hidden rounded-full bg-white/10">
      <div
        className={cx("h-full rounded-full bg-gradient-to-r transition-all duration-500", toneBar[tone])}
        style={{ width: `${clamped * 100}%` }}
      />
    </div>
  );
}

export function Spinner({ label }: { label?: string }) {
  return (
    <div className="flex items-center gap-3 text-sm text-slate-400">
      <span className="h-4 w-4 animate-spin rounded-full border-2 border-cyan/30 border-t-cyan" />
      {label ?? "Loading…"}
    </div>
  );
}

export function Empty({
  title,
  description,
  action,
  tone = "cyan",
}: {
  title: string;
  description: string;
  action?: ReactNode;
  tone?: Tone;
}) {
  return (
    <div className="flex flex-col items-center justify-center gap-3 rounded-2xl border border-dashed border-white/10 bg-white/[0.02] px-6 py-12 text-center">
      <div
        className={cx(
          "flex h-11 w-11 items-center justify-center rounded-full border",
          toneBg[tone]
        )}
      >
        <svg width="18" height="18" viewBox="0 0 24 24" fill="none" stroke="currentColor" strokeWidth="1.6">
          <circle cx="12" cy="12" r="8" />
          <path d="M12 8v4l2.5 2.5" />
        </svg>
      </div>
      <div className="text-base font-semibold text-white">{title}</div>
      <p className="max-w-md text-sm text-slate-400">{description}</p>
      {action}
    </div>
  );
}

export function ErrorNote({ message, onRetry }: { message: string; onRetry?: () => void }) {
  return (
    <div className="rounded-xl border border-rose/30 bg-rose/10 p-4 text-sm text-rose">
      <div className="font-semibold">Request failed</div>
      <div className="mt-1 break-words text-rose/90">{message}</div>
      {onRetry ? (
        <button className="btn-ghost mt-3 text-xs" onClick={onRetry}>
          Retry
        </button>
      ) : null}
    </div>
  );
}

export function EvidenceThumb({
  path,
  alt,
  className,
  onClick,
}: {
  path: string | null | undefined;
  alt: string;
  className?: string;
  onClick?: () => void;
}) {
  const [failed, setFailed] = useState(false);
  const src = mediaUrl(path);
  if (!src || failed) {
    return (
      <div
        className={cx(
          "evidence-img flex items-center justify-center rounded-lg border border-white/10 text-[10px] uppercase tracking-wider text-slate-500",
          className
        )}
      >
        no evidence
      </div>
    );
  }
  return (
    <img
      src={src}
      alt={alt}
      loading="lazy"
      onClick={onClick}
      onError={() => setFailed(true)}
      className={cx(
        "cursor-zoom-in rounded-lg border border-white/10 object-cover transition hover:border-cyan/50",
        className
      )}
    />
  );
}

export function ConfidenceMeter({ value, label }: { value: number; label?: string }) {
  const tone: Tone = value >= 0.85 ? "mint" : value >= 0.6 ? "cyan" : value >= 0.4 ? "amber" : "rose";
  return (
    <div>
      <div className="flex items-center justify-between text-[11px] text-slate-400">
        <span>{label ?? "confidence"}</span>
        <span className={cx("mono", toneText[tone])}>{value.toFixed(2)}</span>
      </div>
      <div className="mt-1">
        <Bar value={value} tone={tone} />
      </div>
    </div>
  );
}

export function PerfPill({
  active,
  onClick,
  children,
  title,
}: {
  active: boolean;
  onClick: () => void;
  children: ReactNode;
  title?: string;
}) {
  return (
    <button
      type="button"
      title={title}
      onClick={onClick}
      className={cx(
        "rounded-lg px-2.5 py-1 text-[11px] font-semibold transition",
        active
          ? "bg-gradient-to-r from-cyan/25 to-violet/25 text-white shadow-glow"
          : "text-slate-400 hover:text-white"
      )}
    >
      {children}
    </button>
  );
}

export function kindTone(kind: string): Tone {
  switch (kind) {
    case "appear":
      return "mint";
    case "disappear":
      return "rose";
    case "move":
      return "amber";
    case "identity_merge":
      return "violet";
    default:
      return "slate";
  }
}

export function statusTone(status: string): Tone {
  if (status === "complete") return "mint";
  if (status === "live" || status === "processing") return "cyan";
  if (status === "error") return "rose";
  return "slate";
}
