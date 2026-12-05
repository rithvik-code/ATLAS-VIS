import { useState } from "react";
import { api, formatTime, type Answer, type EvidenceItem } from "../lib/api";
import {
  Badge,
  ConfidenceMeter,
  EvidenceThumb,
  Glass,
  SectionHeader,
  Spinner,
  cx,
} from "../components/ui";

const SUGGESTIONS = [
  "what changed",
  "where is the laptop",
  "when did you last see the bottle",
  "when did you first see the backpack",
  "how many chairs have you seen",
  "what is near the chair",
  "what do you remember",
  "what did the cat eat yesterday",
];

function EvidenceCard({ item, onOpen }: { item: EvidenceItem; onOpen: (path: string) => void }) {
  const when = item.observed_at ?? item.occurred_at;
  return (
    <div className="flex gap-2.5 rounded-xl border border-white/10 bg-black/25 p-2.5">
      <EvidenceThumb
        path={item.image}
        alt="evidence"
        className="h-16 w-24 shrink-0"
        onClick={() => item.image && onOpen(item.image)}
      />
      <div className="min-w-0 flex-1">
        <div className="flex items-center gap-1.5">
          <Badge tone={item.kind === "event" ? "violet" : "cyan"}>{item.kind}</Badge>
          <span className="mono text-[10px] text-slate-500">
            {item.kind === "event" ? item.event_kind : item.zone ?? "observation"}
          </span>
        </div>
        <div className="mono mt-1 text-[10px] text-slate-400">{formatTime(when)}</div>
        <div className="truncate text-[10px] text-slate-500">{item.session ?? "—"}</div>
        <div className="mono mt-1 text-[10px] text-cyan">
          conf {item.confidence.toFixed(2)}
          {item.identity_confidence !== undefined
            ? ` · identity ${item.identity_confidence.toFixed(2)}`
            : ""}
        </div>
      </div>
    </div>
  );
}

export default function AskAtlas() {
  const [question, setQuestion] = useState("");
  const [answers, setAnswers] = useState<Array<{ id: number; question: string; answer: Answer }>>([]);
  const [loading, setLoading] = useState(false);
  const [error, setError] = useState<string | null>(null);
  const [lightbox, setLightbox] = useState<string | null>(null);

  const ask = async (value?: string) => {
    const text = (value ?? question).trim();
    if (!text || loading) return;
    setLoading(true);
    setError(null);
    try {
      const answer = await api.ask(text);
      setAnswers((previous) => [{ id: Date.now(), question: text, answer }, ...previous].slice(0, 8));
      setQuestion("");
    } catch (err) {
      setError(err instanceof Error ? err.message : String(err));
    } finally {
      setLoading(false);
    }
  };

  return (
    <div className="space-y-5">
      <SectionHeader
        eyebrow="ask atlas"
        title="Answers only from what was observed"
        subtitle="Questions are parsed into intents over stored evidence. If nothing supports an answer, ATLAS says so instead of inventing one. No LLM is involved."
      />

      <Glass className="p-5">
        <div className="flex flex-col gap-2 sm:flex-row">
          <input
            className="field flex-1"
            placeholder="Ask about an object, its location, changes, or a count…"
            value={question}
            onChange={(event) => setQuestion(event.target.value)}
            onKeyDown={(event) => {
              if (event.key === "Enter") void ask();
            }}
            aria-label="Question"
          />
          <button className="btn-primary sm:w-32" onClick={() => void ask()} disabled={loading || !question.trim()}>
            {loading ? "Thinking…" : "Ask"}
          </button>
        </div>
        <div className="mt-3 flex flex-wrap gap-1.5">
          {SUGGESTIONS.map((suggestion) => (
            <button
              key={suggestion}
              type="button"
              onClick={() => void ask(suggestion)}
              className="chip hover:border-cyan/40 hover:text-white"
            >
              {suggestion}
            </button>
          ))}
        </div>
        {error ? <p className="mt-3 text-[11px] text-rose">{error}</p> : null}
      </Glass>

      {loading ? (
        <Glass>
          <Spinner label="Querying memory and assembling evidence…" />
        </Glass>
      ) : null}

      {answers.length === 0 && !loading ? (
        <div className="grid gap-4 md:grid-cols-3">
          <Glass>
            <div className="label mb-2 text-cyan">grounded</div>
            <p className="text-[12px] leading-relaxed text-slate-400">
              Every sentence maps to observations or events in the database, and each answer ships the
              supporting evidence with it.
            </p>
          </Glass>
          <Glass>
            <div className="label mb-2 text-violet">uncertainty-aware</div>
            <p className="text-[12px] leading-relaxed text-slate-400">
              Confidence values come from detector and identity scores. Estimated relations are labelled
              as estimated, never presented as fact.
            </p>
          </Glass>
          <Glass>
            <div className="label mb-2 text-amber">refuses</div>
            <p className="text-[12px] leading-relaxed text-slate-400">
              Unsupported questions return “I have no memory of …” rather than a plausible-sounding
              fabrication.
            </p>
          </Glass>
        </div>
      ) : null}

      <div className="space-y-4">
        {answers.map(({ id, question: asked, answer }) => (
          <Glass key={id} className="space-y-4">
            <div className="flex flex-wrap items-start justify-between gap-3">
              <div>
                <div className="label">question</div>
                <div className="text-[13px] text-slate-300">{asked}</div>
              </div>
              <div className="flex flex-wrap items-center gap-2">
                <Badge tone={answer.grounded ? "mint" : "rose"}>
                  {answer.grounded ? "grounded" : "not in memory"}
                </Badge>
                <Badge tone="slate">{answer.intent}</Badge>
                {answer.experimental ? <Badge tone="amber">experimental</Badge> : null}
              </div>
            </div>

            <p
              className={cx(
                "rounded-xl border p-3.5 text-[13px] leading-relaxed",
                answer.grounded
                  ? "border-cyan/20 bg-cyan/[0.06] text-slate-100"
                  : "border-rose/25 bg-rose/[0.07] text-rose"
              )}
            >
              {answer.answer}
            </p>

            <div className="grid gap-4 md:grid-cols-[1fr_1.4fr]">
              <div className="space-y-3">
                <ConfidenceMeter value={answer.confidence} label="answer confidence" />
                {answer.objects.length > 0 ? (
                  <div>
                    <div className="label mb-1.5">objects cited</div>
                    <div className="flex flex-wrap gap-1.5">
                      {answer.objects.slice(0, 8).map((object) => (
                        <span key={object.id} className="chip">
                          <span className="text-slate-200">{object.name}</span>
                          <span className="mono text-[10px] text-slate-500">
                            {object.observations ?? 0} obs
                          </span>
                        </span>
                      ))}
                    </div>
                  </div>
                ) : null}
                {answer.caveats.length > 0 ? (
                  <div>
                    <div className="label mb-1.5">caveats</div>
                    <ul className="space-y-1 text-[11px] leading-relaxed text-amber/90">
                      {answer.caveats.map((caveat, index) => (
                        <li key={index}>• {caveat}</li>
                      ))}
                    </ul>
                  </div>
                ) : null}
              </div>

              <div>
                <div className="label mb-1.5">
                  evidence ({answer.evidence.length})
                </div>
                {answer.evidence.length === 0 ? (
                  <p className="text-[11px] text-slate-500">
                    This answer is an aggregate; no single frame is cited.
                  </p>
                ) : (
                  <div className="scroll-area max-h-64 space-y-2 pr-1">
                    {answer.evidence.map((item, index) => (
                      <EvidenceCard key={`${item.observation_id ?? item.event_id}-${index}`} item={item} onOpen={setLightbox} />
                    ))}
                  </div>
                )}
              </div>
            </div>
          </Glass>
        ))}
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
            className="max-h-[86vh] max-w-[92vw] rounded-xl border border-white/15 object-contain"
          />
        </div>
      ) : null}
    </div>
  );
}
