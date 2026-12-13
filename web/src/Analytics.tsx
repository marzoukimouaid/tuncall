import { useEffect, useState } from "react";
import { type Analytics as Data, type Count, getAnalytics } from "./api";
import { byRole, countsCsv, percents } from "./analytics";
import { download } from "./filters";
import { label, sentimentLabel } from "./labels";
import { SentimentMark } from "./Player";
import { Mark, OUTCOME_DOT, POLL_MS, PageTitle, speakerColor } from "./ui";

// The role rule: agent periwinkle, customer saffron (speakerOrder puts them in that order).
const ROLE = {
  agent: { name: "Agent", color: speakerColor(0) },
  customer: { name: "Customer", color: speakerColor(1) },
  unknown: { name: "Unknown role", color: "var(--stone)" },
};
const SENTIMENT_BAR: Record<string, string> = { positive: "var(--good)", negative: "var(--bad)" };
const OUTCOME_COLOR: Record<string, string> = {
  resolved: "var(--good)",
  escalated: "var(--warn)",
  unresolved: "var(--bad)",
};
const plural = (n: number, one: string) => `${n} ${one}${n === 1 ? "" : "s"}`;

function Chevron() {
  return (
    <svg viewBox="0 0 8 12" className="h-2.5 w-2 shrink-0" aria-hidden fill="none" stroke="currentColor" strokeWidth={1.6}>
      <path d="M2 1.5 6.5 6 2 10.5" strokeLinecap="round" strokeLinejoin="round" />
    </svg>
  );
}

/** One labelled bar that opens the call list filtered to what it counts (D-60n). */
function BarLink({
  href,
  name,
  n,
  unit,
  pct,
  share,
  color,
  icon,
}: {
  href: string;
  name: string;
  n: number;
  unit: string;
  pct: number;
  share: number; // the exact fraction, so equal counts draw equal bars
  color: string;
  icon?: React.ReactNode;
}) {
  return (
    <a
      href={href}
      className="group -mx-2 block rounded-lg px-2 py-2 text-xs hover:bg-s1-wash"
      aria-label={`${name}: ${plural(n, unit)}, ${pct}%. Show these calls`}
    >
      <div className="mb-1.5 flex items-center justify-between gap-3 text-ink-soft group-hover:text-ink">
        <span className="flex items-center gap-1.5">
          {icon}
          {name}
        </span>
        <span className="flex items-center gap-2 font-mono tabular-nums">
          {plural(n, unit)} · {pct}%
          <span className="text-stone group-hover:text-s1">
            <Chevron />
          </span>
        </span>
      </div>
      <div className="h-2 rounded bg-sunk">
        <div className="h-2 rounded" style={{ width: `${100 * share}%`, background: color }} />
      </div>
    </a>
  );
}

/** A footnote under the data, as on the call view and the Compare tab. */
const Foot = ({ children }: { children: React.ReactNode }) => (
  <p className="max-w-[72ch] text-xs text-pretty text-stone">{children}</p>
);

// D-60h: intent and sentiment counts over the turns of every processed call, per speaker role.
export default function Analytics() {
  const [data, setData] = useState<Data | null>(null);
  const [error, setError] = useState<string | null>(null);
  useEffect(() => {
    // polls like the call list, so calls that finish processing show up; an error retries itself
    const load = () =>
      getAnalytics()
        .then((d) => {
          setData(d);
          setError(null);
        })
        .catch((e: Error) => setError(e.message));
    load();
    const id = setInterval(load, POLL_MS);
    return () => clearInterval(id);
  }, []);

  if (!data)
    return error ? (
      <p className="text-bad">Could not load analytics ({error}). Retrying…</p>
    ) : (
      <p className="text-ink-soft">Loading…</p>
    );
  return (
    <div className="space-y-5">
      <PageTitle label={plural(data.calls, "processed call")} title="Analytics">
        {data.calls > 0 && (
          <button
            type="button"
            className="btn"
            onClick={() => download("tuncall-analytics.csv", countsCsv(data), "text/csv;charset=utf-8")}
          >
            Export CSV
          </button>
        )}
      </PageTitle>
      {error && <p className="text-sm text-bad">Lost the connection ({error}). Retrying…</p>}
      {data.calls === 0 ? (
        <div className="card py-12 text-center">
          <Mark className="mx-auto mb-3 size-10" />
          <p className="text-ink-soft">No processed calls yet. Counts appear here once a call is done.</p>
          <a href="#/calls" className="btn mt-4">
            Go to the calls
          </a>
        </div>
      ) : (
        <>
          <div className="grid gap-5 lg:grid-cols-[3fr_2fr]">
            <Overview data={data} />
            <Outcomes data={data} />
          </div>
          <Panel
              title="Intent"
              field="intent"
              counts={data.intent}
              color={(role) => ROLE[role].color}
              note={data.intent[0]?.label === "general_quirky" ? "mostly “Small talk”: see why below" : undefined}
              foot="What each turn asks for, as guessed by the intent model. The labels (Small talk, Takeaway question, Contact lookup…) come from a voice-assistant dataset, not call-center data, so many support-call turns land in Small talk. The role is also a model's guess."
            />
            <Panel
              title="Sentiment"
              field="sentiment"
              counts={data.sentiment}
              color={(_, l) => (l && SENTIMENT_BAR[l]) || "var(--rule-strong)"}
              name={sentimentLabel}
              icon={(l) => <SentimentMark sentiment={l as "positive" | "negative" | null} />}
              foot="The tone of each turn. The sentiment model knows two classes, positive and negative; a turn it gave neither is shown as neutral."
            />
        </>
      )}
    </div>
  );
}

/** The lead panel: headline figures and who spoke, on the dark screen the player uses. */
function Overview({ data }: { data: Data }) {
  const turns = byRole(data.intent);
  const total = turns.reduce((a, g) => a + g.total, 0) || 1;
  const resolved = data.outcome.find((o) => o.label === "resolved")?.n ?? 0;
  const negative =
    byRole(data.sentiment)
      .find((g) => g.role === "customer")
      ?.bars.find((b) => b.label === "negative")?.n ?? 0;
  const customer = turns.find((g) => g.role === "customer")?.total ?? 0;
  const figures: [string, string, string][] = [
    ["Calls", String(data.calls), "processed"],
    ["Turns", String(total), "across all calls"],
    ["Resolved", `${Math.round((100 * resolved) / data.calls)}`, "% of calls"],
    ["Negative", customer ? `${Math.round((100 * negative) / customer)}` : "–", "% of customer turns"],
  ];
  return (
    <section className="screen min-w-0 rounded-[22px] border border-rule p-5" aria-label="Overview">
      <div className="grid grid-cols-2 gap-x-6 gap-y-5 sm:grid-cols-4">
        {figures.map(([name, value, unit]) => (
          <div key={name} className="min-w-0">
            <span className="label">{name}</span>
            <div className="mt-2 font-mono text-[34px] leading-none font-medium tracking-tight tabular-nums">
              {value}
            </div>
            <div className="mt-1 text-xs text-stone">{unit}</div>
          </div>
        ))}
      </div>
      <h2 className="label mt-6 mb-2">Who spoke</h2>
      <div aria-hidden className="flex h-2 gap-px overflow-hidden rounded">
        {turns.map((g) => (
          <b key={g.role} style={{ width: `${(100 * g.total) / total}%`, background: ROLE[g.role].color }} />
        ))}
      </div>
      <div className="mt-2 flex flex-wrap gap-x-4 gap-y-1 font-mono text-xs">
        {turns.map((g) => (
          <span key={g.role} style={{ color: ROLE[g.role].color }}>
            {ROLE[g.role].name} · {plural(g.total, "turn")}
          </span>
        ))}
      </div>
    </section>
  );
}

// Phase 7: one count per call, from its summary card (D-33b)
function Outcomes({ data }: { data: Data }) {
  const pcts = percents(data.outcome.map((o) => o.n));
  return (
    <section className="card flex flex-col gap-3">
      <h2 className="label">Call outcome</h2>
      <div aria-hidden className="flex h-2 gap-px overflow-hidden rounded">
        {data.outcome.map((o) => (
          <b
            key={o.label ?? ""}
            style={{
              width: `${(100 * o.n) / data.calls}%`,
              background: (o.label && OUTCOME_COLOR[o.label]) || "var(--rule-strong)",
            }}
          />
        ))}
      </div>
      <div>
        {data.outcome.map((o, i) => (
          <BarLink
            key={o.label ?? ""}
            href={`#/calls?outcome=${o.label ?? "none"}&from=analytics`}
            name={o.label ? label(o.label) : "No summary"}
            n={o.n}
            unit="call"
            pct={pcts[i]}
            share={o.n / data.calls}
            color={(o.label && OUTCOME_COLOR[o.label]) || "var(--rule-strong)"}
            icon={<i className={`size-2 rounded-full ${o.label ? OUTCOME_DOT[o.label] : "bg-rule-strong"}`} />}
          />
        ))}
      </div>
      <Foot>How each call ended, from its summary: resolved, escalated to someone else, or left unresolved.</Foot>
    </section>
  );
}

function Panel({
  title,
  field,
  counts,
  color,
  name = (l) => (l ? label(l) : "No label"),
  icon,
  note,
  foot,
}: {
  title: string;
  field: "intent" | "sentiment";
  counts: Count[];
  color: (role: keyof typeof ROLE, label: string | null) => string;
  name?: (label: string | null) => string;
  icon?: (label: string | null) => React.ReactNode;
  note?: string;
  foot: string;
}) {
  return (
    <section className="card flex flex-col gap-4">
      <div className="flex flex-wrap items-baseline justify-between gap-x-4">
        <h2 className="label">{title}</h2>
        {note && <span className="note text-[20px]">{note}</span>}
      </div>
      {counts.length === 0 && <p className="text-sm text-ink-soft">No turns to count.</p>}
      <div className="grid gap-5 sm:grid-cols-2">
        {byRole(counts).map((g) => {
          const pcts = percents(g.bars.map((b) => b.n));
          return (
            <div key={g.role}>
              <h3 className="mb-1 flex items-center gap-2 text-sm font-medium">
                <i aria-hidden className="size-2 rounded-full" style={{ background: ROLE[g.role].color }} />
                {ROLE[g.role].name} turns <span className="font-normal text-stone">({g.total})</span>
              </h3>
              {g.bars.map((b, i) => (
                <BarLink
                  key={b.label ?? ""}
                  href={`#/calls?role=${g.role}&${field}=${encodeURIComponent(b.label ?? "none")}&from=analytics`}
                  name={name(b.label)}
                  n={b.n}
                  unit="turn"
                  pct={pcts[i]}
                  share={b.n / g.total}
                  color={b.label === null ? "var(--rule-strong)" : color(g.role, b.label)}
                  icon={icon?.(b.label)}
                />
              ))}
            </div>
          );
        })}
      </div>
      <Foot>{foot}</Foot>
    </section>
  );
}
