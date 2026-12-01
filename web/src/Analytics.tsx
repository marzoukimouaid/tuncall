import { useEffect, useState } from "react";
import { type Analytics as Data, type Count, getAnalytics } from "./api";
import { byRole, percents } from "./analytics";
import { label, sentimentLabel } from "./labels";
import { SentimentMark } from "./Player";
import { OUTCOME_DOT, PageTitle } from "./ui";

const ROLE = {
  agent: "Agent turns",
  customer: "Customer turns",
  unknown: "Turns by an unknown role",
};
const SENTIMENT_BAR: Record<string, string> = { positive: "bg-good", negative: "bg-bad" };

/** One labelled bar that opens the call list filtered to what it counts (D-60n). */
function BarLink({
  href,
  name,
  n,
  pct,
  bar,
  icon,
}: {
  href: string;
  name: string;
  n: number;
  pct: number;
  bar: string;
  icon?: React.ReactNode;
}) {
  return (
    <a
      href={href}
      className="group block rounded-md p-1 -m-1 text-xs hover:bg-sunk"
      aria-label={`${name}: ${n}, ${pct}%. Show these calls`}
    >
      <div className="flex justify-between text-ink-soft group-hover:text-ink">
        <span>
          {icon}
          {name}
        </span>
        <span className="font-mono tabular-nums">
          {n} · {pct}% <span aria-hidden className="opacity-0 group-hover:opacity-100">→</span>
        </span>
      </div>
      <div className="h-2 rounded bg-sunk">
        <div className={`h-2 rounded ${bar}`} style={{ width: `${pct}%` }} />
      </div>
    </a>
  );
}

// D-60h: intent and sentiment counts over the turns of every processed call, per speaker role.
export default function Analytics() {
  const [data, setData] = useState<Data | null>(null);
  const [error, setError] = useState<string | null>(null);
  useEffect(() => {
    getAnalytics()
      .then(setData)
      .catch((e: Error) => setError(e.message));
  }, []);

  if (error) return <p className="text-bad">Could not load analytics: {error}</p>;
  if (!data) return <p className="text-ink-soft">Loading…</p>;
  return (
    <div className="space-y-6">
      <PageTitle label={`${data.calls} processed ${data.calls === 1 ? "call" : "calls"}`} title="Analytics">
        <p className="max-w-md text-sm text-ink-soft">
          What the models found across every processed call. Click a bar to see the calls it
          counts.
        </p>
      </PageTitle>
      {data.calls === 0 ? (
        <p className="card text-ink-soft">No processed calls yet.</p>
      ) : (
        <>
          <Outcomes data={data} />
          <Panel
            title="Intent"
            about="What each turn asks for, as guessed by the intent model. Each speaker turn counts once, split by the speaker's role (agent or customer, also a model's guess)."
            field="intent"
            counts={data.intent}
          />
          <Panel
            title="Sentiment"
            about="The tone of each turn. The sentiment model knows two classes, positive and negative; a turn it gave neither is shown as neutral."
            field="sentiment"
            counts={data.sentiment}
            color={SENTIMENT_BAR}
            name={sentimentLabel}
            icon={(l) => <SentimentMark sentiment={l as "positive" | "negative" | null} />}
          />
        </>
      )}
    </div>
  );
}

// Phase 7: one count per call, from its summary card (D-33b)
function Outcomes({ data }: { data: Data }) {
  const pcts = percents(data.outcome.map((o) => o.n));
  return (
    <section className="card space-y-4">
      <div>
        <h2 className="label">Call outcome</h2>
        <p className="mt-1 text-sm text-ink-soft">
          How each call ended, from its summary: resolved, escalated to someone else, or left
          unresolved. One count per call.
        </p>
      </div>
      <div className="max-w-md space-y-2.5">
        {data.outcome.map((o, i) => (
          <BarLink
            key={o.label ?? ""}
            href={`#/calls?outcome=${o.label ?? "none"}`}
            name={o.label ? label(o.label) : "No summary"}
            n={o.n}
            pct={pcts[i]}
            bar={o.label ? OUTCOME_DOT[o.label] : "bg-rule-strong"}
            icon={
              <i
                className={`mr-1.5 inline-block size-2 rounded-full ${o.label ? OUTCOME_DOT[o.label] : "bg-rule-strong"}`}
              />
            }
          />
        ))}
      </div>
    </section>
  );
}

function Panel({
  title,
  about,
  field,
  counts,
  color = {},
  name = (l) => (l ? label(l) : "No label"),
  icon,
}: {
  title: string;
  about: string;
  field: "intent" | "sentiment";
  counts: Count[];
  color?: Record<string, string>;
  name?: (label: string | null) => string;
  icon?: (label: string | null) => React.ReactNode;
}) {
  return (
    <section className="card space-y-4">
      <div>
        <h2 className="label">{title}</h2>
        <p className="mt-1 max-w-2xl text-sm text-ink-soft">{about}</p>
      </div>
      {counts.length === 0 && <p className="text-sm text-ink-soft">No turns to count.</p>}
      <div className="grid gap-6 sm:grid-cols-2">
        {byRole(counts).map((g) => {
          const pcts = percents(g.bars.map((b) => b.n));
          return (
            <div key={g.role} className="space-y-2.5">
              <p className="text-sm font-medium">
                {ROLE[g.role]} <span className="font-normal text-stone">({g.total})</span>
              </p>
              {g.bars.map((b, i) => (
                <BarLink
                  key={b.label ?? ""}
                  href={`#/calls?role=${g.role}&${field}=${encodeURIComponent(b.label ?? "none")}`}
                  name={name(b.label)}
                  n={b.n}
                  pct={pcts[i]}
                  bar={b.label === null ? "bg-rule-strong" : (color[b.label] ?? "bg-ink-soft")}
                  icon={icon?.(b.label)}
                />
              ))}
            </div>
          );
        })}
      </div>
    </section>
  );
}
