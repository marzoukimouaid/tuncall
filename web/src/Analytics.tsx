import { useEffect, useState } from "react";
import { type Analytics as Data, type Count, getAnalytics } from "./api";
import { byRole } from "./analytics";

const ROLE = {
  agent: "Agent turns",
  customer: "Customer turns",
  unknown: "Turns by an unknown role",
};
const SENTIMENT_BAR: Record<string, string> = { positive: "bg-green-500", negative: "bg-red-500" };
const pct = (n: number, total: number) => Math.round((100 * n) / total);

// D-60h: intent and sentiment counts over the turns of every processed call, per speaker role.
export default function Analytics() {
  const [data, setData] = useState<Data | null>(null);
  const [error, setError] = useState<string | null>(null);
  useEffect(() => {
    getAnalytics()
      .then(setData)
      .catch((e: Error) => setError(e.message));
  }, []);

  if (error) return <p className="text-red-700">Could not load analytics: {error}</p>;
  if (!data) return <p className="text-slate-600">Loading…</p>;
  return (
    <div className="space-y-6">
      <div>
        <h1 className="text-xl font-semibold">Analytics</h1>
        <p className="text-sm text-slate-600">
          Across {data.calls} processed {data.calls === 1 ? "call" : "calls"}. Each speaker turn
          counts once.
        </p>
      </div>
      {data.calls === 0 ? (
        <p className="text-slate-600">No processed calls yet.</p>
      ) : (
        <>
          <Outcomes data={data} />
          <Panel title="Intent" counts={data.intent} />
          <Panel title="Sentiment" counts={data.sentiment} color={SENTIMENT_BAR} />
        </>
      )}
    </div>
  );
}

const OUTCOME_BAR: Record<string, string> = {
  resolved: "bg-green-500",
  unresolved: "bg-red-500",
  escalated: "bg-amber-500",
};

// Phase 7: one count per call, from its summary card (D-33b)
function Outcomes({ data }: { data: Data }) {
  return (
    <section className="space-y-3 rounded-lg bg-white p-4 shadow-sm">
      <h2 className="font-semibold">Call outcome</h2>
      <div className="max-w-md space-y-1.5">
        {data.outcome.map((o) => (
          <div key={o.label ?? ""} className="text-xs">
            <div className="flex justify-between text-slate-600">
              <span>{o.label ?? "No summary"}</span>
              <span>
                {o.n} · {pct(o.n, data.calls)}%
              </span>
            </div>
            <div className="h-2 rounded bg-slate-100">
              <div
                className={`h-2 rounded ${o.label ? OUTCOME_BAR[o.label] : "bg-slate-300"}`}
                style={{ width: `${pct(o.n, data.calls)}%` }}
              />
            </div>
          </div>
        ))}
      </div>
    </section>
  );
}

function Panel({
  title,
  counts,
  color = {},
}: {
  title: string;
  counts: Count[];
  color?: Record<string, string>;
}) {
  return (
    <section className="space-y-3 rounded-lg bg-white p-4 shadow-sm">
      <h2 className="font-semibold">{title}</h2>
      {counts.length === 0 && <p className="text-sm text-slate-600">No turns to count.</p>}
      <div className="grid gap-6 sm:grid-cols-2">
        {byRole(counts).map((g) => (
          <div key={g.role} className="space-y-1.5">
            <p className="text-sm font-medium">
              {ROLE[g.role]} <span className="font-normal text-slate-500">({g.total})</span>
            </p>
            {g.bars.map((b) => {
              const bar = b.label === null ? "bg-slate-300" : (color[b.label] ?? "bg-blue-700");
              return (
                <div key={b.label ?? ""} className="text-xs">
                  <div className="flex justify-between text-slate-600">
                    <span>{b.label ?? "No label"}</span>
                    <span>
                      {b.n} · {pct(b.n, g.total)}%
                    </span>
                  </div>
                  <div className="h-2 rounded bg-slate-100">
                    <div
                      className={`h-2 rounded ${bar}`}
                      style={{ width: `${pct(b.n, g.total)}%` }}
                    />
                  </div>
                </div>
              );
            })}
          </div>
        ))}
      </div>
    </section>
  );
}
