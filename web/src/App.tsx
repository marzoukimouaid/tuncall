import { useCallback, useEffect, useMemo, useState } from "react";
import { type Call, deleteCall, getCall, getReadOnly, listCalls, uploadCall } from "./api";
import Analytics from "./Analytics";
import CallView from "./CallView";
import {
  type Filters,
  type Sort,
  applyFilters,
  download,
  filtersQuery,
  hasTurnFilter,
  matchingTurns,
  parseFilters,
  toCsv,
} from "./filters";
import { label, sentimentLabel } from "./labels";
import Landing from "./Landing";
import { usePeaks } from "./Player";
import {
  Mark,
  OUTCOME_DOT,
  POLL_MS,
  PageTitle,
  StatusBadge,
  ThemeToggle,
  Wordmark,
  speakerColor,
  speakerOrder,
  time,
} from "./ui";

// Hash routes keep the dashboard a plain static bundle: #/ (landing, D-60j), #/calls (list,
// filters in the query, D-60n), #/upload, #/analytics, #/calls/<id> (?t=seconds to start at).
function useRoute(): string {
  const [route, setRoute] = useState(() => location.hash.slice(1) || "/");
  useEffect(() => {
    const onHash = () => {
      setRoute(location.hash.slice(1) || "/");
      scrollTo(0, 0);
    };
    addEventListener("hashchange", onHash);
    return () => removeEventListener("hashchange", onHash);
  }, []);
  return route;
}

export const go = (route: string) => {
  location.hash = route;
};

/** Upload and delete are hidden until the API says the site is writable (D-60m). */
function useReadOnly(): boolean {
  const [readOnly, setReadOnly] = useState(true);
  useEffect(() => {
    getReadOnly()
      .then(setReadOnly)
      .catch(() => {}); // API unreachable: stay read-only
  }, []);
  return readOnly;
}

export default function App() {
  const route = useRoute();
  const readOnly = useReadOnly();
  const [path, query = ""] = route.split("?");
  if (path === "/") return <Landing />;
  const callId = path.match(/^\/calls\/([0-9a-f-]+)$/)?.[1];
  const tabs: [string, string, boolean][] = [
    ["#/calls", "Calls", path === "/calls" || !!callId],
    ...(readOnly ? [] : [["#/upload", "Upload", path === "/upload"] as [string, string, boolean]]),
    ["#/analytics", "Analytics", path === "/analytics"],
  ];
  return (
    <div className="min-h-screen">
      <header className="sticky top-0 z-10 border-b border-rule bg-bg/90 backdrop-blur">
        <div className="mx-auto flex max-w-6xl items-center gap-x-3 px-4 py-3 sm:gap-x-6 sm:px-6">
          <a href="#/" aria-label="TunCall home">
            <Wordmark compact />
          </a>
          <nav className="flex gap-1 text-sm">
            {tabs.map(([href, name, active]) => (
              <a
                key={href}
                href={href}
                aria-current={active ? "page" : undefined}
                className={`rounded-md px-2.5 py-1.5 ${
                  active ? "bg-sunk text-ink" : "text-ink-soft hover:text-ink"
                }`}
              >
                {name}
              </a>
            ))}
          </nav>
          <div className="ml-auto">
            <ThemeToggle />
          </div>
        </div>
      </header>
      <main className="mx-auto max-w-6xl px-4 py-7 sm:px-6">
        {callId ? (
          <CallView
            key={callId}
            id={callId}
            start={Number(new URLSearchParams(query).get("t")) || 0}
          />
        ) : path === "/upload" && !readOnly ? (
          <Upload />
        ) : path === "/analytics" ? (
          <Analytics />
        ) : (
          // keyed by the query: a link from Analytics resets the filters to its own
          <CallList key={query} query={query} readOnly={readOnly} />
        )}
      </main>
    </div>
  );
}

function Upload() {
  const [file, setFile] = useState<File | null>(null);
  const [speakers, setSpeakers] = useState(2);
  const [compareBase, setCompareBase] = useState(false);
  const [busy, setBusy] = useState(false);
  const [error, setError] = useState<string | null>(null);
  const fileUrl = useMemo(() => (file ? URL.createObjectURL(file) : null), [file]);
  useEffect(() => () => {
    if (fileUrl) URL.revokeObjectURL(fileUrl);
  }, [fileUrl]);
  const peaks = usePeaks(fileUrl, 72);

  async function submit(e: React.FormEvent) {
    e.preventDefault();
    if (!file) return;
    setBusy(true);
    setError(null);
    try {
      go(`/calls/${await uploadCall(file, speakers, compareBase)}`);
    } catch (err) {
      setError(err instanceof Error ? err.message : String(err));
      setBusy(false);
    }
  }

  return (
    <div className="space-y-6">
      <PageTitle label="New call" title="Upload a call" />
      <form onSubmit={submit} className="card max-w-xl space-y-5 p-6">
        <p className="text-sm text-ink-soft">
          A call in Tunisian Darija{" "}
          <span lang="ar" dir="rtl" className="text-ink">
            (بالدارجة التونسية)
          </span>
          , as WAV, FLAC, OGG, MP3 or M4A, up to 30 minutes. It is queued and processed in the
          background: speakers, transcript, intents, sentiment and a summary.
        </p>
        <label
          className={`block cursor-pointer rounded-xl border border-dashed p-5 has-focus-visible:outline-2 has-focus-visible:outline-s1 text-center transition-colors ${
            file ? "border-s1 bg-s1-wash" : "border-rule-strong hover:bg-sunk"
          }`}
        >
          {file ? (
            <span aria-hidden className="mx-auto mb-2 flex h-10 max-w-sm items-center gap-px">
              {(peaks ?? Array.from({ length: 72 }, () => 0.15)).map((h, i) => (
                <i
                  key={i}
                  className="min-w-px flex-1 rounded-sm"
                  style={{ height: `${8 + 92 * h}%`, background: "var(--s1)" }}
                />
              ))}
            </span>
          ) : (
            <Mark className="mx-auto mb-2 size-10" />
          )}
          <span className="label block">Audio file</span>
          <span className="mt-1.5 block text-sm text-ink">
            {file ? file.name : "Choose a recording"}
          </span>
          <input
            id="upload-file"
            type="file"
            accept="audio/*,.m4a,.aac"
            onChange={(e) => setFile(e.target.files?.[0] ?? null)}
            className="sr-only"
          />
        </label>
        <label className="flex items-center justify-between gap-4">
          <span>
            <span className="block text-sm font-medium">Number of speakers</span>
            <span className="block text-sm text-ink-soft">Usually 2: the agent and the customer.</span>
          </span>
          <input
            id="upload-speakers"
            type="number"
            min={1}
            max={10}
            value={speakers}
            onChange={(e) => setSpeakers(Number(e.target.value))}
            className="field w-20 font-mono"
          />
        </label>
        <label className="flex items-start gap-3">
          <input
            id="upload-compare"
            type="checkbox"
            checked={compareBase}
            onChange={(e) => setCompareBase(e.target.checked)}
            className="mt-1 accent-[var(--s1)]"
          />
          <span className="text-sm">
            <span className="font-medium">Also transcribe with base Whisper</span>
            <span className="block text-ink-soft">
              For the comparison view. Roughly doubles the transcription time.
            </span>
          </span>
        </label>
        {error && <p className="text-sm text-bad">{error}</p>}
        <button
          type="submit"
          disabled={!file || busy || !(speakers >= 1 && speakers <= 10)}
          className="btn btn-primary"
        >
          {busy ? "Uploading…" : "Upload"}
        </button>
      </form>
    </div>
  );
}

const SORT_LABEL: Record<Sort, string> = {
  uploaded: "Uploaded",
  duration: "Duration",
  name: "Call",
  outcome: "Outcome",
};

function CallList({ query, readOnly }: { query: string; readOnly: boolean }) {
  const [calls, setCalls] = useState<Call[] | null>(null);
  const [error, setError] = useState<string | null>(null);
  const [f, setF] = useState<Filters>(() => parseFilters(query));
  const [fromAnalytics] = useState(() => new URLSearchParams(query).get("from") === "analytics");
  const [picked, setPicked] = useState<Set<string>>(new Set());
  const [busy, setBusy] = useState(false);

  const refresh = useCallback(() => {
    listCalls()
      .then((c) => {
        setCalls(c);
        setError(null);
      })
      .catch((e: Error) => setError(e.message));
  }, []);

  useEffect(() => {
    refresh();
    const timer = setInterval(refresh, POLL_MS);
    return () => clearInterval(timer);
  }, [refresh]);

  // the filters live in the URL, so a filtered list can be shared or reloaded
  useEffect(() => {
    if (!location.hash.startsWith("#/calls")) return; // e.g. #/upload while /config loads
    const q = filtersQuery(f);
    history.replaceState(null, "", `#/calls${q ? `?${q}` : ""}`);
  }, [f]);
  // the route can't see replaceState, so a link to #/calls (nav tab) resets the filters here
  useEffect(() => {
    const onHash = () => {
      const [path, q = ""] = location.hash.slice(1).split("?");
      if (path === "/calls") setF(parseFilters(q));
    };
    addEventListener("hashchange", onHash);
    return () => removeEventListener("hashchange", onHash);
  }, []);

  const set = (patch: Partial<Filters>) => setF((old) => ({ ...old, ...patch }));
  const shown = useMemo(() => (calls ? applyFilters(calls, f) : []), [calls, f]);
  const chosen = shown.filter((c) => picked.has(c.id));
  const target = chosen.length ? chosen : shown; // export: the ticked calls, else all shown
  const options = useMemo(() => turnLabels(calls ?? []), [calls]);
  const turnFilter = hasTurnFilter(f);

  function toggle(id: string) {
    setPicked((p) => {
      const n = new Set(p);
      if (n.has(id)) n.delete(id);
      else n.add(id);
      return n;
    });
  }

  async function exportJson() {
    setBusy(true);
    try {
      const full = await Promise.all(target.filter((c) => c.status === "done").map((c) => getCall(c.id)));
      download("tuncall-calls.json", JSON.stringify(full, null, 2), "application/json");
    } catch (e) {
      setError(e instanceof Error ? e.message : String(e));
    }
    setBusy(false);
  }

  async function removeChosen() {
    if (!confirm(`Delete ${chosen.length} ${chosen.length === 1 ? "call" : "calls"} and their audio? This cannot be undone.`))
      return;
    setBusy(true);
    for (const c of chosen) await deleteCall(c.id).catch((e: Error) => setError(e.message));
    setPicked(new Set());
    setBusy(false);
    refresh();
  }

  const sortHead = (key: Sort) => (
    <th
      className="label px-3 py-3 font-medium"
      aria-sort={f.sort === key ? (f.desc ? "descending" : "ascending") : undefined}
    >
      <button
        type="button"
        onClick={() => set(f.sort === key ? { desc: !f.desc } : { sort: key, desc: key !== "name" })}
        className="uppercase hover:text-ink"
      >
        {SORT_LABEL[key]}
        <span aria-hidden className={f.sort === key ? "" : "opacity-0"}>
          {f.desc ? " ↓" : " ↑"}
        </span>
      </button>
    </th>
  );

  return (
    <section className="space-y-5">
      <PageTitle
        label={
          calls
            ? shown.length === calls.length
              ? `${calls.length} ${calls.length === 1 ? "call" : "calls"}`
              : `${shown.length} of ${calls.length} calls`
            : "Calls"
        }
        title="Calls"
      >
        {!readOnly && (
          <a href="#/upload" className="btn btn-primary">
            Upload a call
          </a>
        )}
      </PageTitle>

      <div className="flex flex-wrap items-center gap-2" role="search">
        <input
          type="search"
          value={f.q}
          onChange={(e) => set({ q: e.target.value })}
          placeholder="Search name, summary or Arabic text"
          aria-label="Search calls"
          className="field min-w-0 flex-1 basis-60"
        />
        <Select label="Status" value={f.status} onChange={(status) => set({ status })}>
          {["done", "processing", "queued", "failed"].map((s) => (
            <option key={s} value={s}>
              {label(s)}
            </option>
          ))}
        </Select>
        <Select label="Outcome" value={f.outcome} onChange={(outcome) => set({ outcome })}>
          {["resolved", "escalated", "unresolved"].map((o) => (
            <option key={o} value={o}>
              {label(o)}
            </option>
          ))}
          <option value="none">No summary</option>
        </Select>
        <Select label="Role" value={f.role} onChange={(role) => set({ role })}>
          <option value="agent">Agent</option>
          <option value="customer">Customer</option>
          <option value="unknown">Unknown role</option>
        </Select>
        <Select label="Intent" value={f.intent} onChange={(intent) => set({ intent })}>
          {[...new Set([...options.intent, ...(f.intent && f.intent !== "none" ? [f.intent] : [])])].map((i) => (
            <option key={i} value={i}>
              {label(i)}
            </option>
          ))}
          <option value="none">No label</option>
        </Select>
        <Select label="Sentiment" value={f.sentiment} onChange={(sentiment) => set({ sentiment })}>
          <option value="positive">Positive</option>
          <option value="negative">Negative</option>
          <option value="none">{sentimentLabel(null)}</option>
        </Select>
        {filtersQuery({ ...f, sort: "uploaded", desc: true }) && (
          <button type="button" className="btn" onClick={() => setF(parseFilters(""))}>
            Clear
          </button>
        )}
      </div>
      {fromAnalytics && (turnFilter || f.outcome) && (
        <a href="#/analytics" className="inline-block text-sm text-ink-soft hover:text-s1">
          ← Back to Analytics
        </a>
      )}
      {turnFilter && (
        <p className="text-sm text-ink-soft">
          Showing calls with at least one turn
          {f.role && ` by the ${f.role === "unknown" ? "unknown role" : f.role}`}
          {f.intent && ` with intent “${f.intent === "none" ? "No label" : label(f.intent)}”`}
          {f.sentiment && `${f.intent ? " and" : ""} with ${sentimentLabel(f.sentiment === "none" ? null : f.sentiment).toLowerCase()} sentiment`}
          . Matching turns are highlighted in each call's strip.
        </p>
      )}

      {calls && calls.length > 0 && (
        <div className="flex flex-wrap items-center gap-2 text-sm">
          <span className="text-ink-soft">
            {chosen.length ? `${chosen.length} selected` : `Export all ${shown.length} shown:`}
          </span>
          <button type="button" className="btn" disabled={!target.length} onClick={() => download("tuncall-calls.csv", toCsv(target), "text/csv;charset=utf-8")}>
            CSV
          </button>
          <button type="button" className="btn" disabled={busy || !target.some((c) => c.status === "done")} onClick={exportJson} title="The full call records of the processed calls">
            JSON
          </button>
          {!readOnly && chosen.length > 0 && (
            <button type="button" className="btn hover:text-bad" disabled={busy} onClick={removeChosen}>
              Delete {chosen.length}
            </button>
          )}
          {chosen.length > 0 && (
            <button type="button" className="btn" onClick={() => setPicked(new Set())}>
              Clear selection
            </button>
          )}
        </div>
      )}

      {error && <p className="text-sm text-bad">{error}</p>}
      {calls?.length === 0 && (
        <div className="card py-12 text-center">
          <Mark className="mx-auto mb-3 size-10" />
          <p className="text-ink-soft">No calls yet.</p>
          {!readOnly && (
            <a href="#/upload" className="btn mt-4">
              Upload the first one
            </a>
          )}
        </div>
      )}
      {calls && calls.length > 0 && shown.length === 0 && (
        <p className="card py-8 text-center text-ink-soft">No calls match these filters.</p>
      )}
      {shown.length > 0 && (
        <div className="card overflow-x-auto p-0">
          <table className="w-full text-sm">
            <thead className="text-left">
              <tr className="border-b border-rule">
                <th className="w-10 py-3 pl-4">
                  <input
                    type="checkbox"
                    aria-label="Select all shown calls"
                    checked={chosen.length === shown.length}
                    ref={(el) => {
                      if (el) el.indeterminate = chosen.length > 0 && chosen.length < shown.length;
                    }}
                    onChange={(e) => setPicked(new Set(e.target.checked ? shown.map((c) => c.id) : []))}
                    className="accent-[var(--s1)]"
                  />
                </th>
                {sortHead("name")}
                {sortHead("duration")}
                {sortHead("outcome")}
                <th className="label px-3 py-3 font-medium">Status</th>
                {sortHead("uploaded")}
              </tr>
            </thead>
            <tbody>
              {shown.map((c) => {
                const matches = turnFilter ? matchingTurns(c, f) : [];
                return (
                  <tr key={c.id} className="border-b border-rule align-top last:border-0 hover:bg-sunk/60">
                    <td className="py-3.5 pl-4">
                      <input
                        type="checkbox"
                        aria-label={`Select ${c.filename}`}
                        checked={picked.has(c.id)}
                        onChange={() => toggle(c.id)}
                        className="accent-[var(--s1)]"
                      />
                    </td>
                    <td className="max-w-[30rem] px-3 py-3">
                      <a
                        href={`#/calls/${c.id}${matches.length ? `?t=${matches[0].start}` : ""}`}
                        className="font-medium text-ink hover:text-s1"
                      >
                        {c.filename}
                      </a>
                      <span className="ml-2 font-mono text-xs text-stone">{c.id.slice(0, 8)}</span>
                      {c.reason && (
                        <p className="mt-0.5 truncate text-[13px] text-ink-soft" title={c.reason}>
                          {c.reason}
                        </p>
                      )}
                      {c.excerpt && (
                        <p lang="ar" dir="rtl" className="mt-1 truncate text-[15px] text-ink-soft" title={c.excerpt}>
                          {c.excerpt}
                        </p>
                      )}
                      {c.turns && c.duration_s ? (
                        <Strip call={c} highlight={turnFilter ? matches : null} />
                      ) : null}
                      {turnFilter && (
                        <p className="mt-1 font-mono text-[11px] text-ink-soft">
                          {matches.length} matching {matches.length === 1 ? "turn" : "turns"}, first at{" "}
                          {time(matches[0]?.start ?? 0)}
                        </p>
                      )}
                    </td>
                    <td className="px-3 py-3 font-mono text-xs whitespace-nowrap tabular-nums">
                      {c.duration_s != null ? time(c.duration_s) : "–"}
                    </td>
                    <td className="px-3 py-3 whitespace-nowrap">
                      {c.outcome ? (
                        <span className="inline-flex items-center gap-1.5 text-[13px] capitalize">
                          <i className={`size-2 rounded-full ${OUTCOME_DOT[c.outcome]}`} />
                          {c.outcome}
                        </span>
                      ) : (
                        <span className="text-stone">–</span>
                      )}
                    </td>
                    <td className="px-3 py-3 whitespace-nowrap">
                      <StatusBadge status={c.status} />
                      {c.error && (
                        <span className="ml-2 text-xs text-bad" title={c.error}>
                          {c.status === "failed" ? "error" : `retrying (attempt ${c.attempts})`}
                        </span>
                      )}
                    </td>
                    <td className="px-3 py-3 font-mono text-xs whitespace-nowrap text-ink-soft tabular-nums">
                      {new Date(c.created_at).toLocaleString()}
                    </td>
                  </tr>
                );
              })}
            </tbody>
          </table>
        </div>
      )}
    </section>
  );
}

/** Who spoke when, in the speakers' colours (D-60i); with a turn filter, only the matching
 * turns stay bright. Decorative: the row's text says the same. */
function Strip({ call, highlight }: { call: Call; highlight: Call["turns"] | null }) {
  const turns = call.turns ?? [];
  const speakers = speakerOrder(turns);
  const total = call.duration_s || 1;
  return (
    <div aria-hidden className="relative mt-2 h-1.5 max-w-sm rounded bg-sunk">
      {turns.map((t, i) => (
        <i
          key={i}
          className="absolute inset-y-0 rounded-sm"
          style={{
            left: `${(100 * t.start) / total}%`,
            width: `${Math.max(0.6, (100 * (t.end - t.start)) / total)}%`,
            background: speakerColor(speakers.indexOf(t.speaker)),
            opacity: highlight && !highlight.includes(t) ? 0.2 : 1,
          }}
        />
      ))}
    </div>
  );
}

/** The intent labels present in the loaded calls, for the filter menu. */
function turnLabels(calls: Call[]) {
  const intent = new Set<string>();
  for (const c of calls) for (const t of c.turns ?? []) if (t.intent) intent.add(t.intent);
  return { intent: [...intent].sort((a, b) => label(a).localeCompare(label(b))) };
}

function Select({
  label: name,
  value,
  onChange,
  children,
}: {
  label: string;
  value: string;
  onChange: (v: string) => void;
  children: React.ReactNode;
}) {
  return (
    <select
      aria-label={name}
      value={value}
      onChange={(e) => onChange(e.target.value)}
      className={`field ${value ? "border-s1 text-ink" : "text-ink-soft"}`}
    >
      <option value="">{`${name}: any`}</option>
      {children}
    </select>
  );
}
