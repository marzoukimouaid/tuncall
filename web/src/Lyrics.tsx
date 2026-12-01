import { useEffect, useMemo, useRef } from "react";
import type { Entity, Segment, Summary } from "./api";
import { currentLine, lyricLines } from "./lyrics";
import { Chip } from "./ui";

// D-60e: the player's background follows the current line's sentiment.
const SENTIMENT_BG = {
  positive: "bg-green-100",
  negative: "bg-red-100",
  none: "bg-slate-100",
};

// D-60b: lyrics-style player. The current line sits in the middle and the next one takes
// over on time; speakers on two sides with their role guess; entities marked in the line,
// the intent as a tag.
export default function Lyrics({
  segments,
  summary,
  now,
  seek,
}: {
  segments: Segment[];
  summary?: Summary | null;
  now: number;
  seek: (t: number) => void;
}) {
  const lines = useMemo(() => lyricLines(segments), [segments]);
  const speakers = useMemo(() => [...new Set(lines.map((l) => l.speaker))], [lines]);
  const current = currentLine(lines, now);
  const box = useRef<HTMLDivElement>(null);

  useEffect(() => {
    const el = box.current;
    const line = el?.children[current + 1] as HTMLElement | undefined; // child 0 is the top spacer
    if (!el || !line) return;
    el.scrollTo({
      top: line.offsetTop - el.clientHeight / 2 + line.clientHeight / 2,
      behavior: "smooth",
    });
  }, [current]);

  const bg = SENTIMENT_BG[lines[current]?.sentiment ?? "none"];
  return (
    <div
      ref={box}
      className={`relative h-[60vh] overflow-y-auto rounded-lg px-4 transition-colors duration-700 ${bg}`}
    >
      <div className="h-[30vh]" aria-hidden />
      {lines.map((line, i) => {
        const right = speakers.indexOf(line.speaker) % 2 === 1;
        const firstOfTurn = i === 0 || lines[i - 1].turn !== line.turn;
        // Values not in this line's text (D-60d fallback) show as chips instead of marks.
        const loose = line.entities.filter((e) => !e.value || !line.text.includes(e.value));
        return (
          <div
            key={i}
            className={`flex flex-col py-1.5 ${right ? "items-end text-right" : "items-start"}`}
          >
            {firstOfTurn && (
              <span className="mt-3 text-xs font-medium tracking-wide text-slate-500 uppercase">
                {line.role} · {line.speaker}
              </span>
            )}
            <button
              onClick={() => seek(line.start)}
              aria-current={i === current ? "true" : undefined}
              className={`max-w-[80%] text-start transition-all duration-300 ${
                i === current ? "scale-100 opacity-100" : "scale-95 opacity-40 hover:opacity-70"
              }`}
            >
              {/* D-10: Arabic script throughout, so lines read right-to-left */}
              <span dir="rtl" lang="ar" className="block text-2xl leading-relaxed font-medium">
                <Marked text={line.text} entities={line.entities} />
              </span>
              {(line.intent || loose.length > 0) && (
                <span className="mt-1 flex flex-wrap gap-1 text-xs">
                  {line.intent && (
                    <Chip label={`intent: ${line.intent}`} className="bg-blue-100 text-blue-900" />
                  )}
                  {loose.map((e, j) => (
                    <Chip key={j} label={`${e.type}: ${e.value}`} />
                  ))}
                </span>
              )}
            </button>
          </div>
        );
      })}
      {summary && <SummaryCard summary={summary} />}
      <div className="h-[30vh]" aria-hidden />
    </div>
  );
}

const OUTCOME_CLASS: Record<Summary["outcome"], string> = {
  resolved: "bg-green-100 text-green-900",
  unresolved: "bg-red-100 text-red-900",
  escalated: "bg-amber-100 text-amber-900",
};

/** D-60b: the call's summary card (D-33b) after the last line. */
function SummaryCard({ summary }: { summary: Summary }) {
  const rows = [
    ["Reason", summary.reason],
    ["Actions", summary.actions],
    ["Follow-up", summary.follow_up || "Nothing follows."],
  ];
  return (
    <section className="mx-auto mt-10 max-w-xl space-y-2 rounded-lg bg-white p-4 shadow-sm">
      <div className="flex items-center justify-between">
        <h2 className="font-semibold">Call summary</h2>
        <Chip label={summary.outcome} className={OUTCOME_CLASS[summary.outcome]} />
      </div>
      <dl className="space-y-1.5 text-sm">
        {rows.map(([k, v]) => (
          <div key={k}>
            <dt className="text-xs font-medium tracking-wide text-slate-500 uppercase">{k}</dt>
            <dd>{v}</dd>
          </div>
        ))}
      </dl>
    </section>
  );
}

/** The line's text with each entity value it contains marked as a chip with its type. */
function Marked({ text, entities }: { text: string; entities: Entity[] }) {
  const hits = entities
    .map((e) => ({ e, at: text.indexOf(e.value) }))
    .filter((h) => h.e.value && h.at >= 0)
    .sort((a, b) => a.at - b.at);
  const parts: React.ReactNode[] = [];
  let pos = 0;
  for (const { e, at } of hits) {
    if (at < pos) continue; // overlaps an earlier entity
    parts.push(text.slice(pos, at));
    parts.push(
      <mark key={at} className="rounded bg-amber-200 px-1 text-inherit">
        {e.value}
        <span dir="ltr" className="ms-1 align-super text-[0.5em] text-amber-900">
          {e.type}
        </span>
      </mark>,
    );
    pos = at + e.value.length;
  }
  parts.push(text.slice(pos));
  return <>{parts}</>;
}
