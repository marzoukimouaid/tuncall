import { memo, useEffect, useRef, useState } from "react";
import { label, sentimentLabel } from "./labels";
import { speakerColor, speakerWash, time } from "./ui";

// D-60k: the transcript player shared by the landing demo and the call view. Lines are
// rows with a speaker label; words light up as they are spoken and seek on click.

export interface PlayerWord {
  w: string;
  start: number;
  end: number;
  entity: string | null; // entity type, when the word is part of one
}

export interface PlayerLine {
  speaker: number; // index into the call's speakers (colours)
  name: string; // "S1"
  role: string;
  intent: string | null;
  sentiment: "positive" | "negative" | null;
  tags: string[]; // entity tags shown under the line
  words: PlayerWord[];
  start: number;
  end: number;
}

export interface Bar {
  t: number;
  speaker: number; // -1 = silence
  h: number; // percent of the waveform's height
}

const SENTIMENT_DOT = { positive: "var(--good)", negative: "var(--bad)" };

/** Index of the line playing at t (with a little slack around it), or -1. */
export const playingLine = (lines: PlayerLine[], t: number) =>
  lines.findIndex((l) => t >= l.start - 0.35 && t < l.end + 0.35);

/** Keeps the playing row in view inside a scrolling box. */
export function useFollow(current: number) {
  const box = useRef<HTMLDivElement>(null);
  useEffect(() => {
    const el = box.current;
    const row = el?.children[current] as HTMLElement | undefined;
    if (el && row) el.scrollTo({ top: row.offsetTop - 70, behavior: "smooth" });
  }, [current]);
  return box;
}

/** The time a row needs: rows far from t only care whether they are past or ahead, so
 * memo() skips them while the playhead moves. */
export const rowTime = (line: PlayerLine, t: number) =>
  t < line.start - 1 ? -1 : t > line.end + 1 ? Number.MAX_VALUE : t;

export const Row = memo(function Row({
  line,
  t,
  now,
  seek,
  tagsAfterLine = false,
}: {
  line: PlayerLine;
  t: number;
  now: boolean;
  seek: (t: number) => void;
  tagsAfterLine?: boolean; // landing: tags appear once the line has been said
}) {
  const s = line.speaker;
  return (
    <div
      aria-current={now || undefined}
      className="grid gap-x-3 rounded-xl px-2.5 py-2 transition-colors sm:grid-cols-[64px_1fr]"
      // the playing row: the speaker's wash plus a bar in its colour, readable on the dark screen
      style={now ? { background: speakerWash(s), boxShadow: `inset 3px 0 0 ${speakerColor(s)}` } : undefined}
    >
      {/* one tab stop per turn; words below seek on click only (D-60n) */}
      <button
        type="button"
        onClick={() => seek(line.start)}
        aria-label={`Play from ${time(line.start)}: ${line.name}, ${line.role}`}
        className="self-start rounded pt-1.5 text-left font-mono text-[12.5px] leading-tight tracking-wider uppercase hover:underline"
        style={{ color: speakerColor(s) }}
      >
        {line.name}
        <small className="mt-0.5 block text-[11px] tracking-wide text-stone">{line.role}</small>
      </button>
      <div className="min-w-0">
        {/* D-10: Arabic script throughout, so lines read right-to-left */}
        <p lang="ar" dir="rtl" className="text-[19px] leading-[1.75] font-medium text-ink-soft">
          {line.words.map((w, j) => (
            <span key={j}>
              <span
                onClick={() => seek(w.start)}
                className={`cursor-pointer rounded px-0.5 transition-colors ${w.start <= t ? "text-ink" : ""} ${
                  w.entity ? "border-b-2 border-dotted border-ink-soft" : ""
                }`}
                style={t >= w.start && t < w.end ? { background: speakerWash(s), color: "var(--ink)", outline: `1px solid ${speakerColor(s)}` } : undefined}
              >
                {w.w}
              </span>{" "}
            </span>
          ))}
        </p>
        <div
          className={`mt-0.5 flex flex-wrap justify-end gap-1.5 transition-opacity duration-300 ${
            !tagsAfterLine || t >= line.end ? "opacity-100" : "opacity-0"
          }`}
        >
          {line.intent && <Tag>{label(line.intent)}</Tag>}
          <Tag>
            <SentimentMark sentiment={line.sentiment} />
            {sentimentLabel(line.sentiment)}
          </Tag>
          {line.tags.map((e) => (
            <Tag key={e}>{label(e)}</Tag>
          ))}
        </div>
      </div>
    </div>
  );
});

/** Sentiment as a shape as well as a colour: up, down, or a dash for neutral. */
export const SentimentMark = ({ sentiment }: { sentiment: "positive" | "negative" | null }) => (
  <span
    aria-hidden
    className="mr-1.5 inline-block w-2 text-center"
    style={{ color: sentiment ? SENTIMENT_DOT[sentiment] : "var(--ink-soft)" }}
  >
    {sentiment === "positive" ? "▲" : sentiment === "negative" ? "▼" : "–"}
  </span>
);

const Tag = ({ children }: { children: React.ReactNode }) => (
  <span className="rounded border border-rule px-1.5 py-1 font-mono text-[12px] leading-none text-ink-soft">
    {children}
  </span>
);

/** Bars coloured by speaker up to the playhead; a slider that seeks on click and arrows. */
export function Waveform({
  bars,
  t,
  total,
  seek,
  speakerAt,
}: {
  bars: Bar[];
  t: number;
  total: number;
  seek: (t: number) => void;
  speakerAt?: string; // who is speaking at t, read out with the position
}) {
  return (
    <div
      role="slider"
      tabIndex={0}
      aria-label="Seek"
      aria-valuemin={0}
      aria-valuemax={Math.round(total)}
      aria-valuenow={Math.round(t)}
      aria-valuetext={`${time(t)} of ${time(total)}${speakerAt ? `, ${speakerAt}` : ""}`}
      onClick={(e) => {
        const r = e.currentTarget.getBoundingClientRect();
        seek(((e.clientX - r.left) / r.width) * total);
      }}
      onKeyDown={(e) => {
        if (e.key === "ArrowRight") seek(Math.min(total, t + 2));
        if (e.key === "ArrowLeft") seek(Math.max(0, t - 2));
      }}
      className="my-3.5 flex h-[46px] cursor-pointer items-center gap-px sm:gap-0.5"
    >
      {bars.map((b, i) => (
        <i
          key={i}
          className="min-w-px flex-1 rounded-sm transition-colors"
          style={{
            height: `${b.h}%`,
            background: b.speaker >= 0 && b.t <= t ? speakerColor(b.speaker) : "var(--rule)",
          }}
        />
      ))}
    </div>
  );
}

/** Loudest sample per bar of an audio file, 0 to 1; null until decoded (or if it fails). */
export function usePeaks(url: string | null, n: number): number[] | null {
  const [peaks, setPeaks] = useState<number[] | null>(null);
  useEffect(() => {
    setPeaks(null);
    if (!url) return;
    let alive = true;
    fetch(url)
      .then((r) => r.arrayBuffer())
      // 8 kHz mono is plenty for bar heights and keeps long calls small in memory
      .then((buf) => new OfflineAudioContext(1, 1, 8000).decodeAudioData(buf))
      .then((audio) => {
        const x = audio.getChannelData(0);
        const size = Math.max(1, Math.floor(x.length / n));
        const p = Array.from({ length: n }, (_, i) => {
          let m = 0;
          for (let j = i * size; j < Math.min(x.length, (i + 1) * size); j++)
            m = Math.max(m, Math.abs(x[j]));
          return m;
        });
        const top = Math.max(...p) || 1;
        if (alive) setPeaks(p.map((v) => v / top));
      })
      .catch(() => {}); // keep the flat bars
    return () => {
      alive = false;
    };
  }, [url, n]);
  return peaks;
}

/** A screen-reader line for play, pause and seek; silent while the audio just runs. */
export function usePlaybackAnnouncement(playing: boolean, t: number): string {
  const [msg, setMsg] = useState("");
  const at = useRef(t);
  at.current = t;
  useEffect(() => {
    setMsg(playing ? `Playing from ${time(at.current)}` : at.current > 0 ? `Paused at ${time(at.current)}` : "");
  }, [playing]);
  return msg;
}
