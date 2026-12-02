import { useEffect, useState } from "react";
import { type Benchmark, type CallRecord, getBenchmark } from "./api";
import { shorten, type Word, wordDiff } from "./diff";

// "test-general" -> "General": readers see a name, not a file name
const setLabel = (key: string) => key.replace(/^test-/, "").replace(/^./, (c) => c.toUpperCase());
const pct = (x: number) => `${(100 * x).toFixed(1)}%`;
// The two marks share one offset, set well below the line so Arabic dots stay clear
const BASE_MARK =
  "rounded bg-bad/15 px-0.5 underline decoration-wavy decoration-bad decoration-[1.5px] underline-offset-[0.5em] [text-decoration-skip-ink:none]";
const TUNED_MARK =
  "rounded bg-good/15 px-0.5 underline decoration-good decoration-2 underline-offset-[0.5em] [text-decoration-skip-ink:none]";
const BASE = "Base Whisper large-v3-turbo";
const TUNED = "MouaidASR, fine-tuned for Tunisian Darija";
const time = (s: number) => `${Math.floor(s / 60)}:${String(Math.floor(s % 60)).padStart(2, "0")}`;

// D-60c: base Whisper next to the fine-tuned model on this call (differences marked), with the
// frozen test-set WER / CER of the same two models from the benchmark output.
export default function Compare({
  record,
  seek,
}: {
  record: CallRecord;
  seek: (t: number) => void;
}) {
  const [bench, setBench] = useState<Benchmark | null>(null);
  const [error, setError] = useState<string | null>(null);
  useEffect(() => {
    getBenchmark()
      .then(setBench)
      .catch((e: Error) => setError(e.message));
  }, []);

  const segments = record.segments.filter((s) => s.text_base !== null);
  const diffs = segments.map((seg) => wordDiff(seg.text_base ?? "", seg.text_raw));
  const differ = diffs.filter((d) => d.changes > 0).length;
  return (
    <section className="space-y-4">
      {error && <p className="text-sm text-bad">Test-set scores unavailable: {error}</p>}
      {bench && (
        <Bars
          bench={bench}
          base={record.meta.base_asr_model_version}
          tuned={segments[0]?.asr_model_version}
        />
      )}
      <p className="text-sm leading-8 text-ink-soft">
        The two models differ on <b className="font-medium text-ink">{differ}</b> of{" "}
        {segments.length} turns. <del className={`${BASE_MARK} text-ink`}>Wavy red line</del>: only
        base Whisper wrote it. <ins className={`${TUNED_MARK} text-ink`}>Green line</ins>: only
        MouaidASR wrote it. <Times n={12} />: the same words repeated in a row, shown once. Spelling
        variants the scorer ignores don't count as differences.
      </p>
      <div className="label hidden grid-cols-2 gap-x-4 sm:grid">
        <span>{BASE}</span>
        <span>{TUNED}</span>
      </div>
      <ol className="space-y-2">
        {segments.map((seg, i) => {
          const { a, b, changes } = diffs[i];
          return (
            <li key={i} className="card p-3.5">
              <div className="mb-1.5 flex flex-wrap items-baseline justify-between gap-2 font-mono text-xs">
                <button
                  onClick={() => seek(seg.start)}
                  className="text-ink-soft hover:text-ink"
                  aria-label={`Play from ${time(seg.start)}, ${seg.speaker}`}
                >
                  ▶ {time(seg.start)} {seg.speaker}
                </button>
                <span className={changes ? "text-ink" : "text-stone"}>
                  {changes
                    ? `${changes} ${changes === 1 ? "word differs" : "words differ"}`
                    : "Same text"}
                </span>
              </div>
              <div className="grid gap-x-4 gap-y-3 sm:grid-cols-2">
                <Words words={a} side="base" />
                <Words words={b} side="tuned" />
              </div>
            </li>
          );
        })}
      </ol>
    </section>
  );
}

const Times = ({ n }: { n: number }) => (
  <span
    dir="ltr"
    className="rounded border border-rule-strong px-1 font-mono text-[11px] text-ink-soft"
    title={`Repeated ${n} times in a row`}
  >
    ×{n}
  </span>
);

/** Text only one side has gets a wavy red line (base) or a straight green one (MouaidASR),
 * so the difference reads without colour; <del>/<ins> tell screen readers too. No strike:
 * it would sit on the line Arabic letters join along. */
function Words({ words, side }: { words: Word[]; side: "base" | "tuned" }) {
  const label = side === "base" ? BASE : TUNED;
  return (
    <div>
      {/* phones stack the two sides, so each needs its own label */}
      <p className="label mb-1 sm:hidden">{label}</p>
      {/* D-10: Arabic script, right-to-left */}
      <p
        dir="rtl"
        lang="ar"
        aria-label={label}
        className="text-lg leading-[2.1] [overflow-wrap:anywhere]"
      >
        {words.map((w, i) => {
          const { text: shown, cut } = shorten(w.word);
          const text = (
            <>
              {cut ? (
                <span title={`Looped: ${w.word.length} letters in one word`}>{shown}</span>
              ) : (
                shown
              )}
              {w.times > 1 && (
                <>
                  {" "}
                  <Times n={w.times} />
                </>
              )}
            </>
          );
          return (
            <span key={i}>
              {i > 0 && " "}
              {w.same ? (
                text
              ) : side === "base" ? (
                <del className={BASE_MARK}>{text}</del>
              ) : (
                <ins className={TUNED_MARK}>{text}</ins>
              )}
            </span>
          );
        })}
      </p>
    </div>
  );
}

function Bars({
  bench,
  base,
  tuned,
}: {
  bench: Benchmark;
  base: string | null;
  tuned: string | undefined;
}) {
  const name = (version: string | null | undefined) =>
    Object.entries(bench.models).find(([, v]) => v === version)?.[0];
  // MouaidASR first: it is the claim, base Whisper is the reference
  const rows = [
    { label: "MouaidASR", model: name(tuned), bar: "bg-good", text: "font-medium text-ink" },
    { label: "Base Whisper", model: name(base), bar: "bg-stone", text: "text-ink-soft" },
  ];
  if (rows.some((r) => !r.model)) {
    return <p className="text-sm text-ink-soft">No test-set scores for these model versions.</p>;
  }
  const sets = Object.entries(bench.test_sets);
  return (
    <div className="card space-y-4">
      <h2 className="label">Word error rate on held-out test sets · lower is better</h2>
      <div className="grid gap-4 sm:grid-cols-3">
        {sets.map(([set, s]) => {
          const fewer = 1 - s.scores[rows[0].model!].wer / s.scores[rows[1].model!].wer;
          return (
            <div key={set} className="space-y-1.5">
              <p className="text-sm font-medium">
                {setLabel(set)}{" "}
                <span className="font-normal text-stone">({s.utterances} utterances)</span>
              </p>
              <p className="pb-1 text-ink-soft">
                <span className="text-2xl font-semibold text-good tabular-nums">
                  {Math.round(100 * fewer)}%
                </span>{" "}
                <span className="text-sm">fewer word errors</span>
              </p>
              {rows.map((r) => {
                const sc = s.scores[r.model!];
                return (
                  <div key={r.label} className="text-xs">
                    <div className={`flex flex-wrap justify-between gap-x-2 ${r.text}`}>
                      <span>{r.label}</span>
                      <span
                        className="font-mono whitespace-nowrap tabular-nums"
                        title={`95% CI ${pct(sc.wer_ci_low)}–${pct(sc.wer_ci_high)}`}
                      >
                        WER {pct(sc.wer)} · CER {pct(sc.cer)}
                      </span>
                    </div>
                    {/* fixed 0-100% track; past 100% the bar's end is hatched */}
                    <div className="h-2 rounded bg-sunk">
                      <div
                        className={`h-2 rounded ${r.bar} ${sc.wer > 1 ? "bg-[repeating-linear-gradient(-45deg,transparent_0_3px,rgb(0_0_0/0.45)_3px_6px)] bg-[length:16px_100%] bg-right bg-no-repeat" : ""}`}
                        style={{ width: `${100 * Math.min(sc.wer, 1)}%` }}
                      />
                    </div>
                  </div>
                );
              })}
            </div>
          );
        })}
      </div>
      <p className="text-xs text-stone">
        Bars run from 0 to 100%. A hatched end means the score is above 100%: the model added words,
        often in a decoding loop. Hover a score for its 95% confidence interval. The test sets are
        never used for training or tuning.
      </p>
    </div>
  );
}
