import { useEffect, useState } from "react";
import { type Benchmark, type CallRecord, getBenchmark } from "./api";
import { type Word, wordDiff } from "./diff";

// "test-general" -> "General": readers see a name, not a file name
const setLabel = (key: string) => key.replace(/^test-/, "").replace(/^./, (c) => c.toUpperCase());
const pct = (x: number) => `${(100 * x).toFixed(1)}%`;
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
      <p className="text-sm text-ink-soft">
        The two models differ on <b className="font-medium text-ink">{differ}</b> of{" "}
        {segments.length} turns. <del className="text-bad decoration-2">Struck through</del>: only the
        base model wrote it. <ins className="text-good decoration-2 underline-offset-4">Underlined</ins>:
        only the fine-tuned model wrote it. <Times n={12} />: the same words repeated in a row,
        shown once. Spelling variants the scorer ignores don't count as differences.
      </p>
      <div className="label grid grid-cols-2 gap-x-4">
        <span>Base Whisper large-v3-turbo</span>
        <span>Fine-tuned for Tunisian Darija</span>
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
                  {changes ? `${changes} ${changes === 1 ? "word differs" : "words differ"}` : "Same text"}
                </span>
              </div>
              <div className="grid grid-cols-2 gap-x-4">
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

/** Text only one side has is struck through (base) or underlined (fine-tuned), so the
 * difference reads without colour; <del>/<ins> tell screen readers too. */
function Words({ words, side }: { words: Word[]; side: "base" | "tuned" }) {
  return (
    // D-10: Arabic script, right-to-left
    <p dir="rtl" lang="ar" className="text-lg leading-relaxed">
      {words.map((w, i) => {
        const text = (
          <>
            {w.word}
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
              <del className="rounded bg-bad/15 px-0.5 text-bad decoration-2">{text}</del>
            ) : (
              <ins className="rounded bg-good/15 px-0.5 text-good underline decoration-2 underline-offset-[6px]">
                {text}
              </ins>
            )}
          </span>
        );
      })}
    </p>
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
  const rows = [
    { label: "Base", model: name(base), bar: "bg-stone" },
    { label: "Fine-tuned", model: name(tuned), bar: "bg-s1" },
  ];
  if (rows.some((r) => !r.model)) {
    return <p className="text-sm text-ink-soft">No test-set scores for these model versions.</p>;
  }
  const sets = Object.entries(bench.test_sets);
  const max = Math.max(...sets.flatMap(([, s]) => rows.map((r) => s.scores[r.model!].wer)), 1e-9);
  return (
    <div className="card space-y-4">
      <h2 className="label">Word error rate on the frozen test sets</h2>
      <div className="grid gap-4 sm:grid-cols-3">
        {sets.map(([set, s]) => (
          <div key={set} className="space-y-1.5">
            <p className="text-sm font-medium">
              {setLabel(set)}{" "}
              <span className="font-normal text-stone">({s.utterances} utterances)</span>
            </p>
            {rows.map((r) => {
              const sc = s.scores[r.model!];
              return (
                <div key={r.label} className="text-xs">
                  <div className="flex flex-wrap justify-between gap-x-2 text-ink-soft">
                    <span>{r.label}</span>
                    <span className="font-mono whitespace-nowrap tabular-nums" title={`95% CI ${pct(sc.wer_ci_low)}–${pct(sc.wer_ci_high)}`}>
                      WER {pct(sc.wer)} · CER {pct(sc.cer)}
                    </span>
                  </div>
                  <div className="h-2 rounded bg-sunk">
                    <div
                      className={`h-2 rounded ${r.bar}`}
                      style={{ width: `${(100 * sc.wer) / max}%` }}
                    />
                  </div>
                </div>
              );
            })}
          </div>
        ))}
      </div>
      <p className="text-xs text-stone">
        Lower is better; hover a score for its 95% confidence interval. WER above 100% means the
        model added words (often a decoding loop). The test sets are never used for training or
        tuning.
      </p>
    </div>
  );
}
