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
  return (
    <section className="space-y-4">
      {error && <p className="text-sm text-red-700">Test-set scores unavailable: {error}</p>}
      {bench && (
        <Bars
          bench={bench}
          base={record.meta.base_asr_model_version}
          tuned={segments[0]?.asr_model_version}
        />
      )}
      <div className="grid grid-cols-2 gap-x-4 text-sm font-medium text-slate-600">
        <span>Base Whisper large-v3-turbo</span>
        <span>Fine-tuned for Tunisian Darija</span>
      </div>
      <ol className="space-y-2">
        {segments.map((seg, i) => {
          const { a, b } = wordDiff(seg.text_base ?? "", seg.text_raw);
          return (
            <li key={i} className="rounded-lg bg-white p-3 shadow-sm">
              <button
                onClick={() => seek(seg.start)}
                className="mb-1 font-mono text-xs text-blue-700 hover:underline"
                aria-label={`Play from ${time(seg.start)}`}
              >
                ▶ {time(seg.start)} {seg.speaker}
              </button>
              <div className="grid grid-cols-2 gap-x-4">
                <Words words={a} changed="bg-red-100 text-red-900" />
                <Words words={b} changed="bg-green-100 text-green-900" />
              </div>
            </li>
          );
        })}
      </ol>
    </section>
  );
}

function Words({ words, changed }: { words: Word[]; changed: string }) {
  return (
    // D-10: Arabic script, right-to-left
    <p dir="rtl" lang="ar" className="text-lg leading-relaxed">
      {words.map((w, i) => (
        <span key={i}>
          {i > 0 && " "}
          <span className={w.same ? "" : `rounded px-0.5 ${changed}`}>{w.word}</span>
        </span>
      ))}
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
    { label: "Base", model: name(base), bar: "bg-slate-400" },
    { label: "Fine-tuned", model: name(tuned), bar: "bg-blue-700" },
  ];
  if (rows.some((r) => !r.model)) {
    return <p className="text-sm text-slate-600">No test-set scores for these model versions.</p>;
  }
  const sets = Object.entries(bench.test_sets);
  const max = Math.max(...sets.flatMap(([, s]) => rows.map((r) => s.scores[r.model!].wer)), 1e-9);
  return (
    <div className="space-y-3 rounded-lg bg-white p-4 shadow-sm">
      <h2 className="font-semibold">Word error rate on the frozen test sets</h2>
      <div className="grid gap-4 sm:grid-cols-3">
        {sets.map(([set, s]) => (
          <div key={set} className="space-y-1.5">
            <p className="text-sm font-medium">
              {setLabel(set)}{" "}
              <span className="font-normal text-slate-500">({s.utterances} utterances)</span>
            </p>
            {rows.map((r) => {
              const sc = s.scores[r.model!];
              return (
                <div key={r.label} className="text-xs">
                  <div className="flex justify-between text-slate-600">
                    <span>{r.label}</span>
                    <span title={`95% CI ${pct(sc.wer_ci_low)}–${pct(sc.wer_ci_high)}`}>
                      WER {pct(sc.wer)} · CER {pct(sc.cer)}
                    </span>
                  </div>
                  <div className="h-2 rounded bg-slate-100">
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
      <p className="text-xs text-slate-500">
        Lower is better; hover a score for its 95% confidence interval. WER above 100% means the
        model added words (often a decoding loop). The test sets are never used for training or
        tuning.
      </p>
    </div>
  );
}
