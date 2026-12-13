import { useEffect, useMemo, useRef, useState } from "react";
import { type Benchmark, getBenchmark } from "./api";
import { DIARIZATION, INTENT } from "./claims";
import { DEMO, DEMO_TOTAL } from "./demo";
import { type Bar, Row, Waveform, playingLine, rowTime, useFollow } from "./Player";
import {
  PersonalMark,
  PlayButton,
  ThemeToggle,
  Wordmark,
  time,
} from "./ui";

const reducedMotion = () => matchMedia("(prefers-reduced-motion: reduce)").matches;

// D-60j: the landing page. Proof first: a playing call, then the measured numbers.
export default function Landing() {
  const [intro, setIntro] = useState(0); // bump to replay the intro
  const results = useRef<HTMLElement>(null);
  return (
    <div className="min-h-screen">
      <header className="mx-auto flex max-w-6xl items-center justify-between gap-3 px-4 py-4 sm:px-7">
        <Wordmark />
        <nav className="flex items-center gap-3 text-sm text-ink-soft sm:gap-5">
          <button
            type="button"
            onClick={() => results.current?.scrollIntoView({ behavior: "smooth" })}
            className="hidden hover:text-ink sm:inline"
          >
            Results
          </button>
          <a href="https://github.com/marzoukimouaid/tuncall" className="hover:text-ink">
            GitHub
          </a>
          <a href="#/calls" className="hover:text-ink">
            Dashboard
          </a>
          <ThemeToggle />
        </nav>
      </header>

      <section className="dot-grid relative border-y border-rule">
        <SignalLine key={intro} />
        <div className="mx-auto grid max-w-6xl items-center gap-11 px-4 pt-24 pb-12 sm:px-7 lg:grid-cols-[1fr_1.05fr]">
          <div key={intro} className="reveal min-w-0">
            <h1 className="mb-5 text-[clamp(36px,5vw,60px)] leading-[1.04] font-medium tracking-[-0.035em] text-balance">
              It understands{" "}
              <span lang="ar" className="font-semibold tracking-normal text-s2">
                الدارجة
              </span>{" "}
              on a phone line.
            </h1>
            <p className="mb-6 max-w-[46ch] text-[17px] leading-relaxed text-ink-soft">
              TunCall turns a recorded support call into a transcript split by speaker, with the
              intent, sentiment and key details of every line and a summary of the whole call. It
              runs on one laptop GPU.
            </p>
            <div className="flex flex-wrap items-center gap-2.5">
              <a href="#/calls" className="btn btn-primary">
                Explore sample calls
              </a>
              <button
                type="button"
                className="btn"
                onClick={() => results.current?.scrollIntoView({ behavior: "smooth" })}
              >
                Read the benchmarks
              </button>
            </div>
          </div>
          <DemoPlayer />
        </div>
        <button
          type="button"
          onClick={() => setIntro((n) => n + 1)}
          className="label absolute right-4 bottom-3 hover:text-ink sm:right-7"
        >
          Replay intro
        </button>
      </section>

      <Results ref={results} />

      <section className="mx-auto flex max-w-6xl flex-wrap items-center justify-between gap-6 border-b border-rule px-4 py-12 sm:px-7">
        <div className="max-w-[52ch]">
          <h2 className="text-[26px] leading-tight font-medium tracking-[-0.02em]">
            See the full analysis of a call.
          </h2>
          <p className="mt-2 text-ink-soft">
            Open the dashboard for processed sample calls: summary, transcript player, talk time and
            sentiment. The code, training configs and benchmark scripts are on GitHub.
          </p>
          <span className="note mt-2 block text-[22px]">every number here comes from a committed script</span>
        </div>
        <div className="flex flex-wrap gap-2.5">
          <a href="#/calls" className="btn btn-primary">
            Explore sample calls
          </a>
          <a href="#/analytics" className="btn">
            See the analytics
          </a>
          <a href="https://github.com/marzoukimouaid/tuncall" className="btn">
            Read the code
          </a>
        </div>
      </section>

      <footer className="mx-auto flex max-w-6xl flex-wrap items-center justify-between gap-3 px-4 py-8 text-sm text-stone sm:px-7">
        <a href="https://mouaid.tech/en" className="flex items-center gap-2 hover:text-ink">
          <PersonalMark />
          Built by Mouaid Marzouki
        </a>
        <a href="#/calls" className="font-mono text-xs hover:text-ink">
          Open the dashboard →
        </a>
      </footer>
    </div>
  );
}

/** A flat line that picks up speech (speaker 1, then speaker 2) and goes flat again. */
function SignalLine() {
  const parts = useMemo(() => {
    let seed = 3;
    const rnd = () => (seed = (seed * 9301 + 49297) % 233280) / 233280;
    const seg = (x0: number, x1: number, amp: number) => {
      let d = `M${x0} 35`;
      for (let x = x0 + 6; x <= x1; x += 6) {
        const env = Math.sin(((x - x0) / (x1 - x0)) * Math.PI);
        d += ` L${x} ${(35 + (rnd() - 0.5) * 2 * amp * env).toFixed(1)}`;
      }
      return d;
    };
    return [
      ["M0 35 H360", "var(--rule-strong)"],
      [seg(360, 600, 30), "var(--s1)"],
      [seg(612, 860, 26), "var(--s2)"],
      ["M860 35 H1200", "var(--rule-strong)"],
    ];
  }, []);
  const svg = useRef<SVGSVGElement>(null);
  useEffect(() => {
    if (reducedMotion() || !svg.current) return;
    let delay = 0;
    // non-scaling-stroke puts dashes in screen pixels, but getTotalLength is in viewBox units;
    // scale by the stretch (y is 1:1, so max(sx, 1) bounds it) or the lines draw part-way.
    const k = Math.max(svg.current.clientWidth / 1200, 1);
    for (const p of svg.current.querySelectorAll("path")) {
      const len = p.getTotalLength() * k;
      const dur = (p.getTotalLength() / 2600) * 1000;
      p.style.strokeDasharray = `${len}`;
      const anim = p.animate([{ strokeDashoffset: len }, { strokeDashoffset: 0 }], {
        duration: dur,
        delay,
        fill: "both",
        easing: "cubic-bezier(.6,.1,.3,1)",
      });
      // Drop the dash once drawn, so a later resize cannot cut the line.
      anim.onfinish = () => {
        p.style.strokeDasharray = "";
        anim.cancel();
      };
      delay += dur * 0.85;
    }
  }, []);
  return (
    <svg
      ref={svg}
      viewBox="0 0 1200 70"
      preserveAspectRatio="none"
      aria-hidden
      className="pointer-events-none absolute inset-x-0 top-6 h-[70px] w-full"
    >
      {parts.map(([d, c]) => (
        <path
          key={d}
          d={d}
          stroke={c}
          fill="none"
          strokeWidth={2.4}
          strokeLinecap="round"
          strokeLinejoin="round"
          vectorEffect="non-scaling-stroke"
        />
      ))}
    </svg>
  );
}

/** The sample call, playing on a loop with word-by-word highlight. */
function DemoPlayer() {
  const [t, setT] = useState(() => (reducedMotion() ? DEMO[3].end + 0.1 : 0));
  const [playing, setPlaying] = useState(() => !reducedMotion());
  useEffect(() => {
    if (!playing) return;
    let last = performance.now();
    let raf = requestAnimationFrame(function tick(now) {
      setT((x) => (x + (now - last) / 1000) % DEMO_TOTAL);
      last = now;
      raf = requestAnimationFrame(tick);
    });
    return () => cancelAnimationFrame(raf);
  }, [playing]);

  const current = playingLine(DEMO, t);
  const box = useFollow(current);

  const bars = useMemo(() => waveBars(90), []);
  return (
    <section className="screen min-w-0 rounded-[22px] border border-rule p-5" aria-label="Demo player">
      <div className="flex flex-wrap items-center justify-between gap-3">
        <div className="flex items-center gap-3">
          <PlayButton playing={playing} onClick={() => setPlaying((p) => !p)} />
          <div>
            <div className="label">Sample call · 2 speakers</div>
            <div className="font-mono text-xs text-ink-soft tabular-nums">
              {time(t)} / {time(DEMO_TOTAL)}
            </div>
          </div>
        </div>
        <div className="font-mono text-xs">
          <span className="text-s1">● S1 agent</span>
          <span className="ml-3 text-s2">● S2 customer</span>
        </div>
      </div>
      <Waveform bars={bars} t={t} total={DEMO_TOTAL} seek={setT} />
      <div ref={box} className="relative grid max-h-[300px] gap-1 overflow-y-auto pr-1">
        {DEMO.map((line, i) => (
          <Row
            key={i}
            line={line}
            t={rowTime(line, t)}
            now={i === current}
            seek={setT}
            tagsAfterLine
          />
        ))}
      </div>
      <div className="mt-3 flex flex-wrap justify-between gap-2">
        <span className="label">Click any word to jump there</span>
        <span className="label">Sample written for this page · tags from the shipped models</span>
      </div>
    </section>
  );
}

/** Deterministic bars: speech inside the demo's lines, silence between them. */
function waveBars(n: number): Bar[] {
  let seed = 7;
  const rnd = () => (seed = (seed * 9301 + 49297) % 233280) / 233280;
  return Array.from({ length: n }, (_, i) => {
    const t = ((i + 0.5) / n) * DEMO_TOTAL;
    const line = DEMO.find((l) => t >= l.start && t <= l.end);
    return { t, speaker: line ? line.speaker : -1, h: line ? 18 + rnd() * 82 : 6 };
  });
}

const MODEL_NAME: Record<string, string> = {
  "turbo-lora-r32": "MouaidASR",
  farukstt: "FarukSTT",
  "whisper-large-v3-turbo": "Whisper turbo",
};

function Results({ ref }: { ref: React.Ref<HTMLElement> }) {
  const [bench, setBench] = useState<Benchmark | null>(null);
  const [failed, setFailed] = useState(false);
  useEffect(() => {
    getBenchmark()
      .then(setBench)
      .catch(() => setFailed(true));
  }, []);
  // "on a phone line": the telephone-channel test set (D-25a), not clean audio
  const set = bench?.test_sets["telephone"];
  const rows = set
    ? Object.entries(set.scores)
        .filter(([m]) => m in MODEL_NAME)
        .sort(([, a], [, b]) => a.wer - b.wer)
    : [];
  const ours = set?.scores["turbo-lora-r32"];
  const scale = Math.max(1.5, ...rows.map(([, s]) => s.wer));
  return (
    <section
      ref={ref}
      className="mx-auto grid max-w-6xl scroll-mt-6 border-b border-rule md:grid-cols-3"
    >
      <Stat
        label={`Word error rate · phone audio · ${set?.utterances.toLocaleString("en") ?? "…"} utterances`}
        value={ours ? (100 * ours.wer).toFixed(1) : failed ? "n/a" : "…"}
        unit="%"
        text={
          failed
            ? "Scores unavailable: the benchmark file did not load."
            : "MouaidASR, my fine-tuned Whisper, on held-out recordings never used for training or tuning, passed through a landline channel. Lower is better."
        }
      >
        <div className="mt-3 grid gap-2">
          {rows.map(([m, s]) => (
            <div key={m} className="grid grid-cols-[108px_1fr_48px] items-center gap-2.5 text-[13px]">
              <span className="truncate text-ink-soft">{MODEL_NAME[m]}</span>
              <span className="h-2.5 overflow-hidden rounded-sm bg-sunk">
                <b
                  className="block h-full rounded-sm"
                  style={{
                    width: `${(100 * s.wer) / scale}%`,
                    background:
                      m === "turbo-lora-r32"
                        ? "var(--s1)"
                        : s.wer > 1
                          ? "repeating-linear-gradient(-45deg, var(--stone) 0 4px, transparent 4px 7px)"
                          : "var(--stone)",
                  }}
                />
              </span>
              <span className="text-right font-mono text-xs tabular-nums">
                {(100 * s.wer).toFixed(1)}
              </span>
            </div>
          ))}
        </div>
        {rows.some(([, s]) => s.wer > 1) && (
          <span className="note mt-2.5 block text-xl">
            over 100%? inserted words count as errors too, and that model loops and invents them.
          </span>
        )}
      </Stat>
      <Stat
        label={`Who spoke when · phone audio · ${DIARIZATION.calls} test calls`}
        value={DIARIZATION.der}
        unit="% DER"
        text="Diarization error rate: the share of call time given to the wrong speaker, missed or invented. Measured on simulated two-speaker conversations through a landline channel; real calls will score worse, and the README says so."
      />
      <Stat
        label="Intent accuracy · on ASR output"
        value={INTENT.accuracy}
        unit="%"
        text={`Intent read from the model's own transcripts of clean audio, not reference text: ${INTENT.utterances} test utterances, 95% CI ${INTENT.ciLow}\u00a0to\u00a0${INTENT.ciHigh}.`}
      />
    </section>
  );
}

function Stat({
  label,
  value,
  unit,
  text,
  children,
}: {
  label: string;
  value: string;
  unit: string;
  text: string;
  children?: React.ReactNode;
}) {
  return (
    <div className="min-w-0 border-rule px-4 py-7 not-last:border-b sm:px-7 md:not-last:border-r md:not-last:border-b-0">
      <span className="label">{label}</span>
      <div className="mt-3 mb-2 font-mono text-[44px] leading-none font-medium tracking-tight tabular-nums">
        {value}
        <small className="text-lg text-stone">{unit}</small>
      </div>
      <p className="text-sm text-pretty text-ink-soft">{text}</p>
      {children}
    </div>
  );
}
