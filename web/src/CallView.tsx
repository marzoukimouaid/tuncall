import { useCallback, useEffect, useMemo, useRef, useState } from "react";
import { audioUrl, type Call, type CallRecord, getCall, type Summary } from "./api";
import Compare from "./Compare";
import {
  type Bar,
  Row,
  Waveform,
  playingLine,
  rowTime,
  useFollow,
  usePeaks,
  usePlaybackAnnouncement,
} from "./Player";
import { OUTCOME_DOT, POLL_MS, PlayButton, StatusBadge, speakerColor, speakerOrder, time } from "./ui";
import { label } from "./labels";
import { callLines } from "./words";

// Pipeline order; JSONB storage does not keep the key order.
const STAGES = ["diarize", "asr", "nlp"];

// "org/model@41f01f3fe87f…" -> "org/model@41f01f3": the full version stays in the tooltip
const shortVersion = (v: string) => v.replace(/@([0-9a-f]{7})[0-9a-f]{8,}/g, "@$1");

type View = "transcript" | "compare" | "details";

// D-60a screen 3, laid out per D-60n: a one-line summary, then the transcript player (D-60k)
// with Transcript, Compare and Details as tabs under it. `start`: open at this second.
export default function CallView({ id, start = 0 }: { id: string; start?: number }) {
  const [call, setCall] = useState<Call | null>(null);
  const [error, setError] = useState<string | null>(null);
  const [now, setNow] = useState(start);
  const [playing, setPlaying] = useState(false);
  const [view, setView] = useState<View>("transcript");
  const audio = useRef<HTMLAudioElement>(null);

  useEffect(() => {
    let timer: ReturnType<typeof setTimeout> | undefined;
    let alive = true;
    const load = () =>
      getCall(id)
        .then((c) => {
          if (!alive) return;
          setCall(c);
          setError(null);
          if (c.status === "queued" || c.status === "processing") {
            timer = setTimeout(load, POLL_MS);
          }
        })
        .catch((e: Error) => {
          if (!alive) return;
          setError(`Cannot reach the API: ${e.message}. Retrying…`);
          timer = setTimeout(load, POLL_MS); // keep trying: the API may be restarting
        });
    load();
    return () => {
      alive = false;
      clearTimeout(timer);
    };
  }, [id]);

  // timeupdate fires a few times a second; follow the audio every frame while it plays
  useEffect(() => {
    if (!playing) return;
    let raf = requestAnimationFrame(function tick() {
      if (audio.current) setNow(audio.current.currentTime);
      raf = requestAnimationFrame(tick);
    });
    return () => cancelAnimationFrame(raf);
  }, [playing]);

  const seek = useCallback((t: number) => {
    if (!audio.current) return;
    audio.current.currentTime = t;
    setNow(t);
    audio.current.play().catch(() => setError("The audio could not be played."));
  }, []);

  if (!call)
    return <p className={error ? "text-bad" : "text-ink-soft"}>{error ?? "Loading…"}</p>;

  const record = call.record;
  const speakers = record ? speakerOrder(record.segments) : [];

  function toggle() {
    const a = audio.current;
    if (!a) return;
    if (a.paused) a.play().catch(() => setError("The audio could not be played."));
    else a.pause();
  }

  // the custom player drives it; native controls only while there is no player yet (D-60l)
  const audioEl = (
      <audio
        ref={audio}
        controls={!record}
        className={record ? "hidden" : "h-9 w-full"}
        src={audioUrl(call.id)}
        onTimeUpdate={(e) => setNow(e.currentTarget.currentTime)}
        onPlay={() => setPlaying(true)}
        onPause={() => setPlaying(false)}
        onEnded={() => setPlaying(false)}
        onLoadedMetadata={(e) => {
          if (start) e.currentTarget.currentTime = start;
        }}
        preload="metadata"
      />
  );

  return (
    <section className="space-y-6">
      <div>
        <div className="text-sm text-stone">
          <a href="#/calls" className="hover:text-ink">
            Calls
          </a>{" "}
          / <span className="font-mono text-xs">{call.id.slice(0, 8)}</span>
        </div>
        <div className="mt-1 flex flex-wrap items-end justify-between gap-4">
          <div className="min-w-0">
            <h1 className="text-[28px] font-medium tracking-[-0.02em] break-words">
              {call.filename}
            </h1>
            <div className="mt-1 flex flex-wrap gap-x-4 gap-y-1 text-[13px] text-ink-soft">
              {record && (
                <span>
                  Duration <Mono>{time(record.duration_s)}</Mono>
                </span>
              )}
              {record && (
                <span>
                  Speakers <Mono>{speakers.length}</Mono>
                </span>
              )}
              <span>
                Uploaded <Mono>{new Date(call.created_at).toLocaleString()}</Mono>
              </span>
            </div>
          </div>
          <StatusBadge status={call.status} />
        </div>
      </div>

      {error && <p className="text-sm text-bad">{error}</p>}
      {call.error && (
        <p className="card border-bad/40 text-sm text-bad">
          {call.status === "failed" ? "Failed: " : `Attempt ${call.attempts} failed, retrying: `}
          {call.error}
        </p>
      )}
      {!record && audioEl}
      {(call.status === "queued" || call.status === "processing") && (
        <div className="card flex items-center gap-3 text-ink-soft">
          <StatusBadge status={call.status} />
          {call.status === "queued" ? "Waiting for the worker…" : "Processing…"} This page
          updates by itself.
        </div>
      )}

      {record && (
        <div className="grid min-w-0 gap-5">
          {record.summary && <SummaryCard summary={record.summary} />}
          <CallPlayer
              call={call}
              record={record}
              speakers={speakers}
              now={now}
              playing={playing}
              toggle={toggle}
              seek={seek}
              view={view}
              setView={setView}
            audioEl={audioEl}
          />
        </div>
      )}
    </section>
  );
}

const Mono = ({ children }: { children: React.ReactNode }) => (
  <b className="font-mono text-xs font-medium text-ink tabular-nums">{children}</b>
);

/** The call's summary card (D-33b), closed to one line: outcome and reason. */
function SummaryCard({ summary }: { summary: Summary }) {
  return (
    <details className="card group">
      <summary className="flex cursor-pointer list-none items-baseline gap-3 select-none">
        <span
          aria-hidden
          className="inline-block shrink-0 text-stone transition-transform group-open:rotate-90"
        >
          ›
        </span>
        <span className="inline-flex shrink-0 items-center gap-1.5 font-mono text-xs tracking-wider uppercase">
          <i className={`size-2 rounded-full ${OUTCOME_DOT[summary.outcome]}`} />
          {summary.outcome}
        </span>
        <span className="min-w-0 text-[14.5px] group-open:font-medium">{summary.reason}</span>
        <span className="label ml-auto hidden shrink-0 sm:inline group-open:hidden">Summary</span>
      </summary>
      <dl className="mt-3.5 grid gap-x-6 gap-y-3.5 pl-6 sm:grid-cols-2">
        <div>
          <dt className="label mb-0.5">Actions</dt>
          <dd className="text-[14.5px] leading-normal">{summary.actions}</dd>
        </div>
        <div>
          <dt className="label mb-0.5">Follow-up</dt>
          <dd className="text-[14.5px] leading-normal">{summary.follow_up || "Nothing follows."}</dd>
        </div>
      </dl>
    </details>
  );
}

/** The transcript player (D-60k): waveform, then one row per turn with words lit as they
 * are said. It drives a hidden audio element (D-60l). */
function CallPlayer({
  call,
  record,
  speakers,
  now,
  playing,
  toggle,
  seek,
  view,
  setView,
  audioEl,
}: {
  call: Call;
  record: CallRecord;
  speakers: string[];
  now: number;
  playing: boolean;
  toggle: () => void;
  seek: (t: number) => void;
  view: View;
  setView: (v: View) => void;
  audioEl: React.ReactNode;
}) {
  const lines = useMemo(() => callLines(record.segments, speakers), [record, speakers]);
  const current = playingLine(lines, now);
  const box = useFollow(current);
  const peaks = usePeaks(audioUrl(call.id), BARS);
  const bars = useMemo(() => {
    const total = Math.max(record.duration_s, 1e-9);
    return Array.from({ length: BARS }, (_, i): Bar => {
      const t = ((i + 0.5) / BARS) * total;
      const seg = record.segments.find((s) => t >= s.start && t <= s.end);
      const h = peaks ? 6 + 94 * peaks[i] : seg ? 30 : 6; // flat until the audio is read
      return { t, speaker: seg ? speakers.indexOf(seg.speaker) : -1, h };
    });
  }, [peaks, record, speakers]);
  const views: View[] = record.segments.some((s) => s.text_base !== null)
    ? ["transcript", "compare", "details"]
    : ["transcript", "details"];
  const announce = usePlaybackAnnouncement(playing, now);
  const at = lines[current];
  return (
    <section className="screen min-w-0 rounded-[22px] border border-rule p-5" aria-label="Player">
      <div className="flex flex-wrap items-center justify-between gap-3">
        <div className="flex items-center gap-3">
          <PlayButton playing={playing} onClick={toggle} />
          <div>
            <div className="label">
              {speakers.length} speaker{speakers.length === 1 ? "" : "s"}
            </div>
            <div className="font-mono text-xs text-ink-soft tabular-nums">
              {time(now)} / {time(record.duration_s)}
            </div>
          </div>
        </div>
        <div className="flex flex-wrap items-center gap-3 font-mono text-xs">
          {speakers.map((spk, i) => (
            <span key={spk} style={{ color: speakerColor(i) }}>
              <i
                aria-hidden
                className="mr-1.5 inline-block size-2 rounded-full align-[1px]"
                style={{ background: speakerColor(i) }}
              />
              {spk} {record.segments.find((s) => s.speaker === spk)?.role}
            </span>
          ))}
        </div>
      </div>
      <p className="sr-only" aria-live="polite">
        {announce}
      </p>
      <Waveform
        bars={bars}
        t={now}
        total={record.duration_s}
        seek={seek}
        speakerAt={at && `${at.name} ${at.role}`}
      />
      <div className="mb-3 flex gap-1 font-mono text-xs" role="group" aria-label="View">
        {views.map((v) => (
          <button
            key={v}
            type="button"
            aria-pressed={view === v}
            onClick={() => setView(v)}
            className={`rounded-md px-2.5 py-1 capitalize ${
              view === v ? "bg-ink text-bg" : "text-ink-soft hover:bg-raised hover:text-ink"
            }`}
          >
            {v}
          </button>
        ))}
      </div>
      {view === "compare" ? (
        <Compare record={record} seek={seek} />
      ) : view === "details" ? (
        <Details record={record} speakers={speakers} />
      ) : (
        <>
          <div ref={box} className="relative grid max-h-[60vh] gap-1 overflow-y-auto pr-1">
            {lines.map((line, i) => (
              <Row key={i} line={line} t={rowTime(line, now)} now={i === current} seek={seek} />
            ))}
          </div>
          <p className="label mt-3">
            Click a word or a speaker to jump there · word timing is estimated · intent labels come from a voice-assistant dataset, not call-center data
          </p>
        </>
      )}
      {audioEl}
    </section>
  );
}

const BARS = 140;

/** Talk time, sentiment, entities and model versions: the Details tab. */
function Details({ record, speakers }: { record: CallRecord; speakers: string[] }) {
  const talk = speakers.map((spk) =>
    record.segments.filter((s) => s.speaker === spk).reduce((a, s) => a + s.end - s.start, 0),
  );
  const talkTotal = talk.reduce((a, b) => a + b, 0) || 1;
  const entities = [
    ...new Map(
      record.segments.flatMap((s) => s.entities).map((e) => [`${e.type}\u0000${e.value}`, e]),
    ).values(),
  ];
  const versions: [string, string][] = [
    ["asr", record.segments[0]?.asr_model_version],
    ["speakers", record.meta.diarization_model_version],
    ...Object.entries(record.meta.nlp_model_versions),
  ].filter((v): v is [string, string] => !!v[1]);
  return (
    <div className="grid min-w-0 items-start gap-4 sm:grid-cols-2">
      <div className="card">
        <h2 className="label mb-3">Talk time</h2>
        <div className="mb-2.5 flex h-2 overflow-hidden rounded">
          {talk.map((t, i) => (
            <b key={i} style={{ width: `${(100 * t) / talkTotal}%`, background: speakerColor(i) }} />
          ))}
        </div>
        <div className="grid gap-1.5 text-sm">
          {speakers.map((spk, i) => (
            <div key={spk} className="flex justify-between">
              <span style={{ color: speakerColor(i) }}>
                {spk} · {record.segments.find((s) => s.speaker === spk)?.role}
              </span>
              <span className="font-mono text-xs tabular-nums">
                {Math.round((100 * talk[i]) / talkTotal)}%
              </span>
            </div>
          ))}
        </div>
      </div>
      <div className="card">
        <h2 className="label mb-3">Sentiment through the call</h2>
        <SentimentLine record={record} speakers={speakers} />
      </div>
      <div className="card">
        <h2 className="label mb-3">Details found</h2>
        {entities.length === 0 ? (
          <p className="text-sm text-ink-soft">No entities in this call.</p>
        ) : (
          <dl className="grid gap-2 text-sm">
            {entities.map((e) => (
              <div key={`${e.type}\u0000${e.value}`} className="flex items-baseline justify-between gap-3">
                <dt className="label">{label(e.type)}</dt>
                <dd lang="ar" dir="rtl" className="min-w-0 break-words">
                  {e.value}
                </dd>
              </div>
            ))}
          </dl>
        )}
      </div>
      <details className="card group">
        <summary className="label cursor-pointer list-none select-none hover:text-ink">
          <span className="mr-1.5 inline-block transition-transform group-open:rotate-90">›</span>
          Technical details
        </summary>
        <p className="mt-3 mb-2 text-sm text-ink-soft">
          Processing time per stage, and the model versions that produced this call.
        </p>
        <p className="mb-3 font-mono text-[13px] text-ink-soft">
          {Object.entries(record.meta.processing_ms_by_stage)
            .sort(([a], [b]) => STAGES.indexOf(a) - STAGES.indexOf(b))
            .map(([stage, ms]) => `${stage} ${(ms / 1000).toFixed(1)} s`)
            .join(" · ")}
        </p>
        <dl className="grid gap-2 font-mono text-[13px] leading-snug">
          {versions.map(([k, v]) => (
            <div key={k} className="min-w-0">
              <dt className="text-stone">{k}</dt>
              <dd className="break-all text-ink-soft" title={v}>
                {shortVersion(v)}
              </dd>
            </div>
          ))}
        </dl>
      </details>
    </div>
  );
}

/** Each turn's sentiment over time, one line per speaker in its colour (later speakers
 * dashed, so the lines differ without colour too). Up = positive, middle = neutral. */
function SentimentLine({ record, speakers }: { record: CallRecord; speakers: string[] }) {
  const W = 260;
  const H = 76;
  const left = 22;
  const pad = 8;
  const total = Math.max(record.duration_s, 1e-9);
  const y = (s: string | null) =>
    H / 2 - (s === "positive" ? 1 : s === "negative" ? -1 : 0) * (H / 2 - pad);
  const series = speakers.map((spk) =>
    record.segments
      .filter((s) => s.speaker === spk)
      .map((s) => ({ x: left + (((s.start + s.end) / 2) / total) * (W - left - pad), y: y(s.sentiment) })),
  );
  if (record.segments.length === 0) return <p className="text-sm text-ink-soft">No turns.</p>;
  return (
    <>
      <svg
        viewBox={`0 0 ${W} ${H}`}
        className="block h-[76px] w-full"
        role="img"
        aria-label={`Sentiment of each turn over the call, per speaker: ${speakers
          .map(
            (spk) =>
              `${spk} ${record.segments.filter((s) => s.speaker === spk && s.sentiment === "positive").length} positive, ${record.segments.filter((s) => s.speaker === spk && s.sentiment === "negative").length} negative`,
          )
          .join("; ")}`}
      >
        {(["positive", null, "negative"] as const).map((s) => (
          <g key={String(s)}>
            <line x1={left} x2={W} y1={y(s)} y2={y(s)} stroke="var(--rule)" strokeDasharray="3 4" />
            <text x={0} y={y(s) + 3.5} fontSize={10} fill="var(--stone)">
              {s === "positive" ? "▲" : s === "negative" ? "▼" : "–"}
            </text>
          </g>
        ))}
        {series.map((pts, i) =>
          pts.length === 0 ? null : (
            <g key={i}>
              <path
                d={pts.map((p, j) => `${j ? "L" : "M"}${p.x.toFixed(1)} ${p.y.toFixed(1)}`).join(" ")}
                fill="none"
                stroke={speakerColor(i)}
                strokeWidth={2}
                strokeDasharray={i ? "5 3" : undefined}
                vectorEffect="non-scaling-stroke"
              />
              {pts.map((p, j) => (
                <circle key={j} cx={p.x} cy={p.y} r={2.8} fill={speakerColor(i)} />
              ))}
            </g>
          ),
        )}
      </svg>
      <div className="mt-1.5 flex flex-wrap justify-between gap-x-3 text-[11px] text-stone">
        <span>Start to end · ▲ positive · – neutral · ▼ negative</span>
        <span className="flex gap-3">
          {speakers.map((spk, i) => (
            <span key={spk} className="inline-flex items-center gap-1" style={{ color: speakerColor(i) }}>
              <svg width="16" height="4" aria-hidden>
                <line x1="0" x2="16" y1="2" y2="2" stroke="currentColor" strokeWidth="2" strokeDasharray={i ? "5 3" : undefined} />
              </svg>
              {spk}
            </span>
          ))}
        </span>
      </div>
    </>
  );
}
