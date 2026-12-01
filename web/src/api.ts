// Mirrors tuncall.record.CallRecord and tuncall.serve.db.Call (D-55a, D-55c).

export type Status = "queued" | "processing" | "done" | "failed";

export interface Entity {
  type: string;
  value: string;
}

export interface Segment {
  start: number;
  end: number;
  speaker: string;
  role: "agent" | "customer" | "unknown";
  text_raw: string;
  text_normalized: string;
  asr_model_version: string;
  intent: string | null;
  entities: Entity[];
  sentiment: "positive" | "negative" | null;
  text_base: string | null; // D-60f: the same turn from base Whisper, when asked for
}

// D-33b: the call's summary card (Phase 7); older records have none
export interface Summary {
  reason: string;
  actions: string;
  outcome: "resolved" | "unresolved" | "escalated";
  follow_up: string;
}

export interface CallRecord {
  call_id: string;
  source: string;
  duration_s: number;
  sample_rate: number;
  channels: number;
  segments: Segment[];
  meta: {
    pipeline_version: string;
    diarization_model_version: string;
    processing_ms_by_stage: Record<string, number>;
    nlp_model_versions: Record<string, string>;
    base_asr_model_version: string | null;
  };
  summary?: Summary | null;
}

export interface Call {
  id: string;
  filename: string;
  status: Status;
  attempts: number;
  num_speakers: number | null;
  compare_base: boolean;
  error: string | null;
  created_at: string;
  claimed_at: string | null;
  finished_at: string | null;
  record: CallRecord | null;
  // list only (GET /calls leaves the record out)
  duration_s?: number | null;
  outcome?: Summary["outcome"] | null;
  reason?: string | null;
  excerpt?: string | null; // D-60n: the first turn's text, cut short
  turns?: Turn[] | null; // D-60n: the segments without their text
}

export type Turn = Pick<Segment, "speaker" | "role" | "start" | "end" | "intent" | "sentiment">;

async function json<T>(res: Response): Promise<T> {
  if (!res.ok) {
    const body = await res.json().catch(() => null);
    const detail = body?.detail;
    throw new Error(typeof detail === "string" ? detail : `HTTP ${res.status}`);
  }
  return res.json() as Promise<T>;
}

// D-60m: the public site is read-only (sample calls, no uploads or deletes)
export const getReadOnly = () =>
  fetch("/config")
    .then((r) => json<{ read_only: boolean }>(r))
    .then((c) => c.read_only);

export const listCalls = () => fetch("/calls").then((r) => json<Call[]>(r));

export const getCall = (id: string) => fetch(`/calls/${id}`).then((r) => json<Call>(r));

export const audioUrl = (id: string) => `/calls/${id}/audio`;

export async function uploadCall(
  file: File,
  numSpeakers: number,
  compareBase: boolean,
): Promise<string> {
  const form = new FormData();
  form.append("file", file);
  form.append("num_speakers", String(numSpeakers));
  form.append("compare_base", String(compareBase));
  const res = await fetch("/calls", { method: "POST", body: form });
  return (await json<{ call_id: string }>(res)).call_id;
}

export async function deleteCall(id: string): Promise<void> {
  const res = await fetch(`/calls/${id}`, { method: "DELETE" });
  if (!res.ok && res.status !== 404) throw new Error(`HTTP ${res.status}`);
}

// D-60c: test-set scores written by the ASR benchmark (web/public, served next to the app).
export interface Scores {
  wer: number;
  wer_ci_low: number;
  wer_ci_high: number;
  cer: number;
  cer_ci_low: number;
  cer_ci_high: number;
}

export interface Benchmark {
  reproduce: string;
  models: Record<string, string>; // name -> version as the pipeline records it
  test_sets: Record<string, { utterances: number; scores: Record<string, Scores> }>;
}

export const getBenchmark = () => fetch("asr-benchmark.json").then((r) => json<Benchmark>(r));

// D-60h: turn counts per speaker role across done calls
export interface Count {
  role: Segment["role"];
  label: string | null;
  n: number;
}

export interface Analytics {
  calls: number;
  intent: Count[];
  sentiment: Count[];
  outcome: { label: Summary["outcome"] | null; n: number }[]; // per call; null: no summary
}

export const getAnalytics = () => fetch("/analytics").then((r) => json<Analytics>(r));
