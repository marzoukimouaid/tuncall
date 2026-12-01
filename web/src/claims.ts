// D-60j: landing-page numbers that have no JSON export yet. They are copied from the README
// blocks the benchmark scripts write; claims.test.ts fails when the README changes.
export const DIARIZATION = {
  // README phase4, telephone table, turbo-lora-r32, known speakers
  // (scripts/benchmark_pipeline.py --set test)
  der: "20.3",
  calls: 36,
};
export const INTENT = {
  // README phase5, qwen3-4b-lora on ASR transcripts (scripts/benchmark_nlp.py --set test)
  accuracy: "83.9",
  ciLow: "81.4",
  ciHigh: "86.1",
  utterances: 893,
};
