import type { Segment } from "./api";
import { label } from "./labels";
import type { PlayerLine } from "./Player";

// D-60k: real calls have turn times but no word times (D-23a), so each turn's time is
// shared out over its words by length. An estimate: on uneven speech the highlight can run
// a little ahead of or behind the voice.

// Punctuation ignored when matching an entity value against the words of a turn.
const PUNCT = /[.,،؛;:!?؟…"'«»()]/g;
const bare = (w: string) => w.replace(PUNCT, "");

/** One player line per turn, in the call's order; empty turns are skipped. */
export function callLines(segments: Segment[], speakers: string[]): PlayerLine[] {
  return segments.flatMap((seg) => {
    const ws = seg.text_raw.split(/\s+/).filter(Boolean);
    if (ws.length === 0) return [];
    const total = ws.reduce((a, w) => a + w.length, 0);
    let at = seg.start;
    const words = ws.map((w, i) => {
      const start = at;
      at = i === ws.length - 1 ? seg.end : at + ((seg.end - seg.start) * w.length) / total;
      return { w, start, end: at, entity: null as string | null };
    });
    const tags: string[] = [];
    for (const e of seg.entities) {
      const at = find(ws, e.value);
      if (at < 0) {
        tags.push(`${label(e.type)}: ${e.value}`); // value not in the text: show it in the tag
        continue;
      }
      for (let i = at; i < at + e.value.split(/\s+/).length; i++) words[i].entity ??= e.type;
      if (!tags.includes(e.type)) tags.push(e.type);
    }
    return [
      {
        speaker: speakers.indexOf(seg.speaker),
        name: seg.speaker,
        role: seg.role,
        intent: seg.intent,
        sentiment: seg.sentiment,
        tags,
        words,
        start: seg.start,
        end: seg.end,
      },
    ];
  });
}

/** Index of the first word where the value's words appear in a row, or -1. */
function find(words: string[], value: string): number {
  const v = value.split(/\s+/).filter(Boolean).map(bare);
  if (v.length === 0) return -1;
  const w = words.map(bare);
  return w.findIndex((_, i) => v.every((x, j) => w[i + j] === x));
}
