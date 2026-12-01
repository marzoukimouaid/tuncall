import type { Entity, Segment } from "./api";

// D-60d: lyric lines from turns. No word timings exist (D-23a), so a turn is cut at sentence
// ends, then into even lines of at most MAX_WORDS, and its time is shared out by
// line length in characters.
const MAX_WORDS = 8;

export interface Line {
  start: number;
  end: number;
  text: string;
  speaker: string;
  role: Segment["role"];
  sentiment: Segment["sentiment"];
  intent: string | null; // first line of the turn only
  entities: Entity[]; // on the line that mentions the value, else the first line
  turn: number; // index into record.segments
}

// Sentence ends only: commas would make one-word lines.
const SENTENCE_END = /(?<=[.!?…؟])\s+/;

function split(text: string): string[] {
  return text
    .split(SENTENCE_END)
    .flatMap((part) => {
      const words = part.split(/\s+/).filter(Boolean);
      const n = Math.ceil(words.length / MAX_WORDS);
      const size = Math.ceil(words.length / n);
      return Array.from({ length: n }, (_, i) => words.slice(i * size, (i + 1) * size).join(" "));
    })
    .filter(Boolean);
}

export function lyricLines(segments: Segment[]): Line[] {
  return segments.flatMap((seg, turn) => {
    const texts = split(seg.text_raw);
    const weights = texts.map((t) => t.replace(/\s/g, "").length);
    const total = weights.reduce((a, b) => a + b, 0);
    const span = seg.end - seg.start;
    let at = seg.start;
    const lines: Line[] = texts.map((text, i) => {
      const start = at;
      at = i === texts.length - 1 ? seg.end : at + (span * weights[i]) / total;
      return {
        start,
        end: at,
        text,
        speaker: seg.speaker,
        role: seg.role,
        sentiment: seg.sentiment,
        intent: i === 0 ? seg.intent : null,
        entities: [],
        turn,
      };
    });
    for (const e of seg.entities) {
      (lines.find((l) => e.value && l.text.includes(e.value)) ?? lines[0])?.entities.push(e);
    }
    return lines;
  });
}

/** Index of the last line that has started by time t (lines are in time order), or -1. */
export function currentLine(lines: Line[], t: number): number {
  let i = -1;
  while (i + 1 < lines.length && lines[i + 1].start <= t) i++;
  return i;
}
