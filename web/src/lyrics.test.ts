import { describe, expect, it } from "vitest";
import type { Segment } from "./api";
import { currentLine, lyricLines } from "./lyrics";

const seg = (text: string, extra: Partial<Segment> = {}): Segment => ({
  start: 10,
  end: 20,
  speaker: "S1",
  role: "agent",
  text_raw: text,
  text_normalized: text,
  asr_model_version: "m",
  intent: null,
  entities: [],
  sentiment: null,
  text_base: null,
  ...extra,
});

const words = (n: number) => Array.from({ length: n }, (_, i) => `w${i}`).join(" ");

describe("lyricLines", () => {
  it("keeps a short turn as one line with the turn's times", () => {
    const [line, ...rest] = lyricLines([seg("أهلا بيك")]);
    expect(rest).toEqual([]);
    expect(line).toMatchObject({ start: 10, end: 20, text: "أهلا بيك", speaker: "S1", turn: 0 });
  });

  it("cuts at sentence ends, Arabic question mark included, not at commas", () => {
    const texts = lyricLines([seg("شنوة المشكل؟ الكونكسيون مقصوصة، من البارح. باهي")]).map(
      (l) => l.text,
    );
    expect(texts).toEqual(["شنوة المشكل؟", "الكونكسيون مقصوصة، من البارح.", "باهي"]);
  });

  it("splits long text into even lines of at most 8 words", () => {
    const counts = lyricLines([seg(words(20))]).map((l) => l.text.split(" ").length);
    expect(counts).toEqual([7, 7, 6]);
  });

  it("spreads the turn's time by length, contiguous and ending on time", () => {
    const lines = lyricLines([seg("aaaaaaa. bbb", { start: 0, end: 10 })]);
    // "aaaaaaa." has 8 characters, "bbb" has 3 (spaces are not counted)
    expect(lines[0].start).toBe(0);
    expect(lines[0].end).toBeCloseTo((10 * 8) / 11);
    expect(lines[1].start).toBe(lines[0].end);
    expect(lines[1].end).toBe(10);
  });

  it("puts the intent on the first line and each entity on the line that mentions it", () => {
    const lines = lyricLines([
      seg("نحب نبدل الفورفي. عندي 20 دينار.", {
        intent: "change_plan",
        entities: [
          { type: "amount", value: "20 دينار" },
          { type: "offer", value: "غير موجود" },
        ],
        sentiment: "negative",
      }),
    ]);
    expect(lines.map((l) => l.intent)).toEqual(["change_plan", null]);
    expect(lines[0].entities).toEqual([{ type: "offer", value: "غير موجود" }]);
    expect(lines[1].entities).toEqual([{ type: "amount", value: "20 دينار" }]);
    expect(lines.map((l) => l.sentiment)).toEqual(["negative", "negative"]);
  });

  it("skips empty turns and numbers lines by turn", () => {
    const lines = lyricLines([seg("أ"), seg("  "), seg("ب", { speaker: "S2" })]);
    expect(lines.map((l) => [l.turn, l.speaker])).toEqual([
      [0, "S1"],
      [2, "S2"],
    ]);
  });
});

describe("currentLine", () => {
  const lines = lyricLines([seg("a. b", { start: 0, end: 4 }), seg("c", { start: 6, end: 8 })]);

  it("is the last line that has started, -1 before the first", () => {
    expect(currentLine(lines, -1)).toBe(-1);
    expect(currentLine(lines, 0)).toBe(0);
    expect(currentLine(lines, 3)).toBe(1);
    expect(currentLine(lines, 5)).toBe(1); // in a gap, the last line stays
    expect(currentLine(lines, 100)).toBe(2);
  });
});
