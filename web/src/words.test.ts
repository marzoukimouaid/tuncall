import { describe, expect, it } from "vitest";
import type { Segment } from "./api";
import { callLines } from "./words";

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

describe("callLines", () => {
  it("keeps one line per turn with the speaker's index, skipping empty turns", () => {
    const lines = callLines([seg("أهلا"), seg("  "), seg("باهي", { speaker: "S2" })], ["S1", "S2"]);
    expect(lines.map((l) => [l.name, l.speaker])).toEqual([
      ["S1", 0],
      ["S2", 1],
    ]);
  });

  it("shares the turn's time over its words by length, back to back", () => {
    const [line] = callLines([seg("aaa b", { start: 0, end: 8 })], ["S1"]);
    expect(line.words.map((w) => [w.start, w.end])).toEqual([
      [0, 6],
      [6, 8],
    ]);
  });

  it("marks entity words, ignoring punctuation, and tags each type once", () => {
    const [line] = callLines(
      [
        seg("عندي 20 دينار، و 20 دينار.", {
          entities: [
            { type: "amount", value: "20 دينار" },
            { type: "offer", value: "غير موجود" },
          ],
        }),
      ],
      ["S1"],
    );
    expect(line.words.map((w) => w.entity)).toEqual([null, "amount", "amount", null, null, null]);
    // a value that is not in the text is shown in its tag instead
    expect(line.tags).toEqual(["amount", "Offer: غير موجود"]);
  });
});
