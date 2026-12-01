import { describe, expect, it } from "vitest";
import { wordDiff } from "./diff";

const marks = (words: { word: string; same: boolean }[]) =>
  words.map((w) => (w.same ? w.word : `[${w.word}]`)).join(" ");

describe("wordDiff", () => {
  it("marks nothing when the texts match", () => {
    const { a, b } = wordDiff("عسلامة لاباس", "عسلامة  لاباس");
    expect(marks(a)).toBe("عسلامة لاباس");
    expect(marks(b)).toBe("عسلامة لاباس");
  });

  it("marks the words outside the longest common subsequence on each side", () => {
    const { a, b } = wordDiff("x نحب نبدل y الفورفي", "نحب نبدل الفورفي متاعي");
    expect(marks(a)).toBe("[x] نحب نبدل [y] الفورفي");
    expect(marks(b)).toBe("نحب نبدل الفورفي [متاعي]");
  });

  it("handles an empty side", () => {
    const { a, b } = wordDiff("", "باهي");
    expect(a).toEqual([]);
    expect(marks(b)).toBe("[باهي]");
  });
});
