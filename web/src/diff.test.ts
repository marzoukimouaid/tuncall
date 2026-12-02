import { describe, expect, it } from "vitest";
import { collapse, normalize, shorten, wordDiff } from "./diff";

const marks = (words: { word: string; same: boolean; times: number }[]) =>
  words
    .map((w) => `${w.same ? w.word : `[${w.word}]`}${w.times > 1 ? `×${w.times}` : ""}`)
    .join(" ");

describe("wordDiff", () => {
  it("marks nothing when the texts match", () => {
    const { a, b, changes } = wordDiff("عسلامة لاباس", "عسلامة  لاباس");
    expect(marks(a)).toBe("عسلامة لاباس");
    expect(marks(b)).toBe("عسلامة لاباس");
    expect(changes).toBe(0);
  });

  it("marks the words outside the longest common subsequence on each side", () => {
    const { a, b, changes } = wordDiff("x نحب نبدل y الفورفي", "نحب نبدل الفورفي متاعي");
    expect(marks(a)).toBe("[x] نحب نبدل [y] الفورفي");
    expect(marks(b)).toBe("نحب نبدل الفورفي [متاعي]");
    expect(changes).toBe(2);
  });

  it("ignores spelling variants the scorer ignores", () => {
    expect(wordDiff("إمرأة، مدرسة", "امراه مدرسه").changes).toBe(0);
    expect(normalize("أَهْلاً")).toBe("اهلا");
    expect(wordDiff("واش ؟", "واش؟").changes).toBe(0);
  });

  it("collapses a decoding loop into one marked token", () => {
    const { a, changes } = wordDiff("باهي و و و و و", "باهي");
    expect(marks(a)).toBe("باهي [و]×5");
    expect(changes).toBe(1);
  });

  it("counts a substitution once", () => {
    expect(wordDiff("عسلامة خمس", "عسلامة خمسة دينار").changes).toBe(2);
    expect(wordDiff("x y", "a b").changes).toBe(2);
  });

  it("handles an empty side", () => {
    const { a, b } = wordDiff("", "باهي");
    expect(a).toEqual([]);
    expect(marks(b)).toBe("[باهي]");
  });
});

describe("collapse", () => {
  it("collapses phrases said three or more times, keeps doubled words", () => {
    expect(collapse("لا لا باهي".split(" "))).toEqual([
      { word: "لا", times: 1 },
      { word: "لا", times: 1 },
      { word: "باهي", times: 1 },
    ]);
    expect(collapse("x شكرا برشا شكرا برشا شكرا برشا y".split(" "))).toEqual([
      { word: "x", times: 1 },
      { word: "شكرا برشا", times: 3 },
      { word: "y", times: 1 },
    ]);
  });
});

describe("shorten", () => {
  it("cuts a loop inside one word, leaves normal words alone", () => {
    expect(shorten("ب" + "يّ".repeat(200))).toEqual({ text: "بيّيّيّ…", cut: true });
    expect(shorten("ه".repeat(12))).toEqual({ text: "ههه…", cut: true });
    expect(shorten("هههههه").cut).toBe(false); // a laugh, not a loop
    expect(shorten("الفاتورة")).toEqual({ text: "الفاتورة", cut: false });
    expect(shorten("لالا")).toEqual({ text: "لالا", cut: false });
  });
});
