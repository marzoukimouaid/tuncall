import { expect, test } from "vitest";
import { DEMO, DEMO_TOTAL } from "./demo";

test("demo words are back to back in time and lines do not overlap", () => {
  for (const [i, line] of DEMO.entries()) {
    line.words.forEach((w, j) => {
      expect(w.end).toBeGreaterThan(w.start);
      if (j > 0) expect(w.start).toBeCloseTo(line.words[j - 1].end);
    });
    if (i > 0) expect(line.start).toBeGreaterThan(DEMO[i - 1].end);
  }
  expect(DEMO_TOTAL).toBeGreaterThan(DEMO[DEMO.length - 1].end);
});

test("entity spans cover the intended words", () => {
  const ents = DEMO.flatMap((l) => l.words.filter((w) => w.entity).map((w) => [w.entity, w.w]));
  expect(ents).toEqual([
    ["date", "البارح"],
    ["personal_info", "ثلاثة"],
    ["personal_info", "سبعة"],
    ["personal_info", "واحد"],
    ["personal_info", "ثمانية."],
    ["time", "اليوم"],
    ["time", "قبل"],
    ["time", "الستة"],
    ["time", "متاع"],
    ["time", "العشية."],
  ]);
});
