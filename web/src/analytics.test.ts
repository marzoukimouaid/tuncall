import { describe, expect, it } from "vitest";
import { byRole, countsCsv, percents } from "./analytics";

describe("byRole", () => {
  it("groups counts per role, agent then customer, keeping the API's order", () => {
    const groups = byRole([
      { role: "customer", label: "query", n: 3 },
      { role: "agent", label: "greet", n: 2 },
      { role: "customer", label: null, n: 1 },
    ]);
    expect(groups).toEqual([
      { role: "agent", total: 2, bars: [{ label: "greet", n: 2 }] },
      {
        role: "customer",
        total: 4,
        bars: [
          { label: "query", n: 3 },
          { label: null, n: 1 },
        ],
      },
    ]);
  });

  it("puts unknown roles last and is empty without counts", () => {
    expect(byRole([]).map((g) => g.role)).toEqual([]);
    const roles = byRole([
      { role: "unknown", label: "x", n: 1 },
      { role: "agent", label: "x", n: 1 },
    ]).map((g) => g.role);
    expect(roles).toEqual(["agent", "unknown"]);
  });
});

describe("percents", () => {
  it("adds up to 100 where separate rounding gives 101", () => {
    expect([1, 1, 1].map((n) => Math.round((100 * n) / 3))).toEqual([33, 33, 33]);
    expect(percents([1, 1, 1])).toEqual([34, 33, 33]);
    expect(percents([5, 5, 5, 3]).reduce((a, b) => a + b)).toBe(100);
    expect(percents([0, 0])).toEqual([0, 0]);
  });
});

describe("countsCsv", () => {
  it("writes one row per bar and quotes cells that need it", () => {
    const csv = countsCsv({
      calls: 1,
      outcome: [{ label: "resolved", n: 1 }],
      intent: [{ role: "agent", label: "a,b", n: 2 }],
      sentiment: [{ role: "customer", label: null, n: 3 }],
    });
    expect(csv).toBe(
      '﻿measure,unit,role,label,n\r\noutcome,call,,resolved,1\r\nintent,turn,agent,"a,b",2\r\nsentiment,turn,customer,,3\r\n',
    );
  });
});
