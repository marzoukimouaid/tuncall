import { describe, expect, it } from "vitest";
import type { Call } from "./api";
import { applyFilters, filtersQuery, matchingTurns, parseFilters, toCsv } from "./filters";

const call = (over: Partial<Call>): Call => ({
  id: "00000000-0000-0000-0000-000000000000",
  filename: "a.wav",
  status: "done",
  attempts: 1,
  num_speakers: 2,
  compare_base: false,
  error: null,
  created_at: "2026-11-29T10:00:00Z",
  claimed_at: null,
  finished_at: null,
  record: null,
  ...over,
});

const turn = (role: "agent" | "customer", intent: string | null, sentiment: "positive" | "negative" | null = null) => ({
  speaker: role === "agent" ? "S1" : "S2", role, start: 0, end: 1, intent, sentiment,
});

describe("filters", () => {
  it("round-trips through the URL and drops defaults", () => {
    const f = parseFilters("intent=query&role=customer&sort=duration&order=asc");
    expect(f).toMatchObject({ intent: "query", role: "customer", sort: "duration", desc: false });
    expect(filtersQuery(f)).toBe("role=customer&intent=query&sort=duration&order=asc");
    expect(filtersQuery(parseFilters("sort=bogus&status=foo"))).toBe("");
  });

  it("matches turn filters on one turn, not across turns", () => {
    const c = call({ turns: [turn("agent", "query"), turn("customer", "greet", "negative")] });
    expect(matchingTurns(c, parseFilters("role=customer&intent=query"))).toEqual([]);
    expect(matchingTurns(c, parseFilters("role=customer&sentiment=negative"))).toHaveLength(1);
    expect(matchingTurns(c, parseFilters("role=agent&sentiment=none"))).toHaveLength(1);
  });

  it("searches Arabic text ignoring spelling variants, and sorts", () => {
    const a = call({ id: "a", filename: "b.wav", excerpt: "عسلامة", duration_s: 5 });
    const b = call({ id: "b", filename: "a.wav", excerpt: "باهي", duration_s: 9 });
    expect(applyFilters([a, b], parseFilters("q=عسلامه")).map((c) => c.id)).toEqual(["a"]);
    expect(applyFilters([a, b], parseFilters("sort=duration")).map((c) => c.id)).toEqual(["b", "a"]);
    expect(applyFilters([a, b], parseFilters("sort=name&order=asc")).map((c) => c.id)).toEqual(["b", "a"]);
  });

  it("filters done calls without a summary", () => {
    const calls = [call({ id: "x", outcome: "resolved" }), call({ id: "y" }), call({ id: "z", status: "queued" })];
    expect(applyFilters(calls, parseFilters("outcome=none")).map((c) => c.id)).toEqual(["y"]);
  });
});

describe("toCsv", () => {
  it("quotes, escapes and defuses formulas", () => {
    const csv = toCsv([call({ filename: '=cmd,"x"', reason: "ok" })]);
    expect(csv.startsWith("﻿id,filename")).toBe(true);
    expect(csv).toContain(`"'=cmd,""x"""`);
  });
});
