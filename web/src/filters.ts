import type { Call, Turn } from "./api";
import { normalize } from "./diff";

// D-60n: the call list's search, filters and sort, kept in the URL (#/calls?intent=query&…)
// so an Analytics bar can link to the calls it counts.

export const SORTS = ["uploaded", "duration", "name", "outcome"] as const;
export type Sort = (typeof SORTS)[number];

export interface Filters {
  q: string;
  status: string; // "" = any
  outcome: string; // "" = any, "none" = done without a summary
  role: string; // the turn filters below apply to one turn by this role ("" = any)
  intent: string; // "none" = a turn with no intent
  sentiment: string; // "none" = a turn with no sentiment (shown as Neutral)
  sort: Sort;
  desc: boolean;
}

const KEYS = ["q", "status", "outcome", "role", "intent", "sentiment"] as const;

export function parseFilters(query: string): Filters {
  const p = new URLSearchParams(query);
  const sort = p.get("sort") as Sort;
  const status = p.get("status") ?? "";
  return {
    ...(Object.fromEntries(KEYS.map((k) => [k, p.get(k) ?? ""])) as Pick<Filters, (typeof KEYS)[number]>),
    // a value the menu can't show would filter invisibly
    status: ["done", "processing", "queued", "failed"].includes(status) ? status : "",
    sort: SORTS.includes(sort) ? sort : "uploaded",
    desc: p.get("order") !== "asc",
  };
}

export function filtersQuery(f: Filters): string {
  const p = new URLSearchParams();
  for (const k of KEYS) if (f[k]) p.set(k, f[k]);
  if (f.sort !== "uploaded") p.set("sort", f.sort);
  if (!f.desc) p.set("order", "asc");
  return p.toString();
}

export const hasTurnFilter = (f: Filters) => !!(f.role || f.intent || f.sentiment);

const labelIs = (want: string, got: string | null) => !want || (want === "none" ? !got : got === want);

/** The call's turns that match the role / intent / sentiment filters (all on one turn). */
export const matchingTurns = (call: Call, f: Filters): Turn[] =>
  (call.turns ?? []).filter(
    (t) =>
      (!f.role || t.role === f.role) &&
      labelIs(f.intent, t.intent) &&
      labelIs(f.sentiment, t.sentiment),
  );

const OUTCOME_ORDER = ["resolved", "escalated", "unresolved"];

export function applyFilters(calls: Call[], f: Filters): Call[] {
  const q = normalize(f.q);
  const kept = calls.filter(
    (c) =>
      (!q ||
        [c.filename, c.id, c.reason ?? "", c.excerpt ?? ""].some((s) => normalize(s).includes(q))) &&
      (!f.status || c.status === f.status) &&
      (!f.outcome ||
        (f.outcome === "none" ? c.status === "done" && !c.outcome : c.outcome === f.outcome)) &&
      (!hasTurnFilter(f) || matchingTurns(c, f).length > 0),
  );
  const key = (c: Call): number | string =>
    f.sort === "duration"
      ? (c.duration_s ?? -1)
      : f.sort === "name"
        ? c.filename.toLowerCase()
        : f.sort === "outcome"
          ? (c.outcome ? OUTCOME_ORDER.indexOf(c.outcome) : 9)
          : c.created_at;
  const sign = f.desc ? -1 : 1;
  return kept.sort((a, b) => (key(a) < key(b) ? -sign : key(a) > key(b) ? sign : 0));
}

// A cell starting with = + - @ would run as a formula in a spreadsheet: prefix a quote.
const cell = (v: unknown) => {
  const s = v == null ? "" : String(v);
  const safe = /^[=+\-@\t\r]/.test(s) ? `'${s}` : s;
  return /[",\n\r]/.test(safe) ? `"${safe.replace(/"/g, '""')}"` : safe;
};

/** One row per call; the byte-order mark makes Excel read the Arabic as UTF-8. */
export function toCsv(calls: Call[]): string {
  const head = ["id", "filename", "status", "uploaded", "duration_s", "outcome", "reason", "turns", "first_turn"];
  const rows = calls.map((c) =>
    [c.id, c.filename, c.status, c.created_at, c.duration_s, c.outcome, c.reason, c.turns?.length, c.excerpt]
      .map(cell)
      .join(","),
  );
  return `﻿${[head.join(","), ...rows].join("\r\n")}\r\n`;
}

/** Saves text as a file through a temporary link. */
export function download(name: string, text: string, type: string) {
  const url = URL.createObjectURL(new Blob([text], { type }));
  const a = Object.assign(document.createElement("a"), { href: url, download: name });
  a.click();
  setTimeout(() => URL.revokeObjectURL(url), 1000);
}
