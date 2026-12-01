import type { Count, Segment } from "./api";

type Role = Segment["role"];

export interface Group {
  role: Role;
  total: number;
  bars: { label: string | null; n: number }[]; // null: turns with no label
}

const ORDER: Role[] = ["agent", "customer", "unknown"];

/** D-60h: one bar list per speaker role, in the API's order (most frequent first). */
export function byRole(counts: Count[]): Group[] {
  const groups = new Map<Role, Group>();
  for (const c of counts) {
    const g = groups.get(c.role) ?? { role: c.role, total: 0, bars: [] };
    g.total += c.n;
    g.bars.push({ label: c.label, n: c.n });
    groups.set(c.role, g);
  }
  return [...groups.values()].sort((a, b) => ORDER.indexOf(a.role) - ORDER.indexOf(b.role));
}

/** Whole percents that add up to exactly 100 (largest remainder), so a list never shows 101%. */
export function percents(ns: number[]): number[] {
  const total = ns.reduce((a, b) => a + b, 0);
  if (!total) return ns.map(() => 0);
  const raw = ns.map((n) => (100 * n) / total);
  const out = raw.map(Math.floor);
  let left = 100 - out.reduce((a, b) => a + b, 0);
  const order = raw.map((r, i) => [r - out[i], i]).sort((x, y) => y[0] - x[0]);
  for (const [, i] of order) if (left-- > 0) out[i]++;
  return out;
}
