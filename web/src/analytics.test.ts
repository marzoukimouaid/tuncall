import { describe, expect, it } from "vitest";
import { byRole } from "./analytics";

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
