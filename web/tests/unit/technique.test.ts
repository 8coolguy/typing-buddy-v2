import { describe, expect, it } from "vitest";
import { type PressCheck, fingersMatch, summarize } from "../../src/lib/technique";

const c = (code: string, expected: PressCheck["expected"], detected: PressCheck["detected"]): PressCheck =>
  ({ code, expected, detected, ok: fingersMatch(expected, detected) });

describe("textbook score", () => {
  it("accepts either thumb for a thumb key", () => {
    expect(fingersMatch("R_thumb", "L_thumb")).toBe(true);
    expect(fingersMatch("L_index", "L_middle")).toBe(false);
    expect(fingersMatch("L_index", null)).toBe(null);
  });

  it("scores only presses the camera attributed, and groups misses", () => {
    const s = summarize([
      c("KeyT", "L_index", "L_index"),
      c("KeyH", "R_index", "R_index"),
      c("KeyE", "L_middle", "L_index"),
      c("KeyE", "L_middle", "L_index"),
      c("Space", "R_thumb", null),
      null, // still being checked
    ], 1);
    expect(s.checked).toBe(6);
    expect(s.seen).toBe(4);
    expect(s.correct).toBe(2);
    expect(s.score).toBe(50);
    expect(s.coverage).toBeCloseTo(4 / 6);
    expect(s.pending).toBe(1);
    expect(s.perFinger.L_middle).toEqual({ seen: 2, correct: 0 });
    expect(s.misses).toHaveLength(1);
    expect(s.misses[0].count).toBe(2);
    expect(s.lastMiss?.code).toBe("KeyE");
  });

  it("has no score when nothing was seen", () => {
    expect(summarize([]).score).toBe(null);
  });
});
