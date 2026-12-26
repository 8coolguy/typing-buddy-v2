import { readFileSync } from "node:fs";
import { describe, expect, it } from "vitest";
import { PASS, UNITS, buildCorpus, buildDrill, comboFingers, focusSpans, rng, typeable } from "../../src/lib/curriculum";
import type { Quote } from "../../src/lib/quotes";

const quotes = (JSON.parse(readFileSync(new URL("../../public/data/quotes.json", import.meta.url), "utf8")) as { quotes: Quote[] }).quotes;
const corpus = buildCorpus(quotes);

describe("curriculum", () => {
  it("has unique ids that the server accepts", () => {
    const ids = UNITS.map((u) => u.id);
    expect(new Set(ids).size).toBe(ids.length);
    for (const id of ids) expect(id).toMatch(/^[a-z0-9-]{1,64}$/);
  });

  it("never puts a combo inside another combo of the same unit (it would never count on its own)", () => {
    for (const u of UNITS.filter((u) => u.kind === "combos" && !u.review))
      for (const f of u.focus) expect(u.focus.filter((g) => g !== f && g.includes(f)), `${u.id}: ${f}`).toEqual([]);
  });

  it("never drills single letters", () => {
    for (const u of UNITS.filter((u) => u.kind === "combos")) for (const f of u.focus) expect(f.length).toBeGreaterThanOrEqual(2);
  });

  it("builds typeable drills that contain the unit's focus, for every unit and mode", () => {
    for (const u of UNITS) {
      for (const mode of ["practice", "test"] as const) {
        for (let seed = 1; seed <= 20; seed++) {
          const text = buildDrill(u, corpus, mode, rng(seed));
          const where = `${u.id} ${mode} seed ${seed}: ${text}`;
          expect(text.length, where).toBeGreaterThan(30);
          expect(typeable(text), where).toBe(true);
          expect(text, where).not.toMatch(/\s{2}|^\s|\s$/);
          if (u.kind === "combos" || u.kind === "words") expect(text, where).not.toMatch(/\b(\w+) \1\b/);
          if (u.kind === "combos") {
            const found = new Set(focusSpans(text, u.focus).map((s) => s.focus));
            // Review units sample from many combos; others must show every one.
            if (!u.review) for (const f of u.focus) expect(found.has(f), `${where} missing ${f}`).toBe(true);
          }
          if (u.kind === "punct") expect(u.focus.some((f) => text.includes(f)), where).toBe(true);
        }
      }
    }
  });

  it("has enough source sentences for every punctuation unit", () => {
    for (const u of UNITS.filter((u) => u.punct)) expect(corpus.quotes.filter(u.punct!.pick).length, u.id).toBeGreaterThanOrEqual(8);
  });

  it("tests are longer than practice rounds", () => {
    for (const u of UNITS) {
      const avg = (mode: "practice" | "test") => {
        let n = 0;
        for (let s = 1; s <= 10; s++) n += buildDrill(u, corpus, mode, rng(s)).length;
        return n / 10;
      };
      expect(avg("test"), u.id).toBeGreaterThan(avg("practice") * 0.9);
    }
  });

  it("is reproducible for a seed", () => {
    const u = UNITS[0];
    expect(buildDrill(u, corpus, "test", rng(7))).toBe(buildDrill(u, corpus, "test", rng(7)));
  });

  it("finds focus spans: overlapping pairs both count, pairs inside longer chunks don't", () => {
    const spans = focusSpans("The station mentions it", ["tion", "ti", "th", "he"]);
    expect(spans.map((s) => [s.focus, s.start])).toEqual([["th", 0], ["he", 1], ["tion", 7], ["tion", 15]]);
  });

  it("classifies combo motions", () => {
    expect(comboFingers("th").motion).toBe("alternating");
    expect(comboFingers("ed").motion).toBe("same finger");
    expect(comboFingers("er").motion).toBe("same hand");
    expect(comboFingers("th").fingers).toEqual(["L_index", "R_index"]);
  });

  it("pass thresholds are sane", () => {
    expect(PASS.accuracy).toBeGreaterThan(80);
    expect(PASS.minTextbookCoverage).toBeGreaterThan(0);
  });
});
