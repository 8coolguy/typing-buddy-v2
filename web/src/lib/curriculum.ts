// The Learn curriculum: no letter-by-letter drills. Learners practise the letter pairs and chunks that
// make up most English text, then punctuation, then real text. Drill words and sentences come from the
// quotes corpus (public/data/quotes.json), so everything typed is real English.
import { charToKey, expectedFinger, type Finger } from "./fingers";
import type { Quote } from "./quotes";

export type UnitKind = "combos" | "words" | "punct" | "text";
export type Mode = "practice" | "test";

export interface Unit {
  id: string;
  stage: number;
  title: string;
  kind: UnitKind;
  /** Pairs/chunks (combos), or the punctuation marks the unit is about. Highlighted in the text. */
  focus: string[];
  blurb: string;
  /** Punctuation units: which corpus sentences to use, and how to turn a quote into drill text. */
  punct?: { pick: (q: Quote) => boolean; render?: (q: Quote) => string };
  /** Text units: quote length range in characters. */
  length?: [number, number];
  /** Stage review: focus is every combo of the stage. */
  review?: boolean;
}

export interface Stage { n: number; title: string; blurb: string }

export const STAGES: Stage[] = [
  { n: 1, title: "Common pairs", blurb: "The two-letter combinations that show up most in English. Learn each one as a single motion." },
  { n: 2, title: "Common chunks", blurb: "Three- and four-letter pieces and the most common words, typed as one burst." },
  { n: 3, title: "Punctuation", blurb: "Capitals, commas, apostrophes and the rest, with Shift on the opposite hand." },
  { n: 4, title: "Real text", blurb: "Whole quotes: everything together." },
];

/** A test passes at this accuracy, and at this textbook score when the camera measured enough presses. */
export const PASS = { accuracy: 95, textbook: 80, minTextbookCoverage: 0.5 };

const onlySimple = (q: Quote, extra: string) => new RegExp(`^[A-Za-z ${extra}]+$`).test(q.text);
const has = (q: Quote, chars: string) => [...chars].some((c) => q.text.includes(c));

const combos = (id: string, stage: number, focus: string[], title = focus.join(" "), blurb = ""): Unit => ({
  id, stage, title, kind: "combos", focus,
  blurb: blurb || `Words built around ${focus.map((f) => `“${f}”`).join(", ")}.`,
});

const STAGE1: Unit[] = [
  combos("pairs-1", 1, ["th", "he", "in", "er", "an"], undefined, "The five most common pairs in English. “th” and “he” together make “the”."),
  combos("pairs-2", 1, ["re", "on", "at", "en", "nd"]),
  combos("pairs-3", 1, ["ti", "es", "or", "te", "of"]),
  combos("pairs-4", 1, ["ed", "is", "it", "al", "ar"], undefined, "“ed” is one finger twice (left middle): keep it smooth, not rushed."),
  combos("pairs-5", 1, ["st", "to", "nt", "ng", "se"]),
  combos("pairs-6", 1, ["ha", "ou", "ea", "le", "ve"]),
  combos("pairs-7", 1, ["me", "de", "hi", "ri", "ro"]),
  combos("pairs-8", 1, ["co", "ic", "ne", "ll", "ss"], undefined, "Double letters: tap the same key twice in an even rhythm."),
];

const STAGE2: Unit[] = [
  combos("chunks-1", 2, ["the", "and", "ing"]),
  combos("chunks-2", 2, ["tion", "sion", "ent"]),
  combos("chunks-3", 2, ["for", "her", "ter", "ere"]),
  combos("chunks-4", 2, ["wh", "hat", "tha", "ith"], "wh hat tha ith", "what, that, with, which: some of the most typed words there are."),
  combos("chunks-5", 2, ["ers", "est", "ess", "ate"]),
  combos("chunks-6", 2, ["con", "pro", "com", "per"], "con pro com per", "Common word beginnings."),
  combos("chunks-7", 2, ["ous", "ive", "ful", "ly"], "ous ive ful ly", "Common word endings."),
  { id: "words-100", stage: 2, title: "Most common words", kind: "words", focus: [], blurb: "The 100 words that appear most in the quotes. Type each as one motion." },
];

const STAGE3: Unit[] = [
  {
    id: "punct-capitals", stage: 3, title: "Capitals and periods", kind: "punct", focus: ["."],
    blurb: "Hold Shift with the pinky of the hand that is not typing the letter. End with a period and a space.",
    punct: { pick: (q) => onlySimple(q, ".") && /[A-Z]/.test(q.text.slice(1)) },
  },
  {
    id: "punct-commas", stage: 3, title: "Commas", kind: "punct", focus: [","],
    blurb: "Comma with the right middle finger, then space with the thumb, without pausing.",
    punct: { pick: (q) => onlySimple(q, ".,") && has(q, ",") },
  },
  {
    id: "punct-apostrophes", stage: 3, title: "Apostrophes", kind: "punct", focus: ["'"],
    blurb: "Contractions and possessives: the apostrophe is the right pinky, one key right of the semicolon.",
    punct: { pick: (q) => onlySimple(q, ".,'") && has(q, "'") },
  },
  {
    id: "punct-questions", stage: 3, title: "Questions and exclamations", kind: "punct", focus: ["?", "!"],
    blurb: "? is Shift + / (left Shift, right pinky). ! is Shift + 1 (right Shift, left pinky).",
    punct: { pick: (q) => onlySimple(q, ".,'?!") && has(q, "?!") },
  },
  {
    id: "punct-quotes", stage: 3, title: "Quotation marks", kind: "punct", focus: ['"'],
    blurb: "\" is left Shift + the apostrophe key. Punctuation goes inside the closing mark.",
    punct: {
      pick: (q) => onlySimple(q, ".,'") && q.text.length <= 110 && /^[A-Za-z .]+$/.test(q.author),
      render: (q) => `${q.author} said, "${q.text}"`,
    },
  },
  {
    id: "punct-colons", stage: 3, title: "Colons and semicolons", kind: "punct", focus: [";", ":"],
    blurb: "; is the right pinky on its home key. : is the same key with left Shift.",
    punct: { pick: (q) => onlySimple(q, ".,';:") && has(q, ";:") },
  },
  {
    id: "punct-hyphens", stage: 3, title: "Hyphens", kind: "punct", focus: ["-"],
    blurb: "Reach up from the semicolon with the right pinky and come straight back to home row.",
    punct: { pick: (q) => onlySimple(q, ".,';:\\-") && has(q, "-") },
  },
  {
    id: "punct-parens", stage: 3, title: "Parentheses", kind: "punct", focus: ["(", ")"],
    blurb: "( is left Shift + 9 (right ring), ) is left Shift + 0 (right pinky).",
    punct: {
      pick: (q) => onlySimple(q, ".,'") && q.text.length <= 120 && /^[A-Za-z .]+$/.test(q.author),
      render: (q) => `${q.text} (${q.author})`,
    },
  },
];

const STAGE4: Unit[] = [
  { id: "text-short", stage: 4, title: "Short quotes", kind: "text", focus: [], length: [40, 120], blurb: "Everything together in short passages." },
  { id: "text-long", stage: 4, title: "Long quotes", kind: "text", focus: [], length: [150, 400], blurb: "Longer passages: keep your accuracy as you get tired." },
];

const review = (stage: number, units: Unit[], title: string): Unit => ({
  id: `review-${stage}`, stage, title, kind: "combos", review: true,
  focus: units.filter((u) => u.kind === "combos").flatMap((u) => u.focus),
  blurb: "Every pair from this stage, mixed together.",
});

export const UNITS: Unit[] = [
  ...STAGE1, review(1, STAGE1, "Pairs review"),
  ...STAGE2, review(2, STAGE2, "Chunks review"),
  ...STAGE3,
  ...STAGE4,
];

export const unitById = (id: string) => UNITS.find((u) => u.id === id);

// ---------------------------------------------------------------------------------------------------
// Corpus and text generation

export interface Corpus {
  /** Lowercase words, most frequent first. */
  words: string[];
  /** Quotes whose every character can be typed on the keyboard. */
  quotes: Quote[];
}

export const typeable = (s: string) => [...s].every((c) => charToKey(c) !== null);

export function buildCorpus(quotes: Quote[]): Corpus {
  const counts = new Map<string, number>();
  for (const q of quotes) {
    // Whole tokens only, so contractions (don't) don't leave fragments (don, t).
    for (const tok of q.text.toLowerCase().split(/[^a-z']+/)) {
      if (!/^[a-z]+$/.test(tok)) continue;
      if (tok.length < 2 && tok !== "a" && tok !== "i") continue;
      counts.set(tok, (counts.get(tok) ?? 0) + 1);
    }
  }
  const words = [...counts.entries()].sort((a, b) => b[1] - a[1] || (a[0] < b[0] ? -1 : 1)).map(([w]) => w);
  return { words, quotes: quotes.filter((q) => typeable(q.text) && typeable(q.author)) };
}

export type Rng = () => number;

/** Small seeded PRNG (mulberry32), so drills are reproducible in tests. */
export function rng(seed = Date.now()): Rng {
  let a = seed >>> 0;
  return () => {
    a = (a + 0x6d2b79f5) >>> 0;
    let t = a;
    t = Math.imul(t ^ (t >>> 15), t | 1);
    t ^= t + Math.imul(t ^ (t >>> 7), t | 61);
    return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
  };
}

const pick = <T,>(r: Rng, xs: T[]): T => xs[Math.floor(r() * xs.length)];
/** Pick from a most-common-first list, favouring the front (so common words come up most). */
const pickCommon = <T,>(r: Rng, xs: T[]): T => xs[Math.floor(r() * r() * xs.length)];
function shuffle<T>(r: Rng, xs: T[]): T[] {
  const out = [...xs];
  for (let i = out.length - 1; i > 0; i--) {
    const j = Math.floor(r() * (i + 1));
    [out[i], out[j]] = [out[j], out[i]];
  }
  return out;
}

/** Common words containing `combo`, most frequent first. */
function wordsWith(corpus: Corpus, combo: string, limit = 40) {
  return corpus.words.filter((w) => w.length >= 2 && w.length <= 10 && w.includes(combo)).slice(0, limit);
}

/** Combos of earlier units in the same stage, for spaced review in tests. */
function earlierCombos(unit: Unit): string[] {
  const i = UNITS.indexOf(unit);
  return UNITS.slice(0, i).filter((u) => u.kind === "combos" && !u.review && u.stage === unit.stage).flatMap((u) => u.focus);
}

const SIZES = {
  combos: { practice: 22, test: 34 },
  words: { practice: 24, test: 40 },
  punct: { practice: 130, test: 240 },
};

/** The text to type for one practice round or test of `unit`. */
export function buildDrill(unit: Unit, corpus: Corpus, mode: Mode, r: Rng = rng()): string {
  switch (unit.kind) {
    case "combos": {
      const n = SIZES.combos[mode] + (unit.review ? 4 : 0);
      const review = mode === "test" ? earlierCombos(unit) : [];
      const words: string[] = [];
      // Every focus combo at least twice, then fill (70% focus, 30% review in tests).
      for (const f of unit.focus) for (let k = 0; k < 2; k++) words.push(pickCommon(r, wordsWith(corpus, f, 25)));
      while (words.length < n) {
        const from = review.length && r() < 0.3 ? review : unit.focus;
        const pool = wordsWith(corpus, pick(r, from));
        if (pool.length) words.push(pickCommon(r, pool));
      }
      const body = noRepeats(shuffle(r, words)).slice(0, Math.max(n, unit.focus.length * 2));
      // Practice opens with the bare combos, to feel each motion before the words.
      const warmup = mode === "practice" && !unit.review ? noRepeats(shuffle(r, [...unit.focus, ...unit.focus])) : [];
      return [...warmup, ...body].join(" ");
    }
    case "words": {
      const top = corpus.words.slice(0, 100);
      return noRepeats(Array.from({ length: SIZES.words[mode] }, () => pick(r, top))).join(" ");
    }
    case "punct": {
      const spec = unit.punct!;
      // Short sentences, so a practice round stays short and a test mixes several sources.
      const pool = corpus.quotes.filter((q) => spec.pick(q) && q.text.length <= 160);
      return joinQuotes(r, pool, SIZES.punct[mode], spec.render);
    }
    case "text": {
      const [lo, hi] = unit.length!;
      const pool = corpus.quotes.filter((q) => q.text.length >= lo && q.text.length <= hi);
      // One quote for practice; tests run to at least twice the shortest length.
      return mode === "practice" ? pick(r, pool).text : joinQuotes(r, pool, lo * 2);
    }
  }
}

/** Reorder (keeping order where possible) so the same word never appears twice in a row. */
function noRepeats(words: string[]): string[] {
  const rest = [...words];
  const out: string[] = [];
  while (rest.length) {
    const k = rest.findIndex((w) => w !== out[out.length - 1]);
    if (k !== -1) {
      out.push(rest.splice(k, 1)[0]);
      continue;
    }
    // Only copies of the last word left: slot each in earlier, between two different words.
    const w = rest.shift()!;
    const pos = out.findIndex((x, i) => x !== w && (i === 0 || out[i - 1] !== w));
    out.splice(pos === -1 ? out.length : pos, 0, w);
  }
  return out;
}

function joinQuotes(r: Rng, pool: Quote[], minChars: number, render: (q: Quote) => string = (q) => q.text) {
  const parts: string[] = [];
  const used = new Set<string>();
  let len = 0;
  for (let tries = 0; len < minChars && tries < 200 && used.size < pool.length; tries++) {
    const q = pick(r, pool);
    if (used.has(q.id)) continue;
    used.add(q.id);
    const s = render(q).replace(/\s+/g, " ").trim();
    parts.push(s);
    len += s.length + 1;
  }
  return parts.join(" ");
}

// ---------------------------------------------------------------------------------------------------
// Focus helpers for the UI and results

/**
 * Every occurrence of each focus string in `text` (letters matched case-insensitively). Different
 * combos may overlap ("th" and "he" in "the" both count); a combo inside a longer focus match ("ti"
 * inside "tion") does not.
 */
export function focusSpans(text: string, focus: string[]): { start: number; end: number; focus: string }[] {
  const lower = text.toLowerCase();
  const spans: { start: number; end: number; focus: string }[] = [];
  for (const f of [...focus].sort((a, b) => b.length - a.length)) {
    for (let i = lower.indexOf(f); i !== -1; i = lower.indexOf(f, i + 1)) {
      if (spans.some((s) => s.end - s.start > f.length && i >= s.start && i + f.length <= s.end)) continue;
      spans.push({ start: i, end: i + f.length, focus: f });
    }
  }
  return spans.sort((a, b) => a.start - b.start);
}

export type Motion = "alternating" | "same hand" | "same finger" | "mixed";

/** The fingers that type a combo, and what kind of motion it is. */
export function comboFingers(combo: string): { fingers: (Finger | null)[]; motion: Motion } {
  const fingers = [...combo].map((c) => expectedFinger(c));
  const hands = fingers.map((f) => f?.[0]);
  let motion: Motion = "mixed";
  if (fingers.length >= 2) {
    const pairs = fingers.slice(1).map((f, i) => [fingers[i], f] as const);
    if (pairs.some(([a, b]) => a && a === b)) motion = "same finger";
    else if (hands.every((h) => h === hands[0])) motion = "same hand";
    else if (pairs.every((_, i) => hands[i] !== hands[i + 1])) motion = "alternating";
  }
  return { fingers, motion };
}
