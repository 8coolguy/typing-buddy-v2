// Saved curriculum progress (server/src/progress.ts). Requires a signed-in user.
import type { Mode } from "./curriculum";

export interface AttemptDetails {
  /** Per focus combo / mark: [clean occurrences, total] (clean = every character right first time). */
  focus?: Record<string, [number, number]>;
  /** Characters typed wrong first time, with counts. */
  missed?: Record<string, number>;
  /** Camera-checked presses per expected finger: [textbook, seen]. */
  fingers?: Record<string, [number, number]>;
  textbookCoverage?: number;
}

export interface AttemptInput {
  unitId: string;
  kind: Mode;
  wpm: number;
  accuracy: number;
  textbook: number | null;
  textbookKeys: number;
  keys: number;
  durationMs: number;
  passed: boolean;
  details: AttemptDetails;
}

export interface Attempt extends AttemptInput {
  id: number;
  createdAt: string;
}

export interface UnitProgress {
  tests: number;
  practices: number;
  passed: boolean;
  bestAccuracy: number | null;
  bestWpm: number | null;
  bestTextbook: number | null;
  lastAt: string;
}

/** All-time numbers over tests (server-computed, not limited to the history window). */
export interface ProgressSummary {
  tests: number;
  practices: number;
  typingMs: number;
  bestWpm: number | null;
  avgWpm: number | null;
  avgAccuracy: number | null;
  /** Average over tests that had a textbook score. */
  avgTextbook: number | null;
  textbookTests: number;
}

export interface Progress {
  units: Record<string, UnitProgress>;
  history: Attempt[];
  summary: ProgressSummary;
}

export const EMPTY_SUMMARY: ProgressSummary = {
  tests: 0, practices: 0, typingMs: 0, bestWpm: null, avgWpm: null, avgAccuracy: null, avgTextbook: null, textbookTests: 0,
};
export const EMPTY_PROGRESS: Progress = { units: {}, history: [], summary: EMPTY_SUMMARY };

/** Units of the current curriculum that have a passed test. */
export const lessonsCompleted = (p: Progress, unitIds: string[]) => unitIds.filter((id) => p.units[id]?.passed).length;

export async function fetchProgress(): Promise<Progress> {
  const res = await fetch("/api/progress");
  if (!res.ok) throw new Error(`Could not load progress (${res.status})`);
  const p = (await res.json()) as Progress;
  return { ...p, summary: { ...EMPTY_SUMMARY, ...p.summary } };
}

export async function saveAttempt(a: AttemptInput): Promise<Attempt> {
  const res = await fetch("/api/attempts", {
    method: "POST",
    headers: { "content-type": "application/json" },
    body: JSON.stringify(a),
  });
  if (!res.ok) throw new Error(`Could not save (${res.status}): ${(await res.json().catch(() => ({}))).error ?? ""}`);
  return (await res.json()).attempt;
}
