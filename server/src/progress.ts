import { Hono } from "hono";
import { createMiddleware } from "hono/factory";
import type { auth } from "./auth.ts";
import { db } from "./db.ts";

type Env = { Variables: { user: typeof auth.$Infer.Session.user | null } };

export interface AttemptInput {
  unitId: string;
  kind: "practice" | "test";
  wpm: number;
  accuracy: number;
  textbook: number | null;
  textbookKeys: number;
  keys: number;
  durationMs: number;
  passed: boolean;
  details: unknown;
}

const num = (v: unknown, min: number, max: number) => typeof v === "number" && Number.isFinite(v) && v >= min && v <= max;

/** Shape check for a posted attempt; returns an error message or null. */
export function invalidAttempt(b: Partial<AttemptInput>): string | null {
  if (typeof b.unitId !== "string" || !/^[a-z0-9-]{1,64}$/.test(b.unitId)) return "unitId";
  if (b.kind !== "practice" && b.kind !== "test") return "kind";
  if (!num(b.wpm, 0, 400)) return "wpm";
  if (!num(b.accuracy, 0, 100)) return "accuracy";
  if (b.textbook !== null && !num(b.textbook, 0, 100)) return "textbook";
  if (!num(b.textbookKeys, 0, 100_000) || !Number.isInteger(b.textbookKeys)) return "textbookKeys";
  if (!num(b.keys, 0, 100_000) || !Number.isInteger(b.keys)) return "keys";
  if (!num(b.durationMs, 0, 3_600_000)) return "durationMs";
  if (typeof b.passed !== "boolean") return "passed";
  if (JSON.stringify(b.details ?? {}).length > 20_000) return "details too large";
  return null;
}

type Row = {
  id: number; unitId: string; kind: string; wpm: number; accuracy: number; textbook: number | null;
  textbookKeys: number; keys: number; durationMs: number; passed: number; details: string; createdAt: string;
};
const toAttempt = (r: Row) => ({ ...r, passed: r.passed === 1, details: JSON.parse(r.details) as unknown });

export const progress = new Hono<Env>();

// Per route rather than progress.use("*"): mounted at /api, a wildcard would also catch other /api paths.
const requireUser = createMiddleware<Env>(async (c, next) => {
  if (!c.get("user")) return c.json({ error: "Not signed in" }, 401);
  await next();
});

/** Save one finished practice round or test. */
progress.post("/attempts", requireUser, async (c) => {
  const body = (await c.req.json().catch(() => null)) as Partial<AttemptInput> | null;
  const bad = body ? invalidAttempt(body) : "body";
  if (bad || !body) return c.json({ error: `Invalid attempt: ${bad}` }, 400);
  const r = db.prepare(`
    INSERT INTO lesson_attempt (userId, unitId, kind, wpm, accuracy, textbook, textbookKeys, keys, durationMs, passed, details)
    VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?) RETURNING *`).get(
    c.get("user")!.id, body.unitId!, body.kind!, body.wpm!, body.accuracy!, body.textbook ?? null,
    body.textbookKeys!, body.keys!, Math.round(body.durationMs!), body.passed ? 1 : 0, JSON.stringify(body.details ?? {}),
  ) as Row;
  return c.json({ attempt: toAttempt(r) }, 201);
});

/** Per-unit summary plus the history, oldest first, for charts and weak-spot analysis. */
progress.get("/progress", requireUser, (c) => {
  const userId = c.get("user")!.id;
  const units = db.prepare(`
    SELECT unitId,
           SUM(kind = 'test')                                   AS tests,
           SUM(kind = 'practice')                               AS practices,
           MAX(passed)                                          AS passed,
           MAX(CASE WHEN kind = 'test' THEN accuracy END)       AS bestAccuracy,
           MAX(CASE WHEN kind = 'test' THEN wpm END)            AS bestWpm,
           MAX(CASE WHEN kind = 'test' THEN textbook END)       AS bestTextbook,
           MAX(createdAt)                                       AS lastAt
    FROM lesson_attempt WHERE userId = ? GROUP BY unitId`).all(userId) as Record<string, unknown>[];
  const history = (db.prepare(`
    SELECT * FROM (SELECT * FROM lesson_attempt WHERE userId = ? ORDER BY createdAt DESC LIMIT 500)
    ORDER BY createdAt ASC`).all(userId) as Row[]).map(toAttempt);
  // All-time numbers over tests (the comparable, scored rounds), not limited to the history window.
  const summary = db.prepare(`
    SELECT SUM(kind = 'test')                                        AS tests,
           SUM(kind = 'practice')                                    AS practices,
           COALESCE(SUM(durationMs), 0)                              AS typingMs,
           MAX(CASE WHEN kind = 'test' THEN wpm END)                 AS bestWpm,
           ROUND(AVG(CASE WHEN kind = 'test' THEN wpm END), 1)       AS avgWpm,
           ROUND(AVG(CASE WHEN kind = 'test' THEN accuracy END), 1)  AS avgAccuracy,
           ROUND(AVG(CASE WHEN kind = 'test' THEN textbook END), 1)  AS avgTextbook,
           SUM(kind = 'test' AND textbook IS NOT NULL)               AS textbookTests
    FROM lesson_attempt WHERE userId = ?`).get(userId) as Record<string, number | null>;
  return c.json({
    units: Object.fromEntries(units.map((u) => [u.unitId, { ...u, passed: u.passed === 1 }])),
    history,
    summary: { ...summary, tests: summary.tests ?? 0, practices: summary.practices ?? 0, textbookTests: summary.textbookTests ?? 0 },
  });
});
