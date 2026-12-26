import { Hono } from "hono";
import { createMiddleware } from "hono/factory";
import type { auth } from "./auth.ts";
import { db } from "./db.ts";

type Env = { Variables: { user: typeof auth.$Infer.Session.user | null } };

const FINGERS = new Set([
  "L_pinky", "L_ring", "L_middle", "L_index", "L_thumb", "R_thumb", "R_index", "R_middle", "R_ring", "R_pinky",
]);
const MAX_JSON = 200_000;

/** Shape check for a keyboard map (web/src/lib/keyboardMap.ts KeyboardMap); returns an error or null. */
export function invalidMap(m: unknown): string | null {
  if (!m || typeof m !== "object") return "map";
  const map = m as Record<string, unknown>;
  const fs = map.frame_size;
  if (!Array.isArray(fs) || fs.length !== 2 || !fs.every((v) => typeof v === "number" && v > 0 && v < 20_000)) return "frame_size";
  if (!Array.isArray(map.keys) || map.keys.length > 1000) return "keys";
  for (const k of map.keys as Record<string, unknown>[]) {
    if (!k || typeof k.code !== "string" || k.code.length > 40 || typeof k.x !== "number" || typeof k.y !== "number") return "keys";
  }
  const fo = map.finger_overrides ?? {};
  if (typeof fo !== "object" || Array.isArray(fo)) return "finger_overrides";
  for (const v of Object.values(fo as Record<string, unknown>)) if (typeof v !== "string" || !FINGERS.has(v)) return "finger_overrides";
  if (JSON.stringify(m).length > MAX_JSON) return "map too large";
  return null;
}

const cleanName = (v: unknown) => (typeof v === "string" ? v.trim().slice(0, 80) : "");

type Row = { id: number; name: string; map: string; createdAt: string; updatedAt: string };
const toConfig = (r: Row) => ({ ...r, map: JSON.parse(r.map) as unknown });

const requireUser = createMiddleware<Env>(async (c, next) => {
  if (!c.get("user")) return c.json({ error: "Not signed in" }, 401);
  await next();
});

/** Saved keyboard maps per account, so a setup can be reused across browsers and devices. */
export const keyboards = new Hono<Env>();

keyboards.get("/keyboards", requireUser, (c) => {
  const rows = db.prepare("SELECT id, name, map, createdAt, updatedAt FROM keyboard_config WHERE userId = ? ORDER BY updatedAt DESC")
    .all(c.get("user")!.id) as Row[];
  return c.json({ keyboards: rows.map(toConfig) });
});

keyboards.post("/keyboards", requireUser, async (c) => {
  const body = (await c.req.json().catch(() => null)) as { name?: unknown; map?: unknown } | null;
  const bad = invalidMap(body?.map);
  if (bad) return c.json({ error: `Invalid keyboard: ${bad}` }, 400);
  const name = cleanName(body!.name) || "My keyboard";
  const count = (db.prepare("SELECT COUNT(*) AS n FROM keyboard_config WHERE userId = ?").get(c.get("user")!.id) as { n: number }).n;
  if (count >= 50) return c.json({ error: "Too many saved keyboards (50): delete some first" }, 400);
  const row = db.prepare("INSERT INTO keyboard_config (userId, name, map) VALUES (?, ?, ?) RETURNING id, name, map, createdAt, updatedAt")
    .get(c.get("user")!.id, name, JSON.stringify({ ...(body!.map as object), name })) as Row;
  return c.json({ keyboard: toConfig(row) }, 201);
});

keyboards.put("/keyboards/:id", requireUser, async (c) => {
  const body = (await c.req.json().catch(() => null)) as { name?: unknown; map?: unknown } | null;
  const bad = invalidMap(body?.map);
  if (bad) return c.json({ error: `Invalid keyboard: ${bad}` }, 400);
  const name = cleanName(body!.name) || "My keyboard";
  const row = db.prepare(`
    UPDATE keyboard_config SET name = ?, map = ?, updatedAt = strftime('%Y-%m-%dT%H:%M:%fZ', 'now')
    WHERE id = ? AND userId = ? RETURNING id, name, map, createdAt, updatedAt`)
    .get(name, JSON.stringify({ ...(body!.map as object), name }), Number(c.req.param("id")), c.get("user")!.id) as Row | undefined;
  if (!row) return c.json({ error: "Not found" }, 404);
  return c.json({ keyboard: toConfig(row) });
});

keyboards.delete("/keyboards/:id", requireUser, (c) => {
  const r = db.prepare("DELETE FROM keyboard_config WHERE id = ? AND userId = ?").run(Number(c.req.param("id")), c.get("user")!.id);
  if (!r.changes) return c.json({ error: "Not found" }, 404);
  return c.json({ ok: true });
});
