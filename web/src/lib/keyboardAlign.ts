// Re-aligning a keyboard map after the keyboard (or camera) moved: click a few keys where they are
// now, and the rest of the map follows. One fit for the whole keyboard, or one per half when the map
// is marked split (each half of a split board slides on its own). Same maths as ml/tbml/align.py.
import { CODE_TO_FINGER } from "./fingers";
import { type KeyboardMap, type MappedKey } from "./keyboardMap";

export type Half = "left" | "right" | "all";
/** A key clicked where it is now, in the map's own pixel coordinates. */
export type Anchor = { code: string; x: number; y: number };
/** x' = a·x − b·y + tx, y' = b·x + a·y + ty (rotation + uniform scale + shift). */
export type Sim = { a: number; b: number; tx: number; ty: number };

export const IDENTITY: Sim = { a: 1, b: 0, tx: 0, ty: 0 };
const MIN_SCALE = 0.7;
const MAX_SCALE = 1.4;

export function applySim(t: Sim, x: number, y: number): [number, number] {
  return [t.a * x - t.b * y + t.tx, t.b * x + t.a * y + t.ty];
}

export function invertSim(t: Sim): Sim {
  const d = t.a * t.a + t.b * t.b;
  const a = t.a / d;
  const b = -t.b / d;
  return { a, b, tx: -(a * t.tx - b * t.ty), ty: -(b * t.tx + a * t.ty) };
}

/**
 * Least-squares rotation + scale + shift taking src onto dst. One point, points too close together to
 * tell a rotation (`minSpread`), or an implausible scale give a plain shift instead.
 */
export function fitSim(src: [number, number][], dst: [number, number][], minSpread = 0): Sim {
  const n = src.length;
  if (!n) return IDENTITY;
  const mean = (p: [number, number][]) => p.reduce(([sx, sy], [x, y]) => [sx + x / n, sy + y / n], [0, 0]);
  const [msx, msy] = mean(src);
  const [mdx, mdy] = mean(dst);
  const shift: Sim = { a: 1, b: 0, tx: mdx - msx, ty: mdy - msy };
  let ss = 0;
  let num = 0;
  let cross = 0;
  for (let i = 0; i < n; i++) {
    const [sx, sy] = [src[i][0] - msx, src[i][1] - msy];
    const [dx, dy] = [dst[i][0] - mdx, dst[i][1] - mdy];
    ss += sx * sx + sy * sy;
    num += sx * dx + sy * dy;
    cross += sx * dy - sy * dx;
  }
  if (n < 2 || Math.sqrt(ss / n) < Math.max(minSpread, 1e-6)) return shift;
  const a = num / ss;
  const b = cross / ss;
  const scale = Math.hypot(a, b);
  if (scale < MIN_SCALE || scale > MAX_SCALE) return shift;
  return { a, b, tx: mdx - (a * msx - b * msy), ty: mdy - (b * msx + a * msy) };
}

function fingerOf(map: KeyboardMap, code: string) {
  return map.finger_overrides[code] ?? CODE_TO_FINGER[code];
}

/**
 * Which half a mapped key belongs to: the side of the finger that presses it, and for thumb keys or
 * keys with no finger, the half whose keys are nearest. "all" when the map isn't split.
 */
export function halfOf(map: KeyboardMap, key: MappedKey): Half {
  if (!map.split) return "all";
  const f = fingerOf(map, key.code);
  if (f && !f.endsWith("thumb")) return f.startsWith("L_") ? "left" : "right";
  const centre = (side: "L_" | "R_") => {
    const ks = map.keys.filter((k) => {
      const g = fingerOf(map, k.code);
      return g && g.startsWith(side) && !g.endsWith("thumb");
    });
    if (!ks.length) return null;
    return [ks.reduce((s, k) => s + k.x, 0) / ks.length, ks.reduce((s, k) => s + k.y, 0) / ks.length];
  };
  const l = centre("L_");
  const r = centre("R_");
  if (!l || !r) return l ? "left" : "right";
  return Math.hypot(key.x - l[0], key.y - l[1]) <= Math.hypot(key.x - r[0], key.y - r[1]) ? "left" : "right";
}

/** Median distance between neighbouring keys, in map pixels. */
export function mapPitch(map: KeyboardMap): number {
  const nn = map.keys.map((k, i) => {
    let best = Infinity;
    map.keys.forEach((o, j) => {
      const d = Math.hypot(k.x - o.x, k.y - o.y);
      if (j !== i && d >= 1 && d < best) best = d;
    });
    return best;
  }).filter(Number.isFinite).sort((a, b) => a - b);
  return nn.length ? nn[Math.floor(nn.length / 2)] : 0;
}

export type Alignment = { map: KeyboardMap; fits: Partial<Record<Half, Sim>>; anchorsUsed: number };

/**
 * Move `base` so the anchored keys land where they were clicked. Each anchor pairs with the nearest
 * position of its key (a key can be mapped twice). Halves with no anchors stay put.
 */
export function alignMap(base: KeyboardMap, anchors: Anchor[]): Alignment {
  const pitch = mapPitch(base);
  const pairs: Partial<Record<Half, { src: [number, number][]; dst: [number, number][] }>> = {};
  let used = 0;
  for (const a of anchors) {
    let best: MappedKey | null = null;
    let bd = Infinity;
    for (const k of base.keys) {
      const d = k.code === a.code ? Math.hypot(k.x - a.x, k.y - a.y) : Infinity;
      if (d < bd) [best, bd] = [k, d];
    }
    if (!best) continue;
    const h = halfOf(base, best);
    (pairs[h] ??= { src: [], dst: [] }).src.push([best.x, best.y]);
    pairs[h].dst.push([a.x, a.y]);
    used++;
  }
  const fits: Partial<Record<Half, Sim>> = {};
  for (const [h, p] of Object.entries(pairs) as [Half, { src: [number, number][]; dst: [number, number][] }][]) {
    fits[h] = fitSim(p.src, p.dst, pitch * 1.5);
  }
  const keys = base.keys.map((k) => {
    const t = fits[halfOf(base, k)];
    if (!t) return k;
    const [x, y] = applySim(t, k.x, k.y);
    return { ...k, x: Math.round(x * 10) / 10, y: Math.round(y * 10) / 10 };
  });
  return { map: { ...base, keys, updated_at: new Date().toISOString() }, fits, anchorsUsed: used };
}
