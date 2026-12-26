// Hand pose on a single video frame, without a hand detector: start from a box per hand, try a few
// rotations (a top-down camera can see fingers pointing any way), then re-crop upright around the
// best guess and run the model again. Mirrors ml/tbml/sessions.py, keep the two in step.
import { type Finger, fingerForCode } from "./fingers";
import { FINGERTIPS, type HandModel, type Keypoint, handScore, runModel } from "./handModel";
import type { KeyboardMap } from "./keyboardMap";

/** Square crop: centre and side in frame pixels; angle (deg) rotates the crop so the hand is upright. */
export interface Box { cx: number; cy: number; side: number; angle: number }
/** A frame point: x, y in raw video pixels, conf = heatmap peak (or 1 once a person confirmed it). */
export interface Point { x: number; y: number; conf: number }
export type HandSide = "left" | "right";
export interface HandResult { hand: HandSide; points: Point[]; box: Box; score: number }

const FILL = "rgb(124,116,104)"; // same padding colour as training crops (tbml.data)
export const MARGIN = 1.5; // crop side = 1.5 x hand extent, as in training

export const FINGER_TIP: Record<string, number> = { thumb: 4, index: 8, middle: 12, ring: 16, pinky: 20 };
export const tipOf = (f: Finger) => FINGER_TIP[f.slice(2)];
export const sideOf = (f: Finger): HandSide => (f.startsWith("L_") ? "left" : "right");
export function fingerAt(hand: HandSide, joint: number): Finger | null {
  const name = Object.keys(FINGER_TIP).find((k) => FINGER_TIP[k] === joint);
  return name ? (`${hand === "left" ? "L" : "R"}_${name}` as Finger) : null;
}

/** Crop `box` out of `src` onto a size x size canvas (frame -> crop: scale, rotate by -angle). */
export function drawCrop(ctx: CanvasRenderingContext2D, src: CanvasImageSource, box: Box, size: number) {
  ctx.setTransform(1, 0, 0, 1, 0, 0);
  ctx.fillStyle = FILL;
  ctx.fillRect(0, 0, size, size);
  ctx.translate(size / 2, size / 2);
  ctx.scale(size / box.side, size / box.side);
  ctx.rotate((-box.angle * Math.PI) / 180);
  ctx.translate(-box.cx, -box.cy);
  ctx.drawImage(src, 0, 0);
  ctx.setTransform(1, 0, 0, 1, 0, 0);
}

/** Crop coordinates (0..1) -> frame pixels. */
export function toFrame(k: Keypoint, box: Box): Point {
  const a = (box.angle * Math.PI) / 180;
  const u = (k.x - 0.5) * box.side;
  const v = (k.y - 0.5) * box.side;
  return { x: box.cx + Math.cos(a) * u - Math.sin(a) * v, y: box.cy + Math.sin(a) * u + Math.cos(a) * v, conf: k.conf };
}

/** Upright box around confident points: angle from wrist -> middle knuckle, side = MARGIN x extent. */
export function boxFromPoints(pts: Point[], prev: Box, minConf: number): Box | null {
  const ok = pts.filter((p) => p.conf >= minConf);
  if (ok.length < 8) return null;
  let angle = prev.angle;
  const [w, m] = [pts[0], pts[9]];
  if (w.conf >= minConf && m.conf >= minConf) angle = (Math.atan2(m.x - w.x, -(m.y - w.y)) * 180) / Math.PI;
  const a = (angle * Math.PI) / 180;
  // Extent measured along the box's own (rotated) axes.
  const us = ok.map((p) => Math.cos(a) * p.x + Math.sin(a) * p.y);
  const vs = ok.map((p) => -Math.sin(a) * p.x + Math.cos(a) * p.y);
  const [u0, u1, v0, v1] = [Math.min(...us), Math.max(...us), Math.min(...vs), Math.max(...vs)];
  const uc = (u0 + u1) / 2;
  const vc = (v0 + v1) / 2;
  return {
    cx: Math.cos(a) * uc - Math.sin(a) * vc,
    cy: Math.sin(a) * uc + Math.cos(a) * vc,
    side: Math.max(u1 - u0, v1 - v0, prev.side * 0.25) * MARGIN,
    angle,
  };
}

let cropCanvas: HTMLCanvasElement | null = null;

/** One model run on `box`: the hand's 21 points in frame pixels. */
export async function poseAt(model: HandModel, src: CanvasImageSource, box: Box, hand: HandSide): Promise<HandResult> {
  const size = model.size;
  cropCanvas ??= document.createElement("canvas");
  if (cropCanvas.width !== size) cropCanvas.width = cropCanvas.height = size;
  const ctx = cropCanvas.getContext("2d", { willReadFrequently: true })!;
  drawCrop(ctx, src, box, size);
  const pixels = ctx.getImageData(0, 0, size, size).data; // copied before the next crop reuses the canvas
  const [kps] = await runModel(model, [pixels]);
  return { hand, points: kps.map((k) => toFrame(k, box)), box, score: handScore(kps) };
}

export interface PoseOptions { angles?: number[]; refine?: number; minConf?: number }

/** Best pose for one hand starting from `init` (rotation search, then `refine` upright re-crops). */
export async function estimateHand(
  model: HandModel, src: CanvasImageSource, init: Box, hand: HandSide, opts: PoseOptions = {},
): Promise<HandResult> {
  const { angles = [0, 90, 180, 270], refine = 2, minConf = 0.15 } = opts;
  const run = (box: Box) => poseAt(model, src, box, hand);
  let best: HandResult | null = null;
  for (const angle of angles) {
    const r = await run({ ...init, angle });
    if (!best || r.score > best.score) best = r;
  }
  for (let i = 0; i < refine && best; i++) {
    const box = boxFromPoints(best.points, best.box, minConf);
    if (!box) break;
    const r = await run(box);
    if (r.score < best.score * 0.5) break; // confidence isn't comparable across crops: only reject a lost hand
    best = r;
  }
  return best!;
}

/**
 * Starting box per hand: around the keys that hand types (from the keyboard map), else the left and
 * right parts of the frame. `rawLeftIsUserRight` is true for a mirrored (selfie-style) camera.
 */
export function initialBoxes(map: KeyboardMap | null, w: number, h: number, rawLeftIsUserRight: boolean): Record<HandSide, Box> {
  const fallback = (side: HandSide): Box => {
    const rawLeft = (side === "left") !== rawLeftIsUserRight;
    return { cx: w * (rawLeft ? 0.28 : 0.72), cy: h / 2, side: Math.min(w, h) * 0.55, angle: 0 };
  };
  const out = { left: fallback("left"), right: fallback("right") };
  if (!map) return out;
  const sx = w / map.frame_size[0];
  const sy = h / map.frame_size[1];
  const pitch = keyPitch(map.keys.map((k) => [k.x * sx, k.y * sy]));
  for (const side of ["left", "right"] as const) {
    const keys = map.keys.filter((k) => {
      const f = map.finger_overrides[k.code] ?? fingerForCode(k.code);
      return f && sideOf(f) === side && !f.endsWith("thumb");
    });
    if (keys.length < 3) continue;
    const xs = keys.map((k) => k.x * sx);
    const ys = keys.map((k) => k.y * sy);
    const [x0, x1, y0, y1] = [Math.min(...xs), Math.max(...xs), Math.min(...ys), Math.max(...ys)];
    // At least HAND_PITCHES key widths: a hand (with crop margin) spans that many keys, even when only a
    // few keys are mapped.
    const side_px = Math.max(Math.max(x1 - x0, y1 - y0) * 1.6, HAND_PITCHES * pitch);
    out[side] = { cx: (x0 + x1) / 2, cy: (y0 + y1) / 2, side: side_px, angle: 0 };
  }
  return out;
}

const HAND_PITCHES = 12;

/** Typical distance between neighbouring keys: median nearest-neighbour distance (same as tbml/pose.py). */
export function keyPitch(pts: number[][]): number {
  const nn = pts.map((a) => {
    let best = Infinity;
    for (const b of pts) {
      const d = Math.hypot(a[0] - b[0], a[1] - b[1]);
      if (d >= 1 && d < best) best = d; // < 1 px = same key mapped twice
    }
    return best;
  }).filter(Number.isFinite).sort((a, b) => a - b);
  return nn.length ? (nn.length % 2 ? nn[(nn.length - 1) / 2] : (nn[nn.length / 2 - 1] + nn[nn.length / 2]) / 2) : 0;
}

export interface Presser { finger: Finger | null; hand: HandSide | null; joint: number | null; key: { x: number; y: number } | null; dist: number }

/**
 * Which fingertip pressed the key. With a finger label, that finger (snapped to the nearest position
 * of the key). Otherwise the confident fingertip nearest the key, if it is clearly nearest (the next
 * nearest finger at least `ratio` times further) and within `maxDist` (fraction of the hand box side).
 */
export function findPresser(
  hands: HandResult[], keyPositions: { x: number; y: number }[], label: Finger | null,
  { minConf = 0.15, maxDist = 0.3, ratio = 1.5 } = {},
): Presser {
  const none: Presser = { finger: label, hand: label ? sideOf(label) : null, joint: label ? tipOf(label) : null, key: null, dist: Infinity };
  if (!keyPositions.length) return none;
  const nearestKey = (p: Point) => keyPositions.reduce((b, k) => (Math.hypot(k.x - p.x, k.y - p.y) < Math.hypot(b.x - p.x, b.y - p.y) ? k : b));
  if (label) {
    const h = hands.find((r) => r.hand === sideOf(label));
    const p = h?.points[tipOf(label)];
    const key = p ? nearestKey(p) : keyPositions[0];
    return { ...none, key, dist: p ? Math.hypot(key.x - p.x, key.y - p.y) : Infinity };
  }
  const cands: { hand: HandResult; joint: number; key: { x: number; y: number }; d: number }[] = [];
  for (const h of hands) {
    for (const j of FINGERTIPS) {
      const p = h.points[j];
      if (p.conf < minConf) continue;
      const key = nearestKey(p);
      cands.push({ hand: h, joint: j, key, d: Math.hypot(key.x - p.x, key.y - p.y) / h.box.side });
    }
  }
  cands.sort((a, b) => a.d - b.d);
  const [c1, c2] = cands;
  if (!c1 || c1.d > maxDist || (c2 && c2.d < c1.d * ratio)) return none;
  return { finger: fingerAt(c1.hand.hand, c1.joint), hand: c1.hand.hand, joint: c1.joint, key: c1.key, dist: c1.d };
}
