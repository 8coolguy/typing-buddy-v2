// Textbook score: did each key press use the finger touch typing assigns to that key? At every keydown
// the current camera frame is grabbed; a queue runs the fingertip model on it and asks findPresser which
// fingertip is on the pressed key. Each hand is followed from its last pose (one model run) and only
// searched for from scratch (rotations + refinement) when it is lost, so a press costs ~2 runs.
import { FINGER_LABEL, type Finger, fingerForCode } from "./fingers";
import type { HandModel } from "./handModel";
import { type Box, type HandResult, type HandSide, boxFromPoints, estimateHand, findPresser, initialBoxes, poseAt } from "./handPose";
import { type KeyboardMap, scaledPositions } from "./keyboardMap";

const MIN_CONF = 0.15;
/** A followed hand whose score drops below this (or below half its last score) is searched for again. */
const TRACK_MIN = 0.25;
/** Presses waiting beyond this are skipped (scored as "not seen") so results never lag far behind. */
const MAX_BACKLOG = 30;
const SKIP_CODES = new Set(["Backspace", "Enter", "Escape", "Tab", "CapsLock"]);

export interface PressCheck {
  code: string;
  expected: Finger;
  /** Fingertip the camera saw on the key; null = couldn't tell (hand not found, or two fingers equally close). */
  detected: Finger | null;
  /** detected matches expected (any thumb counts for a thumb key); null when not seen. */
  ok: boolean | null;
}

export interface TechniqueSummary {
  /** Presses sent for checking (mapped keys with a textbook finger). */
  checked: number;
  /** Presses the camera attributed to a finger. */
  seen: number;
  correct: number;
  /** correct / seen as a %, or null when nothing was seen. */
  score: number | null;
  /** seen / checked */
  coverage: number;
  pending: number;
  perFinger: Partial<Record<Finger, { seen: number; correct: number }>>;
  /** Most recent wrong-finger press, for live feedback. */
  lastMiss: PressCheck | null;
  /** Wrong-finger presses grouped by key and finger used, most frequent first. */
  misses: { check: PressCheck; count: number }[];
}

export function fingersMatch(expected: Finger, detected: Finger | null): boolean | null {
  if (!detected) return null;
  if (expected.endsWith("thumb") && detected.endsWith("thumb")) return true; // Space with either thumb
  return expected === detected;
}

export function summarize(checks: (PressCheck | null)[], pending = 0): TechniqueSummary {
  const done = checks.filter((c): c is PressCheck => c !== null);
  const seen = done.filter((c) => c.ok !== null);
  const correct = seen.filter((c) => c.ok).length;
  const perFinger: TechniqueSummary["perFinger"] = {};
  for (const c of seen) {
    const f = (perFinger[c.expected] ??= { seen: 0, correct: 0 });
    f.seen++;
    if (c.ok) f.correct++;
  }
  return {
    checked: checks.length,
    seen: seen.length,
    correct,
    score: seen.length ? Math.round((correct / seen.length) * 1000) / 10 : null,
    coverage: checks.length ? seen.length / checks.length : 0,
    pending,
    perFinger,
    lastMiss: [...seen].reverse().find((c) => c.ok === false) ?? null,
    misses: groupMisses(seen),
  };
}

function groupMisses(seen: PressCheck[]) {
  const groups = new Map<string, { check: PressCheck; count: number }>();
  for (const c of seen) {
    if (c.ok !== false) continue;
    const k = `${c.code}|${c.detected}`;
    const g = groups.get(k);
    if (g) g.count++;
    else groups.set(k, { check: c, count: 1 });
  }
  return [...groups.values()].sort((a, b) => b.count - a.count);
}

export function describeMiss(c: PressCheck): string {
  const key = c.code.replace(/^Key|^Digit/, "");
  return `${key}: expected ${FINGER_LABEL[c.expected].toLowerCase()}, saw ${c.detected ? FINGER_LABEL[c.detected].toLowerCase() : "?"}`;
}

export class TechniqueScorer {
  private checks: (PressCheck | null)[] = [];
  private queue: { slot: number; frame: ImageBitmap; code: string; expected: Finger }[] = [];
  private tracked: Record<HandSide, HandResult | null> = { left: null, right: null };
  private running = false;
  private disposed = false;
  private idle: (() => void)[] = [];
  private grabs = 0; // frames being captured (createImageBitmap is async)
  onChange: (() => void) | null = null;

  private model: HandModel;
  private video: HTMLVideoElement;
  private map: KeyboardMap;
  private rawLeftIsUserRight: boolean;

  constructor(model: HandModel, video: HTMLVideoElement, map: KeyboardMap, rawLeftIsUserRight: boolean) {
    this.model = model;
    this.video = video;
    this.map = map;
    this.rawLeftIsUserRight = rawLeftIsUserRight;
  }

  /** Call on keydown. Grabs the current frame right away; the model runs later. */
  press(code: string) {
    if (this.disposed || SKIP_CODES.has(code)) return;
    const expected = fingerForCode(code);
    if (!expected || !this.map.keys.some((k) => k.code === code)) return;
    const v = this.video;
    if (!v.videoWidth || v.readyState < 2) return;
    const slot = this.checks.push(null) - 1;
    this.grabs++;
    createImageBitmap(v).then(
      (frame) => {
        this.grabs--;
        if (this.disposed) return frame.close();
        this.queue.push({ slot, frame, code, expected });
        void this.run();
      },
      () => {
        this.grabs--;
        this.checks[slot] = { code, expected, detected: null, ok: null };
        this.changed();
      },
    );
  }

  summary(): TechniqueSummary {
    return summarize(this.checks, this.queue.length + this.grabs);
  }

  /** Resolves once every press so far has been checked. */
  drain(): Promise<void> {
    if (!this.running && !this.queue.length && !this.grabs) return Promise.resolve();
    return new Promise((res) => this.idle.push(res));
  }

  dispose() {
    this.disposed = true;
    for (const q of this.queue) q.frame.close();
    this.queue = [];
    this.idle.splice(0).forEach((f) => f());
  }

  private changed() {
    this.onChange?.();
    if (!this.running && !this.queue.length && !this.grabs) this.idle.splice(0).forEach((f) => f());
  }

  private async run() {
    if (this.running) return;
    this.running = true;
    try {
      while (this.queue.length && !this.disposed) {
        // Too far behind: give up on the oldest presses rather than report minutes late.
        while (this.queue.length > MAX_BACKLOG) {
          const old = this.queue.shift()!;
          old.frame.close();
          this.checks[old.slot] = { code: old.code, expected: old.expected, detected: null, ok: null };
        }
        const job = this.queue.shift()!;
        try {
          const hands = await this.hands(job.frame);
          const keys = scaledPositions(this.map, job.code, job.frame.width, job.frame.height);
          const visible = hands.filter((h) => h.score >= MIN_CONF);
          const { finger } = findPresser(visible, keys, null, { minConf: MIN_CONF });
          this.checks[job.slot] = { code: job.code, expected: job.expected, detected: finger, ok: fingersMatch(job.expected, finger) };
        } catch {
          this.checks[job.slot] = { code: job.code, expected: job.expected, detected: null, ok: null };
        } finally {
          job.frame.close();
        }
        this.changed();
      }
    } finally {
      this.running = false;
      this.changed();
    }
  }

  private async hands(frame: ImageBitmap): Promise<HandResult[]> {
    const init = initialBoxes(this.map, frame.width, frame.height, this.rawLeftIsUserRight);
    const out: HandResult[] = [];
    for (const side of ["left", "right"] as const) {
      const prev = this.tracked[side];
      let r: HandResult | null = null;
      if (prev && prev.score >= TRACK_MIN) {
        const box: Box | null = boxFromPoints(prev.points, prev.box, MIN_CONF);
        if (box) {
          const next = await poseAt(this.model, frame, box, side);
          if (next.score >= Math.max(TRACK_MIN, prev.score * 0.5)) r = next;
        }
      }
      r ??= await estimateHand(this.model, frame, init[side], side, { refine: 1, minConf: MIN_CONF });
      this.tracked[side] = r.score >= TRACK_MIN ? r : null;
      out.push(r);
    }
    // Both boxes followed onto the same hand: drop the weaker one so it is searched for afresh next time,
    // and don't let it claim fingers this frame.
    const [l, rt] = out;
    if (Math.hypot(l.box.cx - rt.box.cx, l.box.cy - rt.box.cy) < 0.35 * Math.max(l.box.side, rt.box.side)) {
      const weak = l.score < rt.score ? l : rt;
      this.tracked[weak.hand] = null;
      return out.filter((h) => h !== weak);
    }
    return out;
  }
}
