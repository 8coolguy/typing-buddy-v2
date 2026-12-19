import { useCallback, useEffect, useMemo, useRef, useState } from "react";
import { FINGER_LABEL, type Finger } from "../lib/fingers";
import { BONES, FINGER_COLORS, FINGERTIPS, type HandModel, fingerOf } from "../lib/handModel";
import {
  type HandResult, type HandSide, type Point, type Presser, estimateHand, findPresser, initialBoxes,
} from "../lib/handPose";
import { type KeyboardMap, scaledPositions } from "../lib/keyboardMap";

/** One corrected key-press frame, stored in labels.json `keypoints` (raw video pixels). */
export interface KeypointLabel {
  status: "ok" | "unusable";
  frame_size: [number, number];
  /** x, y, v per joint (MediaPipe order); v = 1 confirmed visible, 0 hidden / not sure. */
  hands: { hand: HandSide; points: [number, number, number][] }[];
  /** The fingertip on the pressed key, if known. */
  presser: { finger: Finger | null; x: number; y: number } | null;
}

const MIN_CONF = 0.15;
const HIT_PX = 12;

interface Props {
  video: HTMLVideoElement | null;
  eventIndex: number;
  tMs: number;
  code: string;
  fingerLabel: Finger | null;
  map: KeyboardMap | null;
  rawLeftIsUserRight: boolean;
  mirrored: boolean;
  model: HandModel | null;
  saved: KeypointLabel | undefined;
  onSave: (label: KeypointLabel | null) => void;
}

/**
 * Overlay on the Label tool's video: the model's 21 points per hand at the key-press frame, which you
 * drag to correct. Enter saves (and moves on), p puts the pressing fingertip on the key, m re-runs the
 * model, u marks the frame unusable, ⌫ clears. Right-click a point to mark it hidden / unsure.
 */
export function KeypointEditor(p: Props) {
  const { video, eventIndex, tMs, code, fingerLabel, map, rawLeftIsUserRight, mirrored, model, saved, onSave } = p;
  const canvasRef = useRef<HTMLCanvasElement>(null);
  // The Label tool keys this component by key press, so state starts fresh (from the saved label) each time.
  const [hands, setHands] = useState<HandResult[]>(() => (saved?.status === "ok" ? fromSaved(saved) : []));
  const [hidden, setHidden] = useState<Record<HandSide, boolean>>(() => ({
    left: saved?.status === "ok" ? !saved.hands.some((h) => h.hand === "left") : false,
    right: saved?.status === "ok" ? !saved.hands.some((h) => h.hand === "right") : false,
  }));
  const [busy, setBusy] = useState(false);
  const [status, setStatus] = useState(saved ? (saved.status === "ok" ? "saved" : "marked unusable") : "");
  const drag = useRef<{ h: number; j: number } | null>(null);

  const vw = video?.videoWidth || 1;
  const vh = video?.videoHeight || 1;
  const keys = useMemo(() => (map ? scaledPositions(map, code, vw, vh) : []), [map, code, vw, vh]);
  const presser: Presser | null = hands.length ? findPresser(hands.filter((r) => !hidden[r.hand]), keys, fingerLabel) : null;

  const runModel = useCallback(async () => {
    if (!video || !model || !video.videoWidth) return;
    setBusy(true);
    setStatus("running the model…");
    try {
      const boxes = initialBoxes(map, video.videoWidth, video.videoHeight, rawLeftIsUserRight);
      const out: HandResult[] = [];
      for (const side of ["left", "right"] as const) out.push(await estimateHand(model, video, boxes[side], side));
      setHands(out);
      setHidden({ left: out[0].score < MIN_CONF, right: out[1].score < MIN_CONF });
      setStatus("");
    } catch (e) {
      setStatus(`model failed: ${(e as Error).message}`);
    } finally {
      setBusy(false);
    }
  }, [video, model, map, rawLeftIsUserRight]);

  // Unlabelled key press: run the model once the video has reached its frame.
  useEffect(() => {
    if (!video || !model || saved) return;
    const atFrame = () => Math.abs(video.currentTime * 1000 - tMs) < 2 && !video.seeking && video.readyState >= 2;
    const go = () => {
      if (!atFrame()) return;
      video.removeEventListener("seeked", go);
      void runModel();
    };
    video.addEventListener("seeked", go);
    const id = setTimeout(go, 0); // already parked on the frame (no seek coming)
    return () => {
      clearTimeout(id);
      video.removeEventListener("seeked", go);
    };
  }, [eventIndex, saved, video, model, tMs, runModel]);

  // Draw.
  useEffect(() => {
    const c = canvasRef.current;
    if (!c || !video) return;
    const [w, h] = [vw, vh];
    c.width = w;
    c.height = h;
    const ctx = c.getContext("2d")!;
    ctx.clearRect(0, 0, w, h);
    const s = Math.max(1, w / 900);
    for (const k of keys) {
      ctx.save();
      ctx.translate(k.x, k.y);
      ctx.rotate(Math.PI / 4);
      ctx.strokeStyle = "#fff";
      ctx.lineWidth = 3 * s;
      ctx.strokeRect(-8 * s, -8 * s, 16 * s, 16 * s);
      ctx.restore();
    }
    hands.forEach((r) => {
      if (hidden[r.hand]) return;
      const pts = r.points;
      const vis = (pt: Point) => pt.conf >= MIN_CONF;
      ctx.lineWidth = 2.5 * s;
      for (const [a, b] of BONES) {
        if (!vis(pts[a]) || !vis(pts[b])) continue;
        ctx.strokeStyle = FINGER_COLORS[fingerOf(b)] + "aa";
        ctx.beginPath();
        ctx.moveTo(pts[a].x, pts[a].y);
        ctx.lineTo(pts[b].x, pts[b].y);
        ctx.stroke();
      }
      pts.forEach((pt, j) => {
        const isPresser = presser?.hand === r.hand && presser.joint === j;
        ctx.beginPath();
        ctx.arc(pt.x, pt.y, (FINGERTIPS.includes(j) ? 7 : 4.5) * s, 0, Math.PI * 2);
        ctx.fillStyle = !vis(pt) ? "rgba(255,255,255,0.25)" : j === 0 ? "#fff" : FINGER_COLORS[fingerOf(j)];
        ctx.fill();
        ctx.lineWidth = (isPresser ? 3 : 1.5) * s;
        ctx.strokeStyle = isPresser ? "#fff" : "#000";
        ctx.stroke();
      });
    });
  }, [hands, hidden, presser?.joint, presser?.hand, keys, video, vw, vh]);

  function toVideo(e: React.PointerEvent | React.MouseEvent) {
    const c = canvasRef.current!;
    const r = c.getBoundingClientRect();
    const sc = Math.min(r.width / c.width, r.height / c.height);
    const ox = (r.width - c.width * sc) / 2;
    const oy = (r.height - c.height * sc) / 2;
    let dx = e.clientX - r.left;
    if (mirrored) dx = r.width - dx;
    return { x: (dx - ox) / sc, y: (e.clientY - r.top - oy) / sc, px: 1 / sc };
  }
  function hit(x: number, y: number, px: number) {
    let best: { h: number; j: number } | null = null;
    let bd = HIT_PX * px;
    hands.forEach((r, h) => {
      if (hidden[r.hand]) return;
      r.points.forEach((pt, j) => {
        const d = Math.hypot(pt.x - x, pt.y - y);
        if (d < bd) [best, bd] = [{ h, j }, d];
      });
    });
    return best as { h: number; j: number } | null;
  }
  const setPoint = (h: number, j: number, pt: Partial<Point>) =>
    setHands((all) => all.map((r, i) => (i !== h ? r : { ...r, points: r.points.map((q, k) => (k === j ? { ...q, ...pt } : q)) })));

  function save(statusValue: "ok" | "unusable") {
    if (statusValue === "unusable") {
      onSave({ status: "unusable", frame_size: [vw, vh], hands: [], presser: null });
      return;
    }
    const kept = hands.filter((r) => !hidden[r.hand]);
    if (!kept.length) {
      setStatus(model ? "no hand points to save: re-run the model (m), show a hand, or mark the frame unusable (u)" : "waiting for the model…");
      return;
    }
    onSave({
      status: "ok",
      frame_size: [vw, vh],
      hands: kept.map((r) => ({ hand: r.hand, points: r.points.map((q) => [round(q.x), round(q.y), q.conf >= MIN_CONF ? 1 : 0]) })),
      presser: presser?.hand && presser.joint !== null
        ? { finger: presser.finger, ...(() => { const q = kept.find((r) => r.hand === presser.hand)?.points[presser.joint!]; return { x: round(q?.x ?? 0), y: round(q?.y ?? 0) }; })() }
        : null,
    });
  }

  /** Move the pressing fingertip onto the key (the labelled finger, else the nearest clear fingertip). */
  function snap() {
    if (!presser?.key || !presser.hand || presser.joint === null) {
      setStatus(fingerLabel ? "that hand isn't shown" : "no clear pressing fingertip: label the finger (a s d f v / n j k l ;) first");
      return;
    }
    const h = hands.findIndex((r) => r.hand === presser.hand);
    if (h >= 0) setPoint(h, presser.joint, { x: presser.key.x, y: presser.key.y, conf: 1 });
  }

  useEffect(() => {
    const onKey = (e: KeyboardEvent) => {
      if (e.target instanceof HTMLElement && e.target.matches("input, select, textarea")) return;
      if (e.ctrlKey || e.metaKey || e.altKey) return;
      const k = e.key.toLowerCase();
      let handled = true;
      if (k === "enter") save("ok");
      else if (k === "u") save("unusable");
      else if (k === "p") snap();
      else if (k === "m") void runModel();
      else if (k === "backspace" || k === "delete") { onSave(null); void runModel(); }
      else handled = false;
      if (handled) e.preventDefault();
    };
    window.addEventListener("keydown", onKey);
    return () => window.removeEventListener("keydown", onKey);
  });

  const presserText = presser?.finger
    ? `${FINGER_LABEL[presser.finger]}${fingerLabel ? " (your label)" : " (nearest fingertip)"}`
    : "unclear: label the finger to set it";

  return (
    <>
      <canvas
        ref={canvasRef}
        className={`kp-canvas ${mirrored ? "mirrored" : ""}`}
        onPointerDown={(e) => {
          if (e.button !== 0) return;
          const q = toVideo(e);
          const t = hit(q.x, q.y, q.px);
          if (t) { drag.current = t; (e.target as Element).setPointerCapture(e.pointerId); }
        }}
        onPointerMove={(e) => {
          const t = drag.current;
          if (!t) return;
          const q = toVideo(e);
          setPoint(t.h, t.j, { x: q.x, y: q.y, conf: 1 });
        }}
        onPointerUp={() => (drag.current = null)}
        onContextMenu={(e) => {
          e.preventDefault();
          const q = toVideo(e);
          const t = hit(q.x, q.y, q.px);
          if (t) setPoint(t.h, t.j, { conf: hands[t.h].points[t.j].conf >= MIN_CONF ? 0 : 1 });
        }}
      />
      <div className="kp-bar small">
        <span>
          {busy ? "running the model…" : !model && !saved ? "waiting for the model…"
            : status || (map ? `pressed: ${presserText}` : "no keyboard map: load one to snap tips to keys")}
        </span>
        {(["left", "right"] as const).map((side) => (
          <label key={side} className="check">
            <input type="checkbox" checked={!hidden[side]} onChange={(e) => setHidden((x) => ({ ...x, [side]: !e.target.checked }))} />
            {side} hand
          </label>
        ))}
      </div>
    </>
  );
}

function fromSaved(saved: KeypointLabel): HandResult[] {
  return saved.hands.map((h) => ({
    hand: h.hand, score: 1, box: { cx: 0, cy: 0, side: 1, angle: 0 },
    points: h.points.map(([x, y, v]) => ({ x, y, conf: v > 0 ? 1 : 0 })),
  }));
}

function round(x: number) {
  return Math.round(x * 10) / 10;
}

