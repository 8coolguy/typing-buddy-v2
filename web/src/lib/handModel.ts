import * as ort from "onnxruntime-web";

// Must match ml/tbml/data.py: 192-px RGB crop, ImageNet normalisation, NCHW, stride-4 heatmaps.
export const INPUT_SIZE = 192;
const MEAN = [0.485, 0.456, 0.406];
const STD = [0.229, 0.224, 0.225];

// MediaPipe joint order: 0 wrist, then 4 joints per finger (thumb, index, middle, ring, pinky).
export const FINGERTIPS = [4, 8, 12, 16, 20];
export const FINGER_NAMES = ["thumb", "index", "middle", "ring", "pinky"];
export const FINGER_COLORS = ["#ff6b6b", "#ffb84d", "#ffe066", "#5ce08a", "#7cc4ff"];
export const BONES: [number, number][] = [];
for (let f = 0; f < 5; f++) {
  const base = 1 + f * 4;
  BONES.push([0, base], [base, base + 1], [base + 1, base + 2], [base + 2, base + 3]);
}
export const fingerOf = (joint: number) => (joint === 0 ? -1 : Math.floor((joint - 1) / 4));

export interface Keypoint {
  x: number; // crop pixels, 0..INPUT_SIZE
  y: number;
  conf: number;
}

export async function loadModel(source: string | ArrayBuffer): Promise<ort.InferenceSession> {
  // Threads need cross-origin isolation (secure context + COOP/COEP headers); otherwise use one.
  ort.env.wasm.numThreads = crossOriginIsolated ? Math.min(4, navigator.hardwareConcurrency || 1) : 1;
  const opts: ort.InferenceSession.SessionOptions = { executionProviders: ["wasm"] };
  return typeof source === "string"
    ? ort.InferenceSession.create(source, opts)
    : ort.InferenceSession.create(new Uint8Array(source), opts);
}

/** RGBA pixels of INPUT_SIZE x INPUT_SIZE crops -> one normalised NCHW float tensor (batch = crops). */
export function toTensor(crops: Uint8ClampedArray[]): ort.Tensor {
  const n = INPUT_SIZE * INPUT_SIZE;
  const data = new Float32Array(crops.length * 3 * n);
  crops.forEach((rgba, b) => {
    const base = b * 3 * n;
    for (let i = 0; i < n; i++) {
      for (let c = 0; c < 3; c++) data[base + c * n + i] = (rgba[i * 4 + c] / 255 - MEAN[c]) / STD[c];
    }
  });
  return new ort.Tensor("float32", data, [crops.length, 3, INPUT_SIZE, INPUT_SIZE]);
}

/** Argmax + quarter-pixel shift toward the higher neighbour (same as tbml.data.decode_heatmaps). */
export function decodeHeatmaps(hm: Float32Array, joints: number, h: number, w: number): Keypoint[] {
  const stride = INPUT_SIZE / w;
  const out: Keypoint[] = [];
  for (let j = 0; j < joints; j++) {
    const off = j * h * w;
    let best = 0;
    for (let i = 1; i < h * w; i++) if (hm[off + i] > hm[off + best]) best = i;
    const y = Math.floor(best / w);
    const x = best % w;
    const at = (yy: number, xx: number) =>
      hm[off + Math.min(h - 1, Math.max(0, yy)) * w + Math.min(w - 1, Math.max(0, xx))];
    const fx = x + 0.25 * Math.sign(at(y, x + 1) - at(y, x - 1));
    const fy = y + 0.25 * Math.sign(at(y + 1, x) - at(y - 1, x));
    out.push({ x: (fx + 0.5) * stride - 0.5, y: (fy + 0.5) * stride - 0.5, conf: hm[off + best] });
  }
  return out;
}

/** Run the model on one or more crops in a single batch; returns keypoints per crop. */
export async function runModel(session: ort.InferenceSession, crops: Uint8ClampedArray[]): Promise<Keypoint[][]> {
  const feeds = { [session.inputNames[0]]: toTensor(crops) };
  const result = await session.run(feeds);
  const hm = result[session.outputNames[0]];
  const [batch, joints, h, w] = hm.dims as number[];
  const data = hm.data as Float32Array;
  const per = joints * h * w;
  return Array.from({ length: batch }, (_, b) => decodeHeatmaps(data.subarray(b * per, (b + 1) * per), joints, h, w));
}

export interface Roi { x: number; y: number; side: number }

/** Square box the model sees, in video pixels, kept inside the frame. */
export function clampRoi(cx: number, cy: number, side: number, w: number, h: number, xRange?: [number, number]): Roi {
  side = Math.min(side, w, h);
  if (xRange) cx = Math.min(Math.max(cx, xRange[0]), xRange[1]); // keep the box centre in its zone
  const x = Math.min(Math.max(cx - side / 2, 0), w - side);
  const y = Math.min(Math.max(cy - side / 2, 0), h - side);
  return { x, y, side };
}

/** Mean heatmap peak over all joints: a rough "is there a hand in the box" score. */
export const handScore = (kps: Keypoint[]) => kps.reduce((a, k) => a + k.conf, 0) / kps.length;

/**
 * Box for the next frame from this frame's keypoints: centred on the hand, 1.5x its extent,
 * which is how training crops were made (tbml.data: keypoint box * margin 1.5).
 */
export function roiFromKeypoints(kps: Keypoint[], roi: Roi, minConf: number, w: number, h: number): Roi | null {
  const s = roi.side / INPUT_SIZE;
  const pts = kps.filter((k) => k.conf >= minConf).map((k) => [roi.x + (k.x + 0.5) * s, roi.y + (k.y + 0.5) * s]);
  if (pts.length < 12) return null;
  const xs = pts.map((p) => p[0]);
  const ys = pts.map((p) => p[1]);
  const [x0, x1, y0, y1] = [Math.min(...xs), Math.max(...xs), Math.min(...ys), Math.max(...ys)];
  const side = Math.max(x1 - x0, y1 - y0, Math.min(w, h) * 0.12) * 1.5;
  return clampRoi((x0 + x1) / 2, (y0 + y1) / 2, side, w, h);
}
