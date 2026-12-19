// The webgpu bundle contains both the WebGPU and the WASM (CPU) backends.
import * as ort from "onnxruntime-web/webgpu";

// Must match ml/tbml/data.py: RGB crop, ImageNet normalisation, NCHW, stride-4 heatmaps.
// The crop size is read from the model (192 for the current exports).
export const DEFAULT_INPUT_SIZE = 192;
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
  x: number; // 0..1 across the crop
  y: number;
  conf: number;
}

export type Backend = "webgpu" | "wasm";
export type BackendPref = "auto" | Backend;
export interface HandModel {
  session: ort.InferenceSession;
  size: number; // square input crop size in pixels
  backend: Backend;
}

const PREF_KEY = "tb2-backend";
export const getBackendPref = (): BackendPref => (localStorage.getItem(PREF_KEY) as BackendPref) || "auto";
/** The backend is fixed per page load (the WASM worker can't be switched on later), so this reloads. */
export function setBackendPref(p: BackendPref) {
  localStorage.setItem(PREF_KEY, p);
  location.reload();
}

let chosen: Promise<Backend> | null = null;
/**
 * WebGPU when there's a real GPU adapter; otherwise WASM on the CPU, run in a worker ("proxy") so
 * inference doesn't block the page (without it the page can't draw at all while the model runs).
 */
export function backend(): Promise<Backend> {
  chosen ??= (async () => {
    const pref = getBackendPref();
    let b: Backend = "wasm";
    if (pref !== "wasm" && "gpu" in navigator) {
      // Software adapters (SwiftShader) are far slower than the CPU backend.
      const a = await navigator.gpu.requestAdapter().catch(() => null);
      const info = (a?.info ?? {}) as { isFallbackAdapter?: boolean; architecture?: string };
      const software = !a || info.isFallbackAdapter || info.architecture === "swiftshader";
      if (!software || pref === "webgpu") b = "webgpu";
    }
    // Threads need cross-origin isolation (secure context + COOP/COEP headers); otherwise use one.
    ort.env.wasm.numThreads = crossOriginIsolated ? Math.min(4, navigator.hardwareConcurrency || 1) : 1;
    ort.env.wasm.proxy = b === "wasm"; // proxy is WASM-only
    return b;
  })();
  return chosen;
}

export async function loadModel(source: string | ArrayBuffer): Promise<HandModel> {
  const b = await backend();
  const opts: ort.InferenceSession.SessionOptions = { executionProviders: [b] };
  const session = typeof source === "string"
    ? await ort.InferenceSession.create(source, opts)
    : await ort.InferenceSession.create(new Uint8Array(source), opts);
  const meta = session.inputMetadata?.[0];
  const shape = meta && meta.isTensor ? meta.shape : [];
  const size = typeof shape[2] === "number" ? shape[2] : DEFAULT_INPUT_SIZE;
  return { session, size, backend: b };
}

/** RGBA pixels of size x size crops -> one normalised NCHW float tensor (batch = crops). */
export function toTensor(crops: Uint8ClampedArray[], size: number): ort.Tensor {
  const n = size * size;
  const data = new Float32Array(crops.length * 3 * n);
  crops.forEach((rgba, b) => {
    const base = b * 3 * n;
    for (let i = 0; i < n; i++) {
      for (let c = 0; c < 3; c++) data[base + c * n + i] = (rgba[i * 4 + c] / 255 - MEAN[c]) / STD[c];
    }
  });
  return new ort.Tensor("float32", data, [crops.length, 3, size, size]);
}

/** Argmax + quarter-pixel shift toward the higher neighbour (same as tbml.data.decode_heatmaps). */
export function decodeHeatmaps(hm: Float32Array, joints: number, h: number, w: number, size: number): Keypoint[] {
  const stride = size / w;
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
    // Input-pixel coordinate (pixel-centre convention), then normalised to 0..1 of the crop.
    const px = (fx + 0.5) * stride - 0.5;
    const py = (fy + 0.5) * stride - 0.5;
    out.push({ x: (px + 0.5) / size, y: (py + 0.5) / size, conf: hm[off + best] });
  }
  return out;
}

/** Run the model on one or more crops in a single batch; returns keypoints per crop. */
export async function runModel(model: HandModel, crops: Uint8ClampedArray[]): Promise<Keypoint[][]> {
  const { session, size } = model;
  const feeds = { [session.inputNames[0]]: toTensor(crops, size) };
  const result = await session.run(feeds);
  const hm = result[session.outputNames[0]];
  const [batch, joints, h, w] = hm.dims as number[];
  const data = hm.data as Float32Array;
  const per = joints * h * w;
  return Array.from({ length: batch }, (_, b) => decodeHeatmaps(data.subarray(b * per, (b + 1) * per), joints, h, w, size));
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
  const pts = kps.filter((k) => k.conf >= minConf).map((k) => [roi.x + k.x * roi.side, roi.y + k.y * roi.side]);
  if (pts.length < 12) return null;
  const xs = pts.map((p) => p[0]);
  const ys = pts.map((p) => p[1]);
  const [x0, x1, y0, y1] = [Math.min(...xs), Math.max(...xs), Math.min(...ys), Math.max(...ys)];
  const side = Math.max(x1 - x0, y1 - y0, Math.min(w, h) * 0.12) * 1.5;
  return clampRoi((x0 + x1) / 2, (y0 + y1) / 2, side, w, h);
}
