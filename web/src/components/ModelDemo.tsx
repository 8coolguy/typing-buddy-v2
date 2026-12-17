import type { InferenceSession } from "onnxruntime-web";
import { useEffect, useRef, useState } from "react";
import {
  BONES, FINGER_COLORS, FINGER_NAMES, FINGERTIPS, INPUT_SIZE, type Keypoint, fingerOf, loadModel, runModel,
} from "../lib/handModel";

const DEFAULT_MODEL = "/models/fingertips.onnx";

interface Roi { x: number; y: number; side: number }

export function ModelDemo() {
  const [session, setSession] = useState<InferenceSession | null>(null);
  const [modelName, setModelName] = useState("");
  const [modelError, setModelError] = useState("");
  const [stream, setStream] = useState<MediaStream | null>(null);
  const [camError, setCamError] = useState("");
  const [boxSize, setBoxSize] = useState(0.6);
  const [minConf, setMinConf] = useState(0.15);
  const [mirror, setMirror] = useState(true);
  const [skeleton, setSkeleton] = useState(true);
  const [paused, setPaused] = useState(false);
  const [stats, setStats] = useState({ ms: 0, fps: 0 });

  const videoRef = useRef<HTMLVideoElement>(null);
  const canvasRef = useRef<HTMLCanvasElement>(null);
  const settings = useRef({ boxSize, minConf, skeleton, paused });
  useEffect(() => {
    settings.current = { boxSize, minConf, skeleton, paused };
  }, [boxSize, minConf, skeleton, paused]);

  // Try the bundled model on load; the user can also pick any exported .onnx file.
  useEffect(() => {
    let cancelled = false;
    loadModel(DEFAULT_MODEL)
      .then((s) => {
        if (cancelled) return;
        setSession(s);
        setModelName("fingertips.onnx (bundled)");
      })
      .catch(() => {
        if (!cancelled) setModelError("No bundled model found. Run `npm run copy-model`, or pick an .onnx file.");
      });
    return () => { cancelled = true; };
  }, []);

  async function pickModel(file: File) {
    try {
      setModelError("");
      setSession(await loadModel(await file.arrayBuffer()));
      setModelName(file.name);
    } catch (e) {
      setModelError(`Could not load ${file.name}: ${(e as Error).message}`);
    }
  }

  async function startCamera() {
    try {
      setCamError("");
      const s = await navigator.mediaDevices.getUserMedia({
        video: { width: { ideal: 1280 }, height: { ideal: 720 } }, audio: false,
      });
      setStream(s);
    } catch (e) {
      setCamError(
        window.isSecureContext
          ? `Camera unavailable: ${(e as Error).message}`
          : "The camera needs localhost or https. Open this page through an SSH tunnel to localhost.",
      );
    }
  }

  function stopCamera() {
    stream?.getTracks().forEach((t) => t.stop());
    setStream(null);
  }

  useEffect(() => {
    if (videoRef.current) videoRef.current.srcObject = stream;
  }, [stream]);

  // Render + inference loop. Inference runs whenever the previous one finished; drawing runs every frame.
  useEffect(() => {
    if (!stream || !session) return;
    const video = videoRef.current!;
    const canvas = canvasRef.current!;
    const ctx = canvas.getContext("2d")!;
    const crop = document.createElement("canvas");
    crop.width = crop.height = INPUT_SIZE;
    const cropCtx = crop.getContext("2d", { willReadFrequently: true })!;

    let raf = 0;
    let busy = false;
    let stopped = false;
    let last: { kps: Keypoint[]; roi: Roi } | null = null;
    let frames = 0;
    let fpsStart = performance.now();
    let lastMs = 0;

    const roiFor = (w: number, h: number): Roi => {
      const side = Math.min(w, h) * settings.current.boxSize;
      return { x: (w - side) / 2, y: (h - side) / 2, side };
    };

    const infer = async (roi: Roi) => {
      busy = true;
      cropCtx.drawImage(video, roi.x, roi.y, roi.side, roi.side, 0, 0, INPUT_SIZE, INPUT_SIZE);
      const pixels = cropCtx.getImageData(0, 0, INPUT_SIZE, INPUT_SIZE).data;
      const t0 = performance.now();
      try {
        const kps = await runModel(session, pixels);
        lastMs = performance.now() - t0;
        if (!stopped) last = { kps, roi };
        frames++;
      } finally {
        busy = false;
      }
    };

    const draw = () => {
      raf = requestAnimationFrame(draw);
      const w = video.videoWidth;
      const h = video.videoHeight;
      if (!w || !h) return;
      if (canvas.width !== w) canvas.width = w;
      if (canvas.height !== h) canvas.height = h;
      const roi = roiFor(w, h);
      const { minConf: thr, skeleton: bones, paused: hold } = settings.current;
      if (!busy && !hold) void infer(roi);

      ctx.drawImage(video, 0, 0, w, h);
      // Dim everything outside the box the model sees.
      ctx.fillStyle = "rgba(0,0,0,0.45)";
      ctx.fillRect(0, 0, w, roi.y);
      ctx.fillRect(0, roi.y + roi.side, w, h - roi.y - roi.side);
      ctx.fillRect(0, roi.y, roi.x, roi.side);
      ctx.fillRect(roi.x + roi.side, roi.y, w - roi.x - roi.side, roi.side);
      ctx.strokeStyle = "rgba(124,196,255,0.9)";
      ctx.lineWidth = 2;
      ctx.strokeRect(roi.x, roi.y, roi.side, roi.side);

      if (last) {
        const s = last.roi.side / INPUT_SIZE;
        const pt = (k: Keypoint) => [last!.roi.x + (k.x + 0.5) * s, last!.roi.y + (k.y + 0.5) * s];
        const kps = last.kps;
        if (bones) {
          ctx.lineWidth = 3;
          for (const [a, b] of BONES) {
            if (kps[a].conf < thr || kps[b].conf < thr) continue;
            const [ax, ay] = pt(kps[a]);
            const [bx, by] = pt(kps[b]);
            ctx.strokeStyle = FINGER_COLORS[fingerOf(b)] + "99";
            ctx.beginPath();
            ctx.moveTo(ax, ay);
            ctx.lineTo(bx, by);
            ctx.stroke();
          }
        }
        kps.forEach((k, j) => {
          if (k.conf < thr) return;
          const tip = FINGERTIPS.includes(j);
          if (!bones && !tip) return;
          const [x, y] = pt(k);
          ctx.fillStyle = j === 0 ? "#ffffff" : FINGER_COLORS[fingerOf(j)];
          ctx.beginPath();
          ctx.arc(x, y, tip ? 9 : 4, 0, Math.PI * 2);
          ctx.fill();
          if (tip) {
            ctx.strokeStyle = "#000";
            ctx.lineWidth = 2;
            ctx.stroke();
          }
        });
      }

      const now = performance.now();
      if (now - fpsStart > 1000) {
        setStats({ ms: lastMs, fps: (frames * 1000) / (now - fpsStart) });
        frames = 0;
        fpsStart = now;
      }
    };
    raf = requestAnimationFrame(draw);
    return () => {
      stopped = true;
      cancelAnimationFrame(raf);
    };
  }, [stream, session]);

  useEffect(() => () => stream?.getTracks().forEach((t) => t.stop()), [stream]);

  return (
    <div className="label-layout">
      <div className="panel">
        <div className="label-video demo-video">
          <video ref={videoRef} autoPlay playsInline muted className="hidden-video" />
          {stream ? (
            <canvas ref={canvasRef} className={mirror ? "mirrored" : ""} />
          ) : (
            <div className="demo-empty muted">Turn on the camera to try the model.</div>
          )}
          {stream && session && (
            <div className="overlay">
              {stats.fps.toFixed(1)} fps · {stats.ms.toFixed(1)} ms/inference
            </div>
          )}
        </div>
        <p className="muted small">
          Hold one hand inside the blue box so it fills roughly two-thirds of it, palm toward or away from the
          camera. The model only sees what's inside the box: it has no hand detector yet.
        </p>
      </div>

      <div className="label-side panel">
        <div className="field">
          Model
          <span className="small">{modelName || "none loaded"}</span>
          <label className="filebtn">
            Load .onnx…
            <input type="file" accept=".onnx" hidden onChange={(e) => e.target.files?.[0] && pickModel(e.target.files[0])} />
          </label>
          {modelError && <span className="error small">{modelError}</span>}
        </div>

        <div className="row">
          {stream ? (
            <button onClick={stopCamera}>Camera off</button>
          ) : (
            <button className="primary" onClick={startCamera}>Camera on</button>
          )}
          <button onClick={() => setPaused((p) => !p)} disabled={!stream}>{paused ? "Resume" : "Freeze"}</button>
        </div>
        {camError && <span className="error small">{camError}</span>}

        <label className="field">
          Box size: {Math.round(boxSize * 100)}% of frame height
          <input type="range" min={0.25} max={1} step={0.05} value={boxSize} onChange={(e) => setBoxSize(+e.target.value)} />
        </label>
        <label className="field">
          Hide points below confidence {minConf.toFixed(2)}
          <input type="range" min={0} max={0.8} step={0.01} value={minConf} onChange={(e) => setMinConf(+e.target.value)} />
        </label>
        <label className="check"><input type="checkbox" checked={mirror} onChange={(e) => setMirror(e.target.checked)} /> Mirror view</label>
        <label className="check"><input type="checkbox" checked={skeleton} onChange={(e) => setSkeleton(e.target.checked)} /> Show all joints (off = fingertips only)</label>

        <ul className="legend">
          {FINGER_NAMES.map((n, i) => (
            <li key={n}><span className="swatch" style={{ background: FINGER_COLORS[i] }} /> {n}</li>
          ))}
        </ul>
        <p className="muted small">
          This is the CPU test model (about 48% of fingertips named correctly on held-out data), so expect
          neighbouring fingers to swap or two tips to land on the same finger.
        </p>
      </div>
    </div>
  );
}
