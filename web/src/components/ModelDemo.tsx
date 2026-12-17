import type { InferenceSession } from "onnxruntime-web";
import { useEffect, useRef, useState } from "react";
import {
  BONES, FINGER_COLORS, FINGER_NAMES, FINGERTIPS, INPUT_SIZE, type Keypoint, type Roi,
  clampRoi, fingerOf, handScore, loadModel, roiFromKeypoints, runModel,
} from "../lib/handModel";

const DEFAULT_MODEL = "/models/fingertips.onnx";
const LOST_AFTER = 8; // frames of low score before a followed box resets to the centre

export function ModelDemo() {
  const [session, setSession] = useState<InferenceSession | null>(null);
  const [modelName, setModelName] = useState("");
  const [modelError, setModelError] = useState("");
  const [stream, setStream] = useState<MediaStream | null>(null);
  const [devices, setDevices] = useState<MediaDeviceInfo[]>([]);
  const [deviceId, setDeviceId] = useState("");
  const [camError, setCamError] = useState("");
  const [boxSize, setBoxSize] = useState(0.6);
  const [minConf, setMinConf] = useState(0.15);
  const [follow, setFollow] = useState(true);
  const [mirror, setMirror] = useState(true);
  const [skeleton, setSkeleton] = useState(true);
  const [paused, setPaused] = useState(false);
  const [stats, setStats] = useState({ ms: 0, fps: 0, score: 0, tracking: false });

  const videoRef = useRef<HTMLVideoElement>(null);
  const canvasRef = useRef<HTMLCanvasElement>(null);
  const settings = useRef({ boxSize, minConf, skeleton, paused, follow });
  useEffect(() => {
    settings.current = { boxSize, minConf, skeleton, paused, follow };
  }, [boxSize, minConf, skeleton, paused, follow]);

  const secure = window.isSecureContext && !!navigator.mediaDevices?.getUserMedia;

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

  async function startCamera(id = deviceId) {
    try {
      setCamError("");
      stream?.getTracks().forEach((t) => t.stop());
      const s = await navigator.mediaDevices.getUserMedia({
        video: { width: { ideal: 1280 }, height: { ideal: 720 }, ...(id ? { deviceId: { exact: id } } : {}) },
        audio: false,
      });
      setStream(s);
      setDeviceId(s.getVideoTracks()[0]?.getSettings().deviceId ?? "");
      const all = await navigator.mediaDevices.enumerateDevices();
      setDevices(all.filter((d) => d.kind === "videoinput"));
    } catch (e) {
      const err = e as DOMException;
      setCamError(
        err.name === "NotAllowedError" ? "Camera permission was denied. Allow it in the address bar's site settings and try again."
          : err.name === "NotFoundError" ? "No camera found."
          : err.name === "NotReadableError" ? "The camera is busy: close other apps or tabs using it (including the Type tab)."
          : `Camera unavailable: ${err.message}`,
      );
    }
  }

  function stopCamera() {
    stream?.getTracks().forEach((t) => t.stop());
    setStream(null);
  }

  useEffect(() => {
    const v = videoRef.current;
    if (!v) return;
    v.srcObject = stream;
    if (stream) void v.play().catch(() => {});
  }, [stream]);

  useEffect(() => () => stream?.getTracks().forEach((t) => t.stop()), [stream]);

  // Overlay loop: the <video> shows the camera itself; the canvas on top draws the box and keypoints.
  // Inference runs whenever the previous one finished (and only when a model is loaded).
  useEffect(() => {
    if (!stream) return;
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
    let tracked: Roi | null = null;
    let lost = 0;
    let frames = 0;
    let fpsStart = performance.now();
    let lastMs = 0;

    const centreRoi = (w: number, h: number) => {
      const side = Math.min(w, h) * settings.current.boxSize;
      return clampRoi(w / 2, h / 2, side, w, h);
    };

    const infer = async (roi: Roi, w: number, h: number) => {
      if (!session) return;
      busy = true;
      cropCtx.drawImage(video, roi.x, roi.y, roi.side, roi.side, 0, 0, INPUT_SIZE, INPUT_SIZE);
      const pixels = cropCtx.getImageData(0, 0, INPUT_SIZE, INPUT_SIZE).data;
      const t0 = performance.now();
      try {
        const kps = await runModel(session, pixels);
        lastMs = performance.now() - t0;
        if (stopped) return;
        last = { kps, roi };
        frames++;
        const { follow: on, minConf: thr } = settings.current;
        const next = on && handScore(kps) >= Math.max(thr, 0.2) ? roiFromKeypoints(kps, roi, thr, w, h) : null;
        if (next) {
          // Smooth so the box doesn't jitter frame to frame.
          const a = tracked ? 0.5 : 1;
          const p = tracked ?? next;
          tracked = clampRoi(
            p.x + p.side / 2 + a * (next.x + next.side / 2 - p.x - p.side / 2),
            p.y + p.side / 2 + a * (next.y + next.side / 2 - p.y - p.side / 2),
            p.side + a * (next.side - p.side), w, h,
          );
          lost = 0;
        } else if (++lost >= LOST_AFTER || !on) {
          tracked = null;
        }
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
      const roi = tracked ?? centreRoi(w, h);
      const { minConf: thr, skeleton: bones, paused: hold } = settings.current;
      if (!busy && !hold) void infer(roi, w, h);

      ctx.clearRect(0, 0, w, h);
      // Dim everything outside the box the model sees.
      ctx.fillStyle = "rgba(0,0,0,0.45)";
      ctx.fillRect(0, 0, w, roi.y);
      ctx.fillRect(0, roi.y + roi.side, w, h - roi.y - roi.side);
      ctx.fillRect(0, roi.y, roi.x, roi.side);
      ctx.fillRect(roi.x + roi.side, roi.y, w - roi.x - roi.side, roi.side);
      ctx.strokeStyle = tracked ? "rgba(92,224,138,0.95)" : "rgba(124,196,255,0.9)";
      ctx.lineWidth = 3;
      ctx.strokeRect(roi.x, roi.y, roi.side, roi.side);

      if (last && handScore(last.kps) >= thr) {
        const { kps, roi: r } = last;
        const s = r.side / INPUT_SIZE;
        const pt = (k: Keypoint) => [r.x + (k.x + 0.5) * s, r.y + (k.y + 0.5) * s];
        const scale = Math.max(1, w / 900);
        if (bones) {
          ctx.lineWidth = 3 * scale;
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
          ctx.arc(x, y, (tip ? 9 : 4) * scale, 0, Math.PI * 2);
          ctx.fill();
          if (tip) {
            ctx.strokeStyle = "#000";
            ctx.lineWidth = 2 * scale;
            ctx.stroke();
          }
        });
      }

      const now = performance.now();
      if (now - fpsStart > 500) {
        setStats({
          ms: lastMs, fps: (frames * 1000) / (now - fpsStart), score: last ? handScore(last.kps) : 0, tracking: !!tracked,
        });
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

  const httpsUrl = `https://${location.hostname}:5174/#/model`;

  return (
    <div className="label-layout">
      <div className="panel">
        {!secure && (
          <div className="banner error">
            <strong>The camera is blocked on this address.</strong> Browsers only allow the camera on
            {" "}<code>localhost</code> or <code>https://</code>, and this page is plain http at {location.hostname}. Either:
            <ol>
              <li>
                Open <a href={httpsUrl}>{httpsUrl}</a> (needs <code>npm run dev:https</code> running; accept the
                self-signed certificate warning once), or
              </li>
              <li>
                Tunnel it: <code>ssh -L 5173:localhost:5173 {location.hostname}</code>, then open{" "}
                <code>http://localhost:5173/#/model</code>.
              </li>
            </ol>
          </div>
        )}
        <div className="label-video demo-video">
          <div className={`demo-stage ${mirror ? "mirrored" : ""}`}>
            <video ref={videoRef} autoPlay playsInline muted />
            <canvas ref={canvasRef} />
          </div>
          {!stream && <div className="demo-empty muted">Turn on the camera to try the model.</div>}
          {stream && (
            <div className="overlay">
              {session
                ? `${stats.fps.toFixed(1)} fps · ${stats.ms.toFixed(0)} ms · hand ${stats.score.toFixed(2)}${stats.tracking ? " · following" : ""}`
                : "camera on · no model loaded"}
            </div>
          )}
        </div>
        <p className="muted small">
          Put one hand inside the box so it fills most of it. With <em>Follow hand</em> on, the box turns green
          and tracks your hand once the model is confident; if it loses the hand it jumps back to the centre.
          The model has no hand detector yet, so it only ever sees what's inside the box.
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
            <button className="primary" onClick={() => startCamera()} disabled={!secure}>Camera on</button>
          )}
          <button onClick={() => setPaused((p) => !p)} disabled={!stream}>{paused ? "Resume" : "Freeze"}</button>
        </div>
        {devices.length > 1 && (
          <label className="field">
            Camera
            <select value={deviceId} onChange={(e) => { setDeviceId(e.target.value); void startCamera(e.target.value); }}>
              {devices.map((d, i) => <option key={d.deviceId} value={d.deviceId}>{d.label || `Camera ${i + 1}`}</option>)}
            </select>
          </label>
        )}
        {camError && <span className="error small">{camError}</span>}

        <label className="check"><input type="checkbox" checked={follow} onChange={(e) => setFollow(e.target.checked)} /> Follow hand</label>
        <label className="field">
          Starting box size: {Math.round(boxSize * 100)}% of frame height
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
          The bundled model is the small CPU test model (about 48% of fingertips named correctly on held-out data),
          so expect swapped or doubled-up fingertips. Load the Colab model here when it's trained.
        </p>
      </div>
    </div>
  );
}
