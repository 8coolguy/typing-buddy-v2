import { useEffect, useRef, useState } from "react";
import {
  BONES, FINGER_COLORS, FINGER_NAMES, FINGERTIPS, type BackendPref, type HandModel, type Keypoint, type Roi,
  clampRoi, fingerOf, getBackendPref, handScore, loadModel, roiFromKeypoints, runModel, setBackendPref,
} from "../lib/handModel";

const DEFAULT_MODEL = "/models/fingertips.onnx";
const LOST_AFTER = 8; // frames of low score before a followed box resets to the centre

export function ModelDemo() {
  const [session, setSession] = useState<HandModel | null>(null);
  const [modelName, setModelName] = useState("");
  const [modelError, setModelError] = useState("");
  const [stream, setStream] = useState<MediaStream | null>(null);
  const [devices, setDevices] = useState<MediaDeviceInfo[]>([]);
  const [deviceId, setDeviceId] = useState("");
  const [camError, setCamError] = useState("");
  const [hands, setHands] = useState<1 | 2>(2);
  const [boxSize, setBoxSize] = useState(0.5);
  const [minConf, setMinConf] = useState(0.15);
  const [follow, setFollow] = useState(true);
  const [mirror, setMirror] = useState(true);
  const [skeleton, setSkeleton] = useState(true);
  const [paused, setPaused] = useState(false);
  const [stats, setStats] = useState({ ms: 0, fps: 0, scores: [] as number[], tracking: [] as boolean[] });

  const videoRef = useRef<HTMLVideoElement>(null);
  const canvasRef = useRef<HTMLCanvasElement>(null);
  const settings = useRef({ boxSize, minConf, skeleton, paused, follow, hands, mirror });
  useEffect(() => {
    settings.current = { boxSize, minConf, skeleton, paused, follow, hands, mirror };
  }, [boxSize, minConf, skeleton, paused, follow, hands, mirror]);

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

  // Overlay loop: the <video> shows the camera itself; the canvas on top draws the boxes and keypoints.
  // Each hand has a box that starts at a home position and, with Follow on, tracks its hand within its
  // own zone (left / right part of the frame) so both boxes can't lock onto the same hand. Whenever the
  // previous inference has finished, the next hand in turn goes through the model: alternating halves
  // the cost per frame (each hand updates at half the model rate) instead of running both every frame.
  useEffect(() => {
    if (!stream) return;
    const video = videoRef.current!;
    const canvas = canvasRef.current!;
    const ctx = canvas.getContext("2d")!;
    const crop = document.createElement("canvas");
    const size = session?.size ?? 192;
    crop.width = crop.height = size;
    const cropCtx = crop.getContext("2d", { willReadFrequently: true })!;

    interface Track { box: Roi | null; lost: number; last: { kps: Keypoint[]; roi: Roi } | null }
    let tracks: Track[] = [];
    let raf = 0;
    let busy = false;
    let stopped = false;
    let frames = 0;
    let fpsStart = performance.now();
    let lastMs = 0;
    let turn = 0;

    // Zone (allowed x range of the box centre) and home box per hand, in raw video pixels.
    const zones = (n: number, w: number): [number, number][] =>
      n === 1 ? [[0, w]] : [[0, w * 0.6], [w * 0.4, w]];
    const home = (i: number, n: number, w: number, h: number): Roi => {
      const side = Math.min(w, h) * settings.current.boxSize;
      const cx = n === 1 ? w / 2 : w * (i === 0 ? 0.28 : 0.72);
      return clampRoi(cx, h / 2, side, w, h);
    };

    const infer = async (rois: Roi[], w: number, h: number) => {
      if (!session) return;
      busy = true;
      const i = turn++ % rois.length;
      const n = rois.length;
      const r = rois[i];
      cropCtx.drawImage(video, r.x, r.y, r.side, r.side, 0, 0, size, size);
      const pixels = cropCtx.getImageData(0, 0, size, size).data;
      const t0 = performance.now();
      try {
        // Batch 1: in onnxruntime-web (WASM) a batch of 2 measured ~2x slower than two batch-1 runs.
        const [kps] = await runModel(session, [pixels]);
        lastMs = performance.now() - t0;
        if (stopped || n !== tracks.length) return;
        frames++;
        const { follow: on, minConf: thr } = settings.current;
        const zs = zones(n, w);
        {
          const t = tracks[i];
          t.last = { kps, roi: rois[i] };
          const next = on && handScore(kps) >= Math.max(thr, 0.2) ? roiFromKeypoints(kps, rois[i], thr, w, h) : null;
          if (next) {
            // Smooth so the box doesn't jitter frame to frame.
            const p = t.box ?? next;
            const k = t.box ? 0.5 : 1;
            const cx = p.x + p.side / 2 + k * (next.x + next.side / 2 - p.x - p.side / 2);
            const cy = p.y + p.side / 2 + k * (next.y + next.side / 2 - p.y - p.side / 2);
            t.box = clampRoi(cx, cy, p.side + k * (next.side - p.side), w, h, zs[i]);
            t.lost = 0;
          } else if (++t.lost >= LOST_AFTER || !on) {
            t.box = null;
          }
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
      const { minConf: thr, skeleton: bones, paused: hold, hands: n, mirror: mir } = settings.current;
      if (tracks.length !== n) tracks = Array.from({ length: n }, () => ({ box: null, lost: 0, last: null }));
      const rois = tracks.map((t, i) => t.box ?? home(i, n, w, h));
      if (!busy && !hold) void infer(rois, w, h);

      ctx.clearRect(0, 0, w, h);
      // Dim everything the model doesn't see.
      ctx.save();
      ctx.fillStyle = "rgba(0,0,0,0.45)";
      ctx.beginPath();
      ctx.rect(0, 0, w, h);
      for (const r of rois) ctx.rect(r.x + r.side, r.y, -r.side, r.side); // reverse winding = holes
      ctx.fill("nonzero");
      ctx.restore();

      const scale = Math.max(1, w / 900);
      tracks.forEach((t, i) => {
        const r = rois[i];
        ctx.strokeStyle = t.box ? "rgba(92,224,138,0.95)" : "rgba(124,196,255,0.9)";
        ctx.lineWidth = 3;
        ctx.strokeRect(r.x, r.y, r.side, r.side);
        if (n === 2) {
          // Box 0 is on the raw frame's left, which is the user's right hand in a mirrored (selfie) view.
          const name = (i === 0) === mir ? "R" : "L";
          ctx.save();
          ctx.translate(r.x + r.side / 2, r.y - 8 * scale);
          if (mir) ctx.scale(-1, 1); // the canvas is CSS-mirrored: un-mirror the text
          ctx.fillStyle = t.box ? "rgba(92,224,138,0.95)" : "rgba(124,196,255,0.9)";
          ctx.font = `bold ${16 * scale}px system-ui, sans-serif`;
          ctx.textAlign = "center";
          ctx.fillText(name === "L" ? "Left hand" : "Right hand", 0, 0);
          ctx.restore();
        }

        if (!t.last || handScore(t.last.kps) < thr) return;
        const { kps, roi } = t.last;
        const pt = (k: Keypoint) => [roi.x + k.x * roi.side, roi.y + k.y * roi.side];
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
      });

      const now = performance.now();
      if (now - fpsStart > 500) {
        setStats({
          ms: lastMs,
          fps: (frames * 1000) / (now - fpsStart),
          scores: tracks.map((t) => (t.last ? handScore(t.last.kps) : 0)),
          tracking: tracks.map((t) => !!t.box),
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
                ? `${session.backend === "webgpu" ? "GPU" : "CPU"} · ${stats.ms.toFixed(0)} ms/run · ${stats.fps.toFixed(1)} runs/s`
                  + `${hands === 2 ? ` (each hand ${(stats.fps / 2).toFixed(1)}/s)` : ""} · hand score ${stats.scores.map((x) => x.toFixed(2)).join(" / ")}`
                : "camera on · no model loaded"}
            </div>
          )}
        </div>
        <p className="muted small">
          Put each hand inside its box so it fills most of it. With <em>Follow hands</em> on, a box turns green
          and tracks its hand once the model is confident; each box stays on its own side of the frame, and if it
          loses the hand it jumps back to its starting spot. The model has no hand detector yet, so it only sees
          what's inside the boxes.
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
        <label className="field">
          Run the model on{session ? ` (now: ${session.backend === "webgpu" ? "GPU" : "CPU"})` : ""}
          <select value={getBackendPref()} onChange={(e) => setBackendPref(e.target.value as BackendPref)}>
            <option value="auto">Auto: GPU if available</option>
            <option value="webgpu">GPU (WebGPU)</option>
            <option value="wasm">CPU (WASM)</option>
          </select>
          <span className="small">Changing this reloads the page.</span>
        </label>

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

        <div className="field">
          Hands
          <div className="row">
            {([1, 2] as const).map((k) => (
              <button key={k} className={`chip ${hands === k ? "active" : ""}`} onClick={() => setHands(k)}>
                {k === 1 ? "One" : "Both"}
              </button>
            ))}
          </div>
        </div>
        <label className="check"><input type="checkbox" checked={follow} onChange={(e) => setFollow(e.target.checked)} /> Follow hands</label>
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
