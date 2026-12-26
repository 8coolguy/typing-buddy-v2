import { useEffect, useRef, useState } from "react";
import { FINGERS, FINGER_LABEL, type Finger, CODE_TO_FINGER } from "../lib/fingers";
import {
  ESSENTIAL_CODES, type KeyboardMap, codeLabel, emptyMap, loadMap, parseMap, saveMap,
} from "../lib/keyboardMap";
import { type Anchor, alignMap } from "../lib/keyboardAlign";
import { downloadBlob } from "../lib/recorder";
import { setLink } from "../lib/keyboardConfigs";
import { SavedKeyboards } from "./SavedKeyboards";

const HIT_PX = 14; // click radius around a marker, in screen pixels

/**
 * Map any keyboard (standard, split, ortholinear) to the camera view: press a key, then click where it
 * is in the picture. Positions are stored in raw video pixels; the map is saved in this browser and
 * into every session recorded afterwards.
 */
export function KeyboardMapper() {
  const [map, setMap] = useState<KeyboardMap | null>(loadMap);
  const [stream, setStream] = useState<MediaStream | null>(null);
  const [camError, setCamError] = useState("");
  const [mirror, setMirror] = useState(true);
  const [frozen, setFrozen] = useState(false);
  const [pending, setPending] = useState<string | null>(null);
  const [addExtra, setAddExtra] = useState(false);
  const [selected, setSelected] = useState<number | null>(null);
  // Re-align mode: the map as it was, and the keys clicked where they are now.
  const [realign, setRealign] = useState<{ base: KeyboardMap; anchors: Anchor[] } | null>(null);
  const videoRef = useRef<HTMLVideoElement>(null);
  const canvasRef = useRef<HTMLCanvasElement>(null);
  const stillRef = useRef<HTMLCanvasElement | null>(null);
  const dragRef = useRef<number | null>(null);
  const state = useRef({ map, pending, selected, frozen, mirror, ghost: null as KeyboardMap | null });
  useEffect(() => {
    state.current = { map, pending, selected, frozen, mirror, ghost: realign?.base ?? null };
  }, [map, pending, selected, frozen, mirror, realign]);

  const secure = window.isSecureContext && !!navigator.mediaDevices?.getUserMedia;

  function update(next: KeyboardMap | null) {
    setMap(next);
    saveMap(next);
  }

  async function startCamera() {
    try {
      setCamError("");
      const s = await navigator.mediaDevices.getUserMedia({ video: { width: { ideal: 1280 }, height: { ideal: 720 } }, audio: false });
      setStream(s);
    } catch (e) {
      setCamError(`Camera unavailable: ${(e as Error).message}`);
    }
  }
  useEffect(() => {
    const v = videoRef.current;
    if (v) {
      v.srcObject = stream;
      if (stream) void v.play().catch(() => {});
    }
    return () => stream?.getTracks().forEach((t) => t.stop());
  }, [stream]);

  function freeze(on: boolean) {
    const v = videoRef.current;
    if (on && v?.videoWidth) {
      const c = document.createElement("canvas");
      c.width = v.videoWidth;
      c.height = v.videoHeight;
      c.getContext("2d")!.drawImage(v, 0, 0);
      stillRef.current = c;
    }
    setFrozen(on && !!stillRef.current);
  }

  // Any key press (outside form fields) becomes the key to place next.
  useEffect(() => {
    const onKey = (e: KeyboardEvent) => {
      if (e.target instanceof HTMLElement && e.target.matches("input, select, textarea")) return;
      if (e.repeat) return;
      e.preventDefault();
      setPending(e.code);
      setSelected(null);
    };
    window.addEventListener("keydown", onKey);
    return () => window.removeEventListener("keydown", onKey);
  }, []);

  // Draw: camera (or frozen picture) is the <video>/<canvas> below; this overlay draws the markers.
  useEffect(() => {
    if (!stream) return;
    let raf = 0;
    const draw = () => {
      raf = requestAnimationFrame(draw);
      const v = videoRef.current;
      const c = canvasRef.current;
      if (!v || !c || !v.videoWidth) return;
      const { map: m, selected: sel, frozen: fr } = state.current;
      if (c.width !== v.videoWidth) c.width = v.videoWidth;
      if (c.height !== v.videoHeight) c.height = v.videoHeight;
      const ctx = c.getContext("2d")!;
      ctx.clearRect(0, 0, c.width, c.height);
      if (fr && stillRef.current) ctx.drawImage(stillRef.current, 0, 0);
      if (!m) return;
      const sx = c.width / m.frame_size[0];
      const sy = c.height / m.frame_size[1];
      const scale = Math.max(1, c.width / 900);
      // While re-aligning: where each key was (faint), with a line to where it is now.
      const g = state.current.ghost;
      if (g && g.keys.length === m.keys.length) {
        g.keys.forEach((k, i) => {
          const [x0, y0, x1, y1] = [k.x * sx, k.y * sy, m.keys[i].x * sx, m.keys[i].y * sy];
          ctx.globalAlpha = 0.45;
          ctx.beginPath();
          ctx.arc(x0, y0, 4 * scale, 0, Math.PI * 2);
          ctx.fillStyle = "#c9d1dc";
          ctx.fill();
          ctx.beginPath();
          ctx.moveTo(x0, y0);
          ctx.lineTo(x1, y1);
          ctx.strokeStyle = "#ffd34d";
          ctx.lineWidth = 1.5 * scale;
          ctx.stroke();
          ctx.globalAlpha = 1;
        });
      }
      m.keys.forEach((k, i) => {
        const f = m.finger_overrides[k.code] ?? CODE_TO_FINGER[k.code];
        const x = k.x * sx;
        const y = k.y * sy;
        ctx.beginPath();
        ctx.arc(x, y, (i === sel ? 9 : 6) * scale, 0, Math.PI * 2);
        ctx.fillStyle = !f ? "#c9d1dc" : f.startsWith("L_") ? "#ffb84d" : "#7cc4ff";
        ctx.fill();
        ctx.lineWidth = 2 * scale;
        ctx.strokeStyle = i === sel ? "#fff" : "#000";
        ctx.stroke();
        ctx.save();
        ctx.translate(x, y - 10 * scale);
        if (state.current.mirror) ctx.scale(-1, 1); // the stage is CSS-mirrored: keep labels readable
        ctx.font = `bold ${12 * scale}px system-ui, sans-serif`;
        ctx.textAlign = "center";
        ctx.lineWidth = 3 * scale;
        ctx.strokeStyle = "#000";
        ctx.strokeText(codeLabel(k.code), 0, 0);
        ctx.fillStyle = "#fff";
        ctx.fillText(codeLabel(k.code), 0, 0);
        ctx.restore();
      });
    };
    raf = requestAnimationFrame(draw);
    return () => cancelAnimationFrame(raf);
  }, [stream]);

  /** Screen position -> raw video pixels (accounts for letterboxing and the mirrored view). */
  function toVideo(e: React.PointerEvent): { x: number; y: number; px: number } | null {
    const c = canvasRef.current;
    if (!c || !c.width) return null;
    const r = c.getBoundingClientRect();
    const s = Math.min(r.width / c.width, r.height / c.height);
    const ox = (r.width - c.width * s) / 2;
    const oy = (r.height - c.height * s) / 2;
    let dx = e.clientX - r.left;
    if (mirror) dx = r.width - dx;
    return { x: (dx - ox) / s, y: (e.clientY - r.top - oy) / s, px: 1 / s };
  }

  function hit(x: number, y: number, px: number): number | null {
    if (!map) return null;
    const sx = (canvasRef.current?.width ?? 1) / map.frame_size[0];
    const sy = (canvasRef.current?.height ?? 1) / map.frame_size[1];
    let best: number | null = null;
    let bd = HIT_PX * px;
    map.keys.forEach((k, i) => {
      const d = Math.hypot(k.x * sx - x, k.y * sy - y);
      if (d < bd) [best, bd] = [i, d];
    });
    return best;
  }

  function onPointerDown(e: React.PointerEvent) {
    const p = toVideo(e);
    const c = canvasRef.current;
    if (!p || !c) return;
    if (pending && realign) {
      // Anchor: this key is here now. Re-clicking a key replaces its anchor.
      const { base } = realign;
      const a = { code: pending, x: p.x * (base.frame_size[0] / c.width), y: p.y * (base.frame_size[1] / c.height) };
      const twice = base.keys.filter((k) => k.code === pending).length > 1; // e.g. Space on both thumbs
      const anchors = [...realign.anchors.filter((o) => twice || o.code !== pending), a];
      setRealign({ base, anchors });
      setMap(alignMap(base, anchors).map); // preview; saved on Done
      setPending(null);
      return;
    }
    if (realign) return;
    if (pending) {
      const base = map ?? emptyMap(c.width, c.height);
      const sx = base.frame_size[0] / c.width;
      const sy = base.frame_size[1] / c.height;
      const keys = addExtra ? base.keys : base.keys.filter((k) => k.code !== pending);
      update({ ...base, keys: [...keys, { code: pending, x: p.x * sx, y: p.y * sy }] });
      setPending(null);
      return;
    }
    const i = hit(p.x, p.y, p.px);
    setSelected(i);
    if (i !== null) {
      dragRef.current = i;
      (e.target as Element).setPointerCapture(e.pointerId);
    }
  }

  function onPointerMove(e: React.PointerEvent) {
    const i = dragRef.current;
    const p = toVideo(e);
    const c = canvasRef.current;
    if (i === null || !p || !map || !c) return;
    const sx = map.frame_size[0] / c.width;
    const sy = map.frame_size[1] / c.height;
    update({ ...map, keys: map.keys.map((k, j) => (j === i ? { ...k, x: p.x * sx, y: p.y * sy } : k)) });
  }

  const sel = selected !== null && map ? map.keys[selected] : null;
  const mapped = new Set(map?.keys.map((k) => k.code));
  const missing = ESSENTIAL_CODES.filter((c) => !mapped.has(c));

  function setFinger(code: string, f: Finger | "") {
    if (!map) return;
    const o = { ...map.finger_overrides };
    if (!f || f === CODE_TO_FINGER[code]) delete o[code];
    else o[code] = f;
    update({ ...map, finger_overrides: o });
  }

  async function importFile(file: File) {
    try {
      update(parseMap(await file.text()));
      setLink(null); // an imported map is not the saved config that was loaded
    } catch (e) {
      setCamError(`Could not read ${file.name}: ${(e as Error).message}`);
    }
  }

  return (
    <div className="label-layout">
      <div className="panel">
        <div className="label-video demo-video">
          <div className={`demo-stage ${mirror ? "mirrored" : ""}`}>
            <video ref={videoRef} autoPlay playsInline muted />
            <canvas
              ref={canvasRef}
              className="map-canvas"
              onPointerDown={onPointerDown}
              onPointerMove={onPointerMove}
              onPointerUp={() => (dragRef.current = null)}
            />
          </div>
          {!stream && <div className="demo-empty muted">Turn on the camera, aimed the way you'll record.</div>}
          {stream && (
            <div className="overlay">
              {realign
                ? pending
                  ? <>Click where <kbd>{codeLabel(pending)}</kbd> is <b>now</b></>
                  : `Re-align: press a key, then click where it is now (${realign.anchors.length} clicked)`
                : pending ? <>Click on <kbd>{codeLabel(pending)}</kbd> in the picture</> : "Press a key on your keyboard, then click on it here"}
            </div>
          )}
        </div>
        <p className="muted small">
          Press a key, then click its centre in the picture. Drag a dot to move it. Do the keys you type with
          (letters, digits, punctuation, space, shift, enter, backspace) on every part of the keyboard, including
          both halves of a split board and thumb keys. If the camera or keyboard moves, use Re-align: click 2–3
          keys (per half on a split board) and the rest follow.
          Orange = left hand, blue = right hand.
        </p>
      </div>

      <aside className="panel label-side">
        {!secure && <p className="error small">The camera needs localhost or https (see the Model tab).</p>}
        <div className="row">
          {stream ? (
            <button onClick={() => { stream.getTracks().forEach((t) => t.stop()); setStream(null); }}>Camera off</button>
          ) : (
            <button className="primary" onClick={startCamera} disabled={!secure}>Camera on</button>
          )}
          <button onClick={() => freeze(!frozen)} disabled={!stream}>{frozen ? "Live" : "Freeze picture"}</button>
        </div>
        {camError && <span className="error small">{camError}</span>}
        <label className="check"><input type="checkbox" checked={mirror} onChange={(e) => setMirror(e.target.checked)} /> Mirror view</label>
        <label className="check small">
          <input type="checkbox" checked={addExtra} onChange={(e) => setAddExtra(e.target.checked)} />
          Add as another position (a key that appears twice, like Space on both thumbs)
        </label>
        <label className="check small">
          <input type="checkbox" checked={Boolean(map?.split)} disabled={!map || !!realign} onChange={(e) => map && update({ ...map, split: e.target.checked })} />
          Split keyboard (each half moves on its own)
        </label>
        <div className="field realign">
          {realign ? (
            <>
              <span className="small">
                Press a key and click where it is now. One key per {map?.split ? "half" : "keyboard"} shifts it;
                two or more far apart also fix rotation. Grey dots show where keys were.
              </span>
              <div className="row">
                <button className="primary" onClick={() => { update(map); setRealign(null); }} disabled={!realign.anchors.length}>Done</button>
                <button onClick={() => { setMap(realign.base); setRealign(null); setPending(null); }}>Cancel</button>
              </div>
            </>
          ) : (
            <button disabled={!map?.keys.length} onClick={() => { setRealign({ base: map!, anchors: [] }); setSelected(null); setPending(null); }}>
              Keyboard moved? Re-align…
            </button>
          )}
        </div>
        <SavedKeyboards map={map} onLoad={(m) => { update(m); setSelected(null); setPending(null); setRealign(null); }} />
        <label className="field">
          Map name
          <input value={map?.name ?? ""} placeholder="My keyboard" disabled={!map} onChange={(e) => map && update({ ...map, name: e.target.value })} />
        </label>

        {sel && (
          <div className="field">
            <span>Selected <kbd>{codeLabel(sel.code)}</kbd> <span className="small">({sel.code})</span></span>
            <select value={map!.finger_overrides[sel.code] ?? ""} onChange={(e) => setFinger(sel.code, e.target.value as Finger | "")}>
              <option value="">{CODE_TO_FINGER[sel.code] ? `Standard: ${FINGER_LABEL[CODE_TO_FINGER[sel.code]]}` : "No finger"}</option>
              {FINGERS.map((f) => <option key={f} value={f}>{FINGER_LABEL[f]}</option>)}
            </select>
            <button onClick={() => { update({ ...map!, keys: map!.keys.filter((_, i) => i !== selected) }); setSelected(null); }}>Delete this position</button>
          </div>
        )}

        <p className="small muted">
          {map ? `${map.keys.length} positions mapped` : "No map yet"}
          {map && Object.keys(map.finger_overrides).length > 0 && ` · ${Object.keys(map.finger_overrides).length} finger changes`}
        </p>
        {missing.length > 0 && (
          <div className="small">
            <span className="muted">Not mapped yet:</span>
            <div className="missing">{missing.map((c) => <kbd key={c}>{codeLabel(c)}</kbd>)}</div>
          </div>
        )}
        <div className="row">
          <button disabled={!map} onClick={() => map && downloadBlob(new Blob([JSON.stringify(map, null, 2)], { type: "application/json" }), "keyboard_map.json")}>Export</button>
          <label className="filebtn">Import<input type="file" accept=".json" hidden onChange={(e) => e.target.files?.[0] && importFile(e.target.files[0])} /></label>
          <button disabled={!map} onClick={() => { if (confirm("Delete the whole keyboard map? Saved copies in your account stay.")) { update(null); setLink(null); } }}>Clear</button>
        </div>
        <p className="muted small">
          Select a dot to change which finger should press that key (for a split keyboard's thumb keys or your
          own layout). The Type page then expects that finger.
        </p>
      </aside>
    </div>
  );
}
