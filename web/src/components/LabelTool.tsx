import { useCallback, useEffect, useMemo, useRef, useState } from "react";
import { unzipSync, strFromU8, strToU8, zipSync, type Zippable } from "fflate";
import { FINGERS, FINGER_LABEL, type Finger } from "../lib/fingers";
import { type HandModel, loadModel } from "../lib/handModel";
import { codeLabel, emptyMap, type KeyboardMap, parseMap, positionsOf } from "../lib/keyboardMap";
import { downloadBlob, type FrameLog, type KeyEventLog } from "../lib/recorder";
import { KeypointEditor, type KeypointLabel } from "./KeypointEditor";
import { KeySpotlight, type PlaceMode } from "./KeySpotlight";
import { type Anchor, alignMap, applySim, halfOf, invertSim } from "../lib/keyboardAlign";

// Home-row shortcuts: left hand a s d f v, right hand n j k l ;
const SHORTCUT: Record<Finger, string> = {
  L_pinky: "a", L_ring: "s", L_middle: "d", L_index: "f", L_thumb: "v",
  R_thumb: "n", R_index: "j", R_middle: "k", R_ring: "l", R_pinky: ";",
};
const KEY_TO_FINGER = Object.fromEntries(Object.entries(SHORTCUT).map(([f, k]) => [k, f as Finger]));

type Label = { finger: Finger | null; status: "labeled" | "ambiguous" };
type LabelsFile = {
  schema_version: 1 | 2; // 2 adds `keypoints` and `keyboard_map`
  session_id: string;
  labeler: string;
  updated_at: string;
  labels: Array<{
    event_index: number;
    t_ms: number;
    key: string;
    code: string;
    finger: Finger | null;
    status: Label["status"];
    expected_finger: Finger | null;
    key_finger: Finger | null;
  }>;
  keypoints?: Array<KeypointLabel & { event_index: number; t_ms: number; code: string }>;
  /** Only when the map was loaded in the Label tool (sessions recorded with a map carry it in meta.json). */
  keyboard_map?: KeyboardMap | null;
};

type Session = {
  id: string;
  videoUrl: string;
  events: KeyEventLog[];
  frames: FrameLog[];
  meta: Record<string, unknown>;
};

const PRE_MS = 400; // clip window replayed around a key press
const POST_MS = 150;

const SHORT_KEY: Record<string, string> = { " ": "␣", Backspace: "⌫", Shift: "⇧", Enter: "⏎", Tab: "⇥", CapsLock: "⇪" };
function keyName(k: string) {
  return SHORT_KEY[k] ?? (k.length > 3 ? k.slice(0, 3) : k);
}

/** What the press card says for a key: "space" rather than " ". */
function bigKey(k: string) {
  return k === " " ? "space" : k.length === 1 ? k.toUpperCase() : k;
}

type Fly = { id: number; dir: "left" | "right" | "up"; key: string; verdict: string };

function storageKey(id: string) {
  return `tb2-labels:${id}`;
}

export function LabelTool() {
  const [session, setSession] = useState<Session | null>(null);
  const [error, setError] = useState("");
  const [labels, setLabels] = useState<Record<number, Label>>({});
  const [cursor, setCursor] = useState(0);
  const [labeler, setLabeler] = useState(() => localStorage.getItem("tb2-labeler") ?? "");
  const [mirrored, setMirrored] = useState(false);
  const [onlyUnlabeled, setOnlyUnlabeled] = useState(false);
  const [mode, setMode] = useState<"finger" | "keypoints">("finger");
  const [kpLabels, setKpLabels] = useState<Record<number, KeypointLabel>>({});
  const [model, setModel] = useState<HandModel | null>(null);
  const [modelInfo, setModelInfo] = useState("");
  const [importedMap, setImportedMap] = useState<KeyboardMap | null>(null);
  const [videoEl, setVideoEl] = useState<HTMLVideoElement | null>(null);
  const [videoSize, setVideoSize] = useState(0); // bumps when the video's size is known
  const [spotlight, setSpotlight] = useState(true);
  // Re-alignment from Shift+clicks: the map before it, and the keys clicked where they really are.
  const [align, setAlign] = useState<{ base: KeyboardMap; anchors: Anchor[]; prevImported: KeyboardMap | null } | null>(null);
  const [fly, setFly] = useState<Fly | null>(null); // the card that was just decided, swiping away
  const flyTimer = useRef(0);
  const videoRef = useRef<HTMLVideoElement | null>(null);
  const loopRef = useRef<number>(0);
  const listRef = useRef<HTMLOListElement>(null);
  const zipFilesRef = useRef<Record<string, Uint8Array> | null>(null); // the opened zip, for re-export

  // Indexes into session.events of the key presses to label.
  const items = useMemo(
    () => (session ? session.events.flatMap((e, i) => (e.type === "down" && !e.repeat ? [i] : [])) : []),
    [session],
  );
  const current = session && items.length ? session.events[items[cursor]] : null;
  const doneCount = items.filter((i) => (mode === "finger" ? labels[i] : kpLabels[i])).length;
  const sessionMap = importedMap ?? ((session?.meta.keyboard_map as KeyboardMap | null | undefined) ?? null);

  const frameStepMs = useMemo(() => {
    const f = session?.frames ?? [];
    if (f.length < 2) return 1000 / 30;
    return (f[f.length - 1].t_ms - f[0].t_ms) / (f.length - 1);
  }, [session]);

  async function openZip(file: File) {
    setError("");
    try {
      const files = unzipSync(new Uint8Array(await file.arrayBuffer()));
      const find = (name: string) => Object.keys(files).find((p) => p === name || p.endsWith(`/${name}`));
      const keysPath = find("keystrokes.json");
      const metaPath = find("meta.json");
      const videoPath = Object.keys(files).find((p) => /video\.(webm|mp4)$/.test(p));
      if (!keysPath || !metaPath || !videoPath) throw new Error("Zip must contain video.webm, keystrokes.json and meta.json");
      const keys = JSON.parse(strFromU8(files[keysPath]));
      const meta = JSON.parse(strFromU8(files[metaPath]));
      if (session) URL.revokeObjectURL(session.videoUrl);
      zipFilesRef.current = files;
      const type = videoPath.endsWith("mp4") ? "video/mp4" : "video/webm";
      const id = String(meta.session_id ?? keys.session_id ?? file.name);

      // Resume order: labels.json in the zip, then this browser's autosave.
      const restored: Record<number, Label> = {};
      const restoredKp: Record<number, KeypointLabel> = {};
      const labelsPath = find("labels.json");
      const saved = labelsPath ? strFromU8(files[labelsPath]) : localStorage.getItem(storageKey(id));
      let savedMap: KeyboardMap | null = null;
      if (saved) {
        const f = JSON.parse(saved) as LabelsFile;
        for (const l of f.labels) restored[l.event_index] = { finger: l.finger, status: l.status };
        for (const k of f.keypoints ?? []) restoredKp[k.event_index] = k;
        savedMap = f.keyboard_map ?? null;
      }
      setLabels(restored);
      setKpLabels(restoredKp);
      setImportedMap(savedMap);
      setAlign(null);
      setCursor(0);
      setMirrored(Boolean(meta.preview_mirrored));
      setError(
        Number(meta.schema_version) < 2
          ? "This session was recorded before the timing fix (schema v1): its video lags the key times by about "
            + "50-60 ms, so each press may show a frame or three early. Re-record if timing matters."
          : "",
      );
      setSession({
        id,
        videoUrl: URL.createObjectURL(new Blob([files[videoPath].slice().buffer], { type })),
        events: keys.events,
        frames: keys.frames ?? [],
        meta,
      });
    } catch (e) {
      setError(e instanceof Error ? e.message : String(e));
    }
  }

  const buildLabelsFile = useCallback((): LabelsFile | null => {
    if (!session) return null;
    return {
      schema_version: 2,
      session_id: session.id,
      labeler: labeler || "anonymous",
      updated_at: new Date().toISOString(),
      labels: Object.entries(labels)
        .map(([i, l]) => {
          const e = session.events[Number(i)];
          return {
            event_index: Number(i),
            t_ms: e.t_ms,
            key: e.key,
            code: e.code,
            finger: l.finger,
            status: l.status,
            expected_finger: e.expected_finger ?? null,
            key_finger: e.key_finger ?? null,
          };
        })
        .sort((a, b) => a.event_index - b.event_index),
      keypoints: Object.entries(kpLabels)
        .map(([i, k]) => ({ event_index: Number(i), t_ms: session.events[Number(i)].t_ms, code: session.events[Number(i)].code, ...k }))
        .sort((a, b) => a.event_index - b.event_index),
      keyboard_map: importedMap,
    };
  }, [session, labels, labeler, kpLabels, importedMap]);

  // Autosave so a reload doesn't lose work.
  useEffect(() => {
    const f = buildLabelsFile();
    if (f) localStorage.setItem(storageKey(f.session_id), JSON.stringify(f));
  }, [buildLabelsFile]);
  useEffect(() => localStorage.setItem("tb2-labeler", labeler), [labeler]);

  const seek = useCallback((ms: number) => {
    const v = videoRef.current;
    if (!v) return;
    cancelAnimationFrame(loopRef.current);
    v.pause();
    v.currentTime = Math.max(0, ms / 1000);
  }, []);

  // Jump to the key press whenever the selection changes.
  useEffect(() => {
    if (current) seek(current.t_ms);
    listRef.current?.querySelector(".sel")?.scrollIntoView({ block: "nearest" });
  }, [current, seek]);

  /** Play the window around the press at reduced speed, then park on the keydown frame. */
  const replay = useCallback(() => {
    const v = videoRef.current;
    if (!v || !current) return;
    cancelAnimationFrame(loopRef.current);
    v.currentTime = Math.max(0, (current.t_ms - PRE_MS) / 1000);
    v.playbackRate = 0.35;
    void v.play();
    const end = (current.t_ms + POST_MS) / 1000;
    const tick = () => {
      if (v.currentTime >= end || v.paused) {
        v.pause();
        v.currentTime = current.t_ms / 1000;
        return;
      }
      loopRef.current = requestAnimationFrame(tick);
    };
    loopRef.current = requestAnimationFrame(tick);
  }, [current]);

  const move = useCallback(
    (dir: 1 | -1) => {
      if (!items.length) return;
      let c = cursor;
      for (let n = 0; n < items.length; n++) {
        c = Math.min(items.length - 1, Math.max(0, c + dir));
        if (!onlyUnlabeled || !labels[items[c]]) break;
        if (c === 0 || c === items.length - 1) break;
      }
      setCursor(c);
    },
    [cursor, items, labels, onlyUnlabeled],
  );

  const setLabel = useCallback(
    (label: Label | null, advance = true) => {
      if (!items.length) return;
      const idx = items[cursor];
      setLabels((all) => {
        const next = { ...all };
        if (label) next[idx] = label;
        else delete next[idx];
        return next;
      });
      if (label && advance) {
        const e = session?.events[idx];
        const dir = label.finger ? (label.finger.startsWith("L_") ? "left" : "right") : "up";
        setFly({ id: idx, dir, key: bigKey(e?.key ?? ""), verdict: label.finger ? FINGER_LABEL[label.finger] : "Can't tell" });
        window.clearTimeout(flyTimer.current);
        flyTimer.current = window.setTimeout(() => setFly(null), 380);
        move(1);
      }
    },
    [cursor, items, move, session],
  );

  /**
   * A click on the video for the current key (edits a copy of the session's map, saved in labels.json):
   *  add    – the key wasn't mapped: it's here
   *  anchor – the key is really here: re-align the whole map (or that half) from all such clicks
   *  move   – move just this key here
   */
  const placeKey = useCallback(
    (x: number, y: number, how: PlaceMode) => {
      const v = videoRef.current;
      if (!current || !v?.videoWidth) return;
      const metaMap = (session?.meta.keyboard_map as KeyboardMap | null | undefined) ?? null;
      const base = align?.base ?? importedMap ?? metaMap ?? emptyMap(v.videoWidth, v.videoHeight);
      const kx = (x * base.frame_size[0]) / v.videoWidth;
      const ky = (y * base.frame_size[1]) / v.videoHeight;
      const hasKey = base.keys.some((k) => k.code === current.code);
      if (how === "anchor" && hasKey) {
        const twice = base.keys.filter((k) => k.code === current.code).length > 1;
        const anchors = [...(align?.anchors ?? []).filter((a) => twice || a.code !== current.code), { code: current.code, x: kx, y: ky }];
        setAlign({ base, anchors, prevImported: align ? align.prevImported : importedMap });
        setImportedMap(alignMap(base, anchors).map);
        return;
      }
      // Add or move in the un-aligned map, so later re-alignment clicks still apply to it.
      let [bx, by] = [kx, ky];
      if (align) {
        const t = alignMap(base, align.anchors).fits[halfOf(base, { code: current.code, x: kx, y: ky })];
        if (t) [bx, by] = applySim(invertSim(t), kx, ky);
      }
      let keys = [...base.keys];
      if (how === "move") {
        // The nearest position of this key (a key can have several, e.g. Space on a split board).
        let best = -1;
        let bestD = Infinity;
        keys.forEach((k, i) => {
          const d = k.code === current.code ? (k.x - bx) ** 2 + (k.y - by) ** 2 : Infinity;
          if (d < bestD) { bestD = d; best = i; }
        });
        if (best >= 0) keys = keys.filter((_, i) => i !== best);
      }
      keys.push({ code: current.code, x: Math.round(bx), y: Math.round(by) });
      const nextBase = { ...base, keys, updated_at: new Date().toISOString() };
      if (align) {
        setAlign({ ...align, base: nextBase });
        setImportedMap(alignMap(nextBase, align.anchors).map);
      } else setImportedMap(nextBase);
    },
    [current, importedMap, session, align],
  );

  useEffect(() => {
    const onKey = (e: KeyboardEvent) => {
      if (!session || (e.target instanceof HTMLElement && e.target.matches("input, select, textarea"))) return;
      if (e.ctrlKey || e.metaKey || e.altKey) return;
      if (e.target instanceof HTMLButtonElement) e.target.blur();
      const k = e.key.toLowerCase();
      const v = videoRef.current;
      let handled = true;
      const kp = mode === "keypoints"; // Enter / x / ⌫ belong to the keypoint editor there
      if (kp && ["enter", "x", "backspace", "delete"].includes(k)) return;
      if (k in KEY_TO_FINGER) setLabel({ finger: KEY_TO_FINGER[k], status: "labeled" }, !kp);
      else if (k === "enter" && current?.key_finger) setLabel({ finger: current.key_finger, status: "labeled" });
      else if (k === "x") setLabel({ finger: null, status: "ambiguous" });
      else if (k === "backspace" || k === "delete") setLabel(null);
      else if (k === "arrowdown" || k === "]") move(1);
      else if (k === "arrowup" || k === "[") move(-1);
      else if (k === " " || k === "r") replay();
      else if (k === "h") setSpotlight((s) => !s);
      else if (k === "arrowleft" && v) seek(v.currentTime * 1000 - frameStepMs);
      else if (k === "arrowright" && v) seek(v.currentTime * 1000 + frameStepMs);
      else handled = false;
      if (handled) e.preventDefault();
    };
    window.addEventListener("keydown", onKey);
    return () => window.removeEventListener("keydown", onKey);
  }, [session, current, setLabel, move, replay, seek, frameStepMs, mode]);

  const videoCallbackRef = useCallback((el: HTMLVideoElement | null) => {
    videoRef.current = el;
    setVideoEl(el);
  }, []);

  /** Switch mode; the Fingertips mode needs the model, so load the bundled one the first time. */
  function switchMode(m: "finger" | "keypoints") {
    setMode(m);
    if (m !== "keypoints" || model) return;
    setModelInfo("loading the bundled model…");
    loadModel("/models/fingertips.onnx")
      .then((x) => { setModel(x); setModelInfo(`fingertips.onnx (bundled, ${x.backend === "webgpu" ? "GPU" : "CPU"})`); })
      .catch(() => setModelInfo("no bundled model: load an .onnx"));
  }

  async function pickModel(file: File) {
    try {
      const m = await loadModel(await file.arrayBuffer());
      setModel(m);
      setModelInfo(`${file.name} (${m.backend === "webgpu" ? "GPU" : "CPU"})`);
    } catch (e) {
      setModelInfo(`could not load ${file.name}: ${(e as Error).message}`);
    }
  }

  async function pickMap(file: File) {
    try {
      setImportedMap(parseMap(await file.text()));
      setAlign(null);
    } catch (e) {
      setError(`Could not read ${file.name}: ${(e as Error).message}`);
    }
  }

  const saveKeypoints = useCallback(
    (k: KeypointLabel | null) => {
      if (!items.length) return;
      const idx = items[cursor];
      setKpLabels((all) => {
        const next = { ...all };
        if (k) next[idx] = k;
        else delete next[idx];
        return next;
      });
      if (k) move(1);
    },
    [cursor, items, move],
  );

  function exportLabels() {
    const f = buildLabelsFile();
    if (f) downloadBlob(new Blob([JSON.stringify(f, null, 2)], { type: "application/json" }), `${f.session_id}.labels.json`);
  }

  /** The session zip again, with labels.json inside next to meta.json (replacing an older one). */
  function exportZip() {
    const f = buildLabelsFile();
    const files = zipFilesRef.current;
    if (!f || !files) return;
    const metaPath = Object.keys(files).find((p) => p === "meta.json" || p.endsWith("/meta.json")) ?? "meta.json";
    const dir = metaPath.slice(0, metaPath.length - "meta.json".length);
    const out: Zippable = {};
    for (const [p, data] of Object.entries(files)) {
      if (p.endsWith("/") || p === `${dir}labels.json`) continue;
      out[p] = [data, { level: /\.(webm|mp4)$/.test(p) ? 0 : 6 }]; // video is already compressed
    }
    out[`${dir}labels.json`] = strToU8(JSON.stringify(f, null, 2));
    downloadBlob(new Blob([zipSync(out).slice().buffer], { type: "application/zip" }), `${f.session_id}.zip`);
  }

  const label = current && items.length ? labels[items[cursor]] : undefined;
  const keyMapped = Boolean(current && sessionMap && positionsOf(sessionMap, current.code).length);
  const mismatches = items.filter((i) => {
    const l = labels[i];
    return l?.finger && session?.events[i].key_finger && l.finger !== session.events[i].key_finger;
  }).length;

  return (
    <main className="label-layout">
      <section className="panel">
        <header className="panel-head">
          <h2>{session ? `Session ${session.id}` : "Label key presses"}</h2>
          <div className="row">
            {session && (
              <div className="tabs">
                <a className={mode === "finger" ? "active" : ""} onClick={() => switchMode("finger")}>Fingers</a>
                <a className={mode === "keypoints" ? "active" : ""} onClick={() => switchMode("keypoints")}>Fingertips</a>
              </div>
            )}
            <label className="filebtn">
              {session ? "Open another zip" : "Open session zip"}
              <input type="file" accept=".zip" onChange={(e) => e.target.files?.[0] && openZip(e.target.files[0])} />
            </label>
            {session && <button className="primary" onClick={exportZip} title="The recording with labels.json inside: upload this">Download zip with labels</button>}
            {session && <button onClick={exportLabels}>labels.json only</button>}
          </div>
        </header>
        {error && <p className="error">{error}</p>}

        {!session && (
          <div className="dropzone"
            onDragOver={(e) => e.preventDefault()}
            onDrop={(e) => { e.preventDefault(); const f = e.dataTransfer.files[0]; if (f) void openZip(f); }}>
            <p>Drop a session zip recorded on the typing page.</p>
            <p className="muted small">Labels autosave in this browser: reopen the same zip any time to continue. <b>Download zip with labels</b> saves the recording again with <code>labels.json</code> inside; upload that zip (it replaces the original) to <code>MyDrive/typing-buddy/sessions/</code>.</p>
          </div>
        )}

        {session && (
          <>
            <div className="label-video">
              <video
                ref={videoCallbackRef}
                src={session.videoUrl}
                muted
                playsInline
                className={mirrored ? "mirrored" : ""}
                onLoadedMetadata={(e) => {
                  setVideoSize((n) => n + 1);
                  // MediaRecorder WebM has no duration until we seek past the end once.
                  const v = e.currentTarget;
                  if (!Number.isFinite(v.duration)) {
                    v.currentTime = 1e9;
                    v.addEventListener("seeked", () => current && seek(current.t_ms), { once: true });
                  } else if (current) seek(current.t_ms);
                }}
              />
              {current && mode === "keypoints" && (
                <KeypointEditor
                  key={`${items[cursor]}:${videoSize}`}
                  video={videoEl}
                  eventIndex={items[cursor]}
                  tMs={current.t_ms}
                  code={current.code}
                  fingerLabel={labels[items[cursor]]?.finger ?? null}
                  map={sessionMap}
                  rawLeftIsUserRight={Boolean(session.meta.preview_mirrored)}
                  mirrored={mirrored}
                  model={model}
                  saved={kpLabels[items[cursor]]}
                  onSave={saveKeypoints}
                />
              )}
              {current && spotlight && (
                <KeySpotlight
                  video={videoEl}
                  videoSize={videoSize}
                  map={sessionMap}
                  code={current.code}
                  label={codeLabel(current.code) === "␣" ? "space" : codeLabel(current.code)}
                  mirrored={mirrored}
                  onPlace={mode === "finger" ? placeKey : undefined}
                />
              )}
              {current && spotlight && mode === "finger" && !keyMapped && (
                <div className="video-prompt">
                  Click the <b>{bigKey(current.key)}</b> key in the picture to mark where it is
                  <span className="small"> (once per key)</span>
                </div>
              )}
            </div>

            <div className="row label-transport">
              <button onClick={() => move(-1)}>↑ Prev</button>
              <button onClick={replay}>Replay press (space)</button>
              <button onClick={() => move(1)}>Next ↓</button>
              <span className="muted small">← → step one frame</span>
              <label className="check small push">
                <input type="checkbox" checked={spotlight} onChange={(e) => setSpotlight(e.target.checked)} /> highlight key (h)
              </label>
              <label className="check small">
                <input type="checkbox" checked={mirrored} onChange={(e) => setMirrored(e.target.checked)} /> mirror
              </label>
            </div>

            {current && (
              <div className="press-stack">
                {items.slice(cursor + 1, cursor + 3).map((i, n) => (
                  <div key={i} className={`press-card peek peek-${n + 1}`} aria-hidden />
                ))}
                <div key={items[cursor]} className={`press-card current ${label ? "decided" : ""}`}>
                  <div className="press-head">
                    <div className={`big-key ${current.key.length > 1 ? "wide" : ""}`}>{bigKey(current.key)}</div>
                    <div className="press-q">
                      <h3>{mode === "finger" ? <>Which finger pressed <b>{bigKey(current.key)}</b>?</> : <>Fix the points for <b>{bigKey(current.key)}</b></>}</h3>
                      <p className="small muted">
                        {current.target_char !== undefined && current.target_char !== current.key
                          ? <span className="typo">Typo: meant to type <kbd>{bigKey(current.target_char)}</kbd> · </span>
                          : null}
                        {current.key_finger ? <>usually {FINGER_LABEL[current.key_finger]} · </> : null}
                        Spot in the wrong place? Shift+click the real key and the map follows
                      </p>
                    </div>
                    <div className="press-count">
                      <b>{cursor + 1}</b><span className="muted">/ {items.length}</span>
                      <span className="small muted">{(current.t_ms / 1000).toFixed(2)} s</span>
                    </div>
                  </div>
                  <div className="hands">
                    {[FINGERS.slice(0, 5), FINGERS.slice(5)].map((hand, h) => (
                      <div key={h} className="hand">
                        <span className="hand-name small muted">{h === 0 ? "← Left hand" : "Right hand →"}</span>
                        {hand.map((f) => (
                          <button
                            key={f}
                            className={`finger ${label?.finger === f ? "chosen" : ""} ${current.key_finger === f ? "suggested" : ""}`}
                            onClick={() => setLabel({ finger: f, status: "labeled" }, mode === "finger")}
                          >
                            <kbd>{SHORTCUT[f]}</kbd>
                            <span>{FINGER_LABEL[f].replace(/^(Left|Right) /, "")}</span>
                          </button>
                        ))}
                      </div>
                    ))}
                  </div>
                  <div className="row small muted">
                    <button onClick={() => current.key_finger && setLabel({ finger: current.key_finger, status: "labeled" })} disabled={!current.key_finger || mode !== "finger"}>
                      Accept usual finger (Enter)
                    </button>
                    <button className={label?.status === "ambiguous" ? "chosen-btn" : ""} onClick={() => setLabel({ finger: null, status: "ambiguous" })}>
                      Can't tell (x)
                    </button>
                    <button onClick={() => setLabel(null)}>Clear (⌫)</button>
                  </div>
                </div>
                {fly && (
                  <div key={`fly-${fly.id}`} className={`press-card fly fly-${fly.dir}`} aria-hidden>
                    <div className="press-head">
                      <div className={`big-key ${fly.key.length > 1 ? "wide" : ""}`}>{fly.key}</div>
                      <div className="press-q"><h3>{fly.verdict}</h3></div>
                    </div>
                  </div>
                )}
              </div>
            )}
          </>
        )}
      </section>

      <aside className="panel label-side">
        <label className="field">
          Labeler
          <input value={labeler} placeholder="your name or id" onChange={(e) => setLabeler(e.target.value.trim())} />
        </label>
        {session && (
          <>
            <div className="progress">
              <div style={{ width: `${items.length ? (doneCount / items.length) * 100 : 0}%` }} />
            </div>
            <p className="small muted">
              {mode === "finger"
                ? `${doneCount}/${items.length} labeled · ${mismatches} not the usual finger`
                : `${doneCount}/${items.length} frames corrected`}
            </p>
            {mode === "keypoints" && (
              <div className="field">
                <span>Model: <span className="small">{modelInfo}</span></span>
                <label className="filebtn">Load .onnx…<input type="file" accept=".onnx" hidden onChange={(e) => e.target.files?.[0] && pickModel(e.target.files[0])} /></label>
                <span>Keyboard map: <span className="small">{sessionMap ? `${sessionMap.name} (${sessionMap.keys.length} keys${importedMap ? ", loaded or edited here" : ", from the recording"})` : "none"}</span></span>
                <label className="filebtn">Load keyboard_map.json…<input type="file" accept=".json" hidden onChange={(e) => e.target.files?.[0] && pickMap(e.target.files[0])} /></label>
              </div>
            )}
            {align && (
              <div className="field realign small">
                <span>
                  Map re-aligned from {align.anchors.length} click{align.anchors.length === 1 ? "" : "s"}
                  {align.base.split ? " (each half fitted on its own)" : ""}. Saved in labels.json.
                </span>
                <button onClick={() => { setImportedMap(align.prevImported); setAlign(null); }}>Undo re-align</button>
              </div>
            )}
            <label className="check small">
              <input type="checkbox" checked={onlyUnlabeled} onChange={(e) => setOnlyUnlabeled(e.target.checked)} /> skip labeled when moving
            </label>
            <ol className="events" ref={listRef}>
              {items.map((i, n) => {
                const e = session.events[i];
                const l = labels[i];
                const off = l?.finger && e.key_finger && l.finger !== e.key_finger;
                return (
                  <li key={i} className={n === cursor ? "sel" : ""} onClick={() => setCursor(n)}>
                    <kbd>{keyName(e.key)}</kbd>
                    <span className="muted small">{(e.t_ms / 1000).toFixed(2)}s</span>
                    <span className={`tag ${off ? "off" : ""}`}>
                      {mode === "keypoints"
                        ? (kpLabels[i] ? (kpLabels[i].status === "ok" ? "✓ pts" : "✗") : "—") + (l?.finger ? ` ${l.finger}` : "")
                        : l ? (l.status === "ambiguous" ? "?" : l.finger) : "—"}
                    </span>
                  </li>
                );
              })}
            </ol>
          </>
        )}
        <details className="small muted">
          <summary>Shortcuts</summary>
          <p>Left hand: a s d f v (pinky→thumb). Right hand: n j k l ; (thumb→pinky).</p>
          <p>Enter accept the usual finger · x can't tell · ⌫ clear · ↑/↓ prev/next · space replay · ←/→ frame step · h highlight on/off.</p>
          <p>The glowing spot is the key's place on the keyboard map. Keys not on the map: click the key in the picture once. Spot off because the keyboard moved: Shift+click where the key really is and the whole map (or that half, for a split map) follows; click 2–3 keys far apart to fix rotation too. Alt+click moves only that key. All of it is saved in labels.json.</p>
          <p>Fingertips tab: drag points to fix them · right-click a point = hidden/unsure · finger keys set which finger pressed (no auto-advance) · p put that fingertip on the key · Enter save and next · u unusable frame · m re-run model · ⌫ clear.</p>
        </details>
      </aside>
    </main>
  );
}
