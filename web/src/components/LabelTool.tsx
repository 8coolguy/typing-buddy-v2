import { useCallback, useEffect, useMemo, useRef, useState } from "react";
import { unzipSync, strFromU8 } from "fflate";
import { FINGERS, FINGER_LABEL, type Finger } from "../lib/fingers";
import { downloadBlob, type FrameLog, type KeyEventLog } from "../lib/recorder";

// Home-row shortcuts: left hand a s d f v, right hand n j k l ;
const SHORTCUT: Record<Finger, string> = {
  L_pinky: "a", L_ring: "s", L_middle: "d", L_index: "f", L_thumb: "v",
  R_thumb: "n", R_index: "j", R_middle: "k", R_ring: "l", R_pinky: ";",
};
const KEY_TO_FINGER = Object.fromEntries(Object.entries(SHORTCUT).map(([f, k]) => [k, f as Finger]));

type Label = { finger: Finger | null; status: "labeled" | "ambiguous" };
type LabelsFile = {
  schema_version: 1;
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
  const videoRef = useRef<HTMLVideoElement>(null);
  const loopRef = useRef<number>(0);
  const listRef = useRef<HTMLOListElement>(null);

  // Indexes into session.events of the key presses to label.
  const items = useMemo(
    () => (session ? session.events.flatMap((e, i) => (e.type === "down" && !e.repeat ? [i] : [])) : []),
    [session],
  );
  const current = session && items.length ? session.events[items[cursor]] : null;
  const doneCount = items.filter((i) => labels[i]).length;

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
      const type = videoPath.endsWith("mp4") ? "video/mp4" : "video/webm";
      const id = String(meta.session_id ?? keys.session_id ?? file.name);

      // Resume order: labels.json in the zip, then this browser's autosave.
      const restored: Record<number, Label> = {};
      const labelsPath = find("labels.json");
      const saved = labelsPath ? strFromU8(files[labelsPath]) : localStorage.getItem(storageKey(id));
      if (saved) {
        for (const l of (JSON.parse(saved) as LabelsFile).labels) restored[l.event_index] = { finger: l.finger, status: l.status };
      }
      setLabels(restored);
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
      schema_version: 1,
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
    };
  }, [session, labels, labeler]);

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
    (label: Label | null) => {
      if (!items.length) return;
      const idx = items[cursor];
      setLabels((all) => {
        const next = { ...all };
        if (label) next[idx] = label;
        else delete next[idx];
        return next;
      });
      if (label) move(1);
    },
    [cursor, items, move],
  );

  useEffect(() => {
    const onKey = (e: KeyboardEvent) => {
      if (!session || (e.target instanceof HTMLElement && e.target.matches("input, select, textarea"))) return;
      if (e.ctrlKey || e.metaKey || e.altKey) return;
      if (e.target instanceof HTMLButtonElement) e.target.blur();
      const k = e.key.toLowerCase();
      const v = videoRef.current;
      let handled = true;
      if (k in KEY_TO_FINGER) setLabel({ finger: KEY_TO_FINGER[k], status: "labeled" });
      else if (k === "enter" && current?.key_finger) setLabel({ finger: current.key_finger, status: "labeled" });
      else if (k === "x") setLabel({ finger: null, status: "ambiguous" });
      else if (k === "backspace" || k === "delete") setLabel(null);
      else if (k === "arrowdown" || k === "]") move(1);
      else if (k === "arrowup" || k === "[") move(-1);
      else if (k === " " || k === "r") replay();
      else if (k === "arrowleft" && v) seek(v.currentTime * 1000 - frameStepMs);
      else if (k === "arrowright" && v) seek(v.currentTime * 1000 + frameStepMs);
      else handled = false;
      if (handled) e.preventDefault();
    };
    window.addEventListener("keydown", onKey);
    return () => window.removeEventListener("keydown", onKey);
  }, [session, current, setLabel, move, replay, seek, frameStepMs]);

  function exportLabels() {
    const f = buildLabelsFile();
    if (f) downloadBlob(new Blob([JSON.stringify(f, null, 2)], { type: "application/json" }), "labels.json");
  }

  const label = current && items.length ? labels[items[cursor]] : undefined;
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
            <label className="filebtn">
              {session ? "Open another zip" : "Open session zip"}
              <input type="file" accept=".zip" onChange={(e) => e.target.files?.[0] && openZip(e.target.files[0])} />
            </label>
            {session && <button className="primary" onClick={exportLabels}>Export labels.json</button>}
          </div>
        </header>
        {error && <p className="error">{error}</p>}

        {!session && (
          <div className="dropzone"
            onDragOver={(e) => e.preventDefault()}
            onDrop={(e) => { e.preventDefault(); const f = e.dataTransfer.files[0]; if (f) void openZip(f); }}>
            <p>Drop a session zip recorded on the typing page.</p>
            <p className="muted small">Labels autosave in this browser and export as <code>labels.json</code>. Put it next to <code>keystrokes.json</code> in <code>ml/data/sessions/&lt;id&gt;/</code>.</p>
          </div>
        )}

        {session && (
          <>
            <div className="label-video">
              <video
                ref={videoRef}
                src={session.videoUrl}
                muted
                playsInline
                className={mirrored ? "mirrored" : ""}
                onLoadedMetadata={(e) => {
                  // MediaRecorder WebM has no duration until we seek past the end once.
                  const v = e.currentTarget;
                  if (!Number.isFinite(v.duration)) {
                    v.currentTime = 1e9;
                    v.addEventListener("seeked", () => current && seek(current.t_ms), { once: true });
                  } else if (current) seek(current.t_ms);
                }}
              />
              {current && (
                <div className="overlay">
                  <kbd>{current.key === " " ? "space" : current.key}</kbd>
                  <span>t = {current.t_ms.toFixed(0)} ms</span>
                </div>
              )}
            </div>

            <div className="row label-transport">
              <button onClick={() => move(-1)}>↑ Prev</button>
              <button onClick={replay}>Replay press (space)</button>
              <button onClick={() => move(1)}>Next ↓</button>
              <span className="muted small">← → step one frame</span>
              <label className="check small push">
                <input type="checkbox" checked={mirrored} onChange={(e) => setMirrored(e.target.checked)} /> mirror
              </label>
            </div>

            {current && (
              <div className="label-card">
                <p className="small muted">
                  Press {cursor + 1} of {items.length}
                  {current.target_char !== undefined && <> · target <kbd>{current.target_char === " " ? "space" : current.target_char}</kbd></>}
                  {current.expected_finger && <> · expected {FINGER_LABEL[current.expected_finger]}</>}
                  {current.key_finger && <> · key normally pressed by {FINGER_LABEL[current.key_finger]}</>}
                </p>
                <div className="hands">
                  {[FINGERS.slice(0, 5), FINGERS.slice(5)].map((hand, h) => (
                    <div key={h} className="hand">
                      <span className="hand-name small muted">{h === 0 ? "Left hand" : "Right hand"}</span>
                      {hand.map((f) => (
                        <button
                          key={f}
                          className={`finger ${label?.finger === f ? "chosen" : ""} ${current.key_finger === f ? "suggested" : ""}`}
                          onClick={() => setLabel({ finger: f, status: "labeled" })}
                        >
                          <kbd>{SHORTCUT[f]}</kbd>
                          <span>{FINGER_LABEL[f].replace(/^(Left|Right) /, "")}</span>
                        </button>
                      ))}
                    </div>
                  ))}
                </div>
                <div className="row small muted">
                  <button onClick={() => current.key_finger && setLabel({ finger: current.key_finger, status: "labeled" })} disabled={!current.key_finger}>
                    Accept suggestion (Enter)
                  </button>
                  <button className={label?.status === "ambiguous" ? "chosen-btn" : ""} onClick={() => setLabel({ finger: null, status: "ambiguous" })}>
                    Can't tell (x)
                  </button>
                  <button onClick={() => setLabel(null)}>Clear (⌫)</button>
                </div>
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
              {doneCount}/{items.length} labeled · {mismatches} not the usual finger
            </p>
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
                      {l ? (l.status === "ambiguous" ? "?" : l.finger) : "—"}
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
          <p>Enter accept suggestion · x can't tell · ⌫ clear · ↑/↓ prev/next · space replay · ←/→ frame step.</p>
        </details>
      </aside>
    </main>
  );
}
