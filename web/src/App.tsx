import { useCallback, useEffect, useLayoutEffect, useRef, useState } from "react";
import { CameraPanel } from "./components/CameraPanel";
import { CODE_TO_FINGER, FINGER_LABEL, expectedFinger, expectedShift } from "./lib/fingers";
import { loadQuotes, pickQuote, type LengthFilter, type Quote } from "./lib/quotes";
import { SessionRecorder, downloadBlob, type RecordedSession, type SessionMeta } from "./lib/recorder";

type Typing = {
  typed: string;
  startedAt: number | null; // performance.now() of first keystroke
  finishedAt: number | null;
  keystrokes: number; // character keystrokes, including mistakes
  correctKeystrokes: number;
};

const EMPTY: Typing = { typed: "", startedAt: null, finishedAt: null, keystrokes: 0, correctKeystrokes: 0 };
const TAIL_MS = 500; // keep recording briefly after the last key so the final press is fully on video

function stats(t: Typing, text: string, now: number) {
  const end = t.finishedAt ?? now;
  const elapsed = t.startedAt ? end - t.startedAt : 0;
  const minutes = elapsed > 500 ? elapsed / 60000 : 0;
  let correctChars = 0;
  for (let i = 0; i < t.typed.length; i++) if (t.typed[i] === text[i]) correctChars++;
  return {
    wpm: minutes ? Math.round(correctChars / 5 / minutes) : 0,
    accuracy: t.keystrokes ? Math.round((t.correctKeystrokes / t.keystrokes) * 1000) / 10 : 100,
  };
}

function isFormField(el: EventTarget | null) {
  return el instanceof HTMLElement && el.matches("input, select, textarea");
}

export default function App() {
  const [quotes, setQuotes] = useState<Quote[]>([]);
  const [loadError, setLoadError] = useState("");
  const [filter, setFilter] = useState<LengthFilter>("short");
  const [quote, setQuote] = useState<Quote | null>(null);
  const [typing, setTyping] = useState<Typing>(EMPTY);
  const [now, setNow] = useState(0);

  const videoRef = useRef<HTMLVideoElement>(null);
  const [stream, setStream] = useState<MediaStream | null>(null);
  const [recordEnabled, setRecordEnabled] = useState(false);
  const [meta, setMeta] = useState<SessionMeta>({
    participant_id: "",
    camera_placement: "top-down",
    preview_mirrored: true,
  });
  const recorderRef = useRef<SessionRecorder | null>(null);
  const [recording, setRecording] = useState(false);
  const [sessions, setSessions] = useState<RecordedSession[]>([]);
  const [autoDownload, setAutoDownload] = useState(false);

  // Refs so the global key handler always sees current values.
  const typingRef = useRef(typing);
  const quoteRef = useRef(quote);
  const metaRef = useRef(meta);
  useLayoutEffect(() => {
    typingRef.current = typing;
    quoteRef.current = quote;
    metaRef.current = meta;
  });

  useEffect(() => {
    loadQuotes().then(
      (qs) => {
        setQuotes(qs);
        setQuote(pickQuote(qs, "short"));
      },
      (e) => setLoadError(String(e)),
    );
  }, []);

  const nextQuote = useCallback(
    (f: LengthFilter = filter) => {
      if (!quotes.length) return;
      setQuote((prev) => pickQuote(quotes, f, prev?.id));
      setTyping(EMPTY);
    },
    [quotes, filter],
  );

  // One recording per quote: start when a quote is shown, discard if abandoned.
  useEffect(() => {
    if (!recordEnabled || !stream || !quote || !videoRef.current) return;
    const rec = new SessionRecorder(stream, videoRef.current, quote, metaRef.current);
    recorderRef.current = rec;
    rec.ready().then(() => setRecording(rec.isRecording));
    return () => {
      // A finished recording is handed to finishRecording (ref cleared); only discard abandoned ones.
      if (recorderRef.current !== rec) return;
      recorderRef.current = null;
      setRecording(false);
      void rec.stop(null);
    };
  }, [recordEnabled, stream, quote]);

  const finishRecording = useCallback(
    (final: Typing, text: string) => {
      const rec = recorderRef.current;
      if (!rec) return;
      recorderRef.current = null;
      const result = { completed: true, ...stats(final, text, performance.now()) };
      setTimeout(async () => {
        setRecording(false);
        const session = await rec.stop(result);
        if (!session) return;
        setSessions((s) => [session, ...s]);
        if (autoDownload) downloadBlob(session.zip, `${session.id}.zip`);
      }, TAIL_MS);
    },
    [autoDownload],
  );

  useEffect(() => {
    const onKey = (e: KeyboardEvent) => {
      if (isFormField(e.target)) return;
      // Keep typing working after clicking a button, and stop Space/Enter from re-clicking it.
      if (e.target instanceof HTMLButtonElement) e.target.blur();
      const q = quoteRef.current;
      const t = typingRef.current;
      const rec = recorderRef.current;
      if (!q) return;

      if (e.type === "keyup") {
        rec?.logKey(e);
        return;
      }
      if (e.ctrlKey || e.metaKey || e.altKey) return;

      if (e.key === "Escape" || (t.finishedAt && (e.key === "Enter" || e.key === " "))) {
        e.preventDefault();
        nextQuote();
        return;
      }
      if (t.finishedAt) return;

      if (e.key === "Backspace") {
        e.preventDefault();
        rec?.logKey(e, { target_index: t.typed.length - 1, key_finger: CODE_TO_FINGER[e.code] ?? null });
        if (t.typed.length) setTyping({ ...t, typed: t.typed.slice(0, -1) });
        return;
      }

      if (e.key.length !== 1) {
        rec?.logKey(e, { key_finger: CODE_TO_FINGER[e.code] ?? null }); // Shift, etc.
        return;
      }

      e.preventDefault(); // stop Space scrolling and Firefox quick-find on ' and /
      const idx = t.typed.length;
      const target = q.text[idx];
      const correct = e.key === target;
      rec?.logKey(e, {
        target_index: idx,
        target_char: target,
        expected_finger: expectedFinger(target),
        expected_shift: expectedShift(target),
        key_finger: CODE_TO_FINGER[e.code] ?? null,
        correct,
      });

      const now = e.timeStamp;
      const typed = t.typed + e.key;
      const next: Typing = {
        typed,
        startedAt: t.startedAt ?? now,
        finishedAt: typed.length >= q.text.length ? now : null,
        keystrokes: t.keystrokes + 1,
        correctKeystrokes: t.correctKeystrokes + (correct ? 1 : 0),
      };
      setTyping(next);
      if (next.finishedAt) finishRecording(next, q.text);
    };
    window.addEventListener("keydown", onKey);
    window.addEventListener("keyup", onKey);
    return () => {
      window.removeEventListener("keydown", onKey);
      window.removeEventListener("keyup", onKey);
    };
  }, [nextQuote, finishRecording]);

  // Tick the live WPM while typing.
  useEffect(() => {
    if (!typing.startedAt || typing.finishedAt) return;
    const id = setInterval(() => setNow(performance.now()), 500);
    return () => clearInterval(id);
  }, [typing.startedAt, typing.finishedAt]);

  const text = quote?.text ?? "";
  const { wpm, accuracy } = stats(typing, text, now);
  const nextChar = text[typing.typed.length];
  const finger = nextChar !== undefined ? expectedFinger(nextChar) : null;
  const shift = nextChar !== undefined ? expectedShift(nextChar) : null;

  return (
    <div className="app">
      <header className="top">
        <h1>Typing Buddy <span>v2</span></h1>
        <div className="controls">
          {(["short", "medium", "long", "any"] as const).map((f) => (
            <button key={f} className={f === filter ? "chip active" : "chip"} onClick={() => { setFilter(f); nextQuote(f); }}>
              {f}
            </button>
          ))}
          <button className="chip" onClick={() => nextQuote()}>new quote (esc)</button>
        </div>
      </header>

      <main className="layout">
        <section className="panel typing">
          {loadError && <p className="error">{loadError}</p>}
          {!quote && !loadError && <p className="muted">Loading quotes…</p>}
          {quote && (
            <>
              <div className="stats">
                <div><b>{wpm}</b><span>wpm</span></div>
                <div><b>{accuracy}%</b><span>accuracy</span></div>
                <div><b>{typing.typed.length}/{text.length}</b><span>chars</span></div>
              </div>

              <p className="quote" aria-label={text}>
                {[...text].map((ch, i) => {
                  const typedCh = typing.typed[i];
                  const cls =
                    typedCh === undefined ? (i === typing.typed.length ? "cur" : "") : typedCh === ch ? "ok" : "bad";
                  return (
                    <span key={i} className={cls}>
                      {typedCh !== undefined && typedCh !== ch && ch === " " ? "·" : ch}
                    </span>
                  );
                })}
              </p>
              <p className="author">— {quote.author}</p>

              {typing.finishedAt ? (
                <p className="done">Done: {wpm} wpm, {accuracy}% accuracy. Press <kbd>Enter</kbd> for the next quote.</p>
              ) : (
                <p className="hint">
                  {typing.startedAt ? "Next key" : "Start typing"}:{" "}
                  <kbd>{nextChar === " " ? "space" : nextChar}</kbd>{" "}
                  {finger && <>with your <b>{FINGER_LABEL[finger]}</b></>}
                  {shift && <> + <b>{shift === "ShiftLeft" ? "left" : "right"} shift</b></>}
                </p>
              )}
            </>
          )}
        </section>

        <aside className="side">
          <CameraPanel
            videoRef={videoRef}
            stream={stream}
            onStream={setStream}
            recordEnabled={recordEnabled}
            onRecordEnabled={setRecordEnabled}
            meta={meta}
            onMeta={setMeta}
            recording={recording}
          />

          {(recordEnabled || sessions.length > 0) && (
            <section className="panel">
              <header className="panel-head">
                <h2>Recorded sessions</h2>
                <label className="check small">
                  <input type="checkbox" checked={autoDownload} onChange={(e) => setAutoDownload(e.target.checked)} />
                  auto-download
                </label>
              </header>
              {sessions.length === 0 && <p className="muted small">Finish a quote to save a session (video + keystrokes).</p>}
              <ul className="sessions">
                {sessions.map((s) => (
                  <li key={s.id}>
                    <div>
                      <b>{s.createdAt.toLocaleTimeString()}</b>
                      <span className="muted small"> {s.keyCount} keys · {s.frameCount} frames · {(s.durationMs / 1000).toFixed(1)}s · {(s.zip.size / 1e6).toFixed(1)} MB</span>
                    </div>
                    <div className="row">
                      <button onClick={() => downloadBlob(s.zip, `${s.id}.zip`)}>Download</button>
                      <button onClick={() => setSessions((all) => all.filter((x) => x.id !== s.id))}>Delete</button>
                    </div>
                  </li>
                ))}
              </ul>
              {sessions.length > 0 && (
                <p className="muted small">Unzip into <code>ml/data/sessions/</code>. Sessions live in memory until downloaded.</p>
              )}
            </section>
          )}
        </aside>
      </main>
    </div>
  );
}
