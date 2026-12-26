import { useEffect, useLayoutEffect, useMemo, useRef, useState, type ReactNode } from "react";
import { focusSpans } from "../lib/curriculum";
import { FINGER_LABEL, expectedFinger, expectedShift } from "../lib/fingers";

export interface DrillResult {
  text: string;
  wpm: number;
  accuracy: number;
  keys: number;
  correctKeys: number;
  durationMs: number;
  /** Per character of `text`: typed right on the first try. */
  firstTry: boolean[];
}

interface State {
  typed: string;
  startedAt: number | null;
  keys: number;
  correctKeys: number;
  firstTry: (boolean | undefined)[];
  endedAt: number | null;
}

const isFormField = (el: EventTarget | null) => el instanceof HTMLElement && el.matches("input, select, textarea");

function measure(s: State, text: string, end: number) {
  const elapsed = s.startedAt ? end - s.startedAt : 0;
  const minutes = elapsed > 500 ? elapsed / 60000 : 0;
  let right = 0;
  for (let i = 0; i < s.typed.length; i++) if (s.typed[i] === text[i]) right++;
  return {
    wpm: minutes ? Math.round(right / 5 / minutes) : 0,
    accuracy: s.keys ? Math.round((s.correctKeys / s.keys) * 1000) / 10 : 100,
    elapsed,
  };
}

/**
 * One passage to type, with the focus combos underlined. Reports every keydown (for the camera
 * technique check) and the result when the last character is typed. Esc calls onEscape.
 */
export function TypingDrill({ text, focus, onKeyDown, onFinish, onEscape, footer }: {
  text: string;
  focus: string[];
  onKeyDown?: (e: KeyboardEvent) => void;
  onFinish: (r: DrillResult) => void;
  onEscape?: () => void;
  footer?: ReactNode;
}) {
  const [s, setS] = useState<State>({ typed: "", startedAt: null, keys: 0, correctKeys: 0, firstTry: [], endedAt: null });
  const [now, setNow] = useState(0);
  const done = s.typed.length >= text.length;
  const ref = useRef({ s, text, onKeyDown, onFinish, onEscape, done });
  useLayoutEffect(() => {
    ref.current = { s, text, onKeyDown, onFinish, onEscape, done };
  });

  const inFocus = useMemo(() => {
    const mark = new Array<boolean>(text.length).fill(false);
    for (const sp of focusSpans(text, focus)) for (let i = sp.start; i < sp.end; i++) mark[i] = true;
    return mark;
  }, [text, focus]);

  useEffect(() => {
    const onKey = (e: KeyboardEvent) => {
      if (isFormField(e.target)) return;
      if (e.target instanceof HTMLButtonElement) e.target.blur(); // keep Space/Enter from re-clicking it
      const { s, text, onKeyDown, onFinish, onEscape, done } = ref.current;
      if (e.ctrlKey || e.metaKey || e.altKey) return;
      if (e.key === "Escape") {
        e.preventDefault();
        onEscape?.();
        return;
      }
      if (done) return;
      if (!e.repeat) onKeyDown?.(e);
      if (e.key === "Backspace") {
        e.preventDefault();
        if (s.typed.length) setS({ ...s, typed: s.typed.slice(0, -1) });
        return;
      }
      if (e.key.length !== 1) return;
      e.preventDefault();
      const idx = s.typed.length;
      const correct = e.key === text[idx];
      const firstTry = [...s.firstTry];
      firstTry[idx] ??= correct;
      const next: State = {
        typed: s.typed + e.key,
        startedAt: s.startedAt ?? e.timeStamp,
        keys: s.keys + 1,
        correctKeys: s.correctKeys + (correct ? 1 : 0),
        firstTry,
        endedAt: s.typed.length + 1 >= text.length ? e.timeStamp : null,
      };
      setS(next);
      if (next.typed.length >= text.length) {
        const m = measure(next, text, e.timeStamp);
        onFinish({
          text, wpm: m.wpm, accuracy: m.accuracy, keys: next.keys, correctKeys: next.correctKeys,
          durationMs: m.elapsed, firstTry: Array.from(text, (_, i) => next.firstTry[i] ?? false),
        });
      }
    };
    window.addEventListener("keydown", onKey);
    return () => window.removeEventListener("keydown", onKey);
  }, []);

  useEffect(() => {
    if (!s.startedAt || done) return;
    const id = setInterval(() => setNow(performance.now()), 500);
    return () => clearInterval(id);
  }, [s.startedAt, done]);

  const { wpm, accuracy } = measure(s, text, s.endedAt ?? now);
  const nextChar = text[s.typed.length];
  const finger = nextChar !== undefined ? expectedFinger(nextChar) : null;
  const shift = nextChar !== undefined ? expectedShift(nextChar) : null;

  return (
    <div className="drill">
      <div className="stats">
        <div><b>{wpm}</b><span>wpm</span></div>
        <div><b>{accuracy}%</b><span>accuracy</span></div>
        <div><b>{s.typed.length}/{text.length}</b><span>chars</span></div>
      </div>
      <p className="quote drill-text" aria-label={text}>
        {[...text].map((ch, i) => {
          const t = s.typed[i];
          const state = t === undefined ? (i === s.typed.length ? "cur" : "") : t === ch ? "ok" : "bad";
          return (
            <span key={i} className={`${state}${inFocus[i] ? " focus" : ""}`}>
              {t !== undefined && t !== ch && ch === " " ? "·" : ch}
            </span>
          );
        })}
      </p>
      {!done && (
        <p className="hint">
          {s.startedAt ? "Next key" : "Start typing"}: <kbd>{nextChar === " " ? "space" : nextChar}</kbd>{" "}
          {finger && <>with your <b>{FINGER_LABEL[finger]}</b></>}
          {shift && <> + <b>{shift === "ShiftLeft" ? "left" : "right"} shift</b></>}
          <span className="muted"> · Esc for a new text</span>
        </p>
      )}
      {footer}
    </div>
  );
}
