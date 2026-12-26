import { useCallback, useEffect, useRef, useState } from "react";
import { authClient } from "../lib/auth";
import {
  type Corpus, type Mode, type Unit, PASS, STAGES, UNITS, buildCorpus, buildDrill, comboFingers, focusSpans,
} from "../lib/curriculum";
import { FINGER_LABEL, type Finger } from "../lib/fingers";
import { type HandModel, loadModel } from "../lib/handModel";
import { type KeyboardMap, loadMap } from "../lib/keyboardMap";
import {
  EMPTY_PROGRESS, type AttemptDetails, type AttemptInput, type Progress, fetchProgress, lessonsCompleted, saveAttempt,
} from "../lib/progress";
import { loadQuotes } from "../lib/quotes";
import { TechniqueScorer, type TechniqueSummary, describeMiss } from "../lib/technique";
import { ProgressView } from "./ProgressView";
import { TechniqueCamera } from "./TechniqueCamera";
import { type DrillResult, TypingDrill } from "./TypingDrill";

type Phase =
  | { name: "intro" }
  | { name: "drill"; mode: Mode; text: string; key: number }
  | { name: "checking"; mode: Mode; result: DrillResult }
  | { name: "result"; mode: Mode; attempt: AttemptInput; result: DrillResult; tech: TechniqueSummary | null; saveError?: string };

const MIN_SEEN = 10; // camera-attributed presses needed before a textbook score counts towards passing

const shortFinger = (f: Finger | null) => (f ? FINGER_LABEL[f].replace("Left ", "L ").replace("Right ", "R ") : "?");

/** Curriculum: pick a unit, practise it, take its test (accuracy + camera textbook score), track progress. */
export function Learn() {
  const { data: session } = authClient.useSession();
  const signedIn = Boolean(session?.user);
  const [corpus, setCorpus] = useState<Corpus | null>(null);
  const [loadError, setLoadError] = useState("");
  const [saved, setSaved] = useState<Progress>(EMPTY_PROGRESS);
  const progress = signedIn ? saved : EMPTY_PROGRESS;
  const [view, setView] = useState<"lesson" | "progress">("lesson");
  const [unitId, setUnitId] = useState<string | null>(null);
  const [phase, setPhase] = useState<Phase>({ name: "intro" });

  // Camera + model + keyboard map = textbook scoring.
  const videoRef = useRef<HTMLVideoElement>(null);
  const [stream, setStream] = useState<MediaStream | null>(null);
  const [mirrored, setMirrored] = useState(true);
  const [model, setModel] = useState<HandModel | null>(null);
  const [modelError, setModelError] = useState("");
  const [map] = useState<KeyboardMap | null>(loadMap);
  const scorerRef = useRef<TechniqueScorer | null>(null);
  const [tech, setTech] = useState<TechniqueSummary | null>(null);

  useEffect(() => {
    loadQuotes().then((q) => setCorpus(buildCorpus(q)), (e) => setLoadError(String(e)));
  }, []);

  const refreshProgress = useCallback(() => {
    if (signedIn) fetchProgress().then(setSaved, () => setSaved(EMPTY_PROGRESS));
  }, [signedIn]);
  useEffect(refreshProgress, [refreshProgress]);

  // Load the model the first time the camera comes on.
  useEffect(() => {
    if (!stream || model || modelError) return;
    loadModel("/models/fingertips.onnx").then(setModel, (e) =>
      setModelError(`No fingertip model (${(e as Error).message}). Copy one in with npm run copy-model.`));
  }, [stream, model, modelError]);

  useEffect(() => () => scorerRef.current?.dispose(), []);
  // Stop a replaced camera stream, and the camera when leaving the page.
  useEffect(() => () => stream?.getTracks().forEach((t) => t.stop()), [stream]);

  const mappedKeys = map?.keys.length ?? 0;
  const canScore = Boolean(stream && model && mappedKeys >= 10);

  const recommended = UNITS.find((u) => !progress.units[u.id]?.passed) ?? UNITS[UNITS.length - 1];
  const unit = UNITS.find((u) => u.id === unitId) ?? recommended;

  const start = useCallback((mode: Mode, u: Unit = unit) => {
    if (!corpus) return;
    setUnitId(u.id); // pin it: passing the recommended unit moves "recommended" on to the next one
    scorerRef.current?.dispose();
    scorerRef.current = null;
    setTech(null);
    if (canScore && videoRef.current) {
      const s = new TechniqueScorer(model!, videoRef.current, map!, mirrored);
      s.onChange = () => setTech(s.summary());
      scorerRef.current = s;
    }
    setPhase({ name: "drill", mode, text: buildDrill(u, corpus, mode), key: Date.now() });
  }, [corpus, unit, canScore, model, map, mirrored]);

  const selectUnit = (u: Unit) => {
    scorerRef.current?.dispose();
    scorerRef.current = null;
    setUnitId(u.id);
    setView("lesson");
    setPhase({ name: "intro" });
  };

  const showProgress = () => {
    scorerRef.current?.dispose();
    scorerRef.current = null;
    setView("progress");
    setPhase({ name: "intro" });
  };

  const finish = useCallback(async (mode: Mode, result: DrillResult) => {
    const scorer = scorerRef.current;
    if (scorer) {
      setPhase({ name: "checking", mode, result });
      await scorer.drain();
    }
    const summary = scorer?.summary() ?? null;
    const attempt = toAttempt(unit, mode, result, summary);
    setPhase({ name: "result", mode, attempt, result, tech: summary });
    if (!signedIn) return;
    try {
      await saveAttempt(attempt);
      refreshProgress();
    } catch (e) {
      setPhase((p) => (p.name === "result" ? { ...p, saveError: (e as Error).message } : p));
    }
  }, [unit, signedIn, refreshProgress]);

  const unitIndex = UNITS.indexOf(unit);
  const nextUnit = UNITS[unitIndex + 1];

  // Enter / t shortcuts outside a drill.
  useEffect(() => {
    if (phase.name !== "intro" && phase.name !== "result") return;
    const onKey = (e: KeyboardEvent) => {
      if (e.target instanceof HTMLElement && e.target.matches("input, select, textarea, button")) return;
      if (e.key === "Enter") {
        e.preventDefault();
        if (phase.name === "result" && phase.attempt.passed && nextUnit) selectUnit(nextUnit);
        else start("practice");
      } else if (e.key === "t") {
        e.preventDefault();
        start("test");
      }
    };
    window.addEventListener("keydown", onKey);
    return () => window.removeEventListener("keydown", onKey);
  });

  return (
    <div className="learn">
      <nav className="units panel">
        <div className="seg">
          <button className={view === "lesson" ? "chip active" : "chip"} onClick={() => setView("lesson")}>Lessons</button>
          <button className={view === "progress" ? "chip active" : "chip"} onClick={showProgress}>Progress</button>
        </div>
        {signedIn ? (
          <button className="learn-summary" onClick={showProgress} title="Open progress">
            <span><b>{lessonsCompleted(progress, UNITS.map((u) => u.id))}</b>/{UNITS.length} lessons</span>
            <span><b>{progress.summary.bestWpm ?? "–"}</b> best wpm</span>
            <span><b>{progress.summary.avgAccuracy != null ? `${progress.summary.avgAccuracy}%` : "–"}</b> avg acc</span>
            <span><b>{progress.summary.avgTextbook != null ? `${progress.summary.avgTextbook}%` : "–"}</b> textbook</span>
          </button>
        ) : (
          <p className="muted small">Sign in to save your progress.</p>
        )}
        {STAGES.map((st) => (
          <div key={st.n} className="stage">
            <h3>{st.n}. {st.title}</h3>
            <ul>
              {UNITS.filter((u) => u.stage === st.n).map((u) => {
                const p = progress.units[u.id];
                return (
                  <li key={u.id}>
                    <button className={`unit-btn${u.id === unit.id && view === "lesson" ? " active" : ""}`} onClick={() => selectUnit(u)}>
                      <span className={`unit-mark ${p?.passed ? "passed" : p ? "tried" : ""}`} aria-label={p?.passed ? "passed" : p ? "practised" : "not started"}>
                        {p?.passed ? "✓" : p ? "•" : ""}
                      </span>
                      <span className="unit-title">{u.title}</span>
                      {u.id === recommended.id && !p?.passed && <span className="unit-next">next</span>}
                    </button>
                  </li>
                );
              })}
            </ul>
          </div>
        ))}
      </nav>

      <main className="lesson">
        {view === "progress" ? (
          <ProgressView progress={progress} signedIn={signedIn} onOpen={(id) => selectUnit(UNITS.find((u) => u.id === id)!)} />
        ) : (
          <>
            <section className="panel lesson-head">
              <div className="lesson-info">
                <p className="muted small">Stage {unit.stage} · {STAGES[unit.stage - 1].title}</p>
                <h2>{unit.title}</h2>
                <p>{unit.blurb}</p>
                <FocusChips unit={unit} />
                <UnitBest unit={unit} progress={progress} />
              </div>
              <TechniqueCamera
                videoRef={videoRef} stream={stream} onStream={setStream} mirrored={mirrored} onMirrored={setMirrored}
                model={model} modelError={modelError} mappedKeys={mappedKeys} live={phase.name === "drill" ? tech : null}
              />
            </section>

            <section className="panel">
              {loadError && <p className="error">{loadError}</p>}
              {!corpus && !loadError && <p className="muted">Loading…</p>}
              {corpus && phase.name === "intro" && (
                <div className="lesson-start">
                  <p>
                    <b>Practice</b> rounds are untimed warm-ups. The <b>test</b> passes at {PASS.accuracy}% accuracy
                    {canScore ? <> and a {PASS.textbook}% textbook score (the share of presses the camera saw made with the right finger).</> : <>; turn on the camera for a textbook score too.</>}
                  </p>
                  <div className="row">
                    <button className="primary" onClick={() => start("practice")}>Practice <kbd>Enter</kbd></button>
                    <button onClick={() => start("test")}>Take the test <kbd>t</kbd></button>
                  </div>
                </div>
              )}
              {phase.name === "drill" && (
                <>
                  <p className={`mode-tag ${phase.mode}`}>{phase.mode === "test" ? "Test" : "Practice"}</p>
                  <TypingDrill
                    key={phase.key}
                    text={phase.text}
                    focus={unit.focus}
                    onKeyDown={(e) => scorerRef.current?.press(e.code)}
                    onFinish={(r) => void finish(phase.mode, r)}
                    onEscape={() => start(phase.mode)}
                  />
                </>
              )}
              {phase.name === "checking" && (
                <p className="muted">Checking your fingers… {tech?.pending ?? 0} presses left.</p>
              )}
              {phase.name === "result" && (
                <Result
                  unit={unit} phase={phase} signedIn={signedIn} nextUnit={nextUnit}
                  onPractice={() => start("practice")} onTest={() => start("test")} onNext={() => nextUnit && selectUnit(nextUnit)}
                />
              )}
            </section>
          </>
        )}
      </main>
    </div>
  );
}

/** Build the saved attempt from a finished drill and the camera summary. */
function toAttempt(unit: Unit, mode: Mode, r: DrillResult, tech: TechniqueSummary | null): AttemptInput {
  const focus: Record<string, [number, number]> = {};
  for (const sp of focusSpans(r.text, unit.focus)) {
    const f = (focus[sp.focus] ??= [0, 0]);
    f[1]++;
    if (r.firstTry.slice(sp.start, sp.end).every(Boolean)) f[0]++;
  }
  const missed: Record<string, number> = {};
  r.firstTry.forEach((ok, i) => {
    if (!ok) missed[r.text[i]] = (missed[r.text[i]] ?? 0) + 1;
  });
  const fingers: Record<string, [number, number]> = {};
  for (const [f, v] of Object.entries(tech?.perFinger ?? {})) fingers[f] = [v.correct, v.seen];

  const measured = tech !== null && tech.score !== null && tech.seen >= MIN_SEEN && tech.coverage >= PASS.minTextbookCoverage;
  const textbook = tech?.score ?? null;
  const passed = mode === "test" && r.accuracy >= PASS.accuracy && (!measured || (textbook ?? 0) >= PASS.textbook);
  const details: AttemptDetails = { focus, missed, fingers, textbookCoverage: tech ? Math.round(tech.coverage * 100) / 100 : undefined };
  return {
    unitId: unit.id, kind: mode, wpm: r.wpm, accuracy: r.accuracy, textbook, textbookKeys: tech?.seen ?? 0,
    keys: r.keys, durationMs: Math.round(r.durationMs), passed, details,
  };
}

function FocusChips({ unit }: { unit: Unit }) {
  if (!unit.focus.length || unit.review) return null;
  return (
    <ul className="focus-chips">
      {unit.focus.map((f) => {
        const { fingers, motion } = comboFingers(f);
        return (
          <li key={f} className="focus-chip">
            <b>{f}</b>
            <span className="muted small">{fingers.map(shortFinger).join(" → ")}</span>
            {unit.kind === "combos" && <span className={`motion ${motion.replace(" ", "-")}`}>{motion}</span>}
          </li>
        );
      })}
    </ul>
  );
}

function UnitBest({ unit, progress }: { unit: Unit; progress: Progress }) {
  const p = progress.units[unit.id];
  if (!p?.tests) return null;
  return (
    <p className="muted small">
      {p.passed ? "Passed" : "Not passed yet"} · best test {p.bestAccuracy ?? "–"}% accuracy
      {p.bestTextbook != null && <>, {p.bestTextbook}% textbook</>}, {p.bestWpm ?? "–"} wpm · {p.tests} test{p.tests === 1 ? "" : "s"}
    </p>
  );
}

function Result({ unit, phase, signedIn, nextUnit, onPractice, onTest, onNext }: {
  unit: Unit;
  phase: Extract<Phase, { name: "result" }>;
  signedIn: boolean;
  nextUnit: Unit | undefined;
  onPractice: () => void;
  onTest: () => void;
  onNext: () => void;
}) {
  const { attempt: a, tech, mode } = phase;
  const measured = tech && tech.score !== null && tech.seen >= MIN_SEEN && tech.coverage >= PASS.minTextbookCoverage;
  const focus = Object.entries(a.details.focus ?? {}).sort((x, y) => x[1][0] / x[1][1] - y[1][0] / y[1][1]);
  const missed = Object.entries(a.details.missed ?? {}).sort((x, y) => y[1] - x[1]).slice(0, 8);
  const accOk = a.accuracy >= PASS.accuracy;
  const tbOk = !measured || (a.textbook ?? 0) >= PASS.textbook;

  return (
    <div className="result">
      {mode === "test" && (
        <p className={`verdict ${a.passed ? "pass" : "fail"}`}>
          {a.passed ? "✓ Test passed" : "✗ Not passed yet"}
          {!a.passed && <span className="muted"> · {!accOk ? `accuracy needs ${PASS.accuracy}%` : `textbook score needs ${PASS.textbook}%`}</span>}
        </p>
      )}
      <div className="stats result-stats">
        <div><b className={mode === "test" && !accOk ? "bad-text" : ""}>{a.accuracy}%</b><span>accuracy</span></div>
        <div>
          <b className={mode === "test" && !tbOk ? "bad-text" : ""}>{a.textbook != null ? `${a.textbook}%` : "–"}</b>
          <span>textbook</span>
        </div>
        <div><b>{a.wpm}</b><span>wpm</span></div>
      </div>
      <p className="muted small">
        {tech
          ? <>Textbook score from {tech.seen} of {tech.checked} presses the camera could attribute to a finger{!measured && " (too few to count towards passing)"}.</>
          : "No textbook score: turn on the camera (with a fingertip model and a keyboard map) to measure which finger presses each key."}
      </p>

      {focus.length > 0 && (
        <>
          <h3>Focus</h3>
          <ul className="focus-chips">
            {focus.map(([f, [clean, total]]) => (
              <li key={f} className={`focus-chip ${clean / total < 0.8 ? "weak" : ""}`}>
                <b>{f}</b><span className="small">{clean}/{total} clean</span>
              </li>
            ))}
          </ul>
        </>
      )}
      {missed.length > 0 && (
        <p className="small"><span className="muted">Missed most:</span> {missed.map(([c, n]) => <span key={c} className="miss"><kbd>{c === " " ? "space" : c}</kbd>×{n}</span>)}</p>
      )}
      {tech && tech.misses.length > 0 && (
        <>
          <h3>Wrong fingers</h3>
          <ul className="misses small">
            {tech.misses.slice(0, 5).map(({ check, count }) => <li key={`${check.code}${check.detected}`}>{describeMiss(check)} ×{count}</li>)}
          </ul>
        </>
      )}

      {!signedIn && <p className="muted small">Not saved: sign in to keep your progress.</p>}
      {phase.saveError && <p className="error small">{phase.saveError}</p>}
      <div className="row">
        {a.passed && nextUnit ? (
          <button className="primary" onClick={onNext}>Next: {nextUnit.title} <kbd>Enter</kbd></button>
        ) : (
          <button className="primary" onClick={onPractice}>Practice again <kbd>Enter</kbd></button>
        )}
        <button onClick={onTest}>{mode === "test" ? "Retake test" : "Take the test"} <kbd>t</kbd></button>
        {a.passed && nextUnit && <button onClick={onPractice}>Practice {unit.title}</button>}
      </div>
    </div>
  );
}
