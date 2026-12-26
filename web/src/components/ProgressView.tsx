import { useMemo, useRef, useState } from "react";
import { PASS, STAGES, UNITS, unitById } from "../lib/curriculum";
import { FINGER_LABEL, type Finger } from "../lib/fingers";
import { type Attempt, type Progress, lessonsCompleted } from "../lib/progress";

// Categorical slots 1-2 of the dataviz reference palette, dark steps (validated on the panel colour).
const SERIES = { accuracy: "#338ced", textbook: "#e76624" };

export function ProgressView({ progress, signedIn, onOpen }: { progress: Progress; signedIn: boolean; onOpen: (unitId: string) => void }) {
  const tests = useMemo(() => progress.history.filter((a) => a.kind === "test"), [progress]);
  const passed = lessonsCompleted(progress, UNITS.map((u) => u.id));
  const sum = progress.summary;
  const recent = tests.slice(-10);
  const withTb = recent.filter((a) => a.textbook != null);
  const avg = (xs: number[]) => (xs.length ? Math.round((xs.reduce((s, x) => s + x, 0) / xs.length) * 10) / 10 : null);

  if (!signedIn) {
    return <section className="panel"><h2>Progress</h2><p className="muted">Sign in (top right) to track your progress across lessons and devices.</p></section>;
  }

  return (
    <>
      <section className="panel">
        <div className="tiles">
          <Tile value={`${passed}/${UNITS.length}`} label="lessons complete" />
          <Tile value={fmt(sum.bestWpm)} label="best speed (wpm)" />
          <Tile value={fmt(sum.avgWpm)} label="avg speed (wpm)" sub={recentNote(avg(recent.map((a) => a.wpm)), "")} />
          <Tile value={fmt(sum.avgAccuracy, "%")} label="avg accuracy" sub={recentNote(avg(recent.map((a) => a.accuracy)), "%")} />
          <Tile
            value={fmt(sum.avgTextbook, "%")}
            label="avg textbook score"
            sub={sum.textbookTests ? recentNote(avg(withTb.map((a) => a.textbook!)), "%") : "needs the camera"}
          />
        </div>
        <p className="muted small summary-note">
          Speed, accuracy and textbook averages are over all {sum.tests} test{sum.tests === 1 ? "" : "s"}
          {sum.textbookTests > 0 && sum.textbookTests < sum.tests && <> ({sum.textbookTests} with a textbook score)</>}
          {" "}· {sum.practices} practice round{sum.practices === 1 ? "" : "s"} · {formatDuration(sum.typingMs)} typing in total
        </p>
        <div className="stage-bars">
          {STAGES.map((st) => {
            const us = UNITS.filter((u) => u.stage === st.n);
            const done = us.filter((u) => progress.units[u.id]?.passed).length;
            return (
              <div key={st.n} className="stage-bar">
                <span className="small">{st.title}</span>
                <div className="bar" role="img" aria-label={`${done} of ${us.length} passed`}><div style={{ width: `${(done / us.length) * 100}%` }} /></div>
                <span className="small muted">{done}/{us.length}</span>
              </div>
            );
          })}
        </div>
      </section>

      {tests.length === 0 ? (
        <section className="panel"><p className="muted">No tests yet. Take a unit's test to see your scores here.</p></section>
      ) : (
        <>
          <section className="panel">
            <h2>Test scores</h2>
            <LineChart
              tests={tests}
              series={[
                { name: "Accuracy", color: SERIES.accuracy, value: (a) => a.accuracy },
                { name: "Textbook", color: SERIES.textbook, value: (a) => a.textbook },
              ]}
              unit="%"
              floor={Math.min(50, ...tests.map((a) => Math.min(a.accuracy, a.textbook ?? 100))) }
              ceil={100}
              guides={[{ y: PASS.accuracy, label: `pass ${PASS.accuracy}%` }, { y: PASS.textbook, label: `textbook pass ${PASS.textbook}%` }]}
            />
          </section>
          <section className="panel">
            <h2>Speed</h2>
            <LineChart tests={tests} series={[{ name: "WPM", color: SERIES.accuracy, value: (a) => a.wpm }]} unit=" wpm" floor={0} height={150} />
          </section>
          <WeakSpots history={progress.history} />
          <section className="panel">
            <h2>Recent tests</h2>
            <table className="tests-table">
              <thead><tr><th>When</th><th>Unit</th><th>Accuracy</th><th>Textbook</th><th>WPM</th><th>Result</th></tr></thead>
              <tbody>
                {[...tests].reverse().slice(0, 20).map((a) => (
                  <tr key={a.id}>
                    <td>{new Date(a.createdAt).toLocaleString(undefined, { month: "short", day: "numeric", hour: "numeric", minute: "2-digit" })}</td>
                    <td><a href="#/learn" onClick={(e) => { e.preventDefault(); onOpen(a.unitId); }}>{unitById(a.unitId)?.title ?? a.unitId}</a></td>
                    <td>{a.accuracy}%</td>
                    <td>{a.textbook != null ? `${a.textbook}%` : "–"}</td>
                    <td>{a.wpm}</td>
                    <td>{a.passed ? "✓ passed" : "–"}</td>
                  </tr>
                ))}
              </tbody>
            </table>
          </section>
        </>
      )}
    </>
  );
}

const fmt = (v: number | null, suffix = "") => (v == null ? "–" : `${v}${suffix}`);

function Tile({ value, label, sub }: { value: string; label: string; sub?: string }) {
  return <div className="tile"><b>{value}</b><span>{label}</span>{sub && <span className="tile-sub">{sub}</span>}</div>;
}

const recentNote = (v: number | null, suffix: string) => (v == null ? "" : `last 10: ${v}${suffix}`);

function formatDuration(ms: number) {
  const min = Math.round(ms / 60000);
  return min < 60 ? `${min} min` : `${Math.floor(min / 60)} h ${min % 60} min`;
}

/** Combos and fingers that go wrong most, from the last 30 attempts (practice and tests). */
function WeakSpots({ history }: { history: Attempt[] }) {
  const recent = history.slice(-30);
  const focus = new Map<string, [number, number]>();
  const fingers = new Map<string, [number, number]>();
  for (const a of recent) {
    for (const [k, [c, t]] of Object.entries(a.details.focus ?? {})) {
      const v = focus.get(k) ?? [0, 0];
      focus.set(k, [v[0] + c, v[1] + t]);
    }
    for (const [k, [c, t]] of Object.entries(a.details.fingers ?? {})) {
      const v = fingers.get(k) ?? [0, 0];
      fingers.set(k, [v[0] + c, v[1] + t]);
    }
  }
  const rate = ([c, t]: [number, number]) => c / t;
  const weakFocus = [...focus].filter(([, v]) => v[1] >= 5 && rate(v) < 0.9).sort((a, b) => rate(a[1]) - rate(b[1])).slice(0, 10);
  const weakFingers = [...fingers].filter(([, v]) => v[1] >= 5).sort((a, b) => rate(a[1]) - rate(b[1])).slice(0, 5);
  if (!weakFocus.length && !weakFingers.length) return null;
  return (
    <section className="panel weak">
      <h2>Weak spots</h2>
      {weakFocus.length > 0 && (
        <>
          <p className="muted small">Pairs and marks most often typed wrong (share typed cleanly, last 30 rounds)</p>
          <ul className="focus-chips">
            {weakFocus.map(([k, v]) => <li key={k} className="focus-chip weak"><b>{k}</b><span className="small">{Math.round(rate(v) * 100)}%</span></li>)}
          </ul>
        </>
      )}
      {weakFingers.length > 0 && (
        <>
          <p className="muted small">Fingers by textbook score (camera-checked presses)</p>
          <ul className="finger-list small">
            {weakFingers.map(([k, v]) => <li key={k}><span>{FINGER_LABEL[k as Finger] ?? k}</span><b>{Math.round(rate(v) * 100)}%</b><span className="muted">{v[1]} presses</span></li>)}
          </ul>
        </>
      )}
    </section>
  );
}

interface Series { name: string; color: string; value: (a: Attempt) => number | null }

/** Line per series over test number, with a crosshair tooltip. One y-axis; nulls leave gaps. */
function LineChart({ tests, series, unit, floor, ceil, guides = [], height = 220 }: {
  tests: Attempt[]; series: Series[]; unit: string; floor: number; ceil?: number;
  guides?: { y: number; label: string }[]; height?: number;
}) {
  const svgRef = useRef<SVGSVGElement>(null);
  const [hover, setHover] = useState<number | null>(null);
  const W = 720;
  const H = height;
  const m = { l: 40, r: 16, t: 12, b: 24 };
  const values = series.map((s) => tests.map(s.value));
  const all = values.flat().filter((v): v is number => v != null);
  const top = ceil ?? niceCeil(Math.max(10, ...all));
  const lo = Math.floor(floor / 10) * 10;
  const x = (i: number) => m.l + (tests.length === 1 ? (W - m.l - m.r) / 2 : (i / (tests.length - 1)) * (W - m.l - m.r));
  const y = (v: number) => m.t + (1 - (v - lo) / (top - lo || 1)) * (H - m.t - m.b);
  const ticks = Array.from({ length: 5 }, (_, i) => lo + ((top - lo) * i) / 4);
  const showMarkers = tests.length <= 30;

  const path = (vals: (number | null)[]) => {
    let d = "";
    let pen = false;
    vals.forEach((v, i) => {
      if (v == null) { pen = false; return; }
      d += `${pen ? "L" : "M"}${x(i).toFixed(1)},${y(v).toFixed(1)}`;
      pen = true;
    });
    return d;
  };

  const onMove = (e: React.PointerEvent) => {
    const r = svgRef.current!.getBoundingClientRect();
    const px = ((e.clientX - r.left) / r.width) * W;
    const i = tests.length === 1 ? 0 : Math.round(((px - m.l) / (W - m.l - m.r)) * (tests.length - 1));
    setHover(Math.max(0, Math.min(tests.length - 1, i)));
  };

  const h = hover != null ? tests[hover] : null;
  return (
    <div className="chart">
      {series.length > 1 && (
        <ul className="legend small">
          {series.map((s) => <li key={s.name}><i style={{ background: s.color }} />{s.name}</li>)}
        </ul>
      )}
      <div className="chart-box">
        <svg ref={svgRef} viewBox={`0 0 ${W} ${H}`} role="img" aria-label={`${series.map((s) => s.name).join(" and ")} by test`}
          onPointerMove={onMove} onPointerLeave={() => setHover(null)}>
          {ticks.map((t) => (
            <g key={t}>
              <line x1={m.l} x2={W - m.r} y1={y(t)} y2={y(t)} className="grid" />
              <text x={m.l - 6} y={y(t)} className="axis" textAnchor="end" dominantBaseline="middle">{Math.round(t)}</text>
            </g>
          ))}
          {guides.filter((g) => g.y > lo && g.y <= top).map((g) => (
            <g key={g.label}>
              <line x1={m.l} x2={W - m.r} y1={y(g.y)} y2={y(g.y)} className="guide" />
              <text x={W - m.r} y={y(g.y) - 4} className="axis" textAnchor="end">{g.label}</text>
            </g>
          ))}
          <text x={m.l} y={H - 6} className="axis">test 1</text>
          <text x={W - m.r} y={H - 6} className="axis" textAnchor="end">test {tests.length}</text>
          {series.map((s, si) => (
            <g key={s.name}>
              <path d={path(values[si])} fill="none" stroke={s.color} strokeWidth={2} strokeLinejoin="round" strokeLinecap="round" />
              {values[si].map((v, i) => v != null && (showMarkers || i === hover) && (
                <circle key={i} cx={x(i)} cy={y(v)} r={i === hover ? 5 : 3.5} fill={s.color} stroke="#1a1d24" strokeWidth={2} />
              ))}
            </g>
          ))}
          {hover != null && <line x1={x(hover)} x2={x(hover)} y1={m.t} y2={H - m.b} className="crosshair" />}
        </svg>
        {h && hover != null && (
          <div className="tooltip small" style={{ left: `${Math.min(85, Math.max(15, (x(hover) / W) * 100))}%` }}>
            <b>{unitById(h.unitId)?.title ?? h.unitId}</b>
            <span className="muted">{new Date(h.createdAt).toLocaleDateString()}</span>
            {series.map((s) => {
              const v = s.value(h);
              return <span key={s.name}><i style={{ background: s.color }} />{s.name} {v == null ? "–" : `${v}${unit}`}</span>;
            })}
          </div>
        )}
      </div>
    </div>
  );
}

const niceCeil = (v: number) => Math.ceil(v / 20) * 20;
