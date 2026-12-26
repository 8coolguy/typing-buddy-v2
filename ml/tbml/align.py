"""Keyboard map alignment: re-aligning a map from clicked keys (same maths as
web/src/lib/keyboardAlign.ts), and noticing from the key presses themselves that the keyboard moved.

Movement check (`check_map`): at every key press some fingertip is on the key. Collect, for each
press, the vectors from the mapped key position to the model's fingertips (only the labelled finger's
tip when the press has a finger label). If the map is right, many presses have a tip near offset
(0, 0); if the keyboard slid, they agree on another offset. The offset most presses agree on (a vote,
so the other fingers don't matter) is measured per half for split maps, over windows of presses so a
move in the middle of a session is caught too. Then per window:

  ok         offset under `small` keys: the map is used as is (part of that is just where
             fingertips sit on a key, so small offsets are left alone)
  corrected  presses agree on a larger offset: the map is shifted by it
  misfit     enough presses but no agreement: the map doesn't fit; auto-labels there are skipped
  unknown    too few presses to tell (whole-session estimate is used when that one is confident)
"""

from __future__ import annotations

import math
from dataclasses import asdict, dataclass

import numpy as np

from .fingers import finger_for, side_of

MIN_SCALE, MAX_SCALE = 0.7, 1.4


# --- re-aligning from clicks (parity with keyboardAlign.ts) ---------------------------------------

def apply_sim(t: tuple[float, float, float, float], x: float, y: float) -> tuple[float, float]:
    a, b, tx, ty = t
    return a * x - b * y + tx, b * x + a * y + ty


def fit_sim(src, dst, min_spread: float = 0.0) -> tuple[float, float, float, float]:
    """Least-squares rotation + uniform scale + shift taking src onto dst (a plain shift for one point,
    points too close together, or an implausible scale)."""
    s = np.asarray(src, dtype=np.float64).reshape(-1, 2)
    d = np.asarray(dst, dtype=np.float64).reshape(-1, 2)
    if not len(s):
        return 1.0, 0.0, 0.0, 0.0
    ms, md = s.mean(0), d.mean(0)
    shift = (1.0, 0.0, float(md[0] - ms[0]), float(md[1] - ms[1]))
    cs, cd = s - ms, d - md
    ss = float((cs ** 2).sum())
    if len(s) < 2 or math.sqrt(ss / len(s)) < max(min_spread, 1e-6):
        return shift
    a = float((cs * cd).sum()) / ss
    b = float((cs[:, 0] * cd[:, 1] - cs[:, 1] * cd[:, 0]).sum()) / ss
    if not MIN_SCALE <= math.hypot(a, b) <= MAX_SCALE:
        return shift
    return a, b, float(md[0] - (a * ms[0] - b * ms[1])), float(md[1] - (b * ms[0] + a * ms[1]))


def half_of(kmap: dict, key: dict) -> str:
    """'left'/'right' for a split map (the pressing finger's side; thumb or finger-less keys go to the
    half whose keys are nearest), 'all' otherwise."""
    if not kmap.get("split"):
        return "all"
    ov = kmap.get("finger_overrides") or {}
    f = finger_for(key["code"], ov)
    if f and not f.endswith("thumb"):
        return side_of(f)

    def centre(side):
        ks = [k for k in kmap["keys"] if (g := finger_for(k["code"], ov)) and side_of(g) == side and not g.endswith("thumb")]
        return (sum(k["x"] for k in ks) / len(ks), sum(k["y"] for k in ks) / len(ks)) if ks else None

    l, r = centre("left"), centre("right")
    if not l or not r:
        return "left" if l else "right"
    dl = math.hypot(key["x"] - l[0], key["y"] - l[1])
    dr = math.hypot(key["x"] - r[0], key["y"] - r[1])
    return "left" if dl <= dr else "right"


def map_pitch(kmap: dict) -> float:
    pts = np.array([[k["x"], k["y"]] for k in kmap["keys"]], dtype=np.float64)
    if len(pts) < 2:
        return 0.0
    d = np.hypot(*(pts[:, None, :] - pts[None, :, :]).transpose(2, 0, 1))
    d[d < 1] = np.inf
    nn = d.min(1)
    return float(np.median(nn[np.isfinite(nn)])) if np.isfinite(nn).any() else 0.0


def align_map(base: dict, anchors: list[dict]) -> dict:
    """Move `base` so the anchored keys ({code, x, y}, map pixels) land where they were clicked."""
    pitch = map_pitch(base)
    pairs: dict[str, tuple[list, list]] = {}
    for a in anchors:
        cands = [k for k in base["keys"] if k["code"] == a["code"]]
        if not cands:
            continue
        k = min(cands, key=lambda k: math.hypot(k["x"] - a["x"], k["y"] - a["y"]))
        src, dst = pairs.setdefault(half_of(base, k), ([], []))
        src.append((k["x"], k["y"]))
        dst.append((a["x"], a["y"]))
    fits = {h: fit_sim(s, d, pitch * 1.5) for h, (s, d) in pairs.items()}
    keys = []
    for k in base["keys"]:
        t = fits.get(half_of(base, k))
        if t:
            x, y = apply_sim(t, k["x"], k["y"])
            k = {**k, "x": round(x, 1), "y": round(y, 1)}
        keys.append(k)
    return {**base, "keys": keys}


# --- noticing movement from key presses -----------------------------------------------------------

def vote_offset(obs: list[tuple[float, np.ndarray]], tol: float, max_cands: int = 1500, seed: int = 0):
    """obs: per press (weight, vectors (k, 2)). The offset the most press weight agrees with (a press
    agrees if any of its vectors is within `tol`), refined to the mean of the agreeing vectors.
    Presses with no vectors count against every offset (their fingertips were nowhere near the key).
    Returns (offset (2,), agreeing weight fraction, agreeing press count)."""
    total = sum(w for w, _ in obs)
    obs = [(w, v) for w, v in obs if len(v)]
    if not obs:
        return np.zeros(2), 0.0, 0
    vecs = np.concatenate([v for _, v in obs])
    owner = np.concatenate([np.full(len(v), i) for i, (_, v) in enumerate(obs)])
    weights = np.array([w for w, _ in obs])
    starts = np.r_[0, np.cumsum([len(v) for _, v in obs])[:-1]]
    cands = vecs if len(vecs) <= max_cands else vecs[np.random.default_rng(seed).choice(len(vecs), max_cands, replace=False)]
    best_score, best = -1.0, cands[0]
    for c0 in range(0, len(cands), 256):
        c = cands[c0:c0 + 256]
        within = np.hypot(*(c[:, None, :] - vecs[None, :, :]).transpose(2, 0, 1)) < tol  # (C, V)
        agree = np.logical_or.reduceat(within, starts, axis=1)  # (C, P)
        score = agree @ weights
        i = int(score.argmax())
        if score[i] > best_score:
            best_score, best = float(score[i]), c[i]
    def closest(off):  # per press: its vector closest to `off`, and that distance
        d = np.hypot(*(vecs - off).T)
        j = np.lexsort((d, owner))[starts]  # vectors are grouped by press, so group starts line up
        return j, d[j]

    off = best.astype(np.float64)
    for _ in range(3):  # mean of each agreeing press's closest vector
        j, dj = closest(off)
        ok = dj < tol
        if not ok.any():
            break
        off = (weights[ok, None] * vecs[j[ok]]).sum(0) / weights[ok].sum()
    _, dj = closest(off)
    agree = dj < tol
    return off, float(weights[agree].sum() / total), int(agree.sum())


@dataclass
class Window:
    half: str
    t0: float
    t1: float
    presses: int  # presses where a hand was seen
    agree: int  # presses agreeing with the offset
    agree_frac: float
    offset_px: tuple[float, float]
    offset_keys: float  # |offset| in key widths
    status: str  # ok | corrected | misfit | unknown


@dataclass
class MapCheck:
    pitch_px: float
    windows: list[Window]
    moved_during_session: bool

    def window_for(self, half: str, t: float) -> Window | None:
        ws = [w for w in self.windows if w.half == half]
        if not ws:
            return None
        return min(ws, key=lambda w: 0 if w.t0 <= t <= w.t1 else min(abs(t - w.t0), abs(t - w.t1)))

    def keys_at(self, kmap: dict, code: str, w: int, h: int, t: float) -> list[tuple[float, float]] | None:
        """Positions of `code` at time t, corrected for movement. None when every position is in a part
        of the map that doesn't fit (skip the press); [] when the key isn't mapped."""
        sx, sy = w / kmap["frame_size"][0], h / kmap["frame_size"][1]
        out, dropped = [], 0
        for k in kmap["keys"]:
            if k["code"] != code:
                continue
            win = self.window_for(half_of(kmap, k), t)
            x, y = k["x"] * sx, k["y"] * sy
            if win and win.status == "misfit":
                dropped += 1
                continue
            if win and win.status == "corrected":
                x, y = x + win.offset_px[0], y + win.offset_px[1]
            out.append((x, y))
        return None if dropped and not out else out

    def summary(self) -> list[str]:
        lines = []
        for w in self.windows:
            where = "" if w.half == "all" else f"{w.half} half "
            lines.append(f"{where}{w.t0 / 1000:.0f}-{w.t1 / 1000:.0f}s: {w.status}, offset {w.offset_keys:.2f} keys "
                         f"({w.agree}/{w.presses} presses agree)")
        if self.moved_during_session:
            lines.append("the keyboard seems to have moved during the session (offsets differ between windows)")
        return lines

    def to_json(self) -> dict:
        return {"pitch_px": self.pitch_px, "moved_during_session": self.moved_during_session,
                "windows": [asdict(w) for w in self.windows]}


def check_map(kmap: dict, presses: list[dict], w: int, h: int, window: int = 40, tol: float = 0.4,
              small: float = 0.35, reach: float = 3.0, min_agree: int = 6, min_frac: float = 0.35,
              misfit_presses: int = 15) -> MapCheck:
    """presses: {t_ms, code, tips: [(x, y, conf), ...] for all fingertips of both hands, labelled_tip:
    (x, y) or None}. Distances in key widths (the map's median key spacing)."""
    sx, sy = w / kmap["frame_size"][0], h / kmap["frame_size"][1]
    pitch = map_pitch({"keys": [{"x": k["x"] * sx, "y": k["y"] * sy} for k in kmap["keys"]]}) or w * 0.035
    by_half: dict[str, list[tuple[float, float, np.ndarray]]] = {}
    for p in presses:
        ks = [k for k in kmap["keys"] if k["code"] == p["code"]]
        if len(ks) != 1:
            continue  # unmapped, or mapped twice (Space on both thumbs): can't tell which spot was pressed
        half = half_of(kmap, ks[0])
        kx, ky = ks[0]["x"] * sx, ks[0]["y"] * sy
        if p.get("labelled_tip") is not None:
            vec = np.array([[p["labelled_tip"][0] - kx, p["labelled_tip"][1] - ky]])
            wgt = 3.0
        else:
            vec = np.array([[x - kx, y - ky] for x, y, _ in p["tips"]]).reshape(-1, 2)
            wgt = 1.0
        if not len(vec):
            continue  # no hand seen: no evidence either way
        vec = vec[np.hypot(*vec.T) < reach * pitch]  # may leave none: a press that disagrees with the map
        by_half.setdefault(half, []).append((p["t_ms"], wgt, vec))

    def decide(items, half) -> Window:
        obs = [(wgt, v) for _, wgt, v in items]
        off, frac, agree = vote_offset(obs, tol * pitch)
        keys = float(np.hypot(*off) / pitch)
        if agree >= min_agree and frac >= min_frac:
            status = "ok" if keys < small else "corrected"
        elif len(obs) >= misfit_presses:
            status = "misfit"
        else:
            status = "unknown"
        return Window(half, items[0][0], items[-1][0], len(obs), agree, round(frac, 3),
                      (round(float(off[0]), 2), round(float(off[1]), 2)), round(keys, 3), status)

    windows, moved = [], False
    for half, items in sorted(by_half.items()):
        items.sort(key=lambda x: x[0])
        whole = decide(items, half)
        n = max(1, round(len(items) / window))
        chunks = [items[round(i * len(items) / n):round((i + 1) * len(items) / n)] for i in range(n)]
        ws = [decide(c, half) for c in chunks if c]
        for wi in ws:
            if wi.status == "unknown" and whole.status != "unknown":  # too few presses: go by the whole session
                wi.offset_px, wi.offset_keys, wi.status = whole.offset_px, whole.offset_keys, whole.status
        sure = [np.array(wi.offset_px) for wi in ws if wi.status in ("ok", "corrected")]
        if any(np.hypot(*(a - b)) > 0.5 * pitch for a in sure for b in sure):
            moved = True
        windows += ws
    return MapCheck(round(pitch, 2), windows, moved)
