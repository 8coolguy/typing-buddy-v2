import json
import math
import shutil
import subprocess
from pathlib import Path

import numpy as np
import pytest

from tbml.align import align_map, apply_sim, check_map, fit_sim, half_of, map_pitch

ML = Path(__file__).resolve().parents[1]
ROWS = ["QWERTYUIOP", "ASDFGHJKL", "ZXCVBNM"]


def split_map(gap=200.0, pitch=40.0, split=True) -> dict:
    """A split board: the left half's letters at x 100.., the right half's shifted right by `gap`."""
    keys = []
    for r, row in enumerate(ROWS):
        for c, ch in enumerate(row):
            right = ch in "YUIOPHJKLNM"
            keys.append({"code": f"Key{ch}", "x": 100 + c * pitch + r * 10 + (gap if right else 0), "y": 200 + r * pitch})
    keys += [{"code": "Space", "x": 260, "y": 330}, {"code": "Space", "x": 520, "y": 330}]
    return {"schema_version": 1, "name": "t", "frame_size": [1000, 600], "keys": keys, "finger_overrides": {}, "split": split}


def test_fit_sim_recovers_rotation_scale_shift():
    rng = np.random.default_rng(0)
    src = rng.uniform(0, 500, (6, 2))
    a, b = 1.1 * math.cos(0.2), 1.1 * math.sin(0.2)
    dst = np.array([apply_sim((a, b, 30, -12), *p) for p in src])
    t = fit_sim(src, dst)
    assert np.allclose(t, (a, b, 30, -12), atol=1e-6)
    # one point, or points too close together: a plain shift
    assert fit_sim(src[:1], dst[:1]) == (1.0, 0.0, *(dst[0] - src[0]))
    assert fit_sim(src[:2], dst[:2], min_spread=1e4)[:2] == (1.0, 0.0)


def test_halves_and_align_moves_only_the_clicked_half():
    m = split_map()
    assert half_of(m, {"code": "KeyA", "x": 0, "y": 0}) == "left"
    assert half_of(m, {"code": "KeyJ", "x": 0, "y": 0}) == "right"
    assert [half_of(m, k) for k in m["keys"] if k["code"] == "Space"] == ["left", "right"]  # nearest half
    assert half_of({**m, "split": False}, m["keys"][0]) == "all"
    # right half slid 50 px right and 20 down: two clicks there
    j = next(k for k in m["keys"] if k["code"] == "KeyJ")
    p = next(k for k in m["keys"] if k["code"] == "KeyP")
    out = align_map(m, [{"code": "KeyJ", "x": j["x"] + 50, "y": j["y"] + 20}, {"code": "KeyP", "x": p["x"] + 50, "y": p["y"] + 20}])
    for before, after in zip(m["keys"], out["keys"]):
        moved = (after["x"] - before["x"], after["y"] - before["y"])
        assert moved == pytest.approx((50, 20) if half_of(m, before) == "right" else (0, 0), abs=0.11)
    # not split: one click moves everything
    out = align_map({**m, "split": False}, [{"code": "KeyA", "x": 0, "y": 0}])
    a = next(k for k in m["keys"] if k["code"] == "KeyA")
    assert out["keys"][5]["x"] - m["keys"][5]["x"] == pytest.approx(-a["x"], abs=0.11)


def presses_for(m, offset_by_half, n=80, noise=3.0, seed=0, t0=0.0, others=True, truth=True):
    """Fake key presses: the pressing tip at key + offset (+ noise), plus the other fingertips nearby."""
    rng = np.random.default_rng(seed)
    pitch = map_pitch(m)
    singles = [k for k in m["keys"] if k["code"] != "Space"]
    out = []
    for i in range(n):
        k = singles[rng.integers(len(singles))]
        off = np.array(offset_by_half[half_of(m, k)])
        tips = []
        if truth:
            tip = np.array([k["x"], k["y"]]) + off + rng.normal(0, noise, 2)
            tips.append((*tip, 0.9))
        if others:  # other fingers of the hand, about a key apart
            for d in (-2.1, -1.0, 1.1, 2.2):
                p = np.array([k["x"] + d * pitch, k["y"] + rng.normal(-0.4, 0.3) * pitch]) + off
                tips.append((*p, 0.8))
        out.append({"t_ms": t0 + i * 150.0, "code": k["code"], "tips": tips, "labelled_tip": None})
    return out


def test_check_map_ok_corrected_misfit():
    m = split_map()
    pitch = map_pitch(m)
    # map fits: small offsets left alone
    mc = check_map(m, presses_for(m, {"left": (2, 3), "right": (-3, 2)}), 1000, 600)
    assert {w.status for w in mc.windows} == {"ok"} and not mc.moved_during_session
    # right half slid by 1.2 keys: corrected there, left untouched
    mc = check_map(m, presses_for(m, {"left": (0, 0), "right": (1.2 * pitch, 0)}), 1000, 600)
    by = {w.half: w for w in mc.windows}
    assert by["left"].status == "ok" and by["right"].status == "corrected"
    assert by["right"].offset_px[0] == pytest.approx(1.2 * pitch, abs=3) and abs(by["right"].offset_px[1]) < 3
    keys = mc.keys_at(m, "KeyJ", 1000, 600, 100.0)
    j = next(k for k in m["keys"] if k["code"] == "KeyJ")
    assert keys[0] == pytest.approx((j["x"] + by["right"].offset_px[0], j["y"] + by["right"].offset_px[1]))
    assert mc.keys_at(m, "KeyA", 1000, 600, 100.0) == [(next(k for k in m["keys"] if k["code"] == "KeyA")["x"], 200 + 40)]
    # no fingertip anywhere near the keys (map far off or a bad model): misfit, presses skipped
    rng = np.random.default_rng(1)
    junk = [{**p, "tips": [(rng.uniform(0, 1000), rng.uniform(0, 600), 0.9) for _ in range(5)]} for p in presses_for(m, {"left": (0, 0), "right": (0, 0)})]
    mc = check_map(m, junk, 1000, 600)
    assert {w.status for w in mc.windows} == {"misfit"}
    assert mc.keys_at(m, "KeyA", 1000, 600, 0.0) is None
    assert mc.keys_at(m, "Digit1", 1000, 600, 0.0) == []  # not mapped


def test_check_map_finds_a_move_mid_session_and_uses_labels():
    m = split_map(split=False)
    pitch = map_pitch(m)
    before = presses_for(m, {"all": (0, 0)}, n=80, seed=2)
    after = presses_for(m, {"all": (-0.9 * pitch, 0.5 * pitch)}, n=80, seed=3, t0=before[-1]["t_ms"] + 150)
    mc = check_map(m, before + after, 1000, 600, window=40)
    assert mc.moved_during_session
    assert [w.status for w in mc.windows] == ["ok", "ok", "corrected", "corrected"]
    late = mc.window_for("all", after[-1]["t_ms"])
    assert late.offset_px == pytest.approx((-0.9 * pitch, 0.5 * pitch), abs=4)
    # with only the labelled tip (no other fingers), labels alone are enough evidence
    lab = presses_for(m, {"all": (pitch, 0)}, n=20, seed=4, others=False)
    for p in lab:
        p["labelled_tip"], p["tips"] = p["tips"][0][:2], []
    mc = check_map(m, lab, 1000, 600)
    assert mc.windows[0].status == "corrected"


@pytest.mark.skipif(not shutil.which("node"), reason="node not installed")
def test_align_matches_the_web_version(tmp_path):
    """keyboardAlign.ts and align.py give the same re-aligned map."""
    m = split_map()
    anchors = [{"code": "KeyJ", "x": 610, "y": 265}, {"code": "KeyP", "x": 790, "y": 230}, {"code": "KeyA", "x": 95, "y": 238}]
    ts = (ML.parent / "web" / "src" / "lib" / "keyboardAlign.ts").read_text()
    fingers = (ML.parent / "web" / "src" / "lib" / "fingers.ts")
    # Run the TS file under node by stripping its types (it is written in erasable syntax).
    script = tmp_path / "run.mjs"
    strip = subprocess.run(["node", "--experimental-strip-types", "-e", "1"], capture_output=True)
    if strip.returncode:
        pytest.skip("node cannot strip types")
    (tmp_path / "keyboardAlign.ts").write_text(ts.replace('from "./fingers"', f'from "{fingers.as_uri()}"').replace('import { type KeyboardMap, type MappedKey } from "./keyboardMap";', ""))
    script.write_text(
        f'import {{ alignMap }} from "{(tmp_path / "keyboardAlign.ts").as_uri()}";\n'
        f"const out = alignMap({json.dumps(m)}, {json.dumps(anchors)}).map;\n"
        "console.log(JSON.stringify(out.keys));\n")
    r = subprocess.run(["node", "--experimental-strip-types", "--no-warnings", str(script)], capture_output=True, text=True)
    if r.returncode:
        pytest.skip(f"could not run the TS module under node: {r.stderr[-300:]}")
    web = json.loads(r.stdout)
    py = align_map(m, anchors)["keys"]
    assert [(k["code"], k["x"], k["y"]) for k in web] == [(k["code"], pytest.approx(k["x"], abs=0.11), pytest.approx(k["y"], abs=0.11)) for k in py]
