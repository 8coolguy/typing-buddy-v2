"""Our own typing sessions: automatic fingertip labels, and the end-to-end finger score.

A session is a folder or zip from the web app (video.webm, keystrokes.json, meta.json, optionally
labels.json from the Label tool). The keyboard map (Keyboard page) says where each key is in the
camera view; it comes from meta.json, from labels.json, or from --keyboard-map.

  # Training labels from key presses (writes data/processed/sessions_<name>.jsonl + frames)
  uv run python -m tbml.sessions autolabel data/sessions/* --model runs/colab_large/model.onnx \\
      --name mine --exclude <test session ids>

  # End-to-end score on sessions with finger labels: does the model name the finger that pressed?
  uv run python -m tbml.sessions eval data/sessions/<test ids> --model runs/colab_large/model.onnx

How a key press becomes a label (never assumes the textbook finger, since people often use another):
  1. A frame corrected in the Label tool's Fingertips mode is used as is (weight 1).
  2. Otherwise the model's pose at the key-press frame, with the fingertip that pressed moved onto
     the key: the finger from the Label tool's Fingers mode if labelled (weight 1), else the model's
     fingertip nearest the key when it is clearly nearest (weight --nearest-weight). The other
     confident points of that hand stay as pseudo-labels (weight --pseudo-weight).
  3. Presses with no clear pressing fingertip, or frames marked unusable, are skipped.

The keyboard may have moved since it was mapped. Both commands first check the map against the key
presses (tbml/align.py: the offset most presses' fingertips agree on, per half of a split map, in
windows of --window presses) and shift it where it slid; where it doesn't fit at all, autolabel skips
the presses (re-align it: Shift+click in the Label tool, or Re-align on the Keyboard page).
--no-map-check turns this off.
"""

from __future__ import annotations

import argparse
import json
import math
import tempfile
import zipfile
from collections import Counter
from dataclasses import dataclass, field
from pathlib import Path

import cv2
import numpy as np

from .align import MapCheck, check_map
from .data import ML_ROOT
from .fingers import side_of, tip_of
from .pose import Hand, OnnxPose, estimate_hand, find_presser, initial_boxes, key_positions

TIPS = (4, 8, 12, 16, 20)


@dataclass
class Session:
    id: str
    meta: dict
    events: list[dict]
    video: Path
    labels: dict | None
    keyboard_map: dict | None
    _tmp: object = field(default=None, repr=False)

    def presses(self) -> list[tuple[int, dict]]:
        return [(i, e) for i, e in enumerate(self.events) if e.get("type") == "down" and not e.get("repeat")]

    def finger_labels(self) -> dict[int, str | None]:
        out = {}
        for l in (self.labels or {}).get("labels", []):
            out[l["event_index"]] = l["finger"] if l.get("status") == "labeled" else None
        return out

    def keypoint_labels(self) -> dict[int, dict]:
        return {k["event_index"]: k for k in (self.labels or {}).get("keypoints", [])}


def load_session(path: str | Path, keyboard_map: dict | None = None) -> Session:
    """Folder or zip (only load zips you recorded: they are unpacked to a temp folder)."""
    path = Path(path)
    tmp = None
    if path.suffix == ".zip":
        tmp = tempfile.TemporaryDirectory(prefix="tb2-session-")
        with zipfile.ZipFile(path) as z:
            for name in z.namelist():  # flat names only: no path traversal
                base = Path(name).name
                if base in ("video.webm", "video.mp4", "keystrokes.json", "meta.json", "labels.json"):
                    (Path(tmp.name) / base).write_bytes(z.read(name))
        root = Path(tmp.name)
    else:
        root = path
    meta = json.loads((root / "meta.json").read_text())
    keys = json.loads((root / "keystrokes.json").read_text())
    labels_path = root / "labels.json"
    if not labels_path.exists():  # a loose "<session id>.labels.json" (Label tool export) next to the zip/folder
        labels_path = next((p for p in (path.with_name(f"{path.stem}.labels.json"), path.parent / f"{path.name}.labels.json") if p.exists()), labels_path)
    labels = json.loads(labels_path.read_text()) if labels_path.exists() else None
    video = next(p for p in (root / "video.webm", root / "video.mp4") if p.exists())
    kmap = keyboard_map or (labels or {}).get("keyboard_map") or meta.get("keyboard_map")
    if int(meta.get("schema_version", 1)) < 2:
        print(f"  warning: {meta.get('session_id')} is schema v1: its video lags the key times by ~50-60 ms")
    return Session(str(meta.get("session_id") or keys.get("session_id") or path.stem), meta, keys["events"],
                   video, labels, kmap, tmp)


def read_frames(video: Path, times_ms: list[float]) -> dict[float, np.ndarray]:
    """RGB frame shown at each time (the last frame with timestamp <= t), decoding once in order."""
    want = sorted(set(times_ms))
    out: dict[float, np.ndarray] = {}
    cap = cv2.VideoCapture(str(video))
    prev = None
    i = 0
    while i < len(want):
        ok, img = cap.read()
        pts = cap.get(cv2.CAP_PROP_POS_MSEC) if ok else math.inf
        while i < len(want) and pts > want[i] + 0.5:
            if prev is not None:
                out[want[i]] = prev
            i += 1
        if not ok:
            break
        prev = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
    while i < len(want) and prev is not None:
        out[want[i]] = prev
        i += 1
    cap.release()
    return out


def pose_both(model: OnnxPose, frame: np.ndarray, s: Session) -> list[Hand]:
    h, w = frame.shape[:2]
    boxes = initial_boxes(s.keyboard_map, w, h, bool(s.meta.get("preview_mirrored")))
    return [estimate_hand(model, frame, boxes[side], side) for side in ("left", "right")]


def map_check(s: Session, posed: list[tuple[int, dict, list[Hand]]], w: int, h: int,
              fingers: dict[int, str | None] | None, min_conf: float = 0.15, window: int = 40) -> MapCheck:
    """Has the keyboard moved since it was mapped? (see tbml/align.py). `fingers` adds the labelled
    finger's tip as strong evidence; leave it out when scoring against those labels."""
    presses = []
    for i, e, hands in posed:
        label = (fingers or {}).get(i)
        tips = [tuple(r.points[j][:3]) for r in hands for j in TIPS if r.points[j][2] >= min_conf]
        labelled = None
        if label:
            r = next((r for r in hands if r.hand == side_of(label)), None)
            labelled = tuple(r.points[tip_of(label)][:2]) if r is not None else None
        presses.append({"t_ms": e["t_ms"], "code": e["code"], "tips": tips, "labelled_tip": labelled})
    return check_map(s.keyboard_map, presses, w, h, window=window)


def _report(s: Session, mc: MapCheck | None):
    if mc is None:
        return
    for line in mc.summary():
        print(f"  {s.id} map check: {line}")
    if any(w.status == "misfit" for w in mc.windows):
        print(f"  {s.id}: the keyboard map doesn't fit part of this session: re-align it "
              "(Shift+click in the Label tool) or remap; those presses are skipped")


def autolabel(sessions: list[Session], model: OnnxPose, name: str, pseudo_weight: float = 0.3,
              nearest_weight: float = 0.7, min_score: float = 0.2, min_conf: float = 0.15,
              check: bool = True, window: int = 40) -> Path:
    frames_root = ML_ROOT / "data" / "sessions_frames"
    out_path = ML_ROOT / "data" / "processed" / f"sessions_{name}.jsonl"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    stats = Counter()
    checks = {}
    with open(out_path, "w") as out:
        for s in sessions:
            if not s.keyboard_map:
                print(f"{s.id}: no keyboard map (record with one, or pass --keyboard-map); skipped")
                continue
            fingers, kp = s.finger_labels(), s.keypoint_labels()
            presses = s.presses()
            frames = read_frames(s.video, [e["t_ms"] for _, e in presses])
            if not frames:
                continue
            h, w = next(iter(frames.values())).shape[:2]
            fdir = frames_root / s.id
            fdir.mkdir(parents=True, exist_ok=True)

            # Pass 1: pose every press that needs the model.
            todo: list[tuple[int, dict, np.ndarray, dict | None, list[Hand] | None]] = []
            for i, e in presses:
                frame = frames.get(e["t_ms"])
                if frame is None:
                    continue
                manual = kp.get(i)
                if manual and manual.get("status") == "unusable":
                    stats["unusable"] += 1
                elif manual and manual.get("status") == "ok":
                    todo.append((i, e, frame, manual, None))
                elif not key_positions(s.keyboard_map, e["code"], w, h):
                    stats["key not mapped"] += 1
                else:
                    todo.append((i, e, frame, None, [r for r in pose_both(model, frame, s) if r.score >= min_score]))

            # Has the keyboard moved since it was mapped?
            posed = [(i, e, hands) for i, e, _, _, hands in todo if hands is not None]
            mc = map_check(s, posed, w, h, fingers, min_conf, window) if check and posed else None
            _report(s, mc)
            if mc:
                checks[s.id] = mc.to_json()

            # Pass 2: labels.
            for i, e, frame, manual, hands in todo:
                recs = []
                if manual:
                    for hd in manual["hands"]:
                        recs.append((hd["hand"], [[x, y, float(v)] for x, y, v in hd["points"]], "manual"))
                    stats["manual"] += 1
                else:
                    keys = mc.keys_at(s.keyboard_map, e["code"], w, h, e["t_ms"]) if mc else key_positions(s.keyboard_map, e["code"], w, h)
                    if keys is None:
                        stats["map doesn't fit here"] += 1
                        continue
                    label = fingers.get(i)
                    p = find_presser(hands, keys, label, min_conf=min_conf)
                    hand = next((r for r in hands if r.hand == p.hand), None)
                    if hand is None or p.joint is None or p.key is None:
                        stats["no clear presser"] += 1
                        continue
                    pts = [[float(x), float(y), pseudo_weight if c >= min_conf else 0.0] for x, y, c in hand.points]
                    pts[p.joint] = [p.key[0], p.key[1], 1.0 if label else nearest_weight]
                    if sum(v > 0 for *_, v in pts) < 8:
                        stats["too few points"] += 1
                        continue
                    recs.append((hand.hand, pts, "auto-labelled-finger" if label else "auto-nearest"))
                    stats["auto (finger label)" if label else "auto (nearest tip)"] += 1
                img_path = fdir / f"{i:05d}.jpg"
                cv2.imwrite(str(img_path), cv2.cvtColor(frame, cv2.COLOR_RGB2BGR), [cv2.IMWRITE_JPEG_QUALITY, 95])
                for hand_side, pts, src in recs:
                    out.write(json.dumps({
                        "image_path": str(img_path.relative_to(ML_ROOT)), "width": frame.shape[1], "height": frame.shape[0],
                        "hand": hand_side, "keypoints": [[round(x, 2), round(y, 2), round(v, 3)] for x, y, v in pts],
                        "source": "session", "session_id": s.id, "event_index": i, "label": src,
                    }) + "\n")
    if checks:
        check_path = out_path.with_name(f"sessions_{name}_mapcheck.json")
        check_path.write_text(json.dumps(checks, indent=2))
        print(f"wrote {check_path.relative_to(ML_ROOT)}")
    print(f"wrote {out_path.relative_to(ML_ROOT)}: " + ", ".join(f"{k} {v}" for k, v in stats.items()))
    return out_path


def evaluate(sessions: list[Session], model: OnnxPose, max_dist: float = 0.3, check: bool = True,
             window: int = 40) -> dict:
    """Score against the Label tool's finger labels: the model's fingertip nearest the key (no key
    snapping, no ambiguity filter) vs the labelled finger. Also how often the textbook finger was used,
    and how well the system flags presses made with a non-textbook finger (what the tutor needs)."""
    n = right = covered = 0
    flag = Counter()
    confusion = Counter()
    for s in sessions:
        fingers = s.finger_labels()
        presses = [(i, e) for i, e in s.presses() if fingers.get(i)]
        if not presses or not s.keyboard_map:
            print(f"{s.id}: {'no finger labels' if not presses else 'no keyboard map'}; skipped")
            continue
        frames = read_frames(s.video, [e["t_ms"] for _, e in presses])
        posed = [(i, e, pose_both(model, frames[e["t_ms"]], s)) for i, e in presses if e["t_ms"] in frames]
        if not posed:
            continue
        h, w = next(iter(frames.values())).shape[:2]
        # The map check must not see the finger labels: they are what is being scored.
        mc = map_check(s, posed, w, h, None, window=window) if check else None
        _report(s, mc)
        for i, e, hands in posed:
            truth = fingers[i]
            keys = mc.keys_at(s.keyboard_map, e["code"], w, h, e["t_ms"]) if mc else None
            if keys is None:  # no check, or that part doesn't fit: score with the map as it is
                keys = key_positions(s.keyboard_map, e["code"], w, h)
            p = find_presser(hands, keys, None, max_dist=max_dist, ratio=None)
            n += 1
            covered += p.finger is not None
            right += p.finger == truth
            confusion[(truth, p.finger or "none")] += 1
            expected = e.get("expected_finger") or e.get("key_finger")
            if expected:
                truly_off = truth != expected
                said_off = p.finger is not None and p.finger != expected
                flag[("tp" if said_off else "fn") if truly_off else ("fp" if said_off else "tn")] += 1
    textbook = (flag["tn"] + flag["fp"]) / max(1, sum(flag.values()))
    prec = flag["tp"] / max(1, flag["tp"] + flag["fp"])
    rec = flag["tp"] / max(1, flag["tp"] + flag["fn"])
    return {
        "presses": n, "finger_accuracy": right / max(1, n), "coverage": covered / max(1, n),
        "textbook_finger_rate": textbook,
        "wrong_finger_flag": {"precision": prec, "recall": rec, **dict(flag)},
        "confusion": {f"{t}->{p}": c for (t, p), c in confusion.most_common()},
    }


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("command", choices=["autolabel", "eval"])
    p.add_argument("sessions", nargs="+", help="session folders or zips")
    p.add_argument("--model", required=True, help="exported model.onnx")
    p.add_argument("--name", default="mine", help="autolabel: output data/processed/sessions_<name>.jsonl")
    p.add_argument("--exclude", default="", help="comma-separated session ids to leave out (your test sessions)")
    p.add_argument("--keyboard-map", help="keyboard_map.json for sessions recorded without one")
    p.add_argument("--pseudo-weight", type=float, default=0.3)
    p.add_argument("--nearest-weight", type=float, default=0.7)
    p.add_argument("--threads", type=int, default=None)
    p.add_argument("--no-map-check", action="store_true", help="use the keyboard maps as they are")
    p.add_argument("--window", type=int, default=40, help="key presses per map-check window")
    args = p.parse_args(argv)

    kmap = json.loads(Path(args.keyboard_map).read_text()) if args.keyboard_map else None
    exclude = {x for x in args.exclude.split(",") if x}
    sessions = [s for s in (load_session(x, kmap) for x in args.sessions) if s.id not in exclude]
    print(f"{len(sessions)} sessions, {sum(len(s.presses()) for s in sessions)} key presses")
    model = OnnxPose(args.model, args.threads)
    if args.command == "autolabel":
        autolabel(sessions, model, args.name, args.pseudo_weight, args.nearest_weight,
                  check=not args.no_map_check, window=args.window)
    else:
        res = evaluate(sessions, model, check=not args.no_map_check, window=args.window)
        out = Path(args.model).parent / "sessions_eval.json"
        out.write_text(json.dumps(res, indent=2))
        print(json.dumps({k: v for k, v in res.items() if k != "confusion"}, indent=2))
        print(f"wrote {out}")


if __name__ == "__main__":
    main()
