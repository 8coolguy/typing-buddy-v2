"""Hand pose on full video frames with an exported ONNX model, no hand detector needed.

Same algorithm as web/src/lib/handPose.ts (keep the two in step): start from a box per hand (around
the keys that hand types, from the keyboard map), try four rotations, then re-crop upright around the
best guess and run again. Points are in frame pixels.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import cv2
import numpy as np

from .data import FINGERTIPS, IMAGENET_MEAN, IMAGENET_STD, crop_matrix, decode_heatmaps
from .fingers import finger_at, finger_for, side_of, tip_of

FILL = (124, 116, 104)  # RGB padding, as in training crops
MARGIN = 1.5


@dataclass
class Box:
    cx: float
    cy: float
    side: float
    angle: float = 0.0  # degrees; rotates the crop so the hand is upright


@dataclass
class Hand:
    hand: str  # "left" | "right"
    points: np.ndarray  # (21, 3): x, y in frame pixels, conf
    box: Box
    score: float


class OnnxPose:
    def __init__(self, path: str, threads: int | None = None):
        import onnxruntime as ort

        opts = ort.SessionOptions()
        if threads:
            opts.intra_op_num_threads = threads
        self.sess = ort.InferenceSession(str(path), opts, providers=ort.get_available_providers())
        inp = self.sess.get_inputs()[0]
        self.input_name = inp.name
        self.size = inp.shape[2] if isinstance(inp.shape[2], int) else 192

    def crop(self, frame_rgb: np.ndarray, box: Box) -> np.ndarray:
        m = crop_matrix(np.array([box.cx, box.cy]), box.side, self.size, box.angle)
        return cv2.warpAffine(frame_rgb, m, (self.size, self.size), flags=cv2.INTER_LINEAR,
                              borderMode=cv2.BORDER_CONSTANT, borderValue=FILL)

    def run(self, crop_rgb: np.ndarray) -> np.ndarray:
        """Crop -> (21, 3) of u, v in 0..1 across the crop, and heatmap peak."""
        x = ((crop_rgb.astype(np.float32) / 255.0 - IMAGENET_MEAN) / IMAGENET_STD).transpose(2, 0, 1)[None]
        hm = self.sess.run(None, {self.input_name: x.astype(np.float32)})[0]
        coords, conf = decode_heatmaps(hm, self.size // hm.shape[-1])
        uv = (coords[0] + 0.5) / self.size
        return np.concatenate([uv, conf[0][:, None]], 1)


def to_frame(kps: np.ndarray, box: Box) -> np.ndarray:
    a = math.radians(box.angle)
    u = (kps[:, 0] - 0.5) * box.side
    v = (kps[:, 1] - 0.5) * box.side
    x = box.cx + math.cos(a) * u - math.sin(a) * v
    y = box.cy + math.sin(a) * u + math.cos(a) * v
    return np.stack([x, y, kps[:, 2]], 1)


def box_from_points(pts: np.ndarray, prev: Box, min_conf: float) -> Box | None:
    ok = pts[pts[:, 2] >= min_conf]
    if len(ok) < 8:
        return None
    angle = prev.angle
    w, m = pts[0], pts[9]
    if w[2] >= min_conf and m[2] >= min_conf:
        angle = math.degrees(math.atan2(m[0] - w[0], -(m[1] - w[1])))
    a = math.radians(angle)
    us = math.cos(a) * ok[:, 0] + math.sin(a) * ok[:, 1]
    vs = -math.sin(a) * ok[:, 0] + math.cos(a) * ok[:, 1]
    uc, vc = (us.min() + us.max()) / 2, (vs.min() + vs.max()) / 2
    side = max(us.max() - us.min(), vs.max() - vs.min(), prev.side * 0.25) * MARGIN
    return Box(math.cos(a) * uc - math.sin(a) * vc, math.sin(a) * uc + math.cos(a) * vc, float(side), angle)


def estimate_hand(model: OnnxPose, frame_rgb: np.ndarray, init: Box, hand: str,
                  angles=(0, 90, 180, 270), refine: int = 2, min_conf: float = 0.15) -> Hand:
    def run(box: Box) -> Hand:
        kps = model.run(model.crop(frame_rgb, box))
        return Hand(hand, to_frame(kps, box), box, float(kps[:, 2].mean()))

    best = max((run(Box(init.cx, init.cy, init.side, a)) for a in angles), key=lambda h: h.score)
    for _ in range(refine):
        box = box_from_points(best.points, best.box, min_conf)
        if box is None:
            break
        r = run(box)
        if r.score < best.score * 0.5:  # confidence is not comparable across crops: only reject a lost hand
            break
        best = r
    return best


def initial_boxes(kmap: dict | None, w: int, h: int, raw_left_is_user_right: bool) -> dict[str, Box]:
    def fallback(side: str) -> Box:
        raw_left = (side == "left") != raw_left_is_user_right
        return Box(w * (0.28 if raw_left else 0.72), h / 2, min(w, h) * 0.55)

    out = {"left": fallback("left"), "right": fallback("right")}
    if not kmap:
        return out
    sx, sy = w / kmap["frame_size"][0], h / kmap["frame_size"][1]
    over = kmap.get("finger_overrides") or {}
    pitch = key_pitch([(k["x"] * sx, k["y"] * sy) for k in kmap["keys"]])
    for side in ("left", "right"):
        pts = [(k["x"] * sx, k["y"] * sy) for k in kmap["keys"]
               if (f := finger_for(k["code"], over)) and side_of(f) == side and not f.endswith("thumb")]
        if len(pts) < 3:
            continue
        xs, ys = np.array(pts).T
        # At least HAND_PITCHES key widths: a hand (with crop margin) spans that many keys, even when
        # only a few keys are mapped.
        side_px = max(xs.max() - xs.min(), ys.max() - ys.min()) * 1.6
        out[side] = Box((xs.min() + xs.max()) / 2, (ys.min() + ys.max()) / 2, float(max(side_px, HAND_PITCHES * pitch)))
    return out


HAND_PITCHES = 12


def key_pitch(pts: list[tuple[float, float]]) -> float:
    """Typical distance between neighbouring keys: median nearest-neighbour distance."""
    a = np.array(pts, dtype=np.float64)
    if len(a) < 2:
        return 0.0
    d = np.hypot(*(a[:, None, :] - a[None, :, :]).transpose(2, 0, 1))
    d[d < 1] = np.inf  # same spot (a key mapped twice)
    nn = d.min(1)
    return float(np.median(nn[np.isfinite(nn)])) if np.isfinite(nn).any() else 0.0


def key_positions(kmap: dict | None, code: str, w: int, h: int) -> list[tuple[float, float]]:
    if not kmap:
        return []
    sx, sy = w / kmap["frame_size"][0], h / kmap["frame_size"][1]
    return [(k["x"] * sx, k["y"] * sy) for k in kmap["keys"] if k["code"] == code]


@dataclass
class Presser:
    finger: str | None
    hand: str | None
    joint: int | None
    key: tuple[float, float] | None
    dist: float  # distance tip -> key as a fraction of the hand box side


def find_presser(hands: list[Hand], keys: list[tuple[float, float]], label: str | None,
                 min_conf: float = 0.15, max_dist: float = 0.3, ratio: float | None = 1.5) -> Presser:
    """The fingertip on the pressed key. With a finger label, that finger; otherwise the confident
    fingertip nearest the key, if within `max_dist` and (when `ratio` is set) clearly nearer than any
    other finger."""
    none = Presser(label, side_of(label) if label else None, tip_of(label) if label else None, None, math.inf)
    if not keys:
        return none

    def nearest_key(p):
        return min(keys, key=lambda k: math.hypot(k[0] - p[0], k[1] - p[1]))

    if label:
        h = next((r for r in hands if r.hand == side_of(label)), None)
        if h is None:
            return none
        p = h.points[tip_of(label)]
        k = nearest_key(p)
        return Presser(label, h.hand, tip_of(label), k, math.hypot(k[0] - p[0], k[1] - p[1]) / h.box.side)
    cands = []
    for h in hands:
        for j in FINGERTIPS:
            p = h.points[j]
            if p[2] < min_conf:
                continue
            k = nearest_key(p)
            cands.append((math.hypot(k[0] - p[0], k[1] - p[1]) / h.box.side, h, j, k))
    cands.sort(key=lambda c: c[0])
    if not cands or cands[0][0] > max_dist:
        return none
    if ratio and len(cands) > 1 and cands[1][0] < cands[0][0] * ratio:
        return none
    d, h, j, k = cands[0]
    return Presser(finger_at(h.hand, j), h.hand, j, k, d)
