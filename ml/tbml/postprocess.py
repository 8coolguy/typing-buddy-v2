"""Fix fingertip identity swaps after decoding.

Two ideas, usable separately or together:

chain_assign  Pool candidate tip locations (top peaks of all five tip heatmaps), then give
              each finger the candidate that best continues *its own* joint chain
              (PIP -> DIP -> tip, i.e. MCP -> IP -> tip for the thumb), weighted against
              how strongly that finger's own heatmap fires there. A one-to-one assignment
              (Hungarian) stops two fingers claiming the same tip.

order_tips    The four non-thumb fingers fan out from the wrist in a fixed angular order
              (index, middle, ring, pinky), and the knuckles tell us which way round. If
              the predicted tips are out of that order, re-sort them. The thumb is left
              alone because it crosses the palm. This is a strong prior for hands resting
              on a keyboard, and weaker for fists and odd poses.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy.ndimage import maximum_filter
from scipy.optimize import linear_sum_assignment

from .data import FINGERTIPS

# Joint indices per finger (thumb, index, middle, ring, pinky): base, mid, distal, tip
CHAINS = np.array([[1 + 4 * f, 2 + 4 * f, 3 + 4 * f, 4 + 4 * f] for f in range(5)])
MCPS = np.array([2, 5, 9, 13, 17])  # thumb MCP, then finger MCPs


@dataclass
class ChainParams:
    beta: float = 0.5  # weight of "own heatmap evidence" vs chain geometry
    ratio: float = 0.85  # distal segment length as a fraction of the previous segment
    peaks_per_channel: int = 2
    min_peak: float = 0.05  # ignore peaks weaker than this (absolute heatmap value)


def hand_size(coords: np.ndarray) -> np.ndarray:
    return np.maximum((coords.max(1) - coords.min(1)).max(-1), 1.0)


def _peaks(hm: np.ndarray, k: int, min_peak: float) -> list[tuple[int, int]]:
    local = (hm == maximum_filter(hm, size=3)) & (hm >= min_peak)
    ys, xs = np.nonzero(local)
    order = np.argsort(-hm[ys, xs])[:k]
    return [(int(ys[i]), int(xs[i])) for i in order]


def _subpixel(hm: np.ndarray, y: int, x: int, stride: int) -> np.ndarray:
    h, w = hm.shape
    dx = np.sign(hm[y, min(x + 1, w - 1)] - hm[y, max(x - 1, 0)]) * 0.25
    dy = np.sign(hm[min(y + 1, h - 1), x] - hm[max(y - 1, 0), x]) * 0.25
    return np.array([(x + dx + 0.5) * stride - 0.5, (y + dy + 0.5) * stride - 0.5], np.float32)


def chain_assign(heatmaps: np.ndarray, coords: np.ndarray, stride: int, p: ChainParams = ChainParams()) -> np.ndarray:
    """heatmaps (N, 21, H, W), coords (N, 21, 2) -> coords with fingertips reassigned."""
    out = coords.copy()
    size = hand_size(coords)
    for n in range(len(coords)):
        hm = heatmaps[n]
        cand, cells = [], []
        for f, j in enumerate(FINGERTIPS):
            for y, x in _peaks(hm[j], p.peaks_per_channel, p.min_peak):
                if any(abs(y - cy) <= 1 and abs(x - cx) <= 1 for cy, cx in cells):
                    continue  # same spot found by another channel
                cells.append((y, x))
                cand.append(_subpixel(hm[j], y, x, stride))
        if len(cand) < 5:
            continue  # not enough evidence to reassign; keep the plain argmax
        cand = np.stack(cand)
        mid, distal = coords[n, CHAINS[:, 1]], coords[n, CHAINS[:, 2]]
        expect = distal + p.ratio * (distal - mid)  # (5, 2) where each finger's tip "should" be
        geo = np.linalg.norm(cand[:, None] - expect[None], axis=-1) / size[n]  # (C, 5)
        peak = np.array([hm[j].max() for j in FINGERTIPS]) + 1e-6
        own = np.array([[hm[j, y, x] for j in FINGERTIPS] for y, x in cells]) / peak  # (C, 5)
        rows, cols = linear_sum_assignment(geo + p.beta * (1 - own))
        out[n, np.array(FINGERTIPS)[cols]] = cand[rows]
    return out


def order_tips(coords: np.ndarray) -> np.ndarray:
    """Re-sort index..pinky tips into the angular order their knuckles have around the wrist."""
    out = coords.copy()
    wrist = coords[:, 0]
    ref = coords[:, 9] - wrist  # wrist -> middle MCP
    ref_ang = np.arctan2(ref[:, 1], ref[:, 0])

    def ang(pts):  # angle of pts around the wrist, relative to ref, wrapped to (-pi, pi]
        v = pts - wrist[:, None]
        a = np.arctan2(v[..., 1], v[..., 0]) - ref_ang[:, None]
        return (a + np.pi) % (2 * np.pi) - np.pi

    mcp_ang = ang(coords[:, MCPS[1:]])  # (N, 4)
    direction = np.sign(mcp_ang[:, 3] - mcp_ang[:, 0])  # +1 if index -> pinky goes counter-clockwise
    tips = np.array(FINGERTIPS[1:])
    tip_ang = ang(coords[:, tips]) * direction[:, None]
    order = np.argsort(tip_ang, axis=1)  # which predicted tip should be index, middle, ...
    out[:, tips] = np.take_along_axis(coords[:, tips], order[..., None], axis=1)
    return out
