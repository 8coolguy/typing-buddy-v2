"""Keypoint metrics. Errors are normalised by the keypoint box size so crops of any
resolution are comparable (PCK@0.05 ~ within 5% of the hand's size)."""

from __future__ import annotations

import numpy as np

from .data import FINGERTIPS


class KeypointMeter:
    def __init__(self, thresholds=(0.05, 0.1, 0.2)):
        self.thresholds = thresholds
        self.err: list[np.ndarray] = []  # (N, J) normalised errors, NaN where invisible
        self.err_px: list[np.ndarray] = []
        self.ident: list[np.ndarray] = []  # (N, 5) 0 right finger, 1 neighbour swap, 2 far; -1 skipped

    def update(self, pred: np.ndarray, gt: np.ndarray, weights: np.ndarray, box: np.ndarray):
        d = np.linalg.norm(pred - gt, axis=-1)  # (N, J) crop pixels
        d = np.where(weights > 0, d, np.nan)
        self.err_px.append(d)
        self.err.append(d / box[:, None])
        self.ident.append(tip_identity(pred, gt, weights, box))

    def summary(self) -> dict:
        if not self.err:
            return {}
        e = np.concatenate(self.err)
        px = np.concatenate(self.err_px)
        tips = e[:, FINGERTIPS]
        out = {
            "n": int(e.shape[0]),
            "mean_err_norm": float(np.nanmean(e)),
            "mean_err_px": float(np.nanmean(px)),
            "tip_err_norm": float(np.nanmean(tips)),
            "tip_err_px": float(np.nanmean(px[:, FINGERTIPS])),
        }
        ident = np.concatenate(self.ident)
        ident = ident[ident >= 0]
        if ident.size:
            out["tip_id_correct"] = float((ident == 0).mean())
            out["tip_id_swap"] = float((ident == 1).mean())
            out["tip_id_far"] = float((ident == 2).mean())
        for t in self.thresholds:
            valid = ~np.isnan(e)
            out[f"pck@{t}"] = float((e[valid] < t).mean())
            tv = ~np.isnan(tips)
            out[f"tip_pck@{t}"] = float((tips[tv] < t).mean())
        return out


def tip_identity(pred: np.ndarray, gt: np.ndarray, weights: np.ndarray, box: np.ndarray, far: float = 0.2) -> np.ndarray:
    """For each predicted fingertip, which true fingertip is it nearest to?
    0 = its own finger, 1 = another finger's tip (identity swap), 2 = no tip within `far`
    (fraction of hand size). Hands without all 5 tips visible are skipped (-1)."""
    p, g = pred[:, FINGERTIPS], gt[:, FINGERTIPS]
    d = np.linalg.norm(p[:, :, None] - g[:, None], axis=-1) / box[:, None, None]  # (N, pred 5, true 5)
    nearest = d.argmin(-1)
    out = np.where(d.min(-1) > far, 2, np.where(nearest == np.arange(5), 0, 1))
    out[(weights[:, FINGERTIPS] > 0).sum(1) < 5] = -1
    return out
