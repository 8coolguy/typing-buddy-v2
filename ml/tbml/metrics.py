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

    def update(self, pred: np.ndarray, gt: np.ndarray, weights: np.ndarray, box: np.ndarray):
        d = np.linalg.norm(pred - gt, axis=-1)  # (N, J) crop pixels
        d = np.where(weights > 0, d, np.nan)
        self.err_px.append(d)
        self.err.append(d / box[:, None])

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
        for t in self.thresholds:
            valid = ~np.isnan(e)
            out[f"pck@{t}"] = float((e[valid] < t).mean())
            tv = ~np.isnan(tips)
            out[f"tip_pck@{t}"] = float((tips[tv] < t).mean())
        return out
