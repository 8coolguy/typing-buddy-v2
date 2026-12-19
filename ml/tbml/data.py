"""Hand-crop dataset with augmentation and Gaussian heatmap targets.

Reads the common JSONL format written by scripts/convert_to_common.py:
{image_path, width, height, hand, keypoints: [[x, y, visible] * 21], source, ...}

Every sample is cropped around its keypoints, so FreiHAND (224x224 crops) and CMU
(full 1280x720 frames) end up looking the same to the model.
"""

from __future__ import annotations

import json
import math
import random
from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np
import torch
from torch.utils.data import Dataset

NUM_JOINTS = 21
FINGERTIPS = [4, 8, 12, 16, 20]
FREIHAND_POSES = 32560  # FreiHAND image id i + 32560*k shares the labels of pose i
IMAGENET_MEAN = np.array([0.485, 0.456, 0.406], dtype=np.float32)
IMAGENET_STD = np.array([0.229, 0.224, 0.225], dtype=np.float32)

ML_ROOT = Path(__file__).resolve().parents[1]
cv2.setNumThreads(0)  # DataLoader workers parallelise; OpenCV's own pool would oversubscribe the CPU


def load_jsonl(path: str | Path) -> list[dict]:
    path = Path(path)
    if not path.is_absolute():
        path = ML_ROOT / path
    with open(path) as f:
        return [json.loads(line) for line in f if line.strip()]


def freihand_pose_id(rec: dict) -> int:
    return int(Path(rec["image_path"]).stem) % FREIHAND_POSES


def split_freihand(records: list[dict], val_every: int = 20) -> tuple[list[dict], list[dict]]:
    """Hold out every `val_every`-th *pose* (not image), so the 4 background variants of a
    pose never land on both sides of the split."""
    train, val = [], []
    for r in records:
        (val if freihand_pose_id(r) % val_every == 0 else train).append(r)
    return train, val


@dataclass
class AugConfig:
    scale: tuple[float, float] = (0.8, 1.25)  # crop size multiplier
    shift: float = 0.12  # max center shift, fraction of crop size
    rotate: float = 45.0  # max |degrees|
    flip_p: float = 0.5
    color_p: float = 0.8
    blur_p: float = 0.3
    noise_p: float = 0.2
    # Our own typing sessions are cropped like inference does (tbml/pose.py: hand turned upright,
    # wrist -> middle knuckle pointing up), so jitter around that instead of the camera's angle.
    upright_rotate: float = 20.0


def keypoint_box(kps: np.ndarray) -> tuple[np.ndarray, float]:
    """Center and side of the square box around visible keypoints."""
    vis = kps[:, 2] > 0
    pts = kps[vis, :2] if vis.any() else kps[:, :2]
    lo, hi = pts.min(0), pts.max(0)
    return (lo + hi) / 2, float(max(hi - lo).max())


def upright_box(kps: np.ndarray) -> tuple[np.ndarray, float, float] | None:
    """Center, side and angle of the box inference crops (tbml.pose.box_from_points): the hand turned so
    wrist -> middle knuckle points up, sized along those axes. None without a visible wrist and knuckle."""
    if kps[0, 2] <= 0 or kps[9, 2] <= 0:
        return None
    w, m = kps[0], kps[9]
    angle = math.degrees(math.atan2(m[0] - w[0], -(m[1] - w[1])))
    pts = kps[kps[:, 2] > 0, :2].astype(np.float64)
    a = math.radians(angle)
    us = math.cos(a) * pts[:, 0] + math.sin(a) * pts[:, 1]
    vs = -math.sin(a) * pts[:, 0] + math.cos(a) * pts[:, 1]
    uc, vc = (us.min() + us.max()) / 2, (vs.min() + vs.max()) / 2
    center = np.array([math.cos(a) * uc - math.sin(a) * vc, math.sin(a) * uc + math.cos(a) * vc])
    return center, float(max(us.max() - us.min(), vs.max() - vs.min())), angle


def crop_matrix(center: np.ndarray, side: float, out: int, angle_deg: float) -> np.ndarray:
    """2x3 affine mapping a rotated square of `side` px at `center` onto an out x out image."""
    s = out / side
    a = math.radians(angle_deg)
    cos, sin = math.cos(a) * s, math.sin(a) * s
    # Rotate+scale about `center`, then move `center` to the output center.
    cx, cy = center
    oc = (out - 1) / 2
    return np.array(
        [[cos, sin, oc - cos * cx - sin * cy], [-sin, cos, oc + sin * cx - cos * cy]],
        dtype=np.float64,
    )


def apply_affine(pts: np.ndarray, m: np.ndarray) -> np.ndarray:
    return pts @ m[:, :2].T + m[:, 2]


def encode_heatmaps(kps: np.ndarray, size: int, stride: int, sigma: float) -> np.ndarray:
    """Gaussian heatmaps (J, size/stride, size/stride). Pixel-center convention:
    input x maps to heatmap coordinate (x + 0.5) / stride - 0.5."""
    hm_size = size // stride
    grid = np.arange(hm_size, dtype=np.float32)
    hx = (kps[:, 0] + 0.5) / stride - 0.5
    hy = (kps[:, 1] + 0.5) / stride - 0.5
    gx = np.exp(-((grid[None, :] - hx[:, None]) ** 2) / (2 * sigma**2))
    gy = np.exp(-((grid[None, :] - hy[:, None]) ** 2) / (2 * sigma**2))
    return (gy[:, :, None] * gx[:, None, :]).astype(np.float32)


def decode_heatmaps(hm: np.ndarray, stride: int) -> tuple[np.ndarray, np.ndarray]:
    """Argmax + quarter-pixel shift toward the higher neighbour.
    hm: (N, J, H, W) -> coords (N, J, 2) in input pixels, confidence (N, J)."""
    n, j, h, w = hm.shape
    flat = hm.reshape(n, j, -1)
    idx = flat.argmax(-1)
    conf = flat.max(-1)
    y, x = np.divmod(idx, w)
    xs, ys = x.astype(np.float32), y.astype(np.float32)
    ni, ji = np.meshgrid(np.arange(n), np.arange(j), indexing="ij")
    xl, xr = np.clip(x - 1, 0, w - 1), np.clip(x + 1, 0, w - 1)
    yu, yd = np.clip(y - 1, 0, h - 1), np.clip(y + 1, 0, h - 1)
    xs += 0.25 * np.sign(hm[ni, ji, y, xr] - hm[ni, ji, y, xl])
    ys += 0.25 * np.sign(hm[ni, ji, yd, x] - hm[ni, ji, yu, x])
    coords = np.stack([(xs + 0.5) * stride - 0.5, (ys + 0.5) * stride - 0.5], -1)
    return coords, conf


def _color_aug(img: np.ndarray, rng: random.Random, cfg: AugConfig) -> np.ndarray:
    out = img.astype(np.float32)
    if rng.random() < cfg.color_p:
        out = out * rng.uniform(0.6, 1.4) + rng.uniform(-30, 30)  # contrast, brightness
        out = np.clip(out, 0, 255)
        gamma = rng.uniform(0.7, 1.8)  # >1 darkens: dim rooms are common for webcams
        out = 255.0 * (out / 255.0) ** gamma
        out *= np.array([rng.uniform(0.85, 1.15) for _ in range(3)], dtype=np.float32)  # white balance
    if rng.random() < cfg.blur_p:
        if rng.random() < 0.5:
            k = rng.choice([3, 5, 7, 9])  # motion blur: fast keystrokes smear fingertips
            kernel = np.zeros((k, k), np.float32)
            kernel[k // 2, :] = 1.0 / k
            rot = cv2.getRotationMatrix2D(((k - 1) / 2, (k - 1) / 2), rng.uniform(0, 180), 1.0)
            kernel = cv2.warpAffine(kernel, rot, (k, k))
            kernel /= max(kernel.sum(), 1e-6)
            out = cv2.filter2D(out, -1, kernel)
        else:
            out = cv2.GaussianBlur(out, (0, 0), rng.uniform(0.5, 1.5))
    if rng.random() < cfg.noise_p:
        out = out + np.random.normal(0, rng.uniform(2, 10), out.shape).astype(np.float32)
    return np.clip(out, 0, 255)


def to_tensor(img_rgb: np.ndarray) -> torch.Tensor:
    x = (img_rgb.astype(np.float32) / 255.0 - IMAGENET_MEAN) / IMAGENET_STD
    return torch.from_numpy(x.transpose(2, 0, 1).copy())


class HandCropDataset(Dataset):
    """Returns (image, heatmaps, weights, keypoints, box_side, hand_is_left).

    keypoints are in input-crop pixels; box_side is the keypoint box size in crop pixels
    (the PCK normaliser)."""

    def __init__(
        self,
        records: list[dict],
        input_size: int = 192,
        stride: int = 4,
        sigma: float = 2.0,
        train: bool = True,
        margin: float = 1.5,
        aug: AugConfig | None = None,
        seed: int = 0,
    ):
        self.records = records
        self.size = input_size
        self.stride = stride
        self.sigma = sigma
        self.train = train
        self.margin = margin
        self.aug = aug or AugConfig()
        self.seed = seed

    def __len__(self) -> int:
        return len(self.records)

    def load(self, rec: dict) -> np.ndarray:
        if "jpeg" in rec:  # packed crop (tbml.pack)
            img = cv2.imdecode(np.frombuffer(rec["jpeg"], np.uint8), cv2.IMREAD_COLOR)
        else:
            img = cv2.imread(str(ML_ROOT / rec["image_path"]), cv2.IMREAD_COLOR)
        if img is None:
            raise FileNotFoundError(rec.get("image_path", rec.get("id")))
        return cv2.cvtColor(img, cv2.COLOR_BGR2RGB)

    def __getitem__(self, i: int):
        rec = self.records[i]
        img = self.load(rec)
        kps = np.asarray(rec["keypoints"], dtype=np.float32)
        up = upright_box(kps) if rec.get("source") == "session" else None
        if up:
            center, side, base_angle = up
        else:
            (center, side), base_angle = keypoint_box(kps), 0.0
        side = max(side, 8.0) * self.margin
        angle, flip, left = base_angle, False, rec.get("hand") == "left"

        rng = random.Random() if self.train else random.Random(self.seed + i)
        if self.train:
            a = self.aug
            side *= rng.uniform(*a.scale)
            center = center + np.array([rng.uniform(-a.shift, a.shift) for _ in range(2)]) * side
            spread = a.upright_rotate if up else a.rotate
            angle = base_angle + rng.uniform(-spread, spread)
            flip = rng.random() < a.flip_p

        m = crop_matrix(center, side, self.size, angle)
        crop = cv2.warpAffine(
            img, m, (self.size, self.size), flags=cv2.INTER_LINEAR,
            borderMode=cv2.BORDER_CONSTANT, borderValue=(124, 116, 104),
        )
        pts = apply_affine(kps[:, :2].astype(np.float64), m).astype(np.float32)
        if flip:
            crop = crop[:, ::-1]
            pts[:, 0] = self.size - 1 - pts[:, 0]
            left = not left
        if self.train:
            crop = _color_aug(crop, rng, self.aug)

        # Visibility doubles as a loss weight: 1 for labelled points, fractions for pseudo-labels
        # (our own typing sessions, tbml.sessions); 0 = not visible.
        vis = np.clip(kps[:, 2], 0.0, 1.0)
        inside = (pts >= 0).all(1) & (pts <= self.size - 1).all(1)
        weights = np.where(inside, vis, 0.0)
        mask = weights > 0
        # PCK normaliser: keypoint box size measured after augmentation.
        box = float((pts[mask].max(0) - pts[mask].min(0)).max()) if mask.any() else self.size / self.margin

        return (
            to_tensor(np.ascontiguousarray(crop)),
            torch.from_numpy(encode_heatmaps(pts, self.size, self.stride, self.sigma)),
            torch.from_numpy(weights.astype(np.float32)),
            torch.from_numpy(pts),
            torch.tensor(max(box, 1.0), dtype=torch.float32),
            torch.tensor(left),
        )
