"""Evaluate a checkpoint on the held-out splits and optionally draw predictions.

  uv run python -m tbml.evaluate runs/smoke/best.pt --vis
"""

from __future__ import annotations

import os
import argparse
import json
from pathlib import Path

import cv2
import numpy as np
import torch
from torch.utils.data import DataLoader

from .data import IMAGENET_MEAN, IMAGENET_STD, HandCropDataset, decode_heatmaps
from .model import HeatmapNet
from .sets import get_records
from .train import evaluate, pick_device

SKELETON = [(0, 1), (1, 2), (2, 3), (3, 4), (0, 5), (5, 6), (6, 7), (7, 8), (0, 9), (9, 10), (10, 11), (11, 12),
            (0, 13), (13, 14), (14, 15), (15, 16), (0, 17), (17, 18), (18, 19), (19, 20)]


def load_model(path: str | Path, device: torch.device) -> tuple[HeatmapNet, dict]:
    ckpt = torch.load(path, map_location=device, weights_only=False)
    model = HeatmapNet(ckpt["backbone"], pretrained=False)
    model.load_state_dict(ckpt["model"])
    return model.to(device).eval(), ckpt


def draw_grid(model: HeatmapNet, ds: HandCropDataset, out: Path, n: int = 16, device="cpu"):
    tiles = []
    for i in np.linspace(0, len(ds) - 1, n).astype(int).tolist():
        img, _, w, kps, *_ = ds[i]
        with torch.no_grad():
            coords, _ = decode_heatmaps(model(img[None].to(device)).cpu().numpy(), model.stride)
        rgb = ((img.numpy().transpose(1, 2, 0) * IMAGENET_STD + IMAGENET_MEAN) * 255).clip(0, 255).astype(np.uint8)
        tile = cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR)
        for pts, color in ((kps.numpy(), (0, 200, 0)), (coords[0], (0, 80, 255))):  # green = label, orange = prediction
            for a, b in SKELETON:
                cv2.line(tile, tuple(int(v) for v in pts[a]), tuple(int(v) for v in pts[b]), color, 1, cv2.LINE_AA)
            for x, y in pts[[4, 8, 12, 16, 20]]:
                cv2.circle(tile, (int(x), int(y)), 3, color, -1, cv2.LINE_AA)
        tiles.append(tile)
    cols = 4
    rows = [np.hstack(tiles[r * cols:(r + 1) * cols]) for r in range(len(tiles) // cols)]
    cv2.imwrite(str(out), np.vstack(rows))


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("checkpoint")
    p.add_argument("--splits", nargs="+", default=["test_frei", "test_cmu"])
    p.add_argument("--limit", type=int, default=None, help="random subset per split")
    p.add_argument("--batch", type=int, default=64)
    p.add_argument("--workers", type=int, default=min(4, os.cpu_count() or 1))
    p.add_argument("--vis", action="store_true", help="write a prediction grid per split")
    p.add_argument("--device", default="auto")
    args = p.parse_args(argv)

    device = pick_device(args.device)
    model, ckpt = load_model(args.checkpoint, device)
    run = Path(args.checkpoint).parent
    results = {}
    for split in args.splits:
        ds = HandCropDataset(get_records(split, args.limit), input_size=ckpt["size"], train=False)
        loader = DataLoader(ds, batch_size=args.batch, num_workers=args.workers)
        results[split] = evaluate(model, loader, device)
        print(split, json.dumps({k: round(v, 4) if isinstance(v, float) else v for k, v in results[split].items()}))
        if args.vis:
            draw_grid(model, ds, run / f"pred_{split}.png", device=device)
            print("  wrote", run / f"pred_{split}.png")
    (run / "eval.json").write_text(json.dumps(results, indent=2))


if __name__ == "__main__":
    main()
