"""Compare fingertip identity fixes: plain argmax vs chain assignment vs finger ordering.

Tunes chain_assign's parameters on `val`, then reports every variant on the test splits.

  uv run python -m tbml.identity runs/cpu_small/best.pt
"""

from __future__ import annotations

import os
import argparse
import itertools
import json
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader

from .data import HandCropDataset, decode_heatmaps
from .evaluate import load_model
from .metrics import KeypointMeter
from .postprocess import ChainParams, chain_assign, order_tips
from .sets import get_records


@torch.no_grad()
def predict(model, split: str, limit: int | None, workers: int, size: int = 192):
    ds = HandCropDataset(get_records(split, limit), input_size=size, train=False)
    hms, gts, ws, boxes = [], [], [], []
    for img, _, w, kps, box, _ in DataLoader(ds, batch_size=64, num_workers=workers):
        hms.append(model(img).numpy().astype(np.float16))  # halves memory; plenty for peak finding
        gts.append(kps.numpy()), ws.append(w.numpy()), boxes.append(box.numpy())
    return np.concatenate(hms).astype(np.float32), np.concatenate(gts), np.concatenate(ws), np.concatenate(boxes)


def score(coords, gt, w, box) -> dict:
    m = KeypointMeter()
    m.update(coords, gt, w, box)
    s = m.summary()
    return {k: s[k] for k in ("tip_id_correct", "tip_id_swap", "tip_id_far", "tip_pck@0.1", "tip_err_px")}


def variants(hm, stride, params: ChainParams) -> dict[str, np.ndarray]:
    raw, _ = decode_heatmaps(hm, stride)
    chain = chain_assign(hm, raw, stride, params)
    return {"argmax": raw, "chain": chain, "order": order_tips(raw), "chain+order": order_tips(chain)}


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("checkpoint")
    p.add_argument("--limit", type=int, default=1000)
    p.add_argument("--workers", type=int, default=min(3, os.cpu_count() or 1))
    args = p.parse_args(argv)

    torch.set_num_threads(4)
    model, ckpt = load_model(args.checkpoint, torch.device("cpu"))
    size = ckpt.get("size", 192)
    stride = model.stride

    # 1. tune on val
    hm, gt, w, box = predict(model, "val", args.limit, args.workers, size)
    raw, _ = decode_heatmaps(hm, stride)
    best, best_p = -1.0, ChainParams()
    for beta, ratio, k in itertools.product([0.0, 0.25, 0.5, 1.0, 2.0], [0.6, 0.85, 1.1], [1, 2, 3]):
        prm = ChainParams(beta=beta, ratio=ratio, peaks_per_channel=k)
        acc = score(chain_assign(hm, raw, stride, prm), gt, w, box)["tip_id_correct"]
        if acc > best:
            best, best_p = acc, prm
    print(f"val: argmax tip_id_correct {score(raw, gt, w, box)['tip_id_correct']:.3f}; "
          f"best chain {best:.3f} with {best_p}")

    # 2. report on test splits with the tuned params
    report = {"params": best_p.__dict__, "splits": {}}
    for split in ("val", "test_frei", "test_cmu"):
        if split != "val":
            hm, gt, w, box = predict(model, split, args.limit, args.workers, size)
        rows = {name: score(c, gt, w, box) for name, c in variants(hm, stride, best_p).items()}
        report["splits"][split] = rows
        print(f"\n{split}")
        print(f"  {'variant':12s} {'right':>7s} {'swap':>7s} {'far':>7s} {'tip_pck@0.1':>12s} {'tip_err_px':>11s}")
        for name, r in rows.items():
            print(f"  {name:12s} {r['tip_id_correct']:7.1%} {r['tip_id_swap']:7.1%} {r['tip_id_far']:7.1%} "
                  f"{r['tip_pck@0.1']:12.3f} {r['tip_err_px']:11.1f}")
    out = Path(args.checkpoint).parent / "identity.json"
    out.write_text(json.dumps(report, indent=2))
    print("\nwrote", out)


if __name__ == "__main__":
    main()
