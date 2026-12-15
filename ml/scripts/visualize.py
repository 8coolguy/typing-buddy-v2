"""Draw common-format keypoints on random samples and save a grid PNG for sanity checking.

Usage (from ml/):
  uv run python scripts/visualize.py                                  # all data/processed/*.jsonl
  uv run python scripts/visualize.py data/processed/freihand_val.jsonl -n 16 --seed 1
  uv run python scripts/visualize.py --out data/samples/preview.png

Each tile is cropped around the hand (keypoint bbox + margin), resized to --tile px, and
labelled with source/split/hand. Colours: thumb red, index orange, middle green, ring blue,
pinky magenta; wrist white. Joints with v=0 are drawn as hollow circles; fingertips are larger.
If the thumb sits on the wrong side for the labelled hand, or bones cross the palm, the
projection / joint order is wrong.
"""

from __future__ import annotations

import argparse
import json
import random
import sys
from pathlib import Path

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from convert_to_common import SKELETON  # noqa: E402
from dl_common import ML_ROOT, PROCESSED_DIR  # noqa: E402

# BGR colours per finger (index 0 = wrist)
FINGER_COLORS = [(60, 60, 230), (40, 160, 255), (60, 200, 60), (230, 140, 40), (200, 60, 200)]
TIPS = {4, 8, 12, 16, 20}


def joint_color(j: int):
    return (255, 255, 255) if j == 0 else FINGER_COLORS[(j - 1) // 4]


def load_rows(paths: list[Path]) -> dict[str, list[dict]]:
    by_file = {}
    for p in paths:
        with open(p) as f:
            by_file[p.name] = [json.loads(l) for l in f if l.strip()]
    return by_file


def pick(by_file: dict[str, list[dict]], n: int, rng: random.Random) -> list[dict]:
    """Spread n samples as evenly as possible across the input files."""
    files = [k for k, v in by_file.items() if v]
    out, i = [], 0
    pools = {k: rng.sample(by_file[k], min(n, len(by_file[k]))) for k in files}
    while len(out) < n and any(pools.values()):
        k = files[i % len(files)]
        if pools[k]:
            out.append(pools[k].pop())
        i += 1
    return out


def render_tile(row: dict, tile: int) -> np.ndarray:
    img = cv2.imread(str(ML_ROOT / row["image_path"]), cv2.IMREAD_COLOR)
    if img is None:
        t = np.zeros((tile, tile, 3), np.uint8)
        cv2.putText(t, "missing image", (10, tile // 2), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 0, 255), 1)
        return t
    h, w = img.shape[:2]
    assert (w, h) == (row["width"], row["height"]), (row["image_path"], (w, h))
    kp = np.asarray(row["keypoints"], np.float64)
    vis = kp[:, 2] > 0
    pts = kp[vis, :2] if vis.any() else kp[:, :2]

    # square crop around the hand
    x0, y0 = pts.min(0)
    x1, y1 = pts.max(0)
    cx, cy = (x0 + x1) / 2, (y0 + y1) / 2
    half = max(x1 - x0, y1 - y0) * 0.75 + 10
    half = min(half, max(w, h) / 2)
    l, t = int(round(cx - half)), int(round(cy - half))
    size = int(round(2 * half))
    pad = max(0, -l, -t, l + size - w, t + size - h)
    if pad:
        img = cv2.copyMakeBorder(img, pad, pad, pad, pad, cv2.BORDER_CONSTANT, value=(40, 40, 40))
    crop = img[t + pad:t + pad + size, l + pad:l + pad + size]
    s = tile / size
    crop = cv2.resize(crop, (tile, tile), interpolation=cv2.INTER_LINEAR)
    uv = (kp[:, :2] - [l, t]) * s

    lw = max(1, tile // 128)
    for a, b in SKELETON:
        pa, pb = tuple(np.round(uv[a]).astype(int)), tuple(np.round(uv[b]).astype(int))
        cv2.line(crop, pa, pb, joint_color(b), lw + 1, cv2.LINE_AA)
    for j, (x, y) in enumerate(uv):
        r = (4 if j in TIPS else 3) * lw
        cv2.circle(crop, (int(round(x)), int(round(y))), r, joint_color(j), -1 if vis[j] else 1, cv2.LINE_AA)

    label = f"{row['source']}/{row.get('split', '?')} {row['hand']}"
    if row.get("variant"):
        label += f" [{row['variant']}]"
    cv2.rectangle(crop, (0, 0), (tile, 18), (0, 0, 0), -1)
    cv2.putText(crop, label, (4, 13), cv2.FONT_HERSHEY_SIMPLEX, 0.4, (255, 255, 255), 1, cv2.LINE_AA)
    return crop


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("jsonl", nargs="*", type=Path, help="defaults to every data/processed/*.jsonl")
    ap.add_argument("-n", type=int, default=16)
    ap.add_argument("--cols", type=int, default=4)
    ap.add_argument("--tile", type=int, default=256)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", type=Path, default=ML_ROOT / "data" / "samples" / "preview.png")
    args = ap.parse_args()

    paths = args.jsonl or sorted(PROCESSED_DIR.glob("*.jsonl"))
    if not paths:
        sys.exit("no JSONL files found; run scripts/convert_to_common.py first")
    rows = pick(load_rows(paths), args.n, random.Random(args.seed))
    tiles = [render_tile(r, args.tile) for r in rows]
    while len(tiles) % args.cols:
        tiles.append(np.zeros_like(tiles[0]))
    grid = np.vstack([np.hstack(tiles[i:i + args.cols]) for i in range(0, len(tiles), args.cols)])
    args.out.parent.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(args.out), grid)
    print(f"wrote {args.out} ({grid.shape[1]}x{grid.shape[0]}, {len(rows)} samples from {len(paths)} file(s))")
    for r in rows:
        print("  ", r["id"])


if __name__ == "__main__":
    main()
