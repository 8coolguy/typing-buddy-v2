"""Pre-crop hands into one packed file so training doesn't seek a slow disk per image.

Each sample is cropped (axis-aligned, no augmentation) around its keypoints with a wide
margin, so later random scale/shift/rotation still has real pixels around the hand, then
re-encoded as JPEG. Keypoints are moved into the crop's coordinates. Images are read in
path order, which is much faster than random access on a spinning disk.

  uv run python -m tbml.pack train --limit 16000
  uv run python -m tbml.pack val --limit 1000
"""

from __future__ import annotations

import argparse
import pickle
import time
from pathlib import Path

import cv2
import numpy as np
from tqdm import tqdm

from .data import ML_ROOT, apply_affine, crop_matrix, keypoint_box
from .sets import get_split

PACK_DIR = ML_ROOT / "data" / "packed"


def pack_path(split: str, limit: int | None, size: int) -> Path:
    return PACK_DIR / f"{split}_{limit or 'all'}_{size}.pkl"


def pack(split: str, limit: int | None, size: int = 256, margin: float = 2.4, quality: int = 92, seed: int = 0) -> Path:
    recs = sorted(get_split(split, limit, seed=seed), key=lambda r: r["image_path"])
    out = []
    t = time.time()
    for r in tqdm(recs, desc=f"pack {split}"):
        img = cv2.imread(str(ML_ROOT / r["image_path"]), cv2.IMREAD_COLOR)  # BGR
        if img is None:
            continue
        kps = np.asarray(r["keypoints"], dtype=np.float32)
        center, side = keypoint_box(kps)
        m = crop_matrix(center, max(side, 8.0) * margin, size, 0.0)
        crop = cv2.warpAffine(img, m, (size, size), flags=cv2.INTER_AREA if side * margin > size else cv2.INTER_LINEAR,
                              borderMode=cv2.BORDER_CONSTANT, borderValue=(104, 116, 124))
        pts = apply_affine(kps[:, :2].astype(np.float64), m).astype(np.float32)
        ok, jpg = cv2.imencode(".jpg", crop, [cv2.IMWRITE_JPEG_QUALITY, quality])
        assert ok
        out.append({
            "jpeg": jpg.tobytes(),
            "keypoints": np.c_[pts, kps[:, 2]].tolist(),
            "hand": r.get("hand", "unknown"),
            "source": r.get("source"),
            "id": r.get("id", r["image_path"]),
        })
    path = pack_path(split, limit, size)
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "wb") as f:
        pickle.dump({"split": split, "size": size, "margin": margin, "records": out}, f, protocol=5)
    mb = path.stat().st_size / 1e6
    print(f"{path}: {len(out)} crops, {mb:.0f} MB, {len(out) / (time.time() - t):.0f} img/s")
    return path


def load_packed(path: str | Path) -> list[dict]:
    """Records for HandCropDataset (they carry `jpeg` bytes instead of a file path).
    Only load pack files this project wrote: pickle runs code from untrusted files."""
    with open(path, "rb") as f:
        return pickle.load(f)["records"]


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("splits", nargs="+", choices=["train", "val", "test_frei", "test_cmu"])
    p.add_argument("--limit", type=int, default=None)
    p.add_argument("--size", type=int, default=256)
    args = p.parse_args(argv)
    for s in args.splits:
        pack(s, args.limit, args.size)


if __name__ == "__main__":
    main()
