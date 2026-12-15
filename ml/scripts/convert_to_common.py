"""Convert downloaded hand-keypoint datasets into one common JSONL format.

One JSON object per line (one object == one hand in one image):

  {
    "image_path": "data/raw/freihand/training/rgb/00000000.jpg",   # relative to ml/
    "width": 224, "height": 224,
    "hand": "right",              # anatomical side of the hand: "left" | "right" | "unknown"
    "keypoints": [[x, y, v], ...],# 21 entries, pixel coords (origin top-left, x right, y down)
    "source": "freihand",
    "split": "train",             # train | val | test (as defined by the source dataset)
    "id": "freihand/train/00000000"
  }

Visibility `v`: 1 = joint is annotated and its projection lies inside the image;
0 = not annotated or outside the image. (No starter dataset labels self-occlusion, so
v=1 does NOT guarantee the joint is unoccluded.)

Joint order (MediaPipe Hands / OpenPose order; documented in data/README.md):
   0 wrist
   1 thumb_cmc   2 thumb_mcp   3 thumb_ip    4 thumb_tip
   5 index_mcp   6 index_pip   7 index_dip   8 index_tip
   9 middle_mcp 10 middle_pip 11 middle_dip 12 middle_tip
  13 ring_mcp   14 ring_pip   15 ring_dip   16 ring_tip
  17 pinky_mcp  18 pinky_pip  19 pinky_dip  20 pinky_tip

Both FreiHAND and CMU already use this order, so their converters only reformat; RHD
(if you add it) stores fingers tip->root and needs re-ordering -- see RHD_TO_COMMON.

Usage (from ml/):
  uv run python scripts/convert_to_common.py                       # every dataset found in data/raw
  uv run python scripts/convert_to_common.py --datasets freihand
  uv run python scripts/convert_to_common.py --freihand-variants gs # only green-screen originals

Outputs: data/processed/<source>_<split>.jsonl  and  data/processed/summary.json
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
from PIL import Image
from tqdm import tqdm

sys.path.insert(0, str(Path(__file__).resolve().parent))
from dl_common import ML_ROOT, PROCESSED_DIR, RAW_DIR  # noqa: E402

JOINT_NAMES = [
    "wrist",
    "thumb_cmc", "thumb_mcp", "thumb_ip", "thumb_tip",
    "index_mcp", "index_pip", "index_dip", "index_tip",
    "middle_mcp", "middle_pip", "middle_dip", "middle_tip",
    "ring_mcp", "ring_pip", "ring_dip", "ring_tip",
    "pinky_mcp", "pinky_pip", "pinky_dip", "pinky_tip",
]
NUM_JOINTS = 21
# (parent, child) pairs for drawing / bone-length checks
SKELETON = [(0, 1), (1, 2), (2, 3), (3, 4),
            (0, 5), (5, 6), (6, 7), (7, 8),
            (0, 9), (9, 10), (10, 11), (11, 12),
            (0, 13), (13, 14), (14, 15), (15, 16),
            (0, 17), (17, 18), (18, 19), (19, 20)]

# RHD (not downloaded yet) is commonly described as: 0 wrist, then per finger tip..root
# (thumb 1-4 = tip,ip,mcp,cmc; index 5-8 = tip,dip,pip,mcp, ...), with keypoints 0-20 = left hand
# and 21-41 = right hand. UNVERIFIED here: check the README inside RHD_v1-1.zip before using.
# common[i] = rhd[RHD_TO_COMMON[i]]
RHD_TO_COMMON = [0, 4, 3, 2, 1, 8, 7, 6, 5, 12, 11, 10, 9, 16, 15, 14, 13, 20, 19, 18, 17]


def rel(p: Path) -> str:
    return p.resolve().relative_to(ML_ROOT).as_posix()


def project(xyz: np.ndarray, K: np.ndarray) -> np.ndarray:
    """Pinhole projection of camera-frame 3D points (N,3) with intrinsics K (3,3) -> pixels (N,2)."""
    uvw = xyz @ K.T
    return uvw[:, :2] / uvw[:, 2:3]


def make_keypoints(uv: np.ndarray, w: int, h: int, labeled: np.ndarray | None = None) -> list[list[float]]:
    assert uv.shape == (NUM_JOINTS, 2), uv.shape
    inside = (uv[:, 0] >= 0) & (uv[:, 0] < w) & (uv[:, 1] >= 0) & (uv[:, 1] < h)
    vis = inside if labeled is None else (inside & labeled)
    return [[round(float(x), 2), round(float(y), 2), int(v)] for (x, y), v in zip(uv, vis)]


# --------------------------------------------------------------------------- FreiHAND
FREIHAND_VARIANTS = ["gs", "hom", "sample", "auto"]  # image id = idx + 32560 * variant_index


def convert_freihand(root: Path, variants: list[str]):
    """FreiHAND v2: 3D joints in camera coords (metres) + K per unique sample. All right hands."""
    def load(name):
        with open(root / name) as f:
            return json.load(f)

    splits = []
    if (root / "training_xyz.json").exists():
        splits.append(("train", "training", load("training_xyz.json"), load("training_K.json"), variants))
    if (root / "evaluation_xyz.json").exists():
        # eval annotations only ship in FreiHAND_pub_v2_eval.zip; eval images exist only as one variant
        splits.append(("val", "evaluation", load("evaluation_xyz.json"), load("evaluation_K.json"), ["gs"]))

    for split, folder, xyz_list, k_list, vars_ in splits:
        n = len(xyz_list)
        assert len(k_list) == n
        first = root / folder / "rgb" / "00000000.jpg"
        with Image.open(first) as im:
            w, h = im.size  # FreiHAND images are all 224x224; verified on the first, asserted below
        uvs = [project(np.asarray(xyz, np.float64), np.asarray(K, np.float64)) for xyz, K in zip(xyz_list, k_list)]
        rows = []
        for vi, var in enumerate(vars_):
            for idx in range(n):
                img_id = idx + n * vi
                img = root / folder / "rgb" / f"{img_id:08d}.jpg"
                if not img.exists():
                    continue
                rows.append({
                    "image_path": rel(img), "width": w, "height": h, "hand": "right",
                    "keypoints": make_keypoints(uvs[idx], w, h),
                    "source": "freihand", "split": split, "id": f"freihand/{split}/{img_id:08d}",
                    "variant": var if split == "train" else "real",  # eval images are real backgrounds
                })
        # spot-check image size on a few random files
        for r in rows[:: max(1, len(rows) // 20)]:
            with Image.open(ML_ROOT / r["image_path"]) as im:
                assert im.size == (w, h), (r["image_path"], im.size)
        yield split, rows


# --------------------------------------------------------------------------- CMU hand DB
def convert_cmu(root: Path):
    """CMU Panoptic hand DB, manual part: per-image JSON with 2D hand_pts [x,y,vis] in OpenPose order."""
    base = root / "hand_labels"
    for split, folder in (("train", "manual_train"), ("test", "manual_test")):
        d = base / folder
        if not d.is_dir():
            continue
        rows = []
        for js in tqdm(sorted(d.glob("*.json")), desc=f"cmu {split}", leave=False, disable=None):
            with open(js) as f:
                a = json.load(f)
            img = js.with_suffix(".jpg")
            if not img.exists():
                continue
            with Image.open(img) as im:
                w, h = im.size
            pts = np.asarray(a["hand_pts"], np.float64)
            rows.append({
                "image_path": rel(img), "width": w, "height": h,
                "hand": "left" if a.get("is_left") else "right",
                "keypoints": make_keypoints(pts[:, :2], w, h, labeled=pts[:, 2] > 0),
                "source": "cmu_hands_manual", "split": split, "id": f"cmu/{folder}/{js.stem}",
            })
        yield split, rows


CONVERTERS = {
    "freihand": ("freihand", lambda root, a: convert_freihand(root, a.freihand_variants)),
    "cmu_hands": ("cmu_hands_manual", lambda root, a: convert_cmu(root)),
}


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--raw", type=Path, default=RAW_DIR)
    ap.add_argument("--out", type=Path, default=PROCESSED_DIR)
    ap.add_argument("--datasets", nargs="+", choices=list(CONVERTERS), default=list(CONVERTERS))
    ap.add_argument("--freihand-variants", nargs="+", choices=FREIHAND_VARIANTS, default=FREIHAND_VARIANTS,
                    help="background variants of FreiHAND training images to include (default: all 4)")
    args = ap.parse_args()

    args.out.mkdir(parents=True, exist_ok=True)
    summary = {"joint_names": JOINT_NAMES, "skeleton": SKELETON, "files": {}}
    for ds in args.datasets:
        src_name, fn = CONVERTERS[ds]
        root = args.raw / ds
        if not root.is_dir():
            print(f"[{ds}] not found at {root}, skipping (run scripts/download_{ds}.py)")
            continue
        for split, rows in fn(root, args):
            out = args.out / f"{src_name}_{split}.jsonl"
            with open(out, "w") as f:
                for r in rows:
                    f.write(json.dumps(r, separators=(",", ":")) + "\n")
            vis = np.array([[k[2] for k in r["keypoints"]] for r in rows]) if rows else np.zeros((0, 21))
            hands = {}
            for r in rows:
                hands[r["hand"]] = hands.get(r["hand"], 0) + 1
            summary["files"][out.name] = {
                "samples": len(rows), "hands": hands,
                "visible_fraction": round(float(vis.mean()), 4) if len(rows) else None,
            }
            print(f"[{ds}] {split}: {len(rows):>7} samples -> {rel(out)}  hands={hands}  "
                  f"visible={summary['files'][out.name]['visible_fraction']}")
    with open(args.out / "summary.json", "w") as f:
        json.dump(summary, f, indent=2)


if __name__ == "__main__":
    main()
