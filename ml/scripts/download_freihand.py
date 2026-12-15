"""Download FreiHAND v2 (Zimmermann et al., ICCV 2019) into data/raw/freihand/.

Page:    https://lmb.informatik.uni-freiburg.de/resources/datasets/FreihandDataset.en.html
License: research purposes only, commercial use prohibited, cite the paper.
No registration required.

Files:
  FreiHAND_pub_v2.zip       3,881,833,583 bytes  training: 32,560 poses x 4 backgrounds = 130,240 images (224x224)
  FreiHAND_pub_v2_eval.zip    758,382,230 bytes  evaluation: 3,960 images, annotations included

Usage (from ml/):
  uv run python scripts/download_freihand.py              # train + eval, extract, keep zips
  uv run python scripts/download_freihand.py --no-eval
  uv run python scripts/download_freihand.py --delete-archives   # free ~4.6 GB after extracting

After extraction the mesh-only files (training_verts.json, evaluation/verts_offset_map, ...)
are deleted unless --keep-dense is given; final footprint is ~3.4 GB.
"""

from __future__ import annotations

import argparse
import shutil
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from dl_common import RAW_DIR, check_free_space, dir_size, download, human, record_checksum, safe_extract  # noqa: E402

BASE = "https://lmb.informatik.uni-freiburg.de/data/freihand/"
FILES = {
    "train": ("FreiHAND_pub_v2.zip", 3_881_833_583),
    "eval": ("FreiHAND_pub_v2_eval.zip", 758_382_230),
}
# The publisher does not publish checksums; these were recorded on our first download
# (2026-12-15) so later re-downloads can be checked against them.
SHA256 = {
    "FreiHAND_pub_v2.zip": "0e1ce30e75d12d0874b0d39a93dee0dad8cd0121ebabf72d3c9745b0f68dca96",
    "FreiHAND_pub_v2_eval.zip": "7f1968695971479149e28c0fe9495fabee930c48d171cfba739cfd7eeca35712",
}


# Files that only matter for 3D mesh/shape work. Deleting them saves ~6.3 GB:
#   evaluation/verts_offset_map  4.5 GB   training_verts.json  1.6 GB   evaluation_verts.json  195 MB
DENSE = ["evaluation/verts_offset_map", "training_verts.json", "evaluation_verts.json"]


def prune_dense(root: Path) -> None:
    for rel in DENSE:
        p = root / rel
        if p.is_dir():
            shutil.rmtree(p)
            print(f"  pruned {rel}/ (use --keep-dense to keep)")
        elif p.is_file():
            p.unlink()
            print(f"  pruned {rel} (use --keep-dense to keep)")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", type=Path, default=RAW_DIR / "freihand")
    ap.add_argument("--no-eval", action="store_true", help="skip the 724 MB evaluation split")
    ap.add_argument("--no-extract", action="store_true")
    ap.add_argument("--delete-archives", action="store_true", help="delete zips after successful extraction")
    ap.add_argument("--keep-dense", action="store_true",
                    help="keep mesh/dense files that 2D keypoint training does not need "
                         "(by default they are deleted to save ~6.3 GB)")
    args = ap.parse_args()

    wanted = ["train"] + ([] if args.no_eval else ["eval"])
    total = sum(FILES[k][1] for k in wanted)
    print(f"FreiHAND v2: {len(wanted)} archive(s), {human(total)} download, roughly as much again once extracted")
    print("License: research only, NO commercial use (see data/README.md)\n")
    check_free_space(args.out, total * (1 if args.no_extract else 2))

    for key in wanted:
        name, size = FILES[key]
        print(f"[{key}]")
        if (args.out / f".extracted_{name}").exists() and not (args.out / name).exists():
            print(f"  {name} already extracted (archive deleted), skipping")
            continue
        archive = download(BASE + name, args.out / name, expected_size=size)
        record_checksum(archive, SHA256.get(name))
        if not args.no_extract:
            safe_extract(archive, args.out)
            if args.delete_archives:
                archive.unlink()
                print(f"  deleted {archive.name}")

    if not args.keep_dense:
        prune_dense(args.out)

    print(f"\n{args.out}: {human(dir_size(args.out))} on disk")
    for split in ("training", "evaluation"):
        rgb = args.out / split / "rgb"
        if rgb.is_dir():
            print(f"  {split}/rgb: {sum(1 for _ in rgb.iterdir())} images")


if __name__ == "__main__":
    main()
