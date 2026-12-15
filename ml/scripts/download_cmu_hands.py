"""Download the CMU Panoptic "Hand Database" (Simon et al., CVPR 2017) into data/raw/cmu_hands/.

Page:    http://domedb.perception.cs.cmu.edu/handdb.html
License: CMU Panoptic Studio data is "shared only for research purposes, and this cannot
         be used for any commercial purposes. The dataset or its modified version cannot be
         redistributed without permission." No registration required.

Parts (2D, 21 keypoints per hand in OpenPose order == our order, per-image JSON):
  manual    hand_labels.zip           589,711,996 B  real photos (MPII + NZSL), 1,912 train / 846 test hands
  synth     hand_labels_synth.zip     662,173,673 B  synthetic, 14,261 hands
  panoptic  hand143_panopticdb.tar  7,684,853,760 B  Panoptic Studio multiview-bootstrapped, 14,817 hands

Usage (from ml/):
  uv run python scripts/download_cmu_hands.py                  # manual only (default, small)
  uv run python scripts/download_cmu_hands.py --parts manual synth
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from dl_common import RAW_DIR, check_free_space, dir_size, download, human, record_checksum, safe_extract  # noqa: E402

BASE = "http://domedb.perception.cs.cmu.edu/panopticDB/hands/"
PARTS = {
    "manual": ("hand_labels.zip", 589_711_996),
    "synth": ("hand_labels_synth.zip", 662_173_673),
    "panoptic": ("hand143_panopticdb.tar", 7_684_853_760),
}
# No published checksums; recorded on our first download (2026-12-15).
SHA256 = {"hand_labels.zip": "b612106fbffe568bdd39763fc04214f580a62e0c199d35759709710dc207d180"}


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", type=Path, default=RAW_DIR / "cmu_hands")
    ap.add_argument("--parts", nargs="+", choices=list(PARTS), default=["manual"])
    ap.add_argument("--no-extract", action="store_true")
    ap.add_argument("--delete-archives", action="store_true")
    args = ap.parse_args()

    total = sum(PARTS[p][1] for p in args.parts)
    print(f"CMU hand DB: {args.parts}, {human(total)} download")
    print("License: research only, NO commercial use, NO redistribution (see data/README.md)\n")
    check_free_space(args.out, total * (1 if args.no_extract else 2))
    for p in args.parts:
        name, size = PARTS[p]
        print(f"[{p}]")
        if (args.out / f".extracted_{name}").exists() and not (args.out / name).exists():
            print(f"  {name} already extracted (archive deleted), skipping")
            continue
        archive = download(BASE + name, args.out / name, expected_size=size)
        record_checksum(archive, SHA256.get(name))
        if not args.no_extract:
            safe_extract(archive, args.out)
            if args.delete_archives:
                archive.unlink()
    print(f"\n{args.out}: {human(dir_size(args.out))} on disk")


if __name__ == "__main__":
    main()
