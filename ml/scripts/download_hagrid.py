"""Download HaGRID v2 hand landmarks (+ optionally some image subsets) into data/raw/hagrid/.

Repo:    https://github.com/hukenovs/hagrid
License: "a variant of CC BY-SA 4.0" (license/en_us.pdf in the repo): attribution + share-alike,
         NO non-commercial clause. Landmarks are MediaPipe pseudo-labels, not human annotations.
         No registration required.

  annotations.zip   719,041,314 B   boxes + 21 MediaPipe landmarks (normalized [0,1]) for all 1.09M images
  <class>.zip       per-gesture FullHD image archives (e.g. no_gesture.zip = 517,860,551 B)
  hagridv2_512.zip  128 GB  all images, min side 512 px  (NOT downloaded by this script)

Usage (from ml/):
  uv run python scripts/download_hagrid.py                         # annotations only
  uv run python scripts/download_hagrid.py --classes no_gesture    # + one image subset
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from dl_common import RAW_DIR, dir_size, download, human, record_checksum, safe_extract  # noqa: E402

BASE = "https://rndml-team-cv.obs.ru-moscow-1.hc.sbercloud.ru/datasets/hagrid_v2/"
ANNOTATIONS = ("annotations_with_landmarks/annotations.zip", 719_041_314)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", type=Path, default=RAW_DIR / "hagrid")
    ap.add_argument("--classes", nargs="*", default=[],
                    help="gesture archives to fetch from hagrid_v2_zip/, e.g. no_gesture palm stop")
    ap.add_argument("--no-extract", action="store_true")
    args = ap.parse_args()

    print("HaGRID v2. License: CC BY-SA 4.0 variant (commercial OK with attribution + share-alike)\n")
    jobs = [(BASE + ANNOTATIONS[0], args.out / "annotations.zip", ANNOTATIONS[1])]
    jobs += [(f"{BASE}hagrid_v2_zip/{c}.zip", args.out / f"{c}.zip", None) for c in args.classes]
    for url, dest, size in jobs:
        archive = download(url, dest, expected_size=size)
        record_checksum(archive)
        if not args.no_extract:
            safe_extract(archive, args.out / dest.stem)
    print(f"\n{args.out}: {human(dir_size(args.out))} on disk")


if __name__ == "__main__":
    main()
