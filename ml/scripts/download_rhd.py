"""Download RHD, the Rendered Handpose Dataset (Zimmermann & Brox, ICCV 2017), into data/raw/rhd/.

Page:    https://lmb.informatik.uni-freiburg.de/resources/datasets/RenderedHandposeDataset.en.html
License: research only, no warranty, commercial use prohibited, cite the paper. No registration.

  RHD_v1-1.zip  7,080,690,299 B  synthetic, 41,258 train + 2,728 test, 320x320,
                21 kp per hand x 2 hands (uv + xyz + visibility + K)

NOTE: 7.1 GB zipped (~2x that during extraction) -- not part of the starter set.

Usage (from ml/):
  uv run python scripts/download_rhd.py [--delete-archives]
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from dl_common import RAW_DIR, check_free_space, dir_size, download, human, record_checksum, safe_extract  # noqa: E402

URL = "https://lmb.informatik.uni-freiburg.de/data/RenderedHandpose/RHD_v1-1.zip"
SIZE = 7_080_690_299


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", type=Path, default=RAW_DIR / "rhd")
    ap.add_argument("--no-extract", action="store_true")
    ap.add_argument("--delete-archives", action="store_true")
    args = ap.parse_args()
    print(f"RHD v1.1: {human(SIZE)} download. License: research only, NO commercial use\n")
    check_free_space(args.out, SIZE * (1 if args.no_extract else 2))
    archive = download(URL, args.out / "RHD_v1-1.zip", expected_size=SIZE)
    record_checksum(archive)
    if not args.no_extract:
        safe_extract(archive, args.out)
        if args.delete_archives:
            archive.unlink()
    print(f"\n{args.out}: {human(dir_size(args.out))} on disk")


if __name__ == "__main__":
    main()
