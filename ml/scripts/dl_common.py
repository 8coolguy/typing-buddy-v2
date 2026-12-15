"""Shared helpers for the dataset download scripts.

Everything downloaded is treated as untrusted data:
  * we never execute anything that ships inside an archive,
  * archives are extracted with path-traversal / symlink checks,
  * Python that reads the data should be started with `python -I` or via
    `uv run python scripts/<name>.py` (scripts live in ml/scripts, never in data/).
"""

from __future__ import annotations

import hashlib
import os
import shutil
import sys
import tarfile
import time
import zipfile
from pathlib import Path

import requests
from tqdm import tqdm

ML_ROOT = Path(__file__).resolve().parents[1]
RAW_DIR = ML_ROOT / "data" / "raw"
PROCESSED_DIR = ML_ROOT / "data" / "processed"

CHUNK = 1 << 20  # 1 MiB
USER_AGENT = "typing-buddy-ml-dataset-fetcher/0.1"


def human(n: float) -> str:
    for unit in ("B", "KB", "MB", "GB", "TB"):
        if abs(n) < 1024 or unit == "TB":
            return f"{n:.2f} {unit}"
        n /= 1024
    return f"{n:.2f} TB"


def remote_size(url: str) -> int | None:
    try:
        r = requests.head(url, allow_redirects=True, timeout=30, headers={"User-Agent": USER_AGENT})
        if r.ok and "content-length" in r.headers:
            return int(r.headers["content-length"])
    except requests.RequestException as e:
        print(f"  HEAD failed: {e}")
    return None


def download(url: str, dest: Path, expected_size: int | None = None, retries: int = 10) -> Path:
    """Download `url` to `dest` with resume (HTTP Range) and retries.

    The file is written to `<dest>.part` and renamed once complete, so a half
    downloaded archive is never mistaken for a finished one.
    """
    dest.parent.mkdir(parents=True, exist_ok=True)
    size = remote_size(url) or expected_size
    if expected_size and size and size != expected_size:
        print(f"  WARNING: server reports {size} bytes, expected {expected_size}")
    print(f"  {url}\n  -> {dest}  (remote size: {human(size) if size else 'unknown'})")

    if dest.exists():
        if size is None or dest.stat().st_size == size:
            print("  already downloaded, skipping")
            return dest
        print("  existing file has wrong size, re-downloading")
        dest.unlink()

    part = dest.with_name(dest.name + ".part")
    for attempt in range(1, retries + 1):
        have = part.stat().st_size if part.exists() else 0
        if size is not None and have == size:
            break
        headers = {"User-Agent": USER_AGENT}
        if have:
            headers["Range"] = f"bytes={have}-"
        try:
            with requests.get(url, headers=headers, stream=True, timeout=60) as r:
                if have and r.status_code != 206:
                    print("  server ignored Range request, restarting from 0")
                    have = 0
                    part.unlink(missing_ok=True)
                r.raise_for_status()
                mode = "ab" if have else "wb"
                with open(part, mode) as f, tqdm(
                    total=size, initial=have, unit="B", unit_scale=True, unit_divisor=1024,
                    desc=dest.name, leave=False, disable=None,
                ) as bar:
                    for chunk in r.iter_content(CHUNK):
                        f.write(chunk)
                        bar.update(len(chunk))
            if size is None:
                break
        except (requests.RequestException, OSError) as e:
            print(f"  attempt {attempt}/{retries} interrupted: {e}")
            time.sleep(min(30, 2 * attempt))
    else:
        raise RuntimeError(f"download failed after {retries} attempts: {url}")

    got = part.stat().st_size
    if size is not None and got != size:
        raise RuntimeError(f"size mismatch for {dest.name}: got {got}, expected {size}")
    part.rename(dest)
    print(f"  done: {human(got)}")
    return dest


def sha256sum(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f, tqdm(total=path.stat().st_size, unit="B", unit_scale=True,
                                     desc=f"sha256 {path.name}", leave=False, disable=None) as bar:
        for chunk in iter(lambda: f.read(CHUNK * 8), b""):
            h.update(chunk)
            bar.update(len(chunk))
    return h.hexdigest()


def record_checksum(path: Path, expected_sha256: str | None = None) -> str:
    """Compute sha256, compare with a known value if we have one, and append to SHA256SUMS."""
    digest = sha256sum(path)
    print(f"  sha256 {digest}  {path.name}")
    if expected_sha256:
        if digest != expected_sha256:
            raise RuntimeError(f"checksum mismatch for {path.name}: expected {expected_sha256}")
        print("  checksum OK (matches pinned value)")
    else:
        print("  (publisher provides no checksum; recorded locally for reproducibility)")
    sums = path.parent / "SHA256SUMS"
    lines = sums.read_text().splitlines() if sums.exists() else []
    lines = [l for l in lines if not l.endswith(f"  {path.name}")] + [f"{digest}  {path.name}"]
    sums.write_text("\n".join(lines) + "\n")
    return digest


def _safe_target(root: Path, name: str) -> Path:
    target = (root / name).resolve()
    if not str(target).startswith(str(root.resolve()) + os.sep) and target != root.resolve():
        raise RuntimeError(f"refusing to extract outside target dir: {name!r}")
    return target


def safe_extract(archive: Path, out_dir: Path) -> None:
    """Extract zip/tar without following symlinks or writing outside `out_dir`.

    Nothing extracted is executed; executable bits are not preserved.
    """
    out_dir.mkdir(parents=True, exist_ok=True)
    marker = out_dir / f".extracted_{archive.name}"
    if marker.exists():
        print(f"  {archive.name} already extracted into {out_dir}")
        return
    print(f"  extracting {archive.name} -> {out_dir}")
    if zipfile.is_zipfile(archive):
        with zipfile.ZipFile(archive) as zf:
            for info in tqdm(zf.infolist(), desc="unzip", leave=False, disable=None):
                # Unix symlinks in zips have mode 0o120000 in the high bits.
                if (info.external_attr >> 16) & 0o170000 == 0o120000:
                    print(f"  skipping symlink {info.filename}")
                    continue
                target = _safe_target(out_dir, info.filename)
                if info.is_dir():
                    target.mkdir(parents=True, exist_ok=True)
                    continue
                target.parent.mkdir(parents=True, exist_ok=True)
                with zf.open(info) as src, open(target, "wb") as dst:
                    shutil.copyfileobj(src, dst, CHUNK)
    elif tarfile.is_tarfile(archive):
        with tarfile.open(archive) as tf:
            for m in tqdm(tf.getmembers(), desc="untar", leave=False, disable=None):
                if not (m.isfile() or m.isdir()):
                    print(f"  skipping non-regular member {m.name}")
                    continue
                target = _safe_target(out_dir, m.name)
                if m.isdir():
                    target.mkdir(parents=True, exist_ok=True)
                    continue
                target.parent.mkdir(parents=True, exist_ok=True)
                src = tf.extractfile(m)
                assert src is not None
                with src, open(target, "wb") as dst:
                    shutil.copyfileobj(src, dst, CHUNK)
    else:
        raise RuntimeError(f"unknown archive type: {archive}")
    marker.write_text("ok\n")


def dir_size(path: Path) -> int:
    return sum(p.stat().st_size for p in path.rglob("*") if p.is_file())


def check_free_space(path: Path, need_bytes: int) -> None:
    path.mkdir(parents=True, exist_ok=True)
    free = shutil.disk_usage(path).free
    if free < need_bytes * 1.1:
        sys.exit(f"Not enough disk space: need ~{human(need_bytes)}, have {human(free)}")
