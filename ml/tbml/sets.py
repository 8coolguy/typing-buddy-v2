"""Named dataset splits built from data/processed/*.jsonl."""

from __future__ import annotations

import random

from .data import load_jsonl, split_freihand

_cache: dict[str, list[dict]] = {}


def _load(name: str) -> list[dict]:
    if name not in _cache:
        _cache[name] = load_jsonl(f"data/processed/{name}.jsonl")
    return _cache[name]


def get_split(name: str, limit: int | None = None, seed: int = 0) -> list[dict]:
    """train     FreiHAND train (95% of poses) + CMU manual train
    val       FreiHAND train, held-out 5% of poses (same studio as train)
    test_frei FreiHAND evaluation set (unseen subjects)
    test_cmu  CMU manual test (real, in-the-wild, left and right hands)"""
    if name in ("train", "val"):
        frei_train, frei_val = split_freihand(_load("freihand_train"))
        recs = frei_train + _load("cmu_hands_manual_train") if name == "train" else frei_val
    elif name == "test_frei":
        recs = _load("freihand_val")
    elif name == "test_cmu":
        recs = _load("cmu_hands_manual_test")
    else:
        raise KeyError(name)
    if limit and limit < len(recs):
        recs = random.Random(seed).sample(recs, limit)
    return recs


def get_records(name: str, limit: int | None = None, seed: int = 0, packed_size: int = 256) -> list[dict]:
    """Prefer a packed copy (tbml.pack) of the same split and limit when one exists."""
    from .pack import load_packed, pack_path

    path = pack_path(name, limit, packed_size)
    if path.exists():
        print(f"using packed {path.name}")
        return load_packed(path)
    full = pack_path(name, None, packed_size)
    if full.exists():  # a full pack also serves any smaller limit
        recs = load_packed(full)
        print(f"using packed {full.name}")
        return random.Random(seed).sample(recs, limit) if limit and limit < len(recs) else recs
    return get_split(name, limit, seed)
