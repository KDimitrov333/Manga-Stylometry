"""Leakage-free chapter-level and cross-series dataset splitting utilities."""

from __future__ import annotations

import json
import os
import random
from collections import defaultdict
from pathlib import Path


def parse_patch_identity(filepath: str) -> tuple[str, str, str]:
    """Extract (series, chapter, page) from `{series}_{chapter}_{page}_r{row}_c{col}.png`."""
    stem = Path(filepath).stem
    parts = stem.rsplit("_", 4)
    if len(parts) == 5:
        return parts[0], parts[1], parts[2]
    fallback = stem.rsplit("_", 3)[0]
    return fallback, "0", stem


def get_chapter_key(filepath: str) -> str:
    series, chapter, _ = parse_patch_identity(filepath)
    return f"{series}_{chapter}"


def get_page_key(filepath: str) -> str:
    artist = Path(filepath).parent.name
    series, chapter, page = parse_patch_identity(filepath)
    return f"{artist}/{series}/{chapter}/{page}"


def build_chapter_splits(
    dataset,
    seed: int = 42,
    exclude_series: set[str] | None = None,
) -> dict[str, list[int]]:
    """80/10/10 chapter-grouped split per artist with zero chapter leakage."""
    rng = random.Random(seed)
    excluded = {s.lower() for s in (exclude_series or set())}
    grouped: dict[int, dict[str, list[int]]] = defaultdict(lambda: defaultdict(list))

    for idx, (filepath, label) in enumerate(dataset.samples):
        series, chapter, _ = parse_patch_identity(filepath)
        if series.lower() in excluded:
            continue
        grouped[label][f"{series}_{chapter}"].append(idx)

    train_idx, val_idx, test_idx = [], [], []
    for label in sorted(grouped):
        chapters = list(grouped[label].keys())
        rng.shuffle(chapters)
        n = len(chapters)
        if n == 1:
            t_end, v_end = 1, 1
        elif n == 2:
            t_end, v_end = 1, 2
        else:
            t_end = max(1, min(n - 2, int(n * 0.8)))
            v_end = max(t_end + 1, min(n - 1, int(n * 0.9)))
        for ch in chapters[:t_end]:
            train_idx.extend(grouped[label][ch])
        for ch in chapters[t_end:v_end]:
            val_idx.extend(grouped[label][ch])
        for ch in chapters[v_end:]:
            test_idx.extend(grouped[label][ch])

    return {"train": train_idx, "val": val_idx, "test": test_idx}


def build_cross_series_splits(
    dataset,
    holdout_map: dict[str, list[str]],
    seed: int = 42,
    exclude_series: set[str] | None = None,
) -> dict[str, list[int]]:
    """Hold out >= 1 entire unseen solo series per artist strictly for test evaluation.

    Remaining series are split 90/10 by chapter for train/val. Zero series overlap.
    """
    rng = random.Random(seed)
    excluded = {s.lower() for s in (exclude_series or set())}
    idx_to_class = {v: k for k, v in dataset.class_to_idx.items()}

    train_val_chapters: dict[int, dict[str, list[int]]] = defaultdict(lambda: defaultdict(list))
    test_idx: list[int] = []

    for idx, (filepath, label) in enumerate(dataset.samples):
        if label not in idx_to_class:
            raise KeyError(
                f"Sample index {idx} ({filepath!r}) has label {label!r} absent from class_to_idx."
            )
        artist_name = idx_to_class[label]
        series, chapter, _ = parse_patch_identity(filepath)
        if series.lower() in excluded:
            continue
        holdouts = {s.lower() for s in holdout_map.get(artist_name, [])}
        if series.lower() in holdouts:
            test_idx.append(idx)
        else:
            train_val_chapters[label][f"{series}_{chapter}"].append(idx)

    train_idx: list[int] = []
    val_idx: list[int] = []
    for label in sorted(train_val_chapters):
        chapters = list(train_val_chapters[label].keys())
        rng.shuffle(chapters)
        n = len(chapters)
        t_end = n if n <= 1 else max(1, min(n - 1, int(n * 0.9)))
        for ch in chapters[:t_end]:
            train_idx.extend(train_val_chapters[label][ch])
        for ch in chapters[t_end:]:
            val_idx.extend(train_val_chapters[label][ch])

    return {"train": train_idx, "val": val_idx, "test": test_idx}


def collect_series_indices(dataset, artist_name: str, series_name: str) -> list[int]:
    """Return all patch indices matching (artist_name, series_name) for targeted probes (e.g. Duranki)."""
    target_label = dataset.class_to_idx.get(artist_name)
    if target_label is None:
        return []
    out = []
    needle = series_name.lower()
    for idx, (filepath, label) in enumerate(dataset.samples):
        if label != target_label:
            continue
        series, _, _ = parse_patch_identity(filepath)
        if series.lower() == needle:
            out.append(idx)
    return out


def save_splits(splits: dict[str, list[int]], path: str, meta: dict | None = None) -> None:
    parent = os.path.dirname(path)
    if parent:
        os.makedirs(parent, exist_ok=True)
    payload = {**(meta or {}), **splits}
    with open(path, "w") as f:
        json.dump(payload, f)


def load_splits(path: str) -> dict[str, list[int]]:
    with open(path) as f:
        data = json.load(f)
    if not isinstance(data, dict):
        raise ValueError(f"Expected split file {path!r} to contain a JSON object, got {type(data).__name__}.")
    splits: dict[str, list[int]] = {}
    for key in ("train", "val", "test"):
        if key not in data:
            raise ValueError(f"Split file {path!r} is missing required key {key!r}.")
        indices = data[key]
        if not isinstance(indices, list) or not all(
            isinstance(i, int) and not isinstance(i, bool) for i in indices
        ):
            raise ValueError(f"Split {key!r} in {path!r} must be a list of integers.")
        splits[key] = indices
    return splits
