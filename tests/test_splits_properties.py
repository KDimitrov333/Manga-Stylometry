"""Deterministic stdlib property-based fuzz and contract tests for src/splits.py."""

from __future__ import annotations

import json
import os
import random
import sys
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace

_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
_SRC = os.path.join(_ROOT, "src")
if _SRC not in sys.path:
    sys.path.insert(0, _SRC)

import splits
from splits import (
    build_chapter_splits,
    build_cross_series_splits,
    collect_series_indices,
    get_chapter_key,
    get_page_key,
    load_splits,
    parse_patch_identity,
    save_splits,
)

_NUM_FUZZ_TRIALS = 200


def _randomize_case(rng: random.Random, text: str) -> str:
    mode = rng.randrange(4)
    if mode == 0:
        return text.lower()
    if mode == 1:
        return text.upper()
    if mode == 2:
        return text.title()
    return "".join(ch.upper() if rng.random() < 0.5 else ch.lower() for ch in text)


def _generate_random_dataset(rng: random.Random) -> tuple[SimpleNamespace, dict[str, list[str]]]:
    """Build a randomized multi-artist / multi-series / multi-chapter patch dataset."""
    num_artists = rng.randint(1, 5)
    class_to_idx: dict[str, int] = {}
    artist_series: dict[str, list[str]] = {}
    samples: list[tuple[str, int]] = []

    for label in range(num_artists):
        artist_name = f"Artist_{label}"
        class_to_idx[artist_name] = label
        num_series = rng.randint(1, 4)
        series_list: list[str] = []
        for s_idx in range(num_series):
            # Include underscores and mixed case to stress parser and case-insensitive filters.
            series_name = f"Art{label}_Series_{s_idx}" if rng.random() < 0.5 else f"Series{label}X{s_idx}"
            series_list.append(series_name)
            num_chapters = rng.randint(1, 12)
            for ch_idx in range(num_chapters):
                num_pages = rng.randint(1, 3)
                for p_idx in range(num_pages):
                    num_patches = rng.randint(1, 2)
                    for patch_idx in range(num_patches):
                        row = patch_idx // 2
                        col = patch_idx % 2
                        fp = f"data/{artist_name}/{series_name}_ch{ch_idx:03d}_p{p_idx:03d}_r{row:02d}_c{col:02d}.png"
                        samples.append((fp, label))
        artist_series[artist_name] = series_list

    rng.shuffle(samples)
    return SimpleNamespace(samples=samples, class_to_idx=class_to_idx), artist_series


class TestSplitsProperties(unittest.TestCase):
    def _assert_partition_and_chapter_invariants(
        self,
        dataset: SimpleNamespace,
        result: dict[str, list[int]],
        exclude_series: set[str],
        context: str,
    ) -> None:
        self.assertEqual(set(result.keys()), {"train", "val", "test"}, msg=context)

        train_list = result["train"]
        val_list = result["val"]
        test_list = result["test"]

        train_set = set(train_list)
        val_set = set(val_list)
        test_set = set(test_list)

        # (a) No duplicate indices within a split and pairwise disjoint across splits.
        self.assertEqual(len(train_set), len(train_list), msg=f"dup train: {context}")
        self.assertEqual(len(val_set), len(val_list), msg=f"dup val: {context}")
        self.assertEqual(len(test_set), len(test_list), msg=f"dup test: {context}")
        self.assertTrue(train_set.isdisjoint(val_set), msg=f"train&val: {context}")
        self.assertTrue(train_set.isdisjoint(test_set), msg=f"train&test: {context}")
        self.assertTrue(val_set.isdisjoint(test_set), msg=f"val&test: {context}")

        # (b) & (e) Exact partition coverage of non-excluded samples (case-insensitive).
        excluded_lower = {s.lower() for s in exclude_series}
        expected_included = set()
        expected_excluded = set()
        for idx, (fp, _label) in enumerate(dataset.samples):
            series, _ch, _pg = parse_patch_identity(fp)
            if series.lower() in excluded_lower:
                expected_excluded.add(idx)
            else:
                expected_included.add(idx)

        union = train_set | val_set | test_set
        self.assertEqual(union, expected_included, msg=f"coverage mismatch: {context}")
        self.assertTrue(union.isdisjoint(expected_excluded), msg=f"excluded leaked: {context}")

        # (c) Zero per-artist chapter overlap across splits.
        chapters_by_split: dict[str, set[tuple[int, str]]] = {}
        for split_name, idxs in result.items():
            chapters_by_split[split_name] = {
                (dataset.samples[i][1], get_chapter_key(dataset.samples[i][0]))
                for i in idxs
            }
        self.assertTrue(
            chapters_by_split["train"].isdisjoint(chapters_by_split["val"]),
            msg=f"chapter leak train/val: {context}",
        )
        self.assertTrue(
            chapters_by_split["train"].isdisjoint(chapters_by_split["test"]),
            msg=f"chapter leak train/test: {context}",
        )
        self.assertTrue(
            chapters_by_split["val"].isdisjoint(chapters_by_split["test"]),
            msg=f"chapter leak val/test: {context}",
        )

    def test_dead_helper_removed(self) -> None:
        self.assertFalse(hasattr(splits, "_sample_class_map"))

    def test_baseline_split_outputs_preserved(self) -> None:
        samples = [
            ("data/A/S1_1_001_r00_c00.png", 0),
            ("data/A/S1_2_001_r00_c00.png", 0),
            ("data/A/S1_3_001_r00_c00.png", 0),
            ("data/A/S2_1_001_r00_c00.png", 0),
            ("data/A/Duranki_1_001_r00_c00.png", 0),
            ("data/B/B1_1_001_r00_c00.png", 1),
            ("data/B/B1_2_001_r00_c00.png", 1),
            ("data/B/B2_1_001_r00_c00.png", 1),
        ]
        ds = SimpleNamespace(samples=samples, class_to_idx={"A": 0, "B": 1})
        self.assertEqual(
            build_chapter_splits(ds, seed=42, exclude_series={"Duranki"}),
            {"train": [2, 1, 6], "val": [3, 7], "test": [0, 5]},
        )
        self.assertEqual(
            build_cross_series_splits(
                ds, holdout_map={"A": ["S2"], "B": ["B2"]}, seed=42, exclude_series={"Duranki"}
            ),
            {"train": [1, 0, 6], "val": [2, 5], "test": [3, 7]},
        )

    def test_fuzz_chapter_splits_invariants_and_determinism(self) -> None:
        master = random.Random(20260401)
        for trial in range(_NUM_FUZZ_TRIALS):
            ds, artist_series = _generate_random_dataset(master)
            all_series = [s for slist in artist_series.values() for s in slist]
            num_excl = master.randint(0, min(2, len(all_series)))
            exclude_raw = master.sample(all_series, k=num_excl)
            exclude_series = {_randomize_case(master, s) for s in exclude_raw}
            seed = master.randint(0, 100_000)

            res1 = build_chapter_splits(ds, seed=seed, exclude_series=exclude_series)
            res2 = build_chapter_splits(ds, seed=seed, exclude_series=exclude_series)

            ctx = f"chapter trial={trial} seed={seed} exclude={exclude_series}"
            # (f) Identical splits for identical seeds.
            self.assertEqual(res1, res2, msg=f"non-deterministic: {ctx}")
            self._assert_partition_and_chapter_invariants(ds, res1, exclude_series, ctx)

    def test_fuzz_cross_series_splits_invariants_and_determinism(self) -> None:
        master = random.Random(20260402)
        for trial in range(_NUM_FUZZ_TRIALS):
            ds, artist_series = _generate_random_dataset(master)
            all_series = [s for slist in artist_series.values() for s in slist]
            num_excl = master.randint(0, min(2, len(all_series)))
            exclude_series = {_randomize_case(master, s) for s in master.sample(all_series, k=num_excl)}
            excluded_lower = {s.lower() for s in exclude_series}

            holdout_map: dict[str, list[str]] = {}
            holdout_lower_by_label: dict[int, set[str]] = {}
            for artist, slist in artist_series.items():
                k = master.randint(0, len(slist))
                chosen = master.sample(slist, k=k)
                holdout_map[artist] = [_randomize_case(master, s) for s in chosen]
                holdout_lower_by_label[ds.class_to_idx[artist]] = {s.lower() for s in chosen}

            seed = master.randint(0, 100_000)
            res1 = build_cross_series_splits(
                ds, holdout_map=holdout_map, seed=seed, exclude_series=exclude_series
            )
            res2 = build_cross_series_splits(
                ds, holdout_map=holdout_map, seed=seed, exclude_series=exclude_series
            )

            ctx = f"cross_series trial={trial} seed={seed} exclude={exclude_series} holdout={holdout_map}"
            # (f) Determinism.
            self.assertEqual(res1, res2, msg=f"non-deterministic: {ctx}")
            self._assert_partition_and_chapter_invariants(ds, res1, exclude_series, ctx)

            # (d) Zero cross-series overlap between train/val and test per artist,
            # and test holds exactly the non-excluded holdout indices.
            expected_test = set()
            for idx, (fp, label) in enumerate(ds.samples):
                series, _ch, _pg = parse_patch_identity(fp)
                s_low = series.lower()
                if s_low in excluded_lower:
                    continue
                if s_low in holdout_lower_by_label[label]:
                    expected_test.add(idx)

            self.assertEqual(set(res1["test"]), expected_test, msg=f"test set mismatch: {ctx}")

            train_val_series = {
                (ds.samples[i][1], parse_patch_identity(ds.samples[i][0])[0].lower())
                for i in res1["train"] + res1["val"]
            }
            test_series = {
                (ds.samples[i][1], parse_patch_identity(ds.samples[i][0])[0].lower())
                for i in res1["test"]
            }
            self.assertTrue(
                train_val_series.isdisjoint(test_series),
                msg=f"series overlap between train/val and test: {ctx}",
            )

    def test_cross_series_raises_clear_error_for_unknown_label(self) -> None:
        ds = SimpleNamespace(
            samples=[
                ("data/A/S1_1_001_r00_c00.png", 0),
                ("data/Ghost/G1_1_001_r00_c00.png", 99),
            ],
            class_to_idx={"A": 0},
        )
        with self.assertRaises(KeyError) as ctx:
            build_cross_series_splits(ds, holdout_map={"A": ["S1"]}, seed=7)
        msg = str(ctx.exception)
        self.assertIn("99", msg)
        self.assertIn("class_to_idx", msg)

    def test_save_and_load_splits_roundtrip(self) -> None:
        payload = {"train": [0, 3, 5], "val": [1, 4], "test": [2]}
        with tempfile.TemporaryDirectory() as td:
            nested = os.path.join(td, "sub", "splits.json")
            save_splits(payload, nested, meta={"seed": 42, "mode": "chapter"})
            loaded = load_splits(nested)
            self.assertEqual(loaded, payload)

            bare_dir = os.path.join(td, "bare")
            os.makedirs(bare_dir)
            prev = os.getcwd()
            try:
                os.chdir(bare_dir)
                save_splits(payload, "splits.json")
                self.assertEqual(load_splits("splits.json"), payload)
            finally:
                os.chdir(prev)

            empty = {"train": [], "val": [], "test": []}
            empty_path = os.path.join(td, "empty.json")
            save_splits(empty, empty_path)
            self.assertEqual(load_splits(empty_path), empty)

    def test_load_splits_rejects_malformed_json_and_schema(self) -> None:
        invalid_payloads: list[tuple[str, str]] = [
            ("syntax_error", "{not valid json"),
            ("list_root", json.dumps([1, 2, 3])),
            ("string_root", json.dumps("train")),
            ("int_root", json.dumps(42)),
            ("null_root", json.dumps(None)),
            ("missing_train", json.dumps({"val": [1], "test": [2]})),
            ("missing_val", json.dumps({"train": [0], "test": [2]})),
            ("missing_test", json.dumps({"train": [0], "val": [1]})),
            ("non_list_train", json.dumps({"train": "0,1", "val": [], "test": []})),
            ("dict_val", json.dumps({"train": [], "val": {"a": 1}, "test": []})),
            ("null_test", json.dumps({"train": [], "val": [], "test": None})),
            ("bool_in_train", json.dumps({"train": [True], "val": [], "test": []})),
            ("false_in_val", json.dumps({"train": [], "val": [0, False], "test": []})),
            ("float_in_test", json.dumps({"train": [], "val": [], "test": [1.0]})),
            ("str_in_train", json.dumps({"train": ["0"], "val": [], "test": []})),
            ("none_in_val", json.dumps({"train": [], "val": [None], "test": []})),
            ("nested_list_in_test", json.dumps({"train": [], "val": [], "test": [[0]]})),
        ]
        with tempfile.TemporaryDirectory() as td:
            for name, content in invalid_payloads:
                with self.subTest(case=name):
                    bad_path = Path(td) / f"{name}.json"
                    bad_path.write_text(content)
                    with self.assertRaises(ValueError):
                        load_splits(str(bad_path))

    def test_parse_patch_identity_page_key_and_collect_edge_cases(self) -> None:
        # Series with multiple underscores preserves entire prefix.
        fp_underscores = "data/Kentaro_Miura/Young_Animal_Berserk_ch012_p004_r01_c02.png"
        self.assertEqual(
            parse_patch_identity(fp_underscores),
            ("Young_Animal_Berserk", "ch012", "p004"),
        )
        self.assertEqual(get_chapter_key(fp_underscores), "Young_Animal_Berserk_ch012")
        self.assertEqual(
            get_page_key(fp_underscores),
            "Kentaro_Miura/Young_Animal_Berserk/ch012/p004",
        )

        # Short stems (< 4 underscores) fall back cleanly.
        self.assertEqual(parse_patch_identity("data/Artist/short_stem.png"), ("short", "0", "short_stem"))
        self.assertEqual(parse_patch_identity("data/Artist/a_b_c_d.png"), ("a", "0", "a_b_c_d"))
        self.assertEqual(parse_patch_identity("data/Artist/plain.png"), ("plain", "0", "plain"))
        self.assertEqual(get_page_key("plain.png"), "/plain/0/plain")
        self.assertEqual(get_page_key("data/Artist/short_stem.png"), "Artist/short/0/short_stem")

        # collect_series_indices: missing artist, case-insensitive match, underscores, absent series.
        ds = SimpleNamespace(
            samples=[
                ("data/Kentaro_Miura/Duranki_1_001_r00_c00.png", 0),
                ("data/Kentaro_Miura/my_solo_work_2_003_r00_c01.png", 0),
                ("data/Other_Artist/Duranki_1_001_r00_c00.png", 1),
            ],
            class_to_idx={"Kentaro_Miura": 0, "Other_Artist": 1},
        )
        self.assertEqual(collect_series_indices(ds, "Missing_Artist", "Duranki"), [])
        self.assertEqual(collect_series_indices(ds, "Kentaro_Miura", "duranki"), [0])
        self.assertEqual(collect_series_indices(ds, "Kentaro_Miura", "MY_SOLO_WORK"), [1])
        self.assertEqual(collect_series_indices(ds, "Other_Artist", "DURANKI"), [2])
        self.assertEqual(collect_series_indices(ds, "Kentaro_Miura", "Berserk"), [])


if __name__ == "__main__":
    unittest.main()
