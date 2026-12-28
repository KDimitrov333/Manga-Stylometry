import json
import math
import os
import sys
import tempfile
import types
import unittest
from collections import defaultdict
from pathlib import Path
from unittest import mock


def _ensure_ml_stubs():
    """Install minimal stubs only if torch, torchvision, or PIL are unavailable."""
    try:
        import torch  # noqa: F401
        import torchvision  # noqa: F401
        from PIL import ImageFile  # noqa: F401
    except ImportError:
        if sys.modules.get("torch") is None:
            torch_mod = types.ModuleType("torch")
            nn_mod = types.ModuleType("torch.nn")
            nn_mod.__path__ = []
            nn_func_mod = types.ModuleType("torch.nn.functional")
            optim_mod = types.ModuleType("torch.optim")
            utils_mod = types.ModuleType("torch.utils")
            data_mod = types.ModuleType("torch.utils.data")

            class _Module:
                pass

            nn_mod.Module = _Module
            nn_mod.CrossEntropyLoss = lambda *a, **kw: None
            nn_mod.functional = nn_func_mod
            data_mod.DataLoader = object
            data_mod.Subset = object
            data_mod.WeightedRandomSampler = object

            torch_mod.nn = nn_mod
            torch_mod.optim = optim_mod
            torch_mod.utils = utils_mod
            utils_mod.data = data_mod

            sys.modules["torch"] = torch_mod
            sys.modules["torch.nn"] = nn_mod
            sys.modules["torch.nn.functional"] = nn_func_mod
            sys.modules["torch.optim"] = optim_mod
            sys.modules["torch.utils"] = utils_mod
            sys.modules["torch.utils.data"] = data_mod

        if sys.modules.get("torchvision") is None:
            tv_mod = types.ModuleType("torchvision")
            tv_transforms = types.ModuleType("torchvision.transforms")
            tv_models = types.ModuleType("torchvision.models")
            tv_datasets = types.ModuleType("torchvision.datasets")
            tv_mod.transforms = tv_transforms
            tv_mod.models = tv_models
            tv_mod.datasets = tv_datasets
            sys.modules["torchvision"] = tv_mod
            sys.modules["torchvision.transforms"] = tv_transforms
            sys.modules["torchvision.models"] = tv_models
            sys.modules["torchvision.datasets"] = tv_datasets

        if sys.modules.get("PIL") is None:
            pil_mod = types.ModuleType("PIL")
            image_file_mod = types.ModuleType("PIL.ImageFile")
            image_file_mod.LOAD_TRUNCATED_IMAGES = False
            pil_mod.ImageFile = image_file_mod
            sys.modules["PIL"] = pil_mod
            sys.modules["PIL.ImageFile"] = image_file_mod


_REPO_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
_SRC_DIR = os.path.join(_REPO_ROOT, "src")
if _SRC_DIR not in sys.path:
    sys.path.insert(0, _SRC_DIR)

_ensure_ml_stubs()

import train


class _FakeDataset:
    def __init__(self, samples):
        self.samples = samples

    def __len__(self):
        return len(self.samples)


def _make_dataset(chapters_per_class, num_classes=2, pages_per_chapter=2):
    samples = []
    for cls_idx in range(num_classes):
        for ch_idx in range(chapters_per_class):
            for p_idx in range(pages_per_chapter):
                path = (
                    f"/data/artist_{cls_idx}/"
                    f"series_name_ch{ch_idx:03d}_p{p_idx:03d}_r00_c01.png"
                )
                samples.append((path, cls_idx))
    return _FakeDataset(samples)


class TestGetChapterKey(unittest.TestCase):
    def test_extracts_series_and_chapter(self):
        path = "/tmp/data/berserk_ch012_p004_r01_c02.png"
        self.assertEqual(train.get_chapter_key(path), "berserk_ch012")

    def test_preserves_underscores_in_series_prefix(self):
        path = "/tmp/data/one_punch_man_ch007_p010_r00_c00.png"
        self.assertEqual(train.get_chapter_key(path), "one_punch_man_ch007")

    def test_handles_fewer_than_three_underscores(self):
        path = "/tmp/data/single_page.png"
        self.assertEqual(train.get_chapter_key(path), "single")


class TestGenerateSplits(unittest.TestCase):
    def _assert_split_invariants(self, dataset, train_idx, val_idx, test_idx, chapters_per_class):
        train_set = set(train_idx)
        val_set = set(val_idx)
        test_set = set(test_idx)

        # Indices are disjoint across splits and within splits
        self.assertEqual(len(train_set), len(train_idx))
        self.assertEqual(len(val_set), len(val_idx))
        self.assertEqual(len(test_set), len(test_idx))
        self.assertTrue(train_set.isdisjoint(val_set))
        self.assertTrue(train_set.isdisjoint(test_set))
        self.assertTrue(val_set.isdisjoint(test_set))

        # Union equals range(len(dataset))
        self.assertEqual(train_set | val_set | test_set, set(range(len(dataset))))

        # Group chapter keys and per-class counts per split
        split_chapters = {"train": set(), "val": set(), "test": set()}
        class_counts = defaultdict(lambda: {"train": 0, "val": 0, "test": 0})
        for split_name, indices in (("train", train_idx), ("val", val_idx), ("test", test_idx)):
            for i in indices:
                fp, label = dataset.samples[i]
                split_chapters[split_name].add((label, train.get_chapter_key(fp)))
                class_counts[label][split_name] += 1

        # Chapter disjointness across splits
        self.assertTrue(split_chapters["train"].isdisjoint(split_chapters["val"]))
        self.assertTrue(split_chapters["train"].isdisjoint(split_chapters["test"]))
        self.assertTrue(split_chapters["val"].isdisjoint(split_chapters["test"]))

        # Boundary non-emptiness guarantees per class
        for label, counts in class_counts.items():
            if chapters_per_class >= 1:
                self.assertGreater(
                    counts["train"],
                    0,
                    f"Empty train split for class {label} with n={chapters_per_class}",
                )
            if chapters_per_class >= 3:
                self.assertGreater(
                    counts["val"],
                    0,
                    f"Empty val split for class {label} with n={chapters_per_class}",
                )

    def test_split_boundaries_for_various_chapter_counts(self):
        for n in (1, 2, 3, 5, 10):
            with self.subTest(chapters_per_class=n):
                dataset = _make_dataset(chapters_per_class=n, num_classes=2, pages_per_chapter=2)
                with tempfile.TemporaryDirectory() as tmpdir:
                    splits_path = os.path.join(tmpdir, "nested", "splits.json")
                    train_idx, val_idx, test_idx = train.generate_splits(
                        dataset, splits_path, seed=42
                    )
                    self._assert_split_invariants(dataset, train_idx, val_idx, test_idx, n)

                    with open(splits_path) as f:
                        saved = json.load(f)
                    self.assertEqual(saved["seed"], 42)
                    self.assertEqual(saved["train"], train_idx)
                    self.assertEqual(saved["val"], val_idx)
                    self.assertEqual(saved["test"], test_idx)

    def test_deterministic_splits_for_same_seed(self):
        dataset = _make_dataset(chapters_per_class=10, num_classes=2, pages_per_chapter=2)
        with tempfile.TemporaryDirectory() as tmpdir:
            p1 = os.path.join(tmpdir, "s1.json")
            p2 = os.path.join(tmpdir, "s2.json")
            res1 = train.generate_splits(dataset, p1, seed=123)
            res2 = train.generate_splits(dataset, p2, seed=123)
            self.assertEqual(res1, res2)

    def test_bare_filename_splits_path(self):
        dataset = _make_dataset(chapters_per_class=5, num_classes=2, pages_per_chapter=1)
        prev_cwd = os.getcwd()
        with tempfile.TemporaryDirectory() as tmpdir:
            try:
                os.chdir(tmpdir)
                train_idx, val_idx, test_idx = train.generate_splits(
                    dataset, "splits.json", seed=7
                )
                self._assert_split_invariants(dataset, train_idx, val_idx, test_idx, 5)
                self.assertTrue(os.path.exists(os.path.join(tmpdir, "splits.json")))
            finally:
                os.chdir(prev_cwd)


class TestTrainMainGuards(unittest.TestCase):
    def _has_real_torch(self):
        return hasattr(train.torch, "tensor") and hasattr(train.torch, "device")

    def test_uses_safetensors_and_no_pickle_save(self):
        src_path = os.path.join(_SRC_DIR, "train.py")
        with open(src_path) as f:
            source = f.read()
        self.assertIn("save_file(", source)
        self.assertNotIn("torch.save(", source)

    def test_dataloader_flags_are_conditional(self):
        src_path = os.path.join(_SRC_DIR, "train.py")
        with open(src_path) as f:
            source = f.read()
        self.assertNotIn("pin_memory=True", source)
        self.assertNotIn("persistent_workers=True", source)
        self.assertIn('pin = device.type == "cuda"', source)
        self.assertIn("persistent_workers=(num_workers > 0)", source)

    def test_smoke_test_runs_and_writes_safetensors(self):
        if not self._has_real_torch():
            self.skipTest("torch is stubbed")
        train.run_smoke_test("cnn", train.torch.device("cpu"))


class TestLoadYamlConfig(unittest.TestCase):
    def test_missing_file_returns_empty_dict(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            self.assertEqual(train.load_yaml_config(Path(tmpdir) / "missing.yaml"), {})

    def test_empty_and_null_files_return_empty_dict(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            for name, content in (
                ("empty.yaml", ""),
                ("comment.yaml", "# just a comment\n"),
                ("null.yaml", "null\n"),
            ):
                with self.subTest(name=name):
                    path = Path(tmpdir) / name
                    path.write_text(content)
                    self.assertEqual(train.load_yaml_config(path), {})

    def test_valid_mapping_returns_dict(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            path = Path(tmpdir) / "cfg.yaml"
            path.write_text("train:\n  epochs: 5\n  lr: 0.002\n")
            self.assertEqual(train.load_yaml_config(path), {"train": {"epochs": 5, "lr": 0.002}})

    def test_non_dict_root_raises_value_error(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            for name, content in (
                ("list.yaml", "- a\n- b\n"),
                ("empty_list.yaml", "[]\n"),
                ("string.yaml", "hello\n"),
                ("empty_string.yaml", '""\n'),
                ("int.yaml", "42\n"),
                ("zero.yaml", "0\n"),
                ("bool.yaml", "false\n"),
            ):
                with self.subTest(name=name):
                    path = Path(tmpdir) / name
                    path.write_text(content)
                    with self.assertRaises(ValueError):
                        train.load_yaml_config(path)


class TestBuildSampler(unittest.TestCase):
    def test_non_positive_num_samples_raises_value_error(self):
        for labels, num_samples in (
            ([0, 1, 1], -1),
            ([0, 1, 1], 0),
            ([], -1),
            ([], 0),
        ):
            with self.subTest(labels=labels, num_samples=num_samples), self.assertRaises(ValueError):
                train._build_sampler(labels, num_samples=num_samples)

    def test_empty_labels_with_none_returns_none(self):
        self.assertIsNone(train._build_sampler([], num_samples=None))

    def test_positive_num_samples_is_respected(self):
        if not hasattr(train.torch, "device"):
            self.skipTest("torch is stubbed")
        sampler = train._build_sampler([0, 0, 1], num_samples=5)
        self.assertIsNotNone(sampler)
        self.assertEqual(sampler.num_samples, 5)
        default_sampler = train._build_sampler([0, 0, 1])
        self.assertIsNotNone(default_sampler)
        self.assertEqual(default_sampler.num_samples, 3)


class TestResolveTrainHyperparams(unittest.TestCase):
    def _make_args(self, **overrides):
        defaults = {
            "batch_size": None,
            "epochs": None,
            "patience": None,
            "lr": None,
            "seed": None,
            "samples_per_epoch": 0,
        }
        defaults.update(overrides)
        return types.SimpleNamespace(**defaults)

    def test_uses_config_defaults_and_preserves_zero_seed_and_patience(self):
        tr_cfg = {"batch_size": 32, "epochs": 15, "patience": 4, "lr": 1e-3, "seed": 42}
        hp = train.resolve_train_hyperparams(self._make_args(patience=0, seed=0), tr_cfg)
        self.assertEqual(hp["batch_size"], 32)
        self.assertEqual(hp["epochs"], 15)
        self.assertEqual(hp["patience"], 0)
        self.assertTrue(math.isclose(hp["lr"], 1e-3))
        self.assertEqual(hp["seed"], 0)
        self.assertEqual(hp["samples_per_epoch"], 0)

    def test_valid_cli_overrides_take_precedence(self):
        tr_cfg = {"batch_size": 32, "epochs": 15, "patience": 4, "lr": 1e-3, "seed": 42}
        hp = train.resolve_train_hyperparams(
            self._make_args(batch_size=8, epochs=3, patience=1, lr=5e-4, seed=7, samples_per_epoch=16),
            tr_cfg,
        )
        self.assertEqual(
            hp,
            {
                "batch_size": 8,
                "epochs": 3,
                "patience": 1,
                "lr": 5e-4,
                "seed": 7,
                "samples_per_epoch": 16,
            },
        )

    def test_rejects_falsy_and_negative_int_overrides(self):
        tr_cfg = {"batch_size": 32, "epochs": 15, "patience": 4, "lr": 1e-3, "seed": 42}
        bad_cases = [
            {"batch_size": 0},
            {"batch_size": -4},
            {"epochs": 0},
            {"epochs": -1},
            {"patience": -1},
            {"samples_per_epoch": -1},
        ]
        for overrides in bad_cases:
            with self.subTest(overrides=overrides), self.assertRaises(ValueError):
                train.resolve_train_hyperparams(self._make_args(**overrides), tr_cfg)

    def test_rejects_zero_negative_nan_and_inf_lr(self):
        tr_cfg = {"batch_size": 32, "epochs": 15, "patience": 4, "lr": 1e-3, "seed": 42}
        for bad_lr in (0.0, -1e-3, float("nan"), float("inf"), float("-inf")):
            with self.subTest(lr=bad_lr), self.assertRaises(ValueError):
                train.resolve_train_hyperparams(self._make_args(lr=bad_lr), tr_cfg)

    def test_rejects_invalid_config_defaults(self):
        bad_cfgs = [
            {"batch_size": 0},
            {"epochs": -2},
            {"patience": -1},
            {"lr": 0.0},
            {"lr": float("nan")},
        ]
        for tr_cfg in bad_cfgs:
            with self.subTest(tr_cfg=tr_cfg), self.assertRaises(ValueError):
                train.resolve_train_hyperparams(self._make_args(), tr_cfg)

    def test_main_rejects_zero_lr_and_batch_size(self):
        for argv in (["train.py", "--batch-size", "0"], ["train.py", "--lr", "0.0"]):
            with (
                self.subTest(argv=argv),
                mock.patch.object(sys, "argv", argv),
                mock.patch.object(
                    train.torchvision.datasets,
                    "ImageFolder",
                    side_effect=AssertionError("main() should fail validation before loading dataset"),
                ),
                self.assertRaises(ValueError),
            ):
                train.main()


if __name__ == "__main__":
    unittest.main()
