import contextlib
import io
import json
import os
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

_REPO_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
_SRC_DIR = os.path.join(_REPO_ROOT, "src")
if _SRC_DIR not in sys.path:
    sys.path.insert(0, _SRC_DIR)

import torch
from safetensors.torch import save_file

import train


class _TinyDataset:
    def __init__(self, num_samples=2, num_classes=2):
        self.classes = [f"c{i}" for i in range(num_classes)]
        self.targets = [i % num_classes for i in range(num_samples)]
        self.samples = [
            (f"/data/c{self.targets[i]}_ch001_p{i:03d}_r00_c00.png", self.targets[i])
            for i in range(num_samples)
        ]

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, idx):
        return torch.zeros(1, 4, 4), self.targets[idx]


class _TinyModel(torch.nn.Module):
    def __init__(self, num_classes=2):
        super().__init__()
        self.fc = torch.nn.Linear(16, num_classes)

    def forward(self, x):
        return self.fc(x.view(x.size(0), -1))


class _NanModel(_TinyModel):
    def forward(self, x):
        return super().forward(x) * float("nan")


class _EvalNanModel(_TinyModel):
    def forward(self, x):
        out = super().forward(x)
        if not self.training:
            return out * float("nan")
        return out


class _InfLossModel(_TinyModel):
    def forward(self, x):
        out = super().forward(x)
        return out + float("inf")


class _DivergeOnSecondEpochModel(_TinyModel):
    def __init__(self, num_classes=2):
        super().__init__(num_classes=num_classes)
        self.train_calls = 0

    def forward(self, x):
        out = super().forward(x)
        if self.training:
            self.train_calls += 1
            if self.train_calls >= 2:
                return out * float("nan")
        else:
            # Force epoch 1 val_f1 = 0.0 so a NaN argmax (33.33%) would overwrite without guard
            return torch.full_like(out, -1.0)
        return out


def _run_main_with_splits(
    tmpdir: str,
    split_data: dict,
    model_factory=_TinyModel,
    num_samples: int = 2,
    num_classes: int = 2,
    epochs: int = 1,
    patience: int = 2,
    run_tag: str = "repro",
    write_stale_ckpt: bool = False,
    forbid_save: bool = False,
):
    tmp_path = Path(tmpdir)
    data_dir = tmp_path / "data"
    ckpt_dir = tmp_path / "checkpoints"
    src_dir = tmp_path / "src"
    data_dir.mkdir(parents=True, exist_ok=True)
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    src_dir.mkdir(parents=True, exist_ok=True)

    classes = [f"c{i}" for i in range(num_classes)]
    full_split = {
        "seed": 42,
        "mode": "chapter",
        "classes": classes,
        "total_samples": num_samples,
        "train": split_data["train"],
        "val": split_data["val"],
        "test": split_data["test"],
    }
    (data_dir / "splits_v2_chapter.json").write_text(json.dumps(full_split))

    ckpt_path = ckpt_dir / f"best_{run_tag}.safetensors"
    if write_stale_ckpt:
        save_file({"stale": torch.tensor([1.0])}, str(ckpt_path), metadata={"tag": "stale"})

    fake_file = str(src_dir / "train.py")
    real_dataloader = torch.utils.data.DataLoader

    def _capture_loader(*args, **kwargs):
        kwargs["num_workers"] = 0
        kwargs["persistent_workers"] = False
        return real_dataloader(*args, **kwargs)

    argv = [
        "train.py",
        "--model",
        "cnn",
        "--split",
        "chapter",
        "--epochs",
        str(epochs),
        "--batch-size",
        "2",
        "--patience",
        str(patience),
        "--seed",
        "42",
        "--run-tag",
        run_tag,
    ]

    stdout_buf = io.StringIO()
    saved_calls = []
    real_save = train._save_safetensors

    def _track_save(model, path, metadata):
        if forbid_save:
            raise AssertionError(f"_save_safetensors must not be called (path={path}, metadata={metadata})")
        for name, param in model.named_parameters():
            if not bool(torch.isfinite(param).all()):
                raise AssertionError(f"Attempted to save non-finite parameter {name}")
        saved_calls.append({"path": path, "metadata": dict(metadata)})
        return real_save(model, path, metadata)

    with contextlib.ExitStack() as stack:
        stack.enter_context(patch.object(sys, "argv", argv))
        stack.enter_context(patch.object(train, "__file__", fake_file))
        stack.enter_context(patch.object(torch.cuda, "is_available", return_value=False))
        stack.enter_context(
            patch.object(
                train.torchvision.datasets,
                "ImageFolder",
                side_effect=lambda root, transform=None: _TinyDataset(
                    num_samples=num_samples, num_classes=num_classes
                ),
            )
        )
        stack.enter_context(
            patch.object(
                train,
                "build_model",
                side_effect=lambda *a, **kw: model_factory(num_classes=num_classes),
            )
        )
        stack.enter_context(patch.object(train, "DataLoader", side_effect=_capture_loader))
        stack.enter_context(patch.object(train, "_save_safetensors", side_effect=_track_save))
        stack.enter_context(contextlib.redirect_stdout(stdout_buf))
        train.main()

    meta_path = tmp_path / "results" / f"train_{run_tag}.json"
    summary = json.loads(meta_path.read_text()) if meta_path.exists() else None
    return ckpt_path, saved_calls, summary, stdout_buf.getvalue()


class TestTrainCheckpointGuards(unittest.TestCase):
    def test_empty_val_split_does_not_save_checkpoint(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            ckpt_path, saved_calls, summary, output = _run_main_with_splits(
                tmpdir,
                {"train": [0, 1], "val": [], "test": [0]},
                forbid_save=True,
            )
            self.assertFalse(ckpt_path.exists())
            self.assertEqual(saved_calls, [])
            self.assertIsNotNone(summary)
            self.assertEqual(summary["best_epoch"], 0)
            self.assertIsNone(summary["checkpoint"])
            self.assertIsNone(summary["best_val_macro_f1"])
            self.assertNotIn("-> Saved ", output)

    def test_nan_model_from_epoch_one_does_not_save_checkpoint(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            ckpt_path, saved_calls, summary, output = _run_main_with_splits(
                tmpdir,
                {"train": [0, 1], "val": [0, 1], "test": [0]},
                model_factory=_NanModel,
                forbid_save=True,
            )
            self.assertFalse(ckpt_path.exists())
            self.assertEqual(saved_calls, [])
            self.assertIsNotNone(summary)
            self.assertEqual(summary["best_epoch"], 0)
            self.assertIsNone(summary["checkpoint"])
            self.assertIsNone(summary["best_val_macro_f1"])
            self.assertNotIn("-> Saved ", output)

    def test_eval_only_nan_logits_does_not_save_checkpoint(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            ckpt_path, saved_calls, summary, output = _run_main_with_splits(
                tmpdir,
                {"train": [0, 1], "val": [0, 1], "test": [0]},
                model_factory=_EvalNanModel,
                forbid_save=True,
            )
            self.assertFalse(ckpt_path.exists())
            self.assertEqual(saved_calls, [])
            self.assertIsNotNone(summary)
            self.assertEqual(summary["best_epoch"], 0)
            self.assertNotIn("-> Saved ", output)

    def test_inf_loss_does_not_save_checkpoint(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            ckpt_path, saved_calls, summary, output = _run_main_with_splits(
                tmpdir,
                {"train": [0, 1], "val": [0, 1], "test": [0]},
                model_factory=_InfLossModel,
                forbid_save=True,
            )
            self.assertFalse(ckpt_path.exists())
            self.assertEqual(saved_calls, [])
            self.assertIsNotNone(summary)
            self.assertEqual(summary["best_epoch"], 0)
            self.assertNotIn("-> Saved ", output)

    def test_epoch_two_nan_preserves_epoch_one_checkpoint(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            ckpt_path, saved_calls, summary, _ = _run_main_with_splits(
                tmpdir,
                {"train": [0, 1], "val": [0, 1], "test": [0]},
                model_factory=_DivergeOnSecondEpochModel,
                epochs=2,
                patience=2,
                forbid_save=False,
            )
            self.assertTrue(ckpt_path.exists())
            self.assertEqual(len(saved_calls), 1)
            self.assertEqual(saved_calls[0]["metadata"]["best_epoch"], "1")
            self.assertEqual(summary["best_epoch"], 1)
            self.assertIsNotNone(summary["checkpoint"])
            self.assertIsNotNone(summary["best_val_macro_f1"])
            self.assertEqual(len(summary["history"]), 1)

    def test_nan_training_loss_skips_backward_and_optimizer_step(self):
        with (
            tempfile.TemporaryDirectory() as tmpdir,
            patch.object(torch.optim.AdamW, "step", side_effect=AssertionError("optimizer.step must not run on NaN")) as _,
        ):
            ckpt_path, saved_calls, summary, _ = _run_main_with_splits(
                tmpdir,
                {"train": [0, 1], "val": [0, 1], "test": [0]},
                model_factory=_NanModel,
                forbid_save=True,
            )
            self.assertFalse(ckpt_path.exists())
            self.assertEqual(saved_calls, [])
            self.assertEqual(summary["best_epoch"], 0)
            self.assertEqual(summary["history"], [])

    def test_valid_run_still_saves_checkpoint(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            ckpt_path, saved_calls, summary, output = _run_main_with_splits(
                tmpdir,
                {"train": [0, 1], "val": [0, 1], "test": [0]},
                model_factory=_TinyModel,
                epochs=1,
            )
            self.assertTrue(ckpt_path.exists())
            self.assertEqual(len(saved_calls), 1)
            self.assertEqual(summary["best_epoch"], 1)
            self.assertIsNotNone(summary["checkpoint"])
            self.assertIsNotNone(summary["best_val_macro_f1"])
            self.assertEqual(len(summary["history"]), 1)
            self.assertIn("-> Saved ", output)

    def test_empty_val_split_preserves_stale_checkpoint_and_writes_strict_json(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            ckpt_path, saved_calls, summary, output = _run_main_with_splits(
                tmpdir,
                {"train": [0, 1], "val": [], "test": [0]},
                write_stale_ckpt=True,
                forbid_save=True,
            )
            self.assertTrue(ckpt_path.exists())
            self.assertEqual(saved_calls, [])
            self.assertEqual(summary["best_epoch"], 0)
            self.assertIsNone(summary["checkpoint"])
            self.assertIsNone(summary["best_val_macro_f1"])
            self.assertIsNone(summary["history"][0]["val_loss"])
            self.assertNotIn("-> Saved ", output)


if __name__ == "__main__":
    unittest.main()
