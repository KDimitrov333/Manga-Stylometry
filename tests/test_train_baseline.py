import contextlib
import io
import json
import os
import sys
import tempfile
import unittest
from unittest.mock import patch

_REPO_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
_SRC_DIR = os.path.join(_REPO_ROOT, "src")
if _SRC_DIR not in sys.path:
    sys.path.insert(0, _SRC_DIR)

import torch

import train_baseline


class _TinyDataset:
    def __init__(self, num_samples=1, num_classes=1):
        self.classes = [f"c{i}" for i in range(num_classes)]
        self.targets = [i % num_classes for i in range(num_samples)]
        self.samples = [(f"/data/c{self.targets[i]}_ch001_p{i:03d}_r00_c00.png", self.targets[i]) for i in range(num_samples)]

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, idx):
        return torch.zeros(1, 4, 4), self.targets[idx]


class _TinyModel(torch.nn.Module):
    def __init__(self, *args, **kwargs):
        super().__init__()
        self.conv1 = torch.nn.Conv2d(1, 64, kernel_size=7, stride=2, padding=3, bias=False)
        self.proj = torch.nn.Linear(16, 512)
        self.fc = torch.nn.Linear(512, 1)

    def forward(self, x):
        return self.fc(self.proj(x.view(x.size(0), -1)))


class _NanModel(_TinyModel):
    def forward(self, x):
        return super().forward(x) * float("nan")


def _run_main_with_splits(
    tmpdir,
    split_data,
    model_cls=_TinyModel,
    num_samples=1,
    num_classes=1,
    write_stale_ckpt=False,
    forbid_save=False,
    forbid_load=False,
):
    ckpt_dir = os.path.join(tmpdir, "checkpoints")
    data_dir = os.path.join(tmpdir, "data")
    os.makedirs(ckpt_dir, exist_ok=True)
    os.makedirs(data_dir, exist_ok=True)
    ckpt_path = os.path.join(ckpt_dir, "best_resnet18.pth")
    splits_path = os.path.join(data_dir, "splits.json")
    with open(splits_path, "w") as f:
        json.dump(split_data, f)

    if write_stale_ckpt:
        torch.save({"stale": torch.tensor([1.0])}, ckpt_path)

    fake_file = os.path.join(tmpdir, "src", "train_baseline.py")
    os.makedirs(os.path.dirname(fake_file), exist_ok=True)

    recorded_loader_kwargs = []
    real_dataloader = torch.utils.data.DataLoader

    def _capture_loader(*args, **kwargs):
        recorded_loader_kwargs.append(dict(kwargs))
        kwargs["num_workers"] = 0
        kwargs["persistent_workers"] = False
        return real_dataloader(*args, **kwargs)

    stdout_buf = io.StringIO()
    with contextlib.ExitStack() as stack:
        stack.enter_context(patch.object(train_baseline, "__file__", fake_file))
        stack.enter_context(patch.object(torch.cuda, "is_available", return_value=False))
        stack.enter_context(
            patch.object(
                train_baseline.torchvision.datasets,
                "ImageFolder",
                side_effect=lambda root, transform=None: _TinyDataset(
                    num_samples=num_samples, num_classes=num_classes
                ),
            )
        )
        stack.enter_context(patch.object(train_baseline, "resnet18", side_effect=lambda *a, **kw: model_cls()))
        stack.enter_context(patch.object(train_baseline, "DataLoader", side_effect=_capture_loader))
        if forbid_save:
            stack.enter_context(
                patch.object(
                    torch,
                    "save",
                    side_effect=AssertionError("torch.save must not be called"),
                )
            )
        if forbid_load:
            stack.enter_context(
                patch.object(
                    torch,
                    "load",
                    side_effect=AssertionError("torch.load must not be called on stale checkpoint"),
                )
            )
        stack.enter_context(contextlib.redirect_stdout(stdout_buf))
        train_baseline.main()

    return recorded_loader_kwargs, stdout_buf.getvalue()


class TestTrainBaselineGuards(unittest.TestCase):
    def test_dataloader_flags_are_conditional(self):
        src_path = os.path.join(_SRC_DIR, "train_baseline.py")
        with open(src_path) as f:
            source = f.read()
        self.assertNotIn("pin_memory=True", source)
        self.assertNotIn("persistent_workers=True", source)
        self.assertIn('pin_memory=(device.type == "cuda")', source)
        self.assertIn("persistent_workers=(num_workers > 0)", source)

    def test_empty_splits_skip_sampler_and_stale_checkpoint(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            recorded, output = _run_main_with_splits(
                tmpdir,
                {"seed": 67, "train": [], "val": [], "test": []},
                write_stale_ckpt=True,
                forbid_save=True,
                forbid_load=True,
            )

        self.assertEqual(len(recorded), 3)
        self.assertIsNone(recorded[0]["sampler"])
        for kw in recorded:
            self.assertFalse(kw["pin_memory"])
            self.assertTrue(kw["persistent_workers"])
        self.assertIn("Train Acc: 0.00%", output)
        self.assertIn("Val Loss: inf", output)
        self.assertIn("Val Acc: 0.00%", output)

    def test_empty_train_with_nonempty_val_and_empty_test(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            recorded, output = _run_main_with_splits(
                tmpdir,
                {"seed": 67, "train": [], "val": [0], "test": []},
                write_stale_ckpt=False,
            )

        self.assertIsNone(recorded[0]["sampler"])
        self.assertIn("Train Acc: 0.00%", output)
        self.assertIn("Test Accuracy: N/A", output)

    def test_nan_val_loss_does_not_save_or_load_stale_checkpoint(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            recorded, _ = _run_main_with_splits(
                tmpdir,
                {"seed": 67, "train": [0], "val": [0], "test": [0]},
                model_cls=_NanModel,
                write_stale_ckpt=True,
                forbid_save=True,
                forbid_load=True,
            )

        self.assertEqual(len(recorded), 3)
        for kw in recorded:
            self.assertFalse(kw["pin_memory"])
            self.assertTrue(kw["persistent_workers"])

    def test_empty_val_with_nonempty_train_skips_stale_checkpoint(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            _, output = _run_main_with_splits(
                tmpdir,
                {"seed": 67, "train": [0], "val": [], "test": [0]},
                write_stale_ckpt=True,
                forbid_save=True,
                forbid_load=True,
            )

        self.assertIn("Val Loss: inf", output)
        self.assertIn("Val Acc: 0.00%", output)

    def test_empty_test_set_reports_na_after_saving_checkpoint(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            _, output = _run_main_with_splits(
                tmpdir,
                {"seed": 67, "train": [0], "val": [0], "test": []},
                write_stale_ckpt=False,
            )

        self.assertIn("Saved best model", output)
        self.assertIn("Test Accuracy: N/A", output)


if __name__ == "__main__":
    unittest.main()
