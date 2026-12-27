"""Unit tests for v2 Manga-Stylometry modules (augmentations, splits, models, ECE, Grad-CAM, safetensors)."""

import os
import sys
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import torch
from PIL import Image
from safetensors.torch import save_file

_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
_SRC = os.path.join(_ROOT, "src")
if _SRC not in sys.path:
    sys.path.insert(0, _SRC)

from augmentations import RandomGammaContrast, RandomJPEGCompression, RandomScaleCrop
from evaluate import aggregate_page_predictions, compute_ece, compute_gradcam_overlay, load_model
from model import DualStreamFFTCNN, MultiScaleTextureCNN, build_model
from splits import build_chapter_splits, build_cross_series_splits, collect_series_indices, parse_patch_identity


class TestV2Modules(unittest.TestCase):
    def test_scan_augmentations_preserve_shape_and_mode(self):
        arr = np.random.randint(0, 256, (512, 512), dtype=np.uint8)
        img = Image.fromarray(arr, mode="L")
        for aug in [
            RandomJPEGCompression(min_q=65, max_q=90, p=1.0),
            RandomGammaContrast(p=1.0),
            RandomScaleCrop(scale_range=(0.9, 1.1), size=512, p=1.0),
        ]:
            out = aug(img)
            self.assertEqual(out.size, (512, 512))
            self.assertEqual(out.mode, "L")

    def test_parse_patch_identity_and_splits_have_zero_leakage(self):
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
        self.assertEqual(parse_patch_identity(samples[0][0]), ("S1", "1", "001"))

        sp_ch = build_chapter_splits(ds, seed=42, exclude_series={"Duranki"})
        all_used = sp_ch["train"] + sp_ch["val"] + sp_ch["test"]
        self.assertNotIn(4, all_used)  # Duranki excluded
        self.assertEqual(len(all_used), len(set(all_used)))

        sp_ser = build_cross_series_splits(
            ds, holdout_map={"A": ["S2"], "B": ["B2"]}, seed=42, exclude_series={"Duranki"}
        )
        self.assertEqual(set(sp_ser["test"]), {3, 7})
        self.assertEqual(set(sp_ser["train"] + sp_ser["val"]) & {3, 4, 7}, set())
        self.assertEqual(collect_series_indices(ds, "A", "Duranki"), [4])

    def test_v2_models_forward_and_gradcam(self):
        x = torch.randn(2, 1, 512, 512)
        for name in ["multiscale", "fft_cnn"]:
            m = build_model(name, num_classes=4)
            out = m(x)
            self.assertEqual(out.shape, (2, 4))
            cam = compute_gradcam_overlay(m, x[:1], target_class=1)
            self.assertEqual(cam.shape, (512, 512))
            self.assertGreaterEqual(float(cam.min()), 0.0)
            self.assertLessEqual(float(cam.max()), 1.0 + 1e-5)

    def test_ece_and_page_aggregation(self):
        probs = np.array([[0.9, 0.1], [0.8, 0.2], [0.2, 0.8], [0.1, 0.9]])
        labels = np.array([0, 0, 1, 1])
        ece = compute_ece(probs, labels, n_bins=10)
        self.assertLess(ece, 20.0)

        fps = [
            "root/A/S1_1_001_r00_c00.png",
            "root/A/S1_1_001_r00_c01.png",
            "root/B/S2_1_001_r00_c00.png",
            "root/B/S2_1_001_r00_c01.png",
        ]
        agg = aggregate_page_predictions(fps, probs, labels)
        self.assertEqual(agg["pages"], 2)
        self.assertEqual(agg["mean_prob_acc"], 100.0)
        self.assertEqual(agg["majority_acc"], 100.0)

    def test_safetensors_checkpoint_roundtrip(self):
        m = MultiScaleTextureCNN(num_classes=4)
        with tempfile.TemporaryDirectory() as td:
            ckpt = Path(td) / "model.safetensors"
            save_file({k: v.detach().contiguous().cpu() for k, v in m.state_dict().items()}, str(ckpt))
            loaded = load_model(ckpt, num_classes=4, model_type="multiscale", device=torch.device("cpu"))
            self.assertIsInstance(loaded, MultiScaleTextureCNN)
            x = torch.randn(1, 1, 512, 512)
            with torch.no_grad():
                torch.testing.assert_close(m.eval()(x), loaded(x))
        self.assertIsNotNone(DualStreamFFTCNN(num_classes=4))


if __name__ == "__main__":
    unittest.main()
