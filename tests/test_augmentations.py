"""Deterministic unit and property tests for src/augmentations.py."""

from __future__ import annotations

import os
import random
import sys
import unittest

import numpy as np
import torch
from PIL import Image

_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
_SRC = os.path.join(_ROOT, "src")
if _SRC not in sys.path:
    sys.path.insert(0, _SRC)

from augmentations import (
    RandomGammaContrast,
    RandomJPEGCompression,
    RandomScaleCrop,
    build_eval_transform,
    build_train_transform,
)

_INVALID_PROBS = [
    -1.0,
    -1e-9,
    1.0 + 1e-9,
    2.0,
    float("nan"),
    float("inf"),
    float("-inf"),
    True,
    False,
    "0.5",
    None,
    1 + 0j,
]

_INVALID_RANGES: list[object] = [
    (),
    (1.0,),
    (0.8, 1.0, 1.2),
    "ab",
    b"12",
    bytearray(b"12"),
    {0.8, 1.2},
    {"lo": 0.8, "hi": 1.2},
    (x for x in (0.8, 1.2)),
    None,
    1.0,
    (False, 1.0),
    (True, 2.0),
    ("0.8", "1.2"),
    (None, 1.0),
    (1 + 0j, 2.0),
    (float("nan"), 1.0),
    (0.5, float("nan")),
    (float("nan"), float("nan")),
    (float("-inf"), 1.0),
    (0.5, float("inf")),
    (float("inf"), float("inf")),
    (1, 10**400),
    (0.0, 1.0),
    (-0.5, 1.0),
    (-1.0, -0.5),
    (1.2, 0.8),
    (1.0, 1.0 - 1e-9),
]


def _make_random_gray_image(rng: random.Random, height: int, width: int) -> Image.Image:
    buf = bytes(rng.randrange(256) for _ in range(height * width))
    return Image.frombytes("L", (width, height), buf)


class TestAugmentationValidation(unittest.TestCase):
    def test_jpeg_rejects_invalid_quality_bounds(self) -> None:
        invalid_pairs: list[tuple[object, object]] = [
            (True, 95),
            (65, True),
            (False, 95),
            (65, False),
            (65.0, 95),
            (65, 95.0),
            (65.5, 95),
            ("65", 95),
            (65, "95"),
            (None, 95),
            (65, None),
            (0, 95),
            (-1, 95),
            (65, 101),
            (95, 65),
            (101, 101),
            (np.int64(65), 95),
            (65, np.int64(95)),
        ]
        for min_q, max_q in invalid_pairs:
            with self.subTest(min_q=min_q, max_q=max_q), self.assertRaises(ValueError):
                RandomJPEGCompression(min_q=min_q, max_q=max_q, p=0.5)  # type: ignore[arg-type]

    def test_jpeg_rejects_invalid_probabilities(self) -> None:
        for p in _INVALID_PROBS:
            with self.subTest(p=p), self.assertRaises(ValueError):
                RandomJPEGCompression(min_q=65, max_q=95, p=p)  # type: ignore[arg-type]

    def test_jpeg_accepts_boundary_valid_params(self) -> None:
        for min_q, max_q, p in [(1, 1, 0.0), (100, 100, 1.0), (80, 80, 0.5), (1, 100, 0), (50, 75, 1), (50, 75, -0.0)]:
            with self.subTest(min_q=min_q, max_q=max_q, p=p):
                aug = RandomJPEGCompression(min_q=min_q, max_q=max_q, p=p)
                self.assertEqual((aug.min_q, aug.max_q, aug.p), (min_q, max_q, p))

    def test_gamma_contrast_rejects_invalid_ranges_and_probs(self) -> None:
        for bad in _INVALID_RANGES:
            with self.subTest(gamma_range=bad), self.assertRaises(ValueError):
                RandomGammaContrast(gamma_range=bad, p=0.5)  # type: ignore[arg-type]
            with self.subTest(contrast_range=bad), self.assertRaises(ValueError):
                RandomGammaContrast(contrast_range=bad, p=0.5)  # type: ignore[arg-type]
        for p in _INVALID_PROBS:
            with self.subTest(p=p), self.assertRaises(ValueError):
                RandomGammaContrast(p=p)  # type: ignore[arg-type]

    def test_gamma_contrast_accepts_valid_sequences_and_defensively_copies(self) -> None:
        g_list = [0.85, 1.15]
        c_list = [1, 2]
        aug = RandomGammaContrast(gamma_range=g_list, contrast_range=c_list, p=0.5)  # type: ignore[arg-type]
        g_list[0] = -5.0
        c_list[1] = float("nan")
        self.assertEqual(aug.gamma_range, (0.85, 1.15))
        self.assertEqual(aug.contrast_range, (1.0, 2.0))
        deg = RandomGammaContrast(gamma_range=(1.0, 1.0), contrast_range=(1.0, 1.0), p=1.0)
        self.assertEqual(deg.gamma_range, (1.0, 1.0))

    def test_scale_crop_rejects_invalid_ranges_sizes_and_probs(self) -> None:
        for bad in _INVALID_RANGES:
            with self.subTest(scale_range=bad), self.assertRaises(ValueError):
                RandomScaleCrop(scale_range=bad, size=64, p=0.5)  # type: ignore[arg-type]
        invalid_sizes: list[object] = [True, False, 0, -1, -512, 64.0, 64.5, "64", None, np.int64(64)]
        for size in invalid_sizes:
            with self.subTest(size=size), self.assertRaises(ValueError):
                RandomScaleCrop(scale_range=(0.9, 1.1), size=size, p=0.5)  # type: ignore[arg-type]
        for p in _INVALID_PROBS:
            with self.subTest(p=p), self.assertRaises(ValueError):
                RandomScaleCrop(scale_range=(0.9, 1.1), size=64, p=p)  # type: ignore[arg-type]

    def test_scale_crop_accepts_valid_sequences_and_defensively_copies(self) -> None:
        s_list = [0.9, 1.1]
        aug = RandomScaleCrop(scale_range=s_list, size=1, p=0.0)  # type: ignore[arg-type]
        s_list[0] = 0.0
        self.assertEqual(aug.scale_range, (0.9, 1.1))
        self.assertEqual(aug.size, 1)


class TestAugmentationInvariants(unittest.TestCase):
    def test_p_zero_returns_exact_input_object(self) -> None:
        gray = Image.fromarray(np.full((33, 47), 120, dtype=np.uint8), mode="L")
        rgb = Image.fromarray(np.full((33, 47, 3), 120, dtype=np.uint8), mode="RGB")
        augs = [
            RandomJPEGCompression(min_q=65, max_q=95, p=0.0),
            RandomGammaContrast(gamma_range=(0.5, 1.5), contrast_range=(0.5, 1.5), p=0.0),
            RandomScaleCrop(scale_range=(0.5, 1.5), size=64, p=0.0),
        ]
        for img in (gray, rgb):
            for aug in augs:
                with self.subTest(mode=img.mode, aug=type(aug).__name__):
                    self.assertIs(aug(img), img)

    def test_p_one_invariants_across_edge_case_images(self) -> None:
        cases: list[tuple[str, Image.Image]] = [
            ("black_square", Image.fromarray(np.zeros((64, 64), dtype=np.uint8), mode="L")),
            ("white_square", Image.fromarray(np.full((64, 64), 255, dtype=np.uint8), mode="L")),
            ("landscape_non_square", Image.fromarray(np.full((37, 64), 128, dtype=np.uint8), mode="L")),
            ("portrait_non_square", Image.fromarray(np.full((64, 37), 64, dtype=np.uint8), mode="L")),
            ("odd_small", Image.fromarray(np.arange(17 * 23, dtype=np.uint8).reshape(17, 23), mode="L")),
            ("odd_larger", Image.fromarray(np.full((65, 63), 180, dtype=np.uint8), mode="L")),
            ("rgb_input", Image.fromarray(np.full((41, 53, 3), 100, dtype=np.uint8), mode="RGB")),
        ]
        target_size = 49
        jpeg = RandomJPEGCompression(min_q=50, max_q=95, p=1.0)
        gamma = RandomGammaContrast(gamma_range=(0.7, 1.4), contrast_range=(0.7, 1.4), p=1.0)
        scale = RandomScaleCrop(scale_range=(0.5, 1.5), size=target_size, p=1.0)

        for name, img in cases:
            for aug, expected_size in [
                (jpeg, img.size),
                (gamma, img.size),
                (scale, (target_size, target_size)),
            ]:
                with self.subTest(case=name, aug=type(aug).__name__):
                    random.seed(123)
                    out = aug(img)
                    self.assertEqual(out.mode, "L")
                    self.assertEqual(out.size, expected_size)
                    arr = np.asarray(out)
                    self.assertEqual(arr.dtype, np.uint8)
                    self.assertTrue(np.isfinite(arr).all())
                    self.assertGreaterEqual(int(arr.min()), 0)
                    self.assertLessEqual(int(arr.max()), 255)

    def test_scale_crop_pads_with_white_255(self) -> None:
        black = Image.fromarray(np.zeros((40, 40), dtype=np.uint8), mode="L")
        aug = RandomScaleCrop(scale_range=(0.5, 0.5), size=64, p=1.0)
        out = aug(black)
        arr = np.asarray(out)
        self.assertEqual(arr.shape, (64, 64))
        # Resized region is 20x20 centered at [22:42, 22:42]; border must be 255.
        self.assertTrue(np.all(arr[:22, :] == 255))
        self.assertTrue(np.all(arr[42:, :] == 255))
        self.assertTrue(np.all(arr[:, :22] == 255))
        self.assertTrue(np.all(arr[:, 42:] == 255))
        self.assertTrue(np.all(arr[22:42, 22:42] == 0))

    def test_gamma_contrast_identity_preserves_pixels(self) -> None:
        gradient = np.tile(np.arange(0, 256, dtype=np.uint8), (8, 1))
        img = Image.fromarray(gradient, mode="L")
        aug = RandomGammaContrast(gamma_range=(1.0, 1.0), contrast_range=(1.0, 1.0), p=1.0)
        out = np.asarray(aug(img))
        self.assertEqual(out.dtype, np.uint8)
        # Float32 roundtrip + uint8 truncation may differ by at most 1 LSB.
        max_diff = int(np.max(np.abs(out.astype(np.int16) - gradient.astype(np.int16))))
        self.assertLessEqual(max_diff, 1)

    def test_seeded_determinism_randomized_property_trials(self) -> None:
        rng = random.Random(20261228)
        for trial in range(40):
            h = rng.randint(9, 75)
            w = rng.randint(9, 75)
            size = rng.randint(12, 72)
            img = _make_random_gray_image(rng, h, w)

            min_q = rng.randint(1, 100)
            max_q = rng.randint(min_q, 100)
            g_lo = rng.uniform(0.2, 2.0)
            g_hi = rng.uniform(g_lo, 2.5)
            c_lo = rng.uniform(0.2, 2.0)
            c_hi = rng.uniform(c_lo, 2.5)
            s_lo = rng.uniform(0.1, 1.5)
            s_hi = rng.uniform(s_lo, 2.0)

            augs = [
                (RandomJPEGCompression(min_q=min_q, max_q=max_q, p=1.0), (w, h)),
                (RandomGammaContrast(gamma_range=(g_lo, g_hi), contrast_range=(c_lo, c_hi), p=1.0), (w, h)),
                (RandomScaleCrop(scale_range=(s_lo, s_hi), size=size, p=1.0), (size, size)),
            ]
            seed = rng.randrange(0, 1_000_000)
            for aug, expected_size in augs:
                with self.subTest(trial=trial, aug=type(aug).__name__):
                    random.seed(seed)
                    out1 = aug(img)
                    random.seed(seed)
                    out2 = aug(img)
                    self.assertEqual(out1.mode, "L")
                    self.assertEqual(out1.size, expected_size)
                    arr1 = np.asarray(out1)
                    arr2 = np.asarray(out2)
                    self.assertEqual(arr1.dtype, np.uint8)
                    self.assertTrue(np.array_equal(arr1, arr2))


class TestTransformBuilders(unittest.TestCase):
    def test_build_eval_transform_shape_dtype_and_bounds(self) -> None:
        tf = build_eval_transform()
        for arr in [
            np.zeros((32, 32), dtype=np.uint8),
            np.full((32, 32), 255, dtype=np.uint8),
            np.full((17, 29, 3), 127, dtype=np.uint8),
        ]:
            img = Image.fromarray(arr)
            t = tf(img)
            self.assertIsInstance(t, torch.Tensor)
            self.assertEqual(t.dtype, torch.float32)
            self.assertEqual(t.shape, (1, arr.shape[0], arr.shape[1]))
            self.assertTrue(torch.isfinite(t).all())
            self.assertGreaterEqual(float(t.min()), -1.0)
            self.assertLessEqual(float(t.max()), 1.0)

        self.assertTrue(
            torch.allclose(tf(Image.fromarray(np.zeros((8, 8), dtype=np.uint8), mode="L")), torch.full((1, 8, 8), -1.0))
        )
        self.assertTrue(
            torch.allclose(
                tf(Image.fromarray(np.full((8, 8), 255, dtype=np.uint8), mode="L")), torch.full((1, 8, 8), 1.0)
            )
        )

    def test_build_train_transform_shape_dtype_bounds_and_determinism(self) -> None:
        rng = random.Random(99)
        img = _make_random_gray_image(rng, 64, 64)
        for use_scan_aug in (True, False):
            tf = build_train_transform(
                use_scan_aug=use_scan_aug,
                patch_size=64,
                jpeg_p=1.0,
                jpeg_min_q=60,
                jpeg_max_q=90,
            )
            with self.subTest(use_scan_aug=use_scan_aug):
                random.seed(777)
                torch.manual_seed(777)
                t1 = tf(img)
                random.seed(777)
                torch.manual_seed(777)
                t2 = tf(img)
                self.assertIsInstance(t1, torch.Tensor)
                self.assertEqual(t1.dtype, torch.float32)
                self.assertEqual(t1.shape, (1, 64, 64))
                self.assertTrue(torch.isfinite(t1).all())
                self.assertGreaterEqual(float(t1.min()), -1.0)
                self.assertLessEqual(float(t1.max()), 1.0)
                self.assertTrue(torch.equal(t1, t2))

    def test_build_train_transform_propagates_validation_errors(self) -> None:
        with self.assertRaises(ValueError):
            build_train_transform(use_scan_aug=True, patch_size=0)
        with self.assertRaises(ValueError):
            build_train_transform(use_scan_aug=True, jpeg_min_q=True)  # type: ignore[arg-type]
        with self.assertRaises(ValueError):
            build_train_transform(use_scan_aug=True, jpeg_p=float("nan"))


if __name__ == "__main__":
    unittest.main()
