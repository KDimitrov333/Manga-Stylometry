import os
import sys
import tempfile
import unittest
from unittest.mock import patch

import cv2
import numpy as np

REPO_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
HELPER_DIR = os.path.join(REPO_ROOT, "helper_scripts")
if HELPER_DIR not in sys.path:
    sys.path.insert(0, HELPER_DIR)

from config import PATCH_MEAN_MAX, PATCH_MEAN_MIN, PATCH_SIZE, PATCH_STD_MIN
from preprocess_pages import (
    extract_patches,
    is_patch_valid,
    normalize_page_height,
    parse_page_filename,
    process_page,
    walk_raw_dir,
)


def _make_stripe_block(size, low, high, dtype=np.uint8):
    """Create a square block alternating columns between `low` and `high` (exact mean=(l+h)/2, std=(h-l)/2)."""
    block = np.empty((size, size), dtype=dtype)
    block[:, ::2] = low
    block[:, 1::2] = high
    return block


class TestExtractPatches(unittest.TestCase):
    def test_exact_grid_counts_coordinates_and_contents(self):
        img = np.arange(8 * 12, dtype=np.uint8).reshape(8, 12)
        patches = extract_patches(img, patch_size=4, stride=4)

        self.assertEqual(len(patches), 6)
        coords = [(r, c) for _, r, c in patches]
        self.assertEqual(coords, [(0, 0), (0, 1), (0, 2), (1, 0), (1, 1), (1, 2)])
        for patch_img, r, c in patches:
            expected = img[r * 4 : (r + 1) * 4, c * 4 : (c + 1) * 4]
            np.testing.assert_array_equal(patch_img, expected)

    def test_overlapping_stride_and_non_divisible_dimensions(self):
        img = np.arange(10 * 11, dtype=np.uint8).reshape(10, 11)
        patches = extract_patches(img, patch_size=4, stride=3)

        # rows: range(0, 7, 3) -> [0, 3, 6] (3); cols: range(0, 8, 3) -> [0, 3, 6] (3)
        self.assertEqual(len(patches), 9)
        last_patch, last_r, last_c = patches[-1]
        self.assertEqual((last_r, last_c), (2, 2))
        np.testing.assert_array_equal(last_patch, img[6:10, 6:10])

    def test_undersized_image_returns_empty(self):
        self.assertEqual(extract_patches(np.zeros((3, 10), dtype=np.uint8), patch_size=4, stride=2), [])
        self.assertEqual(extract_patches(np.zeros((10, 3), dtype=np.uint8), patch_size=4, stride=2), [])
        self.assertEqual(extract_patches(np.zeros((2, 2), dtype=np.uint8), patch_size=4, stride=2), [])

    def test_invalid_patch_size_raises_value_error(self):
        img = np.zeros((16, 16), dtype=np.uint8)
        for bad_size in (0, -1, -16):
            with self.subTest(patch_size=bad_size), self.assertRaises(ValueError):
                extract_patches(img, patch_size=bad_size, stride=4)

    def test_invalid_stride_raises_value_error(self):
        img = np.zeros((16, 16), dtype=np.uint8)
        for bad_stride in (0, -1, -8):
            with self.subTest(stride=bad_stride), self.assertRaises(ValueError):
                extract_patches(img, patch_size=4, stride=bad_stride)

    def test_invalid_bounds_raise_even_for_undersized_image(self):
        tiny = np.zeros((2, 2), dtype=np.uint8)
        with self.assertRaises(ValueError):
            extract_patches(tiny, patch_size=4, stride=-2)
        with self.assertRaises(ValueError):
            extract_patches(tiny, patch_size=0, stride=2)


class TestIsPatchValid(unittest.TestCase):
    def test_exact_mean_min_boundary(self):
        at_min = _make_stripe_block(4, PATCH_MEAN_MIN - PATCH_STD_MIN, PATCH_MEAN_MIN + PATCH_STD_MIN)
        self.assertEqual(float(np.mean(at_min)), float(PATCH_MEAN_MIN))
        self.assertEqual(float(np.std(at_min)), float(PATCH_STD_MIN))
        self.assertTrue(is_patch_valid(at_min))

        below_min = _make_stripe_block(4, PATCH_MEAN_MIN - PATCH_STD_MIN - 0.1, PATCH_MEAN_MIN + PATCH_STD_MIN - 0.1, dtype=np.float64)
        self.assertLess(float(np.mean(below_min)), PATCH_MEAN_MIN)
        self.assertFalse(is_patch_valid(below_min))

    def test_exact_mean_max_boundary(self):
        at_max = _make_stripe_block(4, PATCH_MEAN_MAX - PATCH_STD_MIN, PATCH_MEAN_MAX + PATCH_STD_MIN)
        self.assertEqual(float(np.mean(at_max)), float(PATCH_MEAN_MAX))
        self.assertEqual(float(np.std(at_max)), float(PATCH_STD_MIN))
        self.assertTrue(is_patch_valid(at_max))

        above_max = _make_stripe_block(4, PATCH_MEAN_MAX - PATCH_STD_MIN + 0.1, PATCH_MEAN_MAX + PATCH_STD_MIN + 0.1, dtype=np.float64)
        self.assertGreater(float(np.mean(above_max)), PATCH_MEAN_MAX)
        self.assertFalse(is_patch_valid(above_max))

    def test_exact_std_min_boundary(self):
        at_std = _make_stripe_block(4, 128 - PATCH_STD_MIN, 128 + PATCH_STD_MIN)
        self.assertEqual(float(np.std(at_std)), float(PATCH_STD_MIN))
        self.assertTrue(is_patch_valid(at_std))

        below_std = _make_stripe_block(4, 128.0 - (PATCH_STD_MIN - 0.1), 128.0 + (PATCH_STD_MIN - 0.1), dtype=np.float64)
        self.assertLess(float(np.std(below_std)), PATCH_STD_MIN)
        self.assertFalse(is_patch_valid(below_std))

    def test_custom_thresholds(self):
        patch_arr = _make_stripe_block(4, 40, 60)  # mean=50, std=10
        self.assertTrue(is_patch_valid(patch_arr, mean_min=50, mean_max=50, std_min=10))
        self.assertFalse(is_patch_valid(patch_arr, mean_min=51, mean_max=100, std_min=0))
        self.assertFalse(is_patch_valid(patch_arr, mean_min=0, mean_max=49, std_min=0))
        self.assertFalse(is_patch_valid(patch_arr, mean_min=0, mean_max=255, std_min=11))


class TestNormalizePageHeight(unittest.TestCase):
    def test_downscale_preserves_aspect_ratio_and_uses_inter_area(self):
        img = np.full((200, 100), 128, dtype=np.uint8)
        with patch("preprocess_pages.cv2.resize", wraps=cv2.resize) as mock_resize:
            out = normalize_page_height(img, target_height=100)
        self.assertEqual(out.shape, (100, 50))
        self.assertEqual(mock_resize.call_args.kwargs.get("interpolation"), cv2.INTER_AREA)

    def test_upscale_preserves_aspect_ratio_and_uses_inter_cubic(self):
        img = np.full((100, 80), 128, dtype=np.uint8)
        with patch("preprocess_pages.cv2.resize", wraps=cv2.resize) as mock_resize:
            out = normalize_page_height(img, target_height=150)
        self.assertEqual(out.shape, (150, 120))
        self.assertEqual(mock_resize.call_args.kwargs.get("interpolation"), cv2.INTER_CUBIC)

    def test_passthrough_when_none_or_matching_height(self):
        img = np.full((120, 80), 64, dtype=np.uint8)
        self.assertIs(normalize_page_height(img, target_height=None), img)
        self.assertIs(normalize_page_height(img, target_height=120), img)

    def test_narrow_downscale_clamps_width_to_one(self):
        img = np.full((1000, 2), 128, dtype=np.uint8)
        out = normalize_page_height(img, target_height=10)
        self.assertEqual(out.shape, (10, 1))

    def test_invalid_target_height_raises_value_error(self):
        img = np.full((100, 100), 128, dtype=np.uint8)
        for bad_h in (0, -1, -1440):
            with self.subTest(target_height=bad_h), self.assertRaises(ValueError):
                normalize_page_height(img, target_height=bad_h)


class TestParsePageFilename(unittest.TestCase):
    def test_standard_name(self):
        self.assertEqual(parse_page_filename("001_005.png"), ("001", "005"))

    def test_extra_underscores_splits_on_last(self):
        self.assertEqual(parse_page_filename("ch_001_page_005.jpg"), ("ch_001_page", "005"))

    def test_no_underscore_fallback(self):
        self.assertEqual(parse_page_filename("cover.webp"), ("000", "cover"))


class TestProcessPage(unittest.TestCase):
    def test_unreadable_file_returns_zero_stats(self):
        with tempfile.TemporaryDirectory() as tmp:
            out_dir = os.path.join(tmp, "out")
            os.makedirs(out_dir)

            missing_stats = process_page(os.path.join(tmp, "does_not_exist.png"), out_dir, "S", "001", "001")
            self.assertEqual(missing_stats, {"extracted": 0, "saved": 0, "filtered": 0, "skipped": 0, "rejected_page": 0})

            corrupt_path = os.path.join(tmp, "corrupt.png")
            with open(corrupt_path, "wb") as f:
                f.write(b"not a valid image")
            corrupt_stats = process_page(corrupt_path, out_dir, "S", "001", "002")
            self.assertEqual(corrupt_stats, {"extracted": 0, "saved": 0, "filtered": 0, "skipped": 0, "rejected_page": 0})
            self.assertEqual(os.listdir(out_dir), [])

    def test_min_dim_rejection(self):
        with tempfile.TemporaryDirectory() as tmp:
            src_path = os.path.join(tmp, "small.png")
            out_dir = os.path.join(tmp, "out")
            os.makedirs(out_dir)
            cv2.imwrite(src_path, _make_stripe_block(PATCH_SIZE, 80, 180))

            stats = process_page(src_path, out_dir, "S", "001", "001", min_dim=PATCH_SIZE + 1)
            self.assertEqual(stats, {"extracted": 0, "saved": 0, "filtered": 0, "skipped": 0, "rejected_page": 1})
            self.assertEqual(os.listdir(out_dir), [])

    def test_max_aspect_ratio_rejection(self):
        with tempfile.TemporaryDirectory() as tmp:
            src_path = os.path.join(tmp, "tall.png")
            out_dir = os.path.join(tmp, "out")
            os.makedirs(out_dir)
            img = np.full((1200, 512), 128, dtype=np.uint8)  # aspect ratio 2.34375
            cv2.imwrite(src_path, img)

            stats = process_page(src_path, out_dir, "S", "001", "001", max_aspect_ratio=2.2)
            self.assertEqual(stats, {"extracted": 0, "saved": 0, "filtered": 0, "skipped": 0, "rejected_page": 1})
            self.assertEqual(os.listdir(out_dir), [])

    def test_variance_ranked_capping_and_filtered_count(self):
        with tempfile.TemporaryDirectory() as tmp:
            src_path = os.path.join(tmp, "page.png")
            out_dir = os.path.join(tmp, "out")
            os.makedirs(out_dir)

            # 2x2 grid of non-overlapping PATCH_SIZE blocks (stride=PATCH_SIZE)
            canvas = np.empty((PATCH_SIZE * 2, PATCH_SIZE * 2), dtype=np.uint8)
            canvas[:PATCH_SIZE, :PATCH_SIZE] = _make_stripe_block(PATCH_SIZE, 120, 136)  # std=8 (filtered)
            canvas[:PATCH_SIZE, PATCH_SIZE:] = _make_stripe_block(PATCH_SIZE, 48, 208)  # std=80 (rank 2)
            canvas[PATCH_SIZE:, :PATCH_SIZE] = _make_stripe_block(PATCH_SIZE, 98, 158)  # std=30 (dropped by cap)
            canvas[PATCH_SIZE:, PATCH_SIZE:] = _make_stripe_block(PATCH_SIZE, 8, 248)  # std=120 (rank 1)
            cv2.imwrite(src_path, canvas)

            stats = process_page(
                src_path,
                out_dir,
                "Series",
                "001",
                "002",
                stride=PATCH_SIZE,
                max_patches_per_page=2,
            )
            self.assertEqual(stats, {"extracted": 4, "saved": 2, "filtered": 2, "skipped": 0, "rejected_page": 0})
            self.assertEqual(
                sorted(os.listdir(out_dir)),
                ["Series_001_002_r00_c01.png", "Series_001_002_r01_c01.png"],
            )

    def test_tie_breaking_by_row_col_and_skip_existing(self):
        with tempfile.TemporaryDirectory() as tmp:
            src_path = os.path.join(tmp, "ties.png")
            out_dir = os.path.join(tmp, "out")
            os.makedirs(out_dir)

            tile = _make_stripe_block(PATCH_SIZE, 64, 192)
            canvas = np.tile(tile, (2, 2))
            cv2.imwrite(src_path, canvas)

            first = process_page(
                src_path,
                out_dir,
                "Series",
                "010",
                "003",
                stride=PATCH_SIZE,
                max_patches_per_page=2,
            )
            self.assertEqual(first, {"extracted": 4, "saved": 2, "filtered": 2, "skipped": 0, "rejected_page": 0})
            expected_files = ["Series_010_003_r00_c00.png", "Series_010_003_r00_c01.png"]
            self.assertEqual(sorted(os.listdir(out_dir)), expected_files)

            sentinel_path = os.path.join(out_dir, expected_files[0])
            with open(sentinel_path, "wb") as f:
                f.write(b"sentinel")

            second = process_page(
                src_path,
                out_dir,
                "Series",
                "010",
                "003",
                stride=PATCH_SIZE,
                max_patches_per_page=2,
            )
            self.assertEqual(second, {"extracted": 4, "saved": 0, "filtered": 2, "skipped": 2, "rejected_page": 0})
            with open(sentinel_path, "rb") as f:
                self.assertEqual(f.read(), b"sentinel")


class TestWalkRawDir(unittest.TestCase):
    def _touch(self, path):
        os.makedirs(os.path.dirname(path), exist_ok=True)
        with open(path, "wb") as f:
            f.write(b"")

    def test_sorted_traversal_extension_and_artist_filtering(self):
        with tempfile.TemporaryDirectory() as tmp:
            # Stray top-level and artist-level files (must be ignored)
            self._touch(os.path.join(tmp, "README.md"))
            self._touch(os.path.join(tmp, "Artist_B", "notes.txt"))

            # Valid and invalid files across unsorted creation order
            self._touch(os.path.join(tmp, "Artist_B", "Series_2", "002_002.webp"))
            self._touch(os.path.join(tmp, "Artist_B", "Series_2", "001_001.PNG"))
            self._touch(os.path.join(tmp, "Artist_B", "Series_2", "meta.json"))
            self._touch(os.path.join(tmp, "Artist_B", "Series_1", "001_001.jpeg"))
            self._touch(os.path.join(tmp, "Artist_B", "Series_1", "ignore.bmp"))
            self._touch(os.path.join(tmp, "Artist_A", "Series_Z", "001_001.jpg"))

            all_items = list(walk_raw_dir(tmp))
            self.assertEqual(
                [(artist, series, os.path.basename(path)) for artist, series, path in all_items],
                [
                    ("Artist_A", "Series_Z", "001_001.jpg"),
                    ("Artist_B", "Series_1", "001_001.jpeg"),
                    ("Artist_B", "Series_2", "001_001.PNG"),
                    ("Artist_B", "Series_2", "002_002.webp"),
                ],
            )

            # artist_filter replaces spaces with underscores
            filtered = list(walk_raw_dir(tmp, artist_filter="Artist B"))
            self.assertEqual(
                [(artist, series, os.path.basename(path)) for artist, series, path in filtered],
                [
                    ("Artist_B", "Series_1", "001_001.jpeg"),
                    ("Artist_B", "Series_2", "001_001.PNG"),
                    ("Artist_B", "Series_2", "002_002.webp"),
                ],
            )

            self.assertEqual(list(walk_raw_dir(tmp, artist_filter="Unknown Artist")), [])


if __name__ == "__main__":
    unittest.main()
