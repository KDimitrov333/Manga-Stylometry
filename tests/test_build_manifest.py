import os
import sys
import unittest

REPO_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
HELPER_DIR = os.path.join(REPO_ROOT, "helper_scripts")
if HELPER_DIR not in sys.path:
    sys.path.insert(0, HELPER_DIR)

from build_manifest import (
    allocate_page_budget,
    deduplicate_chapters,
    sample_chapters_by_band,
)


def _chapter(ch_id, num, pages):
    return {"id": ch_id, "attributes": {"chapter": num, "pages": pages}}


class _FlakyPagesDict(dict):
    """Returns initial pages on first .get('pages') and None afterwards."""

    def __init__(self, chapter, initial_pages):
        super().__init__(chapter=chapter, pages=initial_pages)
        self._page_reads = 0

    def get(self, key, default=None):
        if key == "pages":
            self._page_reads += 1
            if self._page_reads == 1:
                return super().get(key, default)
            return None
        return super().get(key, default)


class TestDeduplicateChapters(unittest.TestCase):
    def test_skips_none_chapter_and_zero_or_none_pages(self):
        chapters = [
            _chapter("none-ch", None, 20),
            _chapter("zero-p", "1", 0),
            _chapter("none-p", "2", None),
            {"id": "missing-p", "attributes": {"chapter": "3"}},
            _chapter("valid", "4", 15),
        ]
        result = deduplicate_chapters(chapters)
        self.assertEqual([c["id"] for c in result], ["valid"])

    def test_keeps_chapter_with_most_pages(self):
        chapters = [
            _chapter("a-small", "1", 10),
            _chapter("a-large", "1", 25),
            _chapter("a-none", "1", None),
        ]
        result = deduplicate_chapters(chapters)
        self.assertEqual(len(result), 1)
        self.assertEqual(result[0]["id"], "a-large")

    def test_none_stored_pages_does_not_raise_type_error(self):
        chapters = [
            {"id": "stored-flaky", "attributes": _FlakyPagesDict("1", 5)},
            _chapter("replacement", "1", 18),
        ]
        result = deduplicate_chapters(chapters)
        self.assertEqual(len(result), 1)
        self.assertEqual(result[0]["id"], "replacement")

    def test_sort_key_orders_empty_and_non_numeric_last_and_preserves_zero(self):
        chapters = [
            _chapter("empty", "", 10),
            _chapter("ws", "   ", 10),
            _chapter("extra", "omake", 10),
            _chapter("ch10", "10", 10),
            _chapter("ch2", "2", 10),
            _chapter("ch1.5", "1.5", 10),
            _chapter("ch0", "0", 10),
        ]
        result = deduplicate_chapters(chapters)
        ids = [c["id"] for c in result]
        self.assertEqual(ids[:4], ["ch0", "ch1.5", "ch2", "ch10"])
        self.assertEqual(set(ids[4:]), {"empty", "ws", "extra"})

    def test_empty_string_chapter_does_not_sort_before_chapter_two(self):
        chapters = [
            _chapter("ch2", "2", 12),
            _chapter("empty", "", 12),
        ]
        result = deduplicate_chapters(chapters)
        self.assertEqual([c["id"] for c in result], ["ch2", "empty"])

    def test_missing_chapter_key_in_sort_key_handled(self):
        # Verify deduplicate_chapters handles missing "pages" alongside valid entries
        chapters = [
            _chapter("ch1", "1", None),
            _chapter("ch1-ok", "1", 22),
            _chapter("ch0", "0", 8),
        ]
        result = deduplicate_chapters(chapters)
        self.assertEqual([c["id"] for c in result], ["ch0", "ch1-ok"])


class TestSampleChaptersByBand(unittest.TestCase):
    def test_non_positive_bands_raises_value_error(self):
        chapters = [_chapter("1", "1", 10)]
        with self.assertRaises(ValueError):
            sample_chapters_by_band(chapters, target_pages=30, bands=0)
        with self.assertRaises(ValueError):
            sample_chapters_by_band(chapters, target_pages=30, bands=-3)
        with self.assertRaises(ValueError):
            sample_chapters_by_band([], target_pages=30, bands=0)

    def test_non_positive_target_pages_returns_empty(self):
        chapters = [_chapter(str(i), str(i), 10) for i in range(1, 7)]
        self.assertEqual(sample_chapters_by_band(chapters, target_pages=0, bands=3), [])
        self.assertEqual(sample_chapters_by_band(chapters, target_pages=-50, bands=3), [])

    def test_empty_chapters_returns_empty(self):
        self.assertEqual(sample_chapters_by_band([], target_pages=100, bands=3), [])

    def test_three_band_labels_and_skips_empty_pages(self):
        chapters = [
            _chapter("c1", "1", 0),
            _chapter("c2", "2", 20),
            _chapter("c3", "3", None),
            _chapter("c4", "4", 20),
            _chapter("c5", "5", 20),
            _chapter("c6", "6", 20),
        ]
        selected = sample_chapters_by_band(chapters, target_pages=60, bands=3)
        self.assertEqual([c["band"] for c in selected], ["early", "mid", "late"])
        self.assertEqual([c["id"] for c in selected], ["c2", "c4", "c5"])

    def test_custom_band_count_labels(self):
        chapters = [_chapter(str(i), str(i), 15) for i in range(1, 5)]
        selected = sample_chapters_by_band(chapters, target_pages=30, bands=2)
        self.assertEqual([c["band"] for c in selected], ["band_0", "band_1"])


class TestAllocatePageBudget(unittest.TestCase):
    def test_non_positive_budget_returns_all_zeros(self):
        series = {
            "A": {"available_pages": 500, "is_primary": True},
            "B": {"available_pages": 300, "is_primary": False},
        }
        self.assertEqual(allocate_page_budget(series, 0), {"A": 0, "B": 0})
        self.assertEqual(allocate_page_budget(series, -100), {"A": 0, "B": 0})

    def test_empty_series_returns_empty_dict(self):
        self.assertEqual(allocate_page_budget({}, 1000), {})

    def test_redistributes_unused_budget_to_primary_first(self):
        series = {
            "P1": {"available_pages": 100, "is_primary": True},
            "P2": {"available_pages": 1000, "is_primary": True},
            "S1": {"available_pages": 1000, "is_primary": False},
        }
        # primary_budget=800 (400 each), P1 capped at 100 leaving 300 unused -> P2 gets 700
        # secondary_budget=200 -> S1 gets 200
        alloc = allocate_page_budget(series, 1000)
        self.assertEqual(alloc, {"P1": 100, "P2": 700, "S1": 200})

    def test_redistributes_to_secondary_when_primary_saturated(self):
        series = {
            "P1": {"available_pages": 200, "is_primary": True},
            "S1": {"available_pages": 1000, "is_primary": False},
        }
        # primary_budget=800, P1 capped at 200; secondary_budget=200 -> S1 initially 200
        # remaining 600 must flow to uncapped secondary S1 -> total 1000
        alloc = allocate_page_budget(series, 1000)
        self.assertEqual(alloc, {"P1": 200, "S1": 800})
        self.assertEqual(sum(alloc.values()), 1000)

    def test_redistributes_across_multiple_uncapped_secondary_series(self):
        series = {
            "P1": {"available_pages": 100, "is_primary": True},
            "S1": {"available_pages": 300, "is_primary": False},
            "S2": {"available_pages": 700, "is_primary": False},
        }
        alloc = allocate_page_budget(series, 1000)
        self.assertEqual(alloc["P1"], 100)
        self.assertEqual(sum(alloc.values()), 1000)
        for name, pages in alloc.items():
            self.assertGreaterEqual(pages, 0)
            self.assertLessEqual(pages, series[name]["available_pages"])

    def test_all_secondary_splits_evenly(self):
        series = {
            "S1": {"available_pages": 500, "is_primary": False},
            "S2": {"available_pages": 100, "is_primary": False},
        }
        alloc = allocate_page_budget(series, 400)
        self.assertEqual(alloc, {"S1": 300, "S2": 100})

    def test_secondary_with_zero_available_pages(self):
        series = {
            "P1": {"available_pages": 1000, "is_primary": True},
            "S1": {"available_pages": 0, "is_primary": False},
        }
        alloc = allocate_page_budget(series, 500)
        self.assertEqual(alloc, {"P1": 500, "S1": 0})

    def test_never_exceeds_total_available_or_budget(self):
        series = {
            "P1": {"available_pages": 50, "is_primary": True},
            "P2": {"available_pages": 60, "is_primary": True},
            "S1": {"available_pages": 70, "is_primary": False},
            "S2": {"available_pages": 80, "is_primary": False},
        }
        alloc = allocate_page_budget(series, 1000)
        self.assertEqual(alloc, {"P1": 50, "P2": 60, "S1": 70, "S2": 80})

        alloc_tight = allocate_page_budget(series, 101)
        self.assertLessEqual(sum(alloc_tight.values()), 101)
        for name, pages in alloc_tight.items():
            self.assertGreaterEqual(pages, 0)
            self.assertLessEqual(pages, series[name]["available_pages"])


if __name__ == "__main__":
    unittest.main()
