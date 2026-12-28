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
    fetch_all_chapters,
    sample_chapters_by_band,
    search_manga,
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

    def test_missing_chapter_key_skipped_without_key_error(self):
        chapters = [
            {"id": "missing-ch", "attributes": {"pages": 12}},
            _chapter("ch1", "1", 10),
        ]
        result = deduplicate_chapters(chapters)
        self.assertEqual([c["id"] for c in result], ["ch1"])

    def test_non_finite_chapter_numbers_sort_last_and_preserve_ordering(self):
        chapters = [
            _chapter("neg-inf", "-inf", 10),
            _chapter("nan-str", "nan", 10),
            _chapter("pos-inf", "inf", 10),
            _chapter("nan-flt", float("nan"), 10),
            _chapter("neg-inf-flt", float("-inf"), 10),
            _chapter("ch0", "0", 10),
            _chapter("ch1", "1", 10),
            _chapter("ch2", "2", 10),
        ]
        result = deduplicate_chapters(chapters)
        ids = [c["id"] for c in result]
        self.assertEqual(ids[:3], ["ch0", "ch1", "ch2"])
        self.assertEqual(
            set(ids[3:]),
            {"neg-inf", "nan-str", "pos-inf", "nan-flt", "neg-inf-flt"},
        )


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

    def test_bool_and_non_int_bands_raise_value_error(self):
        chapters = [_chapter("1", "1", 10)]
        for bad_bands in (True, False, 2.5, 3.0, "3", None):
            with self.subTest(bands=bad_bands), self.assertRaises(ValueError):
                sample_chapters_by_band(chapters, target_pages=10, bands=bad_bands)

    def test_target_pages_less_than_bands_returns_non_empty(self):
        chapters = [
            _chapter("c1", "1", 10),
            _chapter("c2", "2", 10),
            _chapter("c3", "3", 10),
        ]
        selected = sample_chapters_by_band(chapters, target_pages=2, bands=3)
        self.assertTrue(selected)
        self.assertGreaterEqual(sum(c["pages"] for c in selected), 2)

        # Even if early bands have 0-page chapters, should still find later valid chapter
        sparse_chapters = [
            _chapter("c1", "1", 0),
            _chapter("c2", "2", 0),
            _chapter("c3", "3", 10),
        ]
        sparse_selected = sample_chapters_by_band(
            sparse_chapters, target_pages=1, bands=3
        )
        self.assertEqual([c["id"] for c in sparse_selected], ["c3"])
        self.assertEqual(sparse_selected[0]["band"], "late")

        # Exact small-page case stops once target_pages is met
        tiny_chapters = [
            _chapter("t1", "1", 1),
            _chapter("t2", "2", 1),
            _chapter("t3", "3", 1),
        ]
        tiny_selected = sample_chapters_by_band(tiny_chapters, target_pages=2, bands=3)
        self.assertEqual([c["id"] for c in tiny_selected], ["t1", "t2"])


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

    def test_negative_available_pages_clamped_to_zero(self):
        series = {
            "P_neg": {"available_pages": -50, "is_primary": True},
            "P_ok": {"available_pages": 300, "is_primary": True},
            "S_neg": {"available_pages": -20, "is_primary": False},
            "S_ok": {"available_pages": 200, "is_primary": False},
        }
        alloc = allocate_page_budget(series, 400)
        self.assertLessEqual(sum(alloc.values()), 400)
        for name, info in series.items():
            self.assertGreaterEqual(alloc[name], 0)
            self.assertLessEqual(alloc[name], max(0, info["available_pages"]))
        self.assertEqual(alloc["P_neg"], 0)
        self.assertEqual(alloc["S_neg"], 0)
        self.assertEqual(alloc["P_ok"], 300)
        self.assertEqual(alloc["S_ok"], 100)
        # Ensure input dict is not mutated
        self.assertEqual(series["P_neg"]["available_pages"], -50)
        self.assertEqual(series["S_neg"]["available_pages"], -20)


class _MockClient:
    def __init__(self, handler):
        self._handler = handler
        self.calls = []

    def get(self, path, params=None):
        self.calls.append((path, dict(params) if params is not None else None))
        return self._handler(path, params or {})


class TestFetchAllChapters(unittest.TestCase):
    def test_handles_total_none_without_type_error(self):
        client = _MockClient(
            lambda path, params: {
                "data": [_chapter("c1", "1", 10)],
                "total": None,
            }
        )
        chapters = fetch_all_chapters(client, "manga-1")
        self.assertEqual([c["id"] for c in chapters], ["c1"])
        self.assertEqual(len(client.calls), 1)

    def test_paginates_until_total_reached(self):
        def handler(path, params):
            offset = params["offset"]
            if offset == 0:
                return {"data": [_chapter("c1", "1", 10)], "total": 150}
            return {"data": [_chapter("c2", "2", 12)], "total": 150}

        client = _MockClient(handler)
        chapters = fetch_all_chapters(client, "manga-1")
        self.assertEqual([c["id"] for c in chapters], ["c1", "c2"])
        self.assertEqual([c[1]["offset"] for c in client.calls], [0, 100])

    def test_stops_on_empty_or_none_response(self):
        client = _MockClient(lambda path, params: None)
        self.assertEqual(fetch_all_chapters(client, "manga-1"), [])

        client_empty = _MockClient(lambda path, params: {"data": [], "total": 50})
        self.assertEqual(fetch_all_chapters(client_empty, "manga-1"), [])


class TestSearchManga(unittest.TestCase):
    def test_checks_artists_exact_match_before_authors_fallback(self):
        def handler(path, params):
            if "authors[]" in params:
                return {
                    "data": [
                        {
                            "id": "author-fallback",
                            "attributes": {"title": {"en": "Different Work"}},
                        }
                    ]
                }
            if "artists[]" in params:
                return {
                    "data": [
                        {
                            "id": "artist-exact",
                            "attributes": {
                                "title": {"ja": "別のタイトル"},
                                "altTitles": [{"en": "Target Title"}],
                            },
                        }
                    ]
                }
            return {"data": []}

        client = _MockClient(handler)
        result = search_manga(client, "target title", author_id="creator-1")
        self.assertEqual(result, "artist-exact")

    def test_falls_back_to_first_author_result_when_no_exact_match_in_either_role(self):
        def handler(path, params):
            if "authors[]" in params:
                return {
                    "data": [
                        {
                            "id": "author-fallback",
                            "attributes": {"title": {"en": "Other A"}},
                        }
                    ]
                }
            if "artists[]" in params:
                return {
                    "data": [
                        {
                            "id": "artist-fallback",
                            "attributes": {"title": {"en": "Other B"}},
                        }
                    ]
                }
            return {"data": []}

        client = _MockClient(handler)
        result = search_manga(client, "target title", author_id="creator-1")
        self.assertEqual(result, "author-fallback")

    def test_skips_malformed_entries_without_dict_attributes_or_title(self):
        def handler(path, params):
            return {
                "data": [
                    "not-a-dict",
                    {"id": "missing-attrs"},
                    {"id": "bad-attrs", "attributes": None},
                    {"id": "missing-title", "attributes": {}},
                    {"id": "bad-title", "attributes": {"title": "not-a-dict"}},
                    {
                        "id": "good-match",
                        "attributes": {
                            "title": {"en": "Good Match", "ja": None},
                            "altTitles": ["bad-alt", {"en": "Alias"}],
                        },
                    },
                ]
            }

        client = _MockClient(handler)
        result = search_manga(client, "good match", author_id="creator-1")
        self.assertEqual(result, "good-match")

    def test_general_search_fallback_and_not_found(self):
        client_found = _MockClient(
            lambda path, params: {"data": [{"id": "general-1", "attributes": {}}]}
        )
        self.assertEqual(search_manga(client_found, "Something"), "general-1")

        client_empty = _MockClient(lambda path, params: {"data": []})
        self.assertIsNone(search_manga(client_empty, "Missing"))

        client_author_miss = _MockClient(lambda path, params: {"data": []})
        self.assertIsNone(
            search_manga(client_author_miss, "Missing", author_id="creator-1")
        )
        self.assertEqual(len(client_author_miss.calls), 3)


if __name__ == "__main__":
    unittest.main()
