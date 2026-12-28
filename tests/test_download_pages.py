import json
import os
import sys
import tempfile
import unittest
from unittest import mock

import cv2
import numpy as np

REPO_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
HELPER_DIR = os.path.join(REPO_ROOT, "helper_scripts")
if HELPER_DIR not in sys.path:
    sys.path.insert(0, HELPER_DIR)

import download_pages
from config import CHROMA_THRESHOLD, MIN_RESOLUTION, RAW_DIR


def _encode_png(img):
    ok, buf = cv2.imencode(".png", img)
    assert ok
    return buf.tobytes()


def _make_grayscale_img(height=MIN_RESOLUTION, width=MIN_RESOLUTION):
    return np.full((height, width, 3), 128, dtype=np.uint8)


def _make_colored_img(height=MIN_RESOLUTION, width=MIN_RESOLUTION):
    img = np.zeros((height, width, 3), dtype=np.uint8)
    half = width // 2
    img[:, :half] = (255, 0, 0)  # vivid blue in BGR (S=255)
    img[:, half:] = (255, 255, 255)  # white (S=0) -> saturation variance > CHROMA_THRESHOLD
    return img


def _make_log():
    return {
        "chapters": {},
        "stats": {"total_downloaded": 0, "total_filtered": 0, "total_failed": 0},
    }


def _make_chapter_info(chapter_id="ch-1", chapter_num="1"):
    return {"id": chapter_id, "chapter_num": chapter_num}


class _FakeClient:
    def __init__(self, server_payload, images=None):
        self.server_payload = server_payload
        self.images = images or {}
        self.get_calls = []
        self.download_calls = []

    def get(self, path):
        self.get_calls.append(path)
        return self.server_payload

    def download_image(self, url):
        self.download_calls.append(url)
        return self.images.get(url)


class TestHelpers(unittest.TestCase):
    def test_is_too_small_boundary(self):
        self.assertTrue(download_pages.is_too_small(np.zeros((MIN_RESOLUTION - 1, MIN_RESOLUTION, 3), dtype=np.uint8)))
        self.assertTrue(download_pages.is_too_small(np.zeros((MIN_RESOLUTION, MIN_RESOLUTION - 1, 3), dtype=np.uint8)))
        self.assertFalse(download_pages.is_too_small(np.zeros((MIN_RESOLUTION, MIN_RESOLUTION, 3), dtype=np.uint8)))

    def test_is_colored_page(self):
        self.assertFalse(download_pages.is_colored_page(_make_grayscale_img(100, 100)))
        colored = _make_colored_img(100, 100)
        hsv = cv2.cvtColor(colored, cv2.COLOR_BGR2HSV)
        self.assertGreater(
            max(float(np.var(hsv[:, :, 1])), float(np.var(hsv[:, :, 0]))),
            CHROMA_THRESHOLD,
        )
        self.assertTrue(download_pages.is_colored_page(colored))

    def test_get_chapter_dir_replaces_spaces(self):
        expected = os.path.join(RAW_DIR, "Kentaro_Miura", "Berserk_Vol_1")
        self.assertEqual(download_pages.get_chapter_dir("Kentaro Miura", "Berserk Vol 1"), expected)

    def test_is_chapter_complete(self):
        log = {
            "chapters": {
                "done": {"status": "complete"},
                "part": {"status": "partial"},
                "fail": {"status": "failed"},
            }
        }
        self.assertTrue(download_pages.is_chapter_complete("done", log))
        self.assertFalse(download_pages.is_chapter_complete("part", log))
        self.assertFalse(download_pages.is_chapter_complete("fail", log))
        self.assertFalse(download_pages.is_chapter_complete("missing", log))
        self.assertFalse(download_pages.is_chapter_complete("missing", {}))


class TestSaveLog(unittest.TestCase):
    def test_save_log_with_bare_filename_no_dirname(self):
        log = _make_log()
        with tempfile.TemporaryDirectory() as tmpdir:
            cwd = os.getcwd()
            os.chdir(tmpdir)
            try:
                with mock.patch.object(download_pages, "DOWNLOAD_LOG_PATH", "download_log.json"):
                    download_pages.save_log(log)
                with open(os.path.join(tmpdir, "download_log.json")) as f:
                    self.assertEqual(json.load(f), log)
            finally:
                os.chdir(cwd)

    def test_save_log_creates_parent_directory(self):
        log = _make_log()
        with tempfile.TemporaryDirectory() as tmpdir:
            target = os.path.join(tmpdir, "nested", "dir", "download_log.json")
            with mock.patch.object(download_pages, "DOWNLOAD_LOG_PATH", target):
                download_pages.save_log(log)
            with open(target) as f:
                self.assertEqual(json.load(f), log)


class TestDownloadChapter(unittest.TestCase):
    def test_skips_already_complete_chapter(self):
        client = _FakeClient({"baseUrl": "https://img.example", "chapter": {"hash": "abc", "data": ["1.png"]}})
        log = _make_log()
        log["chapters"]["ch-1"] = {"status": "complete", "pages_saved": 5, "pages_filtered": 0, "pages_failed": 0}
        with tempfile.TemporaryDirectory() as tmpdir:
            download_pages.download_chapter(client, _make_chapter_info("ch-1", "1"), tmpdir, log)
        self.assertEqual(client.get_calls, [])
        self.assertEqual(client.download_calls, [])

    def test_malformed_server_payloads_record_failed_without_crashing(self):
        bad_payloads = [
            None,
            {},
            "not-a-dict",
            {"chapter": {"hash": "abc", "data": ["1.png"]}},  # missing baseUrl
            {"baseUrl": "", "chapter": {"hash": "abc", "data": ["1.png"]}},
            {"baseUrl": "   ", "chapter": {"hash": "abc", "data": ["1.png"]}},
            {"baseUrl": 123, "chapter": {"hash": "abc", "data": ["1.png"]}},
            {"baseUrl": "https://img.example"},  # missing chapter
            {"baseUrl": "https://img.example", "chapter": "bad"},  # non-dict chapter
            {"baseUrl": "https://img.example", "chapter": {"data": ["1.png"]}},  # missing hash
            {"baseUrl": "https://img.example", "chapter": {"hash": "", "data": ["1.png"]}},
            {"baseUrl": "https://img.example", "chapter": {"hash": "   ", "data": ["1.png"]}},
            {"baseUrl": "https://img.example", "chapter": {"hash": 42, "data": ["1.png"]}},
            {"baseUrl": "https://img.example", "chapter": {"hash": "abc"}},  # missing data
            {"baseUrl": "https://img.example", "chapter": {"hash": "abc", "data": "1.png"}},  # non-list data
        ]
        for idx, payload in enumerate(bad_payloads):
            with self.subTest(idx=idx, payload=payload):
                client = _FakeClient(payload)
                log = _make_log()
                with tempfile.TemporaryDirectory() as tmpdir:
                    download_pages.download_chapter(client, _make_chapter_info(f"ch-{idx}", "1"), tmpdir, log)
                self.assertEqual(log["chapters"][f"ch-{idx}"]["status"], "failed")
                self.assertEqual(log["stats"]["total_failed"], 1)
                self.assertEqual(client.download_calls, [])

    def test_partial_failure_sets_partial_status_and_allows_resume(self):
        base = "https://img.example"
        valid_bytes = _encode_png(_make_grayscale_img())
        payload = {"baseUrl": base, "chapter": {"hash": "h1", "data": ["p0.png", "p1.png"]}}
        images = {
            f"{base}/data/h1/p0.png": valid_bytes,
            f"{base}/data/h1/p1.png": None,
        }
        client = _FakeClient(payload, images)
        log = _make_log()
        with tempfile.TemporaryDirectory() as tmpdir:
            download_pages.download_chapter(client, _make_chapter_info("ch-1", "1"), tmpdir, log)
            self.assertEqual(log["chapters"]["ch-1"]["status"], "partial")
            self.assertEqual(log["chapters"]["ch-1"]["pages_saved"], 1)
            self.assertEqual(log["chapters"]["ch-1"]["pages_failed"], 1)
            self.assertEqual(
                log["stats"],
                {"total_downloaded": 1, "total_filtered": 0, "total_failed": 1},
            )
            self.assertFalse(download_pages.is_chapter_complete("ch-1", log))

            # Resume run succeeds on the failed page and marks chapter complete
            images[f"{base}/data/h1/p1.png"] = valid_bytes
            download_pages.download_chapter(client, _make_chapter_info("ch-1", "1"), tmpdir, log)
            self.assertEqual(log["chapters"]["ch-1"]["status"], "complete")
            self.assertEqual(log["chapters"]["ch-1"]["pages_saved"], 2)
            self.assertEqual(log["chapters"]["ch-1"]["pages_failed"], 0)
            self.assertEqual(
                log["stats"],
                {"total_downloaded": 2, "total_filtered": 0, "total_failed": 0},
            )
            self.assertTrue(download_pages.is_chapter_complete("ch-1", log))

    def test_all_pages_failed_sets_failed_status(self):
        base = "https://img.example"
        payload = {"baseUrl": base, "chapter": {"hash": "h1", "data": ["p0.png", "p1.png"]}}
        client = _FakeClient(payload, {})
        log = _make_log()
        with tempfile.TemporaryDirectory() as tmpdir:
            download_pages.download_chapter(client, _make_chapter_info("ch-1", "1"), tmpdir, log)
        self.assertEqual(log["chapters"]["ch-1"]["status"], "failed")
        self.assertEqual(log["chapters"]["ch-1"]["pages_saved"], 0)
        self.assertEqual(log["chapters"]["ch-1"]["pages_failed"], 2)
        self.assertEqual(log["stats"]["total_failed"], 2)
        self.assertFalse(download_pages.is_chapter_complete("ch-1", log))

    def test_page_filtering_and_existing_file_handling(self):
        base = "https://img.example"
        payload = {
            "baseUrl": base,
            "chapter": {
                "hash": "h1",
                "data": ["small.png", "color.png", "corrupt.png", "valid.png", "existing.png"],
            },
        }
        images = {
            f"{base}/data/h1/small.png": _encode_png(_make_grayscale_img(100, 100)),
            f"{base}/data/h1/color.png": _encode_png(_make_colored_img()),
            f"{base}/data/h1/corrupt.png": b"not-an-image",
            f"{base}/data/h1/valid.png": _encode_png(_make_grayscale_img()),
            f"{base}/data/h1/existing.png": _encode_png(_make_grayscale_img()),
        }
        client = _FakeClient(payload, images)
        log = _make_log()
        with tempfile.TemporaryDirectory() as tmpdir:
            existing_path = os.path.join(tmpdir, "2_004.png")
            with open(existing_path, "wb") as f:
                f.write(b"already-here")

            download_pages.download_chapter(client, _make_chapter_info("ch-2", "2"), tmpdir, log)

            self.assertFalse(os.path.exists(os.path.join(tmpdir, "2_000.png")))
            self.assertFalse(os.path.exists(os.path.join(tmpdir, "2_001.png")))
            self.assertFalse(os.path.exists(os.path.join(tmpdir, "2_002.png")))
            self.assertTrue(os.path.exists(os.path.join(tmpdir, "2_003.png")))
            with open(existing_path, "rb") as f:
                self.assertEqual(f.read(), b"already-here")

        self.assertNotIn(f"{base}/data/h1/existing.png", client.download_calls)
        entry = log["chapters"]["ch-2"]
        self.assertEqual(entry["status"], "partial")
        self.assertEqual(entry["pages_saved"], 2)
        self.assertEqual(entry["pages_filtered"], 2)
        self.assertEqual(entry["pages_failed"], 1)
        self.assertEqual(log["stats"], {"total_downloaded": 2, "total_filtered": 2, "total_failed": 1})

    def test_resume_recomputes_stats_across_filtered_server_errors_and_multiple_chapters(self):
        base = "https://img.example"
        valid_bytes = _encode_png(_make_grayscale_img())
        small_bytes = _encode_png(_make_grayscale_img(100, 100))
        payload1 = {"baseUrl": base, "chapter": {"hash": "h1", "data": ["p0.png"]}}
        payload2 = {"baseUrl": base, "chapter": {"hash": "h2", "data": ["p0.png", "p1.png", "p2.png"]}}
        log = _make_log()

        with tempfile.TemporaryDirectory() as tmpdir:
            # First chapter completes normally
            client1 = _FakeClient(payload1, {f"{base}/data/h1/p0.png": valid_bytes})
            download_pages.download_chapter(client1, _make_chapter_info("ch-1", "1"), tmpdir, log)
            self.assertEqual(log["stats"], {"total_downloaded": 1, "total_filtered": 0, "total_failed": 0})

            # Second chapter fails twice at the at-home server, should only count once
            bad_client = _FakeClient(None)
            download_pages.download_chapter(bad_client, _make_chapter_info("ch-2", "2"), tmpdir, log)
            download_pages.download_chapter(bad_client, _make_chapter_info("ch-2", "2"), tmpdir, log)
            self.assertEqual(log["stats"], {"total_downloaded": 1, "total_filtered": 0, "total_failed": 1})

            # Second chapter then partially succeeds (1 saved, 1 filtered, 1 failed)
            images2 = {
                f"{base}/data/h2/p0.png": valid_bytes,
                f"{base}/data/h2/p1.png": small_bytes,
                f"{base}/data/h2/p2.png": None,
            }
            client2 = _FakeClient(payload2, images2)
            download_pages.download_chapter(client2, _make_chapter_info("ch-2", "2"), tmpdir, log)
            self.assertEqual(log["stats"], {"total_downloaded": 2, "total_filtered": 1, "total_failed": 1})

            # Second chapter resumes and succeeds on p2
            images2[f"{base}/data/h2/p2.png"] = valid_bytes
            download_pages.download_chapter(client2, _make_chapter_info("ch-2", "2"), tmpdir, log)
            self.assertEqual(log["stats"], {"total_downloaded": 3, "total_filtered": 1, "total_failed": 0})

    def test_chapter_num_sanitization_prevents_path_errors_and_traversal(self):
        base = "https://img.example"
        valid_bytes = _encode_png(_make_grayscale_img())
        payload = {"baseUrl": base, "chapter": {"hash": "h1", "data": ["p0.png"]}}
        images = {f"{base}/data/h1/p0.png": valid_bytes}

        cases = [
            ("ch-slash", "1/2", "1-2_000.png"),
            ("ch-dot", "1.5", "1.5_000.png"),
            ("ch-backslash", r"1\2", None),
            ("ch-traversal", "../escape", None),
            ("ch-dotdot", "..", None),
        ]
        for chapter_id, chapter_num, expected_name in cases:
            with self.subTest(chapter_num=chapter_num), tempfile.TemporaryDirectory() as outer_dir:
                chapter_dir = os.path.join(outer_dir, "chapter")
                client = _FakeClient(payload, images)
                log = _make_log()
                download_pages.download_chapter(client, _make_chapter_info(chapter_id, chapter_num), chapter_dir, log)
                self.assertEqual(log["chapters"][chapter_id]["status"], "complete")
                self.assertEqual(log["chapters"][chapter_id]["pages_saved"], 1)
                entries = os.listdir(chapter_dir)
                self.assertEqual(len(entries), 1)
                self.assertNotIn("/", entries[0])
                self.assertNotIn("\\", entries[0])
                self.assertNotIn("..", entries[0])
                saved_path = os.path.join(chapter_dir, entries[0])
                self.assertTrue(os.path.isfile(saved_path))
                self.assertEqual(
                    os.path.commonpath([os.path.realpath(chapter_dir), os.path.realpath(saved_path)]),
                    os.path.realpath(chapter_dir),
                )
                if expected_name is not None:
                    self.assertEqual(entries[0], expected_name)

    def test_atomic_write_and_empty_existing_file_redownload(self):
        base = "https://img.example"
        valid_bytes = _encode_png(_make_grayscale_img())
        payload = {"baseUrl": base, "chapter": {"hash": "h1", "data": ["p0.png"]}}
        images = {f"{base}/data/h1/p0.png": valid_bytes}

        # 1) Failed write/replace must not leave out_path or stray temp files behind
        with tempfile.TemporaryDirectory() as tmpdir:
            client = _FakeClient(payload, images)
            log = _make_log()
            with mock.patch("download_pages.os.replace", side_effect=OSError("disk full")), self.assertRaises(OSError):
                download_pages.download_chapter(client, _make_chapter_info("ch-err", "1"), tmpdir, log)
            self.assertEqual(os.listdir(tmpdir), [])

        # 2) Pre-existing 0-byte truncated file must be re-downloaded atomically
        with tempfile.TemporaryDirectory() as tmpdir:
            out_path = os.path.join(tmpdir, "1_000.png")
            with open(out_path, "wb"):
                pass
            self.assertEqual(os.path.getsize(out_path), 0)

            client = _FakeClient(payload, images)
            log = _make_log()
            with mock.patch("download_pages.os.replace", wraps=os.replace) as spy_replace:
                download_pages.download_chapter(client, _make_chapter_info("ch-trunc", "1"), tmpdir, log)
            self.assertEqual(spy_replace.call_count, 1)
            self.assertEqual(client.download_calls, [f"{base}/data/h1/p0.png"])
            with open(out_path, "rb") as f:
                self.assertEqual(f.read(), valid_bytes)
            self.assertEqual(os.listdir(tmpdir), ["1_000.png"])


if __name__ == "__main__":
    unittest.main()
