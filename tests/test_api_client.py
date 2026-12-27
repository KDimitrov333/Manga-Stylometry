import io
import os
import sys
import unittest
from contextlib import redirect_stdout
from unittest.mock import MagicMock, call, patch

import requests

REPO_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
HELPER_DIR = os.path.join(REPO_ROOT, "helper_scripts")
if HELPER_DIR not in sys.path:
    sys.path.insert(0, HELPER_DIR)

import api_client
from api_client import DEFAULT_TIMEOUT, MangaDexClient


def _make_response(
    status_code, json_data=None, json_side_effect=None, text="", content=b""
):
    resp = MagicMock()
    resp.status_code = status_code
    resp.text = text
    resp.content = content
    if json_side_effect is not None:
        resp.json.side_effect = json_side_effect
    else:
        resp.json.return_value = json_data
    return resp


class TestMangaDexClientGet(unittest.TestCase):
    def setUp(self):
        self.client = MangaDexClient()

    @patch("api_client.time.sleep")
    @patch("api_client.requests.get")
    def test_get_forwards_default_timeout_and_returns_valid_json(
        self, mock_get, mock_sleep
    ):
        payload = {"result": "ok", "data": [{"id": "1"}]}
        mock_get.return_value = _make_response(200, json_data=payload)

        with patch.object(self.client, "_rate_limit"):
            result = self.client.get("/manga", params={"title": "Berserk"})

        self.assertEqual(result, payload)
        mock_get.assert_called_once_with(
            f"{api_client.API_BASE}/manga",
            params={"title": "Berserk"},
            timeout=DEFAULT_TIMEOUT,
        )
        mock_sleep.assert_not_called()

    @patch("api_client.time.sleep")
    @patch("api_client.requests.get")
    def test_get_forwards_custom_timeout_and_absolute_url(self, mock_get, mock_sleep):
        client = MangaDexClient(timeout=7.5)
        mock_get.return_value = _make_response(200, json_data={"ok": True})

        with patch.object(client, "_rate_limit"):
            result = client.get("https://example.invalid/custom")

        self.assertEqual(result, {"ok": True})
        mock_get.assert_called_once_with(
            "https://example.invalid/custom",
            params=None,
            timeout=7.5,
        )
        mock_sleep.assert_not_called()

    @patch("api_client.time.sleep")
    @patch("api_client.requests.get")
    def test_get_200_invalid_json_returns_none_without_retry(
        self, mock_get, mock_sleep
    ):
        mock_get.return_value = _make_response(
            200,
            json_side_effect=ValueError("Expecting value: line 1 column 1"),
        )
        stdout = io.StringIO()

        with patch.object(self.client, "_rate_limit"), redirect_stdout(stdout):
            result = self.client.get("/manga")

        self.assertIsNone(result)
        self.assertEqual(mock_get.call_count, 1)
        mock_sleep.assert_not_called()
        self.assertIn("Invalid JSON", stdout.getvalue())

    @patch("api_client.time.sleep")
    @patch("api_client.requests.get")
    def test_get_4xx_non_json_body_does_not_retry_and_prints_text(
        self, mock_get, mock_sleep
    ):
        mock_get.return_value = _make_response(
            404,
            json_side_effect=ValueError("not json"),
            text="Not Found Plaintext",
        )
        stdout = io.StringIO()

        with patch.object(self.client, "_rate_limit"), redirect_stdout(stdout):
            result = self.client.get("/missing")

        self.assertIsNone(result)
        self.assertEqual(mock_get.call_count, 1)
        mock_sleep.assert_not_called()
        self.assertIn("Not Found Plaintext", stdout.getvalue())

    @patch("api_client.time.sleep")
    @patch("api_client.requests.get")
    def test_get_4xx_json_body_does_not_retry(self, mock_get, mock_sleep):
        mock_get.return_value = _make_response(
            400,
            json_data={"errors": [{"detail": "bad param"}]},
        )
        stdout = io.StringIO()

        with patch.object(self.client, "_rate_limit"), redirect_stdout(stdout):
            result = self.client.get("/bad")

        self.assertIsNone(result)
        self.assertEqual(mock_get.call_count, 1)
        mock_sleep.assert_not_called()
        self.assertIn("bad param", stdout.getvalue())

    @patch("api_client.requests.get")
    def test_get_4xx_does_not_swallow_keyboard_interrupt(self, mock_get):
        mock_get.return_value = _make_response(
            403,
            json_side_effect=KeyboardInterrupt("user cancel"),
        )
        stdout = io.StringIO()

        with (
            patch.object(self.client, "_rate_limit"),
            redirect_stdout(stdout),
            self.assertRaises(KeyboardInterrupt),
        ):
            self.client.get("/forbidden")

    @patch("api_client.RETRY_MAX", 3)
    @patch("api_client.time.sleep")
    @patch("api_client.requests.get")
    def test_get_429_retries_without_final_backoff(self, mock_get, mock_sleep):
        mock_get.return_value = _make_response(429)
        stdout = io.StringIO()

        with (
            patch.object(self.client, "_rate_limit"),
            patch.object(
                self.client, "_backoff", wraps=self.client._backoff
            ) as mock_backoff,
            redirect_stdout(stdout),
        ):
            result = self.client.get("/rate-limited")

        self.assertIsNone(result)
        self.assertEqual(mock_get.call_count, 3)
        self.assertEqual(mock_backoff.call_args_list, [call(0), call(1)])
        expected_sleeps = [
            call(min(api_client.BACKOFF_BASE**1, api_client.BACKOFF_MAX)),
            call(min(api_client.BACKOFF_BASE**2, api_client.BACKOFF_MAX)),
        ]
        self.assertEqual(mock_sleep.call_args_list, expected_sleeps)

    @patch("api_client.RETRY_MAX", 3)
    @patch("api_client.time.sleep")
    @patch("api_client.requests.get")
    def test_get_5xx_retries_without_final_backoff(self, mock_get, mock_sleep):
        mock_get.return_value = _make_response(503)
        stdout = io.StringIO()

        with (
            patch.object(self.client, "_rate_limit"),
            patch.object(
                self.client, "_backoff", wraps=self.client._backoff
            ) as mock_backoff,
            redirect_stdout(stdout),
        ):
            result = self.client.get("/server-error")

        self.assertIsNone(result)
        self.assertEqual(mock_get.call_count, 3)
        self.assertEqual(mock_backoff.call_args_list, [call(0), call(1)])
        self.assertEqual(mock_sleep.call_count, 2)

    @patch("api_client.RETRY_MAX", 3)
    @patch("api_client.time.sleep")
    @patch("api_client.requests.get")
    def test_get_request_exception_retries_without_final_backoff(
        self, mock_get, mock_sleep
    ):
        mock_get.side_effect = requests.Timeout("timed out")
        stdout = io.StringIO()

        with (
            patch.object(self.client, "_rate_limit"),
            patch.object(
                self.client, "_backoff", wraps=self.client._backoff
            ) as mock_backoff,
            redirect_stdout(stdout),
        ):
            result = self.client.get("/timeout")

        self.assertIsNone(result)
        self.assertEqual(mock_get.call_count, 3)
        self.assertEqual(mock_backoff.call_args_list, [call(0), call(1)])
        self.assertEqual(mock_sleep.call_count, 2)

    @patch("api_client.RETRY_MAX", 3)
    @patch("api_client.time.sleep")
    @patch("api_client.requests.get")
    def test_get_succeeds_after_transient_error(self, mock_get, mock_sleep):
        mock_get.side_effect = [
            _make_response(502),
            _make_response(200, json_data={"recovered": True}),
        ]
        stdout = io.StringIO()

        with (
            patch.object(self.client, "_rate_limit"),
            patch.object(
                self.client, "_backoff", wraps=self.client._backoff
            ) as mock_backoff,
            redirect_stdout(stdout),
        ):
            result = self.client.get("/flaky")

        self.assertEqual(result, {"recovered": True})
        self.assertEqual(mock_get.call_count, 2)
        self.assertEqual(mock_backoff.call_args_list, [call(0)])
        self.assertEqual(mock_sleep.call_count, 1)


class TestMangaDexClientDownloadImage(unittest.TestCase):
    def setUp(self):
        self.client = MangaDexClient(timeout=12.0)

    @patch("api_client.time.sleep")
    @patch("api_client.requests.get")
    def test_download_image_forwards_timeout_and_returns_bytes(
        self, mock_get, mock_sleep
    ):
        mock_get.return_value = _make_response(200, content=b"\x89PNGdata")

        with patch.object(self.client, "_rate_limit"):
            data = self.client.download_image("https://cdn.invalid/page1.png")

        self.assertEqual(data, b"\x89PNGdata")
        mock_get.assert_called_once_with("https://cdn.invalid/page1.png", timeout=12.0)
        mock_sleep.assert_not_called()

    @patch("api_client.RETRY_MAX", 3)
    @patch("api_client.time.sleep")
    @patch("api_client.requests.get")
    def test_download_image_retries_retryable_status_without_final_backoff(
        self, mock_get, mock_sleep
    ):
        for status_code in (429, 500, 502, 503):
            mock_get.reset_mock()
            mock_sleep.reset_mock()
            mock_get.return_value = _make_response(status_code)

            with (
                self.subTest(status_code=status_code),
                patch.object(self.client, "_rate_limit"),
                patch.object(
                    self.client, "_backoff", wraps=self.client._backoff
                ) as mock_backoff,
            ):
                result = self.client.download_image("https://cdn.invalid/retry.png")
                self.assertIsNone(result)
                self.assertEqual(mock_get.call_count, 3)
                self.assertEqual(mock_backoff.call_args_list, [call(0), call(1)])
                self.assertEqual(mock_sleep.call_count, 2)

    @patch("api_client.RETRY_MAX", 3)
    @patch("api_client.time.sleep")
    @patch("api_client.requests.get")
    def test_download_image_retries_request_exception_without_final_backoff(
        self, mock_get, mock_sleep
    ):
        mock_get.side_effect = requests.ConnectionError("reset")
        stdout = io.StringIO()

        with (
            patch.object(self.client, "_rate_limit"),
            patch.object(
                self.client, "_backoff", wraps=self.client._backoff
            ) as mock_backoff,
            redirect_stdout(stdout),
        ):
            result = self.client.download_image("https://cdn.invalid/broken.png")

        self.assertIsNone(result)
        self.assertEqual(mock_get.call_count, 3)
        self.assertEqual(mock_backoff.call_args_list, [call(0), call(1)])
        self.assertEqual(mock_sleep.call_count, 2)

    @patch("api_client.RETRY_MAX", 3)
    @patch("api_client.time.sleep")
    @patch("api_client.requests.get")
    def test_download_image_succeeds_after_transient_error(self, mock_get, mock_sleep):
        mock_get.side_effect = [
            _make_response(429),
            _make_response(200, content=b"ok-bytes"),
        ]

        with (
            patch.object(self.client, "_rate_limit"),
            patch.object(
                self.client, "_backoff", wraps=self.client._backoff
            ) as mock_backoff,
        ):
            result = self.client.download_image("https://cdn.invalid/flaky.png")

        self.assertEqual(result, b"ok-bytes")
        self.assertEqual(mock_get.call_count, 2)
        self.assertEqual(mock_backoff.call_args_list, [call(0)])
        self.assertEqual(mock_sleep.call_count, 1)

    @patch("api_client.time.sleep")
    @patch("api_client.requests.get")
    def test_download_image_non_retryable_4xx_returns_none_immediately(
        self, mock_get, mock_sleep
    ):
        mock_get.return_value = _make_response(404)

        with patch.object(self.client, "_rate_limit"):
            result = self.client.download_image("https://cdn.invalid/missing.png")

        self.assertIsNone(result)
        self.assertEqual(mock_get.call_count, 1)
        mock_sleep.assert_not_called()


if __name__ == "__main__":
    unittest.main()
