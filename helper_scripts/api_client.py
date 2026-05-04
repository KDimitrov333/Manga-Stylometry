import time
import requests
from config import API_BASE, REQUEST_DELAY, RETRY_MAX, BACKOFF_BASE, BACKOFF_MAX


class MangaDexClient:
    def __init__(self):
        self._last_request_time = 0

    def _rate_limit(self):
        now = time.time()
        elapsed = now - self._last_request_time
        if elapsed < REQUEST_DELAY:
            time.sleep(REQUEST_DELAY - elapsed)
        self._last_request_time = time.time()

    def get(self, path, params=None):
        url = f"{API_BASE}{path}" if path.startswith("/") else path

        for attempt in range(RETRY_MAX):
            self._rate_limit()
            try:
                response = requests.get(url, params=params)
            except requests.RequestException as e:
                print(f"  [!] Network error on {path}: {e}")
                self._backoff(attempt)
                continue

            if response.status_code == 200:
                return response.json()

            if response.status_code == 429:
                print(f"  [!] Rate limited. Backing off...")
                self._backoff(attempt)
                continue

            if response.status_code >= 500:
                print(f"  [!] Server error {response.status_code} on {path}")
                self._backoff(attempt)
                continue

            # 4xx (not 429) — don't retry
            print(f"  [!] Client error {response.status_code} on {path}")
            try:
                print(f"      Body: {response.json()}")
            except:
                print(f"      Body: {response.text}")
            return None

        print(f"  [!] Failed after {RETRY_MAX} attempts: {path}")
        return None

    def _backoff(self, attempt):
        delay = min(BACKOFF_BASE ** (attempt + 1), BACKOFF_MAX)
        time.sleep(delay)

    def download_image(self, url):
        for attempt in range(RETRY_MAX):
            self._rate_limit()
            try:
                response = requests.get(url)
            except requests.RequestException as e:
                print(f"  [!] Network error downloading image: {e}")
                self._backoff(attempt)
                continue

            if response.status_code == 200:
                return response.content

            if response.status_code in (429, 500, 502, 503):
                self._backoff(attempt)
                continue

            return None

        return None
