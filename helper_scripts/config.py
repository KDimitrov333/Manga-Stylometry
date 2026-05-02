import os

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
PROJECT_ROOT = os.path.abspath(os.path.join(SCRIPT_DIR, ".."))
DATA_DIR = os.path.join(PROJECT_ROOT, "data")
RAW_DIR = os.path.join(DATA_DIR, "raw")
MANIFEST_PATH = os.path.join(DATA_DIR, "manifest.json")
DOWNLOAD_LOG_PATH = os.path.join(DATA_DIR, "download_log.json")

API_BASE = "https://api.mangadex.org"
REQUEST_DELAY = 0.25  # 4 req/s, safely under MangaDex 5 req/s limit
RETRY_MAX = 3
BACKOFF_BASE = 2  # seconds, doubles each retry
BACKOFF_MAX = 60

TARGET_PAGES_PER_ARTIST = 1000
TEMPORAL_BANDS = 3
MIN_RESOLUTION = 1200  # minimum short-side dimension in pixels
CHROMA_THRESHOLD = 500  # saturation variance above this = colored page

TARGETS = {
    "Kentaro Miura": {
        "primary": ["Berserk"],
        "secondary": ["Gigantomakhia", "Duranki", "Japan"],
    },
    "Tatsuki Fujimoto": {
        "primary": ["Chainsaw Man", "Fire Punch"],
        "secondary": ["Tatsuki Fujimoto Short Story Collection", "Look Back"],
    },
    "Naoki Urasawa": {
        "primary": ["Monster", "20th Century Boys"],
        "secondary": ["Pluto", "Billy Bat"],
    },
    "Yusuke Murata": {
        "primary": ["One-Punch Man", "Eyeshield 21"],
        "secondary": [],
    },
}
