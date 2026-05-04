import os

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
PROJECT_ROOT = os.path.abspath(os.path.join(SCRIPT_DIR, ".."))
DATA_DIR = os.path.join(PROJECT_ROOT, "data")
RAW_DIR = os.path.join(DATA_DIR, "raw")
MANIFEST_PATH = os.path.join(DATA_DIR, "manifest.json")
DOWNLOAD_LOG_PATH = os.path.join(DATA_DIR, "download_log.json")
PROCESSED_DIR = os.path.join(DATA_DIR, "processed")

API_BASE = "https://api.mangadex.org"
REQUEST_DELAY = 0.25  # 4 req/s, safely under MangaDex 5 req/s limit
RETRY_MAX = 3
BACKOFF_BASE = 2  # seconds, doubles each retry
BACKOFF_MAX = 60

TARGET_PAGES_PER_ARTIST = 2000
TEMPORAL_BANDS = 3
MIN_RESOLUTION = 800  # minimum short-side dimension in pixels
CHROMA_THRESHOLD = 5000  # saturation variance above this = colored page

PATCH_SIZE = 512
PATCH_STRIDE = 256
PATCH_MEAN_MAX = 240
PATCH_MEAN_MIN = 15
PATCH_STD_MIN = 10
PATCH_INPAINT_MAX_RATIO = 0.40
BUBBLE_MIN_AREA = 2000
BUBBLE_SOLIDITY_MIN = 0.7
BUBBLE_INTENSITY_THRESH = 245
INPAINT_RADIUS = 5

TARGETS = {
    "Kentaro Miura": {
        "author_id": "5863578d-4e4f-4b57-b64d-1dd45a893cb0",
        "primary": ["Berserk"],
        "secondary": ["Duranki"],
    },
    "Tatsuki Fujimoto": {
        "author_id": "f85a5b93-3c87-4c61-9032-07ceacbb9e64",
        "primary": ["Chainsaw Man", "Fire Punch"],
        "secondary": ["Tatsuki Fujimoto Short Story Collection", "Look Back"],
    },
    "Naoki Urasawa": {
        "author_id": "508631f5-09de-4ae1-87ed-4b6179254ca1",
        "primary": ["Monster", "20th Century Boys"],
        "secondary": ["Pluto", "Billy Bat"],
    },
    "Yusuke Murata": {
        "author_id": "47cd4e57-3fc4-4d76-97e4-b3933a5b05ef",
        "primary": ["One-Punch Man", "Eyeshield 21"],
        "secondary": [],
    },
}
