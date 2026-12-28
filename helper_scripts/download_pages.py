import contextlib
import json
import os
import tempfile

import cv2
import numpy as np
from api_client import MangaDexClient
from config import (
    CHROMA_THRESHOLD,
    DOWNLOAD_LOG_PATH,
    MANIFEST_PATH,
    MIN_RESOLUTION,
    RAW_DIR,
)


def is_colored_page(img):
    hsv = cv2.cvtColor(img, cv2.COLOR_BGR2HSV)
    sat_variance = float(np.var(hsv[:, :, 1]))
    hue_variance = float(np.var(hsv[:, :, 0]))
    return max(sat_variance, hue_variance) > CHROMA_THRESHOLD


def is_too_small(img):
    min_dim = min(img.shape[0], img.shape[1])
    return min_dim < MIN_RESOLUTION


def get_chapter_dir(artist, series_title):
    artist_clean = artist.replace(" ", "_")
    series_clean = series_title.replace(" ", "_")
    return os.path.join(RAW_DIR, artist_clean, series_clean)


def is_chapter_complete(chapter_id, log):
    chapter_log = log.get("chapters", {}).get(chapter_id, {})
    return chapter_log.get("status") == "complete"


def load_log():
    if os.path.exists(DOWNLOAD_LOG_PATH):
        with open(DOWNLOAD_LOG_PATH) as f:
            return json.load(f)
    return {"chapters": {}, "stats": {"total_downloaded": 0, "total_filtered": 0, "total_failed": 0}}


def save_log(log):
    parent_dir = os.path.dirname(DOWNLOAD_LOG_PATH)
    if parent_dir:
        os.makedirs(parent_dir, exist_ok=True)
    with open(DOWNLOAD_LOG_PATH, "w") as f:
        json.dump(log, f, indent=2)


def _sanitize_chapter_num(chapter_num):
    sanitized = str(chapter_num).replace("/", "-").replace("\\", "-").replace("\x00", "")
    while ".." in sanitized:
        sanitized = sanitized.replace("..", "-")
    return sanitized.strip() or "unknown"


def _atomic_write_bytes(path, data):
    parent_dir = os.path.dirname(path) or "."
    fd, tmp_path = tempfile.mkstemp(dir=parent_dir, prefix=".tmp_", suffix=".part")
    try:
        with os.fdopen(fd, "wb") as f:
            f.write(data)
            f.flush()
            os.fsync(f.fileno())
        os.replace(tmp_path, path)
    except BaseException:
        with contextlib.suppress(OSError):
            os.unlink(tmp_path)
        raise


def _recompute_stats(log):
    total_downloaded = 0
    total_filtered = 0
    total_failed = 0
    for entry in log.get("chapters", {}).values():
        if "pages_saved" in entry or "pages_filtered" in entry or "pages_failed" in entry:
            total_downloaded += entry.get("pages_saved", 0)
            total_filtered += entry.get("pages_filtered", 0)
            total_failed += entry.get("pages_failed", 0)
        elif entry.get("status") == "failed":
            total_failed += 1
    log["stats"] = {
        "total_downloaded": total_downloaded,
        "total_filtered": total_filtered,
        "total_failed": total_failed,
    }


def download_chapter(client, chapter_info, chapter_dir, log):
    chapter_id = chapter_info["id"]
    chapter_num = chapter_info["chapter_num"]
    safe_chapter_num = _sanitize_chapter_num(chapter_num)

    if is_chapter_complete(chapter_id, log):
        return

    os.makedirs(chapter_dir, exist_ok=True)

    # Get image server info
    data = client.get(f"/at-home/server/{chapter_id}")
    if not data or not isinstance(data, dict):
        log["chapters"][chapter_id] = {"status": "failed", "reason": "at-home server error"}
        _recompute_stats(log)
        return

    base_url = data.get("baseUrl")
    chapter_data = data.get("chapter")
    if not isinstance(base_url, str) or not base_url.strip() or not isinstance(chapter_data, dict):
        log["chapters"][chapter_id] = {"status": "failed", "reason": "malformed at-home server response"}
        _recompute_stats(log)
        return

    chapter_hash = chapter_data.get("hash")
    filenames = chapter_data.get("data")
    if not isinstance(chapter_hash, str) or not chapter_hash.strip() or not isinstance(filenames, list):
        log["chapters"][chapter_id] = {"status": "failed", "reason": "malformed at-home server response"}
        _recompute_stats(log)
        return

    pages_saved = 0
    pages_filtered = 0
    pages_failed = 0

    for page_idx, filename in enumerate(filenames):
        ext = os.path.splitext(filename)[1] or ".png"
        out_path = os.path.join(chapter_dir, f"{safe_chapter_num}_{page_idx:03d}{ext}")

        if os.path.isfile(out_path) and os.path.getsize(out_path) > 0:
            pages_saved += 1
            continue

        img_url = f"{base_url}/data/{chapter_hash}/{filename}"
        img_bytes = client.download_image(img_url)

        if img_bytes is None:
            pages_failed += 1
            continue

        # Decode image for filtering
        img_array = np.frombuffer(img_bytes, dtype=np.uint8)
        img = cv2.imdecode(img_array, cv2.IMREAD_COLOR)

        if img is None:
            pages_failed += 1
            continue

        if is_too_small(img):
            pages_filtered += 1
            continue

        if is_colored_page(img):
            pages_filtered += 1
            continue

        # Write image to disk atomically so interrupted runs never leave truncated pages
        _atomic_write_bytes(out_path, img_bytes)
        pages_saved += 1

    if pages_failed == 0:
        status = "complete"
    elif pages_saved == 0:
        status = "failed"
    else:
        status = "partial"

    log["chapters"][chapter_id] = {
        "status": status,
        "pages_saved": pages_saved,
        "pages_filtered": pages_filtered,
        "pages_failed": pages_failed,
    }
    _recompute_stats(log)

    print(f"    Ch {chapter_num}: saved={pages_saved}, filtered={pages_filtered}, failed={pages_failed}")


def download_all():
    if not os.path.exists(MANIFEST_PATH):
        print(f"[!] Manifest not found at {MANIFEST_PATH}")
        print("    Run build_manifest.py first.")
        return

    with open(MANIFEST_PATH) as f:
        manifest = json.load(f)

    client = MangaDexClient()
    log = load_log()

    for artist, artist_data in manifest["artists"].items():
        print(f"\n{'='*50}")
        print(f"  Downloading: {artist}")
        print(f"{'='*50}")

        for series_title, series_data in artist_data["series"].items():
            print(f"\n  Series: {series_title}")
            chapter_dir = get_chapter_dir(artist, series_title)

            for chapter_info in series_data["chapters_selected"]:
                download_chapter(client, chapter_info, chapter_dir, log)
                save_log(log)  # Save after each chapter for resume safety

    print("\n\nDownload complete!")
    print(f"  Total pages saved: {log['stats']['total_downloaded']}")
    print(f"  Total pages filtered: {log['stats']['total_filtered']}")
    print(f"  Total pages failed: {log['stats']['total_failed']}")


if __name__ == "__main__":
    download_all()
