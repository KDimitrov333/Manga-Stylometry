"""Fetch strictly QC-filtered monochrome expansion pages from MangaDex (Giganto Maxia + Junji Ito)."""

from __future__ import annotations

import json
import sys
import time
from pathlib import Path

import cv2
import numpy as np
import requests

API_BASE = "https://api.mangadex.org"
DELAY = 0.22
_last_ts = 0.0

RAW_DIR = Path("/home/matrim112/AUBG/Deep Learning/code/Manga-Stylometry/data/raw")
MIN_DIM = 800
MAX_AR = 2.2
CHROMA_MAX = 5000.0

PLAN = [
    ("Kentaro_Miura", "Giganto_Maxia", 200),
    ("Junji_Ito", "Uzumaki", 420),
    ("Junji_Ito", "Tomie", 200),
    ("Junji_Ito", "Hellstar_Remina", 160),
]


def api_get(url: str, params: dict | None = None, timeout: float = 25.0) -> requests.Response | None:
    global _last_ts
    full = f"{API_BASE}{url}" if url.startswith("/") else url
    for attempt in range(3):
        elapsed = time.time() - _last_ts
        if elapsed < DELAY:
            time.sleep(DELAY - elapsed)
        _last_ts = time.time()
        try:
            r = requests.get(full, params=params, timeout=timeout)
            if r.status_code == 200:
                return r
            if r.status_code in (429, 500, 502, 503):
                time.sleep(2 ** (attempt + 1))
                continue
            return None
        except requests.RequestException:
            time.sleep(2 ** (attempt + 1))
    return None


def list_best_chapters(manga_id: str) -> list[dict]:
    raw: list[dict] = []
    offset = 0
    while offset < 1000:
        r = api_get(
            f"/manga/{manga_id}/feed",
            params={
                "limit": 100,
                "offset": offset,
                "order[chapter]": "asc",
                "contentRating[]": ["safe", "suggestive", "erotica", "pornographic"],
            },
        )
        if not r:
            break
        j = r.json()
        batch = j.get("data", [])
        if not batch:
            break
        raw.extend(batch)
        offset += 100
        if offset >= j.get("total", 0):
            break

    best: dict[str, dict] = {}
    for ch in raw:
        attrs = ch.get("attributes", {})
        if attrs.get("externalUrl"):
            continue
        num = attrs.get("chapter")
        pages = attrs.get("pages") or 0
        if num is None or pages < 8:
            continue
        lang = attrs.get("translatedLanguage", "")
        score = (1 if lang == "en" else 0, pages)
        if num not in best or score > best[num]["_score"]:
            best[num] = {"id": ch["id"], "chapter": str(num).replace("/", "-"), "pages": pages, "_score": score}

    return sorted(best.values(), key=lambda c: float(c["chapter"]) if c["chapter"].replace(".", "", 1).isdigit() else 1e9)


def main() -> None:
    probe_path = Path("/home/matrim112/AUBG/Deep Learning/code/Manga-Stylometry/data/expansion_probe.json")
    probe = json.loads(probe_path.read_text())
    id_map = {
        (e["artist"].replace(" ", "_"), e["query"].replace(" ", "_")): e["manga_id"]
        for e in probe
        if e.get("manga_id")
    }

    summary = {}
    for artist, series, budget in PLAN:
        mid = id_map.get((artist, series))
        if not mid:
            print(f"[SKIP] No manga_id for {artist}/{series}", flush=True)
            continue
        out_dir = RAW_DIR / artist / series
        out_dir.mkdir(parents=True, exist_ok=True)
        existing = len([f for f in out_dir.iterdir() if f.is_file()])
        if existing >= int(budget * 0.85):
            print(f"[CACHED] {artist}/{series}: {existing} pages", flush=True)
            summary[f"{artist}/{series}"] = {"saved": existing, "filtered": 0, "failed": 0}
            continue

        chs = list_best_chapters(mid)
        # Pick evenly spaced chapters across entire series until budget is reached
        if not chs:
            continue
        step = max(1, len(chs) // max(1, min(len(chs), max(4, budget // 28))))
        ordered = chs[::step] + [c for c in chs if c not in chs[::step]]

        saved = existing
        filtered = 0
        failed = 0
        print(f"\n=== Fetching {artist}/{series} (target={budget} pp, avail_ch={len(chs)}) ===", flush=True)
        for ch in ordered:
            if saved >= budget:
                break
            r = api_get(f"/at-home/server/{ch['id']}")
            if not r:
                failed += 1
                continue
            j = r.json()
            base = j.get("baseUrl", "")
            cdata = j.get("chapter", {})
            h = cdata.get("hash", "")
            files = cdata.get("data", [])
            if not base or not h or not files:
                failed += 1
                continue

            ch_saved = 0
            for idx, fn in enumerate(files):
                if saved >= budget:
                    break
                ext = Path(fn).suffix.lower() or ".png"
                dst = out_dir / f"{ch['chapter']}_{idx:03d}{ext}"
                if dst.exists():
                    ch_saved += 1
                    continue
                ir = api_get(f"{base}/data/{h}/{fn}", timeout=25.0)
                if not ir:
                    failed += 1
                    continue
                arr = np.frombuffer(ir.content, dtype=np.uint8)
                img = cv2.imdecode(arr, cv2.IMREAD_COLOR)
                if img is None:
                    failed += 1
                    continue
                hh, ww = img.shape[:2]
                if min(hh, ww) < MIN_DIM or (hh / max(ww, 1)) > MAX_AR:
                    filtered += 1
                    continue
                hsv = cv2.cvtColor(img, cv2.COLOR_BGR2HSV)
                if float(max(np.var(hsv[:, :, 1]), np.var(hsv[:, :, 0]))) > CHROMA_MAX:
                    filtered += 1
                    continue
                dst.write_bytes(ir.content)
                saved += 1
                ch_saved += 1
            print(f"  ch {ch['chapter']}: +{ch_saved} (total={saved}, filt={filtered}, fail={failed})", flush=True)

        summary[f"{artist}/{series}"] = {"saved": saved, "filtered": filtered, "failed": failed}

    out = Path("/home/matrim112/AUBG/Deep Learning/code/Manga-Stylometry/data/expansion_download_summary.json")
    out.write_text(json.dumps(summary, indent=2) + "\n")
    print("\nDONE:", json.dumps(summary, indent=2), flush=True)


if __name__ == "__main__":
    sys.exit(main() or 0)
