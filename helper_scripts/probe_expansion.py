"""Probe MangaDex API for clean monochrome expansion candidates with strict QC."""

from __future__ import annotations

import json
import sys
import time
from pathlib import Path

import cv2
import numpy as np
import requests

API_BASE = "https://api.mangadex.org"
DELAY = 0.28
_last_ts = 0.0


def api_get(path_or_url: str, params: dict | None = None, timeout: float = 20.0) -> requests.Response | None:
    global _last_ts
    url = f"{API_BASE}{path_or_url}" if path_or_url.startswith("/") else path_or_url
    for attempt in range(3):
        elapsed = time.time() - _last_ts
        if elapsed < DELAY:
            time.sleep(DELAY - elapsed)
        _last_ts = time.time()
        try:
            r = requests.get(url, params=params, timeout=timeout)
            if r.status_code == 200:
                return r
            if r.status_code in (429, 500, 502, 503):
                time.sleep(2 ** (attempt + 1))
                continue
            print(f"  [HTTP {r.status_code}] {path_or_url}", flush=True)
            return None
        except requests.RequestException as exc:
            print(f"  [ERR] {path_or_url}: {exc}", flush=True)
            time.sleep(2 ** (attempt + 1))
    return None


def find_manga(title: str, expected_author_substr: str) -> tuple[str | None, str | None, str | None]:
    r = api_get("/manga", params={"title": title, "limit": 10, "includes[]": ["author", "artist"]})
    if not r:
        return None, None, None
    data = r.json().get("data", [])
    needle = expected_author_substr.lower()
    for entry in data:
        rels = entry.get("relationships", [])
        names = [
            str(rel.get("attributes", {}).get("name", ""))
            for rel in rels
            if rel.get("type") in ("author", "artist")
        ]
        if not any(needle in n.lower() for n in names):
            continue
        titles = entry.get("attributes", {}).get("title", {})
        main_title = titles.get("en") or next(iter(titles.values()), title)
        alt_all = [t.lower() for t in titles.values()]
        for alt in entry.get("attributes", {}).get("altTitles", []):
            alt_all.extend(t.lower() for t in alt.values())
        if any(title.lower() == t for t in alt_all) or any(title.lower() in t for t in alt_all):
            return entry["id"], main_title, ", ".join(sorted(set(names)))
    return None, None, None


def get_chapters(manga_id: str) -> list[dict]:
    chapters: list[dict] = []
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
        payload = r.json()
        batch = payload.get("data", [])
        if not batch:
            break
        chapters.extend(batch)
        offset += 100
        if offset >= payload.get("total", 0):
            break

    # Deduplicate by chapter number (prefer English, then highest page count, no externalUrl)
    best: dict[str, dict] = {}
    for ch in chapters:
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
            best[num] = {
                "id": ch["id"],
                "chapter": num,
                "pages": pages,
                "lang": lang,
                "_score": score,
            }
    return sorted(best.values(), key=lambda c: (float(c["chapter"]) if c["chapter"].replace(".", "", 1).isdigit() else 1e9))


def sample_chapter_qc(chapter_id: str) -> dict:
    r = api_get(f"/at-home/server/{chapter_id}")
    if not r:
        return {"ok": False, "reason": "no_at_home"}
    j = r.json()
    base = j.get("baseUrl", "")
    ch = j.get("chapter", {})
    h = ch.get("hash", "")
    files = ch.get("data", [])
    if not base or not h or len(files) < 5:
        return {"ok": False, "reason": "too_few_files"}
    # Sample 3 interior pages
    idxs = [len(files) // 4, len(files) // 2, (3 * len(files)) // 4]
    stats = []
    for idx in idxs:
        fn = files[idx]
        ir = api_get(f"{base}/data/{h}/{fn}", timeout=20.0)
        if not ir:
            continue
        arr = np.frombuffer(ir.content, dtype=np.uint8)
        img = cv2.imdecode(arr, cv2.IMREAD_COLOR)
        if img is None:
            continue
        h_px, w_px = img.shape[:2]
        hsv = cv2.cvtColor(img, cv2.COLOR_BGR2HSV)
        chroma = float(max(np.var(hsv[:, :, 1]), np.var(hsv[:, :, 0])))
        ext = Path(fn).suffix.lower()
        stats.append({"w": w_px, "h": h_px, "ext": ext, "chroma": round(chroma, 1), "ar": round(h_px / max(w_px, 1), 2)})
    if not stats:
        return {"ok": False, "reason": "decode_failed"}
    return {"ok": True, "samples": stats}


CANDIDATES = [
    ("Kentaro Miura", "Miura", "Giganto Maxia"),
    ("Takehiko Inoue", "Inoue", "Vagabond"),
    ("Takehiko Inoue", "Inoue", "Real"),
    ("Takehiko Inoue", "Inoue", "Slam Dunk"),
    ("Junji Ito", "Ito", "Uzumaki"),
    ("Junji Ito", "Ito", "Tomie"),
    ("Junji Ito", "Ito", "Gyo"),
    ("Junji Ito", "Ito", "Remina"),
    ("Makoto Yukimura", "Yukimura", "Vinland Saga"),
    ("Makoto Yukimura", "Yukimura", "Planetes"),
    ("Hirohiko Araki", "Araki", "Steel Ball Run"),
    ("Hirohiko Araki", "Araki", "JoJolion"),
]


def main() -> None:
    report = []
    for artist, needle, title in CANDIDATES:
        mid, resolved_title, rel_names = find_manga(title, needle)
        if not mid:
            print(f"[MISS] {artist} — {title}", flush=True)
            report.append({"artist": artist, "query": title, "found": False})
            continue
        chs = get_chapters(mid)
        total_pages = sum(c["pages"] for c in chs)
        qc = sample_chapter_qc(chs[len(chs) // 2]["id"]) if chs else {"ok": False, "reason": "no_chapters"}
        entry = {
            "artist": artist,
            "query": title,
            "title": resolved_title,
            "manga_id": mid,
            "relations": rel_names,
            "num_chapters": len(chs),
            "total_pages": total_pages,
            "qc": qc,
        }
        report.append(entry)
        print(f"[OK] {artist} — {resolved_title}: {len(chs)} ch, {total_pages} pp | qc={qc}", flush=True)

    out = Path("/home/matrim112/AUBG/Deep Learning/code/Manga-Stylometry/data/expansion_probe.json")
    out.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(f"Saved probe report to {out}")


if __name__ == "__main__":
    sys.exit(main() or 0)
