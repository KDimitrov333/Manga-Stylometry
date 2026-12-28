import json
import math
import os
from datetime import UTC, datetime

from api_client import MangaDexClient
from config import (
    CHROMA_THRESHOLD,
    DATA_DIR,
    MANIFEST_PATH,
    MIN_RESOLUTION,
    TARGET_PAGES_PER_ARTIST,
    TARGETS,
    TEMPORAL_BANDS,
)


def search_manga(client, title, author_id=None):
    # Try with author filter first
    params = {"title": title, "limit": 10}
    if author_id:
        first_fallback_id = None
        target_title = title.lower()
        # We try author and artist separately to ensure we don't miss anything due to AND logic
        for role in ["authors[]", "artists[]"]:
            search_params = params.copy()
            search_params[role] = [author_id]
            data = client.get("/manga", params=search_params)
            entries = data.get("data") if isinstance(data, dict) else None
            if not entries:
                continue
            if first_fallback_id is None:
                for entry in entries:
                    if isinstance(entry, dict) and entry.get("id") is not None:
                        first_fallback_id = entry["id"]
                        break
            # Return the first one that matches the title
            for entry in entries:
                if not isinstance(entry, dict):
                    continue
                attrs = entry.get("attributes")
                if not isinstance(attrs, dict):
                    continue
                titles = attrs.get("title")
                if not isinstance(titles, dict):
                    continue
                alt_titles = attrs.get("altTitles") or []
                all_titles = [t.lower() for t in titles.values() if isinstance(t, str)]
                if isinstance(alt_titles, list):
                    for alt in alt_titles:
                        if isinstance(alt, dict):
                            all_titles.extend(
                                t.lower() for t in alt.values() if isinstance(t, str)
                            )
                if target_title in all_titles and entry.get("id") is not None:
                    return entry["id"]
        # Fallback to first matching author result if neither role had an exact title match
        if first_fallback_id is not None:
            return first_fallback_id

    # Fallback to general search
    data = client.get("/manga", params=params)
    entries = data.get("data") if isinstance(data, dict) else None
    if not entries:
        return None
    for entry in entries:
        if isinstance(entry, dict) and entry.get("id") is not None:
            return entry["id"]
    return None


def fetch_all_chapters(client, manga_id):
    chapters = []
    offset = 0
    limit = 100

    while True:
        params = {
            "limit": limit,
            "offset": offset,
            "order[chapter]": "asc",
            "contentRating[]": ["safe", "suggestive", "erotica", "pornographic"],
            # Removed language filter to maximize chapter availability
        }
        data = client.get(f"/manga/{manga_id}/feed", params=params)
        if not data or not data.get("data"):
            break

        chapters.extend(data["data"])
        total = data.get("total") or 0
        offset += limit
        if offset >= total or offset >= 10000:
            break

    return chapters


def deduplicate_chapters(chapters):
    best_per_number = {}
    for ch in chapters:
        num = ch["attributes"].get("chapter")
        if num is None:
            continue

        pages = ch["attributes"].get("pages", 0) or 0
        if pages == 0:
            continue

        if num not in best_per_number or pages > (
            best_per_number[num]["attributes"].get("pages") or 0
        ):
            best_per_number[num] = ch

    # Sort by chapter number (numeric where possible)
    def sort_key(ch):
        num = ch["attributes"].get("chapter")
        if num is None or (isinstance(num, str) and not num.strip()):
            return float("inf")
        try:
            val = float(num)
        except (ValueError, TypeError):
            return float("inf")
        return val if math.isfinite(val) else float("inf")

    return sorted(best_per_number.values(), key=sort_key)


def sample_chapters_by_band(chapters, target_pages, bands=3):
    if isinstance(bands, bool) or not isinstance(bands, int) or bands <= 0:
        raise ValueError(f"bands must be a positive int, got {bands!r}")
    if not chapters or target_pages <= 0:
        return []

    total_available = len(chapters)
    band_size = max(1, total_available // bands)
    pages_per_band = target_pages // bands
    small_target = pages_per_band == 0
    band_target = 1 if small_target else pages_per_band
    total_selected = 0

    selected = []

    for band_idx in range(bands):
        if small_target and total_selected >= target_pages:
            break
        band_start = band_idx * band_size
        band_end = band_start + band_size if band_idx < bands - 1 else total_available
        band_chapters = chapters[band_start:band_end]

        band_label = ["early", "mid", "late"][band_idx] if bands == 3 else f"band_{band_idx}"
        band_pages = 0

        for ch in band_chapters:
            if band_pages >= band_target:
                break
            pages = ch["attributes"].get("pages", 0) or 0
            if pages == 0:
                continue
            selected.append({
                "id": ch["id"],
                "chapter_num": ch["attributes"]["chapter"],
                "pages": pages,
                "band": band_label,
            })
            band_pages += pages
            total_selected += pages

    return selected


def allocate_page_budget(series_info, total_budget):
    if total_budget <= 0:
        return {name: 0 for name in series_info}

    available = {k: max(0, v["available_pages"]) for k, v in series_info.items()}

    # Primary series split the majority; secondary fills remainder
    primary = {k: v for k, v in series_info.items() if v["is_primary"]}
    secondary = {k: v for k, v in series_info.items() if not v["is_primary"]}

    if not primary:
        # All secondary — split evenly
        primary = secondary
        secondary = {}

    # Give primary 80% of budget, secondary 20%
    primary_budget = int(total_budget * 0.8) if secondary else total_budget
    secondary_budget = total_budget - primary_budget

    allocations = {}

    # Distribute primary budget evenly among primary series
    if primary:
        per_primary = primary_budget // len(primary)
        for name in primary:
            allocations[name] = min(per_primary, available[name])

    # Distribute secondary budget proportionally to available pages
    if secondary:
        total_secondary_available = sum(available[k] for k in secondary)
        for name in secondary:
            if total_secondary_available > 0:
                proportion = available[name] / total_secondary_available
                allocations[name] = min(int(secondary_budget * proportion), available[name])
            else:
                allocations[name] = 0

    # Redistribute any unused budget to uncapped primary first, then secondary
    used = sum(allocations.values())
    remaining = total_budget - used
    if remaining > 0:
        for name in list(primary) + list(secondary):
            can_add = max(0, available[name] - allocations[name])
            if can_add <= 0:
                continue
            add = min(remaining, can_add)
            allocations[name] += add
            remaining -= add
            if remaining <= 0:
                break

    return allocations


def build_manifest():
    client = MangaDexClient()
    manifest = {
        "generated_at": datetime.now(UTC).isoformat(),
        "config": {
            "target_pages_per_artist": TARGET_PAGES_PER_ARTIST,
            "bands": TEMPORAL_BANDS,
            "min_resolution": MIN_RESOLUTION,
            "chroma_threshold": CHROMA_THRESHOLD,
        },
        "artists": {},
    }

    for artist, series_config in TARGETS.items():
        print(f"\n{'='*50}")
        print(f"  Processing: {artist}")
        print(f"{'='*50}")

        all_series = series_config["primary"] + series_config["secondary"]
        author_id = series_config.get("author_id")
        series_data = {}

        for title in all_series:
            print(f"\n  Searching: {title}")
            manga_id = search_manga(client, title, author_id=author_id)
            if not manga_id:
                print(f"  [!] Not found: {title}")
                continue

            print(f"  Found: {manga_id}")
            chapters = fetch_all_chapters(client, manga_id)
            print(f"  Raw chapters fetched: {len(chapters)}")

            deduped = deduplicate_chapters(chapters)
            print(f"  After dedup: {len(deduped)}")

            available_pages = sum(
                ch["attributes"].get("pages", 0) or 0 for ch in deduped
            )
            print(f"  Available pages: {available_pages}")

            series_data[title] = {
                "manga_id": manga_id,
                "deduped_chapters": deduped,
                "available_pages": available_pages,
                "is_primary": title in series_config["primary"],
            }

        if not series_data:
            print(f"  [!] No series found for {artist}, skipping")
            continue

        # Allocate page budget across series
        series_info = {
            k: {"available_pages": v["available_pages"], "is_primary": v["is_primary"]}
            for k, v in series_data.items()
        }
        allocations = allocate_page_budget(series_info, TARGET_PAGES_PER_ARTIST)

        # Sample chapters per series according to allocation
        artist_entry = {"series": {}, "allocated_pages": TARGET_PAGES_PER_ARTIST}
        total_actual = 0

        for title, alloc_pages in allocations.items():
            if alloc_pages == 0:
                continue
            info = series_data[title]
            sampled = sample_chapters_by_band(
                info["deduped_chapters"], target_pages=alloc_pages, bands=TEMPORAL_BANDS
            )
            actual_pages = sum(c["pages"] for c in sampled)
            total_actual += actual_pages

            artist_entry["series"][title] = {
                "manga_id": info["manga_id"],
                "total_chapters_available": len(info["deduped_chapters"]),
                "allocated_pages": alloc_pages,
                "actual_pages": actual_pages,
                "chapters_selected": sampled,
            }
            print(f"  {title}: allocated={alloc_pages}, actual={actual_pages}, chapters={len(sampled)}")

        artist_entry["actual_total_pages"] = total_actual
        manifest["artists"][artist] = artist_entry

    # Write manifest
    os.makedirs(DATA_DIR, exist_ok=True)
    with open(MANIFEST_PATH, "w") as f:
        json.dump(manifest, f, indent=2)

    print(f"\n\nManifest written to {MANIFEST_PATH}")
    print("Summary:")
    for artist, entry in manifest["artists"].items():
        print(f"  {artist}: {entry['actual_total_pages']} pages across {len(entry['series'])} series")

    return manifest


if __name__ == "__main__":
    build_manifest()
