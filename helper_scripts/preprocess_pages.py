import argparse
import os

import cv2
import numpy as np

from config import (
    PATCH_SIZE,
    PATCH_STRIDE,
    PATCH_MEAN_MAX,
    PATCH_MEAN_MIN,
    PATCH_STD_MIN,
    RAW_DIR,
    PROCESSED_DIR,
)


def extract_patches(img):
    h, w = img.shape[:2]
    patches = []

    row_positions = range(0, h - PATCH_SIZE + 1, PATCH_STRIDE)
    col_positions = range(0, w - PATCH_SIZE + 1, PATCH_STRIDE)

    for row_idx, y in enumerate(row_positions):
        for col_idx, x in enumerate(col_positions):
            patch_img = img[y:y + PATCH_SIZE, x:x + PATCH_SIZE]
            patches.append((patch_img, row_idx, col_idx))

    return patches


def is_patch_valid(patch):
    mean = float(np.mean(patch))
    if mean > PATCH_MEAN_MAX or mean < PATCH_MEAN_MIN:
        return False

    std = float(np.std(patch))
    if std < PATCH_STD_MIN:
        return False

    return True


def process_page(src_path, out_dir, series, chapter, page):
    stats = {"extracted": 0, "saved": 0, "filtered": 0, "skipped": 0}

    img = cv2.imread(src_path, cv2.IMREAD_GRAYSCALE)
    if img is None:
        return stats

    patches = extract_patches(img)
    stats["extracted"] = len(patches)

    for patch_img, row, col in patches:
        filename = f"{series}_{chapter}_{page}_r{row:02d}_c{col:02d}.png"
        out_path = os.path.join(out_dir, filename)

        if os.path.exists(out_path):
            stats["skipped"] += 1
            continue

        if not is_patch_valid(patch_img):
            stats["filtered"] += 1
            continue

        cv2.imwrite(out_path, patch_img)
        stats["saved"] += 1

    return stats


IMAGE_EXTENSIONS = {".png", ".jpg", ".jpeg", ".webp"}


def walk_raw_dir(raw_dir, artist_filter=None):
    filter_dirname = artist_filter.replace(" ", "_") if artist_filter else None

    for artist_name in sorted(os.listdir(raw_dir)):
        artist_path = os.path.join(raw_dir, artist_name)
        if not os.path.isdir(artist_path):
            continue
        if filter_dirname and artist_name != filter_dirname:
            continue

        for series_name in sorted(os.listdir(artist_path)):
            series_path = os.path.join(artist_path, series_name)
            if not os.path.isdir(series_path):
                continue

            for filename in sorted(os.listdir(series_path)):
                ext = os.path.splitext(filename)[1].lower()
                if ext not in IMAGE_EXTENSIONS:
                    continue
                filepath = os.path.join(series_path, filename)
                yield artist_name, series_name, filepath


def parse_page_filename(filename):
    name = os.path.splitext(filename)[0]
    parts = name.rsplit("_", 1)
    if len(parts) == 2:
        chapter, page = parts
        return chapter, page
    return "000", name


def main():
    parser = argparse.ArgumentParser(description="Preprocess manga pages into 512x512 patches")
    parser.add_argument("--dry-run", action="store_true", help="Report stats without writing files")
    parser.add_argument("--artist", type=str, help="Process only this artist")
    args = parser.parse_args()

    artist_stats = {}

    for artist_name, series_name, filepath in walk_raw_dir(RAW_DIR, artist_filter=args.artist):
        if artist_name not in artist_stats:
            artist_stats[artist_name] = {"extracted": 0, "saved": 0, "filtered": 0, "skipped": 0}
            print(f"\nProcessing: {artist_name.replace('_', ' ')}")

        out_dir = os.path.join(PROCESSED_DIR, artist_name)

        filename = os.path.basename(filepath)
        chapter, page = parse_page_filename(filename)

        if args.dry_run:
            img = cv2.imread(filepath, cv2.IMREAD_GRAYSCALE)
            if img is None:
                continue
            patches = extract_patches(img)
            valid = sum(1 for p, r, c in patches if is_patch_valid(p))
            artist_stats[artist_name]["extracted"] += len(patches)
            artist_stats[artist_name]["saved"] += valid
            artist_stats[artist_name]["filtered"] += len(patches) - valid
        else:
            os.makedirs(out_dir, exist_ok=True)
            stats = process_page(filepath, out_dir, series_name, chapter, page)
            for key in artist_stats[artist_name]:
                artist_stats[artist_name][key] += stats[key]

    print(f"\n{'='*50}")
    print("Summary:")
    total = 0
    for artist, stats in sorted(artist_stats.items()):
        saved = stats["saved"]
        total += saved
        print(f"  {artist.replace('_', ' ')}: {saved} patches saved "
              f"({stats['filtered']} filtered, {stats['skipped']} skipped)")
    print(f"  Total: {total} patches")
    if args.dry_run:
        print("  (dry run - no files written)")


if __name__ == "__main__":
    main()
