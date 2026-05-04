import argparse
import os

import cv2
import numpy as np

from config import (
    BUBBLE_MIN_AREA,
    BUBBLE_SOLIDITY_MIN,
    BUBBLE_INTENSITY_THRESH,
    INPAINT_RADIUS,
    PATCH_SIZE,
    PATCH_STRIDE,
    PATCH_MEAN_MAX,
    PATCH_MEAN_MIN,
    PATCH_STD_MIN,
    PATCH_INPAINT_MAX_RATIO,
    RAW_DIR,
    PROCESSED_DIR,
)


def detect_bubbles(img):
    _, thresh = cv2.threshold(img, BUBBLE_INTENSITY_THRESH, 255, cv2.THRESH_BINARY)
    contours, _ = cv2.findContours(thresh, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)

    mask = np.zeros_like(img)

    for contour in contours:
        area = cv2.contourArea(contour)
        if area < BUBBLE_MIN_AREA:
            continue

        hull = cv2.convexHull(contour)
        hull_area = cv2.contourArea(hull)
        if hull_area == 0:
            continue
        solidity = area / hull_area
        if solidity < BUBBLE_SOLIDITY_MIN:
            continue

        x, y, w, h = cv2.boundingRect(contour)
        aspect = w / h if h > 0 else 0
        if aspect < 0.3 or aspect > 3.0:
            continue

        cv2.drawContours(mask, [contour], -1, 255, -1)

    kernel = np.ones((5, 5), np.uint8)
    mask = cv2.dilate(mask, kernel, iterations=1)

    return mask


def inpaint_bubbles(img):
    mask = detect_bubbles(img)

    if np.sum(mask) == 0:
        return img, mask

    inpainted = cv2.inpaint(img, mask, INPAINT_RADIUS, cv2.INPAINT_TELEA)
    return inpainted, mask


def extract_patches(img, mask):
    h, w = img.shape[:2]
    patches = []

    row_positions = range(0, h - PATCH_SIZE + 1, PATCH_STRIDE)
    col_positions = range(0, w - PATCH_SIZE + 1, PATCH_STRIDE)

    for row_idx, y in enumerate(row_positions):
        for col_idx, x in enumerate(col_positions):
            patch_img = img[y:y + PATCH_SIZE, x:x + PATCH_SIZE]
            patch_mask = mask[y:y + PATCH_SIZE, x:x + PATCH_SIZE]
            patches.append((patch_img, patch_mask, row_idx, col_idx))

    return patches


def is_patch_valid(patch, patch_mask):
    mean = float(np.mean(patch))
    if mean > PATCH_MEAN_MAX or mean < PATCH_MEAN_MIN:
        return False

    std = float(np.std(patch))
    if std < PATCH_STD_MIN:
        return False

    total_pixels = patch_mask.shape[0] * patch_mask.shape[1]
    inpaint_pixels = np.count_nonzero(patch_mask)
    if inpaint_pixels / total_pixels > PATCH_INPAINT_MAX_RATIO:
        return False

    return True


def process_page(src_path, out_dir, series, chapter, page):
    stats = {"extracted": 0, "saved": 0, "filtered": 0, "skipped": 0}

    img = cv2.imread(src_path, cv2.IMREAD_GRAYSCALE)
    if img is None:
        return stats

    inpainted, mask = inpaint_bubbles(img)
    patches = extract_patches(inpainted, mask)
    stats["extracted"] = len(patches)

    for patch_img, patch_mask, row, col in patches:
        filename = f"{series}_{chapter}_{page}_r{row:02d}_c{col:02d}.png"
        out_path = os.path.join(out_dir, filename)

        if os.path.exists(out_path):
            stats["skipped"] += 1
            continue

        if not is_patch_valid(patch_img, patch_mask):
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
            inpainted, mask = inpaint_bubbles(img)
            patches = extract_patches(inpainted, mask)
            valid = sum(1 for p, m, r, c in patches if is_patch_valid(p, m))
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
