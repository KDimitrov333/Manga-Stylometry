import argparse
import json
import os

import cv2
import numpy as np
from config import (
    PATCH_MEAN_MAX,
    PATCH_MEAN_MIN,
    PATCH_SIZE,
    PATCH_STD_MIN,
    PATCH_STRIDE,
    PROCESSED_DIR,
    RAW_DIR,
)

IMAGE_EXTENSIONS = {".png", ".jpg", ".jpeg", ".webp"}


def extract_patches(img, patch_size=PATCH_SIZE, stride=PATCH_STRIDE):
    if patch_size <= 0:
        raise ValueError(f"patch_size must be positive, got {patch_size}")
    if stride <= 0:
        raise ValueError(f"stride must be positive, got {stride}")
    h, w = img.shape[:2]
    patches = []
    if h < patch_size or w < patch_size:
        return patches

    row_positions = range(0, h - patch_size + 1, stride)
    col_positions = range(0, w - patch_size + 1, stride)

    for row_idx, y in enumerate(row_positions):
        for col_idx, x in enumerate(col_positions):
            patch_img = img[y : y + patch_size, x : x + patch_size]
            patches.append((patch_img, row_idx, col_idx))

    return patches


def is_patch_valid(patch, mean_min=PATCH_MEAN_MIN, mean_max=PATCH_MEAN_MAX, std_min=PATCH_STD_MIN):
    mean = float(np.mean(patch))
    if mean > mean_max or mean < mean_min:
        return False
    std = float(np.std(patch))
    return std >= std_min


def normalize_page_height(img, target_height=1440):
    """Resize grayscale page preserving aspect ratio so single pages & spreads share physical scale."""
    if target_height is not None and target_height <= 0:
        raise ValueError(f"target_height must be positive or None, got {target_height}")
    h, w = img.shape[:2]
    if target_height is None or h == target_height:
        return img
    scale = target_height / float(h)
    new_w = max(1, int(round(w * scale)))
    interp = cv2.INTER_AREA if scale < 1.0 else cv2.INTER_CUBIC
    return cv2.resize(img, (new_w, target_height), interpolation=interp)


def process_page(
    src_path,
    out_dir,
    series,
    chapter,
    page,
    *,
    target_height=None,
    stride=PATCH_STRIDE,
    max_patches_per_page=None,
    min_dim=0,
    max_aspect_ratio=None,
):
    stats = {"extracted": 0, "saved": 0, "filtered": 0, "skipped": 0, "rejected_page": 0}

    img = cv2.imread(src_path, cv2.IMREAD_GRAYSCALE)
    if img is None:
        return stats

    h, w = img.shape[:2]
    if min_dim > 0 and min(h, w) < min_dim:
        stats["rejected_page"] = 1
        return stats
    if max_aspect_ratio is not None and (h / max(w, 1)) > max_aspect_ratio:
        stats["rejected_page"] = 1
        return stats

    if target_height is not None:
        img = normalize_page_height(img, target_height=target_height)

    patches = extract_patches(img, patch_size=PATCH_SIZE, stride=stride)
    stats["extracted"] = len(patches)

    valid_patches = []
    for patch_img, row, col in patches:
        if not is_patch_valid(patch_img):
            stats["filtered"] += 1
            continue
        valid_patches.append((float(np.std(patch_img)), patch_img, row, col))

    # Deterministic cap on patches/page so high-DPI series cannot dominate sample counts
    if max_patches_per_page is not None and len(valid_patches) > max_patches_per_page:
        # Select highest-variance patches (most ink/texture detail, fewest blank borders)
        valid_patches.sort(key=lambda item: (-item[0], item[2], item[3]))
        stats["filtered"] += len(valid_patches) - max_patches_per_page
        valid_patches = valid_patches[:max_patches_per_page]

    for _, patch_img, row, col in valid_patches:
        filename = f"{series}_{chapter}_{page}_r{row:02d}_c{col:02d}.png"
        out_path = os.path.join(out_dir, filename)
        if os.path.exists(out_path):
            stats["skipped"] += 1
            continue
        cv2.imwrite(out_path, patch_img)
        stats["saved"] += 1

    return stats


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
    parser = argparse.ArgumentParser(description="Preprocess manga pages into scale-normalized 512x512 patches")
    parser.add_argument("--dry-run", action="store_true", help="Report stats without writing files")
    parser.add_argument("--artist", type=str, help="Process only this artist")
    parser.add_argument("--out-dir", type=str, default=PROCESSED_DIR, help="Output directory for patches")
    parser.add_argument("--target-height", type=int, default=1440, help="Canonical page height (0 to disable)")
    parser.add_argument("--stride", type=int, default=384, help="Sliding-window stride")
    parser.add_argument("--max-patches-per-page", type=int, default=12, help="Cap patches per page (0 to disable)")
    parser.add_argument("--min-dim", type=int, default=800, help="Reject raw pages smaller than this")
    parser.add_argument("--max-aspect-ratio", type=float, default=2.2, help="Reject vertical webtoon strips")
    args = parser.parse_args()

    target_h = args.target_height if args.target_height > 0 else None
    max_ppp = args.max_patches_per_page if args.max_patches_per_page > 0 else None
    artist_stats = {}
    series_stats = {}

    for artist_name, series_name, filepath in walk_raw_dir(RAW_DIR, artist_filter=args.artist):
        if artist_name not in artist_stats:
            artist_stats[artist_name] = {"extracted": 0, "saved": 0, "filtered": 0, "skipped": 0, "rejected_page": 0}
            print(f"\nProcessing: {artist_name.replace('_', ' ')}", flush=True)
        skey = f"{artist_name}/{series_name}"
        if skey not in series_stats:
            series_stats[skey] = {"pages": 0, "rejected_pages": 0, "saved": 0}

        out_dir = os.path.join(args.out_dir, artist_name)
        filename = os.path.basename(filepath)
        chapter, page = parse_page_filename(filename)

        if args.dry_run:
            img = cv2.imread(filepath, cv2.IMREAD_GRAYSCALE)
            if img is None:
                continue
            h, w = img.shape[:2]
            if min(h, w) < args.min_dim or (h / max(w, 1)) > args.max_aspect_ratio:
                artist_stats[artist_name]["rejected_page"] += 1
                series_stats[skey]["rejected_pages"] += 1
                continue
            if target_h is not None:
                img = normalize_page_height(img, target_height=target_h)
            patches = extract_patches(img, patch_size=PATCH_SIZE, stride=args.stride)
            valid_n = sum(1 for p, _, _ in patches if is_patch_valid(p))
            if max_ppp is not None:
                valid_n = min(valid_n, max_ppp)
            artist_stats[artist_name]["extracted"] += len(patches)
            artist_stats[artist_name]["saved"] += valid_n
            artist_stats[artist_name]["filtered"] += len(patches) - valid_n
            series_stats[skey]["pages"] += 1
            series_stats[skey]["saved"] += valid_n
        else:
            os.makedirs(out_dir, exist_ok=True)
            stats = process_page(
                filepath,
                out_dir,
                series_name,
                chapter,
                page,
                target_height=target_h,
                stride=args.stride,
                max_patches_per_page=max_ppp,
                min_dim=args.min_dim,
                max_aspect_ratio=args.max_aspect_ratio,
            )
            for key in artist_stats[artist_name]:
                artist_stats[artist_name][key] += stats[key]
            if stats["rejected_page"]:
                series_stats[skey]["rejected_pages"] += 1
            else:
                series_stats[skey]["pages"] += 1
            series_stats[skey]["saved"] += stats["saved"] + stats["skipped"]

    print(f"\n{'='*60}")
    print("Summary:")
    total = 0
    for artist, stats in sorted(artist_stats.items()):
        saved = stats["saved"] + stats["skipped"]
        total += saved
        print(
            f"  {artist.replace('_', ' ')}: {saved} patches "
            f"(new={stats['saved']}, skipped={stats['skipped']}, "
            f"filtered={stats['filtered']}, rejected_pages={stats['rejected_page']})"
        )
    print(f"  Total: {total} patches")
    if not args.dry_run:
        os.makedirs(args.out_dir, exist_ok=True)
        stats_path = os.path.join(args.out_dir, "dataset_stats.json")
        with open(stats_path, "w") as f:
            json.dump(
                {
                    "target_height": target_h,
                    "patch_size": PATCH_SIZE,
                    "stride": args.stride,
                    "max_patches_per_page": max_ppp,
                    "min_dim": args.min_dim,
                    "max_aspect_ratio": args.max_aspect_ratio,
                    "artists": artist_stats,
                    "series": series_stats,
                },
                f,
                indent=2,
            )
        print(f"  Saved stats: {stats_path}")


if __name__ == "__main__":
    main()
