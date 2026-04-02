"""
Download Fashion-IQ images from Amazon URLs.

Uses the ASIN-to-URL mappings from the fashion-iq-metadata repository.
Downloads ~77K images across dress, shirt, and toptee categories.

Usage:
    python scripts/download_images.py --output_dir data/fashion_iq/images --workers 16
"""

import argparse
import os
import sys
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

import requests
from tqdm import tqdm

CATEGORIES = ["dress", "shirt", "toptee"]
METADATA_URL = (
    "https://raw.githubusercontent.com/hongwang600/fashion-iq-metadata/"
    "master/image_url/asin2url.{category}.txt"
)


def parse_asin_urls() -> dict[str, str]:
    """Download and parse all ASIN-to-URL mappings."""
    asin_to_url = {}
    for cat in CATEGORIES:
        url = METADATA_URL.format(category=cat)
        print(f"Fetching URL list for {cat}...")
        resp = requests.get(url, timeout=30)
        resp.raise_for_status()
        for line in resp.text.strip().split("\n"):
            parts = line.split("\t")
            if len(parts) >= 2:
                asin = parts[0].strip()
                img_url = parts[-1].strip()
                if asin and img_url:
                    asin_to_url[asin] = img_url
        print(f"  {cat}: found {len([l for l in resp.text.strip().split(chr(10)) if l.strip()])} entries")
    print(f"Total unique ASINs: {len(asin_to_url)}")
    return asin_to_url


def download_image(asin: str, url: str, save_dir: str) -> tuple[str, str]:
    """Download a single image and save as {ASIN}.jpg."""
    path = os.path.join(save_dir, f"{asin}.jpg")
    if os.path.exists(path):
        return asin, "skipped"
    try:
        resp = requests.get(url, timeout=15)
        if resp.status_code == 200 and len(resp.content) > 100:
            with open(path, "wb") as f:
                f.write(resp.content)
            return asin, "ok"
        return asin, f"http_{resp.status_code}"
    except Exception as e:
        return asin, f"error: {e}"


def main():
    parser = argparse.ArgumentParser(description="Download Fashion-IQ images")
    parser.add_argument(
        "--output_dir",
        type=str,
        default="data/fashion_iq/images",
        help="Directory to save images",
    )
    parser.add_argument(
        "--workers",
        type=int,
        default=16,
        help="Number of parallel download threads",
    )
    args = parser.parse_args()

    os.makedirs(args.output_dir, exist_ok=True)

    asin_to_url = parse_asin_urls()

    ok, skipped, fail = 0, 0, 0
    failed_asins = []

    with ThreadPoolExecutor(max_workers=args.workers) as pool:
        futures = {
            pool.submit(download_image, asin, url, args.output_dir): asin
            for asin, url in asin_to_url.items()
        }
        pbar = tqdm(as_completed(futures), total=len(futures), desc="Downloading")
        for future in pbar:
            asin, status = future.result()
            if status == "ok":
                ok += 1
            elif status == "skipped":
                skipped += 1
            else:
                fail += 1
                failed_asins.append((asin, status))
            pbar.set_postfix(ok=ok, skipped=skipped, fail=fail)

    print(f"\nDone: {ok} downloaded, {skipped} already existed, {fail} failed")

    if failed_asins:
        fail_path = os.path.join(args.output_dir, "_failed_downloads.txt")
        with open(fail_path, "w") as f:
            for asin, reason in failed_asins:
                f.write(f"{asin}\t{reason}\n")
        print(f"Failed ASINs saved to {fail_path}")


if __name__ == "__main__":
    main()
