#!/usr/bin/env python3
"""Download only the 2160p season folders from the Boondocks Google Drive into data/raw/boondocks_2160p/."""

from __future__ import annotations

import concurrent.futures
import sys
import time
from pathlib import Path
import gdown

DRIVE_URL = "https://drive.google.com/drive/folders/1PYqTMjp1r4q7NXkgDcWdq5-nEs9LH1Zq"
OUT_ROOT = Path("/Users/mali/ai/prosody/data/raw/boondocks_2160p")
MAX_WORKERS = 3
MAX_RETRIES = 3


def download_one(idx: int, total: int, file_id: str, rel_path: str) -> tuple[str, bool, str]:
    dest = OUT_ROOT / rel_path
    dest.parent.mkdir(parents=True, exist_ok=True)
    if dest.exists() and dest.stat().st_size > 10_000_000:
        mb = dest.stat().st_size / (1024 * 1024)
        return (rel_path, True, f"SKIP (exists, {mb:.1f} MB)")

    tmp_dest = dest.with_suffix(dest.suffix + ".part")
    url = f"https://drive.google.com/uc?id={file_id}"
    last_err = ""
    for attempt in range(1, MAX_RETRIES + 1):
        try:
            t0 = time.time()
            out = gdown.download(url, str(tmp_dest), quiet=True, fuzzy=True)
            if out and tmp_dest.exists() and tmp_dest.stat().st_size > 1_000_000:
                tmp_dest.replace(dest)
                mb = dest.stat().st_size / (1024 * 1024)
                dt = time.time() - t0
                rate = mb / max(dt, 0.1)
                print(f"[{idx:02d}/{total}] OK  {rel_path} ({mb:.1f} MB in {dt:.1f}s, {rate:.1f} MB/s)", flush=True)
                return (rel_path, True, f"OK ({mb:.1f} MB)")
            last_err = "empty or failed gdown return"
        except Exception as e:
            last_err = str(e)
        if tmp_dest.exists():
            tmp_dest.unlink(missing_ok=True)
        if attempt < MAX_RETRIES:
            wait = 5 * attempt
            print(f"[{idx:02d}/{total}] RETRY {attempt}/{MAX_RETRIES} for {rel_path} in {wait}s: {last_err}", flush=True)
            time.sleep(wait)

    print(f"[{idx:02d}/{total}] FAIL {rel_path}: {last_err}", flush=True)
    return (rel_path, False, last_err)


def main() -> int:
    print(f"Listing Google Drive folder: {DRIVE_URL}", flush=True)
    all_files = gdown.download_folder(DRIVE_URL, skip_download=True, quiet=True)
    targets = [
        f for f in all_files
        if "/" in f.path and "2160p" in f.path.split("/")[0]
    ]
    targets.sort(key=lambda f: f.path)
    total = len(targets)
    print(f"Found {total} videos in 2160p season folders -> {OUT_ROOT}", flush=True)
    OUT_ROOT.mkdir(parents=True, exist_ok=True)

    ok_count = 0
    failed: list[tuple[str, str]] = []
    t_start = time.time()
    with concurrent.futures.ThreadPoolExecutor(max_workers=MAX_WORKERS) as pool:
        futs = [
            pool.submit(download_one, i, total, f.id, f.path)
            for i, f in enumerate(targets, start=1)
        ]
        for fut in concurrent.futures.as_completed(futs):
            rel_path, ok, msg = fut.result()
            if ok:
                ok_count += 1
            else:
                failed.append((rel_path, msg))

    total_bytes = sum(p.stat().st_size for p in OUT_ROOT.rglob("*.mkv") if p.is_file())
    elapsed = (time.time() - t_start) / 60.0
    print(
        f"\nDONE in {elapsed:.1f} min | {ok_count}/{total} succeeded | {total_bytes / (1024**3):.2f} GB total",
        flush=True,
    )
    if failed:
        print("FAILED FILES:", flush=True)
        for p, m in failed:
            print(f"  - {p}: {m}", flush=True)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
