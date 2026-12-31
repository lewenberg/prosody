#!/usr/bin/env python3
"""Max-concurrency downloader for Boondocks 2160p S1-S4 on Vast.ai + lossless audio/SRT extraction."""

from __future__ import annotations

import concurrent.futures
import subprocess
import sys
import time
from pathlib import Path
import gdown

DRIVE_URL = "https://drive.google.com/drive/folders/1PYqTMjp1r4q7NXkgDcWdq5-nEs9LH1Zq"
MKV_ROOT = Path("/workspace/vol/boondocks_2160p")
AUDIO_ROOT = Path("/workspace/vol/boondocks_audio")
MAX_WORKERS = 6
MAX_RETRIES = 4


def extract_audio_and_subs(mkv_path: Path, rel_path: str) -> str:
    rel = Path(rel_path)
    out_dir = AUDIO_ROOT / rel.parent
    out_dir.mkdir(parents=True, exist_ok=True)
    flac_path = out_dir / (rel.stem + ".flac")
    srt_path = out_dir / (rel.stem + ".srt")

    if not (flac_path.exists() and flac_path.stat().st_size > 1_000_000):
        # Probe first audio stream codec
        probe = subprocess.run(
            ["ffprobe", "-v", "error", "-select_streams", "a:0", "-show_entries", "stream=codec_name", "-of", "csv=p=0", str(mkv_path)],
            capture_output=True, text=True,
        )
        codec = probe.stdout.strip().splitlines()[0] if probe.stdout.strip() else ""
        acodec = "copy" if codec == "flac" else "flac"
        subprocess.run(
            ["ffmpeg", "-v", "error", "-y", "-i", str(mkv_path), "-map", "0:a:0", "-c:a", acodec, str(flac_path)],
            check=True,
        )

    if not srt_path.exists():
        # Best-effort subtitle extraction (some episodes may not have text subs)
        subprocess.run(
            ["ffmpeg", "-v", "error", "-y", "-i", str(mkv_path), "-map", "0:s:0", str(srt_path)],
            capture_output=True,
        )
    mb = flac_path.stat().st_size / (1024 * 1024) if flac_path.exists() else 0.0
    return f"FLAC {mb:.1f} MB"


def download_one(idx: int, total: int, file_id: str, rel_path: str) -> tuple[str, bool, str]:
    dest = MKV_ROOT / rel_path
    dest.parent.mkdir(parents=True, exist_ok=True)
    if dest.exists() and dest.stat().st_size > 50_000_000:
        mb = dest.stat().st_size / (1024 * 1024)
        extra = extract_audio_and_subs(dest, rel_path)
        print(f"[{idx:02d}/{total}] SKIP {rel_path} ({mb:.0f} MB, {extra})", flush=True)
        return (rel_path, True, "SKIP")

    tmp_dest = dest.with_suffix(dest.suffix + ".part")
    url = f"https://drive.google.com/uc?id={file_id}"
    last_err = ""
    for attempt in range(1, MAX_RETRIES + 1):
        try:
            t0 = time.time()
            out = gdown.download(url, str(tmp_dest), quiet=True)
            if out and tmp_dest.exists() and tmp_dest.stat().st_size > 10_000_000:
                tmp_dest.replace(dest)
                mb = dest.stat().st_size / (1024 * 1024)
                dt = time.time() - t0
                rate = mb / max(dt, 0.1)
                extra = extract_audio_and_subs(dest, rel_path)
                print(
                    f"[{idx:02d}/{total}] OK   {rel_path} ({mb:.0f} MB in {dt:.1f}s, {rate:.1f} MB/s | {extra})",
                    flush=True,
                )
                return (rel_path, True, f"OK ({mb:.0f} MB)")
            last_err = "empty or failed gdown return"
        except Exception as e:
            last_err = str(e)
        if tmp_dest.exists():
            tmp_dest.unlink(missing_ok=True)
        if attempt < MAX_RETRIES:
            wait = 4 * attempt
            print(f"[{idx:02d}/{total}] RETRY {attempt}/{MAX_RETRIES} {rel_path} in {wait}s: {last_err}", flush=True)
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
    print(f"Found {total} videos in 2160p season folders | workers={MAX_WORKERS}", flush=True)
    MKV_ROOT.mkdir(parents=True, exist_ok=True)
    AUDIO_ROOT.mkdir(parents=True, exist_ok=True)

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

    mkv_gb = sum(p.stat().st_size for p in MKV_ROOT.rglob("*.mkv") if p.is_file()) / (1024**3)
    flac_gb = sum(p.stat().st_size for p in AUDIO_ROOT.rglob("*.flac") if p.is_file()) / (1024**3)
    elapsed = (time.time() - t_start) / 60.0
    print(
        f"\nDONE in {elapsed:.1f} min | {ok_count}/{total} succeeded | MKV: {mkv_gb:.2f} GB | FLAC: {flac_gb:.2f} GB",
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
