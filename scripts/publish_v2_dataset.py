#!/usr/bin/env python3
"""Filter v2 extracted clips to confirmed v1 Ruckus utterances, build SNAC JSONL + HF Parquet,
generate v1-vs-v2 comparison report, and upload to lewenberg/uncle-ruckus-prosody-v2."""

from __future__ import annotations

import argparse
import json
import re
import subprocess
import sys
from pathlib import Path

import numpy as np
import soundfile as sf
from huggingface_hub import HfApi, hf_hub_download

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))


def word_overlap(a: str, b: str) -> float:
    wa = set(re.findall(r"[a-z0-9']+", a.lower()))
    wb = set(re.findall(r"[a-z0-9']+", b.lower()))
    if not wa or not wb:
        return 0.0
    return len(wa & wb) / min(len(wa), len(wb))


def load_v1_confirmed(v1_repo: str) -> list[dict]:
    rows = []
    for fname in ("snac/train.jsonl", "snac/val.jsonl"):
        p = hf_hub_download(v1_repo, fname, repo_type="dataset")
        for line in Path(p).read_text(encoding="utf-8").splitlines():
            if not line.strip():
                continue
            r = json.loads(line)
            ep = r["id"].split("_")[0]
            rows.append({"id": r["id"], "episode": ep, "text": r["text"], "duration": r.get("duration", 0.0)})
    return rows


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--clips-dir", type=Path, required=True)
    ap.add_argument("--confirmed-dir", type=Path, required=True)
    ap.add_argument("--snac-dir", type=Path, required=True)
    ap.add_argument("--centroid", type=Path, required=True)
    ap.add_argument("--v1-repo", default="lewenberg/uncle-ruckus-prosody")
    ap.add_argument("--v2-repo", default="lewenberg/uncle-ruckus-prosody-v2")
    ap.add_argument("--min-match-overlap", type=float, default=0.35)
    ap.add_argument("--skip-upload", action="store_true")
    args = ap.parse_args()

    v1_rows = load_v1_confirmed(args.v1_repo)
    v1_by_ep: dict[str, list[dict]] = {}
    for r in v1_rows:
        v1_by_ep.setdefault(r["episode"], []).append(r)
    print(f"Loaded {len(v1_rows)} confirmed v1 Ruckus clips across {len(v1_by_ep)} episodes", flush=True)

    manifest_path = args.clips_dir / "manifest.json"
    v2_all = json.loads(manifest_path.read_text(encoding="utf-8"))
    print(f"Loaded {len(v2_all)} candidate v2 clips from {manifest_path}", flush=True)

    args.confirmed_dir.mkdir(parents=True, exist_ok=True)
    matched_v1_ids: set[str] = set()
    kept_v2: list[dict] = []
    unmatched_v2: list[dict] = []

    for row in v2_all:
        ep = row["episode"]
        cands = v1_by_ep.get(ep, [])
        best_v1 = None
        best_ov = 0.0
        for v1 in cands:
            ov = max(word_overlap(row.get("text", ""), v1["text"]), word_overlap(row.get("srt_text", ""), v1["text"]))
            if ov > best_ov:
                best_ov = ov
                best_v1 = v1
        if best_v1 is not None and best_ov >= args.min_match_overlap:
            matched_v1_ids.add(best_v1["id"])
            row_out = {**row, "v1_match_id": best_v1["id"], "v1_match_overlap": round(best_ov, 3)}
            kept_v2.append(row_out)
            # Copy wav + txt to confirmed_dir
            src_wav = args.clips_dir / row["wav"]
            src_txt = src_wav.with_suffix(".txt")
            dst_wav = args.confirmed_dir / row["wav"]
            dst_txt = dst_wav.with_suffix(".txt")
            dst_wav.write_bytes(src_wav.read_bytes())
            dst_txt.write_text(src_txt.read_text(encoding="utf-8"), encoding="utf-8")
        else:
            unmatched_v2.append(row)

    n_raw = sum(1 for r in kept_v2 if r.get("source") == "raw_studio")
    n_mf2 = sum(1 for r in kept_v2 if r.get("source") == "mossformer2_48k")
    total_v2_sec = sum(r.get("dur", 0.0) for r in kept_v2)
    avg_nf = float(np.mean([r.get("noise_floor", 0.0) for r in kept_v2])) if kept_v2 else 0.0
    avg_bg = float(np.mean([r.get("bg_ratio", 0.0) for r in kept_v2])) if kept_v2 else 0.0
    missing_v1 = [r for r in v1_rows if r["id"] not in matched_v1_ids]

    report = {
        "v1_confirmed_total": len(v1_rows),
        "v2_candidates_total": len(v2_all),
        "v2_confirmed_kept": len(kept_v2),
        "v1_matched_unique": len(matched_v1_ids),
        "v1_dropped_by_cleaner_filters": len(missing_v1),
        "v2_unmatched_new_clips": len(unmatched_v2),
        "source_breakdown": {"raw_studio": n_raw, "mossformer2_48k": n_mf2},
        "total_duration_min": round(total_v2_sec / 60.0, 2),
        "avg_noise_floor_p10": round(avg_nf, 5),
        "avg_bg_ratio": round(avg_bg, 4),
        "sample_dropped_v1_ids": [r["id"] for r in missing_v1[:25]],
    }
    (args.confirmed_dir / "manifest.json").write_text(json.dumps(kept_v2, indent=2), encoding="utf-8")
    (args.confirmed_dir / "v1_vs_v2_report.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    print("\n=== V1 vs V2 COMPARISON REPORT ===", flush=True)
    print(json.dumps(report, indent=2), flush=True)

    if len(kept_v2) < 20:
        print("ERROR: Too few confirmed v2 clips matched; aborting SNAC prep & upload.", flush=True)
        return 1

    # Run prep_dataset.py on confirmed v2 clips (with 60ms lead + 300ms trailing silence pad)
    subprocess.run(
        [
            sys.executable, "-u", str(ROOT / "scripts" / "prep_dataset.py"),
            "--input-dir", str(args.confirmed_dir),
            "--output-dir", str(args.snac_dir),
            "--speaker", "ruckus",
            "--tokenizer", "canopylabs/orpheus-3b-0.1-pretrained",
            "--skip-asr",
            "--lead-silence-ms", "60",
            "--trailing-silence-ms", "300",
            "--fade-in-ms", "15",
            "--fade-out-ms", "35",
            "--max-noise-floor", "0.004",
            "--val-count", "24",
        ],
        check=True,
    )

    # Build Hugging Face Parquet with embedded 24 kHz WAV audio bytes for Dataset Viewer
    from datasets import Audio, Dataset, DatasetDict

    clean_24k_dir = args.snac_dir / "clean_24k"
    meta_by_id = {r["id"]: r for r in kept_v2}

    def load_split(jsonl_path: Path) -> Dataset:
        items = []
        for line in jsonl_path.read_text(encoding="utf-8").splitlines():
            if not line.strip():
                continue
            r = json.loads(line)
            m = meta_by_id.get(r["id"], {})
            wav_p = clean_24k_dir / f"{r['id']}.wav"
            items.append({
                "id": r["id"],
                "episode": m.get("episode", r["id"].split("_")[0]),
                "speaker": r["speaker"],
                "text": r["text"],
                "duration": r["duration"],
                "source": m.get("source", "unknown"),
                "bg_ratio": m.get("bg_ratio", 0.0),
                "noise_floor": m.get("noise_floor", 0.0),
                "v1_match_id": m.get("v1_match_id", ""),
                "audio": str(wav_p),
            })
        ds = Dataset.from_list(items)
        return ds.cast_column("audio", Audio(sampling_rate=24000))

    train_ds = load_split(args.snac_dir / "train.jsonl")
    val_ds = load_split(args.snac_dir / "val.jsonl")

    if args.skip_upload:
        print("--skip-upload set; done locally.", flush=True)
        return 0

    api = HfApi()
    api.create_repo(args.v2_repo, repo_type="dataset", exist_ok=True, private=False)

    ds_dict = DatasetDict({"train": train_ds, "validation": val_ds})
    ds_dict.push_to_hub(args.v2_repo, private=False)

    # Upload SNAC JSONLs, reports, voiceprint, and README
    for local_p, repo_p in [
        (args.snac_dir / "train.jsonl", "snac/train.jsonl"),
        (args.snac_dir / "val.jsonl", "snac/val.jsonl"),
        (args.confirmed_dir / "manifest.json", "manifest.json"),
        (args.confirmed_dir / "v1_vs_v2_report.json", "v1_vs_v2_report.json"),
        (args.centroid, "voiceprint/voiceprint_centroid.npy"),
    ]:
        api.upload_file(path_or_fileobj=str(local_p), path_in_repo=repo_p, repo_id=args.v2_repo, repo_type="dataset")

    readme = f"""---
language:
- en
license: other
task_categories:
- text-to-speech
- audio-to-audio
tags:
- orpheus-3b
- snac
- prosody
- studio-audio
- mossformer2
---

# Uncle Ruckus Prosody v2 — Clean Booth + MossFormer2_SE_48K Edition

Clean v2 re-extraction of the confirmed Uncle Ruckus studio dataset from **55 lossless 48 kHz studio FLACs** (S01–S04), replacing `htdemucs` (which caused high-frequency static/hiss) with **raw untouched studio audio + native 48 kHz `MossFormer2_SE_48K`** and natural vocal-release tails.

## V1 → V2 Improvements
1. **Zero Demucs hiss:** Untouched raw studio FLAC / 5.1 Center (`FC`) when `bg_ratio <= 0.08` (**{n_raw} clips**); native 48 kHz `MossFormer2_SE_48K` when `0.08 < bg_ratio <= 0.28` (**{n_mf2} clips**); heavy music/SFX (`> 0.28`) and high noise-floor clips (`p10 > 0.004`) dropped.
2. **Natural endings (fixes abrupt cutoff):** 20 ms vocal-energy tail tracking (`+250 ms` natural vocal release), adjacent-cue interruption filtering (`< 220 ms` gap dropped), `15 ms`/`35 ms` cosine fades, and `60 ms` lead + **`300 ms` clean trailing silence** before SNAC `EOS_ID`.
3. **Confirmed Ruckus only:** Cross-matched directly against the {len(v1_rows)} confirmed v1 Ruckus utterances (`lewenberg/uncle-ruckus-prosody`) + Whisper-large-v3-turbo verbatim verification.

## Splits & Stats
- **train:** {len(train_ds)} clips
- **validation:** {len(val_ds)} clips
- **total:** {len(train_ds) + len(val_ds)} clips ({report['total_duration_min']} min)
- **raw untouched studio / MossFormer2_SE_48K:** {n_raw} / {n_mf2}
- **avg quiet-frame noise floor (`p10`):** `{report['avg_noise_floor_p10']}`
"""
    api.upload_file(
        path_or_fileobj=readme.encode("utf-8"),
        path_in_repo="README.md",
        repo_id=args.v2_repo,
        repo_type="dataset",
    )
    print(f"Uploaded complete v2 dataset -> https://huggingface.co/datasets/{args.v2_repo}", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
