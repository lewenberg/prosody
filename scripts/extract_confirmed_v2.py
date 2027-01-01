#!/usr/bin/env python3
"""Re-extract the exact 266 confirmed Uncle Ruckus clips from raw 48 kHz studio FLACs + SRTs
WITHOUT Demucs — using untouched raw 5.1 Center (FC) / studio audio when clean, and native
48 kHz MossFormer2_SE_48K when light background SFX/music is present.

Also trims every clip with vocal-energy tail tracking (+250 ms natural release), adds
60 ms lead + 300 ms clean trailing silence before SNAC encoding, writes a v1-vs-v2
comparison report, and pushes the finished dataset to Hugging Face.
"""

from __future__ import annotations

import argparse
import json
import re
import subprocess
import sys
import time
from pathlib import Path

import librosa
import numpy as np
import soundfile as sf
import torch
import torchaudio
from datasets import Audio, Dataset, DatasetDict
from huggingface_hub import HfApi, hf_hub_download
from pyannote.audio import Inference, Model

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from scripts.batch_extract_ruckus import (
    MossFormer2Enhancer,
    extract_raw_mono_48k,
    frame_rms_20ms,
    parse_srt,
)


def tokenize_words(s: str) -> list[str]:
    return re.findall(r"[a-z0-9']+", s.lower())


def f1_word_overlap(a: str, b: str) -> float:
    wa = set(tokenize_words(a))
    wb = set(tokenize_words(b))
    if not wa or not wb:
        return 0.0
    inter = len(wa & wb)
    if inter == 0:
        return 0.0
    p = inter / len(wa)
    r = inter / len(wb)
    return 2 * p * r / (p + r)


def load_v1_confirmed(v1_repo: str) -> list[dict]:
    rows = []
    for split, fname in (("train", "snac/train.jsonl"), ("validation", "snac/val.jsonl")):
        p = hf_hub_download(v1_repo, fname, repo_type="dataset")
        for line in Path(p).read_text(encoding="utf-8").splitlines():
            if not line.strip():
                continue
            r = json.loads(line)
            ep = r["id"].split("_")[0]
            rows.append({
                "id": r["id"],
                "split": split,
                "episode": ep,
                "text": r["text"],
                "duration": float(r.get("duration", 0.0)),
            })
    return rows


def match_v1_to_srt_span(cues: list[dict], v1_text: str, v1_dur: float) -> tuple[int, int, float] | None:
    """Find contiguous SRT cue span [i..j] maximizing word F1 + duration agreement with v1 clip."""
    best: tuple[int, int, float] | None = None
    best_score = 0.0
    n = len(cues)
    for i in range(n):
        acc_text = ""
        for j in range(i, min(n, i + 10)):
            if j > i and (cues[j]["start"] - cues[j - 1]["end"]) > 1.2:
                break
            acc_text = (acc_text + " " + cues[j]["text"]).strip()
            span_dur = cues[j]["end"] - cues[i]["start"]
            if span_dur > max(v1_dur + 4.0, 22.0):
                break
            f1 = f1_word_overlap(acc_text, v1_text)
            if f1 < 0.25:
                continue
            dur_pen = 1.0 - min(0.4, abs(span_dur - v1_dur) / max(v1_dur, 2.0) * 0.25)
            score = f1 * dur_pen
            if score > best_score:
                best_score = score
                best = (i, j, f1)
    return best


def refine_bounds_on_clean(
    enh_win: np.ndarray,
    sr: int,
    lead_pad_s: float = 0.10,
    tail_pad_s: float = 0.25,
) -> tuple[int, int, bool]:
    """Find first/last voiced 20 ms frame on clean MossFormer2 envelope and preserve natural vocal tail."""
    frms = frame_rms_20ms(enh_win, sr)
    if len(frms) < 5:
        return 0, len(enh_win), False
    peak_rms = float(np.percentile(frms, 95))
    thr = max(0.005, 0.08 * peak_rms)
    voiced = np.where(frms >= thr)[0]
    if len(voiced) == 0:
        return 0, len(enh_win), True
    s_s = max(0.0, float(voiced[0]) * 0.02 - lead_pad_s)
    e_s = min(len(enh_win) / sr, float(voiced[-1] + 1) * 0.02 + tail_pad_s)
    s_i = int(s_s * sr)
    e_i = int(e_s * sr)
    # Only flag as hard-cut if the very final 30 ms is still blasting loud AND pinned to window end
    tail30 = enh_win[max(s_i, e_i - int(0.03 * sr)) : e_i]
    clip = enh_win[s_i:e_i]
    tail_rms = float(np.sqrt(np.mean(tail30 * tail30) + 1e-12)) if len(tail30) else 0.0
    clip_rms = float(np.sqrt(np.mean(clip * clip) + 1e-12)) if len(clip) else 1e-6
    is_hard_cut = (tail_rms > 0.50 * clip_rms) and (e_i >= len(enh_win) - int(0.02 * sr))
    return s_i, e_i, is_hard_cut


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--audio-root", type=Path, required=True)
    ap.add_argument("--centroid", type=Path, required=True)
    ap.add_argument("--out-dir", type=Path, required=True)
    ap.add_argument("--snac-dir", type=Path, required=True)
    ap.add_argument("--v1-repo", default="lewenberg/uncle-ruckus-prosody")
    ap.add_argument("--v2-repo", default="lewenberg/uncle-ruckus-prosody-v2")
    ap.add_argument("--raw-bg-ratio", type=float, default=0.10, help="Keep untouched raw studio FLAC when bg_ratio <= this")
    ap.add_argument("--max-bg-ratio", type=float, default=0.55, help="Drop clips with extreme music/SFX when bg_ratio > this")
    ap.add_argument("--max-noise-floor", type=float, default=0.004, help="Drop clips whose p10 20ms quiet-frame RMS > this")
    ap.add_argument("--min-wespeaker", type=float, default=0.55, help="Sanity speaker check on matched confirmed span")
    ap.add_argument("--tail-pad-ms", type=float, default=250.0)
    ap.add_argument("--skip-upload", action="store_true")
    args = ap.parse_args()

    t_all = time.time()
    v1_rows = load_v1_confirmed(args.v1_repo)
    v1_by_ep: dict[str, list[dict]] = {}
    for r in v1_rows:
        v1_by_ep.setdefault(r["episode"], []).append(r)
    print(f"Loaded {len(v1_rows)} confirmed v1 Ruckus clips across {len(v1_by_ep)} episodes", flush=True)

    # Index studio FLACs by episode tag (S01E01, ...)
    flac_by_ep: dict[str, Path] = {}
    for p in sorted(args.audio_root.rglob("*.flac")):
        m = re.search(r"S\d\dE\d\d", p.name)
        if m:
            flac_by_ep[m.group(0)] = p

    centroid = np.load(str(args.centroid)).astype(np.float32).reshape(-1)
    centroid = centroid / (np.linalg.norm(centroid) + 1e-8)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    ws_model = Model.from_pretrained("pyannote/wespeaker-voxceleb-resnet34-LM")
    ws_infer = Inference(ws_model, window="whole", device=device)
    enhancer = MossFormer2Enhancer()

    args.out_dir.mkdir(parents=True, exist_ok=True)
    kept: list[dict] = []
    dropped: list[dict] = []

    for ep_idx, (ep, ep_rows) in enumerate(sorted(v1_by_ep.items()), start=1):
        flac = flac_by_ep.get(ep)
        if not flac or not flac.with_suffix(".srt").exists():
            for r in ep_rows:
                dropped.append({"id": r["id"], "reason": "missing_flac_or_srt"})
            continue

        raw_mono, sr = extract_raw_mono_48k(flac)
        cues = parse_srt(flac.with_suffix(".srt"))
        total_dur = len(raw_mono) / sr
        ep_kept = 0
        ep_raw = 0

        for r in ep_rows:
            match = match_v1_to_srt_span(cues, r["text"], r["duration"])
            if match is None:
                dropped.append({"id": r["id"], "reason": "no_srt_match"})
                continue
            ci, cj, f1 = match
            c_start = cues[ci]["start"]
            c_end = cues[cj]["end"]
            next_start = cues[cj + 1]["start"] if (cj + 1) < len(cues) else None

            # Generous window bounded before next cue so we never bleed into another character
            w_start = max(0.0, c_start - 0.20)
            w_end = min(total_dur, c_end + 0.65)
            if next_start is not None:
                w_end = min(w_end, max(c_end + 0.05, next_start - 0.04))
            if w_end <= w_start + 0.4:
                dropped.append({"id": r["id"], "reason": "window_too_short"})
                continue

            raw_win = raw_mono[int(w_start * sr) : int(w_end * sr)]
            enh_win = enhancer.enhance_48k(raw_win)

            # Speaker sanity check on clean MossFormer2 window
            w16 = torchaudio.functional.resample(torch.from_numpy(enh_win).unsqueeze(0), sr, 16000)
            emb = ws_infer({"waveform": w16, "sample_rate": 16000})
            vec = np.asarray(emb, dtype=np.float32).reshape(-1)
            sim = float(np.dot(vec / (np.linalg.norm(vec) + 1e-8), centroid))
            if sim < args.min_wespeaker:
                dropped.append({"id": r["id"], "reason": f"low_wespeaker_{sim:.2f}"})
                continue

            s_i, e_i, is_hard_cut = refine_bounds_on_clean(
                enh_win, sr, lead_pad_s=0.10, tail_pad_s=args.tail_pad_ms / 1000.0
            )
            if is_hard_cut:
                dropped.append({"id": r["id"], "reason": "hard_cut_end"})
                continue

            raw_clip = raw_win[s_i:e_i]
            enh_clip = enh_win[s_i:e_i]
            dur_s = len(enh_clip) / sr
            if dur_s < 1.0 or dur_s > 21.0:
                dropped.append({"id": r["id"], "reason": f"bad_dur_{dur_s:.2f}"})
                continue

            # Measure background energy removed by MossFormer2 + noise floors
            removed = raw_clip - enh_clip
            speech_rms = float(np.sqrt(np.mean(enh_clip * enh_clip) + 1e-12))
            bg_rms = float(np.sqrt(np.mean(removed * removed) + 1e-12))
            bg_ratio = bg_rms / (speech_rms + 1e-8)

            raw_p10 = float(np.percentile(frame_rms_20ms(raw_clip, sr), 10))
            enh_p10 = float(np.percentile(frame_rms_20ms(enh_clip, sr), 10))

            if bg_ratio > args.max_bg_ratio:
                dropped.append({"id": r["id"], "reason": f"heavy_bg_{bg_ratio:.2f}"})
                continue

            if bg_ratio <= args.raw_bg_ratio and raw_p10 <= 0.002:
                clip_src = raw_clip
                source_tag = "raw_studio"
                nf = raw_p10
                ep_raw += 1
            else:
                clip_src = enh_clip
                source_tag = "mossformer2_48k"
                nf = enh_p10

            if nf > args.max_noise_floor:
                dropped.append({"id": r["id"], "reason": f"noisy_floor_{nf:.4f}"})
                continue

            clip_24k = librosa.resample(clip_src, orig_sr=sr, target_sr=24000)
            wav_out = args.out_dir / f"{r['id']}.wav"
            txt_out = args.out_dir / f"{r['id']}.txt"
            sf.write(str(wav_out), clip_24k, 24000, subtype="PCM_16")
            txt_out.write_text(r["text"].strip() + "\n", encoding="utf-8")

            kept.append({
                "id": r["id"],
                "split": r["split"],
                "episode": ep,
                "start": round(w_start + s_i / sr, 2),
                "end": round(w_start + e_i / sr, 2),
                "dur": round(len(clip_24k) / 24000.0, 2),
                "v1_dur": round(r["duration"], 2),
                "sim": round(sim, 4),
                "srt_f1": round(f1, 3),
                "source": source_tag,
                "bg_ratio": round(bg_ratio, 4),
                "raw_noise_floor": round(raw_p10, 5),
                "noise_floor": round(nf, 5),
                "text": r["text"].strip(),
                "wav": wav_out.name,
            })
            ep_kept += 1

        print(
            f"[{ep_idx:02d}/{len(v1_by_ep)}] {ep}: kept {ep_kept}/{len(ep_rows)} ({ep_raw} raw, {ep_kept - ep_raw} mf2) | total kept={len(kept)} dropped={len(dropped)}",
            flush=True,
        )

    drop_reasons: dict[str, int] = {}
    for d in dropped:
        k = re.sub(r"_[0-9.]+$", "", d["reason"])
        drop_reasons[k] = drop_reasons.get(k, 0) + 1

    n_raw = sum(1 for r in kept if r["source"] == "raw_studio")
    n_mf2 = sum(1 for r in kept if r["source"] == "mossformer2_48k")
    total_sec = sum(r["dur"] for r in kept)
    avg_nf = float(np.mean([r["noise_floor"] for r in kept])) if kept else 0.0
    avg_raw_nf = float(np.mean([r["raw_noise_floor"] for r in kept])) if kept else 0.0
    avg_bg = float(np.mean([r["bg_ratio"] for r in kept])) if kept else 0.0

    report = {
        "v1_confirmed_total": len(v1_rows),
        "v2_kept_total": len(kept),
        "v2_dropped_total": len(dropped),
        "drop_reasons": drop_reasons,
        "source_breakdown": {"raw_studio": n_raw, "mossformer2_48k": n_mf2},
        "total_duration_min": round(total_sec / 60.0, 2),
        "avg_noise_floor_p10": round(avg_nf, 5),
        "avg_raw_noise_floor_p10": round(avg_raw_nf, 5),
        "avg_bg_ratio": round(avg_bg, 4),
        "elapsed_sec": round(time.time() - t_all, 1),
    }
    (args.out_dir / "manifest.json").write_text(json.dumps(kept, indent=2), encoding="utf-8")
    (args.out_dir / "v1_vs_v2_report.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    print("\n=== V1 vs V2 COMPARISON REPORT ===", flush=True)
    print(json.dumps(report, indent=2), flush=True)

    if len(kept) < 30:
        print("ERROR: Too few clips kept; aborting SNAC prep & upload.", flush=True)
        return 1

    # Free wespeaker + MossFormer2 GPU memory before SNAC encoding
    del ws_infer, ws_model, enhancer
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    # Run prep_dataset.py (60 ms lead + 300 ms clean trailing silence + cosine fades + SNAC tokenization)
    subprocess.run(
        [
            sys.executable, "-u", str(ROOT / "scripts" / "prep_dataset.py"),
            "--input-dir", str(args.out_dir),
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

    clean_24k_dir = args.snac_dir / "clean_24k"
    meta_by_id = {r["id"]: r for r in kept}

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
    DatasetDict({"train": train_ds, "validation": val_ds}).push_to_hub(args.v2_repo, private=False)

    for local_p, repo_p in [
        (args.snac_dir / "train.jsonl", "snac/train.jsonl"),
        (args.snac_dir / "val.jsonl", "snac/val.jsonl"),
        (args.out_dir / "manifest.json", "manifest.json"),
        (args.out_dir / "v1_vs_v2_report.json", "v1_vs_v2_report.json"),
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

Clean v2 re-extraction of the confirmed Uncle Ruckus studio dataset from **55 lossless 48 kHz studio FLACs** (S01–S04), replacing `htdemucs` with **untouched raw studio audio + native 48 kHz `MossFormer2_SE_48K`** and natural vocal-release tails.

## V1 → V2 Improvements
1. **Zero Demucs hiss:** Untouched raw studio FLAC / 5.1 Center (`FC`) when `bg_ratio <= 0.10` & `raw_p10 <= 0.002` (**{n_raw} clips**); native 48 kHz `MossFormer2_SE_48K` when `bg_ratio <= 0.55` (**{n_mf2} clips**); heavy music/SFX and high noise-floor clips (`p10 > 0.004`) dropped.
2. **Natural endings (fixes abrupt cutoff):** 20 ms vocal-energy tail tracking (`+250 ms` natural vocal release), hard-cut filtering, `15 ms`/`35 ms` cosine edge fades, and `60 ms` lead + **`300 ms` clean trailing silence** before SNAC `EOS_ID`.
3. **Confirmed Ruckus only:** Re-extracted directly from the {len(v1_rows)} confirmed v1 Ruckus utterances (`lewenberg/uncle-ruckus-prosody`) with `wespeaker` verification.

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
