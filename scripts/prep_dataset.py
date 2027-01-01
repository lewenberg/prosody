#!/usr/bin/env python3
"""Prepare single-speaker expressive clips for Orpheus-3B full BF16 fine-tuning.

Pipeline:
  1. Discover audio clips (.wav/.flac/.mp3/.m4a) under --input-dir
  2. Convert to 24 kHz mono float32 (preserving natural pauses & breaths)
  3. Optional: strip show music/SFX with Demucs (`htdemucs --two-stems=vocals`)
  4. Filter out clips outside [--min-sec, --max-sec] or near-silent
  5. Load transcripts from matching .txt sidecars / metadata.jsonl, OR transcribe
     automatically with nvidia/canary-qwen-2.5b (or parakeet-tdt-0.6b-v3)
  6. Pre-tokenize with hubertsiuzdak/snac_24khz and write train.jsonl + val.jsonl
"""

from __future__ import annotations

import argparse
import json
import random
import subprocess
import sys
from pathlib import Path

import librosa
import numpy as np
import soundfile as sf
from transformers import AutoTokenizer

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from prosody.snac_codec import SAMPLE_RATE, SNACCodec, build_training_example

AUDIO_EXTS = {".wav", ".flac", ".mp3", ".m4a", ".ogg"}


def run_demucs_vocals(input_wav: Path, demucs_dir: Path) -> Path:
    """Separate vocals with htdemucs so TV music/SFX don't leak into Orpheus."""
    vocals_path = demucs_dir / "htdemucs" / input_wav.stem / "vocals.wav"
    if vocals_path.is_file():
        return vocals_path
    subprocess.run(
        [
            sys.executable,
            "-m",
            "demucs",
            "-n",
            "htdemucs",
            "--two-stems=vocals",
            "-o",
            str(demucs_dir),
            str(input_wav),
        ],
        check=True,
    )
    if not vocals_path.is_file():
        raise FileNotFoundError(f"Demucs did not produce {vocals_path}")
    return vocals_path


def load_metadata_map(input_dir: Path) -> dict[str, str]:
    """Optional metadata.jsonl mapping filename/stem -> transcript."""
    meta_path = input_dir / "metadata.jsonl"
    mapping: dict[str, str] = {}
    if not meta_path.is_file():
        return mapping
    for line in meta_path.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if not line:
            continue
        row = json.loads(line)
        key = row.get("file") or row.get("audio") or row.get("id")
        txt = row.get("text") or row.get("transcript")
        if key and txt:
            mapping[Path(key).name] = txt.strip()
            mapping[Path(key).stem] = txt.strip()
    return mapping


def main() -> None:
    parser = argparse.ArgumentParser(description="Prepare pause-intact SNAC dataset for Orpheus-3B.")
    parser.add_argument("--input-dir", type=Path, required=True, help="Folder of diarized speaker clips")
    parser.add_argument("--output-dir", type=Path, required=True, help="Output folder for train/val jsonl")
    parser.add_argument("--speaker", default="ruckus", help="Voice prefix used in prompts (e.g. ruckus)")
    parser.add_argument("--tokenizer", default="canopylabs/orpheus-3b-0.1-ft")
    parser.add_argument("--demucs", action="store_true", help="Strip background music/SFX via Demucs")
    parser.add_argument("--asr-model", default="nvidia/canary-qwen-2.5b", help="ASR model if transcripts missing")
    parser.add_argument("--skip-asr", action="store_true", help="Only use existing .txt / metadata.jsonl transcripts")
    parser.add_argument("--min-sec", type=float, default=1.5)
    parser.add_argument("--max-sec", type=float, default=20.0)
    parser.add_argument("--min-rms", type=float, default=0.005)
    parser.add_argument("--max-noise-floor", type=float, default=0.004, help="Drop clips with high quiet-frame static floor (p10 20ms RMS)")
    parser.add_argument("--lead-silence-ms", type=float, default=60.0, help="Clean silence prepended before speech")
    parser.add_argument("--trailing-silence-ms", type=float, default=300.0, help="Clean silence appended after vocal decay so Orpheus learns natural endings")
    parser.add_argument("--fade-in-ms", type=float, default=15.0)
    parser.add_argument("--fade-out-ms", type=float, default=35.0)
    parser.add_argument("--val-count", type=int, default=20)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    args.output_dir.mkdir(parents=True, exist_ok=True)
    clean_dir = args.output_dir / "clean_24k"
    clean_dir.mkdir(parents=True, exist_ok=True)
    demucs_dir = args.output_dir / "demucs"

    raw_files = sorted(p for p in args.input_dir.rglob("*") if p.suffix.lower() in AUDIO_EXTS)
    if not raw_files:
        raise SystemExit(f"No audio files found under {args.input_dir}")

    meta_map = load_metadata_map(args.input_dir)
    kept: list[dict] = []
    skipped = 0

    for src in raw_files:
        audio_src = run_demucs_vocals(src, demucs_dir) if args.demucs else src
        wav, _ = librosa.load(str(audio_src), sr=SAMPLE_RATE, mono=True)
        dur = len(wav) / SAMPLE_RATE
        rms = float(np.sqrt(np.mean(wav**2))) if len(wav) else 0.0
        if dur < args.min_sec or dur > args.max_sec or rms < args.min_rms:
            skipped += 1
            continue

        # Drop clips with high background static/hiss floor (p10 of 20 ms frame RMS)
        step20 = int(0.02 * SAMPLE_RATE)
        n20 = len(wav) // step20
        if n20 >= 5 and args.max_noise_floor > 0:
            frms = np.sqrt(np.mean(wav[: n20 * step20].reshape(n20, step20) ** 2, axis=1) + 1e-12)
            if float(np.percentile(frms, 10)) > args.max_noise_floor:
                skipped += 1
                continue

        # Peak-normalize gently to -1 dBFS without compressing dynamic yelling/muttering.
        peak = float(np.max(np.abs(wav)))
        if peak > 0.98:
            wav = wav * (0.95 / peak)

        # Apply smooth cosine edge fades + clean lead/trailing silence so Orpheus learns
        # natural vocal release instead of snapping off mid-consonant at EOS_ID.
        fi = min(len(wav) // 4, int(args.fade_in_ms / 1000.0 * SAMPLE_RATE))
        fo = min(len(wav) // 4, int(args.fade_out_ms / 1000.0 * SAMPLE_RATE))
        if fi > 1:
            wav[:fi] *= 0.5 * (1.0 - np.cos(np.linspace(0.0, np.pi, fi, dtype=np.float32)))
        if fo > 1:
            wav[-fo:] *= 0.5 * (1.0 + np.cos(np.linspace(0.0, np.pi, fo, dtype=np.float32)))
        lead_pad = np.zeros(int(args.lead_silence_ms / 1000.0 * SAMPLE_RATE), dtype=np.float32)
        tail_pad = np.zeros(int(args.trailing_silence_ms / 1000.0 * SAMPLE_RATE), dtype=np.float32)
        wav = np.concatenate([lead_pad, wav, tail_pad], axis=0)
        dur = len(wav) / SAMPLE_RATE

        out_wav = clean_dir / f"{src.stem}.wav"
        sf.write(str(out_wav), wav, SAMPLE_RATE, subtype="PCM_16")

        txt = meta_map.get(src.name) or meta_map.get(src.stem)
        sidecar = src.with_suffix(".txt")
        if not txt and sidecar.is_file():
            txt = sidecar.read_text(encoding="utf-8").strip()

        kept.append({"id": src.stem, "wav": str(out_wav), "duration": round(dur, 3), "text": txt})

    print(f"Kept {len(kept)} clips (skipped {skipped} by duration/silence)", flush=True)

    missing_asr = [row for row in kept if not row["text"]]
    if missing_asr:
        if args.skip_asr:
            kept = [row for row in kept if row["text"]]
            print(f"--skip-asr set: dropped {len(missing_asr)} clips without transcripts", flush=True)
        else:
            from prosody.canary_asr import CanaryQwenASR

            print(f"Transcribing {len(missing_asr)} clips with {args.asr_model}...", flush=True)
            asr = CanaryQwenASR(args.asr_model)
            texts = asr.transcribe_files([row["wav"] for row in missing_asr], batch_size=16)
            for row, txt in zip(missing_asr, texts):
                row["text"] = txt.strip()
            kept = [row for row in kept if row["text"]]

    print("Encoding clips with hubertsiuzdak/snac_24khz...", flush=True)
    tokenizer = AutoTokenizer.from_pretrained(args.tokenizer)
    snac = SNACCodec()

    examples: list[dict] = []
    total_sec = 0.0
    for idx, row in enumerate(kept, 1):
        wav, _ = sf.read(row["wav"], dtype="float32")
        snac_tokens = snac.encode(wav)
        if not snac_tokens:
            continue
        input_ids, labels = build_training_example(tokenizer, args.speaker, row["text"], snac_tokens)
        examples.append(
            {
                "id": row["id"],
                "speaker": args.speaker,
                "text": row["text"],
                "duration": row["duration"],
                "input_ids": input_ids,
                "labels": labels,
            }
        )
        total_sec += row["duration"]
        if idx % 50 == 0 or idx == len(kept):
            print(f"  encoded {idx}/{len(kept)} ({total_sec / 60:.1f} min)", flush=True)

    rng = random.Random(args.seed)
    rng.shuffle(examples)
    val_n = min(args.val_count, max(1, len(examples) // 10))
    val_rows = examples[:val_n]
    train_rows = examples[val_n:]

    train_path = args.output_dir / "train.jsonl"
    val_path = args.output_dir / "val.jsonl"
    train_path.write_text("\n".join(json.dumps(r) for r in train_rows) + "\n", encoding="utf-8")
    val_path.write_text("\n".join(json.dumps(r) for r in val_rows) + "\n", encoding="utf-8")
    print(
        f"Done: {len(train_rows)} train + {len(val_rows)} val ({total_sec / 60:.1f} min total) -> {args.output_dir}",
        flush=True,
    )


if __name__ == "__main__":
    main()
