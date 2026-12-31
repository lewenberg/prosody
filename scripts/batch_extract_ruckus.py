#!/usr/bin/env python3
"""Batch-extract high-precision Uncle Ruckus clips from studio FLAC+SRT episodes using Demucs + wespeaker."""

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
from pyannote.audio import Inference, Model

SRT_TIME_RE = re.compile(
    r"(\d{2}):(\d{2}):(\d{2}),(\d{3})\s*-->\s*(\d{2}):(\d{2}):(\d{2}),(\d{3})"
)


def clean_text(text: str) -> str:
    text = re.sub(r"<[^>]+>", "", text)
    text = text.replace("\u2018", "'").replace("\u2019", "'")
    text = text.replace("\u201c", '"').replace("\u201d", '"')
    text = text.replace("\u2014", ", ").replace("\u2013", ", ").replace("...", ".")
    text = re.sub(r"\[[^\]]*\]", "", text)
    text = re.sub(r"\([^)]*\)", "", text)
    text = re.sub(r"\s+", " ", text).strip()
    return text


def is_singing(text: str) -> bool:
    if "♪" in text or "♫" in text:
        return True
    # DVD SRTs often encode musical notes as leading+trailing '?'
    if text.startswith("?") and text.endswith("?"):
        return True
    return False


def is_two_speaker(raw_lines: list[str]) -> bool:
    """DVD SRTs put '- Line A' / '- Line B' when two characters share one cue."""
    dash_lines = sum(1 for ln in raw_lines if re.match(r"^[-–—]\s*", ln))
    return dash_lines >= 2


def parse_srt(srt_path: Path) -> list[dict]:
    raw = srt_path.read_text(encoding="utf-8", errors="ignore")
    blocks = re.split(r"\r?\n\r?\n", raw.strip())
    cues = []
    for b in blocks:
        lines = [ln.strip() for ln in b.splitlines() if ln.strip()]
        if len(lines) < 2:
            continue
        m = None
        text_start = 0
        for idx, ln in enumerate(lines):
            m = SRT_TIME_RE.search(ln)
            if m:
                text_start = idx + 1
                break
        if not m:
            continue
        text_lines = [re.sub(r"<[^>]+>", "", ln).strip() for ln in lines[text_start:]]
        if is_two_speaker(text_lines):
            continue
        h1, m1, s1, ms1, h2, m2, s2, ms2 = map(int, m.groups())
        t0 = h1 * 3600 + m1 * 60 + s1 + ms1 / 1000.0
        t1 = h2 * 3600 + m2 * 60 + s2 + ms2 / 1000.0
        text = clean_text(" ".join(text_lines))
        if not text or is_singing(text) or t1 <= t0:
            continue
        cues.append({"start": t0, "end": t1, "text": text})
    return cues


def word_overlap(a: str, b: str) -> float:
    wa = set(re.findall(r"[a-z0-9']+", a.lower()))
    wb = set(re.findall(r"[a-z0-9']+", b.lower()))
    if not wa or not wb:
        return 0.0
    return len(wa & wb) / min(len(wa), len(wb))


def run_demucs(flac_path: Path, demucs_root: Path) -> Path:
    vocals = demucs_root / "htdemucs" / flac_path.stem / "vocals.wav"
    if vocals.exists() and vocals.stat().st_size > 1_000_000:
        return vocals
    demucs_root.mkdir(parents=True, exist_ok=True)
    info = sf.info(str(flac_path))
    src_for_demucs = flac_path
    tmp_center = None
    if info.channels >= 6:
        # 5.1 surround: channel 2 (FC) is the dedicated studio dialogue track!
        # Demucs naively slices [:2] (FL/FR music+ambience) and drops FC unless we extract FC first.
        data, sr = sf.read(str(flac_path), dtype="float32")
        center = data[:, 2]
        tmp_center = demucs_root / f"{flac_path.stem}.wav"
        sf.write(str(tmp_center), np.stack([center, center], axis=1), sr, subtype="PCM_16")
        src_for_demucs = tmp_center
    subprocess.run(
        [
            sys.executable, "-m", "demucs.separate",
            "-n", "htdemucs",
            "--two-stems=vocals",
            "-o", str(demucs_root),
            str(src_for_demucs),
        ],
        check=True,
        stdout=subprocess.DEVNULL,
    )
    if tmp_center is not None:
        tmp_center.unlink(missing_ok=True)
    return vocals


def main() -> int:
    ap = argparse.ArgumentParser(description="Batch extract studio Uncle Ruckus clips from FLAC+SRT episodes.")
    ap.add_argument("--audio-root", type=Path, required=True)
    ap.add_argument("--centroid", type=Path, required=True)
    ap.add_argument("--out-dir", type=Path, required=True)
    ap.add_argument("--demucs-dir", type=Path, default=Path("/tmp/demucs_work"))
    ap.add_argument("--threshold", type=float, default=0.68)
    ap.add_argument("--min-sec", type=float, default=1.5)
    ap.add_argument("--max-sec", type=float, default=19.5)
    ap.add_argument("--keep-demucs", action="store_true", help="Keep full-episode Demucs vocals WAVs")
    ap.add_argument("--skip-whisper", action="store_true", help="Skip Whisper-large-v3-turbo verbatim verification")
    ap.add_argument("--min-overlap", type=float, default=0.35, help="Min SRT/Whisper word overlap to keep clip")
    ap.add_argument("--only-seasons", nargs="*", default=None, help="Optional season prefixes to process, e.g. S03 S04 (reuses existing clips for other seasons)")
    args = ap.parse_args()

    args.out_dir.mkdir(parents=True, exist_ok=True)
    centroid = np.load(str(args.centroid)).astype(np.float32).reshape(-1)
    centroid = centroid / (np.linalg.norm(centroid) + 1e-8)

    flacs = sorted(args.audio_root.rglob("*.flac"))
    print(f"Found {len(flacs)} studio FLAC episodes under {args.audio_root}", flush=True)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = Model.from_pretrained("pyannote/wespeaker-voxceleb-resnet34-LM")
    inference = Inference(model, window="whole", device=device)

    manifest = []
    total_sec = 0.0
    t_all = time.time()

    # If --only-seasons is set, preserve existing clips from other seasons into manifest
    if args.only_seasons:
        only_set = tuple(args.only_seasons)
        for existing_wav in sorted(args.out_dir.glob("*.wav")):
            if existing_wav.stem.startswith(only_set):
                existing_wav.unlink(missing_ok=True)
                existing_wav.with_suffix(".txt").unlink(missing_ok=True)
                continue
            txt_p = existing_wav.with_suffix(".txt")
            if not txt_p.exists():
                continue
            dur = float(sf.info(str(existing_wav)).duration)
            manifest.append({
                "id": existing_wav.stem,
                "episode": existing_wav.stem.split("_")[0],
                "dur": round(dur, 2),
                "text": txt_p.read_text(encoding="utf-8").strip(),
                "wav": existing_wav.name,
            })
            total_sec += dur
        print(f"Preserved {len(manifest)} existing clips ({total_sec/60:.1f} min) from other seasons", flush=True)

    for ep_idx, flac in enumerate(flacs, start=1):
        srt = flac.with_suffix(".srt")
        if not srt.exists():
            print(f"[{ep_idx:02d}/{len(flacs)}] SKIP (no SRT): {flac.name}", flush=True)
            continue
        m_ep = re.search(r"S\d\dE\d\d", flac.name)
        ep_tag = m_ep.group(0) if m_ep else flac.stem[:20]
        if args.only_seasons and not ep_tag.startswith(tuple(args.only_seasons)):
            continue

        t0 = time.time()
        vocals_path = run_demucs(flac, args.demucs_dir)
        audio, sr = sf.read(str(vocals_path), dtype="float32")
        audio_mono = audio.mean(axis=1) if audio.ndim > 1 else audio
        wav16 = torchaudio.functional.resample(torch.from_numpy(audio_mono).unsqueeze(0), sr, 16000)

        cues = parse_srt(srt)
        ruckus_cues = []
        for c in cues:
            s16 = max(0, int(c["start"] * 16000))
            e16 = min(wav16.shape[1], int(c["end"] * 16000))
            if e16 - s16 < int(0.45 * 16000):
                continue
            seg = wav16[:, s16:e16]
            if float(torch.sqrt(torch.mean(seg ** 2))) < 0.005:
                continue
            emb = inference({"waveform": seg, "sample_rate": 16000})
            vec = np.asarray(emb, dtype=np.float32).reshape(-1)
            n = float(np.linalg.norm(vec))
            if n < 1e-8:
                continue
            sim = float(np.dot(vec / n, centroid))
            if sim >= args.threshold:
                ruckus_cues.append({**c, "sim": sim})

        # Merge adjacent Ruckus cues within 0.6s without exceeding max_sec
        merged = []
        for c in ruckus_cues:
            if merged and (c["start"] - merged[-1]["end"]) <= 0.6 and (c["end"] - merged[-1]["start"]) <= args.max_sec:
                prev = merged[-1]
                prev["end"] = c["end"]
                prev["text"] = prev["text"] + " " + c["text"]
                prev["sims"].append(c["sim"])
            else:
                merged.append({
                    "start": c["start"],
                    "end": c["end"],
                    "text": c["text"],
                    "sims": [c["sim"]],
                })

        ep_clips = 0
        ep_sec = 0.0
        for k, m in enumerate(merged):
            dur = m["end"] - m["start"]
            if dur < args.min_sec or dur > args.max_sec:
                continue
            s_idx = max(0, int((m["start"] - 0.08) * sr))
            e_idx = min(len(audio_mono), int((m["end"] + 0.08) * sr))
            clip = audio_mono[s_idx:e_idx]
            clip_24k = librosa.resample(clip, orig_sr=sr, target_sr=24000)
            clip_id = f"{ep_tag}_{k:03d}"
            wav_out = args.out_dir / f"{clip_id}.wav"
            txt_out = args.out_dir / f"{clip_id}.txt"
            sf.write(str(wav_out), clip_24k, 24000, subtype="PCM_16")
            txt_out.write_text(m["text"].strip() + "\n", encoding="utf-8")
            mean_sim = round(float(np.mean(m["sims"])), 4)
            manifest.append({
                "id": clip_id,
                "episode": ep_tag,
                "start": round(m["start"], 2),
                "end": round(m["end"], 2),
                "dur": round(dur, 2),
                "sim": mean_sim,
                "text": m["text"].strip(),
                "wav": wav_out.name,
            })
            ep_clips += 1
            ep_sec += dur

        total_sec += ep_sec
        if not args.keep_demucs:
            vocals_path.unlink(missing_ok=True)
            no_voc = vocals_path.parent / "no_vocals.wav"
            no_voc.unlink(missing_ok=True)

        print(
            f"[{ep_idx:02d}/{len(flacs)}] {ep_tag}: {ep_clips:2d} clips ({ep_sec:5.1f}s) | {time.time()-t0:.1f}s | running total: {len(manifest)} clips ({total_sec/60:.1f} min)",
            flush=True,
        )

    (args.out_dir / "manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    print(
        f"\nExtraction DONE in {(time.time()-t_all)/60:.1f} min | {len(manifest)} candidate Ruckus clips | {total_sec/60:.2f} min total",
        flush=True,
    )

    if not args.skip_whisper and manifest:
        print("\n=== Running Whisper-large-v3-turbo verbatim verification ===", flush=True)
        del inference, model
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
        from transformers import AutoModelForSpeechSeq2Seq, AutoProcessor
        w_id = "openai/whisper-large-v3-turbo"
        dtype = torch.float16 if torch.cuda.is_available() else torch.float32
        proc = AutoProcessor.from_pretrained(w_id)
        w_model = AutoModelForSpeechSeq2Seq.from_pretrained(w_id, torch_dtype=dtype).to(device)
        w_model.eval()

        kept = []
        dropped = 0
        kept_sec = 0.0
        t_w = time.time()
        for idx, row in enumerate(manifest, start=1):
            wav_p = args.out_dir / row["wav"]
            txt_p = wav_p.with_suffix(".txt")
            y24, _ = sf.read(str(wav_p), dtype="float32")
            y16 = librosa.resample(y24, orig_sr=24000, target_sr=16000)
            feats = proc(y16, sampling_rate=16000, return_tensors="pt").input_features.to(device=device, dtype=dtype)
            with torch.inference_mode():
                gen_ids = w_model.generate(feats, language="en", task="transcribe", max_new_tokens=220)
            w_text = clean_text(proc.batch_decode(gen_ids, skip_special_tokens=True)[0])
            ov = word_overlap(row["text"], w_text)
            if ov < args.min_overlap or len(w_text.split()) < 2:
                dropped += 1
                wav_p.unlink(missing_ok=True)
                txt_p.unlink(missing_ok=True)
                continue
            row["srt_text"] = row["text"]
            row["whisper_text"] = w_text
            row["text"] = w_text
            row["overlap"] = round(ov, 3)
            txt_p.write_text(w_text + "\n", encoding="utf-8")
            kept.append(row)
            kept_sec += row["dur"]
            if idx % 50 == 0 or idx == len(manifest):
                print(f"  Whisper [{idx}/{len(manifest)}] kept={len(kept)} ({kept_sec/60:.1f} min) dropped={dropped}", flush=True)

        (args.out_dir / "manifest.json").write_text(json.dumps(kept, indent=2), encoding="utf-8")
        print(
            f"Whisper verification DONE in {(time.time()-t_w)/60:.1f} min | KEPT {len(kept)} clips ({kept_sec/60:.2f} min) | DROPPED {dropped}",
            flush=True,
        )
    return 0


if __name__ == "__main__":
    sys.exit(main())
