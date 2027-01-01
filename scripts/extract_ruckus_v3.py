#!/usr/bin/env python3
"""v3 Studio Uncle Ruckus extractor: raw 5.1 Front Center (FC) + high-recall wespeaker + zero synthetic silence pad.

Key lessons from v1 & v2:
- NO Demucs (44.1 kHz music-trained -> static hiss)
- NO MossFormer2 gating (gates Ruckus's gravelly rasp between words)
- NO 300ms synthetic zero-pad (caused false-EOS mid-sentence cutoffs & 21% slower speaking pace)
- NO dropping hard-cut rants (those were Ruckus's highest-energy, most expressive lines)
- Uses untouched 48 kHz 5.1 Front Center (FC, channel 2) directly, where studio dialogue sits isolated
  from L/R/Surround music & SFX, and only drops clips with severe mono SFX baked into FC.
"""

from __future__ import annotations

import argparse
import json
import math
import random
import re
import subprocess
import sys
import time
from pathlib import Path

import numpy as np
import soundfile as sf
import torch
from scipy.signal import resample_poly

SR_OUT = 24_000
SR_WSP = 16_000

_SRT_TIME_RE = re.compile(
    r"(\d{2}):(\d{2}):(\d{2})[,.](\d{3})\s*-->\s*(\d{2}):(\d{2}):(\d{2})[,.](\d{3})"
)
_TAG_RE = re.compile(r"<[^>]+>|\{[^}]+\}|\[[^\]]+\]|\([^)]+\)")


def parse_srt(path: Path) -> list[dict]:
    raw = path.read_text(encoding="utf-8", errors="replace")
    blocks = re.split(r"\r?\n\s*\r?\n", raw.strip())
    cues: list[dict] = []
    for blk in blocks:
        lines = [ln.strip() for ln in blk.splitlines() if ln.strip()]
        if len(lines) < 2:
            continue
        m = None
        time_idx = -1
        for i, ln in enumerate(lines[:2]):
            m = _SRT_TIME_RE.search(ln)
            if m:
                time_idx = i
                break
        if not m:
            continue
        h1, m1, s1, ms1, h2, m2, s2, ms2 = map(int, m.groups())
        start = h1 * 3600 + m1 * 60 + s1 + ms1 / 1000.0
        end = h2 * 3600 + m2 * 60 + s2 + ms2 / 1000.0
        txt = " ".join(lines[time_idx + 1 :])
        txt = _TAG_RE.sub(" ", txt)
        txt = re.sub(r"\s+", " ", txt).strip()
        if not txt or end <= start + 0.15:
            continue
        cues.append({"start": start, "end": end, "text": txt})
    return cues


def frame_rms_20ms(x: np.ndarray, sr: int) -> np.ndarray:
    win = max(1, int(sr * 0.02))
    n = (len(x) // win) * win
    if n < win:
        return np.array([float(np.sqrt(np.mean(x * x) + 1e-12))], dtype=np.float32)
    frames = x[:n].reshape(-1, win)
    return np.sqrt(np.mean(frames * frames, axis=1) + 1e-12).astype(np.float32)


def cosine_fade(x: np.ndarray, sr: int, fade_ms: float = 10.0) -> np.ndarray:
    n_fade = min(int(sr * fade_ms / 1000.0), len(x) // 4)
    if n_fade < 2:
        return x
    y = x.copy()
    ramp = 0.5 * (1.0 - np.cos(np.linspace(0.0, np.pi, n_fade, dtype=np.float32)))
    y[:n_fade] *= ramp
    y[-n_fade:] *= ramp[::-1]
    return y


def score_wespeaker(inference, wav_16k: np.ndarray, centroid: np.ndarray) -> float:
    if len(wav_16k) < int(SR_WSP * 0.45):
        return 0.0
    t = torch.from_numpy(wav_16k.astype(np.float32)).unsqueeze(0)
    with torch.inference_mode():
        emb = inference({"waveform": t, "sample_rate": SR_WSP})
    if emb is None:
        return 0.0
    vec = np.asarray(emb, dtype=np.float32).reshape(-1)
    norm = float(np.linalg.norm(vec))
    if norm < 1e-8:
        return 0.0
    vec /= norm
    return float(np.dot(vec, centroid))


def load_fc_and_side(flac_path: Path) -> tuple[np.ndarray, np.ndarray | None, int, int]:
    """Read raw 5.1 Front Center (ch 2) and L/R side mono mix directly at native 48 kHz."""
    data, sr = sf.read(str(flac_path), dtype="float32", always_2d=True)
    n_ch = data.shape[1]
    if n_ch >= 3:
        fc = data[:, 2].copy()
        side = 0.5 * (data[:, 0] + data[:, 1])
    elif n_ch == 2:
        fc = 0.5 * (data[:, 0] + data[:, 1])
        side = 0.5 * (data[:, 0] - data[:, 1])
    else:
        fc = data[:, 0].copy()
        side = None
    return fc, side, sr, n_ch


def resample_to(x: np.ndarray, sr_in: int, sr_out: int) -> np.ndarray:
    if sr_in == sr_out:
        return x.astype(np.float32)
    g = math.gcd(sr_in, sr_out)
    return resample_poly(x, sr_out // g, sr_in // g).astype(np.float32)


def main() -> int:
    ap = argparse.ArgumentParser(description="v3 Studio Uncle Ruckus extractor (raw 5.1 FC, zero synthetic pad)")
    ap.add_argument("--audio-root", type=Path, required=True)
    ap.add_argument("--centroid", type=Path, required=True)
    ap.add_argument("--out-dir", type=Path, required=True)
    ap.add_argument("--cue-threshold", type=float, default=0.62, help="Initial per-cue wespeaker threshold")
    ap.add_argument("--merged-threshold", type=float, default=0.66, help="Final merged-clip wespeaker threshold")
    ap.add_argument("--max-merge-gap", type=float, default=1.4, help="Max gap (s) to merge consecutive Ruckus cues")
    ap.add_argument("--max-clip-sec", type=float, default=18.0)
    ap.add_argument("--min-clip-sec", type=float, default=1.8)
    ap.add_argument("--max-fc-p10", type=float, default=0.015, help="Drop only severe mono-SFX clips above this p10 AND low SNR")
    ap.add_argument("--min-fc-snr-db", type=float, default=14.0)
    ap.add_argument("--whisper-model", default="openai/whisper-large-v3-turbo")
    ap.add_argument("--num-samples", type=int, default=16, help="Number of compressed review MP3s to export")
    args = ap.parse_args()

    from huggingface_hub import hf_hub_download
    from pyannote.audio import Inference, Model

    centroid = np.load(str(args.centroid)).reshape(-1).astype(np.float32)
    centroid /= max(float(np.linalg.norm(centroid)), 1e-8)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    wsp_ckpt = hf_hub_download("pyannote/wespeaker-voxceleb-resnet34-LM", "pytorch_model.bin")
    wsp_model = Model.from_pretrained(wsp_ckpt)
    wsp = Inference(wsp_model, window="whole", device=device)

    flacs = sorted(args.audio_root.rglob("*.flac"))
    print(f"Found {len(flacs)} FLAC files in {args.audio_root}", flush=True)

    clips_dir = args.out_dir / "clips"
    clips_dir.mkdir(parents=True, exist_ok=True)

    manifest: list[dict] = []
    stats = {
        "episodes_scanned": 0,
        "episodes_5_1": 0,
        "cues_total": 0,
        "cues_matched": 0,
        "dropped_low_merged_sim": 0,
        "dropped_heavy_mono_sfx": 0,
        "dropped_too_short": 0,
        "kept": 0,
    }

    t0 = time.time()
    for ep_idx, flac_p in enumerate(flacs, 1):
        srt_p = flac_p.with_suffix(".srt")
        if not srt_p.exists():
            continue
        cues = parse_srt(srt_p)
        if not cues:
            continue

        fc, side, sr, n_ch = load_fc_and_side(flac_p)
        dur_ep = len(fc) / sr
        stats["episodes_scanned"] += 1
        if n_ch >= 5:
            stats["episodes_5_1"] += 1
        stats["cues_total"] += len(cues)

        fc_16k = resample_to(fc, sr, SR_WSP)

        matched_cues: list[dict] = []
        # Merge consecutive/overlapping Ruckus cues by time gap (handles S03-S04 rolling captions
        # AND tiny skipped <0.45s cues in the middle of a monologue). Only break if a clearly
        # non-Ruckus cue (>=0.6s and sim < 0.50) sits between them.
        cue_sims: dict[int, float] = {}
        for idx, cue in enumerate(cues):
            s16 = max(0, int(cue["start"] * SR_WSP))
            e16 = min(len(fc_16k), int(cue["end"] * SR_WSP))
            if e16 - s16 < int(SR_WSP * 0.45):
                continue
            sim = score_wespeaker(wsp, fc_16k[s16:e16], centroid)
            cue_sims[idx] = sim
            if sim >= args.cue_threshold:
                next_start = cues[idx + 1]["start"] if idx + 1 < len(cues) else dur_ep
                prev_end = cues[idx - 1]["end"] if idx > 0 else 0.0
                matched_cues.append({
                    **cue,
                    "sim": sim,
                    "cue_idx": idx,
                    "prev_end": prev_end,
                    "next_start": next_start,
                })
        stats["cues_matched"] += len(matched_cues)

        def has_other_speaker_between(i_prev: int, i_next: int) -> bool:
            for j in range(i_prev + 1, i_next):
                c_dur = cues[j]["end"] - cues[j]["start"]
                if c_dur >= 0.65 and cue_sims.get(j, 1.0) < 0.50:
                    return True
            return False

        merged: list[dict] = []
        for mc in matched_cues:
            if (
                merged
                and (mc["start"] - merged[-1]["end"]) <= args.max_merge_gap
                and (max(mc["end"], merged[-1]["end"]) - merged[-1]["start"]) <= args.max_clip_sec
                and not has_other_speaker_between(merged[-1]["last_cue_idx"], mc["cue_idx"])
            ):
                merged[-1]["end"] = max(merged[-1]["end"], mc["end"])
                merged[-1]["next_start"] = max(merged[-1]["next_start"], mc["next_start"])
                merged[-1]["last_cue_idx"] = mc["cue_idx"]
                if mc["text"] not in merged[-1]["text"]:
                    merged[-1]["text"] = merged[-1]["text"] + " " + mc["text"]
                merged[-1]["sims"].append(mc["sim"])
            else:
                merged.append({
                    "start": mc["start"],
                    "end": mc["end"],
                    "prev_end": mc["prev_end"],
                    "next_start": mc["next_start"],
                    "last_cue_idx": mc["cue_idx"],
                    "text": mc["text"],
                    "sims": [mc["sim"]],
                })

        ep_kept = 0
        for k, seg in enumerate(merged, 1):
            # Gentle natural padding clamped so we never bleed into adjacent speaker
            lead_pad = min(0.05, max(0.0, (seg["start"] - seg["prev_end"]) * 0.4))
            tail_pad = min(0.08, max(0.0, (seg["next_start"] - seg["end"]) * 0.4))
            t_s = max(0.0, seg["start"] - lead_pad)
            t_e = min(dur_ep, seg["end"] + tail_pad)
            clip_dur = t_e - t_s
            if clip_dur < args.min_clip_sec or clip_dur > args.max_clip_sec + 0.5:
                stats["dropped_too_short"] += 1
                continue

            s16 = int(t_s * SR_WSP)
            e16 = int(t_e * SR_WSP)
            merged_sim = score_wespeaker(wsp, fc_16k[s16:e16], centroid)
            if merged_sim < args.merged_threshold:
                stats["dropped_low_merged_sim"] += 1
                continue

            s_sr = int(t_s * sr)
            e_sr = int(t_e * sr)
            clip_fc = fc[s_sr:e_sr]
            rms_frames = frame_rms_20ms(clip_fc, sr)
            fc_p10 = float(np.percentile(rms_frames, 10))
            fc_p90 = float(np.percentile(rms_frames, 90))
            fc_snr_db = float(20.0 * math.log10(max(fc_p90, 1e-6) / max(fc_p10, 1e-6)))
            fc_rms = float(np.sqrt(np.mean(clip_fc * clip_fc) + 1e-12))
            side_ratio = 0.0
            if side is not None:
                clip_side = side[s_sr:e_sr]
                side_rms = float(np.sqrt(np.mean(clip_side * clip_side) + 1e-12))
                side_ratio = side_rms / max(fc_rms, 1e-6)

            if fc_p10 > args.max_fc_p10 and fc_snr_db < args.min_fc_snr_db:
                stats["dropped_heavy_mono_sfx"] += 1
                continue

            clip_24k = resample_to(clip_fc, sr, SR_OUT)
            clip_24k = clip_24k - float(np.mean(clip_24k))
            peak = float(np.max(np.abs(clip_24k)))
            if peak > 1e-4:
                clip_24k = clip_24k * (0.89 / peak)
            clip_24k = cosine_fade(clip_24k, SR_OUT, fade_ms=10.0)

            cid = f"{flac_p.stem}_{k:03d}"
            wav_p = clips_dir / f"{cid}.wav"
            sf.write(str(wav_p), clip_24k, SR_OUT, subtype="PCM_16")
            (clips_dir / f"{cid}.txt").write_text(seg["text"], encoding="utf-8")

            manifest.append({
                "id": cid,
                "episode": flac_p.stem,
                "channels": n_ch,
                "start": round(t_s, 3),
                "end": round(t_e, 3),
                "duration": round(len(clip_24k) / SR_OUT, 3),
                "wespeaker_sim": round(merged_sim, 4),
                "fc_p10": round(fc_p10, 5),
                "fc_snr_db": round(fc_snr_db, 2),
                "side_ratio": round(side_ratio, 3),
                "srt_text": seg["text"],
                "text": seg["text"],
                "wav": str(wav_p),
            })
            ep_kept += 1
            stats["kept"] += 1

        if ep_idx % 5 == 0 or ep_idx == len(flacs):
            tot_min = sum(m["duration"] for m in manifest) / 60.0
            print(
                f"[{ep_idx:2d}/{len(flacs)}] {flac_p.stem} ({n_ch}ch): +{ep_kept} clips | "
                f"total={len(manifest)} clips ({tot_min:.1f} min) | elapsed={time.time()-t0:.0f}s",
                flush=True,
            )

    # Whisper-large-v3-turbo verification on ONLY the matched Ruckus clips
    if args.whisper_model and manifest:
        print(f"\nRunning {args.whisper_model} on {len(manifest)} matched Ruckus clips...", flush=True)
        from transformers import AutoModelForSpeechSeq2Seq, AutoProcessor

        dtype = torch.bfloat16 if torch.cuda.is_available() else torch.float32
        device = "cuda" if torch.cuda.is_available() else "cpu"
        proc = AutoProcessor.from_pretrained(args.whisper_model)
        wmodel = AutoModelForSpeechSeq2Seq.from_pretrained(args.whisper_model, dtype=dtype).to(device).eval()

        t_w = time.time()
        for i, m in enumerate(manifest, 1):
            w24, _ = sf.read(m["wav"], dtype="float32")
            w16 = resample_to(w24, SR_OUT, SR_WSP)
            inp = proc(w16, sampling_rate=SR_WSP, return_tensors="pt").input_features.to(device=device, dtype=dtype)
            with torch.inference_mode():
                ids = wmodel.generate(inp, language="en", task="transcribe", max_new_tokens=192, do_sample=False)
            wtxt = proc.batch_decode(ids, skip_special_tokens=True)[0].strip()
            if wtxt:
                m["whisper_text"] = wtxt
                m["text"] = wtxt
                Path(m["wav"]).with_suffix(".txt").write_text(wtxt, encoding="utf-8")
            if i % 50 == 0 or i == len(manifest):
                print(f"  Whisper {i}/{len(manifest)} ({time.time()-t_w:.0f}s)", flush=True)

    total_sec = sum(m["duration"] for m in manifest)
    summary = {
        "stats": stats,
        "total_clips": len(manifest),
        "total_minutes": round(total_sec / 60.0, 2),
        "avg_duration_s": round(total_sec / max(len(manifest), 1), 2),
        "median_fc_snr_db": round(float(np.median([m["fc_snr_db"] for m in manifest])) if manifest else 0.0, 2),
        "median_fc_p10": round(float(np.median([m["fc_p10"] for m in manifest])) if manifest else 0.0, 5),
    }
    (args.out_dir / "manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    (args.out_dir / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print("\n=== V3 EXTRACTION SUMMARY ===", flush=True)
    print(json.dumps(summary, indent=2), flush=True)

    # Export stratified random review samples compressed to tiny MP3s (48 kbps mono)
    review_dir = args.out_dir / "review_samples"
    review_dir.mkdir(parents=True, exist_ok=True)
    rng = random.Random(42)
    by_dur = sorted(manifest, key=lambda x: x["duration"])
    by_snr = sorted(manifest, key=lambda x: x["fc_snr_db"])
    chosen: list[dict] = []
    seen: set[str] = set()

    def pick_from(pool: list[dict], k: int, tag: str) -> None:
        cands = [x for x in pool if x["id"] not in seen]
        rng.shuffle(cands)
        for item in cands[:k]:
            seen.add(item["id"])
            chosen.append({**item, "sample_tag": tag})

    n = len(manifest)
    if n > 0:
        pick_from(by_dur[int(n * 0.75) :], 5, "long_rant")
        pick_from(by_dur[int(n * 0.30) : int(n * 0.75)], 5, "mid")
        pick_from(by_dur[: int(n * 0.30)], 3, "short")
        pick_from(by_snr[: max(10, int(n * 0.12))], 3, "lowest_snr_check")

    review_index: list[dict] = []
    for idx, item in enumerate(chosen[: args.num_samples], 1):
        mp3_name = f"{idx:02d}_{item['sample_tag']}_{item['id']}_snr{int(item['fc_snr_db'])}dB.mp3"
        mp3_p = review_dir / mp3_name
        subprocess.run(
            ["ffmpeg", "-v", "error", "-y", "-i", item["wav"], "-ac", "1", "-ar", "24000", "-b:a", "48k", str(mp3_p)],
            check=True,
        )
        review_index.append({
            "file": mp3_name,
            "tag": item["sample_tag"],
            "episode": item["episode"],
            "duration": item["duration"],
            "wespeaker_sim": item["wespeaker_sim"],
            "fc_snr_db": item["fc_snr_db"],
            "side_ratio": item["side_ratio"],
            "text": item["text"],
        })
    (review_dir / "index.json").write_text(json.dumps(review_index, indent=2), encoding="utf-8")
    print(f"Exported {len(review_index)} compressed MP3 review samples -> {review_dir}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
