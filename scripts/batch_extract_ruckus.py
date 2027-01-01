#!/usr/bin/env python3
"""Batch-extract high-precision Uncle Ruckus clips from studio 48 kHz FLAC+SRT episodes
using raw 5.1 Center (FC) + MossFormer2_SE_48K (ClearerVoice-Studio) + wespeaker."""

from __future__ import annotations

import argparse
import json
import re
import sys
import tempfile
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


def extract_raw_mono_48k(flac_path: Path) -> tuple[np.ndarray, int]:
    """Load untouched studio audio: 5.1 Center (FC) channel if surround, else mono mix, at 48 kHz."""
    data, sr = sf.read(str(flac_path), dtype="float32")
    if data.ndim > 1:
        mono = data[:, 2].astype(np.float32) if data.shape[1] >= 6 else data.mean(axis=1).astype(np.float32)
    else:
        mono = data.astype(np.float32)
    if sr != 48000:
        mono = librosa.resample(mono, orig_sr=sr, target_sr=48000).astype(np.float32)
        sr = 48000
    return mono, sr


class MossFormer2Enhancer:
    """Lazy wrapper around ClearerVoice-Studio's native 48 kHz MossFormer2_SE_48K model."""

    def __init__(self) -> None:
        from clearvoice import ClearVoice
        self._cv = ClearVoice(task="speech_enhancement", model_names=["MossFormer2_SE_48K"])

    def enhance_48k(self, wav_48k: np.ndarray) -> np.ndarray:
        with tempfile.NamedTemporaryFile(suffix=".wav", delete=True) as tmp_in, \
             tempfile.NamedTemporaryFile(suffix=".wav", delete=True) as tmp_out:
            sf.write(tmp_in.name, wav_48k.astype(np.float32), 48000, subtype="PCM_16")
            out_wav = self._cv(input_path=tmp_in.name, online_write=False)
            self._cv.write(out_wav, output_path=tmp_out.name)
            enh, sr_out = sf.read(tmp_out.name, dtype="float32")
        if enh.ndim > 1:
            enh = enh.mean(axis=1)
        if sr_out != 48000:
            enh = librosa.resample(enh, orig_sr=sr_out, target_sr=48000)
        # Align exact sample length to raw_48k for residual SNR measurement
        if len(enh) > len(wav_48k):
            enh = enh[: len(wav_48k)]
        elif len(enh) < len(wav_48k):
            enh = np.pad(enh, (0, len(wav_48k) - len(enh)))
        return enh.astype(np.float32)


def frame_rms_20ms(audio: np.ndarray, sr: int) -> np.ndarray:
    step = max(1, int(0.02 * sr))
    n = len(audio) // step
    if n <= 0:
        return np.zeros(1, dtype=np.float32)
    trimmed = audio[: n * step].reshape(n, step)
    return np.sqrt(np.mean(trimmed * trimmed, axis=1) + 1e-12)


def refine_tail_bounds(
    vocals_mono: np.ndarray,
    sr: int,
    start_s: float,
    end_s: float,
    next_cue_start_s: float | None,
    *,
    lead_pad_s: float = 0.12,
    tail_pad_s: float = 0.25,
    max_lookahead_s: float = 0.75,
) -> tuple[float, float, bool]:
    """Find true end of speech via vocal energy envelope so we never chop the final syllable/breath.

    Returns (refined_start_s, refined_end_s, is_hard_cut).
    """
    total_dur = len(vocals_mono) / sr
    s_win = max(0.0, start_s - 0.25)
    max_end = min(total_dur, end_s + max_lookahead_s)
    if next_cue_start_s is not None:
        max_end = min(max_end, max(end_s, next_cue_start_s - 0.06))
    if max_end <= s_win + 0.3:
        return max(0.0, start_s - lead_pad_s), min(total_dur, end_s + 0.08), True

    seg = vocals_mono[int(s_win * sr) : int(max_end * sr)]
    frms = frame_rms_20ms(seg, sr)
    peak_rms = float(np.percentile(frms, 95)) if len(frms) else 0.0
    speech_thr = max(0.006, 0.10 * peak_rms)
    voiced = np.where(frms >= speech_thr)[0]
    if len(voiced) == 0:
        return max(0.0, start_s - lead_pad_s), min(total_dur, end_s + 0.08), True

    # Start just before first voiced frame; end `tail_pad_s` after last voiced frame
    first_v_s = s_win + float(voiced[0]) * 0.02
    last_v_s = s_win + float(voiced[-1] + 1) * 0.02
    ref_start = max(s_win, first_v_s - lead_pad_s)
    ref_end = min(max_end, last_v_s + tail_pad_s)

    # Detect hard mid-syllable cut: energy still high in the last 40 ms
    tail_seg = vocals_mono[max(0, int((ref_end - 0.04) * sr)) : int(ref_end * sr)]
    clip_seg = vocals_mono[int(ref_start * sr) : int(ref_end * sr)]
    tail_rms = float(np.sqrt(np.mean(tail_seg * tail_seg) + 1e-12)) if len(tail_seg) else 0.0
    clip_rms = float(np.sqrt(np.mean(clip_seg * clip_seg) + 1e-12)) if len(clip_seg) else 1e-6
    is_hard_cut = (tail_rms > 0.35 * clip_rms) and (ref_end >= max_end - 0.03)
    return ref_start, ref_end, is_hard_cut


def main() -> int:
    ap = argparse.ArgumentParser(description="Batch extract studio Uncle Ruckus clips from FLAC+SRT episodes.")
    ap.add_argument("--audio-root", type=Path, required=True)
    ap.add_argument("--centroid", type=Path, required=True)
    ap.add_argument("--out-dir", type=Path, required=True)
    ap.add_argument("--threshold", type=float, default=0.68)
    ap.add_argument("--min-sec", type=float, default=1.5)
    ap.add_argument("--max-sec", type=float, default=19.5)
    ap.add_argument("--skip-whisper", action="store_true", help="Skip Whisper-large-v3-turbo verbatim verification")
    ap.add_argument("--min-overlap", type=float, default=0.35, help="Min SRT/Whisper word overlap to keep clip")
    ap.add_argument("--raw-bg-ratio", type=float, default=0.08, help="Use untouched raw studio FLAC when removed/speech RMS <= this")
    ap.add_argument("--max-bg-ratio", type=float, default=0.28, help="Drop clips with heavy music/SFX (removed/speech RMS > this)")
    ap.add_argument("--max-noise-floor", type=float, default=0.004, help="Drop clips whose p10 20ms quiet-frame RMS exceeds this")
    ap.add_argument("--tail-pad-ms", type=float, default=250.0, help="Natural vocal release tail to preserve after last voiced frame")
    ap.add_argument("--min-next-gap-ms", type=float, default=220.0, help="Drop clips if another SRT cue starts within this gap")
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
    enhancer = MossFormer2Enhancer()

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
        raw_mono, sr = extract_raw_mono_48k(flac)
        wav16 = torchaudio.functional.resample(torch.from_numpy(raw_mono).unsqueeze(0), sr, 16000)

        cues = parse_srt(srt)
        all_starts = [c["start"] for c in cues]
        ruckus_cues = []
        for c_idx, c in enumerate(cues):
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
                next_s = all_starts[c_idx + 1] if (c_idx + 1) < len(all_starts) else None
                ruckus_cues.append({**c, "sim": sim, "next_start": next_s})

        # Merge adjacent Ruckus cues within 0.6s without exceeding max_sec
        merged = []
        for c in ruckus_cues:
            if merged and (c["start"] - merged[-1]["end"]) <= 0.6 and (c["end"] - merged[-1]["start"]) <= args.max_sec:
                prev = merged[-1]
                prev["end"] = c["end"]
                prev["text"] = prev["text"] + " " + c["text"]
                prev["sims"].append(c["sim"])
                prev["next_start"] = c["next_start"]
            else:
                merged.append({
                    "start": c["start"],
                    "end": c["end"],
                    "text": c["text"],
                    "sims": [c["sim"]],
                    "next_start": c["next_start"],
                })

        ep_clips = 0
        ep_raw = 0
        ep_dropped = 0
        ep_sec = 0.0
        total_dur = len(raw_mono) / sr
        for k, m in enumerate(merged):
            dur = m["end"] - m["start"]
            if dur < args.min_sec or dur > args.max_sec:
                continue
            next_s = m.get("next_start")
            if next_s is not None and (next_s - m["end"]) < (args.min_next_gap_ms / 1000.0):
                ep_dropped += 1
                continue

            # Extract generous 48 kHz window & run native 48 kHz MossFormer2_SE_48K on JUST this clip
            w_start = max(0.0, m["start"] - 0.25)
            w_end = min(total_dur, m["end"] + 0.75)
            if next_s is not None:
                w_end = min(w_end, max(m["end"], next_s - 0.06))
            if w_end <= w_start + 0.3:
                ep_dropped += 1
                continue

            raw_win = raw_mono[int(w_start * sr) : int(w_end * sr)]
            enh_win = enhancer.enhance_48k(raw_win)

            # Refine speech start/end on the clean MossFormer2 envelope so we preserve natural vocal release
            rel_start, rel_end, is_hard_cut = refine_tail_bounds(
                enh_win,
                sr,
                m["start"] - w_start,
                m["end"] - w_start,
                (next_s - w_start) if next_s is not None else None,
                tail_pad_s=args.tail_pad_ms / 1000.0,
            )
            if is_hard_cut:
                ep_dropped += 1
                continue

            s_i = max(0, int(rel_start * sr))
            e_i = min(len(raw_win), int(rel_end * sr))
            raw_clip = raw_win[s_i:e_i]
            enh_clip = enh_win[s_i:e_i]
            if len(enh_clip) < int(args.min_sec * sr):
                ep_dropped += 1
                continue

            # Measure removed background/SFX ratio: raw - MossFormer2_enhanced
            removed = raw_clip - enh_clip
            speech_rms = float(np.sqrt(np.mean(enh_clip * enh_clip) + 1e-12))
            bg_rms = float(np.sqrt(np.mean(removed * removed) + 1e-12))
            bg_ratio = bg_rms / (speech_rms + 1e-8)

            if bg_ratio > args.max_bg_ratio:
                ep_dropped += 1
                continue

            if bg_ratio <= args.raw_bg_ratio:
                clip_src = raw_clip
                source_tag = "raw_studio"
                ep_raw += 1
            else:
                clip_src = enh_clip
                source_tag = "mossformer2_48k"

            frms = frame_rms_20ms(clip_src, sr)
            noise_floor = float(np.percentile(frms, 10)) if len(frms) >= 5 else 0.0
            if noise_floor > args.max_noise_floor:
                ep_dropped += 1
                continue

            clip_24k = librosa.resample(clip_src, orig_sr=sr, target_sr=24000)
            actual_dur = len(clip_24k) / 24000.0
            if actual_dur < args.min_sec or actual_dur > args.max_sec + 1.0:
                continue

            clip_id = f"{ep_tag}_{k:03d}"
            wav_out = args.out_dir / f"{clip_id}.wav"
            txt_out = args.out_dir / f"{clip_id}.txt"
            sf.write(str(wav_out), clip_24k, 24000, subtype="PCM_16")
            txt_out.write_text(m["text"].strip() + "\n", encoding="utf-8")
            mean_sim = round(float(np.mean(m["sims"])), 4)
            manifest.append({
                "id": clip_id,
                "episode": ep_tag,
                "start": round(w_start + rel_start, 2),
                "end": round(w_start + rel_end, 2),
                "dur": round(actual_dur, 2),
                "sim": mean_sim,
                "source": source_tag,
                "bg_ratio": round(bg_ratio, 4),
                "noise_floor": round(noise_floor, 5),
                "text": m["text"].strip(),
                "wav": wav_out.name,
            })
            ep_clips += 1
            ep_sec += actual_dur

        total_sec += ep_sec

        print(
            f"[{ep_idx:02d}/{len(flacs)}] {ep_tag}: {ep_clips:2d} clips ({ep_raw} raw, {ep_clips - ep_raw} mf2, {ep_dropped} dropped, {ep_sec:5.1f}s) | {time.time()-t0:.1f}s | running total: {len(manifest)} clips ({total_sec/60:.1f} min)",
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
