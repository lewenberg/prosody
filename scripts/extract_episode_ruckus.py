#!/usr/bin/env python3
"""Extract Uncle Ruckus vocal segments from a studio FLAC + SRT episode using Demucs + wespeaker voiceprint."""

from __future__ import annotations

import json
import re
import subprocess
import sys
import time
from pathlib import Path

import numpy as np
import soundfile as sf
import torch
import torchaudio
from pyannote.audio import Inference, Model

SRT_TIME_RE = re.compile(
    r"(\d{2}):(\d{2}):(\d{2}),(\d{3})\s*-->\s*(\d{2}):(\d{2}):(\d{2}),(\d{3})"
)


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
        h1, m1, s1, ms1, h2, m2, s2, ms2 = map(int, m.groups())
        t0 = h1 * 3600 + m1 * 60 + s1 + ms1 / 1000.0
        t1 = h2 * 3600 + m2 * 60 + s2 + ms2 / 1000.0
        text = " ".join(lines[text_start:])
        text = re.sub(r"<[^>]+>", "", text).strip()
        text = re.sub(r"\s+", " ", text)
        if text and t1 > t0:
            cues.append({"start": t0, "end": t1, "text": text})
    return cues


def run_demucs(flac_path: Path, demucs_out: Path) -> Path:
    vocals = demucs_out / "htdemucs" / flac_path.stem / "vocals.wav"
    if vocals.exists() and vocals.stat().st_size > 1_000_000:
        print(f"Reusing existing Demucs vocals: {vocals}", flush=True)
        return vocals
    demucs_out.mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    print(f"Running htdemucs --two-stems=vocals on {flac_path.name}...", flush=True)
    subprocess.run(
        [
            sys.executable, "-m", "demucs.separate",
            "-n", "htdemucs",
            "--two-stems=vocals",
            "-o", str(demucs_out),
            str(flac_path),
        ],
        check=True,
    )
    print(f"Demucs finished in {time.time() - t0:.1f}s -> {vocals}", flush=True)
    return vocals


def main() -> int:
    flac_path = Path(sys.argv[1])
    srt_path = Path(sys.argv[2])
    centroid_path = Path(sys.argv[3])
    out_dir = Path(sys.argv[4])
    threshold = float(sys.argv[5]) if len(sys.argv) > 5 else 0.65

    out_dir.mkdir(parents=True, exist_ok=True)
    centroid = np.load(str(centroid_path)).astype(np.float32).reshape(-1)
    centroid = centroid / (np.linalg.norm(centroid) + 1e-8)

    vocals_path = run_demucs(flac_path, out_dir / "demucs")
    audio, sr = sf.read(str(vocals_path), dtype="float32")
    if audio.ndim > 1:
        audio_mono = audio.mean(axis=1)
    else:
        audio_mono = audio
    total_dur = len(audio_mono) / sr
    print(f"Loaded vocals: sr={sr}, dur={total_dur:.1f}s", flush=True)

    cues = parse_srt(srt_path)
    print(f"Parsed {len(cues)} SRT subtitle cues", flush=True)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = Model.from_pretrained("pyannote/wespeaker-voxceleb-resnet34-LM")
    inference = Inference(model, window="whole", device=device)

    # Resample whole episode once to 16 kHz for fast wespeaker scoring
    wav16 = torchaudio.functional.resample(
        torch.from_numpy(audio_mono).unsqueeze(0), sr, 16000
    )

    scored = []
    for i, c in enumerate(cues):
        s16 = max(0, int(c["start"] * 16000))
        e16 = min(wav16.shape[1], int(c["end"] * 16000))
        if e16 - s16 < int(0.45 * 16000):
            continue
        seg = wav16[:, s16:e16]
        rms = float(torch.sqrt(torch.mean(seg ** 2)))
        if rms < 0.005:
            continue
        emb = inference({"waveform": seg, "sample_rate": 16000})
        vec = np.asarray(emb, dtype=np.float32).reshape(-1)
        n = float(np.linalg.norm(vec))
        if n < 1e-8:
            continue
        sim = float(np.dot(vec / n, centroid))
        scored.append({**c, "idx": i, "sim": round(sim, 4), "dur": round(c["end"] - c["start"], 2)})

    ruckus_cues = [c for c in scored if c["sim"] >= threshold]
    # Merge consecutive Ruckus cues separated by <= 0.6s into clean utterances
    merged = []
    for c in ruckus_cues:
        if merged and (c["start"] - merged[-1]["end"]) <= 0.6:
            prev = merged[-1]
            prev["end"] = c["end"]
            prev["text"] = prev["text"] + " " + c["text"]
            prev["sims"].append(c["sim"])
            prev["sim"] = round(float(np.mean(prev["sims"])), 4)
            prev["dur"] = round(prev["end"] - prev["start"], 2)
        else:
            merged.append({
                "start": c["start"],
                "end": c["end"],
                "dur": c["dur"],
                "sim": c["sim"],
                "sims": [c["sim"]],
                "text": c["text"],
            })

    total_ruckus_sec = sum(m["dur"] for m in merged)
    print(f"\n=== RUCKUS SUMMARY ({flac_path.stem}) ===", flush=True)
    print(f"Cues scored: {len(scored)} | Ruckus cues (>={threshold}): {len(ruckus_cues)} | Merged utterances: {len(merged)}", flush=True)
    print(f"Total Ruckus speaking duration: {total_ruckus_sec:.1f}s ({total_ruckus_sec/60:.2f} min)", flush=True)

    clips_dir = out_dir / "clips"
    clips_dir.mkdir(parents=True, exist_ok=True)
    # Save all merged Ruckus clips (44.1 kHz Demucs mono WAV, +0.1s gentle pad)
    for k, m in enumerate(merged):
        s_idx = max(0, int((m["start"] - 0.1) * sr))
        e_idx = min(len(audio_mono), int((m["end"] + 0.1) * sr))
        clip = audio_mono[s_idx:e_idx]
        fname = f"ruckus_{k:02d}_sim{m['sim']:.3f}_{m['start']:.1f}s.wav"
        sf.write(str(clips_dir / fname), clip, sr, subtype="PCM_16")
        m["file"] = fname
        print(f"  [{k:02d}] {m['start']:6.1f}s–{m['end']:6.1f}s ({m['dur']:4.1f}s) sim={m['sim']:.3f} | {m['text']}", flush=True)

    summary = {
        "episode": flac_path.stem,
        "sr": sr,
        "episode_dur_s": round(total_dur, 2),
        "threshold": threshold,
        "cues_scored": len(scored),
        "ruckus_cues": len(ruckus_cues),
        "merged_utterances": len(merged),
        "total_ruckus_sec": round(total_ruckus_sec, 2),
        "utterances": merged,
    }
    (out_dir / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(f"Saved summary -> {out_dir / 'summary.json'}", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
