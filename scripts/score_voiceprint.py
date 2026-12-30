#!/usr/bin/env python3
"""Acoustic speaker-verification scoring using pyannote/wespeaker-voxceleb-resnet34-LM.

Builds a voiceprint centroid from human-verified reference clips, scores every clip in
data/processed/manifest.json by cosine similarity, saves `voice_score` into manifest.json,
and optionally applies a strict high-precision cutoff into data/processed/ruckus/ & other/.
"""

from __future__ import annotations

import argparse
import json
import os
import shutil
from pathlib import Path

import numpy as np
import soundfile as sf
import torch
import torchaudio
from pyannote.audio import Inference, Model

ROOT = Path(__file__).resolve().parents[1]
PROCESSED = ROOT / "data" / "processed"
MANIFEST_PATH = PROCESSED / "manifest.json"
RUCKUS_DIR = PROCESSED / "ruckus"
OTHER_DIR = PROCESSED / "other"

# The 14 clips Maslax verified by hand as Uncle Ruckus
DEFAULT_REFS = [
    "5YaljCA2C2E_0000_speaker_0",
    "5YaljCA2C2E_0002_speaker_0",
    "5YaljCA2C2E_0004_speaker_0",
    "5YaljCA2C2E_0006_speaker_0",
    "5YaljCA2C2E_0008_speaker_0",
    "5YaljCA2C2E_0010_speaker_0",
    "5YaljCA2C2E_0012_speaker_0",
    "5YaljCA2C2E_0014_speaker_0",
    "5YaljCA2C2E_0016_speaker_0",
    "5YaljCA2C2E_0018_speaker_0",
    "5YaljCA2C2E_0020_speaker_0",
    "5YaljCA2C2E_0022_speaker_0",
    "5YaljCA2C2E_0024_speaker_0",
    "5YaljCA2C2E_0026_speaker_0",
]


def link_or_copy(src: Path, dst: Path) -> None:
    if dst.exists():
        dst.unlink()
    try:
        os.link(src, dst)
    except OSError:
        shutil.copy2(src, dst)


def sync_clip(row: dict) -> None:
    src_wav = PROCESSED / row["wav"]
    r_wav, r_txt = RUCKUS_DIR / f"{row['id']}.wav", RUCKUS_DIR / f"{row['id']}.txt"
    o_wav, o_txt = OTHER_DIR / f"{row['id']}.wav", OTHER_DIR / f"{row['id']}.txt"
    if row["status"] == "keep":
        link_or_copy(src_wav, r_wav)
        r_txt.write_text(row["text"].strip() + "\n", encoding="utf-8")
        o_wav.unlink(missing_ok=True)
        o_txt.unlink(missing_ok=True)
    elif row["status"] == "drop":
        link_or_copy(src_wav, o_wav)
        o_txt.write_text(row["text"].strip() + "\n", encoding="utf-8")
        r_wav.unlink(missing_ok=True)
        r_txt.unlink(missing_ok=True)
    else:
        r_wav.unlink(missing_ok=True)
        r_txt.unlink(missing_ok=True)
        o_wav.unlink(missing_ok=True)
        o_txt.unlink(missing_ok=True)


def embed_wav(inference: Inference, wav_path: Path) -> np.ndarray | None:
    audio, sr = sf.read(str(wav_path), dtype="float32")
    if audio.ndim > 1:
        audio = audio.mean(axis=1)
    if len(audio) < int(0.4 * sr):
        return None
    waveform = torch.from_numpy(audio).unsqueeze(0)
    if sr != 16000:
        waveform = torchaudio.functional.resample(waveform, sr, 16000)
    emb = inference({"waveform": waveform, "sample_rate": 16000})
    vec = np.asarray(emb, dtype=np.float32).reshape(-1)
    norm = float(np.linalg.norm(vec))
    return (vec / norm) if norm > 1e-8 else None


def save_voiceprint_artifacts(
    out_dir: Path,
    centroid: np.ndarray,
    ref_ids: list[str],
    ref_scores: list[float],
    manifest: list[dict],
    high_thr: float,
    low_thr: float,
) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from scipy.signal import spectrogram

    out_dir.mkdir(parents=True, exist_ok=True)
    np.save(out_dir / "voiceprint_centroid.npy", centroid.astype(np.float32))

    scores = [float(r.get("voice_score", 0.0)) for r in manifest]
    summary = {
        "model": "pyannote/wespeaker-voxceleb-resnet34-LM",
        "embedding_dim": int(centroid.shape[0]),
        "num_reference_clips": len(ref_ids),
        "reference_clip_ids": ref_ids,
        "reference_self_similarity": {
            "min": round(min(ref_scores), 4),
            "median": round(float(np.median(ref_scores)), 4),
            "max": round(max(ref_scores), 4),
        },
        "thresholds": {"high_keep": high_thr, "low_drop": low_thr},
        "counts": {
            "total": len(manifest),
            "high_keep": sum(1 for s in scores if s >= high_thr),
            "borderline": sum(1 for s in scores if low_thr <= s < high_thr),
            "low_drop": sum(1 for s in scores if s < low_thr),
        },
        "minutes": {
            "high_keep": round(sum(r["duration"] for r in manifest if r.get("voice_score", 0.0) >= high_thr) / 60.0, 2),
            "borderline": round(sum(r["duration"] for r in manifest if low_thr <= r.get("voice_score", 0.0) < high_thr) / 60.0, 2),
            "low_drop": round(sum(r["duration"] for r in manifest if r.get("voice_score", 0.0) < low_thr) / 60.0, 2),
        },
    }
    (out_dir / "voiceprint_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")

    # 1. Score distribution histogram
    fig, ax = plt.subplots(figsize=(9, 4.5), dpi=150)
    fig.patch.set_facecolor("#0f1115")
    ax.set_facecolor("#171a21")
    ax.hist(scores, bins=40, range=(0.0, 1.0), color="#60a5fa", edgecolor="#0f1115", alpha=0.9)
    ax.axvline(low_thr, color="#ef4444", linestyle="--", linewidth=1.8, label=f"Drop < {low_thr:.2f}")
    ax.axvline(high_thr, color="#22c55e", linestyle="--", linewidth=1.8, label=f"Keep ≥ {high_thr:.2f}")
    ax.axvspan(high_thr, 1.0, color="#22c55e", alpha=0.10)
    ax.axvspan(0.0, low_thr, color="#ef4444", alpha=0.08)
    ax.set_title("Uncle Ruckus Acoustic Voiceprint — Cosine Similarity Distribution", color="#eef1f7", fontsize=12, pad=10)
    ax.set_xlabel("Cosine Similarity to Reference Centroid (wespeaker-voxceleb-resnet34-LM)", color="#cbd5e1")
    ax.set_ylabel("Clip Count", color="#cbd5e1")
    ax.tick_params(colors="#94a3b8")
    for spine in ax.spines.values():
        spine.set_color("#262b36")
    ax.legend(facecolor="#171a21", edgecolor="#262b36", labelcolor="#eef1f7")
    fig.tight_layout()
    fig.savefig(out_dir / "score_histogram.png", dpi=150)
    plt.close(fig)

    # 2. Spectrograms of 4 representative verified Ruckus reference clips
    by_id = {r["id"]: r for r in manifest}
    ref_rows = [by_id[cid] for cid in ref_ids if cid in by_id]
    ref_rows.sort(key=lambda r: r["duration"])
    picks = [ref_rows[i] for i in sorted({0, len(ref_rows) // 3, (2 * len(ref_rows)) // 3, len(ref_rows) - 1})][:4]

    fig, axes = plt.subplots(len(picks), 2, figsize=(12, 2.6 * len(picks)), dpi=150, gridspec_kw={"width_ratios": [1, 2.2]})
    if len(picks) == 1:
        axes = np.array([axes])
    fig.patch.set_facecolor("#0f1115")
    for idx, row in enumerate(picks):
        audio, sr = sf.read(str(PROCESSED / row["wav"]), dtype="float32")
        if audio.ndim > 1:
            audio = audio.mean(axis=1)
        t = np.arange(len(audio)) / sr

        ax_w, ax_s = axes[idx, 0], axes[idx, 1]
        ax_w.set_facecolor("#171a21")
        ax_w.plot(t, audio, color="#60a5fa", linewidth=0.5)
        ax_w.set_ylim(-1.05, 1.05)
        ax_w.set_title(f"{row['id']} ({row['duration']:.1f}s, sim={row.get('voice_score', 0):.3f})", color="#eef1f7", fontsize=9)
        ax_w.set_ylabel("Amp", color="#94a3b8", fontsize=8)
        ax_w.tick_params(colors="#94a3b8", labelsize=7)
        for sp in ax_w.spines.values():
            sp.set_color("#262b36")

        f, ts, Sxx = spectrogram(audio, fs=sr, nperseg=1024, noverlap=768)
        mask = f <= 8000
        S_db = 10.0 * np.log10(np.maximum(Sxx[mask], 1e-10))
        ax_s.set_facecolor("#171a21")
        ax_s.pcolormesh(ts, f[mask] / 1000.0, S_db, shading="gouraud", cmap="magma")
        preview = (row["text"][:78] + "…") if len(row["text"]) > 78 else row["text"]
        ax_s.set_title(preview, color="#cbd5e1", fontsize=8.5)
        ax_s.set_ylabel("kHz", color="#94a3b8", fontsize=8)
        ax_s.tick_params(colors="#94a3b8", labelsize=7)
        for sp in ax_s.spines.values():
            sp.set_color("#262b36")
        if idx == len(picks) - 1:
            ax_w.set_xlabel("Time (s)", color="#94a3b8", fontsize=8)
            ax_s.set_xlabel("Time (s)", color="#94a3b8", fontsize=8)

    fig.suptitle("Uncle Ruckus — Demucs-Cleaned Reference Waveforms & Spectrograms (0–8 kHz)", color="#eef1f7", fontsize=12, y=0.995)
    fig.tight_layout()
    fig.savefig(out_dir / "spectrogram_references.png", dpi=150)
    plt.close(fig)
    print(f"Saved voiceprint artifacts to {out_dir}", flush=True)


def main() -> None:
    parser = argparse.ArgumentParser(description="Score clips with wespeaker acoustic voiceprint.")
    parser.add_argument("--high-threshold", type=float, default=0.65, help="Auto-keep >= threshold (default: 0.65)")
    parser.add_argument("--low-threshold", type=float, default=0.45, help="Auto-drop < threshold (default: 0.45)")
    parser.add_argument("--voiceprint-dir", type=Path, default=ROOT / "characters" / "ruckus" / "voiceprint",
                        help="Where to save centroid .npy, summary JSON, histogram, and spectrograms")
    parser.add_argument("--apply", action="store_true", help="Apply thresholds to manifest.json and sync ruckus/ & other/")
    args = parser.parse_args()

    device = torch.device("mps" if torch.backends.mps.is_available() else ("cuda" if torch.cuda.is_available() else "cpu"))
    print(f"Loading pyannote/wespeaker-voxceleb-resnet34-LM on {device}...", flush=True)
    model = Model.from_pretrained("pyannote/wespeaker-voxceleb-resnet34-LM")
    inference = Inference(model, window="whole", device=device)

    manifest = json.loads(MANIFEST_PATH.read_text(encoding="utf-8"))
    by_id = {r["id"]: r for r in manifest}

    # Find human-verified reference clips (either marked human_verified or in DEFAULT_REFS)
    ref_ids = [r["id"] for r in manifest if r.get("human_verified") == "keep"]
    if not ref_ids:
        ref_ids = [cid for cid in DEFAULT_REFS if cid in by_id]
        for cid in ref_ids:
            by_id[cid]["human_verified"] = "keep"
    if not ref_ids:
        raise SystemExit("No human-verified reference clips found.")
    print(f"Using {len(ref_ids)} verified Ruckus reference clips to build voiceprint centroid.", flush=True)

    embeddings: dict[str, np.ndarray] = {}
    for i, row in enumerate(manifest, 1):
        wav_path = PROCESSED / row["wav"]
        if not wav_path.is_file():
            continue
        vec = embed_wav(inference, wav_path)
        if vec is not None:
            embeddings[row["id"]] = vec
        if i % 100 == 0 or i == len(manifest):
            print(f"  embedded {i}/{len(manifest)} clips", flush=True)

    ref_vecs = [embeddings[cid] for cid in ref_ids if cid in embeddings]
    centroid = np.mean(ref_vecs, axis=0)
    centroid = centroid / np.linalg.norm(centroid)

    # Check self-similarity of reference clips
    ref_scores = [float(np.dot(embeddings[cid], centroid)) for cid in ref_ids if cid in embeddings]
    print(f"Reference self-scores: min={min(ref_scores):.3f}, median={np.median(ref_scores):.3f}, max={max(ref_scores):.3f}", flush=True)

    for row in manifest:
        vec = embeddings.get(row["id"])
        score = float(np.dot(vec, centroid)) if vec is not None else 0.0
        row["voice_score"] = round(score, 4)

    # Print score histogram
    print("\n=== COSINE SIMILARITY HISTOGRAM ===")
    for lo in [0.80, 0.75, 0.70, 0.65, 0.60, 0.55, 0.50, 0.45, 0.40, 0.30, 0.00]:
        hi = 1.01 if lo == 0.80 else (lo + 0.05 if lo >= 0.40 else (0.40 if lo == 0.30 else 0.30))
        band = [r for r in manifest if lo <= r["voice_score"] < hi]
        mins = sum(r["duration"] for r in band) / 60.0
        print(f"  [{lo:.2f} – {min(hi, 1.0):.2f}): {len(band):3d} clips ({mins:5.1f} min)")

    for cut in [0.70, 0.65, 0.60, 0.55, 0.50]:
        above = [r for r in manifest if r["voice_score"] >= cut]
        mins = sum(r["duration"] for r in above) / 60.0
        print(f"  >= {cut:.2f}: {len(above):3d} clips ({mins:5.1f} min)")

    if args.apply:
        RUCKUS_DIR.mkdir(parents=True, exist_ok=True)
        OTHER_DIR.mkdir(parents=True, exist_ok=True)
        for row in manifest:
            if row.get("human_verified") == "keep":
                row["status"] = "keep"
            elif row["voice_score"] >= args.high_threshold:
                row["status"] = "keep"
            elif row["voice_score"] < args.low_threshold:
                row["status"] = "drop"
            else:
                row["status"] = "unreviewed"
            sync_clip(row)

    # Sort manifest by voice_score descending so boundary review is effortless
    manifest.sort(key=lambda r: -r.get("voice_score", 0.0))
    tmp = MANIFEST_PATH.with_suffix(".json.tmp")
    tmp.write_text(json.dumps(manifest, indent=2, ensure_ascii=False), encoding="utf-8")
    tmp.replace(MANIFEST_PATH)

    if args.voiceprint_dir:
        save_voiceprint_artifacts(
            args.voiceprint_dir, centroid, ref_ids, ref_scores, manifest,
            args.high_threshold, args.low_threshold,
        )

    if args.apply:
        kept = [r for r in manifest if r["status"] == "keep"]
        mid = [r for r in manifest if r["status"] == "unreviewed"]
        drop = [r for r in manifest if r["status"] == "drop"]
        print(
            f"\nApplied thresholds (keep >= {args.high_threshold}, drop < {args.low_threshold}):\n"
            f"  ruckus/ (keep)     : {len(kept)} clips ({sum(r['duration'] for r in kept)/60:.1f} min)\n"
            f"  borderline (review): {len(mid)} clips ({sum(r['duration'] for r in mid)/60:.1f} min)\n"
            f"  other/ (drop)      : {len(drop)} clips ({sum(r['duration'] for r in drop)/60:.1f} min)",
            flush=True,
        )


if __name__ == "__main__":
    main()
