#!/usr/bin/env python3
"""Train the 4-way echo-proof ConformerTurnHead on JOSIE-Live-0-Duplex-180H.

Uses nvidia/canary-qwen-2.5b's frozen FastConformer encoder (12.5 Hz native!)
so one single encoder powers both turn-taking/barge-in and ASR (zero Whisper).
"""

from __future__ import annotations

import argparse
import random
import sys
import time
from pathlib import Path

import numpy as np
import soundfile as sf
import torch
import torch.nn.functional as F

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from prosody.canary_asr import CanaryQwenASR
from prosody.turn_head import BACKCHANNEL, LISTEN, SPEAK, YIELD, ConformerTurnConfig, ConformerTurnHead

SR = 16_000
FRAME_SAMPLES = 1_280  # 80 ms = 12.5 Hz (matches FastConformer 8x subsampling)


def apply_echo_augmentation(user_wav: np.ndarray, asst_wav: np.ndarray, rng: random.Random) -> np.ndarray:
    """Mix delayed (10-80 ms), attenuated (-25 dB to -3 dB) assistant bleed into user mic."""
    if rng.random() > 0.75:
        return user_wav
    delay = rng.randint(int(0.010 * SR), int(0.080 * SR))
    gain = 10.0 ** (rng.uniform(-25.0, -3.0) / 20.0)
    bleed = np.zeros_like(user_wav)
    if delay < len(user_wav):
        bleed[delay:] = asst_wav[: len(user_wav) - delay] * gain
    return np.clip(user_wav + bleed, -1.0, 1.0)


def frame_rms(wav: np.ndarray, n_frames: int) -> np.ndarray:
    usable = n_frames * FRAME_SAMPLES
    padded = np.zeros(usable, dtype=np.float32)
    padded[: min(len(wav), usable)] = wav[:usable]
    frames = padded.reshape(n_frames, FRAME_SAMPLES)
    return np.sqrt(np.mean(frames**2, axis=1) + 1e-8).astype(np.float32)


def build_4way_labels(user_rms: np.ndarray, asst_rms: np.ndarray, thr: float = 0.015) -> np.ndarray:
    """Derive 12.5 Hz (LISTEN, SPEAK, YIELD, BACKCHANNEL) labels from stereo duplex RMS."""
    t = len(user_rms)
    u_on = user_rms > thr
    a_on = asst_rms > thr
    labels = np.full(t, LISTEN, dtype=np.int64)

    for i in range(t):
        if a_on[i] and not u_on[i]:
            labels[i] = SPEAK
        elif a_on[i] and u_on[i]:
            # Look ahead 10 frames (800 ms): if assistant stops -> YIELD, else BACKCHANNEL.
            future_a = a_on[i + 1 : min(t, i + 11)]
            labels[i] = YIELD if (len(future_a) > 0 and not np.any(future_a[-4:])) else BACKCHANNEL
        else:
            labels[i] = LISTEN
    return labels


def main() -> None:
    parser = argparse.ArgumentParser(description="Train 4-way ConformerTurnHead on stereo duplex audio.")
    parser.add_argument("--data-dir", type=Path, required=True, help="Directory of stereo JOSIE .wav/.flac files")
    parser.add_argument("--asr-model", default="nvidia/canary-qwen-2.5b")
    parser.add_argument("--output", type=Path, default=Path("checkpoints/conformer_turn_4way.pt"))
    parser.add_argument("--steps", type=int, default=2000)
    parser.add_argument("--lr", type=float, default=3e-4)
    parser.add_argument("--chunk-sec", type=float, default=20.0)
    parser.add_argument("--hf-repo", default=None)
    args = parser.parse_args()

    device = "cuda" if torch.cuda.is_available() else "cpu"
    files = sorted(p for p in args.data_dir.rglob("*") if p.suffix.lower() in {".wav", ".flac"})
    if not files:
        raise SystemExit(f"No stereo audio files found under {args.data_dir}")

    print(f"Loading frozen encoder from {args.asr_model} on {device}...", flush=True)
    asr = CanaryQwenASR(args.asr_model, device=device)

    # Probe encoder hidden dim automatically (1024 for Canary-Qwen / Parakeet).
    probe = asr.encode_audio(np.zeros(SR, dtype=np.float32))
    enc_dim = int(probe.shape[-1])
    cfg = ConformerTurnConfig(encoder_dim=enc_dim)
    head = ConformerTurnHead(cfg).to(device).train()
    opt = torch.optim.AdamW(head.parameters(), lr=args.lr, weight_decay=0.01)

    rng = random.Random(42)
    chunk_samples = int(args.chunk_sec * SR)
    t0 = time.time()
    print(f"Training ConformerTurnHead (enc_dim={enc_dim}) on {len(files)} episodes for {args.steps} steps...", flush=True)

    for step in range(1, args.steps + 1):
        path = rng.choice(files)
        wav, sr = sf.read(str(path), dtype="float32")
        if wav.ndim != 2 or wav.shape[1] < 2:
            continue
        if sr != SR:
            import librosa

            u = librosa.resample(wav[:, 0], orig_sr=sr, target_sr=SR)
            a = librosa.resample(wav[:, 1], orig_sr=sr, target_sr=SR)
        else:
            u, a = wav[:, 0], wav[:, 1]

        if len(u) > chunk_samples:
            start = rng.randint(0, len(u) - chunk_samples)
            u = u[start : start + chunk_samples]
            a = a[start : start + chunk_samples]

        u_aug = apply_echo_augmentation(u, a, rng)
        enc = asr.encode_audio(u_aug)  # [1, T, D]
        n_frames = enc.shape[1]

        u_rms = torch.from_numpy(frame_rms(u_aug, n_frames)).view(1, n_frames, 1).to(device)
        a_rms = torch.from_numpy(frame_rms(a, n_frames)).view(1, n_frames, 1).to(device)
        targets = torch.from_numpy(build_4way_labels(frame_rms(u, n_frames), frame_rms(a, n_frames))).unsqueeze(0).to(device)

        logits = head(enc, u_rms, a_rms)
        loss = F.cross_entropy(logits.reshape(-1, cfg.n_classes), targets.reshape(-1))

        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(head.parameters(), 1.0)
        opt.step()

        if step % 100 == 0 or step == args.steps:
            acc = (logits.argmax(dim=-1) == targets).float().mean().item()
            print(f"step {step}/{args.steps} | loss={loss.item():.4f} | acc={acc * 100:.1f}% | {time.time() - t0:.0f}s", flush=True)

    args.output.parent.mkdir(parents=True, exist_ok=True)
    torch.save({"config": cfg.__dict__, "state_dict": head.state_dict()}, args.output)
    print(f"Saved {args.output}", flush=True)

    if args.hf_repo:
        from huggingface_hub import HfApi

        api = HfApi()
        api.create_repo(args.hf_repo, repo_type="model", private=True, exist_ok=True)
        api.upload_file(
            path_or_fileobj=str(args.output),
            path_in_repo=args.output.name,
            repo_id=args.hf_repo,
            repo_type="model",
        )
        print(f"Uploaded -> hf://{args.hf_repo}/{args.output.name}", flush=True)


if __name__ == "__main__":
    main()
