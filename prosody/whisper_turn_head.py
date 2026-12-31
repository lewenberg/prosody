"""Lightweight 12.5 Hz 4-way neural turn-taking head (Whisper-small encoder + DuplexTurnHead).

Compatible with `freeze_omni_turn_4way.pt` checkpoints trained in phonon-duplex:
  0 = LISTEN      (stay quiet / listen to user)
  1 = SPEAK       (take or hold the floor)
  2 = YIELD       (user is barging in -> immediately stop speaking)
  3 = BACKCHANNEL (brief user acknowledgement -> keep speaking)
"""
from __future__ import annotations

import math
from dataclasses import asdict, dataclass
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from transformers import AutoModelForSpeechSeq2Seq, AutoProcessor, WhisperFeatureExtractor, WhisperModel

TURN_LISTEN = 0
TURN_SPEAK = 1
TURN_YIELD = 2
TURN_BACKCHANNEL = 3
TURN_NAMES = ("LISTEN", "SPEAK", "YIELD", "BACKCHANNEL")

WHISPER_SR = 16000
WHISPER_HOP = 320  # 50 Hz
FRAME_HZ = 12.5


@dataclass
class WhisperTurnConfig:
    whisper_name: str = "openai/whisper-small"
    whisper_dim: int = 768
    llm_dim: int = 4096
    adapter_hidden: int = 2048
    downsample_factor: int = 4
    turn_d_model: int = 384
    turn_layers: int = 4
    turn_heads: int = 6
    turn_ff_dim: int = 1024
    turn_dropout: float = 0.1
    aux_dim: int = 4
    num_turn_states: int = 4
    embed_scale: float = 0.05

    @classmethod
    def from_dict(cls, d: dict) -> "WhisperTurnConfig":
        valid = {k: v for k, v in d.items() if k in cls.__dataclass_fields__}
        return cls(**valid)

    def to_dict(self) -> dict:
        return asdict(self)


class CausalConv1d(nn.Module):
    def __init__(self, in_ch: int, out_ch: int, kernel_size: int = 3, stride: int = 2):
        super().__init__()
        self.left_pad = kernel_size - 1
        self.conv = nn.Conv1d(in_ch, out_ch, kernel_size=kernel_size, stride=stride, padding=0)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.conv(F.pad(x, (self.left_pad, 0)))


class AudioAdapter(nn.Module):
    def __init__(self, cfg: WhisperTurnConfig):
        super().__init__()
        d_in = cfg.whisper_dim
        self.conv1 = CausalConv1d(d_in, d_in, kernel_size=3, stride=2)
        self.conv2 = CausalConv1d(d_in, d_in, kernel_size=3, stride=2)
        self.norm_in = nn.LayerNorm(d_in)
        self.fc1 = nn.Linear(d_in, cfg.adapter_hidden)
        self.fc2 = nn.Linear(cfg.adapter_hidden, cfg.llm_dim)
        self.norm_out = nn.LayerNorm(cfg.llm_dim)
        self.scale = nn.Parameter(torch.tensor(cfg.embed_scale, dtype=torch.float32))

    def downsample_12hz(self, h_50hz: torch.Tensor) -> torch.Tensor:
        x = h_50hz.transpose(1, 2)
        x = F.gelu(self.conv1(x))
        x = F.gelu(self.conv2(x))
        return x.transpose(1, 2)


class DuplexTurnHead(nn.Module):
    def __init__(self, cfg: WhisperTurnConfig):
        super().__init__()
        self.cfg = cfg
        self.in_proj = nn.Linear(cfg.whisper_dim + cfg.aux_dim, cfg.turn_d_model)
        self.in_norm = nn.LayerNorm(cfg.turn_d_model)
        layer = nn.TransformerEncoderLayer(
            d_model=cfg.turn_d_model,
            nhead=cfg.turn_heads,
            dim_feedforward=cfg.turn_ff_dim,
            dropout=cfg.turn_dropout,
            activation="gelu",
            batch_first=True,
            norm_first=True,
        )
        self.encoder = nn.TransformerEncoder(layer, num_layers=cfg.turn_layers)
        self.out_norm = nn.LayerNorm(cfg.turn_d_model)
        self.head = nn.Linear(cfg.turn_d_model, cfg.num_turn_states)

    @staticmethod
    def _sinusoidal_pe(T: int, D: int, device: torch.device, dtype: torch.dtype) -> torch.Tensor:
        pos = torch.arange(T, device=device, dtype=torch.float32).unsqueeze(1)
        div = torch.exp(torch.arange(0, D, 2, device=device, dtype=torch.float32) * (-math.log(10000.0) / D))
        pe = torch.zeros(T, D, device=device, dtype=torch.float32)
        pe[:, 0::2] = torch.sin(pos * div)
        pe[:, 1::2] = torch.cos(pos * div)
        return pe.to(dtype)

    def forward(self, feat_12hz: torch.Tensor, aux_feat: torch.Tensor) -> torch.Tensor:
        B, T, _ = feat_12hz.shape
        x = torch.cat([feat_12hz, aux_feat.to(feat_12hz.dtype)], dim=-1)
        x = self.in_norm(self.in_proj(x))
        x = x + self._sinusoidal_pe(T, x.shape[-1], x.device, x.dtype).unsqueeze(0)
        causal_mask = nn.Transformer.generate_square_subsequent_mask(T, device=x.device, dtype=x.dtype)
        x = self.encoder(x, mask=causal_mask, is_causal=True)
        return self.head(self.out_norm(x))


class WhisperTurnEngine:
    """Frozen Whisper-small encoder + 4-way DuplexTurnHead (~0.6 GB VRAM, ~3 ms/call on RTX 4090)."""

    def __init__(self, ckpt_path: str | Path, device: str = "cuda"):
        self.device = torch.device(device if torch.cuda.is_available() else "cpu")
        self.whisper_dtype = torch.bfloat16 if self.device.type == "cuda" else torch.float32

        ckpt = torch.load(str(ckpt_path), map_location="cpu", weights_only=False)
        self.cfg = WhisperTurnConfig.from_dict(ckpt["config"])
        self.num_turn_states = int(self.cfg.num_turn_states)
        self.is_4way = self.num_turn_states >= 4

        print(f"[WhisperTurnEngine] Loading {self.cfg.whisper_name} encoder + 4-way turn head on {self.device}...", flush=True)
        self.feature_extractor = WhisperFeatureExtractor.from_pretrained(self.cfg.whisper_name)
        full_whisper = WhisperModel.from_pretrained(self.cfg.whisper_name, torch_dtype=self.whisper_dtype)
        self.encoder = full_whisper.encoder.to(self.device).eval()
        del full_whisper
        for p in self.encoder.parameters():
            p.requires_grad_(False)

        self.adapter = AudioAdapter(self.cfg).to(self.device, dtype=torch.float32).eval()
        self.turn_head = DuplexTurnHead(self.cfg).to(self.device, dtype=torch.float32).eval()
        if "adapter" in ckpt:
            self.adapter.load_state_dict(ckpt["adapter"])
        if "turn_head" in ckpt:
            self.turn_head.load_state_dict(ckpt["turn_head"])

        # Warm up CUDA kernels so frame 1 is fast
        self.predict(np.zeros(16000, dtype=np.float32), np.zeros((12, 4), dtype=np.float32))
        print(f"[WhisperTurnEngine] Ready ({self.num_turn_states}-way neural turn head).", flush=True)

    @torch.inference_mode()
    def predict(self, wav_16k: np.ndarray, aux_12hz: np.ndarray) -> tuple[int, list[float]]:
        w = np.asarray(wav_16k, dtype=np.float32).reshape(-1)
        if w.size == 0:
            w = np.zeros(WHISPER_HOP * 4, dtype=np.float32)
        valid_frames = min(max(1, math.ceil(w.size / WHISPER_HOP)), 1500)
        feats = self.feature_extractor(
            w, sampling_rate=WHISPER_SR, return_tensors="pt"
        ).input_features.to(device=self.device, dtype=self.whisper_dtype)
        h50 = self.encoder(input_features=feats).last_hidden_state[:, :valid_frames].to(dtype=torch.float32)
        feat_12hz = self.adapter.downsample_12hz(h50)
        aux = torch.from_numpy(aux_12hz).unsqueeze(0).to(device=self.device, dtype=torch.float32)
        T = min(feat_12hz.shape[1], aux.shape[1])
        logits = self.turn_head(feat_12hz[:, :T], aux[:, :T])
        last_logits = logits[0, -1].float()
        probs = [round(v, 3) for v in torch.softmax(last_logits, dim=-1).cpu().tolist()]
        state = int(torch.argmax(last_logits).item())
        return state, probs


_WHISPER_HALLUCINATIONS = {
    "", "you", "thank you", "thank you.", "thanks.", "thanks for watching.",
    "thank you for watching.", "bye.", "bye", "okay.", "hmm.", "uh.", "um.",
    "subtitles by the amara.org community",
}


class WhisperLargeASR:
    """Fast GPU Whisper large-v3-turbo ASR (~1.6 GB VRAM, ~60-90 ms/utterance on RTX 4090)."""

    def __init__(self, model_id: str = "openai/whisper-large-v3-turbo", device: str = "cuda"):
        self.model_id = model_id
        self.device = torch.device(device if torch.cuda.is_available() else "cpu")
        self.dtype = torch.bfloat16 if self.device.type == "cuda" else torch.float32
        print(f"[WhisperLargeASR] Loading {model_id} on {self.device} ({self.dtype})...", flush=True)
        self.processor = AutoProcessor.from_pretrained(model_id)
        self.model = AutoModelForSpeechSeq2Seq.from_pretrained(
            model_id,
            dtype=self.dtype,
            attn_implementation="sdpa",
        ).to(self.device).eval()
        # Warm up CUDA kernels
        self.transcribe(np.zeros(16000, dtype=np.float32))
        print(f"[WhisperLargeASR] Ready ({model_id}).", flush=True)

    @torch.inference_mode()
    def transcribe(self, wav_16k: np.ndarray) -> str:
        w = np.asarray(wav_16k, dtype=np.float32).reshape(-1)
        if w.size < 3200:  # < 200 ms
            return ""
        # Remove DC offset so quiet built-in laptop mics normalize cleanly
        w = w - float(np.mean(w))
        peak = float(np.max(np.abs(w)))
        rms = float(np.sqrt(np.mean(w * w) + 1e-10))
        if peak < 5e-4:
            return ""
        # Normalize quiet laptop mics up to target peak 0.85 without clipping
        if peak < 0.7:
            w = np.clip(w * min(0.85 / peak, 60.0), -1.0, 1.0)
        inp = self.processor(w, sampling_rate=16000, return_tensors="pt").input_features.to(
            device=self.device, dtype=self.dtype
        )
        ids = self.model.generate(
            inp,
            language="en",
            task="transcribe",
            max_new_tokens=96,
            do_sample=False,
        )
        text = self.processor.batch_decode(ids, skip_special_tokens=True)[0].strip()
        print(f"[WhisperASR] dur={w.size/16000:.2f}s rms={rms:.4f} peak={peak:.4f} -> {text!r}", flush=True)
        if text.lower().strip() in _WHISPER_HALLUCINATIONS:
            return ""
        return text

