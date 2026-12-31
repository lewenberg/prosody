"""SNAC-24kHz codec helpers, Orpheus 7-token packing, and sliding-window streaming decode."""

from __future__ import annotations

import wave
from pathlib import Path
from typing import Iterable, Sequence

import numpy as np
import torch

# PyTorch 2.11+ removed torch.jit.script, which snac==1.2.1 imports as a decorator.
if not hasattr(torch.jit, "script"):
    torch.jit.script = lambda fn, *args, **kwargs: fn

# Work around PyTorch ARM/KleidiAI MKLDNN depthwise conv1d bug on Apple Silicon CPU.
if torch.backends.mps.is_available():
    torch.backends.mkldnn.enabled = False

from snac import SNAC  # noqa: E402

SAMPLE_RATE = 24_000
FRAME_SAMPLES = 2_048  # 1 SNAC top-level frame = 2048 samples (~85.33 ms at 24 kHz)
TOKENS_PER_FRAME = 7

BOS_ID = 128_000
EOT_ID = 128_009
SOS_ID = 128_257
EOS_ID = 128_258
SOH_ID = 128_259
EOH_ID = 128_260
SOA_ID = 128_261
EOA_ID = 128_262
BASE_OFFSET = 128_266


def interleave_snac_codes(codes: Sequence[torch.Tensor]) -> list[int]:
    """Pack 3-level SNAC codes [1, T], [1, 2T], [1, 4T] into Orpheus 7-token frames."""
    c0, c1, c2 = codes[0][0].tolist(), codes[1][0].tolist(), codes[2][0].tolist()
    n_frames = len(c0)
    out: list[int] = []
    for i in range(n_frames):
        out.append(c0[i] + BASE_OFFSET)
        out.append(c1[2 * i] + BASE_OFFSET + 4096)
        out.append(c2[4 * i] + BASE_OFFSET + 2 * 4096)
        out.append(c2[4 * i + 1] + BASE_OFFSET + 3 * 4096)
        out.append(c1[2 * i + 1] + BASE_OFFSET + 4 * 4096)
        out.append(c2[4 * i + 2] + BASE_OFFSET + 5 * 4096)
        out.append(c2[4 * i + 3] + BASE_OFFSET + 6 * 4096)
    return out


def deinterleave_snac_codes(
    token_ids: Sequence[int],
    *,
    already_offset: bool = False,
) -> tuple[list[int], list[int], list[int]]:
    """Unpack Orpheus 7-token frames back into (layer1, layer2, layer3) code lists."""
    if not already_offset:
        raw = [tok - BASE_OFFSET for tok in token_ids if tok >= BASE_OFFSET]
    else:
        raw = [tok for tok in token_ids if tok >= 0]

    usable = (len(raw) // TOKENS_PER_FRAME) * TOKENS_PER_FRAME
    if usable == 0:
        return [], [], []

    l1, l2, l3 = [], [], []
    for i in range(usable // TOKENS_PER_FRAME):
        base = TOKENS_PER_FRAME * i
        l1.append(max(0, min(4095, raw[base])))
        l2.append(max(0, min(4095, raw[base + 1] - 4096)))
        l3.append(max(0, min(4095, raw[base + 2] - 2 * 4096)))
        l3.append(max(0, min(4095, raw[base + 3] - 3 * 4096)))
        l2.append(max(0, min(4095, raw[base + 4] - 4 * 4096)))
        l3.append(max(0, min(4095, raw[base + 5] - 5 * 4096)))
        l3.append(max(0, min(4095, raw[base + 6] - 6 * 4096)))
    return l1, l2, l3


def build_inference_prompt(tokenizer, voice: str, text: str) -> list[int]:
    """Build Canopy Labs Orpheus-3B inference prompt token IDs ending at SOS_ID."""
    formatted = f"{voice}: {text}" if voice else text
    text_ids = tokenizer(formatted, return_tensors="pt").input_ids[0].tolist()
    if not text_ids or text_ids[0] != BOS_ID:
        text_ids = [BOS_ID] + text_ids
    return [SOH_ID] + text_ids + [EOT_ID, EOH_ID, SOA_ID, SOS_ID]


def build_training_example(
    tokenizer,
    voice: str,
    text: str,
    snac_tokens: Sequence[int],
) -> tuple[list[int], list[int]]:
    """Build (input_ids, labels) with loss masked (-100) through SOS_ID."""
    prefix = build_inference_prompt(tokenizer, voice, text)
    target = list(snac_tokens) + [EOS_ID, EOA_ID]
    input_ids = prefix + target
    labels = [-100] * len(prefix) + target
    return input_ids, labels


class SNACCodec:
    """Thin wrapper around hubertsiuzdak/snac_24khz for encode & decode."""

    def __init__(self, model_id: str = "hubertsiuzdak/snac_24khz", device: str | None = None):
        if device is None:
            device = "cuda" if torch.cuda.is_available() else "cpu"
        self.device = device
        self.model = SNAC.from_pretrained(model_id).to(device).eval()

    @torch.inference_mode()
    def encode(self, wav_24k: np.ndarray) -> list[int]:
        wav = torch.from_numpy(np.asarray(wav_24k, dtype=np.float32))
        if wav.ndim == 1:
            wav = wav.unsqueeze(0).unsqueeze(0)
        elif wav.ndim == 2:
            wav = wav.unsqueeze(0)
        codes = self.model.encode(wav.to(self.device))
        return interleave_snac_codes(codes)

    @torch.inference_mode()
    def decode(self, token_ids: Sequence[int], *, already_offset: bool = False) -> np.ndarray:
        l1, l2, l3 = deinterleave_snac_codes(token_ids, already_offset=already_offset)
        if not l1:
            return np.zeros(0, dtype=np.float32)
        codes = [
            torch.tensor(l1, dtype=torch.long, device=self.device).unsqueeze(0),
            torch.tensor(l2, dtype=torch.long, device=self.device).unsqueeze(0),
            torch.tensor(l3, dtype=torch.long, device=self.device).unsqueeze(0),
        ]
        audio = self.model.decode(codes).cpu().squeeze().numpy().astype(np.float32)
        return np.clip(audio, -1.0, 1.0)


class StreamingSNACDecoder:
    """Sliding-window streaming SNAC decoder with overlap context and 5 ms Hann crossfade.

    Decodes every `chunk_frames` new SNAC frames (default 2 frames = 14 tokens = ~170 ms)
    once `min_first_frames` (default 4 frames = 28 tokens = ~340 ms) have arrived.
    """

    def __init__(
        self,
        decode_fn,
        *,
        min_first_frames: int = 3,
        chunk_frames: int = 2,
        context_frames: int = 2,
        right_context_frames: int = 1,
        crossfade_samples: int = 120,  # 5 ms at 24 kHz
    ):
        self.decode_fn = decode_fn
        self.min_first_frames = min_first_frames
        self.chunk_frames = chunk_frames
        self.context_frames = context_frames
        self.right_context_frames = right_context_frames
        self.crossfade_samples = crossfade_samples
        self.reset()

    def reset(self) -> None:
        self._tokens: list[int] = []
        self._emitted_frames: int = 0
        self._prev_tail: np.ndarray | None = None

    def push_tokens(self, new_tokens: Iterable[int]) -> list[np.ndarray]:
        for tok in new_tokens:
            if tok >= BASE_OFFSET:
                self._tokens.append(tok)

        total_frames = len(self._tokens) // TOKENS_PER_FRAME
        # Hold back `right_context_frames` so every streamed chunk has future conv context
        avail_end = total_frames - self.right_context_frames
        chunks: list[np.ndarray] = []

        if self._emitted_frames == 0:
            if avail_end < self.min_first_frames:
                return chunks
            chunks.append(self._decode_slice(0, avail_end, total_frames))
            self._emitted_frames = avail_end
            return chunks

        while avail_end - self._emitted_frames >= self.chunk_frames:
            end_frame = self._emitted_frames + self.chunk_frames
            chunks.append(self._decode_slice(self._emitted_frames, end_frame, total_frames))
            self._emitted_frames = end_frame
        return chunks

    def flush(self) -> np.ndarray | None:
        total_frames = len(self._tokens) // TOKENS_PER_FRAME
        if total_frames <= self._emitted_frames:
            return None
        audio = self._decode_slice(self._emitted_frames, total_frames, total_frames)
        self._emitted_frames = total_frames
        return audio

    def _decode_slice(self, start_frame: int, end_frame: int, total_frames: int) -> np.ndarray:
        ctx_start = max(0, start_frame - self.context_frames)
        ctx_end = min(total_frames, end_frame + self.right_context_frames)
        tok_slice = self._tokens[ctx_start * TOKENS_PER_FRAME : ctx_end * TOKENS_PER_FRAME]
        full_audio = self.decode_fn(tok_slice)

        # Keep only [start_frame : end_frame], trimming both left and right overlap context.
        ctx_left = start_frame - ctx_start
        new_frames = end_frame - start_frame
        total_slice_frames = max(1, ctx_end - ctx_start)
        samples_per_frame = len(full_audio) / total_slice_frames
        cut_start = int(round(ctx_left * samples_per_frame))
        cut_end = int(round((ctx_left + new_frames) * samples_per_frame))
        out = full_audio[cut_start:cut_end].copy()

        # Apply short linear crossfade at chunk boundary to eliminate clicks.
        if self._prev_tail is not None and len(out) >= self.crossfade_samples:
            cf = min(self.crossfade_samples, len(self._prev_tail), len(out))
            fade_in = np.linspace(0.0, 1.0, cf, dtype=np.float32)
            out[:cf] = self._prev_tail[-cf:] * (1.0 - fade_in) + out[:cf] * fade_in

        if len(out) >= self.crossfade_samples:
            self._prev_tail = out[-self.crossfade_samples :].copy()
        return out


def save_wav_24k(path: str | Path, audio: np.ndarray) -> None:
    audio = np.clip(np.asarray(audio, dtype=np.float32), -1.0, 1.0)
    pcm16 = (audio * 32767.0).astype(np.int16)
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    with wave.open(str(p), "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(SAMPLE_RATE)
        wf.writeframes(pcm16.tobytes())
