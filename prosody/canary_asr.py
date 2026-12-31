"""Drop-in ASR ears using nvidia/canary-qwen-2.5b (or nvidia/parakeet-tdt-0.6b-v3).

Supports both:
  - Live single-turn transcription (~65-90 ms on RTX PRO 6000 for Canary-Qwen; ~20 ms for Parakeet)
  - Batched offline transcription for dataset preparation
"""

from __future__ import annotations

import tempfile
import wave
from pathlib import Path
from typing import Sequence

import numpy as np
import torch

# PyTorch 2.11+ removed torch.jit.script, which NeMo imports as a decorator.
if not hasattr(torch.jit, "script"):
    torch.jit.script = lambda fn, *args, **kwargs: fn


def _write_temp_wav_16k(audio: np.ndarray, sample_rate: int) -> str:
    if sample_rate != 16_000:
        import librosa

        audio = librosa.resample(np.asarray(audio, dtype=np.float32), orig_sr=sample_rate, target_sr=16_000)
    audio = np.clip(np.asarray(audio, dtype=np.float32), -1.0, 1.0)
    pcm16 = (audio * 32767.0).astype(np.int16)
    tmp = tempfile.NamedTemporaryFile(suffix=".wav", delete=False)
    with wave.open(tmp.name, "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(16_000)
        wf.writeframes(pcm16.tobytes())
    return tmp.name


class CanaryQwenASR:
    """Unified wrapper for NVIDIA Canary-Qwen-2.5B (SALM) and Parakeet-TDT-0.6B-v3."""

    def __init__(
        self,
        model_id: str = "nvidia/canary-qwen-2.5b",
        device: str | None = None,
    ):
        self.model_id = model_id
        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        self._is_salm = "canary-qwen" in model_id.lower()

        if self._is_salm:
            from nemo.collections.speechlm2.models import SALM

            self.model = SALM.from_pretrained(model_id).to(self.device).eval()
        else:
            import nemo.collections.asr as nemo_asr

            self.model = nemo_asr.models.ASRModel.from_pretrained(model_id).to(self.device).eval()

    @torch.inference_mode()
    def transcribe_files(self, wav_paths: Sequence[str | Path], batch_size: int = 16) -> list[str]:
        paths = [str(p) for p in wav_paths]
        if not paths:
            return []

        if self._is_salm:
            results: list[str] = []
            for start in range(0, len(paths), batch_size):
                batch = paths[start : start + batch_size]
                prompts = [
                    [{"role": "user", "content": f"Transcribe the following: {self.model.audio_locator_tag}", "audio": [p]}]
                    for p in batch
                ]
                answer_ids = self.model.generate(prompts=prompts, max_new_tokens=256)
                for ids in answer_ids:
                    results.append(self.model.tokenizer.ids_to_text(ids.cpu()).strip())
            return results

        out = self.model.transcribe(paths, batch_size=batch_size)
        return [item.text.strip() if hasattr(item, "text") else str(item).strip() for item in out]

    @torch.inference_mode()
    def encode_audio(self, audio_16k: np.ndarray) -> torch.Tensor:
        """Extract 12.5 Hz (80 ms/frame) FastConformer encoder states for ConformerTurnHead."""
        wav = torch.from_numpy(np.asarray(audio_16k, dtype=np.float32)).unsqueeze(0).to(self.device)
        wav_len = torch.tensor([wav.shape[1]], dtype=torch.long, device=self.device)

        if self._is_salm:
            fe = self.model.perception.preprocessor
            enc = self.model.perception.encoder
        else:
            fe = self.model.preprocessor
            enc = self.model.encoder

        mel, mel_len = fe(input_signal=wav, length=wav_len)
        enc_out, _ = enc(audio_signal=mel, length=mel_len)
        # NeMo FastConformer outputs [B, D, T] at 8x subsampling (10 ms * 8 = 80 ms = 12.5 Hz)
        return enc_out.transpose(1, 2).contiguous()

    @torch.inference_mode()
    def transcribe_audio(self, audio: np.ndarray, sample_rate: int = 24_000) -> str:
        tmp_path = _write_temp_wav_16k(audio, sample_rate)
        try:
            return self.transcribe_files([tmp_path], batch_size=1)[0]
        finally:
            Path(tmp_path).unlink(missing_ok=True)
