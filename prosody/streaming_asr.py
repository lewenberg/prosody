"""Always-listening streaming Zipformer ASR via sherpa-onnx (pure CPU, <5 ms/frame).

Auto-downloads the compact int8 streaming English Zipformer transducer from Hugging Face
(`csukuangfj/sherpa-onnx-streaming-zipformer-en-2023-06-26`) into HF_HOME.
"""
from __future__ import annotations

from pathlib import Path

import numpy as np

DEFAULT_ZIPFORMER_REPO = "csukuangfj/sherpa-onnx-streaming-zipformer-en-2023-06-26"


def _resolve_zipformer_files(repo_or_dir: str) -> tuple[str, str, str, str]:
    p = Path(repo_or_dir)
    if p.is_dir():
        root = p
    else:
        from huggingface_hub import snapshot_download

        root = Path(
            snapshot_download(
                repo_or_dir,
                allow_patterns=[
                    "tokens.txt",
                    "*encoder*int8*.onnx",
                    "*decoder*int8*.onnx",
                    "*joiner*int8*.onnx",
                    "encoder*.onnx",
                    "decoder*.onnx",
                    "joiner*.onnx",
                ],
            )
        )

    def _pick(prefix: str) -> str:
        int8 = sorted(root.glob(f"{prefix}*int8*.onnx"))
        if int8:
            return str(int8[0])
        any_onnx = sorted(root.glob(f"{prefix}*.onnx"))
        if any_onnx:
            return str(any_onnx[0])
        raise FileNotFoundError(f"Could not find {prefix}*.onnx in {root}")

    tokens = root / "tokens.txt"
    if not tokens.exists():
        raise FileNotFoundError(f"Could not find tokens.txt in {root}")
    return _pick("encoder"), _pick("decoder"), _pick("joiner"), str(tokens)


class StreamingZipformerASR:
    """Per-session streaming 16 kHz Zipformer transducer recognizer."""

    def __init__(
        self,
        repo_or_dir: str = DEFAULT_ZIPFORMER_REPO,
        num_threads: int = 2,
        sample_rate: int = 16000,
    ):
        import sherpa_onnx

        encoder, decoder, joiner, tokens = _resolve_zipformer_files(repo_or_dir)
        self.sample_rate = sample_rate
        self.recognizer = sherpa_onnx.OnlineRecognizer.from_transducer(
            tokens=tokens,
            encoder=encoder,
            decoder=decoder,
            joiner=joiner,
            num_threads=num_threads,
            sample_rate=sample_rate,
            feature_dim=80,
            decoding_method="greedy_search",
            enable_endpoint_detection=True,
            rule1_min_trailing_silence=2.0,
            rule2_min_trailing_silence=0.7,
            rule3_min_utterance_length=20.0,
        )
        self.stream = self.recognizer.create_stream()

    def accept_frame_16k(self, pcm_16k: np.ndarray) -> tuple[str, bool]:
        """Feed an 80 ms 16 kHz float32 frame; returns (live_text, neural_endpoint_hit)."""
        arr = np.asarray(pcm_16k, dtype=np.float32).reshape(-1)
        if arr.size == 0:
            return self.get_text(), False
        self.stream.accept_waveform(self.sample_rate, arr)
        while self.recognizer.is_ready(self.stream):
            self.recognizer.decode_stream(self.stream)
        return self.get_text(), bool(self.recognizer.is_endpoint(self.stream))

    def get_text(self) -> str:
        return str(self.recognizer.get_result(self.stream)).strip()

    def flush_and_reset(self) -> str:
        """Flush trailing context (~240 ms silence) for final word accuracy, then reset stream."""
        tail = np.zeros(int(self.sample_rate * 0.24), dtype=np.float32)
        self.stream.accept_waveform(self.sample_rate, tail)
        self.stream.input_finished()
        while self.recognizer.is_ready(self.stream):
            self.recognizer.decode_stream(self.stream)
        text = self.get_text()
        self.reset()
        return text

    def reset(self) -> None:
        self.stream = self.recognizer.create_stream()
