"""Drop-in StreamingOrpheusMouth for full-duplex serving over localhost vLLM + CUDA SNAC.

Matches the StreamingPhononMouth interface in phonon-duplex:
  - early first-clause flush (5-7 words)
  - sliding-window SNAC decoding every 14-28 tokens (~140 ms TTFA on RTX PRO 6000)
  - <15 ms barge-in cancellation on DuplexTurnHead YIELD
"""

from __future__ import annotations

import asyncio
import json
import re
import time
from typing import AsyncIterator

import aiohttp
import numpy as np
from transformers import AutoTokenizer

from .snac_codec import (
    BASE_OFFSET,
    EOA_ID,
    EOS_ID,
    SOS_ID,
    SNACCodec,
    StreamingSNACDecoder,
    build_inference_prompt,
)

# Strict text normalizer matching the exact character set in Ruckus training data:
# Letters, digits, space, and: ! " % ' , - . : ?
# Strips all <...> tags (including <laugh>), ellipses (... / …), em/en dashes, markdown, emojis, etc.
_TAG_RE = re.compile(r"<[^>]+>")
_STAGE_DIR_RE = re.compile(r"\*[^*]+\*|\[[^\]]+\]|\([^)]+\)")
_ELLIPSIS_RE = re.compile(r"\u2026|\.{2,}")
_ALLOWED_RE = re.compile(r"[^A-Za-z0-9 !\"%',\-.:?]")
_FIRST_CLAUSE_RE = re.compile(r"[,:\-!?\.]+")
_SENTENCE_END_RE = re.compile(r"[!?\.\n]+")


def clean_for_orpheus(text: str) -> str:
    """Normalize LLM output to strictly the characters present in the Ruckus training set."""
    text = _TAG_RE.sub(" ", text)
    text = _STAGE_DIR_RE.sub(" ", text)
    # Normalize unicode punctuation to ASCII training-set equivalents
    text = (
        text.replace("\u2018", "'")
        .replace("\u2019", "'")
        .replace("\u201c", '"')
        .replace("\u201d", '"')
        .replace("\u2014", ", ")
        .replace("\u2013", ", ")
        .replace(";", ", ")
    )
    # Remove all ellipses (... and …)
    text = _ELLIPSIS_RE.sub(", ", text)
    # Drop any remaining characters not present in the training data
    text = _ALLOWED_RE.sub("", text)
    # Clean up punctuation spacing and duplicate commas/periods
    text = re.sub(r"\s+([,!?.:])", r"\1", text)
    text = re.sub(r",\s*([,!?.:])", r"\1", text)
    text = re.sub(r"([!?.:,]){2,}", r"\1", text)
    text = re.sub(r"\s+", " ", text).strip()
    # Strip orphan leading punctuation left behind after tag removal
    text = re.sub(r"^[,.:;!\-\s]+", "", text).strip()
    return text


class StreamingOrpheusMouth:
    """Async clause-buffered Orpheus-3B TTS mouth backed by a localhost vLLM server."""

    def __init__(
        self,
        *,
        vllm_url: str = "http://127.0.0.1:8002",
        model_name: str = "lewenberg/orpheus-3b-ruckus",
        tokenizer_path: str | None = None,
        voice: str = "ruckus",
        temperature: float = 0.45,
        top_p: float = 0.82,
        repetition_penalty: float = 1.1,
        max_tokens: int = 2048,
        snac_device: str | None = None,
    ):
        self.vllm_url = vllm_url.rstrip("/")
        self.model_name = model_name
        self.voice = voice
        self.temperature = temperature
        self.top_p = top_p
        self.repetition_penalty = repetition_penalty
        self.max_tokens = max_tokens

        try:
            self.tokenizer = AutoTokenizer.from_pretrained(tokenizer_path or model_name)
        except Exception:
            try:
                from huggingface_hub import hf_hub_download
                from transformers import PreTrainedTokenizerFast
                tok_file = hf_hub_download(tokenizer_path or model_name, "tokenizer.json")
                self.tokenizer = PreTrainedTokenizerFast(tokenizer_file=tok_file)
            except Exception:
                self.tokenizer = AutoTokenizer.from_pretrained("canopylabs/orpheus-3b-0.1-pretrained")
        self.snac = SNACCodec(device=snac_device)
        # Warm up SNAC CUDA kernels at startup so Turn 1 never hits a 5s JIT freeze
        try:
            t_w = time.perf_counter()
            dummy_toks = [
                BASE_OFFSET + (i % 7) * 4096 + (i % 16)
                for i in range(4 * 7)
            ]
            _ = self.snac.decode(dummy_toks)
            print(f"[SNAC] Warmup done in {(time.perf_counter() - t_w) * 1000:.0f}ms.", flush=True)
        except Exception as e:
            print(f"[SNAC] Warmup skipped: {e}", flush=True)

        self._cancel_event = asyncio.Event()
        self._text_buf = ""
        self._is_first_clause = True

    def start_turn(self) -> None:
        self._cancel_event.clear()
        self._text_buf = ""
        self._is_first_clause = True

    def cancel(self) -> None:
        """Immediately abort active vLLM SSE stream and drop buffered text."""
        self._cancel_event.set()
        self._text_buf = ""

    def push_text_delta(self, delta: str) -> list[str]:
        """Accumulate LLM text deltas and return any ready clauses/sentences to synthesize."""
        self._text_buf += delta
        ready: list[str] = []

        if self._is_first_clause:
            words = self._text_buf.split()
            cut: int | None = None
            # Only cut at punctuation that has >= 5 words BEFORE the cut (never flush 1-word "Aw,"!)
            for m in _FIRST_CLAUSE_RE.finditer(self._text_buf):
                if len(self._text_buf[: m.end()].split()) >= 5:
                    cut = m.end()
                    break
            if cut is None and len(words) >= 10:
                cut = len(self._text_buf)
            if cut is not None:
                chunk = clean_for_orpheus(self._text_buf[:cut])
                self._text_buf = self._text_buf[cut:].lstrip()
                if chunk:
                    ready.append(chunk)
                    self._is_first_clause = False

        while True:
            cut_s: int | None = None
            for m in _SENTENCE_END_RE.finditer(self._text_buf):
                if len(self._text_buf[: m.end()].split()) >= 4:
                    cut_s = m.end()
                    break
            if cut_s is None:
                break
            chunk = clean_for_orpheus(self._text_buf[:cut_s])
            self._text_buf = self._text_buf[cut_s:].lstrip()
            if chunk:
                ready.append(chunk)
                self._is_first_clause = False

        return ready

    def flush_text(self) -> str | None:
        chunk = clean_for_orpheus(self._text_buf)
        self._text_buf = ""
        return chunk or None

    async def synthesize_stream(
        self,
        text: str,
        session: aiohttp.ClientSession | None = None,
        metrics: dict[str, float] | None = None,
    ) -> AsyncIterator[np.ndarray]:
        """Stream 24 kHz float32 audio chunks from vLLM for a single clause/sentence."""
        if self._cancel_event.is_set() or not text.strip():
            return

        t_tok0 = time.perf_counter()
        prompt_ids = build_inference_prompt(self.tokenizer, self.voice, text)
        tok_ms = (time.perf_counter() - t_tok0) * 1000.0
        if metrics is not None:
            metrics["tok_ms"] = metrics.get("tok_ms", 0.0) + tok_ms

        payload = {
            "model": self.model_name,
            "prompt": prompt_ids,
            "max_tokens": self.max_tokens,
            "temperature": self.temperature,
            "top_p": self.top_p,
            "repetition_penalty": self.repetition_penalty,
            "stop_token_ids": [EOS_ID, EOA_ID],
            "stream": True,
            "skip_special_tokens": False,
            "return_tokens_as_token_ids": True,
        }

        def timed_snac_decode(toks: list[int]) -> np.ndarray:
            t_d0 = time.perf_counter()
            out = self.snac.decode(toks)
            if metrics is not None:
                metrics["snac_decode_ms"] = metrics.get("snac_decode_ms", 0.0) + (time.perf_counter() - t_d0) * 1000.0
            return out

        decoder = StreamingSNACDecoder(
            timed_snac_decode,
            min_first_frames=3,
            chunk_frames=4,
            context_frames=2,
            right_context_frames=1,
        )
        # build_inference_prompt already terminates with [SOA_ID, SOS_ID], so
        # completion tokens begin directly with SNAC audio tokens (>= BASE_OFFSET).
        own_session = session is None
        sess = session or aiohttp.ClientSession()
        t_vllm0 = time.perf_counter()
        got_first_tok = False
        clause_tokens = 0

        try:
            async with sess.post(
                f"{self.vllm_url}/v1/completions",
                json=payload,
                timeout=aiohttp.ClientTimeout(total=60),
            ) as resp:
                resp.raise_for_status()
                async for raw_line in resp.content:
                    if self._cancel_event.is_set():
                        return
                    line = raw_line.decode("utf-8", errors="ignore").strip()
                    if not line.startswith("data:"):
                        continue
                    data_str = line[5:].strip()
                    if data_str == "[DONE]":
                        break
                    obj = json.loads(data_str)
                    choices = obj.get("choices") or []
                    if not choices:
                        continue
                    tok_text = choices[0].get("text", "")
                    token_ids = self._extract_token_ids(tok_text)

                    snac_batch: list[int] = []
                    for tid in token_ids:
                        if tid in (EOS_ID, EOA_ID):
                            break
                        if tid == SOS_ID:
                            continue
                        if tid >= BASE_OFFSET:
                            snac_batch.append(tid)

                    if snac_batch:
                        if not got_first_tok:
                            got_first_tok = True
                            if metrics is not None and "vllm_ttft_ms" not in metrics:
                                metrics["vllm_ttft_ms"] = (time.perf_counter() - t_vllm0) * 1000.0
                        clause_tokens += len(snac_batch)
                        for audio_chunk in decoder.push_tokens(snac_batch):
                            if self._cancel_event.is_set():
                                return
                            yield audio_chunk

            if not self._cancel_event.is_set():
                tail = decoder.flush()
                if tail is not None and len(tail) > 0:
                    yield tail
        finally:
            if metrics is not None:
                vllm_ms = (time.perf_counter() - t_vllm0) * 1000.0
                metrics["vllm_ms"] = metrics.get("vllm_ms", 0.0) + vllm_ms
                metrics["snac_tokens"] = metrics.get("snac_tokens", 0.0) + clause_tokens
            if own_session:
                await sess.close()

    def _extract_token_ids(self, text: str) -> list[int]:
        """Parse vLLM `token_id:128266` strings or fall back to tokenizer encoding."""
        if "token_id:" in text:
            return [int(m) for m in re.findall(r"token_id:(\d+)", text)]
        if not text:
            return []
        return self.tokenizer.encode(text, add_special_tokens=False)
