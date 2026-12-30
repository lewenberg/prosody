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
from typing import AsyncIterator

import aiohttp
import numpy as np
from transformers import AutoTokenizer

from .snac_codec import (
    BASE_OFFSET,
    EOS_ID,
    SOS_ID,
    SNACCodec,
    StreamingSNACDecoder,
    build_inference_prompt,
)

# Preserve Orpheus expressive tags while stripping markdown / stray *stage directions*.
_ORPHEUS_TAGS = {"<laugh>", "<chuckle>", "<sigh>", "<gasp>", "<groan>", "<cough>", "<yawn>", "<sniffle>"}
_STAGE_DIR_RE = re.compile(r"\*[^*]+\*")
_FIRST_CLAUSE_RE = re.compile(r"[,;:\u2014\-!?\.]+")
_SENTENCE_END_RE = re.compile(r"[!?\.\n]+")


def clean_for_orpheus(text: str) -> str:
    text = _STAGE_DIR_RE.sub("", text)
    text = re.sub(r"\s+", " ", text).strip()
    return text


class StreamingOrpheusMouth:
    """Async clause-buffered Orpheus-3B TTS mouth backed by a localhost vLLM server."""

    def __init__(
        self,
        *,
        vllm_url: str = "http://127.0.0.1:8002",
        model_name: str = "canopylabs/orpheus-3b-0.1-ft",
        tokenizer_path: str | None = None,
        voice: str = "ruckus",
        temperature: float = 0.75,
        top_p: float = 0.95,
        repetition_penalty: float = 1.1,
        max_tokens: int = 1200,
        snac_device: str | None = None,
    ):
        self.vllm_url = vllm_url.rstrip("/")
        self.model_name = model_name
        self.voice = voice
        self.temperature = temperature
        self.top_p = top_p
        self.repetition_penalty = repetition_penalty
        self.max_tokens = max_tokens

        self.tokenizer = AutoTokenizer.from_pretrained(tokenizer_path or model_name)
        self.snac = SNACCodec(device=snac_device)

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
            m = _FIRST_CLAUSE_RE.search(self._text_buf)
            if (m and len(words) >= 5) or len(words) >= 9:
                cut = m.end() if (m and len(words) >= 5) else len(self._text_buf)
                chunk = clean_for_orpheus(self._text_buf[:cut])
                self._text_buf = self._text_buf[cut:].lstrip()
                if chunk:
                    ready.append(chunk)
                    self._is_first_clause = False

        while True:
            m = _SENTENCE_END_RE.search(self._text_buf)
            if not m:
                break
            chunk = clean_for_orpheus(self._text_buf[: m.end()])
            self._text_buf = self._text_buf[m.end() :].lstrip()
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
    ) -> AsyncIterator[np.ndarray]:
        """Stream 24 kHz float32 audio chunks from vLLM for a single clause/sentence."""
        if self._cancel_event.is_set() or not text.strip():
            return

        prompt_ids = build_inference_prompt(self.tokenizer, self.voice, text)
        payload = {
            "model": self.model_name,
            "prompt": prompt_ids,
            "max_tokens": self.max_tokens,
            "temperature": self.temperature,
            "top_p": self.top_p,
            "repetition_penalty": self.repetition_penalty,
            "stop_token_ids": [EOS_ID],
            "stream": True,
            "skip_special_tokens": False,
            "return_tokens_as_token_ids": True,
        }

        decoder = StreamingSNACDecoder(
            self.snac.decode,
            min_first_frames=4,
            chunk_frames=2,
            context_frames=2,
        )
        seen_sos = False
        own_session = session is None
        sess = session or aiohttp.ClientSession()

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
                        if tid == EOS_ID:
                            break
                        if tid == SOS_ID:
                            seen_sos = True
                            continue
                        if seen_sos and tid >= BASE_OFFSET:
                            snac_batch.append(tid)

                    if snac_batch:
                        for audio_chunk in decoder.push_tokens(snac_batch):
                            if self._cancel_event.is_set():
                                return
                            yield audio_chunk

            if not self._cancel_event.is_set():
                tail = decoder.flush()
                if tail is not None and len(tail) > 0:
                    yield tail
        finally:
            if own_session:
                await sess.close()

    def _extract_token_ids(self, text: str) -> list[int]:
        """Parse vLLM `token_id:128266` strings or fall back to tokenizer encoding."""
        if "token_id:" in text:
            return [int(m) for m in re.findall(r"token_id:(\d+)", text)]
        if not text:
            return []
        return self.tokenizer.encode(text, add_special_tokens=False)
