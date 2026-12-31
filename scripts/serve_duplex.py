#!/usr/bin/env python3
"""Live 12.5 Hz (80 ms) full-duplex WebSocket server for prosody:
  - Always-listening Streaming Zipformer ASR (sherpa-onnx, CPU, <2 ms/frame, 0 ms turn-end latency)
  - Neural 12.5 Hz 4-way DuplexTurnHead (LISTEN / SPEAK / YIELD / BACKCHANNEL) on Whisper-small encoder
  - Streaming OpenRouter Brain (google/gemini-3-flash-preview, Uncle Ruckus persona)
  - Streaming Orpheus-3B Mouth (localhost vLLM + CUDA SNAC) with 80 ms frame pacing & <15 ms barge-in

Protocol (matches phonon-duplex):
  - Client -> Server binary: 1,920 float32 PCM samples @ 24 kHz (80 ms user mic frame)
  - Server -> Client binary: 1,920 float32 PCM samples @ 24 kHz (80 ms assistant frame, silence if idle)
  - Client -> Server JSON:
      * {"type": "start"|"reset", "persona": "...", "temp_text": 0.8}
      * {"type": "text", "text": "..."}  (optional manual text injection)
  - Server -> Client JSON:
      * {"type": "ready", "frame_samples": 1920, "sr": 24000, "system_prompt": "...", "backends": {...}}
      * {"type": "token", "text": "..."}
      * {"type": "clear_audio", "reason": "..."}
      * {"type": "stats", "frame": ..., "ms": ..., "mic_rms": ..., "asst_rms": ..., "top_tok": ..., "top_p": ..., "probs": [...], "live_asr": "..."}
"""
from __future__ import annotations

import argparse
import asyncio
import json
import math
import os
import re
import sys
import threading
import time
from collections import deque
from pathlib import Path
from typing import Any

import aiohttp
from aiohttp import WSMsgType, web
import numpy as np
from scipy.signal import resample_poly

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from prosody.streaming_asr import DEFAULT_ZIPFORMER_REPO, StreamingZipformerASR
from prosody.streaming_orpheus import StreamingOrpheusMouth, clean_for_orpheus
from prosody.whisper_turn_head import (
    FRAME_HZ,
    TURN_BACKCHANNEL,
    TURN_LISTEN,
    TURN_NAMES,
    TURN_SPEAK,
    TURN_YIELD,
    WhisperLargeASR,
    WhisperTurnEngine,
)

SR = 24_000
FRAME_SAMPLES = 1_920  # 80 ms @ 24 kHz
WEB_DIR = ROOT / "web"
DEFAULT_PROMPT_MD = ROOT / "characters" / "ruckus" / "system_prompt.md"


def resample_24k_to_16k(x_24k: np.ndarray) -> np.ndarray:
    return resample_poly(x_24k.astype(np.float32), 2, 3).astype(np.float32)


def load_default_system_prompt() -> str:
    if DEFAULT_PROMPT_MD.exists():
        raw = DEFAULT_PROMPT_MD.read_text(encoding="utf-8")
        m = re.search(r"```text\s*\n(.*?)\n```", raw, flags=re.DOTALL)
        if m:
            return m.group(1).strip()
    return (
        "You are Uncle Ruckus from Woodcrest. Speak in short, punchy Southern dialogue "
        "(1-3 sentences) using <laugh> naturally. Never use markdown or stage directions."
    )


async def stream_brain(
    session: aiohttp.ClientSession,
    brain_url: str,
    brain_model: str,
    api_key: str | None,
    messages: list[dict[str, str]],
    cancel_event: asyncio.Event,
    temperature: float = 0.8,
):
    headers = {"Content-Type": "application/json"}
    if api_key:
        headers["Authorization"] = f"Bearer {api_key}"
    payload = {
        "model": brain_model,
        "messages": messages,
        "temperature": temperature,
        "max_tokens": 220,
        "stream": True,
    }
    async with session.post(
        f"{brain_url.rstrip('/')}/chat/completions",
        headers=headers,
        json=payload,
        timeout=aiohttp.ClientTimeout(total=60),
    ) as resp:
        resp.raise_for_status()
        async for raw_line in resp.content:
            if cancel_event.is_set():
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
            delta = (choices[0].get("delta") or {}).get("content")
            if delta:
                yield delta


class BufferedPCMQueue:
    """Thread-safe 24 kHz PCM queue with 80 ms frame slicing, initial pre-buffering, and instant barge-in flush."""

    def __init__(self, prebuffer_frames: int = 3):
        self.prebuffer_frames = prebuffer_frames
        self._lock = threading.Lock()
        self._chunks: deque[np.ndarray] = deque()
        self._remainder = np.zeros(0, dtype=np.float32)
        self._total_samples = 0
        self._primed = False
        self._turn_finished = False

    def start_turn(self) -> None:
        with self._lock:
            self._chunks.clear()
            self._remainder = np.zeros(0, dtype=np.float32)
            self._total_samples = 0
            self._primed = False
            self._turn_finished = False

    def push(self, pcm_24k: np.ndarray) -> None:
        arr = np.asarray(pcm_24k, dtype=np.float32).reshape(-1)
        if arr.size == 0:
            return
        with self._lock:
            self._chunks.append(arr)
            self._total_samples += arr.size

    def mark_turn_finished(self) -> None:
        with self._lock:
            self._turn_finished = True

    def clear(self) -> None:
        with self._lock:
            self._chunks.clear()
            self._remainder = np.zeros(0, dtype=np.float32)
            self._total_samples = 0
            self._primed = False
            self._turn_finished = True

    @property
    def has_audio(self) -> bool:
        with self._lock:
            return self._total_samples > 0

    def pop_frame_80ms(self) -> np.ndarray:
        with self._lock:
            if self._total_samples == 0:
                return np.zeros(FRAME_SAMPLES, dtype=np.float32)
            if not self._primed:
                if self._total_samples >= self.prebuffer_frames * FRAME_SAMPLES or self._turn_finished:
                    self._primed = True
                else:
                    return np.zeros(FRAME_SAMPLES, dtype=np.float32)

            chunks = [self._remainder] if self._remainder.size > 0 else []
            got = self._remainder.size
            while got < FRAME_SAMPLES and self._chunks:
                c = self._chunks.popleft()
                chunks.append(c)
                got += c.size

            cat = np.concatenate(chunks, axis=0) if len(chunks) > 1 else chunks[0]
            if cat.size >= FRAME_SAMPLES:
                out = cat[:FRAME_SAMPLES]
                self._remainder = cat[FRAME_SAMPLES:]
                self._total_samples -= FRAME_SAMPLES
                return out
            out = np.zeros(FRAME_SAMPLES, dtype=np.float32)
            out[: cat.size] = cat
            self._remainder = np.zeros(0, dtype=np.float32)
            self._total_samples = 0
            return out


class DuplexSession:
    """Per-connection 12.5 Hz full-duplex state machine (modeled on phonon-duplex FreezeOmniSession)."""

    def __init__(
        self,
        ws: web.WebSocketResponse,
        ctx: dict[str, Any],
        turn_engine: WhisperTurnEngine | None,
        zipformer: StreamingZipformerASR | None,
    ):
        self.ws = ws
        self.ctx = ctx
        self.turn_engine = turn_engine
        self.zipformer = zipformer
        self.is_4way = bool(turn_engine and turn_engine.is_4way)
        self.pcm_q = BufferedPCMQueue(prebuffer_frames=3)
        self._gpu_lock = threading.Lock()
        self._turn_task: asyncio.Task | None = None
        self._cancel_event = asyncio.Event()
        self._token_out: deque[str] = deque()
        self._pending_clear = False
        self.reset()

    def reset(self, persona: str | None = None, temp_text: float = 0.8) -> None:
        self._cancel_sync()
        self.persona = (persona or self.ctx["default_prompt"]).strip()
        self.temp_text = temp_text
        self.history: list[dict[str, str]] = []
        self.frame_idx = 0
        self.rolling_16k: deque[np.ndarray] = deque(maxlen=100)  # 8s rolling context (AGC)
        self.rolling_raw_16k: deque[np.ndarray] = deque(maxlen=100)  # 8s raw un-distorted mic audio for Whisper ASR
        self.utterance_raw_16k: list[np.ndarray] = []
        self.aux_history: deque[np.ndarray] = deque(maxlen=100)

        self.asst_speak_frames = 0
        self.post_speech_tail = 0
        self.speak_cooldown = 0
        self.yield_streak = 0
        self.speak_streak = 0
        self.user_speech_frames = 0
        self.user_silence_frames = 0
        self.mic_peak_ema = 0.02
        self.mic_floor_ema = 0.002
        n_states = self.turn_engine.num_turn_states if self.turn_engine else 4
        self.last_state = TURN_LISTEN
        self.last_probs = [1.0] + [0.0] * (n_states - 1)
        self.last_live_asr = ""
        self._token_out.clear()
        self._pending_clear = True
        if self.zipformer is not None:
            self.zipformer.reset()

    def _cancel_sync(self) -> None:
        self._cancel_event.set()
        mouth: StreamingOrpheusMouth | None = self.ctx.get("mouth")
        if mouth is not None:
            mouth.cancel()
        self.pcm_q.clear()
        if self._turn_task and not self._turn_task.done():
            self._turn_task.cancel()
        self._pending_clear = True

    @property
    def is_speaking_now(self) -> bool:
        task_active = self._turn_task is not None and not self._turn_task.done()
        return task_active or self.pcm_q.has_audio

    def _launch_turn(self, user_text: str | None = None, audio_16k: np.ndarray | None = None) -> None:
        if (not user_text or not user_text.strip()) and (audio_16k is None or audio_16k.size == 0):
            return
        self._cancel_sync()
        self._pending_clear = False
        self._cancel_event.clear()
        self.pcm_q.start_turn()
        self._turn_task = asyncio.create_task(self._run_turn(user_text=user_text, audio_16k=audio_16k))

    async def _run_turn(self, user_text: str | None = None, audio_16k: np.ndarray | None = None) -> None:
        t_start = time.perf_counter()
        whisper_asr: WhisperLargeASR | None = self.ctx.get("whisper_asr")
        stt_tag = ""
        if audio_16k is not None and whisper_asr is not None:
            t_asr = time.perf_counter()
            transcribed = await asyncio.to_thread(whisper_asr.transcribe, audio_16k)
            asr_ms = (time.perf_counter() - t_asr) * 1000.0
            if self._cancel_event.is_set():
                return
            # When GPU Whisper is enabled, never fall back to mangled Zipformer text
            user_text = transcribed
            stt_tag = f" ({asr_ms:.0f}ms)"
        user_text = (user_text or "").strip()
        if not user_text:
            self.pcm_q.mark_turn_finished()
            return

        self._token_out.append(f"\n[You{stt_tag}]: {user_text}\n[Ruckus]: ")
        self.history.append({"role": "user", "content": user_text})
        messages = [{"role": "system", "content": self.persona}] + self.history[-12:]

        mouth: StreamingOrpheusMouth | None = self.ctx.get("mouth")
        if mouth is not None:
            mouth.start_turn()

        clause_q: asyncio.Queue[str | None] = asyncio.Queue()
        full_reply: list[str] = []
        ttfa_logged = False

        async def mouth_worker():
            nonlocal ttfa_logged
            if mouth is None:
                while True:
                    c = await clause_q.get()
                    if c is None:
                        return
            async with aiohttp.ClientSession() as sess:
                while not self._cancel_event.is_set():
                    clause = await clause_q.get()
                    if clause is None:
                        return
                    async for pcm in mouth.synthesize_stream(clause, session=sess):
                        if self._cancel_event.is_set():
                            return
                        if not ttfa_logged:
                            ttfa_logged = True
                            ms = (time.perf_counter() - t_start) * 1000.0
                            print(f"[Turn] TTFA {ms:.0f} ms for: {user_text!r}", flush=True)
                        self.pcm_q.push(pcm)

        worker_task = asyncio.create_task(mouth_worker())
        try:
            async with aiohttp.ClientSession() as sess:
                raw_reply = ""
                prev_clean = ""
                async for delta in stream_brain(
                    sess,
                    self.ctx["brain_url"],
                    self.ctx["brain_model"],
                    self.ctx["brain_api_key"],
                    messages,
                    self._cancel_event,
                    temperature=self.temp_text,
                ):
                    if self._cancel_event.is_set():
                        break
                    raw_reply += delta
                    # Hold back partial <tag or .. until complete so we never leak raw tags/ellipses
                    if "<" in raw_reply.split(">")[-1] or raw_reply.endswith("."):
                        continue
                    cur_clean = clean_for_orpheus(raw_reply)
                    clean_delta = cur_clean[len(prev_clean):] if cur_clean.startswith(prev_clean) else ""
                    if clean_delta:
                        prev_clean = cur_clean
                        full_reply.append(clean_delta)
                        self._token_out.append(clean_delta)
                        if mouth is not None:
                            for clause in mouth.push_text_delta(clean_delta):
                                await clause_q.put(clause)

                # Flush any final buffered text once stream ends
                if not self._cancel_event.is_set():
                    final_clean = clean_for_orpheus(raw_reply)
                    rem_delta = final_clean[len(prev_clean):] if final_clean.startswith(prev_clean) else ""
                    if rem_delta:
                        full_reply.append(rem_delta)
                        self._token_out.append(rem_delta)
                        if mouth is not None:
                            for clause in mouth.push_text_delta(rem_delta):
                                await clause_q.put(clause)

            if not self._cancel_event.is_set() and mouth is not None:
                rem = mouth.flush_text()
                if rem:
                    await clause_q.put(rem)
            await clause_q.put(None)
            await worker_task

            reply_text = "".join(full_reply).strip()
            if reply_text:
                self.history.append({"role": "assistant", "content": reply_text})
        except asyncio.CancelledError:
            worker_task.cancel()
            raise
        except Exception as exc:
            worker_task.cancel()
            self._token_out.append(f" [err: {exc}]\n")
        finally:
            self.pcm_q.mark_turn_finished()

    def _step_sync(self, user_frame_24k: np.ndarray) -> tuple[np.ndarray, str | None, dict]:
        """Synchronous 80 ms DSP + Zipformer + 4-way DuplexTurnHead step (run in worker thread)."""
        t0 = time.perf_counter()
        u_16k_raw = resample_24k_to_16k(user_frame_24k)
        u_rms_raw = float(np.sqrt(np.mean(u_16k_raw * u_16k_raw) + 1e-10))

        asst_frame_24k = self.pcm_q.pop_frame_80ms()
        a_rms_raw = float(np.sqrt(np.mean(asst_frame_24k * asst_frame_24k) + 1e-10))
        a_rms_norm = float(np.clip((math.log10(a_rms_raw + 1e-6) + 5.0) / 4.5, 0.0, 1.0))

        is_speaking_now = self.is_speaking_now

        # Adaptive noise floor & AGC (boosts quiet built-in laptop mics for Zipformer + TurnHead)
        if (not is_speaking_now) and u_rms_raw < self.mic_floor_ema * 2.0 + 0.0015:
            self.mic_floor_ema = 0.96 * self.mic_floor_ema + 0.04 * u_rms_raw
        voice_above_floor = u_rms_raw > max(0.003, self.mic_floor_ema * 2.5)
        if voice_above_floor and not is_speaking_now:
            self.mic_peak_ema = max(0.006, 0.92 * self.mic_peak_ema + 0.08 * u_rms_raw)

        agc_gain = float(np.clip(0.08 / max(self.mic_peak_ema, 0.006), 1.0, 15.0)) if voice_above_floor else 1.0
        u_16k = np.clip(u_16k_raw * agc_gain, -1.0, 1.0).astype(np.float32)
        u_rms_agc = float(np.sqrt(np.mean(u_16k * u_16k) + 1e-10))

        self.rolling_16k.append(u_16k)
        self.rolling_raw_16k.append(u_16k_raw)
        u_rms_norm = float(np.clip((math.log10(u_rms_agc + 1e-6) + 5.0) / 4.5, 0.0, 1.0))
        self.asst_speak_frames = (self.asst_speak_frames + 1) if is_speaking_now else 0

        aux_t = np.array(
            [u_rms_norm, a_rms_norm, 1.0 if is_speaking_now else 0.0, min(self.asst_speak_frames / (5.0 * FRAME_HZ), 1.0)],
            dtype=np.float32,
        )
        self.aux_history.append(aux_t)

        # Track speaker echo tail: MacBook speaker keeps playing queued frames ~500-700ms after server finishes
        if is_speaking_now:
            self.post_speech_tail = 10  # 800 ms acoustic tail guard
        elif self.post_speech_tail > 0:
            self.post_speech_tail -= 1

        in_echo_zone = is_speaking_now or (self.post_speech_tail > 0)

        # Always-listening streaming Zipformer ASR (pure CPU, <2 ms/frame) — muted during echo zone
        live_text = ""
        asr_endpoint = False
        if self.zipformer is not None:
            if not in_echo_zone:
                live_text, asr_endpoint = self.zipformer.accept_frame_16k(u_16k)
            elif is_speaking_now and self.is_4way and self.last_state == TURN_YIELD and u_rms_raw > max(0.015, a_rms_raw * 0.45):
                live_text, asr_endpoint = self.zipformer.accept_frame_16k(u_16k)
            else:
                self.zipformer.reset()
        self.last_live_asr = live_text

        # Track user speech frames + raw audio buffer (NEVER record assistant's own output / echo tail!)
        if in_echo_zone:
            self.utterance_raw_16k.clear()
            self.user_speech_frames = 0
            self.user_silence_frames = 0
        else:
            loud_user = voice_above_floor or u_rms_agc > 0.015
            if loud_user:
                if len(self.utterance_raw_16k) == 0 and len(self.rolling_raw_16k) > 1:
                    self.utterance_raw_16k.extend(list(self.rolling_raw_16k)[-5:-1])
                self.user_speech_frames += 1
                self.user_silence_frames = 0
                self.utterance_raw_16k.append(u_16k_raw)
            elif len(self.utterance_raw_16k) > 0:
                self.user_silence_frames += 1
                self.utterance_raw_16k.append(u_16k_raw)
            if len(self.utterance_raw_16k) > 200:
                self.utterance_raw_16k = self.utterance_raw_16k[-200:]

        # Run 4-way neural DuplexTurnHead every 2 frames (160 ms)
        state = self.last_state
        probs = self.last_probs
        if (
            self.turn_engine is not None
            and self.frame_idx % 2 == 0
            and len(self.rolling_16k) >= 4
            and self._gpu_lock.acquire(blocking=False)
        ):
            try:
                wav_ctx = np.concatenate(list(self.rolling_16k), axis=0)
                aux_arr = np.stack(list(self.aux_history), axis=0)
                state, probs = self.turn_engine.predict(wav_ctx, aux_arr)
                self.last_state = state
                self.last_probs = probs
            finally:
                self._gpu_lock.release()

        if self.speak_cooldown > 0:
            self.speak_cooldown -= 1

        # Neural barge-in (YIELD while speaking, ignoring BACKCHANNEL and speaker echo bleed)
        if is_speaking_now:
            is_backchannel = self.is_4way and state == TURN_BACKCHANNEL
            real_voice_for_barge = u_rms_raw > max(0.015, self.mic_floor_ema * 4.0, a_rms_raw * 0.45)
            if self.is_4way:
                wants_yield = real_voice_for_barge and (not is_backchannel) and (state == TURN_YIELD or probs[TURN_YIELD] > 0.60)
            else:
                loud_barge = u_rms_raw > max(0.04, a_rms_raw * 1.1)
                wants_yield = loud_barge and self.user_speech_frames >= 4

            if wants_yield:
                self.yield_streak += 1
                if self.yield_streak >= 3:
                    self._cancel_sync()
                    self.yield_streak = 0
                    self.post_speech_tail = 0
                    self.speak_cooldown = 6
                    if self.zipformer is not None:
                        self.zipformer.reset()
                        for f_prev in list(self.rolling_16k)[-4:]:
                            self.zipformer.accept_frame_16k(f_prev)
                    self.utterance_raw_16k = list(self.rolling_raw_16k)[-4:]
            else:
                self.yield_streak = 0
        else:
            self.yield_streak = 0

        # Neural floor-taking (SPEAK or Zipformer endpoint, gated on >=320ms pause so we don't cut off mid-sentence)
        trigger_text: str | None = None
        trigger_audio: np.ndarray | None = None
        has_user_input = (self.user_speech_frames >= 3) or (self.zipformer is not None and len(live_text) >= 2)
        if state == TURN_SPEAK or probs[TURN_SPEAK] >= 0.45:
            self.speak_streak += 1
        else:
            self.speak_streak = 0

        if self.is_4way:
            should_speak = has_user_input and (
                (self.speak_streak >= 2 and self.user_silence_frames >= 4)
                or (asr_endpoint and self.user_silence_frames >= 3)
                or self.user_silence_frames >= 9
            )
        else:
            should_speak = has_user_input and (asr_endpoint or self.user_silence_frames >= 8)

        if (not in_echo_zone) and self.speak_cooldown == 0 and should_speak:
            self.speak_streak = 0
            self.user_speech_frames = 0
            self.user_silence_frames = 0
            self.speak_cooldown = 10
            if self.utterance_raw_16k:
                trigger_audio = np.concatenate(self.utterance_raw_16k, axis=0)
                self.utterance_raw_16k.clear()
            elif self.rolling_raw_16k:
                trigger_audio = np.concatenate(list(self.rolling_raw_16k)[-30:], axis=0)
            if self.zipformer is not None:
                final_text = self.zipformer.flush_and_reset()
                if len(final_text) >= 2:
                    trigger_text = final_text

        self.frame_idx += 1
        ms = (time.perf_counter() - t0) * 1000.0
        dbg = {
            "frame": self.frame_idx,
            "ms": round(ms, 1),
            "mic_rms": round(u_rms_raw, 4),
            "asst_rms": round(a_rms_raw, 4),
            "top_tok": TURN_NAMES[state],
            "top_p": probs[state],
            "probs": probs,
            "live_asr": live_text,
        }
        return asst_frame_24k, trigger_text, trigger_audio, dbg

    async def step(self, user_frame_24k: np.ndarray) -> tuple[np.ndarray, str, bool, dict]:
        asst_frame_24k, trigger_text, trigger_audio, dbg = await asyncio.to_thread(self._step_sync, user_frame_24k)
        if trigger_text or trigger_audio is not None:
            self._launch_turn(user_text=trigger_text, audio_16k=trigger_audio)

        tok_delta = ""
        while self._token_out:
            tok_delta += self._token_out.popleft()

        clear_now = self._pending_clear
        self._pending_clear = False
        return asst_frame_24k, tok_delta, clear_now, dbg


async def ws_handler(request: web.Request) -> web.WebSocketResponse:
    ws = web.WebSocketResponse(max_msg_size=4 * 1024 * 1024)
    await ws.prepare(request)
    ctx = request.app["ctx"]
    zipformer = StreamingZipformerASR(ctx["zipformer_repo"]) if ctx.get("zipformer_repo") else None
    session = DuplexSession(ws, ctx, ctx.get("turn_engine"), zipformer)

    mouth = ctx.get("mouth")
    turn_engine = ctx.get("turn_engine")
    whisper_asr = ctx.get("whisper_asr")
    backends = {
        "brain": f"{ctx['brain_model']} ({ctx['brain_url']})",
        "mouth": f"{mouth.model_name} ({mouth.vllm_url})" if mouth else "disabled",
        "ears": f"{whisper_asr.model_id} (GPU) + Zipformer live" if whisper_asr else (f"Zipformer ({ctx['zipformer_repo']})" if zipformer else "disabled"),
        "turn_head": "4-way DuplexTurnHead (Whisper-small)" if turn_engine else "Zipformer endpoint + RMS fallback",
    }

    try:
        async for msg in ws:
            if msg.type == WSMsgType.TEXT:
                data = json.loads(msg.data)
                cmd = data.get("type")
                if cmd in ("start", "reset"):
                    session.reset(
                        persona=data.get("persona"),
                        temp_text=float(data.get("temp_text", 0.8)),
                    )
                    await ws.send_json({
                        "type": "ready",
                        "frame_samples": FRAME_SAMPLES,
                        "sr": SR,
                        "system_prompt": session.persona,
                        "backends": backends,
                    })
                elif cmd == "text":
                    txt = str(data.get("text", "")).strip()
                    if txt:
                        session._launch_turn(txt)
                elif cmd == "config":
                    if "persona" in data:
                        session.persona = str(data["persona"]).strip()
                    await ws.send_json({"type": "config_ok"})
            elif msg.type == WSMsgType.BINARY:
                u_pcm = np.frombuffer(msg.data, dtype=np.float32)
                if u_pcm.size < FRAME_SAMPLES:
                    u_pcm = np.pad(u_pcm, (0, FRAME_SAMPLES - u_pcm.size))
                else:
                    u_pcm = u_pcm[:FRAME_SAMPLES]
                a_pcm, tok_delta, clear_now, dbg = await session.step(u_pcm)
                if clear_now:
                    await ws.send_json({"type": "clear_audio", "reason": "yield"})
                await ws.send_bytes(a_pcm.astype(np.float32).tobytes())
                if tok_delta:
                    await ws.send_json({"type": "token", "text": tok_delta})
                await ws.send_json({"type": "stats", **dbg})
    finally:
        session._cancel_sync()
    return ws


async def index_handler(_request: web.Request) -> web.FileResponse:
    return web.FileResponse(WEB_DIR / "index.html")


async def health_handler(request: web.Request) -> web.Response:
    ctx = request.app["ctx"]
    return web.json_response({
        "ok": True,
        "mode": "full_duplex_12.5hz",
        "brain_url": ctx["brain_url"],
        "brain_model": ctx["brain_model"],
        "mouth_enabled": ctx.get("mouth") is not None,
        "zipformer_enabled": bool(ctx.get("zipformer_repo")),
        "turn_head_enabled": ctx.get("turn_engine") is not None,
    })


def main() -> None:
    ap = argparse.ArgumentParser(description="Prosody 12.5 Hz full-duplex WebSocket server")
    ap.add_argument("--host", default="0.0.0.0")
    ap.add_argument("--port", type=int, default=8080)
    ap.add_argument("--brain-url", default=os.environ.get("BRAIN_URL", "https://openrouter.ai/api/v1"))
    ap.add_argument("--brain-model", default=os.environ.get("BRAIN_MODEL", "google/gemini-3-flash-preview"))
    ap.add_argument("--brain-api-key", default=os.environ.get("BRAIN_API_KEY", os.environ.get("OPEN_ROUTER_PUBLIC_KEY")))
    ap.add_argument("--mouth-url", default=os.environ.get("MOUTH_URL", "http://127.0.0.1:8002"))
    ap.add_argument("--mouth-model", default="lewenberg/orpheus-3b-ruckus")
    ap.add_argument("--voice", default="ruckus")
    ap.add_argument("--no-mouth", action="store_true")
    ap.add_argument("--turn-ckpt", type=Path, default=None, help="Path to freeze_omni_turn_4way.pt")
    ap.add_argument("--whisper-asr-model", default="openai/whisper-large-v3-turbo", help="GPU Whisper ASR for final turn transcription (set '' to disable)")
    ap.add_argument("--zipformer-model", default=DEFAULT_ZIPFORMER_REPO)
    ap.add_argument("--system-prompt-file", type=Path, default=None)
    args = ap.parse_args()

    default_prompt = (
        args.system_prompt_file.read_text(encoding="utf-8").strip()
        if args.system_prompt_file and args.system_prompt_file.exists()
        else load_default_system_prompt()
    )

    mouth = None
    if not args.no_mouth:
        mouth = StreamingOrpheusMouth(
            vllm_url=args.mouth_url,
            model_name=args.mouth_model,
            voice=args.voice,
            temperature=0.50,
            top_p=0.85,
            repetition_penalty=1.1,
        )

    turn_engine = None
    if args.turn_ckpt and args.turn_ckpt.exists():
        turn_engine = WhisperTurnEngine(args.turn_ckpt)

    whisper_asr = None
    if args.whisper_asr_model:
        whisper_asr = WhisperLargeASR(args.whisper_asr_model)

    if args.zipformer_model:
        print(f"[Zipformer] Pre-loading {args.zipformer_model}...", flush=True)
        _z = StreamingZipformerASR(args.zipformer_model)
        del _z
        print("[Zipformer] Ready.", flush=True)

    app = web.Application()
    app["ctx"] = {
        "brain_url": args.brain_url,
        "brain_model": args.brain_model,
        "brain_api_key": args.brain_api_key,
        "mouth": mouth,
        "turn_engine": turn_engine,
        "whisper_asr": whisper_asr,
        "zipformer_repo": args.zipformer_model,
        "default_prompt": default_prompt,
    }
    app.router.add_get("/", index_handler)
    app.router.add_get("/health", health_handler)
    app.router.add_get("/ws", ws_handler)

    print(f"Prosody 12.5 Hz Full-Duplex server ready at http://{args.host}:{args.port}/", flush=True)
    web.run_app(app, host=args.host, port=args.port)


if __name__ == "__main__":
    main()
