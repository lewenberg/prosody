"""Hardware telemetry sampler and SQLite + stereo 24 kHz WAV recorder for RL data capture."""
from __future__ import annotations

import json
import os
import sqlite3
import subprocess
import threading
import time
import wave
from pathlib import Path
from typing import Any

import numpy as np


class GPUMonitor:
    """Background nvidia-smi poller (0 ms impact on the 12.5 Hz audio loop)."""

    def __init__(self, interval_s: float = 2.0):
        self.interval_s = interval_s
        self._lock = threading.Lock()
        self._info: dict[str, Any] = {
            "gpu_name": "unknown",
            "vram_used_mb": 0,
            "vram_total_mb": 0,
            "gpu_util_pct": 0,
            "gpu_temp_c": 0,
            "driver_version": "",
            "cuda_version": "",
        }
        self._stop = threading.Event()
        self._poll_once()
        self._thread = threading.Thread(target=self._loop, daemon=True)
        self._thread.start()

    def _poll_once(self) -> None:
        try:
            out = subprocess.check_output(
                [
                    "nvidia-smi",
                    "--query-gpu=name,memory.used,memory.total,utilization.gpu,temperature.gpu,driver_version",
                    "--format=csv,noheader,nounits",
                ],
                stderr=subprocess.DEVNULL,
                text=True,
                timeout=2.0,
            ).strip()
            if not out:
                return
            parts = [p.strip() for p in out.splitlines()[0].split(",")]
            if len(parts) >= 6:
                cuda_ver = ""
                try:
                    import torch
                    cuda_ver = str(torch.version.cuda or "")
                except Exception:
                    pass
                with self._lock:
                    self._info = {
                        "gpu_name": parts[0],
                        "vram_used_mb": int(float(parts[1])),
                        "vram_total_mb": int(float(parts[2])),
                        "gpu_util_pct": int(float(parts[3])),
                        "gpu_temp_c": int(float(parts[4])),
                        "driver_version": parts[5],
                        "cuda_version": cuda_ver,
                    }
        except Exception:
            pass

    def _loop(self) -> None:
        while not self._stop.wait(self.interval_s):
            self._poll_once()

    def snapshot(self) -> dict[str, Any]:
        with self._lock:
            return dict(self._info)


class ServerSessionRecorder:
    """Writes lossless stereo 24 kHz WAV (Ch0=User, Ch1=Assistant) + SQLite rows on the server."""

    def __init__(self, base_dir: Path, session_id: str, sr: int = 24_000):
        self.base_dir = base_dir
        self.session_id = session_id
        self.sr = sr
        self.rec_dir = base_dir / "recordings"
        self.rec_dir.mkdir(parents=True, exist_ok=True)
        self.wav_path = self.rec_dir / f"{session_id}.wav"
        self.db_path = base_dir / "duplex_telemetry.sqlite"
        self._lock = threading.Lock()
        self._wav: wave.Wave_write | None = wave.open(str(self.wav_path), "wb")
        self._wav.setnchannels(2)
        self._wav.setsampwidth(2)
        self._wav.setframerate(sr)
        self._init_db()

    def _init_db(self) -> None:
        with sqlite3.connect(self.db_path) as conn:
            conn.executescript(
                """
                CREATE TABLE IF NOT EXISTS sessions (
                    id TEXT PRIMARY KEY,
                    started_at REAL,
                    ended_at REAL,
                    gpu_name TEXT,
                    vram_total_mb INTEGER,
                    brain_model TEXT,
                    mouth_model TEXT,
                    mouth_epoch TEXT,
                    voice TEXT,
                    ears_model TEXT,
                    turn_head_model TEXT,
                    audio_path TEXT,
                    meta_json TEXT
                );
                CREATE TABLE IF NOT EXISTS events (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    session_id TEXT,
                    t_ms REAL,
                    event_type TEXT,
                    payload_json TEXT
                );
                """
            )

    def write_session_meta(self, meta: dict[str, Any]) -> None:
        hw = meta.get("hardware") or {}
        models = meta.get("models") or {}
        with self._lock, sqlite3.connect(self.db_path) as conn:
            conn.execute(
                """
                INSERT OR REPLACE INTO sessions
                (id, started_at, gpu_name, vram_total_mb, brain_model, mouth_model, mouth_epoch, voice, ears_model, turn_head_model, audio_path, meta_json)
                VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    self.session_id,
                    time.time(),
                    hw.get("gpu_name", ""),
                    hw.get("vram_total_mb", 0),
                    models.get("brain", ""),
                    models.get("mouth", ""),
                    models.get("mouth_epoch", ""),
                    models.get("voice", ""),
                    models.get("ears", ""),
                    models.get("turn_head", ""),
                    str(self.wav_path),
                    json.dumps(meta),
                ),
            )

    def write_frame(self, user_24k: np.ndarray, asst_24k: np.ndarray) -> None:
        if self._wav is None:
            return
        n = min(user_24k.size, asst_24k.size)
        stereo = np.empty((n, 2), dtype=np.int16)
        stereo[:, 0] = np.clip(user_24k[:n] * 32767.0, -32768, 32767).astype(np.int16)
        stereo[:, 1] = np.clip(asst_24k[:n] * 32767.0, -32768, 32767).astype(np.int16)
        with self._lock:
            if self._wav is not None:
                self._wav.writeframes(stereo.tobytes())

    def log_event(self, t_ms: float, event_type: str, payload: dict[str, Any]) -> None:
        with self._lock, sqlite3.connect(self.db_path) as conn:
            conn.execute(
                "INSERT INTO events (session_id, t_ms, event_type, payload_json) VALUES (?, ?, ?, ?)",
                (self.session_id, round(t_ms, 2), event_type, json.dumps(payload)),
            )

    def close(self) -> None:
        with self._lock:
            if self._wav is not None:
                self._wav.close()
                self._wav = None
            with sqlite3.connect(self.db_path) as conn:
                conn.execute("UPDATE sessions SET ended_at = ? WHERE id = ?", (time.time(), self.session_id))
