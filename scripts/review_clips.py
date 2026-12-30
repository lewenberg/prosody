#!/usr/bin/env python3
"""Minimal local web app to review speaker-sliced audio clips (Uncle Ruckus ✓ / ✗).

Usage:
  python scripts/review_clips.py --port 8765

Every ✓ Keep immediately syncs the WAV + .txt sidecar into data/processed/ruckus/,
ready for scripts/prep_dataset.py --input-dir data/processed/ruckus --skip-asr --demucs.
"""

from __future__ import annotations

import argparse
import json
import os
import shutil
import threading
import urllib.parse
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
PROCESSED_DIR = ROOT / "data" / "processed"
MANIFEST_PATH = PROCESSED_DIR / "manifest.json"
RUCKUS_DIR = PROCESSED_DIR / "ruckus"
OTHER_DIR = PROCESSED_DIR / "other"

LOCK = threading.Lock()
MANIFEST: list[dict] = []
BY_ID: dict[str, dict] = {}


def load_manifest() -> None:
    global MANIFEST, BY_ID
    if not MANIFEST_PATH.is_file():
        raise SystemExit(f"Manifest not found: {MANIFEST_PATH}. Run scripts/slice_speakers.py first.")
    MANIFEST = json.loads(MANIFEST_PATH.read_text(encoding="utf-8"))
    BY_ID = {row["id"]: row for row in MANIFEST}
    RUCKUS_DIR.mkdir(parents=True, exist_ok=True)
    OTHER_DIR.mkdir(parents=True, exist_ok=True)


def save_manifest() -> None:
    tmp = MANIFEST_PATH.with_suffix(".json.tmp")
    tmp.write_text(json.dumps(MANIFEST, indent=2, ensure_ascii=False), encoding="utf-8")
    tmp.replace(MANIFEST_PATH)


def link_or_copy(src: Path, dst: Path) -> None:
    if dst.exists():
        return
    try:
        os.link(src, dst)
    except OSError:
        shutil.copy2(src, dst)


def sync_ruckus_clip(row: dict) -> None:
    src_wav = PROCESSED_DIR / row["wav"]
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


HTML_PAGE = r"""<!doctype html>
<html lang="en">
<head>
<meta charset="utf-8" />
<meta name="viewport" content="width=device-width,initial-scale=1" />
<title>Ruckus Clip Reviewer</title>
<style>
  :root {
    --bg: #0f1115;
    --card: #171a21;
    --border: #262b36;
    --text: #eef1f7;
    --muted: #8b95a7;
    --green: #22c55e;
    --green-hover: #16a34a;
    --red: #ef4444;
    --red-hover: #dc2626;
    --accent: #60a5fa;
  }
  * { box-sizing: border-box; }
  body {
    margin: 0;
    font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, sans-serif;
    background: var(--bg);
    color: var(--text);
    display: flex;
    flex-direction: column;
    min-height: 100vh;
    align-items: center;
    padding: 20px;
  }
  .wrap { width: 100%; max-width: 720px; }
  header {
    display: flex;
    justify-content: space-between;
    align-items: center;
    flex-wrap: wrap;
    gap: 10px;
    margin-bottom: 16px;
  }
  h1 { margin: 0; font-size: 20px; font-weight: 700; }
  .stats { font-size: 14px; color: var(--muted); display: flex; gap: 14px; flex-wrap: wrap; }
  .stats b { color: var(--text); }
  .stats .kept-stat b { color: var(--green); }
  .tabs {
    display: flex;
    gap: 8px;
    margin-bottom: 14px;
    flex-wrap: wrap;
    align-items: center;
  }
  .tab {
    background: var(--card);
    border: 1px solid var(--border);
    color: var(--muted);
    padding: 6px 12px;
    border-radius: 8px;
    cursor: pointer;
    font-size: 13px;
    font-weight: 600;
  }
  .tab.active { color: var(--text); border-color: var(--accent); background: #1c2433; }
  .autoplay-toggle {
    margin-left: auto;
    font-size: 13px;
    color: var(--muted);
    display: flex;
    align-items: center;
    gap: 6px;
    cursor: pointer;
  }
  .card {
    background: var(--card);
    border: 1px solid var(--border);
    border-radius: 16px;
    padding: 22px;
    box-shadow: 0 10px 30px rgba(0,0,0,.35);
  }
  .meta {
    display: flex;
    justify-content: space-between;
    align-items: center;
    flex-wrap: wrap;
    gap: 8px;
    font-size: 13px;
    color: var(--muted);
    margin-bottom: 14px;
  }
  .badge {
    display: inline-block;
    padding: 3px 9px;
    border-radius: 999px;
    font-size: 12px;
    font-weight: 600;
    background: #232834;
    color: var(--text);
  }
  .badge.keep { background: rgba(34,197,94,.18); color: #4ade80; }
  .badge.drop { background: rgba(239,68,68,.18); color: #f87171; }
  audio {
    width: 100%;
    height: 44px;
    margin: 6px 0 14px;
    outline: none;
  }
  textarea {
    width: 100%;
    min-height: 92px;
    background: #101319;
    color: var(--text);
    border: 1px solid var(--border);
    border-radius: 10px;
    padding: 12px;
    font-size: 16px;
    line-height: 1.45;
    resize: vertical;
    font-family: inherit;
  }
  textarea:focus { outline: none; border-color: var(--accent); }
  .big-actions {
    display: grid;
    grid-template-columns: 1fr 1fr;
    gap: 16px;
    margin-top: 18px;
  }
  .btn-big {
    border: none;
    border-radius: 14px;
    padding: 22px 16px;
    font-size: 28px;
    font-weight: 800;
    cursor: pointer;
    color: #fff;
    display: flex;
    flex-direction: column;
    align-items: center;
    gap: 4px;
    transition: transform .06s ease, background .12s ease;
  }
  .btn-big:active { transform: scale(0.97); }
  .btn-big small { font-size: 12px; font-weight: 600; opacity: .88; letter-spacing: .02em; }
  .btn-no { background: var(--red); }
  .btn-no:hover { background: var(--red-hover); }
  .btn-yes { background: var(--green); }
  .btn-yes:hover { background: var(--green-hover); }
  .sub-actions {
    display: flex;
    justify-content: space-between;
    align-items: center;
    flex-wrap: wrap;
    gap: 10px;
    margin-top: 14px;
  }
  .btn-sm {
    background: #232834;
    border: 1px solid var(--border);
    color: var(--text);
    padding: 8px 12px;
    border-radius: 8px;
    font-size: 13px;
    font-weight: 600;
    cursor: pointer;
  }
  .btn-sm:hover { background: #2c3342; }
  .btn-sm.danger { color: #fca5a5; border-color: rgba(239,68,68,.35); }
  .btn-sm.danger:hover { background: rgba(239,68,68,.16); }
  .hints {
    margin-top: 14px;
    text-align: center;
    font-size: 12px;
    color: var(--muted);
  }
  kbd {
    background: #232834;
    border: 1px solid var(--border);
    border-radius: 4px;
    padding: 1px 6px;
    font-size: 11px;
    color: var(--text);
  }
  .empty {
    text-align: center;
    padding: 48px 16px;
    color: var(--muted);
    font-size: 16px;
  }
</style>
</head>
<body>
<div class="wrap">
  <header>
    <h1>Uncle Ruckus Clip Reviewer</h1>
    <div class="stats" id="stats"></div>
  </header>

  <div class="tabs">
    <button class="tab active" data-filter="unreviewed">Borderline (Review)</button>
    <button class="tab" data-filter="keep">Ruckus (ruckus/) ✓</button>
    <button class="tab" data-filter="drop">Other (other/) ✗</button>
    <button class="tab" data-filter="all">All</button>
    <label class="autoplay-toggle">
      <input type="checkbox" id="autoplay" checked /> Auto-play
    </label>
  </div>

  <div class="card" id="card"></div>

  <div class="hints">
    Shortcuts: <kbd>Space</kbd> play/pause · <kbd>R</kbd> replay ·
    <kbd>→</kbd> / <kbd>Y</kbd> Ruckus ✓ · <kbd>←</kbd> / <kbd>N</kbd> Not Ruckus ✗ ·
    <kbd>Z</kbd> undo
  </div>
</div>

<script>
let allClips = [];
let filtered = [];
let currentFilter = 'unreviewed';
let idx = 0;
let historyStack = [];

async function fetchClips() {
  const res = await fetch('/api/clips');
  allClips = await res.json();
  applyFilter(false);
}

function renderStats() {
  const kept = allClips.filter(c => c.status === 'keep');
  const dropped = allClips.filter(c => c.status === 'drop');
  const rem = allClips.filter(c => c.status === 'unreviewed');
  const keptMin = (kept.reduce((s, c) => s + c.duration, 0) / 60).toFixed(1);
  document.getElementById('stats').innerHTML = `
    <span class="kept-stat">Kept: <b>${kept.length}</b> (${keptMin} min)</span>
    <span>Dropped: <b>${dropped.length}</b></span>
    <span>Left: <b>${rem.length}</b> / ${allClips.length}</span>
  `;
}

function applyFilter(resetIdx = true) {
  filtered = currentFilter === 'all'
    ? allClips
    : allClips.filter(c => c.status === currentFilter);
  if (resetIdx) idx = 0;
  if (idx >= filtered.length) idx = Math.max(0, filtered.length - 1);
  renderStats();
  renderCard();
}

function renderCard() {
  const card = document.getElementById('card');
  if (!filtered.length) {
    card.innerHTML = `<div class="empty">No clips in "${currentFilter}".<br/><br/>All kept clips are already synced to <code>data/processed/ruckus/</code>.</div>`;
    return;
  }
  const clip = filtered[idx];
  const spRemaining = allClips.filter(c => c.video_id === clip.video_id && c.speaker === clip.speaker && c.status === 'unreviewed').length;
  const scoreBadge = typeof clip.voice_score === 'number'
    ? `<span class="badge" style="background:rgba(96,165,250,.18);color:#93c5fd;">voice_score: ${clip.voice_score.toFixed(3)}</span>`
    : '';
  const aiNote = clip.ai_speaker || clip.ai_reason
    ? `<div style="font-size:12px;color:#93c5fd;margin-bottom:10px;">AI: <b>${clip.ai_speaker || '?'}</b>${clip.ai_reason ? ' — ' + clip.ai_reason : ''}</div>`
    : '';
  card.innerHTML = `
    <div class="meta">
      <div>
        <span class="badge">${clip.video_id}</span>
        <span class="badge">${clip.speaker} (${clip.speaker_total_sec}s in video)</span>
        ${scoreBadge}
        <span class="badge ${clip.status}">${clip.status}</span>
      </div>
      <div>${idx + 1} / ${filtered.length} · <b>${clip.duration.toFixed(2)}s</b> (${clip.start.toFixed(1)}s–${clip.end.toFixed(1)}s)</div>
    </div>
    ${aiNote}
    <audio id="player" controls preload="auto" src="/audio/${encodeURIComponent(clip.id)}"></audio>
    <textarea id="txt" spellcheck="false"></textarea>
    <div class="big-actions">
      <button class="btn-big btn-no" id="btnNo">✗<small>Not Ruckus (← / N)</small></button>
      <button class="btn-big btn-yes" id="btnYes">✓<small>Uncle Ruckus (→ / Y)</small></button>
    </div>
    <div class="sub-actions">
      <div style="display:flex;gap:8px;flex-wrap:wrap;">
        <button class="btn-sm" id="btnPrev">← Prev</button>
        <button class="btn-sm" id="btnNext">Next →</button>
        <button class="btn-sm" id="btnUndo">↶ Undo (Z)</button>
        <button class="btn-sm" id="btnReplay">↻ Replay (R)</button>
      </div>
      <button class="btn-sm danger" id="btnDropSpeaker" title="Drop all unreviewed clips from this speaker in this video">
        ✗ Drop all ${clip.speaker} here (${spRemaining})
      </button>
    </div>
  `;
  const txt = document.getElementById('txt');
  txt.value = clip.text;
  const player = document.getElementById('player');
  if (document.getElementById('autoplay').checked) {
    player.play().catch(() => {});
  }
  document.getElementById('btnYes').onclick = () => decide('keep');
  document.getElementById('btnNo').onclick = () => decide('drop');
  document.getElementById('btnPrev').onclick = () => { if (idx > 0) { idx--; renderCard(); } };
  document.getElementById('btnNext').onclick = () => { if (idx + 1 < filtered.length) { idx++; renderCard(); } };
  document.getElementById('btnUndo').onclick = undo;
  document.getElementById('btnReplay').onclick = () => { player.currentTime = 0; player.play().catch(() => {}); };
  document.getElementById('btnDropSpeaker').onclick = () => dropSpeaker(clip.video_id, clip.speaker);
}

async function decide(status) {
  if (!filtered.length) return;
  const clip = filtered[idx];
  const newText = document.getElementById('txt').value.trim();
  historyStack.push({ id: clip.id, prevStatus: clip.status, prevText: clip.text });
  clip.status = status;
  clip.text = newText;
  await fetch('/api/decision', {
    method: 'POST',
    headers: { 'Content-Type': 'application/json' },
    body: JSON.stringify({ id: clip.id, status, text: newText }),
  });
  if (currentFilter === 'all' || currentFilter === status) {
    if (idx + 1 < filtered.length) idx++;
  }
  applyFilter(false);
}

async function dropSpeaker(video_id, speaker) {
  const targets = allClips.filter(c => c.video_id === video_id && c.speaker === speaker && c.status === 'unreviewed');
  if (!targets.length) return;
  await fetch('/api/drop_speaker', {
    method: 'POST',
    headers: { 'Content-Type': 'application/json' },
    body: JSON.stringify({ video_id, speaker }),
  });
  for (const c of targets) c.status = 'drop';
  applyFilter(false);
}

async function undo() {
  const last = historyStack.pop();
  if (!last) return;
  const clip = allClips.find(c => c.id === last.id);
  if (!clip) return;
  clip.status = last.prevStatus;
  clip.text = last.prevText;
  await fetch('/api/decision', {
    method: 'POST',
    headers: { 'Content-Type': 'application/json' },
    body: JSON.stringify({ id: clip.id, status: clip.status, text: clip.text }),
  });
  applyFilter(false);
  const pos = filtered.findIndex(c => c.id === clip.id);
  if (pos >= 0) { idx = pos; renderCard(); }
}

document.querySelectorAll('.tab').forEach(btn => {
  btn.onclick = () => {
    document.querySelectorAll('.tab').forEach(b => b.classList.remove('active'));
    btn.classList.add('active');
    currentFilter = btn.dataset.filter;
    applyFilter(true);
  };
});

document.addEventListener('keydown', (e) => {
  if (document.activeElement && document.activeElement.tagName === 'TEXTAREA') return;
  const player = document.getElementById('player');
  if (e.code === 'Space') {
    e.preventDefault();
    if (player) player.paused ? player.play().catch(() => {}) : player.pause();
  } else if (e.key === 'ArrowRight' || e.key === 'y' || e.key === 'Y' || e.key === 'Enter') {
    e.preventDefault();
    decide('keep');
  } else if (e.key === 'ArrowLeft' || e.key === 'n' || e.key === 'N' || e.key === 'Backspace') {
    e.preventDefault();
    decide('drop');
  } else if (e.key === 'r' || e.key === 'R') {
    e.preventDefault();
    if (player) { player.currentTime = 0; player.play().catch(() => {}); }
  } else if (e.key === 'z' || e.key === 'Z') {
    e.preventDefault();
    undo();
  }
});

fetchClips();
</script>
</body>
</html>
"""


class Handler(BaseHTTPRequestHandler):
    def log_message(self, fmt: str, *args) -> None:
        return  # keep terminal clean

    def _send_json(self, obj, code=HTTPStatus.OK):
        raw = json.dumps(obj, ensure_ascii=False).encode("utf-8")
        self.send_response(code)
        self.send_header("Content-Type", "application/json; charset=utf-8")
        self.send_header("Content-Length", str(len(raw)))
        self.end_headers()
        self.wfile.write(raw)

    def do_GET(self):
        parsed = urllib.parse.urlparse(self.path)
        if parsed.path in ("/", "/index.html"):
            body = HTML_PAGE.encode("utf-8")
            self.send_response(HTTPStatus.OK)
            self.send_header("Content-Type", "text/html; charset=utf-8")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)
            return

        if parsed.path == "/api/clips":
            with LOCK:
                self._send_json(MANIFEST)
            return

        if parsed.path.startswith("/audio/"):
            clip_id = urllib.parse.unquote(parsed.path[len("/audio/"):])
            with LOCK:
                row = BY_ID.get(clip_id)
            if not row:
                self.send_error(HTTPStatus.NOT_FOUND)
                return
            wav_path = PROCESSED_DIR / row["wav"]
            if not wav_path.is_file():
                self.send_error(HTTPStatus.NOT_FOUND)
                return
            data = wav_path.read_bytes()
            self.send_response(HTTPStatus.OK)
            self.send_header("Content-Type", "audio/wav")
            self.send_header("Accept-Ranges", "bytes")
            self.send_header("Content-Length", str(len(data)))
            self.end_headers()
            self.wfile.write(data)
            return

        self.send_error(HTTPStatus.NOT_FOUND)

    def do_POST(self):
        length = int(self.headers.get("Content-Length", "0"))
        body = json.loads(self.rfile.read(length).decode("utf-8")) if length else {}

        if self.path == "/api/decision":
            clip_id = body.get("id")
            status = body.get("status")
            text = body.get("text")
            if status not in ("unreviewed", "keep", "drop"):
                self.send_error(HTTPStatus.BAD_REQUEST)
                return
            with LOCK:
                row = BY_ID.get(clip_id)
                if not row:
                    self.send_error(HTTPStatus.NOT_FOUND)
                    return
                row["status"] = status
                if isinstance(text, str):
                    row["text"] = text
                sync_ruckus_clip(row)
                save_manifest()
            self._send_json({"ok": True})
            return

        if self.path == "/api/drop_speaker":
            vid = body.get("video_id")
            sp = body.get("speaker")
            with LOCK:
                count = 0
                for row in MANIFEST:
                    if row["video_id"] == vid and row["speaker"] == sp and row["status"] == "unreviewed":
                        row["status"] = "drop"
                        sync_ruckus_clip(row)
                        count += 1
                save_manifest()
            self._send_json({"ok": True, "dropped": count})
            return

        self.send_error(HTTPStatus.NOT_FOUND)


def main() -> None:
    parser = argparse.ArgumentParser(description="Local web app to review Uncle Ruckus clips.")
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=8765)
    args = parser.parse_args()
    load_manifest()
    server = ThreadingHTTPServer((args.host, args.port), Handler)
    print(f"Ruckus Clip Reviewer running at http://{args.host}:{args.port} ({len(MANIFEST)} clips)", flush=True)
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass


if __name__ == "__main__":
    main()
