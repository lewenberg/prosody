#!/usr/bin/env python3
"""Slice raw YouTube audio files into speaker-turn WAV clips using Scribe v3 transcripts.

Outputs:
  data/processed/clips/<video_id>_<idx>_<speaker>.wav  (24 kHz mono PCM16)
  data/processed/manifest.json                          (review queue + metadata)
"""

from __future__ import annotations

import argparse
import json
import re
import subprocess
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
AUDIO_DIR = ROOT / "data" / "raw" / "audio"
TRANSCRIPTS_DIR = ROOT / "data" / "raw" / "transcripts"
PROCESSED_DIR = ROOT / "data" / "processed"
CLIPS_DIR = PROCESSED_DIR / "clips"
MANIFEST_PATH = PROCESSED_DIR / "manifest.json"

# Map ElevenLabs Scribe audio events -> Orpheus-3B native vocal tags
SCRIBE_TO_ORPHEUS = {
    "[laughs]": "<laugh>",
    "[laughing]": "<laugh>",
    "[laughter]": "<laugh>",
    "[chuckles]": "<chuckle>",
    "[chuckling]": "<chuckle>",
    "[sighs]": "<sigh>",
    "[sighing]": "<sigh>",
    "[coughs]": "<cough>",
    "[coughing]": "<cough>",
    "[sniffles]": "<sniffle>",
    "[sniffling]": "<sniffle>",
    "[groans]": "<groan>",
    "[groaning]": "<groan>",
    "[grunting]": "<groan>",
    "[grunts]": "<groan>",
    "[yawns]": "<yawn>",
    "[yawning]": "<yawn>",
    "[gasps]": "<gasp>",
    "[gasping]": "<gasp>",
}


def map_orpheus_text(text: str) -> str:
    """Convert Scribe bracketed audio events to Orpheus tags; drop non-vocal tags."""
    def repl(match: re.Match[str]) -> str:
        tag = match.group(0).lower()
        return SCRIBE_TO_ORPHEUS.get(tag, "")

    cleaned = re.sub(r"\[[^\]]+\]", repl, text)
    return re.sub(r"\s+", " ", cleaned).strip()


def build_turns_from_words(words: list[dict], max_sec: float = 20.0) -> list[dict]:
    """Group consecutive words by speaker, splitting turns longer than max_sec at natural pauses."""
    raw_turns: list[dict] = []
    for w in words:
        sp = w.get("speaker_label") or f"speaker_{w.get('speaker', 'unknown')}"
        if not raw_turns or raw_turns[-1]["speaker"] != sp:
            raw_turns.append({"speaker": sp, "words": [w]})
        else:
            raw_turns[-1]["words"].append(w)

    final_turns: list[dict] = []
    for turn in raw_turns:
        ws = turn["words"]
        if not ws:
            continue
        dur = ws[-1]["end"] - ws[0]["start"]
        if dur <= max_sec:
            final_turns.append({
                "speaker": turn["speaker"],
                "start": float(ws[0]["start"]),
                "end": float(ws[-1]["end"]),
                "text": " ".join(x["word"] for x in ws),
            })
            continue

        # Split long turns at the best sentence/pause boundary before max_sec
        chunk: list[dict] = []
        for idx, w in enumerate(ws):
            chunk.append(w)
            chunk_dur = chunk[-1]["end"] - chunk[0]["start"]
            next_gap = (ws[idx + 1]["start"] - w["end"]) if idx + 1 < len(ws) else 999.0
            ends_sentence = w["word"].rstrip().endswith((".", "!", "?"))
            should_split = (
                (chunk_dur >= max_sec * 0.65 and (ends_sentence or next_gap >= 0.35))
                or chunk_dur >= max_sec - 0.5
            )
            if should_split and idx + 1 < len(ws):
                final_turns.append({
                    "speaker": turn["speaker"],
                    "start": float(chunk[0]["start"]),
                    "end": float(chunk[-1]["end"]),
                    "text": " ".join(x["word"] for x in chunk),
                })
                chunk = []
        if chunk:
            final_turns.append({
                "speaker": turn["speaker"],
                "start": float(chunk[0]["start"]),
                "end": float(chunk[-1]["end"]),
                "text": " ".join(x["word"] for x in chunk),
            })
    return final_turns


def slice_audio_ffmpeg(src_audio: Path, start: float, end: float, out_wav: Path) -> None:
    cmd = [
        "ffmpeg", "-y", "-v", "error",
        "-ss", f"{start:.3f}",
        "-to", f"{end:.3f}",
        "-i", str(src_audio),
        "-ac", "1", "-ar", "24000", "-c:a", "pcm_s16le",
        str(out_wav),
    ]
    subprocess.run(cmd, check=True)


def main() -> None:
    parser = argparse.ArgumentParser(description="Slice raw audio into speaker turns for review.")
    parser.add_argument("--min-sec", type=float, default=1.0, help="Skip turns shorter than this (default: 1.0s)")
    parser.add_argument("--max-sec", type=float, default=20.0, help="Split turns longer than this (default: 20.0s)")
    parser.add_argument("--pad-sec", type=float, default=0.15, help="Padding around turns, clamped to neighbor turns")
    parser.add_argument("--audio-dir", type=Path, default=AUDIO_DIR, help="Source audio dir (e.g. data/processed/vocals)")
    parser.add_argument("--overwrite", action="store_true", help="Re-slice existing clip WAVs from --audio-dir")
    args = parser.parse_args()

    CLIPS_DIR.mkdir(parents=True, exist_ok=True)
    (PROCESSED_DIR / "ruckus").mkdir(parents=True, exist_ok=True)

    # Preserve existing review decisions if re-run
    existing_status: dict[str, dict] = {}
    if MANIFEST_PATH.is_file():
        for row in json.loads(MANIFEST_PATH.read_text(encoding="utf-8")):
            existing_status[row["id"]] = row

    manifest: list[dict] = []
    audio_files = sorted(
        p for p in args.audio_dir.iterdir()
        if p.is_file() and p.suffix.lower() in {".webm", ".wav", ".flac", ".mp3", ".m4a"}
    )
    if not audio_files:
        raise SystemExit(f"No audio files found in {args.audio_dir}")

    for audio_path in audio_files:
        vid = audio_path.stem
        raw_json = TRANSCRIPTS_DIR / f"{vid}.json"
        if not raw_json.is_file():
            print(f"[skip] No transcript for {vid}")
            continue
        data = json.loads(raw_json.read_text(encoding="utf-8"))
        total_dur = float(data.get("duration") or 0.0)
        turns = build_turns_from_words(data.get("words", []), max_sec=args.max_sec)

        # Rank speakers in this video by total speaking time so the main speaker appears first
        speaker_totals: dict[str, float] = {}
        for t in turns:
            speaker_totals[t["speaker"]] = speaker_totals.get(t["speaker"], 0.0) + (t["end"] - t["start"])

        kept_in_vid = 0
        for idx, t in enumerate(turns):
            dur = t["end"] - t["start"]
            if dur < args.min_sec:
                continue
            orpheus_text = map_orpheus_text(t["text"])
            if not orpheus_text:
                continue

            prev_end = turns[idx - 1]["end"] if idx > 0 else 0.0
            next_start = turns[idx + 1]["start"] if idx + 1 < len(turns) else (total_dur or t["end"] + args.pad_sec)
            clip_start = max(prev_end, t["start"] - args.pad_sec, 0.0)
            clip_end = min(next_start, t["end"] + args.pad_sec)
            if clip_end - clip_start < args.min_sec:
                clip_start, clip_end = t["start"], t["end"]

            clip_id = f"{vid}_{idx:04d}_{t['speaker']}"
            wav_path = CLIPS_DIR / f"{clip_id}.wav"
            if args.overwrite or not wav_path.is_file():
                slice_audio_ffmpeg(audio_path, clip_start, clip_end, wav_path)

            prev = existing_status.get(clip_id, {})
            manifest.append({
                "id": clip_id,
                "video_id": vid,
                "speaker": t["speaker"],
                "speaker_total_sec": round(speaker_totals.get(t["speaker"], 0.0), 1),
                "start": round(clip_start, 3),
                "end": round(clip_end, 3),
                "duration": round(clip_end - clip_start, 3),
                "raw_text": t["text"],
                "text": prev.get("text", orpheus_text),
                "wav": str(wav_path.relative_to(PROCESSED_DIR)),
                "status": prev.get("status", "unreviewed"),  # unreviewed | keep | drop
            })
            kept_in_vid += 1
        print(f"[{vid}] sliced {kept_in_vid} clips (total turns={len(turns)})", flush=True)

    # Sort so the highest-duration speaker in each video comes first (usually Uncle Ruckus!)
    manifest.sort(key=lambda r: (r["video_id"], -r["speaker_total_sec"], r["start"]))
    MANIFEST_PATH.write_text(json.dumps(manifest, indent=2, ensure_ascii=False), encoding="utf-8")
    total_min = sum(r["duration"] for r in manifest) / 60.0
    print(f"\nDone: {len(manifest)} clips ({total_min:.1f} min) written to {CLIPS_DIR}")
    print(f"Manifest: {MANIFEST_PATH}")


if __name__ == "__main__":
    main()
