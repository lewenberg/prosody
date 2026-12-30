#!/usr/bin/env python3
"""Batch-classify unreviewed speaker clips using google/gemini-4-neon on OpenRouter.

Preserves all existing human-labeled clips (status != 'unreviewed'), saves progress
after every batch, and syncs clips into:
  data/processed/ruckus/   (WAV + .txt for status == 'keep')
  data/processed/other/    (WAV + .txt for status == 'drop')
"""

from __future__ import annotations

import argparse
import base64
import json
import os
import shutil
import sys
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
import threading
import requests

ROOT = Path(__file__).resolve().parents[1]
PROCESSED = ROOT / "data" / "processed"
MANIFEST_PATH = PROCESSED / "manifest.json"
RUCKUS_DIR = PROCESSED / "ruckus"
OTHER_DIR = PROCESSED / "other"
ENV_PATH = Path("/Users/mali/dev/rusty-chrome/.env")
OPENROUTER_URL = "https://openrouter.ai/api/v1/chat/completions"

LOCK = threading.Lock()


def load_api_key() -> str:
    key = os.getenv("OPENROUTER_API_KEY") or os.getenv("OPEN_ROUTER_PUBLIC_KEY")
    if key:
        return key
    if ENV_PATH.is_file():
        for line in ENV_PATH.read_text(encoding="utf-8").splitlines():
            s = line.strip()
            if s.startswith("export "):
                s = s[len("export "):].strip()
            for name in ("OPENROUTER_API_KEY=", "OPEN_ROUTER_PUBLIC_KEY="):
                if s.startswith(name):
                    val = s.split("=", 1)[1].strip().strip('"').strip("'")
                    if val:
                        return val
    raise SystemExit("No OpenRouter API key found in env or /Users/mali/dev/rusty-chrome/.env")


def link_or_copy(src: Path, dst: Path) -> None:
    if dst.exists():
        return
    try:
        os.link(src, dst)
    except OSError:
        shutil.copy2(src, dst)


def sync_clip(row: dict) -> None:
    src_wav = PROCESSED / row["wav"]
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


def save_manifest(manifest: list[dict]) -> None:
    tmp = MANIFEST_PATH.with_suffix(".json.tmp")
    tmp.write_text(json.dumps(manifest, indent=2, ensure_ascii=False), encoding="utf-8")
    tmp.replace(MANIFEST_PATH)


def classify_batch(
    batch_idx: int,
    batch: list[dict],
    refs: list[tuple[str, str]],
    api_key: str,
    model: str,
) -> tuple[int, list[dict], float]:
    content: list[dict] = [
        {
            "type": "text",
            "text": (
                "You are classifying cartoon dialogue clips from The Boondocks for a single-speaker Uncle Ruckus TTS dataset.\n"
                "Below are REFERENCE clips of Uncle Ruckus's voice (voiced by Gary Anthony Williams — deep, gravelly, raspy Southern drawl; note he sometimes pitches up when mocking, yelling, or excited):"
            ),
        }
    ]
    for i, (ref_desc, ref_b64) in enumerate(refs, 1):
        content.append({"type": "text", "text": f"Reference #{i}: {ref_desc}"})
        content.append({"type": "input_audio", "input_audio": {"data": ref_b64, "format": "wav"}})

    content.append({
        "type": "text",
        "text": (
            f"Now listen carefully to each of the {len(batch)} candidate clips below and compare each voice strictly against the Reference clips.\n"
            "Mark is_ruckus=true ONLY if the speaker is clearly Uncle Ruckus speaking cleanly (even when yelling, mocking, or laughing).\n"
            "Mark is_ruckus=false for any other character (Robert Freeman/Granddad, Riley, Huey, Tom, Ed Wuncler, news anchors, narrators, singers) or if another character talks over him.\n"
            f"Return ONLY a JSON array of {len(batch)} objects in order, each with exact keys: "
            '{"id": "...", "is_ruckus": true/false, "speaker_guess": "...", "reason": "very short phrase"}.'
        ),
    })

    for i, row in enumerate(batch, 1):
        cand_b64 = base64.b64encode((PROCESSED / row["wav"]).read_bytes()).decode("ascii")
        content.append({
            "type": "text",
            "text": f"Clip #{i} (id={row['id']}, dur={row['duration']:.1f}s, transcript={row['text']!r}):",
        })
        content.append({"type": "input_audio", "input_audio": {"data": cand_b64, "format": "wav"}})

    headers = {"Authorization": f"Bearer {api_key}", "Content-Type": "application/json"}
    payload = {
        "model": model,
        "temperature": 0,
        "max_tokens": 4096,
        "reasoning": {"effort": "low"},
        "messages": [{"role": "user", "content": content}],
    }

    last_err = None
    for attempt in range(1, 5):
        try:
            resp = requests.post(OPENROUTER_URL, headers=headers, json=payload, timeout=180)
            if resp.status_code == 200:
                j = resp.json()
                raw_txt = (j["choices"][0]["message"].get("content") or "").strip()
                if raw_txt.startswith("```"):
                    raw_txt = raw_txt.split("\n", 1)[1].rsplit("```", 1)[0].strip()
                parsed = json.loads(raw_txt)
                if not isinstance(parsed, list):
                    raise ValueError(f"Expected JSON list, got {type(parsed)}")
                cost = float((j.get("usage") or {}).get("cost") or 0.0)
                return batch_idx, parsed, cost
            last_err = f"HTTP {resp.status_code}: {resp.text[:300]}"
            wait = 5 * attempt if resp.status_code in (402, 429, 500, 502, 503) else 3
            print(f"[batch {batch_idx}] attempt {attempt} failed ({last_err}); retrying in {wait}s", flush=True)
            time.sleep(wait)
        except Exception as e:
            last_err = str(e)
            print(f"[batch {batch_idx}] attempt {attempt} error ({last_err}); retrying...", flush=True)
            time.sleep(4 * attempt)

    raise RuntimeError(f"Batch {batch_idx} failed after retries: {last_err}")


def main() -> None:
    parser = argparse.ArgumentParser(description="Auto-label unreviewed clips via OpenRouter google/gemini-4-neon.")
    parser.add_argument("--model", default="google/gemini-4-neon")
    parser.add_argument("--batch-size", type=int, default=10)
    parser.add_argument("--workers", type=int, default=2)
    args = parser.parse_args()

    api_key = load_api_key()
    RUCKUS_DIR.mkdir(parents=True, exist_ok=True)
    OTHER_DIR.mkdir(parents=True, exist_ok=True)

    manifest = json.loads(MANIFEST_PATH.read_text(encoding="utf-8"))
    by_id = {r["id"]: r for r in manifest}

    # Pick 2 diverse verified reference clips from user's kept clips
    kept = [r for r in manifest if r["status"] == "keep"]
    if not kept:
        raise SystemExit("Need at least 1 kept reference clip in manifest.json")
    kept_sorted = sorted(kept, key=lambda r: r["duration"])
    ref_rows = [kept_sorted[len(kept_sorted) // 3], kept_sorted[-1]] if len(kept_sorted) >= 2 else [kept_sorted[0]]
    refs = [
        (f"{r['id']} ({r['duration']:.1f}s): {r['text'][:90]}", base64.b64encode((PROCESSED / r["wav"]).read_bytes()).decode("ascii"))
        for r in ref_rows
    ]
    print(f"Using {len(refs)} verified Ruckus reference clips:", [r["id"] for r in ref_rows], flush=True)

    # Sync any already-labeled clips first
    for r in manifest:
        if r["status"] in ("keep", "drop"):
            sync_clip(r)

    todo = [r for r in manifest if r["status"] == "unreviewed"]
    print(f"Unreviewed clips to classify: {len(todo)} (batch_size={args.batch_size}, workers={args.workers}, model={args.model})", flush=True)
    if not todo:
        return

    batches = [todo[i:i + args.batch_size] for i in range(0, len(todo), args.batch_size)]
    total_cost = 0.0
    total_done = 0
    kept_new = 0
    dropped_new = 0
    t0 = time.time()

    with ThreadPoolExecutor(max_workers=args.workers) as ex:
        futs = {
            ex.submit(classify_batch, idx, batch, refs, api_key, args.model): (idx, batch)
            for idx, batch in enumerate(batches, 1)
        }
        for fut in as_completed(futs):
            bidx, batch = futs[fut]
            try:
                _, parsed, cost = fut.result()
            except Exception as exc:
                print(f"[batch {bidx}/{len(batches)}] FAILED: {exc}", flush=True)
                continue
            with LOCK:
                total_cost += cost
                matched = 0
                for item in parsed:
                    cid = item.get("id")
                    row = by_id.get(cid)
                    if not row or row["status"] != "unreviewed":
                        continue
                    is_r = bool(item.get("is_ruckus"))
                    row["status"] = "keep" if is_r else "drop"
                    row["ai_label"] = "keep" if is_r else "drop"
                    row["ai_speaker"] = str(item.get("speaker_guess") or "")
                    row["ai_reason"] = str(item.get("reason") or "")
                    sync_clip(row)
                    matched += 1
                    total_done += 1
                    if is_r:
                        kept_new += 1
                    else:
                        dropped_new += 1
                save_manifest(manifest)
                print(
                    f"[batch {bidx:2d}/{len(batches)}] +{matched} clips | "
                    f"progress={total_done}/{len(todo)} | kept={kept_new} other={dropped_new} | "
                    f"cost=${total_cost:.4f} | elapsed={time.time()-t0:.0f}s",
                    flush=True,
                )

    kept_all = [r for r in manifest if r["status"] == "keep"]
    other_all = [r for r in manifest if r["status"] == "drop"]
    rem_all = [r for r in manifest if r["status"] == "unreviewed"]
    kept_min = sum(r["duration"] for r in kept_all) / 60.0
    other_min = sum(r["duration"] for r in other_all) / 60.0
    print(
        f"\nDONE in {time.time()-t0:.1f}s | total_cost=${total_cost:.4f}\n"
        f"  ruckus/ : {len(kept_all)} clips ({kept_min:.1f} min)\n"
        f"  other/  : {len(other_all)} clips ({other_min:.1f} min)\n"
        f"  left    : {len(rem_all)} unreviewed",
        flush=True,
    )


if __name__ == "__main__":
    main()
