# Prosody — Engineering Learnings & Benchmarks

*Last updated: 2026-12-31*

---

## 1. Studio Voice Fine-Tuning (`lewenberg/orpheus-3b-ruckus`)

- **Audio quality matters far more than quantity:** Extracting 22.22 minutes (240 train / 26 val) from 48 kHz lossless 2160p MKV FLACs (extracting the 5.1 center channel `FC` on S03–S04 before `htdemucs`, filtering with `wespeaker >= 0.68` + Whisper-large-v3-turbo verbatim verification) produced dramatically cleaner prosody and voice fidelity than larger noisy YouTube scrapes.
- **Epoch selection (full BF16 Orpheus-3B):**
  - `epoch_1`: `val_loss = 4.6792` (cleanest generalization, slightly lighter character)
  - `epoch_2`: `val_loss = 4.6980` (promoted to repo root)
  - `epoch_3`: `val_loss = 4.9462` (**preferred live voice** — strongest Uncle Ruckus cadence, grit, and comic timing)
  - `epoch_4`: `val_loss = 5.2321`, `epoch_5`: `val_loss = 5.2791` (overfit/flatlined)
- **Strict text normalization (`clean_for_orpheus`):** Orpheus-3B must only receive characters present in the training transcripts (`A-Za-z0-9 !"',-.:?`). Stripping `<tags>`, stage directions, ellipses (`...`), and em-dashes prevents audio gibberish.
- **Tokenizer compatibility:** Fine-tuned checkpoints saved under `transformers 5.x` can raise `TokenizersBackend` `ValueError` on `transformers 4.57`; fall back to `canopylabs/orpheus-3b-0.1-pretrained` tokenizer in `StreamingOrpheusMouth`.

---

## 2. Hardware: RTX 5090 (32 GB) vs RTX PRO 6000 Blackwell (96 GB)

| Spec | RTX 5090 | RTX PRO 6000 Blackwell |
| :--- | :--- | :--- |
| **Memory Bandwidth** | **1,792 GB/s** (512-bit GDDR7) | **1,792 GB/s** (512-bit GDDR7 ECC) |
| **VRAM** | 32 GB | **96 GB** |
| **CUDA / Tensor Cores** | 21,760 / 680 | 24,064 / 752 |

- **Key insight:** Single-stream token generation is memory-bandwidth bound, and both GPUs have the **exact same `1,792 GB/s` bandwidth**. Upgrading to RTX PRO 6000 does **not** fix software streaming bugs — it unlocks **3× VRAM (96 GB)** so we can run a much smarter 24B–70B / MoE unfiltered local Brain alongside BF16 Orpheus-3B + Whisper + neural turn head with zero OOM pressure.
- **Critical vLLM flag on 32 GB GPUs:** Always pass `--max-num-seqs 4` when co-hosting dual vLLM servers (`:8001` Brain + `:8002` Mouth). Default `batch=512` CUDA graph capture consumes ~8.2 GiB of extra VRAM and OOMs the second server.
- **100% Local Brain Rule:** Never route the Brain through OpenRouter or external APIs. Local vLLM delivers **`23–34 ms` TTFT** vs hundreds of ms over the internet.

---

## 3. Root Causes of Streaming Audio Choppiness & How We Fixed Them

Using per-turn SQLite telemetry (`app/data/telemetry.sqlite`), sample-aligned 24 kHz stereo WAVs (`Ch0` user / `Ch1` assistant), and live `✓ / ✕` turn approval flags, we isolated and fixed every audio hiccup:

1. **1-Word First-Clause Hallucination Loop (CRITICAL):**
   - `StreamingOrpheusMouth.push_text_delta()` checked `len(words) >= 5` on the *whole* buffer, then cut at the *first* comma match (`_FIRST_CLAUSE_RE.search()`). Replies starting with `"Aw, shucks..."` flushed **`"Aw,"` (1 word!)** to Orpheus.
   - Orpheus-3B hallucinates/loops gibberish for 5–7 seconds on 1-word prompts and drops out between clauses. Every single `✕` turn in session `1c1cb1035c5a` had `"Aw,"` as its first clause; the sole `✓` turn had a full 4-word sentence.
2. **Mid-Sentence Splits → Prosody Jump-Cuts & Fragment Garbling:**
   - Splitting a turn across multiple independent Orpheus calls (especially on commas or a 10-word cap) caused abrupt pitch/volume jump-cuts and garbled fragment starts (observed directly in `3b6fe11fc999.wav` Turns #2, #5, #8, #11).
   - **Fix (Option A — Single-Pass Orpheus):** Cap Brain replies to tight 1–2 sentences (`max_tokens=65`) and synthesize the **entire cleaned reply in ONE continuous Orpheus stream**. Eliminates jump-cuts, inter-clause dropouts, and early-EOS tail truncation.
3. **SNAC Right-Edge Convolutional Artifacts:**
   - `StreamingSNACDecoder` previously decoded with `2` left context frames and **`0` right context frames**, emitting right-edge conv padding distortion every 341 ms.
   - **Fix:** Hold back `right_context_frames=1` (`min_first_frames=3, chunk_frames=4, context_frames=2, right_context_frames=1`) and trim both left and right overlap before crossfading. Same 4-frame initial latency, clean chunk boundaries.
4. **Cold-Start CUDA JIT Freezes on Turn 1:**
   - Zero-filled Whisper warmup skipped Blackwell CUDA decoder JIT (causing a `15.4 s` Turn 1 freeze). Unwarmed SNAC caused a `5.3 s` Turn 1 freeze (`48946227e196`).
   - **Fix:** Warm up **both** Whisper (with non-silent audio) and SNAC (with a dummy 4-frame decode) at server startup before accepting connections.
5. **AudioWorklet Re-Prime Stutter & Double-Buffering:**
   - `app/src/worklet.ts` previously reset `outPrimed = false` on any 1-frame queue underrun, turning tiny network jitters into 240 ms stutters. Fixed to only re-prime after ~400 ms (`>75` callbacks) of genuine turn-end silence.
   - Once single-pass Orpheus eliminated inter-clause gaps, trimming `prebuffer_frames` (`4 → 2`, `160 ms`) + `jitterTarget` (`2 → 1`, `80 ms`) and tightening fallback silence timeout (`480 ms → 320 ms`, Zipformer endpoint `240 ms → 160 ms`) saved **`~400 ms`** of dead wait time.

---

## 4. Measured Benchmarks (RTX 5090, 100% Local Stack)

| Session | Config | Avg ASR | Brain TTFT | Mouth TTFA | E2E | vLLM Mouth | RTF | Notes |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :--- |
| `1c1cb1035c5a` | `epoch_3`, clause split | 69 ms | 26.6 ms | 658 ms | 1,080 ms | 125 tok/s | 0.658x | 1-word `"Aw,"` hallucination loops |
| `3b6fe11fc999` | `epoch_3`, min-5w split + SNAC lookahead | 82.7 ms | 32.3 ms | 684 ms | 1,142 ms | 125 tok/s | 0.664x | Zero loops; jump-cuts on mid-sentence splits |
| `90f16595475e` | `epoch_3`, **Option A single-pass** + trimmed buffers | **68.3 ms** | **33.8 ms** | **946 ms** | **1,120–1,280 ms** | **132 tok/s** | **0.621x** | Smooth single-breath audio (`✓` on Turns 1, 3, 4) |

---

## 5. Training Run #2 (Clean Data + Streaming Audio Fixes)

Diagnosed from live RTX PRO 6000 session `02319dd23e4e.wav` (Qwen4-35B-A3B Brain + `epoch_3` Mouth):
- **Static root causes:** `epoch_3` overfit onto residual `htdemucs` hiss (`p10` noise floor jumped **17×** from `0.0002` in `epoch_1/2` to `0.0034` in `epoch_3`); browser `worklet.ts` used naive linear interpolation (24 kHz → 48 kHz aliasing); `StreamingSNACDecoder` double-blended `_prev_tail` on chunk boundaries.
- **Abrupt end-of-turn "nip" root causes:** `max_tokens=1200` (`14.59 s`) hard-cut longer turns mid-word (Turns 10–12); Run #1 sliced clips at `SRT end + 0.08 s` (`< 1` SNAC frame) with zero trailing silence before `EOS_ID`; `flush()` had no tail fade-out.
- **Data-prep fixes implemented for Run #2 (5 epochs):**
  1. [`scripts/batch_extract_ruckus.py`](scripts/batch_extract_ruckus.py): Use Demucs as an **SNR filter** (`bg_ratio = rms(no_vocals)/rms(vocals)`) — slice **raw untouched studio FLAC / 5.1 FC** when `bg_ratio <= 0.08`, drop heavy music (`> 0.28`) and noisy clips (`p10 > 0.004`), refine boundaries via 20 ms vocal-energy tail tracking (`+250 ms` natural vocal release), and drop clips cut off by adjacent SRT cues (`< 220 ms` gap) or high-energy hard cuts.
  2. [`scripts/prep_dataset.py`](scripts/prep_dataset.py): Apply `15 ms` / `35 ms` cosine edge fades + prepend `60 ms` and append **`300 ms` clean trailing silence** before SNAC encoding so Orpheus learns natural word decay before `EOS_ID`.
  3. [`scripts/run_studio_pipeline.sh`](scripts/run_studio_pipeline.sh): Wired all Run #2 flags into `prep` + 5-epoch `train`.
- **Inference fixes implemented:**
  1. [`prosody/snac_codec.py`](prosody/snac_codec.py): True held-tail overlap-add cosine crossfade (zero double-played audio), `40 ms` cosine fade-out + `160 ms` clean trailing silence on `flush()`.
  2. [`prosody/streaming_orpheus.py`](prosody/streaming_orpheus.py): Bumped `max_tokens` `1200 → 2048` (~25 s) and tightened default sampling (`temperature=0.45`, `top_p=0.82`).
  3. [`app/src/worklet.ts`](app/src/worklet.ts): Replaced linear 24 kHz → 48 kHz upsampling with 4-tap Catmull-Rom cubic interpolation + chunk-boundary history.

## 6. Next Latency & Quality Wins

1. **Bigger Unfiltered Brain on 96 GB RTX PRO 6000 Blackwell:** Replace 8B Llama with a much smarter unfiltered MoE / 24B–32B+ model (e.g. `Qwen3-30B-A3B` abliterated MoE for 200+ tok/s speed + 30B wit, or `Mistral-Small-24B` / `Llama-3.3-70B` abliterated FP8).
2. **Restore Neural 12.5 Hz Turn Head:** Replace fallback `320 ms` silence timeout with `conformer_turn_4way.pt` (on HF) or `freeze_omni_turn_4way.pt` (on persistent volume `69061933`) to shave another `150–250 ms` off end-of-speech detection and enable natural neural barge-in (`YIELD`).
