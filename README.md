# prosody

Full-duplex expressive character voice stack built around a **full BF16 fine-tune of `canopylabs/orpheus-3b-0.1-ft`**, paired with a **single shared `nvidia/canary-qwen-2.5b`** (powering both the 12.5 Hz `ConformerTurnHead` and Ears ASR), and **`Huihui-Qwen3.5-9B-abliterated`** (Brain).

Designed for **1× RTX PRO 6000 Blackwell (96 GB, ~1.8 TB/s)** with zero quantization compromises and **~330 ms** end-to-end voice-to-voice latency.

---

## Architecture

```text
Mic (24 kHz, 80 ms frames)
  └─► [Shared FastConformer Encoder — nvidia/canary-qwen-2.5b (12.5 Hz native)]
        ├─► [Turn-Taking — 7M]  ConformerTurnHead (conformer_turn_4way.pt)
        │      • Outputs LISTEN / SPEAK / YIELD / BACKCHANNEL (~15 ms on CUDA)
        │      • On YIELD → aborts both vLLM streams (<15 ms) + flushes audio queue
        │
        └─► [Ears — on SPEAK]   Canary-Qwen-2.5B decoder (BF16, ~60 ms)
               │  punctuated text (nails slang, drawl, names)
               ▼
            [Brain — vLLM #1]   vanch007/Huihui-Qwen3.5-9B-abliterated (BF16 + prefix cache, ~95 ms to 1st clause)
               │  streams dialogue + <laugh> <chuckle> <sigh> <gasp> <groan>
               │  early first-clause flush at 5–7 words
               ▼
            [Mouth — vLLM #2]   Orpheus-3B fine-tune (full BF16 + CUDA graphs, ~220 tok/s, ~140 ms TTFA)
               │  streams every 14–28 SNAC tokens (sliding window + 5 ms crossfade)
               ▼
            [Vocoder — CUDA]    hubertsiuzdak/snac_24khz (~6 ms) → 24 kHz WebSocket audio out
```

### Resource & Latency Budget (1× RTX PRO 6000 — 96 GB)

| Component | Model | State | VRAM | Latency / Speed |
| --- | --- | --- | --- | --- |
| **Shared Ears + Turn** | `nvidia/canary-qwen-2.5b` + 7M `ConformerTurnHead` | Frozen enc / **Trained head** | ~5.1 GB | ~15 ms turn / ~75 ms ASR |
| **Brain (LLM)** | `Huihui-Qwen3.5-9B-abliterated` (vLLM BF16) | Frozen | ~22.0 GB | ~95 ms to 1st 6-word clause |
| **Mouth (TTS)** | `canopylabs/orpheus-3b-0.1-ft` (full BF16 fine-tune, vLLM) | **Trained** | ~8.6 GB | ~220 tok/s (2.5–3× RT), ~140 ms TTFA |
| **Vocoder** | `hubertsiuzdak/snac_24khz` (CUDA) | Frozen | ~0.2 GB | ~6 ms/chunk |
| **Total** | | | **~36 GB / 96 GB** | **~330 ms voice-to-voice** |

*(~60 GB VRAM remains free for KV cache, concurrent streams, or stepping up to a 27B–32B Brain later.)*

---

## Why This Captures Real Character Prosody

Most TTS models sound monotone because standard pipelines aggressively VAD-trim pauses, normalize dynamics, and average across thousands of neutral speakers. Here:

1. **Autoregressive discrete audio tokens (`Orpheus-3B` + `SNAC-24kHz`):** Generates 84 tokens/sec (7 tokens/frame × 12 Hz) with temperature sampling so it can commit to sudden 1-second dramatic pauses, yelling, mumbling, and expressive `<laugh>`, `<chuckle>`, `<sigh>`, `<gasp>`, `<groan>` tags.
2. **Pause-intact single-character data (1–2 hours):** Strip show music/SFX with Demucs, keep ONLY clean non-overlapping target-speaker dialogue, and **do not trim mid-sentence pauses or breaths** (keep 1.5s–20s chunks).
3. **Conservative full BF16 fine-tune:** Start from `canopylabs/orpheus-3b-0.1-ft` (preserves English + expressive tag priors), mask loss (`-100`) on text tokens before `SOS`, use `lr=1.5e-5` with cosine decay, and save **every epoch (1–5)** so you pick the best checkpoint by ear before overfitting.

---

## Repo Layout

- `prosody/snac_codec.py` — Orpheus special token IDs, 7-token SNAC interleaving/de-interleaving, prompt builder + loss-masking helper, and **sliding-window streaming SNAC decoder** with 5 ms crossfade.
- `prosody/turn_head.py` — 7M 4-way causal `ConformerTurnHead` (`LISTEN / SPEAK / YIELD / BACKCHANNEL`) on Canary-Qwen's 12.5 Hz FastConformer encoder.
- `prosody/streaming_orpheus.py` — Drop-in `StreamingOrpheusMouth` (early first-clause flush, SSE streaming from localhost `vLLM`, <15 ms barge-in cancel).
- `prosody/canary_asr.py` — Drop-in `CanaryQwenASR` (`nvidia/canary-qwen-2.5b` or `nvidia/parakeet-tdt-0.6b-v3` with shared `encode_audio()` for `ConformerTurnHead` + ASR transcription).
- `characters/README.md` — High-precision character data curation pipeline (YouTube audio download → Demucs vocal separation → ElevenLabs Scribe v3 diarized timestamps → pause-intact slicing & dedup → `pyannote/wespeaker-voxceleb-resnet34-LM` acoustic voiceprint scoring → cutoff spot-check), with `characters/ruckus/urls.txt` as the first character.
- `scripts/prep_dataset.py` — Data prep pipeline: `ffmpeg` 24 kHz mono → optional Demucs vocal isolation → pause-preserving chunking → ASR transcription (or existing `.txt`/manifest) → `snac_24khz` pre-tokenization into `train.jsonl` + `val.jsonl`.
- `scripts/train_orpheus.py` — Full BF16 fine-tune of `canopylabs/orpheus-3b-0.1-ft` with gradient checkpointing, epoch 1–5 checkpointing, and optional auto-upload to Hugging Face.
- `scripts/train_turn_head.py` — Trains the 7M echo-proof 4-way `ConformerTurnHead` on 180h JOSIE using Canary's frozen FastConformer encoder (~20 min on GPU).
- `scripts/run_orpheus.py` — Local MPS/CUDA one-shot synthesis & multi-epoch A/B listening tool.
- `tests/test_snac_streaming.py` — Unit tests for SNAC interleaving, streaming crossfade continuity, loss-masked prompt packing, and `ConformerTurnHead` causality.

---

## Quickstart

### 1. Local test (already downloaded in `model/`)
```bash
/Users/mali/ai/phonon-duplex/.venv/bin/python scripts/run_orpheus.py \
  --model-dir model \
  --voice tara \
  --max-new-tokens 1500 \
  --text "<gasp> Wait—don't you dare walk away from me! <sigh> I'm not letting you go!" \
  --output outputs/test.wav
```

### 2. Prep Uncle Ruckus dataset (drop diarized clips into `data/raw_ruckus/`)
If your clips are already diarized WAV/FLAC/MP3 files (optionally with matching `.txt` transcripts, or auto-transcribed with `canary-qwen-2.5b`):
```bash
python scripts/prep_dataset.py \
  --input-dir data/raw_ruckus \
  --output-dir data/ruckus_snac \
  --speaker ruckus \
  --demucs \
  --asr-model nvidia/canary-qwen-2.5b \
  --val-count 20
```
*(Omit `--demucs` if your clips are already clean vocals with no background music; pass `--skip-asr` if you already have `.txt` sidecars or a `metadata.jsonl`.)*

### 3. Full BF16 Fine-Tune (on 1× L40S / A100 / H100 / RTX PRO 6000)
```bash
python scripts/train_orpheus.py \
  --base-model canopylabs/orpheus-3b-0.1-ft \
  --train-jsonl data/ruckus_snac/train.jsonl \
  --val-jsonl data/ruckus_snac/val.jsonl \
  --output-dir checkpoints/orpheus-3b-ruckus \
  --epochs 5 \
  --lr 1.5e-5 \
  --batch-size 2 \
  --grad-accum 8 \
  --hf-repo lewenberg/orpheus-3b-ruckus
```
*(Saves `epoch_1` through `epoch_5`. Listen to all 5 on held-out + unseen modern lines—Epoch 2 or 3 is typically the sweet spot.)*

### 4. Train 4-way `ConformerTurnHead` on Canary's encoder (~20 min on cached 180h JOSIE)
```bash
python scripts/train_turn_head.py \
  --data-dir /mnt/data/raw_josie \
  --asr-model nvidia/canary-qwen-2.5b \
  --output checkpoints/conformer_turn_4way.pt \
  --steps 2000 \
  --hf-repo lewenberg/orpheus-3b-ruckus
```

### 5. Serve live on RTX PRO 6000 (`vLLM` + `StreamingOrpheusMouth`)
```bash
# Terminal 1 — Brain LLM
vllm serve vanch007/Huihui-Qwen3.5-9B-abliterated --dtype bfloat16 --enable-prefix-caching --port 8001

# Terminal 2 — Mouth TTS (Uncle Ruckus)
vllm serve lewenberg/orpheus-3b-ruckus --dtype bfloat16 --gpu-memory-utilization 0.15 --port 8002
```
Then swap `StreamingPhononMouth` → `StreamingOrpheusMouth(vllm_url="http://127.0.0.1:8002", voice="ruckus")` and ASR → `CanaryQwenASR()` in `phonon-duplex`.
