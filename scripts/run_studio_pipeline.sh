#!/usr/bin/env bash
# End-to-end Uncle Ruckus Studio (2160p lossless FLAC) cleaning + SNAC prep + 5-epoch Orpheus-3B fine-tune pipeline.
#
# Usage on /workspace/vol:
#   bash /workspace/vol/prosody/scripts/run_studio_pipeline.sh prep     # Demucs + wespeaker + SNAC JSONL (runs on 8GB+ GPU)
#   bash /workspace/vol/prosody/scripts/run_studio_pipeline.sh train    # 5-epoch Orpheus-3B BF16 fine-tune (runs on 24GB+ GPU)
set -euo pipefail

export HF_HOME="${HF_HOME:-/workspace/vol/hf_cache}"
export HF_HUB_ENABLE_HF_TRANSFER=0
REPO="/workspace/vol/prosody"
AUDIO_ROOT="/workspace/vol/boondocks_audio"
CLIPS_DIR="/workspace/vol/ruckus_studio_clips"
SNAC_DIR="/workspace/vol/ruckus_studio_snac"
CKPT_DIR="/workspace/vol/orpheus_ruckus_studio"
CENTROID="$REPO/characters/ruckus/voiceprint/voiceprint_centroid.npy"

MODE="${1:-prep}"

if [[ "$MODE" == "prep" || "$MODE" == "all" ]]; then
  echo "=== [1/2] Batch Run-2 Studio Ruckus extraction (raw 5.1 FC + MossFormer2_SE_48K + VAD tail + wespeaker) ==="
  python3 -u "$REPO/scripts/batch_extract_ruckus.py" \
    --audio-root "$AUDIO_ROOT" \
    --centroid "$CENTROID" \
    --out-dir "$CLIPS_DIR" \
    --threshold 0.68 \
    --raw-bg-ratio 0.08 \
    --max-bg-ratio 0.28 \
    --max-noise-floor 0.004 \
    --tail-pad-ms 250 \
    --min-next-gap-ms 220

  echo "=== [2/2] Pre-tokenizing SNAC 24 kHz train/val JSONL (with 300ms trailing silence pad) ==="
  python3 -u "$REPO/scripts/prep_dataset.py" \
    --input-dir "$CLIPS_DIR" \
    --output-dir "$SNAC_DIR" \
    --speaker ruckus \
    --tokenizer canopylabs/orpheus-3b-0.1-pretrained \
    --skip-asr \
    --lead-silence-ms 60 \
    --trailing-silence-ms 300 \
    --fade-in-ms 15 \
    --fade-out-ms 35 \
    --max-noise-floor 0.004 \
    --val-count 30
  echo "=== PREP COMPLETE: $SNAC_DIR ==="
fi

if [[ "$MODE" == "train" || "$MODE" == "all" ]]; then
  echo "=== Starting 5-epoch Orpheus-3B full BF16 fine-tune ==="
  python3 -u "$REPO/scripts/train_orpheus.py" \
    --base-model canopylabs/orpheus-3b-0.1-pretrained \
    --train-jsonl "$SNAC_DIR/train.jsonl" \
    --val-jsonl "$SNAC_DIR/val.jsonl" \
    --output-dir "$CKPT_DIR" \
    --epochs 5 \
    --lr 5e-5 \
    --batch-size 1 \
    --grad-accum 2 \
    --max-seq-len 3072
  echo "=== TRAINING COMPLETE: $CKPT_DIR ==="
fi
