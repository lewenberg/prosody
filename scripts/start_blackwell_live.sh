#!/usr/bin/env bash
# Fast boot script for 100% LOCAL Prosody 12.5 Hz Full-Duplex stack on Blackwell (RTX 5090 / RTX PRO 6000).
# Runs BOTH Brain LLM (:8001) and Orpheus-3B Mouth (:8002) locally via vLLM — zero external APIs.
#
# Usage:
#   export ORPHEUS_EPOCH="epoch_1"
#   export BRAIN_MODEL="mlabonne/Meta-Llama-3.1-8B-Instruct-abliterated"
#   bash scripts/start_blackwell_live.sh
set -euo pipefail

export HF_HOME="${HF_HOME:-/workspace/hf_cache}"
export HF_HUB_ENABLE_HF_TRANSFER=0

REPO_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
VLLM_BIN="${VLLM_BIN:-/opt/vllm_venv/bin/vllm}"
if [[ ! -x "$VLLM_BIN" && -x "/workspace/vllm_venv/bin/vllm" ]]; then
  VLLM_BIN="/workspace/vllm_venv/bin/vllm"
fi

BRAIN_MODEL="${BRAIN_MODEL:-mlabonne/Meta-Llama-3.1-8B-Instruct-abliterated}"
BRAIN_QUANT="${BRAIN_QUANT:-fp8}"
BRAIN_MEM_UTIL="${BRAIN_MEM_UTIL:-0.45}"
MOUTH_REPO="${MOUTH_REPO:-lewenberg/orpheus-3b-ruckus}"
ORPHEUS_EPOCH="${ORPHEUS_EPOCH:-epoch_1}"
MOUTH_MEM_UTIL="${MOUTH_MEM_UTIL:-0.35}"
TURN_CKPT="${TURN_CKPT:-/workspace/checkpoints/freeze_omni_turn_4way.pt}"

# Resolve Mouth model path (root = repo root, or explicit subfolder like epoch_1..epoch_5)
if [[ "$ORPHEUS_EPOCH" == "root" ]]; then
  MOUTH_TARGET="$MOUTH_REPO"
else
  MOUTH_TARGET="$(python3 -c "
from huggingface_hub import snapshot_download
from pathlib import Path
root = Path(snapshot_download('${MOUTH_REPO}', allow_patterns=['${ORPHEUS_EPOCH}/*']))
print(root / '${ORPHEUS_EPOCH}')
")"
fi

echo "Stopping any existing vLLM / serve_duplex processes..."
for pid in $(pgrep -f '/vllm serve' || true); do kill "$pid" 2>/dev/null || true; done
for pid in $(pgrep -f 'python3.*serve_duplex.py' || true); do kill "$pid" 2>/dev/null || true; done
sleep 2

echo "Starting LOCAL vLLM Brain (${BRAIN_MODEL}, quant=${BRAIN_QUANT}) on :8001..."
QUANT_ARGS=()
if [[ -n "$BRAIN_QUANT" && "$BRAIN_QUANT" != "none" ]]; then
  QUANT_ARGS=(--quantization "$BRAIN_QUANT")
fi
nohup "$VLLM_BIN" serve "$BRAIN_MODEL" \
  --served-model-name "$BRAIN_MODEL" \
  --host 127.0.0.1 --port 8001 \
  --dtype bfloat16 \
  "${QUANT_ARGS[@]}" \
  --gpu-memory-utilization "$BRAIN_MEM_UTIL" \
  --max-model-len 4096 \
  --max-num-seqs 4 \
  > /workspace/vllm_brain.log 2>&1 < /dev/null &
BRAIN_PID=$!

for i in $(seq 1 120); do
  if curl -sf http://127.0.0.1:8001/health >/dev/null; then
    echo "LOCAL Brain (:8001) READY in $((i * 2))s!"
    break
  fi
  if ! kill -0 "$BRAIN_PID" 2>/dev/null; then
    echo "vLLM Brain CRASHED:"
    tail -n 40 /workspace/vllm_brain.log
    exit 1
  fi
  sleep 2
done
curl -sf http://127.0.0.1:8001/health >/dev/null

echo "Starting LOCAL vLLM Mouth (${MOUTH_TARGET}) on :8002..."
nohup "$VLLM_BIN" serve "$MOUTH_TARGET" \
  --served-model-name "$MOUTH_REPO" \
  --host 127.0.0.1 --port 8002 \
  --dtype bfloat16 \
  --gpu-memory-utilization "$MOUTH_MEM_UTIL" \
  --max-model-len 4096 \
  --max-num-seqs 4 \
  > /workspace/vllm_mouth.log 2>&1 < /dev/null &
MOUTH_PID=$!

for i in $(seq 1 120); do
  if curl -sf http://127.0.0.1:8002/health >/dev/null; then
    echo "LOCAL Mouth (:8002) READY in $((i * 2))s!"
    break
  fi
  if ! kill -0 "$MOUTH_PID" 2>/dev/null; then
    echo "vLLM Mouth CRASHED:"
    tail -n 40 /workspace/vllm_mouth.log
    exit 1
  fi
  sleep 2
done
curl -sf http://127.0.0.1:8002/health >/dev/null

TURN_ARGS=()
if [[ -f "$TURN_CKPT" ]]; then
  TURN_ARGS=(--turn-ckpt "$TURN_CKPT")
fi

echo "Starting serve_duplex.py on :8080 (100% LOCAL)..."
nohup python3 -u "$REPO_DIR/scripts/serve_duplex.py" \
  --host 127.0.0.1 --port 8080 \
  --brain-url http://127.0.0.1:8001/v1 \
  --brain-model "$BRAIN_MODEL" \
  --mouth-url http://127.0.0.1:8002 \
  --mouth-model "$MOUTH_REPO" \
  --voice ruckus \
  "${TURN_ARGS[@]}" \
  > /workspace/serve_duplex.log 2>&1 < /dev/null &

for i in $(seq 1 60); do
  if curl -sf http://127.0.0.1:8080/health; then
    echo ""
    echo "LOCAL_BLACKWELL_DUPLEX_READY"
    nvidia-smi --query-gpu=name,memory.used,memory.total --format=csv,noheader
    exit 0
  fi
  sleep 2
done

echo "serve_duplex FAILED:"
tail -n 50 /workspace/serve_duplex.log
exit 1
