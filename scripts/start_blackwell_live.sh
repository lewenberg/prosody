#!/usr/bin/env bash
# Fast boot script for Prosody 12.5 Hz Full-Duplex stack on RTX PRO 6000 Blackwell.
#
# Usage:
#   export OPEN_ROUTER_PUBLIC_KEY="sk-or-..."
#   export ORPHEUS_EPOCH="epoch_3"          # optional: "root" (epoch_1) or "epoch_3" (default: epoch_3)
#   export TURN_CKPT="/workspace/checkpoints/freeze_omni_turn_4way.pt"
#   bash scripts/start_blackwell_live.sh
set -euo pipefail

export HF_HOME="${HF_HOME:-/workspace/hf_cache}"
export HF_HUB_ENABLE_HF_TRANSFER=0

REPO_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
VLLM_BIN="${VLLM_BIN:-/opt/vllm_venv/bin/vllm}"
if [[ ! -x "$VLLM_BIN" && -x "/workspace/vllm_venv/bin/vllm" ]]; then
  VLLM_BIN="/workspace/vllm_venv/bin/vllm"
fi

BRAIN_URL="${BRAIN_URL:-https://openrouter.ai/api/v1}"
BRAIN_MODEL="${BRAIN_MODEL:-google/gemini-3-flash-preview}"
MOUTH_REPO="${MOUTH_REPO:-lewenberg/orpheus-3b-ruckus}"
ORPHEUS_EPOCH="${ORPHEUS_EPOCH:-epoch_3}"
TURN_CKPT="${TURN_CKPT:-/workspace/checkpoints/freeze_omni_turn_4way.pt}"
GPU_MEM_UTIL="${GPU_MEM_UTIL:-0.40}"

if [[ -z "${OPEN_ROUTER_PUBLIC_KEY:-}" && -z "${BRAIN_API_KEY:-}" ]]; then
  echo "ERROR: Set OPEN_ROUTER_PUBLIC_KEY (or BRAIN_API_KEY) before running." >&2
  exit 1
fi

# Resolve model path (root = epoch_1, or subfolder like epoch_3)
if [[ "$ORPHEUS_EPOCH" == "root" || "$ORPHEUS_EPOCH" == "epoch_1" ]]; then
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

echo "Starting vLLM Mouth (${MOUTH_TARGET}) on :8002..."
nohup "$VLLM_BIN" serve "$MOUTH_TARGET" \
  --served-model-name "$MOUTH_REPO" \
  --host 127.0.0.1 --port 8002 \
  --dtype bfloat16 \
  --gpu-memory-utilization "$GPU_MEM_UTIL" \
  --max-model-len 4096 \
  > /workspace/vllm_mouth.log 2>&1 < /dev/null &
VLLM_PID=$!

for i in $(seq 1 120); do
  if curl -sf http://127.0.0.1:8002/health >/dev/null; then
    echo "vLLM READY in $((i * 2))s!"
    break
  fi
  if ! kill -0 "$VLLM_PID" 2>/dev/null; then
    echo "vLLM CRASHED:"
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

echo "Starting serve_duplex.py on :8080..."
nohup python3 -u "$REPO_DIR/scripts/serve_duplex.py" \
  --host 127.0.0.1 --port 8080 \
  --brain-url "$BRAIN_URL" \
  --brain-model "$BRAIN_MODEL" \
  --mouth-url http://127.0.0.1:8002 \
  --mouth-model "$MOUTH_REPO" \
  --voice ruckus \
  "${TURN_ARGS[@]}" \
  > /workspace/serve_duplex.log 2>&1 < /dev/null &

for i in $(seq 1 60); do
  if curl -sf http://127.0.0.1:8080/health; then
    echo ""
    echo "BLACKWELL_DUPLEX_READY"
    nvidia-smi --query-gpu=name,memory.used,memory.total --format=csv,noheader
    exit 0
  fi
  sleep 2
done

echo "serve_duplex FAILED:"
tail -n 50 /workspace/serve_duplex.log
exit 1
