# Prosody Model Architecture

`prosody` is a **decoupled 4-stage full-duplex pipeline** orchestrated by `scripts/serve_duplex.py`. Rather than a single shared multimodal residual stream, each major sub-model runs its own residual stream and passes discrete text, turn-state logits, or codec tokens to the next stage.

```text
Mic 24 kHz ─┬─► Zipformer (CPU) + Whisper-large-v3-turbo (GPU) ──► text ──► Brain LLM (:8001)
            │                                                                      │ text
            └─► Whisper-small Enc + DuplexTurnHead (12.5 Hz) ──► 4-way gate ◄──────┘
                                                                   │
                                              Orpheus-3B (:8002) ◄─┘
                                                     │ 7 SNAC tokens / 85.3 ms
                                               SNAC-24kHz Decoder ──► 24 kHz PCM
```

---

## Major Sub-Models & Residual Streams

### 1. Ears (ASR)
- **Streaming Zipformer** (`prosody/streaming_asr.py`, `sherpa-onnx` int8 RNN-T on CPU): always-listening 16 kHz stream (80-dim fbank → encoder + decoder + joiner) for live partials and endpoint detection.
- **Whisper large-v3-turbo** (`prosody/whisper_turn_head.py`, `openai/whisper-large-v3-turbo`, GPU BF16): final utterance transcription on turn end using a standard pre-norm encoder–decoder transformer.

### 2. Turn Controller (12.5 Hz / 80 ms)
- **Backbone & Adapter** (`prosody/whisper_turn_head.py`):
  - Frozen `openai/whisper-small` encoder (`d = 768`, 50 Hz) → `AudioAdapter` (2× causal stride-2 `Conv1d` + GELU → 12.5 Hz, `d = 768`).
  - Concatenated with 4-dim aux features (`mic/spk RMS`, etc., total `772`) → linear projection + `LayerNorm` + sinusoidal positional encoding.
- **Residual Stream (`DuplexTurnHead`)**:
  - `d_model = 384`, **4 pre-norm causal transformer layers** (`6` heads, `ff_dim = 1024`, GELU):
    ```text
    x ← x + CausalMHA(LN(x))
    x ← x + FFN(LN(x))
    ```
  - Final `LayerNorm` → linear head → 4-way logits (`LISTEN`, `SPEAK`, `YIELD`, `BACKCHANNEL`).
- **Alternate Variant** (`prosody/turn_head.py`): `ConformerTurnHead` replaces Whisper-small with Canary-Qwen's FastConformer (`d = 1024`) + 2 RMS scalars, feeding the same 4-layer `d_model = 384` pre-norm causal transformer residual stream (`ff_dim = 1536`).

### 3. Brain (Dialogue LLM, `:8001` vLLM)
- Local unfiltered decoder-only LLM (`munekazu/Huihui-Qwen3.8-27B-abliterated-FP8` on Blackwell, or `Huihui-Qwen4-35B-A3B-abliterated` MoE / `Meta-Llama-3.1-8B-Instruct-abliterated`).
- **Residual Stream**: standard pre-norm decoder stack:
  ```text
  x ← x + CausalGQA(RMSNorm(x))      # RoPE + Grouped-Query Attention
  x ← x + SwiGLU_or_MoE(RMSNorm(x))
  ```
- Streams text tokens out (`max_tokens = 65`) directly into the Mouth when the turn controller grants the floor.

### 4. Mouth (Orpheus-3B + SNAC-24kHz, `:8002` vLLM + CUDA)
- **Orpheus-3B (`lewenberg/orpheus-3b-ruckus-v2`, `prosody/streaming_orpheus.py`)**:
  - Llama-3.2-3B backbone (BF16).
  - **Residual Stream**: 28-layer pre-norm Llama-3 decoder (`d_model = 3072`, 24 Q-heads / 8 KV-heads GQA, RoPE, SwiGLU FFN `8192`).
  - Prompt text tokens (`ruckus: <text>`) and generated audio tokens share this single residual stream; it autoregressively emits **7 interleaved SNAC audio tokens per 85.33 ms frame** (`BASE_OFFSET = 128266`, 7 × 4096 codebook slices).
- **SNAC-24kHz Decoder (`prosody/snac_codec.py`)**:
  - Deinterleaves the 7 tokens into 3 multi-scale RVQ codebooks (`12 / 24 / 48 Hz`), sums their upsampled embeddings, and passes them through a **convolutional residual upsampler** (transposed convolutions + dilated residual conv blocks + Snake activations) → 24 kHz float32 PCM, streamed with held-tail overlap-add cosine crossfade.
