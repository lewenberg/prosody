#!/usr/bin/env python3
"""Run Canopy Labs Orpheus-3B (or a fine-tuned checkpoint) locally on MPS/CUDA."""

from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from prosody.snac_codec import (
    BASE_OFFSET,
    EOS_ID,
    SOS_ID,
    SNACCodec,
    build_inference_prompt,
    save_wav_24k,
)


def main() -> None:
    parser = argparse.ArgumentParser(description="Synthesize speech with Orpheus-3B (full BF16).")
    parser.add_argument("--model-dir", default=str(ROOT / "model"))
    parser.add_argument("--voice", default="tara", help="tara, leah, jess, leo, dan, mia, zac, zoe, or ruckus")
    parser.add_argument("--text", required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument("--temperature", type=float, default=0.7)
    parser.add_argument("--top-p", type=float, default=0.95)
    parser.add_argument("--repetition-penalty", type=float, default=1.1)
    parser.add_argument("--max-new-tokens", type=int, default=1500)
    args = parser.parse_args()

    device = "cuda" if torch.cuda.is_available() else ("mps" if torch.backends.mps.is_available() else "cpu")
    t0 = time.time()
    print(f"Loading Orpheus-3B from {args.model_dir} on {device} (bf16)...", flush=True)
    tokenizer = AutoTokenizer.from_pretrained(args.model_dir)
    model = AutoModelForCausalLM.from_pretrained(args.model_dir, dtype=torch.bfloat16).to(device).eval()

    snac = SNACCodec(device="cuda" if device == "cuda" else "cpu")

    prompt_ids = build_inference_prompt(tokenizer, args.voice, args.text)
    print(f"Prompt ({len(prompt_ids)} tokens): {args.voice}: {args.text}", flush=True)

    input_ids = torch.tensor([prompt_ids], dtype=torch.long, device=device)
    t_gen = time.time()
    with torch.inference_mode():
        outputs = model.generate(
            input_ids,
            max_new_tokens=args.max_new_tokens,
            eos_token_id=EOS_ID,
            do_sample=True,
            top_p=args.top_p,
            temperature=args.temperature,
            repetition_penalty=args.repetition_penalty,
        )
    gen_ids = outputs[0][len(prompt_ids) :].tolist()
    if SOS_ID in gen_ids:
        gen_ids = gen_ids[gen_ids.index(SOS_ID) + 1 :]
    if EOS_ID in gen_ids:
        gen_ids = gen_ids[: gen_ids.index(EOS_ID)]
    speech_tokens = [tok for tok in gen_ids if tok >= BASE_OFFSET]
    print(f"Generated {len(gen_ids)} tokens ({len(speech_tokens)} SNAC tokens) in {time.time() - t_gen:.1f}s", flush=True)

    audio = snac.decode(speech_tokens)
    save_wav_24k(args.output, audio)
    print(f"Wrote {args.output} ({len(audio) / 24000:.2f}s) | total {time.time() - t0:.1f}s", flush=True)


if __name__ == "__main__":
    main()
