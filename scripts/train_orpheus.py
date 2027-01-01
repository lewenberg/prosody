#!/usr/bin/env python3
"""Full BF16 fine-tune of canopylabs/orpheus-3b-0.1-ft on single-speaker SNAC data.

Designed for 1-2 hours of expressive character audio on 1x L40S/A100/H100/RTX PRO 6000:
  - Conservative LR (1.5e-5, cosine schedule, 5% warmup) to prevent overfitting
  - Loss masked (-100) on text prompt tokens before SOS_ID
  - Saves every epoch (epoch_1 .. epoch_N) + evaluates val loss each epoch
  - Optional auto-upload of checkpoints to Hugging Face Hub
"""

from __future__ import annotations

import argparse
import json
import math
import sys
import time
from pathlib import Path

import torch
from torch.utils.data import DataLoader, Dataset
from transformers import AutoModelForCausalLM, AutoTokenizer, get_cosine_schedule_with_warmup

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from prosody.snac_codec import BASE_OFFSET, EOS_ID, SOS_ID, SNACCodec, build_inference_prompt, save_wav_24k


class OrpheusSNACDataset(Dataset):
    def __init__(self, jsonl_path: Path, max_seq_len: int = 3072):
        self.rows: list[dict] = []
        for line in jsonl_path.read_text(encoding="utf-8").splitlines():
            line = line.strip()
            if not line:
                continue
            row = json.loads(line)
            if len(row["input_ids"]) <= max_seq_len:
                self.rows.append(row)

    def __len__(self) -> int:
        return len(self.rows)

    def __getitem__(self, idx: int) -> dict:
        row = self.rows[idx]
        return {"input_ids": row["input_ids"], "labels": row["labels"]}


def make_collate_fn(pad_token_id: int):
    def collate(batch: list[dict]) -> dict[str, torch.Tensor]:
        max_len = max(len(x["input_ids"]) for x in batch)
        input_ids = torch.full((len(batch), max_len), pad_token_id, dtype=torch.long)
        attention_mask = torch.zeros((len(batch), max_len), dtype=torch.long)
        labels = torch.full((len(batch), max_len), -100, dtype=torch.long)
        for i, item in enumerate(batch):
            n = len(item["input_ids"])
            input_ids[i, :n] = torch.tensor(item["input_ids"], dtype=torch.long)
            attention_mask[i, :n] = 1
            labels[i, :n] = torch.tensor(item["labels"], dtype=torch.long)
        return {"input_ids": input_ids, "attention_mask": attention_mask, "labels": labels}

    return collate


@torch.inference_mode()
def evaluate(model, loader: DataLoader, device: str) -> float:
    model.eval()
    total_loss, count = 0.0, 0
    for batch in loader:
        batch = {k: v.to(device) for k, v in batch.items()}
        out = model(**batch)
        total_loss += float(out.loss.item())
        count += 1
    model.train()
    return total_loss / max(1, count)


@torch.inference_mode()
def generate_sample(model, tokenizer, snac: SNACCodec, voice: str, text: str, out_wav: Path, device: str) -> float:
    """Synthesize a short eval sample on GPU so every epoch can be A/B listened immediately."""
    model.eval()
    model.config.use_cache = True
    prompt_ids = build_inference_prompt(tokenizer, voice, text)
    input_ids = torch.tensor([prompt_ids], dtype=torch.long, device=device)
    outputs = model.generate(
        input_ids,
        max_new_tokens=1200,
        eos_token_id=EOS_ID,
        do_sample=True,
        top_p=0.95,
        temperature=0.7,
        repetition_penalty=1.1,
    )
    gen_ids = outputs[0][len(prompt_ids):].tolist()
    if SOS_ID in gen_ids:
        gen_ids = gen_ids[gen_ids.index(SOS_ID) + 1:]
    if EOS_ID in gen_ids:
        gen_ids = gen_ids[:gen_ids.index(EOS_ID)]
    speech_tokens = [tok for tok in gen_ids if tok >= BASE_OFFSET]
    audio = snac.decode(speech_tokens)
    save_wav_24k(out_wav, audio)
    model.config.use_cache = False
    model.train()
    return len(audio) / 24_000.0


def main() -> None:
    parser = argparse.ArgumentParser(description="Full BF16 fine-tune of Orpheus-3B.")
    parser.add_argument("--base-model", default="canopylabs/orpheus-3b-0.1-pretrained")
    parser.add_argument("--train-jsonl", type=Path, required=True)
    parser.add_argument("--val-jsonl", type=Path, default=None)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--epochs", type=int, default=5)
    parser.add_argument("--lr", type=float, default=5e-5)
    parser.add_argument("--weight-decay", type=float, default=0.01)
    parser.add_argument("--warmup-ratio", type=float, default=0.05)
    parser.add_argument("--batch-size", type=int, default=1)
    parser.add_argument("--grad-accum", type=int, default=2)
    parser.add_argument("--max-seq-len", type=int, default=3072)
    parser.add_argument("--use-8bit-adam", action="store_true", help="Use bitsandbytes AdamW8bit to save VRAM")
    parser.add_argument("--use-paged-8bit-adam", action="store_true", help="Use bitsandbytes PagedAdamW8bit (fits 3B full BF16 on 16GB GPU)")
    parser.add_argument("--hf-repo", default=None, help="Optional HF repo to upload checkpoints to")
    parser.add_argument("--sample-voice", default="ruckus", help="Voice prefix for per-epoch eval audio sample")
    parser.add_argument(
        "--sample-text",
        default="Well now, hold on just a second there. You telling me this shiny new computer can run artificial intelligence all by itself? Lord have mercy.",
        help="Prompt text for per-epoch eval audio sample (empty to disable)",
    )
    args = parser.parse_args()

    device = "cuda" if torch.cuda.is_available() else "mps"
    args.output_dir.mkdir(parents=True, exist_ok=True)

    tokenizer = AutoTokenizer.from_pretrained(args.base_model)
    pad_id = tokenizer.pad_token_id if tokenizer.pad_token_id is not None else 128_263

    train_ds = OrpheusSNACDataset(args.train_jsonl, max_seq_len=args.max_seq_len)
    val_ds = OrpheusSNACDataset(args.val_jsonl, max_seq_len=args.max_seq_len) if args.val_jsonl else None
    print(f"Dataset: {len(train_ds)} train" + (f", {len(val_ds)} val" if val_ds else ""), flush=True)

    collate = make_collate_fn(pad_id)
    train_loader = DataLoader(train_ds, batch_size=args.batch_size, shuffle=True, collate_fn=collate, drop_last=False)
    val_loader = DataLoader(val_ds, batch_size=args.batch_size, shuffle=False, collate_fn=collate) if val_ds else None

    attn_impl = "flash_attention_2" if device == "cuda" else "sdpa"
    try:
        model = AutoModelForCausalLM.from_pretrained(
            args.base_model,
            dtype=torch.bfloat16,
            attn_implementation=attn_impl,
            use_kernels=False,
        )
    except Exception:
        try:
            model = AutoModelForCausalLM.from_pretrained(
                args.base_model, dtype=torch.bfloat16, attn_implementation="sdpa", use_kernels=False
            )
        except TypeError:
            model = AutoModelForCausalLM.from_pretrained(
                args.base_model, dtype=torch.bfloat16, attn_implementation="sdpa"
            )

    model.config.use_cache = False
    model.gradient_checkpointing_enable()
    model.to(device).train()

    if args.use_paged_8bit_adam:
        import bitsandbytes as bnb

        optimizer = bnb.optim.PagedAdamW8bit(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)
    elif args.use_8bit_adam:
        import bitsandbytes as bnb

        optimizer = bnb.optim.AdamW8bit(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)
    else:
        optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)

    steps_per_epoch = math.ceil(len(train_loader) / args.grad_accum)
    total_steps = steps_per_epoch * args.epochs
    warmup_steps = max(1, int(total_steps * args.warmup_ratio))
    scheduler = get_cosine_schedule_with_warmup(optimizer, warmup_steps, total_steps)

    print(
        f"Training full BF16 on {device} | epochs={args.epochs} | eff_bs={args.batch_size * args.grad_accum} "
        f"| total_steps={total_steps} | lr={args.lr}",
        flush=True,
    )

    snac_eval = SNACCodec(device="cuda" if device == "cuda" else "cpu") if args.sample_text else None

    global_step = 0
    t0 = time.time()
    for epoch in range(1, args.epochs + 1):
        optimizer.zero_grad(set_to_none=True)
        running_loss = 0.0
        running_micro = 0
        for step, batch in enumerate(train_loader, 1):
            batch = {k: v.to(device) for k, v in batch.items()}
            out = model(**batch)
            loss = out.loss / args.grad_accum
            loss.backward()
            running_loss += float(out.loss.item())
            running_micro += 1

            if step % args.grad_accum == 0 or step == len(train_loader):
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                optimizer.step()
                scheduler.step()
                optimizer.zero_grad(set_to_none=True)
                global_step += 1

                if global_step % 10 == 0 or global_step == total_steps:
                    avg_loss = running_loss / max(1, running_micro)
                    lr_now = scheduler.get_last_lr()[0]
                    print(
                        f"epoch {epoch}/{args.epochs} | step {global_step}/{total_steps} | "
                        f"loss={avg_loss:.4f} | lr={lr_now:.2e} | elapsed={time.time() - t0:.0f}s",
                        flush=True,
                    )
                    running_loss = 0.0
                    running_micro = 0

        val_msg = ""
        if val_loader:
            val_loss = evaluate(model, val_loader, device)
            val_msg = f" | val_loss={val_loss:.4f}"

        ckpt_dir = args.output_dir / f"epoch_{epoch}"
        model.save_pretrained(ckpt_dir, max_shard_size="10GB")
        tokenizer.save_pretrained(ckpt_dir)
        print(f"Saved {ckpt_dir}{val_msg}", flush=True)

        sample_wav = None
        if snac_eval is not None:
            sample_wav = args.output_dir / "samples" / f"epoch_{epoch}.wav"
            try:
                sec = generate_sample(model, tokenizer, snac_eval, args.sample_voice, args.sample_text, sample_wav, device)
                print(f"Generated sample {sample_wav} ({sec:.2f}s)", flush=True)
            except Exception as exc:
                print(f"Sample generation failed on epoch {epoch}: {exc}", flush=True)
                sample_wav = None

        if args.hf_repo:
            from huggingface_hub import HfApi

            api = HfApi()
            api.create_repo(args.hf_repo, repo_type="model", private=False, exist_ok=True)
            api.upload_folder(
                folder_path=str(ckpt_dir),
                repo_id=args.hf_repo,
                path_in_repo=f"epoch_{epoch}",
                repo_type="model",
                delete_patterns="*",
            )
            if sample_wav is not None and sample_wav.is_file():
                api.upload_file(
                    path_or_fileobj=str(sample_wav),
                    path_in_repo=f"samples/epoch_{epoch}.wav",
                    repo_id=args.hf_repo,
                    repo_type="model",
                )
            print(f"Uploaded epoch_{epoch} (+ sample) -> hf://{args.hf_repo}/epoch_{epoch}", flush=True)


if __name__ == "__main__":
    main()
