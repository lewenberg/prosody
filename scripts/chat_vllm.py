#!/usr/bin/env python3
"""Minimal zero-dependency streaming CLI chat for local vLLM (ChatML /v1/completions)."""

from __future__ import annotations

import argparse
import json
import sys
import urllib.request


def format_chatml(messages: list[dict[str, str]]) -> str:
    parts = [f"<|im_start|>{m['role']}\n{m['content']}<|im_end|>\n" for m in messages]
    parts.append("<|im_start|>assistant\n<think>\n\n</think>\n\n")
    return "".join(parts)


def stream_reply(url: str, model: str, messages: list[dict[str, str]], temperature: float, max_tokens: int) -> str:
    payload = {
        "model": model,
        "prompt": format_chatml(messages),
        "temperature": temperature,
        "max_tokens": max_tokens,
        "stop": ["<|im_end|>", "<|endoftext|>"],
        "stream": True,
    }
    req = urllib.request.Request(
        f"{url.rstrip('/')}/completions",
        data=json.dumps(payload).encode("utf-8"),
        headers={"Content-Type": "application/json"},
    )
    chunks: list[str] = []
    with urllib.request.urlopen(req, timeout=120) as resp:
        for raw in resp:
            line = raw.decode("utf-8", errors="ignore").strip()
            if not line.startswith("data: "):
                continue
            body = line[6:].strip()
            if body == "[DONE]":
                break
            obj = json.loads(body)
            tok = obj.get("choices", [{}])[0].get("text", "")
            if tok:
                sys.stdout.write(tok)
                sys.stdout.flush()
                chunks.append(tok)
    sys.stdout.write("\n")
    sys.stdout.flush()
    return "".join(chunks).strip()


def main() -> None:
    ap = argparse.ArgumentParser(description="Interactive streaming chat against local vLLM.")
    ap.add_argument("--url", default="http://127.0.0.1:8001/v1")
    ap.add_argument("--model", default="huihui-ai/Huihui-Qwen4-35B-A3B-abliterated")
    ap.add_argument("--system", default="You are a helpful assistant.")
    ap.add_argument("--temperature", type=float, default=0.7)
    ap.add_argument("--max-tokens", type=int, default=512)
    args = ap.parse_args()

    messages: list[dict[str, str]] = [{"role": "system", "content": args.system}]
    print(f"Connected to {args.url} ({args.model})")
    print("Commands: /clear (reset history), /sys <prompt> (change system prompt), Ctrl-D to quit.\n")

    while True:
        try:
            user = input("You> ").strip()
        except (EOFError, KeyboardInterrupt):
            print()
            break
        if not user:
            continue
        if user == "/clear":
            messages = [messages[0]]
            print("(history cleared)\n")
            continue
        if user.startswith("/sys "):
            messages = [{"role": "system", "content": user[5:].strip()}]
            print("(system prompt updated & history cleared)\n")
            continue
        messages.append({"role": "user", "content": user})
        sys.stdout.write("Model> ")
        sys.stdout.flush()
        try:
            reply = stream_reply(args.url, args.model, messages, args.temperature, args.max_tokens)
            messages.append({"role": "assistant", "content": reply})
        except Exception as exc:
            print(f"\n[error] {exc}\n")
            messages.pop()


if __name__ == "__main__":
    main()
