#!/usr/bin/env python3
"""Test A's second text: chat transcripts written by the bf16 reference model itself (review R2 M4).

  make_chat_text.py <bf16_model_dir> [--out eval/chat.test.raw] [--max-tokens 1024]

Answers every prompt in study/chat_prompts.json with mlx-lm, greedy, thinking left on as shipped. Each exchange is
written with plain-text markers ("### User", "### Assistant", "Reasoning:", "Answer:"), not the chat template's
special tokens, so llama.cpp-family engines tokenize the text the same way as the others; the script refuses to
write a text that still contains any special or added token string. The transcripts are concatenated. Run once, on the M5 Max, before `run_a.py ref`; commit the output so every row is
scored on the same text. The SHA-256 is printed; the evaluation also checks the token hash against the reference.
"""
import argparse
import hashlib
import json
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("model")
    ap.add_argument("--out", type=Path, default=HERE.parent / "eval" / "chat.test.raw")
    ap.add_argument("--max-tokens", type=int, default=1024)
    a = ap.parse_args()
    from mlx_lm import load, generate
    from mlx_lm.sample_utils import make_sampler

    model, tok = load(a.model)
    hf = getattr(tok, "_tokenizer", tok)
    added = [t for t in hf.get_added_vocab()]  # special and added tokens: <|im_start|>, <think>, ...
    prompts = json.loads((HERE / "chat_prompts.json").read_text())["prompts"]
    parts = []
    for i, p in enumerate(prompts):
        msgs = [{"role": "user", "content": p}]
        prompt = tok.apply_chat_template(msgs, add_generation_prompt=True, tokenize=False)
        reply = generate(model, tok, prompt=prompt, max_tokens=a.max_tokens, sampler=make_sampler(temp=0.0))
        # Plain-text markers instead of the template's special tokens: llama-perplexity tokenizes without parsing
        # special tokens (common_tokenize, parse_special=false), so a text containing them cannot be scored the
        # same way in every engine (round-two review, R1 N1 / R2 item 1).
        body = reply.replace("<think>", "Reasoning:\n").replace("</think>", "\n\nAnswer:\n")
        parts.append(f"### User\n{p}\n\n### Assistant\n{body.strip()}\n")
        print(f"{i + 1}/{len(prompts)}: {len(tok.encode(reply))} tokens", flush=True)
    text = "\n".join(parts)
    leftover = [t for t in added if t in text]
    if leftover:
        raise SystemExit(f"special or added token strings left in the text: {leftover[:10]}")
    a.out.write_text(text, encoding="utf-8")
    n = len(tok.encode(text))
    print(f"{len(text):,} characters, {n:,} tokens -> {a.out}")
    print("sha256", hashlib.sha256(text.encode()).hexdigest())
    if n < 8 * 2048 + 1:
        print("warning: fewer tokens than 8 windows of 2,048; raise --max-tokens", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
