#!/usr/bin/env python3
"""Test A's second text: chat transcripts written by the bf16 reference model itself (review R2 M4).

  make_chat_text.py <bf16_model_dir> [--out eval/chat.test.raw] [--max-tokens 800] [--windows 12]

Answers every prompt in study/chat_prompts.json with mlx-lm, thinking left on as shipped, sampled with the model's
recommended settings (temperature 0.6, top-p 0.95, top-k 20) and a fixed seed per prompt, up to 800 tokens. Each exchange is
written with plain-text markers ("### User", "### Assistant", "Reasoning:", "Answer:"), not the chat template's
special tokens, so llama.cpp-family engines tokenize the text the same way as the others; the script refuses to
write a text that still contains any special or added token string, or one too short for the scored windows (that
one goes to <out>.too-short and the committed text is left alone). The transcripts are concatenated. Run once, on
the M5 Max, before `run_a.py ref`; commit the output so every row is scored on the same text. The SHA-256 is
printed; the evaluation also checks the token hash against the reference.

With a fixed seed per prompt the text is reproducible: a reply is the same token for token up to the limit, so a
higher --max-tokens only extends the replies that reached it (pre-freeze checks, second pass).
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
    ap.add_argument("--max-tokens", type=int, default=800)
    ap.add_argument("--windows", type=int, default=12)
    a = ap.parse_args()
    import mlx.core as mx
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
        # Sampled with the model's recommended thinking-mode settings and a fixed seed per prompt, not greedy: greedy
        # text was 91% top-1 for the reference (perplexity 1.46), so its KL rested on a few uncertain positions
        # (pre-freeze checks, item 7). 800 tokens per reply: 640 gave 22,043 tokens, too few for 12 windows (second
        # pass); 800 gives 25,499, and the 12 windows cover 38 of the 40 exchanges.
        mx.random.seed(20261201 + i)
        reply = generate(model, tok, prompt=prompt, max_tokens=a.max_tokens,
                         sampler=make_sampler(temp=0.6, top_p=0.95, top_k=20))
        # Plain-text markers instead of the template's special tokens: llama-perplexity tokenizes without parsing
        # special tokens (common_tokenize, parse_special=false), so a text containing them cannot be scored the
        # same way in every engine (round-two review, R1 N1 / R2 item 1).
        body = reply.replace("<think>", "Reasoning:\n").replace("</think>", "\n\nAnswer:\n")
        if not body.lstrip().startswith("Reasoning:"):  # the template opens <think> itself, so the reply lacks it
            body = "Reasoning:\n" + body.lstrip()
        parts.append(f"### User\n{p}\n\n### Assistant\n{body.strip()}\n")
        print(f"{i + 1}/{len(prompts)}: {len(tok.encode(reply))} tokens", flush=True)
    text = "\n".join(parts)
    leftover = [t for t in added if t in text]
    if leftover:
        raise SystemExit(f"special or added token strings left in the text: {leftover[:10]}")
    n = len(tok.encode(text))
    if n < a.windows * 2048 + 1:  # checked before writing, so a short text never replaces the committed one
        short = a.out.with_name(a.out.name + ".too-short")
        short.write_text(text, encoding="utf-8")
        print(f"{n:,} tokens: {a.windows} windows of 2,048 need {a.windows * 2048 + 1:,}; raise --max-tokens. "
              f"Written to {short}, not to {a.out}", file=sys.stderr)
        return 1
    a.out.write_text(text, encoding="utf-8")
    print(f"{len(text):,} characters, {n:,} tokens -> {a.out}")
    print("sha256", hashlib.sha256(text.encode()).hexdigest())
    cover = sum(1 for k in range(len(parts)) if len(tok.encode("\n".join(parts[:k + 1]))) <= a.windows * 2048)
    print(f"the {a.windows} scored windows cover {cover} of {len(parts)} exchanges fully")
    return 0


if __name__ == "__main__":
    sys.exit(main())
