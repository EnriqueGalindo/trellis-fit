#!/usr/bin/env python3
"""Turn a llama-perplexity logits dump into a KL reference the study's workers read (test F's reference).

  logits_to_ref.py LOGITS_FILE NAME [--model DESCRIPTION]

Writes eval/refs/NAME/<i:02d>.npy (float16 log-probabilities of the scored positions, the layout worker_mlx.py's
--save-ref writes), meta.json (tokens_sha, ppl, top1_acc) and windows.json. Make the dump on a machine that holds
the reference model, with the same text, context and chunk count as the study:

  llama-perplexity -m <Q8_0.gguf> -f eval/wiki.test.raw -c 2048 --chunks 16 --save-all-logits wiki.logits
  EVAL_TEXT=eval/chat.test.raw: same with -f eval/chat.test.raw --chunks 12 (add --no-escape if the build processes escapes)

Every row scored against this reference must tokenize the text to the same windows; the workers check tokens_sha
and refuse a mismatch. The reference is Q8_0, not bf16 (the bf16 397B is about 800 GB), and is labelled as such.
"""
import argparse
import json
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "eval"))
import evallib as E  # noqa: E402
from worker_llama import read_logits_file  # noqa: E402


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("logits", type=Path)
    ap.add_argument("name")
    ap.add_argument("--model", default="")
    a = ap.parse_args()
    n_ctx, n_vocab, n_chunk, tokens, chunks = read_logits_file(a.logits)
    if n_ctx != E.N_CTX:
        raise SystemExit(f"context {n_ctx}, the study uses {E.N_CTX}")
    out = E.REF_DIR / a.name
    out.mkdir(parents=True, exist_ok=True)
    first, last = E.scored_range()
    nll, n, top1 = 0.0, 0, 0
    wins = tokens.tolist()
    for i, lp in chunks:
        tgt = tokens[i, first + 1:last + 1]
        nll -= float(lp[np.arange(len(tgt)), tgt].sum())
        top1 += int((lp.argmax(-1) == tgt).sum())
        n += len(tgt)
        np.save(out / f"{i:02d}.npy", lp.astype(np.float16))
        print(f"window {i + 1}/{n_chunk}", file=sys.stderr)
    meta = {"tokens_sha": E.tokens_sha(wins), "model": a.model or str(a.logits), "ppl": float(np.exp(nll / n)),
            "top1_acc": top1 / n, "vocab": n_vocab, "source": "llama-perplexity --save-all-logits"}
    (out / "meta.json").write_text(json.dumps(meta))
    (out / "windows.json").write_text(json.dumps(wins))
    print(json.dumps(meta))
    return 0


if __name__ == "__main__":
    sys.exit(main())
