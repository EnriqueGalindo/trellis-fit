#!/usr/bin/env python3
"""Pre-freeze check: do llama.cpp's token ids for a GGUF match the windows the bf16 reference stored?

  prefreeze_token_check.py <llama-tokenize binary> <model.gguf> [--out study/results/prefreeze_token_check.json]

Tokenizes eval/wiki.test.raw and eval/chat.test.raw with `llama-tokenize --ids` and compares the ids with
eval/refs/<name>/windows.json over each window's scored half (positions 1,024 to 2,047), which is the comparison
eval/worker_llama.py makes before it computes a KL. No model is evaluated and no KL is computed.

Each text is tokenized three ways:

  as_llama_perplexity  --no-parse-special --no-escape. This is what ggml-org llama.cpp's llama-perplexity does:
                       it tokenizes with parse_special=false and sets params.escape=false (perplexity.cpp).
  escapes_processed    --no-parse-special only. Backslash sequences in the text (a literal "\n" or "\t", as in
                       code and LaTeX) become real newlines and tabs. ik_llama.cpp's llama-perplexity behaves this
                       way: its escape default is true and its perplexity.cpp does not turn it off.
  tokenize_default     llama-tokenize with no flags: escapes processed and special tokens parsed.

Exit status 1 if the as_llama_perplexity mode does not match on either text.
"""
import argparse
import ast
import json
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
EVAL = ROOT / "eval"
N_CTX = 2048
MAN = json.loads((ROOT / "study" / "a_manifest.json").read_text())
TEXTS = {
    "wiki": (EVAL / "wiki.test.raw", MAN["reference"]["wiki"]),
    "chat": (EVAL / "chat.test.raw", MAN["reference"]["chat"]),
}


MODES = {
    "as_llama_perplexity": ["--no-parse-special", "--no-escape"],
    "escapes_processed": ["--no-parse-special"],
    "tokenize_default": [],
}


def tokenize(binary: str, gguf: str, text: Path, flags: list[str]) -> list[int]:
    cmd = [binary, "-m", gguf, "-f", str(text), "--ids", "--log-disable", *flags]
    p = subprocess.run(cmd, capture_output=True, text=True)
    if p.returncode != 0:
        raise SystemExit(f"llama-tokenize exited {p.returncode}: {p.stderr[-2000:]}")
    line = next(ln for ln in reversed(p.stdout.strip().splitlines()) if ln.startswith("["))
    return list(ast.literal_eval(line))


def compare(ids: list[int], wins: list[list[int]]) -> dict:
    first = N_CTX // 2
    res = {"gguf_tokens": len(ids), "windows": len(wins), "positions_compared": 0, "match": True}
    if len(ids) < N_CTX * len(wins):
        res.update(match=False, error=f"only {len(ids)} tokens, need {N_CTX * len(wins)}")
        return res
    for i, ref in enumerate(wins):
        got = ids[i * N_CTX:(i + 1) * N_CTX]
        for j in range(first, N_CTX):
            res["positions_compared"] += 1
            if got[j] != ref[j] and res["match"]:
                res["match"] = False
                res["first_difference"] = {
                    "window": i, "position": j, "gguf_id": got[j], "reference_id": ref[j],
                    "gguf_ids_around": got[max(first, j - 8):j + 8],
                    "reference_ids_around": ref[max(first, j - 8):j + 8],
                }
    res["windows_differing"] = [i for i, ref in enumerate(wins)
                                if ids[i * N_CTX + first:(i + 1) * N_CTX] != ref[first:]]
    # Is the difference only a shift (for example a BOS the reference does not have)?
    if not res["match"]:
        for shift in (-1, 1):
            ok = all(ids[i * N_CTX + shift + first:(i + 1) * N_CTX + shift] == w[first:] for i, w in enumerate(wins)
                     if i * N_CTX + shift >= 0)
            if ok:
                res["matches_with_shift"] = shift
    return res


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("tokenize_binary")
    ap.add_argument("gguf")
    ap.add_argument("--out", type=Path, default=Path(__file__).with_suffix(".json"))
    a = ap.parse_args()
    out = {"gguf": Path(a.gguf).name, "binary": Path(a.tokenize_binary).name, "n_ctx": N_CTX, "texts": {}}
    ok = True
    for name, (text, ref) in TEXTS.items():
        wins = json.loads((EVAL / "refs" / ref / "windows.json").read_text())
        out["texts"][name] = {"text": text.name, "reference": ref}
        for mode, flags in MODES.items():
            r = compare(tokenize(a.tokenize_binary, a.gguf, text, flags), wins)
            out["texts"][name][mode] = r
            print(f"{name:<5} {mode:<20} {'MATCH' if r['match'] else 'DIFFERENT'}  "
                  f"({r['positions_compared']:,} positions in {r['windows']} windows, {r['gguf_tokens']:,} GGUF tokens)")
            if not r["match"]:
                print("   ", json.dumps({k: v for k, v in r.items() if k in ("first_difference", "matches_with_shift", "error")}))
            if mode == "as_llama_perplexity":
                ok = ok and r["match"]
    a.out.write_text(json.dumps(out, indent=1) + "\n")
    print("->", a.out)
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
