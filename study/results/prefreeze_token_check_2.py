#!/usr/bin/env python3
"""Pre-freeze check, second pass: do an engine's token ids for a GGUF match the windows the bf16 reference stored?

  prefreeze_token_check_2.py --case LABEL TOKENIZE_BINARY MODEL.gguf "FLAGS" [--case ...] [--out FILE.json]
                             [--chat-text FILE --chat-ref NAME]   a chat text and reference other than the manifest's

An updated copy of prefreeze_token_check.py: any number of engines, each with its own llama-tokenize binary, GGUF
and flags, and as many chat windows as the reference holds (12 in the second pass). For each case it tokenizes
eval/wiki.test.raw and eval/chat.test.raw with `llama-tokenize -m MODEL -f TEXT --ids --log-disable FLAGS` and
compares the ids with eval/refs/<name>/windows.json over each window's scored half (positions 1,024 to 2,047),
which is the comparison eval/worker_llama.py makes before it computes a KL. No model is evaluated and no KL is
computed.

FLAGS must make llama-tokenize read the text the way that engine's llama-perplexity will under study/run_a.py:
no special-token parsing (llama-perplexity tokenizes with parse_special=false) and no escape processing (run_a.py
passes --no-escape to every llama.cpp-family perplexity run).

  mainline llama.cpp, NariQ fork   "--no-parse-special --no-escape"
  ik_llama.cpp                     "--no-parse-special"   (its llama-tokenize has its own argument parser, never
                                                           processes escapes and has no --no-escape flag)

Exit status 1 if any case differs on either text.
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


def tokenize(binary: str, gguf: str, text: Path, flags: list[str]) -> list[int]:
    cmd = [binary, "-m", gguf, "-f", str(text), "--ids", "--log-disable", *flags]
    p = subprocess.run(cmd, capture_output=True, text=True)
    if p.returncode != 0:
        raise SystemExit(f"{binary} exited {p.returncode}: {(p.stderr or p.stdout)[-2000:]}")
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
    return res


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--case", nargs=4, action="append", required=True,
                    metavar=("LABEL", "TOKENIZE_BINARY", "GGUF", "FLAGS"))
    ap.add_argument("--out", type=Path, default=Path(__file__).with_suffix(".json"))
    ap.add_argument("--chat-text", type=Path, help="chat text to check instead of eval/chat.test.raw")
    ap.add_argument("--chat-ref", help="reference under eval/refs for --chat-text")
    a = ap.parse_args()
    if a.chat_text or a.chat_ref:
        if not (a.chat_text and a.chat_ref):
            raise SystemExit("--chat-text and --chat-ref go together")
        TEXTS["chat"] = (a.chat_text.resolve(), a.chat_ref)
    out, ok = {"n_ctx": N_CTX, "manifest_chat_text_windows": MAN["chat_text_windows"], "cases": {}}, True
    for label, binary, gguf, flags in a.case:
        case = {"gguf": Path(gguf).name, "binary": Path(binary).name, "flags": flags, "texts": {}}
        for name, (text, ref) in TEXTS.items():
            wins = json.loads((EVAL / "refs" / ref / "windows.json").read_text())
            r = compare(tokenize(binary, gguf, text, flags.split()), wins)
            case["texts"][name] = dict(r, text=text.name, reference=ref)
            ok = ok and r["match"]
            print(f"{label:<22} {name:<5} {'MATCH' if r['match'] else 'DIFFERENT'}  "
                  f"({r['positions_compared']:,} positions in {r['windows']} windows, {r['gguf_tokens']:,} GGUF tokens)")
            if not r["match"]:
                print("   ", json.dumps({k: v for k, v in r.items() if k in ("first_difference", "error")}))
        out["cases"][label] = case
    a.out.write_text(json.dumps(out, indent=1) + "\n")
    print("->", a.out)
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
