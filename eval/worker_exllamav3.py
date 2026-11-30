"""PPL and KL of an EXL3 checkpoint in exllamav3 (CUDA), on the token windows the Mac workers use.

  python worker_exllamav3.py <load|ppl> <model_dir> [--ref NAME] [--save-ref NAME]

The study's cross-check: the same EXL3 file scored in exllamav3 on a rented NVIDIA GPU and in
MLXL3 on the Mac, against the same bf16 reference, must give the same quality numbers
(study/crosscheck_runbook.md). Everything that decides the numbers is shared with
worker_mlxl3.py and worker_mlx.py:

* Tokens: evallib.wiki_tokens on the checkpoint's own Hugging Face tokenizer, loaded the way
  mlx_lm.load_tokenizer loads it (AutoTokenizer.from_pretrained(<model_dir>)), and wrapped so
  evallib sees the same object layout as mlx-lm's TokenizerWrapper (`._tokenizer` is the
  transformers tokenizer). Same BOS rule, windows, scored positions and tokens_sha.
* Scoring: positions [N_CTX/2, N_CTX-1) of each window, log-softmax in float32 over the full
  vocabulary (config vocab_size, the width of the bf16 reference; padded head columns that
  exllamav3 may add are cropped), KL(ref || model) = sum exp(ref) * (ref - lp) per token, top-1
  agreement = argmax(ref) == argmax(lp). The arithmetic is worker_mlxl3.py's numpy code,
  done in row chunks so a 248k vocabulary never needs more than ~0.5 GB of host memory.
* Results: sections `load`, `ppl`, `kld` (`ppl_<tag>`, `kld_<tag>` with EVAL_TEXT_TAG) in
  results/raw/<model_dir name>__exllamav3.json via evallib.save_section.

exllamav3 usage follows its own eval/ppl.py (written against exllamav3 v1.6.7, commit 8c593e4):
model_init.add_args / model_init.init(override_dynamic_seq_len=2048, max_output_size=2048,
max_output_factor=5) without a cache, then Model.forward(ids, {"attn_mode": "flash_attn_nc"}).
"last_tokens_only" (Model.run_section) asks the head for the scored half only, halving the
logits (1024 x 248k fp16 = 0.5 GB instead of 1 GB).

Environment:
  EXL3_ARGS         extra model_init arguments, e.g. "-gs 22" or "-nw" (default none)
  EXL3_FULL_LOGITS  1 = take logits for all 2,048 positions instead of the last half
  EXL3_SCORE_ROWS   rows per scoring chunk (default 128)
  EXL3_COMMIT       exllamav3 git commit, recorded with the results if set
"""

from __future__ import annotations

import argparse
import json
import os
import shlex
import sys
import time
from pathlib import Path

import numpy as np

import evallib as E

RUNTIME = "exllamav3"
SCORE_ROWS = int(os.environ.get("EXL3_SCORE_ROWS", "128"))


# ------------------------------------------------------------------ tokenizer
class HFTokenizer:
    """The attribute layout of mlx-lm's TokenizerWrapper that evallib.wiki_tokens relies on.

    wiki_tokens reads `getattr(tok, "_tokenizer", tok)`. A bare transformers fast tokenizer
    also has a `_tokenizer` attribute (its Rust backend, whose encode returns an Encoding),
    so it must not be passed directly."""

    def __init__(self, hf):
        self._tokenizer = hf

    def encode(self, text: str) -> list[int]:
        return list(self._tokenizer.encode(text))  # add_special_tokens=True, as TokenizerWrapper

    def decode(self, ids: list[int]) -> str:
        return self._tokenizer.decode(ids)


def tokenizer(model_dir: str) -> HFTokenizer:
    from transformers import AutoTokenizer

    return HFTokenizer(AutoTokenizer.from_pretrained(Path(model_dir)))


# ------------------------------------------------------------------ model
def scored_slice(n_rows: int, n_ctx: int, first: int, last: int, width: int, vocab: int) -> tuple[int, int]:
    """Rows [a, b) of a logits block that hold positions [first, last) of the window.

    The block holds the last n_rows positions of an n_ctx-token window (all of them, or the
    tail asked for with last_tokens_only)."""
    off = n_ctx - n_rows
    if not 0 <= off <= first:
        raise RuntimeError(f"model returned {n_rows} logit rows for a {n_ctx}-token window; need positions {first}..")
    if width < vocab:
        raise RuntimeError(f"model returned {width} logit columns, vocabulary is {vocab}")
    return first - off, last - off


class Exl3:
    """A loaded exllamav3 model. Only `logits` and `to_numpy` touch torch."""

    def __init__(self, model_dir: str):
        import torch
        from exllamav3 import model_init

        try:
            from exllamav3.version import __version__ as version
        except ImportError:
            from importlib.metadata import version as _v
            version = _v("exllamav3")

        self.torch = torch
        parser = argparse.ArgumentParser()
        model_init.add_args(parser, cache=False)
        args = parser.parse_args(["-m", model_dir, *shlex.split(os.environ.get("EXL3_ARGS", ""))])
        print(f"  loading {model_dir} in exllamav3 {version}", file=sys.stderr, flush=True)
        t0 = time.perf_counter()
        self.model, self.config, _, _ = model_init.init(
            args,
            load_tokenizer=False,
            quiet=True,
            progress=False,
            override_dynamic_seq_len=E.N_CTX,
            max_output_size=E.N_CTX,
            max_output_factor=5,
        )
        self.load_s = time.perf_counter() - t0
        self.vocab_size = int(self.config.vocab_size)
        bpw_layer, bpw_head, _ = self.model.get_storage_info()
        self.info = {
            "exllamav3": version,
            "exllamav3_commit": os.environ.get("EXL3_COMMIT"),
            "torch": torch.__version__,
            "cuda": torch.version.cuda,
            "gpu": torch.cuda.get_device_name(0),
            "bpw_layer": bpw_layer,
            "bpw_head": bpw_head,
            "vocab_size": self.vocab_size,
            "exl3_args": os.environ.get("EXL3_ARGS", ""),
            "exl3_env": {k: v for k, v in sorted(os.environ.items()) if k.startswith("EXL3_")},
        }

    def logits(self, ids: list[int], last_n: int | None):
        """[rows, width] logits for the last `last_n` positions of `ids` (all positions if None)."""
        torch = self.torch
        params = {"attn_mode": "flash_attn_nc"}  # no cache, as exllamav3's eval/ppl.py
        if last_n:
            params["last_tokens_only"] = last_n
        with torch.inference_mode():
            out = self.model.forward(torch.tensor([ids], dtype=torch.long), params)
        return out[0]

    @staticmethod
    def to_numpy(x) -> np.ndarray:
        return x.float().cpu().numpy()

    def peak_gib(self) -> float | None:
        return self.torch.cuda.max_memory_allocated() / E.GIB


def load(model_dir: str) -> Exl3:
    return Exl3(model_dir)


def scored_rows(m, window: list[int], first: int, last: int):
    """Callable (r0, r1) -> float32 logits of scored rows r0..r1 (positions first+r0 ..), cropped to the vocabulary."""
    n_ctx = len(window)
    full = os.environ.get("EXL3_FULL_LOGITS") == "1"
    lg = m.logits(window, None if full else n_ctx - first)
    a, b = scored_slice(lg.shape[0], n_ctx, first, last, lg.shape[-1], m.vocab_size)
    sel = lg[a:b, : m.vocab_size]
    return lambda r0, r1: m.to_numpy(sel[r0:r1])


def greedy(m, ids: list[int], max_tokens: int) -> list[int]:
    """Greedy continuation without a cache and with EOS ignored, like the other workers' load check."""
    seq, out = list(ids), []
    for _ in range(max_tokens):
        lg = m.logits(seq, 1)
        nxt = int(np.argmax(m.to_numpy(lg[-1:, : m.vocab_size])[0]))
        seq.append(nxt)
        out.append(nxt)
    return out


# ------------------------------------------------------------------ scoring
def score_window(rows, n: int, tgt: np.ndarray, ref: np.ndarray | None = None,
                 keep_lp: bool = False, chunk: int = SCORE_ROWS) -> dict:
    """worker_mlxl3.t_ppl's per-window arithmetic, over row chunks of the scored logits."""
    nll, top1, klds, agree = 0.0, 0, [], 0
    lp_all = None
    for r0 in range(0, n, chunk):
        r1 = min(n, r0 + chunk)
        x = np.array(rows(r0, r1), dtype=np.float32)  # own copy, float32
        x -= x.max(-1, keepdims=True)
        lp = x - np.log(np.exp(x).sum(-1, keepdims=True))
        t = tgt[r0:r1]
        nll -= float(lp[np.arange(len(t)), t].sum())
        pred = lp.argmax(-1)
        top1 += int((pred == t).sum())
        if ref is not None:
            rf = np.asarray(ref[r0:r1], dtype=np.float32)
            klds.extend((np.exp(rf) * (rf - lp)).sum(-1).tolist())  # KL(ref || model)
            agree += int((rf.argmax(-1) == pred).sum())
        if keep_lp:
            if lp_all is None:
                lp_all = np.empty((n, lp.shape[1]), dtype=np.float16)
            lp_all[r0:r1] = lp.astype(np.float16)
    return {"nll": nll, "n": n, "top1": top1, "klds": klds, "agree": agree, "lp": lp_all}


# ------------------------------------------------------------------ tests
def t_load(a):
    m = load(a.model)
    tok = tokenizer(a.model)
    out = greedy(m, tok.encode(E.LOAD_PROMPT), 24)
    text = tok.decode(out)
    cfg = Path(a.model) / "config.json"
    res = {
        "ok": True,
        "sane": "Paris" in text,
        "load_s": m.load_s,
        "model_type": json.loads(cfg.read_text()).get("model_type") if cfg.is_file() else None,
        "prompt": E.LOAD_PROMPT,
        "completion": text,
        "engine": m.info,
    }
    print(json.dumps(res, ensure_ascii=False))
    E.save_section(a.model, RUNTIME, "load", res)


def t_ppl(a):
    # Tokens and the reference check first: a mismatch costs no model load
    tok = tokenizer(a.model)
    ids, bos = E.wiki_tokens(tok)
    wins = E.windows(ids, bos)
    sha = E.tokens_sha(wins)
    first, last = E.scored_range()

    ref_dir = E.REF_DIR / a.ref if a.ref else None
    save_dir = E.REF_DIR / a.save_ref if a.save_ref else None
    if ref_dir:
        meta = json.loads((ref_dir / "meta.json").read_text())
        if meta["tokens_sha"] != sha:
            raise SystemExit(
                f"reference {a.ref} was built on a different token slice "
                f"({meta['tokens_sha']} vs {sha}); KLD would be meaningless"
            )
        missing = [i for i in range(len(wins)) if not (ref_dir / f"{i:02d}.npy").is_file()]
        if missing:
            raise SystemExit(f"reference {a.ref} lacks windows {missing}")
    if save_dir:
        save_dir.mkdir(parents=True, exist_ok=True)

    m = load(a.model)
    nll, n, top1, klds, agree = 0.0, 0, 0, [], 0
    t0 = time.perf_counter()
    for i, w in enumerate(wins):
        rows = scored_rows(m, w, first, last)
        tgt = np.array(w[first + 1 : last + 1])
        ref = None
        if ref_dir:
            ref = np.load(ref_dir / f"{i:02d}.npy", mmap_mode="r")
            if ref.shape != (last - first, m.vocab_size):
                raise SystemExit(f"reference window {i} has shape {ref.shape}, model gives ({last - first}, {m.vocab_size})")
        s = score_window(rows, last - first, tgt, ref, keep_lp=bool(save_dir))
        nll += s["nll"]
        n += s["n"]
        top1 += s["top1"]
        klds.extend(s["klds"])
        agree += s["agree"]
        if save_dir:
            np.save(save_dir / f"{i:02d}.npy", s["lp"])
        del rows, ref, s
        print(f"  window {i + 1}/{len(wins)} ppl so far {np.exp(nll / n):.4f}", file=sys.stderr, flush=True)

    res = E.summarize_nll(nll, n)
    res.update({"top1_acc": top1 / n, "n_ctx": E.N_CTX, "n_chunks": E.N_CHUNKS, "tokens_sha": sha,
                "seconds": time.perf_counter() - t0, "gpu_peak_gib": m.peak_gib(), "engine": m.info})
    if save_dir:
        (save_dir / "meta.json").write_text(
            json.dumps({"tokens_sha": sha, "model": a.model, "ppl": res["ppl"], "top1_acc": res["top1_acc"]})
        )
        (save_dir / "windows.json").write_text(json.dumps(wins))
        res["saved_ref"] = a.save_ref
    print(json.dumps(res))
    E.save_section(a.model, RUNTIME, "ppl", res)
    if ref_dir:
        k = E.summarize_kld(klds)
        k.update({"ref": a.ref, "ref_ppl": meta["ppl"], "top1_agree_with_ref": agree / n})
        print(json.dumps(k))
        E.save_section(a.model, RUNTIME, "kld", k)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("test", choices=["load", "ppl"])
    ap.add_argument("model")
    ap.add_argument("--ref", default=None, help="reference name under eval/refs for KLD")
    ap.add_argument("--save-ref", default=None,
                    help="also save this run's log-probs as a reference (worker_mlx.py's layout), e.g. to score "
                         "MLXL3 directly against exllamav3 on the Mac")
    a = ap.parse_args()
    a.model = str(Path(a.model).resolve())
    {"load": t_load, "ppl": t_ppl}[a.test](a)
