"""CPU self-test for worker_exllamav3.py: no GPU, no torch, no exllamav3.

  python test_worker_exllamav3.py        (needs numpy and transformers)

exllamav3's Model.forward and torch are replaced by numpy stand-ins: a deterministic "model" whose
logits are fp16, come back for the last `last_tokens_only` positions only, and carry padded vocabulary
columns full of large garbage (so a missing crop shows). A tiny word-level Hugging Face tokenizer is
built in a temp dir, a fake bf16 reference is written in worker_mlx.py's layout (fp16 log-probs,
(1023, V) per window, meta.json), and the worker's ppl/kld/top-1 numbers are compared with a
straightforward float64 numpy reimplementation of worker_mlx.py's formulas on windows rebuilt here
independently of evallib.
"""

from __future__ import annotations

import contextlib
import hashlib
import io
import json
import math
import os
import shutil
import sys
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
os.environ.pop("EXL3_FULL_LOGITS", None)
os.environ.setdefault("TRANSFORMERS_VERBOSITY", "error")
import evallib as E  # noqa: E402
import worker_exllamav3 as W  # noqa: E402

V = 97            # vocabulary (config vocab_size); not a multiple of 128
WIDTH = 128       # logits width as exllamav3 pads the head to 128 columns
N_WORDS = V - 3   # ids 3..96 are words; 0 [UNK], 1 <s>, 2 </s>
BOS = 1
N_CTX, N_CHUNKS = E.N_CTX, E.N_CHUNKS
FIRST, LAST = N_CTX // 2, N_CTX - 1

rng = np.random.default_rng(1234)
A = rng.normal(0, 2.0, (V, V))          # model: logits row = A[token] + P[position % 5]
P = rng.normal(0, 0.5, (5, V))
R = A + rng.normal(0, 0.3, (V, V))      # reference: a perturbed A, its own position term
Q = rng.normal(0, 0.5, (3, V))
WORDS = [f"w{i}" for i in range(N_WORDS)]


# ------------------------------------------------------------------ stand-ins
class FakeTensor:
    """Just the torch.Tensor surface worker_exllamav3 uses."""

    def __init__(self, a):
        self.a = np.asarray(a)

    @property
    def shape(self):
        return self.a.shape

    def __getitem__(self, k):
        return FakeTensor(self.a[k])

    def float(self):
        return FakeTensor(self.a.astype(np.float32))

    def cpu(self):
        return self

    def numpy(self):
        return self.a


FAKE_TORCH = SimpleNamespace(
    long="long",
    tensor=lambda data, dtype=None: FakeTensor(np.array(data, dtype=np.int64)),
    inference_mode=contextlib.nullcontext,
    cuda=SimpleNamespace(max_memory_allocated=lambda: 0),
)


def model_logits(window) -> np.ndarray:
    """The stand-in model's logits for every position, fp16 as exllamav3's head returns them."""
    w = np.asarray(window)
    return (A[w] + P[np.arange(len(w)) % 5]).astype(np.float16)


def ref_logits(window) -> np.ndarray:
    w = np.asarray(window)
    return R[w] + Q[np.arange(len(w)) % 3]


class FakeModel:
    """Model.forward(input_ids [1, n], params) -> [1, rows, WIDTH]."""

    def __init__(self, honor_last=True):
        self.honor_last = honor_last
        self.calls = []

    def forward(self, ids, params):
        assert params.get("attn_mode") == "flash_attn_nc", params
        w = ids.a[0].tolist()
        self.calls.append((w, dict(params)))
        x = np.full((len(w), WIDTH), 60.0, dtype=np.float16)  # padded columns: garbage that would win
        x[:, :V] = model_logits(w)
        if self.honor_last and params.get("last_tokens_only"):
            x = x[-params["last_tokens_only"]:]
        return FakeTensor(x[None])


def fake_exl3(honor_last=True) -> W.Exl3:
    m = W.Exl3.__new__(W.Exl3)  # the real class, minus __init__ (which needs CUDA)
    m.torch = FAKE_TORCH
    m.model = FakeModel(honor_last)
    m.vocab_size = V
    m.load_s = 0.0
    m.info = {"exllamav3": "fake"}
    return m


# ------------------------------------------------------------------ independent reimplementation
def log_softmax64(x):
    x = np.asarray(x, dtype=np.float64)
    x = x - x.max(-1, keepdims=True)
    return x - np.log(np.exp(x).sum(-1, keepdims=True))


def expected_windows(text: str, bos: bool) -> list[list[int]]:
    ids = [3 + int(t[1:]) for t in text.split()]
    if bos:
        ids = [BOS] + ids
    wins = []
    for i in range(N_CHUNKS):
        w = ids[i * N_CTX:(i + 1) * N_CTX]
        if bos:
            w[0] = BOS
        wins.append(w)
    return wins


def sha16(wins):
    return hashlib.sha256("".join(",".join(map(str, w)) + "\n" for w in wins).encode()).hexdigest()[:16]


def expected_numbers(wins, ref_lps):
    nll, n, top1, agree, kl = 0.0, 0, 0, 0, []
    for w, ref in zip(wins, ref_lps):
        lp = log_softmax64(model_logits(w).astype(np.float64)[FIRST:LAST])
        tgt = np.array(w[FIRST + 1:LAST + 1])
        nll -= lp[np.arange(len(tgt)), tgt].sum()
        pred = lp.argmax(-1)
        top1 += (pred == tgt).sum()
        n += len(tgt)
        r = ref.astype(np.float64)
        kl.extend((np.exp(r) * (r - lp)).sum(-1))
        agree += (r.argmax(-1) == pred).sum()
    kl = np.array(kl)
    per = len(kl) // N_CHUNKS
    return {
        "ppl": math.exp(nll / n), "scored_tokens": n, "top1_acc": top1 / n,
        "kld_mean": kl.mean(), "kld_median": np.median(kl),
        # statistics.quantiles' default (exclusive) method is numpy's "weibull"
        "kld_p95": np.percentile(kl, 95, method="weibull"), "kld_p99": np.percentile(kl, 99, method="weibull"),
        "kld_tokens": len(kl), "top1_agree_with_ref": agree / n,
        "kld_window_means": [kl[i * per:(i + 1) * per].mean() for i in range(N_CHUNKS)],
    }


# ------------------------------------------------------------------ fixtures
def make_tokenizer_dir(d: Path, add_bos: bool):
    from tokenizers import Tokenizer, models, pre_tokenizers

    vocab = {"[UNK]": 0, "<s>": 1, "</s>": 2, **{w: 3 + i for i, w in enumerate(WORDS)}}
    tk = Tokenizer(models.WordLevel(vocab=vocab, unk_token="[UNK]"))
    tk.pre_tokenizer = pre_tokenizers.WhitespaceSplit()
    d.mkdir(parents=True)
    tk.save(str(d / "tokenizer.json"))
    (d / "tokenizer_config.json").write_text(json.dumps({
        "tokenizer_class": "PreTrainedTokenizerFast", "add_bos_token": add_bos,
        "bos_token": "<s>", "eos_token": "</s>", "unk_token": "[UNK]",
    }))
    (d / "config.json").write_text(json.dumps({"model_type": "fake_exl3", "vocab_size": V}))
    (d / "model.safetensors").write_bytes(b"\0" * 64)  # for save_section's size fields


def write_text(path: Path, n_words: int, seed: int):
    r = np.random.default_rng(seed)
    words = [WORDS[i] for i in r.integers(0, N_WORDS, n_words)]
    lines = [" ".join(words[i:i + 17]) for i in range(0, n_words, 17)]
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return path.read_text(encoding="utf-8")


def write_ref(ref_dir: Path, wins) -> list[np.ndarray]:
    """A reference in worker_mlx.py --save-ref's layout."""
    ref_dir.mkdir(parents=True)
    lps = []
    nll, n = 0.0, 0
    for i, w in enumerate(wins):
        lp = log_softmax64(ref_logits(w)[FIRST:LAST]).astype(np.float32)
        np.save(ref_dir / f"{i:02d}.npy", lp.astype(np.float16))
        lps.append(np.load(ref_dir / f"{i:02d}.npy"))
        tgt = np.array(w[FIRST + 1:LAST + 1])
        nll -= lp[np.arange(len(tgt)), tgt].sum()
        n += len(tgt)
    (ref_dir / "meta.json").write_text(json.dumps({"tokens_sha": sha16(wins), "model": "fake-bf16",
                                                   "ppl": math.exp(nll / n), "top1_acc": 0.0}))
    return lps


class WorkerTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.tmp = Path(tempfile.mkdtemp(prefix="exl3test-"))
        cls.saved = {k: getattr(E, k) for k in ("WIKI", "TEXT_TAG", "RAW_DIR", "REF_DIR")}
        cls.saved_load = W.load
        E.RAW_DIR = cls.tmp / "raw"
        E.REF_DIR = cls.tmp / "refs"
        n_words = N_CTX * N_CHUNKS + 500
        cls.text = write_text(cls.tmp / "wiki.test.raw", n_words, 7)
        cls.code = write_text(cls.tmp / "code.test.raw", n_words, 8)
        E.WIKI, E.TEXT_TAG = cls.tmp / "wiki.test.raw", ""
        cls.model_bos = cls.tmp / "models" / "Fake-exl3-bos"
        cls.model_nobos = cls.tmp / "models" / "Fake-exl3-nobos"
        make_tokenizer_dir(cls.model_bos, True)
        make_tokenizer_dir(cls.model_nobos, False)
        cls.wins = expected_windows(cls.text, bos=True)
        cls.ref_lps = write_ref(E.REF_DIR / "fake-bf16", cls.wins)
        cls.wins_code = expected_windows(cls.code, bos=True)
        cls.ref_lps_code = write_ref(E.REF_DIR / "fake-bf16-code", cls.wins_code)

    @classmethod
    def tearDownClass(cls):
        for k, v in cls.saved.items():
            setattr(E, k, v)
        W.load = cls.saved_load
        shutil.rmtree(cls.tmp, ignore_errors=True)

    def setUp(self):
        E.WIKI, E.TEXT_TAG = self.tmp / "wiki.test.raw", ""
        os.environ.pop("EXL3_FULL_LOGITS", None)
        self.loaded = []

    def use_fake(self, honor_last=True):
        def _load(model_dir):
            m = fake_exl3(honor_last)
            self.loaded.append(m)
            return m
        W.load = _load

    def run_worker(self, test, model, ref=None, save_ref=None):
        with contextlib.redirect_stdout(io.StringIO()), contextlib.redirect_stderr(io.StringIO()):
            W.__dict__["t_" + test](SimpleNamespace(model=str(model), ref=ref, save_ref=save_ref))
        return json.loads((E.RAW_DIR / f"{Path(model).name}__exllamav3.json").read_text())

    def check(self, got_ppl, got_kld, exp):
        self.assertEqual(got_ppl["scored_tokens"], exp["scored_tokens"])
        self.assertEqual(got_ppl["scored_tokens"], N_CHUNKS * (N_CTX // 2 - 1))
        self.assertAlmostEqual(got_ppl["ppl"], exp["ppl"], delta=1e-5 * exp["ppl"])
        self.assertAlmostEqual(got_ppl["top1_acc"], exp["top1_acc"], places=12)
        for k in ("kld_mean", "kld_median", "kld_p95", "kld_p99"):
            self.assertAlmostEqual(got_kld[k], exp[k], delta=2e-5 + 1e-5 * abs(exp[k]), msg=k)
        self.assertEqual(got_kld["kld_tokens"], exp["kld_tokens"])
        self.assertAlmostEqual(got_kld["top1_agree_with_ref"], exp["top1_agree_with_ref"], places=12)
        np.testing.assert_allclose(got_kld["kld_window_means"], exp["kld_window_means"], atol=2e-5)

    # -------------------------------------------------------------- tests
    def test_tokens_and_windows(self):
        """Tokenizer wrapper + evallib give the windows rebuilt here (BOS rule both ways)."""
        for model, bos in ((self.model_bos, True), (self.model_nobos, False)):
            ids, b = E.wiki_tokens(W.tokenizer(str(model)))
            self.assertEqual(b, BOS if bos else None)
            wins = E.windows(ids, b)
            self.assertEqual(wins, expected_windows(self.text, bos))
            self.assertEqual(E.tokens_sha(wins), sha16(wins))
        # why the wrapper exists: a bare transformers tokenizer's _tokenizer is the Rust backend
        from transformers import AutoTokenizer
        with self.assertRaises(TypeError):
            E.wiki_tokens(AutoTokenizer.from_pretrained(self.model_bos))

    def test_scored_slice(self):
        self.assertEqual(W.scored_slice(N_CTX, N_CTX, FIRST, LAST, WIDTH, V), (FIRST, LAST))
        self.assertEqual(W.scored_slice(N_CTX - FIRST, N_CTX, FIRST, LAST, WIDTH, V), (0, LAST - FIRST))
        with self.assertRaises(RuntimeError):
            W.scored_slice(N_CTX - FIRST - 1, N_CTX, FIRST, LAST, WIDTH, V)  # too few rows
        with self.assertRaises(RuntimeError):
            W.scored_slice(N_CTX, N_CTX, FIRST, LAST, V - 1, V)  # narrower than the vocabulary

    def test_ppl_kld_match_reference_formulas(self):
        self.use_fake()
        doc = self.run_worker("ppl", self.model_bos, ref="fake-bf16")
        exp = expected_numbers(self.wins, self.ref_lps)
        self.check(doc["ppl"], doc["kld"], exp)
        self.assertEqual(doc["runtime"], "exllamav3")
        self.assertEqual(doc["ppl"]["tokens_sha"], sha16(self.wins))
        self.assertEqual(doc["kld"]["ref"], "fake-bf16")
        # the model saw exactly the windows, and was asked for the scored half only
        calls = self.loaded[-1].model.calls
        self.assertEqual([c[0] for c in calls], self.wins)
        self.assertTrue(all(c[1].get("last_tokens_only") == N_CTX - FIRST for c in calls))
        print(f"\n  fake row: ppl {doc['ppl']['ppl']:.6f} (expected {exp['ppl']:.6f}), "
              f"KL mean {doc['kld']['kld_mean']:.6f} (expected {exp['kld_mean']:.6f}), "
              f"top-1 agree {doc['kld']['top1_agree_with_ref']:.4f} (expected {exp['top1_agree_with_ref']:.4f})")

    def test_full_logits_and_engine_ignoring_last_tokens(self):
        exp = expected_numbers(self.wins, self.ref_lps)
        os.environ["EXL3_FULL_LOGITS"] = "1"
        self.use_fake()
        doc = self.run_worker("ppl", self.model_bos, ref="fake-bf16")
        self.check(doc["ppl"], doc["kld"], exp)
        self.assertTrue(all("last_tokens_only" not in c[1] for c in self.loaded[-1].model.calls))
        os.environ.pop("EXL3_FULL_LOGITS")
        self.use_fake(honor_last=False)  # an engine that returns every row anyway
        doc = self.run_worker("ppl", self.model_bos, ref="fake-bf16")
        self.check(doc["ppl"], doc["kld"], exp)

    def test_chunking_does_not_change_numbers(self):
        w = self.wins[3]
        m = fake_exl3()
        tgt = np.array(w[FIRST + 1:LAST + 1])
        outs = [W.score_window(W.scored_rows(m, w, FIRST, LAST), LAST - FIRST, tgt, self.ref_lps[3], chunk=c)
                for c in (1, 100, 128, 1023, 5000)]
        for o in outs[1:]:
            self.assertAlmostEqual(o["nll"], outs[0]["nll"], delta=1e-6 * abs(outs[0]["nll"]))
            self.assertEqual(o["top1"], outs[0]["top1"])
            self.assertEqual(o["agree"], outs[0]["agree"])
            np.testing.assert_allclose(o["klds"], outs[0]["klds"], rtol=1e-6, atol=1e-9)

    def test_text_tag_sections(self):
        E.WIKI, E.TEXT_TAG = self.tmp / "code.test.raw", "code"
        self.use_fake()
        doc = self.run_worker("ppl", self.model_bos, ref="fake-bf16-code")
        self.assertIn("ppl_code", doc)
        self.assertIn("kld_code", doc)
        self.check(doc["ppl_code"], doc["kld_code"], expected_numbers(self.wins_code, self.ref_lps_code))

    def test_refuses_mismatched_reference_before_loading(self):
        self.use_fake()
        # WikiText windows against the code reference: different tokens_sha
        with self.assertRaises(SystemExit) as cm:
            self.run_worker("ppl", self.model_bos, ref="fake-bf16-code")
        self.assertIn("different token slice", str(cm.exception))
        # the no-BOS tokenizer gives other windows on the same text
        with self.assertRaises(SystemExit):
            self.run_worker("ppl", self.model_nobos, ref="fake-bf16")
        self.assertEqual(self.loaded, [])

    def test_refuses_wrong_vocab_width(self):
        bad = E.REF_DIR / "fake-bf16-wide"
        shutil.copytree(E.REF_DIR / "fake-bf16", bad)
        np.save(bad / "00.npy", np.zeros((LAST - FIRST, V + 1), dtype=np.float16))
        self.use_fake()
        with self.assertRaises(SystemExit) as cm:
            self.run_worker("ppl", self.model_bos, ref="fake-bf16-wide")
        self.assertIn("shape", str(cm.exception))

    def test_save_ref_roundtrip(self):
        """--save-ref writes worker_mlx.py's layout; scoring the same model against it gives KL ~ 0."""
        self.use_fake()
        self.run_worker("ppl", self.model_bos, save_ref="fake-exl3-self")
        d = E.REF_DIR / "fake-exl3-self"
        x = np.load(d / "00.npy")
        self.assertEqual((x.shape, x.dtype), ((LAST - FIRST, V), np.float16))
        self.assertEqual(json.loads((d / "meta.json").read_text())["tokens_sha"], sha16(self.wins))
        self.assertEqual(json.loads((d / "windows.json").read_text()), self.wins)
        doc = self.run_worker("ppl", self.model_bos, ref="fake-exl3-self")
        self.assertLess(abs(doc["kld"]["kld_mean"]), 1e-4)
        self.assertEqual(doc["kld"]["top1_agree_with_ref"], 1.0)

    def test_load_greedy_completion(self):
        self.use_fake()
        doc = self.run_worker("load", self.model_bos)
        hf = W.tokenizer(str(self.model_bos))._tokenizer
        seq = list(hf.encode(E.LOAD_PROMPT))  # default special tokens, as mlx-lm's TokenizerWrapper.encode
        out = []
        for _ in range(24):
            nxt = int(np.argmax(model_logits(seq)[-1].astype(np.float32)))
            seq.append(nxt)
            out.append(nxt)
        self.assertEqual(doc["load"]["completion"], hf.decode(out))
        self.assertEqual(doc["load"]["model_type"], "fake_exl3")
        self.assertFalse(doc["load"]["sane"])
        self.assertTrue(all(c[1].get("last_tokens_only") == 1 for c in self.loaded[-1].model.calls))


if __name__ == "__main__":
    unittest.main(verbosity=2)
