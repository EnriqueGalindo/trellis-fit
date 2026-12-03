#!/usr/bin/env python3
"""Build study/a_manifest.json for test A: every row, pinned to a Hugging Face commit, with its measured size.

  build_a_manifest.py [--out study/a_manifest.json]

Published rows: the size is read from the files' headers (study/sizes.py remote), counting only the tensors used
for text generation. Self-made rows: the size is an estimate until the file exists (`"size": "estimate"`);
run_a.py replaces it with the measured size when the file is made (`sizes` step).

Row selection rule (review R2 M3): the best published quant of each family at each size, plus what the author can
make on owned hardware, for every family. Tiers (review R1 M2, R2 M3): the anchor is bartowski's IQ3_XXS. For every
curve, tier 1 holds the largest row at or below the anchor's size and the smallest row above it, plus the
near-lossless controls. If a curve's tier-1 pair does not bracket the anchor's KL once measured, run_a.py `next`
names the adjacent row to run (fixed rule, no choice after seeing data). Task-test candidates: one row per curve,
the row nearest the anchor's size. Tier-1 task tests then run on three rows chosen by rule once tier-1 KL is in
(a_analyze.py): the anchor, the candidate of the best EXL3 curve and the candidate of the best other curve.
"""

from __future__ import annotations

import argparse
import json
import sys
import urllib.request
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import sizes  # noqa: E402

PARAMS = 25_624_600_064  # Qwen/Qwen3.8-27B text parameters without the input embedding (sizes.py params)
GIB = 1024 ** 3


def sha(repo: str, rev: str) -> str:
    with urllib.request.urlopen(f"https://huggingface.co/api/models/{repo}/revision/{rev}", timeout=60) as r:
        return json.load(r)["sha"]


def est_gib(bpw: float, embed_gib: float = 0.67) -> float:
    return round(PARAMS * bpw / 8 / GIB + embed_gib, 2)


def published() -> list[dict]:
    rows = []
    exl = "turboderp/Qwen3.8-27B-exl3"
    for b in ("2.00", "2.50", "3.00", "3.50", "4.00", "5.00", "6.00"):
        rows.append(dict(id=f"exl3-{b}", curve="exl3", runtime="mlxl3", repo=exl, rev=f"{b}bpw", file=None,
                         path=f"Qwen3.8-27B-exl3-{b}bpw"))
    for b in ("1.75", "2.00", "2.20", "3.00", "4.00", "5.00", "6.00"):
        rows.append(dict(id=f"exl3scp-{b}", curve="exl3-scp", runtime="exllamav3", repo=exl, rev=f"SCP_{b}bpw", file=None,
                         path=f"Qwen3.8-27B-exl3-SCP_{b}bpw", machine="cuda",
                         note="MLXL3 refuses fractional-K trellis tensors (linear.rs, codec.rs; checked 2026-11-30 on the "
                              "SCP_3.00bpw headers), so this curve runs in exllamav3 on CUDA and is reported as "
                              "'EXL3, needs a CUDA engine', outside the Mac decision"))
    # 1.40-1.80: below the plain 2.00 branch, so the EXL3 curve can reach the 2-bit decision point from both sides
    # (added 2026-12-03 with that point; whole-number bit widths per tensor, as the other SC branches)
    for b, h in (("1.40", "H3"), ("1.60", "H3"), ("1.80", "H3"), ("2.00", "H3"), ("2.20", "H3"), ("3.00", "H4"), ("4.00", "H5")):
        # turboderp's self-calibrated quants with whole-number bit widths per tensor, which MLXL3 can load
        # (SC_3.00bpw_H4's trellis tensors are 2-5 bits; round-two review, R2 item 5). Load-checked before the freeze.
        rows.append(dict(id=f"exl3sc-{b}", curve="exl3-sc", runtime="mlxl3", repo=exl, rev=f"SC_{b}bpw_{h}", file=None,
                         path=f"Qwen3.8-27B-exl3-SC_{b}bpw_{h}"))
    bart = "bartowski/Qwen3.8-27B-GGUF"
    for q in ("IQ2_XXS", "IQ2_XS", "IQ2_M", "IQ3_XXS", "IQ3_M", "Q4_K_M", "Q5_K_M", "Q6_K", "Q8_0"):
        rows.append(dict(id=f"gguf-{q}", curve="gguf", runtime="llama", repo=bart, rev="main",
                         file=f"Qwen3.8-27B-{q}.gguf", path=f"gguf/bartowski-Qwen3.8-27B/Qwen3.8-27B-{q}.gguf"))
    uns = "unsloth/Qwen3.8-27B-GGUF"
    for q in ("UD-IQ2_XXS", "UD-IQ2_S", "UD-Q2_K_XL", "UD-IQ3_XXS", "UD-Q3_K_XL", "UD-Q4_K_XL", "UD-Q5_K_XL", "UD-Q6_K_XL"):
        rows.append(dict(id=f"gguf-{q}", curve="gguf-ud", runtime="llama", repo=uns, rev="main",
                         file=f"Qwen3.8-27B-{q}.gguf", path=f"gguf/unsloth-Qwen3.8-27B/Qwen3.8-27B-{q}.gguf"))
    gsq = "ISTA-DASLab/Qwen3.8-27B-GSQ-RCO-GGUF"
    for q in ("IQ2_XS", "IQ2_S", "IQ3_XXS", "IQ3_S"):
        rows.append(dict(id=f"gsq-{q}", curve="gguf-gsq", runtime="llama", repo=gsq, rev="main",
                         file=f"Qwen3.8-27B-GSQ-RCO-{q}.gguf", path=f"gguf/gsq-Qwen3.8-27B/Qwen3.8-27B-GSQ-RCO-{q}.gguf"))
    nari = "nari-labs/Qwen3.8-27B-NariQ-GGUF"
    for b in ("2.0", "2.5", "3.0"):
        rows.append(dict(id=f"nariq-{b}", curve="gguf-nariq", runtime="nariq", repo=nari, rev="main",
                         file=f"Qwen3.8-27B-NariQ-{b}bpw.gguf", path=f"gguf/nariq-Qwen3.8-27B/Qwen3.8-27B-NariQ-{b}bpw.gguf",
                         note="needs nari-labs/nari-llama.cpp (NARIQ_DIR); if its Metal path does not run, quality on CUDA"))
    for b in ("4", "5", "6", "8"):
        rows.append(dict(id=f"mlx-{b}bit", curve="mlx", runtime="mlx", repo=f"lmstudio-community/Qwen3.8-27B-MLX-{b}bit",
                         rev="main", file=None, path=f"mlx/Qwen3.8-27B-{b}bit"))
    return rows


# What the self-made ik_llama.cpp rows start from: the bf16 GGUF and the importance matrix that bartowski publishes
# beside the anchor, at the anchor's pinned commit, so these rows differ from the "gguf" curve in the quantizer only.
# ik_llama.cpp 9513b3d4 cannot convert Qwen 3.5 itself, and a bf16 GGUF from mainline's current converter does not
# load in it; it reads the published split file from its first shard, and reads the imatrix once converted to its
# own format. Both checked by making and loading an IQ3_KS (pre-freeze checks, second pass and close-out).
IK_PIN = "87410e7b9a5c21e6ca70c0c9cc5237de909fe621"
IK_BF16 = "gguf/bartowski-Qwen3.8-27B/Qwen3.8-27B-bf16/Qwen3.8-27B-bf16-00001-of-00002.gguf"
MADE_INPUTS = {
    "ik_bf16_gguf": {
        "path": IK_BF16, "repo": "bartowski/Qwen3.8-27B-GGUF", "sha": IK_PIN,
        "get": f"hf download bartowski/Qwen3.8-27B-GGUF --include 'Qwen3.8-27B-bf16/*' --revision {IK_PIN} "
               "--local-dir <models>/gguf/bartowski-Qwen3.8-27B",
    },
    "ik_imatrix": {
        "path": "made/27b-ik.imatrix", "repo": "bartowski/Qwen3.8-27B-GGUF", "file": "Qwen3.8-27B-imatrix.gguf",
        "sha": IK_PIN,
        "get": f"hf download bartowski/Qwen3.8-27B-GGUF Qwen3.8-27B-imatrix.gguf --revision {IK_PIN} "
               "--local-dir <models>/gguf/bartowski-Qwen3.8-27B",
        "make": "python3 <ik_llama.cpp>/convert_imatrix_gguf_to_dat.py "
                "<models>/gguf/bartowski-Qwen3.8-27B/Qwen3.8-27B-imatrix.gguf --outfile <models>/made/27b-ik.imatrix",
        "note": "496 entries, computed on 582 chunks; the 10 tensors of the multi-token-prediction block (blk.64) "
                "have none, and are outside the size axis",
    },
}


def self_made() -> list[dict]:
    rows = []
    quantize = f"ik_llama.cpp 9513b3d4: llama-quantize --imatrix made/27b-ik.imatrix {IK_BF16}"
    for q, bpw in (("IQ2_KT", 2.125), ("IQ3_KT", 3.125), ("IQ4_KT", 4.0)):
        rows.append(dict(id=f"ik-{q}", curve="gguf-kt", runtime="ik", path=f"made/27b-{q}.gguf", est_bpw=bpw,
                         make=f"on the rented x86 machine (ik_llama.cpp refuses trellis quantization without AVX2, AVX512 or "
                              f"CUDA; pre-freeze checks): {quantize} made/27b-{q}.gguf {q}; the file is then scored on "
                              f"the Mac"))
    for q, bpw in (("IQ2_KS", 2.1875), ("IQ3_KS", 3.1875), ("IQ4_KS", 4.25)):
        rows.append(dict(id=f"ik-{q}", curve="gguf-ks", runtime="ik", path=f"made/27b-{q}.gguf", est_bpw=bpw,
                         make=f"{quantize} made/27b-{q}.gguf {q}"))
    for b in (2, 3):
        rows.append(dict(id=f"mlx-{b}bit", curve="mlx", runtime="mlx", path=f"mlx/Qwen3.8-27B-{b}bit", est_bpw=b + 0.5,
                         make=f"mlx_lm.convert --hf-path <bf16> -q --q-bits {b} --q-group-size 64"))
    for rec, bpw in (("mixed_2_6", 2.9), ("mixed_3_6", 3.8)):
        rows.append(dict(id=f"mlx-{rec}", curve="mlx", runtime="mlx", path=f"mlx/Qwen3.8-27B-{rec}", est_bpw=bpw,
                         make=f"mlx_lm.convert --hf-path <bf16> -q --quant-predicate {rec}"))
    for b in (2, 3, 4):
        rows.append(dict(id=f"mlx-dwq-{b}", curve="mlx-dwq", runtime="mlx", path=f"mlx/Qwen3.8-27B-dwq-{b}bit",
                         est_bpw=b + 0.5,
                         make=f"mlx_lm.dwq --model <bf16> --bits {b} --group-size 64 --mlx-path mlx/Qwen3.8-27B-dwq-{b}bit "
                              "(on the M5 Max; the teacher is the bf16 model)"))
    rows.append(dict(id="mlx-dwq-3-gs32", curve="mlx-dwq", runtime="mlx", path="mlx/Qwen3.8-27B-dwq-3bit-gs32",
                     est_bpw=4.0, make="mlx_lm.dwq --model <bf16> --bits 3 --group-size 32 --mlx-path "
                     "mlx/Qwen3.8-27B-dwq-3bit-gs32 (on the M5 Max; DWQ helps little at group size 64 on this model, "
                     "round-two review R2)"))
    rows.append(dict(id="exl3-3.00-q8emb", curve="exl3-q8emb", runtime="mlxl3", path="made/Qwen3.8-27B-exl3-3.00bpw-q8emb",
                     est_bpw=None, make="eval/embed_q8.py on exl3-3.00 (needs the fork's 8-bit embedding loader)",
                     note="reported as what upstreaming the loader would buy; not used for the format decision"))
    return rows


ANCHORS = {"q3": "gguf-IQ3_XXS", "q2": "gguf-IQ2_XXS"}
PROFILE = ["gguf-IQ2_XXS", "gguf-IQ2_XS", "gguf-IQ2_M", "gguf-IQ3_XXS", "gguf-IQ3_M", "gguf-Q4_K_M", "gguf-Q5_K_M",
           "gguf-Q6_K"]  # quality levels for the descriptive gap profile (declared 2026-12-03, before any gap)
CONTROLS = {"gguf-Q8_0", "mlx-8bit", "exl3-6.00", "exl3scp-6.00", "ik-control-Q8_0", "nariq-control-Q8_0"}


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", type=Path, default=HERE / "a_manifest.json")
    a = ap.parse_args()
    rows = []
    for r in published():
        r["sha"] = sha(r["repo"], r["rev"])
        spec = f"{r['repo']}@{r['sha']}" + (f":{r['file']}" if r["file"] else "")
        m = sizes.remote(spec)
        r.update(text_gib=m["text_gib"], embed_gib=m["embed_gib"], excluded_gib=m["excluded_gib"], size="measured")
        print(f"{r['id']:<18} {r['text_gib']:>6} GiB  (excluded {r['excluded_gib']})", flush=True)
        rows.append(r)
    for r in self_made():
        if r["id"] == "exl3-3.00-q8emb":
            base = next(x for x in rows if x["id"] == "exl3-3.00")
            r["text_gib"] = round(base["text_gib"] - base["embed_gib"] / 2, 2)
        else:
            r["text_gib"] = est_gib(r["est_bpw"])
        r["size"] = "estimate"
        rows.append(r)

    # Controls for the engines that share llama.cpp's worker, and the format-vs-engine cross-check (review R1 M4)
    q8 = next(r for r in rows if r["id"] == "gguf-Q8_0")
    for rt, cid in (("ik", "ik-control-Q8_0"), ("nariq", "nariq-control-Q8_0")):
        rows.append(dict(q8, id=cid, curve=f"control-{rt}", runtime=rt))
    x = next(r for r in rows if r["id"] == "exl3-3.00")
    rows.append(dict(x, id="xcheck-exl3-3.00", curve="exl3-crosscheck", runtime="exllamav3", machine="cuda",
                     note="same file as exl3-3.00, run in exllamav3 on a rented NVIDIA GPU (study/crosscheck_runbook.md)"))
    # Two decision points (revised 2026-12-03, deviations log): the KL of bartowski's IQ3_XXS (about 3.6 bits per
    # weight) and of bartowski's IQ2_XXS (about 2.6), where trellis quantization is expected to be strongest.
    anchors = {k: next(r for r in rows if r["id"] == rid)["text_gib"] for k, rid in ANCHORS.items()}
    for r in rows:
        r["control"] = r["id"] in CONTROLS
        r["bpw_text"] = round(r["text_gib"] * GIB * 8 / PARAMS, 3)
        if r.get("machine") != "cuda":
            r["machine"] = "air" if r["text_gib"] <= 20 else "m5max"
        if r["runtime"] in ("ik",) or r["curve"] == "mlx-dwq" or (r["curve"] == "mlx" and r.get("make")):
            r["machine"] = "m5max" if r["curve"] == "mlx-dwq" else r["machine"]
    curves = sorted({r["curve"] for r in rows})
    for c in curves:
        cr = sorted((r for r in rows if r["curve"] == c and r["id"] not in CONTROLS), key=lambda r: r["text_gib"])
        picks, cands = set(), {}
        for k, A in anchors.items():
            below = [r for r in cr if r["text_gib"] <= A]
            above = [r for r in cr if r["text_gib"] > A]
            picks |= {r["id"] for r in ([below[-1]] if below else []) + ([above[0]] if above else [])}
            if cr:
                cands.setdefault(min(cr, key=lambda r: abs(r["text_gib"] - A))["id"], []).append(k)
        for r in (x for x in rows if x["curve"] == c):
            r["tier"] = 1 if (r["id"] in picks or r["control"]) else 2
            r["candidate_for"] = cands.get(r["id"], [])
            r["tasks"] = "candidate" if r["candidate_for"] else ("tier2" if r["text_gib"] <= 17 else "none")
    for r in rows:
        if r["curve"] in ("exl3-q8emb", "exl3-crosscheck") or r["curve"].startswith("control-"):
            r["tier"], r["tasks"] = 1, "none"
    man = {
        "model": "Qwen3.8-27B",
        "params_non_embedding": PARAMS,
        "params_source": "study/sizes.py params Qwen/Qwen3.8-27B: text tensors without the input embedding; vision and MTP excluded",
        "models_dir": "../models",
        "reference": {"wiki": "qwen38-27b-bf16", "chat": "qwen38-27b-bf16-chat", "source": "Qwen/Qwen3.8-27B",
                      "runtime": "mlx", "machine": "m5max"},
        "anchors": ANCHORS,
        "profile_levels": PROFILE,
        "decision_curves_exclude": ["exl3-q8emb"],
        "control_max_kl": 0.01,
        "chat_text_windows": 12,
        "made_inputs": MADE_INPUTS,
        "built": "study/build_a_manifest.py",
        "rows": sorted(rows, key=lambda r: (r["curve"], r["text_gib"])),
    }
    a.out.write_text(json.dumps(man, indent=1) + "\n")
    t1 = [r for r in rows if r["tier"] == 1]
    print(f"{len(rows)} rows; tier 1: {len(t1)} ({', '.join(r['id'] for r in t1)}); "
          f"task candidates: {', '.join(r['id'] + str(r['candidate_for']) for r in rows if r['tasks'] == 'candidate')}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
