#!/usr/bin/env python3
"""Numbers for blog post 1, post-hoc and descriptive (2026-12-07, after test A's verdict and the post's review,
study/reviews/post1/synthesis.md). Not part of the protocol's decision rule.

Differences from test A's decision analysis (study/a_analyze.py), each from the review:
  - EXL3 curves include turboderp's SCP files, measured in exllamav3 on CUDA (decision 2 of the synthesis). The
    decision analysis left them out because MLXL3 cannot load them; the post is about formats, not Macs.
  - Three size conventions: as published (the whole text model), with EXL3's embedding at 8 bits (the measured
    exl3-3.00-q8emb shift, KL unchanged), and layers only (each file's own embedding table subtracted, the QTIP
    paper's convention).
  - At each quality level, the gap is also given with interpolated curves only (no "smallest file" entries).

  post1_numbers.py [--boot 2000]      writes study/results/post1_numbers.{md,json}
"""

from __future__ import annotations

import argparse
import json
import math
import random

import a_analyze as A

TRELLIS = {"exl3", "exl3-sc", "exl3-scp", "gguf-kt", "gguf-nariq"}
EXL3 = {"exl3", "exl3-sc", "exl3-scp"}
LEVELS = {"2.7": "gguf-IQ2_XXS", "3.8": "gguf-IQ3_XXS"}
FAMILY_LEVELS = {"2.69": "gguf-IQ2_XXS", "2.76": "gguf-IQ2_XS", "3.77": "gguf-IQ3_XXS", "4.56": "gguf-IQ3_M"}
SCALE = A.GIB * 8 / A.PARAMS
Q8_SHIFT = None  # GiB saved by an 8-bit EXL3 embedding, measured: exl3-3.00 minus exl3-3.00-q8emb


def embed_sizes() -> dict:
    sz = {}
    p = A.HERE / "results" / "a_sizes.json"
    if p.exists():
        sz = json.loads(p.read_text())
    return {r["id"]: sz.get(r["id"], {}).get("embed_gib", r.get("embed_gib")) for r in A.MAN["rows"]}


def curves(pts: dict, mode: str, emb: dict) -> dict:
    """All non-control format curves, EXL3 including SCP (exllamav3) and excluding the MLXL3/exllamav3 cross-check
    duplicate and q8emb. mode: 'published', 'q8emb' or 'layers'."""
    out = {}
    for p in pts.values():
        if p["control"] or p["curve"] in ("exl3-crosscheck", "exl3-q8emb"):
            continue
        if p["curve"] in EXL3 and p["runtime"] not in ("mlxl3", "exllamav3"):
            continue
        q = dict(p)
        if mode == "q8emb" and p["curve"] in EXL3:
            q["gib"] = p["gib"] - Q8_SHIFT
        elif mode == "layers":
            q["gib"] = p["gib"] - (emb.get(p["id"]) or 0.0)
        out.setdefault(p["curve"], []).append(q)
    return out


def need(cs: dict, key: str, target: float, interp_only: bool) -> dict:
    out = {}
    for c, ps in cs.items():
        iv = A.need_interval(ps, key, target)
        if iv is None:
            continue
        if interp_only and iv[0] != iv[1]:
            continue
        v = A.need_available(iv)
        if v is not None:
            out[c] = v
    return out


def gap(pts: dict, key: str, level: str, mode: str, emb: dict, split: str, interp_only: bool = False):
    """split 'exl3': best EXL3 against best of the rest. split 'trellis': best trellis against best non-trellis.
    Returns (gap_bpw, best_a, best_b); positive = the first side needs fewer bits."""
    if level not in pts or pts[level].get(key) is None:
        return None, None, None
    side = EXL3 if split == "exl3" else TRELLIS
    n = need(curves(pts, mode, emb), key, pts[level][key], interp_only)
    a = {c: v for c, v in n.items() if c in side}
    b = {c: v for c, v in n.items() if c not in side}
    if not a or not b:
        return None, None, None
    ca, cb = min(a, key=a.get), min(b, key=b.get)
    return (b[cb] - a[ca]) * SCALE, ca, cb


def resample(pts: dict, key: str, idx: list[int]) -> dict:
    W = len(idx)
    out = {}
    for i, p in pts.items():
        w = p.get(key + "_w")
        if w and len(w) == W:
            q = dict(p)
            q[key] = sum(w[j] for j in idx) / W
            out[i] = q
    return out


def with_ci(pts, key, level, mode, emb, split, interp_only, n):
    W = A.WINDOWS[key] or A.MAN["chat_text_windows"]
    g, ca, cb = gap(resample(pts, key, list(range(W))), key, level, mode, emb, split, interp_only)
    rng = random.Random(20261130)
    reps = []
    for _ in range(n):
        x, _, _ = gap(resample(pts, key, [rng.randrange(W) for _ in range(W)]), key, level, mode, emb, split,
                      interp_only)
        if x is not None:
            reps.append(x)
    lo, hi = A.ci(reps)
    return {"gap_bpw": g, "ci90": [lo, hi], "replicates": len(reps), "best_side": ca, "best_other": cb}


def f(x):
    return "" if x is None else f"{x:+.2f}"


def main() -> int:
    global Q8_SHIFT
    ap = argparse.ArgumentParser()
    ap.add_argument("--boot", type=int, default=2000)
    a = ap.parse_args()
    pts, _ = A.load_points(A.ROOT / "results" / "raw")
    emb = embed_sizes()
    Q8_SHIFT = pts["exl3-3.00"]["gib"] - pts["exl3-3.00-q8emb"]["gib"]
    res = {"q8_shift_gib": Q8_SHIFT, "exl3": {}, "trellis": {}}
    for lv, rid in LEVELS.items():
        for key in A.TEXTS:
            for mode in ("published", "q8emb", "layers"):
                res["exl3"][f"{lv}/{key}/{mode}"] = with_ci(pts, key, rid, mode, emb, "exl3", False, a.boot)
            res["exl3"][f"{lv}/{key}/published-interp"] = with_ci(pts, key, rid, "published", emb, "exl3", True, a.boot)
    for lv, rid in FAMILY_LEVELS.items():
        for key in A.TEXTS:
            for mode in ("published", "layers"):
                r = with_ci(pts, key, rid, mode, emb, "trellis", False, a.boot)
                cs = curves(pts, mode, emb)
                r["smallest_file"] = sorted(c for c in (r["best_side"], r["best_other"])
                                            if c and A.need_interval(cs[c], key, pts[rid][key])[0] == 0.0)
                res["trellis"][f"{lv}/{key}/{mode}"] = r
    out = A.HERE / "results" / "post1_numbers"
    out.with_suffix(".json").write_text(json.dumps(res, indent=1) + "\n")

    L = ["# Blog post 1: numbers (post-hoc, descriptive)", "",
         "Script: `study/post1_numbers.py`. Not part of the decision rule. EXL3 includes turboderp's SCP files "
         f"(exllamav3, CUDA). 8-bit embedding shift: {Q8_SHIFT:.3f} GiB (exl3-3.00 minus exl3-3.00-q8emb). Gaps in "
         "bits per weight; positive means the first side needs fewer bits. 90% intervals: paired bootstrap over text "
         "windows; they do not cover which files exist or how curves are drawn between them.", "",
         "## EXL3 against the best of the rest", "",
         "| Level | Text | As published | 8-bit EXL3 embedding | Layers only | As published, interpolated curves only |",
         "|---|---|---|---|---|---|"]
    for lv in LEVELS:
        for key in A.TEXTS:
            row = [lv, key]
            for mode in ("published", "q8emb", "layers", "published-interp"):
                r = res["exl3"][f"{lv}/{key}/{mode}"]
                row.append(f"{f(r['gap_bpw'])} ({f(r['ci90'][0])} to {f(r['ci90'][1])}), {r['best_side']} vs {r['best_other']}")
            L.append("| " + " | ".join(row) + " |")
    L += ["", "## Best trellis file against best non-trellis file, at the KL of each measured bartowski level (bpw)", "",
          "| Level | Text | As published | Layers only |", "|---|---|---|---|"]
    for lv in FAMILY_LEVELS:
        for key in A.TEXTS:
            row = [lv, key]
            for mode in ("published", "layers"):
                r = res["trellis"][f"{lv}/{key}/{mode}"]
                sm = f"; at smallest file: {', '.join(r['smallest_file'])}" if r.get("smallest_file") else ""
                row.append(f"{f(r['gap_bpw'])} ({f(r['ci90'][0])} to {f(r['ci90'][1])}), {r['best_side']} vs {r['best_other']}{sm}")
            L.append("| " + " | ".join(row) + " |")
    out.with_suffix(".md").write_text("\n".join(L) + "\n")
    print("\n".join(L))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
