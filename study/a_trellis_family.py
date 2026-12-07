#!/usr/bin/env python3
"""Post-hoc, descriptive (2026-12-07, after test A's verdict): trellis against non-trellis on test A's data.

Not part of the protocol's decision rule. Written for the blog write-up of test A, which asks whether trellis
quantization does best at 2-3 bits. Two views:

  1. Same toolkit: ik_llama.cpp's trellis types (IQn_KT) against its non-trellis types (IQn_KS). Same author, same
     imatrix, same engine, same embedding and output types, so the comparison isolates the trellis code. For each
     KT file: how many more (or fewer) bits per weight the KS curve needs to reach that file's KL.
  2. Families: the best trellis curve (EXL3, EXL3-SC, ik KT, NariQ) against the best non-trellis curve (bartowski,
     unsloth UD, GSQ-RCO, ik KS, MLX, MLX DWQ), at the KL of each measured bartowski level. Uses test A's gap and
     "best available file" rule; EXL3 curves as published (16-bit embedding).

Uncertainty: paired bootstrap over windows (same resampled windows for every row), 90% interval, as test A.

  a_trellis_family.py [--boot 2000]     writes study/results/test_a_trellis_family.{md,json}
"""

from __future__ import annotations

import argparse
import json
import random

import a_analyze as A

TRELLIS = {"exl3", "exl3-sc", "exl3-scp", "gguf-kt", "gguf-nariq"}
LEVELS = ["gguf-IQ2_XXS", "gguf-IQ2_XS", "gguf-IQ3_XXS", "gguf-IQ3_M"]
PAIRS = [("ik-IQ2_KT", "ik-IQ2_KS"), ("ik-IQ3_KT", "ik-IQ3_KS"), ("ik-IQ4_KT", "ik-IQ4_KS")]
SCALE = A.GIB * 8 / A.PARAMS


def windows(text: str) -> int:
    return A.WINDOWS[text] or A.MAN["chat_text_windows"]


def resample(pts: dict, text: str, idx: list[int]) -> dict:
    W = windows(text)
    out = {}
    for i, p in pts.items():
        w = p.get(text + "_w")
        if w and len(w) == W:
            q = dict(p)
            q[text] = sum(w[j] for j in idx) / len(idx)
            out[i] = q
    return out


def boot(pts: dict, text: str, fn, n: int) -> tuple[float | None, list[float | None]]:
    W = windows(text)
    rng = random.Random(20261130)
    est = fn(resample(pts, text, list(range(W))))
    reps = []
    for _ in range(n):
        g = fn(resample(pts, text, [rng.randrange(W) for _ in range(W)]))
        if g is not None:
            reps.append(g)
    return est, list(A.ci(reps)) + [len(reps)]


def pair_gap(kt: str, ks_curve: str, text: str):
    def fn(pts: dict) -> float | None:
        if kt not in pts:
            return None
        ks = [p for p in pts.values() if p["curve"] == ks_curve]
        iv = A.need_interval(ks, text, pts[kt][text])
        need = A.need_available(iv)
        if iv is None or iv[0] != iv[1]:  # only interpolated values: no "smallest file" entries here
            return None
        return (need - pts[kt]["gib"]) * SCALE
    return fn


def family_gap(level: str, text: str, trellis: bool = True):
    def fn(pts: dict) -> float | None:
        if level not in pts:
            return None
        curves = A.decision_curves(pts)  # Mac-measured, no controls, no q8emb
        need = {c: A.need_available(A.need_interval(ps, text, pts[level][text])) for c, ps in curves.items()}
        tr = [v for c, v in need.items() if c in TRELLIS and v is not None]
        ot = [v for c, v in need.items() if c not in TRELLIS and v is not None]
        if not tr or not ot:
            return None
        return (min(ot) - min(tr)) * SCALE
    return fn


def best_names(pts: dict, level: str, text: str) -> tuple[str, str]:
    curves = A.decision_curves(pts)
    need = {c: A.need_available(A.need_interval(ps, text, pts[level][text])) for c, ps in curves.items()}
    tr = {c: v for c, v in need.items() if c in TRELLIS and v is not None}
    ot = {c: v for c, v in need.items() if c not in TRELLIS and v is not None}
    return min(tr, key=tr.get), min(ot, key=ot.get)


def fmt(x):
    return "" if x is None else f"{x:+.3f}"


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--boot", type=int, default=2000)
    a = ap.parse_args()
    pts, _ = A.load_points(A.ROOT / "results" / "raw")
    res = {"pairs": [], "families": []}
    for kt, ks in PAIRS:
        row = {"kt": kt, "ks": ks, "kt_bpw": round(pts[kt]["bpw"], 2), "ks_bpw": round(pts[ks]["bpw"], 2)}
        for t in A.TEXTS:
            est, (lo, hi, n) = boot(pts, t, pair_gap(kt, "gguf-ks", t), a.boot)
            row[t] = {"kl_kt": pts[kt][t], "kl_ks": pts[ks][t], "gap_bpw": est, "ci90": [lo, hi], "replicates": n}
        res["pairs"].append(row)
    for lv in LEVELS:
        if lv not in pts:
            continue
        row = {"level": lv, "bpw": round(pts[lv]["bpw"], 2)}
        for t in A.TEXTS:
            est, (lo, hi, n) = boot(pts, t, family_gap(lv, t), a.boot)
            bt, bo = best_names(pts, lv, t)
            row[t] = {"anchor_kl": pts[lv][t], "gap_bpw": est, "ci90": [lo, hi], "replicates": n,
                      "best_trellis": bt, "best_other": bo}
        res["families"].append(row)
    out = A.HERE / "results" / "test_a_trellis_family"
    out.with_suffix(".json").write_text(json.dumps(res, indent=1) + "\n")

    L = ["# Test A, post-hoc: trellis against non-trellis", "",
         "Descriptive, computed 2026-12-07 after test A's verdict, for the write-up; not part of the decision rule. "
         "Script: `study/a_trellis_family.py`. Positive gap = the trellis side needs fewer bits per weight for the "
         "same KL. 90% intervals from a paired bootstrap over windows.", "",
         "## 1. Same toolkit: ik_llama.cpp `IQn_KT` (trellis) against `IQn_KS` (not trellis)", "",
         "Bits per weight the KS curve needs to reach each KT file's KL, minus the KT file's own. The KS curve has "
         "three points, so values between them are interpolated over wide steps; treat the size of the gaps as "
         "approximate and their sign and trend as the finding.", "",
         "| KT file (bpw) | KS file (bpw) | KL KT / KS, wiki | Gap, wiki | 90% interval | KL KT / KS, chat | Gap, chat | 90% interval |",
         "|---|---|---|---|---|---|---|---|"]
    for r in res["pairs"]:
        w, c = r["wiki"], r["chat"]
        L.append(f"| {r['kt']} ({r['kt_bpw']}) | {r['ks']} ({r['ks_bpw']}) | {w['kl_kt']:.4f} / {w['kl_ks']:.4f} | "
                 f"{fmt(w['gap_bpw'])} | {fmt(w['ci90'][0])} to {fmt(w['ci90'][1])} | "
                 f"{c['kl_kt']:.4f} / {c['kl_ks']:.4f} | {fmt(c['gap_bpw'])} | {fmt(c['ci90'][0])} to {fmt(c['ci90'][1])} |")
    L += ["", "## 2. Families: best trellis curve against best non-trellis curve", "",
          "At the KL of each measured bartowski level. EXL3 as published, with its 16-bit embedding.", "",
          "| Level (bpw) | Gap, wiki | 90% interval | Best trellis / other | Gap, chat | 90% interval | Best trellis / other |",
          "|---|---|---|---|---|---|---|"]
    for r in res["families"]:
        w, c = r["wiki"], r["chat"]
        L.append(f"| {r['level']} ({r['bpw']}) | {fmt(w['gap_bpw'])} | {fmt(w['ci90'][0])} to {fmt(w['ci90'][1])} | "
                 f"{w['best_trellis']} / {w['best_other']} | {fmt(c['gap_bpw'])} | {fmt(c['ci90'][0])} to "
                 f"{fmt(c['ci90'][1])} | {c['best_trellis']} / {c['best_other']} |")
    out.with_suffix(".md").write_text("\n".join(L) + "\n")
    print("\n".join(L))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
