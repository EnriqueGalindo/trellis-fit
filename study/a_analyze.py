#!/usr/bin/env python3
"""Analyse test A of study/PROTOCOL.md: quality against size, and condition 1 of the decision rule.

  a_analyze.py [--raw results/raw] [--out study/results/test_a_quality]

Reads every manifest row's result file and writes <out>.md (tables and the condition-1 verdict), <out>.json and
<out>_points.csv (one row per measured point, for charts).

Method, fixed before results:
  - Size is the measured weights_gib. Quality is mean KL against the bf16 reference on WikiText-2.
  - Each curve (exl3, gguf, gguf-ud, gguf-kt, mlx) keeps its Pareto points: larger files must have lower KL.
  - The GiB a curve needs to reach a KL target is read by linear interpolation of log(KL) against GiB between its
    two neighbouring points. A target outside a curve's measured range gives no figure for that curve.
  - Targets: the KL of the GGUF IQ3_XXS row and of the GGUF Q4_K_M row (the manifest's anchors).
  - EXL3 with 8-bit embeddings: the measured EXL3 curve shifted left by the embedding saving, which is measured on
    the exl3-3.00 / exl3-3.00-q8emb pair. The shifted curve is used only if that pair's KL differs by no more than
    the noise threshold (0.005).
  - Gap = (GiB needed by the best non-EXL3 curve - GiB needed by the best EXL3 curve) x 8 / parameters, in bits per
    weight. Condition 1, quality part: gap >= 0.5 at the IQ3_XXS target.
  - Task part: every pair of task rows (EXL3 row vs each other row) is compared item by item on HumanEval and the
    MMLU sample with an exact McNemar test. Condition 1 fails if EXL3 is worse at p < 0.05 on either.
"""

from __future__ import annotations

import argparse
import csv
import json
import math
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
GIB = 1024 ** 3
NOISE = 0.005
MAN = json.loads((HERE / "a_manifest.json").read_text())
PARAMS = MAN["params_non_embedding"]


def load_points(raw: Path) -> dict[str, dict]:
    pts = {}
    for r in MAN["rows"]:
        eng = "llama" if r["runtime"] == "ik" else r["runtime"]
        f = raw / f"{Path(r['path']).name}__{eng}.json"
        if not f.exists():
            continue
        d = json.loads(f.read_text())
        k = d.get("kld") or {}
        if "kld_mean" not in k:
            continue
        pts[r["id"]] = {"id": r["id"], "curve": r["curve"], "extra": r["extra"], "gib": d["weights_gib"],
                        "bpw_file": d["weights_gib"] * GIB * 8 / PARAMS, "kl": k["kld_mean"],
                        "kl_p99": k.get("kld_p99"), "top1": k.get("top1_agree_with_ref"),
                        "ppl": (d.get("ppl") or {}).get("ppl"), "kl_code": (d.get("kld_code") or {}).get("kld_mean")}
    return pts


def pareto(points: list[dict]) -> list[dict]:
    out = []
    for p in sorted(points, key=lambda p: p["gib"]):
        if not out or p["kl"] < out[-1]["kl"]:
            out.append(p)
    return out


def gib_at(curve: list[dict], target: float) -> float | None:
    for a, b in zip(curve, curve[1:]):
        if a["kl"] >= target >= b["kl"]:
            la, lb, lt = math.log(a["kl"]), math.log(b["kl"]), math.log(target)
            return a["gib"] + (b["gib"] - a["gib"]) * (la - lt) / (la - lb) if la != lb else a["gib"]
    if curve and curve[0]["kl"] <= target and abs(curve[0]["kl"] - target) < 1e-12:
        return curve[0]["gib"]
    return None


def mcnemar(a: dict, b: dict) -> dict:
    keys = sorted(set(a) & set(b))
    only_a = sum(1 for k in keys if a[k].get("ok") and not b[k].get("ok"))
    only_b = sum(1 for k in keys if b[k].get("ok") and not a[k].get("ok"))
    n, lo = only_a + only_b, min(only_a, only_b)
    p = min(1.0, 2 * sum(math.comb(n, i) for i in range(lo + 1)) / 2 ** n) if n else 1.0
    return {"items": len(keys), "a_pass": sum(1 for k in keys if a[k].get("ok")),
            "b_pass": sum(1 for k in keys if b[k].get("ok")), "only_a": only_a, "only_b": only_b, "p": round(p, 4)}


def analyse(raw: Path, out: Path) -> dict:
    pts = load_points(raw)
    curves: dict[str, list[dict]] = {}
    for p in pts.values():
        if not p["extra"] and p["curve"] != "exl3-q8emb":
            curves.setdefault(p["curve"], []).append(p)
    curves = {c: pareto(v) for c, v in curves.items()}

    shift_note = "not measured"
    if "exl3-3.00" in pts and "exl3-3.00-q8emb" in pts and "exl3" in curves:
        a, b = pts["exl3-3.00"], pts["exl3-3.00-q8emb"]
        shift = a["gib"] - b["gib"]
        if abs(a["kl"] - b["kl"]) <= NOISE:
            curves["exl3-q8emb"] = [dict(p, gib=p["gib"] - shift, id=p["id"] + "-q8emb(shifted)") for p in curves["exl3"]]
            shift_note = f"used: saves {shift:.2f} GiB, KL {a['kl']:.4f} -> {b['kl']:.4f}"
        else:
            shift_note = f"not used: KL changed {a['kl']:.4f} -> {b['kl']:.4f}, beyond {NOISE}"

    anchors = {name: pts.get(rid) for name, rid in MAN["anchors"].items()}
    targets = {}
    for name, anc in anchors.items():
        if not anc:
            targets[name] = {"anchor": MAN["anchors"][name], "kl": None}
            continue
        need = {c: gib_at(v, anc["kl"]) for c, v in curves.items()}
        ex = [g for c, g in need.items() if c.startswith("exl3") and g is not None]
        ot = [(g, c) for c, g in need.items() if not c.startswith("exl3") and g is not None]
        gap = None
        if ex and ot:
            gap = (min(ot)[0] - min(ex)) * GIB * 8 / PARAMS
        targets[name] = {"anchor": MAN["anchors"][name], "kl": anc["kl"],
                         "gib_needed": {c: (round(g, 2) if g is not None else None) for c, g in need.items()},
                         "best_other": min(ot)[1] if ot else None,
                         "gap_bpw": round(gap, 3) if gap is not None else None}

    task_rows = [r["id"] for r in MAN["rows"] if r.get("tasks") == "tier1"]
    gates = {}
    for rid in task_rows:
        f = raw / f"gate__A-{rid}.json"
        if f.exists():
            gates[rid] = json.loads(f.read_text())
    pairs = []
    for e in [r for r in gates if r.startswith("exl3")]:
        for o in [r for r in gates if not r.startswith("exl3")]:
            for task in ("humaneval", "mmlu"):
                if task in gates[e] and task in gates[o]:
                    pairs.append({"exl3": e, "other": o, "task": task, **mcnemar(gates[e][task], gates[o][task])})
    worse = [p for p in pairs if p["only_b"] > p["only_a"] and p["p"] < 0.05]

    q3 = targets.get("q3", {})
    if q3.get("gap_bpw") is None:
        verdict = "open: the IQ3_XXS-level gap could not be computed yet"
    elif q3["gap_bpw"] >= 0.5 and not worse:
        verdict = "holds: EXL3 saves at least 0.5 bits per weight at the IQ3_XXS level, and no task test is worse"
    elif q3["gap_bpw"] >= 0.5:
        verdict = "fails on tasks: the KL gap is there, but EXL3 is worse on a task test"
    else:
        verdict = f"fails: EXL3 saves {q3['gap_bpw']:.2f} bits per weight at the IQ3_XXS level, under 0.5"

    res = {"verdict_condition_1": verdict, "targets": targets, "embedding_shift": shift_note,
           "task_pairs": pairs, "curves": {c: [p["id"] for p in v] for c, v in curves.items()},
           "points": list(pts.values())}
    out.with_suffix(".json").write_text(json.dumps(res, indent=1) + "\n")
    with open(f"{out}_points.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=["id", "curve", "extra", "gib", "bpw_file", "kl", "kl_p99", "top1", "ppl", "kl_code"])
        w.writeheader()
        w.writerows(sorted(pts.values(), key=lambda p: (p["curve"], p["gib"])))
    write_md(res, out.with_suffix(".md"))
    return res


def write_md(res: dict, path: Path) -> None:
    L = ["# Test A: quality against size, Qwen3.8-27B", "",
         f"Generated by `study/a_analyze.py`. Condition 1 of the decision rule: **{res['verdict_condition_1']}**.", "",
         "## Measured points", "",
         "| Row | Curve | GiB | bpw of file | KL mean | KL p99 | Top-1 | PPL | KL on code |", "|---|---|---|---|---|---|---|---|---|"]
    f = lambda x, n=4: "" if x is None else f"{x:.{n}f}"  # noqa: E731
    for p in sorted(res["points"], key=lambda p: (p["curve"], p["gib"])):
        L.append(f"| {p['id']}{' (extra)' if p['extra'] else ''} | {p['curve']} | {f(p['gib'], 2)} | {f(p['bpw_file'], 2)} | "
                 f"{f(p['kl'])} | {f(p['kl_p99'], 3)} | {f(p['top1'], 3)} | {f(p['ppl'], 3)} | {f(p['kl_code'])} |")
    L += ["", "## GiB needed to match each anchor's KL", "",
          f"EXL3 with 8-bit embeddings: {res['embedding_shift']}.", ""]
    for name, t in res["targets"].items():
        L.append(f"**{name} ({t['anchor']}, KL {f(t.get('kl'))})**: gap {t.get('gap_bpw')} bits per weight in EXL3's favour"
                 f" (best other curve: {t.get('best_other')}).")
        L.append("")
        for c, g in (t.get("gib_needed") or {}).items():
            L.append(f"- {c}: {g if g is not None else 'outside its measured range'} GiB")
        L.append("")
    L += ["## Task tests, item by item", "", "| EXL3 row | Other row | Task | EXL3 passed | Other passed | Only EXL3 | Only other | p |",
          "|---|---|---|---|---|---|---|---|"]
    for p in res["task_pairs"]:
        L.append(f"| {p['exl3']} | {p['other']} | {p['task']} | {p['a_pass']} | {p['b_pass']} | {p['only_a']} | {p['only_b']} | {p['p']} |")
    path.write_text("\n".join(L) + "\n")


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--raw", type=Path, default=ROOT / "results" / "raw")
    ap.add_argument("--out", type=Path, default=HERE / "results" / "test_a_quality")
    a = ap.parse_args()
    res = analyse(a.raw, a.out)
    print(res["verdict_condition_1"])
    for name, t in res["targets"].items():
        print(name, t.get("kl"), t.get("gib_needed"), "gap", t.get("gap_bpw"))
    return 0


if __name__ == "__main__":
    import sys
    sys.exit(main())
