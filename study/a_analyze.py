#!/usr/bin/env python3
"""Analyse test A of study/PROTOCOL.md: quality against size, and condition 1 of the decision rule.

  a_analyze.py [--raw results/raw] [--out study/results/test_a_quality] [--boot 2000]

Writes <out>.md, <out>.json and <out>_points.csv. Method, fixed before results (revised after review, see the
protocol's deviations log):

Size and quality
  - Size is text_gib: bytes of the tensors used for text generation (study/sizes.py), from the manifest, or from
    study/results/a_sizes.json for rows made locally. Bits per weight use the manifest's fixed parameter count.
  - Quality is mean KL against the bf16 reference, separately on WikiText-2 (16 windows) and on the chat text
    (the manifest's chat_text_windows, 12; sections kld_chat).
Validity
  - Controls: every engine that a decision curve uses must have a control row (8-bit class) with mean KL at most
    the manifest's control_max_kl (0.01), on both texts. An engine without a passing control is left out of the
    decision and listed; if that leaves no EXL3 curve or no other curve, the verdict is "open".
  - Missing chat KL: a decision curve with WikiText points but no chat points makes the chat verdict "open"
    instead of silently leaving the curve out (round-two review, R1 N1 / R2 item 1).
  - Rows whose token hash did not match the reference have no kld section; they are listed as excluded, not dropped
    silently.
Gap
  - Each curve keeps its Pareto points. The GiB a curve needs for the anchor's KL is read by linear interpolation of
    log(KL) against GiB between its two neighbouring points; no extrapolation.
  - EXL3 curves for the decision: exl3 and exl3-scp as measured in MLXL3. exl3-q8emb is reported, not used.
  - Gap = (GiB of the best other curve - GiB of the best EXL3 curve) x 8 / parameters, in bits per weight.
  - Uncertainty: paired bootstrap over windows (the same resampled windows for every row), 90% interval.
  - Per text: "holds" if the interval's low end is at least 0.5; "fails" if its high end is below 0.5;
    otherwise "inconclusive". The quality verdict is the worse of the two texts (fails < inconclusive < holds).
    Burden of proof sits with continuing on MLXL3, the option the author has a stake in, so "inconclusive" does
    not satisfy condition 1.
  - MoE check (study/a_moe.json): descriptive only. Stage 3's data already place EXL3 ahead of the one GGUF row, so
    it could never change a verdict (round-two review, R2 item 7).
Tasks
  - Rows: the anchor, the task candidate of the best EXL3 curve and of the best other curve (by GiB at the anchor's
    WikiText KL). run_a.py runs exactly these.
  - HumanEval and the MMLU sample, items paired, items with a server error in either row excluded.
  - Non-inferiority: EXL3 minus best other, combined pass rate; one-sided 90% lower bound of the paired
    difference must be above -5 points, with at least 250 paired items (else "open"). Otherwise condition 1's task
    part fails.
"""

from __future__ import annotations

import argparse
import csv
import json
import math
import random
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
GIB = 1024 ** 3
MAN = json.loads((HERE / "a_manifest.json").read_text())
PARAMS = MAN["params_non_embedding"]
TEXTS = {"wiki": "kld", "chat": "kld_chat"}
THRESH = 0.5
MARGIN = -0.05
ORDER = {"open": -1, "fails": 0, "inconclusive": 1, "holds": 2}
ENGINE_OF = {"mlxl3": "mlxl3", "llama": "llama", "ik": "ik", "nariq": "nariq", "mlx": "mlx", "exllamav3": "exllamav3"}


def raw_name(r: dict) -> str:
    """Result file of a row: engines sharing worker_llama carry EVAL_RUNTIME_TAG (run_a.py sets it)."""
    eng = {"ik": "llama-ik", "nariq": "llama-nariq"}.get(r["runtime"], r["runtime"])
    return f"{Path(r['path']).name}__{eng}.json"


def load_points(raw: Path) -> tuple[dict, list]:
    measured = {}
    sz = HERE / "results" / "a_sizes.json"
    if sz.exists():
        measured = json.loads(sz.read_text())
    pts, excluded = {}, []
    for r in MAN["rows"]:
        f = raw / raw_name(r)
        if not f.exists():
            continue
        d = json.loads(f.read_text())
        gib = measured.get(r["id"], {}).get("text_gib", r["text_gib"])
        p = {"id": r["id"], "curve": r["curve"], "runtime": r["runtime"], "control": r.get("control", False),
             "tasks": r.get("tasks"), "gib": gib, "bpw": gib * GIB * 8 / PARAMS,
             "ppl": (d.get("ppl") or {}).get("ppl")}
        for t, sec in TEXTS.items():
            k = d.get(sec) or {}
            p[t] = k.get("kld_mean")
            p[t + "_w"] = k.get("kld_window_means")
            p[t + "_p99"] = k.get("kld_p99")
            p[t + "_top1"] = k.get("top1_agree_with_ref")
        if p["wiki"] is None:
            excluded.append({"id": r["id"], "why": "no WikiText KL (load failed, or token hash did not match)"})
            continue
        pts[r["id"]] = p
    return pts, excluded


def pareto(points: list[dict], key: str) -> list[dict]:
    out = []
    for p in sorted((p for p in points if p.get(key) is not None), key=lambda p: p["gib"]):
        if not out or p[key] < out[-1][key]:
            out.append(p)
    return out


def gib_at(curve: list[dict], key: str, target: float) -> float | None:
    for a, b in zip(curve, curve[1:]):
        if a[key] >= target >= b[key]:
            la, lb, lt = math.log(a[key]), math.log(b[key]), math.log(target)
            return a["gib"] + (b["gib"] - a["gib"]) * (la - lt) / (la - lb) if la != lb else a["gib"]
    return None


def kl_at(curve: list[dict], key: str, gib: float) -> float | None:
    for a, b in zip(curve, curve[1:]):
        if a["gib"] <= gib <= b["gib"]:
            t = (gib - a["gib"]) / (b["gib"] - a["gib"]) if b["gib"] != a["gib"] else 0
            return math.exp(math.log(a[key]) + t * (math.log(b[key]) - math.log(a[key])))
    return None


def is_exl3(curve: str) -> bool:
    return curve in ("exl3", "exl3-sc", "exl3-scp")


CUDA_ONLY = {r["id"] for r in MAN["rows"] if r.get("machine") == "cuda"}


def decision_curves(pts: dict, void_runtimes: frozenset = frozenset()) -> dict[str, list[dict]]:
    """Curves that can decide: Mac-measured, not controls, from engines whose control passed. A curve measured only
    on CUDA (SCP EXL3; NariQ if its Metal path fails and it is moved to machine "cuda") is reported, not used."""
    out = {}
    for p in pts.values():
        if p["control"] or p["curve"] in MAN.get("decision_curves_exclude", []) or p["id"] in CUDA_ONLY:
            continue
        if p["runtime"] in void_runtimes:
            continue
        if (is_exl3(p["curve"]) and p["runtime"] != "mlxl3") or p["curve"] == "exl3-crosscheck":
            continue
        out.setdefault(p["curve"], []).append(p)
    return out


def need_interval(curve: list[dict], key: str, target: float) -> tuple[float, float] | None:
    """GiB a curve needs to reach `target` KL, as an interval: interpolated (g, g) when two points bracket it;
    (0, smallest size) when every point is better; (largest size, inf) when every point is worse. Reported as the
    strict bounds; the decision uses need_available."""
    par = pareto(curve, key)
    if not par:
        return None
    g = gib_at(par, key, target)
    if g is not None:
        return (g, g)
    if all(p[key] <= target for p in par):
        return (0.0, min(p["gib"] for p in par))
    return (max(p["gib"] for p in par), math.inf)


def need_available(iv: tuple[float, float] | None) -> float | None:
    """The size at which an available file of the curve reaches the target (revised 2026-12-05, deviations log):
    interpolated when bracketed; the smallest file's size when every file already beats the target (it exists and
    delivers that quality; dropping such a curve, as before, removed the strongest competitors); none when no file
    reaches the target (the format offers no file of that quality)."""
    if iv is None or not math.isfinite(iv[1]):
        return None
    return iv[1]


def gap_for(curves: dict, key: str, anchor_kl: float):
    """Returns (gap, strict lower bound, strict upper bound, intervals, best EXL3 curve, best other curve), in bits
    per weight. gap compares the best available files (need_available); the strict bounds say how far a curve's
    missing smaller or larger files could move it, and are reported only."""
    need = {c: need_interval(ps, key, anchor_kl) for c, ps in curves.items()}
    scale = GIB * 8 / PARAMS
    avail = {c: need_available(v) for c, v in need.items()}
    ex = {c: v for c, v in avail.items() if is_exl3(c) and v is not None}
    ot = {c: v for c, v in avail.items() if not is_exl3(c) and v is not None}
    if not ex or not ot:
        return None, None, None, need, None, None
    ce, co = min(ex, key=ex.get), min(ot, key=ot.get)
    gap = (ot[co] - ex[ce]) * scale
    exi = [v for c, v in need.items() if is_exl3(c) and v is not None]
    oti = [v for c, v in need.items() if not is_exl3(c) and v is not None]
    lower = (min(v[0] for v in oti) - min(v[1] for v in exi)) * scale
    up_o = min(v[1] for v in oti)
    upper = (up_o - min(v[0] for v in exi)) * scale if math.isfinite(up_o) else math.inf
    return gap, lower, upper, need, ce, co


WINDOWS = {"wiki": 16, "chat": None}  # chat: the manifest's chat_text_windows


def bootstrap(pts: dict, text: str, anchor_id: str, n: int, void: frozenset,
              seed: int = 20261130) -> tuple[list[float], int, list[str]]:
    """Paired bootstrap over windows. Rows without exactly the expected number of window means are left out and
    listed (a row with one window would collapse the interval; round-two review, R1 M2). Returns the gaps, the number
    of replicates dropped because a gap could not be computed, and the rows left out."""
    wkey = text + "_w"
    W = WINDOWS[text] or MAN["chat_text_windows"]
    rows = [p for p in pts.values() if p.get(wkey) and len(p[wkey]) == W]
    bad = [p["id"] for p in pts.values() if p.get(text) is not None and (not p.get(wkey) or len(p[wkey]) != W)]
    if anchor_id not in {p["id"] for p in rows}:
        return [], 0, bad
    rng = random.Random(seed)
    gaps, dropped = [], 0
    for _ in range(n):
        idx = [rng.randrange(W) for _ in range(W)]
        bp = {}
        for p in rows:
            q = dict(p)
            q[text] = sum(p[wkey][i] for i in idx) / W
            bp[p["id"]] = q
        g, *_ = gap_for(decision_curves(bp, void), text, bp[anchor_id][text])
        if g is None:
            dropped += 1
        else:
            gaps.append(g)
    return gaps, dropped, bad


def verdict_from(lo: float | None, hi: float | None) -> str:
    if lo is None:
        return "open"
    return "holds" if lo >= THRESH else "fails" if hi < THRESH else "inconclusive"


def ci(boots: list[float]) -> tuple[float | None, float | None]:
    if not boots:
        return None, None
    b = sorted(boots)
    return b[int(0.05 * len(b))], b[int(0.95 * len(b)) - 1]


def controls(pts: dict, used_runtimes: set[str]) -> dict:
    lim = MAN.get("control_max_kl", 0.01)
    res = {}
    for rt in sorted(used_runtimes):
        cs = [p for p in pts.values() if p["control"] and p["runtime"] == rt]
        ok = [p for p in cs if p["wiki"] is not None and p["wiki"] <= lim and (p["chat"] is None or p["chat"] <= lim)]
        res[rt] = {"rows": [p["id"] for p in cs], "pass": bool(ok),
                   "kl": {p["id"]: (p["wiki"], p["chat"]) for p in cs}}
    return res


def moe_check() -> dict:
    m = json.loads((HERE / "a_moe.json").read_text())
    raw = ROOT / "results" / "raw"
    pts = []
    for r in m["rows"]:
        f = raw / r["raw"]
        if f.exists():
            k = json.loads(f.read_text()).get("kld") or {}
            if "kld_mean" in k:
                pts.append({"id": r["id"], "curve": r["curve"], "gib": r["text_gib"], "wiki": k["kld_mean"]})
    ex = pareto([p for p in pts if p["curve"] == "exl3"], "wiki")
    gg = [p for p in pts if p["curve"] == "gguf"]
    if not ex or not gg:
        return {"state": "missing data", "points": pts}
    g = gg[0]
    e = kl_at(ex, "wiki", g["gib"])
    return {"state": "ahead" if e is not None and e < g["wiki"] else ("not ahead" if e is not None else "no overlap"),
            "exl3_kl_at_gguf_size": e, "gguf": g, "points": pts}


def paired(a: dict, b: dict) -> dict:
    keys = [k for k in sorted(set(a) & set(b)) if not a[k].get("error") and not b[k].get("error")]
    d = [(1 if a[k].get("ok") else 0) - (1 if b[k].get("ok") else 0) for k in keys]
    n = len(d)
    if not n:
        return {"items": 0}
    mean = sum(d) / n
    sd = math.sqrt(sum((x - mean) ** 2 for x in d) / (n - 1)) if n > 1 else 0.0
    lo = mean - 1.2816 * sd / math.sqrt(n)
    return {"items": n, "a_pass": sum(1 for k in keys if a[k].get("ok")), "b_pass": sum(1 for k in keys if b[k].get("ok")),
            "diff": round(mean, 4), "lower_90": round(lo, 4)}


def tasks_rows(level: str, best_ex: str | None, best_ot: str | None) -> list[str]:
    """The task-test rows for the decision point that holds: its anchor, and the candidate rows (nearest the anchor's
    size) of the best EXL3 curve and the best other curve at that point."""
    cand = {r["curve"]: r["id"] for r in MAN["rows"] if level in r.get("candidate_for", [])}
    out = [MAN["anchors"][level]]
    for c in (best_ex, best_ot):
        if c and cand.get(c) and cand[c] not in out:
            out.append(cand[c])
    return out


def task_part(raw: Path, ex_row: str | None, ot_row: str | None) -> dict:
    if not ex_row or not ot_row:
        return {"state": "open", "why": "rows not chosen yet"}
    ga, gb = raw / f"gate__A-{ex_row}.json", raw / f"gate__A-{ot_row}.json"
    if not ga.exists() or not gb.exists():
        return {"state": "open", "why": f"task results missing for {ex_row} or {ot_row}"}
    A, B = json.loads(ga.read_text()), json.loads(gb.read_text())
    both = {}
    for t in ("humaneval", "mmlu"):
        both.update({f"{t}:{k}": v for k, v in (A.get(t) or {}).items()})
    other = {}
    for t in ("humaneval", "mmlu"):
        other.update({f"{t}:{k}": v for k, v in (B.get(t) or {}).items()})
    comb = paired(both, other)
    per = {t: paired(A.get(t) or {}, B.get(t) or {}) for t in ("humaneval", "mmlu")}
    state = ("open" if comb.get("items", 0) < 250 else
             "non-inferior" if comb["lower_90"] > MARGIN else "not shown non-inferior")
    return {"state": state, "exl3_row": ex_row, "other_row": ot_row, "combined": comb, "per_task": per}


def quality_at(pts: dict, curves: dict, anchor_id: str, n_boot: int, void: frozenset) -> dict:
    """Gap per text at one decision point, with its interval and verdict; the worse text decides."""
    texts = {}
    for t in TEXTS:
        anc = pts.get(anchor_id, {}).get(t)
        if anc is None:
            texts[t] = {"state": "open", "why": f"{anchor_id} not measured"}
            continue
        missing = sorted(c for c, ps in curves.items() if any(p.get("wiki") is not None for p in ps)
                         and not any(p.get(t) is not None for p in ps))
        g, g_lo, g_up, need, ce, co = gap_for(curves, t, anc)
        boots, dropped, bad_w = bootstrap(pts, t, anchor_id, n_boot, void)
        lo, hi = ci(boots)
        state = "open" if (g is None or missing) else verdict_from(lo, hi)
        texts[t] = {"anchor_kl": anc, "gap_bpw": g, "ci90": [lo, hi],
                    "strict_bounds_bpw": [g_lo, g_up if g_up is None or math.isfinite(g_up) else "inf"],
                    "boot_n": len(boots), "boot_dropped": dropped, "rows_without_full_windows": bad_w,
                    "curves_missing_this_text": missing, "best_exl3": ce, "best_other": co,
                    "gib_needed": {c: (None if v is None else [round(v[0], 3), round(v[1], 3) if math.isfinite(v[1]) else "inf"])
                                   for c, v in need.items()},
                    "state": state}
    state = min((texts[t]["state"] for t in TEXTS), key=lambda s: ORDER.get(s, -1))
    best = {"exl3": texts.get("wiki", {}).get("best_exl3"), "other": texts.get("wiki", {}).get("best_other")}
    return {"anchor": anchor_id, "texts": texts, "state": state, "best": best}


def analyse(raw: Path, out: Path, n_boot: int) -> dict:
    pts, excluded = load_points(raw)
    used_rt = {p["runtime"] for ps in decision_curves(pts).values() for p in ps}
    ctl = controls(pts, used_rt)
    bad_ctl = [rt for rt, c in ctl.items() if not c["pass"]]
    void = frozenset(bad_ctl)
    curves = decision_curves(pts, void)
    levels = {k: quality_at(pts, curves, rid, n_boot, void) for k, rid in MAN["anchors"].items()}

    # Descriptive gap profile (declared 2026-12-03, before any gap was computed): EXL3's advantage at every
    # bartowski quality level from IQ2_XXS to Q6_K. Not part of the decision.
    profile = []
    for rid in MAN.get("profile_levels", []):
        if rid not in pts:
            profile.append({"level": rid, "state": "not measured"})
            continue
        row = {"level": rid, "gib": pts[rid]["gib"], "bpw": round(pts[rid]["bpw"], 2)}
        for t in TEXTS:
            if pts[rid].get(t) is None:
                continue
            g, g_lo, g_up, need, ce, co = gap_for(curves, t, pts[rid][t])
            boots, _, _ = bootstrap(pts, t, rid, max(200, n_boot // 4), void)
            lo, hi = ci(boots)
            row[t] = {"gap_bpw": g, "strict_bounds_bpw": [g_lo, g_up if g_up is None or math.isfinite(g_up) else "inf"],
                      "best_exl3": ce, "best_other": co, "ci90": [lo, hi] if boots else None}
        profile.append(row)

    xc = {}
    if "xcheck-exl3-3.00" in pts and "exl3-3.00" in pts:
        a, b = pts["exl3-3.00"]["wiki"], pts["xcheck-exl3-3.00"]["wiki"]
        xc = {"mlxl3": a, "exllamav3": b, "diff": b - a, "pass": abs(b - a) <= 0.005}
    moe = moe_check()  # descriptive only

    # Condition 1 (revised 2026-12-03): holds at the IQ3_XXS point, or holds at the IQ2_XXS point only, in which
    # case test F becomes mandatory and decides. The task part is run at the point that holds.
    q3, q2 = levels["q3"]["state"], levels["q2"]["state"]
    if q3 == "holds":
        path = "q3"
    elif q2 == "holds":
        path = "q2"
    else:
        path = None
    if path:
        best = levels[path]["best"]
        trows = tasks_rows(path, best["exl3"], best["other"])
        cand = {r["curve"]: r["id"] for r in MAN["rows"] if path in r.get("candidate_for", [])}
        tp = task_part(raw, cand.get(best["exl3"]), cand.get(best["other"]))
        if tp["state"] == "non-inferior":
            cond1 = "holds" if path == "q3" else "holds at about 2.6 bits only: test F is mandatory and decides"
        else:
            cond1 = "open" if tp["state"] == "open" else "fails on tasks"
    else:
        trows, tp = [], {"state": "not run", "why": "neither decision point holds"}
        cond1 = "open" if "open" in (q3, q2) else ("fails" if (q3, q2) == ("fails", "fails") else "inconclusive")
    res = {"condition_1": cond1, "decision_point": path, "levels": levels, "profile": profile, "moe_check": moe,
           "controls": ctl, "crosscheck": xc or {"state": "not run"}, "controls_failing": bad_ctl,
           "task_rows": trows, "task_part": tp, "excluded": excluded, "points": list(pts.values())}
    out.parent.mkdir(parents=True, exist_ok=True)
    out.with_suffix(".json").write_text(json.dumps(res, indent=1, default=str) + "\n")
    with open(f"{out}_points.csv", "w", newline="") as f:
        cols = ["id", "curve", "runtime", "control", "gib", "bpw", "wiki", "wiki_p99", "wiki_top1", "chat", "ppl"]
        w = csv.DictWriter(f, fieldnames=cols, extrasaction="ignore")
        w.writeheader()
        w.writerows(sorted(pts.values(), key=lambda p: (p["curve"], p["gib"])))
    write_md(res, out.with_suffix(".md"))
    return res


def write_md(res: dict, path: Path) -> None:
    f = lambda x, n=4: "" if x is None else f"{x:.{n}f}"  # noqa: E731
    L = ["# Test A: quality against size, Qwen3.8-27B", "",
         f"Generated by `study/a_analyze.py`. **Condition 1: {res['condition_1']}** "
         f"(decided at: {res['decision_point'] or 'neither point'}; task part: {res['task_part']['state']}).", ""]
    if res["controls_failing"]:
        L += [f"Controls failing or missing for: {', '.join(res['controls_failing'])}. Their rows are left out of the "
              "decision.", ""]
    for k, lv in res["levels"].items():
        L += [f"## Decision point {k}: the KL of {lv['anchor']} (verdict: {lv['state']})", "",
              "| Text | Anchor KL | Gap (bpw) | 90% interval | Best EXL3 | Best other | Verdict |", "|---|---|---|---|---|---|---|"]
        for t, v in lv["texts"].items():
            ci = v.get("ci90") or [None, None]
            b = v.get("strict_bounds_bpw") or [None, None]
            gtxt = f(v.get("gap_bpw"), 3) + ("" if b[0] is None or (b[0] == b[1]) else
                   f" (strict bounds {f(b[0], 3)} to {b[1] if isinstance(b[1], str) else f(b[1], 3)})")
            L.append(f"| {t} | {f(v.get('anchor_kl'))} | {gtxt} | {f(ci[0], 3)} to {f(ci[1], 3)} "
                     f"({v.get('boot_n')} replicates, {v.get('boot_dropped')} dropped) | "
                     f"{v.get('best_exl3')} | {v.get('best_other')} | {v['state']} |")
        L += ["", "How each curve enters (GiB it needs to reach the point's KL): a single number is interpolated; "
              "\"≤ x\" means every file already beats the point, so the curve competes at its smallest file; "
              "\"> x\" means no file reaches it, so the curve is out at this point.", "",
              "| Curve | " + " | ".join(lv["texts"]) + " |", "|---|" + "---|" * len(lv["texts"])]
        curves_here = sorted({c for v in lv["texts"].values() for c in (v.get("gib_needed") or {})})
        for c in curves_here:
            cells = []
            for v in lv["texts"].values():
                iv = (v.get("gib_needed") or {}).get(c)
                if iv is None:
                    cells.append("no points")
                elif iv[1] == "inf":
                    cells.append(f"> {iv[0]:.2f} (out)")
                elif iv[0] == 0.0:
                    cells.append(f"≤ {iv[1]:.2f} (smallest file)")
                else:
                    cells.append(f"{iv[0]:.2f}")
            L.append(f"| {c} | " + " | ".join(cells) + " |")
        for t, v in lv["texts"].items():
            if v.get("curves_missing_this_text"):
                L.append(f"\n{t}: no KL for curves {', '.join(v['curves_missing_this_text'])}, so this verdict is open.")
            if v.get("rows_without_full_windows"):
                L.append(f"\n{t}: rows without the full set of window means, left out of the interval: "
                         f"{', '.join(v['rows_without_full_windows'])}.")
        L.append("")
    L += ["## Gap profile (descriptive)", "",
          "EXL3's advantage at each bartowski quality level, in bits per weight; positive means EXL3 needs fewer.", "",
          "| Level | GiB | bpw | Gap, wiki | 90% interval | Gap, chat | 90% interval |", "|---|---|---|---|---|---|---|"]
    for r in res["profile"]:
        if "gib" not in r:
            L.append(f"| {r['level']} | | | not measured | | | |")
            continue
        w, c = r.get("wiki") or {}, r.get("chat") or {}
        wc, cc = w.get("ci90") or [None, None], c.get("ci90") or [None, None]
        gw = lambda d: f(d.get("gap_bpw"), 3)  # noqa: E731
        L.append(f"| {r['level']} | {f(r['gib'], 2)} | {r['bpw']} | {gw(w)} | {f(wc[0], 3)} to {f(wc[1], 3)} | "
                 f"{gw(c)} | {f(cc[0], 3)} to {f(cc[1], 3)} |")
    m = res["moe_check"]
    xc = res["crosscheck"]
    xs = (f"MLXL3 {xc['mlxl3']:.4f}, exllamav3 {xc['exllamav3']:.4f}, " + ("same within 0.005" if xc["pass"] else
          "differ by more than 0.005: MLXL3's engine, not the format, accounts for part of EXL3's KL")) if "pass" in xc else "not run"
    L += ["", f"MoE check (Qwen3.6-35B-A3B, descriptive): {m['state']}.", f"Format vs engine (exl3-3.00 in MLXL3 and in exllamav3): {xs}.",
          "", "## Points", "",
          "| Row | Curve | Engine | Text GiB | bpw | KL wiki | p99 | top-1 | KL chat | PPL |", "|---|---|---|---|---|---|---|---|---|---|"]
    for p in sorted(res["points"], key=lambda p: (p["curve"], p["gib"])):
        L.append(f"| {p['id']}{' (control)' if p['control'] else ''} | {p['curve']} | {p['runtime']} | {f(p['gib'], 2)} | "
                 f"{f(p['bpw'], 2)} | {f(p['wiki'])} | {f(p['wiki_p99'], 3)} | {f(p['wiki_top1'], 3)} | {f(p['chat'])} | {f(p['ppl'], 3)} |")
    if res["excluded"]:
        L += ["", "Excluded: " + "; ".join(f"{e['id']} ({e['why']})" for e in res["excluded"])]
    tp = res["task_part"]
    L += ["", "## Task tests", "", f"Rows: {', '.join(res['task_rows']) or 'none'}. State: {tp['state']}."]
    if tp.get("combined"):
        c = tp["combined"]
        L.append(f"Combined HumanEval + MMLU, {c['items']} paired items: EXL3 {c['a_pass']}, other {c['b_pass']}, "
                 f"difference {c['diff']:+.3f}, one-sided 90% lower bound {c['lower_90']:+.3f} (margin {MARGIN:+.2f}).")
    path.write_text("\n".join(L) + "\n")


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--raw", type=Path, default=ROOT / "results" / "raw")
    ap.add_argument("--out", type=Path, default=HERE / "results" / "test_a_quality")
    ap.add_argument("--boot", type=int, default=2000)
    a = ap.parse_args()
    res = analyse(a.raw, a.out, a.boot)
    print("condition 1:", res["condition_1"], "| decided at:", res["decision_point"], "| tasks:", res["task_part"]["state"])
    for k, lv in res["levels"].items():
        for t, v in lv["texts"].items():
            print(k, t, v.get("state"), "gap", v.get("gap_bpw"), "ci", v.get("ci90"), v.get("best_exl3"), v.get("best_other"))
    print("task rows:", res["task_rows"], "| MoE:", res["moe_check"]["state"])
    return 0


if __name__ == "__main__":
    import sys
    sys.exit(main())
