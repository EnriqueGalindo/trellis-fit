#!/usr/bin/env python3
"""Analyze study/results/b_warm_speed.jsonl using exact formulas in study/PROTOCOL_WARM.md.

Usage:
  python3 study/warm_analyze.py [--in PATH] [--markdown]
  python3 study/warm_analyze.py --self-test
"""

from __future__ import annotations

import argparse
import json
import statistics
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
DEFAULT_IN = HERE / "results" / "b_warm_speed.jsonl"
MAIN_STACKS = {"mlx", "llama"}
NON_MAIN_STACKS = {"mlxl3", "nariq", "ik"}


def median(xs):
    vals = [x for x in xs if x is not None]
    return statistics.median(vals) if vals else None


def ols_overhead_and_rate(points: list[tuple[float, float]]) -> tuple[float | None, float | None]:
    """Fit ttft_s = t_overhead_s + delta_tokens * slope via ordinary least squares."""
    if len(points) < 2:
        return None, None
    xs = [p[0] for p in points]
    ys = [p[1] for p in points]
    mx = sum(xs) / len(xs)
    my = sum(ys) / len(ys)
    denom = sum((x - mx) ** 2 for x in xs)
    if denom <= 0:
        return None, None
    slope = sum((x - mx) * (y - my) for x, y in zip(xs, ys)) / denom
    intercept = my - slope * mx
    rate = (1.0 / slope) if slope > 0 else None
    return round(intercept, 3), (round(rate, 1) if rate is not None else None)


def classify_ratio(ttft_ratio: float | None, cached_frac: float | None = None, turn35_ratio: float | None = None) -> str:
    if ttft_ratio is None:
        return "unknown"
    is_tail = ttft_ratio <= 0.05 or (cached_frac is not None and cached_frac >= 0.95)
    if is_tail and (turn35_ratio is None or turn35_ratio <= 0.12):
        return "tail_hit"
    if ttft_ratio <= 0.50:
        return "partial_or_checkpoint"
    return "miss"


def analyze_session(sess: dict) -> dict:
    by_t = {t["turn_idx"]: t for t in sess.get("turns", [])}
    t1, t6 = by_t.get(1), by_t.get(6)
    if not t1 or not t6 or not t1.get("prompt_tokens") or not t6.get("prompt_tokens"):
        return {"error": "missing turn 1 or 6"}
    p1, p6 = t1["prompt_tokens"], t6["prompt_tokens"]
    r1 = p1 / t1["ttft_s"] if t1["ttft_s"] else 0.0
    r6 = p6 / t6["ttft_s"] if t6["ttft_s"] else 0.0
    cold_rate = 0.5 * (r1 + r6)

    def interp_rate(p: float) -> float:
        if p6 == p1:
            return cold_rate
        alpha = max(0.0, min(1.0, (p - p1) / (p6 - p1)))
        return r1 + alpha * (r6 - r1)

    turn_metrics = {}
    ols_pts = []
    for k in (2, 3, 4, 5, 7, 8):
        tk = by_t.get(k)
        if not tk or not tk.get("prompt_tokens"):
            continue
        pk = tk["prompt_tokens"]
        exp_d = tk.get("expected_delta_tokens") or 0
        # Exact delta when turn appends to prior turn
        if k in (2, 3, 4, 5) and (k - 1) in by_t and by_t[k - 1].get("prompt_tokens"):
            actual_d = pk - by_t[k - 1]["prompt_tokens"]
        elif k == 7:
            actual_d = pk - p1
        else:
            actual_d = exp_d
        scaled_cold_ttft = t6["ttft_s"] * (pk / p6)
        ttft_ratio = tk["ttft_s"] / scaled_cold_ttft if scaled_cold_ttft > 0 else None
        reused_est = max(0.0, pk - tk["ttft_s"] * cold_rate)
        denom_prefix = max(1, pk - actual_d)
        avoided_frac = min(1.0, reused_est / denom_prefix)
        ct = tk.get("cached_tokens")
        if ct is None and tk.get("cache_n") is not None:
            ct = tk.get("cache_n")
        cached_frac = (ct / denom_prefix) if ct is not None else None
        eval_tps = ((pk - ct) / tk["ttft_s"]) if (ct is not None and tk["ttft_s"] > 0) else None
        if k in (2, 3, 4, 5) and actual_d > 0:
            ols_pts.append((float(actual_d), float(tk["ttft_s"])))
        turn_metrics[k] = {
            "prompt_tokens": pk,
            "actual_delta": actual_d,
            "cached_tokens": ct,
            "ttft_s": tk["ttft_s"],
            "decode_tps": tk["decode_tps"],
            "ttft_ratio": round(ttft_ratio, 4) if ttft_ratio is not None else None,
            "avoided_frac": round(avoided_frac, 4),
            "cached_frac": round(cached_frac, 4) if cached_frac is not None else None,
            "evaluated_prefill_tps": round(eval_tps, 1) if eval_tps is not None else None,
            "needle_hit": tk.get("needle_hit"),
        }

    overhead_s, marginal_tps = ols_overhead_and_rate(ols_pts)

    def norm_turn(tk: dict, gen: int) -> float | None:
        if not tk.get("decode_tps") or tk["decode_tps"] <= 0:
            return None
        return tk["ttft_s"] + gen / tk["decode_tps"]

    d1 = t1.get("decode_tps") or 0.0
    t_cold_1_256 = (p1 / r1 + 256 / d1) if r1 > 0 and d1 > 0 else None
    t_cold_1_1000 = (p1 / r1 + 1000 / d1) if r1 > 0 and d1 > 0 else None
    warm_5_norm = [norm_turn(by_t[k], 256) for k in (1, 2, 3, 4, 5) if k in by_t]
    warm_session_5t_s = sum(warm_5_norm) if len(warm_5_norm) == 5 and all(x is not None for x in warm_5_norm) else None
    cold_5_parts = [
        (by_t[k]["prompt_tokens"] / interp_rate(by_t[k]["prompt_tokens"]) + 256 / d1)
        for k in (1, 2, 3, 4, 5)
        if k in by_t and by_t[k].get("prompt_tokens") and d1 > 0
    ]
    cold_session_5t_s = sum(cold_5_parts) if len(cold_5_parts) == 5 else None

    w256 = [norm_turn(by_t[k], 256) for k in (2, 3, 4, 5) if k in by_t]
    w1000 = [norm_turn(by_t[k], 1000) for k in (2, 3, 4, 5) if k in by_t]
    w256_avg = statistics.mean(w256) if len(w256) == 4 and all(x is not None for x in w256) else None
    w1000_avg = statistics.mean(w1000) if len(w1000) == 4 and all(x is not None for x in w1000) else None

    return {
        "cold_rate_tps": round(cold_rate, 1),
        "turn1_ttft_s": t1["ttft_s"],
        "turn6_ttft_s": t6["ttft_s"],
        "turn1_decode_tps": t1["decode_tps"],
        "t_overhead_s": overhead_s,
        "marginal_delta_prefill_tps": marginal_tps,
        "warm_session_5t_s": round(warm_session_5t_s, 1) if warm_session_5t_s is not None else None,
        "cold_session_5t_s": round(cold_session_5t_s, 1) if cold_session_5t_s is not None else None,
        "projected_10t_256_s": round(t_cold_1_256 + 9 * w256_avg, 1) if t_cold_1_256 and w256_avg else None,
        "projected_20t_256_s": round(t_cold_1_256 + 19 * w256_avg, 1) if t_cold_1_256 and w256_avg else None,
        "projected_10t_1000_s": round(t_cold_1_1000 + 9 * w1000_avg, 1) if t_cold_1_1000 and w1000_avg else None,
        "projected_20t_1000_s": round(t_cold_1_1000 + 19 * w1000_avg, 1) if t_cold_1_1000 and w1000_avg else None,
        "per_session_peak_gib": sess.get("per_session_peak_gib"),
        "per_session_lifetime_max_sum_gib": sess.get("per_session_lifetime_max_sum_gib"),
        "offloaded_layers": sess.get("offloaded_layers"),
        "turns": turn_metrics,
    }


def summarize_records(records: list[dict], variant: str = "baseline") -> dict:
    by_row: dict[str, list[dict]] = {}
    cold_t2: dict[str, dict] = {}
    for r in records:
        if r.get("variant") == "cold_t2_check":
            cold_t2[r["id"]] = r
            continue
        if r.get("variant") != variant or r.get("is_warmup") or r.get("error"):
            continue
        by_row.setdefault(r["id"], []).append(r)

    summaries = {}
    for rid, sess_list in by_row.items():
        runtime = sess_list[0]["runtime"]
        analyzed = [analyze_session(s) for s in sess_list]
        analyzed = [a for a in analyzed if "error" not in a]
        if not analyzed:
            continue

        def med_turn(k: int, key: str):
            return median([a["turns"].get(k, {}).get(key) for a in analyzed])

        t2_ratio = med_turn(2, "ttft_ratio")
        t4_ratio = med_turn(4, "ttft_ratio")
        t3_ratio = med_turn(3, "ttft_ratio")
        t5_ratio = med_turn(5, "ttft_ratio")
        t7_ratio = med_turn(7, "ttft_ratio")
        t8_ratio = med_turn(8, "ttft_ratio")
        t2_cf = med_turn(2, "cached_frac")
        t4_cf = med_turn(4, "cached_frac")
        worst_24 = max(x for x in (t2_ratio, t4_ratio) if x is not None) if (t2_ratio is not None or t4_ratio is not None) else None
        min_cf_24 = min(x for x in (t2_cf, t4_cf) if x is not None) if (t2_cf is not None and t4_cf is not None) else None
        worst_35 = max(x for x in (t3_ratio, t5_ratio) if x is not None) if (t3_ratio is not None or t5_ratio is not None) else None

        needle_checks = [
            a["turns"].get(k, {}).get("needle_hit")
            for a in analyzed
            for k in (4, 7, 8)
            if a["turns"].get(k, {}).get("needle_hit") is not None
        ]
        needle_ok = all(needle_checks) if needle_checks else None
        ct2 = cold_t2.get(rid)
        t2_eq = ct2.get("exact_match_warm_t2") if ct2 else None

        raw_cls = classify_ratio(worst_24, min_cf_24, worst_35)
        if raw_cls != "miss" and (needle_ok is False or t2_eq is False):
            cls = f"{raw_cls}_with_divergence"
        else:
            cls = raw_cls

        p10_1000_vals = [a["projected_10t_1000_s"] for a in analyzed if a["projected_10t_1000_s"] is not None]
        summaries[rid] = {
            "id": rid,
            "runtime": runtime,
            "n_sessions": len(analyzed),
            "cache_class": cls,
            "t2_ttft_ratio": t2_ratio,
            "t4_ttft_ratio": t4_ratio,
            "t3_ttft_ratio": t3_ratio,
            "t5_ttft_ratio": t5_ratio,
            "t7_ttft_ratio": t7_ratio,
            "t8_ttft_ratio": t8_ratio,
            "t7_class": classify_ratio(t7_ratio, med_turn(7, "cached_frac")),
            "t8_class": classify_ratio(t8_ratio, med_turn(8, "cached_frac")),
            "needle_ok": needle_ok,
            "cold_t2_exact_match": t2_eq,
            "t_overhead_s": median([a["t_overhead_s"] for a in analyzed]),
            "marginal_delta_prefill_tps": median([a["marginal_delta_prefill_tps"] for a in analyzed]),
            "turn1_ttft_s": median([a["turn1_ttft_s"] for a in analyzed]),
            "turn6_ttft_s": median([a["turn6_ttft_s"] for a in analyzed]),
            "warm_session_5t_s": median([a["warm_session_5t_s"] for a in analyzed]),
            "cold_session_5t_s": median([a["cold_session_5t_s"] for a in analyzed]),
            "projected_10t_256_s": median([a["projected_10t_256_s"] for a in analyzed]),
            "projected_20t_256_s": median([a["projected_20t_256_s"] for a in analyzed]),
            "projected_10t_1000_s": median(p10_1000_vals),
            "projected_10t_1000_range": [min(p10_1000_vals), max(p10_1000_vals)] if p10_1000_vals else None,
            "projected_20t_1000_s": median([a["projected_20t_1000_s"] for a in analyzed]),
            "peak_gib": max([a["per_session_peak_gib"] for a in analyzed if a["per_session_peak_gib"] is not None], default=None),
            "peak_lifetime_max_sum_gib": max([a["per_session_lifetime_max_sum_gib"] for a in analyzed if a["per_session_lifetime_max_sum_gib"] is not None], default=None),
            "offloaded_layers": analyzed[0].get("offloaded_layers"),
        }

    ranked = sorted(
        [s for s in summaries.values() if s["projected_10t_1000_s"] is not None],
        key=lambda s: s["projected_10t_1000_s"],
    )
    verdict = {"leader": None, "status": "insufficient_data", "expand_triggered": False, "expand_reasons": []}
    if len(ranked) >= 2:
        top, runner = ranked[0], ranked[1]
        sep = (runner["projected_10t_1000_s"] - top["projected_10t_1000_s"]) / top["projected_10t_1000_s"]
        no_overlap = top["projected_10t_1000_range"][1] < runner["projected_10t_1000_range"][0]
        verdict["leader"] = top["id"]
        verdict["runner_up"] = runner["id"]
        verdict["separation_pct"] = round(sep * 100, 2)
        verdict["no_overlap"] = no_overlap
        if sep > 0.15 and no_overlap:
            verdict["status"] = "decisive_leader"
        else:
            # Tie-break: PROTOCOL.md Step 4 editability (mlx > llama), and never favor mlxl3 on ties.
            verdict["status"] = "tie_band_15pct"
            if {top["runtime"], runner["runtime"]} == {"mlx", "llama"}:
                verdict["tie_break_winner"] = top["id"] if top["runtime"] == "mlx" else runner["id"]
            elif "mlxl3" in {top["runtime"], runner["runtime"]}:
                verdict["tie_break_winner"] = runner["id"] if top["runtime"] == "mlxl3" else top["id"]

        # Expansion rule: non-main engine beats or gets within 20% of any main stack, OR mlx vs llama > 15%.
        mains = [s for s in ranked if s["runtime"] in MAIN_STACKS]
        non_mains = [s for s in ranked if s["runtime"] in NON_MAIN_STACKS]
        for nm in non_mains:
            for m in mains:
                if nm["projected_10t_1000_s"] <= 1.20 * m["projected_10t_1000_s"]:
                    verdict["expand_triggered"] = True
                    verdict["expand_reasons"].append(f"{nm['id']} within 20% of {m['id']}")
        best_mlx = min((s for s in mains if s["runtime"] == "mlx"), key=lambda x: x["projected_10t_1000_s"], default=None)
        best_llama = min((s for s in mains if s["runtime"] == "llama"), key=lambda x: x["projected_10t_1000_s"], default=None)
        if best_mlx and best_llama:
            lo, hi = sorted([best_mlx["projected_10t_1000_s"], best_llama["projected_10t_1000_s"]])
            if (hi - lo) / lo > 0.15:
                verdict["expand_triggered"] = True
                verdict["expand_reasons"].append("mlx-lm and llama.cpp diverge > 15%")
    return {"rows": summaries, "ranked": [s["id"] for s in ranked], "verdict": verdict}


def format_markdown(res: dict) -> str:
    lines = [
        "| Row | Engine | Cache class | T2/T4 ratio | T7/T8 ratio | Needle | Cold T2 Match | Peak GiB (inst / max) | Overhead (s) | 5t warm/cold (256) | 10t* (1000) | 20t* (1000) |",
        "| --- | --- | --- | --- | --- | --- | --- | ---: | ---: | --- | ---: | ---: |",
    ]
    for rid in res["ranked"]:
        s = res["rows"][rid]
        lines.append(
            f"| `{rid}` | `{s['runtime']}` | `{s['cache_class']}` | "
            f"{s['t2_ttft_ratio']} / {s['t4_ttft_ratio']} | {s['t7_ttft_ratio']} / {s['t8_ttft_ratio']} | "
            f"{s['needle_ok']} | {s['cold_t2_exact_match']} | {s['peak_gib']} / {s.get('peak_lifetime_max_sum_gib')} | {s['t_overhead_s']} | "
            f"{s['warm_session_5t_s']} / {s['cold_session_5t_s']} | **{s['projected_10t_1000_s']}** | {s['projected_20t_1000_s']} |"
        )
    v = res["verdict"]
    lines.append("")
    lines.append("*Note: `10t*` and `20t*` at `gen=1,000` (and `20t` at `gen=256`) are constant-35k illustrative extrapolations past `CTX=40960`.*")
    lines.append(f"\nVerdict: `{v['status']}` (leader `{v.get('leader')}`, runner-up `{v.get('runner_up')}`, separation `{v.get('separation_pct')}%`, tie-break `{v.get('tie_break_winner')}`, expand `{v['expand_triggered']}` {v['expand_reasons']})")
    return "\n".join(lines)


def self_test() -> int:
    def make_sess(rid, rt, t1_ttft, t6_ttft, w500_ttft, w1500_ttft, dec, t7_ttft=None, t8_ttft=None, needle=True, cached_ok=True):
        t7_ttft = w500_ttft if t7_ttft is None else t7_ttft
        t8_ttft = w500_ttft if t8_ttft is None else t8_ttft
        turns = [
            {"turn_idx": 1, "prompt_tokens": 30000, "expected_delta_tokens": 30000, "cached_tokens": 0, "ttft_s": t1_ttft, "decode_tps": dec, "needle_hit": None},
            {"turn_idx": 2, "prompt_tokens": 30750, "expected_delta_tokens": 756, "cached_tokens": (30000 if cached_ok else 0), "ttft_s": w500_ttft, "decode_tps": dec, "needle_hit": None},
            {"turn_idx": 3, "prompt_tokens": 32500, "expected_delta_tokens": 1756, "cached_tokens": (30750 if cached_ok else 0), "ttft_s": w1500_ttft, "decode_tps": dec, "needle_hit": None},
            {"turn_idx": 4, "prompt_tokens": 33250, "expected_delta_tokens": 756, "cached_tokens": (32500 if cached_ok else 0), "ttft_s": w500_ttft, "decode_tps": dec, "needle_hit": needle},
            {"turn_idx": 5, "prompt_tokens": 35000, "expected_delta_tokens": 1756, "cached_tokens": (33250 if cached_ok else 0), "ttft_s": w1500_ttft, "decode_tps": dec, "needle_hit": None},
            {"turn_idx": 6, "prompt_tokens": 35000, "expected_delta_tokens": 35000, "cached_tokens": 0, "ttft_s": t6_ttft, "decode_tps": dec, "needle_hit": None},
            {"turn_idx": 7, "prompt_tokens": 30750, "expected_delta_tokens": 756, "cached_tokens": (30000 if cached_ok else 0), "ttft_s": t7_ttft, "decode_tps": dec, "needle_hit": needle},
            {"turn_idx": 8, "prompt_tokens": 30050, "expected_delta_tokens": 50, "cached_tokens": (29950 if cached_ok else 0), "ttft_s": t8_ttft, "decode_tps": dec, "needle_hit": needle},
        ]
        return {"id": rid, "runtime": rt, "variant": "baseline", "is_warmup": False, "per_session_peak_gib": 30.0, "turns": turns}

    # Case 1: Tail hit vs 8,192-token checkpoint rollback (must NOT be labeled tail_hit!)
    r1 = summarize_records([
        make_sess("mlx-4bit", "mlx", 75.0, 88.0, 1.8, 4.1, 31.5),
        make_sess("gguf-IQ3_XXS", "llama", 82.0, 96.0, 23.0, 23.0, 31.9, cached_ok=False),  # 0.248x rollback
    ])
    assert r1["rows"]["mlx-4bit"]["cache_class"] == "tail_hit", r1["rows"]["mlx-4bit"]
    assert r1["rows"]["gguf-IQ3_XXS"]["cache_class"] == "partial_or_checkpoint", r1["rows"]["gguf-IQ3_XXS"]
    assert r1["verdict"]["status"] == "decisive_leader" and r1["verdict"]["expand_triggered"] is True

    # Case 2: Both clean tail hits within 15% -> tie_band_15pct, editability picks mlx-4bit, NO expansion!
    r2 = summarize_records([
        make_sess("mlx-4bit", "mlx", 75.0, 88.0, 1.8, 4.1, 31.5),
        make_sess("gguf-IQ3_XXS", "llama", 82.0, 96.0, 1.8, 4.2, 31.9),
        make_sess("exl3-3.00", "mlxl3", 620.0, 720.0, 15.0, 35.0, 22.0),
    ])
    assert r2["verdict"]["status"] == "tie_band_15pct"
    assert r2["verdict"]["tie_break_winner"] == "mlx-4bit"
    assert r2["verdict"]["expand_triggered"] is False, r2["verdict"]

    # Case 3: Fast TTFT with failed needle -> downgraded to tail_hit_with_divergence
    r3 = summarize_records([make_sess("mlx-4bit", "mlx", 75.0, 88.0, 1.8, 4.1, 31.5, needle=False)])
    assert r3["rows"]["mlx-4bit"]["cache_class"] == "tail_hit_with_divergence"

    # Case 4: Full miss on mlx-4bit -> llama.cpp decisive leader & expansion triggered
    r4 = summarize_records([
        make_sess("mlx-4bit", "mlx", 75.0, 88.0, 77.0, 81.0, 31.5, cached_ok=False),
        make_sess("gguf-IQ3_XXS", "llama", 82.0, 96.0, 1.8, 4.2, 31.9),
    ])
    assert r4["rows"]["mlx-4bit"]["cache_class"] == "miss"
    assert r4["verdict"]["leader"] == "gguf-IQ3_XXS" and r4["verdict"]["status"] == "decisive_leader"

    print("warm_analyze.py self-test PASSED (4/4 cases)")
    return 0


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--in", dest="inp", type=Path, default=DEFAULT_IN)
    ap.add_argument("--variant", default="baseline")
    ap.add_argument("--markdown", action="store_true")
    ap.add_argument("--self-test", action="store_true")
    a = ap.parse_args()
    if a.self_test:
        return self_test()
    if not a.inp.exists():
        print(f"missing {a.inp}", file=sys.stderr)
        return 1
    records = [json.loads(line) for line in a.inp.read_text().splitlines() if line.strip()]
    res = summarize_records(records, variant=a.variant)
    if a.markdown:
        print(format_markdown(res))
    else:
        print(json.dumps(res, indent=2))
    return 0


if __name__ == "__main__":
    sys.exit(main())
