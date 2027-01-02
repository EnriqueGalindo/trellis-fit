#!/usr/bin/env python3
"""Figures for Post 3 (multi-turn prefix caching on M3 Ultra).

Reads directly from study/results/b_warm_speed.jsonl and matches Post 1/2's palette.
"""
from __future__ import annotations

import json
import math
import statistics
from pathlib import Path

HERE = Path(__file__).resolve().parent
JSONL = HERE.parent / "results" / "b_warm_speed.jsonl"
ROWS = [json.loads(line) for line in JSONL.read_text().splitlines() if line.strip()]

TEXT, TEXT2, GRID, SURF = "#191919", "#666666", "#ececec", "#ffffff"
FONT = "font-family='-apple-system, Segoe UI, Helvetica, Arial, sans-serif'"
COLORS = {
    "mlx": "#257de0",
    "llama": "#6a4ce2",
    "nariq": "#00b894",
    "ik": "#f47230",
    "mlxl3": "#ee7fac",
}
NAMES = {
    "mlx": "mlx-lm",
    "llama": "llama.cpp",
    "nariq": "nari-llama.cpp",
    "ik": "ik_llama.cpp",
    "mlxl3": "MLXL3",
}


def medians(variant: str, rid: str) -> dict:
    ss = [r for r in ROWS if r["variant"] == variant and not r["is_warmup"] and r["id"] == rid]
    out = {
        "runtime": ss[0]["runtime"],
        "peak_max": max(s["per_session_lifetime_max_sum_gib"] for s in ss),
        "peak_inst": max(s["per_session_peak_gib"] for s in ss),
    }
    for k in (1, 2, 3, 4, 5, 6, 7, 8):
        out[f"t{k}"] = statistics.median(next(t["ttft_s"] for t in s["turns"] if t["turn_idx"] == k) for s in ss)
    return out


DATA = {rid: medians("baseline", rid) for rid in ("mlx-4bit", "gguf-IQ3_XXS", "gsq-IQ3_S", "nariq-3.0", "ik-IQ3_KS", "exl3-3.00")}
MLX_CAP = medians("cache_cap_8g", "mlx-4bit")


def hero_svg() -> str:
    w, h = 1200, 630
    bars = [
        ("llama.cpp  T8 (shared prefix)", DATA["gguf-IQ3_XXS"]["t8"], COLORS["llama"]),
        ("llama.cpp  T7 (branch)", DATA["gguf-IQ3_XXS"]["t7"], COLORS["llama"]),
        ("mlx-lm     T8 (shared prefix)", DATA["mlx-4bit"]["t8"], COLORS["mlx"]),
        ("mlx-lm     T7 (branch)", DATA["mlx-4bit"]["t7"], COLORS["mlx"]),
    ]
    max_v = 100.0
    pad_l, plot_w = 340, 680
    start_y, bh, gap = 250, 56, 26
    out = [
        f"<svg xmlns='http://www.w3.org/2000/svg' width='{w}' height='{h}' viewBox='0 0 {w} {h}'>",
        f"<rect width='{w}' height='{h}' fill='#fbfbfa'/>",
        f"<rect x='0' y='0' width='{w}' height='10' fill='{COLORS['llama']}'/>",
        f"<text x='72' y='88' {FONT} font-size='20' font-weight='600' fill='{COLORS['llama']}'>MEATY BLOG  |  M3 ULTRA PREFIX-CACHING BENCHMARK</text>",
        f"<text x='72' y='150' {FONT} font-size='44' font-weight='800' fill='{TEXT}'>llama.cpp crushes mlx-lm by 43x</text>",
        f"<text x='72' y='200' {FONT} font-size='30' font-weight='500' fill='{TEXT2}'>Time to first token after an unrelated 35k prompt (lower is better)</text>",
    ]
    for tick in (0, 20, 40, 60, 80):
        x = pad_l + (tick / max_v) * plot_w
        out.append(f"<line x1='{x:.1f}' x2='{x:.1f}' y1='{start_y - 10}' y2='{start_y + 4 * bh + 3 * gap + 10}' stroke='#e4e4e2' stroke-width='2'/>")
        out.append(f"<text x='{x:.1f}' y='{start_y + 4 * bh + 3 * gap + 36}' {FONT} font-size='18' fill='{TEXT2}' text-anchor='middle'>{tick}s</text>")

    for i, (lbl, val, col) in enumerate(bars):
        y = start_y + i * (bh + gap)
        bw = max(8.0, (val / max_v) * plot_w)
        out.append(f"<text x='{pad_l - 18}' y='{y + 35}' {FONT} font-size='20' font-weight='600' fill='{TEXT}' text-anchor='end'>{lbl}</text>")
        out.append(f"<rect x='{pad_l}' y='{y}' width='{bw:.1f}' height='{bh}' rx='6' fill='{col}'/>")
        tag = f"{val:.2f}s (cache hit)" if val < 10 else f"{val:.1f}s (0% cache hit)"
        out.append(f"<text x='{pad_l + bw + 14:.1f}' y='{y + 35}' {FONT} font-size='21' font-weight='700' fill='{col}'>{tag}</text>")

    out.append("</svg>")
    return "\n".join(out)


def fig1_warm_vs_branch() -> str:
    order = ["mlx-4bit", "gguf-IQ3_XXS", "gsq-IQ3_S", "nariq-3.0", "ik-IQ3_KS", "exl3-3.00"]
    w, pad_l, pad_r, pad_t, pad_b = 820, 148, 86, 82, 54
    bar_h, inner_gap, group_gap = 12, 3, 16
    group_h = 3 * bar_h + 2 * inner_gap
    plot_w = w - pad_l - pad_r
    plot_h = len(order) * group_h + (len(order) - 1) * group_gap
    h = pad_t + plot_h + pad_b

    lo, hi = math.log10(1.0), math.log10(1000.0)

    def x_of(v: float) -> float:
        return pad_l + (math.log10(max(1.0, v)) - lo) / (hi - lo) * plot_w

    t_colors = {
        "t2": "#257de0",  # Linear warm
        "t7": "#6a4ce2",  # Branch after T6
        "t8": "#f47230",  # Shared prefix after T6
    }
    t_labels = {"t2": "Linear warm (T2)", "t7": "Branch after eviction (T7)", "t8": "Shared prefix after eviction (T8)"}

    out = [
        f"<svg xmlns='http://www.w3.org/2000/svg' width='{w}' height='{h}' viewBox='0 0 {w} {h}'>",
        f"<rect width='{w}' height='{h}' fill='{SURF}'/>",
        f"<text x='{pad_l}' y='26' {FONT} font-size='15' font-weight='600' fill='{TEXT}'>"
        f"Warm vs branch vs shared-prefix TTFT (M3 Ultra, log scale, lower is better)</text>",
        f"<text x='{pad_l}' y='44' {FONT} font-size='11' fill='{TEXT2}'>"
        f"Qwen3.8-27B (48 Gated DeltaNet + 16 full-attention layers), median of 3 sessions</text>",
    ]
    lx = pad_l
    for k in ("t2", "t7", "t8"):
        out.append(f"<rect x='{lx}' y='56' width='12' height='10' rx='2' fill='{t_colors[k]}'/>")
        out.append(f"<text x='{lx + 17}' y='65' {FONT} font-size='11' fill='{TEXT2}'>{t_labels[k]}</text>")
        lx += 165 if k == "t2" else (195 if k == "t7" else 220)

    for tick in (1, 2, 5, 10, 20, 50, 100, 200, 500, 1000):
        x = x_of(tick)
        out.append(f"<line x1='{x:.1f}' x2='{x:.1f}' y1='{pad_t - 4}' y2='{pad_t + plot_h + 4}' stroke='{GRID}' stroke-width='1'/>")
        out.append(f"<text x='{x:.1f}' y='{pad_t + plot_h + 20}' {FONT} font-size='10.5' fill='{TEXT2}' text-anchor='middle'>{tick}s</text>")

    for i, rid in enumerate(order):
        gy = pad_t + i * (group_h + group_gap)
        d = DATA[rid]
        out.append(f"<text x='{pad_l - 10}' y='{gy + group_h / 2 + 1}' {FONT} font-size='11.5' font-weight='600' fill='{TEXT}' text-anchor='end'>{rid}</text>")
        out.append(f"<text x='{pad_l - 10}' y='{gy + group_h / 2 + 14}' {FONT} font-size='10' fill='{TEXT2}' text-anchor='end'>{NAMES[d['runtime']]}</text>")
        for j, k in enumerate(("t2", "t7", "t8")):
            y = gy + j * (bar_h + inner_gap)
            val = d[k]
            bw = x_of(val) - pad_l
            out.append(f"<rect x='{pad_l}' y='{y}' width='{bw:.1f}' height='{bar_h}' rx='2' fill='{t_colors[k]}'/>")
            txt = f"{val:.2f}s" if val < 10 else f"{val:.1f}s"
            out.append(f"<text x='{pad_l + bw + 5:.1f}' y='{y + 9.5}' {FONT} font-size='10' fill='{TEXT2}'>{txt}</text>")

    out.append(f"<text x='{pad_l}' y='{h - 10}' {FONT} font-size='10' fill='{TEXT2}'>Log scale axis (1s to 1,000s). T7 and T8 run after an unrelated 35.8k cold prompt (T6).</text>")
    out.append("</svg>")
    return "\n".join(out)


def fig2_peak_ram() -> str:
    items = [
        ("mlx-4bit (default)", DATA["mlx-4bit"]["peak_max"], COLORS["mlx"], "unbounded cache"),
        ("mlx-4bit (8 GiB cap)", MLX_CAP["peak_max"], "#5ea2ed", "--prompt-cache-bytes 8G"),
        ("ik-IQ3_KS", DATA["ik-IQ3_KS"]["peak_max"], COLORS["ik"], "8 GiB --cache-ram"),
        ("gguf-IQ3_XXS", DATA["gguf-IQ3_XXS"]["peak_max"], COLORS["llama"], "8 GiB --cache-ram"),
        ("gsq-IQ3_S", DATA["gsq-IQ3_S"]["peak_max"], COLORS["llama"], "8 GiB --cache-ram"),
        ("nariq-3.0", DATA["nariq-3.0"]["peak_max"], COLORS["nariq"], "8 GiB --cache-ram"),
        ("exl3-3.00 (2 PIDs)", DATA["exl3-3.00"]["peak_max"], COLORS["mlxl3"], "256 MiB default, no save"),
    ]
    w, pad_l, pad_r, pad_t, pad_b = 820, 168, 178, 56, 46
    bh, gap = 22, 9
    plot_w = w - pad_l - pad_r
    plot_h = len(items) * (bh + gap) - gap
    h = pad_t + plot_h + pad_b
    max_v = 55.0

    out = [
        f"<svg xmlns='http://www.w3.org/2000/svg' width='{w}' height='{h}' viewBox='0 0 {w} {h}'>",
        f"<rect width='{w}' height='{h}' fill='{SURF}'/>",
        f"<text x='{pad_l}' y='26' {FONT} font-size='15' font-weight='600' fill='{TEXT}'>"
        f"Peak unified memory across the 8-turn session (GiB, lower is better)</text>",
        f"<text x='{pad_l}' y='44' {FONT} font-size='11' fill='{TEXT2}'>"
        f"Full process-tree footprint max on M3 Ultra (40,960 context, server restarted per session)</text>",
    ]
    for tick in (0, 10, 20, 30, 40, 50):
        x = pad_l + (tick / max_v) * plot_w
        out.append(f"<line x1='{x:.1f}' x2='{x:.1f}' y1='{pad_t}' y2='{pad_t + plot_h}' stroke='{GRID}' stroke-width='1'/>")
        out.append(f"<text x='{x:.1f}' y='{pad_t + plot_h + 18}' {FONT} font-size='11' fill='{TEXT2}' text-anchor='middle'>{tick} GiB</text>")

    for i, (lbl, val, col, note) in enumerate(items):
        y = pad_t + i * (bh + gap)
        bw = (val / max_v) * plot_w
        out.append(f"<text x='{pad_l - 8}' y='{y + 15}' {FONT} font-size='11.5' font-weight='600' fill='{TEXT}' text-anchor='end'>{lbl}</text>")
        out.append(f"<rect x='{pad_l}' y='{y}' width='{bw:.1f}' height='{bh}' rx='2' fill='{col}'/>")
        out.append(f"<text x='{pad_l + bw + 6:.1f}' y='{y + 15}' {FONT} font-size='11' fill='{TEXT2}'>{val:.2f} GiB  ({note})</text>")

    out.append("</svg>")
    return "\n".join(out)


def main() -> int:
    (HERE / "hero_post3.svg").write_text(hero_svg())
    (HERE / "fig1_warm_vs_branch.svg").write_text(fig1_warm_vs_branch())
    (HERE / "fig2_peak_ram_cache_cap.svg").write_text(fig2_peak_ram())
    print("Wrote SVGs to", HERE)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
