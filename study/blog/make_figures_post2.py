#!/usr/bin/env python3
"""Figures for Post 2 (engine choice & M3 Ultra Test B), as standalone SVG + PNG via rsvg-convert/chrome if present.

Reads directly from study/results/b_speed.jsonl and matches Post 1's dataviz palette.
"""
from __future__ import annotations

import json
import subprocess
from pathlib import Path

HERE = Path(__file__).resolve().parent
JSONL = HERE.parent / "results" / "b_speed.jsonl"
ROWS = [json.loads(line) for line in JSONL.read_text().splitlines() if line.strip()]
BY_ID = {r["id"]: r for r in ROWS}

TEXT, TEXT2, GRID, AXIS, SURF = "#191919", "#666666", "#ececec", "#bdbdbd", "#ffffff"
FONT = "font-family='-apple-system, Segoe UI, Helvetica, Arial, sans-serif'"

COLORS = {
    "mlx": "#257de0",    # blue
    "llama": "#6a4ce2",  # violet
    "nariq": "#00b894",  # aqua
    "ik": "#f47230",     # orange
    "mlxl3": "#ee7fac",  # rose
}
NAMES = {
    "mlx": "mlx-lm",
    "llama": "llama.cpp",
    "nariq": "nari-llama.cpp",
    "ik": "ik_llama.cpp",
    "mlxl3": "MLXL3",
}


def fig1_agent_request() -> str:
    sorted_rows = sorted(ROWS, key=lambda r: r["agent_request_s"])
    w, pad_l, pad_r, pad_t, pad_b = 820, 140, 140, 56, 48
    bar_h, gap = 18, 6
    plot_w = w - pad_l - pad_r
    plot_h = len(sorted_rows) * (bar_h + gap) - gap
    h = pad_t + plot_h + pad_b
    max_v = 900.0

    out = [
        f"<svg xmlns='http://www.w3.org/2000/svg' width='{w}' height='{h}' viewBox='0 0 {w} {h}'>",
        f"<rect width='{w}' height='{h}' fill='{SURF}'/>",
        f"<text x='{pad_l}' y='26' {FONT} font-size='15' font-weight='600' fill='{TEXT}'>"
        f"Modeled agent request time (32k prompt + 1k reply, M3 Ultra, lower is better)</text>",
        f"<text x='{pad_l}' y='44' {FONT} font-size='11' fill='{TEXT2}'>"
        f"17 of 18 B_ROWS across five pinned engines on Qwen3.8-27B (40,960 context, greedy)</text>",
    ]
    for tick in (0, 150, 300, 450, 600, 750, 900):
        x = pad_l + (tick / max_v) * plot_w
        out.append(f"<line x1='{x:.1f}' x2='{x:.1f}' y1='{pad_t}' y2='{pad_t + plot_h}' stroke='{GRID}' stroke-width='1'/>")
        out.append(f"<text x='{x:.1f}' y='{pad_t + plot_h + 18}' {FONT} font-size='11' fill='{TEXT2}' text-anchor='middle'>{tick}s</text>")

    for i, r in enumerate(sorted_rows):
        y = pad_t + i * (bar_h + gap)
        val = r["agent_request_s"]
        bw = (val / max_v) * plot_w
        col = COLORS[r["runtime"]]
        weight = "600" if r["id"] in ("mlx-4bit", "gguf-IQ3_XXS") else "400"
        lbl = f"{r['id']} *" if r["id"] in ("mlx-4bit", "gguf-IQ3_XXS") else r["id"]
        out.append(f"<text x='{pad_l - 8}' y='{y + 13}' {FONT} font-size='11.5' font-weight='{weight}' fill='{TEXT}' text-anchor='end'>{lbl}</text>")
        out.append(f"<rect x='{pad_l}' y='{y}' width='{bw:.1f}' height='{bar_h}' rx='2' fill='{col}'/>")
        out.append(f"<text x='{pad_l + bw + 6:.1f}' y='{y + 13}' {FONT} font-size='11' font-weight='{weight}' fill='{TEXT2}'>{val:.1f}s ({NAMES[r['runtime']]})</text>")

    # legend footer
    out.append(f"<text x='{pad_l}' y='{h - 10}' {FONT} font-size='10.5' fill='{TEXT2}'>* Deciding pair for main-stack Step 3 (matched near q3 anchor KL = 0.0875)</text>")
    out.append("</svg>")
    return "\n".join(out)


def fig2_main_stacks() -> str:
    # 3 stacked panels: 32k prefill, 32k decode, peak RAM vs nominal bit label
    w, h = 760, 440
    out = [
        f"<svg xmlns='http://www.w3.org/2000/svg' width='{w}' height='{h}' viewBox='0 0 {w} {h}'>",
        f"<rect width='{w}' height='{h}' fill='{SURF}'/>",
        f"<text x='56' y='26' {FONT} font-size='15' font-weight='600' fill='{TEXT}'>"
        f"mlx-lm vs llama.cpp on M3 Ultra (Qwen3.8-27B, 32k prompt)</text>",
        f"<rect x='56' y='38' width='14' height='3' fill='{COLORS['mlx']}'/>"
        f"<text x='75' y='43' {FONT} font-size='11.5' fill='{TEXT2}'>mlx-lm (2, 3, 4, 8-bit)</text>"
        f"<rect x='220' y='38' width='14' height='3' fill='{COLORS['llama']}'/>"
        f"<text x='239' y='43' {FONT} font-size='11.5' fill='{TEXT2}'>llama.cpp (IQ2_XXS, IQ3_XXS, Q4_K_M, Q8_0)</text>",
    ]

    panels = [
        ("32k Prefill (tok/s, higher is better)", 60, 320, 320, 420, "prefill"),
        ("32k Decode (tok/s, higher is better)", 430, 320, 15, 45, "decode"),
    ]
    mlx_pts = [(2.725, "mlx-2bit"), (3.724, "mlx-3bit"), (4.724, "mlx-4bit"), (8.922, "mlx-8bit")]
    lla_pts = [(2.695, "gguf-IQ2_XXS"), (3.768, "gguf-IQ3_XXS"), (5.368, "gguf-Q4_K_M"), (8.946, "gguf-Q8_0")]

    for title, x0, pw, ylo, yhi, kind in panels:
        y0, ph = 82, 140
        out.append(f"<text x='{x0}' y='{y0 - 10}' {FONT} font-size='12.5' font-weight='600' fill='{TEXT}'>{title}</text>")
        for i in range(5):
            yv = ylo + (yhi - ylo) * i / 4
            yy = y0 + ph - (yv - ylo) / (yhi - ylo) * ph
            out.append(f"<line x1='{x0}' x2='{x0 + pw}' y1='{yy:.1f}' y2='{yy:.1f}' stroke='{GRID}'/>")
            out.append(f"<text x='{x0 - 6}' y='{yy + 4:.1f}' {FONT} font-size='10.5' fill='{TEXT2}' text-anchor='end'>{yv:.0f}</text>")
        for xv in (2, 4, 6, 8):
            xx = x0 + (xv - 1.5) / 8.0 * pw
            out.append(f"<text x='{xx:.1f}' y='{y0 + ph + 16}' {FONT} font-size='10.5' fill='{TEXT2}' text-anchor='middle'>{xv} bpw</text>")
        out.append(f"<line x1='{x0}' x2='{x0 + pw}' y1='{y0 + ph}' y2='{y0 + ph}' stroke='{AXIS}'/>")

        for pts, col, dash in ((mlx_pts, COLORS["mlx"], ""), (lla_pts, COLORS["llama"], " stroke-dasharray='5 3'")):
            coords = []
            for bpw, rid in pts:
                val = BY_ID[rid]["by_prompt"]["32000"]["prefill_tps" if kind == "prefill" else "decode_tps"]
                xx = x0 + (bpw - 1.5) / 8.0 * pw
                yy = y0 + ph - (val - ylo) / (yhi - ylo) * ph
                coords.append((xx, yy, val))
            d = " ".join(f"{'M' if j == 0 else 'L'}{cx:.1f},{cy:.1f}" for j, (cx, cy, _) in enumerate(coords))
            out.append(f"<path d='{d}' fill='none' stroke='{col}' stroke-width='2.2'{dash}/>")
            for cx, cy, _ in coords:
                out.append(f"<circle cx='{cx:.1f}' cy='{cy:.1f}' r='4' fill='{col}' stroke='{SURF}' stroke-width='1.5'/>")

    # Bottom wide panel: Peak GiB @ 40k ctx
    x0, y0, pw, ph, ylo, yhi = 60, 272, 660, 128, 15, 60
    out.append(f"<text x='{x0}' y='{y0 - 10}' {FONT} font-size='12.5' font-weight='600' fill='{TEXT}'>Peak RAM at 40,960 context (GiB, lower is better)</text>")
    for yv in (15, 30, 45, 60):
        yy = y0 + ph - (yv - ylo) / (yhi - ylo) * ph
        out.append(f"<line x1='{x0}' x2='{x0 + pw}' y1='{yy:.1f}' y2='{yy:.1f}' stroke='{GRID}'/>")
        out.append(f"<text x='{x0 - 6}' y='{yy + 4:.1f}' {FONT} font-size='10.5' fill='{TEXT2}' text-anchor='end'>{yv}</text>")
    for xv in (2, 4, 6, 8):
        xx = x0 + (xv - 1.5) / 8.0 * pw
        out.append(f"<text x='{xx:.1f}' y='{y0 + ph + 16}' {FONT} font-size='10.5' fill='{TEXT2}' text-anchor='middle'>{xv} bpw</text>")
    out.append(f"<line x1='{x0}' x2='{x0 + pw}' y1='{y0 + ph}' y2='{y0 + ph}' stroke='{AXIS}'/>")
    for pts, col, dash in ((mlx_pts, COLORS["mlx"], ""), (lla_pts, COLORS["llama"], " stroke-dasharray='5 3'")):
        coords = []
        for bpw, rid in pts:
            val = BY_ID[rid]["peak_gib"]
            xx = x0 + (bpw - 1.5) / 8.0 * pw
            yy = y0 + ph - (val - ylo) / (yhi - ylo) * ph
            coords.append((xx, yy, val))
        d = " ".join(f"{'M' if j == 0 else 'L'}{cx:.1f},{cy:.1f}" for j, (cx, cy, _) in enumerate(coords))
        out.append(f"<path d='{d}' fill='none' stroke='{col}' stroke-width='2.2'{dash}/>")
        for cx, cy, val in coords:
            out.append(f"<circle cx='{cx:.1f}' cy='{cy:.1f}' r='4' fill='{col}' stroke='{SURF}' stroke-width='1.5'/>")
            out.append(f"<text x='{cx:.1f}' y='{cy - 8:.1f}' {FONT} font-size='9.5' fill='{TEXT2}' text-anchor='middle'>{val:.1f}</text>")

    out.append("</svg>")
    return "\n".join(out)


def fig3_mlxl3_flatline() -> str:
    w, h = 760, 290
    x0, y0, pw, ph = 64, 72, 300, 170
    out = [
        f"<svg xmlns='http://www.w3.org/2000/svg' width='{w}' height='{h}' viewBox='0 0 {w} {h}'>",
        f"<rect width='{w}' height='{h}' fill='{SURF}'/>",
        f"<text x='64' y='26' {FONT} font-size='15' font-weight='600' fill='{TEXT}'>"
        f"MLXL3 portable path flatlines across 2.0 to 6.0 bpw (M3 Ultra, 32k prompt)</text>",
        f"<text x='64' y='44' {FONT} font-size='11' fill='{TEXT2}'>"
        f"Doubling file size barely changes prefill or decode: launch/kernel-bound, not bandwidth-bound</text>",
    ]
    exl_pts = [(8.98, "exl3-2.00"), (11.81, "exl3-3.00"), (14.65, "exl3-4.00"), (20.31, "exl3-6.00")]
    lla_pts = [(8.04, "gguf-IQ2_XXS"), (11.24, "gguf-IQ3_XXS"), (16.01, "gguf-Q4_K_M"), (26.69, "gguf-Q8_0")]

    for title, px, yticks, ylo, yhi, key in (
        ("32k Prefill (tok/s)", 64, (0, 100, 200, 300, 400), 0, 420, "prefill_tps"),
        ("32k Decode (tok/s)", 416, (0, 10, 20, 30, 40), 0, 40, "decode_tps"),
    ):
        out.append(f"<text x='{px}' y='{y0 - 8}' {FONT} font-size='12' font-weight='600' fill='{TEXT}'>{title}</text>")
        for yv in yticks:
            yy = y0 + ph - (yv - ylo) / (yhi - ylo) * ph
            out.append(f"<line x1='{px}' x2='{px + pw}' y1='{yy:.1f}' y2='{yy:.1f}' stroke='{GRID}'/>")
            out.append(f"<text x='{px - 6}' y='{yy + 4:.1f}' {FONT} font-size='10.5' fill='{TEXT2}' text-anchor='end'>{yv:.0f}</text>")
        for xv in (8, 14, 20, 26):
            xx = px + (xv - 6) / 22.0 * pw
            out.append(f"<text x='{xx:.1f}' y='{y0 + ph + 16}' {FONT} font-size='10.5' fill='{TEXT2}' text-anchor='middle'>{xv} GiB</text>")
        out.append(f"<line x1='{px}' x2='{px + pw}' y1='{y0 + ph}' y2='{y0 + ph}' stroke='{AXIS}'/>")
        for pts, col, name, dash in (
            (exl_pts, COLORS["mlxl3"], "MLXL3 (EXL3)", ""),
            (lla_pts, COLORS["llama"], "llama.cpp (GGUF)", " stroke-dasharray='5 3'"),
        ):
            coords = []
            for gb, rid in pts:
                val = BY_ID[rid]["by_prompt"]["32000"][key]
                xx = px + (gb - 6) / 22.0 * pw
                yy = y0 + ph - (val - ylo) / (yhi - ylo) * ph
                coords.append((xx, yy, val))
            d = " ".join(f"{'M' if j == 0 else 'L'}{cx:.1f},{cy:.1f}" for j, (cx, cy, _) in enumerate(coords))
            out.append(f"<path d='{d}' fill='none' stroke='{col}' stroke-width='2.4'{dash}/>")
            for cx, cy, val in coords:
                out.append(f"<circle cx='{cx:.1f}' cy='{cy:.1f}' r='4' fill='{col}' stroke='{SURF}' stroke-width='1.5'/>")
            lx, ly, lv = coords[-1]
            out.append(f"<text x='{lx + 6:.1f}' y='{ly + 4:.1f}' {FONT} font-size='10' fill='{TEXT2}'>{lv:.0f}</text>")

    out.append(f"<rect x='64' y='{h - 18}' width='14' height='3' fill='{COLORS['mlxl3']}'/>"
               f"<text x='83' y='{h - 13}' {FONT} font-size='11' fill='{TEXT2}'>MLXL3 (EXL3 2–6 bpw)</text>"
               f"<rect x='235' y='{h - 18}' width='14' height='3' fill='{COLORS['llama']}'/>"
               f"<text x='254' y='{h - 13}' {FONT} font-size='11' fill='{TEXT2}'>llama.cpp (GGUF reference)</text>")
    out.append("</svg>")
    return "\n".join(out)


def hero_card() -> str:
    w, h = 1200, 630
    bars = [
        ("mlx-lm (4-bit)", 112.8, COLORS["mlx"]),
        ("llama.cpp (IQ3_XXS)", 119.4, COLORS["llama"]),
        ("nari-llama.cpp (3.0)", 454.4, COLORS["nariq"]),
        ("ik_llama.cpp (IQ3_KS)", 607.9, COLORS["ik"]),
        ("MLXL3 (EXL3 4.00)", 676.5, COLORS["mlxl3"]),
    ]
    out = [
        f"<svg xmlns='http://www.w3.org/2000/svg' width='{w}' height='{h}' viewBox='0 0 {w} {h}'>",
        f"<rect width='{w}' height='{h}' fill='#fafaf8'/>",
        f"<rect x='0' y='0' width='{w}' height='10' fill='{COLORS['mlx']}'/>",
        f"<text x='72' y='112' {FONT} font-size='52' font-weight='700' fill='{TEXT}'>Mainstream vs. Trellis Engines</text>",
        f"<text x='72' y='158' {FONT} font-size='26' fill='{TEXT2}'>32k prompt + 1k reply on M3 Ultra (Qwen3.8-27B, lower is better)</text>",
    ]
    max_v, x0, pw, bar_h, gap = 750.0, 340, 740, 44, 24
    y_start = 225
    for i, (label, val, col) in enumerate(bars):
        y = y_start + i * (bar_h + gap)
        bw = (val / max_v) * pw
        out.append(f"<text x='{x0 - 20}' y='{y + 30}' {FONT} font-size='22' font-weight='600' fill='{TEXT}' text-anchor='end'>{label}</text>")
        out.append(f"<rect x='{x0}' y='{y}' width='{bw:.1f}' height='{bar_h}' rx='4' fill='{col}'/>")
        out.append(f"<text x='{x0 + bw + 16:.1f}' y='{y + 30}' {FONT} font-size='22' font-weight='600' fill='{TEXT2}'>{val:.1f}s</text>")
    out.append(f"<text x='72' y='{h - 40}' {FONT} font-size='18' fill='{TEXT2}'>meaty.blog  ·  frozen protocol study (trellis-fit)</text>")
    out.append("</svg>")
    return "\n".join(out)


def main():
    figs = {
        "fig1_agent_request_time.svg": fig1_agent_request(),
        "fig2_prefill_vs_decode.svg": fig2_main_stacks(),
        "fig3_mlxl3_flatline.svg": fig3_mlxl3_flatline(),
        "hero_post2.svg": hero_card(),
    }
    for name, svg in figs.items():
        p = HERE / name
        p.write_text(svg)
        print("wrote", p)
        png = p.with_suffix(".png")
        for cmd in (
            ["rsvg-convert", "-z", "2", "-o", str(png), str(p)],
            ["/opt/homebrew/bin/rsvg-convert", "-z", "2", "-o", str(png), str(p)],
        ):
            try:
                subprocess.run(cmd, check=True, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
                print("rendered", png)
                break
            except Exception:
                continue


if __name__ == "__main__":
    main()
