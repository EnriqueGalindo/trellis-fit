#!/usr/bin/env python3
"""Figures for the test A blog post, as standalone SVG (no plotting library), from study/results/test_a_quality.json.

  make_figures.py      writes study/blog/fig1_quality_vs_size.svg, fig2_trellis_gap_by_level.svg and fig3_kt_vs_ks.svg

Colors: the dataviz reference palette, slots blue, orange, aqua, violet (validated light mode, all checks pass;
contrast WARN for orange and aqua, so every series is direct-labelled and the post carries the numbers in tables).
Trellis curves are solid, non-trellis dashed, so the family never depends on color alone.
"""

from __future__ import annotations

import json
import math
from pathlib import Path

HERE = Path(__file__).resolve().parent
RES = json.loads((HERE.parent / "results" / "test_a_quality.json").read_text())
PTS = [p for p in RES["points"] if not p.get("control")]

TEXT, TEXT2, GRID, AXIS, SURF, CONTEXT = "#191919", "#666666", "#ececec", "#bdbdbd", "#ffffff", "#b9b9b9"
FONT = "font-family='-apple-system, Segoe UI, Helvetica, Arial, sans-serif'"

# curve -> (label, color or None for context, trellis?)
SERIES = {
    "exl3-scp": ("EXL3 (turboderp SCP)", "#257de0", True),
    "gguf-kt": ("ik_llama.cpp KT", "#f47230", True),
    "gguf-nariq": ("NariQ", "#00b894", True),
    "gguf-ud": ("unsloth UD", "#6a4ce2", False),
    "gguf-gsq": ("GSQ-RCO", "#ee7fac", False),
    "exl3-sc": ("EXL3 SC", None, True),
    "exl3": ("EXL3 plain", None, True),
    "gguf": ("bartowski", None, False),
    "gguf-ks": ("ik KS", None, False),
    "mlx": ("MLX", None, False),
    "mlx-dwq": ("MLX DWQ", None, False),
}


def curve(cid: str, key: str) -> list[tuple[float, float]]:
    return sorted((p["bpw"], p[key]) for p in PTS if p["curve"] == cid and p.get(key) is not None)


class Panel:
    def __init__(self, x0, y0, w, h, xr, yr):
        self.x0, self.y0, self.w, self.h, self.xr, self.yr = x0, y0, w, h, xr, yr

    def X(self, v):
        return self.x0 + (v - self.xr[0]) / (self.xr[1] - self.xr[0]) * self.w

    def Y(self, v):
        lo, hi = math.log10(self.yr[0]), math.log10(self.yr[1])
        return self.y0 + self.h - (math.log10(v) - lo) / (hi - lo) * self.h

    def inside(self, x, y):
        return self.xr[0] <= x <= self.xr[1] and self.yr[0] <= y <= self.yr[1]


def axes(p: Panel, title: str, xticks, yticks, out: list[str], ylabel: bool):
    out.append(f"<text x='{p.x0}' y='{p.y0 - 14}' {FONT} font-size='15' font-weight='600' fill='{TEXT}'>{title}</text>")
    for t in yticks:
        y = p.Y(t)
        out.append(f"<line x1='{p.x0}' x2='{p.x0 + p.w}' y1='{y:.1f}' y2='{y:.1f}' stroke='{GRID}' stroke-width='1'/>")
        out.append(f"<text x='{p.x0 - 8}' y='{y + 4:.1f}' {FONT} font-size='12' fill='{TEXT2}' text-anchor='end'>{t:g}</text>")
    for t in xticks:
        x = p.X(t)
        out.append(f"<line x1='{x:.1f}' x2='{x:.1f}' y1='{p.y0 + p.h}' y2='{p.y0 + p.h + 5}' stroke='{AXIS}'/>")
        out.append(f"<text x='{x:.1f}' y='{p.y0 + p.h + 20}' {FONT} font-size='12' fill='{TEXT2}' text-anchor='middle'>{t:g}</text>")
    out.append(f"<line x1='{p.x0}' x2='{p.x0 + p.w}' y1='{p.y0 + p.h}' y2='{p.y0 + p.h}' stroke='{AXIS}'/>")
    out.append(f"<text x='{p.x0 + p.w / 2}' y='{p.y0 + p.h + 42}' {FONT} font-size='12' fill='{TEXT2}' "
               f"text-anchor='middle'>Bits per weight (whole text model, embedding included)</text>")
    if ylabel:
        out.append(f"<text transform='translate({p.x0 - 52},{p.y0 + p.h / 2}) rotate(-90)' {FONT} font-size='12' "
                   f"fill='{TEXT2}' text-anchor='middle'>KL from full model (log scale, lower is better)</text>")


def line(p: Panel, pts, color, dashed, width, out):
    pts = [q for q in pts if p.inside(*q)]
    if len(pts) < 1:
        return
    d = " ".join(f"{'M' if i == 0 else 'L'}{p.X(x):.1f},{p.Y(y):.1f}" for i, (x, y) in enumerate(pts))
    dash = " stroke-dasharray='6 4'" if dashed else ""
    out.append(f"<path d='{d}' fill='none' stroke='{color}' stroke-width='{width}' stroke-linejoin='round'{dash}/>")
    for x, y in pts:
        r = 4.5 if width >= 2 else 3
        out.append(f"<circle cx='{p.X(x):.1f}' cy='{p.Y(y):.1f}' r='{r}' fill='{color}' stroke='{SURF}' stroke-width='2'/>")


def labels(p: Panel, items, out, min_gap=15):
    """items: (x_data, y_data, text, color or None). Labels in a column right of the plot, at the height of each
    curve's last point, nudged apart, with a thin leader line from the point."""
    col = p.x0 + p.w + 14
    placed = sorted(([p.X(x), p.Y(y), p.Y(y), t, c] for x, y, t, c in items), key=lambda r: r[1])
    for i in range(1, len(placed)):
        if placed[i][2] - placed[i - 1][2] < min_gap:
            placed[i][2] = placed[i - 1][2] + min_gap
    over = placed[-1][2] - (p.y0 + p.h) if placed else 0
    if over > 0:
        for r in placed:
            r[2] -= over
        for i in range(len(placed) - 2, -1, -1):
            if placed[i + 1][2] - placed[i][2] < min_gap:
                placed[i][2] = placed[i + 1][2] - min_gap
    for px, py, ly, t, c in placed:
        out.append(f"<polyline points='{px + 6:.1f},{py:.1f} {col - 14:.1f},{py:.1f} {col - 4:.1f},{ly:.1f}' "
                   f"fill='none' stroke='{GRID if not c else AXIS}' stroke-width='1'/>")
        w = "600" if c else "400"
        out.append(f"<text x='{col:.1f}' y='{ly + 4:.1f}' {FONT} font-size='12' font-weight='{w}' "
                   f"fill='{TEXT if c else TEXT2}'>{t}</text>")


def fig1() -> str:
    W, H = 720, 870
    out = [f"<svg xmlns='http://www.w3.org/2000/svg' viewBox='0 0 {W} {H}' width='{W}' height='{H}'>",
           f"<rect width='{W}' height='{H}' fill='{SURF}'/>"]
    xr, yr = (2.0, 5.0), (0.01, 0.5)
    for i, (key, title) in enumerate((("wiki", "WikiText"), ("chat", "Chat text"))):
        p = Panel(90, 50 + i * 385, 400, 300, xr, yr)
        axes(p, title, [2, 2.5, 3, 3.5, 4, 4.5, 5], [0.01, 0.02, 0.05, 0.1, 0.2, 0.5], out, ylabel=True)
        items = []
        for cid, (lab, col, tr) in list(SERIES.items())[::-1]:  # context first, highlighted on top
            c = curve(cid, key)
            line(p, c, col or CONTEXT, not tr, 2.25 if col else 1.25, out)
            vis = [q for q in c if p.inside(*q)]
            if vis:
                items.append((vis[-1][0], vis[-1][1], lab, col))
        labels(p, items, out)
    out.append(f"<text x='20' y='{H - 32}' {FONT} font-size='12' fill='{TEXT2}'>Qwen3.8-27B. Solid lines are trellis "
               f"formats, dashed are not. Off the chart: the 2-bit</text>")
    out.append(f"<text x='20' y='{H - 14}' {FONT} font-size='12' fill='{TEXT2}'>MLX (KL 1.46 / 1.70) and MLX DWQ "
               f"(0.82 / 0.91) files.</text>")
    out.append("</svg>")
    return "\n".join(out)


def fig2() -> str:
    W, H = 720, 850
    out = [f"<svg xmlns='http://www.w3.org/2000/svg' viewBox='0 0 {W} {H}' width='{W}' height='{H}'>",
           f"<rect width='{W}' height='{H}' fill='{SURF}'/>"]
    xr, yr = (2.3, 4.8), (0.01, 0.4)
    for i, (key, title) in enumerate((("wiki", "WikiText"), ("chat", "Chat text"))):
        p = Panel(90, 50 + i * 375, 400, 290, xr, yr)
        axes(p, title, [2.5, 3, 3.5, 4, 4.5], [0.01, 0.02, 0.05, 0.1, 0.2], out, ylabel=True)
        items = []
        for cid, lab, col, tr in (("gguf-ks", "IQn_KS (not trellis)", "#6a4ce2", False),
                                  ("gguf-kt", "IQn_KT (trellis)", "#f47230", True)):
            c = curve(cid, key)
            line(p, c, col, not tr, 2.25, out)
            items.append((c[-1][0], c[-1][1], lab, col))
        labels(p, items, out, min_gap=16)
    out.append(f"<text x='20' y='{H - 32}' {FONT} font-size='12' fill='{TEXT2}'>Qwen3.8-27B, ik_llama.cpp. Same "
               f"author, tools, importance data and engine. The recipes</text>")
    out.append(f"<text x='20' y='{H - 14}' {FONT} font-size='12' fill='{TEXT2}'>also differ in embedding type and a "
               f"few tensors' types.</text>")
    out.append("</svg>")
    return "\n".join(out)


def fig3() -> str:
    """Best trellis file against best non-trellis file, as published, at each bartowski quality level."""
    nums = json.loads((HERE.parent / "results" / "post1_numbers.json").read_text())["trellis"]
    levels = ["2.69", "2.76", "3.77", "4.56"]
    W, H = 720, 560
    x0, y0, w, h = 90, 60, 480, 360
    yr = (-0.6, 0.8)
    POS = {lv: i for i, lv in enumerate(levels)}
    X = lambda v: x0 + w * (POS[f'{v:.2f}'] + 0.5) / len(levels)
    NAMES = {'2.69': 'IQ2_XXS', '2.76': 'IQ2_XS', '3.77': 'IQ3_XXS', '4.56': 'IQ3_M'}
    Y = lambda v: y0 + h - (v - yr[0]) / (yr[1] - yr[0]) * h
    out = [f"<svg xmlns='http://www.w3.org/2000/svg' viewBox='0 0 {W} {H}' width='{W}' height='{H}'>",
           f"<rect width='{W}' height='{H}' fill='{SURF}'/>",
           f"<text x='{x0}' y='{y0 - 22}' {FONT} font-size='15' font-weight='600' fill='{TEXT}'>Best trellis file against "
           f"best non-trellis file</text>"]
    for t in (-0.6, -0.4, -0.2, 0.0, 0.2, 0.4, 0.6, 0.8):
        out.append(f"<line x1='{x0}' x2='{x0 + w}' y1='{Y(t):.1f}' y2='{Y(t):.1f}' stroke='{AXIS if t == 0 else GRID}' "
                   f"stroke-width='{1.5 if t == 0 else 1}'/>")
        out.append(f"<text x='{x0 - 8}' y='{Y(t) + 4:.1f}' {FONT} font-size='12' fill='{TEXT2}' text-anchor='end'>{t:+.1f}</text>")
    out.append(f"<text x='{x0 + 8}' y='{Y(0.72):.1f}' {FONT} font-size='11' fill='{TEXT2}'>↑ trellis needs fewer bits</text>")
    out.append(f"<text x='{x0 + 8}' y='{Y(-0.52):.1f}' {FONT} font-size='11' fill='{TEXT2}'>↓ non-trellis needs fewer bits</text>")
    for lv in levels:
        x = X(float(lv))
        out.append(f"<line x1='{x:.1f}' x2='{x:.1f}' y1='{y0 + h}' y2='{y0 + h + 5}' stroke='{AXIS}'/>")
        out.append(f"<text x='{x:.1f}' y='{y0 + h + 20}' {FONT} font-size='12' fill='{TEXT2}' text-anchor='middle'>{lv} bpw</text>")
        out.append(f"<text x='{x:.1f}' y='{y0 + h + 35}' {FONT} font-size='11' fill='{TEXT2}' text-anchor='middle'>({NAMES[lv]})</text>")
    out.append(f"<text x='{x0 + w / 2}' y='{y0 + h + 58}' {FONT} font-size='12' fill='{TEXT2}' text-anchor='middle'>"
               f"Quality level: the KL of this bartowski file</text>")
    out.append(f"<text transform='translate({x0 - 52},{y0 + h / 2}) rotate(-90)' {FONT} font-size='12' fill='{TEXT2}' "
               f"text-anchor='middle'>Gap in bits per weight at equal KL</text>")
    for key, lab, col, dx in (("wiki", "WikiText", "#444444", -5), ("chat", "Chat text", "#257de0", 5)):
        pts = []
        for lv in levels:
            r = nums[f"{lv}/{key}/published"]
            if r["gap_bpw"] is None:
                continue
            x = X(float(lv)) + dx
            lo, hi = r["ci90"]
            out.append(f"<line x1='{x:.1f}' x2='{x:.1f}' y1='{Y(lo):.1f}' y2='{Y(hi):.1f}' stroke='{col}' stroke-width='1.5'/>")
            pts.append((x, Y(r["gap_bpw"]), bool(r.get("smallest_file"))))
        d = " ".join(f"{'M' if i == 0 else 'L'}{x:.1f},{y:.1f}" for i, (x, y, _) in enumerate(pts))
        out.append(f"<path d='{d}' fill='none' stroke='{col}' stroke-width='2'/>")
        for x, y, cens in pts:
            fill = SURF if cens else col
            out.append(f"<circle cx='{x:.1f}' cy='{y:.1f}' r='5' fill='{fill}' stroke='{col}' stroke-width='2'/>")
        out.append(f"<text x='{pts[-1][0] + 14:.1f}' y='{pts[-1][1] + 4:.1f}' {FONT} font-size='12' font-weight='600' fill='{TEXT}'>{lab}</text>")
    for j, t in enumerate(("Qwen3.8-27B, files as published. Bars: 90% intervals over text windows.",
                           "Hollow points: a best file is the smallest of its format and already beats",
                           "the level, so the true gap there is uncertain.")):
        out.append(f"<text x='20' y='{H - 50 + 18 * j}' {FONT} font-size='12' fill='{TEXT2}'>{t}</text>")
    out.append("</svg>")
    return "\n".join(out)


if __name__ == "__main__":
    (HERE / "fig1_quality_vs_size.svg").write_text(fig1())
    (HERE / "fig3_kt_vs_ks.svg").write_text(fig2())
    (HERE / "fig2_trellis_gap_by_level.svg").write_text(fig3())
    print("wrote figures 1-3 in", HERE)
