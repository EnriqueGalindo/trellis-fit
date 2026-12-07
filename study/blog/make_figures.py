#!/usr/bin/env python3
"""Figures for the test A blog post, as standalone SVG (no plotting library), from study/results/test_a_quality.json.

  make_figures.py      writes study/blog/fig1_quality_vs_size.svg and fig2_kt_vs_ks.svg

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
                   f"fill='{TEXT2}' text-anchor='middle'>KL divergence from the full model (log scale, lower is better)</text>")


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
    W, H = 1200, 560
    out = [f"<svg xmlns='http://www.w3.org/2000/svg' viewBox='0 0 {W} {H}' width='{W}' height='{H}'>",
           f"<rect width='{W}' height='{H}' fill='{SURF}'/>"]
    xr, yr = (2.0, 5.0), (0.01, 0.5)
    for i, (key, title) in enumerate((("wiki", "WikiText"), ("chat", "Chat text"))):
        p = Panel(90 + i * 600, 60, 360, 400, xr, yr)
        axes(p, title, [2, 2.5, 3, 3.5, 4, 4.5, 5], [0.01, 0.02, 0.05, 0.1, 0.2, 0.5], out, ylabel=(i == 0))
        items = []
        for cid, (lab, col, tr) in list(SERIES.items())[::-1]:  # context first, highlighted on top
            c = curve(cid, key)
            line(p, c, col or CONTEXT, not tr, 2.25 if col else 1.25, out)
            vis = [q for q in c if p.inside(*q)]
            if vis:
                items.append((vis[-1][0], vis[-1][1], lab, col))
        labels(p, items, out)
    out.append(f"<text x='90' y='{H - 18}' {FONT} font-size='12' fill='{TEXT2}'>Qwen3.8-27B. Solid lines are trellis "
               f"formats, dashed are not. Off the chart: the 2-bit MLX (KL 1.46 / 1.70) and MLX DWQ (0.82 / 0.91) files.</text>")
    out.append("</svg>")
    return "\n".join(out)


def fig2() -> str:
    W, H = 1200, 520
    out = [f"<svg xmlns='http://www.w3.org/2000/svg' viewBox='0 0 {W} {H}' width='{W}' height='{H}'>",
           f"<rect width='{W}' height='{H}' fill='{SURF}'/>"]
    xr, yr = (2.3, 4.8), (0.01, 0.4)
    for i, (key, title) in enumerate((("wiki", "WikiText"), ("chat", "Chat text"))):
        p = Panel(90 + i * 600, 60, 360, 360, xr, yr)
        axes(p, title, [2.5, 3, 3.5, 4, 4.5], [0.01, 0.02, 0.05, 0.1, 0.2], out, ylabel=(i == 0))
        items = []
        for cid, lab, col, tr in (("gguf-ks", "IQn_KS (not trellis)", "#6a4ce2", False),
                                  ("gguf-kt", "IQn_KT (trellis)", "#f47230", True)):
            c = curve(cid, key)
            line(p, c, col, not tr, 2.25, out)
            items.append((c[-1][0], c[-1][1], lab, col))
        labels(p, items, out, min_gap=16)
    out.append(f"<text x='90' y='{H - 18}' {FONT} font-size='12' fill='{TEXT2}'>Qwen3.8-27B, ik_llama.cpp. Same "
               f"author, tools, importance data and engine. The recipes also differ in embedding type and a few tensors' types.</text>")
    out.append("</svg>")
    return "\n".join(out)


if __name__ == "__main__":
    (HERE / "fig1_quality_vs_size.svg").write_text(fig1())
    (HERE / "fig2_kt_vs_ks.svg").write_text(fig2())
    print("wrote", HERE / "fig1_quality_vs_size.svg", HERE / "fig2_kt_vs_ks.svg")
