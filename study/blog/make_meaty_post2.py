#!/usr/bin/env python3
"""Build the Meaty Blog bundle for Post 2: front matter, inline figures, slug-prefixed PNGs.

Matches the `publish-blog-post` skill format (`index.md` + `./<slug>-*.png`, `draft: true`).
"""
import re
import shutil
from pathlib import Path

HERE = Path(__file__).resolve().parent
OUT = HERE / "meaty-post2"
SLUG = "choosing-a-local-llm-engine-mac"

FIGS = {
    "1": ("fig1_agent_request_time.png",
          "Horizontal bar chart comparing modeled 32k-prompt plus 1k-reply agent request times across 17 rows and five engines on M3 Ultra: mlx-lm and llama.cpp finish in 105 to 133 seconds, while nari-llama.cpp, ik_llama.cpp, and MLXL3 take 454 to 851 seconds.",
          "Figure 1. Modeled agent request time (32k prompt + 1k reply, M3 Ultra, lower is better) across 17 of 18 B_ROWS and five pinned engines."),
    "2": ("fig2_prefill_vs_decode.png",
          "Three panels comparing mlx-lm and llama.cpp across whole-text bits per weight on M3 Ultra: mlx-lm leads 32k prefill at every point, llama.cpp slightly leads decode at matched points and uses 10 to 13 GiB less peak RAM at 40,960 context.",
          "Figure 2. mlx-lm vs llama.cpp on M3 Ultra across whole-text bits per weight: 32k prefill, 32k decode, and peak RAM at 40,960 context."),
    "3": ("fig3_mlxl3_flatline.png",
          "Two panels comparing MLXL3 on EXL3 2 to 6 bpw against llama.cpp GGUF across file size on M3 Ultra. MLXL3 flatlines around 47 to 51 tok/s prefill and 21 to 23 tok/s decode regardless of file size.",
          "Figure 3. MLXL3 portable (pre-M5) path across 2.0 to 6.0 bpw file sizes vs llama.cpp GGUF on M3 Ultra."),
}

FRONT = f'''---
title: "Should I keep building on a trellis engine, or move to the main stack?"
date: "2026-12-31T00:00-05:00"
description: "I ran my pre-registered engine study on a 256 GB M3 Ultra Mac Studio across 5 engines and 17 rows. Mainstream engines are 4 to 7.5x faster than every trellis fork I tested."
slug: {SLUG}
heroImage: "./{SLUG}-hero.png"
heroImageAlt: "Bar chart comparing 32k prompt plus 1k reply times on M3 Ultra: mlx-lm 112.8s and llama.cpp 119.4s vs nari-llama.cpp 454.4s, ik_llama.cpp 607.9s, and MLXL3 676.5s."
draft: true
---

'''


def main():
    body = (HERE / "post2_engine_choice.md").read_text().split("\n", 1)[1].lstrip("\n")

    def fig(m):
        _, alt, cap = FIGS[m.group(1)]
        return f"![{alt}](./{SLUG}-fig{m.group(1)}.png)\n\n*{cap}*"

    body, n = re.subn(r"\[Figure (\d): [^\]]*\]", fig, body, flags=re.S)
    assert n == 3, f"expected 3 figures, got {n}"

    OUT.mkdir(exist_ok=True)
    (OUT / "index.md").write_text(FRONT + body)
    shutil.copy(HERE / "hero_post2.png", OUT / f"{SLUG}-hero.png")
    for k, (src, _, _) in FIGS.items():
        shutil.copy(HERE / src, OUT / f"{SLUG}-fig{k}.png")
    print("wrote", OUT)


if __name__ == "__main__":
    main()
