"""Build the Meaty Blog version of post 1: front matter, figures inlined, images renamed.

  python3 study/blog/make_meaty.py   writes study/blog/meaty/<slug>.md and its images

The hero image (meaty/<slug>-hero.png) is made separately and kept as committed.
Images are referenced by the bucket URL the blog's sync script rewrites to ./ refs.
"""
import re
import shutil
from pathlib import Path

HERE = Path(__file__).parent
OUT = HERE / "meaty"
SLUG = "trellis-quantization-2-3-bits"
URL = "https://storage.googleapis.com/meatyblog-content/images/"

FIGS = {
    "1": ("fig1_quality_vs_size.png",
          "Two panels of quality against size for 40 files in eleven formats, WikiText above and chat text below. "
          "Trellis formats are solid lines, the others dashed. On WikiText the lowest curves at each size "
          "are codebook formats; on chat they are trellis formats.",
          "Figure 1. Quality (KL divergence from the full model, lower is better) against size for every format, "
          "WikiText above, chat below. Solid lines are trellis formats, dashed are not."),
    "2": ("fig2_trellis_gap_by_level.png",
          "The trellis edge in bits per weight at four quality levels. On WikiText it is -0.03 and -0.05 at 2.69 and "
          "2.76 bits, then -0.36 and -0.22 at 3.77 and 4.56 bits. On chat text it is +0.14, +0.14, +0.53 and +0.51.",
          "Figure 2. How many bits per weight the best trellis file saves over the best non-trellis file, at four "
          "quality levels, one line per text. Above zero, trellis needs fewer bits."),
    "3": ("fig3_kt_vs_ks.png",
          "ik_llama.cpp's trellis KT files against its KS files. The KT files need 0.03 to 0.17 fewer bits per weight "
          "at 2.6 and 3.4 bits, and about the same at 4.3 bits.",
          "Figure 3. ik_llama.cpp's trellis KT files against its non-trellis KS files."),
}

FRONT = f'''---
title: "Is trellis quantization best at 2 to 3 bits?"
date: 2026-12-08
description: "I measured 40 quantized files of one 27B model against the QTIP paper's claim. Trellis files are among the best, but their edge doesn't grow as bits fall."
slug: {SLUG}
heroImage: "{URL}{SLUG}-hero.png"
heroImageAlt: "The trellis edge in bits per weight at four quality levels: near zero or negative on WikiText, +0.14 rising to about +0.5 on chat text"
draft: false
---

'''


def main():
    body = (HERE / "post1_trellis.md").read_text().split("\n", 1)[1].lstrip("\n")
    body = body.replace("2-bit models in my last post)",
                        "2-bit models in [my last post](/posts/jima-2-bit-models-16gb-mac/))", 1)

    def fig(m):
        src, alt, cap = FIGS[m.group(1)]
        return f"![{alt}]({URL}{SLUG}-fig{m.group(1)}.png)\n\n*{cap}*"

    body, n = re.subn(r"\[Figure (\d): [^\]]*\]", fig, body, flags=re.S)
    assert n == 3, n
    OUT.mkdir(exist_ok=True)
    (OUT / f"{SLUG}.md").write_text(FRONT + body)
    for k, (src, _, _) in FIGS.items():
        shutil.copy(HERE / src, OUT / f"{SLUG}-fig{k}.png")
    print("wrote", OUT)


if __name__ == "__main__":
    main()
