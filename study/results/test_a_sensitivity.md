# Test A: post-hoc checks on the verdict

Computed 2026-12-07 after the analysis (`test_a_quality.md`), to see whether the verdict rests on anything fragile.
Not part of the decision rule; for the write-up.

## The embedding table

EXL3 files keep the input embedding at 16 bits (2.37 GiB on Qwen3.8-27B); the GGUF anchor stores it in 0.67 GiB. The
decision compares files as published. Shifting the EXL3 curves left by a smaller embedding:

| EXL3 embedding | q3 wiki | q3 chat | q2 wiki | q2 chat |
|---|---|---|---|---|
| 16-bit, as published (the decision) | -0.573 | -0.724 | -0.574 | -0.610 |
| 8-bit, as measured on `exl3-3.00-q8emb` (-1.185 GiB, KL unchanged) | -0.176 | -0.327 | -0.176 | -0.213 |
| as small as the anchor's (-1.70 GiB, hypothetical) | -0.002 | -0.154 | -0.003 | -0.040 |

Gap in bits per weight; positive would mean EXL3 needs fewer. Most of EXL3's deficit is its 16-bit embedding. With an
embedding as small as GGUF's, EXL3's trellis-quantized weights roughly tie the best other formats; they do not lead by
0.5 bits per weight anywhere.

## The 2-bit point without "smallest file" entries

Curves that interpolate at the q2 point (GiB needed): wiki: exl3-sc 8.41, gguf 8.04, gguf-ks 7.75, gguf-nariq 6.78,
mlx 10.45, mlx-dwq 10.03; chat: exl3-sc 8.10, gguf 8.04, gguf-ks 7.64, mlx 10.41, mlx-dwq 9.97. Interpolated
competitors alone (ik's `_KS`, NariQ on WikiText, bartowski) already need fewer GiB than EXL3, so the q2 verdict does
not depend on the rule for curves that beat the point at their smallest file.
