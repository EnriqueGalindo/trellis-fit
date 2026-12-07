# Test A, post-hoc: trellis against non-trellis

Descriptive, computed 2026-12-07 after test A's verdict, for the write-up; not part of the decision rule. Script: `study/a_trellis_family.py`. Positive gap = the trellis side needs fewer bits per weight for the same KL. 90% intervals from a paired bootstrap over windows.

## 1. Same toolkit: ik_llama.cpp `IQn_KT` (trellis) against `IQn_KS` (not trellis)

Bits per weight the KS curve needs to reach each KT file's KL, minus the KT file's own. The KS curve has three points, so values between them are interpolated over wide steps; treat the size of the gaps as approximate and their sign and trend as the finding.

| KT file (bpw) | KS file (bpw) | KL KT / KS, wiki | Gap, wiki | 90% interval | KL KT / KS, chat | Gap, chat | 90% interval |
|---|---|---|---|---|---|---|---|
| ik-IQ2_KT (2.6) | ik-IQ2_KS (2.5) | 0.2667 / 0.3181 | +0.032 | +0.009 to +0.058 | 0.1976 / 0.3070 | +0.167 | +0.102 to +0.228 |
| ik-IQ3_KT (3.43) | ik-IQ3_KS (3.47) | 0.0893 / 0.0885 | +0.031 | -0.008 to +0.084 | 0.0534 / 0.0625 | +0.160 | +0.126 to +0.199 |
| ik-IQ4_KT (4.34) | ik-IQ4_KS (4.59) | 0.0397 / 0.0292 | -0.060 | -0.179 to +0.055 | 0.0193 / 0.0149 | +0.049 | +0.002 to +0.096 |

## 2. Families: best trellis curve against best non-trellis curve

At the KL of each measured bartowski level. EXL3 as published, with its 16-bit embedding.

| Level (bpw) | Gap, wiki | 90% interval | Best trellis / other | Gap, chat | 90% interval | Best trellis / other |
|---|---|---|---|---|---|---|
| gguf-IQ2_XXS (2.69) | -0.025 | -0.083 to +0.030 | gguf-nariq / gguf-ud | +0.141 | +0.141 to +0.141 | gguf-nariq / gguf-ud |
| gguf-IQ2_XS (2.76) | -0.055 | -0.137 to +0.035 | gguf-nariq / gguf-ud | +0.141 | +0.141 to +0.141 | gguf-nariq / gguf-ud |
| gguf-IQ3_XXS (3.77) | -0.357 | -0.448 to -0.293 | gguf-kt / gguf-ud | +0.528 | +0.460 to +0.600 | gguf-nariq / gguf-gsq |
| gguf-IQ3_M (4.56) | -0.222 | -0.345 to -0.039 | gguf-kt / gguf-ud | +0.512 | -0.066 to +0.585 | gguf-nariq / gguf-gsq |
