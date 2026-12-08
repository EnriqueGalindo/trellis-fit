# Blog post 1: numbers (post-hoc, descriptive)

Script: `study/post1_numbers.py`. Not part of the decision rule. EXL3 includes turboderp's SCP files (exllamav3, CUDA). 8-bit embedding shift: 1.183 GiB (exl3-3.00 minus exl3-3.00-q8emb). Gaps in bits per weight; positive means the first side needs fewer bits. 90% intervals: paired bootstrap over text windows; they do not cover which files exist or how curves are drawn between them.

## EXL3 against the best of the rest

| Level | Text | As published | 8-bit EXL3 embedding | Layers only | As published, interpolated curves only |
|---|---|---|---|---|---|
| 2.7 | wiki | -0.54 (-0.59 to -0.50), exl3-scp vs gguf-ud | -0.14 (-0.19 to -0.11), exl3-scp vs gguf-ud | +0.15 (+0.11 to +0.19), exl3-scp vs gguf-ud | -0.51 (-0.57 to -0.47), exl3-scp vs gguf-nariq |
| 2.7 | chat | -0.50 (-0.50 to -0.50), exl3-scp vs gguf-nariq | -0.10 (-0.10 to -0.10), exl3-scp vs gguf-nariq | +0.23 (+0.23 to +0.23), exl3-scp vs gguf-nariq | -0.15 (-0.21 to -0.08), exl3-sc vs gguf-ks |
| 3.8 | wiki | -0.52 (-0.58 to -0.47), exl3-scp vs gguf-ud | -0.12 (-0.18 to -0.07), exl3-scp vs gguf-ud | +0.14 (+0.09 to +0.20), exl3-scp vs gguf-ud | -0.52 (-0.58 to -0.47), exl3-scp vs gguf-ud |
| 3.8 | chat | -0.49 (-0.56 to -0.42), exl3-scp vs gguf-nariq | -0.09 (-0.16 to -0.02), exl3-scp vs gguf-nariq | +0.21 (+0.13 to +0.27), exl3-scp vs gguf-nariq | -0.49 (-0.56 to -0.42), exl3-scp vs gguf-nariq |

## Best trellis file against best non-trellis file, at the KL of each measured bartowski level (bpw)

| Level | Text | As published | Layers only |
|---|---|---|---|
| 2.69 | wiki | -0.03 (-0.09 to +0.03), gguf-nariq vs gguf-ud; at smallest file: gguf-ud | +0.15 (+0.11 to +0.20), exl3-scp vs gguf-ud; at smallest file: gguf-ud |
| 2.69 | chat | +0.14 (+0.14 to +0.14), gguf-nariq vs gguf-ud; at smallest file: gguf-nariq, gguf-ud | +0.34 (+0.34 to +0.34), exl3-scp vs gguf-ud; at smallest file: exl3-scp, gguf-ud |
| 2.76 | wiki | -0.05 (-0.14 to +0.03), gguf-nariq vs gguf-ud; at smallest file: gguf-ud | +0.14 (+0.10 to +0.18), exl3-scp vs gguf-ud; at smallest file: gguf-ud |
| 2.76 | chat | +0.14 (+0.14 to +0.14), gguf-nariq vs gguf-ud; at smallest file: gguf-nariq, gguf-ud | +0.34 (+0.34 to +0.34), exl3-scp vs gguf-ud; at smallest file: exl3-scp, gguf-ud |
| 3.77 | wiki | -0.36 (-0.45 to -0.29), gguf-kt vs gguf-ud | +0.14 (+0.09 to +0.20), exl3-scp vs gguf-ud |
| 3.77 | chat | +0.53 (+0.46 to +0.60), gguf-nariq vs gguf-gsq | +0.71 (+0.67 to +0.74), exl3-scp vs gguf-gsq |
| 4.56 | wiki | -0.22 (-0.34 to -0.03), gguf-kt vs gguf-ud | -0.19 (-0.31 to -0.02), gguf-kt vs gguf-ud |
| 4.56 | chat | +0.51 (+0.00 to +0.59), gguf-nariq vs gguf-gsq | +0.67 (+0.62 to +0.71), exl3-scp vs gguf-gsq |
