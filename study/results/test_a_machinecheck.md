# Test A: machine check

`run_a.py machinecheck`, before any row from the Air joined a curve measured on the M5 Max: the anchor's WikiText KL
(bartowski `IQ3_XXS`, llama.cpp) on both machines.

| Machine | KL, WikiText | Source |
|---|---|---|
| M5 Max | 0.087481 | `results/raw/Qwen3.8-27B-IQ3_XXS.gguf__llama-m5max.json` |
| MacBook Air | 0.087547 | `results/raw/Qwen3.8-27B-IQ3_XXS.gguf__llama-air.json` |

The analysis uses the Air's row (`...__llama.json`, same value as `...__llama-air.json`). Spread 0.0001, against the limit of 0.005: rows from the two machines can share a curve. Recorded at the time in
commit dacd08d; this file added 2026-12-07 so the write-up can cite it (post 1 review, R2 m9).
