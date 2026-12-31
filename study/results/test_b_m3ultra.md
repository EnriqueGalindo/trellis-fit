# Test B: speed and memory on M3 Ultra (256 GB Mac Studio)

From `study/results/b_speed.jsonl` (`python3 study/speed_b.py table`). Run on 2026-12-30 on
`meatloafs-Mac-Studio.local` (**Apple M3 Ultra, 256 GB unified memory, macOS 26.6.2**), with models on the internal
NVMe SSD, context `40,960`, `256` generated tokens per rep (greedy, 3 reps + 1 warm-up per prompt length),
`cooldown = 30 s`, and `llama.cpp` mmap off (`--load-mode none -fa on -ctk f16 -ctv f16 -b 2048 -ub 512`).

**Note per `study/PROTOCOL.md`:** These are **M3 Ultra** numbers and must not be mixed with M5 Max rows.

## Pinned Engines
- `llama.cpp`: `779b413a673d8c05b3be7c7108bf5d5e45841f9b` (Release, `-DGGML_METAL=ON -DLLAMA_CURL=OFF`)
- `mlx-lm`: `0.32.2` with `mlx 0.32.4` (Python `3.14.11`)

## Summary Table

| Machine | Row | Engine | Loaded GiB | Peak GiB | Prefill 1k / 8k / 32k (tok/s) | Decode 1k / 8k / 32k (tok/s) | Agent request (s) | Thermal |
| --- | --- | --- | ---: | ---: | ---: | ---: | ---: | --- |
| `m3ultra` | `gguf-IQ2_XXS` | `llama` | 11.18 | 24.42 | 417.0 / 409.5 / 364.7 | 37.77 / 35.54 / 32.18 | 118.8 | No warning |
| `m3ultra` | `gsq-IQ3_S` | `llama` | 14.09 | 27.34 | 414.8 / 407.2 / 362.9 | 35.47 / 34.16 / 31.41 | 120.0 | No warning |
| `m3ultra` | **`gguf-IQ3_XXS`** *(deciding)* | `llama` | 14.40 | **27.63** | 415.0 / 407.8 / 363.2 | **36.45 / 35.25 / 31.91** | 119.4 | No warning |
| `m3ultra` | `gguf-Q4_K_M` | `llama` | 19.16 | 32.39 | 406.4 / 400.6 / 357.7 | 33.34 / 32.25 / 29.55 | 123.3 | No warning |
| `m3ultra` | `gguf-Q8_0` | `llama` | 29.83 | 43.07 | 421.1 / 415.1 / 369.5 | 23.33 / 22.77 / 21.46 | 133.2 | No warning |
| `m3ultra` | **`mlx-4bit`** *(deciding)* | `mlx` | 2.32 *(lazy)* | 40.51 | **428.0 / 436.6 / 394.8** | 36.19 / 34.76 / 31.50 | **112.8** | No warning |
| `m3ultra` | `mlx-8bit` | `mlx` | 3.54 *(lazy)* | 53.04 | 414.4 / 432.5 / 388.3 | 22.15 / 21.68 / 20.34 | 131.6 | No warning |

## Key Observations
1. **Deciding pair (`gguf-IQ3_XXS` vs `mlx-4bit`):** `mlx-4bit` finishes the modeled 32k-prompt / 1k-reply agent request **5.5% faster** (`112.8` vs `119.4 s`) — inside the protocol's **15% tie-break margin**, where Step 4 selects **`mlx-lm`** (Python model code editable without rebuilding).
2. **Prefill vs decode split holds across bit widths:** `mlx-lm` leads 32k prefill at both matched points (`+8.7%` on `mlx-4bit` vs `gguf-IQ3_XXS`; `+5.1%` on `mlx-8bit` vs `gguf-Q8_0`), while `llama.cpp` slightly leads decode at every matched point (`31.91` vs `31.50` tok/s; `21.46` vs `20.34` tok/s).
3. **Peak memory:** `llama.cpp` uses **10.0–12.9 GiB less peak RAM** than `mlx-lm` at 40k context (`27.63` vs `40.51 GiB` for the deciding pair; `43.07` vs `53.04 GiB` at 8-bit).
4. **Remaining `B_ROWS` not yet run on M3 Ultra:** `mlx-2bit`, `mlx-3bit`, `mlx-dwq-3`, `exl3-*`, `ik-*`, and `nariq-3.0`.
