# Test B: speed and memory on M3 Ultra (256 GB Mac Studio)

From `study/results/b_speed.jsonl` (`python3 study/speed_b.py table`). Run on 2026-12-30 and 2026-12-31 on
`meatloafs-Mac-Studio.local` (**Apple M3 Ultra, 256 GB unified memory, macOS 26.6.2**), with models on the internal
NVMe SSD, context `40,960`, `256` generated tokens per rep (greedy, 3 reps + 1 warm-up per prompt length),
`cooldown = 30 s`, and `llama.cpp`-family engines with mmap off (`--load-mode none -fa on -ctk f16 -ctv f16 -b 2048 -ub 512`).

**Note per `study/PROTOCOL.md`:** These are **M3 Ultra** numbers and must not be mixed with M5 Max rows.

## Pinned Engines
- `llama.cpp`: `779b413a673d8c05b3be7c7108bf5d5e45841f9b` (Release, `-DGGML_METAL=ON -DLLAMA_CURL=OFF`)
- `mlx-lm`: `0.32.2` with `mlx 0.32.4` (Python `3.14.11`)
- `MLXL3`: `EnriqueGalindo/mlxl3` `f8cb3ff4c8242df221c9f095a3e85a371fa44ed0` (v2.0.39, backend `mlx`, MLX `0.32.2`)
- `ik_llama.cpp`: `9513b3d44f480fd83fe26fa55eaad77f582019ba` (Release, `-DGGML_METAL=ON -DLLAMA_CURL=OFF`)
- `nari-llama.cpp`: `nari-labs/nari-llama.cpp` `2644f7de461c27675eef373faa1776f20b393004` (Release, `-DGGML_METAL=ON -DLLAMA_CURL=OFF`, built without prebuilt web UI assets)

## Summary Table (`17` of `18` `B_ROWS`, sorted by `agent_request_s`)

| Row | Engine | Loaded GiB | Peak GiB | Prefill 1k / 8k / 32k (tok/s) | Decode 1k / 8k / 32k (tok/s) | Agent request (s) | vs `mlx-4bit` | Thermal |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | --- |
| `mlx-2bit` | `mlx` | 1.76 *(lazy)* | 34.24 | 429.5 / 436.2 / 393.8 | 49.74 / 45.73 / 41.64 | **105.3** | 0.93× | No warning |
| `mlx-3bit` | `mlx` | 3.90 *(lazy)* | 37.37 | 428.2 / 437.7 / 390.8 | 41.93 / 38.78 / 35.64 | **109.9** | 0.97× | No warning |
| **`mlx-4bit`** *(deciding)* | `mlx` | 2.32 *(lazy)* | 40.51 | **428.0 / 436.6 / 394.8** | 36.19 / 34.76 / 31.50 | **112.8** | 1.00× | No warning |
| `gguf-IQ2_XXS` | `llama` | 11.18 | **24.42** | 417.0 / 409.5 / 364.7 | 37.77 / 35.54 / 32.18 | 118.8 | 1.05× | No warning |
| **`gguf-IQ3_XXS`** *(deciding)* | `llama` | 14.40 | **27.63** | 415.0 / 407.8 / 363.2 | **36.45 / 35.25 / 31.91** | 119.4 | 1.06× | No warning |
| `gsq-IQ3_S` | `llama` | 14.09 | 27.34 | 414.8 / 407.2 / 362.9 | 35.47 / 34.16 / 31.41 | 120.0 | 1.06× | No warning |
| `gguf-Q4_K_M` | `llama` | 19.16 | 32.39 | 406.4 / 400.6 / 357.7 | 33.34 / 32.25 / 29.55 | 123.3 | 1.09× | No warning |
| `mlx-8bit` | `mlx` | 3.54 *(lazy)* | 53.04 | 414.4 / 432.5 / 388.3 | 22.15 / 21.68 / 20.34 | 131.6 | 1.17× | No warning |
| `gguf-Q8_0` | `llama` | 29.83 | 43.07 | 421.1 / 415.1 / 369.5 | 23.33 / 22.77 / 21.46 | 133.2 | 1.18× | No warning |
| `nariq-3.0` | `nariq` | 12.57 | 24.10 | 91.9 / 92.0 / 89.5 | 10.77 / 10.65 / 10.32 | 454.4 | 4.03× | No warning |
| `ik-IQ3_KS` | `ik` | 13.47 | 29.42 | 176.6 / 164.1 / 106.6 | 3.49 / 3.36 / 3.25 | 607.9 | 5.39× | No warning |
| `exl3-4.00` | `mlxl3` | 0.00* | 0.01* | 51.5 / 51.3 / 50.6 | 24.94 / 24.39 / 22.66 | 676.5 | 6.00× | No warning |
| `ik-IQ2_KT` | `ik` | 10.93 | 26.87 | 156.6 / 147.6 / 99.0 | 2.95 / 2.94 / 2.83 | 676.6 | 6.00× | No warning |
| `exl3-2.00` | `mlxl3` | 0.00* | 0.01* | 50.3 / 50.0 / 49.4 | 25.60 / 24.90 / 22.98 | 691.3 | 6.13× | No warning |
| `exl3-3.00` | `mlxl3` | 0.00* | 0.01* | 48.8 / 48.7 / 48.0 | 24.12 / 23.79 / 22.05 | 712.0 | 6.31× | No warning |
| `exl3-6.00` | `mlxl3` | 0.00* | 0.01* | 47.9 / 47.7 / 47.1 | 23.08 / 22.81 / 21.25 | 726.5 | 6.44× | No warning |
| `ik-IQ4_KT` | `ik` | 16.07 | 32.07 | 103.6 / 99.4 / 75.3 | 2.43 / 2.43 / 2.35 | 850.5 | 7.54× | No warning |

*\*`mlxl3` spawns a child worker process; `speed_b.py` only polls the parent PID's footprint, so `0.00 / 0.01 GiB` reflects the wrapper process, not the model's real memory footprint.*

## Key Observations
1. **Main stacks dominate by 4× to 7.5×:** Every `mlx-lm` and `llama.cpp` row finishes the modeled 32k-prompt / 1k-reply agent request in **105–133 s**, while all specialized/trellis forks take **454–851 s**.
2. **Deciding pair (`gguf-IQ3_XXS` vs `mlx-4bit`):** `mlx-4bit` finishes **5.5% faster** (`112.8` vs `119.4 s`) — inside the protocol's **15% tie-break margin**, where Step 4 selects **`mlx-lm`** (Python model code editable without rebuilding).
3. **`mlx-lm` vs `llama.cpp` tradeoff holds across all bit widths:** `mlx-lm` leads 32k prefill (`+5.1%` to `+8.7%`) and total `agent_request_s`, while `llama.cpp` uses **10.0–12.9 GiB less peak RAM** at 40k context and slightly edges decode at matched points.
4. **MLXL3 portable (pre-M5) path is compute/launch-bound:** All four `exl3-*` rows flatline at **47–51 tok/s prefill** and **21–23 tok/s decode** at 32k regardless of whether the file is 2 bpw (`8.98 GiB`) or 6 bpw (`20.31 GiB`).
5. **`ik_llama.cpp` Metal collapse at `9513b3d4`:** All three `_KS`/`_KT` rows drop to **2.35–3.25 tok/s decode** (roughly **10× slower** than `llama.cpp`!), and `nariq-3.0` runs at **89.5 tok/s prefill / 10.32 tok/s decode**.
6. **Unrun row:** `mlx-dwq-3` was omitted because it is not hosted on Hugging Face or stored in `meatyServer:/data/bulk/trellis-models/mlx/` (it requires a separate `mlx_lm.dwq` run).
