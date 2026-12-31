---
title: "Trellis LLM engines tank on speed: up to 7.5x slower on Mac"
date: "2026-12-31T00:00-05:00"
description: "I benchmarked five Apple Silicon LLM engines across 17 model files on a 256 GB M3 Ultra Mac Studio. mlx-lm and llama.cpp finish long-context agent prompts 4 to 7.5x faster than every trellis fork."
slug: choosing-a-local-llm-engine-mac
heroImage: "./choosing-a-local-llm-engine-mac-hero.png"
heroImageAlt: "Bar chart comparing 32k prompt plus 1k reply times on M3 Ultra: mlx-lm 112.8s and llama.cpp 119.4s vs nari-llama.cpp 454.4s, ik_llama.cpp 607.9s, and MLXL3 676.5s."
draft: true
---

In [my last post](/posts/trellis-quantization-2-3-bits/), I checked whether trellis quantization earns its hype at 2 to 3 bits on a 27B model. It didn't win outright: codebook GGUFs tied or beat it on WikiText, trellis led on the model's own chat text, and the edge didn't grow at lower bit rates.

This post tests the rest of the story: how the engines themselves actually hold up on a Mac. I compared five Apple Silicon runtimes — **`mlx-lm`**, **`llama.cpp`**, **`MLXL3`**, **`ik_llama.cpp`**, and **`nari-llama.cpp`** — across model quality, day-one model support, converting and editing models locally, and speed and memory at 32k context on a 256 GB M3 Ultra Mac Studio.

The short version:

- **The mainstream engines crush every trellis fork on speed.** On a 32k-token prompt and a 1k-token reply, `mlx-lm` and `llama.cpp` finish in **105 to 133 seconds**. `nari-llama.cpp`, `ik_llama.cpp`, and `MLXL3` take **454 to 851 seconds** — **4.0× to 7.5× slower**.
- **On a 27B model, EXL3 doesn't beat the best GGUFs on quality per bit either.** At the same KL divergence, EXL3 needed **0.57 to 0.72 more bits per weight** than the best competing GGUF.
- **Between `mlx-lm` and `llama.cpp`, it's a speed-vs-memory tradeoff.** `mlx-lm` finishes the 32k agent prompt **5.5% faster** (112.8 s vs 119.4 s) and lets you tweak model code in Python without rebuilding. `llama.cpp` uses **10 to 13 GiB less RAM** at 40k context and runs slightly faster per generated token.

A few caveats up front. Everything here was measured on **one dense model (`Qwen3.8-27B`)** running on an **Apple M3 Ultra (256 GB)**, not a giant MoE like `Qwen3.5-397B-A17B`. I contribute to `MLXL3`, so I broke any tie against it. And `MLXL3` ships a separate M5-only execution path that an M3 Ultra doesn't use — its portable path is what's tested below.

## What I tested

To judge an engine for daily local agent work — long prompts, moderate replies — four things matter:

1. **Speed and memory.** Modeled time for a 32,000-token prompt and a 1,000-token reply, measured at 40,960 context with memory-mapping off so RAM comparisons are apples-to-apples.
2. **Quality per bit.** How much space a format needs to match a reference model's next-token probabilities (KL divergence).
3. **Model support.** How many newly released models actually run soon after launch.
4. **Local tooling.** Whether you can quantize from bf16, swap embedding precision, and load newer config layouts on your own Mac.

## Speed and memory: a 4× to 7.5× cliff

I benchmarked 17 model files across five pinned engines on the **Apple M3 Ultra Mac Studio (256 GB, macOS 26.6.2)**: `llama.cpp` (`779b413a`), `mlx-lm` (`0.32.2` / `mlx 0.32.4`), `MLXL3` (`v2.0.39` / `f8cb3ff4`), `ik_llama.cpp` (`9513b3d4`), and `nari-llama.cpp` (`2644f7de`). Every row ran greedy decoding with one warmup and three measured reps of 256 generated tokens at 1k, 8k, and 32k prompt lengths, with a 30-second cooldown between models. No thermal warnings fired.

![Horizontal bar chart comparing modeled 32k-prompt plus 1k-reply agent request times across 17 rows and five engines on M3 Ultra: mlx-lm and llama.cpp finish in 105 to 133 seconds, while nari-llama.cpp, ik_llama.cpp, and MLXL3 take 454 to 851 seconds.](./choosing-a-local-llm-engine-mac-fig1.png)

*Figure 1. Modeled agent request time (32k prompt + 1k reply, M3 Ultra, lower is better) across 17 model files and five engines.*

| Model | Engine | Loaded GiB | Peak GiB | Prefill 1k / 8k / 32k (tok/s) | Decode 1k / 8k / 32k (tok/s) | Agent request (s) | vs `mlx-4bit` |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| `mlx-2bit` | `mlx-lm` | 1.76 | 34.24 | 429.5 / 436.2 / 393.8 | 49.74 / 45.73 / 41.64 | **105.3** | 0.93× |
| `mlx-3bit` | `mlx-lm` | 3.90 | 37.37 | 428.2 / 437.7 / 390.8 | 41.93 / 38.78 / 35.64 | **109.9** | 0.97× |
| **`mlx-4bit`** *(quality-matched)* | `mlx-lm` | 2.32 | 40.51 | **428.0 / 436.6 / 394.8** | 36.19 / 34.76 / 31.50 | **112.8** | 1.00× |
| `gguf-IQ2_XXS` | `llama.cpp` | 11.18 | **24.42** | 417.0 / 409.5 / 364.7 | 37.77 / 35.54 / 32.18 | 118.8 | 1.05× |
| **`gguf-IQ3_XXS`** *(quality-matched)* | `llama.cpp` | 14.40 | **27.63** | 415.0 / 407.8 / 363.2 | **36.45 / 35.25 / 31.91** | 119.4 | 1.06× |
| `gsq-IQ3_S` | `llama.cpp` | 14.09 | 27.34 | 414.8 / 407.2 / 362.9 | 35.47 / 34.16 / 31.41 | 120.0 | 1.06× |
| `gguf-Q4_K_M` | `llama.cpp` | 19.16 | 32.39 | 406.4 / 400.6 / 357.7 | 33.34 / 32.25 / 29.55 | 123.3 | 1.09× |
| `mlx-8bit` | `mlx-lm` | 3.54 | 53.04 | 414.4 / 432.5 / 388.3 | 22.15 / 21.68 / 20.34 | 131.6 | 1.17× |
| `gguf-Q8_0` | `llama.cpp` | 29.83 | 43.07 | 421.1 / 415.1 / 369.5 | 23.33 / 22.77 / 21.46 | 133.2 | 1.18× |
| `nariq-3.0` | `nari-llama.cpp` | 12.57 | 24.10 | 91.9 / 92.0 / 89.5 | 10.77 / 10.65 / 10.32 | 454.4 | 4.03× |
| `ik-IQ3_KS` | `ik_llama.cpp` | 13.47 | 29.42 | 176.6 / 164.1 / 106.6 | 3.49 / 3.36 / 3.25 | 607.9 | 5.39× |
| `exl3-4.00` | `MLXL3` | 0.00* | 0.01* | 51.5 / 51.3 / 50.6 | 24.94 / 24.39 / 22.66 | 676.5 | 6.00× |
| `ik-IQ2_KT` | `ik_llama.cpp` | 10.93 | 26.87 | 156.6 / 147.6 / 99.0 | 2.95 / 2.94 / 2.83 | 676.6 | 6.00× |
| `exl3-2.00` | `MLXL3` | 0.00* | 0.01* | 50.3 / 50.0 / 49.4 | 25.60 / 24.90 / 22.98 | 691.3 | 6.13× |
| `exl3-3.00` | `MLXL3` | 0.00* | 0.01* | 48.8 / 48.7 / 48.0 | 24.12 / 23.79 / 22.05 | 712.0 | 6.31× |
| `exl3-6.00` | `MLXL3` | 0.00* | 0.01* | 47.9 / 47.7 / 47.1 | 23.08 / 22.81 / 21.25 | 726.5 | 6.44× |
| `ik-IQ4_KT` | `ik_llama.cpp` | 16.07 | 32.07 | 103.6 / 99.4 / 75.3 | 2.43 / 2.43 / 2.35 | 850.5 | 7.54× |

*\*`MLXL3` spawns a child worker process, so the footprint monitor only caught the wrapper PID (`0.00 / 0.01 GiB` does not reflect real model memory). `mlx-lm` "Loaded GiB" reflects lazy loading before the first prompt.*

*(One planned model, `mlx-dwq-3`, wasn't included because it isn't hosted on Hugging Face.)*

Three patterns jump straight off the table.

**1. There is no middle ground between mainstream and specialized engines.** Every `mlx-lm` and `llama.cpp` run finishes a 32k-prompt / 1k-reply turn in **105 to 133 seconds**. Even `Q8_0` in `llama.cpp` (133.2 s) beats a 2-bit EXL3 file in `MLXL3` (691.3 s) by more than **5×**. `nariq-3.0` drops to 89.5 tok/s prefill and 10.32 tok/s decode. On `ik_llama.cpp`'s last working Metal commit (`9513b3d4`), decode collapses to **2.35 to 3.25 tok/s** — roughly ten times slower than `llama.cpp`.

![Three panels comparing mlx-lm and llama.cpp across whole-text bits per weight on M3 Ultra: mlx-lm leads 32k prefill at every point, llama.cpp slightly leads decode at matched points and uses 10 to 13 GiB less peak RAM at 40,960 context.](./choosing-a-local-llm-engine-mac-fig2.png)

*Figure 2. `mlx-lm` vs `llama.cpp` on M3 Ultra across whole-text bits per weight: 32k prefill, 32k decode, and peak RAM at 40,960 context.*

**2. `mlx-lm` trades RAM for prefill speed.** Across every matched bit width, `mlx-lm` leads 32k prefill (`394.8` vs `363.2` tok/s on the quality-matched pair, `+8.7%`; `388.3` vs `369.5` tok/s at 8-bit, `+5.1%`). `llama.cpp` slightly leads decode at every matched point (`31.91` vs `31.50` tok/s; `21.46` vs `20.34` tok/s) and uses **10.0 to 12.9 GiB less peak RAM** at 40k context (`27.63` vs `40.51 GiB` on the matched pair; `43.07` vs `53.04 GiB` at 8-bit).

At matched quality (`mlx-4bit` at KL 0.063 vs `gguf-IQ3_XXS` at KL 0.088), `mlx-4bit` finishes **5.5% faster** overall (`112.8` vs `119.4` seconds) — essentially a tie on speed, with `mlx-lm` offering editable Python model code and `llama.cpp` saving nearly 13 GiB of RAM.

![Two panels comparing MLXL3 on EXL3 2 to 6 bpw against llama.cpp GGUF across file size on M3 Ultra. MLXL3 flatlines around 47 to 51 tok/s prefill and 21 to 23 tok/s decode regardless of file size.](./choosing-a-local-llm-engine-mac-fig3.png)

*Figure 3. `MLXL3` portable path across 2.0 to 6.0 bpw file sizes vs `llama.cpp` GGUF on M3 Ultra.*

**3. `MLXL3`'s portable path isn't bandwidth-bound.** Going from `exl3-2.00` (8.98 GiB) to `exl3-6.00` (20.31 GiB) more than doubles the bytes read per token, yet 32k prefill barely moves (`49.4`, `48.0`, `50.6`, `47.1` tok/s) and 32k decode stays pinned between `21.25` and `22.98` tok/s. Both `mlx-lm` and `llama.cpp` slow down steadily from 2-bit to 8-bit, the normal signature of a memory-bandwidth-bound engine. On M3 Ultra, `MLXL3` is bottlenecked by kernel and launch overhead instead.

## Quality per bit: EXL3 trails modern GGUFs on Mac

Comparing turboderp's self-calibrated EXL3 files against the best competing GGUFs on `Qwen3.8-27B` shows why speed isn't the only gap:

| Quality target | Anchor KL (WikiText / chat) | EXL3 gap, WikiText (bpw) | 90% interval | EXL3 gap, chat (bpw) | 90% interval | Best EXL3 vs best other |
| --- | --- | ---: | --- | ---: | --- | --- |
| `IQ3_XXS` (~3.8 bpw) | 0.0875 / 0.0611 | -0.573 | -0.625 to -0.501 | -0.724 | -0.811 to -0.651 | `exl3-sc` vs `unsloth UD` / `NariQ` |
| `IQ2_XXS` (~2.7 bpw) | 0.2812 / 0.2793 | -0.574 | -0.642 to -0.515 | -0.610 | -0.631 to -0.587 | `exl3-sc` vs `unsloth UD` / `NariQ` |

Negative means EXL3 needed more bits per weight to hit the same KL divergence. Even after accounting for the 16-bit embedding table in published EXL3 files (roughly 0.4 bpw on this model), EXL3 still trails the best GGUF files at both targets.

Upstream responsiveness wasn't the issue either: across three pull requests I sent to `0xZKnw/mlxl3`, the **median time to merge was 0.2 days** (3 of 3 merged: #198 in 0.20 d, #222 in 1.24 d, #223 in 0.20 d). The maintainer was fast and the repo shipped 1,193 commits in three months. The problem is quality per bit and Mac runtime speed.

## Model support: the mainstream gap is huge

I checked 30 recently released models picked before inspecting any engine:

| Stack | Runs on main branch | Works via PR, fork, or published quant | Quant published | Median days to quant |
| --- | ---: | ---: | ---: | ---: |
| `llama.cpp` | **27 / 30** | **30 / 30** | 29 / 30 | 1 |
| `mlx-lm` | 17 / 30 | **28 / 30** | 27 / 30 | 1 |
| `MLXL3` | 9 / 30 | 9 / 30 | 18 / 30 | 7 |
| `ik_llama.cpp` | 10 / 30 | *(not scored)* | 29 / 30 (1 `_KT`) | 1 |

`llama.cpp` supports nearly everything out of the box, with quantized files usually showing up within a day. `mlx-lm` catches almost all the way up once you include community quants and forks, though main branch alone trails `llama.cpp` by 10 models. `MLXL3` covers less than a third of the list and waits a week for quants.

## Converting and modifying models locally

Three practical tasks tell you whether you actually own your stack on a Mac: quantizing from bf16, shrinking the embedding table to 8-bit, and loading a newer `Qwen3.5` config layout.

| Stack | Quantize from bf16 | 8-bit embeddings | Newer `Qwen3.5` config layout |
| --- | --- | --- | --- |
| `llama.cpp` | Works (46.8 min over NFS) | Works (70-line `gguf-py` script) | Works out of the box |
| `mlx-lm` | Crashed on 32 GB Air; works in **6.5–13.4 s** on SSD | Works (92-line safetensors script) | Works out of the box |
| `MLXL3` | No `Qwen3.5` converter | Needs a 66-line fork patch | Needs a 450-line fork patch |
| `ik_llama.cpp` | No `Qwen3.5` converter | *(not applicable)* | No `Qwen3.5` converter |

The one surprise was **`mlx_lm.convert` crashing with a Metal GPU timeout** (`kIOGPUCommandBufferCallbackErrorTimeout`) on a 32 GB MacBook Air — twice reading the 52 GiB bf16 weights over NFS (~30 MB/s), and once off a USB flash drive (~32 MB/s). On an internal NVMe SSD with enough RAM to hold the source weights, the exact same command finished in **13.38 seconds** on the 256 GB M3 Ultra (and **6.5 seconds** on a 128 GB MacBook Pro), writing 14 GiB across three shards with zero swap.

Two explanations fit: slow storage starves lazy GPU quantization inside `mx.save_safetensors` until the Metal watchdog kills it, or it fails whenever the bf16 source exceeds system RAM. Either way, on a 256 GB Studio converting a 27B model in `mlx-lm` is effectively instant — though quantizing a model larger than RAM remains untested here.

## What I expected vs what happened

- **I expected trellis quantization to earn its cost at 27B.** It didn't — neither on quality per bit against modern GGUFs nor on real Mac speed.
- **I expected `MLXL3` to be slower mainly on prefill.** That held, by a wide margin: **7× to 8× slower prefill** than `mlx-lm` and `llama.cpp`. I didn't expect its speed to stay completely flat from 2 bpw to 6 bpw.
- **I expected EXL3 to match `exllamav3` KL across Mac and CUDA.** That held (`0.0689` vs `0.0695` on the same file).
- **I expected `mlx-lm` to tie `llama.cpp` on local conversion.** Only on fast local SSD with enough RAM; on slow storage / 32 GB RAM it hit a Metal watchdog timeout every time.
- **I didn't expect `ik_llama.cpp` to fall off a cliff on Metal.** At its last working Metal commit for Qwen 3.5, decode sat at **2.35 to 3.25 tok/s**.

## What I'm using going forward

- **I'm done working on trellis engines.** The speed and quality numbers don't justify maintaining a separate runtime for daily Mac use.
- **On the 256 GB M3 Ultra Mac Studio:** **`llama.cpp`** when RAM headroom, broad day-one model support, or low-bit GGUFs matter (10 to 13 GiB less peak RAM at 40k context, 27/30 models on main branch). **`mlx-lm`** when I want faster 32k prefill (+5–9%), 13-second bf16 → 4-bit conversions on NVMe SSD, or Python model code I can edit without rebuilding.
- **Still open:** giant MoE behavior at 256 GB (`Qwen3.5-397B-A17B`), quantizing models larger than RAM in `mlx-lm`, and `MLXL3`'s separate M5-only execution path.

All scripts, raw JSONL logs, model lists, and full methodology notes are in the [trellis-fit repository](https://github.com/EnriqueGalindo/trellis-fit/tree/study/engine-choice/study).
