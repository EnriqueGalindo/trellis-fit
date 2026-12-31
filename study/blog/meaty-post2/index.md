---
title: "Should I keep building on a trellis engine, or move to the main stack?"
date: "2026-12-31T00:00-05:00"
description: "I ran my pre-registered engine study on a 256 GB M3 Ultra Mac Studio across 5 engines and 17 rows. Mainstream engines are 4 to 7.5x faster than every trellis fork I tested."
slug: choosing-a-local-llm-engine-mac
heroImage: "./choosing-a-local-llm-engine-mac-hero.png"
heroImageAlt: "Bar chart comparing 32k prompt plus 1k reply times on M3 Ultra: mlx-lm 112.8s and llama.cpp 119.4s vs nari-llama.cpp 454.4s, ik_llama.cpp 607.9s, and MLXL3 676.5s."
draft: true
---

In [my last post](/posts/trellis-quantization-2-3-bits/), I tested whether trellis quantization earns its reputation at 2 to 3 bits on a 27B model. It did not win outright: codebook formats tied or beat it on WikiText, trellis led on the model's own chat text, and the edge did not grow as bits fell.

That measurement was part of a larger question I wrote down before I had any of those numbers. I contribute to MLXL3, an Apple Silicon engine for EXL3 trellis files, and I wanted to know where my time should go once a 256 GB Mac Studio arrived: keep working on MLXL3, try to put trellis support into a mainstream engine, or stop doing trellis work and contribute directly to `mlx-lm` or `llama.cpp`.

I froze a decision rule and a set of predictions on 2026-12-01, before any quality or speed number existed. This post reports how the study came out, including where I broke my own plan and which predictions were wrong.

My conclusion is short:

- **I am stopping trellis work.** The pre-registered quality test failed at both decision points, so under the rule I wrote beforehand, the trellis question ended there.
- **The mainstream engines are 4 to 7.5 times faster than every trellis fork I tested** on an M3 Ultra running a 27B model at 32k context.
- **Between `llama.cpp` and `mlx-lm`, the result depends on how you read my deviations.** Strictly under the frozen rule, `llama.cpp` wins on ownership; on fast local SSD, both pass, and `mlx-lm` wins the tie-break by 5.5% on agent request time while `llama.cpp` uses 10 to 13 GiB less memory.

Caveats belong at the top. I contribute to MLXL3 and publish models that depend on it, so the decision rule breaks ties against continuing on MLXL3. The speed numbers below were measured on an **Apple M3 Ultra (256 GB)**, not an M5 Max; per the protocol, they are reported as M3 Ultra speeds only. Every decision was made on one dense model (`Qwen3.8-27B`). The giant-MoE question on 256 GB (`Qwen3.5-397B-A17B`) was never run because the rule stopped it first.

## The protocol and the priorities

I ordered my priorities before looking at results:

1. **Access.** New models run on a Mac soon after release. A pull request or fork counts, as long as ownership and performance hold.
2. **Ownership.** I can quantize, edit and patch both models and the engine on my own machine.
3. **Performance.** Speed and memory for agent-shaped work: a 32,000-token prompt and a 1,000-token reply.

Two separate rules governed the decision:

- **Where trellis work goes.** Condition 1 required EXL3 (the Mac-loadable trellis format) to beat the best competing file by enough to earn its cost at either the `IQ3_XXS` (q3) or `IQ2_XXS` (q2) quality level. If Condition 1 failed, the outcome was **(iv): no trellis work**, regardless of upstream speed or porting cost.
- **Which main stack to build on.** Step 1 kept stacks within 10 models of the best access score (out of 30 recent models). Step 2 kept stacks that completed three ownership tasks (D1: quantize from bf16; D2: swap embeddings to 8-bit; D3: load a newer Qwen3.5 config layout). Step 3 ranked the survivors by modeled 32k-prompt / 1k-reply request time at matched quality. Within 15%, Step 4 broke the tie in favor of whichever stack lets me edit model code without a rebuild (`mlx-lm`).

## Part 1: the trellis decision is already over

In Test A, I needed EXL3 (turboderp's self-calibrated files in MLXL3) to beat the best non-EXL3 file on `Qwen3.8-27B` across both WikiText and chat text. It failed at both decision points:

| Decision point | Anchor KL (WikiText / chat) | Gap, WikiText (bpw) | 90% interval | Gap, chat (bpw) | 90% interval | Best EXL3 vs best other |
| --- | --- | ---: | --- | ---: | --- | --- |
| q3 (`gguf-IQ3_XXS`) | 0.0875 / 0.0611 | -0.573 | -0.625 to -0.501 | -0.724 | -0.811 to -0.651 | `exl3-sc` vs `gguf-ud` / `gguf-nariq` |
| q2 (`gguf-IQ2_XXS`) | 0.2812 / 0.2793 | -0.574 | -0.642 to -0.515 | -0.610 | -0.631 to -0.587 | `exl3-sc` vs `gguf-ud` / `gguf-nariq` |

Negative means EXL3 needed more bits per weight than the best competing file. Every 90% interval sits entirely below zero. Even adjusting for the 16-bit embedding table in published EXL3 files (noted in Post 1, roughly 0.4 bpw on this model), EXL3 still would not clear the bar.

Because Condition 1 failed, the protocol closed two expensive steps on 2026-12-09:

- **Test F** (renting an AWS M3 Ultra to test `Qwen3.5-397B-A17B`) did not run.
- **D4** (a time-boxed `hy_v3` architecture port into MLXL3) did not run.

For completeness, I also finished **Test E2** (upstream responsiveness on `0xZKnw/mlxl3`, using `gh`). Across my three PRs and two issues: PR #198 merged in 0.20 days, PR #222 in 1.24 days, PR #223 in 0.20 days, Issue #195 closed in 0.36 days, and Issue #196 got a first response in 0.15 days. That is a **median time to merge of 0.2 days (3 of 3 merged)**, easily clearing the protocol's 14-day bar. The maintainer merged fast, and commit history shows 1,193 non-merge commits from September through November 2026 (85% by `0xZKnw`). Upstream responsiveness was never the problem. Quality per bit on the Mac was.

## Part 2: access eliminated MLXL3 and `ik_llama.cpp`

In Test C, I checked 30 recent models selected before inspecting any engine:

| Stack | Main branch runs it | Implementation anywhere | Quant published | Median days to quant |
| --- | ---: | ---: | ---: | ---: |
| `llama.cpp` | **27 / 30** | **30 / 30** | 29 / 30 | 1 |
| `mlx-lm` | 17 / 30 | **28 / 30** | 27 / 30 | 1 |
| `MLXL3` | 9 / 30 | 9 / 30 | 18 / 30 | 7 |
| `ik_llama.cpp` | 10 / 30 | *(not scored)* | 29 / 30 (1 `_KT`) | 1 |

Under the frozen definition using main branch only, `llama.cpp` (27/30) would have passed Step 1 alone. After seeing Test C's output, I redefined access to count pull requests, forks, and published quants that the engine runs on a Mac. That kept **`mlx-lm` (28/30)** in the running alongside **`llama.cpp` (30/30)**. `MLXL3` (9/30) fails either way.

## Part 3: ownership, and what happened to `mlx-lm` D1

Test D ran three ownership tasks on a 32 GB MacBook Air with models stored on an NFS share:

| Stack | D1 (quantize from bf16) | D2 (8-bit embeddings) | D3 (new Qwen3.5 config layout) |
| --- | --- | --- | --- |
| `llama.cpp` | Done (46.8 min) | Done (12.0 min, 70-line script) | Done (24.4 min) |
| `mlx-lm` | Failed on Air; passed on M5 Max & M3 Ultra SSD | Done (31.3 min, 92-line script) | Done (1.0 min) |
| `MLXL3` | Not possible (no Qwen3.5 converter) | Done via 66-line fork patch | Done via 450-line fork patch |
| `ik_llama.cpp` | Failed (no Qwen3.5 converter) | *(not applicable)* | Not possible (no Qwen3.5 converter) |

The `mlx-lm` D1 saga deserves plain reporting because it is the other place where post-result choices matter:

1. **Twice on the Air over NFS (~30 MB/s):** `mlx_lm.convert` finished quantizing (4.501 bpw), then crashed inside `mx.save_safetensors` with `[METAL] Command buffer execution failed: Caused GPU Timeout Error (kIOGPUCommandBufferCallbackErrorTimeout)` at 6.73 GiB after 143 seconds.
2. **Once on the Air on a SanDisk USB flash drive (~32 MB/s):** failed the exact same way after 107 seconds at 6.74 GiB.
3. **On the M5 Max (128 GB) internal SSD (deviations log, 2026-12-15):** **passed in 6.5 seconds** (12.17 GiB peak, 14.11 GiB written across 3 shards).
4. **Replicated on the M3 Ultra Mac Studio (256 GB) internal NVMe SSD (2026-12-30):** **passed in 13.38 seconds** (12.20 GiB peak, 0 swaps, 14 GiB written, coherent `mlx_lm.generate` output at 42.32 tok/s).

Two explanations fit those five runs. Slow storage (`~30 MB/s` NFS or USB flash) starves lazy GPU quantization during `mx.save_safetensors` until the Metal watchdog kills the command buffer. Or the failure happens whenever the 52 GiB bf16 source does not fit in RAM (the Air has 32 GB; the M5 Max has 128 GB; the M3 Ultra has 256 GB). Because I never ran D1b (quantizing a model larger than RAM on an SSD), those runs cannot separate slow storage from source-exceeds-RAM.

Under the frozen Air runs alone, `llama.cpp` wins Step 2 outright. With the internal-SSD retries, both `llama.cpp` and `mlx-lm` pass, and Test B decides.

## Part 4: speed and memory on M3 Ultra (17 of 18 rows)

I ran `study/speed_b.py` on the **Apple M3 Ultra Mac Studio (256 GB, macOS 26.6.2)** across all five pinned engines (`llama.cpp 779b413a`, `mlx-lm 0.32.2` / `mlx 0.32.4`, `MLXL3 v2.0.39` / `f8cb3ff4`, `ik_llama.cpp 9513b3d4`, and `nari-llama.cpp 2644f7de`). Every row used 40,960 context, greedy decoding, 1 warmup + 3 measured reps of 256 generated tokens at 1k, 8k, and 32k prompt lengths, a 30-second cooldown, and mmap disabled for all `llama.cpp`-family engines. No thermal warnings fired on any run.

![Horizontal bar chart comparing modeled 32k-prompt plus 1k-reply agent request times across 17 rows and five engines on M3 Ultra: mlx-lm and llama.cpp finish in 105 to 133 seconds, while nari-llama.cpp, ik_llama.cpp, and MLXL3 take 454 to 851 seconds.](./choosing-a-local-llm-engine-mac-fig1.png)

*Figure 1. Modeled agent request time (32k prompt + 1k reply, M3 Ultra, lower is better) across 17 of 18 B_ROWS and five pinned engines.*

| Row | Engine | Loaded GiB | Peak GiB | Prefill 1k / 8k / 32k (tok/s) | Decode 1k / 8k / 32k (tok/s) | Agent request (s) | vs `mlx-4bit` |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| `mlx-2bit` | `mlx-lm` | 1.76 | 34.24 | 429.5 / 436.2 / 393.8 | 49.74 / 45.73 / 41.64 | **105.3** | 0.93× |
| `mlx-3bit` | `mlx-lm` | 3.90 | 37.37 | 428.2 / 437.7 / 390.8 | 41.93 / 38.78 / 35.64 | **109.9** | 0.97× |
| **`mlx-4bit`** *(deciding)* | `mlx-lm` | 2.32 | 40.51 | **428.0 / 436.6 / 394.8** | 36.19 / 34.76 / 31.50 | **112.8** | 1.00× |
| `gguf-IQ2_XXS` | `llama.cpp` | 11.18 | **24.42** | 417.0 / 409.5 / 364.7 | 37.77 / 35.54 / 32.18 | 118.8 | 1.05× |
| **`gguf-IQ3_XXS`** *(deciding)* | `llama.cpp` | 14.40 | **27.63** | 415.0 / 407.8 / 363.2 | **36.45 / 35.25 / 31.91** | 119.4 | 1.06× |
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

*\*`mlxl3` spawns a child worker process; `speed_b.py` only polled the wrapper PID's footprint, so `0.00 / 0.01 GiB` does not reflect the model's real RAM use. `mlx-lm` "Loaded GiB" reflects lazy loading before the first prompt.*

Only one row from `B_ROWS` was not run: `mlx-dwq-3`, which was not hosted on Hugging Face or my home server.

Three patterns jump straight off the table.

**1. The gap between mainstream and specialized engines is a cliff.** Every `mlx-lm` and `llama.cpp` row finishes the 32k-prompt / 1k-reply agent request in **105 to 133 seconds**. Every trellis or specialized fork takes **454 to 851 seconds** — **4.0× to 7.5× slower**. On `nariq-3.0`, prefill drops to 89.5 tok/s and decode to 10.32 tok/s. On `ik_llama.cpp` at its last working Metal commit (`9513b3d4`), decode collapses to **2.35 to 3.25 tok/s**, roughly ten times slower than `llama.cpp`.

![Three panels comparing mlx-lm and llama.cpp across whole-text bits per weight on M3 Ultra: mlx-lm leads 32k prefill at every point, llama.cpp slightly leads decode at matched points and uses 10 to 13 GiB less peak RAM at 40,960 context.](./choosing-a-local-llm-engine-mac-fig2.png)

*Figure 2. mlx-lm vs llama.cpp on M3 Ultra across whole-text bits per weight: 32k prefill, 32k decode, and peak RAM at 40,960 context.*

**2. `mlx-lm` and `llama.cpp` trade prefill speed for memory.** Across every matched bit width, `mlx-lm` leads 32k prefill (`394.8` vs `363.2` tok/s on the deciding pair, `+8.7%`; `388.3` vs `369.5` tok/s at 8-bit, `+5.1%`). `llama.cpp` slightly leads decode at every matched point (`31.91` vs `31.50` tok/s; `21.46` vs `20.34` tok/s) and uses **10.0 to 12.9 GiB less peak RAM** at 40k context (`27.63` vs `40.51 GiB` on the deciding pair; `43.07` vs `53.04 GiB` at 8-bit).

At the deciding pair (`gguf-IQ3_XXS` vs `mlx-4bit`), `mlx-4bit` finishes **5.5% faster** (`112.8` vs `119.4` seconds). That is well inside the protocol's 15% tie-break margin, where Step 4 selects **`mlx-lm`** because its model code is Python and editable without a rebuild.

![Two panels comparing MLXL3 on EXL3 2 to 6 bpw against llama.cpp GGUF across file size on M3 Ultra. MLXL3 flatlines around 47 to 51 tok/s prefill and 21 to 23 tok/s decode regardless of file size.](./choosing-a-local-llm-engine-mac-fig3.png)

*Figure 3. MLXL3 portable (pre-M5) path across 2.0 to 6.0 bpw file sizes vs llama.cpp GGUF on M3 Ultra.*

**3. MLXL3's portable (pre-M5) path is not bandwidth-bound.** Moving from `exl3-2.00` (8.98 GiB) to `exl3-6.00` (20.31 GiB) more than doubles the bytes read per token, yet 32k prefill barely moves (`49.4`, `48.0`, `50.6`, `47.1` tok/s) and 32k decode stays pinned between `21.25` and `22.98` tok/s. By contrast, `mlx-lm` and `llama.cpp` both slow down steeply as files grow from 2-bit to 8-bit, the signature of a memory-bandwidth-bound engine. On M3 Ultra, MLXL3's portable path is dominated by kernel/launch overhead, and that is why even a 2-bit EXL3 file loses to `gguf-Q8_0` (`691.3` vs `133.2` seconds) by more than 5×.

Note again: MLXL3 maintains a separate M5-only execution path on newer macOS, which this M3 Ultra does not run. An M5 Max could narrow that gap, especially on decode; I did not run Test B on the M5 Max for this post.

## Deviations made after seeing results

The full deviations log lives in `study/PROTOCOL.md`. Two post-result changes mattered for the main-stack decision, and both leaned toward `mlx-lm`:

| Date | Change | Leans toward | Effect |
| --- | --- | --- | --- |
| 2026-11-30 | Redefined access to count PRs, forks, and published quants | `mlx-lm` | **Decisive at Step 1.** Main-branch only kept `llama.cpp` (27/30); redefined kept `mlx-lm` (28/30) too. `MLXL3` (9/30) fails either way. |
| 2026-12-03 | Added a second decision point at `IQ2_XXS` | `EXL3` / `MLXL3` | None: Condition 1 failed at both points. |
| 2026-12-09 | Cancelled D4; made Test E descriptive | neither | None: Condition 1 failing already gave outcome `(iv)`. |
| 2026-12-15 | Retried `mlx-lm` D1 on local disk, then on M5 Max internal SSD (later replicated on M3 Ultra NVMe) | `mlx-lm` | **Decisive at Step 2.** Without those retries, `llama.cpp` wins Step 2 outright. With them, both pass and Test B decides (5.5% tie → `mlx-lm`). |

Read plainly: a strict, zero-deviation reading of the frozen protocol picks **`llama.cpp`**. The reading with my post-result revisions picks **`mlx-lm`** via the Step 4 tie-break.

## Predictions, scored

I wrote these predictions in `study/PROTOCOL.md` before any result existed:

| # | Prediction | What happened | Score |
| --- | --- | --- | --- |
| A1 | EXL3 beats plain GGUF and MLX at ~3 bits | Ahead of bartowski by 0.10 (WikiText) and 0.24 (chat); ahead of MLX by 0.85 and 1.03 | Right (small margin vs GGUF) |
| A2 | Against GSQ-RCO and DWQ, gap under 0.5 bpw | GSQ-RCO beat EXL3 by ~0.20; EXL3 beat DWQ by 0.85+ | Half right |
| A3 | Formats are level from ~4 bits | At `IQ3_M` (4.56 bpw), EXL3 still trailed by 0.71 bpw on chat | Wrong |
| A4 | MLXL3 and `exllamav3` match KL on the same file | `0.0689` vs `0.0695` | Right |
| B1 | `llama.cpp` and `mlx-lm` beat MLXL3 on agent time, mostly prefill | On M3 Ultra: **112.8 s** (`mlx-4bit`) and **119.4 s** (`gguf-IQ3_XXS`) vs **676.5–726.5 s** (`MLXL3`); prefill was **7–8× faster** | Right |
| D1 | `mlx-lm` and `llama.cpp` complete D1 to D3 | `llama.cpp` passed on the Air; `mlx-lm` failed three times on slow storage / 32 GB RAM and passed on M5 Max and M3 Ultra SSD | Right for `llama.cpp`; `mlx-lm` only after retries |
| D2 | MLXL3 cannot quantize Qwen on a Mac | Confirmed (no `qwen3_5` conversion adapter) | Right |
| D3 | The `hy_v3` port exceeds 16 hours | D4 was cancelled after Test A failed | Not tested |
| E1 | MLXL3 decode is arithmetic-bound, headroom > 1.5 | Portable path flatlined across 2–6 bpw (not bandwidth-bound) | Consistent, not formally probed |

The biggest wrong assumption was never listed as a numbered row: I expected trellis quantization to earn its cost at the model sizes I run. It did not, neither on quality per bit against modern codebook GGUFs nor on real-world Mac speed.

## What I am actually doing next

- **No more trellis engine work.** The numbers do not justify maintaining a separate low-bit runtime for daily use.
- **Day-to-day stack on the 256 GB M3 Ultra Studio:** I will use **`llama.cpp` when memory headroom or low-bit GGUFs matter** (its 10 to 13 GiB peak-RAM advantage is real at 40k+ context, and GGUFs still have the widest model coverage, 30 of 30) and **`mlx-lm` when I want fast local prefill or quick Python experiments** (13-second bf16 → 4-bit conversion on NVMe SSD, editable model code, and ~9% faster 32k prefill).
- **What this study still leaves open:** M5 Max Test B speeds (where MLXL3's M5-only path runs), D1b (quantizing a model whose bf16 weights exceed RAM), `mlx-dwq-3` speed, and giant MoE quality at 256 GB (`Qwen3.5-397B-A17B`).

Everything — the frozen protocol, deviations log, raw JSONL files, scripts, and reviews — is public in the [trellis-fit repository](https://github.com/EnriqueGalindo/trellis-fit/tree/study/engine-choice/study).
