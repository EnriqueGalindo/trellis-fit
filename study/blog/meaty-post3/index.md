---
title: "llama.cpp just crushed mlx-lm by 43x on real Mac agent work"
date: "2027-01-02T00:00-05:00"
description: "A Bluesky reader asked what happens to my Mac Studio LLM engine rankings once multi-turn prompt caching kicks in. On linear chats, mlx-lm and llama.cpp stay tied. The second an agent branches or reuses a prefix, llama.cpp leaves mlx-lm in the dust."
slug: prefix-caching-local-llm-engines-mac
heroImage: "./prefix-caching-local-llm-engines-mac-hero.png"
heroImageAlt: "Bar chart comparing branch and shared-prefix turn latency on M3 Ultra: llama.cpp 2.19s and 1.74s vs mlx-lm 77.44s and 74.78s."
draft: false
---


In [my last post](/posts/choosing-a-local-llm-engine-mac/), I benchmarked five Apple Silicon LLM engines on cold 32k-token prompts and declared `mlx-lm` and `llama.cpp` far ahead of every trellis fork. Almost immediately, a reader on Bluesky pointed out the obvious blind spot:

> For a multi-turn agent, the second and later turns often reuse most of the previous prompt through prefix caching. A follow-up run that measures those warm turns separately would show whether the same engines still lead across a whole session.

Fair point. Real agents do not re-read a 30k-token repo from scratch on every turn. So I went back to the **256 GB M3 Ultra Mac Studio**, ran an 8-turn prefix-caching benchmark on `Qwen3.8-27B` across all five engines, and tested the exact things real agents do: linear follow-ups, branching from an earlier turn, reusing a shared prefix after another prompt evicts the live slot, and recalling facts buried inside the cached context.

The short version:

- **On straight linear chats, the ranking barely moves.** `mlx-lm` (`425.7 s` modeled for 10 turns) and `llama.cpp` (`440.8 s`) stay within **3.55%** of each other, and both recall buried codes accurately with exact greedy token matches against cold runs.
- **On branches and reused prefixes, `llama.cpp` crushes `mlx-lm` by 35x to 43x.** After an unrelated 35k prompt runs, `llama.cpp` jumps back to Turn 1 in **2.19 s** (branch) and **1.74 s** (shared prefix). `mlx-lm` misses 100% of the time and re-prefills the whole 30k prompt (**77.4 s** and **74.8 s**).
- **One flag cuts `mlx-lm`'s RAM usage by 13.3 GiB for free.** With default settings, `mlx-lm` leaves its prompt cache uncapped and peaks at **49.4 GiB** vs `llama.cpp`'s **21.4 GiB**. Adding `--prompt-cache-bytes 8589934592` drops `mlx-lm` to **36.0 GiB** with zero speed penalty.
- **Both `nari-llama.cpp` and `ik_llama.cpp` actually cache properly too**, including on branches, though slower generation still keeps them far behind the main two engines.
- **`MLXL3` (v2.0.39) missed 100% of turns.** Checking the source turned up three separate bugs that make prefix caching unreachable over `/v1/chat/completions` on that release (details below; filed as a courtesy issue at [0xZKnw/trellis#337](https://github.com/0xZKnw/trellis/issues/337)).

## Why `Qwen3.8-27B` is a tough prefix-cache test

Not all caches are equal on hybrid models. `Qwen3.8-27B` has **64 layers**: only **16 full-attention layers** (normal KV tensors you can slice at any token position) and **48 Gated DeltaNet linear-attention layers** (recurrent state that updates in place). To reuse an earlier prompt safely, an engine has to snapshot and restore both the KV cache and the recurrent state without losing recall or corrupting future outputs.

That makes speed alone a trap. An engine that skips restoring recurrent state could look blazingly fast while quietly hallucinating answers from earlier turns.

## What I ran

Same **256 GB M3 Ultra Mac Studio** (macOS 26.6.2) and the same five pinned engines from the last post: `mlx-lm` (`0.32.2` / `mlx 0.32.4`), `llama.cpp` (`779b413a`), `nari-llama.cpp` (`2644f7de`), `ik_llama.cpp` (`9513b3d4`, `66/66` layers on Metal), and `MLXL3` (`v2.0.39` / `f8cb3ff4`). I matched models around the 3 to 4 bit quality band, adding `gsq-IQ3_S` on `llama.cpp` and swapping `exl3-4.00` for quality-matched `exl3-3.00`.

Each quantized build of `Qwen3.8-27B` ran 1 warmup plus 3 measured **8-turn sessions** (`CTX=40960`, greedy decoding, thinking off for clean turn parity, server restarted before each measured session, 30 s cooldown):

1. **Turn 1 (~30k tokens):** Cold WikiText prompt with two buried 6-digit codes and a fresh leading nonce so sessions never collide.
2. **Turns 2 to 5 (~30.9k to ~35.5k tokens):** Alternating short (~900 token) and tool-sized (~1,850 token) follow-ups using identical canonical assistant history across every engine so reply length cannot skew timing. Turn 4 asks for code A.
3. **Turn 6 (~35.8k tokens):** Fresh unrelated cold prompt with a new leading nonce, acting as an end-of-session cold baseline and pushing the live slot off Turn 1.
4. **Turn 7 (~30.9k tokens, branch):** Rewinds to Turn 1's message and asks a different follow-up for code B.
5. **Turn 8 (~30.0k tokens, shared prefix):** Starts a new request that reuses Turn 1's exact 30k document and only changes the trailing question, asking for both codes.

To verify cached outputs were actually valid, I also restarted each server after Turn 8, ran Turn 2 completely cold, and checked for an exact token-for-token greedy match against warm Turn 2.

*(Full methodology, scripts, and raw JSONL are in the [trellis-fit repo](https://github.com/EnriqueGalindo/trellis-fit/blob/study/engine-choice/study/results/test_b_warm_m3ultra.md).)*

## Results across five engines (six quantized builds of `Qwen3.8-27B`)

| Quant / file | Engine | Linear turns (T2/T4 ratio vs cold) | Branch / shared-prefix (T7 / T8) | Codes & cold T2 match | Peak GiB (inst / max) | 5t warm / cold (256 tok) | 10t* (1,000 tok) | 20t* (1,000 tok) |
| --- | --- | --- | --- | --- | ---: | --- | ---: | ---: |
| **`mlx-4bit`** | `mlx-lm` | `0.0351 / 0.0330` (hit) | **`77.4 s / 74.8 s` (miss)** | Pass / Exact | `49.37 / 49.40` | `132.3 / 455.0 s` | **425.7 s** | 779.6 s |
| **`gguf-IQ3_XXS`** | `llama.cpp` | `0.0376 / 0.0327` (hit) | **`2.19 s / 1.74 s` (hit)** | Pass / Exact | `21.37 / 21.37` | `141.5 / 493.0 s` | **440.8 s** | 804.4 s |
| `gsq-IQ3_S` | `llama.cpp` | `0.0376 / 0.0328` (hit) | `2.19 s / 1.74 s` (hit) | Pass / Exact | `21.08 / 21.09` | `142.4 / 494.3 s` | 446.4 s | 815.6 s |
| `nariq-3.0` | `nari-llama.cpp` | `0.0341 / 0.0303` (hit) | `7.35 s / 6.62 s` (hit) | Pass / Exact | `19.78 / 19.84` | `526.6 / 1947.4 s` | 1,454.4 s | 2,591.1 s |
| `ik-IQ3_KS` | `ik_llama.cpp` | `0.0422 / 0.0400` (hit) | `14.00 s / 18.20 s` (hit)* | Pass / Exact | `27.25 / 27.25` | `694.2 / 1935.5 s` | 3,019.1 s | 5,773.6 s |
| `exl3-3.00` | `MLXL3` | `0.9972 / 0.9988` (miss) | `643.3 s / 623.8 s` (miss) | Pass / Exact | `15.88 / 16.06` | `3450.1 / 3449.0 s` | 7,310.1 s | 14,689.5 s |

*\*`10t*` and `20t*` at 1,000-token replies are constant-rate extrapolations past the 40,960 context cap (a real 10-turn 1k-reply session reaches ~48k tokens, 20 turns ~68k). On T8, `ik-IQ3_KS` cached `28,672 / 29,957` tokens (`95.87%`, aligned to its 512-token checkpoint step), taking `18.20 s` (`0.0585x` of cold).*

Every single engine got 100% of the buried codes right and matched its cold Turn 2 output token for token. Not one case of silent recurrent-state corruption showed up.

## Where `mlx-lm` fell off a cliff: branches and shared prefixes

![Grouped horizontal bar chart on log scale comparing warm linear (T2), branch after eviction (T7), and shared-prefix after eviction (T8) TTFT across five engines and six quantized builds of Qwen3.8-27B on M3 Ultra.](./prefix-caching-local-llm-engines-mac-fig1.png)

*Figure 1. Time to first token on a linear warm turn (T2) versus branching (T7) and shared-prefix reuse (T8) after an unrelated 35.8k prompt runs. Log scale (1s to 1,000s), lower is better.*

On linear Turns 1 to 5, `mlx-lm` and `llama.cpp` were practically indistinguishable. Warm turns took `2.8 s` (short delta) to `5.5 s` (tool-sized delta) on `mlx-lm`, and `3.1 to 3.3 s` to `6.2 s` on `llama.cpp`. Over a modeled 10-turn session with 1,000-token replies, `mlx-lm` finished in **425.7 s** vs **440.8 s** for `llama.cpp` (a **3.55%** edge).

Then Turn 6 ran an unrelated 35k prompt, and Turns 7 and 8 went back to Turn 1's 30k document.

- **`llama.cpp` (`gguf-IQ3_XXS` and `gsq-IQ3_S`)** jumped right back to a saved checkpoint: **2.19 s** on the branch (`30,334` tokens cached) and **1.74 s** on the shared prefix (`29,433` tokens cached).
- **`mlx-lm` (`mlx-4bit`)** had **0 cached tokens** on both turns and re-prefilled all ~30k tokens from scratch: **77.4 s** on the branch and **74.8 s** on the shared prefix.

That is a **35x to 43x latency gap** on the exact operations agent frameworks do constantly: retrying a step, branching to test an alternative, or spinning up a second task that shares the same repo context. Even `nari-llama.cpp` (`7.35 s / 6.62 s`) and `ik_llama.cpp` (`14.0 s / 18.2 s`) kept working on both turns.

## The 13.3 GiB setting hiding in `mlx-lm`

![Horizontal bar chart comparing peak unified memory across the 8-turn session on M3 Ultra: mlx-4bit default 49.40 GiB, mlx-4bit 8 GiB cap 36.12 GiB, ik-IQ3_KS 27.25 GiB, gguf-IQ3_XXS 21.37 GiB, gsq-IQ3_S 21.09 GiB, nariq-3.0 19.84 GiB, exl3-3.00 16.06 GiB.](./prefix-caching-local-llm-engines-mac-fig2.png)

*Figure 2. Peak full process-tree memory footprint across the 8-turn session on M3 Ultra (40,960 context, lower is better).*

My last post noted `llama.cpp` saved 10 to 13 GiB of RAM over `mlx-lm` on cold runs. In multi-turn runs with default flags, that gap blew up to **28 GiB**: `mlx-4bit` peaked at **49.4 GiB**, compared to **21.4 GiB** for `gguf-IQ3_XXS`.

The culprit was unmatched cache defaults. `llama.cpp` caps its prompt cache at 8 GiB (`--cache-ram 8192`). `mlx-lm` defaults to `--prompt-cache-size 10` with **no byte limit at all**, happily hanging onto dead 30k+ snapshots.

When I re-ran `mlx-4bit` with `--prompt-cache-bytes 8589934592` (matching `llama.cpp`'s 8 GiB cap):

| `mlx-4bit` setting | Linear T2 / T4 ratio | Branch / shared-prefix (T7 / T8) | Peak GiB (inst / max) | 10t* (1,000 tok) |
| --- | --- | --- | ---: | ---: |
| Default (unbounded cache) | `0.0351 / 0.0330` | `77.4 s / 74.8 s` (miss) | `49.37 / 49.40` | 425.7 s |
| `--prompt-cache-bytes 8589934592` | `0.0350 / 0.0330` | `77.4 s / 74.8 s` (miss) | **`35.99 / 36.12`** | **424.3 s** |

**13.3 GiB saved, zero speed cost.** (If you run `mlx-lm server` on a Mac with less RAM, pass `--prompt-cache-bytes` explicitly.) Note that `llama.cpp` still held a ~14.6 GiB advantage even after matching the 8 GiB cache cap.

## Why `MLXL3` missed every single turn

First, a measurement fix from the last post: polling the whole process tree instead of just the wrapper PID shows `MLXL3` (`exl3-3.00`) actually used **15.88 / 16.06 GiB** across its two processes, the lowest RAM footprint in the table.

Second, why did it re-prefill every turn (`623.4 s` to `748.2 s` per turn, 0% reuse)? Digging into its server log and source code on pinned release `v2.0.39` (`f8cb3ff4`) turned up **three separate bugs**:

1. **The default cache budget is 256 MiB.** One 29,696-token `Qwen3.8-27B` snapshot needs **1.96 GiB** (`2,100,951,041` bytes), so default runs log a warning and refuse to save every single snapshot.
2. **Raising it above 4096 MiB crashes mid-request.** `mib_budget()` enforces a hard `<= 4096` limit, and it is not validated at startup. Passing `MLXL3_PROMPT_CACHE_MIB=8192` passed startup, spent 10+ minutes prefilling 30k tokens, and then killed the bridge on snapshot save (`gen=0`, empty output).
3. **OpenAI `/v1/chat/completions` never sets `conversation_id`.** Even at `4096 MiB` (where snapshots save with no warning), the HTTP server omits `conversation_id` and falls back to the unique per-request `request_id`. That guarantees a cache miss on every turn (`T1=624.6 s`, `T2=644.1 s` through `T6=749.0 s`).

Upstream `0xZKnw/trellis` `main` has since moved to a new Blood codebase that already addresses #3 via `http_cache_owner(req)`. I filed #1, #2, and the v2.0.39 note for #3 as a single courtesy issue at [0xZKnw/trellis#337](https://github.com/0xZKnw/trellis/issues/337).

## Does thinking mode break Turn 2's cache?

One common worry with Qwen3.x reasoning models is that re-rendering `<think>` blocks on Turn 2 silently busts the prefix cache. I ran a quick check on `mlx-4bit` and `gguf-IQ3_XXS` with thinking left on (`max_tokens=1024`), feeding each engine's real Turn 1 reply straight back into Turn 2:

| Row | `preserve_thinking` | T1 `finish` / `closed_think` | T2 `prompt` / `cached` | T2 TTFT |
| --- | --- | --- | --- | ---: |
| `mlx-4bit` | `True` (default) | `length` / `False` | `31,038 / 31,013` | `0.375 s` |
| `mlx-4bit` | `False` | `length` / `False` | `30,009 / 29,987` | `0.368 s` |
| `gguf-IQ3_XXS` | `True` (default) | `length` / `False` | `31,038 / 31,012` | `0.618 s` |
| `gguf-IQ3_XXS` | `False` | `length` / `False` | `30,009 / 29,985` | `0.238 s` |

Even when Turn 1 hit the 1,024-token limit mid-`<think>`, **both engines hit the prefix cache cleanly on Turn 2** under both `preserve_thinking=True` and `preserve_thinking=False`. (When `preserve_thinking=False` stripped the 1,029-token reasoning block, both simply reused the cache up to the end of Turn 1's user message.)

## Bottom line

My take after the cold test was a tie between `mlx-lm` (slightly faster, easier to modify in Python) and `llama.cpp` (less RAM, broader model support). After measuring warm turns, branches, and shared prefixes, the split is much clearer:

- **For real multi-turn agent workflows** that retry, branch, fork, or bounce between tasks sharing a codebase, **`llama.cpp` is the clear winner on Apple Silicon right now** (35x to 43x faster on branches and reused prefixes, plus ~15 to 28 GiB less RAM).
- **For straight linear chats** where you want Python hackability and ~5 to 9% faster raw prefill, `mlx-lm` holds up well, as long as you remember to pass `--prompt-cache-bytes`.

The full dataset, scripts, and logs are public at [EnriqueGalindo/trellis-fit](https://github.com/EnriqueGalindo/trellis-fit/tree/study/engine-choice/study/results).
