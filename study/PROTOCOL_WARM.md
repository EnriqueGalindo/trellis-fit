# Study protocol: multi-turn prefix caching on a Mac Studio

Status: **frozen 2026-12-31 (all 6 pre-freeze checks passed before any full warm-turn run)**. Builds on
`study/PROTOCOL.md` and the published M3 Ultra Test B results (`study/results/test_b_m3ultra.md`), without modifying
either. Reviews and synthesis live in `study/reviews/warm/`.

## The question

In Test B, every prompt started with a unique random number to defeat prefix caching, so `agent_request_s` measured
cold 32k prefill plus 1k decode. A reader on Bluesky asked the natural follow-up:

> For a multi-turn agent, the second and later turns often reuse most of the previous prompt through prefix caching.
> A follow-up run that measures those warm turns separately would show whether the same engines still lead across a
> whole session.

This study asks two concrete questions on the **256 GB Apple M3 Ultra Mac Studio** (`meatloafs-Mac-Studio.local`,
macOS 26.6.2):

1. **Do engines actually achieve valid prefix-cache hits on `Qwen3.8-27B` across multi-turn agent sessions?**
   (`Qwen3.8-27B` `config.json` has 64 layers: 48 Gated DeltaNet `linear_attention` layers and 16 `full_attention`
   layers, `num_key_value_heads=4`, `head_dim=256`, `linear_conv_kernel_dim=4`, `mamba_ssm_dtype=float32`, so prefix
   caching requires saving and restoring recurrent state as well as KV tensors without corrupting recall.)
2. **Once warm turns reuse the prefix, does the engine ranking change across a session (5, 10, and 20 turns)?**

**Conflict of interest.** The author contributes to MLXL3 and publishes models that depend on it. Ties and
inconclusive results are resolved against MLXL3.

## Hardware, dataset, and pinned engines (already staged)

No downloads or engine builds are needed. All five engines and all staged models sit on the Mac Studio's internal
NVMe SSD (`~/trellis-fit-study/`, 415 GiB free). Dataset: `eval/wiki.test.raw` (`241,215` words, SHA-256
`173c87a53759e0201f33e0ccf978e510c2042d7f2cb78229d9a50d79b9e7dd08`).

| Stack | Engine & commit | Verified default prefix-cache mechanism | Thinking-off request field |
| --- | --- | --- | --- |
| `mlx-lm` | `mlx-lm 0.32.2` / `mlx 0.32.4` (Python 3.14.11) | `LRUPromptCache` (`--prompt-cache-size 10`, `--prompt-cache-bytes None` unbounded); returns `usage.prompt_tokens_details.cached_tokens` | `chat_template_kwargs: {"enable_thinking": false}` |
| `llama.cpp` | `779b413a673d8c05b3be7c7108bf5d5e45841f9b` | `--cache-prompt` ON, `--ctx-checkpoints 32`, `--checkpoint-min-step 8192`, `--cache-ram 8192` MiB | `chat_template_kwargs: {"enable_thinking": false}` |
| `MLXL3` | `EnriqueGalindo/mlxl3` `f8cb3ff4c8242df221c9f095a3e85a371fa44ed0` (v2.0.39, backend `mlx`) | `PromptCache::Qwen` (single checkpoint in `native/src/direct_model.rs`; no CLI cache-size flags) | `reasoning_effort: "none"` (`chat_template_kwargs.enable_thinking` is rejected with HTTP 400) |
| `ik_llama.cpp` | `9513b3d44f480fd83fe26fa55eaad77f582019ba` | `--ctx-checkpoints 32`, `--ctx-checkpoints-interval 512`, `--ctx-checkpoints-tolerance 5`, `--ctx-checkpoints-eviction variance`, `--cache-ram 8192` MiB | `chat_template_kwargs: {"enable_thinking": false}` |
| `nari-llama.cpp` | `nari-labs/nari-llama.cpp` `2644f7de461c27675eef373faa1776f20b393004` | `--cache-prompt` ON, `--ctx-checkpoints 32`, `--checkpoint-min-step 8192`, `--cache-ram 8192` MiB | `chat_template_kwargs: {"enable_thinking": false}` |

Server flags match `study/speed_b.py` and `eval/task_gate.py` exactly so Turn 1 lines up with the published cold
benchmark:
- `llama.cpp` / `nari-llama.cpp`: `-c 40960 -ngl 999 -np 1 -fit off --load-mode none -fa on -ctk f16 -ctv f16 -b 2048 -ub 512`
- `ik_llama.cpp`: `-c 40960 -ngl 999 -np 1 --no-mmap -fa on -ctk f16 -ctv f16 -b 2048 -ub 512 --jinja` (`LLAMA_FIT_ARGS=""`; verify `offloaded_layers == "66/66"` in server log)
- `mlx-lm`: `python -m mlx_lm server --model <dir> --port <port>` (note: `task_gate.py` passes no `-c` flag to `mlx-lm`)
- `MLXL3`: `MLXL3_ALLOCATOR_CACHE_MIB=512`, `--context-length 40960`
- `GATE_BODY={}` (empty unless explicitly passed for sensitivity runs)

Note on `Qwen3.8-27B`'s `chat_template.jinja`: with `enable_thinking: false`, `add_generation_prompt` emits
`<|im_start|>assistant\n<think>\n\n</think>\n\n`, and historical assistant turns with `reasoning_content: ""` and
default `preserve_thinking: true` emit the exact same `<|im_start|>assistant\n<think>\n\n</think>\n\n` prefix.

## Model matrix

**Primary matrix (6 rows, matched around the 3 to 4 bit quality band, fixed execution order):**
1. `mlx-4bit` (`mlx-lm`, Test A `wiki KL=0.0633`, `chat KL=0.0412`, `14.093 + 0.592 GiB`)
2. `gguf-IQ3_XXS` (`llama.cpp`, Test A `wiki KL=0.0875`, `chat KL=0.0611`, `11.241 + 0.666 GiB`)
3. `gsq-IQ3_S` (`llama.cpp`, Test A `wiki KL=0.0705`, `chat KL=0.0378`, `10.953 + 0.379 GiB`)
4. `nariq-3.0` (`nari-llama.cpp`, Test A `wiki KL=0.1118`, `chat KL=0.0381`, `9.418 + 0.296 GiB`)
5. `ik-IQ3_KS` (`ik_llama.cpp`, Test A `wiki KL=0.0885`, `chat KL=0.0625`, `10.18 GiB` text)
6. `exl3-3.00` (`MLXL3`, Test A `wiki KL=0.0689`, `chat KL=0.0458`, `11.814 + 2.368 GiB`)

`exl3-3.00` replaces `exl3-4.00` (which had no Test A KL and was the fastest `exl3` row in Test B). `mlx-dwq-3`
remains absent from the staged models, as noted in `test_b_m3ultra.md`. All 6 rows are staged on the Mac Studio.

**Expansion rule (fixed before running):** After the 6 primary rows finish, expand to additional staged Test B rows
**only** if an unexpected result occurs:
- a non-main engine (`MLXL3`, `nari-llama.cpp`, or `ik_llama.cpp`) flips rank against or comes within **20%** of
  a main-stack engine on the primary metric (`projected_10t_s` at `gen=1,000`), **or**
- `mlx-lm` and `llama.cpp` diverge by **> 15%** on the primary metric (breaking the Test B tie).

*(Expected near-tie between `mlx-4bit` and `gguf-IQ3_XXS` does NOT trigger expansion.)*

## Session design (`study/speed_b_warm.py`)

Seeded deterministic RNG (`20261231`), non-overlapping slices from `eval/wiki.test.raw`, `temperature=0`,
`max_tokens=256`, `CTX=40960`, thinking OFF (baseline), **1 discarded warmup session + 3 measured sessions** per
row (bump to `n=5` on `mlx-4bit` and `gguf-IQ3_XXS` if pre-freeze smoke test shows > 2% consecutive-rep drift),
**server restarted before each measured session** (clean isolated per-session `peak_gib` and zero cross-session
cache eviction drift), 30 s cooldown before each server start, thermal logged before and after every session.

*(Note: `pmset -g therm` only reports coarse warning levels and returned `"Note: No thermal warning level has been
recorded"` on all 17 Test B rows even when `mlx-lm` drifted `+2.4%` to `+2.7%` by rep 3. Unless `sudo -n powermetrics`
is available, treat `pmset` as warning-only and inspect per-session Turn 1 drift directly.)*

Each session uses **non-overlapping** word slices (with exact `prompt_tokens` and `delta_tokens` logged):

| Turn | Messages / Input | Approx. New Tokens | Approx. Total Context | Purpose |
| --- | --- | ---: | ---: | --- |
| 1 | `[<nonce1>]\n` + ~30k WikiText doc containing two planted 6-digit needle codes (`CODE_A`, `CODE_B`) + task prompt | ~30,000 | ~30,000 | Cold prefill baseline |
| 2 | Turn 1 user + **canonical fixed 256-token assistant reply** (`reasoning_content: ""`) + short follow-up | ~500 | ~30,750 | Warm prefix hit + short delta prefill |
| 3 | Turns 1-2 + canonical reply + tool-sized WikiText excerpt | ~1,500 | ~32,500 | Warm prefix hit + larger delta prefill |
| 4 | Turns 1-3 + canonical reply + short follow-up asking for `CODE_A` | ~500 | ~33,250 | Steady-state warm turn + correctness recall #1 |
| 5 | Turns 1-4 + canonical reply + tool-sized WikiText excerpt | ~1,500 | ~35,000 | Cumulative session growth |
| 6 | `[<nonce2>]\n` + ~35k fresh non-overlapping WikiText doc + task prompt | ~35,000 | ~35,000 | Cold control at end-of-session length |
| 7 | **Mandatory branch:** Turn 1 user + canonical Turn 1 reply + *different* ~500-token follow-up asking for `CODE_B` | ~500 | ~30,750 | Exercises checkpoint rollback / branch edit after Turn 6 |
| 8 | **Mandatory shared-prefix new session:** Exact Turn 1 user message replaced only at trailing task prompt asking for `CODE_A` and `CODE_B` (same `[<nonce1>]\n` + 30k doc) | ~500 (delta from Turn 1 doc) | ~30,000 | Exercises cross-session shared-prefix reuse after Turn 6 eviction |

- **Why canonical assistant replies?** Every engine receives the exact same byte-for-byte history on Turns 2-5 and 7,
  preventing engine-specific reply lengths or early EOS (e.g., `mlx-2bit` stopping at `249` tokens in Test B) from
  confounding `delta_tokens` and `prompt_tokens`. Turn 1's own measured `gen_tokens`, `finish_reason`, and
  `decode_tps` are still recorded. Real self-generated replies are tested in Pre-freeze Check #1 and the thinking-ON
  sensitivity run.
- **Cold-vs-warm greedy equivalence check:** On measured session 1, start one fresh server restart after Turn 8 and
  run Turn 2's exact message array cold (single request). Compare greedy output tokens against warm Turn 2. (Exact
  match or mismatch recorded per engine; divergence flags `"hit with state/output divergence"`.)
- **Leading nonce rule:** Both `[<nonce1>]\n` (Turn 1) and `[<nonce2>]\n` (Turn 6) sit at the **very beginning** of
  the user message, never after the document. Log SHA-256 of rendered prefix identifiers for Turn 1 and Turn 6.
- **Memory sampling fix:** On every `0.5 s` tick, discover all descendant PIDs of `srv.proc.pid` recursively, sum
  their **instantaneous** `ri_phys_footprint`, and take the max across the session (`per_session_peak_gib`) and across
  the row (`peak_gib`). Record `pid_tree_max_pids`. Also record `loaded_gib` (noting `mlx-lm` is lazy before Turn 1).
- **Usage / `cached_tokens` guard:** Request `stream_options: {"include_usage": true}`. Never silently drop it on
  HTTP 400; if dropped, set `usage_available: false` explicitly on that turn.
- **Failure policy:** Any HTTP error, timeout (`3600 s`), or server crash records `error` explicitly in JSONL and
  never silently drops a session. Failed sessions are reported in the table.

## Targeted sensitivity checks (fast main-stack pair only: `mlx-4bit` and `gguf-IQ3_XXS`)

Run after the 6 primary rows (~25-35 min total):
1. **Thinking-ON check:** `max_tokens=1024`, thinking enabled (no override), feeding back each engine's **own real**
   Turn 1 reply verbatim (preserving `reasoning_content` / `<think>` as the server returns it) into Turn 2, once
   with default `preserve_thinking` and once (if supported) with `preserve_thinking: false`. Tests whether real
   completed/truncated `<think>` blocks invalidate prefixes.
2. **Cache-cap-matched memory check:** `mlx-4bit` with `--prompt-cache-bytes 8589934592` (8 GiB, matching
   `llama.cpp`'s `--cache-ram 8192`) running the same 1 warmup + 3 measured sessions (plus optional multi-session
   no-restart comparison if cache retention shows up).

*(Optional diagnostic if `llama.cpp` shows coarse 8,192-token checkpoint rollback on Turn 7 or Turn 8: one extra
`gguf-IQ3_XXS` run with `--checkpoint-min-step 512`, logged separately.)*

## Metrics, formulas, and JSONL schema (`study/results/b_warm_speed.jsonl`)

Per turn record (one JSON line per turn, or nested cleanly inside one JSON line per session; `speed_b_warm.py` writes
one line per session with full `turns` array plus row-summary lines):
- Identifiers: `id`, `runtime`, `variant` (`baseline` | `thinking_on` | `cache_cap_8g` | `cold_t2_check`),
  `machine`, `host`, `session_idx`, `is_warmup`, `at_start`, `at_end`
- Environment/logs: `server_args`, `cache_flags`, `offloaded_layers`, `thermal_before`, `thermal_after`,
  `loaded_gib`, `per_session_peak_gib`, `pid_tree_max_pids`, `error`
- Per turn: `turn_idx`, `nonce_sha256`, `prompt_tokens`, `expected_delta_tokens`, `cached_tokens` (`null` if
  unavailable), `cache_n` (llama `timings.cache_n` when exposed), `usage_available`, `gen_tokens`,
  `finish_reason`, `closed_think`, `ttft_s`, `decode_tps`, `turn_total_s`, `delta_prefill_tps`,
  `needle_expected`, `needle_hit`, `output_sha256`

Exact derived formulas (implemented in `study/warm_analyze.py`):
- **Length-scaled TTFT ratio** (zero reuse = `1.0x`):
  `ttft_ratio(k) = turn_ttft_s(k) / (turn6_ttft_s * (prompt_tokens(k) / prompt_tokens(6)))`
- **Cold prefill rate & avoided-prefill fraction:**
  `cold_rate_tps = 0.5 * (prompt_tokens(1) / turn1_ttft_s + prompt_tokens(6) / turn6_ttft_s)`
  `reused_tokens_est(k) = max(0, prompt_tokens(k) - turn_ttft_s(k) * cold_rate_tps)`
  `avoided_frac(k) = reused_tokens_est(k) / max(1, prompt_tokens(k) - expected_delta_tokens(k))`
- **Evaluated prefill speed** (when `cached_tokens` is reported):
  `evaluated_prefill_tps(k) = (prompt_tokens(k) - cached_tokens(k)) / turn_ttft_s(k)`
- **Fixed cache-restore overhead vs marginal delta prefill** (ordinary least-squares line through Turns 2, 4 at
  ~500 tokens and Turns 3, 5 at ~1,500 tokens, per session then median across sessions):
  `ttft_s = t_overhead_s + delta_tokens / marginal_delta_prefill_tps`
- **Session totals** (computed **per measured session first**, then median and min-max range across sessions):
  - `warm_session_5t_s` = sum of `turn_total_s` for Turns 1..5 normalized to `gen=256` (`ttft_s + 256 / decode_tps`
    for each turn, so early EOS cannot distort speed).
  - `cold_session_5t_s` = `t_cold(prompt_tokens(1), 256) + sum_{k=2..5} t_cold(prompt_tokens(k), 256)` where
    `t_cold(P, G) = P / cold_rate_interp(P) + G / decode_tps(1)` and `cold_rate_interp(P)` linearly interpolates
    between Turn 1's rate at `prompt_tokens(1)` and Turn 6's rate at `prompt_tokens(6)`.
  - For `N in {10, 20}` and `G in {256, 1000}`:
    `t_cold_1 = prompt_tokens(1) / (prompt_tokens(1) / turn1_ttft_s) + G / decode_tps(1)`
    `t_warm_avg = mean_{k in 2..5}(turn_ttft_s(k) + G / decode_tps(k))`
    `projected_Nt_G_s = t_cold_1 + (N - 1) * t_warm_avg`
  - **Context-overflow label:** Any projection whose modeled total context (`30,000 + (N - 1) * (1,000 + G)`)
    exceeds `CTX=40960` (`10t gen=256`: ~41.3k; `10t gen=1,000`: ~48.0k; `20t gen=256`: ~53.9k; `20t gen=1,000`:
    ~68.0k) is explicitly labeled as a **constant-35k illustrative extrapolation** assuming larger or compacted
    context, not an executed `CTX=40960` run.

## Decision rules and thresholds (fixed before running)

1. **Prefix-cache classification (evaluated on median of 3 measured sessions, plus Turn 7/8 separately):**
   - **Verified tail hit:** `ttft_ratio <= 0.05` on both Turn 2 and Turn 4 (or reported `cached_tokens >= 0.95 *
     (prompt_tokens - expected_delta_tokens)`), **AND** Turn 3/5 stay `<= 0.12`.
   - **Coarse checkpoint / partial reuse:** `0.05 < ttft_ratio <= 0.50` (report exact `avoided_frac` and replayed
     token estimate).
   - **Cache miss:** `ttft_ratio > 0.50`.
   - **Correctness modifier:** Needle recall (`CODE_A`, `CODE_B`) and cold-vs-warm Turn 2 greedy match must pass; any
     failure downgrades the label to **"cache hit with state/output divergence"**.
2. **Primary deciding metric and ranking flip:**
   - Primary deciding metric: **`projected_10t_s` at `gen=1,000`** (matching Test B's agent-shaped 1,000-token reply;
     explicitly labeled as constant-35k extrapolation past `CTX=40960`). All other metrics (`gen=256`, 5t, 20t,
     Turn 7/8, pairwise mid-pack inversions) are reported descriptively.
   - **Decisive ranking flip:** A different engine achieves strictly lower `projected_10t_s` (`gen=1,000`) by
     **> 15%** with **no overlap** across the measured session ranges. Swaps inside 15% are reported as "nominal
     leader changed inside the 15% tie band."
3. **Tie-break (aligned with `study/PROTOCOL.md` Step 4):**
   - Two engines within **15%** on `projected_10t_s` (`gen=1,000`) are tied on session speed. Editability without
     rebuild breaks the tie (`mlx-lm` over `llama.cpp`). Ties involving `MLXL3` resolve against `MLXL3`. Peak RAM
     headroom is reported alongside as a practical consideration, not used to override Step 4.
4. **Failure handling:**
   - Record Turn 2 misses as-is; **do not silently patch chat templates or server flags**. Any diagnostic rerun
     must be logged in the deviations log and reported separately.

## Predictions (revised before any warm-turn result)

- **W1 (main stacks):** Both `llama.cpp` and `mlx-lm` achieve verified tail hits (`ttft_ratio <= 0.05`) on linear
  Turns 2-5 despite the 48 Gated DeltaNet layers. Turn 7/8 may show coarse-checkpoint rollback on `llama.cpp`
  (default 8,192-token step) or a miss on `mlx-lm`'s untrimmable `ArraysCache`.
- **W2 (`mlx-lm` vs `llama.cpp`):** At `projected_10t_s` (`gen=1,000`), `mlx-4bit` (`~415 s`) and `gguf-IQ3_XXS`
  (`~418 s`) remain well inside the 15% tie band (editability selects `mlx-lm`), with `llama.cpp` saving ~10-13 GiB
  peak RAM on isolated single-session runs.
- **W3 (`MLXL3` narrowing depends on delta and reply length):** Using `b_speed.jsonl` rates for `exl3-3.00`
  (`48.8 tok/s` 1k prefill, `22.05 tok/s` 32k decode), if `PromptCache::Qwen` hits on Turns 2-5, its single-turn
  ratio vs `mlx-4bit` narrows from `~6.3x` cold to `~2.4x` (500 delta / 256 gen), `~3.6x` (1,500 delta / 256 gen),
  and `~1.9x` (1,000 delta / 1,000 gen). Across a full 10-turn session it sits around `~3.0x` (`gen=1,000`, `~1,263 s`)
  or `~5.2x` (`gen=256`, `~926 s`). On Turn 8, single-checkpoint `PromptCache::Qwen` misses after Turn 6 eviction.
- **W4 (`nariq-3.0` and `ik-IQ3_KS`):** Both stay clearly behind the main stacks across every metric. At `gen=256`,
  `nariq-3.0` (`~681 s` at 10t) beats `exl3-3.00` (`~926 s`) because of its faster prefill (`91.9` vs `48.8 tok/s`),
  flipping only at `gen=1,000` (`~1,402 s` vs `~1,263 s`).
- **W5 (thinking-ON cache-busting risk):** In the thinking-ON sensitivity run, at least one engine risks invalidating
  Turn 2's prefix if it strips `<think>` or alters `reasoning_content` / empty `<think></think>` tags on re-render.

## Pre-freeze checks (run on Mac Studio before the freeze commit)

1. Confirm `speed_b_warm.py` non-overlapping word slices produce exact expected token counts from `eval/wiki.test.raw`.
2. Inspect rendered 2-turn prompt **token IDs** (not just strings) with `enable_thinking: false` (and `reasoning_effort:
   "none"` on `MLXL3`) and with real self-generated replies, confirming prefix equality and exact `cached_tokens` /
   `cache_n` response fields.
3. Verify the instantaneous recursive process-tree memory sampler returns > 10 GiB for `MLXL3` on `exl3-3.00` and
   check whether `mlx-lm` spawns any helper processes.
4. Run a 5-rep consecutive 32k smoke check on `mlx-4bit` to diagnose the `+2.38%` to `+2.74%` rep-3 drift observed in
   `b_speed.jsonl` (decide whether `mlx-4bit` and `gguf-IQ3_XXS` need `n=5` measured sessions).
5. Run synthetic unit tests on `study/warm_analyze.py` (clean tail hit, 8,192-token checkpoint rollback, full miss,
   `mlx-lm` miss vs `llama.cpp` hit, divergence flag, flip inside/outside 15% band).
6. Run a 1-session smoke test on `gguf-IQ3_XXS` and `mlx-4bit` to verify end-to-end parsing, cooldown, and schema.

## Deviations log

| Date | Change | Reason |
| --- | --- | --- |
| 2026-12-31 | Moved Turn 1 nonce to the very start of the user prompt (matching Turn 6), added SHA-256 logging, and specified server restart before each measured session. | R1 M1, R2 Minor #2 (pre-result). Trailing nonce + persistent server would let Sessions 1-3 hit warmup Turn 1. |
| 2026-12-31 | Tightened cache-hit threshold from `<= 0.25x` to 3-tier (`<= 0.05x` tail hit / `0.05x-0.50x` partial or checkpoint reuse / `> 0.50x` miss), replaced `cache_speedup_ttft` with length-scaled `ttft_ratio` and `avoided_frac`, and incorporated `cached_tokens` / `cache_n`. | R1 M2, R2 M3 (pre-result). `0.25x` passed an 8,674-token checkpoint rollback (`0.248x`). |
| 2026-12-31 | Added planted 6-digit needle codes (`CODE_A`, `CODE_B`), 1-rep cold-vs-warm Turn 2 greedy match, and made Turn 7 (branch) and Turn 8 (shared-prefix new session) mandatory. | R1 M2, R2 M1 (pre-result). Separates live-slot continuation from checkpoint restore and catches silent DeltaNet corruption. |
| 2026-12-31 | Pinned thinking OFF for baseline (`chat_template_kwargs.enable_thinking: false`, or `reasoning_effort: "none"` for `MLXL3`), used canonical fixed 256-token assistant replies for Turns 2-5/7 speed parity, and added thinking-ON sensitivity run on `mlx-4bit` and `gguf-IQ3_XXS`. | R1 M4, R2 M2 (pre-result). Prevents 256-token mid-`<think>` truncation and reply-length confounding; `MLXL3` source check caught `enable_thinking` rejection. |
| 2026-12-31 | Swapped `exl3-4.00` for KL-matched `exl3-3.00`, added `gsq-IQ3_S` (6 primary rows), and tightened expansion rule to fire only on unexpected results. | R1 Minor #1/M5, R2 M5 (pre-result). Matches Test A KL and avoids ~10-25 hours of unneeded expansion runs. |
| 2026-12-31 | Wrote exact formulas for `cold_session_5t_s`, `warm_session_5t_s`, `projected_10t_s`, `projected_20t_s`, and `t_overhead_s`; pinned `projected_10t_s` (`gen=1,000`) as primary metric with `15%` tie margin and `PROTOCOL.md` Step 4 editability tie-break; labeled projections > 40,960 tokens as constant-35k extrapolations. | R1 M3/M5, R2 M2/M5 (pre-result). Closes undefined math and resolves Rule 2/3 conflict. |
| 2026-12-31 | Added `cache_cap_8g` sensitivity check on `mlx-4bit`, instantaneous recursive PID-tree `ri_phys_footprint` sum, `usage_available` guard, `offloaded_layers` logging for `ik`, exact schema, and `pmset` caveat. | R1 M4/M6, R2 M4/M6 (pre-result). Removes unmatched cache-RAM bias and silent logging gaps. |
| 2026-12-31 | Revised W3/W4 arithmetic to match `b_speed.jsonl` for `exl3-3.00` and `nariq-3.0`, and documented verified default flags/config from staged Mac Studio binaries. | R1 M5, R2 M6 (pre-result). Aligns predictions and flags with primary sources. |
| 2026-12-31 | Added `per_session_lifetime_max_sum_gib` alongside instantaneous `per_session_peak_gib`; kept `n=3` measured sessions; froze protocol. | Pre-freeze checks (pre-result): `gguf-IQ3_XXS` smoke test hit `21.36 GiB` instantaneous vs `27.63 GiB` lifetime max in Test B; `mlx-4bit` 5-rep consecutive 32k drift stayed within `74.72-75.77 s` (`1.4%`); all 5 engines passed 2-turn payload/needle checks (`ik` `66/66`, `MLXL3` `12.38 GiB` across 2 PIDs, `T1->T2` exact prefix `29,949/29,949`). |
| 2027-01-02 | Isolated `exl3-3.00` diagnostics at `MLXL3_PROMPT_CACHE_MIB=8192` and `4096` (both stopped after verifying failure/miss; frozen `b_warm_speed.jsonl` unchanged). | Post-result diagnostic: verified 3 compounding bugs in `MLXL3` `f8cb3ff4` (`256 MiB` default, unvalidated `4096 MiB` cap crashing bridge at save time, and `openai.rs` omitting `conversation_id` so `main.rs` falls back to unique `request_id`). |
