# Warm-turn prefix-caching benchmark on M3 Ultra (256 GB Mac Studio)

From `study/results/b_warm_speed.jsonl` (`python3 study/warm_analyze.py --variant baseline --markdown`), run under
the frozen protocol `study/PROTOCOL_WARM.md` (freeze commit `8edf127`) on 2026-12-31 and 2027-01-01 on
`meatloafs-Mac-Studio.local` (**Apple M3 Ultra, 256 GB unified memory, macOS 26.6.2**, `Qwen3.8-27B`: 48 Gated
DeltaNet `linear_attention` + 16 `full_attention` layers, `CTX=40960`, `temperature=0`, thinking OFF for baseline,
canonical 256-token history replies for speed parity, 1 warmup + 3 measured 8-turn sessions per row with server
restarted before each session, plus a cold-vs-warm Turn 2 greedy match check).

**Note per `study/PROTOCOL.md`:** These are **M3 Ultra** numbers and must not be mixed with M5 Max rows.

## Summary table (6 primary baseline rows, sorted by `projected_10t_s` at `gen=1,000`)

| Row | Engine | Cache class (T2/T4) | T2 / T4 ratio | T7 (branch) / T8 (shared) ratio | T7 / T8 class | Needle | Cold T2 match | Peak GiB (inst / max) | Overhead (s) | 5t warm / cold (256) | `10t*` (1,000) | `20t*` (1,000) |
| --- | --- | --- | --- | --- | --- | --- | --- | ---: | ---: | --- | ---: | ---: |
| **`mlx-4bit`** | `mlx` | `tail_hit` | `0.0351 / 0.0330` | **`0.9722 / 0.9676`** | `miss / miss` | True | True | `49.37 / 49.40` | 0.219 | `132.3 / 455.0 s` | **425.7 s** | 779.6 s |
| **`gguf-IQ3_XXS`** | `llama` | `tail_hit` | `0.0376 / 0.0327` | **`0.0251 / 0.0205`** | `tail_hit / tail_hit` | True | True | `21.37 / 21.37` | 0.243 | `141.5 / 493.0 s` | **440.8 s** | 804.4 s |
| `gsq-IQ3_S` | `llama` | `tail_hit` | `0.0376 / 0.0328` | `0.0250 / 0.0205` | `tail_hit / tail_hit` | True | True | `21.08 / 21.09` | 0.242 | `142.4 / 494.3 s` | 446.4 s | 815.6 s |
| `nariq-3.0` | `nariq` | `tail_hit` | `0.0341 / 0.0303` | `0.0211 / 0.0196` | `tail_hit / tail_hit` | True | True | `19.78 / 19.84` | 1.018 | `526.6 / 1947.4 s` | 1,454.4 s | 2,591.1 s |
| `ik-IQ3_KS` | `ik` | `tail_hit` | `0.0422 / 0.0400` | `0.0436 / 0.0585` | `tail_hit / tail_hit`* | True | True | `27.25 / 27.25` | -0.030 | `694.2 / 1935.5 s` | 3,019.1 s | 5,773.6 s |
| `exl3-3.00` | `mlxl3` | **`miss`** | `0.9972 / 0.9988` | `0.9972 / 0.9969` | `miss / miss` | True | True | `15.88 / 16.06` | 636.759 | `3450.1 / 3449.0 s` | 7,310.1 s | 14,689.5 s |

*\*Note on `ik-IQ3_KS` T8:* `cached_tokens=28,672 / 29,957` (`95.87%` of prior prefix, rounding to its 512-token
checkpoint interval), so `cached_frac >= 0.95` classifies it as `tail_hit` even though its length-scaled TTFT ratio
is `0.0585x` (`18.20 s` vs `1.74 s` on `llama.cpp`). `ik-IQ3_KS` logged `offloaded_layers="66/66"` on every session.
`10t*` and `20t*` at `gen=1,000` (and `20t` at `gen=256`) are constant-35k illustrative extrapolations past
`CTX=40960`.

## Secondary session projections (`gen=256`) and measured range

| Row | `10t*` (256) | `20t*` (256) | `10t*` (1,000) 3-rep range | Marginal delta prefill (tok/s) |
| --- | ---: | ---: | --- | ---: |
| `mlx-4bit` | 193.1 s | 314.7 s | `[424.6, 427.0]` | 349.2 |
| `gguf-IQ3_XXS` | 205.6 s | 333.7 s | `[440.6, 441.9]` | 308.6 |
| `gsq-IQ3_S` | 207.2 s | 336.8 s | `[445.6, 446.8]` | 307.7 |
| `nariq-3.0` | 735.8 s | 1,154.2 s | `[1447.3, 1455.4]` | 85.7 |
| `ik-IQ3_KS` | 1,124.2 s | 1,984.1 s | `[3000.5, 3026.2]` | 66.1 |
| `exl3-3.00` | 6,969.1 s | 14,006.9 s | `[7308.2, 7310.4]` | 24.9 |

## Key findings

1. **Verdict (Rule 2 and Rule 3):** `tie_band_15pct`. On linear multi-turn sessions (`projected_10t_s` at
   `gen=1,000`), `mlx-4bit` (`425.7 s`) leads `gguf-IQ3_XXS` (`440.8 s`) by **`3.55%`**, inside the `15%` tie band
   (`PROTOCOL.md` Step 4 editability selects `mlx-lm`). No non-main engine is within `20%` of any main stack, so the
   **expansion rule did not trigger**.
2. **All 4 cache-hitting engines passed correctness:** Every engine recalled all planted 6-digit needles on T4, T7,
   and T8 (`needle=True` on 100% of measured sessions) and matched a fresh cold Turn 2 request token-for-token under
   greedy decoding (`Cold T2 Match=True` on all 6 rows). No silent Gated DeltaNet state corruption was observed.
3. **Branching (T7) and shared-prefix reuse after eviction (T8) split `mlx-lm` vs `llama.cpp` wide open:**
   - `llama.cpp` (`gguf-IQ3_XXS`, `gsq-IQ3_S`) hit the cache at **`2.19 s`** (`30,334` cached) on T7 and
     **`1.74 s`** (`29,433` cached) on T8. `nariq-3.0` (`7.35 s` / `6.62 s`) and `ik-IQ3_KS` (`14.00 s` / `18.20 s`)
     also hit both.
   - `mlx-lm` (`mlx-4bit`) suffered a **100% miss** on both T7 (`77.44 s`, `0` cached) and T8 (`74.78 s`, `0`
     cached), a **35x to 43x latency gap** behind `llama.cpp` whenever an agent branches or restarts from a shared
     prefix after another prompt runs.
4. **Why `MLXL3` (`exl3-3.00`) missed 100% of turns (3 compounding bugs verified in `f8cb3ff4` source):**
   Per Rule #4, `exl3-3.00` was recorded as-is under default flags (`0%` reuse across T2-T8, `7,310.1 s` at `10t*`).
   Follow-up diagnostics (default `256 MiB`, `MLXL3_PROMPT_CACHE_MIB=8192`, and `MLXL3_PROMPT_CACHE_MIB=4096`)
   uncovered **three separate bugs** that make prefix caching unreachable over `/v1/chat/completions` in
   `EnriqueGalindo/mlxl3` `f8cb3ff4`:
   1. **Default budget too small (`memory_policy.rs:3`):** `DEFAULT_PROMPT_CACHE_BYTES` is **`256 MiB`**, while a
      single 29,696-token `Qwen3.8-27B` snapshot requires **`1.96 GiB`** (`2,100,951,041` bytes), so default runs
      log `"snapshot at 29696 tokens NOT saved, over the MLXL3_PROMPT_CACHE_MIB budget"` and re-prefill every turn.
   2. **Hard `4096` MiB cap not validated at startup (`memory_policy.rs:21-23`, `main.rs:3644-3650`):**
      `mib_budget()` rejects values above `4096`, and `prompt_cache_budget()` is only evaluated when saving a
      snapshot. Passing `MLXL3_PROMPT_CACHE_MIB=8192` passed startup, spent 10+ minutes prefilling 30k tokens, and
      crashed the bridge on save (`MLXL3 bridge exited during generation`, `gen=0`).
   3. **`/v1/chat/completions` never sets `conversation_id` (`openai.rs:947-958`, `main.rs:7468-7472`,
      `direct_model.rs:334`):** Even with `MLXL3_PROMPT_CACHE_MIB=4096` (so snapshots save cleanly with no warning),
      `openai.rs` builds each bridge request without `conversation_id`. `main.rs` falls back to
      `&request.request_id` (which increments uniquely on every HTTP request), so `c.conversation == conversation`
      is guaranteed false on every turn. In our cancelled 1-session `4096 MiB` diagnostic check, Turn 1 through
      Turn 6 still re-prefilled from token 0 (`T1=624.6 s`, `T2=644.1 s`, `T3=683.3 s`, `T4=702.6 s`,
      `T5=741.3 s`, `T6=749.0 s`; normal output `gen=256`, `needle=True`).

   Its real process-tree peak RAM across 2 PIDs was **`15.88 / 16.06 GiB`** (vs `0.00 / 0.01 GiB` wrapper-only in
   Test B).
5. **Memory gap on `mlx-lm` vs `llama.cpp` is cache-cap driven:** Default unbounded `mlx-4bit` peaked at
   **`49.37 / 49.40 GiB`**, vs **`21.37 GiB`** for `gguf-IQ3_XXS` and **`21.08 / 21.09 GiB`** for `gsq-IQ3_S`.
   Passing `--prompt-cache-bytes 8589934592` (matching `llama.cpp`'s 8 GiB `--cache-ram`) dropped `mlx-4bit` to
   **`35.99 / 36.12 GiB`** (-13.3 GiB) with identical speed (`10t*=424.3 s` vs `425.7 s`, T7/T8 still missed).

## Sensitivity checks

### Cache-cap-matched `mlx-4bit` (`--prompt-cache-bytes 8589934592`, 3 measured sessions)

| Variant | Cache class | T2 / T4 ratio | T7 / T8 ratio | Peak GiB (inst / max) | 5t warm (256) | `10t*` (1,000) | `20t*` (1,000) |
| --- | --- | --- | --- | ---: | ---: | ---: | ---: |
| `baseline` (unbounded) | `tail_hit` | `0.0351 / 0.0330` | `0.9722 / 0.9676` | `49.37 / 49.40` | 132.3 s | 425.7 s | 779.6 s |
| `cache_cap_8g` (8 GiB) | `tail_hit` | `0.0350 / 0.0330` | `0.9694 / 0.9651` | `35.99 / 36.12` | 132.0 s | 424.3 s | 776.8 s |

### Thinking-ON sensitivity (`max_tokens=1024`, real self-generated Turn 1 reply fed back verbatim)

| Engine / row | `preserve_thinking` | T1 `prompt` / `finish` / `closed_think` | T2 `prompt` / `cached` | T2 TTFT (s) | Peak GiB |
| --- | --- | --- | --- | ---: | ---: |
| `mlx-4bit` | `True` (default) | `29,989` / `length` / `False` (`rlen=4174`) | `31,038` / `31,013` | 0.375 s | 30.83 |
| `mlx-4bit` | `False` | `29,989` / `length` / `False` (`rlen=4174`) | `30,009` / `29,987` | 0.368 s | 30.52 |
| `gguf-IQ3_XXS` | `True` (default) | `29,989` / `length` / `False` (`rlen=3909`) | `31,038` / `31,012` | 0.618 s | 15.36 |
| `gguf-IQ3_XXS` | `False` | `29,989` / `length` / `False` (`rlen=3909`) | `30,009` / `29,985` | 0.238 s | 15.21 |

Both engines still achieved full prefix-cache reuse on Turn 2 regardless of `preserve_thinking`, even though Turn 1
hit `max_tokens=1024` mid-`<think>` with empty `content=""`. (On `gguf-IQ3_XXS` with `preserve_thinking=False`,
Turn 2 also hit `length` mid-`<think>`.)

## Prediction scorecard (W1 to W5)

- **W1 (main stacks hit linear cache; T7/T8 risk on `mlx-lm` / `llama.cpp`):** **Mostly right.** Both hit linear
  Turns 2-5 cleanly; `mlx-lm` missed 100% on T7/T8 as predicted. `llama.cpp` did *not* fall back 8,192 tokens on T7/T8;
  it hit cleanly at `2.19 s` / `1.74 s`.
- **W2 (`mlx-4bit` vs `gguf-IQ3_XXS` inside 15% tie band):** **Right.** `425.7 s` vs `440.8 s` (`3.55%` gap).
  `llama.cpp` saved `28.0 GiB` vs default unbounded `mlx-lm` (and `14.6 GiB` vs 8 GiB capped `mlx-lm`).
- **W3 (`exl3-3.00` narrowing if `PromptCache::Qwen` hits):** **Wrong under both default and `4096 MiB` flags**
  because of the 3 bugs above (`256 MiB` default, unvalidated `4096 MiB` cap, and missing `conversation_id` in
  `openai.rs`). Testing `PromptCache::Qwen` itself requires fixing `openai.rs` to pass a stable conversation key or
  matching by token prefix directly.
- **W4 (`nariq-3.0` and `ik-IQ3_KS` stay behind main stacks; `nariq-3.0` beats `exl3-3.00` at `gen=256`):**
  **Right** (and because `exl3-3.00` missed under defaults, `nariq-3.0` beat it at both `gen=256` and `gen=1,000`).
- **W5 (thinking-ON cache-busting risk):** **Wrong on Turn 2** for `mlx-4bit` and `gguf-IQ3_XXS`. Both hit Turn 2's
  cache under both `preserve_thinking=True` and `preserve_thinking=False`.
