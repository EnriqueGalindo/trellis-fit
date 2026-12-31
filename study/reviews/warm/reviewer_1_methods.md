# Independent Protocol Review: Reviewer 1 (Methods, Measurement Validity, Statistics, and Reproducibility)

Target: [PROTOCOL_WARM.md](file:///Users/meatloaf/.gemini/antigravity/brain/f8d8a1ef-4002-4867-8f63-b3bdd85b0976/scratch/trellis-fit-push/study/PROTOCOL_WARM.md)

Cross-checked against:
- [PROTOCOL.md](file:///Users/meatloaf/.gemini/antigravity/brain/f8d8a1ef-4002-4867-8f63-b3bdd85b0976/scratch/trellis-fit-push/study/PROTOCOL.md)
- [speed_b.py](file:///Users/meatloaf/.gemini/antigravity/brain/f8d8a1ef-4002-4867-8f63-b3bdd85b0976/scratch/trellis-fit-push/study/speed_b.py)
- [task_gate.py](file:///Users/meatloaf/.gemini/antigravity/brain/f8d8a1ef-4002-4867-8f63-b3bdd85b0976/scratch/trellis-fit-push/eval/task_gate.py)
- [evallib.py](file:///Users/meatloaf/.gemini/antigravity/brain/f8d8a1ef-4002-4867-8f63-b3bdd85b0976/scratch/trellis-fit-push/eval/evallib.py)
- [test_b_m3ultra.md](file:///Users/meatloaf/.gemini/antigravity/brain/f8d8a1ef-4002-4867-8f63-b3bdd85b0976/scratch/trellis-fit-push/study/results/test_b_m3ultra.md)
- [b_speed.jsonl](file:///Users/meatloaf/.gemini/antigravity/brain/f8d8a1ef-4002-4867-8f63-b3bdd85b0976/scratch/trellis-fit-push/study/results/b_speed.jsonl)
- [test_a_quality_points.csv](file:///Users/meatloaf/.gemini/antigravity/brain/f8d8a1ef-4002-4867-8f63-b3bdd85b0976/scratch/trellis-fit-push/study/results/test_a_quality_points.csv)
- [a_manifest.json](file:///Users/meatloaf/.gemini/antigravity/brain/f8d8a1ef-4002-4867-8f63-b3bdd85b0976/scratch/trellis-fit-push/study/a_manifest.json)

Note on verification scope: Engine source trees (`mlx-lm`, `llama.cpp`, `MLXL3`, `ik_llama.cpp`, `nari-llama.cpp`), `study/speed_b_warm.py` (not yet written), and `eval/wiki.test.raw` are not present in this checkout. Claims in `PROTOCOL_WARM.md` about engine default cache flags and source-code mechanisms are treated as **unverified** by this review.

---

## 1. Summary of the protocol

This follow-up protocol extends the published M3 Ultra Test B benchmark (`study/results/test_b_m3ultra.md`) to answer a reader question about multi-turn agent sessions with prefix caching on the hybrid `Qwen3.8-27B` model (48 Gated DeltaNet `linear_attention` layers and 16 `full_attention` layers). Using five already-staged engines on a 256 GB Apple M3 Ultra Mac Studio (`mlx-lm`, `llama.cpp`, `MLXL3`, `ik_llama.cpp`, and `nari-llama.cpp`), it plans a primary 5-row matrix near the 3 to 4 bit tier, with a pre-specified expansion rule to the remaining 12 Test B rows. Each row runs 1 warmup plus 3 measured 6-turn sessions (one cold ~30k turn, four warm turns adding ~500 or ~1,500 tokens up to ~35k, and one cold ~35k control) at `max_tokens=256`, `temperature=0`, and `CTX=40960`, plus a recursive process-tree memory sampling fix so `MLXL3`'s real RAM footprint is measured. From those timings it classifies whether each engine achieves a verified cache hit (`<= 0.25x` cold TTFT on Turns 2 and 4), projects 5-, 10-, and 20-turn session totals (at both 256- and 1,000-token replies), and checks whether the engine ranking flips relative to Test B.

## 2. Overall recommendation

**Major revisions.**

The research question is concrete, well-motivated, and genuinely novel relative to Test B (which explicitly defeated prefix caching): whether hybrid DeltaNet + full-attention prefix caches actually work across five Mac engines, and how warm turns reshape total session latency and memory. However, as drafted, the protocol is not ready to freeze. Its Turn 1 nonce placement contradicts Turn 6 and would break the cold baseline across repeated sessions; its `<= 0.25x` cache-hit rule and `cache_speedup_ttft` ratio are too weak and confounded to separate true prefix reuse from coarse checkpoint fallbacks or silent state corruption; its `projected_10t_s` and `projected_20t_s` formulas are mathematically underspecified and extrapolate past `CTX=40960`; appending each engine's own un-controlled reply (with unspecified `<think>` / `reasoning_content` handling) confounds speed with output length and truncation; and its ranking-flip threshold, expansion trigger, and prediction W3 do not line up with the variance and effect sizes already visible in `b_speed.jsonl`. None of these flaws require new hardware or downloads; all are fixable cleanly before freezing and writing `speed_b_warm.py`.

---

## 3. Major concerns

### M1. Turn 1 nonce placement and unspecified cross-session cache state invalidate the cold baseline

- **Where:** `PROTOCOL_WARM.md`, Session design table (lines 62-72); compare `speed_b.py:153-159`.
- **Problem:**
  1. Turn 1 is written as `System prompt + ~30k WikiText document + task prompt (fresh unique nonce)`, putting the nonce at the **end** (or inside the task prompt after the document). By contrast, Turn 6 is written as `Fresh unique nonce + ~35k WikiText document + task prompt`. If implemented literally as written, Sessions 1, 2, and 3 (following the discarded warmup session) will share the exact ~30k WikiText prefix with the warmup session. Any engine with working prefix caching will hit the cache on Turn 1, collapsing `turn1_ttft_s` from ~76-593 s down to a short delta. That causes the first cache-hit criterion (`turn2_ttft_s <= 0.25 * turn1_ttft_s`) to **fail falsely** on working engines and corrupts `warm_session_5t_s`.
  2. The protocol does not specify whether the server is restarted (or cache explicitly flushed) between the warmup session and measured sessions 1-3. Even with a leading nonce, retaining 4 previous 30k-35k sessions plus Turn 6 cold prompts inside `--cache-ram 8192` or `LRUPromptCache` can silently change RAM usage across reps, trigger mid-session eviction on session 2 or 3, or cause uneven memory accounting against engines that do not retain old sessions.
- **Why it matters:** Directly breaks both outcome-neutral cold baselines (`turn1_ttft_s` and `peak_gib`) and can invert the primary yes/no answer on whether an engine achieves prefix-cache reuse.
- **Concrete fix:**
  - Place the unique nonce at the **very beginning** of the first user content (or before the WikiText body, immediately after an identical minimal system header only if the template requires a system role; never after the document) for both Turn 1 and Turn 6. Log a SHA-256 hash of each rendered Turn 1 and Turn 6 prompt prefix to prove zero cross-session overlap.
  - Explicitly choose and document one session-isolation policy: restart the server before each measured session (cleanest for isolated per-session `peak_gib` and zero eviction drift), OR keep one server alive intentionally to stress cache eviction and report `peak_gib` **per session** as well as overall.
  - Add an outcome-neutral cold-baseline check: verify `turn1_ttft_s` matches Test B's 32k cold TTFT (scaled by actual token count) and matches `turn6_ttft_s * (turn1_prompt_tokens / turn6_prompt_tokens)` within 10% (unless an engine has strong superlinear attention scaling, in which case flag it).

### M2. The `<= 0.25x` cache-hit rule is too permissive, `cache_speedup_ttft` is confounded, and there is no state-correctness check

- **Where:** `PROTOCOL_WARM.md`, Metrics and definitions (line 85) and Decision rules #1 (lines 95-100).
- **Problem:**
  1. Using `b_speed.jsonl` rates, a ~500-token warm delta over a ~30k-35k prompt is only `0.010x` to `0.016x` of cold TTFT (`mlx-4bit`: `0.0154x`; `gguf-IQ3_XXS`: `0.0146x`; `exl3-4.00`: `0.0164x`; `nariq-3.0`: `0.0162x`; `ik-IQ3_KS`: `0.0101x`). A `<= 0.25x` cutoff is **15x to 25x looser** than a real full-prefix hit. Concretely, `llama.cpp` and `nari-llama.cpp` default to `--ctx-checkpoints` with min step `8192` (as cited in the protocol). If Turn 4 (~33,250 tokens) misses the latest tokens and rolls back to checkpoint `24,576`, it re-prefills **~8,674 tokens** (17x more than the 500-token delta). At constant prefill rate, `8674 / 35000 = 0.248x`, which **passes** `<= 0.25x` as a "verified cache hit"! Even a full 8,192-token re-prefill gives `8192 / 35000 = 0.234x`.
  2. `cache_speedup_ttft = turn6_cold_ttft_s / median(turn2_ttft_s, turn4_ttft_s)` confounds prompt-length ratio with delta-size ratio. Even with **zero** cache reuse, `35000 / 30750 = 1.14x` (not `1.0x`). With perfect reuse and constant prefill rate, it equals `35000 / 500 = 70x`, which reflects prompt construction rather than engine reuse efficiency. It also ignores Turns 3 and 5 (~1,500-token deltas).
  3. **No manipulation check for DeltaNet recurrent-state correctness.** On a hybrid model with 48 Gated DeltaNet layers, an engine can deliver a fast TTFT by silently dropping/resetting recurrent state or failing to restore the exact prior turn's state. Fast TTFT alone does not prove valid prefix-cache reuse.
  4. **Turn 7 branching check is left undecided** ("optional Turn 7 branching check to be decided before freezing"), leaving an open researcher degree of freedom.
- **Why it matters:** Without tightening the threshold and checking output/state validity, the protocol can falsely label a broken or coarse checkpoint rollback (8k-token re-prefill) as a "verified cache hit."
- **Concrete fix:**
  - Define an **avoided-prefill fraction** metric alongside raw TTFT ratios: `reused_tokens_est = max(0, total_prompt_tokens - warm_ttft_s * cold_rate_tps)` divided by `expected_prefix_tokens`, and separately report `ttft_ratio = turn_ttft_s / cold_ttft_scaled_s` (scaling Turn 6's cold TTFT by `turn_k_prompt_tokens / turn6_prompt_tokens` so zero reuse equals `1.0x`).
  - Tighten verified cache-hit tiers (for a ~500-token delta over ~30k-35k): `<= 0.10x` (or `<= 0.05x`, allowing ~3x overhead for DeltaNet snapshot/restore) = verified full/near-full hit; `0.10x-0.50x` = partial or checkpoint-quantized reuse (report exact `effective_reused_frac` and `cached_tokens` when returned); `> 0.50x` = miss. Also check Turns 3 and 5 (~1,500-token delta, ideal ratio `~0.045x`) to confirm cache hits persist as context grows past the `32,768` boundary.
  - Add an outcome-neutral **positive control and correctness check**: plant a simple unique fact/code in Turn 1's document and verify Turn 2 or Turn 4 recalls it correctly (or compare greedy Turn 2 output / logprob against a cold uncached request of the exact same Turn 2 message array). This proves the restored DeltaNet + KV cache is semantically intact, not just fast.
  - Decide Turn 7 before freezing (recommended: make it a fixed mandatory check if you care about checkpoint rollback on branch edits, e.g., rewind to Turn 1 + different short follow-up, or remove it cleanly to a separate section).

### M3. `projected_10t_s` and `projected_20t_s` are underspecified, extrapolate past `CTX=40960`, and conflate `delta_prefill_tps` with fixed overhead

- **Where:** `PROTOCOL_WARM.md`, Metrics and definitions (lines 83-92) and Session design (lines 58-72).
- **Problem:**
  1. **Undefined formulas:**
     - `projected_10t_s` and `projected_20t_s` say "Turn 1 cold + (N-1) warm turns using the median warm turn (Turns 2-5 average)". This is ambiguous: does it take the per-session mean of Turns 2-5 and then the median across 3 sessions, or the median of each turn across 3 sessions and then average Turns 2-5? It also never states how `1,000-token replies` are modeled (do the extra 744 reply tokens per turn only add `744 / decode_tps` to the current turn, or also add `744` extra tokens to the next turn's delta/context?).
     - `cold_session_5t_s` says "Turn 1 cold + 4 cold turns modeled at the Turn 1/6 rate" without giving the formula (average of Turn 1 and Turn 6 prefill rates? linear interpolation by context length? which decode rate?).
  2. **Context overflow past `CTX=40960`:** Starting from 30,000 tokens and adding an average of 1,000 new user/tool tokens per warm turn (average of 500 and 1,500):
     - At `gen=256`: 10 turns = `30,000 + 9 * 1,256 = 41,304` tokens (**slightly over** `CTX=40960`); 20 turns = `30,000 + 19 * 1,256 = 53,864` tokens (**31% over** `CTX=40960`).
     - At `gen=1,000`: 10 turns = `30,000 + 9 * 2,000 = 48,000` tokens (**17% over** `CTX=40960`); 20 turns = `30,000 + 19 * 2,000 = 68,000` tokens (**66% over** `CTX=40960`).
     Even worse, `b_speed.jsonl` shows real context-length degradation before 32k: `mlx-4bit` decode drops **13.0%** from 1k to 32k (`36.19 -> 31.50` tok/s), `gguf-IQ3_XXS` drops **12.5%** (`36.45 -> 31.91` tok/s), and `ik-IQ3_KS` prefill drops **39.6%** (`176.6 -> 106.6` tok/s). Extrapolating constant 30k-35k rates out to 48k-68k ignores both context-window feasibility and quadratic attention growth.
  3. **`delta_prefill_tps = new tokens / ttft_s` mixes fixed overhead with token rate:** Checkpoint restore, KV lookup, and recurrent-state copying add a constant per-turn latency `t_overhead` that disproportionately depresses `delta_prefill_tps` on 500-token turns relative to 1,500-token turns.
- **Why it matters:** Both `projected_10t_s` and `projected_20t_s` are primary inputs to Decision rules #2 and #3 and the expansion rule, yet two independent implementers cannot guarantee computing the same number, and the modeled 20-turn session cannot physically execute at `CTX=40960`.
- **Concrete fix:**
  - Write explicit equations in the protocol for `cold_session_5t_s`, `warm_session_5t_s`, `projected_10t_s`, and `projected_20t_s` (both `gen=256` and `gen=1,000`), and explicitly label projections exceeding `40,960` tokens as **constant-rate illustrative projections (assuming larger context or sliding/compacted context)** rather than measured feasible runs. (Alternatively, start Turn 1 at ~12k-16k tokens if you want a real 10-turn trajectory to stay inside `CTX=40960`, or raise `CTX` if memory permits.)
  - Fit `ttft_s = t_overhead + delta_tokens / marginal_delta_prefill_tps` across the 500-token turns (2, 4) and 1,500-token turns (3, 5) to separate fixed cache-restore latency from marginal delta-prefill speed.

### M4. Self-generated assistant replies and unspecified `<think>` / EOS handling break cross-engine comparability

- **Where:** `PROTOCOL_WARM.md`, Session design (lines 58-72) and Pre-freeze checks #1 (line 125).
- **Problem:**
  1. Each engine feeds **its own** assistant reply verbatim back into Turns 2-5. The 5 primary rows span `3.157 bpw` (`nariq-3.0`, WikiText KL `0.1118`) to `4.724 bpw` (`mlx-4bit`, KL `0.0633`), plus `exl3-4.00` (unmeasured KL in `test_a_quality_points.csv`). Different quants generate different token counts, stop early at different points (even in `b_speed.jsonl`, `mlx-2bit` stopped early at `217` and `249` tokens instead of `256`), and produce different reasoning lengths. Feeding engine-specific replies causes `prompt_tokens`, `delta_tokens`, and `gen_tokens` to diverge across engines (and across reps if anything is non-deterministic).
  2. `task_gate.py:8` notes thinking is left **on** as shipped. At `max_tokens=256`, `Qwen3.8-27B` can spend all 256 tokens inside `<think>` without ever emitting `</think>` or `content`. Re-sending an unclosed `<think>` turn on Turn 2 tests a malformed truncated reasoning block, not a normal multi-turn agent message. Moreover, the protocol does not specify how `speed_b_warm.py` constructs the assistant message dict when a server returns `reasoning_content` (separate JSON field) versus inline `<think>...</think>` in `content`.
  3. `speed_b.py:173-179` silently retries with `usage_option=False` (dropping `stream_options.include_usage`) on HTTP 400. If `speed_b_warm.py` copies that fallback verbatim, it will silently lose `prompt_tokens_details.cached_tokens`.
- **Why it matters:** Both cache-hit validity (via template re-rendering) and warm-turn latency comparison (via variable `gen_tokens` and `delta_tokens`) can be distorted by engine-specific message serialization and EOS/thinking truncation.
- **Concrete fix:**
  - Keep **real default chat-template rendering** for the cache-hit verification test (Pre-freeze check #1), and explicitly document the exact assistant message reconstruction rule per server (`content` vs `reasoning_content`, keeping `<think>` verbatim vs stripping), checking prefix token equality between Turn 1+reply and Turn 2's rendered prompt.
  - Add a diagnostic field `closed_think` (`"</think>" in raw_reply` or non-empty `content` after reasoning) and `finish_reason` per turn; flag any turn truncated mid-`<think>`.
  - To compare warm-turn **speed** fairly across engines, either inject a single **canonical pre-written assistant reply** (fixed 256-token text from the bf16 model) into Turn 2-5 history across all engines, or report `turn_total_s` normalized to exactly `gen=256` using measured `decode_tps` rather than summing raw variable-length replies.
  - Do not silently fall back past `include_usage` without logging `usage_unavailable: true` in the row record.

### M5. Decision rules, expansion trigger, sample size, and prediction W3 misalign with `b_speed.jsonl`

- **Where:** `PROTOCOL_WARM.md`, Model matrix (lines 51-54), Decision rules #2-#3 (lines 101-106), Predictions W2-W3 (lines 114-119).
- **Problem:**
  1. **Empirical effect sizes leave the #1 flip threshold nearly unreachable, while ignoring mid-pack flips:** Using `b_speed.jsonl` (`mlx-4bit`: 32k prefill 394.8, 1k prefill 428.0, 32k decode 31.50; `gguf-IQ3_XXS`: 32k prefill 363.2, 1k prefill 415.0, 32k decode 31.91), the modeled session totals assuming 1,000-token average deltas and cache hits are:
     - `N=5, gen=256`: `mlx-4bit` 126.0 s vs `gguf-IQ3_XXS` 132.4 s (`+5.07%`)
     - `N=10, gen=256`: `mlx-4bit` 178.3 s vs `gguf-IQ3_XXS` 184.5 s (`+3.49%`)
     - `N=20, gen=256`: `mlx-4bit` 282.9 s vs `gguf-IQ3_XXS` 288.8 s (`+2.09%`)
     - `N=10, gen=1000`: `mlx-4bit` 414.5 s vs `gguf-IQ3_XXS` 417.7 s (`+0.77%`)
     - `N=20, gen=1000`: `mlx-4bit` 755.3 s vs `gguf-IQ3_XXS` 755.1 s (`-0.02%`)
     Unless `mlx-lm` misses the cache or suffers large warm delta overhead, `gguf-IQ3_XXS` cannot beat `mlx-4bit` by `> 5%` on decode alone (its 32k decode edge is only `+1.3%`). Conversely, `exl3-4.00` flips from **5th** cold (`676.5 s`) to **3rd** warm at `N=10, gen=1000` (`1,209 s` vs `nariq-3.0` `1,402 s` and `ik-IQ3_KS` `3,409 s`), yet Rule #2 only defines a flip as a different engine beating #1.
  2. **The expansion rule is practically guaranteed to fire (~10 extra hours):** Because `mlx-4bit` and `gguf-IQ3_XXS` are already 5.5% apart cold and 0% to 3.5% apart warm, any run where both hit the cache triggers "at least two engines show a verified cache hit and ... gap smaller than 20% between any two engines." Based on `b_speed.jsonl`, the 5 primary rows take ~**4.3 hours** (hit case) to **10.8 hours** (miss case), and the 12 expansion rows add ~**9.9 hours** (hit case) to **24.8 hours** (miss case). If the author only intends to expand on a surprise (rather than always running all 17 rows), the rule is miscalibrated.
  3. **Systematic rep-3 drift in `mlx-lm` relative to `n=3` non-overlap:** In `b_speed.jsonl`, `llama.cpp`, `mlxl3`, `nariq`, and `ik` 32k TTFTs varied by `-0.10%` to `+0.47%` between rep 1 and rep 3. In stark contrast, **all four `mlx-*` rows slowed down by `+2.38%` to `+2.74%` on rep 3** (`mlx-2bit`: 75.39 -> 77.19 s; `mlx-3bit`: 75.18 -> 77.11 s; `mlx-4bit`: 75.21 -> 77.08 s; `mlx-8bit`: 75.68 -> 77.75 s), while `pmset -g therm` logged `"Note: No thermal warning level has been recorded"` on every row. With `n=3` reps, a ~2.6% drift inside `mlx-lm` is half the width of the 5% flip threshold, and strict no-overlap of two `n=3` samples has a minimum two-sided Mann-Whitney U p-value of `0.10` (never reaching `0.05`).
  4. **Multiple-endpoint ambiguity:** Rule #2 checks `projected_10t_s` OR `projected_20t_s` (and with both `gen=256` and `gen=1000` reported, up to 4 chances to declare a flip), while Rule #3 checks only `projected_10t_s`.
  5. **Prediction W3 is arithmetically inconsistent with `b_speed.jsonl`:** W3 predicts `MLXL3`'s gap vs `mlx-lm`/`llama.cpp` shrinks to "roughly 1.5x to 2.5x on warm turns (reflecting its 22.7 vs 31.5 to 31.9 tok/s decode)." Decode-only ratio is `31.50 / 22.66 = 1.39x`, **but** on a warm turn with `MLXL3`'s `51.5 tok/s` prefill:
     - `delta=1000, gen=256`: `exl3-4.00` = `30.7 s` vs `mlx-4bit` = `10.5 s` -> **`2.94x`** (outside 1.5x-2.5x)
     - `delta=1500, gen=256`: **`3.48x`**
     - `delta=500, gen=1000`: **`1.64x`**
     - Full 10-turn / 20-turn session (`gen=256`): **`4.94x` / `4.20x`**
     - Full 10-turn / 20-turn session (`gen=1000`): **`2.92x` / `2.44x`**
- **Why it matters:** A decision rule should produce sensible, unambiguous verdicts across plausible outcomes without silently triggering a 10-hour expansion by default or calling a noisy/multiple-tested outcome a flip.
- **Concrete fix:**
  - Pin **one** primary decision metric (e.g., `projected_10t_s` at `gen=256`, or measured `warm_session_5t_s`) and label the others descriptive.
  - Define whether "ranking flip" covers #1 winner only or any pairwise inversion across the 5 engines (reporting full rank order in both cases).
  - Fix the expansion trigger to reflect actual intent: e.g., expand only if a **#1 flip** occurs, or if a non-main engine (`MLXL3`, `nariq`, `ik`) comes within 20% of a main stack, or if `mlx-lm` and `llama.cpp` diverge by `> 15%` (breaking the Test B tie).
  - Investigate the ~2.5% `mlx-lm` rep-3 drift during the pre-freeze smoke test, and consider `n=5` measured sessions on the fast main-stack rows (~20 min extra total for both `mlx-4bit` and `gguf-IQ3_XXS`) so no-overlap has real statistical precision (`p < 0.01`).
  - Clarify W3 to specify turn length (`gen=256` vs `gen=1000`) and distinguish single warm turns from full sessions.

### M6. Incomplete harness alignment, blind thermal logging, missing data schema, and unwritten verdict code

- **Where:** `PROTOCOL_WARM.md`, Hardware/engines (lines 28-40), Metrics (lines 79-92), Pre-freeze checks (lines 123-130).
- **Problem:**
  1. **Blind thermal logging:** `speed_b.py:162-171` tries `sudo -n powermetrics` and falls back to `pmset -g therm`. In `b_speed.jsonl`, **every single row (17/17)** recorded identical text: `"Note: No thermal warning level has been recorded"`. It missed whatever caused the consistent `+2.4%` to `+2.7%` rep-3 slowdown on `mlx-lm`.
  2. **Unpinned server flags vs `speed_b.py` / `task_gate.py`:** `PROTOCOL_WARM.md` omits `LLAMA_FIT_ARGS=""` for `ik_llama.cpp` (required per `speed_b.py:86`), omits `GATE_BODY={}` (merged via `task_gate.py:92`), and notes `CTX=40960` without noting `task_gate.py:42-43` passes no context-length flag to `mlx-lm`. It also leaves cache-size flags (`--prompt-cache-size`, `--prompt-cache-bytes`, `--cache-ram`) unpinned as "defaults" without writing down the exact numeric limits observed.
  3. **Missing `b_warm_speed.jsonl` schema and failure policy:** No schema is given for per-turn records (`session_id`, `rep_idx`, `is_warmup`, `turn_idx`, `finish_reason`, `closed_think`, `cached_tokens`, `usage_available`, `rendered_prefix_sha`, `delta_tokens_expected`, `offloaded_layers`, `pid_tree_pids`, `per_session_peak_gib`, `error`). No rule says how timeouts, HTTP 500s, OOMs, or crashed servers are handled or retried during a 4.3-10.8 hour run (especially `exl3-4.00`, ~24 min/session hit or ~66 min/session miss).
  4. **Silent length truncation risk:** `speed_b.py:157` slices `words[:int(tokens * 0.75)]` with no check that `wiki.test.raw` is long enough; in `b_speed.jsonl`, target `32000` actually yielded `29,692` tokens (`0.93x`). Turn 1 (~30k) + Turns 2-5 (~4k) + Turn 6 (~35k) needs ~69,000 non-overlapping tokens (~52,000+ words) from `wiki.test.raw` (unverified here since the file is not in this checkout).
  5. **No code yet:** `study/speed_b_warm.py` and the analysis/verdict script do not exist yet, so the decision-study requirement ("is the code that computes the verdict the code the protocol describes?") cannot be verified before freezing.
- **Why it matters:** Leaves reproducibility gaps, allows silent data loss (`usage_unavailable`, truncated `wiki.test.raw`, non-Metal `ik` offload), and lets subtle harness choices happen after the protocol is "frozen."
- **Concrete fix:**
  - Copy the exact server command lines from `speed_b.py` / `task_gate.py` (including `LLAMA_FIT_ARGS=""` for `ik`, `GATE_BODY={}`, explicit `offloaded_layers == "66/66"` check for `ik`, and exact pinned cache-limit flags/values).
  - Configure passwordless `powermetrics` (thermal/GPU/power) or explicitly document that `pmset -g therm` is a coarse warning-only check that cannot detect mild clock/power throttling.
  - Define the complete `b_warm_speed.jsonl` schema, verify `eval/wiki.test.raw` token length (assert non-overlap across Turns 1-6), specify a crash/timeout/retry policy (record failed sessions explicitly, never silently drop), and commit `study/speed_b_warm.py` + `study/warm_analyze.py` with a synthetic unit test covering the verdict/projection formulas before freezing.

---

## 4. Minor concerns

1. **Row-matching inconsistency (`exl3-4.00` vs `exl3-3.00`):** `exl3-4.00` (`text_gib=14.646`, `embed_gib=2.368`, total `17.014 GiB`) has no Test A KL row in `test_a_quality_points.csv` and happens to be the **fastest** `exl3` row in Test B (`676.5 s` vs `712.0 s` for `exl3-3.00`). Meanwhile `exl3-3.00` (`text_gib=11.814`, `wiki KL=0.0689`) is closer to `gguf-IQ3_XXS` (`0.0875`) and `ik-IQ3_KS` (`0.0885`). State explicitly why `exl3-4.00` is picked over quality-matched `exl3-3.00` (and see Section 6).
2. **`0.75 words/token` heuristic:** In `b_speed.jsonl`, `speed_b.py`'s `prompt_text` produced `29,692` tokens for target `32,000` (`7,006` for `8,000`). Use actual tokenizer counts (or log exact `prompt_tokens` and `delta_tokens`) when targeting 30k / 500 / 1,500 / 35k.
3. **Cooldown mismatch:** `PROTOCOL_WARM.md` specifies `30 s` cooldown (matching Test B's M3 Ultra run) rather than `speed_b.py`'s default `90 s`. That is probably fine on a Mac Studio, but log wall-clock start/end timestamps and consider noting the `mlx-lm` rep-3 drift before shortening cooldowns.
4. **Execution order not fixed:** Pin the row execution order (and note whether rows run sequentially without reboot) so warm-up ambient effects are auditable.
5. **Memory sampler validation scope:** Pre-freeze check #3 checks `MLXL3` (`> 10 GiB`), which is good; also run the recursive process-tree sampler on all 5 engines to verify `mlx-lm` spawns no helper children and document whether `llama.cpp`'s `--cache-ram 8192` shows up in `phys_footprint`. Note `mlx-lm`'s `loaded_gib` is lazy (`2.32 GiB` vs `40.51 GiB` peak in `b_speed.jsonl`).
6. **Novelty, data deposit, and security (Science criteria):** The study is clearly novel relative to Test B (answering a concrete reader question about hybrid DeltaNet prefix caching on Apple Silicon). To support verification and reuse, deposit `speed_b_warm.py`, `warm_analyze.py`, `b_warm_speed.jsonl`, and server logs (with home paths stripped as in `evallib.py:237`). There are no public health, safety, or security risks from releasing these local inference benchmarks on public WikiText-2 text.
7. **Walk-through of plausible outcomes (decision study check):**
   - *All 5 engines hit cache cleanly:* `mlx-4bit` and `gguf-IQ3_XXS` stay tied inside 5%; `exl3-4.00` narrows to ~2.9x per warm turn (`gen=256`) and flips past `nariq-3.0` only on long-reply sessions; expansion rule fires unnecessarily (~10 extra hrs).
   - *`mlx-lm` misses cache due to `<think>` template bug, `llama.cpp` hits:* Under Rule #4 it is recorded as a miss (good!), **and** Rule #2 declares `llama.cpp` the ranking-flip winner by ~5x on 10t/20t sessions. That is a sensible finding *only if* Pre-freeze check #1 + the diagnostic raw run cleanly distinguish a chat-template bug from a broken DeltaNet cache.
   - *`llama.cpp` rolls back 8,192 tokens on Turn 4:* Current `<= 0.25x` rule **wrongly** crowns it a "verified cache hit" (fixed by M2).

---

## 5. Additional data or checks needed (before freezing)

1. **Check `eval/wiki.test.raw` length** on the Mac Studio: confirm non-overlapping token count covers Turn 1 (~30k) + Turns 2-5 (~4k) + Turn 6 (~35k) = ~69k tokens (~52k+ words).
2. **Diagnose the `mlx-lm` rep-3 `+2.4%` to `+2.7%` 32k TTFT slowdown** seen across all 4 `mlx-*` rows in `b_speed.jsonl` (test 5 consecutive 32k runs on `mlx-4bit` with `LRUPromptCache` enabled vs cleared, and check whether it plateaus or grows).
3. **Inspect exact rendered 2-turn prompts** (with `<think>` / `reasoning_content` both present and truncated at 256 tokens) across all 5 servers, and record each server's exact `prompt_tokens_details.cached_tokens` JSON field (or absence) and numeric cache eviction limit.
4. **Verify `exl3-4.00` Test A quality** (or state it is unmeasured) and verify `MLXL3` recursive PID-tree `peak_gib` and `loaded_gib` on `exl3-4.00` at `CTX=40960`.
5. **Run a synthetic dry-run of `warm_analyze.py`** on fake `b_warm_speed.jsonl` cases (clean hit, 8,192-token checkpoint fallback, full miss, `mlx-lm` miss vs `llama.cpp` hit, mid-pack `exl3` flip) to verify the verdict logic matches every written rule.
6. **Confirm server logs show `66/66` layers offloaded to GPU** for `ik-IQ3_KS` (and log `offloaded_layers` in `b_warm_speed.jsonl`).

---

## 6. Conflicts of interest or bias risks

The protocol transparently declares that the author contributes to `MLXL3` and resolves ties and inconclusive results against `MLXL3`. Two subtle bias risks remain in the design:

1. **Row selection favors `MLXL3`'s fastest row without matched KL:** Choosing `exl3-4.00` ("same nominal tier as `mlx-4bit`") departs from `PROTOCOL.md`'s quality-matching rule (`gguf-IQ3_XXS` and `ik-IQ3_KS` were picked near `wiki KL ~0.088`). In `b_speed.jsonl`, `exl3-4.00` is the **fastest** `exl3` row (`676.5 s` vs `712.0 s` for `exl3-3.00`, which actually has `wiki KL 0.0689`, closer to `mlx-4bit`'s `0.0633`). Also, `exl3-4.00` carries `2.368 GiB` embeddings vs `0.592 GiB` for `mlx-4bit` (total `17.014 GiB` vs `14.685 GiB`). Even though `MLXL3` will still trail `mlx-lm` and `llama.cpp` by a wide margin, picking `exl3-3.00` or disclosing this mismatch keeps the comparison strictly symmetric.
2. **Threshold/W3 framing:** Because `0.25x` is very loose, an `MLXL3` implementation that only partially reuses prefixes (or falls back across checkpoints) could still earn a "verified cache hit" badge; the same risk applies equally to `llama.cpp`'s 8,192-token checkpoint step, so tightening M2 protects impartiality in both directions.
3. **Rule #4 asymmetry is well handled:** Refusing to silently patch a broken chat template before recording the miss protects against post-hoc tuning on `MLXL3` (or any engine). Keep the same strict rule if `mlx-lm` or `llama.cpp` misses on Turn 2.

---

## 7. What is done well

- Directly and honestly addresses a real reader follow-up to Test B without altering `PROTOCOL.md` or the published Test B results.
- Reuses pinned engine commits and Test B server flags so Turn 1 lines up directly with the cold M3 Ultra benchmark.
- Catches and fixes the real `speed_b.py` descendant-PID memory-sampling bug that gave `0.00 / 0.01 GiB` for `MLXL3`.
- Includes an end-of-session cold control (Turn 6 at ~35k), explicit conflict-of-interest disclosure, pre-registered predictions (including the chat-template `<think>` risk W5), a deviations log, and a no-silent-patching failure rule (Rule #4).
- Pre-freeze check #1 correctly flags `<think>` / `reasoning_content` prefix equality before committing to the full multi-hour run.
