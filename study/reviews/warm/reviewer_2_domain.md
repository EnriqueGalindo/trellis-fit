# Independent Protocol Review: Reviewer 2 (Domain, Fairness, Novelty, and Decision Logic)

**Target:** `study/PROTOCOL_WARM.md` (draft, pre-freeze)
**Supporting files reviewed:** `study/PROTOCOL.md`, `study/speed_b.py`, `study/results/test_b_m3ultra.md`, `study/results/b_speed.jsonl`, `study/results/test_a_quality.md`, `study/results/test_a_quality_points.csv`, `study/a_manifest.json`, `eval/task_gate.py`, `eval/evallib.py` (lines 171-190).
**Reviewer note on verification:** The Mac Studio (`~/trellis-fit-study/`) and private/unindexed source code for `MLXL3`'s `PromptCache::Qwen`, `nari-llama.cpp` `2644f7de`, and `Qwen3.8-27B`'s `config.json` were not inspected directly. Claims about upstream `llama.cpp`, `mlx-lm`, `ik_llama.cpp`, and hybrid linear-attention prefix caching rely on public repositories and literature; items inferred from the closely related `Qwen3.5-27B` architecture (48 Gated DeltaNet + 16 full-attention layers) are marked as unverified for `Qwen3.8-27B`.

---

## 1. Summary

`PROTOCOL_WARM.md` proposes a pre-registered follow-up to the published M3 Ultra Test B benchmark (`study/results/test_b_m3ultra.md`) to test whether five staged Apple Silicon LLM engines achieve prefix-cache hits on `Qwen3.8-27B` (a hybrid 48 Gated DeltaNet / 16 full-attention model) and whether the engine ranking shifts across 5-, 10-, and 20-turn sessions. The question directly addresses a genuine limitation of cold-prefill benchmarks for agentic workloads and is well worth running. However, the current design cannot cleanly distinguish live-slot continuation from true hybrid recurrent-state checkpointing, lacks any semantic correctness check to catch silent Gated DeltaNet state corruption, truncates default thinking replies at 256 tokens (confounding chat-template cache busting and projections past `CTX=40960`), and compares engines under unmatched cache-RAM caps and non-quality-matched models using an internally contradictory tie-break rule. Several predictions (W3, W4) also disagree with straightforward projections from the existing `b_speed.jsonl` data, and the expansion rule is virtually guaranteed to trigger 10 to 25 hours of unnecessary extra runs.

## 2. Overall Recommendation

**Major revisions.**

The research question is practically important and the protocol inherits strong scientific habits from `PROTOCOL.md` (pre-registration, pinned commits, explicit conflict-of-interest disclosure, fixing the `MLXL3` wrapper-PID memory bug, and refusing to silently patch broken chat templates). Nevertheless, running `PROTOCOL_WARM.md` as drafted risks producing ambiguous or misleading verdicts on both core questions: a fast cache hit could mask live-slot-only reuse or corrupted recurrent state, a working coarse checkpoint in `llama.cpp` could fail the `0.25x` threshold, `mlx-lm`'s unbounded default `LRUPromptCache` could artificially hand tie-breaks to `llama.cpp`, and Turn 1's 256-token truncation inside `<think>` blocks breaks realism and reproducibility. Revising the session design, correctness controls, cache-memory parity, primary matrix matching, and decision rule before freezing will turn this into a crisp, defensible study while likely cutting total Mac Studio runtime substantially.

---

## 3. Major Concerns

### M1. Append-only linear turns cannot distinguish live-slot reuse from hybrid recurrent-state checkpointing, and there is no semantic correctness control

- **Where:** `PROTOCOL_WARM.md`, "Session design" (Turns 1-5, "optional Turn 7 branching check"), "Decision rules and thresholds" (Rule 1).
- **Problem:** Two distinct domain gaps undermine Question 1 ("Do engines actually achieve prefix-cache hits on `Qwen3.8-27B`?"):
  1. **Live slot vs. checkpoint restore:** Turns 1 through 5 strictly append to one linear conversation. On a single-slot server (`-np 1`), `llama.cpp`, `nari-llama.cpp`, and `ik_llama.cpp` can satisfy Turn 2 simply by continuing from the active slot's in-memory KV + Gated DeltaNet state, never invoking `--ctx-checkpoints` rollback/restore at all (unless the chat template mutates the prefix). By contrast, real coding/tool agents frequently retry, edit, branch, fork sub-tasks, or share a system prompt across sessions. Meanwhile, `mlx-lm`'s `ArraysCache` (used for linear/recurrent layers in hybrid models) cannot be trimmed along the sequence axis (`can_trim_prompt_cache` checks whether all cache layers support `.trim()`; see `ml-explore/mlx-lm` `mlx_lm/models/cache.py` and downstream reports on Qwen3.5 hybrid caching). That means `mlx-lm` may hit on exact append matches yet suffer a **100% cache miss** if even a single trailing token (whitespace, EOS, `<|im_end|>`, or `<think>`) diverges.
  2. **Speed without correctness:** Rule 1 verifies only TTFT ratios. In hybrid Gated DeltaNet / SSM architectures, stale convolution states, improperly restored recurrent matrices $S$, or cross-request state leaks are documented, silent failure modes (for example, `ggml-org/llama.cpp` issues `#22384` and `#29092`, and `ikawrakow/ik_llama.cpp` issue `#1762`). A server that returns a corrupted or zeroed recurrent state with a 60x TTFT drop would pass Rule 1 as a "verified cache hit."
- **Why it matters:** Without a branching/restore check and an outcome-neutral correctness check (Registered Reports Stage 1 criterion 5), the protocol cannot verify that hybrid prefix caching *worked* rather than merely avoided re-prefilling on an append-only slot or served corrupt state.
- **Concrete fix:**
  1. Make the **Turn 7 branching check mandatory** (send a different Turn 2 user message that diverges after Turn 1's user prompt or Turn 1's assistant reply), and add a **Turn 8 shared-prefix / new-session check** (same system prompt + 30k doc, fresh user question after Turn 6 cold eviction test).
  2. Add a **correctness manipulation check**: embed planted 6-digit codes (reusing `eval/task_gate.py`'s `needles` pattern) in Turn 1's document and query them in Turn 2, Turn 4, and the branched turn; and on at least 1 rep, compare Turn 2's greedy output tokens against a cold single-request call with the identical multi-turn `messages` payload. Flag any mismatch as "cache hit with state/output divergence" rather than a clean hit.
  3. Record and classify the hit mechanism per engine (live-slot continuation, exact-match cache hit, checkpoint-aligned replay, or trimmed prefix).

### M2. `max_tokens=256` with default thinking enabled truncates Turn 1 mid-`<think>` block, and `projected_20t_s` extrapolates past `CTX=40960`

- **Where:** `PROTOCOL_WARM.md`, "Session design" (`max_tokens=256`, `temperature=0`, `CTX=40960`), "Metrics and definitions" (`projected_10t_s`, `projected_20t_s`).
- **Problem:**
  1. **Mid-reasoning truncation:** In `PROTOCOL.md`, `Qwen3.8-27B`'s default chat template leaves thinking enabled, and Test A's task tests required a `12,288`-token reply limit because of reasoning traces. At `max_tokens=256`, Turn 1 will almost certainly terminate at `finish_reason="length"` inside `<think>...` with empty visible `content=""` and truncated `reasoning_content`. OpenAI-compatible servers and clients re-serialize truncated thinking inconsistently (some drop `reasoning_content` and emit empty `<think></think>`, a known Qwen3.5 prefix-cache invalidator; see `ggml-org/llama.cpp` chat-template discussions). Worse, a truncated Turn 1 never tests the realistic agent case where a *completed* `<think>...</think>` block from Turn 1 is either preserved or stripped on Turn 2, and feeding an unclosed/empty assistant turn back can trigger premature EOS or looping on later turns (note that even in cold Test B, `mlx-2bit` stopped early at `217` and `249` tokens instead of `256` in `b_speed.jsonl`).
  2. **Extrapolation past configured context:** Even using the protocol's stated turn sizes (~1,000-token average user/tool delta per warm turn):
     - At `gen=256`, a 20-turn session reaches `30,000 + 19 * (1,000 + 256) = 53,864` tokens.
     - At `gen=1,000`, a 20-turn session reaches `30,000 + 19 * (1,000 + 1,000) = 68,000` tokens.
     - Even a 10-turn session at `gen=1,000` reaches `30,000 + 9 * 2,000 = 48,000` tokens.
     All three **exceed `CTX=40960`**. The protocol linearly multiplies constant 32k-ish warm turn times without accounting for growing full-attention KV cost, checkpoint eviction, or exceeding the server's context window.
- **Why it matters:** A study specifically motivated by Qwen3.8-27B agent sessions should not produce unclosed `<think>` turns that break templates artificially, nor publish 10- and 20-turn projections for contexts that cannot fit inside the benchmarked `CTX`.
- **Concrete fix:**
  1. Explicitly pin **thinking-off** (e.g., `enable_thinking: false` / template arg) for the clean baseline multi-turn run so 256-token replies complete normally, **plus** run a targeted **thinking-on sensitivity check** (on `mlx-4bit` and `gguf-IQ3_XXS`, with `max_tokens >= 1024` or a deterministic pre-recorded completed `<think>...</think>` assistant message) to isolate real `<think>`-stripping cache-bust behavior.
  2. Raise `CTX` to `65536` or `81920` (on a 256 GB M3 Ultra, Qwen3.5-27B's 16 full-attention layers at FP16 KV cost only ~2.50 GiB at 40,960 tokens, or ~5.00 GiB at 81,920 tokens, per `config.json` `num_key_value_heads=4, head_dim=256`; unverified for `Qwen3.8-27B`), **or** explicitly cap projections at context-fitting session lengths and label 10t/20t `gen=1000` figures as "constant-35k-context extrapolation."
  3. Log `finish_reason` and separate `content_tokens` vs. `reasoning_tokens` for every turn.

### M3. The `<= 0.25x` TTFT hit threshold straddles `llama.cpp`'s default checkpoint spacing and ignores `cached_tokens` / `timings.cache_n`

- **Where:** `PROTOCOL_WARM.md`, "Metrics and definitions" (`delta_prefill_tps`), "Decision rules and thresholds" (Rule 1).
- **Problem:** Computing expected TTFT ratios directly from `b_speed.jsonl` (`30k` cold at `32k` prefill rate, `500`-token delta at `1k` prefill rate):
  - Under a **true tail hit** (0-token replay + 500 new tokens), `turn2_ttft_s / turn1_ttft_s` is **~0.015x** for `mlx-4bit` (1.2 s vs. 76.0 s), **~0.015x** for `gguf-IQ3_XXS` (1.2 s vs. 82.6 s), **~0.016x** for `exl3-4.00` (9.7 s vs. 592.9 s), **~0.016x** for `nariq-3.0` (5.4 s vs. 335.2 s), and **~0.010x** for `ik-IQ3_KS` (2.8 s vs. 281.4 s).
  - Under a **coarse checkpoint hit** with `llama.cpp`'s default `--checkpoint-min-step 8192` (e.g., if a checkpoint sits at 24,576 tokens for a ~30,000-token Turn 1, forcing ~5,924 to ~8,692 tokens of replay on Turn 2), the TTFT ratio jumps to **0.197x to 0.290x**, landing *right on top of* the `0.25x` cutoff!
  - Rule 1 ignores server-reported cache counters (`usage.prompt_tokens_details.cached_tokens`, `llama.cpp` `timings.cache_n`), even though pre-freeze check 2 inspects them. Also, `delta_prefill_tps = new_tokens / ttft_s` conflates partial-cache replay overhead with actual prefill kernel speed.
- **Why it matters:** A `0.25x` cutoff classifies an engine that re-prefills **7,000 tokens** (wasting ~18 s on `gguf-IQ3_XXS`, ~138 s on `exl3-4.00`) as the exact same "verified cache hit" as a true 500-token delta hit (~1.2 s), while pushing an 8,192-token checkpoint step into "partial reuse."
- **Concrete fix:** Replace the binary `<= 0.25x` rule with a three-tier classification using both ratios and reported cached-token counts (when exposed):
  - **Full/tail hit:** `<= 0.05x` on ~500-token delta (or `cached_tokens >= 0.95 * prior_prompt_plus_reply_tokens`).
  - **Coarse-checkpoint / partial reuse:** `0.05x` to `0.50x`, reporting exact `replayed_tokens = prompt_tokens - cached_tokens - new_tokens`.
  - **Cache miss:** `> 0.50x`.
  Report `evaluated_prefill_tps = (prompt_tokens - cached_tokens) / ttft_s` alongside `delta_prefill_tps`.

### M4. Unmatched cache-memory limits bias `peak_gib`, which breaks ties against `mlx-lm`

- **Where:** `PROTOCOL_WARM.md`, "Hardware and pinned engines", "Session design" (memory sampling fix), "Decision rules and thresholds" (Rule 3).
- **Problem:** The engines run with drastically different default prompt-cache budgets:
  - `mlx-lm`: default `--prompt-cache-size 10` and **no `--prompt-cache-bytes` cap** (unbounded byte budget).
  - `llama.cpp`: default `--cache-ram 8192` (8 GiB cap for prompt/checkpoint state in host RAM).
  - `MLXL3`: `MLXL3_ALLOCATOR_CACHE_MIB=512` (allocator cache cap, not prompt-cache cap; prompt-cache byte cap unverified).
  This asymmetry already shows up starkly in cold Test B (`b_speed.jsonl`): subtracting `loaded_gib` (or model file size for lazy-loaded `mlx-lm`) from `peak_gib`, `llama.cpp` adds a constant **+13.23 to +13.25 GiB** across all four GGUF rows (`IQ2_XXS`, `IQ3_XXS`, `Q4_K_M`, `Q8_0`), whereas `mlx-lm` peaks **+25.2 to +25.8 GiB** above model weights (`40.51 GiB` for `mlx-4bit` at ~14.7 GiB weights; `34.24 GiB` for `mlx-2bit` at ~8.4 GiB weights). In `PROTOCOL_WARM.md`, running 1 warmup + 3 measured sessions with fresh Turn 1 and Turn 6 nonces generates **8 unique 30k-35k prompts**. At ~1.8-2.1 GiB FP16 KV (16 full-attention layers) + ~150 MiB FP32 Gated DeltaNet state per 30k-35k entry (inferred from `Qwen3.5-27B` dimensions; unverified for `Qwen3.8-27B`), retaining 8-10 dead entries in `mlx-lm`'s `LRUPromptCache` adds **~16-20 GiB of stale caches** unrelated to serving a single active session.
  Separately, summing `ri_lifetime_max_phys_footprint` across parent and child PIDs yields an **upper bound** if two processes peak at different instants, not the true concurrent peak.
- **Why it matters:** Rule 3 uses "RAM headroom" as a tie-breaker between engines that are already predicted to finish within ~2-5% of each other. Comparing unbounded multi-session cache retention in `mlx-lm` against an 8 GiB capped `llama.cpp` systematically penalizes `mlx-lm` on memory.
- **Concrete fix:**
  1. Report **both** default-flag memory and a **cache-cap-matched** measurement (e.g., passing `--prompt-cache-bytes 8589934592` to `mlx-lm` to match `llama.cpp`'s `--cache-ram 8192`, and clearing cache or restarting the server between the 3 measured sessions).
  2. In `speed_b_warm.py`, sum **instantaneous** `ri_phys_footprint` across the full process tree at each 0.5 s tick and take the max of that sum (noting that `proc_pid_rusage` requires same-UID processes and can miss short-lived workers exiting between polls). Label `mlx-lm` `loaded_gib` as pre-warmup (lazy) or measure it after warmup Turn 1.

### M5. Non-quality-matched primary matrix, contradictory decision rules, and an expansion trigger guaranteed to waste 10-25 hours

- **Where:** `PROTOCOL_WARM.md`, "Model matrix", "Expansion rule", "Decision rules and thresholds" (Rules 2-3).
- **Problem:** Three intertwined design issues affect fairness and decision validity:
  1. **Model selection mismatch:** The primary 5 rows do not match either quality (KL) or total loaded size:
     - `mlx-4bit`: 14.09 GiB text + 0.59 GiB embed = **14.69 GiB**, Test A wiki KL `0.0633`, chat KL `0.0412`
     - `gguf-IQ3_XXS`: 11.24 GiB text + 0.67 GiB embed = **11.91 GiB**, wiki KL `0.0875`, chat KL `0.0611`
     - `exl3-4.00`: 14.65 GiB text + 2.37 GiB embed = **17.01 GiB**, **not measured in Test A** (no KL!)
     - `ik-IQ3_KS`: 10.35 GiB text (embed size not listed in `a_manifest.json` summary), wiki KL `0.0885`, chat KL `0.0625`
     - `nariq-3.0`: 9.42 GiB text + 0.30 GiB embed = **9.71 GiB**, wiki KL `0.1118`, chat KL `0.0381`
     Notice that `exl3-4.00` was chosen over `exl3-3.00` (11.81 GiB text, wiki KL `0.0689`, chat KL `0.0458`, which matches `mlx-4bit` closely and obeys `PROTOCOL.md`'s quality-matching rule). It also happens to be the **fastest** `exl3-*` row in Test B (`676.5 s` vs. `exl3-3.00`'s `712.0 s`, +5% faster), while being the largest in total bytes (`17.01 GiB`). Meanwhile, `gguf-Q4_K_M` (the nominal 4-bit peer to `mlx-4bit`, `16.01 GiB` text) and `gsq-IQ3_S` (mainline `llama.cpp`'s strongest ~3-bit quant) are omitted from the primary matrix.
  2. **Contradictory Rule 2 vs. Rule 3 and unranked projection metrics:** Rule 2 ("ranking flip") checks **both** `projected_10t_s` and `projected_20t_s` with a `> 5%` no-overlap bar, while Rule 3 ("practical tie") checks **only** `projected_10t_s` with a `15%` margin. Neither states whether `gen=256` or `gen=1,000` is the deciding metric. Look at what Test B data project for `mlx-4bit` vs. `gguf-IQ3_XXS`:
     - `gen=256`: 5t = `125.2 s` vs. `131.5 s` (`mlx` +4.8%); 10t = `177.5 s` vs. `183.7 s` (`mlx` +3.4%); 20t = `282.1 s` vs. `288.0 s` (`mlx` +2.1%).
     - `gen=1,000`: 5t = `243.3 s` vs. `248.1 s` (`mlx` +1.9%); 10t = `413.7 s` vs. `416.8 s` (`mlx` +0.7%); 20t = `754.5 s` vs. `754.3 s` (dead heat!).
     If a minor decode variance puts `gguf-IQ3_XXS` 6% ahead at 20t, Rule 2 calls it a "ranking flip" while Rule 3 simultaneously calls the pair "tied"! Worse, Rule 3 states *"RAM headroom and editability break the tie"* **without specifying priority order**: if `llama.cpp` wins RAM headroom and `mlx-lm` wins editability, the rule gives no unique answer.
  3. **Runaway expansion trigger:** Expanding to all 12 remaining rows *"if at least two engines show a verified cache hit and the primary matrix reveals a ranking flip or gap smaller than 20% between any two engines across a 10-turn or 20-turn session"* is **almost guaranteed to fire**, solely because `mlx-4bit` and `gguf-IQ3_XXS` are already ~5.5% apart cold and ~0-4% apart warm. Using `b_speed.jsonl` rates for 1 warmup + 3 measured 6-turn sessions per row (at `gen=256`):
     - Primary 5 rows: **~4.4 hours** (all cache hits) to **~10.9 hours** (all misses), dominated by `exl3-4.00` (96 to 264 min), `ik-IQ3_KS` (74 to 155 min), and `nariq-3.0` (62 to 157 min); `mlx-4bit` + `gguf-IQ3_XXS` take only ~32 min combined if warm.
     - Remaining 12 expansion rows: **~10.0 hours** (all hits) to **~24.9 hours** (all misses), mostly re-measuring slow `exl3` and `ik` variants that cannot alter the ranking.
- **Why it matters:** Unranked metrics, conflicting thresholds, an unordered tie-break, and an `exl3-4.00` row without KL data create researcher degrees of freedom, and the expansion rule wastes an entire day of Mac Studio time for minimal marginal information.
- **Concrete fix:**
  1. Match the primary matrix to Test A quality (use `exl3-3.00` alongside or in place of `exl3-4.00`, and include `gguf-Q4_K_M` and `gsq-IQ3_S`, each ~16 min warm).
  2. Pick **one** primary deciding metric (recommend `projected_10t_s` at `gen=1,000`, matching Test B's agent-shaped 1,000-token reply; report `gen=256`, 5t, and 20t as secondary).
  3. Align Rule 2 and Rule 3 (a decisive ranking flip requires exceeding the 15% tie margin; otherwise report "nominal leader swapped inside the 15% tie band"), and explicitly order the tie-break (`PROTOCOL.md` Step 4: editability without rebuild wins, unless RAM headroom is elevated above editability in this follow-up, in which case state why upfront).
  4. Scope the expansion rule to trigger only if a **non-main-stack engine** (`MLXL3`, `ik_llama.cpp`, `nari-llama.cpp`) flips rank or comes within 20% of another engine, or limit expansion to the fast `mlx-lm` / `llama.cpp` rows.

### M6. Predictions W3 and W4 miss quantitative details from `b_speed.jsonl`, and engine notes omit important flags/regressions

- **Where:** `PROTOCOL_WARM.md`, "Hardware and pinned engines" table, "Predictions" (W3, W4).
- **Problem:**
  1. **W3 understates `exl3-4.00`'s warm-turn gap at `gen=256`:** W3 predicts `MLXL3`'s gap shrinks to "roughly 1.5x to 2.5x on warm turns (reflecting its 22.7 vs 31.5 to 31.9 tok/s decode)." Using `b_speed.jsonl` (`51.5 tok/s` prefill at 1k, `22.66 tok/s` decode at 32k), `exl3-4.00`'s **delta prefill** dominates at `gen=256`:
     - Turn 2/4 (500-token delta + 256 gen): `21.0 s` vs. `9.3 s` (`mlx-4bit`) / `9.2 s` (`gguf-IQ3_XXS`) = **2.26x-2.28x**.
     - Turn 3/5 (1,500-token delta + 256 gen): `40.4 s` vs. `11.6 s` = **3.48x**.
     - Average warm turn (1,000-token delta + 256 gen): `30.7 s` vs. `10.5 s` = **2.94x** (outside 1.5x-2.5x!).
     - Only at projected `gen=1,000` (1,000-token delta + 1,000 gen) does it land at **1.86x-1.88x** (`63.5 s` vs. `34.1 s` / `33.7 s`). Across a full 20-turn session, Turn 1's ~593 s cold prefill keeps `exl3-4.00` at **4.2x** (`gen=256`) or **2.4x** (`gen=1,000`).
  2. **W4 overlooks the `nariq-3.0` vs. `exl3-4.00` crossover:** At `gen=256`, `nariq-3.0` (`499 s` 5t / `678 s` 10t / `1,035 s` 20t) actually **beats `exl3-4.00`** (`721 s` / `874 s` / `1,181 s`) across every session length, because `nariq-3.0`'s prefill (`91.9 tok/s`) is 1.8x faster than `exl3-4.00` (`51.5 tok/s`). It loses to `exl3-4.00` only when projected to `gen=1,000` (`1,399 s` vs. `1,203 s` at 10t).
  3. **Omitted engine-table checks:** `nari-llama.cpp`'s row omits its `--cache-ram` default (likely inherited as `8192` MiB from `llama.cpp` `b12431`, but unverified). `ik_llama.cpp` `9513b3d4` suffered a ~10x Metal decode collapse in Test B (`3.25 tok/s` on `ik-IQ3_KS` even with `66/66` layers offloaded), and `PROTOCOL_WARM.md` drops `speed_b.py`'s requirement to record `offloaded_layers` for `ik`.
- **Why it matters:** Pre-registered predictions should match arithmetic from the author's own published cold data so a reader does not mistake a `gen=256` delta-prefill bottleneck for a failed prediction or surprise. Missing `offloaded_layers` on `ik` risks silently mixing CPU fallback runs into Metal comparisons.
- **Concrete fix:** Tighten W3 to specify delta-length and reply-length dependence (`~2.3x` at 500/256, `~3.5x` at 1,500/256, `~1.9x` at 1,000/1,000), note the `nariq-3.0` vs. `exl3-4.00` crossover in W4, verify `nari-llama.cpp`'s `--cache-ram` flag in pre-freeze check 2, and keep `offloaded_layers` logging for `ik_llama.cpp`.

---

## 4. Minor Concerns

1. **`cold_session_5t_s` formula underspecified:** State explicitly whether the 4 modeled cold turns interpolate prefill rate linearly between Turn 1 (`30k`) and Turn 6 (`35k`) at the actual Turn 2-5 context lengths (~30.75k, 32.5k, 33.25k, 35k) and whether they use the same `gen_tokens`.
2. **Server persistence across reps:** `PROTOCOL_WARM.md` does not state whether the server stays alive across the 1 warmup + 3 measured sessions or restarts between them, nor explicitly guarantee a **fresh Turn 1 nonce per session** (if reused, reps 2-3 would hit rep 1's Turn 1 cache!). Specify both.
3. **Token-ID prefix check in Pre-freeze Check 1:** Comparing rendered Jinja *strings* is not enough; verify **token-ID array** prefix equality around `<|im_end|>\n<|im_start|>` and whitespace boundaries, because BPE merges across turn boundaries can break KV/state matching even when text looks identical.
4. **Coarse thermal monitoring:** `speed_b.py`'s `pmset -g therm` only printed `"Note: No thermal warning level has been recorded"` in Test B. Because `exl3-4.00` runs continuously for 1.6-4.4 hours per row, log thermal status after *each session* (not only start/end of row) and note that `pmset` cannot detect mild sustained-load clock throttling without `sudo -n powermetrics`.
5. **Process-tree memory edge cases:** `evallib.py`'s `footprint()` (`proc_pid_rusage` v4) is the right macOS API, but confirm `MLXL3`'s worker runs under the same UID and persists across polls; also handle `None`/missing `stream_options` cleanly in `mlx-lm` if `cached_tokens` is omitted in streaming mode.
6. **Baseline / wording clarity on `mlx-dwq-3`:** Note briefly that `mlx-dwq-3` (1 of 18 `B_ROWS` omitted from Test B) remains absent from the staged models, and clarify that `MLXL3` runs its portable pre-M5 path on the M3 Ultra (as documented in `PROTOCOL.md`), so warm-turn results do not generalize to M5 hardware.
7. **Security:** No public health, safety, or security risk arises from publishing this protocol or its results (all prompts are seeded WikiText-2 text against local open-weights models). Before publishing raw diagnostic logs from failed runs, scrub local hostnames/usernames if desired.
8. **Data deposit & supplementary materials:** Commit `study/speed_b_warm.py`, dumped chat-template Jinja snapshots per engine, `study/results/b_warm_speed.jsonl` (with `cached_tokens`, `timings.cache_n`, `finish_reason`, `content_tokens`, `reasoning_tokens`, `offloaded_layers`, exact `prompt_tokens`, and hash/excerpt of Turn 1 and Turn 2 assistant outputs), and separate diagnostic logs for any post-miss reruns. Include the exact `RNG` seed and `eval/wiki.test.raw` SHA-256.

---

## 5. Novelty

**What is already known (with sources):**
- **Hybrid linear/full-attention prefix-caching mechanics:** Full-attention KV caches are token-addressable and easily sliced/trimmed, whereas Gated DeltaNet / SSM recurrent states update sequentially in place and cannot be rolled back to arbitrary positions without checkpoints. Recent systems literature addresses this directly: `SuffixReplay` (arXiv:2609.33477) and `Tail-Replay` (arXiv:2608.30310) reconstruct recurrent state by replaying a short recent suffix; `PrefixChain` (arXiv:2611.40264) compresses recurrent checkpoints via anchor/residual chains (31x-55x smaller); `HiState` (arXiv) offloads agentic hybrid checkpoints to SSD; and `CatchUp` (OpenReview) replays initial layers to bridge missing recurrent checkpoints.
- **Engine-specific behaviors on hybrid models:**
  - `ggml-org/llama.cpp` implements `--ctx-checkpoints` (default `32`), `--checkpoint-min-step` / `-cms` (default `8192`), and `--cache-ram` (default `8192` MiB), with documented hybrid state-leak/checkpoint-invalidation bugs and checkpoint RAM pressure (e.g., issues `#20697`, `#21480`, `#22384`, `#29092`).
  - `ikawrakow/ik_llama.cpp` implements `--ctx-checkpoints` (default `32`) and `--ctx-checkpoints-interval` (default `512`), with recurrent-state checkpoint invalidation issues (e.g., `#1762`).
  - `ml-explore/mlx-lm` uses `LRUPromptCache` (default `--prompt-cache-size 10`, unbounded `--prompt-cache-bytes` by default) and `ArraysCache` for recurrent/SSM layers; because `ArraysCache` is not trimmable (`can_trim_prompt_cache`), partial-prefix reuse falls through to cache misses unless exact segment checkpoints match.
  - Default Qwen3.5 chat templates emitting empty `<think></think>` tags on historical assistant turns are a widely documented cause of multi-turn prefix-cache invalidation in local serving (`llama.cpp` community reports and Hugging Face Qwen3.5/3.6 template updates).

**What this study adds:**
Existing papers focus almost exclusively on NVIDIA datacenter engines (`vLLM`, `SGLang`, `LMCache`), and community reports on Mac Studio are typically anecdotal single-engine tests. A **pre-registered, controlled, multi-engine server-level benchmark on a 256 GB M3 Ultra** comparing mainstream (`mlx-lm`, `llama.cpp`) and specialized Rust/trellis stacks (`MLXL3`, `ik_llama.cpp`, `nari-llama.cpp`) on the same hybrid 3:1 Gated DeltaNet model, with explicit hit classification, correctness verification, and full process-tree memory accounting, is genuinely novel and directly useful to local-LLM practitioners.

---

## 6. Additional Data, Rows, or Baselines Needed

1. **Primary matrix additions / swap:** Swap or supplement `exl3-4.00` (no Test A KL, 17.01 GiB total) with **`exl3-3.00`** (Test A KL `0.0689`, 11.81 GiB text) or **`exl3sc-3.00`**. Add **`gguf-Q4_K_M`** (nominal 4-bit peer to `mlx-4bit`) and **`gsq-IQ3_S`** (best mainline `llama.cpp` ~3-bit quant); both are staged and take ~16 min each if warm.
2. **Mandatory branching & shared-prefix controls:** Turn 7 (branch after Turn 1) and Turn 8 (new session sharing the Turn 1 system prompt + 30k document) to actually exercise checkpoint restore and cross-session reuse.
3. **Semantic correctness check:** Planted-code recall across warm and branched turns, plus a 1-rep cold-vs-warm Turn 2 greedy token match.
4. **Matched cache-budget & tuning sensitivity (on `mlx-4bit` and `gguf-IQ3_XXS` only, fast):**
   - `mlx-lm` with `--prompt-cache-bytes 8589934592` (matching `llama.cpp`'s `--cache-ram 8192`).
   - `llama.cpp` with `--checkpoint-min-step 512` (matching `ik_llama.cpp`'s interval) vs. default `8192`, to quantify how much of any hit/miss or latency gap is merely default checkpoint spacing.
5. **Thinking-on vs. thinking-off sensitivity (on `mlx-4bit` and `gguf-IQ3_XXS` only):** Isolates Qwen3.8-27B's `<think>` / `reasoning_content` template serialization from engine prefix-cache mechanics.

---

## 7. Conflicts of Interest or Bias Risks

The author discloses their stake in `MLXL3` clearly and commits to resolving ties and inconclusive results against `MLXL3`, following `PROTOCOL.md`. However, three design choices inadvertently tilt in `MLXL3`'s favor (or blur fairness) unless fixed before freezing:

1. **Selecting `exl3-4.00` over `exl3-3.00`:** `exl3-4.00` is the fastest `exl3-*` row in Test B (`676.5 s` vs. `712.0 s`), yet has **no Test A KL** and carries 17.01 GiB total (`text + embed`), whereas `exl3-3.00` matches `mlx-4bit`'s KL (`0.0689` vs. `0.0633`). Swapping or adding `exl3-3.00` eliminates any appearance of cherry-picking the fastest `MLXL3` row.
2. **Projection choice in W3 / Rule 2:** Presenting `gen=1,000` projections alongside `gen=256` without designating a primary metric allows choosing the view that minimizes `MLXL3`'s deficit (`1.9x` warm turn / `2.4x` 20t at `gen=1,000` vs. `2.9x` warm turn / `4.2x` 20t at `gen=256`).
3. **Unbounded `mlx-lm` cache penalizing `mlx-lm` vs. `llama.cpp`:** This does not favor `MLXL3`, but it does bias the `mlx-lm` vs. `llama.cpp` tie-break (`peak_gib`) toward `llama.cpp` unless cache caps are matched.

---

## 8. What Is Done Well

- Clear, reader-motivated research question directly closing Test B's unique-nonce cold-prefill gap.
- Strong pre-registration discipline carried over from `PROTOCOL.md`: pinned commits, explicit deviations log, pre-freeze checks, and refusal to silently patch broken chat templates before recording raw behavior.
- Catching and fixing `speed_b.py`'s wrapper-PID bug so `MLXL3`'s real memory footprint is finally measured.
- Including Turn 6 as an end-of-session 35k cold control to anchor warm TTFT against session-length growth rather than only Turn 1's 30k prompt.
- Honest conflict-of-interest statement resolving ties and inconclusive results against `MLXL3`.
