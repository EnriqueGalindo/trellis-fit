# Review synthesis: what to change before freezing `PROTOCOL_WARM.md`

2 independent reviews, recommendations: **R1: Major revisions**, **R2: Major revisions**.

- [reviewer_1_methods.md](reviewer_1_methods.md): methods, measurement validity, statistics, reproducibility
- [reviewer_2_domain.md](reviewer_2_domain.md): domain accuracy (Apple Silicon, hybrid Gated DeltaNet prefix caching), fairness, novelty, decision logic

Both used Science's "Instructions for Reviewers of Reports", the Registered Reports Stage 1 criteria, and the decision-study criteria. Neither saw the other's review or my opinion.

The most consequential factual claims were re-checked against local primary sources on 2026-12-31:
- **Turn 1 vs Turn 6 nonce placement (`PROTOCOL_WARM.md` lines 64-72):** held. Turn 1 places `(fresh unique nonce)` after the ~30k WikiText document, whereas Turn 6 puts `Fresh unique nonce` at the start.
- **`<= 0.25x` hit cutoff vs 500-token delta and 8,192-token checkpoint rollback (`b_speed.jsonl`):** held. A 500-token delta at `1k` prefill rate is `0.0101x` (`ik-IQ3_KS`) to `0.0164x` (`exl3-4.00`) of 30k cold TTFT; an 8,674-token rollback against 35k cold TTFT is `0.248x` across all 5 engines, passing `<= 0.25x`.
- **Context overflow past `CTX=40960` and W3/W4 arithmetic (`b_speed.jsonl`):** held. Assuming 1,000-token average deltas starting from 30,000 tokens, `10t gen=256` reaches 41,304 tokens, `20t gen=256` reaches 53,864, `10t gen=1,000` reaches 48,000, and `20t gen=1,000` reaches 68,000. At `delta=1,000, gen=256`, `exl3-4.00` takes `30.7 s` vs `10.5 s` for `mlx-4bit` (`2.94x`, outside W3's `1.5x-2.5x`). At `gen=256`, `nariq-3.0` (`502.8 / 681.2 / 1,038.1 s` at 5t/10t/20t) beats `exl3-4.00` (`727.0 / 880.6 / 1,187.8 s`).
- **`mlx-*` rep-3 drift, early EOS, and blind thermal logging (`b_speed.jsonl`):** held. All four `mlx-*` rows slowed down `+2.38%` to `+2.74%` from rep 1 to rep 3 (`mlx-2bit` also stopped early at `249` tokens on rep 1); all 13 other rows stayed within `-0.10%` to `+0.47%`. Every row (17/17) logged the identical `pmset -g therm` string `"Note: No thermal warning level has been recorded"`.
- **`exl3-4.00` missing Test A KL (`test_a_quality_points.csv`, `a_manifest.json`):** held (with nuance). `exl3-4.00` has no Test A KL row and is the fastest `exl3` row (`676.5 s` vs `712.0 s` for `exl3-3.00`, which has `wiki KL=0.0689, chat KL=0.0458`). `gguf-Q4_K_M` (suggested by R2 as a 4-bit peer) also has no Test A KL row; `gsq-IQ3_S` does (`wiki KL=0.0705, chat KL=0.0378`).
- **Expansion rule trigger and runtime (`b_speed.jsonl`):** held. At `gen=256` (1 warmup + 3 measured 6-turn sessions per row), the primary 5 rows take `~4.35 hr` (all hits) to `~10.83 hr` (all misses), and the 12 expansion rows add `~9.93 hr` (all hits) to `~24.76 hr` (all misses). `mlx-4bit` vs `gguf-IQ3_XXS` are within `0.02%` to `5.07%` across all modeled warm sessions, so the `< 20%` expansion trigger is almost guaranteed to fire.
- **Harness flags and tie-break order (`eval/task_gate.py`, `study/speed_b.py`, `study/PROTOCOL.md`):** held. `task_gate.py:8` leaves thinking ON as shipped and lines 42-43 pass no `-c`/context-length flag to `mlx-lm`; `speed_b.py:86` sets `FIT_ARGS = {"ik": ""}`; `PROTOCOL.md` Step 4 breaks ties strictly by editability without rebuild (RAM headroom is not part of Step 4).
- **External citations in R2 (`SuffixReplay`, `Tail-Replay`, `PrefixChain`, `HiState`, `CatchUp`, GitHub issues `#20697`, `#21480`, `#22384`, `#29092`, `#1762`):** not re-verified against live URLs in this synthesis. Do not cite those specific paper/issue IDs publicly unless checked directly first.

## Where the reviewers agree

| # | Concern | Reviewer 1 | Reviewer 2 | Proposed change |
| --- | --- | --- | --- | --- |
| 1 | Turn 1 nonce placement after the 30k document and unspecified cross-session cache reset break the cold baseline across repeated sessions | M1 | Minor #2 | Place the unique nonce at the start of Turn 1 and Turn 6; log SHA-256 of rendered Turn 1/6 prefixes; specify server restart or cache flush between measured sessions |
| 2 | `<= 0.25x` TTFT cutoff is too loose (passes an 8,192-token checkpoint rollback at `0.248x`) and ignores `cached_tokens` / `cache_n` | M2 | M3 | Replace with a 3-tier rule: full/tail hit `<= 0.05x` (or `cached_tokens >= 95%` of prior prefix), partial/checkpoint reuse `0.05x-0.50x`, miss `> 0.50x`; report avoided-prefill fraction and `evaluated_prefill_tps` |
| 3 | No semantic correctness control to catch silent 48-layer Gated DeltaNet state corruption or reset | M2 | M1 | Plant unique 6-digit codes (reusing `task_gate.py`'s needles pattern) in Turn 1, query them in Turn 2/4/branch, and compare Turn 2 greedy tokens against a cold single-request call with the same messages on at least 1 rep |
| 4 | Turn 7 branching check is left undecided; append-only turns cannot separate live-slot continuation from checkpoint restore | M2 | M1 | Make Turn 7 (branch after Turn 1) mandatory, and optionally add Turn 8 (new session sharing Turn 1's 30k prefix after Turn 6 cold eviction) |
| 5 | `max_tokens=256` with default thinking ON truncates Turn 1 mid-`<think>` block with empty `content=""` and confounds re-serialization | M4 | M2 | Pin `enable_thinking: false` for the clean baseline run (so 256-token replies finish cleanly), log `finish_reason` and `closed_think`, and add a separate thinking-ON sensitivity check on `mlx-4bit` and `gguf-IQ3_XXS` (or decide to keep thinking ON with documented rule) |
| 6 | `projected_10t_s` and `projected_20t_s` are underspecified and extrapolate past `CTX=40960` | M3 | M2 | Write explicit equations for `cold_session_5t_s`, `warm_session_5t_s`, `projected_10t_s`, and `projected_20t_s`; clearly label any projection over 40,960 tokens as a constant-35k illustrative extrapolation (or raise `CTX` to `65536` / `81920`) |
| 7 | `mlx-lm` vs `llama.cpp` ranking/tie rules conflict (`>5%` at 10t/20t vs `15%` at 10t), metrics (`gen=256` vs `1,000`) are unranked, and the `< 20%` expansion trigger will fire by default (~10-25 extra hr) | M5 | M5 | Pick one primary deciding metric (and align flip vs tie thresholds with a clear tie-break order); restrict the expansion trigger to unexpected results (e.g., a non-main engine flips or gets within 20%, or `mlx-lm`/`llama.cpp` diverge `> 15%`) |
| 8 | `exl3-4.00` has no Test A KL and is the fastest `exl3` row (`676.5 s` vs `712.0 s` for KL-matched `exl3-3.00`) | Minor #1, COI #1 | M5, COI #1 | Swap `exl3-4.00` for quality-matched `exl3-3.00` (`wiki KL=0.0689`), or state explicitly why `exl3-4.00` is kept and disclose it has no Test A KL |
| 9 | Predictions W3 (and W4 per R2) disagree with `b_speed.jsonl` arithmetic | M5 | M6 | Revise W3 to distinguish delta-length/reply-length (`~2.3x` at 500/256, `~3.5x` at 1,500/256, `~1.9x` at 1,000/1,000) and note `nariq-3.0` beating `exl3-4.00` at `gen=256` in W4 |
| 10 | Missing `offloaded_layers` logging for `ik_llama.cpp`, coarse `pmset -g therm`, and missing harness/schema details | M6 | M6, Minor #4, #8 | Copy exact `speed_b.py` server args (including `LLAMA_FIT_ARGS=""` for `ik` and `offloaded_layers == "66/66"` check), note `pmset` limitations or enable `powermetrics`, log per-session thermals, and define the full `b_warm_speed.jsonl` schema before freezing |

## Raised by one reviewer, accepted

- **Confounded `cache_speedup_ttft` formula** (R1 M2). `turn6_cold / median(turn2, turn4)` equals `1.14x` even with zero cache reuse and `70x` at perfect reuse. *Change:* replace with length-scaled `ttft_ratio = turn_ttft_s / (turn6_ttft_s * turn_prompt_tokens / turn6_prompt_tokens)` so zero reuse equals `1.0x`, plus `reused_tokens_est` / avoided-prefill fraction.
- **Separate fixed cache-restore latency from delta-prefill speed** (R1 M3). `delta_prefill_tps = new_tokens / ttft_s` penalizes 500-token turns relative to 1,500-token turns when snapshot/restore has fixed overhead. *Change:* fit `ttft_s = t_overhead + delta_tokens / marginal_delta_prefill_tps` across Turns 2/4 (500 tok) and 3/5 (1,500 tok).
- **Normalize cross-engine reply length on warm turns** (R1 M4). Engine-specific self-generated replies diverge in length (and `mlx-2bit` stopped early at `249` tokens in Test B). *Change:* keep real replies for the template/cache-hit test, and either inject a canonical bf16 assistant reply for matched speed runs or report `turn_total_s` normalized to exactly `gen=256`.
- **Log `usage_unavailable: true` instead of silently dropping `include_usage`** (R1 M4). Copying `speed_b.py:173-179` verbatim can silently drop `cached_tokens`. *Change:* record `usage_available` explicitly on every turn.
- **Unmatched cache-RAM caps bias `peak_gib` against `mlx-lm`** (R2 M4). `mlx-lm` defaults to unbounded `--prompt-cache-bytes` (`--prompt-cache-size 10`) vs `llama.cpp`'s `--cache-ram 8192`. *Change:* measure isolated per-session `peak_gib` (server restart between measured sessions) and add a cache-cap-matched check (`--prompt-cache-bytes 8589934592`) on `mlx-4bit`.
- **Instantaneous process-tree memory sum** (R2 M4). Summing `ri_lifetime_max_phys_footprint` across parent and child PIDs overstates true concurrent peak if processes peak at different instants. *Change:* sum instantaneous `ri_phys_footprint` across descendant PIDs on each 0.5 s tick and take the max of that sum.
- **Token-ID array prefix equality in Pre-freeze Check #1** (R2 Minor #3). String equality can hide BPE merges across `<|im_end|>\n<|im_start|>` turn boundaries. *Change:* compare tokenized ID arrays where tokenizers are available.
- **Investigate `mlx-lm` rep-3 `+2.38%` to `+2.74%` drift before trusting a 5% flip bar** (R1 M5). *Change:* add a 5-rep consecutive 32k smoke check on `mlx-4bit` during pre-freeze checks, and consider `n=5` measured sessions on `mlx-4bit` and `gguf-IQ3_XXS` only (~15 min extra).
- **Verify `eval/wiki.test.raw` has ~69k non-overlapping tokens and write `speed_b_warm.py` + `warm_analyze.py` with synthetic tests before freezing** (R1 M6). *Change:* assert non-overlapping slices in `speed_b_warm.py` and test verdict logic on synthetic hit / 8k-rollback / miss / flip inputs before the freeze commit.
- **Check `nari-llama.cpp`'s `--cache-ram` default in Pre-freeze Check #2 and note `mlx-dwq-3` remains absent** (R2 M6, Minor #6). *Change:* record numeric cache-limit flags for all 5 engines and add a one-line footnote on `mlx-dwq-3`.

## Accepted in part

- **Adding `gguf-Q4_K_M` and `gsq-IQ3_S` to the primary matrix** (R2 M5, Section 6). Adding `gsq-IQ3_S` (which has Test A KL `0.0705 / 0.0378`, close to `mlx-4bit` and `exl3-3.00`) is cheap (~16 min warm) and strengthens the `llama.cpp` side; `gguf-Q4_K_M` has no Test A KL row and is optional unless we specifically want a nominal 4-bit peer alongside `mlx-4bit`.
- **Adding `llama.cpp --checkpoint-min-step 512` sensitivity run** (R2 Section 6). Worth running as a quick ~16 min follow-up *only if* default `8192` shows coarse checkpoint rollback on Turn 7 or Turn 8; no need to expand the primary matrix upfront.

## Declined

- **Raising `CTX` to `65536` or `81920` for all 5 primary rows** (R2 M2 alternative). Keeping `CTX=40960` preserves exact apples-to-apples parity with Test B (`Turn 1` matches published cold numbers and `peak_gib` stays directly comparable). Instead, label any projection exceeding `40,960` tokens clearly as a constant-35k illustrative extrapolation (or add one targeted `CTX=65536` check on `mlx-4bit` and `gguf-IQ3_XXS` only).

## Cost of the changes

- **Before the freeze:** Update `study/PROTOCOL_WARM.md`, verify `wiki.test.raw` length + `mlx-lm` rep-3 drift + `nari-llama.cpp` `--cache-ram` + token-ID prefix equality + `MLXL3` recursive PID footprint, and write `study/speed_b_warm.py` + `study/warm_analyze.py` with synthetic tests.
- **Machine time:** Tightening the expansion rule **saves ~10 to 25 hours** on the Mac Studio. Adding mandatory Turn 7 (+ optional Turn 8), correctness needle checks, and thinking-on/cache-cap sensitivity on `mlx-4bit` + `gguf-IQ3_XXS` adds roughly **~30 to 50 minutes** on top of the ~4.35 hr (hit) / ~10.8 hr (miss) primary 5-row run. Swapping `exl3-4.00` for `exl3-3.00` adds ~5 minutes.
- **Money:** \$0 (all models and engines are already staged locally on the Mac Studio).
- **What the study can conclude:** Substantially stronger. It separates true tail hits from 8k checkpoint rollbacks and live-slot continuation, catches silent DeltaNet state corruption, avoids truncating Turn 1 inside `<think>`, keeps memory comparisons fair, and removes contradictions in the decision rule.

## Decisions only the author can make

1. **Thinking mode in the primary run:** Pin `enable_thinking: false` for the clean baseline + run a separate thinking-ON sensitivity check on `mlx-4bit` and `gguf-IQ3_XXS` **(Recommended)**, or keep thinking ON by default with `max_tokens >= 1024` (much longer runtime on `ik` and `exl3`)?
2. **Primary `MLXL3` row:** Swap `exl3-4.00` (no Test A KL, fastest `exl3` row) for KL-matched `exl3-3.00` (`wiki KL=0.0689`, +5 min runtime) **(Recommended)**, or keep `exl3-4.00` with explicit disclosure?
3. **Primary matrix size:** Keep 5 rows (1 per engine) + optional `gsq-IQ3_S` (~16 min warm) **(Recommended)**, or run all 17 staged rows (~14 to 35 hours)?
4. **Branching & shared-prefix controls:** Make Turn 7 (branch after Turn 1) and Turn 8 (new session sharing Turn 1's 30k prefix) mandatory **(Recommended)**, or Turn 7 only?
5. **Primary deciding metric & tie-break:** Use `projected_10t_s` at `gen=1,000` (matching Test B's agent shape, clearly labeled as constant-35k extrapolation past `CTX=40960`) with `15%` tie margin and `PROTOCOL.md`'s editability tie-break **(Recommended)**, or use `gen=256` / measured `warm_session_5t_s` / RAM-headroom-first tie-break?
6. **Session isolation:** Restart the server before each measured session for clean per-session `peak_gib` and zero cross-session eviction drift **(Recommended)**, or keep one server alive across all reps?
