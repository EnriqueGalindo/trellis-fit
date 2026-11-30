# Reviewer 2, round two: are the first-round concerns addressed?

Checked 2026-11-30 against `git -C /home/user/trellis-fit diff 9a5cbd6..8302504`, the revised `study/PROTOCOL.md`,
`study/reviews/synthesis.md`, and the MLXL3 fork branch `fix/qwen35-config-layout` at `f8cb3ff4`
(`/home/user/mlxl3`, read only). Hugging Face files and configs were checked on the same day. This round looks only
at my round-one concerns and at problems the revision introduced.

## 1. Per-concern table

### Major concerns

| ID | Status | Evidence | What remains |
|---|---|---|---|
| **M1** Decision rule ignores access; branches send effort the wrong way | **Partly addressed** | New "Where trellis work goes" (PROTOCOL.md:221-245) has options (i) to (iv), an access condition (2, from D4), and headroom tied to the Mac's own limits. Scenario walk below. | Condition 2 rests on one port of an easy architecture, with no rate model (see D4 below). The "inconclusive" result is routed to (iv), but the table states it as "does not earn its cost". |
| **M2** Size axis counts vision and MTP | **Addressed** | `sizes.py` counts header bytes of text tensors only. Manifest rows carry `text_gib` and `excluded_gib`, for example `exl3-3.00` at 11.814 text GiB (1.056 excluded) and the anchor at 11.436. `headroom.py:111` uses `text_gib - embed_gib`. The parameter count is fixed (PROTOCOL.md:68-70). | Nothing. |
| **M3** Missing current EXL3 quants and competitors | **Partly addressed** | GSQ-RCO (all 4 files), NariQ (2.0/2.5/3.0), ik `_KS`, self-made DWQ and SCP rows are in, with every published row pinned by `sha` and downloaded with `--revision` (`run_a.py:102-104`). I confirmed SCP uses half-integer K (`SCP_3.00bpw` trellis widths include K = 2.5 and 3.5), so moving it off the Mac decision is justified. | (a) turboderp's **`SC_*`** quants (integer K) were dropped from the manifest entirely. Their headers show integer K only (`SC_3.00bpw_H4`: K 2/3/4/5; `SC_2.00bpw_H3`: K 1/2/3/4), so MLXL3 should load them, and they are the strongest EXL3 files the Mac engine can run. Leaving them out understates the EXL3 curve close to the 0.5 bpw bar. (b) The DWQ row is uniform 3-bit at group 64. That is the setting where AtomicChat measured almost no DWQ gain on this model (KL 0.215 against 0.223 plain). Group 32 or `mixed_3_4`+DWQ would be the "best you can make". This is unlikely to change condition 1, because MLX is probably not the best other curve. (c) The ik rows still use an unspecified self-made imatrix (`build_a_manifest.py:83`). |
| **M4** WikiText is the wrong yardstick | **Partly addressed** | A chat text written by the bf16 model was added (`make_chat_text.py`, `chat_prompts.json`, 8 windows). The worse of the two texts decides, and a bootstrap interval is required. | **New problem N1:** the chat text very likely cannot be scored for any llama.cpp-family row, so the second text silently drops GGUF. |
| **M5** Headroom cannot tell a young engine from a costly format | **Partly addressed** | E1 now compares MLXL3 against the Mac's bandwidth and integer-ALU ceilings, adds a 2-vs-4 bpw scaling diagnostic, uses the correct bytes, the 1,000-token prompt, and a single parameter count (`headroom.py:99-130`). | (a) `--ops-per-weight` defaults to 6 "estimated", to be "checked against the shader and recorded" (`headroom.py:17-20`). That is a free parameter the condition-3 verdict scales with, and it must be frozen. MLXL3's decoder (`native/shaders/ar20_trellis.metal`) also spends 64-bit shifts and modulo work on window extraction, so 6 is likely low. (b) The ALU ceiling is a peak-rate model. Both (a) and (b) push headroom upward, toward "(i) kernels". (c) The protocol says the scaling diagnostic "shows" the bound, but no rule says how it changes condition 3. A measured trellis matvec, which I asked for and the synthesis promised (built on `benchmark_decode_tiles.py`), was not done. |
| **M6** Test F cannot run; GGUF anchor; "agrees" undefined; relevance; power | **Partly addressed** | The config fix `f8cb3ff4` resolves `partial_rotary_factor` from `rope_parameters` and `tie_word_embeddings` from the top level, with tests on a 397B config fixture. I read the diff; it looks correct. The Q8_0 reference is made off the Mac (`f_plan.md` step 4; `--save-all-logits` exists in llama.cpp `common/arg.cpp:2508`). "Agrees" is defined in `f_rows.json`, and `f_run.py agree` implements it. The wired limit is raised in the plan. | See "Can F run" below: the rehearsal does not exercise the 512-expert path the 397B uses; the trigger wording contradicts the new verdicts (N3); and "agrees" is a much weaker bar than test A's (N4). Relevance (397B fits a 4-bit GGUF anyway) and the 40-item task subset are unchanged, which is acceptable now that tasks do not enter "agrees". |
| **M7** Condition 1 rests only on the dense 27B | **Partly addressed / declined in part** | `a_moe.json` adds a Qwen3.6-35B-A3B check, used only to downgrade a "holds" (`a_analyze.py:268-269`). The author applies the conflict-of-interest tie rule, so a strong MoE result cannot rescue a dense "fails". That reason is defensible for the time decision. | **New problem N2:** the check's outcome is already known from Stage 3 data, so it protects nothing. The blog post must say that in the "fails" branch the giant-MoE question in its title was never tested. |
| **M8** Ownership and porting tasks unrepresentative | **Partly addressed** | D1b (a 35B in bf16 on the 32 GB Air), the PonyExl3 route, and D4 (16-hour `hy_v3` port) were added to `test_d_runbook.md`. | D4's fairness is discussed below. llama.cpp D1 still has no imatrix (`test_d_runbook.md:50`); this is minor. |
| **M9** Speed rule does not match the workload | **Partly addressed** | Agent request time (32k prompt plus 1k reply) is now the main-stack rule (`speed_b.py:205-206`), with mmap off, thermal logging and seeded prompts. | Step 3 compares each stack "at its row nearest test A's anchor size, so quality is roughly equal" (PROTOCOL.md:217-218). Equal size does not mean equal quality: plain MLX 3-bit at 11.1 GiB has far higher KL than `IQ3_XXS` at 11.4 GiB (AtomicChat measured 0.22 for MLX uniform 3-bit). This favours whichever stack gives up quality, and step 3 is what separates llama.cpp from mlx-lm. Engine flags (flash attention, KV cache type, batch size) are passed through `LLAMA_SERVER_ARGS` but not fixed in the protocol. Test B has no MoE row. |

### Minor concerns

| ID | Status | Evidence / what remains |
|---|---|---|
| m1 Task test power, veto only | Addressed | Non-inferiority on combined paired items, margin -5 points, one-sided 90% bound (`a_analyze.py:197-214`); errors retried and excluded. |
| m2 Greedy decoding and loops; no seed in MLXL3 | Not addressed | No change; loops are not reported separately. Does not change the decision. |
| m3 Reasoning-effort parity across engines | Not addressed | No setting in the protocol or scripts. Qwen3.8 defaults to `xhigh`, and MLXL3 needs an environment variable. Fix it in the runbook. |
| m4 MLXL3 runtime noise floor | Addressed | `exl3-3.00` cross-check in exllamav3 plus a per-engine 8-bit control (≤ 0.02 KL). |
| m5 Label the "bpw" unit | Addressed | One fixed count, stated at PROTOCOL.md:68-70. |
| m6 Text and manifest disagree | Addressed | |
| m7 ik imatrix and where ik rows run | Partly | The imatrix source is unspecified. ik_llama.cpp's Metal backend still has no `DELTA_NET`/`SSM_CONV` kernels and no `IQ4_KT` pipeline, yet `ik-IQ4_KT` is a tier-1 task candidate on the Air. Do one load check before freezing. |
| m8 ik access understated in test C | Not addressed | Does not affect step 1. |
| m9 Fit-weighted access view | Not addressed | Descriptive only. |
| m10 Bus factor and churn in E2 | Partly | Aliases merged; open pull requests counted. No churn or bus-factor measure. |
| m11 Disclose the access redefinition | Addressed | PROTOCOL.md:251-252. |
| m12 Throttling on the Air | Partly | Thermal pressure logged; no energy per token. Air speeds are compared only with Air speeds, which is acceptable. |
| m13 F timing and wired limit | Addressed | `sysctl iogpu.wired_limit_mb=245760` and a timed rehearsal are in `f_plan.md`. Whether the sysctl works on an EC2 Mac is still unverified. |

### Walk-through: "Where trellis work goes"

| Scenario | New outcome | Sensible? |
|---|---|---|
| Gap holds, port works, merges fast, headroom ≥ 1.5 | (i) kernels, then (ii) ports | Yes, if condition 2 is a real access test (see D4). |
| Gap holds, MLXL3 already near the Mac's limits, port works, merges fast | (ii) ports only | **Fixed.** Round one's perverse "pivot" is gone. |
| Gap holds, port fails | (iii) a prototype in the main stack | Reasonable. The trellis-in-GGUF work that already exists (NariQ's experimental Metal path, ik `_KT`) is the obvious place to start, but the rule does not say so. |
| Gap holds, port works, merges slow | (iii) | Reasonable. |
| Gap fails | (iv) | Yes. |
| Gap **inconclusive** (an interval straddling 0.5) | (iv), described as "trellis does not earn its cost" | Right for the author's time under the conflict-of-interest rule. **Misleading as a statement**, and the blog will repeat it. Word it as "not shown to earn its cost at the sizes tested". |
| Headroom comes only from the optimistic ALU model | (i) kernels | **Still possible.** An unfrozen, likely low ops-per-weight figure and a peak-rate ceiling inflate headroom (M5 remaining). |
| Dense fails, giant MoE would gain | (iv), F never runs | Same as round one. Declined on conflict-of-interest grounds; acceptable if the post says so. |
| A holds, F "agrees" | Proceeds | "Agrees" is nearly certain (N4), so condition 5 almost never blocks. This works in the author's favour, against the protocol's own tie-break principle. |

### Is the D4 port (`hy_v3` on Hy-Memory-30B-A3B, 16 hours) a fair measure of access through MLXL3?

Partly. Its strengths: a published EXL3 file exists (`jyohukuchan/Hy-Memory-30B-A3B-exl3-4.08bpw`, integer K 4/5/6/8, about 15 GB, so it fits the Air and MLXL3's K checks). exllamav3 supports `hy_v3` for the CUDA comparison. The success criterion is concrete. The weaknesses all push toward passing:

1. **It is an easy architecture.** exllamav3's `hy_v3.py` is 226 lines against 576 for `qwen3_5.py`. It is standard GQA attention with qk-norm and a DeepSeek-style sigmoid-routed MoE with a shared expert (192 experts, top-8). MLXL3 already has routed-MoE machinery (Ling/Bailing, Qwen 3.5 MoE). The architectures that block access at 256 GB (`glm_moe_dsa`, `hy_v4`, `nemotron_h`, `beam`, `deepseek_v4`) are the hard ones. One pass on the easiest case says little about them.
2. **One port is not a rate.** Test C shows about 16 architectures MLXL3 lacks in six months. Sixteen hours each is about 250 hours per half-year just to keep up. A pass does not show that access is sustainable.
3. **"Done" is lenient.** Perplexity within 2% on 4 windows can hide real bugs. KL against exllamav3's logits on the same file, which the cross-check worker already supports, would be stricter.
4. **The comparison is lopsided.** MLXL3 gets hours; mlx-lm gets only the size of someone else's pull request.
5. **Hy3 (299B) does not need trellis at 256 GB.** A 4-bit GGUF is about 150 to 170 GB. A successful port reaches a model where condition 1's advantage matters least.

**Fix:** choose the port by a fixed rule from test C's MLXL3-missing architectures, preferring a fit-limited family with a small sibling and a published EXL3. Or keep `hy_v3` and add a second, harder one. Make condition 2 a rate: (median port hours) × (architectures per half-year the author would use) must not exceed a stated budget. Use KL against exllamav3 at ≤ 0.01 as "done".

### Can test F now run as planned?

Probably, but not yet with confidence.
- The config fix addresses the blocker I found, and its tests use the real 397B config.
- The rehearsal model (122B: 256 experts, top-8, hidden 3072) does not exercise what the 397B needs: 512 experts, top-10, hidden 4096. MLXL3's fast segmented MoE path is limited to ≤ 256 experts (`native/src/moe.rs:104-108`, `:1056-1061`), so the 397B takes a fallback path that the rehearsal never runs. On the M3 Ultra the TensorOps path is off anyway, and MLXL3 has never been run on M1 to M4 Ultra hardware.
- **Cheap fix:** the 397B's own `2.00bpw_H6` row is 95.5 text GiB and fits the 128 GB M5 Max. Rehearse on it directly, once normally and once with `MLXL3_DISABLE_TENSOR_OPS=1`, before buying the block.
- The trigger is mis-worded (N3).
- The Q8_0 reference is bartowski's, from the same repo commit as two of the GGUF rows. The residual bias is small at 2 to 3 bits, because a Q8_0 error is about 0.001 to 0.003 KL against 0.05 or more. The `_L` rows share its Q8_0 embedding and head, though. Report the 27B's own Q8_0 KL against bf16 as the size of that error.
- F's chat KL will fail the token check for the same reason as N1. F's "agrees" uses WikiText only, so that does not block the run.

## 2. New problems introduced by the revision

**N1. The chat text very likely cannot be scored for llama.cpp, ik_llama.cpp or NariQ rows.**
- `make_chat_text.py` writes transcripts with the chat template's special tokens (`<|im_start|>`, `<|im_end|>`).
- The reference and the MLX and MLXL3 rows tokenize with Hugging Face tokenizers, which match added special tokens in raw text.
- `worker_llama.py` gets its tokens from `llama-perplexity`. That calls `common_tokenize(ctx, prompt, true)` with `parse_special` defaulting to false (llama.cpp `tools/perplexity/perplexity.cpp:310`, `common/common.h:1210-1214`), so control tokens are split into ordinary pieces.
- The worker then compares the dumped tokens with the reference windows and, on a mismatch, saves no KL (`worker_llama.py`, the `tokens_match_reference` branch).
- **Effect:** every GGUF-family row has no chat KL. `a_analyze.py` drops those curves from the chat gap without notice, so "best other" on chat becomes MLX only. The llama, ik and NariQ controls pass with `chat` set to None (`a_analyze.py:179`). The chat text, the main fix for M4, would then protect nothing for GGUF and would bias the chat gap toward EXL3.
- **I could not run this.** Verify with one GGUF row on the chat text before freezing. Fixes: write the transcripts without control tokens (plain role labels), patch `llama-perplexity` to parse special tokens, or make missing chat KL turn a curve's verdict to "open" rather than silently dropping the curve.

**N2. The MoE check is decided before it runs.** All three `a_moe.json` inputs already exist in `results/raw`: EXL3 2.08 at KL 0.114 and 9.654 GiB, EXL3 2.49 at 0.086 and 11.248 GiB, and bartowski `IQ2_XS` at 0.167 and 10.873 GiB. Interpolated EXL3 KL at 10.873 GiB is about 0.092, so the check reads "ahead" and can never downgrade. Either compare against the strongest published MoE competitor near 3 bits (for example unsloth UD on Qwen3.6-35B-A3B) on both texts, or call it descriptive.

**N3. The test F trigger contradicts the new verdict words.** PROTOCOL.md:177 and `f_plan.md:3` say F "runs only if test A leaves condition 1 open". In `a_analyze.py`, "open" now means missing data or failing controls, the one case where F cannot be interpreted. F's purpose under condition 5 is to confirm a "holds". Reword it to "runs only if condition 1 holds"; otherwise the $300 decision is ambiguous.

**N4. "Agrees" is far weaker than test A's bar.** F agrees with "holds" if EXL3's interpolated KL is lower *at all* at the sizes of `UD-IQ1_M` (a 1-bit-class file) and `Q2_K_L`, on WikiText only. Test A needs a gap of at least 0.5 bpw with an interval, on the worse of two texts. Beating a 1-bit-class GGUF with a 2-bit EXL3 at similar size is near certain, so condition 5 can hardly fail. Use the same metric: GiB needed at the GGUF row's KL, converted to bpw, with a stated threshold, for example ≥ 0.25 bpw given the 397B's size. Include `F-mlx-2.592bit` as a competitor.

**N5. `SC_*` EXL3 quants dropped** (M3 remaining). Decision-relevant, because the verdict uses the best EXL3 curve that runs in MLXL3.

**N6. `ops_per_weight` is not frozen** (M5 remaining). Condition 3 scales directly with it.

Smaller, not decision-changing: `crosscheck_runbook.md` still refers to `kld_code` sections from the removed code sample, and the `headroom.py` docstring calls the headroom test "condition 2" where the protocol now says condition 3.

## 3. Updated overall recommendation: **minor revisions**

The revision answers the substance of round one. The decision rule now weighs access and no longer sends effort away from an engine that is already fast. The size axis is right, competitors and controls are in, files are pinned, verdicts carry intervals, and F has a config fix, an off-Mac reference and a definition of "agrees". No redesign is needed. Before freezing, these items still need work, all small:

1. **N1:** dry-run one GGUF row on the chat text. Fix the special-token mismatch, and make missing chat KL count as "open", not drop the curve silently.
2. **N3 and N4:** say that F runs when condition 1 holds; define "agrees" on the same gap metric as test A, with a threshold, and add the MLX row.
3. **Rehearse F** on the 397B `2.00bpw_H6` itself on the M5 Max, with and without `MLXL3_DISABLE_TENSOR_OPS=1`.
4. **D4:** choose the architecture by rule or add a harder second port, make condition 2 a rate against an hours budget, and use KL against exllamav3 as "done".
5. **N5:** put turboderp's integer-K `SC_*` rows on the MLXL3 EXL3 curve, after a load check.
6. **N6:** freeze `ops_per_weight` from the shader or a measured kernel, and state how the 2-vs-4 bpw diagnostic changes condition 3.
7. **N2:** replace or relabel the foregone MoE check.
8. **M9:** rank step 3 at matched KL, not matched size, and fix the engine flags in the protocol.
9. **Wording:** call an "inconclusive" result "not shown to earn its cost" in the rule and in the post.
10. **Minor:** set reasoning-effort parity (m3) and do one ik load check (m7).
