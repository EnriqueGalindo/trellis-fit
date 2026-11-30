# Reviewer 1, round two: are the round-one concerns addressed?

Scope: each concern in `reviewer_1_methods.md`, checked against the revision `9a5cbd6..8302504`. That covers
`PROTOCOL.md`, `synthesis.md` and the code. I also report new problems the revision introduced, if they could change
the decision.

How I checked:
- I ran the revised `a_analyze.py` on synthetic results in a scratch directory (`sim2.py`).
- I fed `ownership.py summary` synthetic notes, and called `task_gate.mmlu_pick` on sample answers.
- I ran `eval/test_worker_exllamav3.py`: 10 tests, all pass on the CPU.
- The repository was left unchanged.

The synthesis has no "declined" list. Where a point was silently left out, I mark it **not addressed**. Claims I
could not test on Linux are marked **unverified**.

## 1. Per-concern status

### Major concerns

**M1. Size accounting.** Status: **Addressed.**

Evidence:
- `sizes.py:26-28,121-133` counts text tensors from file headers and excludes vision and MTP tensors; the manifest
  shows `excluded_gib` 1.056 for EXL3 and 0.858 for MLX.
- The bpw denominator is fixed at `build_a_manifest.py:31` (25,624,600,064).
- The q8emb curve is left out of the decision at `a_analyze.py:124` and `build_a_manifest.py:166`.
- The threshold is stated in GiB at `PROTOCOL.md:93-94`.

What remains: nothing material. The "about 1.6 GiB" at `PROTOCOL.md:93` is 1.6 GB, which is 1.49 GiB.

**M2. The gap estimator.** Status: **Addressed in substance, with three robustness gaps.**

Evidence:
- Tier 1 now holds the rows either side of the anchor (`build_a_manifest.py:145-153`). `run_a.py next`
  (`run_a.py:137-161`) names the next row when a curve does not bracket the anchor's KL. KT now has two tier-1 rows.
- Per-window means are saved (`evallib.py` `summarize_kld`).
- A paired bootstrap gives a 90% interval (`a_analyze.py:144-168`).
- The verdict uses the worse of the two texts (`a_analyze.py:271`).

What remains:
1. Bootstrap replicates where the gap cannot be computed are dropped silently (`a_analyze.py:160-161`), so the
   interval is conditional. Report the share of replicates dropped, and count them as "inconclusive".
2. `W = min(len(window means))` (`a_analyze.py:149`). If any single row ends up with one window mean (which
   `summarize_kld` does when the token count does not divide), every replicate uses window 0 only.
   - Simulated: the chat interval came out as `[0.496, 0.496]`, which does not contain the point estimate 0.488.
   - Fix: assert 16 and 8 windows.
3. When EXL3's smallest row (`exl3-2.00`) already beats the anchor, the result is "open", although the gap must then
   be at least about 0.8 bpw. A one-sided bound would settle it. This is unlikely.

**M3. Task tests.** Status: **Partly addressed.**

Evidence of what was fixed:
- `GATE_TOKENS=12288` is set at `run_a.py:182`, and test F uses the same limit (`f_run.py:122`).
- Server errors are retried three times, with a 3,600 s timeout (`task_gate.py:68-77,95`).
- Failed items are flagged `error` and excluded from both rows (`a_analyze.py:203`).
- The non-inferiority test is one combined comparison with a −5 point margin and a one-sided 90% bound
  (`a_analyze.py:202-212,240`), so there are no multiple comparisons.
- Rows are chosen by rule from measured sizes.

What remains:
1. **Prompt identity across servers is not checked**, and `reasoning_effort` and thinking settings are not pinned.
   - Qwen3.8's template defaults to `xhigh`, and MLXL3 rejects the field (lab notebook §20).
   - The EXL3 row runs in MLXL3; the comparison row runs in llama.cpp or mlx-lm.
   - `GATE_TOKENS` and `GATE_BODY` are still not written into the gate JSON.
2. There is no bf16-vs-bf16 baseline across two servers.
3. There is no minimum item count. A crashed server turns every remaining item into an excluded error
   (`task_gate.py:73-75`), and the comparison silently shrinks.
4. The sizes still differ by up to about 0.3 bpw: `exl3-3.00` is 11.81 GiB, against 10.95 GiB for `gsq-IQ3_S` if
   GSQ is the best other curve.
5. The protocol lists planted codes and `gate_long` (`PROTOCOL.md:105-107`), but the decision uses only HumanEval
   and MMLU. Say so.

**M4. Format against engine, controls and validity checks.** Status: **Partly addressed.**

Evidence of what was fixed:
- Control rows exist for each engine (`build_a_manifest.py:103-107`), and `a_analyze.py:171-179,275-277` uses them.
- The exllamav3 cross-check has a worker, tests and a runbook.
- Excluded rows are now listed instead of dropped (`a_analyze.py:86-88`).

What remains:
1. The control limit of 0.02 is too loose. It is about a third of a likely anchor KL. An engine error of
   0.01-0.02 would shift EXL3 by about 0.1-0.2 bpw and still pass. Use 0.005, the same limit as the cross-check.
2. The protocol and the code say different things. The protocol says "an engine without a passing control cannot
   decide" (`PROTOCOL.md:81`); the code instead makes the whole verdict "open" (`a_analyze.py:275-277`).
3. There is no Air-against-M5 Max check. EXL3 decision rows run on the Air, but the MLXL3 control (`exl3-6.00`,
   20.31 GiB) runs on the M5 Max, so it validates a different kernel path if the Air is older than M5
   (**unverified**).
4. Validity checks are still missing:
   - the reference name is not checked against the manifest;
   - `kld_tokens` is not checked;
   - `run_a.py:128` still skips a row whenever any `kld` section exists.
5. `crosscheck_runbook.md` still uses the deleted code text: `kld_code`, `code.test.raw` and `-bf16-code` at
   lines 25, 45, 53, 64, 129, 150-151, 186 and 203. It does not mention the chat text.

**M5. Test B validity.** Status: **Partly addressed.**

Evidence of what was fixed:
- mmap is turned off for llama.cpp-family servers (`speed_b.py:52,166-167`, `task_gate.py:42`).
- Prompts are seeded (`speed_b.py` `RNG`).
- Thermal pressure is logged before and after each row (`speed_b.py:95-105`).
- Ranking uses agent request time (`speed_b.py:206`) at the row nearest the anchor's size.
- The outer-loop pair is relabelled "engine plus format" and is not used in the decision. That is reasonable.

What remains:
1. There is still no cool-down to a temperature and no temperature per request. The ranked figure, at 32k tokens,
   is still always measured last and hottest (`speed_b.py:45`).
2. Engine commits, KV-cache precision and batch settings are neither recorded nor pinned.
3. How each server streams its thinking (the reasoning field) is still **unverified**.
4. The `--no-mmap` flag for ik_llama.cpp and nari-llama.cpp is **unverified**.

**M6. Test E1.** Status: **Partly addressed.**

Evidence of what was fixed:
- E1 now reads `b_speed.jsonl` (`headroom.py:105-116`).
- It uses one row with a fixed parameter count, against the Mac's own limits (`headroom.py:119-131`).
- The "any group, any batch" leniency is gone.

What remains:
- **`--ops-per-weight` is a free parameter that sets the result** (`headroom.py:18-20,148`): "6 is an estimate…
  Check it against MLXL3's shader and record the value used."
- If decoding is limited by arithmetic, as predicted, headroom is proportional to 1/ops. With ops of 6, 9 or 12,
  headroom moves across the 1.5 threshold.
- Fix it before freezing, by counting the instructions in `ar20_trellis.metal`.
- The probe counts float converts and multiply-adds as integer ops on one pipe. Count only the integer part, or
  probe the real mix.

**M7. Changes after seeing data, and gaps in the decision rule.** Status: **Partly addressed.**

Evidence of what was fixed:
- The freeze condition now refers only to tests that have not run (`PROTOCOL.md:3-4`).
- The deviations log records that access was redefined after test C, and that this changed step 1
  (`PROTOCOL.md:261`).
- The E2 run is logged (`PROTOCOL.md:262`).
- The blog post must say so (`PROTOCOL.md:252`).
- Condition 4's median now includes open and unmerged PRs (`upstream_record.py:150-158`).
- "Agrees" has a numeric definition (`f_rows.json` `agrees`, `f_run.py:135-153`).

What remains:
1. **The F trigger is incoherent** (see N3).
2. Open PRs are counted at their current age, which favours MLXL3 (see N4).
3. The "anywhere" access share is still counted from published quants with no spot loads, and ik_llama.cpp still has
   no "anywhere" share.
   - This matters because two models are enough to move mlx-lm against the 10-point rule in step 1 (90% against
     96.7%).

**M8. Test F's reference and pipeline.** Status: **Largely addressed.**

Evidence of what was fixed:
- The reference is now a Q8_0 built off the Mac (`f_plan.md` step 4, `logits_to_ref.py`), so a llama.cpp
  reference can be used.
- `f_run.py` exists, with a rehearsal on the 122B.
- Task rows are descriptive only.

What remains:
1. MLXL3 starts `mlxl3 forward` once per window (`worker_mlxl3.py:85-104`). That means 24 loads of a
   96-187 GiB model per row, from EBS. The 122B rehearsal on local SSD will not show this cost (**unverified**).
2. `f_run.py check` hashes only the first MiB of each shard (`f_run.py:79-83`).
3. "Agrees" uses WikiText only, while test A uses the worse of two texts.

### Minor concerns

| ID | Status | Evidence | What remains |
|---|---|---|---|
| m1 Pinned inputs | Mostly addressed | `sha` on every published row; `a_moe.json`; `f_rows.json` | The bf16 reference `Qwen/Qwen3.8-27B` is not pinned to a commit (`build_a_manifest.py:162`) |
| m2 Engine versions in raw results | Not addressed | Only `worker_exllamav3.py` records an engine | llama.cpp, mlx-lm, MLXL3, `task_gate` and `speed_b` record none |
| m3 `--machine` filter | Addressed | `run_a.py:165-168`: tier-1 task rows are chosen by the analysis, not by machine | — |
| m4 ik rows | Partly addressed | The output path moved to `made/`, so it no longer collides with D1 | The imatrix source (calibration text, chunks) is unspecified (`build_a_manifest.py:83,86`). ik flag compatibility is **unverified** |
| m5 Code sample | Addressed | Replaced by chat text, `make_chat_text.py` | New problem N1 |
| m6 Noise threshold | Addressed | The decision now uses the bootstrap interval | — |
| m7 MMLU parsing | Mostly addressed | `task_gate.py` `mmlu_pick` | `re.I` lets the article "a" match: "The answer is a bit subtle; I pick B." is read as A (tested) |
| m8 Partial item sets | Partly addressed | Errors are excluded | Still the intersection of items, with no completeness check (`a_analyze.py:203`) |
| m9 EXL3 8 bpw row; DWQ | Addressed | The EXL3 6.0 control; three DWQ rows with a fixed command | — |
| m10 Unused Q4_K_M anchor | Addressed | Now tier 2 | — |
| m11 D3 checks only that the model loads | Not addressed | `test_d_runbook.md:120-133` unchanged; llama.cpp is still convert-only | D4 got a correctness check; D3 did not |
| m12 E2 aliases | Addressed | `upstream_record.py:38`; `e2_history.json` re-run | — |
| m13 Test C details | Not addressed | — | MLXL3's median days still counts models it cannot run; the 0.0 B-parameter rows; no share by architecture |
| m14 Seeded prompts | Addressed | `speed_b.py` `RNG` | — |
| m15 Air feasibility | Not addressed | MLXL3 KL still goes through the JSON `forward` path on the Air | Feasibility only |

## 2. New problems introduced by the revision

Each of these could change the decision.

**N1. The chat text will probably make condition 1 "open" for every outcome.** This is likely, but **unverified**.
- `make_chat_text.py:34-36` renders transcripts with the chat template, so the text contains special tokens such as
  `<|im_start|>` and `<think>`.
- The MLX, MLXL3 and exllamav3 workers tokenise with Hugging Face, which matches those as single tokens.
- `llama-perplexity` tokenises its `-f` text without parsing special tokens. (This is my understanding of
  `common_tokenize`'s default; it is **unverified** here.)
- If so, every GGUF row, including the anchor, fails the token check. `worker_llama.py:198-224` then skips its chat
  KL.
- `a_analyze` sets chat to "open" when the anchor has no chat KL, and "open" ranks below "fails"
  (`a_analyze.py:254-256,271`).
- I simulated this: condition 1 becomes "open", so the outcome is (iv), whatever the WikiText data say.
- For test F, `logits_to_ref.py` would build the chat reference from llama.cpp's tokens, so the MLX and MLXL3 rows
  would be refused.
- **Fix:**
  - Compare `llama-perplexity`'s token count for `chat.test.raw` against the Hugging Face count now.
  - If they differ, write the transcripts with plain-text role labels and no special tokens, or tokenise in the
    worker and pass token IDs.
  - Pre-specify that a text an engine cannot score is dropped for that engine, rather than making the verdict
    "open".

**N2. The ownership recorder overwrites D1 with D1b, and D3 with D4.**
- The runbook records D1b under `--task D1` (`test_d_runbook.md:79`) and D4 under `--task D3`
  (`test_d_runbook.md:149-150`).
- In `ownership.py:110`, the last note wins for each stack and task.
- Tested: llama.cpp with D1 "done" and then a D1b note "failed" shows **D1 failed**. MLXL3's D3 "done" followed by
  a D4 "failed" note shows **D3 failed**, with D4's 960 minutes and 900 lines added to D3.
- Step 2 of the main-stack rule ("complete D1, D2 and D3") reads this table. A D1b failure would therefore remove
  llama.cpp or mlx-lm from contention.
- The note for mlx-lm PR 1211 (`:151`) has no task, so it would also overwrite some slot.
- **Fix:** add D1b and D4 to `ownership.py` `TASKS` and record each under its own ID.

**N3. Test F can never change the decision.**
- F runs "only if test A leaves condition 1 open" (`PROTOCOL.md:47,177`).
- But condition 1 is met only by "holds". "Inconclusive", "open" and "fails" all lead to outcome (iv)
  (`PROTOCOL.md:102,241`).
- So whenever F runs, the outcome is already (iv). When A holds, F does not run, and condition 5 passes as
  "provisional".
- The $300 block therefore cannot affect the outcome, and "open" is still not one of the defined verdicts.
- **Fix:** decide what F is for:
  - Run F when A "holds", to confirm before committing effort.
  - Or let F settle an "inconclusive" A.
  - Map a_analyze's "open" (missing data or controls) explicitly.

**N4. Young open pull requests count in favour of condition 4.**
- Open PRs count "at their age so far" (`upstream_record.py:150-158`).
- The config-fix PR will be opened just before the decision (`f_plan.md` step 2). Its small age therefore enters
  the median as if it had merged that fast.
- That pulls the median toward 14 days or less, which favours MLXL3 and is the opposite of the protocol's own
  conflict-of-interest stance (`PROTOCOL.md:23-24`).
- **Fix:** an open PR younger than 14 days is "not yet known". Either wait for it, or count it as over 14.

**N5. E1's ALU ceiling rests on a parameter that is not fixed** (M6 above). Condition 3 decides between outcomes
(i)+(ii) and (ii), and it moves with `--ops-per-weight`. Fix the value from the shader before freezing.

**N6. NariQ is treated differently from SCP.**
- SCP EXL3 rows that need CUDA are kept out of the Mac decision (`PROTOCOL.md:36-37`, `a_analyze.py:126`).
- NariQ is measured "quality only if its Metal path does not run" (`PROTOCOL.md:34`), and `decision_curves` keeps
  `gguf-nariq` wherever it was measured.
- A trellis GGUF that cannot run on a Mac could then become "best other" and fail condition 1.
- **Fix:** apply the SCP rule to NariQ, or to any curve without a Mac engine.

**N7. D4's done-criterion cannot be evaluated as written.**
- It needs an exllamav3 perplexity for Hy-Memory-30B-A3B "from the cross-check machine" (`test_d_runbook.md:147`).
- `crosscheck_runbook.md` runs only the two Qwen3.8-27B rows.
- Add the row, or condition 2 cannot be scored.

Noted, but below the bar: the MoE check (`a_moe.json`) uses Stage 3 data the author has already seen. It passes
already: EXL3's KL interpolated at the GGUF's size is about 0.092, against 0.167. So it cannot downgrade anything.
Say so rather than presenting it as a pending check.

## 3. Updated recommendation: **minor revisions**

The revision is thorough:
- the size axis, the use of the 8-bit embeddings, the bracketing, the intervals, the non-inferiority test, the
  cross-check and controls, test F's reference and script, and the logging of post-hoc changes are all fixed in the
  code, not only in the text;
- the exllamav3 worker's CPU tests pass.

None of the remaining items needs a redesign. However, N1 to N4 can each flip an outcome, and must be fixed and
checked before the freeze:
- **N1:** check the chat-text tokenisation in llama.cpp.
- **N2:** separate D1b and D4 in the recorder.
- **N3:** make test F able to affect the decision.
- **N4:** stop young open PRs from counting toward condition 4.

The next tier of items should also be done before the freeze:
- **N5:** fix `--ops-per-weight`.
- **N6:** apply the CUDA-only rule to NariQ.
- **N7:** add Hy-Memory to the cross-check.
- **M3:** prompt identity and pinned `reasoning_effort` across servers.
- **M4:** control limit of 0.005, and a protocol and code that agree on what a failing control does.
- **M2:** assert window counts in the bootstrap.

The rest can be noted as limitations.
