# Review of `study/PROTOCOL.md`: Reviewer 1 (methods, measurement, statistics, reproducibility)

Reviewed: `study/PROTOCOL.md` at commit `4f5df86`, the scripts and data under `study/` and `eval/`, the earlier
stage write-ups in `results/`, and the git history of the protocol. Nothing was run on a Mac. I ran `a_analyze.py`
on synthetic inputs and simulated the McNemar power in a scratch directory. Repository files were not changed.
Anything I could not check is marked **unverified**.

## 1. Summary of the protocol

The author wants to decide whether to keep contributing to MLXL3 (EXL3 trellis quants on MLX, in Rust) or to move
to mlx-lm, llama.cpp or ik_llama.cpp. The ranked priorities are model access, ownership and then performance. A
"main stack" is picked by filtering on test C (share of 30 recent models each stack can run), then on test D (three
quantize, edit and patch tasks done on a 32 GB Air), then on test B (decode speed at 32k tokens, about 4 bits, on
an M5 Max). Whether to keep contributing depends on four conditions:
- (1) EXL3 needs at least 0.5 bpw less than the best other format to reach the KL of the `IQ3_XXS` GGUF on
  Qwen3.8-27B, and is not worse on paired task tests (test A).
- (2) Another engine reaches at least 1.5x MLXL3's effective bandwidth or prefill throughput (test E1).
- (3) The author's MLXL3 pull requests merge in a median of 14 days or less (test E2).
- (4) A 24-hour rented M3 Ultra run on Qwen3.5-397B "agrees" with (1) (test F).

Test C and part of E2 have already run. The rest is scripted but has not run.

## 2. Overall recommendation: **major revisions**

The question is well posed. The author has clearly tried to pre-commit: predictions, a deviations log, a model list
committed before any engine was checked, paired item-level tests, and pinned test F rows. The infrastructure reused
from Stages 1 to 3 also has good habits, such as token-identity checks and negative controls. However, the outcome
that matters most, condition 1, is not yet measured in a way that could support the decision:
- The 0.5 bpw threshold is about the same size as two format-specific size-accounting choices that the protocol
  makes asymmetrically. One is the 8-bit-embedding shift, worth about 0.40 bpw and only available in the author's
  fork. The other is file bytes versus bytes loaded.
- The interpolation returns "open", not "holds", when EXL3 is clearly better.
- The gap has no uncertainty estimate.
- The task tests run differently from what the protocol says, and they pass EXL3 by default because they have low
  power.

Several scripts do not do what the protocol says:
- Test E1 cannot read test B's output.
- Test B's llama.cpp memory figures are taken with mmap on.
- Task tests use a 3,072-token limit where the protocol says 12,288.
- Test F's KL anchor cannot be saved with the current code.

Two outcome-relevant redefinitions (the access share and test F) were made after test C was seen. Both are logged,
which is good, but their consequences are not stated. None of this is fatal, and all of it can be fixed before the
protocol is frozen. Adopting the protocol as it stands would produce a decision driven mainly by measurement
choices.

## 3. Major concerns

### M1. Size accounting decides condition 1, and it is applied asymmetrically

**Problem.** The gap is computed on "GiB of weights as loaded" (PROTOCOL.md §A). Three choices about that axis are
each about as large as the 0.5 bpw threshold.

1. **The 8-bit-embedding shift.** `a_analyze.py:94-102` shifts the whole EXL3 curve left by the saving measured on
   one pair, and `a_analyze.py:111` lets the shifted curve count as "best EXL3".
   - The saving is already known from Stage data: 10.04 GiB becomes 8.86 GiB for the 27B at 2.00 bpw
     (`results/raw/Qwen3.8-27B-exl3-2.00bpw*__mlxl3.json`).
   - That is 1.18 GiB, or **0.40 bpw** with `params_non_embedding = 25.4e9`. That is 80% of the threshold.
   - Loading that file needs the author's fork. The README says the 8-bit embedding loader is not upstream.
   - Other formats get no equivalent "best effort" re-pack. For example, `llama-quantize --token-embedding-type`
     or per-tensor overrides are not tried.
   - In my synthetic run with plausible KLs (`level` scenario), the plain EXL3 curve was 0.16 bpw *behind* the best
     GGUF curve. The shifted curve was 0.24 bpw *ahead*. The shift alone moved the result by 0.40 bpw.
2. **The code does not measure "as loaded".** `evallib.weights_bytes` (`eval/evallib.py:294-302`) sums the
   `.safetensors` and `.gguf` file bytes.
   - For the 27B EXL3 at 2.00 bpw, Stage 20 measured 10.04 GiB on disk but 9.24 GiB in memory after load
     (`results/experiments_fit.md` §20).
   - The EXL3 directory probably carries tensors that text generation does not use, such as a vision tower or MTP
     heads. The 35B had a 0.83 GiB vision tower (§2, §13). GGUF puts the vision tower in a separate mmproj file, and
     `mlx_lm.convert` drops it. Whether the 27B EXL3 files include vision or MTP weights is **unverified**, but
     the 0.8 GiB gap is measured.
   - That is about 0.27 bpw against EXL3. It works in the opposite direction to item 1 and is not handled at all.
3. **The bpw denominator is not fixed.**
   - `a_analyze.py:115` divides GiB, which include embeddings and the output head, by *non-embedding* parameters.
     `headroom.py`'s own example uses `--params 27.2e9`.
   - Switching between 25.4e9 and 27.2e9 changes every gap by 7%. A gap of 0.52 becomes 0.49.
   - The protocol never says which denominator is used.

**Why it matters.** Condition 1 is the hinge of the whole decision, because if it fails, the protocol says pivot.
Here the decision would depend on accounting conventions, and one of them depends on the author's own unmerged work.

**Fix.**
- Define size as the bytes of tensors that are used for text generation, read from tensor headers. Apply the same
  rule to every format: embedding, all blocks and the head; no vision tower; no MTP unless every engine uses it.
  Log the excluded tensors.
- Alternatively, report both file bytes and the measured resident footprint after load, and pick one before the
  data comes in.
- State the threshold in GiB at 27B (0.5 bpw is 1.48 GiB with 25.4e9 parameters), or fix the denominator.
- Make the decision on the **upstream** EXL3 curve. Report the q8emb curve as a sensitivity analysis.
  Alternatively, give every format the same freedom: one embedding/head re-pack per format with each format's own
  tool, as test D2 already does.
- Base the q8emb "costs no KL" check on a relative or noise-based margin, not on an absolute 0.005. At 3 bpw the KL
  may be about 0.03, so 0.005 would allow a 17% degradation.

### M2. The gap estimator gives "open" in exactly the case where EXL3 wins, gives no uncertainty, and the threshold is not justified

**Problem.**
- **No bracketing, no answer.** `gib_at` (`a_analyze.py:66-73`) returns `None` for any target outside a curve's
  measured KL range.
  - Tier 1 has EXL3 only at 2.50, 3.00 and 3.50. If EXL3 at 2.50 already beats the `IQ3_XXS` KL, EXL3 gets no
    figure, and the verdict becomes "open: the IQ3_XXS-level gap could not be computed yet"
    (`a_analyze.py:136-137`).
  - I reproduced this with synthetic data. With the tier-2 `exl3-2.00` row added, the same data gives
    "holds, gap 0.53".
  - So tier 1 cannot decide condition 1 in the scenario the predictions expect, which contradicts "The decision is
    made on tier 1" (§A, Tiers).
- **Asymmetry.** A competitor curve that does not bracket the target is silently dropped from "best other". A
  non-bracketing EXL3 curve blocks the whole verdict.
- **The trellis-GGUF curve can never count in tier 1.** `gguf-kt` has a single tier-1 row (`ik-IQ3_KT`), and a
  one-point curve almost never gives a figure. This is the curve the "pivot" outcome would build on (ik_llama.cpp
  trellis types).
- **No uncertainty.** The gap is a point estimate built from two interpolations and a minimum over four or five
  curves.
  - The workers save only summary KL statistics (`evallib.summarize_kld`), so no confidence interval can be
    computed afterwards.
  - Taking the minimum across curves on the "other" side, and across exl3 and exl3-q8emb on the EXL3 side, adds a
    selection bias that is never quantified.
- **Threshold.** The protocol does not explain why 0.5 bpw. It does not tie it to a consequence, such as a
  next-larger model fitting in 256 GB, or say how the threshold compares with the gap's standard error.
- **Code KL.** KL on code is measured (`run_a.py:295-297`) but never used, and nothing says what happens if WikiText
  and code disagree. This is a researcher degree of freedom for the blog post.

**Fix.**
- Make tier 1 include at least one row on each side of the target for every curve: add `exl3-2.00` and one more KT
  row (`ik-IQ2_KT` or `ik-IQ4_KT`).
- Alternatively, pre-specify a bounded extrapolation rule, for example the log-linear slope of the nearest two
  points, used up to 0.5 bpw beyond the range and flagged in the output.
- Pre-specify what "open" leads to.
- Save per-window KL means, or per-token KL as `.npy`, in every worker.
- Compute a paired bootstrap over the 16 windows of the whole pipeline (Pareto, interpolation, min-over-curves).
  Pre-register the rule as "lower 90% bound of the gap ≥ X" or "point estimate ≥ X and lower bound > 0".
- Justify X in units the author cares about.
- State whether condition 1 must also hold on code KL.

### M3. The task tests do not run as specified, are not size-matched, and treat low power as a pass

**Problem.**
- **Reply limit.** The protocol says "12,288-token reply limit" (§A). `run_a.py:311-312` calls `task_gate.py`
  without `--retry` or `GATE_TOKENS`, so HumanEval runs with **3,072** tokens and MMLU with 4,096
  (`eval/task_gate.py:115,171`). Thinking is on.
  - Stage 15 showed that greedy thinking loops dominate low-bit HumanEval failures: 31 of 164 stuck for one EXL3
    quant against 11 for the GGUF.
  - Truncation at 3,072 tokens will mostly measure verbosity and looping.
- **Infrastructure errors count as model failures, permanently.** In `Server.chat` (`task_gate.py:67-71`), any
  exception, including the 900 s timeout, becomes an empty answer, which is scored as a fail. `skip()`
  (`task_gate.py:92-93`) never retries it unless `--retry` is given.
  - A slow engine (at about 20 tok/s, 12,288 tokens is over 600 s) or a server crash therefore lowers that engine's
    score.
- **Sizes are not matched.** The tier-1 task rows were chosen from `approx_gib`, but the EXL3 estimates are about
  1.7 GiB too low. The manifest says 8.3 GiB for `exl3-2.00`; the measured size is 10.04.
  - By extrapolation (**unverified**, but it follows from the measured 2.00 size and 2.96 GiB per bpw), `exl3-3.00`
    is about 13.0 GiB against 11.47 GiB for `gguf-IQ3_XXS`. That gives EXL3 roughly 0.5 bpw more, which is the size
    of the effect under test.
  - The row nearest `IQ3_XXS` in size is `exl3-2.50`.
  - `a_analyze.py:127-133` compares every EXL3 task row with every other task row, whatever their sizes, so
    "at matched GiB" (condition 1) is not implemented.
  - The q8emb curve, which carries the KL decision, gets no task check at all.
- **Power.** I simulated the exact McNemar test at the planned sizes (`power.py`; base discordance 4 to 10%).
  - HumanEval (164 items) detects a real 5-point EXL3 deficit only 31 to 49% of the time. It detects a 3-point
    deficit 14 to 21% of the time.
  - MMLU (150) is similar.
  - The author's own data show 14% discordance between near-identical models on MMLU (21 of 150, §15). So in
    practice, power is at the lower end of that range.
  - "No detected difference" passes condition 1, so the low power favours keeping MLXL3.
  - The test F subset of 40 problems has under 20% power even for a 10-point deficit.
- **Multiplicity.** With 4 rows × 2 tasks, there are 8 one-sided chances to flag "worse", with no correction.
- **Which task tests count.** It is unclear whether "task test" includes `gate_long` and needles. The protocol lists
  them, but `a_analyze` ignores them.
- **Engines confounded with formats.** Each format is served by a different server with a different chat template:
  - MLXL3 has its own native template.
  - llama.cpp uses the GGUF's Jinja template.
  - mlx-lm uses the tokenizer's template.
  - Qwen3.8's template takes `reasoning_effort` (default `xhigh`), and the MLXL3 server rejects that field
    (§20).

  None of these settings are fixed or recorded. `GATE_BODY` is not written to the output JSON either.

**Fix.**
- Pass `--retry 12288`, or set `GATE_TOKENS=12288`, and record the limit and `GATE_BODY` in each gate file.
- Separate errors and timeouts from failures. Rerun them, and abort the row if more than a few remain.
- Set the HTTP timeout from the token limit and the slowest expected decode speed.
- Pick task rows by measured size after the KL step, or run tasks on the rows nearest the matched-KL point.
- Replace "not significantly worse" with a **non-inferiority** rule: for example, the upper bound of the one-sided
  95% CI of (other − EXL3) pass rate is below 5 points, using a paired difference with Newcombe or bootstrap
  intervals.
- Pool HumanEval and MMLU, or apply Holm across comparisons.
- Before any task run, verify that prompts are identical across servers by rendering one conversation in each and
  comparing token counts, as §18 already did for AppWorld. Pin `reasoning_effort` and the thinking settings.
- Run bf16 against bf16 on two servers as a positive control for engine-induced discordance.

### M4. KL measurements cannot separate format from engine, and lack positive controls and validity checks

**Problem.**
- **Engine errors count against the format.** EXL3 is only measured through MLXL3, a young reimplementation. Any
  MLXL3 numerical error shows up as "EXL3 is worse".
- **The noise floor is borrowed.** The "cross-runtime noise floor from Stage 1" (§A Noise rules) is one comparison:
  an F16 GGUF against bf16 MLX on a 1B model. It gave KL −0.0003; the negative value shows the precision limit.
  There is no floor for the MLXL3 path, which uses fp16 logits printed as JSON (`worker_mlxl3.py:85-104`), for
  the MLX quantized path, or for the 27B.
- **Machines are mixed within curves.** The reference is computed on the M5 Max. Most rows run on the Air, and some
  rows of the same curves run on the M5 Max. MLXL3 uses different kernels on M5 and on M1 to M4 (§What runs where).
  The Air's chip is **unverified**. The protocol has a cross-hardware rule for CUDA against Mac, but not for Air
  against M5 Max.
- **No validity checks.**
  - `worker_llama.py:198-224` silently skips KL when the GGUF tokenization differs from the reference. The row then
    disappears from `a_analyze` (`a_analyze.py:48-50`), possibly including an anchor. Tokenization is more likely to
    differ on the code text.
  - `a_analyze.load_points` does not check that `kld.ref` is the manifest's reference, that `kld_tokens` = 16,368,
    that `tokens_match_reference` is true, or that the load check was "sane".
  - `run_a.py:291` skips a row whenever a `kld` section exists, even one computed against a different reference.
    Earlier-stage files share the same result paths, for example `Qwen3.8-27B-exl3-2.00bpw__mlxl3.json`.

**Fix.**
- Add outcome-neutral positive controls to tier 1:
  - a near-lossless row in each engine (`gguf-Q8_0`, `mlx-8bit`, and an EXL3 8.00 bpw or 6.00 bpw row through
    MLXL3), each expected to reach KL < 0.005;
  - one EXL3 row run in both MLXL3 and exllamav3 on CUDA, using the protocol's own cross-hardware rule, so that
    MLXL3's error is measured separately from the format's;
  - one row run on both the Air and the M5 Max.
- Make `a_analyze` fail loudly on a missing row, a wrong reference, a token mismatch or a missing anchor, rather
  than skipping it.
- Make `run_a` check `kld.ref` before skipping a row.
- Re-run the Stage 3 negative controls (`eval/controls.py`) on the 27B reference.

### M5. Test B (speed and memory) does not implement several of its stated controls, and one memory measure is invalid

**Problem.**
- **llama.cpp memory with mmap on.** `speed_b.py:134` starts servers through `task_gate.Server`, which runs
  llama.cpp *with mmap* (`task_gate.py:41`). The author's own `worker_llama.py:256-258` notes that mmap'd weights
  are invisible to the footprint counter, "which would make GGUF look almost free". Test B's llama.cpp and
  ik_llama.cpp peak and loaded memory are therefore not comparable with the other engines.
- **Thermal control missing.**
  - There is no `powermetrics` logging and no cool-down to a fixed temperature. There is only a fixed sleep before
    each row (`speed_b.py:131-132`), although the protocol requires both (§B).
  - Prompt lengths always run in the order 1k, 8k, 32k within a row, and rows always run in the `B_ROWS` order.
    So the 32k figures, which the decision uses, are always taken when the chip is hottest. That order is the same
    for every engine, but the engines' heat load is not.
- **Missing pieces.** "Memory the process cannot give back", `mx.set_cache_limit` for mlx-lm and the speculative
  decoding rows are not implemented.
- **Step 3 compares rows of different sizes.** Decision rule step 3 compares "about 4 bits" rows whose sizes differ
  by up to 20% (`mlx-4bit` about 13.3 GiB against `gguf-Q4_K_M` 16.24 GiB). Decode is bandwidth-bound, so this
  difference is about the size of the 15% tie band in step 4.
- **Server settings not fixed.** The protocol does not say whether each server runs with its defaults or tuned
  settings: KV-cache precision, batch and ubatch, flash attention.
- **Engine versions not pinned.** For example, `worker_llama.py:31` defaults to b12359 and `task_gate.py:40`
  to b12608. Stage 3 showed a 14% decode difference between llama.cpp builds.
- **Reasoning output.** If a server streams thinking under a field other than `content`, `reasoning_content` or
  `reasoning`, then TTFT includes the thinking time and decode speed is inflated (`speed_b.py:100-110`). This is
  **unverified** for the MLXL3 server.
- **The outer-loop test cannot answer its question.** It compares a 4 bpw EXL3 file with a 4-bit MLX affine file,
  so the kernels and formats differ. The "share of each token's time in GPU work against host-side work" is not
  measured at all.

**Fix.**
- Use `--load-mode none` (no mmap) for memory rows, or measure memory in a separate pass.
- Log `powermetrics`. Cool down to a threshold temperature, not for a fixed time. Randomise or alternate row order
  and prompt-length order. Record the temperature at the start of every request.
- In step 3, compare decode at matched size or matched KL. At minimum, report GB/s next to tok/s.
- Pin and record every engine's commit and build flags in each result line.
- Validate the speed harness against each engine's own reported timings (llama.cpp's `timings`, MLXL3's stats
  line).
- For the outer-loop question, use the same format in both engines if MLXL3 can load MLX affine weights.
  Otherwise use Metal command-buffer GPU timestamps, or Instruments' Metal System Trace, to split GPU and host time
  per token.

### M6. Test E1 cannot be computed from test B as written, and condition 2 measures the wrong thing

**Problem.**
- **Wrong input data.**
  - The protocol says E1 uses "test B's rows of the dense 27B at 512 tokens". Test B has no 512-token prompt
    (`speed_b.py:40`) and writes `b_speed.jsonl` with a `by_prompt` schema.
  - `headroom.py compute` instead reads `results/raw/*.json` `speed` sections (`headroom.py:119-135`), which come
    from `run_eval.py`'s speed test.
  - `run_a.py` never runs that test; it uses `--tests load,ppl`.
  - That test also uses three different harnesses: MLXL3's CLI with a model reload and early EOS stops, PonyExl3's
    decode loop for "mlx-lm" (`worker_mlx.py:50-61`), and llama-server `/completion` with `ignore_eos`.
- **Bit-width groups are fragile.** `bits_group` (`headroom.py:111-112`) bins by bpw derived from `--params`, which
  the protocol does not fix.
  - With 25.4e9, `gguf-Q4_K_M` (16.24 GiB, minus an embedding of roughly 0.7 GiB) works out at about 5.3 bpw. It
    would fall into the "~6" group alongside `exl3-6.00` and out of the "~4" group (**unverified**: the embedding
    size is estimated).
  - Vision tensors are counted as bytes read per token (`headroom.py:84,124-129`).
- **Construct validity.**
  - Headroom = best other engine's GB/s ÷ MLXL3's. Trellis decoding uses more arithmetic per byte than Q4_K or MLX
    affine, so a 1.5x ratio may reflect format cost rather than slack in MLXL3's kernels.
  - Condition 2 is met *more easily the slower MLXL3 is*, and nothing shows that the gap can be closed.
  - "At least 1.5x at batch 1 or at batch 512" across any of three or four groups gives six to eight chances to
    pass.

**Fix.**
- Pick one data source. Either add a 512-token prompt to `speed_b.py` and make `headroom.py` read
  `b_speed.jsonl`, or say explicitly that E1 uses `run_eval.py` speed with the three harnesses, and run it.
- Fix the parameter count and assign groups from the manifest's nominal labels, not derived bpw.
- Make the comparator a trellis implementation: ik_llama.cpp `IQ*_KT` on Metal, if it runs, and exllamav3 on CUDA
  as a fraction of that GPU's bandwidth. Define condition 2 as "a trellis implementation reaches at least 1.5x
  MLXL3's share of bandwidth at the ~2-3 bpw group", in one pre-named group and one batch size.

### M7. Decisions made after seeing data, and gaps in the decision rule

**Problem.**
- **The access redefinition changed step 1's outcome.**
  - Under the first definition (main branch), the shares are llama.cpp 90%, mlx-lm 57% and MLXL3 30%
    (`results/access.json`). Only llama.cpp passes step 1.
  - Under the redefinition made seven minutes after the check (git `5155e91` at 18:06, then `fb76d11` at 18:13),
    the shares are 97%, 90% and 30%, and mlx-lm becomes eligible.
  - The change is logged, but neither the log nor the post plan says it changed which stacks reach step 2.
- **"Anywhere" uses different evidence for different stacks.**
  - For GGUF and MLX, the share is simply "a quant in the format is published". The same `*_quant_published`
    counts appear in `access.json`.
  - For EXL3, published quants for unsupported architectures were checked and excluded.
  - ik_llama.cpp has no "anywhere" share at all (`results/test_c_access.md`), even though step 1 applies to every
    stack.
  - Nothing was loaded, although the protocol says "that the stack's engine runs on a Mac".
- **Test F was redefined after test C.** The original draft said: "the largest MoE that fits the Studio only at 2
  to 3 bits … KL against a bf16 reference made on vast.ai" (`bb5f4df`). The current version uses the largest model
  MLXL3 runs, which fits at about 4 bits, with KL against a GGUF anchor. The question F answers has changed, and
  the new anchor favours GGUF rows (see M8).
- **E2 part one ran before the freeze but is not logged.** The deviations log says "Tests A, B, D, E and F have
  not run", but `study/results/test_e_upstream.md` and `e2_history.json` were committed in `04aabdf`.
- **The freeze condition can no longer be met.** It requires that no file in `study/results/` exists yet, and some
  already do.
- **Condition 3.** It is computed only over *merged* PRs (`upstream_record.py:147`), so rejected or still-open PRs
  are left out. The sample is about three PRs whose outcome the author already knows (the README says 198, 222 and
  223 are upstream). The q8emb loader, which condition 1 relies on, is not upstream and is not counted.
- **Conditions 1 and 4 have gaps.**
  - The protocol says F runs "only if test A leaves condition 1 open", but `a_analyze` uses "open" to mean "not
    computable". So it is undefined whether F runs when the verdict is "holds".
  - Condition 4 passes automatically when F has not run.
  - "Agrees with condition 1" has no operational definition for F, which has no bf16 reference, no matched-KL
    interpolation and no gap.

**Fix.**
- Before freezing, list every result already seen (C, E2 part one, Stage 1-3 data on the 27B), and change the
  freeze condition to "no result of A, B, D, E1, E2 part two or F".
- Report step 1 under both access definitions in the post. If they disagree, say so in the headline.
- Apply one standard of evidence for "anywhere": a quant plus a named PR or fork that runs on Metal, with a spot
  load of three to five small models per stack. Add ik_llama.cpp's share.
- For condition 3, count unmerged PRs as censored: report time-to-merge as a Kaplan-Meier median, or count PRs open
  longer than 14 days as failures. Include the q8emb loader PR, or state that none was opened.
- Replace "open" with explicit branches: holds, fails, undetermined (with the action for each). Write "agrees" as
  a numeric rule.

### M8. Test F's quality measure is biased and its pipeline does not exist yet

**Problem.**
- **Biased anchor.** KL against a 4.4 bpw `IQ4_XS` GGUF (`f_rows.json`) is not KL against the truth. GGUF rows made
  with the same quantizer family, and possibly the same imatrix, share error structure with the anchor, so they
  will look closer to it than EXL3 or MLX rows at equal true error. The notes already admit the anchor is only
  0.4 bpw above the 4-bit rows.
- **The code cannot save a GGUF anchor.** `--save-ref` is only honoured for the `mlx` runtime
  (`run_eval.py:63`), so a llama.cpp anchor cannot be saved as a reference today.
- **No run script.** The resumable, pushing script described in §F does not exist in the repository.
- **Rows not matched for tasks.**
  - The task rows differ in size: MLX 119.7 GiB against 137-142 GiB for the others.
  - The fixed 40-problem subset is not specified.
  - The settings differ from test A: an 8,192-token limit against 12,288 or 3,072.
- **Time budget.** The 14-hour plan has to absorb several large model loads per row from EBS, because each test is
  its own process. The rehearsal on a 35B model on local SSD will not reveal EBS throughput limits
  (**unverified**).

**Fix.**
- Compute a bf16 reference on vast.ai. The protocol already allows public models and data there, and the reference
  could be stored as top-k log-probs. Apply the cross-hardware rule.
- Failing that, use two anchors from different families, such as a GGUF Q4/Q5 and an EXL3 at 5 or 6 bpw, and
  require the conclusion to hold against both.
- Write and rehearse the F script, including saving a reference from llama.cpp, before buying the block.
- Name the 40 problems now.
- Match task rows by size.
- Treat F's task comparison as descriptive only; it cannot test anything at n = 40.

## 4. Minor concerns

1. **Reproducibility of inputs.** The sources in `a_manifest.json` are branch names (`@2.50bpw`) and file names
   without commits. The bf16 source has no revision. Unsloth and bartowski often re-upload GGUFs. Pin revision
   SHAs and record SHA-256s for every row, as `f_rows.json` plans for F.
2. **No engine versions in raw results.** The JSON files from `run_eval.py` and `task_gate.py` record no engine
   commit or build. Add them to `save_section` and the gate header.
3. **`run_a.py` machine filter.** `run_a.py tasks --tier 1 --machine m5max` runs nothing: every tier-1 task row has
   `"machine": "air"` (`a_manifest.json`), but the latest protocol commit moves task tests to the M5 Max. Separate
   the KL machine from the task machine.
4. **ik_llama.cpp rows are not reproducible as specified.**
   - The ik rows write to `d1/27b-IQ*_KT.gguf`, and test D1 writes `d1/27b-IQ4_KT.gguf` *without* an imatrix
     (`test_d_runbook.md:57-58`). Whichever runs first fills the path, and `run_a.py` uses whatever is there.
   - The imatrix source is unspecified (`<imatrix>`).
   - The runbook deletes the bf16 GGUF after D1, so the KT rows cannot be made afterwards.
   - Whether ik_llama.cpp accepts the flags `worker_llama.py` and `task_gate.py` pass (`-fit off`,
     `--load-mode none`, `--save-all-logits`) and its logits format is **unverified**, as is whether the KT types
     run on Metal.
   - The CUDA fallback has no script.
5. **Code sample.** The first 32,768 tokens are scored from the start of a 368,504-character file. At about 3.5 to
   4 characters per token (**unverified**), that is mostly `argparse.py` (102,970 characters) plus part of
   `dataclasses.py`.
   - CPython's standard library is almost certainly memorised by the model, which distorts KL.
   - Spread the windows across the file, and prefer code written after the model's cutoff.
   - Record the SHA-256 in the protocol.
6. **No noise threshold is applied to the decision.** "Twice the noise floor or 0.005" is only used for the q8emb
   check. A relative or bootstrap-based threshold would be more meaningful at low KL (see M1 and M2).
7. **MMLU parsing.** `re.findall(r"\b([ABCD])\b")` takes the *last* standalone A to D, so an answer such as
   "B. A function of …" is scored as A (`task_gate.py:172-173`). Parse "Answer: X" or the first letter on its own.
8. **Partial item sets.** `mcnemar` compares the intersection of items (`a_analyze.py:77`), so a partial gate file
   gives a smaller test silently. Require complete item sets.
9. **Missing 8 bpw EXL3 row.** The protocol says "2, 2.5, 3, 4, 5, 6 and 8" bpw per stack, but the manifest has no
   EXL3 8.00 row. "DWQ variants if the installed mlx-lm offers them" is an open choice; decide now.
10. **Q4_K_M anchor.** It is in tier 1, but no other curve has tier-1 rows near 16 GiB, so it cannot produce a gap
    at tier 1. Either relabel it as descriptive or add bracketing rows.
11. **Test D.**
    - D3 only checks that the model loads and prints 8 tokens.
    - For llama.cpp it only *converts* (`test_d_runbook.md:112-115`); it never runs.
    - Removing `tie_word_embeddings` could make an engine silently tie the embeddings and produce wrong output while
      still "loading". Require a correctness check, for example the same next-token log-probs as the unmodified
      checkpoint on a short prompt.
    - D3 was chosen *because* MLXL3 failed it, and the fix may already be upstream (PR 222/223). Say which.
    - D2's EXL3 part reuses work the author has already done, so the lines and minutes are not comparable.
12. **E2 history.** Authors are counted by name, so aliases (`0xZKnw` and `ZK`) and bots (`Codex`, `Claude`,
    `copilot`) count as people. "Number of people with merged commits" needs de-duplication.
13. **Test C details.**
    - MLXL3's median days to a quant is computed over all 18 models with EXL3 quants, including the 10 it cannot
      run.
    - Two models have 0.0 B parameters from broken metadata, which affects rules 6 and 7.
    - 10 of 30 models are Qwen 3.5-family fine-tunes; also report the share by architecture.
14. **Speed prompts.** They use an unseeded `random.randrange` (`speed_b.py:73`). Seed it so the prompts can be
    reproduced.
15. **Air feasibility.** A 2,048 × 248k fp32 logits tensor, plus its log-softmax, is about 4 GB per window in
    `worker_mlx`. That is on top of a model of up to about 20 GiB on a 32 GB Air. The protocol also does not budget
    MLXL3's JSON forward path, which took 24 minutes per WikiText pass on the M5 Max (§20). It will be several times
    slower on the Air.

## 5. Additional data or checks needed

- **Per-window KL** for every row, with a bootstrap CI for the gap and the decision written against that CI (M2).
- **A size audit table** listing every row's tensors by group (embedding, head, blocks, vision, MTP, other) from
  file headers, with file bytes, counted bytes and resident footprint after load (M1).
- **Positive and negative controls** in tier 1: near-lossless rows per engine; one EXL3 row in exllamav3 on CUDA
  against MLXL3; one row on both the Air and the M5 Max; the Stage 3 negative controls on the new reference (M4).
- **A prompt-identity check** across the three servers, plus a bf16-vs-bf16 task-discordance baseline on two
  servers (M3).
- **A non-inferiority margin and power statement** for the task tests (M3).
- **Thermal logs** (`powermetrics`) for test B, and **no-mmap memory** for llama.cpp (M5).
- **A trellis comparator** for E1 (ik_llama.cpp KT on Metal, and exllamav3's share of bandwidth) (M6).
- **Pinned revisions, SHA-256s and engine commits** for every row (minor 1-2).
- **Spot loads** of three to five models per stack for test C's "anywhere" claim, and ik_llama.cpp's share (M7).
- **A bf16 or two-family reference** for test F, and a written, rehearsed F script (M8).

## 6. Conflicts of interest and risks of bias

- **The author has a stake in the outcome.** The author contributes to MLXL3, maintains a fork, and publishes
  EXL3-based models built on that fork. The README promotes them. That creates both an interest in EXL3 doing well
  and a sunk cost. The results will also be a public blog post. The author runs every test unblinded and
  self-reports test D's effort.
- **Choices that favour keeping MLXL3:**
  - The q8emb shift, the author's own unmerged work, counts in the best EXL3 curve (M1).
  - The EXL3 task row is about 1.5 GiB larger than its comparators (M3).
  - Low task-test power passes condition 1 by default (M3).
  - Condition 2 is easier to meet the slower MLXL3 is, and gets six to eight chances (M6).
  - Condition 3 excludes unmerged PRs, and its outcome is already known (M7).
  - Condition 4 passes automatically if F does not run (M7).
- **Choices that work against EXL3 or MLXL3:**
  - Unused vision or MTP tensors in EXL3 files are counted in size (M1).
  - MLXL3 implementation errors are attributed to the format (M4).
  - Test F uses a GGUF anchor (M8).
  - D3 is drawn from a known MLXL3 failure (minor 11).
  - Fork-based access is assumed for GGUF and MLX but checked for EXL3 (M7).
- **Overall.** The biases do not all point the same way, which is reassuring about intent. But the decision then
  depends on how they happen to net out, which is the opposite of what a pre-registered rule is for. The fix is
  symmetry: the same size rule, the same "best effort" allowance and the same standard of evidence for every
  stack.

## 7. What is done well

- The question, the priorities and the decision rule are written down before most results. The rule has
  explicitly named outcomes, including the ones the author does not expect.
- The predictions section is an unusually honest commitment for an engineering study.
- The deviations log records post-hoc changes plainly, including a bug that flipped every mlx-lm row.
- Test C's list was committed before the engines were checked (git `c017989` before `5155e91`), and the rule is in
  code.
- The KL pipeline from earlier stages enforces identical token windows across runtimes (`tokens_sha`,
  `tokens_match_reference`), and Stage 3 has real negative controls.
- The task tests are scored automatically, per item and paired, and the exact McNemar test is implemented
  correctly.
- Test F has its rows, budget and stop rule fixed before any download, with a plan to record SHA-256s and push
  results row by row.
- Resumable runners, one JSON per row, and the earlier stages' documented pitfalls (mmap, BOS, allocator cache)
  make the study easy to audit.
