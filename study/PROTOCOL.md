# Study protocol: which engine to build on, on a Mac

Status: **frozen on 2026-12-01**, after two rounds of independent review (`study/reviews/`) and two pre-freeze passes
on the M5 Max (`study/results/prefreeze_checks.md`, `prefreeze_checks_2.md`, `prefreeze_closeout.md`). No KL of any
quant and no result of tests A, B, D, E1 or F existed at the freeze. Every later change goes in the deviations log at
the end, with the date and the reason.

## The question

Where should my time go: keep helping develop MLXL3, put trellis quantization somewhere else, or drop it and work
on the main stack directly?

A Mac Studio with 256 GB arrives in March 2027. Until then the machines are a 32 GB MacBook Air, a 128 GB M5 Max
used overnight, short rentals of Linux machines (NVIDIA GPUs, or big-memory CPUs), and at most one 24-hour rental
of an AWS M3 Ultra Mac with 256 GB.

My priorities, in order:

1. **Access.** The models I want run on my Mac, soon after they are released. Needing a pull request or fork to run
   a model is fine, as long as performance and ownership hold.
2. **Ownership.** I can quantize, edit and patch models and the engine myself, on my own machine.
3. **Performance.** Speed and memory on the hardware I own, for agent-shaped work: long prompts, moderate replies.

**Conflict of interest.** I contribute to MLXL3 and publish models that depend on it. Where the rule below has to
break a tie or settle an inconclusive result, it goes against continuing on MLXL3, the option I have a stake in.

## What is being compared

| Stack | Engine | Formats |
|---|---|---|
| MLXL3 | MLXL3 (MLX and Metal, Rust) | EXL3: turboderp's plain and self-calibrated (`SC_*`) quants |
| MLX | mlx-lm (MLX, Python) | MLX affine, mixed precision, DWQ (group sizes 64 and 32) |
| llama.cpp | llama.cpp, Metal backend | GGUF: bartowski and unsloth quants, GSQ-RCO |
| ik_llama.cpp | ik_llama.cpp | GGUF with ik's trellis (`_KT`) and `_KS` types |
| NariQ | nari-llama.cpp (fork) | trellis-coded GGUF; quality only if its Metal path does not run |

EXL3 quants that MLXL3 cannot load (turboderp's `SCP_*`, which use fractional bit widths) are measured in exllamav3
on an NVIDIA GPU and reported as "EXL3, needs a CUDA engine". They are not part of the Mac decision.

## What runs where

| Machine | Used for | Not used for |
|---|---|---|
| 32 GB Air | Test A rows up to about 20 GiB, test B small rows, test D | Sustained speed (no fan); speed compared only with other Air rows |
| 128 GB M5 Max, overnight | bf16 references, the chat text, self-made quants (ik `_KS`, DWQ), test A's task tests, test B, test F's rehearsal | Anything needing days at a stretch |
| Rented NVIDIA GPU (Linux, x86) | The EXL3 format-vs-engine cross-check, the `SCP` curve, D4's reference, making the ik `_KT` quants (ik_llama.cpp refuses trellis quantization on Apple Silicon; the files are scored on the Mac) | Any speed or memory figure |
| Rented big-memory CPU (Linux) | Test F's Q8_0 reference | Anything else |
| AWS `mac-m3ultra.metal` (M3 Ultra, 256 GiB) | Test F, one 24-hour block at most, only if test A leaves condition 1 open | Speed that stands for the M5 Studio |
| 256 GB Studio, March | Test F again, test B on the machine I keep | |

**The AWS Mac is an M3 Ultra, not an M5.** MLXL3 uses an M5-only path for EXL3 on macOS 26.3 and a portable path on
M1 to M4 (MLXL3 `docs/operations/memory-hardware/apple-silicon-stability-20261030.md`). M3 Ultra speeds are reported
as such and never compared with M5 rows.

**Rented Linux machines belong to strangers.** Only public models and data go on them, and no token with write
access.

## Engines, pinned

Built on the M5 Max on 2026-11-30 (`study/results/prefreeze_engines.md`); the Air uses the same commits.

| Engine | Commit | Notes |
|---|---|---|
| MLXL3 | EnriqueGalindo/mlxl3 `f8cb3ff4` (`fix/qwen35-config-layout`), engine 2.0.39, MLX 0.32.2 | the config-layout fix test F needs |
| llama.cpp | ggml-org `779b413a` | |
| ik_llama.cpp | `9513b3d4` (2026-11-12) | the last commit that runs Qwen 3.5-family models on Metal; `59ca6298` and later give garbage (`prefreeze_ik_metal_bisect.md`); not yet reported upstream. |
| mlx-lm | 0.32.2, with mlx 0.32.4 | in the PonyExl3 environment the earlier stages used |
| exllamav3 | v1.6.7, `8c593e4` | NVIDIA only |
| NariQ fork | nari-labs/nari-llama.cpp `2644f7de` (branch `nariq/b12431`, 2026-11-25) | six commits after the release the model card names (`b12431-nariv0`, `9d5c990a`). The release aborts on this Mac's Metal, in its own `test-trellis MTL0` too; `2644f7de` passes that test and runs `nariq-3.0` with every layer on Metal (`prefreeze_checks_2.md`). |

`MLXL3_BIN`, `LLAMA_DIR`, `IK_LLAMA_DIR` and `NARIQ_DIR` are always set; the scripts' defaults are not used.
llama.cpp-family flags that differ between builds are set per engine by `study/run_a.py` and `study/speed_b.py`,
and each was checked by starting that engine's server (`prefreeze_checks_2.md`):

| | llama.cpp `779b413` | NariQ fork `2644f7de` | ik_llama.cpp `9513b3d4` |
|---|---|---|---|
| Fit to memory off | `-fit off` | `-fit off` | no such flag; none given |
| mmap off | `--load-mode none` | `--load-mode none` | `--no-mmap` |
| Flash attention on | `-fa on` | `-fa on` | `-fa on` |
| The model's own chat template | default | default | `--jinja` |
| `llama-perplexity` | `--no-escape` | `--no-escape` | `--no-escape` |

Every `llama-perplexity` run reads the text with escape processing off. Every ik row in test B records how many
layers the server put on Metal; a row without all of them there is not a Metal measurement.

Building the NariQ fork: as its `nariq/README-metal.md` says (`-DGGML_METAL=ON -DGGML_CUDA=OFF
-DLLAMA_BUILD_TESTS=ON`), with `HF_UI_VERSION=b12431` set when the clone is shallow. A `--depth 1` clone has build
number 1, the web-UI assets for it do not exist, and the fork's asset check then fails the whole build.

## Tests

### A. Quality at equal size (decides condition 1)

**Model:** Qwen3.8-27B (dense), with a consistency check on Qwen3.6-35B-A3B (mixture of experts, `study/a_moe.json`,
from Stage 3's measurements).

**Rows:** `study/a_manifest.json`, built by `study/build_a_manifest.py`. The rule is the best published quant of
each family at each size, plus what I can make on owned hardware, for every family. Every published row is pinned
to a Hugging Face commit.

The self-made ik_llama.cpp rows start from published, pinned inputs (`made_inputs` in the manifest): the bf16 GGUF
and the importance matrix bartowski publishes beside the anchor, at the anchor's commit. They then differ from the
`gguf` curve in the quantizer only. The imatrix is converted to ik's format with ik's own script.

**Size axis:** the bytes of the tensors used for text generation (`study/sizes.py`), read from file headers. The
vision tower and multi-token-prediction heads are left out, because no engine loads them for text. Bits per weight
divide by one fixed count: 25,624,600,064 parameters, which is Qwen3.8-27B's text tensors without the input embedding.

**Quality:** KL against the bf16 model, scored on two texts:
- WikiText-2: 16 windows of 2,048 tokens, second half scored.
- Chat transcripts written by the bf16 model itself: 12 windows. The prompts are fixed in `study/chat_prompts.json`
  and the text comes from `study/make_chat_text.py`: sampled with the model's recommended settings and one seed per
  prompt, up to 800 tokens a reply. The committed `eval/chat.test.raw` has 25,499 tokens (SHA-256 `4580b55d…7a33e995`);
  the 12 windows cover 38 of the 40 exchanges, and the bf16 model's own perplexity on it is 1.73 (top-1 84%).

Per-window means are kept for intervals. Perplexity and top-1 agreement are reported beside KL.

**Controls (outcome-neutral):** every engine that a decision curve uses has an 8-bit-class control row: `Q8_0` in
llama.cpp, ik_llama.cpp and the NariQ fork, MLX 8-bit, and EXL3 6.0 bpw. Each control's mean KL must be at most
0.01 on both texts. An engine without a passing control is left out of the decision and listed; if that leaves no
EXL3 curve or no other curve, the verdict is "open". A curve with WikiText KL but no chat KL makes the chat verdict
"open"; it is never dropped silently.

**Machines:** the anchor is measured on both the Air and the M5 Max (`run_a.py machinecheck`); the two KL values must
agree within 0.005, or rows from the two machines are not mixed on one curve until the cause is found.

**Format vs engine:** `exl3-3.00` is also run in exllamav3 on an NVIDIA GPU (`study/crosscheck_runbook.md`). If its
KL differs from MLXL3's by more than 0.005, the report says that part of EXL3's KL on the Mac comes from MLXL3, not
from the format.

**Decision points (two, since 2026-12-03):** the KL of bartowski's `IQ3_XXS` (about 3.6 bits per weight without
the embedding; the "q3" point) and the KL of bartowski's `IQ2_XXS` (about 2.6; the "q2" point), where trellis
quantization is expected to be strongest.

**Gap:** at each decision point, for each curve, its Pareto points, and the GiB it needs to reach that point's KL,
by log-linear interpolation with no extrapolation. Gap = the GiB the best other curve needs minus the GiB
the best EXL3 curve (in MLXL3) needs, in bits per weight. There is a 90% interval from a paired bootstrap over
windows. EXL3 with 8-bit embeddings is reported as what upstreaming that loader would buy; it is not used for the
format decision.

**Why 0.5 bits per weight:** it is about 1.6 GiB on the 27B and about 23 GiB on a 400B model. On a 256 GB machine
that decides whether a model class fits with long context.

**Verdict, quality part, per text:**
- **holds** if the interval's low end is at least 0.5;
- **fails** if its high end is below 0.5;
- **inconclusive** otherwise.

The worse of the two texts counts, at each decision point. "Inconclusive" does not satisfy condition 1.

**Gap profile (descriptive, declared 2026-12-03 before any gap was computed):** the same gap and interval at every
bartowski quality level from `IQ2_XXS` to `Q6_K`, to show where trellis quantization's advantage is largest. It is
reported, not used for the decision. The MoE check is descriptive:
Stage 3's data already put EXL3 ahead of the one GGUF row there, so it cannot change a verdict.

**Task tests:** at the decision point that holds (q3 if it holds, else q2), on three rows chosen by rule: that
point's anchor, and the candidate rows of the best EXL3 curve and the best other curve there. A candidate is each
curve's row nearest the anchor's size. If neither point holds, no task tests are run.
- **Tests:** HumanEval (164) and the MMLU sample (150) with a 12,288-token reply limit, plus planted codes and the
  long-context gate.
- **Errors:** server errors are retried, and items that still fail are excluded, not scored.
- **Same settings everywhere:** the same prompts, greedy, and each chat template's default reasoning setting on every
  engine (no per-engine override).
- **Non-inferiority:** EXL3 minus best other, on the combined paired items, with at least 250 of them (else "open").
  The one-sided 90% lower bound must be above -5 points.

**Tiers:** tier 1 has the rows the verdicts need: for every curve, the rows either side of each anchor's size, plus
the controls and the cross-check. turboderp's 1.4-1.8 bpw `SC_*` files let the EXL3 curve reach the q2 point from
both sides. If a curve's tier-1 rows do not bracket the anchor's KL, `run_a.py next` names
the adjacent row. Tier 2 completes the curves if time allows.

**Files:** `study/run_a.py` (runs and resumes), `study/a_analyze.py` (method in its header).

### B. Speed and memory

**Rows:** each stack near 2 bits, near the anchor's size and near 4 bits, plus 8-bit rows on the M5 Max
(`study/speed_b.py`). Every engine runs through its own server.

**Measures:**
- prompts of 1,000, 8,000 and 32,000 tokens, seeded and each starting with a unique number so no engine reuses a
  cached prefix;
- 256 generated tokens, median of 3 after a warm-up;
- prefill and decode rates, time to first token, memory after load and peak;
- **agent request time**: a 32,000-token prompt plus a 1,000-token reply. This is what the main-stack rule ranks on.

**Controls:**
- llama.cpp-family servers run with mmap off, so their memory compares with MLX engines, and with flash attention
  on, an f16 KV cache, batch 2048 and micro-batch 512 (`study/speed_b.py`);
- the MLXL3 allocator cache is capped at 512 MiB;
- thermal pressure is logged before and after each row;
- there is a cool-down before each row, 180 s on the Air.

**Engine overhead:** a 1.2B LFM2.5 model in MLXL3 (EXL3 4 bpw) and in mlx-lm (MLX 4-bit). The formats cannot be
matched, so this is reported as engine-plus-format overhead.

### C. Access (ran 2026-11-30, `study/results/test_c_access.md`)

The list is 30 models chosen by a rule fixed before any engine was checked. For each stack, two shares: the models
with a working implementation anywhere (the main branch, or a published quant in the stack's format, whichever
covers more; a pull request, fork or patch counts), and from the main branch only. Also the
median days to a quant, and the porting cost per architecture: lines of model code, and how many code bases a new
architecture must reach.

### D. Ownership (`study/test_d_runbook.md`, recorded with `study/ownership.py`)

Done on the Air, except D4.
1. **Quantize** Qwen3.8-27B to about 4 bits myself, on the Mac. **D1b** (recorded separately, not part of the
   main-stack rule): quantize a model larger than the Air's memory (Qwen3.6-35B-A3B, bf16).
2. **Edit** a published quant: store its embedding table in 8 bits.
3. **Patch** for a config layout: Ornith-1.5-9B given Qwen3.5-122B's layout (`study/d3_config_variant.py`).
4. **Port** an architecture to MLXL3, time-boxed at 16 hours of work. The architecture is chosen by rule: the
   most-liked one in test C's list that MLXL3 lacks, has a model of at least 100B parameters, and has a published
   EXL3 quant that fits the Air. That is `hy_v3` (Hy3, 299B; tested on Hy-Memory-30B-A3B, 14.8 GiB). Done means it
   loads, answers correctly, and has mean KL at most 0.01 against exllamav3 on the same file over 4 windows. Record
   the hours, the lines and the files, and, for comparison, the size of mlx-lm's `hy_v3` pull request (PR 1211).
   `hy_v3` is a comparatively easy architecture, so D4 is lenient; condition 2 turns it into a yearly rate.

A task that needs a machine I do not own counts as not done on the Mac.

### E. What contributing to MLXL3 would buy

1. **Headroom against the Mac's own limits** (`study/headroom.py`):
   - Probe the Mac: memory bandwidth, and integer arithmetic throughput using the operation mix of trellis decoding.
   - From test B's decode rates: the bandwidth ceiling and arithmetic ceiling for MLXL3's row nearest 3 bits, and
     headroom = the lower ceiling divided by the measured rate. The arithmetic ceiling uses 10 operations per weight,
     counted from MLXL3's decode (`native/shaders/exl3.metal:8-20`); a higher count is the conservative direction.
   - The 2- against 4-bit scaling of MLXL3's speed is descriptive: it explains the headroom, and does not change it.
2. **Upstream record** (`study/upstream_record.py`): commit history since 2026-09-01 by area and author (aliases
   merged), and days to response and to merge for my pull requests and issues. Open and unmerged pull requests count
   at their age so far; open ones younger than 14 days are listed but left out, so a pull request opened just before
   the decision cannot pull the median down. The config-layout fix made for test F (`fix/qwen35-config-layout`) is offered upstream and
   counted too.

### F. Large model at 256 GB (`study/f_rows.json`, `study/f_plan.md`, `study/f_run.py`)

**Model:** Qwen3.5-397B-A17B, the largest model all three Mac stacks run with published EXL3 quants.

**Runs only if test A's condition 1 holds at either decision point.** Any other result already leads to (iv), which
the block cannot change. If condition 1 holds at the q2 point only, test F is **mandatory** and decides condition 1:
the 397B at 2-3 bits is the case the 2-bit point stands in for.
At most one 24-hour AWS block. The same script runs again on the Studio in March at no cost.

**Rows:** EXL3 at 2.00, 3.0 and 4.0 bpw; for each, the published GGUF nearest in size; MLX at about 2.6 and 4 bits;
a 4-bit GGUF. All are pinned, with loaded sizes measured from headers.

**Reference:** a Q8_0 of the 397B, run on a rented big-memory CPU machine before the block. The bf16 model is about
800 GB. This replaces a GGUF anchor that favoured GGUF rows.

**Before the block:**
- MLXL3 must load the 397B's config layout. The published 397B quants use the layout MLXL3 `4b095ea8` refuses, so the
  fix is branch `fix/qwen35-config-layout`.
- The script is rehearsed end to end on the M5 Max on the 397B's own 2.00 bpw row (95.5 GiB), once normally and
  once with `MLXL3_DISABLE_TENSOR_OPS=1`. The 397B's 512 experts with top-10 routing are outside MLXL3's fast path
  (`native/src/moe.rs:108-117`), so a 256-expert stand-in would not exercise the path the block uses.

**Measures:** KL on both texts, test B's speed and memory rows, and the first 40 HumanEval problems on three rows.

**"Agrees":** test A's metric on the 397B (`f_run.py agree`): the gap between EXL3 in MLXL3 and the best of GGUF and
MLX, at the KL of the ~3-bit GGUF row, with a paired bootstrap 90% interval, on both texts, over 395,329,231,616
parameters. F agrees only if both texts hold (interval low end at least 0.5 bits per weight).

## Pre-freeze checks

Done on the Macs before the freeze commit. If one fails, the protocol is fixed and the fix logged before freezing.

**First pass, 2026-11-30 on the M5 Max** (`study/results/prefreeze_checks.md`): the machine, the engines, the MLXL3
config tests, the WikiText token check, the `SC_*` load in MLXL3 and the test C spot loads (6 of 6) passed. Four
problems were found and fixed in the scripts and this protocol (see the deviations log): ik_llama.cpp's Metal
regression for this model family, `_KT` quants not makeable on a Mac, ik's escape processing and `-fit` flag, and a
chat text too predictable to measure much.

**Second pass, 2026-11-30 and 12-01 on the M5 Max** (`study/results/prefreeze_checks_2.md`, and
`study/results/prefreeze_closeout.md` for what was changed afterwards and how each change was checked):

1. Chat text and reference. The revised script at 640 tokens per reply gave 22,043 tokens, too few for 12 windows.
   At 800 it gives 25,499; that text is committed and `run_a.py ref` made the 12-window reference (bf16 perplexity
   1.73, top-1 84%).
2. Token check on the new chat text and on WikiText: the anchor in llama.cpp `779b413` and in ik_llama.cpp `9513b3d4`,
   and `nariq-3.0` in the NariQ fork, all match the reference windows.
3. ik_llama.cpp `9513b3d4` on Metal: the anchor, an `IQ3_KS` of the 27B made with its `llama-quantize`, and the
   published `IQ4_KT` all answer "Paris" with every layer offloaded; its server serves with the study's flags.
4. NariQ fork: the release `b12431-nariv0` aborts on this Mac's Metal; `2644f7de` runs `nariq-3.0` on Metal, its
   server takes the study's flags and its `llama-perplexity` takes `--no-escape`. The fork is pinned to `2644f7de`,
   so the NariQ rows stay on the Mac.
5. ~~Set **B** in condition 2.~~ Done: 260 hours a year.

Nothing is left to check. Not a condition for freezing: the ik_llama.cpp Metal regression is not yet reported
upstream (draft in `study/upstream/ik_issue_qwen35_metal.md`).

## Predictions

Written before any result, so the post can say which were wrong.

- Test A: EXL3 is ahead of the plain GGUF and MLX curves at about 3 bits. Against GSQ-RCO and DWQ the gap is under
  0.5 bits per weight. The formats are level from about 4 bits.
- Test A: MLXL3 and exllamav3 give the same KL for the same file.
- Test B: llama.cpp and mlx-lm finish an agent request faster than MLXL3, mostly because of prefill.
- Test D: mlx-lm and llama.cpp complete D1 to D3; MLXL3 cannot quantize Qwen on the Mac; the `hy_v3` port does not
  fit in 16 hours.
- Test E: MLXL3 decoding is bound by arithmetic, with headroom above 1.5.

## Decision rule

Written before any result.

### Which stack is my main stack

1. **Access:** keep the stacks whose test C share (implementation anywhere: main branch or published quant) is
   within 10 points of the best. As measured: llama.cpp 30, mlx-lm 28, MLXL3 9 of 30.
2. **Ownership:** of those, keep the ones that complete D1, D2 and D3 on the Mac. If none does, keep the ones that
   complete the most.
3. **Performance:** of those, pick the one with the shortest agent request time (test B) on the M5 Max. Each stack
   is ranked at its test B row whose WikiText KL is nearest the anchor's KL, so quality is matched, not just size.
4. **Tie-break:** if two are within 15% on step 3, pick the one whose model code I can change without a rebuild.

### Where trellis work goes

The options:
- (i) MLXL3 kernels;
- (ii) MLXL3 architecture ports;
- (iii) EXL3 or trellis support inside the main stack;
- (iv) no trellis work, contributing to the main stack directly.

The conditions:
1. **The format earns it:** test A's condition 1 holds at the q3 point (quality part and task part), or holds at the
   q2 point only and test F then agrees.
2. **MLXL3 can reach the models at a cost I accept:** D4's port works inside its time box, and the yearly porting
   load fits my budget of **B = 260 hours a year** (all my MLXL3 time: 5 hours a week on average, with the odd
   10-hour week; set 2026-12-01). Yearly load = D4's hours x the architectures MLXL3 would need per year: in test C's
   six months, 10 architectures with a model of at least 100B parameters were missing from MLXL3, so 20 a year. So
   D4 must take at most 13 hours. Whatever porting leaves of B is the time for kernels (i).
3. **There is room to make MLXL3 faster:** E1 headroom is at least 1.5.
4. **Work lands upstream:** the E2 median days to merge, open and unmerged pull requests included, is at most 14.
5. **It holds on a big model:** test F agrees with condition 1, or has not run yet. In that case the result is
   provisional until it has.

The outcomes:

| Result | Where my time goes |
|---|---|
| 1 does not hold, or 5 disagrees | (iv): no trellis work. Trellis quantization was not shown to earn its cost at the sizes I run. If 1 fails on the 27B, the 256 GB giant-MoE question goes untested, and the post says so. |
| 1 holds, 2 fails | (iii): the format is worth having, but MLXL3 costs too much per model. A first step is a time-boxed prototype of EXL3 decoding in the main stack. |
| 1 and 2 hold, 4 fails | (iii), for the same reason: work that does not land does not serve access. |
| 1, 2 and 4 hold, 3 holds | (i) and (ii): kernels first where the headroom is, then ports for the models I want at 256 GB. |
| 1, 2 and 4 hold, 3 fails | (ii) only: MLXL3 is already near the Mac's limits, and access is what it lacks. |

## What gets published

- This protocol, frozen before results, and the two reviews with their synthesis.
- `results/raw/` and `study/results/`: every row's data, the summaries, and the scripts that made them.
- A blog post, working title "Does trellis quantization matter when you have 256 GB?". It says which outcome
  happened, which predictions were wrong, and every deviation, including that access was redefined after test C.

## Deviations log

| Date | Change | Reason |
|---|---|---|
| 2026-11-30 | Test C ran before this protocol was frozen. | It needs no Mac and its list was fixed by a rule committed before any engine was checked. |
| 2026-11-30 | Test C reports two shares per stack: main branch, and "a quant in its format is published". | The first run showed 11 models with MLX quants that main-branch mlx-lm cannot load. Decided after seeing that output. |
| 2026-11-30 | First test C run had a bug: mlx-lm models are packages, not modules, so every mlx-lm row read "no". | Fixed in `access_audit.py`; only the fixed run is reported. |
| 2026-11-30 | Access redefined: a model reached through a pull request or fork counts. Step 1 uses the "implementation anywhere" share; porting cost added to test C. | My definition of access, stated after seeing test C. Under the main-branch share only llama.cpp passed step 1; now llama.cpp and mlx-lm do. |
| 2026-11-30 | Test E2's commit history ran before the freeze. | It needs no Mac; it is a count of public history. Logged after review (R1 M7). |
| 2026-11-30 | Test D3 uses Ornith-1.5-9B with the 122B config layout, not the 122B. | The 122B does not fit the Air; the layout is what MLXL3 rejected. |
| 2026-11-30 | Test F: Qwen3.5-397B-A17B, the AWS M3 Ultra, one conditional 24-hour block, published quants only; third EXL3 row 4.0 bpw, not 3.5. | Test C showed MLXL3 runs none of the four larger models; the block bills $300; NeuroSenko's `3.5bpw-opt` is the size of its `3.0bpw`. |
| 2026-11-30 | **Revision after two independent reviews** (`study/reviews/`), all before any result of A, B, D, E1 or F: | |
| | Size axis: text-generation tensors from file headers, one fixed parameter count; manifest sizes measured, not estimated. | R1 M1, R2 M2: file bytes included about 1.06 GiB of vision and MTP weights in EXL3 files; planned sizes were off by up to 1.7 GiB. |
| | 8-bit-embedding EXL3 is reported only, not used for the format decision. | R1 M1: it needs an unmerged fork and no other format got a re-pack. |
| | Rows added: GSQ-RCO, NariQ, MLX DWQ, ik `_KS`, turboderp's SCP; every row pinned to a commit. | R2 M3: the strongest current competitors and EXL3's own newest quants were missing. |
| | SCP rows run in exllamav3 on CUDA, outside the Mac decision. | Checked on the SCP headers: MLXL3 refuses fractional-K trellis tensors. |
| | Verdict from a paired bootstrap interval, on the worse of two texts; the code sample replaced by self-written chat transcripts; MoE check added. | R1 M2, R2 M4, R2 M7. |
| | Controls per engine and the exllamav3 cross-check. | R1 M4: format and engine were confounded, with no outcome-neutral checks. |
| | Task tests: 12,288-token replies, server errors retried and excluded, three rows chosen by rule, non-inferiority with a 5-point margin. | R1 M3: 3,072-token limit in code, errors scored as failures, low power read as a pass. |
| | Test B: mmap off, thermal logging, seeded prompts, agent request time; main-stack performance ranked on it at equal quality. | R1 M5, R2 M9. |
| | Test E1: headroom against the Mac's bandwidth and arithmetic ceilings, read from test B. | R1 M6, R2 M5: headroom against other engines could not tell a young engine from a costly format. |
| | Test E2: open and unmerged pull requests count in the median. | R1 M7. |
| | Test D: D1b (larger than memory), PonyExl3 converter, D4 (time-boxed `hy_v3` port). | R2 M8, R2 M1. |
| | Decision rule: contribution options (i) to (iv), with an access condition; ties and inconclusive results go against MLXL3. | R2 M1: the old rule ignored access and could send effort the wrong way. |
| | Test F: Q8_0 reference off the Mac, "agrees" defined, MLXL3 config fix and a rehearsal on the 397B's layout. | R1 M8, R2 M6: MLXL3 `4b095ea8` refuses all three 397B EXL3 configs; the GGUF anchor favoured GGUF. |
| | Test C's MLXL3 share may count checkpoints its config parser refuses (newer Qwen 3.5 layout). It is reported as an upper bound until the config fix is upstream. | Found while checking R2 M6. |
| 2026-11-30 | **Revision after the round-two review** (`reviewer_1_round2.md`, `reviewer_2_round2.md`), before any result: | |
| | Chat text written with plain-text markers; a missing chat KL makes the verdict open; a token-match dry run before the freeze. | R1 N1, R2 item 1: `llama-perplexity` tokenizes with `parse_special` off, so every GGUF-family row would have lost its chat KL. Checked in `common.h` and `perplexity.cpp`. |
| | Ownership recorder keeps D1b and D4 separate from D1 and D3. | R1 N2: a D1b failure overwrote D1. |
| | Test F runs only if condition 1 holds; "agrees" uses test A's gap metric with an interval; rehearsal on the 397B's own 2.00 bpw row. | R1 N3, R2 items 2-3: the old trigger could never change the outcome, the old "agrees" could hardly fail, and the stand-in missed MLXL3's 512-expert path (`moe.rs:108-117`). |
| | Open pull requests younger than 14 days are left out of condition 4's median. | R1 N4. |
| | Operations per weight frozen at 10, counted from MLXL3's shader; scaling made descriptive. | R1 N5, R2. |
| | Rows measured only on CUDA never decide; controls drop an engine instead of the verdict, limit 0.01; windows checked in the bootstrap; at least 250 task items; reasoning setting pinned; llama.cpp-family server settings pinned; cross-machine check. | R1 N6, M2, M3, M4; R2 items 8-9. |
| | turboderp's `SC_*` quants on MLXL3's EXL3 curve; a group-32 DWQ row. | R2 item 5 (checked: `SC_3.00bpw_H4` uses 2-5 bit tensors, which MLXL3 accepts); R2 on DWQ. |
| | MoE check made descriptive. | R2 item 7: Stage 3's data already decide it. |
| | Main-stack speed ranked at matched KL. | R2 item 8. |
| | D4: architecture by fixed rule, "done" by KL against exllamav3, condition 2 as a yearly rate against a budget. | R2 item 4, R1 N7. |
| | Wording: "not shown to earn its cost"; the post says when the giant-MoE question goes untested. | R2 on M7 and the outcome wording. |
| 2026-11-30 | **Changes after the first pre-freeze pass** (`study/results/prefreeze_checks.md`), before any KL or other result of A, B, D, E1 or F: | |
| | ik_llama.cpp pinned to `9513b3d4`. | `63e7c70` gives garbage for Qwen 3.5-family models on Metal at every quant type; bisected to `59ca6298` (2026-11-13). |
| | ik `_KT` quants made on the rented x86 machine, then scored on the Mac. | ik_llama.cpp refuses trellis quantization without AVX2, AVX512 or CUDA. For test D, "ik cannot make `_KT` on a Mac" is recorded as a finding. |
| | Every `llama-perplexity` run uses `--no-escape`; ik runs without `-fit` and with `--no-mmap`. | ik's `llama-perplexity` processes `\t` and `\n` written in the chat text (6 of 8 windows would not match the reference), and its server rejects `-fit`. |
| | Chat text sampled with the model's recommended settings (temperature 0.6, top-p 0.95, top-k 20, a seed per prompt), 640 tokens per reply, 12 windows; the "Reasoning:" marker fixed. | The greedy text had bf16 perplexity 1.46 and 91% top-1, so its KL rested on a few positions; 18 of 40 replies hit the limit and the 8 windows scored only 23 of 40 exchanges. No KL had been computed on it. |
| | Test C's "implementation anywhere" = main branch or published quant. Corrections recorded in `test_c_access.md`. | Published-only was not a superset of main (Xing4.1-Preview). Step 1's passing set is unchanged (llama.cpp 30, mlx-lm 28, MLXL3 9). |
| | Engines pinned in the protocol; `run_a.py` resolves model paths; reference metadata git-ignored; home paths written as `~`. | Pre-freeze items 5, 12, 13, 15, 16. |
| | A load-only raw file for `exl3sc-3.00` exists before the freeze. | The `SC_*` load check; it holds no measurement. |
| 2026-12-01 | B set to 260 hours a year (5 hours a week on average). | My number, set before any result of D4. |
| 2026-12-01 | Test D for ik_llama.cpp uses its own tools at the pinned commit only. D1 is expected to fail (no Qwen 3.5 converter at `9513b3d4`; `_KT` refused on Apple Silicon) and is recorded as such; the working route through bartowski's published bf16 GGUF is noted, not counted. | My decision before the freeze: the other stacks are not allowed another tool's converter either. |
| 2026-12-01 | **Protocol frozen.** | All pre-freeze checks done; issue 1 on GitHub lists them. |
| 2026-12-01 | After the freeze, harness fixes only: `worker_llama.py` reads ik_llama.cpp's "Final estimate" line ("PPL over N chunks for n_ctx=…"), and `sizes.py` counts `eval/embed_q8.py`'s `embed_tokens.q8` tensors as the embedding. | ik-control-Q8_0 failed on the M5 Max at the parse, so it has no result yet; the second only changes `embed_gib` of the report-only `exl3-3.00-q8emb` row. No method, threshold or row changed. |
| 2026-12-01 | The DWQ rows run once `datasets` is installed in the Python environment (`mlx_lm.dwq` imports it). | Environment, not method. |
| 2026-12-01 | **Changes after the second pre-freeze pass** (`study/results/prefreeze_checks_2.md`, `prefreeze_closeout.md`), before any KL or other result of A, B, D, E1 or F: | |
| | Chat text: 800 tokens per reply, not 640. `make_chat_text.py` no longer writes a text too short for the windows over the committed one. | At 640 the text had 22,043 tokens; 12 windows need 24,577. At 800 it has 25,499 and the windows cover 38 of 40 exchanges. With a seed per prompt the 800-token text is the 640-token text continued, so nothing else about it changed. No KL had been computed on either. |
| | NariQ fork pinned to `2644f7de`, not to the release `b12431-nariv0`. | The release aborts on the M5 Max's Metal, in the fork's own Metal test as well; `2644f7de`, six commits later on the same branch, passes it and runs `nariq-3.0` on Metal. Without this the NariQ rows would have moved to the NVIDIA machine and left the Mac decision. |
| | Self-made ik rows start from bartowski's published bf16 GGUF and importance matrix, at the anchor's commit. | ik_llama.cpp `9513b3d4` cannot convert Qwen 3.5 ("not supported"), a bf16 GGUF from mainline `779b413`'s converter does not load in it, and the manifest named an imatrix nothing defined. Chosen before any row was made: the same inputs as the `gguf` curve, so the comparison is of quantizers. |
| | Test B: the NariQ fork gets `--load-mode none`; ik gets `-fa on` and no `-fit`; every ik row records its offloaded layers. Tests A (tasks) and B: ik's server gets `--jinja`. | The fork rejects `--no-mmap`, ik rejects a bare `-fa` and `-fit`, and neither server started. Without `--jinja` ik renders the prompt with a built-in template, not the model's. Two older ik commits answered with no layer on Metal. |
| 2026-12-02 | `mlx-dwq-3` was made with `--grad-checkpoint` and `--target-dir` added to the manifest's make line. The manifest's line is unchanged. | The manifest's line, and the line with `--grad-checkpoint` alone, ran out of GPU memory at the first training step on the 128 GB M5 Max. `--target-dir` computes the teacher's targets first and frees the teacher before training (peak 105.3 GB). It keeps the top 1,024 logits per position, so the training loss is over those and not over the whole vocabulary. Decided before the row was scored. |
| 2026-12-02 | `mlx-dwq-3-gs32`: the second attempt adds `--batch-size 2` to the flags above and computes its own targets. | With the flags above at the default batch size of 4 it ran out of GPU memory at training step 7. `mlx_lm.dwq` saves targets one file per batch, so the batch-4 targets cannot be reused. Same 2,048 samples and seed, in 1,024 steps of 2 and not 512 steps of 4, so the row differs from `mlx-dwq-3` in batch size as well as group size. Decided after `mlx-dwq-3` was scored (WikiText KL 0.178) and before any result for this row. |
| 2026-12-03 | `run_a.py next` leaves the control rows out of the bracketing check. | Harness fix: `mlx-8bit` shares the "mlx" curve name and made the check ask for `mlx-6bit`. The analysis already left controls out of every curve; no method changed. |
| 2026-12-03 | **Second decision point added to test A at the KL of bartowski's `IQ2_XXS` (about 2.6 bits per weight).** Condition 1 holds at the `IQ3_XXS` point as before, or at the `IQ2_XXS` point only, in which case test F becomes mandatory and decides. Task tests run at the point that holds. A descriptive gap profile across bartowski's levels is added. turboderp's 1.4-1.8 bpw `SC_*` files join the EXL3 curve so it can reach the new point; tier 1 grows to 45 rows. | My decision, after noticing that the frozen decision point (`IQ3_XXS`, about 3.6 bits per weight without the embedding) sits above the 2-3 bit range where trellis quantization is expected to be strongest, and where test F's 256 GB case lives. Made after rows' individual KL values were published on the branch, but before any gap was computed by anyone: the interim analysis could not compute one. A second chance to pass favours MLXL3, so the 2-bit-only path hands the decision to test F. |
| 2026-12-04 | Size axis fix: in a GGUF, the whole multi-token-prediction block (`blk.64.*` on Qwen3.8-27B) is now left out, not only its `nextn.*` tensors. Manifest rebuilt: 18 GGUF rows are 0.20-0.37 GiB smaller; EXL3, GSQ, NariQ and MLX sizes are unchanged; `mlx-mixed_2_6` moves from tier 1 to tier 2. Self-made GGUF rows are re-measured with `run_a.py sizes`. | Found while checking the ik `_KT` make line: EXL3's `mtp.*` tensors were already excluded, so GGUF rows carried about 0.2 GiB (about 0.065 bits per weight) that EXL3 rows did not, which favoured EXL3. No gap had been computed. |
| 2026-12-04 | The three ik `_KT` quants were made with `--ignore-imatrix-rules` (and `--cuda-quantize`) added to the manifest's make lines. The manifest's lines are unchanged. | At `9513b3d4`, `IQ2_KT` stopped at `blk.64.nextn.eh_proj.weight`: "Missing importance matrix ... in a very low-bit quantization". bartowski's imatrix has no entries for the multi-token-prediction block (`blk.64`), which is outside the size axis and not used to generate text. The flag only lifts that refusal. In all three quantize logs the tensors without imatrix data are the 8 quantized `blk.64` tensors plus `token_embd.weight` and `output.weight`, which bartowski's 496-entry imatrix also lacks; ik exempts those two by name from the refusal, so they come out the same with or without the flag (`study/results/rental.md`). All three made with the same flag. My decision, before any `_KT` row was made or scored. |
| 2026-12-05 | Gap rule for a curve that does not bracket a decision point: if every file of the curve already beats the target quality, the curve competes at its smallest file's size; if none reaches it, the curve is out (as before). Strict bounds (what a curve's missing smaller files could do) are reported beside each gap, not used. The same rule in `f_run.py agree`. | Found from `run_a.py next`'s messages, before any gap was computed: every GSQ-RCO file beats the q2 anchor, and the analysis dropped curves it could not interpolate, which removed the strongest competitor and favoured EXL3. Comparing best available files matches the row rule ("the best published quant of each family at each size"). |
| 2026-12-05 | `run_a.py fetch` prints download lines for rows on the "cuda" machine too, when asked with `--only`. | The rental had to build them by hand from the manifest (`rental.md`). |
| 2026-12-09 | **After test A** (`study/results/test_a_quality.md`: condition 1 fails at both decision points), the outcome for trellis work is (iv), whatever tests D4, E and F show. Recorded here, though only the D4 item departs from the plan: | |
| | Test F does not run. | Not a deviation: F runs only if condition 1 holds at either decision point. |
| | D4 (the time-boxed `hy_v3` port to MLXL3) is not run. | It feeds only condition 2, which cannot change outcome (iv), and would take up to 16 hours. MLXL3 is also already out of the main-stack rule at step 1 (access, 9 of 30). The D4 reference that failed on the NVIDIA rental (`rental.md`) is not retried. My decision, after test A's result. |
| | Test E (E1 headroom, E2 upstream record) no longer feeds a decision. E2 is reported as measured; E1 is computed from test B only if MLXL3's rows run, and reported as descriptive. | Conditions 3 and 4 only matter once condition 1 holds. |
| 2026-12-09 | `speed_b.py` runs the two rows the main-stack rule ranks on first (`speed_b.py deciding`: `gguf-IQ3_XXS` for llama.cpp, `mlx-4bit` for mlx-lm, each kept stack's B row nearest the anchor's WikiText KL of 0.0875), with `--deciding` to run only those and `--skip-done` to resume over later nights. Rows, settings and the ranking rule are unchanged. | Harness change, so the decision does not wait on all 20 rows. The two rows follow from the frozen rule and test A's published KL values; no test B result exists yet. |
| 2026-12-15 | **mlx-lm D1 is retried once, with the bf16 source and the output on local disk.** Same command, same MLX 0.32.4 and mlx-lm 0.32.2. On the Air if the source fits on its internal disk or an external SSD; otherwise on the M5 Max's internal disk, recorded as such ("on a Mac I own", not the Air). Fixed now, before the retry: if it completes and the output loads and answers, D1 counts as done for mlx-lm, the Air failure is reported as a storage limit (NFS), and step 3 (test B) decides between llama.cpp and mlx-lm. If it fails, mlx-lm's D1 stays failed and llama.cpp is the main stack by step 2. Either way the post reports both runs. One attempt; no other change to the command or the environment. | Test D (`study/results/test_d_ownership.md`): `mlx_lm.convert` finished quantizing and then failed twice with a Metal GPU timeout while saving the first shard, with the source on the NFS share. mlx-lm quantizes lazily at save time, so the save reads the source inside GPU work; llama.cpp's converter read the same share on the CPU and passed. Under the frozen rule that one failure decides the main stack, and the cause is untested. The Studio will hold sources on local SSD, which is the case the question is about. Decided after seeing test D's result and before test B, so it can only keep a stack in, not change any measurement: it favours mlx-lm, and that is stated here. |
| 2026-12-15 | **mlx-lm D1 runs once more, on the M5 Max's internal disk.** Same command, same MLX 0.32.4 and mlx-lm 0.32.2, with the other 38 packages pinned to the Air's `pip freeze`. Python is 3.14.10, not the Air's 3.12: this Mac kills every Python that uv downloads, and python.org's 3.14 is the only one that runs. The source is copied with rsync from `../models/Qwen3.8-27B` on this Mac (99 files, about 52 GiB, the same count as the Air's copy; not confirmed to be the folder the Air mounted) to the internal SSD, and the output goes to the same disk. Recorded as "on a Mac I own", not the Air. Same outcome rule as the entry above: if it completes and the output loads and answers, D1 counts as done for mlx-lm and the Air failures are reported as a storage limit; if it fails, mlx-lm's D1 stays failed. One attempt. The post reports all earlier runs too. | The retry above was to run on the Air only "if the source fits on its internal disk or an external SSD; otherwise on the M5 Max's internal disk". It ran on a USB flash drive (about 32 MB/s), which is neither, so it did not test the case that entry named. Decided after seeing that retry fail and before test B. Like the entry above it can only keep a stack in, and it favours mlx-lm. A pass here cannot separate the disk from the machine (faster GPU, 128 GB), and the write-up says so. |
| 2026-12-16 | D1b (quantize a model larger than memory) was not run. | Its 67 GB bf16 source fit neither the NFS share (51 GiB left) nor the Air (27 GB free) (`test_d_ownership.md`). D1b is outside the main-stack rule, so nothing decided changes. Logged so the post does not imply it ran. |
