# Review of `study/PROTOCOL.md`: Reviewer 2 (domain: quantization, Apple Silicon inference, comparison fairness, decision rule)

Reviewed 2026-11-30 against the protocol as committed (draft, not frozen), the scripts and manifests in `study/`, the
earlier stage results, and source checkouts of MLXL3 `4b095ea8`, llama.cpp `019951e`, ik_llama.cpp `63e7c70`,
mlx-lm `bf0446b` and exllamav3 `8c593e4`. Model files and cards were checked on huggingface.co on the same day.
arXiv was not reachable from this session, so paper claims below come from search-result abstracts or are marked
unverified.

## 1. Summary of the protocol

The author wants to decide whether to keep contributing to MLXL3 (a Rust/MLX engine for EXL3, QTIP-style trellis
quants, on Apple Silicon) or to move to mlx-lm or llama.cpp, given three priorities in order: access to new models
(a pull request or fork counts), ownership (quantize, edit and patch on their own Mac), and performance. Six tests
feed a two-part decision rule. Tests C (access), D (ownership) and B (speed) pick a main stack. Tests A (KL against
size on Qwen3.8-27B dense), E (end-to-end "kernel headroom" and upstream merge latency) and F (a conditional
24-hour run of Qwen3.5-397B-A17B on a rented M3 Ultra) decide whether contributing to MLXL3 is worth it. The
central number is A's gap, in bits per weight, between EXL3 and the best other format at the KL of bartowski's
`IQ3_XXS`, with 0.5 bpw as the bar. Test C has already run: MLXL3 runs 9 of 30 recent models, against 29 for
llama.cpp and 27 for MLX counting forks and pull requests.

## 2. Overall recommendation: **major revisions**

The protocol is unusually careful for a personal study. It fixes its lists before looking, logs deviations, writes
predictions down, and has learned from its own earlier mistakes, such as mmap memory, preserve-thinking and
calibration text. The decision it is built to make is still not well served, for three reasons. (a) The "keep
contributing" rule never uses access, the author's first priority. Test C shows that access, not quantization
quality, is where MLXL3 is weakest. In some plausible outcomes the rule tells the author to put kernel work into an
engine that cannot run the models they want, and in others it tells them to leave an engine that is already fast.
(b) Test A as specified is biased in both directions by measurable amounts close to the 0.5 bpw bar. The size axis
counts the EXL3 vision tower and MTP head, which MLXL3 never loads. The newest EXL3 quants are left out. The newest
competitors are left out: GSQ-RCO and NariQ GGUFs, MLX DWQ and ik_llama.cpp's non-trellis `_K`/`_KS` types. The KL
is measured on WikiText, while the quantizers involved now calibrate and evaluate on chat or agent traces. (c) Test
F cannot run as written. All three of its EXL3 checkpoints use the config layout that MLXL3 `4b095ea8` rejects. Its
KL reference is itself a bartowski GGUF, so the comparison leans toward GGUF. And its model, at 256 GB, sits in the
range where a 4-bit GGUF already fits, which is where trellis matters least. All of these can be fixed before
freezing, mostly cheaply, so I recommend major revisions rather than rejection.

## 3. Major concerns

### M1. The "keep contributing" rule ignores access, and its outcomes can point the wrong way

- **Where:** PROTOCOL.md:228-245 (conditions 1 to 4 and outcomes), compared with :13-18 (priorities) and
  `results/test_c_access.md`.
- **Problem:** Conditions 1 to 4 cover format quality, kernel headroom, merge latency and a large-model check. None
  covers access, which the protocol ranks first and which test C already shows is MLXL3's largest gap: 9 of 30
  models, none of the four that need 2 to 3 bpw to fit in 256 GB, a median of 7 days to an EXL3 quant against 1 day,
  and two code bases to touch per new architecture. The "porting cost" (:134-137) is measured and then not used in
  any rule. Plausible scenarios:
  - *Gap 0.7 bpw, headroom 2x, merges in 10 days.* The rule says "keep contributing, aimed at kernels." The main-stack
    rule (:222) has already removed MLXL3 (30% against 97%), so the author would speed up an engine that is not their
    main stack and that runs none of the big models where the 0.7 bpw matters. The rule gives a confident answer that
    does not serve priority 1.
  - *Gap 0.7 bpw, MLXL3 already within 1.3x of llama.cpp, fast merges.* Condition 2 fails, so the rule says pivot and
    port trellis to MLX custom kernels or to ik_llama.cpp on Metal. That is perverse. An engine that is fast and
    merges quickly is dropped for a much larger project, and the two pivot targets are weak: ik_llama.cpp's Metal
    backend has no pipeline for `IQ4_KT`, with every `IQ4_KT` case commented out in `ggml/src/ggml-metal.m`, for
    example lines 2239 and 2745, and no kernels for `DELTA_NET`/`SSM_CONV`, which Qwen3.5-family linear attention
    needs. NariQ's trellis GGUF fork reports about 3.8 tok/s for the 27B at 3 bpw on an M3 Pro (see N3).
  - *Gap 0.4 bpw on the 27B, larger on giant MoE.* The rule says pivot, F is never run, and the question in the blog
    title (256 GB, giant MoE) is never measured.
  - *Headroom of 2x that comes from trellis decode being ALU-bound on Apple GPUs.* Condition 2 reads this as "room to
    make it fast," yet no amount of kernel work closes it (see M5).
- **Why it matters:** The rule can recommend the wrong use of the author's time in at least two of the four
  outcome branches.
- **Fix:** Restate the second question as a comparison of contribution options, each with an estimated payoff and
  cost in hours:
  (i) MLXL3 kernels;
  (ii) MLXL3 architecture ports, which buy access, with cost from test C's porting data and a time-boxed real port
  (see M8);
  (iii) EXL3 support in the main stack, for example an mlx-lm model/quant plugin using `mx.fast.metal_kernel`, or the
  PonyExl3 runtime already vendored in MLXL3 (`apps/MLXL3Studio/Vendor/PonyExl3`) and used by the author in Stages
  1 and 2, where it loaded the 122B that MLXL3 rejected;
  (iv) no trellis work, contributing to the main stack directly.
  Add an access condition to "keep contributing", for example: "a realistic porting rate (from the D3/M8 port) would
  bring MLXL3 to at least X of the models in test C that I would actually run at 256 GB". Make condition 2 a
  roofline measure (M5), so that "already fast" is not read as a reason to leave.

### M2. Test A's size axis is not "GiB as loaded" and penalizes EXL3 by about 0.3 bpw

- **Where:** PROTOCOL.md:69-70 ("GiB of weights as loaded, embeddings and output head included"). Code:
  `eval/evallib.py:202-210` (`weights_bytes` sums every `.safetensors`/`.gguf` file on disk), used by
  `a_analyze.py:56`.
- **Problem:** `turboderp/Qwen3.8-27B-exl3@3.00bpw` has 333 vision-tower tensors and 39 `mtp.*` tensors in its
  index (checked on HF). `lmstudio-community/Qwen3.8-27B-MLX-4bit` also has 333 vision tensors. Bartowski and unsloth
  GGUFs leave the vision tower in a separate `mmproj` (0.86 GiB, not counted), and self-made `mlx_lm.convert` rows
  drop it. MLXL3 does not load vision weights at all (`results/experiments_fit.md` section 2). The axis therefore
  charges EXL3 and the lmstudio MLX rows about 0.86 GiB, plus the MTP head, that is never resident. At the
  manifest's 25.4e9 parameters that is about 0.27 bpw or more, over half of the 0.5 bpw bar. The manifest's planning
  sizes are also off: `exl3-3.00` is 12.87 GiB on HF against 11.2 in `a_manifest.json`, and `exl3-2.50` is
  11.45 GiB against 9.8. So the tier-1 choice of "rows around the IQ3_XXS size" (11.47 GiB) is partly wrong:
  `exl3-2.50` is the row of matching size, not `exl3-3.00`.
- **Fix:** Define size as the bytes of tensors the text-only forward pass reads: transformer blocks, embedding and
  output head, and no vision, `mmproj` or MTP head, for every format. Compute it from tensor headers, as
  `headroom.py` already does for embeddings, and cross-check it against post-load resident memory. Recompute the
  tier-1 rows from real HF sizes before freezing. The same correction is needed in `headroom.py:125-127` (see M5).

### M3. The EXL3 curve leaves out turboderp's current quants, and the "best other" curve leaves out the current competitors

- **Where:** `a_manifest.json:116-163` (`SCP_*`/`SC_*` marked `"extra": true`, so they are not fitted, per
  `a_analyze.py:107`). PROTOCOL.md:61-67, :85-89.
- **Problem, EXL3 side:** The turboderp repo card (checked 2026-11-30) lists "new self-calibrated quants,
  fractional-K + YAQA" (`SCP_1.75` to `SCP_6.00`) and an earlier "self-calibrated" series (`SC_*`). These come from
  the per-tensor sensitivity pipeline in exllamav3's `doc/optimize.md`. At 3.00 bpw the SCP branch is 12.25 GiB
  against 12.87 GiB for the plain one. The protocol says "the best EXL3 curve counts" but leaves out what is probably
  the best one. There is a twist: MLXL3 may not be able to load SCP. exllamav3 stores half-integer bitrates as
  `16*K` words per tile (`exllamav3/modules/quant/exl3_lib/quantize.py:108-126`), while MLXL3 requires an integer K
  and `shape[2] == 16*k` (`native/src/linear.rs:577-589`, `native/src/codec.rs:26-31`). This is unverified until
  someone loads a file, but if it holds, the best current EXL3 quants run on CUDA and not in MLXL3. That is itself a
  finding about "format vs engine," and a contribution target.
- **Problem, other side:** Published, directly relevant files that are not in the manifest:
  - `ISTA-DASLab/Qwen3.8-27B-GSQ-RCO-GGUF`: non-uniform GGUFs in standard types that run in mainline llama.cpp. The
    `IQ3_XXS`-class file is 10.1 GB, and the card claims it is near the base model on AIME25/GPQA/LiveCodeBench at
    3.0 to 3.5 bpw, ahead of Unsloth UD (method papers arXiv 2604.18556 and 2605.00649, unverified).
  - `nari-labs/Qwen3.8-27B-NariQ-GGUF` (2026-11-20): a trellis-coded GGUF on a llama.cpp fork with experimental
    Metal, citing QTIP, with KL on held-out agent traces (tech report arXiv 2611.26157, unverified).
  - MLX DWQ files, for example `AtomicChat/Qwen3.8-27B-MLX-AD-*-DWQ` with published KL. The protocol promises DWQ
    "if the installed mlx-lm offers them" (:66-67), and it does (`mlx_lm/quant/dwq.py`, also `awq.py`, `gptq.py`,
    `dynamic_quant.py`), but no DWQ row was added.
  - ik_llama.cpp's non-trellis types (`IQ2_KS`, `IQ2_KL`, `IQ3_KS`, `IQ4_KS`; `include/llama.h:206-257`), which are
    the strongest GGUF types in that fork.
  The MLX 2- and 3-bit rows are plain RTN at group size 64 (`a_manifest.json`, `mlx-2bit`/`mlx-3bit`), MLX's weakest
  setting.
- **Why it matters:** The bar is 0.5 bpw. Leaving out the strongest competitors inflates the gap in EXL3's favour,
  and leaving out SCP deflates it. The net sign is unknown, and either error alone can flip condition 1.
- **Fix:** Pre-register a rule of "best published quant of each family at each size, plus the best one the author
  can make on owned hardware, for every family". Put SCP/SC on the fitted EXL3 curve, or on a separate "EXL3
  (needs CUDA engine)" curve if MLXL3 cannot load them. Add GSQ-RCO and NariQ (quality only if the fork will not run
  on the Mac), one MLX DWQ curve (published, or self-made at group size 32), and ik `IQ*_KS` rows. Pin every
  published file to an HF commit hash, not a branch name: unsloth and others re-upload.

### M4. KL on WikiText-2 is the wrong yardstick for this decision, and it treats quantizers unequally

- **Where:** PROTOCOL.md:74-76. `a_analyze.py` header ("Quality is mean KL ... on WikiText-2").
- **Problem:** The formats were calibrated on different text. Bartowski's imatrix data is generic text, Unsloth UD
  and GSQ-RCO are tuned for chat and tasks, turboderp's SC/SCP quants are calibrated on self-generated chat traces,
  and MLX RTN uses no calibration at all. The author's own experiment 11 found that "a quant is good where its
  calibration text was". exllamav3's `doc/optimize.md` (rationale points 1 and 2) argues that for aligned reasoning
  models, raw-corpus KL transfers poorly and evaluation should use held-out self-generated traces. turboderp's,
  NariQ's and AtomicChat's published comparisons all use chat or agent traces. Stage 3 also showed KL misranking
  real behaviour: pruned 2.08 had KL 0.126 against 0.114 for the original, yet passed 159 HumanEval items against
  132, because the original looped.
- **Fix:** Make the primary KL text a held-out, chat-templated, self-generated trace from Qwen3.8-27B in bf16, with
  thinking on, covering the author's real uses (coding, agentic tool turns as in AppWorld, prose). It must be
  disjoint from every quantizer's calibration set. turboderp's `qbench_prompts*.json`, or the protocol's own prompts
  run through `eval/qbench_prompts.py`, would do. Keep WikiText and code as secondary texts. Pre-specify that
  condition 1 is judged on the trace, or that it must hold on every text. Add a bootstrap over windows to give a
  confidence interval on the bpw gap (`a_analyze.py` currently reports a single number from a log-linear
  interpolation), and require the lower CI bound to clear the bar.

### M5. "Kernel headroom" (E1) cannot tell an immature engine from a costly format

- **Where:** PROTOCOL.md:155-159, :234. `headroom.py:115-135`.
- **Problem:**
  (a) Headroom is defined as "best other engine / MLXL3" in effective bandwidth. Trellis decoding spends ALU per
  weight that table-based k-quants and MLX affine dequantization do not. QTIP's speed claims, from the abstract
  (memory-bound inference, a bitshift trellis that decodes in parallel), were shown on NVIDIA GPUs, and Apple GPUs
  have a different ALU-to-bandwidth ratio. A gap against llama.cpp can be the format's cost rather than room left
  in the engine. The one independent Metal trellis data point I found, NariQ on an M3 Pro at about 3.8 tok/s for a
  10 GB file (roughly 38 GB/s), points the same way (the card's own figure, unverified).
  (b) Bytes per token = file size minus embedding (`headroom.py:125-127`). For EXL3 and lmstudio-MLX that includes
  the unread vision tower and MTP head (see M2). This inflates their effective bandwidth by about 10% at 2 bpw and
  moves rows between bit groups.
  (c) The protocol says "test B's rows at 512 tokens," but test B has no 512-token prompt (:107, `speed_b.py`
  `PROMPT_TOKENS = (1000, 8000, 32000)`). `headroom.py` reads `run_eval.py` speed sections instead.
  (d) `--params 27.2e9` in `headroom.py:9` disagrees with `params_non_embedding: 25.4e9` in the manifest.
- **Fix:** Measure the roofline directly. Run a synthetic EXL3 matvec at K = 2, 3, 4 with MLXL3's own kernel on a
  large matrix, compared with a pure read of the same bytes and with MLX `quantized_matmul` at the same byte count.
  MLXL3 has kernel-lab code (`native/src/linear/q27_kernel_lab.rs`) and a `MLXL3_DISABLE_TENSOR_OPS` switch to build
  on. Define headroom as (achievable trellis ceiling) / (MLXL3 end to end), and decide on that. Report the
  cross-engine ratio as context only. Fix the byte count, the prompt length and the parameter count.

### M6. Test F cannot run as written, and its design leans toward GGUF

- **Where:** PROTOCOL.md:164-204. `f_rows.json`.
- **Problem 1, compatibility:** The configs of `MikeRoz/Qwen3.5-397B-A17B-exl3@2.00bpw_H6` and
  `NeuroSenko/...@3.0bpw` and `@4.0bpw` (checked on HF) keep `partial_rotary_factor` only under `rope_parameters` and
  have no `tie_word_embeddings` in `text_config`. This is exactly the Qwen3.5-122B layout that MLXL3 rejected in
  Stage 2, and test D3 is built around it. MLXL3 `4b095ea8` still declares both as required, non-defaulted serde
  fields (`native/src/qwen35.rs:1316-1319`; `Rope` holds only `rope_theta`; `mtp.rs:26` too). The statement at :167
  that this is the largest model "all three Mac stacks claim to run" rests on the README table, not on the code. The
  planned rehearsal on Qwen3.6-35B-A3B (:198-199) will not catch the problem, because that model's config has the
  top-level keys. MLXL3's own hardware matrix also lists the M1 to M4 Ultra portable path as "Not executed"
  (`docs/operations/memory-hardware/apple-silicon-stability-20261030.md:30`), so the $300 block would be the first
  run of MLXL3 on an M3 Ultra.
- **Problem 2, reference:** KL is taken against a bartowski `IQ4_XS` GGUF. The GGUF rows share that anchor's imatrix,
  its grid families and, for some tensors, identical types, so their errors are correlated with the anchor and their
  KL against it is biased low compared with EXL3 and MLX rows quantized independently. The anchor is also only about
  0.4 bpw above the 4-bit rows (`f_rows.json` notes).
- **Problem 3, operational definition:** Condition 4 needs F to "agree with condition 1", but F has three fixed
  points per format, no curve and no `IQ3_XXS` row. The 0.5 bpw gap cannot be computed from it.
- **Problem 4, relevance:** A 397B at 256 GB already fits a 4-bit GGUF (204 GiB). The models where trellis would
  decide whether something fits (GLM-5.2 753B, Hy4 780B, Nemotron-3-Ultra 550B, Beam 501B) run in llama.cpp and not
  in MLXL3 (test C). F therefore tests the regime that matters least for its own title question.
- **Problem 5, power:** A 40-problem HumanEval subset with an 8,192-token limit and thinking on gives no usable
  power. A McNemar test on a few discordant pairs cannot reach p < 0.05 unless the result is lopsided, and Qwen
  thinking routinely runs past 8k tokens. It will mostly measure truncation.
- **Fix:** (1) Before buying the block, patch MLXL3 (serde defaults plus a fallback to `rope_parameters`, the D3
  patch) or rewrite the configs. Rehearse with a checkpoint in the 122B layout, for example the Stage 2 122B
  `4.00bpw`, and rehearse with `MLXL3_DISABLE_TENSOR_OPS=1` on the M5 Max to exercise the portable path the M3 Ultra
  will use. Pre-register the patch. (2) Compute a bf16, or at least Q8_0, reference for the 16 windows off the Mac,
  for example llama.cpp on a high-memory CPU instance or exllamav3 at 8 bpw on rented GPUs (public model and data,
  so allowed by :52-53), and compute KL against that. Cost is likely tens of dollars (unverified). (3) Define
  "agrees" before the run, for example "at matched GiB (±5%), EXL3's KL is lower than the best other row's by more
  than the noise threshold at both the 2- and 3-bit levels". (4) Either justify the 397B as the largest model MLXL3
  can run, and say plainly in the post that the size class where trellis would matter most is untested, or swap to
  a fit-limited model once MLXL3 can run one. (5) Drop the F task test, or replace it with something that has power:
  KL on the chat trace plus a long-context recall check already in `gate_long.py`.

### M7. Condition 1 depends only on the dense 27B, while the 256 GB use case is giant MoE

- **Where:** PROTOCOL.md:59 ("If time allows, the same on Qwen3.6-35B-A3B"), :173-175 (F is skipped if A fails).
- **Problem:** MoE checkpoints put most of their bytes in routed experts. Quantizers handle experts differently:
  Unsloth UD treats experts separately, and exllamav3 itself warns its SC pipeline is "untested on sparse models"
  (`doc/optimize.md`). The author already has an MoE data point that differs from dense behaviour: EXL3 2.08 at
  KL 0.114 against `IQ2_XS` at 0.167, at similar size (`experiments_fit.md` section 7). Because F is conditional on
  A, a dense-only failure stops the study before the regime in the title is ever measured.
- **Fix:** Move Qwen3.6-35B-A3B into tier 1. The author has the bf16 reference, the EXL3 2.08/2.49 quants and the
  GGUFs from Stage 3. Make condition 1 "holds on the dense model or on the MoE", or report both and let F run if
  either holds.

### M8. Ownership and porting are measured on tasks that predict little about the 256 GB future

- **Where:** PROTOCOL.md:139-151. `test_d_runbook.md`.
- **Problem:**
  - D1 is a 27B on a 32 GB Air. For llama.cpp it is done without an imatrix, so the "ownership" quant is worse than
    what the author would publish. It never asks whether each tool chain can quantize a model larger than RAM, such
    as a 400 to 750B model on the 256 GB Studio, which is the real ownership question from March. llama.cpp
    `llama-quantize` streams from mmap, mlx-lm convert loads lazily, and the EXL3 route needs CUDA.
  - It also leaves out the EXL3-on-Mac converter the author has already used: `ponyexl3-convert` matched turboderp's
    quality on the M5 Max (`experiments_fit.md` section 11) and its advanced path converted MoE experts (section 12).
    Predicting that "MLXL3 cannot quantize Qwen on the Mac" (:214) understates EXL3 ownership.
  - D3 replays the author's one known MLXL3 failure. It favours other engines and says little about porting cost,
    which is what "a pull request counts as access" depends on.
  - ik's `IQ4_KT` (D1) cannot run on Metal (see M1), and KT quantization has a CUDA fast path (`cuda_quantize` in
    `include/llama.h:615`), which suggests the CPU route is slow (unverified).
- **Fix:** Add a D1 variant with an imatrix computed from a Q8_0 on the Air or the M5 Max. Add the PonyExl3 route for
  EXL3 with its measured memory and time. Add a written capability check of "quantize a model larger than RAM" per
  stack. Add **D4: a time-boxed port** (for example 8 hours) of one architecture from test C that is missing from
  each engine, such as `hy_v3` or `cohere2_moe` into MLXL3 and mlx-lm. Record lines, hours and whether it works.
  This puts a real number on M1's option (ii).

### M9. The speed rule for choosing a main stack is a single number that does not match the author's workload

- **Where:** PROTOCOL.md:225-226 (decode at 32k tokens, about 4 bits, M5 Max), :102-118.
- **Problem:** The author's real workload, AppWorld with prompts up to about 60k tokens (`experiments_fit.md`
  sections 18 and 20), is dominated by prefill and time to first token, not decode. "About 4 bits" compares formats
  at equal nominal bits, not equal quality: MLX 4-bit at group 64 (4.5 bpw) and `Q4_K_M` differ in both size and KL.
  The rule is decided on a dense 27B, while the Studio will run MoE. Engine and build settings that change speed a
  lot are not pinned: flash attention, KV cache type, ubatch size, and M5 tensor-API use. llama.cpp gates
  `has_tensor` on `MTLGPUFamilyMetal4` (`ggml/src/ggml-metal/ggml-metal-device.m:1148`), and MLXL3 has an M5-only
  TensorOps path.
- **Fix:** Rank on (prefill at 32k, decode at 32k) at **equal KL**, read from test A's curves, on both the dense
  model and the MoE. Pin engine commits, build flags, flash attention, KV type (f16 for all) and batch sizes in a
  table before running. Verify identical rendered prompt token counts across engines for every speed prompt, as was
  done for AppWorld in Stage 3. Report speculative decoding (MTP/DFlash2 against draft models) separately and keep
  it out of step 3 unless every stack is given its best option.

## 4. Minor concerns

1. Condition 1's task part can only veto EXL3, and with 164 near-ceiling HumanEval items and 150 MMLU items it has
   little power. There are 4 other rows × 2 tasks = 8 uncorrected tests (`a_analyze.py:138-145`). State the minimum
   detectable difference, or say plainly that it is a safety check only.
2. HumanEval decoding is greedy with thinking on. Qwen advises against greedy decoding for thinking models because
   of repetition loops, which were the main 2-bit failure in Stage 3. Loop rates also depend on engine numerics.
   Either report loops as their own outcome, or add a sampled run with the recommended settings. MLXL3 refuses
   `seed` (README "Sampling accepts"), so sampled runs cannot be reproduced exactly; record that.
3. Reasoning effort must be the same on every engine: Qwen3.8's template defaults to `xhigh`, and MLXL3 needs
   `MLXL3_REASONING_EFFORT` on the fork (`experiments_fit.md` section 20). Write the setting into the protocol.
4. The noise rule (:97-98) uses a cross-runtime floor from Stage 1 on a 1B model in llama.cpp against mlx-lm. That
   floor was never measured for MLXL3, and the CUDA cross-check (:42-45) accepts up to 0.005 KL, which is about the
   size of differences at 4 bits and above. Measure the MLXL3-vs-exllamav3 difference on the same file at 2 and 3
   bpw, and use it.
5. `params_non_embedding` (25.4e9) converts GiB that include embeddings, the head and (today) vision into "bits per
   weight". Label the gap "GiB-equivalent bpw over 25.4 B parameters" so readers do not compare it with nominal bpw.
6. The protocol says each stack has rows up to 8 bits (:61), but the EXL3 curve stops at 6.00, and MLX 4/5/6/8 come from
   lmstudio-community, not from `mlx_lm.convert` (:66; `a_manifest.json:484-523`). Make the text and the manifest
   agree.
7. The ik rows are assigned to the Air (`a_manifest.json:389-427`) with an unspecified `<imatrix>`. Use bartowski's
   published imatrix for both the ik and the mainline rows, so calibration matches, and note where the ik rows
   actually run.
8. ik_llama.cpp's access is understated. Its runtime supports `qwen35moe` (`src/llama-arch.cpp:38`), but its
   converter registers only the dense `Qwen3_5ForConditionalGeneration`, so `access_audit.py:109-117` marks it "no".
   This does not affect the main-stack choice, but correct the text (`test_c_access.md` already hedges).
9. Test C weights every model equally. For the 256 GB question, also report a "fit-weighted" view: for each model,
   the best quality reachable in each format at a size that fits 256 GB with the author's context length.
10. Condition 3 (median ≤ 14 days) rests on three pull requests. It also ignores the bigger upstream risk shown in
    `test_e_upstream.md`: one maintainer writes 85% of commits, and many commits are agent-authored, so code a
    contributor writes may be rewritten underneath them. Add bus factor and churn in the files a contributor would
    touch (for example, the share of the author's merged lines still present after 60 days).
11. The access definition was changed twice after test C's output (deviations log :259 and :266). The final change
    did not favour MLXL3 (it raised MLX from 17 to 27), but the blog post should say plainly that test C was
    reinterpreted after it was seen.
12. Test B on the Air: a cool-down to a fixed temperature does not stop throttling *during* a 32k prefill on a
    fanless machine. Report energy per token, or the power-normalized rate, alongside tok/s.
13. F timing: at a guessed 10 to 20 tok/s for MLXL3 on the M3 Ultra portable path, the HumanEval rows alone could
    take 3 to 6 hours each (unverified). Loading the 188 to 208 GiB rows needs the GPU wired limit raised
    (`iogpu.wired_limit_mb`), and nobody has confirmed that works on an EC2 Mac host (unverified). Add both to the
    rehearsal. AWS lists 8 Gbps of EBS bandwidth for this instance, which matches the 1,000 MB/s plan.

## 5. Novelty

What is already published:
- **EXL3 against GGUF imatrix and other methods, KL against bpw.** The exllamav3 README and `doc/` charts cover
  Llama-3.1-8B, 70B and Mistral-7B against GGUF imatrix types, AQLM, VPTQ and EXL2. They show EXL3 ahead below about
  4 bpw: for example, on Llama-3.1-8B, EXL3 3.0 bpw has KL 0.053 against GGUF `IQ3_XS` at about 3.3 bpw with 0.092
  (`exllamav3/doc/llama31_8b_instruct_kld_bpw.png`). The README's Qwen 3.8 Flash Next chart compares EXL3 with
  Unsloth UD and NVFP4 on a self-generated trace (`doc/qb_kld.png`): EXL3 3.05 bpw has KL 0.0177 against UD-IQ3_XXS
  with 0.0349. These charts use bpw "excluding embeddings and output head", which this protocol rightly avoids.
- **This exact model.** turboderp's `Qwen3.8-27B-exl3` card publishes KL and perplexity against VRAM charts on
  qbench traces for the plain, SC and SCP quants (I could not open the chart images from this session; what they
  compare against is unverified). NariQ (2026-11-20) publishes trellis GGUFs for Qwen3.8-27B with KL on agent traces
  and DeepSWE/Terminal-Bench results against Unsloth and GSQ-RCO. ISTA-DASLab publishes GSQ-RCO GGUFs with task
  averages against Unsloth UD. AtomicChat publishes MLX DWQ KL for the same model.
- **The method.** QTIP (Tseng, Sun, Hou, De Sa, NeurIPS 2024, arXiv 2406.11235; abstract via proceedings.neurips.cc)
  reports state-of-the-art quality and speed for trellis codes, with speed shown on NVIDIA hardware.

So "EXL3 is ahead of standard imatrix GGUF at 3 bits and below" (prediction :210) is already well supported, and
test A does not need to re-establish it in general. What this study can add, and what I could not find published:
(i) every family, including MLX, measured in one harness against one bf16 reference, on **Mac runtimes**, on a
loaded-bytes axis; (ii) whether the newest GGUF and MLX methods (GSQ-RCO, DWQ, NariQ) have closed the gap at
**matched loaded size**; (iii) whether MLXL3 reproduces exllamav3's quality on the Mac (the CUDA cross-check);
(iv) access, ownership and upstream evidence specific to the Mac, which is the real decision input; (v) speed on M5.
Point the blog post at (ii) and (iv), cite the existing curves, and reuse turboderp's published eval traces where
possible rather than generating new ones.

## 6. Additional data, rows or baselines needed

- Test A rows: turboderp `SCP_2.00/2.20/3.00/4.00` and `SC_2.00_H3/3.00_H4` on a fitted curve (in MLXL3 if it loads,
  otherwise exllamav3 on CUDA, marked as such); `ISTA-DASLab/Qwen3.8-27B-GSQ-RCO-GGUF` (all four); NariQ 2.5 and 3.0
  (quality, on CUDA if the Metal fork fails); one MLX DWQ curve (`AtomicChat` AD rungs or self-made at group 32);
  MLX `mixed_3_4`; ik `IQ2_KS`/`IQ3_KS`/`IQ4_KS`; a PonyExl3-converted EXL3 at 3 bpw as the "own Mac quant" point.
- Qwen3.6-35B-A3B in tier 1, using the existing Stage 3 assets.
- A held-out chat or agent trace as the primary KL text, with a bootstrap CI on the bpw gap.
- A trellis matvec roofline microbenchmark for E1, on the M5 Max and, if F runs, on the M3 Ultra.
- MLXL3 against exllamav3 on the same EXL3 file at 2 and 3 bpw (runtime noise floor).
- MLXL3 with `MLXL3_DISABLE_TENSOR_OPS=1` on the M5 Max, for both KL and speed, so F's M3 Ultra numbers have a
  bridge.
- An off-Mac bf16 or Q8_0 reference for F.
- D4: a time-boxed architecture port per engine; a "quantize a model larger than RAM" capability check per stack.
- A pre-registered table of engine commits, build flags, flash attention, KV cache type, batch sizes and reasoning
  effort for every engine.

## 7. Conflicts of interest and bias risks

The author contributes to MLXL3, maintains a fork with features that are not upstream (8-bit embeddings,
`MLXL3_PRESERVE_THINKING`, `MLXL3_REASONING_EFFORT`), and publishes models (Jima-27B, Jima-35B) that depend on it.
Points where the design could favour EXL3 or MLXL3:
- The `exl3-q8emb` curve (PROTOCOL.md:87-89) gives EXL3 an author-built size saving that the other families are not
  given (for example custom `--tensor-type` overrides in llama.cpp, or DWQ in MLX).
- The "best other" curve leaves out the strongest current GGUF and MLX methods (M3), which inflates the gap.
- The task part of condition 1 can only veto EXL3 and has low power (minor 1), so it rarely will.
- Condition 2 counts a slow MLXL3 as a reason to stay (M1, M5).
- The decision bars (0.5 bpw, 1.5x, 14 days) are stated without justification. Write down why each is what it is
  before freezing.

Points where the design disfavours EXL3, which matter just as much for a fair post:
- The size axis counts vision and MTP for EXL3 (M2).
- SC/SCP quants are excluded (M3).
- D1 ignores PonyExl3 (M8).
- WikiText KL disfavours chat-calibrated quants (M4).
- F's GGUF-family anchor favours GGUF (M6).

The predictions (:210-214) are mostly against MLXL3, and the access redefinition helped MLX, not MLXL3. Both reduce
my concern about motivated design. The remaining risk is in the details above, which is why I ask that both lists be
fixed symmetrically. For the blog post, disclose the fork, the Jima models, and the fact that test C ran before the
protocol was frozen.

## 8. What is done well

- Fixed lists and fixed rows before any downloads, a deviations log with reasons, and written predictions to be
  scored publicly.
- Size measured in GiB rather than nominal bpw, with embeddings and the head included. This is the right instinct;
  it only needs the vision and MTP correction.
- Lessons from earlier stages carried forward: mmap and "memory the process cannot give back", an allocator cap,
  preserve-thinking parity, calibration-text sensitivity, and task tests because KL missed thinking loops.
- Paired McNemar tests per item, a cross-hardware rule for CUDA-sourced quality numbers, and a 24-hour budget hard
  cap with a conditional purchase.
- Test C is a genuinely useful public dataset: release-to-quant latency per format, fork and pull-request access,
  porting lines. Combined with test E's commit history it is already close to answering the main-stack question.

## Sources

- QTIP abstract: https://proceedings.neurips.cc/paper_files/paper/2024/hash/6de2e84b8da47bb2eb5e2ac96c63d2b0-Abstract.html
  (arXiv 2406.11235; arXiv itself was unreachable from this session)
- AWS M3 Ultra Mac instances (GA May 2026; 256 GB; 8 Gbps EBS):
  https://aws.amazon.com/about-aws/whats-new/2026/05/amazon-ec2-m3-ultra-mac-instances-generally-available/ ;
  24-hour minimum and $12.50/h from https://dev.classmethod.jp/en/articles/ec2-mac-m3ultra-metal-pricing-api/
- turboderp Qwen3.8-27B EXL3 card and branch sizes: https://huggingface.co/turboderp/Qwen3.8-27B-exl3
- NariQ: https://huggingface.co/nari-labs/Qwen3.8-27B-NariQ-GGUF (tech report arXiv 2611.26157, not opened)
- GSQ-RCO: https://huggingface.co/ISTA-DASLab/Qwen3.8-27B-GSQ-RCO-GGUF (arXiv 2604.18556, 2605.00649, not opened)
- AtomicChat MLX DWQ: https://huggingface.co/AtomicChat/Qwen3.8-27B-MLX-AD-3.50bpw-DWQ-12.7GB
- Config files checked: `Qwen/Qwen3.5-397B-A17B`, `MikeRoz/Qwen3.5-397B-A17B-exl3@2.00bpw_H6`,
  `NeuroSenko/Qwen3.5-397B-A17B-exl3@3.0bpw` and `@4.0bpw`, `Qwen/Qwen3.5-122B-A10B`, `Qwen/Qwen3.6-35B-A3B`,
  `Qwen/Qwen3.8-27B`, and the nine test C models marked runnable in MLXL3 (all nine have the top-level keys MLXL3
  needs).
- Local sources: exllamav3 `README.md`, `doc/optimize.md`, `doc/*.png`, `exllamav3/modules/quant/exl3_lib/quantize.py`;
  MLXL3 `native/src/qwen35.rs`, `linear.rs`, `codec.rs`, `docs/operations/memory-hardware/apple-silicon-stability-20261030.md`;
  ik_llama.cpp `ggml/src/ggml-metal.m`, `include/llama.h`; llama.cpp `ggml/src/ggml-metal/ggml-metal-device.m`;
  mlx-lm `mlx_lm/LEARNED_QUANTS.md`, `mlx_lm/quant/`.
