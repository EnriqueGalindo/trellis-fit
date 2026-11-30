# Study protocol: which engine to build on, on a Mac

Status: **draft, not yet frozen.** It freezes when the commit that marks it frozen is pushed, before any result
in `study/results/` exists. Any later change goes in the deviations log at the end, with the date and the reason.

## The question

Is continuing to help develop MLXL3 a good use of my time, or should I pivot to another engine now?

A Mac Studio with 256 GB arrives in March 2027. Until then the machines are a 32 GB MacBook Air, a 128 GB M5 Max
used occasionally, and rented NVIDIA machines on vast.ai.

My priorities, in order:

1. **Access.** The models I want run on my Mac, soon after they are released. Needing a pull request or fork to run
   a model is fine, as long as performance and ownership hold.
2. **Ownership.** I can quantize, edit and patch models and the engine myself, on my own machine.
3. **Performance.** Speed and memory on the hardware I own.

## What is being compared

| Stack | Engine | Format | Language around MLX or ggml |
|---|---|---|---|
| MLXL3 | MLXL3 (MLX + Metal, Rust) | EXL3 | Rust |
| MLX | mlx-lm | MLX safetensors | Python |
| llama.cpp | llama.cpp, Metal backend | GGUF | C++ |
| ik_llama.cpp | ik_llama.cpp | GGUF with trellis types (`IQ2_KT`, `IQ3_KT`, `IQ4_KT`) | C++ |

ik_llama.cpp is included because it is how trellis quantization reaches GGUF. If its trellis types do not run on
Metal, it is measured for quality only, on CUDA.

## What runs where

| Machine | Used for | Not used for |
|---|---|---|
| 32 GB Air | Speed and memory at up to about 20 GiB of weights, ownership tasks | Sustained speed (it has no fan) |
| 128 GB M5 Max, overnight | bf16 reference log-probabilities, test A's tier-1 task tests (about three nights), speed checks comparable to the earlier stages | Anything that needs it on for days at a stretch |
| vast.ai (NVIDIA, Linux) | Making EXL3 quants at any bit rate, quality tests that need many runs | Any speed or memory figure; anything MLXL3 |
| AWS EC2 `mac-m3ultra.metal` (M3 Ultra, 256 GiB, macOS) | Test F before March; long quality runs on a Mac | Speed figures that stand for the M5 Studio |
| 256 GB Studio, March | Test F, and repeating test B on the machine I will keep | |

**Rule for quality numbers from CUDA.** A file's quality figures from CUDA stand in for the Mac only after a
cross-hardware check: the same file run on the Mac and on CUDA, 4 windows of WikiText-2, with mean KL between the two
runs at or below 0.005. Each engine and format is checked once on each CUDA image used. A failed check means that
format's quality tests run on the Mac.

**The AWS Mac is an M3 Ultra, not an M5.** MLXL3 uses its M5-only TensorOps path for EXL3 on M5 with macOS 26.3
and its portable path on M1 to M4 (MLXL3 `docs/operations/memory-hardware/apple-silicon-stability-20261030.md`).
Speed from the M3 Ultra is reported as M3 Ultra speed and never compared directly with M5 rows. It bills a 24-hour
minimum, so its work is batched into planned 24-hour blocks, with models kept on an EBS volume between blocks.

**vast.ai hosts are other people's machines.** Only public models and public data go on them; no tokens with write
access.

## Tests

### A. Quality at equal size

Model: Qwen3.8-27B (dense). If time allows, the same on Qwen3.6-35B-A3B (mixture of experts).

Rows: each stack at roughly 2, 2.5, 3, 4, 5, 6 and 8 bits per weight.

- EXL3: turboderp's published branches. Missing bit rates are made with exllamav3 on vast.ai.
- GGUF: `IQ2_XXS`, `IQ2_XS`, `IQ2_M`, `IQ3_XXS`, `IQ3_M`, `Q4_K_M`, `Q5_K_M`, `Q6_K`, `Q8_0` from a published
  imatrix quantizer, plus `IQ2_KT`, `IQ3_KT` and `IQ4_KT` made with ik_llama.cpp.
- MLX: 2, 3, 4, 6 and 8 bits made with `mlx_lm.convert` on the Mac, plus mixed-precision and DWQ variants if the
  installed mlx-lm offers them.

Size axis: **GiB of weights as loaded**, embeddings and output head included. Nominal bits per weight are recorded
but are not the axis, because formats count them differently.

Measures, using the settings of Stages 1 to 3 (`eval/run_eval.py`):

- KL against bf16: mean, 99th percentile and top-1 agreement, on WikiText-2 (16 windows of 2,048 tokens, second half
  scored). Repeated on a code sample of the same size, because KL depends on the text.
- Perplexity on WikiText-2.
- HumanEval (164, greedy, 12,288-token reply limit), the MMLU sample (150) and `gate_long.py`, on every row of 4 bits
  and below.

Derived figure: for each format, fit KL against GiB and read off **the GiB needed to match the KL of the GGUF
`Q4_K_M` row and of the GGUF `IQ3_XXS` row.** The gap between formats at equal KL, converted to bits per weight, is
the main number of this test.

Files: `study/a_manifest.json` (every row, its source and machine), `study/run_a.py` (runs and resumes),
`study/a_analyze.py` (the fit, the gap and condition 1, method in its header), `study/make_code_text.py` (the code
sample, committed as `eval/code.test.raw`). Two GGUF curves: bartowski (standard llama.cpp types with imatrix) and
unsloth (`UD` dynamic types); the best of them counts as "other". EXL3 is also given with 8-bit embeddings: one
measured row (`exl3-3.00-q8emb`) checks that the saving costs no KL, and the curve is the measured EXL3 curve shifted
by that saving. The best EXL3 curve counts.

**Tiers.** Tier 1 is the 15 rows condition 1 needs (both anchors and the rows each curve has around the `IQ3_XXS`
size), with task tests on the 5 rows nearest that size, one per curve. Tier 2 completes the curves and the task
tests if time allows. The decision is made on tier 1.

Noise rules:

- A KL difference counts only if it is more than twice the cross-runtime noise floor from Stage 1, or 0.005,
  whichever is larger.
- Task differences are tested per item, paired (McNemar, exact). Below p = 0.05 is a difference; anything else is
  reported as no detected difference.

### B. Speed and memory

Rows: each stack at about 2, 4 and 8 bits per weight, Qwen3.8-27B. The Air runs the rows up to about 20 GiB; the
M5 Max runs all.

- Prompt lengths 1,000, 8,000 and 32,000 tokens; 256 generated; median of 3 after one warmup.
- Prefill and decode tokens per second, time to first token, peak memory and memory the process cannot give back.
- Allocator cache capped where the engine allows it (`MLXL3_ALLOCATOR_CACHE_MIB=512`, `mx.set_cache_limit`);
  recorded either way.
- Each run logs SoC temperature and power (`powermetrics`). On the Air, each run starts after a cool-down to a
  fixed temperature, and Air speeds are compared only with each other.
- Speculative decoding as an extra row where an engine has it: MTP and DFlash2 in MLXL3, a draft model in mlx-lm and
  llama.cpp.

**Outer-loop overhead.** One small model that both MLXL3 and mlx-lm support, at the same bit width, same prompt:
decode speed, and the share of each token's time spent in GPU work against host-side work. This settles whether
Python or Rust around MLX matters.

### C. Access

A list of the notable open-weight text models released between 2026-06-01 and 2026-11-30, fixed before checking
any engine (`study/access_list.csv`). For each model and stack:

- Does the engine run the architecture today? (yes / no / with a patch)
- Is a quantized file published? On what date, and how many days after the model's release?
- Can I make the quant myself on a Mac? (test D answers this for one model; here it is read from documentation)

Score per stack: **the share of the list with a working implementation for that stack anywhere** (main branch,
pull request or fork), shown by a published quant in the stack's format that the stack's engine runs on a Mac. The
main-branch share is reported beside it, with the median days from release to a quant. The selection rule is in
`study/access_audit.py`.

**Porting cost.** Because a pull request is an acceptable way to get a model, the cost of writing one matters: for
the same architecture (Qwen 3.5) in each engine, the non-blank lines of model code, and how many code bases a new
architecture must be added to before it runs on a Mac (for EXL3: exllamav3 to make the quant, unless MLXL3's own
converter covers it, and MLXL3 to run it).

### D. Ownership

Three tasks, done on the Air for each stack, with steps, wall time, peak memory and the files touched written down:

1. Quantize Qwen3.8-27B to about 4 bits myself, on the Mac, from the original weights.
2. Edit a published quant: change the precision of the embedding table (done for EXL3 already, `embed_q8.py`).
3. Patch the model code: make the engine load a checkpoint whose config differs from what it expects. The case is
   the config layout of Qwen3.5-122B-A10B, which MLXL3 rejects (Stage 2), applied to Ornith-1.5-9B (same family,
   fits the Air) by `study/d3_config_variant.py`.

Exact commands: `study/test_d_runbook.md`. Records: `study/ownership.py`.

A task that needs a machine I do not own counts as not done on the Mac.

### E. What contributing to MLXL3 would buy

1. **Kernel headroom.** From test B's rows of the dense 27B at 512 tokens: the bytes each engine reads per generated
   token, times its decode speed, gives its effective bandwidth; prefill speed times two FLOPs per parameter gives
   its effective prefill TFLOPS. The same Mac's read bandwidth and fp16 matmul throughput are measured with
   `study/headroom.py probe`. Headroom, per bit-width group = the best other engine's figure divided by MLXL3's;
   MLXL3's share of the Mac's bandwidth is reported beside it.
2. **Upstream record.** For my pull requests and issues on MLXL3 (198, 222, 223; issues 195, 196): days to a first
   response and to a merge. And, from the commit history since 2026-09-01: commits by area (kernels, engine, app,
   Windows) and the number of people with merged commits.

### F. Large model at 256 GB

**Model: Qwen3.5-397B-A17B** (`qwen3_5_moe`), chosen 2026-11-30 before any download. It is the largest model on
the Hugging Face Hub that all three Mac stacks claim to run and that has published EXL3 quants. None of the four
larger models in test C's list runs in MLXL3, so a larger model would leave EXL3 out.

**Budget: one 24-hour AWS block, at most.** No second block is bought, whatever happens in the first. The same
script is run again on the Studio when it arrives, which costs nothing extra.

**Condition.** Test F runs only if test A leaves condition 1 of the decision rule open (EXL3 needs at least 0.5 bits
per weight less than the best other format at the `IQ3_XXS` KL level). If test A already fails condition 1, test F is
not run and the block is not bought.

Rows, all published quants (nothing is quantized for this test):

| Format | Engine | Quants |
|---|---|---|
| EXL3 | MLXL3 | 2.00 (MikeRoz, `2.00bpw_H6`), 3.0 and 4.0 (NeuroSenko, `3.0bpw`, `4.0bpw`) |
| GGUF | llama.cpp | for each EXL3 row, the published file (unsloth or bartowski) nearest in size |
| MLX | mlx-lm | the published quants nearest 2.5 and 4 bits (`m-i/...-2.592bit`, `mlx-community/...-4bit`) |
| Anchor | llama.cpp | the largest GGUF from about 4 bits that loads with the GPU memory cap raised; if none loads, the 3.5-bit GGUF |

The exact files are fixed in `study/f_rows.json` (2026-11-30, from published sizes, before any download).

Measures per row: load time, memory after load and peak; perplexity and KL against the anchor row (16 windows of
WikiText-2, as test A); prefill and decode at 1,000, 8,000 and 32,000 tokens, median of 3. Task tests run only on one
row per format, the one nearest 150 GiB loaded, with a fixed 40-problem HumanEval subset, thinking on, 8,192-token
reply limit. No AppWorld.

**Before the block** (none of this on the Mac's clock):

1. Request the Dedicated Host quota for `mac-m3ultra.metal` and confirm a macOS 26.2 or later image exists for it.
2. Fill a gp3 EBS volume (about 2 TB, throughput raised to 1,000 MB/s) with every row's files from a small Linux
   instance in the same availability zone. Record each file's SHA-256.
3. Rehearse the whole run script end to end on the M5 Max with Qwen3.6-35B-A3B, the same architecture
   (`qwen3_5_moe`) in all three formats, and time each step.

**During the block:** one script, resumable, that writes each row's results as it finishes and pushes them to this
repository, so a failure late in the block loses at most one row. Rows run in a fixed order: anchor first, then
EXL3, GGUF and MLX alternating from the 3-bit level down. Planned time is about 14 hours, leaving 8 hours of slack and
2 for setup.

## Predictions

Written before any result, so the post can say which were wrong. Edit before freezing.

- Test A: EXL3 is ahead at 3 bits and below, and the formats are level from about 4 bits up.
- Test B: llama.cpp and mlx-lm are faster than MLXL3 at every bit rate, most of all on long prompts.
- Test B, outer loop: no meaningful difference between Python and Rust around MLX on the 27B.
- Test C: llama.cpp runs the most of the list, mlx-lm close behind, MLXL3 well behind.
- Test D: mlx-lm and llama.cpp complete all three tasks on the Mac; MLXL3 cannot quantize Qwen on the Mac.

## Decision rule

Written before any result. A, B, C, D, E refer to the tests above.

### Which stack is my main stack

1. Take the stacks whose test C share (implementation anywhere) is within 10 points of the best.
2. Of those, keep the ones that complete all three test D tasks on the Mac. If none does, keep the ones that complete
   the most.
3. Of those, pick the fastest on test B: decode at 32,000 tokens at about 4 bits, on the M5 Max.
4. If two are within 15% on step 3, pick the one whose model code I can change without a rebuild.

### Whether to keep contributing to MLXL3

Keep contributing if **all** of the following hold:

1. **The format earns it.** In test A, EXL3 needs at least 0.5 bits per weight less than the best other format to
   match the `IQ3_XXS` KL level, and no task test at 3 bits or below is worse for EXL3 at matched GiB.
2. **There is room to make it fast.** Test E headroom is at least 1.5x at batch 1 or at batch 512.
3. **Work lands.** Test E shows a median of 14 days or less from pull request to merge.
4. **It holds on a big model.** Test F agrees with condition 1, or test F has not run yet. In that case the decision
   is provisional until it has.

Outcomes:

- **All four hold:** keep contributing, aimed at the kernels test E points to.
- **1 holds, 2 or 3 does not:** the method is worth having on the Mac but this engine is not the place for it.
  Pivot: take trellis quantization to the main stack chosen above (MLX custom kernels, or ik_llama.cpp's trellis
  types on Metal).
- **1 does not hold:** pivot. Trellis quantization does not earn its cost at the sizes I will run.

## What gets published

- This protocol, frozen, before results.
- `study/results/`: one JSON per row, same layout as `results/raw/`, and a summary per test.
- A blog post, working title "Does trellis quantization matter when you have 256 GB?", written from the summaries,
  saying which decision rule outcome happened, including if it is not the one I expected.

## Deviations log

| Date | Change | Reason |
|---|---|---|
| 2026-11-30 | Test C ran before this protocol was frozen. | It needs no Mac and its list was fixed by a rule committed before any engine was checked. Tests A, B, D, E and F have not run. |
| 2026-11-30 | Test C reports two shares per stack: runnable from the engine's main branch, and "a quant in its format is published". | The first run showed 11 models with MLX quants that main-branch mlx-lm cannot load (they need unmerged pull requests). Decided after seeing that output. Decision rule step 1 uses the main-branch share; the other is reported beside it. |
| 2026-11-30 | Test A: two GGUF curves, an EXL3 curve with 8-bit embeddings, tiers, task tests in tier 1 limited to one row per curve. | Task tests take about 4 hours per row on the M5 Max (measured from Stage 3's files), so the full set is weeks of machine time. |
| 2026-11-30 | Test D3 uses Ornith-1.5-9B with the 122B config layout, not the 122B itself. | The 122B does not fit the Air; the layout is what MLXL3 rejected, not the size. |
| 2026-11-30 | Test E1 measured end to end from test B's speeds, not by timing one layer's kernel. | Needs no hooks into each engine's internals, so the same script covers all four. |
| 2026-11-30 | Test F's third EXL3 row is 4.0 bpw, not 3.5. | NeuroSenko's `3.5bpw-opt` branch is the same size as its `3.0bpw` branch (142.8 against 142.3 GiB). |
| 2026-11-30 | Test F capped at one 24-hour AWS block, made conditional on test A, and its rows fixed to published quants. | Cost: the block bills $300 minimum. |
| 2026-11-30 | Test F model named (Qwen3.5-397B-A17B) and AWS M3 Ultra added as a machine. | Test C showed MLXL3 runs none of the four models larger than it; AWS rents a 256 GiB M3 Ultra, so F can run before March. |
| 2026-11-30 | Access redefined: a model reached through a pull request or fork counts. Decision rule step 1 now uses the "implementation anywhere" share; porting cost added to test C. | My definition of access, stated after seeing test C. Replaces the main-branch choice in the row above. |
| 2026-11-30 | First check run had a bug: mlx-lm models are packages, not modules, so every mlx-lm row read "no". | Fixed in `access_audit.py`; only the fixed run is reported. |
