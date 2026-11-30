# Review synthesis: what to change before freezing the protocol

Two independent reviews, both **major revisions**:

- `reviewer_1_methods.md`: methods, measurement, statistics, reproducibility
- `reviewer_2_domain.md`: quantization and Apple Silicon expertise, fairness, the decision rule

Both used Science's "Instructions for Reviewers of Reports" (technical rigor, data, conflicts) and the Stage 1
Registered Report criteria (soundness and power, closing off choices made after seeing data, outcome-neutral checks).
Neither saw the other's review or my opinion.

The most consequential factual claims were re-checked on 2026-11-30, and all hold:
- turboderp's 27B 2.00 / 3.00 / 4.00 bpw branches are 10.04 / 12.87 / 15.70 GiB. The manifest planned 8.3 / 11.2 / 14.1.
- `evallib.weights_bytes` sums every safetensors file.
- All three published EXL3 quants of Qwen3.5-397B use the config layout that MLXL3's `qwen35.rs:1316-1319` rejects:
  no serde default for `partial_rotary_factor` or `tie_word_embeddings`.
- `task_gate.py` defaults to 3,072 reply tokens.
- `ISTA-DASLab/Qwen3.8-27B-GSQ-RCO-GGUF` (2026-08-28, 1.3 M downloads) and `nari-labs/Qwen3.8-27B-NariQ-GGUF`
  (2026-11-20) exist.

## Where both reviewers agree

| # | Concern | Reviewer 1 | Reviewer 2 | Proposed change |
|---|---|---|---|---|
| 1 | Size axis is file bytes, not bytes loaded. EXL3 files carry weights MLXL3 never loads. The 8-bit-embedding shift (about 0.4 bpw) applies to EXL3 only, through an unmerged fork. | M1 | M2 | Count only the tensors each engine reads for text generation, by tensor name. Compare formats **as published** for the decision; report EXL3 with 8-bit embeddings as what contributing the loader upstream would buy, not as the format. Fix the bpw denominator at one parameter count. |
| 2 | Test F cannot run: MLXL3 rejects all three 397B EXL3 configs. The KL anchor is a GGUF, which favours GGUF. "Agrees" is undefined. | M8 | M6 | Patch MLXL3's config parsing (a pull request upstream, and a test D3 data point), then rehearse on a checkpoint with that layout before buying the block. Reference: a Q8_0 of the 397B run on a rented big-RAM CPU machine. Define "agrees" as a number. |
| 3 | Kernel headroom compares against other engines. It cannot tell a young engine from a format that is costly to decode, and the script cannot read test B's output. | M6 | M5 | Measure MLXL3's trellis matmul against the Mac's own roofline (bandwidth and ALU) with a microbenchmark built on MLXL3's `benchmarks/benchmark_decode_tiles.py` approach. Read speeds from `b_speed.jsonl`. |
| 4 | Task tests: 3,072-token limit instead of 12,288; server errors scored as failures; rows not size-matched; about 30-50% power, and "no difference" counts as a pass. | M3 | (minor) | 12,288 tokens; retry on server errors; size-matched pairs; treat as non-inferiority with a stated margin and a confidence interval, not "p > 0.05 = pass". |
| 5 | Changes made after seeing data are not all logged, and some are undefined (E2 ran before the freeze; "open" and "agrees"). | M7 | minor | Log E2. Define every verdict word. State in the post that access was redefined after test C, and which stacks that changed. |

## Raised by one reviewer, accepted

- **The "keep contributing" rule ignores access** (R2 M1). This is the most important single point. Test C shows access
  is MLXL3's weakest area, and some outcome branches send effort to an engine that can't run the target models.
  *Change:* make the second question a comparison of contribution options with an hours-and-payoff estimate each:
  MLXL3 kernels; MLXL3 architecture ports (cost from a time-boxed real port); EXL3 support inside the main stack;
  no trellis work. Add an access condition.
- **Missing competitors and turboderp's own current EXL3 quants** (R2 M3). *Change:* rule = "best published quant of
  each family at each size, plus the best the author can make on owned hardware". Add GSQ-RCO (mainline llama.cpp),
  NariQ (fork; quality only if it won't run on the Mac), an MLX DWQ curve, and ik `IQ*_KS` rows. Move SCP/SC onto the
  EXL3 curve, or onto a separate "EXL3, needs CUDA engine" curve if MLXL3 can't load them. Pin every file to a
  Hugging Face commit hash.
- **The gap estimator returns "open" exactly when EXL3 wins, and has no uncertainty** (R1 M2). *Change:* keep
  per-window KL so a bootstrap interval can be computed. Make sure every curve has a row on both sides of each target.
  The verdict needs the interval, not just the point estimate, to clear the threshold.
- **Format vs engine** (R1 M4). EXL3 is only measured through MLXL3. *Change:* one EXL3 row also run in exllamav3 on a
  rented GPU (about $2). Near-lossless positive controls per engine (Q8_0, MLX 8-bit, EXL3 6-8 bpw) must show KL near
  zero, or that engine's rows are void. Flag GGUF rows with a token mismatch instead of dropping them silently.
- **Test B controls** (R1 M5): llama.cpp memory measured with mmap off as well as on; temperature logged; prompts
  seeded; the outer-loop pair at matched formats.
- **The 256 GB question is about giant MoE, but condition 1 rests only on the dense 27B** (R2 M7). *Change:* add a
  small MoE check to tier 1 on Qwen3.6-35B-A3B, reusing Stage 3's measured rows.
- **The speed rule doesn't match the workload** (R2 M9). Agent work is prefill-heavy. *Change:* rank on time to finish
  a fixed agent-shaped request (32k prompt, 1k reply) at equal KL, not decode at equal nominal bits.

## Accepted in part

- **WikiText is the wrong yardstick** (R2 M4). Keep WikiText for continuity with Stages 1-3 and with published numbers.
  Replace the Python code sample with self-generated chat traces: the bf16 model answering a fixed public prompt set,
  committed to the repository. That costs nothing extra per row. The decision uses the worse of the two texts.
- **The 0.5 bpw threshold is unjustified** (R1). Keep it, and write down the reason: 0.5 bpw is about 1.6 GiB on the
  27B and about 23 GiB on a 400B model. On a 256 GB machine that is the difference between a model class fitting with
  long context or not.

## Cost of the changes

- **Before the freeze:** about one to two days of script work, plus the MLXL3 config patch.
- **Tier 1 grows** by about 8 KL rows (GSQ-RCO, DWQ, SCP, ik KS, controls) and 1-2 task rows.
- **On the M5 Max:** roughly four nights instead of three.
- **Rented machines:** about $10-30 in total, for the exllamav3 cross-check and the 397B Q8_0 reference.
- **The AWS block** is unchanged: still conditional, still at most one.
