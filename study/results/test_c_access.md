# Test C: access

Run 2026-11-30 from a Linux container: Hugging Face metadata plus the engines' source code. No model was loaded.
Script: `study/access_audit.py`. List: `study/access_list.csv`, selected and committed before any engine was checked.
Per-model data: `study/results/access.csv` and `access.json`.

Engines at their default branch on 2026-11-30: llama.cpp `019951e`, ik_llama.cpp `63e7c70`, mlx-lm `bf0446b`,
MLXL3 `4b095ea8`.

## Result

| Stack | Main branch runs it today | A quant in its format is published | Median days from release to first quant |
|---|---|---|---|
| llama.cpp | **27 of 30** (90%) | 29 of 30 (GGUF) | 1 |
| mlx-lm | 17 of 30 (57%) | 27 of 30 (MLX) | 1 |
| MLXL3 | 9 of 30 (30%) | 18 of 30 (EXL3) | 7 |
| ik_llama.cpp | 10 of 30 (33%) | 29 of 30 (GGUF); 1 with trellis (`_KT`) types | 1 |

"Runs it today" means: for llama.cpp and ik_llama.cpp, the architecture is registered in the converter; for mlx-lm,
`mlx_lm.utils.model_package` resolves to a model package that exists; for MLXL3, the `model_type` is in its README's
compatibility table and either an EXL3 quant is published or MLXL3's own converter covers the architecture
(LFM2, LFM2-MoE, Ling/Bailing).

## With access counted through pull requests and forks

Access as redefined on 2026-11-30 (see the protocol's deviations log): a model counts if a working implementation
exists for the stack anywhere, shown by a published quant in its format that the stack's engine runs on a Mac.

| Stack | Implementation anywhere | Main branch only |
|---|---|---|
| llama.cpp (GGUF) | **29 of 30** | 27 |
| mlx-lm (MLX) | **27 of 30** | 17 |
| MLXL3 (EXL3) | **9 of 30** | 9 |

No fork or pull request of MLXL3 adding an architecture was found; EXL3 quants of the other architectures run only in
exllamav3 on CUDA.

## Corrections after the pre-freeze spot loads (2026-11-30)

- **"Implementation anywhere" is now the main branch or a published quant, whichever covers more.** Counting only
  published quants was not a superset of the main branch: Xing4.1-Preview runs on llama.cpp's main branch but has no
  GGUF. The decision rule's step 1 uses this share.

| Stack | Main branch | Quant published | Implementation anywhere (either) |
|---|---|---|---|
| llama.cpp | 27 | 29 | **30 of 30** |
| mlx-lm | 17 | 27 | **28 of 30** |
| MLXL3 | 9 | 18 EXL3 (19 with the one below) | **9 of 30** |

- `has_exl3` is False for Ling-3.0-tiny, but `0xzknw/Ling-3.0-tiny-EXL3-4bpw` is published; the search missed it. It
  changes the published-EXL3 count, not MLXL3's runnable share (MLXL3's converter covers that architecture).
- `params_b` is 0.0 for Ornith-1.0-9B and Ornith-1.0-35B (their safetensors metadata reports about a million
  parameters). The list's rule did not filter on size below 1,000 B, so the list is unchanged.
- Aion-1.0-Instruct's route was a patch file in a quant repository, pinned to one llama.cpp commit, and remote code
  for mlx-lm, not an unmerged pull request. Both count as access under the definition. "Model cards point to
  unmerged pull requests" above holds for the 11 MLX cases, not for this one.
- Spot loads: six of six models load and answer, two per stack (`test_c_spotloads.md`).

## Porting cost: the same architecture in each engine

Qwen 3.5 (`qwen3_5`, `qwen3_5_moe`), non-blank lines, at the commits above:

| Engine | Model code | Notes |
|---|---|---|
| mlx-lm | 559 | `mlx_lm/models/qwen3_5/` |
| exllamav3 | 715 | `architecture/qwen3_5*.py`, including MTP |
| llama.cpp | 1,054 | `src/models/qwen35*.cpp`; converter and architecture tables not counted |
| MLXL3 | 3,474 | `native/src/qwen35.rs` without its 3,600-line test module; shared `moe.rs` (3,797 lines) and `gated_delta.rs` (940) not counted |

Code bases a new architecture must reach before it runs on a Mac:

- **mlx-lm:** one (the model package). The quant is made on the Mac with `mlx_lm.convert`.
- **llama.cpp:** one repository (converter plus model graph). The quant is made on the Mac with `llama-quantize`.
- **MLXL3:** two. exllamav3 must support the architecture to make the EXL3 quant, on CUDA, unless MLXL3's own
  converter covers it (today LFM2, LFM2-MoE and Ling only). Then MLXL3 needs its own Rust runtime for it.

Line counts are a rough proxy: MLXL3's file includes tuned paths the others keep elsewhere, and Rust is more verbose
than Python. The two-code-base point does not depend on line counts.

## What the numbers say

- **llama.cpp runs nearly everything, from its main branch.** The three it does not are Solar-Open2, Maxwell-V1-Flash
  and Aion-1.0; GGUF files exist for all three, made with a fork or a pending change.
- **The MLX community runs ahead of mlx-lm's main branch.** 11 models have MLX quants that mainline mlx-lm cannot load.
  Their model cards point to unmerged pull requests: Hy3 needs mlx-lm PR 1211 (quant published 2026-07-06, still not
  merged on 2026-11-30), MiMo-V2 needs PR 1219. Counting "an MLX quant exists", MLX reaches 27 of 30, level with GGUF.
  The cost is installing mlx-lm from someone's branch.
- **MLXL3 runs 9 of 30, all Qwen 3.5-family or Ling.** EXL3 quants exist for 18 models, made with exllamav3 on CUDA,
  but 10 of those 18 are architectures MLXL3 does not support, so they run only in exllamav3, not on a Mac. Four
  more models have an architecture MLXL3 supports but no EXL3 quant, and MLXL3 cannot make one for Qwen on the Mac.
- **EXL3 quants arrive later:** a median of 7 days, against 1 for GGUF and MLX.
- **The large models are where EXL3 should matter most, and MLXL3 runs none of them.** Four models need about 2 to 3 bits
  to fit 256 GB (GLM-5.2, Hy4-preview, Nemotron-3-Ultra, Beam-1.0). llama.cpp runs all four; mlx-lm main runs two;
  MLXL3 runs none. EXL3 quants exist for two of them (GLM-5.2 after 28 days, Beam after 11).
- **Trellis types in GGUF have almost no ecosystem yet:** one `_KT` quant across all 30 models.

## Limits of this test

- The list leans toward Qwen 3.5-family fine-tunes (10 of 30), because many are published without a `base_model` tag
  and so count as original releases. That favours MLXL3.
- Converter registration is a proxy for llama.cpp and ik_llama.cpp inference support. It is close for llama.cpp; for
  ik_llama.cpp, which forked in 2024, it may understate what loads.
- MLXL3 support is read from its README, not its code.
- Quant repos are found by `base_model` tag and by name. A quant with a wrong tag and an unusual name is missed
  (one is known: `UnstableLlama/Qwen3.6-35B-A3B-exl3-2.08bpw` is tagged as a Qwen3.5-27B quant).
- Days are counted from each repo's creation date. Repos created before the model's repo (renamed, or made public
  late) count as day 0. Two models report 0.0 B parameters from broken safetensors metadata; they stay in the list
  because the rule does not exclude them.
- Nothing was loaded. "Runs" means the engine claims the architecture, not that a given file works.

## Per model

| # | Model | Params (B) | `model_type` | llama.cpp | mlx-lm | MLXL3 | Days to GGUF | to MLX | to EXL3 |
|---|---|---|---|---|---|---|---|---|---|
| 1 | zai-org/GLM-5.2 | 753.3 | `glm_moe_dsa` | yes | yes | no | 1 | 0 | 28 |
| 2 | deepseek-ai/DeepSeek-V4-Flash-0731 | 304.2 | `deepseek_v4` | yes | no | no | 0 | 0 | 0 |
| 3 | openbmb/MiniCPM5-2B | 2.5 | `llama` | yes | yes | no | 0 | 0 | 2 |
| 4 | XingChen-AGI/Xing4.0-29B-A4B | 31.2 | `xing4_0` | yes | no | no | 0 | 2 |  |
| 5 | RecursiveSI/flint | 39.8 | `flint` | yes | yes | no | 0 | 0 | 1 |
| 6 | poolside/Laguna-S-2.1 | 117.6 | `laguna` | yes | yes | no | 0 | 5 | 10 |
| 7 | XingChen-AGI/Xing4.1-Preview | 286.5 | `Xing4.1-Preview` | yes | no | no |  |  |  |
| 8 | tencent/Hy3 | 298.8 | `hy_v3` | yes | no | no | 4 | 0 | 16 |
| 9 | ornith-ai/Ornith-1.5-35B-A3B | 36.0 | `qwen3_5_moe` | yes | yes | yes | 0 | 0 | 1 |
| 10 | nex-agi/Nex-N2.5-mini | 35.1 | `qwen3_5_moe` | yes | yes | yes | 0 | 0 | 1 |
| 11 | upstage/Solar-Open2-250B | 250.3 | `solar_open2` | no | no | no | 1 | 0 |  |
| 12 | Kwaipilot/KAT-Coder-V2.5-Dev | 34.7 | `qwen3_5_moe` | yes | yes | yes | 0 | 1 | 11 |
| 13 | nex-agi/Nex-N2.5-Pro | 396.8 | `qwen3_5_moe` | yes | yes | no quant | 4 |  |  |
| 14 | InternScience/Agents-A1 | 35.1 | `qwen3_5_moe` | yes | yes | no quant | 7 | 7 |  |
| 15 | XiaomiMiMo/MiMo-V2.6-Flash-RL | 310.8 | `mimo_v2` | yes | no | no | 1 | 0 | 1 |
| 16 | inclusionAI/Ling-3.0-tiny | 7.9 | `bailing_hybrid` | yes | yes | yes | 1 | 1 |  |
| 17 | CohereLabs/North-Mini-Code-1.0 | 30.5 | `cohere2_moe` | yes | no | no | 2 | 2 |  |
| 18 | tencent/Hy4-preview | 780.0 | `hy_v4` | yes | no | no | 1 | 1 |  |
| 19 | ornith-ai/Ornith-1.0-9B | 0.0 | `qwen3_5` | yes | yes | yes | 4 | 5 | 48 |
| 20 | ornith-ai/Ornith-1.5-9B | 9.7 | `qwen3_5` | yes | yes | yes | 1 | 0 | 1 |
| 21 | ornith-ai/Ornith-1.0-35B | 0.0 | `qwen3_5_moe` | yes | yes | no quant | 4 | 0 |  |
| 22 | maxwell-model/Maxwell-V1-Flash | 36.8 | `maxwell_moe` | no | no | no | 35 |  |  |
| 23 | inclusionAI/Ling-3.0-flash | 127.5 | `bailing_hybrid` | yes | yes | yes | 2 | 3 | 57 |
| 24 | IFM/K2-Horizon-MoVA-36B-A4B | 37.4 | `k2_horizon` | yes | no | no | 2 | 2 | 21 |
| 25 | InternScience/Sage-A1.5 | 36.0 | `qwen3_5_moe` | yes | yes | yes | 6 | 6 | 7 |
| 26 | microsoft/Aion-1.0-Instruct-2.3B | 2.3 | `aion_instruct` | no | no | no | 0 | 1 |  |
| 27 | nvidia/NVIDIA-Nemotron-3-Ultra-550B-A55B-BF16 | 560.5 | `nemotron_h` | yes | yes | no | 1 | 1 |  |
| 28 | ornith-ai/Ornith-1.5-122B | 125.1 | `qwen3_5_moe` | yes | yes | yes | 3 | 3 | 4 |
| 29 | reflection/Beam-1.0-501B-A23B | 501.3 | `beam` | yes | no | no | 9 | 12 | 11 |
| 30 | tencent/Hy-Memory-30B-A3B | 30.1 | `hy_v3` | yes | no | no | 1 | 1 | 1 |

"no quant": MLXL3 supports the architecture but no EXL3 file exists and MLXL3 cannot convert it on the Mac.
