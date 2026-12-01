# ik_llama.cpp, Qwen3.5 architecture on Metal: which commits work

Run 2026-11-30 on the M5 Max, after `prefreeze_checks.md` found that ik_llama.cpp `63e7c70` gives garbage for
`qwen35` models on Metal. Load checks only: one prompt, "The capital of France is", no KL.

**Result: it is a regression from 2026-11-13. The last commit that works is
`9513b3d44f480fd83fe26fa55eaad77f582019ba` (2026-11-12).** At that commit the study's anchor, an `IQ3_KS` quant and
a published `IQ4_KT` quant of Qwen3.8-27B all answer "Paris" with every layer on Metal.

## Method

`prefreeze_ik_bisect_test.sh` builds `llama-cli` at a commit (CMake Release, `-DGGML_METAL=ON`) and asks the prompt
twice: on CPU (`-ngl 0`) and on Metal (`-ngl 99`), greedy. A commit is judged only if the CPU run answers "Paris";
it is good if the Metal run does too. Test model: `lmstudio-community/Qwen3.5-2B-GGUF`, `Qwen3.5-2B-Q4_K_M.gguf`
(commit `bb84e11355a036e28f080c7793fa6d22b7c4e344`), a small dense `qwen35` file that the oldest commits can load.
Files with a multi-token-prediction block, including the one made here from Ornith-1.5-9B, do not load before that
block was supported, so they could not be used across the whole range.

## History of `qwen35` on Metal

Dense Qwen3.5 support landed in `0aa6f7e7` (2026-02-26), 1,109 commits before `63e7c70`.

| Commit | Date | Metal result | Layers on Metal |
|---|---|---|---|
| `0aa6f7e7` (dense Qwen3.5 added) | 2026-02-26 | crash: `GGML_ASSERT(ne10 == ne02)` in `ggml-metal.m` | 25 of 25 |
| `fd16a418` | 2026-03-03 | the same crash | 25 of 25 |
| `7ae6b337` | 2026-07-17 | the same crash | 25 of 25 |
| `2b8d0d50` (Metal `ROPE_MULTI` kernels) | 2026-07-17 | **works** | 25 of 25 |
| `850320be` | 2026-08-26 | answers, but on CPU | 0 of 25 |
| `1a88bc03` | 2026-10-12 | answers, but on CPU | 0 of 25 |
| `a8d29ac0` (Metal device counted for `-ngl`) | 2026-10-12 | **works** | 25 of 25 |
| `308fb08d` | 2026-11-09 | crash | 25 of 25 |
| `9da557ca` (delta-net bug fixes) | 2026-11-10 | **works** | 25 of 25 |
| `41d123e9` | 2026-11-11 | **works** | 25 of 25 |
| `9513b3d4` | 2026-11-12 | **works** (last good) | 25 of 25 |
| `59ca6298` | 2026-11-13 | **garbage** (first bad) | 25 of 25 |
| `4b5fdd06`, `b0f05ddb`, `86704cea`, `a209e5b4` | 2026-11-13 to 11-20 | garbage | 25 of 25 |
| `63e7c70e` | 2026-11-30 | garbage | 25 of 25 |

`git bisect` between `9da557ca` (good) and `63e7c70e` (bad), 131 commits, 7 builds:

```
first bad commit: 59ca629891b79df87bf996932638a70020c02646
Use tensor_get/set_async to copy graph split inputs (#2904), 2026-11-13
 ggml/src/ggml-backend.cpp   | 36 ++++++++++++++++++++++++++++--------
 src/llama-build-context.cpp |  8 +-------
```

The Qwen3.5 graph is cut into many pieces between Metal and CPU (1,346 splits on the 2B model at the oldest
commit), and this commit changed how the inputs of each piece are copied, which fits the symptom. That reading is
not proven: reverting the commit on `63e7c70` conflicts in `ggml-backend.cpp`, so a reverted build was not tested.

## The study's files at the last good commit

ik_llama.cpp `9513b3d4`, `llama-cli -ngl 99 --temp 0`:

| File | Layers on Metal | Answer |
|---|---|---|
| Qwen3.8-27B `IQ3_XXS`, the anchor | 66 of 66 | " Paris. The capital of Germany is Berlin. …" |
| Qwen3.8-27B `IQ4_KT` mix (cHunter789) | 65 of 65 | " Paris. The capital of Germany is Berlin. …" |
| Ornith-1.5-9B `IQ3_KS` (made with `63e7c70`) | 34 of 34 | " Paris. The capital of Germany is Berlin. …" |

The build is in `../tools/ik_llama.cpp-bisect/build/bin` (`llama-cli`, `llama-perplexity`, `llama-quantize`,
`llama-server`, `llama-tokenize`).

## What this changes, and what it does not

- Item 1 of `prefreeze_checks.md` has an answer: pinning ik_llama.cpp to `9513b3d4` lets the ik rows run on Metal.
  The working window is narrow. Between August and today, `qwen35` on Metal crashed, silently ran on CPU, worked,
  crashed, worked for three days and then broke, so the pin should be an exact commit, and the `Q8_0` control is
  what proves it on the day.
- A commit that "answers" is not enough: at `850320be` and `1a88bc03` the answer came from the CPU because no layer
  was offloaded. Any ik speed row should record the offloaded layer count.
- Items 2, 3 and 4 are unchanged at `9513b3d4`: trellis quantization still needs AVX2 or CUDA, `llama-perplexity`
  still processes escapes (no `escape` handling in its `perplexity.cpp`), and `llama-server` still has no `-fit`.
- The regression is not reported upstream yet.
