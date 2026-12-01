# Pre-freeze checks

Run 2026-11-30 on the 128 GB M5 Max. The protocol is **not** frozen. No KL of any quant was computed and tests A,
B, D, E1 and F were not run. Machine, engine commits and downloads are in `prefreeze_engines.md`.

## Summary

| # | Check | Result |
|---|---|---|
| 0 | Machine: at least 96 GB memory and 150 GB free disk | **pass** (128 GiB, 2.9 TiB free) |
| 0 | `eval/wiki.test.raw` from the README's source | **pass** (same SHA-256 as the earlier stages' copy) |
| 1 | MLXL3 `fix/qwen35-config-layout` (`f8cb3ff4`) builds as a release engine | **pass** |
| 1 | MLXL3 Rust tests touching `qwen35_config` and `qwen35` | **pass**: 22 passed, 0 failed, 54 ignored (need a checkpoint on the GPU) |
| 1 | llama.cpp builds with Metal | **pass** (`779b413`) |
| 1 | ik_llama.cpp builds with Metal | **pass** (`63e7c70`) |
| 2 | `run_a.py chat`: no special-token strings left, at least 8 x 2,048 tokens | **pass** (28,876 tokens; committed as `9338f75`) |
| 2 | `run_a.py ref ../models/Qwen3.8-27B`, as written | **fail**: the relative path is resolved from `eval/` (script bug, item 5 below) |
| 2 | `run_a.py ref` with an absolute path: both references made | **pass** |
| 3 | Anchor GGUF token ids match the reference windows, WikiText | **pass** (16,384 of 16,384 positions) |
| 3 | Anchor GGUF token ids match the reference windows, chat, tokenized as `llama-perplexity` does | **pass** (8,192 of 8,192 positions) |
| 3 | The same, chat, with `llama-tokenize`'s defaults | **fail**: escape sequences are processed; this is also how ik_llama.cpp's `llama-perplexity` reads the text (item 3 below) |
| 4 | One `SC_*` EXL3 row loads in MLXL3 | **pass** (`exl3sc-3.00`, "Paris") |
| 4 | ik_llama.cpp: make `IQ3_KS` on the Mac | **pass** (no imatrix needed, 77 s) |
| 4 | ik_llama.cpp: load `IQ3_KS` on Metal | **fail**: it loads and all layers go to Metal, but the output is garbage. On CPU the same file answers "Paris" |
| 4 | ik_llama.cpp: make `IQ3_KT` on the Mac | **fail**: ik refuses trellis quantization without AVX2, AVX512 or CUDA |
| 4 | ik_llama.cpp: load a `_KT` quant on Metal | **pass** for a published Qwen3-4B `IQ3_KT` ("Paris"); **fail** for a published Qwen3.8-27B `IQ4_KT` (garbage on Metal, "Paris" on CPU) |
| 5 | Test C spot loads, two models per stack | **pass**: 6 of 6 (`test_c_spotloads.md`) |
| (protocol 4) | Set **B** in condition 2 | not done here: it is the author's number to set |

Three things have to be settled before the freeze: ik_llama.cpp cannot run the study's model on Metal at this commit
(item 1), `_KT` quants cannot be made on a Mac (item 2), and ik rows would lose their chat KL and their load check
as the scripts stand (items 3 and 4).

## Details

### 0. Setup

Apple M5 Max, `hw.memsize: 137438953472`, macOS 26.7, 2.9 TiB free. Python 3.14.6, mlx 0.32.4, mlx-lm 0.32.2 (the
PonyExl3 environment the earlier stages used; the system `python3` has no mlx). CMake was missing and was installed.
Before this run `../tools` held prebuilt llama.cpp b12359 and b12608, an unsloth build, MLXL3 engine 2.0.19 and four
MLXL3 source trees; no ik_llama.cpp.

### 1. Engines

- MLXL3: `scripts/build-engine.sh` against MLX 0.32.2, 67 s. The binary reports version 2.0.39, commit
  `f8cb3ff4c824`, backend mlx, profile release.
- Tests: `cargo test --locked --no-default-features --features mlx,chat --lib qwen35 -- --test-threads=1`. The
  config-layout tests pass, including
  `current_397b_layout_resolves_factor_from_rope_and_tie_from_top_level` and `previous_layout_is_unchanged`. The 54
  ignored tests are the repository's own "physical GPU and local checkpoint" tests and were not run.
- llama.cpp and ik_llama.cpp: CMake Release with `-DGGML_METAL=ON`; both found Metal and embedded the Metal library.

### 2. Chat text and references

- `run_a.py chat`: 40 exchanges, 105,954 characters, 28,876 tokens, 50 minutes. SHA-256
  `331b06b3e8eeb5271ee95b64534b24a3679ffef1ec14cf91a0fa7f7896eb5e50`. No special or added token string is left.
- `run_a.py ref`: 65 s for both.

| Reference | Windows | bf16 perplexity | bf16 top-1 | Token hash | Size |
|---|---|---|---|---|---|
| `eval/refs/qwen38-27b-bf16` (WikiText) | 16 | 6.175 | 58.5% | `c206c280ac95644f` | 7.6 GB |
| `eval/refs/qwen38-27b-bf16-chat` | 8 | 1.464 | 91.2% | `6d0abeb3eca7d0af` | 3.8 GB |

The references are not committed. `results/raw/Qwen3.8-27B__mlx.json` (the bf16 model's own perplexity) is.

### 3. Token check for the anchor

`study/results/prefreeze_token_check.py`, output in `prefreeze_token_check.json`. `llama-tokenize` (llama.cpp
`779b413`) on `Qwen3.8-27B-IQ3_XXS.gguf`, ids compared with `windows.json` over positions 1,024 to 2,047 of every
window. The model itself is not evaluated.

| Text | As `llama-perplexity` reads it (`--no-parse-special --no-escape`) | Escapes processed (`--no-parse-special`) | `llama-tokenize` defaults |
|---|---|---|---|
| WikiText, 16 windows | match | match | match |
| Chat, 8 windows | **match** (28,876 tokens, the reference's count) | different (28,882 tokens) | different (28,882 tokens) |

**First difference** (escapes processed): window 1, position 1,061. The GGUF side has id 197, a tab character; the
reference has id 4795, the two characters `\t`. Ids around it, GGUF then reference:

```
[1, 471, 1267, 281, 471, 2437, 7434, 82,  197, 94110, 59, 15, 6, 735, 198, 220]
[1, 471, 1267, 281, 471, 2437, 7434, 82, 4795, 94110, 59, 15, 6, 735, 198, 220]
```

The cause is not the tokenizer. The chat text contains backslash sequences written out as text: `\n` and `\t` inside
code, and `\times`, `\text` and `\neq` in LaTeX. `llama-tokenize` turns them into real newlines and tabs before
tokenizing (`params.escape` defaults to true). Across the whole text that changes 34 places and adds 6 tokens, and
the scored halves of windows 1, 3, 4, 5, 6 and 7 no longer line up. WikiText has no backslash, so it is unaffected.

llama.cpp's `llama-perplexity` sets `params.escape = false` (`tools/perplexity/perplexity.cpp:1998`), so the
anchor's `tokens_match_reference` will be true on the chat text. That is the check the protocol asks for, and it
passes. ik_llama.cpp's `llama-perplexity` does not turn escapes off: see item 3 below.

### 4. Load checks

**EXL3 `SC_*` in MLXL3.** `run_eval.py ../../models/Qwen3.8-27B-exl3-SC_3.00bpw_H4 mlxl3 --tests load`: ok, sane,
24 s including load, answer "Paris". Weights 12.53 GiB, which is the manifest's text plus excluded bytes. This wrote
`results/raw/Qwen3.8-27B-exl3-SC_3.00bpw_H4__mlxl3.json` with a `load` section only.

**ik_llama.cpp on Metal.** Ornith-1.5-9B converted to a bf16 GGUF with ik's `convert_hf_to_gguf.py` (18.4 GB, 442
tensors), then quantized with ik's `llama-quantize`, no imatrix. Loaded with ik's `llama-cli -ngl 99 --temp 0`,
prompt "The capital of France is".

| File | Architecture | Backend | Loads | Answer |
|---|---|---|---|---|
| Ornith-1.5-9B `IQ3_KS` (made here, 3.71 GiB; 248 `iq3_ks` tensors) | qwen35 | Metal, 34 of 34 layers | yes | **garbage** ("–andфф命ркоbg不胜收…") |
| the same file | qwen35 | CPU (`-ngl 0`) | yes | " Paris. The capital of Germany is Berlin. …" |
| Ornith-1.5-9B `IQ3_KT` | | | **could not be made** | "Trellis quantization is not supported on CPUs without AVX2 or AVX512 -> aborting", exit 134 after 13 s |
| Qwen3-4B `IQ3_KT`, published by Thireus (253 `iq3_kt` tensors) | qwen3 | Metal, 37 of 37 layers | yes | " Paris. Paris is the capital of France. …" |
| the same file | qwen3 | CPU | yes | the same |
| Qwen3.8-27B `IQ4_KT`, published by cHunter789 (256 `iq4_kt` tensors) | qwen35 | Metal, 65 of 65 layers | yes | **garbage** |
| the same file | qwen35 | CPU | yes | " Paris.\nThe capital of Germany is Berlin. …" |

Controls run to find the cause, same prompt:

| File | Engine and backend | Answer |
|---|---|---|
| Ornith-1.5-9B bf16 GGUF | ik, Metal | garbage |
| Ornith-1.5-9B bf16 GGUF | ik, CPU | "Paris" |
| Ornith-1.5-9B `Q4_K_M` (made with ik) | ik, Metal | garbage |
| the same `Q4_K_M` file | ggml-org llama.cpp `779b413`, Metal | "Paris" |
| MiniCPM5-2B `Q4_K_M` (architecture `llama`) | ik, Metal | "Paris" |
| Qwen3.8-27B `IQ3_XXS`, the study's anchor | ik, Metal, 66 of 66 layers | garbage |

So the `_KS` and `_KT` types run on Metal, and ik's Metal backend works for other architectures. What fails is the
`qwen35` architecture on ik's Metal backend, at every quant type including bf16. Qwen3.8-27B is `qwen35`.

### 5. Test C spot loads

Six of six load and answer "Paris": Aion-1.0-Instruct-2.3B and MiniCPM5-2B in llama.cpp and in mlx-lm,
Ling-3.0-tiny and Ornith-1.0-9B in MLXL3. Aion needs a patch in llama.cpp and `trust_remote_code` in mlx-lm. Details
and the choices made are in `test_c_spotloads.md`.

## What looks wrong in the protocol or the scripts

Nothing below was changed. The study scripts are as they were; the only script added is
`study/results/prefreeze_token_check.py`.

### Blocks a row or a curve

1. **ik_llama.cpp cannot run Qwen3.8-27B on Metal at `63e7c70`.** Every ik row (`ik-control-Q8_0`, the `gguf-ks` and
   `gguf-kt` curves, and ik's rows in test B) runs with `-ngl 999` (`eval/worker_llama.py:45` and `:175`). The
   `Q8_0` control would fail its 0.01 limit and the control rule would drop ik from the decision, so the failure is
   caught, but both ik curves would be lost. Choices: run ik rows on CPU (the protocol's table says Metal, and the
   worker hard-codes the layer count), find an ik commit where `qwen35` works on Metal and pin it, or report it
   upstream and wait.
   **Follow-up, same day:** it is a regression from `59ca6298` (2026-11-13). ik_llama.cpp `9513b3d4` (2026-11-12)
   runs the anchor, an `IQ3_KS` and a published `IQ4_KT` of the 27B on Metal. See `prefreeze_ik_metal_bisect.md`.
2. **`_KT` quants cannot be made on a Mac.** The manifest's `ik-IQ2_KT`, `ik-IQ3_KT` and `ik-IQ4_KT` rows have a
   `make` command for ik's `llama-quantize` and are assigned to the Air; the protocol lists "self-made quants (ik,
   DWQ)" under the M5 Max. ik needs AVX2, AVX512 or `--cuda-quantize` for trellis types. These rows need an x86 or
   CUDA machine, or published files. One published `IQ4_KT` mix of Qwen3.8-27B exists
   (`cHunter789/Qwen3.8-27B-i1-IQ4_KS_KT-GGUF`, 13.75 GiB); no `IQ3_KT` or `IQ2_KT` of this model turned up in a quick search. The
   `_KS` rows can be made on the Mac.
3. **ik rows would lose their chat KL.** ik's `llama-perplexity` processes escape sequences in the `-f` text
   (`common/common.cpp:963`, default true, and its `perplexity.cpp` never turns it off), so its tokens differ from
   the reference in six of the eight chat windows and `worker_llama.py` skips the KL. That makes the chat verdict
   "open" for both ik curves. Passing `--no-escape` for ik rows fixes it. The NariQ fork was not built here and
   should be checked for the same thing.
4. **ik rows fail the load check, and `run_a.py kl` then skips their KL.** `worker_llama.py` starts `llama-server`
   with `-fit off`; ik's server answers "error: unknown argument: -fit" and exits (tried here). `run_a.py kl` runs
   `--tests load,ppl`, and `run_eval.py` skips the remaining tests when the load fails.
5. **`run_a.py ref BF16_DIR` fails with a relative path.** `ref()` passes the path unchanged to `run_eval.py`, which
   runs with `cwd=eval/`, so `../models/Qwen3.8-27B` becomes `trellis-fit/models/Qwen3.8-27B` ("no such model
   path"). `chat` resolves the same argument from the caller's directory, so the two documented commands behave
   differently. An absolute path works.

### Affects what test A measures

6. **The chat text is mostly reasoning, and less than half of the prompts are scored.**
   - 18 of 40 replies stop at the 1,024-token limit; 12 of 40 never reach an answer.
   - The eight scored windows cover the first 16,384 of 28,876 tokens, which ends inside exchange 23. Prompts 24 to
     40 are never scored.
   - The `Reasoning:` marker the script's header promises never appears: mlx-lm's reply does not include the opening
     `<think>`, so the reasoning follows `### Assistant` directly. `Answer:` appears 28 times.
7. **The bf16 model's perplexity on the chat text is 1.46, with 91% top-1.** The text is its own greedy output, so
   most scored positions are near-certain for the reference. Chat KL will be small numbers dominated by a few
   uncertain positions; worth knowing before the 0.5 bits-per-weight interval is read on it.

### Test C data

8. `access.csv` has `params_b` 0.0 for Ornith-1.0-9B and Ornith-1.0-35B (Hugging Face reports about a million
   parameters for them), which breaks any ordering by size.
9. `access.csv` has `has_exl3` False for Ling-3.0-tiny, but `0xzknw/Ling-3.0-tiny-EXL3-4bpw` is published.
10. "Implementation anywhere" is counted as "a quant is published", which is not a superset of the main-branch
    share. From `access.csv`: llama.cpp main 27, GGUF published 29, either 30 (Xing4.1-Preview is supported on main
    but has no GGUF); mlx-lm main 17, MLX published 27, either 28.
11. For Aion, "pull request or fork" turned out to be a patch file in a quant repository, pinned to one llama.cpp
    commit and no longer applying to `master`, and remote code for mlx-lm. Both count as access under the current
    definition; the write-up says such models' cards "point to unmerged pull requests", which is not the case here.

### Smaller

12. The engine commits for tests A and B are not pinned in the protocol. llama.cpp's `master` moved between test C
    (`019951e`) and this run (`779b413`) on the same day. The commits in `prefreeze_engines.md` could be the pins.
13. Worker defaults look for engines inside the repository (`E.ROOT / "tools"`), while the README says `../tools`.
    `MLXL3_BIN`, `LLAMA_DIR` and `IK_LLAMA_DIR` must always be set.
14. The commands are written as `python3 …`, but the system `python3` has no mlx. They need the PonyExl3 environment
    active.
15. `.gitignore` covers only `eval/refs/*/*.npy`. Each reference's `meta.json` and `windows.json` show as untracked,
    and `meta.json` stores the absolute local model path. They were left uncommitted.
16. `evallib.save_section` stores the absolute model path. In the two raw files committed here the home directory
    was replaced with `~`, as in the earlier stages' files.
17. MLXL3's load check asks a chat question ("What is the capital of France? Answer with just the city name."), not
    the bare completion the other workers use, because `mlxl3 run` always applies the chat template.
18. A raw result file for a test A row now exists before the freeze
    (`Qwen3.8-27B-exl3-SC_3.00bpw_H4__mlxl3.json`). It holds the load check only.
