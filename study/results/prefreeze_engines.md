# Pre-freeze: machine and engines

Recorded 2026-11-30 on the 128 GB M5 Max, before the protocol freeze. No result of tests A, B, D, E1 or F was made.

## Machine

| | |
|---|---|
| Chip | Apple M5 Max |
| Memory | 137,438,953,472 bytes (`sysctl hw.memsize`), 128 GiB |
| macOS | 26.7 (build 25G229), Darwin 25.6.0 |
| Free disk at the start | 2.9 TiB of 3.6 TiB |
| Compiler | Apple clang 21.0.0 (Command Line Tools; full Xcode is not installed) |
| Rust | rustc 1.100.0, cargo 1.100.0 |
| CMake | 4.4.5, installed for this with `uv tool install cmake` (it was missing) |

## Python

| Environment | Python | mlx | mlx-lm | Used for |
|---|---|---|---|---|
| `../tools/PonyExl3/.venv` | 3.14.6 | 0.32.4 | 0.32.2 | every `run_a.py` and `run_eval.py` step here (the earlier stages' environment) |
| `../tools/mlxl3-fork/.venv` | 3.12.13 | 0.32.2 | n/a | the MLX libraries MLXL3 links (`MLXL3_MLX_ROOT`) |
| `../tools/ik-convert-venv` (new) | 3.12 | n/a | n/a | ik_llama.cpp's converter: torch 2.2.2, numpy 1.26.4, transformers 4.57.6, gguf 0.19.0 |
| system `python3` | 3.14.3 | none | none | not used |

Also in the PonyExl3 environment: numpy 2.5.5, transformers 5.24.0, tokenizers 0.23.3, huggingface-hub 2.4.0.
`hf` CLI 2.4.0.

## Engines built for the study

| Engine | Repository | Branch | Commit | Build | Binary |
|---|---|---|---|---|---|
| MLXL3 | github.com/EnriqueGalindo/mlxl3 | `fix/qwen35-config-layout` | `f8cb3ff4c8242df221c9f095a3e85a371fa44ed0` | `scripts/build-engine.sh`, backend `mlx`, against MLX 0.32.2; reports version 2.0.39, commit `f8cb3ff4c824`, profile release | `../tools/mlxl3-study/build/rust-runtime/mlxl3` (`MLXL3_BIN`) |
| llama.cpp | github.com/ggml-org/llama.cpp | `master` | `779b413a673d8c05b3be7c7108bf5d5e45841f9b` (2026-11-30) | CMake, Release, `-DGGML_METAL=ON -DLLAMA_CURL=OFF` | `../tools/llama.cpp-src/build/bin` (`LLAMA_DIR`) |
| ik_llama.cpp | github.com/ikawrakow/ik_llama.cpp | `main` | `63e7c70ee79c2c2e2e08715a5db5f8e519c4a258` (2026-11-30) | CMake, Release, `-DGGML_METAL=ON -DLLAMA_CURL=OFF` | `../tools/ik_llama.cpp/build/bin` (`IK_LLAMA_DIR`) |

Both llama repositories were cloned with `--depth 1`, so llama.cpp's own version string reads "build 1"; the commit is
the one above. Both builds found the Metal framework and embedded the Metal library.

A fourth build was made only for test C's Aion spot load: llama.cpp `e4b620af19f02960dea7a3a81de7c5805aa3a333`
(the commit the quant's model card pins) with `aion-llama.cpp.patch` from `Xylolabs/Aion-1.0-Instruct-2.3B-GGUF`
(patch SHA-256 `68c01a53f805…8d24746`), target `llama-completion`, in `../tools/llama.cpp-aion`.

llama.cpp `779b413` is newer than the `019951e` test C read on the same day; ik_llama.cpp `63e7c70` is the commit
test C read.

## MLXL3 Rust tests on this Mac

`cargo test --locked --no-default-features --features mlx,chat --lib qwen35 -- --test-threads=1` (the MLX check from
MLXL3's `CONTRIBUTING.md`, filtered to `qwen35`, which also selects `qwen35_config`), with `MLXL3_MLX_ROOT` set to
MLX 0.32.2.

**76 selected: 22 passed, 0 failed, 54 ignored.** The 54 ignored tests are marked as needing a local Qwen
checkpoint on a physical Apple GPU and were not run.

Passed, including the tests the config-layout fix added:

- `qwen35_config::tests::current_397b_layout_resolves_factor_from_rope_and_tie_from_top_level`
- `qwen35_config::tests::previous_layout_is_unchanged`
- `qwen35_config::tests::text_config_keys_take_precedence_and_missing_tie_means_untied`
- `qwen35_config::tests::missing_or_mistyped_keys_are_rejected_with_their_location`
- `qwen35::tests::current_and_previous_config_layouts_are_validated_alike`
- `qwen35::tests::invalid_config_is_rejected_before_weight_loading`
- `mtp::tests::current_qwen35_layout_is_read_like_the_previous_one`
- 15 more in `qwen35_config` and `qwen35` (geometry, cursor, binding and replay checks)

## Engines already in `../tools` before this run

| Path | What | Version or commit |
|---|---|---|
| `llama.cpp/llama-b12359` | prebuilt llama.cpp release | build 12359, `b1b770d90` |
| `llama.cpp/llama-b12608` | prebuilt llama.cpp release | build 12608, `93cb37ea7` |
| `llama.cpp/unsloth-b12588-mix-c0c3de8` | prebuilt unsloth build | b12588 mix, `c0c3de8` |
| `mlxl3-engine` | MLXL3 release engine | 2.0.19 (`engine-v2.0.19`) |
| `mlxl3` | MLXL3 source, upstream `main` | `1d0a519f` |
| `mlxl3-fork`, `mlxl3-fork-engine`, `mlxl3-fork-engine-aw` | fork, branch `fit-levers`, and its builds | `0ba118e7` |
| `mlxl3-jima` | fork, branch `jima` | `ae635de2` |
| `mlxl3-pr` | fork, branch `chat-template-kwargs` | `198a721e` |
| `mlxl3-pr2` | fork, branch `http-reasoning-effort` | `77c0dfd1` |
| ik_llama.cpp | none before this run | |

## Models and data downloaded

| What | Source | Commit |
|---|---|---|
| bf16 reference model | `Qwen/Qwen3.8-27B` | `37561816e66b5b9153b1b64c10968c18c1e6f4a0` |
| WikiText-2 | `ggml-org/ci`, `wikitext-2-raw-v1.zip` | `wiki.test.raw` SHA-256 `173c87a53759…e7dd08`, the same file the earlier stages used |
| GGUF anchor | `bartowski/Qwen3.8-27B-GGUF`, `Qwen3.8-27B-IQ3_XXS.gguf` | `87410e7b9a5c21e6ca70c0c9cc5237de909fe621` (the manifest's pin) |
| `exl3sc-3.00` | `turboderp/Qwen3.8-27B-exl3`, branch `SC_3.00bpw_H4` | `86b95530f9d365d90dd24d01a997a8de0cdf6c55` (the manifest's pin) |
| ik load-check source | `ornith-ai/Ornith-1.5-9B` | `489cb97981b8654bcfcf30ce1f94ed1b62e07b53` |
| published `IQ3_KT`, small | `Thireus/Qwen3-4B-Instruct-2507-THIREUS-IQ3_KT-SPECIAL_SPLIT` (399 shards) | `ddb706de97a717f256b73afa8665c0a53a99415c` |
| published `IQ4_KT` of the 27B | `cHunter789/Qwen3.8-27B-i1-IQ4_KS_KT-GGUF`, `Qwen3.8-27B.i1-IQ4_KT-attn_qkv-IQ4_KS.gguf` | `d0670d73b89329d6a414de7f12b9c0eca339ab15` |

The six test C quants and their commits are in `test_c_spotloads.md`.
