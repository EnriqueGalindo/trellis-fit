# Air: machine and engines

Recorded 2026-12-02 on the 32 GB MacBook Air. No test A row was measured on this machine at the time of writing.

## Machine

| | |
|---|---|
| Chip | Apple M4, 10 cores (4 performance, 6 efficiency) |
| Model | `Mac16,13`, MacBook Air |
| Memory | 34,359,738,368 bytes (`sysctl hw.memsize`), 32 GiB |
| macOS | 26.7 (build 25G229), Darwin 25.6.0 |
| Free disk | 20 GiB of 460 GiB after these builds (25 GiB before them) |
| Compiler | Apple clang 21.0.0 (clang-2100.4.1.1); full Xcode is installed, SDK 27.2 |
| Rust | rustc 1.100.1, cargo 1.100.1 |
| CMake | 4.5.1 (Homebrew), Ninja 1.13.2 |

The Air is an M4, so MLXL3 takes the portable Apple Silicon path for EXL3, not the M5-only path the M5 Max
takes (`PROTOCOL.md`, "What runs where").

## Python

| Environment | Python | mlx | mlx-lm | Used for |
|---|---|---|---|---|
| `~/trellis-venv` | 3.12.14 | 0.32.4 | 0.32.2 | every `run_a.py` and `run_eval.py` step on this machine |
| `~/engines/mlxl3-pinned/.venv` | 3.12.14 | 0.32.2 | n/a | the MLX libraries MLXL3 links (`MLXL3_MLX_ROOT`) |
| system `python3` | 3.9.6 | none | none | not used |

Also in `~/trellis-venv`: numpy 2.5.5, transformers 5.25.0, tokenizers 0.23.3, huggingface-hub 2.5.0.

## Engines built for the study

| Engine | Repository | Branch | Commit | Build | Binary |
|---|---|---|---|---|---|
| MLXL3 | github.com/EnriqueGalindo/mlxl3 | `fix/qwen35-config-layout` | `f8cb3ff4c8242df221c9f095a3e85a371fa44ed0` | `scripts/build-engine.sh` with `MLXL3_ENGINE_BACKEND=mlx`, against MLX 0.32.2; reports version 2.0.39, commit `f8cb3ff4c824`, profile release | `~/engines/mlxl3-pinned/build/rust-runtime/mlxl3` (`MLXL3_BIN`) |
| llama.cpp | github.com/ggml-org/llama.cpp | `master` | `779b413a673d8c05b3be7c7108bf5d5e45841f9b` | CMake, Release, `-DGGML_METAL=ON -DLLAMA_CURL=OFF` | `~/engines/llama.cpp/build/bin` (`LLAMA_DIR`) |
| ik_llama.cpp | github.com/ikawrakow/ik_llama.cpp | `main` | `9513b3d44f480fd83fe26fa55eaad77f582019ba` | CMake, Release, `-DGGML_METAL=ON -DLLAMA_CURL=OFF` | `~/engines/ik_llama.cpp/build/bin` (`IK_LLAMA_DIR`) |
| NariQ fork | github.com/nari-labs/nari-llama.cpp | `nariq/b12431` | `2644f7de461c27675eef373faa1776f20b393004` | `python3 nariq/prepare_ui.py`, then CMake, Release, `-DGGML_METAL=ON -DGGML_CUDA=OFF -DLLAMA_BUILD_TESTS=ON`, in `build-metal` | `~/engines/nari-llama.cpp/build-metal/bin` (`NARIQ_DIR`) |

All four commits are the ones `PROTOCOL.md` pins. MLXL3 is a git worktree of `~/mlxl3` at the pinned commit, so that
clone's own branch stays as it was. The four variables are set from `~/engines/study-env.sh`.

Version strings as the binaries report them:

- MLXL3 `runtime-info`: `{"architecture":"aarch64","backend":"mlx","bridge_protocol":1,"chat_enabled":true,"commit":"f8cb3ff4c824","mlx_enabled":true,"profile":"release","version":"2.0.39"}`
- llama.cpp: `version: 1.1.0-dev (build 12881, commit 779b413a6)`
- ik_llama.cpp: `version: 5238 (9513b3d4)`

All three llama-family builds found the Metal framework.

## Checks on this Mac

The NariQ fork's own Metal test passes at `2644f7de`: `./build-metal/bin/test-trellis MTL0` exits 0 with
"TRL1-6: CPU embeddings/bands and backend products/transforms/permutations/batches passed". The protocol pins this
commit because the release the model card names aborts that test on the M5 Max's Metal; the pinned commit passes it
on the Air as well.

## Differences from the M5 Max build (`prefreeze_engines.md`)

- ik_llama.cpp is at `9513b3d4`, the commit the protocol pins, not the `63e7c70e` in the M5 Max record. The
  deviations log gives the reason: `63e7c70` returns garbage for Qwen 3.5-family models on Metal at every quant type.
- Both llama repositories are full clones here, not `--depth 1`, so llama.cpp reports build 12881 instead of
  "build 1". The commit is the same. A full clone is also what lets the NariQ fork's `prepare_ui.py` resolve its Web
  UI; the protocol's `HF_UI_VERSION=b12431` workaround covers the shallow case. `prepare_ui.py` prepared UI
  `b12431`, the same version, SHA-256 `84fe9a3f3162…08894132`.
- Python is 3.12.14, not the M5 Max's 3.14.6, because Homebrew here provides `python@3.12`. The versions the protocol
  pins, mlx 0.32.4 and mlx-lm 0.32.2, match.
- CMake is 4.5.1, against 4.4.5 on the M5 Max. Full Xcode is installed here; the M5 Max had Command Line Tools only.
- transformers 5.25.0 and huggingface-hub 2.5.0, against 5.24.0 and 2.4.0 on the M5 Max.
- The M5 Max record's build table has no NariQ entry. This build follows the protocol's pinned table and the fork's
  `nariq/README-metal.md`.

## Not done

No model file is on this machine, and no row of test A is measured. `eval/refs/`, `eval/wiki.test.raw` and the seven
self-made rows are on the M5 Max and are not copied yet, so `run_a.py machinecheck` has not run. The Air's internal
disk has 20 GiB free against the 190.6 GiB of tier-1 rows plus about 16.3 GiB of references, so the rows need storage
that is not this disk.
