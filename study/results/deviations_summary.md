# Deviations, for the post

The full list is the deviations log in `study/PROTOCOL.md`. This page picks out what the post has to say: every change
made after a result could be seen, which way it leans, and what it changed. Changes made before the freeze
(2026-12-01) or before any number they could affect are listed only by kind at the end.

The stake to keep in mind: I contribute to MLXL3, so the rule breaks ties against it. Changes that favour mlx-lm or
llama.cpp do not touch that conflict, but they can still decide the main stack, so they are listed the same way.

## Made after seeing a result

| Date | Change | Seen before deciding | Leans toward | Effect on the outcome |
|---|---|---|---|---|
| 2026-11-30 | Access redefined: a model reached through a pull request, fork or published quant counts; step 1 uses that share. | Test C's results | mlx-lm | Decisive for step 1. On the main-branch share only llama.cpp passed; under the new definition mlx-lm (28 of 30) passes too. MLXL3 (9) fails either way. |
| 2026-12-02 | `mlx-dwq-3-gs32` made with batch size 2 instead of 4. | `mlx-dwq-3`'s KL (0.178) | none (needed to run at all) | The row differs from `mlx-dwq-3` in batch size as well as group size. No decision rests on it. |
| 2026-12-03 | A second decision point added at the KL of `IQ2_XXS`, with test F made mandatory if only that point passed; turboderp's 1.4-1.8 bpw files added. | Individual rows' KL (no gap had been computed) | EXL3 / MLXL3 (a second chance to pass) | None: condition 1 failed at both points. |
| 2026-12-09 | D4 not run; test E made descriptive. | Test A's verdict | neither | None: after condition 1 failed, outcome (iv) holds whatever D4 and E show. Logged so the post does not imply they ran. |
| 2026-12-15 | mlx-lm D1 retried once with the source on local disk, outcome rule fixed beforehand. | Test D's result | mlx-lm | The retry ran on a USB flash drive and failed; by itself, no effect. |
| 2026-12-15 | mlx-lm D1 run once more, on the M5 Max's internal SSD, not the Air. | The first retry's failure | mlx-lm | **Decisive for step 2.** Without it mlx-lm fails D1 and llama.cpp is the main stack by step 2; with it, both stacks pass and test B decides. The pass cannot tell fast storage from a source that fits in memory (`test_d_ownership.md`). |

The post should say plainly that the two choices that kept mlx-lm in the running (the access definition and the D1
reruns) were both made after seeing the result they changed. If test B picks llama.cpp, neither changed the outcome.
If it picks mlx-lm, both did, and a reader should weigh the result accordingly.

## Not run, or not as planned

| Item | What happened |
|---|---|
| Test F (Qwen3.5-397B on a rented 256 GB Mac) | Not run, by the rule: it runs only if condition 1 holds. The 256 GB giant-MoE question is untested. |
| D4 (`hy_v3` port to MLXL3) | Not run (above). Prediction D3 is untested. |
| D1b (quantize a model larger than memory) | Not run: the 67 GB source fit neither the share nor the Air. Not part of the decision rule. |
| Test A's task part | Not run: it runs only at a decision point where the quality part holds, and neither did. |
| ik_llama.cpp D1, second step (IQ4_KT from the published bf16 GGUF) | Not run: the file had been deleted to make room for D1. Recorded only. |
| Test B's other rows | The main-stack rule needs two rows; the other 18 are descriptive and run after them. |

## Made before any result they could affect (by kind)

- Harness fixes that changed no method: `worker_llama.py` parsing ik's output, `sizes.py` counting the 8-bit
  embedding, `run_a.py next` and `fetch`, `speed_b.py`'s row order (2026-12-01 to 2026-12-09).
- Environment: `datasets` for DWQ; `mlx-dwq-3`'s memory flags (2026-12-01, 2026-12-02).
- Method changes before any gap existed, both against EXL3: the size axis leaves a GGUF's whole MTP block out
  (2026-12-04, removed about 0.065 bpw that favoured EXL3), and a curve whose every file beats a point competes at
  its smallest file (2026-12-05, kept GSQ-RCO in at the 2-bit point).
- The ik `_KT` quants' `--ignore-imatrix-rules` flag (2026-12-04), which only lifted a refusal on tensors outside the
  size axis.
