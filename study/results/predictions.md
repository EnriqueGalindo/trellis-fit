# Predictions, scored

The predictions were written in `study/PROTOCOL.md` before any result. The post has to say which were wrong. Each one
is scored against the results file named; "pending" means its test has not run yet.

Test A's numbers are bits per weight at the q3 decision point (the KL of bartowski's `IQ3_XXS`, 3.77 bpw), read from
the GiB each curve needs in `test_a_quality.md` (1 GiB = 0.335 bpw over 25,624,600,064 parameters). Positive means
EXL3 needs fewer bits. "EXL3" is the best EXL3 curve that runs on the Mac (`exl3-sc`, turboderp's self-calibrated
files in MLXL3), as in test A's own metric. These pairwise figures have no intervals; only the decision gaps do.

| # | Prediction | Result | Score |
|---|---|---|---|
| A1 | EXL3 is ahead of the plain GGUF and MLX curves at about 3 bits. | Ahead of bartowski's GGUF by 0.10 (WikiText) and 0.24 (chat); ahead of MLX by 0.85 and 1.03. turboderp's plain EXL3 files alone: +0.04 and -0.05 against bartowski. | Right, by a small margin against GGUF |
| A2 | Against GSQ-RCO and DWQ the gap is under 0.5 bits per weight. | GSQ-RCO: -0.20 and -0.19, so GSQ-RCO is ahead of EXL3, inside 0.5. DWQ: +0.85 on WikiText, and DWQ does not reach the point on chat; EXL3 is far ahead. | Half right: right for GSQ-RCO (though in the other direction from the one implied), wrong for DWQ |
| A3 | The formats are level from about 4 bits. | At `IQ3_M` (4.56 bpw) EXL3 still trails the best other file by 0.71 on chat (90% interval -0.79 to -0.15); the WikiText gap there was not computed. | Wrong |
| A4 | MLXL3 and exllamav3 give the same KL for the same file. | `exl3-3.00`: 0.0689 in MLXL3, 0.0695 in exllamav3. | Right |
| B1 | llama.cpp and mlx-lm finish an agent request faster than MLXL3, mostly because of prefill. | Test B not run. | Pending |
| D1 | mlx-lm and llama.cpp complete D1 to D3. | llama.cpp: all three, on the Air. mlx-lm: D2 and D3 on the Air; D1 failed three times on the Air (GPU timeout while saving) and passed on the M5 Max, after two retries added to the deviations log (`test_d_ownership.md`). | Right for llama.cpp; for mlx-lm only after retries the protocol did not plan |
| D2 | MLXL3 cannot quantize Qwen on the Mac. | Quantization Studio has no EXL3 conversion for `qwen3_5`; no PonyExl3 converter was found on the Air. | Right |
| D3 | The `hy_v3` port does not fit in 16 hours. | D4 was not run (deviations log, 2026-12-09). | Not tested |
| E1 | MLXL3 decoding is bound by arithmetic, with headroom above 1.5. | Needs test B's MLXL3 rows and `headroom.py probe`. | Pending |

The prediction behind the whole study was also wrong, though it was never written as a row: that trellis
quantization would earn its cost at the sizes I run. Condition 1 failed at both decision points, by 0.57 to 0.72 bits
per weight (`test_a_quality.md`).
