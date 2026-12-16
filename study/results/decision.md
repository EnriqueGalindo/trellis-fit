# Decision

The two questions in `study/PROTOCOL.md` ("Decision rule"), each step with the result it rests on. Status as of
2026-12-16: the trellis question is decided; the main stack waits on test B's two deciding rows.

## Where trellis work goes: (iv), no trellis work

| Condition | Result | Source |
|---|---|---|
| 1. The format earns it | **Fails** at both decision points. At the KL of `IQ3_XXS`, EXL3 needs 0.57 (WikiText) and 0.72 (chat) bits per weight more than the best other file; at `IQ2_XXS`, 0.57 and 0.61. Every 90% interval is below zero. | `test_a_quality.md` |
| 2. MLXL3 can reach the models at an acceptable cost | Not tested: D4 not run. | deviations log, 2026-12-09 |
| 3. Room to make MLXL3 faster | Descriptive only: E1 from test B's MLXL3 rows, pending. | `headroom.py` |
| 4. Work lands upstream | Descriptive only: E2 part one done, part two (days to response and merge) not run. | `test_e_upstream.md` |
| 5. It holds on a big model | Not run: test F runs only if condition 1 holds. | |

Condition 1 failing settles it: the outcome table gives (iv), "trellis quantization was not shown to earn its cost at
the sizes I run". Because it failed on the 27B, the 256 GB giant-MoE question went untested.

## Which stack is my main stack: pending test B

| Step | Rule | Result |
|---|---|---|
| 1. Access | Keep stacks within 10 points of the best share (implementation anywhere). | llama.cpp 30 and mlx-lm 28 of 30 kept; MLXL3 9 out (`test_c_access.md`). Uses the access definition changed after test C (`deviations_summary.md`). |
| 2. Ownership | Of those, keep the ones that complete D1, D2 and D3 on the Mac. | Both kept. llama.cpp completed all three on the Air. mlx-lm completed D2 and D3 on the Air and D1 only on the M5 Max, after two runs added to the deviations log once D1 had failed (`test_d_ownership.md`). Without those runs, llama.cpp would be the main stack at this step. |
| 3. Performance | Shortest agent request time (32,000-token prompt, 1,000-token reply) on the M5 Max, each stack at its test B row nearest the anchor's WikiText KL (0.0875). | Rows: llama.cpp `gguf-IQ3_XXS` (11.24 GiB, KL 0.0875), mlx-lm `mlx-4bit` (14.09 GiB, KL 0.0633). **Pending.** |
| 4. Tie-break | Within 15% at step 3: the stack whose model code I can change without a rebuild. | mlx-lm, if needed. |

Fill in step 3 from `python3 study/speed_b.py table` once the two rows have run, then state the main stack here and
in the post.
