# Review synthesis, round two: what still needed fixing

Both reviewers checked their own round-one concerns against the revised protocol and code, and looked for problems
the revision introduced. Both recommend **minor revisions**: the substance of round one is fixed, nothing needs
redesigning.

- `reviewer_1_round2.md`: Reviewer 1 (methods). Addressed: M1. Mostly addressed: M2, M8. Partly: M3 to M7. Four new
  problems (N1 to N4) that could each flip an outcome, and three more (N5 to N7).
- `reviewer_2_round2.md`: Reviewer 2 (domain, decision). Addressed: M2. Partly: M1, M3 to M6, M8, M9. M7 partly
  addressed, the rest declined, and the reviewer accepts the conflict-of-interest reason. Nine items.

Claims re-checked on 2026-11-30 before acting, and all held:
- **Chat text (R1 N1, R2 1).** `llama-perplexity` calls `common_tokenize(ctx, text, true)`, and
  `parse_special` defaults to false (`common/common.h:1208-1214`, `tools/perplexity/perplexity.cpp:310,473`), with no
  flag to change it. So the special tokens in the chat text would not match the reference for any llama.cpp-family row.
- **Recorder (R1 N2).** `ownership.py` let the last note set a task's result, so a D1b note overwrote D1.
- **`SC_*` quants (R2 5).** `SC_3.00bpw_H4`'s trellis tensors are 2, 3, 4 and 5 bits wide (whole numbers), unlike the
  fractional `SCP_*` ones. MLXL3 accepts these.
- **Expert count (R2 3).** MLXL3's fast MoE path needs `experts <= 256` and, for its planner,
  `experts == 256 && top_k == 8` (`native/src/moe.rs:108-117`). The 397B is outside it.
- **Port count (R2 4).** Test C's list holds 10 architectures with a model of at least 100B parameters that MLXL3
  lacks.

## Accepted, and done

| # | Concern | Reviewer | Change |
|---|---|---|---|
| 1 | GGUF-family rows could not be scored on the chat text, and the curve would drop silently | R1 N1, R2 1 | Chat text uses plain-text markers, and the script refuses any special or added token string. A missing chat KL makes the verdict open. A token-match dry run on the anchor before the freeze. |
| 2 | Recorder merged D1b into D1 and D4 into D3 | R1 N2 | Separate tasks; the main-stack rule uses D1 to D3. |
| 3 | Test F could never change the outcome | R1 N3, R2 2 | F runs only if condition 1 holds. "Agrees" now uses test A's gap metric with an interval on both texts, over 395.3 B parameters (measured). |
| 4 | Test F's rehearsal missed the 512-expert path | R2 3 | Rehearse on the 397B's own 2.00 bpw row, normally and with tensor ops disabled. |
| 5 | A fresh pull request could pull condition 4's median down | R1 N4 | Open PRs younger than 14 days are listed, not counted. |
| 6 | Operations per weight not fixed | R1 N5, R2 | Fixed at 10, counted from MLXL3's shader; a higher count is conservative. Scaling made descriptive. |
| 7 | CUDA-only NariQ could count as "best other" | R1 N6 | Rows on machine "cuda" never decide. |
| 8 | D4 judged by perplexity, with no reference for it | R1 N7, R2 4 | Judged by KL against exllamav3 on the same file. The reference is made on the cross-check machine (runbook 5b, quant pinned). |
| 9 | D4 is one easy port, not a rate | R2 4 | Architecture chosen by a fixed rule (only `hy_v3` qualifies). Condition 2 becomes a yearly load (D4 hours x 20 architectures) against a budget B. |
| 10 | Best MLXL3-loadable EXL3 quants missing | R2 5 | `SC_*` rows on MLXL3's EXL3 curve, load-checked before the freeze. |
| 11 | Controls: limit too loose; code and protocol disagreed | R1 M4 | Limit 0.01. A failing engine is dropped and listed, as the protocol says. |
| 12 | Bootstrap fragile | R1 M2 | Window counts checked; rows without full windows listed; dropped replicates reported. |
| 13 | Tasks: settings not pinned, no minimum | R1 M3, R2 9 | Template-default reasoning on every engine; at least 250 paired items. |
| 14 | Speed: matched size favours lower quality; server settings unpinned | R2 8 | Ranked at matched KL; flash attention, KV cache and batch sizes pinned. |
| 15 | No check between the two Macs | R1 M4 | `run_a.py machinecheck`: anchor KL on both within 0.005. |
| 16 | MoE check can never fail | R2 7 | Made descriptive. |
| 17 | "Inconclusive" worded as "does not earn its cost" | R2 | "Not shown to earn its cost"; the post says when the giant-MoE question goes untested. |
| 18 | Access share never spot-checked; ik_llama.cpp Metal unknown | R1 M7, R2 9 | Pre-freeze: spot-load two models per stack, and load one ik `_KS` and one `_KT` row on Metal. |
| 19 | Cross-check runbook still named the code text | R1 M4 | Updated to the chat text. |

## Accepted in part

- **DWQ setting (R2).** Added a group-32 row. A better recipe search (mixed-precision DWQ) was not added: the reviewer
  judged it unlikely to change condition 1, and it costs M5 Max nights.

## Not changed

- **Minor items both reviewers marked "not addressed" and "would not change the decision"** (R1 minor 2, 11, 13, 15;
  R2 minor 2, 3, 8, 9). Logged here so the post can list them as known limits.

## Cost of the changes

- Script work: done in this round.
- Machine time: unchanged in total. The pre-freeze checks add about one M5 Max evening, and the F rehearsal on the
  397B's own row replaces the 122B rehearsal.
- Money: unchanged. The D4 reference runs on the same NVIDIA rental as the cross-check.

## Decision only the author can make

1. **B: how many hours a year you would spend keeping MLXL3 current with new architectures.** Condition 2 compares it
   with D4's hours x 20. For scale, 16 hours per port is 320 hours a year (about 6 hours a week); 8 hours per port is
   160.
