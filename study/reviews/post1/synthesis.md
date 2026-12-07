# Review synthesis: what to change in blog post 1 before publishing

Two independent reviews of `study/blog/post1_trellis.md` (draft at 46371e7). Both recommend **major revisions**.

- `reviewer_1_methods.md`: methods, measurement, statistics, reproducibility, every number against the data
- `reviewer_2_domain.md`: the QTIP paper, the formats, fairness, novelty

Both used the Science reviewer criteria adapted to a write-up, plus the Registered Report items on researcher degrees
of freedom and outcome-neutral checks. Neither saw the other's review or my opinion. Both were told the post is
deliberately standalone (no decision context, no other tests) and did not ask for that to change.

Both agree the data are sound: Reviewer 1 re-ran `a_analyze.py` and reproduced `test_a_quality.json` exactly, and
every number in the post matches the result files except one number quoted from the paper. The problems are in what
the post claims from the data, and in what it leaves out.

## Claims re-checked (2026-12-07)

| Claim | Held? | How checked |
|---|---|---|
| KT and KS files use different embedding types, and ik's `IQ2_KT` recipe moves tensors the `IQ2_KS` recipe does not (R1 M4, R2 M1) | **Held** | ik_llama.cpp `src/llama-quantize.cpp` at 9513b3d4: an `IQ2_KT`-specific branch sets `attn_qkv` to `IQ3_K`. Embedding sizes in `a_sizes.json` differ in every pair: 0.315/0.324, 0.509/0.472, 0.593/0.630 GiB. |
| With the SCP rows, EXL3's gap is 0.49-0.54 bpw, not 0.57-0.72 (R1 M2, R2 M5) | **Held** | Recomputed with `a_analyze.gap_for`, SCP curve included: -0.539, -0.496, -0.521, -0.486. |
| With each file's own embedding removed (the paper's convention), EXL3-SC is ahead at 3 of 4 points (R1 M3) | **Held** | Recomputed: +0.118, +0.183, +0.090, -0.029. The +0.183 is inflated: `nariq-2.0`'s embedding is recorded as 0.0 GiB (R1 m11, R2 m12), so its size was not reduced. A plausible 0.3 GiB correction brings that point to about +0.08. Still positive. |
| On the post's own metric (bits saved at equal quality), the paper's gain is not largest at 2 bits (R2 M2) | **Held** | From Table 5 (Llama 2 70B, ctx 4096), log-interpolating QuIP#: QTIP saves about 0.36 bpw at 2 bits and 0.52 at 3 bits. |
| QuIP# 3-bit, Llama 2 70B is 3.35, so +0.23 (R1 m1, R2 m1) | **Held** | PDF page 9, Table 5. |
| exllamav3 v1.6.7 can quantize the embedding; 16 bits is a default (R2 M5) | **Held** | `exllamav3/conversion/convert_model.py` at v1.6.7: `--embed_bits` "1-8, or 16 to store unquantized, default: 16"; `util/recompile.py --embed_bits`. |
| NariQ is calibrated on coding-agent traces (R2 M6) | **Held** | NariQ model card, line 25: "trellis-coded ... calibrated on real coding-agent traces". |
| The chat text is mostly reasoning traces (R1 M7) | **Held** | `eval/chat.test.raw` opens with "Reasoning:" blocks; I did not recount the 78% figure. |
| With interpolated curves only, the 2.7-bit chat gap is -0.15 (R1 M6) | **Held** | `test_a_sensitivity.md` needs: EXL3-SC 8.10, ik KS 7.64 GiB, giving -0.154; bartowski 8.04 is within 0.02 bpw of EXL3-SC. |
| "No record" of how the tier-2 rows were chosen (R1 M1) | **Did not hold** | Commit 91e50e1: they are the three rows `run_a.py next` (the bracketing rule written before the freeze) asked for. `mlx-dwq-4` was made on the M5 Max at 095804d. The concern that one of them, `nariq-2.0`, moves a result a lot still stands. |
| The two-Mac agreement of 0.0001 is unsourced (R2 m9) | **Held in part** | It is recorded in commit dacd08d's message and in `results/raw/...IQ3_XXS.gguf__llama-air.json`, but in no results file. |

## Where the reviewers agree

| # | Concern | R1 | R2 | Proposed change |
|---|---|---|---|---|
| 1 | "Isolating the trellis" is not controlled: embedding types differ, the 2-bit recipes allocate bits differently (that recipe difference is the whole 0.3 GiB size gap), KT files were made on a different machine with different flags, and with three KS points the result depends on interpolation | M4 | M1, m16 | Either remake matched pairs (decision 1), or retitle the section "same toolkit" and soften: a small edge for KT at 2.6 and 3.4 bpw, gone or reversed at 4.3, recipe differences included. |
| 2 | EXL3 is shown at less than its best: SCP rows are left out, and the 16-bit embedding is a packaging default (`--embed_bits` exists) | M2, M3 | M5 | Include SCP as "EXL3's best published files (measured in exllamav3)"; say the embedding is a default, not a format limit. |
| 3 | "EXL3's layers do not beat GGUF" and "almost all of it is the embedding" overstate. Under the paper's own convention (layers only), EXL3-SC is slightly ahead at 3 of 4 points | M3 | m3 | Replace with: the trellis-coded layers roughly tie the best GGUF files, from slightly behind to slightly ahead depending on how the embedding is counted. Add the layers-only row to the embedding table; "half to two-thirds" for the 8-bit share. |
| 4 | "Putting the two together" and "how bits are spent matters more than how they are coded" are not supported: the table mixes unlike quantities, its 0.36 is the one family cell that favours non-trellis (on chat the best trellis file leads by 0.53), and allocation was never isolated | M5 | M3 | Drop the table and that conclusion. Replace with what the data do show: the ranking between trellis and codebook files flips with the scoring text. |
| 5 | Which analyses were planned is not disclosed; the post-hoc ones carry the answer to the title | M1 | M7 | A short "what was planned" note (wording below, decision 3). |
| 6 | No conflict-of-interest line about MLXL3 | M8 | (COI section) | One sentence (decision 3). |
| 7 | The chat text, and calibration against test text, drive rankings and are undiscussed; NariQ's calibration is documented, not a guess; but KT's chat edge with a shared imatrix shows calibration is not the whole story | M7 | M6 | Describe the text as the model's own sampled answers, mostly reasoning; cite NariQ's card; add the KT observation; fix "between half and all" (range is 0.44 to 1.16). |
| 8 | Paper number wrong (+0.24 should be +0.23) | m1 | m1 | Fix. |
| 9 | "MLX unusable below 4 bits" too strong: MLX 3-bit (0.204) is near bartowski at similar size | m5 | m5 | "falls off sharply below 4 bits; at 2 bits it is unusable". |
| 10 | Figure 1: plain EXL3 and DWQ discussed but not drawn; gray curves unlabelled; GSQ-RCO matters on chat but is gray | m8 | m6, m7 | Draw plain EXL3 (or drop the sentence); label gray curves at their ends; highlight GSQ-RCO or say it is the best non-trellis file on chat. |
| 11 | "2.37 GiB of an 8.98 GiB file": 8.98 is the text tensors, not the file | m10 | m13 | "of its 8.98 GiB of text-model weights". |
| 12 | `nariq-2.0` embedding recorded as 0.0 GiB (stored as `token_embd.bandNN`) | m11 | m12 | Fix `sizes.py`'s embed pattern; text sizes are unaffected. |
| 13 | MoE paragraph needs its facts (third-party EXL3 files, one bartowski file, earlier stage) | m12 | m14 | Add them, or cut the paragraph. |
| 14 | Remove the editor's note and fill the link | m14 | m17 | Before publishing. |

## Raised by one reviewer, accepted

- **The paper's gain, in bits, is not largest at 2 bits** (R2 M2). In perplexity the gain shrinks with bits; in bits
  saved at equal quality it is about 0.36 at 2 bits and 0.52 at 3. The post measures in bits, so it must compare in
  bits. This changes the frame: the claim to test becomes "trellis gives the biggest quality gains at 2-3 bits
  (as perplexity)", and the post should show both readings. It also exposes the post's real finding: the
  same-toolkit trellis gain here (0.03-0.17 bpw) is several times smaller than the paper's over QuIP#. *Change:*
  add the bits-saved reading of Table 5; mention Llama 3 (Table 7), where QTIP's gains at 3 and 4 bits are large.
- **Most "not trellis" files are QuIP#-style lattice codebooks** (R2 M4). bartowski, unsloth UD and GSQ-RCO use
  llama.cpp's i-quants, which descend from QuIP#'s E8 lattice codebook, QTIP's own baseline. This makes the test more
  relevant to the paper. *Change:* say so in the terms and the paper section. (Lineage taken from R2's sources; I did
  not re-read llama.cpp's PR.)
- **The 2.7-bit numbers are bounds** (R1 M6). Both best competitors enter at their smallest file. *Change:* mark
  them "at least", show the interpolation-only gaps (wiki -0.55, chat -0.15) beside them, drop "the gap is the same
  at 2.7 and 3.8", and say the intervals cover which text windows were drawn, not which files exist. Leaving out one
  file moves the 3.8-bit chat gap from -0.20 to -1.02.
- **Controls test 8-bit kernels only** (R2 m8; R1 m4 on the 6-bit EXL3 controls). *Change:* "so no engine adds
  error of its own at 8 bits"; the low-bit EXL3 path is covered by the exllamav3 cross-check, the others are not.
- **"Files as published" is not true of every row** (R2 m4). The ik files and the sub-4-bit MLX and DWQ files were
  made here. *Change:* reword that bullet.
- **Mixed bit labels** (R1 m9). Use the post's scale throughout, with the format's own label in brackets.
- **Range** (R1 m6). MLX and DWQ 4-bit are at 4.72; say "up to about 4.7 bits".
- **Windows** (R1 m7). Say the second half of each 2,048-token window is scored.
- **"40 prompts"** (R1 m13). The 12 windows cover 38 of the 40.
- **ik's newer trellis types** (R2 m11). Mention that ik's `TQ2_T` family was not tested.
- **Rotation** (R2 m15). One clause: QTIP rotates weights first ("incoherence processing"), and ik's KT reportedly
  does not; so KT tests "a trellis code", not QTIP as published (R2 M1, from a page summary of ik PR 113, unverified).
- **Two-Mac agreement** (R2 m9). Add the machine check to a results file and cite it.

## Accepted in part

- **Row selection** (R1 M1). Accepted: the post should say which files beyond the first set were measured. Declined:
  "no record" of the choice; `run_a.py next` chose them by a rule written before the freeze (commit 91e50e1).
- **Remake KT/KS pairs** (R2 M1's fix). Accepted as the right fix if the section stays; whether to spend a rental on
  it is the author's call (decision 1).

## Declined

None outright. Every major concern held when checked, except the one "no record" detail above.

## Cost of the changes

- **Wording and tables only** (concerns 2-14 and the single-reviewer items): about two hours of editing, one
  re-run of `a_trellis_family.py` and `make_figures.py` with SCP and a layers-only view, and a small `sizes.py` fix.
  No machine time, no money.
- **Matched KT/KS pairs** (decision 1, option A): KT needs an x86 machine with AVX2, so one rental of about 1 hour
  (about $1 at the last rate; the study has spent about $25.46 of the $100 cap) to make three KT and three KS files
  with identical per-tensor recipes, embedding and output types; then one Air night for KL on both texts. About
  2 days of calendar time.
- **What the post can conclude**: the answer to the title moves from "trellis helps a little; spending matters more"
  to roughly: "with everything else held equal, a trellis code is a little better at 2-3 bits on this model (pending
  the matched pairs); EXL3's trellis-coded layers tie the best GGUF files; EXL3 files lose because of a 16-bit
  embedding default; and which format looks best depends on the text you score it on."

## Decisions only the author can make

1. **The trellis-isolation section.** (A, recommended) Remake matched KT/KS pairs on a rental and an Air night;
   the section then actually isolates the quantizer and is the post's strongest evidence. (B) Keep the current pairs,
   retitle it "same toolkit", list the recipe differences, and soften the claim; publish now. (C) Cut the section
   and answer the title from the EXL3 comparison and the paper alone.
2. **Include turboderp's SCP files in the EXL3 comparison?** (Yes, recommended.) They are published EXL3 files and
   were measured in turboderp's own engine; the post is about formats, not Macs. The headline becomes about 0.5 bpw.
3. **Disclosure, within the standalone framing.** Recommended wording, with no mention of any decision or other test:
   *"I fixed the main comparison (EXL3 against the best of the rest at two quality levels) before computing any gap;
   the 2.7-bit level and the rule for files that already beat a level were set after individual file results were
   visible. The embedding check, the ik comparison and the family comparison were added after the results."* and
   *"I contribute to MLXL3, the Mac engine I used to run the EXL3 files."* Use these, change them, or leave either out?
4. **Which text leads.** The ranking flips between WikiText and chat. Present both equally (recommended), or lead
   with one and say why.
