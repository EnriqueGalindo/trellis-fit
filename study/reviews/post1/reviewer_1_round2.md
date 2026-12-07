# Post 1, round two: reviewer 1 (methods)

Checked the revised `study/blog/post1_trellis.md` at commit 4db5ba4 against my round-one concerns, plus
`study/post1_numbers.py`, `results/post1_numbers.md` and `.json`, `results/test_a_machinecheck.md`, the `sizes.py`
change and the redrawn figures. I recomputed every gap in `post1_numbers.md` by importing `post1_numbers.py` without
writing any file (scratch: `/tmp/claude-0/review1/r2.py`). Every point estimate matches. The intervals match to 2
decimals; see N5 for the one difference. No other file was changed.

## Status of round-one concerns

| # | Status | Reason |
|---|---|---|
| M1 planned vs post-hoc | Partly addressed | The "What was planned" paragraph is clear and accurate. It still does not say that 19 planned files were not measured, or how the 4 extra ones were chosen. One clause would cover it. |
| M2 SCP left out | Addressed | SCP is in the format table, the gaps, the family table and Figure 1. The gaps (0.54 / 0.50 / 0.52 / 0.49) match my recomputation. |
| M3 embedding accounting | Addressed | There are now three counts, including layers only, and the text says "roughly tie, about 0.1 behind to 0.2 ahead". A small wording point remains (N4). |
| M4 KT/KS not matched, interpolation | Addressed | The recipe differences are stated, along with the -0.03 to +0.12 interpolation range and the flat edge from 2.6 to 3.4 bits. The comparison with the paper is now in bits. Wording at 4.3 bits needs a tweak (N3). |
| M5 summary table | Addressed | The unlike-for-like table is gone. Both texts now appear in the family table, and "how bits are spent" is no longer claimed. |
| M6 censored 2.7-bit gaps | Addressed | The 2.7-bit gaps are marked "at least" and the collapsed chat interval is explained. The interpolation-only gaps (0.51 / 0.15) and the effect of dropping one NariQ file (0.50 to 0.35) are both given, and both check out. The interval caveat is stated. |
| M7 chat text | Addressed | The text is now described accurately (three-quarters reasoning, 14 of 40 cut off). The ratios are corrected: NariQ 0.34-0.50, SCP 0.44-0.55, bartowski 0.70-1.01, all checked. The KT/KS point against a pure calibration explanation is included. |
| M8 conflict of interest | Addressed | It is disclosed in the caveats paragraph. |
| m1 QuIP# +0.24 | Addressed | Now +0.23. |
| m2 "roughly halves" | Addressed | Removed. |
| m3 GGUF embedding 0.67 | Addressed | Now "0.2 to 0.7 GiB", which matches the manifest (0.196-0.666). |
| m4 controls wording | Addressed | It says 6-bit for EXL3, "at high bit rates", and that low-bit code paths are not exercised. |
| m5 MLX "unusable" | Addressed, with a new error | "Falls off sharply" is fine, but the added parenthesis is wrong (N1). |
| m6 "up to 4.6 bits" | Addressed | Now 4.7. |
| m7 "the standard test" | Partly addressed | "Scoring the second half" was added, but "The standard test" is still there. It is the standard text, not the standard full-set procedure. |
| m8 figures | Addressed | Plain EXL3, SC, GSQ and DWQ are now drawn and every curve is labelled. The ik KS point is back on the chart with a floor of 0.01. The off-chart files are named and the Figure 2 caption is corrected. Legibility is optional (N6). |
| m9 mixed scales | Partly addressed | The promise to give this scale's number beside every file label is not kept everywhere: "MLX 4 bits / 3 bits" and "turboderp's 2.00 file" have none. Minor. |
| m10 "of an 8.98 GiB file" | Addressed | Now "8.98 GiB of text-model weights". |
| m11 nariq-2.0 embedding | Addressed | `sizes.py` now matches banded embeddings and the manifest says 0.196 GiB. Text sizes are unchanged. The layers-only numbers use the fixed value, which I checked. |
| m12 MoE provenance | Addressed | It says UnstableLlama, an earlier round, and one file of each. |
| m13 38 of 40 | Addressed | |
| m14 notes, link, data | Partly addressed | The link is filled in. The editor's HTML note is still at the top and must be deleted before publishing. The bf16 reference logits are git-ignored, so "everything is public" means everything except the references, which the scripts regenerate. Optional clause. |

## New problems introduced by the revision

**N1. "0.204 at 3 bits on WikiText (near bartowski at a similar size)" is wrong. Must fix.**
MLX 3-bit is 3.68 bpw with KL 0.204. Bartowski at a similar size is `IQ3_XXS`: 3.77 bpw, KL 0.0875, less than half
the KL. Interpolating bartowski's curve, it reaches 0.204 at about 3.0 bpw, so MLX 3-bit is about 0.65 bpw behind
bartowski. Delete the parenthesis, or write "about the KL of bartowski's 2.7-bit files, at a full bit more".

**N2. The paper's "bits saved" numbers depend on how you read between the paper's bit rates. Should fix.**
"About 0.4 at 2 bits and 0.5 at 3 (0.41 and 0.59 on Llama 2 7B)" comes from interpolating QuIP# linearly in log
perplexity. I reproduced it: 70B 0.36 / 0.52, 7B 0.41 / 0.59. The post's own rule interpolates log KL, that is, the
log of the *excess* over the full model. The analogue here is log(perplexity minus FP16). Under that rule the same
table gives 70B 0.25 / 0.37 and 7B 0.28 / 0.42.

The qualitative point survives both ways: in bits, the gain is not concentrated at 2 bits. But three statements
overstate the 2-bit figure:
- "about half a bit at both 2 and 3" (and the same phrase in the short version);
- "the paper's 0.4 to 0.6 over QuIP#", which the KT/KS section compares with its own log-KL numbers;
- "QTIP saves about 0.4 bits per weight at 2 bits".

Fix: "about 0.25 to 0.4 bits at 2 bits and 0.4 to 0.6 at 3, depending on how one reads between the paper's bit
rates". In the short version, "a third to half a bit at both". Nothing in the post changes as a result.

**N3. "Not at 4.3" / "gone or reversed at 4.3" is too strong for chat. Small.**
On chat the 4.3-bit gap is +0.05 (+0.00 to +0.10): smaller, not gone. On WikiText it is gone. Write "smaller or gone
at 4.3".

**N4. The 8-bit row is labelled "measured". Small.**
It was measured on one plain 3-bit file (`exl3-3.00`). That file's 1.183 GiB saving is then applied as a shift to the
SCP curve at both levels, including 2.7 bits. The WikiText KL went from 0.0689 to 0.0705 (+2%, about 0.02 bpw), so
"did not change" is slightly generous. Suggest "measured on one file and applied to the others; KL changed by 2% or
less". Similarly, in the intro, "lose by about 0.5 ... because they store the embedding table at 16 bits" should be
"mostly because": the 8-bit table leaves 0.09-0.14 bpw behind.

**N5. Bootstrap count. Trivial.**
`post1_numbers.json` was generated with `--boot 1000` (1,000 replicates per entry), but the post says 2,000. I re-ran
the computation in memory with 2,000 and every interval in the post is unchanged at 2 decimals. Regenerate with the
default before publishing so that the file matches the text.

**N6. Figure 1 legibility. Optional.**
Nothing in the figure is wrong or misleading. The new label column uses long leader lines that cross several curves
(NariQ's leader on WikiText runs across the whole panel). The thin pink dashed GSQ-RCO line is hard to see. Labels
placed directly at each curve's end, where there is room, would read faster.

I checked the other new statements and found them correct or adequately sourced:
- 40 files in eleven formats; up to 4.7 bpw.
- Half a bit is about 1.5 GiB (1.49).
- SCP is the best EXL3 file at every level; at 3.8 bits SCP is ahead of bartowski on WikiText and second to NariQ on
  chat.
- Every value in the family table and the layers-only values from 0.14 to 0.71.
- The IQ2_KT file is 0.30 GiB larger than IQ2_KS.
- The Table 5 perplexity gaps; the Table 7 statement.
- The machine-check file (0.087481 / 0.087547).

The `--embed_bits`, NariQ model card and `attn_qkv`-to-`IQ3_K` claims are sourced in `synthesis.md`. I did not
re-verify them myself.

## Verdict: needs small fixes

All eight major concerns are addressed or nearly so, and the new analysis files reproduce. Before publishing:

1. Fix N1, the MLX/bartowski parenthesis, which is factually wrong.
2. Fix N2, the paper's bits-saved figures and "about half a bit at both 2 and 3".
3. Delete the editor's HTML note.

Recommended, a few words each: N3, N4, N5, m7 ("the standard test"), and one clause on the unmeasured planned files
(M1).
