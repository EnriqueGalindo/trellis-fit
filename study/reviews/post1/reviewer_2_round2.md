# Reviewer 2, round two: post 1 (commit 4db5ba4)

Scope: whether each round-one concern is addressed in the revised `study/blog/post1_trellis.md`, and whether the
revision introduced anything wrong or misleading. I checked the new numbers against `results/post1_numbers.md`,
`test_a_quality.md`, `test_a_trellis_family.md`, `test_a_machinecheck.md`, the corrected `a_manifest.json`
(`nariq-2.0` embedding 0.196 GiB), the redrawn figures, and the QTIP PDF (Tables 5 and 7). I took the author's
decisions in `synthesis.md` as given: KT/KS softened rather than remade, SCP included, both disclosures, both texts
equal, and the repository linked as is.

**Verdict: needs small fixes.** Every major concern is addressed or partly addressed in a way that matches the
author's decisions. The revision is much better. It introduced two small errors and one unhedged claim, and all
three need fixing before publication. Each is a wording change of a line or two.

---

## 1. Round-one concerns

| # | Status | Reason |
|---|---|---|
| M1 KT/KS not controlled | **Partly addressed (as decided)** | The section is retitled and softened ("not a clean pair"). It names the differences in embedding type and recipe and says the linear-attention `attn_qkv` promotion makes up most of the 0.3 GiB. The Figure 2 caption is fixed and the claim is called "suggestive, not clean". No matched remake, by the author's choice. The one thing still missing is in item 3 below. |
| M2 Paper read in perplexity vs bits | **Addressed** | The bits-saved reading of Table 5 and the Llama 3 remark are added. The post now says its 0.03-0.17 is small against the paper's 0.4-0.6. Two precision nits are in item 4 below. |
| M3 Conclusion not supported, WikiText row chosen | **Addressed** | "How bits are spent…" is gone. The family table shows both texts with intervals, and the short version says the ranking depends on the text. |
| M4 "Not trellis" files are QuIP#-style codebooks | **Addressed** | The new "Codebook" definition places i-quants in the QuIP# lineage and calls them "the kind of method QTIP set out to beat". No codebook-type column was added, which is acceptable. |
| M5 SCP left out; embedding is a default, not a limit | **Addressed** | SCP is in the table, the figure and every gap. `--embed_bits` is mentioned. GGUF embedding sizes are given as 0.2-0.7 GiB. A layers-only count is added, with its bias toward EXL3 stated. One small residual is in item 6 below. |
| M6 Calibration data vs the test texts | **Partly addressed** | NariQ's card is cited, SC/SCP are called "self-calibrated", and the KT/KS observation is added. Two gaps remain. "Self-calibrated" is not explained as "calibrated on the model's own sampled output", which is the reason it matters for this chat text. Nothing is said about the calibration data of unsloth, bartowski or GSQ-RCO. Acceptable for a blog. |
| M7 Planned vs post hoc | **Addressed** | The "What was planned" paragraph is accurate against the deviations log. |
| m1 +0.24 | Addressed | Now +0.23. |
| m2 Output layer excluded in paper | Addressed | |
| m3 "Almost all" vs measured share | Partly addressed | The top now says "about 0.5 … because they store the embedding table at 16 bits", and later "almost all of it the table". The measured 8-bit re-pack closes 0.40 of 0.49-0.54, about 75-80%. "Most" would be exact. |
| m4 "Files as published" | Addressed | The ik and low-bit MLX exceptions are stated. |
| m5 MLX "unusable" | Addressed in wording | But see new issue N2. |
| m6 Plain EXL3 / DWQ not drawn | Addressed | Both are drawn in grey and labelled. |
| m7 GSQ-RCO grey | Addressed | GSQ-RCO is coloured and discussed. |
| m8 Controls do not test low-bit kernels | Addressed | |
| m9 Two-Mac 0.0001 unsourced | Addressed | `test_a_machinecheck.md` (0.087481 vs 0.087547). The post does not cite it, but the repository is linked. |
| m10 "GGUF has borrowed trellis codes" | Addressed | Removed. |
| m11 ik's newer trellis types | Addressed | |
| m12 `sizes.py` banded embedding | Addressed | The regex is fixed and `nariq-2.0` now reads 0.196 GiB. |
| m13 "8.98 GiB file" | Addressed | |
| m14 MoE remark | Partly addressed | UnstableLlama and "one file of each" are now named. The likely smaller embedding share in a 35B-A3B file, which would shrink EXL3's handicap there, is not mentioned. Optional. |
| m15 Rotation | Partly addressed | The "Trellis" definition now explains QTIP's rotation. The post never says that ik's KT reportedly does not rotate, which was the point of raising it. See item 3. |
| m16 KT/KS interval caveat | Addressed | The section gives the range under other interpolations (−0.03 to +0.12 at 2.6 bits, WikiText, from reviewer 1's table), and the short version says the pair is "not perfectly matched". |
| m17 HTML note block | **Not addressed** | The "Notes for Enrique, delete before publishing" comment is still at the top. It must be removed before publishing. |

---

## 2. New problems introduced by the revision

### N1. "At least" and "at most" are wrong for the 2.7-bit chat cells (needs fixing)

**Where:**
- The EXL3 table: "chat | at least 0.50 more".
- The embedding table: "-0.50 or worse", "-0.10 or worse", "+0.23 at most" in the 2.7 bpw chat column.
- The sentence "the real gap could be larger, hence 'at least'".

**Problem.** On chat at the 2.7-bit level, *both* sides enter at their smallest file:
- turboderp's SCP 1.75 file has chat KL 0.2125, already better than the anchor's 0.2793, so it enters at ≤ 7.76 GiB;
- NariQ enters at ≤ 6.28 GiB.

EXL3's true need could be smaller as well as NariQ's, so the gap has no known direction of error. The post itself
says "both ends are fixed files". The bounds are valid on WikiText at 2.7 bits, where SCP is interpolated (8.31 GiB).

**Fix.** In the chat cells at 2.7 bits:
- write "about 0.50 more (both sides at their smallest file; could be larger or smaller)";
- drop "or worse" and "at most" from the three chat-column cells;
- keep "at least", "or worse" and "at most" for WikiText.

### N2. MLX at 3 bits is not "near bartowski at a similar size" (needs fixing)

**Where:** "KL 0.063 at 4 bits and 0.204 at 3 bits on WikiText (near bartowski at a similar size)".

**Problem.**
- At 3 bits: `mlx-3bit` is 3.68 bpw, KL 0.204. bartowski's `IQ3_XXS` is 3.77 bpw, KL 0.0875, about 2.3 times lower.
  MLX 3-bit is nearer bartowski's `IQ2_XXS` (0.281 at 2.69 bpw), a file one bit smaller.
- At 4 bits the parenthesis roughly holds: `mlx-4bit` 0.063 at 4.72 bpw against `IQ3_M` 0.053 at 4.56 bpw.

**Fix.** Either:
- attach the parenthesis to the 4-bit figure only, and say that at 3 bits MLX is about as far from the full model as
  bartowski's 2.7-bpw file; or
- drop the parenthesis.

### N3. "ik's non-trellis types are a stronger baseline than QuIP# was" is now asserted without evidence (needs hedging)

**Where:** the end of "Isolating the trellis".

**Problem.** Round one had this as one of several hedged possibilities ("…or this model behaves differently, or
both"). It is now stated as fact. No data here compare `IQn_KS` with QuIP#. QTIP's own Table 1 points the other way
on a Gaussian source: at 2 bits, scalar MSE is 0.118, E8 VQ 0.089 and trellis 0.069. So a scalar baseline would be
expected to be *weaker* than QuIP#, other things being equal.

The sentence also leaves out the two concrete design differences that make "not a replication" true. The page
summary of ik PR 113 reports that ik's KT uses no rotation and no Viterbi search (unverified for the current code).

**Fix.** Something like: "ik's trellis types are a different design from QTIP's (reportedly with no rotation of
the weights and no Viterbi search). The recipes differ, as above. ik's non-trellis types may also be a stronger
baseline than QuIP#. So this is not a replication…"

### N4. Paper section: two precision nits in the bits-saved reading (optional but recommended)

I checked the conversion against Table 5, interpolating QuIP#'s perplexity on a log scale between its integer bit
rates.

| Bits saved by QTIP | 2 bits | 3 bits |
|---|---|---|
| Llama 2 70B | 0.36 | 0.52 |
| Llama 2 7B | 0.41 | 0.59 |
| Llama 2 13B | 0.39 | 0.60 |

The post's "about 2.4 bits … about 3.5 bits … about 0.4 … about 0.5 (0.41 and 0.59 on Llama 2 7B)" is correct.

- "In bits … it is about half a bit at both 2 and 3", repeated in the short version as "about half a bit per weight
  at both 2 and 3 bits", rounds 0.36-0.41 up to a half. The table shows the saving is somewhat *larger* at 3 bits on
  every model. Suggest: "about 0.4 at 2 bits and 0.5 to 0.6 at 3: not concentrated at 2 bits; if anything larger at
  3". Also add half a sentence on the method: QuIP#'s results at 2, 3 and 4 bits, read between on a log scale. This
  is a derived number attributed to "the same table", and readers should know it is an interpolation.
- "On Llama 3 (Table 7) QTIP's lead stays large at 3 and 4 bits too" follows a paragraph written in bits. Table 7 can
  support it in perplexity at 4 bits only: 2.99 vs 2.75 on 3-70B, 5.81 vs 5.67 on 3-8B, because there are no 5-bit
  rows to convert against. At 3 bits it holds in bits too: about 0.66 (70B) and 0.56 (8B) by the same conversion.
  Add "in perplexity", or "(at 3 bits, about 0.6 bits per weight)".

### N5. KT/KS: the chat explanation leaves out the post's own confound (small)

**Where:** "ik's `KT` and `KS` files share the same importance data, and `KT` still gains more on chat than `KS`
does", and "Two things I can't explain".

**Problem.** The post has just said the KT recipe spends about 0.3 GiB more on the linear-attention projections. That
is a candidate explanation for KT's larger chat gain, alongside the trellis code. The "can't explain" paragraph
mentions only calibration.

**Fix.** Add "or the recipe difference above".

---

## 3. Checked and correct

- **"Codebook" definition.** Correct at blog level. One caveat: `IQ3_*` grids are 4-dimensional rather than E8, but
  "borrow that idea" and "roughly" cover it.
- **"Trellis" definition.** Correct. "Hundreds of weights" against "about eight" matches the paper (>100, T = 256,
  VQ ≤ 8). The rotation sentence matches §2.1 and §3.
- **Recipe description.** Correct. "The attention projections of the linear-attention layers" are the 48 `attn_qkv`
  tensors, which get `IQ3_K`, a 3-bit type that is not trellis. They make up roughly all of the 0.30 GiB (my estimate
  was about 0.31 GiB). "A few other tensors" (attn_output, the first ffn_down layers, attn_v at 3 bits) is a fair
  summary. "Made on a different machine" is true.
- **New numbers I re-derived or matched to `post1_numbers.md`:**
  - every EXL3 gap and interval;
  - the layers-only and family tables;
  - "0.35 to 0.55 for NariQ and SCP, 0.7 to 1.0 for bartowski" (I get 0.34-0.50, 0.44-0.55, 0.70-1.01);
  - "SCP second only to NariQ on chat at 3.8" (9.81 GiB against NariQ 8.36, GSQ 9.94, KT 9.98, UD 10.07);
  - "dropping NariQ's smallest file … 0.50 to 0.35" (UD-`IQ2_XXS` becomes the best competitor, at 6.70 GiB);
  - "plain EXL3 and bartowski roughly tie" (about 0.216 vs 0.207 KL at 8.98 GiB);
  - "40 files in eleven formats";
  - the chat-text description (about 78% reasoning, 14 of 40 replies unfinished; from reviewer 1's count).
- **Disclosures.** The MLXL3 disclosure is clear and at the top.
- **Figures.** Figure 2's caption is fixed. Figure 1 draws every series and colours GSQ-RCO and SCP. Its long leader
  lines, especially NariQ's on the WikiText panel crossing the plot at KL 0.11, can be misread as data. This is
  optional to fix.
- **Minor, optional.** "The layers-only row is the paper's way of counting": the paper also leaves out the output
  layer, which this row keeps. "Close to the paper's way" would be exact.

---

## 4. Necessary before publishing

1. N1: remove "at least", "or worse" and "at most" from the 2.7-bit chat cells, and say both sides are at their
   smallest file.
2. N2: correct "near bartowski at a similar size" for MLX at 3 bits.
3. N3: hedge "a stronger baseline than QuIP# was", and name the reported absence of rotation and Viterbi in ik's KT.
4. m17: delete the HTML notes block.

Recommended, not blocking: N4 (say "0.4 at 2 bits, 0.5-0.6 at 3", state the interpolation, add "in perplexity" to
the Llama 3 remark); N5; "most" instead of "almost all" (m3); one clause explaining that self-calibrated means
calibrated on the model's own output (M6).
