# Review of "Is trellis quantization best at 2 to 3 bits?" (post1_trellis.md)

Reviewer 1: methods, measurement, statistics, reproducibility. Reviewed 2026-12-07 against the repository as it
stands. I re-ran `a_analyze.py` to a scratch directory (it reproduces `test_a_quality.json` exactly, seed included)
and wrote scratch checks in `/tmp/claude-0/review1/` (`checks.py`, `checks2.py`, `ktks.py`, `jk.py`). Nothing in the
repository was changed except this file.

## 1. Summary

The post asks whether QTIP's finding (trellis-coded quantization beats vector quantization, most at 2 bits) holds on
one current dense model, Qwen3.8-27B, against quantized files people download: EXL3 (run in the author's MLXL3),
several GGUF families, MLX and MLX DWQ. Quality is mean KL against bf16 on 16 WikiText-2 windows and 12 windows of
text the model wrote itself; size is bytes of text-generation tensors divided by a fixed non-embedding parameter
count. It reports that EXL3 as loaded on a Mac needs about 0.6 bpw more than the best GGUF curve at two quality
levels, that most of this is the 16-bit embedding, that a same-toolkit comparison (ik_llama.cpp KT vs KS) shows a
small trellis edge that fades by 4 bits, and concludes that bit allocation and embedding handling matter more than
the trellis code.

## 2. Overall recommendation: major revisions

The measurement work is careful: pinned files and engines, per-engine controls, a format-vs-engine cross-check, a
cross-machine check, a paired bootstrap, and a pre-registered core analysis that I could reproduce to the last
digit. Every number in the post's tables matches the result files, with one wrong number quoted from the paper. The
problems are in interpretation and disclosure, not in the data. Several headline sentences go beyond what the
analysis shows. "EXL3 as published" leaves out turboderp's best published EXL3 files (SCP). "The trellis-coded
layers ... do not beat them" depends on an embedding-accounting choice that favours GGUF. "Everything else equal" is
false for the KT/KS pairs. "Largest at low bit rates" is not what the KT/KS data show. "How bits are spread"
is never isolated. The 2.7-bit gap rests on censored competitors. Planned and post-hoc analyses are not told apart,
and the author's conflict of interest is not disclosed. All of this can be fixed with wording and a few extra
numbers already computable from the committed data. No new measurement is needed for most of it.

## 3. Major concerns

### M1. The post does not say which analyses were planned, and some planned choices were made after individual KLs were visible

Where: whole post. Protocol deviations log, 2026-12-03 and 2026-12-05 (`PROTOCOL.md` lines ~411-416).

- The post's answer to its title question rests on post-hoc analyses (dated 2026-12-07, after the verdict): the
  embedding sensitivity, the KT-vs-KS comparison, and the trellis-family table behind "Putting the two together".
  Only the EXL3-vs-best-other gap at the two quality levels and the gap profile were planned. The post presents all
  of it the same way.
- The 2.7-bit quality level (IQ2_XXS) was added on 2026-12-03 "after rows' individual KL values were published on the
  branch, but before any gap was computed". The "smallest file" rule changed on 2026-12-05 under the same conditions.
  Both changes are reasonable and documented in the protocol, but the post does not mention them.
- Row selection: the manifest lists 67 rows. 48 were measured and 19 tier-2 rows were not (`exl3-3.50/4.00/5.00`,
  `exl3sc-1.40/1.60/4.00`, `exl3scp-4.00/5.00`, bartowski `IQ2_M`, `Q4_K_M`-`Q6_K`, `gsq-IQ3_XXS`, UD `Q4`-`Q6`,
  `mlx-mixed_2_6`, `mlx-5bit/6bit`). Four tier-2 rows were measured (`nariq-2.0`, `gguf-UD-IQ2_XXS`, `mlx-4bit`,
  `mlx-dwq-4`). Two of those are the "best other" entries at 2.7 bits. Removing `nariq-2.0` alone moves the 2.7-bit
  chat gap from -0.61 to -0.47. The post should say how and when the tier-2 rows were chosen. (Unverified: I found
  no record of that choice.)

Fix: add a short "What was planned" box. The gap at the two quality levels, the bootstrap and the gap profile were
fixed before any gap was computed. The 2.7-bit level and the smallest-file rule were fixed after individual file
KLs were visible but before any gap. The embedding, KT/KS and family analyses were added after the results. Say
which tier-2 files were run and why.

### M2. "EXL3 as published" leaves out turboderp's best published EXL3 files

Where: intro ("EXL3 as published loses about 0.6 bits per weight"), "EXL3 against the best of the rest", short
version. Data: `exl3scp-*` rows in `test_a_quality.md`. Analysis: `a_analyze.py` `decision_curves()` (EXL3 only when
`runtime == "mlxl3"`).

The SCP files are turboderp's published EXL3 quants. They were measured in exllamav3 on CUDA and they are the best
EXL3 files measured (e.g. `SCP_3.00` wiki 0.0627 and chat 0.0298, against `SC_3.00`'s 0.0707 and 0.0379). They were
left out because MLXL3 cannot load them. That makes sense for the protocol's Mac decision, but this post is a format
comparison and never mentions the SCP files at all. With the SCP curve included (my `checks.py`):

| Level / text | Post (SC only) | With SCP |
|---|---|---|
| 2.7 wiki | -0.574 | -0.539 |
| 2.7 chat | -0.610 | -0.496 |
| 3.8 wiki | -0.573 | -0.521 |
| 3.8 chat | -0.724 | -0.486 |

The cross-check (0.0689 vs 0.0695) supports comparing exllamav3 and MLXL3 numbers. Leaving SCP out biases the post
against EXL3, the format of the author's own engine. That is the opposite of the expected direction of the conflict
of interest, but it is still a bias.

Fix: either say "EXL3 files that MLXL3 can load" throughout, or add the SCP curve (in the table and, ideally, in
Figure 1) and restate the deficit as "about 0.5 to 0.7".

### M3. Whether EXL3's layers tie or lead depends on which embedding size you assume

Where: "Where EXL3's bits go": the "as small as GGUF's" row and "So EXL3's trellis-coded layers roughly tie the best
GGUF formats. They do not beat them". Also the intro's "almost all of it because it leaves the embedding table at 16
bits". Source: `test_a_sensitivity.md`, `a_manifest.json` `embed_gib`.

- The hypothetical row moves EXL3 down to 0.666 GiB, the embedding size of the 3.8-bit anchor. The competitors EXL3
  is compared with store their embedding in less: UD 0.305-0.509 GiB, NariQ 0.296, the 2.7-bit anchor 0.509, GSQ
  0.26-0.38. Using the competitors' own sizes (my `checks2.py`), the gap becomes +0.05 to +0.12 (EXL3 ahead) at 2.7
  bits, and -0.03 to -0.10 at 3.8 chat.
- The fairest test of the claim about the layers is to subtract every file's own embedding, the paper's
  convention. That gives EXL3-SC **ahead** at three of four points: +0.12 (2.7 wiki), +0.18 (2.7 chat), +0.09 (3.8
  wiki), -0.03 (3.8 chat). This is biased toward EXL3, because the KL cost of GGUF's 2-4-bit embeddings stays in the
  GGUF files' KL. The truth lies between the post's row and this one.
- So the defensible statement is "roughly tied, within about +/-0.15 bpw depending on how the embedding is
  counted". "They do not beat them" is not supported.
- The "8-bit, measured" row is measured on one file (`exl3-3.00`, plain EXL3, 3.96 bpw). It is then applied as a
  1.185 GiB shift to the SC curve at both levels, including 2.7 bits, where no 8-bit-embedding file was measured.
  The KL did not change exactly either: wiki went from 0.0689 to 0.0705, +2%, which is small (about 0.02 bpw). The
  label "measured" should say "measured on one 3-bit file, applied to the curve".
- The intro says "almost all of it" is the embedding. Measured at 8 bits, the embedding closes 55-69% of the gap.
  "Almost all" only follows from the untested hypothetical row.
- The 8-bit-embedding EXL3 file needs the author's own loader (`eval/embed_q8.py`; the protocol calls it "an
  unmerged fork"). Readers cannot download or run it. Say so.

Fix: change "They do not beat them" to "roughly tie; depending on how the embedding is counted, EXL3's layers range
from slightly behind to slightly ahead". Add a layers-only row (each file minus its own embedding) to the table. In
the intro, write "most of it" with the measured 55-69%.

### M4. The KT-vs-KS comparison does not hold "everything else equal", and its fine structure is sensitive to interpolation

Where: "Isolating the trellis", the Figure 2 caption, "Putting the two together", short version ("With everything
else equal, 0.03 to 0.17 bits per weight, fading by 4"). Source: `results/a_sizes.json`, manifest make lines,
`a_trellis_family.py`.

- **Embedding types differ in every pair.** The post says "the same embedding and output types". The measured
  embedding sizes are KT 0.315 / 0.509 / 0.593 GiB and KS 0.324 / 0.472 / 0.630 GiB. Per embedding weight
  (1.27e9 params) that is about 2.13 / 3.44 / 4.0 bits for KT and 2.19 / 3.19 / 4.25 for KS. Those figures match
  IQ2_KT, Q3_K and IQ4_KT against IQ2_KS, IQ3_KS and IQ4_KS (the type names are inferred from bit widths and were not
  read from headers). So each file's default recipe quantizes the embedding with its own type, and probably other
  tensors too. The KT files were also made on CUDA with `--ignore-imatrix-rules --cuda-quantize` (deviations log,
  2026-12-04), the KS files on the Mac without. The comparison is "ik's default KT recipe against ik's default KS
  recipe", not "only the quantizer differs".
- **Interpolation over wide steps.** The three KS points are 0.97 and 1.12 bpw apart. Changing only the
  interpolation form, with no change to the data (my `ktks.py`), gives:

  | KT file | log-linear (post) | linear in KL | quadratic in log KL | 1/KL |
  |---|---|---|---|---|
  | IQ2_KT wiki | +0.03 | +0.12 | +0.02 | -0.03 |
  | IQ4_KT wiki | -0.06 | +0.05 | -0.10 | -0.19 |
  | IQ2_KT chat | +0.17 | +0.33 | +0.15 | +0.04 |
  | IQ3_KT chat | +0.16 | +0.25 | +0.15 | +0.10 |

  The post shows a 90% interval of +0.01 to +0.06 for IQ2_KT on WikiText, which excludes zero. But the sign
  itself depends on the interpolation form, and the bootstrap over windows does not cover that. The post's caveat
  ("the direction is more reliable than the exact size") holds for chat at 2.6 and 3.4 bits. It does not hold for
  WikiText at 2.6 or 4.3 bits.
- **The paper's pattern is only half reproduced.** The gains are flat from 2.6 to 3.4 bits (wiki +0.03 / +0.03, chat
  +0.17 / +0.16), then smaller at 4.3. The paper's pattern is "largest at 2 bits by far" (+0.21 ppl at 2 bits against
  +0.09 at 3 on Llama 2 70B). "Putting the two together" says "the advantage is largest at low bit rates", which is
  not what these data show. They show "present at 2.6-3.4, smaller at 4.3".
- The comparison with the paper ("It fades faster than in the paper") sets a bits-at-equal-KL gap against a
  perplexity gap. On a flat part of the curve, a small perplexity gap can still be a large bits gap. That makes
  this a cross-metric comparison.

Fix: replace "same embedding and output types" (post and Figure 2 caption) with "each type's default recipe from the
same inputs; the embedding type differs (e.g. Q3_K vs IQ3_KS)". Report KS-vs-KT at matched size as a KL ratio, which
needs no inverse interpolation (KT/KS at the KT file's size: wiki 0.96 / 0.96 / 1.06, chat 0.76 / 0.80 / 0.94).
Rewrite the conclusion as "a consistent edge on chat at 2.6-3.4 bits, roughly none on WikiText, smaller by 4.3".

### M5. "Putting the two together" compares unlike quantities and picks the cell that favours its conclusion

Where: the three-row table and "How bits are spent matters more than how they are coded". Source:
`test_a_trellis_family.md` section 2.

- Row 1 is a within-toolkit difference (but see M4). Row 2, "about 0.40", is size arithmetic: 1.185 GiB x 0.335 bpw
  per GiB = 0.397, true by construction once the KL is unchanged. On the paper's layers-only scale it would be 0. Row
  3 is a between-family difference that mixes quantizer, calibration data, imatrix, allocation and embedding.
  Calling it "best bit allocation" is an attribution nothing in the study tests.
- Row 3's 0.36 is one cell out of eight in the family table (3.8 bpw, WikiText). In that same table:
  - at 3.8 bpw on chat, the best trellis curve (NariQ) beats the best non-trellis curve by **+0.53**;
  - at 2.7 bpw it is a tie on wiki (-0.03) and +0.14 for trellis on chat;
  - at 4.56 bpw it is -0.22 on wiki and +0.51 on chat.

  The family data say "it depends on the text", not "allocation beats coding".
- The intro's "that edge is smaller than ... how the bits are spread across the model" is not measured anywhere. No
  analysis varies allocation while holding the quantizer fixed.

Fix: drop row 3, or show the full family table with both texts. Turn "how bits are spent matters more" into a
hypothesis ("the best files in both families are the ones with the most elaborate allocation or calibration; this
study cannot separate those from the quantizer"). Label row 2 as file size, not quality.

### M6. The 2.7-bit gap rests on censored competitors, and "the gap is the same at 2.7 and 3.8" is not a measurement

Where: "EXL3 against the best of the rest", the sentence after the table, and the "Leaving them out does not change
the answer" paragraph. Source: `test_a_quality.md` q2 tables (strict bounds -2.82 to +2.25), `test_a_sensitivity.md`.

- At 2.7 bits, the best competitor on both texts (UD on wiki, NariQ on chat) beats the quality level with its
  smallest file and enters at that file's size. The true size each would need is smaller and unknown. So -0.57 and
  -0.61 are bounds on EXL3's deficit, not estimates, and the closeness of -0.574 (2.7) to -0.573 (3.8) is partly
  coincidence. "EXL3 does not pull ahead as the bit rate falls" is supported. "The gap is the same" is not.
- The intervals at 2.7 are conditional on this rule. At 2.7 chat, NariQ's size is fixed, so the bootstrap only
  moves EXL3's interpolation. That is why the interval is so narrow (0.59 to 0.63).
- "Leaving them out does not change the answer": the sign holds, but the size changes a lot. With only
  interpolated curves, the 2.7-bit chat gap is -0.155 (against ik KS). Bartowski is **tied** with EXL3-SC (8.04 vs
  8.10 GiB, 0.02 bpw), so "bartowski's need fewer bits than EXL3 there too" overstates it on chat.
- The intervals cover sampling of text windows only. A jackknife gives about the same widths, so the bootstrap itself
  is fine. But leaving out a single *file* moves the 3.8-bit chat gap from -0.20 (without `nariq-3.0`) to -1.02
  (without `exl3sc-3.00`), and the 2.7-bit chat gap to -0.47 (without `nariq-2.0`). Single files and the
  interpolation between them drive more of the uncertainty than the text windows do. Phrases like "0.57 more,
  0.52 to 0.64" look more precise than they are.

Fix: mark the 2.7-bit entries as "at least", report the interpolation-only gaps beside them, drop "the gap is the
same", and add one sentence saying the intervals cover text sampling only, not which files exist or how the curves
are drawn between them.

### M7. The "chat" text is mostly the model's own reasoning traces, and it seems to favour some formats

Where: "Two texts", the NariQ discussion, every chat column. Source: `eval/chat.test.raw`, `make_chat_text.py`,
`results/raw`.

- The text is 40 sampled replies with thinking on, capped at 800 tokens. About 78% of its characters are reasoning
  traces, and 14 of the 40 replies never reach "Answer:" (my count on `chat.test.raw`). The 12 windows cover 38 of
  the 40 exchanges. The bf16 model's own perplexity on it is 1.73. "Replies ... because a model mostly reads and
  writes conversation" does not describe it. It is low-entropy, self-generated, mostly chain-of-thought text. The
  prompt mix is reasonably balanced: about 8-10 coding prompts out of 40, not mostly code.
- This text changes the rankings. Chat/wiki KL ratios: NariQ 0.34-0.50, SCP 0.44-0.55, SC 0.54-0.98, ik KT
  0.49-0.74, against bartowski 0.70-1.01, MLX 0.65-1.16, plain EXL3 0.67-1.08. The KT/KS pairs share the imatrix,
  yet KT's edge is mostly on chat (0.17 vs 0.03). So "NariQ's calibration data looks more like chat" cannot be the
  only explanation. Something about this text favours some quantizers (trellis or self-calibrated ones) regardless of
  calibration.
- The sentence "For the other formats chat KL is between half and all of the WikiText KL" is not accurate. SCP is at
  0.44 and 0.48. Several files are above 1 (exl3-2.50 1.08, mlx-2bit 1.16, dwq-2 1.11, IQ2_XS 1.01). "Almost every
  format scores better on chat" is acceptable.

Fix: describe the text accurately ("the model's own sampled answers, mostly its reasoning before the answer, to 40
prompts"). Note that it is self-generated and low-entropy. Add the KT-vs-KS observation to the NariQ paragraph as
evidence against a pure calibration explanation, and correct the "half and all" sentence.

### M8. No conflict-of-interest disclosure

Where: nowhere in the post. The author contributes to MLXL3, the engine every EXL3 number on the Mac comes from, and
published EXL3 models in the previous post (the post mentions the latter, not the former). Readers need to know this
to weigh both the EXL3 deficit and the "embedding explains it" framing. The fix the author's own loader offers (8-bit
embedding) is the exculpatory finding. See section 7.

Fix: one sentence near "What I measured": "I contribute to MLXL3, the Mac engine I used for EXL3; the cross-check
against turboderp's exllamav3 is there so that this does not decide the EXL3 numbers."

## 4. Minor concerns

- m1. Paper table: QuIP# at 3 bits on Llama 2 70B is 3.35, so +0.23, not +0.24 (Table 5, p. 9). 3.36 / +0.24 is
  AQLM's ("X") number.
- m2. "There, QTIP still 'roughly halves' QuIP#'s small gap at 4 bits": the post's own table shows 0.06 to 0.04 on
  70B, a one-third reduction. The paper's sentence covers "3 and 4 bits" across Table 5. Quote it as the paper's
  claim, or say "cuts by a third to a half".
- m3. "GGUF files store it in about 0.67 GiB": among the measured GGUF files it is 0.26-0.67 GiB, and the best
  competitors use 0.30-0.51. See M3.
- m4. "Every engine's 8-bit control": the MLXL3 and exllamav3 controls are 6-bit files. "So no engine adds error of
  its own" overstates the check. The controls bound engine error at about 0.005 KL at high bit rates and do not test
  low-bit kernels (only the EXL3 cross-check does that). On the same Q8_0 file, ik reads 0.0040 and llama.cpp 0.0024.
- m5. "MLX's standard quants are unusable below 4 bits": MLX 3-bit has wiki KL 0.204, better than the bartowski
  IQ2_XXS level the post uses as a reference quality. No task test was run. Say "far behind at equal size" (about
  2.2 GiB more at the 3.8-bit level).
- m6. "Up to about 4.6 bits. I measured nothing above that": MLX 4-bit and DWQ 4-bit are at 4.72, besides the
  controls. Better: "the comparison curves stop at about 4.6", and mention the unmeasured planned rows (M1).
- m7. "16 windows of 2,048 tokens, the standard test": only the second half of each window is scored (16,368
  tokens), from the first 32k tokens of WikiText-2 test. It is the standard text but not the standard full-set
  procedure.
- m8. Figures. Plain EXL3 and MLX DWQ are discussed but not drawn. The four gray curves are unlabelled, so a reader
  cannot find bartowski, which the text compares with EXL3. The ik KS 4.59-bpw chat point (KL 0.0149) falls below
  Figure 1's 0.02 floor and is silently dropped (the footer mentions only MLX 2-bit). Figure 2's caption "embedding
  type" is wrong (M4). Consider adding SCP (M2).
- m9. Mixed scales: "NariQ's 2.5-bit file" is 2.63 on the post's scale, MLX "3 bits" is 3.68, IQ4_KT is "4.34".
  The title's "2 to 3 bits" and the paper's bits are layers-only, while the quality levels are at 2.69 and 3.77 on
  the post's scale (about 2.5 and 3.55 layers-only for bartowski). Give both scales once in the gap table.
- m10. "2.37 GiB of an 8.98 GiB file": 8.98 GiB is the text tensors. The file on disk also holds about 1.06 GiB of
  vision/MTP weights. Write "of the 8.98 GiB it uses for text".
- m11. `a_manifest.json` records `embed_gib: 0.0` for `nariq-2.0` (0.296 for the other NariQ files). The size axis is
  unaffected, because `text_gib` counts all non-excluded tensors, but the embedding bookkeeping is wrong. The
  embedding tensor probably has a name `sizes.py`'s regex does not match. Unverified; worth a check before anyone
  reuses `embed_gib`.
- m12. MoE paragraph: the two EXL3 files are by a third party (UnstableLlama) and come from an earlier stage's
  measurements, and the comparison is plain EXL3 against one bartowski file. Say so. The post's caution here is
  otherwise appropriate.
- m13. "40 prompts": the scored windows cover 38.
- m14. Remove the HTML editor's note and fill in the `[link]`. "Everything is public" also needs the reference
  logits (or the scripts to regenerate them) and the self-made files' hashes to be reachable.

## 5. Numbers checked

Recomputed with `a_analyze.py` (re-run to scratch, identical output) or directly from `results/raw` and the manifest.

| Post's number | Source | Status |
|---|---|---|
| 36 files, ten formats (3+4+3+3+4+5+3+3+4+4) | points table | matches (excludes 5 SCP, q8emb, cross-check, controls) |
| 25.6 billion weights | manifest `params_non_embedding` 25,624,600,064 | matches |
| "2.00 bpw" EXL3 is 3.01 | `exl3-2.00` bpw 3.011 | matches |
| Embedding 2.37 GiB at 16 bits | manifest `embed_gib` 2.368 | matches |
| Controls under KL 0.01 | ik 0.0040, nariq 0.0024, llama 0.0024, mlx 0.0056, mlxl3 (6-bit) 0.0052 | matches (wording, m4) |
| Two Macs agree to 0.0001 | IQ3_XXS air 0.087547, m5max 0.087481 (wiki only) | matches (6.6e-5) |
| Cross-check 0.0689 vs 0.0695 | `exl3-3.00`, `xcheck-exl3-3.00` | matches |
| MLX 0.063 / 0.204 / 1.46; DWQ 0.178 | points | matches |
| Gap 2.7 wiki 0.57 (0.52 to 0.64), UD | q2 wiki -0.574, -0.642 to -0.515 | matches |
| Gap 2.7 chat 0.61 (0.59 to 0.63), NariQ | -0.610, -0.631 to -0.587 | matches |
| Gap 3.8 wiki 0.57 (0.50 to 0.63), UD | -0.573, -0.625 to -0.501 | matches |
| Gap 3.8 chat 0.72 (0.65 to 0.81), NariQ | -0.724, -0.811 to -0.651 | matches |
| 0.57 bpw is about 1.7 GiB | 0.57 / 0.3352 = 1.70 | matches |
| Embedding 2.37 of 8.98; GGUF about 0.67 | manifest | matches the anchor only (m3, m10) |
| 8-bit shift 1.19 GiB | 11.814 - 10.631 = 1.183 (embed 1.185) | matches |
| Embedding table rows (-0.57/-0.61/-0.57/-0.72; -0.18/-0.21/-0.18/-0.33; -0.00/-0.04/-0.00/-0.15) | `test_a_sensitivity.md`, recomputed | matches |
| KT vs KS +0.03/+0.17, +0.03/+0.16, -0.06/+0.05 and intervals | `test_a_trellis_family.md` | matches (sensitivity, M4) |
| 0.16 bpw is about half a gigabyte | 0.477 GiB | matches |
| Summary table 0.03 to 0.17; about 0.40; 0.36 | trellis family; 1.185 x 0.335 = 0.397; family IQ3_XXS wiki -0.357 | match (selection, M5) |
| Embedding closes "half to two-thirds" | 55%, 69%, 69%, 65% | matches; intro's "almost all" does not (M3) |
| NariQ 2.5: 0.21 wiki, 0.077 chat, "about a third" | 0.2135, 0.0768, ratio 0.36 | matches |
| Others' chat KL "between half and all" of wiki | ratios 0.44 to 1.16 | **does not match** (M7) |
| MoE: 0.092 vs 0.167 | `moe_check` | matches |
| Paper: FP16 3.12; 2-bit +0.79/+0.58; 4-bit +0.06/+0.04; 3-bit QTIP +0.14 | Table 5, p. 9 | matches |
| Paper: 3-bit QuIP# +0.24 | Table 5: 3.35, so +0.23 | **does not match** (m1) |
| Quotes: abstract (3), Figure 1 caption, "roughly halves", Table 9 note (2), conclusion | pp. 1-2, 8, 10 | verbatim, correct context |
| "about eight weights" | abstract "≤ 8" | matches |

## 6. Additional data or checks needed

None of these needs a new measurement:

1. Gap table with the SCP curve as EXL3 (M2).
2. Layers-only gaps (each file minus its own embedding), and the hypothetical row using the competitor's own
   embedding size (M3).
3. KT/KS as KL ratios at matched size, and the gap under at least one other interpolation form (M4).
4. The full family table (both texts, four levels) in place of the one-cell summary (M5).
5. Interpolation-only gaps at 2.7 bits and the strict bounds, plus a leave-one-file-out range for each headline gap
   (M6).
6. A record of when and why the four tier-2 rows were measured and the 19 others not (M1).
7. A check of `nariq-2.0`'s embedding tensor name (m11).

Would strengthen the post, but needs new runs: an 8-bit-embedding version of an SC file at about 2.7 bits (the
shift is now extrapolated from one 3-bit plain file); one more KS point between IQ2_KS and IQ3_KS (e.g. IQ3_XXS-class
ik types) to pin down the trellis edge at 2.6-3.4 bits; and a non-self-generated conversational text, to tell
"chat" apart from "the model's own reasoning traces".

## 7. Conflicts of interest and bias risks

The author contributes to MLXL3, the engine that produced every Mac EXL3 number, and the previous post used EXL3
files. Possible biases, in both directions:

- **Toward EXL3/MLXL3.** The "where EXL3's bits go" section explains most of the deficit away with a fix only the
  author's own loader provides (8-bit embedding), and the hypothetical row extends that explanation. The
  "do not beat them" wording actually goes against EXL3, and a layers-only view would favour it more (M3), so I see
  no sign this was tilted toward EXL3. But the 8-bit-embedding file being unavailable to readers should be said
  plainly.
- **Against EXL3.** The protocol puts the burden of proof against MLXL3, which suits a decision but carries over
  into the post as a framing that is harsher than the format deserves. SCP files are left out because MLXL3 cannot
  load them (M2), the embedding hypothetical uses the largest GGUF embedding (M3), and the 2.7-bit gaps use
  competitors' smallest files (M6). Each of these makes EXL3 look worse than a neutral format comparison would.
- **Engine confound.** The cross-check (one 3-bit file, 0.0689 vs 0.0695) is good evidence that MLXL3 does not add
  error at that bit rate. It was not repeated at about 2 bits, where the decisive comparisons sit.
- The post discloses none of this. M8 asks for a one-sentence disclosure.

## 8. What is done well

- The core analysis is pre-registered, versioned, and reproduces exactly from committed raw files with a fixed
  seed. Deviations are logged with dates and reasons.
- The checks are good: per-engine controls, a format-vs-engine cross-check on different hardware, a cross-machine
  check, token-hash matching against the reference, and a paired bootstrap over windows (a jackknife gives similar
  widths).
- The size axis is thought through (text tensors from file headers, vision/MTP excluded consistently after the
  2026-12-04 fix) and explained to readers.
- The post states its narrow scope (one dense model, KL not tasks) at the top and has a limitations section. The
  MoE paragraph is suitably cautious.
- Paper quotes are verbatim and in context. Except m1, every number in the post matches the result files.
