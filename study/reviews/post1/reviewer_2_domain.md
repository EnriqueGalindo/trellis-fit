# Review of "Is trellis quantization best at 2 to 3 bits?" (post1_trellis.md)

Reviewer 2: domain knowledge, fairness of comparisons, accuracy about the paper and the formats, novelty.
Reviewed 2026-12-07 against: the post and its two figures; `study/results/test_a_quality.md`,
`test_a_sensitivity.md`, `test_a_trellis_family.md`, `a_sizes.json`, `rental.md`; `study/a_manifest.json`;
the deviations log in `study/PROTOCOL.md`; `a_analyze.py`, `a_trellis_family.py`, `sizes.py`, `blog/make_figures.py`;
the QTIP paper (arXiv 2406.11235v4, pages 1-4 and 7-10); public sources listed in section 6. I did not read any other
review of this post.

Where I checked a fact myself I say how. "Unverified" means I could not get to a primary source from this machine.

---

## 1. Summary

The post measures KL divergence from bf16 for 36 quantized files of Qwen3.8-27B in ten formats, on WikiText-2 and on
the model's own chat output, with a size axis that counts the embedding table. It finds that turboderp's EXL3 files
need about 0.57-0.72 bits per weight more than the best GGUF-family file to reach bartowski's `IQ2_XXS` and `IQ3_XXS`
quality levels, and that most of that gap is EXL3's 16-bit embedding table. A same-toolkit comparison of
ik_llama.cpp's trellis `IQn_KT` files against its `IQn_KS` files finds a small trellis advantage (0.03-0.17 bpw) at 2-3
bits that fades by 4 bits. From this it concludes that "how bits are spent matters more than how they are coded".
The measurements look careful and the EXL3 headline is well supported. The trellis-isolation experiment is not the
controlled comparison the post says it is, the paper is compared in a different metric, and the closing conclusion
rests on a WikiText-only number whose sign flips on the chat text.

## 2. Overall recommendation: major revisions

The measured EXL3 result is solid: pinned files, controls for each engine, a check across engines, bootstrap
intervals, and a sensitivity analysis that explains most of the gap. It is worth publishing. Three things need to
change first, and none needs much new compute.

1. **The KT-vs-KS comparison is described wrongly.** The post says "only the quantizer differs" and "the same
   embedding and output types". At the pinned ik_llama.cpp commit, the `IQ2_KT`, `IQ3_KT` and `IQ4_KT` recipes give
   the embedding different types from their `KS` counterparts, and at 2 bits they promote about 3 billion weights
   (the linear-attention `attn_qkv` projections, `attn_output`, and the first `ffn_down` layers) to higher-bit
   *non-trellis* types that the `IQ2_KS` recipe does not promote. The 0.30 GiB size difference between `IQ2_KT` and
   `IQ2_KS` is essentially those promotions. So the "isolated trellis" effect is partly an allocation effect, which
   is the very factor the post sets against trellis.
2. **The paper is summarised in a different metric.** The post's main metric is bits saved at equal quality. On that
   metric, QTIP's own Table 5 does *not* show the largest gain at 2 bits. It shows about 0.4 bpw saved over QuIP# at
   2 bits and 0.5-0.6 bpw at 3 bits. The post also picks the Llama 2 70B row, the one where 3 and 4 bits look least
   impressive, and leaves out Llama 3 (Table 7), where QTIP's 3- and 4-bit gains are large.
3. **The closing conclusion does not follow.** "How bits are spent matters more than how they are coded" rests on a
   WikiText-only row. On chat, the post's own family analysis puts the best trellis file 0.53 bpw *ahead* of the best
   non-trellis file at the 3.8-bit level. turboderp's SC files and GSQ-RCO also use sensitivity-optimised
   allocation. NariQ's 2-bit file, the best file on chat, gives every layer tensor the same type.

There are also several factual or fairness issues that are easy to fix: the SCP EXL3 rows were measured and then
left out, upstream exllamav3 can already quantize the embedding, NariQ is calibrated on agent traces, the `+0.24`
figure is wrong, and there is no conflict-of-interest line.

---

## 3. Major concerns

### M1. "Isolating the trellis": KT and KS differ in more than the quantizer

**Where.** "I made both from the same model with the same tools, the same importance data and the same embedding and
output types, and ran them in the same engine." Figure 2 caption: "Same author, imatrix, engine and embedding type;
only the quantizer differs." Also "This is the paper's pattern, in miniature: with everything else equal…"

**What I found.** I read `src/llama-quantize.cpp` at the pinned ik_llama.cpp commit `9513b3d4` (fetched from
raw.githubusercontent.com) and checked it against the measured embedding sizes in `results/a_sizes.json`.

- **The embedding type differs.** `token_embd.weight` takes the ftype's default type unless a rule overrides it. The
  only override among these six is `IQ3_KT` → `IQ3_S` (llama-quantize.cpp l.469). The embeddings are therefore
  `iq2_kt` / `iq3_s` / `iq4_kt` in the KT files (confirmed by `rental.md`) and `iq2_ks` / `iq3_ks` / `iq4_ks` in the
  KS files. The measured `embed_gib` values match those types exactly over 1.273 B embedding weights:
  0.315 vs 0.324 GiB (2.125 vs 2.1875 bpw), 0.509 vs 0.472 GiB (3.4375 vs 3.1875), 0.593 vs 0.630 GiB (4.0 vs 4.25).
  In two of the three KT files the embedding is itself trellis-coded, so it is part of the treatment, not held
  constant. The output head is the same type in each pair (q5_K, q5_K, q6_K), so that part of the sentence is true.
- **The 2-bit recipes allocate bits differently.** These are ik's built-in recipes (llama-quantize.cpp l.538-597).
  - `IQ2_KT`: `attn_qkv` → `IQ3_K`, `attn_output` → `IQ3_K`, first 1/8 of `ffn_down` → `IQ3_K`.
  - `IQ2_KS`: `attn_qkv` → `IQ2_K`, `attn_output` stays `IQ2_KS`, first 1/8 of `ffn_down` → `Q2_K`.

  Qwen3.8-27B is a hybrid model. bartowski's header (which I read remotely) has 48 `attn_qkv` tensors, the
  linear-attention input projections, totalling 2.52 B weights. Promoting them from 2.375 to 3.4375 bpw costs about
  0.31 GiB; the `attn_output` and `ffn_down` promotions add about 0.15 GiB; KT's slightly cheaper core type gives back
  about 0.15 GiB. That is about +0.31 GiB in total, against a measured size difference of 7.77 − 7.47 = 0.30 GiB.
  **So `IQ2_KT` is bigger than `IQ2_KS` almost entirely because it spends more bits on non-trellis tensors, and its
  trellis tensors are actually slightly smaller per weight than KS's.**
- **The 3-bit recipes differ too.** `IQ3_KT` puts `attn_output` in `IQ3_K` and `attn_v` in `IQ4_K`; `IQ3_KS` keeps
  `attn_output` in `IQ3_KS` and puts `attn_v` in `IQ4_KS` (l.641-668, l.857). The output head is the same; the
  embedding is not.
- **ik's KT is not QTIP.** The description of ik_llama.cpp PR 113 says that "there are no Hadamard transforms, and
  no (tail-biting) Viterbi algorithm" is used; it borrows QTIP's "3INST" generator and finds seeds by a clustering
  search. (I read this through a page summary; I could not open the PR directly. Later PRs 441/453/471/475/482
  superseded it, and I have not checked whether the current implementation added Viterbi.) The incoherence
  processing in QTIP's name, the random Hadamard transform, is absent. EXL3 does use it.

**Why it matters.** This section is the only evidence for "trellis helps a little", and its numbers feed the
synthesis table. The bpw-at-equal-KL metric does charge KT for its extra bytes. It does not remove the possibility
that a *better allocation* (more bits on linear-attention projections) improves KL per bit by itself. That is
exactly the post's competing explanation. The 0.17 bpw chat advantage at 2 bits is the one most exposed to this.

**Fix.**
- **Analysis (cheap).** Remake the pairs with identical non-default tensor types. Give both members of each pair the
  same `--token-embedding-type`, `--output-tensor-type`, `--attn-qkv-type`, `--attn-output-type`,
  `--ffn-down-type`, `--attn-v-type`, or use `--custom-q` rules, so that only the default (trellis vs KS) type
  differs. The KS files can be made on the Mac. The KT files need the x86/CUDA path you already used (the second
  rental re-quantized `IQ2_KT` in 31 minutes for $0.94). Label it as a post-hoc check.
- **Wording, if you do not rerun.** Replace "differ only in the quantizer" with "ik's own recipes for the two
  families, which also differ in embedding type and, at 2 bits, promote about 3 B weights to higher-bit non-trellis
  types in the KT file". Say plainly that the KT-vs-KS gap is an upper bound on the trellis effect at 2 bits. Fix
  the Figure 2 caption.
- Say that ik's KT uses a trellis-structured codebook without QTIP's rotation and (per PR 113) without Viterbi
  search, so it tests "a trellis code" and not "QTIP".

### M2. The paper's numbers are read in perplexity, the post's in bits; on the post's own metric the paper's gain is not largest at 2 bits

**Where.** "The paper shows trellis coding beating… with by far the largest gains at the low end"; "The gains are
largest at 2 bits"; "This is the paper's pattern, in miniature"; "It fades faster than in the paper".

**What I found.** Table 5 (ctx 4096, WikiText-2): QuIP# vs QTIP is 6.19 / 5.86 (2-bit), 5.41 / 5.28 (3-bit),
5.19 / 5.17 (4-bit) on 2-7B; 5.33 / 5.11, 4.78 / 4.69, 4.63 / 4.61 on 2-13B; 3.91 / 3.70, 3.35 / 3.26, 3.18 / 3.16 on
2-70B. I converted these to the post's metric: the extra bits QuIP# needs to match QTIP, interpolating QuIP#
linearly in perplexity between its integer bit rates.

| | 2 bits | 3 bits |
|---|---|---|
| Llama 2 7B | 0.42 | 0.59 |
| Llama 2 13B | 0.40 | 0.60 |
| Llama 2 70B | 0.38 | 0.53 |

Linear interpolation on a convex curve overstates the 2-bit numbers more than the 3-bit ones, so the true contrast is
if anything larger. QTIP's "largest gain at 2 bits" is a property of measuring in perplexity, where the curve is
steepest. **In bits, which is the post's own currency, QTIP saves at least as much at 3 bits as at 2.**

Second, the post shows only Llama 2 70B and says "by then the gap is small for every method". Table 7 (Llama 3, the
generation that is harder to quantize and closer to current models) shows large 3- and 4-bit gains:
- 3-70B WikiText-2: QuIP# 2.99 / QTIP 2.75 at 4 bits, and 3.59 / 3.18 at 3 bits, against bf16 2.59.
- 3-8B: 5.81 / 5.67 at 4 bits, and 6.27 / 6.01 at 3 bits, against bf16 5.54.

(Table 7's 70B rows carry the paper's layer-0 `v` caveat, which concerns zero-shot accuracy, not these perplexities.)

**Why it matters.** The post's narrative is "the paper says trellis matters most at 2 bits; in miniature, so do we,
but it fades faster". On a like-for-like metric the paper says roughly "0.4-0.6 bpw saved at 2-3 bits over the best
VQ, with everything else equal". The post's own same-toolkit result is 0.03-0.17 bpw, which is three to ten times
smaller. That is the interesting finding, and the current framing hides it. Choosing the 70B row also understates
the paper's 3- and 4-bit claim.

**Fix.**
- Add the bits-saved conversion of Table 5, as a small table or one sentence with the method stated.
- Say that the paper's own pattern, in bits, is about 0.4 bpw at 2 bits and 0.55 at 3, and that the Llama 3 results
  show larger gains at 3 and 4 bits.
- Then compare: "with everything else (nearly) equal, ik's trellis saves 0.03-0.17 bpw here, against QTIP's
  0.4-0.6 over QuIP#." List the candidate reasons honestly: ik's KT has no rotation and no Viterbi; the recipes
  differ (M1); no fine-tuning; a different model; KL against perplexity; and a scalar baseline. On a Gaussian
  source, QTIP's Table 1 puts scalar *further* from trellis than E8 VQ: MSE 0.118 vs 0.089 vs 0.069 at 2 bits. So a
  scalar baseline should have made the trellis gap *bigger*, not smaller.

### M3. The closing conclusion is not supported, and its key number is chosen from the favourable text

**Where.** The "Putting the two together" table, the row "Best bit allocation (unsloth UD) against the best trellis
file, 3.8 bpw, WikiText: 0.36". "A trellis quantizer with a careless embedding table loses…". "The formats that do
best here, unsloth's UD and NariQ, are the ones that spend their bits most carefully". Short version: "How bits are
spent matters more than how they are coded".

**What I found.**
- **The sign flips on chat.** `test_a_trellis_family.md` §2 at the `IQ3_XXS` level:
  - WikiText: best trellis (KT) vs best non-trellis (UD) = −0.357.
  - Chat: best trellis (NariQ) vs best non-trellis (GSQ-RCO) = **+0.528** (90% interval +0.46 to +0.60).

  At `IQ2_XXS`, chat gives +0.14 for trellis and WikiText gives −0.03 (interval −0.08 to +0.03). The table quotes
  the WikiText figure only.
- **The row attributes the whole 0.36 to "bit allocation".** UD vs KT also differs in calibration data
  (`imatrix_unsloth.gguf` vs bartowski's `calibration-v6.txt`, both read from the file headers), in the quantizer
  family (E8/D4-grid i-quants and k-quants vs ik types), in the embedding type, and in the engine. The row cannot
  tell allocation from the rest.
- **"Careful allocation" does not separate winners from losers.**
  - turboderp's SC files are built by a per-tensor, sensitivity-measured allocation (exllamav3 `doc/optimize.md`:
    "solves for the bit allocation that minimizes the total at a given size budget"), and they sit mid-pack.
  - GSQ-RCO is an explicit gradient-based per-tensor allocation (model card), and it is the best non-trellis file
    on chat but grey in Figure 1.
  - NariQ's 2.0 bpw file, which gives the lowest chat KL at its size, has **one tensor type for every layer
    tensor**. I read its header: type 45 for every `attn_*`, `ffn_*` and `ssm_out`; only the embedding and output
    bands vary.
- **Row 2 is not a measured effect.** "16-bit instead of 8-bit embedding table: about 0.40" is the size identity
  1.185 GiB / 25.6 B weights, with one KL measurement (on the plain 3.00 file, KL 0.0689 → 0.0705 on WikiText)
  showing little loss. The three rows mix an iso-KL interpolation, an accounting identity, and a cross-vendor gap.

**Why it matters.** This is the post's take-home sentence, it is post hoc (see M7), and on the text the post argues
is closer to real use ("a model mostly reads and writes conversation"), the data point the other way.

**Fix.**
- Give both texts in every row of the synthesis table.
- Replace "how bits are spent matters more than how they are coded" with what the data show, for example: "On this
  model the identity of the file's maker (embedding precision, allocation, and calibration data) moves results more
  than trellis vs not. The best trellis file beats the best non-trellis file on chat and loses on WikiText, and which
  text you score on changes the winner."
- Drop or soften "the ones that spend their bits most carefully", since SC and GSQ-RCO also allocate carefully and
  NariQ-2.0 does not.
- Relabel row 2 as a size difference at nearly unchanged KL.

### M4. The "trellis vs not" labels hide that most "not trellis" files are QuIP#-style lattice codebooks, which is QTIP's own baseline

**Where.** The format table's "Trellis?" column; "GGUF… from simple rounding to codebooks"; "Second, it does not
compare against GGUF files".

**What I found.** I read tensor types from the GGUF headers on Hugging Face with range requests:
- bartowski `IQ2_XXS`: mostly `IQ2_XXS` / `IQ3_XXS` / `IQ3_S` / `IQ4_XS`.
- UD-`IQ2_XXS`: `IQ1_S` / `IQ2_XXS` / `IQ2_XS` / `IQ2_S` / `IQ3_XXS`, with `IQ2_XXS` for the embedding.
- UD-`IQ3_XXS` and GSQ-RCO `IQ2_XS` / `IQ3_S`: similar mixes of `IQ1_*` / `IQ2_*` / `IQ3_*` with some k-quants;
  GSQ `IQ2_XS` stores its embedding in `IQ1_M`.

llama.cpp's `IQ2_XXS` / `IQ2_XS` grids come from the E8-lattice idea in QuIP# (llama.cpp PR #4773: "use the E8
lattice to encode the magnitude of the quants in a group of 8"), applied without QuIP#'s Hadamard rotation and
fine-tuning. So the WikiText-best "non-trellis" files are low-dimensional VQ, the same class QTIP beat. Only
ik's `IQn_KS` and MLX are scalar. GSQ-RCO's card calls GSQ "scalar quantization… deployable in standard scalar
formats such as GGUF", yet its files are mostly i-quant grid types. I could not resolve how it maps onto them.

On the trellis side, KT files contain substantial non-trellis tensors (M1), and EXL3 keeps its embedding in fp16.

**Why it matters.** It makes the test *more* relevant to the paper than the post claims, and it changes the reading
of the result. On WikiText, production VQ files (with imatrix, good allocation and no rotation) beat production
trellis files. On chat they lose. That is a direct, if confounded, test of the paper's claim against modern
descendants of its baseline, and readers will want it stated. Calling the column "trellis vs not" also lets a reader
think the losers are "simple rounding".

**Fix.** Add a "codebook type" column: trellis / lattice or grid VQ (i-quants) / scalar non-uniform (`IQn_KS`) /
scalar affine (MLX). Add one sentence noting that i-quants descend from QuIP#'s E8 lattice. Add a footnote that the
labels apply to the main layer tensors, with the share of bytes that are not trellis in the KT files.

### M5. EXL3 is under-represented: the SCP rows are left out, and the embedding is described as if fixed by the format

**Where.** The format table and Figure 1 (no SCP); "EXL3 as published loses about 0.6 bits per weight"; "EXL3
stores the embedding table… at 16 bits"; "as small as GGUF's (estimate)".

**What I found.**
- **turboderp's newest and best files are missing.** His model card lists "SCP: fractional-K + YAQA" as his newest
  quants. You measured them (`exl3scp-*` in exllamav3 on CUDA; at 3.00, KL 0.0627 WikiText and 0.0298 chat, against
  SC's 0.0707 and 0.0379). With the post's own interpolation rule (log KL linear in GiB), I get SCP's gap to the
  best other format as:

  | Level | Text | SCP | SC |
  |---|---|---|---|
  | `IQ3_XXS` | WikiText | −0.52 | −0.57 |
  | `IQ3_XXS` | chat | −0.49 | −0.72 |
  | `IQ2_XXS` | WikiText | −0.54 | −0.57 |
  | `IQ2_XXS` | chat | about −0.50 (smallest-file rule) | −0.61 |

  The conclusion survives, but the chat gap at 3.8 bits shrinks by a third. The post never says these files exist.
  The Mac-only rule belongs to the protocol's decision. A standalone post about "files people actually download"
  should show the best EXL3 file.
- **Upstream exllamav3 can already quantize the embedding.** `doc/convert.md` at tag **v1.6.7** (the version the
  study pins) documents `-eb / --embed_bits` (1-8; "16 (the default) to store the table unquantized"; "rotated and
  trellis-coded"), and says "The table of an existing EXL3 model can be quantized with
  `util/recompile.py --embed_bits`". So the 16-bit embedding is turboderp's *packaging default*, not a property of
  EXL3. The post's "EXL3 stores…" wording, and the protocol note that it "needs an unmerged fork" (perhaps true for
  MLXL3, unverified), will read as wrong to exllamav3 users. I could not see the commit history, so I cannot tell
  when the option landed.
- **"GGUF files store it in about 0.67 GiB" holds only for the `IQ3_XXS` anchor.** The 2-bit winners store it in
  0.26-0.39 GiB (UD-`IQ2_XXS` 0.305, NariQ-2.5 0.296, GSQ-`IQ2_XS` 0.259), so the "as small as GGUF's" row
  undercounts the 2-bit-level shift.
- **The "8-bit, measured" row is a shift measured once and applied to other files.** It was measured on the plain
  `exl3-3.00` file and applied to the whole SC curve.

**Fix.**
- Plot SCP (marked "needs CUDA") in Figure 1 and add an SCP line to the EXL3 table.
- Say that exllamav3 supports quantized embeddings (`--embed_bits`, `recompile.py`) but turboderp's published files
  use the 16-bit default.
- If you can, replace the hypothetical last row with a measurement: recompile one or two SC/SCP files with
  `--embed_bits 4` and score them in exllamav3 on CUDA, labelled post hoc.
- Use the matching competitor's embedding size at each level.
- Label row 2 "8-bit, measured on one file, applied as a shift".

### M6. Calibration data against test texts is a systematic, undiscussed driver, and the post calls NariQ's case "an untested guess"

**Where.** "One untested guess is that NariQ's calibration data looks more like chat than like Wikipedia."

**What I found.**
- **NariQ** states on its model card that it is "calibrated on real coding-agent traces". Its header also shows the
  embedding and output head split into 16 vocabulary bands with different trellis types (`token_embd.band00..15`,
  `output.band00..15`, types 44-49). That is a plausible second reason it does worse on WikiText: the rare-token
  bands get the fewest bits, and Wikipedia uses more rare tokens. This is a hypothesis, not a measurement.
- **turboderp's SC/SCP** are calibrated on a self-sampled chat trace ("one self-generated trace for calibration…";
  `optimize.md`). That matches the post's chat text, which is the bf16 model's own sampled replies.
- **unsloth** uses its own imatrix data (`imatrix_unsloth.gguf`); its contents are unverified here (unsloth.ai was
  not reachable).
- **bartowski** uses `calibration-v6.txt`; I have not checked whether it contains Wikipedia text.

**Why it matters.** The chat-vs-WikiText rank flip (M3) is likely driven by calibration domain. That is a fairness
issue for both texts. WikiText favours files calibrated on web text; the self-sampled chat text favours SC, SCP and
NariQ. The post's two-text design is right, but readers need to know who was calibrated on what.

**Fix.**
- Add a "calibration data" column (as stated by each maker, or "not stated").
- Cite NariQ's card instead of calling it an untested guess.
- Mention the banded embedding and head as a second, untested possibility.
- Add one sentence noting that the chat text is the same kind of data that SC and NariQ calibrate on.

### M7. Which analyses were planned is not disclosed, and the post hoc ones carry the conclusions

**Where.** The whole post. It gives no indication of what was fixed before measurement.

**What I found.** From the deviations log and the results headers:
- **Fixed in advance:** the EXL3-vs-best comparison at the `IQ3_XXS` level.
- **Added later:** the `IQ2_XXS` level (2026-12-03, after individual KL values were public on the branch but before
  any gap was computed) and the smallest-file rule (2026-12-05, before gaps were computed).
- **Post hoc:** the embedding sensitivity, the KT-vs-KS comparison and the family comparison (headers say "computed
  2026-12-07 after… the verdict").

The sections "Isolating the trellis", "Putting the two together" and the first, third and fourth bullets of "The
short version" all rest on post hoc analyses.

**Why it matters.** The post is not dishonest (it never claims pre-registration), but a reader cannot tell the
planned headline from analyses chosen after seeing the data. M3 shows how that choice can tilt a conclusion.

**Fix.** One short paragraph or footnote, without describing the decision the study served:
"Before measuring, I fixed the files, the two texts, the size axis and the comparison at bartowski's `IQ3_XXS`
quality level. I added the `IQ2_XXS` level after seeing individual file results but before computing any gap. The
embedding re-pack, the KT-vs-KS comparison and the trellis-family comparison were added after the results, and
should be read as exploratory."

---

## 4. Minor concerns

- **m1. Wrong paper number.** QuIP# 3-bit on Llama 2 70B (Table 5, ctx 4096) is 3.35, so +0.23, not +0.24.
- **m2. The paper also leaves the output head out.** "The paper's bit rates count only the layers, not the embedding
  table": QuIP#/QTIP also keep `lm_head` in 16 bits. Say "not the embedding table or output layer".
- **m3. The headline overstates the embedding share.** "almost all of it because it leaves the embedding table at
  16 bits" (top of post) conflicts with "closes half to two-thirds" (short version). The rest depends on the
  hypothetical row. Use the measured statement at the top.
- **m4. "Files as published" is not true for every format.** ik and sub-4-bit MLX/DWQ files were made by you, and
  `mlx-dwq-3` and `-3-gs32` with changed flags (`--target-dir` top-1,024 logits, batch size 2). Say so in that
  bullet. Published DWQ files may be stronger.
- **m5. "MLX's standard quants are unusable below 4 bits" is too strong for 3 bits.** At 3 bits, KL 0.204 is better
  than bartowski's `IQ2_XXS` (0.281), which many people use. Say "far behind at 3 bits, unusable at 2".
- **m6. Plain EXL3 is not in Figure 1.** The text says "turboderp's SC curve (solid blue) is better than his plain
  EXL3 files", but `make_figures.py` does not plot them (nor DWQ). Add the series or reword.
- **m7. GSQ-RCO is grey but matters.** It is the best non-trellis file on chat at the `IQ3_XXS` and `IQ3_M` levels
  (family table). Colour it or mention it.
- **m8. Engine controls do not test low-bit kernels.** "Every engine's 8-bit control stayed under KL 0.01, so no
  engine adds error of its own" is true only for the Q8_0 path in the ik and NariQ engines. Their KT/KS and NariQ
  low-bit Metal kernels were never cross-checked against a CUDA build. EXL3 was, through the 6-bit control and the
  check across engines. Given ik's history of a Metal regression on this model family, either cross-check one KT
  file and one NariQ file on CUDA or narrow the sentence. (An undetected kernel error would raise KL, so it would
  hurt those formats, not flatter them.)
- **m9. Unsourced agreement figure.** "The same file measured on two Macs agreed to 0.0001": I could not find this in
  the results files (`test_a_quality.json` has only the MLXL3/exllamav3 check). Point to the record.
- **m10. "GGUF has since borrowed trellis codes of its own, which are among the best files here".** Neither KT nor
  NariQ runs in mainline llama.cpp, Ollama or LM Studio (NariQ's card says so). Say "two llama.cpp forks".
- **m11. ik has newer trellis types that were not tested.** ik's README lists "Gyro Trellis quants (`TQ2_T`, …)"
  (PR 2812). One clause saying they were not tested avoids "you tested the old ones".
- **m12. Tooling bug.** `sizes.py` reports `embed_gib` 0.0 for `nariq-2.0` because its embedding is stored as
  `token_embd.bandNN.weight`, which the `EMBED` regex misses. `text_gib` is unaffected (the bands are counted), so no
  figure changes, but fix it before publishing the data.
- **m13. Wording of the EXL3 size.** "2.37 GiB of an 8.98 GiB file": the 8.98 GiB is text-model weights, not the file
  (the file also carries a vision tower of about 1 GiB). Say "of 8.98 GiB of text-model weights".
- **m14. The MoE remark** is fair in its hedge but could be framed better. Add three facts:
  - the EXL3 files are UnstableLlama's, not turboderp's;
  - the GGUF is a single bartowski file;
  - the embedding is a much smaller share of a 35B-A3B file, if its hidden size is 2,048 as in earlier Qwen 3.5 MoE
    models (unverified for 3.6), so EXL3's 16-bit-embedding penalty should be smaller there.

  That last point is consistent with your main thesis and is a better first explanation than "MoE favours trellis".
- **m15. Explain the rotation.** The trellis explanation is fine for non-specialists, but QTIP is "Trellises *and
  Incoherence Processing*". One sentence on the random rotation (EXL3 has it; ik's KT reportedly does not) helps with
  M1/M2.
- **m16. Hedge the KT-vs-KS intervals.** They resample text windows only. They do not cover interpolation error over
  a KS curve with points about 1 bpw apart, which the post rightly says. That caveat belongs next to the "0.03 to 0.17"
  in the short version too.
- **m17. Delete the HTML comment** "Notes for Enrique…" before publishing.

---

## 5. Novelty

**Already known or published:**

- **ik's own KT benchmarks.** PR 113 (Llama-3.1-8B-Instruct) reports "about 0.2 fewer bpw required to achieve the
  same quantization error" for KT vs i-, k- and iqk-quants, and early mixed results against `IQ2_XXS`. Community
  ik-quant cards also show `IQ2_KT` slightly beating `IQ2_KS`: e.g. a Kimi-K2.7-Code GGUF card reports PPL 2.896 at
  264.5 GiB vs 2.974 at 270.9 GiB (one uploader, MoE, from a web search). The post's "trellis helps a little" is
  consistent with these and is not new in direction. Its size (0.03-0.17) is in the same range.
- **Vendor comparisons on this very model.** unsloth's Qwen3.8-27B card says Dynamic v3.1 "outperforms other leading
  quants". A web-search snippet of unsloth's docs claims it surpasses "Exllama-3 and GSQ-RCO" on the Pareto frontier
  (unverified: unsloth.ai was not reachable from here). GSQ-RCO's card compares itself with UD on perplexity and
  tasks. NariQ's card compares KL on agent traces against other files. turboderp's card has KLD-vs-VRAM charts (I
  could not see their contents). The post's ranking ("UD best on WikiText, NariQ best on chat, EXL3 mid-pack") is
  consistent with the vendors' own claims.
- **Cross-vendor GGUF KL benchmarks** exist (for example the localbench Substack series on Gemma 4 31B, 53 GGUFs from
  four uploaders), including the warning that WikiText KL flatters files.
- **The embedding point** is in QTIP itself (Table 9 note), and exllamav3 already ships `--embed_bits` (M5). The
  community knows that EXL3 "bpw" excludes the embedding.

**What this post adds**, and it is worth saying so in the post:
1. One pinned, independent measurement putting EXL3 (with a check across engines), ik KT/KS, NariQ, UD, GSQ-RCO,
   bartowski and MLX/DWQ on **one size axis that counts the embedding**, with bootstrap intervals. None of the
   vendor charts does this, and each vendor measures on its own data.
2. A **decomposition of EXL3's deficit** into embedding packaging (measured at 8 bits) and the rest.
3. Evidence that **the ranking between trellis and lattice-VQ files flips with the scoring text** (WikiText vs the
   model's own chat). This is the most novel finding, currently buried in "two things I can't explain" and in an
   unpublished table.
4. A same-toolkit KT/KS contrast on a hybrid linear-attention model, once M1 is fixed.

---

## 6. Factual claims about the formats and the paper

| # | Claim in the post | Verdict | Source / how checked |
|---|---|---|---|
| 1 | QTIP is from Cornell | Correct | Paper p.1 |
| 2 | EXL3 is based on QTIP | Correct | exllamav3 README: "EXL3 quantization is a streamlined variant of QTIP" |
| 3 | Abstract quotes ("codebook with size exponential…", ≤8 dims, "separates the codebook size…", "ultra-high-dimensional", "state-of-the-art results in both…") | Correct | Paper abstract |
| 4 | Compared against QuIP# and AQLM, mostly Llama 2 | Correct; also GPTVQ on Llama 1, and Llama 3/3.1/3.2 tables | Paper §4, Tables 5-9 |
| 5 | Conclusion: "improves quantization quality at all tested bitrates" | Correct (continues "over the latest VQ-based PTQ methods") | Paper §5 |
| 6 | Llama 2 70B gaps: 2-bit +0.79 / +0.58; 4-bit +0.06 / +0.04 | Correct | Table 5, ctx 4096 (3.91, 3.70, 3.18, 3.16 vs 3.12) |
| 7 | Llama 2 70B 3-bit QuIP# +0.24 | **Wrong**: +0.23 (3.35) | Table 5 |
| 8 | Figure 1: "2 bit models scale better than theoretically optimal 4 bit models" | Correct | Paper Fig. 1 caption |
| 9 | At 3 and 4 bits QTIP "roughly halves the perplexity gap" | Correctly quoted; the paper's wording is generous (70B 4-bit is 0.06 → 0.04) | Paper §4.2 |
| 10 | "Gains largest at 2 bits" | Correct in perplexity; **not** in bits saved (M2) | My conversion of Table 5 |
| 11 | Paper's bit rates exclude the embedding; Table 9 quote on small Llama 3 | Correct quote; the output head is also excluded (m2) | Paper §4.2, Table 9 |
| 12 | The paper does not compare against GGUF | Correct, though GGUF i-quants descend from QuIP#'s E8 idea (M4) | Paper; llama.cpp PR #4773 |
| 13 | Trellis: "each weight's value depends on the bits before it…" | Broadly correct for the bitshift trellis; omits the rotation and Viterbi search (m15) | Paper §2.3, §3.1 |
| 14 | ik `IQn_KT` are "trellis codes inspired by QTIP" | Correct; per PR 113, no Hadamard and no Viterbi (current code unverified) | ik README (trellis section, PR 113); PR 113 page summary |
| 15 | ik `IQn_KS` are "not trellis" | Correct (non-linear scalar types with block scales) | ik README type list; ik discussion #8 (from memory, not re-read) |
| 16 | KT and KS made with "the same embedding and output types" | **Wrong for the embedding**; output same | llama-quantize.cpp @ `9513b3d4` l.424-470; `a_sizes.json` |
| 17 | Fig. 2: "only the quantizer differs" | **Wrong**: 2-bit recipes promote about 3 B weights differently (M1) | llama-quantize.cpp l.538-597, 641-668, 857 |
| 18 | NariQ is trellis | Correct ("trellis-coded post-training quantization"; "build on QTIP") | NariQ model card |
| 19 | NariQ chat advantage: calibration is "an untested guess" | The card states agent-trace calibration; the guess is supported | NariQ model card |
| 20 | bartowski i-quants, UD, GSQ-RCO are "not trellis" | Correct; but mostly E8/grid VQ, not scalar (M4) | GGUF headers read remotely; PR #4773 |
| 21 | GSQ-RCO: scalar quantization | Card says scalar; files use i-quant grid types; how these fit together is unresolved | GSQ-RCO card; headers |
| 22 | unsloth UD = careful allocation | Correct (per-tensor mixed types in headers); calibration data unverified | UD headers; unsloth card |
| 23 | turboderp SC = "self-calibrated" | Correct; also a per-tensor sensitivity-optimised allocation | exllamav3 `doc/optimize.md` v1.6.7 |
| 24 | EXL3 stores the embedding at 16 bits | True of the published files; **not a format limit** (`--embed_bits` 1-8 in v1.6.7) | exllamav3 `doc/convert.md` @ v1.6.7 |
| 25 | EXL3 embedding 2.37 GiB of 8.98 | Correct (text-model GiB, m13) | `a_manifest.json` |
| 26 | "GGUF files store it in about 0.67 GiB" | Only for the `IQ3_XXS` anchor; 0.26-0.51 for 2-bit files | `a_manifest.json` |
| 27 | turboderp "2.00 bpw" = 3.01 bpw here | Correct | `test_a_quality.md` |
| 28 | Gap numbers, intervals, KT/KS table, MLX numbers, 8-bit controls < 0.01, MLXL3/exllamav3 0.0689/0.0695 | Correct as transcribed | Results files |
| 29 | "Two Macs agreed to 0.0001" | Unverified | Not in the results files I read |
| 30 | MoE: EXL3 0.092 vs bartowski `IQ2_XS` 0.167 | Not checked in raw data; the JSON verdict says "ahead"; EXL3 files are UnstableLlama's | `a_moe.json` |
| 31 | 0.57 bpw ≈ 1.7 GiB; 0.16 bpw ≈ half a GB | Correct (×25.62 B / 8 / 2^30) | Arithmetic |

Sources:
- QTIP PDF (local).
- [exllamav3 README](https://github.com/turboderp-org/exllamav3); `doc/convert.md` and `doc/optimize.md` at tag v1.6.7, via raw.githubusercontent.com.
- ik_llama.cpp `src/llama-quantize.cpp` and README at `9513b3d4`, via raw.githubusercontent.com.
- [ik_llama.cpp PR 113](https://github.com/ikawrakow/ik_llama.cpp/pull/113), via a page summary.
- [llama.cpp PR #4773](https://github.com/ggml-org/llama.cpp/pull/4773) and [discussion #4327](https://github.com/ggerganov/llama.cpp/discussions/4327), via web search.
- Hugging Face cards: [NariQ](https://huggingface.co/nari-labs/Qwen3.8-27B-NariQ-GGUF), [GSQ-RCO](https://huggingface.co/ISTA-DASLab/Qwen3.8-27B-GSQ-RCO-GGUF), [turboderp EXL3](https://huggingface.co/turboderp/Qwen3.8-27B-exl3), [unsloth](https://huggingface.co/unsloth/Qwen3.8-27B-GGUF).
- GGUF tensor-type headers of bartowski, UD, GSQ-RCO and NariQ files, read with HTTP range requests.
- [Kimi-K2.7-Code GGUF card](https://huggingface.co/gghfexp/Kimi-K2.7-Code-GGUF) and the [localbench Gemma 4 31B benchmark](https://localbench.substack.com/p/gemma-4-31b-gguf-kl-divergence), via web search.
- [unsloth Dynamic v3 docs](https://unsloth.ai/docs/basics/unsloth-dynamic-v3.0-gguf), search snippet only.

---

## 7. Conflicts of interest and bias risks

- **Disclosure.** The author contributes to MLXL3, the engine used for every EXL3 number that decides, and the
  previous post used EXL3. The post names MLXL3 only as an engine. Add one line, such as "I contribute to MLXL3, the
  Mac engine used here for EXL3", without describing the decision the study served. This disclosure is standard
  practice and costs nothing.
- **Ways the write-up could favour EXL3:**
  - The embedding analysis is a rescue applied only to EXL3. No other format got an "improved packaging" scenario.
    For example, bartowski's files could use UD-like allocation, and GGUF files could use NariQ-style banded
    embeddings.
  - The hypothetical "as small as GGUF's" row assumes zero KL cost.
  - "Not a verdict on QTIP" and "EXL3's trellis-coded layers roughly tie" soften the headline.
  - The cross-check across engines is one file.

  These are reasonable, and labelled, but they lean one way.
- **Ways the write-up could disfavour EXL3:**
  - The SCP files, turboderp's best, are left out (M5).
  - The fact that upstream exllamav3 already quantizes embeddings is left out (M5).
  - The Llama 2 70B framing understates QTIP's 3-4-bit gains (M2).
  - The closing conclusion against trellis uses the WikiText row only (M3).

  An author anxious not to look partial to EXL3 might over-correct in exactly these ways.
- **Net.** Neither direction dominates. The measured numbers look clean. The interpretive choices (which rows, which
  text, which comparisons are called controlled) are where bias could enter, and the fixes above make them
  symmetric.
- **What an expert in the local-LLM community will object to first, in order:**
  1. "Your KT-vs-KS is not controlled: ik's IQ2_KT recipe bumps attn_qkv to IQ3_K and trellis-codes the embedding,
     and ik's KT isn't QTIP anyway (no RHT, no Viterbi)."
  2. "You left out turboderp's SCP quants, and exllamav3 has `--embed_bits`; just recompile."
  3. "WikiText KL against chat KL decides the winner, and NariQ, UD and SC are calibrated on chat or agent data. You
     are measuring calibration domain."
  4. "Your 'not trellis' files are QuIP#'s E8 lattice by another name."
  5. "One model."

---

## 8. What is done well

- The size axis counts every byte used for text generation, embedding included, and excludes vision and MTP
  symmetrically. The fix to the MTP handling on 2026-12-04, which had favoured EXL3, was made before any gap existed.
- Controls for each engine, an MLXL3-vs-exllamav3 cross-check on the same file, and pinned commits and SHA-256 for
  every input. The KT rebuild reproduced bit-for-bit (`rental.md`).
- Two texts, one of them the model's own chat output. This is the right instinct, and it produced the most
  interesting result.
- The bpw-at-equal-KL metric with paired bootstrap intervals is far more informative than comparing KL at nominal bit
  widths, and the smallest-file rule is stated and shown not to drive the 2-bit result.
- Candid caveats (one model, KL rather than tasks, nothing above 4.6 bpw), and the MoE hedge.
- Accurate quotation of the paper, apart from one number. The post understands the embedding issue the paper itself
  flags.
- Clear writing for non-specialists.
