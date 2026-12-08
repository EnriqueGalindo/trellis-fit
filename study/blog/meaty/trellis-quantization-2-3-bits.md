---
title: "Is trellis quantization best at 2 to 3 bits?"
date: 2026-12-08
description: "I measured 40 quantized files of one 27B model against the QTIP paper's claim. Trellis files are among the best, but their edge doesn't grow as bits fall."
slug: trellis-quantization-2-3-bits
heroImage: "https://storage.googleapis.com/meatyblog-content/images/trellis-quantization-2-3-bits-hero.png"
heroImageAlt: "The trellis edge in bits per weight at four quality levels: near zero or negative on WikiText, +0.14 rising to about +0.5 on chat text"
draft: false
---

QTIP, from Cornell, quantizes a model's weights with a trellis code instead of rounding each weight or looking it up
in a small codebook. The paper shows trellis coding beating the best methods of its day at 2, 3 and 4 bits per
weight, with the biggest gains at the low end. The usual summary is that trellis matters most at 2 to 3 bits.

Trellis has since left the paper. It is behind EXL3, the format turboderp's exllamav3 uses (and the format of the
2-bit models in [my last post](/posts/jima-2-bit-models-16gb-mac/)), ik_llama.cpp's `KT` types and NariQ's GGUF files. So I wanted to know whether the
summary holds on a current model, against the quantized files people actually download. I measured 40 files of one
model in eleven formats, five of them trellis, and plotted quality against size.

My claim is narrow:

- **Trellis files are among the best, but not uniformly the best.** Which kind wins depends on the text you score
  them on: on WikiText the best file at each size is a codebook format, on the model's own chat text it is a trellis
  format.
- **The trellis edge does not grow as bits fall.** Not in my data, and, measured in bits saved, not clearly in the
  paper's either.
- **Within one toolkit, a trellis code helps a little.** ik_llama.cpp's trellis files beat its non-trellis files by
  0.03 to 0.17 bits per weight at 2.6 and 3.4 bits, and by less or not at all at 4.3.

Caveats belong at the top. This is one model, a dense 27B. Quality here means how closely a quantized model's
next-word probabilities follow the full model's; I ran no task benchmarks for this post. I contribute to MLXL3, the
Mac engine I used to run most of the EXL3 files.

## A few terms first

- **Quantization.** Storing a model's weights in fewer bits than the 16 they are trained in. Fewer bits means a
  smaller file and a damaged model; the question is always how damaged.
- **Bits per weight (bpw).** Here I count every byte the model uses to generate text, embedding table and output
  layer included, divided by the 25.6 billion weights in its layers. Format names count only the layers, so the
  numbers differ: turboderp's "2.00 bpw" EXL3 file is 3.01 bpw on this scale. Where I name a file by its own label,
  I give this scale's number beside it.
- **Codebook (vector) quantization.** Code several weights at once by picking the nearest entry from a fixed list of
  short vectors. QuIP#, the method QTIP was measured against, uses a list built from the E8 lattice. llama.cpp's
  "i-quants" (`IQ2_XXS`, `IQ3_XXS` and so on) borrow that idea, so most of the non-trellis GGUF files below are,
  roughly, the kind of method QTIP set out to beat.
- **Trellis.** Code a long run of weights as a path through a fixed state machine. Each weight's value depends on the
  bits before it, which lets a few bits per weight describe hundreds of weights together, where a codebook manages
  about eight. QTIP pairs this with a random rotation of each weight matrix first, which makes the weights look like
  Gaussian noise that the trellis codes well.
- **KL divergence.** How far a quantized model's next-word probabilities drift from the full model's. Zero means
  identical. Lower is better.

## What the paper claims

QTIP's abstract: vector quantization "requires a codebook with size exponential in the dimension", which limits it to
about eight dimensions. A trellis "separates the codebook size from the bitrate and effective dimension", allowing
"ultra-high-dimensional quantization", and QTIP's codes "achieve state-of-the-art results in both quantization quality
and inference speed". Its conclusion: QTIP "improves quantization quality at all tested bitrates over the latest
VQ-based PTQ methods, QuIP# and AQLM".

Here is how big the gains are on Llama 2 70B, as perplexity above the full model's 3.12 (Table 5):

| Bits | QuIP# | QTIP |
|---|---|---|
| 2 | +0.79 | +0.58 |
| 3 | +0.23 | +0.14 |
| 4 | +0.06 | +0.04 |

Read this way, the gain is largest at 2 bits: 0.21 of perplexity, against 0.09 at 3 bits and 0.02 at 4. The paper's
Figure 1 makes the 2-bit case its headline: "with QTIP, 2 bit models scale better than theoretically optimal 4 bit
models."

This post measures in a different unit, though: how many fewer bits per weight a method needs for the same quality.
Read that way, the same table says something else. Reading between QuIP#'s 2-, 3- and 4-bit results, QTIP saves
about 0.25 to 0.4 bits per weight at 2 bits and about 0.4 to 0.6 at 3 bits on Llama 2. The ranges come from two
reasonable ways of reading between the paper's bit rates (on a log scale of perplexity, or of perplexity above the
full model's), and the 7B and 70B models. Either way, in bits the advantage is not concentrated at 2 bits; if
anything it is a little larger at 3. On Llama 3 (Table 7) QTIP's lead in perplexity stays large at 3 and 4 bits too.

The paper's bit rates count only the layers, not the embedding table or the output layer. And it does not compare
against GGUF files, which is what most people running models on their own machines use. That gap is what I tested.

## What I measured

**The model.** Qwen3.8-27B, a dense model: every token passes through every weight.

**The files.** 40 quantized files. Most are published on Hugging Face. I made the ik_llama.cpp files with its own
tools from bartowski's published importance data, and the MLX files below 4 bits and the DWQ files with mlx-lm.

| Format (files) | Trellis | Engine |
|---|---|---|
| EXL3, turboderp, plain (3) | yes | MLXL3 on Mac |
| EXL3, turboderp "SC", self-calibrated (4) | yes | MLXL3 on Mac |
| EXL3, turboderp "SCP" (4) | yes | exllamav3 on an NVIDIA GPU |
| ik_llama.cpp `IQn_KT` (3) | yes | ik_llama.cpp |
| NariQ GGUF (3) | yes | NariQ's llama.cpp fork |
| bartowski i-quants (4) | no | llama.cpp |
| unsloth Dynamic, UD (5) | no | llama.cpp |
| GSQ-RCO (3) | no | llama.cpp |
| ik_llama.cpp `IQn_KS` (3) | no | ik_llama.cpp |
| MLX (4) | no | mlx-lm |
| MLX DWQ (4) | no | mlx-lm |

MLXL3 cannot load turboderp's newest (SCP) files yet, so I measured them in his own exllamav3, on a rented GPU.

**Two texts.**
- WikiText-2: 16 windows of 2,048 tokens, scoring the second half of each. A common benchmark text.
- Chat: the full model's own sampled replies to 40 prompts covering code, reasoning, writing, tool use and other
  languages, with thinking on and up to 800 tokens each; 12 windows, covering 38 of the 40. Most of this text,
  about three-quarters, is the model's reasoning before its answer, and 14 of the 40 replies run out of tokens before
  answering. It is the kind of text a reasoning model actually produces, and it is very predictable to the model
  that wrote it.

**The reference.** The full bf16 model's probabilities on both texts, computed once.

**Checks.**
- Every engine's 8-bit file (6-bit for EXL3) stayed under KL 0.01, so no engine adds error of its own at high bit
  rates. These controls do not exercise the low-bit code paths.
- The same file measured on two Macs agreed to 0.0001.
- One EXL3 file measured in MLXL3 on a Mac and in exllamav3 on an NVIDIA GPU: KL 0.0689 against 0.0695.

**How I compare.** Pick a quality level: the KL of one of bartowski's files. For each format, find how many bits per
weight it needs to reach that KL, reading between its files on a log scale. If every file of a format is already
better than the level, I count its smallest file; if none reaches it, the format sits out that level. The difference
between two formats is the gap, in bits per weight. The intervals come from resampling the text windows 2,000 times;
they do not cover which files happen to exist or how a curve bends between two files, and for gaps that rest on a few
widely spaced files those matter more.

**What was planned.** The files, the two texts, the quality levels and the rule for comparing formats were fixed
before I computed any gap; the 2.7-bit level and the rule for files that already beat a level were set after
individual file results were visible. The comparison I planned was a narrower one, between EXL3 and everything else.
The trellis-against-non-trellis comparison this post leads with, and the ik comparison, were added after the results.
The plan also listed more files than I measured: 19 were never run, and 4 beyond the first set were added by a rule
written beforehand, to bracket the quality levels.

## The result

![Two panels of quality against size for 40 files in eleven formats, WikiText above and chat text below. Trellis formats are solid lines, the others dashed. On WikiText the lowest curves at each size are codebook formats; on chat they are trellis formats.](https://storage.googleapis.com/meatyblog-content/images/trellis-quantization-2-3-bits-fig1.png)

*Figure 1. Quality (KL divergence from the full model, lower is better) against size for every format, WikiText above, chat below. Solid lines are trellis formats, dashed are not.*

Lower and further left is better.

**On WikiText, the best line is not a trellis format.** unsloth's UD files, built mostly on llama.cpp's codebook types, are
lowest almost everywhere. NariQ (trellis) is close at 2 to 3 bits, and ik's `KT` (trellis) and GSQ-RCO are close at
3.5 to 4.

**On chat, the best line is a trellis format.** NariQ is lowest by a clear margin. EXL3 SCP, ik's `KT`, unsloth UD
and GSQ-RCO bunch together behind it.

**MLX falls off sharply below 4 bits.** On WikiText, KL 0.063 at 4 bits, close to bartowski's 0.053 at a similar
size; then 0.204 at 3 bits (3.68 bpw), a quality bartowski reaches at about 3.0 bpw; then 1.46 at 2 bits, which is
not usable. MLX's simple rounding is the baseline every method here is trying to beat, and below 4 bits they all do.

## Trellis against everything else, by bit rate

To answer the title question directly: at each quality level, how many bits per weight does the best trellis file
need, against the best non-trellis file?

![The trellis edge in bits per weight at four quality levels. On WikiText it is -0.03 and -0.05 at 2.69 and 2.76 bits, then -0.36 and -0.22 at 3.77 and 4.56 bits. On chat text it is +0.14, +0.14, +0.53 and +0.51.](https://storage.googleapis.com/meatyblog-content/images/trellis-quantization-2-3-bits-fig2.png)

*Figure 2. How many bits per weight the best trellis file saves over the best non-trellis file, at four quality levels, one line per text. Above zero, trellis needs fewer bits.*

| Quality level | WikiText | Chat |
|---|---|---|
| bartowski `IQ2_XXS` (2.69 bpw) | -0.03 (-0.09 to +0.03), a tie: NariQ / unsloth UD | +0.14, NariQ ahead of unsloth UD |
| bartowski `IQ2_XS` (2.76 bpw) | -0.05 (-0.14 to +0.03), a tie: NariQ / unsloth UD | +0.14, NariQ ahead of unsloth UD |
| bartowski `IQ3_XXS` (3.77 bpw) | -0.36 (-0.45 to -0.29): unsloth UD ahead of ik `KT` | +0.53 (+0.46 to +0.60): NariQ ahead of GSQ-RCO |
| bartowski `IQ3_M` (4.56 bpw) | -0.22 (-0.34 to -0.03): unsloth UD ahead of ik `KT` | +0.51 (+0.00 to +0.59): NariQ ahead of GSQ-RCO |

Positive means the best trellis file needs fewer bits; 90% intervals in brackets. At the two lowest levels the best
files include the smallest file of their format, which already beats the level, so those gaps are uncertain: on
WikiText the non-trellis lead could be larger, and on chat the gap could go either way, which is also why the chat
intervals there collapse to a point.

Three things to read out of this.

**Neither kind wins outright.** On WikiText, codebook-based files are level with trellis at 2.7 bits and ahead by a
third of a bit at 3.8. On chat, trellis files lead at every level, by half a bit at 3.8.

**The trellis edge does not grow at lower bit rates.** On chat it is smallest at 2.7 bits (+0.14) and largest at 3.8
and 4.6 (+0.5). On WikiText, trellis does relatively best at 2.7 bits, but only in the sense of tying instead of
losing, and that is exactly where the smallest-file caveat bites. There is no sign of an advantage that opens up as
bits get scarce.

**The answer depends on the text more than on the bit rate.** At 3.8 bits the gap swings from -0.36 to +0.53 bits per
weight between the two texts, a larger swing than anything bit rate does.

## Why the text matters

Almost every format scores better on chat than on WikiText, but some much more than others: chat KL is about 0.35 to
0.55 of WikiText KL for NariQ and turboderp's SCP files, and 0.7 to 1.0 for bartowski's.

Part of this is calibration. NariQ's model card says it was calibrated on coding-agent traces, text much like this
chat text, and turboderp's SC and SCP files are self-calibrated, on the model's own output. A format tuned on text
like the test text will look good on it.

Calibration may not be the whole story, though. ik's `KT` and `KS` files share the same importance data, and `KT`
still gains more on chat than `KS` does, from the trellis code or from the recipe differences described next. I
don't know what about a model's own reasoning text favours some quantizers.

## Isolating the trellis, as far as one toolkit allows

The comparison above pits whole formats against each other: different authors, calibration data and bit allocation,
not just trellis against codebook. To see what the trellis code itself does, I need two formats that differ only in
the quantizer. The closest I have is ik_llama.cpp: its `IQn_KT` types are trellis codes inspired by QTIP, its `IQn_KS`
types are not, and I made both from the same model with the same tools and importance data, and ran them in the same
engine.

They are not a clean pair. ik's recipes for the two also differ in the embedding table's type and in a few other
tensors. The 2-bit trellis recipe gives the attention projections of the linear-attention layers a 3-bit
non-trellis type, which makes up most of the 0.3 GiB the `IQ2_KT` file has over `IQ2_KS`. And the trellis files
were made on a different machine. So part of what follows is bit allocation, not the trellis.

![ik_llama.cpp's trellis KT files against its KS files. The KT files need 0.03 to 0.17 fewer bits per weight at 2.6 and 3.4 bits, and about the same at 4.3 bits.](https://storage.googleapis.com/meatyblog-content/images/trellis-quantization-2-3-bits-fig3.png)

*Figure 3. ik_llama.cpp's trellis KT files against its non-trellis KS files.*

Bits per weight the `KT` file saves against the `KS` line at the same KL; positive means trellis needs fewer bits:

| Trellis file | WikiText | Chat |
|---|---|---|
| `IQ2_KT` (2.60 bpw) | +0.03 (+0.01 to +0.06) | +0.17 (+0.10 to +0.23) |
| `IQ3_KT` (3.43 bpw) | +0.03 (-0.01 to +0.08) | +0.16 (+0.13 to +0.20) |
| `IQ4_KT` (4.34 bpw) | -0.06 (-0.18 to +0.06) | +0.05 (+0.00 to +0.10) |

The `KS` line has only three files, so these numbers come from reading between points far apart; drawn differently,
the 2.6-bit WikiText number could be anywhere from about -0.03 to +0.12. The direction is more reliable than the size.

With those caveats: the trellis files are a little better at 2.6 and 3.4 bits, mostly on chat, and the advantage is
smaller or gone at 4.3. That matches the paper's pattern that trellis helps less at 4 bits. Two things do not match.
The edge does not grow from 3.4 to 2.6 bits; it is flat. And it is small: 0.03 to 0.17 bits per weight, against the
paper's 0.25 to 0.6 over QuIP#. ik's trellis types are inspired by QTIP but are not the same design, and ik's
non-trellis types are a different baseline from QuIP#, so this is not a replication. It is what a trellis code buys
inside one current toolkit.

## A note on EXL3

EXL3 is the best-known trellis format, so its line in Figure 1 needs a word. To reach the same quality as the best
GGUF files, an EXL3 file needs about half a bit per weight more, at both 2.7 and 3.8 bits per weight.

Most of that extra half bit has nothing to do with the trellis. Every model has an embedding table, the lookup that
turns each token into its first vector. Published EXL3 files keep it at full 16-bit precision, which is 2.37 GiB on
this model. The GGUF files shrink it to between 0.2 and 0.7 GiB. One EXL3 file in the test was also built with an
8-bit table: it was 1.18 GiB smaller, and its KL did not change. If every EXL3 file were 1.18 GiB smaller, EXL3 would
need only about 0.1 bits per weight more than the best GGUF files. exllamav3 has an option for this (`--embed_bits`);
the published files don't use it.

## What this does and doesn't show

- **One dense model.** Quantization results vary between models; this is Qwen3.8-27B.
- **KL, not tasks.** KL measures closeness to the full model. In my last post, KL ranked files in the wrong order
  for coding. A format that wins here can still lose on a benchmark.
- **Two texts that disagree.** Neither is "the" answer; which one matters depends on what you use the model for.
- **Whole formats, mostly.** Except within ik_llama.cpp, the trellis-against-codebook comparison is between formats
  that also differ in calibration data, bit allocation and embedding handling.
- **Up to about 4.7 bits.** I measured nothing above that.
- **Files as their authors ship them,** except the ik and low-bit MLX files I made. Other recipes of the same formats
  could do better or worse. ik_llama.cpp also has newer trellis types (`TQ2_T` and others) that I did not test.
- **Not a verdict on QTIP.** The paper compared against the research methods of 2024, on Llama models.

## The short version

- **Trellis files are among the best at 2 to 4 bits, but which kind wins depends on the text.** On WikiText the best
  files are codebook-based; on the model's own chat text they are trellis.
- **The trellis edge does not grow as bits fall.** On chat it is largest at 3.8 to 4.6 bits; on WikiText trellis at
  best ties at 2.7 bits.
- **The paper's own gain, measured in bits saved, is not concentrated at 2 bits either:** about 0.25 to 0.4 bits per
  weight at 2 bits and 0.4 to 0.6 at 3. In perplexity it is largest at 2 bits.
- **Within one toolkit, a trellis code helps a little:** 0.03 to 0.17 bits per weight at 2.6 to 3.4 bits, less or
  none at 4.3, from a pair that is not perfectly matched.
- **MLX's standard quants fall off sharply below 4 bits** on this model.

Everything is public: the file list with exact versions, the scripts, the raw measurements, the analysis and the two
reviews of this post, in the
[trellis-fit repository](https://github.com/EnriqueGalindo/trellis-fit/tree/study/engine-choice/study).
