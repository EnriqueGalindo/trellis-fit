# Is trellis quantization best at 2 to 3 bits?

QTIP, from Cornell, quantizes a model's weights with a trellis code instead of rounding each weight or looking it up
in a small codebook. It is the idea behind EXL3, the format turboderp's exllamav3 uses, and the format of the 2-bit
models in my last post. The paper shows trellis coding beating the best methods of its day at 2, 3 and 4 bits per
weight, with the biggest gains at the low end. The usual summary is that trellis matters most at 2 to 3 bits.

I wanted to know whether that holds on a current model, against the quantized files people actually download. So I
measured 40 files of one model in eleven formats and plotted quality against size.

My claim is narrow, and it comes in three parts.

- **A trellis code helps a little.** Within one toolkit, ik_llama.cpp's trellis files beat its non-trellis files by
  a small margin at 2.6 and 3.4 bits per weight, and by less or not at all at 4.3. The two recipes differ in more than the trellis, so
  this is suggestive, not clean.
- **EXL3's trellis-coded layers roughly tie the best GGUF files.** Depending on how you count the embedding table,
  EXL3 is from about 0.1 bits per weight behind to about 0.2 ahead.
- **EXL3 files as published lose by about 0.5 bits per weight,** mostly because they store the embedding table at 16 bits.
  That is a default, not a limit of the format.

And one finding I did not expect: which format looks best depends on the text you score it on.

Caveats belong at the top. This is one model, a dense 27B. Quality here means how closely a quantized model's
next-word probabilities follow the full model's; I ran no task benchmarks for this post. I contribute to MLXL3, the
Mac engine I used to run the EXL3 files, and I used EXL3 files in my last post.

## A few terms first

- **Quantization.** Storing a model's weights in fewer bits than the 16 they are trained in. Fewer bits means a
  smaller file and a damaged model; the question is always how damaged.
- **Bits per weight (bpw).** Here I count every byte the model uses to generate text, embedding table and output
  layer included, divided by the 25.6 billion weights in its layers. Format names count only the layers, so the
  numbers differ: turboderp's "2.00 bpw" EXL3 file is 3.01 bpw on this scale. Where I name a file by its own label,
  I give this scale's number beside it.
- **Codebook (vector) quantization.** Code several weights at once by picking the nearest entry from a fixed list of
  short vectors. QuIP#, the method QTIP was measured against, uses a list built from the E8 lattice. llama.cpp's
  "i-quants" (`IQ2_XXS`, `IQ3_XXS` and so on) borrow that idea, so most of the GGUF files below are, roughly, the
  kind of method QTIP set out to beat.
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

Two details matter later. The paper's bit rates count only the layers, not the embedding table or the output layer,
and it notes itself that for small Llama 3 models "the embedding layers are very large relative to the decoder
layers", so that "quantizing the decoder layers to fewer than 4 bits does not make a significant difference on the
final model size." And it does not compare against GGUF files, which is what most people running models on their own
machines use. That gap is what I tested.

## What I measured

**The model.** Qwen3.8-27B, a dense model: every token passes through every weight. Its embedding table alone is
2.37 GiB at 16 bits.

**The files.** 40 quantized files. Most are published on Hugging Face. I made the ik_llama.cpp files with its own
tools from bartowski's published importance data, and the MLX files below 4 bits and the DWQ files with mlx-lm.

| Format | Trellis? | Files | Engine |
|---|---|---|---|
| EXL3, turboderp, plain | yes | 3 | MLXL3 on Mac |
| EXL3, turboderp "SC" (self-calibrated) | yes | 4 | MLXL3 on Mac |
| EXL3, turboderp "SCP" | yes | 4 | exllamav3 on an NVIDIA GPU |
| ik_llama.cpp `IQn_KT` | yes | 3 | ik_llama.cpp |
| NariQ GGUF | yes | 3 | NariQ's llama.cpp fork |
| bartowski i-quants | no | 4 | llama.cpp |
| unsloth Dynamic (UD) | no | 5 | llama.cpp |
| GSQ-RCO | no | 3 | llama.cpp |
| ik_llama.cpp `IQn_KS` | no | 3 | ik_llama.cpp |
| MLX | no | 4 | mlx-lm |
| MLX DWQ | no | 4 | mlx-lm |

turboderp's SCP files are his newest. MLXL3 cannot load them yet, so I measured them in his own exllamav3, on a
rented GPU.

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
- One EXL3 file measured in MLXL3 on a Mac and in exllamav3 on an NVIDIA GPU: KL 0.0689 against 0.0695. So the
  EXL3 numbers are the format's, not the Mac engine's.

**How I compare.** Pick a quality level, such as the KL of bartowski's `IQ3_XXS` file. For each format, find how many
bits per weight it needs to reach that KL, reading between its files on a log scale. If every file of a format is
already better than the level, I count its smallest file; if none reaches it, the format sits out that level. The
difference between two formats is the gap, in bits per weight. The intervals come from resampling the text windows
2,000 times; they do not cover which files happen to exist or how a curve bends between two files, and for gaps that
rest on a few widely spaced files those matter more.

**What was planned.** I fixed the main comparison (EXL3 against the best of the rest at two quality levels) before
computing any gap. The 2.7-bit level and the rule for files that already beat a level were set after individual file
results were visible, but before any gap. The plan listed more files than I measured: 19 were never run, and 4 beyond the first set were
added by a rule written beforehand, to bracket the quality levels. Everything else here was added after the results:
including the SCP files, the embedding comparison, the ik comparison and the family comparison.

## The result

[Figure 1: fig1_quality_vs_size.png. Quality against size for every format, WikiText on the left, chat on the right.
Solid lines are trellis formats, dashed are not.]

Lower and further left is better.

**On WikiText, the best line is not a trellis format.** unsloth's UD files are lowest almost everywhere, with NariQ
close at 2 to 3 bits and ik's `KT` and GSQ-RCO close at 3.5 to 4.

**On chat, the best line is a trellis format.** NariQ is lowest by a clear margin. EXL3 SCP, ik's `KT`, unsloth UD
and GSQ-RCO bunch together behind it.

**EXL3 sits in the middle on both.** turboderp's three EXL3 variants improve in order (plain, SC, SCP). At the 3.8-bit
level, SCP is ahead of bartowski on WikiText and second only to NariQ on chat, but behind the best on both.

**MLX falls off sharply below 4 bits.** On WikiText, KL 0.063 at 4 bits, close to bartowski's 0.053 at a similar
size; then 0.204 at 3 bits (3.68 bpw), a quality bartowski reaches at about 3.0 bpw; then 1.46 at 2 bits, which is
not usable. The DWQ versions are better at 2 and 3 bits but follow the
same shape.

### EXL3 against the best of the rest

Bits per weight EXL3's best file needs, minus the best other format's, at the same KL:

| Quality level | Text | EXL3 needs | 90% interval | Best other format |
|---|---|---|---|---|
| bartowski `IQ2_XXS` (2.69 bpw) | WikiText | at least 0.54 more | 0.50 to 0.59 | unsloth UD |
| | chat | about 0.50 more | | NariQ |
| bartowski `IQ3_XXS` (3.77 bpw) | WikiText | 0.52 more | 0.47 to 0.58 | unsloth UD |
| | chat | 0.49 more | 0.42 to 0.56 | NariQ |

The best EXL3 file is turboderp's SCP at every level. On a 27B model, half a bit per weight is about 1.5 GiB.

At the 2.7-bit level, the best other format is already better than the level with its smallest file, so I count it
at that size; on WikiText the real gap could be larger, hence "at least". On chat, EXL3's smallest SCP file is also
better than the level, so both sides sit at their smallest file: the gap could be larger or smaller, and the
interval collapses because both ends are fixed files. With only formats whose curves pass through the level, the gap is 0.51 on WikiText (against NariQ) but
only 0.15 on chat (against ik's `KS`). Single files matter here: dropping NariQ's smallest file alone would shrink the
2.7-bit chat gap from 0.50 to 0.35.

### Where EXL3's bits go

EXL3 stores the embedding table, the lookup that turns each token into its first vector, at 16 bits by default: 2.37
GiB of the 8.98 GiB of text-model weights in turboderp's 2.00 file. The GGUF files here store theirs in 0.2 to 0.7
GiB. exllamav3 can quantize it (`--embed_bits`); the published files just don't.

In my last post I stored that table in 8 bits and measured no loss in KL. Here is the gap under three ways of
counting:

| How EXL3's embedding is counted | 2.7 bpw, WikiText | 2.7 bpw, chat | 3.8 bpw, WikiText | 3.8 bpw, chat |
|---|---|---|---|---|
| 16-bit, as published | -0.54 or worse | about -0.50 | -0.52 | -0.49 |
| 8-bit, measured on one file | -0.14 or worse | about -0.10 | -0.12 | -0.09 |
| Layers only: every file's own embedding left out | +0.15 at most | about +0.23 | +0.14 | +0.21 |

Gap in bits per weight; negative means EXL3 needs more. For the 8-bit row, I stored the table of one plain EXL3 file
(3.00 bpw) in 8 bits: it lost 1.18 GiB and its KL rose by 2% on WikiText and not at all on chat. I applied that
size saving to every EXL3 file. The layers-only row is the paper's way of counting. It flatters
EXL3, because EXL3's full-precision table costs it no quality while every GGUF file pays a little for its compressed
one.

So EXL3's trellis-coded layers roughly tie the best GGUF files: a little behind if EXL3 shipped an 8-bit table, a
little ahead if you ignore the table entirely. The files as published lose by about half a bit, most of it the table.

## Trellis against everything else

The paper's claim is about trellis codes in general, not EXL3. Taking the best trellis file of any format against the
best non-trellis file, as published:

| Quality level | WikiText | Chat |
|---|---|---|
| 2.7 bpw | -0.03 (-0.08 to +0.03): unsloth UD and NariQ tie | +0.14: NariQ ahead of unsloth UD |
| 3.8 bpw | -0.36 (-0.45 to -0.29): unsloth UD ahead of ik `KT` | +0.53 (+0.46 to +0.60): NariQ ahead of GSQ-RCO |

Positive means the best trellis file needs fewer bits. At 3.8 bits the answer flips with the text: on WikiText the
best non-trellis file leads by a third of a bit, on chat the best trellis file leads by half a bit. Counting layers
only, the best trellis file (EXL3 SCP) leads on all four, by 0.14 to 0.71, but that count flatters EXL3, as above.

Why the flip? Almost every format scores better on chat than on WikiText, but some much more than others: chat KL is
about 0.35 to 0.55 of WikiText KL for NariQ and SCP, and 0.7 to 1.0 for bartowski. NariQ's model card says it was
calibrated on coding-agent traces, text much like this chat text, and turboderp's SC and SCP files are
self-calibrated, on the model's own output. Calibration may not be the whole story, though: ik's `KT` and `KS` files
share the same importance data, and `KT` still gains more on chat than `KS` does, from the trellis code or from the
recipe differences described below.

## Isolating the trellis, as far as one toolkit allows

To see what the trellis code itself does, I need two formats that differ only in the quantizer. The closest I have is
ik_llama.cpp: its `IQn_KT` types are trellis codes inspired by QTIP, its `IQn_KS` types are not, and I made both from
the same model with the same tools and importance data, and ran them in the same engine.

They are not a clean pair. ik's recipes for the two also differ in the embedding table's type and in a few other
tensors. The 2-bit trellis recipe gives the attention projections of the linear-attention layers a 3-bit
non-trellis type, which makes up most of the 0.3 GiB the `IQ2_KT` file has over `IQ2_KS`. And the trellis files
were made on a different machine. So part of what follows is bit allocation, not the trellis.

[Figure 2: fig2_kt_vs_ks.png. ik_llama.cpp's KT files against its KS files.]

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
non-trellis types are a different baseline from QuIP#, so this is not a replication. It is what a trellis code buys inside one current
toolkit.

## Two things I can't explain

**The text-dependent ranking.** Calibration data may explain part of it, as above, but probably not all of the `KT`/`KS` difference. I
don't know what about the model's own reasoning text favours some quantizers.

**The mixture-of-experts check points the other way.** I also measured Qwen3.6-35B-A3B, but only two EXL3 files (by
UnstableLlama, not turboderp) and one bartowski file, in an earlier round. There, EXL3 was comfortably ahead: KL
0.092 at the size where bartowski's `IQ2_XS` has 0.167. On the dense model, plain EXL3 and bartowski roughly tie. One
file of each is too little to say whether mixture-of-experts models favour trellis.

## What this does and doesn't show

- **One dense model.** Quantization results vary between models; this is Qwen3.8-27B.
- **KL, not tasks.** KL measures closeness to the full model. In my last post, KL ranked files in the wrong order
  for coding. A format that wins here can still lose on a benchmark.
- **Two texts that disagree.** Neither is "the" answer; which one matters depends on what you use the model for.
- **Up to about 4.7 bits.** I measured nothing above that.
- **Files as their authors ship them,** except the ik and low-bit MLX files I made. Other recipes of the same formats
  could do better or worse. ik_llama.cpp also has newer trellis types (`TQ2_T` and others) that I did not test.
- **Not a verdict on QTIP.** The paper compared against the research methods of 2024, on Llama models, counting only
  the layers. Under that count, EXL3's trellis layers do hold their own here.

## The short version

- **The paper's gain is about 0.25 to 0.4 bits per weight at 2 bits and 0.4 to 0.6 at 3** when measured as bits
  saved, so not concentrated at 2 bits; in perplexity it is largest at 2 bits.
- **A trellis code helps a little inside one toolkit:** 0.03 to 0.17 bits per weight at 2.6 to 3.4 bits, less or
  none at 4.3. The pair is not perfectly matched.
- **EXL3's trellis-coded layers roughly tie the best GGUF files,** from about 0.1 behind to 0.2 ahead depending on
  how the embedding table is counted.
- **EXL3 files as published need about 0.5 bits per weight more** than the best GGUF files, at both 2.7 and 3.8 bits,
  mostly because of a 16-bit embedding table that exllamav3 could quantize.
- **Which format looks best depends on the text.** On WikiText a non-trellis format leads; on the model's own chat
  text a trellis format does.
- **MLX's standard quants fall off sharply below 4 bits** on this model.

Everything is public: the file list with exact versions, the scripts, the raw measurements, the analysis and the two
reviews of this post, in the
[trellis-fit repository](https://github.com/EnriqueGalindo/trellis-fit/tree/study/engine-choice/study).
