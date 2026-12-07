<!--
Notes for Enrique, delete before publishing:
1. Paper quotes and numbers are from arXiv 2406.11235v4 (NeurIPS 2024): abstract, Figure 1 caption, section 4.2,
   Table 5 (Llama 2, Wikitext2, ctx 4096), section 4.2's note on Table 9, and the conclusion.
2. Every number here is from study/results/test_a_quality.md, test_a_sensitivity.md and test_a_trellis_family.md.
3. Figures: study/blog/fig1_quality_vs_size.png and fig2_kt_vs_ks.png (SVGs alongside; make_figures.py rebuilds them).
4. The "data" link at the end needs the public URL of the repo or results.
-->

# Is trellis quantization best at 2 to 3 bits?

QTIP, from Cornell, quantizes a model's weights with a trellis code instead of rounding each weight or looking it up
in a small codebook. It is the idea behind EXL3, the format turboderp's exllamav3 uses, and the format of the 2-bit
models in my last post. The paper shows trellis coding beating the
best methods of its day at 2, 3 and 4 bits per weight, with by far the largest gains at the low end. The usual
summary is that trellis matters most at 2 to 3 bits.

I wanted to know whether that holds on a current model, against the quantized files people actually download. So I
measured 36 files of one model in ten formats and plotted quality against size.

My claim is narrow. On Qwen3.8-27B, the trellis code does give a small edge at 2 to 3 bits, and the edge shrinks by 4
bits. But that edge is smaller than two other choices: how many bits the embedding table gets, and how the bits are
spread across the model. EXL3 as published loses about 0.6 bits per weight to the best GGUF files at both 2.7 and 3.8
bits, almost all of it because it leaves the embedding table at 16 bits.

One caveat belongs at the top. This is one model, a dense 27B, and quality here means how closely a quantized model's
next-word probabilities follow the full model's. I ran no task benchmarks for this post.

## A few terms first

- **Quantization.** Storing a model's weights in fewer bits than the 16 they are trained in. Fewer bits means a
  smaller file and a damaged model; the question is always how damaged.
- **Bits per weight (bpw).** Here I count every byte the model uses to generate text, embedding table and output
  layer included, divided by the 25.6 billion weights in its layers. Format names count only the layers, so the
  numbers differ: turboderp's "2.00 bpw" EXL3 file is 3.01 bpw on this scale.
- **Trellis.** A way of coding a long run of weights as a path through a fixed state machine. Each weight's value
  depends on the bits before it, which lets a few bits per weight describe the whole run more accurately than coding
  each weight, or each group of eight, on its own. That is QTIP's core idea.
- **KL divergence.** How far a quantized model's next-word probabilities drift from the full model's. Zero means
  identical. Lower is better.
- **GGUF.** The file format of llama.cpp and its forks. It holds many quantization types, from simple rounding to
  codebooks and, in ik_llama.cpp, trellis types of its own.

## What the paper claims

QTIP's abstract puts it this way: vector quantization, the previous best approach, "requires a codebook with size
exponential in the dimension", which limits it to coding about eight weights at once. A trellis "separates the
codebook size from the bitrate and effective dimension", allowing "ultra-high-dimensional quantization", and the
paper's codes "achieve state-of-the-art results in both quantization quality and inference speed".

The comparison is against QuIP# and AQLM, the best vector quantizers of 2024, mostly on Llama 2. The conclusion
says QTIP "improves quantization quality at all tested bitrates". The gains are largest at 2 bits. On Llama 2 70B,
measured as perplexity above the full model's 3.12:

| Bits | QuIP# | QTIP |
|---|---|---|
| 2 | +0.79 | +0.58 |
| 3 | +0.24 | +0.14 |
| 4 | +0.06 | +0.04 |

The paper's headline is the 2-bit row: its Figure 1 says that "with QTIP, 2 bit models scale better than
theoretically optimal 4 bit models." At 3 and 4 bits, it says, QTIP "roughly halves the perplexity gap", but by then
the gap is small for every method.

Two details matter later. First, the paper's bit rates count only the layers, not the embedding table, and it notes
itself that for small Llama 3 models "the embedding layers are very large relative to the decoder layers", so that
"quantizing the decoder layers to fewer than 4 bits does not make a significant difference on the final model size."
Second, it does not compare against GGUF files, which is what most people running models on their own machines use.
That gap is what I tested.

## What I measured

**The model.** Qwen3.8-27B, a dense model: every token passes through every weight. Its embedding table alone is
2.37 GiB at 16 bits.

**The files.** 36 quantized files. Most are published on Hugging Face. I made the ik_llama.cpp files with its own
tools from bartowski's published importance data, and the MLX files below 4 bits and the DWQ files with mlx-lm.

| Format | Trellis? | Files | Engine |
|---|---|---|---|
| EXL3, turboderp | yes | 3 | MLXL3 on Mac |
| EXL3, turboderp "SC" (self-calibrated) | yes | 4 | MLXL3 on Mac |
| ik_llama.cpp `IQn_KT` | yes | 3 | ik_llama.cpp |
| NariQ GGUF | yes | 3 | NariQ's llama.cpp fork |
| bartowski i-quants | no | 4 | llama.cpp |
| unsloth Dynamic (UD) | no | 5 | llama.cpp |
| GSQ-RCO | no | 3 | llama.cpp |
| ik_llama.cpp `IQn_KS` | no | 3 | ik_llama.cpp |
| MLX | no | 4 | mlx-lm |
| MLX DWQ | no | 4 | mlx-lm |

Plus an 8-bit file per engine as a control, and the 6-bit EXL3 file for the EXL3 engine.

**Two texts.** WikiText-2, 16 windows of 2,048 tokens, the standard test. And chat: the full model's own sampled
replies to 40 prompts covering code, reasoning, writing, tool use and other languages, 12 windows, because a model mostly reads and writes conversation, not encyclopedia.

**The reference.** The full bf16 model's probabilities on both texts, computed once.

**Checks.**
- Every engine's 8-bit control stayed under KL 0.01, so no engine adds error of its own.
- The same file measured on two Macs agreed to 0.0001.
- One EXL3 file measured in MLXL3 on a Mac and in turboderp's own exllamav3 on an NVIDIA GPU: KL 0.0689 against
  0.0695. The EXL3 numbers below are the format's, not the engine's.

**How I compare.** Pick a quality level, such as the KL of bartowski's `IQ3_XXS` file. For each format, find how many
bits per weight it needs to reach that KL, reading between its files. The difference is the gap, in bits per weight.
The intervals come from resampling the text windows 2,000 times.

## The result

[Figure 1: fig1_quality_vs_size.png. Quality against size for every format, WikiText on the left, chat on the right.
Solid lines are trellis formats.]

Lower and further left is better. Three things stand out.

**The best lines are a mix of trellis and not.** On WikiText, unsloth's UD files (dashed purple) are the lowest line
almost everywhere. On chat, NariQ (solid green) is. ik_llama.cpp's trellis `KT` files sit close behind both.

**EXL3 sits in the middle.** turboderp's SC curve (solid blue) is better than his plain EXL3 files and roughly level
with bartowski's i-quants, but behind the best GGUF formats at every size.

**MLX falls off a cliff below 4 bits.** KL 0.063 at 4 bits, 0.204 at 3 bits and 1.46 at 2 bits on WikiText. The
DWQ versions are better (0.178 at 3 bits) but follow the same shape.

### EXL3 against the best of the rest

| Quality level | Text | Bits per weight EXL3 needs, minus the best other format's | 90% interval | Best other format |
|---|---|---|---|---|
| bartowski `IQ2_XXS` (2.69 bpw) | WikiText | 0.57 more | 0.52 to 0.64 | unsloth UD |
| | chat | 0.61 more | 0.59 to 0.63 | NariQ |
| bartowski `IQ3_XXS` (3.77 bpw) | WikiText | 0.57 more | 0.50 to 0.63 | unsloth UD |
| | chat | 0.72 more | 0.65 to 0.81 | NariQ |

On a 27B model, 0.57 bits per weight is about 1.7 GiB. And the gap is the same at 2.7 and at 3.8 bits: EXL3 does not
pull ahead as the bit rate falls.

At the 2.7-bit level, unsloth's smallest file and NariQ's smallest file are already better than the level, so I count
them at their smallest size. Leaving them out does not change the answer: ik's `KS` files and bartowski's need fewer
bits than EXL3 there too.

### Where EXL3's bits go

EXL3 stores the embedding table, the lookup that turns each token into its first vector, at 16 bits: 2.37 GiB of an
8.98 GiB file. GGUF files store it in about 0.67 GiB.

In my last post I stored that table in 8 bits and measured no loss. Doing the same here moves EXL3's line left by
1.19 GiB at the same KL:

| EXL3 embedding table | 2.7 bpw, WikiText | 2.7 bpw, chat | 3.8 bpw, WikiText | 3.8 bpw, chat |
|---|---|---|---|---|
| 16-bit, as published | -0.57 | -0.61 | -0.57 | -0.72 |
| 8-bit, measured | -0.18 | -0.21 | -0.18 | -0.33 |
| as small as GGUF's (estimate) | -0.00 | -0.04 | -0.00 | -0.15 |

Gap in bits per weight; negative means EXL3 needs more. The last row is a calculation, not a file: it assumes an
embedding table the size of the GGUF one costs nothing in KL, which held at 8 bits but I have not tested lower.

So EXL3's trellis-coded layers roughly tie the best GGUF formats. They do not beat them, at 2.7 bits or at 3.8.

## Isolating the trellis

The comparison above mixes many things at once: different authors, calibration data, bit allocation and embedding
handling. To see what the trellis code itself does, I need two formats that differ only in the quantizer.

ik_llama.cpp has that. Its `IQn_KT` types are trellis codes inspired by QTIP; its `IQn_KS` types are not. I made both
from the same model with the same tools, the same importance data and the same embedding and output types, and ran
them in the same engine.

[Figure 2: fig2_kt_vs_ks.png. ik_llama.cpp's trellis KT files against its non-trellis KS files.]

Bits per weight the trellis file saves against the non-trellis line at the same KL. Positive means trellis needs
fewer bits; 90% intervals in brackets.

| Trellis file | WikiText | Chat |
|---|---|---|
| `IQ2_KT` (2.60 bpw) | +0.03 (+0.01 to +0.06) | +0.17 (+0.10 to +0.23) |
| `IQ3_KT` (3.43 bpw) | +0.03 (-0.01 to +0.08) | +0.16 (+0.13 to +0.20) |
| `IQ4_KT` (4.34 bpw) | -0.06 (-0.18 to +0.06) | +0.05 (+0.00 to +0.10) |

The non-trellis line has only three files, so these come from reading between points far
apart; the direction is more reliable than the exact size.

This is the paper's pattern, in miniature: with everything else equal, trellis is a little better at 2 and 3 bits,
and the advantage fades by 4. On chat text, 0.16 bits per weight is about half a gigabyte on this model.

It fades faster than in the paper, though. There, QTIP still "roughly halves" QuIP#'s small gap at 4 bits. Here, at
4.3 bits, the trellis file is no better than its neighbour on WikiText. ik's non-trellis types are a stronger
baseline at 4 bits than QuIP# was, or this model behaves differently, or both.

## Putting the two together

Trellis does what QTIP says, and the advantage is largest at low bit rates. What surprised me is how small it is next
to the other decisions a quantizer makes:

| Choice | Effect on this model, in bits per weight |
|---|---|
| Trellis instead of non-trellis, same toolkit, 2 to 3 bits | 0.03 to 0.17 |
| 16-bit instead of 8-bit embedding table | about 0.40 |
| Best bit allocation (unsloth UD) against the best trellis file, 3.8 bpw, WikiText | 0.36 |

A trellis quantizer with a careless embedding table loses to a simpler quantizer with a careful one. The formats
that do best here, unsloth's UD and NariQ, are the ones that spend their bits most carefully across the model.

## Two things I can't explain

**NariQ is much better on chat than on WikiText.** Almost every format scores better on chat, but NariQ most of all:
its 2.5-bit file has KL 0.21 on WikiText and 0.077 on chat, about a third. For the other formats chat KL is between
half and all of the WikiText KL. One untested guess is that NariQ's calibration
data looks more like chat than like Wikipedia. Which text matters more depends on what you use the model for.

**The mixture-of-experts check points the other way.** I also measured Qwen3.6-35B-A3B, but only two EXL3 files and
one bartowski file. There, EXL3 was comfortably ahead: KL 0.092 at the size where bartowski's `IQ2_XS` has 0.167. On
the dense model the same two formats roughly tie. One GGUF file is too little to say whether mixture-of-experts models
favour trellis.

## What this does and doesn't show

- **One dense model.** Quantization results vary between models; this is Qwen3.8-27B.
- **KL, not tasks.** KL measures closeness to the full model. In my last post, KL ranked files in the wrong order
  for coding. A format that wins here can still lose on a benchmark.
- **Up to about 4.6 bits.** I measured nothing above that, so this says nothing about 5 or 6 bits.
- **Files as published.** Every format was measured the way its authors ship it. Another quantizer of the same format
  could do better or worse.
- **Not a verdict on QTIP.** The paper compared against the research methods of 2024, mostly on Llama 2, and its
  bit rates leave out the embedding table, as EXL3's names do. GGUF has since borrowed trellis codes of its own,
  which are among the best files here.

## The short version

- **Trellis helps a little at 2 to 3 bits.** With everything else equal, 0.03 to 0.17 bits per weight, fading by 4.
- **EXL3 as published needs about 0.6 bits per weight more** than the best GGUF files at both 2.7 and 3.8 bits on
  this model.
- **The embedding table explains most of that.** Stored in 8 bits, it closes half to two-thirds of the gap.
- **How bits are spent matters more than how they are coded.** The best results come from careful allocation
  (unsloth UD) or careful calibration (NariQ), trellis or not.
- **MLX's standard quants are unusable below 4 bits on this model.**

Everything is public: the file list with exact versions, the scripts, the raw measurements and the analysis.
[link]
