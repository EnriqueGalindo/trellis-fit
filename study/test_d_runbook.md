# Test D runbook: ownership tasks on the Air

Every command goes through `study/ownership.py run`, and every step that is not a single command (code written by
hand, a refusal, a dead end) goes through `study/ownership.py note`. At the end, `python3 study/ownership.py summary`
prints the table for the results file. A task counts as done only if it was done on the Mac, with no other machine.

Conventions, as in the rest of the repository: models under `../models`, engines under `../tools`.

```sh
cd trellis-fit
export M=../models T=../tools
L="python3 study/ownership.py"
```

Record engine versions before starting:

```sh
git -C $T/llama.cpp log -1 --format='%h %cs'; git -C $T/ik_llama.cpp log -1 --format='%h %cs'
python3 -c "import mlx.core as mx, mlx_lm; print(mx.__version__, mlx_lm.__version__)"
$MLXL3_BIN runtime-info
```

Disk: D1 needs about 130 GB free (54 GB source, 54 GB bf16 GGUF, outputs). Delete the bf16 GGUF after D1.

## Sources

| Task | Model | Files |
|---|---|---|
| D1 | Qwen3.8-27B, original weights | `Qwen/Qwen3.8-27B` (bf16, 54 GB) |
| D2 | Qwen3.8-27B, published quants | EXL3 `turboderp/Qwen3.8-27B-exl3` branch `2.00bpw`; GGUF `unsloth/Qwen3.8-27B-GGUF` (smallest 2-bit file); MLX `mlx-community/Qwen3.8-27B-4bit` |
| D3 | Ornith-1.5-9B (`qwen3_5`, embeddings not tied) | original `ornith-ai/Ornith-1.5-9B`; EXL3 `oxfrug/Ornith-1.5-9B-exl3`; MLX `ornith-ai/Ornith-1.5-9B-MLX-4bit` |

```sh
hf download Qwen/Qwen3.8-27B --local-dir $M/Qwen3.8-27B
hf download ornith-ai/Ornith-1.5-9B --local-dir $M/Ornith-1.5-9B
hf download oxfrug/Ornith-1.5-9B-exl3 --local-dir $M/Ornith-1.5-9B-exl3
hf download ornith-ai/Ornith-1.5-9B-MLX-4bit --local-dir $M/Ornith-1.5-9B-MLX-4bit
hf download mlx-community/Qwen3.8-27B-4bit --local-dir $M/Qwen3.8-27B-mlx-4bit
hf download unsloth/Qwen3.8-27B-GGUF --include '*IQ2_XXS*' --local-dir $M/gguf/Qwen3.8-27B
# the 2.00bpw EXL3 is already in $M from Stage 3 (section 20)
```

## D1. Quantize Qwen3.8-27B to about 4 bits, on the Mac

```sh
# MLX
$L run --stack mlx --task D1 --out-path $M/d1/mlx-q4 -- \
  mlx_lm.convert --hf-path $M/Qwen3.8-27B --mlx-path $M/d1/mlx-q4 -q --q-bits 4 --q-group-size 64

# llama.cpp: convert, then quantize (no imatrix: the bf16 model does not fit 32 GB to compute one)
$L run --stack llama.cpp --task D1 --out-path $M/d1/27b-bf16.gguf -- \
  python3 $T/llama.cpp/convert_hf_to_gguf.py $M/Qwen3.8-27B --outtype bf16 --outfile $M/d1/27b-bf16.gguf
$L run --stack llama.cpp --task D1 --out-path $M/d1/27b-Q4_K_M.gguf -- \
  $T/llama.cpp/build/bin/llama-quantize $M/d1/27b-bf16.gguf $M/d1/27b-Q4_K_M.gguf Q4_K_M

# ik_llama.cpp, with its own tools at the pinned commit (9513b3d4), from the original weights. Expected to fail:
# its converter has no Qwen 3.5 class, and it refuses trellis (_KT) quantization on Apple Silicon (pre-freeze
# checks). Run both, record what happens, and do not substitute another engine's converter: that is the finding.
$L run --stack ik_llama.cpp --task D1 --out-path $M/d1/27b-ik-bf16.gguf -- \
  python3 $T/ik_llama.cpp/convert_hf_to_gguf.py $M/Qwen3.8-27B --outtype bf16 --outfile $M/d1/27b-ik-bf16.gguf
$L run --stack ik_llama.cpp --task D1 --out-path $M/d1/27b-IQ4_KT.gguf -- \
  $T/ik_llama.cpp/build/bin/llama-quantize $M/gguf/bartowski-Qwen3.8-27B/Qwen3.8-27B-bf16/Qwen3.8-27B-bf16-00001-of-00002.gguf \
  $M/d1/27b-IQ4_KT.gguf IQ4_KT
# For the record only (not D1 done): the route that works on the Mac, published bf16 GGUF -> ik's quantizer, _KS.
$L note --stack ik_llama.cpp --task D1 --result failed --text "own converter cannot read Qwen 3.5 at 9513b3d4; \
_KT refused on Apple Silicon; a _KS quant can be made from bartowski's published bf16 GGUF (another tool's converter)"
```

MLXL3: open Quantization Studio in the app, point it at `$M/Qwen3.8-27B`, ask for 4 bpw, and record what it says.
Its source (`scripts/quantization_studio.py`) lists conversion for `lfm2`, `lfm2_moe` and `bailing_hybrid` only, so
a refusal is expected:

```sh
$L note --stack mlxl3 --task D1 --result not-possible --text "Quantization Studio: <its exact message>"
```

EXL3 has a second route on the Mac: the PonyExl3 converter used in Stage 1 (`ponyexl3-convert`, vendored in
MLXL3's desktop app). Try it on the same source and record the result under `mlxl3` with a note saying which
converter ran (review R2 M8). Stage 1 found its one-command path worse than turboderp's quants, so if it runs, put
its output into test A as an extra row rather than replacing the published EXL3 rows.

### D1b. Quantize a model larger than the Mac's memory

On the 256 GB Studio the models worth quantizing yourself will not fit in memory as bf16. On the Air, the same
question at small scale: quantize Qwen3.6-35B-A3B (bf16, about 67 GB) on the 32 GB Air with each stack's own tool
(`mlx_lm.convert`, `convert_hf_to_gguf.py` plus `llama-quantize`, MLXL3's Quantization Studio or PonyExl3). Record
with `--task D1b`. Stop a run that pushes more than 20 GB into swap and record it as
failed.

If any stack fails, record the error with a note, and try at most one fix. Record the fix as its own note with the
lines and minutes it took.

## D2. Store the embedding table of a published quant in 8 bits

The goal is the same for every format: the embedding table at 8 bits, every other tensor byte for byte as published.

```sh
# EXL3: the existing script
$L run --stack mlxl3 --task D2 --out-path $M/d2/exl3-2.00-q8emb -- \
  python3 eval/embed_q8.py $M/Qwen3.8-27B-exl3-2.00bpw $M/d2/exl3-2.00-q8emb
```

Then the new engine must load it: MLXL3 needed a fork for this (the 8-bit embedding loader). Record the lines of
that fork change with a note.

GGUF: try the tool first. `llama-quantize` with `COPY` copies tensors as they are; check whether
`--token-embedding-type` still applies with it:

```sh
$L run --stack llama.cpp --task D2 --out-path $M/d2/iq2xxs-q8emb.gguf -- \
  $T/llama.cpp/build/bin/llama-quantize --allow-requantize --token-embedding-type q8_0 \
  $M/gguf/Qwen3.8-27B/<file>.gguf $M/d2/iq2xxs-q8emb.gguf COPY
python3 $T/llama.cpp/gguf-py/gguf/scripts/gguf_dump.py $M/d2/iq2xxs-q8emb.gguf | grep -E 'token_embd|blk.0.ffn_down'
```

If `token_embd` is not `Q8_0`, or any other tensor changed type, the tool route failed: write a `gguf-py` script
instead, and record its lines and minutes with a note. If the file already stores embeddings at 8 bits or more,
record that and count the task as done with 0 lines.

MLX: no command does this. Write a script that loads the model with `mlx_lm.load`, dequantizes the embedding,
quantizes it again at 8 bits with `mx.quantize`, and records the per-layer bits in `config.json` under
`quantization`. Check it loads and answers with `mlx_lm.generate`. Record lines and minutes with a note.

## D3. Load a checkpoint whose config is laid out like Qwen3.5-122B-A10B

```sh
python3 study/d3_config_variant.py $M/Ornith-1.5-9B          $M/d3/Ornith-1.5-9B-122Bcfg
python3 study/d3_config_variant.py $M/Ornith-1.5-9B-exl3     $M/d3/Ornith-1.5-9B-exl3-122Bcfg
python3 study/d3_config_variant.py $M/Ornith-1.5-9B-MLX-4bit $M/d3/Ornith-1.5-9B-MLX-4bit-122Bcfg

$L run --stack mlx --task D3 -- mlx_lm.generate --model $M/d3/Ornith-1.5-9B-MLX-4bit-122Bcfg \
  --prompt "The capital of France is" --max-tokens 8
$L run --stack llama.cpp --task D3 -- python3 $T/llama.cpp/convert_hf_to_gguf.py \
  $M/d3/Ornith-1.5-9B-122Bcfg --outtype q8_0 --outfile $M/d3/ornith-122Bcfg-q8.gguf
$L run --stack ik_llama.cpp --task D3 -- python3 $T/ik_llama.cpp/convert_hf_to_gguf.py \
  $M/d3/Ornith-1.5-9B-122Bcfg --outtype q8_0 --outfile $M/d3/ornith-122Bcfg-ik-q8.gguf
$L run --stack mlxl3 --task D3 -- $MLXL3_BIN run $M/d3/Ornith-1.5-9B-exl3-122Bcfg \
  --prompt "The capital of France is" --max-tokens 8
```

First check that each engine loads the unmodified checkpoint; if it does not, D3 is not meaningful for that engine
and the note says so. A stack that loads the variant with no change is done with 0 lines. A stack that does not:
patch the engine (MLXL3's config struct is in `native/src/qwen35.rs`), rebuild, and run the same command again.
Record the build with `$L run` (so its time is counted) and the patch with a note giving lines and files.

## D4. Port an architecture to MLXL3, time-boxed at 16 hours

> **Not run** (deviations log, 2026-12-09): after test A, condition 1 fails, so D4 can no longer change the outcome. Kept here for the record.

The case, by a fixed rule: the most-liked architecture in test C's list that MLXL3 lacks, has a model of at least
100B parameters, and has a published EXL3 quant that fits the Air. Only `hy_v3` qualifies (Hy3, 299B; Hy-Memory-30B-A3B,
EXL3 4.08 bpw). It is a comparatively easy architecture (exllamav3 needs 226 lines for it against 576 for Qwen 3.5),
so D4 is lenient toward MLXL3; condition 2 compensates by turning the hours into a yearly rate against a budget.
MLXL3 `4b095ea8` does not support it; mlx-lm has it only in pull request 1211.

- Start a timer. Work in a branch of the MLXL3 fork. Count only hands-on hours (a coding assistant may help, as it
  would in real work).
- Done means: the EXL3 quant of Hy-Memory-30B-A3B loads, answers "The capital of France is" correctly, and its
  mean KL against exllamav3 on the same file is at most 0.01 over 4 WikiText windows (the reference is made on the
  cross-check machine; `study/crosscheck_runbook.md`, section 5b).
- Stop at 16 hours whether done or not.
- Record: `$L note --stack mlxl3 --task D4 --result done|failed --minutes M --lines N --files ... --text "..."`.
- For comparison, record the size of mlx-lm PR 1211 (files and lines changed) with a note under `--stack mlx`.

## Writing it up

```sh
python3 study/ownership.py summary > study/results/test_d_ownership.md
```

Then add, under the table, one paragraph per stack on what was hard.
