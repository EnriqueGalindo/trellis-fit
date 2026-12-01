# Pre-freeze checks, second pass

Run 2026-11-30 on the 128 GB M5 Max, same tools and environment as the first pass
(`prefreeze_engines.md`), at branch commit `e6bd54a`. The protocol is **not** frozen. No KL was computed and tests A,
B, D, E1 and F were not run. No study script was changed.

## Summary

| # | Check | Result |
|---|---|---|
| 1 | `run_a.py chat`: a chat text long enough for 12 windows | **fail**: 22,043 tokens, 2,534 short of the 24,577 needed; the script exits 1 |
| 1 | `run_a.py ref`: the chat reference at 12 windows | **not made**: a 12-window reference cannot be cut from that text (`ValueError: test set has 22043 tokens, need 24576`) |
| 1 | Commit `eval/chat.test.raw` | **not done** in this pass: the 640-token text is in `study/results/prefreeze2_chat_640tok.raw`. Done the next day with the 800-token text (follow-up below) |
| 1 | The same script with `--max-tokens 800`, as a candidate | **pass**: 25,499 tokens, 12 windows cover 38 of 40 exchanges (`study/results/prefreeze2_chat_800tok.raw`) |
| 2 | Token check, mainline llama.cpp `779b413`, read as `llama-perplexity` reads | **pass** on WikiText and on both new chat texts |
| 2 | Token check, ik_llama.cpp `9513b3d4`, no escape processing | **pass** on WikiText and on both new chat texts |
| 3 | ik_llama.cpp `9513b3d4` builds with Metal in its own directory | **pass** |
| 3 | ik on Metal: the anchor | **pass**: "Paris", 66 of 66 layers |
| 3 | ik on Metal: `IQ3_KS` of Qwen3.8-27B made with this build's `llama-quantize` | **pass**: "Paris", 66 of 66 layers. The bf16 GGUF had to come from ik `63e7c70`'s converter (items 2 and 3 below) |
| 3 | ik on Metal: the published `IQ4_KT` | **pass**: "Paris", 65 of 65 layers |
| 3 | ik `llama-server` with the worker's ik flags (no `-fit`, `--no-mmap`) serves a chat request | **pass** |
| 4 | NariQ fork at `b12431-nariv0` builds with Metal | **pass**, with `HF_UI_VERSION=b12431` set (item 5 below) |
| 4 | `nariq-3.0` loads on Metal at `b12431-nariv0` | **fail**: abort while the graph is planned. The fork's own `test-trellis MTL0` aborts the same way |
| 4 | `nariq-3.0` loads on Metal at the head of the fork's `nariq/b12431` branch (`2644f7de`) | **pass**: "Paris", 65 of 65 layers |
| 4 | NariQ `llama-perplexity` accepts `--no-escape` | **pass** |
| 4 | NariQ `llama-server` accepts `-fit off` | **pass** (and `--load-mode none`); it rejects `--no-mmap`, which `speed_b.py` gives it |
| 4 | Token check, NariQ fork, both texts | **pass** at the tag and at the branch head |

Two things have to be decided before the freeze: the chat text's length (640-token replies cannot fill 12 windows),
and which NariQ commit to pin (the release tag does not run on this Mac's Metal; six commits later it does).

## Follow-up, 2026-12-01: the 800-token text is now the chat text

Decided by the author after the results above.

- `eval/chat.test.raw` is now the 800-token candidate, byte for byte (SHA-256
  `4580b55da073352a14e5e6ab378b605251d6a24369233d0aaa6a2af87a33e995`; 25,499 tokens; 12 windows over 38 of 40
  exchanges; 20 of 40 replies at the limit).
- `run_a.py ref` made both references. WikiText is unchanged from the first pass (16 windows, token hash
  `c206c280ac95644f`, perplexity 6.175). Chat: 12 windows, token hash `30ee9c879788281d`, bf16 perplexity 1.733,
  top-1 83.9%, the same as the provisional reference.
- Token check against the manifest's references (`prefreeze_token_check_2.json`): llama.cpp `779b413`,
  ik_llama.cpp `9513b3d4` and the NariQ fork at both commits match on WikiText (16,384 positions) and on the chat
  text (12,288 positions).
- **Still to change:** `make_chat_text.py` defaults to 640 tokens and its header says 640, and `run_a.py chat` does
  not pass `--max-tokens`, so `run_a.py chat` as committed does not reproduce this file. The file was made with
  `python3 study/make_chat_text.py <model> --max-tokens 800`. The protocol's "640 tokens per reply" needs the same
  change, with a line in the deviations log.

## 1. Chat text and reference

`python3 study/run_a.py chat ~/llm-trellis/models/Qwen3.8-27B` (absolute path), 48 minutes.

| | Revised script as committed (640 tokens) | Candidate (`--max-tokens 800`) | First pass (greedy, 1,024) |
|---|---|---|---|
| Tokens | **22,043** | 25,499 | 28,876 |
| Needed for 12 windows | 24,577 | 24,577 | (8 windows then) |
| Script exit | 1, "fewer tokens than 12 windows of 2,048; raise --max-tokens" | 0 | 0 |
| Full windows that fit | 10 | 12 | 8 scored |
| Exchanges the scored windows cover fully | 37 of 40 with 10 windows | **38 of 40** with 12 windows (the script's own count) | 22 of 40 |
| Replies that hit the limit | **24 of 40** hit 640 | 20 of 40 hit 800 | 18 of 40 hit 1,024 |
| Replies with no `Answer:` | 15 | 14 | 12 |
| `Reasoning:` marker | on all 40 | on all 40 | on none |
| bf16 perplexity on the text | **1.824** (10 windows) | 1.733 (12 windows) | 1.464 |
| bf16 top-1 on the text | **82.4%** (10 windows) | 83.9% (12 windows) | 91.2% |
| SHA-256 | `e4857963c6de…b3cec36a` | `4580b55da073…7a33e995` | `331b06b3e8ee…96eb5e50` |

- The 640-token text fails by arithmetic: 40 replies of at most 640 tokens, of which 16 end sooner, plus the
  prompts and markers, come to about 22,000 tokens. Twelve windows need 24,577.
- The perplexity and top-1 figures for the two new texts come from provisional references made with
  `run_eval.py --save-ref` under their own names (`prefreeze2-chat-640tok-10win`, `prefreeze2-chat-800tok-12win`),
  because the manifest's 12 windows cannot be cut from the 640-token text. They are the bf16 model scored on its
  own text, not a KL. Raw values: `results/raw/Qwen3.8-27B__mlx-prefreeze2.json`.
- The study's reference `eval/refs/qwen38-27b-bf16-chat` was **not** remade. On this Mac it is still the first
  pass's (greedy text, 8 windows) and must be remade once the text is settled.
- Sampling is reproducible. The 800-token run repeats the 640-token run token for token up to each reply's limit:
  the 16 replies that ended before 640 tokens are identical in both files, and the other 24 continue the same text.
  So raising the limit only extends replies; it does not reshuffle the text.
- The sampled text is less predictable than the greedy one, as intended: top-1 falls from 91% to 82-84%.

## 2. Token check

`study/results/prefreeze_token_check_2.py`, an updated copy of the first pass's script: several engines, each with
its own `llama-tokenize`, GGUF and flags; and a chat text and reference other than the manifest's can be named.
Ids are compared over positions 1,024 to 2,047 of every window. Outputs: `prefreeze_token_check_2_640tok.json` and
`prefreeze_token_check_2_800tok.json`.

| Engine | GGUF | Flags | WikiText (16 windows) | Chat, 640 tokens (10 windows) | Chat, 800 tokens (12 windows) |
|---|---|---|---|---|---|
| llama.cpp `779b413` | anchor `IQ3_XXS` | `--no-parse-special --no-escape` | match | match | match |
| ik_llama.cpp `9513b3d4` | anchor `IQ3_XXS` | `--no-parse-special` | match | match | match |
| NariQ `b12431-nariv0` (`9d5c990a`) | `nariq-3.0` | `--no-parse-special --no-escape` | match | match | match |
| NariQ `nariq/b12431` head (`2644f7de`) | `nariq-3.0` | `--no-parse-special --no-escape` | match | match | match |

Every cell compares all scored positions: 16,384 on WikiText, 10,240 and 12,288 on the chat texts.

- ik's `llama-tokenize` has its own argument parser. It never processes escape sequences and has no `--no-escape`
  flag, so "ik with `--no-escape`" is its plain reading. `--no-escape` applies to ik's `llama-perplexity`, which
  accepts it (checked by starting it with a model path that does not exist: it fails at opening the file, not at
  the argument). The same check passes for mainline and for the NariQ fork.
- Control: with escapes processed (mainline `llama-tokenize` without `--no-escape`) the 640-token chat text differs
  from the reference from window 0, position 1,473 (a newline, id 198, where the reference has the two characters
  `\n`, id 1639). The new texts still contain backslash sequences, so `--no-escape` stays necessary.

## 3. ik_llama.cpp at `9513b3d4`

Worktree `../tools/ik_llama.cpp-9513b3d4`, commit `9513b3d44f480fd83fe26fa55eaad77f582019ba`, CMake Release with
`-DGGML_METAL=ON -DLLAMA_CURL=OFF`, full build. Reports "version: 5238 (9513b3d4)".
`IK_LLAMA_DIR=~/llm-trellis/tools/ik_llama.cpp-9513b3d4/build/bin`.

`llama-cli -ngl 99 --temp 0`, prompt "The capital of France is":

| File | Layers on Metal | Answer |
|---|---|---|
| Anchor, `Qwen3.8-27B-IQ3_XXS.gguf` | 66 of 66 | " Paris. The capital of Germany is Berlin. The capital of Italy is Rome. …" |
| `IQ3_KS` of Qwen3.8-27B, made here (10.52 GiB; 488 `iq3_ks`, 17 `iq4_ks`, 1 `q5_K` tensors; no imatrix; 292 s) | 66 of 66 | the same |
| Published `IQ4_KT` mix (cHunter789; 256 `iq4_kt` tensors) | 65 of 65 | the same |

`llama-server`, anchor, one chat request ("What is the capital of France? Answer with just the city name."):

| Flags | Result |
|---|---|
| the worker's ik flags: `-c 2048 -ngl 999 -np 1 -b 2048 -ub 2048 --no-mmap` | **serves**, 66 of 66 layers, answers "Paris". The thinking block is left inside `content` |
| the same plus `--jinja` | serves; `content` is "Paris" and the thinking is in `reasoning_content`, as in mainline |
| `speed_b.py`'s ik flags: `--no-mmap -fa -ctk f16 -ctv f16 -b 2048 -ub 512` | **does not start**: "error: invalid parameter for argument: -fa" |
| the same with `-fa on` | serves, answers "Paris" |

For comparison, mainline `779b413` with the worker's flags (`-fit off`, `--load-mode none`) serves, with `content`
"Paris" and the thinking in `reasoning_content`.

## 4. NariQ fork

`github.com/nari-labs/nari-llama.cpp`, tag `b12431-nariv0` = commit `9d5c990a28410e8d8e7228da2d5727c6a653dca3`
(2026-11-19), built as its `nariq/README-metal.md` says: `-DGGML_METAL=ON -DGGML_CUDA=OFF -DLLAMA_BUILD_TESTS=ON`,
in `../tools/nari-llama.cpp`. `nariq-3.0` is `nari-labs/Qwen3.8-27B-NariQ-GGUF`,
`Qwen3.8-27B-NariQ-3.0bpw.gguf`, commit `f886dfa7581169661d218f22fc83a186b78e385a`, 9.43 GiB.

| Check | At the tag `b12431-nariv0` (`9d5c990a`) | At the head of `nariq/b12431` (`2644f7de`, 2026-11-25) |
|---|---|---|
| Builds with Metal | yes | yes |
| The fork's own `test-trellis MTL0` | **aborts** | passes ("TRL1-6: … passed") |
| The fork's CPU trellis test | passes | not run |
| `nariq-3.0` on Metal, "The capital of France is" | **aborts** before generating | **" Paris. The capital of Germany is Berlin. …"**, 65 of 65 layers |
| `nariq-3.0` on CPU (`-ngl 0`), server | serves, "Paris" | not run |
| `llama-server` with the worker's flags (`-fit off`) | accepted; aborts on Metal like the load | **serves**, "Paris" |
| the same plus `--load-mode none` | not run | serves, "Paris" |
| `speed_b.py`'s NariQ flags (`--no-mmap …`) | not run | **does not start**: "error: invalid argument: --no-mmap" |
| `llama-perplexity --no-escape` | accepted | same source; not run separately |
| Token check, both texts | match | match |

The abort at the tag, in the model load, in the server and in the fork's own test:

```
ggml-backend.cpp:1358: pre-allocated tensor (blk.0.attn_qkv.weight) in a buffer (MTL0) that cannot run the operation (NONE)
```

It happens with every Metal switch the fork has (`GGML_METAL_TENSOR_DISABLE`, `…_SHARED_BUFFERS_DISABLE`,
`…_GRAPH_OPTIMIZE_DISABLE`, `…_FUSION_DISABLE`, `…_CONCURRENCY_DISABLE`, `…_NO_RESIDENCY`). The fork's Metal note
says it was tested on one machine, an M3 Pro on macOS 14.6; this is an M5 Max on macOS 26.7. The branch has six
commits after the tag, one of them "MacOS usability fixes" (`6ede8b7`, 2026-11-20). Which commit fixes it was not
bisected.

So NariQ runs on this Mac's Metal, but not at the release the model card names. `NARIQ_DIR` for a working build is
`~/llm-trellis/tools/nari-llama.cpp-branch/build/bin`; the tag's build is in `~/llm-trellis/tools/nari-llama.cpp/build/bin`.

The Metal run decoded at about 4 tokens a second, measured while the chat text was generating on the same GPU, so
it is not a speed figure. The fork's note gives 4 to 5 tokens a second on an M3 Pro.

## What needs changing

Nothing below was changed.

### Blocks the freeze

1. **The chat text cannot fill 12 windows at 640 tokens per reply.** Either raise the limit or lower the window
   count; the two are tied by the 40 prompts.
   - `--max-tokens 800` gives 25,499 tokens and 12 windows over 38 of 40 exchanges. `run_a.py chat` does not pass
     `--max-tokens` through, so `make_chat_text.py`'s default (and its header) would change from 640 to 800.
     `study/results/prefreeze2_chat_800tok.raw` is that text already made; copied to `eval/chat.test.raw` it needs
     only `run_a.py ref`.
   - Or keep 640 and set `chat_text_windows` to 10: 37 of 40 exchanges, 10,230 scored tokens instead of 12,276.
   - The margin at 800 is thin: 922 tokens over the minimum. A different mlx-lm version or seed could move it.
2. **`made/27b-bf16.gguf` cannot be made with ik's converter at the pinned commit.** `convert_hf_to_gguf.py` at
   `9513b3d4` has no Qwen 3.5 model class: "Model Qwen3_5ForConditionalGeneration is not supported". The manifest's
   `make` commands for the `gguf-ks` and `gguf-kt` rows start from that file and do not say how it is made.
3. **A bf16 GGUF from mainline llama.cpp `779b413` does not work in ik `9513b3d4` either.** Mainline's converter now
   writes a fused layout (770 tensors, `attn_qkv_gate`); ik quantizes it without complaint and then refuses to load
   the result: "tensor 'blk.0.ssm_beta.weight' not found". What worked: the converter from ik `63e7c70` (866
   tensors, the anchor's layout), then `9513b3d4`'s `llama-quantize`. The protocol or the manifest should name the
   converter and its commit.
4. **Pin NariQ to a commit that runs on this Mac.** `b12431-nariv0` aborts on Metal here; `2644f7de` works. The
   protocol's fallback (move the NariQ rows to the NVIDIA machine) is not needed if the pin moves. If the pin has
   to stay at the release tag, the fallback applies.
5. **The NariQ fork (and any shallow clone of mainline) needs `HF_UI_VERSION` set to build.** With `--depth 1` the
   build number is 1, the web-UI assets for "b1" do not exist, the build falls back to the newest assets, and the
   fork's asset check then fails the whole build. `HF_UI_VERSION=b12431` fixes it. A full clone would too.

### Test B and the task tests

6. **`speed_b.py`'s NariQ flags use `--no-mmap`, which the fork rejects.** It needs `--load-mode none`, like
   mainline. (`worker_llama.py`'s default for the fork is already `--load-mode none`.)
7. **`speed_b.py`'s ik flags use a bare `-fa`, which ik `9513b3d4` rejects.** It needs `-fa on`.
8. **ik's server leaves the thinking block inside `content` unless `--jinja` is given.** Mainline and the NariQ
   fork return it in `reasoning_content` by default. `task_gate.py` already strips an inline `</think>`, so scoring
   survives, but without `--jinja` ik renders the prompt with its built-in template, not the model's own, which is
   not "the same settings everywhere". Giving ik rows `--jinja` (through `LLAMA_EXTRA_ARGS`) would align them.

### Smaller

9. The `IQ3_KS` made here used no imatrix; the manifest's rows use `made/27b-ik.imatrix`, which does not exist yet
   and has no `make` line of its own. The file made here is a load check only and sits outside the manifest's path
   (`../models/ik_check/Qwen3.8-27B-IQ3_KS-noimatrix-ik9513b3d4.gguf`).
10. `make_chat_text.py` writes the output file before it checks the length, so a failed run still replaces
    `eval/chat.test.raw`.
11. ik binaries write a `llama.log` into the directory they are started from; started from the repository it shows
    up as an untracked file.
