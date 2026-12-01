# Pre-freeze close-out

2026-12-01 on the M5 Max. What was changed after the second pre-freeze pass (`prefreeze_checks_2.md`) to close its
open items, and how each change was checked by running it. The protocol is **not** frozen: the freeze commit is the
author's. No KL was computed and tests A, B, D, E1 and F were not run.

## What changed, and the check

| Open item | Change | Check | Result |
|---|---|---|---|
| The chat script made a text too short for 12 windows | `make_chat_text.py` defaults to 800 tokens per reply; its header and the protocol say 800 | `run_a.py chat` rerun with no flag, compared with the committed `eval/chat.test.raw` | pass: byte-identical, SHA-256 `4580b55da073…7a33e995`, 25,499 tokens, 12 windows over 38 of 40 exchanges (44 minutes) |
| A failed chat run overwrote `eval/chat.test.raw` | The length is checked before writing; a short text goes to `eval/chat.test.raw.too-short` (git-ignored) | `make_chat_text.py --max-tokens 8` to a scratch path | pass: exit 1, only the `.too-short` file is written (1,852 tokens) |
| NariQ pinned to a release that aborts on this Mac's Metal | Protocol pins `2644f7de` | second pass: its Metal test passes, `nariq-3.0` answers on Metal with 65 of 65 layers | pass |
| `made/27b-bf16.gguf` had no source that ik `9513b3d4` could use | Manifest: ik rows quantize straight from bartowski's published bf16 GGUF, at the anchor's commit `87410e7b` | ik `9513b3d4` `llama-quantize` on the split file's first shard → `IQ3_KS` → `llama-cli -ngl 99` | pass: "Paris", 66 of 66 layers |
| `made/27b-ik.imatrix` was named but never defined | Manifest: bartowski's published `Qwen3.8-27B-imatrix.gguf`, same commit, converted with ik's `convert_imatrix_gguf_to_dat.py` | conversion, then the quantization above with `--imatrix` | pass: 496 entries loaded |
| `speed_b.py` gave the NariQ fork `--no-mmap` | `--load-mode none` | the fork's server started through `task_gate.Server` with `speed_b.NO_MMAP["nariq"]`; one chat request | pass |
| `speed_b.py` gave ik a bare `-fa`, and no way to drop `-fit` | `-fa on`; `LLAMA_FIT_ARGS` set empty for ik rows | ik's server started the same way with `speed_b.NO_MMAP["ik"]`; one chat request | pass, 66 of 66 layers |
| ik's server rendered chats with a built-in template | ik rows get `--jinja` in `run_a.py` (task tests) and `speed_b.py` | the reply's thinking arrives in `reasoning_content`, as in mainline, not inside the answer | pass |
| Nothing recorded whether an ik speed row was really on Metal | `speed_b.py` records `offloaded_layers` from the server log and warns when it is not all of them | `speed_b.offloaded()` on the servers started above | ik: "66/66". Mainline and the fork print the line only with `-v`, so theirs is empty |
| Stale text | Protocol: chat text is 12 windows, 800 tokens; `a_analyze.py`'s header said 8 windows | read | fixed |
| ik binaries drop `llama.log` where they are started | `.gitignore` | | |

## The server check

Each llama.cpp-family server was started exactly as the study's code starts it: through `task_gate.Server`, with
the environment `run_a.env_for(row)` builds for the task tests and the one `speed_b.py` builds for test B. One chat
request each ("What is the capital of France? Answer with just the city name.").

| Path | Engine | Server flags added | Fit flag | Served | Answer | Thinking inline | Layers on Metal |
|---|---|---|---|---|---|---|---|
| `run_a.py` tasks | ik_llama.cpp `9513b3d4` | `--jinja` | none | yes | "Paris" | no | 66/66 |
| `run_a.py` tasks | NariQ fork `2644f7de` | none | `-fit off` | yes | "Paris" | no | not printed |
| `run_a.py` tasks | llama.cpp `779b413` | none | `-fit off` | yes | "Paris" | no | not printed |
| `speed_b.py` | ik_llama.cpp `9513b3d4` | `--no-mmap -fa on -ctk f16 -ctv f16 -b 2048 -ub 512 --jinja` | none | yes | "Paris" | no | 66/66 |
| `speed_b.py` | NariQ fork `2644f7de` | `--load-mode none -fa on -ctk f16 -ctv f16 -b 2048 -ub 512` | `-fit off` | yes | "Paris" | no | not printed |
| `speed_b.py` | llama.cpp `779b413` | `--load-mode none -fa on -ctk f16 -ctv f16 -b 2048 -ub 512` | `-fit off` | yes | "Paris" | no | not printed |

Models: the anchor `IQ3_XXS` for llama.cpp and ik, `nariq-3.0` for the fork. Script: `prefreeze_closeout_server_check.py`.

## The inputs of the self-made ik rows

Three routes to a bf16 GGUF were tried with ik_llama.cpp `9513b3d4`:

| bf16 GGUF from | Tensors | Quantizes | The `IQ3_KS` loads on Metal |
|---|---|---|---|
| ik `9513b3d4`'s own converter | | no: "Model Qwen3_5ForConditionalGeneration is not supported" | |
| mainline llama.cpp `779b413`'s converter | 770 (fused layout) | yes | **no**: "tensor 'blk.0.ssm_beta.weight' not found" |
| ik `63e7c70`'s converter | 866 | yes | yes, "Paris", 66 of 66 |
| **bartowski's published bf16** (`Qwen3.8-27B-bf16/`, two shards, commit `87410e7b`) | 866 | yes, from the first shard | **yes**, "Paris", 66 of 66 |

The manifest uses the last one. It needs no converter and no second ik commit, it is pinned, and it is the file the
anchor's publisher quantized from, so the `gguf-ks` and `gguf-kt` curves differ from the `gguf` curve in the
quantizer only.

The importance matrix follows the same reasoning. ik's `llama-quantize` cannot read the published GGUF imatrix
("failed reading number of values for entry 2"); ik's `convert_imatrix_gguf_to_dat.py` turns it into ik's format
(496 entries, computed on 582 chunks). Quantizing with it reports no imatrix data for 10 tensors, all in `blk.64`,
the multi-token-prediction block, which calibration does not exercise and the size axis leaves out.

With the imatrix, the `IQ3_KS` is 10.52 GiB on disk (488 `iq3_ks`, 17 `iq4_ks`, 1 `q5_K` tensors) and took 204 s to
make. It was made as a check and is not at the manifest's path; the row's file is still to be made after the
freeze, with the command `run_a.py fetch --only ik-IQ3_KS` prints.

This is a choice made at close-out, not something the earlier protocol said. It is in the deviations log. If the
ik rows should be calibrated on something else, the `made_inputs` block in the manifest is where it changes.

## Left open on purpose

- **The freeze commit.** Not made.
- **The ik_llama.cpp Metal regression is not reported upstream.** The draft is `study/upstream/ik_issue_qwen35_metal.md`.
- **Test D's runbook still asks ik to quantize `IQ4_KT` on the Mac from a mainline-converted bf16 GGUF.** Both
  halves are now known to fail. The deviations log already says the first is recorded as a finding; the runbook was
  left as it is, since changing what test D attempts is a protocol decision.
- **The 800-token text clears 12 windows by 922 tokens.** It is committed, so nothing depends on regenerating it.
- **`offloaded_layers` is empty for mainline and the NariQ fork**, whose servers print the count only with `-v`.
  For those two a load that is not on Metal has not been seen; the field exists for ik, where it has.
- **Issue 1 on GitHub** still lists the first pass's items and was not updated.
