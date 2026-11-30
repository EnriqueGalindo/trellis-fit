# Test C spot loads (pre-freeze check 3)

Run 2026-11-30 on the 128 GB M5 Max. For each stack, the two smallest models that test C counts as runnable through
an implementation anywhere, one published quant of about 4 bits each, loaded in that stack and asked to continue
"The capital of France is". Engines are the ones in `prefreeze_engines.md`.

**Result: 6 of 6 load and answer "Paris". No recount of test C is needed.**

| Model | Stack | Quant file | Quant commit | Loads | Answer | Fork or PR needed |
|---|---|---|---|---|---|---|
| microsoft/Aion-1.0-Instruct-2.3B (2.29B) | llama.cpp | `Xylolabs/Aion-1.0-Instruct-2.3B-GGUF`, `Aion-1.0-Instruct-2.3B-Q4_K_M.gguf` (1.47 GiB) | `e3e37d2be1796c8e0541a842daeee3e3cfe5a562` | **yes**, 29 of 29 layers on Metal | " Paris. The capital of Italy is Rome. The capital of Spain is Madrid. …" | **Yes: a patch.** Stock llama.cpp `779b413` refuses it ("unknown model architecture: 'aion'"). It loads in llama.cpp `e4b620af` with `aion-llama.cpp.patch` from the quant repository applied, as the model card says. |
| openbmb/MiniCPM5-2B (2.52B) | llama.cpp | `bartowski/MiniCPM5-2B-GGUF`, `MiniCPM5-2B-Q4_K_M.gguf` (1.50 GiB) | `31fee0334c4ed9f1e079afe586ba30cb83e0f883` | **yes**, 43 of 43 layers on Metal | " Paris.\n    \"\"\"\n    return \"Paris\" …" | No. llama.cpp `779b413`, main branch. |
| microsoft/Aion-1.0-Instruct-2.3B (2.29B) | mlx-lm | `Xylolabs/Aion-1.0-Instruct-2.3B-MLX-4bit`, `model.safetensors` (1.53 GiB) | `1eec0d40f47a3dc8fea5b2dcafb778f21df27e79` | **yes** | "Paris. It is located in the north of the country. Paris is the largest city in France. It is the capital" | **No fork or PR, but custom code.** Released mlx-lm 0.32.2 loads it only with `trust_remote_code=True`; the model code is `aion_instruct.py` in the quant repository. Without the flag mlx-lm refuses. |
| openbmb/MiniCPM5-2B (2.52B) | mlx-lm | `mlx-community/MiniCPM5-2B-mlx-4Bit`, `model.safetensors` (1.32 GiB) | `86ad5182c5a8532a4681ab972011d34c3b89477a` | **yes** | "a common misconception, as the country's administrative center is Paris, but the concept of a capital extends beyond mere geography." | No. mlx-lm 0.32.2. |
| inclusionAI/Ling-3.0-tiny (7.89B) | MLXL3 | `0xzknw/Ling-3.0-tiny-EXL3-4bpw`, `model-00001-of-00001.safetensors` (4.08 GiB) | `45a71f6ce370ca4cde4f1eff50583090ec8e31d8` | **yes** ("Loaded native Ling 3 engine") | "The capital of France is **Paris**." (after a short thinking block) | No. MLXL3 `f8cb3ff4`; the Ling path is in upstream MLXL3 too. |
| ornith-ai/Ornith-1.0-9B (about 9B) | MLXL3 | `darkbit1001/Ornith-1.0-9B-EXL3-2.10bpw-hb8`, `model.safetensors` (5.40 GiB) | `ffbe629b533216c1a10141ec68114297506cfa95` | **yes** ("Loaded native Qwen3.5 engine") | "Paris" (after a short thinking block) | No. MLXL3 `f8cb3ff4`. |

## How each was run

- llama.cpp: `llama-completion -m <file> -p "The capital of France is" -n 24 -ngl 99 -no-cnv --temp 0`.
- mlx-lm: `mlx_lm.load(<dir>)` then `mlx_lm.generate(model, tokenizer, prompt="The capital of France is", max_tokens=24)`,
  greedy, no chat template.
- MLXL3: `mlxl3 run <dir> --prompt "The capital of France is" --max-tokens 96`. `mlxl3 run` always applies the chat
  template, so these two answers are chat replies, not raw continuations.

## Choices made, and what they mean for test C

1. **"Smallest" was read from real parameter counts, not from `access.csv`.** `access.csv` gives `params_b` 0.0 for
   Ornith-1.0-9B and Ornith-1.0-35B, because Hugging Face's safetensors metadata reports 1,469,680 and 664,944
   parameters for them. Sorted on the column as it stands, the two smallest for llama.cpp and mlx-lm would have been
   those two, one of them a 35B model. I used the true sizes: Aion-1.0-Instruct-2.3B and MiniCPM5-2B for llama.cpp
   and mlx-lm, Ling-3.0-tiny and Ornith-1.0-9B for MLXL3 (the same two for MLXL3 under either reading).
2. **Aion is the informative row.** It is one of the three models llama.cpp reaches only through "implementation
   anywhere", and one of the mlx-lm rows that main-branch mlx-lm does not have. Both work, but neither through a
   pull request or fork of the engine: llama.cpp needs a patch file that lives in a Hugging Face quant repository
   and is pinned to one upstream commit (it no longer applies to today's `master`: two of its hunks fail), and
   mlx-lm needs `trust_remote_code`. The patch (353 lines) and `aion_instruct.py` (158 lines) were read in full
   before they were built or run; both contain only model code.
3. **Ornith-1.0-9B has no published EXL3 quant near 4 bits.** The only one found is 2.10 bpw. It was used; the load
   check does not depend on the bit width.
4. **`access.csv` says Ling-3.0-tiny has no EXL3 quant (`has_exl3` False), but one is published:**
   `0xzknw/Ling-3.0-tiny-EXL3-4bpw`, 2026-09-16, tagged as a quant of the base model. MLXL3's share does not change
   (the model already counted through MLXL3's own converter), but the "EXL3 quant exists" count and the EXL3
   days-to-quant figures may be off by this row.
