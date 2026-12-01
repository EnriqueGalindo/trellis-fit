# Draft issue for ikawrakow/ik_llama.cpp

Post as **New issue → "High Severity Bug"** (template `03-bug-high.yml`: "Malfunctioning features hindering
important common workflow"; every Qwen 3.5-family model is unusable on Metal). Medium is also defensible if you
prefer. Fill in the three `[paste]` items from the Mac before posting, and check the text against your own runs:
you are the one reporting it.

Checked before drafting (2026-12-01): no existing issue covers this. Related, closed: #1385 (Metal assert with
Qwen3.5), #1658 (Metal SSM_CONV/DELTA_NET output on Qwen3.5), #2605 (IQ*_KT without AVX2). The first bad commit is
from PR #2904.

---

**Title:** `Bug: Metal: Qwen3.5-family models give garbage output since 59ca6298 (#2904)`

**What happened?**

On Apple Silicon with Metal, every Qwen 3.5-family model (`qwen35` architecture: Qwen3.5, Qwen3.6, Qwen3.8 and
fine-tunes) produces garbage when layers are offloaded (`-ngl 99`). The same files give correct output on CPU
(`-ngl 0`), and mainline llama.cpp `779b413` gives correct output with Metal. Other architectures work on ik's Metal
backend (a `llama`-architecture model was fine), and it happens at every quant type I tried: bf16, `Q4_K_M`,
`IQ3_XXS`, `IQ3_KS`, `IQ4_KT`.

Expected: the same answer as on CPU.

Bisected with a small public model, `lmstudio-community/Qwen3.5-2B-GGUF`, file `Qwen3.5-2B-Q4_K_M.gguf`
(revision `bb84e11355a036e28f080c7793fa6d22b7c4e344`):

```
first bad commit: 59ca629891b79df87bf996932638a70020c02646
Use tensor_get/set_async to copy graph split inputs (#2904), 2026-11-13
```

Last good commit: `9513b3d44f480fd83fe26fa55eaad77f582019ba` (2026-11-12). At `9513b3d4`, Qwen3.8-27B `IQ3_XXS`,
`IQ4_KT` and `IQ3_KS` files all answer correctly with all layers on Metal. Every commit from `59ca6298` to `63e7c70e`
(2026-11-30) that I tested gives garbage.

The `qwen35` graph is split into many pieces between Metal and CPU (1,346 splits on the 2B model), and #2904 changed
how split inputs are copied, so that may be where to look. I could not confirm by reverting it: the revert conflicts
in `ggml-backend.cpp` on current main.

Reproduce:

```sh
cmake -B build -DCMAKE_BUILD_TYPE=Release -DGGML_METAL=ON -DLLAMA_CURL=OFF
cmake --build build --config Release -j --target llama-cli
./build/bin/llama-cli -m Qwen3.5-2B-Q4_K_M.gguf -p "The capital of France is" -n 16 --temp 0 -ngl 0    # correct
./build/bin/llama-cli -m Qwen3.5-2B-Q4_K_M.gguf -p "The capital of France is" -n 16 --temp 0 -ngl 99   # garbage
```

System: Apple M5 Max, 128 GB, macOS 26.7 (25G229), Apple clang 21.0.0, CMake 4.4.5.

I used an AI assistant to run the bisect and draft this report; I have checked the results on my machine.

**Name and Version**

```
[paste: ./build/bin/llama-cli --version at 63e7c70e]
[paste: the same at 9513b3d4]
```

**What operating system are you seeing the problem on?** Mac

**Relevant log output**

```
[paste: the -ngl 99 output and the log for Qwen3.5-2B at 63e7c70e, from ~/llm-trellis/logs/prefreeze/ik_bisect/63e7c70e.ngl99.err;
 keep the lines with "offloaded", "graph splits" and the generated text]
```
