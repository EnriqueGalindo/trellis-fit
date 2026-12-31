# Test D: ownership tasks on the Air

From `study/results/d_ownership.jsonl` (`python3 study/ownership.py summary`). Run on the 32 GB MacBook Air on
2026-12-08 and 2026-12-10, with models on the NFS share (`../models`). D4 is not run (deviations log, 2026-12-09).
D1b is not run: its 67 GB bf16 source does not fit the 51 GiB left on the share or the 27 GB free on the Air.

| Stack | Task | Result | Command time (min) | Hand work (min) | Lines written | Peak memory (GiB) |
|---|---|---|---|---|---|---|
| mlx | D1 | done | 6.8 | 2 | 0 | 15.08 |
| mlx | D2 | done | 31.3 | 3 | 92 | 20.85 |
| mlx | D3 | done | 1.0 | 0 | 0 | 5.34 |
| llama.cpp | D1 | done | 46.8 | 2 | 0 | 15.22 |
| llama.cpp | D2 | done | 12.0 | 1 | 70 | 16.35 |
| llama.cpp | D3 | done | 24.4 | 0 | 0 | 8.22 |
| ik_llama.cpp | D1 | failed | 0.0 | 0 | 0 | 0.14 |
| ik_llama.cpp | D3 | not-possible | 0.0 | 0 | 0 | 0.17 |
| mlxl3 | D1 | not-possible | 0.0 | 0 | 0 |  |
| mlxl3 | D2 | done | 7.4 | 0 | 66 | 17.79 |
| mlxl3 | D3 | done | 1.3 | 0 | 450 | 8.04 |

Engine versions: llama.cpp `779b413a6` (2026-11-30); ik_llama.cpp `9513b3d4` (2026-11-12); MLX 0.32.4 and mlx-lm
0.32.2; MLXL3 2.0.39 at `f8cb3ff4` (fork branch `fix/qwen35-config-layout`), backend mlx. Hand-work minutes and
lines for the two D2 scripts (`study/d2_mlx_q8emb.py`, `study/d2_gguf_q8emb.py`) are Claude's wall clock and
Claude's code.

**mlx.** D1 is the only failure among the deciding rows, and its cause is not known. `mlx_lm.convert` quantized
Qwen3.8-27B (4.501 bpw) and then failed twice with a Metal GPU timeout while saving the first shard, at the same
point (143 s, 6.73 GiB), once with Firefox busy and once with the Air otherwise idle. A guess, not tested: the
quantization runs lazily at save time and reads the bf16 source over NFS inside one GPU command buffer. A local
copy of the source did not fit on the Air. D2 has no command: the script had to write the embedding at the
safetensors level, because `mlx_lm.load` drops the vision tower, so saving through mlx-lm would not keep the other
tensors as published. Its first check, `mx.array_equal` on the GPU, reported a difference in a shard that was
byte-identical to the published one; a CPU byte comparison replaced it. D3 needed nothing.

The D1 retry (deviations log, 2026-12-15) failed the same way. It ran once on the Air on 2026-12-15, with the
same command and versions, and with the source and output on local disk. The only local disk with room was a USB
flash drive (SanDisk, exFAT, about 32 MB/s measured write), not an SSD. Quantizing finished, then
`mx.save_safetensors` hit the Metal GPU timeout on the first shard after 107 s, at 6.74 GiB, with no output. This
rules out NFS itself as the cause. It does not rule out slow storage, because the drive is not an SSD. Under the
rule fixed beforehand, mlx-lm's D1 stays failed. The row's 6.6 min adds all three runs.

A second retry (deviations log, second entry of 2026-12-15), decided after that failure because the flash drive
was neither the internal disk nor the SSD that entry named, ran once on the M5 Max (128 GB), not the Air. The source
(a byte-identical copy) and the output were on its internal SSD, with the same command and package versions but
Python 3.14.10 instead of 3.12. It passed: 6.5 s, peak 12.17 GiB, 14.11 GiB in 3 shards, and `mlx_lm.generate`
gave the same 8 tokens as the published 4-bit. So mlx-lm's D1 is done. The row now includes these two commands:
6.8 min in all, and 15.08 GiB is the generate check's peak.

What the four runs show, and what they do not. The entries in the deviations log call the Air failures a storage
limit; the runs do not establish that. In all three failures the 54 GB bf16 source was larger than the Air's 32 GB
of memory, so the save had to read it from storage (NFS, then the flash drive) during GPU work. On the M5 Max the
source was probably already in memory (the page cache, after the copy and the check), and the convert took 6.5 s.
So the runs fit "mlx-lm's convert fails when the source does not fit in memory" at least as well as "fails on slow
storage", and they do not show that fast local storage alone avoids the timeout. D1b, which asks exactly this
(a source larger than memory), was not run. On the 256 GB Studio, a model whose bf16 weights exceed 256 GB is the
Air's case at a larger scale.

A replication on the 256 GB M3 Ultra Mac Studio (`meatloafs-Mac-Studio.local`, macOS 26.6.2, Python 3.14.11,
same MLX 0.32.4 and mlx-lm 0.32.2, internal NVMe SSD) on 2026-12-30 passed the same way: **13.38 s** wall clock,
peak footprint **12.20 GiB**, 0 swaps, 14 GiB written across 3 shards (4.501 bpw), and `mlx_lm.generate` answered
coherently at 42.32 tok/s (15.50 GB peak). As on the M5 Max, the 52 GiB source fits comfortably in unified memory.

**llama.cpp.** Everything ran with llama.cpp's own tools, but two things were not obvious. The converter's Python
dependencies (torch, gguf) were on no Python on the Air, so D1 started with a venv and llama.cpp's own requirements
file. In D2, `llama-quantize --token-embedding-type q8_0 ... COPY` exits 0 but ignores the flag: only a full dump of
the output shows that `token_embd` is still IQ2_XXS. A 70-line gguf-py script, based on gguf-py's own
`gguf_new_metadata.py`, worked first time. D1 is the slowest row (47 min), almost all of it writing 54 GB of bf16
GGUF over NFS at about 30 MB/s. D3 needed nothing: the converter reads the moved `partial_rotary_factor` and treats
the missing `tie_word_embeddings` as untied.

**ik_llama.cpp.** Its own converter at `9513b3d4` has no class for `Qwen3_5ForConditionalGeneration`, so both D1
and D3 stop in under a second, and D3 is not meaningful (the unmodified checkpoint fails the same way). The runbook's
second D1 step, IQ4_KT from bartowski's published bf16 GGUF, was not run: that file was deleted with `../models/gguf/`
to make room for D1, and fetching it again did not fit.

**mlxl3.** The rows that are done are done because of fork changes made before this test, and the line counts are
those changes: 66 lines for the 8-bit embedding loader (D2, `ae635de2`) and 450 lines of engine source for the
config layout (D3, `f8cb3ff4`; 657 with tests and a fixture). Upstream `4b095ea8` refuses the D3 layout. The minutes
for both changes were not recorded. D2 also used the existing 81-line `eval/embed_q8.py`, not counted. D1 is not
possible: Quantization Studio has no EXL3 conversion adapter for `qwen3_5`; this was read from the app's backend
probe, not from its window, and no PonyExl3 converter was found on the Air.
