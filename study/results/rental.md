# NVIDIA rental: EXL3 cross-check, SCP rows, ik `_KT` quants, D4 reference

Driven from the Mac mini with the vastai CLI and SSH. Work list: `study/crosscheck_runbook.md` (sections 2-6, 5b),
the manifest's `xcheck-exl3-3.00`, `exl3scp-{1.75,2.00,2.20,3.00,6.00}`, `ik-IQ{2,3,4}_KT` rows and `made_inputs`.

## Budget

| | |
|---|---|
| Study cap, all rentals | $100 |
| This job: ask before passing | $20 projected |
| Earlier rentals in this study | none recorded ($0) |

## Account before renting (`vastai show user`, 2026-12-03)

| Field | Value |
|---|---|
| balance | 0 |
| credit | 25.0 |
| billing_creditonly | 1 |
| can_pay | True |
| instances running | 0 |

## Before renting, on the Mac mini

- `eval/test_worker_exllamav3.py`: 10 tests OK (numpy 2.5.5, transformers 5.25.0, tokenizers 0.23.3, the Air's
  versions from `air_engines.md`, where `exl3-3.00` was scored in MLXL3).
- tokens_sha with the pinned tokenizers of `exl3-3.00` (`6fe61ad6`) and `exl3scp-1.75` (`2c1a38c2`):
  WikiText `c206c280ac95644f`, chat `30ee9c879788281d`, the same as the references' `meta.json`.
- References `qwen38-27b-bf16` and `qwen38-27b-bf16-chat`: 32 files, all SHA-256 equal to `a_made_files.json`.
- `eval/wiki.test.raw`: SHA-256 `173c87a53759e0201f33e0ccf978e510c2042d7f2cb78229d9a50d79b9e7dd08`.
- Home link (macOS `networkQuality`): about 276 Mbit/s down, 311 Mbit/s up.

## Cost estimate (projected)

Assumed: 6 billed hours (setup and build 0.75 h, uploads overlapped, 12 EXL3 runs about 1.5 h, ik build and three
quantizations about 1 h, D4 0.25 h, copies back 0.5 h, slack); about 180 GB into the machine (Hugging Face
downloads and the 16.3 GB references) and 36 GB out (the `_KT` files, the D4 reference, results).

Offers searched with `num_gpus=1 gpu_ram>=40 cuda_vers>=12.4 cpu_arch=amd64 disk_space>=300 verified=true
reliability>0.98 inet_down>=500 direct_port_count>=1`, `--storage 300`, sorted by price. Turing (Quadro RTX 8000)
and mining (CMP 170HX) cards were set aside: exllamav3 needs Ampere or newer, and the CMP cards are cut-down.

Second search added `compute_cap>=800 cpu_ram>=64` (quantizing reads a 54 GB bf16 GGUF). The best offers on
2026-12-03 (`dph_total` includes 300 GB of disk; bandwidth per TB; projected = hours × dph_total + 180 GB in + 36 GB
out):

| Offer | GPU | $/h (GPU + disk) | In / out $/TB | Net Mbit/s | Reliability | CPU, RAM | Where | 4 h / 6 h / 8 h |
|---|---|---|---|---|---|---|---|---|
| 62832229 | A100 PCIe 40 GB | 0.651 (0.573 + 0.078) | 2.67 / 4.00 | 920 / 876 | 0.9829 | EPYC 7443, 126 GB | South Korea | $3.21 / $4.52 / $5.82 |
| 63144756 | RTX PRO 5000 48 GB | 0.656 (0.600 + 0.056) | 2.67 / 4.00 | 565 / 599 | 0.9837 | EPYC 7443, 126 GB | Singapore | $3.23 / $4.54 / $5.85 |
| 63528295 | RTX A6000 48 GB | 0.644 (0.533 + 0.111) | 4.00 / 4.00 | 1836 / 1871 | 0.9928 | Xeon E5-2699 v4, 189 GB | Virginia, US | $3.42 / $4.71 / $6.00 |

## Instance

Offer 63528295 approved on 2026-12-03; created as instance (contract) 64005106 at 2026-12-04 04:25:34 UTC,
running at 04:31 UTC.

| | |
|---|---|
| GPU | NVIDIA RTX A6000, 49,140 MiB |
| Driver | 610.57.04 (CUDA 13.3 supported) |
| CPU | Intel Xeon E5-2699 v4 @ 2.20 GHz, 88 threads visible, AVX2 (no AVX512); 1.5 TB RAM on the host |
| Image | `pytorch/pytorch:2.11.0-cuda12.8-cudnn9-devel` (Python 3.12.3, torch 2.11.0+cu128, nvcc 12.8.93) |
| Disk | 300 GB |
| Price | $0.644/h with 300 GB of disk ($0.533 GPU + $0.111 disk); in $4.00/TB, out $4.00/TB |
| Location | Virginia, US; verified; reliability 0.9928 |
| Access | `vastai ssh-url` → direct SSH, no agent forwarding |
| trellis-fit on the machine | `7874764a245e37497344c630923fe9502f92d22e`, anonymous HTTPS clone |
| Python | venv over the image's torch: transformers 5.25.0, tokenizers 0.23.3, numpy 2.5.5 |

Only public files went to the machine: trellis-fit, the two references, `wiki.test.raw`, and Hugging Face downloads
without a token. vast.ai puts its own instance-scoped `CONTAINER_API_KEY` (and Jupyter/open-button tokens) in every
container's environment; that is vast's doing, not the account key.

**Download lines.** `run_a.py fetch --only <id>` prints nothing for these rows: `rows_for` drops every row with
`machine: cuda`. The machine printed the same line `fetch` prints for a published row (`hf download <repo>
--revision <sha> --local-dir <models>/<path>`) from `a_manifest.json` directly, so every row is still pinned to the
manifest's commit.

## Running cost

| When (UTC) | Credit left | Spent so far | Note |
|---|---|---|---|
| 2026-12-04 16:44 | $16.52 | $8.48 | about 12.3 h billed at $0.644/h plus downloads; 11.3 h of it idle (below) |
| 2026-12-04 17:20 | about $16.13 | about $8.87 | the six EXL3 rows done 16:44 to 17:12; idle since, waiting on the `_KT` and D4 decisions |
| 2026-12-04 18:55 | $14.98 | $10.02 | `_KT` quants 18:11 to 18:30, copied to the drive by 18:53 (SHA-256 checked there); idle since |

## What went wrong

- **`IQ2_KT` failed at 05:25 UTC** with the manifest's make line plus `--cuda-quantize`: `Missing importance matrix
  for tensor blk.64.nextn.eh_proj.weight in a very low-bit quantization`. The manifest's `ik_imatrix` note already says
  the 10 multi-token-prediction tensors (`blk.64`) have no imatrix entries. The queue (`set -e`) stopped there, before
  `IQ3_KT`, `IQ4_KT` and every EXL3 row.
- **The machine then sat idle for 11 h 19 min (05:25 to 16:44 UTC), about $7.30.** The watcher on the Mac mini
  checked for the queue with `pgrep -f 'bash /root/scripts/gpu.sh'` over SSH; the remote shell running that check had
  the same string on its command line, so it always matched itself and the watcher never saw the queue stop.
  Fixed with a pattern that cannot match itself (`scripts/gpu[_]exl[.]sh`).
- **D4's reference failed at 17:12 UTC.** `EVAL_CHUNKS=4 python worker_exllamav3.py ppl ~/models/hymem-exl3 --save-ref
  hymem-exl3-x3` stops while loading, in the first shared-expert gate (`exl3.py` `reconstruct_hgemm`):
  `RuntimeError: reconstruct slice exceeds packed tensor bounds`. The download is intact (all four safetensors match
  their Hugging Face SHA-256 at `7daad279`). The file's `quantization_config` says exllamav3 format 1.5.0, codebook
  `mul1`, `out_scales: always`, and its `RELEASE_METADATA.json` names engine revision `d51528ef`, which is not in
  turboderp-org/exllamav3's history (full clone, 2,300 commits): it was made with a revision the study's 1.6.7 cannot
  load. Nothing was saved to `eval/refs/hymem-exl3-x3/`.
- **The `_KT` quants were remade at 18:11 UTC with `--ignore-imatrix-rules` added** (user's decision; deviations log,
  2026-12-04). Each quantize log loads 496 imatrix entries and quantizes 506 tensors. Ten of those get no imatrix data
  ("Did not find input imatrix data"): the 8 quantized `blk.64` (MTP) tensors, and **`token_embd.weight` and
  `output.weight`, which are outside `blk.64`**: bartowski's imatrix has no entries for them. ik's refusal exempts
  these two by name, so the flag does not change them. Their types: `token_embd` iq2_kt / iq3_s / iq4_kt and `output`
  q5_K / q5_K / q6_K in IQ2_KT / IQ3_KT / IQ4_KT. Every other quantized tensor found imatrix data.
- At 16:44 the EXL3 rows and D4 were restarted on their own (`scripts/gpu_exl.sh`, the same commands). The `_KT`
  quants wait for a decision on the missing imatrix.
- Also slow: the container's CPU quota is about 10.5 CPUs (cgroup `cpu.max`), though 88 threads show, so the two
  builds took about 50 min; the SSH link from the Mac mini dropped three times during the reference upload.

## Final cost

Instance 64005106 destroyed at 2026-12-05 22:18 UTC, on the user's yes; `vastai show instances` then lists none.
`vastai show user` after: balance -0.46, credit 0, so the $25.00 credit is used up and $0.46 is owed. No credit was
added and no setting changed.

| Charge (`vastai show invoices`) | Quantity | Amount |
|---|---|---|
| GPU, $0.533/h | 37.63 h | $20.07 |
| Storage, 300 GB | 41.84 h | $4.65 |
| Download | 156 GB | $0.61 |
| Upload | 34.7 GB | $0.14 |
| **Total** | | **$25.46** |

**This passed the $20 limit for the job.** The work itself needed about 4.5 h (about $3.50). Two idle stretches cost the
rest: 11.3 h after the `IQ2_KT` failure, which the watcher missed (above), and about 27 h from 18:55 UTC on 2026-12-04,
when everything was copied back and the destroy was asked for, until the yes. During the second stretch the credit
ran out (GPU billing stopped at 37.6 h and the instance showed `exited`) while storage kept billing until the destroy.
Lesson for the next rental: when the work is done and the destroy is waiting on an answer, `vastai stop instance`
(storage only, $0.111/h) could have been proposed in the same question.

| | |
|---|---|
| This rental | $25.46 |
| Study total so far | $25.46 |
| Left of the $100 cap | $74.54 |

# Second rental: re-deriving the `_KT` inputs (2026-12-05)

**The imatrix that fed the three `_KT` quants on instance 64005106 was never hashed, and that instance is destroyed,
so the rental's own file is unrecoverable: nothing below attests to it.** This rental re-derives the chain from pinned
inputs (bartowski's imatrix GGUF at `87410e7b` → ik's `convert_imatrix_gguf_to_dat.py` at `9513b3d4`), records the
rebuilt imatrix's hash with its platform, and re-quantizes `ik-IQ2_KT` with the rental's exact command to compare with
the committed `77ad515f…`. Only that comparison can tie the rebuild to what the first rental produced.

Account before (`vastai show user`, 2026-12-05 23:11 UTC): balance 0, credit 24.53 (the user added $25; $0.47 went to
the first rental's overdraw).

| | |
|---|---|
| Offer | 63528301: RTX A6000 48 GB, Virginia, reliability 0.9936; $0.589/h ($0.533 GPU + $0.056 for 150 GB); in/out $3.91/TB |
| Projected | about 2 h ($1.20) + 60 GB in ($0.25) ≈ $1.50; 3 h ≈ $2.00 |
| Instance | 64310857, created 23:11:32 UTC, running 23:11:57; host 71.166.139.33, the same host as 64005106 (same CPU, driver 610.57.04, cgroup quota 10.56 CPUs) |
| Image | `pytorch/pytorch:2.11.0-cuda12.8-cudnn9-devel`, the same as the first rental; venv pins as before (numpy 2.5.5) |
| Watchdog | `.claude/skills/rental-gpu/scripts/idle_watchdog.sh` on the Mac mini, from 23:13 UTC: destroys the instance after 60 idle minutes once `~/out/` is copied back |

## Result (2026-12-05, 23:13 to 23:44 UTC)

**The re-quantized `ik-IQ2_KT` is bit-for-bit identical to the first rental's file**: SHA-256
`77ad515f2b7e0960943606154fbc3796d4bcde45977fd06f18ee3e5f0e36b6e0`, 8,472,778,304 bytes, the same as
`a_made_files.json`. Same quantize command as the first rental (`--cuda-quantize --ignore-imatrix-rules`, ik
`9513b3d4`, CUDA arch 86), on the same host and GPU. A quantized file is a function of its imatrix, so this reproduces
the first rental's `IQ2_KT` from pinned inputs and makes it very unlikely that the first rental's imatrix differed from
the rebuild below in any way that reached `IQ2_KT`. It is evidence by reproduction, not a hash of the original file,
which remains unrecorded. `IQ3_KT` and `IQ4_KT` were made from the same imatrix in the same run but were not
re-quantized here.

Inputs, downloaded on the machine without a token; each SHA-256 equals Hugging Face's LFS hash at `87410e7b`:

| File | Bytes | SHA-256 |
|---|---|---|
| `Qwen3.8-27B-imatrix.gguf` | 13,642,688 | `aaa933d4b9ce23e1f65c548ad34f16956d8af44a51b5c15bf4f393ba59508cd8` |
| `Qwen3.8-27B-bf16-00001-of-00002.gguf` | 39,960,209,472 | `b858156bc4553b81cadcb239590f4195cb3f8982bc9578909671154230dc31e9` |
| `Qwen3.8-27B-bf16-00002-of-00002.gguf` | 14,697,524,672 | `b8571e12434e553d5bce6ede14c2191e85ee31ab318c42418f395ca398699773` |

**Rebuilt imatrix** (a re-derivation, not the first rental's file): `made/27b-ik.imatrix`, 13,582,681 bytes (the
same size as the first rental's), SHA-256 `690560c57a211a1bd01b371200e2cd7bb3d475b50ab4d477ca1c70a7d500ac9f`, from
`convert_imatrix_gguf_to_dat.py` at ik_llama.cpp `9513b3d44f480fd83fe26fa55eaad77f582019ba` (496 entries). Platform:
Linux 5.15.0-204-generic x86_64, Intel Xeon E5-2699 v4 (AVX2, no AVX-512), Python 3.12.3, numpy 2.5.5. The converter
is a numpy script; on another platform or numpy version, the same inputs may not give the same bytes.

## Second rental's cost

Instance 64310857 destroyed at 2026-12-06 00:28 UTC on the user's yes; `vastai show instances` lists none. Credit after:
$23.59.

| Charge (`vastai show invoices`) | Quantity | Amount |
|---|---|---|
| GPU, $0.533/h | 1.27 h | $0.68 |
| Storage, 150 GB | 1.28 h | $0.07 |
| Download | 48 GB | $0.19 |
| Upload | 0.9 GB | $0.00 |
| **Total** | | **$0.94** |

The job took 31 minutes; the rest was the wait for the destroy (the watchdog would have destroyed it at about
00:44 UTC). Study total: $25.46 + $0.94 = **$26.40**, leaving **$73.60** of the $100 cap.
