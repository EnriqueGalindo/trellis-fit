# trellis-fit, December 2026 rental (what worked)

Instance 64005106, offer 63528295: RTX A6000 48 GB, Virginia, reliability 0.9928, $0.644/h ($0.533 GPU + $0.111 for
300 GB), $4.00/TB in and out. Xeon E5-2699 v4, 88 threads visible but a cgroup quota of about 10.5 CPUs. Full record:
`study/results/rental.md` in the trellis-fit repo, branch `study/engine-choice`.

## Image and environment

- `pytorch/pytorch:2.11.0-cuda12.8-cudnn9-devel` (Python 3.12.3, torch 2.11.0+cu128, nvcc 12.8.93).
- `apt-get install -y python3.12-venv tmux` (ensurepip is missing without the first).
- A venv with `--system-site-packages` over the image's torch, then the study's pins (transformers 5.25.0,
  tokenizers 0.23.3, numpy 2.5.5).

## Builds (about 50 min together under the 10.5-CPU quota)

- exllamav3 v1.6.7 at `8c593e4`: `pip install --no-build-isolation .` against the image's torch.
- ik_llama.cpp at `9513b3d4`: `cmake -B build -DGGML_CUDA=ON && cmake --build build -j10 --target llama-quantize`.
  Run it at `nice 19` if both build at once.

## Timings on the A6000

- One EXL3 row (load, WikiText 16 windows, chat 12 windows): about 4-5.5 min.
- One `_KT` quant of the 27B bf16 GGUF with `--cuda-quantize`: about 6 min. All three plus `sha256sum`: 19 min.
- Copying 34 GB of `_KT` files to the Mac's thumb drive: 22 min, no drops.
- Uploading the 16.3 GB references from the Mac: about 40 min, with three SSH drops (retry loop with `--partial`).

## What failed

- `IQ2_KT` with the manifest's line: "Missing importance matrix for tensor blk.64.nextn.eh_proj.weight". bartowski's
  imatrix has no `blk.64` (MTP) entries; fixed with `--ignore-imatrix-rules` (deviations log, 2026-12-04).
- D4's Hy-Memory EXL3 reference (`jyohukuchan/Hy-Memory-30B-A3B-exl3-4.08bpw` at `7daad279`) does not load in
  exllamav3 1.6.7 ("reconstruct slice exceeds packed tensor bounds"): it was made with revision `d51528ef`, which is
  not in upstream exllamav3. Don't plan on it again without a different file or engine.
- `run_a.py fetch --only <id>` prints nothing for `machine: cuda` rows; print the `hf download` lines from the
  manifest instead.

## Cost

$25.46 in all: GPU 37.6 h $20.07, storage 41.8 h $4.65, download 156 GB $0.61, upload 34.7 GB $0.14. The work itself was
about 4.5 h; the rest was idle time (no watchdog then; it now destroys an instance after an idle hour).
