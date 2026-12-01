# Cross-check runbook: the same EXL3 file in exllamav3 (CUDA) and in MLXL3 (Mac)

Question: does an EXL3 file score the same KL in exllamav3 on an NVIDIA GPU as it does in MLXL3 on the Mac? If it
does, a quality gap between EXL3 and other formats is a property of the format, not of MLXL3. If it does not, one of
the two engines computes the model differently.

The GPU run uses `eval/worker_exllamav3.py`. It scores the same token windows (WikiText-2, 16 windows of 2,048
tokens, the second half of each window scored) against the same bf16 reference (`eval/refs/<name>/`, made on the M5
Max with `worker_mlx.py --save-ref`). It uses the same numpy arithmetic as `worker_mlxl3.py`, and it refuses to
score if its tokens do not match the reference's `tokens_sha`. `eval/test_worker_exllamav3.py` checks all of this
on the CPU. Run it on the Mac before renting anything (`cd eval && python3 test_worker_exllamav3.py`; it needs
numpy and transformers).

## Rows

| Row (`study/a_manifest.json`) | Hugging Face source | Size | Why |
|---|---|---|---|
| `exl3-3.00` | `turboderp/Qwen3.8-27B-exl3`, branch `3.00bpw` | 12.9 GiB | tier 1, nearest the `IQ3_XXS` anchor |
| `exl3-2.00` | `turboderp/Qwen3.8-27B-exl3`, branch `2.00bpw` | 10.0 GiB | the lowest bit rate, where engine differences show most |

Both fit on one 24 GB GPU. Only turboderp's published files qualify: a file that exists only on the Mac (such as
`2.00bpw-q8emb`) cannot go to a rented machine.

The MLXL3 side must already exist on the Mac: `results/raw/<row dir>__mlxl3.json` with the sections `kld` and
`kld_chat`, from `study/run_a.py kl`. The `2.00bpw` row has `ppl` but no `kld` yet (2026-11-30).

## 1. On the Mac, before renting

```sh
cd trellis-fit
ROW=Qwen3.8-27B-exl3-3.00bpw          # the directory name under ../models, as in a_manifest.json
M=../models

# a) The commit of the Hugging Face branch the Mac's copy came from (hf download records it per file),
#    and the hashes of the weights. The GPU machine must end up with byte-identical files.
sed -n 1p $M/$ROW/.cache/huggingface/download/config.json.metadata     # commit hash, 40 hex digits
curl -s https://huggingface.co/api/models/turboderp/Qwen3.8-27B-exl3/revision/3.00bpw \
  | python3 -c 'import json,sys; print(json.load(sys.stdin)["sha"])'  # the branch head today; should match
(cd $M/$ROW && shasum -a 256 *.safetensors) > /tmp/$ROW.sha256

# b) Tokenizer versions of the Python that ran worker_mlxl3.py (the venv run_eval.py runs in)
python3 -c "import transformers, tokenizers; print(transformers.__version__, tokenizers.__version__)"

# c) The token slice the Mac scored (expected: c206c280ac95644f for WikiText on the Qwen3.x tokenizer)
python3 -c "import json,sys; d=json.load(open(sys.argv[1])); print(d['ppl']['tokens_sha'], d.get('ppl_chat', {}).get('tokens_sha'))" \
  results/raw/${ROW}__mlxl3.json

# d) The commit of trellis-fit that contains eval/worker_exllamav3.py, pushed so the GPU machine can fetch it
git log -1 --format=%H -- eval/worker_exllamav3.py
git push origin study/engine-choice

# e) What gets uploaded, and its size
du -sh eval/refs/qwen38-27b-bf16 eval/refs/qwen38-27b-bf16-chat eval/wiki.test.raw
```

**Reference size.** Each reference is 16 files of 1,023 x vocabulary fp16 log-probabilities: with Qwen3.x's
248,320-token vocabulary, 508 MB per window and **8.1 GB (7.6 GiB) per text, 16.3 GB for both**, plus a 200 KB
`windows.json`. `du` above gives the real figure. At 100 Mbit/s of upload that is about 22 minutes; at 20 Mbit/s
about 1.8 hours, all of it billed GPU time. If the Mac's upload is slow, the alternative is to put the two reference
folders in a public Hugging Face dataset from the Mac (it is derived from a public model on public text), and
download it on the GPU machine without a token.

`eval/wiki.test.raw` is not in git (`.gitignore`) and must be copied from the Mac: the `tokens_sha` check fails
on any other copy. `eval/chat.test.raw` is in git once `run_a.py chat` has made it.

## 2. Rent the machine

vast.ai, one GPU: RTX 4090 or 3090 (24 GB) is enough for both rows; an A6000 or L40S (48 GB) also works. Ask for:

- a CUDA **devel** image with Python 3.10 or later (it must have `nvcc` to build exllamav3's extension), for example
  a PyTorch `*-cuda12.8-*-devel` template or `nvidia/cuda:12.8.1-cudnn-devel-ubuntu24.04`
- a driver supporting CUDA 12.4 or later (exllamav3's minimum); `nvidia-smi` shows it
- 100 GB of disk (weights 10-13 GB per row, references 16.3 GB, Python environment about 10 GB)
- 32 GB of system RAM or more
- SSH access

**These machines belong to strangers.** Put only public files on them: the public model, public text, and
references made from those. No Hugging Face token at all (every download here is public), and never a token with
write access. No GitHub credentials (clone over anonymous HTTPS). No SSH agent forwarding (`ssh -A`). Nothing else
from the Mac's home directory. Destroy the instance at the end rather than stopping it.

Cost: GPU at about $0.30-0.80 per hour; about 1 to 3 hours in all (build 10-30 minutes, uploads, then about
5 minutes per row and text): **a few dollars**, plus a few cents of disk.

```sh
ssh -p $PORT root@$HOST        # from vast.ai's "Connect" panel, without -A
apt-get update && apt-get install -y git rsync tmux
tmux new -s xc                  # the runs survive a dropped connection: tmux attach -t xc
```

## 3. Install exllamav3 at a pinned version

Pinned version: **exllamav3 v1.6.7, commit `8c593e4e5c88da76a4aaf8f1b1838bb7c1fce4e0`** (the version the worker was
written against).

```sh
python3 -m venv ~/venv && . ~/venv/bin/activate
pip install --upgrade pip
# torch with the CUDA build the driver supports (cu128 needs driver >= 570; cu126 or cu124 otherwise)
pip install torch --index-url https://download.pytorch.org/whl/cu128

git clone https://github.com/turboderp-org/exllamav3 ~/exllamav3
git -C ~/exllamav3 checkout 8c593e4e5c88da76a4aaf8f1b1838bb7c1fce4e0
pip install --no-build-isolation ~/exllamav3     # compiles the CUDA extension against this torch: 10-30 min
export EXL3_COMMIT=$(git -C ~/exllamav3 rev-parse HEAD)   # recorded in the results

# the Mac's tokenizer versions from step 1b, and the Hugging Face CLI
pip install "transformers==<mac version>" "tokenizers==<mac version>" "huggingface_hub[cli]"

python -c "import torch; from exllamav3.version import __version__ as v; print(v, torch.__version__, torch.version.cuda, torch.cuda.get_device_name(0))"
```

The last line must print `1.6.7` and the GPU's name. A release wheel for v1.6.7 matching the installed torch and
Python (github.com/turboderp-org/exllamav3/releases) can replace the source build, if one exists. Check the
version line the same way.

## 4. Get trellis-fit, the references and the model

```sh
git clone https://github.com/EnriqueGalindo/trellis-fit ~/trellis-fit
git -C ~/trellis-fit checkout <commit from step 1d>
mkdir -p ~/models
```

From the Mac (a second terminal, in `trellis-fit`):

```sh
rsync -avP -e "ssh -p $PORT" eval/wiki.test.raw root@$HOST:trellis-fit/eval/
rsync -avP -e "ssh -p $PORT" eval/refs/qwen38-27b-bf16 eval/refs/qwen38-27b-bf16-chat root@$HOST:trellis-fit/eval/refs/
scp -P $PORT /tmp/$ROW.sha256 root@$HOST:models/
```

On the GPU machine, download the row pinned to the commit from step 1a, into a directory with the **same name**
as on the Mac (the result file is named after it), and check the hashes:

```sh
ROW=Qwen3.8-27B-exl3-3.00bpw
hf download turboderp/Qwen3.8-27B-exl3 --revision <commit from step 1a> --local-dir ~/models/$ROW
(cd ~/models/$ROW && sha256sum -c ../$ROW.sha256)       # every line must say OK
```

## 5. Run

```sh
cd ~/trellis-fit/eval
unset EVAL_CHUNKS EVAL_TEXT EVAL_TEXT_TAG     # the references hold 16 windows (the protocol asks for at least 4)

python worker_exllamav3.py load ~/models/$ROW              # "sane": true, the completion mentions Paris
python worker_exllamav3.py ppl  ~/models/$ROW --ref qwen38-27b-bf16
EVAL_TEXT=$PWD/chat.test.raw EVAL_TEXT_TAG=chat EVAL_CHUNKS=12 \
  python worker_exllamav3.py ppl ~/models/$ROW --ref qwen38-27b-bf16-chat
```

Each `ppl` run checks the tokens against the reference's `meta.json` before it loads the model, and exits with
"built on a different token slice" if they differ. Most likely causes are a different `wiki.test.raw`, a different
transformers or tokenizers version, or a tokenizer file that differs from the Mac's copy. Do not work around it:
fix the cause.

If the GPU runs out of memory, give exllamav3 a budget with `EXL3_ARGS="-gs 20"` (GB on the GPU). For the second
row, set `ROW=Qwen3.8-27B-exl3-2.00bpw`, then repeat the download, the hash check and the three commands.

**Optional, for the protocol's own wording** (`PROTOCOL.md`, "Rule for quality numbers from CUDA": mean KL *between
the two runs*). Add `--save-ref exl3cuda-3.00` to the WikiText `ppl` command. This saves exllamav3's log-probs in
the reference layout (another 8.1 GB to bring back). Then, on the Mac, score MLXL3 against them, under separate
section names so the bf16 `kld` section is not overwritten:

```sh
EVAL_TEXT=$PWD/wiki.test.raw EVAL_TEXT_TAG=vs_exllamav3 python worker_mlxl3.py ppl $M/$ROW --ref exl3cuda-3.00
```

`kld_vs_exllamav3.kld_mean` is then KL(exllamav3 || MLXL3) directly.

## 5b. Same session: the reference for test D4 (the `hy_v3` port)

D4 judges an MLXL3 port of `hy_v3` by KL against exllamav3 on the same file (round-two review, R2 item 4 / R1 N7).
On this machine, while it is rented:

```sh
hf download jyohukuchan/Hy-Memory-30B-A3B-exl3-4.08bpw --revision 7daad27940c8e546cb06bc8ac3aad066395f12dc --local-dir ~/models/hymem-exl3
cd ~/trellis-fit/eval
EVAL_CHUNKS=4 python worker_exllamav3.py ppl ~/models/hymem-exl3 --save-ref hymem-exl3-x3   # 4 WikiText windows
```

Copy `eval/refs/hymem-exl3-x3/` back (about 2 GB). On the Mac, the port is done when
`EVAL_CHUNKS=4 python run_eval.py <hymem-exl3> mlxl3 --ref hymem-exl3-x3 --tests load,ppl` gives mean KL at most
0.01 (same file, two engines; the format-vs-engine bar of test A is 0.005, loosened for a new port).

## 6. Bring the results back, and destroy the machine

From the Mac:

```sh
rsync -avP -e "ssh -p $PORT" "root@$HOST:trellis-fit/results/raw/*__exllamav3.json" results/raw/
```

Then destroy the instance in the vast.ai console. Each result file holds the engine versions, GPU, peak GPU memory
and every `EXL3_*` variable that was set (`engine` in `load` and `ppl`).

## 7. Pass rule

For each row and each text (WikiText: `kld`; chat: `kld_chat`), the same file's mean KL against the bf16 reference
in exllamav3 and in MLXL3 must differ by no more than **0.005, or twice the cross-runtime noise floor, whichever is
larger**. The noise floor is Stage 1's: the F16 GGUF in llama.cpp against mlx-lm, |KL| = 0.00025
(`results/raw/MiniCPM5-1B-F16.gguf__llama.json`). Twice that is 0.0005, so 0.005 is the limit unless a larger
floor is measured. Both runs must report the same `tokens_sha` and the same reference.

```sh
python3 - <<'EOF'
import json
rows = ["Qwen3.8-27B-exl3-3.00bpw", "Qwen3.8-27B-exl3-2.00bpw"]
floor = abs(json.load(open("results/raw/MiniCPM5-1B-F16.gguf__llama.json"))["kld"]["kld_mean"])
limit = max(0.005, 2 * floor)
for row in rows:
    try:
        mac, cuda = (json.load(open(f"results/raw/{row}__{rt}.json")) for rt in ("mlxl3", "exllamav3"))
    except FileNotFoundError as e:
        print(row, "missing", e.filename); continue
    for tag in ("", "_chat"):
        if f"kld{tag}" not in mac or f"kld{tag}" not in cuda:
            print(row, tag or "wiki", "missing kld" + tag); continue
        km, kc = mac[f"kld{tag}"], cuda[f"kld{tag}"]
        pm, pc = mac[f"ppl{tag}"], cuda[f"ppl{tag}"]
        assert pm["tokens_sha"] == pc["tokens_sha"] and km["ref"] == kc["ref"], "not the same windows or reference"
        d = kc["kld_mean"] - km["kld_mean"]
        print(f"{row} {tag[1:] or 'wiki'}: KL mlxl3 {km['kld_mean']:.5f} exllamav3 {kc['kld_mean']:.5f} "
              f"diff {d:+.5f} (limit {limit:.4f}) {'PASS' if abs(d) <= limit else 'FAIL'} | "
              f"PPL {pm['ppl']:.4f} vs {pc['ppl']:.4f} | top-1 agree {km['top1_agree_with_ref']:.4f} vs {kc['top1_agree_with_ref']:.4f}")
EOF
```

PPL, top-1 agreement and the per-window means (`kld_window_means`) are reported alongside for context. The pass
rule is on mean KL only. A failure means the two engines do not compute the same model from the same file. In that
case EXL3 quality numbers stand for MLXL3 only, and the gap is reported as an engine effect.
