# Test F plan: one 24-hour AWS block, at most

Runs only if test A leaves condition 1 open (see the protocol). Everything below except step 6 happens before the
block, off the Mac's clock. Rows, pins and sizes: `study/f_rows.json`. Script: `study/f_run.py`.

## Before the block

1. **AWS account.** Request the Dedicated Host quota for `mac-m3ultra.metal` in one region. Confirm a macOS 26.2 or
   later AMI exists for that instance type (`aws ec2 describe-images --filters Name=architecture,Values=arm64_mac
   --owners amazon`). Pick the availability zone where the host can be allocated.
2. **MLXL3 that loads the 397B.** The published 397B EXL3 configs keep `partial_rotary_factor` only under
   `rope_parameters` and have no `tie_word_embeddings` in `text_config`; MLXL3 `4b095ea8` refuses them. The fix is on
   branch `fix/qwen35-config-layout` of EnriqueGalindo/mlxl3 (commit `f8cb3ff4`). Build it on the M5 Max and check it
   loads a checkpoint with that layout: turboderp's Qwen3.5-122B-A10B at about 2 bpw fits 128 GB. Offer the fix
   upstream as a pull request; record the days to merge for test E2.
3. **Rehearsal.** On the M5 Max, on the 397B's own 2.00 bpw EXL3 row (95.5 GiB of text weights, fits 128 GB): load
   it in MLXL3 normally and with `MLXL3_DISABLE_TENSOR_OPS=1` (its 512 experts with top-10 routing are outside
   MLXL3's 256-expert fast path, `native/src/moe.rs:108-117`), then run `f_run.py all --machine m5max` on that row
   alone (a temporary copy of f_rows.json) and time each step. Confirm the plan fits about 14 hours on the M3 Ultra:
   KL for 9 rows on two texts, speed for 9 rows, tasks on 3 rows.
4. **Q8_0 reference, on a rented Linux machine with at least 512 GB of memory** (CPU is enough; about $5-10):
   - download `bartowski/Qwen_Qwen3.5-397B-A17B-GGUF`, `Qwen_Qwen3.5-397B-A17B-Q8_0/` at commit `69ed2f05`;
   - build llama.cpp at the same commit the Mac uses;
   - `llama-perplexity -m <Q8_0 first shard> -f eval/wiki.test.raw -c 2048 --chunks 16 --save-all-logits wiki.logits`
     and the same with `-f eval/chat.test.raw --chunks 12` into `chat.logits` (`--no-escape` on both);
   - `python3 study/logits_to_ref.py wiki.logits q397-q8` and `... chat.logits q397-q8-chat`;
   - copy `eval/refs/q397-q8*` (about 8 GB and 4 GB) to the EBS volume. Rented machines belong to strangers: public
     files only, no tokens with write access.
5. **Fill the EBS volume** (gp3, about 1.6 TB, throughput raised to 1,000 MB/s) from a small Linux instance in the
   Mac host's availability zone: the commands `f_run.py fetch --models /mnt/models` prints, plus the references.

## The block (24 hours)

6. Allocate the host, launch, attach the volume, then:
   ```sh
   sudo sysctl iogpu.wired_limit_mb=245760
   git clone https://github.com/EnriqueGalindo/trellis-fit && cd trellis-fit && git checkout <frozen commit>
   # engines: llama.cpp (same commit as the Mac), mlx-lm (pinned), MLXL3 from fix/qwen35-config-layout
   python3 study/f_run.py check --models /Volumes/models
   python3 study/f_run.py all --machine m3ultra --models /Volumes/models
   python3 study/f_run.py agree --models /Volumes/models
   ```
   Results are committed and pushed after each row. Stop the instance when `all` finishes; the host bills to 24 h
   regardless.

## After

7. On the Studio in March, run step 6 again with `--machine studio` (no cost). M3 Ultra speeds are reported as
   M3 Ultra speeds only.
