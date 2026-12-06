---
name: rental-gpu
description: Rent a vast.ai GPU from this Mac and run a job on it end to end: budget checks, offer search, create, upload, a job queue in tmux, copying results back, destroy, and the real cost from the invoices. Starts an idle watchdog that saves the results and destroys the instance after an idle hour. Use it whenever the user wants to run anything on a rented or cloud NVIDIA GPU, mentions vast.ai, `vastai`, "the rental", "rent a GPU", a CUDA or x86 machine for a job the Mac can't do, or asks to check on, finish or shut down a rental, even if they don't name this skill.
---

# Renting a GPU on vast.ai

A rental costs money every hour it exists, whether or not anything runs on it. The December 2026 rental for
trellis-fit needed about 4.5 GPU hours, about 3.50 USD, but cost $25.46: 11 h went by after a failed step that a broken
watcher never reported, and 27 h more while the finished instance waited for a "yes, destroy it". Most of this skill
exists to stop that from happening again: an idle watchdog that saves and destroys an idle instance, honest
monitoring, and offering a stop whenever a finished or blocked instance has to wait for the user.

## Ground rules

The user's own rules for the job take precedence. When they give none, use these:

- **Budget:** read `vastai show user` (balance, credit) before anything, and record it. Keep a running estimate
  (hourly price × hours + storage + bandwidth at the offer's rates). Ask before the projected total for the job
  passes the limit the user set; if they set none, ask past $20. Never add credit, enable auto-billing or change
  account settings.
- **Ask before `vastai create instance`**: show the offer, its hourly price (GPU + disk), its bandwidth prices and
  the projected cost. **Ask again before destroying**, with one standing exception the user chose (2026-12-05): the
  idle watchdog destroys an instance by itself after an idle hour, once everything on its save list is copied back.
  Tell the user, when you start it, that it will.
- **No credentials on the machine**: no vast.ai API key, no GitHub token, nothing with write access. Only public files
  go up; clone repos over anonymous HTTPS. vast.ai puts its own instance-scoped `CONTAINER_API_KEY` (and Jupyter
  tokens) in every container's environment: that is vast's, not the account key. Mention it in the record.
- **Stop and report anything that fails.** Don't improvise past a failed step of a written protocol: describe it,
  propose fixes, and let the user choose. Keep the GPU busy with independent work meanwhile if there is any.
- **Keep a record** in the project (for example `study/results/rental.md`): account before, offers, the instance,
  a running-cost table, what went wrong, and the final cost.

## 1. Before renting

- `vastai show user`: the credit, and `can_pay`.
- Free disk on the Mac for what comes back, and the home link's speed (`networkQuality`). Uploads over SSH from a home
  link are slow and drop: plan for retries.
- Projected cost = hours × `dph_total` + GB in × `inet_down_cost` + GB out × `inet_up_cost`. Over-estimate the hours:
  builds were 3× slower than expected last time.

## 2. Offers

```sh
vastai search offers 'num_gpus=1 gpu_ram>=40 cuda_vers>=12.4 cpu_arch=amd64 disk_space>=300 verified=true \
  reliability>0.98 inet_down>=500 direct_port_count>=1 compute_cap>=800 cpu_ram>=64' \
  --storage 300 -o 'dph_total' --raw
```

Adjust the filters to the job (`compute_cap>=800` is Ampere or newer, which exllamav3 needs; mining cards such as CMP
are cut down). `dph_total` includes the disk at `--storage`. Show the user the three best as a table: ID, GPU, $/h
(GPU + disk), in/out $/TB, net Mbit/s, reliability, CPU and RAM, location, and the projected total. Wait for their
choice.

## 3. Create, connect, start the watchdog

```sh
vastai create instance <OFFER> --image pytorch/pytorch:<ver>-cuda<ver>-cudnn9-devel --disk 300 --ssh --direct
vastai show instance <ID> --raw     # until actual_status is "running" (image pull takes a few minutes)
vastai ssh-url <ID>                 # ssh://root@HOST:PORT
```

Write a small SSH wrapper in the scratchpad rather than a `$SSH` variable (zsh does not word-split variables):

```sh
#!/bin/sh
exec ssh -a -o ForwardAgent=no -o StrictHostKeyChecking=accept-new -o ServerAliveInterval=30 -o LogLevel=ERROR \
  -p PORT root@HOST "$@"
```

**Start the idle watchdog as soon as the instance is running**, before any upload or build, and tell the user it is
on and will destroy the instance after an idle hour. It runs on this Mac, so no key goes to the machine. Write a save file first: one `remote_path local_dir` per line,
remote paths relative to `/root`, globs allowed. List everything worth keeping (results, logs, made files); add lines
as the job produces more.

```sh
nohup caffeinate -i <skill folder>/scripts/idle_watchdog.sh --instance <ID> \
  --save <scratchpad>/save.txt --idle-min 60 --log <scratchpad>/watchdog.log >/dev/null 2>&1 &
```

`<skill folder>` is the folder this SKILL.md is in: `~/.claude/skills/rental-gpu` for the personal copy, or
`.claude/skills/rental-gpu` inside the trellis-fit repo (use its absolute path, since the watchdog outlives the shell).

What the watchdog does:

- Every 2 minutes it counts the instance as **busy** if GPU utilization is at least 10%, or a job registered in
  `~/.rental/busy/` on the machine is alive, or an rsync/scp/ssh to the host is running on this Mac. Anything else,
  including no answer over SSH, counts as **idle**.
- At 30 idle minutes it sends a macOS notification. At 60, it copies every save-file line back (with retries), then
  **destroys** the instance (`-y`), checks `vastai show instances` that it is gone, notifies, and exits.
- **It destroys only after a complete save.** If any save-file line fails to copy (including a path that does not
  exist on the machine), or the instance never answered over SSH, it **stops** the instance instead: the disk and its
  data stay, storage keeps billing at the offer's disk rate (about 0.11 USD/h for 300 GB), and the notification says
  why. So keep the save list to paths that exist, and add lines as the job produces files; a line written ahead for a
  file that never appears turns the destroy into a stop.
- `--action stop` makes it always stop instead, for a rental where the disk must survive (unfinished work that is
  too big to copy back, for example). Ask the user which they want if the job is like that.
- It exits by itself when the instance is no longer running, so it does not need to be killed after a manual destroy.
- `caffeinate -i` keeps the Mac awake; if the Mac sleeps or restarts, the watchdog is gone. Check it is still running
  (`pgrep -f "idle_watchdo[g]"`) whenever you check on the job, and restart it if not.

Record in the instance section: GPU and memory, driver, CPU (and its cgroup quota, below), image, Python and torch,
disk, price, location, reliability.

## 4. Running the job

- **CPU quota.** A container shows all the host's threads but may get far fewer: `cat /sys/fs/cgroup/cpu.max`
  (`1056000 100000` means about 10.5 CPUs). Size `make -j` / `MAX_JOBS` to the quota, not to `nproc`.
- **Uploads** from the Mac: `rsync -aP --partial` in a retry loop with `ServerAliveInterval=15`; verify the hashes on
  the machine afterwards. Downloads from Hugging Face run on the machine itself, without a token, pinned to commits.
- **One queue script** per kind of work, in `tmux` (`tmux new-session -d -s rent -n gpu 'bash ~/scripts/gpu.sh 2>&1 |
  tee -a ~/logs/gpu.log'`), with `set -euo pipefail`, a timestamped `### HH:MM:SS step` line before each step, and a
  final marker line (`GPU_DONE`). Register it for the watchdog at the top:

  ```sh
  mkdir -p ~/.rental/busy && me=${BASH_SOURCE[0]##*/} && echo $$ > ~/.rental/busy/$me && trap "rm -f ~/.rental/busy/$me" EXIT
  ```

  Builds and downloads that use no GPU must register the same way, or a long build will look idle.
- Put independent work in separate scripts so one failure does not block the rest: last time the `_KT` quant failure
  also held back six unrelated EXL3 rows behind it in the same `set -e` queue.

## 5. Watching it

Wait in a background task that polls the log over SSH and exits on the marker **or when the queue stops**. Two
mistakes from last time:

- `pgrep -f 'bash /root/scripts/gpu.sh'` sent over SSH matches the remote shell that runs it, because that shell's
  own command line contains the same string, so it always says "running". Use a bracket pattern that cannot match
  itself: `pgrep -f 'scripts/gpu[.]sh'`. The same goes for `pkill`: an unbracketed pattern kills your own SSH session.
- An SSH timeout is "unknown", not "stopped". Retry; don't conclude from an empty answer.

When the watcher fires, read the log before anything else. If a step failed, report it at once with the error, what
still runs, the cost so far, and the options. **Whenever the instance has to wait for the user** (a failure to decide
on, or the destroy question at the end), say how much it costs per hour while it waits and offer
`vastai stop instance <ID>` in the same question.

## 6. Bringing results back

`rsync --partial` in a retry loop, then recompute SHA-256 on the Mac (or on the destination drive) and compare with
the hashes computed on the machine. Only then does the copy count. Copy small results first; big files after.

## 7. Finishing

1. Ask the user before destroying (with the stop alternative, as above).
2. `vastai destroy instance <ID> -y` (without `-y` it waits for a y/N prompt that a non-interactive shell aborts).
3. `vastai show instances --raw`: the instance must be gone.
4. The real cost: `vastai show invoices --raw` (deprecated since December 2026; `invoices-v1` is paginated) lists the GPU, storage, download and upload charges per instance;
   `vastai show user` gives the balance after. Record both, and what is left of any study-wide cap. If the job went
   past its limit, say so plainly and why.
5. Pull before editing shared files, commit only the files the job produced (never `git add -A`), pull again, push.

## Reference

`references/trellis-fit-2026-12.md` has the setup that worked for trellis-fit's December 2026 rental (image, the
exllamav3 and ik_llama.cpp builds, timings, the per-step costs). Read it when renting for that study again.
