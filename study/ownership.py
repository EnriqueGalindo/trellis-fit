#!/usr/bin/env python3
"""Test D of study/PROTOCOL.md: record each ownership task as it is done.

  ownership.py run  --stack S --task T [--out-path P] -- COMMAND ...
      Runs COMMAND, and records wall time, peak memory footprint of the process (sampled every 0.5 s on
      macOS), exit status, the size of --out-path afterwards, and the last 40 lines of output.

  ownership.py note --stack S --task T --result done|failed|not-possible [--lines N] [--files F ...]
                    [--minutes M] --text "..."
      Records a step that is not one command: code written by hand, a dead end, a refusal by the tool.
      --lines is the count of lines written or changed; --minutes the time spent on it.

  ownership.py summary
      One row per stack and task: done or not, wall time of commands, hand-work minutes, lines written,
      peak memory.

Stacks: mlx, llama.cpp, ik_llama.cpp, mlxl3. Tasks: D1 (quantize), D1b (quantize a model larger than memory),
D2 (edit a quant), D3 (patch for a config), D4 (time-boxed architecture port). The main-stack rule uses D1 to D3.
Everything goes to study/results/d_ownership.jsonl, one JSON object per line, appended.
"""

from __future__ import annotations

import argparse
import json
import platform
import subprocess
import sys
import threading
import time
from collections import defaultdict
from pathlib import Path

HERE = Path(__file__).resolve().parent
LOG = HERE / "results" / "d_ownership.jsonl"
STACKS = ("mlx", "llama.cpp", "ik_llama.cpp", "mlxl3")
TASKS = ("D1", "D1b", "D2", "D3", "D4")  # each recorded separately (round-two review, R1 N2)
sys.path.insert(0, str(HERE.parent / "eval"))


def footprint_gib(pid: int) -> float | None:
    try:
        import evallib  # macOS phys_footprint through libproc
        f = evallib.footprint(pid)
        return max(f["footprint_gib"], f["peak_footprint_gib"])
    except Exception:  # noqa: BLE001 - not macOS, or the process has exited
        return None


def size_gib(p: Path) -> float | None:
    if not p.exists():
        return None
    n = p.stat().st_size if p.is_file() else sum(f.stat().st_size for f in p.rglob("*") if f.is_file())
    return round(n / 1024 ** 3, 2)


def append(rec: dict) -> None:
    rec.update({"host": platform.node(), "at": time.strftime("%Y-%m-%d %H:%M:%S")})
    LOG.parent.mkdir(parents=True, exist_ok=True)
    with LOG.open("a") as f:
        f.write(json.dumps(rec) + "\n")


def run(stack: str, task: str, out_path: Path | None, cmd: list[str]) -> int:
    print(f"[{stack} {task}] {' '.join(cmd)}", flush=True)
    t0 = time.perf_counter()
    p = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, bufsize=1)
    peak = [0.0]
    done = threading.Event()

    def sample():
        while not done.is_set():
            g = footprint_gib(p.pid)
            if g:
                peak[0] = max(peak[0], g)
            done.wait(0.5)

    threading.Thread(target=sample, daemon=True).start()
    tail: list[str] = []
    for line in p.stdout:
        sys.stdout.write(line)
        tail = (tail + [line.rstrip()])[-40:]
    rc = p.wait()
    done.set()
    rec = {"kind": "run", "stack": stack, "task": task, "cmd": cmd, "exit": rc,
           "wall_s": round(time.perf_counter() - t0, 1), "peak_footprint_gib": round(peak[0], 2) or None,
           "out_path": str(out_path) if out_path else None,
           "out_gib": size_gib(out_path) if out_path else None, "tail": tail}
    append(rec)
    print(f"[{stack} {task}] exit {rc}, {rec['wall_s']} s, peak {rec['peak_footprint_gib']} GiB, "
          f"output {rec['out_gib']} GiB")
    return rc


def summary() -> None:
    if not LOG.exists():
        print("no records yet")
        return
    rows = defaultdict(lambda: {"result": "not tried", "wall_s": 0.0, "minutes": 0.0, "lines": 0, "peak": 0.0})
    for line in LOG.read_text().splitlines():
        r = json.loads(line)
        row = rows[(r["stack"], r["task"])]
        if r["kind"] == "run":
            row["wall_s"] += r["wall_s"]
            row["peak"] = max(row["peak"], r.get("peak_footprint_gib") or 0)
            if row["result"] == "not tried":
                row["result"] = "ran" if r["exit"] == 0 else "failed"
        else:
            row["minutes"] += r.get("minutes") or 0
            row["lines"] += r.get("lines") or 0
            row["result"] = r["result"]  # a note states the outcome
    print("| Stack | Task | Result | Command time (min) | Hand work (min) | Lines written | Peak memory (GiB) |")
    print("|---|---|---|---|---|---|---|")
    for s in STACKS:
        for t in TASKS:
            r = rows.get((s, t))
            if r:
                print(f"| {s} | {t} | {r['result']} | {r['wall_s'] / 60:.1f} | {r['minutes']:.0f} | {r['lines']} | "
                      f"{r['peak'] or ''} |")


def main() -> int:
    argv = sys.argv[1:]
    cmd = []
    if "--" in argv:
        i = argv.index("--")
        argv, cmd = argv[:i], argv[i + 1:]
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="sub", required=True)
    r = sub.add_parser("run")
    r.add_argument("--stack", choices=STACKS, required=True)
    r.add_argument("--task", choices=TASKS, required=True)
    r.add_argument("--out-path", type=Path)
    n = sub.add_parser("note")
    n.add_argument("--stack", choices=STACKS, required=True)
    n.add_argument("--task", choices=TASKS, required=True)
    n.add_argument("--result", choices=("done", "failed", "not-possible"), required=True)
    n.add_argument("--lines", type=int, default=0)
    n.add_argument("--files", nargs="*", default=[])
    n.add_argument("--minutes", type=float, default=0)
    n.add_argument("--text", required=True)
    sub.add_parser("summary")
    a = ap.parse_args(argv)
    if a.sub == "run":
        if not cmd:
            ap.error("give the command after --")
        return run(a.stack, a.task, a.out_path, cmd)
    if a.sub == "note":
        append({"kind": "note", "stack": a.stack, "task": a.task, "result": a.result, "lines": a.lines,
                "files": a.files, "minutes": a.minutes, "text": a.text})
        return 0
    summary()
    return 0


if __name__ == "__main__":
    sys.exit(main())
