#!/usr/bin/env python3
"""Test F of study/PROTOCOL.md: Qwen3.5-397B-A17B at 256 GB, from study/f_rows.json. One script for the AWS block
and, later, the Studio. Every step resumes; after each row the results are committed and pushed, so a failure late
in the block loses at most one row.

  f_run.py fetch                 download commands (pinned) for the EBS volume, run on the Linux filler instance
  f_run.py check                 before the block: every file present, sha256 recorded, MLXL3 loads the layout
  f_run.py all --machine m3ultra|studio [--models DIR]
                                 the block: per row KL (WikiText, chat) against the Q8_0 reference, then speed
                                 and memory (study/speed_b.py), then the task subset on f_rows' task_rows
  f_run.py agree                 the "agrees" verdict for condition 4 (definition in f_rows.json)

Order is fixed: rows in f_rows.json order, KL for all rows first, then speed, then tasks, so the decision-relevant
measurements finish first. Raise the GPU memory cap first: sudo sysctl iogpu.wired_limit_mb=245760.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import subprocess
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
EVAL = ROOT / "eval"
RAW = ROOT / "results" / "raw"
F = json.loads((HERE / "f_rows.json").read_text())
WORKER = {"mlxl3": "mlxl3", "llama": "llama", "mlx": "mlx"}


def local_path(row: dict, models: Path) -> Path:
    base = models / "f" / row["id"]
    _, _, f = row["spec"].partition(":")
    return base / f if f else base


def sh(cmd, env=None, cwd=EVAL) -> int:
    print("$", " ".join(map(str, cmd)), flush=True)
    return subprocess.run(list(map(str, cmd)), cwd=cwd, env=env).returncode


def push(msg: str) -> None:
    sh(["git", "add", "results/raw", "study/results"], cwd=ROOT)
    if sh(["git", "commit", "-q", "-m", msg], cwd=ROOT) == 0:
        if sh(["git", "push", "-q"], cwd=ROOT):
            print("warning: push failed; results are committed locally", file=sys.stderr)


def fetch(a) -> int:
    for r in F["rows"]:
        repo_rev, _, f = r["spec"].partition(":")
        repo, _, rev = repo_rev.partition("@")
        dest = a.models / "f" / r["id"]
        if f:
            pattern = f.rsplit("-00001-of-", 1)[0] + "*" if "-00001-of-" in f else f
            print(f"hf download {repo} --revision {rev} --include '{pattern}' --local-dir {dest}")
        else:
            print(f"hf download {repo} --revision {rev} --local-dir {dest}")
    ref = F["reference"]["source"]
    print(f"# reference, on the big-memory Linux machine (study/f_plan.md): {ref}")
    return 0


def check(a) -> int:
    ok = True
    sums = {}
    for r in F["rows"]:
        p = local_path(r, a.models)
        if not p.exists():
            print(f"MISSING {r['id']}: {p}")
            ok = False
            continue
        files = sorted(p.parent.glob("*.gguf")) if p.suffix == ".gguf" else sorted(p.glob("*.safetensors"))
        h = hashlib.sha256()
        for f in files:
            with f.open("rb") as fh:
                h.update(fh.read(1 << 20))  # first MiB of each shard: cheap, catches wrong or truncated files
            h.update(str(f.stat().st_size).encode())
        sums[r["id"]] = h.hexdigest()
    for name in (F["reference"]["wiki"], F["reference"]["chat"]):
        if not (EVAL / "refs" / name / "meta.json").exists():
            print(f"MISSING reference {name} in eval/refs/")
            ok = False
    (HERE / "results").mkdir(exist_ok=True)
    (HERE / "results" / "f_files.json").write_text(json.dumps(sums, indent=1) + "\n")
    exl3 = next(r for r in F["rows"] if r["runtime"] == "mlxl3")
    if local_path(exl3, a.models).exists():
        rc = sh([sys.executable, "run_eval.py", local_path(exl3, a.models), "mlxl3", "--tests", "load"])
        print("MLXL3 load of the 397B layout:", "ok" if rc == 0 else "FAILED: patch MLXL3 before the block")
        ok = ok and rc == 0
    return 0 if ok else 1


def all_steps(a) -> int:
    env0 = dict(os.environ, MLXL3_ALLOCATOR_CACHE_MIB=os.environ.get("MLXL3_ALLOCATOR_CACHE_MIB", "512"))
    for r in F["rows"]:  # 1. KL, both texts
        p = local_path(r, a.models)
        res = RAW / f"{p.name}__{WORKER[r['runtime']]}.json"
        doc = json.loads(res.read_text()) if res.exists() else {}
        if "kld" not in doc:
            sh([sys.executable, "run_eval.py", p, WORKER[r["runtime"]], "--ref", F["reference"]["wiki"],
                "--tests", "load,ppl"], env0)
        doc = json.loads(res.read_text()) if res.exists() else {}
        if "kld" in doc and "kld_chat" not in doc:
            env = dict(env0, EVAL_TEXT=str(EVAL / "chat.test.raw"), EVAL_TEXT_TAG="chat", EVAL_CHUNKS="12")
            sh([sys.executable, "run_eval.py", p, WORKER[r["runtime"]], "--ref", F["reference"]["chat"], "--tests", "ppl"], env)
        push(f"Test F: KL for {r['id']} on {a.machine}")
    rows = [{"id": r["id"], "runtime": r["runtime"], "abs_path": str(local_path(r, a.models)), "machine": a.machine}
            for r in F["rows"]]
    rf = HERE / "results" / f"f_rows_{a.machine}.json"
    rf.write_text(json.dumps(rows, indent=1))
    sh([sys.executable, HERE / "speed_b.py", "run", "--machine", a.machine, "--rows-file", rf,  # 2. speed and memory
        "--out", HERE / "results" / f"f_speed_{a.machine}.jsonl", "--cooldown", "30"], env0, cwd=ROOT)
    push(f"Test F: speed and memory on {a.machine}")
    for rid in F["task_rows"]:  # 3. tasks: the first 40 HumanEval problems, 12,288-token replies
        r = next(x for x in F["rows"] if x["id"] == rid)
        env = dict(env0, GATE_TOKENS="12288")
        sh([sys.executable, "task_gate.py", f"F-{rid}-{a.machine}", WORKER[r["runtime"]], local_path(r, a.models),
            "--tasks", "humaneval", "--limit", "40"], env)
        push(f"Test F: tasks for {rid} on {a.machine}")
    return 0


PARAMS_397B = 395_329_231_616  # Qwen/Qwen3.5-397B-A17B text tensors without the input embedding (sizes.py params)
TARGET = "F-gguf-Q2_K_L"      # the ~3-bit GGUF row: its KL is the level the formats are compared at
THRESH = 0.5


def _points(models: Path) -> dict:
    pts = {}
    for r in F["rows"]:
        p = local_path(r, models)
        f = RAW / f"{p.name}__{WORKER[r['runtime']]}.json"
        if not f.exists():
            continue
        d = json.loads(f.read_text())
        pts[r["id"]] = {"id": r["id"], "fmt": r["runtime"], "gib": r["text_gib"],
                        "wiki_w": (d.get("kld") or {}).get("kld_window_means"),
                        "chat_w": (d.get("kld_chat") or {}).get("kld_window_means")}
    return pts


def _gib_at(curve, target):
    for (ga, ka), (gb, kb) in zip(curve, curve[1:]):
        if ka >= target >= kb:
            la, lb, lt = math.log(ka), math.log(kb), math.log(target)
            return ga + (gb - ga) * (la - lt) / (la - lb) if la != lb else ga
    return None


def _gap(pts: dict, key: str, idx: list[int]) -> float | None:
    kl = {i: sum(p[key][j] for j in idx) / len(idx) for i, p in pts.items() if p.get(key)}
    if TARGET not in kl:
        return None
    curves = {}
    for i, p in pts.items():
        if i in kl:
            curves.setdefault("exl3" if p["fmt"] == "mlxl3" else p["fmt"], []).append((p["gib"], kl[i]))
    need = {}
    for c, ps in curves.items():
        par = []
        for g, k in sorted(ps):
            if not par or k < par[-1][1]:
                par.append((g, k))
        g = _gib_at(par, kl[TARGET])
        if g is None and par and all(k <= kl[TARGET] for _, k in par):
            g = min(gg for gg, _ in par)  # every file already beats the target: its smallest file (as test A)
        need[c] = g
    others = [v for c, v in need.items() if c != "exl3" and v is not None]
    if need.get("exl3") is None or not others:
        return None
    return (min(others) - need["exl3"]) * (1024 ** 3) * 8 / PARAMS_397B


def agree(a) -> int:
    """Condition 5 ("agrees"), revised after the round-two review (R2 item 2): test A's own metric on the 397B. The
    gap in bits per weight between EXL3 (MLXL3) and the best of GGUF and MLX, at the KL of the ~3-bit GGUF row, with
    a paired bootstrap 90% interval over windows, on both texts. F agrees with test A's "holds" if both texts hold
    (interval low end at least 0.5). Anything else does not agree, and condition 5 fails."""
    import random
    pts = _points(a.models)
    out = {}
    for key, W in (("wiki_w", 16), ("chat_w", 12)):
        usable = {i: p for i, p in pts.items() if p.get(key) and len(p[key]) == W}
        g = _gap(usable, key, list(range(W)))
        rng = random.Random(20261130)
        boots = sorted(x for x in (_gap(usable, key, [rng.randrange(W) for _ in range(W)]) for _ in range(2000))
                       if x is not None)
        lo = boots[int(0.05 * len(boots))] if boots else None
        hi = boots[int(0.95 * len(boots)) - 1] if boots else None
        state = "open" if g is None or lo is None else "holds" if lo >= THRESH else "fails" if hi < THRESH else "inconclusive"
        out[key[:-2]] = {"gap_bpw": g, "ci90": [lo, hi], "replicates": len(boots), "state": state}
    out["agrees_with_holds"] = all(v["state"] == "holds" for k, v in out.items() if isinstance(v, dict))
    (HERE / "results").mkdir(exist_ok=True)
    (HERE / "results" / "test_f_agree.json").write_text(json.dumps(out, indent=1) + "\n")
    print(json.dumps(out, indent=1))
    return 0


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("step", choices=("fetch", "check", "all", "agree"))
    ap.add_argument("--machine", default="m3ultra", choices=("m3ultra", "studio", "m5max"))
    ap.add_argument("--models", type=Path, default=(ROOT / "../models").resolve())
    a = ap.parse_args()
    return {"fetch": fetch, "check": check, "all": all_steps, "agree": agree}[a.step](a)


if __name__ == "__main__":
    sys.exit(main())
