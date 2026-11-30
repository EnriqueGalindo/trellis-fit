#!/usr/bin/env python3
"""Run test A of study/PROTOCOL.md from study/a_manifest.json.

  run_a.py ref                         bf16 reference log-probabilities, WikiText and code (needs ~60 GB: M5 Max)
  run_a.py kl    [--machine air] [--only ID,...]     load check, perplexity and KL on WikiText and on code
  run_a.py tasks [--machine air] [--only ID,...]     HumanEval, planted codes, MMLU sample, long-context gate
  run_a.py plan  [--machine air]                     what is still to do on this machine
  run_a.py fetch [--machine air] [--only ID,...]     print the download command for each missing published row

Every step resumes: a row whose results are already in results/raw/ is skipped, so the same command can be
started again after a crash or on the next night. Rows marked "extra" run like the others but are left out of
the fits. --tier 1 limits every step to the rows the decision rule needs (see the manifest's notes); task tests
then run only on the row of each curve nearest the IQ3_XXS anchor's size.

Environment: models under the manifest's models_dir (default ../models), MLXL3_BIN for MLXL3, LLAMA_DIR for
llama.cpp, IK_LLAMA_DIR for ik_llama.cpp (its build/bin directory).
"""

from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
EVAL = ROOT / "eval"
RAW = ROOT / "results" / "raw"  # same layout as eval/evallib.py result_path (not imported: it needs macOS)

MAN = json.loads((HERE / "a_manifest.json").read_text())
MODELS = (ROOT / MAN["models_dir"]).resolve()
CODE_TEXT = EVAL / "code.test.raw"


def model_path(row: dict) -> Path:
    return MODELS / row["path"]


def env_for(row: dict, code: bool = False) -> dict:
    env = dict(os.environ)
    if row["runtime"] == "ik":
        if not env.get("IK_LLAMA_DIR"):
            raise SystemExit("set IK_LLAMA_DIR to ik_llama.cpp's build/bin")
        env["LLAMA_DIR"] = env["IK_LLAMA_DIR"]
    if code:
        env["EVAL_TEXT"], env["EVAL_TEXT_TAG"] = str(CODE_TEXT), "code"
    return env


def engine(row: dict) -> str:
    return "llama" if row["runtime"] == "ik" else row["runtime"]


def sections(row: dict) -> dict:
    p = RAW / f"{model_path(row).name}__{engine(row)}.json"
    return json.loads(p.read_text()) if p.exists() else {}


def rows_for(a) -> list[dict]:
    rows = MAN["rows"]
    if a.machine:
        rows = [r for r in rows if r["machine"] == a.machine]
    if a.tier:
        rows = [r for r in rows if r["tier"] <= a.tier]
    if a.only:
        keep = set(a.only.split(","))
        rows = [r for r in rows if r["id"] in keep]
    return sorted(rows, key=lambda r: r["approx_gib"])


def sh(cmd: list[str], env: dict | None = None) -> int:
    print("$", " ".join(cmd), flush=True)
    return subprocess.run(cmd, cwd=EVAL, env=env).returncode


def ref() -> int:
    src = MODELS / Path(MAN["reference"]["source"]).name
    rc = sh([sys.executable, "run_eval.py", str(src), "mlx", "--save-ref", MAN["reference"]["wiki"], "--tests", "ppl"])
    env = dict(os.environ, EVAL_TEXT=str(CODE_TEXT), EVAL_TEXT_TAG="code")
    return rc or sh([sys.executable, "run_eval.py", str(src), "mlx", "--save-ref", MAN["reference"]["code"],
                     "--tests", "ppl"], env)


def kl(a) -> int:
    failures = 0
    for row in rows_for(a):
        mp = model_path(row)
        if not mp.exists():
            print(f"-- {row['id']}: not downloaded ({mp})")
            continue
        s = sections(row)
        if "kld" not in s:
            failures += bool(sh([sys.executable, "run_eval.py", str(mp), engine(row), "--ref", MAN["reference"]["wiki"],
                                 "--tests", "load,ppl"], env_for(row)))
            s = sections(row)
        if "kld" in s and "kld_code" not in s:
            failures += bool(sh([sys.executable, "run_eval.py", str(mp), engine(row), "--ref", MAN["reference"]["code"],
                                 "--tests", "ppl"], env_for(row, code=True)))
    return 1 if failures else 0


def tasks(a) -> int:
    failures = 0
    for row in rows_for(a):
        if row["tasks"] == "none" or (a.tier == 1 and row["tasks"] != "tier1"):
            continue
        mp = model_path(row)
        if not mp.exists():
            print(f"-- {row['id']}: not downloaded")
            continue
        label = f"A-{row['id']}"
        failures += bool(sh([sys.executable, "task_gate.py", label, engine(row), str(mp)], env_for(row)))
        failures += bool(sh([sys.executable, "gate_long.py", label, engine(row), str(mp)], env_for(row)))
    return 1 if failures else 0


def plan(a) -> int:
    print(f"{'row':<24} {'GiB':>5} {'machine':<6} {'files':<6} {'kl':<4} {'code':<5} tasks")
    for row in rows_for(a):
        s = sections(row)
        t = "-" if row["tasks"] == "none" or (a.tier == 1 and row["tasks"] != "tier1") else (
            "done" if (RAW / f"gate__A-{row['id']}.json").exists() else "todo")
        print(f"{row['id']:<24} {row['approx_gib']:>5} {row['machine']:<6} "
              f"{'yes' if model_path(row).exists() else 'no':<6} {'yes' if 'kld' in s else 'no':<4} "
              f"{'yes' if 'kld_code' in s else 'no':<5} {t}")
    return 0


def fetch(a) -> int:
    for row in rows_for(a):
        if model_path(row).exists() or row["source"].startswith("self:"):
            continue
        src = row["source"]
        if "@" in src:
            repo, branch = src.split("@")
            print(f"hf download {repo} --revision {branch} --local-dir {model_path(row)}")
        else:
            repo, fname = src.split(":")
            print(f"hf download {repo} {fname} --local-dir {model_path(row).parent}")
    return 0


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("step", choices=("ref", "kl", "tasks", "plan", "fetch"))
    ap.add_argument("--machine", choices=("air", "m5max"))
    ap.add_argument("--only")
    ap.add_argument("--tier", type=int, choices=(1, 2), help="1: only the rows the decision rule needs")
    a = ap.parse_args()
    if a.step == "ref":
        return ref()
    return {"kl": kl, "tasks": tasks, "plan": plan, "fetch": fetch}[a.step](a)


if __name__ == "__main__":
    sys.exit(main())
