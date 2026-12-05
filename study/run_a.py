#!/usr/bin/env python3
"""Run test A of study/PROTOCOL.md from study/a_manifest.json.

  run_a.py chat  BF16_DIR              the chat text, written by the bf16 model (M5 Max, once; commit the output)
  run_a.py ref   BF16_DIR              bf16 reference log-probabilities on WikiText (16 windows) and chat (8)
  run_a.py fetch [--tier 1] [...]      download commands for published rows, pinned to their commits
  run_a.py sizes                       measure rows made locally (study/results/a_sizes.json)
  run_a.py kl    [--tier 1] [--machine air|m5max] [--only ID,...]
  run_a.py next                        rows each curve still needs so its points bracket the anchor's KL
  run_a.py tasks [--tier 1] [--only ID,...]
  run_a.py plan  [--tier 1] [--machine ...]
  run_a.py machinecheck [--tag NAME]   the anchor's KL on this machine against the other machine's (within 0.005)

Every step resumes from results/raw/. Rows for machine "cuda" (the exllamav3 cross-check) are run with
study/crosscheck_runbook.md, not here. With --tier 1, `tasks` runs exactly the rows a_analyze.py chooses
(the anchor, and the candidates of the best EXL3 and best other curves), with a 12,288-token reply limit.

Environment: models under the manifest's models_dir; MLXL3_BIN; LLAMA_DIR (llama.cpp's binaries);
IK_LLAMA_DIR (ik_llama.cpp's build/bin); NARIQ_DIR (nari-llama.cpp's build/bin).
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
RAW = ROOT / "results" / "raw"
sys.path.insert(0, str(HERE))
import a_analyze as AA  # noqa: E402
import sizes  # noqa: E402

MAN = AA.MAN
MODELS = (ROOT / MAN["models_dir"]).resolve()
CHAT_TEXT = EVAL / "chat.test.raw"
WORKER_RUNTIME = {"mlxl3": "mlxl3", "llama": "llama", "ik": "llama", "nariq": "llama", "mlx": "mlx"}


def model_path(row: dict) -> Path:
    return MODELS / row["path"]


def env_for(row: dict, chat: bool = False) -> dict:
    env = dict(os.environ)
    if row["runtime"] in ("ik", "nariq"):
        var = {"ik": "IK_LLAMA_DIR", "nariq": "NARIQ_DIR"}[row["runtime"]]
        if not env.get(var):
            raise SystemExit(f"set {var} for row {row['id']}")
        env["LLAMA_DIR"], env["EVAL_RUNTIME_TAG"] = env[var], row["runtime"]
    if row["runtime"] == "ik":  # pre-freeze checks: ik has no -fit, spells mmap off --no-mmap
        env.setdefault("LLAMA_FIT_ARGS", "")
        env.setdefault("LLAMA_NO_MMAP_ARGS", "--no-mmap")
        # ik's server renders a chat with a built-in template unless told to use the model's own; mainline and the
        # NariQ fork use the model's template by default (second pre-freeze pass). --jinja makes the prompt the same.
        for var in ("LLAMA_EXTRA_ARGS", "LLAMA_SERVER_ARGS"):
            if "--jinja" not in env.get(var, ""):
                env[var] = (env.get(var, "") + " --jinja").strip()
    # Every llama.cpp-family perplexity run reads the text as written: no escape processing (pre-freeze checks: ik's
    # llama-perplexity turns "\t" in the chat text into a tab; mainline already sets escape off)
    if row["runtime"] in ("llama", "ik", "nariq"):
        env.setdefault("LLAMA_PPL_ARGS", "--no-escape")
    if chat:
        env.update(EVAL_TEXT=str(CHAT_TEXT), EVAL_TEXT_TAG="chat", EVAL_CHUNKS=str(MAN["chat_text_windows"]))
    return env


def sections(row: dict) -> dict:
    p = RAW / AA.raw_name(row)
    return json.loads(p.read_text()) if p.exists() else {}


def rows_for(a, need_tier: bool = True) -> list[dict]:
    rows = [r for r in MAN["rows"] if r.get("machine") != "cuda" or getattr(a, "only", None)]
    if getattr(a, "machine", None):
        rows = [r for r in rows if r["machine"] == a.machine]
    if need_tier and getattr(a, "tier", None):
        rows = [r for r in rows if r["tier"] <= a.tier]
    if getattr(a, "only", None):
        keep = set(a.only.split(","))
        rows = [r for r in rows if r["id"] in keep]
    return sorted(rows, key=lambda r: r["text_gib"])


def sh(cmd: list[str], env: dict | None = None) -> int:
    print("$", " ".join(cmd), flush=True)
    return subprocess.run(cmd, cwd=EVAL, env=env).returncode


def chat(a) -> int:
    return subprocess.run([sys.executable, str(HERE / "make_chat_text.py"), str(Path(a.model).resolve())]).returncode


def ref(a) -> int:
    if not CHAT_TEXT.exists():
        raise SystemExit("make the chat text first: run_a.py chat BF16_DIR")
    a.model = str(Path(a.model).resolve())  # run_eval.py runs from eval/ (pre-freeze checks, item 5)
    rc = sh([sys.executable, "run_eval.py", a.model, "mlx", "--save-ref", MAN["reference"]["wiki"], "--tests", "ppl"])
    env = dict(os.environ, EVAL_TEXT=str(CHAT_TEXT), EVAL_TEXT_TAG="chat", EVAL_CHUNKS=str(MAN["chat_text_windows"]))
    return rc or sh([sys.executable, "run_eval.py", a.model, "mlx", "--save-ref", MAN["reference"]["chat"],
                     "--tests", "ppl"], env)


def fetch(a) -> int:
    for row in rows_for(a):
        if model_path(row).exists() or "repo" not in row:
            if "make" in row and not model_path(row).exists():
                print(f"# {row['id']}: make it: {row['make']}")
            continue
        if row["file"]:
            print(f"hf download {row['repo']} {row['file']} --revision {row['sha']} --local-dir {model_path(row).parent}")
        else:
            print(f"hf download {row['repo']} --revision {row['sha']} --local-dir {model_path(row)}")
    return 0


def measure_sizes(a) -> int:
    out = HERE / "results" / "a_sizes.json"
    done = json.loads(out.read_text()) if out.exists() else {}
    for row in MAN["rows"]:
        if row.get("size") == "estimate" and model_path(row).exists():
            done[row["id"]] = sizes.local(str(model_path(row)))
            print(row["id"], done[row["id"]]["text_gib"], "GiB (estimate was", row["text_gib"], ")")
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(done, indent=1) + "\n")
    return 0


def kl(a) -> int:
    failures = 0
    for row in rows_for(a):
        mp = model_path(row)
        if not mp.exists():
            print(f"-- {row['id']}: not present ({mp})")
            continue
        eng = WORKER_RUNTIME[row["runtime"]]
        if "kld" not in sections(row):
            failures += bool(sh([sys.executable, "run_eval.py", str(mp), eng, "--ref", MAN["reference"]["wiki"],
                                 "--tests", "load,ppl"], env_for(row)))
        if "kld" in sections(row) and "kld_chat" not in sections(row):
            failures += bool(sh([sys.executable, "run_eval.py", str(mp), eng, "--ref", MAN["reference"]["chat"],
                                 "--tests", "ppl"], env_for(row, chat=True)))
    return 1 if failures else 0


def next_rows(a) -> int:
    """Rows each curve still needs so its points bracket the KL of every decision point (IQ3_XXS and IQ2_XXS), on
    both texts. Fixed rule: the adjacent row, never a choice."""
    pts, _ = AA.load_points(RAW)
    todo = set()
    for level, anchor_id in MAN["anchors"].items():
        anchor = pts.get(anchor_id)
        if not anchor:
            todo.add(f"{anchor_id} (the {level} decision point itself)")
            continue
        for curve in sorted({r["curve"] for r in MAN["rows"]}):
            if curve in MAN.get("decision_curves_exclude", []) or curve.startswith("control") or curve == "exl3-crosscheck":
                continue
            # controls share a curve name with their family (mlx-8bit is "mlx") but never take part in a bracket
            rows = sorted((r for r in MAN["rows"] if r["curve"] == curve and not r.get("control")
                           and r.get("machine") != "cuda"), key=lambda r: r["text_gib"])
            for t in AA.TEXTS:
                meas = [pts[r["id"]] for r in rows if r["id"] in pts and pts[r["id"]].get(t) is not None]
                if not meas or anchor.get(t) is None:
                    continue
                if all(p[t] > anchor[t] for p in meas):  # every point worse: need a larger row
                    big = max(meas, key=lambda p: p["gib"])
                    nxt = [r for r in rows if r["text_gib"] > big["gib"] and r["id"] not in pts]
                    todo.add(nxt[0]["id"] if nxt else f"{curve}: no larger row exists ({level})")
                elif all(p[t] < anchor[t] for p in meas):  # every point better: need a smaller row
                    small = min(meas, key=lambda p: p["gib"])
                    nxt = [r for r in rows if r["text_gib"] < small["gib"] and r["id"] not in pts]
                    todo.add(nxt[-1]["id"] if nxt else f"{curve}: no smaller row exists ({level})")
    print("\n".join(sorted(todo)) if todo else "every curve brackets both decision points on both texts")
    return 0


def tasks(a) -> int:
    if a.tier == 1 and not a.only:
        res = AA.analyse(RAW, HERE / "results" / "test_a_quality", 200)
        ids = res["task_rows"]
        print("tier-1 task rows, chosen by a_analyze.py:", ", ".join(ids))
    else:
        ids = [r["id"] for r in rows_for(a, need_tier=False) if r.get("tasks") in ("candidate", "tier2")]
        if a.only:
            ids = a.only.split(",")
    by_id = {r["id"]: r for r in MAN["rows"]}
    failures = 0
    for rid in ids:
        row = by_id[rid]
        mp = model_path(row)
        if not mp.exists():
            print(f"-- {rid}: not present")
            continue
        env = env_for(row)
        env.setdefault("GATE_TOKENS", "12288")
        # Same reasoning setting on every engine: the chat template's default (round-two review, R1 M3 / R2 item 9).
        # MLXL3's override would change it for MLXL3 alone.
        env.pop("MLXL3_REASONING_EFFORT", None)
        env.pop("GATE_BODY", None)
        label, eng = f"A-{rid}", WORKER_RUNTIME[row["runtime"]]
        failures += bool(sh([sys.executable, "task_gate.py", label, eng, str(mp)], env))
        failures += bool(sh([sys.executable, "gate_long.py", label, eng, str(mp)], env))
    return 1 if failures else 0


def machinecheck(a) -> int:
    """The anchor measured on this machine under a machine tag; its WikiText KL must match the other machine's within
    0.005 (round-two review, R1 M4: rows from the Air and the M5 Max end up on the same curves)."""
    import platform
    row = next(r for r in MAN["rows"] if r["id"] == MAN["anchors"]["q3"])
    env = dict(env_for(row), EVAL_RUNTIME_TAG=a.tag or platform.node().split(".")[0])
    rc = sh([sys.executable, "run_eval.py", str(model_path(row)), "llama", "--ref", MAN["reference"]["wiki"],
             "--tests", "ppl"], env)
    res = {}
    for f in RAW.glob(f"{Path(row['path']).name}__llama*.json"):
        k = (json.loads(f.read_text()).get("kld") or {}).get("kld_mean")
        if k is not None:
            res[f.name] = k
    print(json.dumps(res, indent=1))
    if len(res) >= 2:
        spread = max(res.values()) - min(res.values())
        print(f"spread {spread:.4f}: {'ok' if spread <= 0.005 else 'MACHINES DISAGREE: investigate before mixing rows'}")
    return rc


def plan(a) -> int:
    print(f"{'row':<22} {'GiB':>6} {'tier':>4} {'machine':<7} {'files':<5} {'wiki':<4} {'chat':<4} tasks")
    for row in rows_for(a):
        s = sections(row)
        gate = (RAW / f"gate__A-{row['id']}.json").exists()
        print(f"{row['id']:<22} {row['text_gib']:>6} {row['tier']:>4} {row['machine']:<7} "
              f"{'yes' if model_path(row).exists() else 'no':<5} {'yes' if 'kld' in s else 'no':<4} "
              f"{'yes' if 'kld_chat' in s else 'no':<4} {row.get('tasks')}{' (done)' if gate else ''}")
    return 0


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="step", required=True)
    for name in ("chat", "ref"):
        p = sub.add_parser(name)
        p.add_argument("model")
    for name in ("fetch", "kl", "tasks", "plan"):
        p = sub.add_parser(name)
        p.add_argument("--tier", type=int, choices=(1, 2))
        p.add_argument("--machine", choices=("air", "m5max"))
        p.add_argument("--only")
    sub.add_parser("sizes")
    sub.add_parser("next")
    mc = sub.add_parser("machinecheck")
    mc.add_argument("--tag", help="name for this machine in the result file (default: host name)")
    a = ap.parse_args()
    return {"chat": chat, "ref": ref, "fetch": fetch, "sizes": measure_sizes, "kl": kl, "next": next_rows,
            "tasks": tasks, "plan": plan, "machinecheck": machinecheck}[a.step](a)


if __name__ == "__main__":
    sys.exit(main())
