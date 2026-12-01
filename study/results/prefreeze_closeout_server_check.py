"""Start each llama.cpp-family server exactly as study/run_a.py (tasks) and study/speed_b.py would, send one chat."""
import json, os, sys
from pathlib import Path
ROOT = Path.home() / "llm-trellis" / "trellis-fit"
sys.path[:0] = [str(ROOT / "eval"), str(ROOT / "study")]
os.chdir(ROOT / "eval")
import task_gate as G
import run_a, speed_b
G.CTX = 8192
man = {r["id"]: r for r in run_a.MAN["rows"]}
M = Path.home() / "llm-trellis" / "models" / "gguf"
anchor = str(M / "bartowski-Qwen3.8-27B" / "Qwen3.8-27B-IQ3_XXS.gguf")
nq = str(M / "nariq-Qwen3.8-27B" / "Qwen3.8-27B-NariQ-3.0bpw.gguf")
cases = [("run_a tasks", "ik-IQ3_KS", anchor), ("run_a tasks", "nariq-3.0", nq), ("run_a tasks", "gguf-IQ3_XXS", anchor),
         ("speed_b", "ik-IQ3_KS", anchor), ("speed_b", "nariq-3.0", nq), ("speed_b", "gguf-IQ3_XXS", anchor)]
base = dict(os.environ)
for how, rid, model in cases:
    row = man[rid]
    os.environ.clear(); os.environ.update(base)
    if how == "run_a tasks":
        os.environ.update(run_a.env_for(row))
    else:
        if row["runtime"] in ("ik", "nariq"):
            os.environ["LLAMA_DIR"] = os.environ["IK_LLAMA_DIR" if row["runtime"] == "ik" else "NARIQ_DIR"]
        os.environ["LLAMA_SERVER_ARGS"] = speed_b.NO_MMAP[row["runtime"]]
        if row["runtime"] in speed_b.FIT_ARGS:
            os.environ["LLAMA_FIT_ARGS"] = speed_b.FIT_ARGS[row["runtime"]]
    label = f"prefreeze3-{how.split()[0]}-{row['runtime']}"
    try:
        srv = G.Server("llama", model, label)
    except Exception as e:
        print(f"{how:<12} {row['runtime']:<6} FAILED to start: {e}"); continue
    try:
        d = srv.chat("What is the capital of France? Answer with just the city name.", 400)
        txt = json.dumps(d)
        print(f"{how:<12} {row['runtime']:<6} served; answer field={str(d.get('answer') or d.get('content') or '')[:40]!r}; "
              f"'Paris' in reply={'Paris' in txt}; inline think={'<think>' in str(d.get('answer') or d.get('content') or '')}; "
              f"offloaded={speed_b.offloaded(label)}; args={os.environ.get('LLAMA_SERVER_ARGS','')!r} fit={os.environ.get('LLAMA_FIT_ARGS','-fit off')!r}")
    finally:
        srv.proc.terminate(); srv.proc.wait()
