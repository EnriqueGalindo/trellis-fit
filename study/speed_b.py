#!/usr/bin/env python3
"""Test B of study/PROTOCOL.md: speed and memory through each engine's server.

  speed_b.py run [--machine air|m5max|m3ultra|studio] [--only ID,...] [--deciding] [--skip-done] [--cooldown 90] [--reps 3]
  speed_b.py deciding
  speed_b.py table

The rows the main-stack rule ranks on (`speed_b.py deciding`) run first: --deciding runs only those, --skip-done
leaves out rows this machine already has in the results file, so the rest can run over later nights.

Rows come from study/a_manifest.json (the ids in B_ROWS), plus the outer-loop pair (LFM2.5-1.2B in MLXL3 and in
mlx-lm, both about 4 bits; made with each stack's own converter, see test D). Each row:

  - one server per row, started the way task tests start it (eval/task_gate.py's Server), context 40,960;
    MLXL3 with MLXL3_ALLOCATOR_CACHE_MIB=512 unless already set;
  - for prompts of about 1,000, 8,000 and 32,000 tokens (WikiText-2 text, a unique number at the start so no
    engine can reuse a cached prefix): one warm-up, then --reps streamed requests of 256 tokens, greedy;
  - prefill tok/s = prompt tokens / time to first token; decode tok/s = (tokens - 1) / (last - first token);
  - the server's peak memory footprint over the row (sampled every 0.5 s), and its footprint after load;
  - a cool-down before each row (--cooldown seconds; use 180 on the Air, which has no fan), and thermal pressure
    recorded before and after;
  - llama.cpp-family servers with mmap off, so their memory is comparable with MLX engines;
  - agent_request_s: time for a 32,000-token prompt and a 1,000-token reply, from the 32k-prompt rates; this is
    what the main-stack rule ranks on.

Results go to study/results/b_speed.jsonl (one line per row, per machine); `table` prints them as Markdown.
"""

from __future__ import annotations

import argparse
import csv
import json
import os
import re
import platform
import random
import subprocess
import sys
import threading
import time
import urllib.error
import urllib.request
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
sys.path.insert(0, str(ROOT / "eval"))

OUT = HERE / "results" / "b_speed.jsonl"
PROMPT_TOKENS = (1000, 8000, 32000)
GEN = 256
B_ROWS = ["exl3-2.00", "gguf-IQ2_XXS", "mlx-2bit", "ik-IQ2_KT",
          "exl3-3.00", "gguf-IQ3_XXS", "gsq-IQ3_S", "mlx-3bit", "mlx-dwq-3", "ik-IQ3_KS", "nariq-3.0",
          "exl3-4.00", "gguf-Q4_K_M", "mlx-4bit", "ik-IQ4_KT",
          "exl3-6.00", "gguf-Q8_0", "mlx-8bit"]
# Main-stack step 3 (PROTOCOL.md, decision rule): each stack kept after step 1 (access) is ranked at its test B
# row whose WikiText KL is nearest the q3 anchor's. Test C kept llama.cpp (30 of 30) and mlx-lm (28); MLXL3 (9) is
# out. Each stack is identified by its runtime in the manifest, so ik_llama.cpp and the NariQ fork are not llama.cpp.
ANCHOR = "gguf-IQ3_XXS"
KEPT = {"llama.cpp": "llama", "mlx-lm": "mlx"}


def deciding_rows() -> dict[str, str]:
    """Stack -> the B row nearest the anchor's WikiText KL, from test A's per-row results (controls left out)."""
    with open(HERE / "results" / "test_a_quality_points.csv", newline="") as f:
        pts = {r["id"]: r for r in csv.DictReader(f)}
    target = float(pts[ANCHOR]["wiki"])
    out = {}
    for stack, runtime in KEPT.items():
        cands = [i for i in B_ROWS if i in pts and pts[i]["runtime"] == runtime and pts[i]["control"] != "True"]
        out[stack] = min(cands, key=lambda i: abs(float(pts[i]["wiki"]) - target))
    return out


# llama.cpp-family servers: weights resident (mmap off) so memory compares with MLX engines (review R1 M5), and the
# settings that change speed pinned, not left to each build's defaults (round-two review, R2 item 8): flash attention
# on, f16 KV cache, batch 2048 / micro-batch 512. Flag spellings differ between mainline and ik_llama.cpp.
# Checked by starting each server (pre-freeze checks, second pass): the NariQ fork follows mainline (--load-mode none;
# it rejects --no-mmap); ik_llama.cpp 9513b3d4 keeps --no-mmap, wants "-fa on" (a bare -fa is an error), has no
# -fit, and uses the model's own chat template only with --jinja (mainline and the fork do by default).
NO_MMAP = {"llama": "--load-mode none -fa on -ctk f16 -ctv f16 -b 2048 -ub 512",
           "nariq": "--load-mode none -fa on -ctk f16 -ctv f16 -b 2048 -ub 512",
           "ik": "--no-mmap -fa on -ctk f16 -ctv f16 -b 2048 -ub 512 --jinja"}
FIT_ARGS = {"ik": ""}  # engines without mainline's "-fit off"


def offloaded(label: str) -> str | None:
    """Layers on the GPU as the server log reports them ("66/66"), when it does. ik_llama.cpp prints the line;
    mainline prints it only with -v. Two older ik commits answered correctly with 0 layers on Metal
    (prefreeze_ik_metal_bisect.md), so a speed row without full offload is not a Metal measurement."""
    import task_gate as G
    try:
        text = (G.LOGS / f"gate_server_{label}.log").read_text(errors="replace")
    except OSError:
        return None
    m = re.search(r"offloaded (\d+)/(\d+) layers to GPU", text)
    return f"{m.group(1)}/{m.group(2)}" if m else None
OVERHEAD = [
    # Engine overhead on a tiny model. The formats differ (EXL3 vs MLX affine) and cannot be matched, so this is
    # reported as engine-plus-format overhead, not as Python against Rust alone (review R1 M5).
    {"id": "lfm2.5-1.2b-exl3-4", "runtime": "mlxl3", "path": "LFM2.5-1.2B-Instruct-exl3-4.0bpw", "machine": "air",
     "source": "self: MLXL3 Quantization Studio, 4 bpw", "text_gib": 0.8, "embed_gib": 0.0},
    {"id": "lfm2.5-1.2b-mlx-4", "runtime": "mlx", "path": "mlx/LFM2.5-1.2B-Instruct-4bit", "machine": "air",
     "source": "self: mlx_lm.convert -q --q-bits 4", "text_gib": 0.7, "embed_gib": 0.0},
]


def rows(machine: str | None, only: str | None, rows_file: Path | None = None, deciding: bool = False,
         skip_done: bool = False) -> list[dict]:
    if rows_file:  # test F and other studies pass their own rows: id, runtime, abs_path
        rs = json.loads(rows_file.read_text())
        if only:
            rs = [r for r in rs if r["id"] in set(only.split(","))]
        return rs
    man = json.loads((HERE / "a_manifest.json").read_text())
    by_id = {r["id"]: r for r in man["rows"]}
    first = list(deciding_rows().values())
    ids = first if deciding else first + [i for i in B_ROWS if i not in first]
    rs = [by_id[i] for i in ids] + ([] if deciding else OVERHEAD)
    models = (ROOT / man["models_dir"]).resolve()
    for r in rs:
        r["abs_path"] = str(models / r["path"])
    if machine in ("air", "m5max"):
        rs = [r for r in rs if r["machine"] == "air" or machine == "m5max"]
    if only:
        keep = set(only.split(","))
        rs = [r for r in rs if r["id"] in keep]
    if skip_done and OUT.exists():
        done = set()
        for line in OUT.read_text().splitlines():
            r = json.loads(line)
            if r["machine"] == (machine or platform.node()):
                done.add(r["id"])
        rs = [r for r in rs if r["id"] not in done]
    return rs


RNG = random.Random(20261130)  # seeded: the same prompts every run (review R1 minor 14)


def prompt_text(tokens: int) -> str:
    import evallib as E
    words = E.WIKI.read_text(encoding="utf-8").split()
    # about 0.75 words per token for English prose; the server reports the true count. A unique number at the
    # start stops any engine from reusing a cached prefix between requests.
    body = " ".join(words[: int(tokens * 0.75)])
    return f"[{RNG.randrange(10**12)}]\n{body}\n\nSummarize the text above in detail."


def thermal() -> str:
    """macOS thermal pressure ('Nominal' when cool). powermetrics needs sudo; without it, pmset's warning level."""
    for cmd in (["sudo", "-n", "powermetrics", "-i", "200", "-n", "1", "--samplers", "thermal"], ["pmset", "-g", "therm"]):
        try:
            out = subprocess.run(cmd, capture_output=True, text=True, timeout=20).stdout
        except Exception:  # noqa: BLE001
            continue
        for line in out.splitlines():
            if "pressure level" in line.lower() or "warning level" in line.lower():
                return line.strip()
    return "unknown"


def stream(port: int, model_id: str, prompt: str, extra: dict, usage_option: bool = True) -> dict:
    body = {"model": model_id, "messages": [{"role": "user", "content": prompt}], "max_tokens": GEN,
            "temperature": 0, "stream": True, **extra}
    if usage_option:
        body["stream_options"] = {"include_usage": True}
    req = urllib.request.Request(f"http://127.0.0.1:{port}/v1/chat/completions", data=json.dumps(body).encode(),
                                 headers={"Content-Type": "application/json"})
    t0 = time.perf_counter()
    first = last = None
    chunks, usage = 0, {}
    try:
        r = urllib.request.urlopen(req, timeout=3600)
    except urllib.error.HTTPError as exc:
        if exc.code == 400 and usage_option:  # a server that rejects stream_options: count chunks instead
            return stream(port, model_id, prompt, extra, usage_option=False)
        raise
    with r:
        for raw in r:
            line = raw.decode("utf-8", "replace").strip()
            if not line.startswith("data:") or line == "data: [DONE]":
                continue
            d = json.loads(line[5:])
            usage = d.get("usage") or usage
            delta = (d.get("choices") or [{}])[0].get("delta") or {}
            if delta.get("content") or delta.get("reasoning_content") or delta.get("reasoning"):
                now = time.perf_counter()
                first = first or now
                last = now
                chunks += 1
    n_gen = usage.get("completion_tokens") or chunks
    n_prompt = usage.get("prompt_tokens")
    ttft = (first or time.perf_counter()) - t0
    return {"prompt_tokens": n_prompt, "gen_tokens": n_gen, "ttft_s": round(ttft, 3),
            "prefill_tps": round(n_prompt / ttft, 1) if n_prompt and ttft else None,
            "decode_tps": round((n_gen - 1) / (last - first), 2) if first and last and last > first else None}


def median(xs):
    xs = sorted(x for x in xs if x is not None)
    return xs[len(xs) // 2] if xs else None


def run(a) -> int:
    import evallib as E
    import task_gate as G
    G.CTX = 40960
    os.environ.setdefault("MLXL3_ALLOCATOR_CACHE_MIB", "512")
    for row in rows(a.machine, a.only, a.rows_file, a.deciding, a.skip_done):
        if not Path(row["abs_path"]).exists():
            print(f"-- {row['id']}: not downloaded")
            continue
        env_saved = os.environ.get("LLAMA_DIR")
        runtime = row["runtime"]
        if runtime in ("ik", "nariq"):
            os.environ["LLAMA_DIR"] = os.environ["IK_LLAMA_DIR" if runtime == "ik" else "NARIQ_DIR"]
            runtime = "llama"
        print(f"== {row['id']}: cooling down {a.cooldown} s", flush=True)
        time.sleep(a.cooldown)
        if row["runtime"] in NO_MMAP:
            os.environ["LLAMA_SERVER_ARGS"] = NO_MMAP[row["runtime"]]
        fit_saved = os.environ.get("LLAMA_FIT_ARGS")
        if row["runtime"] in FIT_ARGS:
            os.environ["LLAMA_FIT_ARGS"] = FIT_ARGS[row["runtime"]]
        thermal_before = thermal()
        t0 = time.perf_counter()
        srv = G.Server(runtime, row["abs_path"], f"B-{row['id']}")
        load_s = time.perf_counter() - t0
        peak = [0.0]
        stop = threading.Event()

        def sample():
            while not stop.is_set():
                try:
                    f = E.footprint(srv.proc.pid)
                    peak[0] = max(peak[0], f["footprint_gib"], f["peak_footprint_gib"])
                except Exception:  # noqa: BLE001
                    pass
                stop.wait(0.5)

        threading.Thread(target=sample, daemon=True).start()
        try:
            loaded = E.footprint(srv.proc.pid)["footprint_gib"]
            res = {"id": row["id"], "runtime": row["runtime"], "machine": a.machine or platform.node(),
                   "host": platform.node(), "load_s": round(load_s, 1), "loaded_gib": round(loaded, 2),
                   "allocator_cache_mib": os.environ.get("MLXL3_ALLOCATOR_CACHE_MIB") if runtime == "mlxl3" else None,
                   "by_prompt": {}}
            for n in PROMPT_TOKENS:
                stream(srv.port, srv.model_id, prompt_text(n), G.EXTRA)  # warm-up
                runs = [stream(srv.port, srv.model_id, prompt_text(n), G.EXTRA) for _ in range(a.reps)]
                res["by_prompt"][str(n)] = {
                    "prompt_tokens": median([r["prompt_tokens"] for r in runs]),
                    "prefill_tps": median([r["prefill_tps"] for r in runs]),
                    "decode_tps": median([r["decode_tps"] for r in runs]),
                    "ttft_s": median([r["ttft_s"] for r in runs]), "runs": runs}
                print(f"   {n:>6} tokens: prefill {res['by_prompt'][str(n)]['prefill_tps']} tok/s, "
                      f"decode {res['by_prompt'][str(n)]['decode_tps']} tok/s", flush=True)
            res["peak_gib"] = round(peak[0], 2)
            res["thermal_before"], res["thermal_after"] = thermal_before, thermal()
            res["llama_server_args"] = os.environ.get("LLAMA_SERVER_ARGS")
            res["offloaded_layers"] = offloaded(f"B-{row['id']}")
            if res["offloaded_layers"] and len(set(res["offloaded_layers"].split("/"))) != 1:
                print(f"   WARNING: only {res['offloaded_layers']} layers on the GPU; not a Metal measurement", flush=True)
            p32, d32 = res["by_prompt"]["32000"].get("prefill_tps"), res["by_prompt"]["32000"].get("decode_tps")
            # an agent-shaped request: 32,000-token prompt, 1,000-token reply (review R2 M9)
            res["agent_request_s"] = round(32000 / p32 + 1000 / d32, 1) if p32 and d32 else None
            res["at"] = time.strftime("%Y-%m-%d %H:%M:%S")
            OUT.parent.mkdir(parents=True, exist_ok=True)
            with OUT.open("a") as f:
                f.write(json.dumps(res) + "\n")
        finally:
            stop.set()
            srv.proc.terminate()
            srv.proc.wait()
            os.environ.pop("LLAMA_SERVER_ARGS", None)
            if fit_saved is None:
                os.environ.pop("LLAMA_FIT_ARGS", None)
            else:
                os.environ["LLAMA_FIT_ARGS"] = fit_saved
            if env_saved is None:
                os.environ.pop("LLAMA_DIR", None)
            else:
                os.environ["LLAMA_DIR"] = env_saved
    return 0


def table() -> int:
    if not OUT.exists():
        print("no results yet")
        return 0
    print("| Machine | Row | Engine | Loaded GiB | Peak GiB | Prefill 1k / 8k / 32k | Decode 1k / 8k / 32k | Agent request (s) | Thermal |")
    print("|---|---|---|---|---|---|---|---|---|")
    for line in OUT.read_text().splitlines():
        r = json.loads(line)
        bp = r["by_prompt"]
        pre = " / ".join(str(bp.get(str(n), {}).get("prefill_tps")) for n in PROMPT_TOKENS)
        dec = " / ".join(str(bp.get(str(n), {}).get("decode_tps")) for n in PROMPT_TOKENS)
        print(f"| {r['machine']} | {r['id']} | {r['runtime']} | {r['loaded_gib']} | {r.get('peak_gib')} | {pre} | {dec} | "
              f"{r.get('agent_request_s')} | {r.get('thermal_after')} |")
    return 0


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("step", choices=("run", "deciding", "table"))
    ap.add_argument("--machine", choices=("air", "m5max", "m3ultra", "studio"))
    ap.add_argument("--only")
    ap.add_argument("--deciding", action="store_true", help="run only the rows the main-stack rule ranks on")
    ap.add_argument("--skip-done", action="store_true", help="leave out rows this machine already has in --out")
    ap.add_argument("--rows-file", type=Path, help="JSON list of rows (id, runtime, abs_path) instead of B_ROWS")
    ap.add_argument("--out", type=Path, help="results file (default study/results/b_speed.jsonl)")
    ap.add_argument("--cooldown", type=int, default=90)
    ap.add_argument("--reps", type=int, default=3)
    a = ap.parse_args()
    global OUT
    OUT = a.out or OUT
    if a.step == "deciding":
        target = next(r for r in csv.DictReader(open(HERE / "results" / "test_a_quality_points.csv")) if r["id"] == ANCHOR)
        print(f"anchor {ANCHOR}: WikiText KL {float(target['wiki']):.4f}")
        for stack, rid in deciding_rows().items():
            print(f"  {stack}: {rid}")
        return 0
    return run(a) if a.step == "run" else table()


if __name__ == "__main__":
    sys.exit(main())
