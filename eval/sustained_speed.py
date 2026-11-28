#!/usr/bin/env python3
"""Does MLXL3 server decode speed decay under sustained load?

  sustained_speed.py <engine_binary> <model_dir> <recorded_lm_calls.jsonl>... [--minutes 12] [--env K=V]

Replays recorded chat requests (varied 4k-17k token prompts) one after another against a freshly started server.
Per request: one call with max_tokens 1 (prompt cost), then the same prompt with max_tokens 400. Decode rate is the
extra tokens over the extra seconds. Prints the median rate per 2-minute bucket.
"""
import json, os, statistics, subprocess, sys, time, urllib.request
from pathlib import Path
args = sys.argv[1:]; minutes = 12; env = dict(os.environ)
while "--minutes" in args: i = args.index("--minutes"); minutes = float(args[i + 1]); del args[i:i + 2]
while "--env" in args: i = args.index("--env"); k, v = args[i + 1].split("=", 1); env[k] = v; del args[i:i + 2]
eng, model, logs = Path(args[0]).resolve(), str(Path(args[1]).resolve()), args[2:]
reqs = []
for f in logs:
    for line in open(f):
        ms = [{"role": m["role"], "content": m["content"]} for m in json.loads(line)["input"]["messages"]]
        ms[-1]["content"] += "\n\nFirst write a detailed plan of at least 300 words, then act."
        reqs.append(ms)
port = 8820
def call(ms, n):
    b = json.dumps({"model": model, "messages": ms, "max_tokens": n, "temperature": 1.0, "top_k": 20}).encode()
    t = time.time(); r = json.load(urllib.request.urlopen(urllib.request.Request(f"http://127.0.0.1:{port}/v1/chat/completions", b, {"Content-Type": "application/json"}), timeout=1800))
    return time.time() - t, r["usage"]
p = subprocess.Popen([str(eng), "serve", model, "--port", str(port), "--context-length", "65536"], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, env=env)
rows = []
try:
    for _ in range(300):
        try: urllib.request.urlopen(f"http://127.0.0.1:{port}/ready", timeout=2); break
        except Exception: time.sleep(1)
    t0 = time.time(); i = 0
    while time.time() - t0 < minutes * 60:
        ms = reqs[i % len(reqs)]; i += 1
        ta, ua = call(ms, 1); tb, ub = call(ms, 400)
        if ub["completion_tokens"] >= 200 and tb > ta:
            rows.append(((time.time() - t0) / 60, (ub["completion_tokens"] - 1) / (tb - ta), ub["prompt_tokens"]))
finally:
    p.terminate(); p.wait(); subprocess.run(["pkill", "-f", f"{eng.name} bridge"]); time.sleep(5)
buckets = {}
for m, r, _ in rows: buckets.setdefault(int(m // 2) * 2, []).append(r)
print(json.dumps({"engine": str(eng.parent.name), "model": Path(model).name, "requests": len(rows),
                  "median_tok_s_by_2min": {f"{k}-{k+2}": round(statistics.median(v), 1) for k, v in sorted(buckets.items())}}), flush=True)
