#!/usr/bin/env python3
"""Imitate a 16 GB Mac for a served MLXL3 model: pin memory until only <A> GiB is available, then load the model
and send prompts of rising size.

  pressure_server.py <engine_binary> <available_gib>[,<available_gib>...] <model_dir> [<model_dir> ...]

"Available" = free + file-cache pages after the ballast is pinned. A clean 16 GB Mac has roughly 12 to 13 GiB.
Per prompt size: seconds to read the prompt, decode speed, the server's peak footprint, and how much swap and
compressed memory grew system-wide. Not imitated: the smaller Mac's GPU memory cap, slower chip and SSD.
"""
import json, os, re, subprocess, sys, threading, time, urllib.request
from pathlib import Path
import evallib as E
HERE = Path(__file__).resolve().parent; PAGE = 16384
eng = Path(sys.argv[1]).resolve(); levels = [float(x) for x in sys.argv[2].split(",")]; models = sys.argv[3:]
SIZES = [600, 8000, 33000]
env = dict(os.environ, MLXL3_ALLOCATOR_CACHE_MIB="512", MLXL3_REASONING_EFFORT="medium")
text = E.WIKI.read_text(encoding="utf-8")
def vm():
    out = subprocess.run(["vm_stat"], capture_output=True, text=True).stdout
    g = lambda k: int(re.search(rf"{k}:\s+(\d+)", out).group(1)) * PAGE / E.GIB
    swap = subprocess.run(["sysctl", "-n", "vm.swapusage"], capture_output=True, text=True).stdout
    return {"avail": g("Pages free") + g("File-backed pages"), "compressed": g("Pages occupied by compressor"),
            "swap": float(re.search(r"used = ([0-9.]+)M", swap).group(1)) / 1024}
def serve(model, port=8870):
    model = str(Path(model).resolve()); rows = []
    p = subprocess.Popen([str(eng), "serve", model, "--port", str(port), "--context-length", "40000"], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, env=env)
    peak = {"v": 0.0}; stop = [False]
    def tree():
        kids = subprocess.run(["pgrep", "-P", str(p.pid)], capture_output=True, text=True).stdout.split(); t = 0.0
        for x in [p.pid] + [int(k) for k in kids]:
            try: t += E.footprint(x)["footprint_gib"]
            except OSError: pass
        return t
    low = {"v": 1e9}
    def watch():
        while not stop[0]:
            peak["v"] = max(peak["v"], tree()); low["v"] = min(low["v"], vm()["avail"]); time.sleep(0.25)
    threading.Thread(target=watch, daemon=True).start()
    def call(prompt, n):
        b = json.dumps({"model": model, "messages": [{"role": "user", "content": prompt}], "max_tokens": n, "temperature": 0}).encode()
        t = time.time(); r = json.load(urllib.request.urlopen(urllib.request.Request(f"http://127.0.0.1:{port}/v1/chat/completions", b, {"Content-Type": "application/json"}), timeout=3600))
        return time.time() - t, r["usage"]
    try:
        t0 = time.time(); ok = False
        for _ in range(900):
            if p.poll() is not None: break
            try: urllib.request.urlopen(f"http://127.0.0.1:{port}/ready", timeout=2); ok = True; break
            except Exception: time.sleep(1)
        if not ok: return [{"error": "server did not become ready"}]
        load_s = round(time.time() - t0, 1)
        for n in SIZES:
            v0 = vm(); peak["v"] = 0.0; low["v"] = 1e9
            prompt = text[: int(n * 4.4)] + "\n\nSummarize the text above in five sentences."
            try:
                ta, ua = call(prompt, 1); tb, ub = call(prompt, 200)
                v1 = vm(); time.sleep(1)
                rows.append({"prompt_tokens": ub["prompt_tokens"], "read_prompt_s": round(ta, 1), "decode_tok_s": round((ub["completion_tokens"] - 1) / max(tb - 0.0, 0.01), 1) if ub["completion_tokens"] > 20 else None,
                             "second_call_s": round(tb, 1), "reply_tokens": ub["completion_tokens"], "server_peak_gib": round(peak["v"], 2), "swap_growth_gib": round(v1["swap"] - v0["swap"], 2),
                             "compressed_growth_gib": round(v1["compressed"] - v0["compressed"], 2), "available_after_gib": round(v1["avail"], 1), "available_lowest_gib": round(low["v"], 1), "load_s": load_s})
            except Exception as exc:
                rows.append({"prompt_tokens_target": n, "error": str(exc)[-200:]}); break
        return rows
    finally:
        stop[0] = True; p.terminate(); p.wait(); subprocess.run(["pkill", "-f", f"{eng.name} bridge"]); time.sleep(6)
out = []
for target in levels:
    v = vm(); size = v["avail"] - target
    b = None
    if target > 0:
        if size < 1: print(f"skip {target}: only {v['avail']:.1f} GiB available"); continue
        b = subprocess.Popen([sys.executable, str(HERE / "ballast.py"), f"{size:.2f}", "5400"], stdout=subprocess.PIPE, text=True)
        line = b.stdout.readline().strip()
        if not line.startswith("READY"): print("ballast failed:", line); continue
        time.sleep(3)
    try:
        v = vm(); level = {"available_target_gib": target or None, "available_measured_gib": round(v["avail"], 1), "swap_before_gib": round(v["swap"], 2), "models": {}}
        print(json.dumps({k: x for k, x in level.items() if k != "models"}), flush=True)
        for m in models:
            rows = serve(m); level["models"][Path(m).name] = rows
            for r in rows: print(json.dumps({"model": Path(m).name, **r}), flush=True)
        out.append(level)
    finally:
        if b: b.kill(); b.wait(); time.sleep(8)
(E.RAW_DIR / (os.environ.get("PRESSURE_OUT") or "pressure_server.json")).write_text(json.dumps(out, indent=1))
