#!/usr/bin/env python3
"""Process-tree memory footprint of an MLXL3 server by phase: mem_phases.py <engine_binary> <model_dir> [tokens,...]"""
import json, subprocess, sys, threading, time, urllib.request
from pathlib import Path
import evallib as E
eng, model = Path(sys.argv[1]).resolve(), str(Path(sys.argv[2]).resolve())
sizes = [int(x) for x in (sys.argv[3] if len(sys.argv) > 3 else "500,8000,32000").split(",")]
port = 8830
p = subprocess.Popen([str(eng), "serve", model, "--port", str(port), "--context-length", "65536"], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
cur = {"max": 0.0}; stop = False
def tree():
    kids = subprocess.run(["pgrep", "-P", str(p.pid)], capture_output=True, text=True).stdout.split()
    t = 0.0
    for x in [p.pid] + [int(k) for k in kids]:
        try: t += E.footprint(x)["footprint_gib"]
        except OSError: pass
    return t
def watch():
    while not stop:
        cur["max"] = max(cur["max"], tree()); time.sleep(0.25)
threading.Thread(target=watch, daemon=True).start()
def phase(name):
    time.sleep(1); print(json.dumps({"phase": name, "peak_gib": round(cur["max"], 2), "now_gib": round(tree(), 2)}), flush=True); cur["max"] = 0.0
text = E.WIKI.read_text(encoding="utf-8")
try:
    for _ in range(600):
        try: urllib.request.urlopen(f"http://127.0.0.1:{port}/ready", timeout=2); break
        except Exception: time.sleep(1)
    phase("load")
    for n in sizes:
        body = json.dumps({"model": model, "messages": [{"role": "user", "content": text[: int(n * 4.4)] + "\n\nSummarize the text above in three sentences."}], "max_tokens": 128, "temperature": 0}).encode()
        r = json.load(urllib.request.urlopen(urllib.request.Request(f"http://127.0.0.1:{port}/v1/chat/completions", body, {"Content-Type": "application/json"}), timeout=3600))
        phase(f"request with {r['usage']['prompt_tokens']} prompt tokens")
finally:
    stop = True; p.terminate(); p.wait(); subprocess.run(["pkill", "-f", f"{eng.name} bridge"])
