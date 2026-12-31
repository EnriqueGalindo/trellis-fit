#!/usr/bin/env python3
"""Multi-turn prefix-caching follow-up benchmark (study/PROTOCOL_WARM.md).

Keeps study/speed_b.py and study/results/b_speed.jsonl untouched. Writes session records to
study/results/b_warm_speed.jsonl.

Usage:
  python3 study/speed_b_warm.py run [--machine m3ultra] [--variant baseline|thinking_on|cache_cap_8g]
      [--only ID,...] [--reps 3] [--cooldown 30] [--no-warmup] [--skip-done] [--no-cold-t2]
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import platform
import random
import re
import shlex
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

OUT = HERE / "results" / "b_warm_speed.jsonl"
CTX = 40960
GEN_BASE = 256
GEN_THINK = 1024
PRIMARY_ROWS = ["mlx-4bit", "gguf-IQ3_XXS", "gsq-IQ3_S", "nariq-3.0", "ik-IQ3_KS", "exl3-3.00"]

NO_MMAP = {
    "llama": "--load-mode none -fa on -ctk f16 -ctv f16 -b 2048 -ub 512",
    "nariq": "--load-mode none -fa on -ctk f16 -ctv f16 -b 2048 -ub 512",
    "ik": "--no-mmap -fa on -ctk f16 -ctv f16 -b 2048 -ub 512 --jinja",
}
FIT_ARGS = {"ik": ""}


def sha16(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8", "replace")).hexdigest()[:16]


def offloaded(label: str) -> str | None:
    import task_gate as G

    try:
        text = (G.LOGS / f"gate_server_{label}.log").read_text(errors="replace")
    except OSError:
        return None
    m = re.search(r"offloaded (\d+)/(\d+) layers to GPU", text)
    return f"{m.group(1)}/{m.group(2)}" if m else None


def thermal() -> str:
    for cmd in (
        ["sudo", "-n", "powermetrics", "-i", "200", "-n", "1", "--samplers", "thermal"],
        ["pmset", "-g", "therm"],
    ):
        try:
            out = subprocess.run(cmd, capture_output=True, text=True, timeout=20).stdout
        except Exception:  # noqa: BLE001
            continue
        for line in out.splitlines():
            if "pressure level" in line.lower() or "warning level" in line.lower():
                return line.strip()
    return "unknown"


def descendant_pids(root_pid: int) -> list[int]:
    """Return root_pid plus all live descendant PIDs (best effort via ps)."""
    try:
        out = subprocess.run(
            ["ps", "-eo", "pid=,ppid="], capture_output=True, text=True, timeout=5
        ).stdout
    except Exception:  # noqa: BLE001
        return [root_pid]
    children: dict[int, list[int]] = {}
    for line in out.splitlines():
        parts = line.split()
        if len(parts) != 2:
            continue
        try:
            pid, ppid = int(parts[0]), int(parts[1])
        except ValueError:
            continue
        children.setdefault(ppid, []).append(pid)
    seen = []
    stack = [root_pid]
    visited = set()
    while stack:
        p = stack.pop()
        if p in visited:
            continue
        visited.add(p)
        seen.append(p)
        stack.extend(children.get(p, ()))
    return seen


def tree_footprint_gib(root_pid: int) -> tuple[float, float, int]:
    """Return (instant_sum_gib, lifetime_max_sum_gib, counted_pids) across root_pid and descendants."""
    import evallib as E

    pids = descendant_pids(root_pid)
    total = 0.0
    total_max = 0.0
    counted = 0
    for pid in pids:
        try:
            f = E.footprint(pid)
            total += f["footprint_gib"]
            total_max += f["peak_footprint_gib"]
            counted += 1
        except OSError:
            continue
    return total, total_max, counted


def thinking_off_body(runtime: str) -> dict:
    if runtime == "mlxl3":
        return {"reasoning_effort": "none"}
    return {"chat_template_kwargs": {"enable_thinking": False}}


def load_rows(only: str | None) -> list[dict]:
    man = json.loads((HERE / "a_manifest.json").read_text())
    by_id = {r["id"]: r for r in man["rows"]}
    models = (ROOT / man["models_dir"]).resolve()
    ids = [i.strip() for i in only.split(",") if i.strip()] if only else list(PRIMARY_ROWS)
    out = []
    for rid in ids:
        if rid not in by_id:
            raise SystemExit(f"unknown row id: {rid}")
        r = dict(by_id[rid])
        r["abs_path"] = str(models / r["path"])
        out.append(r)
    return out


def build_slices() -> dict:
    """Build deterministic non-overlapping WikiText-2 word slices for Turns 1-8 + canonical reply."""
    import evallib as E

    words = E.WIKI.read_text(encoding="utf-8").split()
    # In b_speed.jsonl, 24,000 words yielded 29,692 tokens (~0.808 words/token).
    # Keep Turn 1 around 30k, deltas around 500 or 1,500, Turn 6 around 35k, all non-overlapping.
    need = {
        "doc1_a": 6000,
        "doc1_b": 12000,
        "doc1_c": 6200,
        "t2": 390,
        "t3": 1200,
        "t4": 390,
        "t5": 1200,
        "doc6": 28200,
        "t7": 390,
        "canon": 200,
    }
    total_need = sum(need.values())
    if len(words) < total_need:
        raise ValueError(f"wiki.test.raw has {len(words)} words, need {total_need}")
    pos = 0
    s = {}
    for k, n in need.items():
        s[k] = " ".join(words[pos : pos + n])
        pos += n
    s["canon_reply"] = (
        "Summary of the provided excerpt: The passage covers historical events, institutional "
        "developments, and biographical records drawn from reference entries. Key themes include "
        "shifts in regional administration, technical milestones across transport and engineering, "
        "and archival notes preserved across multiple decades. Several figures referenced in the "
        "document held overlapping appointments before transitioning to later civic or academic "
        "roles. In addition, the text catalogues chronological sequences including construction "
        "timelines, publication dates, and geographic relocations that connect otherwise separate "
        "sections. Noticeable details include specific proper nouns, dates, and quoted remarks "
        "that anchor each sub-section. Overall, the excerpt functions as a factual compilation "
        "suitable for targeted lookup, verification of named entities, and cross-referencing "
        "between earlier and later paragraphs without speculative interpretation. "
        f"Supporting context note: {s['canon']}"
    )
    return s


def make_session_spec(slices: dict, seed: int, session_idx: int) -> dict:
    rng = random.Random(seed + session_idx * 1009)
    nonce1 = rng.randrange(10**12)
    nonce2 = rng.randrange(10**12)
    code_a = f"{rng.randrange(100000, 999999)}"
    code_b = f"{rng.randrange(100000, 999999)}"
    doc1 = (
        f"{slices['doc1_a']}\n\n"
        f"Reference note alpha: the archive code for sector north is {code_a}.\n\n"
        f"{slices['doc1_b']}\n\n"
        f"Reference note beta: the archive code for sector south is {code_b}.\n\n"
        f"{slices['doc1_c']}"
    )
    t1_user = (
        f"[{nonce1}]\n{doc1}\n\n"
        "Summarize the main sections of the text above in concise factual bullet points."
    )
    canon = slices["canon_reply"]
    t2_user = (
        f"Additional note:\n{slices['t2']}\n\n"
        "Add two concise bullet points summarizing the additional note above."
    )
    t3_user = (
        f"Tool output excerpt:\n{slices['t3']}\n\n"
        "List three key factual items from the tool output excerpt above."
    )
    t4_user = (
        f"Context update:\n{slices['t4']}\n\n"
        "What is the exact 6-digit archive code for sector north mentioned earlier in the "
        "document? Include the 6-digit number explicitly, then note one detail from the update."
    )
    t5_user = (
        f"Tool output excerpt:\n{slices['t5']}\n\n"
        "Summarize the key factual items from this second tool output excerpt."
    )
    t6_user = (
        f"[{nonce2}]\n{slices['doc6']}\n\n"
        "Summarize the main sections of the text above in concise factual bullet points."
    )
    t7_user = (
        f"Branch check note:\n{slices['t7']}\n\n"
        "What is the exact 6-digit archive code for sector south mentioned earlier in the "
        "document? Include the 6-digit number explicitly, then briefly summarize the branch note."
    )
    t8_user = (
        f"[{nonce1}]\n{doc1}\n\n"
        "State both 6-digit archive codes (sector north and sector south) from the text above, "
        "separated by a space."
    )
    m_base = [{"role": "user", "content": t1_user}]
    m_t2 = m_base + [{"role": "assistant", "content": canon}, {"role": "user", "content": t2_user}]
    m_t3 = m_t2 + [{"role": "assistant", "content": canon}, {"role": "user", "content": t3_user}]
    m_t4 = m_t3 + [{"role": "assistant", "content": canon}, {"role": "user", "content": t4_user}]
    m_t5 = m_t4 + [{"role": "assistant", "content": canon}, {"role": "user", "content": t5_user}]
    m_t6 = [{"role": "user", "content": t6_user}]
    m_t7 = m_base + [{"role": "assistant", "content": canon}, {"role": "user", "content": t7_user}]
    m_t8 = [{"role": "user", "content": t8_user}]
    turns = [
        {"turn_idx": 1, "messages": m_base, "expected_delta_tokens": 30000, "nonce_sha": sha16(t1_user[:64]), "needles": []},
        {"turn_idx": 2, "messages": m_t2, "expected_delta_tokens": 756, "nonce_sha": sha16(t1_user[:64]), "needles": []},
        {"turn_idx": 3, "messages": m_t3, "expected_delta_tokens": 1756, "nonce_sha": sha16(t1_user[:64]), "needles": []},
        {"turn_idx": 4, "messages": m_t4, "expected_delta_tokens": 756, "nonce_sha": sha16(t1_user[:64]), "needles": [code_a]},
        {"turn_idx": 5, "messages": m_t5, "expected_delta_tokens": 1756, "nonce_sha": sha16(t1_user[:64]), "needles": []},
        {"turn_idx": 6, "messages": m_t6, "expected_delta_tokens": 35000, "nonce_sha": sha16(t6_user[:64]), "needles": []},
        {"turn_idx": 7, "messages": m_t7, "expected_delta_tokens": 756, "nonce_sha": sha16(t1_user[:64]), "needles": [code_b]},
        {"turn_idx": 8, "messages": m_t8, "expected_delta_tokens": 50, "nonce_sha": sha16(t1_user[:64]), "needles": [code_a, code_b]},
    ]
    return {"nonce1": nonce1, "nonce2": nonce2, "code_a": code_a, "code_b": code_b, "turns": turns}


def stream_chat(
    port: int,
    model_id: str,
    messages: list[dict],
    max_tokens: int,
    extra: dict,
    usage_option: bool = True,
) -> dict:
    body: dict = {
        "model": model_id,
        "messages": messages,
        "max_tokens": max_tokens,
        "temperature": 0,
        "stream": True,
        **extra,
    }
    if usage_option:
        body["stream_options"] = {"include_usage": True}
    req = urllib.request.Request(
        f"http://127.0.0.1:{port}/v1/chat/completions",
        data=json.dumps(body).encode("utf-8"),
        headers={"Content-Type": "application/json"},
    )
    t0 = time.perf_counter()
    first = last = None
    chunks = 0
    usage: dict = {}
    timings: dict = {}
    finish_reason = None
    content_parts: list[str] = []
    reasoning_parts: list[str] = []
    try:
        r = urllib.request.urlopen(req, timeout=3600)
    except urllib.error.HTTPError as exc:
        err_body = exc.read().decode("utf-8", "replace")[:300]
        if exc.code == 400 and usage_option and "stream_options" in err_body.lower():
            return stream_chat(port, model_id, messages, max_tokens, extra, usage_option=False)
        raise RuntimeError(f"HTTP {exc.code}: {err_body}") from exc
    with r:
        for raw in r:
            line = raw.decode("utf-8", "replace").strip()
            if not line.startswith("data:") or line == "data: [DONE]":
                continue
            d = json.loads(line[5:])
            if d.get("usage"):
                usage = d["usage"]
            if d.get("timings"):
                timings = d["timings"]
            choice = (d.get("choices") or [{}])[0]
            if choice.get("finish_reason") is not None:
                finish_reason = choice["finish_reason"]
            delta = choice.get("delta") or {}
            c_txt = delta.get("content") or ""
            r_txt = delta.get("reasoning_content") or delta.get("reasoning") or ""
            if c_txt or r_txt:
                now = time.perf_counter()
                first = first or now
                last = now
                chunks += 1
                if c_txt:
                    content_parts.append(c_txt)
                if r_txt:
                    reasoning_parts.append(r_txt)
    t_end = time.perf_counter()
    content = "".join(content_parts)
    reasoning = "".join(reasoning_parts)
    raw_all = reasoning + content
    if "<think>" in content:
        closed_think = "</think>" in content
    elif reasoning:
        closed_think = bool(content.strip())
    else:
        closed_think = True
    n_gen = usage.get("completion_tokens") or chunks
    n_prompt = usage.get("prompt_tokens")
    ptd = usage.get("prompt_tokens_details") or {}
    cached_tokens = ptd.get("cached_tokens") if "cached_tokens" in ptd else None
    cache_n = timings.get("cache_n") if isinstance(timings, dict) else None
    ttft = (first or t_end) - t0
    total_s = t_end - t0
    decode_tps = round((n_gen - 1) / (last - first), 2) if first and last and last > first and n_gen > 1 else None
    return {
        "prompt_tokens": n_prompt,
        "cached_tokens": cached_tokens,
        "cache_n": cache_n,
        "usage_available": bool(usage_option and usage),
        "gen_tokens": n_gen,
        "finish_reason": finish_reason,
        "closed_think": closed_think,
        "ttft_s": round(ttft, 3),
        "decode_tps": decode_tps,
        "turn_total_s": round(total_s, 3),
        "content_len": len(content),
        "reasoning_len": len(reasoning),
        "output_sha256": sha16(raw_all),
        "content_text": content,
        "reasoning_text": reasoning,
    }


def start_server(row: dict, label: str, extra_mlx_args: list[str] | None = None):
    """Start engine server matching speed_b.py / task_gate.py flags."""
    import task_gate as G

    G.CTX = CTX
    runtime = row["runtime"]
    orig_llama_dir = os.environ.get("LLAMA_DIR")
    orig_fit = os.environ.get("LLAMA_FIT_ARGS")
    orig_args = os.environ.get("LLAMA_SERVER_ARGS")
    os.environ.setdefault("MLXL3_ALLOCATOR_CACHE_MIB", "512")

    srv_runtime = runtime
    if runtime in ("ik", "nariq"):
        os.environ["LLAMA_DIR"] = os.environ["IK_LLAMA_DIR" if runtime == "ik" else "NARIQ_DIR"]
        srv_runtime = "llama"
    if runtime in NO_MMAP:
        os.environ["LLAMA_SERVER_ARGS"] = NO_MMAP[runtime]
    if runtime in FIT_ARGS:
        os.environ["LLAMA_FIT_ARGS"] = FIT_ARGS[runtime]

    if runtime == "mlx" and extra_mlx_args:
        # Start mlx_lm server directly so --prompt-cache-bytes matches cache_cap_8g variant cleanly.
        port = G.free_port()
        cmd = [
            sys.executable,
            "-m",
            "mlx_lm",
            "server",
            "--model",
            row["abs_path"],
            "--port",
            str(port),
            *extra_mlx_args,
        ]
        G.LOGS.mkdir(parents=True, exist_ok=True)
        proc = subprocess.Popen(
            cmd,
            stdout=open(G.LOGS / f"gate_server_{label}.log", "w"),
            stderr=subprocess.STDOUT,
            stdin=subprocess.DEVNULL,
        )
        t0 = time.time()
        while time.time() - t0 < 900:
            if proc.poll() is not None:
                raise RuntimeError(f"mlx server exited {proc.returncode}; see gate_server_{label}.log")
            try:
                with urllib.request.urlopen(f"http://127.0.0.1:{port}/v1/models", timeout=3) as r:
                    if r.status == 200:
                        break
            except Exception:  # noqa: BLE001
                time.sleep(0.5)
        else:
            proc.terminate()
            raise TimeoutError("mlx server not ready")

        class _Srv:
            pass

        srv = _Srv()
        srv.proc = proc
        srv.port = port
        srv.model_id = row["abs_path"]
        srv.cmd_desc = " ".join(shlex.quote(x) for x in cmd)
    else:
        srv = G.Server(srv_runtime, row["abs_path"], label)
        srv.cmd_desc = f"G.Server({srv_runtime}, args={os.environ.get('LLAMA_SERVER_ARGS')}, fit={os.environ.get('LLAMA_FIT_ARGS')})"

    def restore_env():
        for key, val in (
            ("LLAMA_DIR", orig_llama_dir),
            ("LLAMA_FIT_ARGS", orig_fit),
            ("LLAMA_SERVER_ARGS", orig_args),
        ):
            if val is None:
                os.environ.pop(key, None)
            else:
                os.environ[key] = val

    return srv, restore_env


def run_with_monitor(srv, fn):
    peak = [0.0]
    peak_life = [0.0]
    max_pids = [0]
    stop = threading.Event()

    def sample():
        while not stop.is_set():
            try:
                gib, gib_max, cnt = tree_footprint_gib(srv.proc.pid)
                if gib > peak[0]:
                    peak[0] = gib
                if gib_max > peak_life[0]:
                    peak_life[0] = gib_max
                if cnt > max_pids[0]:
                    max_pids[0] = cnt
            except Exception:  # noqa: BLE001
                pass
            stop.wait(0.5)

    t = threading.Thread(target=sample, daemon=True)
    t.start()
    try:
        out = fn()
    finally:
        stop.set()
        t.join(timeout=5)
    return out, round(peak[0], 2), round(peak_life[0], 2), max_pids[0]


def stop_server(srv, restore_env):
    try:
        srv.proc.terminate()
        try:
            srv.proc.wait(timeout=30)
        except subprocess.TimeoutExpired:
            srv.proc.kill()
            srv.proc.wait(timeout=10)
    finally:
        restore_env()


def append_jsonl(path: Path, obj: dict):
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf-8") as f:
        f.write(json.dumps(obj) + "\n")


def run_baseline(a, row: dict, slices: dict):
    machine = a.machine or platform.node()
    extra_mlx = ["--prompt-cache-bytes", "8589934592"] if a.variant == "cache_cap_8g" and row["runtime"] == "mlx" else None
    cache_flags = (
        {"prompt_cache_bytes": 8589934592, "prompt_cache_size": 10}
        if extra_mlx
        else (
            {"prompt_cache_bytes": None, "prompt_cache_size": 10}
            if row["runtime"] == "mlx"
            else (
                {"cache_prompt": True, "ctx_checkpoints": 32, "checkpoint_min_step": 8192, "cache_ram_mib": 8192}
                if row["runtime"] in ("llama", "nariq")
                else (
                    {"ctx_checkpoints": 32, "ctx_checkpoints_interval": 512, "cache_ram_mib": 8192}
                    if row["runtime"] == "ik"
                    else {"prompt_cache": "PromptCache::Qwen (single checkpoint)", "allocator_cache_mib": os.environ.get("MLXL3_ALLOCATOR_CACHE_MIB", "512")}
                )
            )
        )
    )
    sessions = ([] if a.no_warmup else [(-1, True)]) + [(i, False) for i in range(a.reps)]
    cold_t2_ref = None
    extra = thinking_off_body(row["runtime"])

    for sess_idx, is_warmup in sessions:
        spec = make_session_spec(slices, seed=20261231, session_idx=(100 if is_warmup else sess_idx))
        label = f"BW-{a.variant}-{row['id']}-{'w' if is_warmup else sess_idx}"
        print(f"== {label}: cooling down {a.cooldown}s", flush=True)
        time.sleep(a.cooldown)
        th_before = thermal()
        at_start = time.strftime("%Y-%m-%d %H:%M:%S")
        t_load0 = time.perf_counter()
        srv = None
        restore_env = lambda: None
        rec = {
            "id": row["id"],
            "runtime": row["runtime"],
            "variant": a.variant,
            "machine": machine,
            "host": platform.node(),
            "session_idx": sess_idx,
            "is_warmup": is_warmup,
            "at_start": at_start,
            "cache_flags": cache_flags,
            "thermal_before": th_before,
            "turns": [],
            "error": None,
        }
        try:
            srv, restore_env = start_server(row, label, extra_mlx_args=extra_mlx)
            rec["load_s"] = round(time.perf_counter() - t_load0, 1)
            rec["server_args"] = srv.cmd_desc
            loaded_gib, _, _ = tree_footprint_gib(srv.proc.pid)
            rec["loaded_gib"] = round(loaded_gib, 2)

            def do_turns():
                t_out = []
                for tspec in spec["turns"]:
                    res = stream_chat(srv.port, srv.model_id, tspec["messages"], GEN_BASE, extra)
                    exp_d = tspec["expected_delta_tokens"]
                    content_txt = res.pop("content_text")
                    res.pop("reasoning_text")
                    needles = tspec["needles"]
                    needle_hit = all(c in content_txt for c in needles) if needles else None
                    rec_t = {
                        "turn_idx": tspec["turn_idx"],
                        "nonce_sha256": tspec["nonce_sha"],
                        "expected_delta_tokens": exp_d,
                        "delta_prefill_tps": round(exp_d / res["ttft_s"], 1) if res["ttft_s"] else None,
                        "needle_expected": needles,
                        "needle_hit": needle_hit,
                        **res,
                    }
                    t_out.append(rec_t)
                    print(
                        f"   T{tspec['turn_idx']}: prompt={res['prompt_tokens']} cached={res['cached_tokens']} "
                        f"cache_n={res['cache_n']} ttft={res['ttft_s']}s dec={res['decode_tps']} "
                        f"gen={res['gen_tokens']} needle={needle_hit}",
                        flush=True,
                    )
                return t_out

            turns_res, peak_gib, peak_life_gib, max_pids = run_with_monitor(srv, do_turns)
            rec["turns"] = turns_res
            rec["per_session_peak_gib"] = peak_gib
            rec["per_session_lifetime_max_sum_gib"] = peak_life_gib
            rec["pid_tree_max_pids"] = max_pids
            rec["offloaded_layers"] = offloaded(label)
            if sess_idx == 0 and not is_warmup:
                cold_t2_ref = spec["turns"][1]["messages"]
                t2_sha = turns_res[1]["output_sha256"]
        except Exception as exc:  # noqa: BLE001
            rec["error"] = f"{type(exc).__name__}: {exc}"
            print(f"   ERROR: {rec['error']}", flush=True)
        finally:
            if srv is not None:
                stop_server(srv, restore_env)
            rec["thermal_after"] = thermal()
            rec["at_end"] = time.strftime("%Y-%m-%d %H:%M:%S")
            append_jsonl(OUT, rec)

    # Cold-vs-warm Turn 2 greedy equivalence check on measured session 0
    if cold_t2_ref is not None and not a.no_cold_t2 and a.variant == "baseline":
        label = f"BW-coldt2-{row['id']}"
        print(f"== {label}: cooling down {a.cooldown}s (cold-vs-warm Turn 2 greedy check)", flush=True)
        time.sleep(a.cooldown)
        srv = None
        restore_env = lambda: None
        crec = {
            "id": row["id"],
            "runtime": row["runtime"],
            "variant": "cold_t2_check",
            "machine": machine,
            "host": platform.node(),
            "session_idx": 0,
            "is_warmup": False,
            "at_start": time.strftime("%Y-%m-%d %H:%M:%S"),
            "warm_t2_output_sha256": t2_sha,
            "error": None,
        }
        try:
            srv, restore_env = start_server(row, label)
            res = stream_chat(srv.port, srv.model_id, cold_t2_ref, GEN_BASE, extra)
            res.pop("content_text")
            res.pop("reasoning_text")
            crec["turn"] = res
            crec["exact_match_warm_t2"] = res["output_sha256"] == t2_sha
            print(
                f"   cold T2: ttft={res['ttft_s']}s sha={res['output_sha256']} "
                f"match_warm={crec['exact_match_warm_t2']}",
                flush=True,
            )
        except Exception as exc:  # noqa: BLE001
            crec["error"] = f"{type(exc).__name__}: {exc}"
            print(f"   ERROR: {crec['error']}", flush=True)
        finally:
            if srv is not None:
                stop_server(srv, restore_env)
            crec["at_end"] = time.strftime("%Y-%m-%d %H:%M:%S")
            append_jsonl(OUT, crec)


def run_thinking_on(a, row: dict, slices: dict):
    """Sensitivity run: thinking ON (max_tokens=1024), real self-generated Turn 1 reply fed back verbatim."""
    machine = a.machine or platform.node()
    spec = make_session_spec(slices, seed=20261231, session_idx=0)
    for preserve in (True, False):
        label = f"BW-think-p{int(preserve)}-{row['id']}"
        print(f"== {label}: cooling down {a.cooldown}s", flush=True)
        time.sleep(a.cooldown)
        extra = {} if preserve else {"chat_template_kwargs": {"preserve_thinking": False}}
        srv = None
        restore_env = lambda: None
        rec = {
            "id": row["id"],
            "runtime": row["runtime"],
            "variant": f"thinking_on_preserve_{int(preserve)}",
            "machine": machine,
            "host": platform.node(),
            "session_idx": 0,
            "is_warmup": False,
            "at_start": time.strftime("%Y-%m-%d %H:%M:%S"),
            "turns": [],
            "error": None,
        }
        try:
            srv, restore_env = start_server(row, label)

            def do_two():
                r1 = stream_chat(srv.port, srv.model_id, spec["turns"][0]["messages"], GEN_THINK, extra)
                c1, think1 = r1.pop("content_text"), r1.pop("reasoning_text")
                asst = {"role": "assistant", "content": c1}
                if think1:
                    asst["reasoning_content"] = think1
                m2 = spec["turns"][0]["messages"] + [
                    asst,
                    {"role": "user", "content": "Add two concise bullet points about the opening paragraph."},
                ]
                r2 = stream_chat(srv.port, srv.model_id, m2, GEN_THINK, extra)
                r2.pop("content_text")
                r2.pop("reasoning_text")
                return [{"turn_idx": 1, **r1}, {"turn_idx": 2, **r2}]

            turns_res, peak_gib, peak_life_gib, max_pids = run_with_monitor(srv, do_two)
            rec["turns"] = turns_res
            rec["per_session_peak_gib"] = peak_gib
            rec["per_session_lifetime_max_sum_gib"] = peak_life_gib
            rec["pid_tree_max_pids"] = max_pids
            rec["offloaded_layers"] = offloaded(label)
            for t in turns_res:
                print(
                    f"   T{t['turn_idx']}: prompt={t['prompt_tokens']} cached={t['cached_tokens']} "
                    f"cache_n={t['cache_n']} ttft={t['ttft_s']}s finish={t['finish_reason']} "
                    f"closed_think={t['closed_think']} rlen={t['reasoning_len']} clen={t['content_len']}",
                    flush=True,
                )
        except Exception as exc:  # noqa: BLE001
            rec["error"] = f"{type(exc).__name__}: {exc}"
            print(f"   ERROR: {rec['error']}", flush=True)
        finally:
            if srv is not None:
                stop_server(srv, restore_env)
            rec["at_end"] = time.strftime("%Y-%m-%d %H:%M:%S")
            append_jsonl(OUT, rec)


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("step", choices=("run",))
    ap.add_argument("--machine", choices=("air", "m5max", "m3ultra", "studio"), default="m3ultra")
    ap.add_argument("--variant", choices=("baseline", "thinking_on", "cache_cap_8g"), default="baseline")
    ap.add_argument("--only")
    ap.add_argument("--reps", type=int, default=3)
    ap.add_argument("--cooldown", type=int, default=30)
    ap.add_argument("--no-warmup", action="store_true")
    ap.add_argument("--no-cold-t2", action="store_true")
    ap.add_argument("--skip-done", action="store_true")
    ap.add_argument("--out", type=Path)
    a = ap.parse_args()
    global OUT
    OUT = a.out or OUT

    done = set()
    if a.skip_done and OUT.exists():
        for line in OUT.read_text().splitlines():
            r = json.loads(line)
            if r.get("variant") == a.variant and r.get("machine") == a.machine and not r.get("is_warmup") and not r.get("error"):
                if r.get("session_idx", -1) >= a.reps - 1:
                    done.add(r["id"])

    slices = build_slices()
    for row in load_rows(a.only):
        if row["id"] in done:
            print(f"-- {row['id']}: already done for {a.variant}")
            continue
        if not Path(row["abs_path"]).exists():
            print(f"-- {row['id']}: missing model at {row['abs_path']}")
            continue
        if a.variant == "thinking_on":
            run_thinking_on(a, row, slices)
        else:
            run_baseline(a, row, slices)
    return 0


if __name__ == "__main__":
    sys.exit(main())
