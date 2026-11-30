#!/usr/bin/env python3
"""Test E1 of study/PROTOCOL.md: how close each engine gets to the Mac's limits.

  headroom.py probe [--out study/results/e1_device_<host>.json]
      On the Mac, with mlx installed: measured memory bandwidth (GB/s, streaming read of a 4 GiB array)
      and fp16 matrix-multiply throughput (TFLOPS, 8192 x 8192). Run with nothing else open, three times;
      the best of each is kept.

  headroom.py compute RESULT.json [...] --params 27.2e9 [--device study/results/e1_device_<host>.json]
                      [--embed-gib FILE=GiB ...] [--out study/results/e1_headroom.json]
      From run_eval.py result files of a dense model: the bytes each engine reads per generated token,
      the effective bandwidth that implies, and the effective prefill TFLOPS. Then, per bit-width group,
      the headroom of MLXL3: the best other engine's figure divided by MLXL3's.

Bytes read per generated token = weight bytes minus the embedding table (one row of it is read per token,
the rest is not). The embedding size is read from the file (safetensors header, or GGUF through the `gguf`
package that ships with llama.cpp) unless --embed-gib gives it. Attention and KV-cache reads are ignored, so
the figures are measured at short context (the 512-token speed test). Dense models only: a mixture-of-experts
model reads only its active experts, which this script does not model.
"""

from __future__ import annotations

import argparse
import json
import platform
import struct
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
GIB = 1024 ** 3
EMBED_NAMES = ("embed_tokens.weight", "token_embd.weight", "wte.weight")


def probe(out: Path | None) -> None:
    import mlx.core as mx

    def best(f, reps=10):
        f()  # warm up
        ts = []
        for _ in range(reps):
            t0 = time.perf_counter()
            f()
            ts.append(time.perf_counter() - t0)
        return min(ts)

    n = 4 * GIB // 4
    a = mx.random.uniform(shape=(n,), dtype=mx.float32)
    mx.eval(a)
    t = best(lambda: mx.eval(mx.sum(a)))
    bw = 4 * GIB / t / 1e9

    m = 8192
    x = mx.random.normal((m, m)).astype(mx.float16)
    y = mx.random.normal((m, m)).astype(mx.float16)
    mx.eval(x, y)
    t = best(lambda: mx.eval(x @ y))
    tflops = 2 * m ** 3 / t / 1e12

    info = mx.device_info() if hasattr(mx, "device_info") else {}
    res = {"host": platform.node(), "machine": info.get("device_name") or platform.machine(),
           "memory_gib": round(info.get("memory_size", 0) / GIB, 1),
           "read_bandwidth_gbs": round(bw, 1), "fp16_matmul_tflops": round(tflops, 2),
           "mlx": getattr(mx, "__version__", "?"), "at": time.strftime("%Y-%m-%d %H:%M:%S")}
    out = out or HERE / "results" / f"e1_device_{platform.node().split('.')[0]}.json"
    if out.exists():  # keep the best of repeated probes
        old = json.loads(out.read_text())
        res["read_bandwidth_gbs"] = max(res["read_bandwidth_gbs"], old.get("read_bandwidth_gbs", 0))
        res["fp16_matmul_tflops"] = max(res["fp16_matmul_tflops"], old.get("fp16_matmul_tflops", 0))
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(res, indent=1) + "\n")
    print(json.dumps(res, indent=1))


def safetensors_embed_bytes(model_dir: Path) -> int | None:
    total = 0
    for f in sorted(model_dir.glob("*.safetensors")):
        with f.open("rb") as fh:
            (n,) = struct.unpack("<Q", fh.read(8))
            header = json.loads(fh.read(n))
        for name, t in header.items():
            if name != "__metadata__" and name.endswith(EMBED_NAMES) and "vision" not in name:
                total += t["data_offsets"][1] - t["data_offsets"][0]
    return total or None


def gguf_embed_bytes(path: Path) -> int | None:
    try:
        import gguf  # from llama.cpp's gguf-py
    except ImportError:
        return None
    r = gguf.GGUFReader(str(path))
    return sum(int(t.n_bytes) for t in r.tensors if t.name == "token_embd.weight") or None


def embed_bytes(model: str, result_name: str, overrides: dict[str, float]) -> int | None:
    # The longest matching key wins, matched against the result file name and the model path.
    for key in sorted(overrides, key=len, reverse=True):
        if key in result_name or key in model:
            return int(overrides[key] * GIB)
    p = Path(model)
    if p.is_dir():
        return safetensors_embed_bytes(p)
    if p.suffix == ".gguf" and p.exists():
        return gguf_embed_bytes(p)
    return None


def bits_group(bpw: float) -> str:
    return "~2" if bpw < 2.75 else "~3" if bpw < 3.75 else "~4" if bpw < 5 else "~6" if bpw < 7 else "~8"


def compute(files: list[Path], params: float, device: Path | None, overrides: dict[str, float], out: Path) -> None:
    dev = json.loads(device.read_text()) if device else None
    rows = []
    for f in files:
        d = json.loads(f.read_text())
        speed = d.get("speed") or {}
        if not speed.get("decode_tps"):
            print(f"skip {f.name}: no speed section", file=sys.stderr)
            continue
        w = d["weights_gib"] * GIB
        e = embed_bytes(d["model"], f.name, overrides)
        if e is None:
            print(f"skip {f.name}: embedding size unknown (give --embed-gib)", file=sys.stderr)
            continue
        per_token = w - e
        bpw = per_token * 8 / params
        row = {"file": f.name, "runtime": d["runtime"], "bpw_read": round(bpw, 2), "group": bits_group(bpw),
               "gib_read_per_token": round(per_token / GIB, 2), "decode_tps": speed["decode_tps"],
               "decode_gbs": round(per_token * speed["decode_tps"] / 1e9, 1),
               "prefill_tps": speed.get("prefill_tps"),
               "prefill_tflops": round(2 * params * speed["prefill_tps"] / 1e12, 2) if speed.get("prefill_tps") else None}
        if dev:
            row["decode_share_of_bandwidth"] = round(row["decode_gbs"] / dev["read_bandwidth_gbs"], 3)
            if row["prefill_tflops"]:
                row["prefill_share_of_matmul"] = round(row["prefill_tflops"] / dev["fp16_matmul_tflops"], 3)
        rows.append(row)
        print(f"{f.name:<60} {row['runtime']:<8} {row['bpw_read']:>5} bpw  {row['decode_tps']:>6} tok/s  "
              f"{row['decode_gbs']:>6} GB/s  prefill {row['prefill_tflops']} TFLOPS")

    groups = {}
    for g in sorted({r["group"] for r in rows}):
        rs = [r for r in rows if r["group"] == g]
        mine = [r for r in rs if r["runtime"] == "mlxl3"]
        other = [r for r in rs if r["runtime"] != "mlxl3"]
        if not mine or not other:
            continue
        m_dec = max(r["decode_gbs"] for r in mine)
        o_dec = max(r["decode_gbs"] for r in other)
        m_pre = max((r["prefill_tflops"] or 0) for r in mine)
        o_pre = max((r["prefill_tflops"] or 0) for r in other)
        groups[g] = {"decode_headroom": round(o_dec / m_dec, 2),
                     "prefill_headroom": round(o_pre / m_pre, 2) if m_pre else None}
        if dev:
            groups[g]["mlxl3_decode_share_of_bandwidth"] = round(m_dec / dev["read_bandwidth_gbs"], 3)
            groups[g]["roofline_headroom"] = round(dev["read_bandwidth_gbs"] / m_dec, 2)
    res = {"params": params, "device": dev, "rows": rows, "headroom_by_group": groups}
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(res, indent=1) + "\n")
    print(json.dumps(groups, indent=1))


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    p = sub.add_parser("probe")
    p.add_argument("--out", type=Path)
    c = sub.add_parser("compute")
    c.add_argument("files", nargs="+", type=Path)
    c.add_argument("--params", type=float, required=True, help="non-embedding parameter count")
    c.add_argument("--device", type=Path)
    c.add_argument("--embed-gib", nargs="*", default=[], help="FILE_SUBSTRING=GiB overrides")
    c.add_argument("--out", type=Path, default=HERE / "results" / "e1_headroom.json")
    a = ap.parse_args()
    if a.cmd == "probe":
        probe(a.out)
    else:
        ov = {k: float(v) for k, v in (x.split("=", 1) for x in a.embed_gib)}
        compute(a.files, a.params, a.device, ov, a.out)
    return 0


if __name__ == "__main__":
    sys.exit(main())
