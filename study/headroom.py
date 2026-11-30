#!/usr/bin/env python3
"""Test E1 of study/PROTOCOL.md: how far MLXL3's decoding is from what the Mac can do (revised after review:
headroom against the machine's own limits, not against other engines; R1 M6, R2 M5).

  headroom.py probe [--out study/results/e1_device_<host>.json]
      On the Mac (mlx installed): streaming read bandwidth (GB/s), fp16 matmul throughput (TFLOPS), and 32-bit
      integer ALU throughput (Gop/s) from a Metal kernel doing multiply/xor/and/add rounds, the operation mix of
      trellis codebook decoding. Run with nothing else open; repeated runs keep the best of each.

  headroom.py compute --device study/results/e1_device_<host>.json [--speed study/results/b_speed.jsonl]
                      [--ops-per-weight 6] [--out study/results/e1_headroom.json]
      From test B's rows (decode at 1,000 tokens): bytes read per generated token (text tensors minus the
      embedding table, from the manifest), effective bandwidth, and its share of the probe's bandwidth, for every
      engine. Then for MLXL3:
        - scaling (descriptive): decode tok/s at EXL3 2.00 against 4.00 bpw. Bandwidth-bound decoding speeds up about
          2x when the bytes halve; a ratio at or below 1.25 means decoding is bound by arithmetic. It explains the
          headroom figure; it does not change condition 3, which always uses the lower of the two ceilings.
        - ceilings: bandwidth ceiling = probe bandwidth / bytes per token; ALU ceiling = probe integer rate /
          (ops per weight x parameters). --ops-per-weight is frozen at 10, counted from MLXL3's codeword decode
          (native/shaders/exl3.metal:8-20 at 4b095ea8): about 3 to extract the 16-bit state from the packed
          trellis, then mask, multiply, and, xor, shift, a half add of the two halves, and the multiply-add with the
          activation. A higher count lowers the arithmetic ceiling and so the headroom MLXL3 can claim, which is
          the conservative direction given the author's stake (round-two review, R1 N5 / R2).
        - headroom = min(the two ceilings) / measured tok/s. Condition 2 of the decision rule uses this number at
          about 3 bpw (the row nearest test A's anchor), and the scaling diagnostic decides how to read it.
"""

from __future__ import annotations

import argparse
import json
import platform
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
GIB = 1024 ** 3


def _best(f, reps=10):
    f()
    ts = []
    for _ in range(reps):
        t0 = time.perf_counter()
        f()
        ts.append(time.perf_counter() - t0)
    return min(ts)


def probe(out: Path | None) -> None:
    import mlx.core as mx

    n = 4 * GIB // 4
    a = mx.random.uniform(shape=(n,), dtype=mx.float32)
    mx.eval(a)
    bw = 4 * GIB / _best(lambda: mx.eval(mx.sum(a))) / 1e9

    m = 8192
    x = mx.random.normal((m, m)).astype(mx.float16)
    y = mx.random.normal((m, m)).astype(mx.float16)
    mx.eval(x, y)
    tflops = 2 * m ** 3 / _best(lambda: mx.eval(x @ y)) / 1e12

    rounds, threads = 4096, 1 << 22
    kern = mx.fast.metal_kernel(
        name="alu_probe", input_names=["seed"], output_names=["out"],
        source=f"""
        uint i = thread_position_in_grid.x;
        uint v = seed[0] ^ i;
        uint acc = 0;
        for (uint r = 0; r < {rounds}u; ++r) {{
            v = v * 0x83DCD12Du + 0x3B603B60u;   // multiply-add
            acc += (v & 0x8FFF8FFFu) ^ (v >> 7);  // and, shift, xor, add
        }}
        out[i] = acc;
        """)
    seed = mx.array([12345], dtype=mx.uint32)

    def run():
        mx.eval(kern(inputs=[seed], output_shapes=[(threads,)], output_dtypes=[mx.uint32],
                     grid=(threads, 1, 1), threadgroup=(256, 1, 1))[0])

    ops = threads * rounds * 6  # mul, add, and, shift, xor, add
    gops = ops / _best(run, reps=5) / 1e9

    info = mx.device_info() if hasattr(mx, "device_info") else {}
    res = {"host": platform.node(), "machine": info.get("device_name") or platform.machine(),
           "memory_gib": round(info.get("memory_size", 0) / GIB, 1),
           "read_bandwidth_gbs": round(bw, 1), "fp16_matmul_tflops": round(tflops, 2), "int_alu_gops": round(gops, 1),
           "mlx": getattr(mx, "__version__", "?"), "at": time.strftime("%Y-%m-%d %H:%M:%S")}
    out = out or HERE / "results" / f"e1_device_{platform.node().split('.')[0]}.json"
    if out.exists():
        old = json.loads(out.read_text())
        for k in ("read_bandwidth_gbs", "fp16_matmul_tflops", "int_alu_gops"):
            res[k] = max(res[k], old.get(k, 0))
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(res, indent=1) + "\n")
    print(json.dumps(res, indent=1))


def compute(device: Path, speed: Path, ops_per_weight: float, out: Path) -> None:
    dev = json.loads(device.read_text())
    man = json.loads((HERE / "a_manifest.json").read_text())
    params = man["params_non_embedding"]
    by_id = {r["id"]: r for r in man["rows"]}
    rows = []
    for line in speed.read_text().splitlines():
        b = json.loads(line)
        r = by_id.get(b["id"])
        d = (b.get("by_prompt") or {}).get("1000") or {}
        if not r or not d.get("decode_tps"):
            continue
        per_token = (r["text_gib"] - r.get("embed_gib", 0)) * GIB
        gbs = per_token * d["decode_tps"] / 1e9
        rows.append({"id": b["id"], "runtime": r["runtime"], "machine": b.get("machine"),
                     "bpw": round(per_token * 8 / params, 3),  # bits read per weight per token, embedding excluded
                     "gib_read_per_token": round(per_token / GIB, 2), "decode_tps": d["decode_tps"],
                     "decode_gbs": round(gbs, 1), "share_of_bandwidth": round(gbs / dev["read_bandwidth_gbs"], 3)})
    mine = {r["id"]: r for r in rows if r["runtime"] == "mlxl3"}
    res = {"device": dev, "ops_per_weight": ops_per_weight, "rows": rows}
    if "exl3-2.00" in mine and "exl3-4.00" in mine:
        ratio = mine["exl3-2.00"]["decode_tps"] / mine["exl3-4.00"]["decode_tps"]
        res["scaling_2_vs_4_bpw"] = {"ratio": round(ratio, 2),
                                     "reading": "bound by arithmetic" if ratio <= 1.25 else "bound by memory bandwidth"}
    target = min(mine.values(), key=lambda r: abs(r["bpw"] - 3.0)) if mine else None
    if target:
        bw_ceiling = dev["read_bandwidth_gbs"] * 1e9 / (target["gib_read_per_token"] * GIB)
        alu_ceiling = dev["int_alu_gops"] * 1e9 / (ops_per_weight * params)
        ceiling = min(bw_ceiling, alu_ceiling)
        res["condition_2"] = {"row": target["id"], "decode_tps": target["decode_tps"],
                              "bandwidth_ceiling_tps": round(bw_ceiling, 1), "alu_ceiling_tps": round(alu_ceiling, 1),
                              "headroom": round(ceiling / target["decode_tps"], 2),
                              "limited_by": "bandwidth" if bw_ceiling <= alu_ceiling else "arithmetic"}
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(res, indent=1) + "\n")
    for r in rows:
        print(f"{r['id']:<20} {r['runtime']:<7} {r['bpw']:>5} bpw {r['decode_tps']:>7} tok/s {r['decode_gbs']:>7} GB/s "
              f"({r['share_of_bandwidth']:.0%} of bandwidth)")
    print(json.dumps({k: res[k] for k in ("scaling_2_vs_4_bpw", "condition_2") if k in res}, indent=1))


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    p = sub.add_parser("probe")
    p.add_argument("--out", type=Path)
    c = sub.add_parser("compute")
    c.add_argument("--device", type=Path, required=True)
    c.add_argument("--speed", type=Path, default=HERE / "results" / "b_speed.jsonl")
    c.add_argument("--ops-per-weight", type=float, default=10.0)
    c.add_argument("--out", type=Path, default=HERE / "results" / "e1_headroom.json")
    a = ap.parse_args()
    if a.cmd == "probe":
        probe(a.out)
    else:
        compute(a.device, a.speed, a.ops_per_weight, a.out)
    return 0


if __name__ == "__main__":
    sys.exit(main())
