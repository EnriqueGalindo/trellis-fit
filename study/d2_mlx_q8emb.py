"""Test D, task D2 (MLX): store the embedding table of a published MLX quant at 8 bits.

Written by Claude for test D. Every other tensor is kept byte for byte: only the shard that holds the embedding is
rewritten, and every other file is copied. mlx_lm.load is not used to write, because it drops the vision tower.

    python3 study/d2_mlx_q8emb.py SRC DST            convert, then check
    python3 study/d2_mlx_q8emb.py --check SRC DST    check only

The check compares raw tensor bytes on the CPU. A first version compared with mx.array_equal on the GPU and reported
a difference in a shard whose file was identical to the published one (same SHA-256), so it is not used.
"""
import json
import shutil
import sys
from pathlib import Path

import mlx.core as mx

EMB = "language_model.model.embed_tokens"
BITS, GROUP = 8, 64


def header(path):
    with open(path, "rb") as f:
        n = int.from_bytes(f.read(8), "little")
        h = json.loads(f.read(n))
    h.pop("__metadata__", None)
    return h, 8 + n


def same_bytes(fa, fb, a0, b0, size, chunk=1 << 26):
    fa.seek(a0)
    fb.seek(b0)
    while size:
        k = min(chunk, size)
        if fa.read(k) != fb.read(k):
            return False
        size -= k
    return True


def check(src, dst):
    """Every tensor except the embedding has the same dtype, shape and bytes as in SRC."""
    index = json.loads((dst / "model.safetensors.index.json").read_text())
    for name in sorted(set(index["weight_map"].values())):
        (ha, oa), (hb, ob) = header(src / name), header(dst / name)
        assert ha.keys() == hb.keys(), name
        with open(src / name, "rb") as fa, open(dst / name, "rb") as fb:
            for k, ta in ha.items():
                if k.startswith(EMB + "."):
                    continue
                tb = hb[k]
                (a0, a1), (b0, b1) = ta["data_offsets"], tb["data_offsets"]
                assert ta["dtype"] == tb["dtype"] and ta["shape"] == tb["shape"] and a1 - a0 == b1 - b0, k
                assert same_bytes(fa, fb, oa + a0, ob + b0, a1 - a0), k
    emb = header(dst / index["weight_map"][f"{EMB}.weight"])[0][f"{EMB}.weight"]
    print(f"check passed: all tensors but {EMB} identical; {EMB}.weight is {emb['dtype']} {emb['shape']}")


def convert(src, dst):
    if dst.exists():
        sys.exit(f"{dst} already exists")
    shutil.copytree(src, dst, ignore=shutil.ignore_patterns(".cache"))
    index_path = dst / "model.safetensors.index.json"
    index = json.loads(index_path.read_text())
    shard = index["weight_map"][f"{EMB}.weight"]
    tensors, meta = mx.load(str(src / shard), return_metadata=True)
    q = json.loads((src / "config.json").read_text())["quantization"]
    w = mx.dequantize(tensors[f"{EMB}.weight"], tensors[f"{EMB}.scales"], tensors[f"{EMB}.biases"],
                      group_size=q["group_size"], bits=q["bits"])
    old = sum(tensors[f"{EMB}.{k}"].nbytes for k in ("weight", "scales", "biases"))
    tensors[f"{EMB}.weight"], tensors[f"{EMB}.scales"], tensors[f"{EMB}.biases"] = mx.quantize(
        w, group_size=GROUP, bits=BITS)
    new = sum(tensors[f"{EMB}.{k}"].nbytes for k in ("weight", "scales", "biases"))
    mx.save_safetensors(str(dst / shard), tensors, metadata=meta)
    index["metadata"]["total_size"] += new - old
    index_path.write_text(json.dumps(index, indent=4))
    config = json.loads((dst / "config.json").read_text())
    for key in ("quantization", "quantization_config"):
        if key in config:
            config[key][EMB] = {"group_size": GROUP, "bits": BITS, "mode": q.get("mode", "affine")}
    (dst / "config.json").write_text(json.dumps(config, indent=4))
    print(f"{EMB}: {q['bits']}-bit -> {BITS}-bit, {old / 2**30:.2f} -> {new / 2**30:.2f} GiB")


if __name__ == "__main__":
    args = sys.argv[1:]
    only_check = args[:1] == ["--check"]
    src, dst = (Path(a) for a in args[only_check:])
    if not only_check:
        convert(src, dst)
    check(src, dst)
