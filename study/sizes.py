#!/usr/bin/env python3
"""Bytes an engine reads for text generation, by tensor name (test A's size axis).

  sizes.py local PATH [PATH ...]                    a safetensors directory or a .gguf file (split parts found)
  sizes.py remote REPO[@REVISION][:FILE] [...]      the same from Hugging Face, reading only file headers
  sizes.py params REPO[@REVISION]                   text-generation parameters, excluding the input embedding

Counted: every tensor except the vision or audio tower and multi-token-prediction (MTP / "nextn") heads, which
none of the engines load for plain text generation. File bytes are not used: they include those tensors, which
in the EXL3 files of Qwen 3.5-family models are about 0.9 GiB (review R1 M1, R2 M2).

Reported per file: text_gib (the size axis), embed_gib (the input embedding table, read one row per token),
excluded_gib and the names of the excluded groups. Standard library only.
"""

from __future__ import annotations

import json
import re
import struct
import sys
import urllib.request
from pathlib import Path

GIB = 1024 ** 3
EXCLUDE = re.compile(r"(^|\.)(visual|vision_tower|vision_model|vision|mm_projector|multi_modal_projector|"
                     r"audio_tower|audio)(\.|$)|(^|\.)mtp(\.|$)|nextn|^mtp_", re.I)
EMBED = re.compile(r"(embed_tokens\.(weight|q8|q8_scale)|token_embd\.(weight|band\d+\.\w+)|wte\.weight)$")  # q8: eval/embed_q8.py
HF = "https://huggingface.co"


# ---------------------------------------------------------------- readers
class Local:
    def __init__(self, path: Path):
        self.path, self.size = path, path.stat().st_size

    def read(self, start: int, n: int) -> bytes:
        with self.path.open("rb") as f:
            f.seek(start)
            return f.read(n)


class Remote:
    def __init__(self, url: str, size: int):
        self.url, self.size = url, size

    def read(self, start: int, n: int) -> bytes:
        req = urllib.request.Request(self.url, headers={"Range": f"bytes={start}-{start + n - 1}"})
        with urllib.request.urlopen(req, timeout=120) as r:
            return r.read()


def safetensors_tensors(src) -> dict[str, tuple[int, list[int]]]:
    (n,) = struct.unpack("<Q", src.read(0, 8))
    header = json.loads(src.read(8, n))
    return {k: (v["data_offsets"][1] - v["data_offsets"][0], v["shape"])
            for k, v in header.items() if k != "__metadata__"}


class _Buf:
    """Sequential reader over a growing prefix of a GGUF file."""

    def __init__(self, src, chunk=8 << 20):
        self.src, self.pos, self.buf, self.chunk = src, 0, b"", chunk

    def take(self, n: int) -> bytes:
        while self.pos + n > len(self.buf):
            self.buf += self.src.read(len(self.buf), self.chunk)
        out = self.buf[self.pos:self.pos + n]
        self.pos += n
        return out

    def u32(self): return struct.unpack("<I", self.take(4))[0]
    def u64(self): return struct.unpack("<Q", self.take(8))[0]
    def s(self): return self.take(self.u64()).decode("utf-8", "replace")


_SCALAR = {0: 1, 1: 1, 2: 2, 3: 2, 4: 4, 5: 4, 6: 4, 7: 1, 10: 8, 11: 8, 12: 8}


def _skip_value(b: _Buf, t: int):
    if t in _SCALAR:
        return b.take(_SCALAR[t])
    if t == 8:
        return b.s()
    if t == 9:
        et, n = b.u32(), b.u64()
        if et in _SCALAR:
            return b.take(_SCALAR[et] * n)
        return [_skip_value(b, et) for _ in range(n)]
    raise ValueError(f"unknown GGUF value type {t}")


def gguf_tensors(src) -> dict[str, tuple[int, list[int]]]:
    b = _Buf(src)
    if b.take(4) != b"GGUF":
        raise ValueError("not a GGUF file")
    b.u32()  # version
    n_tensors, n_kv = b.u64(), b.u64()
    align = 32
    for _ in range(n_kv):
        key, t = b.s(), b.u32()
        v = _skip_value(b, t)
        if key == "general.alignment" and isinstance(v, bytes):
            align = struct.unpack("<I", v)[0]
    infos = []
    for _ in range(n_tensors):
        name, nd = b.s(), b.u32()
        dims = [b.u64() for _ in range(nd)]
        b.u32()  # ggml type
        infos.append((name, dims, b.u64()))
    data_start = (b.pos + align - 1) // align * align
    infos.sort(key=lambda x: x[2])
    out = {}
    for i, (name, dims, off) in enumerate(infos):
        end = infos[i + 1][2] if i + 1 < len(infos) else src.size - data_start
        out[name] = (end - off, dims)
    return out


def mtp_blocks(names) -> set[str]:
    """GGUF stores the multi-token-prediction layer as an ordinary block (blk.N.attn_*, blk.N.ffn_*) next to its
    nextn.* tensors. Any block that has nextn tensors is the MTP block, and all of it is left out, as EXL3's mtp.*
    tensors are (fixed 2026-12-04: only the nextn.* tensors were excluded before, about 0.2 GiB on Qwen3.8-27B)."""
    return {m.group(1) for n in names for m in [re.match(r"(blk\.\d+\.)nextn\.", n)] if m}


def summarize(tensors: dict[str, tuple[int, list[int]]]) -> dict:
    text = embed = excl = 0
    groups = set()
    mtp = mtp_blocks(tensors)
    for name, (nbytes, _) in tensors.items():
        if EXCLUDE.search(name) or any(name.startswith(b) for b in mtp):
            excl += nbytes
            groups.add(re.split(r"[.]", name)[0] if not name.startswith("model.") else ".".join(name.split(".")[:2]))
            continue
        text += nbytes
        if EMBED.search(name):
            embed += nbytes
    return {"text_gib": round(text / GIB, 3), "embed_gib": round(embed / GIB, 3),
            "excluded_gib": round(excl / GIB, 3), "excluded_groups": sorted(groups)}


def merge(parts: list[dict]) -> dict:
    out = {"text_gib": 0.0, "embed_gib": 0.0, "excluded_gib": 0.0, "excluded_groups": set()}
    for p in parts:
        for k in ("text_gib", "embed_gib", "excluded_gib"):
            out[k] += p[k]
        out["excluded_groups"] |= set(p["excluded_groups"])
    out = {k: (round(v, 3) if isinstance(v, float) else sorted(v)) for k, v in out.items()}
    return out


# ---------------------------------------------------------------- entry points
def local(path: str) -> dict:
    p = Path(path)
    if p.is_dir():
        return merge([summarize(safetensors_tensors(Local(f))) for f in sorted(p.glob("*.safetensors"))])
    m = re.match(r"(.*)-\d{5}-of-(\d{5})\.gguf$", p.name)
    parts = sorted(p.parent.glob(f"{m.group(1)}-*-of-{m.group(2)}.gguf")) if m else [p]
    return merge([summarize(gguf_tensors(Local(f))) for f in parts])


def hf_files(repo: str, rev: str) -> list[dict]:
    with urllib.request.urlopen(f"{HF}/api/models/{repo}/tree/{rev}?recursive=true", timeout=120) as r:
        return [f for f in json.load(r) if f.get("type") == "file"]


def remote(spec: str) -> dict:
    """REPO[@REV][:FILE_OR_DIR_PREFIX]. Without FILE: every .safetensors file at that revision."""
    repo, _, rest = spec.partition("@") if "@" in spec.split(":")[0] else (spec.split(":")[0], "", "")
    if "@" in spec.split(":")[0]:
        rev, _, pick = rest.partition(":")
    else:
        rev, pick = "main", spec.partition(":")[2]
    files = hf_files(repo, rev)
    if pick:
        stem = re.sub(r"-\d{5}-of-\d{5}\.gguf$", "", pick)
        chosen = [f for f in files if f["path"] == pick or f["path"].startswith(stem) and f["path"].endswith(".gguf")]
    else:
        chosen = [f for f in files if f["path"].endswith(".safetensors")]
    if not chosen:
        raise SystemExit(f"{spec}: no matching files")
    parts = []
    for f in chosen:
        src = Remote(f"{HF}/{repo}/resolve/{rev}/{f['path']}", f["size"])
        parts.append(summarize(gguf_tensors(src) if f["path"].endswith(".gguf") else safetensors_tensors(src)))
    res = merge(parts)
    res["files"] = len(chosen)
    return res


def params(spec: str) -> dict:
    repo, _, rev = spec.partition("@")
    files = [f for f in hf_files(repo, rev or "main") if f["path"].endswith(".safetensors")]
    total = embed = excl = 0
    for f in files:
        src = Remote(f"{HF}/{repo}/resolve/{rev or 'main'}/{f['path']}", f["size"])
        for name, (_, shape) in safetensors_tensors(src).items():
            n = 1
            for d in shape:
                n *= d
            if EXCLUDE.search(name):
                excl += n
            elif EMBED.search(name):
                embed += n
            else:
                total += n
    return {"params_text_non_embedding": total, "params_embedding": embed, "params_excluded": excl}


def main() -> int:
    if len(sys.argv) < 3 or sys.argv[1] not in ("local", "remote", "params"):
        print(__doc__)
        return 2
    fn = {"local": local, "remote": remote, "params": params}[sys.argv[1]]
    for spec in sys.argv[2:]:
        print(json.dumps({"spec": spec, **fn(spec)}))
    return 0


if __name__ == "__main__":
    sys.exit(main())
