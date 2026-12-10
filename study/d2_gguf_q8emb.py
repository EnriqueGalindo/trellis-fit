"""Test D, task D2 (llama.cpp): store the token embedding of a published GGUF at Q8_0.

Written by Claude for test D, after llama-quantize COPY ignored --token-embedding-type. Every metadata key and every
other tensor is copied as published; token_embd.weight is dequantized and quantized again to Q8_0 with gguf-py.
The copy follows gguf-py's own scripts/gguf_new_metadata.py. Ends with a check against SRC.

    python3 study/d2_gguf_q8emb.py SRC.gguf DST.gguf
"""
import sys
from pathlib import Path

import numpy as np

import gguf
from gguf.quants import dequantize, quantize

EMB = "token_embd.weight"
Q8 = gguf.GGMLQuantizationType.Q8_0
CHUNK = 4096  # rows of the embedding at a time, to keep memory low

src, dst = sys.argv[1], sys.argv[2]
if Path(dst).exists():
    sys.exit(f"{dst} already exists")

reader = gguf.GGUFReader(src, "r")
writer = gguf.GGUFWriter(dst, arch=reader.fields[gguf.Keys.General.ARCHITECTURE].contents(),
                         endianess=reader.endianess)
if gguf.Keys.General.ALIGNMENT in reader.fields:
    writer.data_alignment = reader.fields[gguf.Keys.General.ALIGNMENT].contents()

for field in reader.fields.values():
    if field.name == gguf.Keys.General.ARCHITECTURE or field.name.startswith("GGUF."):
        continue  # written by GGUFWriter itself
    vtype = field.types[0]
    sub = field.types[-1] if vtype == gguf.GGUFValueType.ARRAY else None
    writer.add_key_value(field.name, field.contents(), vtype, sub_type=sub)

data = {}
for t in reader.tensors:
    if t.name == EMB:
        rows = t.data  # (n_rows, bytes per row), uint8
        d = np.concatenate([quantize(dequantize(np.asarray(rows[i:i + CHUNK]), t.tensor_type), Q8)
                            for i in range(0, rows.shape[0], CHUNK)])
        print(f"{EMB}: {t.tensor_type.name} {t.n_bytes / 2**20:.1f} MiB -> Q8_0 {d.nbytes / 2**20:.1f} MiB")
    else:
        d = t.data
    data[t.name] = d
    writer.add_tensor_info(t.name, d.shape, d.dtype, d.nbytes, Q8 if t.name == EMB else t.tensor_type)

writer.write_header_to_file()
writer.write_kv_data_to_file()
writer.write_ti_data_to_file()
for t in reader.tensors:
    writer.write_tensor_data(data[t.name], tensor_endianess=reader.endianess)
writer.close()

# Check: same metadata, same tensors in the same order; every tensor but EMB has the same type and bytes.
out = gguf.GGUFReader(dst, "r")
keys = [k for k in reader.fields if not k.startswith("GGUF.")]
assert keys == [k for k in out.fields if not k.startswith("GGUF.")], "metadata keys differ"
for k in keys:
    assert reader.fields[k].contents() == out.fields[k].contents(), k
assert [t.name for t in reader.tensors] == [t.name for t in out.tensors], "tensor list differs"
for a, b in zip(reader.tensors, out.tensors):
    if a.name == EMB:
        assert b.tensor_type == Q8 and list(a.shape) == list(b.shape), EMB
        continue
    assert a.tensor_type == b.tensor_type and list(a.shape) == list(b.shape), a.name
    assert np.array_equal(a.data, b.data), a.name
print(f"check passed: {len(keys)} metadata keys and {len(reader.tensors) - 1} tensors identical; {EMB} is Q8_0")
