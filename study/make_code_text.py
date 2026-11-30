#!/usr/bin/env python3
"""Test A's second text: a fixed sample of Python source, for KL on code.

  make_code_text.py [--out eval/code.test.raw]

Concatenates a fixed list of standard-library modules from the running Python, each preceded by a
`# file: <name>` line. The Python version and the SHA-256 of the result are printed; every machine that
scores this text must produce the same hash (the evaluation also checks the token hash).
"""
import argparse
import hashlib
import sys
import sysconfig
from pathlib import Path

MODULES = ["argparse.py", "dataclasses.py", "functools.py", "textwrap.py", "heapq.py", "bisect.py",
           "json/decoder.py", "json/encoder.py", "collections/__init__.py", "string.py", "shlex.py", "fnmatch.py"]


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", type=Path, default=Path(__file__).resolve().parent.parent / "eval" / "code.test.raw")
    a = ap.parse_args()
    lib = Path(sysconfig.get_paths()["stdlib"])
    parts = [f"# file: {m}\n{(lib / m).read_text(encoding='utf-8')}" for m in MODULES]
    text = "\n\n".join(parts)
    a.out.write_text(text, encoding="utf-8")
    print(f"Python {sys.version.split()[0]}, {len(text):,} characters -> {a.out}")
    print("sha256", hashlib.sha256(text.encode()).hexdigest())
    return 0


if __name__ == "__main__":
    sys.exit(main())
