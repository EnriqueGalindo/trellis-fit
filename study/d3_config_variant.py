#!/usr/bin/env python3
"""Test D3 of study/PROTOCOL.md: give a Qwen 3.5-family checkpoint the config layout of Qwen3.5-122B-A10B.

  d3_config_variant.py SRC_DIR DST_DIR

Copies SRC_DIR to DST_DIR (weights hard-linked, so no extra disk) and rewrites DST_DIR/config.json the way the
122B checkpoint is laid out, which MLXL3 rejected in Stage 2:

  - partial_rotary_factor appears only under rope_parameters, not at the top of text_config;
  - text_config has no tie_word_embeddings key.

Nothing else changes, so any engine that loads SRC_DIR should load DST_DIR. Whether it does, and what it takes
to make it, is the task.
"""

import json
import os
import shutil
import sys
from pathlib import Path


def rewrite(cfg: dict) -> dict:
    text = cfg.get("text_config", cfg)
    prf = text.pop("partial_rotary_factor", None)
    if prf is None:
        prf = cfg.pop("partial_rotary_factor", None)
    rope = text.setdefault("rope_parameters", {})
    if prf is not None:
        rope["partial_rotary_factor"] = prf
    if "rope_theta" in text and "rope_theta" not in rope:
        rope["rope_theta"] = text.pop("rope_theta")
    text.pop("tie_word_embeddings", None)
    return cfg


def main() -> int:
    if len(sys.argv) != 3:
        print(__doc__)
        return 2
    src, dst = Path(sys.argv[1]), Path(sys.argv[2])
    if dst.exists():
        raise SystemExit(f"{dst} exists")
    shutil.copytree(src, dst, copy_function=os.link)
    cfg_path = dst / "config.json"
    cfg_path.unlink()  # hard link: replace, do not edit the source's file
    cfg = rewrite(json.loads((src / "config.json").read_text()))
    cfg_path.write_text(json.dumps(cfg, indent=2) + "\n")
    print(f"{dst}: config rewritten to the 122B layout")
    return 0


if __name__ == "__main__":
    sys.exit(main())
