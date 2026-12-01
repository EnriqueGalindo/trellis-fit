#!/usr/bin/env python3
"""Test C of study/PROTOCOL.md: which recent models can each stack run on a Mac?

  access_audit.py select [--n 30] [--out study/access_list.csv]
      Build the model list from Hugging Face metadata only, by the fixed rule below.
      No engine is looked at in this step.

  access_audit.py check --engines DIR --mlxl3 DIR [--list ...] [--out study/results/access.csv]
      For each listed model: does each engine's source support the architecture, and when
      was the first GGUF, MLX and EXL3 quant published?
      DIR holds clones of llama.cpp, ik_llama.cpp and mlx-lm; --mlxl3 is a clone of MLXL3.

Selection rule (fixed before any engine is checked):
  1. The 1,000 most-liked text-generation repos on Hugging Face, at the time of the run.
  2. Created 2026-06-01 to 2026-11-30.
  3. Original releases only: no base_model tag naming another repo.
  4. Not a format repo: no gguf, mlx or exl3 tag, and no GGUF, MLX, FP8, NVFP4, AWQ, GPTQ, INT4,
     INT8 or EXL in the name.
  5. Not an abliterated, uncensored or heretic edit, and not a -Base checkpoint.
  6. Has a config with a model_type and a safetensors parameter count of at most 1,000 B
     (fits a 256 GB Mac at 2 bits).
  7. One repo per (author, model_type, parameter count to 3 figures): the most liked.
  8. The top N by likes.

Standard library only.
"""

from __future__ import annotations

import argparse
import csv
import json
import re
import subprocess
import sys
import time
import urllib.parse
import urllib.request
from datetime import datetime
from pathlib import Path

API = "https://huggingface.co/api/models"
WINDOW = ("2026-06-01", "2026-12-01")
MAX_PARAMS = 1.0e12
FORMAT_NAME = re.compile(r"GGUF|MLX|FP8|NVFP4|AWQ|GPTQ|INT4|INT8|EXL", re.I)
EDIT_NAME = re.compile(r"abliterat|uncensor|heretic|-Base\b", re.I)
FORMATS = ("gguf", "mlx", "exl3")
HERE = Path(__file__).resolve().parent


def get(url: str, params: dict | None = None, tries: int = 4):
    if params:
        url += "?" + urllib.parse.urlencode(params)
    for i in range(tries):
        try:
            with urllib.request.urlopen(url, timeout=60) as r:
                return json.load(r)
        except Exception as exc:  # noqa: BLE001
            if i == tries - 1:
                raise RuntimeError(f"{url}: {exc}") from exc
            time.sleep(2 ** i)


def is_original(m: dict) -> bool:
    return not any(t.startswith("base_model:") and not t.endswith(":" + m["id"]) for t in m.get("tags", []))


def select(n: int, out: Path) -> None:
    top = get(API, {"pipeline_tag": "text-generation", "sort": "likes", "direction": "-1", "limit": "1000"})
    seen, rows = set(), []
    for m in top:
        name = m["id"].split("/", 1)[1]
        if not (WINDOW[0] <= m.get("createdAt", "") < WINDOW[1]):
            continue
        if not is_original(m) or set(m.get("tags", [])) & set(FORMATS):
            continue
        if FORMAT_NAME.search(name) or EDIT_NAME.search(name):
            continue
        d = get(f"{API}/{m['id']}")
        cfg = d.get("config") or {}
        params = (d.get("safetensors") or {}).get("total")
        if not cfg.get("model_type") or not params or params > MAX_PARAMS:
            continue
        key = (m["id"].split("/")[0], cfg["model_type"], float(f"{params:.3g}"))
        if key in seen:
            continue
        seen.add(key)
        rows.append({
            "rank": len(rows) + 1,
            "id": m["id"],
            "created": m["createdAt"][:10],
            "likes": m.get("likes", 0),
            "model_type": cfg["model_type"],
            "architecture": (cfg.get("architectures") or [""])[0],
            "params_b": round(params / 1e9, 1),
        })
        if len(rows) == n:
            break
    out.parent.mkdir(parents=True, exist_ok=True)
    with out.open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    print(f"{len(rows)} models -> {out}")


# ---- engine support, read from source ----

def registered_archs(root: Path) -> set[str]:
    files = [root / "convert_hf_to_gguf.py", *sorted((root / "conversion").glob("*.py"))]
    archs: set[str] = set()
    for f in files:
        if f.exists():
            for call in re.findall(r"\.register\(([^)]*)\)", f.read_text(errors="replace")):
                archs.update(re.findall(r"[\"']([A-Za-z0-9_]+)[\"']", call))
    return archs


def mlx_lm_resolver(root: Path):
    """Mirror mlx_lm.utils.model_package: (model_type, architecture) -> supported?"""
    import ast
    models = root / "mlx_lm" / "models"
    # A model is a module (name.py) or a package (name/), depending on the mlx-lm version.
    packages = {p.stem for p in models.glob("*.py") if not p.stem.startswith("_")}
    packages |= {p.name for p in models.iterdir() if p.is_dir() and (p / "__init__.py").exists()}
    tree = ast.parse((root / "mlx_lm" / "utils.py").read_text())
    tables = {}
    for node in tree.body:
        if isinstance(node, ast.Assign) and isinstance(node.targets[0], ast.Name):
            if node.targets[0].id in ("MODEL_REMAPPING", "MODEL_ARCHITECTURE_REMAPPING"):
                tables[node.targets[0].id] = ast.literal_eval(node.value)
    by_type = tables.get("MODEL_REMAPPING", {})
    by_arch = tables.get("MODEL_ARCHITECTURE_REMAPPING", {})

    def supported(model_type: str, architecture: str) -> bool:
        package = by_arch.get((model_type, architecture)) or by_type.get(model_type, model_type)
        return package in packages

    return supported


def mlxl3_types(root: Path) -> tuple[set[str], set[str]]:
    """Inference and Mac-side conversion support, from MLXL3's README."""
    readme = (root / "README.md").read_text()
    table = readme[readme.index("## Models and compatibility"):]
    table = table[: table.index("The Desktop catalogue")]
    infer = set(re.findall(r"`([a-z0-9_]+)`", table))
    conv = readme[readme.index("### Safetensors-to-EXL3 conversion"):]
    conv = conv[: conv.index("\n## ")]
    # "The bundled adapters cover LFM2, LFM2-MoE and Ling/Bailing."
    convert = {"lfm2", "lfm2_moe", "bailing_hybrid"} if "LFM2, LFM2-MoE and Ling/Bailing" in conv else set()
    return infer, convert


def commit(root: Path) -> str:
    return subprocess.run(["git", "-C", str(root), "log", "-1", "--format=%h %cs"],
                          capture_output=True, text=True).stdout.strip()


# ---- published quants ----

def quant_repos(model_id: str) -> list[dict]:
    name = model_id.split("/", 1)[1]
    found = {m["id"]: m for m in get(API, {"filter": f"base_model:quantized:{model_id}", "limit": "1000"})}
    for m in get(API, {"search": name, "limit": "1000"}):
        rest = m["id"].split("/", 1)[1]
        bases = [t for t in m.get("tags", []) if t.startswith("base_model:")]
        if rest.lower().startswith(name.lower()) and (not bases or any(t.endswith(":" + model_id) for t in bases)):
            found.setdefault(m["id"], m)
    return list(found.values())


def fmt_of(m: dict) -> str | None:
    tags = set(m.get("tags", []))
    for f in FORMATS:
        if f in tags or re.search(rf"(^|[-_/]){f}($|[-_])", m["id"], re.I):
            return f
    return None


def days(a: str, b: str) -> int:
    return (datetime.fromisoformat(b[:10]) - datetime.fromisoformat(a[:10])).days


def check(list_path: Path, engines: Path, mlxl3: Path, out: Path) -> None:
    llama = registered_archs(engines / "llama.cpp")
    ik = registered_archs(engines / "ik_llama.cpp")
    mlx_ok = mlx_lm_resolver(engines / "mlx-lm")
    l3_infer, l3_convert = mlxl3_types(mlxl3)
    versions = {"llama.cpp": commit(engines / "llama.cpp"), "ik_llama.cpp": commit(engines / "ik_llama.cpp"),
                "mlx-lm": commit(engines / "mlx-lm"), "mlxl3": commit(mlxl3)}
    print("engines:", json.dumps(versions))

    rows = []
    for r in csv.DictReader(list_path.open()):
        repos = quant_repos(r["id"])
        first = {}
        for m in repos:
            f = fmt_of(m)
            if f and (f not in first or m["createdAt"] < first[f]):
                first[f] = m["createdAt"]
        kt = any(re.search(r"_KT\b|-KT\b", m["id"]) for m in repos)
        mt, arch = r["model_type"], r["architecture"]
        row = dict(r)
        row.update({
            "llama_cpp": arch in llama,
            "ik_llama_cpp": arch in ik,
            "mlx_lm": mlx_ok(mt, arch),
            "mlxl3_arch": mt in l3_infer,
            "mlxl3_convert_on_mac": mt in l3_convert,
            "has_exl3": "exl3" in first,
            "kt_quant_published": kt,
        })
        for f in FORMATS:
            row[f"{f}_first"] = first.get(f, "")[:10]
            row[f"{f}_days"] = days(r["created"], first[f]) if f in first else ""
        row["n_quant_repos"] = len(repos)
        # Runnable on a Mac today: the engine runs the architecture, and either a quant exists
        # or the stack can make one on the Mac.
        row["run_llama_cpp"] = row["llama_cpp"]
        row["run_ik_llama_cpp"] = row["ik_llama_cpp"]
        row["run_mlx_lm"] = row["mlx_lm"]
        row["run_mlxl3"] = row["mlxl3_arch"] and (row["has_exl3"] or row["mlxl3_convert_on_mac"])
        rows.append(row)
        print(f"{r['id']:<48} {mt:<20} llama={row['llama_cpp']!s:<5} mlx={row['mlx_lm']!s:<5} "
              f"mlxl3={row['run_mlxl3']!s:<5} gguf={row['gguf_days']} mlx={row['mlx_days']} exl3={row['exl3_days']}")

    out.parent.mkdir(parents=True, exist_ok=True)
    with out.open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    # A quant repo older than its model repo (a renamed repo, or one made public late) counts as day 0.
    summary = {"engines": versions, "n": len(rows), "stacks": {}}
    for stack, fmt in (("llama_cpp", "gguf"), ("ik_llama_cpp", "gguf"), ("mlx_lm", "mlx"), ("mlxl3", "exl3")):
        ok = [x for x in rows if x[f"run_{stack}"]]
        d = sorted(max(0, x[f"{fmt}_days"]) for x in rows if x[f"{fmt}_days"] != "")
        anywhere = [x for x in rows if x[f"run_{stack}"] or (stack != "mlxl3" and x[f"{fmt}_days"] != "")]
        summary["stacks"][stack] = {
            "runnable_mainline": len(ok), "share_mainline": round(len(ok) / len(rows), 3),
            "anywhere_main_or_published": len(anywhere), "share_anywhere": round(len(anywhere) / len(rows), 3),
            f"{fmt}_quant_published": len(d), f"share_{fmt}_published": round(len(d) / len(rows), 3),
            f"median_days_to_{fmt}": d[len(d) // 2] if d else None,
        }
    summary["stacks"]["ik_llama_cpp"]["kt_quant_published"] = sum(bool(x["kt_quant_published"]) for x in rows)
    out.with_suffix(".json").write_text(json.dumps(summary, indent=1) + "\n")
    print(json.dumps(summary, indent=1))


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    s = sub.add_parser("select")
    s.add_argument("--n", type=int, default=30)
    s.add_argument("--out", type=Path, default=HERE / "access_list.csv")
    c = sub.add_parser("check")
    c.add_argument("--list", type=Path, default=HERE / "access_list.csv")
    c.add_argument("--engines", type=Path, required=True)
    c.add_argument("--mlxl3", type=Path, required=True)
    c.add_argument("--out", type=Path, default=HERE / "results" / "access.csv")
    a = ap.parse_args()
    if a.cmd == "select":
        select(a.n, a.out)
    else:
        check(a.list, a.engines, a.mlxl3, a.out)
    return 0


if __name__ == "__main__":
    sys.exit(main())
