#!/usr/bin/env python3
"""Test E2 of study/PROTOCOL.md: MLXL3's upstream record.

  upstream_record.py history <mlxl3_clone> [--since 2026-09-01] [--out study/results/e2_history.json]
      Commits since a date, by author and by area of the code they touch. Needs history back to that
      date: git -C <clone> fetch --shallow-since=<date> origin HEAD

  upstream_record.py timings [--repo 0xZKnw/mlxl3] [--prs 198,222,223] [--issues 195,196]
                             [--author EnriqueGalindo] [--out study/results/e2_timings.json]
      Days from opening to first response by someone else, and to merge or close, for the given pull
      requests and issues, plus every pull request by --author. Uses the GitHub CLI (`gh api`), so run it
      where gh is logged in.

A commit counts once in every area it touches. Areas, first match wins per file:
  kernels    Metal shaders, and native/src files named for kernels, matmul, qmv, codec or trellis
  quantizer  src/mlxl3_quantizer
  engine     native/ and engines/ (the Rust runtime)
  mac_app    apps/MLXL3Studio, Swift tests
  windows    apps/MLXL3Windows, or the commit subject mentions Windows
  docs       docs/, top-level Markdown
  ci_tests   .github/, tests/, scripts/
  other      everything else
"""

from __future__ import annotations

import argparse
import json
import re
import subprocess
import sys
from collections import Counter
from datetime import datetime
from pathlib import Path

HERE = Path(__file__).resolve().parent
# The same person under two names, and automated authors (review R1 minor 12)
ALIASES = {"ZK": "0xZKnw", "Codex": "(tools)", "Claude": "(tools)", "copilot-swe-agent[bot]": "(tools)"}
KERNEL_NAME = re.compile(r"kernel|matmul|qmv|gemm|codec|trellis|shader", re.I)


def area(path: str) -> str:
    if path.endswith(".metal") or path.startswith("native/shaders/"):
        return "kernels"
    if path.startswith("native/src/") and KERNEL_NAME.search(Path(path).name):
        return "kernels"
    if path.startswith("src/mlxl3_quantizer/"):
        return "quantizer"
    if path.startswith(("native/", "engines/")):
        return "engine"
    if path.startswith("apps/MLXL3Windows/"):
        return "windows"
    if path.startswith("apps/MLXL3Studio/") or path.endswith(".swift"):
        return "mac_app"
    if path.startswith("docs/") or ("/" not in path and path.endswith(".md")):
        return "docs"
    if path.startswith((".github/", "tests/", "scripts/")):
        return "ci_tests"
    return "other"


def history(clone: Path, since: str, out: Path) -> None:
    log = subprocess.run(
        ["git", "-C", str(clone), "log", f"--since={since}", "--no-merges", "--name-only",
         "--format=@@%H\t%an\t%cs\t%s"],
        capture_output=True, text=True, check=True).stdout
    commits = []
    for block in log.split("@@")[1:]:
        lines = [x for x in block.splitlines() if x.strip()]
        sha, author, date, subject = lines[0].split("\t", 3)
        areas = {area(p) for p in lines[1:]}
        if re.search(r"\bWindows\b", subject):
            areas.add("windows")
        commits.append({"sha": sha[:10], "author": author, "date": date, "areas": sorted(areas)})
    oldest = subprocess.run(["git", "-C", str(clone), "log", "--reverse", "--format=%cs"],
                            capture_output=True, text=True).stdout.split()[0]
    if oldest > since:
        print(f"warning: the clone's history starts {oldest}, after {since}; deepen it first", file=sys.stderr)
    by_area = Counter(a for c in commits for a in c["areas"])
    only_kernels = sum(1 for c in commits if c["areas"] == ["kernels"])
    by_author = Counter(ALIASES.get(c["author"], c["author"]) for c in commits)
    by_month = Counter(c["date"][:7] for c in commits)
    head = subprocess.run(["git", "-C", str(clone), "log", "-1", "--format=%h %cs"],
                          capture_output=True, text=True).stdout.strip()
    result = {
        "repo_head": head, "since": since, "commits": len(commits),
        "by_area": dict(by_area.most_common()), "kernels_only_commits": only_kernels,
        "by_author": dict(by_author.most_common()), "by_month": dict(sorted(by_month.items())),
        "authors_with_10_plus": sum(1 for n in by_author.values() if n >= 10),
    }
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(result, indent=1) + "\n")
    print(json.dumps(result, indent=1))


def gh(path: str) -> object:
    p = subprocess.run(["gh", "api", path], capture_output=True, text=True)
    if p.returncode:
        raise RuntimeError(f"gh api {path}: {p.stderr.strip()}")
    return json.loads(p.stdout)


def days(a: str | None, b: str | None) -> float | None:
    if not a or not b:
        return None
    f = lambda s: datetime.fromisoformat(s.replace("Z", "+00:00"))  # noqa: E731
    return round((f(b) - f(a)).total_seconds() / 86400, 2)


def first_response(repo: str, number: int, opener: str) -> str | None:
    times = []
    for kind in ("issues/{n}/comments", "pulls/{n}/reviews", "pulls/{n}/comments"):
        try:
            items = gh(f"repos/{repo}/{kind.format(n=number)}?per_page=100")
        except RuntimeError:
            continue  # an issue has no reviews
        for it in items:
            who = (it.get("user") or {}).get("login")
            when = it.get("created_at") or it.get("submitted_at")
            if who and who != opener and when:
                times.append(when)
    return min(times) if times else None


def timings(repo: str, prs: list[int], issues: list[int], author: str | None, out: Path) -> None:
    if author:
        page = 1
        while True:
            batch = gh(f"repos/{repo}/pulls?state=all&per_page=100&page={page}")
            prs += [p["number"] for p in batch if p["user"]["login"].lower() == author.lower()]
            if len(batch) < 100:
                break
            page += 1
    rows = []
    for kind, numbers in (("pr", sorted(set(prs))), ("issue", sorted(set(issues)))):
        for n in numbers:
            it = gh(f"repos/{repo}/{'pulls' if kind == 'pr' else 'issues'}/{n}")
            opener = it["user"]["login"]
            resp = first_response(repo, n, opener)
            done = it.get("merged_at") or it.get("closed_at")
            rows.append({
                "kind": kind, "number": n, "opener": opener, "title": it["title"],
                "opened": it["created_at"], "state": it["state"], "merged": bool(it.get("merged_at")),
                "days_to_first_response": days(it["created_at"], resp),
                "days_to_merge_or_close": days(it["created_at"], done),
            })
            print(f"{kind} {n:>4} {rows[-1]['state']:<6} merged={rows[-1]['merged']!s:<5} "
                  f"response {rows[-1]['days_to_first_response']} d, done {rows[-1]['days_to_merge_or_close']} d  {it['title'][:60]}")
    merged = sorted(r["days_to_merge_or_close"] for r in rows if r["kind"] == "pr" and r["merged"])
    now = datetime.utcnow().isoformat() + "Z"
    # Open pull requests count at their age so far, a lower bound on their time to merge; closed-unmerged ones
    # count as never merged (review R1 M7). Condition 3 of the decision rule uses this median.
    # An open pull request younger than 14 days says nothing about the 14-day bar, so it is left out and listed;
    # otherwise a PR opened just before the decision would pull the median down (round-two review, R1 N4).
    young = [r["number"] for r in rows if r["kind"] == "pr" and r["state"] == "open" and not r["merged"]
             and days(r["opened"], now) < 14]
    censored = sorted(
        (r["days_to_merge_or_close"] if r["merged"] else days(r["opened"], now)) if r["state"] == "open" or r["merged"]
        else float("inf") for r in rows if r["kind"] == "pr" and r["number"] not in young)
    result = {"repo": repo, "rows": rows,
              "median_days_pr_to_merge": merged[len(merged) // 2] if merged else None,
              "median_days_including_open_and_unmerged": censored[len(censored) // 2] if censored else None,
              "open_prs_too_young_to_count": young,
              "prs_merged": len(merged), "prs_total": sum(r["kind"] == "pr" for r in rows)}
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(result, indent=1) + "\n")
    print(f"median days to merge, open and unmerged PRs included: {result['median_days_including_open_and_unmerged']}")
    print(f"median days from PR to merge: {result['median_days_pr_to_merge']} "
          f"({result['prs_merged']} of {result['prs_total']} merged)")


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    h = sub.add_parser("history")
    h.add_argument("clone", type=Path)
    h.add_argument("--since", default="2026-09-01")
    h.add_argument("--out", type=Path, default=HERE / "results" / "e2_history.json")
    t = sub.add_parser("timings")
    t.add_argument("--repo", default="0xZKnw/mlxl3")
    t.add_argument("--prs", default="198,222,223")
    t.add_argument("--issues", default="195,196")
    t.add_argument("--author", default="EnriqueGalindo")
    t.add_argument("--out", type=Path, default=HERE / "results" / "e2_timings.json")
    a = ap.parse_args()
    if a.cmd == "history":
        history(a.clone, a.since, a.out)
    else:
        ints = lambda s: [int(x) for x in s.split(",") if x.strip()]  # noqa: E731
        timings(a.repo, ints(a.prs), ints(a.issues), a.author, a.out)
    return 0


if __name__ == "__main__":
    sys.exit(main())
