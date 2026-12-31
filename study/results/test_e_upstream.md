# Test E2, part one: MLXL3's commit history since 2026-09-01

Run 2026-11-30 from a clone of `0xZKnw/mlxl3` at `4b095ea8`, with `study/upstream_record.py history`.
Raw: `study/results/e2_history.json`. The clone's history starts 2026-09-02.

Part two (days from your pull requests and issues to a response and a merge) needs GitHub API access to MLXL3,
which this session does not have. Run on a machine where `gh` is logged in:

    python3 study/upstream_record.py timings

## Result

| Measure | Value |
|---|---|
| Commits, no merges | 1,193 (Sep 132, Oct 256, Nov 805) |
| By `0xZKnw` | 1,009 (85%) |
| Authors with 10 or more commits | 4 |
| Commits touching kernels (Metal shaders, kernel/matmul/qmv/codec/trellis files) | 132 (11%) |
| Commits touching the Rust engine | 414 (35%) |
| Commits touching the macOS app | 283 (24%) |
| Commits touching docs | 1,019 (85%) |
| Commits touching tests, CI or scripts | 451 (38%) |
| Commits touching Windows | 22 |
| Commits touching the quantizer | 10 |

A commit counts in every area it touches, so the shares add up to more than 100%. Most commits carry a measurement
or coverage note under `docs/`, which is why docs touch 85%.

## What the numbers say

- **Very active, and getting more so:** six times as many commits in November as in September.
- **One person carries it.** 85% of commits are by the maintainer. Only four people have ten or more.
- **Kernel work is a minority but real:** one commit in nine touches Metal shaders or kernel code. That is the
  area your contributions would need to reach for test E1's headroom to be worth anything.
- **The quantizer gets little attention:** 10 commits in three months, consistent with conversion on the Mac
  covering only LFM2, LFM2-MoE and Ling (test C).

## Part two: PR and issue timings (`upstream_record.py timings`, 2026-12-30)

Run on a machine logged in to `gh` as `EnriqueGalindo`.

| Item | State | Merged | First response (d) | Done / merged (d) | Title |
| --- | --- | --- | ---: | ---: | --- |
| PR #198 | closed | yes | — | 0.20 | Keep `reasoning_content` and accept empty `tool_calls` in chat completions |
| PR #222 | closed | yes | — | 1.24 | Accept `chat_template_kwargs.preserve_thinking` on `/v1/chat/completions` |
| PR #223 | closed | yes | — | 0.20 | Accept `reasoning_effort` on `/v1/chat/completions` |
| Issue #195 | closed | n/a | — | 0.36 | `[Bug]: /v1/chat/completions drops reasoning_content and rejects...` |
| Issue #196 | open | n/a | 0.15 | — | `[Feature]: configurable preserve_thinking, and top_p / min_p` |

- **Median days to merge (open and unmerged PRs included):** **0.2 d** (**3 of 3 merged**).
- Easily meets Condition 4's ≤14-day threshold, though Test A failed Condition 1 so the overall trellis outcome remains `(iv)`.
