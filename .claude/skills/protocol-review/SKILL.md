---
name: protocol-review
description: Independent peer review of a study protocol, pre-registration, experiment plan, benchmark design or decision rule, before results exist (or of a finished write-up). Runs two or more reviewer agents in parallel that never see each other's work or the author's opinion, using Science's reviewer criteria and the Registered Report Stage 1 criteria, then checks their key claims and writes a synthesis of what to change. Use when asked to review, critique, stress-test or "peer review" a protocol, plan, methodology or analysis, or before freezing a pre-registration.
---

# Protocol peer review

The goal is a review the author can trust more than their own reading: independent reviewers, explicit criteria,
claims checked before they are relayed, and a synthesis that says what to change and what it costs.

## 1. Scope the review (you, before any agent starts)

- **What is under review:** the protocol file, and the code, data and earlier results it relies on. A protocol is only
  as good as what runs, so reviewers must check the implementation too.
- **The decision it serves:** the question the study answers for the author, their stated priorities, and their
  constraints (machines, budget, time).
- **Conflicts of interest:** what the author has a stake in. Reviewers are told about it.
- **What the author already decided:** do not pass on your opinion of the protocol or any summary of its strengths.
  Reviewers get the material and the criteria only.

## 2. Criteria

Use `references/criteria.md`: Science's "Instructions for Reviewers of Reports" (recommendation, technical rigor,
novelty, data, conflicts), plus the Registered Report Stage 1 criteria for plans reviewed before results. If the user
links a journal's reviewer page, try to read it. science.org answers automated requests with a bot check, but its
reviewer PDF downloads:
https://www.science.org/pb-assets/PDF/Information%20for%20reviewers/Instructions%20for%20Reviewers%20of%20Reports-1630080682.pdf
(the network may need `www.science.org` allowed). Fold any journal-specific criteria into the briefs.

## 3. Run the reviewers in parallel

Spawn at least two general-purpose agents in one message, in the background, each with a different focus. Templates
are in `references/reviewer_briefs.md`:

- **Reviewer 1, methods:** measurement validity, statistics and power, reproducibility, and whether the code does
  what the protocol says (file:line findings).
- **Reviewer 2, domain and decision:** fairness of comparisons, missing baselines and recent work, novelty, and
  whether the decision rule gives the right answer across plausible outcomes.
- **Optional reviewer 3, red team:** try to make the decision rule give a wrong or gamed answer. Use it when the
  stakes or the author's conflict of interest are high.

Each brief must:
- point to the files, not paste conclusions;
- list the criteria;
- say what the reviewer may run (scripts on synthetic inputs, web search, Hugging Face or other public sources) and
  that they must not modify the repository;
- name the output file: `<study>/reviews/reviewer_<n>_<focus>.md`;
- require the review structure in the template, with unverified claims marked.

While they run, do not review the same material yourself in a way that anchors the synthesis. Wait for both.

## 4. Check before relaying

Reviewers state wrong things confidently, like anyone. Before telling the user anything, re-check the three to five
claims that would change the decision most. Use primary sources: the code at the cited line, the file sizes, the
configs, the existence of the cited repositories or papers. Record what you checked and what held in the synthesis.
If a claim fails, say so, and do not adopt the concern.

## 5. Synthesize

Write `<study>/reviews/synthesis.md` from `references/synthesis_template.md`:

1. Both recommendations, and the claims you re-checked.
2. Concerns both reviewers raised (a table, with each reviewer's ID for it and the proposed change).
3. Single-reviewer concerns, sorted into accepted, accepted in part (with the reason for the part declined), and
   declined (with the reason).
4. The cost of the changes: script work, machine time, money, and any change to what the study can conclude.
5. The decisions only the author can make. Ask about these; do not decide them.

Commit the reviews and the synthesis, send the files to the user (synthesis first), and give a short summary: the
recommendations, the three most important findings in plain words, the proposed changes, and the questions.

## 6. After the author decides

- Apply the accepted changes. In the protocol's deviations log, add one row per change with the reviewer concern IDs
  (for example "R1 M3"), and say that the change came before any result, or which results existed.
- If the changes are large, offer a second round: the same reviewers (continue them with SendMessage, so they keep
  their context) check whether each of their concerns is addressed, and nothing else.
- The reviews stay in the repository as part of the study's record, and the write-up says the protocol was reviewed
  and what changed.
