# Reviewer brief templates

Fill every `<...>`. Do not add your own assessment of the protocol. Send all briefs in one message, as background
agents.

## Shared opening (both reviewers)

```
You are Reviewer <n> for a <pre-registered study protocol | analysis plan | write-up>. Your focus: <focus>. Review
independently and critically; you have not seen anyone else's opinion of this work, and you should not assume it is
sound.

## What is under review
<path to the protocol> — <one paragraph: the decision it serves, the author's priorities in order, the machines and
budget, and where the results will be published>.

Read it in full, then check it against what implements and supports it:
- <paths to scripts, manifests, data, earlier results>
- <source checkouts or references the reviewer can read for ground truth>
<What may be run here (for example scripts on synthetic inputs; network access to <hosts>), and what cannot run
here (for example macOS-only code).> Do not modify any file in the repository except your review.

## Review criteria
<paste references/criteria.md: the Science items and the Registered Report Stage 1 items, plus the decision-study
items if the protocol ends in a decision>

Conflict of interest: <what the author has a stake in>. Note how it could bias the design.
```

## Reviewer 1: methods, measurement, statistics, reproducibility

Add to the shared opening:

```
Specific things worth probing (not exhaustive): <the measurements most likely to be invalid or not comparable; the
size of each sample against the differences the decision cares about; thresholds and how they were chosen; how
missing or failed measurements are handled; whether verdict words like "open" or "agrees" are defined; places where
the code differs from the protocol>.

Write your review to <study>/reviews/reviewer_1_methods.md:
1. Summary of the protocol in your own words (3-5 sentences).
2. Overall recommendation: adopt as is / minor revisions / major revisions / reject the design, with a paragraph of
   justification.
3. Major concerns, numbered M1...: the problem, where (section or file:line), why it matters for the decision, and a
   concrete fix.
4. Minor concerns, numbered, brief.
5. Additional data or checks needed.
6. Conflicts of interest or bias risks in the design.
7. What is done well (brief).
Be specific; prefer fewer well-supported concerns to many speculative ones; mark anything unverified. Then reply
with your top three concerns and the recommendation.
```

## Reviewer 2: domain, fairness, novelty, decision logic

Add to the shared opening:

```
Your field knowledge matters here: <the domain>. Check the protocol's choices against current practice and recent
work; use web search and primary sources, and cite them.

Also assess:
1. The importance of the question, and whether the decision rule would lead the author to the right decision. Try
   plausible outcome scenarios and look for ones where it gives a misleading answer.
2. Fairness: anything that systematically favours or disfavours one option.
3. Missing alternatives or baselines an expert would expect, and recent work the protocol missed.
4. Feasibility on the stated hardware, budget and time.

Write your review to <study>/reviews/reviewer_2_domain.md:
1. Summary (3-5 sentences).
2. Overall recommendation, with a paragraph of justification.
3. Major concerns, numbered M1...: problem, where, why it matters, concrete fix.
4. Minor concerns, numbered, brief.
5. Novelty: what is already known, with sources, and what this study adds.
6. Additional data, rows or baselines needed.
7. Conflicts of interest or bias risks.
8. What is done well (brief).
Cite sources for factual claims and mark anything unverified. Then reply with your top three concerns and the
recommendation.
```

## Optional reviewer 3: red team

```
Your only job is to make the decision rule give a wrong or gamed answer. Construct concrete outcome scenarios
(numbers for every measured quantity) where the rule's answer would not serve the author's stated priorities, or
where a choice left open by the protocol could be made after seeing results to change the answer. For each: the
scenario, the rule's answer, why it is wrong, and the smallest change to the protocol that closes it. Write to
<study>/reviews/reviewer_3_redteam.md and reply with the three strongest.
```
