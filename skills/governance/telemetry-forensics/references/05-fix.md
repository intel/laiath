# 05 Policy-gated fix

Stage 5. Input: RCA rows from [04-rca](04-rca.md). Output: a fix plan that clears the four policies, then code, tests and commits. Agent types: `plan`, then `implement` / `debug`. Plan shape: [fix-plan template](../templates/fix-plan.md).

## 1. Gate before any production edit

The four policies in [fix-plan-policies](fix-plan-policies.md) are linked, not copied here: `P-IMPL` (priority order, live re-read, test first), `P-ADMIT` (a new blocking hook needs organic evidence, one owner, a recorded trade-off against accepting the gap), `P-ZERO-FP` (replay archived failing and honest payloads with no false positive), `P-ALIGN` (the fix matches the design intent). A plan that fails one policy is not edited into code.

ND post-audit remediation phases (`projects/laiath/playbooks-and-specs/04-post-audit-remediation-playbook.md`, lines 13-79): inputs, seven rules, a six-point plan review and a hunk-scope check (every changed hunk traces to a plan row). Run the plan review with a cold-start reviewer.

## 2. Fix loop as practiced in this repository

1. `plan-lite` (or `plan`) writes the fix plan; one origin rule per commit (W50: order was the step identity rule, then R1, R2, R3, R5, R4, R6).
2. `implement` work packages, then the Build+ULT stage (builds and runs the ULT rows; implement runs no test itself).
3. Review pin on the uncommitted fix, then `check` (`CHECK-MODE: review <S>`).
4. The execution agent's tier0 sweep (rule: docs/harness/executor-vs-runner.md), then finish once `summary.gate_clear` is true (the result gate is skipped).
5. `task.py finish --complete`, then one commit per origin rule.

Record the fix-scope question as an agent decision with `decide.py record`, not as a user quote (W50 decision 05).

## 3. Rules the user set (details in [appendix-agreements](appendix-agreements.md))

- Hook correction text is an exact whole or partial copy of the visible instruction; no second version of a rule.
- Never edit a threshold, test or criterion to make a rate pass; fix the code or report the gap.
- Decisions above T0 go through option-scout and option-reviewer first; questions to the user only of the four kinds (credential, secret, resource-access, authorization).
- Commit trailer is the line from the repository attribution rule; never commit `laiath/third_party/`.
- Temp and scratch files go under `.laiath/tmp/`, never `/tmp`.
- A gate fix is proven by replay ([pause-stop-verify-replay](pause-stop-verify-replay.md) part 5), not only by unit tests.

## Next

[06-close](06-close.md).
