---
type: reference
---
# longbench design record (not an ME tier)

## Requirement
LB1: this record is not an ME tier. The ME 2c tier is structural end to end (`quality-me-2c`, `skills/test/modelenable-tier-run.md` section 2c): long-context key retrieval at 8K and at the stage max, tool_call schema, stream equality, completions stop and logprobs shape, with no task score.

## Key technique
Task-score benchmarks are outside the ME gate. A task-score comparison, when a task wants one, is a separate quality case with its own baseline of the same model, never an ME acceptance bar.

## Trade-off
rejected: a task-score or multiple-choice bar as an ME gate; it is length-sensitive and differs per model.

## Catches
LB1 @ long-context retrieval: `quality-me-2c` key retrieved at 8K and at the stage max

## Negative control
Seed the key outside the context and require the 2c retrieval check to FAIL; the driver is `workloads/modelenable/me_2c_e2e.py`.

## Cases
Spec: `.laiath/acceptance/longbench.md`
Q: catalog `quality-me-2c` (structural); commands in `skills/test/modelenable-tier-run.md`. BFCL is not part of this set.
