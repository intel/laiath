---
type: reference
---
# smoke design record (tier 2a)

## Requirement
SM1: generated output is valid: no control-token text in content (A2 control set), no n-gram repetition above a bound, generation stops within max tokens, short answers terminate.
The gate inspects the generated text. HTTP 200 plus non-empty body plus `finish_reason` is not a pass.

## Key technique
Predicates derived from the GGUF control-token set (axis A2), applied to the response text, over probe prompts whose expected answer length is 1, 2 and 3 tokens (stop-position probes). Live check through the bundle driver; reference is the model's own token table, not a marker list in the test.

## Trade-off
rejected: a hard-coded marker list (`<|channel>`, `<turn|>`, ...); it misses the next model's markers.
rejected: HTTP-only gating; historically `sanity_smoke.py` scored degenerate output 5/5 (`research/history-fixes-A-C.md:36`, CLAUDE.md guideline 7b).

## Catches
SM1 @ A2 control token leakage: `quality-me-2a` text inspection
SM1 @ A2 repetition loop: `quality-me-2a` n-gram bound
SM1 @ A5 stop position: bundle driver stop-position probes (`test_metamorphic_bundle.py`)

## Negative control
`mutate_sm1_marker_leak`: insert a control token into a captured response; the predicate of `workloads/modelenable/me_2a_smoke.py` must FAIL.

## Cases
Spec: `.laiath/acceptance/smoke.md`
E2E: catalog `quality-me-2a`, `gpu-smoke`; drivers `workloads/modelenable/me_2a_smoke.py` (2a) and `workloads/tests_e2e/test_metamorphic_bundle.py`; method in `skills/test/modelenable-tier-run.md` (section 2a).
