---
description: "Acceptance-gate workflow requiring contract assertions and reviewable evidence artifacts for behavioral changes."
---

# Evidence-Driven Verification — Acceptance Gate for Behavioral-Contract Changes

Generalize the API-evidence mechanism into a verification discipline: when a
change introduces or modifies an **externally observable behavioral contract**,
at acceptance time you MUST add a new test — or extend an existing one — that
(1) **asserts** the contract (a failing assertion fails CI) AND (2) **emits a
reviewable evidence artifact** (the exercised input + trimmed/secret-free output
+ a list of `{check, ok}` assertions + a derived `status`). Acceptance is then
decided by the evidence, not by a green checkmark alone.

This is deliberately **not** a per-commit ritual. The full evidence flow is
reserved for the changes that benefit from it (Tier A below); most changes are
Tier B (a plain assertion test) or Tier C (skip). Over-applying it to typos,
docs, or refactors-under-green-tests is the over-design failure this skill
exists to prevent.

This generalizes the API-evidence idea (a test that asserts the contract and also
records a trimmed evidence dump via a shared recorder). It is **surface-agnostic**: the surface may be an HTTP
endpoint (pytest + live server), a Rust crate (integration test + captured
JSON), a CLI, or a kernel — the shape of the discipline is the same.

## Usage

```
/laiath:evidence-driven-verification [<feature-or-change>]
```

Run it as the verification step of `finish-work`, or standalone when accepting a
change. Input: the feature name / changed crates / PR scope. If omitted, derive
the scope from `git diff` against the base branch.

---

## When to use — triage first (avoid over-applying)

Run ONE gate question against the change:

> **Could this change silently alter an externally observable output without crashing?**

| Tier | Condition | What you do |
|------|-----------|-------------|
| **A — full evidence flow** | YES, and a regression could slip past unnoticed / a reviewer or CI artifact should audit it. Externally observable = HTTP wire shape, engine numerics/sampling, grammar-constrained output, finish/stop-reason mapping, on-disk format. | Steps 1–6 below in full: assert **and** emit the evidence artifact, wired into CI as a Build Artifact. |
| **B — assertion-only test** | There IS a contract, but no external wire surface and no audit value (internal helper, parser branch, pure function). | Write/extend a normal unit test that asserts the contract. **Skip** the evidence dump + catalog/CI-artifact wiring (Step 4). |
| **C — skip this skill** | No behavioral contract: typo, comment, formatting, rename, pure refactor already locked by green tests, docs, build/CI scripts. | Just run the existing tests. Do not author evidence. |

Cross-cutting shortcut (A and B): if a test already owns the surface, **extend
its assertions** instead of authoring a new artifact.

Decide the tier without asking — most engine/API behavioral changes are A,
most internal-logic changes are B, most everything else is C.

---

## The evidence contract (the generalized schema)

Every evidence artifact is one JSON object, built per case by a small shared
recorder helper (a `_case` builder plus a `_record_api_evidence`-style writer).

```json
{
  "feature": "<UPPER_SNAKE id, e.g. GRAMMAR, LOGPROBS, KV_TURBOQUANT>",
  "surface": "<what was exercised, e.g. OpenAI:/v1/chat/completions, crate:laiath-grammar>",
  "captured_at": "<iso8601>",
  "provenance": "<model_id / git_sha / hw — whatever identifies the run>",
  "status": "PASS | FAIL | PARTIAL",
  "cases": [
    {
      "name": "<one behavior>",
      "request":  { "...trimmed input..." },
      "response_excerpt": { "...trimmed, secret-free output..." },
      "assertions": [ { "check": "<human-readable claim>", "ok": true } ],
      "notes": "<context; for PARTIAL, name the documented gap>"
    }
  ]
}
```

Rules:
- `status` is **derived**: PASS iff every assertion in every case is `ok`; else
  FAIL. Override to **PARTIAL** only for a behavior that is *documented as
  deferred* (record the gap in `notes` — never silently skip it).
- Inputs/outputs are **trimmed** (cap long strings) and **secret-scrubbed**
  (drop `authorization`/`api_key`/…). The dump is an audit artifact a human reads.
- The dump lands in the CI report dir so the stage archives it as a Build
  Artifact (the API suite uses `$LAIATH_WL_REPORT_DIR` → `ci-reports/API-*.json`).

---

## Steps

### 1. Enumerate the contract `[AI]`

List every behavior the change introduces or modifies — not just the happy path:
- nominal behavior(s),
- boundary/edge inputs,
- negative cases (rejection, error mapping),
- documented gaps (accepted-but-deferred — these become PARTIAL cases).

Each item becomes **one assertion-bearing case**. If you cannot name an
assertion for a claimed behavior, the behavior is not yet verifiable — stop and
make it observable first.

### 2. New test vs. extend existing `[AI]`

Search for an existing test covering the same surface (`grep` the test dirs;
check `workloads/tests_catalog.csv`). **Extend** it (add cases/assertions) rather than
duplicate. Only add a new test when no sibling owns the surface — place it next
to its peers and reuse their fixtures/recorder (do not re-implement the helper).

### 3. Write the test `[AI]`

The test does BOTH:
- **Assert** the contract so a regression fails CI (`_assert_cases` pattern: the
  pytest assertion / Rust `assert!` is the gate).
- **Record** the evidence via the shared recorder (`_record_api_evidence`, or an
  equivalent JSON dump for a Rust integration test). Trim + scrub. Status derived.

Write assertions that **actually fail when the behavior regresses** — no vacuous
`assert True`. If you can flip the behavior and the test still passes, the
assertion is worthless.

### 4. Wire it so it surfaces `[AI]` (Tier A only)

A test nobody runs proves nothing:
- Add markers (`suite`/`tier`/`needs_gpu`/`api`/`feature`/…) — use
  `/laiath:wl-test-add-marker`.
- Add a row to `workloads/tests_catalog.csv` so the selector picks it up — use
  `/laiath:wl-test-add`.
- Confirm the owning CI stage archives the evidence dump as a Build Artifact.

### 5. Sufficiency check (the gate) `[AI]`

Accept only when ALL hold:
- [ ] Every behavior from Step 1 has ≥1 assertion (coverage is complete, not just present).
- [ ] Edge + negative cases are exercised, not only the happy path.
- [ ] No silent skips — deferred behavior is a PARTIAL case with a `notes` gap, visible in the dump.
- [ ] Assertions are non-vacuous (verified to fail on regression).
- [ ] The evidence dump is human-readable, trimmed, secret-free, provenance-stamped.
- [ ] Ran it locally: the dump was written and the derived status is correct.
- [ ] The test is selected by CI and its dump is archived.

### 6. Verdict `[AI]`

The change is **accepted** iff, for every behavior it touches, the evidence is
PASS — or PARTIAL with a documented, explicitly-accepted gap. A FAIL, or a
behavior with no evidence at all, blocks acceptance.

---

## Anti-patterns (do NOT do)

- Vacuous assertions (`assert response is not None` for a feature about content).
- `skip`/`xfail` to make CI green instead of recording a PARTIAL with the gap.
- Testing only the happy path; omitting rejection/error/boundary cases.
- Evidence with secrets or untrimmed multi-KB blobs (unreadable, unsafe).
- A new test not wired into the catalog/markers/CI — invisible, so it never runs.
- Duplicating a sibling test instead of extending it (drift between two copies).
- Deriving PASS from "it didn't crash" rather than from explicit assertions.

## See also

- Recorder shape: a per-case builder (`_case`), an assertion pass (`_assert_cases`),
  a trimmer (`_trim`) and a writer (`_record_api_evidence`); write these in the test
  module you add or extend.
- `/laiath:finish-work` — acceptance checklist; run this skill as its verification step.
- `/laiath:wl-test-add`, `/laiath:wl-test-add-marker` — wire the test into the catalog + marker system.
- `laiath/crates/laiath-test-macros/docs/canonical-workload-strategy.md` / `laiath/crates/laiath-test-macros/docs/marker-vocabulary-spec.md` — the WL / test-marker schema that decides how the test is selected and surfaced.
- `/laiath:validation-testset` (S-591) — designs the per-task case list (tier0/tier1/tier2, provenance, pass criteria) that this skill's evidence rigor applies to.
