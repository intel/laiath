---
id: test-markers-schema
spec_id: test-markers-schema
type: spec
domain: testing
tags:
  - test-catalog
  - markers
  - vocabulary
  - schema
  - ci-cd
status: active
task: 04-29-k082-marker-semantics-review
audit_verdict: PASS
description: Summary-level marker schema registry entry; the authoritative vocabulary is in `laiath/crates/laiath-test-macros/docs/marker-vocabulary-spec.md` (that file currently has no §5.3.1 section: the original narrative was removed under HLD §3.1 rule 7, and the vocabulary now lives directly in that file's "Marker keys" section)
related: [canonical-workload-strategy, marker-vocabulary-spec]
lifecycle: CANONICAL
authority_policy: GOLDEN_REF
harness_env_candidate: true
---

> K-NNN ID dropped per G-3 collider-resolution policy (DELETE-bound-collider rule). The prior `source:` pointer to `docs/test_markers.yaml` is removed; the YAML now lives at `workloads/test_markers.yaml` and this document is its marker schema. The K-083 K-ID is retired (both former colliders are now either renamed K-NNN-less or eliminated per HLD §3.1).

# `test_markers.yaml` — Marker Vocabulary Schema

> **NOTE**: `docs/test_markers.yaml` moved to `workloads/test_markers.yaml`; `docs/test-catalog/gen_test_catalog.py` has been deleted.
> The marker vocabulary is still consumed by:
> - `workloads/tests_e2e/conftest.py` (pytest marker registration + validation)
> - `laiath/crates/laiath-test-macros/src/lib.rs` (Rust `#[laiath_test(...)]` proc-macro)
>
> Companion to `laiath/crates/laiath-test-macros/docs/marker-vocabulary-spec.md` (the migration design that introduced this file) and
> ~~K-077~~ (the downstream `tests_catalog.csv` schema; deleted, no replacement — see issue #1177).

---

## Summary

YAML-encoded enumeration of legal values for every test marker key. Marker
keys: `wl`, `suite`, `tier`, `status`, `needs_gpu`, `model`, `feature`,
`quant`, `exe`, `api`, `judgment`. Vocabulary additions are governed by
`laiath/crates/laiath-test-macros/docs/canonical-workload-strategy.md` (workload + module decomposition) and `laiath/crates/laiath-test-macros/docs/marker-vocabulary-spec.md` (cross-reference
table mapping each marker to its `laiath/crates/laiath-test-macros/docs/canonical-workload-strategy.md` line of definition; note the cross-reference table's original §5.3 anchor no longer exists in that file's current, trimmed form).

---

## Marker keys

> The full Schema vocabulary is in `laiath/crates/laiath-test-macros/docs/marker-vocabulary-spec.md` (the original §5.3.1 cross-reference table anchor no longer exists in the current trimmed version of that file). This file (formerly K-083 ID, now retired, see issue #1177) exists as a machine-readable schema registry entry (used by the pre-push hook and cross-task references) and does not duplicate the content of `laiath/crates/laiath-test-macros/docs/marker-vocabulary-spec.md`. A summary of Validator rules 1-7 is kept below this entry.
>
> **Meta-values for `model:`** — `model-agnostic` (test does not depend on
> the loaded model — T1 framework / protocol-only) and `server-bound`
> (test runs against whichever model the live server has loaded at
> runtime via `LAIATH_MODEL`; body asserts protocol shape, not model
> behavior). `server-bound` is a static-time declaration, NOT a runtime
> parametrization (the parametrized-via-conftest-hook alternative was
> rejected; the static-time form is the binding contract).

---

## Validator rules (active 2026-04-29 onwards)

Rules 1-4 are compile-time (`laiath-test-macros`); Rules 5-6 were
generator-time (`gen_test_catalog.py`, now deleted). Default-strict; opt out via
`LAIATH_MARKER_STRICT=0`.

1. `model=` is required.
2. `model-agnostic` AND `server-bound` are each mutually exclusive with any
   specific model name; the two meta-values are also mutually exclusive
   with each other. (`server-bound` introduced in `laiath/crates/laiath-test-macros/docs/marker-vocabulary-spec.md` R2 follow-ups.)
3. `tier=T1` ⇒ `model="model-agnostic"`; `tier=T3 ∧ needs_gpu=inference` ⇒
   `model ∉ {"model-agnostic", "server-bound"}` (T3 inference loads a
   specific GGUF). T2 is author-choice.
4. `wl="ALL" ∧ feature="none"` only allowed for `tier=T1 ∧ needs_gpu=no`
   (ADR-5 of the `laiath/crates/laiath-test-macros/docs/marker-vocabulary-spec.md` R1 review).
5. `laiath/crates/laiath-test-macros/docs/canonical-workload-strategy.md` §2.5 R/B/E consistency — when both `wl=` and `feature=` are set,
   each `feature` token must have a non-`—` entry in the `laiath/crates/laiath-test-macros/docs/canonical-workload-strategy.md` §2.5
   matrix for that WL.
6. `laiath/crates/laiath-test-macros/docs/canonical-workload-strategy.md` §4 elimination matrix — forbidden combinations rejected at
   generator time (e.g., `WL-04 × Q4_K_M`, `WL-01 × M5`, etc.).
7. **Rule 7 (pytest-only in Phase B; Rust-side scan deferred to Phase C).**
   Detects model-agnostic-vs-content-assertion mismatch via AST scan of
   pytest test bodies. For each test whose effective `model` marker
   resolves to `"model-agnostic"`, the validator walks `Assert` nodes and
   flags content-attribute asserts (subject ∈ `{content, completion,
   assembled_content}`) plus `tokenizer.encode/decode` calls — both
   contradict model-independence. `server-bound` is the opt-out (its
   presence is allowed-with-content-asserts because the test isn't
   claiming model-independence). Default heuristic is the narrow
   content-whitelist + metadata-exemption path; conservative
   broad-scan fallback is opt-in via `LAIATH_RULE7_CONSERVATIVE=1`.
   Default severity: warning. Promote to error via `LAIATH_MARKER_STRICT=1`.

---

## Conventions

> The authoritative convention narrative was formerly in `laiath/crates/laiath-test-macros/docs/marker-vocabulary-spec.md` §6.6 (Phase A summation convention) and §3.3.x (§P1 rationale-coverage gate); those section anchors no longer exist in the current trimmed version of that file (the narrative was removed per HLD §3.1 rule 7). This section (formerly K-083 ID, now retired, see issue #1177) does not duplicate that content; it is only a schema-side hint: `wl="ALL"` is not a default but a narrow exemption under `laiath/crates/laiath-test-macros/docs/canonical-workload-strategy.md` §P1, and the burden of explanation falls on `feature="M*"` or a file-header rationale comment. After Phase C this gate will be provided by `scripts/ci_marker_rationale_check.sh` or `gen_test_catalog.py --check-rationale` (formerly `laiath/crates/laiath-test-macros/docs/marker-vocabulary-spec.md` §9.2 HB-2, likewise no longer present in the current trimmed version).

---

## Change discipline

- **Vocabulary additions** must reference the `laiath/crates/laiath-test-macros/docs/canonical-workload-strategy.md` line that introduced
  the value (e.g., A-features cite `laiath/crates/laiath-test-macros/docs/canonical-workload-strategy.md` §2.5 :243-249).
- **Issue #54** is the source of truth for `model:` enum membership;
  YAML must be updated in the same PR that adds a new model.
- **Validator rule changes** must update both `laiath-test-macros` and
  `gen_test_catalog.py` in lockstep, plus update `laiath/crates/laiath-test-macros/docs/marker-vocabulary-spec.md`'s validator
  matrix (note: the original §6.1 anchor no longer exists in that file's current, trimmed form).
