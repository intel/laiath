---
id: marker-vocabulary-spec
spec_id: marker-vocabulary-spec
type: spec
domain: testing
tags:
  - test-catalog
  - markers
  - vocabulary
  - 4-axis-catalog
status: active
audit_verdict: PASS
related: [canonical-workload-strategy, test-markers-schema]
lifecycle: CANONICAL
authority_policy: GOLDEN_REF
harness_env_candidate: true
---

# Marker Vocabulary & 4-Axis Catalog Convention

> Thin spec: the marker vocabulary consumed by the test-catalog pipeline, the 4-axis catalog convention (Phase A — additive), and pointers to the upstream tasks that maintain it. Authoritative content for this spec (formerly the K-082 ID). The earlier zh-CN migration-design narrative (archaeology of how the catalog was bootstrapped) is dropped per HLD §3.1 rule 7.

## Marker keys (11)

The legal marker keys, owned by this spec; per-key value enumerations live in the companion schema doc `laiath/crates/laiath-test-macros/docs/test-markers-schema.md`:

`wl`, `suite`, `tier`, `status`, `needs_gpu`, `model`, `feature`, `quant`, `exe`, `api`, `judgment`.

Two meta-values are reserved on the `model:` key — `model-agnostic` (test does not depend on the loaded model; T1 framework / protocol-only) and `server-bound` (test runs against whichever model the live server has loaded via `LAIATH_MODEL`). These are static-time declarations, not runtime parametrizations (the parametrized-via-conftest-hook alternative was considered and rejected; the static-time form is the binding contract).

## 4-axis catalog convention (Phase A — additive)

The catalog organizes every test along 4 orthogonal axes:

1. **Workload axis** — `wl=` (WL-01..WL-NN or `ALL`).
2. **Feature axis** — `feature=` (M1..M6, A1..A5, or `none`).
3. **Tier axis** — `tier=` (T1 framework / T2 mock / T3 inference) coupled to `needs_gpu=` (no / server-only / inference).
4. **Judgment axis** — `judgment=` (deterministic-assert / structural / LLM-judge).

Phase A is additive: a new test asserts a non-empty product on at least the workload + feature axes (with the narrow `wl="ALL" ∧ feature="none"` carve-out for T1-only tests; see schema rule 4 in `laiath/crates/laiath-test-macros/docs/test-markers-schema.md`).

## Upstream tasks (by slug)

- Phase B / Phase C marker-vocabulary maintenance: task slug `04-29-k082-marker-semantics-review`.
- Catalog rationale-coverage gate (P1): task slug `04-29-k082-r2-followups`.

## Authority policy

This spec is the authoritative vocabulary registration (formerly the K-082 ID). Validator rules and per-key value enumerations live in the companion schema doc (`laiath/crates/laiath-test-macros/docs/test-markers-schema.md`); both are updated in lockstep with the Rust proc-macro (`laiath/crates/laiath-test-macros`) and the pytest conftest registration (`workloads/tests_e2e/conftest.py`). The marker YAML now lives at `workloads/test_markers.yaml` (earlier location `docs/test_markers.yaml`).
