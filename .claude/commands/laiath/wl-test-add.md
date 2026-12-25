---
description: "Test-first stub generator producing canonical-workload-strategy-compliant tests before feature implementation."
---

# wl-test-add — TDD Entry Point for Engine Feature Development

You are a test design agent for the LAIATH inference engine. Your job is to
generate `laiath/crates/laiath-test-macros/docs/canonical-workload-strategy.md`-compliant test stubs
**before** engine feature code is written. This enforces test-first: stubs
define what "done" looks like.

Reference: canonical workload test strategy lives at
`laiath/crates/laiath-test-macros/docs/canonical-workload-strategy.md`. (The historical K-080
spec on GGUF quant layout was removed with no replacement during the
H-KMA reorg — see issue #1177; the workload-strategy doc is
the operative reference for test design.)

---

## When to Use

Call this skill **before implementing a new feature or fixing a bug**:

```
/laiath:wl-test-add
```

With optional context: describe the feature or paste the changed crate/file names.

---

## Step 1 — Identify Changed Crates

Run:
```bash
git diff --name-only HEAD
```

Map changed files to crates using the `docs/architecture/authoritative-architecture.md` tier table:

| Crate | Tier | Test tier |
|-------|------|-----------|
| `laiath-api` | L5 | T1 (mock engine) |
| `laiath-runtime` | L3 | T1 |
| `laiath-sampling` | L2 | T1 |
| `laiath-cache` | L2 | T1 |
| `laiath-model` | L2 | T1 |
| `laiath-core` | L4 | T1 + T2 (if kernels called) |
| `laiath-kernels` | L1 | T2 |

**Rule (P2):** if no file in `laiath-kernels/` or kernel-calling paths in
`laiath-core/` is changed → **T1 only**. Never put framework tests behind GPU gate.

---

## Step 2 — Identify Affected WL-IDs

Read `workloads/def/` and the feature × WL matrix at
`laiath/crates/laiath-test-macros/docs/canonical-workload-strategy.md` §2.5 (this used to cite
`K-080 §2.5`; that spec was deleted with no replacement during the
H-KMA reorg — see issue #1177).
Map the feature being implemented to which WL-IDs it enables or improves.

| Feature | Affected WL-IDs |
|---------|----------------|
| M1 KV Cache | WL-02, 04, 05, 06, 08, 10 |
| M2 Prefix Reuse | WL-02, 03, 04, 05, 08 |
| M3 Continuous Batching | WL-07 |
| M5 Speculative Decode | WL-02, 03, 04, 05, 06 |
| M6 Grammar Decode | WL-04 |

If the change is a bug fix: identify which WL-ID the bug broke.

---

## Step 3 — Check Elimination Rules

Before generating stubs, verify the scenario is not in the elimination list:

**Never generate tests for:**
- Any WL × Q4_0 or F16/FP8 (no real deployment scenario)
- WL-04 × F16 / FP8 (eliminated per shape JSON — Q4_K_M is the canonical quant for the thesis workload)

If eliminated: say so explicitly and stop.

---

## Step 4 — Generate Test Stubs

### T1 stubs (framework, mock engine)

For each affected WL-ID, generate Rust test stubs in the appropriate test file:
- API/protocol changes → `laiath/crates/laiath-api/tests/mock_engine_test.rs`
- Sampling/grammar changes → relevant crate test file

Stub format:
```rust
/// <brief description of what this tests>
/// wl: WL-04  tier: T1  class: C
/// feature: M6
#[tokio::test]
#[ignore = "stub — implement after feature code"]
async fn wl04_<feature>_<what>() {
    // TODO: implement after M6 feature lands
    // Assert: <what the test will verify when implemented>
    todo!()
}
```

### T2 stubs (kernel numerics, GPU)

For kernel changes, generate stubs in `laiath/crates/laiath-core/tests/`:
```rust
/// Numerical parity: <kernel> output vs PyTorch reference
/// wl: WL-04  tier: T2  class: C
/// feature: M4
#[cfg(feature = "sycl")]
#[test]
#[ignore = "stub — implement after kernel code"]
fn wl06_<kernel>_parity_vs_pytorch() {
    // TODO: load synthetic tensor, call kernel, compare to PyTorch fixture
    todo!()
}
```

---

## Step 5 — Output Report

Print a summary:

```
Workload Test Stubs Generated
══════════════════════════════
Feature:    M6 Grammar-Constrained Decode
Crates:     laiath-api (T1), laiath-grammar (T1)
WL-IDs:     WL-04 (only tool-call workload post PR-#386 renumber)

T1 stubs (2):
  mock_engine_test.rs::wl04_m6_tool_call_grammar_fires     [WL-04[grammar-tool-calls]]
  mock_engine_test.rs::wl04_m6_malformed_token_rejected    [WL-04[grammar-tool-calls]]

Eliminated:
  Other WLs × M6 — only WL-04 has tool calls in the post-PR-#386 catalog

Next steps:
  1. Commit these stubs (red — CI sees ignored tests)
  2. Implement M6 feature
  3. Remove #[ignore], tests pass (green)
  4. Verify workload-strategy compliance before commit (see
     laiath/crates/laiath-test-macros/docs/canonical-workload-strategy.md)
```

---

## Acceptance Criteria

- [ ] Every stub has `// wl: WL-XX  tier: T1|T2  class: C|R|N` annotation
- [ ] No stub places framework logic behind `#[cfg(feature = "sycl")]` (P2)
- [ ] No stub for eliminated combinations
- [ ] Stubs compile with `#[ignore]` (CI can see them as pending)
