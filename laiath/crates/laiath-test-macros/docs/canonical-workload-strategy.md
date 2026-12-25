---
id: canonical-workload-strategy
spec_id: canonical-workload-strategy
type: design
domain: [testing, canonical_workloads, e2e_validation]
tags: [testing, e2e, workload, canonical, usage-first, tier-split, cpu-gpu-boundary]
status: active
task: session-2026-04-27
audit_verdict: PENDING
related: [authoritative-architecture, release-e2e-strategy]
source: "Issue #54 (LuoIvan) — canonical E2E workloads + per-workload target proposal"
lifecycle: CANONICAL
authority_policy: GOLDEN_REF
harness_env_candidate: true
---

# LAIATH Canonical Workload Test Strategy (L1 Module)

> Note (2026-11-18): `test-methodology.md` and `release-e2e-strategy.md`, named below, are no longer in the repo; those mentions are historical.

> **Organizing principle**: Every test belongs to a WL-ID. Tests that cannot
> be assigned to at least one canonical workload have no place in this suite.
> Internal implementation tests (e.g., unit tests for a single Rust function)
> belong to crate-level unit tests, not here. This document is the top-level
> navigation layer above module-specific L1 articles (formerly K-057
> tool-calling — deleted with no replacement during the H-KMA reorg, see
> issue #1177 — and K-058 release E2E, which was a collided ID: the
> release-E2E-strategy article was renamed to K-066 and survives at
> `release-e2e-strategy.md`, while a *different* deleted
> article, "agentic-tool-framework", also once used K-058).
>
> **Source of truth for workload definitions**: Issue #54 (LuoIvan 2026-04-25).
> Performance targets, quantization recommendations, and roofline analysis are
> canonical in that issue. This article covers *how to validate* against those
> targets, not what the targets are.

---

## 0. Scope boundary

This is an **L0.5** article — above module-specific L1 articles but below `test-methodology.md` (formerly K-060, renamed to K-068 during an ID-collision fix, then to its current slug path)
(the global L0 methodology). It does NOT duplicate `test-methodology.md` (formerly K-060, renamed to K-068 during an ID-collision fix, then to its current slug path) rules (C/R/V/N/M
classification, 3-tier pyramid structure, cross-framework vendoring flow).

It adds the **workload-centric layer** that `test-methodology.md` (formerly K-060, renamed to K-068 during an ID-collision fix, then to its current slug path) deliberately omits: which
combination of model × quant × feature-set × tier is meaningful for which
usage scenario, and which combinations are explicitly excluded.

---

## 1. Failure modes specific to this module

These are the failure modes at the *test-organization* level — not at the
engine level. They come from observed patterns of testing anti-patterns in
inference engine projects:

| # | Failure mode | Evidence / source |
|---|-------------|-------------------|
| FM-1 | **Combinatorial explosion** — testing all quant × feature × model combinations produces thousands of runs, most of which have no real usage scenario. Signal drowns in noise. | Industry survey: vLLM has 917 test files; most are rarely run and never catch production issues. |
| FM-2 | **Implementation-coupled tests** — tests assert on struct field names, internal function signatures, or module organization. At AI-generated-code scale (200-500 files per refactor), these break constantly, creating false-positive noise that kills trust in the suite. | Pattern: every large Claude Code refactor on LAIATH has broken tests that were correct but brittle. |
| FM-3 | **GPU gate creep** — framework logic (scheduler, KV cache eviction, API handler, session isolation) gets tested only in GPU-gated test suites, so CI cannot catch protocol regressions on every PR. | Observed: S1/S2/S3 accuracy scenarios require real GPU in current test structure. |
| FM-4 | **Missing conjunction enforcement** — performance target passes, accuracy fails (or vice versa), but the workload is reported as "mostly green." The thesis workload (WL-04) requires all three dimensions. | Issue #54 §5.1 explicitly warns against this. |
| FM-5 | **Silent feature-gate skips** — tests for blocked features (e.g., WL-06 while M4=0%) are silently skipped, hiding capability gaps from the test report. | Observed pattern in SGLang and vLLM CI. |
| FM-6 | **Model-specific tests that don't survive model upgrades** — test prompts, expected outputs, or fixture shapes are hardcoded for one model. When Qwen4 arrives, the entire suite needs manual porting. | Industry: oMLX's test suite required significant rework for each new model family. |

---

## 1.5 Canonical Workloads — Usage Pattern Definition

The 10 canonical workloads are derived from real agent usage patterns (Issue #54 §1.1).
These definitions are the source of truth for what each WL tests, why it matters,
and what workload shape drives the performance and accuracy requirements.

| WL-ID | Agent Usage Pattern | Why This Usage Matters | Input | Output | Turns | Concurrency | Cache Profile |
|-------|--------------------|-----------------------|-------|--------|-------|-------------|---------------|
| WL-01 | Simple assistant Q&A | User asks standalone questions (e.g., "What's the weather?") | 512 | 256 | 1 | Single session | Cold start |
| WL-02 | Conversational assistant | User has back-and-forth conversation (e.g., customer support, tutoring) | 256/turn (growing) | 256/turn | 5+ | Single session | Warm from turn 2 |
| WL-03 | Autocomplete coding (short) | User types in IDE, agent suggests completion (e.g., Cursor, Copilot) | 2K (file context) | 64–128 | 1 | Single session | Warm prefix cache |
| **WL-04** | **Interactive coding (long)** | **User works with coding agent on complex task (e.g., Claude Code, Cline, Aider)** | **8K (system + tools + context)** | **500+** | **3+** | **Single session** | **Warm (system + tool schemas stable)** |
| WL-05 | Real trace replay | Captured real user session (validation against production usage) | From JSONL trace | From trace | 10+ | From trace | From trace |
| WL-06 | Document summarization | User summarizes long document or analyzes codebase | 32K | 512 | 1 | Single session | Cold (one-off task) |
| WL-07 | MTP-boosted coding | Same as WL-04 but with speculative decode enabled | 8K | 500 | 3+ | Single session | Warm |
| WL-08 | Exact prompt repeat | User re-runs identical prompt (e.g., retry, template) | 512 (repeated) | 32 | 1 | Single session | Full cache hit (tier-2 logits) |
| WL-09 | Multi-session concurrency | Multiple independent users/agents running simultaneously (e.g., agent farm, server load) | 4×1K | 4×128 | 1 each | 4–8 parallel sessions | Cold per session |
| WL-10 | Session recovery | User restarts agent, resumes previous session (e.g., system crash recovery) | 512 | 128 | 1 | Single session | SSD tier cache restore |

**Key observation:** WL-04 and WL-05 are the thesis workloads — LAIATH claims to be
"built for agent workloads", which means WL-04 (interactive coding) must work well.
If WL-04 fails, the project thesis is falsified.

---

## 2. Test design principles (derived from failure modes)

Each principle is annotated with the failure mode it addresses and a
`test-methodology.md` (formerly K-060, renamed to K-068 during an ID-collision fix, then to its current slug path) §9 five-question check.

---

### P1 — WL-ID is the unit of validation, not feature or crate

**Rule**: Every test in this suite has a WL-ID in its docstring or test name.
Test coverage is reported per-WL-ID, not per-file or per-feature.

**`test-methodology.md` (formerly K-060, renamed to K-068 during an ID-collision fix, then to its current slug path) §9**:
- FM addressed: FM-1 (combinatorial), FM-4 (conjunction)
- Executable: add `// wl: WL-04` annotation; CI report groups by WL-ID
- Not an L0 rule: `test-methodology.md` (formerly K-060, renamed to K-068 during an ID-collision fix, then to its current slug path) defines *how to classify a test*; P1 defines *how to
  organize them*
- Source: Issue #54 §5 "cross-dimension coupling"
- Pushback condition: a test that is genuinely WL-agnostic (e.g., error parity,
  error code formatting) is exempt; annotate as `// wl: ALL`

---

### P2 — Tier follows necessity, not preference

**Rule**: A test is placed at the lowest tier that can meaningfully exercise
its invariant. A test that doesn't call any kernel code does NOT go behind the
GPU feature gate. Moving framework logic to T3 is a violation of the pyramid.

The boundary in LAIATH's crate graph (`docs/architecture/authoritative-architecture.md`):
- L1 (`laiath-kernels`) and L4 (`laiath-core`) when calling kernels → T2/T3
- L2–L3 (`laiath-sampling`, `laiath-cache`, `laiath-runtime`, `laiath-model`)
  and L5 (`laiath-api`) → T1

**`test-methodology.md` (formerly K-060, renamed to K-068 during an ID-collision fix, then to its current slug path) §9**:
- FM addressed: FM-3 (GPU gate creep)
- Executable: CI runs T1 on every commit; T2/T3 gated by which crates changed
- Not L0 duplicate: `test-methodology.md` (formerly K-060, renamed to K-068 during an ID-collision fix, then to its current slug path) §6 says "must use feature gates"; P2 says WHERE
  the boundary is in LAIATH's specific crate DAG
- Source: `docs/architecture/authoritative-architecture.md` tier table; llama.cpp CPU-reference pattern; oMLX mock-server
- Pushback condition: if a T1 mock's maintenance cost exceeds its coverage
  value, document explicitly and demote to T3

---

### P3 — Accuracy scenarios are framework invariants, always T1

**Rule**: S1 (parallel tool call JSON validity + distinct IDs), S2 (concurrent
session isolation), and S3 (multi-turn tool_response rendering) are invariants
of the `laiath-api` handler layer. They test how the framework handles token
sequences it receives from the engine — not whether the model generates good
tokens. A mock engine that emits scripted token sequences is sufficient.

**Consequence**: These scenarios must always be green before any GPU test is
run. If S1/S2/S3 fail, measuring throughput is meaningless — the thesis
workload (WL-04) is already broken.

**`test-methodology.md` (formerly K-060, renamed to K-068 during an ID-collision fix, then to its current slug path) §9**:
- FM addressed: FM-3 (GPU gate creep), FM-4 (conjunction)
- Executable: S1/S2/S3 are tests in `mock_engine_test.rs` or adjacent T1 file
- Not L0 duplicate: `test-methodology.md` (formerly K-060, renamed to K-068 during an ID-collision fix, then to its current slug path) defines that framework tests belong at the bottom
  of the pyramid; P3 identifies *which specific invariants* belong there
- Source: oMLX mock SSE server pattern; Ollama sched_test.go pattern
- Pushback condition: if LAIATH's engine-to-handler interface changes such
  that token-level mocking becomes impractical, re-evaluate (but keep HTTP
  wire-level tests)

---

### P4 — Canonical configuration per WL; no combinatorial expansion

**Rule**: Each WL has exactly one canonical configuration (model × quant ×
feature set) derived from Issue #54's usage analysis. Tests run against the
canonical configuration. Alternative configurations are tested only when there
is an explicit usage rationale (WL-04 also tests Q6_K because it is a real
documented deployment choice).

| WL | Canonical quant | Rationale | Alternative |
|----|-----------------|-----------|-------------|
| WL-01 | Q4_K_M | Throughput workload, no tools | — |
| WL-02 | Q4_K_M | No tools, multi-turn coherence acceptable | — |
| WL-03 | Q5_K_M | Code quality matters even at short output | — |
| WL-04 | Q5_K_M | Minimum for tool-call accuracy (Issue #54 §2.3) | Q6_K (memory allows; accuracy/speed tradeoff) |
| WL-05 | Q5_K_M | Same as WL-04 (real coding sessions) | — |
| WL-06 | Q5_K_M | Long-context + reasoning quality | — |
| WL-07 | Q5_K_M | Same usage as WL-04; MTP is internal | Q6_K (same as WL-04) |
| WL-08 | Q4_K_M | TTFT-sensitive, short output | — |
| WL-09 | Q4_K_M | Memory efficiency for N sessions | — |
| WL-10 | Q4_K_M | Restore speed over quality | — |

**`test-methodology.md` (formerly K-060, renamed to K-068 during an ID-collision fix, then to its current slug path) §9**:
- FM addressed: FM-1 (combinatorial explosion)
- Executable: CI matrix is WL-ID × canonical config, not cartesian product
- Not L0: `test-methodology.md` (formerly K-060, renamed to K-068 during an ID-collision fix, then to its current slug path) does not dictate quant choices
- Source: Issue #54 §2.3 quantization decision matrix

---

### P5 — Explicit blocked states, not silent skips

**Rule**: When a feature gate blocks a workload, the test reports `BLOCKED:
<reason>` and exits with a distinct code — not `SKIP`. The test report makes
visible exactly which workloads are inaccessible and why.

Feature → WL impact (blocking):

| Feature | Status | WL blocked | Symptom if absent |
|---------|--------|-----------|-------------------|
| M4 (sparse attention) | 0% | WL-06 | OOM at 32K context |
| M3 (continuous batching) | 90% | WL-09 concurrency | Requests serialize |
| M6 (grammar decode) | 60% | WL-04, WL-05, WL-07 T3 S1 | Malformed tool call JSON |
| M5 (speculative decode) | 75% | WL-07 T3 perf | 1.4× ratio target unachievable |
| M1/M2 (cache) | 80%/80% | WL-08 TTFT | Cache hit path not taken |

`XFAIL-STRICT` is used when a feature is incomplete but the workload runs
with some tests expected to fail. A surprise XPASS triggers immediate review.

**`test-methodology.md` (formerly K-060, renamed to K-068 during an ID-collision fix, then to its current slug path) §9**:
- FM addressed: FM-5 (silent skips)
- Executable: `bench_release.py` and test harness emit `BLOCKED` status
  per WL; CI report marks WL-06 as blocked, not absent

---

### P6 — Tests survive model upgrades by separating engine-invariant from model-specific

**Rule**: Tier 1 tests are model-agnostic by construction (mock engine, no
GGUF). Tier 2 fixture shapes are parameterized from model config, not hardcoded.
Tier 3 baselines are committed per-model as JSON artifacts (`release-e2e-strategy.md` (K-058 -> K-066 rename; note K-058 was a collided ID, see this doc's own §0 note above) P2).

When a new model arrives:
1. T1: zero changes (protocol, S1/S2/S3 are model-agnostic)
2. T2: update shape fixture file for new architecture (one file, one place)
3. T3: run `bench_baseline_generate.py --model <new>` → review → commit

**`test-methodology.md` (formerly K-060, renamed to K-068 during an ID-collision fix, then to its current slug path) §9**:
- FM addressed: FM-6 (model-upgrade brittleness)
- Executable: no model name or expected token string appears in T1 tests
- Source: TRT-LLM per-model reference YAML pattern; `release-e2e-strategy.md` (K-058 -> K-066 rename; note K-058 was a collided ID, see this doc's own §0 note above) P2

---

## 2.5 Feature Roadmap and WL Enablement (Issue #54 §4.2)

Features are not optional optimizations — they are required to enable specific usage patterns.
A feature at 0% does not mean "WL is slow"; it means "WL does not run at all."

### Essential Features (M1–M6)

| Feature | Name | Enables WL-IDs | Measured By | Blocks / Unblocks |
|---------|------|---------------|-------------|-------------------|
| M1 | Hierarchical KV Cache (L1/L2/L3) | WL-02, WL-04, WL-05, WL-06, WL-08, WL-10 | Cache hit ratio >50% on WL-04 turn 2+ | Unblocks WL-06, WL-10 |
| M2 | Prefix-Tree KV Reuse (Radix) | WL-02, WL-03, WL-04, WL-05, WL-08 | WL-03 ttft_warm < 20% of ttft_cold (≥80% speedup) | Unblocks WL-03, WL-08 |
| M3 | Continuous Batching | WL-01, WL-02, WL-03, WL-09 | WL-09 per-session throughput = WL-01 baseline | Unblocks WL-09 |
| M4 | Sparse Attention | WL-06 (required) | WL-06 runs at 32K without OOM | **BLOCKER for WL-06** |
| M5 | Speculative Decode (MTP/EAGLE-3) | WL-03, WL-04, WL-07 | WL-07 = 1.4–1.8× WL-04 baseline | Unblocks WL-07 |
| M6 | Grammar-Constrained Decode | WL-03, WL-04, WL-05, WL-07 | S1 & S3 tests pass; zero malformed JSON | Unblocks tool-use agents |

### Advanced Features (A1–A5)

| Feature | Name | Enables WL-IDs | Measured By | Effect |
|---------|------|---------------|-------------|--------|
| A1 | KV Quantization (TurboQuant) | WL-06 (enhanced) | WL-06 at 64K context (2× baseline) | Enhances long-context |
| A2 | Priority-Aware Scheduling | WL-09 (enhanced) | Mixed workload: interactive <100ms P95 | Enhances QoS |
| A3 | Multi-LoRA Serving | WL-04, WL-05 (enhanced) | Per-adapter routing; S2 tests pass with LoRA | Enhances multi-persona |
| A4 | Session Management | WL-04, WL-05 (enhanced) | Session hand-off API works | Enhances stateful agents |
| A5 | COT Preservation | WL-04 (enhanced) | Reasoning models (DeepSeek-R1) preserve thinking | Enhances reasoning |

### Feature × Workload Valid Combination Matrix

Legend:
- **R** = Required — workload cannot meet its target without this feature active
- **B** = Blocker — workload cannot run at all (OOM or missing capability)
- **E** = Enhances — workload meets baseline without it; feature improves the result
- **—** = Not applicable

|       | M1 KV Cache | M2 Prefix Reuse | M3 Cont. Batch | M4 Sparse Attn | M5 Spec Decode | M6 Grammar | A1 KV Quant | A2 Priority Sched | A3 Multi-LoRA | A4 Session Mgmt | A5 COT Preserve |
|-------|:-----------:|:---------------:|:--------------:|:--------------:|:--------------:|:----------:|:-----------:|:-----------------:|:-------------:|:---------------:|:---------------:|
| WL-01 | —           | —               | R              | —              | —              | —          | —           | —                 | —             | —               | —               |
| WL-02 | R           | R               | R              | —              | —              | —          | —           | —                 | —             | —               | —               |
| WL-03 | —           | R               | R              | —              | E              | E          | —           | —                 | —             | —               | —               |
| WL-04 | R           | R               | R              | —              | E              | R          | —           | —                 | E             | E               | E               |
| WL-05 | R           | R               | R              | —              | —              | R          | —           | —                 | E             | E               | —               |
| WL-06 | R           | —               | R              | **B**          | —              | —          | E           | —                 | —             | —               | —               |
| WL-07 | R           | R               | R              | —              | **R**          | R          | —           | —                 | —             | —               | —               |
| WL-08 | R           | R               | —              | —              | —              | —          | —           | —                 | —             | —               | —               |
| WL-09 | —           | —               | R              | —              | —              | —          | —           | E                 | —             | —               | —               |
| WL-10 | R           | —               | —              | —              | —              | —          | —           | —                 | —             | —               | —               |

Key observations:
- **M4** is the only hard Blocker — WL-06 cannot run without it (OOM at 32K)
- **M6** is Required for all tool-use workloads (WL-04/05/07) — without it, S1/S3 accuracy fails
- **M5** is Required for WL-07 by definition — without it, WL-07 is identical to WL-04
- **M3** is Required for any multi-session or concurrent workload (WL-01/02/03/09)
- **M1/M2** are Required for any cache-dependent workload (WL-02/04/05/08/10)
- **A features** are all Enhances — no workload is blocked by their absence

### Derived Gate Rules (for test reporting)

| Condition | WL impact | Test status |
|-----------|-----------|-------------|
| M4 = 0% | WL-06 cannot run (OOM at 32K) | `BLOCKED: M4=0%` |
| M3 < 100% | WL-09 concurrency doesn't work | `BLOCKED: M3 incomplete` |
| M6 < 100% | WL-04/05/07 S1 may produce malformed JSON | `XFAIL-STRICT: M6=60%` |
| M5 < 100% | WL-07 1.4–1.8× perf ratio unachievable | `XFAIL: M5=75%` |
| M1/M2 < 80% | WL-08 TTFT target unachievable | `XFAIL: M1=46%` |

`XFAIL-STRICT`: test runs, expected to fail, surprise XPASS triggers immediate review.  
`BLOCKED`: test cannot run at all — OOM or missing capability.

---

## 2.6 Test Scope Hierarchy

Three levels, each answering a different question. Failures at a wide level
are diagnosed by narrowing down through the levels below.

```
┌─────────────────────────────────────────────────────────────────────────┐
│                      LAIATH TEST SCOPE HIERARCHY                        │
│               narrow → wide  /  fast → slow  /  cheap → expensive      │
├─────────────────────────────────────────────────────────────────────────┤
│                                                                         │
│  ╔═══════════════════════════════════════════════════════════════════╗  │
│  ║                WORKLOAD LEVEL  (WL-01..WL-10)                    ║  │
│  ║  "Does this usage scenario deliver the right UX?"                ║  │
│  ║                                                                  ║  │
│  ║  T1 — mock engine, CPU only:                                     ║  │
│  ║    wl04_s1_*  parallel tool calls → valid JSON, distinct IDs     ║  │
│  ║    wl09_s2_*  concurrent sessions → no content leakage           ║  │
│  ║    wl04_s3_*  multi-turn chain    → tool call → text cont.       ║  │
│  ║                                                                  ║  │
│  ║  T3 — real GPU + GGUF:                                           ║  │
│  ║    WL-04 on a real GPU + GGUF                                    ║  │
│  ║    → tok/s ≥ 50, TTFT ≤ 200ms, greedy equiv. vs HF FP16         ║  │
│  ║                                                                  ║  │
│  ║  Trigger: every PR for T1  /  release gate for T3               ║  │
│  ╚═════════════════════════════╦═════════════════════════════════════╝  │
│                                ║                                        │
│                     composed of: features must all pass                 │
│                                ║                                        │
│  ╔═════════════════════════════╩═════════════════════════════════════╗  │
│  ║                FEATURE LEVEL  (M1–M6, A1–A5)                    ║  │
│  ║  "Does this feature meet its own contract?"                      ║  │
│  ║                                                                  ║  │
│  ║  T1 — mock engine, CPU only:                                     ║  │
│  ║    M1  kv_cache_correctness_test, tier3_durability_test          ║  │
│  ║    M2  scheduler_cache_integration                               ║  │
│  ║    M3  scheduler_stress                                          ║  │
│  ║    M6  streaming_tool_calls_test, e2e_tool_call_scenarios        ║  │
│  ║                                                                  ║  │
│  ║  T2 — GPU + synthetic weights (no real GGUF):                    ║  │
│  ║    M5  spec_decode_grammar_test, dflash_forward_test             ║  │
│  ║    Kernels: pytorch_q*.rs, dpas_prefill_test, dpas_long_prompt   ║  │
│  ║                                                                  ║  │
│  ║  Trigger: framework crate change → T1  /  kernel change → T2    ║  │
│  ╚═════════════════════════════╦═════════════════════════════════════╝  │
│                                ║                                        │
│                    built from: correct units → correct feature          │
│                                ║                                        │
│  ╔═════════════════════════════╩═════════════════════════════════════╗  │
│  ║                    UNIT LEVEL                                    ║  │
│  ║  "Is this function / module internally correct?"                 ║  │
│  ║                                                                  ║  │
│  ║  T1 only — always CPU, always < 1s:                              ║  │
│  ║    sampling   penalties.rs, params_conversion.rs                 ║  │
│  ║    grammar    json_schema, cache, factory, recursion_depth       ║  │
│  ║    api        schema serde, error formatting, UTF-8 flusher      ║  │
│  ║    cache      BlockPool, eviction policy, tiered logic           ║  │
│  ║    tokenizer  chat template rendering, BPE boundary              ║  │
│  ║                                                                  ║  │
│  ║  Trigger: every commit                                           ║  │
│  ╚══════════════════════════════════════════════════════════════════╝  │
│                                                                         │
├─────────────────────────────────────────────────────────────────────────┤
│  Failure diagnosis chain (wide → narrow):                               │
│  WL-04 T3 FAIL  →  which feature?  →  M6 feature test FAIL?            │
│                 →  which function?  →  unit test FAIL?                  │
│  Always find the cheapest test that reproduces the failure.             │
└─────────────────────────────────────────────────────────────────────────┘
```

**The key insight:** a workload test failure does not tell you *why*. Feature-level
tests isolate which feature broke. Unit tests isolate which function. This
three-level structure ensures every production bug has a cheap, fast regression
anchor at the lowest possible level.

---

## 3. Test pyramid instantiation (per WL-ID)

### T1 — Framework (CPU only, every PR, <30s)

| WL | T1 invariants | Existing coverage | Gap |
|----|--------------|-------------------|-----|
| WL-01 | SSE shape, finish_reason=stop, usage fields, 4xx on bad input | `mock_engine_test.rs`: 25+ tests cover SSE protocol and error shapes | **No WL-ID annotation**; tests not labeled as WL-01 |
| WL-02 | S3 multi-turn rendering, S2 session isolation | `e2e_tool_call_scenarios.rs`: scenario3_* (S3 at schema layer); `mock_engine_test.rs`: `test_streaming_concurrent_streams_unique_ids_no_leak` (partial S2) | S2 content-isolation (not just unique IDs) at HTTP wire level; cache-hit path assertion |
| WL-03 | Warm prefix path taken on second identical-prefix request | — | **Full gap**: no prefix cache hit test at T1 |
| WL-04 | **S1** JSON validity + distinct IDs; **S3** tool_response rendering | `e2e_tool_call_scenarios.rs`: scenario1_* (S1), scenario3_* (S3) at schema/parser layer | S1 and S3 at HTTP wire level through mock engine (scripted token → response) |
| WL-05 | Same as WL-04 on captured trace shape | — | **Full gap**: no trace replay T1 infrastructure |
| WL-06 | 32K request accepted; BLOCKED error if M4=0% | — | **Full gap**: no long-context request test; no M4-absent error assertion |
| WL-07 | MTP flag present → API output shape identical to WL-04 | — | **Full gap**: no MTP API-shape invariance test |
| WL-08 | Identical request → cache-hit path taken (flag asserted) | — | **Full gap**: no T1 cache-hit-path detection test |
| WL-09 | **S2** N=4 concurrent sessions, content isolation | `mock_engine_test.rs`: `test_streaming_concurrent_streams_unique_ids_no_leak` (unique IDs, 4 streams) | Tool-call content isolation (session A's tool call absent from session B's output) |
| WL-10 | Session restore path triggered; single-turn response correct | `tier3_durability_test.rs`, `tier3_warmup_test.rs` (SSD integrity) | HTTP-wire T1 test for session restore path |

### T2 — Kernel numerics (GPU, synthetic weights, on kernel change)

| WL | T2 invariants | Existing coverage | Gap |
|----|--------------|-------------------|-----|
| WL-01 | Per-kernel: attention output vs PyTorch reference; GEMV vs NumPy; MoE routing vs PyTorch | `pytorch_q4k_attn_gate_test.rs`, `pytorch_q5k_fa_output_test.rs`, `pytorch_q6k_attn_qkv_test.rs`, `pytorch_q6k_moe_down_test.rs` | Coverage limited to Q4_K/Q5_K/Q6_K attention; GEMV and full MoE dispatch numerical reference tests absent |
| WL-02 | Per-kernel: attention output vs PyTorch reference; GEMV vs NumPy; MoE routing vs PyTorch | (shared with WL-01) | (shared with WL-01) |
| WL-03 | Per-kernel: attention output vs PyTorch reference; GEMV vs NumPy; MoE routing vs PyTorch | (shared with WL-01) | (shared with WL-01) |
| WL-04 | Per-kernel: attention output vs PyTorch reference; GEMV vs NumPy; MoE routing vs PyTorch | (shared with WL-01) | (shared with WL-01) |
| WL-05 | Per-kernel: attention output vs PyTorch reference; GEMV vs NumPy; MoE routing vs PyTorch | (shared with WL-01) | (shared with WL-01) |
| WL-07 | Per-kernel: attention output vs PyTorch reference; GEMV vs NumPy; MoE routing vs PyTorch | (shared with WL-01) | (shared with WL-01) |
| WL-08 | Per-kernel: attention output vs PyTorch reference; GEMV vs NumPy; MoE routing vs PyTorch | (shared with WL-01) | (shared with WL-01) |
| WL-09 | Per-kernel: attention output vs PyTorch reference; GEMV vs NumPy; MoE routing vs PyTorch | (shared with WL-01) | (shared with WL-01) |
| WL-10 | Per-kernel: attention output vs PyTorch reference; GEMV vs NumPy; MoE routing vs PyTorch | (shared with WL-01) | (shared with WL-01) |
| WL-06 | Attention at seq=32K synthetic (when M4 exists) | — | Gated on M4; no fixture yet |
| WL-07 | MTP acceptance rate vs PyTorch speculative decode reference | `spec_decode_grammar_test.rs` (grammar-constrained speculative) | Acceptance rate measurement vs reference not isolated |

### T3 — Full E2E (GPU + GGUF, release gate)

| WL | T3 invariants | Existing coverage | Gap |
|----|--------------|-------------------|-----|
| WL-01 | Greedy equivalence; 20+ tok/s | `e2e_forward_test.rs`, `e2e_generate_cached_test.rs`, `e2e_30_test.rs` | No tok/s measurement in CI |
| WL-02 | Turn 2+ TTFT faster than turn 1; 20+ tok/s | `multiturn_corruption_test.rs` (correctness), `e2e_30_test.rs` (multi-turn) | TTFT comparison turn 1 vs turn 2 not measured |
| WL-03 | <100ms TTFT; 30+ tok/s | `perf_e2e_test.rs` (requires live server) | No autocomplete-specific (short prompt, warm prefix) scenario |
| **WL-04** | **S1+S3 on real model output; 50+ tok/s; greedy equivalence on tool prompt** | `e2e_30_test.rs` (general multi-turn); `perf_e2e_test.rs` (TTFT/TPS) | **No tool-call E2E test with real model + JSON validation** |
| WL-05 | 50+ tok/s on real trace; S1+S3 | — | **Full gap**: no trace corpus; no replay harness |
| WL-06 | 20+ tok/s at 32K; no OOM | — | **BLOCKED**: M4=0% |
| WL-07 | 70-90 tok/s (1.4-1.8× WL-04); S1+S3 | `spec_decode_grammar_test.rs` | No tok/s ratio measurement vs WL-04 baseline |
| WL-08 | <50ms TTFT on cache hit | `kv_cache_correctness_test.rs`, `e2e_generate_cached_test.rs` | No TTFT measurement for cache-hit latency |
| WL-09 | 20+ tok/s per session under 4× concurrent | `scheduler_stress.rs` | No per-session throughput measurement |
| WL-10 | <500ms restore; 20+ tok/s after | `tier3_durability_test.rs` | No end-to-end restore latency measurement |

---

## 4. Elimination rules — combinations explicitly excluded

Tests for these combinations must not be written. If found in review, they are
rejected with this K-article as the reference.

| Excluded combination | Reason |
|----------------------|--------|
| Any WL × Q4_0 | No real agent deployment uses Q4_0; accuracy too poor for any usage scenario |
| Any WL × F16 or FP8 | Doesn't fit 32GB UMA. Not a real Panther Lake deployment option. |
| WL-04 × Q4_K_M | Tool-call accuracy degradation risk identified in Issue #54 §2.3. A user choosing Q4_K_M for interactive coding is a misconfiguration, not a valid test scenario. |
| WL-05 × Q4_K_M | Tool-call accuracy degradation risk identified in Issue #54 §2.3. A user choosing Q4_K_M for interactive coding is a misconfiguration, not a valid test scenario. |
| WL-07 × Q4_K_M | Tool-call accuracy degradation risk identified in Issue #54 §2.3. A user choosing Q4_K_M for interactive coding is a misconfiguration, not a valid test scenario. |
| WL-01 × M5 (MTP) | Short-output/cache workloads don't benefit from speculative decode. Measuring MTP uplift here is noise. |
| WL-02 × M5 (MTP) | Short-output/cache workloads don't benefit from speculative decode. Measuring MTP uplift here is noise. |
| WL-08 × M5 (MTP) | Short-output/cache workloads don't benefit from speculative decode. Measuring MTP uplift here is noise. |
| WL-09 × M5 (MTP) | Short-output/cache workloads don't benefit from speculative decode. Measuring MTP uplift here is noise. |
| WL-10 × M5 (MTP) | Short-output/cache workloads don't benefit from speculative decode. Measuring MTP uplift here is noise. |
| WL-01 × M4 (sparse attention) | ≤4K context workloads. Sparse attention has no effect and is architecturally irrelevant. |
| WL-02 × M4 (sparse attention) | ≤4K context workloads. Sparse attention has no effect and is architecturally irrelevant. |
| WL-03 × M4 (sparse attention) | ≤4K context workloads. Sparse attention has no effect and is architecturally irrelevant. |
| WL-08 × M4 (sparse attention) | ≤4K context workloads. Sparse attention has no effect and is architecturally irrelevant. |
| WL-09 × M4 (sparse attention) | ≤4K context workloads. Sparse attention has no effect and is architecturally irrelevant. |
| WL-10 × M4 (sparse attention) | ≤4K context workloads. Sparse attention has no effect and is architecturally irrelevant. |
| WL-06 × M4=0% (T3 performance) | Doesn't run (OOM). Testing throughput against an OOM has no value. T1 BLOCKED error test is the right substitute. |
| WL-01 T1 S1/S3 tests | This workload has no tool calls in canonical usage. S1/S3 scenarios are inapplicable. |
| WL-06 T1 S1/S3 tests | This workload has no tool calls in canonical usage. S1/S3 scenarios are inapplicable. |
| WL-08 T1 S1/S3 tests | This workload has no tool calls in canonical usage. S1/S3 scenarios are inapplicable. |
| WL-09 T1 S1/S3 tests | This workload has no tool calls in canonical usage. S1/S3 scenarios are inapplicable. |
| WL-10 T1 S1/S3 tests | This workload has no tool calls in canonical usage. S1/S3 scenarios are inapplicable. |

---

## 5. Trigger model — when to run which tier

Tier is triggered by which crates changed, determined by static import graph
analysis, not by human judgment per PR.

```
Changed crates                                  → Required tiers

laiath-api, laiath-runtime, laiath-sampling,   → T1 only
laiath-cache, laiath-model                       (S1/S2/S3 full suite, all WL
                                                 protocol tests)
                                                 ~2–3 min, any CI machine

laiath-kernels, laiath-core                     → T1 + T2
(attention, GEMV, MoE kernel,                    (~10–20 min, requires Arc GPU)
 forward pass composition)

Release gate (manual/nightly)                   → T1 + T2 + T3 full matrix
                                                 (~2–4 hours, Arc GPU + GGUF)
```

**Key property**: a day of framework refactoring (scheduler redesign, API
handler rework, EngineRequest field changes) never touches `laiath-kernels`.
Every such PR runs T1 only. S1/S2/S3 accuracy scenarios are fully validated
without GPU.

---

## 6. Test report structure

Report is organized by WL-ID. Each WL shows its conjunction status:

```
WL-04 Interactive Coding — Thesis Workload
  ├─ [T1] S1 tool call JSON valid, IDs distinct        ✅ PASS
  ├─ [T1] S3 tool_response rendering correct           ✅ PASS
  ├─ [T1] M6 grammar fires on malformed sequence       ✅ PASS
  ├─ [T3] Throughput Q5_K_M                            ✅ 53.2 tok/s (≥50 req)
  ├─ [T3] Throughput Q6_K                              ✅ 47.8 tok/s (MTP: 68.4)
  └─ [T3] Greedy equivalence vs HF FP16               ✅ 25/25 match

WL-04 STATUS: ✅ PASS  (accuracy ∧ performance ∧ feature all pass)

WL-06 Document Summary
  ├─ [T1] 32K request accepted by handler              ✅ PASS
  ├─ [T1] M4-absent BLOCKED error emitted              ✅ PASS
  └─ [T3] 32K inference without OOM                   ❌ BLOCKED: M4 = 0%

WL-06 STATUS: ❌ BLOCKED (M4 required, M4 = 0%)
```

A WL's status is the conjunction. A partial pass is not a pass — it documents
which dimension is blocking.

---

## 7. Cross-framework coverage (what was borrowed)

| Pattern | Source | Adopted in LAIATH |
|---------|--------|-------------------|
| Mock SSE server (full HTTP path, no model) | oMLX `mlx-lm/tests/test_server.py` | `mock_engine_test.rs` ✓ (22+ tests) |
| Scheduler lifecycle with fake model handles | Ollama `server/sched_test.go` | `scheduler_stress.rs` (partial) |
| CPU-reference baseline for GPU kernels | llama.cpp `test-backend-ops.cpp` | `pytorch_*.rs` (partial) |
| Function call parser tests (pure logic) | SGLang `test_function_call_parser.py` | `streaming_sglang_ported.rs`, `streaming_*.rs` ✓ |
| Dummy-weight model loading | vLLM `tests/v1/core/` | Not adopted — Rust trait injection is the equivalent |
| Per-PR TPS regression gate | OpenVINO CI | Not adopted yet — target: `perf_e2e_test.rs` extension |
| YAML-per-model accuracy baselines | TRT-LLM reference YAML | Not adopted yet — target: `bench_baseline_generate.py` |

---

## 8. Novel-LAIATH tests (no upstream precedent)

These test scenarios exist specifically because of LAIATH's novel architecture:

| Test | Why novel | WL |
|------|-----------|-----|
| MoE top-k routing consistency across formats | GGUF MoE + Arc ESIMD combination has no upstream baseline | WL-04/07 T2 |
| GDN chunk continuity across chunked prefill boundaries | GDN is LAIATH-specific | `gdn_chunk_continuity_matrix_test.rs` ✓ |
| Multi-turn corruption regression (turn 3+ degenerate "!!" output) | LAIATH-specific bug in GpuSessionCache | `multiturn_corruption_test.rs` ✓ (R-class) |
| WL-06 BLOCKED error emission when M4=0% | Feature-gate blocking with explicit reportable status | WL-06 T1 (gap) |
| SSD tier cache single-owner durability | LAIATH's SSD tier design | `tier3_durability_test.rs` ✓ |
| TTFT/ITL histogram snapshot in laiath_metrics | Specific to `docs/architecture/authoritative-architecture.md` §3.6 latency-in-api-crate rule (that section number no longer exists as originally cited, §7.1; current content is at §3.6) | `ov_genai_api_phase1_test.rs` ✓ |

---

## 9. Remaining gaps and deferred plan

### P0 — Block thesis workload claim

| Gap | WL | What's missing | When to fix |
|-----|-----|---------------|------------|
| S1 at HTTP wire level | WL-04 | `mock_engine_test.rs` needs a test: POST /v1/chat/completions with tools schema → mock engine emits tool call token sequence → response body contains valid JSON tool calls with distinct IDs | Before claiming WL-04 T1 coverage complete |
| S2 content isolation (not just ID uniqueness) | WL-04/09 | Concurrent sessions where session A has a tool call result — verify it does not appear in session B's SSE stream | Before claiming WL-09 T1 complete |
| S3 at HTTP wire level | WL-04 | `mock_engine_test.rs` needs multi-turn POST sequence: turn 1 tool call → turn 2 with role:tool → verify turn 2 response is correct continuation | Before claiming WL-04 T1 complete |

### P1 — Important for coverage confidence

| Gap | WL | What's missing | When to fix |
|-----|-----|---------------|------------|
| WL-03 prefix cache hit T1 | WL-03 | Two identical-prefix requests → assert second request takes cache-hit path (KV reuse flag set, not a cold prefill) | When M2 reaches 100% |
| WL-07 MTP API-shape invariance | WL-07 | Test that toggling MTP produces identical API output shape (same SSE events, same JSON structure, same tool call format) | When M5 reaches 100% |
| WL-08 cache-hit path T1 | WL-08 | Mock engine: exact same request twice → verify framework takes cache shortcut path (not re-prefill) | When M1/M2 complete |
| WL-06 BLOCKED error T1 | WL-06 | POST with 32K context → assert specific BLOCKED error response when M4=0% | Before WL-06 can report accurate status |
| T3 tool-call E2E with real model | WL-04 | Run POST with tools schema against real GGUF → validate tool call JSON structure on model's actual output (not just parser tests) | Next release gate |

### P2 — Deferred (tracked)

| Gap | WL | Defer condition |
|-----|-----|----------------|
| WL-05 trace replay infrastructure | WL-05 | Defer until real user session corpus is available |
| WL-06 T3 32K inference | WL-06 | Gated on M4=100% |
| Per-PR TPS regression gate | All | Gated on `perf_e2e_test.rs` baseline commit infrastructure |
| WL-10 session restore T1 HTTP-wire test | WL-10 | Low priority; tier3_durability covers the SSD mechanism |
| GEMV numerical reference test | T2 | Partial gap: PyTorch fixtures exist for attention but not GEMV in isolation |

---

## 10. How to use this document

**For PR review**: check if the changed crates require T1, T2, or T3. If a
framework-only change adds a GPU-gated test, reject citing P2.

**For new feature work**: identify which WL-ID the feature enables or improves.
Write exit criteria at the right tier. Do not add tests for WL-ID/quant
combinations on the elimination list.

**For new model onboarding**: T1 is unchanged. Update T2 shape fixtures if
needed (one file). Run T3 baseline capture script and commit the JSON.

**For release readiness**: report status per WL-ID conjunction. A release is
ready when the thesis workload (WL-04) shows PASS across all three dimensions
and no WL with a non-deferred BLOCKER is marked BLOCKED.
