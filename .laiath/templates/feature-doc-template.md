---
type: template
lifecycle: CANONICAL
authority_policy: GOLDEN_REF
harness_env_candidate: true
---

# Feature Documentation Template

> **Purpose**: Observability contract for any LAIATH feature. Per Manifesto §5, every
> feature must declare which inference metrics it changes, how those changes are surfaced
> through observation APIs, and which log markers prove any test of this feature actually
> ran.
>
> **How to use**: Copy this file to `docs/features/<feature-slug>.md` as a
> starting point. The section *headers* below are illustrative — the audit (Batch 25 /
> issue #203) checks for the 9 **content elements** listed below, not for literal
> header strings. You may reorganize sections, rename them, add subsections, or split
> a section into multiple, as long as each content element is present somewhere in the
> doc. `chunked-prefill.md` and `continuous-batching.md` are reference exemplars that
> use a different section organization while carrying all the required content.
>
> **Audited by**: Lens 7 (Observability-contract) of the state audit via the
> `template_section_conformance` collector's per-element mode.

## Required content elements (Batch 25, per-element conformance contract)

The audit treats these 9 elements as the contract — not the section headers below. An
element is "found" when its content predicate matches somewhere in the doc (any
heading, any order). Elements E1–E8 are REQUIRED; E9 is RECOMMENDED during Batch 18
rollout (becomes REQUIRED after two reference exemplars migrate).

| Element | Predicate |
|---|---|
| **E1 Frontmatter** | Top-of-file YAML block carrying non-empty `feature_id`, `feature_name`, `status`, `last_reviewed`. |
| **E2 Inference-impact YAML** | Fenced YAML with `impact:` or `impacts:` key, at least one entry carrying `wl_id`, `model`, `quant`, `direction`. |
| **E3 Inference-impact narrative** | ≥3-sentence paragraph describing the mechanism (outside fenced code blocks, lists, tables). |
| **E4 Exposed metrics declaration** | At least one backtick-wrapped `laiath_*` identifier, OR explicit "no metrics declared because …" line. |
| **E5 Test log markers YAML** | Fenced YAML with `markers:` key carrying entries with `regex`, `emitted_by`, `log_artifact`; OR explicit "no markers declared because …" line. |
| **E6 Dependencies declaration** | At least one `Feature:` / `Kernel:` / `ADR:` cross-reference, OR explicit "no dependencies" line. |
| **E7 Cross-feature impact YAML** | Fenced YAML with `impacts:` carrying entries with `feature_id`, `kind`, `reason`; OR empty `impacts: []` with an `impacts_examined:` justification within 5 lines. |
| **E8 Covering tests or named gap** | At least one covering-test path resolving under `laiath/crates/**/tests/` or `laiath/crates/**/src/**.rs::test_*`, OR explicit "no covering test because …" line. |
| **E9 Correctness Contract (RECOMMENDED)** | Presence of a `correctness_claims:` YAML key anywhere in the doc (empty list with justification is legal). |

A doc that satisfies all 8 REQUIRED elements passes the audit even if it uses
different section titles (e.g., `## 1. Feature Summary` instead of
`## 1. Impact on Inference`). A doc that misses a REQUIRED element is flagged with
the specific element name in the audit output — not a coarse "all sections missing"
blob.

---

## Frontmatter

```yaml
feature_id: <short-slug-matching-filename>
feature_name: <Human-readable name; must match the row's feature_name in docs/features/feature-registry.yaml>
status: DONE | IN_PROGRESS | PLANNED | DEFERRED | BLOCKED | DEPRECATED
last_reviewed: <YYYY-MM-DD>
```

> **Author note**: when adding a new feature doc, also add a row to
> `docs/features/feature-registry.yaml` (the canonical machine-readable
> intent source). The registry's `claimed_delivery_level` 7-value taxonomy
> maps to this doc's 6-value `status:` via the `$defs.status_mapping` table
> in `docs/features/feature-registry.schema.json`; the
> `feature_registry_audit` Doctor collector enforces consistency (rule C3).

## 1. Impact on Inference

**Required**. Two-part contract (updated 2026-05-07 per issue #183): a structured YAML
block declaring the (workload, model, quant) tuples this feature affects, plus a
narrative paragraph describing the mechanism. Numbers live in the structured block so
the audit (Lens 5) can parse them; prose lives in the narrative.

### 1.1 Affected workload-model-quant tuples

```yaml
impact:
  - wl_id: WL-04
    model: Qwen3.6-35B-A3B
    quant: Q5_K_M
    direction: raises_throughput  # one of: raises_throughput | raises_ttft | lowers_tpot | neutral | unknown
    magnitude: "~2x decode tok/s"  # narrative OK; use null when unmeasured
    roofline_ref: docs/models/<model>/roofline/<slug>.md  # required when magnitude is a numeric claim AND status=DONE; null for PLANNED/narrative
    confidence: measured           # one of: measured | projected | unknown
```

One entry per (wl_id, model, quant) tuple. A feature that affects two models on the
same workload lists both. A feature with no measurable throughput/latency impact
(e.g., structured logging) declares one entry with `direction: neutral` and a reason
in the narrative (1.2).

**Audit contract** (Lens 5, performance):
- Every `wl_id` must resolve to a `workloads/def/wl-<NN>.md` doc.
- Every `model` + `quant` must appear in a `docs/models/<slug>.md` doc's §3 formats.
- Every numeric `magnitude` requires a `roofline_ref: docs/models/<model>/roofline/<slug>.md` where the report exists
  under `docs/models/` — UNLESS `confidence: projected` (PLANNED features) OR
  `direction: neutral`.

**Phased rollout**: the YAML block is RECOMMENDED now, REQUIRED once two reference
feature docs have migrated (`docs/features/mtp-speculative-decoding.md` and
`docs/features/gemma4-mtp-speculative-decoding.md` are the designated
exemplars; both relocated from `laiath/docs/features/` in Framework-v2 PR-1C-1
on 2026-05-15). Until then, Lens 5 surfaces missing YAML as UNVERIFIABLE with
`notes: "pre-183 template, migration pending"` rather than CONFLICT.

### 1.2 Narrative

One paragraph describing the mechanism — how this feature changes inference. Do not
restate magnitudes or WL-IDs here; the structured block in 1.1 owns those. The
narrative's job is "why does this change inference" and the qualitative story.

Example narrative:
> Tier-2 (CPU RAM LRU) moves KV pages out of the GDN+FA layers' hot working set
> without freeing the prompt-level cache, so repeated prefixes on WL-02/04/08 hit
> tier-2 instead of reprefilling. TTFT benefit on WL-08 comes from skipping the
> MoE experts' first-pass routing.

## 2. Exposed Metrics

**Required**. Which observation APIs surface this feature's impact. Name every metric
identifier exactly as it appears in code.

- `/v1/metrics` Prometheus counters/histograms: `<exact_metric_name>`, …
- `/v1/stats` JSON fields: `<exact.dotted.path>`, …
- Structured log events: `<event_name>`, …

Missing metrics from this list that exist in code, or listed metrics that don't exist in
code, are Lens 7 CONFLICTs.

## 3. Test Log Markers

**Required**. Regex markers that any real run of this feature's tests must emit into a
committed log artifact. The fake-result firewall — per Manifesto §5, no test claim is
trusted without a log marker that can't be plausibly invented by an agent faking output.

Declare markers in the shape accepted by the marker vocabulary (see
`laiath/crates/laiath-test-macros/docs/test-markers-schema.md` (K-083 ID retired) and `workloads/test_markers.yaml`,
loaded by `workloads/tests_e2e/conftest.py`):

```yaml
markers:
  - name: <marker_name>
    regex: "<regex that matches a line only a real run produces>"
    emitted_by: <test target or command that produces it>
    log_artifact: <path where the log is expected after a run>
```

## 4. Dependencies and Cross-Feature Impact

**Required, three subsections** (updated 2026-05-07 per issue #183). §4 was unidirectional
("what this depends on") before; it now also captures the impact this feature has on
existing features (4.2) and the impact existing features have declared on this one (4.3).
Rationale: the Gemma-4-MTP-invalidates-MTP-harness class of surprise only surfaces when
the doc declares it up-front.

### 4.1 Depends on

Other features, kernels, or ADRs this feature requires. Blank if none.

- Feature: `<feature_id>` (e.g., `kv-cache-coordinator`)
- Kernel: `<kernel_name>` (e.g., `attention_fa_dpas`)
- ADR: `ADR-<NNN>` if a decision gates or shapes this feature.

### 4.2 Impacts (bidirectional contract)

Declare existing features whose behavior, invariants, or test coverage this feature
changes. Name the nature of the impact so reviewers can target test coverage. Every
`feature_id` must resolve to a real `docs/features/<id>.md`.

```yaml
impacts:
  - feature_id: prefix-caching
    kind: invalidates
    reason: "linear attention breaks the exact-prefix-match guarantee on turn N+"
    coverage_added: "tests/linear_attn_prefix_cache_interaction.rs"
  - feature_id: continuous-batching
    kind: reshapes
    reason: "radix attention changes per-batch attention-mask layout"
    coverage_added: null  # null allowed ONLY for PLANNED features
```

`kind` is one of:
- `invalidates` — breaks an existing feature's guarantee. New test coverage is required
  and must be named in `coverage_added`.
- `reshapes` — changes measurement surface, data layout, or performance-model
  assumptions. Does not break correctness but existing benchmarks may need care.
- `co-activates` — two features exercised together produce a new code path not
  exercised by either alone. Name the test that exercises the combined path.
- `no-impact-known` — explicit declaration that the author examined and found no
  impact. This is NOT the same as omitting the entry; omission is a Lens 7 CONFLICT.

**Empty 4.2 is allowed only with explicit justification**:
```yaml
impacts: []  # with the line below directly underneath in the doc:
# impacts_examined: "Reviewed all DONE features in docs/features/feature-registry.yaml; none affected."
```
A silent empty `impacts: []` without the examined-declaration is a Lens 7 CONFLICT.

### 4.3 Triggered by others (audit-maintained)

When another feature doc's 4.2 names **this** feature, the audit inserts a backpointer
here. Authors do not write this section manually — the future `feature_impact_graph`
collector builds it from 4.2 edges across all feature docs.

Shape the collector will emit:
```yaml
triggered_by:
  - feature_id: <other_feature_id>
    kind: <invalidates | reshapes | co-activates>
    reason: <copied from the other doc's 4.2 entry>
    commit: <SHA of the commit that added the edge>
```

For pre-collector authors: leave this section with the literal line `_(audit-maintained;
will be populated by feature_impact_graph collector)_` and do not edit manually.

## 5. Status and Evidence

**Required**. Current status with the specific PR or commit that merged the implementation,
plus the test file(s) that cover it.

- Status: DONE | IN_PROGRESS | PLANNED | DEFERRED | BLOCKED | DEPRECATED
- Merge PR / commit: `#<N>` / `<sha>`
- Covering tests: `path/to/test_file.rs::test_name`, …
- Known gaps: freeform; empty means none.

## 6. Correctness Contract

**RECOMMENDED** (issue #195, Batch 18). Declared design invariants the audit can check
against code. Sections 1–5 cover "does the observability surface exist?"; this section
covers "does the implementation satisfy the design intent, and would a realistic failure
mode be caught?" Missing block surfaces as Lens 7 UNVERIFIABLE with
`notes: "pre-195 template, migration pending"` until the designated exemplars
(`mtp-speculative-decoding.md` and one more TBD) have migrated; after that, missing
becomes CONFLICT.

Each entry declares one load-bearing invariant the feature commits to. The audit walks
every entry and emits one correctness finding per invariant with
`correctness_axis` set. Rename `AUDIT-CLAIMS` is deliberate — `claim_registry` /
`audit_finding_tracker` already occupy the "claim" name in Doctor.

```yaml
correctness_claims:
  - id: <kebab-case-slug-unique-within-doc>
    type: design_invariant | state_invariant | resource_invariant | concurrency_invariant
    claim: "<one-sentence imperative describing what must be true>"
    correctness_axis: api_contract | state_transition | concurrency | resource_lifecycle | error_handling | observability | test_coverage
    code_refs:
      - <repo-relative-path-or-path:line:token>  # at least 1; accepts Batch-17 content-hint form
    expected_tests:
      - <repo-relative-test-path[::test_name]>   # positive coverage
    negative_tests:
      - <repo-relative-test-path[::test_name]>   # counterexample coverage; null-list allowed only with justification below
    counterexample_paths:
      - "<plain-language description of a failure path the implementation must prevent>"
    failure_mode: "<what breaks, user-visible or system-visible, if the invariant is violated>"
    metrics_or_markers:
      - <exact_metric_name or log marker regex>   # signals a live violation; empty allowed if no signal exists and that's called out in failure_mode
    owner_lens: features | models | performance | kernels | architecture | observability-contract
```

**Audit contract** (per-invariant walk, skill §4b correctness-claim sub-step):
- Every `code_refs` entry must resolve under Batch-17's `doc_citation_resolution` — file
  exists, line is in-range, optional `:token` appears within ±20 lines.
- Every `expected_tests` path must exist; the test function must be callable.
- Every `negative_tests` path must either exist OR the entry is empty with an explicit
  `negative_tests_examined: "<justification>"` line directly underneath. Silent empty
  list without justification is a correctness-CONFLICT (axis: `test_coverage`).
- Each `counterexample_paths` string must name a path the LLM can reason about against
  the `code_refs` code. If the LLM cannot find the counterexample path reachable from
  the code, the invariant is VERIFIED for that axis. If the counterexample IS reachable
  and no `negative_tests` entry covers it, that's a CONFLICT with
  `correctness_axis: test_coverage`.
- `metrics_or_markers` entries that name metrics must appear in §2; log markers must
  appear in §3. Mismatch → CONFLICT with `correctness_axis: observability`.

**Example** (for the MTP speculative-decoding feature):

```yaml
correctness_claims:
  - id: mtp-cache-isolation
    type: resource_invariant
    claim: "MTP draft KV must not be eligible for tier-2 eviction while the draft is in flight."
    correctness_axis: resource_lifecycle
    code_refs:
      - laiath/crates/laiath-engine-base/src/model/mtp.rs
      - laiath/crates/laiath-cache/src/tiered.rs
    expected_tests:
      - laiath/crates/laiath-api/tests/mtp_tiered_cache_interaction.rs
    negative_tests:
      - laiath/crates/laiath-api/tests/mtp_tiered_cache_interaction.rs::mtp_draft_kv_survives_tier2_pressure
    counterexample_paths:
      - "Tiered cache's eviction loop walks all KV pages and picks MTP draft pages as victims under memory pressure."
    failure_mode: "Accepted draft tokens reference evicted KV; main-model forward pass reuses corrupted KV slots; silent accuracy degradation."
    metrics_or_markers:
      - laiath_mtp_cache_isolation_violations_total
    owner_lens: features
```

Empty correctness block is legal when no invariant applies (rare — structured-logging
features are the typical example). Declare it explicitly:

```yaml
correctness_claims: []
# correctness_claims_examined: "Reviewed; feature only adds metric plumbing, no behavior contract."
```
