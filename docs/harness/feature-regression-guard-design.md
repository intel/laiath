---
doc_type: design_draft
status: DRAFT v2 (cargo-ULT only, see section 9; partly implemented: the `#[laiath_test]` marker exists in `laiath/crates/laiath-test-macros`, the rows marked proposed below are not written; the code wins)
last_reviewed: 2026-10-27
based_on: docs/features/*.md (code-verified at 2ebc96703 / b677e020a), .laiath/scripts/config_candidates.py, .claude/commands/laiath/validation-testset.md §5c, KERNEL_ULT_COVERAGE.md
type: reference
---

# Feature regression guards (ULT) — draft design

## 1. Problem

A developer new to LAIATH enabling a model or feature edits shared code (`state.rs`, `session_cache.rs`, `verify.rs`, ...). Nothing tells them which OTHER features that code carries or which existing tests would catch a regression. Today the knowledge is in people's heads.

## 2. What already exists (so the design extends it instead of replacing it)

| Piece | Where | What it gives | Gap for this problem |
|---|---|---|---|
| File → feature map | `.laiath/scripts/config_candidates.py` intersects touched files with `feature-registry.yaml` `evidence.code_refs` and `platform-properties.json` | `CANDIDATE` features per plan, `UNMAPPED-FEATURES` | Output is "config matrix" cases (e2e arms), not "which cheap tests guard this feature". |
| ULT rows | WP brief `## ULT` table; §5c `ULT selection`: "the tests the change adds, plus the fewest existing tests that cover the code it changes" | A place to put tests, run by the Build+ULT stage | The author must already KNOW which existing tests cover the changed code. No lookup exists. |
| Feature evidence | registry `evidence.tests` (file names only) | A list of test files per feature | No invariant, no command, no cost/machine, no shared-code flag. |
| Kernel ULT inventory | `KERNEL_ULT_COVERAGE.md` | Kernel symbol → test → shapes → gate | Kernel level only; engine/scheduler/cache behaviour is not inventoried. |
| CI | none (the GitHub Actions workflows `rust-ci.yml` and `agentic-tests.yml` were removed 2026-11-27; they failed every run) | Test runs happen in the quality-test run. | No per-PR gate; architecture and behavioural guards are not enforced per PR. |
| Task-level testset | `validation-testset.yaml` (smoke/full e2e, neighbours by `feature` tag) | e2e regression neighbours | Heavy (GPU + model); decided per task, not a standing contract. |

Test cost facts that shape the design (sampled): `cb_batch_n_ud_equiv_test.rs`, `qwen_verify_parity.rs` need `feature = "sycl"`, are `#[ignore]`d and read env (model path); `scheduler_concurrent_chunking_test.rs`, `radix_tree_test.rs` (35 tests) and `radix_lock_ref_test.rs` are plain CPU tests. So guards fall in three cost tiers (section 4).

## 3. Shared-code hot spots (evidence: which feature docs cite which files)

Computed by extracting file names cited in the refreshed `docs/features/*.md` (19 feature docs). A file cited by many features is where a change is most likely to regress something else.

| File | # features citing it | Features |
|---|---|---|
| `laiath-engine-base/src/lib.rs` (init, gates, defaults) | 18 | nearly all |
| `laiath-engine/src/state.rs` (driver loop, handle_open, finalize) | 17 | chunked-prefill, CB, MTP, Gemma4 MTP, DFlash, cascade, radix, GDN snapshots, SWA ring, hierarchical-kv, radix-nvme, MoE offload, 3-tier, TurboQuant, DropKV, vision, xgrammar |
| `laiath-api/src/bin/laiath-api.rs` (CLI flags/gates) | 14 | CB, chunked-prefill, MTP, DFlash, DropKV, radix, TurboQuant, vision, ... |
| `laiath-api/src/engine.rs`, `metrics.rs` (feature trace, metrics) | 10 each | CB, chunked-prefill, MTP, MoE, vision, ... |
| `qwen/verify.rs` | 9 | CB, cascade, MTP, DFlash, TurboQuant, DropKV, MoE, vision |
| `model/session_cache.rs` | 9 | CB, cascade, radix, GDN snapshots, SWA ring, radix-nvme, TurboQuant, DropKV, MTP |
| `qwen/batched_decode.rs`, `qwen/decode.rs` | 7 each | CB, cascade, TurboQuant, MoE, vision, DropKV, Gemma4 |
| `dropkv_gate.rs` | 6 | CB, MTP, DFlash, DropKV, TurboQuant |
| `layers/moe_qwen.rs` | 5 | CB, MoE offload, 3-tier, SMoE-cpu, expert loading |
| `laiath-cache/src/radix.rs` | 5 | radix, GDN snapshots, SWA ring, hierarchical-kv, radix-nvme |

Reading: init/admission gates (`lib.rs`, `state.rs` `handle_open`, `dropkv_gate.rs`, CLI) and the three forward bodies (`verify.rs`, `batched_decode.rs`, `decode.rs`) are the cross-feature seams.

## 4. Proposed design

### 4.1 Guard model

A **guard** is a test that fails when a named invariant of a feature breaks. Each feature owns a small set of invariants (aim 3-8); each invariant has one or more guards. Guard kinds:

| Kind | Example invariant | Typical test |
|---|---|---|
| `gate` | "feature X refuses combination Y at init / admission" | pure-function or init-time unit test (CPU) |
| `logic` | "scheduler emits decode before prefill and respects the budget" | CPU unit test |
| `equiv` | "batched N-session output == solo output" | GPU + model equivalence (`cb_batch_n_*_equiv_test`) |
| `kernel` | "cascade tail kernel matches oracle at these shapes" | kernel ULT (`-p laiath-kernels --features sycl`) |
| `observe` | "the metric/trace field the doc names is actually fed" | CPU/mock test on the metrics path |

Every kind is a Rust test run by `cargo test`. Python e2e cases (`workloads/tests_e2e/`), CI-profile JSONs and perf sweeps are NOT guards; they are validation-testset cases for the task, judged by the testset, not per-edit regression nets.

Cost tiers (drives how often a guard runs):
- **L** — local CPU, < 1 min, no GPU/model. Run on every change that touches the feature's files (and can run in CI).
- **G** — GPU kernel ULT or small GPU test, no model weights (< 2 min).
- **E** — GPU + model equivalence as a Rust test (`needs_gpu="inference"`, env-gated model path), minutes. Run in the fix loop / smoke, not per edit.

The L/G/E tiers map onto the existing `#[laiath_test]` markers: L = `tier="T1"` + `needs_gpu="no"`; G = `tier="T2"`; E = `tier="T3"` / `needs_gpu="inference"` (see section 9.1).

### 4.2 Registry extension (single source of truth)

Add a structured `evidence.guards` list per feature row in `feature-registry.yaml` (schema `docs/features/feature-registry.schema.json`). Draft entry:

```yaml
guards:
  - id: CB-I1
    invariant: "batched N-session decode == solo decode (greedy)"
    kind: equiv
    tier: E
    machine: gpu
    est_min: 6
    command: "cargo test -p laiath-core --features sycl --test cb_batch_n_ud_equiv_test -- --ignored"
    needs_env: [LAIATH_TEST_MODEL]            # as read by the test
    shared_with: [mtp, radix, turboquant]       # other features whose files this guard also exercises
    status: existing                            # existing | proposed
```

`status: proposed` rows are the explicit "known unguarded" list; they show up in the feature doc and as work items.

### 4.3 Tooling (revised in section 9: no Python)

Superseded by section 9. The v1 text proposed a `feature_guards.py`; guards and their lookup are now cargo-only: a guard is a `cargo test` ULT carrying a feature marker, the per-feature run line is a single `cargo test` command stored in the registry, and the registry/test consistency check is itself a cargo test. The diff-to-guards lookup, if built, is a Rust `cargo xtask` (phase 3). `config_candidates.py` (existing, Python) keeps producing the plan's config matrix; it is not part of the guard definition or run path.

### 4.4 Feature doc section (what the developer reads)

Append to each `docs/features/<feature>.md`:

```
## Regression guards
| ID | Invariant | Guard (command) | Tier / cost | Breaks when you change | Also exercises | Status |
| ... |
**Run before you push, if you touch:** <file list> -> <L/G guard commands>
**Shared code hot spots:** <files + the other features that depend on them> (link to feature-regression-guard map)
**Known unguarded:** <proposed guards with the invariant and why none exists>
```

Generated from the registry (`guards`) by a script, so doc and registry cannot drift; the human-written part is the invariant sentence and "breaks when".

### 4.5 Cross-feature interaction guards

Most cross-feature breakage happens at init/admission gates, which are CPU-testable. Proposed `gate` guards, one per refusal or fall-back rule the docs found (all currently "proposed" unless a test exists):

| Interaction | Rule (evidence) | Guard idea (tier L) |
|---|---|---|
| CB x grammar / sampled | grammar or temperature>0 session never enters the batched path (`state.rs:4706-4776`) | extract the eligibility predicate as a pure fn; table-test it |
| CB x TurboQuant | any TQ-paged session forces per-session SDP for the whole batch (`batched_decode.rs:594-605`) | predicate test |
| DropKV x CB / MTP | `--dropkv-budget` refused at `max_concurrent > 1` (`dropkv_gate.rs:138-140`) | gate test (`dropkv_gate.rs` is already cited by 6 features) |
| Gemma 4 offload x concurrency | refused at init with `max_concurrent >= 2` (`lib.rs:1557-1567`) | init-validation test |
| radix x vision | image runs keyed by image hash, guard counter `radix_image_guard_fired` | key-view tests exist (`radix_key_view_tests`); add post-hit position test |
| radix x DropKV | an evicting request never publishes | publish-gate test |
| MTP x grammar | grammar request refused by MTP admission | admission predicate test |
| `LAIATH_DISABLE_CB` | disables all four cross-session gates | gate test |

### 4.6 Where guards run

| Where | What | Cost |
|---|---|---|
| `cargo test` per touched crate (GitHub `rust-ci.yml` was removed 2026-11-27; run locally or in the quality-test run) | all tier-L guards of features whose files the PR touches (`cargo test` per touched crate / feature filter), plus the existing D8/D9 gates | seconds-minutes |
| Build+ULT stage (harness) | the tier L + G run lines of the features the WP touches (from the feature docs' "run before you push" lists) | minutes |
| Fix loop / smoke (GPU box) | tier E rows only for features in `CANDIDATE`s | per task |
| Nightly / release | all E guards | hours |

## 5. Worked examples (existing tests verified to exist; gaps flagged)

### 5.1 continuous-batching

| ID | Invariant | Guard | Tier | Status |
|---|---|---|---|---|
| CB-I1 | batched decode == solo | `laiath-core/tests/cb_batch_n_ud_equiv_test.rs` (sycl, ignored, env) | E | existing |
| CB-I2 | batched N x M verify == solo / M-invariant | `cb_batch_n_m_verify_paged_equiv_test.rs`, `cb_batch_n_m_draft_paged_equiv_test.rs` (does not compile with `--features sycl` at `55ebe6c05`, see section 10), `laiath-engine-base/tests/qwen_verify_parity.rs`, `qwen_verify_m_invariance.rs`, `gemma4_verify_parity.rs` | E | existing |
| CB-I3 | N-session GDN / conv kernels match reference | `laiath-kernels/tests/gpu_gdn_batch_n_m_test.rs`, `gpu_conv1d_silu_batch_n_m_test.rs`; cascade: `cascade_shared_tail_phase1_ult.rs`, `gqa6_cascade_batch_parity_test.rs` | G | existing |
| CB-I4 | scheduler order/budget/admission | unit tests in `laiath-runtime/src/scheduler.rs` (28 `#[test]`), `laiath-core/tests/scheduler_concurrent_chunking_test.rs` | L | existing |
| CB-I5 | eligibility predicate (greedy, no grammar, N>=2, capacity) | none (logic inline in `state.rs:4706-4776`) | L | **proposed** |
| CB-I6 | `LAIATH_DISABLE_CB` fully disables all four gates | none found | L | **proposed** |
| CB-I7 | admitted/rejected counters fed in production | none; counters are test-only today | L | **proposed** |

### 5.2 radix

| ID | Invariant | Guard | Tier | Status |
|---|---|---|---|---|
| RX-I1 | tree insert/match/split/evict correctness, lock_ref | `laiath-cache/tests/radix_tree_test.rs` (35 tests), `radix_lock_ref_test.rs`, `radix_eviction_test.rs`, `radix_eviction_releases_refs.rs`, `radix_concurrency_test.rs` | L | existing |
| RX-I2 | pool conservation under pressure | `pool_conservation_test.rs`, `pool_pressure_reactive_evict_test.rs`, `blockpool_atomic_refcount_concurrency.rs` | L | existing |
| RX-I3 | tier demote/restore (host, NVMe) | `radix_demote_path_test.rs`, `radix_host_demote_test.rs`, `radix_host_restore_test.rs`, `radix_host_tier_pressure_test.rs` | L | existing |
| RX-I4 | cache layer stays session-agnostic | `d9_layering_gate_test.rs` (reported failing when this page was written; re-check), `d9_noop_identity_test.rs` | L | existing, needs fix |
| RX-I5 | GDN snapshot policy resolution | `gdn_policy_tests` in `laiath-engine/src/state.rs` | L | existing |
| RX-I6 | hit then replay == cold prefill (engine level) | `laiath-engine/tests/radix_reuse_observability.rs`: scaffold only, body is `panic!("scaffolding only")`, now `status="blocked"` | E | **missing** (was listed as existing) |
| RX-I7 | decode positions correct after a hit on an image prefix | none | E | **proposed** |

### 5.3 turboquant

| ID | Invariant | Guard | Tier | Status |
|---|---|---|---|---|
| TQ-I1 | fp8 key / paged fused SDP match reference | `laiath-kernels/tests/gpu_turboquant_fp8_key_ult.rs`, `gpu_turboquant_paged_sdp_ult.rs` | G | existing |
| TQ-I2 | TQ + radix + MTP together | `gpu_turboquant_radix_mtp_integration.rs` | G/E | existing |
| TQ-I3 | unsupported shape returns Err and batch falls back | none | L/G | **proposed** |
| TQ-I4 | radix partial-tail copy keeps K/V/scale layout | none (known mismatch) | G | **proposed** |
| TQ-I5 | `--tq-min-context` sub-threshold session still has bf16 backing | none | L | **proposed** |

## 6. Rollout (phased, each phase useful alone)

1. **Inventory (docs only).** For the 10 scored features, fill the "Regression guards" section from the existing tests (as in section 5). Output: the tables above for every feature, incl. the `proposed` rows. No schema change.
2. **Registry + lint.** Add `evidence.guards` to the schema; migrate phase-1 tables into the registry; add the lint (paths exist, every feature guarded or justified). Generate the doc sections from the registry.
3. **Diff-driven lookup (optional, Rust `cargo xtask`, see section 9).** Wire into plan/WP `## ULT` selection and `check`.
4. **Close the cheap gaps.** Implement the tier-L `proposed` guards (predicate extraction + table tests, init refusals). These need small refactors (pull inline predicates into pure functions) and are the real regression nets.
5. **CI.** Run tier-L guards with `cargo test` per touched crate (the GitHub `rust-ci.yml` path-filter job was removed 2026-11-27); keep G/E on the GPU box.

## 7. Open questions

1. Registry vs doc as the source of truth (this draft: registry, doc generated). Alternative: doc-only tables with a lint that parses them.
2. Granularity: per feature (this draft) or per shared hot spot (a "guard pack" attached to `state.rs` etc.)? The hot-spot table suggests both: a lookup can union them.
3. Which tier-E guards are cheap enough to run per WP on the GPU box (needs timing from a real run; the est_min above are not measured).
4. Whether `d9`-style architecture gates (already in CI) should be the template for tier-L behaviour gates.
5. Ownership: who updates `guards` when a feature changes (proposal: the WP touching the feature, enforced by the lint).
6. Test hygiene prerequisite: fix the failing `d9_layering_gate_test` first, or CI can't use it as a model gate.

## 8. The 10 scored features (feature_enablement_scores_v2.xlsx)

### 8.1 Doc coverage check (`docs/features/` vs the sheet)

| Sheet row | Doc | Verdict |
|---|---|---|
| MoE SSD offload (iGPU) | `moe-expert-ssd-offload.md` | covered |
| SMOE substitution (iGPU) + GPU top-16 router | section of `moe-expert-ssd-offload.md` (bundle flag `:34`, substitution `:142`, top-16 softmax `:115`) | **no own doc**, covered as a subsection (still open) |
| dGPU 3-tier KV (VRAM pool + host RAM + NVMe) | `hierarchical-kv.md` (tiers, host store, pins) + `radix-nvme-offload.md` | covered since 2026-10-27 (new §3.x on the real-VRAM KV pool) |
| dGPU 3-tier MoE offload | `dgpu-smoe-3tier-table-mode.md` (prefetch is §3.6) | covered |
| dGPU CPU compute expert | `smoe-cpu-expert-compute.md` | covered |
| Host-RAM KV/GDN tier + device-only pin | `hierarchical-kv.md` (host tier `:56-63`, pins `:62`) + `gdn-snapshot-retention-policy.md` | covered |
| DSpark | `dspark-speculative-decoding.md` | **split out 2026-10-27** (was §3.3 of the DFlash doc) |
| DFlash2 solo / batch | `dflash-speculative-decoding.md` | covered (one doc for both rows) |
| DropKV | `dropkv-kv-eviction.md` | covered |

No row is fully missing a doc. Gaps to decide: (a) a dGPU KV-pool-in-VRAM section (suggest a short section in `hierarchical-kv.md`, not a new file, since the sheet notes the two KV rows overlap), (b) whether SMOE substitution and DSpark deserve their own files (they have their own guards/gates, so a separate doc makes the "Regression guards" section easier to find). Reverse direction: docs with no sheet row are the basic features the sheet excludes (CB, MTP, radix, chunked prefill, ...) plus meta docs (`feature-pool`, matrix, dashboard).

### 8.2 Shared seams among these features

From the 7 docs behind the sheet (text before each `## 10 Tests`): `state.rs` (6 of 7 docs), `lib.rs` (6 of 7), `api.rs` (4), `metrics.rs`, `moe_qwen.rs` and `expert_host_pool.rs` (3 each). So for this feature set the dangerous seams are: engine init/budget order in `lib.rs` (the dGPU MoE budget reserves the same 2 GiB host constant as the KV host tier, `hierarchical-kv.md:63`), the driver/admission code in `state.rs`, and `moe_qwen.rs` + `expert_host_pool.rs`, which iGPU offload, dGPU 3-tier and CPU experts all run through.

### 8.3 Guard inventory per feature (existing tests are taken from each doc's Tests section; file existence spot-checked, behaviour not re-run)

| Feature | L (CPU, no model) | G (GPU kernel, no model) | E (GPU + model) | Candidate gaps (to verify before filing) |
|---|---|---|---|---|
| MoE SSD offload (iGPU) + SMOE substitution | `moe_offload_policy.rs` (`resolve_offload_matrix`), `smoe_cli.rs` `cli_smoe_*`, `moe_offload_metrics_test.rs`, in-file tests of `expert_ssd_store/host_pool/tiers/table/slot_pool/ssd_io_pool` | `moe_null_skip_test.rs` | CI profiles `Q4_K_M-RADIX-MTP-SMOE*`, `wl-14`, `wl-17` | iGPU env-only form gives offload WITHOUT substitution/arena (`:66-67`): pinned by `resolve_offload_matrix` row `igpu_explicit_on_env_unset_no_subst` (checked 2026-10-27) |
| dGPU 3-tier MoE (+ prefetch) | `expert_tiers.rs`, `expert_table.rs` (substitution reference), `expert_prefetch.rs`, `smoe_cli.rs` `cli_smoe_moe_prefetch_*` | `moe_tier_ops_test.rs`, `moe_prefetch_test.rs`, `moe_prefetch_overlap.rs` | none listed | host-reference vs device substitution parity at the table level; Gemma 4 offload has no validation profile (sheet Notes) |
| dGPU CPU compute expert | `cpu_expert.rs` matrices (init decision, policy transition, abandon, timeout latch) | `cpu_expert_test.rs`, `cpu_expert_pool_test.rs`, `moe_cpu_expert_test.rs` | none listed | `layer_emu` flake (memory: export data lands after seq), so that guard is not trustworthy until fixed |
| Host-RAM KV/GDN tier + device-only pin (+ dGPU 3-tier KV) | `radix_host_demote/restore/tier_pressure/tier_internal_node`, `radix_wave5_gdn_host_tier`, `radix_pin_device_only`, `radix_pin_device_only_real_pressure`, `pool_conservation`, `blockpool_atomic_refcount_concurrency` | none | `laiath-engine/tests/radix_reuse_observability.rs` (ignored) | host budget shared with MoE tier (`lib.rs:1703`): the budget math is tested (`expert_tiers.rs:1284`), the wiring is not |
| DSpark | `config.rs` `dspark_init_decision_table`, `dspark_route_table`, `weights_dflash.rs` tests | `gpu_gqa_nc_native_parity_test.rs`, `gpu_attention_noncausal_test.rs` | `dspark_oracle_forward_test.rs` (env-gated) | since issue 375 DSpark serves `temperature > 0` and logprobs requests on its solo path, with the accept rule pinned by the `laiath-sampling` `spec_accept_tests`; the `state.rs` call site is not covered by a test |
| DFlash2 solo / batch | `dropkv_gate.rs` `dflash2_force_scheduler_table`, `state.rs` `dflash2_*cap*` | `dflash2_gqa_noncausal_nsess_parity_test.rs`, `gpu_dflash2_grouped_dyn_conv_test.rs`, `dflash2_largem_proj_arm_equiv.rs` | `dflash2_draft_batched_equiv_test.rs` (N=2,3,4), `qwen_verify_parity.rs`, `test_perf_sweep.py::test_dflash2_accept_guard_qwen38` | tests return early when env vars are missing, so a green run is not evidence: the guard runner must treat "skipped" as NOT RUN |
| DropKV | `dropkv.rs`, `dropkv_round.rs`, `dropkv_gate.rs` mod tests, `session_cache.rs` ring tests, `config.rs` `dropkv_qwen35_27b_fa_layout` | `dropkv_ult.rs` (KD1/KD2, 27B and 35B shapes) | CI profile `...DFLASH2-SWEEP-DROPKV.json` | publish gate and reject table already unit-tested; nothing ties DropKV to MoE offload (35B) combined |

Reading: the L tier is already rich for the offload and KV-tier features; the missing piece is NOT more tests first, it is the lookup ("touching `moe_qwen.rs` means run these 9 L/G rows") and the rule that an env-skipped test counts as not run.

### 8.4 Sample feature-doc section (DropKV, to be generated from the registry)

```
## Regression guards
| ID | Invariant | Guard | Tier | Breaks when you change |
| DK-I1 | score/move kernels match CPU reference at 27B and 35B shapes | `cargo test -p laiath-kernels --features sycl --test dropkv_ult` | G, ~2 min | dropkv kernels, FA layout |
| DK-I2 | eviction plan protects sinks/recent, charge == release | `cargo test -p laiath-cache dropkv` | L, <1 min | `laiath-cache/src/dropkv.rs` |
| DK-I3 | round: tail released, commit only after device copy | `cargo test -p laiath-engine-base dropkv_round` | L | `dropkv_round.rs`, `session_cache.rs` ring |
| DK-I4 | refused at max_concurrent > 1; evicting request never publishes | `cargo test -p laiath-engine dropkv_gate` | L | `dropkv_gate.rs`, `state.rs` handle_open |
Run before you push, if you touch `state.rs`/`session_cache.rs`: DK-I2..I4 (L) plus RX-I1 (radix, shares publish path).
Shared hot spots: `state.rs`, `session_cache.rs`, `verify.rs` (see section 3). Known unguarded: DropKV x MoE offload on 35B.
```
(Superseded by the real pilot in `docs/features/dropkv-kv-eviction.md` section 11, where the L commands were run and pass: laiath-cache 6, laiath-engine-base 17, laiath-engine 10 tests. Source of truth decision: registry; this doc and the feature docs are generated from it.)

## 9. Revision 2 (2026-10-27): guards are cargo test ULTs only

Decision from review: a feature guard is a `cargo test` ULT, not a Python tool or a pytest case. Findings that shape the design (all read from the tree):

### 9.1 A cargo-native test metadata system already exists, and its feature axis is too coarse

- `#[laiath_test_macros::laiath_test(wl, suite, tier, status, needs_gpu, model, feature, ...)]` (222 files use it) is purely additive: it registers a `TestMeta` in a linkme slice `laiath_test_meta::LINKME_REGISTRY` and validates values at compile time against `workloads/test_markers.yaml`. A dump test (`__dump_laiath_meta`, `dump_meta_test!`) prints the registry as JSONL via `cargo test`.
- Its `feature` marker is an enum of coarse axes only: `M1-cache-l1 .. M7-ssd-moe`, `A1..A6`, `VIT`, `none`. Counts of `feature=` in the Rust tests: `none` 838, `M3-batching` 261, `M2-cache-l2` 108, `M6-grammar` 84, `M1-cache-l1` 45, `M5-spec-decode` 40, `M7-ssd-moe` 16, `A1-kv-quant` 14.
- None of the scored features has its own value. Examples: the DropKV tests are tagged `M1-cache-l1` (dropkv.rs also `M2-cache-l2`), the DropKV gate tests are `none`, DSpark tests are `M5-spec-decode` (shared with MTP), and the host-tier radix tests, `moe_tier_ops_test.rs`, `cpu_expert_test.rs` carry no `laiath_test` attribute at all. So "which tests guard DropKV" cannot be answered from the existing tags.

### 9.2 Design

1. **Tag membership on the test.** Add per-feature ids to the `feature` enum in `workloads/test_markers.yaml` (additive; `conftest.py` and the macro's `build.rs` both read that file, so check both still accept it): `dropkv`, `dspark`, `dflash2`, `host-kv-tier`, `kv-pool-vram`, `moe-ssd-offload`, `smoe-substitution`, `dgpu-moe-3tier`, `cpu-expert`. A guard is a Rust test with `feature = "...,<id>"` and `suite` containing `Pre-Checkin`. Tagging an existing test is a one-line attribute edit (the macro never wraps the test).
2. **Registry holds the invariant text and the one-line run command per feature**, not the test list: `evidence.guards[]` = `{id, invariant, tier, command}`. Membership comes from the tags, so a new test is a guard the moment it is tagged.
3. **Run line = one cargo command.** Checked: `cargo test -p laiath-cache -p laiath-engine-base -p laiath-engine --lib dropkv` runs all DropKV L guards in one invocation (6 + 17 + 10 tests, passed 2026-10-27, about 20 s of test time on a warm build). GPU kernel guards add `--features sycl --test <name>`.
4. **Consistency is itself a cargo ULT.** One test (in `laiath-test-meta` or a workspace test crate) reads the registry, walks `LINKME_REGISTRY`, and fails when (a) a `guards[].command` names a test filter that matches no registry entry carrying that feature tag, (b) a feature with `code_refs` has no tagged T1/T2 test and no `unguarded: <reason>`, (c) a tagged test uses a status other than `active`. This replaces the v1 "registry lint script".
5. **Diff to guards lookup (optional, phase 3):** a Rust `cargo xtask guards --diff <base>` that intersects touched files with `code_refs` (same data `config_candidates.py` uses) and prints the per-feature run lines, hotspot warnings and `unguarded` rows. Not needed to start: the feature doc already lists "run before you push, if you touch ..." per feature. There is no xtask or cargo alias in the workspace today.
6. **Skipped is not passed.** Several GPU/model tests return early when an env var is missing. Guards of tier G/E must assert instead of returning early when `LAIATH_REQUIRE_GUARDS=1` (proposed), otherwise a green run is not evidence.

### 9.3 Rollout change

Phase 1 (inventory in docs) is done for the 10 scored features (2026-10-27: DropKV, DSpark, DFlash2 solo/batch, MoE SSD offload + SMOE substitution, dGPU 3-tier MoE, CPU expert, host-RAM tier + pins + dGPU KV pool). Phase 1b (done 2026-10-27: 10 ids added to the enum, 52 files tagged, 161 existing attributes retagged and 259 tests given a new attribute; CPU crates compile and their tagged tests pass, the SYCL-gated files were not compiled): extend the marker enum and tag the existing ULTs of the scored features (mechanical, no behaviour change; the macro validates values at compile time, so a typo fails the build). Phase 2 becomes the consistency ULT plus the registry `guards` field. Phases 3-5 as before, with phase 3 = Rust xtask (optional) and phase 5 = run the T1 guards with `cargo test` (GitHub `rust-ci.yml` removed 2026-11-27).

### 9.4 Open points from this revision

- The registry-as-source-of-truth decision now means: registry = invariant text + run line; test tags = membership. If you want the registry to also list every test name, the consistency ULT can enforce it, at the cost of editing two places per new test.
- The CI case catalog (pytest rows and `unit` aggregates) is generated from the same metadata; whether it should also list the new tags is undecided.

## 10. Running the guards, and what that found (2026-10-27)

The guards were first only tagged and run on the CPU build; the SYCL build then ran on this box (Arc 140V, integrated UMA; oneAPI setup from `HANDOFF.md` section 4: oneAPI `bin` dirs on `PATH`, `cargo ... --offline --features sycl`). Results and rules that came out of it:

### 10.1 Run rules for G/E guards (now in every feature doc's recipe)

1. `export LAIATH_TEST_GPU=1`. Without it several tests print a skip and return green (e.g. `step4_gather_window_scatter_v2_byte_exact`), and the legacy host-pool tests fail with `USM alloc failed`. A green run without it is not evidence; the first draft of `hierarchical-kv.md` HK-I5 omitted it.
2. End the test arguments with `--test-threads=1`. The GPU tests share one device; in parallel, 12 of the 20 kernel and core test binaries failed (`get_queue() called with null active queue`, `AllocFailed`, `USM alloc failed`) and all of them passed single-threaded. Do not append a second `--` (`-- a b -- --test-threads=1` turns the flag into a name filter).
3. Check the output for `SKIP`. `gpu_attention_noncausal_test` and `gpu_rope_asymmetric_test` pass while skipping their PyTorch-fixture case (`laiath/reference_data_dflash/` is absent).
4. `LAIATH_REQUIRE_GUARDS=1` (new, used by `kv_pool_placement_follows_platform_kind`) turns a skipped GPU guard into a failure. The other GPU tests do not honour it yet.

### 10.2 Results

- G/E guards of all ten features pass with the recipe, except the two slot-pool tests below. 24 test binaries or groups were run; per-feature counts are in each feature doc.
- `expert_slot_pool` tests (`cache_hit_returns_same_slot_and_is_not_a_miss`, `eviction_then_refetch_returns_correct_bytes`) failed when run in the same process after the other pool tests. Root cause: the slot pool counts hits/misses only when `ssd_pool_stats_enabled()` is true, and that flag is a once-per-process cache that `expert_host_pool` tests pin to false. Fixed the same day by counting under `cfg(test)` in `ensure_resident` (a one-line production-file change, false in non-test builds); the combined group now passes 91/91 three times plus once with the slot filter first.
- `laiath-core/tests/cb_batch_n_m_draft_paged_equiv_test.rs` did not compile with `--features sycl` at `55ebe6c05` (4 `E0061` plus one `E0308` knock-on): `from_session_with_paged`, `prefill_with_cache` and `mtp_prefill_soa` (two calls) had each gained an argument. Fixed the same day by updating the four calls (test file only). It is `#[ignore]`; run for real with `--ignored` and `LAIATH_TEST_GGUF` / `LAIATH_TEST_MTP_GGUF` pointing at the models under `$LAIATH_MODEL_DIR/Qwen3.6-35B-A3B-GGUF/` (the file's default paths do not exist here): 1 passed in 53 s, batched and per-session draft tokens identical for N=2, K=2. The sibling `cb_batch_n_m_verify_paged_equiv_test.rs` was stale the same way (two calls: `from_session_with_paged` takes an `Option` for `fa_backing`, `prefill_with_cache` gained `computed_embeddings`) and, once compiling, failed its assertion at position 1 (batched 248069 vs solo 510). Diagnosis (four-way hidden-state comparison against a plain one-token decode): not a batched-verify defect. The test masked the real top token `<|im_end|>` (`mask_eos=true`) so it compared a near-tie runner-up (gap 0.2-0.36 logits), and its solo reference was the path furthest from the golden decode (cosine 0.981 vs 0.991 for batched with 4 or 1 sessions). Fixed with the user's choice (Option A): `mask_eos=false` in both branches, the `qwen_verify_parity.rs` policy; 2 real runs pass (`1 passed`, ~50 s each). Cost: the test now compares `<|im_end|>` at every position (margin >= ~1.7 logits), so it catches gross corruption but not drift of a few tenths of a logit; an in-distribution-token version (Option B) would restore some sensitivity and was not done. The test still has no `#[laiath_test]` marker.
- Four of my gap claims were wrong and are corrected: the iGPU env-only offload row is pinned by `resolve_offload_matrix`; legacy host SMOE substitution is covered by `legacy_smoe_subs_counted_on_substitute` and the table-vs-legacy sequence tests; the host-budget math is covered by the `expert_tiers` tests; the two substitution gates are covered by `table_mode_smoe_gate`.
- Labels: the five sycl-only pool modules (`expert_host_pool`, `ssd_io_pool`, `expert_slot_pool`, `expert_prefill_pool`, `prefill_soa_arena`) were first tagged T1 / `needs_gpu="no"` by file-level heuristics; they allocate on the device and are gated by `LAIATH_TEST_GPU`, so the 78 tests in them are now T2 / `inference` / suite `CI`.

### 10.3 New ULTs (3 kept, 1 removed as redundant)

| Test | Where | Tier | Feature | Guards |
|---|---|---|---|---|
| ~~`smoe_substitution_gates_truth_table`~~ | `expert_table.rs` | removed | | Redundant: the existing `table_mode_smoe_gate` already pins both gates over all 8 combinations (it is now also tagged `smoe-substitution`). I wrote it from an unverified gap claim. |
| `dflash2_cobatch_width_rule_table` | `lib.rs` (rule extracted into `dflash2_cobatch_width`, behaviour unchanged) | L | dflash2-batch, dflash2 | default `min(max_concurrent, 4)`, explicit width wins, hard cap 8 |
| `kv_pool_placement_follows_platform_kind` | `shared_kv_backing.rs` | G | kv-pool-vram | `is_shared == (platform == IntegratedUMA)` and a K/V byte round trip through `slices_to_owned_host` |
| `new_refuses_budget_over_half_of_available_ram` | `host_blob_store.rs` | L | host-kv-tier | host store refuses a budget above 50% of available RAM |

The three remaining tests were checked by mutation: breaking the code under test (default cap + 1, inverted `is_shared`, refusal threshold x100) made the test fail, and restoring made it pass again. A grep for existing users of each function found no earlier test of the width rule, of the `HostBlobStore::new` refusal, or of an `is_shared` assertion.

### 10.4 Gaps that still have no test

- (Closed 2026-10-28, user decision "refuse") DropKV with MoE offload: `DropKvStartup` now carries `moe_offload` (the installed `OffloadDecision.offload`, wired at `state.rs:103`), and `dropkv_validate` refuses it last in the order (`DROPKV_REJECT reason=moe-offload`). Guarded at the reject-table level by `dropkv_gate.rs` `dropkv_reject_moe_offload` (DK-I4). The sycl-only wiring has no test that starts the engine with both flags.
- (Closed 2026-10-28, user decision "refuse") `temperature > 0` with DFlash2: on that date a request that would have routed to DFlash2 was refused at admission with a 400. Issue 375 replaced that refusal with request-kind routing: a sampled or logprobs request on a DFlash2 server now goes to AR with one `SPEC-ROUTE` line instead of a 400 (Qwen4Moe on the DFlash2 scheduler reports it on its `DF2-ROUTE` line). Guarded at the predicate level by `request_kind.rs` `dflash2_kind_reason_table`; `config.rs` `dflash2_sampling_refused_table` (DF-I5) still covers the temperature test; the call site is not covered by a test.
- The discrete-GPU arm of `kv_alloc`: only the integrated arm ran here.
- CB cross-feature gates (design section 4.5): not touched; they sit outside the ten scored features.

### 10.5 Re-assessment: is existing coverage "not enough"? (2026-10-28)

Earlier I said the original tests were not enough and that I had added none. Checked again against what running everything showed. The conclusion needs to be narrower.

**What no longer stands**
- "No test was added": three were added (width rule, KV pool placement, host store refusal), each mutation-checked.
- "Several unit-level invariants are unguarded": four of the gaps I named were already covered (list in 10.2), and one of my four new tests turned out to be a duplicate and was removed. At the level of single functions and decision tables, the tagged features were better covered than I first said (about 500 feature tags on tests across the ten features, some tests carrying more than one; the CPU and sycl groups that were run pass).

**What the evidence supports**
1. **Existing guards that do not run.** 12 of the 45 test files in `laiath-core` do not compile with `--features sycl` (`decode_divergence_test`, `e2e_30_test`, `e2e_generate_test`, `full_resident_e2e_test`, `gdn_chunk_continuity_matrix_test`, `kv_cache_correctness_test`, `multiturn_corruption_test`, `perf_benchmark_test`, `prefill_continuation_test`, `prefill_determinism_8k_test`, `streaming_moe_test`, `streaming_test`): they import functions that were removed (`generate`, `forward::prefill`, `decode_step`, ...) or pass the wrong argument count. All 12 carry a `#[laiath_test]` marker and none is `#[ignore]`d, so the test catalog lists them as active. All `laiath-engine-base` and `laiath-engine` test targets compile. Together with the two CB paged equivalence tests fixed on 2026-10-27, that is 14 of 45 in `laiath-core` that could not run. (`cargo build --tests --keep-going --features sycl -p laiath-core -p laiath-engine-base -p laiath-engine`, 2026-10-28.)
2. **Guards that pass without checking.** Skips that look green (no `LAIATH_TEST_GPU=1`; missing PyTorch fixtures in two kernel tests), and one equivalence test whose assertion compared a masked near-tie (now compares the dominant token, less sensitive).
3. **Combination gates with no test and no refusal:** DropKV with MoE offload on the 35B model, DFlash2 with `temperature > 0`. Decided 2026-10-28: DropKV with MoE offload is refused and the refusal is unit-tested (section 10.4). The DFlash2 refusal decided the same day has since been replaced by issue 375's request-kind routing instead of a 400: the single-session DFlash2 path serves sampled and logprobs requests, and the scheduler path now serves them as well (section 10.4).
4. **Only the integrated-GPU arm ran:** the discrete-GPU branches (`kv_alloc`, the dGPU 3-tier budget path) have never run in these guards.
5. **The CB family has no markers:** `cb_batch_n_ud_equiv_test`, `cb_batch_n_m_draft_paged_equiv_test` carry none (the paged verify test now has one), and none of the CB tests is tagged for a feature id. `cb_batch_n_ud_equiv_test`, `cb_batch_n_m_verify_ud_equiv_test` and `qwen_verify_parity.rs` compile, but I did not run them.

**Net:** the shortfall is mostly not missing unit tests. It is (a) guards that exist on paper but do not compile, skip or run weakly, (b) combinations of features, and (c) the dGPU/E tier. The next useful work is making the 12 stale `laiath-core` tests either build again or be marked `ignored`/removed, running the unrun CB guards, and deciding the two combination gates.

### 10.6 `cb_batch_n_m_verify_ud_equiv_test` deleted (2026-10-28, user decision)

The test built its paged cache without a block table (DEVICE_LOST with a GPU watchdog dump; fixed the same day). Once fixed it no longer crashed but failed the same masked near-tie mismatch as its paged twin (batched 248069 vs solo 510 at position 1, `mask_eos=true`, filler tokens). Its premise was a flat, non-paged path that no longer exists, and `cb_batch_n_m_verify_paged_equiv_test.rs` (Option B: golden-chain tokens, margin floor 2.0 logits, 2 real runs + a mutation proof) covers the same batched M-verify path. Deleted as redundant; docs that listed it were updated. `cb_batch_n_ud_equiv_test` (batched decode, 2 tests) keeps its block-table fix and passes (97 s, no device loss).

### 10.7 Status after the 2026-10-28 work (supersedes the open items in 10.2 and 10.5)

All numbers below come from real runs on the Arc 140V box with `--features sycl`, `LAIATH_TEST_GPU=1`, `--test-threads=1`.

- **12 stale `laiath-core` tests:** 9 fixed and passing (`kv_cache_correctness`, `perf_benchmark`, `decode_divergence`, `streaming_moe`, `prefill_determinism_8k`, `multiturn_corruption`, `e2e_30`, `prefill_continuation`, `gdn_chunk_continuity_matrix`), 2 deleted because the API they tested was removed (`e2e_generate`, `streaming_test`), 1 (`full_resident_e2e_test`) kept as written and now passing after the engine fix below. `multiturn_corruption` and `e2e_30` had hit DEVICE_LOST (GPU watchdog) because they built the paged cache without a block table; fixed by building the cache and reserving blocks before prefill and each decode step.
- **Chunk-state tests:** prefill K/V and GDN state depend on how many tokens one prefill call processes (identical below 64 rows, different from 64 up, deterministic for equal length; next-token argmax identical), so the bit-exact state compare could never pass. Replaced (user decision) by equality of the next 16 greedy tokens after chunked vs single-shot prefill, with a near-tie rule (margin below 3.5 after at least 4 matched steps passes as reported `NEAR-TIE STOP`; 3.5 = 2 x the measured 1.65 max logit deviation). A test-side mutation (continuation chunk fed in reversed token order) fails every combination at step 0. Limit: `prefill_continuation_test` passes with a divergence at step 5 (margin 0.282), so on that prompt it effectively checks 5 tokens; the matrix test checks 16 in 6 of 8 combinations and stops at step 15 in two.
- **Other CB guards run:** `cb_batch_n_ud_equiv_test` passes (2 tests) after the same block-table fix; `qwen_verify_parity` (Qwen and DFlash2) and `qwen_verify_m_invariance` pass; Gemma 4: 3 of 4 passed and `gemma4_batched_decode_equiv` passes with the file's own near-tie rule (tokens within 0.05 logits in a reference decode; session 0 gap about 0.005; user decision to keep). `cb_batch_n_m_draft_paged_equiv_test` and `cb_batch_n_m_verify_paged_equiv_test` were repaired and pass; the verify one now follows Option B (golden-chain tokens, margin floor 2.0, 2 runs plus a mutation proof). `cb_batch_n_m_verify_ud_equiv_test` was deleted as redundant (10.6).
- **Engine bug found and fixed (production change, `weights.rs`):** with `LAIATH_STREAM_WEIGHTS=1` and some layers offloaded, prompts of 65+ tokens gave junk. Cause: a prefill cache of transposed weight scales is keyed by device address (`prefill_gemm_quant.cpp`), offloaded layers reuse freed addresses, and the eight places that clear it were gated on `moe_ssd_enabled()`. Fix: `invalidate_address_keyed_prefill_caches()` called from `load_layer_impl` and `load_layer_streaming_impl`. Evidence: before the fix prompts of 66 and 163 tokens gave first token 220; with all 40 layers resident all four prompts pass; with the fix and no knobs all four pass; with only the fix reverted they fail again (negative control, file hash restored); default-load tests and lib tests unaffected. A kernel-side follow-up (invalidate on free inside `prefill_gemm_quant.cpp`) belongs to kernel-design-impl. Not explained: the 163-token prompt still failed when the Q8_0 oneDNN path was switched off by `LAIATH_PREFILL_M64_ONEDNN_Q8_0=0`; that only happens with a non-default kill switch.
- **Refusals added (production change):** DropKV together with MoE offload is refused at startup (`RejectReason::MoeOffload`); DFlash2 with `temperature > 0` was refused at admission (400-class) on 2026-10-28; issue 375 replaced that refusal: the single-session DFlash2 path now serves sampled and logprobs requests, and the scheduler path now serves them as well. DropKV with DFlash2 on greedy requests stays supported. New unit tests pass in the default and sycl builds, and breaking each check makes its test fail.
- **New ULTs:** 3 kept (DFlash2 co-batch width rule, KV pool placement vs platform kind, host store refusal above 50% of free RAM), 1 removed as redundant; plus the refusal tests above.
- **Still open:** the sycl-only dGPU arms were never run on a discrete GPU; the CB family tests are now tagged (see below); the TDR skill's debugger extension does not read the 0x14e dump format and silently reports stale data (do not cite its fault address).

### 10.8 CB family tagged (2026-10-28)

All 11 remaining untagged CB guard tests now carry `#[laiath_test]` (T3, `needs_gpu=inference`, status `ignored`, suite `none`, deterministic-assert) with feature `M3-batching`: `cb_batch_n_ud_equiv_test` (2 tests), `cb_batch_n_m_draft_paged_equiv_test` (1, also `M5-spec-decode`), `qwen_verify_parity` (2: `qwen_batched_verify_equiv`; `dflash2_batched_verify_equiv` also `M5-spec-decode,dflash2,dflash2-batch`), `qwen_verify_m_invariance` (1), `gemma4_verify_parity` (5). The paged verify test already had its marker. All five files compile with `--features sycl`; no test was run for this change.

Schema note: the macro refuses `model-agnostic` for T3 inference tests (ADR-4: they load a specific GGUF), and the `model` list had no value for Gemma 4 or Qwen3.8-27B. I added `gemma4` and `qwen3.8` to the `model` values in `workloads/test_markers.yaml` (additive, with a comment). That list says it follows Issue #54 and is not yet synced with it; confirm or replace the two names there.

### 10.9 Host-tier session tests tagged; one listed guard was a stub (2026-10-28)

- `laiath-engine/src/cache_session_verbs.rs`: all 40 unit tests now carry `#[laiath_test]` (T1, no GPU). 23 are tagged `host-kv-tier` (pins incl. device-only, demote, drain, budget latch, host-hook use); 17 are session bookkeeping tagged `A4-session-mgmt` (priority, attach/release refcounts, registry, `d9_layering_gate`); the full verb chain carries both. They run in the default build (not sycl-gated).
- `state.rs` `kv_restore_plan_rows` (tier -> restore plan: OnDisk and HostResident restore, Resident/Backed reuse): its marker changed from `feature="none"` to `host-kv-tier`. Sibling tests `reuse_tier_code`, `state_src_helpers`, `reuse_trace_fields_rows` (tier codes 5 host / 6 disk) were not tagged; candidates.
- Run: `cargo test --offline -p laiath-engine --lib -- cache_session_verbs kv_restore_plan_rows`: 41 passed.
- `laiath-engine/tests/radix_reuse_observability.rs` was cited as an existing engine-level radix-reuse guard (RX-I6 above, and four feature docs). It is a scaffold: with `--ignored` it fails on its own `panic!("scaffolding only")`. It now carries `status="blocked"` (T3, qwen3.6, features `M1-cache-l1,M2-cache-l2`) so the catalog does not count it, and the docs that described it as a test were corrected. The engine-level reuse test still has to be written (needs the engine-API fixture the module doc mentions).
