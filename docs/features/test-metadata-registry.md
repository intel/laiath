---
feature_id: test-metadata-registry
feature_name: "#[laiath_test] test metadata registry and registry-driven CI selection"
status: DONE
last_reviewed: "2026-10-28"
lifecycle: CANONICAL
authority_policy: OBSERVED_BEHAVIOR
type: feature_spec
---

# #[laiath_test] test metadata registry and registry-driven CI selection

Paths are under `laiath/crates/` unless stated. The selection tooling is external CI tooling; this doc describes its contract and the inputs it reads from this repository.

## 1. Summary

- Every `#[laiath_test_macros::laiath_test(...)]` test registers a `TestMeta` (suite, tier, status, needs_gpu, wl, model, feature, quant, ...) in the linkme slice `laiath_test_meta::LINKME_REGISTRY` (`laiath-test-meta/src/lib.rs`, macro in `laiath-test-macros/src/lib.rs`). Before this work the metadata was never read by CI.
- A test binary dumps its own registry through the `__dump_laiath_meta` test, produced by the `dump_meta_test!` macro. CI runs `<exe> --list`, finds that test, runs it, and parses the dump.
- With `LAIATH_RUST_SELECT=registry`, T1 and Kernel ULT choose single tests per stage from those dumps instead of whole crates (catalog `rust/<crate>` rows) or whole executables (the Kernel ULT `EXCLUDE` list).
- The default stays `catalog`: selection changes only when the mode is switched on per run. Tests quarantined by `status` are listed visibly, never silently dropped.
- A marker check compares tests that carry no marker against a shrinking baseline of known unmarked tests; it runs in T1 in both modes and blocks on findings.

## 2. Registry, dump format and selection key

Dump format (`laiath-test-meta/src/lib.rs`): the sentinel `# laiath_test_meta dump start: N entries` is printed mid-line after libtest's `test <name> ... ` prefix; the end sentinel and `ok` are on their own lines; entries are JSON lines. A binary with two `dump_meta_test!` sites prints two identical blocks, which the collector de-duplicates on `(module_path, fn_name, file, line)`. The libtest name of an entry is its `module_path` without the first `::` segment, joined to `fn_name` by `::` (the joiner is omitted when that remainder is empty).

Dump status per binary: `ok`; `empty` (`--list` shows 0 tests, e.g. sycl-gated files in a default build, bin targets); `none` (tests present, no dump test: printed as `missing-dump:<id>` fallback); `malformed` (sentinel or count mismatch, bad JSON: `malformed-dump:<id>` fallback).

Selection key, per stage:

- Statuses at selection time: run = `active`, `xfail`, `xfail-strict`; not run = `skip`, `ignored`, `blocked`. Tier `T3` is never selected. `#[ignore]` stays authoritative. Unmarked tests always run in the stage that runs their binary; dump tests are never selected.
- T1: `needs_gpu == no`, suite `CI` (ci), `Pre-Checkin` (precheckin), or `CI` or `Pre-Checkin` (cpu-only).
- Kernel ULT: `needs_gpu != no`, or `needs_gpu == no` in a non-`_lib` executable; suite `CI` for ci and precheckin (decision Q2). A `needs_gpu == no` test of a `*_lib` executable leaves Kernel ULT only when T1 already runs it (printed `KULT_TWIN source=<t1|none> dropped=<n> kept=<n>`).

Statuses at result time: `active` failure is a failure; `xfail` failure becomes skipped `xfail: expected failure`, an `xfail` pass is `XPASS` (pass); `xfail-strict` pass is a failure `XPASS-STRICT`, its failure is skipped; a selected test with no result line is a failure `NOT-RUN`; any libtest `ignored` is skipped; not-run statuses are skipped `status=<s>`.

## 3. Modes, fallback and printed lines

Modes: `LAIATH_RUST_SELECT=catalog` (default, unset) runs today's commands unchanged; `registry` selects from the dumps. Fallback to catalog is visible: the runner exits 3 and prints `RUST_SELECT_FALLBACK stage=<s> reason=<missing-bundle|bundle-unavailable|malformed-dump:<id>|missing-dump:<id>|empty-selection>`. Runner exit: 0 green, 1 red, 3 fall back. Marker check exit: 0 pass or skipped, 1 fail, 2 tool error (printed `MARKER_CHECK result=error`, non-blocking). T1 exits 1 when the marker check or the run is red.

Printed lines:

- `REGISTRY_BUNDLE stage=<s> source=<src> binaries=<n> dump_ok=<n> dump_empty=<n> dump_none=<n> malformed=<n> entries=<n> orphans=<n>`
- `RUST_SELECT mode=registry stage=<s> pipeline=<p> key=<k>`, `RUST_SELECT_BUNDLE stage=<s> source=<src> binaries=<n>`
- `RUST_SELECT_PLAN stage=<s> binaries=<n> selected=<n> not_run=<n> excluded=<n> unmarked=<n> invocations=<n>`
- `RUST_SELECT_RESULT stage=<s> passed=<n> failed=<n> not_run_fail=<n> xfail=<n> xpass=<n> xpass_strict=<n> skipped_status=<n> verdict=<green|red>`
- `RUST_SELECT_DIFF stage=<s> pipeline=<p> catalog=<n> registry=<n> added=<n> dropped=<n>`
- `MARKER_CHECK result=<pass|fail|skipped|error> sets=<t1[,kult]> unmarked=<n> baselined=<n> unmarked_new=<n> stale=<n> added=<n>[ kult=missing][ reason=<r>]`

Files: `registry-bundle.json` (schema `laiath.rust-registry/v1`), `rust-select-plan-<stage>.json`.

Environment: `LAIATH_RUST_SELECT`, `LAIATH_T1_REGISTRY_LIB_CRATES` (default `--workspace --exclude laiath-bench`), `LAIATH_T1_REGISTRY_TEST_CRATES` (default `--workspace --exclude laiath-bench --exclude laiath-kernels`), `LAIATH_PRECHECKIN_GPU_SUITE` (default `CI`); `run_kernel_ult.bat <WORKSPACE> [ci|precheckin]`.

## 4. Marker baseline

The marker baseline lists unmarked tests as sorted `<package>|<lib|test:<t>|bin:<t>>|<libtest name>` lines (`#` comments). The check fails on an unmarked test that is not listed (`unmarked_new`) and on a listed line missing from the CI-side ceiling `scripts/rust_marker_ceiling.txt` (`added`; a LAIATH PR cannot edit the ceiling). A listed test that is now marked or gone is `stale` and also fails, so the file only shrinks. A commit without the baseline file yields `result=skipped reason=no-baseline`. Vocabulary: `laiath/crates/laiath-test-macros/docs/test-markers-schema.md`, `workloads/test_markers.yaml`.

## 5. Decisions and quarantine

- Quarantine: the formerly hard-coded Kernel ULT `EXCLUDE` executables carry `status = "blocked"` (fixtures absent or crash) or `skip` (a perf probe) on every test; `d9_gate_file_list_covers_every_cache_module` is `blocked` (catalog mode keeps its `--skip`).
- Hand-written, not generated: `rust/*` catalog rows and env overrides, the `EXCLUDE` set, `LIB_UNIT_TEST_CRATES`, the T1 `--exclude` lists, the marker baseline and its ceiling, the d9 `--skip` in catalog mode.

## 6. Impact on Inference

This feature is CI test infrastructure and has no effect on the runtime. It is registered under category `performance` only because the registry schema enum offers `performance` and `memory`. No runtime metric changes; the entry below is neutral.

```yaml
impact:
  - wl_id: ALL
    model: model-agnostic
    quant: model-agnostic
    direction: neutral
    confidence: measured
```

## 7. Exposed Metrics

No metrics declared because the feature changes no runtime behaviour; the registry symbol is the `laiath_test_meta` crate and `LINKME_REGISTRY`.

## 8. Test Log Markers

```yaml
markers: []
```

The lines of section 3 are printed by external selection tools; this repository emits no log marker for this feature.

## 9. Dependencies and Cross-Feature Impact

No dependencies on other features. Kernel: none. ADR: none.

```yaml
impacts: []
```

impacts_examined: no engine feature reads or is read by the CI selection tooling.

## 10. Status and Evidence

Covering tests: `laiath/crates/laiath-test-macros/tests/smoke.rs` (macro and dump) and `laiath/crates/laiath-cache/tests/d9_layering_gate_test.rs` (a quarantined test).

## 11. Correctness Contract

```yaml
correctness_claims: []
```

No correctness claims because the feature does not touch model output; its contract is that a default run selects exactly today's tests and that registry mode reports every difference against the catalog set.
