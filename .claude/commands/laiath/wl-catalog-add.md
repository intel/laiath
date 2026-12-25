---
description: "Add a new workload or perf case across tests_catalog.csv, ci-profiles and pytest, validated locally."
---

# wl-catalog-add — Add a New `tests_catalog.csv` Row + CI Profile + Wire Into the Quality Test Suite

> Add a new workload/perf case end-to-end: a `workloads/tests_catalog.csv`
> row, a `workloads/ci-profiles/*.json` profile, (if needed) a new pytest
> test function, and get `report_model`/`report_group` right so the CI
> artifacts land where you expect. This is the **authoring** counterpart to
> `/laiath:wl-test-add` (which only generates Rust test stubs before
> feature code) and to `/laiath:run-case-local` /
> `/laiath:run-ci-local` (which run/verify a case that already exists).

**Slash command**: `/laiath:wl-catalog-add`

---

## When to Use

Call this skill when you need to add a **new quality-test (perf or e2e) case** — a new
context-length point in a perf sweep, a new concurrent/continuous-batching
variant, a new model/quant combination, or any other case that requires:

- a new row in `workloads/tests_catalog.csv`, AND
- a new (or reused) `workloads/ci-profiles/*.json` profile, AND
- possibly a new pytest test function in `workloads/tests_e2e/*.py`
  (existing test functions are reused across profiles via
  `@pytest.mark.quant(...)` where the case only differs by server config —
  you only need a new function when the measurement itself is structurally
  different, e.g. aggregate multi-session throughput vs single-session TTFT).

Do **not** use this skill to:
- generate Rust unit-test stubs before engine feature code exists — that's
  `/laiath:wl-test-add`.
- run or verify a case that's already wired in — that's
  `/laiath:run-case-local` (one case) or `/laiath:run-ci-local` (whole
  suite).

---

## What actually launches the server (read this before editing anything)

The pytest files under `workloads/tests_e2e/*.py` **never launch a server**
— they only talk HTTP to one that's already running (`base_url` fixture).
Server launch and catalog-row node selection are done by
`workloads/ci-profiles/resolve_run_case.py` (it prints the launch line and the pytest
node ids) which imports `resolve_ci_profile.py` to turn a profile JSON into
`SERVER_ARGS`, `REPORT_MODEL`, `REPORT_GROUP`; `/laiath:run-case-local` and
`/laiath:run-ci-local` drive it.

So adding a case means: write the catalog row + profile JSON correctly (this
skill), then use `/laiath:run-case-local` to prove it would actually be picked
up and run correctly, BEFORE it is committed.

---

## Step 1 — `workloads/tests_catalog.csv` row

20-column CSV, header row is the source of truth:

```
id,tier,file,class,test_name,count,description,type,exe,needs_live_server,api,needs_gpu,runner,xml,suite,judgment,input,feature,model,quant
```

Notes on the columns most people get wrong:

- **`model`** — this is a **fixed enum**, not the literal model name. Values
  (from `workloads/test_markers.yaml`):
  `model-agnostic, server-bound, qwen3.5-moe, qwen3-8b, qwen3-8b-dflash, qwen3.6`.
  Most server-bound perf/e2e cases use **`server-bound`** — the model
  identity is carried by the `quant` column instead (it names a
  `ci-profiles/*.json` file, and that profile pins the actual `gguf`).
  Only use a literal model enum value when the test body itself asserts
  model-specific behavior (not just "whichever model the server has
  loaded").
- **`quant`** — must **exactly** match a `workloads/ci-profiles/<name>.json`
  filename, without the `.json` extension. This is also a marker enum in
  `workloads/test_markers.yaml` (`markers.quant.values`) — a brand-new
  profile name must be added to that list too, or `conftest.py`'s marker
  validation will reject the `@pytest.mark.quant(...)` on the new test.
- **`suite`** — `Perf` = in the perf selection (the perf session's
  `suite/perf` pool). A `workloads/tests_e2e/test_perf_sweep.py` row
  never carries `none`: it goes to `Perf` (or to a scheduled suite such
  as `Nightly`, as the CB4 row does), an uncalibrated first-light gate
  included: the perf session is where its bar is calibrated; say "first
  light, not yet calibrated" in the test comment, not in `suite`. A
  numeric-throughput row in another driver is the author's call; the
  catalog test checks only `test_perf_sweep.py` rows. Before picking a
  `suite=Perf` row that asserts a numeric gate as a task's perf case,
  read its test comment: a first-light gate is expected to need
  calibration and may FAIL until the perf session calibrates it (today:
  `test_perf_sweep_qwen38[32k]`, 70% decode-BW bar).
  `none` = in no CI / Nightly schedule, but not unselected: the
  `unscheduled` acceptance entry (`.laiath/acceptance-catalog.json`,
  `rows: {suite: none}`) puts `none` rows into a feature-enable task's
  quality-session selection: every untagged `none` row, every `none` row
  whose `feature` tags meet the task's caps, and every `none` row when
  the caps name no known feature (`.laiath/scripts/acceptance_catalog.py`
  `pool_rows`). Use `none` only for an on-demand quality or functional
  case, never for a perf-sweep row
  (`.laiath/scripts/tests/_test_acceptance_catalog.py` fails on a
  `test_perf_sweep.py` row with `suite=none`, HG-005).
- **`runner`** — names the test runner for the case; copy the value of a sibling row (`built-in` for the pytest files under `workloads/tests_e2e/`).
- **`feature`** — semicolon-joined feature-axis tags from
  `workloads/test_markers.yaml` (`M1-cache-l1` .. `M7-ssd-moe`, `A1-kv-quant`
  .. `A6-nvme-offload`, `VIT`, `none`). Used by `wl-test-add`'s feature×WL
  matrix — tag accurately so future stub generation finds this case.

## Step 2 — `workloads/ci-profiles/<NAME>.json` profile

Hard-required keys (enforced by `resolve_ci_profile.py` — fails loudly, not
silently, if missing):

- `model_dir` — subdirectory under `--model-dir` where the gguf lives.
- `report_model` — see Step 3.
- `report_group` — see Step 3.

Conventional-but-optional keys:

- `_comment` — free text; **use it**. Record what was verified (hardware,
  run count, measured floor values, any calibration rationale) — the
  worked example below is the house style.
- `server_args` — a **single string** of CLI flags. Flag vocabulary is
  documented in `workloads/ci-profiles/SERVER_CLI_FLAGS.md`. Supports
  `{gguf}`/`{mtp_gguf}`-style placeholders, template-substituted by
  `resolve_ci_profile.py` from this same profile's own `gguf`/`mtp_gguf`
  fields.
- `clear_kv_cache`, `per_wl_restart` — booleans; `per_wl_restart: true`
  means the server is restarted per sub-case (radix/cold-start isolation),
  as `/laiath:run-case-local` Step 4 does.
- `gguf`, `mtp_gguf`, `model_id` — filenames/id resolved relative to
  `model_dir`.

## Step 3 — Choose `report_model` / `report_group` (the part most likely to go wrong)

Together these two fields label the report group of the case's output files
(reports are written under `.laiath/tmp/run/quality-reports/`, see `/laiath:run-ci-local`):

```
<report_model>/<report_group>
```

where the group names the measurement (`perf-sweep` style or e2e style).

- **Reuse an existing `report_group`** when the new case is a genuine
  sibling of an existing one — same fundamental thing being measured, same
  model, just a different size/variant (e.g. both existing single-session
  DFlash2 profiles share `report_model=qwen38, report_group=DFlash2` and
  land in the same folder — the two artifacts are disambiguated only by
  output filename, see Step 4).
- **Create a NEW `report_group`** when the new case measures something
  **structurally different** from what already lives in an existing group —
  e.g. aggregate multi-session/continuous-batching throughput vs
  single-session throughput. Mixing structurally different measurements
  into one group makes downstream consumers either conflate them or need per-file
  special-casing. The worked example below used a new sibling group
  (`DFlash2-CB`) for exactly this reason.

There is no registry of existing `report_model`/`report_group` pairs to
consult — grep for them directly:

```bash
grep -h '"report_model"\|"report_group"' workloads/ci-profiles/*.json
```

## Step 4 — Filename-level disambiguation (if sharing a `report_group`)

If the new case's profile **reuses** an existing `report_group`, its output
JSON filename must still be unique within that shared group — this is a
Python-side concern in `workloads/tests_e2e/test_perf_sweep.py`:

- If the new case is a standard warm-controlled sweep point, call the
  shared `_run_perf_case_warmctl(...)` helper and pass a distinct
  `report_variant` string (e.g. `"_qwen38_dflash2"`) — it becomes part of
  the output stem `perf-sweep-{label}{report_variant}{_tq?}.json`.
- If the new case is bespoke (doesn't fit the single-session warmctl shape —
  e.g. a concurrent multi-session aggregate measurement), it won't call
  `_run_perf_case_warmctl` at all; instead give the hand-rolled output path
  its own distinct suffix directly (see the worked example's
  `perf-sweep-1k_qwen38_dflash2_cb4_radix.json`, vs. the plain
  `perf-sweep-1k_qwen38_dflash2.json` from the sibling single-session case
  in the same `DFlash2` — note: different — group).

Either way: before adding a new test function, `grep` the target
`report_group`'s existing test functions for their output filenames and
make sure yours doesn't collide.

## Step 5 — New pytest test function (only if needed)

Skip this step if an existing test function already covers the new case's
*shape* and only the server config (profile) differs — just add a new
`@pytest.mark.quant('<NEW-PROFILE>')`-parametrized case (or a new catalog
row pointing an existing test id at the new profile).

Write a new function only when the measurement itself is structurally new.
Follow the conventions already in `workloads/tests_e2e/test_perf_sweep.py`:
mark it with the full marker stack (`wl`, `suite`, `tier`, `status`,
`needs_gpu`, `model`, `feature`, `quant`) matching the schema in
`workloads/test_markers.yaml`, document the exact formula for any derived
metric (throughput formula, accept-rate formula) in a comment, and record
calibration provenance (hardware, run count, measured floor, margin
rationale) the same way the worked example does.

---

## Worked Example — DFlash2 CB4+Radix (2026-08/09 session)

A new case was added measuring **aggregate N=4 concurrent-session** DFlash2
continuous-batching throughput, distinct from the existing **single-session**
DFlash2 perf cases:

- Profile: `workloads/ci-profiles/Q4_K_M-PERF-QWEN38-27B-DFLASH2-CB4-RADIX.json`
  — new `server_args` (`--max-concurrent 4 --dflash2-cobatch-width 4
  --dflash2-radix ...`), `report_model: "qwen38"`,
  **`report_group: "DFlash2-CB"`** (a NEW sibling group, not reusing the
  existing single-session profiles' `report_group: "DFlash2"`, because the
  measurement — aggregate multi-session sys-tps — is structurally different
  from single-session decode-tps).
- Test function: `test_perf_sweep_qwen38_dflash2_cb4_radix` in
  `workloads/tests_e2e/test_perf_sweep.py` — a bespoke function (not routed
  through `_run_perf_case_warmctl`) because it fires N concurrent sessions
  and aggregates `decode_sys_tps` across them, a shape
  `_run_perf_case_warmctl` doesn't support. It writes its own uniquely-named
  output file (`perf-sweep-1k_qwen38_dflash2_cb4_radix.json`) since it's the
  only test in the `DFlash2-CB` group so far.
- Catalog row: `workloads/tests_catalog.csv` (line 38) —
  `model=server-bound`, `quant=Q4_K_M-PERF-QWEN38-27B-DFLASH2-CB4-RADIX`,
  `feature=M3-batching;M5-spec-decode`, `suite=Nightly` (this case landed
  directly in a scheduled suite after hardware-verifying 2 independent
  runs first — see the profile's `_comment` for the measured floor values
  and calibration box hardware; Step 1's `suite` bullet sends a perf-sweep
  row straight to a scheduled suite or `Perf`, never `none`).

Read these three files directly for the exact shape (profile JSON, test
function, catalog row) — don't copy this doc's summary, copy the files.

---

## Step 6 — Verify before committing

Never trust a new catalog row + profile combination without running it:

1. `/laiath:run-case-local <new-test-id-or-profile-name> --dry-resolve` —
   confirms the resolver can find the profile, resolves `server_args`,
   `report_model`/`report_group` and the pytest node selection, without
   spending a build/run cycle.
2. `/laiath:run-case-local <same target>` (drop `--dry-resolve`) — actually
   builds/launches/runs it once, end to end, and confirms the output JSON
   lands in `.laiath/tmp/run/quality-reports/`.
3. For a fuller regression check once the case is wired into a
   `Perf` or `Nightly` suite row, use `/laiath:run-ci-local` to confirm it
   doesn't collide with or break existing cases in the same suite.

---

## Acceptance Criteria

- [ ] New catalog row has all 20 columns filled per the schema; `model` uses
      the fixed enum (`server-bound` for the common case); `quant` exactly
      matches the new profile's filename (no `.json`).
- [ ] New `quant` value added to `workloads/test_markers.yaml`
      (`markers.quant.values`) if it's a new profile name used in a
      `@pytest.mark.quant(...)`.
- [ ] New profile JSON has `model_dir`, `report_model`, `report_group` set;
      `_comment` records what was verified and where.
- [ ] `report_group` choice justified: reused an existing group only if the
      new case is a genuine sibling measurement; created a new group if the
      case measures something structurally different.
- [ ] If sharing a `report_group` with an existing case, the new case's
      output filename (via `report_variant` or a hand-rolled suffix) is
      confirmed distinct — no filename collision in the shared folder.
- [ ] `/laiath:run-case-local --dry-resolve` succeeds and shows the
      expected `report_model`/`report_group`/`server_args`/pytest nodes.
- [ ] `/laiath:run-case-local` (real run) produces the output JSON in the
      expected report directory.

---

## Related skills

- `/laiath:wl-test-add` — generates Rust test **stubs** before engine
  feature code is written (T1/T2 tier, TDD entry point). Use that first if
  the new catalog case is validating a not-yet-implemented feature; use
  this skill once the feature exists and you're wiring the case into the suite.
- `/laiath:run-case-local` — resolve + build + run ONE case exactly the
  way its catalog row and profile describe it. Use it to verify the case
  this skill just added, before committing.
- `/laiath:run-ci-local` — run the WHOLE e2e/perf suite locally. Use it for a full regression pass once several new cases are
  wired in.
- `workloads/ci-profiles/SERVER_CLI_FLAGS.md` — CLI flag vocabulary for
  `server_args`, plus the `report_model`/`report_group` folder-routing
  reference.
- `/laiath:validation-testset` (S-591) — designs the per-task case list
  (smoke/full, provenance) that new cases here get registered from; if the
  case comes from a `validation-testset.yaml` `new: true` entry, the row's
  `input` = its `prompt_source`, and write the csv line back as its anchor.
