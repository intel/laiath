---
description: "Reproduce one catalog quality test (or all tests of one profile) locally with its exact configuration: server args from the CI profile, pytest selection from the catalog."
---

# Run Case Local: run ONE quality test with its exact configuration

> Reproduce a single catalog case (e.g. a perf-sweep size) or every case of one
> profile **locally with the server args of its profile and the pytest selection of the
> catalog**. Everything is read from this repo; the build and server lifecycle reuse
> the existing skills. Read-only resolution plus orchestration: it never edits config.

**Slash command**:
`/laiath:run-case-local <TARGET> [--profile <name>] [--port <N>] [--model-dir <path>] [--no-build] [--dry-resolve]`

`<TARGET>`:

| Form | Example | Result |
|---|---|---|
| catalog id | `e2e/test_perf_sweep.py::test_perf_sweep_bf16[8k]` | that exact case |
| profile name | `Q4_K_M-RADIX-MTP-PERF` | every catalog row whose `quant` column is that profile |
| unit row | `rust/laiath-core` | `cargo test -p laiath-core`, no server |

`--port` default **18090** (one port for BOTH the launch and the pytest `LAIATH_API`). `--dry-resolve` prints the resolved config and STOPS.

---

## What this IS / is NOT

- **IS**: the single-case counterpart of `/laiath:run-ci-local`.
- **IS NOT** a config editor: the server args live in `workloads/ci-profiles/<PROFILE>.json`, the selection in `workloads/tests_catalog.csv`. This skill reads both.

## Source of truth

| Piece | Source |
|---|---|
| case to pytest node (`file::class::test_name`) | `workloads/tests_catalog.csv` |
| server args, gguf, mtp, model_id, clear_kv_cache, per_wl_restart | `workloads/ci-profiles/<PROFILE>.json` via `resolve_ci_profile.py` |
| server start/stop helpers | `tools/server/lib_laiath_server.sh` |

`workloads/ci-profiles/resolve_run_case.py` merges them (stdlib only, imports `resolve_ci_profile.py`).

## Step 0: Resolve `[AI]`

```bash
python workloads/ci-profiles/resolve_run_case.py "<TARGET>" \
    --model-dir "${LAIATH_MODEL_DIR:?set to the directory that holds the GGUF subdirectories}" \
    [--profile <name>] [--port <N>] --json
```

The JSON has `rows[]`, `nodes[]` (pytest node ids), `profile`, `server{gguf, server_args, model_id, clear_kv_cache, per_wl_restart, env}` and `commands[]` (server start, pytest, stop). Without `--json` it prints the same as `#` comment lines plus the commands. A catalog row with an empty `quant` names no profile (`server` absent): pass `--profile` to pair one. Exit 1 means an unknown target: stop and surface stderr.

`LAIATH_MODEL_DIR` is a directory a person stages with the GGUFs (no command creates it); print `MISSING` and stop when it is unset or not a directory.

## Step 1: Run Configuration block (MANDATORY) `[AI]`

Print, per profile, a block that lets a reader rebuild the launch without cross-references: the profile name and its KV preset first, the launch line (`laiath-api --gguf <gguf> <server_args> --port <PORT>`), `mtp_gguf`, `model_id`, `clear_kv_cache`, `per_wl_restart`, and the pytest nodes.

**If `--dry-resolve`: STOP here.**

## Step 2: Build freshness `[AI]` (skip with `--no-build`)

```bash
ls -la laiath/target/release/laiath-api* laiath/target/release/laiath_engine*
```
If a binary is missing or older than recent `laiath-engine*/src` edits, run `/laiath:build-laiath-api` (`cargo build -p laiath-api` alone does NOT refresh `laiath_engine.dll`).

## Step 3: Stage env `[AI]`

```bash
export LAIATH_WL_REPORT_DIR=.laiath/tmp/run/quality-reports   # per-case JSON lands here, else a pruned pytest tmp dir
mkdir -p "$LAIATH_WL_REPORT_DIR"
export LAIATH_API="http://127.0.0.1:<PORT>/v1"
# a managed host may route loopback through a proxy: keep the probes direct
export NO_PROXY="127.0.0.1,localhost" no_proxy="127.0.0.1,localhost"
```

## Step 4: start, pytest, stop `[AI]`

1. Start the server with the resolved launch line from `commands[0]` (it carries the FULL profile args, so `--mtp-gguf`, `--max-ctx`, `--kv-cache-dtype` are not dropped), or follow `/laiath:start-laiath-api` with `RAW_SERVER_ARGS="<server_args>"`. Wait for `GET /ready` to return `{"ready":true}`, then read the served id from `/v1/models`: use that id as `LAIATH_MODEL`, never `"default"`.
2. Run the pytest line from `commands[]`:
   ```bash
   LAIATH_MODEL=<served id> python -m pytest <nodes> -q --junitxml=$LAIATH_WL_REPORT_DIR/junit.xml
   ```
3. Stop: `/laiath:stop-laiath-api --port <PORT>` (or `source tools/server/lib_laiath_server.sh && laiath_stop`).

**If `per_wl_restart` is `true`** run start, ONE node, stop per entry of `nodes[]` and index the JUnit filename so runs do not overwrite each one. For a whole-profile TARGET this is the default for the perf profiles.

## Step 5: Outputs `[AI]`

In `$LAIATH_WL_REPORT_DIR`: the JUnit XML, the per-case perf JSON written by the test (for example `perf-sweep-*.json`, with `decode_tps`, `ttft_ms`), and the `quality-*.json` prompt-to-output captures from `quality_capture`. The captures are raw material, not a verdict: for a quick pass/warn/fail, spawn a read-only `research` subagent over `quality-*.json` and judge `finish_reason`, output degeneration (repeated lines) and control-token leakage (`<|channel>`, `<eos>`).

## Footguns

| # | Symptom | Fix |
|---|---|---|
| 1 | Out of memory before decode | server args were dropped: confirm the launch line carries every profile arg. |
| 2 | No per-case JSON | `LAIATH_WL_REPORT_DIR` unset or its dir missing before pytest (Step 3). |
| 3 | Resolver prints a path that does not exist | `--model-dir` must be the parent of `<model_dir>/<gguf>` of the profile JSON. |
| 4 | First request 403 | use the id from `/v1/models` (start-skill footgun 4). |
| 5 | `/ready` or pytest gets HTML or a proxy 503 though the server is up | export `NO_PROXY=127.0.0.1,localhost`; raw curl: `curl --noproxy '*'`. |

## See also

- `/laiath:run-ci-local`: the whole selected suite.
- `/laiath:build-laiath-api`, `/laiath:start-laiath-api`, `/laiath:stop-laiath-api`.
- Helper: `workloads/ci-profiles/resolve_run_case.py`; profiles: `workloads/ci-profiles/*.json`; catalog: `workloads/tests_catalog.csv`.
- `/laiath:validation-testset` (S-591): designs the per-task case list that `run` entries of `validation-testset.yaml` execute.
