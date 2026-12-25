---
description: "Step 2 of release-notes pipeline: execute WL plans against live laiath-api and merge runtime telemetry into per-WL JSONs."
---

# Release-notes WL Runner (Step 2)

> Part of the release-notes pipeline (PRD #390).
> Parallel suite under `.claude/commands/laiath/release-notes-*.md`.
> The legacy `/laiath:release-notes` entrypoint is NOT touched.

This skill is step 2 of 4. It iterates `<run>/plans/_index.json`, dispatches `--iters` repetitions of each WL against a running `laiath-api` server, and merges runtime telemetry, feature gates, and criterion evaluations into `<run>/runs/<wl_id>.json`. Detailed health probes, SSE shims, Required-feature gates, paired-mode boost synthesis, and criterion evaluation rules live in `.claude/commands/laiath/references/release-notes-wl-run-execution.md`.

---

## Usage and Engine Contract

```bash
python skills/release-notes/scripts/runner.py \
  --run-dir .run/release-notes/<YYYYMMDD-HHMMSS> \
  --server-url http://localhost:8080 \
  [--iters 3] \
  [--only-wl WL-03] \
  [--only-sub-case hit_arm]
```

| Argument | Required | Default | Description |
|---|---|---|---|
| `--run-dir` | yes | -- | Existing step-1 run directory. |
| `--server-url` | yes | -- | Engine base URL (idempotently normalized to `<host>/v1`). |
| `--iters` | no | `_session.json.iters` (`3`) | Iter count (capped down by `plan["iters_override"]` when smaller). |
| `--only-wl` | no | all WLs in `_index.json` | Run one WL id (exit 2 on unknown WL id). |
| `--only-sub-case` | no | all `sub_cases` | Run one named `sub_case` (`hit_arm`, `miss_arm`, `cold`, `cache_hit`) and incrementally merge into `<run>/runs/<wl_id>.json`. |

The runner does **not** spawn or stop `laiath-api.exe`; `/laiath:release-notes-pipeline` owns engine spawn/teardown (including between `--only-sub-case` invocations when `restart_server_before: true`).

---

## Core Execution Summary

1. **Short-circuits & missing plans:** `plan["capacity_blocked"] == True` stamps `status: "BLOCKED"` with zero HTTP calls. Missing `plan_path` logs to `dispatch.log`, writes Shape-E `status: "FAIL"` (`missing_plan`), and continues.
2. **Health probes:** Stage A checks `GET <base>/models` (non-2xx aborts step 2); Stage B probes `POST <base>/messages` when any WL uses `"anthropic"` (`404` marks Anthropic WLs `build_flag_missing` and continues with OpenAI WLs).
3. **Dispatch & shims:** Streams via `openai_client.stream_once` / `anthropic_client.stream_messages_once`, handles cache/cold-nonce/concurrency/multi-turn shapes, extracts `laiath_metrics.features` + `actual_prefill_tokens`, and aggregates counters (`SUM`/`OR`/`UNION`/`MAX`) across all iters.
4. **Gates & criteria:** Evaluates `tc.criteria[]`, runs the paired-mode boost analyzer (`paired_boost_synth[]`), enforces the Required-feature gate (`feature_required_but_inactive` / `feature_combination_unsupported`), and derives WL `status` (`PASS` / `FAIL` / `PENDING`). Per-WL runtime errors mark that WL `FAIL` without aborting steps 3-4.

---

## Outputs and Acceptance

| Output path | Contents |
|---|---|
| `<run>/runs/<wl_id>.json` | Merged `status`, `failures[]`, `sub_case_results[]`, `criteria_summary`, `paired_boost_synth[]`, `tps_*`, `ttft_*`, `analysis.runtime_features.*`, `analysis._raw_metrics.*`. |
| `<run>/runs/_session.json` | `server.model_id` populated from `GET /v1/models` if null. |
| `<run>/logs/dispatch.log` & `<wl_id>-run.log` | Append-only routing/probe log and per-WL JSON dump of `sub_case_results` + `failures`. |

**Acceptance:** Every dispatched non-4xx/5xx WL populates Section 4 runtime fields, `sub_case_results[]`, `criteria_results[]`, and `status` (`PASS` / `FAIL` / `PENDING` / `BLOCKED`); failed WLs retain valid Section 4 skeletons with `failures[]`.
