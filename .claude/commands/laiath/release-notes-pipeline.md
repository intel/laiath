---
description: "Orchestrate the 4-step release-notes pipeline (case-gen, WL runner, WVR analyzer, renderer) and per-WL laiath-api engine lifecycle."
---

# Release-notes Pipeline Orchestrator

> Part of the release-notes pipeline (PRD #390).
> Parallel suite under `.claude/commands/laiath/release-notes-*.md`.
> The legacy `/laiath:release-notes` entrypoint is NOT touched.

This skill orchestrates the four sub-skills against a single run directory (`<--from-step> .. 4`):

1. `/laiath:release-notes-wl-case-gen` -- Step 1 (MD -> plans + skeletons + session)
2. `/laiath:release-notes-wl-run` -- Step 2 (live engine -> runtime fields)
3. `/laiath:release-notes-wl-analyze` -- Step 3 (per-WL JSONs -> WVR)
4. `/laiath:release-notes-render` -- Step 4 (WVR + WL JSONs + README -> `release_notes.md` + `status.md`, including `{{TC_RELEASE_HIGHLIGHTS}}` from `<run>/plans/<wl_id>.plan.json`).

When `--from-step ∈ {1,2}` and `--no-auto-engine` is not set, it also owns the per-WL `laiath-api` engine lifecycle (probe / rebuild-once / spawn / poll-ready / Anthropic route verify / graceful `/shutdown` teardown). Full bash sequences, mid-WL restart handling, idempotency, and capacity-blocked rules live in `.claude/commands/laiath/references/release-notes-pipeline-stages.md`.

---

## Usage `[AI]`

This skill is `[AI]`-driven: there is no `python -m` entry point. The AI assistant invokes sub-skills `from-step .. 4` sequentially and runs the engine-lifecycle bash blocks itself.

| Parameter | Default | Required when | Notes |
|---|---|---|---|
| `from-step ∈ {1,2,3,4}` | `1` | always | Pipeline start step (`1`: full run; `2`: run+analyze+render; `3`: analyze+render; `4`: render only). |
| `out-root` | `.run/release-notes/` | step 1 | Creates `<out-root>/<YYYYMMDD-HHMMSS>/`. Mutually exclusive with `run-dir` when `from-step == 1`. |
| `run-dir` | (none) | `from-step ∈ {2,3,4}` | Existing run-dir with step-(N-1) artifacts. |
| `server-url` | `http://localhost:8080` (auto-engine) / required (`no-auto-engine`) | `from-step ∈ {1,2}` | Ignored when `from-step ∈ {3,4}`. |
| `laiath-source-dir` | `.` | step 4 | Source for README slices. |
| `iters` | `3` | step 2 | Override default iter count. |
| `no-auto-engine` | (off; auto-engine ON) | optional | Require `server-url` to point at an already-running engine; skip probe/build/spawn/teardown. |
| `engine-features` | `sycl,http` | optional | Cargo features passed to `cargo build -p laiath-api` when auto-engine rebuilds. |

### Mode table

| Mode | Flag | Pipeline | Required flags |
|---|---|---|---|
| a | `--from-step 1` (default) | 1 -> 2 -> 3 -> 4 | `--server-url` (or auto-engine default) |
| b | `--from-step 2` | 2 -> 3 -> 4 | `--server-url` (or auto-engine default), `--run-dir` |
| c | `--from-step 3` | 3 -> 4 | `--run-dir` |
| d | `--from-step 4` | 4 only | `--run-dir` |

---

## Required env vars and order of operations

| Env var | Default | Purpose |
|---|---|---|
| `LAIATH_GGUF` | `$LAIATH_MODEL_DIR/Qwen3.6-35B-A3B-GGUF/Qwen3.6-35B-A3B-UD-Q4_K_M.gguf` | Main inference GGUF (UD quant; do NOT use Qwen3.5-35B-A3B-Q4_K_M). Ask user once if missing. |
| `LAIATH_MTP_GGUF` | `$LAIATH_MODEL_DIR/Qwen3.6-35B-A3B-GGUF/qwen3.6-35b-Q4_0-pure-MTP.gguf` | MTP speculative-decode head GGUF (`--mtp-gguf`); omit if file missing. |
| `LAIATH_MAX_CTX` | (unused; ignored) | Auto-derived per WL from `input_tokens_design + output_tokens_design + turn growth + slack`. |
| `LAIATH_ONEAPI_BIN` | `/c/Program Files (x86)/Intel/oneAPI/2026.1/bin` (+ `dnnl`, `umf`, `tbb`, `mkl` `latest/bin`) | oneAPI runtime DLLs needed by `laiath_kernels.dll`. |

High-level execution order (read `.claude/commands/laiath/references/release-notes-pipeline-stages.md` before executing Steps E1-E5 or teardown):

1. **Step E1 (Probe):** Check `${SERVER_URL%/v1}/health`. `200` -> `STARTED_BY_SKILL=0` (reuse existing server); non-200 -> `STARTED_BY_SKILL=1` (or abort if `--no-auto-engine`).
2. **Step E2 (Rebuild once):** If `STARTED_BY_SKILL=1`, `rm -f laiath/target/release/laiath-api.exe` and `cargo build -p laiath-api --features "$FEATURES" --release`.
3. **Step 1 (`case-gen`):** Runs before any spawn so `plan["engine_config"]` exists for every WL.
4. **Step 2 per-WL loop:** For each row in `<run>/plans/_index.json`:
   - If `plan["capacity_blocked"] == True`: skip spawn/teardown, run `runner.py --only-wl <WL>` to stamp `BLOCKED`, continue.
   - Otherwise spawn per WL (or per `sub_case` via `--only-sub-case` when `restart_server_before == True`), poll `/ready` (Step E4), verify `/v1/messages` once for Anthropic WLs (Step E5), run `runner.py`, and shut down gracefully via `POST /shutdown` (the spawn passes `--enable-admin`) + `TaskStop` fallback.
5. **Steps 3 and 4 (`wl-analyze`, `render`):** Always run after step 2 completes (even when individual WLs failed).
6. **Safety-net teardown:** Always runs on completion or any abort; stops any remaining `STARTED_BY_SKILL=1` background `task_id` and leaves `STARTED_BY_SKILL=0` engines untouched.

---

## Output layout

```
.run/release-notes/<YYYYMMDD-HHMMSS>/
|-- plans/   (_index.json, WL-NN.plan.json)
|-- runs/    (_session.json, WL-NN.json)
|-- logs/    (case-gen.log, dispatch.log, server.WL-NN.log, WL-NN-run.log)
|-- workload_validation_report.md
|-- release_notes.md
`-- status.md
```

## Acceptance summary

- Modes `a/b/c/d` (`--from-step 1..4`) produce their expected artifact subsets under `<out-root>/<run-id>/`.
- Auto-engine spawns `laiath-api.exe` when port 8080 is free, tears down cleanly after step 4, reuses pre-existing engines (`STARTED_BY_SKILL=0`), and aborts cleanly under `--no-auto-engine` when no server answers.
