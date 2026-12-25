# Release-notes Pipeline — Engine Lifecycle, Teardown, and Failure Semantics

Reference companion for `.claude/commands/laiath/release-notes-pipeline.md`.

---

## Engine lifecycle `[AI]` -- per-WL spawn/teardown inside step 2

The orchestrator owns the `laiath-api` engine lifecycle whenever
`--from-step ∈ {1,2}` AND `--no-auto-engine` is NOT set. From-step 3 / 4
do not talk to the engine and skip this section entirely.

The release-notes pipeline runs at most one WL against the engine at a
time so each WL gets a server tuned to its own
`plan["engine_config"]` (parsed by step 1 from the WL MD's Summary
Concurrency cell and Advanced-Features section). That keeps
release-notes measurements honest: a multi-session WL like WL-07 does
not contend with the 4-default `--max-concurrent` budget, and a
single-session WL like WL-01 does not pay for a fan-out scheduler it
will never use.

This section mirrors the proven pattern in
the benchmark skill in the separate Benchmarks repo (`$LAIATH_BENCH_DIR`) (probe / spawn+poll /
teardown). The key delta is per-WL granularity. The cargo feature
set is `sycl,http`; both `/v1/chat/completions` and `/v1/messages`
are mounted unconditionally — the previous `--features anthropic`
gate at `laiath/crates/laiath-api/src/server.rs` was retired by
PR #548, so WL-04 (Anthropic-routed) works against any
`sycl,http` build.

### Step E1: Probe for an existing server

```bash
SERVER_URL="${SERVER_URL:-http://localhost:8080}"
HEALTH="${SERVER_URL%/v1}/health"
code=$(curl -s -o /dev/null -w "%{http_code}" --max-time 2 "$HEALTH" || echo "000")
```

- `code == 200`: set `STARTED_BY_SKILL=0`, skip Steps E2-E5. Step 2
  iterates WLs against the pre-existing engine; teardown will NOT
  touch it.
- otherwise: set `STARTED_BY_SKILL=1`, proceed to Step E2.

If `--no-auto-engine` was passed and `code != 200`: abort with a clear
error -- the operator asked us not to spawn, but nothing answers at
`--server-url`. Do NOT proceed.

### Step E2: Wipe historical binary, then rebuild from source (once)

```bash
BIN=laiath/target/release/laiath-api.exe
FEATURES="${ENGINE_FEATURES:-sycl,http}"
rm -f "$BIN"
(cd laiath && cargo build -p laiath-api --features "$FEATURES" --release)
```

Unconditional `rm` + rebuild guarantees "this run used the source tree
at HEAD". The rebuild happens ONCE; per-WL spawns reuse the same
binary with different CLI args.

### Step E3: Spawn the server (per WL)

Launch as a **background task** (`run_in_background=true` on the Bash
tool). The CLI flags come from the WL's `plan["engine_config"]`:

```bash
WL_ID="WL-NN"
PLAN_JSON="$RUN_DIR/plans/$WL_ID.plan.json"
MAX_CONC=$(python -c "import json,sys;print(json.load(open(sys.argv[1]))['engine_config']['max_concurrent'])" "$PLAN_JSON")
# Plan-derived `--max-ctx`. The MD's `input_tokens_design` +
# `output_tokens_design` are the contract for the prompt+output sizes
# this WL exercises; `--max-ctx` must be at least the sum (plus a small
# slack for chat-template overhead and turn growth on multi-turn WLs).
MAX_CTX=$(python -c "
import json,sys,math
p=json.load(open(sys.argv[1]))
i=int(p.get('input_tokens_design') or 4096)
o=int(p.get('output_tokens_design') or 512)
t=int(p.get('turns_design') or 1)
total = i*t + o*t + 256
total = int(total * 1.10)
print(((total + 511) // 512) * 512)
" "$PLAN_JSON")
echo "WL=$WL_ID max_ctx=$MAX_CTX max_conc=$MAX_CONC"
ADV_FEATURES_LC=$(python -c "import json,sys;print(','.join((json.load(open(sys.argv[1]))['engine_config'].get('advanced_features') or [])).lower())" "$PLAN_JSON")
# Turbo Quant (TQ) -> engine flag mapping: "turbo", "turbo quant", or bare "tq"
# adds `--kv-cache-dtype turboquant_k3v4` (3-bit keys + 2-bit values KV compression).
TQ_ARG=""
case ",$ADV_FEATURES_LC," in
  *turbo*|*,tq,*) TQ_ARG="--kv-cache-dtype turboquant_k3v4" ;;
esac

mkdir -p "$RUN_DIR/logs"
MTP_ARG=""
if [ -f "${LAIATH_MTP_GGUF}" ]; then
  MTP_ARG="--mtp-gguf ${LAIATH_MTP_GGUF}"
fi
PATH="${LAIATH_ONEAPI_BIN}:$PATH" RUST_LOG=info \
  laiath/target/release/laiath-api.exe \
    --gguf "$LAIATH_GGUF" \
    $MTP_ARG --enable-admin \
    --host 127.0.0.1 --port 8080 \
    --max-ctx "$MAX_CTX" \
    --max-concurrent "$MAX_CONC" \
    $TQ_ARG \
    > "$RUN_DIR/logs/server.$WL_ID.log" 2>&1
```

Feature mapping notes:
- `"MTP"` / `"Speculative"` -> CLI default ON (sibling `-MTP.gguf` auto-loads); add `--no-mtp` when absent from `advanced_features`.
- `"Radix"` / `"Prefix"` -> Always on (paged KV is the sole backend; legacy `--radix-cache` and `--kv-cache-dir` were removed).
- **Record the background `task_id`** returned by the Bash tool. Each WL has its own `task_id`; teardown uses that id to stop only this WL's engine.

### Step E4: Poll readiness (per WL)

```bash
READY="${SERVER_URL%/v1}/ready"
for i in $(seq 1 120); do
  code=$(curl -s -o /dev/null -w "%{http_code}" --max-time 2 "$READY" 2>/dev/null)
  if [ "$code" = "200" ]; then echo "ready after ${i}x2s"; break; fi
  sleep 2
done
```

Blocks up to ~4 minutes of model load. On timeout for a per-WL spawn:
`TaskStop` the engine task; mark the WL `FAIL` with an
`engine_ready_timeout` failure entry; continue to the next WL. Do NOT abort the whole pipeline.

### Step E5: Anthropic build-flag verify (plan §8 R1-09)

The check is per-BINARY, not per-spawn -- cache the result of the
first anthropic-routed verify and skip subsequent WL spawns.

```python
probe_body = {
    "model": "_probe_",
    "messages": [{"role": "user", "content": "hi"}],
    "max_tokens": 1,
    "stream": False,
}
resp = http.post(f"{SERVER_URL%/v1}/v1/messages", json=probe_body, timeout=5)
```

| HTTP code | Disposition | Orchestrator action |
|---|---|---|
| **404** | `/v1/messages` route absent (stale binary built against pre-PR-#548 source). | Emit error + rebuild hint `cargo build -p laiath-api --features sycl,http --release`. `TaskStop` current per-WL engine. Abort pipeline. |
| **400 / 422** | Route mounted; payload rejected (`_probe_` is not a real model id). | Cache "verified" for this binary; proceed. |
| **401 / 403** | Auth gate. | Log warning. Cache "verified". |
| **5xx** | Transient server error during probe. | Log warning. Cache "verified". |
| **Connection error / timeout** | Server unreachable. | `TaskStop`. Mark WL `FAIL` with `connectivity_failure` and continue. |

### Per-WL teardown

Use the HTTP `/shutdown` endpoint so `laiath-api` flushes metrics and releases GPU contexts cleanly instead of taking a hard `SIGKILL`:

```bash
SHUTDOWN_URL="${SERVER_URL%/v1}/shutdown"
HEALTH_URL="${SERVER_URL%/v1}/health"
graceful=true
curl -s -X POST --max-time 2 "$SHUTDOWN_URL" > /dev/null 2>&1
for i in $(seq 1 10); do
  code=$(curl -s -o /dev/null -w "%{http_code}" --max-time 1 "$HEALTH_URL" 2>/dev/null || echo "000")
  if [ "$code" = "000" ]; then break; fi
  sleep 0.5
done
if [ "$code" != "000" ]; then
  graceful=false
  # TaskStop(task_id=<this-WL's-engine>) + log warning under event=engine_graceful_shutdown_timeout
fi
echo "engine stopped (graceful=$graceful)" >> "$RUN_DIR/logs/server.$WL_ID.log"
```

Verify the background task exited within 2s after `/health` connection refused; force-stop if needed.

### Mid-WL engine restart (sub_case-driven, two-invocation pattern) `[AI]`

When a sub_case carries `restart_server_before: True` (WL-07 `miss_arm` and WL-08 `miss_arm`), expand the per-WL spawn-run-teardown sequence into one per sub_case using `--only-sub-case <NAME>`:

```bash
# Sub_case 1 -- hit_arm against engine spawn #1
WL_ID="WL-07"   # or WL-08 (MAX_CONC=2, 32K input x 2 sessions, TQ_ARG populated)
PLAN_JSON="$RUN_DIR/plans/$WL_ID.plan.json"
MAX_CONC=$(python -c "import json,sys;print(json.load(open(sys.argv[1]))['engine_config']['max_concurrent'])" "$PLAN_JSON")

PATH="${LAIATH_ONEAPI_BIN}:$PATH" RUST_LOG=info \
  laiath/target/release/laiath-api.exe \
    --gguf "$LAIATH_GGUF" $MTP_ARG --enable-admin --host 127.0.0.1 --port 8080 \
    --max-ctx "$MAX_CTX" --max-concurrent "$MAX_CONC" $RADIX_ARG $TQ_ARG \
    > "$RUN_DIR/logs/server.$WL_ID.hit_arm.log" 2>&1   # background task
# (record task_id, poll /ready)
python skills/release-notes/scripts/runner.py --run-dir "$RUN_DIR" --server-url "$SERVER_URL" --only-wl "$WL_ID" --only-sub-case hit_arm
# (per-sub_case graceful teardown)

# Sub_case 2 -- miss_arm against fresh engine spawn #2 (empty radix tree)
PATH="${LAIATH_ONEAPI_BIN}:$PATH" RUST_LOG=info \
  laiath/target/release/laiath-api.exe \
    --gguf "$LAIATH_GGUF" $MTP_ARG --enable-admin --host 127.0.0.1 --port 8080 \
    --max-ctx "$MAX_CTX" --max-concurrent "$MAX_CONC" $RADIX_ARG $TQ_ARG \
    > "$RUN_DIR/logs/server.$WL_ID.miss_arm.log" 2>&1  # background task
# (record new task_id, poll /ready)
python skills/release-notes/scripts/runner.py --run-dir "$RUN_DIR" --server-url "$SERVER_URL" --only-wl "$WL_ID" --only-sub-case miss_arm
# (per-sub_case graceful teardown)
```

Both runner invocations merge incrementally into `<run-dir>/runs/<WL_ID>.json`.

---

## Idempotency and Partial-failure rules

- `--from-step 1` ALWAYS creates `<out-root>/<YYYYMMDD-HHMMSS>/`; passing `--run-dir` with `--from-step 1` is rejected.
- `--from-step {2,3,4}` REQUIRES `--run-dir` with expected step-(N-1) artifacts:
  - Step 2: `<run-dir>/plans/_index.json` + `WL-*.plan.json`.
  - Step 3: `<run-dir>/runs/_session.json` + `WL-*.json`.
  - Step 4: `<run-dir>/workload_validation_report.md` + `runs/_session.json` + `runs/WL-*.json` (falls back to lexical-sorted `WL-*.json` when `_index.json` is absent).
- Re-running Step 1 (`case-gen`) against an existing run-dir overwrites `plans/` and resets `runs/*.json` skeletons. To re-run one WL without wiping others, edit `<run-dir>/plans/<WL>.plan.json` in place and invoke step 2 with `--only-wl <WL>`.
- **Capacity-blocked WLs (`plan["capacity_blocked"] == True`):** skip Steps E3-E5 entirely (no spawn, no `task_id`, no teardown entry). Invoke `runner.py --only-wl <WL>` so the skeleton's `BLOCKED` status, `reason`, `failures[]`, and `iters` are populated uniformly, then continue to the next WL.
- **Safety-net teardown (`STARTED_BY_SKILL=1`):** runs after step 4 OR on any abort at steps 1-4 / E1-E5. Stops any unstopped per-WL `task_id`, polls `/health` once (2s timeout), and reports per-WL teardown summary. When `STARTED_BY_SKILL=0`, leaves the pre-existing engine running.
