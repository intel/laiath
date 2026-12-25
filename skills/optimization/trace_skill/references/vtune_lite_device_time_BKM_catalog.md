# vtune-lite Device-Time BKM — Server-Mode Procedure & AI-Report Error Catalog

Companion reference for [`../vtune_lite_device_time_BKM.md`](../vtune_lite_device_time_BKM.md). Contains the full `laiath-api` server-mode tracing procedure (§ 7.5) and the common AI-report error catalog (§ 9).

> **ABI v0.7 note (2026-05-30):** The tier-3 SSD cache was removed on 2026-05-30, eliminating the warm-tier3 cache contamination hazard on current `main`. The **graceful-shutdown half** (`POST /shutdown` + `wait $SERVER_PID` so `atexit` flushes the Chrome JSON) and **one-server-process-per-case rule** remain mandatory; keep the tier-3 wipe steps below only when bisecting historical commits prior to 2026-05-30.

---

## 7.5 — Server-mode tracing (`laiath-api`) — graceful shutdown + cold-state hygiene

### 7.5.1 Two failure modes if skipped

1. **Chrome JSON flushes ONLY on clean process exit (`atexit` hook):**
   `Ctrl-C` or `taskkill /F` skips the L0 tracer's `atexit` handler, leaving a `0`-byte or truncated `.json` file that `chrome://tracing` rejects.
2. **Cross-run state contamination (historical tier-3 SSD cache / in-memory radix state across requests):**
   Reusing a running server merges all requests into a single unsplittable JSON timeline and hits warm prefix state (skipping cold prefill / MTP scratch setup).

### 7.5.2 Full server-mode capture procedure

```bash
# ---------- (a) BEFORE the vtune-lite run ----------
# A1. Ensure no laiath-api process is already running:
tasklist | grep -i laiath-api
# Prefer graceful shutdown if one is up:
curl -X POST http://127.0.0.1:8000/shutdown
# Last resort only (discards any in-flight trace):
taskkill /IM laiath-api.exe /F

# A2. On pre-2026-05-30 commits only, wipe legacy tier3 SSD cache (or export LAIATH_DISABLE_TIER3=1):
rm -rf "$HOME/.laiath/kv_cache"

# ---------- (b) THE vtune-lite run ----------
# B1. Launch laiath-api under vtune-lite with stderr redirected:
vtune-lite --chrome-device-logging --output-format json -o trace_wl08_cold.json \
  ./target/release/laiath-api.exe \
    --model <MODEL>.gguf \
    --port 8000 \
    --enable-mtp --mtp-k 2 \
    --enable-tq \
  2> server_trace.log &
SERVER_PID=$!

# B2. Wait for /health readiness:
until curl -fsS http://127.0.0.1:8000/health >/dev/null 2>&1; do sleep 1; done

# B3. Drive the workload via the client (do NOT wrap the client in a second vtune-lite):
# use your own concurrent-shared-prefix client here:
python <your_client>.py \
  --n-sessions 2 --prompt-len 32000 --output 256 --warmup 1 --iters 3 \
  2> client.log

# ---------- (c) AFTER the run — graceful shutdown is MANDATORY ----------
# C1. Trigger clean exit so vtune-lite's atexit handler flushes trace_wl08_cold.json:
curl -X POST http://127.0.0.1:8000/shutdown
# C2. Wait for process exit:
wait $SERVER_PID
# C3. Confirm trace JSON is non-empty (> 1 MB):
ls -la trace_wl08_cold.json
```

### 7.5.3 Post-run verification checklist

- [ ] `trace_*.json` exists and is `> 1 MB`.
- [ ] `server_trace.log` confirms cold prefill ran (no `tier3 hit` / `skipping prefill` on legacy commits).
- [ ] When MTP is enabled, trace contains `argmax_m` events (not `laiath_argmax_*` AR-only fallback).
- [ ] Each `trace_<case>.json` came from its own dedicated server launch + graceful `/shutdown`.

### 7.5.4 Real-world incident provenance

When bench (`51.5 tok/s`) and server (`37.7 tok/s`) disagreed, root-cause analysis showed the second server run hit warm cache (`FULL-SKIP`), released MTP scratch, and silently ran AR-only (`laiath_argmax_*` instead of `argmax_m`). Enforcing per-case fresh engine start + graceful `/shutdown` eliminated both empty JSONs and silent path downgrades.

---

## 9 — Common AI-report errors

| AI says | Truth | Required correction |
| --- | --- | --- |
| `"host accounts for 60% E2E, optimize host"` | vtune-lite L0 hook observer effect (`50–200 ms/round`) | Ignore host idle in vtune-lite; inspect only kernel events, or switch to [`../host_trace_BKM.md`](../host_trace_BKM.md) |
| `"kernel BW% = 98%"` | L3 cache hit (`BMG ~32 MB`, `PTL ~96 MB`) instead of DRAM | Re-test with buffer sweep (`NBUF >= 4`, each `buffer_size > L3`, rotate `iter % NBUF`) |
| `"decode time equals prefill time"` | Prefill was not sliced out | Use `argmax` (`laiath_argmax_*`, `argmax_f32_phase1`, or `argmax_m`) as round boundary; everything before first `argmax` is prefill |
| `"verify is 4× slower than AR"` | Expected when `M = 4` tokens per verify round | Normalize to wall-clock **per token**, not per verify round |
| `"argmax ran 4 times in one round"` | Normal `M = 4` verify | Check instead whether an `m=1` GEMV/norm kernel was looped `M` times (violates multi-M invariant `I4`) |
| `"decode round times inconsistent"` | First turn includes cold JIT / lazy init | Discard warmup turn 1; report median/best of turns `2..4` after `60 s` in-process cooldown |
| `"restarted bench 3 times to average"` | Separate processes re-pay JIT, IGC cache, SLM alloc, and oneAPI init | Run `1 warmup + 3 iter` inside **one** bench process separated by `/reset` |
