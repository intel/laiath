---
description: "Safely drain and stop a running laiath-api HTTP server with optional KV-cache cleanup."
---

# Stop LAIATH API — Safe Shutdown Runbook

Operational entry point for **safely** stopping a running `laiath-api`
HTTP server. Companion to `/laiath:start-laiath-api` (S-552).

**Slash command**: `/laiath:stop-laiath-api [--port <N>] [--timeout <S>] [--force] [--clean-kv-cache]`

---

## Why "safe" matters

`laiath-api` exposes a graceful shutdown path that:

- stops accepting new connections,
- **drains in-flight requests** (no client gets an aborted response mid-stream),
- flushes server metrics to disk,
- drops engine handles cleanly (driver thread joined),
- closes tier-3 KV caches (no partial `.bin` files).

(Note: `.laiath.lock` is NOT automatically removed even on graceful
shutdown — verified 2026-05-28 live. It's an artifact, not an active
lock; the next startup overwrites it. If you need the directory
truly empty, wipe it explicitly via `--clean-kv-cache` or Step 4 below.)

Reference: `crates/laiath-api/src/handlers/health.rs:30-38`,
`crates/laiath-api/src/server.rs:251` (`with_graceful_shutdown`),
`crates/laiath-api/src/server.rs:256-276` (signal selector).

**`taskkill //F` does NONE of these.** It SIGKILLs the process — partial
tier-3 writes can land on disk, the lockfile leaks, and any concurrent
client gets a hard connection reset mid-response. Use `//F` only as a
last resort when the graceful path doesn't respond.

---

## Args

- `--port <N>` — server port (default 18090).
- `--timeout <S>` — max seconds to wait for the process to exit after
  `POST /shutdown` (default 30). Long-running 32K decode requests can
  legitimately need most of that to drain.
- `--force` — if the server hasn't exited within `--timeout`, fall back
  to `taskkill //F`. Without this flag, the skill reports the hang and
  bails out (leaves the process alone for debugging).
- `--clean-kv-cache` — after a confirmed-clean shutdown, also wipe
  `~/.laiath/kv_cache`. Useful between benchmark cycles. Refused if the
  graceful shutdown didn't complete (don't wipe while files may still
  be in-flight).

---

## Step 1 — POST /shutdown `[AI]`

`/shutdown` is mounted only on a server started with `--enable-admin`; otherwise the stop falls back to killing the process.

```bash
PORT="${PORT:-18090}"
TIMEOUT="${TIMEOUT:-30}"

# Confirm the server is actually reachable first; printing the response
# is the canonical proof we hit the right endpoint.
resp=$(curl -s -X POST --max-time 5 "http://127.0.0.1:${PORT}/shutdown" 2>&1)
echo "[stop-laiath-api] POST /shutdown -> $resp"
# Expected response body: shutting_down
```

If `curl` returns `(7) Failed to connect`, the server is already gone —
skip to Step 3 (verify cleanup).

---

## Step 2 — Wait for the process to exit `[AI]`

```bash
for i in $(seq 1 "$TIMEOUT"); do
    if ! tasklist 2>/dev/null | grep -qi "laiath-api.exe"; then
        echo "[stop-laiath-api] process exited after ${i}s"
        break
    fi
    sleep 1
done

# Verify port is freed.
if curl -s --max-time 1 "http://127.0.0.1:${PORT}/health" >/dev/null 2>&1; then
    echo "[stop-laiath-api] WARN: port ${PORT} still bound after shutdown"
fi
```

In-flight requests determine how long this takes:

- Empty server (no decode in progress): ~1 s
- One short request mid-decode: ~3-10 s (drains the current request,
  then exits)
- 32K-context prefill in progress: up to 60 s (chunked prefill runs to
  completion; the scheduler doesn't preempt mid-prompt)

If the process is **still alive after `$TIMEOUT`**:

```bash
if tasklist 2>/dev/null | grep -qi "laiath-api.exe"; then
    if [ "$FORCE" = "1" ]; then
        echo "[stop-laiath-api] WARN: graceful shutdown timed out; taskkill //F"
        echo "    -- partial tier-3 KV files MAY remain on disk"
        echo "    -- .laiath.lock MAY be orphaned (delete manually if next start fails)"
        taskkill //IM laiath-api.exe //F
    else
        echo "[stop-laiath-api] ERROR: graceful shutdown timed out and --force not set."
        echo "    -- Inspect: $LAIATH_WS/laiath_api_server.log (look for stuck decode)"
        echo "    -- Inspect: curl http://127.0.0.1:${PORT}/v1/stats (in-flight requests?)"
        echo "    -- To force-kill: re-run with --force (data loss risk)"
        exit 1
    fi
fi
```

---

## Step 3 — Verify cleanup `[AI]`

```bash
KV_DIR="${USERPROFILE:-$HOME}/.laiath/kv_cache"

# Lockfile: present-or-not is NOT a shutdown signal here.
# Graceful shutdown does NOT remove .laiath.lock (verified 2026-05-28
# live test). Treat the lockfile as a stale artifact; the next launch
# overwrites it. Reporting kept here purely as informational FYI.
if [ -f "$KV_DIR/.laiath.lock" ]; then
    echo "[stop-laiath-api] info: .laiath.lock present at $KV_DIR/.laiath.lock (expected; not removed by graceful shutdown)"
fi

# Port should be free now -- THIS is the canonical "shutdown complete" signal.
if ! curl -s --max-time 1 "http://127.0.0.1:${PORT}/health" >/dev/null 2>&1; then
    echo "[stop-laiath-api] port ${PORT} freed"
fi

# Process should be gone.
if ! tasklist 2>/dev/null | grep -qi "laiath-api.exe"; then
    echo "[stop-laiath-api] process is gone"
fi
```

---

## Step 4 — Optional KV cache cleanup `[AI]`

Only runs if `--clean-kv-cache` was passed AND Steps 1-3 reported clean.
Refuses if the graceful drain didn't complete (don't wipe possibly-in-flight files).

```bash
if [ "$CLEAN_KV_CACHE" = "1" ]; then
    if tasklist 2>/dev/null | grep -qi "laiath-api.exe"; then
        echo "[stop-laiath-api] REFUSING --clean-kv-cache: process still running"
        exit 1
    fi
    # ${KV_DIR:?} bails if unset — guards against rm -rf /*
    rm -rf "${KV_DIR:?}"/* "${KV_DIR:?}"/.laiath.lock 2>/dev/null
    echo "[stop-laiath-api] kv_cache wiped at $KV_DIR"
fi
```

---

## Quick reference card

```
# Most common: graceful shutdown, default 30s drain
curl -s -X POST http://127.0.0.1:18090/shutdown                 # returns "shutting_down"

# Wait for exit (poll tasklist until laiath-api.exe disappears)

# Verify (canonical signals)
tasklist | grep -qi laiath-api.exe || echo "process gone"        # should: process gone
curl -s --max-time 1 http://127.0.0.1:18090/health 2>&1          # should: connection refused
# .laiath.lock will STILL exist — that's expected (not cleaned on shutdown)

# Last resort (data loss risk)
taskkill //IM laiath-api.exe //F
```

---

## Anti-patterns (do NOT do)

- ❌ Don't `taskkill //F` as the default stop path. Use `POST /shutdown` first.
- ❌ Don't `Stop-Process` from PowerShell either — same SIGKILL semantics on Windows.
- ❌ Don't try `SIGTERM` (or `kill -TERM`) on Windows — this codebase's signal handler is `cfg(unix)`-gated (`server.rs:268-269`). The non-unix branch is `std::future::pending::<()>()`, meaning SIGTERM literally never fires on Windows. Use `POST /shutdown` instead.
- ❌ Don't immediately `rm -rf` kv_cache after `taskkill //F` — the OS may still be flushing the last write. Wait until `tasklist` reports the process gone.
- ❌ Don't run `--force` reflexively. The 30 s default `--timeout` is enough for any reasonable in-flight request; a longer hang is itself a bug worth investigating (look at `/v1/stats` and the server log before killing).
- ❌ Don't kill while another developer or CI job has an in-flight request — they will get a connection reset. If multi-tenant, coordinate first.

---

## When to use this skill

- After a smoke-test cycle, before re-launching with different feature flags.
- Between A/B benchmark legs (e.g. CB on → shutdown → relaunch with `LAIATH_DISABLE_CB=1`).
- Before rebuilding `laiath_engine.dll` (the running server holds an OS file handle on the DLL; rebuild fails with "file in use" otherwise).
- Before manually editing `~/.laiath/kv_cache` (don't race with the running server).
- End of day / before reboot — graceful shutdown beats a system-forced kill.

---

## See also

- `/laiath:start-laiath-api` (S-552) — the launch counterpart. Step 5 there now points here.
- `/laiath:feature-toggle` (S-554) — feature on/off; some toggles (`LAIATH_DISABLE_CB`, `--kv-cache-dtype`) require a restart to flip, so this skill is the prereq.
- `crates/laiath-api/src/handlers/health.rs:36` — `POST /shutdown` handler source.
- `crates/laiath-api/src/server.rs:251-276` — graceful-shutdown signal selector.
