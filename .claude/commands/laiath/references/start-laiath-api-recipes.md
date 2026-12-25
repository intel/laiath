# Start LAIATH API — Smoke Test, Stop Sequence, Quick Recipes & Anti-Patterns

Reference companion for `.claude/commands/laiath/start-laiath-api.md`.

---

## Step 4 — `--smoke` test (optional) `[AI]`

Fires 2 concurrent `/v1/chat/completions` calls to verify `N=2` scheduler paths (continuous batching, CB-disable gate, MTP verify batching):

```bash
fire_one () {
    local idx=$1
    local body="{\"model\":\"${MODEL_ID}\",\"messages\":[{\"role\":\"user\",\"content\":\"Count 1 to 20. Session ${idx}.\"}],\"max_tokens\":48,\"temperature\":0.0,\"stream\":false}"
    curl -sS --max-time 120 -X POST "http://127.0.0.1:${PORT}/v1/chat/completions" \
        -H "Content-Type: application/json" \
        -d "$body" \
        > "$LAIATH_WS/smoke_req${idx}.out"
}
fire_one 0 &
fire_one 1 &
wait

for idx in 0 1; do
    echo "[smoke] req${idx} metrics:"
    grep -o '"m3_batched_gpu":[^,]*\|"m3_batched_decode_steps":[^,]*\|"m3_decode_steps_total":[^,]*\|"decode_tps":[^,]*\|"finish_reason":"[^"]*' "$LAIATH_WS/smoke_req${idx}.out"
done
```

Expected metric shapes:
- **CB on (`LAIATH_DISABLE_CB=0`)**: `m3_batched_gpu: true`, `m3_batched_decode_steps == m3_decode_steps_total` (`> 0`).
- **CB disabled (`LAIATH_DISABLE_CB=1`)**: `m3_batched_gpu: false`, `m3_batched_decode_steps: 0`, `m3_decode_steps_total: <N>`.
- Both responses have non-empty `content` and `finish_reason` ∈ `{"stop", "length"}`.

---

## Step 5 — Stop the server `[AI]`

Use `/laiath:stop-laiath-api` (S-555) for canonical safe shutdown:

```bash
curl -s -X POST --max-time 5 http://127.0.0.1:${PORT}/shutdown
for i in $(seq 1 30); do
    tasklist 2>/dev/null | grep -qi laiath-api.exe || break
    sleep 1
done
# Last resort ONLY (partial tier-3 write / lockfile risk): taskkill //IM laiath-api.exe //F
```

---

## Common feature-flag quick recipes

| Goal | Env / flags |
|---|---|
| Vanilla AR decode, 2 sessions | `MAX_CONCURRENT=2 KV_DTYPE=bf16 LAIATH_DISABLE_CB=0 MTP_FLAG=--no-mtp` |
| CB-disable A/B reference run | Same as above with `LAIATH_DISABLE_CB=1` |
| TurboQuant K3V4 | `KV_DTYPE=turboquant_k3v4` (+ optional `--tq-min-context <N>` / `--kv-cache-skip-layers ...`) |
| MTP speculative decode | Drop `MTP_FLAG=--no-mtp` with sibling `<stem>-MTP.gguf` or explicit `--mtp-gguf <path>` |
| WL-08 shape (32K × 2 sessions) | `MAX_CTX=33280 MAX_CONCURRENT=2 KV_DTYPE=turboquant_k3v4` |
| Exact CI-profile launch (WL-11 etc.) | `RAW_SERVER_ARGS='--mtp-gguf "…" --max-concurrent 3 --max-ctx 190000 --pool-cushion 1 --pool-blocks 2969'` (from `resolve_ci_profile.py --field server_args`) |
| **192-expert pruned-v2** (`Qwen36_35B-A3B-pruned-v2.gguf`) | `GGUF=".../Qwen36_35B-A3B-pruned-v2.gguf" MTP_FLAG=--no-mtp MAX_CONCURRENT=1` (`workloads/ci-profiles/Q4_K_M-pruned-v2.json`; no MTP draft GGUF exists, issue #1007; keep `PREFILL_CHUNK_SIZE=0`) |

---

## Anti-patterns (do NOT do)

- Do NOT invoke `setvars.bat` on Panther Lake Windows boxes — append oneAPI component `bin` dirs directly (Step 0).
- Do NOT launch `laiath-api.exe` directly from git-bash without restoring `%SystemRoot%\System32` (`STATUS_DLL_NOT_FOUND`).
- Do NOT trust `cargo build -p laiath-api` alone to refresh `laiath_engine.dll` — always pair `-p laiath-engine` or run `/laiath:build-laiath-api`.
- Do NOT pass `"model": "default"` — query `/v1/models` first.
- Do NOT use default Python `urllib` User-Agent for smoke tests (may return HTTP 403); use `curl`.
- Do NOT PowerShell `Stop-Process` and immediately relaunch without waiting ≥ 1s for DLL handle release (or `taskkill //F`).
