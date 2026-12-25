# LAIATH API Build Runbook — Optional Stage/Smoke Steps, Ship List & CLI Reference

Reference companion for `.claude/commands/laiath/build-laiath-api.md`.

---

## Step 4 — (Optional) Stage ship dir `[AI]`

Only if `--ship-dir <DEST>` was passed.

```bash
DEST="$SHIP_DIR"
mkdir -p "$DEST"
for f in laiath-api.exe laiath_engine.dll laiath_kernels.dll laiath_kernels_lgrf.dll engines.toml dnnl.dll; do
    [ -f "$TARGET_DIR/$f" ] && cp "$TARGET_DIR/$f" "$DEST/"
done
echo "staged $DEST. Remember the runtime DLLs (see 'Ship list' below) must be on PATH at run time."
```

---

## Step 5 — (Optional) Smoke test `[AI]`

Only if `--smoke` was passed. Requires `LAIATH_GGUF` (path to a GGUF file in `Q4_0 | Q4_K_M | Q4_K_S | Q5_K_M | Q5_K_S` — see `engines.toml [engines.laiath] supported_quants`).

```bash
# Runtime PATH — target dir for laiath_*.dll + oneAPI redist for sycl.dll/dnnl.dll/ze_loader.dll.
export PATH="$LAIATH_WS/$TARGET_DIR:$LAIATH_ONEAPI_REDIST:$LAIATH_ONEAPI_BIN:$PATH"

"$LAIATH_WS/$TARGET_DIR/laiath-api.exe" \
    --gguf "$LAIATH_GGUF" \
    --host 127.0.0.1 --port 8080 \
    --max-ctx 4096 --max-tokens 64 \
    > "$LAIATH_WS/laiath-smoke.log" 2>&1 &
PID=$!

for i in $(seq 1 30); do
    sleep 1
    if curl -fsS http://127.0.0.1:8080/v1/models > "$LAIATH_WS/laiath-models.json" 2>/dev/null; then
        echo "ready in ${i}s"
        cat "$LAIATH_WS/laiath-models.json"
        kill $PID 2>/dev/null
        wait $PID 2>/dev/null
        echo "smoke OK"
        exit 0
    fi
done

echo "FAIL: server did not respond on /v1/models within 30s"
tail -n 40 "$LAIATH_WS/laiath-smoke.log"
kill $PID 2>/dev/null
exit 1
```

---

## Ship list (deployment to a fresh machine)

When deploying `laiath-api.exe` to a machine that doesn't have a checked-out repo, ship **everything in the table below**. Anything marked "from build" lives in `target/$PROFILE/`. Anything marked "from oneAPI" comes from the Intel oneAPI install and must be on `PATH` at run time or copied next to the exe.

| File | Source | Required for |
|---|---|---|
| `laiath-api.exe` | from build | the server binary itself |
| `laiath_engine.dll` | from build | engine cdylib (forward path) |
| `laiath_kernels.dll` | from build | GPU kernels FFI |
| `laiath_kernels_lgrf.dll` | from build | Q4_0 GGEMM LGRF kernel (required if any served model is Q4_0) |
| `engines.toml` | from build | engine manifest |
| `dnnl.dll` | from build (`build_windows.rs`'s `post_link_main_dll()` co-locates the build-resolved oneDNN next to the exe) | oneDNN (matmul / attention) |
| `sycl.dll`, `sycl8.dll` | from oneAPI compiler/latest/bin | SYCL runtime |
| `pi_level_zero.dll` | from oneAPI | Level Zero backend plugin |
| `ze_loader.dll`, `ze_intel_gpu*.dll` | from oneAPI | Level Zero loader / GPU driver |
| `intel-ocloc.dll`, `ocloc-*.dll` | from oneAPI ocloc/latest/bin | offline SPIR-V cache (optional) |

Run-time `PATH` on the deploy box:

```bash
export PATH="<exe-dir>:<oneapi>/compiler/latest/bin:<oneapi>/2026.1/bin:$PATH"
```

---

## Reference: cargo features (`crates/laiath-api/Cargo.toml:8-26`)

| Feature | Effect | Required? |
|---|---|---|
| `sycl` | Pulls `laiath-core/sycl` + `dep:laiath-kernels`. Without it, the engine + state modules are not compiled in. | **yes** for HTTP serving |
| `http` | Pulls axum, tokio-stream, futures-util, async-stream, clap, uuid — the entire HTTP stack. | **yes** for HTTP serving |
| `diagnostics` | Enables the debug-only environment reads (dumps, traces, fault switches); registry `laiath/crates/laiath-diag/env-registry.md`. Off by default; dev builds turn it on, ship builds leave it off. | no (dev only) |
| `default = []` | empty | — |

The `/v1/messages` Anthropic Messages endpoint and `--model-alias` CLI arg are unconditional (retired `anthropic` cargo feature, PR #548). SYCL is the only backend.

---

## Reference: server CLI (`crates/laiath-api/src/bin/laiath-api.rs`)

**Illustrative, NOT exhaustive** — always check `laiath-api.exe --help` or `#[arg(long)]` in `crates/laiath-api/src/bin/laiath-api.rs`:

```text
laiath-api --gguf <PATH> [options]

Required:
  --gguf <PATH>            GGUF model file (absolute or relative)

Common:
  --host <IP>              bind host             (default 127.0.0.1; non-loopback requires --tls-cert/--tls-key)
  --tls-cert <PATH>        PEM certificate chain, leaf first, no root (with --tls-key: serve HTTPS)
  --tls-key <PATH>         PEM private key (PKCS#8, SEC1 or PKCS#1)
  --port <N>               bind port             (default 8080)
  --max-ctx <N>            preallocated context  (default 8192)
  --max-tokens <N>         default gen length    (default 256)
  --max-concurrent <N>     concurrent requests   (default 4)
  --mtp-gguf <PATH>        explicit MTP draft model (default: auto-detect *-MTP.gguf)
  --no-mtp                 disable MTP speculative decoding
  --engine <ID>            override engine selection (default: autodetect from quant)
  --engines-manifest <P>   override engines.toml location
  --model-alias ALIAS=ID   model alias mapping (repeatable; resolves on /v1/chat/completions and /v1/messages)
  --kv-cache-dtype <T>     bf16 (default) | turboquant_k3v4 | turboquant_k8v4
  --pool-cushion <N>       BlockPool cushion multiplier (0 = auto)
  --pool-blocks <N>        resident KV BlockPool size, decoupled from --max-ctx (0 = auto)
  --prefill-chunk-size <N> chunked-prefill granularity in tokens (0 = per-arch default: qwen35moe→4096, gemma4→2048, others→512; see debug_decision_tree Branch E for chunk-boundary divergence)
  --gdn-snapshot-slots <N> GDN snapshot pool size (0 = engine default)
  --gdn-snapshot-policy <P> geometric (default) | recent
  --mtp-draft-size <N>     MTP speculative-decode draft depth k (default 2)
  --enable-admin           enable the admin endpoints (off by default)
  --allowed-host <HOST>    accepted Host header value (repeatable)
  --cors-origin <O>        CORS allowed origin   (default off)
```

A non-loopback `--host` (anything but 127.0.0.1, ::1, localhost) requires `--tls-cert` and `--tls-key` (both or neither) and the server refuses to start without them; a loopback host stays plain HTTP unless both are given. The certificate should come from your organization's PKI. TLS 1.3 and 1.2 only, BKM Table 29 cipher suites. When binding a specific IP while the certificate carries a DNS name, add `--allowed-host <dns-name>` (a wildcard bind such as `0.0.0.0` has the Host check off). TLS adds no authentication, so the non-loopback startup warning about missing authentication stays.

See `/laiath:start-laiath-api` for the mandated launch config of `workloads/ci-profiles/Q4_K_M-pruned-v2.json`.
