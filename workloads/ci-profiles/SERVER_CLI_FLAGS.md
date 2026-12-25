# LAIATH Server CLI Flags Reference

> Derived from `laiath/crates/laiath-api/src/bin/laiath-api.rs` (maintained by hand; that file is authoritative).
> Last updated: 2026-11-27.

## Usage

```
laiath-api --gguf <path> [OPTIONS]
```

All tuning flags can be placed directly in a CI profile's `server_args` field.

---

## Core

| Flag | Type | Default | Description |
|------|------|---------|-------------|
| `--gguf` | String | **required** | Path to GGUF model file |
| `--host` | String | `127.0.0.1` | Bind address |
| `--tls-cert` | String | _(none)_ | PEM certificate chain (leaf first, no root); requires `--tls-key`; serves HTTPS |
| `--tls-key` | String | _(none)_ | PEM private key (PKCS#8, SEC1 or PKCS#1); requires `--tls-cert`; certificate and key are vetted at start-up (expiry, key size, signature algorithm, Unix key mode) |
| `--tls-min-version` | `1.2`\|`1.3` | `1.2` | Lowest TLS version of the HTTPS listener (`1.3` = TLS 1.3 only) |
| `--tls-ca-bundle` | String | _(none)_ | PEM file of extra CA certificates for outbound fetches (env `LAIATH_TLS_CA_BUNDLE`) |
| env `LAIATH_ALLOW_HTTP_PROXY` | `1` or unset | _(unset)_ | `1` accepts an `http://` `HTTPS_PROXY` for the outbound CONNECT tunnel (plaintext hop to the proxy, tunnelled TLS still verified); otherwise refused |
| `--port` | u16 | `8080` | Bind port |
| `--max-tokens` | usize | `256` | Default max generation tokens |
| `--max-ctx` | usize | `8192` | Max pre-allocated context length |
| `--default-system` | String | `"You are a helpful assistant."` | System prompt when client sends none |
| `--model-alias` | ALIAS=ID | _(repeatable)_ | Model name mapping |
| `--max-concurrent` | usize | `4` | Scheduler concurrency limit |
| `--profiles-file` | String | _(none)_ | Virtual model profiles JSON path |
| `--cors-origin` | String | `off` | CORS policy for read-only endpoints; `off` sends no CORS headers, `*` or an origin opts in |
| `--enable-admin` | bool | `false` | Mount `/shutdown` and `/v1/admin/*` (they change process, telemetry or cache state; no authentication); requests with an `Origin` header are refused on them |
| `--allowed-host` | String | _(none, repeatable)_ | Extra `Host` header name accepted besides loopback names and the bound IP |
| `--device` | i32 | _(SYCL default GPU)_ | Level-Zero device index (see `--list-devices`); `LAIATH_GPU` env still wins |
| `--list-devices` | bool | `false` | Print available Level-Zero GPUs and exit (`--gguf` not required) |
| `--mmproj` | String | _(none: text-only)_ | Vision-tower (mmproj) GGUF path; no sibling auto-detect |
| `--tokenize-reuse` | bool | `false` | Prompt-reuse tokenizer table on (`LAIATH_TOKENIZE_REUSE=1`); explicit env wins |

Binding `--host` to a non-loopback address requires `--tls-cert` and `--tls-key` (the server refuses to start otherwise) and logs a warning: TLS adds no authentication and the server has no authentication, so the port must not be exposed to untrusted networks. Requests whose `Host` header is not a loopback name, the bound IP or an `--allowed-host` value are refused (blocks DNS rebinding), and admin routes also refuse any request carrying an `Origin` header.

## MTP (Speculative Decoding)

| Flag | Type | Default | Description |
|------|------|---------|-------------|
| `--mtp-gguf` | String | _(auto-detect sibling)_ | MTP head GGUF path |
| `--no-mtp` | bool | `false` | Disable MTP entirely |
| `--mtp-draft-size` | usize | _(engine: 2)_ | MTP draft depth `k` for the Qwen3.6 continuous-batching path, clamped `1..=8` (`LAIATH_MTP_DRAFT_SIZE`; explicit env wins) |

## DSpark / DFlash2 / DSpine Drafts

| Flag | Type | Default | Description |
|------|------|---------|-------------|
| `--dspark-draft` | String | _(none)_ | DSpark draft checkpoint (`Qwen35Dense` only; exclusive with `--mtp-gguf`) |
| `--dspark-block-size` | u32 | `3` | Drafted tokens per round (verify width +1); `0` = the draft's own `block_size` |
| `--dflash2-draft` | String | _(none)_ | DFlash2 draft GGUF (`general.architecture = "dflash"`; `Qwen35Dense` only; exclusive with `--dspark-draft` / `--mtp-gguf`) |
| `--dflash2-cobatch-width` | u32 | _(engine / `LAIATH_DFLASH2_COBATCH_WIDTH`)_ | DFlash2 real-batching co-batch width; unset keeps the env value |
| `--dflash2-radix` | bool | `false` | Force DFlash2 radix-prefix reuse on. Default without a flag: default on for a Qwen4Moe target on a discrete GPU (ragged engine at mc > 1; at mc 1 the mc 1 solo route serves radix itself: rung cap `prompt_len - 2047`, `seed_radix_replay_base` + replay ingest, chunk-end rungs, prompt-key publish, echo `[dflash2_solo] radix ...`); off on the PTL iGPU for Qwen4Moe; default on for a Qwen3.8-27B (`qwen35`) target at any `--max-concurrent` when it fits device memory (else off; see the fit gate in dflash-speculative-decoding.md) (at mc 1 the N=1 bypass serves radix itself, as the Qwen4Moe solo route, image requests stay cold; above 1 its scheduler slots serve radix; discrete GPU and PTL iGPU; allocates the engine-wide `shared_fa_kv_backing` + `gdn_state_pool`, about 4-6.5 GB) and off for other DFlash2 targets (needs memory headroom for extra snapshots) |
| `--no-dflash2-radix` | bool | `false` | Force DFlash2 radix-prefix reuse off (opt out of the Qwen4Moe and Qwen3.8-27B (any mc, when it fits device memory) defaults; skips the shared KV/GDN pools, the mc 1 solo route runs today's path) |
| `--dspine-draft` | String | _(none)_ | DSpine draft GGUF (causal dflash arch); needs `--no-mtp` |
| `--dspine-width` | u32 | `16` | DSpine verify width: 4, 8, 12 or 16; only read with `--dspine-draft` |
| `--no-dspine` | bool | `false` | Disable DSpine even when `--dspine-draft` is set |

## KV Cache / TurboQuant

| Flag | Type | Default | Env Var | Description |
|------|------|---------|---------|-------------|
| `--kv-cache-dtype` | String | `bf16` | `LAIATH_KV_FORMAT` | `bf16` / `turboquant_k3v4` / `turboquant_k8v4` |
| `--tq-min-context` | usize | `0` | `LAIATH_TQ_MIN_CONTEXT` | TQ bypass threshold (context < N stays bf16); 0=always TQ |
| `--tq-skip-layers` | String | `""` | `LAIATH_TQ_SKIP_LAYERS` | Comma-separated FA layer indices to keep bf16 |
| `--dropkv-budget` | f32 | _(off)_ | _(none)_ | DropKV eviction: keep this fraction (0,1) of the prompt KV after prefill. Needs `--no-mtp`, `--kv-cache-dtype bf16`, `--max-concurrent 1`, qwen35 dense (else `DROPKV_REJECT`) |

## Memory / Pool

| Flag | Type | Default | Env Var | Description |
|------|------|---------|---------|-------------|
| `--pool-cushion` | u32 | `0` (auto) | `LAIATH_POOL_CUSHION` | Pool sizing multiplier. 0=auto (1x@mc=1, 3x@mc>=2). Ignored when `--pool-blocks` is set |
| `--pool-blocks` | usize | `0` (auto) | `LAIATH_POOL_BLOCKS` | Absolute pool block count. Overrides the cushion formula. 0=use formula |
| `--prefill-chunk-size` | usize | `0` (arch default) | `LAIATH_PREFILL_CHUNK_SIZE` | Prefill chunk granularity (main + MTP). 0=per-arch default (qwen:4096, gemma4:2048, others:512) |

## GDN Snapshot

| Flag | Type | Default | Env Var | Description |
|------|------|---------|---------|-------------|
| `--gdn-snapshot-policy` | String | _(engine: geometric)_ | `LAIATH_GDN_SNAPSHOT_POLICY` | `geometric` (single-turn) or `recent` (multi-turn) |
| `--gdn-snapshot-slots` | u32 | `0` (engine: 16/12) | `LAIATH_GDN_SNAPSHOT_SLOTS` | Total snapshot pool slots. Each ~90 MB. cache_region = slots - (mc+1) must be >= mc |
| `--radix-midflight-share` | bool | `false` | `LAIATH_RADIX_MIDFLIGHT_SHARE` | Share radix nodes mid-prefill; only for deployments with overlapping never-warmed sessions on a cold prefix (can exhaust the GDN pool) |
| `--prefix-wait` | bool | `false` | `LAIATH_PREFIX_WAIT` | Concurrent requests sharing a prefix defer behind the peer's pending radix insert; same-offset hints share one GDN save |

## NVMe Offload

| Flag | Type | Default | Env Var | Description |
|------|------|---------|---------|-------------|
| `--nvme-offload-dir` | String | _(none)_ | `LAIATH_NVME_OFFLOAD_DIR` | Enable KV/GDN offload with this spill directory |

## SSD MoE Expert Offload (SMOE)

| Flag | Type | Default | Env Var | Description |
|------|------|---------|---------|-------------|
| `--ssd-moe-enable` | bool | `false` | `LAIATH_MOE_SSD_ENABLE` + `LAIATH_SMOE_ENABLE` + `LAIATH_SMOE_PREFILL_ARENA` | Single switch for SSD MoE expert offload + SMOE substitution + the reusable-arena pipelined prefill; explicit env vars still override any of the three individually; on dGPU table mode, SMOE substitution is on by default (`--no-smoe-substitution`) |
| `--no-smoe-substitution` | bool | `false` | `LAIATH_SMOE_ENABLE=0` | With `--ssd-moe-enable`: disable SMOE expert substitution; explicit env still wins |
| `--moe-prefetch` | bool | `false` | `LAIATH_MOE_TABLE_PREFETCH=1` | Enable dGPU table-mode next-layer expert prefetch (default off, opt-in; needs `--ssd-moe-enable`; iGPU / no offload inert); explicit `LAIATH_MOE_TABLE_PREFETCH=0` wins |
| `--ssd-pool-stats` | bool | `false` | `LAIATH_SSD_POOL_STATS` | Periodic expert pool occupancy/hit-rate logging (diagnostic knob, independent of `--ssd-moe-enable`) |
| `--moe-cpu-experts` | bool | `false` | `LAIATH_MOE_CPU_EXPERTS=1` | Compute host-tier experts on the CPU from pinned host SOA slots instead of copying over PCIe (dGPU table mode only; explicit env wins) |

## Engine Selection

| Flag | Type | Default | Description |
|------|------|---------|-------------|
| `--engines-manifest` | Path | _(auto-detect)_ | Override `engines.toml` path |
| `--engine` | String | _(autodetect)_ | Force engine ID, skip autodetect |

## Logging

| Flag | Type | Default | Env Var | Description |
|------|------|---------|---------|-------------|
| `--log-format` | String | `text` | `LAIATH_LOG_FORMAT` | `text` or `json` |
| `--log-dir` | Path | _(none)_ | `LAIATH_LOG_DIR` | Daily-rotating log directory |

---

## Conventions

- `0` = "auto/engine default" for all numeric tuning flags. Engine applies per-arch heuristics.
- Explicit env var always wins over CLI flag (env var set by caller > flag > engine default).
- Flags not listed here are internal/experimental env vars read directly by the engine (see `LAIATH_*` env vars in engine-base source).

---

## Profile-level fields: `report_model` / `report_group`

These two fields live in the CI profile JSON itself (`workloads/ci-profiles/*.json`),
not on the `server_args` CLI line, but they're mandatory alongside `model_dir` —
`resolve_ci_profile.py` fails loudly if either is missing. Together they determine
where a profile's CI artifacts land (post-PR-#1349 ci-reports reorg):

```
ci-reports/<category>/windows/<report_model>/<report_group>/
```

(`<category>` is `perf-sweep` for perf-mode profiles, `WL` for e2e/wl-qwen38/soak
modes.)

- **Reuse an existing `report_group`** for a new profile that's a sibling of an
  existing one — same fundamental thing being measured (e.g. two single-session
  DFlash2 perf profiles sharing `report_model=qwen38, report_group=DFlash2`,
  disambiguated only by output filename).
- **Create a new `report_group`** when the new profile measures something
  structurally different (e.g. aggregate multi-session/continuous-batching
  throughput vs single-session throughput — see the `DFlash2` vs `DFlash2-CB`
  split).

For the full authoring workflow — the case-catalog row schema, when a new
pytest test function is needed, and how to verify a new case before committing —
see `/laiath:wl-catalog-add`.
