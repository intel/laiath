# Changelog

All notable changes to LAIATH (Rust LLM inference engine for Intel GPUs) will be documented in this file.

The format is based on [Keep a Changelog](https://keepachangelog.com/en/1.1.0/).

## [Unreleased]

### Changed

- `--cors-origin` now defaults to `off` (no CORS headers); `*` or an origin must be passed explicitly.
- `/shutdown` and `/v1/admin/*` are mounted only with the new `--enable-admin` flag; they refuse requests carrying an `Origin` header.
- New repeatable `--allowed-host <HOST>` flag extends the accepted `Host` header names (loopback names and the bound IP are always accepted).
- Binding `--host` to a non-loopback address logs a warning, since the server has no authentication.
- **BREAKING:** binding `--host` to a non-loopback address now requires the new `--tls-cert <PEM chain>` and `--tls-key <PEM key>` flags (both or neither); `laiath-api` refuses to start without them. They serve HTTPS with TLS 1.3 and 1.2 only and the Intel TLS BKM Table 29 cipher suites. Loopback binds stay plain HTTP unless both flags are given. Handshake failures are logged.
- The server certificate and key are checked at start-up (expiry, RSA >= 2048 / EC >= 256 bits, no SHA-1/MD5 signature, Unix key file not group/other readable); the new opt-in `--tls-min-version 1.3` serves TLS 1.3 only and `--tls-ca-bundle <PEM>` (env `LAIATH_TLS_CA_BUNDLE`) adds CA certificates for outbound `image_url`/document fetches.
- Remote `image_url`/document fetches refuse an `HTTPS_PROXY` that is not an `https://` URL (no plaintext hop to the proxy). Opt-in `LAIATH_ALLOW_HTTP_PROXY=1` accepts an `http://` proxy for the CONNECT tunnel (one warning per process; the tunnelled TLS session is still verified end to end).
- Test builds of `laiath-api` use reqwest with rustls only (no native-tls/OpenSSL).
- **BREAKING:** remote `image_url` / document URLs must use `https`; `http://` now returns 400. The outbound fetch client uses TLS 1.3 and 1.2 with BKM Table 29 suites and logs connect/TLS failures (host and error only).
- New `diagnostics` cargo feature gates debug environment variables (inventory in `crates/laiath-diag/env-registry.md`); shipped builds omit it. `/version` reports a `diagnostics` boolean.
- Native libraries are built with hardening flags.

### Fixed

- `--request-log` open failure is now a non-fatal warning (was a startup panic), so a mis-permissioned log path no longer crash-loops the server.

### Changed — atomic engine-DLL flip (PR `engine-dll-flip` — May 2026)

The api `laiath-api.exe` no longer links the engine in-process by default. It now loads the engine via the `abi_stable` cdylib boundary at boot (manifest `engines.toml` → selection cascade → `RootModule::load_from_file`) and dispatches requests through `EngineRootRef`. This is the architectural close-out of the `docs/architecture/authoritative-architecture.md` §3.10 "engine DLL boundary" gap.

#### What's different

- **Single api binary, two engine cdylibs.** Pre-flip: `cargo build --release` produced `laiath-api.exe` (default Q4_K_M etc.) AND `laiath-api-int4.exe` (a separately-built variant with `--features int4-pure`). Post-flip: ONE `laiath-api.exe` autodetects the right engine via `probe_gguf_quant` + `engine_select` cascade. Q4_0 → `laiath_engine_int4_pure.dll`. Q4_K_M / Q5_K_M / Q6_K / Q8_0 → `laiath_engine_default.dll`. Both cdylibs ship alongside the api executable.
- **`engines.toml` runtime selection manifest.** Mandatory at run time; placed next to the api binary. Maps quant tag → cdylib path + `min_abi_version`.
- **ABI minor bump v0.1 → v0.3.** Two minor bumps in this PR: v0.1 → v0.2 added `histograms`, `feature_trace`, `cache_events` fields on `ROutcome` (C3.1); v0.2 → v0.3 added the `engine_init(REngineConfig)` FFI verb (C4.1). The api refuses to load any cdylib whose ABI minor version is < the api's required floor (handshake enforced by `abi_stable::RootModule::load_from_file`; the additional manifest-level `min_abi_version` check is schema-landed but runtime-enforcement deferred — see `docs/pending-tasks/min-abi-version-enforcement.md`).
- **Cargo default flip.** `crates/laiath-api/Cargo.toml`: `default = ["legacy-in-process-engine"]` → `default = []`. Plain `cargo build -p laiath-api` now boots the DLL path. The legacy in-process path remains buildable via `cargo build -p laiath-api --features legacy-in-process-engine` for ONE transition release per `docs/decision/design-tradeoff-registry.md` §DT-007. The legacy feature will be removed in a follow-up release.
- **Source layout.** Three native modules (`model`, `session`, `spec_decode`) physically moved from `crates/laiath-core/src/` to `crates/laiath-engine-base/src/` (C2). The 4 façade modules (`memory`, `cache`, `scheduler`, `reference`) remain in `laiath-core` as 1-line `pub use` shims pointing directly at sibling crates (per ADR-6 = C). `laiath-core` is reverse-shimmed (`pub use laiath_engine_base::*;`) for one transition release.
- **Grammar moves engine-side (C3.3).** Grammar masking now runs inside the cdylib worker, not on the api side. Grammar specs ride `REngineRequest::extras` as RKv entries (`grammar.kind`, `grammar.spec`, `grammar.parallel_tool_calls`, `grammar.named_function`) — no struct-shape ABI change required.
- **Cancel discipline established (C3.2b + C4 driver).** New DT-006 invariant: workers observe `cancel.load(Acquire)` at every per-token / per-chunk dispatch site and at finalize before any post-decode write site (radix-tree entry insert). The api translates client connection close → `engine_cancel(handle)` → `Arc<AtomicBool>::store(true, Release)`. Cancel-final SSE frame is emitted before connection teardown (`message_delta { delta.stop_reason: "cancelled" }`). (Pre-v0.7 the canonical write site was `tier_cache.store_async(...)`; the tier cache was removed in v0.7 and the invariant now anchors on the radix insert.)
- **`PrefillDone` SSE frame (P-2).** Workers emit `RTokenEventVariant::PrefillDone { prompt_tokens }` immediately after tokenization. The api's Anthropic SSE generator delays `message_start` until this frame arrives — closes the latent `input_tokens=0` bug present in pre-flip Anthropic-compat output.

#### Removed

- `laiath-api`'s `int4-pure` cargo feature (C3.2d). Quant-shape difference moves engine-side: each cdylib's worker routes its own forward path via `laiath_engine_base::model::forward::*` (default) or `::int4::*` (int4-pure cdylib). Anyone passing `--features int4-pure` to `cargo build -p laiath-api` will get an "unknown feature" error post-flip.
- `laiath-api-int4.exe` is no longer produced. The unified `laiath-api.exe` handles both paths via runtime engine_select.

#### Migration notes

- **For users**: nothing changes if you ship `laiath-api.exe` + the directory next to it (cdylibs + engines.toml + laiath_kernels.dll). Quant autodetect picks the right cdylib without any flag.
- **For users with custom `--engine` flags or env vars**: the autodetect cascade respects an explicit `--engine <name>` override; existing scripts continue to work.
- **For builds shipping a pre-flip CI configuration**: rename your build script's `laiath-api-int4.exe` references to `laiath-api.exe`, drop the `--features int4-pure` rebuild step, and add cdylib builds + engines.toml copy.
- **For the legacy in-process path**: `cargo build -p laiath-api --features legacy-in-process-engine` still works through this transition release. Plan to migrate before the next release; the feature is scheduled for removal.

#### Deferred to follow-up PRs

The engine-dll-flip ships the architectural change; several productization items are deliberately deferred. Each has a per-item doc with background, current state, what-to-do, decisions, and trade-offs. See `docs/pending-tasks/README.md` (relocated from `laiath/docs/pending-tasks/` 2026-05-15 per Framework-v2 PR-1 T-6; INDEX.md inlined into README.md per H-KMA Stage 2). Highlights:

- **Cancel-trigger via TCP `SHUT_WR` detection** — Anthropic SSE half-close cancel; new feature, never supported pre-flip. Approach C (TcpStream::peek watcher + manual hyper loop) is the only mechanism that works under axum 0.7. Deferred to a focused follow-up PR.
- **int4 `prefill_from_pos` port** — int4 cache-resume currently re-prefills from scratch since `forward::int4` lacks `prefill_from_pos`. Architectural follow-up; correctness preserved.
- **Bucket-C oneAPI test harness** — sycl-feature tests need `setvars.bat` sourced; harness wrapper deferred. Setvars itself is broken on the LAIATH dev box; manual PATH workaround documented.
- **C4 driver simplifications** (10-item bundle) — feature_trace default, histograms empty, max_ctx hardcoded 4096, multi-modal text-only, thinking pinned, no driver-side grammar masking, no MTP, partial cache-resume initial-decode-token path, etc.
