---
type: arch_decision
---
# Crypto inventory

Every hash and RNG use in the `laiath` workspace. All approved primitives live in one module, `laiath_model::crypto` (`laiath/crates/laiath-model/src/crypto.rs`), backed by `ring`.

Legacy status: SHA-256 (v2.1.1) is the current fingerprint algorithm, `crypto::FINGERPRINT_ALG`. Switch procedure (see the `crypto.rs` module doc): change `FINGERPRINT_ALG` and `FINGERPRINT_LEN` (for example to SHA-384), then regenerate the blessed template literals in `arches.rs` with `print_gguf_embedded_template_hash` and the seed vectors in `decisions/think.rs`. `sha256*` helpers stay fixed SHA-256 for external contracts and never follow `FINGERPRINT_ALG`.

| Use | Algorithm | Purpose | Security-relevant | Site (file:symbol) |
|---|---|---|---|---|
| Cache session handle | OS CSPRNG, 64 bits (`random_u64`) | bearer handle, collision-checked, 0 reserved | yes | `laiath-engine/src/cache_session.rs:open_session_in` |
| `resp_` response id | OS CSPRNG, 128 bits (`random_hex(16)`) | bearer key of a stored response | yes | `laiath-api/src/protocol/responses/handler.rs:new_resp_id` |
| Decision `state_digest` check | SHA-256 (`sha256_hex`, fixed) | external contract: client-supplied digest of input | yes | `laiath-api/src/decisions/handler.rs` (`state_digest` check) |
| Decisions cache key | fingerprint (SHA-256), length-prefixed | in-memory cache key over GGUF content, config, mode | yes | `laiath-api/src/decisions/cache.rs:digest`, `file_digest` |
| AutoThink seed | fingerprint (SHA-256), first 4 bytes | reproducible sampling seed | no | `laiath-api/src/decisions/think.rs:seed_of` |
| Chat-template hash and reuse fingerprint | fingerprint (SHA-256) | pinned/blessed template check, tokenize reuse | yes | `laiath-model/src/tokenizer.rs` (`template_fingerprint_256`, `compute_reuse_fp`), `arches.rs:blessed_template_hashes` |
| GGUF guard template hash | `sha256_hex` (fixed) | compare against `template_sha256` in `tools/tok-conformance/models.json` | yes | `laiath-model/tests/gguf_guard.rs` |
| Grammar cache key | fingerprint, first 16 bytes (u128) | compiled-grammar LRU key | yes | `laiath-grammar/src/cache.rs:schema_hash`, `keyed_schema_hash` |
| Image content hash | fingerprint, first 16 bytes (u128) | radix key and ViT output cache key | yes | `laiath-engine/src/state.rs:hash_image_bytes`, `laiath-engine-base/src/model/vit_output_cache.rs` |
| Conversation token-cache key | fingerprint, 128 bits | `conv_token_cache` key | yes | `laiath-engine/src/state.rs:hash_messages_prefix` |
| GPU test golden digests | SHA-256 (`sha256_hex`, fixed) | determinism digests compared against a file recorded at dd7366f34 | no | `laiath-engine-base/tests/prefill_multi_trim_gpu.rs:sha_hex`, `sha_f32` |
| Radix prefix hint | `DefaultHasher` | lookup hint; callers compare the full token slice, so a collision is a miss | no | `laiath-cache/src/radix.rs:hint_prefix_key` |
| dflash / mtp signatures | `DefaultHasher` | pointer/shape signatures, no client data | no | `dflash.rs`, `mtp_qwen.rs` signature hashes |
| Spill-file integrity | crc32 / FNV | integrity check of the engine's own spill files | no | `laiath-engine-base/src/disk_backing.rs` |
| Message, tool-call, request labels | `Uuid::new_v4` | labels (msg/chatcmpl/cmpl/toolu/call/rs/fc ids, `req_id`), not keys | no | `laiath-api/src/protocol/**`, `openai/handler.rs` |
| TLS (dev-only edge) | `native-tls` / `openssl-sys` | only via `laiath-api` dev-dependency `reqwest` default features on `--target all` Linux test builds; nothing shipped links OpenSSL (shipped TLS is rustls with ring) | no | `laiath-api/Cargo.toml` dev-dependencies |

## Open question and measurements

- SHA-256 is accepted for cache keys and fingerprints; a later switch re-opens `FINGERPRINT_ALG` (switch procedure above). Decision record and hash measurements: `embargo/docs/architecture/crypto-inventory.md` (internal only).

## Scan results added after the crypto review (secrets, transport, other RNG/hash uses)

Read-only scan of `laiath/crates/**/src` and the Cargo files; each item is a fact from the scan, not a compliance verdict.

- **Secrets and keys:** no hard-coded secret, key, IV or nonce and no credential read from the environment in shipped code (the only `secret` hit is a unit-test fixture at `laiath-api/src/decisions/preflight.rs:417-419`). No key storage or persistence code. Not checked: whether `--http-trace-file` writes client request headers to disk.
- **API authentication:** none. The router (`laiath-api/src/server.rs:353-394`) has no auth layer; handlers state the posture "localhost-trust-only" (`handlers/sysman.rs:7-8`). Mutation routes include `/shutdown` and `/v1/admin/*`. Default bind is `127.0.0.1:8080` (`bin/laiath-api.rs:55-59`), overridable with `--host`.
- **Transport:** the listener is plain HTTP (`server.rs:629-632`), no TLS option. CORS default `*` applies only to read-only GET/HEAD/OPTIONS routes. Outbound `image_url` fetch uses reqwest 0.12 with rustls and ring (`laiath-api/Cargo.toml:122`), redirects off, 5 s timeout, 10 MiB cap; the SSRF guard is skipped when `HTTP(S)_PROXY` is set (`image_fetch.rs:31-54`).
- **Dependency tree (`cargo tree -i`):** `openssl`, `native-tls` and `openssl-sys` have no normal-edge dependents (`-e normal` prints nothing); they appear only through the dev-dependency `reqwest` of `laiath-api`.
- **Non-cryptographic RNG and hashes, not security uses:** sampling uses xorshift64 seeded from `SystemTime` (`laiath-sampling/src/lib.rs:218-237`); FNV-1a 64 names spill files and the ModelTag digest (`laiath-engine-base/src/model/disk_backing.rs:103-152,399-409`); FNV-1a in `spec_decode/dflash2.rs:126` and in the env-gated `radix_tail_diag` (`session_cache.rs:894-1043`). Test and bench PRNGs: `expert_tiers.rs:872`, `oscar.rs:323`, `moe_ssd_bench.rs:59`, `real_expert_ssd_bench.rs:64`, `oscar_validate.rs:124`.
- **Scope decisions (2026-11-23):** sampling xorshift, FNV and CRC32 spill-file names and checks, the unauthenticated loopback HTTP server and Python dev tools are not changed by the crypto review: they are non-security uses or outside this item. Still needs investigation: whether `laiath-grammar` keeps llguidance default features (`ahash`, HashMap hashing only).
- **Resolved after the scan:** `--http-trace-file` (`laiath-api/src/server.rs:156-266`) writes the launch argv, `LAIATH_*` env vars, and per request the method, URI, content-type and body line; it does not write request headers, so a client `Authorization` header is not captured (request bodies and URIs are, which can hold prompts). `rand 0.10.2` is not in the dependency tree of any workspace member (`cargo tree -i rand@0.10.2` matches nothing; the `Cargo.lock` entry is unused for this build); `rand 0.9.5` comes only through `image` -> `ravif` -> `rav1e` (AVIF encoder) and is not used for any security decision in LAIATH code.
- **Added after rebase on main (2026-12-11):** the Qwen4-35B-A3B pinned fingerprint (`QWEN4_35B_A3B_TEMPLATE_FINGERPRINT`), the Inkling-2-Mini embedded-template entry (`INKLING2_BLESSED`, SHA-256 of the served template minus its 79-byte generation tail, rebuilt because no GGUF copy exists), the minicpm5, bonsai and Qwen4 rows of `models.json`, and `FN_GOLDEN` in `tokenizer.rs` are SHA-256. Dropped, no source file: the two HF Gemma4 `chat_template.jinja` entries.
