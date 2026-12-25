---
feature_id: session-management-api
feature_name: Session Management API (cache-session admin verbs)
status: IN_PROGRESS
last_reviewed: 2026-10-26
lifecycle: CANONICAL
authority_policy: GOLDEN_REF
harness_env_candidate: false
type: feature_spec
---

# Feature: Session Management API (cache-session admin verbs)

Symbols and file names are cited without line numbers. Paths are under `laiath/crates/`.
This doc replaces an earlier spec that described `POST /v1/sessions`, `GET/DELETE /v1/sessions/{id}`,
`/extend`, `/transfer` and a USM<->SSD `TieredCacheManager`. None of those exist: `git grep "/v1/sessions"`
and `git grep TieredCacheManager` under `laiath/crates` find no live code. What exists is a
**cache session**: a server-issued handle that groups radix-tree prefix paths so a client can raise their
eviction priority, pin them with a TTL, demote their KV to a lower tier, and release them.
Design rationale: `docs/architecture/session-aware-cache-lifecycle.md` (exists); pin modes:
`docs/architecture/adr-pin-device-only.md`; host tier: `docs/architecture/adr-host-kv-tier.md`.

## 1. Summary

- Status IN_PROGRESS (partial): the five admin verbs, the registry and the request-side attach are implemented; there is no chat-session object, no conversation state, no KV slot owned by a session, no extend/transfer/GET verb, no per-session metrics. Multi-turn KV reuse itself is the radix prefix cache, which works with or without a cache session.
- A cache session is `u64` handle -> list of token paths (`Vec<Vec<u32>>`) in the process-global registry (`laiath-engine/src/cache_session.rs`). It never holds block/slot ids (D9 layering rule, tested by `d9_layering_gate` tests).
- Five HTTP verbs under `/v1/admin/cache/*` (`laiath-api/src/server.rs`), all dispatched through the single ABI function `engine_cache_control` (`laiath-engine/src/lib.rs`) to `cache_control_dispatch` (`cache_session_verbs.rs`).
- A request joins a session by carrying the extras key `engine.cache_session` = decimal handle. When that request finishes and inserts its prefix into the radix tree, the path is attached to the session and holds a session ref on the radix entry.
- Handles are 64 random bits from the OS CSPRNG (`laiath_model::crypto::random_u64`, ring `SystemRandom`); 0 is reserved and each draw is collision-checked against the live registry (`open_session_in` in `cache_session.rs`); possession of a handle is the only authorization, and the endpoints are localhost-trust-only like the other `/v1/admin/*` routes (`handlers/cache_session.rs`). Admin routes are mounted only when the server runs with `--enable-admin` (off by default; they change process, telemetry or cache state and the server has no authentication); requests carrying an `Origin` header are refused on admin routes.

## 2. Scope

| Item | State | Where |
|---|---|---|
| open / set_priority / pin / demote / release verbs | implemented | `handlers/cache_session.rs`, `cache_session_verbs.rs` |
| Session registry (open, close, touch, snapshot, record_path, raise priority, mark-then-drain) | implemented | `cache_session.rs` |
| Request-side `engine.cache_session` touch and path attach | implemented (radix on, non-bypass paths only) | `state.rs`, `attach_finalized_prefix` `state.rs` |
| Pin modes `fast_hierarchy` (default) / `device_only` | implemented | `handlers/cache_session.rs`, `cache_session_verbs.rs` |
| Background demote worker | implemented | `cache_session_verbs.rs` |
| `POST/GET/DELETE /v1/sessions*`, `/extend`, `/transfer` | NOT IMPLEMENTED | no route in `server.rs` |
| TTL reaper task, `laiath_session_*` metrics, session log markers | NOT IMPLEMENTED | `git grep`-equivalent over `laiath/crates/**/*.rs` for `laiath_session_`, `session-created`, `laiath_tier2`, `"/v1/sessions` finds nothing |
| `TieredCacheManager`, `laiath_tier2_*` / `tier3_*` metrics | NOT IMPLEMENTED (removed) | no live code |

## 3. Mechanism

### 3.1 HTTP -> ABI

`handlers/cache_session.rs` builds an `RCacheControlVariant` and calls `engine_cache_control` on `state.engine_root` (503 `engine not loaded` if absent). Request bodies:

| Route | Body | Variant |
|---|---|---|
| `POST /v1/admin/cache/open_session` | `{priority: u32 = 0, pin_ttl_ms?: u64}` | `OpenCacheSession_NE` |
| `POST /v1/admin/cache/set_priority` | `{handle: "<u64 decimal>", priority: u32}` | `SetSessionPriority_NE` |
| `POST /v1/admin/cache/pin` | `{handle, ttl_ms?: u64, pin_mode?: "device_only"\|"fast_hierarchy"}`; any other `pin_mode` value is treated as `fast_hierarchy` | `PinSession_NE` |
| `POST /v1/admin/cache/demote` | `{handle}` | `DemoteSession_NE` |
| `POST /v1/admin/cache/release` | `{handle}` | `ReleaseSession_NE` |

A handle that does not parse as a positive `u64` (including `0`) returns 400 `handle must be a decimal-string u64`. The response body is the engine's JSON payload plus `handle` (decimal string) and `schema_version` (`CACHE_CONTROL_SCHEMA_VERSION = 1`, `laiath-engine/src/lib.rs`). `engine_cache_control` takes a blocking `coord.lock()`, clones the `RadixTree` Arc and reads pool bytes, drops the guard, then runs the verb (`lib.rs`); before `engine_init` it returns a "not ready" outcome (`lib.rs`). Without the `sycl` feature it always returns not-ready (`lib.rs`).

### 3.2 Outcome -> HTTP status (`handlers/cache_session.rs`)

| `payload.outcome` | HTTP |
|---|---|
| `opened`, `ok`, `pinned`, `removed`, `marked_pending_cleanup`, `closed_no_radix`, anything unrecognized | 200 |
| `not_found` | 404 |
| `over_budget`, `missing_ttl` | 409 |
| `no_radix`, `registry_saturated` | 503 |
| `unknown_verb` | 500 |

Unparseable engine payload or ABI `RErr` -> 500.

### 3.3 Registry (`cache_session.rs`)

- `open_session(priority, pin_ttl, now)`: sweeps expired entries, evicts a registry entry if at `MAX_CACHE_SESSIONS = 4096` (LRU by `last_touch`; only path-less entries are droppable; if every entry holds paths all are marked `pending_cleanup` and open returns `None` -> `registry_saturated`), then inserts. Expiry = `now + (pin_ttl or DEFAULT_SESSION_TTL = 24 h)`.
- Expiry is lazy: every public registry call first runs `sweep_expired`; there is no timer or thread. An expired entry with paths is marked `pending_cleanup`, not removed.
- `touch_session`: refreshes `last_touch` and slides `expires_at` forward (never backward) by `pin_ttl` or 24 h; returns `false` for unknown or `pending_cleanup` handles.
- `close_session` -> `drop_or_mark`: remove if path-less, else mark `pending_cleanup`.
- `pending_cleanup` TAKES the token paths (`mem::take`), so each path is drained at most once; `finalize_cleanup` removes a marked entry.
- `record_path` appends a path if not already present; `raise_session_priority` is max-only, there is no lowering verb.

### 3.4 Verbs (`cache_session_verbs.rs`)

- `open`: `drain_pending_cleanup` (if a tree exists), `cache_session::open_session`, start the demote worker. Works without a radix tree (registry is radix-independent).
- `set_priority`: needs a tree (else `no_radix`). `raise_session_priority`, then `raise_path_priority` per path with priority clamped to `PrefixMeta::PRIO_HIGH`. Response `reasserted` = number of paths that resolved to a live radix entry. Refcount-neutral.
- `pin`: needs a tree. Effective TTL = request `ttl_ms` or the session's stored `pin_ttl`; neither -> `missing_ttl`. Pins every path in the session snapshot via `rt.pin_with_ttl_mode`; counts `pinned`/`refreshed`/`skipped` (path not found or not resident); on the first `OverBudget` it unpins the paths this call newly pinned (pre-existing pins stay) and returns `over_budget` with `requested`/`pinned`/`budget`. Budgets: combined pin budget (shared with p=3 placement-hint pins) = `LAIATH_PIN_BUDGET_PCT` (default 30) % x (GPU KV pool bytes + GPU GDN snapshot pool bytes + host KV store bytes), SSD excluded, configured once before the first pin (`cache_session_verbs::ensure_pin_budget` / `pin_budget_base_bytes`); device-only budget = `LAIATH_DEVICE_PIN_BUDGET_BYTES` (CLI `--device-pin-budget-bytes`, default 0 = every device-only pin refused with `over_budget`), set once (CLI `laiath-api.rs:device_pin_budget_bytes`, forwarding at `laiath-api.rs:device_pin_budget_bytes`).
- `demote`: needs a tree. Per path `demote_path_kv_to_host` (host tier first, falls through to the disk spill when no host hook is installed or the host store declines). Response: `demoted`, `pinned_refused`, `declined`, `no_offload`. It does not release refs and does not check whether another session shares the path (documented caveat, : a latency effect, not a correctness one).
- `release`: `close_session` then `drain_pending_cleanup`. Per path: `release_session_ref`; only if it was the last ref (`ReleasedLast`) the path is unpinned and demoted (queued to the background worker when ready, queue cap `DEMOTE_QUEUE_CAP = 1024`, overflow demotes inline); shared paths (`Released`) are only unreferenced; `NoRefHeld` / `NotFound` touch nothing. Without a radix tree it only frees registry bookkeeping and answers `closed_no_radix`. Response carries a `drain` object (counts plus process-cumulative `background_demote_demoted_total` / `_refused_total`).
- Every verb except `open` runs `drain_pending_cleanup` first, so marked sessions are cleaned up on the next verb or attach.

### 3.5 Request side (`state.rs`)

- Where the key comes from: `engine.cache_session` is an ordinary client `extras` key. `laiath-api` forwards client extras verbatim and only strips the four plan keys in `PLAN_EXTRAS_KEYS` (`protocol/openai/execution_plan.rs`); it never injects this key itself (guard test `laiath-api/tests/d8_dead_abi_session_id_guard.rs`). The engine reads it with `extras_get_string(&request.extras, "engine.cache_session")` and `parse_handle` (`state.rs` in `handle_open` in `run_mtp_speculative_qwen` in `run_mtp_speculative_gemma4`); malformed or absent -> no session.
- On open, a valid handle is touched (`touch_session`, slides expiry) (`state.rs`).
- On terminal radix insert, `attach_finalized_prefix(rt, handle, path, site)` (`state.rs`) calls `attach_path` (`cache_session_verbs.rs`): drain, read session priority (clamped to `PRIO_HIGH`), `acquire_session_ref(path, priority)` (needs an existing radix entry whose `token_len == path.len()`; else `NoEntry`), then `record_path`; a duplicate or vanished session rolls the ref back. It never affects request success; outcome is only a debug log `event=cache_session_attach`. Call sites: AR `finalize` (`state.rs`), Qwen MTP bypass, Gemma 4 MTP bypass.
- No attach at the mid-flight prompt-only publish (`state.rs`), and none on engines that force radix off (DSpark, DFlash2 with radix inactive; `state.rs`). A request with `engine.disable_radix` inserts nothing, so nothing attaches.

## 4. Eligibility and fallback

| Condition | Result |
|---|---|
| Radix tree absent (Flat backend / radix off) | `open` and `release` work (registry only); `set_priority`, `pin`, `demote` answer `no_radix` -> 503 |
| Unknown / expired / draining handle | `not_found` -> 404 (`open` is the only verb that never returns it) |
| Registry full of path-holding sessions | `open` -> `registry_saturated` -> 503 |
| Pin without TTL on a session opened without `pin_ttl_ms` | `missing_ttl` -> 409 |
| Pin over combined or device-only budget | `over_budget` -> 409; this call's new pins rolled back |
| `engine_init` not complete / non-sycl build | payload `{"verb":"unknown","outcome":"not_ready"}` (`lib.rs`); `not_ready` is not in `status_for_outcome`, so it maps to 200 via the `_` arm, with `handle` `"0"` |

## 5. Interactions

- Radix prefix cache (`laiath-cache/src/radix.rs`): sessions are metadata over radix paths: priority via `raise_path_priority`, `session_ref` counts, pins via `pin_with_ttl_mode`/`unpin`, demote via `demote_path_kv_to_host`/`demote_path_kv_to_disk`. `laiath-cache` knows nothing about sessions.
- Pins expire lazily in the radix tree (`expire_pins`) and sessions expire lazily in the registry; neither has a timer.
- Concurrency with decode: verbs take `coord` only to clone the tree Arc and read pool size, then act on the tree without `coord`; `attach_finalized_prefix` must not be called with `coord` held (`state.rs`).
- Multiple sessions can attach the same path; release then only unreferences it (`shared_retained`).

## 6. Config

| Knob | Where | Default |
|---|---|---|
| `engine.cache_session` request extra | `state.rs` | absent = no session |
| `--device-pin-budget-bytes` / `LAIATH_DEVICE_PIN_BUDGET_BYTES` | `laiath-api.rs:device_pin_budget_bytes`, `cache_session_verbs.rs` | 0 (device-only pins refused); explicit env wins |
| Combined pin budget | `LAIATH_PIN_BUDGET_PCT` (`cache_session_verbs::ensure_pin_budget`) | default 30, configurable; base = GPU KV pool + GPU GDN snapshot pool + host KV store bytes (SSD excluded) |
| `MAX_CACHE_SESSIONS` 4096, `DEFAULT_SESSION_TTL` 24 h, `DEMOTE_QUEUE_CAP` 1024 | constants | not configurable |

## 7. Observability

No Prometheus metrics and no `/v1/stats` fields for sessions (UNVERIFIED: checked `laiath-api/src` for `cache_session`, only the handler and route table match). Signals are the verb response bodies (counts above) and `tracing` events: `cache_session_attach` (debug), `cache_session_drain` (debug), `cache_session_drain_ref_leak_signal` (warn; also emitted with `source="background_worker"`), `cache_session_demote_queue_drained` (debug), `cache_session_demote_worker_panicked` (error), `cache_session_demote_worker_spawn_failed` (warn), `cache_session_expiry_overflow` (warn) (`cache_session_verbs.rs`, `cache_session.rs`).

## 8. Limits

- A session is not a conversation: no message history, no KV slot, no ownership transfer, no explicit session-level eviction of KV beyond demote/release.
- The handle is `engine.cache_session` extras only; a client can set any string there, so safety rests on handles being unguessable (D8), not on API-side validation.
- `demote` on a path shared with another live session demotes it for both (latency effect).
- Single radix tree assumption in the demote worker (`cache_session_verbs.rs`).
- Handle entropy comes from the OS CSPRNG; if the CSPRNG fails or 8 draws are rejected, `open_session_in` returns `None` (no weaker fallback). For `open_cache_session`, an RNG failure or 8 rejected draws makes it answer outcome `registry_saturated` with handle 0 (the existing saturation path), and the server logs `cache session handle: OS RNG failed` / `no acceptable draw` at error level.

## 9. Tests

- `laiath-api/src/handlers/cache_session.rs` (unit: status mapping, handle parse).
- `laiath-api/tests/cache_session_admin_endpoints_test.rs`, `laiath-api/tests/d8_dead_abi_session_id_guard.rs`.
- `laiath-engine-abi/tests/cache_control_v022.rs`.
- `laiath-engine/src/cache_session.rs` and `cache_session_verbs.rs` `#[cfg(test)]` modules (registry, verbs, dispatch).
- `laiath-cache/tests/radix_pin_device_only_test.rs`, `radix_pin_device_only_real_pressure_test.rs`, `radix_demote_path_test.rs`, `radix_tree_test.rs`, `d9_layering_gate_test.rs`.
- A live scenario driver (not a cargo test) exists in the harness test fixtures.
