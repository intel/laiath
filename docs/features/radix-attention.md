---
feature_id: radix-attention
feature_name: Radix Attention (Prefix-Tree KV Cache Reuse)
status: DONE
last_reviewed: 2026-10-26
type: feature_spec
lifecycle: CANONICAL
authority_policy: GOLDEN_REF
harness_env_candidate: true
---

# Feature: Radix Attention (prefix-tree KV + GDN-state reuse)

Symbols and file names are cited without line numbers. Paths are under `laiath/crates/`.
`radix.rs` = `laiath-cache/src/radix.rs`; `state.rs` = `laiath-engine/src/state.rs`;
`session_cache.rs` = `laiath-engine-base/src/model/session_cache.rs`;
`metrics.rs` = `laiath-api/src/handlers/metrics.rs`.

## 1. Summary

- Status: IMPLEMENTED and always on. One `RadixTree` is created at engine init together with the paged-KV backend (`laiath-engine-base/src/lib.rs`); no server flag turns it off. It is bypassed per request or on DFlash2/DSpark servers (section 4).
- It is a token-keyed radix tree (child map keyed by the first token of each edge, `radix.rs`). A node may hold a `PrefixEntry`: per-FA-layer `BlockId`s into the shared paged KV pool, plus a sparse ladder of GDN recurrent-state snapshots `(pos, GdnSlotId)` (`radix.rs`). It stores pool ids, never KV bytes.
- Admission (`handle_open`) looks up the prompt, locks the matched path, and picks a replay point `snap_pos`. A hit shares the entry's KV blocks (refcount `inc_ref`), forks the GDN snapshot at `snap_pos`, and prefills only `prompt[snap_pos..]` (`from_radix_hit`, `session_cache.rs`).
- Reuse is bounded by the largest GDN snapshot position `<= matched_len`, not by the KV match. A hybrid (GDN) model with no usable snapshot cold-prefills the whole prompt even when KV matched (section 3.3).
- Entries are published at request finalize (prompt truncated at the canonical-history boundary), once at prefill end for requests that had an admission match, and optionally per chunk (`--radix-midflight-share`). Eviction is reactive: it runs only when the KV block pool or the GDN slot pool fails an allocation.
- Observability: `/v1/stats` `radix_cache` block, three Prometheus counters, per-request feature-trace fields, tracing events (section 8).

## 2. Scope

| Aspect | Where | Notes |
|---|---|---|
| Tree, entries, lock/ref counts, split, insert, eviction, pins | `radix.rs` (single 11k-line file) | `laiath-cache` crate; no engine types |
| Admission lookup, replay-point selection, publish, finalize insert | `state.rs` (`handle_open`, finalize, mid-prefill publish) | driver thread only |
| KV install + GDN fork on hit | `from_radix_hit` (`session_cache.rs`) | |
| GDN snapshot capture / ladder trim | `capture_snapshot_at_chunk_end` (`session_cache.rs`) | |
| Stats surface | `engine_radix_snapshot` (`laiath-engine/src/lib.rs`) -> `metrics.rs` | |
| Spill / restore of entries to host RAM or NVMe | `radix.rs` (`Tier`, `demote_*`, `restore_*`) | out of scope here; see `docs/features/radix-nvme-offload.md`, `docs/features/hierarchical-kv.md` |
| Session pin / priority verbs | `laiath-engine/src/cache_session_verbs.rs`, `/v1/admin/cache/*` | see `docs/architecture/session-aware-cache-lifecycle.md`, `docs/features/session-management-api.md`; mounted only with `--enable-admin` |
| Gemma 4 SWA window handling | `state.rs` `gemma4_swa_reuse_eligible` | see `docs/features/swa-ring-radix-interaction.md` |

## 3. Mechanism

### 3.1 Tree and entries

- `RadixNode { tokens (edge), entry: Option<Arc<PrefixEntry>>, children, lock_ref, last_access, hit_count, in_mamba_lru, node_uid, .. }` (`radix.rs`). Locks are `std::sync::RwLock` per node; there is no parking_lot and no global tree lock.
- `PrefixEntry` (`radix.rs`): `token_len`, `block_refs[fa_layer][block]` (all layers carry the same id sequence), `gdn_slot_ids` (resident snapshots), `gdn_disk_ids` / `gdn_host_ids` / `kv_disk_id` / `kv_host_id` (offload tiers), `page_size` (64 on the engine pool, `lib.rs`), `mtp_filled`, and `meta` (`ref_count`, `pinned`, `priority`, `session_ref`, `tier`, byte sizes).
- A node without an entry is a routing tombstone. `split_node` (`radix.rs`) turns a partially matched edge into a tombstone mid-node plus the original node as its suffix child. The original entry stays with the suffix; GDN state is not truncatable, so the mid-node never gets an entry, and no `lock_ref` is copied onto it (see the comment at `radix.rs`).
- `insert` (`radix.rs`): walks edges, splits on partial match, creates a leaf when no child matches, and on an exact-path hit swaps the new entry in under one write lock. The old entry's pool refs are released after the swap; if matchers still hold it (`ref_count > 0`) it is flagged `orphaned` and the last `unlock` releases it (`radix.rs`).

### 3.2 Lookup: `match_prefix_and_lock` (`radix.rs`)

1. Walk from the root by first token. Full-edge match: descend, remember the deepest node that has an entry (`best_entry`, `best_matched_len`). Partial-edge match: if that node has an entry it becomes `best_entry` with `matched_len + shared_prefix`; if it is a tombstone, the walk stops there.
2. Donor borrow: if the walk ended on a tombstone, or the best entry has a GDN ladder but no snapshot at or below `best_matched_len`, search the on-path ancestors' other subtrees for an entry that has a snapshot at or below that ancestor's depth and use it instead (`radix.rs`). No token comparison is needed because any descendant of an on-path ancestor shares its prefix by construction.
3. Lock: `lock_ref += 1` on every node of the returned path and `entry.meta.ref_count += 1` (`radix.rs`). The caller releases with `unlock(&result)` (path-based, `radix.rs`). `unlock_path` re-walks tokens and is wrong for donor-borrow results (`radix.rs`; no current callers).
4. `MatchResult.matched_len` is the token-level match; `aligned_matched_len = floor(min(matched_len, entry.token_len) / page_size) * page_size`; `matched_blocks` are the first `aligned_matched_len / page_size` blocks of each layer (`radix.rs`). `page_size == 0` entries (token-only) skip alignment.
5. `match_prefix_and_lock` never classifies hit/miss for the metrics (section 8). It is called more than once per request (3.6, `restore_kv_on_hit_and_rematch`).

### 3.3 Replay-point selection (`handle_open`, `state.rs`)

After the lookup (plus `restore_kv_on_hit_and_rematch` for NVMe/host-resident entries, `state.rs`):

- GDN models (any layer is `LayerType::Gdn`): candidates are the entry's resident and on-disk snapshot positions, minus positions strictly inside a pending image's synthetic-id segment (`state.rs`). `pick_replay_snap_pos` (`state.rs`) returns the largest `p` with `p > 0`, `p <= matched_len`, `p < prompt_len`, `prompt_len - p != 1`, and the Gemma 4 SWA eligibility predicate. The `!= 1` rule exists because a 1-token replay window takes the fused decode conv1d kernel, which is not bit-exact with cold prefill (comment at `state.rs`).
- GDN-free models (e.g. Gemma 4: no Gdn layer, `entry.gdn_slot_ids` empty): `derive_fa_snap_pos` (`state.rs`) uses multiples of `prefill_chunk_size` (rounded to a page multiple) up to `aligned_matched_len`, under the same guards. A prompt shorter than one chunk never reuses.
- Identical full prompt (`matched_len >= prompt_len`): no snapshot is used unless the request sets extra `engine.radix_fullprompt_hit` (`state.rs`). Without the flag the match is unlocked and dropped (`radix_full_match_cold`, `state.rs`), so the request cold-prefills and does not insert at finalize.
- If an entry matched but `snap_pos` is `None`, the lock is released immediately so the cold prefill can evict that chain (`release_radix_lock_for_cold_fallback`, `state.rs`); finalize then skips its second unlock via `radix_match_unlocked_early`.
- DFlash2 slot: `matched` is capped so the boundary stays out of the draft's sliding window (`dflash2_snap_pos_matched_cap`, `state.rs`).

### 3.4 Hit execution (`run_prefill_chunk` -> `from_radix_hit`)

`from_radix_hit` (`session_cache.rs`): builds a paged cache; installs the first `reuse_len / page_size` block ids of the entry into the session block table with one `pool.inc_ref` per unique id; if `reuse_len % page_size > 0`, allocates one new block per FA layer and copies the partial tail (COW; `alloc_n_with_evict`, so pool pressure may evict); forks the GDN slot at `snap_pos` into a live slot (or adopts it directly when `own_live_slot`, used for an un-recorded disk restore at `max_concurrent=1`). `reuse_len = max(reuse_matched_len, snap_pos)`. The suffix `prompt[snap_pos..]` is then replayed in `prefill_chunk_size` slices; FA writes over `[snap_pos, reuse_len)` overwrite the shared blocks with identical values. On a setup error the lock is released, `radix_snap_pos` is reset, and the retry cold-prefills (`radix_setup_try!` in `state.rs`).

### 3.5 Publishing entries

| Site | When | Notes |
|---|---|---|
| Finalize (`state.rs`) | request finished, not cancelled, `completion_tokens > 0`, DropKV allows publish | Unlocks the admission match first. Inserts `radix_insert_tokens ++ generated`, truncated to `radix_persist_len` (the prompt without the generation-prompt scaffold, SGLang #22373 analogue; computed at `state.rs`). KV: `inc_ref` the block ids. GDN: drains `pending_snapshots` (those `> final_pos` are released), adds a final-state snapshot unless the pool has fewer than 6 free slots (`state.rs`), and inherits the matched entry's rungs with `p < final_pos`, `p <= matched_len`, `p <= persist_boundary` (`state.rs`). Writes `mtp_filled: false` (`state.rs`) |
| Prefill-end publish (`try_publish_mid_prefill_radix_entry`, `state.rs`) | default: once, when prefill completes and the request had an admission match | Skipped for sessions with an SWA rank or active offload (`default_excluded`). A GDN-depleted admission match (`matched_entry_gdn_depleted`) or a failed warm-replay setup (`radix_match_gdn_depleted`) still publishes at prefill end, from the request's own KV and snapshots; the flag blocks only the mid-flight publish and the per-chunk skip. A cold fallback on a healthy entry with no rung at or below the match (for example a short shared head or a thinned ladder) publishes |
| Mid-flight publish | only with `--radix-midflight-share` / `LAIATH_RADIX_MIDFLIGHT_SHARE=1` (`state.rs`) | After every prefill chunk, unless an early unlock fired; lets a concurrent sibling fork an in-progress prefix. Each call pins a permanent node, hence off by default (`state.rs`) |
| Qwen MTP bypass (`state.rs`, `mtp_filled: true` at 8713), Gemma 4 MTP bypass (`state.rs`, `mtp_filled: false`) | single-user speculative paths | Own match/insert on the same tree |

GDN snapshot capture (`capture_snapshot_at_chunk_end`, `session_cache.rs`): one snapshot per prefill chunk end into `pending_snapshots`, unconditionally (the `interval` argument is ignored on the prefill path, `session_cache.rs`). The retained count is `min(pool_slots - 2, LAIATH_GDN_BOUNDARY_CAP (unset: min(4, cache region / max_concurrent), at least 1; an explicit value wins; N=1 keeps 4, 4 sessions at --max-concurrent 4 with 16 slots get 2), cache_capacity)` (`session_cache.rs`). Over the cap one is evicted per policy: `geometric` (default; four buckets by distance from the tip, evict the smallest position in the deepest colliding bucket) or `recent` (evict the lowest position) (`session_cache.rs`). Policy source: `LAIATH_GDN_SNAPSHOT_POLICY` (`snapshot_policy()`, `session_cache.rs`: `recent`, anything else `geometric`), overridable per request through extras (`request_gdn_policy`, `state.rs`). The `UniformPrefix` variant exists in the enum and trace codes but `snapshot_policy()` never returns it. Retention design: `docs/features/gdn-snapshot-retention-policy.md` (not re-verified here).

### 3.6 Concurrent shared-prefix coordination

- On a cold or shallow admission match (`aligned_matched_len < prompt_len / 2`), the slot calls `reserve_for_insert` (`radix.rs`), registering its prompt as a pending key with a monotonic seq (`state.rs`).
- Before dispatching prefill actions the driver defers a slot whose smaller-seq peer shares at least `prompt_len / 2` tokens (`peer_pending_lcp`, `radix.rs`; `state.rs`), and re-runs one `match_prefix_and_lock` for runnable slots that had no entry (`state.rs`). The reservation completes after insert or on drop (`radix.rs`).

## 4. Eligibility and fallback (who bypasses the tree)

| Condition | Effect | Site |
|---|---|---|
| per-request extra `engine.disable_radix` | no match, no insert; `radix_disabled` event logged | `state.rs` |
| env `LAIATH_FORCE_DISABLE_RADIX` set to any value (checked with `is_ok()`, so `0` also disables) | same | `state.rs` |
| DFlash2 draft configured | enabled by default for a Qwen3.8-27B target at any `--max-concurrent` when it fits device memory (else off; see the fit gate in dflash-speculative-decoding.md) and a Qwen4Moe target with a radix route, otherwise disabled unless `LAIATH_DFLASH2_RADIX=1`; `=0` disables; requires that the slot acquired a scheduler draft slot | `state.rs`; `laiath-engine-base/src/lib.rs` |
| DSpark configured | disabled; engine skips allocating the shared pools | `state.rs`; `laiath-engine-base/src/lib.rs` |
| DropKV evicting request | never publishes at finalize | `state.rs` |
| Identical full prompt, no `engine.radix_fullprompt_hit` | cold prefill, no insert | `state.rs` |
| Matched entry but no eligible snapshot | cold prefill (lock released early) | `state.rs` |
| Image-bearing request | not disabled; the radix key replaces every image span with synthetic ids derived from the image hash, so a hit reuses KV only for the same images at the same positions | `radix_key_view`, `state.rs` |
| Replay window landing inside an image segment | that snapshot position is not offered | `state.rs` |
| Legacy single-user Qwen MTP bypass | no `req_disable_radix` gate around its match/reuse; only the classification call is gated | `state.rs` |

KV formats: bf16, TurboQuant and OSCAR sessions all go through `from_radix_hit`, which enables TQ/OSCAR on the radix-hit cache (`state.rs`).

## 5. Lifecycle

- Admission: lock path (`lock_ref`, `ref_count`) and keep `MatchResult` on the slot. Finalize or cancel: `unlock`. `is_evictable` requires `lock_ref == 0`, `ref_count == 0`, and no pin (`radix.rs`).
- Eviction is reactive; there is no byte budget (`total_bytes` is a gauge only, `radix.rs`). On `BlockPool` or `GdnStatePool` allocation failure the coordinator calls `evict_one_lru(kind)` / `evict_one_lru_inline` (`radix.rs`).
  - GDN pressure: pops from the independent `mamba_lru` chain (nodes holding `gdn_slot_ids`); a locked, pinned or SLRU-protected node is moved to the tail and skipped; for the victim an internal node has its snapshots stripped, a leaf is demoted or removed (`evict_one_gdn_from_chain`, `radix.rs`). GDN policy is `DefaultSlruPolicy` (`LAIATH_EVICT_PROTECT_THRESHOLD` default 2, `LAIATH_EVICT_MIN_RESIDENCY_TICKS` default 0, `radix.rs`).
  - KV pressure: `pick_lru_path` (`radix.rs`) scans evictable nodes and picks by `RawLruPolicy` (score = age); a candidate with session priority HIGH and token length `>= 1024` is a last-resort class (`PRIORITY_IMMUNITY_MIN_TOKENS`, a placeholder constant, `radix.rs`). With a spill hook installed the victim is demoted (host, then disk) and stays as a router; otherwise the leaf is deleted and empty tombstone ancestors are reclaimed. Without offload, internal nodes are not KV victims (leaf-only, `radix.rs`).
  - `evictions` counts resource-bearing evictions only, not tombstone reclaim.
- Pins: `pin_with_ttl` takes a mandatory TTL, charges a byte budget (`pin_budget_bytes`, auto-set to a percentage of the pool by `ensure_pin_budget`, `cache_session_verbs.rs`; `OverBudget` while 0) and sets `PIN_GPU_RESIDENT` (soft) or `PIN_DEVICE_ONLY` (hard; separate budget from `--device-pin-budget-bytes` / `LAIATH_DEVICE_PIN_BUDGET_BYTES`, default 0 = refuse). Expiry is lazy (`expire_pins`, called at the top of both eviction entry points and of `pin_with_ttl`). Admin routes: `/v1/admin/cache/{open_session,set_priority,pin,demote,release}` (`server.rs`).

## 6. Interactions

- Continuous batching: shared radix prefixes feed the cascade shared-prefix SDP (`docs/features/continuous-batching.md`); a radix hit is not an eligibility filter for batching.
- MTP: `mtp_filled` entries carry both pools' block refs and eviction releases both (`radix.rs`).
- Tiered offload (host RAM, NVMe): entry `Tier` = `Resident | Backed | OnDisk | Restoring | HostResident`; `Restoring` is reserved and not driven (`radix.rs`). Details belong to the offload docs.
- Anthropic `/v1/messages`: `cache_control` breakpoints are accepted, a `cache_control_ignored` warning is returned, and nothing is pinned. Reuse is always on and reported through `usage.cache_read_input_tokens` (`laiath-api/src/protocol/anthropic/handler.rs`).

## 7. Config

| Surface | Default | Read at |
|---|---|---|
| per-request extras `engine.disable_radix`, `engine.radix_timing`, `engine.radix_fullprompt_hit`, `engine.cache_session`, `engine.evict_policy` | off | `state.rs` |
| `--gdn-snapshot-slots N` -> `LAIATH_GDN_SNAPSHOT_SLOTS` | 16 (12 with NVMe offload); live reserve auto = `max_concurrent + 1` | `laiath-api.rs:gdn_snapshot_slots`; `laiath-engine-base/src/lib.rs` |
| `LAIATH_GDN_BOUNDARY_CAP` | unset: min(4, cache region / max_concurrent), at least 1; an explicit value wins (N=1 keeps 4; 4 sessions at --max-concurrent 4 with 16 slots get 2); the offload profile sets it to the slot count | `session_cache.rs`; `laiath-api.rs:set_default("LAIATH_GDN_BOUNDARY_CAP")` |
| `--gdn-snapshot-policy` -> `LAIATH_GDN_SNAPSHOT_POLICY` | `geometric` | `laiath-api.rs:gdn_snapshot_policy` |
| `--radix-midflight-share` -> `LAIATH_RADIX_MIDFLIGHT_SHARE=1` | off | `laiath-api.rs:radix_midflight_share`; `state.rs` |
| `LAIATH_EVICT_PROTECT_THRESHOLD`, `LAIATH_EVICT_MIN_RESIDENCY_TICKS`, `LAIATH_EVICT_COUPLING` | 2, 0, `Independent` (`BundledLeaf` hits `unimplemented!`) | `radix.rs` |
| `LAIATH_GDN_SPILL_POLICY`, `LAIATH_KV_SPILL_POLICY` | `write_through`; `selective:2` (offload only) | `radix.rs` |
| `LAIATH_FORCE_DISABLE_RADIX`, `LAIATH_DFLASH2_RADIX`, `LAIATH_MTP_RADIX_HIT_DISABLE` (MTP-bypass diagnostic: skip the hit) | unset (`LAIATH_DFLASH2_RADIX` unset resolves on for Qwen3.8-27B at any `--max-concurrent` when it fits device memory (else off; see the fit gate in dflash-speculative-decoding.md) and for Qwen4Moe with a radix route) | `state.rs`; `laiath-engine-base/src/lib.rs`; `state.rs` |
| `LAIATH_RADIX_CACHE_MB` | removed; setting it has no effect (`radix_deprecated_env_noop_test.rs`) | |

## 8. Observability

- `/v1/stats` `radix_cache` (`RadixCacheStats`, `metrics.rs`), sourced only from the engine tree through ABI verb `engine_radix_snapshot`: `prefix_match_hits`, `prefix_match_misses`, `prefix_match_partial`, `hit_rate = hits / (hits + misses)`, `prefix_reuse_rate = (hits + partial) / (hits + partial + misses)`, `tree_nodes`, `tree_memory_bytes` (the tree's `total_bytes` gauge), `kv_memory_saved_bytes`, `evictions`, `lock_ref_violations`, `active_references`, `pinned_nodes`. All-zero when the engine is not loaded. `/v1/stats` also has a `prefill` block (`radix_replay_tokens`, `normal_chunk_tokens`, `token_reuse_rate`) from api-side counters (`metrics.rs`).
- Classification (`record_match_classification`, `radix.rs`): called once per radix-eligible request at admission on the final post-restore result (`state.rs`). Miss = no entry, or an entry with `aligned_matched_len == 0`. Partial = `matched_len < prompt_len`. Hit = otherwise. `kv_memory_saved` adds `entry.kv_bytes * reused_blocks / total_blocks`. A hit is counted even when the request then cold-prefills (identical full prompt without `engine.radix_fullprompt_hit`); use `m2_radix_hit` for actual reuse.
- `tree_nodes`, `active_references` (sum of `lock_ref`) and `pinned_nodes` come from a read-time tree walk (`walk_node_stats`, `radix.rs`); the block is not an atomic snapshot. `lock_ref_violations` is never incremented anywhere in `radix.rs` (always 0; only a test asserts it).
- Prometheus `/v1/metrics`: `laiath_prefix_cache_hits_total`, `laiath_prefix_cache_misses_total`, `laiath_prefix_cache_partial_total` (`metrics.rs`), `laiath_cached_tokens_total` (`metrics.rs`), `prefill_radix_replay_events_total`, `prefill_radix_replay_tokens_total` (`metrics.rs`). There are no `laiath_radix_*` series.
- Per-request feature trace (`RFeatureTrace`, `laiath-engine-abi/src/lib.rs`): `m2_radix_hit` (a `snap_pos` was used), `m2_radix_matched_tokens` (= `snap_pos`), `m2_radix_replayed_tokens` (= `prompt_len - snap_pos`), `m2_radix_kv_matched_tokens`, `m1_hit_tier`, `m1_state_tier`, GDN policy codes.
- Tracing events: `radix_prefix_match_duration` (info, only with `engine.radix_timing`; fields `req_id, duration_us, matched_len, aligned_matched_len, path`; `state.rs`), `radix_reuse_eligible`, `radix_full_match_cold`, `radix_disabled`, `radix_snapshot_captured` / `radix_snapshot_evicted` / `radix_snapshot_inherited`, `radix_prefill_defer` (debug). In `radix.rs`: trace-level `radix_insert`, `radix_split`, `radix_evict_one_lru`, debug `radix_detached_entry_released`, and offload events. Diagnostics: `LAIATH_GDN_TRACE=1`, `LAIATH_OFFLOAD_TIMING`.

## 9. Limits

- GDN reuse granularity is the snapshot ladder (about 4 rungs per entry by default), not the KV match. A prompt that diverges before the first retained rung re-prefills from position 0.
- KV reuse is page-granular (64 tokens); the sub-page tail is recomputed.
- Identical full-prompt re-requests cold-prefill by default (numerical exactness of a 1-token GDN window).
- Prefill-end publish does not run for Gemma 4 SWA sessions or under offload; those rely on the finalize insert.
- UNVERIFIED: per-hit TTFT saving on any model. No committed measurement artifact was checked for this rewrite.
- The Anthropic `cache_control` breakpoint is not honored.
- Stale comment in code: the partial-edge branch of `match_prefix_and_lock` says no lock is taken on the child (`radix.rs`), but the code pushes it onto `path` and so locks it (`radix.rs`).

## 10. Tests (all files verified to exist)

- `laiath-cache/tests/`: `radix_tree_test.rs`, `radix_lock_ref_test.rs`, `radix_eviction_test.rs`, `radix_concurrency_test.rs`, `radix_lock_order_test.rs`, `radix_mamba_lru_test.rs`, `radix_insert_overwrite_*_test.rs`, `radix_pin_ttl_budget_test.rs`, `radix_pin_device_only_test.rs`, `radix_deprecated_env_noop_test.rs`, plus offload/host-tier tests (`radix_offload_hooks_test.rs`, `radix_host_*_test.rs`, `radix_wave*_test.rs`); in-crate `laiath-cache/src/radix_publish_lifecycle_tests.rs` and tests inside `radix.rs`.
- `laiath-engine/tests/radix_reuse_observability.rs` is a scaffold, not a guard: its only test (`radix_reuse_fires_on_shared_prefix_turn_2`) is `#[ignore]` and its body is `panic!("scaffolding only")`; registered as `status="blocked"` (no engine-API fixture yet, so no engine-level radix-reuse test exists); unit tests inside `state.rs` (`snap_pos_guard_tests`, `gdn_policy_tests`, publish-gate tests).
- Named by the previous version of this doc but absent: `radix_integration_test.rs`, `radix_gdn_cow_test.rs`, `radix_ttft_benchmark.rs`.

### Non-aligned radix reuse: COW tail defect and fix

- **Root cause**: `from_radix_hit` (`laiath/crates/laiath-engine-base/src/model/session_cache.rs`) allocated one COW tail block per FA layer, while cold allocation, publish and Drop assume layer-uniform block ids. Result: publish dedup mutated the wrong entry and hit 2 diverged. Fix: one shared COW tail block (commit `567c2a98a`).
- **Adaptive prefill chunk stays unrounded.** Rounding the chunk to the block size was a workaround of the defect and was dropped once the root cause was fixed.
- **Reachability (corrected)**: the adaptive prefill clamp is OFF by default (`laiath-engine-base` `lib.rs` sets the latency budget to `u64::MAX/2`). Only `LAIATH_MAX_DECODE_LATENCY_MS` or an explicit odd `--prefill-chunk-size` reach non-aligned snapshots (COW tail path).
- **Diagnostic**: `LAIATH_RADIX_TAIL_DIAG=1` enables `radix_tail_diag` hash lines (default off).
- **Evidence**: after the fix the isolation check reports no faulty step (hit2 max diff 0.0001, against 0.0031 with `publish_dedup` faulty before the fix), reuse hits stay within 0.0002 of a cold run, and the architecture-default and adaptive-chunk comparisons stay inside their bounds with thin margins (0.0108 vs 0.011, 0.0241 vs 0.03); the last check cannot see small reuse corruption.
- **Known limit**: whether the defect also exists at the base commit with a working host-to-device copy is not established.

## 11. Inkling-2 mini (`inkling2_loop`) prefix-state reuse

- **Front end.** `inkling2_loop` has no paged block pool for its conv state, but the global K/V rows live in shared pool blocks, so a hit shares those blocks (`shared_global_blocks`). The radix tree supplies the token match and the entry's GDN snapshot slots (the conv state lives in `GdnStatePool`, which also holds the other hybrid models' state). The engine tries the deepest snapshot rung of the matched entry first: it seeds the draft cache, builds the session cache from the hit (`GpuSessionCache::from_radix_hit`), restores the SWA window of that boundary, then prefills `prompt[S..L]` from position `S`. A rung that fails any step is abandoned and the next one is tried; the request goes cold only after every rung failed.
- **Capture.** Each prefill chunk end captures the conv state as a pool-side fork of the live slot (`capture_inkling_conv_at_chunk_end` in `laiath-engine/src/state.rs`), pushed on the same geometric snapshot ladder as the GDN capture, so one request can leave several boundaries. Decode tokens are not captured.
- **Snapshot contents.** Global K/V rows `[0,S)` of the 8 global slots (shared blocks, not copied on a hit); SWA rows for the last `min(S, 1023)` positions of the 40 SWA slots (copied into the ring); all 48 short-conv states, kept as one conv slot in the `GdnStatePool`. Platform property: `short-conv-state` (`docs/features/platform-properties.json`).
- **Byte accounting.** `restored_bytes(S) = 4096*(8*S + 40*min(S,1023)) + 3,833,856`; `copied_bytes(S) = 4096*40*min(S,1023) + 3,833,856` (global rows are shared). Source: `hit_restored_bytes` / `hit_copied_bytes` in `laiath-engine-base/src/model/arch/inkling2_loop/kv.rs`.
- **Opt-outs.** `LAIATH_FORCE_DISABLE_RADIX=1` or the `engine.disable_radix` request extra give `route=cold reason=disabled` and no reuse.
- **Log lines.**
  - `INKLING2-RADIX route=<hit|cold> reason=<hit|no_match|no_snapshot|disabled|not_eligible> matched=<n> snap_pos=<n> prompt_len=<n> restored_bytes=<n> copied_bytes=<n> shared_global_blocks=<n> tree_evictions=<n>` (per request)
  - `INKLING2-RADIX-CAPTURE boundary=<n> stored=1 reason=ok` (per new rung captured)
- **Tests.** `state.rs::radix_gate_tests::radix_gate_split_inkling2`, `workloads/modelenable/me_radix_hit.py`.
