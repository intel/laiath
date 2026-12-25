---
feature_id: tokendance-multi-agent-kv-sharing
feature_name: TokenDance Multi-Agent KV Sharing
status: IN_PROGRESS
last_reviewed: 2026-10-26
type: feature_spec
lifecycle: CANONICAL
authority_policy: GOLDEN_REF
---

# Feature: TokenDance Multi-Agent KV Sharing (cross-session KV sharing)

> **Note: design proposal, no TokenDance implementation.** The TokenDance mechanism described by the original proposal (a global shared-prefix hash table, Collective RoPE, per-agent divergence accounting) is not implemented. This page records what the engine actually does for sharing KV across sessions that start with the same prefix: the radix prefix cache plus block refcounting and cascade attention.

Symbols and file names are cited without line numbers. Paths are under `laiath/crates/`.
`state.rs` = `laiath-engine/src/state.rs`; `radix.rs` = `laiath-cache/src/radix.rs`;
`session_cache.rs` = `laiath-engine-base/src/model/session_cache.rs`.

## 1. Summary

- **Status: IN_PROGRESS (partial).** There is no "TokenDance" code: `git grep -i tokendance` finds only this doc and
  `docs/features/feature-registry.yaml`. Nothing named in the old doc exists: no global BLAKE3 shared-prefix
  hash table, no `SharedPrefixCache`, no `laiath_tokendance_*` metrics, no `tokendance_*` log events, no
  Collective RoPE, no `<TTSEP>` marker.
- The goal (several concurrent sessions that start with the same prompt prefix store that prefix's KV once) IS
  met by the radix prefix cache plus block refcounting, and the shared prefix is then read once per decode/verify
  step by the cascade attention kernels.
- Mechanism: one engine-wide `RadixTree` keyed by token ids. A session that matches a published prefix takes a
  refcount (`BlockPool.inc_ref`) on the matched full KV blocks instead of copying them; a partial tail block is
  copied (copy-on-write at block granularity); the GDN recurrent state is forked into a private slot
  (`from_radix_hit`, `session_cache.rs`).
- Sharing is by identical token prefix, not by agent identity. There is no agent id, no "all-gather" round
  concept and no divergent-token-level sharing: after the first differing token (rounded down to a 64-token
  page) nothing is shared.
- Not implemented relative to the old design: token-level CoW, per-agent divergence accounting, TokenDance
  metrics/log markers, multi-agent-specific eviction policy. The old doc's projected numbers (43% KV saved, 1.76x
  TTFT, 64 agents on 28 GB) were arithmetic from a model, never measured; they are removed.

## 2. Scope

| Piece | State | Where |
|---|---|---|
| Cross-session prefix store (token-keyed radix tree) | implemented | `radix.rs` `RadixTree`, `insert`, `match_prefix_and_lock` |
| Zero-copy sharing of full KV blocks (refcount) | implemented | `session_cache.rs` (`pool.inc_ref` once per unique block id) |
| Copy-on-write of the partial tail block | implemented (block level) | `session_cache.rs` (alloc one new block per FA layer, d2d copy the first `tail` tokens) |
| GDN recurrent state per session | implemented: fork, not share | `session_cache.rs` -> `GdnStatePool::fork_from_with_evict` (`gdn_state_pool.rs`) |
| Concurrent cold-prefix leader election | implemented | `radix.rs` `reserve_for_insert`, `peer_pending_lcp`; driver defer at `state.rs` |
| Mid-prefill publish for overlapping peers | implemented, default OFF | `state.rs` `radix_midflight_share_enabled`, `try_publish_mid_prefill_radix_entry` |
| Shared-prefix cascade attention (read shared KV once) | implemented, Qwen FA layers | `batched_decode.rs` (AR), `verify.rs` (verify), `mtp_qwen.rs` (draft) |
| Global hash table above per-session caches, BLAKE3 keys | NOT IMPLEMENTED | none |
| `laiath_tokendance_*` metrics, `tokendance_*` log events | NOT IMPLEMENTED | none |
| Collective RoPE / position re-encoding of shared KV | NOT IMPLEMENTED (not needed: sharing is prefix-only, so positions are identical) | none |

## 3. Mechanism

### 3.1 Publish (how a prefix becomes shareable)

- At request finalize the session inserts `radix_insert_tokens[..capped_pos]` with a `PrefixEntry` holding
  `block_refs` (per-FA-layer `BlockId` vectors), `gdn_slot_ids` (GDN snapshots at chunk boundaries) and `mtp_block_refs`
  (`radix.rs`). `capped_pos = min(pos, radix_persist_len)`; the tail generation-prompt scaffold is not
  stored (`state.rs`). Each unique block id is `inc_ref`ed once for the entry and the GDN snapshots are
  forked from the live slot, so the tree owns its own references and the session can drop freely
  (`radix.rs`).
- Insert splits nodes at the longest common token prefix (`radix.rs`). Edges are token-id vectors;
  `children: HashMap<TokenId, Arc<RwLock<RadixNode>>>` (`radix.rs`). There is no hashing of prefixes.
- Default publish happens once, when prefill completes (`PublishMode::PrefillEnd`), after an admission match
  existed, and not for SWA-rank or offload sessions (`mid_prefill_publish_gate`, `state.rs`). With
  `--radix-midflight-share` (`LAIATH_RADIX_MIDFLIGHT_SHARE=1`) every prefill chunk publishes, so a genuinely
  concurrent peer can fork still-running state. Default off because each chunk pinned a permanent node with no
  consumer in single-session deployments (`state.rs`; CLI `laiath-api.rs:radix_midflight_share`).
- `DropKV` evicting requests publish nothing (`state.rs`).

### 3.2 Match and share (admission of a second session)

1. `handle_open` calls `match_prefix_and_lock(&radix_insert_tokens)` unless `req_disable_radix`
   (`state.rs`), which locks the path (`lock_ref`) so it cannot be evicted until finalize/unlock.
   An OnDisk hit is restored first (`restore_kv_on_hit_and_rematch`, `state.rs`).
2. `MatchResult` carries `matched_len`, `aligned_matched_len = floor(matched_len / page_size) * page_size`,
   and `matched_blocks` (`radix.rs`). Only the aligned part is reusable KV.
3. Replay boundary `snap_pos`: the largest GDN snapshot position with `0 < pos <= matched_len` and
   `pos < prompt_len`; an identical full prompt falls through to cold prefill unless the per-request extra
   `engine.radix_fullprompt_hit` is set (`state.rs`). GDN-free models (Gemma 4) derive `snap_pos` at the
   prefill-chunk cadence instead (`state.rs`). Candidates inside an image's synthetic-id segment are
   dropped (`state.rs`).
4. `from_radix_hit` (`session_cache.rs`):
   - blocks `[0, reuse_len/page_size)` are installed into the new session's block table and `inc_ref`ed
     once per unique id; `reuse_len = max(reuse_matched_len, snap_pos)`;
   - if `reuse_len % page_size > 0`, one new block per FA layer is allocated (with LRU eviction under pool pressure,
     `alloc_n_with_evict`, `laiath-cache/src/cache.rs`) and the first `tail` tokens are copied d2d; the shared
     refs are rolled back on allocation failure;
   - the GDN snapshot slot is forked into the session's own live slot; with
     `own_live_slot=true` (mc=1 disk-restore) the restored slot is adopted instead.
5. Prefill then resumes at `snap_pos` (`prefill_from_pos`). New KV is written into the session's own blocks past
   the shared region. Per the comment at `session_cache.rs`, the replay region
   `[snap_pos, reuse_matched_len)` rewrites the shared blocks with bit-identical values.
   UNVERIFIED: that bit-exactness claim (read the comment only; no test checked).
6. Gemma 4 MTP has its own `G4GpuSessionCache::from_radix_hit` call (`state.rs`); SWA layers live in a
   per-session ring and are not shared (`session_cache.rs`).

### 3.3 Concurrent cold-prefix peers

When a match is empty or covers less than half the prompt, the session registers `reserve_for_insert(prompt)`
(`state.rs`). Before dispatching prefill actions the driver defers any request whose prompt shares at
least `prompt_len/2` tokens with a pending peer holding a smaller sequence number (`peer_pending_lcp`,
`state.rs`); the leader prefills and publishes, followers re-run the lookup once and then reuse its
entry (`state.rs`). A leader that is dropped without completing releases its reservation
(`PrefixReservation::drop`, `radix.rs`) and a follower may re-probe (`state.rs`).

### 3.4 Shared prefix is read once (cascade attention)

Cascade does not depend on radix directly. It detects N co-batched sessions whose FA block tables begin with the
same physical block ids, which is exactly what `from_radix_hit` produces.

- Shared length `S` = longest common physical-block prefix, capped at `min(pos)`, floored to a multiple of
  `1536` (`cascade_common_block_prefix`, `attention_qwen.rs`; verify and draft re-implement the same loop).
- AR decode (`batched_decode.rs`): all sessions bf16-paged, `page_size == 64`, shape
  `(n_heads, n_kv, head_dim)` in `{(16,2,256), (24,4,256)}` (`cascade_dpas_shape_ok`, `attention_qwen.rs`),
  `2 <= n <= 8`, `S > 0`, and `shared chunks + max tail chunks <= MAX_CHUNK_TOTAL`. The AR path does not read
  `LAIATH_CASCADE_SDP` and does not run the `cascade_backings_shared` pointer check.
  Then `cascade_shared_prefix_sdp` (one launch over the shared range, reading session 0's KV) followed by
  `cascade_tail_phase1_nsess_and_merge` (per-session tails; 1024-token tail chunks).
- Verify (`verify.rs`): same plus `1 <= m <= 4`, TQ-paged sessions excluded, gated by
  `LAIATH_CASCADE_SDP != "0"` (default on) and `cascade_backings_shared`, which fails closed unless every session's
  FA backing pointer is identical (`attention_qwen.rs`; protects DFlash2's private backings).
- Draft (`state.rs`, `mtp_qwen.rs`): needs `LAIATH_CASCADE_SDP` and `LAIATH_CASCADE_DRAFT`
  both not `"0"`, `n >= 2`, `page_size == 64`, `S` from the MTP block tables, plus the backing check.
- Otherwise the batch uses the batched-tail kernel with `kv_start=0` (still one launch) or the per-session SDP loop.
- The cascade kernels are in `laiath-kernels/sycl/sdp_cascade_shared_lgrf.cpp`; the FFI is
  `laiath_esimd_cascade_shared_prefix_sdp_lgrf` (`laiath-kernels/src/attention.rs`).

## 4. Eligibility and fallback

| Condition | Effect | Where |
|---|---|---|
| per-request extra `engine.disable_radix` or env `LAIATH_FORCE_DISABLE_RADIX` (any value) | no match, no publish | `state.rs` |
| DFlash2 slot, unless the radix switch resolved on (default for Qwen3.8-27B at any `--max-concurrent` when it fits device memory (else off; see the fit gate in dflash-speculative-decoding.md), or `LAIATH_DFLASH2_RADIX=1`) and the slot is scheduler-acquired | radix off | `state.rs` |
| bypass-pools-mode engine (DSpark, DFlash2 without shared pools) | radix off | `bypass_pools_mode_engine`, `state.rs` |
| identical full-prompt re-request | cold prefill (unless `engine.radix_fullprompt_hit`) | `state.rs` |
| GDN snapshot absent for the matched span (GDN models) | no usable `snap_pos`, cold prefill | `state.rs` (`pick_replay_snap_pos`) |
| partial-block alloc fails in `from_radix_hit` | shared refs rolled back, error | `session_cache.rs` |
| cascade shape/format/n/m predicate fails | per-session SDP or batched tail without shared stage | section 3.4 |

## 5. Lifecycle

- Refcounts: a block is live while any session or tree entry holds a ref (`BlockPool.inc_ref` /
  `free`, `laiath-cache/src/memory.rs`). Eviction of a tree leaf fires the installed `block_release` hook
  (`lib.rs`), which `free`s the entry's deduplicated block ids (twice for `mtp_filled` entries,
  `cache.rs`), so a block shared with a running session survives until that session releases it.
- Eviction is reactive: only on pool-alloc failure, LRU, never past a path with `lock_ref > 0`
  (`evict_one_lru`, `radix.rs`; `alloc_n_with_evict`; the tree has no byte budget, `radix.rs`).
  `lock_ref_violations` is a defensive counter that should stay 0.
- Unlock: finalize/cancel call `unlock` on the matched path (`radix.rs`).
- Tiers: entries can spill to host RAM or NVMe and be restored on a hit (`Tier`, `radix.rs`); details belong to
  `docs/features/radix-nvme-offload.md`, not this doc.
- Cache sessions (`engine.cache_session`) pin/prioritize token paths; they map handles to token paths only
  (`laiath-engine/src/cache_session.rs`) and are unrelated to cross-session sharing semantics.

## 6. Interactions

- MTP / spec decode: `PrefixEntry.mtp_filled` selects full reuse vs replay (`radix.rs`); the draft and
  verify cascades reuse the same shared prefix.
- GDN (Qwen3.5/3.6 hybrid): per-session fork of the snapshot, so the 30 GDN layers are NOT shared across sessions;
  only the FA-layer KV is. A hit therefore needs a GDN snapshot at a usable boundary.
- Gemma 4: FA-class layers share blocks; SWA ring is per session (`session_cache.rs`). Mid-prefill default
  publish skips SWA-rank sessions (`state.rs`).
- TQ / OSCAR KV formats: AR cascade excludes TQ/OSCAR sessions (`batched_decode.rs`); verify excludes TQ.
- Radix + max_concurrent >= 2 + offload restore of Gemma 4 SWA: rejected at engine init (a fill comment in `session_cache.rs` says a `lib.rs` guard exists;
  the guard itself has not been located in the code).

## 7. Config

| Knob | Default | Read at |
|---|---|---|
| `--radix-midflight-share` / `LAIATH_RADIX_MIDFLIGHT_SHARE=1` | off | `laiath-api.rs:radix_midflight_share`; `state.rs` |
| `LAIATH_CASCADE_SDP` (`0` disables verify + draft cascade) | on | `verify.rs`, `state.rs` |
| `LAIATH_CASCADE_DRAFT` (`0` disables draft cascade only) | on | `state.rs` |
| `LAIATH_CASCADE_DIAG` (diagnostic eprintln) | off | `state.rs`, `batched_decode.rs` |
| `LAIATH_FORCE_DISABLE_RADIX` | unset | `state.rs` |
| request extras `engine.disable_radix`, `engine.radix_fullprompt_hit`, `engine.radix_timing` | off | `state.rs` |
| `LAIATH_DFLASH2_RADIX` | unset: on for Qwen3.8-27B at any `--max-concurrent` when it fits device memory (else off; see the fit gate in dflash-speculative-decoding.md) and Qwen4Moe with a radix route; `0` off; `1` on | `laiath_engine_base::dflash2_radix_active` |

No `--tokendance*` flag or ABI field exists.

## 8. Observability

Existing (verified):

- `/v1/stats` -> `radix_cache`: `prefix_match_hits`, `prefix_match_misses`, `prefix_match_partial`, `hit_rate`,
  `prefix_reuse_rate`, `tree_nodes`, `tree_memory_bytes`, `kv_memory_saved_bytes`, `evictions`,
  `lock_ref_violations`, `active_references`, `pinned_nodes` (`laiath-api/src/handlers/metrics.rs`).
  `kv_memory_saved_bytes` = reused aligned blocks x bytes per block (`radix.rs`).
- `/v1/metrics`: `laiath_prefix_cache_hits_total`, `laiath_prefix_cache_misses_total`,
  `laiath_prefix_cache_partial_total` (`metrics.rs`).
- Tracing events `radix_disabled`, `radix_prefill_defer`, `radix_prefix_match_duration` (the last only with
  `engine.radix_timing`) (`state.rs`).
- `PagedStats::cow_copies` on `RadixTree` returns `donor_copies`, not a block-COW count (`radix.rs`).

Not existing: every `laiath_tokendance_*` metric, `kv_cache.tokendance_enabled`, `prefill.shared_tokens`, the
`tokendance_*` log events, and the five test-log markers listed in the old doc.

## 9. Limits

- Prefix-only sharing at 64-token page granularity; nothing shared after the first differing token.
- A cascade shared stage needs `S >= 1536` and `n` in 2..=8; fewer common tokens means no cascade.
- Cascade reads session 0's KV pool for the whole shared range (single engine-wide backing assumption); the
  AR path has no pointer-identity guard (verify and draft do).
- GDN state is per session (fork cost per hit).
- No measured multi-agent memory or TTFT number is claimed here. UNVERIFIED: whether any committed benchmark
  artifact covers it; `workloads/ci-profiles/Q4_K_M-RADIX-MTP-CONCURRENT-PREFIX-SHARING.json` is the profile
  that runs the WL-04 `prefix-sharing` case (4 sessions, ~750-800 token shared system prompt per its `_comment`),
  but no result file was checked.

## 10. Tests

Existing files:

- `laiath-cache/tests/radix_tree_test.rs`, `laiath-cache/src/radix_publish_lifecycle_tests.rs` (tree semantics,
  publish lifecycle).
- `laiath-engine/tests/radix_reuse_observability.rs` is a scaffold, not a guard: its only test (`radix_reuse_fires_on_shared_prefix_turn_2`) is `#[ignore]` and its body is `panic!("scaffolding only")`; registered as `status="blocked"`; it does not test hit/partial counters or `from_radix_hit` today.
- `laiath-kernels/tests/cascade_shared_tail_phase1_ult.rs`, `laiath-kernels/tests/gqa6_cascade_batch_parity_test.rs`
  (cascade kernels).
- Unit tests `cascade_backings_shared_tests` in `attention_qwen.rs`.

None of the old doc's test names (`tokendance_multi_agent`, `tokendance_cow_semantics`, `wl_05_multi_agent_code_review`,
...) exist.
