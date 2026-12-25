---
feature_id: swa-ring-radix-interaction
feature_name: "SWA KV Ring Buffer vs. Radix Prefix-Cache Interaction (Gemma4 + DFlash2/Qwen3.8-27B)"
status: DONE
last_reviewed: "2026-10-26"
lifecycle: CANONICAL
authority_policy: OBSERVED_BEHAVIOR
type: feature_spec
---

# SWA KV Ring Buffer vs. Radix Prefix-Cache Interaction

Symbols and file names are cited without line numbers. Paths are under `laiath/crates/`.
`state.rs` = `laiath-engine/src/state.rs`; `lib.rs` = `laiath-engine-base/src/lib.rs`;
`skb` = `laiath-engine-base/src/model/shared_kv_backing.rs`;
`session_cache.rs` = `laiath-engine-base/src/model/session_cache.rs`;
`swa_snapshot.rs` = `laiath-engine-base/src/model/swa_snapshot.rs`.

## 1. Summary

- Status: IMPLEMENTED for both halves. Two models have a "window-bounded" mechanism that conflicts with radix reuse, and they resolve it differently.
- **Gemma 4** has a real physical modulo ring for the KV of its sliding-window (SWA) layers. Writing logical page `P` overwrites the bytes of page `P - S`. A radix entry's `block_refs` cover only FA-class layers, so on a radix hit the SWA ring slots do not contain the reused boundary's window. The engine therefore captures each chunk boundary's SWA window (host RAM, or NVMe under offload), refuses reuse for a boundary that has no captured window (`radix_reuse_refused_no_swa_window`), and scatters the captured bytes back into the session's ring before the suffix replay.
- **DFlash2 / Qwen3.8-27B** has no ring on the target KV: the target pool is the ordinary homogeneous paged pool (`SharedKvBacking::alloc`, `lib.rs`). What is window-bounded is the DFlash2 DRAFT's own K/V context cache (`DFlashCtxCache`, `dflash.rs`). With `--dflash2-radix`, the engine avoids the hazard instead of restoring: the matched length is capped so a reuse boundary never falls inside the last `w-1` tokens of the prompt, and the GDN snapshot ladder keeps one snapshot inside that horizon.
- There is one radix tree implementation (`laiath-cache/src/radix.rs`) for both. The model-specific logic is above it, in `state.rs` and `session_cache.rs`.

## 2. Scope

| | Gemma 4 | DFlash2 / Qwen3.8-27B |
|---|---|---|
| Physical SWA ring on target KV | Yes (`skb` `alloc_per_layer`) | No (`skb` `alloc`, `swa_window_blocks = None`, `is_swa_layer` false everywhere) |
| What is window-bounded | SWA-layer KV of the target | The draft's `k_ctx_cache`/`v_ctx_cache` (`2w + max_q_len` rows, rebase when `ctx_len >= cache_base + 2w`, `dflash.rs`) |
| Strategy | Detect (gate) + restore | Avoid (cap the reuse boundary) |
| Enabled by | Always for Gemma 4 | Default on for Qwen3.8-27B at any `--max-concurrent` when it fits device memory (else off; see the fit gate in dflash-speculative-decoding.md); `--dflash2-radix` (sets `LAIATH_DFLASH2_RADIX=1`, `laiath-api.rs:dflash2_radix`) forces on, `--no-dflash2-radix` off |

## 3. Gemma 4: the SWA ring

### 3.1 Allocation and addressing

- Per-session ring size `S = Wp + 1 + ceil(C_eff / page_size) + 16`, with `Wp = ceil(sliding_window / 64)` and `C_eff` the effective prefill chunk (`LAIATH_PREFILL_CHUNK_SIZE` or the arch default); hard-asserted `S >= Wp + 1 + ceil(C_eff/page)` (`lib.rs`).
- The SWA slab per layer is `max_concurrent * S` blocks (`lib.rs`), FA layers get the full pool block count. `with_swa_max_concurrent(mc)` records `mc` and builds a slot free-list when `mc >= 2`; each session claims a slot (`claim_swa_slot`) and uses physical slots `[slot*S, (slot+1)*S)`. `swa_ring_modulus(rank)` returns `S`.
- Logical page `P` of a session lives at physical slot `slot*S + (P % S)`. There is no evict decision: the write simply replaces the old page. `is_swa_layer` uses the explicit per-layer flag from the model config (`with_swa_layer_flags`, a length mismatch is a hard error), with a stride heuristic only as fallback.
- Page size is 64 (`lib.rs`). A reuse boundary is a multiple of the chunk step (section 3.4), so it is page-aligned; `from_radix_hit` hard-errors if a SWA rank would get a partial tail block (`session_cache.rs`).

### 3.2 Overwrite gate (torn-read protection)

Capture of a window (section 3.3) reads ring slots asynchronously. To keep a later overwrite from racing that read:

- `record_swa_spill(window_pages, slot_base, s, id)` maps each captured logical page to its physical slot and records `(page, id)` in `swa_inflight_spill`.
- `gate_overwrite(phys, new_page)` returns the recorded id when the slot's recorded page is older than `new_page`, and removes the record; `gate_and_wait` then calls the installed wait hook (`set_swa_spill_wait_hook`) and blocks until the capture is done.
- Call sites: cold paged allocation (`session_cache.rs`), `ensure_paged_block_capacity` for each new page (`session_cache.rs`), and session Drop for every slot of the session's band with `usize::MAX` (`session_cache.rs`), before the band returns to the free-list.
- The hook is the NVMe writer's `wait_spill_complete` under offload, or `SwaWindowStager::wait_complete` otherwise (`lib.rs`).
- This prevents torn reads only; it does not preserve the old page. Preserving it is what the capture is for.

### 3.3 Capture of a boundary's window

`capture_swa_window_snapshot` (`state.rs`) is called at every chunk boundary the engine publishes, keyed by the exact token path of that boundary (`radix_insert_tokens[..boundary]`) with `boundary_n_blocks = boundary / page_size`. It is a no-op unless the model is Gemma 4, `swa_window_blocks` is set, and the host stager exists (so: no NVMe offload). It gathers pointers to the last `min(W, N)` window pages of every SWA layer (`gather_window_slices_swa_only`, SWA layers only, FA excluded), enqueues them to the stager, and records the in-flight spill (`state.rs`).

Call sites (all skip a boundary equal to the full prompt length, because `derive_fa_snap_pos` requires `pos < prompt_len`):

| Site | Where |
|---|---|
| Scheduler prefill, each chunk end | `state.rs` (`run_prefill_chunk`) |
| Mid-prefill radix publish | `state.rs` |
| AR finalize | `state.rs` |
| Standalone Gemma 4 MTP driver, each chunk | `state.rs` |

**Turn tip.** The skip above leaves the prompt end without a window, so a follow-up turn could reuse only a grid boundary. When the prefill completes (`cur == prompt_len`) and the boundary capture did not run, `capture_swa_turn_tip` saves the window at `turn_tip_len` = page-floored `min(prompt_len, persist_cap)` (an off-grid key) through `SwaWindowStager::enqueue_tip`, recording the owner prompt length; it logs `swa_turn_tip_captured` (`tip`, `prompt_len`, `warm`, `enqueued`, `elapsed_ms`; on a discrete GPU the gather plus d2h runs synchronously on the engine thread). Before the gather it drains the compute queues (`GpuContext::sync_all`, which records a non-zero return code as a sync fault) so the copy cannot read ring pages ahead of the last chunk's KV writes. The capture runs only when the server was started with `--gemma4-swa-tail-snapshots` (`LAIATH_GEMMA4_SWA_TAIL_SNAPSHOTS=1`; off by default, then `capture_swa_turn_tip` returns before the queue drain and `enqueue_tip` captures nothing) and the request sends `prompt_tail_snapshot: true` (extras `engine.swa_turn_tip=1`; one extra page-aligned SWA snapshot at the prompt tail, finer than the 2048-token grid snapshots, so the next turn can reuse almost the whole prefix; it takes one slot of the tip pool; missing = false, section 6). Status: on a discrete B70 the warm output after a tip restore was not shown equal to the cold output (V04 at 543ce6af: turn 3 warm digest ff7f8848e042 vs cold 4d8761ba5c06; earlier head runs gave different warm digests on the same inputs); the root cause is not localized. Without the server flag or the field no tip is captured, `tip_candidates` is empty and reuse picks grid boundaries only (the pre-tip path), so the default output is the pre-tip output by construction; the tip path is opt-in (server flag plus per-request field) and unproven.

Two backends, mutually exclusive:

- **Host-RAM stager** (`SwaWindowStager`, `swa_snapshot.rs`), built only when `is_gemma4 && swa_window_blocks.is_some && offload_store.is_none` (`lib.rs`). One worker thread `swa-window-stager` copies the slices into an owned `Vec<u8>` (a host memcpy on integrated GPUs, a d2h copy on discrete GPUs, `swa_snapshot.rs`). Default (no `--gemma4-swa-tail-snapshots`, V18 / RV-11#2): the grid keeps all `LAIATH_GEMMA4_SWA_SNAPSHOT_CAP` (16) slots as a plain LRU of grid keys, no tip or hint budget is carved out, `enqueue_tip` captures nothing and `enqueue_hint` is a plain grid `enqueue` (an off-grid hint key is dropped), so a caller that sends no field sees the pre-tail stager; the init log has `tail_snapshots=false tip_cap=0 hint_cap=0`. With the flag (`SwaWindowStager::with_budgets(.., tails_on)`), the cache has a grid pool of G snapshots (grid keys plus hint keys, LRU by tick) and a separate tip budget (carved out, because the tip is a per-request choice) of `LAIATH_GEMMA4_SWA_TIP_CAP` tips carved out of `LAIATH_GEMMA4_SWA_SNAPSHOT_CAP` (default 16; tip default cap/4, clamped to 1..cap-1; G = cap - tips), so the total resident count stays `cap` (`swa_snapshot_budgets`). Hint keys are limited to `max(1, G/4)` (`swa_hint_cap`) inside the pool. Flag on, default cap: G = 12, at most 3 hints, 4 tips; total resident <= `cap` = 16; with `cap` = 1 the total is 2 (the 1 + 1 edge). Snapshots are about 200 MiB each (handoff estimate, not measured here). Tips and the pool never evict each other: a grid or hint insert over G evicts the LRU grid key that is not the deepest resident grid prefix of a resident tip (falling back to plain LRU), and only when no other grid key exists the oldest other hint; a hint over its sub-limit evicts the oldest other hint; a tip over its budget evicts the oldest superseded tip (a strict prefix of another resident tip), else the oldest other tip, so a new tip is never dropped by a full grid set. A grid enqueue of a key held as a tip promotes it to a grid key and holds the pool. A resident snapshot whose radix path was seen in the tree and is gone at a later stager call is released (`swa_snapshot_released`, counters `released_grid` / `released_tip` / `released_hint`); a snapshot whose path was never seen (a capture of a request still in prefill) stays under the LRU budget. A third kind, `hint`, holds the window at a prompt-offset-hint position P (`enqueue_hint`, off-grid, page aligned, no `boundary_step` check): the engine resolves `prompt_offset_hint` on Gemma 4 to P (`HintPlan.swa_only`, no pin and no save lock), ends a prefill chunk at P and captures there (event `swa_hint_captured p= enqueued= elapsed_ms=`). With the flag on, hints are captured whether or not a request sends `prompt_tail_snapshot`; with it off the capture at P goes through the grid `enqueue` (kept only when P is on the `boundary_step` grid). A hint is evicted by another hint (oldest first, `evicted_hint`) or, in a pool with no other grid key, by a grid insert; it is a candidate of `tip_candidates` for any request that extends it (so a follower reuses P with `radix_reuse_eligible src=hint`). `swa_snapshot_captured/evicted/released` append `resident_hint` and the matching counter. Evicted keys are remembered by hash (bounded 4096), so the refusal log carries `snapshot=evicted|never_captured|n/a`; `SwaWindowStager::stats` gives capture/eviction counters and resident counts. `enqueue` (`swa_snapshot.rs`) returns `None` and drops the capture when the key length is not a multiple of `boundary_step` (`enqueue_tip` has no such check) (the same `(chunk/page)*page` step `derive_fa_snap_pos` uses, from `scheduler.prefill_chunk_size`), when the key is already cached, or when the depth-1 `sync_channel` is full (`try_send`, event `swa_snapshot_skipped_backpressure`). A dropped capture only means that boundary has no restore source, so reuse is refused for it (section 3.5).

**Reuse pins.** An admitted reuse pins its boundary key (`SwaWindowStager::pin_for_reuse`, taken at `radix_reuse_eligible` and `gemma4_mtp_radix_reuse_eligible`) until its SWA restore finishes (success or failure) or the reuse is abandoned (setup error, `from_radix_hit` failure, unprepared restore, slot drop); several followers may pin the same key. A pinned key is skipped by every eviction (grid, hint, tip) and by `sweep_unreachable`. Eviction picks the other unpinned victim first; when none exists and the new key is resident and unpinned, the new key itself is evicted (a fresh capture is then dropped right after publish, `swa_snapshot_evicted` of the new key); when the new key is pinned too, nothing is evicted. Bound after every insert: grid + hint <= G and tips <= tip cap, so the total resident stays <= `cap` (16; 12 + 4 tips on), live pins included, except the `cap` = 1 tips-on edge (2). The only pool states over G are re-flag paths whose key is itself pinned (a hint flag or a tip promotion of a pinned resident key). If `pin_for_reuse` finds the key gone after the eligibility check passed (the worker evicted it between the two lock takes), the engine logs `swa_reuse_pin_miss` (`snap_pos`, `site=ar|mtp`) and the restore proceeds as before (host or disk source, else cold retry).

The host KV tier is off for SWA pools: the host spill gather indexes by FA block id and is unsafe for the SWA ring slabs, so `kv_host_tier_off_swa_pool` is logged once and demotes go to the SWA-aware disk tier.
- **NVMe offload** (`DiskBackingStore`): at mid-prefill publish, when `offload_active && is_gemma4`, `request_backup_swa_window_forced(insert_prefix)` (`state.rs`, `radix.rs`) invokes the KV spill hook with `swa_window_only = true` (`lib.rs`), which writes a `DiskKind::KvSwaWindow` object (`disk_backing.rs`): only SWA-layer window pages, zero-copy descriptor on integrated GPUs, owned copy on discrete GPUs. The object is recorded on the radix node of that boundary and looked up by `RadixTree::kv_disk_id_at(node_path)` (`radix.rs`).
- On-disk object: magic `LAOF`, format version 1, header validated on restore (kind, model tag, crc, tokens); a mismatch is a miss (`disk_backing.rs`, `DiskKind`).

### 3.4 Reuse boundary selection

`derive_fa_snap_pos(aligned_matched_len, page, chunk, matched, prompt_len, eligible)` (`state.rs`) is used for a GDN-free model (Gemma 4). Candidates are `{step, 2*step, ...} <= aligned_matched_len` with `step = (chunk/page).max(1)*page`; `None` if `aligned_matched_len < step`. `pick_replay_snap_pos` picks the largest candidate satisfying `0 < p <= matched`, `p < prompt_len`, `prompt_len - p != 1` and the `eligible` predicate. For Gemma 4 the predicate is `gemma4_swa_reuse_eligible` evaluated on that candidate's own token path.

`derive_fa_snap_pos_with_tips` adds the stager's turn tips on the request's path (`SwaWindowStager::tip_candidates`, `(tip_len, owner_len)` pairs): a tip is a candidate when it is page aligned, and `<= aligned_matched_len`; the next turn of a conversation and an identical resend of the same prompt both reuse a tip (the `owner_len` of each pair is no longer compared with `prompt_len`). The picker `pick_replay_snap_pos` still needs `pos < prompt_len` and `prompt_len - pos != 1`, so a reuse always leaves at least 2 tokens to prefill. Before this, an identical resend could only use a grid point and re-prefilled the tail after the last grid snapshot (458 and 1298 tokens on the OfficeQA UID0063 resends, against 10 and 18 with the tip). Tips bypass the single-chunk guard (`aligned_matched_len < step` gives no grid candidate, but a tip still can be picked), so a short multi-turn prompt can reuse a tip where it previously cold-prefilled. AR admission logs `radix_reuse_eligible` with `src=tip|grid`.

Call sites of `derive_fa_snap_pos_with_tips`: AR admission and the resume re-lookup of a slot's own prompt prefix, both in `state.rs`. The Gemma 4 MTP standalone driver calls `derive_fa_snap_pos` without tips (a full-prompt re-match reuses only under the explicit `fullprompt_hit` flag). Search the function names rather than relying on line numbers.

### 3.5 Eligibility gate

`gemma4_swa_reuse_eligible(state, weights, entry, node_path)` (`state.rs`) is true when any of these hold, in order:

1. the model is not Gemma 4, or there is no shared FA backing, or `swa_window_blocks` is `None` (no SWA class);
2. the stager has an entry for exactly `node_path` (`get_for_reuse`);
3. a host-tier blob exists for the boundary node (`kv_host_id_at`), when `host_blob_store` is configured (discrete GPU only, section 6);
4. a disk `KvSwaWindow` object exists for the boundary node (`kv_disk_id_at`), when `offload_store` is configured.

Otherwise it logs `radix_reuse_refused_no_swa_window` (with `reason` in `no_snapshot_or_evicted`, `no_host_kv_id`, `no_disk_kv_id`, `no_stager_no_offload`) and returns false, and the candidate is skipped; if no candidate qualifies the request cold-prefills. It is a presence check only. Lookups are keyed by the BOUNDARY node path, never by the matched entry's own `kv_disk_id`/`kv_host_id`: all boundary windows have the same size, so using the deeper entry's object restores a well-formed window of the wrong boundary (comment `state.rs`; test `laiath-cache/tests/d15_swa_window_index_test.rs`).

### 3.6 Restore

After admission picked `snap_pos`, `from_radix_hit` (`session_cache.rs`) fills the session's FA block table from the entry's `block_refs` for FA layers, and for SWA layers with the arithmetic ring slots `slot*S + (p % S)` (`session_cache.rs`). That fill alone says nothing about the bytes (comment ). Before the suffix replay, `restore_swa_window_for_reuse` (`state.rs`):

1. `swa_window_bytes_for_entry` (`state.rs`) resolves bytes for `node_path = tokens[..snap_pos]` from the stager, else the host-tier blob, else the disk `KvSwaWindow` object (`store.restore(id, DiskKind::KvSwaWindow)`).
2. `scatter_swa_window` (`state.rs`) checks `bytes.len == gather_window_swa_only_bytes(n_blocks)` (else event `swa_window_restore_size_mismatch`, returns false), then `scatter_swa_window_only_into_ring` writes the window pages `[N-W, N)` into slots `slot*S + (P % S)` of every SWA layer. On success it logs `swa_window_restore_ok`.
3. A failed restore aborts the reuse. AR: `radix_setup_try!` rolls back and returns the typed `SwaRestoreColdRetry`, which the prefill driver classifies as Defer (bounded by the 5 s `PREFILL_DEFER_BUDGET`, then the graceful 503), so the chunk is re-emitted on the cold path and the request is not dropped (event `swa_window_restore_failed_cold_retry`). Standalone MTP: the cache is dropped, the radix lock released and a cold cache built (`state.rs`, event `gemma4_mtp_swa_window_restore_failed_abort_reuse`).

### 3.7 Tombstone KV donor

When two sessions `P+a` and `P+b` split the radix tree at `|P|`, the node at `P` is an entry-less routing node (a tombstone). A later query `P+c`, or one that diverges inside that node's edge, used to miss: the existing descendant donor search needs a GDN snapshot `<= matched`, and a GDN-free model has none.

- **When it fires.** In `match_prefix_and_lock` (`laiath-cache/src/radix.rs`, block `GDN-free tombstone KV donor`), only when no other entry was found, `matched_len > 0`, and the tree switch `fa_tombstone_donor` is on.
- **Donor rule.** `find_kv_descendant` takes the nearest descendant of the tombstone (children in sorted token order, a child's own entry before its subtree) whose entry is `Tier::Resident` or `Tier::Backed` and holds blocks. Every descendant shares `[0, matched_len)`, and an entry's first blocks hold that prefix's KV, so the donor's leading blocks serve the shared prefix; `matched_len` stays the query's own match (the donor's longer suffix is not reused). An OnDisk or HostResident descendant is never a donor (its blocks are not on the device). The search reads at most `FA_TOMBSTONE_DONOR_MAX_VISITS` (1024) nodes; past that it is a miss (cold prefill, correct), so an offloaded subtree is not walked whole on every miss.
- **Locking.** The chain from the tombstone down to the donor is appended to the matched path, and every node on it gets `lock_ref` like any matched path; `unlock` releases it, so the donor's leaf stays evictable afterwards (test `gdn_free_tombstone_kv_donor`).
- **SWA window.** The donor serves FA KV only; the SWA window still comes from the boundary-keyed stager or offload object (section 3.5), so a reuse without a window at the chosen boundary is refused as before.
- **Switch.** Engine init sets the switch from `LAIATH_GEMMA4_TOMBSTONE_KV_DONOR` (default on; `0`/`false`/`off` disables) AND the arch capability `ModelConfig::supports_fa_tombstone_kv_donor` (Gemma 4 only) AND no GDN layer (the donor's GDN state is not the query's). The init logs `fa_tombstone_donor enabled=<bool> capable=<bool> gdn_free=<bool> env=<bool>`.

### 3.8 Prompt-offset hint and the chunk grid

A Gemma 4 `map_only` prompt-offset hint ends one prefill chunk at the hint position P (the hint snapshot key). On the AR scheduler path the next chunk then ends on the next multiple of the prefill chunk size (`Scheduler::set_snapshot_boundary_regrid`, `laiath-runtime/src/scheduler.rs`), so every grid key past P is still captured (the stager takes grid keys only at multiples of the boundary step). When the next grid point is within 64 rows of P, the grid resumes one point later (no chunk of 1..=64 rows). The Qwen GDN pin boundary keeps its phase. The MTP prefill path already plans "the unhinted grid plus P" (`hint_chunk_plan`).

## 4. DFlash2 / Qwen3.8-27B: avoiding the conflict

Only when the radix switch resolves on (`dflash2_radix_decide`, latched in a `OnceLock` read by `dflash2_radix_active`): by default for Qwen3.8-27B at any `--max-concurrent` when it fits device memory (else off; see the fit gate in dflash-speculative-decoding.md), at `--max-concurrent 1` through the N=1 bypass itself, never with `=0` / `--no-dflash2-radix`. When off, DFlash2 bypasses radix.

- **Matched-length cap.** `dflash2_snap_pos_matched_cap(active, sliding_window, matched, prompt_len)` (`state.rs`) returns `matched` when inactive; otherwise `matched.min(prompt_len - (w-1))` if the draft's `sliding_window = Some(w)` with `w > 1`, and `0` (no reuse) if there is no window or `w <= 1`. Applied at AR admission (`state.rs`) and at the follower relookup (`state.rs`), for scheduler-acquired DFlash2 slots only. Reason given in the code: reusing target KV for rows the draft's window must read fresh would double-consume them and corrupt the draft's state. A defensive error fires if a DFlash2 radix replay would have `full_len <= snap_pos` (`state.rs`).
- **Reuse anchor in the GDN snapshot ladder.** The target is a hybrid (GDN) model, so replay points are GDN snapshots in `pending_snapshots`. The geometric eviction ladder is anchored at the session tip and converges toward `tip/2`, which for prompts shorter than about `2w` lies above the cap, so no eligible snapshot would survive. When `draft_reuse_window = Some(w > 1)` (a DSpine draft always publishes its window; a DFlash2 draft only when `dflash2_radix_active`) and the ladder has `k >= 2` slots, the largest retained snapshot `<= tip - (w-1)` is never chosen for eviction (`session_cache.rs`; `uniform_evict_one` also receives the anchor). `draft_reuse_window` is published once at engine init (`set_draft_reuse_window` in `laiath-engine-base/src/lib.rs`).
- Net effect: no restore step exists for DFlash2; a prefix ending in the last `w-1` tokens gets no radix benefit.
- The GDN-free `derive_fa_snap_pos` arm is asserted unreachable for an active DFlash2 radix slot (`debug_assert!`, `state.rs`).

## 5. Interactions and refused combinations

| Combination | Behavior |
|---|---|
| Gemma 4 + NVMe offload + `--max-concurrent >= 2` | Refused at engine init, `ConfigUnsupported` (`lib.rs`): the disk spill hook and the restore path assume ring slot 0. |
| Gemma 4 without offload, `--max-concurrent >= 2` | Allowed: separate ring bands per session; the stager captures with each session's `swa_ring_slot`. A stager capacity of 2 can thrash across sessions (hit rate only; correctness holds because a missing capture refuses reuse). |
| Gemma 4 + host-RAM tier | The host tier is built only on a discrete GPU (`PlatformKind::DiscreteVRAM`, `lib.rs`). The resolver has a host arm (`state.rs`), but every production caller of `demote_path_kv_to_host` passes `swa_window_only = false` (`cache_session_verbs.rs`) and the core declines entries that carry window ids in that case (`radix.rs`), so no current caller creates a host `KvSwaWindow` blob. UNVERIFIED: any other producer of `HostBlobKind::KvSwaWindow` outside those calls (checked by grep of `demote_path_kv_to_host` and `swa_window_only`). |
| Qwen (non-DFlash2) | `gemma4_swa_reuse_eligible` returns true; `restore_swa_window_for_reuse` returns `(true, None)` (no SWA class, `state.rs`). |

## 6. Config

| Knob | Where | Effect |
|---|---|---|
| `LAIATH_GEMMA4_SWA_SNAPSHOT_CAP` (default 16) | `lib.rs` | Flag off: grid LRU capacity (all slots). Flag on: grid pool (grid + hint keys) plus the carved-out tip budget. The init log carries `cap`, `tip_cap`, `hint_cap`, `tail_snapshots` and `approx_budget_bytes` (off: `cap=16 tip_cap=0 hint_cap=0`; on: `cap=12 tip_cap=4 hint_cap=3`). |
| `--gemma4-swa-tail-snapshots` / `LAIATH_GEMMA4_SWA_TAIL_SNAPSHOTS` (`1`, `true`, `on`; default off) | `laiath-api.rs:gemma4_swa_tail_snapshots`, `swa_snapshot.rs` `parse_swa_tail_snapshots` | Turns on turn tips (`prompt_tail_snapshot`) and hint keys, and splits the cap into grid / hint / tip budgets. Off: the pre-tail stager. |
| `LAIATH_GEMMA4_SWA_TIP_CAP` (default: cap/4 of `LAIATH_GEMMA4_SWA_SNAPSHOT_CAP`) | `lib.rs`, stager construction (`swa_snapshot_budgets`) | Resident turn-tip budget when the tail-snapshot flag is on, carved out of the grid cap so the total stays the cap; ignored when off. |
| request field `prompt_tail_snapshot` (OpenAI chat top-level bool, default false) | extras `engine.swa_turn_tip`, read in `state.rs` `swa_turn_tip_on` | `true` captures the turn tip at prefill end for that request when `--gemma4-swa-tail-snapshots` is on (warm-vs-cold parity unproven, V04); ignored when off; otherwise reuse picks grid boundaries only. |
| `--nvme-offload-dir` / `LAIATH_NVME_OFFLOAD_DIR`, `--pool-blocks` | `laiath-api.rs:nvme_offload_dir | Selects the disk backend instead of the stager. |
| `LAIATH_PREFILL_CHUNK_SIZE` | `lib.rs` | Changes `C_eff` (ring size) and the boundary step. |
| `--dflash2-radix` / `LAIATH_DFLASH2_RADIX` (default on for Qwen3.8-27B at any `--max-concurrent` when it fits device memory (else off; see the fit gate in dflash-speculative-decoding.md); `0` / `--no-dflash2-radix` off) | `laiath-api.rs:dflash2_radix`, `lib.rs:dflash2_radix_decide` | Enables DFlash2 radix reuse with the cap and anchor. |
| `LAIATH_OFFLOAD_TIMING` | `state.rs` | Extra stderr diagnostics for window ids and restores. |
| `LAIATH_GEMMA4_TOMBSTONE_KV_DONOR` (default on) | `state.rs`, engine init (`tombstone_donor_env`) | `0`/`false`/`off` turns the tombstone KV donor (section 3.7) off. |

## 7. Observability (names verified in code)

Events (`tracing`): `radix_reuse_refused_no_swa_window`, `radix_reuse_eligible`, `gemma4_mtp_radix_reuse_eligible`, `swa_window_restore_ok`, `swa_window_restore_size_mismatch`, `swa_window_restore_scatter_failed`, `swa_window_restore_miss`, `swa_window_host_restore_miss`, `swa_window_restore_failed_cold_retry`, `kv_host_tier_off_swa_pool`, `gemma4_mtp_swa_window_restore_failed_abort_reuse`, `swa_snapshot_stager_init`, `swa_snapshot_skipped_backpressure`, `swa_snapshot_captured`, `swa_snapshot_released`, `swa_snapshot_evicted` (`kind=tip|grid|hint`), `swa_turn_tip_captured`, `swa_hint_captured`, `swa_reuse_pin_miss`, `think_lead_dropped` (API Router, thinking-off thought-block drop that the conv-cache key mirrors), `swa_snapshot_capture_d2h_failed`, `swa_snapshot_capture_len_mismatch`. No Prometheus counter exists for these.

## 8. Limits

- Grid boundaries are at multiples of the chunk step; the only off-grid restore source is the previous turn's tip.
- Only boundaries at multiples of the chunk step can be reused as grid keys; the stager keeps only the 2 most recent such boundaries by default, so an older boundary of a long multi-turn session is refused and cold-prefilled (correct, but a hit-rate limit).
- The standalone MTP arm of Gemma 4 (`run_mtp_speculative_qwen` is Qwen-only) does not resolve prompt-offset hints, so no hint snapshot is taken there.
- The stager holds at most `LAIATH_GEMMA4_SWA_SNAPSHOT_CAP` (default 16) snapshots in total: a grid pool of G (grid + at most `max(1, G/4)` hint keys) plus the carved-out tips when `--gemma4-swa-tail-snapshots` is on (12 pool + 4 tips; off: 16 grid keys, no tips or hints); reuse pins do not raise this bound (a pinned key is never evicted, so an insert whose every other candidate is pinned is itself dropped).
- A capture dropped by backpressure (`sync_channel(1)`) removes that boundary from the reusable set.
- Direction (b), KV kept past the deepest resident snapshot, is not coupled (KV eviction order unchanged).
- DFlash2 radix gives no benefit for a prefix that ends inside the last `w-1` tokens, and none at all when the draft has no sliding window.
- No ADR exists for the DFlash2 window exclusion; the code comments cite "018-3b", and `docs/decision/` has no file of that name (checked with `ls`). The design lives in the comments at `state.rs` and `session_cache.rs`.

## 9. Tests (verified to exist)

- `laiath-engine-base/src/model/swa_snapshot.rs`: stager unit tests (duplicate key, no hang on length mismatch, LRU at cap 1, byte round trip, boundary-step rejection; `v18_tail_snapshots_default_off_and_opt_in_rows`: flag off = grid 16 with no tip/hint carve-out, flag on = grid 12 / hint 3 / tip 4).
- `laiath-engine/src/state.rs`: `pick_replay_snap_pos`, `derive_fa_snap_pos` and `dflash2_snap_pos_matched_cap` unit tests; `swa_window_bytes_tests`.
- `laiath-cache/src/radix.rs` tests `gdn_free_tombstone_kv_donor`, `gdn_free_tombstone_kv_donor_skips_non_resident`, `gdn_free_tombstone_kv_donor_search_is_bounded` (section 3.7); `laiath-runtime/src/scheduler.rs` test `swa_only_boundary_realigns_to_grid` (section 3.8).
- `laiath-cache/tests/d15_swa_window_index_test.rs` (boundary-keyed window lookup), `g_new_o_swa_window_kind_per_invocation_test.rs` (window-only kind is per invocation), `radix_host_restore_test.rs` (host tier kind forwarding).
- No suite runs an end-to-end restore byte-identity check for the SWA ring; it is covered only by the Rust tests listed above.
