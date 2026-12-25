---
feature_id: radix-nvme-offload
feature_name: "Radix NVMe Offload (KV + GDN Tiered Spill/Restore)"
status: DONE
last_reviewed: "2026-10-26"
lifecycle: CANONICAL
authority_policy: OBSERVED_BEHAVIOR
type: feature_spec
---

# Radix NVMe Offload (KV + GDN Tiered Spill/Restore)

Symbols and file names are cited without line numbers. Paths are under `laiath/crates/`.
Abbreviations: `radix.rs` = `laiath-cache/src/radix.rs`; `disk.rs` = `laiath-engine-base/src/model/disk_backing.rs`;
`lib.rs` = `laiath-engine-base/src/lib.rs`; `state.rs` = `laiath-engine/src/state.rs`.
The host-RAM tier that sits between GPU and NVMe on dGPU is covered in `docs/features/hierarchical-kv.md`.

## 1. Summary

- When `LAIATH_NVME_OFFLOAD_DIR` (alias `LAIATH_OFFLOAD_DIR`, CLI `--nvme-offload-dir`) is set, a radix prefix entry's KV blocks and GDN snapshots can be written to NVMe and the GPU copy freed. The radix node survives as an `OnDisk` router; a later radix hit reads the object back, scatters it into freshly allocated blocks/slots and flips the entry back to `Resident` (`radix.rs`, `state.rs`).
- Spill is per whole radix entry (the full prefix `[0, token_len)` KV object, one file per prefix), not per block. All NVMe I/O is on one background writer thread (`laiath-offload-writer`, `disk.rs`); eviction never waits for a write except where it must free live blocks a zero-copy write is still reading (`wait_spill_complete`, `lib.rs`).
- A restore is verified (magic, version, kind, model tag, full token sequence, payload CRC32); any mismatch is a MISS and the request cold-prefills (`disk.rs`). A restore never feeds unverified bytes.
- A manifest (`manifest.laof`) is replayed at startup so a restarted process radix-hits the previous run's spilled prefixes (`disk.rs`, `lib.rs`).
- Eviction under pool pressure demotes to disk instead of deleting when a KV spill hook is installed and the spill policy accepts (`radix.rs`); otherwise the entry is deleted as without offload.

## 2. Scope

| Item | Spilled? | Notes |
|---|---|---|
| FA/SWA KV blocks of a radix entry (`DiskKind::KvObject`) | yes | bf16 KV only. Requires the bf16 FA backing (`shared_fa_kv_backing`), which is absent under full TurboQuant (no `LAIATH_TQ_SKIP_LAYERS`) and under OSCAR KV (`need_bf16_fa_backing`, `lib.rs`); then no KV spill hook is installed (hook install is inside `if let Some(fa_arc) = shared_fa_kv_backing`, `lib.rs`) and KV entries are deleted on eviction. GDN snapshots still spill. Derived from code, not run |
| MTP draft-layer KV (index-aliased) | yes, appended to the same KvObject when `mtp_filled` | `gather_blocks_to_host_with_mtp`, `lib.rs`; restore rebuilds the alias (`state.rs`) |
| Gemma 4 SWA window only (`DiskKind::KvSwaWindow`) | yes | per-chunk-boundary publish spill, `state.rs`; restored through a separate seam (`state.rs`) |
| GDN recurrent+conv snapshot (`DiskKind::GdnSnapshot`) | yes | one object per snapshot position |
| DFlash2 / DSpark | no | engine pools are skipped in those modes (`lib.rs`) |

## 3. On-disk format and store (`disk.rs`)

Layout of each object (`encode_header`, `disk.rs`; `encode_object`):

```
0x00 magic "LAOF" | 0x04 version u32=1 | 0x08 kind u32 (0 GDN, 1 KV, 2 KV SWA-window)
0x0C model_tag [32] | 0x2C payload_len u64 | 0x34 payload_crc u32 (CRC32 IEEE)
0x38 token_len u32 | 0x3C tokens [u32; token_len] | payload
```

- File path: `{dir}/{gdn|kv|kvswa}/{fnv64(tokens)}_{pos}.{snap|kv|kvswa}` (`object_path`, `disk.rs`). Two spills of the same content address are deduplicated onto one id with a path refcount (`enqueue_spill`); the file is unlinked only when the last referent releases (`enqueue_unlink`).
- Model tag = FNV-1a digest of arch, GDN/FA layer counts, GDN state/conv elems, `kv_stride`, `page_size`(64), KV dtype bytes (`ModelTag::from_geometry`, `disk.rs`; call at `lib.rs`).
- Write: temp file + rename; `sync_all` per object only with `LAIATH_OFFLOAD_DURABLE=1` (`disk.rs`).
- Two spill sources: owned bytes (`enqueue_spill`; GDN, MTP-combined KV, dGPU KV) or a descriptor of live USM block slices the writer streams directly (`enqueue_spill_descriptor`, `disk.rs`; used for UMA KV, `lib.rs`). A restore of an id whose write is still pending is served from the in-memory encoded copy for owned spills, or waits (10 s cap) for the writer for descriptor spills (`disk.rs`).
- Budget: `LAIATH_NVME_OFFLOAD_BUDGET_GB` (default 64, 0 = unbounded). Before each write the writer evicts oldest-written objects (restores move an id to the back, so it is LRU by read/write) until usage plus the new object is under 90% of the budget (`writer_loop`, `disk.rs`). A budget-evicted object makes the owning entries MISS on restore; radix is not notified.
- Optional write throttle `LAIATH_SPILL_RATE_MBPS` (default 0 = off, `disk.rs`).
- Manifest `{dir}/manifest.laof`: append-only records `MFHD` (model tag), `OBJR` (object, written after the file lands), `DELR` (tombstone), `NODR` (radix node membership: tokens, entry length, mtp_filled, kv id, gdn ids) (`disk.rs`). Every append is `sync_data`'d (`disk.rs`). `rehydrate` replays it: first record must match the model tag, else the dir is treated as foreign and the manifest is deleted and restarted (`disk.rs`); objects whose file is missing are skipped; nodes naming a missing object are dropped (`replay_manifest`, `disk.rs`). A torn tail stops the replay silently. The index only ever causes a miss, never a wrong feed, because restore re-verifies the object.
- Rehydrated nodes are inserted as `Tier::OnDisk` entries (`reinsert_ondisk`, `radix.rs`) after hooks are installed; `swa_window_ids` is left empty so a rehydrated SWA-window object is not reused after restart (fail closed).

## 4. Tier state machine (`radix.rs`)

| `Tier` | GPU copy | Disk copy | Producer |
|---|---|---|---|
| `Resident` | yes | none (or GDN-only) | normal publish |
| `Backed` | yes | yes (`kv_disk_id` set) | `request_backup_node` (`radix.rs`) |
| `OnDisk` | none | yes | `demote_leaf_kv_to_disk_core`, internal-node variant, `reinsert_ondisk` |
| `Restoring` | n/a | n/a | declared, never set; restores are serialised on the driver thread and gated on `tier == OnDisk` (doc comment on the `Restoring` variant in `radix.rs`) |
| `HostResident` | none | maybe | dGPU host tier, see `hierarchical-kv.md` |

Transitions: `Resident -> Backed` by backup (GPU copy kept); `Backed -> OnDisk` by eviction (free GPU, no re-spill); `Resident -> OnDisk` by eviction with a fresh spill; `OnDisk -> Resident` by restore. A restore from disk sets `kv_disk_id = None` and releases the old object, so the restored entry is `Resident` with no disk copy (`radix.rs`), not `Backed`.

## 5. Spill triggers

### 5.1 Policies (`radix.rs`)

| Pool | Env | Default in code | Meaning |
|---|---|---|---|
| GDN | `LAIATH_GDN_SPILL_POLICY` | `WriteThrough` | spill every offered snapshot |
| KV | `LAIATH_KV_SPILL_POLICY` | `WriteThroughSelective{2}` | spill once `hit_count >= 2` |

Accepted strings: `write_back|wb`, `write_through|wt`, `selective|wts` (threshold 2), `selective:N|wts:N`; anything else yields the `SpillPolicy` default (`selective:2`), including for the GDN env (`SpillPolicy::from_env_str`, `radix.rs`). `WriteBack` spills only entries with `hit_count > 0` at eviction. A `Backed` leaf bypasses the policy at eviction (copy exists). `LAIATH_SPILL_FRESH_FINALIZE=1` additionally spills a fresh (`hit_count==0`) leaf that holds GDN snapshots when the policy declines (`radix.rs`).

CLI default overrides: `--nvme-offload-dir` sets `LAIATH_KV_SPILL_POLICY=selective:1`, `LAIATH_SPILL_FRESH_FINALIZE=1` and `LAIATH_GDN_BOUNDARY_CAP=<snapshot slots>` unless already set (`laiath-api/src/bin/laiath-api.rs:nvme_offload_dir`). Setting only the env var `LAIATH_NVME_OFFLOAD_DIR` does not apply them.

### 5.2 Backup trigger (`BackupTrigger`, `lib.rs`)

- `on_hit` (default): on a fresh request whose radix match is a `Resident` entry, `handle_open` stashes the matched node's true token path (`pending_backup_path`, `state.rs`); once that request is in a decode/spec-decode action the driver calls `request_backup` (`state.rs`), i.e. the copy runs in decode slack, not during prefill. Subject to the spill policies above.
- `always`: every published node (prefill chunk boundary, finalize) is `enqueue_backup`'d (`lib.rs`; sites `state.rs`); the driver pops one path per tick and calls `request_backup_forced`, which ignores the hit gate (`state.rs`). Queue cap `LAIATH_BACKUP_QUEUE_CAP` (default 256; overflow drops the oldest). The standalone Gemma 4 MTP path drains on a detached thread instead (`state.rs`).
- Selection: `LAIATH_BACKUP_TRIGGER` (`on_hit|onhit|hit`, `always|all`; unrecognised -> `on_hit` with a warning). With the env unset, Gemma 4 plus offload defaults to `always` (`prefers_always_backup_trigger` = `is_gemma4`, `config.rs`; `resolve_backup_trigger`, `lib.rs`).
- Gemma 4 with offload spills each chunk boundary's SWA window synchronously-triggered at publish time via `request_backup_swa_window_forced` (the write is async) (`state.rs`).

### 5.3 GDN-specific paths

- Intermediate nodes: under offload, after every prefill chunk each kept pending snapshot is spilled immediately with `spill_gdn_slot` (forced, ignores policy) and recorded in `gdn_disk_ids`; the node is a KV router with on-disk GDN and no resident GDN slots pinned (`state.rs`, `radix.rs`).
- Decode start: the resident snapshot ladder is trimmed to `LAIATH_GDN_DECODE_RESIDENT_CAP` (default 6) and the rest spilled (`state.rs`, `trim_resident_snapshots_to` `session_cache.rs`).
- Eviction of a GDN-bearing leaf spills KV and GDN together (`demote_leaf_kv_to_disk_core`); GDN pressure evicts from the `mamba_lru` chain (`evict_one_gdn_from_chain`, `radix.rs`).

## 6. Eviction and reserve

`evict_one_lru_inline` is the production KV-pressure path (`alloc_n_with_evict`): pick the victim with `RawLruPolicy` (pure LRU; `kv_evict_policy`, `radix.rs`; priority-immune entries are skipped last, `radix.rs`), then leaf -> host-tier attempt (if a host hook exists) -> `demote_leaf_kv_to_disk_inline` -> else delete; an internal node holding blocks is demoted the same way and is never deleted (`radix.rs`). `Backed` victim: free GPU blocks and slots only. `Resident` victim: policy gate, spill (KV hook then GDN hook), swap to `OnDisk` router, fire manifest hook. A declined hook (no FA backing, spill failure, policy) falls through to delete.

Under offload the pool keeps `max_concurrent * ctx_blocks` blocks free (`set_reserved_live`, `lib.rs`); after each AR finalize `enforce_kv_reserve` demotes cold leaves until the reserve is met (`state.rs`, `laiath-cache/src/cache.rs`). GDN snapshot pool defaults under offload: slots 12 (16 without), `LAIATH_GDN_SNAPSHOT_SLOTS` overrides; reserved-live `max_concurrent + 1` (`LAIATH_GDN_RESERVED_LIVE`) (`lib.rs`); KV pool cushion default 2 (`LAIATH_POOL_CUSHION`) (`lib.rs`).

## 7. Restore

1. `restore_kv_on_hit_and_rematch` runs after a radix match; if the matched entry is `OnDisk` (or `HostResident`) it restores, unlocks and re-matches (`state.rs`). On failure the entry stays `OnDisk` and the request prefills cold.
2. KV: `store.restore(id, KvObject)` verifies and returns the payload; block count is solved from payload size (size mismatch -> MISS); blocks allocated with `alloc_n_with_evict` (itself may evict/demote); for `mtp_filled` each block gets a second ref; payload scattered bit-exactly; `restore_kv_entry_on_match` swaps the entry under the node write lock, gated on `tier == OnDisk`, and releases the old `DiskId` (`state.rs`; `radix.rs`). Alloc/scatter/swap failure frees the new blocks and returns false.
3. GDN: when the selected replay snapshot position is on disk only, the engine restores it: at `max_concurrent == 1` into an unrecorded slot adopted as the live slot, otherwise into a slot recorded on the entry (`record_restored_gdn_slot`, dual-state resident+disk) (`state.rs`). Both counters `restores_ok` / `restore_misses` tick.
4. Restore is synchronous on the driver thread.

## 8. Interactions and refused combinations

| Combination | Behavior | Site |
|---|---|---|
| Gemma 4 + offload + `max_concurrent >= 2` | engine init error `ConfigUnsupported` (spill path cannot yet carry each session's SWA ring slot) | `lib.rs` |
| Gemma 4 resident SWA stager | built only when `offload_store.is_none()` | `lib.rs` |
| Full TQ KV or OSCAR KV | no KV spill (see Scope) | `lib.rs` |
| dGPU | KV copy device->host first (`slices_to_owned_host`) instead of zero-copy USM streaming | `lib.rs` |
| MTP | `mtp_filled` entries spill FA+MTP in one object | `lib.rs` |
| Cache control plane | `POST /v1/admin/cache/demote` demotes a session's paths (host first, then disk); mounted only with `--enable-admin` (off by default, no authentication; `Origin`-bearing requests refused) | `laiath-api/src/server.rs`, `laiath-engine/src/cache_session_verbs.rs` |

## 9. Config summary

| Setting | Default | Read at |
|---|---|---|
| `--nvme-offload-dir` / `LAIATH_NVME_OFFLOAD_DIR` / `LAIATH_OFFLOAD_DIR` | unset = disabled | `laiath-api.rs:nvme_offload_dir`, `lib.rs` |
| `LAIATH_NVME_OFFLOAD_BUDGET_GB` | 64 (0 = unbounded) | `disk.rs` |
| `LAIATH_GDN_SPILL_POLICY` / `LAIATH_KV_SPILL_POLICY` | `write_through` / `selective:2` | `radix.rs` |
| `LAIATH_BACKUP_TRIGGER` / `LAIATH_BACKUP_QUEUE_CAP` | `on_hit` (Gemma 4: `always`) / 256 | `lib.rs` |
| `LAIATH_SPILL_FRESH_FINALIZE` | off (CLI sets 1) | `radix.rs` |
| `LAIATH_OFFLOAD_DURABLE` | off | `disk.rs` |
| `LAIATH_SPILL_RATE_MBPS` | 0 (off) | `disk.rs` |
| `LAIATH_GDN_DECODE_RESIDENT_CAP` | 6 | `state.rs` |
| `LAIATH_OFFLOAD_TIMING` | off; prints `[laiath/offload]` timing lines | `disk.rs`, `state.rs` (many) |

## 10. Observability

- `/v1/stats` field `offload_stats` (`spills`, `spill_writes_ok`, `restores_ok`, `restore_misses`, `unlinks`, `live_on_disk`, `budget_evictions`, `bytes_on_disk`, `enabled`), sourced from `DiskBackingStore::stats` over ABI `engine_offload_snapshot` (`laiath-api/src/handlers/metrics.rs`, `disk.rs`). `enabled` is inferred from non-zero counters, so an idle enabled store reads `false` until the first spill.
- Feature trace `m1_hit_tier` / `m1_state_tier`: 4 GPU, 5 host, 6 NVMe (`laiath-engine-abi/src/lib.rs`).
- Log events: `offload_store_init`, `offload_hooks_installed`, `offload_rehydrated`, `offload_radix_reconstructed`, `kv_restore_ok`, `kv_restore_miss`, `kv_restore_size_mismatch`, `gdn_restore_ok`, `gdn_restore_miss`, `offload_write_failed`, `backup_queue_overflow` (grep-verified in `lib.rs`, `disk.rs`, `state.rs`).

## 11. Known limits

- A budget-evicted or crash-orphaned object is only discovered as a restore MISS. Orphan temp files (`*.tmp<id>`) from a crash mid-write are not swept at startup (`disk.rs` comment). A concurrent-swap manifest race can leave an unreferenced object that is reclaimed only by budget eviction (`radix.rs` comment, tracked there as G-NEW-S).
- Without `LAIATH_OFFLOAD_DURABLE=1` objects survive a process kill but not a power loss.
- Restores are single-threaded; `Restoring` is unused.
- Rehydrated nodes carry no `swa_window_ids`, so Gemma 4 SWA-window reuse across restart cold-prefills the affected boundary.
- UNVERIFIED: end-to-end behavior under TQ/OSCAR KV (derived from the hook-install gating, not run).

## 12. Tests

| Test | Scope |
|---|---|
| `laiath-cache/tests/radix_offload_hooks_test.rs`, `w2_w5_offload_redesign_test.rs`, `radix_demote_path_test.rs`, `radix_strip_gdn_manifest_test.rs`, `radix_kv_spill_wait_on_release_test.rs`, `w1_demote_pool_wedge_repro.rs` | hooks, backup/policy, demote, manifest membership |
| `laiath-engine-base/src/model/disk_backing.rs` `mod tests` (header verify, CRC, budget eviction, rehydrate, dedup races) | store |
| `laiath-engine-base/tests/offload_roundtrip_test.rs` | bit-exact GDN/KV/KV+MTP spill-restore; needs `LAIATH_TEST_GGUF_PATH` + GPU, no-op otherwise |
| `workloads/ci-profiles/Q4_K_M-RADIX-MTP-OFFLOAD.json` (`--max-concurrent 1 --max-ctx 78000 --nvme-offload-dir --pool-blocks 1400`), `Q4_K_M-RADIX-MTP-OFFLOAD-BF16.json` (`--kv-cache-dtype bf16 --pool-blocks 600`) | CI profiles |
