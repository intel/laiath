---
feature_id: hierarchical-kv
feature_name: Radix-Entry KV Tiering (GPU-resident + pinned host RAM + NVMe spill/restore)
status: DONE
last_reviewed: "2026-10-26"
lifecycle: CANONICAL
authority_policy: GOLDEN_REF
type: feature_spec
---

# Radix-Entry KV Tiering (GPU / host RAM / NVMe)

Code anchors are given as file and symbol names (line numbers are not pinned, as they drift). Paths are under `laiath/crates/`.
`radix.rs` = `laiath-cache/src/radix.rs`; `lib.rs` = `laiath-engine-base/src/lib.rs`;
`state.rs` = `laiath-engine/src/state.rs`.
This doc is the capacity-lens view of the tier state machine. The NVMe protocol (file format, manifest, spill
policies, restore verification) is in `docs/features/radix-nvme-offload.md`; this doc covers the tier set and
the dGPU-only host-RAM tier.

## 1. Summary

- There is no separate hierarchical cache. Each radix `PrefixEntry` carries a `Tier` (`radix.rs`): `Resident` (GPU only), `Backed` (GPU copy plus a disk copy), `OnDisk` (GPU freed, NVMe object), `HostResident` (GPU freed, pinned host RAM blob), and `Restoring` (declared, never set). Prefix lookup in the radix tree stays the only KV-reuse mechanism; tiering only changes where an entry's bytes live.
- Under KV pool pressure the demotion order is: host tier first (dGPU only, only if the host hook is installed), then NVMe (only if NVMe offload is configured), else delete (`evict_one_lru_inline`, `radix.rs`). Victims are chosen by pure LRU (`RawLruPolicy`, `radix.rs`; `DefaultSlruPolicy` is the GDN pool's policy).
- A radix hit on a `HostResident` or `OnDisk` entry restores it into freshly allocated GPU blocks before reuse (`restore_kv_on_hit_and_rematch`, `state.rs`).
- The host tier exists only on discrete GPUs (`PlatformKind::DiscreteVRAM`); on integrated/UMA GPUs it is never constructed.
- The same radix-entry mechanism tiers GDN snapshots (`gdn_slot_ids` / `gdn_host_ids` / `gdn_disk_ids`) and Gemma 4 SWA-window objects.

## 2. Scope

| Tier | Where bytes live | Enabled when | Code |
|---|---|---|---|
| GPU (`Resident`, `Backed`) | `SharedKvBacking` blocks | always (radix enabled) | `shared_block_pool.rs` (shape/accounting), device memory owned by `laiath-engine-base` |
| Host RAM (`HostResident`) | pinned host buffers (`HostBuffer`, `malloc_host`) in `HostBlobStore` | dGPU only; the host store constructs successfully; independent of NVMe offload | `laiath-engine-base/src/model/host_blob_store.rs`, hooks `lib.rs` |
| NVMe (`OnDisk`) | files in the offload dir | `LAIATH_NVME_OFFLOAD_DIR` set | `disk_backing.rs`, `lib.rs` |

Not part of this feature: the removed session-level USM<->SSD `TieredCacheManager` (ABI v0.7 removal, `laiath-engine-abi/src/lib.rs`; `laiath-cache/src/tiered.rs` no longer exists), and the MoE expert tiers (`docs/features/dgpu-smoe-3tier-table-mode.md`), which only share the host-memory budget constant (below). Gemma 4 additionally has a resident host-RAM SWA-window stager (`SwaWindowStager`, `laiath-engine-base/src/model/swa_snapshot.rs`) built only when there is no NVMe store (`lib.rs`); it is a window cache, not a tier of the radix state machine.

## 3. Mechanism

### 3.1 Transitions (all in `radix.rs`)

| Edge | Function | Notes |
|---|---|---|
| `Resident -> Backed` | `request_backup_node` | disk copy written, GPU copy kept |
| `Resident/Backed -> HostResident` (T1) | `demote_leaf_kv_to_host_core`, internal-node variant | leaf must have `lock_ref == 0`, `ref_count == 0`, not device-only pinned, no `swa_window_ids` unless `swa_window_only`; declines if the host hook returns `None` (budget) and the caller falls through to disk |
| `Resident/Backed -> OnDisk` | `demote_leaf_kv_to_disk_core`, internal | `Backed` reuses its disk copy; `Resident` needs the spill policy to accept |
| `HostResident -> OnDisk` (T3) | `demote_coldest_host_kv_to_disk` | if the entry already has `kv_disk_id` it is a metadata flip, else the host blob is written to disk through `host_kv_to_disk` hook; refuses pinned entries (`is_pinned_at_all`) and re-checks under the write lock |
| `OnDisk -> Resident` | `restore_kv_entry_on_match` | releases the old `DiskId`; result has no disk copy |
| `HostResident -> Backed/Resident` (T2) | `restore_kv_entry_on_match_from_host` | keeps `kv_disk_id` if present (`Backed`), else `Resident`; releases the host blob |

Engine-side restore: `restore_kv_entry_from_disk` (`state.rs`) and `restore_kv_entry_from_host` (`state.rs`) fetch the payload and share `restore_kv_payload_common` (`state.rs`): solve block count from payload size, `alloc_n_with_evict`, scatter, swap, release source. `kv_restore_plan` maps tier to `(needs_restore, ReuseSrc)` (`state.rs`).

### 3.2 Host-RAM tier

- Construction: only inside the radix-hook block and only when `gpu.platform_kind == DiscreteVRAM` and an FA backing exists (`lib.rs`). `HostBlobStore::new(HOST_BLOB_STORE_BUDGET_BYTES)` returns `None` (no host tier, a warning is logged) if the budget exceeds 50% of currently available host RAM (`host_blob_store.rs` `MAX_BUDGET_FRACTION_OF_AVAILABLE`).
- Budget: fixed `HOST_BLOB_STORE_BUDGET_BYTES = 2 GiB` (`host_blob_store.rs`), not configurable by env or CLI (`git grep` finds no override). `store` returns `None` when the budget would be exceeded or the pinned allocation fails; the store has no eviction of its own.
- Host-pressure retry: when `store` declines, the spill hook asks radix to demote the coldest `HostResident` object to disk (`demote_coldest_host_kv_to_disk`; GDN: `demote_coldest_host_gdn_to_disk`) and retries once; on failure the entry falls through to the direct disk edge (`lib.rs`). The T3 write hooks are installed only when an NVMe store also exists; without one only the metadata-flip half of T3 works (`lib.rs`).
- Blob kinds: `KvObject`, `KvSwaWindow`, `GdnSnapshot` (`host_blob_store.rs`); a fetch with the wrong kind returns `None`.
- GDN: host-resident snapshots are tracked as `(pos, HostBlobId)` in `gdn_host_ids`; eviction tries host first and the disk edge only for positions the host declined, ignoring the disk write policy (`maybe_spill_gdn_host_then_disk`, `radix.rs`). A GDN restore tries the host blob first, then the disk object (`state.rs`).
- Process-local: `HostResident` entries are not reported to the manifest and do not survive restart (`radix.rs` `HostResident` variant doc, INV-H3).
- Pins: a soft pin (`PIN_GPU_RESIDENT`) allows `HostResident` but forbids `HostResident -> OnDisk`; a device-only pin (`PIN_DEVICE_ONLY`) forbids the host tier entirely (`radix.rs`). Pin API (admin routes, mounted only with `--enable-admin`; off by default because the routes change cache state and the server has no authentication; requests carrying an `Origin` header are refused): `POST /v1/admin/cache/pin` with `pin_mode: "device_only"` (`laiath-api/src/handlers/cache_session.rs`).
- The dGPU 3-tier MoE budget reserves the same 2 GiB for this tier (`lib.rs`).

### 3.3 Other entry points that demote

- Pressure path: `alloc_n_with_evict` -> `evict_one_lru_inline` (above).
- Proactive: `enforce_kv_reserve` after AR finalize, only under NVMe offload (`laiath-cache/src/cache.rs`, `state.rs`).
- Control plane: `POST /v1/admin/cache/demote` runs `demote_session` -> `demote_path_kv_to_host` per path, falling through to disk (`laiath-engine/src/cache_session_verbs.rs`, `radix.rs`); a demote worker thread drains queued demotes (`cache_session_verbs.rs`).

### 3.x dGPU KV pool placement (real device VRAM)

Landed 2026-09-17 (`e93a3644b`; the reverts of the same title are on other branches, not on `main`). Paths below were read at `55ebe6c05`.

- The bf16 FA KV pool (`SharedKvBacking`, `laiath-engine-base/src/model/shared_kv_backing.rs`) allocates each per-layer K and V buffer through `kv_alloc`, which dispatches on `gpu.platform_kind`: `IntegratedUMA` uses `gpu.alloc` (`malloc_shared`, CPU-dereferenceable); `DiscreteVRAM` uses `gpu.alloc_device_only` (`sycl::malloc_device`, `laiath-kernels/src/gpu.rs`), which is not gated by `LAIATH_USM_DEVICE_ONLY` and records the bytes under `vram_tracker::Tag::Other`. Both constructors call it (`alloc`, `alloc_per_layer`).
- `SharedKvBacking::is_shared` records the result: `true` only on `IntegratedUMA`. Any code that reads or writes KV pointers from the host must check it; on a dGPU a direct host dereference is undefined behavior and the copy has to go through `laiath_gpu_memcpy_h2d` / `_d2h`.
- Consumers that branch on `is_shared`:
  - KV spill to NVMe (`lib.rs`): on a dGPU the block slices are copied device to host first with `slices_to_owned_host` (`shared_kv_backing.rs`) and spilled as owned bytes; on UMA the writer streams the live USM slices (zero copy). This is why `radix-nvme-offload.md` lists "KV copy device->host first" for dGPU.
  - Host RAM tier demote hook (`lib.rs`): always takes the owned-copy path.
  - SWA window stager (`swa_snapshot.rs`, enqueued with `fa.is_shared` at `state.rs`): raw host read when shared, SYCL d2h copy otherwise.
- Net effect for the tier state machine: on a dGPU `Resident` bytes live in device-local VRAM, so every demotion out of `Resident` pays a device-to-host copy that UMA avoids; this is the capacity-lens reason the host-RAM tier exists only on dGPU.
- Not verified here: whether non-FA backings (TurboQuant paged KV, GDN state pool) use the same placement; this section only covers the bf16 FA pool.
- Guards: `shared_kv_backing.rs` in-file test `step4_gather_window_scatter_v2_byte_exact` reconstructs a window with `slices_to_owned_host`; it runs on the GPU it is given, so the dGPU branch is only exercised on a discrete box (needs an Arc/B-series run to confirm; no CPU-only guard pins `kv_alloc`'s platform dispatch).

## 4. Eligibility and refusals

- No host tier on `IntegratedUMA`, or with no FA backing (`lib.rs`); full TurboQuant / OSCAR KV have no bf16 FA backing and so neither host nor disk KV spill (see `radix-nvme-offload.md` Scope).
- Gemma 4 + NVMe offload + `max_concurrent >= 2` is rejected at engine init (`lib.rs`). The host-tier hooks assume slot 0 for the SWA window (`slot_base = 0`, `lib.rs`), so the same limitation applies to the SWA-window host blob path; UNVERIFIED whether the host tier alone (no NVMe) is guarded for `max_concurrent >= 2` on Gemma 4 (the init guard tests only `offload_enabled`).
- Entries with `lock_ref > 0`, live session refs, or a device-only pin are never demoted.

## 5. Observability

- Feature trace `m1_hit_tier` (KV) and `m1_state_tier` (recurrent state): `4` GPU, `5` host, `6` NVMe (`laiath-engine-abi/src/lib.rs`).
- `/v1/stats.offload_stats` covers the NVMe store only; there is no host-store counter (`laiath-api/src/handlers/metrics.rs`).
- Log events: `host_blob_store_init`, `host_blob_store_refused`, `host_blob_store_hooks_installed`, `kv_restore_host_ok`, `gdn_restore_host_miss`.

## 6. Tests (all exist)

`laiath-cache/tests/`: `radix_host_demote_test.rs`, `radix_host_restore_test.rs`, `radix_host_tier_internal_node_test.rs`, `radix_host_tier_pressure_test.rs`, `radix_wave5_gdn_host_tier_test.rs`, `radix_demote_path_test.rs`, `radix_pin_device_only_test.rs`, `radix_pin_device_only_real_pressure_test.rs`, `radix_offload_hooks_test.rs`, `pool_conservation_test.rs`, `pool_pressure_reactive_evict_test.rs`, `blockpool_atomic_refcount_concurrency.rs`, `radix_concurrency_test.rs`.
`laiath-engine/src/cache_session_verbs.rs` unit tests (host-tier demote/drain). `laiath-engine/src/state.rs` `kv_restore_plan_rows`.
Design record (not a source of truth): `docs/architecture/adr-host-kv-tier.md`.

## 7. Regression guards

Covers the host-RAM KV/GDN tier + device-only pin row and the dGPU 3-tier KV row (real-VRAM KV pool, section 3.x, plus host tier and NVMe chain). Guards are `cargo test` ULTs (design: `docs/harness/feature-regression-guard-design.md` section 9), each tagged `feature="host-kv-tier` / `kv-pool-vram"` in its `#[laiath_test]` attribute (marker enum: `workloads/test_markers.yaml`). Tiers: L = CPU only, default features; G = needs the SYCL build and a GPU, no model weights; E = GPU + model.

**G/E run recipe** (from `laiath/`): put the oneAPI `bin` dirs on `PATH` (`/c/Program Files (x86)/Intel/oneAPI/2026.1/bin`, `.../compiler/2026.1/bin`, `.../ocloc/2026.1/bin`), `export LAIATH_TEST_GPU=1`, add `--offline --features sycl`, and end the test arguments with `--test-threads=1`. The tests share one device: in parallel they fail with `get_queue called with null active queue`, `AllocFailed` or `USM alloc failed`, and without `LAIATH_TEST_GPU=1` several of them print SKIP and return green. Run column = result on 2026-10-27 on an Arc 140V (integrated UMA) box at `55ebe6c05`; the dGPU branches could not run here.

| ID | Invariant | Guard (run from `laiath/`) | Tier | Run |
|---|---|---|---|---|
| HK-I1 | host-tier demote, restore, internal-node demotion, pressure | `cargo test -p laiath-cache --test radix_host_demote_test --test radix_host_restore_test --test radix_host_tier_internal_node_test --test radix_host_tier_pressure_test` | L | 10 + 15 + 3 + 2 passed |
| HK-I2 | demotion order host -> NVMe -> delete, offload hooks | `cargo test -p laiath-cache --test radix_demote_path_test --test radix_offload_hooks_test` | L | 15 + 20 passed |
| HK-I3 | device-only and soft pins: never demoted, pressure, TTL and budget | `cargo test -p laiath-cache --test radix_pin_device_only_test --test radix_pin_device_only_real_pressure_test --test radix_pin_ttl_budget_test` | L | 10 + 3 + 11 passed |
| HK-I4 | GDN snapshots through the host tier | `cargo test -p laiath-cache --test radix_wave5_gdn_host_tier_test` | L | 15 passed |
| HK-I5 | the KV pool window gather/scatter is byte exact through `slices_to_owned_host` | `LAIATH_TEST_GPU=1 cargo test --offline --features sycl -p laiath-engine-base --lib -- --test-threads=1 step4_gather_window_scatter_v2_byte_exact` | G | 1 passed with the env var; **without `LAIATH_TEST_GPU=1` it prints a skip and returns green** (first documented here without the variable, which made the earlier "not run" row meaningless) |
| HK-I6 (new) | KV pool placement follows the platform: `is_shared == (platform == IntegratedUMA)`, and K/V bytes round-trip through `slices_to_owned_host` for every layer | `LAIATH_TEST_GPU=1 cargo test --offline --features sycl -p laiath-engine-base --lib -- --test-threads=1 kv_pool_placement_follows_platform_kind` | G | 1 passed on this UMA box (only the `IntegratedUMA` arm ran; the discrete arm needs a dGPU box); fails when the `is_shared` assignment is inverted (checked by mutation); fails instead of skipping when `LAIATH_REQUIRE_GUARDS=1` and the GPU gate is off |
| HK-I7 (new) | `HostBlobStore::new` refuses a budget above 50% of available host RAM and accepts one below it | `cargo test --offline --features sycl -p laiath-engine-base --lib new_refuses_budget_over_half_of_available_ram` | L (module is sycl-only) | 1 passed; fails when the refusal threshold is loosened (checked by mutation) |
| HK-I8 | cache session verbs: pin (incl. device-only), demote (host tier when a host hook is installed, else disk), drain order (unpin before demote), pin-budget latch and rollback, refcount neutrality; restore plan by tier (`kv_restore_plan_rows`) | `cargo test --offline -p laiath-engine --lib -- cache_session_verbs kv_restore_plan_rows` | L | 41 passed (40 session-verb tests, 23 tagged `host-kv-tier`, plus `kv_restore_plan_rows`) |

All of HK-I1..I4 in one command: `cargo test -p laiath-cache --test radix_host_demote_test --test radix_host_restore_test --test radix_host_tier_internal_node_test --test radix_host_tier_pressure_test --test radix_demote_path_test --test radix_offload_hooks_test --test radix_pin_device_only_test --test radix_pin_device_only_real_pressure_test --test radix_pin_ttl_budget_test --test radix_wave5_gdn_host_tier_test` (104 passed).

**Run before you push, if you touch:** `laiath-cache/src/radix.rs`: HK-I1..I4 and the radix guards (`radix_tree_test`). `shared_kv_backing.rs` (`kv_alloc`, `is_shared`, `slices_to_owned_host`), the KV spill hooks in `lib.rs`: HK-I5, HK-I6 (on a discrete-GPU box as well) plus HK-I2. `host_blob_store.rs` or the 2 GiB host budget constant: HK-I1, HK-I7 and the dGPU 3-tier MoE budget guard (`dgpu-smoe-3tier-table-mode.md` DT-I1).

**Shared code hot spots:** `radix.rs` (cited by radix, GDN snapshots, SWA ring, this doc, NVMe offload), `session_cache.rs`, `lib.rs`, `state.rs`.

**Known unguarded:**
- The discrete-GPU arm of `kv_alloc` (device-only allocation, `is_shared == false`) has never run in this checkout's guards; it needs a dGPU box.
- `laiath-engine/tests/radix_reuse_observability.rs` is a blocked scaffold (its body is `panic!`), so no engine-level test checks that a host-tier or radix hit replays equal to a cold prefill.
- The `lib.rs` wiring of the host KV reservation into the MoE tier budget is not tested (the budget math itself is, DT-I1).
