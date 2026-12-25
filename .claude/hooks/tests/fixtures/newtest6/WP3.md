est_calls: 44

# WP3 — `Tier::HostResident` state machine, host demote core, restore swap, release paths (laiath-cache)

## Goal
Add the tier variant with invariants INV-H1..H8 (plan.md §2.1), a host demote core usable by both the reactive path (WP4) and the explicit verb, the host restore swap, and exactly-once host-blob release on every entry-drop path. No eviction wiring yet (WP4).

## Files
- `laiath/crates/laiath-cache/src/radix.rs`:
  - `Tier` (`:43-80`): `HostResident(HostKvRef)` with the INV-H1..H8 doc block; `HostKvRef`; `host_ref()`/`is_host_resident()`. Update the `PrefixMeta` "no resource handles" note (`:82-85`) to name this exception.
  - Hooks: `KvHostStageCallback`/`KvHostReleaseCallback` types next to `:775-849`; fields beside `kv_spill` (`:529`); `set_kv_host_hooks`, `set_kv_host_budget_bytes`, `has_kv_host_tier`, `host_kv_bytes`, `release_host_objects` (pattern: `release_disk_objects`/`fire_disk_release` `:1585-1610`).
  - `demote_kv_to_host_core(full_path, fire_block_release, allow_soft_pinned) -> Option<EvictedEntry>`: leaf OR internal; the source must be `Tier::Resident` with blocks; the gate is `lock_ref==0 && ref_count==0 && !is_device_pinned() && (allow_soft_pinned || !is_gpu_pinned())`. Gather unique blocks in logical order (copy the logic of `:3427-3448`); call the stage hook OUTSIDE node locks; write-lock re-check with `Arc::ptr_eq` (pattern `:3639-3645`), then swap to HostResident per INV-H1..H8 (COPY `pinned`, keep GDN, kv_bytes 0). A lost race -> release the fresh blob. Update the `kv_bytes`/`total_bytes`/`host_kv_bytes` gauges. Return the freed blocks (inline) or fire `block_release` (non-inline). Emit `radix_kv_host_demote`. Host room is a stub hook point `make_host_room` (WP4 fills it); here the core only declines when over budget.
  - `demote_path_kv_to_host(full_path) -> HostDemoteOutcome` (public verb: `find_node_at_path_no_touch` `:3200` pre-check; hard -> `Pinned`; non-inline; allow_soft_pinned = true).
  - `restore_host_kv_entry_on_match`: refactor `restore_kv_entry_node` (`:4787-4876`) into a private core parameterised by the expected source tier. The OnDisk public API/return type is unchanged. The HostResident path returns `Some(HostKvRef)` and emits `radix_kv_host_restore`. Add `path_hash` to the existing `radix_kv_restore`/`radix_kv_demote` trace events (`:4874`, `:3790`).
  - Release host blob on entry drop: `remove_leaf_inline` (`:5609`, near `:5739-5742`), `remove_leaf` (`:5960`, near `:6105-6108`), insert overwrite (near `:2762`), `release_detached_entry_refs` (`:2240`). `debug_block_ownership` (`:1397-1418`) treats HostResident as "no GPU KV".
- New `laiath/crates/laiath-cache/tests/radix_host_tier_test.rs` with fake in-memory host hooks that record staged block ids.

## Contracts
plan.md §3. `HostDemoteOutcome`, `restore_host_kv_entry_on_match` and `release_host_objects` are consumed by WP7/WP9.

## Acceptance (named tests)
`host_demote_satisfies_invariants` (INV-H1..H5,H8), `host_demote_refuses_hard_pin_allows_soft_via_verb`, `host_blob_released_exactly_once_on_{restore,remove_leaf,remove_leaf_inline,overwrite,detached}`, `restore_host_swap_resets_ref_count_keeps_pin`, `host_resident_never_fires_manifest_hook`, `no_host_hooks_means_verb_returns_no_host_tier`, `host_tier_gdn_pressure_deletes_unpinned_host_leaf`, `host_tier_gdn_pressure_keeps_soft_pinned_host_leaf`. All pre-existing laiath-cache tests pass unmodified.

## Cases
V01.

## Facts (level 2)
_(research fills: section map for demote cores `:3144-4110`, restore `:4720-4877`, remove_leaf* `:5609-6150`, insert `:2332-2790`; every `match`/`==` on `Tier` in workspace; test commands; re-estimate — likely SPLIT into WP3a (tier+hooks+release paths) / WP3b (demote core+verb+restore swap) if > 50)_
