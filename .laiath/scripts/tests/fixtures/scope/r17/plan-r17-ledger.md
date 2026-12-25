# Plan — #1490 host-RAM KV tier (dGPU-only) + soft/hard pin modes

## 0. Scope decisions
| C1 | include -> R1 |
| C2 | include -> R2 |

## 1. R -> WP -> case ledger (written first; mirrored into task.json meta.wps by main)

| R | Requirement (derived from prd.md; prd.md itself is authoritative) | WP | Primary files | Cases |
|---|---|---|---|---|
| R1 | Prerequisite: ALL four KV pool ctors (incl. `alloc_per_layer`) device-only on DiscreteVRAM; every CPU reader of live KV (spill hook FA-full + SWA-only branches, SWA window stager) takes owned d2h on a device-only pool | WP1a, WP1b, WP3a | gpu.rs, shared_kv_backing.rs, engine-base lib.rs, swa_snapshot.rs, engine state.rs | V06, V09, V10, V11, V16 |
| R2 | `Tier::HostResident` with documented invariants; GDN stays `gdn_slot_ids`/`gdn_disk_ids` (not a Tier); host entries age down to OnDisk when the host store is full (D12) | WP2a, WP2d | laiath-cache/src/radix.rs | V02, V01 |
