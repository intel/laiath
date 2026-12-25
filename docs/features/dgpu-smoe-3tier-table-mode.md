---
feature_id: dgpu-smoe-3tier-table-mode
feature_name: dGPU SMOE 3-tier expert pool (VRAM / pinned host / SSD), device expert table, device-side substitution, opt-in next-layer prefetch
status: DONE
last_reviewed: 2026-10-26
lifecycle: CANONICAL
authority_policy: GOLDEN_REF
type: feature_spec
---

# Feature: dGPU SMOE 3-tier pool and device expert table

Code anchors are given as file and symbol names (line numbers are not pinned, as they drift). Paths are under `laiath/crates/`.
`pool` = `laiath-engine-base/src/model/expert_host_pool.rs`; `tiers` = `.../model/expert_tiers.rs`; `table` = `.../model/expert_table.rs`;
`pf` = `.../model/expert_prefetch.rs`; `moe_qwen` = `.../model/layers/moe_qwen.rs`; `ess` = `.../model/expert_ssd_store.rs`;
`lib.rs` = `laiath-engine-base/src/lib.rs`; `tier_ops` = `laiath-kernels/sycl/moe_tier_ops.cpp`.
Common offload machinery (store, enable flags, prefill arena, legacy iGPU pool) is in `docs/features/moe-expert-ssd-offload.md`.
Sub-feature status: tiers, table, substitution = DONE (on with `--ssd-moe-enable` on a dGPU); next-layer prefetch = EXPERIMENTAL (off by default).

## 1. Summary

- On a discrete GPU with offload on (Qwen MoE only), the expert pool is split into three exclusive tiers: a device-only VRAM slab of
  `N1 = max(1, floor(n_layers * n_experts * LAIATH_MOE_SSD_POOL_FRACTION))` slots (default fraction 0.6), a pinned host tier of up to `N2` slots, and the
  SSD store (canonical). A slot is one expert's `[gate|up|down]` SOA block, `S` = largest `padded_block_len` (4096-aligned).
- If the host tier can hold every expert that is not in the slab (`N2 >= n_total - N1 + 32`) and the other preconditions hold, the pool runs in
  table mode: a device array maps every (layer, expert) key to the address of its slot (VRAM or pinned host). Decode and MTP verify then never read
  the SSD or fetch per layer; a GPU kernel resolves the router's top-k into the 13 plane-pointer arrays, and a host maintenance step promotes hot
  host-tier experts into VRAM in the background. Host-tier experts are read by the GPU over PCIe in place.
- Otherwise (host tier too small, or `LAIATH_MOE_SLOT_TABLE=0`) the pool is "tiered without table": per-layer `fetch_tiered` (VRAM hit, else host-tier hit
  or SSD read into a pinned staging slot, then copy into a VRAM slot, demoting an LFRU victim into the host tier).
- Table mode runs SMOE substitution on the device (default on with `--ssd-moe-enable`): a host-tier request is replaced by a VRAM-resident expert among
  the router's ranks `k+1..16` when both logit gaps are within `alpha = 0.35`.
- Prefetch (opt-in) predicts layer L+1's experts inside layer L's router launch and a worker copies predicted host-tier experts into a ring on the copy
  engine; the layer's pointers are patched to them only if the copy has finished.
- Prefill is outside the table decision: prefill layers are assembled from the tiers (device gather) and never substitute or prefetch.

## 2. Scope

| Item | Applies when |
|---|---|
| 3-tier pool | `DiscreteVRAM` and `!is_gemma4` and offload on and `LAIATH_MOE_DGPU_TIERS != "0"` (`lib.rs`) |
| Table mode | tiered pool built, `LAIATH_MOE_SLOT_TABLE != "0"`, every layer's gate and up dtype 12, store down dtype in {12,13,14,8}, host budget ok, `coverage_full`, init fill succeeds |
| Substitution | table mode, resolved `substitution` on, decode / MTP-verify steps only (`table_smoe_substitution_active`) |
| Prefetch | table mode, `LAIATH_MOE_TABLE_PREFETCH` set to anything but `0` (or `--moe-prefetch`), decode / verify steps, target layer >= 1 |
| CPU compute of host-tier experts | separate doc; needs table mode |
| iGPU, Gemma 4, offload off, `LAIATH_MOE_DGPU_TIERS=0` | none of the above; behaviour is the legacy host pool / slot pool |

Table-off reasons printed as `[moe_tiers] table off reason=<r>`: `coverage` (no tiers, or host tier cannot hold the remainder),
`env` (`LAIATH_MOE_SLOT_TABLE=0`), `dtype`, `mtp` (the `mtp_moe` option is not none/resident/table), `host_budget`, `fill_error`.
The MTP head's MoE never goes through the store (`mtp_moe = "resident"`).

## 3. Mechanism

### 3.1 Budget and engine init order (`lib.rs`)

The pool is built before KV sizing so the slab is inside `weights_live`.

1. `slot_bytes = store_slot_bytes(store_dir)`; absent store -> `ConfigUnsupported` (`lib.rs`).
2. `prefill_arena_reserve = 2 * (arena_layer_cap + LAIATH_MOE_PREFILL_STAGING_SLOTS * S)` (default 128 staging slots, `lib.rs`); pinned prefill host
   `4 * arena_layer_cap`.
3. `dgpu_tier_budget`: `fixed = slab + weights_live + prefill_arena_reserve + 4500 MiB kv headroom` must be `<= device_cap` or `VramPoolTooLarge`.
   Host: `H = min(LAIATH_MOE_HOST_TIER_MB << 20 (default 8192), MemAvailable - host_kv(2 GiB blob store budget) - prefill_host - 4 GiB)`;
   `N2 = min(floor(H / S), n_total - N1 + 32)`; `N2 < n_experts + 1` -> `HostBelowMin` error naming `LAIATH_MOE_HOST_TIER_MB`;
   `coverage_full = (N2 >= n_total - N1 + 32)`. A request of 0 bytes yields the minimum `n_experts + 1`, not full coverage.
4. `host_budget_ok`: `N2*S + 2 pinned rings + host KV <= min(TTM pages_limit*4096 - 1 GiB, MemAvailable - 4 GiB)` (TTM limit from
   `/sys/module/ttm/parameters/pages_limit`, Linux). On failure the host tier is shrunk to fit (`host_shrunk`, `[moe_tiers] host_budget shrink`) and the table
   turns off with `coverage`/`host_budget`.
5. `init_decode_ssd_pool_tiered`: device-only slab alloc (failure message says lower `LAIATH_MOE_SSD_POOL_FRACTION`), `set_store_direct_io(true)`
   (Linux `O_DIRECT` for store reads), `HostSoaPool::new_tiered` (`pool`: slab carved into `N1` slots, host tier allocated eagerly up to `n_experts + 1`
   slots then lazily in 64-slot chunks), then `init_table`. Then CPU-expert init (`cpu_expert::init_at_table_activation`).
6. KV: `kv_budget = device_cap - weights_live - prefill_arena_reserve - 4500 MiB`; the clamp is enabled for the dGPU-tiered case; when neither
   `LAIATH_POOL_CUSHION` nor `LAIATH_POOL_BLOCKS` (>= 64) is set the KV pool auto-grows (`dgpu_kv_pool_blocks`,
   `lib.rs`): `fill = (kv_budget - gdn_pool)/fa_per_block`, `upper = (max_concurrent + gdn_slots - reserved) * ceil(max_ctx/page) + 8`,
   `bonus_cap = lower + LAIATH_MOE_KV_BONUS_MB (default 1024) / fa_per_block`; result is `lower`, `fill`, `bonus` or `upper` (printed `bound=`).
   `gdn_slots` = `LAIATH_GDN_SNAPSHOT_SLOTS` (default 16, 12 with NVMe offload), `reserved` = `LAIATH_GDN_RESERVED_LIVE` (default `max_concurrent + 1`).

### 3.2 Table mode: build

- Claims `budget.host_slots_max` host slots from the host tier (pinned, 4096-aligned) as table-owned staging slots; fewer than `n_host_keys` -> fill error -> table off.
- Allocates device-only `table[keys] u64`, `hits[keys] u32` and per-layer `cnt[2*L] u32` (substitution counters).
- Initial placement (`TableMaint::try_new`): id-order split; layer `l` gets `floor(N1/L) + (l < N1 % L)` experts (ids from 0) in VRAM, the rest in host slots.
  Every expert is read from the SSD once (`fill_table`, logged as `ssd_bytes`) into its slot.
- Optional prefetch overlay (section 3.6). Init lines: `[moe_tiers] table init entries= vram= host= ssd_bytes= fill_ms= table_bytes= mtp_moe=` and
  `[moe_tiers] table prefetch on|off p=4 slots=8 slot_bytes= source= copy= tier_engine=`.

### 3.3 Table mode: per MoE layer call

1. First streamed layer of each decode / verify forward: `table_maintain(layer)` under the pool lock.
2. Router: single or dual router launch (prefetch on) then top-k; top-k stays on the device (no host readback).
3. `table_resolve`: `laiath_moe_resolve_expert_ptrs` (base) or `..._smoe` (substitution) turns `topk_idx` into 13 pointer arrays `ptrs[p * n_total + i]`;
  a key whose table entry is 0 yields null pointers; each resolved entry increments `hits[key]`. `ptrs` is grow-only and regrown behind a device sync.
4. Optional prefetch patch, then optional CPU-expert export (other doc), then the same `*_scattered_m` gate+up+SwiGLU / down / weighted-accum kernels as the legacy path.

### 3.4 Substitution rule (device resolve; host reference `table_substitute_ref`)

For entry `i` (token `t = i / n_used`) whose table pointer is non-zero and outside `[vram_lo, vram_hi)` (host-tier):
`host_demand++`; rank the token's experts not in its top-k by (logit desc, id asc), keep `16 - n_used` candidates; let `S` = logit of the first candidate.
No substitution if `S` is non-finite or zero, or if `L_miss - S > ln(1 + 0.35)`. Otherwise scan candidates in rank order: the first one with
`S - L_c <= -ln(1 - 0.35)` whose table pointer is in VRAM replaces the entry's base pointer; the scan stops at the first candidate that fails the
`alpha_sub` bound. `TABLE_SMOE_MAX_ALPHA = 0.35`. The routing weight of the entry is unchanged. The hit counter credits the expert actually read.
Prefill never substitutes. Counters `smoe_subs` and `host_demand` are folded into the process metrics at each maintenance sync.
`LAIATH_SMOE_ENABLE=0` / `--no-smoe-substitution` disables it (misses are then read from their host slot); once a substitution fires the output is no longer
identical to the resident path.

### 3.5 Maintenance (`TableMaint`; driver)

- One call per forward. A scan is due every `LAIATH_MOE_TABLE_MAINT_EVERY` steps (default 2 on qwen4exp with maintenance overlap on, else 4; min 1). A call with no scan due and nothing pending returns immediately;
  otherwise it does one `device_sync` and then phases C, B, A in that order.
- Score: LFRU `freq / (steps - last_hit_step + 1)` (or LRU when `LAIATH_SSD_POOL_LFRU=0`).
- A (scan): read the device `hits` counters, add deltas to `freq`, pick up to `LAIATH_MOE_TABLE_PROMOTE_MAX` (default 32, cap 512) hottest host keys whose score beats the coldest
  unpinned VRAM keys; a free VRAM slot is filled directly, else the victim's bytes are copied D2H to a free host slot.
- B (next step): table entry of the victim re-pointed to its host copy, then the promotee's H2D into the vacated slot is issued.
- C (next step): wait for the copies, apply the promotee's table entry to the VRAM slot, release its host slot. Error paths roll back and count `maint_errors`.
- Prefill-heat seeding: at the end of prefill `warm_start_decode_pool_from_heat` -> `table_seed_from_heat`: per-layer prefill selection counts are rescaled to
  `64 * n_experts_used` decode-equivalent hits and added to `freq` (no recency refresh); up to `LAIATH_MOE_TABLE_SEED_MAX` (default 4096, 0 = off) host keys are queued
  and moved through the A/B/C protocol back to back. LRU mode is not seeded.
- Pins: prefill rings pin the VRAM and host slots they read; a pinned slot is never a victim and a pinned host slot's free is deferred (`deferred_pinned`).
- A CPU window in flight defers maintenance (`maint_check`), see the CPU doc.

### 3.6 Next-layer prefetch (opt-in; `pf`, `laiath-kernels/sycl/moe_prefetch.cpp`)

- Gate: `LAIATH_MOE_TABLE_PREFETCH` unset -> `TABLE_PREFETCH_DEFAULT = false`; `0` -> off; anything else -> on. `--moe-prefetch` writes `=1`
  unless the env is already set. Needs the copy engine (`raw_moe_prefetch_init`); otherwise `table prefetch off reason=no_copy_engine`.
- Prediction: `predictor_wanted` on streamed steps with a next layer: the dual router kernels (`laiath_matvec_f32w_bf16in_dual`, `laiath_matvec_f32_batched_dual`,
  `laiath_top_k_softmax_batched_dual`) compute layer L's routing and layer L+1's prediction in one launch; `Legacy` route (seq_len 1 without bf16 input) uses a separate
  predictor launch. A dual-route fallback latches prefetch off.
- Stage (`PrefetchOverlay::stage`): the engine thread records a main-queue marker and queues a job; a single worker host-selects: union of predicted keys, drop VRAM-resident or
  null-table keys, drop keys with summed predicted weight `< PREFETCH_MIN_WGT = 0.1`, rank by summed weight then key, take `<= PREFETCH_P = 4`, copy each into ring slot
  `parity*4 + rank` (ring = `2 * 4` slots of `S`, parity = target layer % 2) on the copy-engine queue, then write an 8-byte READY tag `generation<<32 | key<<1 | 1`.
  A full job FIFO skips the stage (`skipped`).
- Patch (`pf`, kernel in `moe_prefetch.cpp`): after the resolve, an entry that still points to a host slot and whose key has a READY tag of the current generation is re-pointed to the
  ring slot (counted `useful`); a PENDING tag counts `late` and the pointer is kept. The table itself is never modified.
- Latches: the first stage / patch FFI error or a drain timeout turns prefetch off for the process (`table prefetch off reason=<what>_error` / `drain_timeout`).
- Side effects while prefetch is initialised: a process-wide submission lock on Level Zero appends, and on an iGPU small device-to-host readbacks (<= 64 KiB) switch to a main-queue copy kernel
  (a dGPU uses that route by default; `gpu_runtime.cpp`; `LAIATH_READBACK_COPY_ENGINE=1` forces memcpy, `=0` forces the kernel; echo `[LAIATH] readback route=...`).
- Diagnostics: `LAIATH_MOE_PF_DIAG=1` (per-request `[moe_tiers] pf diag` line), `LAIATH_MOE_PF_ABLATE=pred|nopatch`, `LAIATH_MOE_PREFETCH_PROBE=1` (probe, syncs per layer; accuracy runs only).
- Status: off by default. There is no committed benchmark artifact in the tree, so no speed claim is made here; enable only for experiments.

### 3.7 Prefill from the tiers

With `LAIATH_MOE_PREFILL_FROM_TIERS != 0` the prefill layer image is built from the tiers instead of a whole-layer SSD read. Two routes:

- Device gather (`LAIATH_MOE_DEVICE_GATHER != 0` and the staging allocation ok): `snapshot_layer_sources` pins the layer's slots (table mode: the current table mapping; tiered mode: VRAM / host / `Ssd`),
  `plan_prefill_sources` classifies VRAM (read in place), the first `LAIATH_MOE_PREFILL_STAGING_SLOTS` (default 128; 0 = all zero-copy) non-VRAM experts as staged (H2D to staging on the copy queue,
  one layer ahead, `stage_prefill_layer_pipelined`) and the rest as zero-copy (read by the gather kernel from pinned host over PCIe); `laiath_moe_prefill_gather_soa` builds the plane-major arena on the device.
  Two rings (`PIN_RINGS = 2`) allow two layers in flight.
- Host assembly (`LAIATH_MOE_DEVICE_GATHER=0`): `assemble_prefill_layer_from_tiers` builds a host `PrefillLayerSoa` (D2H from VRAM slots, memcpy from host slots, SSD for misses) and feeds the arena.
- In tiered (non-table) mode, experts read from the SSD during prefill are inserted into free host slots only; prefill never evicts (`release_prefill_pins`). In table mode no SSD reads occur.

## 4. Eligibility and fallbacks

| Situation | Behaviour | Site |
|---|---|---|
| Table preconditions fail | `[moe_tiers] table off reason=...`; pool stays tiered, per-layer `fetch_tiered` | |
| Table on, a per-layer fetch is attempted | returns an error (every MoE entry must use the table) | |
| Layer gate/up dtype != 12 in a table-mode pool | refused at table init (`dtype`) | |
| Prefetch overlay allocation fails | table serves without prefetch (`source=alloc`) | |
| `LAIATH_MOE_TIERS_VERIFY=1` | test-only hash verification of tier fills, table shadow check, patch verify | |
| Tier copy wait fails in `begin_batch` (tiered mode) | next fetch returns the stored error | |

## 5. Lifecycle

Engine init (3.1) -> table fill (every expert read from SSD once) -> per request: prefill assembles layers from the tiers, `warm_start_decode_pool_from_heat` seeds placement ->
decode / verify: maintenance each forward, resolve per layer -> request end: `table_request_end_if_active` folds prefetch counters (drains the side queue) and prints stats
(`laiath-engine/src/state.rs`); the per-request `engine_close` also prints the cumulative table stats line (`laiath-engine/src/lib.rs`).

## 6. Interactions

- MTP verify (M rows per call) and batched decode go through the same table path; the pointer buffers and CPU-expert windows are sized for `max_concurrent * (K + 1)` rows
  (`set_seq_cap_hint`, `lib.rs`).
- Legacy host-side top-16 substitution and the legacy predictor prefetch are off in table mode (`smoe_substitution_active`; `want_pred && !table_mode`).
- `--moe-cpu-experts` requires table mode (`table_off` otherwise).
- Prefix cache / radix and KV paging are unaffected except for the KV budget formulas in 3.1.

## 7. Config

| Knob | Default | Read at |
|---|---|---|
| `LAIATH_MOE_DGPU_TIERS` | on (`=0` -> legacy pool) | |
| `LAIATH_MOE_SSD_POOL_FRACTION` | 0.6 | |
| `LAIATH_MOE_HOST_TIER_MB` | 8192 | |
| `LAIATH_MOE_SLOT_TABLE` | on (`=0` -> table off, per-layer tiered path) | |
| `LAIATH_MOE_TABLE_MAINT_EVERY`, `_PROMOTE_MAX`, `_SEED_MAX` | 2 (q4e + overlap) / 4, 32, 4096 | |
| `LAIATH_MOE_PREFILL_FROM_TIERS`, `_DEVICE_GATHER`, `_PREFILL_STAGING_SLOTS` | on, on, 128 | |
| `LAIATH_MOE_KV_BONUS_MB` | 1024 | |
| `LAIATH_SMOE_ENABLE` / `--no-smoe-substitution` | on with offload on a dGPU | `moe_offload_policy.rs` |
| `LAIATH_MOE_TABLE_PREFETCH` / `--moe-prefetch` | off | |
| `LAIATH_MOE_PF_DIAG`, `LAIATH_MOE_PF_ABLATE`, `LAIATH_MOE_PREFETCH_PROBE`, `LAIATH_MOE_TIERS_VERIFY`, `LAIATH_MOE_TIERS_SLOW_COPY_MB` | off | |
| `LAIATH_READBACK_COPY_ENGINE` | dGPU: eu; iGPU: route follows prefetch | `gpu_runtime.cpp` |

## 8. Observability

- Prometheus (`laiath-api/src/handlers/metrics.rs`): `laiath_moe_offload_enabled`, `_substitution`, `_prefill_arena`, `_info`, `_smoe_subs`, `_host_demand`, and
  `laiath_moe_offload_prefetch_{enabled,issued,useful,late,wasted,bytes}` (prefetch values are folded at request end; `skipped` and drain fields are in the JSON object but not rendered).
- stderr: `[moe_tiers] init ...`, `host_budget ...`, `host_tier_shrunk ...`, `kv device_cap=... kv_budget=...`, `kv_fill ... bound=<lower|fill|bonus|upper>`, `post_alloc device_free=... headroom=...`
  (`lib.rs`), `table init`, `table prefetch ...`, `table stats ...` (every 500 maintenance steps and at each request end; the fields are listed in the pool module),
  `pred route ...`, tiered mode `stats` (every 500 `begin_batch`) and per-prefill-chunk `prefill_chunk` / `prefill_gather` lines.

## 9. Known limits

- Qwen MoE only; table mode additionally needs Q4_K gate/up on every layer and full host coverage; otherwise tiered per-layer fetch.
- Table maintenance only reorders VRAM vs host placement; experts are never evicted to SSD while the table is on.
- Substitution changes numerics (not byte-identical to the resident path); prefetch patch and substitution interact only through the resolve output order (patch runs after resolve).
- Prefetch has two documented deferred risks in the code comments: the `moe_prefetch.cpp` I13 comment and the `st->th` race (safe while every drain caller is the engine thread) -
  UNVERIFIED beyond the comments (not re-traced here).
- No committed benchmark artifacts back any TPS claim; earlier measured numbers were removed from this doc.

## 10. Tests (all exist)

- `laiath-api/tests/moe_offload_metrics_test.rs` (`moe_offload_prefetch_gauges_rendered`), `laiath-api/src/smoe_cli.rs` (`cli_smoe_moe_prefetch_*`).
- In-file unit tests (no GPU): `expert_tiers.rs` (budget, host tier, victim choice), `expert_table.rs` (maintenance state machine with a mock IO, substitution reference, gather plan),
  `expert_prefetch.rs` (route / gate / overlay model), `expert_host_pool.rs` (tiered pool, table).
- Kernel-level tests in `laiath-kernels/tests/`: `moe_tier_ops_test.rs`, `moe_prefetch_test.rs`, `moe_prefetch_overlap.rs`, `moe_null_skip_test.rs` (GPU).

## 11. Regression guards

Guards are `cargo test` ULTs (design: `docs/harness/feature-regression-guard-design.md` section 9), each tagged `feature="dgpu-moe-3tier"` in its `#[laiath_test]` attribute (marker enum: `workloads/test_markers.yaml`). Tiers: L = CPU only, default features; G = needs the SYCL build and a GPU, no model weights; E = GPU + model.

**G/E run recipe** (from `laiath/`): put the oneAPI `bin` dirs on `PATH` (`/c/Program Files (x86)/Intel/oneAPI/2026.1/bin`, `.../compiler/2026.1/bin`, `.../ocloc/2026.1/bin`), `export LAIATH_TEST_GPU=1`, add `--offline --features sycl`, and end the test arguments with `--test-threads=1`. The tests share one device: in parallel they fail with `get_queue called with null active queue`, `AllocFailed` or `USM alloc failed`, and without `LAIATH_TEST_GPU=1` several of them print SKIP and return green. Run column = result on 2026-10-27 on an Arc 140V (integrated UMA) box at `55ebe6c05`; the dGPU branches could not run here.

| ID | Invariant | Guard (run from `laiath/`) | Tier | Run |
|---|---|---|---|---|
| DT-I1 | budget formulas (incl. the 2 GiB host KV reservation), exclusive host tier, victim choice, counters | `cargo test -p laiath-engine-base --lib expert_tiers` | L | 16 passed |
| DT-I2 | table maintenance state machine (mock IO), substitution reference, prefill gather plan | `cargo test -p laiath-engine-base --lib expert_table` | L | 19 passed (includes `table_mode_smoe_gate`, see `moe-expert-ssd-offload.md` SS-I3) |
| DT-I3 | next-layer prefetch route / gate / overlay model | `cargo test -p laiath-engine-base --lib expert_prefetch` | L | 21 passed |
| DT-I4 | tiered host pool, device table init, `table_smoe_resolve_matches_ref`, `table_mode_all_moe_entry_points` | `LAIATH_TEST_GPU=1 cargo test --offline --features sycl -p laiath-engine-base --lib -- --test-threads=1 expert_host_pool` | G | passed as part of the 87 in `moe-expert-ssd-offload.md` MO-I4 |
| DT-I5a | tier ops and prefetch kernels match references | `LAIATH_TEST_GPU=1 cargo test --offline --features sycl -p laiath-kernels --test moe_tier_ops_test --test moe_prefetch_test -- --test-threads=1` | G | 12 + 12 passed |
| DT-I5b | prefetch overlap (stall, stress, readback) | `LAIATH_TEST_GPU=1 cargo test --offline --features sycl -p laiath-kernels --test moe_prefetch_overlap -- --test-threads=1` | G | 6 passed, 2 ignored; about 20 s to 195 s depending on the run |
| DT-I5c | null-slot skip | `LAIATH_TEST_GPU=1 cargo test --offline --features sycl -p laiath-kernels --test moe_null_skip_test -- --test-threads=1` | G | 3 passed |
| DT-I6 | prefetch CLI rows (`--moe-prefetch` writes the env, env wins) | `cargo test -p laiath-api --lib cli_smoe_moe_prefetch` | L | 2 passed |

DT-I1..I3 in one command: `cargo test -p laiath-engine-base --lib -- expert_tiers expert_table expert_prefetch` (56 passed before the new test). The prefetch gauges test is MO-I5 in `moe-expert-ssd-offload.md`. Without `--test-threads=1` the kernel tests here fail (`moe_tier_ops_test` aborts with `get_queue called with null active queue`; `moe_prefetch_overlap` 5 of 8 fail).

**Run before you push, if you touch:**
- `expert_tiers.rs`, `expert_table.rs`, `expert_prefetch.rs`: DT-I1..I3 in the one command above.
- `moe_prefetch.cpp`, `moe_tier_ops` kernels (kernel-design-impl territory): DT-I5a..c.
- `lib.rs` budget section: DT-I1, plus the host-RAM tier guards in `hierarchical-kv.md` (the 2 GiB host budget constant is shared; DT-I1 builds its inputs with `host_kv_bytes = 2 GiB`, `expert_tiers.rs`, but the `lib.rs` wiring to `HOST_BLOB_STORE_BUDGET_BYTES` is not tested).
- `moe_qwen.rs` / `expert_host_pool.rs`: also `moe-expert-ssd-offload.md` MO-I4 and `smoe-cpu-expert-compute.md` CE-I1.

**q4e (qwen4exp, Qwen3.8-Flash-Next IQ2_XS) status:**
- SMOE substitution is supported behind `LAIATH_Q4E_SMOE`, default off. The substituted resolve uses the `logits_stride` kernel parameter. Substitution is not byte-identical to the resident path, so the quality check is a teacher-forced comparison, not an output-ids identity. Measured g = -4.57 % (8K -2.90 / 16K -5.05 / 32K -5.75, slots 14708, overlap 0). With `LAIATH_Q4E_SMOE=1` the table maintenance runs serially (overlap fallback reason `q4e_smoe`).
- Table prefetch is supported behind `LAIATH_MOE_TABLE_PREFETCH`, default off. Measured g = -3.25 % (8K -3.71 / 16K -2.91 / 32K -3.14, SE 0.14 / 0.09 / 0.05, slots 14708, overlap 0); on vs off output ids are identical (md5 per size). At slots 7372 with the default overlap on, turning prefetch on (which makes table maintenance serial) measured g = -1.51 % (8K -1.70 / 16K -0.83 / 32K -2.01, SE 1.41 / 0.72 / 0.13); output ids identical (md5 per size). With prefetch on, the MTP table maintenance runs serially (`LAIATH_Q4E_MAINT_OVERLAP` falls back, reason `table_prefetch`); not proven combined with `LAIATH_Q4E_SMOE=1`.
- A + B combined on q4e: not quality-gated (substitution decided first, patch re-points only the remaining host entries); the combined arm is a speed REPORT.
- CPU experts (`LAIATH_MOE_CPU_EXPERTS`): supported, default off; no speed gain expected on q4e (a primary-path trial was a no-go and the fit question is unresolved).

**Shared code hot spots:** `lib.rs`, `state.rs`, `metrics.rs`, `moe_qwen.rs`, `expert_host_pool.rs`.

**Known unguarded:**
- Substitution is not byte-identical to the resident path (section 9); `table_smoe_resolve_matches_ref` compares the device resolve with the host reference, but nothing compares substituted output with the resident path.
- The prefetch deferred risks (`moe_prefetch.cpp` I13 comment, `st->th` race, section 9) have no test.
- No cargo test covers dGPU table mode on a real model; that is a validation case. This box is an integrated-GPU box, so the dGPU-only branches (discrete platform checks in the budget path) ran only through their pure functions.

## 12. Diagnostics

Each diagnostic name below is read through `laiath_diag::diag_env!`: without `--features diagnostics` it acts unset (the code is still compiled in).

| name | line it adds |
|--|--|
| `LAIATH_Q4E_ROUND_HITS` | one `[q4e_round]` line per qwen4exp MTP round: draft / verify / tier split and per-layer hit, miss, uniq (one blocking D2H per round) |
| `LAIATH_Q4E_MTP_TRACE` | one `[q4e_mtp] win` line per verify window |
| `LAIATH_Q4E_PF_LAYER_MS` | per-layer prefill host ms, router split, evram / emiss |
| `LAIATH_Q4E_SCAN_LOG` | one `[q4e_scan]` line per phase-A scan |

Never time with `LAIATH_SSD_POOL_STATS` or kernel tracing; `LAIATH_SSD_POOL_STATS` keeps its `config` class (reclassification is a follow-up, O-POOLSTATS).
