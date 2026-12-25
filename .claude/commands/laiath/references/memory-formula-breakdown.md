# Memory Formula — Step 2 Breakdown Equations, Step 3 Report & Honest Limits

Reference companion for `.claude/commands/laiath/memory-formula.md`.

---

## Live reserve, cache region, pin budgets (verified against code)

Two formulas feed `server.formula` fields; both are verified against current engine source:

- **`live_reserve_blocks = max_concurrent × ctx_blocks`** — `laiath-engine-base/src/lib.rs:1683-1693` (`pool.set_reserved_live(max_concurrent.max(1) * ctx_blocks)`), **gated on `if offload_enabled`** (NVMe offload on). Under non-offload configs, `reserved_live` stays `0` — report `live_reserve_blocks: 0` and skip S4 capacity check when `offload_enabled` is false. State the offload flag explicitly whenever reporting non-zero `live_reserve_blocks`.
- **soft/legacy pin budget = 10% × pool bytes** — `laiath-engine/src/cache_session_verbs.rs:52-92` (`PIN_BUDGET_PERCENT: usize = 10`, `ensure_pin_budget`); `total_pool_bytes = pool.total_blocks() * pool.block_size_bytes == kv_pool_bytes` (`lib.rs:1650-1682`). Re-check `PIN_BUDGET_PERCENT` if output diverges from a real `pin_budget_bytes` log line.

---

## Step 2 — Compute the breakdown `[AI]`

Once every parameter is resolved, compute:

```
Prefill_peak_VRAM = Weights + KV_pool + GDN_slab + MTP_arena + Scratch(chunk_size) + Baseline_other

Decode_peak_VRAM  = Prefill_peak_VRAM + gdn_transient(m) + session_overhead(m)
                    + [long-ctx verify-scratch surcharge, ~91 MB at 128K+, chunk=512]
```

`Decode_peak_VRAM` is the binding number for FIT/NO-FIT against the device's hard ceiling — always report both, flagging decode peak as OOM-binding.

### KV_pool (computed — `lib.rs:667-847`)

```
page_size    = 64
ctx_blocks   = ceil(max_ctx / page_size)
fa_blocks    = ctx_blocks                 # Gemma4 excludes SWA layers from this pool
pool_blocks  = max(64, max_concurrent * fa_blocks * cushion + 8)
               # or explicit --pool-blocks / LAIATH_POOL_BLOCKS override

fa_per_block_bytes = Σ_FA_layers(n_kv_heads * head_dim) * page_size * 2(bf16) * 2(K+V) * mtp_mul
                      # mtp_mul = 2 if mtp_on else 1

KV_pool_bytes = pool_blocks * fa_per_block_bytes
```

Gemma4 only, additive:
```
swa_slab_blocks    = ceil(sliding_window/page_size) + 1 + ceil(prefill_chunk_size/page_size) + 16
swa_resident_bytes = max_concurrent * swa_slab_blocks * Σ_SWA_layers(kv_heads*head_dim) * page_size * 2 * 2 * mtp_mul
```

Hard gate: reject if `pool_blocks * page_size < max_ctx`.

### GDN_slab (computed — `gdn_state_pool.rs:119-192`)

```
state_size  = n_v_heads * s_k * s_v                      # per layer
qkv_dim     = 2*n_qk_heads*s_k + n_v_heads*s_v
conv_elems  = qkv_dim * (conv_kernel - 1)
MB_per_slot = num_gdn_layers * (state_size + conv_elems) * 4 bytes   # f32

GDN_slab = gdn_snapshot_slots * MB_per_slot
```
Flag a warning if `cache_region = gdn_snapshot_slots - gdn_reserved_live < 1` (`gdn_reserve.rs:23-28` invariant).

### MTP_arena (measured, not parametric)

Only known precisely from a captured `vram_tracker.summary` line (e.g. Qwen3.6-35B-A3B Q4_K_M → 455.9 MB). Otherwise tag `[needs-measurement]`.

### Scratch (measured, chunk_size-dependent — two disagreeing sources)

Two empirical tables exist from PTL 32GB capacity-model work (GH issues #791/#792) and diverge above `chunk=1024` — present both when no `vram_tracker.summary` `scratch:` reading exists:

| chunk_size | #791 scratch (MB), prompt=4873 | #792 scratch (MB) |
|---|---|---|
| 512 | 166 | 166 |
| 1024 | 246 | 241 |
| 2048 | 433 | 371 |
| 4096 | 855 | 371 (marked uncertain in source) |

`chunk_size=512` is recommended for multi-session configs. Long-context decode (128K+) adds ~`+91 MB` verify-scratch surcharge at `chunk=512`.

### Baseline_other / runtime (measured, ~210–231 MB)

Read `other:` from `vram_tracker.summary` if available; otherwise report `≈210–231 MB [needs-measurement]` (#791: 210 MB; #792/`wl_capacity_model.py`: 231.1 MB).

### Decode-time transient terms (measured, m-dependent — GH #791)

| m | `gdn_transient(m)` (MB) | `session_overhead(m)` (MB) |
|---|---|---|
| 1 | 0 | 0 |
| 2 | 189 | 14 |
| 3 | 377 | 27 |
| 4 | 377 | 46 |

### GDN_slab sizing recommendations (workload guidance, GH #791)

| Scenario | `GDN_SNAPSHOT_SLOTS` | `GDN_RESERVED_LIVE` | Policy |
|---|---|---|---|
| Single-turn | `m + 1` | `m + 1` | geometric |
| Multi-turn (cache reuse needed) | `m×2 + 1` | `m + 1` | geometric |
| Deep multi-turn (10+ turns) | `m×2 + 3` | `m + 1` | recent |

---

## Step 3 — Report `[AI]`

Render one row per component tagged **[computed]**, **[measured]**, or **[needs-measurement]** with formula substitutions, reporting BOTH `Prefill_peak_VRAM` and `Decode_peak_VRAM`. Call out:
- Any gate violations (`cache_region < 1`, FA-pool floor, context overflow).
- Device hard ceiling and FIT/NO-FIT verdict against **decode peak** (never default to B390's number).
- Unmeasured terms (`+ unknown (MTP/scratch/other)` lower-bound caveat) and both #791/#792 values when `chunk_size >= 2048`.

---

## Honest limits & See also

- **Measured-only terms**: `Weights` / `MTP_arena` are only pre-measured for Qwen3.6-35B-A3B Q4_K_M; `Scratch` tables diverge above `chunk=1024`; VRAM ceiling is device/BIOS-specific; decode peak (with `gdn_transient` + `session_overhead`) is the binding OOM gate; re-read `lib.rs` before quoting defaults.
- **See also**: `workloads/ci-profiles/wl_capacity_model.py`, `skills/pipeline/laiath-memory-per-tag-tracking.md` (S-547), `skills/pipeline/laiath-uma-memory-management.md` (S-014), `laiath/crates/laiath-engine-base/src/lib.rs`, `gdn_state_pool.rs`, `gdn_reserve.rs`, `vram_tracker.rs`.
