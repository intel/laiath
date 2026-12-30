---
feature_id: smoe-cpu-expert-compute
feature_name: SMoE CPU-side expert compute for host-tier experts (dGPU 3-tier offload)
status: IN_PROGRESS
last_reviewed: 2026-10-26
lifecycle: CANONICAL
authority_policy: GOLDEN_REF
type: feature_spec
---

# Feature: CPU-side compute of host-tier experts

Symbols and file names are cited without line numbers. Paths are under `laiath/crates/`.
`cpu_expert.rs` = `laiath-engine-base/src/model/cpu_expert.rs`; `moe_qwen` = `laiath-engine-base/src/model/layers/moe_qwen.rs`;
`pool` = `laiath-engine-base/src/model/expert_host_pool.rs`; `tier_ops` = `laiath-kernels/sycl/moe_tier_ops.cpp`;
`cpu/` = `laiath-kernels/cpu/` (`cpu_expert.cpp`, `cpu_expert_pool.cpp`, `cpu_expert.h`); `kernels-rs` = `laiath-kernels/src/cpu_expert.rs`.
Status is IN_PROGRESS (experimental): implemented and unit-tested, default off, Qwen-only and limited to specific dtypes. Tier / table background:
`docs/features/dgpu-smoe-3tier-table-mode.md`.

## 1. Summary

- In dGPU table mode, experts that live in the pinned host tier are normally read by the GPU over PCIe. With this feature on, the GPU exports the layer's
  activation rows and the host-tier slot list to a pinned window, a pool of CPU worker threads computes those experts directly from the pinned host slots, and a
  combine kernel adds the result into the bf16 MoE accumulator. The GPU's own kernels skip those slots (their plane pointers are nulled).
- Opt-in: `--moe-cpu-experts` or `LAIATH_MOE_CPU_EXPERTS=1` (auto policy) / `force`. With the gate unset the engine prints `[moe_cpu] init state=off ... reason=gate_off` and no
  CPU code runs.
- Active only for decode, MTP verify and batched-decode MoE calls (`is_streaming_step`), only on layers whose gate/up dtype is Q4_K and down dtype is Q5_K or Q6_K, and only
  while the auto policy has the path on (host-lookup fraction `q >= 0.05`, off below `0.035`). Prefill stays on the PCIe path.
- The result per token is a fixed-order f32 sum, independent of M and of worker count, so M=1 and M=3 rows are bit-identical for the same residency.
- Failure handling is latch-off: a join timeout (2 s), an abandoned window or an invalid window turns the path off for the process; later layers take the PCIe path.
- Qwen3.6: no performance number is claimed here; earlier measured ladders are not reproduced here.
- qwen4moe (Qwen4-35B-A3B) AR decode (m=1) on the streaming tiered pool is supported with the same knobs, default off; see section 12.

## 2. Scope

| Item | Value |
|---|---|
| Platform | dGPU in table mode (`table_active`) with AVX2 + FMA + F16C + AVX-VNNI on the host (`isa_ok`, `kernels-rs:125`) |
| Model | Qwen MoE with Q4_K gate/up, Q5_K (13) or Q6_K (14) down (`layer_eligible`, `cpu_expert.rs`) |
| Phases | decode, MTP verify, batched decode (`is_streaming_step`); not prefill |
| Rows per window | `seq_len` rows up to `seq_cap = max(8, max_concurrent * (K + 1))`, grown only when idle (`cpu_expert.rs`); the pool handles up to `CPUEXP_MAXM = 128` rows per expert call |
| Not covered | iGPU, no table, Gemma 4, other dtypes (those layers keep PCIe), hybrid CPU+PCIe split of one expert |

## 3. Mechanism

### 3.1 One layer call (`moe_qwen`)

1. The table-mode branch resolves the top-k into 13 plane-pointer arrays (dGPU doc, 3.3), applies the optional prefetch patch, then, if `is_streaming_step`, `n_planes > 0`, down dtype is 13 or 14
   and `rt.cpu.layer_active(layer)`, calls `begin_window`.
2. `begin_window` (`cpu_expert.rs`): regrow buffers if needed and idle; allocate window `seq` (`CpuExpert::begin`, parity `seq & 1`); write the host-owned header fields
   (`seq_len, hidden, ff, down_dtype, numerics, cap_slots`); enqueue `laiath_moe_cpu_export` on the main queue; arm the pool (`pool_arm`) with both parity buffers. Any refusal before the export
   is enqueued returns `None` and the layer takes the PCIe path.
3. Export kernel: one work-group copies the f32 activation rows `x` (`seq_len * hidden`) to the pinned window with whole-64-byte non-temporal stores, then walks all
   `n_total = seq_len * n_used` slots in ascending index and selects those whose plane-0 pointer is non-zero and lies outside both the VRAM slab and the prefetch ring. For each selected slot it writes a
   120-byte record `{tok, j, expert, weight, planes[13]}` and sets that slot's 13 pointers in the resolved arrays to 0. It then writes `n_slots`, fences at system scope, and writes `seq` last.
   The slot selection therefore excludes VRAM-resident experts, substituted experts (they point into VRAM) and prefetch-patched slots (they point into the ring).
4. The GPU gate/up/down scattered kernels run as usual; a null-pointer slot writes exactly 0.0 to its output row (`laiath-kernels/sycl/esimd_moe_batched.cpp`).
5. After the streaming shared expert is enqueued, `join_wait` spins (bounded by `JOIN_TIMEOUT = 2 s`) for the pool's `done_seq`, validates `n_slots` / `n_rows`, and `combine`
   (`laiath_moe_cpu_combine`) enqueues `accum_bf16 = bf16_rne(f32(accum_bf16) + y)` when `n_slots > 0`.

### 3.2 CPU worker pool (`cpu/cpu_expert_pool.cpp`, `cpu/cpu_expert.cpp`)

- `laiath_cpu_expert_pool_start(cpus, n, numerics)`: one `std::thread` per listed CPU, pinned and verified by reading the affinity back; workers spin on `desc[seq & 1]->seq == expected` and park after 5 ms without
  an armed window. Worker 0 is the leader: it groups the window's slots by expert id (first appearance), then all workers run row-block phases separated by barriers: quantise rows, gate/up row blocks
  (32 rows/unit), SwiGLU (+requantise), down row blocks (128 rows/unit), y reduction (128 rows/unit); the leader stores `res->done_seq` with release semantics at the end.
- Math (`cpu_expert.cpp`): the experts' K-quant SOA planes are read in place. int8 numerics (default): the activation is quantised per 256-block to Q8_K and dotted with AVX-VNNI; f32 numerics keep f32 activations.
  `y[t] = sum over the token's slots, ascending j, of weight_j * down_j(swiglu(gate_j x_t, up_j x_t))` using an explicit FMA (`cpuexp_accum`); reductions are independent of M and of the worker count.
- `desc->numerics` selects the math per window; the `start` argument is only validated. A window with an invalid descriptor is rejected after the export has already nulled its slots, which latches the path off
  (`invalid_window`, `cpu_expert.rs`).

### 3.3 Init (`init_at_table_activation`, `cpu_expert.rs`; called from `lib.rs` and `weights.rs`)

Decision order (`init_decision`, `cpu_expert.rs`) with the echo `reason=`: malformed gate value -> `bad_value`; gate off -> `gate_off`; malformed NUMERICS / CPUS / DIAG -> `bad_value`; table not active (including iGPU / no pool) -> `table_off`;
no AVX-VNNI -> `no_avxvnni`; pool start failure (or empty CPU list, or window buffer allocation failure) -> `pool_start`. Printed once per boot:
`[moe_cpu] init state= source= mode=<auto|force> numerics= workers= cpus= bound= isa=avxvnni q_on= q_off= diag= reason=`.
Window buffers (pinned, two parities) are sized from `set_seq_cap_hint(seq_cap_for(max_concurrent, MTP draft K))` (`lib.rs`).

### 3.4 Auto policy (`Policy`, `cpu_expert.rs`)

`q = d_host_reads / (d_host_reads + d_vram_reads)` from the device `hits` deltas of a table scan step. Deltas are pooled until `POLICY_WINDOW_LOOKUPS = 20480` lookups; then `q >= Q_ON (0.05)` -> on,
`q < Q_OFF (0.035)` -> off, otherwise keep the latched state; a state change needs `POLICY_DWELL = 2` evaluations since the last change and takes effect at the next forward boundary
(`forward_boundary` -> `[moe_cpu] policy state=on|off q= folds= step=`). `force` starts on and ignores evaluations. Auto starts off.

### 3.5 Maintenance interaction (`pool`, `cpu_expert.rs`)

- Idle rule: while a window is armed and not done, `table_maintain`, `table_seed_from_heat` and `release_prefill_pins` do not change table pointers or host slots (counted `maint_deferred_busy`).
- Drain: when a maintenance step submitted a tier H2D and the policy state before or after the step is on (and `diag != nodrain`), the tier copy queue is waited at the end of `table_maintain` so no maintenance
  DMA overlaps a CPU window (`drain_decision`; failure latches off with `drain_failed`).
- Promotion is unchanged: a VRAM-resident expert needs neither CPU work nor PCIe.

### 3.6 Diagnostics

`LAIATH_MOE_CPU_EXPERTS_DIAG`: `sync` (export and join with 0 slots, floor measurement), `nodrain` (skip the drain), `verify` (shadow-compare a sampled window - the first, then every 16th - against the GPU kernels run on the pre-export
pointers; bound `4e-2 + 6e-3 * a_over_g`, `cpu_expert.rs`).

Deadline-miss dump: when the join bound passes, `CpuWindow::join` (site `cpu_expert.join`) and the `Drop` of an unjoined
window (site `cpu_expert.drop`) print, before `latch_off`, a `[laiath] DEADLINE-MISS site=<site> pid=<pid> ...` line and a
`[laiath] MOMENT site=<site> ...` block (`MOMENT-ROW` lines, `MOMENT-END`) built by `moment::deadline_miss`
(`laiath-engine-base/src/moment.rs`): a leader row `seq= waited_ms= done_seq= armed_seq= timeout_ms=` and one row per pool
worker `w=<i> phase=<name> seq= in_phase_ms= cpu=<bound>` (the worker phases come from `DoneProbe::phases`, which reads
`laiath_cpu_expert_pool_phases`; no pool or no `sycl` gives `status=failed reason=pool-not-started|no-phases` instead of rows).
The spill-wait timeout in `model/disk_backing.rs` (`disk_backing.spill_wait`) prints the same block with the awaited id and the
writing ids. The dump changes no deadline, latch or fallback. A new deadline or join site must call `moment::deadline_miss(site,
detail, rows_fn)` where it decides the deadline was missed, so a hang leaves what each party was doing at that moment.

## 4. Eligibility and fallbacks

| Condition | Effect |
|---|---|
| Gate off / table off / no AVX-VNNI / pool start failure / bad knob | `[moe_cpu] init state=off reason=...`, no CPU code runs |
| Layer dtype not (Q4_K, Q4_K, Q5_K or Q6_K) | that layer stays on the PCIe path |
| Policy off (auto) | all layers PCIe until `q >= 0.05` over a 20480-lookup window |
| Window buffers too small and path busy | PCIe for that call (`begin_window` returns `None`) |
| Previous window still running or latched off | PCIe for that call |
| Join timeout (2 s) | `latched off reason=join_timeout`, an error is returned to the caller |
| Window dropped without join (early `?`) | guard waits, never combines, latches off `abandoned` |
| Pool rejected a window (slots were exported but `n_rows != seq_len`; the pool rejects `hidden`/`ff` that are not multiples of 256, a down dtype other than 13/14, bad numerics, `n_slots > cap_slots`, or a slot token index >= `seq_len`, `cpu_expert_pool.cpp`) | latches off `invalid_window`, error returned |
| Buffer regrow failure | latches off `regrow_failed` |

## 5. Lifecycle

Process-wide `CpuRt` set once at table activation (`RT: OnceLock`, `cpu_expert.rs`); workers live for the process. Per layer call: begin -> export -> GPU kernels -> shared expert -> join -> combine -> stats record.
Request end and close print the `[moe_cpu] stats` line (`print_lines`, called from the weights module).

## 6. Interactions

- Requires table mode; it is ignored (off, `table_off`) without it. Works with substitution on or off and with prefetch on or off; prefetch ring slots and substituted slots stay on the GPU (selection rule in 3.1).
- Output equals the PCIe path only up to quantisation: int8 numerics are a different rounding than the GPU's bf16 path, and which expert runs where depends on residency, so token equality with the PCIe path is not a goal.
  The f32 flag (`--moe-cpu-experts-f32`) removes the activation quantisation error.
- MTP verify (3 rows per window at K=2) and batched decode are covered by the same window layout.

## 7. Config

| Knob | Values / default | Read at |
|---|---|---|
| `LAIATH_MOE_CPU_EXPERTS` | unset/`0`/`off` = off; `1`/`on`/`auto` = auto policy; `force` = on, policy bypassed; anything else = off with a `[moe_cpu] warn unknown` echo | `cpu_expert.rs` |
| `--moe-cpu-experts` | writes `LAIATH_MOE_CPU_EXPERTS=1` unless the env is set | `laiath-api/src/smoe_cli.rs` |
| `LAIATH_MOE_CPU_EXPERTS_NUMERICS` / `--moe-cpu-experts-f32` | `int8` (default) or `f32`; the flag alone does not enable the path | `cpu_expert.rs`, `smoe_cli.rs` |
| `LAIATH_MOE_CPU_EXPERTS_CPUS` | CPU list like `0-3,8`; default: Linux hybrid -> first 4 of `/sys/devices/cpu_atom/cpus`; otherwise the last 4 logical CPUs (never CPU 0) | `cpu_expert.rs`, |
| `LAIATH_MOE_CPU_EXPERTS_DIAG` | `none` (default) / `sync` / `nodrain` / `verify` / `nocombine` (qwen4moe: run the CPU windows but skip the combine; diagnostic only, counted as `combine_skipped`) | `cpu_expert.rs` |
| `LAIATH_MOE_CPU_EXPERTS_PROMOTE_AFTER` | unset/`0` = off (default); 2..=64 = promote a CPU-served host key on its Nth host hit (qwen4moe, section 15); `1` or other = `[moe_cpu] warn unknown` echo and the whole CPU-expert runtime refused | `expert_ssd_store.rs`, `cpu_expert.rs` |
| `LAIATH_MOE_TABLE_*`, `LAIATH_MOE_DGPU_TIERS`, `LAIATH_MOE_HOST_TIER_MB` | table / tier prerequisites | dGPU doc |

Compile-time constants: `Q_ON 0.05`, `Q_OFF 0.035`, `POLICY_DWELL 2`, `POLICY_WINDOW_LOOKUPS 20480`, `JOIN_TIMEOUT 2 s`.

## 8. Observability

`/v1/metrics` carries the `[moe_cpu] stats` counters as `laiath_moe_cpu_*` (experts by device, windows, combines, timeouts, abandoned, median CPU time per expert, windows by row count) and the `[moe_cpu] hot` reuse counters as `laiath_moe_reuse_episodes`, `laiath_moe_reuse_gap_total`, `laiath_moe_reuse_closed_total` and `laiath_moe_hot_gate_promotions_total`. They update when the line prints (request end), not mid-request. The other lines below go to stderr only.

- `[moe_cpu] init ...` (3.3), `[moe_cpu] policy state=... q=... folds=... step=...`, `[moe_cpu] latched off reason=<join_timeout|abandoned|invalid_window|regrow_failed|drain_failed>`,
  `[moe_cpu] warn ...`, `[moe_cpu] export refused rc=...`.
- `[moe_cpu] stats windows= experts_cpu= experts_gpu= combines= combine_skipped= join_timeouts= abandoned= maint_drains= maint_overlap= maint_deferred_busy= cpu_us_med= cpu_us_m1= maint_ratio= pf_ratio= rows_hist= staged_to_cpu=`
  (`cpu_expert.rs`; `staged_to_cpu` counts exported slots that point into the VRAM slab or prefetch ring and must stay 0).
- `[moe_cpu] verify calls= seq_lens= rel_l2_max= a_over_g_max= fails=` (diag=verify only).

## 9. Known limits

- Default off; no code path enables it automatically.
- Qwen3.6-style dtypes only (Q4_K gate/up with Q5_K / Q6_K down). Other layers and models silently keep the PCIe path.
- Needs an AVX-VNNI host (CPUID leaf 7 sub-leaf 1 bit 4, read directly because the pinned rustc does not accept the feature name, `kernels-rs:125-135`).
- A timeout, abandoned or invalid window disables the path for the rest of the process.
- The 2 s join bound and the per-layer join mean each CPU-handled layer adds a host synchronisation; whether this wins depends on the live host-lookup fraction (the reason for the auto policy). No committed measurement backs a
  specific crossover; the thresholds are constants in `cpu_expert.rs`.
- UNVERIFIED: Windows behaviour of the worker pool (code contains `_WIN32` affinity branches; no test or run evidence was found for this feature on Windows).

## 10. Tests (all exist)

- `cpu_expert.rs` in-file: `cpu_knob_parse_matrix`, `cpu_init_decision_matrix`, `cpu_policy_transition_matrix`, `cpu_policy_window_rows`, `cpu_window_parity_rows`, `cpu_maint_requires_idle`, `cpu_abandon_window_rows`,
  `cpu_join_timeout_latches_off`, `cpu_stats_accounting` (no GPU).
- `laiath-kernels/tests/cpu_expert_test.rs` (`cpu_expert_accuracy_vs_f64`: bounds 3e-2 int8 / 1e-5 f32 relative L2; `cpu_expert_m_invariance`, `cpu_desc_layout`), `cpu_expert_pool_test.rs`
  (`cpu_pool_window_weights`, `_park_wake`, `_affinity`, `_stuck_worker_timeout`, `_invariance`, `cpu_pinned_read`), `moe_cpu_expert_test.rs` (`cpu_export_selection_matrix`, `cpu_combine_exact`, `cpu_vs_gpu_per_expert`,
  `layer_emu_vs_gpu_only`, `layer_emu_rotating_cases_vs_gpu_only`, `cpu_race_parity_reuse`; GPU), `moe_null_skip_test.rs` (GPU null-slot skip).
- CLI mapping: `laiath-api/src/smoe_cli.rs` (`cli_smoe_cpu_experts_*`).
- qwen4moe (`laiath-engine-base/src/model/forward/qwen4moe_moe_offload.rs`, GPU): `cpu_split_matches_gpu_only_q4k` (CPU split vs GPU-only with the shipped verify metric, eligible and ineligible bands, D4 demotion phase, real-slot
  drop positive control), `cpu_split_fallback_matches_gpu_only` (held window and latched-off fall back bit-equal), `offload_arm_bitequal_resident_per_band` (knobs unset: bit-equal to resident); all V03 of the
  task. `laiath-kernels/tests/moe_null_skip_test.rs` is the null-slot skip row.

## 11. Regression guards

Guards are `cargo test` ULTs (design: `docs/harness/feature-regression-guard-design.md` section 9), each tagged `feature="cpu-expert"` in its `#[laiath_test]` attribute (marker enum: `workloads/test_markers.yaml`). Tiers: L = CPU only, default features; G = needs the SYCL build and a GPU, no model weights; E = GPU + model.

**G/E run recipe** (from `laiath/`): put the oneAPI `bin` dirs on `PATH` (`/c/Program Files (x86)/Intel/oneAPI/2026.1/bin`, `.../compiler/2026.1/bin`, `.../ocloc/2026.1/bin`), `export LAIATH_TEST_GPU=1`, add `--offline --features sycl`, and end the test arguments with `--test-threads=1`. The tests share one device: in parallel they fail with `get_queue called with null active queue`, `AllocFailed` or `USM alloc failed`, and without `LAIATH_TEST_GPU=1` several of them print SKIP and return green. Run column = result on 2026-10-27 on an Arc 140V (integrated UMA) box at `55ebe6c05`; the dGPU branches could not run here.

| ID | Invariant | Guard (run from `laiath/`) | Tier | Run |
|---|---|---|---|---|
| CE-I1 | knob parse matrix, init decision, policy transitions, window rows, parity rows, maintenance only when idle, abandon rows, join-timeout latch, stats accounting | `cargo test -p laiath-engine-base --lib model::cpu_expert` | L | 10 passed |
| CE-I2 | CLI mapping: `--moe-cpu-experts`, f32 numerics, env wins | `cargo test -p laiath-api --lib cli_smoe_cpu_experts` | L | 3 passed |
| CE-I3a | CPU expert accuracy vs f64 (3e-2 int8 / 1e-5 f32 relative L2), M-invariance, descriptor layout | `LAIATH_TEST_GPU=1 cargo test --offline --features sycl -p laiath-kernels --test cpu_expert_test -- --test-threads=1` | G | 3 passed |
| CE-I3b | pool window weights, park/wake, affinity, stuck-worker timeout, invariance, pinned read | `LAIATH_TEST_GPU=1 cargo test --offline --features sycl -p laiath-kernels --test cpu_expert_pool_test -- --test-threads=1` | G | 6 passed (4 of 6 fail without `--test-threads=1`) |
| CE-I4 | export selection, exact combine, CPU vs GPU per expert, layer emulation vs GPU-only, M=3 vs 3xM=1 bit-exact, race parity | `LAIATH_TEST_GPU=1 cargo test --offline --features sycl -p laiath-kernels --test moe_cpu_expert_test -- --test-threads=1` | G | 7 passed in 12 s, including every `layer_emu_*`; the known export-ordering flake (GPU export data lands after the sequence) did not show in this run, so a one-off failure there should be re-run before it is called a regression (6 of 7 fail without `--test-threads=1`) |
| CE-I5 | null-slot skip | `LAIATH_TEST_GPU=1 cargo test --offline --features sycl -p laiath-kernels --test moe_null_skip_test -- --test-threads=1` | G | 3 passed (shared with the dGPU 3-tier feature) |

**Run before you push, if you touch:** `cpu_expert.rs`: CE-I1, CE-I2. The CPU worker pool or CPU kernels (`kernels-rs`): CE-I3a, CE-I3b, CE-I4 (the feature needs an AVX-VNNI host, section 9). `moe_qwen.rs` export/combine, `expert_host_pool.rs`: CE-I4 plus `dgpu-smoe-3tier-table-mode.md` DT-I1..I3.

**Shared code hot spots:** `lib.rs` (init decision), `moe_qwen.rs`, `expert_host_pool.rs`.

**Known unguarded:** a timeout / abandoned / invalid window disabling the path for the rest of the process is covered at the policy level (CE-I1) and by `cpu_pool_stuck_worker_timeout` (CE-I3b) but not against a stuck worker on a real model; CE-I3b passes on Windows; whether it reaches the `_WIN32` affinity branch was not checked.

## 12. qwen4moe (Qwen4-35B-A3B) AR decode

Code: `qwen4moe_moe_offload.rs` `moe_offload` (split hook), `cpu_expert.rs` `begin_window_host`, `expert_host_pool.rs` `fetch_split_for_cpu`.

- Activation: the qwen4moe streaming tiered pool reports `stream_ok`, so init succeeds without a Qwen3.6 table (`CpuMode::Stream`); the knobs are the same and the default is off.
- Eligible bands: layers 8-31 (Q4_K gate/up with Q5_K down). Layers 0-7 (IQ4_XS) and 32-39 (Q5_K gate/up, Q6_K down) stay on the PCIe path.
- Phase: AR decode only (m=1). Prefill stays on PCIe; the MTP verify rows are covered in section 13.
- Forced host-tier recipe (B70): `LAIATH_MOE_SSD_ENABLE=1`, `LAIATH_MOE_SSD_POOL_FRACTION=0.25`, `LAIATH_MOE_HOST_TIER_MB=8192`, `LAIATH_SMOE_ENABLE=0`, `ONEAPI_DEVICE_SELECTOR=level_zero:0`,
  `--max-concurrent 1 --max-ctx 16384 --no-mtp`; the ON arm adds `LAIATH_MOE_CPU_EXPERTS=force`.
- Measured, B70 (Ultra 5 245K host), Qwen4-35B-A3B UD-Q4_K_M, AR decode m=1, host tier 8192 MB, pool fraction 0.25, force:
  Headline, warm page cache (both GGUF shards, 35.2 GB, pre-read before every boot; every boot starts warm):
  - B70 AR decode, CPU experts OFF: 43.13 tok/s
  - B70 AR decode, CPU experts ON (force): 47.49 tok/s
  - Result (`TPS_AB off=43.13 on=47.49 ratio=1.0617 spread_max=0.0240 valid=1 short=0 host_tier_mb=8192 pool_fraction=0.25 on_windows=53480 combines_eq_windows=1 combine_skipped=0 abandoned=0 join_timeouts=0 cpu_share=0.347083 leak=0`).
  - Per prompt (mean of 2 boots each, off / on, ratio): prompt 1 50.00 / 50.87 (1.017), prompt 2 34.85 / 37.00 (1.062), prompt 3 43.13 / 47.49 (1.101). The headline off and on figures are each a median over the 3 prompts (both prompt 3), and the ratio 1.0617 is the median of the per-prompt ratios (prompt 2); the pair is not the basis of the ratio.
  - Page-cache state: both shards (35.2 GB) are read before every boot, so every boot starts warm, but the measured PLE mmap wait still differs by boot (off1 207 ms, on1 284 ms, on2 802 ms, off2 102 ms over the 3 measured requests); the cause is not identified. on2's per-prompt rates are within 2.4 % of on1's (50.26 / 51.48, 37.42 / 36.58, 47.75 / 47.23: -2.4 %, +2.3 %, +1.1 %; boot spread 0.024), so the longer wait shows no matching tok/s drop; on2's prompt 2 and 3 rates (37.42, 47.75) are the highest of the four boots.
  - Result: warm ratio 1.0617, about +6.2% for this workload only: 3 short open-ended chat prompts, 256 decode tokens per request, --max-ctx 16384, warm page cache, host tier 8192 MB, pool fraction 0.25, forced on; at the 4k fill point below the same recipe shows no gain; on a cold page cache the PLE rows and the cold expert tier wait on disk reads (PLE wait 205-498 ms per request on the first boot, which pre-read nothing). This is AR decode m=1 only (the MTP numbers are in section 13), and no speedup is claimed beyond the warm ratio.
  - Secondary, cold page cache (four sequential boots, no page-cache pre-read; PLE wait not printed by that record): off 38.39 tok/s, on 37.79 tok/s (ratio 0.9843).
  - 4k fill point (same host tier 8192 MB, pool fraction 0.25 and forced-on recipe, but --max-ctx 4096, about 3325-token fill prompts, 512 decode tokens per request, boot order on1, off1, off2, on2, request 0 of each boot discarded: off 59.20 / on 57.15 tok/s, ratio 0.9901 (per-seed 0.9955, 0.9218, 0.9901; median of medians 0.9653), spread_max 0.0288, resolvable=0 (a ratio is resolvable only when spread_max <= |ratio - 1| / 2). This is not a gain and not a proven loss. The discarded first request of each boot decoded 37.24 / 37.80 tok/s with CPU experts forced on against 47.53 / 47.53 tok/s off, about 21 % slower.
  - Later runs of the same qwen4moe cases on the same commit (run-to-run variation; the older numbers above are kept): V13 `TPS_AB off=44.37 on=48.34 ratio=1.0894 spread_max=0.0788`, next to the 1.0617 run above; V19 4k `Q4P_AB point=4k off=58.62 on=56.94 ratio=0.9805 spread_max=0.0467 valid=1 resolvable=0`, next to the 0.9901 run above. The V13 headline recipe ratio therefore varies between 1.06 and 1.09 across runs, and the headline stays scoped to its recipe (warm page cache, 3 short prompts, forced on). The 4k point stays "no resolvable gain" in both runs (resolvable=0).

## 13. qwen4moe MTP (verify rows m 2..5)

Code: `qwen4moe_moe_offload.rs` (`cpu_split_verify_rows_q4k`), `laiath/crates/laiath-engine-base/src/model/mtp_qwen4moe_policy.rs`.

- qwen4moe scope: the CPU split runs in AR decode (section 12, m=1) and in MTP verify rows m 2..5 (the same eligible bands 8-31). The MTP draft (block 40) stays resident and is never CPU-computed. Prefill stays on PCIe.
- qwen4moe observability: the `[q4m_mtp] done ...` line carries a per-position accept histogram field `accept_hist=` (index = accepted draft tokens in a round).
- qwen4moe lossless check: `MTP_LOSSLESS prompts=6 equal=6 nonempty=6` (CPU experts ON output equals OFF on the 6 judged prompts; prompt 7 is excluded from the 6) and `MTP_ACCEPT_AB ... ratio_min=0.9950 plausible=1`.
- qwen4moe MTP tok/s recipe: forced host tier of section 10 (`LAIATH_MOE_CPU_EXPERTS=force` on the ON arm) at pool fraction 0.25, host tier 8192 MB, MTP K 2, 3 open-ended prompts x 256 tokens, no EOS mask. The statistic is a per-boot median of 3 repeats per prompt (9 requests per boot).
- qwen4moe MTP result (ONE run, 36 `MTP_TPS_REQ` lines): `MTP_TPS_AB off=47.90 on=51.02 ratio=1.0563 spread_max=0.0456 valid=1 resolvable=0 short=0 host_tier_mb=8192 pool_fraction=0.25 on_windows=67292 rows_hist_max=3 accept_len_off=1.9615 accept_len_on=1.9351 round_ratio=1.0510 ple_wait_on_off=3.6556 cpu_share_per_distinct_expert=0.351365 leak=0 reps=3 counters_equal=1 rep_spread_max=0.3072`.
  - Per-prompt ratios: `MTP_TPS_PROMPT_RATIOS ratios=1.0652,0.9892,1.0563 min=0.9892 max=1.0652 mixed=1`, so the sign is mixed per prompt (one prompt below 1.0).
  - Counters: `MTP_TPS_COUNTERS off_host_hits=138091,138091 off_demotions=156764,156764 on_host_hits=32115,32115 on_demotions=53583,53583 accepted_equal=1 counters_equal=1`.
  - Reading: resolvable=0 (the boot spread 0.0456 exceeds |ratio - 1| / 2), so this is no gain and no proven loss; no percent gain is claimed. `off=` and `on=` are medians of arm means over different prompts and are not divided into a gain.
  - Accept length per arm: OFF 1.9615, ON 1.9351; `round_ratio=1.0510` is ms per MTP round OFF / ON; `ple_wait_on_off=3.6556` is the PLE mmap wait ON / OFF, so part of the tok/s ratio can be page-cache stall rather than the CPU split. `cpu_share_per_distinct_expert` is counted per distinct expert at m > 1 and is not comparable with the AR `cpu_share` of section 12.
  - Warm-up: repeat 1 is the slowest request in every boot of both arms; `rep_spread_max=0.3072` is that warm-up effect, not per-request noise.
  - Run-to-run variation: two earlier V23 runs of the same commit gave per-prompt ratios 0.942 / 1.111 / 1.068 (run stamp 20261217T065024Z) and a spread judged invalid at 0.1553 under the older one-request statistic (run stamp 20261217T075144Z). This section quotes one run and claims no stable absolute tok/s or ratio for qwen4moe MTP.

## 14. qwen4moe MTP vs AR with CPU experts ON (S2/perf)

Question: with the CPU split forced on in both arms, does MTP decode (K 2) beat AR decode (`--no-mtp`) on the same prompts?

- Recipe (stated once): forced host tier of section 10 (pool fraction 0.25, host tier 8192 MB), `LAIATH_MOE_CPU_EXPERTS=force` in both arms, K 2, N 1, 3 TPS prompts x 3 reps x 256 tokens, no EOS mask, boots ar1, mtp1, mtp2, ar2.
- V31 (one run; it FAILed with exit 1, so no second pass was issued):
  - `SPEC_SPEEDUP_ORDER boots=ar1,mtp1,mtp2,ar2 warmup_ok=1`
  - `SPEC_SPEEDUP_DETAIL ar=54.69 mtp=50.57 ratio=0.9364 spread_max=0.0495 valid=1 speedup_gt1=0 resolvable=0`
  - `SPEC_SPEEDUP_PROMPT_RATIOS ratios=0.9245,0.9364,0.9735 min=0.9245 max=0.9735 mixed=0`
  - `SPEC_SPEEDUP_CLAIM sign=unresolved mixed=0 ratio=0.9364`
  - `SPEC_SPEEDUP_COUNTERS ar_host_hits=22955,22955 ar_demotions=39166,39166 mtp_host_hits=32115,32115 mtp_demotions=53583,53583 accepted_equal=1 counters_equal=1`
  - `SPEC_SPEEDUP_SELFCHECK ok=1 ratio=0.9364369991993791 recomputed=0.9364369991993791`
  - `WITHHELD SPEC_SPEEDUP (valid=1 selfcheck=1 speedup_gt1=0)`
  - `SPEC_SPEEDUP_SHORTFALL valid=1 ratio=0.9364 resolvable=0 route=plan-17b-shortfall signal_check_only=1`
  - Signal check: arm labels and route right (AR boots run `--no-mtp`, all AR accepted=0, all MTP accepted 109..133), the ratio recomputed independently equals the printed one, counters equal, warm-up 512 tokens per boot; no code defect.
- V32 (sign probe, record-only, same shape, one run); it is a third run for the sign rule and is not coverage of the speedup row. It ran while a leftover laiath-api held about 5.4 GB VRAM on the box in all four boots alike (pool slots vram=2560 as in V27):
  - `SPEC_SPEEDUP_DETAIL ar=55.09 mtp=50.36 ratio=0.9411 spread_max=0.0411 valid=1 speedup_gt1=0 resolvable=0`
  - `SPEC_SPEEDUP_PROMPT_RATIOS ratios=0.9065,0.9411,0.9794 min=0.9065 max=0.9794 mixed=0`
  - `SPEC_SPEEDUP_CLAIM sign=unresolved mixed=0 ratio=0.9411`
  - the `SPEC_SPEEDUP_SHORTFALL` line was printed with the same fields (ratio=0.9411).
- Sign rule: sign=unresolved in V31 and V32, so the statement is `ratio > 1 not resolved from noise`; no percent gain is claimed. Neither run measured MTP faster than AR.
- Measured shortfall: the valid V31 ratio 0.9364 is at or below 1 (speedup_gt1=0), the measured shortfall of the `fe-path-spec-solo-speedup` row on the forced tier.  The shortfall stands, no engine round.
- Direction across recipes: V23 (section 13, MTP ON vs OFF on the CPU split, ratio 1.0563, mixed per prompt) and V31 / V32 (MTP vs AR, both with CPU experts on, ratios 0.9364 / 0.9411) are different prompt sets and recipes; they are listed together and no stable ratio is claimed from any of them.
- Resident MTP base path (CPU experts OFF; not the feature's speedup), S2P code prompt (the fill prompt is refused, run log). Targets from `paths/S2/perf-targets.yaml`: decode 65% (speculative) and prefill 60% of the roofline.

  | point | metric | measured | base | ratio | record |
  |---|---|---|---|---|---|
  | 4k | decode | 140.94513993576717 | 210.5183131700545 | 0.6695148645900139 (66.95 %) | run log |
  | 4k | prefill | 4238.970577201657 | 15895.743426291863 | 0.2666733139508479 (26.7 %) | run log |
  | 8k | decode | 139.7641272535199 | 210.3933818179661 | 0.6642990670421604 (66.43 %) | run log |
  | 8k | prefill | 4118.616013997628 | 15840.55450047791 | 0.26000453543929725 (26.0 %) | run log |

  - Accept length: V29 `PERF_ACCEPT source=run accept_len=2.6071 basis_accept_len=1.95 width=3 rounds=588 scale=1.3370`; V30 `PERF_ACCEPT source=run accept_len=2.6340 basis_accept_len=1.95 width=3 rounds=582 scale=1.3508`. Clock: V29 `PERF_CLOCK prefill median_mhz=2495.8 ref_mhz=2800 factor=0.8914`; V30 `PERF_CLOCK factor=0.8929`.
  - Reading: the decode points reach the 65% target in these runs (66.95 % and 66.43 %); the prefill points do not reach the 60% target (26.7 % and 26.0 %). The prefill gap is the base-engine page-fault stall also measured in S1 (section 12); no new cause is claimed here.
- Pointer: the V31 re-base on the V29 request form, the V33 / V35 gate measurements and the GPU-routing deferral are in section 15.

## 15. qwen4moe hotness gate, GPU-side routing measurement and re-based V31 (S2/perf round H)

Section 14 is kept as written; its V31 numbers (ratio 0.9364, open-ended prompts) are the old-prompt shape, and this section holds the re-based V31 on the V29 request form. Every number below is quoted from the cited log line.

### 15.1 Opt-in hotness gate: `LAIATH_MOE_CPU_EXPERTS_PROMOTE_AFTER`

- Rule: host hits 1..N-1 of a host-tier key are served by the CPU; the Nth hit is classified "promote" in pass 1 of `fetch_split_for_cpu` and the unchanged `fetch_tiered` promotes it (host hit -> H2D -> VRAM slot, LFRU victim demoted as today). One use is counted per distinct expert per call, never per row, so an m-row verify call counts the same as an AR call.
  The count restarts at 0 at every VRAM insert of the key. AR decode, MTP verify rows and batched decode all go through `fetch_split_for_cpu`, so every path applies the same rule; prefill and the resident MTP draft never reach it.
- Values: unset or `0` = off (default; a CPU-served key never promotes); an integer 2..=64 = N. `1` or anything else prints `[moe_cpu] warn unknown LAIATH_MOE_CPU_EXPERTS_PROMOTE_AFTER=<v>` and sets `bad_knob`, and a bad value refuses the whole CPU-expert runtime (init decision `bad_value`), not only the gate.
- Echo: the `[moe_cpu] init` line and the pool's `[moe_cpu] hot` line carry `promote_after=<N|off>`; the hot line also carries `gate_promotions=`.
- Scope of the measurements below: every gate run used `LAIATH_MOE_CPU_EXPERTS=force`; auto mode with the gate is unmeasured. No default N is chosen: the knob stays opt-in and off by default.

### 15.2 V33: use distribution and bubble (gate off, forced tier, 4k code prompt, 1536 emitted tokens per arm)

Record (PASS run): run log.

- `HOT_HIST arm=ar episodes=8648 b1=1162 b2=953 b3=735 b4=549 b5_8=1318 b9p=1732 o1=545 o2=324 o3=206 o4=157 o5_8=322 o9p=645 open=2199 closed_host=0 closed_ssd=6449`
- `HOT_GAP arm=ar g1=12603 g2_4=11690 g5_16=15271 g17_64=16017 g65p=9846`
- `HOT_N_ESTIMATE arm=ar n=2 promotions=6941 cpu_uses=8648`
- `HOT_N_ESTIMATE arm=ar n=3 promotions=5664 cpu_uses=15589`
- `HOT_N_ESTIMATE arm=ar n=4 promotions=4723 cpu_uses=21253`
- `HOT_N_ESTIMATE arm=ar n=5 promotions=4017 cpu_uses=25976`
- `HOT_HIST arm=mtp episodes=10061 b1=1631 b2=1215 b3=928 b4=713 b5_8=1670 b9p=1681 o1=566 o2=354 o3=238 o4=158 o5_8=283 o9p=624 open=2223 closed_host=0 closed_ssd=7838`
- `HOT_GAP arm=mtp g1=15669 g2_4=14907 g5_16=18920 g17_64=12313 g65p=2202`
- `HOT_N_ESTIMATE arm=mtp n=2 promotions=7864 cpu_uses=10061`
- `HOT_N_ESTIMATE arm=mtp n=3 promotions=6295 cpu_uses=17925`
- `HOT_N_ESTIMATE arm=mtp n=4 promotions=5129 cpu_uses=24220`
- `HOT_N_ESTIMATE arm=mtp n=5 promotions=4258 cpu_uses=29349`
- Reading: with the gate off no CPU-served key is promoted (closed_host=0 in both arms), so every closed episode is an SSD re-read; open episodes are lower bounds, so every promotions count is a lower bound. Reuse gaps are short (AR g1 12603 and g2_4 11690 of 65427 gaps). These counts are a record, not a tuning result.
- Bubble, per emitted token (cumulative over the measured requests, PASS run):
  - `BUBBLE arm=ar calls=61320 rows=61320 emitted=1536 layer_calls_per_token=39.9219 d2h_wait_us_per_token=5809.32 host_us_per_token=7287.37`
  - `BUBBLE arm=mtp calls=23440 rows=70320 emitted=1536 layer_calls_per_token=15.2604 d2h_wait_us_per_token=2891.43 host_us_per_token=7445.45`
  - The earlier run (an earlier run) printed `BUBBLE arm=ar calls=61320 rows=61320 emitted=1536 layer_calls_per_token=39.9219 d2h_wait_us_per_token=5819.27 host_us_per_token=7311.99` and `BUBBLE arm=mtp calls=23440 rows=70320 emitted=1536 layer_calls_per_token=15.2604 d2h_wait_us_per_token=2878.29 host_us_per_token=7767.58`.

  | arm | calls/token | rows/call | d2h_wait us/token | host us/token | d2h_wait us/call | host us/call |
  |---|---|---|---|---|---|---|
  | AR | 39.92 | 1.00 | 5809 | 7287 | 145.5 | 182.5 |
  | MTP | 15.26 | 3.00 | 2891 | 7445 | 189.5 | 487.9 |

### 15.3 V35: gate on vs off, tok/s (record-only, force only)

Record: run log (forced tier, 4k code prompt, boots mtp off / 2 / 3 / off2, then ar off / 2 / 3 / off2).

- `HOT_TPS arm=mtp n=off boot_tps=71.33 gate_promotions=0 cpu_experts=86022 promotions=0 accepted=947`
- `HOT_TPS arm=mtp n=2 boot_tps=66.48 gate_promotions=22112 cpu_experts=29240 promotions=22112 accepted=953`
- `HOT_TPS arm=mtp n=3 boot_tps=62.48 gate_promotions=14392 cpu_experts=42210 promotions=14390 accepted=949`
- `HOT_TPS arm=mtp n=off boot_tps=70.94 gate_promotions=0 cpu_experts=86022 promotions=0 accepted=947`
- `HOT_TPS arm=ar n=off boot_tps=55.21 gate_promotions=0 cpu_experts=74075 promotions=0 accepted=0`
- `HOT_TPS arm=ar n=2 boot_tps=54.83 gate_promotions=19953 cpu_experts=23469 promotions=19953 accepted=0`
- `HOT_TPS arm=ar n=3 boot_tps=54.64 gate_promotions=13435 cpu_experts=34300 promotions=13435 accepted=0`
- `HOT_TPS arm=ar n=off boot_tps=56.73 gate_promotions=0 cpu_experts=74075 promotions=0 accepted=0`
- `HOT_TPS_RATIO arm=mtp n=2 ratio=0.9346 resolvable=1`
- `HOT_TPS_RATIO arm=mtp n=3 ratio=0.8783 resolvable=1`
- `HOT_TPS_RATIO arm=ar n=2 ratio=0.9796 resolvable=0`
- `HOT_TPS_RATIO arm=ar n=3 ratio=0.9761 resolvable=0`
- `HOT_TPS_VALID valid=1 short=0 leak=0 stats_ok=1 gate_on_promotes=1 gate_off_zero=1 init_echo=1 pool_echo=1 arms_ok=1 ran=8`
- Reading (sign rule of section 14: a gain is stated only when resolvable): on the MTP arm both gate-on ratios are below 1 and resolvable, so the gate lowers MTP decode in this recipe. On the AR arm neither ratio is resolvable, so no sign is stated. No gate-on value is a gain, none is named best, and the gate stays off by default.

### 15.4 V31 re-based: MTP vs AR, both with CPU experts forced on (gate unset)

Request form: one prompt (the 4k code prompt, 3293 tokens), `thinking` false, radix disabled per request, 512 tokens, 3 reps, boots ar1, mtp1, mtp2, ar2, warm-up one code-prompt request. The result holds for this request form only; the default request form (template thinking, radix on, open-ended prompts) is the V32 record below.

Run 1:
- `SPEC_SPEEDUP_ORDER boots=ar1,mtp1,mtp2,ar2 warmup_ok=1`
- `SPEC_SPEEDUP_SETUP prompt=s2p-4k prompt_tokens=3293 thinking=false radix=off max_tokens=512 reps=3 warmup=code`
- `SPEC_SPEEDUP_PROMPT_RATIOS ratios=1.2650 min=1.2650 max=1.2650 mixed=0`
- `SPEC_SPEEDUP_ACCEPT tokens_per_round=2.6160`
- `SPEC_SPEEDUP_DETAIL ar=55.94 mtp=70.77 ratio=1.2650 spread_max=0.0064 valid=1 speedup_gt1=1 resolvable=1`
- `SPEC_SPEEDUP_CLAIM sign=resolved mixed=0 ratio=1.2650`

Run 2:
- `SPEC_SPEEDUP_SETUP prompt=s2p-4k prompt_tokens=3293 thinking=false radix=off max_tokens=512 reps=3 warmup=code`
- `SPEC_SPEEDUP_ACCEPT tokens_per_round=2.6160`
- `SPEC_SPEEDUP_DETAIL ar=56.08 mtp=71.14 ratio=1.2686 spread_max=0.0281 valid=1 speedup_gt1=1 resolvable=1`
- `SPEC_SPEEDUP_CLAIM sign=resolved mixed=0 ratio=1.2686`

- Reading: MTP is faster than AR on this request form in both runs (ratio 1.2650 and 1.2686, both resolvable). The accept length 2.6160 tokens per round matches the resident-path 2.6071 of V29 (section 14) within 0.5 %, so the earlier 2.27 vs 2.61 gap came from the request form (V29 and V31 send thinking false), not from the tiered path.

V32, the old-prompt record-only row (3 open-ended prompts x 256 tokens, default request form):
- `SPEC_SPEEDUP_PROMPT_RATIOS ratios=0.8970,0.9418,0.9870 min=0.8970 max=0.9870 mixed=0`
- `SPEC_SPEEDUP_DETAIL ar=55.71 mtp=51.15 ratio=0.9418 spread_max=0.0534 valid=1 speedup_gt1=0 resolvable=0`
- `SPEC_SPEEDUP_CLAIM sign=unresolved mixed=0 ratio=0.9418`
- `SPEC_SPEEDUP_SHORTFALL valid=1 ratio=0.9418 resolvable=0 route=plan-17b-shortfall signal_check_only=1`
- Reading: on the open-ended prompts the ratio is below 1 and unresolved: reported as a shortfall, no gain claimed. The two request forms give different MTP/AR directions and neither is generalised to the other. V35's gate-on ratios (15.3) are record-only numbers on the V31 form.

### 15.5 GPU-side routing: measured ceiling, deferred

Decision: measure now, implement in a follow-up task. Nothing here is implemented.

- Ceiling: the host-side span from the top-k D2H return to the experts-kernel enqueue is host_us per emitted token, 7.29 ms on AR (about 35-38 % of a ~19-21 ms tiered token) and 7.45 ms on MTP (V33 BUBBLE lines of 15.2). At most that much GPU idle time can be removed: about 1.5-1.6x decode on AR if all of it went. d2h_wait (5.81 ms AR, 2.89 ms MTP) is the GPU finishing queued attention and routing work; it is context only and is never added to the ceiling.
- It is an upper bound: host_us also holds SSD reads (closed_ssd 6449 AR / 7838 MTP episodes), the H2D promotion copies and the CPU-window arm, which device-side routing does not remove. The follow-up first splits host_us into SSD read, H2D copy and lookup / table upload.
- Why the host needs the top-k: tier lookup and fetch per selected expert, the record pointer table upload (`rec_tbl`), the CPU split's slot records and window, and promotions. Table mode does this on the device for Qwen3.6, but qwen4moe cannot enter it: `weights_dtype_ok` needs a uniform gate/up dtype 12 on every layer (qwen4moe mixes IQ4_XS / Q4_K / Q5_K bands), `coverage_full` fails on the forced recipe (it streams from SSD), the resolve writes 13 plane arrays while qwen4moe kernels read one record pointer per entry, the CPU export kernel classifies plane arrays, and every qwen4moe prefill entry would have to use the table.
- Follow-up options: R-b = qwen4moe table mode (new task, risk R2): K1 kernel `qwen4moe record resolve` (device gather of table[layer * n_experts + topk] into `rec_tbl`, hit counters), K2 record-mode CPU export, a table build for per-band record layouts, an offload arm table path, a prefill table arm, init gates and tests; the hotness gate would then become table maintenance's promotion policy. R-c = deferred sync only (enqueue the next layer's attention before waiting on the top-k): rejected, layer L's MoE output feeds layer L+1.
