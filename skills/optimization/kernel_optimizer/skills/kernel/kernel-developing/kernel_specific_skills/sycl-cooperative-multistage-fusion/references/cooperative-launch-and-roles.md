# Role-split cooperative kernels and capture-safe launch

Code: `csrc/qwen38/hc_fused_stages.h`, `hc_fused_cooperative.h`, `hc_fused_sycl.cpp`, `gdn_sycl.cpp`
(copied in [`../../sycl-persistent-decode-layer/assets/source/`](../../sycl-persistent-decode-layer/assets/source/README.md)).

## 1. Role split inside one launch

- 64 WGs × 512 threads (`grf_size<128>`, `sub_group_size<16>` via the properties `get()`):
  21 WGs compute DOWN, 40 WGs compute UP, 1 WG coordinates.
- Producer → consumer handoff by per-slot epoch flags: each slot padded to 64 B (16 × uint32);
  epoch increases monotonically per launch so nothing has to be cleared between graph replays.
- Only tid0 of a consumer WG polls (plain load, an acquire fence every 32 polls); the rest of the WG
  waits on a work-group barrier. Before waiting, consumers prefetch the first 10 B blocks of their
  UP weights into registers — independent of the producer.
- Measured: per-thread atomic epoch reads 172 µs (M1) → leader read + WG barrier 33 µs.

## 2. Waits

Poll with a counter; after 2^24 iterations CAS a diagnostic code into a status word, **keep waiting**.
Validation: lower the threshold to 4096 and delay one rank on purpose — output must stay bit-identical
and the diagnostic must be set.

2026-11-16 clarification: this is a diagnostic with a threshold, not a guarantee of exiting
within the threshold. A mono that needs fail-stop should verify a coordinated abort and that
public state is not updated. No path may use a timeout in place of data ready; see
[mono contract](../../sycl-persistent-decode-layer/references/mono-correctness-contract.md).

## 3. Cooperative launch that survives Torch XPU graph capture (`CooperativeGraph`)

1. First call outside capture (`prepare()`): get the kernel from the bundle, clone the native
   `ze_kernel_handle_t`; verify arg count / offsets / kinds against `sycl::detail::KernelInfo<Name>`;
   `zeKernelSetIndirectAccess`; capacity via `zeKernelSuggestMaxCooperativeGroupCount`.
2. Eager: `nd_launch` with the `use_root_sync` property.
3. During capture: `zeKernelSetArgumentValue` per argument, then
   `zeCommandListAppendLaunchCooperativeKernel` on the captured command list.
4. Never create state during capture; if capacity < required WGs, return false **before** any submit
   so the caller can fall back.

Cost: same body/grid, normal launch ≈ cooperative-in-graph launch ≈ 1.1 µs.

## 4. `use_root_sync` and graphs

A kernel using the root-group barrier (`use_root_sync`) cannot be finalized inside a UR command graph.
Pattern (GDN): eligibility check requires `currentStreamCaptureStatus != Recording` and enough resident
WGs (`max_num_work_groups`, cached per queue in a thread_local); under capture use the two-stage path
with identical math.

## 5. Redundant reduction for parallelism at M1

HC combine+norm at M1 had only 4 WGs of work. Using 4×5 = 20 WGs, each recomputing the full 2560-wide
sum of squares (same order) and writing only its 512 columns, raised parallelism. Valid only when the
row is short and the reduction cheap — compare with the rejected "redundant norm per SG" in
`sycl-persistent-decode-layer` (+28…+105 µs on a much larger layer).
