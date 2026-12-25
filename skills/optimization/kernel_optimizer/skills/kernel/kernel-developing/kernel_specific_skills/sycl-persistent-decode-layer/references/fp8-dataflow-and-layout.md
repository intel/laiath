# FP8 mono: task balancing, physical layout, and cross-stage preloading

Source and scope are the same as the [mono optimization workflow](mono-optimization-workflow.md): session 4/6 FP8
TP1/TP2, FP16/BF16, normal XPU Graph. The following is not a fixed parameter table for INT4 or arbitrary shapes.

## 1. Balance output tiles while keeping canonical partials

First print the tile→WG→SG→K-partial mapping of the template the dispatcher selected. When `N` does not divide the resident
grid evenly, rounding to large blocks may make a few WGs do one extra round; the other WGs waiting on them can only expose this long tail.
Use quotient/remainder or an equivalent assignment so tile counts differ by at most one, then check the actual arrival times.
The WG count is still limited by real cooperative residency; do not directly add global barrier
participants just to fill the work.

**Do not bundle balanced work division with changing the summation tree.** Keep each output's K shards, partial slots,
the accumulation order inside each partial, and the final merge order; only schedule ownership. Tail tiles also use the original canonical
shards; do not re-split K for better work division. session 4's balanced DPAS got a full-layer gain, and session 6
continued optimizing on the same principle. An earlier re-association candidate passed local tolerance but still changed routing and model output.

## 2. Change the physical layout, not just move the pointer into C++

When the lanes of one SG each own adjacent N rows and the original FP8 is `[N,K]`, lane accesses are a full
K row apart. If each lane needs a contiguous K segment, arrange the **same bytes** before capture as
`[N/16, K/16, 16, 16]`, so that a 16N×16K block read is contiguous. This does not change the FP8 encoding, scale, or
DPAS arithmetic. 16×16 is the layout tested in this round; for other matrices, first check alignment, tail, pitch, and consumption pattern.

The comparison should satisfy:

- row-major and packed consume the same input and K partials; the independent math reference passes, and the differences of all outputs
  meet the established contract; the final ISA confirms the actual load shape.
- Multiple independent layer weight sets form a streaming working set larger than the cache; a small hot-weight probe only shows the local mechanism.
- pack/allocation is done before capture; record the first conversion cost, extra resident VRAM, model capacity, and
  fallback. If other paths still need the original weights, keeping two copies can be a reasonable trade-off; it must not be banned outright.
- Select the packed path by dtype and shape through capability/ABI; when unsupported, take the
  original path before enqueue. Also validate version, pointer, stride, alias, and the reload/address-stability contract.

session 6's tiled QKV first proved a local gain in a standalone operator, then entered the full layer and E2E. An early
packed GEMV had no full-layer gain on another algorithm/baseline; that cannot be used to reject all packing.

## 3. Decide where to preload before deciding how many blocks

Draw the dependency graph "independent data readable → signal → preload → wait/acquire → consume", confirm whether release
drains the current thread's outstanding loads, then choose the position. Compare the following positions one by one against the actual branches:

| Stage | Independent work that can be compared | Dependency that must be kept |
|---|---|---|
| norm/QKV | Read raw weights early, overlapping with norm compute | Rounding of the activation norm comes before the projection |
| Q and attention | After Q-first, scan old KV while computing GKV | Publication of the new token's KV and the merge order |
| attention → O | Preload O during wait/merge | Do not consume unfinished attention output early |
| AR1 → router/shared | Preload router/shared weights during the wait | post-norm rounding comes before the corresponding GEMM |
| gate/up → down | Load down weights after the raw bank has been consumed | Do not extend the live range into spill/multiple waves |

This is a candidate table, not a checklist that must all be enabled. In session 4/6, several deeper prefetches, early O, and
parallel gather missed the full-layer gate on their respective baselines; do not claim that all optimizations in the reference code suit the current model.

IGC for SIMT may format a future bank early and insert a wait; there are also specific implementations that kept a useful lookahead.
Compare in the selected full ISA the sends, first dependency, SBID reuse, DPAS/MAD order,
private/spill, and GRF/WG wave count. Do not infer "pipelining is impossible" from the language or the source code style. ESIMD is
a candidate to evaluate when stronger scheduling control is needed; migrating itself is not proof of performance.

## 4. Two misjudgments about attention and device memory

- In short context, the fraction of SGs that enter the attention branch is a logical slot statistic. The other SGs may preload or wait.
  It is not occupancy, and not EU active%. First check the work assignment and the full-layer critical path.
- Multiple query cohorts requesting the same KV, partial writeback, and merge are extra work of the implementation; count
  unique bytes, logical requested bytes, and partial bytes separately. The cache may absorb repeated requests;
  without hardware counters they cannot be called HBM transactions.
- Weights, KV, and workspace can already be DEVICE USM after allocation in Python. Check representative real tensors using the actual allocation
  attributes; the allocator entry point, device global, SLM, and registers are different issues.
  session 6's aligned slab comparison with the same code and the same working set showed no stable gain. It only rejects the specific hypothesis "centralized allocation alone
  speeds things up"; it does not reject optimizations of layout, lifetime, or real host/shared placement.
