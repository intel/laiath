# Numerics traps, and when a new SYCL kernel pays off end-to-end

## 1. Numerics traps

- **FP16 expressions get contracted into FMA**, changing intermediate rounding vs a reference that
  rounds to FP16 between ops. Write the FP32 ops explicitly and use `#pragma clang fp contract(off)`
  (ESIMD code also needed `reassociate(off)`). Random-input tolerance tests miss it — add an
  exact-cancellation residual case.
- **Changing work-group size changes the group-reduction tree**: 1024→512 threads produced a ~1 FP16 ULP
  norm difference where the 1024 version was bit-identical to the unfused path.
- **Correction (2026-11-16)**: changing the summation tree is a change of the math contract. A general
  tolerance and dataset scores do not necessarily approve routing/generation differences. When exact
  equivalence is required, keep the canonical partials/order, and also check intermediate values,
  routes and tokens. When changes are allowed, accept by the pre-set contract. See the mono math/sync
  reference.
- Bit-exact unit tests are not distribution-safe: an FP8 dequant dropping denormals passed dense tests
  but gave cosine 0.99 in MoE; an FP16-internal top-k chose different experts at near-ties (GSM8K 4/5).
  Run the full accuracy test.
- DEVICE_LOST root causes seen: NaN/Inf into top-k → out-of-range expert id; Xe VM `-12` (ENOMEM) →
  OUT_OF_RESOURCES → DEVICE_LOST; OOB read of adjacent INT4 bytes reinterpreted as FP16 inf; partial-lane
  communication sub-groups. The op that reports the error is often not the cause — find the earliest
  failing rank and the driver log.
- Library GEMMs can be nondeterministic (oneDNN `jit:gemm:any`, 31 outputs in 32 runs); isolate with the
  `deterministic` primitive attribute before blaming a custom kernel.

## 2. Will the kernel pay off end-to-end?

- **Kernel savings ≠ E2E savings**: a MoE decode GEMV 1.79× faster in a micro-bench saved 1.13 ms of
  kernel time in-model (0.123→0.086 ms/layer × 30) but only ~0.15 ms ITL — the micro-bench overstated
  the old kernel (226 vs 123 µs in-model) and routing/conversion/all-reduce dominated the layer.
- **Profile the small-op chain first**: a top-k kernel of 4.4 µs cost 130 µs end-to-end through its op
  chain; fusing routing into one op: 21.86→18.72 ms (−14%).
- **Graph capture helps only launch-bound workloads**: MoE TP4 eager 15.93 → graph 6.50 ms/token (2.45×);
  a dense 31B TP2 model 32.4 vs 32.7 ms (73.5% GPU busy, GEMV ~50%).
- **Historical dense-decode observation**: disabling custom kernels changed TPOT by <0.4 ms, and GEMV was
  near or above the nominal BW of the time. **Superseded (2026-11-16)**: this is not enough to claim a new
  kernel has no benefit. First check nominal vs measured BW, logical vs cache bytes, the control path and
  the time window, then judge the remaining gain with a matched A/B/A.
- **"One kernel" is not automatically faster**: the first whole-layer persistent kernel regressed decode
  11.88 → 16.56 ms (one thread/GRF config for all phases, idle SGs in MoE DOWN, the old path already had a
  FULL graph). It took many rounds to reach 9.0 ms (`sycl-persistent-decode-layer`).
- **Compare a fused kernel with the best unfused kernels of the same algorithm**: an HC 3-stage fusion beat
  the native 3 kernels (61.9→37.4 µs at M8) but only 0.8–2.4% vs unfused DPAS versions; a larger
  HC+MoE fusion (77.9→66.8 µs) never beat the unfused 64.5–66 µs.
- Removing a cross-WG barrier by adding a launch: device chain 32.8→29.1 µs but host submit
  17.5→20.6 µs, no E2E gain.
- Fusing cross-GPU communication into compute: native MoE + separate IPC 41.4 µs vs two launches + IPC
  44.3 µs vs early chunked DOWN sends 47.5 µs.
- E2E differences <2% need repeated A/B/A: an unchanged build re-measured drifted 0.65 ms on a 34.5 ms TPOT.
