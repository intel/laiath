---
name: sdp-xmx-dpas-patterns
description: >
  DPAS/XMX techniques COMMON to every SDP/attention kernel family on Xe2/Xe3
  (paged decode, multi-query decode, prefill, cascade, quantized-KV fused
  SDP) -- generalized from the worked examples in
  sdp-paged-decode-prefill-cascade, sdp-kernels/sdp-bf16/sdp-hd256,
  and quantized-kv-fused-sdp, standing on dpas-operand-patterns' operand-level
  contracts. Use this when deciding whether an SDP candidate should move its
  QK^T/PV onto the XMX matrix engine (the regime decision), and when designing
  the DPAS tile shapes / operand staging / page-boundary tiling / launch
  shape for such a move. Read BEFORE writing a DPAS SDP candidate; the
  specific skills stay the worked-example references.
---

# SDP-Common DPAS/XMX Patterns

Every SDP family in this repo that tried the XMX direction converged on the
same handful of techniques and the same failure modes. This skill states them
once, operator-independently, so a candidate for ANY SDP/attention kernel can
apply them without re-deriving from one family's recipe.

## 1. The regime decision — is DPAS worth it for THIS kernel?

**Decide from the measured bottleneck, not from instinct.** Before choosing
between a scalar/SIMD fused kernel and a DPAS matrix-engine rewrite, profile
which resource the current best node is actually bound by (its
`verify.hw_profile` / per-phase `phase_profiles`): ALU, bandwidth, or launch
latency. The consequences are not symmetric:

- **Memory-traffic reductions only pay off if the kernel is actually
  bandwidth-bound.** A read-once/dedup restructuring of a kernel that is
  ALU/latency-bound at a small fraction of available bandwidth buys almost
  no wall-clock win -- the traffic was never the wall. Moving the compute
  onto the XMX engine is what converts such a restructuring into a real win.
- **A DPAS rewrite pays when a matrix-engine matmul actually exists.** The
  XMX path is reachable once the effective-M of the QK^T/PV matmuls clears
  the M>=4 gate (m_eff = seq_q x GQA group size). The "no matmul at
  seq_q=1" case is specifically **GQA group=1 (MHA)**: with GQA group G>1
  the per-token QK^T is a `[G x HD] x [HD x 1]` matrix-vector and PV an
  outer-product-accumulate, so m_eff = G and a GQA-16:2 decode (G=8)
  clears the gate — DPAS is a legitimate lever there even at seq_q=1 (see
  `sdp-paged-decode-prefill-cascade` §4). At seq_q large enough (batched
  multi-query, prefill), the DPAS form wins by orders of magnitude and a
  fused-scalar rewrite of that regime is a net loss. **Do not generalize a
  win measured in one regime to the other -- measure independently.**
- **If the kernel is XVE/ALU-bound at small seq_q and m_eff does clear the
  M>=4 gate, the XMX direction is the structurally largest lever available**
  (XMX peak is ~4x XVE peak on these parts). An early DPAS attempt that
  regresses is far more likely a tuning/staging-overhead problem in that
  specific attempt (operand staging, launch shape) than evidence the
  direction is wrong -- diagnose it with the sections below before
  abandoning the direction.

Worked examples: `sdp-paged-decode-prefill-cascade` §3 ("Why DPAS specifically
matters here -- measure before committing") and §4 (the seq_q regime rule);
the same ALU-vs-BW lesson is stated memory-first in `intel-gpu-kernel-opt`.

## 2. Tile shapes: `dpas<8,8,float,float,bf16,bf16>` and page-boundary-safe tiling

- One thread owns one **8-row DPAS M-tile** over a **16-token-wide KV tile**
  per iteration; accumulate in fp32. M-tiles pool query rows (seq_q x GQA
  group), so the same thread folds several query rows' QK^T/PV in one DPAS
  pass instead of one scalar reduce each.
- **A DPAS tile must never straddle a page boundary.** Choose page_size and
  tile width so page_size divides evenly into tiles (e.g. page_size=64 with
  a 16-token tile gives exactly 4 tiles/page). This keeps every tile's K/V
  load a single contiguous block_load with no boundary branch inside the
  tile loop.
- The operand-level contracts (the four load patterns, VNNI layout, bf16
  type pairing, systolic depth) come from `dpas-operand-patterns` and
  `intel-gpu-hw-info`'s DPAS section -- this skill does not restate them.

## 3. Operand construction and the 2D-VNNI discipline

- **QK^T = Q (M-rows) x K^T**: K rows must arrive VNNI-packed; staging K^T
  is the dominant DPAS setup cost in decode-shaped SDP (per-token K rows are
  the streamed operand). `sdp-kernels`/`sdp-bf16` document the base
  construction; `dpas-operand-patterns` lists which of the four load patterns
  avoids the explicit transpose.
- **2D-VNNI loads are a real win and a correctness minefield — and the
  verdict differs per operand.** The transpose-inside-the-load can silently
  swap axes; the corrupted numerics average out over long reductions and
  only diverge on short ones -- so the symptom is a behavioral divergence
  between two code paths (e.g. long-prefix vs short-tail) rather than a
  gross error. The production bisect verdicts (see
  `sdp-paged-decode-prefill-cascade` §3 for the full instance):
  - **K^T as the QK^T B-operand: 2D-VNNI is DISABLED in production.** The
    token-pair VNNI pack of K (two KV tokens packed into the inner lanes)
    was bisected as the corruptor -- long shared prefixes average the drift
    out, short per-session tails expose it. Production feeds the QK^T
    B-tile as a **gather-assembled VNNI b_tile** (u32 lanes =
    {K[n,2k], K[n,2k+1]} pairs) instead.
  - **V as the PV B-operand: 2D-VNNI is ENABLED in production.** The
    kv-token-major V layout 2D-VNNI load is numerically clean on both long
    and short reductions and is a real speedup (~2x on the tail path).
  - **Q is never VNNI at all** -- it is the dpas A-operand, read raw
    row-major (fp32 for fp32-accum) into registers with plain block loads;
    A-operands use native layout, only B-operands are VNNI-packed.
  - **When adding a 2D-VNNI load to a new reduction, bisect it against a
    gather-based reference on BOTH a long-reduction and a short-reduction
    input before trusting it** -- and name WHICH operand (K-transpose vs V)
    your load is for; the two have different production verdicts.
- **Quantized operands**: for packed-KV SDP the dequantized K/V must be
  restaged before DPAS can consume them; the same SLM-staging and
  strided-select widening idioms as the XVE path apply to feed the DPAS
  operands (see `quantized-kv-fused-sdp` §1.2/§2.4).

## 4. Launch shape and dispatch — device time is not wall time

**Staging-bound failure signature (measured on this box, not conjecture):**
a DPAS SDP candidate that regresses despite native `dpas.8x8` lowering
(confirmed in the zebin asm, real XMX instruction counts non-zero) usually
dies by staging, not by math. The signature is a per-phase or whole-kernel
profile with `stalls.barrier_pct` dominant (~50%) while only a FRACTION of
the workgroup's threads actually consume DPAS (e.g. 3 of 12 — the rest only
produce/stage operands), plus heavy SLM bank-conflict traffic from the
VNNI pack+scatter staging path. The fix direction, in order: (1) restructure
the thread partition so EVERY thread both stages a slice and consumes DPAS
tiles (the cooperative-slice pattern from the fused family does exactly
this), (2) cut the barrier count the staging introduced (the small-WG
cooperative publish costs one cheap barrier, not a barrier pair per
subtile), (3) remove SLM bank conflicts in the VNNI staging (pad/re-layout
the SLM stride). If the profile instead shows `xmx_active_pct` high with
low stalls, the dpas body itself is the wall and only then is operand-feed
tuning the lever.

**Plateau rule — the structural alternative is the per-thread long-run
skeleton.** When a WG-window DPAS body has been swept and micro-refined to a
plateau (consecutive refinements around it regress or tie), the next
structural move is NOT another window/staging tweak: restructure to the
per-thread long-run skeleton — each thread walks a long contiguous token run
with its accumulators resident in registers for the whole run, holds
multiple Q-axis slots per thread, and the workgroup is small (cooperative
HD-slice dequant publish, one cheap barrier, or none). See
`quantized-kv-fused-sdp` §1.0 for the full dispatch assembly and
`cross-arch-hw-optimization-patterns` §5's "per-thread long-run streaming
reduction (the fourth form)" for the operator-independent statement. The
DPAS tiles slot into the per-thread consume loop unchanged — the skeleton
is about the thread mapping and staging, not the math. It is a DIFFERENT
structural family from windowed WG staging; choose between them by measured
SLM bandwidth, `stalls.barrier_pct`, and occupancy in the node's
`hw_profile`, never by habit.

- **Launch count/latency matters independently of device time.** Many small
  launches leave the GPU idle waiting on host dispatch; a device-time win
  only becomes an end-to-end win once launches are batched into fewer,
  larger ones. Before concluding a device-time improvement will show up in
  wall-clock, check whether launch/dispatch latency is the actual
  end-to-end bottleneck (whole-kernel `hw_profile`'s idle_pct is the direct
  signal).
- **Split-K + per-phase measurement**: with the two-phase split-K structure
  (KV chunks -> partials, merge), use per-phase profiling (the
  golden-ULT multi-phase convention, `verify.phase_profiles`) to see whether
  the KV-walk phase or the merge phase owns the stall -- DPAS belongs on
  the phase whose ALU is the wall, and the merge phase's cost shrinks with
  the partial count the chunking chooses.

## Cross-references

- `sdp-paged-decode-prefill-cascade` — the worked examples these patterns
  were generalized from (§3 DPAS cascade tile shapes, §4 regime rule).
- `dpas-operand-patterns` — operand-level DPAS contracts (load patterns, VNNI).
- `sdp-kernels` / `sdp-bf16` / `sdp-hd256` — base SDP tiling and
  DPAS operand construction this assumes as foundation.
- `quantized-kv-fused-sdp` — dequant-staging into DPAS-consumable operands.
- `intel-gpu-hw-info` — DPAS instruction details, XMX vs XVE peak ratio.
- `hw-profile-and-asm-analysis` — telling ALU-bound from BW-bound from
  launch-bound before the regime decision above.
