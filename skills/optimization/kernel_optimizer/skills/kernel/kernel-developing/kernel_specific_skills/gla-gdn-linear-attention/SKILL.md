---
name: gla-gdn-linear-attention
description: "Write, optimize, benchmark, and debug GLA (Gated Linear Attention) and GDN (Gated Delta Network) recurrent, decode, and chunked kernels on Intel Xe2/Xe3 GPUs using SYCL ESIMD. Covers GLA/GDN algorithms, barrier-free recurrent scan, split-phase T=1 decode, chunked DPAS decomposition, state rounding boundaries, exp2/LOG2E tricks, IGC CSE workarounds, and Triton references. Includes the fused GDN chunked prefill (WY form, one launch per mixer, 3x bf16 XMX state products; Qwen4 prefill)"
---

# Linear Attention Kernels (GLA & GDN)

Cross-platform knowledge for authoring and optimizing GLA/GDN recurrent, decode, and chunked kernels on Intel Xe2/Xe3 GPUs (Lunar Lake/LNL, Battlemage/BMG on Xe2; Panther Lake/PTL on Xe3).
Reference files hold detail; this file holds the critical rules and workflow.

---

## Quick-Reference Rules (must follow every time)

### Algorithms
- **GLA**: `h_t = exp(g_t) * h_{t-1} + k_t (x) v_t; out_t = h_t @ q_t * scale`
- **GDN**: Same + extra `kv_mem = h_t @ k_t; delta = (v - kv_mem) * beta; h_t += k (x) delta`
- Both have [D,D] = [128,128] state per head (FP16 storage, FP32 compute)

### Hardware limits
- **Max WG threads = 32** with doubleGRF. Always compile with doubleGRF.
- **GRF/thread = 16KB** (doubleGRF). State budget: V_PER_THREAD=4 × 128 × 4B = 2KB. Safe.
- **SLM/WG budget is platform-specific**: 160 KB per Xe core on Xe2/BMG and 192 KB on Xe3-PTL, shared by the WGs resident on a core (see `skills/HW/<platform>/SKILL.md`). The chunked design below was sized for a 64 KB per-WG budget (C=64 uses 48KB) — resize against the WGs-per-core you want.

### Recurrent kernel rules
- **No barriers**: each thread owns disjoint V_PER_THREAD=4 state rows. No inter-thread dependency.
- **Use `exp2(g * LOG2E)`** instead of `exp(g)` — saves ~3 instructions per timestep.
- **Running pointer increments** — no `t*stride` multiply in hot loop.
- **Loop-split prefetch**: [0, T-DIST) with prefetch + [T-DIST, T) without. No `if` in hot path.
- **100% occupancy wins**: THREADS=32, V=4 always beats lower-occupancy configs.
- **GDN uses `fence<local_barrier>()` every 8 steps** instead of barrier() every step.

### Decode kernel rules
- **Split phases**: read-all → compute-all → write-all. Never per-row load-compute-store.
- **Prefetch state rows** before loading token data (overlap HBM→L2 with token loads). Note: state-row prefetching is a hardware/workload-dependent tunable — it measured *negative* on one platform (see evidence); gate it behind a flag and sweep.
- **`streaming` L1 for state** reads/writes (bypass L1, keep it for shared q/k).
- **B=1 is launch-overhead bound** (~5μs fixed on BMG — see evidence). Need B≥4 for BW-bound operation.

### Chunked kernel rules
- **Prefill (large M), GDN: one fused launch per mixer, XMX state products as 3× bf16, f32 state, raw projections read in place** — [`references/chunked-prefill-fused.md`](references/chunked-prefill-fused.md) (Qwen4-35B-A3B on B70: mixer 7.27 → 3.36 ms per 2048-row layer, core 419 µs ≈ 60% at m = 2548).
- **Cannot beat recurrent at B=1** — state update has same serial dependency + O(C²) intra overhead.
- **slm_gather for VNNI** — bypasses IGC CSE bug with lsc_load_2d. SOA layout = VNNI format.
- **Decay overflow**: use `exp2((log_pfx[j] - log_pfx[i]) * LOG2E)`, never raw `exp2(-log_pfx[i])`.
- **Never runtime-index large SIMD**: `simd<float,256>.select(i*V)` with runtime `i` = 3-5× slower.
- **GPU `exp2()` > array lookup**: transcendental unit (~10-15 cycles) beats indirect register access (~20-50 cycles).

### Performance testing
- Rotate through 8+ input buffer sets (cache busting).
- Random non-zero init. Warmup ≥ 5 iters. Timing ≥ 100 iters.
- Report GB/s and ratio to BW limit. Recurrent is serial-dependency bound (6× BW limit at B=1 on BMG — see evidence).
- Roofline check: compare against the resolved platform's BW limit (BMG parameters in `references/roofline-analysis.md`).

### Compile command
```bash
icpx -fsycl -O2 -fsycl-targets=spir64_gen \
  -Xsycl-target-backend "-device <ptl|bmg> -options '-doubleGRF'" \
  -o kernel kernel.cpp
```
(device target follows the resolved platform — ptl for Xe3-PTL contracts, bmg for Xe2-BMG)

---

## Workflow

1. **Choose kernel type**: Decode (T=1, BW-bound) vs Recurrent (long seq, serial-dependency bound) vs Chunked (training/large batch).
2. **Write kernel** following rules above. See `references/kernel-patterns.md` for code templates.
3. **Compile** with doubleGRF. Check for spill warnings.
4. **Correctness test** at small T (512-1024) against CPU reference. Check max diff < 0.1.
5. **Benchmark** at production T=8192 with cache busting + 100 timed iters.
6. **Roofline check**: compare against BW limit in `references/roofline-analysis.md` (BMG parameters — re-measure the limit on the target platform).

---

## Sample code (ready to compile)

| Asset | Purpose |
|-------|---------|
| `assets/esimd_gla_gdn_decode.cpp` | **Decode v1/v2** — GLA + GDN, split-phase, benchmarks + correctness (BMG: GDN v2 B=16 at 502 GB/s — see evidence) |
| `assets/esimd_gla_chunked.cpp` | **Main file** — v3/v4 recurrent + chunked v1-v5 + CPU ref + benchmarks (BMG: recurrent v3 2.97ms — see evidence) |
| `assets/esimd_gla_fused_recurrent.cpp` | **Early recurrent** — v1 baseline with barrier (see v3 for optimized) |
| `assets/esimd_gated_delta_net_ref.cpp` | **GDN recurrent** — barrier-free, template configs (8t/32t, prefetch) |
| `assets/esimd_gdn_bench.cpp` | **GDN bench harness** — CPU ref, correctness, multi-config benchmarks |

---

## Reference files

| File | Contents |
|------|----------|
| `references/kernel-patterns.md` | Algorithm definitions, memory layout, decode/recurrent/chunked code templates, DPAS patterns, IGC CSE workaround |
| `references/roofline-analysis.md` | Full roofline for all variants: decode (B=1..16), GLA recurrent, GDN recurrent, chunked (v1-v5), 3-kernel decomposition (BMG parameters — see header) |
| `references/optimization-history.md` | Every optimization tried with TFLOPS/GB/s results, failed experiments, phase breakdowns (measured on BMG — see header) |

### Triton reference implementations (flash-linear-attention)
| File | Contents |
|------|----------|
| `references/triton_gla_fused_recurrent.py` | GLA fused recurrent scan — Triton reference kernel |
| `references/triton_gla_fused_chunk.py` | GLA fused chunk forward — single-kernel chunked |
| `references/triton_gla_chunk.py` | GLA 3-kernel chunk decomposition — chunk_fwd_h + intra_gk + kernel_o |
| `references/triton_gdn_fused_recurrent.py` | GDN fused recurrent scan with delta rule — Triton reference |
| `references/triton_gdn_chunk.py` | GDN chunked forward — Triton reference |
| `references/triton_common_chunk_h.py` | Common state update kernel (chunk_fwd_h) shared by GLA/GDN chunk |

---

## Production GDN Additions

the production GDN pipeline runs beyond the recurrent/decode/chunked kernels
above. These findings extend, and in one case correct, the rules above.

### L2-normalized QK-GDN variant
Some GDN model variants L2-normalize Q and K before the recurrent update (a
"QK-norm" GDN). This only changes the per-token preprocessing (normalize before
the existing `h_t`/`delta` recurrence above) — the state-update math, SLM/GRF
budget, and barrier rules are unchanged.

### bf16 production pipeline: state-snapshotting for MTP-verify and continuous batching
The production bf16 GDN kernel must support two host-driven consistency
requirements beyond the plain recurrent kernel above:
- **MTP (multi-token-prediction) verify**: speculative-decode verify calls the
  kernel with several draft tokens at once, but the result must match what
  sequential single-token calls would have produced, bit-for-bit — this is
  what originally motivated truncating the f32 recurrent state to bf16 after
  every token (see the correctness bug below).
- **Continuous batching (N-session, ragged M-token)**: each session in a batch
  can have a different number of tokens to process this step; the kernel reads
  a per-session token count and state-buffer pointer rather than assuming a
  fixed T per launch.

### Correctness bug: per-token bf16 state truncation degrades over long context
Truncating the f32 recurrent state accumulator to bf16 **every token** during
prefill (done to satisfy the MTP-verify bit-matching requirement above) is a
real, measured problem over long context: a documented case measured cosine
similarity 0.907 vs an f32 HF reference on a 24,892-token request (should be
~0.971), which flipped a downstream tool-call argmax decision. **Fix**: keep
the state accumulator in f32 across an entire prefill chunk, and only round to
bf16 at the true chunk/call boundary (where MTP-verify actually needs bit
matching) — this is strictly less rounding work than before, so it is
perf-neutral, not a tradeoff. A production escape hatch
(`GDN_F32_RECUR_STATE`-style env var) exists to force the old
per-token-truncating behavior for A/B comparison. **If you see a GDN state
accumulator truncated to a narrower dtype every step inside a hot recurrent
loop, check whether that rounding could instead happen once at the actual
external-consistency boundary.**

### Narrow-dtype scalar gather/scatter in a serial recurrence (measured on Xe2 — see evidence)
Scalar sub-dword (2-byte, e.g. `u16`/bf16-as-u16) gather/scatter inside a
per-token serial GDN recurrence loop measured a **3.27x kernel slowdown** vs.
the f32 equivalent on Xe2 — far worse than the usual "narrower dtype = less
bandwidth = faster" expectation, because sub-dword scalar gather/scatter does
not coalesce the way a wider access does, and this cost is paid every single
serial step with no overlap opportunity. **Fix**: batch the whole per-thread
state vector into one coalesced `block_load`/`block_store`, and do the f32↔bf16
packing by hand with manual bit-manipulated round-to-nearest-even (RNE)
conversion rather than relying on a `bfloat16` type's implicit narrow
per-element cast. Treat any sub-dword scalar gather/scatter inside a hot serial
per-token loop as a candidate for this same batch-into-one-block-op rewrite
before accepting its cost as "just what narrow dtypes cost." (Full measured
details: platform-observed evidence section.)

### Prefetch negative result — qualifies the "prefetch state rows" rule above as hardware/workload-dependent
The "prefetch state rows before loading token data" rule higher up in this
file is **not universal**: an `xmem::lsc_prefetch` of GDN state rows ahead of
the main load measured **6% slower** on Xe2 (Battlemage B390) specifically
because the prefetch caused cache pollution — evicting the main state loads
from cache before they were used. Treat state-row prefetching as a
hardware/workload-dependent tunable requiring a per-device sweep, not a
blanket win — production guards this behind an env-gated escape hatch
(`GDN_PREFETCH=1`-style pattern) rather than enabling it
unconditionally, and that is the safe default to copy: gate new prefetch
attempts behind a flag until measured as a win on the target device.

### Coalesced-load helper for bf16 Q/K rows

`bf16_load_128`-style helper: one 256-byte coalesced `block_load<uint16_t,128>`
of a full bf16 row, followed by one 128-wide widen to f32 — replacing an older
form that split the same row into two 64-wide loads. The 2x64 split "doubled
the send count and widen-op count on the Q/K critical path" per the production
commit message; the single 128-wide coalesced load removes that duplication.
When loading a full attention/GDN row for widen-then-compute, prefer one
maximal-width coalesced load over splitting into narrower sub-loads, even if
the narrower split seems easier to reason about per half.

### Depthwise causal conv1d front-end (GDN input pipeline)

GDN's short causal depthwise conv (applied to Q/K/V before the gate/beta
projections) has the same "scalar sub-dword op in a hot loop" hazard as the
recurrence itself: a scalar per-tap, per-channel causal conv implementation
(kernel_size-many individual 2-byte loads at stride 1) measured 14x slower
than its vectorized replacement — described as a register-insert "mov-storm"
from all the individual scalar taps. **Fix**: tile the kernel as one thread
per (channel, 64-token tile), do one coalesced 64-token `block_load` per
tile plus a separate small "halo" load for the cross-tile-boundary taps, and
compute each causal tap via a compile-time-width vectorized shifted `select<>`
(e.g. `tap.select<VL-shift,1>(shift) = cur.select<VL-shift,1>(0)`) instead of
a scalar per-tap loop. This is the same class of fix as the main recurrence's
scalar-sub-dword finding above — vectorize/coalesce, don't let hardware-cheap
narrow dtypes fool you into scalar per-element loops.

### A 4th SLM role: transpose/reshape staging buffer
`cross-arch-hw-optimization-patterns` section 4 catalogs three SLM usage roles
(LUT, weight-stationary cache, reduction scratchpad). GDN's
`esimd_transpose_seq_chfirst_bf16` (and the f32 sibling
`esimd_transpose_seq_chfirst_f32` in `esimd_elementwise.cpp`) uses SLM
for a **fourth, distinct role**: staging a tile through SLM purely to convert
a strided/uncoalesced access pattern (sequence-major to channel-major, or vice
versa) into a coalesced one via a stage-then-gather transpose — no reduction,
no lookup, no cross-K-block reuse, just a layout-conversion scratch buffer.
Worth tracking separately because its sizing tradeoff is also distinct: halving
this transpose tile's SLM footprint (16KB → 8KB, by staging as native `uint16`
instead of a wider intermediate type) doubled per-XeCore occupancy for that
kernel — the tile-size-vs-occupancy tradeoff here is a footprint question, not
a reduction-fanout question like role 3.

---

## Common Pitfalls & Platform-Observed Evidence

Decode-side negative (Qwen4 GDN verify rows, B70, 2026-12-23): reading the in-projection weights in **one** pass
for both halves (`GDN_K2ONE`) was bitwise but 2.4x slower: the second pass already hit L3, and the one-pass form
halved the thread count and spilled. Check the second pass's L3 hit rate before fusing passes.

The 13 common GLA/GDN pitfalls and BMG/Xe2 platform-observed decode, recurrent, chunked, scalar sub-dword gather/scatter, and prefetch measurements live in [`references/pitfalls-and-platform-evidence.md`](references/pitfalls-and-platform-evidence.md).
