---
name: sycl-tla-quantized-gemv
description: sycl-tla (CUTLASS-for-SYCL) GEMM/GEMV with small M (not just M=1, e.g. decode batches) across weight formats -- bf16/fp16 dense, int4/Q4_0/Q4_1/Q8_0 simple-block-quant, Q4_K/Q8_0 (verified), Q5_K/Q6_K (derivation guidance only). SOA weight layout assumption. Accumulator always fp32. This is sycl-tla's RECOMMENDED path for this op family (see optimization-strategy/SKILL.md) -- the ESIMD equivalents are esimd-quantized-gemv and gemv-gguf-quant.
---

# sycl-tla Quantized GEMM/GEMV (small M, multiple weight formats)

The single home for **GEMM/GEMV where M is small-but-not-necessarily-1**
(decode batches, speculative-decode verify widths, M=2..~64) across weight
formats, in sycl-tla. Mirrors how `esimd-quantized-gemv`/`gemv-gguf-quant`
split this same space on the ESIMD side — read those for the *why*
(DPAS `m_eff>=4` gate, decode-batch widths) if you're new to this axis; this
skill covers the sycl-tla-specific mechanics.

**SOA layout assumption (stated up front)**: every kernel here assumes the
weight's quantization metadata is laid out **Structure-of-Arrays** — `qs`
(packed/raw weight values), `scales`/`d`, and (where present) `dmin`/zero
as separate flat arrays indexed `[N, num_blocks, ...]`, matching
`q4k_gemm_cutlass_mainloop.cpp` and this repo's LAIATH/pytorch pilot
contracts. The AoS alternative (one interleaved struct per block) exists on
the ESIMD side (`gemv-gguf-quant`) and is **not** what this skill covers.

## Weight-format coverage

| Format | Block size | Scale/zero | Status | Notes |
|---|---|---|---|---|
| bf16 / fp16 | — | none | usable, no dedicated kernel here | Plain dense GEMM at small M — use `sycl-tla-dense-gemm`'s pattern, just with a small `BLK_M` |
| int4 / Q4_0 / Q4_1 | 32 | 1 fp16 scale (Q4_1 adds 1 fp16 min) | **derivation guidance only, not shipped** | Structurally simpler than Q4_K: single flat scale/min per 32-weight block, no 6-bit-packed sub-block scales. Derive from Q8_0 (below), swap the int8 copy/dequant for a 4-bit nibble-unpack (reuse Q4_K's `transform_quant` 4-bit path in `xe_mma_q4k_mainloop.hpp`, sub-8-bit overload) |
| **Q8_0** | 32 | 1 fp16 scale, **no zero** | **verified this session** | See below |
| **Q4_K** | 256 (8×32 sub-blocks) | 6-bit-packed per-sub-block scale+min, both dequantized via `d`/`dmin` | **verified, production** | 76-77% roofline on B60, 76.0% on B70 (`sycl-tla-q4k-gemm-b60` memory); `sc[s]==0` degenerate-scale bug found+fixed 2026-09-09, see below |
| **IQ2_XXS** (codebook i-quant) | 256 (8×32 groups) | fp16 `d` + 4-bit group scale, grid lookup + 7-bit signs + parity | **verified 2026-10-20** | Separate design (weights = DPAS B even at M=1, SLM fp16 grid gather, inline-vISA dequant): 75.5/68.1/61.0% at M=1/8/16 on B70, = ESIMD — see `gemv-gguf-quant/iq2-xxs/` (`references/sycl-tla.md` has the SYCL/IGC traps and the ESIMD-parity playbook) |
| **MXFP4** (OCP MX, GGUF `block_mxfp4`) | 32 | E8M0 per block (power of two) | **verified 2026-10-21** | Same weights-as-DPAS-B design as IQ2_XXS, byte → bf16x2 via SLM LUT (+ALU hybrid at M=1), `dpas.bf.bf`: 81.1/75.8/~69% at M=1/8/16 on B70 (unlocked clock) — see `gemv-mx-quant/mxfp4/` |
| Q5_K | 256 (8×32) | same 12-byte scale/min pack as Q4_K | **derivation guidance only** | Adds a packed 1-bit-per-weight "high bit" plane on top of Q4_K's 4-bit low nibble (5 bits total per weight) — same scale/min infra, different `qs`+`qh` unpack: `weight = qh_bit<<4 | nibble` |
| Q6_K | 256 (16×16, or 2×128 in ggml's actual grouping) | per-sub-block scale only (no min), 8-bit scale format (not 6-bit-packed) | **derivation guidance only** | 6 bits/weight (4-bit low + 2-bit high plane), different scale block size than Q4_K/Q5_K — do not assume Q4_K's 12-byte `sc[]` layout applies |

**In/out dtype**: bf16 or fp16 (matches the rest of this repo's dtype
convention). **Accumulator is always fp32** — every mainloop here uses
`ElementAccumulator = float` regardless of weight format (matches
`xe_mma_q4k_mainloop.hpp`'s existing convention; state this explicitly in
any new kernel rather than assuming it).

## Q8_0 — this session's new verified example

Derived from `q4k_gemm_cutlass_mainloop.cpp`/`xe_mma_q4k_mainloop.hpp`
**reusing the mainloop header verbatim** — despite the `MainloopIntelXeXMX16Q4K`
name it is generic per-group `ConvertAndScale`(`WithZero`) dequant, not
Q4_K-specific; no new header was needed. Q8_0 (32 signed int8 weights + 1
fp16 scale, no zero-point) is structurally simpler than Q4_K: `sizeof_bits
>= 8` takes the mainloop's *generic* `transform_quant` overload (no nibble
unpacking at all), and the 3-tuple `<ElementInputA, ElementScale,
StrideScale>` `ConvertAndScale` mode (no `ElementZero`/`StrideZero`) is a
real, upstream-confirmed mode — see
`examples/02_bmg_gemm_mixed_dtype/02_bmg_gemm_bf16_s8_bf16.cpp` in the
sycl-tla repo itself.

**Layout differs from Q4_K on purpose**: Q4_K uses `ColumnMajor` weight +
a transposed `XE_2D_U4x32x16_LD_T` copy atom. No U8 transpose atom of a
matching shape exists in this checkout (`include/cute/arch/copy_xe_legacy_U8.hpp`
only has 32x4/32x8/16x32/16x16/16x8 `_LD_T` variants) — Q8_0 instead uses
`RowMajor` weight + non-transposed `XE_2D_U8x32x32_LD_N`, following the
stock `bf16_s8_bf16.cpp` example's own convention. Still a flat SOA
`qs[N*K]` buffer (K-fastest per row), just without transpose-on-load.

**Also had to switch `TileShape`/`SGLayout` away from Q4_K's B70-tuned
`(64,512,32)`/`(1,32,1)`** — that config was tuned around the U4 copy
atom and hit a `size<1>(B) == size<2>(C)` static-assert (copy-atom
fragment shape mismatched the MMA operand tile) with the U8 atom's
32-wide block. Using the stock `bf16_s8_bf16.cpp` example's own
`TileShape<256,256,32>`/`SGLayout<8,4,1>` instead — **the lesson
generalizes**: a copy atom needs the `TileShape`/`SGLayout` it's already
validated against, not another kernel's tuned config for a different
dtype/atom (see `sycl-tla-build`'s build-failure table).

**Verified correct** (`errors=0`, this repo's `abs_diff>1.0 AND
rel>2%` gate) at 4096³, non-square (4096×8192×2048), and small/unaligned
(100×512×1024) shapes. **NOT performance-tuned** — measured ~4.2 TFlop/s at
4096³ with the borrowed stock tile shape (vs. Q4_K's 118.9 TFlop/s), far
below what a dedicated sweep would likely reach; a build warning
(`Undefined function ..._2d_block_prefetch_8b_4r32x2...`) suggests one
prefetch shape isn't lowered cleanly by this IGC version, a plausible
contributor. Treat this as "the pattern generalizes and is correct," not
as a tuned kernel — a `TileShape`/`SGLayout`/`PipelineStages` sweep
(same methodology as `sycl-tla-dense-gemm`/Q4_K's B70 retune) is the next
step if this format needs production performance.

## Q4_K correctness gotcha: `sc[s]==0` degenerate scale (found + fixed 2026-09-09)

A real correctness bug, not a tuning issue, latent in `q4k_gemm_cutlass_mainloop.cpp`'s
`initialize_q4k_weights()` (and therefore in the mainloop's whole affine-
dequant approach) since this asset was first written — found via a real
Design Loop run (`q4k_gemv_sycltla_m48_n14336_k4096`) at production scale
(N=14336), not by this asset's own correctness check (see why below).
`sc[s]==0` is a **legal, common** Q4_K value (the 6-bit scale field,
uniform-random in this asset's own generator — ~1/64 of sub-blocks). When
it occurs, `scale_v = d*sc[s] == 0`, and the true dequant is
`w = q*0 - dmin*mn[s] = -dmin*mn[s]` — a **q-independent constant**. But
the mainloop's affine form `(q-zero)*scale` cannot express a nonzero
constant when `scale==0` (`zero*0==0` regardless of `zero`), so every
weight in that sub-block silently dequants to 0 instead. **Fix**:
substitute a tiny nonzero pseudo-scale (`kEps=1e-6`) and re-solve
`zero=dmin*mn[s]/kEps`, so `(q-zero)*kEps = q*kEps - dmin*mn[s]` recovers
the constant to within `|q*kEps|` (negligible, q∈[0,15]) — now applied in
`initialize_q4k_weights()`, verified against an independent, from-scratch
arithmetic check (not this asset's own `verify()`, which shares the same
precomputed scale/zero buffers between kernel and reference and so cannot
by itself catch this class of bug — see below).

**Why the original asset's own 4096³ "errors=0" never caught this**: its
`generate_q4k_matrix()` deliberately uses a *tiny* `dmin` range
(0.0001-0.001, chosen to avoid an unrelated fp16-rounding false-positive —
see the file's own comment) — so the true `-dmin*mn[s]` constant tops out
around 0.063 in magnitude, far below the coarse whole-matrix verify gate's
`abs_diff>1.0` threshold. The Q4_K GEMV run that found this used a much
wider, more realistic range (`dmin∈[-0.5,0.5]`, giving constants up to
~31.5), which the run's per-element default tolerance gate (not this
asset's own coarse check) actually caught. **If you port this mainloop to
a new contract with a wider dmin range than this asset's own synthetic
generator, re-verify against an independent reference — this asset's own
`Disposition: Passed` output is not sufficient evidence the fix (or any
future change to this dequant path) is correct**, since its internal
`dequantize_B()`/`verify()` reads the SAME precomputed `scale`/`zero`
arrays the kernel does, not an independent recomputation from `d`/`dmin`/
`sc`/`mn` — a bug in that shared precompute step is invisible to it by
construction.

## Golden-ULT slot requirements for sycl-tla kernels (queue fidelity + rotation)

Two MANDATORY contract rules when one of this skill's kernels is wired into
a golden-ULT `kernel_slot.cpp` (full details in
`sycl-tla-build/SKILL.md`'s golden-ULT sections):

1. **Pass the framework queue into the CUTLASS adapter** —
   `g_gemm_op->initialize(args, ws, &q); g_gemm_op->run(&q);`. The no-stream
   `run()` lands on `compat::get_default_queue()`, a DIFFERENT queue from
   the one the framework times/waits, so the measurement silently degrades
   to host launch overhead (~5-10 μs/call, 20x too fast) while correctness
   and determinism still pass. Three real runs reported impossible
   450-750%-of-roofline numbers this way before root-causing (2026-09-09);
   the tell is a measured latency invariant to rotation count N and/or
   fluctuating at host-enqueue scale.
2. **Self-rotate the repacked-weight intermediate** — a weight-stationary
   design's dominant traffic must be rotated through
   `N = max(2, floor(ULT_L3_BYTES / bytes_per_copy) + 2)` copies via an
   internal call counter (see `impl_agent.md`). Measured cache capacity on
   the reference box is ~26 MB (`tools/cache_probe`), and a strict
   ping-pong of >=16 MB buffers reads at full DRAM speed, so alternation is
   a working cache-defeat. The roofline classifies this op as
   **memory-bound** (AI~172 << ridge ~268), so the BW ceiling is the target
   — and the current Q4_K small-M kernel measures only **~33-36% of that
   memory roofline** with the queue fix (~56-60x over the Python baseline),
   i.e. ~2-3x of real headroom remains (rotation costs ~6%, kept as
   measurement insurance). Note the honest floor for the repacked design is
   ~77 μs, not the contract-bytes 59 μs: fp32 scale/zero raise real
   per-call traffic to ~45 MB vs the 34.8 MB the roofline prices — so
   narrowing S/Z storage (e.g. fp16 with in-mainloop widen) is a
   traffic-reduction lever, as is any BW-utilization improvement.

## Small-M-not-M=1 framing

The ESIMD side's rationale for multi-row decode batching (`m_eff>=4` DPAS
gate, speculative-decode verify widths M=2..32) applies conceptually here
too — but **no sycl-tla DPAS multi-row precedent has been verified in this
repo yet**. Every kernel above was measured at GEMM-scale M (100-8192), not
swept at small M specifically. This is flagged as genuinely open, not
silently assumed to transfer — if you're optimizing a real small-M
sycl-tla case, expect to re-derive the M-scaling behavior rather than
citing a number from this skill.

## Related skills

| Skill | Relevance |
|---|---|
| `esimd-quantized-gemv` | ESIMD small-M decode batching — the `m_eff>=4` gate rationale |
| `gemv-gguf-quant` | ESIMD GGUF Q4_K/Q5_K/Q6_K/Q8_0 GEMV — the AoS-layout, >95%-roofline reference this skill's formats are named after |
| `quantized-gemm-gemv-patterns` | Decision layer: oneDNN vs fused-ESIMD vs DPAS-accelerated GEMV, applies before choosing sycl-tla at all |
| `sycl-tla-dense-gemm` | The undequantized (bf16/fp16) GEMM pattern this skill's TileShape/SGLayout axes are shared with |
| `sycl-tla-build` | Compile flags, GRF setup, the copy-atom-mismatch failure signature |

## `assets/`

- `q4k_gemm_cutlass_mainloop.cpp` + `xe_mma_q4k_mainloop.hpp` — Q4_K,
  verified production (118.9 TFlop/s / 76.0% of B70 roofline).
- `q8_0_gemm_cutlass_mainloop.cpp` — Q8_0, verified correct, unoptimized
  (see above). Reuses `xe_mma_q4k_mainloop.hpp` — no separate header shipped.
