# IQ2_XXS — sycl-tla implementation lessons (`assets/sycltla_iq2_v1.cpp`)

## Final configs (all with `EXTRA_XS=-ze-opt-large-register-file`,
`-DKT=32 -DRB=8 -DA2D=1 -DSBW=0 -DRTL=0 -DRED2=0`)

| M | flags | result |
|---|---|---|
| 1 | `-DREDALL=1 -DMBV=0 -DPFL2=0 -DTABV=3 -DAAFTER=1` | 9.79 µs 75.5% |
| 8 | `-DREDALL=0 -DMBV=6 -DFMALAG=1 -DPFL2=1 -DRBUNROLL=8 -DRROT=1` | 11.15 µs 68.1% |
| 16 | `-DREDALL=0 -DMBV=6 -DFMALAG=1 -DPFL2=1 -DRBUNROLL=8` | 12.81 µs 61.0% |

Round 1 ended at 10.42 / 11.56 / 12.81 µs (71.0 / 65.6 / 61.0%); round 2 = parity playbook below.

## Kernel shape (SYCL SPMD + CuTe Xe atoms)

- Sub-group (16 WIs) = one 16-row block; WI n = output row n. `[[sycl::reqd_sub_group_size(16)]]`.
- qs: `cute::XE_2D_U32x16x8_LD_T::copy` (transposed 2D load) → WI n gets row n's 4 groups.
- A: `XE_2D_U16x8x16_LD_N` for M ≥ 8 (`A2D=1`), `__spirv_SubgroupBlockReadINTEL<uint16_t>` for M < 8.
- d: one sub-group block read of 16 fp16 per block (d16 layout).
- DPAS: **custom `Dpas::fma`** = CuTe's `XE_DPAS_TT` inline-vISA form with **B re-typed as
  `UD` num_elts=128 (`vector_t<uint32_t,8>` per WI)**. CuTe types B as `ushort16`, whose SPMD
  layout splits each dword across 2 WIs — wrong for lane = row data.
- Dequant: plain SYCL (`MBV=0`, SIMD16 after IGC) or **inline vISA SIMD32** (`MBV=6`:
  `ror/and/add` offsets, 4 × `lsc_load.slm d32x4`, masks, `bfn.x6a` fused mask+xor).

## SYCL / IGC traps found here (each cost real time)

1. **`-doubleGRF` does nothing for SYCL kernels** (they spilled) → `-ze-opt-large-register-file`.
2. **`#if RC == 8` on a constexpr is always false** → A2D path silently never ran; with the
   macro fixed (`MM >= 8`) M=16 went 15.3 → 13.6 µs.
3. **`sycl::group_barrier()` adds a global (ugm) fence** → waits on in-flight weight loads.
   Use `__spirv_ControlBarrier(Workgroup, Workgroup, SeqCst | WorkgroupMemory)` → M=1 71%.
4. **Legacy `XE_2D_*_LD_T::PREFETCH` is not lowered** by IGC 2.22 ("Undefined function").
   `XE_PREFETCH_2D` works but hard-codes `.ca.ca` (hurt). Use
   `__builtin_IB_subgroup_createBlock2DAddressPayload` + asm
   `lsc_load_block2d.ugm.uc.ca (M1, 1) %%null:d32.8x16nn flat[%0+(0,0)]` → M=16 13.65 → 13.44.
5. **bfn LUT encoding**: `bfn.x78` was wrong; IGC's own dump uses `x6a` for `s0 ^ (s1 & s2)`
   (s0=0xAA, s1=0xCC, s2=0xF0). Derive the LUT from those constants, verify with PASS.
6. **Avec elements are raw 16-bit**: assigning a `cute::half_t` into it converts the *value*
   to an integer (silent FAIL). Assign the raw `uint16_t`.
7. **SLM vector block read** (`__spirv_SubgroupBlockReadINTEL<vector>` on a local pointer)
   returned row 0 replicated in-kernel (worked standalone). A vISA SIMD1 transposed
   `lsc_load.slm (M1_NM,1) d32x16t` with the address copied into a GRF-aligned temp
   (`slm_ld16`) is correct.
8. **Macro names clash with CuTe template parameters** (`TS`, `TSC`) → cryptic errors in
   `cooperative_gemm.hpp`. Prefix instrumentation macros (`TSTAMP`, `TSCI`).
9. Inline-asm operand wiring: a new `MBV` branch not wired into the dispatch silently fell
   back to another path; always check the ISA changed before trusting timings.
10. **Release IGC ignores `VISAOptions`** (env or `-igc_opts`); `EnableVISAPreSched` & co
    change the options line but not perf; `DisableCodeSinking`/scheduling flags leave the
    binary identical; `EnableVISANoSchedule=1` doubles the time (the finalizer scheduler is
    what matters). `-nodpsendreorder` in the SYCL options is about BTIs, not DPAS.

## Parity playbook (round 2: 71.0/65.6% → 75.5/68.1%)

Method: diff against the ESIMD twin phase by phase (see the general method file
`hw-profile-and-asm-analysis/references/isa-slack-tsc-ablation.md`).

1. **Ablations vs ESIMD at M=1**: loads-only floors 9.38 vs 9.27 µs (framework ≈ equal);
   no-dequant 9.79 vs 9.69; full 10.42 vs 9.69 → the gap is dequant↔DPAS overlap + tail.
   **L2-resident** (`COPIES=1`): 6.46 vs 6.35 µs → compute itself ≈ equal; the gap only
   shows with DRAM → timing of requests / start-up / tail.
2. **`%tsc` timestamps** per thread (entry, pre-barrier, barrier, block-0 data, block ends,
   end): sycl-tla reached the first barrier 700–1500 ticks later than ESIMD.
3. **ISA around the barrier** showed why: the SLM table copy was 2 *serial* global round
   trips per WI (load→store→load→store, IGC did not batch them), and the x-load copies were
   placed (and waited) before the barrier. Fix: **`TABV=3`** (one sub-group block read of
   the table per SG, then the stores) and **`AAFTER=1`** (x/A loads after the barrier).
   Then a **64-point knob grid** (MBV × FMALAG × NOCHAIN × TABV × AAFTER × GRF) found
   MBV=0+TABV=3+AAFTER=1 = 9.79 µs; single-knob A/B steps had been moving ±0.3 µs by noise.
4. **Final-reduction tail** measured separately (`NORED`): 0.21 µs at M=1 for sycl-tla vs ~0
   for ESIMD; at M=8 the KT=32 final reduction is SLM-bandwidth bound (128 KB/WG ≈ 0.5 µs).
5. **M=8**: ESIMD's best config (KT=16 + one final reduction) is bad for sycl-tla (its
   schedule at 2 threads/EU has ~half the SLM/DPAS slack: 12.1 µs). Staying at KT=32 with
   per-block reduction, the stragglers were sub-groups 0..7 which did *every* block's
   reduction. **`RROT=1`** rotates the reducer set with the block (2 reductions per SG);
   with MBV=6 + FMALAG=1: 11.56 → 11.15 µs = ESIMD.

Rejected in round 2 (numbers in attempt-log.md): REFG (refill earlier inside the block),
NRING=3, MBV=7 (software-pipelined vISA gathers), MBV=8 (whole block dequant up front),
NOCHAIN, std GRF, KT/RB sweeps, RBI (row blocks interleaved across WGs), SYNCB (loose
per-block WG sync), RED4 (distributed final reduction + shuffles), REDBL (vISA uniform-address
SLM block-load reduction — correct, not faster), REDAT (SLM fp32 atomics — ~2× slower),
RALL8 (unpadded 128 KB REDALL with the table overlaid by the last block), XBR (one block
read for x), scheduler flags.

## Reusable inline-vISA snippets in the asset

`Dpas::fma` (B as UD), `pf_blk` (uc.ca 2D prefetch), `group_full_bfn` / `grid_gather` +
`sign_bfn` (SIMD32 dequant), `slm_ld16` / `slm_st16` / `slm_ld64` (uniform-address SLM block
messages via a GRF-aligned address temp), `wg_barrier_local`, `TSTAMP` (`%tsc`).
