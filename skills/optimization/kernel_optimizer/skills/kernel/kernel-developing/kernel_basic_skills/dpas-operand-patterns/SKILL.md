---
name: dpas-operand-patterns
description: "Use this skill when writing, loading operands for, or storing results from XMX DPAS instructions on Intel Xe2/Xe3 GPU using SYCL ESIMD. Covers all four DPAS operand load patterns (lsc_load_2d, lsc_gather, VNNI packing), scatter/store write-back, Usage 1 vs Usage 2 orientation, and the SOA property of lsc_gather. Applicable to any kernel using DPAS: GEMM, attention, convolution, etc."
---

# DPAS Operand Patterns

Reference for loading and storing DPAS operands on Intel Xe2/Xe3 via SYCL ESIMD.
The DPAS register contract is identical on Xe2 and Xe3 (confirmed on Xe3-PTL — see `skills/HW/<platform>/SKILL.md`).
All patterns are validated in `assets/fp16_dpas_ult.cpp` (4 test cases, all PASS).
Internal platform notes (fp8 / fp4 / block-scaled DPAS, paired DPAS): `an internal-only file`.

**MANDATORY before writing any `config_2d_mem_access`/`lsc_load_2d`/
`lsc_store_2d` call in this or any DPAS-consuming kernel**: read
`kernel_basic_skills/esimd-lsc-2d-gather-scatter/SKILL.md`'s Surface
Descriptor + Common Pitfalls sections FIRST. That skill is the single
source of truth for offset units (x=elements, y=rows, width/pitch=bytes-minus-1,
height=rows-minus-1; 2026-11-16 Correction: the old text wrongly gave height in bytes), alignment, and tile-size limits — this file only covers
what to DO with the loaded tile (DPAS operand roles), not the addressing
contract itself. A past run spent ~12 call sites across 6 files getting
these units wrong (32B-vs-64B minimum width, base-pointer-advance instead
of `set_x()`, wrong pitch) specifically because this cross-reference
didn't exist yet and the addressing skill was never recommended alongside
this one — see `sdp-kernels/references/thread-tile-patterns.md`'s
sibling notes and the fix history below.

---

## DPAS Register Contract (FP16, Xe2/Xe3)

```cpp
// xmx::dpas<SD, RC, Tacc, Tc, Tb, Ta>(acc, b_tile, a_tile)
// This example uses SD=8, RC=8; other RC values must be a legal combination for the target and types, RC is not fixed at 8
// FP16: SD=8 systolic steps × 2 fp16/step = 16 K-elements per call
xmx::dpas<8, 8, sycl::half, sycl::half, sycl::half, sycl::half>(acc, b_tile, a_tile)
```

**Parameter-order Correction (2026-11-16)**: the old comment swapped RC/SD and said RC is fixed
at 8. Checked against the `dpas<SystolicDepth, RepeatCount,...>` declaration in oneAPI 2026.1
`sycl/ext/intel/esimd/xmx/dpas.hpp`. Both parameters in the example are 8, so the original example
did not change because of this, but applying it to an M1 small repeat would mislead.

| Register | Type | Size | Layout | Role |
|----------|------|------|--------|------|
| `a_tile` | `simd<half, 8*16>` | 128 half | `[m*16+k]` row-major | 8 M-rows × 16 K-cols |
| `b_tile` | `simd<half, 16*16>` | 256 half | `uint32[k_pair*16+n]` VNNI | 16 K-elems × 16 N-cols |
| `acc`    | `simd<half, 8*16>` | 128 half | `[m*16+n]` row-major | 8 M-rows × 16 N-cols |

Result: `acc[m*16+n] += sum_k  a_tile[m*16+k] * b_tile_fp16(n,k)`

> **Arg order**: `dpas(acc, b_tile, a_tile)` — b_tile is 2nd, a_tile is 3rd. Easy to mix up.

---

## Two Usage Orientations

### Usage 1 — Standard (M=8, N=16, K=16)

```
A[M×K] → a_tile     B[N×K] or B_T[K×N] → b_tile
dpas(acc, b_tile, a_tile) → acc[m*16+n] = C[m,n]   (direct store)
```

### Usage 2 — Swapped (M=16, N=8, K=16)

Swap roles: A→b_tile (gather VNNI), B→a_tile (load_2d or gather).
Useful when N < 16 at the DPAS call level.

```
A[M×K] → b_tile (gather VNNI, 16 M-lanes)
B[N×K] → a_tile (load_2d or gather)
dpas(acc, b_tile=A_vnni, a_tile=B) → acc[n*16+m] = C[m,n]  (TRANSPOSED — needs scatter write-back)
```

---

### Note — weights as B at tiny M (dequant-heavy GEMV)

For M=1..16 GEMV whose cost is dequant, put the **dequantized weight tile in B** (16 lanes =
16 output rows, from a *transposed* 2D load of the packed weights) and x in A with
RepeatCount = M. In sycl-tla, re-type CuTe's `XE_DPAS_TT` B operand as `uint32×8` per WI
(CuTe's `ushort16` splits each dword across 2 WIs). Worked example + latency numbers:
`kernel_specific_skills/gemv-gguf-quant/iq2-xxs/references/design.md`.

## VNNI Layout (b_tile)

```
b_tile uint32[k_pair * 16 + n_col] = packed { fp16[n_col, k_pair*2], fp16[n_col, k_pair*2+1] }
  k_pair = 0..7  (outer, stride 16)
  n_col  = 0..15 (inner, stride 1)
```

---

## lsc_gather SOA Property (key insight)

`lsc_gather<T, NElts, DS, L1H, L2H, N>(ptr, offsets)` returns `simd<T, N*NElts>` in **SOA** layout:

```
result[elem * N + lane]  =  T at  ptr[ byte_offset[lane] + elem * sizeof(T) ]
```

This SOA property is what makes gather produce DPAS-ready layouts without register repack:
- For **b_tile** (B[N,K]): use N rows as lanes → `result[k_pair*16+n]` = VNNI
- For **a_tile** (B_T[K,N]): use K rows as lanes with fp16/u16 type → `result[e*16+k]` = N-outer a_tile

---

## Four Load Patterns

### Pattern 1: a_tile from A[M×K] — lsc_load_2d, no transform

```cpp
xesimd::config_2d_mem_access<sycl::half, 16/*BW=K*/, 8/*BH=M*/, 1> payA(
    A, K*2u-1u, M-1u, K*2u-1u, 0u, 0u);
simd<sycl::half, 8*16> a_tile = xesimd::lsc_load_2d<
    sycl::half, 16, 8, 1, false/*T*/, false/*VNNI*/, cached, cached>(payA);
// a_tile[m*16+k] = A[m, k]  ✓
```

### Pattern 2: b_tile from B_T[K×N] — lsc_load_2d VNNI=true

```cpp
xesimd::config_2d_mem_access<sycl::half, 16/*BW=N*/, 16/*BH=K*/, 1> payB(
    B_T, N*2u-1u, K-1u, N*2u-1u, 0u, 0u);
simd<sycl::half, 16*16> b_tile = xesimd::lsc_load_2d<
    sycl::half, 16, 16, 1, false, true/*VNNI*/, cached, cached>(payB);
// b_tile uint32[k_pair*16+n] = {B_T[k*2,n], B_T[k*2+1,n]}  VNNI ✓
```

### Pattern 2b: fp8 B[K×N] ("Layout-B") in SIMT SYCL — 8-bit VNNI 2D block load

For fp8 weights stored as K rows of N bytes (the Xe2 MoE GEMMs' Layout-B), the plain-SYCL builtin
`__builtin_IB_subgroup_block_read_flat_transform_u8_k32` (and `..._k32v2` / `..._k32v4` for 2 / 4
adjacent 16-column tiles) gives lane = column n, dword i = K rows 4i..4i+3 (byte j = row 4i+j):
the same registers as 16-B row loads of the [N][K] layout, so fp8 -> fp16 conversion and the DPAS
B operand code stay unchanged. Helpers, byte-truth check and the tiling numbers (own whole 64-B
lines per WG): `../../kernel_specific_skills/megakernel-decode/assets/layout_b/` and
`../../kernel_specific_skills/megakernel-decode/references/framework-weight-layouts.md`.

### Pattern 3: b_tile from B[N×K] — lsc_gather u32/NElts=8, N-lanes

```cpp
// N=16 lanes (one per output N-column), NElts=8 k-pairs per lane (= 16 fp16 = K)
const uint32_t* B_u32 = reinterpret_cast<const uint32_t*>(B);
simd<uint32_t, 16> b_off;
for (int n = 0; n < 16; n++)
    b_off[n] = (uint32_t)(n_base + n) * K * 2u;  // byte offset to B[n, k_start]
simd<sycl::half, 16*16> b_tile;
b_tile.template bit_cast_view<uint32_t>() =
    xesimd::lsc_gather<uint32_t, 8,
        xesimd::lsc_data_size::u32,
        xesimd::cache_hint::cached, xesimd::cache_hint::cached,
        16, uint32_t>(B_u32, b_off);
// SOA: result_u32[k_pair*16+n] = {B[n,k+k_pair*2], B[n,k+k_pair*2+1]}  VNNI ✓
```

### Pattern 4: a_tile from B_T[K×N] — lsc_gather fp16/u16, K-lanes

`lsc_load_2d transpose=true` is **rejected for fp16** at compile time. Use fp16 gather instead:

```cpp
// K=16 lanes (one per K-row of B_T), NElts=8 fp16 per lane (= one full row = N elements)
// SOA: result[e*16+k] = B_T[k][e] = B[e,k]  → matches a_tile[n*16+k]=B[n,k] directly ✓
// WARNING: do NOT use lsc_gather<uint32_t,4> — uint32 packs {B[n_u32*2,k], B[n_u32*2+1,k]}
//   (different N rows, same k) which does NOT match a_tile uint32 layout (same N, adjacent k).
simd<uint32_t, 16> a_off;
for (int k = 0; k < K; k++)
    a_off[k] = (uint32_t)k * (uint32_t)N * 2u;  // byte offset to B_T[k, 0]
simd<sycl::half, 8*16> a_tile =
    xesimd::lsc_gather<sycl::half, 8,
        xesimd::lsc_data_size::u16,
        xesimd::cache_hint::cached, xesimd::cache_hint::cached,
        16, uint32_t>(B_T, a_off);
// a_tile[n*16+k] = B[n, k]  ✓  (no bit_cast_view, no register repack)
```

---

## Store / Write-back Patterns

### Usage 1 write-back — lsc_store_2d (acc is direct C[m,n])

```cpp
xesimd::lsc_store_2d<sycl::half, 16, 8,
    xesimd::cache_hint::write_back, xesimd::cache_hint::write_back>(
    C, N*2u-1u, M-1u, N*2u-1u, (uint32_t)n_start, (uint32_t)m_start, acc);
```

### Usage 2 write-back — lsc_scatter fp16/u16 (acc is transposed C[n,m])

`acc[ni*16+mj] = C[mj, ni]`. Scatter SOA: `data[e*16+lane]` → `ptr[offset[lane] + e*sizeof(half)]`.
Setting `offset[mj] = mj * N * sizeof(half)` and `data = acc` works directly — no repack needed.

```cpp
// SOA: data[e*16+mj] → C[mj, e]
// data[e*16+mj] = C[mj,e] = acc[e*16+mj]  → data = acc directly ✓
simd<uint32_t, 16> sc_off;
for (int mj = 0; mj < 16; mj++)
    sc_off[mj] = (uint32_t)(m_base + mj) * N_total * 2u + (uint32_t)n_base * 2u;
xesimd::lsc_scatter<sycl::half, 8,
    xesimd::lsc_data_size::u16,
    xesimd::cache_hint::write_back, xesimd::cache_hint::write_back,
    16, uint32_t>(C, sc_off, acc);
// acc passed as data directly — no register repack ✓
```

---

## Summary: No-Shuffle Rules

| Operation | Method | Shuffle needed? |
|-----------|--------|-----------------|
| a_tile ← A[M,K] | `lsc_load_2d` no-transform | none |
| b_tile ← B_T[K,N] | `lsc_load_2d` VNNI=true | none (hardware) |
| b_tile ← B[N,K] | `lsc_gather<u32,8,u32,N=16>` N-lanes | none (SOA=VNNI) |
| a_tile ← B_T[K,N] | `lsc_gather<half,8,u16,N=16>` K-lanes | none (SOA=N-outer) |
| store C (Usage 1) | `lsc_store_2d` | none |
| store C (Usage 2) | `lsc_scatter<half,8,u16,N=16>` M-lanes | none (SOA matches acc) |

**All six operations are shuffle-free when using the correct gather/scatter type and lane axis.**

---

## Asset

| File | Purpose |
|------|---------|
| `assets/fp16_dpas_ult.cpp` | Unit test for all 4 load patterns + scatter write-back. All cases PASS. |

Compile and run:
```bash
icpx fp16_dpas_ult.cpp -o fp16_dpas_ult.exe \
  -fsycl -fsycl-targets=spir64_gen \
  -Xs "-device <ptl|bmg> -options -doubleGRF"
powershell.exe -Command "& './fp16_dpas_ult.exe'"
```
(device target follows the resolved platform — `ptl` for Xe3-PTL contracts, `bmg` for Xe2-BMG)

---

## DPAS type combinations (from the ESIMD spec + headers)

`xmx::dpas<SD, RC, T, CT, BT, AT>(acc, b_tile, a_tile)` - the spec's
"Possible type combinations for xmx::dpas()" table is the authority; the
Xe2/Xe3-relevant core set (bf16/fp16 data with fp32 accumulate) is:

- `T=float, CT=float, BT=bf16, AT=bf16` - the workhorse bf16 decode/gemm
  shape (SD=8, RC=8 on Xe2/Xe3 per `skills/HW/` DPAS convention)
- `T=float, CT=float, BT=fp16, AT=fp16`
- fp16 with fp16 accumulate variants exist but are numerically lossy for
  long reductions - accumulate in fp32

Matrix packing is explicit in the spec ("Input and output matrices
representation as simd vectors"): the `A`/`C`/`Result` operands use
**horizontal packing** (each M-row contiguous), while the `B` operand uses
**vertical packing** (K-major columns) - this is exactly what the VNNI
`lsc_load_2d` transform produces (see "VNNI Layout" above). When assembling
operands manually, get the packing direction wrong and DPAS silently reads
garbage - the spec's diagrams are the reference.

## Cross-reference

For the SDP/attention-specific application of these operand contracts (the
regime decision, QK^T/PV tile shapes, page-boundary-safe tiling, 2D-VNNI
discipline, launch batching), see
`kernel_specific_skills/sdp-xmx-dpas-patterns` — this skill stays at the
operand/instruction level; that one carries the kernel-family-level playbook.

---

## Field-proven notes (B70 + oneAPI 2026.1, 2026-08-18 — from the paged-prefill debug)

These were empirically verified with bitwise buffer-lane lookups during a
paged-GQA-prefill bring-up. The offset-unit rules themselves are NOT
repeated here — see `esimd-lsc-2d-gather-scatter/SKILL.md` (the canonical
source, confirmed correct by this bring-up's bitwise proof: `x=32` reads
dim 32, and an `lsc_gather` offset of 9,085,760 landed at byte 9,085,760,
i.e. gather offsets are bytes, not elements — matching what that skill
already documented). What follows here is what that skill does NOT cover:

- **Paged KV = base-address-only change**: the 2D load's `base` pointer
  folds the physical page (`v + phys_page*PS*KV_TOK_B + hkv*HD`); pitch /
  width / height / x / y stay identical to the contiguous case. Bitwise
  PASS against the real scrambled block_table on multiple pages.
- **ESIMD kernel I/O**: writes through `sycl::buffer` + accessor can be
  silently invisible (all-zero results). Use USM (`malloc_device`), an
  `in_order` queue, explicit `.wait()`, and `lsc_*`/`block_*` stores. The
  shipped assets' probe harnesses already follow this pattern — copy it.
- **O accumulation layout**: DPAS results per hd-slice must accumulate into
  row-major `O[m*HD + s*16 + c]`, not slice-major `O[s*128 + m*16 + c]`.
  The slice-major form looks fine at q_pos=0 (one-hot P) and breaks every
  later row ("row 0 exact, rows 1-3 wrong") — the exact symptom that cost
  an afternoon.
- **Causal boundary inside a full page**: when the causal cutoff falls in
  the middle of a page (not a partial page), the boundary TILE must still
  be masked — "page is full → unmasked" is wrong for the last tile of the
  walk. Always run the walk's final tile with the mask.
- **fp16 P for the PV A-operand** quantizes the softmax weights; vs an
  fp32-reference at 0.01 tolerance this shows up as ~2x-over at ~32/134M
  near-zero positions (max_abs stays < 0.001). Accept or split P into
  hi/lo fp16 for a strict pass.

---

## External references

- ESIMD spec DPAS section - API definition, type-combination table,
  packing diagrams, worked example:
  `https://github.com/intel/llvm/blob/sycl/sycl/doc/extensions/supported/sycl_ext_intel_esimd/sycl_ext_intel_esimd.md`
  (search "Dot Product Accumulate Systolic" / "xmx::dpas")
- DPAS example (runnable): `.../sycl_ext_intel_esimd/examples/dpas.md` (same
  GitHub tree)
- Local headers (oneAPI 2026.1):
  `C:/Program Files (x86)/Intel/oneAPI/compiler/2026.1/include/sycl/ext/intel/esimd/xmx/dpas.hpp (Linux: /opt/intel/oneapi/compiler/<version>/include/sycl/ext/intel/esimd/xmx/dpas.hpp)`

## Who supplies the VNNI word order: load flags vs staging

For 16-bit dpas the wide (B-slot) operand must arrive in VNNI word order
(each u32 = two adjacent contraction-axis values for one column). There are
exactly three suppliers; know which one your path uses:

1. **`lsc_load_2d` from global** with the `transpose` / `vnni` transform
   flags -- hardware swizzles during the load (this is why the reference
   flash-attn assets name operands `*_vnni` while never repacking them);
2. **software scatter/store** at build time (pack `low|high<<16` yourself);
3. **SLM block loads** -- NOT a supplier: `slm_block_load` returns a linear
   byte stream with no transform, so whatever feeds a wide slot through SLM
   must already be hand-packed in the exact word order the hardware wants.

The asset names are honest about the slot, not about repacking: verify with a
byte-truth dump against synthetic data when porting a staged-operand design.

> Path legend: `an internal-only file...` is the repository-root `embargo/` mirror of internal-only
> kernel_optimizer files: `embargo/` in the standalone repo, `embargo/skills/optimization/kernel_optimizer/`
> from the LAIATH repository root (workflow agents: the EMBARGO_DIR input). `<ko>/...` is the
> kernel_optimizer root. An open-source tree has no `embargo/`; such paths are then absent by design.
