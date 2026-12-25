---
name: mxfp4-gemv
description: >
  MXFP4 (OCP microscaling FP4 E2M1 + per-32 E8M0 scale; GGUF block_mxfp4) weight x BF16
  activation GEMV / small-M GEMM (M=1, 8, 16) on Intel Xe2 BMG (measured on B70), BF16 output,
  in BOTH ESIMD and sycl-tla: 85.8/77.4/72.8% (ESIMD) and 81.1/75.8/~69% (sycl-tla) of DRAM
  roofline at N=K=4096. Use for any MXFP4 / FP4-E2M1 weight GEMV, for byte -> bf16x2 dequant
  (SLM LUT vs ALU vs hybrid), or as the simplest worked example of the "weights as DPAS B"
  GEMV skeleton. Sub-skill of gemv-mx-quant.
---

# MXFP4 GEMV / small-M GEMM (ESIMD + sycl-tla)

`y[M][N] (bf16) = x[M][K] (bf16) · W[N][K]ᵀ`, W in **MXFP4** (GGUF `block_mxfp4`: `uint8 e;
uint8 qs[16]` per 32 weights, 4.25 bpw; `w[j] = kv[qs[j]&15]·2^(e-128)`, `w[j+16] =
kv[qs[j]>>4]·2^(e-128)`, `kv = {0,1,2,3,4,6,8,12, 0,-1,..,-12}`). DPAS bf16, fp32 accumulate.
Much easier than IQ2_XXS (no codebook, no signs): the first build of the IQ2 skeleton
already beat the targets; this file is the whole story.

## Results (B70, N=K=4096, 24 rotating weight copies, % of 587.4 GB/s; median of 2000)

| kernel | M=1 | M=8 | M=16 |
|---|---|---|---|
| ESIMD `assets/esimd_mxfp4.cpp` | DQ=3: 17.71 µs **85.8%** | DQ=3: 19.90 µs **77.4%** | DQ=0: 21.46 µs **72.8%** |
| sycl-tla `assets/sycltla_mxfp4.cpp` | DQ=3: 18.75 µs **81.1%** | DQ=0: 20.31 µs **75.8%** | DQ=0 PFL2=1: 22.08 µs **69.9%** |

Conditions: card1 of the box, **clock NOT locked** (2150–2800 MHz seen; sudoers covered card0
only). Numbers are the fast mode of repeated processes: M=1 and sycl-tla M=8 were identical
in every process, but M=16 (both backends) and ESIMD M=8 are **bimodal per process** — e.g.
ESIMD M=16 21.46 µs in 3 of 6 processes and 25.3–27.5 in the others, sycl-tla M=16 22.08 vs
25.4–28.2 µs. Cause not established (unlocked clock is the leading suspect: the most
compute-heavy configs are the affected ones). Re-measure with a locked clock before quoting.
All configs KT=32, RB=8 (defaults), `-doubleGRF` (ESIMD) / `-ze-opt-large-register-file` (SYCL).
Build + run all six: `assets/reproduce.sh` (`ZE_AFFINITY_MASK` picks the GPU).

## Design (= `gemv-gguf-quant/iq2-xxs/references/design.md` skeleton, deltas only)

1. Weights = DPAS **B** (lane = output row), x = A (RC = min(M,8), M=16 → 2 tiles). Persistent
   WG of KT threads along K × RB 16-row blocks, 2-slot register ring, LATE1, FMALAG — unchanged.
2. Device layout = SoA split, zero extra bytes: `qs [N][K/32][16]` (original bytes, each row a
   contiguous K/2 B stream → transposed 2D load 16 rows × 8 dwords), `e [N/16][K/32][16]`
   (a block's 16 row scales = one 16 B line).
3. **One qs byte = one VNNI dword**: byte j holds elements (j, j+16), so B row r of chunk c is
   (elem 8c+r, elem 8c+r+16). The **A fragment is permuted once** at load time to the same
   pairing (`a[2r] = x[8c+r]`, `a[2r+1] = x[8c+r+16]`) — no repack of the GGUF bytes.
4. Decoded values are pre-scaled by 2^-14 so the E8M0 scale becomes a pure bit build:
   `scale = as_float((e + 14) << 23)` (= 2^(e-113)); applied once per 32-block after the
   2 chained DPAS (`acc += scale · cg`).
5. Decode modes (`-DDQ=`): **0** SLM LUT `tab[byte]` → bf16x2 (1 KB table, one VS=1
   `slm_gather` per dword); **1** ALU (nibble → fp16 bit build `(v&7)<<9 | (v&8)<<12`, the fp16
   subnormal handles E2M1's e=0 case, then f32 → bf16); **3** hybrid: bytes 0,1 of each qs
   dword via LUT, bytes 2,3 via ALU (spreads the work over the SLM and ALU pipes).

## What was measured (choose the decode per M and backend)

| M | ESIMD DQ=0 / 1 / 3 | sycl-tla DQ=0 / 1 / 3 |
|---|---|---|
| 1 | 82.4 / 76.0 / **85.8%** | 80.6 / 75.6 / **81.1%** |
| 8 | 73.9 / 71.8 / **77.4%** (KT=16 DQ0: 75.0) | **75.8** / – / 60.1% (KT=16: 68.1 / 55.2) |
| 16 | **72.4** / 68.2 / 63.0% | **68.5** / 45.3 / 53.7% (PFL2=1: 69.9) |

- Pure ALU decode is the slowest everywhere; pure LUT is never the best at M=1.
- The hybrid helps where the kernel is lookup-limited (M=1, ESIMD M=8) and hurts at M=16
  and in sycl-tla at M≥8 (cause not investigated).
- Lookup-rate observation (**unlocked clock, card1, `assets/probes/lut_wide_probe.cpp`**):
  VS=1 SIMD16 ≈ 381 G lane-lookups/s; SIMD32 and SIMD64 VS=1 gathers delivered *fewer*
  lanes/s (184 / 92 G) — wider VS=1 gathers did not help. At ~381 G/s the 8.4M byte lookups of
  one 4096² MXFP4 matrix are ~22 µs > the 15.3 µs DRAM floor — consistent with the LUT/ALU split
  winning at M=1. The same probe's VS=4 mode read 3.59 lanes/clk/core here vs 7.46 locked
  (`skills/HW/bmg-b70`), so treat these absolute rates as ~2× pessimistic until re-run locked.

## Not tried yet (open)

Locked-clock re-measure of M=8/16; DQ split ratio other than 2:2 (e.g. 3:1); KT/RB/PFL2 sweeps
beyond the defaults; sycl-tla inline-vISA (SIMD32) decode as in IQ2's `MBV=6`.

## Assets

| file | what |
|---|---|
| `assets/esimd_mxfp4.cpp` | ESIMD kernel (knobs: MM, DQ, KT, RB, LATE1, FMALAG, PFL2, REDALL) |
| `assets/esimd_nvfp4.cpp` | NVFP4-style variant (e2m1 + one e4m3 scale per 16): device byte order puts one 16-group in each 16-k DPAS chunk, so the scale is one FMA per DPAS; same knobs. Internal platform numbers: `an internal-only file` |
| `assets/sycltla_mxfp4.cpp` | sycl-tla kernel (CuTe transposed 2D load, inline-vISA `dpas.bf.bf` with B as UD, split-barrier reduction with rotating reducers) |
| `assets/mxfp4_common.hpp` | format, fp64 reference, e16 repack, rotation, timing, bf16-aware check |
| `assets/build.sh`, `run.sh`, `reproduce.sh` | AOT bmg build (`$SYCLTLA` for the sycl-tla path), runner, the six configs above |
| `assets/probes/lut_wide_probe.cpp` | SLM lookup-rate probe (IQ2 `lut_probe` + SIMD32/64 VS=1 modes 10/11) |

> Path legend: `an internal-only file...` is the repository-root `embargo/` mirror of internal-only
> kernel_optimizer files: `embargo/` in the standalone repo, `embargo/skills/optimization/kernel_optimizer/`
> from the LAIATH repository root (workflow agents: the EMBARGO_DIR input). `<ko>/...` is the
> kernel_optimizer root. An open-source tree has no `embargo/`; such paths are then absent by design.
