# IQ2_XXS — ESIMD implementation lessons (`assets/esimd_iq2_v4.cpp`)

## Final configs (all with `EXTRA_XS=-doubleGRF`, `-DMASKARG=1 -DMB4=1 -DRSPLIT=0 -DLATE1=1`)

| M | flags | result |
|---|---|---|
| 1 | `-DKT=32 -DRB=8 -DREDALL=1` | 9.69 µs 76.3% |
| 8 | `-DKT=16 -DRB=8 -DREDALL=1` | 11.15 µs 68.1% |
| 16 | `-DKT=32 -DRB=8 -DREDALL=0 -DPFL2=1` | 12.81 µs 61.0% |

`-doubleGRF` (256 GRF, 4 threads/EU) is required here — opposite of the parent skill's
scalar Q4_K kernels, because A tiles for the whole K slice + 2-slot ring + B live in GRF.

## What made the difference (in order of size)

1. **DPAS with weights as B** (v2): 59 → 16 µs. Lane = row matches the transposed 2D load.
2. **fp16 table + ALU signs** instead of u8 table + byte→half + sign table: 16 → 13.85 µs.
3. **Persistent row blocks** KT=32 RB=8 + doubleGRF: 11.25 µs; ring refill after compute: 10.94.
4. **d repacked `[N/16][K/256][16]`** (one `block_load<fp16,16>` instead of a 16-lane gather):
   10.31 µs, first >70%.
5. **`make_b4` (MB4=1)**: the whole group's integer work done 64 lanes wide (`[l][row]`),
   so each op is 2 SIMD32 instructions instead of 4 SIMD16 ones; also stops IGC from
   narrowing `& 0xFF0` chains to 16 bit (which costs repack `mov`s). M=1 → 10.1 µs.
6. **LATE1**: M=1 9.79, M=8 11.25, M=16 12.81 µs — the big M>1 win.
7. Small ones: `FMALAG` (scale-FMA of group g-1 issued after group g's DPAS), `MASKARG`
   (0xFF0/0x7F passed as kernel args → no 16-bit narrowing; helps M=16), `PFL2=1` with
   `prefetch_2d(..., cache_hint_L1<uncached>, cache_hint_L2<cached>)` at M=16 only.

## Why ESIMD hides the dequant (what sycl-tla had to match)

Ablations at M=1: no-dequant = full = 9.69 µs (dequant fully hidden behind memory);
loads-only floor 9.27 µs. ISA: the VC finalizer gives SLM gathers ~96 issue-cycles of slack
before first use (median 112) and the d loads ~364 — about 2–3× what the SYCL path gets for
the same algorithm. ESIMD's inline integer work is also SIMD32 (fewer, wider instructions)
even though its total ALU issue cycles are *higher* than sycl-tla's.

## ESIMD traps / notes

- `slm_gather<T, N, VS>` with VS>1 returns **SoA** (`[vs][lane]`), not interleaved — this
  is what makes the VNNI layout free.
- ESIMD ablation `ABL=3` (loads only) originally skipped block 1's load under LATE1 and read
  8.12 µs (too good); fixed version reads 9.27 µs. Any ablation must keep the byte volume.
- ESIMD inline vISA works (device-only): `__asm__ volatile("mov (M1_NM, 4) %0 %%tsc(0,0)<1;1,0>"
  : "=rw"(v.data_ref()))` — the operand already expands with its region (do not append
  `(0,0)<1>`), and the asm must sit under `#ifdef __SYCL_DEVICE_ONLY__`.
- Same algorithm, sycl-tla's config (KT=32 per-block reduction) at M=8: ESIMD 11.77 µs —
  i.e. ESIMD's M=8 advantage came from the KT=16 + one-final-reduction config, which
  sycl-tla cannot schedule as well (see sycl-tla.md).

## ESIMD ideas that lost (details in attempt-log.md)

TABG/LSPLIT (global/L1 table), TSCALE (64 KB pre-scaled table), SCALEB (scale folded into
B), GPIPE (gather software pipelining), MB4=2/3/4 (wider / paired gathers with permuted A),
DLOAD2D, ALOAD (reload A per chunk), RSPLIT, v5 row-stationary decomposition, RB=16,
deeper register prefetch, std GRF, parity folded into S.
