# IQ2_XXS GEMV — shared design (ESIMD and sycl-tla implement the same algorithm)

## 1. Format (GGUF `block_iq2_xxs`) and device layout

Per 256-weight super-block: `ggml_half d; uint16_t qs[32];` = 66 B → 2.0625 bpw.
`qs` viewed as 8 × (u32 `lo`, u32 `hi`), one pair per 32-weight group:

- `lo` bytes l=0..3: grid index into `iq2xxs_grid[256]` (u64 = 8 bytes ∈ {8,25,43}).
- `hi` bits 7l..7l+6: 7-bit sign index; the 8th sign is **even parity** (`ksigns_iq2xs`).
- `hi` bits 28..31: 4-bit group scale, `db = d * (0.5 + s) * 0.25 = d * (0.25 s + 0.125)`.

Device layout = SoA split of the same bytes (zero extra bytes):
`qs [N][K/32][2] u32` (original order) and `d` reordered to `[N/16][K/256][16]` fp16
(the 16 rows of one DPAS block share one 32 B line → one block load instead of a gather).
At N=K=4096 the weights are 4.33 MB — **fits in the ~26 MB L2**, so the harness rotates 24
copies to measure DRAM; `COPIES=1` gives the L2-resident (compute-bound) number on purpose.

## 2. DPAS mapping (why DPAS at M=1)

The per-weight work is lookup + sign; the multiply is trivial. Putting the dequantized tile
on the XMX keeps XVE for integer work only:

- **B (weights)** = 16 k × 16 rows, fp16 VNNI: dword row `r` of B, lane `n` = weights
  (k=2r, 2r+1) of output row n. **lane = output row** — exactly what a *transposed* 2D load
  of qs gives (16 rows × 8 dwords, lane = row).
- **A (activations)** = M rows × 16 k (RepeatCount = M, M ≤ 8; M=16 → 2 tiles `MT=2`).
  All A tiles of a thread's K slice are loaded once and stay in registers.
- Per 32-weight group: 2 chained `dpas.8xM` (16 k each) into `cg`, then
  `acc += db * cg` (one FMA per row per m). DPAS dependent-chain latency ~57 clk.

## 3. Lookup: fp16 grid table in SLM, VS=4 gather

Table = 256 entries × 8 fp16 = 16 B per entry = 4 KB, copied to SLM once per WG.
`goff = ((lo >> 8l) & 255) << 4` (as `ror(lo, (8l+28)&31) & 0xFF0`), then one
`slm_gather<uint32_t, 64, 4>(goff)` (16 lanes × 4 dwords). **VS>1 gathers return SoA**
(`[kp][lane]`), i.e. dword kp of all 16 rows contiguous = B row `4h+kp` directly. Measured
rate (clock locked): ~7.46 lanes/clk/Xe-core for VS=4. Alternatives measured slower:
GRF `iselect` lookup 1.5 lanes/clk/core, global/L1 table, split SLM/L1, pre-scaled 64 KB
table, interleaved table copies.

## 4. Signs on the ALU (no second table)

`s7 = (hi >> 7l) & 127`, `S = s7 | (s7 << 15)` (sign j lands at bit j and bit j+15), then
for VNNI dword kp (halves 2kp, 2kp+1):

```
B[kp] = G[kp] ^ ((S << (15 - 2kp)) & 0x80008000)      kp = 0, 1, 2
B[3]  = G[3]  ^ ((S << 9) & 0x8000) ^ (cbit(s7) << 31)  // 8th sign = parity
```
Keep the parity **off** the S chain: folding it into S saves 3 instructions but makes all
four masks wait on `cbit` — measured 6% slower. Xe `bfn` can fuse mask+xor:
`bfn.x6a dst G MK 0x80008000` = `G ^ (MK & 0x80008000)` (vISA LUT s0=0xAA, s1=0xCC, s2=0xF0).
A 2 KB sign-bit table (second VS=4 gather) halves the ALU but was slower.

## 5. Work decomposition

- Thread = 16 output rows × K slice `KS = K/KT`; WG = KT threads along K (they share the
  SLM table); WG walks **RB row blocks** persistently (grid = N/(16·RB) WGs).
  KT=32, RB=8 → 32 WGs × 32 threads = 4 threads/EU with 256 GRF. RB=16 collapses; RB=4 and
  row-block interleaving across WGs are worse (contiguous 16 KB per WG-block is good).
- **2-slot register ring**, refill of block rb+2 issued after block rb's compute.
- **LATE1**: block 1 (and any L2 prefetch) requested only once block 0 has arrived.
  At M=8/16 this was the biggest single win (start-up DRAM burst).
- Optional L2 prefetch `PFL2` with **L1-uncached / L2-cached** hints helps only at M=16.

## 6. K reduction (across the KT threads of a WG)

- **REDALL** (all partials kept in SLM, one barrier + one reduction at the end): best at
  M=1 (KT=32) and for ESIMD at M=8 (KT=16, 64 KB). The final reduction is **SLM-bandwidth
  bound**: KT=32 × M=8 × 8 blocks = 128 KB/WG ≈ 0.5 µs tail.
- **Split-barrier, deferred by one block**: `wait(rb-1) .. reduce(rb-1) .. store(rb) ..
  arrive(rb)`; slot `rb&1` reuse is ordered by the same wait. Best at M=16, and for sycl-tla
  at M=8 **with rotating reducer threads** (reducer set `t0 = b·MM mod KT`) so the same
  sub-groups do not become stragglers at every barrier.

## 7. Benchmark harness (`iq2_common.hpp`)

Rotating copies (default 24) > L2, 50 warm-up launches, median of `ITERS` device-event
times (default 400; use 2000 for final numbers), BW% = (qs + d + x + y bytes) / time /
587.4 GB/s, check vs fp64 reference within `2e-3·rms + 1e-3·|ref|` per element.
Timer resolution is ~0.104 µs: results move in steps (9.69, 9.79, 9.90, 10.00, ...);
a given binary is deterministic run to run.
