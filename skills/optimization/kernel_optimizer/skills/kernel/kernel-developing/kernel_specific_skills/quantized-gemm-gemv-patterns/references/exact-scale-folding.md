# Exact scale folding for K-quant XMX GEMM (Q4_K / Q5_K) — and where it does not exist (IQ4_XS)

Evidence grade: **O** (one kernel family, MoE gate_up of Qwen4-35B-A3B, B70, 2026-12), with the
exactness argument below (a proof, not a measurement). Source: LAIATH draft PR #298,
`esimd_qwen4moe_moe_pf_v1.hpp`.

Goal: feed the DPAS B operand with `sc · q` (sub-block scale × quant) in f16 **without rounding**,
so the per-sub-block scale costs no XVE multiply per element and the result is more accurate
than a dequant to f16 (`d · sc · q` rounded).

## Q4_K (block = 8 sub-blocks × 32; 6-bit sc and m per sub-block; f16 d, dmin)

`w = d · sc · q − dmin · m`, q ∈ [0, 15], sc, m ∈ [0, 63].

1. **Nibble in place as an f16 denormal.** Mask the nibble inside its u16 word, no shift:
   the low nibble read as f16 bits is the denormal `q · 2^-24`; the high nibble (bits 4–7)
   is `q · 2^-20`.
2. **Multiply by an f16 scale constant** `sc · 2^10` (low nibble) or `sc · 2^6` (high nibble):
   the product is `sc · q · 2^-14`. `sc · q ≤ 945 < 2^11`, so it has ≤ 11 significant bits and
   `2^-14` is the smallest f16 normal exponent → **exact in f16**.
3. DPAS f16 × f16 → f32 with A = x (f16, scaled by 2^e per token so it stays in range).
4. **d per block via accumulator rescale**: instead of a second accumulator per block, the f32
   accumulator is rescaled by `s_prev / s_cur` when the block's d changes (1024 f32 multiplies per
   block per thread; one of the per-(pair × row) costs left in the kernel).
5. **Min term** `dmin · m · Σx`: a bf16 MMA of the m codes with an **exact 3-part bf16 split** of
   the f32 per-sub-block sums of x (x = hi + mid + lo, each bf16, sum exact).

Q5_K: same with 5-bit q (`sc · q ≤ 63 · 31 = 1953 < 2^11`, still exact).

Result: rel_l2 vs an f64 reference 2.2e-3 → **5e-4** (Q4_K layer), Q5_K 3.0e-3 → 1.8e-3, and
time 1551 → 1105 µs (m = 2548, harness) versus the previous grouped kernel (same occupancy fixes apply, so the time gain is not all from the fold).

## Counter-examples: no exact f16 fold for IQ4_XS

IQ4_XS: `w = d · (ls − 32) · kvalue[q]`, kvalue ∈ [−127, 113] (non-uniform table).
- `(ls − 32) · kv` is **not** f16-exact: |product| reaches 4064 > 2048 with odd values
  (e.g. 113 · 19), i.e. 12 significant bits.
- No exact f16 ALU decode of the kvalue table exists: minimax polynomial error is 0.69 (cubic)
  / 0.433 (quartic) against a 0.5 window, and an exhaustive f16-grid search around the quartic
  (fused and unfused mad, magic-number rounding) finds no exact coefficient set. An int32 Horner
  form is ~14 ops per pair, more than the table gather.
- So the IQ4 kernel keeps a 256-entry SLM pair table (kvalue pairs per byte) and a
  `d · (ls − 32)` f32 FMA per sub-block on the accumulator; the lookup, not the FMA, bounds it
  (ablations in `moe-kernels/moe-prefill-gguf-grouped/`).
