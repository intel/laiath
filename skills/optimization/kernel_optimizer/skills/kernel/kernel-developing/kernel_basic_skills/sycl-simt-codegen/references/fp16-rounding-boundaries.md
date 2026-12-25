# Keeping FP16 rounding boundaries and reduction order in fused SYCL kernels

Production LLM kernels are validated against an unfused path (or another backend) whose
intermediate FP16 roundings and FP32 summation order define the "correct" bits. When fusing,
those boundaries must be reproduced deliberately — IGC will otherwise remove them.
Source: `csrc/qwen38/` (copied in [`../../../kernel_specific_skills/sycl-persistent-decode-layer/assets/source/`](../../../kernel_specific_skills/sycl-persistent-decode-layer/assets/source/README.md), 2026-10), Qwen3.8/Qwen4 HC, GDN,
QSA, MoE kernels on B70.

## 1. Pin an FP16 rounding so IGC cannot fold it

`float(half(x))` may be optimized back to `x`. Pin it through an integer:

```cpp
volatile uint16_t b = sycl::bit_cast<uint16_t>(sycl::detail::float2half_rn(x)); // or equivalent RN convert
float y = float(sycl::bit_cast<sycl::half>(uint16_t(b)));
```

Used in HC DOWN DPAS epilogues and dense HC kernels. Prefer a register RTE convert where the
compiler keeps it; the `volatile` is a scratch round-trip (private memory) — check private_size.

## 2. Hand-written RNE on the hot path

`(mag + 0xfff + ((mag >> 13) & 1)) & 0xffffe000` on the FP32 bit pattern gives FP16 round-to-
nearest-even for normal values; route subnormal / overflow / NaN to the library conversion.
A full integer version (subnormal + saturation) exists for QSA auxiliaries.

## 3. Boundaries can differ by TP degree and by eager vs graph

- GDN norm → INT4 projection: TP8 historically stored the normed value as FP16 before projecting,
  TP4 kept FP32 in SLM. The fused kernel keeps both: `std::conditional_t<Heads == 6, half, float>`.
- GDN conv intermediate: FP32 in eager, FP16-qkv two-stage path under graph.
- Write down the boundary map of the unfused path *per configuration* before fusing.

## 4. Do not mix algorithms with different summation order across M

Mixing an old M3 kernel with a new M4 kernel produced a 9.77e-4 (≈1 FP16 ULP) difference on the same
row; enabling the new algorithm only for M4–8 dropped GSM8K 19/20 → 18/20. Switch a whole M range
(M2–8) at once and validate that range together.

## 5. Reproduce the reference communication order

A custom all-reduce replacing XCCL had to rotate the starting rank every 120 elements and add in FP16
step by step, exactly as XCCL does, to stay bit-identical. Any custom collective must document which
order it reproduces.

## 6. Reduction-order details that matter

- INT4 FMA paths reproduce the ESIMD order: dequant as `q*s + (-8*s)`, 4 accumulators over 64 even/odd
  pairs, then a pairwise `shift_group_left` tree.
- Router GEMV: fixed 4 accumulators, FMA over the 20 scale groups in order, independent of vector width.
- K-split epilogue: partials in SLM `partial[(s*MP + row)*SG + lane]`; distribute rows over splits
  (`for row = split; row < m; row += KS`) but sum s = 0..KS−1 in fixed order inside each row.
- Changing WG size changes group-reduction trees (~1 ULP seen) — see `numerics-and-payoff.md`.
- MoE DOWN with shared expert: round the routed sum to half first, then add the shared expert
  (matches the unfused order).

## 7. Exact packed-half INT4 dequant (same bits as the float path)

Original: `half(rte(float(q − 8) * float(s)))` per element. Cheaper and bit-identical:

```cpp
const uint32_t enc = 0x64006400u | (w & 15u) | (((w >> 4) & 15u) << 16); // half(1024 + q) ×2
const auto qi = sycl::bit_cast<sycl::vec<half,2>>(enc) - sycl::vec<half,2>(half(1032.f)); // q − 8, exact
const auto deq = qi * sycl::vec<half,2>(half(s));   // s is already an FP16 scale
```

`q − 8` (4 bits) × an 11-bit FP16 mantissa is exact in FP32, so the FP32 path rounds once — the same
single rounding as the half×half multiply. Validated on 32,505,856 weights with 0 differences and 16 full
layers bitwise; multirow batch B2/B8 −0.12 ms TPOT. Only valid when the scale is FP16 and the product is
consumed as FP16; with an FP32 scale or FP32 consumer, re-check.
