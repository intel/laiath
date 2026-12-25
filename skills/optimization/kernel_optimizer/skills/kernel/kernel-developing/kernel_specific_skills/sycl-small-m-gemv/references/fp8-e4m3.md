# FP8 E4M3 weights in SYCL GEMV

Code: `csrc/xpu/gemv/xe_2/fp8_gemv.hpp:114-292`, `norm_fp8_gemv_xe2.cpp`, `csrc/qwen38/fp8.cpp:29-72` (all copied in [`../../sycl-persistent-decode-layer/assets/source/`](../../sycl-persistent-decode-layer/assets/source/README.md)).

## 1. Decode with bit ops only

For a dword holding two E4M3 bytes in its low bytes of each 16-bit half:
`h = ((v & 0x00800080) << 8) | ((v & 0x007F007F) << 7)` gives exact FP16 values × 2^-8, normal and
subnormal alike. Fold 2^8 into the scale (`kE4M3DecodeScale = 256`): FP32 dot product, then multiply by
`scale * 256`, then round to FP16.

## 2. Even/odd-K DPAS instead of shuffles

Decoding a dword yields k-pairs {0,2} and {1,3}; split every 32 K into an even-k and an odd-k DPAS and take
A's low/high 16 bits per dword accordingly. No lane shuffle on either operand.

## 3. NaN and special values

E4M3 0x7f/0xff are NaN. Carry trick on packed magnitudes: `nan = (mag + 0x00010001) & 0x00800080`
(only 0x7f carries into bit 7), OR into the result → FP16 exponent all ones, mantissa ≠ 0. Default
`PreserveNan = true`; the other 254 encodings unchanged. Test all 256 encodings.

## 4. BF16 activations / outputs

BF16 has a different bias: in the 2^-8 domain add 112 to the exponent and **renormalize subnormals** by the
mantissa's leading bit (`e4m3_bf16`); BF16 path returns 0x7fc0 for NaN. A dequant that dropped
subnormals once gave 12% relative error.

## 5. Norm fusion

- Issue NPRE=2 weight chunks, then compute RMS statistics (NPRE 1..4 swept; ≥3 spills at 128 GRF).
- M=1, K=2048 register-resident path: issue the activation loads before the weight prefetch (16 send
  tokens per thread), otherwise activations queue behind DRAM latency.
- Gated variant with KS=8: out_proj 11.1 → 10.1 µs while staying within one wave (≤2048 SGs).
- Residual-add variant: WG0 writes `residual_out`.
- Unsupported pair/norm configurations fall back through a dispatcher to RMSNorm + `fp8_gemm_w8a16`.

## 6. Where it fits

Only per-tensor scales in this kernel family; block-scaled FP8 goes elsewhere. M==1, BMG, no bias,
aligned → GEMV; otherwise oneDNN.

## 7. Extra contracts when migrating to mono (2026-11-16)

Bit-decode equivalence does not mean the whole GEMM is equivalent: keep the canonical K partial,
the even/odd accumulation order, where the scale is applied, and the final rounding. BF16
activations must not be force-cast to half just because FP8 weights can be represented as
scaled-half; check range, special encodings, and the packed pair separately. One-time tiled
weights must first pass an independent probe and a normal full-layer Graph, then model
acceptance; see [mono math contract](../../sycl-persistent-decode-layer/references/mono-correctness-contract.md).
