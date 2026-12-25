---
name: per-layer-embedding
description: >
  Per-layer embedding (PLE) kernels at prefill on Intel B70: the PLE mix (grouped RMSNorms,
  sign-sqrt sigmoid gate, depthwise causal dilated conv, SiLU, residual add) with several tokens
  per work-item, and the device dequant of packed IQ4_NL embedding rows gathered by the host.
  Links the decode-side PLE (ngram hash tables, host-USM reads) in the megakernel family. Worked
  case Qwen4-35B-A3B 4K prefill. Trigger for: "PLE", "per-layer embedding", "per_layer_token_embd",
  "ple_mix", "ple conv", "Qwen4 PLE", "Qwen3.8 PLE".
---

# Per-layer embedding (PLE) at prefill

Evidence grade: **O** (one model, one card, 2026-12). Source: LAIATH draft PR #298,
`laiath/crates/laiath-kernels/sycl/ple_mix.cpp` (header comment = full math and launch layout),
`dequant_matvec_iq.cpp` (`laiath_iq_dequant_launch`, IQ4_NL packed rows).

Decode-side PLE (ngram hash embedding read from host-USM pinned tables inside a persistent
kernel): `megakernel-decode/references/case-qwen38-tp4-int4-awq.md` and the asset
`sycl-persistent-decode-layer/assets/source/csrc/qwen38/ngram.cpp`.

## The op (per token t, hc stream s, channel c = s·D + i; 4 streams)

`kn = RMSNorm(key) · w_k`, `qn = RMSNorm(hidden) · w_q` (stats per stream);
`g = sigmoid(sgn(sc) · sqrt(|sc|))`, `sc = Σ kn·qn / sqrt(D)`; `gv = g · value`;
`x = RMSNorm(gv) · w_conv`; `y = Σ_k w[c][k] · x[t − (K−1−k)·dil][c]` (depthwise, dilated, causal,
state of the last (K−1)·dil inputs); `hidden += gv + SiLU(y)`.

Two launches: K1 gate + norms (one WG per (t, s), fixed-order reductions), K2 conv + output.

## Prefill lessons

1. **Conv / output with several tokens per work-item** (K2): one work-item per (channel, block of
   TB = 8 tokens) instead of per (token, channel). The channel's f16 taps, stream and value index
   are computed once per block, and the dilated taps come from the work-item's own recent loads.
   Same per-element math in the same order → **bit-identical**; **965 → 732 µs** per prefill
   (standalone A/B).
2. **Packed rows + device dequant**: the PLE table (`per_layer_token_embd`, IQ4_NL) stays
   quantized; the host gathers only the packed rows of the chunk's tokens, uploads them, and one
   device kernel dequantizes them (`laiath_iq_dequant_launch`, row ids, 8-byte aligned packed /
   16-byte aligned out). Upload 21 → 2.9 MB per 4K chunk; e2e 441 → 432 ms. Same pattern for the
   Q5_K token embedding (host f64 dequant before; up to +100 ms when the CPU was loaded):
   372 → 357 ms, bit-identical.
3. The PLE projection GEMMs run as 256-row grain tiles (oneDNN, 60–97 TF): small, at the grain
   contract's limit; one bf16 staging per PLE GEMM.

The host side (gather into pinned buffers, async copies, the WAR rule for reused pinned
buffers, block-table and state allocation) belongs to the pipeline (LAIATH
`skills/optimization/trace_skill/references/host_trace_BKM_patterns.md`).
