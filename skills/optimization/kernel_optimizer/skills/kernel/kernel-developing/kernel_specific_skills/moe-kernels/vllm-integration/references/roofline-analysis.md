# Roofline Analysis: MiniCPM5 25K Prefill on BMG

## Hardware Limits (Intel Battlemage)

| Resource | Value |
|----------|-------|
| FP16 DPAS peak | 96 TFLOPS |
| Memory bandwidth | 450 GB/s |
| Xe cores | 20 |
| EU per core | 8 (128 total) |

## Per-Token FLOPs (All 28 Layers)

All GEMM/MoE internally use FP16/BF16 DPAS at 96 TFLOPS. INT4 weights are
dequantized to FP16 before entering the systolic array — the DPAS throughput
is the same regardless of weight storage format.

### Attention (28 layers)

Gated attention: Q is doubled (4096 → 8192 for gate), then halved after gate.
- qkv_proj: `2048 × (8192 + 256 + 256) × 2 = 35.7M FLOPs/token/layer`
- o_proj: `4096 × 2048 × 2 = 16.8M FLOPs/token/layer`
- Per-layer total: 52.4M
- **28 layers: 1,468M FLOPs/token**

### MoE Routed Experts (27 layers)

Each token activates topk=16 of 160 experts, each with N=512:
- w13 (up+gate): `K × 2N × 2 = 2048 × 1024 × 2 = 4.19M per expert`
- w2 (down): `N × K × 2 = 512 × 2048 × 2 = 2.10M per expert`
- Per token: `16 × 6.29M = 100.7M FLOPs/token/layer`
- **27 layers: 2,718M FLOPs/token**

### Shared Expert (27 layers)

One shared expert with intermediate=512 (gated):
- up+gate+down: `2048 × 512 × 2 × 3 = 6.29M per layer` (gated: up + gate + down)
- **27 layers: 170M FLOPs/token**

### Dense Layer 0 (1 layer)

intermediate_size=8192 (gated FFN, NOT MoE):
- `2048 × 8192 × 2 × 3 = 100.7M`
- **1 layer: 101M FLOPs/token**

### Total per Token

| Component | FLOPs/token | Fraction |
|-----------|-------------|----------|
| Attention | 1,468M | 32.9% |
| MoE routed | 2,718M | 61.0% |
| Shared expert | 170M | 3.8% |
| Dense layer 0 | 101M | 2.3% |
| **Total** | **4,456M** | 100% |

## 25K Token Roofline

| Metric | Value |
|--------|-------|
| Total linear FLOPs | 25,000 × 4,456M = **111.4 TFLOP** |
| Roofline @ 96T | 111.4 / 96 = **1.16 seconds** |

## Measured vs Roofline

| Backend | Measured | Effective TFLOPS | % of Peak |
|---------|----------|------------------|-----------|
| ESIMD (dense attn) | 4.27s | 26.1T | 27.2% |
| Triton (dense attn) | 8.03s | 13.9T | 14.5% |
| ESIMD (sparse attn) | 3.46s | 32.2T | 33.5% |
| Triton (sparse attn) | 7.89s | 14.1T | 14.7% |

## Gap Analysis: Why 3.7x from Roofline

The 1.16s roofline vs 4.27s measured (3.7x gap) is expected:

1. **Attention SDP is O(n^2)**: Not counted in linear FLOPs. At 25K tokens,
   SDP adds ~1-2s depending on attention backend.

2. **Python scheduling overhead**: vLLM's Python-level dispatch between layers,
   MoE expert routing (CPU-side), and chunked prefill scheduling add ~0.3-0.5s.

3. **Memory-bound operations**: LayerNorm, RMSNorm, residual add, embedding lookup
   are memory-bandwidth-bound and not counted in compute FLOPs.

4. **Kernel launch overhead**: 28 layers × ~10 kernels/layer × 3 chunks = ~840
   kernel launches at ~5us each = ~4ms (small but present).

5. **MoE routing overhead**: CPU-side token counting, prefix sum, scatter index
   computation adds ~0.1ms × 27 layers × 3 chunks = ~8ms.

6. **oneDNN JIT variation**: Different experts get different M values, causing
   occasional cache misses in the shape cache.

## Sparse Attention Benefit

With sparse attention (InfLLMv2), SDP cost is reduced from O(n^2) to O(n × k)
where k=64 sparse blocks. This saves ~800ms, making MoE a larger fraction of
total time and increasing the measured MoE speedup from 1.88x to 2.28x.
