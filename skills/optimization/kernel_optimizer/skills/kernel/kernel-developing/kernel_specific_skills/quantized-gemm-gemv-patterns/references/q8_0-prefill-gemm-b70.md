# Dense GGUF Q8_0 projections at prefill on B70: dequant → bf16 + oneDNN bf16 GEMM

Evidence grade: **O** (one model, one card; standalone probe + e2e), 2026-12. Source: Qwen4-35B-A3B
GGUF prefill (dense projections are Q8_0), LAIATH draft PR #298 (`prefill_gemm_quant.cpp`).
This confirms §0's first-try rule on B70 and adds the s8 WOQ counter-example.

## Standalone probe (m = 2548, K = 2048, N = 12288)

| path | TF | time | rel_l2 vs f64 |
|---|---|---|---|
| dequant Q8_0 → bf16 (~82 µs) + oneDNN bf16 GEMM | **167** | 768 µs + 82 | **1.6e-3** |
| oneDNN s8 weights, group 32 scales (WOQ), plain `ba` layout | 52 | — | 3.3e-3 |
| same, weights `format_tag::any` | 75 | 1712 µs | 3.3e-3 |

- WOQ scale dtype f32 / bf16 and group 64 / 128: no help; error the same under strict and
  fpmath bf16.
- e2e: replacing the s8 WOQ path with dequant + bf16 GEMM was 721 → 640 ms per 4K prefill.
- Not done (pipeline decisions, not kernel results): a persistent bf16 weight cache, a fused
  dequant GEMM. A persistent dequantized copy costs memory; see `moe-quant-gemm-kernels`
  "no-persistent-copy rule".

## In-engine GEMM efficiency by shape (vtune-lite, m = 2548, 610 calls, 64.2 ms busy)

| shape M × K × N | TF |
|---|---|
| 2548 × 2048 × 8192 | 146 |
| 2548 × 4096 × 2048 | 162 |
| 2548 × 2048 × 4096 | 148 |
| 2548 × 2048 × 512 | 123 |
| 2548 × 512 × 2048 (f32 dst RMW) | 59 (memory-bound on the f32 read + write) |
| 2548 × 2048 × 32 | 29 |
| 256 × 2048 × {512, 128} grain tiles | 30–60 |

Big shapes are at peak (ideal at 155 TF: 53.0 ms of the 64.2 ms). Small N and small grain tiles
are launch / tile bound; batching them changes bits (see
`kernel_basic_skills/deterministic-reduction-and-bit-identity/` §4).

## Pair GEMM (two projections of one input)

Two Q8_0 projections with the same N × K reading the same bf16 input (shared-expert gate + up,
attention k + v): dequantize both side by side and run one batched matmul with a broadcast src
and dst batch stride = `out1 − out0`. m = 2548, N = 512: **84 → 66 µs, 0 differing words**.
