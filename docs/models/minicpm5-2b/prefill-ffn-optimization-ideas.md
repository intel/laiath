---
type: report
---
# MiniCPM5-2B prefill: FFN optimization ideas

Status: ideas only, nothing implemented (except the bf16 SDP-output-to-O-projection idea, which has since landed). Savings are arithmetic from the measured breakdown below, not measurements.

## Source data

- Profile: a VTune capture taken for this analysis (not kept in the repo). Prefill ctx 8192 (8145-token prompt), chunk size 2048 (chunks 2048/2048/2048/2001), MiniCPM5-2B Q4_K_M, Arc Pro B65, a pre-rebase build, VTune xpu-offload per-kernel device time (vtune-lite, formerly unitrace, was not on the box). Numbers are the mean of three timed requests, one 8145-token request = 4 chunks x 42 layers.
- Roofline basis: bandwidth 572.75 GB/s, XMX 98.298 TFLOPS.

## FFN path today (per layer-chunk, M=2048)

stage f32->bf16 (68 us) + dequant Q4_K->bf16 (250 us) + bf16 GEMM (595 us) for gate; the same for up; `laiath_esimd_swiglu` (291 us, f32 elementwise, no separate mul kernel); stage (209 us) + dequant (Q4_K 250 us, Q6_K 256 us on 21 of 42 layers) + bf16 GEMM (583 us) for down; residual add (87 us); next rmsnorm (77 us).

Weights: ffn_gate and ffn_up are Q4_K on all 42 layers; ffn_down is Q6_K on layers 0-4, 7, 10, 13, 16, 19, 22, 25, 28, 31, 34, 36-41 and Q4_K on the rest. Code anchors: `laiath-engine-base/src/model/forward/llama/layer.rs`, `prefill_gemm_quant.cpp` (dequant and stage kernels), `esimd_elementwise.cpp` (swiglu).

| FFN component | ms/request | % of FFN | % of GPU kernel time | Efficiency |
|---|---|---|---|---|
| bf16 GEMM (gate, up, down) | 297.7 | 53.4 | 25.4 | 88-90% of XMX peak (about 87 TFLOPS) |
| dequant Q4_K/Q6_K -> bf16 | 126.4 | 22.7 | 10.8 | 129-139 GB/s, 23-24% of bandwidth |
| f32 -> bf16 activation staging | 57.9 | 10.4 | 4.9 | 63-65% of bandwidth |
| swiglu | 48.6 | 8.7 | 4.2 | 518 GB/s, 90% of bandwidth |
| residual add + ffn_norm | 27.3 | 4.9 | 2.3 | memory-bound |
| FFN total | 557.9 | 100 | 47.7 | |

Request GPU kernel time is 1170.5 ms; attention SDP is 395.5 ms (33.8%). The FFN costs the same in every chunk (about 139.6 ms), so its share falls from 61% in chunk 1 to 39% in chunk 4. The 2001-token chunk is no faster per call than a 2048 chunk.

## Ideas, ordered by estimated saving per request

1. **Dequant once, not once per chunk (up to ~95-126 ms, 8-11% of GPU time).** Every chunk re-dequantizes every layer's weights, so at chunk 2048 each weight is dequantized 4 times.
   - Option A: a persistent bf16 FFN weight cache. About 3.2 GB (42 layers x 3 matrices x 6144x2048 x 2 B). Decode still needs the quantized weights, so this is extra memory. Bit-identical output.
   - Option B: a bigger chunk. The ad-hoc chunk-8192 run took one 8145-token chunk in about 1.27 s versus about 1.58 s for four chunks at 2048, consistent with this lever. The validation configuration is 4096; see the variance note below before comparing.
2. **Faster dequant kernel (~60-90 ms if idea 1 is not done).** It runs at 250 us per call where full bandwidth would be about 56-62 us. Kernel work, bit-identical. Mostly redundant with idea 1.
3. **Emit bf16 directly from the producers (~58 ms).** rmsnorm writes bf16 for gate/up and swiglu writes bf16 for down, which removes the staging kernels. The staging already rounds f32 to bf16, so the result is bit-identical. Also trims swiglu write traffic.
4. **Stage the gate/up input once (~11 ms).** Gate and up each stage the same 2048x2048 normed input (11.3 ms and 11.5 ms per request). Trivial, bit-identical.
5. **Residual add as a down-GEMM post-op (~15-20 ms).** oneDNN 3.13.2 matmul supports a binary-add post-op. A fused add+rmsnorm for the next layer is a further step. The f32 add order may change slightly.
6. **bf16 gate/up outputs (~25 ms).** oneDNN writes bf16, swiglu reads and writes bf16. Changes numerics (the intermediate is rounded before silu), so it needs a quality gate.
7. **Fused gate/up GEMM with swiglu in the epilogue (up to ~48 ms).** Large custom kernel; oneDNN post-ops (eltwise_swish, binary_mul) cannot express the two-GEMM dependency, and the Graph API gated-MLP example is untested on the B65. Last resort.
8. **Not worth a round:** the oneDNN GEMMs (297.7 ms) already run at 88-90% of the XMX probe peak, about 30 ms of headroom. An int8 XMX route could double the peak but needs activation quantization and carries accuracy risk.

Ideas 1, 3, 4 and 5 together: about 190-230 ms, 16-20% of GPU kernel time, all bit-identical except the possible add-order change in idea 5.

## Update after the KV-readback fix (validation config: chunk 4096, `LAIATH_KV_TIERS=1`)

- The percentages of GPU kernel time above stay valid for chunk 2048: kernel device time was identical in fast and slow requests, so removing the host-tier demote does not change them. They were not re-profiled with `LAIATH_KV_TIERS=1`.
- The wall-time shares (35% of a 1,589 ms fast request, 22% of a 2,563 ms slow one) are obsolete: the validation request now takes about 1,255 ms (6,488 tok/s, three reps within 0.6%).
- At chunk 4096 dequant runs once per chunk, so 2 chunks instead of 4. Estimate (arithmetic, not measured): dequant about 63 ms instead of 126 ms, FFN about 495 ms, request GPU time about 1,107 ms, FFN about 45% of GPU time and about 39% of the 1,255 ms wall. Idea 1's saving at chunk 4096 is therefore at most about 63 ms, not 95-126 ms.
- A fresh VTune pass at chunk 4096 with `LAIATH_KV_TIERS=1` would replace these estimates.

## Attention projections (Q/K/V/O), same chunk-2048 profile

Source: read-only re-analysis of the same VTune capture. One 8145-token request = 168 calls per projection. Projection identity is positional (fixed per-layer kernel order, dequant global sizes); GB/s and TFLOPS are from shapes and times, not counters.

| Proj | Kernel | ms/request | us/call | Achieved |
|---|---|---|---|---|
| Q 2048->2048 Q4_K | dequant_q4k_to_bf16 | 14.24 | 84.8 | 126 GB/s, 22% of 573 |
| | bf16 GEMM | 38.80 | 230.9 | 74.4 TFLOPS, 76% |
| K 2048->256 Q4_K | dequant_q4k_to_bf16 | 2.31 | 13.8 | 98 GB/s (launch-latency-limited) |
| | bf16 GEMM | 9.81 | 58.4 | 36.8 TFLOPS, 37% |
| V 2048->256 (Q6_K on 21 layers, Q4_K on 21) | dequant q6k / q4k | 1.20 / 1.16 | 14.3 / 13.8 | |
| | bf16 GEMM | 9.66 | 57.5 | 37.3 TFLOPS, 38% |
| O 2048->2048 Q4_K | pgq_stage_input_f32_to_bf16 (O input) | 11.41 | 67.9 | 247 GB/s, 43% |
| | dequant_q4k_to_bf16 | 14.34 | 85.4 | 126 GB/s |
| | bf16 GEMM | 38.81 | 231.0 | 74.4 TFLOPS, 76% |
| shared QKV input stage (outside the 141.7 ms bucket) | esimd_f32_to_bf16_copy | 7.40 | 44.0 | 381 GB/s, 67% |

Totals: Q 53.04 + K 12.12 + V 12.02 + O 64.56 = 141.74 ms (12.1% of GPU time). Dequant of the four projections = 33.25 ms (2.84% of GPU time, 23% of the bucket); dequant + O stage = 44.66 ms; GEMM = 97.1 ms. Q, K and V share ONE staged input (one stage per layer); the O input is staged separately after the SDP output goes bf16 -> f32 (`bf16_to_f32_copy`, ~7.1 ms/request) -> bf16 (the stage, 11.41 ms). `laiath_f32_to_bf16` on Q after rope is another ~12.0 ms/request outside the bucket.

Ideas for these projections (not tried):
- Q/O dequant runs at ~85 us/call; at the sustained read ceiling it would be ~19 us (arithmetic). Dequant-once (bf16 cache) for the attention weights costs only about 0.8 GB across 42 layers and removes the 33.25 ms (at chunk 4096 about half of it).
- K and V GEMMs run at 37-38% of XMX peak (58 us vs about 25 us at peak), so fusing QKV into one 2048->2560 GEMM would help the GEMMs, not only the dequant (K+V GEMM together 19.5 ms).
- (Landed.) Pass the SDP output to the O projection as bf16 (no bf16 -> f32 -> bf16 round trip): removes about 18.5 ms (7.1 + 11.4), bit-identical if the existing rounding is kept. Emitting bf16 from the post-rope Q conversion path is a related ~12 ms item.

## Caveats

- Savings are arithmetic estimates from per-kernel device time. None were prototyped.
- The one estimated number in the FFN total is about 3.1 ms of chunk-4 rmsnorm time (grid 2016 fell into "other" in the VTune slice, split by call count).
- Residual add (580 GB/s) and swiglu (518 GB/s) bandwidths assume f32 traffic; the add exceeds the 573 GB/s DRAM probe, which indicates L3 reuse. The GEMM peak is the fp16 DPAS probe, bf16 assumed equal.
- Wall time is dominated by something else: host-blocking KV page readbacks (10,752 `laiath_gpu_memcpy_d2h` calls of 32 KiB per slow request, about 1.2 s in chunk 1) explain the 5,022 vs about 3,100 tok/s spread between reps at chunk 2048, and similar spread at 4096 and 8192. GPU kernel time is the same in fast and slow requests. The cause (264-block KV pool cannot hold two 8145-token prompts) is inferred from counts and sizes, not confirmed in source. This is larger than every FFN idea above and is not an FFN issue.
- Chunk size is not a settled lever: ad-hoc reps at chunks 2048, 4096 and 8192 all fall between about 3,100 and 6,200 tok/s, and the validation value is the last rep.
