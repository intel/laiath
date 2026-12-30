# Speculative-decode GEMV at m = 1..8 on B70: drafter, verify projections and heads, draft top-k

Evidence grade **O** (one model, one card type) unless marked. Qwen4-35B-A3B UD-Q4_K_M with the DFlash2 drafter
(block drafter, Q4_K / Q6_K body, Q8_0 head), Arc Pro B70 on two boxes (local: driver 25.44; "59": driver 25.48), 2026-12-22/23. Kernels: LAIATH
`dgpu_esimd_df2_draft_gemv_dp.cpp`, `dgpu_esimd_q8_0_dpas_rows.hpp` + `dgpu_esimd_q8_0_dpas_head_lgrf.cpp`,
`laiath_topk_rows_k16` (LAIATH Qwen4 DFlash2 round-1/2 integration PR; env switches default off there). Earlier verify
kernels: LAIATH #382 (merged).

## 1. Multi-row XMX GEMV with exact operands (drafter body, m <= 8)

Base: per-element scattered dequant + FMA on XVE. HW matrix (unitrace `-q`): XVE active 40-76%, ~10x the ALU
instructions and 9-36x the sends of the XMX form -> issue / send bound, not bandwidth bound.

XMX form: the quant code as an exactly representable bf16 (no downcast), bf16 activations unchanged, f32 accumulate,
2D block loads of `qs`, fixed-order SLM K reduction (run-to-run deterministic; each DPAS row depends only on its own
A row, so rows are independent of m). Not bit-identical to the FMA kernel (different summation order): accepted for
the drafter, whose output only proposes tokens.

| kernel (m = 8) | base µs | XMX µs | base GB/s (% of 587) | XMX GB/s (%) |
|---|---|---|---|---|
| q / o 2048x2048 Q4_K | 13.1 | 5.0 | 180 (31) | 471 (80) |
| gate/up + SwiGLU 6144x2048 Q4_K | 70.8 | 29.7 | 200 (34) | 476 (81) |
| down 2048x6144 Q4_K | 30.2 | 13.5 | 234 (40) | 523 (89) |
| down 2048x6144 Q6_K | 39.8 | 28.4 | 259 (44) | 363 (62) |
| fc 2048x10240 Q4_K | 58.6 | 31.8 | 201 (34) | 371 (63) |
| k/v pair 256x2048 Q4_K/Q4_K | 7.5 | 5.6 | 79 (13) | 106 (18) (16 WGs: latency bound) |

ISA of the kept variant: numGRF 256, spill 0; per thread 32 `dpas.8x8` : 12 `load_block2d` : 2 scattered d/dmin
loads : 1 scale load; ~400 mov / 72 bfn / 71 shr build the B operands.

Rules found on the way (each reproduced on two kernels unless marked):
- **256 GRF must survive the build**: in the engine's main DLL the B70 JIT image compiled it at 128 GRF with an
  8.8 KB spill. Build 256-GRF kernels in the large-GRF module (`kernel_toolchain_skills/sycl-esimd-build`; also the
  verify head below: ULT 937 µs vs ~4 ms in the engine before the move).
- **At 256 GRF a B70 Xe-core holds 32 threads.** A 40-thread work-group (fc, K = 10240) **hung the GPU** instead of
  failing the launch. Cap threads per WG at 32 for 256-GRF kernels.
- **Re-tune per GRF mode** (O): 2 columns per thread (NT 2) came from a 128-GRF build; at 256 GRF NT 2 gave SBID 75%,
  XVE 11% at 90% occupancy and only 3 waves of one-shot threads (latency bound). NT 1 doubled the threads
  (6 waves): gate/up 37.9 -> 28.9 µs, 84-86% of roofline.

e2e (local B70, one run per arm, 2nd request, 20.5K prompt): base 279.7 -> XMX GEMV 285.6 -> + subset draft head
291.8 -> + small-op fusion 297.2 tok/s (+6.3%); greedy output and acceptance identical to the base (drafter-only
change).

## 2. Verify projections and LM head at m = 1..8: one weight pass, m-flat cost

Q8_0 XMX rows kernel (Q + gate, fused K/V, o_proj with dual output, verify LM head + argmax). ULT (59, µs, base ->
XMX):

| kernel | m = 1 | m = 5 | m = 8 |
|---|---|---|---|
| q + gate | 32.7 -> 35.5 | 50.8 -> 36.0 | 70.7 -> 36.7 |
| k/v | 4.5 -> 4.2 | 12.0 -> 4.4 | 17.0 -> 4.2 |
| o | 18.4 -> 20.1 | 29.8 -> 20.2 | 40.3 -> 20.3 |
| LM head | 916 -> 931 | 1078 -> 937 | 1608 -> 942 |

- Per verify round (10 attention layers + head): -0.46 ms at m = 5, -1.34 ms at m = 8. Slightly slower at m = 1, so
  the AR (m = 1) path keeps its kernel and the batched AR decode path is not touched.
- Error vs the base <= 3.5e-7 (o bf16: 1 ulp), argmax equal; ROWS-POS: 73 calls, 0 mismatches (each row checked at
  every position of m = 1..8 with 2 random fills of the other rows, plus a rerun).
- e2e: adaptive DFlash2 +9-10% (local), partly because cheaper wide rounds moved the width policy from 5 to 6.

Earlier verify kernels of the same model (LAIATH #382, m = 2..8, per round at width 5): hc mix rows on XMX
-1.33 ms; MoE rows for Q4_K / Q5_K / IQ4_XS -1.03 ms in total (every per-row multiply-add an explicit `fma` with a
fixed operand order, so a row's result does not depend on its position); indexer attention rows 70 -> 51 µs per
call. e2e 1.17-1.28x tok/s with DFlash2.

## 3. Draft head: read fewer rows, not fewer bits

The draft head reads the full vocabulary (248,320 Q8_0 rows) per draft call. A subset head gathers only the rows of
a token-id list from the same Q8_0 bytes (no format or layout change): 971 -> 653 µs per call (-34% bytes, 557 vs 549
GB/s), each kept logit bit-identical to the full head; top-k indices map back to token ids on the host.

The list decides acceptance: ids < 151,643 plus CJK (164,729 rows) kept acceptance exactly (4.175 = 4.175, 4.854 =
4.854); a 106K-token list that dropped ids 32,768-100,000 (English / code) cut acceptance 4.175 -> 3.977 and
4.854 -> 4.063. Output text is unaffected in both cases (verify decides), so the list is a product choice: keep it
opt-in. Once the head is compute-bound at selection >= 5 (subset m = 5/6/7: 764/912/1030 µs vs 641 at m = 4), use the
Q8_0 XMX rows kernel of §2 for it.

## 4. Draft top-k: keep phase 1 in one wave

Draft top-16 per row: phase-1 time doubled from m = 4 to m = 5 at constant work per row (77 -> 132 µs) = wave
quantization (128 co-resident WGs on B70). Choosing the chunk count so that phase 1 stays in one wave
(`NCH = CUs / 2 / m` when m x 32 > CUs / 2) gave m = 5/6/7: 132/145/149 -> 95/107/115 µs; the result is unique
(value desc, index asc), so bit-identical (0 mismatches vs a host sort at m = 4..7).
