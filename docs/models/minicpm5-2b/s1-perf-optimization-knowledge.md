---
type: report
---
# MiniCPM5-2B S1 perf: optimization knowledge (host, prefill kernels, decode kernels)

Model: MiniCPM5-2B Q4_K_M, llama arch, 16 q heads / 2 kv heads (GQA group 8), head_dim 128, page 64, 42 layers, bf16 KV. Written 2026-12-04 against a pre-rebase commit plus experiments that were later partly committed (see `minicpm5-2b.requirements.md` section 9 for the committed state). Data: an Intel Arc Pro B65 dGPU (Linux), an Intel Arc B370 iGPU ("PTL-338H", 10 Xe cores) and a local Windows Arc B580. Every number below was measured during that work and quoted from its report unless marked inferred.

## 1. Roofline basis

- `prefill_bound = xmx_tflops x 1e12 / flops_per_token` with `flops_per_token = 4,498,391,040` (dense, ignores attention FLOPs and memory). `decode_bound = bandwidth / (weight_bytes + kv_bytes(ctx))` with weights 1,405,768,832 B, KV 44,040,192 B at ctx 1024 and 5,637,144,576 B at ctx 131072.
- B65 peaks (same `bw_probe` / `xmx_probe` as the profile, re-measured and identical): 572.75 GB/s, 98.298 TFLOPS. Bounds: decode ctx1024 395.05 tok/s, prefill 21,851.8 tok/s, decode ctx131072 81.32 tok/s. 60% targets 237.03 / 13,111 / 48.79.
- PTL-338H peaks: 106.61 GB/s (shared LPDDR), 38.28 TFLOPS sustained (46.7 at the first run, power limited, about 1950 MHz). Bounds: prefill 8,510 tok/s (10,386 at the first-run peak), decode ctx1024 73.53, decode ctx131072 15.14. Clock was not locked (needs privilege).
- Prefill is always measured at chunk 4096 (`LAIATH_PREFILL_CHUNK_SIZE=4096`, `LAIATH_KV_TIERS=1`, server `--max-concurrent 1 --max-ctx 16384 --pool-blocks 264 --kv-cache-dtype bf16`), 8145 prompt tokens = two chunks (4096, 4049). The 69xx tok/s figure is the request window (1.1745 s), not kernel time.

## 2. Where prefill time goes (B65, 8145 tokens, VTune xpu-offload)

| Quantity | Value |
|---|---|
| Untraced window | 1.174 s (6,930 tok/s, 31.7% of bound) |
| Server chunk walls | 535 + 598 ms |
| GPU kernel time | 981.7 ms (chunk 1 406.8, chunk 2 574.9; includes 2 lm_head, excludes copies) |
| Non-kernel | about 190 ms: chunk-1 pre-kernel idle 118 ms (of which 100 ms scratch allocation), in-layer inter-kernel idle 19 ms (chunk 1) and about 22 ms (chunk 2), request overhead about 41 ms |

Kernel table (K1 production attention, 981.7 ms): SDP 391.0 ms (111.1 + 279.9) 40%; up / gate / down GEMM 97.0 / 96.8 / 93.8 ms (about 11% each); swiglu 48.2; down input stage 35.0; Q and O GEMM 33.6 each; residual adds 15.8 + 15.4; norms 13.6 + 13.3; rope_q 12.8; gate/up input stage 11.7 + 11.8; Q f32->bf16 11.8; qkv stage 8.5; dequant (1050 calls) about 20; the rest about 14. FFN GEMMs plus swiglu are about 35% of kernel time and run at the low end of XMX efficiency.

## 3. Host-side findings

1. **Chunk scratch is re-allocated every request (fixed, committed).** `take_or_alloc_chunk_scratch -> ScratchBuffers::alloc_soa` (`llama/prefill.rs`) takes 99.5-101 ms on chunk 1 of every request (timer-confirmed), 0 ms on chunk 2 (buffer reuse). The scratch is released at the prefill-to-decode transition (`state.rs`, `session_cache.rs`). `spare_scratch_offer` keeps it only when `dgpu_tiers_active()` (`session_cache.rs`), which is set only for MoE models (`weights.rs`), so the dense llama path never kept it. Fix: process-wide `SPARE_SCRATCH_KEEP` set by llama prefill, gate becomes `dgpu_tiers_active() || SPARE_SCRATCH_KEEP`, llama alloc closure tries `spare_scratch_take(Chunked, cap == alloc_len)` first. Result on the B65: about 6,860 to about 7,710 tok/s (+11%, window -130 ms), greedy text and top-8 logprobs bit-identical. Cost: about +1 GB GPU held between requests (decode 2.18 to 3.17 GB), peak unchanged (3.19 GB). One fix run had a 2x GPU-time slowdown that did not recur and has no explanation. Lesson: check whether the offer gate is reachable for the arch before copying another arch's reuse path.
2. **`embed_lookup` is CPU-side:** about 13 ms (chunk 1) and 8 ms (chunk 2), plus a 3.3 ms hidden upload; 42-43 tiny copies at chunk start (about 1 ms); a 4.6 ms (chunk 1) / 10 ms (chunk 2) stall in layer 0 between `kv_write_V` and the SDP. Not fixed.
3. **Request-level overhead outside chunk timers (about 41 ms):** radix mid-prefill insert about 18 ms, memtrace leak warnings about 16 ms, tokenize reuse about 20 ms. The tokenizer and the `radix_snapshot_capture_err ... pool exhausted` warning are not the cause of the gap (at most 0.9 ms). The warning itself is unexamined.
4. **Decode is host-submit bound at ctx 1024 on the B65:** 717 launches per token at 16-17 us = 12.3 ms of a 13.8 ms step, 73.10 tok/s = 18.5% of bound (requirements.md section 9). On the PTL box the same decode is device-bound (device time 19.6 ms/step against 19.5 ms/token wall, no host gap) because the iGPU is slower per step, so the same launch count hides behind device time there.
5. Process notes: use a separate `CARGO_TARGET_DIR` per experiment so builds do not overwrite shared binaries. A non-interactive remote shell lacks the oneAPI environment; source `setvars.sh` first. The binary has no diagnostics feature, so `LAIATH_TRACE_*` is ignored; VTune 2026.6 `xpu-offload` gives per-kernel times (no vtune-lite; formerly unitrace).

## 4. Prefill kernels

### 4.1 Dequant to bf16 (committed)
- Root cause of the slow Q4_K/Q6_K/Q5_K/Q5_1 dequant: `size_t tid / bpr` and `tid % bpr` compiled to a 64-iteration scalar software-divide loop (about 1300 dynamic scalar instructions per thread against about 120 of real work). Fix: 32-bit index math via `template <typename IdxT> X_impl` plus a wrapper that keeps the original name and falls back to `size_t` when blocks exceed 0xFFFFFFFF. (Commit ids are omitted: the branch was rebased.) Q4_K 6144x2048 249 to 65 us, Q6_K 254 to 75, Q5_K 254 to 70, Q5_1 1815 to 296 us, bit-identical; shuffle_q40 neutral. Official prefill 6,912.65 to 6,927.64 tok/s.
- The packed 2-thread layout was not the limiter: SOA with 32-bit index 63 us against packed 2-thread 32-bit 65.6 us warm on the B65. The packed experiment was removed.
- Lesson: look at the GPU assembly for dynamic scalar-instruction counts before redesigning a layout; avoid 64-bit divide/modulo in kernels.

### 4.2 SDP bf16 output into the O projection (committed)
Feed the SDP bf16 output straight into the oneDNN bf16-in O projection (skips the bf16->f32 copy and the f32->bf16 staging).

### 4.3 Prefill SDP (attention): current production kernel K1
`laiath_esimd_sdp_hd128_bf16_causal_paged_lgrf` (`sdp_hd128_bf16_causal_lgrf.cpp`): grid (32 x n_heads_q, ceil(M/32)), 32-thread work group, kSplit = 4 intra-work-group KV split, one work group per (q-block, q head), about 96.5 KB SLM per work group, causal skipping by loop bound (1.5-3% over-minimal work). Because GQA group is 8 and each q head has its own work group, K/V is reloaded 8x per KV head. Measured: 26-31% of XMX peak (B65: 4096/8192/4096 6,737 us, 30.6 TFLOPS, 31.1%; 4096/4096/0 2,630 us, 26.6%). 391.0 ms of 981.7 ms per request.
- The older kernel `sdp_gqa_prefill_paged_hd128_lgrf` (entry `laiath_gqa_attention_prefill_dpas_bf16_paged_hd128`) shares K/V across the GQA heads of a KV head (nd_range {ceil(seq_q/16), n_kv_heads*16}, local {1,16}) but was built for group 16 (n_q_heads == 16 x n_kv_heads, host guard in the `.cpp`, wrapper in `attention.rs`), so it returned -1 for this model; its documented 40 TFLOPS at 512x4096 was a group-16 model.

### 4.4 Group-8 variant of the older kernel (experimental when measured; later made default-on, `LAIATH_LLAMA_PREFILL_G8=0` opts out)
- Design: kernel templated on G in {8, 16}. G=8: each thread handles 2 queries x 8 heads (16 DPAS lanes = query-in-pair x head), 16 threads per work group cover 32 queries, nd_range {ceil(seq_q/32), n_kv_heads*16}, local {1,16}; same SLM and barrier structure; Q via two 8x8 transposed block loads, per-lane causal limit vector, scalar mask-skip bound = first (minimum) query limit (using the maximum failed 7 cases on diagonal blocks), masked epilogue for the second query. Entry picks G=8 when `n_q_heads == 8 x n_kv_heads`; G=16 code and output unchanged (bit-identical on 7 shapes). `layer.rs` calls the direct `_hd128` entry (f32 Q in, f32 out) then `laiath_f32_to_bf16`, retries K1 on failure; the `attention.rs` wrapper guard is kept so other group-8 models are not silently re-routed.
- Version 1 (fp16 P x V accumulator): 3,568 us (57.8 TFLOPS, 58.8%) at 4096/8192/4096 on the B65, 1.9x faster than K1; end to end 6.8k to 8.1k tok/s (+19%). Accuracy was 3x worse than K1 (6.6e-3 max abs against the CPU oracle vs 2.0e-3) and flipped near-tie greedy tokens.
- Dominant error source: the fp16 accumulator. Version 2 (f32 accumulate, `<HP=true, G=8>`; Q hi+lo not needed): 1.2e-5 against the oracle, 4,682 us (44.0 TFLOPS, 44.8%), 0.695x of K1's time, 31% slower than version 1; requires `dst != q`. Skipping the rescale when no max moved was tried and rejected (spill 1536 to 2048 B, slower). AOT spill 1536 B on every variant.
- End to end with version 2: B65 6,847 to 7,523 tok/s (+9.9%, 34.4% of bound; SDP 391.0 to 273.5 ms; request kernel time 981.7 to 863.4 ms); PTL-338H 3,190 to 3,590 tok/s (+12.5%, 37.5% to 42.2% of its 8,510 bound; SDP 475 ms; K1 would be about 686 ms, estimated from the microbench). Added post-SDP f32->bf16 pass costs 11.2 ms, offsetting the removed Q convert (11.8 ms).
- Open: greedy output still differs from K1 on 2-3 of 3 reps at near-tie positions (baseline margins 0.011-0.08, shifts 0.04-0.19 nats), although the kernel is closer to the CPU oracle than K1 (K1's own bf16 output rounding is the likelier source; no fp32 logit reference run). The independent cold review (static) found no race/OOB/determinism defect; findings: no Rust ULT for group 8 (the existing ULT uses 32/2 heads, group 16), V bf16->fp16 convert saturates above 65504, stale comments (fixed). Determinism: bit-exact over 20 runs x 5 shapes, twice, on both boxes.
- Possible further steps (not done): bf16-in / bf16-out variant to drop the extra convert pass; the 1536 B spill; a faster mode between the two accumulators.

### 4.5 Other prefill facts
- Prefill GEMM family (up/gate/down about 1.15 ms per call at M=4096 on the B65, 2.5-3.2 ms on the PTL box) and swiglu (577 us per call) are the next-largest targets after SDP; no work done on them yet beyond the dequant.
- The 60% prefill target (13,111 tok/s, window about 0.62 s) needs about 560 ms of kernel time at zero host gap; the two experiments together reach roughly 8,300 tok/s on the B65 (not measured combined).

## 5. Decode kernels and results

- Committed earlier in the stage: Q4_K ESIMD GEMV and token-blocked decode SDP (produced by the in-tree kernel optimizer workflow) for the 16/2/128 shape.
- B65 results: decode ctx1024 73.10 tok/s (18.5% of 395.05 bound, host-submit bound); decode ctx131072 meets target (65.9%).
- PTL-338H decode (binary with the group-8 route OFF, `LAIATH_KV_TIERS=1`): ctx 1024 51.3 tok/s = 69.8% of its 73.53 bound (two runs, 51.31 and 51.29); ctx ~129K 14.99 tok/s = 99.05% of 15.14 (97.6% on actual KV bytes; one run, 3 reps within 0.2%). Both clear 60%.
- PTL VTune breakdown at ctx 1024 (19.6 ms per decode step, 73.8 GB/s aggregate, 69% of peak): q4kk GEMV `submit<8,4,4,4>` 30.4%, `Q6K_GEMV_SOA<4,1>` 22.4% (about 200 us per call, largest per call), `q4kk submit<8,8,4,2>` 11.8%, attention multiq phase 1 + 2 10.7% (44 MB in 2.1 ms, about 21 GB/s, so at most +8% tok/s from a perfect attention), `q4kk submit<24,8,4,2>` 7.8%, `q4k_soa_m1_rows<8>` 5.1%, q6k m1 ksplit 1.6%, elementwise and copies about 7.7%. Weight GEMVs are about 79% of device time. Per-kernel GB/s was not computed.
- Decode to prefill relation: decode at depth is KV streaming (128K point is at roofline), so remaining decode headroom is at short context (host launches on the B65, Q4_K/Q6_K GEMV bandwidth on the PTL box).

## 6. Methodology and tooling lessons

- Trust the number before the theory: the premise of the scratch hypothesis (spare stored) was wrong; the offer gate read first, the timer second, and only then the fix.
- Align GPU event timelines to the server log at a known anchor (good to about 1 ms) to separate host idle from kernel time; VTune adds about 4% to the window.
- Use a standalone C++ harness (`bench correct`, `bench r2r`, `bench bench`) for kernel correctness (CPU f32 oracle, scrambled block table with poisoned pool rows, odd seq_q, q_start > 0), group-16 bit-identical regression (HEAD copy with renamed symbols), and bit-exact repeat runs, then confirm in the engine; in-engine SDP per-call times matched standalone to within 1%.
- A greedy-text difference is judged by the logit margin at the first divergent position against the logit shift (near-tie criterion); an arm is compared with itself first (bit-equal baseline run to run).
- Measurement hygiene: separate `CARGO_TARGET_DIR` and fresh scratch dirs per box and per experiment; throttling on the PTL box (second microbench run 25% slower) means a run's first numbers are used and clock state is noted.
- Process: kernel diff review must be an independent read plus the run-to-run determinism harness run twice; a green build or standalone result is not acceptance.

## 7. Status

Scratch retention (`session_cache.rs`, `llama/prefill.rs`) is committed, and the group-8 prefill route is default-on (see `minicpm5-2b.requirements.md` section 9). Still open: a group-8 Rust unit test and quality comparison, a decision on the +1 GB resident scratch, and measuring the two changes together at one commit.
