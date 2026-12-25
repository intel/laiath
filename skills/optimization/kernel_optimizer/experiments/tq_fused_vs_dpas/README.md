# Experiment: adapting the LAIATH production TQ-K3V4 kernel to the pilot (q=3 MTP3)

Goal: adapt the LAIATH production chunk-fused TQ kernel (`esimd_attention_turboquant_decode_paged_v2_lgrf.cpp`) to pilot_tq_sdp_decode, and compare it with the DPAS version the workflow grew (node 26: 2.730 ms / 10.5% roofline). The pilot is K3V4, seq_q=3, GQA 16:2, HD=256, 64K ctx, page=256.

## Final result (2026-08-20)

**Correctness: PASS** (max_rel_err 0.00437, tol 0.01).

**Latency: 1.747 ms = 16.4% roofline.** The roofline floor is 0.287 ms: 30 MB of quantized traffic at 104.5 GB/s.

Compared with node 26 it is **56% faster** (1.747 vs 2.730 ms), and roofline goes from 10.5% to 16.4%.

## Adaptation notes

The production kernel body needed only 2 small changes; everything else is done in the harness.

1. **Packing-order conversion (the key to numerical correctness).** The pilot's packed data is MSB-first, as in baseline `unpack_kbits`:
   - For K (3-bit), the high 3 bits of each triplet come first.
   - For V, the high nibble holds the even element.

   The LAIATH compression side is **LSB-first**:
   - For K, c0 sits in the low 3 bits.
   - For V, the low nibble holds the even element.

   The harness converts once: it bit-reverses every 3 bytes of K and swaps the nibbles of every byte of V.
2. **Per-head key_centroids indexing.** Production takes a single [8] table, while the pilot has [2,8]. The fix is a 1-line change in the production code: `key_centroids[kv_head_idx * 8 + j]`.
3. **v_zero packing.** Production's `kv_pool_v_scale` is a [row,head,2] fp16 array with scale and zero interleaved. The pilot uses two separate buffers, so the harness interleaves them.
4. **Scale semantics.** Production uses `kq_post_scale = scale * FWHT_NORM` (1/16). The pilot baseline folds `attn_scale/D` (1/4096) into q_fwht, so the harness passes `scale = 1/256`.
5. **Causal boundary.** Production's mask, `ki > attend_len - QLEN + qi`, would exclude the last 2 tokens of the pilot cache, which are all visible in the baseline. The harness passes `attend_len = 65539`. chunk_num stays at 64, so nothing goes out of bounds, and the mask never triggers.
6. **MTP new tokens.** The production kernel only attends to the cache. The host computes the partial for the 3 new tokens once, using the baseline math, and writes it into part_* slot 64. phase2 then merges 65 chunks.
7. **queue/dllimport.** The ULT link step provides the `laiath_get_active_queue_ptr` symbol directly.

## Optimization exploration (all measured, under the same ULT conditions)

| Config | latency (ms) | roofline | Notes |
|---|---|---|---|
| node 26 (workflow DPAS version) | 2.730 | 10.5% | Baseline comparison |
| Production kernel baseline | 1.897 | 15.1% | qhpt=6, cs=spb=1024 |
| cs=2048 | 1.940 | 14.8% | 32 chunks, worse |
| SPB=512/CS=1024 | 2.586 | 11.1% | Skip-self SLM reduce, worse |
| prefetch t+2 | 1.917 | 15.0% | No improvement |
| qhpt=3 (8 groups) | 2.338 | 12.3% | COOP exchange overhead |
| qhpt=2 | FAIL | — | axis_groups=12 does not divide HD |
| **merged scales (single 8B load)** | 1.769 | 16.2% | Messages 5→4 |
| **+ single 96B K load** | 1.758 | 16.3% | Messages 4→3 |
| **+ prefetch 128B** | **1.747** | **16.4%** | Best |
| SKIP_DEQUANT probe | 1.894 | — | **dequant compute ≈ 0** |

## Attribution

- **Not compute-bound.** The SKIP_DEQUANT probe keeps all loads but skips unpack, table lookup and affine. Its time barely changes (1.894 vs 1.897 ms), so dequant compute costs about 0.
- **Latency-bound.** Effective bandwidth is only about 17 GB/s, 16% of the 104.5 GB/s peak. Each token runs a serial load → dot → softmax → PV dependency chain, and 512 threads (doubleGRF) is not enough occupancy to hide load latency.
- **Message merging is the only effective lever.** Going from 5 to 3 LSC messages per token gave an 8% gain (1.897 → 1.747 ms).
- **The user's expectation is confirmed:** a kernel whose compute and memory costs are close is hard to optimize.
  - 16.4% is still far from 50%.
  - The common knobs (SPB, qhpt, prefetch, unroll) all had no effect or made things worse.
  - **Structurally, it needs a fundamental change in occupancy or software pipelining.** Switching doubleGRF to std would spill, and node 26 already showed that DPAS is hard to make work here.

## Build

- `tq_kernel.cpp`: the production kernel plus explicit instantiations (<3,6,1024,1024>, etc.) in its own TU, so incremental rebuilds take seconds.
- `tq_ult_harness.cpp`: the ULT harness, with extern template declarations before the #include. Harness changes recompile in seconds.
- `build.bat`: staged build. The kernel object is built once; the harness object and the link step are rebuilt each iteration.
- Compile: `-fsycl -fsycl-targets=spir64_gen -Xs "-device ptl -options -doubleGRF"`. The ocloc environment is required.
- Run: `run_ult.bat [iters]`. It calls the exe by absolute path to avoid the NoDefaultCurrentDirectoryInExePath pitfall.
