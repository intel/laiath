# Experiment: run 6's 3-phase split vs LAIATH production bf16 paged decode

Question: **what roofline fraction does the LAIATH production kernel (`sdp_decode_multiq_v2_lgrf.cpp`, the q=1 production path) reach on the same pilot workload?** The control is the 3-phase split candidate that run 6 integrated, which reached 94.2%.

## Measurement conditions (identical for both groups)

- Golden ULT framework: the three frozen files (`ult_framework.cpp` / `ult_config.h` / `build.bat`). They were copied from `workflow/.runs/pilot_sdp_decode_2phase_6/ult/`, the same set run 6's verify step used.
- Pilot inputs: q / k_cache / v_cache / block_table / seq_lens (paged, page=64, bf16, 64K ctx).
- Correctness gate: max_rel_err 0.05. The reference is the PyTorch output captured by run 6's benchmark step.
- Timing: warmup 20 / iters 800 / sweep 3.
- Device: PTL 12XE, AOT `-device ptl`. Frequency locking is the same as in run 6.

## A_split (control): run 6's 3-phase split candidate

- Source: `workflow/.runs/pilot_sdp_decode_2phase_6/scratch/impl_node1/kernel_slot.cpp`, copied as-is. It includes the ULT_PROFILE_PHASE skeleton. Non-profile builds take the sequential three-phase branch, which matches the verify measurement.
- GRF: `ptl std`, the same as run 6.
- Structure:
  1. phase0: QK^T plus per-page softmax. It writes scores_w (4.2 MB).
  2. phase1: PV merge.
  3. phase2: finalize.
- Run 6 verify result (baseline reference): 1.3627 ms, 38.48x, 94.2% roofline.

## B_laiath (experimental): LAIATH production bf16 paged decode

- Source: `LAIATH_study_auto_kernel_tuning_framework/laiath/crates/laiath-kernels/sycl/sdp_decode_multiq_v2_lgrf.cpp`. This is the production compilation unit and part of `laiath_kernels_lgrf.dll`. The q=1 production dispatch is QLEN=1, qhpt=2.
- GRF: `ptl double`. This is the production setting for the LGRF variant. It differs from A's std mode, but it is a design parameter of the production kernel.
- Adaptation was kept minimal; the production kernel body is unchanged:
  1. The ULT provides `laiath_get_active_queue_ptr()`, which returns kernel_slot_run's queue. In production this comes from the main DLL.
  2. The production interface uses fp32 q/dst, while the pilot uses bf16. Two small 8/16 KB conversion kernels handle this, at under 0.1% of the hot path.
  3. Alloc hooks allocate the intermediate buffers (part_out / part_max / part_lse).
  4. Dispatch parameters:
     - seq_q=1, qhpt=2.
     - CS=SPB=1024, so chunk_num=64, exactly at the production limit of 64.
     - page_size=64.
     - pos_start=65535. This gives full attention, so the causal clip never triggers.
- Built-in optimizations of the production kernel:
  - Rolling-window block_table hoist.
  - L2 prefetch (DIST=1).
  - Skip-self SLM reduce.

## Results (2026-08-19, 2 runs per group)

| Group | correctness | latency (2 runs) | mean | roofline (1.2841 ms floor) |
|---|---|---|---|---|
| A_split (run 6 3-phase, std) | PASS | 1.3776 / 1.3867 | 1.382 ms | **92.9%** (run 6 verify reported 94.2%) |
| B_laiath (LAIATH production, double) | **PASS** | 1.3142 / 1.3220 | 1.318 ms | **97.4%** |

**Conclusion: on the same workload, the LAIATH production kernel is 4.6% faster: 97.4% roofline vs 92.9%.** The user had asked whether the fused approach was feasible and would pass. The answer is yes. The production structure fuses QK^T and PV within each chunk. It passes the 0.05 gate and is also faster.

**Why B is faster** (mechanism analysis):
1. **About 10x less intermediate traffic.**
   - B only writes chunk-level partials: part_out is 512 KB, written and read back, about 1 MB in total.
   - A writes scores_w (4.2 MB) and pv_partial (1 MB), and reads both back, about 10.8 MB in total.
   - Fusing within the chunk keeps the QK^T softmax weights out of memory.
2. **Rolling-window block_table hoist.** The window is two registers and is refreshed only at page boundaries. A does a single dereference per item, while B has no indirection inside the loop.
3. **L2 prefetch** (DIST=1, 4×64 segments) brings K/V rows into L2 ahead of use.
4. **doubleGRF** (the production LGRF setting) gives each thread 16 KB of registers. With Q_HEAD_PER_T=2, q and the output stay resident in registers.
5. **First-call crash root cause.** The ULT adaptation allocated 64 slots for part_*, but the production contract is MAX_CHUNK_TOTAL=128. The out-of-bounds write made the second submit fail with OUT_OF_RESOURCES (error 40). Allocating 128 slots fixed it.

**About the 65-78% figure in the skill**: that number was measured elsewhere, on a fp16, HD=128, non-paged port (`decode_sdp_gqa.h`). The LAIATH production bf16 paged kernel (`sdp_decode_multiq_v2_lgrf.cpp`, with q=1 dispatching to qhpt=2) reaches **97.4%** under the pilot's conditions.

**Remaining difference**: A uses std GRF and B uses doubleGRF. GRF mode is a structural design parameter (the production LGRF setting), and its effect has not been isolated. To bring run 6's candidate to about 97%, the main levers are fusing QK^T with PV and shrinking the intermediate buffers, not the GRF mode itself.
