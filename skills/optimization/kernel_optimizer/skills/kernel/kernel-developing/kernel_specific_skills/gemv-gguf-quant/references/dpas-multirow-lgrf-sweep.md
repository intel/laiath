# DPAS multi-row (N_TILE=8, LGRF) sweep — M=48/N=14336/K=4096, 2026-09-10

## Context

The "Launch-shape menu" in the main SKILL.md flags `(N_TILE=8, LGRF)` as
the one never-measured cell of the N_TILE x GRF-mode 2x2 (`assets/` ships
only `*_lgrf.cpp` at N_TILE=8, and the std-GRF search never tried LGRF at
that tile). This is that measurement, at a GEMV-like decode-batch shape
(M=48/N=14336/K=4096, roofline 587.4 GB/s) rather than the MoE-chunk shape
the rest of the section's numbers were measured on — plus a 10-attempt
follow-up sweep against the real LAIATH production kernel source once a
production reference became available. `tools/esimd_q4k_gemv_probe/`
holds every kernel variant below.

## Attempts

| # | Approach | Result | Why it failed/worked |
|---|----------|--------|----------------------|
| 1 | **DPAS multi-row, single-launch M_SUBS=3** (M_SUB=16 x 3), dequants each weight super-block ONCE per thread, reused across all 3 M-sub-accumulators (DRAM weight traffic matches contract-bytes exactly, no re-read) | **182 us, 32.6% roofline** — best of all 10 | The (N_TILE=8, LGRF) cell, finally measured. `esimd_q4k_gemv_probe.cpp`. Correctness verified (bf16-truncation-matched CPU reference, 3%-quota gate) |
| 2 | Same kernel, per-row scalar dequant ALU stripped entirely (ablation, not a standalone design) | 23 us faster only, 37.1% roofline | Ceiling is NOT decode ALU. Most likely the 3x'd activation-gather instruction count (768 `lsc_gather` calls/thread, since gathering happens per-M_SUBS-per-ksub). Batching those gathers into one call per half-super-block hit an IGC internal compiler error (register-pressure/codegen limit) — not pursued further |
| 3 | Scalar (non-DPAS) equivalent: batch M into the accumulator instead of DPAS, per `esimd-quantized-gemv`'s small-M fallback pattern | 611 us, 9.7% roofline | 48 separate 256-wide ALU reduction trees per super-block per thread dominates hard. DPAS is still the better ESIMD path at this K=4096 shape — contradicts `esimd-quantized-gemv`'s general note that DPAS "loses on deep-K (K>=4096)"; that note was measured on a different shape and does not generalize to this one |
| 4 | LAIATH production port verbatim (`esimd_q4k_gemv_msub_probe.cpp`, VL=512/K_SPLIT=4/ROWS=4/M_SUB=8, per LAIATH's own ncols>=4096 dispatch band) — see "LAIATH comparison" below | 5.3% roofline | Worse than attempt 3's naive scalar try, not better |
| 5 | Same LAIATH-style kernel, M_SUB=16 | 1.0% roofline | Sweeping M_SUB up (reducing the redundant-read multiplier) made it monotonically MUCH worse — opposite of the "fewer redundant re-reads" theory |
| 6 | Same, M_SUB=24 | 0.99% roofline | Same trend continues |
| 7 | Same, M_SUB=48 | 0.58% roofline, with register spill | Same trend, now also spilling |
| 8 | Isolate just the "accumulate-once-reduce-once" half of the LAIATH delta (no grid-split, plain 1-thread-per-row scalar kernel) | 2.5% roofline, 5952-byte register spill | A single thread's persistent `acc[48]` at 32 floats each = 6144 B already exceeds std GRF's 4 KiB budget |

(Attempts 1-3 measured "cold", before a production reference was
available; 4-8 are the follow-up LAIATH-comparison sweep, described
below — together the "10 distinct ESIMD attempts" this shape has now
seen, counting the diagnostic variants above.)

## LAIATH comparison (what production actually does, and why it doesn't transfer)

Follow-up sweep against the real LAIATH production kernel source
(`LAIATH`
`laiath-kernels/sycl/{esimd_dpas_ggemv_q4_k_m_lgrf,
esimd_dequant_matvec_q4_k_soa_bf16in_m_hoist,esimd_dequant_matvec}.cpp`),
checking every other production Q4_K M-batched design that repo ships.

LAIATH's actual production scalar multi-M design
(`submit_q4_k_soa_bf16in_m` in `esimd_dequant_matvec.cpp`) uses a
**GRID-SPLIT over the M axis at a hard cap M_SUB<=8**
(`n_subs = ceil(m/M_SUB)`, dispatched as extra workgroups in the SAME
launch, each redundantly re-reading the same row's weight bytes — the
repo's own comment claims this stays ~L1/L2-hit, not a full DRAM re-read,
on their box) plus an accumulate-into-`simd<float,32>`-then-reduce-once
pattern (never a full 256-wide tree-reduce per M row — that mistake is
exactly what made attempt 3 above measure 9.7%).

Ported verbatim (attempt 4) and measured **5.3% roofline — worse than the
naive scalar attempt, not better** — on THIS box/shape. Attempts 5-7
(sweeping M_SUB up) made it monotonically worse, the opposite of what
"fewer redundant re-reads" predicts: the grid-split's cross-workgroup
L1/L2-sharing assumption from LAIATH's source box evidently does not hold
the same way on this B70/BMG box's driver/scheduler. Isolating just the
accumulate-once-reduce-once fix in isolation (attempt 8) also lost.

**Conclusion**: attempt 1 (32.6%, DPAS multi-row, single-launch M_SUBS=3)
remains the best of all 10 attempts tried on this shape. LAIATH's own
reference designs do not transfer as-is to this box and would need their
own re-tuning to even match, let alone beat, the sycl-tla result below
(their absolute numbers were measured on a different GPU, "Arc 140V", a
mobile Xe2/Lunar-Lake iGPU, not B70/BMG).

## Bottom line vs. sycl-tla

This 32.6% is the real ESIMD ceiling found so far for this exact shape,
and it is well BELOW the sycl-tla/CUTLASS port's **59.9% roofline** on the
same shape (see `sycl-tla-quantized-gemv`'s queue-fidelity section) — for
M=48/N=14336/K=4096 specifically, sycl-tla is the stronger backend. Per
this comparison's own decision rule, no further ESIMD attempts were made;
the search moved to sycl-tla-side tuning instead. The untried ESIMD levers
in the main SKILL.md's launch-shape menu (input windowing, k-split,
WG-level SLM-shared dequant to cut the redundant gather count) remain open
if a future search wants to push the ESIMD side further.
