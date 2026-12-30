// Copyright (C) 2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0

// FFI bindings for dequant-matvec SYCL kernels.
//
// These wrap the C functions exported from sycl/dequant_matvec.cpp.
// The SYCL DLL uses the global queue from gpu_runtime.cpp (no queue parameter).
//
// Usage:
//   1. GpuDevice::init() to initialize the SYCL queue
//   2. Allocate DeviceBuffers for weight/input/output
//   3. Call dispatch_dequant_matvec()
//   4. GpuDevice dropped → shutdown

// ---------------------------------------------------------------------------
// FFI declarations (no queue parameter — uses global queue)
// ---------------------------------------------------------------------------
// @laiath-trace-BEGIN (auto-generated; regenerate by parsing extern "C" blocks and generating mod raw + timing wrappers)
#[cfg(feature = "sycl")]
mod raw {
    unsafe extern "C" {
        pub fn laiath_dequant_matvec_q8_0(weight: *const u8, input: *const f32, output: *mut f32, nrows: i32, ncols: i32) -> i32;
        pub fn laiath_dequant_matvec_q4_0(weight: *const u8, input: *const f32, output: *mut f32, nrows: i32, ncols: i32) -> i32;
        /// ESIMD Q4_0 dense matvec - 16-lane ESIMD per 32-weight block (AOS path).
        /// Replaces the scalar kernel for QKV / gate / alpha / beta / ssm_out and
        /// shared-expert trio projections on Q4_0-pure models.
        pub fn laiath_esimd_dequant_matvec_q4_0(weight: *const u8, input: *const f32, output: *mut f32, nrows: i32, ncols: i32) -> i32;
        /// ESIMD Q4_0 dense matvec, SOA layout (tuned VL=512, ROWS=4, K_SPLIT=2).
        /// Requires weights pre-split into separate scales (fp16) + nibble arrays.
        /// Measured ~77-84 % of PTL's 130 GB/s DRAM peak vs ~24-35 % for AOS.
        pub fn laiath_esimd_dequant_matvec_q4_0_soa(scales: *const u8, qs: *const u8, input: *const f32, output: *mut f32, nrows: i32, ncols: i32) -> i32;
        /// DPAS GEMM for Q4_0 SOA weights (prefill batched GEMM).
        /// M = seq_len (batch dimension); each of M rows of `input` contributes
        /// one row of `output`. Same scales/qs layout as the GEMV kernel.
        /// Requires nrows % 32 == 0 and ncols % 32 == 0.
        pub fn laiath_esimd_dpas_gemm_q4_0_soa(scales: *const u8, qs: *const u8, input: *const f32, output: *mut f32, M: i32, nrows: i32, ncols: i32) -> i32;
        /// doubleGRF (256-GRF) variant of the chunked DPAS GEMM, GGEMV-style
        /// Usage-2 layout per xe2-dpas-patterns skill. Lives in a separate DLL
        /// (laiath_kernels_lgrf.dll) built with -doubleGRF.
        ///
        /// I/O: bf16 (u16) activation input, bf16 (u16) output. Q4_0 SOA weight.
        /// DPAS compute is transposed: acc[ni*16 + mj] = C[mj, ni]; output is
        /// scatter-written so host sees the standard [M, N] row-major layout.
        pub fn laiath_esimd_dpas_ggemm_q4_0_soa_chunked_lgrf(chunks: *const i32, num_chunks: i32, scales: *const u8, qs: *const u8, input_bf16: *const u16, output_bf16: *mut u16, nrows: i32, ncols: i32) -> i32;
        /// bf16 gather variant: src f32 → dst bf16, rows indexed by indices[M].
        /// Used by LGRF path to build the bf16 activation batch that the GGEMV
        /// kernel consumes directly.
        pub fn laiath_gather_rows_f32_to_bf16(src: *const f32, indices: *const i32, dst: *mut u16, M: i32, ncols: i32) -> i32;
        /// Q8_0 (packed AOS) row gather, f32 out: `dst[r*dst_ld + dst_col0 + c] = dequant(row ids[r])[c] * scale`,
        /// byte-equal to the host `embed_lookup` Q8_0 arm then `*= scale`. `ids`: device i32 `[n_rows]`; an id
        /// outside `[0, vocab)` writes NaN over the row. -4 on bad args.
        pub fn laiath_gather_rows_q8_0_scaled_f32(table_q8_0: *const u8, ids: *const i32, n_rows: i32, cols: i32, vocab: i32, scale: f32, dst: *mut f32, dst_ld: i32, dst_col0: i32) -> i32;
        pub fn laiath_gather_rows_q8_0_scaled_f32_items(table_q8_0: *const u8, ids: *const i32, n_rows: i32, cols: i32, vocab: i32, scale: f32, dst: *mut f32, dst_ld: i32, dst_col0: i32) -> i64;
        /// Same gather over the SOA split Q8_0 layout (`split_q8_to_soa`: f16 scales, i8 values), e.g. the
        /// tied Gemma 4 LM head `output_soa`.
        pub fn laiath_gather_rows_q8_0_soa_scaled_f32(scales_f16: *const u8, qs_i8: *const u8, ids: *const i32, n_rows: i32, cols: i32, vocab: i32, scale: f32, dst: *mut f32, dst_ld: i32, dst_col0: i32) -> i32;
        pub fn laiath_gather_rows_q8_0_soa_scaled_f32_items(scales_f16: *const u8, qs_i8: *const u8, ids: *const i32, n_rows: i32, cols: i32, vocab: i32, scale: f32, dst: *mut f32, dst_ld: i32, dst_col0: i32) -> i64;
        /// Strided f32 row copy: `dst[r*dst_ld + dst_col0 + c] = src[(idx ? idx[r] : r)*src_ld + c]`. -4 on bad args.
        pub fn laiath_gather_rows_f32_strided(src: *const f32, src_ld: i32, idx_or_null: *const i32, n_rows: i32, cols: i32, dst: *mut f32, dst_ld: i32, dst_col0: i32) -> i32;
        pub fn laiath_gather_rows_f32_strided_items(src: *const f32, src_ld: i32, idx_or_null: *const i32, n_rows: i32, cols: i32, dst: *mut f32, dst_ld: i32, dst_col0: i32) -> i64;
        /// bf16 → bf16 row gather (RAW u16 copy, bit-identical), rows indexed by
        /// a DEVICE-resident `indices[M]`. Used by DSpark's sequential markov
        /// chain to select step k's `markov_w1` row from step (k-1)'s on-device
        /// argmax without a host round-trip.
        pub fn laiath_gather_rows_bf16(src: *const u16, indices: *const i32, dst: *mut u16, M: i32, ncols: i32) -> i32;
        /// bf16 → bf16 indexed row scatter (RAW u16 copy, bit-identical):
        /// `dst[indices[m]] = src[m]` for m < M, DEVICE-resident `indices[M]`.
        /// Rows with an index outside `[0, dst_rows)` are skipped. Indices must be
        /// distinct. Inverse of `laiath_gather_rows_bf16` (DSpark radix publish, KD-DR1).
        pub fn laiath_scatter_rows_bf16(src: *const u16, indices: *const i32, dst: *mut u16, M: i32, ncols: i32, dst_rows: i32) -> i32;
        /// bf16 weighted scatter-add: src bf16, dst f32 (converts bf16→f32 + add).
        pub fn laiath_scatter_add_rows_weighted_bf16_to_f32(src: *const u16, target_idx: *const i32, weight: *const f32, dst: *mut f32, M: i32, ncols: i32) -> i32;
        /// Atomicless grouped scatter-add (Round 77, replaces global atomic_add).
        ///
        /// `inv_perm[seq_len, n_used]` and `inv_weight[seq_len, n_used]` are the
        /// inverse permutation built host-side: `inv_perm[t, k] = i` where `i` is
        /// the row in `src` (sorted by expert) that contains token `t`'s k-th
        /// contribution. Each (t, c) thread sums n_used weighted bf16→f32 reads
        /// and emits ONE non-atomic store to `dst[t, c]`. Caller MUST zero `dst`
        /// before invocation (kernel uses `=` not `+=`).
        pub fn laiath_scatter_add_rows_weighted_bf16_to_f32_grouped(src: *const u16, inv_perm: *const i32, inv_weight: *const f32, dst: *mut f32, seq_len: i32, ncols: i32, n_used: i32) -> i32;
        /// Device-side dequant-gather: read ONE Q4_0 row from a [vocab, hidden]
        /// weight table, indexed by a DEVICE-resident i32 token index, and write
        /// the dequantized f32 row to `dst`. Used by MTP draft loop to skip the
        /// D→H argmax wait (~3 ms) + the CPU-side `embed_lookup` + H→D upload.
        pub fn laiath_dequant_gather_row_q4_0(weight_base: *const u8, token_idx_device: *const i32, dst: *mut f32, hidden_size: i32) -> i32;
        /// Q8_0 variant of `laiath_dequant_gather_row_q4_0`.
        pub fn laiath_dequant_gather_row_q8_0(weight_base: *const u8, token_idx_device: *const i32, dst: *mut f32, hidden_size: i32) -> i32;
        /// Q4_K variant of `laiath_dequant_gather_row_q4_0` — Phase-2 step 2.5
        /// (task 04-28-q4km-fast-decode-mtp). Required for Qwen3.6 Q4_K_M whose
        /// `token_embd.weight` is Q4_K (per phase1-gguf-facts.md). Without this,
        /// MTP draft chain error-exits on dtype 12 at `mtp_int4.rs:780`.
        pub fn laiath_dequant_gather_row_q4_k(weight_base: *const u8, token_idx_device: *const i32, dst: *mut f32, hidden_size: i32) -> i32;
        /// KG1 (task 12-11-qwen38-flash-iq2-mtp): IQ4_XS multi-row gather. `dst[r*hidden..]` = dequant of row
        /// `ids_device[r]` for r < n_rows, bitwise equal to `laiath_model::dequant_ref::dequant_row(23)`.
        pub fn laiath_dequant_gather_rows_iq4_xs(weight_base: *const u8, ids_device: *const i32, n_rows: i32, dst: *mut f32, hidden_size: i32, vocab: i32) -> i32;
        /// Q5_K variant (task 12-11 DFlash2 mask-token embedding; target
        /// `token_embd` is Q5_K). Same signature as the Q4_K one.
        pub fn laiath_dequant_gather_row_q5_k(weight_base: *const u8, token_idx_device: *const i32, dst: *mut f32, hidden_size: i32) -> i32;
        /// Step-3 bf16 I/O variant of Q4_0 SOA GEMV. Input/output are packed bf16
        /// (u16). Internal accumulation stays f32.
        pub fn laiath_esimd_dequant_matvec_q4_0_soa_bf16(scales: *const u8, qs: *const u8, input: *const u16, output: *mut u16, nrows: i32, ncols: i32) -> i32;
        /// Step-3 bf16-input, f32-output variant. Used by GDN/FA projections
        /// where input (normed hidden) is bf16 but output feeds f32 internal ops.
        pub fn laiath_esimd_dequant_matvec_q4_0_soa_bf16in(scales: *const u8, qs: *const u8, input: *const u16, output: *mut f32, nrows: i32, ncols: i32) -> i32;
        /// Multi-M Q4_0 SOA bf16-in variant. For m in 1..=15 processes M
        /// activation rows against the SAME weight row in one kernel launch —
        /// weight read once, activations fan out. Per-(row, m) dot product is
        /// bit-identical to the seq=1 kernel (same reduction order, 8-partial
        /// rotation). Layouts:
        ///   input:  [m, ncols] bf16 row-major
        ///   output: [m, nrows] f32  row-major
        pub fn laiath_esimd_dequant_matvec_q4_0_soa_bf16in_m(scales: *const u8, qs: *const u8, input: *const u16, output: *mut f32, nrows: i32, ncols: i32, m: i32) -> i32;
        /// 2026-06-02 — N-sessions ptr-array variant of `_bf16in_m`.
        /// Identical math + weight amortization, but reads each row's
        /// activation from an independent device pointer in
        /// `input_ptrs[0..n]` and writes each row's output to an
        /// independent pointer in `output_ptrs[0..n]`. Used by the
        /// batched MTP draft path so per-session scratches that are
        /// physically discontiguous in device memory don't need to be
        /// stack/unstack-copied to a contiguous slab.
        ///
        /// Caller guarantees n in 1..=15. ncols must be >= 256 and a
        /// multiple of 256 (≥ 512 picks the K_SPLIT=2 path).
        pub fn laiath_esimd_dequant_matvec_q4_0_soa_bf16in_n_sessions(scales: *const u8, qs: *const u8, input_ptrs: *const *const u16, output_ptrs: *const *mut f32, nrows: i32, ncols: i32, n: i32) -> i32;
        /// Multi-M Q4_0 SOA bf16-in → bf16-out variant. Same semantics as
        /// `_bf16in_m` but writes bf16 output.
        pub fn laiath_esimd_dequant_matvec_q4_0_soa_bf16_m(scales: *const u8, qs: *const u8, input: *const u16, output: *mut u16, nrows: i32, ncols: i32, m: i32) -> i32;
        pub fn laiath_dequant_matvec_q4_k(weight: *const u8, input: *const f32, output: *mut f32, nrows: i32, ncols: i32) -> i32;
        pub fn laiath_dequant_matvec_q5_k(weight: *const u8, input: *const f32, output: *mut f32, nrows: i32, ncols: i32) -> i32;
        /// ESIMD Q5_K dense matvec (fast path, avoids async-lifetime page fault).
        pub fn laiath_esimd_dequant_matvec_q5_k(weight: *const u8, input: *const f32, output: *mut f32, nrows: i32, ncols: i32) -> i32;
        pub fn laiath_dequant_matvec_q6_k(weight: *const u8, input: *const f32, output: *mut f32, nrows: i32, ncols: i32) -> i32;
        /// Q6_K batched matvec for MoE down-proj (Qwen3.6).
        pub fn laiath_dequant_matvec_q6_k_batched(weight_base: *const u8, expert_indices: *const i32, expert_stride: i64, input_base: *const f32, output: *mut f32, rows_per_batch: i32, ncols: i32, n_batch: i32) -> i32;
        /// ESIMD Q6_K dequant-matvec (higher bandwidth, block_load + SIMD dequant).
        pub fn laiath_esimd_dequant_matvec_q6_k(weight: *const u8, input: *const f32, output: *mut f32, nrows: i32, ncols: i32) -> i32;
        /// ESIMD Q8_0 dequant-matvec (block_load + SIMD dequant).
        pub fn laiath_esimd_dequant_matvec_q8_0(weight: *const u8, input: *const f32, output: *mut f32, nrows: i32, ncols: i32) -> i32;
        /// ESIMD Q8_0 SOA dequant-matvec (aligned block_load, SOA layout).
        /// scales: fp16[], contiguous [nrows * blocks_per_row] scales.
        /// values: int8[], contiguous [nrows * blocks_per_row * 32] quantized values.
        pub fn laiath_esimd_dequant_matvec_q8_0_soa(scales: *const u8, values: *const u8, input: *const f32, output: *mut f32, nrows: i32, ncols: i32) -> i32;
        /// ESIMD Q4_K SOA fused gate+up+SwiGLU -- two independent SOA sets.
        ///
        /// gate_* arrays are the SOA for the gate projection weight matrix.
        /// up_*   arrays are the SOA for the up projection weight matrix.
        /// Computes: output[i] = silu(gate_dot(i)) * up_dot(i)
        pub fn laiath_esimd_moe_gate_up_swiglu_q4k_soa_fused(gate_d: *const u8, gate_dmin: *const u8, gate_scales: *const u8, gate_qs: *const u8, up_d: *const u8, up_dmin: *const u8, up_scales: *const u8, up_qs: *const u8, expert_indices: *const i32, input: *const f32, output: *mut f32, rows_per_batch: i32, ncols: i32, n_batch: i32) -> i32;
        /// Scattered variant: per-expert pointer arrays instead of contiguous+indices.
        pub fn laiath_esimd_moe_gate_up_swiglu_q4k_soa_fused_scattered(gate_d_ptrs: *const *const u8, gate_dmin_ptrs: *const *const u8, gate_scales_ptrs: *const *const u8, gate_qs_ptrs: *const *const u8, up_d_ptrs: *const *const u8, up_dmin_ptrs: *const *const u8, up_scales_ptrs: *const *const u8, up_qs_ptrs: *const *const u8, input: *const f32, output: *mut f32, rows_per_batch: i32, ncols: i32, n_batch: i32) -> i32;
        /// Gemma 4 fused gate+up + GeGLU MoE kernel (single Q4_K SOA stream).
        ///
        /// Input shape (per Gemma 4's `ffn_gate_up_exps.weight`):
        ///   `[hidden, 2*intermediate, n_experts]` Q4_K
        ///
        /// Gate-half occupies rows `[0, intermediate)` for each expert; up-half
        /// occupies rows `[intermediate, 2*intermediate)`. The kernel walks
        /// both halves of the same SOA buffer, computes `gate * gelu_tanh(up)`
        /// per output row, and emits `[n_batch * intermediate]` f32.
        ///
        /// `rows_half` = intermediate (e.g. 704 for 26B-A4B).
        /// `ncols` = hidden (e.g. 2816). Must be a multiple of 256 (Q4_K block size).
        pub fn laiath_esimd_moe_gate_up_geglu_q4k_fused_soa_bf16in(
            fused_d: *const u8, fused_dmin: *const u8,
            fused_scales: *const u8, fused_qs: *const u8,
            expert_indices: *const i32,
            input: *const u16, output: *mut f32,
            rows_half: i32, ncols: i32, n_batch: i32,
        ) -> i32;
        /// ROWS=4-tiled variant of the Gemma 4 fused gate+up+GeGLU kernel
        /// above. Same signature/semantics; K_SPLIT fixed at 1 (K_SPLIT=2
        /// truncates blocks_per_row=11 for Gemma). Requires
        /// `rows_half % 4 == 0` (true for Gemma 4: 704).
        pub fn laiath_esimd_moe_gate_up_geglu_q4k_fused_soa_bf16in_rows4(
            fused_d: *const u8, fused_dmin: *const u8,
            fused_scales: *const u8, fused_qs: *const u8,
            expert_indices: *const i32,
            input: *const u16, output: *mut f32,
            rows_half: i32, ncols: i32, n_batch: i32,
        ) -> i32;
        /// K_SPLIT=2 variant of Q4_K SOA fused gate+up+SwiGLU (bf16 input).
        /// Two threads collaborate per output row via SLM reduction. Dispatched
        /// when ncols >= 2048 (blocks_per_row divisible by K_SPLIT=2).
        pub fn laiath_esimd_moe_gate_up_swiglu_q4k_soa_fused_bf16in_ksplit(gate_d: *const u8, gate_dmin: *const u8, gate_scales: *const u8, gate_qs: *const u8, up_d: *const u8, up_dmin: *const u8, up_scales: *const u8, up_qs: *const u8, expert_indices: *const i32, input: *const u16, output: *mut f32, rows_per_batch: i32, ncols: i32, n_batch: i32) -> i32;
        /// Multi-M variant of Q4_K SOA fused gate+up+SwiGLU (K_SPLIT=2). One
        /// launch covers m tokens × n_batch experts × rows_per_batch output
        /// rows. See esimd_moe_batched.cpp:2634. Exposed here for benches.
        pub fn laiath_esimd_moe_gate_up_swiglu_q4k_soa_fused_bf16in_ksplit_m(gate_d: *const u8, gate_dmin: *const u8, gate_scales: *const u8, gate_qs: *const u8, up_d: *const u8, up_dmin: *const u8, up_scales: *const u8, up_qs: *const u8, expert_indices: *const i32, input: *const u16, output: *mut f32, rows_per_batch: i32, ncols: i32, n_batch: i32, m: i32) -> i32;
        /// Multi-M variant of Q4_K SOA batched-perbatch down projection.
        /// See esimd_moe_batched.cpp:2748.
        pub fn laiath_esimd_dequant_matvec_q4_k_soa_batched_perbatch_m(d_base: *const u8, dmin_base: *const u8, scales_base: *const u8, qs_base: *const u8, expert_indices: *const i32, input_base: *const f32, output_base: *mut f32, nrows: i32, ncols: i32, n_batch: i32, m: i32) -> i32;
        /// Multi-M variant of Q6_K SOA batched-perbatch down projection.
        /// See esimd_moe_batched.cpp:2824.
        pub fn laiath_esimd_dequant_matvec_q6_k_soa_batched_perbatch_m(ql_base: *const u8, qh_base: *const u8, scales_base: *const u8, d_base: *const u8, expert_indices: *const i32, input_base: *const f32, output_base: *mut f32, nrows: i32, ncols: i32, n_batch: i32, m: i32) -> i32;
        // (GPTQ W4A16 and gpu_transpose symbols omitted on the mergeback
        // int4-pure port; they are not referenced by any *_int4 code path
        // and are not exported from the mergeback laiath_kernels DLL.)
    }
}

#[cfg(not(feature = "sycl"))]
#[allow(dead_code)]
mod raw {}

#[cfg(feature = "sycl")]
#[inline]
#[allow(non_snake_case, clippy::too_many_arguments)]
pub unsafe fn laiath_dequant_matvec_q8_0(weight: *const u8, input: *const f32, output: *mut f32, nrows: i32, ncols: i32) -> i32 {
    if !crate::trace::enabled() {
        return unsafe { raw::laiath_dequant_matvec_q8_0(weight, input, output, nrows, ncols) };
    }
    let t0 = crate::trace::now_ns();
    let rc = unsafe { raw::laiath_dequant_matvec_q8_0(weight, input, output, nrows, ncols) };
    crate::trace::sync_if_enabled();
    let dur = crate::trace::now_ns() - t0;
    let shape = format!("nrows={nrows} ncols={ncols}");
    crate::trace::record("laiath_dequant_matvec_q8_0", "u8,f32", "f32", &shape, t0, dur);
    rc
}

#[cfg(feature = "sycl")]
#[inline]
#[allow(non_snake_case, clippy::too_many_arguments)]
pub unsafe fn laiath_dequant_matvec_q4_0(weight: *const u8, input: *const f32, output: *mut f32, nrows: i32, ncols: i32) -> i32 {
    if !crate::trace::enabled() {
        return unsafe { raw::laiath_dequant_matvec_q4_0(weight, input, output, nrows, ncols) };
    }
    let t0 = crate::trace::now_ns();
    let rc = unsafe { raw::laiath_dequant_matvec_q4_0(weight, input, output, nrows, ncols) };
    crate::trace::sync_if_enabled();
    let dur = crate::trace::now_ns() - t0;
    let shape = format!("nrows={nrows} ncols={ncols}");
    crate::trace::record("laiath_dequant_matvec_q4_0", "u8,f32", "f32", &shape, t0, dur);
    rc
}

    /// ESIMD Q4_0 dense matvec - 16-lane ESIMD per 32-weight block (AOS path).
    /// Replaces the scalar kernel for QKV / gate / alpha / beta / ssm_out and
    /// shared-expert trio projections on Q4_0-pure models.
#[cfg(feature = "sycl")]
#[inline]
#[allow(non_snake_case, clippy::too_many_arguments)]
pub unsafe fn laiath_esimd_dequant_matvec_q4_0(weight: *const u8, input: *const f32, output: *mut f32, nrows: i32, ncols: i32) -> i32 {
    if !crate::trace::enabled() {
        return unsafe { raw::laiath_esimd_dequant_matvec_q4_0(weight, input, output, nrows, ncols) };
    }
    let t0 = crate::trace::now_ns();
    let rc = unsafe { raw::laiath_esimd_dequant_matvec_q4_0(weight, input, output, nrows, ncols) };
    crate::trace::sync_if_enabled();
    let dur = crate::trace::now_ns() - t0;
    let shape = format!("nrows={nrows} ncols={ncols}");
    crate::trace::record("laiath_esimd_dequant_matvec_q4_0", "u8,f32", "f32", &shape, t0, dur);
    rc
}

    /// ESIMD Q4_0 dense matvec, SOA layout (tuned VL=512, ROWS=4, K_SPLIT=2).
    /// Requires weights pre-split into separate scales (fp16) + nibble arrays.
    /// Measured ~77-84 % of PTL's 130 GB/s DRAM peak vs ~24-35 % for AOS.
#[cfg(feature = "sycl")]
#[inline]
#[allow(non_snake_case, clippy::too_many_arguments)]
pub unsafe fn laiath_esimd_dequant_matvec_q4_0_soa(scales: *const u8, qs: *const u8, input: *const f32, output: *mut f32, nrows: i32, ncols: i32) -> i32 {
    if !crate::trace::enabled() {
        return unsafe { raw::laiath_esimd_dequant_matvec_q4_0_soa(scales, qs, input, output, nrows, ncols) };
    }
    let t0 = crate::trace::now_ns();
    let rc = unsafe { raw::laiath_esimd_dequant_matvec_q4_0_soa(scales, qs, input, output, nrows, ncols) };
    crate::trace::sync_if_enabled();
    let dur = crate::trace::now_ns() - t0;
    let shape = format!("nrows={nrows} ncols={ncols}");
    crate::trace::record("laiath_esimd_dequant_matvec_q4_0_soa", "u8,f32", "f32", &shape, t0, dur);
    rc
}

    /// DPAS GEMM for Q4_0 SOA weights (prefill batched GEMM).
    /// M = seq_len (batch dimension); each of M rows of `input` contributes
    /// one row of `output`. Same scales/qs layout as the GEMV kernel.
    /// Requires nrows % 32 == 0 and ncols % 32 == 0.
#[cfg(feature = "sycl")]
#[inline]
#[allow(non_snake_case, clippy::too_many_arguments)]
pub unsafe fn laiath_esimd_dpas_gemm_q4_0_soa(scales: *const u8, qs: *const u8, input: *const f32, output: *mut f32, M: i32, nrows: i32, ncols: i32) -> i32 {
    if !crate::trace::enabled() {
        return unsafe { raw::laiath_esimd_dpas_gemm_q4_0_soa(scales, qs, input, output, M, nrows, ncols) };
    }
    let t0 = crate::trace::now_ns();
    let rc = unsafe { raw::laiath_esimd_dpas_gemm_q4_0_soa(scales, qs, input, output, M, nrows, ncols) };
    crate::trace::sync_if_enabled();
    let dur = crate::trace::now_ns() - t0;
    let shape = format!("M={M} nrows={nrows} ncols={ncols}");
    crate::trace::record("laiath_esimd_dpas_gemm_q4_0_soa", "u8,f32", "f32", &shape, t0, dur);
    rc
}


    /// doubleGRF (256-GRF) variant of the chunked DPAS GEMM, GGEMV-style
    /// Usage-2 layout per xe2-dpas-patterns skill. Lives in a separate DLL
    /// (laiath_kernels_lgrf.dll) built with -doubleGRF.
    ///
    /// I/O: bf16 (u16) activation input, bf16 (u16) output. Q4_0 SOA weight.
    /// DPAS compute is transposed: acc[ni*16 + mj] = C[mj, ni]; output is
    /// scatter-written so host sees the standard [M, N] row-major layout.
#[cfg(feature = "sycl")]
#[inline]
#[allow(non_snake_case, clippy::too_many_arguments)]
pub unsafe fn laiath_esimd_dpas_ggemm_q4_0_soa_chunked_lgrf(chunks: *const i32, num_chunks: i32, scales: *const u8, qs: *const u8, input_bf16: *const u16, output_bf16: *mut u16, nrows: i32, ncols: i32) -> i32 {
    if !crate::trace::enabled() {
        return unsafe { raw::laiath_esimd_dpas_ggemm_q4_0_soa_chunked_lgrf(chunks, num_chunks, scales, qs, input_bf16, output_bf16, nrows, ncols) };
    }
    let t0 = crate::trace::now_ns();
    let rc = unsafe { raw::laiath_esimd_dpas_ggemm_q4_0_soa_chunked_lgrf(chunks, num_chunks, scales, qs, input_bf16, output_bf16, nrows, ncols) };
    crate::trace::sync_if_enabled();
    let dur = crate::trace::now_ns() - t0;
    let shape = format!("num_chunks={num_chunks} nrows={nrows} ncols={ncols}");
    crate::trace::record("laiath_esimd_dpas_ggemm_q4_0_soa_chunked_lgrf", "i32,u8,u16", "u16", &shape, t0, dur);
    rc
}



    /// bf16 gather variant: src f32 → dst bf16, rows indexed by indices[M].
    /// Used by LGRF path to build the bf16 activation batch that the GGEMV
    /// kernel consumes directly.
#[cfg(feature = "sycl")]
#[inline]
#[allow(non_snake_case, clippy::too_many_arguments)]
pub unsafe fn laiath_gather_rows_f32_to_bf16(src: *const f32, indices: *const i32, dst: *mut u16, M: i32, ncols: i32) -> i32 {
    if !crate::trace::enabled() {
        return unsafe { raw::laiath_gather_rows_f32_to_bf16(src, indices, dst, M, ncols) };
    }
    let t0 = crate::trace::now_ns();
    let rc = unsafe { raw::laiath_gather_rows_f32_to_bf16(src, indices, dst, M, ncols) };
    crate::trace::sync_if_enabled();
    let dur = crate::trace::now_ns() - t0;
    let shape = format!("M={M} ncols={ncols}");
    crate::trace::record("laiath_gather_rows_f32_to_bf16", "f32,i32", "u16", &shape, t0, dur);
    rc
}

/// Q8_0 (packed AOS) scaled row gather (Gemma 4 batched speculative path). Trace shape
/// `n=<rows> m=1 gi=<items>`, `gi` from the C++ `_items` query of the same geometry.
#[cfg(feature = "sycl")]
#[inline]
#[allow(clippy::too_many_arguments)]
pub unsafe fn laiath_gather_rows_q8_0_scaled_f32(table_q8_0: *const u8, ids: *const i32, n_rows: i32, cols: i32, vocab: i32, scale: f32, dst: *mut f32, dst_ld: i32, dst_col0: i32) -> i32 {
    let call = || unsafe { raw::laiath_gather_rows_q8_0_scaled_f32(table_q8_0, ids, n_rows, cols, vocab, scale, dst, dst_ld, dst_col0) };
    if !crate::trace::enabled() {
        return call();
    }
    let gi = unsafe { raw::laiath_gather_rows_q8_0_scaled_f32_items(table_q8_0, ids, n_rows, cols, vocab, scale, dst, dst_ld, dst_col0) };
    let t0 = crate::trace::now_ns();
    let rc = call();
    crate::trace::sync_if_enabled();
    let dur = crate::trace::now_ns() - t0;
    let shape = format!("n={n_rows} m=1 gi={gi}");
    crate::trace::record("laiath_gather_rows_q8_0_scaled_f32", "u8,i32", "f32", &shape, t0, dur);
    rc
}

/// Work-item count of `laiath_gather_rows_q8_0_scaled_f32` for the same args (host query).
#[cfg(feature = "sycl")]
#[allow(clippy::too_many_arguments)]
pub unsafe fn laiath_gather_rows_q8_0_scaled_f32_items(table_q8_0: *const u8, ids: *const i32, n_rows: i32, cols: i32, vocab: i32, scale: f32, dst: *mut f32, dst_ld: i32, dst_col0: i32) -> i64 {
    unsafe { raw::laiath_gather_rows_q8_0_scaled_f32_items(table_q8_0, ids, n_rows, cols, vocab, scale, dst, dst_ld, dst_col0) }
}

/// SOA (`split_q8_to_soa`) form of `laiath_gather_rows_q8_0_scaled_f32`. Trace shape `n=<rows> m=1 gi=<items>`.
#[cfg(feature = "sycl")]
#[inline]
#[allow(clippy::too_many_arguments)]
pub unsafe fn laiath_gather_rows_q8_0_soa_scaled_f32(scales_f16: *const u8, qs_i8: *const u8, ids: *const i32, n_rows: i32, cols: i32, vocab: i32, scale: f32, dst: *mut f32, dst_ld: i32, dst_col0: i32) -> i32 {
    let call = || unsafe { raw::laiath_gather_rows_q8_0_soa_scaled_f32(scales_f16, qs_i8, ids, n_rows, cols, vocab, scale, dst, dst_ld, dst_col0) };
    if !crate::trace::enabled() {
        return call();
    }
    let gi = unsafe { raw::laiath_gather_rows_q8_0_soa_scaled_f32_items(scales_f16, qs_i8, ids, n_rows, cols, vocab, scale, dst, dst_ld, dst_col0) };
    let t0 = crate::trace::now_ns();
    let rc = call();
    crate::trace::sync_if_enabled();
    let dur = crate::trace::now_ns() - t0;
    let shape = format!("n={n_rows} m=1 gi={gi}");
    crate::trace::record("laiath_gather_rows_q8_0_soa_scaled_f32", "u8,i32", "f32", &shape, t0, dur);
    rc
}

/// Work-item count of `laiath_gather_rows_q8_0_soa_scaled_f32` for the same args (host query).
#[cfg(feature = "sycl")]
#[allow(clippy::too_many_arguments)]
pub unsafe fn laiath_gather_rows_q8_0_soa_scaled_f32_items(scales_f16: *const u8, qs_i8: *const u8, ids: *const i32, n_rows: i32, cols: i32, vocab: i32, scale: f32, dst: *mut f32, dst_ld: i32, dst_col0: i32) -> i64 {
    unsafe { raw::laiath_gather_rows_q8_0_soa_scaled_f32_items(scales_f16, qs_i8, ids, n_rows, cols, vocab, scale, dst, dst_ld, dst_col0) }
}

/// Strided f32 row gather (identity when `idx_or_null` is null). Trace shape `n=<rows> m=1 gi=<items>`.
#[cfg(feature = "sycl")]
#[inline]
#[allow(clippy::too_many_arguments)]
pub unsafe fn laiath_gather_rows_f32_strided(src: *const f32, src_ld: i32, idx_or_null: *const i32, n_rows: i32, cols: i32, dst: *mut f32, dst_ld: i32, dst_col0: i32) -> i32 {
    let call = || unsafe { raw::laiath_gather_rows_f32_strided(src, src_ld, idx_or_null, n_rows, cols, dst, dst_ld, dst_col0) };
    if !crate::trace::enabled() {
        return call();
    }
    let gi = unsafe { raw::laiath_gather_rows_f32_strided_items(src, src_ld, idx_or_null, n_rows, cols, dst, dst_ld, dst_col0) };
    let t0 = crate::trace::now_ns();
    let rc = call();
    crate::trace::sync_if_enabled();
    let dur = crate::trace::now_ns() - t0;
    let shape = format!("n={n_rows} m=1 gi={gi}");
    crate::trace::record("laiath_gather_rows_f32_strided", "f32,i32", "f32", &shape, t0, dur);
    rc
}

/// Work-item count of `laiath_gather_rows_f32_strided` for the same args (host query).
#[cfg(feature = "sycl")]
#[allow(clippy::too_many_arguments)]
pub unsafe fn laiath_gather_rows_f32_strided_items(src: *const f32, src_ld: i32, idx_or_null: *const i32, n_rows: i32, cols: i32, dst: *mut f32, dst_ld: i32, dst_col0: i32) -> i64 {
    unsafe { raw::laiath_gather_rows_f32_strided_items(src, src_ld, idx_or_null, n_rows, cols, dst, dst_ld, dst_col0) }
}

    /// bf16 → bf16 row gather (RAW u16 copy, bit-identical), rows indexed by
    /// a DEVICE-resident `indices[M]`. Used by DSpark's sequential markov
    /// chain to select step k's `markov_w1` row from step (k-1)'s on-device
    /// argmax without a host round-trip.
#[cfg(feature = "sycl")]
#[inline]
#[allow(non_snake_case, clippy::too_many_arguments)]
pub unsafe fn laiath_gather_rows_bf16(src: *const u16, indices: *const i32, dst: *mut u16, M: i32, ncols: i32) -> i32 {
    if !crate::trace::enabled() {
        return unsafe { raw::laiath_gather_rows_bf16(src, indices, dst, M, ncols) };
    }
    let t0 = crate::trace::now_ns();
    let rc = unsafe { raw::laiath_gather_rows_bf16(src, indices, dst, M, ncols) };
    crate::trace::sync_if_enabled();
    let dur = crate::trace::now_ns() - t0;
    let shape = format!("M={M} ncols={ncols}");
    crate::trace::record("laiath_gather_rows_bf16", "u16,i32", "u16", &shape, t0, dur);
    rc
}

    /// bf16 → bf16 indexed row scatter (RAW u16 copy, bit-identical):
    /// `dst[indices[m]] = src[m]` for m < M, DEVICE-resident `indices[M]`.
    /// Rows with an index outside `[0, dst_rows)` are skipped. Indices must be
    /// distinct. Inverse of `laiath_gather_rows_bf16` (DSpark radix publish, KD-DR1).
#[cfg(feature = "sycl")]
#[inline]
#[allow(non_snake_case, clippy::too_many_arguments)]
pub unsafe fn laiath_scatter_rows_bf16(src: *const u16, indices: *const i32, dst: *mut u16, M: i32, ncols: i32, dst_rows: i32) -> i32 {
    if !crate::trace::enabled() {
        return unsafe { raw::laiath_scatter_rows_bf16(src, indices, dst, M, ncols, dst_rows) };
    }
    let t0 = crate::trace::now_ns();
    let rc = unsafe { raw::laiath_scatter_rows_bf16(src, indices, dst, M, ncols, dst_rows) };
    crate::trace::sync_if_enabled();
    let dur = crate::trace::now_ns() - t0;
    let shape = format!("M={M} ncols={ncols} dst_rows={dst_rows}");
    crate::trace::record("laiath_scatter_rows_bf16", "u16,i32", "u16", &shape, t0, dur);
    rc
}

    /// bf16 weighted scatter-add: src bf16, dst f32 (converts bf16→f32 + add).
#[cfg(feature = "sycl")]
#[inline]
#[allow(non_snake_case, clippy::too_many_arguments)]
pub unsafe fn laiath_scatter_add_rows_weighted_bf16_to_f32(src: *const u16, target_idx: *const i32, weight: *const f32, dst: *mut f32, M: i32, ncols: i32) -> i32 {
    if !crate::trace::enabled() {
        return unsafe { raw::laiath_scatter_add_rows_weighted_bf16_to_f32(src, target_idx, weight, dst, M, ncols) };
    }
    let t0 = crate::trace::now_ns();
    let rc = unsafe { raw::laiath_scatter_add_rows_weighted_bf16_to_f32(src, target_idx, weight, dst, M, ncols) };
    crate::trace::sync_if_enabled();
    let dur = crate::trace::now_ns() - t0;
    let shape = format!("M={M} ncols={ncols}");
    crate::trace::record("laiath_scatter_add_rows_weighted_bf16_to_f32", "u16,i32,f32", "f32", &shape, t0, dur);
    rc
}

    /// Atomicless grouped scatter-add (Round 77). Caller must pre-zero `dst`.
#[cfg(feature = "sycl")]
#[inline]
#[allow(non_snake_case, clippy::too_many_arguments)]
pub unsafe fn laiath_scatter_add_rows_weighted_bf16_to_f32_grouped(src: *const u16, inv_perm: *const i32, inv_weight: *const f32, dst: *mut f32, seq_len: i32, ncols: i32, n_used: i32) -> i32 {
    if !crate::trace::enabled() {
        return unsafe { raw::laiath_scatter_add_rows_weighted_bf16_to_f32_grouped(src, inv_perm, inv_weight, dst, seq_len, ncols, n_used) };
    }
    let t0 = crate::trace::now_ns();
    let rc = unsafe { raw::laiath_scatter_add_rows_weighted_bf16_to_f32_grouped(src, inv_perm, inv_weight, dst, seq_len, ncols, n_used) };
    crate::trace::sync_if_enabled();
    let dur = crate::trace::now_ns() - t0;
    let shape = format!("seq_len={seq_len} ncols={ncols} n_used={n_used}");
    crate::trace::record("laiath_scatter_add_rows_weighted_bf16_to_f32_grouped", "u16,i32,f32", "f32", &shape, t0, dur);
    rc
}

    /// Device-side dequant-gather: read ONE Q4_0 row from a [vocab, hidden]
    /// weight table, indexed by a DEVICE-resident i32 token index, and write
    /// the dequantized f32 row to `dst`. Used by MTP draft loop to skip the
    /// D→H argmax wait (~3 ms) + the CPU-side `embed_lookup` + H→D upload.
#[cfg(feature = "sycl")]
#[inline]
#[allow(non_snake_case, clippy::too_many_arguments)]
pub unsafe fn laiath_dequant_gather_row_q4_0(weight_base: *const u8, token_idx_device: *const i32, dst: *mut f32, hidden_size: i32) -> i32 {
    if !crate::trace::enabled() {
        return unsafe { raw::laiath_dequant_gather_row_q4_0(weight_base, token_idx_device, dst, hidden_size) };
    }
    let t0 = crate::trace::now_ns();
    let rc = unsafe { raw::laiath_dequant_gather_row_q4_0(weight_base, token_idx_device, dst, hidden_size) };
    crate::trace::sync_if_enabled();
    let dur = crate::trace::now_ns() - t0;
    let shape = format!("hidden_size={hidden_size}");
    crate::trace::record("laiath_dequant_gather_row_q4_0", "u8,i32", "f32", &shape, t0, dur);
    rc
}

    /// Q8_0 variant of `laiath_dequant_gather_row_q4_0`.
#[cfg(feature = "sycl")]
#[inline]
#[allow(non_snake_case, clippy::too_many_arguments)]
pub unsafe fn laiath_dequant_gather_row_q8_0(weight_base: *const u8, token_idx_device: *const i32, dst: *mut f32, hidden_size: i32) -> i32 {
    if !crate::trace::enabled() {
        return unsafe { raw::laiath_dequant_gather_row_q8_0(weight_base, token_idx_device, dst, hidden_size) };
    }
    let t0 = crate::trace::now_ns();
    let rc = unsafe { raw::laiath_dequant_gather_row_q8_0(weight_base, token_idx_device, dst, hidden_size) };
    crate::trace::sync_if_enabled();
    let dur = crate::trace::now_ns() - t0;
    let shape = format!("hidden_size={hidden_size}");
    crate::trace::record("laiath_dequant_gather_row_q8_0", "u8,i32", "f32", &shape, t0, dur);
    rc
}

    /// Q4_K variant of `laiath_dequant_gather_row_q4_0` — Phase-2 step 2.5
    /// (task 04-28-q4km-fast-decode-mtp). Used by MTP draft when token_embd
    /// is Q4_K (Qwen3.6 Q4_K_M per phase1-gguf-facts.md).
#[cfg(feature = "sycl")]
#[inline]
#[allow(non_snake_case, clippy::too_many_arguments)]
pub unsafe fn laiath_dequant_gather_row_q4_k(weight_base: *const u8, token_idx_device: *const i32, dst: *mut f32, hidden_size: i32) -> i32 {
    if !crate::trace::enabled() {
        return unsafe { raw::laiath_dequant_gather_row_q4_k(weight_base, token_idx_device, dst, hidden_size) };
    }
    let t0 = crate::trace::now_ns();
    let rc = unsafe { raw::laiath_dequant_gather_row_q4_k(weight_base, token_idx_device, dst, hidden_size) };
    crate::trace::sync_if_enabled();
    let dur = crate::trace::now_ns() - t0;
    let shape = format!("hidden_size={hidden_size}");
    crate::trace::record("laiath_dequant_gather_row_q4_k", "u8,i32", "f32", &shape, t0, dur);
    rc
}

    /// KG1 (task 12-11-qwen38-flash-iq2-mtp, plan.md 34.4 C-GATHER): device IQ4_XS (dtype 23) row gather.
    ///
    /// Row r of `dst` (`[n_rows, hidden_size]` f32, contiguous, e.g. a site's `block_out`) is the dequant
    /// of `token_embd` row `ids_device[r]`, bitwise equal to `laiath_model::dequant_ref::dequant_row(23)`
    /// (and so to the host `embed_lookup`). Queue-ordered on the global queue; ids stay on the device.
    /// `ids < vocab` is the caller's guarantee; a row whose id is outside `[0, vocab)` is written as NaN
    /// and reads no weight byte. `hidden_size % 256 == 0`. rc 0 ok, -4 bad args (nothing queued).
#[cfg(feature = "sycl")]
#[inline]
#[allow(non_snake_case, clippy::too_many_arguments)]
pub unsafe fn laiath_dequant_gather_rows_iq4_xs(weight_base: *const u8, ids_device: *const i32, n_rows: i32, dst: *mut f32, hidden_size: i32, vocab: i32) -> i32 {
    if !crate::trace::enabled() {
        return unsafe { raw::laiath_dequant_gather_rows_iq4_xs(weight_base, ids_device, n_rows, dst, hidden_size, vocab) };
    }
    let t0 = crate::trace::now_ns();
    let rc = unsafe { raw::laiath_dequant_gather_rows_iq4_xs(weight_base, ids_device, n_rows, dst, hidden_size, vocab) };
    crate::trace::sync_if_enabled();
    let dur = crate::trace::now_ns() - t0;
    let shape = format!("n_rows={n_rows} hidden_size={hidden_size}");
    crate::trace::record("laiath_dequant_gather_rows_iq4_xs", "u8,i32", "f32", &shape, t0, dur);
    rc
}

/// Q5_K variant of `laiath_dequant_gather_row_q4_k` (task 12-11 DFlash2 K5:
/// mask-token row of the Q5_K target `token_embd`). Bit-exact vs
/// `laiath_model::reference::dequant::dequantize_q5_k` cast to f32. Returns 1
/// when `hidden_size` is not a positive multiple of 256.
#[cfg(feature = "sycl")]
#[inline]
#[allow(non_snake_case, clippy::too_many_arguments)]
pub unsafe fn laiath_dequant_gather_row_q5_k(weight_base: *const u8, token_idx_device: *const i32, dst: *mut f32, hidden_size: i32) -> i32 {
    if !crate::trace::enabled() {
        return unsafe { raw::laiath_dequant_gather_row_q5_k(weight_base, token_idx_device, dst, hidden_size) };
    }
    let t0 = crate::trace::now_ns();
    let rc = unsafe { raw::laiath_dequant_gather_row_q5_k(weight_base, token_idx_device, dst, hidden_size) };
    crate::trace::sync_if_enabled();
    let dur = crate::trace::now_ns() - t0;
    let shape = format!("hidden_size={hidden_size}");
    crate::trace::record("laiath_dequant_gather_row_q5_k", "u8,i32", "f32", &shape, t0, dur);
    rc
}

    /// Step-3 bf16 I/O variant of Q4_0 SOA GEMV. Input/output are packed bf16
    /// (u16). Internal accumulation stays f32.
#[cfg(feature = "sycl")]
#[inline]
#[allow(non_snake_case, clippy::too_many_arguments)]
pub unsafe fn laiath_esimd_dequant_matvec_q4_0_soa_bf16(scales: *const u8, qs: *const u8, input: *const u16, output: *mut u16, nrows: i32, ncols: i32) -> i32 {
    if !crate::trace::enabled() {
        return unsafe { raw::laiath_esimd_dequant_matvec_q4_0_soa_bf16(scales, qs, input, output, nrows, ncols) };
    }
    let t0 = crate::trace::now_ns();
    let rc = unsafe { raw::laiath_esimd_dequant_matvec_q4_0_soa_bf16(scales, qs, input, output, nrows, ncols) };
    crate::trace::sync_if_enabled();
    let dur = crate::trace::now_ns() - t0;
    let shape = format!("nrows={nrows} ncols={ncols}");
    crate::trace::record("laiath_esimd_dequant_matvec_q4_0_soa_bf16", "u8,u16", "u16", &shape, t0, dur);
    rc
}

    /// Step-3 bf16-input, f32-output variant. Used by GDN/FA projections
    /// where input (normed hidden) is bf16 but output feeds f32 internal ops.
#[cfg(feature = "sycl")]
#[inline]
#[allow(non_snake_case, clippy::too_many_arguments)]
pub unsafe fn laiath_esimd_dequant_matvec_q4_0_soa_bf16in(scales: *const u8, qs: *const u8, input: *const u16, output: *mut f32, nrows: i32, ncols: i32) -> i32 {
    if !crate::trace::enabled() {
        return unsafe { raw::laiath_esimd_dequant_matvec_q4_0_soa_bf16in(scales, qs, input, output, nrows, ncols) };
    }
    let t0 = crate::trace::now_ns();
    let rc = unsafe { raw::laiath_esimd_dequant_matvec_q4_0_soa_bf16in(scales, qs, input, output, nrows, ncols) };
    crate::trace::sync_if_enabled();
    let dur = crate::trace::now_ns() - t0;
    let shape = format!("nrows={nrows} ncols={ncols}");
    crate::trace::record("laiath_esimd_dequant_matvec_q4_0_soa_bf16in", "u8,u16", "f32", &shape, t0, dur);
    rc
}

    /// Multi-M Q4_0 SOA bf16-in variant. For m in 1..=15 processes M
    /// activation rows against the SAME weight row in one kernel launch —
    /// weight read once, activations fan out. Per-(row, m) dot product is
    /// bit-identical to the seq=1 kernel (same reduction order, 8-partial
    /// rotation). Layouts:
    ///   input:  [m, ncols] bf16 row-major
    ///   output: [m, nrows] f32  row-major
#[cfg(feature = "sycl")]
#[inline]
#[allow(non_snake_case, clippy::too_many_arguments)]
pub unsafe fn laiath_esimd_dequant_matvec_q4_0_soa_bf16in_m(scales: *const u8, qs: *const u8, input: *const u16, output: *mut f32, nrows: i32, ncols: i32, m: i32) -> i32 {
    if !crate::trace::enabled() {
        return unsafe { raw::laiath_esimd_dequant_matvec_q4_0_soa_bf16in_m(scales, qs, input, output, nrows, ncols, m) };
    }
    let t0 = crate::trace::now_ns();
    let rc = unsafe { raw::laiath_esimd_dequant_matvec_q4_0_soa_bf16in_m(scales, qs, input, output, nrows, ncols, m) };
    crate::trace::sync_if_enabled();
    let dur = crate::trace::now_ns() - t0;
    let shape = format!("nrows={nrows} ncols={ncols} m={m}");
    crate::trace::record("laiath_esimd_dequant_matvec_q4_0_soa_bf16in_m", "u8,u16", "f32", &shape, t0, dur);
    rc
}

    /// 2026-06-02 — N-sessions ptr-array variant of `_bf16in_m`. Each
    /// of the n rows reads its activation from an independent device
    /// pointer (`input_ptrs[i]`) and writes its output to an
    /// independent pointer (`output_ptrs[i]`). Same shared-weight
    /// amortization as `_m`; lets the batched MTP draft path avoid
    /// stack/unstack copies between non-contiguous per-session
    /// scratches. Caller guarantees n in 1..=15 and ncols >= 256 / 256-aligned.
#[cfg(feature = "sycl")]
#[inline]
#[allow(non_snake_case, clippy::too_many_arguments)]
pub unsafe fn laiath_esimd_dequant_matvec_q4_0_soa_bf16in_n_sessions(
    scales: *const u8, qs: *const u8,
    input_ptrs: *const *const u16, output_ptrs: *const *mut f32,
    nrows: i32, ncols: i32, n: i32,
) -> i32 {
    if !crate::trace::enabled() {
        return unsafe { raw::laiath_esimd_dequant_matvec_q4_0_soa_bf16in_n_sessions(scales, qs, input_ptrs, output_ptrs, nrows, ncols, n) };
    }
    let t0 = crate::trace::now_ns();
    let rc = unsafe { raw::laiath_esimd_dequant_matvec_q4_0_soa_bf16in_n_sessions(scales, qs, input_ptrs, output_ptrs, nrows, ncols, n) };
    crate::trace::sync_if_enabled();
    let dur = crate::trace::now_ns() - t0;
    let shape = format!("nrows={nrows} ncols={ncols} n={n}");
    crate::trace::record("laiath_esimd_dequant_matvec_q4_0_soa_bf16in_n_sessions", "u8,u16", "f32", &shape, t0, dur);
    rc
}

    /// Multi-M Q4_0 SOA bf16-in → bf16-out variant. Same semantics as
    /// `_bf16in_m` but writes bf16 output.
#[cfg(feature = "sycl")]
#[inline]
#[allow(non_snake_case, clippy::too_many_arguments)]
pub unsafe fn laiath_esimd_dequant_matvec_q4_0_soa_bf16_m(scales: *const u8, qs: *const u8, input: *const u16, output: *mut u16, nrows: i32, ncols: i32, m: i32) -> i32 {
    if !crate::trace::enabled() {
        return unsafe { raw::laiath_esimd_dequant_matvec_q4_0_soa_bf16_m(scales, qs, input, output, nrows, ncols, m) };
    }
    let t0 = crate::trace::now_ns();
    let rc = unsafe { raw::laiath_esimd_dequant_matvec_q4_0_soa_bf16_m(scales, qs, input, output, nrows, ncols, m) };
    crate::trace::sync_if_enabled();
    let dur = crate::trace::now_ns() - t0;
    let shape = format!("nrows={nrows} ncols={ncols} m={m}");
    crate::trace::record("laiath_esimd_dequant_matvec_q4_0_soa_bf16_m", "u8,u16", "u16", &shape, t0, dur);
    rc
}



#[cfg(feature = "sycl")]
#[inline]
#[allow(non_snake_case, clippy::too_many_arguments)]
pub unsafe fn laiath_dequant_matvec_q4_k(weight: *const u8, input: *const f32, output: *mut f32, nrows: i32, ncols: i32) -> i32 {
    if !crate::trace::enabled() {
        return unsafe { raw::laiath_dequant_matvec_q4_k(weight, input, output, nrows, ncols) };
    }
    let t0 = crate::trace::now_ns();
    let rc = unsafe { raw::laiath_dequant_matvec_q4_k(weight, input, output, nrows, ncols) };
    crate::trace::sync_if_enabled();
    let dur = crate::trace::now_ns() - t0;
    let shape = format!("nrows={nrows} ncols={ncols}");
    crate::trace::record("laiath_dequant_matvec_q4_k", "u8,f32", "f32", &shape, t0, dur);
    rc
}

#[cfg(feature = "sycl")]
#[inline]
#[allow(non_snake_case, clippy::too_many_arguments)]
pub unsafe fn laiath_dequant_matvec_q5_k(weight: *const u8, input: *const f32, output: *mut f32, nrows: i32, ncols: i32) -> i32 {
    if !crate::trace::enabled() {
        return unsafe { raw::laiath_dequant_matvec_q5_k(weight, input, output, nrows, ncols) };
    }
    let t0 = crate::trace::now_ns();
    let rc = unsafe { raw::laiath_dequant_matvec_q5_k(weight, input, output, nrows, ncols) };
    crate::trace::sync_if_enabled();
    let dur = crate::trace::now_ns() - t0;
    let shape = format!("nrows={nrows} ncols={ncols}");
    crate::trace::record("laiath_dequant_matvec_q5_k", "u8,f32", "f32", &shape, t0, dur);
    rc
}

    /// ESIMD Q5_K dense matvec (fast path, avoids async-lifetime page fault).
#[cfg(feature = "sycl")]
#[inline]
#[allow(non_snake_case, clippy::too_many_arguments)]
pub unsafe fn laiath_esimd_dequant_matvec_q5_k(weight: *const u8, input: *const f32, output: *mut f32, nrows: i32, ncols: i32) -> i32 {
    if !crate::trace::enabled() {
        return unsafe { raw::laiath_esimd_dequant_matvec_q5_k(weight, input, output, nrows, ncols) };
    }
    let t0 = crate::trace::now_ns();
    let rc = unsafe { raw::laiath_esimd_dequant_matvec_q5_k(weight, input, output, nrows, ncols) };
    crate::trace::sync_if_enabled();
    let dur = crate::trace::now_ns() - t0;
    let shape = format!("nrows={nrows} ncols={ncols}");
    crate::trace::record("laiath_esimd_dequant_matvec_q5_k", "u8,f32", "f32", &shape, t0, dur);
    rc
}

#[cfg(feature = "sycl")]
#[inline]
#[allow(non_snake_case, clippy::too_many_arguments)]
pub unsafe fn laiath_dequant_matvec_q6_k(weight: *const u8, input: *const f32, output: *mut f32, nrows: i32, ncols: i32) -> i32 {
    if !crate::trace::enabled() {
        return unsafe { raw::laiath_dequant_matvec_q6_k(weight, input, output, nrows, ncols) };
    }
    let t0 = crate::trace::now_ns();
    let rc = unsafe { raw::laiath_dequant_matvec_q6_k(weight, input, output, nrows, ncols) };
    crate::trace::sync_if_enabled();
    let dur = crate::trace::now_ns() - t0;
    let shape = format!("nrows={nrows} ncols={ncols}");
    crate::trace::record("laiath_dequant_matvec_q6_k", "u8,f32", "f32", &shape, t0, dur);
    rc
}

    /// Q6_K batched matvec for MoE down-proj (Qwen3.6).
#[cfg(feature = "sycl")]
#[inline]
#[allow(non_snake_case, clippy::too_many_arguments)]
pub unsafe fn laiath_dequant_matvec_q6_k_batched(weight_base: *const u8, expert_indices: *const i32, expert_stride: i64, input_base: *const f32, output: *mut f32, rows_per_batch: i32, ncols: i32, n_batch: i32) -> i32 {
    if !crate::trace::enabled() {
        return unsafe { raw::laiath_dequant_matvec_q6_k_batched(weight_base, expert_indices, expert_stride, input_base, output, rows_per_batch, ncols, n_batch) };
    }
    let t0 = crate::trace::now_ns();
    let rc = unsafe { raw::laiath_dequant_matvec_q6_k_batched(weight_base, expert_indices, expert_stride, input_base, output, rows_per_batch, ncols, n_batch) };
    crate::trace::sync_if_enabled();
    let dur = crate::trace::now_ns() - t0;
    let shape = format!("expert_stride={expert_stride} rows_per_batch={rows_per_batch} ncols={ncols} n_batch={n_batch}");
    crate::trace::record("laiath_dequant_matvec_q6_k_batched", "u8,i32,f32", "f32", &shape, t0, dur);
    rc
}

    /// ESIMD Q6_K dequant-matvec (higher bandwidth, block_load + SIMD dequant).
#[cfg(feature = "sycl")]
#[inline]
#[allow(non_snake_case, clippy::too_many_arguments)]
pub unsafe fn laiath_esimd_dequant_matvec_q6_k(weight: *const u8, input: *const f32, output: *mut f32, nrows: i32, ncols: i32) -> i32 {
    if !crate::trace::enabled() {
        return unsafe { raw::laiath_esimd_dequant_matvec_q6_k(weight, input, output, nrows, ncols) };
    }
    let t0 = crate::trace::now_ns();
    let rc = unsafe { raw::laiath_esimd_dequant_matvec_q6_k(weight, input, output, nrows, ncols) };
    crate::trace::sync_if_enabled();
    let dur = crate::trace::now_ns() - t0;
    let shape = format!("nrows={nrows} ncols={ncols}");
    crate::trace::record("laiath_esimd_dequant_matvec_q6_k", "u8,f32", "f32", &shape, t0, dur);
    rc
}


    /// ESIMD Q8_0 dequant-matvec (block_load + SIMD dequant).
#[cfg(feature = "sycl")]
#[inline]
#[allow(non_snake_case, clippy::too_many_arguments)]
pub unsafe fn laiath_esimd_dequant_matvec_q8_0(weight: *const u8, input: *const f32, output: *mut f32, nrows: i32, ncols: i32) -> i32 {
    if !crate::trace::enabled() {
        return unsafe { raw::laiath_esimd_dequant_matvec_q8_0(weight, input, output, nrows, ncols) };
    }
    let t0 = crate::trace::now_ns();
    let rc = unsafe { raw::laiath_esimd_dequant_matvec_q8_0(weight, input, output, nrows, ncols) };
    crate::trace::sync_if_enabled();
    let dur = crate::trace::now_ns() - t0;
    let shape = format!("nrows={nrows} ncols={ncols}");
    crate::trace::record("laiath_esimd_dequant_matvec_q8_0", "u8,f32", "f32", &shape, t0, dur);
    rc
}

    /// ESIMD Q8_0 SOA dequant-matvec (aligned block_load, SOA layout).
    /// scales: fp16[], contiguous [nrows * blocks_per_row] scales.
    /// values: int8[], contiguous [nrows * blocks_per_row * 32] quantized values.
#[cfg(feature = "sycl")]
#[inline]
#[allow(non_snake_case, clippy::too_many_arguments)]
pub unsafe fn laiath_esimd_dequant_matvec_q8_0_soa(scales: *const u8, values: *const u8, input: *const f32, output: *mut f32, nrows: i32, ncols: i32) -> i32 {
    if !crate::trace::enabled() {
        return unsafe { raw::laiath_esimd_dequant_matvec_q8_0_soa(scales, values, input, output, nrows, ncols) };
    }
    let t0 = crate::trace::now_ns();
    let rc = unsafe { raw::laiath_esimd_dequant_matvec_q8_0_soa(scales, values, input, output, nrows, ncols) };
    crate::trace::sync_if_enabled();
    let dur = crate::trace::now_ns() - t0;
    let shape = format!("nrows={nrows} ncols={ncols}");
    crate::trace::record("laiath_esimd_dequant_matvec_q8_0_soa", "u8,f32", "f32", &shape, t0, dur);
    rc
}



    /// ESIMD Q4_K SOA fused gate+up+SwiGLU -- two independent SOA sets.
    ///
    /// gate_* arrays are the SOA for the gate projection weight matrix.
    /// up_*   arrays are the SOA for the up projection weight matrix.
    /// Computes: output[i] = silu(gate_dot(i)) * up_dot(i)
#[cfg(feature = "sycl")]
#[inline]
#[allow(non_snake_case, clippy::too_many_arguments)]
pub unsafe fn laiath_esimd_moe_gate_up_swiglu_q4k_soa_fused(gate_d: *const u8, gate_dmin: *const u8, gate_scales: *const u8, gate_qs: *const u8, up_d: *const u8, up_dmin: *const u8, up_scales: *const u8, up_qs: *const u8, expert_indices: *const i32, input: *const f32, output: *mut f32, rows_per_batch: i32, ncols: i32, n_batch: i32) -> i32 {
    if !crate::trace::enabled() {
        return unsafe { raw::laiath_esimd_moe_gate_up_swiglu_q4k_soa_fused(gate_d, gate_dmin, gate_scales, gate_qs, up_d, up_dmin, up_scales, up_qs, expert_indices, input, output, rows_per_batch, ncols, n_batch) };
    }
    let t0 = crate::trace::now_ns();
    let rc = unsafe { raw::laiath_esimd_moe_gate_up_swiglu_q4k_soa_fused(gate_d, gate_dmin, gate_scales, gate_qs, up_d, up_dmin, up_scales, up_qs, expert_indices, input, output, rows_per_batch, ncols, n_batch) };
    crate::trace::sync_if_enabled();
    let dur = crate::trace::now_ns() - t0;
    let shape = format!("rows_per_batch={rows_per_batch} ncols={ncols} n_batch={n_batch}");
    crate::trace::record("laiath_esimd_moe_gate_up_swiglu_q4k_soa_fused", "u8,i32,f32", "f32", &shape, t0, dur);
    rc
}

/// Scattered variant: per-expert pointer arrays instead of contiguous+indices.
/// Each plane type receives n_batch pointers, one per selected expert.
#[cfg(feature = "sycl")]
#[inline]
#[allow(non_snake_case, clippy::too_many_arguments)]
pub unsafe fn laiath_esimd_moe_gate_up_swiglu_q4k_soa_fused_scattered(
    gate_d_ptrs: *const *const u8, gate_dmin_ptrs: *const *const u8,
    gate_scales_ptrs: *const *const u8, gate_qs_ptrs: *const *const u8,
    up_d_ptrs: *const *const u8, up_dmin_ptrs: *const *const u8,
    up_scales_ptrs: *const *const u8, up_qs_ptrs: *const *const u8,
    input: *const f32, output: *mut f32,
    rows_per_batch: i32, ncols: i32, n_batch: i32,
) -> i32 {
    if !crate::trace::enabled() {
        return unsafe { raw::laiath_esimd_moe_gate_up_swiglu_q4k_soa_fused_scattered(
            gate_d_ptrs, gate_dmin_ptrs, gate_scales_ptrs, gate_qs_ptrs,
            up_d_ptrs, up_dmin_ptrs, up_scales_ptrs, up_qs_ptrs,
            input, output, rows_per_batch, ncols, n_batch) };
    }
    let t0 = crate::trace::now_ns();
    let rc = unsafe { raw::laiath_esimd_moe_gate_up_swiglu_q4k_soa_fused_scattered(
        gate_d_ptrs, gate_dmin_ptrs, gate_scales_ptrs, gate_qs_ptrs,
        up_d_ptrs, up_dmin_ptrs, up_scales_ptrs, up_qs_ptrs,
        input, output, rows_per_batch, ncols, n_batch) };
    crate::trace::sync_if_enabled();
    let dur = crate::trace::now_ns() - t0;
    let shape = format!("rows_per_batch={rows_per_batch} ncols={ncols} n_batch={n_batch}");
    crate::trace::record("laiath_esimd_moe_gate_up_swiglu_q4k_soa_fused_scattered", "u8,f32", "f32", &shape, t0, dur);
    rc
}



/// Gemma 4 fused gate+up + GeGLU MoE kernel — see raw decl above.
/// Single Q4_K SOA stream contains both gate ([0, rows_half)) and up
/// ([rows_half, 2*rows_half)) per expert. Activation:
///   `output = gate * gelu_tanh(up)` (matches vLLM `gelu_pytorch_tanh`).
#[cfg(feature = "sycl")]
#[inline]
#[allow(non_snake_case, clippy::too_many_arguments)]
pub unsafe fn laiath_esimd_moe_gate_up_geglu_q4k_fused_soa_bf16in(
    fused_d: *const u8, fused_dmin: *const u8,
    fused_scales: *const u8, fused_qs: *const u8,
    expert_indices: *const i32,
    input: *const u16, output: *mut f32,
    rows_half: i32, ncols: i32, n_batch: i32,
) -> i32 {
    if !crate::trace::enabled() {
        return unsafe {
            raw::laiath_esimd_moe_gate_up_geglu_q4k_fused_soa_bf16in(
                fused_d, fused_dmin, fused_scales, fused_qs,
                expert_indices, input, output, rows_half, ncols, n_batch,
            )
        };
    }
    let t0 = crate::trace::now_ns();
    let rc = unsafe {
        raw::laiath_esimd_moe_gate_up_geglu_q4k_fused_soa_bf16in(
            fused_d, fused_dmin, fused_scales, fused_qs,
            expert_indices, input, output, rows_half, ncols, n_batch,
        )
    };
    crate::trace::sync_if_enabled();
    let dur = crate::trace::now_ns() - t0;
    let shape = format!("rows_half={rows_half} ncols={ncols} n_batch={n_batch}");
    crate::trace::record("laiath_esimd_moe_gate_up_geglu_q4k_fused_soa_bf16in", "u8,i32,u16", "f32", &shape, t0, dur);
    rc
}

/// ROWS=4-tiled variant of the Gemma 4 fused gate+up+GeGLU kernel — see raw
/// decl above. Same signature/semantics as
/// `laiath_esimd_moe_gate_up_geglu_q4k_fused_soa_bf16in`.
#[cfg(feature = "sycl")]
#[inline]
#[allow(non_snake_case, clippy::too_many_arguments)]
pub unsafe fn laiath_esimd_moe_gate_up_geglu_q4k_fused_soa_bf16in_rows4(
    fused_d: *const u8, fused_dmin: *const u8,
    fused_scales: *const u8, fused_qs: *const u8,
    expert_indices: *const i32,
    input: *const u16, output: *mut f32,
    rows_half: i32, ncols: i32, n_batch: i32,
) -> i32 {
    if !crate::trace::enabled() {
        return unsafe {
            raw::laiath_esimd_moe_gate_up_geglu_q4k_fused_soa_bf16in_rows4(
                fused_d, fused_dmin, fused_scales, fused_qs,
                expert_indices, input, output, rows_half, ncols, n_batch,
            )
        };
    }
    let t0 = crate::trace::now_ns();
    let rc = unsafe {
        raw::laiath_esimd_moe_gate_up_geglu_q4k_fused_soa_bf16in_rows4(
            fused_d, fused_dmin, fused_scales, fused_qs,
            expert_indices, input, output, rows_half, ncols, n_batch,
        )
    };
    crate::trace::sync_if_enabled();
    let dur = crate::trace::now_ns() - t0;
    let shape = format!("rows_half={rows_half} ncols={ncols} n_batch={n_batch}");
    crate::trace::record("laiath_esimd_moe_gate_up_geglu_q4k_fused_soa_bf16in_rows4", "u8,i32,u16", "f32", &shape, t0, dur);
    rc
}

    /// K_SPLIT=2 variant of Q4_K SOA fused gate+up+SwiGLU (bf16 input).
    /// Two threads collaborate per output row via SLM reduction.
#[cfg(feature = "sycl")]
#[inline]
#[allow(non_snake_case, clippy::too_many_arguments)]
pub unsafe fn laiath_esimd_moe_gate_up_swiglu_q4k_soa_fused_bf16in_ksplit(gate_d: *const u8, gate_dmin: *const u8, gate_scales: *const u8, gate_qs: *const u8, up_d: *const u8, up_dmin: *const u8, up_scales: *const u8, up_qs: *const u8, expert_indices: *const i32, input: *const u16, output: *mut f32, rows_per_batch: i32, ncols: i32, n_batch: i32) -> i32 {
    if !crate::trace::enabled() {
        return unsafe { raw::laiath_esimd_moe_gate_up_swiglu_q4k_soa_fused_bf16in_ksplit(gate_d, gate_dmin, gate_scales, gate_qs, up_d, up_dmin, up_scales, up_qs, expert_indices, input, output, rows_per_batch, ncols, n_batch) };
    }
    let t0 = crate::trace::now_ns();
    let rc = unsafe { raw::laiath_esimd_moe_gate_up_swiglu_q4k_soa_fused_bf16in_ksplit(gate_d, gate_dmin, gate_scales, gate_qs, up_d, up_dmin, up_scales, up_qs, expert_indices, input, output, rows_per_batch, ncols, n_batch) };
    crate::trace::sync_if_enabled();
    let dur = crate::trace::now_ns() - t0;
    let shape = format!("rows_per_batch={rows_per_batch} ncols={ncols} n_batch={n_batch}");
    crate::trace::record("laiath_esimd_moe_gate_up_swiglu_q4k_soa_fused_bf16in_ksplit", "u8,i32,u16", "f32", &shape, t0, dur);
    rc
}


// GPTQ W4A16 and gpu_transpose wrappers omitted — the int4-pure port does
// not reference them and mergeback's laiath_kernels DLL does not export them.

// @laiath-trace-END

// ---------------------------------------------------------------------------
// Gemma 4 grouped MoE at T rows (esimd_moe_batched.cpp). One launch per stage
// for all T rows: work-groups = min(n_experts, T*top_k) slots x ceil(T/TILE)
// row tiles x row blocks, GROUPED_LANES work-items each; slot s serves
// `active_experts[s]` (from `laiath_moe_bucket_topk_active`) and exits past
// `active_count[0]`. Rows are bucket positions; every row is byte-equal to the
// pair kernel row (rows4 gate+up+GeGLU, perbatch Q5_1 / Q8_0 down).
// ---------------------------------------------------------------------------

/// Rows of one register tile of the grouped MoE kernels.
pub const GROUPED_MOE_TILE: i32 = 4;
/// Work-items per work-group of the grouped MoE kernels.
pub const GROUPED_MOE_LANES: i32 = 16;

#[cfg(feature = "sycl")]
mod raw_g4_grouped {
    unsafe extern "C" {
        pub fn laiath_esimd_moe_grouped_gate_up_geglu_q4k_soa_bf16in(
            fused_d: *const u8, fused_dmin: *const u8, fused_scales: *const u8, fused_qs: *const u8,
            x_bf16: *const u16, flat_tokidx: *const i32, expert_offset: *const i32,
            expert_counts: *const i32, active_experts: *const i32, active_count: *const i32,
            output: *mut f32, t: i32, top_k: i32, n_experts: i32, hidden: i32, rows_half: i32,
        ) -> i32;
        pub fn laiath_esimd_moe_grouped_gate_up_geglu_q4k_soa_bf16in_items(
            fused_d: *const u8, fused_dmin: *const u8, fused_scales: *const u8, fused_qs: *const u8,
            x_bf16: *const u16, flat_tokidx: *const i32, expert_offset: *const i32,
            expert_counts: *const i32, active_experts: *const i32, active_count: *const i32,
            output: *mut f32, t: i32, top_k: i32, n_experts: i32, hidden: i32, rows_half: i32,
        ) -> i64;
        pub fn laiath_esimd_moe_grouped_down_q5_1_soa(
            d: *const u8, m: *const u8, qh: *const u8, qs: *const u8, input: *const f32,
            expert_offset: *const i32, expert_counts: *const i32, active_experts: *const i32,
            active_count: *const i32, output: *mut f32,
            t: i32, top_k: i32, n_experts: i32, hidden: i32, inter: i32,
        ) -> i32;
        pub fn laiath_esimd_moe_grouped_down_q5_1_soa_items(
            d: *const u8, m: *const u8, qh: *const u8, qs: *const u8, input: *const f32,
            expert_offset: *const i32, expert_counts: *const i32, active_experts: *const i32,
            active_count: *const i32, output: *mut f32,
            t: i32, top_k: i32, n_experts: i32, hidden: i32, inter: i32,
        ) -> i64;
        pub fn laiath_esimd_moe_grouped_down_q8_0_soa(
            scales: *const u8, values: *const u8, input: *const f32,
            expert_offset: *const i32, expert_counts: *const i32, active_experts: *const i32,
            active_count: *const i32, output: *mut f32,
            t: i32, top_k: i32, n_experts: i32, hidden: i32, inter: i32,
        ) -> i32;
        pub fn laiath_esimd_moe_grouped_down_q8_0_soa_items(
            scales: *const u8, values: *const u8, input: *const f32,
            expert_offset: *const i32, expert_counts: *const i32, active_experts: *const i32,
            active_count: *const i32, output: *mut f32,
            t: i32, top_k: i32, n_experts: i32, hidden: i32, inter: i32,
        ) -> i64;
    }
}

/// Grouped Q4_K fused gate+up+GeGLU (bf16 input). `x_bf16` is `[t, hidden]`;
/// bucket position p reads row `flat_tokidx[p]`; `output` is f32
/// `[t*top_k, rows_half]` with row p = bucket position p. -4 on bad args
/// (hidden % 256, rows_half % 32). Trace shape `n=1 m=<t> gi=<items> tile= lanes=`.
#[cfg(feature = "sycl")]
#[inline]
#[allow(non_snake_case, clippy::too_many_arguments)]
pub unsafe fn laiath_esimd_moe_grouped_gate_up_geglu_q4k_soa_bf16in(
    fused_d: *const u8, fused_dmin: *const u8, fused_scales: *const u8, fused_qs: *const u8,
    x_bf16: *const u16, flat_tokidx: *const i32, expert_offset: *const i32,
    expert_counts: *const i32, active_experts: *const i32, active_count: *const i32,
    output: *mut f32, t: i32, top_k: i32, n_experts: i32, hidden: i32, rows_half: i32,
) -> i32 {
    let call = || unsafe {
        raw_g4_grouped::laiath_esimd_moe_grouped_gate_up_geglu_q4k_soa_bf16in(
            fused_d, fused_dmin, fused_scales, fused_qs, x_bf16, flat_tokidx, expert_offset,
            expert_counts, active_experts, active_count, output, t, top_k, n_experts, hidden, rows_half,
        )
    };
    if !crate::trace::enabled() {
        return call();
    }
    let t0 = crate::trace::now_ns();
    let rc = call();
    crate::trace::sync_if_enabled();
    let dur = crate::trace::now_ns() - t0;
    let gi = unsafe {
        laiath_esimd_moe_grouped_gate_up_geglu_q4k_soa_bf16in_items(
            fused_d, fused_dmin, fused_scales, fused_qs, x_bf16, flat_tokidx, expert_offset,
            expert_counts, active_experts, active_count, output, t, top_k, n_experts, hidden, rows_half,
        )
    };
    let shape = format!("n=1 m={t} gi={gi} tile={GROUPED_MOE_TILE} lanes={GROUPED_MOE_LANES}");
    crate::trace::record("laiath_esimd_moe_grouped_gate_up_geglu_q4k_soa_bf16in", "u8,i32,u16", "f32", &shape, t0, dur);
    rc
}

/// Submitted global work-items of
/// `laiath_esimd_moe_grouped_gate_up_geglu_q4k_soa_bf16in` with the same
/// arguments (pointers unused): slots x ceil(t/4) x rows_half/32 x 16; -4 on bad args.
#[cfg(feature = "sycl")]
#[inline]
#[allow(non_snake_case, clippy::too_many_arguments)]
pub unsafe fn laiath_esimd_moe_grouped_gate_up_geglu_q4k_soa_bf16in_items(
    fused_d: *const u8, fused_dmin: *const u8, fused_scales: *const u8, fused_qs: *const u8,
    x_bf16: *const u16, flat_tokidx: *const i32, expert_offset: *const i32,
    expert_counts: *const i32, active_experts: *const i32, active_count: *const i32,
    output: *mut f32, t: i32, top_k: i32, n_experts: i32, hidden: i32, rows_half: i32,
) -> i64 {
    unsafe {
        raw_g4_grouped::laiath_esimd_moe_grouped_gate_up_geglu_q4k_soa_bf16in_items(
            fused_d, fused_dmin, fused_scales, fused_qs, x_bf16, flat_tokidx, expert_offset,
            expert_counts, active_experts, active_count, output, t, top_k, n_experts, hidden, rows_half,
        )
    }
}

/// Grouped Q5_1 down: `input` f32 `[t*top_k, inter]` and `output` f32
/// `[t*top_k, hidden]`, both at bucket position. -4 on bad args (inter not a
/// multiple of 64, hidden % 64).
#[cfg(feature = "sycl")]
#[inline]
#[allow(non_snake_case, clippy::too_many_arguments)]
pub unsafe fn laiath_esimd_moe_grouped_down_q5_1_soa(
    d: *const u8, m: *const u8, qh: *const u8, qs: *const u8, input: *const f32,
    expert_offset: *const i32, expert_counts: *const i32, active_experts: *const i32,
    active_count: *const i32, output: *mut f32,
    t: i32, top_k: i32, n_experts: i32, hidden: i32, inter: i32,
) -> i32 {
    let call = || unsafe {
        raw_g4_grouped::laiath_esimd_moe_grouped_down_q5_1_soa(
            d, m, qh, qs, input, expert_offset, expert_counts, active_experts, active_count, output,
            t, top_k, n_experts, hidden, inter,
        )
    };
    if !crate::trace::enabled() {
        return call();
    }
    let t0 = crate::trace::now_ns();
    let rc = call();
    crate::trace::sync_if_enabled();
    let dur = crate::trace::now_ns() - t0;
    let gi = unsafe {
        laiath_esimd_moe_grouped_down_q5_1_soa_items(
            d, m, qh, qs, input, expert_offset, expert_counts, active_experts, active_count, output,
            t, top_k, n_experts, hidden, inter,
        )
    };
    let shape = format!("n=1 m={t} gi={gi} tile={GROUPED_MOE_TILE} lanes={GROUPED_MOE_LANES}");
    crate::trace::record("laiath_esimd_moe_grouped_down_q5_1_soa", "u8,i32,f32", "f32", &shape, t0, dur);
    rc
}

/// Submitted global work-items of `laiath_esimd_moe_grouped_down_q5_1_soa`
/// (same arguments, pointers unused): slots x ceil(t/4) x hidden/64 x 16.
#[cfg(feature = "sycl")]
#[inline]
#[allow(non_snake_case, clippy::too_many_arguments)]
pub unsafe fn laiath_esimd_moe_grouped_down_q5_1_soa_items(
    d: *const u8, m: *const u8, qh: *const u8, qs: *const u8, input: *const f32,
    expert_offset: *const i32, expert_counts: *const i32, active_experts: *const i32,
    active_count: *const i32, output: *mut f32,
    t: i32, top_k: i32, n_experts: i32, hidden: i32, inter: i32,
) -> i64 {
    unsafe {
        raw_g4_grouped::laiath_esimd_moe_grouped_down_q5_1_soa_items(
            d, m, qh, qs, input, expert_offset, expert_counts, active_experts, active_count, output,
            t, top_k, n_experts, hidden, inter,
        )
    }
}

/// Grouped Q8_0 down: `input` f32 `[t*top_k, inter]` and `output` f32
/// `[t*top_k, hidden]`, both at bucket position. -4 on bad args (inter % 32,
/// hidden % 64).
#[cfg(feature = "sycl")]
#[inline]
#[allow(non_snake_case, clippy::too_many_arguments)]
pub unsafe fn laiath_esimd_moe_grouped_down_q8_0_soa(
    scales: *const u8, values: *const u8, input: *const f32,
    expert_offset: *const i32, expert_counts: *const i32, active_experts: *const i32,
    active_count: *const i32, output: *mut f32,
    t: i32, top_k: i32, n_experts: i32, hidden: i32, inter: i32,
) -> i32 {
    let call = || unsafe {
        raw_g4_grouped::laiath_esimd_moe_grouped_down_q8_0_soa(
            scales, values, input, expert_offset, expert_counts, active_experts, active_count, output,
            t, top_k, n_experts, hidden, inter,
        )
    };
    if !crate::trace::enabled() {
        return call();
    }
    let t0 = crate::trace::now_ns();
    let rc = call();
    crate::trace::sync_if_enabled();
    let dur = crate::trace::now_ns() - t0;
    let gi = unsafe {
        laiath_esimd_moe_grouped_down_q8_0_soa_items(
            scales, values, input, expert_offset, expert_counts, active_experts, active_count, output,
            t, top_k, n_experts, hidden, inter,
        )
    };
    let shape = format!("n=1 m={t} gi={gi} tile={GROUPED_MOE_TILE} lanes={GROUPED_MOE_LANES}");
    crate::trace::record("laiath_esimd_moe_grouped_down_q8_0_soa", "u8,i32,f32", "f32", &shape, t0, dur);
    rc
}

/// Submitted global work-items of `laiath_esimd_moe_grouped_down_q8_0_soa`
/// (same arguments, pointers unused): slots x ceil(t/4) x hidden/64 x 16.
#[cfg(feature = "sycl")]
#[inline]
#[allow(non_snake_case, clippy::too_many_arguments)]
pub unsafe fn laiath_esimd_moe_grouped_down_q8_0_soa_items(
    scales: *const u8, values: *const u8, input: *const f32,
    expert_offset: *const i32, expert_counts: *const i32, active_experts: *const i32,
    active_count: *const i32, output: *mut f32,
    t: i32, top_k: i32, n_experts: i32, hidden: i32, inter: i32,
) -> i64 {
    unsafe {
        raw_g4_grouped::laiath_esimd_moe_grouped_down_q8_0_soa_items(
            scales, values, input, expert_offset, expert_counts, active_experts, active_count, output,
            t, top_k, n_experts, hidden, inter,
        )
    }
}

// ---------------------------------------------------------------------------
// Quantization format enum
// ---------------------------------------------------------------------------

/// Supported quantization formats for kernel dispatch.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
#[allow(non_camel_case_types)]
pub enum QuantFormat {
    F16,
    Q8_0,
    Q4_0,
    Q4_K,
    Q5_K,
    Q6_K,
}

impl QuantFormat {
    /// Block size (weights per block).
    pub fn block_size(&self) -> usize {
        match self {
            Self::F16 => 1,
            Self::Q8_0 => 32,
            Self::Q4_0 => 32,
            Self::Q4_K | Self::Q5_K | Self::Q6_K => 256,
        }
    }

    /// Bytes per block.
    pub fn block_bytes(&self) -> usize {
        match self {
            Self::F16 => 2,
            Self::Q8_0 => 34,
            Self::Q4_0 => 18,
            Self::Q4_K => 144,
            Self::Q5_K => 176,
            Self::Q6_K => 210,
        }
    }
}

// ---------------------------------------------------------------------------
// Error type
// ---------------------------------------------------------------------------

#[derive(Debug, thiserror::Error)]
pub enum KernelError {
    #[error("kernel launch failed with error code {0}")]
    LaunchFailed(i32),

    #[error("unsupported quantization format: {0:?}")]
    UnsupportedFormat(QuantFormat),

    #[error("dimension mismatch: ncols ({ncols}) not divisible by block_size ({block_size})")]
    DimensionMismatch { ncols: usize, block_size: usize },
}

// ---------------------------------------------------------------------------
// Safe dispatch wrapper
// ---------------------------------------------------------------------------

/// Dispatch dequant-matvec to the appropriate SYCL kernel.
///
/// # Safety
///
/// - GPU must be initialized via `GpuDevice::init()`
/// - `weight`, `input`, `output` must be valid device memory pointers
/// - Dimensions must match allocated memory sizes
#[cfg(feature = "sycl")]
pub unsafe fn dispatch_dequant_matvec(
    format: QuantFormat,
    weight: *const u8,
    input: *const f32,
    output: *mut f32,
    nrows: usize,
    ncols: usize,
) -> Result<(), KernelError> {
    if ncols % format.block_size() != 0 {
        return Err(KernelError::DimensionMismatch {
            ncols,
            block_size: format.block_size(),
        });
    }

    let ret = match format {
        QuantFormat::Q8_0 => unsafe {
            laiath_dequant_matvec_q8_0(weight, input, output, nrows as i32, ncols as i32)
        },
        QuantFormat::Q4_0 => unsafe {
            laiath_dequant_matvec_q4_0(weight, input, output, nrows as i32, ncols as i32)
        },
        QuantFormat::Q4_K => unsafe {
            laiath_dequant_matvec_q4_k(weight, input, output, nrows as i32, ncols as i32)
        },
        QuantFormat::Q5_K => unsafe {
            laiath_dequant_matvec_q5_k(weight, input, output, nrows as i32, ncols as i32)
        },
        QuantFormat::Q6_K => unsafe {
            laiath_dequant_matvec_q6_k(weight, input, output, nrows as i32, ncols as i32)
        },
        QuantFormat::F16 => return Err(KernelError::UnsupportedFormat(format)),
    };

    if ret != 0 {
        return Err(KernelError::LaunchFailed(ret));
    }
    Ok(())
}

#[cfg(feature = "sycl")]
#[inline]
#[allow(non_snake_case, clippy::too_many_arguments)]
pub unsafe fn laiath_esimd_moe_gate_up_swiglu_q4k_soa_fused_bf16in_ksplit_m(
    gate_d: *const u8, gate_dmin: *const u8, gate_scales: *const u8, gate_qs: *const u8,
    up_d: *const u8, up_dmin: *const u8, up_scales: *const u8, up_qs: *const u8,
    expert_indices: *const i32, input: *const u16, output: *mut f32,
    rows_per_batch: i32, ncols: i32, n_batch: i32, m: i32,
) -> i32 {
    unsafe { raw::laiath_esimd_moe_gate_up_swiglu_q4k_soa_fused_bf16in_ksplit_m(
        gate_d, gate_dmin, gate_scales, gate_qs,
        up_d, up_dmin, up_scales, up_qs,
        expert_indices, input, output, rows_per_batch, ncols, n_batch, m) }
}

#[cfg(feature = "sycl")]
#[inline]
#[allow(non_snake_case, clippy::too_many_arguments)]
pub unsafe fn laiath_esimd_dequant_matvec_q4_k_soa_batched_perbatch_m(
    d_base: *const u8, dmin_base: *const u8, scales_base: *const u8, qs_base: *const u8,
    expert_indices: *const i32, input_base: *const f32, output_base: *mut f32,
    nrows: i32, ncols: i32, n_batch: i32, m: i32,
) -> i32 {
    unsafe { raw::laiath_esimd_dequant_matvec_q4_k_soa_batched_perbatch_m(
        d_base, dmin_base, scales_base, qs_base,
        expert_indices, input_base, output_base,
        nrows, ncols, n_batch, m) }
}

#[cfg(feature = "sycl")]
#[inline]
#[allow(non_snake_case, clippy::too_many_arguments)]
pub unsafe fn laiath_esimd_dequant_matvec_q6_k_soa_batched_perbatch_m(
    ql_base: *const u8, qh_base: *const u8, scales_base: *const u8, d_base: *const u8,
    expert_indices: *const i32, input_base: *const f32, output_base: *mut f32,
    nrows: i32, ncols: i32, n_batch: i32, m: i32,
) -> i32 {
    unsafe { raw::laiath_esimd_dequant_matvec_q6_k_soa_batched_perbatch_m(
        ql_base, qh_base, scales_base, d_base,
        expert_indices, input_base, output_base,
        nrows, ncols, n_batch, m) }
}

#[cfg(all(test, feature = "sycl"))]
mod cov_tests {
    use super::*;
    use crate::gpu::{DeviceBuffer, GpuDevice};

    /// `GpuDevice` drop shuts the process-wide runtime down: GPU tests of this binary run one at a time.
    fn gpu_serial() -> std::sync::MutexGuard<'static, ()> {
        static LOCK: std::sync::Mutex<()> = std::sync::Mutex::new(());
        LOCK.lock().unwrap_or_else(|e| e.into_inner())
    }

    /// FAIL (never skip) without a device.
    fn gpu_required(test: &str) -> GpuDevice {
        match GpuDevice::init() {
            Ok(g) => {
                eprintln!("GPU_RAN={test}");
                g
            }
            Err(e) => panic!("{test}: GPU init failed (cov tests never skip): {e:?}"),
        }
    }

    fn xorshift(state: &mut u64) -> u64 {
        let mut x = *state;
        x ^= x << 13;
        x ^= x >> 7;
        x ^= x << 17;
        *state = x;
        x
    }

    /// Random quant blocks; the f16 scale field(s) at `scale_offs` (byte offsets inside a block) are set
    /// to small finite values so the matvec stays finite.
    fn gen_weight(nblocks: usize, block_size: usize, scale_offs: &[usize], seed: u64) -> Vec<u8> {
        let mut s = seed;
        let mut w = vec![0u8; nblocks * block_size];
        for b in w.iter_mut() {
            *b = (xorshift(&mut s) >> 24) as u8;
        }
        for blk in 0..nblocks {
            for (i, &off) in scale_offs.iter().enumerate() {
                // f16 0.0625 (0x2C00) / 0.03125 (0x2800): little-endian
                let h: u16 = if i == 0 { 0x2C00 } else { 0x2800 };
                let p = blk * block_size + off;
                w[p] = (h & 0xFF) as u8;
                w[p + 1] = (h >> 8) as u8;
            }
        }
        w
    }

    fn gen_input(n: usize, seed: u64) -> Vec<f32> {
        let mut s = seed;
        (0..n).map(|_| ((xorshift(&mut s) >> 40) as f32 / (1u64 << 24) as f32) * 2.0 - 1.0).collect()
    }

    fn upload<T: Copy>(gpu: &GpuDevice, v: &[T]) -> DeviceBuffer<T> {
        let b = gpu.alloc::<T>(v.len()).expect("alloc");
        b.copy_from_host(v).expect("h2d");
        b
    }

    fn assert_close(name: &str, got: &[f32], want: &[f32]) {
        assert_eq!(got.len(), want.len(), "{name}: len");
        let scale = want.iter().fold(1.0f32, |m, v| m.max(v.abs()));
        let mut worst = 0.0f32;
        for (i, (g, w)) in got.iter().zip(want).enumerate() {
            assert!(g.is_finite(), "{name}: row {i} not finite: {g}");
            worst = worst.max((g - w).abs());
        }
        assert!(worst <= 2e-3 * scale, "{name}: max abs err {worst} > {} (scale {scale})", 2e-3 * scale);
    }

    #[laiath_test_macros::laiath_test(
        wl="ALL", suite="CI", tier="T2", status="active", needs_gpu="inference",
        model="model-agnostic", feature="M3-batching", exe="none", api="none",
        judgment="deterministic-assert",
    )]
    #[test]
    fn q4_0_dequant_matches_cpu() {
        let _serial = gpu_serial();
        let gpu = gpu_required("q4_0_dequant_matches_cpu");
        let (nrows, ncols) = (8usize, 256usize);
        // Q4_0 block: 18 bytes (f16 d + 16 nibble bytes), 32 weights.
        let w = gen_weight(nrows * (ncols / 32), 18, &[0], 0xD1B5_4A32_D192_ED03);
        let x = gen_input(ncols, 0x0FED_CBA9_8765_4321);
        // Oracle follows GGUF v2 order (sycl/dequant_matvec.cpp:130-155, laiath_model::reference::dequant):
        // lo nibble -> weight[i], hi nibble -> weight[16+i].
        let bpr = ncols / 32;
        let mut want = vec![0f32; nrows];
        for (r, o) in want.iter_mut().enumerate() {
            for b in 0..bpr {
                let blk = &w[(r * bpr + b) * 18..(r * bpr + b + 1) * 18];
                let d = half::f16::from_bits(u16::from_le_bytes([blk[0], blk[1]])).to_f32();
                for i in 0..16 {
                    let col = b * 32 + i;
                    *o += ((blk[2 + i] & 0x0F) as f32 - 8.0) * d * x[col] + ((blk[2 + i] >> 4) as f32 - 8.0) * d * x[col + 16];
                }
            }
        }

        let dw = upload(&gpu, &w);
        let dx = upload(&gpu, &x);
        let dy = gpu.alloc::<f32>(nrows).expect("alloc out");
        let rc = unsafe { laiath_dequant_matvec_q4_0(dw.as_ptr(), dx.as_ptr(), dy.as_mut_ptr(), nrows as i32, ncols as i32) };
        assert_eq!(rc, 0, "q4_0 wrapper rc");
        gpu.sync();
        let mut got = vec![0f32; nrows];
        dy.copy_to_host(&mut got).expect("d2h");
        assert_close("q4_0", &got, &want);
        drop(gpu);
    }
}

#[cfg(all(test, feature = "sycl"))]
mod cov_tests_w2 {
    // WP18b wave-2 coverage tests (plan.md section 19, V15). GPU cases run inside the sycl build only.
    use super::*;
    use crate::gpu::{DeviceBuffer, GpuDevice};
    use laiath_model::reference::dequant as r;

    /// `GpuDevice` drop shuts the process-wide runtime down: GPU tests of this module run one at a time.
    fn w2_serial() -> std::sync::MutexGuard<'static, ()> {
        static LOCK: std::sync::Mutex<()> = std::sync::Mutex::new(());
        LOCK.lock().unwrap_or_else(|e| e.into_inner())
    }

    /// FAIL (never skip) without a device.
    fn w2_gpu(test: &str) -> GpuDevice {
        GpuDevice::init().unwrap_or_else(|e| panic!("{test}: GPU init failed (cov tests never skip): {e:?}"))
    }

    fn w2_xorshift(state: &mut u64) -> u64 {
        let mut x = *state;
        x ^= x << 13;
        x ^= x >> 7;
        x ^= x << 17;
        *state = x;
        x
    }

    /// Random quant blocks, same recipe as `cov_tests::gen_weight`: the f16 field(s) at `scale_offs`
    /// are set to small finite values so the result stays finite.
    fn w2_weight(nblocks: usize, block_size: usize, scale_offs: &[usize], seed: u64) -> Vec<u8> {
        let mut s = seed;
        let mut w = vec![0u8; nblocks * block_size];
        for b in w.iter_mut() {
            *b = (w2_xorshift(&mut s) >> 24) as u8;
        }
        for blk in 0..nblocks {
            for (i, &off) in scale_offs.iter().enumerate() {
                let h: u16 = if i == 0 { 0x2C00 } else { 0x2800 };
                let p = blk * block_size + off;
                w[p] = (h & 0xFF) as u8;
                w[p + 1] = (h >> 8) as u8;
            }
        }
        w
    }

    fn w2_input(n: usize, seed: u64) -> Vec<f32> {
        let mut s = seed;
        (0..n).map(|_| ((w2_xorshift(&mut s) >> 40) as f32 / (1u64 << 24) as f32) * 2.0 - 1.0).collect()
    }

    fn w2_upload<T: Copy>(gpu: &GpuDevice, v: &[T]) -> DeviceBuffer<T> {
        let b = gpu.alloc::<T>(v.len()).expect("alloc");
        b.copy_from_host(v).expect("h2d");
        b
    }

    fn w2_download<T: Copy + Default>(buf: &DeviceBuffer<T>, n: usize) -> Vec<T> {
        let mut out = vec![T::default(); n];
        buf.copy_to_host(&mut out).expect("d2h");
        out
    }

    /// Same relative-to-max check as `cov_tests::assert_close`, with a caller tolerance; also rejects an all-zero reference.
    fn w2_close(name: &str, got: &[f32], want: &[f32], rel: f32) {
        assert_eq!(got.len(), want.len(), "{name}: len");
        let scale = want.iter().fold(1.0f32, |m, v| m.max(v.abs()));
        assert!(want.iter().any(|v| v.abs() > 0.0), "{name}: reference all zero (vacuous)");
        let mut worst = 0.0f32;
        for (i, (g, w)) in got.iter().zip(want).enumerate() {
            assert!(g.is_finite(), "{name}: row {i} not finite: {g}");
            worst = worst.max((g - w).abs());
        }
        assert!(worst <= rel * scale, "{name}: max abs err {worst} > {} (scale {scale})", rel * scale);
    }

    /// Split packed blocks into SOA planes; `fields` = (byte offset, byte len) per plane.
    fn w2_soa(packed: &[u8], block_bytes: usize, fields: &[(usize, usize)]) -> Vec<Vec<u8>> {
        let mut planes: Vec<Vec<u8>> = fields.iter().map(|_| Vec::new()).collect();
        for blk in packed.chunks_exact(block_bytes) {
            for (p, &(off, len)) in planes.iter_mut().zip(fields) {
                p.extend_from_slice(&blk[off..off + len]);
            }
        }
        planes
    }

    type W2Wrapper = unsafe fn(*const u8, *const f32, *mut f32, i32, i32) -> i32;
    type W2Reference = fn(&[u8], &[f32], &mut [f32], usize, usize);

    /// AOS dense matvec wrapper vs the laiath_model host reference (same oracle as the `dequant.rs` cov `run_case`).
    fn w2_dense(test: &str, wrapper: W2Wrapper, reference: W2Reference, block_size: usize, block_elems: usize, scale_offs: &[usize], ncols: usize) {
        let _serial = w2_serial();
        let gpu = w2_gpu(test);
        let nrows = 16usize;
        let w = w2_weight(nrows * (ncols / block_elems), block_size, scale_offs, 0x5DEE_CE66_D1CE_4E5B ^ ncols as u64);
        let x = w2_input(ncols, 0x0BAD_5EED_1234_ABCD);
        let mut want = vec![0f32; nrows];
        reference(&w, &x, &mut want, nrows, ncols);
        let dw = w2_upload(&gpu, &w);
        let dx = w2_upload(&gpu, &x);
        let dy = gpu.alloc::<f32>(nrows).expect("alloc out");
        let rc = unsafe { wrapper(dw.as_ptr(), dx.as_ptr(), dy.as_mut_ptr(), nrows as i32, ncols as i32) };
        assert_eq!(rc, 0, "{test}: wrapper rc");
        gpu.sync();
        w2_close(test, &w2_download(&dy, nrows), &want, 2e-3);
        drop(gpu);
    }

    #[test]
    fn wp18b_quant_format_block_bytes() {
        // Bytes per block follow the GGUF layouts: f16 d + packed payload.
        assert_eq!(QuantFormat::F16.block_bytes(), 2);
        assert_eq!(QuantFormat::Q8_0.block_bytes(), 2 + 32);
        assert_eq!(QuantFormat::Q4_0.block_bytes(), 2 + 16);
        assert_eq!(QuantFormat::Q4_K.block_bytes(), 144);
        assert_eq!(QuantFormat::Q5_K.block_bytes(), 176);
        assert_eq!(QuantFormat::Q6_K.block_bytes(), 210);
        for f in [QuantFormat::Q8_0, QuantFormat::Q4_0, QuantFormat::Q4_K, QuantFormat::Q5_K, QuantFormat::Q6_K] {
            assert!(f.block_bytes() > f.block_size() / 2, "{f:?}: block bytes below nibble payload");
        }
    }

    #[laiath_test_macros::laiath_test(
        wl="ALL", suite="CI", tier="T2", status="active", needs_gpu="inference",
        model="model-agnostic", feature="M3-batching", exe="none", api="none",
        judgment="deterministic-assert",
    )]
    #[test]
    fn wp18b_esimd_q4_0_matvec_matches_cpu() {
        // GGUF split-order reference (see the cov_tests::q4_0_dequant_matches_cpu note).
        w2_dense("wp18b_esimd_q4_0_matvec_matches_cpu", laiath_esimd_dequant_matvec_q4_0, r::dequant_matvec_q4_0, 18, 32, &[0], 1024);
    }

    #[laiath_test_macros::laiath_test(
        wl="ALL", suite="CI", tier="T2", status="active", needs_gpu="inference",
        model="model-agnostic", feature="M3-batching", exe="none", api="none",
        judgment="deterministic-assert",
    )]
    #[test]
    fn wp18b_esimd_q8_0_matvec_matches_cpu() {
        w2_dense("wp18b_esimd_q8_0_matvec_matches_cpu", laiath_esimd_dequant_matvec_q8_0, r::dequant_matvec_q8_0, 34, 32, &[0], 1024);
    }

    #[laiath_test_macros::laiath_test(
        wl="ALL", suite="CI", tier="T2", status="active", needs_gpu="inference",
        model="model-agnostic", feature="M3-batching", exe="none", api="none",
        judgment="deterministic-assert",
    )]
    #[test]
    fn wp18b_q4_k_scalar_matvec_matches_cpu() {
        w2_dense("wp18b_q4_k_scalar_matvec_matches_cpu", laiath_dequant_matvec_q4_k, r::dequant_matvec_q4_k, 144, 256, &[0, 2], 512);
    }

    #[laiath_test_macros::laiath_test(
        wl="ALL", suite="CI", tier="T2", status="active", needs_gpu="inference",
        model="model-agnostic", feature="M3-batching", exe="none", api="none",
        judgment="deterministic-assert",
    )]
    #[test]
    fn wp18b_q5_k_scalar_and_esimd_match_cpu() {
        w2_dense("wp18b_q5_k_scalar_matvec_matches_cpu", laiath_dequant_matvec_q5_k, r::dequant_matvec_q5_k, 176, 256, &[0, 2], 2048);
        w2_dense("wp18b_q5_k_esimd_matvec_matches_cpu", laiath_esimd_dequant_matvec_q5_k, r::dequant_matvec_q5_k, 176, 256, &[0, 2], 2048);
    }

    #[laiath_test_macros::laiath_test(
        wl="ALL", suite="CI", tier="T2", status="active", needs_gpu="inference",
        model="model-agnostic", feature="M3-batching", exe="none", api="none",
        judgment="deterministic-assert",
    )]
    #[test]
    fn wp18b_esimd_q6_k_matvec_matches_cpu() {
        for ncols in [256, 768, 2048] {
            w2_dense("wp18b_esimd_q6_k_matvec_matches_cpu", laiath_esimd_dequant_matvec_q6_k, r::dequant_matvec_q6_k, 210, 256, &[208], ncols);
        }
    }

    #[laiath_test_macros::laiath_test(
        wl="ALL", suite="CI", tier="T2", status="active", needs_gpu="inference",
        model="model-agnostic", feature="M3-batching", exe="none", api="none",
        judgment="deterministic-assert",
    )]
    #[test]
    fn wp18b_esimd_q8_0_soa_matvec_matches_cpu() {
        let _serial = w2_serial();
        let gpu = w2_gpu("wp18b_esimd_q8_0_soa_matvec_matches_cpu");
        let (nrows, ncols) = (16usize, 1024usize);
        let w = w2_weight(nrows * (ncols / 32), 34, &[0], 0xC0FF_EE00_1234_5678);
        let x = w2_input(ncols, 0x7777_1234_5555_9999);
        let mut want = vec![0f32; nrows];
        r::dequant_matvec_q8_0(&w, &x, &mut want, nrows, ncols);
        // SOA split: scales fp16 [nrows*bpr], int8 values [nrows*bpr*32].
        let planes = w2_soa(&w, 34, &[(0, 2), (2, 32)]);
        let ds = w2_upload(&gpu, &planes[0]);
        let dv = w2_upload(&gpu, &planes[1]);
        let dx = w2_upload(&gpu, &x);
        let dy = gpu.alloc::<f32>(nrows).expect("alloc out");
        let rc = unsafe { laiath_esimd_dequant_matvec_q8_0_soa(ds.as_ptr(), dv.as_ptr(), dx.as_ptr(), dy.as_mut_ptr(), nrows as i32, ncols as i32) };
        assert_eq!(rc, 0, "q8_0 soa rc");
        gpu.sync();
        w2_close("q8_0_soa", &w2_download(&dy, nrows), &want, 2e-3);
        drop(gpu);
    }

    #[laiath_test_macros::laiath_test(
        wl="ALL", suite="CI", tier="T2", status="active", needs_gpu="inference",
        model="model-agnostic", feature="M3-batching", exe="none", api="none",
        judgment="deterministic-assert",
    )]
    #[test]
    fn wp18b_gather_rows_bf16_is_bit_exact() {
        let _serial = w2_serial();
        let gpu = w2_gpu("wp18b_gather_rows_bf16_is_bit_exact");
        let (rows, ncols, m) = (5usize, 40usize, 4usize);
        let src: Vec<u16> = (0..rows * ncols).map(|i| (i as u16).wrapping_mul(2654) ^ 0x3F80).collect();
        let idx = [3i32, 0, 4, 3];
        let ds = w2_upload(&gpu, &src);
        let di = w2_upload(&gpu, &idx);
        let dd = gpu.alloc::<u16>(m * ncols).expect("alloc dst");
        let rc = unsafe { laiath_gather_rows_bf16(ds.as_ptr(), di.as_ptr(), dd.as_mut_ptr(), m as i32, ncols as i32) };
        assert_eq!(rc, 0, "gather rc");
        gpu.sync();
        let got = w2_download(&dd, m * ncols);
        for (t, &row) in idx.iter().enumerate() {
            let row = row as usize;
            assert_eq!(&got[t * ncols..(t + 1) * ncols], &src[row * ncols..(row + 1) * ncols], "gathered row {t} (src row {row})");
        }
        drop(gpu);
    }

    #[laiath_test_macros::laiath_test(
        wl="ALL", suite="CI", tier="T2", status="active", needs_gpu="inference",
        model="model-agnostic", feature="M3-batching", exe="none", api="none",
        judgment="deterministic-assert",
    )]
    #[test]
    fn wp18b_scatter_add_rows_weighted_matches_host() {
        let _serial = w2_serial();
        let gpu = w2_gpu("wp18b_scatter_add_rows_weighted_matches_host");
        let (m, ncols, dst_rows) = (6usize, 24usize, 4usize);
        let src_f = w2_input(m * ncols, 0x1357_9BDF_2468_ACE0);
        let src: Vec<u16> = src_f.iter().map(|&v| half::bf16::from_f32(v).to_bits()).collect();
        let target = [0i32, 1, 1, 2, 0, 3];
        let weight = [0.5f32, 1.0, -0.25, 2.0, 0.75, 1.5];
        let mut want = vec![0f32; dst_rows * ncols];
        for t in 0..m {
            for c in 0..ncols {
                want[target[t] as usize * ncols + c] += weight[t] * half::bf16::from_bits(src[t * ncols + c]).to_f32();
            }
        }
        let ds = w2_upload(&gpu, &src);
        let dt = w2_upload(&gpu, &target);
        let dw = w2_upload(&gpu, &weight);
        let dd = w2_upload(&gpu, &vec![0f32; dst_rows * ncols]);
        let rc = unsafe { laiath_scatter_add_rows_weighted_bf16_to_f32(ds.as_ptr(), dt.as_ptr(), dw.as_ptr(), dd.as_mut_ptr(), m as i32, ncols as i32) };
        assert_eq!(rc, 0, "scatter rc");
        gpu.sync();
        w2_close("scatter_add", &w2_download(&dd, dst_rows * ncols), &want, 1e-5);
        drop(gpu);
    }

    #[laiath_test_macros::laiath_test(
        wl="ALL", suite="CI", tier="T2", status="active", needs_gpu="inference",
        model="model-agnostic", feature="M3-batching", exe="none", api="none",
        judgment="deterministic-assert",
    )]
    #[test]
    fn wp18b_dequant_gather_row_q4_0_matches_cpu() {
        let _serial = w2_serial();
        let gpu = w2_gpu("wp18b_dequant_gather_row_q4_0_matches_cpu");
        let (vocab, hidden) = (4usize, 128usize);
        let bpr = hidden / 32;
        let w = w2_weight(vocab * bpr, 18, &[0], 0xABCD_EF01_2345_6789);
        let token = 2usize;
        let mut want = vec![0f32; hidden];
        for b in 0..bpr {
            let off = (token * bpr + b) * 18;
            let mut blk = [0f64; 32];
            r::dequantize_q4_0(&w[off..off + 18], &mut blk);
            for (i, v) in blk.iter().enumerate() {
                want[b * 32 + i] = *v as f32;
            }
        }
        let dw = w2_upload(&gpu, &w);
        let di = w2_upload(&gpu, &[token as i32]);
        let dd = gpu.alloc::<f32>(hidden).expect("alloc dst");
        let rc = unsafe { laiath_dequant_gather_row_q4_0(dw.as_ptr(), di.as_ptr(), dd.as_mut_ptr(), hidden as i32) };
        assert_eq!(rc, 0, "dequant gather rc");
        gpu.sync();
        w2_close("dequant_gather_row_q4_0", &w2_download(&dd, hidden), &want, 1e-5);
        drop(gpu);
    }

    #[laiath_test_macros::laiath_test(
        wl="ALL", suite="CI", tier="T2", status="active", needs_gpu="inference",
        model="model-agnostic", feature="M3-batching", exe="none", api="none",
        judgment="deterministic-assert",
    )]
    #[test]
    fn wp18b_q6_k_batched_matches_cpu() {
        let _serial = w2_serial();
        let gpu = w2_gpu("wp18b_q6_k_batched_matches_cpu");
        let (n_experts, rows, ncols, n_batch) = (4usize, 16usize, 512usize, 3usize);
        let per_expert = rows * (ncols / 256) * 210;
        let w = w2_weight(n_experts * rows * (ncols / 256), 210, &[208], 0x600D_F00D_1234_0001);
        let idx = [2i32, 0, 3];
        let x = w2_input(n_batch * ncols, 0x4242_4242_1111_2222);
        let mut want = vec![0f32; n_batch * rows];
        for b in 0..n_batch {
            let e = idx[b] as usize;
            r::dequant_matvec_q6_k(&w[e * per_expert..(e + 1) * per_expert], &x[b * ncols..(b + 1) * ncols], &mut want[b * rows..(b + 1) * rows], rows, ncols);
        }
        let dw = w2_upload(&gpu, &w);
        let di = w2_upload(&gpu, &idx);
        let dx = w2_upload(&gpu, &x);
        let dy = gpu.alloc::<f32>(n_batch * rows).expect("alloc out");
        let rc = unsafe { laiath_dequant_matvec_q6_k_batched(dw.as_ptr(), di.as_ptr(), per_expert as i64, dx.as_ptr(), dy.as_mut_ptr(), rows as i32, ncols as i32, n_batch as i32) };
        assert_eq!(rc, 0, "q6_k batched rc");
        gpu.sync();
        w2_close("q6_k_batched", &w2_download(&dy, n_batch * rows), &want, 2e-3);
        drop(gpu);
    }

    #[laiath_test_macros::laiath_test(
        wl="ALL", suite="CI", tier="T2", status="active", needs_gpu="inference",
        model="model-agnostic", feature="M3-batching", exe="none", api="none",
        judgment="deterministic-assert",
    )]
    #[test]
    fn wp18b_perbatch_m_q4_k_q6_k_match_cpu() {
        let _serial = w2_serial();
        let gpu = w2_gpu("wp18b_perbatch_m_q4_k_q6_k_match_cpu");
        let (n_experts, nrows, ncols, n_batch, m) = (4usize, 16usize, 512usize, 2usize, 2usize);
        let bpr = ncols / 256;
        let idx = [1i32, 3, 0, 2]; // [m * n_batch]
        let x = w2_input(m * n_batch * ncols, 0x9999_8888_7777_6666);
        let didx = w2_upload(&gpu, &idx);
        let dx = w2_upload(&gpu, &x);

        // Q4_K: planes d, dmin, scales, qs.
        let wk = w2_weight(n_experts * nrows * bpr, 144, &[0, 2], 0x0123_4567_89AB_CDEF);
        let per_k = nrows * bpr * 144;
        let mut want_k = vec![0f32; m * n_batch * nrows];
        for i in 0..m * n_batch {
            let e = idx[i] as usize;
            r::dequant_matvec_q4_k(&wk[e * per_k..(e + 1) * per_k], &x[i * ncols..(i + 1) * ncols], &mut want_k[i * nrows..(i + 1) * nrows], nrows, ncols);
        }
        let pk = w2_soa(&wk, 144, &[(0, 2), (2, 2), (4, 12), (16, 128)]);
        let (kd, kdmin, ksc, kqs) = (w2_upload(&gpu, &pk[0]), w2_upload(&gpu, &pk[1]), w2_upload(&gpu, &pk[2]), w2_upload(&gpu, &pk[3]));
        let dyk = gpu.alloc::<f32>(m * n_batch * nrows).expect("alloc out q4_k");
        let rc = unsafe {
            laiath_esimd_dequant_matvec_q4_k_soa_batched_perbatch_m(
                kd.as_ptr(), kdmin.as_ptr(), ksc.as_ptr(), kqs.as_ptr(), didx.as_ptr(), dx.as_ptr(), dyk.as_mut_ptr(),
                nrows as i32, ncols as i32, n_batch as i32, m as i32)
        };
        assert_eq!(rc, 0, "q4_k perbatch_m rc");
        gpu.sync();
        w2_close("q4_k_perbatch_m", &w2_download(&dyk, m * n_batch * nrows), &want_k, 2e-3);

        // Q6_K: planes ql, qh, scales, d.
        let w6 = w2_weight(n_experts * nrows * bpr, 210, &[208], 0xFEDC_BA98_7654_3210);
        let per_6 = nrows * bpr * 210;
        let mut want_6 = vec![0f32; m * n_batch * nrows];
        for i in 0..m * n_batch {
            let e = idx[i] as usize;
            r::dequant_matvec_q6_k(&w6[e * per_6..(e + 1) * per_6], &x[i * ncols..(i + 1) * ncols], &mut want_6[i * nrows..(i + 1) * nrows], nrows, ncols);
        }
        let p6 = w2_soa(&w6, 210, &[(0, 128), (128, 64), (192, 16), (208, 2)]);
        let (ql, qh, sc, d6) = (w2_upload(&gpu, &p6[0]), w2_upload(&gpu, &p6[1]), w2_upload(&gpu, &p6[2]), w2_upload(&gpu, &p6[3]));
        let dy6 = gpu.alloc::<f32>(m * n_batch * nrows).expect("alloc out q6_k");
        let rc = unsafe {
            laiath_esimd_dequant_matvec_q6_k_soa_batched_perbatch_m(
                ql.as_ptr(), qh.as_ptr(), sc.as_ptr(), d6.as_ptr(), didx.as_ptr(), dx.as_ptr(), dy6.as_mut_ptr(),
                nrows as i32, ncols as i32, n_batch as i32, m as i32)
        };
        assert_eq!(rc, 0, "q6_k perbatch_m rc");
        gpu.sync();
        w2_close("q6_k_perbatch_m", &w2_download(&dy6, m * n_batch * nrows), &want_6, 2e-3);
        drop(gpu);
    }

    #[laiath_test_macros::laiath_test(
        wl="ALL", suite="CI", tier="T2", status="active", needs_gpu="inference",
        model="model-agnostic", feature="M3-batching", exe="none", api="none",
        judgment="deterministic-assert",
    )]
    #[test]
    fn wp18b_moe_gate_up_swiglu_fused_and_scattered_match_cpu() {
        let _serial = w2_serial();
        let gpu = w2_gpu("wp18b_moe_gate_up_swiglu_fused_and_scattered_match_cpu");
        let (n_experts, rows, ncols, n_batch) = (8usize, 32usize, 512usize, 4usize);
        let bpr = ncols / 256;
        let idx = [3i32, 0, 5, 1];
        let x = w2_input(ncols, 0x2468_ACE0_1357_9BDF);
        let gate = w2_weight(n_experts * rows * bpr, 144, &[0, 2], 0xA1A1_A1A1_0000_0001);
        let up = w2_weight(n_experts * rows * bpr, 144, &[0, 2], 0xB2B2_B2B2_0000_0002);
        let per_e = rows * bpr * 144;
        // Host reference: silu(gate.x) * (up.x) per selected expert and row.
        let mut want = vec![0f32; n_batch * rows];
        for b in 0..n_batch {
            let e = idx[b] as usize;
            let (mut g, mut u) = (vec![0f32; rows], vec![0f32; rows]);
            r::dequant_matvec_q4_k(&gate[e * per_e..(e + 1) * per_e], &x, &mut g, rows, ncols);
            r::dequant_matvec_q4_k(&up[e * per_e..(e + 1) * per_e], &x, &mut u, rows, ncols);
            for i in 0..rows {
                want[b * rows + i] = g[i] / (1.0 + (-g[i]).exp()) * u[i];
            }
        }
        let fields = [(0usize, 2usize), (2, 2), (4, 12), (16, 128)];
        let pg = w2_soa(&gate, 144, &fields);
        let pu = w2_soa(&up, 144, &fields);
        let g: Vec<DeviceBuffer<u8>> = pg.iter().map(|p| w2_upload(&gpu, p)).collect();
        let u: Vec<DeviceBuffer<u8>> = pu.iter().map(|p| w2_upload(&gpu, p)).collect();
        let didx = w2_upload(&gpu, &idx);
        let dx = w2_upload(&gpu, &x);

        let dy = gpu.alloc::<f32>(n_batch * rows).expect("alloc out fused");
        let rc = unsafe {
            laiath_esimd_moe_gate_up_swiglu_q4k_soa_fused(
                g[0].as_ptr(), g[1].as_ptr(), g[2].as_ptr(), g[3].as_ptr(),
                u[0].as_ptr(), u[1].as_ptr(), u[2].as_ptr(), u[3].as_ptr(),
                didx.as_ptr(), dx.as_ptr(), dy.as_mut_ptr(), rows as i32, ncols as i32, n_batch as i32)
        };
        assert_eq!(rc, 0, "fused rc");
        gpu.sync();
        w2_close("moe_fused", &w2_download(&dy, n_batch * rows), &want, 1e-2);

        // Scattered: one pointer per selected expert and plane (plane strides = bytes per expert).
        let strides = [rows * bpr * 2, rows * bpr * 2, rows * bpr * 12, rows * bpr * 128];
        let ptrs = |set: &Vec<DeviceBuffer<u8>>, plane: usize| -> Vec<u64> {
            idx.iter().map(|&e| set[plane].as_ptr() as u64 + e as u64 * strides[plane] as u64).collect()
        };
        let pgs: Vec<DeviceBuffer<u64>> = (0..4).map(|p| w2_upload(&gpu, &ptrs(&g, p))).collect();
        let pus: Vec<DeviceBuffer<u64>> = (0..4).map(|p| w2_upload(&gpu, &ptrs(&u, p))).collect();
        let a = |b: &DeviceBuffer<u64>| b.as_ptr() as *const *const u8;
        let dys = gpu.alloc::<f32>(n_batch * rows).expect("alloc out scattered");
        let rc = unsafe {
            laiath_esimd_moe_gate_up_swiglu_q4k_soa_fused_scattered(
                a(&pgs[0]), a(&pgs[1]), a(&pgs[2]), a(&pgs[3]),
                a(&pus[0]), a(&pus[1]), a(&pus[2]), a(&pus[3]),
                dx.as_ptr(), dys.as_mut_ptr(), rows as i32, ncols as i32, n_batch as i32)
        };
        assert_eq!(rc, 0, "fused scattered rc");
        gpu.sync();
        w2_close("moe_fused_scattered", &w2_download(&dys, n_batch * rows), &want, 1e-2);
        drop(gpu);
    }

    #[laiath_test_macros::laiath_test(
        wl="ALL", suite="CI", tier="T2", status="active", needs_gpu="inference",
        model="model-agnostic", feature="M3-batching", exe="none", api="none",
        judgment="deterministic-assert",
    )]
    #[test]
    fn wp18b_ggemm_q4_0_soa_chunked_lgrf_matches_cpu() {
        let _serial = w2_serial();
        let gpu = w2_gpu("wp18b_ggemm_q4_0_soa_chunked_lgrf_matches_cpu");
        let (n_total, k, hits) = (16usize, 128usize, 16usize);
        // One expert (eid 0), one chunk covering all 16 hits: [eid, t0, nt].
        let chunks = [0i32, 0, hits as i32];
        let w = w2_weight(n_total * (k / 32), 18, &[0], 0x1111_2222_3333_4444);
        let x_f = w2_input(hits * k, 0x5555_6666_7777_8888);
        let x_bf: Vec<u16> = x_f.iter().map(|&v| half::bf16::from_f32(v).to_bits()).collect();
        let x_r: Vec<f32> = x_bf.iter().map(|&b| half::bf16::from_bits(b).to_f32()).collect();
        // Host oracle: per hit, the GGUF-order Q4_0 reference matvec on the bf16-rounded input.
        let mut want = vec![0f32; hits * n_total];
        for t in 0..hits {
            r::dequant_matvec_q4_0(&w, &x_r[t * k..(t + 1) * k], &mut want[t * n_total..(t + 1) * n_total], n_total, k);
        }
        let planes = w2_soa(&w, 18, &[(0, 2), (2, 16)]);
        let dc = w2_upload(&gpu, &chunks);
        let ds = w2_upload(&gpu, &planes[0]);
        let dq = w2_upload(&gpu, &planes[1]);
        let dx = w2_upload(&gpu, &x_bf);
        let dy = gpu.alloc::<u16>(hits * n_total).expect("alloc out");
        let rc = unsafe {
            laiath_esimd_dpas_ggemm_q4_0_soa_chunked_lgrf(dc.as_ptr(), 1, ds.as_ptr(), dq.as_ptr(), dx.as_ptr(), dy.as_mut_ptr(), n_total as i32, k as i32)
        };
        assert_eq!(rc, 0, "lgrf ggemm rc");
        gpu.sync();
        let got: Vec<f32> = w2_download(&dy, hits * n_total).iter().map(|&b| half::bf16::from_bits(b).to_f32()).collect();
        // bf16 weights and bf16 output: ~2^-8 relative each.
        w2_close("ggemm_lgrf", &got, &want, 4e-2);
        drop(gpu);
    }
}
