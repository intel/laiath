// Copyright (C) 2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0

// oneDNN-backed operation FFI bindings.
//
// Each function mirrors a custom SYCL kernel with the `laiath_onednn_` prefix,
// enabling direct A/B comparison testing.
// @laiath-trace-BEGIN (auto-generated; regenerate by parsing extern "C" blocks and generating mod raw + timing wrappers)
#[cfg(feature = "sycl")]
mod raw {
    unsafe extern "C" {
        /// Dense matrix multiply: C[M,N] = A[M,K] x B[K,N]
        pub fn laiath_onednn_matmul(a: *const f32, b: *const f32, c: *mut f32, m: i32, k: i32, n: i32) -> i32;
        /// BF16 batched matmul: C[B,M,N] = A[B,M,K] x B[B,K,N]
        ///
        /// Batch dim is typically n_heads for attention. A/B BF16, C F32.
        pub fn laiath_onednn_matmul_bf16_batched(a_bf16: *const u16, b_bf16: *const u16, c: *mut f32, batch: i32, m: i32, k: i32, n: i32) -> i32;
        /// BF16 batched `A @ B^T`: B is stored as `[batch, N, K]` but treated as
        /// `[batch, K, N]` inside the matmul (stride trick). C is F32.
        ///
        /// Use case: Q @ K^T where K is cached row-major per head as `[kv_len,
        /// head_dim]`; `batch=n_heads, M=q_len, K=head_dim, N=kv_len` produces
        /// per-head scores in one dispatch.
        pub fn laiath_onednn_matmul_bf16_batched_bt(a_bf16: *const u16, b_bf16: *const u16, c: *mut f32, batch: i32, m: i32, k: i32, n: i32) -> i32;
        /// Bit-reproducible variant of `laiath_onednn_matmul_bf16_batched_bt`
        /// (same shapes/layout/math), created with oneDNN's `deterministic`
        /// primitive attribute so the GPU GEMM cannot use an atomic split-K
        /// reduction. Note `ONEDNN_DETERMINISTIC` is NOT a oneDNN env var —
        /// this attribute is the only way to get the guarantee.
        ///
        /// Use only where run-to-run bit-exactness matters and M is small; the
        /// non-deterministic sibling stays the default for the large-M dense /
        /// Gemma4 attention prefill paths, where atomic split-K is faster.
        pub fn laiath_onednn_matmul_bf16_batched_bt_det(a_bf16: *const u16, b_bf16: *const u16, c: *mut f32, batch: i32, m: i32, k: i32, n: i32) -> i32;
        /// BF16 dense matmul with B in LAIATH-native `[N, K]` row-major
        /// (logical `[K, N]` via `format_tag::ba`). C is F32.
        ///
        /// Use case: prefill MoE-router gate (`gate_inp` [n_experts, hidden])
        /// and GDN α/β (`ssm_alpha`/`ssm_beta` [n_v_heads, hidden]) where
        /// the weight matrix is stored as `[out_features, in_features]`
        /// row-major — same layout consumed by the per-row matvec kernels.
        pub fn laiath_onednn_matmul_bf16_bt(a_bf16: *const u16, b_bf16: *const u16, c_f32: *mut f32, m: i32, k: i32, n: i32) -> i32;
        /// f32-input variant of `laiath_onednn_matmul_bf16_bt`: stages input
        /// `f32 → bf16` into a private device scratch before dispatching the
        /// bf16 GEMM. Lossless when the input is already bf16-round-tripped
        /// (LAIATH_BF16_ACT=1).
        pub fn laiath_onednn_matmul_bf16_bt_f32in(a_f32: *const f32, b_bf16: *const u16, c_f32: *mut f32, m: i32, k: i32, n: i32) -> i32;
        /// bf16-OUTPUT sibling of `laiath_onednn_matmul_bf16_bt_f32in` (Qwen3.5/
        /// 3.6-VL ViT Phase 4). Same f32->bf16 input staging and B layout
        /// (`[N,K]` bf16, logical `[K,N]` via `format_tag::ba`); C is bf16.
        pub fn laiath_onednn_matmul_bf16_bt_f32in_bf16out(a_f32: *const f32, b_bf16: *const u16, c_bf16: *mut u16, m: i32, k: i32, n: i32) -> i32;
        /// Clean up oneDNN engine/stream state.
        pub fn laiath_onednn_shutdown();
        /// PTQ1_0 (dtype 143) prefill GEMM (K2): `packed` is the on-disk 28-B/128-elem
        /// block layout `[N, K/128]`, `input_f32` `[M, K]`, `output_f32` `[M, N]`.
        /// Returns 0 on success, nonzero on failure (caller falls back to K1).
        /// Exported from `laiath_kernels_lgrf.dll` (doubleGRF): fused decode + bf16 DPAS on
        /// long-K shapes (K >= 16384 && K > N) and short-K shapes (K < 16384 && K < N,
        /// persistent split-barrier kernel; also the out proj N=5120 K=6144), else the main-DLL oneDNN chain
        /// (`laiath_esimd_gemm_ptq1_0_onednn`).
        pub fn laiath_esimd_gemm_ptq1_0(packed: *const u8, input_f32: *const f32, output_f32: *mut f32, m: i32, n: i32, k: i32) -> i32;
        /// `laiath_esimd_gemm_ptq1_0` with `flags`; bit0 = the caller guarantees `input_f32`
        /// is unchanged since the previous call, so the LGRF entry may skip its bf16 X stage
        /// when that call staged the same (input, m, k) and the pgq arena was not touched since.
        /// Bitwise-identical output either way; `flags == 0` is `laiath_esimd_gemm_ptq1_0`.
        pub fn laiath_esimd_gemm_ptq1_0_ex(packed: *const u8, input_f32: *const f32, output_f32: *mut f32, m: i32, n: i32, k: i32, flags: i32) -> i32;
    }
}

#[cfg(not(feature = "sycl"))]
#[allow(dead_code)]
mod raw {}

        /// Dense matrix multiply: C[M,N] = A[M,K] x B[K,N]
#[cfg(feature = "sycl")]
#[inline]
#[allow(non_snake_case, clippy::too_many_arguments)]
pub unsafe fn laiath_onednn_matmul(a: *const f32, b: *const f32, c: *mut f32, m: i32, k: i32, n: i32) -> i32 {
    if !crate::trace::enabled() {
        return unsafe { raw::laiath_onednn_matmul(a, b, c, m, k, n) };
    }
    let t0 = crate::trace::now_ns();
    let rc = unsafe { raw::laiath_onednn_matmul(a, b, c, m, k, n) };
    crate::trace::sync_if_enabled();
    let dur = crate::trace::now_ns() - t0;
    let shape = format!("m={m} k={k} n={n}");
    crate::trace::record("laiath_onednn_matmul", "f32", "f32", &shape, t0, dur);
    rc
}

        /// BF16 batched matmul: C[B,M,N] = A[B,M,K] x B[B,K,N]
        ///
        /// Batch dim is typically n_heads for attention. A/B BF16, C F32.
#[cfg(feature = "sycl")]
#[inline]
#[allow(non_snake_case, clippy::too_many_arguments)]
pub unsafe fn laiath_onednn_matmul_bf16_batched(a_bf16: *const u16, b_bf16: *const u16, c: *mut f32, batch: i32, m: i32, k: i32, n: i32) -> i32 {
    if !crate::trace::enabled() {
        return unsafe { raw::laiath_onednn_matmul_bf16_batched(a_bf16, b_bf16, c, batch, m, k, n) };
    }
    let t0 = crate::trace::now_ns();
    let rc = unsafe { raw::laiath_onednn_matmul_bf16_batched(a_bf16, b_bf16, c, batch, m, k, n) };
    crate::trace::sync_if_enabled();
    let dur = crate::trace::now_ns() - t0;
    let shape = format!("batch={batch} m={m} k={k} n={n}");
    crate::trace::record("laiath_onednn_matmul_bf16_batched", "u16", "f32", &shape, t0, dur);
    rc
}

        /// BF16 batched `A @ B^T`: B is stored as `[batch, N, K]` but treated as
        /// `[batch, K, N]` inside the matmul (stride trick). C is F32.
        ///
        /// Use case: Q @ K^T where K is cached row-major per head as `[kv_len,
        /// head_dim]`; `batch=n_heads, M=q_len, K=head_dim, N=kv_len` produces
        /// per-head scores in one dispatch.
#[cfg(feature = "sycl")]
#[inline]
#[allow(non_snake_case, clippy::too_many_arguments)]
pub unsafe fn laiath_onednn_matmul_bf16_batched_bt(a_bf16: *const u16, b_bf16: *const u16, c: *mut f32, batch: i32, m: i32, k: i32, n: i32) -> i32 {
    if !crate::trace::enabled() {
        return unsafe { raw::laiath_onednn_matmul_bf16_batched_bt(a_bf16, b_bf16, c, batch, m, k, n) };
    }
    let t0 = crate::trace::now_ns();
    let rc = unsafe { raw::laiath_onednn_matmul_bf16_batched_bt(a_bf16, b_bf16, c, batch, m, k, n) };
    crate::trace::sync_if_enabled();
    let dur = crate::trace::now_ns() - t0;
    let shape = format!("batch={batch} m={m} k={k} n={n}");
    crate::trace::record("laiath_onednn_matmul_bf16_batched_bt", "u16", "f32", &shape, t0, dur);
    rc
}

/// Bit-reproducible sibling of [`laiath_onednn_matmul_bf16_batched_bt`]. See
/// the `raw` declaration for when to prefer it.
#[cfg(feature = "sycl")]
#[inline]
#[allow(non_snake_case, clippy::too_many_arguments)]
pub unsafe fn laiath_onednn_matmul_bf16_batched_bt_det(a_bf16: *const u16, b_bf16: *const u16, c: *mut f32, batch: i32, m: i32, k: i32, n: i32) -> i32 {
    if !crate::trace::enabled() {
        return unsafe { raw::laiath_onednn_matmul_bf16_batched_bt_det(a_bf16, b_bf16, c, batch, m, k, n) };
    }
    let t0 = crate::trace::now_ns();
    let rc = unsafe { raw::laiath_onednn_matmul_bf16_batched_bt_det(a_bf16, b_bf16, c, batch, m, k, n) };
    crate::trace::sync_if_enabled();
    let dur = crate::trace::now_ns() - t0;
    let shape = format!("batch={batch} m={m} k={k} n={n}");
    crate::trace::record("laiath_onednn_matmul_bf16_batched_bt_det", "u16", "f32", &shape, t0, dur);
    rc
}

        /// BF16 dense matmul with B in LAIATH-native `[N, K]` row-major
        /// (logical `[K, N]` via `format_tag::ba`). C is F32.
        ///
        /// Use case: prefill MoE-router gate (`gate_inp` [n_experts, hidden])
        /// and GDN α/β (`ssm_alpha`/`ssm_beta` [n_v_heads, hidden]) where
        /// the weight matrix is stored as `[out_features, in_features]`
        /// row-major — same layout consumed by the per-row matvec kernels.
#[cfg(feature = "sycl")]
#[inline]
#[allow(non_snake_case, clippy::too_many_arguments)]
pub unsafe fn laiath_onednn_matmul_bf16_bt(a_bf16: *const u16, b_bf16: *const u16, c_f32: *mut f32, m: i32, k: i32, n: i32) -> i32 {
    if !crate::trace::enabled() {
        return unsafe { raw::laiath_onednn_matmul_bf16_bt(a_bf16, b_bf16, c_f32, m, k, n) };
    }
    let t0 = crate::trace::now_ns();
    let rc = unsafe { raw::laiath_onednn_matmul_bf16_bt(a_bf16, b_bf16, c_f32, m, k, n) };
    crate::trace::sync_if_enabled();
    let dur = crate::trace::now_ns() - t0;
    let shape = format!("m={m} k={k} n={n}");
    crate::trace::record("laiath_onednn_matmul_bf16_bt", "u16", "f32", &shape, t0, dur);
    rc
}

        /// f32-input variant of `laiath_onednn_matmul_bf16_bt`: stages input
        /// `f32 → bf16` into a private device scratch before dispatching the
        /// bf16 GEMM. Lossless when the input is already bf16-round-tripped
        /// (LAIATH_BF16_ACT=1).
#[cfg(feature = "sycl")]
#[inline]
#[allow(non_snake_case, clippy::too_many_arguments)]
pub unsafe fn laiath_onednn_matmul_bf16_bt_f32in(a_f32: *const f32, b_bf16: *const u16, c_f32: *mut f32, m: i32, k: i32, n: i32) -> i32 {
    if !crate::trace::enabled() {
        return unsafe { raw::laiath_onednn_matmul_bf16_bt_f32in(a_f32, b_bf16, c_f32, m, k, n) };
    }
    let t0 = crate::trace::now_ns();
    let rc = unsafe { raw::laiath_onednn_matmul_bf16_bt_f32in(a_f32, b_bf16, c_f32, m, k, n) };
    crate::trace::sync_if_enabled();
    let dur = crate::trace::now_ns() - t0;
    let shape = format!("m={m} k={k} n={n}");
    crate::trace::record("laiath_onednn_matmul_bf16_bt_f32in", "f32", "f32", &shape, t0, dur);
    rc
}

        /// bf16-OUTPUT sibling of `laiath_onednn_matmul_bf16_bt_f32in`: same
        /// f32→bf16 input staging and B layout, but C is bf16 (RTE-truncated
        /// once at the final store). Used by the ViT FFN-up / QKV projections
        /// to keep the large `[P,4304]`/`[P,3456]` intermediates at bf16 width.
#[cfg(feature = "sycl")]
#[inline]
#[allow(non_snake_case, clippy::too_many_arguments)]
pub unsafe fn laiath_onednn_matmul_bf16_bt_f32in_bf16out(a_f32: *const f32, b_bf16: *const u16, c_bf16: *mut u16, m: i32, k: i32, n: i32) -> i32 {
    if !crate::trace::enabled() {
        return unsafe { raw::laiath_onednn_matmul_bf16_bt_f32in_bf16out(a_f32, b_bf16, c_bf16, m, k, n) };
    }
    let t0 = crate::trace::now_ns();
    let rc = unsafe { raw::laiath_onednn_matmul_bf16_bt_f32in_bf16out(a_f32, b_bf16, c_bf16, m, k, n) };
    crate::trace::sync_if_enabled();
    let dur = crate::trace::now_ns() - t0;
    let shape = format!("m={m} k={k} n={n}");
    crate::trace::record("laiath_onednn_matmul_bf16_bt_f32in_bf16out", "f32", "bf16", &shape, t0, dur);
    rc
}

        /// Clean up oneDNN engine/stream state.
#[cfg(feature = "sycl")]
#[inline]
#[allow(non_snake_case, clippy::too_many_arguments)]
pub unsafe fn laiath_onednn_shutdown() {
    if !crate::trace::enabled() {
        return unsafe { raw::laiath_onednn_shutdown() };
    }
    let t0 = crate::trace::now_ns();
    let rc = unsafe { raw::laiath_onednn_shutdown() };
    crate::trace::sync_if_enabled();
    let dur = crate::trace::now_ns() - t0;
    let shape = String::new();
    crate::trace::record("laiath_onednn_shutdown", "", "", &shape, t0, dur);
    rc
}

/// PTQ1_0 (dtype 143) prefill GEMM (K2), f32 in / f32 out, on-disk block layout.
#[cfg(feature = "sycl")]
#[inline]
#[allow(non_snake_case, clippy::too_many_arguments)]
pub unsafe fn laiath_esimd_gemm_ptq1_0(packed: *const u8, input_f32: *const f32, output_f32: *mut f32, m: i32, n: i32, k: i32) -> i32 {
    if !crate::trace::enabled() {
        return unsafe { raw::laiath_esimd_gemm_ptq1_0(packed, input_f32, output_f32, m, n, k) };
    }
    let t0 = crate::trace::now_ns();
    let rc = unsafe { raw::laiath_esimd_gemm_ptq1_0(packed, input_f32, output_f32, m, n, k) };
    crate::trace::sync_if_enabled();
    let dur = crate::trace::now_ns() - t0;
    let shape = format!("m={m} n={n} k={k}");
    crate::trace::record("laiath_esimd_gemm_ptq1_0", "u8,f32", "f32", &shape, t0, dur);
    rc
}

/// Non-sycl stub: always reports failure.
#[cfg(not(feature = "sycl"))]
#[allow(non_snake_case, clippy::too_many_arguments)]
pub unsafe fn laiath_esimd_gemm_ptq1_0(_packed: *const u8, _input_f32: *const f32, _output_f32: *mut f32, _m: i32, _n: i32, _k: i32) -> i32 {
    -1
}

/// PTQ1_0 prefill GEMM (K2) with flags (bit0 = reuse the previous bf16 X stage, see raw decl).
#[cfg(feature = "sycl")]
#[inline]
#[allow(non_snake_case, clippy::too_many_arguments)]
pub unsafe fn laiath_esimd_gemm_ptq1_0_ex(packed: *const u8, input_f32: *const f32, output_f32: *mut f32, m: i32, n: i32, k: i32, flags: i32) -> i32 {
    if !crate::trace::enabled() {
        return unsafe { raw::laiath_esimd_gemm_ptq1_0_ex(packed, input_f32, output_f32, m, n, k, flags) };
    }
    let t0 = crate::trace::now_ns();
    let rc = unsafe { raw::laiath_esimd_gemm_ptq1_0_ex(packed, input_f32, output_f32, m, n, k, flags) };
    crate::trace::sync_if_enabled();
    let dur = crate::trace::now_ns() - t0;
    let shape = format!("m={m} n={n} k={k} flags={flags}");
    crate::trace::record("laiath_esimd_gemm_ptq1_0_ex", "u8,f32", "f32", &shape, t0, dur);
    rc
}

/// Non-sycl stub: always reports failure.
#[cfg(not(feature = "sycl"))]
#[allow(non_snake_case, clippy::too_many_arguments)]
pub unsafe fn laiath_esimd_gemm_ptq1_0_ex(_packed: *const u8, _input_f32: *const f32, _output_f32: *mut f32, _m: i32, _n: i32, _k: i32, _flags: i32) -> i32 {
    -1
}

// @laiath-trace-END

// =============================================================================
//  Prefill-GEMM quant (M > 64 path) — manual FFI, untraced.
//  Implementation: crates/laiath-kernels/sycl/prefill_gemm_quant.cpp
//  ULT:            tests_ult/prefill_gemm/ult_dense_prefill.cpp
// =============================================================================
#[cfg(feature = "sycl")]
unsafe extern "C" {
    /// FIX 1/2: pre-reserve the prefill-GEMM staging + oneDNN user-scratchpad
    /// arenas ONCE at engine init, before any bf16-donor shrink fragments the
    /// USM heap. Removes the mid-prefill free-then-bigger-malloc realloc that
    /// fails under fragmentation (UR_RESULT_ERROR_OUT_OF_RESOURCES).
    /// `max_dnnl_scratch_bytes` may be 0 (arena grows lazily on first GEMM).
    /// Returns 0 ok, -1 on alloc failure.
    pub fn laiath_pgq_scratch_reserve(
        max_staging_bytes: usize, max_dnnl_scratch_bytes: usize,
    ) -> i32;
    /// M-bucketing prewarm (kernel/gemma4-prefill-scale-cache): forces
    /// construction (not execution) of the oneDNN primitive-desc/primitive
    /// cache entry for `(fmt, M, K, N, GS)`, so a later real dense-GEMM call
    /// at the same bucketed M is a cache hit instead of paying the
    /// primitive-descriptor rebuild cost. `fmt` is a `PgqFmt` enum value
    /// (0=PGQ_BF16_BF16, 1=PGQ_BF16_U4_SZ, 2=PGQ_BF16_S8_SCALE, ... see
    /// `prefill_gemm_quant.cpp`). Returns 0 on success, nonzero on failure
    /// (non-fatal — caller should log and continue).
    pub fn laiath_pgq_prewarm(fmt: i32, m: i32, k: i32, n: i32, gs: i32) -> i32;
    /// Shared pgq staging arena block of >= `need` bytes (bumps the arena
    /// generation). Valid until the next pgq arena user. Null on failure.
    pub fn laiath_pgq_staging_scratch(need: usize) -> *mut u8;
    /// Current pgq staging arena generation.
    pub fn laiath_pgq_staging_generation() -> u64;
    /// 12-10 S1 item C (LGRF DLL): 1 iff `laiath_esimd_gemm_ptq1_0_ex` takes the
    /// LGRF path that stages bf16 X for this shape (alignment not checked).
    pub fn laiath_esimd_gemm_ptq1_0_lgrf_shape(m: i32, n: i32, k: i32) -> i32;
    /// 12-10 S1 item C (LGRF DLL): seed the X-stage record with a bf16 copy of
    /// `input_f32[0..m*k)` a producer kernel wrote into arena block `xb` at
    /// arena generation `arena_gen`; a following `_ex(flags bit0)` on the same
    /// (input, m, k) skips its stage while the generation is unchanged.
    pub fn laiath_esimd_gemm_ptq1_0_seed_x(input_f32: *const f32, m: i32, k: i32, xb: *mut u8, arena_gen: u64);
    /// C-DET (multi-card KD2): force (`on != 0`) the deterministic dense-prefill oneDNN kernel process-wide, read
    /// before the `LAIATH_PREFILL_ONEDNN_DETERMINISTIC` env switch. Call before the first prefill GEMM; never
    /// called on the single-card path.
    pub fn laiath_set_prefill_onednn_deterministic(on: i32);
    /// C-DET read-back: 1 when the deterministic-path check is on (forced, or the env switch, which is on unless
    /// `LAIATH_PREFILL_ONEDNN_DETERMINISTIC` is "0" / "off": issue 301), else 0 (RT-57 `MC-ENV det=`).
    pub fn laiath_get_prefill_onednn_deterministic() -> i32;
    pub fn laiath_onednn_prefill_dense_q4_0(
        scales_fp16: *const u16, qs: *const u8,
        input_bf16: *const u16, output_f32: *mut f32,
        m: i32, n: i32, k: i32,
    ) -> i32;
    pub fn laiath_onednn_prefill_dense_q4_0_f32in(
        scales_fp16: *const u16, qs: *const u8,
        input_f32: *const f32, output_f32: *mut f32,
        m: i32, n: i32, k: i32,
    ) -> i32;
    pub fn laiath_onednn_prefill_dense_q4_k(
        d: *const u16, dmin: *const u16,
        scales: *const u8, qs: *const u8,
        input_bf16: *const u16, output_f32: *mut f32,
        m: i32, n: i32, k: i32,
    ) -> i32;
    // f32-input variant — stages the input into bf16 scratch inside the FFI
    // so the LAIATH f32 prefill dispatch path (quant_matvec_batched_soa_kq)
    // can call it without changing its signature.
    pub fn laiath_onednn_prefill_dense_q4_k_f32in(
        d: *const u16, dmin: *const u16,
        scales: *const u8, qs: *const u8,
        input_f32: *const f32, output_f32: *mut f32,
        m: i32, n: i32, k: i32,
    ) -> i32;
    pub fn laiath_onednn_prefill_dense_q5_k_f32in(
        d: *const u16, dmin: *const u16,
        scales: *const u8, qh: *const u8, qs: *const u8,
        input_f32: *const f32, output_f32: *mut f32,
        m: i32, n: i32, k: i32,
    ) -> i32;
    pub fn laiath_onednn_prefill_dense_q6_k_f32in(
        ql: *const u8, qh: *const u8,
        scales_i8: *const i8, d: *const u16,
        input_f32: *const f32, output_f32: *mut f32,
        m: i32, n: i32, k: i32,
        grain: i32,
    ) -> i32;
    pub fn laiath_onednn_prefill_dense_q8_0_f32in(
        scales_fp16: *const u16, values_i8: *const i8,
        input_f32: *const f32, output_f32: *mut f32,
        m: i32, n: i32, k: i32,
        grain: i32,
    ) -> i32;
    pub fn laiath_onednn_prefill_dense_q5_k(
        d: *const u16, dmin: *const u16,
        scales: *const u8, qh: *const u8, qs: *const u8,
        input_bf16: *const u16, output_f32: *mut f32,
        m: i32, n: i32, k: i32,
    ) -> i32;
    pub fn laiath_onednn_prefill_dense_q6_k(
        ql: *const u8, qh: *const u8,
        scales_i8: *const i8, d: *const u16,
        input_bf16: *const u16, output_f32: *mut f32,
        m: i32, n: i32, k: i32,
        grain: i32,
    ) -> i32;
    // MoE per-expert Option A oneDNN arm (nt > 64 per-expert path).
    // bf16 in, bf16 out. Weights pre-offset to the per-expert slice by the caller.
    // Scratch-buffer + primitive-cache semantics match the dense FFIs.
    pub fn laiath_onednn_moe_expert_q4_0_bf16io(
        scales_fp16: *const u16, qs: *const u8,
        input_bf16: *const u16, output_bf16: *mut u16,
        nt: i32, n: i32, k: i32,
    ) -> i32;
    pub fn laiath_onednn_moe_expert_q4_k_bf16io(
        d: *const u16, dmin: *const u16,
        scales: *const u8, qs: *const u8,
        input_bf16: *const u16, output_bf16: *mut u16,
        nt: i32, n: i32, k: i32,
    ) -> i32;
    pub fn laiath_onednn_moe_expert_q5_k_bf16io(
        d: *const u16, dmin: *const u16,
        scales: *const u8, qh: *const u8, qs: *const u8,
        input_bf16: *const u16, output_bf16: *mut u16,
        nt: i32, n: i32, k: i32,
    ) -> i32;
    pub fn laiath_onednn_moe_expert_q6_k_bf16io(
        ql: *const u8, qh: *const u8,
        scales_i8: *const i8, d: *const u16,
        input_bf16: *const u16, output_bf16: *mut u16,
        nt: i32, n: i32, k: i32,
    ) -> i32;
    pub fn laiath_onednn_moe_expert_q8_0_bf16io(
        scales_fp16: *const u16, values_i8: *const i8,
        input_bf16: *const u16, output_bf16: *mut u16,
        nt: i32, n: i32, k: i32,
    ) -> i32;
    /// Q5_1 per-expert MoE matmul (Gemma 4 down projection, layers 0..28).
    /// Dequant Q5_1 → bf16 weight scratch, then bf16×bf16 → bf16 out.
    pub fn laiath_onednn_moe_expert_q5_1_bf16io(
        d: *const u16, m: *const u16,
        qh: *const u8, qs: *const u8,
        input_bf16: *const u16, output_bf16: *mut u16,
        nt: i32, n: i32, k: i32,
    ) -> i32;
    /// R97n: MoE per-expert bf16×bf16 matmul with PRE-DEQUANTED weight.
    /// Companion to `laiath_dequant_q[4|5]k_to_bf16_grouped`.
    pub fn laiath_onednn_moe_expert_bf16_predequanted(
        weight_bf16: *const u16,
        input_bf16: *const u16,
        output_bf16: *mut u16,
        nt: i32, n: i32, k: i32,
    ) -> i32;
    /// R97k: grouped Q4_K dequant. All array pointers must be device USM.
    pub fn laiath_dequant_q4k_to_bf16_grouped(
        d_arr:    *const *const u16,  // fp16
        dmin_arr: *const *const u16,
        sc_arr:   *const *const u8,
        qs_arr:   *const *const u8,
        out_arr:  *const *mut u16,    // bf16
        n_experts: i32, n: i32, k: i32,
    ) -> i32;
    /// R97k: grouped Q5_K dequant.
    pub fn laiath_dequant_q5k_to_bf16_grouped(
        d_arr:    *const *const u16,
        dmin_arr: *const *const u16,
        sc_arr:   *const *const u8,
        qh_arr:   *const *const u8,
        qs_arr:   *const *const u8,
        out_arr:  *const *mut u16,
        n_experts: i32, n: i32, k: i32,
    ) -> i32;
    /// Single-tensor Q6_K → bf16 dequant. SOA planes, per 256-element
    /// super-block: `ql` 128 B, `qh` 64 B, `scales_i8` 16 × i8 (signed, no
    /// dmin), `d` 1 × fp16 — i.e. the output of `split_q6k_to_soa`. `out` is
    /// `[n, k]` bf16. `k` must be a multiple of 256. All pointers device USM;
    /// the launch is NOT synchronized — caller must `gpu.sync()` before
    /// reading `out`.
    pub fn laiath_dequant_q6k_to_bf16(
        ql: *const u8, qh: *const u8,
        scales_i8: *const i8, d: *const u16,  // fp16
        out: *mut u16,                        // bf16
        n: i32, k: i32,
    ) -> i32;
    /// qwen4moe shared-expert down with the gate fused: `dst[m, n] += row_scale[m] * (in_bf16 . W^T)[m, n]`,
    /// W Q8_0 SOA dequantised to bf16, oneDNN binary_mul + sum post-ops. -5: WOQ arm or K % 256 != 0.
    /// qwen4moe HC down: KG-way split-K deterministic bf16 matmul, partials f32 [KG, M, N] (A [M,K], W [N,K]).
    pub fn laiath_onednn_matmul_bf16_bt_splitk_det(
        a_bf16: *const u16, w_bf16: *const u16, partials: *mut f32, m: i32, k: i32, n: i32, kg: i32,
    ) -> i32;
    pub fn laiath_onednn_prefill_dense_q8_0_rowscale_acc(
        scales_fp16: *const u16, values_i8: *const i8,
        input_bf16: *const u16, dst_f32: *mut f32, row_scale: *const f32,
        m: i32, n: i32, k: i32,
    ) -> i32;
    /// q4m-dec-H4 (LAIATH_H_MOE_DEFER): `laiath_onednn_prefill_dense_q8_0_rowscale_acc` without the sum post-op
    /// (`dst = row_scale * GEMM`); the sum form on dst = C equals fl(C + this) bit for bit. -5 as the acc form.
    pub fn laiath_onednn_prefill_dense_q8_0_rowscale_set(
        scales_fp16: *const u16, values_i8: *const i8,
        input_bf16: *const u16, dst_f32: *mut f32, row_scale: *const f32,
        m: i32, n: i32, k: i32,
    ) -> i32;
    /// qwen4moe prefill: two Q8_0 SOA projections (same N x K) of one bf16 input as one batched oneDNN matmul;
    /// out1 - out0 (f32 elements) is the dst batch stride, >= m * n. Bit-identical to two
    /// laiath_onednn_prefill_dense_q8_0 calls (grain 0). -5: not applicable (caller keeps the single calls).
    pub fn laiath_onednn_prefill_dense_q8_0_pair(
        scales0_fp16: *const u16, values0_i8: *const i8, scales1_fp16: *const u16, values1_i8: *const i8,
        input_bf16: *const u16, out0_f32: *mut f32, out1_f32: *mut f32,
        m: i32, n: i32, k: i32,
    ) -> i32;
    pub fn laiath_onednn_prefill_dense_q8_0(
        scales_fp16: *const u16, values_i8: *const i8,
        input_bf16: *const u16, output_f32: *mut f32,
        m: i32, n: i32, k: i32,
        grain: i32,
    ) -> i32;

    // BF16-OUTPUT prefill-dense variants. Identical math to the f32-out
    // siblings (oneDNN bf16×bf16 accumulates in f32 internally); dst_md=bf16
    // truncates the f32 accumulator to bf16 RTE ONCE at the final store —
    // bit-equivalent to f32-out + one sync_to_bf16. Used by the prefill GDN
    // donor-bf16 path so projection outputs are written at bf16 width.
    pub fn laiath_onednn_prefill_dense_q4_k_bf16out(
        d: *const u16, dmin: *const u16,
        scales: *const u8, qs: *const u8,
        input_bf16: *const u16, output_bf16: *mut u16,
        m: i32, n: i32, k: i32,
    ) -> i32;
    pub fn laiath_onednn_prefill_dense_q5_k_bf16out(
        d: *const u16, dmin: *const u16,
        scales: *const u8, qh: *const u8, qs: *const u8,
        input_bf16: *const u16, output_bf16: *mut u16,
        m: i32, n: i32, k: i32,
    ) -> i32;
    pub fn laiath_onednn_prefill_dense_q6_k_bf16out(
        ql: *const u8, qh: *const u8,
        scales_i8: *const i8, d: *const u16,
        input_bf16: *const u16, output_bf16: *mut u16,
        m: i32, n: i32, k: i32,
    ) -> i32;
    pub fn laiath_onednn_prefill_dense_q8_0_bf16out(
        scales_fp16: *const u16, values_i8: *const i8,
        input_bf16: *const u16, output_bf16: *mut u16,
        m: i32, n: i32, k: i32,
    ) -> i32;
    pub fn laiath_pgq_clear_scale_cache();
    /// Test hook: scale-transpose buffers currently allocated (cached + pooled).
    pub fn laiath_pgq_scale_cache_live_buffers() -> i64;
}
