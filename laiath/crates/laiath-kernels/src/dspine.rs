// Copyright (C) 2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0

//! DSpine bridge / table / refinement FFI (`sycl/dspine_bridge.cpp`, task
//! 11-09-dspine-qwen38-27b-s2 kernel item KB).
//!
//! Contract (layouts, rounding points, limits, tolerances):
//! `.laiath/tasks/11-09-dspine-qwen38-27b-s2-quality/kernel/KB-design.md`.
//! Oracle: `laiath-engine-base/src/spec_decode/dspine_ref.rs`.
//!
//! Every call is enqueued on the shared in-order queue and returns without a
//! host sync; device pointers are USM. Return codes: 0 ok, -1 rejected
//! arguments, -2/-3 exception, -4 an inner oneDNN / convert call failed.

/// Candidates per proposal row the refinement scorer is compiled for
/// (`dflash.selector_top_k` = DSpine `head_topk`).
pub const DSPINE_REFINE_K: usize = 16;

/// GGUF dtype ids accepted as the codebook dtype.
pub const DSPINE_CODEBOOK_Q4K: i32 = 12;
pub const DSPINE_CODEBOOK_BF16: i32 = 30;

#[cfg(feature = "sycl")]
mod raw {
    unsafe extern "C" {
        pub fn laiath_dspine_codebook_rows_bf16(
            codebook: *const u8, dtype: i32, row_start: i32, n_rows: i32, c: i32, scale: f32,
            out: *mut u16,
        ) -> i32;
        pub fn laiath_dspine_bridge_scratch_bytes(t: i32, h: i32, c: i32, r: i32) -> usize;
        pub fn laiath_dspine_bridge_write(
            x: *const f32, read_w: *const u16, anchor_code: *const u16, packed_w: *const u16,
            gate_b: *const f32, write_w: *const u16, next_norm_w: *const f32,
            next_eps: f32, bridge_eps: f32, t: i32, h: i32, c: i32, r: i32,
            raw_out: *mut f32, rms_out: *mut f32, packed_out: *mut f32, out_resid: *mut f32,
            normed_bf16: *mut u16, scratch: *mut u8,
        ) -> i32;
        pub fn laiath_dspine_tables_scratch_bytes(chunk: i32, h: i32, c: i32, r: i32) -> usize;
        pub fn laiath_dspine_build_tables(
            head_ql: *const u8, head_qh: *const u8, head_scales: *const i8, head_d: *const u16,
            norm_w: *const f32, write_last: *const u16, pv_w: *const u16,
            codebook: *const u8, codebook_dtype: i32,
            v: i32, h: i32, c: i32, r: i32, chunk: i32,
            tg_out: *mut u16, tsv_out: *mut u16, scratch: *mut u8,
        ) -> i32;
        pub fn laiath_dspine_refine_idx(
            raw: *const f32, rms: *const f32, packed: *const f32, t: i32,
            cand: *const i32, anchor: i32,
            head_ql: *const u8, head_qh: *const u8, head_scales: *const i8, head_d: *const u16,
            norm_w: *const f32, tg: *const u16, tsv: *const u16, gate_b: *const f32,
            h: i32, r: i32, v: i32, idx_out: *mut i32, score_out: *mut f32,
        ) -> i32;
        pub fn laiath_dspine_codebook_gather_bf16(
            codebook: *const u8, dtype: i32, ids: *const i32, n: i32, v: i32, c: i32, scale: f32,
            out: *mut u16,
        ) -> i32;
        pub fn laiath_dspine_bridge_write_n(
            x: *const f32, read_w: *const u16, anchor_codes: *const u16, packed_w: *const u16,
            gate_b: *const f32, write_w: *const u16, next_norm_w: *const f32,
            next_eps: f32, bridge_eps: f32, n: i32, t: i32, h: i32, c: i32, r: i32,
            raw_out: *mut f32, rms_out: *mut f32, packed_out: *mut f32, out_resid: *mut f32,
            normed_bf16: *mut u16, scratch: *mut u8,
        ) -> i32;
        pub fn laiath_dspine_refine_idx_n(
            raw: *const f32, rms: *const f32, packed: *const f32, n: i32, t: i32,
            cand: *const i32, anchors: *const i32,
            head_ql: *const u8, head_qh: *const u8, head_scales: *const i8, head_d: *const u16,
            norm_w: *const f32, tg: *const u16, tsv: *const u16, gate_b: *const f32,
            h: i32, r: i32, v: i32, idx_out: *mut i32, score_out: *mut f32,
        ) -> i32;
    }
}

/// Kernel-trace wrapper (`LAIATH_TRACE_KERNELS=1`, `trace.rs`): one event per
/// FFI call, as the attention entries record (`attention.rs`).
#[cfg(feature = "sycl")]
#[inline]
fn traced(name: &'static str, shape: impl FnOnce() -> String, call: impl FnOnce() -> i32) -> i32 {
    if !crate::trace::enabled() {
        return call();
    }
    let t0 = crate::trace::now_ns();
    let rc = call();
    crate::trace::sync_if_enabled();
    let dur = crate::trace::now_ns() - t0;
    crate::trace::record(name, "f32", "f32", &shape(), t0, dur);
    rc
}

/// S3 KF: `out[i, :] = bf16(scale * dequant(codebook row ids[i]))`, `[n, c]`;
/// `ids` device `[n]` (one anchor per co-batched session). An id outside
/// `[0, v)` writes bf16 NaN rows instead of reading out of bounds.
///
/// # Safety
/// Device USM pointers; `ids` holds `n` i32, `out` holds `n * c` u16.
#[cfg(feature = "sycl")]
#[allow(clippy::too_many_arguments)]
pub unsafe fn laiath_dspine_codebook_gather_bf16(
    codebook: *const u8, dtype: i32, ids: *const i32, n: i32, v: i32, c: i32, scale: f32, out: *mut u16,
) -> i32 {
    traced("laiath_dspine_codebook_gather_bf16", || format!("n={n} c={c}"), || unsafe {
        raw::laiath_dspine_codebook_gather_bf16(codebook, dtype, ids, n, v, c, scale, out)
    })
}

/// S3 KF: one bridge write over `n` co-batched sessions of `t` rows each
/// (KF-design.md section 2). Rows are session-major (`row = s*t + i`); every
/// `[rows, .]` buffer is `[n*t, .]`; `anchor_codes` is `[n, c]`; `scratch` >=
/// `laiath_dspine_bridge_scratch_bytes(n*t, h, c, r)`. `n = 1` equals
/// `laiath_dspine_bridge_write` bit for bit (same code path).
///
/// # Safety
/// Device USM pointers sized as above; only `x == out_resid` may alias.
#[cfg(feature = "sycl")]
#[allow(clippy::too_many_arguments)]
pub unsafe fn laiath_dspine_bridge_write_n(
    x: *const f32, read_w: *const u16, anchor_codes: *const u16, packed_w: *const u16,
    gate_b: *const f32, write_w: *const u16, next_norm_w: *const f32,
    next_eps: f32, bridge_eps: f32, n: i32, t: i32, h: i32, c: i32, r: i32,
    raw_out: *mut f32, rms_out: *mut f32, packed_out: *mut f32, out_resid: *mut f32,
    normed_bf16: *mut u16, scratch: *mut u8,
) -> i32 {
    traced("laiath_dspine_bridge_write_n", || format!("n={n} t={t} h={h} c={c} r={r}"), || unsafe {
        raw::laiath_dspine_bridge_write_n(
            x, read_w, anchor_codes, packed_w, gate_b, write_w, next_norm_w, next_eps, bridge_eps,
            n, t, h, c, r, raw_out, rms_out, packed_out, out_resid, normed_bf16, scratch,
        )
    })
}

/// S3 KF: refinement scores + per-sender argmax over `n` co-batched sessions
/// in one launch (KF-design.md section 3). Stash = the session-major
/// `laiath_dspine_bridge_write_n` output (`[n*t, h]`, `[n*t]`, `[n*t, 3r]`);
/// `cand` / `idx_out` `[n*(t-1), 16]` (session s rows `s*(t-1)..`), each cand
/// row ascending by token id; `anchors` device `[n]`; `score_out`
/// `[n*(t-1), 16, 16]` or null. `n = 1` equals `laiath_dspine_refine_idx` bit
/// for bit. The host chain runs per session over its `t-1` idx rows.
/// `v` = rows of `tg` / `tsv` / the head (vocab, `> 0`): ids outside `[0, v)`
/// score -inf and are never read (KF-OOB-1).
///
/// # Safety
/// Device USM pointers sized as above.
#[cfg(feature = "sycl")]
#[allow(clippy::too_many_arguments)]
pub unsafe fn laiath_dspine_refine_idx_n(
    raw: *const f32, rms: *const f32, packed: *const f32, n: i32, t: i32,
    cand: *const i32, anchors: *const i32,
    head_ql: *const u8, head_qh: *const u8, head_scales: *const i8, head_d: *const u16,
    norm_w: *const f32, tg: *const u16, tsv: *const u16, gate_b: *const f32,
    h: i32, r: i32, v: i32, idx_out: *mut i32, score_out: *mut f32,
) -> i32 {
    traced("laiath_dspine_refine_idx_n", || format!("n={n} t={t} h={h} r={r} v={v}"), || unsafe {
        raw::laiath_dspine_refine_idx_n(
            raw, rms, packed, n, t, cand, anchors, head_ql, head_qh, head_scales, head_d, norm_w,
            tg, tsv, gate_b, h, r, v, idx_out, score_out,
        )
    })
}

/// `out[i, :] = bf16(scale * dequant(codebook row row_start + i))`, `[n_rows, c]`.
/// `dtype` 12 = Q4_K AOS blocks, 30 = BF16 `[V, c]`. Anchor code of a round:
/// `(anchor, 1, scale = sqrt(c))`; layout read-back: `scale = 1.0`.
///
/// # Safety
/// Device USM pointers; `out` holds `n_rows * c` u16; rows in range.
#[cfg(feature = "sycl")]
#[allow(clippy::too_many_arguments)]
pub unsafe fn laiath_dspine_codebook_rows_bf16(
    codebook: *const u8, dtype: i32, row_start: i32, n_rows: i32, c: i32, scale: f32, out: *mut u16,
) -> i32 {
    raw::laiath_dspine_codebook_rows_bf16(codebook, dtype, row_start, n_rows, c, scale, out)
}

/// Device scratch bytes `laiath_dspine_bridge_write` needs for `(t, h, c, r)`.
#[cfg(feature = "sycl")]
pub fn laiath_dspine_bridge_scratch_bytes(t: i32, h: i32, c: i32, r: i32) -> usize {
    unsafe { raw::laiath_dspine_bridge_scratch_bytes(t, h, c, r) }
}

/// One DSpine bridge write after a draft layer (KB-design.md section 2).
///
/// # Safety
/// Device USM pointers sized per the design doc; only `x == out_resid` may alias.
#[cfg(feature = "sycl")]
#[allow(clippy::too_many_arguments)]
pub unsafe fn laiath_dspine_bridge_write(
    x: *const f32, read_w: *const u16, anchor_code: *const u16, packed_w: *const u16,
    gate_b: *const f32, write_w: *const u16, next_norm_w: *const f32,
    next_eps: f32, bridge_eps: f32, t: i32, h: i32, c: i32, r: i32,
    raw_out: *mut f32, rms_out: *mut f32, packed_out: *mut f32, out_resid: *mut f32,
    normed_bf16: *mut u16, scratch: *mut u8,
) -> i32 {
    raw::laiath_dspine_bridge_write(
        x, read_w, anchor_code, packed_w, gate_b, write_w, next_norm_w, next_eps, bridge_eps,
        t, h, c, r, raw_out, rms_out, packed_out, out_resid, normed_bf16, scratch,
    )
}

/// Device scratch bytes `laiath_dspine_build_tables` needs for `(chunk, h, c, r)`.
#[cfg(feature = "sycl")]
pub fn laiath_dspine_tables_scratch_bytes(chunk: i32, h: i32, c: i32, r: i32) -> usize {
    unsafe { raw::laiath_dspine_tables_scratch_bytes(chunk, h, c, r) }
}

/// Build `TG [v, r]` and `TSV [v, 2r]` (bf16) from the target Q6_K head (SOA)
/// and the draft codebook (KB-design.md section 3). Caller syncs after.
///
/// # Safety
/// Device USM pointers; `tg_out` / `tsv_out` hold `v*r` / `v*2r` u16.
#[cfg(feature = "sycl")]
#[allow(clippy::too_many_arguments)]
pub unsafe fn laiath_dspine_build_tables(
    head_ql: *const u8, head_qh: *const u8, head_scales: *const i8, head_d: *const u16,
    norm_w: *const f32, write_last: *const u16, pv_w: *const u16,
    codebook: *const u8, codebook_dtype: i32,
    v: i32, h: i32, c: i32, r: i32, chunk: i32,
    tg_out: *mut u16, tsv_out: *mut u16, scratch: *mut u8,
) -> i32 {
    raw::laiath_dspine_build_tables(
        head_ql, head_qh, head_scales, head_d, norm_w, write_last, pv_w, codebook, codebook_dtype,
        v, h, c, r, chunk, tg_out, tsv_out, scratch,
    )
}

/// Refinement scores + per-sender argmax over the last-layer stash
/// (KB-design.md section 4). `idx_out [t-1, 16]`; `score_out [t-1, 16, 16]`
/// or null. The chain over `idx_out` runs on the host. `v` = rows of `tg` /
/// `tsv` / the head (vocab, `> 0`): ids outside `[0, v)` score -inf and are
/// never read (KF-OOB-1).
///
/// # Safety
/// Device USM pointers; `cand` holds `(t-1)*16` ids ascending per row.
#[cfg(feature = "sycl")]
#[allow(clippy::too_many_arguments)]
pub unsafe fn laiath_dspine_refine_idx(
    raw: *const f32, rms: *const f32, packed: *const f32, t: i32,
    cand: *const i32, anchor: i32,
    head_ql: *const u8, head_qh: *const u8, head_scales: *const i8, head_d: *const u16,
    norm_w: *const f32, tg: *const u16, tsv: *const u16, gate_b: *const f32,
    h: i32, r: i32, v: i32, idx_out: *mut i32, score_out: *mut f32,
) -> i32 {
    raw::laiath_dspine_refine_idx(
        raw, rms, packed, t, cand, anchor, head_ql, head_qh, head_scales, head_d, norm_w, tg, tsv,
        gate_b, h, r, v, idx_out, score_out,
    )
}

/// Host chain over the device `idx [n, k]` (`dspine_mlx` `_chain`): returns
/// the chosen ids, `cand [n, k]` row-major.
pub fn dspine_chain(idx: &[i32], cand: &[u32], k: usize) -> Vec<u32> {
    let n = cand.len() / k;
    let mut out = Vec::with_capacity(n);
    if n == 0 {
        return out;
    }
    let mut j = idx[0] as usize;
    for i in 0..n {
        out.push(cand[i * k + j]);
        if i + 1 < n {
            j = idx[(i + 1) * k + j] as usize;
        }
    }
    out
}
