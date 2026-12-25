// Copyright (C) 2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0

// FFI bindings for TurboQuant KV cache compression/decompression SYCL kernels
// (k3v4 — K 3-bit MSE Lloyd-Max + V 4-bit uniform, vLLM-aligned).
//
// Compression:
//   Key:   f32 -> forward FWHT -> per-vector RMS scale -> 3-bit centroid -> pack
//   Value: f32 -> per-vector min/max -> 4-bit uniform quant
//          (idx = round((val - vmin) / vscale), vscale = (vmax - vmin) / 15) -> pack
//
// Decompression:
//   Key:   3-bit packed + RMS scale -> centroid * scale -> inverse FWHT -> bf16
//   Value: 4-bit packed + (vscale, vzero) -> idx * vscale + vzero -> bf16
//
// Scale buffers:
//   K scale: 1 fp16 per (token, head) — RMS scale.
//   V scale: 2 fp16 per (token, head) — (vscale, vzero) affine pair.
// Buffer u16 size: [n_positions, n_heads] (flat K) or
// [n_blocks * page_size, n_heads] (paged K); doubled for V (`* 2`).

#[cfg(feature = "sycl")]
use std::sync::atomic::{AtomicU64, AtomicUsize, Ordering};

// ---------------------------------------------------------------------------
// TurboQuant observability counters (issue #527)
// ---------------------------------------------------------------------------
// Unconditionally incremented on every kernel wrapper call (Relaxed atomics
// are essentially free on x86/AArch64). These live in the engine cdylib's
// copy of laiath-kernels; the api-side copy sees zeros until ABI routing is
// wired (future PR). Use `tq_metrics_snapshot()` to read.

#[cfg(feature = "sycl")]
static TQ_COMPRESS_CALLS: AtomicU64 = AtomicU64::new(0);
#[cfg(feature = "sycl")]
static TQ_DECOMPRESS_CALLS: AtomicU64 = AtomicU64::new(0);
#[cfg(feature = "sycl")]
static TQ_COMPRESS_TOKENS: AtomicU64 = AtomicU64::new(0);
#[cfg(feature = "sycl")]
static TQ_DECOMPRESS_TOKENS: AtomicU64 = AtomicU64::new(0);
#[cfg(feature = "sycl")]
static TQ_COMPRESS_NS: AtomicU64 = AtomicU64::new(0);
#[cfg(feature = "sycl")]
static TQ_DECOMPRESS_NS: AtomicU64 = AtomicU64::new(0);

/// Snapshot TQ kernel call/token/latency counters for metrics exposition.
///
/// Returns `(compress_calls, decompress_calls, compress_tokens, decompress_tokens, compress_ns, decompress_ns)`.
/// The `_ns` fields are trace-gated: they accumulate only when `LAIATH_TRACE_KERNELS=1`.
/// On non-sycl builds returns all zeros.
pub fn tq_metrics_snapshot() -> (u64, u64, u64, u64, u64, u64) {
    #[cfg(feature = "sycl")]
    {
        (
            TQ_COMPRESS_CALLS.load(Ordering::Relaxed),
            TQ_DECOMPRESS_CALLS.load(Ordering::Relaxed),
            TQ_COMPRESS_TOKENS.load(Ordering::Relaxed),
            TQ_DECOMPRESS_TOKENS.load(Ordering::Relaxed),
            TQ_COMPRESS_NS.load(Ordering::Relaxed),
            TQ_DECOMPRESS_NS.load(Ordering::Relaxed),
        )
    }
    #[cfg(not(feature = "sycl"))]
    {
        (0, 0, 0, 0, 0, 0)
    }
}

#[cfg(feature = "sycl")]
mod raw {
    unsafe extern "C" {
        pub fn laiath_turboquant_decompress_keys(
            packed: *const u8,
            scale_in: *const u16,
            scratch_bf16: *mut u16,
            centroids: *const f32,
            start_pos: i32,
            end_pos: i32,
            n_heads: i32,
            head_dim: i32,
        ) -> i32;

        pub fn laiath_turboquant_decompress_values(
            packed: *const u8,
            scale_in: *const u16,
            scratch_bf16: *mut u16,
            centroids: *const f32,
            start_pos: i32,
            end_pos: i32,
            n_heads: i32,
            head_dim: i32,
        ) -> i32;

        pub fn laiath_turboquant_compress_keys(
            src: *const f32,
            packed_out: *mut u8,
            scale_out: *mut u16,
            start_pos: i32,
            n_positions: i32,
            n_heads: i32,
            head_dim: i32,
            kv_stride: i32,
        ) -> i32;

        pub fn laiath_turboquant_compress_values(
            src: *const f32,
            packed_out: *mut u8,
            scale_out: *mut u16,
            start_pos: i32,
            n_positions: i32,
            n_heads: i32,
            head_dim: i32,
            kv_stride: i32,
        ) -> i32;

        // Paged variants
        pub fn laiath_turboquant_compress_keys_paged(
            src: *const f32,
            packed_pool: *mut u8,
            scale_pool: *mut u16,
            block_table: *const i32,
            n_blocks_per_session: i32,
            page_size: i32,
            pos: i32,
            n_heads: i32,
            head_dim: i32,
            kv_stride: i32,
        ) -> i32;

        pub fn laiath_turboquant_compress_values_paged(
            src: *const f32,
            packed_pool: *mut u8,
            scale_pool: *mut u16,
            block_table: *const i32,
            n_blocks_per_session: i32,
            page_size: i32,
            pos: i32,
            n_heads: i32,
            head_dim: i32,
            kv_stride: i32,
        ) -> i32;

        pub fn laiath_turboquant_decompress_keys_paged(
            packed_pool: *const u8,
            scale_pool: *const u16,
            block_table: *const i32,
            scratch_bf16: *mut u16,
            centroids: *const f32,
            n_blocks_per_session: i32,
            page_size: i32,
            start_pos: i32,
            end_pos: i32,
            n_heads: i32,
            head_dim: i32,
        ) -> i32;

        pub fn laiath_turboquant_decompress_values_paged(
            packed_pool: *const u8,
            scale_pool: *const u16,
            block_table: *const i32,
            scratch_bf16: *mut u16,
            centroids: *const f32,
            n_blocks_per_session: i32,
            page_size: i32,
            start_pos: i32,
            end_pos: i32,
            n_heads: i32,
            head_dim: i32,
        ) -> i32;

        // FP8 (E4M3) key variants (k8v4). No centroids (compress never took
        // them; decompress drops the centroids arg the k3v4 keys carry).
        pub fn laiath_turboquant_compress_keys_fp8(
            src: *const f32,
            packed_out: *mut u8,
            scale_out: *mut u16,
            start_pos: i32,
            n_positions: i32,
            n_heads: i32,
            head_dim: i32,
            kv_stride: i32,
        ) -> i32;

        pub fn laiath_turboquant_compress_keys_fp8_paged(
            src: *const f32,
            packed_pool: *mut u8,
            scale_pool: *mut u16,
            block_table: *const i32,
            n_blocks_per_session: i32,
            page_size: i32,
            pos: i32,
            n_heads: i32,
            head_dim: i32,
            kv_stride: i32,
        ) -> i32;

        pub fn laiath_turboquant_decompress_keys_fp8(
            packed: *const u8,
            scale_in: *const u16,
            scratch_bf16: *mut u16,
            start_pos: i32,
            end_pos: i32,
            n_heads: i32,
            head_dim: i32,
        ) -> i32;

        pub fn laiath_turboquant_decompress_keys_fp8_paged(
            packed_pool: *const u8,
            scale_pool: *const u16,
            block_table: *const i32,
            scratch_bf16: *mut u16,
            n_blocks_per_session: i32,
            page_size: i32,
            start_pos: i32,
            end_pos: i32,
            n_heads: i32,
            head_dim: i32,
        ) -> i32;
    }
}

#[cfg(feature = "sycl")]
#[inline]
#[allow(clippy::too_many_arguments)]
pub unsafe fn laiath_turboquant_decompress_keys(
    packed: *const u8,
    scale_in: *const u16,
    scratch_bf16: *mut u16,
    centroids: *const f32,
    start_pos: i32,
    end_pos: i32,
    n_heads: i32,
    head_dim: i32,
) -> i32 {
    TQ_DECOMPRESS_CALLS.fetch_add(1, Ordering::Relaxed);
    TQ_DECOMPRESS_TOKENS.fetch_add((end_pos - start_pos) as u64, Ordering::Relaxed);
    if !crate::trace::enabled() {
        return unsafe {
            raw::laiath_turboquant_decompress_keys(
                packed, scale_in, scratch_bf16, centroids,
                start_pos, end_pos, n_heads, head_dim,
            )
        };
    }
    let t0 = crate::trace::now_ns();
    let rc = unsafe {
        raw::laiath_turboquant_decompress_keys(
            packed, scale_in, scratch_bf16, centroids,
            start_pos, end_pos, n_heads, head_dim,
        )
    };
    crate::trace::sync_if_enabled();
    let dur = crate::trace::now_ns() - t0;
    let shape = format!("pos=[{start_pos},{end_pos}) heads={n_heads} dim={head_dim}");
    crate::trace::record(
        "laiath_turboquant_decompress_keys", "u8", "bf16", &shape, t0, dur,
    );
    TQ_DECOMPRESS_NS.fetch_add(dur, Ordering::Relaxed);
    rc
}

#[cfg(feature = "sycl")]
#[inline]
#[allow(clippy::too_many_arguments)]
pub unsafe fn laiath_turboquant_decompress_values(
    packed: *const u8,
    scale_in: *const u16,
    scratch_bf16: *mut u16,
    centroids: *const f32,
    start_pos: i32,
    end_pos: i32,
    n_heads: i32,
    head_dim: i32,
) -> i32 {
    TQ_DECOMPRESS_CALLS.fetch_add(1, Ordering::Relaxed);
    TQ_DECOMPRESS_TOKENS.fetch_add((end_pos - start_pos) as u64, Ordering::Relaxed);
    if !crate::trace::enabled() {
        return unsafe {
            raw::laiath_turboquant_decompress_values(
                packed, scale_in, scratch_bf16, centroids,
                start_pos, end_pos, n_heads, head_dim,
            )
        };
    }
    let t0 = crate::trace::now_ns();
    let rc = unsafe {
        raw::laiath_turboquant_decompress_values(
            packed, scale_in, scratch_bf16, centroids,
            start_pos, end_pos, n_heads, head_dim,
        )
    };
    crate::trace::sync_if_enabled();
    let dur = crate::trace::now_ns() - t0;
    let shape = format!("pos=[{start_pos},{end_pos}) heads={n_heads} dim={head_dim}");
    crate::trace::record(
        "laiath_turboquant_decompress_values", "u8", "bf16", &shape, t0, dur,
    );
    TQ_DECOMPRESS_NS.fetch_add(dur, Ordering::Relaxed);
    rc
}

#[cfg(feature = "sycl")]
#[inline]
#[allow(clippy::too_many_arguments)]
pub unsafe fn laiath_turboquant_compress_keys(
    src: *const f32,
    packed_out: *mut u8,
    scale_out: *mut u16,
    start_pos: i32,
    n_positions: i32,
    n_heads: i32,
    head_dim: i32,
    kv_stride: i32,
) -> i32 {
    TQ_COMPRESS_CALLS.fetch_add(1, Ordering::Relaxed);
    TQ_COMPRESS_TOKENS.fetch_add(n_positions as u64, Ordering::Relaxed);
    if !crate::trace::enabled() {
        return unsafe {
            raw::laiath_turboquant_compress_keys(
                src, packed_out, scale_out,
                start_pos, n_positions, n_heads, head_dim, kv_stride,
            )
        };
    }
    let t0 = crate::trace::now_ns();
    let rc = unsafe {
        raw::laiath_turboquant_compress_keys(
            src, packed_out, scale_out,
            start_pos, n_positions, n_heads, head_dim, kv_stride,
        )
    };
    crate::trace::sync_if_enabled();
    let dur = crate::trace::now_ns() - t0;
    let shape = format!("pos=[{start_pos},+{n_positions}) heads={n_heads} dim={head_dim}");
    crate::trace::record(
        "laiath_turboquant_compress_keys", "f32", "u8", &shape, t0, dur,
    );
    TQ_COMPRESS_NS.fetch_add(dur, Ordering::Relaxed);
    rc
}

#[cfg(feature = "sycl")]
#[inline]
#[allow(clippy::too_many_arguments)]
pub unsafe fn laiath_turboquant_compress_values(
    src: *const f32,
    packed_out: *mut u8,
    scale_out: *mut u16,
    start_pos: i32,
    n_positions: i32,
    n_heads: i32,
    head_dim: i32,
    kv_stride: i32,
) -> i32 {
    TQ_COMPRESS_CALLS.fetch_add(1, Ordering::Relaxed);
    TQ_COMPRESS_TOKENS.fetch_add(n_positions as u64, Ordering::Relaxed);
    if !crate::trace::enabled() {
        return unsafe {
            raw::laiath_turboquant_compress_values(
                src, packed_out, scale_out,
                start_pos, n_positions, n_heads, head_dim, kv_stride,
            )
        };
    }
    let t0 = crate::trace::now_ns();
    let rc = unsafe {
        raw::laiath_turboquant_compress_values(
            src, packed_out, scale_out,
            start_pos, n_positions, n_heads, head_dim, kv_stride,
        )
    };
    crate::trace::sync_if_enabled();
    let dur = crate::trace::now_ns() - t0;
    let shape = format!("pos=[{start_pos},+{n_positions}) heads={n_heads} dim={head_dim}");
    crate::trace::record(
        "laiath_turboquant_compress_values", "f32", "u8", &shape, t0, dur,
    );
    TQ_COMPRESS_NS.fetch_add(dur, Ordering::Relaxed);
    rc
}

// ---------------------------------------------------------------------------
// Paged TurboQuant Kernels
// ---------------------------------------------------------------------------

#[cfg(feature = "sycl")]
#[inline]
#[allow(clippy::too_many_arguments)]
pub unsafe fn laiath_turboquant_compress_keys_paged(
    src: *const f32,
    packed_pool: *mut u8,
    scale_pool: *mut u16,
    block_table: *const i32,
    n_blocks_per_session: i32,
    page_size: i32,
    pos: i32,
    n_heads: i32,
    head_dim: i32,
    kv_stride: i32,
) -> i32 {
    TQ_COMPRESS_CALLS.fetch_add(1, Ordering::Relaxed);
    TQ_COMPRESS_TOKENS.fetch_add(1, Ordering::Relaxed);
    if laiath_diag::diag_env!("LAIATH_TQ_TRACE").is_ok() {
        static COUNT: AtomicUsize = AtomicUsize::new(0);
        let n = COUNT.fetch_add(1, Ordering::Relaxed);
        if n < 32 || n % 100 == 0 {
            eprintln!(
                "[tq_trace] laiath_turboquant_compress_keys_paged call #{} pos={} n_heads={} head_dim={}",
                n + 1, pos, n_heads, head_dim,
            );
        }
    }
    if !crate::trace::enabled() {
        return unsafe {
            raw::laiath_turboquant_compress_keys_paged(
                src, packed_pool, scale_pool, block_table,
                n_blocks_per_session, page_size, pos, n_heads, head_dim, kv_stride,
            )
        };
    }
    let t0 = crate::trace::now_ns();
    let rc = unsafe {
        raw::laiath_turboquant_compress_keys_paged(
            src, packed_pool, scale_pool, block_table,
            n_blocks_per_session, page_size, pos, n_heads, head_dim, kv_stride,
        )
    };
    crate::trace::sync_if_enabled();
    let dur = crate::trace::now_ns() - t0;
    let shape = format!("pos={pos} heads={n_heads} dim={head_dim} paged(ps={page_size})");
    crate::trace::record(
        "laiath_turboquant_compress_keys_paged", "f32", "u8", &shape, t0, dur,
    );
    TQ_COMPRESS_NS.fetch_add(dur, Ordering::Relaxed);
    rc
}

#[cfg(feature = "sycl")]
#[inline]
#[allow(clippy::too_many_arguments)]
pub unsafe fn laiath_turboquant_compress_values_paged(
    src: *const f32,
    packed_pool: *mut u8,
    scale_pool: *mut u16,
    block_table: *const i32,
    n_blocks_per_session: i32,
    page_size: i32,
    pos: i32,
    n_heads: i32,
    head_dim: i32,
    kv_stride: i32,
) -> i32 {
    TQ_COMPRESS_CALLS.fetch_add(1, Ordering::Relaxed);
    TQ_COMPRESS_TOKENS.fetch_add(1, Ordering::Relaxed);
    if laiath_diag::diag_env!("LAIATH_TQ_TRACE").is_ok() {
        static COUNT: AtomicUsize = AtomicUsize::new(0);
        let n = COUNT.fetch_add(1, Ordering::Relaxed);
        if n < 32 || n % 100 == 0 {
            eprintln!(
                "[tq_trace] laiath_turboquant_compress_values_paged call #{} pos={} n_heads={} head_dim={}",
                n + 1, pos, n_heads, head_dim,
            );
        }
    }
    if !crate::trace::enabled() {
        return unsafe {
            raw::laiath_turboquant_compress_values_paged(
                src, packed_pool, scale_pool, block_table,
                n_blocks_per_session, page_size, pos, n_heads, head_dim, kv_stride,
            )
        };
    }
    let t0 = crate::trace::now_ns();
    let rc = unsafe {
        raw::laiath_turboquant_compress_values_paged(
            src, packed_pool, scale_pool, block_table,
            n_blocks_per_session, page_size, pos, n_heads, head_dim, kv_stride,
        )
    };
    crate::trace::sync_if_enabled();
    let dur = crate::trace::now_ns() - t0;
    let shape = format!("pos={pos} heads={n_heads} dim={head_dim} paged(ps={page_size})");
    crate::trace::record(
        "laiath_turboquant_compress_values_paged", "f32", "u8", &shape, t0, dur,
    );
    TQ_COMPRESS_NS.fetch_add(dur, Ordering::Relaxed);
    rc
}


#[cfg(feature = "sycl")]
#[inline]
#[allow(clippy::too_many_arguments)]
pub unsafe fn laiath_turboquant_decompress_keys_paged(
    packed_pool: *const u8,
    scale_pool: *const u16,
    block_table: *const i32,
    scratch_bf16: *mut u16,
    centroids: *const f32,
    n_blocks_per_session: i32,
    page_size: i32,
    start_pos: i32,
    end_pos: i32,
    n_heads: i32,
    head_dim: i32,
) -> i32 {
    TQ_DECOMPRESS_CALLS.fetch_add(1, Ordering::Relaxed);
    TQ_DECOMPRESS_TOKENS.fetch_add((end_pos - start_pos) as u64, Ordering::Relaxed);
    if laiath_diag::diag_env!("LAIATH_TQ_TRACE").is_ok() {
        static COUNT: AtomicUsize = AtomicUsize::new(0);
        let n = COUNT.fetch_add(1, Ordering::Relaxed);
        if n < 32 || n % 100 == 0 {
            eprintln!(
                "[tq_trace] laiath_turboquant_decompress_keys_paged call #{} pos=[{},{}) n_heads={} head_dim={}",
                n + 1, start_pos, end_pos, n_heads, head_dim,
            );
        }
    }
    if !crate::trace::enabled() {
        return unsafe {
            raw::laiath_turboquant_decompress_keys_paged(
                packed_pool, scale_pool, block_table, scratch_bf16, centroids,
                n_blocks_per_session, page_size, start_pos, end_pos, n_heads, head_dim,
            )
        };
    }
    let t0 = crate::trace::now_ns();
    let rc = unsafe {
        raw::laiath_turboquant_decompress_keys_paged(
            packed_pool, scale_pool, block_table, scratch_bf16, centroids,
            n_blocks_per_session, page_size, start_pos, end_pos, n_heads, head_dim,
        )
    };
    crate::trace::sync_if_enabled();
    let dur = crate::trace::now_ns() - t0;
    let shape = format!(
        "pos=[{start_pos},{end_pos}) heads={n_heads} dim={head_dim} paged(ps={page_size})",
    );
    crate::trace::record(
        "laiath_turboquant_decompress_keys_paged", "u8", "bf16", &shape, t0, dur,
    );
    TQ_DECOMPRESS_NS.fetch_add(dur, Ordering::Relaxed);
    rc
}

#[cfg(feature = "sycl")]
#[inline]
#[allow(clippy::too_many_arguments)]
pub unsafe fn laiath_turboquant_decompress_values_paged(
    packed_pool: *const u8,
    scale_pool: *const u16,
    block_table: *const i32,
    scratch_bf16: *mut u16,
    centroids: *const f32,
    n_blocks_per_session: i32,
    page_size: i32,
    start_pos: i32,
    end_pos: i32,
    n_heads: i32,
    head_dim: i32,
) -> i32 {
    TQ_DECOMPRESS_CALLS.fetch_add(1, Ordering::Relaxed);
    TQ_DECOMPRESS_TOKENS.fetch_add((end_pos - start_pos) as u64, Ordering::Relaxed);
    if laiath_diag::diag_env!("LAIATH_TQ_TRACE").is_ok() {
        static COUNT: AtomicUsize = AtomicUsize::new(0);
        let n = COUNT.fetch_add(1, Ordering::Relaxed);
        if n < 32 || n % 100 == 0 {
            eprintln!(
                "[tq_trace] laiath_turboquant_decompress_values_paged call #{} pos=[{},{}) n_heads={} head_dim={}",
                n + 1, start_pos, end_pos, n_heads, head_dim,
            );
        }
    }
    if !crate::trace::enabled() {
        return unsafe {
            raw::laiath_turboquant_decompress_values_paged(
                packed_pool, scale_pool, block_table, scratch_bf16, centroids,
                n_blocks_per_session, page_size, start_pos, end_pos, n_heads, head_dim,
            )
        };
    }
    let t0 = crate::trace::now_ns();
    let rc = unsafe {
        raw::laiath_turboquant_decompress_values_paged(
            packed_pool, scale_pool, block_table, scratch_bf16, centroids,
            n_blocks_per_session, page_size, start_pos, end_pos, n_heads, head_dim,
        )
    };
    crate::trace::sync_if_enabled();
    let dur = crate::trace::now_ns() - t0;
    let shape = format!(
        "pos=[{start_pos},{end_pos}) heads={n_heads} dim={head_dim} paged(ps={page_size})",
    );
    crate::trace::record(
        "laiath_turboquant_decompress_values_paged", "u8", "bf16", &shape, t0, dur,
    );
    TQ_DECOMPRESS_NS.fetch_add(dur, Ordering::Relaxed);
    rc
}

// ---------------------------------------------------------------------------
// FP8 (E4M3) key TurboQuant kernels (k8v4 preset)
// ---------------------------------------------------------------------------

#[cfg(feature = "sycl")]
#[inline]
#[allow(clippy::too_many_arguments)]
pub unsafe fn laiath_turboquant_compress_keys_fp8(
    src: *const f32,
    packed_out: *mut u8,
    scale_out: *mut u16,
    start_pos: i32,
    n_positions: i32,
    n_heads: i32,
    head_dim: i32,
    kv_stride: i32,
) -> i32 {
    TQ_COMPRESS_CALLS.fetch_add(1, Ordering::Relaxed);
    TQ_COMPRESS_TOKENS.fetch_add(n_positions as u64, Ordering::Relaxed);
    if !crate::trace::enabled() {
        return unsafe {
            raw::laiath_turboquant_compress_keys_fp8(
                src, packed_out, scale_out,
                start_pos, n_positions, n_heads, head_dim, kv_stride,
            )
        };
    }
    let t0 = crate::trace::now_ns();
    let rc = unsafe {
        raw::laiath_turboquant_compress_keys_fp8(
            src, packed_out, scale_out,
            start_pos, n_positions, n_heads, head_dim, kv_stride,
        )
    };
    crate::trace::sync_if_enabled();
    let dur = crate::trace::now_ns() - t0;
    let shape = format!("pos=[{start_pos},+{n_positions}) heads={n_heads} dim={head_dim}");
    crate::trace::record(
        "laiath_turboquant_compress_keys_fp8", "f32", "u8", &shape, t0, dur,
    );
    TQ_COMPRESS_NS.fetch_add(dur, Ordering::Relaxed);
    rc
}

#[cfg(feature = "sycl")]
#[inline]
#[allow(clippy::too_many_arguments)]
pub unsafe fn laiath_turboquant_compress_keys_fp8_paged(
    src: *const f32,
    packed_pool: *mut u8,
    scale_pool: *mut u16,
    block_table: *const i32,
    n_blocks_per_session: i32,
    page_size: i32,
    pos: i32,
    n_heads: i32,
    head_dim: i32,
    kv_stride: i32,
) -> i32 {
    TQ_COMPRESS_CALLS.fetch_add(1, Ordering::Relaxed);
    TQ_COMPRESS_TOKENS.fetch_add(1, Ordering::Relaxed);
    if laiath_diag::diag_env!("LAIATH_TQ_TRACE").is_ok() {
        static COUNT: AtomicUsize = AtomicUsize::new(0);
        let n = COUNT.fetch_add(1, Ordering::Relaxed);
        if n < 32 || n % 100 == 0 {
            eprintln!(
                "[tq_trace] laiath_turboquant_compress_keys_fp8_paged call #{} pos={} n_heads={} head_dim={}",
                n + 1, pos, n_heads, head_dim,
            );
        }
    }
    if !crate::trace::enabled() {
        return unsafe {
            raw::laiath_turboquant_compress_keys_fp8_paged(
                src, packed_pool, scale_pool, block_table,
                n_blocks_per_session, page_size, pos, n_heads, head_dim, kv_stride,
            )
        };
    }
    let t0 = crate::trace::now_ns();
    let rc = unsafe {
        raw::laiath_turboquant_compress_keys_fp8_paged(
            src, packed_pool, scale_pool, block_table,
            n_blocks_per_session, page_size, pos, n_heads, head_dim, kv_stride,
        )
    };
    crate::trace::sync_if_enabled();
    let dur = crate::trace::now_ns() - t0;
    let shape = format!("pos={pos} heads={n_heads} dim={head_dim} paged(ps={page_size})");
    crate::trace::record(
        "laiath_turboquant_compress_keys_fp8_paged", "f32", "u8", &shape, t0, dur,
    );
    TQ_COMPRESS_NS.fetch_add(dur, Ordering::Relaxed);
    rc
}

#[cfg(feature = "sycl")]
#[inline]
#[allow(clippy::too_many_arguments)]
pub unsafe fn laiath_turboquant_decompress_keys_fp8(
    packed: *const u8,
    scale_in: *const u16,
    scratch_bf16: *mut u16,
    start_pos: i32,
    end_pos: i32,
    n_heads: i32,
    head_dim: i32,
) -> i32 {
    TQ_DECOMPRESS_CALLS.fetch_add(1, Ordering::Relaxed);
    TQ_DECOMPRESS_TOKENS.fetch_add((end_pos - start_pos) as u64, Ordering::Relaxed);
    if !crate::trace::enabled() {
        return unsafe {
            raw::laiath_turboquant_decompress_keys_fp8(
                packed, scale_in, scratch_bf16,
                start_pos, end_pos, n_heads, head_dim,
            )
        };
    }
    let t0 = crate::trace::now_ns();
    let rc = unsafe {
        raw::laiath_turboquant_decompress_keys_fp8(
            packed, scale_in, scratch_bf16,
            start_pos, end_pos, n_heads, head_dim,
        )
    };
    crate::trace::sync_if_enabled();
    let dur = crate::trace::now_ns() - t0;
    let shape = format!("pos=[{start_pos},{end_pos}) heads={n_heads} dim={head_dim}");
    crate::trace::record(
        "laiath_turboquant_decompress_keys_fp8", "u8", "bf16", &shape, t0, dur,
    );
    TQ_DECOMPRESS_NS.fetch_add(dur, Ordering::Relaxed);
    rc
}

#[cfg(feature = "sycl")]
#[inline]
#[allow(clippy::too_many_arguments)]
pub unsafe fn laiath_turboquant_decompress_keys_fp8_paged(
    packed_pool: *const u8,
    scale_pool: *const u16,
    block_table: *const i32,
    scratch_bf16: *mut u16,
    n_blocks_per_session: i32,
    page_size: i32,
    start_pos: i32,
    end_pos: i32,
    n_heads: i32,
    head_dim: i32,
) -> i32 {
    TQ_DECOMPRESS_CALLS.fetch_add(1, Ordering::Relaxed);
    TQ_DECOMPRESS_TOKENS.fetch_add((end_pos - start_pos) as u64, Ordering::Relaxed);
    if laiath_diag::diag_env!("LAIATH_TQ_TRACE").is_ok() {
        static COUNT: AtomicUsize = AtomicUsize::new(0);
        let n = COUNT.fetch_add(1, Ordering::Relaxed);
        if n < 32 || n % 100 == 0 {
            eprintln!(
                "[tq_trace] laiath_turboquant_decompress_keys_fp8_paged call #{} pos=[{},{}) n_heads={} head_dim={}",
                n + 1, start_pos, end_pos, n_heads, head_dim,
            );
        }
    }
    if !crate::trace::enabled() {
        return unsafe {
            raw::laiath_turboquant_decompress_keys_fp8_paged(
                packed_pool, scale_pool, block_table, scratch_bf16,
                n_blocks_per_session, page_size, start_pos, end_pos, n_heads, head_dim,
            )
        };
    }
    let t0 = crate::trace::now_ns();
    let rc = unsafe {
        raw::laiath_turboquant_decompress_keys_fp8_paged(
            packed_pool, scale_pool, block_table, scratch_bf16,
            n_blocks_per_session, page_size, start_pos, end_pos, n_heads, head_dim,
        )
    };
    crate::trace::sync_if_enabled();
    let dur = crate::trace::now_ns() - t0;
    let shape = format!(
        "pos=[{start_pos},{end_pos}) heads={n_heads} dim={head_dim} paged(ps={page_size})",
    );
    crate::trace::record(
        "laiath_turboquant_decompress_keys_fp8_paged", "u8", "bf16", &shape, t0, dur,
    );
    TQ_DECOMPRESS_NS.fetch_add(dur, Ordering::Relaxed);
    rc
}

#[cfg(all(test, feature = "sycl"))]
mod cov_tests {
    use super::*;
    use crate::gpu::{DeviceBuffer, GpuDevice};
    use laiath_model::reference::turboquant as cpu_ref;

    const HD: usize = 256;
    const NH: usize = 2;
    const KEY_BYTES: usize = 96;
    const VAL_BYTES: usize = 128;
    const KEY_BYTES_FP8: usize = 256;
    const PAGE: usize = 128;
    const KEY_CENTROIDS: [f32; 8] = [
        -1.34396847e-01, -8.39487508e-02, -4.72278442e-02, -1.53114747e-02,
         1.53114747e-02,  4.72278442e-02,  8.39487508e-02,  1.34396847e-01,
    ];
    const VAL_CENTROIDS: [f32; 4] = [-9.43474134e-02, -2.82857456e-02, 2.82857456e-02, 9.43474134e-02];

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

    fn gen_f32(n: usize, seed: u64, scale: f32) -> Vec<f32> {
        let mut s = seed.wrapping_add(0x9E37_79B9_7F4A_7C15);
        (0..n)
            .map(|_| {
                s ^= s << 13;
                s ^= s >> 7;
                s ^= s << 17;
                ((s % 2_000_000) as f32 / 1_000_000.0 - 1.0) * scale
            })
            .collect()
    }

    fn cossim(a: &[f32], b: &[f32]) -> f64 {
        assert_eq!(a.len(), b.len());
        let (mut dot, mut na, mut nb) = (0f64, 0f64, 0f64);
        for (x, y) in a.iter().zip(b) {
            assert!(x.is_finite() && y.is_finite(), "non-finite value {x} / {y}");
            dot += *x as f64 * *y as f64;
            na += (*x as f64).powi(2);
            nb += (*y as f64).powi(2);
        }
        dot / (na.sqrt() * nb.sqrt()).max(1e-12)
    }

    fn upload<T: Copy>(gpu: &GpuDevice, v: &[T]) -> DeviceBuffer<T> {
        let b = gpu.alloc::<T>(v.len()).expect("alloc");
        b.copy_from_host(v).expect("h2d");
        b
    }

    fn download_bf16(gpu: &GpuDevice, d: &DeviceBuffer<u16>, n: usize) -> Vec<f32> {
        gpu.sync();
        let mut h = vec![0u16; n];
        d.copy_to_host(&mut h).expect("d2h");
        h.iter().map(|&b| f32::from_bits((b as u32) << 16)).collect()
    }

    fn key_vec(src: &[f32], base: usize) -> [f64; 256] {
        let mut k = [0f64; 256];
        for (d, slot) in k.iter_mut().enumerate() {
            *slot = src[base + d] as f64;
        }
        k
    }

    /// CPU f64 reference round trips, flat [n_pos, NH, HD].
    fn ref_k3(keys: &[f32], n_pos: usize) -> Vec<f32> {
        let had = cpu_ref::hadamard_256();
        let cents = cpu_ref::mse_centroids_3bit();
        let mut out = Vec::with_capacity(n_pos * NH * HD);
        for v in 0..n_pos * NH {
            let (packed, scale) = cpu_ref::compress_key_f64_adaptive(&key_vec(keys, v * HD), &had);
            out.extend(cpu_ref::decompress_key_f64_adaptive(&packed, scale, &had, &cents).iter().map(|&x| x as f32));
        }
        out
    }

    fn ref_fp8(keys: &[f32], n_pos: usize) -> Vec<f32> {
        let mut out = Vec::with_capacity(n_pos * NH * HD);
        for v in 0..n_pos * NH {
            let (packed, scale) = cpu_ref::compress_key_fp8_f64(&key_vec(keys, v * HD));
            out.extend(cpu_ref::decompress_key_fp8_f64(&packed, scale).iter().map(|&x| x as f32));
        }
        out
    }

    #[laiath_test_macros::laiath_test(
        wl="ALL", suite="CI", tier="T2", status="active", needs_gpu="inference",
        model="model-agnostic", feature="A1-kv-quant", exe="none", api="none",
        judgment="deterministic-assert",
    )]
    #[test]
    fn turboquant_roundtrip() {
        let _serial = gpu_serial();
        let gpu = gpu_required("turboquant_roundtrip");
        let kv_stride = (NH * HD) as i32;
        let (nh, hd) = (NH as i32, HD as i32);
        let d_ck = upload(&gpu, &KEY_CENTROIDS);
        let d_cv = upload(&gpu, &VAL_CENTROIDS);
        let before = tq_metrics_snapshot();

        // ---- Flat compress / decompress: keys (K3), values (V4), fp8 keys.
        let n_pos = 8usize;
        let n = n_pos * NH * HD;
        let keys = gen_f32(n, 101, 0.3);
        let vals = gen_f32(n, 202, 0.3);
        let d_keys = upload(&gpu, &keys);
        let d_vals = upload(&gpu, &vals);
        let d_scratch = gpu.alloc::<u16>(n).expect("alloc scratch");

        let d_kp = gpu.alloc::<u8>(n_pos * NH * KEY_BYTES).expect("alloc");
        let d_ks = gpu.alloc::<u16>(n_pos * NH).expect("alloc");
        let rc = unsafe { laiath_turboquant_compress_keys(d_keys.as_ptr(), d_kp.as_mut_ptr(), d_ks.as_mut_ptr(), 0, n_pos as i32, nh, hd, kv_stride) };
        assert_eq!(rc, 0, "compress_keys");
        let rc = unsafe { laiath_turboquant_decompress_keys(d_kp.as_ptr(), d_ks.as_ptr(), d_scratch.as_mut_ptr(), d_ck.as_ptr(), 0, n_pos as i32, nh, hd) };
        assert_eq!(rc, 0, "decompress_keys");
        let got = download_bf16(&gpu, &d_scratch, n);
        let (c_ref, c_orig) = (cossim(&got, &ref_k3(&keys, n_pos)), cossim(&got, &keys));
        assert!(c_ref > 0.99, "flat K3 cossim(gpu, ref) {c_ref}");
        assert!(c_orig > 0.95, "flat K3 cossim(gpu, orig) {c_orig}");

        let d_vp = gpu.alloc::<u8>(n_pos * NH * VAL_BYTES).expect("alloc");
        let d_vs = gpu.alloc::<u16>(n_pos * NH * 2).expect("alloc");
        let rc = unsafe { laiath_turboquant_compress_values(d_vals.as_ptr(), d_vp.as_mut_ptr(), d_vs.as_mut_ptr(), 0, n_pos as i32, nh, hd, kv_stride) };
        assert_eq!(rc, 0, "compress_values");
        let rc = unsafe { laiath_turboquant_decompress_values(d_vp.as_ptr(), d_vs.as_ptr(), d_scratch.as_mut_ptr(), d_cv.as_ptr(), 0, n_pos as i32, nh, hd) };
        assert_eq!(rc, 0, "decompress_values");
        let got = download_bf16(&gpu, &d_scratch, n);
        let c_orig = cossim(&got, &vals);
        assert!(c_orig > 0.98, "flat V4 cossim(gpu, orig) {c_orig}");

        let d_fp = gpu.alloc::<u8>(n_pos * NH * KEY_BYTES_FP8).expect("alloc");
        let d_fs = gpu.alloc::<u16>(n_pos * NH).expect("alloc");
        let rc = unsafe { laiath_turboquant_compress_keys_fp8(d_keys.as_ptr(), d_fp.as_mut_ptr(), d_fs.as_mut_ptr(), 0, n_pos as i32, nh, hd, kv_stride) };
        assert_eq!(rc, 0, "compress_keys_fp8");
        let rc = unsafe { laiath_turboquant_decompress_keys_fp8(d_fp.as_ptr(), d_fs.as_ptr(), d_scratch.as_mut_ptr(), 0, n_pos as i32, nh, hd) };
        assert_eq!(rc, 0, "decompress_keys_fp8");
        let got = download_bf16(&gpu, &d_scratch, n);
        let c_ref = cossim(&got, &ref_fp8(&keys, n_pos));
        assert!(c_ref > 0.999, "flat fp8 cossim(gpu, ref) {c_ref}");

        // ---- Paged (identity block table), position by position; spans two pages.
        let pn = PAGE + 2;
        let pn_elems = pn * NH * HD;
        let n_blocks = pn.div_ceil(PAGE);
        let rows = n_blocks * PAGE * NH;
        let pkeys = gen_f32(pn_elems, 303, 0.3);
        let pvals = gen_f32(pn_elems, 404, 0.3);
        let bt: Vec<i32> = (0..n_blocks as i32).collect();
        let d_bt = upload(&gpu, &bt);
        let nb = n_blocks as i32;
        let d_pk = gpu.alloc::<u8>(rows * KEY_BYTES).expect("alloc");
        let d_pks = gpu.alloc::<u16>(rows).expect("alloc");
        let d_pv = gpu.alloc::<u8>(rows * VAL_BYTES).expect("alloc");
        let d_pvs = gpu.alloc::<u16>(rows * 2).expect("alloc");
        let d_pf = gpu.alloc::<u8>(rows * KEY_BYTES_FP8).expect("alloc");
        let d_pfs = gpu.alloc::<u16>(rows).expect("alloc");
        let d_one_k = gpu.alloc::<f32>(NH * HD).expect("alloc");
        let d_one_v = gpu.alloc::<f32>(NH * HD).expect("alloc");
        for pos in 0..pn {
            d_one_k.copy_from_host(&pkeys[pos * NH * HD..(pos + 1) * NH * HD]).expect("h2d");
            d_one_v.copy_from_host(&pvals[pos * NH * HD..(pos + 1) * NH * HD]).expect("h2d");
            let p = pos as i32;
            let rc = unsafe { laiath_turboquant_compress_keys_paged(d_one_k.as_ptr(), d_pk.as_mut_ptr(), d_pks.as_mut_ptr(), d_bt.as_ptr(), nb, PAGE as i32, p, nh, hd, kv_stride) };
            assert_eq!(rc, 0, "compress_keys_paged pos={pos}");
            let rc = unsafe { laiath_turboquant_compress_values_paged(d_one_v.as_ptr(), d_pv.as_mut_ptr(), d_pvs.as_mut_ptr(), d_bt.as_ptr(), nb, PAGE as i32, p, nh, hd, kv_stride) };
            assert_eq!(rc, 0, "compress_values_paged pos={pos}");
            let rc = unsafe { laiath_turboquant_compress_keys_fp8_paged(d_one_k.as_ptr(), d_pf.as_mut_ptr(), d_pfs.as_mut_ptr(), d_bt.as_ptr(), nb, PAGE as i32, p, nh, hd, kv_stride) };
            assert_eq!(rc, 0, "compress_keys_fp8_paged pos={pos}");
        }
        gpu.sync();
        let d_ps = gpu.alloc::<u16>(pn_elems).expect("alloc scratch");
        let pnp = pn as i32;

        let rc = unsafe { laiath_turboquant_decompress_keys_paged(d_pk.as_ptr(), d_pks.as_ptr(), d_bt.as_ptr(), d_ps.as_mut_ptr(), d_ck.as_ptr(), nb, PAGE as i32, 0, pnp, nh, hd) };
        assert_eq!(rc, 0, "decompress_keys_paged");
        let got = download_bf16(&gpu, &d_ps, pn_elems);
        let c_ref = cossim(&got, &ref_k3(&pkeys, pn));
        assert!(c_ref > 0.99, "paged K3 cossim(gpu, ref) {c_ref}");

        let rc = unsafe { laiath_turboquant_decompress_values_paged(d_pv.as_ptr(), d_pvs.as_ptr(), d_bt.as_ptr(), d_ps.as_mut_ptr(), d_cv.as_ptr(), nb, PAGE as i32, 0, pnp, nh, hd) };
        assert_eq!(rc, 0, "decompress_values_paged");
        let got = download_bf16(&gpu, &d_ps, pn_elems);
        let c_orig = cossim(&got, &pvals);
        assert!(c_orig > 0.98, "paged V4 cossim(gpu, orig) {c_orig}");

        let rc = unsafe { laiath_turboquant_decompress_keys_fp8_paged(d_pf.as_ptr(), d_pfs.as_ptr(), d_bt.as_ptr(), d_ps.as_mut_ptr(), nb, PAGE as i32, 0, pnp, nh, hd) };
        assert_eq!(rc, 0, "decompress_keys_fp8_paged");
        let got = download_bf16(&gpu, &d_ps, pn_elems);
        let c_ref = cossim(&got, &ref_fp8(&pkeys, pn));
        assert!(c_ref > 0.999, "paged fp8 cossim(gpu, ref) {c_ref}");

        // Counters advanced (only a lower bound: other tests of the binary may bump them too).
        let after = tq_metrics_snapshot();
        assert!(after.0 > before.0 && after.1 > before.1, "compress/decompress call counters did not advance");
        drop(gpu);
    }
}
