// Copyright (C) 2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0

// GPU device runtime — safe Rust wrapper over SYCL FFI.
//
// Provides RAII semantics: GpuDevice manages init/shutdown,
// DeviceBuffer manages device memory allocation/deallocation.

#[cfg(feature = "sycl")]
use std::marker::PhantomData;

// ---------------------------------------------------------------------------
// FFI declarations (from gpu_runtime.cpp)
// ---------------------------------------------------------------------------
// @laiath-trace-BEGIN (auto-generated; regenerate by parsing extern "C" blocks and generating mod raw + timing wrappers)
#[cfg(feature = "sycl")]
mod raw {
    unsafe extern "C" {
        pub fn laiath_gpu_init(device_index: i32) -> i32;
        pub fn laiath_gpu_shutdown();
        pub fn laiath_gpu_reset(device_index: i32) -> i32;
        /// Number of Level-Zero GPU devices visible to the process.
        pub fn laiath_gpu_device_count() -> i32;
        /// Enumerate device `index` without requiring prior `laiath_gpu_init`.
        /// Returns 0 ok, -1 on error (e.g. `index` out of range).
        pub fn laiath_gpu_enumerate_device(
            index: i32,
            name_buf: *mut core::ffi::c_char,
            buf_len: i32,
            out_mem_bytes: *mut i64,
            out_is_integrated: *mut i32,
        ) -> i32;
        pub fn laiath_gpu_device_name(buf: *mut u8, buf_len: i32) -> i32;
        pub fn laiath_gpu_global_mem_size() -> i64;
        pub fn laiath_gpu_sub_group_sizes(sizes: *mut i32, max_count: i32) -> i32;
        pub fn laiath_gpu_malloc_device(bytes: i64) -> *mut u8;
        pub fn laiath_gpu_malloc_device_only(bytes: i64) -> *mut u8;
        pub fn laiath_gpu_free(ptr: *mut u8);
        pub fn laiath_gpu_memcpy_h2d(dst: *mut u8, src: *const u8, bytes: i64) -> i32;
        /// Pre-reserve the pinned H2D bounce arena (fragmentation-immune small
        /// uploads). Call ONCE at engine init before any FADONOR donor-shrink.
        /// Returns 0 ok, -1 on alloc failure.
        pub fn laiath_gpu_h2d_staged_reserve(bytes: i64) -> i32;
        pub fn laiath_gpu_memcpy_d2h(dst: *mut u8, src: *const u8, bytes: i64) -> i32;
        pub fn laiath_gpu_memcpy_d2d(dst: *mut u8, src: *const u8, bytes: i64) -> i32;
        pub fn laiath_gpu_memcpy_d2d_async(dst: *mut u8, src: *const u8, bytes: i64) -> i32;
        pub fn laiath_gpu_sync() -> i32;
        pub fn laiath_gpu_prefetch(ptr: *const u8, bytes: i64) -> i32;
        pub fn laiath_gpu_sync_all() -> i32;
        pub fn laiath_g_ts_tag(id: i32) -> i32;
        pub fn laiath_g_ts_collect(dst: *mut u64, n: i32) -> i32;
        pub fn laiath_gpu_recycle_queue() -> i32;
        pub fn laiath_gpu_set_queue_profiling(on: i32);
        pub fn laiath_gpu_queue_profiling() -> i32;
        pub fn laiath_gpu_is_integrated() -> i32;
        pub fn laiath_gpu_malloc_host(bytes: i64) -> *mut u8;
        pub fn laiath_gpu_memcpy_h2d_async(dst: *mut u8, src: *const u8, bytes: i64) -> i32;
        pub fn laiath_gpu_memcpy_h2d_copy_queue(dst: *mut u8, src: *const u8, bytes: i64) -> i32;
        pub fn laiath_gpu_depend_on_copies() -> i32;
        pub fn laiath_gpu_copy_swap(dev: *mut u8, host_out: *mut u8, host_in: *const u8, bytes: i64) -> i32;
        pub fn laiath_gpu_memcpy_h2d_copy_queue_tiers(dst: *mut u8, src: *const u8, bytes: i64) -> i32;
        pub fn laiath_gpu_memcpy_d2h_copy_queue(host: *mut u8, dev: *const u8, bytes: i64) -> i32;
        pub fn laiath_gpu_depend_on_copies_tiers() -> i32;
        pub fn laiath_gpu_copy_queue_wait_tiers() -> i32;
        pub fn laiath_gpu_copy_queue_wait() -> i32;
        pub fn laiath_gpu_copy_events_pending(which: i32) -> i64;
        pub fn laiath_gpu_prefill_bcs_init(ordinal: *mut i32, index: *mut u32, engines: *mut u32) -> i32;
        pub fn laiath_gpu_memcpy_h2d_bcs(dst: *mut u8, src: *const u8, bytes: i64, after_compute: i32) -> i32;
        pub fn laiath_gpu_device_free_bytes() -> i64;
        pub fn laiath_moe_prefill_gather_soa(
            src_tab: *const *const u8, n_experts: i32,
            planes: *const super::GatherPlane, n_planes: i32,
            dst_base: *mut u8, out_event: *mut u64,
        ) -> i32;
        pub fn laiath_gpu_event_wait_release(ev: u64) -> i32;
        pub fn laiath_gpu_kernel_events_live() -> i64;
        pub fn laiath_moe_resolve_expert_ptrs(
            table_layer: *const u64, topk_idx: *const i32, n_total: i32,
            plane_offs: *const u64, n_planes: i32,
            out_ptrs: *mut u64, cap_total: i32, hits_layer: *mut u32,
        ) -> i32;
        pub fn laiath_moe_resolve_expert_ptrs_smoe(
            table_layer: *const u64, topk_idx: *const i32, n_total: i32,
            plane_offs: *const u64, n_planes: i32,
            out_ptrs: *mut u64, cap_total: i32, hits_layer: *mut u32,
            router_logits: *const f32, n_experts: i32, n_used: i32, logits_stride: i32,
            vram_lo: u64, vram_hi: u64, max_alpha: f32,
            subs_layer: *mut u32, host_demand_layer: *mut u32,
        ) -> i32;
        pub fn laiath_moe_table_apply(table: *mut u64, idx: *const i32, val: *const u64, n: i32) -> i32;
        pub fn laiath_moe_cpu_export(
            ptrs: *mut u64, n_planes: i32, n_total: i32,
            topk_idx: *const i32, topk_wgt: *const f32, x_f32: *const f32,
            seq_len: i32, hidden: i32,
            vram_lo: u64, vram_hi: u64, ring_lo: u64, ring_hi: u64,
            select: i32, desc: *mut u8, seq: u32,
        ) -> i32;
        pub fn laiath_moe_cpu_combine(y: *const f32, accum_bf16: *mut u16, hidden: i32, seq_len: i32) -> i32;
        pub fn laiath_moe_cpu_combine_f32(y: *const f32, out: *mut f32, hidden: i32, seq_len: i32) -> i32;
        /// Diagnostic: zero `n` device-side hash accumulator slots. Async,
        /// enqueued on the in-order queue.
        pub fn laiath_dev_hash_zero(out: *mut u64, n: i32) -> i32;
        /// Diagnostic: accumulate a position-and-value mixed INTEGER checksum
        /// of `src[0..elems)` into `out[slot]`. Async, no synchronization.
        ///
        /// The accumulation is integer (mod 2^64), hence associative and
        /// commutative, hence bit-reproducible independent of GPU scheduling —
        /// which is what makes it usable as an instrument for measuring
        /// nondeterminism. See `sycl/dev_hash_probe.cpp`.
        pub fn laiath_dev_hash_u16(src: *const u16, elems: i64, out: *mut u64, slot: i32) -> i32;
    }
}

#[cfg(not(feature = "sycl"))]
#[allow(dead_code)]
mod raw {}

#[cfg(feature = "sycl")]
#[inline]
#[allow(non_snake_case, clippy::too_many_arguments)]
pub unsafe fn laiath_gpu_init(device_index: i32) -> i32 {
    // K-084 (cache-observability — deleted, no replacement, issue #1177) §7 (issue #224): API-compat no-op. The fallback counter is now
    // owned C++-side (sycl/gpu_runtime.cpp) and zero-initialised at DLL
    // load — no explicit init step required. Call kept for ABI stability.
    crate::fallback::init();
    if !crate::trace::enabled() {
        return unsafe { raw::laiath_gpu_init(device_index) };
    }
    let t0 = crate::trace::now_ns();
    let rc = unsafe { raw::laiath_gpu_init(device_index) };
    let dur = crate::trace::now_ns() - t0;
    let shape = format!("device_index={device_index}");
    crate::trace::record("laiath_gpu_init", "", "", &shape, t0, dur);
    rc
}

#[cfg(feature = "sycl")]
#[inline]
#[allow(non_snake_case, clippy::too_many_arguments)]
pub unsafe fn laiath_gpu_shutdown() {
    if !crate::trace::enabled() {
        return unsafe { raw::laiath_gpu_shutdown() };
    }
    let t0 = crate::trace::now_ns();
    let rc = unsafe { raw::laiath_gpu_shutdown() };
    let dur = crate::trace::now_ns() - t0;
    let shape = String::new();
    crate::trace::record("laiath_gpu_shutdown", "", "", &shape, t0, dur);
    rc
}

/// Device-fault recovery: tear down and rebuild all SYCL queues + oneDNN state
/// after a caught device-level GPU fault. See `GpuDevice::reset`.
#[cfg(feature = "sycl")]
#[inline]
#[allow(non_snake_case, clippy::too_many_arguments)]
pub unsafe fn laiath_gpu_reset(device_index: i32) -> i32 {
    if !crate::trace::enabled() {
        return unsafe { raw::laiath_gpu_reset(device_index) };
    }
    let t0 = crate::trace::now_ns();
    let rc = unsafe { raw::laiath_gpu_reset(device_index) };
    let dur = crate::trace::now_ns() - t0;
    let shape = format!("device_index={device_index}");
    crate::trace::record("laiath_gpu_reset", "", "", &shape, t0, dur);
    rc
}

#[cfg(feature = "sycl")]
#[inline]
#[allow(non_snake_case, clippy::too_many_arguments)]
pub unsafe fn laiath_gpu_device_name(buf: *mut u8, buf_len: i32) -> i32 {
    if !crate::trace::enabled() {
        return unsafe { raw::laiath_gpu_device_name(buf, buf_len) };
    }
    let t0 = crate::trace::now_ns();
    let rc = unsafe { raw::laiath_gpu_device_name(buf, buf_len) };
    let dur = crate::trace::now_ns() - t0;
    let shape = format!("buf_len={buf_len}");
    crate::trace::record("laiath_gpu_device_name", "", "u8", &shape, t0, dur);
    rc
}

#[cfg(feature = "sycl")]
#[inline]
#[allow(non_snake_case, clippy::too_many_arguments)]
pub unsafe fn laiath_gpu_global_mem_size() -> i64 {
    if !crate::trace::enabled() {
        return unsafe { raw::laiath_gpu_global_mem_size() };
    }
    let t0 = crate::trace::now_ns();
    let rc = unsafe { raw::laiath_gpu_global_mem_size() };
    let dur = crate::trace::now_ns() - t0;
    let shape = String::new();
    crate::trace::record("laiath_gpu_global_mem_size", "", "", &shape, t0, dur);
    rc
}

#[cfg(feature = "sycl")]
#[inline]
#[allow(non_snake_case, clippy::too_many_arguments)]
pub unsafe fn laiath_gpu_sub_group_sizes(sizes: *mut i32, max_count: i32) -> i32 {
    if !crate::trace::enabled() {
        return unsafe { raw::laiath_gpu_sub_group_sizes(sizes, max_count) };
    }
    let t0 = crate::trace::now_ns();
    let rc = unsafe { raw::laiath_gpu_sub_group_sizes(sizes, max_count) };
    let dur = crate::trace::now_ns() - t0;
    let shape = format!("max_count={max_count}");
    crate::trace::record("laiath_gpu_sub_group_sizes", "", "i32", &shape, t0, dur);
    rc
}

/// Diagnostic gate for USM caller-tracing. Mirrors the C++ `LAIATH_USM_TRACE`
/// check in `gpu_runtime.cpp` so the Rust-side `[USM_CALLER]` lines interleave
/// with the C++ `[USM_TRACE] shared +...` lines on the same run. Read once.
#[cfg(feature = "sycl")]
fn usm_trace_enabled() -> bool {
    static CACHED: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *CACHED.get_or_init(|| {
        laiath_diag::diag_env!("LAIATH_USM_TRACE")
            .map(|s| s.starts_with('1'))
            .unwrap_or(false)
    })
}

/// LAIATH_USM_DEVICE_ONLY=1 — on a DISCRETE GPU, route `GpuDevice::alloc`
/// through `malloc_device` instead of the default `malloc_shared`.
///
/// Diagnostic/experimental (DFlash2 R2R investigation). Scoped to
/// `GpuDevice::alloc` ONLY: `DeviceArena` deliberately chooses its own
/// shared-vs-device-only policy (see `DeviceArena::new`), so widening this
/// would break weight loading. Default (env unset) is byte-identical to
/// today.
#[cfg(feature = "sycl")]
fn usm_device_only_override() -> bool {
    static CACHED: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *CACHED.get_or_init(|| {
        let on = std::env::var("LAIATH_USM_DEVICE_ONLY").ok().as_deref() == Some("1");
        if !on {
            return false;
        }
        // laiath_gpu_is_integrated() returns 1 for integrated UMA (see
        // GpuDevice::platform_kind above), so discrete == rc != 1.
        let rc = unsafe { laiath_gpu_is_integrated() };
        let discrete = rc != 1;
        if !discrete {
            eprintln!("[LAIATH] LAIATH_USM_DEVICE_ONLY ignored: integrated GPU (shared USM is correct there)");
        } else {
            let pats = usm_device_only_match();
            if pats.is_empty() {
                eprintln!(
                    "[LAIATH] LAIATH_USM_DEVICE_ONLY ACTIVE but LAIATH_USM_DEVICE_ONLY_MATCH is \
                     empty — override applies to nothing (safe default; set \
                     LAIATH_USM_DEVICE_ONLY_MATCH to scope it, e.g. \
                     \"drafts/dflash.rs,spec_decode/dflash2.rs\")"
                );
            } else {
                eprintln!(
                    "[LAIATH] LAIATH_USM_DEVICE_ONLY ACTIVE: GpuDevice::alloc -> malloc_device (match={:?})",
                    pats
                );
            }
        }
        discrete
    })
}

/// LAIATH_USM_DEVICE_ONLY=1 plus LAIATH_USM_DEVICE_ONLY_MATCH=<comma-list>.
/// The override applies ONLY to allocations whose caller file path contains one
/// of the substrings. Unset MATCH => override applies to nothing (safe default,
/// after the engine-wide variant crashed in an unrelated subsystem — see
/// investigation notes). Example: LAIATH_USM_DEVICE_ONLY_MATCH="drafts/dflash.rs,spec_decode/dflash2.rs"
/// scopes the override to just the DFlash2 draft path.
#[cfg(feature = "sycl")]
fn usm_device_only_match() -> &'static Vec<String> {
    static CACHED: std::sync::OnceLock<Vec<String>> = std::sync::OnceLock::new();
    CACHED.get_or_init(|| {
        std::env::var("LAIATH_USM_DEVICE_ONLY_MATCH")
            .map(|s| s.split(',').filter(|p| !p.is_empty()).map(str::to_string).collect())
            .unwrap_or_default()
    })
}

#[cfg(feature = "sycl")]
#[inline]
#[track_caller]
#[allow(non_snake_case, clippy::too_many_arguments)]
pub unsafe fn laiath_gpu_malloc_device(bytes: i64) -> *mut u8 {
    // USM residency caller-tracing (env-gated). This module fn is the single
    // chokepoint every shared USM alloc funnels through (GpuDevice::alloc,
    // raw_malloc_device, DeviceArena::new). `#[track_caller]` here and on those
    // entry points forwards the origin call site so the climbing live-alloc
    // count can be attributed to a Rust file:line. Diagnostic only — no
    // allocation behavior changes.
    if usm_trace_enabled() {
        let c = std::panic::Location::caller();
        eprintln!(
            "[USM_CALLER] laiath_gpu_malloc_device bytes={bytes} <- {}:{}",
            c.file(),
            c.line()
        );
    }
    if !crate::trace::enabled() {
        return unsafe { raw::laiath_gpu_malloc_device(bytes) };
    }
    let t0 = crate::trace::now_ns();
    let rc = unsafe { raw::laiath_gpu_malloc_device(bytes) };
    let dur = crate::trace::now_ns() - t0;
    let shape = format!("bytes={bytes}");
    crate::trace::record("laiath_gpu_malloc_device", "", "", &shape, t0, dur);
    rc
}

#[cfg(feature = "sycl")]
#[inline]
#[allow(non_snake_case, clippy::too_many_arguments)]
unsafe fn laiath_gpu_malloc_device_only(bytes: i64) -> *mut u8 {
    if !crate::trace::enabled() {
        return unsafe { raw::laiath_gpu_malloc_device_only(bytes) };
    }
    let t0 = crate::trace::now_ns();
    let rc = unsafe { raw::laiath_gpu_malloc_device_only(bytes) };
    let dur = crate::trace::now_ns() - t0;
    let shape = format!("bytes={bytes}");
    crate::trace::record("laiath_gpu_malloc_device_only", "", "", &shape, t0, dur);
    rc
}

#[cfg(feature = "sycl")]
#[inline]
#[allow(non_snake_case, clippy::too_many_arguments)]
pub unsafe fn laiath_gpu_free(ptr: *mut u8) {
    if !crate::trace::enabled() {
        return unsafe { raw::laiath_gpu_free(ptr) };
    }
    let t0 = crate::trace::now_ns();
    let rc = unsafe { raw::laiath_gpu_free(ptr) };
    let dur = crate::trace::now_ns() - t0;
    let shape = String::new();
    crate::trace::record("laiath_gpu_free", "", "u8", &shape, t0, dur);
    rc
}

#[cfg(feature = "sycl")]
#[inline]
#[allow(non_snake_case, clippy::too_many_arguments)]
pub unsafe fn laiath_gpu_memcpy_h2d(dst: *mut u8, src: *const u8, bytes: i64) -> i32 {
    if !crate::trace::enabled() {
        return unsafe { raw::laiath_gpu_memcpy_h2d(dst, src, bytes) };
    }
    let t0 = crate::trace::now_ns();
    let rc = unsafe { raw::laiath_gpu_memcpy_h2d(dst, src, bytes) };
    let dur = crate::trace::now_ns() - t0;
    let shape = format!("bytes={bytes}");
    crate::trace::record("laiath_gpu_memcpy_h2d", "u8", "u8", &shape, t0, dur);
    rc
}

/// Pre-reserve the pinned H2D bounce arena. Call once at engine init (before
/// the FADONOR donor-shrink). Safe wrapper over the FFI; returns 0 on success.
#[cfg(feature = "sycl")]
#[inline]
pub fn laiath_gpu_h2d_staged_reserve(bytes: i64) -> i32 {
    unsafe { raw::laiath_gpu_h2d_staged_reserve(bytes) }
}

#[cfg(feature = "sycl")]
#[inline]
#[allow(non_snake_case, clippy::too_many_arguments)]
pub unsafe fn laiath_gpu_memcpy_d2h(dst: *mut u8, src: *const u8, bytes: i64) -> i32 {
    if !crate::trace::enabled() {
        return unsafe { raw::laiath_gpu_memcpy_d2h(dst, src, bytes) };
    }
    let t0 = crate::trace::now_ns();
    let rc = unsafe { raw::laiath_gpu_memcpy_d2h(dst, src, bytes) };
    let dur = crate::trace::now_ns() - t0;
    let shape = format!("bytes={bytes}");
    crate::trace::record("laiath_gpu_memcpy_d2h", "u8", "u8", &shape, t0, dur);
    rc
}

#[cfg(feature = "sycl")]
#[inline]
#[allow(non_snake_case, clippy::too_many_arguments)]
pub unsafe fn laiath_gpu_memcpy_d2d(dst: *mut u8, src: *const u8, bytes: i64) -> i32 {
    if !crate::trace::enabled() {
        return unsafe { raw::laiath_gpu_memcpy_d2d(dst, src, bytes) };
    }
    let t0 = crate::trace::now_ns();
    let rc = unsafe { raw::laiath_gpu_memcpy_d2d(dst, src, bytes) };
    let dur = crate::trace::now_ns() - t0;
    let shape = format!("bytes={bytes}");
    crate::trace::record("laiath_gpu_memcpy_d2d", "u8", "u8", &shape, t0, dur);
    rc
}

/// Async device->device copy on the in-order main queue (no per-copy queue
/// drain). The next kernel submitted to the same queue orders itself after it,
/// so a batch of these copies followed by one kernel needs only that kernel's
/// implicit drain — not one drain per copy. Used by the MoE expert-gather (#5).
#[cfg(feature = "sycl")]
#[inline]
#[allow(non_snake_case, clippy::too_many_arguments)]
pub unsafe fn laiath_gpu_memcpy_d2d_async(dst: *mut u8, src: *const u8, bytes: i64) -> i32 {
    if !crate::trace::enabled() {
        return unsafe { raw::laiath_gpu_memcpy_d2d_async(dst, src, bytes) };
    }
    let t0 = crate::trace::now_ns();
    let rc = unsafe { raw::laiath_gpu_memcpy_d2d_async(dst, src, bytes) };
    let dur = crate::trace::now_ns() - t0;
    let shape = format!("bytes={bytes}");
    crate::trace::record("laiath_gpu_memcpy_d2d_async", "u8", "u8", &shape, t0, dur);
    rc
}


#[cfg(feature = "sycl")]
#[inline]
#[allow(non_snake_case, clippy::too_many_arguments)]
pub unsafe fn laiath_gpu_sync() -> i32 {
    if !crate::trace::enabled() {
        return unsafe { raw::laiath_gpu_sync() };
    }
    let t0 = crate::trace::now_ns();
    let rc = unsafe { raw::laiath_gpu_sync() };
    let dur = crate::trace::now_ns() - t0;
    let shape = String::new();
    crate::trace::record("laiath_gpu_sync", "", "", &shape, t0, dur);
    rc
}

/// Wanted `enable_profiling` state of the main + MoE queues; call before the first init
/// (and it also applies to `recycle_queue`). Never called = profiling on.
#[cfg(feature = "sycl")]
pub fn set_queue_profiling(on: bool) {
    unsafe { raw::laiath_gpu_set_queue_profiling(on as i32) }
}

/// Profiling state read from the created queues: bit0 main, bit1 MoE (3 = both, 0 = neither); -1 before init.
#[cfg(feature = "sycl")]
pub fn queue_profiling() -> i32 {
    unsafe { raw::laiath_gpu_queue_profiling() }
}

#[cfg(feature = "sycl")]
#[inline]
#[allow(non_snake_case, clippy::too_many_arguments)]
pub unsafe fn laiath_gpu_prefetch(ptr: *const u8, bytes: i64) -> i32 {
    if !crate::trace::enabled() {
        return unsafe { raw::laiath_gpu_prefetch(ptr, bytes) };
    }
    let t0 = crate::trace::now_ns();
    let rc = unsafe { raw::laiath_gpu_prefetch(ptr, bytes) };
    let dur = crate::trace::now_ns() - t0;
    let shape = format!("bytes={bytes}");
    crate::trace::record("laiath_gpu_prefetch", "u8", "", &shape, t0, dur);
    rc
}



#[cfg(feature = "sycl")]
#[inline]
#[allow(non_snake_case, clippy::too_many_arguments)]
pub unsafe fn laiath_gpu_sync_all() -> i32 {
    if !crate::trace::enabled() {
        return unsafe { raw::laiath_gpu_sync_all() };
    }
    let t0 = crate::trace::now_ns();
    let rc = unsafe { raw::laiath_gpu_sync_all() };
    let dur = crate::trace::now_ns() - t0;
    let shape = String::new();
    crate::trace::record("laiath_gpu_sync_all", "", "", &shape, t0, dur);
    rc
}

/// q4m_dec G3 segment timestamp tag (`LAIATH_G_TS`, diagnostic): see gpu_runtime.cpp.
#[cfg(feature = "sycl")]
pub unsafe fn laiath_g_ts_tag(id: i32) -> i32 { unsafe { raw::laiath_g_ts_tag(id) } }
#[cfg(feature = "sycl")]
pub unsafe fn laiath_g_ts_collect(dst: *mut u64, n: i32) -> i32 { unsafe { raw::laiath_g_ts_collect(dst, n) } }

#[cfg(feature = "sycl")]
#[inline]
#[allow(non_snake_case, clippy::too_many_arguments)]
pub unsafe fn laiath_gpu_recycle_queue() -> i32 {
    if !crate::trace::enabled() {
        return unsafe { raw::laiath_gpu_recycle_queue() };
    }
    let t0 = crate::trace::now_ns();
    let rc = unsafe { raw::laiath_gpu_recycle_queue() };
    let dur = crate::trace::now_ns() - t0;
    let shape = String::new();
    crate::trace::record("laiath_gpu_recycle_queue", "", "", &shape, t0, dur);
    rc
}



#[cfg(feature = "sycl")]
#[inline]
#[allow(non_snake_case, clippy::too_many_arguments)]
pub unsafe fn laiath_gpu_is_integrated() -> i32 {
    if !crate::trace::enabled() {
        return unsafe { raw::laiath_gpu_is_integrated() };
    }
    let t0 = crate::trace::now_ns();
    let rc = unsafe { raw::laiath_gpu_is_integrated() };
    let dur = crate::trace::now_ns() - t0;
    let shape = String::new();
    crate::trace::record("laiath_gpu_is_integrated", "", "", &shape, t0, dur);
    rc
}


#[cfg(feature = "sycl")]
#[inline]
#[allow(non_snake_case, clippy::too_many_arguments)]
pub unsafe fn laiath_gpu_malloc_host(bytes: i64) -> *mut u8 {
    if !crate::trace::enabled() {
        return unsafe { raw::laiath_gpu_malloc_host(bytes) };
    }
    let t0 = crate::trace::now_ns();
    let rc = unsafe { raw::laiath_gpu_malloc_host(bytes) };
    let dur = crate::trace::now_ns() - t0;
    let shape = format!("bytes={bytes}");
    crate::trace::record("laiath_gpu_malloc_host", "", "", &shape, t0, dur);
    rc
}

#[cfg(feature = "sycl")]
#[inline]
#[allow(non_snake_case, clippy::too_many_arguments)]
pub unsafe fn laiath_gpu_memcpy_h2d_async(dst: *mut u8, src: *const u8, bytes: i64) -> i32 {
    if !crate::trace::enabled() {
        return unsafe { raw::laiath_gpu_memcpy_h2d_async(dst, src, bytes) };
    }
    let t0 = crate::trace::now_ns();
    let rc = unsafe { raw::laiath_gpu_memcpy_h2d_async(dst, src, bytes) };
    let dur = crate::trace::now_ns() - t0;
    let shape = format!("bytes={bytes}");
    crate::trace::record("laiath_gpu_memcpy_h2d_async", "u8", "u8", &shape, t0, dur);
    rc
}

#[cfg(feature = "sycl")]
#[inline]
#[allow(non_snake_case, clippy::too_many_arguments)]
pub unsafe fn laiath_gpu_memcpy_h2d_copy_queue(dst: *mut u8, src: *const u8, bytes: i64) -> i32 {
    if !crate::trace::enabled() {
        return unsafe { raw::laiath_gpu_memcpy_h2d_copy_queue(dst, src, bytes) };
    }
    let t0 = crate::trace::now_ns();
    let rc = unsafe { raw::laiath_gpu_memcpy_h2d_copy_queue(dst, src, bytes) };
    let dur = crate::trace::now_ns() - t0;
    let shape = format!("bytes={bytes}");
    crate::trace::record("laiath_gpu_memcpy_h2d_copy_queue", "u8", "u8", &shape, t0, dur);
    rc
}

#[cfg(feature = "sycl")]
#[inline]
#[allow(non_snake_case, clippy::too_many_arguments)]
pub unsafe fn laiath_gpu_memcpy_h2d_bcs(dst: *mut u8, src: *const u8, bytes: i64, after_compute: i32) -> i32 {
    if !crate::trace::enabled() {
        return unsafe { raw::laiath_gpu_memcpy_h2d_bcs(dst, src, bytes, after_compute) };
    }
    let t0 = crate::trace::now_ns();
    let rc = unsafe { raw::laiath_gpu_memcpy_h2d_bcs(dst, src, bytes, after_compute) };
    let dur = crate::trace::now_ns() - t0;
    let shape = format!("bytes={bytes}");
    crate::trace::record("laiath_gpu_memcpy_h2d_bcs", "u8", "u8", &shape, t0, dur);
    rc
}


#[cfg(feature = "sycl")]
#[inline]
#[allow(non_snake_case, clippy::too_many_arguments)]
pub unsafe fn laiath_gpu_depend_on_copies() -> i32 {
    if !crate::trace::enabled() {
        return unsafe { raw::laiath_gpu_depend_on_copies() };
    }
    let t0 = crate::trace::now_ns();
    let rc = unsafe { raw::laiath_gpu_depend_on_copies() };
    let dur = crate::trace::now_ns() - t0;
    let shape = String::new();
    crate::trace::record("laiath_gpu_depend_on_copies", "", "", &shape, t0, dur);
    rc
}

// Hand-added (no generator script exists in the repo) in the pattern above.
#[cfg(feature = "sycl")]
#[inline]
#[allow(non_snake_case, clippy::too_many_arguments)]
pub unsafe fn laiath_gpu_copy_swap(dev: *mut u8, host_out: *mut u8, host_in: *const u8, bytes: i64) -> i32 {
    if !crate::trace::enabled() {
        return unsafe { raw::laiath_gpu_copy_swap(dev, host_out, host_in, bytes) };
    }
    let t0 = crate::trace::now_ns();
    let rc = unsafe { raw::laiath_gpu_copy_swap(dev, host_out, host_in, bytes) };
    let dur = crate::trace::now_ns() - t0;
    let shape = format!("bytes={bytes}");
    crate::trace::record("laiath_gpu_copy_swap", "u8", "u8", &shape, t0, dur);
    rc
}

#[cfg(feature = "sycl")]
#[inline]
#[allow(non_snake_case, clippy::too_many_arguments)]
pub unsafe fn laiath_gpu_memcpy_h2d_copy_queue_tiers(dst: *mut u8, src: *const u8, bytes: i64) -> i32 {
    if !crate::trace::enabled() {
        return unsafe { raw::laiath_gpu_memcpy_h2d_copy_queue_tiers(dst, src, bytes) };
    }
    let t0 = crate::trace::now_ns();
    let rc = unsafe { raw::laiath_gpu_memcpy_h2d_copy_queue_tiers(dst, src, bytes) };
    let dur = crate::trace::now_ns() - t0;
    let shape = format!("bytes={bytes}");
    crate::trace::record("laiath_gpu_memcpy_h2d_copy_queue_tiers", "u8", "u8", &shape, t0, dur);
    rc
}

#[cfg(feature = "sycl")]
#[inline]
#[allow(non_snake_case, clippy::too_many_arguments)]
pub unsafe fn laiath_gpu_memcpy_d2h_copy_queue(host: *mut u8, dev: *const u8, bytes: i64) -> i32 {
    if !crate::trace::enabled() {
        return unsafe { raw::laiath_gpu_memcpy_d2h_copy_queue(host, dev, bytes) };
    }
    let t0 = crate::trace::now_ns();
    let rc = unsafe { raw::laiath_gpu_memcpy_d2h_copy_queue(host, dev, bytes) };
    let dur = crate::trace::now_ns() - t0;
    let shape = format!("bytes={bytes}");
    crate::trace::record("laiath_gpu_memcpy_d2h_copy_queue", "u8", "u8", &shape, t0, dur);
    rc
}

#[cfg(feature = "sycl")]
#[inline]
#[allow(non_snake_case, clippy::too_many_arguments)]
pub unsafe fn laiath_gpu_depend_on_copies_tiers() -> i32 {
    if !crate::trace::enabled() {
        return unsafe { raw::laiath_gpu_depend_on_copies_tiers() };
    }
    let t0 = crate::trace::now_ns();
    let rc = unsafe { raw::laiath_gpu_depend_on_copies_tiers() };
    let dur = crate::trace::now_ns() - t0;
    let shape = String::new();
    crate::trace::record("laiath_gpu_depend_on_copies_tiers", "", "", &shape, t0, dur);
    rc
}

#[cfg(feature = "sycl")]
#[inline]
#[allow(non_snake_case, clippy::too_many_arguments)]
pub unsafe fn laiath_gpu_copy_queue_wait_tiers() -> i32 {
    if !crate::trace::enabled() {
        return unsafe { raw::laiath_gpu_copy_queue_wait_tiers() };
    }
    let t0 = crate::trace::now_ns();
    let rc = unsafe { raw::laiath_gpu_copy_queue_wait_tiers() };
    let dur = crate::trace::now_ns() - t0;
    let shape = String::new();
    crate::trace::record("laiath_gpu_copy_queue_wait_tiers", "", "", &shape, t0, dur);
    rc
}

#[cfg(feature = "sycl")]
#[inline]
#[allow(non_snake_case, clippy::too_many_arguments)]
pub unsafe fn laiath_gpu_copy_queue_wait() -> i32 {
    if !crate::trace::enabled() {
        return unsafe { raw::laiath_gpu_copy_queue_wait() };
    }
    let t0 = crate::trace::now_ns();
    let rc = unsafe { raw::laiath_gpu_copy_queue_wait() };
    let dur = crate::trace::now_ns() - t0;
    let shape = String::new();
    crate::trace::record("laiath_gpu_copy_queue_wait", "", "", &shape, t0, dur);
    rc
}

#[cfg(feature = "sycl")]
#[inline]
#[allow(non_snake_case, clippy::too_many_arguments)]
pub unsafe fn laiath_moe_prefill_gather_soa(src_tab: *const *const u8, n_experts: i32, planes: *const GatherPlane, n_planes: i32, dst_base: *mut u8, out_event: *mut u64) -> i32 {
    if !crate::trace::enabled() {
        return unsafe { raw::laiath_moe_prefill_gather_soa(src_tab, n_experts, planes, n_planes, dst_base, out_event) };
    }
    let t0 = crate::trace::now_ns();
    let rc = unsafe { raw::laiath_moe_prefill_gather_soa(src_tab, n_experts, planes, n_planes, dst_base, out_event) };
    let dur = crate::trace::now_ns() - t0;
    let shape = format!("n_experts={n_experts},n_planes={n_planes}");
    crate::trace::record("laiath_moe_prefill_gather_soa", "u8", "u8", &shape, t0, dur);
    rc
}

#[cfg(feature = "sycl")]
#[inline]
#[allow(non_snake_case, clippy::too_many_arguments)]
pub unsafe fn laiath_gpu_event_wait_release(ev: u64) -> i32 {
    if !crate::trace::enabled() {
        return unsafe { raw::laiath_gpu_event_wait_release(ev) };
    }
    let t0 = crate::trace::now_ns();
    let rc = unsafe { raw::laiath_gpu_event_wait_release(ev) };
    let dur = crate::trace::now_ns() - t0;
    let shape = String::new();
    crate::trace::record("laiath_gpu_event_wait_release", "", "", &shape, t0, dur);
    rc
}

#[cfg(feature = "sycl")]
#[inline]
#[allow(non_snake_case, clippy::too_many_arguments)]
pub unsafe fn laiath_moe_resolve_expert_ptrs(table_layer: *const u64, topk_idx: *const i32, n_total: i32, plane_offs: *const u64, n_planes: i32, out_ptrs: *mut u64, cap_total: i32, hits_layer: *mut u32) -> i32 {
    if !crate::trace::enabled() {
        return unsafe { raw::laiath_moe_resolve_expert_ptrs(table_layer, topk_idx, n_total, plane_offs, n_planes, out_ptrs, cap_total, hits_layer) };
    }
    let t0 = crate::trace::now_ns();
    let rc = unsafe { raw::laiath_moe_resolve_expert_ptrs(table_layer, topk_idx, n_total, plane_offs, n_planes, out_ptrs, cap_total, hits_layer) };
    let dur = crate::trace::now_ns() - t0;
    let shape = format!("n_total={n_total},n_planes={n_planes}");
    crate::trace::record("laiath_moe_resolve_expert_ptrs", "u64", "u64", &shape, t0, dur);
    rc
}

#[cfg(feature = "sycl")]
#[inline]
#[allow(non_snake_case, clippy::too_many_arguments)]
pub unsafe fn laiath_moe_resolve_expert_ptrs_smoe(table_layer: *const u64, topk_idx: *const i32, n_total: i32, plane_offs: *const u64, n_planes: i32, out_ptrs: *mut u64, cap_total: i32, hits_layer: *mut u32, router_logits: *const f32, n_experts: i32, n_used: i32, logits_stride: i32, vram_lo: u64, vram_hi: u64, max_alpha: f32, subs_layer: *mut u32, host_demand_layer: *mut u32) -> i32 {
    if !crate::trace::enabled() {
        return unsafe { raw::laiath_moe_resolve_expert_ptrs_smoe(table_layer, topk_idx, n_total, plane_offs, n_planes, out_ptrs, cap_total, hits_layer, router_logits, n_experts, n_used, logits_stride, vram_lo, vram_hi, max_alpha, subs_layer, host_demand_layer) };
    }
    let t0 = crate::trace::now_ns();
    let rc = unsafe { raw::laiath_moe_resolve_expert_ptrs_smoe(table_layer, topk_idx, n_total, plane_offs, n_planes, out_ptrs, cap_total, hits_layer, router_logits, n_experts, n_used, logits_stride, vram_lo, vram_hi, max_alpha, subs_layer, host_demand_layer) };
    let dur = crate::trace::now_ns() - t0;
    let shape = format!("n_total={n_total},n_planes={n_planes},n_experts={n_experts},n_used={n_used},logits_stride={logits_stride}");
    crate::trace::record("laiath_moe_resolve_expert_ptrs_smoe", "u64", "u64", &shape, t0, dur);
    rc
}

#[cfg(feature = "sycl")]
#[inline]
#[allow(non_snake_case, clippy::too_many_arguments)]
pub unsafe fn laiath_moe_table_apply(table: *mut u64, idx: *const i32, val: *const u64, n: i32) -> i32 {
    if !crate::trace::enabled() {
        return unsafe { raw::laiath_moe_table_apply(table, idx, val, n) };
    }
    let t0 = crate::trace::now_ns();
    let rc = unsafe { raw::laiath_moe_table_apply(table, idx, val, n) };
    let dur = crate::trace::now_ns() - t0;
    let shape = format!("n={n}");
    crate::trace::record("laiath_moe_table_apply", "u64", "u64", &shape, t0, dur);
    rc
}

#[cfg(feature = "sycl")]
#[inline]
#[allow(non_snake_case, clippy::too_many_arguments)]
pub unsafe fn laiath_moe_cpu_export(ptrs: *mut u64, n_planes: i32, n_total: i32, topk_idx: *const i32, topk_wgt: *const f32, x_f32: *const f32, seq_len: i32, hidden: i32, vram_lo: u64, vram_hi: u64, ring_lo: u64, ring_hi: u64, select: i32, desc: *mut u8, seq: u32) -> i32 {
    if !crate::trace::enabled() {
        return unsafe { raw::laiath_moe_cpu_export(ptrs, n_planes, n_total, topk_idx, topk_wgt, x_f32, seq_len, hidden, vram_lo, vram_hi, ring_lo, ring_hi, select, desc, seq) };
    }
    let t0 = crate::trace::now_ns();
    let rc = unsafe { raw::laiath_moe_cpu_export(ptrs, n_planes, n_total, topk_idx, topk_wgt, x_f32, seq_len, hidden, vram_lo, vram_hi, ring_lo, ring_hi, select, desc, seq) };
    let dur = crate::trace::now_ns() - t0;
    let shape = format!("n_total={n_total},n_planes={n_planes},seq_len={seq_len},hidden={hidden}");
    crate::trace::record("laiath_moe_cpu_export", "u64", "u8", &shape, t0, dur);
    rc
}

#[cfg(feature = "sycl")]
#[inline]
#[allow(non_snake_case, clippy::too_many_arguments)]
pub unsafe fn laiath_moe_cpu_combine(y: *const f32, accum_bf16: *mut u16, hidden: i32, seq_len: i32) -> i32 {
    if !crate::trace::enabled() {
        return unsafe { raw::laiath_moe_cpu_combine(y, accum_bf16, hidden, seq_len) };
    }
    let t0 = crate::trace::now_ns();
    let rc = unsafe { raw::laiath_moe_cpu_combine(y, accum_bf16, hidden, seq_len) };
    let dur = crate::trace::now_ns() - t0;
    let shape = format!("hidden={hidden},seq_len={seq_len}");
    crate::trace::record("laiath_moe_cpu_combine", "f32", "u16", &shape, t0, dur);
    rc
}

#[cfg(feature = "sycl")]
#[inline]
#[allow(non_snake_case, clippy::too_many_arguments)]
pub unsafe fn laiath_moe_cpu_combine_f32(y: *const f32, out: *mut f32, hidden: i32, seq_len: i32) -> i32 {
    if !crate::trace::enabled() {
        return unsafe { raw::laiath_moe_cpu_combine_f32(y, out, hidden, seq_len) };
    }
    let t0 = crate::trace::now_ns();
    let rc = unsafe { raw::laiath_moe_cpu_combine_f32(y, out, hidden, seq_len) };
    let dur = crate::trace::now_ns() - t0;
    let shape = format!("hidden={hidden},seq_len={seq_len}");
    crate::trace::record("laiath_moe_cpu_combine_f32", "f32", "f32", &shape, t0, dur);
    rc
}

// @laiath-trace-END

// ---------------------------------------------------------------------------
// Forward-boundary markers (perf-visibility #606, gap G2 device half).
//
// Hand-maintained (OUTSIDE the @laiath-trace auto-gen block): these markers are
// fire-and-forget scaffolding and are deliberately NOT trace-wrapped — wrapping
// them would record the marker as a regular kernel event AND, with
// LAIATH_TRACE_SYNC, force a host sync that defeats the fire-and-forget intent.
//
// The C ABI `laiath_fwd_marker(kind)` submits a ~1µs no-op kernel on the active
// in-order queue. Its distinctly named functor type yields a stable demangled
// name `LaiathFwdMarker_<type>` in the unitrace DEVICE timeline, bracketing the
// forward so per-forward-type device-time attribution becomes possible. The
// markers fire ONLY when markers are enabled (see `markers_enabled`), so they
// are zero cost in production.
// ---------------------------------------------------------------------------

#[cfg(feature = "sycl")]
unsafe extern "C" {
    fn laiath_fwd_marker(kind: i32) -> i32;
}

/// Forward TYPE selector for [`fwd_marker`]. The discriminant is the `kind` the
/// C ABI uses to pick the distinctly named device kernel functor. Keep in sync
/// with the `switch` in `sycl/gpu_runtime.cpp::laiath_fwd_marker`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[repr(i32)]
pub enum FwdMarker {
    /// `LaiathFwdMarker_prefill_with_cache`
    PrefillWithCache = 0,
    /// `LaiathFwdMarker_chunk_prefill`
    ChunkPrefill = 1,
    /// `LaiathFwdMarker_mtp_prefill`
    MtpPrefill = 2,
    /// `LaiathFwdMarker_mtp_verify`
    MtpVerify = 3,
    /// `LaiathFwdMarker_decode`
    Decode = 4,
    /// `LaiathFwdMarker_mtp_draft`
    MtpDraft = 5,
}

/// Whether forward-boundary markers should be emitted. Read once, cached.
///
/// On if EITHER the kernel tracer is on (`LAIATH_TRACE_KERNELS`, via
/// [`crate::trace::enabled`]) OR the dedicated `LAIATH_FWD_MARKERS=1` is set —
/// so a unitrace-only device capture (no JSONL host trace) can still get the
/// device boundary labels without paying for full host tracing.
#[inline]
pub fn markers_enabled() -> bool {
    use std::sync::OnceLock;
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| {
        crate::trace::enabled()
            || matches!(
                laiath_diag::diag_env!("LAIATH_FWD_MARKERS").as_deref(),
                Ok("1") | Ok("true") | Ok("TRUE") | Ok("yes")
            )
    })
}

/// Emit a forward-boundary marker kernel on the active in-order SYCL queue.
///
/// Fire-and-forget: returns immediately, never blocks the host, and is a no-op
/// (no dispatch at all) unless [`markers_enabled`] is true. Call from a forward
/// entry fn alongside the host-side `trace::FwdScope` so the device timeline and
/// the host `fwd` tags see the same sequence of boundaries (paired by order).
///
/// The non-sycl build is a pure no-op.
#[inline]
pub fn fwd_marker(kind: FwdMarker) {
    #[cfg(feature = "sycl")]
    {
        if !markers_enabled() {
            return;
        }
        // SAFETY: C ABI takes a plain i32; the queue/counter lifetime is owned
        // C++-side. Fire-and-forget — no pointers cross the boundary.
        let _ = unsafe { laiath_fwd_marker(kind as i32) };
    }
    #[cfg(not(feature = "sycl"))]
    {
        let _ = kind;
    }
}

// ---------------------------------------------------------------------------
// Error type
// ---------------------------------------------------------------------------

#[derive(Debug, thiserror::Error)]
pub enum GpuError {
    #[error("GPU initialization failed (error code: {0})")]
    InitFailed(i32),

    #[error("GPU device-fault reset failed (error code: {0})")]
    ResetFailed(i32),

    #[error("device memory allocation failed for {0} bytes")]
    AllocFailed(usize),

    #[error("memcpy failed (h2d={h2d}, bytes={bytes})")]
    MemcpyFailed { h2d: bool, bytes: usize },

    #[error("buffer-size mismatch (h2d={h2d}, src_len={src_len}, dst_count={dst_count})")]
    BufferSizeMismatch { h2d: bool, src_len: usize, dst_count: usize },

    #[error("GPU queue sync reported a device fault (sticky flag from GpuDevice::sync)")]
    SyncFault,

    #[error("GpuDevice::{0} called on a detached view (no runtime bound to this device)")]
    DetachedView(&'static str),
}

/// DEBUG (temporary, DFlash2 N>=4 hang investigation): dump a host backtrace
/// at the point a device memcpy failed. `GpuError::MemcpyFailed` only carries
/// (h2d, bytes), which is not enough to localize WHICH of the ~60 h2d call
/// sites in a batched-verify forward pass failed. Gated on
/// `LAIATH_GPU_MEMCPY_BACKTRACE=1` so it costs nothing by default.
#[cfg(feature = "sycl")]
pub(crate) fn memcpy_fail_backtrace(h2d: bool, bytes: usize) {
    use std::sync::atomic::{AtomicBool, Ordering};
    static ENABLED: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    let on = *ENABLED.get_or_init(|| {
        laiath_diag::diag_env!("LAIATH_GPU_MEMCPY_BACKTRACE").ok().as_deref() == Some("1")
    });
    if !on {
        return;
    }
    // First failure only — after the queue is poisoned every subsequent copy
    // fails too and the useful frame is the FIRST one.
    static FIRED: AtomicBool = AtomicBool::new(false);
    if FIRED.swap(true, Ordering::SeqCst) {
        return;
    }
    eprintln!(
        "[LAIATH][memcpy-fail] h2d={h2d} bytes={bytes}\n{}",
        std::backtrace::Backtrace::force_capture(),
    );
}

// ---------------------------------------------------------------------------
// Sticky sync-fault flag
// ---------------------------------------------------------------------------

/// Sticky "a queue sync reported a device fault" flag. Process-global (not a
/// `GpuDevice` field) because the SYCL queues it describes are process-global
/// runtime state. Set by `GpuDevice::sync`/`sync_all` when the FFI returns
/// nonzero; consumed by the engine's per-step chokepoints via
/// `GpuDevice::take_fault`; cleared by a successful `GpuDevice::reset`.
static SYNC_FAULT: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);

#[cfg_attr(not(feature = "sycl"), allow(dead_code))]
fn record_sync_rc(rc: i32) {
    if rc != 0 {
        SYNC_FAULT.store(true, std::sync::atomic::Ordering::SeqCst);
    }
}

#[cfg_attr(not(feature = "sycl"), allow(dead_code))]
fn has_sync_fault() -> bool {
    SYNC_FAULT.load(std::sync::atomic::Ordering::SeqCst)
}

#[cfg_attr(not(feature = "sycl"), allow(dead_code))]
fn take_sync_fault() -> bool {
    SYNC_FAULT.swap(false, std::sync::atomic::Ordering::SeqCst)
}

/// Kind of a `GpuDevice` (multi-card, WP2a). `Owning` is the single-card device.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ViewKind {
    /// Owns the process runtime (`init_device`): shuts it down on drop, uses the process `SYNC_FAULT`.
    Owning,
    /// Non-owning view of a Level Zero card whose per-card context is bound on the calling thread.
    Bound(i32),
    /// Non-owning view with no runtime behind it (`bound_view(-1)`, the 2-card driver): runtime calls are refused.
    Detached,
}

/// Fault-flag selection and view kind of a `GpuDevice`, kept cfg-free so a host test exercises the
/// production logic. A view has its own flag; the owning device keeps the process static.
#[derive(Debug, Clone)]
pub struct ViewState {
    kind: ViewKind,
    fault: Option<std::sync::Arc<std::sync::atomic::AtomicBool>>,
}

#[cfg_attr(not(feature = "sycl"), allow(dead_code))]
impl ViewState {
    pub fn owning() -> Self {
        Self { kind: ViewKind::Owning, fault: None }
    }
    /// `l0_index < 0` gives a `Detached` state.
    pub fn view(l0_index: i32) -> Self {
        let kind = if l0_index < 0 { ViewKind::Detached } else { ViewKind::Bound(l0_index) };
        Self { kind, fault: Some(std::sync::Arc::new(std::sync::atomic::AtomicBool::new(false))) }
    }
    pub fn kind(&self) -> ViewKind {
        self.kind
    }
    pub fn record_rc(&self, rc: i32) {
        if rc == 0 {
            return;
        }
        match &self.fault {
            Some(f) => f.store(true, std::sync::atomic::Ordering::SeqCst),
            None => record_sync_rc(rc),
        }
    }
    pub fn has_fault(&self) -> bool {
        match &self.fault {
            Some(f) => f.load(std::sync::atomic::Ordering::SeqCst),
            None => has_sync_fault(),
        }
    }
    pub fn take_fault(&self) -> bool {
        match &self.fault {
            Some(f) => f.swap(false, std::sync::atomic::Ordering::SeqCst),
            None => take_sync_fault(),
        }
    }
    /// Latches this state's own flag (fault-injection knob of a view; the owning state latches the process flag).
    pub fn latch(&self) {
        self.record_rc(-1);
    }
    pub fn shuts_down_on_drop(&self) -> bool {
        self.kind == ViewKind::Owning
    }
    /// `Err` naming `call` for a `Detached` state; no FFI call, no fault latched.
    pub fn check_runtime(&self, call: &'static str) -> Result<(), GpuError> {
        if self.kind == ViewKind::Detached {
            Err(GpuError::DetachedView(call))
        } else {
            Ok(())
        }
    }
}

// ---------------------------------------------------------------------------
// Platform detection
// ---------------------------------------------------------------------------

/// GPU platform type for memory allocation strategy.
#[cfg(feature = "sycl")]
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum PlatformKind {
    /// Integrated GPU with Unified Memory Architecture (e.g. Lunar Lake).
    IntegratedUMA,
    /// Discrete GPU with dedicated VRAM (e.g. Battlemage).
    DiscreteVRAM,
}

/// GPU product family, for platform-specific kernel selection. Anything not
/// positively identified is `Other` and must get the baseline kernel path.
#[cfg(feature = "sycl")]
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum GpuFamily {
    /// Panther Lake iGPU (Xe3). The Linux xe driver reports no marketing name,
    /// only the PCI id: "Intel(R) Graphics [0xb080]".
    Ptl,
    /// Lunar Lake iGPU (Xe2), e.g. "Intel(R) Arc(TM) 140V GPU (16GB)".
    Lnl,
    /// Battlemage Arc Pro B70 discrete GPU, "Intel(R) Arc(TM) Pro B70 Graphics".
    BmgB70,
    Other,
}

#[cfg(feature = "sycl")]
impl GpuFamily {
    /// Classify a `sycl::info::device::name` string.
    pub fn from_device_name(name: &str) -> Self {
        if name.contains("Arc(TM) Pro B70") {
            GpuFamily::BmgB70
        } else if name.contains("Arc(TM) 140V") {
            GpuFamily::Lnl
        } else if name.contains("Arc(TM) B390") || name.contains("[0xb080]") {
            GpuFamily::Ptl
        } else {
            GpuFamily::Other
        }
    }
}

/// Family of the process-global active GPU (the one `GpuDevice::init*`
/// selected). `Other` before init.
#[cfg(feature = "sycl")]
pub fn current_gpu_family() -> GpuFamily {
    let mut buf = [0u8; 256];
    // SAFETY: buf is valid local storage of the length passed.
    let rc = unsafe { laiath_gpu_device_name(buf.as_mut_ptr(), buf.len() as i32) };
    if rc != 0 {
        return GpuFamily::Other;
    }
    let len = buf.iter().position(|&b| b == 0).unwrap_or(buf.len());
    GpuFamily::from_device_name(&String::from_utf8_lossy(&buf[..len]))
}

/// Qwen4Moe MTP batch device split: `true` on an integrated (UMA) GPU such as the
/// PTL iGPU, where the MTP batch engine (`Q4mBatch`, `Q4mRoute::Batch`) and the batch branch's re-tuned qwen4moe row
/// kernels run. `false` on a discrete GPU (the B70 dGPU): main's per-session MTP pool, the scheduler MTP route and
/// main's exact row kernels (the `*_dgpu` symbols, `sycl/dgpu_*.cpp`). `LAIATH_Q4M_FORCE_DGPU_KERNELS=1`
/// answers `false` on PTL too (exercises main's kernels and route there). The answer is cached at the first call
/// that sees an initialised device (before `GpuDevice::init*` the call answers `false` and caches nothing).
#[cfg(feature = "sycl")]
pub fn q4m_igpu_batch_kernels() -> bool {
    use std::sync::atomic::{AtomicU8, Ordering};
    // 0 = not decided yet, 1 = iGPU kernels, 2 = dGPU kernels.
    static STATE: AtomicU8 = AtomicU8::new(0);
    match STATE.load(Ordering::Relaxed) {
        1 => return true,
        2 => return false,
        _ => {}
    }
    let mut buf = [0u8; 256];
    // SAFETY: buf is valid local storage of the length passed.
    if unsafe { laiath_gpu_device_name(buf.as_mut_ptr(), buf.len() as i32) } != 0 {
        return false;
    }
    // iGPU = integrated UMA device (`laiath_gpu_is_integrated`, as `GpuDevice::platform_kind`): the PTL box reports
    // "Intel(R) Graphics [0xb082]", a PCI id `GpuFamily::from_device_name` does not list, so the device class, not
    // the product name, decides.
    // SAFETY: plain FFI query of the initialised device.
    let integrated = unsafe { raw::laiath_gpu_is_integrated() } == 1;
    let force_dgpu = laiath_diag::diag_env!("LAIATH_Q4M_FORCE_DGPU_KERNELS").ok().as_deref() == Some("1");
    let igpu = integrated && !force_dgpu;
    STATE.store(if igpu { 1 } else { 2 }, Ordering::Relaxed);
    igpu
}

// ---------------------------------------------------------------------------
// GpuDevice
// ---------------------------------------------------------------------------

/// RAII wrapper for GPU device lifecycle.
/// Init on creation, shutdown on drop.
#[cfg(feature = "sycl")]
pub struct GpuDevice {
    device_index: i32,
    view: ViewState,
}

/// Hand-written (outside the generated trace block): the native diagnostics
/// gate setter (`sycl/ffi.h`, `sycl/gpu_runtime.cpp`).
#[cfg(feature = "sycl")]
mod diag_ffi {
    unsafe extern "C" {
        pub fn laiath_set_diagnostics(on: i32);
        /// TEST ONLY (`sycl/ffi.h`): enable_profiling on product queues created from now on.
        pub fn laiath_test_set_queue_profiling(on: i32) -> i32;
    }
}

#[cfg(feature = "sycl")]
impl GpuDevice {
    /// Initialize the GPU device and SYCL queue using the default SYCL
    /// `gpu_selector_v` (back-compat wrapper over [`Self::init_device`]).
    pub fn init() -> Result<Self, GpuError> {
        Self::init_device(-1)
    }

    /// TEST/BENCH ONLY: like [`Self::init`] but the product queues get `enable_profiling`, which
    /// device-time readers (`laiath_test_last_kernel_device_ns`, `prefetch_test::times(1, ..)`)
    /// need. Product queues default to no profiling (WP-R4-A1, 15.65 us vs 1.575 us per submit).
    /// Panics if a GPU context without profiling already exists in this process.
    pub fn init_profiled() -> Result<Self, GpuError> {
        // SAFETY: FFI call, no pointers involved.
        let rc = unsafe { diag_ffi::laiath_test_set_queue_profiling(1) };
        assert_eq!(rc, 0, "init_profiled: product queues already exist without enable_profiling");
        Self::init_device(-1)
    }

    /// Initialize the GPU device and SYCL queue, selecting a specific
    /// Level-Zero GPU by index. `-1` uses the default SYCL `gpu_selector_v`
    /// (same behavior as [`Self::init`]); `>= 0` picks that index into the
    /// enumerated L0 GPU list (see [`Self::enumerate_device`]).
    pub fn init_device(device_index: i32) -> Result<Self, GpuError> {
        // SAFETY: FFI call, no pointers involved. Sets the native diagnostics
        // gate before init so the debug-class native reads see it.
        unsafe { diag_ffi::laiath_set_diagnostics(laiath_diag::ENABLED as i32) };
        // SAFETY: FFI call, no pointers involved
        let rc = unsafe { laiath_gpu_init(device_index) };
        if rc != 0 {
            return Err(GpuError::InitFailed(rc));
        }
        SELECTED_L0_GPU_INDEX.store(device_index, std::sync::atomic::Ordering::Relaxed);
        Ok(Self { device_index, view: ViewState::owning() })
    }

    /// Multi-card: a non-owning `GpuDevice` over the context bound on the calling thread
    /// (`exec_ctx` bind). Owns no runtime (drop shuts nothing down), has its own sticky
    /// fault flag, and does not write `SELECTED_L0_GPU_INDEX`: sysman telemetry stays the owning
    /// device's. `device_index < 0` gives a `Detached` view (the 2-card driver): `sync`/`sync_all`
    /// do nothing, `try_sync`/`try_sync_all`/`reset`/`alloc` return `Err` and no FFI call is made.
    pub fn bound_view(device_index: i32) -> GpuDevice {
        GpuDevice { device_index, view: ViewState::view(device_index) }
    }

    /// Latch this view's own fault flag (fault-injection knob only).
    pub fn latch_fault(&self) {
        self.view.latch();
    }

    /// `sync` that reports a detached view as `Err` instead of doing nothing.
    pub fn try_sync(&self) -> Result<(), GpuError> {
        self.view.check_runtime("sync")?;
        self.sync();
        Ok(())
    }

    /// `sync_all` that reports a detached view as `Err` instead of doing nothing.
    pub fn try_sync_all(&self) -> Result<(), GpuError> {
        self.view.check_runtime("sync_all")?;
        self.sync_all();
        Ok(())
    }

    /// Number of Level-Zero GPU devices visible to the process. Callable
    /// before `init`/`init_device`.
    pub fn device_count() -> i32 {
        unsafe { raw::laiath_gpu_device_count() }
    }

    /// Enumerate device `index` (name, global memory bytes, is_integrated)
    /// without requiring prior `init`/`init_device`. Returns `None` on
    /// error (e.g. `index` out of range).
    pub fn enumerate_device(index: i32) -> Option<(String, i64, bool)> {
        let mut buf = [0 as core::ffi::c_char; 256];
        let mut mem_bytes: i64 = 0;
        let mut is_integrated: i32 = 0;
        // SAFETY: buf/mem_bytes/is_integrated are valid local stack storage
        // sized/typed to match the FFI's documented contract.
        let rc = unsafe {
            raw::laiath_gpu_enumerate_device(
                index,
                buf.as_mut_ptr(),
                buf.len() as i32,
                &mut mem_bytes,
                &mut is_integrated,
            )
        };
        if rc != 0 {
            return None;
        }
        // SAFETY: buf was written by the FFI call above as a NUL-terminated
        // C string within its bounds.
        let name = unsafe { std::ffi::CStr::from_ptr(buf.as_ptr()) }
            .to_string_lossy()
            .into_owned();
        Some((name, mem_bytes, is_integrated != 0))
    }

    /// Device-fault recovery: tear down and rebuild all SYCL queues + oneDNN
    /// state after a caught device-level GPU fault (e.g. a kernel/oneDNN FFI
    /// returned rc<0 with `UR_RESULT_ERROR_OUT_OF_RESOURCES` / Level-Zero
    /// error 40). The in-order compute queue is left unrecoverable after such
    /// a native device fault; without this the NEXT request's first submission
    /// to the poisoned queue faults with a native access violation (SEH,
    /// uncatchable). Call this AFTER a caught device-fault FFI return and
    /// BEFORE submitting any further GPU work for a subsequent request.
    ///
    /// The `GpuDevice` handle remains valid across a reset — the queues are
    /// rebuilt behind the same process-global runtime state.
    pub fn reset(&self) -> Result<(), GpuError> {
        self.view.check_runtime("reset")?;
        // SAFETY: FFI call, no pointers involved.
        let rc = unsafe { laiath_gpu_reset(self.device_index) };
        if rc != 0 {
            return Err(GpuError::ResetFailed(rc));
        }
        // Queues rebuilt — any latched sync fault described the old queue.
        self.view.take_fault();
        Ok(())
    }

    /// True if a `sync`/`sync_all` since the last `take_fault`/successful
    /// `reset` reported a device fault (FFI returned nonzero).
    pub fn has_fault(&self) -> bool {
        self.view.has_fault()
    }

    /// Clear-and-return the sticky sync-fault flag. A `true` means the queue
    /// may be poisoned: call `reset` before submitting further GPU work.
    pub fn take_fault(&self) -> bool {
        self.view.take_fault()
    }

    /// Get device name.
    pub fn device_name(&self) -> String {
        let mut buf = vec![0u8; 256];
        // SAFETY: buf is valid, len is correct
        unsafe { laiath_gpu_device_name(buf.as_mut_ptr(), buf.len() as i32) };
        let len = buf.iter().position(|&b| b == 0).unwrap_or(buf.len());
        String::from_utf8_lossy(&buf[..len]).into_owned()
    }

    /// Get global memory size in bytes.
    pub fn global_mem_size(&self) -> u64 {
        // SAFETY: FFI call
        unsafe { laiath_gpu_global_mem_size() as u64 }
    }

    /// Get supported sub-group sizes.
    pub fn sub_group_sizes(&self) -> Vec<u32> {
        let mut sizes = [0i32; 8];
        // SAFETY: sizes array is valid
        let count = unsafe { laiath_gpu_sub_group_sizes(sizes.as_mut_ptr(), 8) };
        sizes[..count as usize].iter().map(|&s| s as u32).collect()
    }

    /// Wait for all pending GPU operations on the active queue to complete.
    /// A nonzero FFI return (device fault surfaced by the wait) latches the
    /// sticky fault flag — see `has_fault`/`take_fault`.
    pub fn sync(&self) {
        if self.view.check_runtime("sync").is_err() {
            return;
        }
        self.view.record_rc(unsafe { laiath_gpu_sync() });
    }

    /// Tear down + recreate the compute queues to reclaim per-launch driver
    /// resources. USM preserved (context retained). Debug-session experiment.
    pub fn recycle_queue(&self) {
        unsafe { laiath_gpu_recycle_queue(); }
    }

    /// Prefetch shared memory to device (async hint for page migration).
    /// Null-safe: skips the prefetch when the view's backing arena was dropped
    /// (e.g. K-quant AOS after SOA conversion) so the DeviceView is empty.
    pub fn prefetch(&self, ptr: *const u8, bytes: usize) {
        if ptr.is_null() || bytes == 0 { return; }
        unsafe { laiath_gpu_prefetch(ptr, bytes as i64); }
    }



    /// Wait for all work on both queues.
    pub fn sync_all(&self) {
        if self.view.check_runtime("sync_all").is_err() {
            return;
        }
        self.view.record_rc(unsafe { laiath_gpu_sync_all() });
    }



    /// Detect GPU platform type (integrated UMA vs discrete VRAM).
    pub fn platform_kind(&self) -> PlatformKind {
        let rc = unsafe { laiath_gpu_is_integrated() };
        if rc == 1 { PlatformKind::IntegratedUMA } else { PlatformKind::DiscreteVRAM }
    }

    /// Detect GPU product family (see [`GpuFamily`]).
    pub fn gpu_family(&self) -> GpuFamily {
        current_gpu_family()
    }


    /// Allocate device memory buffer.
    #[track_caller]
    pub fn alloc<T: Copy>(&self, count: usize) -> Result<DeviceBuffer<T>, GpuError> {
        self.view.check_runtime("alloc")?;
        let bytes = count * std::mem::size_of::<T>();
        // USM residency caller-tracing (env-gated). Reports the immediate caller
        // of this entry point as a safety net in case #[track_caller] does not
        // forward through the chokepoint. Diagnostic only.
        if usm_trace_enabled() {
            let c = std::panic::Location::caller();
            eprintln!(
                "[USM_CALLER] GpuDevice::alloc bytes={bytes} <- {}:{}",
                c.file(),
                c.line()
            );
        }
        // SAFETY: requesting valid allocation size
        //
        // The override is further gated by LAIATH_USM_DEVICE_ONLY_MATCH: even
        // with the env var on and the GPU discrete, it only applies to callers
        // whose file path contains one of the configured substrings. This
        // `Location::caller()` resolves to the real allocation call site (e.g.
        // `dflash.rs:459`) because `alloc` itself is `#[track_caller]` — same
        // pattern as the `[USM_CALLER]` trace above.
        let device_only = usm_device_only_override() && {
            let pats = usm_device_only_match();
            !pats.is_empty() && {
                let f = std::panic::Location::caller().file();
                pats.iter().any(|p| f.contains(p.as_str()))
            }
        };
        let ptr = if device_only {
            unsafe { laiath_gpu_malloc_device_only(bytes as i64) }
        } else {
            unsafe { laiath_gpu_malloc_device(bytes as i64) }
        };
        if ptr.is_null() {
            if device_only {
                eprintln!(
                    "[LAIATH] USM_DEVICE_ONLY: malloc_device({bytes} bytes) FAILED — \
                     NOT falling back to shared. Live device-only footprint likely \
                     exceeds VRAM; re-run without LAIATH_USM_DEVICE_ONLY."
                );
            }
            return Err(GpuError::AllocFailed(bytes));
        }
        // FFI seam — no upstream tag context here. Tag::Other is explicit
        // (rather than the untagged `record_alloc` shim) so the call
        // site is greppable when a future caller wants to thread a
        // domain tag down (e.g. Weights / ExpertCache) instead of
        // dumping into Other.
        crate::vram_tracker::record_alloc_tagged(bytes, crate::vram_tracker::Tag::Other);
        Ok(DeviceBuffer {
            ptr,
            count,
            owns: true,
            _phantom: PhantomData,
        })
    }

    /// Allocate device-only USM (`sycl::malloc_device`) unconditionally —
    /// GPU-only access, not CPU-mapped. Unlike `alloc()`, this is not gated
    /// behind the `LAIATH_USM_DEVICE_ONLY` experimentation env-var: callers
    /// use this when they have already decided (e.g. via `platform_kind()`)
    /// that device-only is the correct allocation for this buffer. Callers
    /// MUST use `laiath_gpu_memcpy_h2d`/`_d2h` to touch this memory from the
    /// host — direct CPU dereference is undefined (see
    /// `laiath_gpu_malloc_device_only`'s C++ doc comment).
    #[track_caller]
    pub fn alloc_device_only<T: Copy>(&self, count: usize) -> Result<DeviceBuffer<T>, GpuError> {
        let bytes = count * std::mem::size_of::<T>();
        if usm_trace_enabled() {
            let c = std::panic::Location::caller();
            eprintln!(
                "[USM_CALLER] GpuDevice::alloc_device_only bytes={bytes} <- {}:{}",
                c.file(),
                c.line()
            );
        }
        // SAFETY: requesting valid allocation size
        let ptr = unsafe { laiath_gpu_malloc_device_only(bytes as i64) };
        if ptr.is_null() {
            return Err(GpuError::AllocFailed(bytes));
        }
        crate::vram_tracker::record_alloc_tagged(bytes, crate::vram_tracker::Tag::Other);
        Ok(DeviceBuffer {
            ptr,
            count,
            owns: true,
            _phantom: PhantomData,
        })
    }
}

#[cfg(feature = "sycl")]
impl Drop for GpuDevice {
    fn drop(&mut self) {
        if !self.view.shuts_down_on_drop() {
            return;
        }
        // SAFETY: shutdown is safe to call
        unsafe { crate::onednn::laiath_onednn_shutdown() };
        unsafe { laiath_gpu_shutdown() };
    }
}

/// Non-sycl fallback: only the init-free enumeration surface is available
/// (no GPU present to select/init in this build). Mirrors the `#[cfg(feature
/// = "sycl")]` `GpuDevice` so callers can query "how many/which GPUs" via
/// `laiath_kernels::gpu::GpuDevice::{device_count,enumerate_device}` in any
/// build.
#[cfg(not(feature = "sycl"))]
pub struct GpuDevice;

/// Non-sycl twins of the queue-profiling wrappers: no queues exist.
#[cfg(not(feature = "sycl"))]
pub fn set_queue_profiling(_on: bool) {}

#[cfg(not(feature = "sycl"))]
pub fn queue_profiling() -> i32 {
    -1
}

#[cfg(not(feature = "sycl"))]
impl GpuDevice {
    /// No GPU support compiled in: a detached placeholder (multi-card host builds).
    pub fn bound_view(_device_index: i32) -> GpuDevice {
        GpuDevice
    }

    /// No GPU support compiled in — always 0.
    pub fn device_count() -> i32 {
        0
    }

    /// No GPU support compiled in — always `None`.
    pub fn enumerate_device(_index: i32) -> Option<(String, i64, bool)> {
        None
    }
}

// ---------------------------------------------------------------------------
// DeviceBuffer
// ---------------------------------------------------------------------------

/// RAII wrapper for device memory.
/// Automatically freed on drop — UNLESS `owns == false` (a borrowed alias
/// into another buffer's allocation; see [`DeviceBuffer::borrow_bytes`]).
#[cfg(feature = "sycl")]
pub struct DeviceBuffer<T: Copy> {
    ptr: *mut u8,
    count: usize,
    /// `true` for a normally-allocated buffer (frees on drop, tracked in
    /// vram_tracker). `false` for a non-owning alias that points into
    /// another buffer's allocation — drop is a no-op and the alias is NOT
    /// double-counted in the VRAM tracker. The donor buffer MUST outlive
    /// every alias borrowed from it.
    owns: bool,
    _phantom: PhantomData<T>,
}

#[cfg(feature = "sycl")]
impl<T: Copy> DeviceBuffer<T> {
    /// Get raw device pointer (for passing to kernel FFI).
    pub fn as_ptr(&self) -> *const T {
        self.ptr as *const T
    }

    /// Get mutable raw device pointer.
    pub fn as_mut_ptr(&self) -> *mut T {
        self.ptr as *mut T
    }

    /// Number of elements.
    pub fn len(&self) -> usize {
        self.count
    }

    /// Size in bytes.
    pub fn size_bytes(&self) -> usize {
        self.count * std::mem::size_of::<T>()
    }

    /// `true` for an owning allocation (frees on drop, tracked in
    /// vram_tracker); `false` for a non-owning `borrow_bytes` alias whose
    /// Drop is a no-op. Used by scratch-tag accounting to sum ONLY the
    /// bytes that an owning `DeviceBuffer::Drop` will actually free —
    /// aliases must be excluded (their donor is counted once).
    pub fn owns(&self) -> bool {
        self.owns
    }

    /// Create a NON-OWNING `DeviceBuffer<T>` alias that points `byte_offset`
    /// bytes into the allocation backing `donor`, spanning `count` elements
    /// of `T`. The returned buffer does NOT free on drop and is NOT recorded
    /// in the VRAM tracker — `donor` retains sole ownership.
    ///
    /// This is the buffer-reuse primitive for chunked prefill: scratch
    /// families with strictly disjoint lifetimes (e.g. GDN projection
    /// buffers, dead before the MoE group-GEMM of the same layer runs) are
    /// overlaid onto one physical allocation instead of each owning its own.
    ///
    /// # Safety
    /// - `donor` MUST outlive the returned alias (caller-enforced — both
    ///   live in the same `ScratchBuffers` and the donor field is never
    ///   reassigned while an alias is in use).
    /// - `[byte_offset, byte_offset + count*size_of::<T>())` MUST lie fully
    ///   within `donor`'s allocation. Asserted in debug builds.
    /// - The donor's own data MUST be dead for the entire lifetime the alias
    ///   is read/written (disjoint-lifetime contract) — otherwise the two
    ///   uses corrupt each other.
    pub fn borrow_bytes<U: Copy>(
        donor: &DeviceBuffer<U>,
        byte_offset: usize,
        count: usize,
    ) -> DeviceBuffer<T> {
        let need = count * std::mem::size_of::<T>();
        debug_assert!(
            byte_offset + need <= donor.size_bytes(),
            "borrow_bytes out of range: off={} need={} donor_bytes={}",
            byte_offset, need, donor.size_bytes(),
        );
        DeviceBuffer {
            // SAFETY: bounds checked above (debug); donor outlives alias.
            ptr: unsafe { donor.ptr.add(byte_offset) },
            count,
            owns: false,
            _phantom: PhantomData,
        }
    }


    /// Copy data from host slice to device buffer.
    pub fn copy_from_host(&self, data: &[T]) -> Result<(), GpuError> {
        if data.len() > self.count {
            return Err(GpuError::BufferSizeMismatch {
                h2d: true,
                src_len: data.len(),
                dst_count: self.count,
            });
        }
        let bytes = data.len() * std::mem::size_of::<T>();
        // SAFETY: dst is device ptr, src is host ptr, sizes match
        let rc = unsafe {
            laiath_gpu_memcpy_h2d(self.ptr, data.as_ptr() as *const u8, bytes as i64)
        };
        if rc != 0 {
            memcpy_fail_backtrace(true, bytes);
            return Err(GpuError::MemcpyFailed { h2d: true, bytes });
        }
        Ok(())
    }

    /// Copy data from device buffer to host slice.
    pub fn copy_to_host(&self, buf: &mut [T]) -> Result<(), GpuError> {
        if buf.len() > self.count {
            return Err(GpuError::BufferSizeMismatch {
                h2d: false,
                src_len: buf.len(),
                dst_count: self.count,
            });
        }
        let bytes = buf.len() * std::mem::size_of::<T>();
        // SAFETY: dst is host ptr, src is device ptr, sizes match
        let rc = unsafe {
            laiath_gpu_memcpy_d2h(buf.as_mut_ptr() as *mut u8, self.ptr as *const u8, bytes as i64)
        };
        if rc != 0 {
            memcpy_fail_backtrace(false, bytes);
            return Err(GpuError::MemcpyFailed { h2d: false, bytes });
        }
        Ok(())
    }
}

#[cfg(feature = "sycl")]
impl<T: Copy> Drop for DeviceBuffer<T> {
    fn drop(&mut self) {
        // Non-owning alias (borrow_bytes): the donor owns the allocation and
        // already accounted for it. Freeing here would double-free; recording
        // a free here would under-count live VRAM. Skip both.
        if !self.owns {
            return;
        }
        // SAFETY: ptr was allocated by laiath_gpu_malloc_device
        unsafe { laiath_gpu_free(self.ptr) };
        // Mirror the tag chosen at alloc — see `GpuDevice::alloc`.
        crate::vram_tracker::record_free_tagged(self.size_bytes(), crate::vram_tracker::Tag::Other);
    }
}

// SAFETY: Device pointers are not accessed from Rust threads directly.
// Kernel dispatch is synchronized (wait() in C++ side).
#[cfg(feature = "sycl")]
unsafe impl<T: Copy> Send for DeviceBuffer<T> {}

/// Raw memcpy wrappers for partial buffer copies (bypasses slice length assertions).
#[cfg(feature = "sycl")]
pub unsafe fn laiath_gpu_memcpy_h2d_raw(dst: *mut u8, src: *const u8, bytes: i64) {
    laiath_gpu_memcpy_h2d(dst, src, bytes);
}

#[cfg(feature = "sycl")]
pub unsafe fn laiath_gpu_memcpy_d2h_raw(dst: *mut u8, src: *const u8, bytes: i64) {
    laiath_gpu_memcpy_d2h(dst, src, bytes);
}

// int4-pure port: additive, zero-cost on default path.
/// Async memcpy on the main queue (returns immediately, subsequent kernels
/// wait via the in-order queue). Works for H→D, D→D, D→H — SYCL `memcpy` on
/// USM is direction-agnostic. Caller MUST keep the source buffer alive until
/// the next queue sync point completes.
#[cfg(feature = "sycl")]
pub unsafe fn laiath_gpu_memcpy_async_raw(dst: *mut u8, src: *const u8, bytes: i64) {
    laiath_gpu_memcpy_h2d_async(dst, src, bytes);
}

// ---------------------------------------------------------------------------
// DeviceArena — bulk allocator to reduce malloc_shared call count
// ---------------------------------------------------------------------------

/// Arena allocator: one big allocation, bump-allocate sub-regions.
/// Individual sub-regions are accessed via DeviceView (non-owning pointers).
/// The arena owns all memory; views are invalidated when the arena is dropped.
#[cfg(feature = "sycl")]
pub struct DeviceArena {
    ptr: *mut u8,
    size: usize,
    offset: usize,
    shared: bool,
}

// Test-2 instrumentation (192-expert pruned-model OOM debug investigation):
// cumulative byte counters for device-only vs shared-USM arena allocations,
// logged per-call in `DeviceArena::new` below. Additive-only; does not
// affect allocation behavior.
#[cfg(feature = "sycl")]
static ARENA_DEVICE_BYTES: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
#[cfg(feature = "sycl")]
static ARENA_SHARED_BYTES: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);

// #1455 layer 1: the L0 GPU index the live engine bound to (`-1` = default
// `gpu_selector_v`). Set by `GpuDevice::init_device` on successful init;
// read by the Windows Sysman facade so `/v1/stats` telemetry samples the
// same card the engine actually runs on, instead of always `devices[0]`.
// Compiled unconditionally (not gated on `feature = "sycl"`) so the
// Windows-only sysman module can read it in non-sycl builds too.
static SELECTED_L0_GPU_INDEX: std::sync::atomic::AtomicI32 =
    std::sync::atomic::AtomicI32::new(-1);

/// The L0 GPU index the live engine bound to (`-1` = default
/// `gpu_selector_v`). See [`SELECTED_L0_GPU_INDEX`].
pub fn selected_l0_gpu_index() -> i32 {
    SELECTED_L0_GPU_INDEX.load(std::sync::atomic::Ordering::Relaxed)
}

#[cfg(feature = "sycl")]
impl DeviceArena {
    /// Create an arena with the given total byte capacity.
    ///
    /// Backed by device-only USM (`sycl::malloc_device`). Arenas are used for
    /// static read-only weights — the GPU is the only consumer once upload
    /// finishes. Keeping them off the CPU-mapped shared heap avoids WDDM
    /// shared-buffer migration and Windows pageable-working-set eviction on
    /// memory-constrained hosts (e.g. 32 GB system / ~27.7 GB GFX on PTL).
    /// Host access MUST go through `upload()` / `copy_to_host()` — direct
    /// CPU dereference of arena memory is undefined.
    pub fn new(gpu: &GpuDevice, total_bytes: usize) -> Result<Self, GpuError> {
        // `malloc_device` (device-only USM) is hard-capped at the device's
        // reported `global_mem_size` (~16.4 GB on the Arc B390), even though a
        // UMA iGPU shares the full system RAM (31.5 GB). On Linux, iGPU arenas
        // default to `malloc_shared` — GPU-accessible from any address space,
        // no WDDM budget separation, so device-only would double-buffer the
        // full model weight set in the same 32 GB physical DRAM and OOM.
        // On Windows, WDDM isolates the GFX budget from the system budget, so
        // device-only is safe and preferred (avoids pageable-working-set
        // eviction). `LAIATH_ARENA_SHARED` overrides the default on either OS
        // (set to "0" to force device-only on Linux; "1" to force shared on
        // Windows). iGPU behavior below is UNCHANGED from before ADR-B70 A2
        // (losslessness gate) — only the DiscreteVRAM branch is new.
        let is_discrete = gpu.platform_kind() == PlatformKind::DiscreteVRAM;
        // RT-56 revised (KD2c): under a Bound multi-card view both FFI entries return device USM, so the arena
        // is device-only, ignores LAIATH_ARENA_SHARED and never spills to shared USM (AllocFailed instead).
        let bound = matches!(gpu.view.kind(), ViewKind::Bound(_));

        #[cfg(unix)]
        let env_shared = std::env::var("LAIATH_ARENA_SHARED").ok().map(|v| v != "0");
        #[cfg(not(unix))]
        let env_shared = std::env::var("LAIATH_ARENA_SHARED").ok().map(|v| v == "1");

        let (mut shared, mut reason) = match env_shared {
            _ if bound => (false, "mc_bound"),
            Some(v) => (v, "env_forced"),
            // ADR-B70 A2: dGPU has real dedicated VRAM, so default to
            // device-only (real residency) instead of the iGPU-motivated
            // shared default — with a spill fallback below, never a hard OOM.
            None if is_discrete => (false, "device_only"),
            #[cfg(unix)]
            None => (true, "uma_default"),
            #[cfg(not(unix))]
            None => (false, "uma_default"),
        };
        let mut ptr = if shared {
            unsafe { laiath_gpu_malloc_device(total_bytes as i64) }
        } else {
            unsafe { laiath_gpu_malloc_device_only(total_bytes as i64) }
        };
        // dGPU-only: device-only alloc failed (VRAM exhausted) — spill to
        // shared USM instead of aborting. iGPU never reaches this (it never
        // takes the `device_only` reason above unless explicitly env-forced,
        // and env-forced allocation failures keep failing hard, as before).
        if ptr.is_null() && !shared && is_discrete && !bound {
            shared = true;
            reason = "host_spill";
            ptr = unsafe { laiath_gpu_malloc_device(total_bytes as i64) };
            if !ptr.is_null() {
                eprintln!(
                    "[arena] WARN reason=host_spill device_only_failed=true bytes={}MB — falling back to shared USM (dGPU VRAM likely exhausted)",
                    total_bytes >> 20
                );
            }
        }
        if ptr.is_null() {
            return Err(GpuError::AllocFailed(total_bytes));
        }
        let (cum_device, cum_shared) = if shared {
            (ARENA_DEVICE_BYTES.load(std::sync::atomic::Ordering::Relaxed),
             ARENA_SHARED_BYTES.fetch_add(total_bytes as u64, std::sync::atomic::Ordering::Relaxed) + total_bytes as u64)
        } else {
            (ARENA_DEVICE_BYTES.fetch_add(total_bytes as u64, std::sync::atomic::Ordering::Relaxed) + total_bytes as u64,
             ARENA_SHARED_BYTES.load(std::sync::atomic::Ordering::Relaxed))
        };
        eprintln!("[arena] path={} reason={} this={}MB cum_device_only={}MB cum_shared={}MB",
                  if shared { "shared" } else { "device_only" }, reason,
                  total_bytes >> 20, cum_device >> 20, cum_shared >> 20);
        // FFI seam — see `GpuDevice::alloc` for the explicit-Tag::Other rationale.
        crate::vram_tracker::record_alloc_tagged(total_bytes, crate::vram_tracker::Tag::Other);
        Ok(Self { ptr, size: total_bytes, offset: 0, shared })
    }

    /// Arena backed by CPU-writable shared USM (`malloc_shared`) regardless of
    /// the platform default above. For a UMA caller that fills the arena from
    /// the host and wants to skip a separate pinned staging buffer + H2D copy
    /// (`prefill_soa_arena`'s `LAIATH_SMOE_PREFILL_ZERO_COPY`).
    pub fn new_shared(total_bytes: usize) -> Result<Self, GpuError> {
        let ptr = unsafe { laiath_gpu_malloc_device(total_bytes as i64) };
        if ptr.is_null() {
            return Err(GpuError::AllocFailed(total_bytes));
        }
        let cum_shared = ARENA_SHARED_BYTES.fetch_add(total_bytes as u64, std::sync::atomic::Ordering::Relaxed)
            + total_bytes as u64;
        eprintln!("[arena] path=shared reason=caller_shared this={}MB cum_device_only={}MB cum_shared={}MB",
                  total_bytes >> 20,
                  ARENA_DEVICE_BYTES.load(std::sync::atomic::Ordering::Relaxed) >> 20,
                  cum_shared >> 20);
        crate::vram_tracker::record_alloc_tagged(total_bytes, crate::vram_tracker::Tag::Other);
        Ok(Self { ptr, size: total_bytes, offset: 0, shared: true })
    }

    /// Base pointer of the arena (offset 0). Host-dereferenceable only when
    /// [`Self::is_shared`].
    pub fn base_ptr(&self) -> *mut u8 {
        self.ptr
    }

    /// Whether this arena is backed by CPU-writable shared USM (`malloc_shared`)
    /// vs. device-only USM (`malloc_device`, not CPU-dereferenceable). Callers
    /// that write into the arena from the host (e.g. weight loading) MUST
    /// check this before choosing a raw CPU memcpy vs. a GPU-queue memcpy.
    pub fn is_shared(&self) -> bool {
        self.shared
    }

    /// Allocate a typed sub-region from the arena. Returns a non-owning view.
    /// Pointer is aligned to `align_of::<T>()`.
    pub fn alloc<T: Copy>(&mut self, count: usize) -> Result<DeviceView<T>, GpuError> {
        let align = std::mem::align_of::<T>();
        // Align the current offset
        let aligned_offset = (self.offset + align - 1) & !(align - 1);
        let bytes = count * std::mem::size_of::<T>();
        let new_offset = aligned_offset + bytes;

        if new_offset > self.size {
            return Err(GpuError::AllocFailed(bytes));
        }

        let ptr = unsafe { self.ptr.add(aligned_offset) };
        let offset_before = self.offset;
        self.offset = new_offset;

        // K-086 (deleted, no replacement, issue #1177) `arena_alloc` event — TRACE.
        tracing::trace!(
            event = "arena_alloc",
            arena_name = "DeviceArena",
            offset_before = offset_before,
            offset_after = new_offset,
            alloc_size = bytes,
        );

        Ok(DeviceView {
            ptr: ptr as *mut T,
            len: count,
        })
    }

    /// Upload host data to a sub-region of the arena at the given view's location.
    pub fn upload<T: Copy>(&self, view: &DeviceView<T>, data: &[T]) -> Result<(), GpuError> {
        assert!(data.len() <= view.len, "data exceeds view capacity");
        let bytes = data.len() * std::mem::size_of::<T>();
        let rc = unsafe {
            laiath_gpu_memcpy_h2d(view.ptr as *mut u8, data.as_ptr() as *const u8, bytes as i64)
        };
        if rc != 0 {
            memcpy_fail_backtrace(true, bytes);
            return Err(GpuError::MemcpyFailed { h2d: true, bytes });
        }
        Ok(())
    }

    /// Bytes used so far.
    pub fn used(&self) -> usize {
        self.offset
    }

    /// Reset the bump-allocator offset to 0 WITHOUT freeing/reallocating the
    /// underlying USM allocation — for per-layer slot reuse (SMOE prefill
    /// pipelining, `prefill_soa_arena::PrefillSoaPipeline`). Named `rewind`
    /// (not `reset`) to avoid confusion with `GpuDevice::reset` (device-fault
    /// recovery), an unrelated concept.
    pub fn rewind(&mut self) {
        self.offset = 0;
    }

    // int4-pure port: additive, zero-cost on default path.
    /// Total byte capacity of the arena.
    pub fn capacity(&self) -> usize {
        self.size
    }

    // int4-pure port: additive, zero-cost on default path.
    /// Create a zero-sized arena that owns no memory.
    /// Useful as a placeholder when no SOA-eligible tensors exist.
    pub fn empty() -> Self {
        Self { ptr: std::ptr::null_mut(), size: 0, offset: 0, shared: true }
    }
}

#[cfg(feature = "sycl")]
impl Drop for DeviceArena {
    fn drop(&mut self) {
        // int4-pure port: null-guard so the `empty()` placeholder is safe.
        if !self.ptr.is_null() {
            // K-086 (deleted, no replacement, issue #1177) `arena_reset` event — DEBUG. Arenas are reset only
            // by being dropped in this tree; this site is the closest
            // semantic equivalent to the spec's "Arena reset".
            tracing::debug!(
                event = "arena_reset",
                arena_name = "DeviceArena",
                freed_bytes = self.size,
            );
            unsafe { laiath_gpu_free(self.ptr) };
            // Mirror the tag chosen at alloc — see `DeviceArena::new`.
            crate::vram_tracker::record_free_tagged(self.size, crate::vram_tracker::Tag::Other);
        }
    }
}

#[cfg(feature = "sycl")]
unsafe impl Send for DeviceArena {}

// ---------------------------------------------------------------------------
// DeviceView — non-owning typed pointer into an arena
// ---------------------------------------------------------------------------

/// Non-owning view into arena-allocated device memory.
/// Has the same as_ptr/as_mut_ptr/copy_from_host/copy_to_host API as DeviceBuffer.
/// Does NOT free memory on drop — the parent DeviceArena owns it.
#[cfg(feature = "sycl")]
pub struct DeviceView<T: Copy> {
    ptr: *mut T,
    len: usize,
}

#[cfg(feature = "sycl")]
impl<T: Copy> DeviceView<T> {
    /// Create an empty (null) view. Used as placeholder when expert weights
    /// are served from the ExpertCache instead of the layer arena.
    pub fn empty() -> Self {
        Self { ptr: std::ptr::null_mut(), len: 0 }
    }

    /// Create a second non-owning view pointing at the same arena-owned
    /// memory. Used by `convert_layers_to_soa` (Phase-2 step 1, task
    /// 04-28-q4km-fast-decode-mtp) to carry Q8_0 SOA views in BOTH the
    /// legacy 2-tuple field (`*_soa`) AND the new `KQuantSoa::Q8_0` enum
    /// variant without mutating the arena layout. Safe because DeviceView
    /// does not free on drop — the arena owns the memory, and both views
    /// address the same region with disjoint writer semantics (write via
    /// the copy-from-host path happens once during load, before any of
    /// these views is read by a kernel).
    pub fn borrow_raw(&self) -> Self {
        Self { ptr: self.ptr, len: self.len }
    }

    pub fn as_ptr(&self) -> *const T {
        self.ptr as *const T
    }

    pub fn as_mut_ptr(&self) -> *mut T {
        self.ptr
    }

    pub fn len(&self) -> usize {
        self.len
    }

    pub fn copy_from_host(&self, data: &[T]) -> Result<(), GpuError> {
        assert!(data.len() <= self.len, "source data exceeds view capacity");
        let bytes = data.len() * std::mem::size_of::<T>();
        let rc = unsafe {
            laiath_gpu_memcpy_h2d(self.ptr as *mut u8, data.as_ptr() as *const u8, bytes as i64)
        };
        if rc != 0 {
            memcpy_fail_backtrace(true, bytes);
            return Err(GpuError::MemcpyFailed { h2d: true, bytes });
        }
        Ok(())
    }

    pub fn copy_to_host(&self, buf: &mut [T]) -> Result<(), GpuError> {
        assert!(buf.len() <= self.len, "destination buffer too small");
        let bytes = buf.len() * std::mem::size_of::<T>();
        let rc = unsafe {
            laiath_gpu_memcpy_d2h(buf.as_mut_ptr() as *mut u8, self.ptr as *const u8, bytes as i64)
        };
        if rc != 0 {
            memcpy_fail_backtrace(false, bytes);
            return Err(GpuError::MemcpyFailed { h2d: false, bytes });
        }
        Ok(())
    }
}

#[cfg(feature = "sycl")]
unsafe impl<T: Copy> Send for DeviceView<T> {}

// ---------------------------------------------------------------------------
// Raw FFI helpers — for ExpertCache direct pointer operations
// ---------------------------------------------------------------------------

/// Synchronous host-to-device copy via raw pointers.
#[cfg(feature = "sycl")]
pub fn raw_memcpy_h2d(dst: *mut u8, src: *const u8, bytes: usize) -> i32 {
    unsafe { laiath_gpu_memcpy_h2d(dst, src, bytes as i64) }
}

/// Async H2D on dedicated copy queue (overlaps with compute on main queue).
#[cfg(feature = "sycl")]
pub fn raw_memcpy_h2d_copy_queue(dst: *mut u8, src: *const u8, bytes: usize) -> i32 {
    unsafe { laiath_gpu_memcpy_h2d_copy_queue(dst, src, bytes as i64) }
}

/// Zero `n` device-side hash slots. Diagnostic only. Async — no wait.
#[cfg(feature = "sycl")]
pub fn dev_hash_zero(out: *mut u64, n: i32) -> i32 {
    unsafe { raw::laiath_dev_hash_zero(out, n) }
}

/// Accumulate an order-independent integer checksum of `src[0..elems)` into
/// `out[slot]`. Diagnostic only. Async — no wait, no D2H, safe to call inside
/// a region being measured for run-to-run determinism.
#[cfg(feature = "sycl")]
pub fn dev_hash_u16(src: *const u16, elems: i64, out: *mut u64, slot: i32) -> i32 {
    unsafe { raw::laiath_dev_hash_u16(src, elems, out, slot) }
}


/// Non-blocking: make compute queue depend on all pending copy events.
#[cfg(feature = "sycl")]
pub fn depend_on_copies() -> i32 {
    unsafe { laiath_gpu_depend_on_copies() }
}

/// Copy-only (BCS) engine facts from [`prefill_bcs_init`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct BcsEngine {
    pub ordinal: i32,
    pub index: u32,
    pub engines: u32,
}

/// WP-PF8: lazy, latched init of the copy-only (BCS) queue the prefill staged H2D
/// uses. `Err(-1)` no copy-only queue group, `Err(-2)` init failed.
#[cfg(feature = "sycl")]
pub fn prefill_bcs_init() -> Result<BcsEngine, i32> {
    let (mut ordinal, mut index, mut engines) = (-1i32, 0u32, 0u32);
    let rc = unsafe { raw::laiath_gpu_prefill_bcs_init(&mut ordinal, &mut index, &mut engines) };
    if rc != 0 { return Err(rc); }
    Ok(BcsEngine { ordinal, index, engines })
}

/// WP-PF8: async H2D on the BCS queue; the event joins the legacy copy list, so
/// [`depend_on_copies`] orders the reading compute after it. `after_compute`: the
/// copy device-waits on every compute command enqueued so far (WAR guard of the
/// overwritten buffer). `-3` = no BCS queue and it could not be re-created.
#[cfg(feature = "sycl")]
pub fn raw_memcpy_h2d_bcs(dst: *mut u8, src: *const u8, bytes: usize, after_compute: bool) -> i32 {
    unsafe { laiath_gpu_memcpy_h2d_bcs(dst, src, bytes as i64, after_compute as i32) }
}

/// Synchronous device-to-host copy via raw pointers.
#[cfg(feature = "sycl")]
pub fn raw_memcpy_d2h(dst: *mut u8, src: *const u8, bytes: usize) -> i32 {
    unsafe { laiath_gpu_memcpy_d2h(dst, src, bytes as i64) }
}

/// Allocate raw device memory. Returns null on failure.
/// K-084 (cache-observability — deleted, no replacement, issue #1177) §5: records the allocation in the process-wide VRAM tracker.
#[cfg(feature = "sycl")]
#[track_caller]
pub fn raw_malloc_device(bytes: usize) -> *mut u8 {
    // USM residency caller-tracing (env-gated). Distinguishes the ~4
    // raw_malloc_device call sites (expert_cache / expert_host_pool) from the
    // GpuDevice::alloc path. Diagnostic only.
    if usm_trace_enabled() {
        let c = std::panic::Location::caller();
        eprintln!(
            "[USM_CALLER] raw_malloc_device bytes={bytes} <- {}:{}",
            c.file(),
            c.line()
        );
    }
    let ptr = unsafe { laiath_gpu_malloc_device(bytes as i64) };
    if !ptr.is_null() {
        // FFI seam — see `GpuDevice::alloc` for the explicit-Tag::Other rationale.
        crate::vram_tracker::record_alloc_tagged(bytes, crate::vram_tracker::Tag::Other);
        // K-086 (deleted, no replacement, issue #1177) `malloc_device` event — DEBUG. `purpose` is not known
        // at the raw-FFI layer; callers with richer context (e.g.
        // ExpertCache) may add their own higher-level event alongside.
        tracing::debug!(
            event = "malloc_device",
            size_bytes = bytes,
            ptr_addr = ptr as usize,
            purpose = "unspecified",
        );
    }
    ptr
}

/// K-084 (cache-observability — deleted, no replacement, issue #1177) §5: free raw device memory and record the release in the VRAM
/// tracker. Callers that can pair `raw_malloc_device(bytes)` with the
/// matching byte count should prefer this over any bare free path.
///
/// Note (PR-2 of unified-memory-tracking): the previous bare `raw_free`
/// entrypoint was removed — it had zero in-tree callers and was a
/// known vram_tracker bypass (FFI seam hole #1). Any new caller MUST
/// pass the byte size so the tracker stays balanced.
#[cfg(feature = "sycl")]
pub fn raw_free_tracked(ptr: *mut u8, bytes: usize) {
    unsafe { laiath_gpu_free(ptr) };
    // Mirror the tag chosen at alloc — see `raw_malloc_device`.
    crate::vram_tracker::record_free_tagged(bytes, crate::vram_tracker::Tag::Other);
    // K-086 (deleted, no replacement, issue #1177): pair the `malloc_device` event with the symmetric free.
    // Still DEBUG — the spec only lists `malloc_device`/`malloc_shared`
    // as the device-side events, but symmetric free-events make the
    // offline water-mark reconstruction trivially possible.
    tracing::debug!(
        event = "free_device",
        size_bytes = bytes,
        ptr_addr = ptr as usize,
    );
}

/// Allocate raw device-ONLY memory (`sycl::malloc_device`; true VRAM on dGPU,
/// not host-dereferenceable — touch it only via the memcpy FFIs). Null on
/// failure. Recorded in the VRAM tracker like `raw_malloc_device`; free with
/// `raw_free_tracked`.
#[cfg(feature = "sycl")]
pub fn raw_malloc_device_only(bytes: usize) -> *mut u8 {
    let ptr = unsafe { laiath_gpu_malloc_device_only(bytes as i64) };
    if !ptr.is_null() {
        crate::vram_tracker::record_alloc_tagged(bytes, crate::vram_tracker::Tag::Other);
        tracing::debug!(
            event = "malloc_device",
            size_bytes = bytes,
            ptr_addr = ptr as usize,
            purpose = "device_only",
        );
    }
    ptr
}

/// Tier copy: async D2H `dev -> host_out`, then H2D `host_in -> dev` ordered
/// after it, both on the copy queue (tagged tier list). Ordered only within
/// this call: a later copy touching `dev` or `host_out` must come after
/// `raw_copy_queue_wait_tiers`.
/// `host_in` null: D2H-only `dev -> host_out` (one tagged tier event, no wait);
/// `host_out` is valid and `dev` reusable only after `raw_copy_queue_wait_tiers`.
#[cfg(feature = "sycl")]
pub fn raw_copy_swap(dev: *mut u8, host_out: *mut u8, host_in: *const u8, bytes: usize) -> i32 {
    unsafe { laiath_gpu_copy_swap(dev, host_out, host_in, bytes as i64) }
}

/// Async H2D on the copy queue, tagged as a tier copy.
#[cfg(feature = "sycl")]
pub fn raw_memcpy_h2d_copy_queue_tiers(dst: *mut u8, src: *const u8, bytes: usize) -> i32 {
    unsafe { laiath_gpu_memcpy_h2d_copy_queue_tiers(dst, src, bytes as i64) }
}

/// Async D2H on the copy queue (legacy list; does not wait behind compute).
#[cfg(feature = "sycl")]
pub fn raw_memcpy_d2h_copy_queue(host: *mut u8, dev: *const u8, bytes: usize) -> i32 {
    unsafe { laiath_gpu_memcpy_d2h_copy_queue(host, dev, bytes as i64) }
}

/// Non-blocking: compute queue depends on pending TIER copies only.
#[cfg(feature = "sycl")]
pub fn depend_on_copies_tiers() -> i32 {
    unsafe { laiath_gpu_depend_on_copies_tiers() }
}

/// Host-blocking wait on every tier copy submitted so far.
#[cfg(feature = "sycl")]
pub fn raw_copy_queue_wait_tiers() -> i32 {
    unsafe { laiath_gpu_copy_queue_wait_tiers() }
}

/// Host-blocking wait on the whole copy queue (all copies, both lists).
#[cfg(feature = "sycl")]
pub fn raw_copy_queue_wait() -> i32 {
    unsafe { laiath_gpu_copy_queue_wait() }
}

/// Test introspection: pending copy events in the legacy (`tiers=false`) or
/// tier (`tiers=true`) list.
#[cfg(feature = "sycl")]
pub fn copy_events_pending(tiers: bool) -> usize {
    let n = unsafe { raw::laiath_gpu_copy_events_pending(if tiers { 1 } else { 0 }) };
    n.max(0) as usize
}

/// Device free memory in bytes (`ext_intel_free_memory`); `None` if the
/// runtime does not report it (on Level Zero needs `ZES_ENABLE_SYSMAN=1`).
#[cfg(feature = "sycl")]
pub fn device_free_memory_bytes() -> Option<u64> {
    let n = unsafe { raw::laiath_gpu_device_free_bytes() };
    if n < 0 { None } else { Some(n as u64) }
}

// ---------------------------------------------------------------------------
// dGPU SMoE tier ops (sycl/moe_tier_ops.cpp; plan 10-10 §4). All submit on the
// main in-order compute queue and never block, except `raw_gpu_event_wait_release`.
// ---------------------------------------------------------------------------

/// One plane of the prefill SoA gather (C `LaiathGatherPlane`): for every
/// expert `e`, `len` bytes `src_tab[e] + src_off -> dst_base + dst_off + e*len`.
/// Plain data, available without the `sycl` feature (descriptor builders are
/// sycl-free).
#[repr(C)]
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct GatherPlane {
    pub src_off: u64,
    pub len: u64,
    pub dst_off: u64,
}

/// Device (expert, plane) gather into the plane-major prefill arena.
/// `src_tab`: host/shared USM (pinned) array of `n_experts` device-accessible
/// record pointers (VRAM, device staging or pinned host). `src_tab` and every
/// source must stay valid until the returned event is released with
/// `raw_gpu_event_wait_release`; `planes` (<= 16, non-overlapping dst ranges)
/// is copied at submit. `Ok(0)` = nothing submitted. `Err(rc)` = rejected
/// descriptor or submit failure (nothing in flight).
#[cfg(feature = "sycl")]
pub fn raw_moe_prefill_gather_soa(
    src_tab: *const *const u8,
    n_experts: usize,
    planes: &[GatherPlane],
    dst_base: *mut u8,
) -> Result<u64, i32> {
    let n_experts = i32::try_from(n_experts).map_err(|_| -1)?;
    let n_planes = i32::try_from(planes.len()).map_err(|_| -1)?;
    let mut ev = 0u64;
    let rc = unsafe {
        laiath_moe_prefill_gather_soa(src_tab, n_experts, planes.as_ptr(), n_planes, dst_base, &mut ev)
    };
    if rc != 0 { Err(rc) } else { Ok(ev) }
}

/// Host wait on a gather event, then release it. `0` -> no-op `0`; an unknown
/// or already-released handle -> `-1`.
#[cfg(feature = "sycl")]
pub fn raw_gpu_event_wait_release(ev: u64) -> i32 {
    unsafe { laiath_gpu_event_wait_release(ev) }
}

/// Test introspection: live (unreleased) kernel event handles.
#[cfg(feature = "sycl")]
pub fn kernel_events_live() -> usize {
    let n = unsafe { raw::laiath_gpu_kernel_events_live() };
    n.max(0) as usize
}

/// For `i in 0..n_total`: `b = table_layer[topk_idx[i]]`,
/// `out_ptrs[p*n_total + i] = b + plane_offs[p]` (0 if `b == 0` or idx < 0),
/// `hits_layer[idx] += 1` (atomic; may be null). All pointers are device
/// memory; `plane_offs` (<= 13) is copied at submit. `out_ptrs` holds
/// `plane_offs.len() * cap_total` entries (size it `13 * cap_total`);
/// `n_total > cap_total` -> `-1`, nothing written. `idx < n_experts` is the
/// caller's contract (not checkable here; see `raw_moe_resolve_layer_expert_ptrs`).
#[cfg(feature = "sycl")]
pub fn raw_moe_resolve_expert_ptrs(
    table_layer: *const u64,
    topk_idx: *const i32,
    n_total: usize,
    plane_offs: &[u64],
    out_ptrs: *mut u64,
    cap_total: usize,
    hits_layer: *mut u32,
) -> i32 {
    let (Ok(n_total), Ok(n_planes)) = (i32::try_from(n_total), i32::try_from(plane_offs.len())) else {
        return -1;
    };
    let cap_total = cap_total.min(i32::MAX as usize) as i32;
    unsafe {
        laiath_moe_resolve_expert_ptrs(
            table_layer, topk_idx, n_total, plane_offs.as_ptr(), n_planes, out_ptrs, cap_total, hits_layer,
        )
    }
}

/// Layer-indexed resolve over the whole device table `table[n_layers * n_experts]`
/// (and `hits[n_layers * n_experts]`, may be null): rejects `layer_idx >= n_layers`
/// with `-1` and no submission (RT-28), then resolves against row `layer_idx`.
#[cfg(feature = "sycl")]
#[allow(clippy::too_many_arguments)]
pub fn raw_moe_resolve_layer_expert_ptrs(
    table: *const u64,
    hits: *mut u32,
    n_layers: usize,
    n_experts: usize,
    layer_idx: usize,
    topk_idx: *const i32,
    n_total: usize,
    plane_offs: &[u64],
    out_ptrs: *mut u64,
    cap_total: usize,
) -> i32 {
    if layer_idx >= n_layers || table.is_null() {
        return -1;
    }
    let row = layer_idx * n_experts;
    let hits_layer = if hits.is_null() { hits } else { hits.wrapping_add(row) };
    raw_moe_resolve_expert_ptrs(
        table.wrapping_add(row), topk_idx, n_total, plane_offs, out_ptrs, cap_total, hits_layer,
    )
}

/// Table-mode SMOE substitution inputs for [`raw_moe_resolve_expert_ptrs_smoe`]
/// (10-16 plan §2.3). `router_logits`: device f32 `[n_total / n_used x stride]`
/// raw router logits, token t's row at `t * stride` with stride = `logits_stride`
/// when > 0, else `n_experts` (0 = every pre-existing caller; `logits_stride` in
/// `1..n_experts` -> `-1`). VRAM residency = table pointer in `[vram_lo, vram_hi)`.
/// `subs` / `host_demand` (nullable device u32): for the plain wrapper a single
/// counter; for the layer wrapper a per-layer array `[n_layers]` (offset by `layer_idx`).
#[cfg(feature = "sycl")]
#[derive(Clone, Copy, Debug)]
pub struct SmoeSubst {
    pub router_logits: *const f32,
    pub n_experts: usize,
    pub n_used: usize,
    /// Row stride of `router_logits` in floats; 0 = `n_experts`.
    pub logits_stride: usize,
    pub vram_lo: u64,
    pub vram_hi: u64,
    pub max_alpha: f32,
    pub subs: *mut u32,
    pub host_demand: *mut u32,
}

/// f32 logit-difference thresholds `(ln(1 + a), -ln(1 - a))` the SMOE resolve
/// kernel compares against (`alpha_miss <= a` <=> `max(L_miss - S, 0) <= .0`,
/// `alpha_sub <= a` <=> `max(S - L_c, 0) <= .1`). Computed in f64 and rounded
/// once, exactly as moe_tier_ops.cpp does, so host references agree bit-for-bit.
pub fn smoe_alpha_thresholds(max_alpha: f32) -> (f32, f32) {
    let a = f64::from(max_alpha);
    (a.ln_1p() as f32, -(-a).ln_1p() as f32)
}

/// [`raw_moe_resolve_expert_ptrs`] plus table-mode SMOE substitution: a host-resident
/// request may take the base of the first VRAM-resident expert among its token's ranks
/// `n_used+1..16` within `max_alpha` (rule: sycl/ffi.h, WP-K-design.md). Hits count the
/// requested expert. Zero substitutions -> output byte-identical to the plain resolve.
/// `-1`, nothing submitted, on the plain resolve's guards or invalid `smoe` fields.
#[cfg(feature = "sycl")]
pub fn raw_moe_resolve_expert_ptrs_smoe(
    table_layer: *const u64,
    topk_idx: *const i32,
    n_total: usize,
    plane_offs: &[u64],
    out_ptrs: *mut u64,
    cap_total: usize,
    hits_layer: *mut u32,
    smoe: &SmoeSubst,
) -> i32 {
    let (Ok(n_total), Ok(n_planes), Ok(n_experts), Ok(n_used), Ok(logits_stride)) = (
        i32::try_from(n_total),
        i32::try_from(plane_offs.len()),
        i32::try_from(smoe.n_experts),
        i32::try_from(smoe.n_used),
        i32::try_from(smoe.logits_stride),
    ) else {
        return -1;
    };
    let cap_total = cap_total.min(i32::MAX as usize) as i32;
    unsafe {
        laiath_moe_resolve_expert_ptrs_smoe(
            table_layer, topk_idx, n_total, plane_offs.as_ptr(), n_planes, out_ptrs, cap_total, hits_layer,
            smoe.router_logits, n_experts, n_used, logits_stride, smoe.vram_lo, smoe.vram_hi, smoe.max_alpha,
            smoe.subs, smoe.host_demand,
        )
    }
}

/// Layer-indexed [`raw_moe_resolve_expert_ptrs_smoe`] over the whole device table
/// `table[n_layers * smoe.n_experts]`, `hits[n_layers * n_experts]` and the per-layer
/// counters `smoe.subs[n_layers]` / `smoe.host_demand[n_layers]` (each may be null):
/// `layer_idx >= n_layers` or a null table -> `-1`, no submission (RT-28).
#[cfg(feature = "sycl")]
#[allow(clippy::too_many_arguments)]
pub fn raw_moe_resolve_layer_expert_ptrs_smoe(
    table: *const u64,
    hits: *mut u32,
    n_layers: usize,
    layer_idx: usize,
    topk_idx: *const i32,
    n_total: usize,
    plane_offs: &[u64],
    out_ptrs: *mut u64,
    cap_total: usize,
    smoe: &SmoeSubst,
) -> i32 {
    if layer_idx >= n_layers || table.is_null() {
        return -1;
    }
    let row = layer_idx * smoe.n_experts;
    let off = |p: *mut u32, n: usize| if p.is_null() { p } else { p.wrapping_add(n) };
    let layer = SmoeSubst { subs: off(smoe.subs, layer_idx), host_demand: off(smoe.host_demand, layer_idx), ..*smoe };
    raw_moe_resolve_expert_ptrs_smoe(
        table.wrapping_add(row), topk_idx, n_total, plane_offs, out_ptrs, cap_total, off(hits, row), &layer,
    )
}

/// Ordered device-table update `table[idx[k]] = val[k]` (n <= 512, idx >= 0,
/// last write wins): applied before any compute submission made after this
/// returns. `idx`/`val` are copied at submit.
#[cfg(feature = "sycl")]
pub fn raw_moe_table_apply(table: *mut u64, idx: &[i32], val: &[u64]) -> i32 {
    if idx.len() != val.len() {
        return -1;
    }
    let Ok(n) = i32::try_from(idx.len()) else { return -1 };
    unsafe { laiath_moe_table_apply(table, idx.as_ptr(), val.as_ptr(), n) }
}

/// 10-20 CPU expert export (rule: `sycl/ffi.h` `laiath_moe_cpu_export`, plan §C1/§C3): copies
/// the f32 rows `x_f32[seq_len * hidden]` and the host-tier slots of the resolved plane arrays
/// `ptrs` (plane p of slot s at `ptrs[p * n_total + s]`) into the pinned window `desc`
/// (`CpuExpDescHdr`, header fields written by the caller first), nulls those slots' planes in
/// `ptrs`, and writes `desc.seq = seq` last. A slot stays on the GPU when its plane-0 pointer is
/// 0 or inside `vram` or `ring` (`(lo, hi)` half-open, `(0, 0)` = empty), or when `!select`.
/// `-1`, nothing submitted, on the guards listed in ffi.h.
#[cfg(feature = "sycl")]
#[allow(clippy::too_many_arguments)]
pub fn raw_moe_cpu_export(
    ptrs: *mut u64,
    n_planes: usize,
    n_total: usize,
    topk_idx: *const i32,
    topk_wgt: *const f32,
    x_f32: *const f32,
    seq_len: usize,
    hidden: usize,
    vram: (u64, u64),
    ring: (u64, u64),
    select: bool,
    desc: *mut u8,
    seq: u32,
) -> i32 {
    let (Ok(n_planes), Ok(n_total), Ok(seq_len), Ok(hidden)) =
        (i32::try_from(n_planes), i32::try_from(n_total), i32::try_from(seq_len), i32::try_from(hidden))
    else {
        return -1;
    };
    unsafe {
        laiath_moe_cpu_export(
            ptrs, n_planes, n_total, topk_idx, topk_wgt, x_f32, seq_len, hidden, vram.0, vram.1, ring.0, ring.1,
            i32::from(select), desc, seq,
        )
    }
}

/// 10-20 CPU expert combine (plan §C5): `accum_bf16[i] = bf16_rne(f32(accum_bf16[i]) + y[i])`
/// for `i < seq_len * hidden`, `y` read in place from host USM. `-1`, nothing submitted, on
/// null / non-USM pointers or a zero dimension.
#[cfg(feature = "sycl")]
pub fn raw_moe_cpu_combine(y: *const f32, accum_bf16: *mut u16, hidden: usize, seq_len: usize) -> i32 {
    let (Ok(hidden), Ok(seq_len)) = (i32::try_from(hidden), i32::try_from(seq_len)) else { return -1 };
    unsafe { laiath_moe_cpu_combine(y, accum_bf16, hidden, seq_len) }
}

/// 12-16 WP-S1q6 (C-NULL) f32 combine: `out[i] += y[i]` (one f32 add) for `i < seq_len * hidden`, on the main
/// in-order queue (after the qwen4moe experts kernel that skipped the CPU slots, before the residual); `y` read in
/// place (any USM, host USM included). `-1`, nothing submitted, on null / non-USM pointers or a zero dimension.
/// The bf16 [`raw_moe_cpu_combine`] is unchanged (the Qwen3.6 table path).
#[cfg(feature = "sycl")]
pub fn raw_moe_cpu_combine_f32(y: *const f32, out: *mut f32, hidden: usize, seq_len: usize) -> i32 {
    let (Ok(hidden), Ok(seq_len)) = (i32::try_from(hidden), i32::try_from(seq_len)) else { return -1 };
    unsafe { laiath_moe_cpu_combine_f32(y, out, hidden, seq_len) }
}

// ---------------------------------------------------------------------------
// dGPU SMoE next-layer expert prefetch (sycl/moe_prefetch.cpp; 10-18 plan §3.3-3.4, §6).
// Hand-maintained (outside the @laiath-trace block). Overlay rule: moe_prefetch.cpp header.
// ---------------------------------------------------------------------------

/// Max staging slots per parity set (`p`).
pub const PREFETCH_MAX_P: usize = 8;
/// Max predictions per stage (`n_tok * n_used`).
pub const PREFETCH_MAX_PRED: usize = 64;

#[cfg(feature = "sycl")]
#[repr(C)]
struct RawPrefetchStage {
    table_layer: *const u64,
    pred_idx: *const i32,
    pred_wgt: *const f32,
    tags: *mut u64,
    used: *mut u32,
    plan: *mut u64,
    slots: *mut u8,
    pf: *mut u32,
    n_tok: u64,
    n_used: u64,
    vram_lo: u64,
    vram_hi: u64,
    slot_bytes: u64,
    p: u64,
    parity: u64,
    key_base: u32,
    generation: u32,
    min_wgt: f32,
}

#[cfg(feature = "sycl")]
#[repr(C)]
struct RawPrefetchPatch {
    ptrs: *mut u64,
    topk_idx: *const i32,
    plane_offs: *const u64,
    tags: *const u64,
    used: *mut u32,
    slots: *const u8,
    pf: *mut u32,
    n_total: u64,
    cap_total: u64,
    n_planes: u64,
    vram_lo: u64,
    vram_hi: u64,
    slot_bytes: u64,
    p: u64,
    parity: u64,
    key_base: u32,
    generation: u32,
}

#[cfg(feature = "sycl")]
unsafe extern "C" {
    fn laiath_moe_prefetch_init() -> i32;
    fn laiath_moe_prefetch_tier_engine() -> i32;
    fn laiath_moe_prefetch_stage(s: *const RawPrefetchStage) -> i32;
    fn laiath_moe_prefetch_patch(s: *const RawPrefetchPatch) -> i32;
    fn laiath_moe_prefetch_drain() -> i32;
    fn laiath_moe_prefetch_test_set_flags(flags: u32) -> i32;
    fn laiath_moe_prefetch_test_stats(out: *mut u64, n: i32) -> i32;
    fn laiath_moe_prefetch_test_hash(
        ptrs: *const u64, n_total: i32, plane_len: *const u64, n_planes: i32, spin: u32, out: *mut u64,
    ) -> i32;
    fn laiath_moe_prefetch_hash_slots(ptrs: *const u64, n: i32, bytes: u64, out: *mut u64) -> i32;
    fn laiath_moe_prefetch_test_stamp() -> i32;
    fn laiath_moe_prefetch_test_copy_busy() -> i32;
    fn laiath_moe_prefetch_test_times(kind: i32, out: *mut u64, max_pairs: i32) -> i32;
    fn laiath_moe_prefetch_test_phases(out: *mut u64, max_jobs: i32) -> i32;
    fn laiath_moe_prefetch_test_submit_path() -> i32;
}

/// Create the prefetch side compute queue and the copy-engine queue (in-order, copy-only engine
/// ordinal). `0` = available; `< 0` = no copy-only engine / creation failed: prefetch must stay
/// off (`table prefetch off reason=no_copy_engine`; no EU fallback in production). Engine thread.
#[cfg(feature = "sycl")]
pub fn raw_moe_prefetch_init() -> i32 {
    unsafe { laiath_moe_prefetch_init() }
}

/// After [`raw_moe_prefetch_init`] succeeded: `0` = the prefetch copy engine is the one the tier
/// copy queue shares (`tier_engine=same`), `1` = a distinct engine (`tier_engine=distinct`);
/// `-1` = not initialized.
#[cfg(feature = "sycl")]
pub fn raw_moe_prefetch_tier_engine() -> i32 {
    unsafe { laiath_moe_prefetch_tier_engine() }
}

/// Stage target layer T into ring parity `parity` (plan §3.3 v2 / §3.4): records a main-queue
/// marker and queues a job for the prefetch worker (select on the worker host, then copy-engine
/// copies + 8-byte READY writes). `min_wgt` (plan §12.4): a predicted key whose summed weight is
/// `w < min_wgt` (strict; NaN drops nothing) is not staged; `0.0` = v1 for non-negative weights.
/// A job whose successor job's marker already completed when the worker pops it is shed (I13). Device pointers `table_layer[E]` (`pred_idx < E` is the
/// caller's contract), `pred_idx` / `pred_wgt [n_tok x n_used]`, `tags[2p]`, `used[2p]`,
/// `slots[2p * slot_bytes]`, `pf[4]` = issued, useful, late, wasted; `plan` = HOST USM `[4p]`
/// u64 (`[src(2p), ready_tag(2p)]`, else rc `-1`). Every planned host source and every buffer
/// here must stay valid until [`raw_moe_prefetch_drain`] returned `0`.
#[cfg(feature = "sycl")]
#[derive(Clone, Copy, Debug)]
pub struct PrefetchStage {
    pub table_layer: *const u64,
    pub pred_idx: *const i32,
    pub pred_wgt: *const f32,
    pub n_tok: usize,
    pub n_used: usize,
    pub key_base: u32,
    pub vram_lo: u64,
    pub vram_hi: u64,
    pub tags: *mut u64,
    pub used: *mut u32,
    pub plan: *mut u64,
    pub slots: *mut u8,
    pub slot_bytes: usize,
    pub p: usize,
    pub parity: usize,
    pub generation: u32,
    pub pf: *mut u32,
    /// Appended last (WP-Ob); every caller sets `0.0` until WP-H3b writes `PREFETCH_MIN_WGT`.
    pub min_wgt: f32,
}

/// Never blocks the host; the main queue never waits on prefetch work. `p` in 1..=8, `parity`
/// in {0,1}, `generation != 0`, `n_tok * n_used <= 64` (0 -> `0`, nothing queued). rc `0` =
/// queued; `1` = skipped (job FIFO full: nothing queued, tags untouched; count `pf_skipped`);
/// `-1` = rejected / error, `-2` = latched off (worker error or drain timeout): no slot of the
/// call becomes READY.
#[cfg(feature = "sycl")]
pub fn raw_moe_prefetch_stage(s: &PrefetchStage) -> i32 {
    let r = RawPrefetchStage {
        table_layer: s.table_layer,
        pred_idx: s.pred_idx,
        pred_wgt: s.pred_wgt,
        tags: s.tags,
        used: s.used,
        plan: s.plan,
        slots: s.slots,
        pf: s.pf,
        n_tok: s.n_tok as u64,
        n_used: s.n_used as u64,
        vram_lo: s.vram_lo,
        vram_hi: s.vram_hi,
        slot_bytes: s.slot_bytes as u64,
        p: s.p as u64,
        parity: s.parity as u64,
        key_base: s.key_base,
        generation: s.generation,
        min_wgt: s.min_wgt,
    };
    unsafe { laiath_moe_prefetch_stage(&r) }
}

/// Patch inputs: `ptrs` plane layout exactly as the resolve (`ptrs + p * n_total`),
/// `plane_offs` (<= 13) the same offsets the resolve used for this layer.
#[cfg(feature = "sycl")]
#[derive(Clone, Copy, Debug)]
pub struct PrefetchPatch<'a> {
    pub ptrs: *mut u64,
    pub n_total: usize,
    pub cap_total: usize,
    pub topk_idx: *const i32,
    pub plane_offs: &'a [u64],
    pub key_base: u32,
    pub vram_lo: u64,
    pub vram_hi: u64,
    pub tags: *const u64,
    pub used: *mut u32,
    pub slots: *const u8,
    pub slot_bytes: usize,
    pub p: usize,
    pub parity: usize,
    pub generation: u32,
    pub pf: *mut u32,
}

/// Main queue, in order after the resolve of the same layer: a host read whose key has a
/// READY tag of (generation, key_base + topk_idx[i]) in `parity` is re-pointed to the staged slot
/// (`pf[1]` useful once per slot); a PENDING match keeps the host pointer (`pf[2]` late).
/// `late` is a lower bound of the backlog: a select that has not yet run leaves the older tag,
/// and that read counts as neither useful nor late.
/// Never writes anything but `ptrs` of re-pointed entries, `used`, `pf[1..3]`.
#[cfg(feature = "sycl")]
pub fn raw_moe_prefetch_patch(s: &PrefetchPatch<'_>) -> i32 {
    let r = RawPrefetchPatch {
        ptrs: s.ptrs,
        topk_idx: s.topk_idx,
        plane_offs: s.plane_offs.as_ptr(),
        tags: s.tags,
        used: s.used,
        slots: s.slots,
        pf: s.pf,
        n_total: s.n_total as u64,
        cap_total: s.cap_total as u64,
        n_planes: s.plane_offs.len() as u64,
        vram_lo: s.vram_lo,
        vram_hi: s.vram_hi,
        slot_bytes: s.slot_bytes as u64,
        p: s.p as u64,
        parity: s.parity as u64,
        key_base: s.key_base,
        generation: s.generation,
    };
    unsafe { laiath_moe_prefetch_patch(&r) }
}

/// Drain (plan §3.3 I7, §13.3 I11): `0` once every job queued before the call was processed
/// (or discarded by the latch) and the side + copy-engine queues are idle (`0` at once when no
/// job was ever queued); `1` after `PF_DRAIN_BOUND_MS` = 1000 ms: prefetch is latched off and
/// the caller must NEVER free the ring / plan / tag / predictor memory afterwards. Required
/// before freeing or reusing any memory a stage reads or writes (DA-3). Any thread.
#[cfg(feature = "sycl")]
pub fn raw_moe_prefetch_drain() -> i32 {
    unsafe { laiath_moe_prefetch_drain() }
}

/// Verify-dev hash (plan §13.1), MAIN queue, no dependency on the worker / copy engine (I1, I12):
/// `out[i]` = word hash of `bytes` bytes at `ptrs[i]` (0 for a null / unaligned pointer).
/// `ptrs`: device-accessible `u64[n]` (slot or source pointers); `out`: DEVICE `u64[n]`.
/// `bytes % 8 == 0`, `bytes > 0`. `0` = enqueued (read `out` after a main-queue sync), `-1` = rejected.
#[cfg(feature = "sycl")]
pub fn raw_moe_prefetch_hash_slots(ptrs: *const u64, n: usize, bytes: usize, out: *mut u64) -> i32 {
    let Ok(n) = i32::try_from(n) else { return -1 };
    unsafe { laiath_moe_prefetch_hash_slots(ptrs, n, bytes as u64, out) }
}

/// TEST ONLY: fault / timing flags of the prefetch pipeline. Production code never calls these
/// (DA-2 / DA-17; grep outside `tests/` must be empty).
#[cfg(feature = "sycl")]
#[doc(hidden)]
pub mod prefetch_test {
    /// Stage does not depend on the main-queue marker (captured at the stage call).
    pub const DROP_MARKER: u32 = 1;
    /// `raw_moe_prefetch_drain` returns without waiting.
    pub const DROP_DRAIN: u32 = 2;
    /// The worker blocks before its next item (job or drain fence) while set.
    pub const HOLD_WORKER: u32 = 4;
    /// v1 name of [`HOLD_WORKER`] (same bit; engine-base tests still use it).
    pub const HOLD_PRE: u32 = HOLD_WORKER;
    /// The worker blocks between a select's completion and its copies while set.
    pub const HOLD_MID: u32 = 8;
    /// Host gate on the main queue before every following `hash` reader.
    pub const HOLD_MAIN: u32 = 16;
    /// The job copies with an EU kernel on the side compute queue (+ side-queue publish kernel)
    /// instead of the copy engine (V12 `row=neg`).
    pub const EU_COPY: u32 = 32;
    /// Record every copy-engine slot copy and the last publish ([`times`], [`copy_busy`]; V12).
    pub const RECORD: u32 = 64;
    /// Pre-fix submission path (WP-I5, V12 `row=stress_neg` child only): the worker's driver
    /// submissions skip the process-wide Level Zero submission lock (the 10-19 deadlock path).
    pub const PRE_FIX_SUBMIT: u32 = 128;
    /// Slow EU copy (implies `EU_COPY`): each copy work-item spins `units * 256` iterations first.
    pub const fn slow_copy(units: u32) -> u32 {
        units << 8
    }

    pub fn set_flags(flags: u32) -> i32 {
        unsafe { super::laiath_moe_prefetch_test_set_flags(flags) }
    }

    /// Worker counters of the current runtime instance.
    #[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
    pub struct Stats {
        pub queued: u64,
        pub skipped: u64,
        pub done: u64,
        pub discarded: u64,
        pub copies: u64,
        pub copy_bytes: u64,
        pub publishes: u64,
        /// bit 0 worker error, bit 1 drain timeout.
        pub latch: u64,
        pub in_fifo: u64,
        pub worker_started: bool,
        /// Jobs shed (I13: popped after the successor job's marker completed; nothing written).
        pub shed: u64,
    }

    pub fn stats() -> Stats {
        let mut v = [0u64; 11];
        let n = unsafe { super::laiath_moe_prefetch_test_stats(v.as_mut_ptr(), v.len() as i32) };
        assert_eq!(n, 11, "laiath_moe_prefetch_test_stats");
        Stats {
            queued: v[0],
            skipped: v[1],
            done: v[2],
            discarded: v[3],
            copies: v[4],
            copy_bytes: v[5],
            publishes: v[6],
            latch: v[7],
            in_fifo: v[8],
            worker_started: v[9] != 0,
            shed: v[10],
        }
    }

    /// Main-queue reader: `out[p * n_total + i]` = word hash of `plane_len[p]` bytes at
    /// `ptrs[p * n_total + i]` (device arrays `ptrs`, `out`), after a `spin` delay.
    pub fn hash(ptrs: *const u64, n_total: usize, plane_len: &[u64], spin: u32, out: *mut u64) -> i32 {
        let (Ok(n), Ok(np)) = (i32::try_from(n_total), i32::try_from(plane_len.len())) else { return -1 };
        unsafe { super::laiath_moe_prefetch_test_hash(ptrs, n, plane_len.as_ptr(), np, spin, out) }
    }

    /// Empty kernel on the MAIN queue; its device timestamps are recorded ([`times`] kind 1).
    pub fn stamp() -> i32 {
        unsafe { super::laiath_moe_prefetch_test_stamp() }
    }

    /// `Some(true)` while the last copy-engine publish recorded under [`RECORD`] is not complete.
    pub fn copy_busy() -> Option<bool> {
        match unsafe { super::laiath_moe_prefetch_test_copy_busy() } {
            0 => Some(false),
            1 => Some(true),
            _ => None,
        }
    }

    /// Takes (and clears) the recorded events: kind 0 = copy-engine slot copies, 1 = stamps.
    /// Device (start, end) ns per event. Sync / drain first. `None` on error.
    pub fn times(kind: i32, max: usize) -> Option<Vec<(u64, u64)>> {
        let max = max.min(i32::MAX as usize / 2);
        let mut v = vec![0u64; 2 * max];
        let n = unsafe { super::laiath_moe_prefetch_test_times(kind, v.as_mut_ptr(), max as i32) };
        if n < 0 {
            return None;
        }
        Some((0..n as usize).map(|k| (v[2 * k], v[2 * k + 1])).collect())
    }

    /// Worker submission path in effect now: `"l0_submit_lock"` (production: every Level Zero
    /// append of the process serialized by one lock, WP-I5) or `"pre_fix"` (lock not installed,
    /// or [`PRE_FIX_SUBMIT`] set).
    pub fn submit_path() -> &'static str {
        match unsafe { super::laiath_moe_prefetch_test_submit_path() } {
            1 => "l0_submit_lock",
            _ => "pre_fix",
        }
    }

    /// Takes (and clears) the worker's per-job phase timestamps under [`RECORD`] (host ns: pop,
    /// marker + previous-publish wait done, reads done, table done, submitted).
    pub fn phases(max: usize) -> Option<Vec<[u64; 5]>> {
        let max = max.min(i32::MAX as usize / 5);
        let mut v = vec![0u64; 5 * max];
        let n = unsafe { super::laiath_moe_prefetch_test_phases(v.as_mut_ptr(), max as i32) };
        if n < 0 {
            return None;
        }
        Some((0..n as usize).map(|k| [v[5 * k], v[5 * k + 1], v[5 * k + 2], v[5 * k + 3], v[5 * k + 4]]).collect())
    }
}

// ---------------------------------------------------------------------------
// HostBuffer — pinned host memory for async staging
// ---------------------------------------------------------------------------

/// Pinned host memory buffer (SYCL malloc_host).
/// Accessible by both CPU and GPU DMA engine without page faults.
/// Used as a staging area for async host-to-device copies.
#[cfg(feature = "sycl")]
pub struct HostBuffer {
    ptr: *mut u8,
    size: usize,
}

#[cfg(feature = "sycl")]
impl HostBuffer {
    /// Allocate pinned host memory.
    ///
    /// PR-2 (unified-memory-tracking): records the allocation against
    /// the segregated `host_pinned_*` counter on `vram_tracker` so leaks
    /// are observable via `dump_summary()`. Pinned host is system RAM
    /// mapped for GPU DMA — it intentionally does NOT count against any
    /// of the 6 device-USM `Tag` buckets.
    pub fn new(bytes: usize) -> Result<Self, GpuError> {
        let ptr = unsafe { laiath_gpu_malloc_host(bytes as i64) };
        if ptr.is_null() {
            return Err(GpuError::AllocFailed(bytes));
        }
        crate::vram_tracker::record_host_pinned_alloc(bytes);
        Ok(Self { ptr, size: bytes })
    }

    pub fn as_mut_ptr(&self) -> *mut u8 { self.ptr }
    pub fn as_ptr(&self) -> *const u8 { self.ptr as *const u8 }
    pub fn size(&self) -> usize { self.size }

    /// Copy a host slice into this pinned buffer at the given byte offset.
    /// # Safety
    /// Caller must ensure offset + data.len() <= self.size.
    pub unsafe fn write(&self, offset: usize, data: &[u8]) {
        debug_assert!(offset + data.len() <= self.size);
        unsafe {
            std::ptr::copy_nonoverlapping(data.as_ptr(), self.ptr.add(offset), data.len());
        }
    }

    /// Initiate async H2D copy from this pinned buffer to a device pointer.
    pub fn async_copy_to_device(&self, dst: *mut u8, src_offset: usize, bytes: usize) -> Result<(), GpuError> {
        debug_assert!(src_offset + bytes <= self.size);
        let src = unsafe { self.ptr.add(src_offset) };
        let rc = unsafe { laiath_gpu_memcpy_h2d_async(dst, src as *const u8, bytes as i64) };
        if rc != 0 {
            memcpy_fail_backtrace(true, bytes);
            return Err(GpuError::MemcpyFailed { h2d: true, bytes });
        }
        Ok(())
    }

}

#[cfg(feature = "sycl")]
impl Drop for HostBuffer {
    fn drop(&mut self) {
        unsafe { laiath_gpu_free(self.ptr) };
        // PR-2 (unified-memory-tracking): symmetric pinned-host free
        // counter update. Paired with `record_host_pinned_alloc` in
        // `HostBuffer::new`.
        crate::vram_tracker::record_host_pinned_free(self.size);
    }
}

#[cfg(feature = "sycl")]
unsafe impl Send for HostBuffer {}

// ---------------------------------------------------------------------------
// Host system RAM query — pre-flight probe for the host-RAM KV/GDN tier
// (`docs/architecture/adr-host-kv-tier.md` §5.1 rule 3). No such probe
// existed anywhere in the workspace prior to this (grep for
// `available_memory`/`MemAvailable`/`GlobalMemoryStatusEx`/`sysinfo` was
// empty). Deliberately plain-Rust/std + a hand-declared Win32 FFI import
// (no new crate dependency) — this queries OS host RAM, not the GPU, but is
// sited here per the ADR next to the other device/host memory queries.
// ---------------------------------------------------------------------------

/// Query currently-available (free-for-use) host system RAM, in bytes.
/// `None` if the platform query fails or the platform is unsupported.
#[cfg(all(feature = "sycl", target_os = "linux"))]
pub fn host_available_memory_bytes() -> Option<u64> {
    let text = std::fs::read_to_string("/proc/meminfo").ok()?;
    for line in text.lines() {
        if let Some(rest) = line.strip_prefix("MemAvailable:") {
            let kb: u64 = rest
                .trim()
                .trim_end_matches("kB")
                .trim()
                .parse()
                .ok()?;
            return Some(kb.saturating_mul(1024));
        }
    }
    None
}

#[cfg(all(feature = "sycl", target_os = "windows"))]
pub fn host_available_memory_bytes() -> Option<u64> {
    // Hand-declared subset of `MEMORYSTATUSEX` (winnt.h) — only the fields
    // this probe needs. `kernel32` is linked by default on Windows targets,
    // so no extra `#[link(...)]`/crate dependency is required.
    #[repr(C)]
    struct MemoryStatusEx {
        length: u32,
        memory_load: u32,
        total_phys: u64,
        avail_phys: u64,
        total_page_file: u64,
        avail_page_file: u64,
        total_virtual: u64,
        avail_virtual: u64,
        avail_extended_virtual: u64,
    }
    unsafe extern "system" {
        fn GlobalMemoryStatusEx(buf: *mut MemoryStatusEx) -> i32;
    }
    let mut status = MemoryStatusEx {
        length: std::mem::size_of::<MemoryStatusEx>() as u32,
        memory_load: 0,
        total_phys: 0,
        avail_phys: 0,
        total_page_file: 0,
        avail_page_file: 0,
        total_virtual: 0,
        avail_virtual: 0,
        avail_extended_virtual: 0,
    };
    let ok = unsafe { GlobalMemoryStatusEx(&mut status as *mut MemoryStatusEx) };
    if ok == 0 {
        return None;
    }
    Some(status.avail_phys)
}

#[cfg(all(feature = "sycl", not(any(target_os = "linux", target_os = "windows"))))]
pub fn host_available_memory_bytes() -> Option<u64> {
    None
}

#[cfg(test)]
mod sync_fault_flag_tests {
    use super::{has_sync_fault, record_sync_rc, take_sync_fault};

    // Single test fn: the flag is a process-global static, so splitting this
    // into several #[test]s would race under the parallel test runner.
    #[laiath_test_macros::laiath_test(
        wl="ALL", suite="Pre-Checkin,CI", tier="T1", status="active", needs_gpu="no",
        model="model-agnostic", feature="none", exe="none", api="none",
        judgment="deterministic-assert",
    )]
    #[test]
    fn sync_rc_latches_sticky_fault_until_taken() {
        take_sync_fault(); // start clean
        record_sync_rc(0);
        assert!(!has_sync_fault(), "rc=0 must not latch a fault");

        record_sync_rc(-1);
        assert!(has_sync_fault(), "nonzero rc must latch the fault");
        record_sync_rc(0);
        assert!(has_sync_fault(), "a later clean sync must not clear the latch");

        assert!(take_sync_fault(), "take must report the latched fault");
        assert!(!has_sync_fault(), "take must clear the latch");
        assert!(!take_sync_fault(), "second take must report no fault");
    }
}

#[cfg(all(test, feature = "sycl"))]
mod cov_tests {
    use super::*;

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

    fn roundtrip<T: Copy + PartialEq + std::fmt::Debug>(gpu: &GpuDevice, mk: fn(usize) -> T) {
        let buf = gpu.alloc::<T>(8).expect("alloc");
        assert_eq!(buf.len(), 8);
        assert_eq!(buf.size_bytes(), 8 * std::mem::size_of::<T>());
        assert!(buf.owns());
        assert!(!buf.as_ptr().is_null());
        assert_eq!(buf.as_ptr(), buf.as_mut_ptr() as *const T);
        let src: Vec<T> = (0..8).map(mk).collect();
        buf.copy_from_host(&src).expect("h2d");
        let mut dst: Vec<T> = (0..8).map(|_| mk(99)).collect();
        buf.copy_to_host(&mut dst).expect("d2h");
        assert_eq!(dst, src);
    }

    #[laiath_test_macros::laiath_test(
        wl="ALL", suite="CI", tier="T2", status="active", needs_gpu="inference",
        model="model-agnostic", feature="M3-batching", exe="none", api="none",
        judgment="deterministic-assert",
    )]
    #[test]
    fn cov_gpu_device_enumeration() {
        let _serial = gpu_serial();
        assert!(GpuDevice::device_count() >= 1);
        let (name, mem, _integrated) = GpuDevice::enumerate_device(0).expect("device 0");
        assert!(!name.is_empty());
        assert!(mem > 0);
        assert!(GpuDevice::enumerate_device(-1).is_none());
        assert!(GpuDevice::enumerate_device(100000).is_none());
        let _gpu = gpu_required("cov_gpu_device_enumeration");
        assert_eq!(selected_l0_gpu_index(), -1);
    }

    #[laiath_test_macros::laiath_test(
        wl="ALL", suite="CI", tier="T2", status="active", needs_gpu="inference",
        model="model-agnostic", feature="M3-batching", exe="none", api="none",
        judgment="deterministic-assert",
    )]
    #[test]
    fn cov_gpu_buffer_roundtrip_all_dtypes() {
        let _serial = gpu_serial();
        let gpu = gpu_required("cov_gpu_buffer_roundtrip_all_dtypes");
        roundtrip::<u8>(&gpu, |i| (i * 3 + 1) as u8);
        roundtrip::<f32>(&gpu, |i| i as f32 * 1.5 + 0.25);
        roundtrip::<i32>(&gpu, |i| i as i32 * -7);
        roundtrip::<usize>(&gpu, |i| i * 1000 + 5);
        roundtrip::<u64>(&gpu, |i| ((i as u64) << 33) | 7);
    }

    #[laiath_test_macros::laiath_test(
        wl="ALL", suite="CI", tier="T2", status="active", needs_gpu="inference",
        model="model-agnostic", feature="M3-batching", exe="none", api="none",
        judgment="deterministic-assert",
    )]
    #[test]
    fn cov_gpu_alloc_device_only_roundtrip() {
        let _serial = gpu_serial();
        let gpu = gpu_required("cov_gpu_alloc_device_only_roundtrip");
        let buf = gpu.alloc_device_only::<u16>(16).expect("alloc_device_only");
        let src: Vec<u16> = (0..16).map(|i| i * 257 + 3).collect();
        buf.copy_from_host(&src).expect("h2d");
        let mut dst = vec![0u16; 16];
        buf.copy_to_host(&mut dst).expect("d2h");
        assert_eq!(dst, src);
    }

    #[laiath_test_macros::laiath_test(
        wl="ALL", suite="CI", tier="T2", status="active", needs_gpu="inference",
        model="model-agnostic", feature="M3-batching", exe="none", api="none",
        judgment="deterministic-assert",
    )]
    #[test]
    fn cov_gpu_buffer_size_mismatch_errors() {
        let _serial = gpu_serial();
        let gpu = gpu_required("cov_gpu_buffer_size_mismatch_errors");
        let buf = gpu.alloc::<u32>(4).expect("alloc");
        let five = [1u32, 2, 3, 4, 5];
        let e = buf.copy_from_host(&five).unwrap_err();
        assert!(matches!(e, GpuError::BufferSizeMismatch { h2d: true, src_len: 5, dst_count: 4 }));
        assert_eq!(e.to_string(), "buffer-size mismatch (h2d=true, src_len=5, dst_count=4)");
        let mut out = [0u32; 5];
        let e = buf.copy_to_host(&mut out).unwrap_err();
        assert!(matches!(e, GpuError::BufferSizeMismatch { h2d: false, src_len: 5, dst_count: 4 }));
        assert_eq!(e.to_string(), "buffer-size mismatch (h2d=false, src_len=5, dst_count=4)");
    }

    #[laiath_test_macros::laiath_test(
        wl="ALL", suite="CI", tier="T2", status="active", needs_gpu="inference",
        model="model-agnostic", feature="M3-batching", exe="none", api="none",
        judgment="deterministic-assert",
    )]
    #[test]
    fn cov_gpu_borrow_bytes_alias() {
        let _serial = gpu_serial();
        let gpu = gpu_required("cov_gpu_borrow_bytes_alias");
        let donor = gpu.alloc::<u32>(8).expect("alloc");
        let words: Vec<u32> = (0..8u32).map(|i| 0x0001_0000 * (i + 1) + i).collect();
        donor.copy_from_host(&words).expect("h2d");
        {
            let alias = DeviceBuffer::<u16>::borrow_bytes(&donor, 8, 4);
            assert!(!alias.owns());
            assert_eq!(alias.len(), 4);
            assert_eq!(alias.as_ptr() as usize, donor.as_ptr() as usize + 8);
            let mut got = [0u16; 4];
            alias.copy_to_host(&mut got).expect("d2h alias");
            let want = [
                (words[2] & 0xFFFF) as u16,
                (words[2] >> 16) as u16,
                (words[3] & 0xFFFF) as u16,
                (words[3] >> 16) as u16,
            ];
            assert_eq!(got, want);
        }
        let mut back = vec![0u32; 8];
        donor.copy_to_host(&mut back).expect("d2h donor");
        assert_eq!(back, words);
    }

    #[laiath_test_macros::laiath_test(
        wl="ALL", suite="CI", tier="T2", status="active", needs_gpu="inference",
        model="model-agnostic", feature="M3-batching", exe="none", api="none",
        judgment="deterministic-assert",
    )]
    #[test]
    fn cov_gpu_arena_alloc_upload_views() {
        let _serial = gpu_serial();
        let gpu = gpu_required("cov_gpu_arena_alloc_upload_views");
        // SAFETY: GPU tests of this binary run serialised (gpu_serial, --test-threads=1).
        unsafe { std::env::set_var("LAIATH_ARENA_SHARED", "1") };
        let forced = DeviceArena::new(&gpu, 4096);
        unsafe { std::env::remove_var("LAIATH_ARENA_SHARED") };
        let forced = forced.expect("arena new (env shared)");
        assert!(forced.is_shared());
        assert_eq!(forced.capacity(), 4096);
        let default_arena = DeviceArena::new(&gpu, 4096).expect("arena new (default)");
        assert_eq!(default_arena.capacity(), 4096);
        assert!(!default_arena.base_ptr().is_null());

        let mut arena = DeviceArena::new_shared(4096).expect("new_shared");
        assert!(arena.is_shared());
        assert_eq!(arena.capacity(), 4096);
        assert!(!arena.base_ptr().is_null());

        let v32 = arena.alloc::<u32>(4).expect("alloc u32");
        let v64 = arena.alloc::<u64>(2).expect("alloc u64");
        assert_eq!(v64.as_ptr() as usize % 8, 0);
        assert!(arena.used() >= 32);
        assert_eq!(v32.len(), 4);
        arena.upload(&v32, &[10u32, 20, 30, 40]).expect("upload u32");
        let mut got = [0u32; 4];
        v32.copy_to_host(&mut got).expect("view d2h");
        assert_eq!(got, [10, 20, 30, 40]);
        v32.copy_from_host(&[1u32, 2, 3, 4]).expect("view h2d");
        v32.copy_to_host(&mut got).expect("view d2h");
        assert_eq!(got, [1, 2, 3, 4]);
        let alias = v32.borrow_raw();
        assert_eq!(alias.as_ptr(), v32.as_ptr());
        assert_eq!(alias.as_mut_ptr(), v32.as_mut_ptr());
        assert_eq!(alias.len(), 4);

        let empty = DeviceView::<u32>::empty();
        assert_eq!(empty.len(), 0);
        assert!(empty.as_ptr().is_null());
        assert!(empty.as_mut_ptr().is_null());

        match arena.alloc::<u8>(1 << 20) {
            Err(GpuError::AllocFailed(n)) => assert_eq!(n, 1048576),
            other => panic!("expected AllocFailed(1048576), got {:?}", other.map(|v| v.len())),
        }
        arena.rewind();
        assert_eq!(arena.used(), 0);
        assert_eq!(DeviceArena::empty().capacity(), 0);
    }

    #[laiath_test_macros::laiath_test(
        wl="ALL", suite="CI", tier="T2", status="active", needs_gpu="inference",
        model="model-agnostic", feature="M3-batching", exe="none", api="none",
        judgment="deterministic-assert",
    )]
    #[test]
    fn cov_gpu_sync_and_prefetch_wrappers() {
        let _serial = gpu_serial();
        let gpu = gpu_required("cov_gpu_sync_and_prefetch_wrappers");
        gpu.sync_all();
        assert!(!gpu.has_fault());
        assert_eq!(unsafe { laiath_gpu_sync_all() }, 0);

        let buf = gpu.alloc::<f32>(64).expect("alloc");
        let bytes = 64 * std::mem::size_of::<f32>();
        gpu.prefetch(buf.as_ptr() as *const u8, bytes);
        assert_eq!(unsafe { laiath_gpu_prefetch(buf.as_ptr() as *const u8, bytes as i64) }, 0);
        assert_eq!(unsafe { laiath_gpu_prefetch(std::ptr::null(), 16) }, -1);

    }

    #[laiath_test_macros::laiath_test(
        wl="ALL", suite="CI", tier="T2", status="active", needs_gpu="inference",
        model="model-agnostic", feature="M3-batching", exe="none", api="none",
        judgment="deterministic-assert",
    )]
    #[test]
    fn cov_gpu_dev_hash_and_host_buffer() {
        let _serial = gpu_serial();
        let gpu = gpu_required("cov_gpu_dev_hash_and_host_buffer");
        let out = gpu.alloc::<u64>(4).expect("alloc out");
        out.copy_from_host(&[0xFFu64; 4]).expect("h2d out");
        assert_eq!(dev_hash_zero(out.as_mut_ptr(), 4), 0);
        gpu.sync();
        let mut got = [1u64; 4];
        out.copy_to_host(&mut got).expect("d2h");
        assert_eq!(got, [0u64; 4]);

        let src = gpu.alloc::<u16>(8).expect("alloc src");
        src.copy_from_host(&[1u16, 2, 3, 4, 5, 6, 7, 8]).expect("h2d src");
        assert_eq!(dev_hash_u16(src.as_ptr(), 8, out.as_mut_ptr(), 1), 0);
        gpu.sync();
        out.copy_to_host(&mut got).expect("d2h");
        assert_ne!(got[1], 0);
        assert_eq!(got[0], 0);
        assert_eq!(got[2], 0);

        let host = HostBuffer::new(64).expect("host buffer");
        assert_eq!(host.size(), 64);
        assert!(!host.as_ptr().is_null());
        assert_eq!(host.as_mut_ptr() as *const u8, host.as_ptr());
        let bytes: Vec<u8> = (1..=16).collect();
        unsafe { host.write(0, &bytes) };
        let dev = gpu.alloc::<u8>(16).expect("alloc dev");
        host.async_copy_to_device(dev.as_mut_ptr(), 0, 16).expect("async h2d");
        gpu.sync();
        let mut back = vec![0u8; 16];
        dev.copy_to_host(&mut back).expect("d2h");
        assert_eq!(back, bytes);
    }

    #[laiath_test_macros::laiath_test(
        wl="ALL", suite="Pre-Checkin,CI", tier="T1", status="active", needs_gpu="no",
        model="model-agnostic", feature="none", exe="none", api="none",
        judgment="deterministic-assert",
    )]
    #[test]
    fn cov_gpu_usm_env_parsers_and_slow_copy() {
        assert_eq!(prefetch_test::slow_copy(3), 768);
        // Sole caller of the `usm_device_only_match` OnceLock in this process.
        // SAFETY: tests run with --test-threads=1.
        let old_match = std::env::var_os("LAIATH_USM_DEVICE_ONLY_MATCH");
        unsafe { std::env::set_var("LAIATH_USM_DEVICE_ONLY_MATCH", "a.rs,,b.rs") };
        let pats = usm_device_only_match();
        unsafe {
            match old_match {
                Some(v) => std::env::set_var("LAIATH_USM_DEVICE_ONLY_MATCH", v),
                None => std::env::remove_var("LAIATH_USM_DEVICE_ONLY_MATCH"),
            }
        }
        assert_eq!(*pats, vec!["a.rs".to_string(), "b.rs".to_string()]);
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[laiath_test_macros::laiath_test(
        wl="ALL", suite="Pre-Checkin,CI", tier="T1", status="active", needs_gpu="no",
        model="model-agnostic", feature="none", exe="none", api="none",
        judgment="deterministic-assert",
    )]
    #[test]
    fn bound_view_fault_isolated() {
        let owning = ViewState::owning();
        let a = ViewState::view(0);
        let b = ViewState::view(1);
        take_sync_fault();
        a.record_rc(-1);
        assert!(a.has_fault());
        assert!(!b.has_fault(), "a second view must stay clean");
        assert!(!owning.has_fault() && !has_sync_fault(), "view fault must not reach SYNC_FAULT");
        a.record_rc(0);
        assert!(a.has_fault(), "a clean rc must not clear the latch");
        assert!(a.take_fault());
        assert!(!a.has_fault());
        owning.record_rc(-1);
        assert!(owning.has_fault() && has_sync_fault());
        assert!(!a.has_fault() && !b.has_fault());
        assert!(owning.take_fault() && !has_sync_fault());
        assert!(owning.shuts_down_on_drop());
        assert!(!a.shuts_down_on_drop());
        assert!(!ViewState::view(-1).shuts_down_on_drop());
        assert_eq!(a.kind(), ViewKind::Bound(0));
    }

    #[laiath_test_macros::laiath_test(
        wl="ALL", suite="Pre-Checkin,CI", tier="T1", status="active", needs_gpu="no",
        model="model-agnostic", feature="none", exe="none", api="none",
        judgment="deterministic-assert",
    )]
    #[test]
    fn detached_view_refuses_runtime_calls() {
        let d = ViewState::view(-1);
        assert_eq!(d.kind(), ViewKind::Detached);
        for call in ["sync", "sync_all", "reset", "alloc"] {
            match d.check_runtime(call) {
                Err(GpuError::DetachedView(c)) => assert_eq!(c, call),
                other => panic!("expected DetachedView({call}), got {other:?}"),
            }
        }
        assert!(!d.has_fault(), "a refused call must latch no fault");
        assert!(ViewState::view(0).check_runtime("sync").is_ok());
        assert!(ViewState::owning().check_runtime("alloc").is_ok());
    }
}

#[cfg(all(test, feature = "sycl"))]
mod sycl_view_tests {
    use super::*;

    #[laiath_test_macros::laiath_test(
        wl="ALL", suite="CI", tier="T2", status="active", needs_gpu="inference",
        model="model-agnostic", feature="multicard", exe="none", api="none",
        judgment="deterministic-assert",
    )]
    #[test]
    #[ignore]
    fn sycl_view_drop_and_detached() {
        // Phase 1: no init_device ran in this process.
        {
            let v = GpuDevice::bound_view(-1);
            assert!(v.try_sync().is_err());
            assert!(v.alloc::<u8>(64).is_err());
            assert!(!v.has_fault());
        }
        assert!(crate::exec_ctx::bound().is_null());
        // Phase 2: a dropped bound view must not shut the owning runtime down.
        let owner = GpuDevice::init_device(0).expect("init_device(0)");
        {
            let view = GpuDevice::bound_view(0);
            view.sync();
        }
        owner.sync();
        assert!(!owner.has_fault(), "owning sync after the view drop must be rc 0");
    }
}
