// Copyright (C) 2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0

//! Windows-specific weight-loading helpers.
//!
//! Mirrors `weights_linux.rs`'s surface: `weights.rs` calls into this module
//! via `mod platform` so the common code has no inline `cfg` branches.

/// Upload `src` to a GPU arena via the GPU command queue (synchronous H2D).
///
/// On Windows, arenas are malloc_device_only (GPU-only, not CPU-writable), so
/// all writes must go through laiath_gpu_memcpy_h2d. The bounce-buffer logic
/// inside that function handles unpinned src pointers (e.g., mmap pages)
/// without triggering the SYCL runtime's internal staging-buffer allocation.
///
/// SAFETY: `dst` must be a valid malloc_device_only pointer. `src` must remain
///         valid for the duration of the synchronous GPU memcpy.
///
/// `shared` is unused here: on Windows arenas are always device-only, so this
/// always takes the GPU-queue path. Present only so `weights.rs` can call
/// this and `weights_linux.rs`'s `upload_raw` with the same signature.
#[cfg_attr(not(feature = "sycl"), allow(dead_code))]
pub unsafe fn upload_raw(dst: *mut u8, src: &[u8], _shared: bool) {
    #[cfg(feature = "sycl")]
    unsafe {
        laiath_kernels::gpu::laiath_gpu_memcpy_h2d_raw(dst, src.as_ptr(), src.len() as i64)
    };

    #[cfg(not(feature = "sycl"))]
    let _ = (dst, src);
}

/// No-op on Windows.
///
/// WDDM separates the GFX budget (GPU allocations) from the system budget
/// (process virtual memory and mmap page cache) into two independent logical
/// pools. The Windows memory manager evicts mmap pages from the system budget
/// when needed without affecting the GFX side — no explicit page release is
/// necessary.
pub fn madvise_range(_mmap: &memmap2::Mmap, _start: usize, _len: usize) {}

/// No-op on Windows (no `madvise`).
pub fn advise_willneed_range(_ptr: *const u8, _len: usize) -> std::io::Result<()> {
    Ok(())
}

/// No-op on Windows (q4m_dec G populate knob).
pub fn populate_read_range(_ptr: *const u8, _len: usize) -> std::io::Result<()> {
    Ok(())
}

/// No-op on Windows (no `madvise`; the system budget manages mmap pages).
pub fn advise_random_range(_mmap: &memmap2::Mmap, _start: usize, _len: usize) -> std::io::Result<()> {
    Ok(())
}
