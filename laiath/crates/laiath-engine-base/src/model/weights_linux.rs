// Copyright (C) 2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0

//! Linux-specific weight-loading helpers.
//!
//! Mirrors `weights_windows.rs`'s surface: `weights.rs` calls into this
//! module via `mod platform` so the common code has no inline `cfg` branches.

/// Write `src` into a GPU arena.
///
/// On Linux/UMA (iGPU) the arena is malloc_shared (CPU+GPU accessible in the
/// same physical LPDDR pool): a direct CPU write is a single DRAM pass and
/// never touches the GPU command queue, so `shared == true` takes that fast
/// path unchanged from pre-ADR-B70 behavior. On dGPU (ADR-B70 A2) the arena
/// defaults to device-only USM, which is NOT CPU-dereferenceable — `shared ==
/// false` must instead go through a GPU-queue H2D memcpy (same primitive
/// Windows always uses).
///
/// SAFETY: if `shared`, `dst` must point into a malloc_shared arena
///         (CPU-writable) with at least `src.len()` bytes available and must
///         not overlap with `src`; otherwise `dst` must be a valid
///         malloc_device pointer with at least `src.len()` bytes available.
pub unsafe fn upload_raw(dst: *mut u8, src: &[u8], shared: bool) {
    if shared {
        unsafe { std::ptr::copy_nonoverlapping(src.as_ptr(), dst, src.len()) };
    } else {
        #[cfg(feature = "sycl")]
        unsafe {
            laiath_kernels::gpu::laiath_gpu_memcpy_h2d_raw(dst, src.as_ptr(), src.len() as i64)
        };
        #[cfg(not(feature = "sycl"))]
        let _ = (dst, src);
    }
}

/// Release mmap page cache for a tensor's byte range after upload.
///
/// Advising MADV_DONTNEED lets the kernel reclaim those pages immediately.
/// Without this, the mmap page cache and the malloc_shared arena would both
/// be resident simultaneously, overflowing a 32 GB UMA system when loading a
/// ~21 GB model (mmap pages page-in lazily, malloc_shared is pre-committed).
///
/// MADV_DONTNEED lives in memmap2's `UncheckedAdvice` (not `Advice`), reached
/// via `unchecked_advise_range`, because on a *writable* or anonymous mapping
/// it discards page contents outright.
pub fn madvise_range(mmap: &memmap2::Mmap, start: usize, len: usize) {
    // SAFETY: `mmap` is a read-only, file-backed shared mapping, so
    //         MADV_DONTNEED only drops clean page-cache pages -- any later
    //         read of the range transparently repopulates it from the file.
    //         No borrow into the range is live across this call. memmap2
    //         rounds `start` down to a page boundary itself (extending `len`
    //         to match), so an unaligned tensor offset cannot make this a
    //         silent EINVAL no-op; at worst it also drops the clean tail page
    //         of the preceding tensor.
    let _ = unsafe {
        mmap.unchecked_advise_range(memmap2::UncheckedAdvice::DontNeed, start, len)
    };
}

/// Advise MADV_WILLNEED on `[ptr, ptr + len)`: the start is rounded down and the end up to the page size,
/// so the kernel faults the pages in concurrently. Never changes page contents. `len == 0` is `Ok`.
/// `madvise` is declared directly (libc is already linked by std; engine-base has no `libc` dependency).
pub fn advise_willneed_range(ptr: *const u8, len: usize) -> std::io::Result<()> {
    unsafe extern "C" {
        fn madvise(addr: *mut std::ffi::c_void, len: usize, advice: i32) -> i32;
    }
    const MADV_WILLNEED: i32 = 3;
    if len == 0 {
        return Ok(());
    }
    const PAGE: usize = 4096; // x86_64 base page is 4 KiB; on a larger base page madvise returns EINVAL for a misaligned start, which the caller counts in advise_fail
    let start = (ptr as usize) & !(PAGE - 1);
    let end = ((ptr as usize).saturating_add(len).saturating_add(PAGE - 1)) & !(PAGE - 1);
    // SAFETY: WILLNEED is advisory and read-only: it neither unmaps nor modifies the range; an unmapped
    // range returns ENOMEM, reported to the caller.
    let rc = unsafe { madvise(start as *mut std::ffi::c_void, end - start, MADV_WILLNEED) };
    if rc == 0 { Ok(()) } else { Err(std::io::Error::last_os_error()) }
}

/// q4m_dec G: MADV_POPULATE_READ on `[ptr, ptr + len)` (page-aligned outward): map every page of a read-only file
/// mapping now (read from the page cache or the file), so later reads take no page faults. Blocking.
pub fn populate_read_range(ptr: *const u8, len: usize) -> std::io::Result<()> {
    unsafe extern "C" {
        fn madvise(addr: *mut std::ffi::c_void, len: usize, advice: i32) -> i32;
    }
    const MADV_POPULATE_READ: i32 = 22;
    if len == 0 {
        return Ok(());
    }
    const PAGE: usize = 4096;
    let start = (ptr as usize) & !(PAGE - 1);
    let end = ((ptr as usize).saturating_add(len).saturating_add(PAGE - 1)) & !(PAGE - 1);
    // SAFETY: POPULATE_READ only faults pages in (read access); it does not modify the mapping's contents.
    let rc = unsafe { madvise(start as *mut std::ffi::c_void, end - start, MADV_POPULATE_READ) };
    if rc == 0 { Ok(()) } else { Err(std::io::Error::last_os_error()) }
}

/// Advise MADV_RANDOM on `[start, start + len)` of `mmap` (read-ahead off for sparse row gathers, e.g. the
/// qwen4exp PLE table). Safe API: `Advice::Random` never discards pages. Errors (including a range past
/// the end of the mapping) are returned to the caller.
pub fn advise_random_range(mmap: &memmap2::Mmap, start: usize, len: usize) -> std::io::Result<()> {
    // memmap2 does not bounds-check the range; madvise on a neighbouring mapping would silently succeed.
    if start.checked_add(len).map_or(true, |e| e > mmap.len()) {
        return Err(std::io::Error::new(std::io::ErrorKind::InvalidInput, "advise range outside the mapping"));
    }
    mmap.advise_range(memmap2::Advice::Random, start, len)
}
