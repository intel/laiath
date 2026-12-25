// Copyright (C) 2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0

//! Host process resident set size (RSS) reader for the `/v1/metrics`
//! surface (PR-6 of unified-memory-tracking).
//!
//! Reports the current process working-set / RSS in bytes. Used by
//! `handlers::metrics::prometheus_metrics` to emit
//! `laiath_host_rss_bytes` + `laiath_peak_host_rss_bytes` gauges.
//!
//! ## Why a copy of `engine_mem_sampler::read_host_rss_bytes`?
//!
//! `laiath-api` does not depend on `laiath-engine` (only on
//! `laiath-engine-abi`); per `docs/architecture/authoritative-architecture.md` §3.8 (two-binary boundary), the api
//! exe cannot import engine internals across the cdylib FFI boundary
//! without a new ABI verb. The arch-conflict matrix Row 6 chose this
//! copy over an ABI surface change to keep the blast radius minimal.
//!
//! The implementation is platform-conditional FFI:
//!   * Windows: `GetProcessMemoryInfo` (psapi.dll), reads
//!     `working_set_size` (current, not peak — the peak field is
//!     process-lifetime and doesn't reset per-scrape).
//!   * Linux: `/proc/self/statm` field 2 (resident pages) × `sysconf(_SC_PAGESIZE)`.
//!   * Other: `None` (gauge omitted from the scrape output).

/// Read the current process working-set / RSS in bytes. Returns `None`
/// when the OS query fails or the platform isn't supported.
#[cfg(target_os = "windows")]
pub fn read_host_rss_bytes() -> Option<u64> {
    // FFI shim — we don't pull in `windows-sys` because it is not yet a
    // direct workspace dep (only transitive, and adding it would expand
    // every downstream crate's compile graph). The function we need is
    // tiny: `GetProcessMemoryInfo(GetCurrentProcess(), &mut counters,
    // sizeof(counters))`.
    use std::mem::MaybeUninit;

    #[repr(C)]
    #[derive(Clone, Copy)]
    struct ProcessMemoryCounters {
        cb: u32,
        page_fault_count: u32,
        peak_working_set_size: usize,
        working_set_size: usize,
        quota_peak_paged_pool_usage: usize,
        quota_paged_pool_usage: usize,
        quota_peak_non_paged_pool_usage: usize,
        quota_non_paged_pool_usage: usize,
        pagefile_usage: usize,
        peak_pagefile_usage: usize,
    }

    #[link(name = "psapi")]
    unsafe extern "system" {
        fn GetProcessMemoryInfo(
            handle: *mut std::ffi::c_void,
            counters: *mut ProcessMemoryCounters,
            cb: u32,
        ) -> i32;
    }

    #[link(name = "kernel32")]
    unsafe extern "system" {
        fn GetCurrentProcess() -> *mut std::ffi::c_void;
    }

    unsafe {
        let mut counters = MaybeUninit::<ProcessMemoryCounters>::zeroed();
        let cb = std::mem::size_of::<ProcessMemoryCounters>() as u32;
        let ok = GetProcessMemoryInfo(GetCurrentProcess(), counters.as_mut_ptr(), cb);
        if ok == 0 {
            return None;
        }
        // Use the *current* working_set_size, not peak_working_set_size:
        // the latter is process-lifetime and never resets per-scrape.
        Some(counters.assume_init().working_set_size as u64)
    }
}

#[cfg(target_os = "linux")]
pub fn read_host_rss_bytes() -> Option<u64> {
    // `/proc/self/statm` field 2 = resident pages. Multiply by
    // sysconf(_SC_PAGESIZE) (typically 4096). Stays kernel-free —
    // no extra deps.
    let s = std::fs::read_to_string("/proc/self/statm").ok()?;
    let mut iter = s.split_whitespace();
    let _size = iter.next()?;
    let resident: u64 = iter.next()?.parse().ok()?;
    // SAFETY: sysconf is a C standard library call with no preconditions.
    let page = unsafe { libc_sysconf_pagesize() };
    Some(resident.saturating_mul(page))
}

#[cfg(target_os = "linux")]
fn libc_sysconf_pagesize() -> u64 {
    // Bypass libc dep with a tiny extern. `_SC_PAGESIZE = 30` on glibc.
    unsafe extern "C" {
        fn sysconf(name: i32) -> isize;
    }
    const SC_PAGESIZE: i32 = 30;
    let r = unsafe { sysconf(SC_PAGESIZE) };
    if r > 0 { r as u64 } else { 4096 }
}

#[cfg(not(any(target_os = "windows", target_os = "linux")))]
pub fn read_host_rss_bytes() -> Option<u64> {
    None
}

#[cfg(test)]
mod tests {
    use super::*;

    /// On Windows and Linux, a running test process must have a
    /// non-zero RSS — the OS-supported platforms therefore must
    /// return `Some(rss > 0)`. On other platforms `None` is expected.
    #[test]
    fn read_host_rss_returns_nonzero_on_supported_platforms() {
        let rss = read_host_rss_bytes();
        #[cfg(any(target_os = "windows", target_os = "linux"))]
        {
            let bytes = rss.expect("RSS read must succeed on Windows/Linux");
            assert!(bytes > 0, "test process must have non-zero RSS, got {bytes}");
            // Sanity bound: a normal test process should be well under
            // 64 GiB. If we see something bigger the reader is wrong.
            assert!(bytes < 64 * 1024 * 1024 * 1024,
                "RSS {bytes} is implausibly large — reader is likely returning bogus units");
        }
        #[cfg(not(any(target_os = "windows", target_os = "linux")))]
        {
            assert!(rss.is_none(), "unsupported platforms must return None");
        }
    }
}
