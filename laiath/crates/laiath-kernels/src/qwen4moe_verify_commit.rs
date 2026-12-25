// Copyright (C) 2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0

// FFI binding for the qwen4moe MTP verify state-commit multi-array copy (sycl/esimd_qwen4moe_verify_commit.cpp;
// task 12-05-qwen4-35b-a3b-s2-perf, round 4, fagdn track). Returns 0, -4 bad args (nothing launched),
// -1/-2/-3 SYCL / std / foreign exception.

#[cfg(feature = "sycl")]
mod raw {
    unsafe extern "C" {
        pub fn laiath_qwen4moe_multi_copy_f32(src: *const *const f32, dst: *const *mut f32, n: *const i32, cnt: i32) -> i32;
        pub fn laiath_qwen4moe_multi_copy_tab_f32(src: *const *const f32, dst: *const *mut f32, n: *const i32, cnt: i32) -> i32;
    }
}

/// Most arrays one [`laiath_qwen4moe_multi_copy_f32`] launch takes.
pub const MULTI_COPY_MAX: usize = 40;

/// `dst[i][0..n[i]] = src[i][0..n[i]]` for every i (f32, device pointers) in ONE launch on the in-order queue.
/// Requires 1 <= len <= [`MULTI_COPY_MAX`], equal slice lengths, 16 B aligned pointers, n > 0, and no dst range
/// overlapping any other src / dst range; otherwise -4 without launching. The pointer tables are host memory.
///
/// # Safety
/// Every pointer addresses `n[i]` f32 on the device.
#[cfg(feature = "sycl")]
pub unsafe fn laiath_qwen4moe_multi_copy_f32(src: &[*const f32], dst: &[*mut f32], n: &[i32]) -> i32 {
    if src.len() != dst.len() || src.len() != n.len() {
        return -4;
    }
    let cnt = src.len() as i32;
    let call = || unsafe { raw::laiath_qwen4moe_multi_copy_f32(src.as_ptr(), dst.as_ptr(), n.as_ptr(), cnt) };
    if !crate::trace::enabled() {
        return call();
    }
    let t0 = crate::trace::now_ns();
    let rc = call();
    crate::trace::sync_if_enabled();
    let dur = crate::trace::now_ns() - t0;
    let bytes: i64 = n.iter().map(|&v| v as i64 * 4).sum();
    crate::trace::record("laiath_qwen4moe_multi_copy_f32", "f32", "f32", &format!("cnt={cnt} bytes={bytes}"), t0, dur);
    rc
}

/// Most arrays one [`laiath_qwen4moe_multi_copy_tab_f32`] launch takes (KB6: M = 16 sessions x 31 copies = 496 fit).
pub const MULTI_COPY_TAB_MAX: usize = 1024;

/// KB6: the [`laiath_qwen4moe_multi_copy_f32`] copy (`dst[i][0..n[i]] = src[i][0..n[i]]`, same body, bitwise copy) with
/// the `cnt`-entry tables `src` / `dst` / `n` in device-visible memory read by the kernel (pinned host `HostBuffer` or
/// shared USM; the host also reads them for the checks), `1 <= cnt <=` [`MULTI_COPY_TAB_MAX`], in ONE launch (one
/// device submission, `crate::submit_count`). -4 without launching on a null table, a null or not 16 B aligned pointer,
/// `n[i] <= 0`, or any dst range overlapping any other src / dst range (O(cnt log cnt) check).
///
/// # Safety
/// The tables hold `cnt` entries and stay unchanged until the launch has run; every pointer addresses `n[i]` f32 on
/// the device.
#[cfg(feature = "sycl")]
pub unsafe fn laiath_qwen4moe_multi_copy_tab_f32(src: *const *const f32, dst: *const *mut f32, n: *const i32, cnt: i32) -> i32 {
    let call = || unsafe { raw::laiath_qwen4moe_multi_copy_tab_f32(src, dst, n, cnt) };
    if !crate::trace::enabled() {
        return call();
    }
    let t0 = crate::trace::now_ns();
    let rc = call();
    crate::trace::sync_if_enabled();
    let dur = crate::trace::now_ns() - t0;
    crate::trace::record("laiath_qwen4moe_multi_copy_tab_f32", "f32", "f32", &format!("cnt={cnt}"), t0, dur);
    rc
}
