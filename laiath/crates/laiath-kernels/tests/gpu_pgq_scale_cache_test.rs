// Copyright (C) 2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0

//! Scale-transpose cache of the oneDNN dense prefill GEMMs
//! (`sycl/prefill_gemm_quant.cpp`): `laiath_pgq_clear_scale_cache` (called once
//! per layer on the SSD-MoE prefill path) must not leak device USM, must still
//! invalidate (same scales address, new contents -> new result), and the
//! recycled buffers must not be overwritten while an earlier GEMM still reads
//! them (no host sync between the GEMM, the clear and the next GEMM).
//!
//! Run:
//!   cargo test --release --offline -p laiath-kernels --features sycl \
//!     --test gpu_pgq_scale_cache_test -- --test-threads=1 --nocapture

#![cfg(feature = "sycl")]

use laiath_kernels::gpu::{
    device_free_memory_bytes, raw_free_tracked, raw_malloc_device_only, raw_memcpy_d2h,
    raw_memcpy_h2d, GpuDevice,
};
use laiath_kernels::onednn::{
    laiath_onednn_prefill_dense_q8_0, laiath_pgq_clear_scale_cache,
    laiath_pgq_scale_cache_live_buffers,
};

// Qwen3.6-35B GDN in_proj_qkv shape: 1 MiB transposed-scale buffer per weight.
const M: usize = 128;
const N: usize = 8192;
const K: usize = 2048;
const BPR: usize = K / 32;
const CYCLES: usize = 64;

fn lcg(s: &mut u64) -> u64 {
    *s = s.wrapping_mul(2862933555777941757).wrapping_add(3037000493);
    *s
}

fn scales(seed: u64) -> Vec<u16> {
    let mut s = seed;
    (0..N * BPR)
        .map(|_| {
            let d = 0.001f32 + (lcg(&mut s) as u32 as f32) / (u32::MAX as f32) * 0.009;
            half::f16::from_f32(d).to_bits()
        })
        .collect()
}

fn dev_upload<T>(v: &[T]) -> *mut u8 {
    let bytes = std::mem::size_of_val(v);
    let p = raw_malloc_device_only(bytes);
    assert!(!p.is_null());
    assert_eq!(raw_memcpy_h2d(p, v.as_ptr() as *const u8, bytes), 0);
    p
}

fn gemm(sc: *mut u8, w: *mut u8, x: *mut u8, y: *mut u8) {
    let rc = unsafe {
        laiath_onednn_prefill_dense_q8_0(
            sc as *const u16, w as *const i8, x as *const u16, y as *mut f32,
            M as i32, N as i32, K as i32, 0,
        )
    };
    assert_eq!(rc, 0, "laiath_onednn_prefill_dense_q8_0 rc={rc}");
}

fn read(y: *mut u8) -> Vec<u8> {
    let mut h = vec![0u8; M * N * 4];
    assert_eq!(raw_memcpy_d2h(h.as_mut_ptr(), y, h.len()), 0);
    h
}

#[laiath_test_macros::laiath_test(
    wl="ALL", suite="Nightly", tier="T2", status="active", needs_gpu="inference",
    model="model-agnostic", feature="M3-batching", exe="none", api="none",
    judgment="deterministic-assert",
)]
#[test]
fn pgq_scale_cache_clear_no_leak_no_stale_no_war() {
    let gpu = GpuDevice::init().expect("GPU init");
    let (sa, sb) = (scales(1), scales(2));
    let mut s = 3u64;
    let w: Vec<i8> = (0..N * K).map(|_| ((lcg(&mut s) >> 33) % 255) as i32 as i8).collect();
    let x: Vec<u16> = (0..M * K)
        .map(|_| half::bf16::from_f32((lcg(&mut s) >> 40) as f32 / (1u64 << 24) as f32 - 0.5).to_bits())
        .collect();
    let (s1, s2) = (dev_upload(&sa), dev_upload(&sb));
    let (dw, dx) = (dev_upload(&w), dev_upload(&x));
    let ybytes = M * N * 4;
    let (y1, y2) = (raw_malloc_device_only(ybytes), raw_malloc_device_only(ybytes));
    assert!(!y1.is_null() && !y2.is_null());

    // References, each from a cold cache.
    unsafe { laiath_pgq_clear_scale_cache() };
    gemm(s1, dw, dx, y1);
    gpu.sync();
    let ref_a = read(y1);
    unsafe { laiath_pgq_clear_scale_cache() };
    gemm(s2, dw, dx, y2);
    gpu.sync();
    let ref_b = read(y2);
    assert_ne!(ref_a, ref_b, "distinct scales must give distinct outputs");

    let live0 = unsafe { laiath_pgq_scale_cache_live_buffers() };
    let free0 = device_free_memory_bytes();
    for c in 0..CYCLES {
        // Pipelined like the per-layer prefill loop: no host sync between the
        // GEMM, the clear and the next GEMM (which recycles the first GEMM's
        // scale buffer for different scales).
        unsafe { laiath_pgq_clear_scale_cache() };
        gemm(s1, dw, dx, y1);
        unsafe { laiath_pgq_clear_scale_cache() };
        gemm(s2, dw, dx, y2);
        // Invalidation (PR #1003): same scales address, new contents.
        if c % 8 == 7 {
            gpu.sync();
            assert_eq!(raw_memcpy_h2d(s1, sb.as_ptr() as *const u8, sb.len() * 2), 0);
            unsafe { laiath_pgq_clear_scale_cache() };
            gemm(s1, dw, dx, y1);
            gpu.sync();
            assert!(read(y1) == ref_b, "cycle {c}: cleared cache served stale scales");
            assert_eq!(raw_memcpy_h2d(s1, sa.as_ptr() as *const u8, sa.len() * 2), 0);
            continue;
        }
        gpu.sync();
        assert!(read(y1) == ref_a, "cycle {c}: y1 not byte-exact (recycled buffer raced)");
        assert!(read(y2) == ref_b, "cycle {c}: y2 not byte-exact");
    }
    let live1 = unsafe { laiath_pgq_scale_cache_live_buffers() };
    let free1 = device_free_memory_bytes();
    eprintln!(
        "[pgq] live buffers {live0} -> {live1} over {CYCLES} cycles; device free {free0:?} -> {free1:?} \
         (drop {:?} MiB)",
        free0.zip(free1).map(|(a, b)| (a as i128 - b as i128) / (1 << 20))
    );
    assert!(live0 <= 2 && live1 == live0, "scale buffers grew: {live0} -> {live1}");
    if let (Some(a), Some(b)) = (free0, free1) {
        // The pre-fix leak is 1 MiB per GEMM after a clear (~136 MiB here).
        assert!((a as i128 - b as i128) < 16 << 20, "device free memory dropped {a} -> {b}");
    }

    for (p, n) in [(s1, sa.len() * 2), (s2, sb.len() * 2), (dw, w.len()), (dx, x.len() * 2), (y1, ybytes), (y2, ybytes)] {
        raw_free_tracked(p, n);
    }
    drop(gpu); // laiath_gpu_shutdown frees the cached + pooled buffers
    let live2 = unsafe { laiath_pgq_scale_cache_live_buffers() };
    assert_eq!(live2, 0, "shutdown left {live2} scale buffers allocated");
    eprintln!("pgq_scale_cache_clear_no_leak_no_stale_no_war GPU_RAN=1");
}

#[cfg(test)]
mod __laiath_dump {
    laiath_test_meta::dump_meta_test!();
}
