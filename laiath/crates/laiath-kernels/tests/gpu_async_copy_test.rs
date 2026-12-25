// Copyright (C) 2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0

//! Correctness harness for the ordered async copy primitives
//! (`laiath_gpu_memcpy_d2d_async` / `laiath_gpu_memcpy_h2d_async`).
//!
//! Context: those two entry points used to be a bare `queue.memcpy()` whose
//! event was discarded, relying on the `in_order` queue property to order the
//! next kernel after the copy. That does not hold on this stack (proven on
//! Linux/B70: the DFlash2 layer-0 RMSNorm read a `hidden_f32` the copy had not
//! landed in). They now enqueue a `parallel_for` COPY KERNEL instead — see the
//! block comment above them in `sycl/gpu_runtime.cpp`.
//!
//! Replacing a `memcpy` with a copy kernel is only safe if the kernel is
//! byte-exact for every alignment/length the ~30 call sites can produce, and
//! writes nothing outside the destination range. That is what this file
//! asserts: it sweeps the three internal vector widths (16 B / 4 B / 1 B) plus
//! the head/tail sub-word cases, and checks a sentinel guard band on both sides
//! of every destination.
//!
//! The ordered copy-kernel path is gated to **Linux + discrete GPU** (the only
//! platform where the defect is causally proven; it costs measurable
//! throughput, so Windows / iGPU keep the original raw `memcpy`). On any other
//! platform these tests therefore exercise the RAW path by default and only
//! assert that it is still byte-exact. To cover the copy kernel itself off
//! Linux-dGPU, force it with `LAIATH_ASYNC_COPY_ORDERED=1`.
//!
//! Run: cargo test -p laiath-kernels --features sycl --release \
//!        --test gpu_async_copy_test -- --nocapture --test-threads=1
//!   and again with LAIATH_ASYNC_COPY_ORDERED=1 to cover the ordered path.

#![cfg(feature = "sycl")]

use laiath_kernels::gpu::{self, GpuDevice};

const GUARD: u8 = 0xAA;

fn pattern(n: usize) -> Vec<u8> {
    (0..n).map(|i| (i.wrapping_mul(37).wrapping_add(11) & 0xFF) as u8).collect()
}

/// (src_off, dst_off, len) — chosen to hit every path in `enqueue_ordered_d2d`:
///   * all three of (dst|src|len) 16 B-aligned -> uint4 kernel
///   * 4 B-aligned but not 16 -> uint32 kernel
///   * any odd byte -> uint8 kernel
/// plus len==0 (must be a no-op, not a zero-range kernel launch) and len==1.
const CASES: &[(usize, usize, usize)] = &[
    (0, 0, 0),          // empty
    (0, 0, 1),          // single byte
    (0, 0, 15),         // sub-16 byte path
    (0, 0, 16),         // exactly one uint4
    (0, 0, 4096),       // uint4 path, many items
    (16, 32, 2048),     // uint4 path, both offsets aligned
    (4, 8, 1024),       // uint32 path (offsets 4/8, len 16-mult -> mix has bit 2)
    (4, 4, 1020),       // uint32 path, len not 16-mult
    (1, 3, 1023),       // uint8 path, both ends unaligned
    (7, 13, 99),        // uint8 path, prime-ish length
    (0, 1, 65536),      // uint8 path at size (worst case width, large)
    (32, 64, 100_003),  // large, unaligned length -> uint8 path
];

const BUF: usize = 128 * 1024;

#[test]
fn async_d2d_copy_is_byte_exact_and_in_bounds() {
    let gpu = match GpuDevice::init() {
        Ok(g) => g,
        Err(e) => {
            eprintln!("[async_copy] GPU init failed: {e:?} — skipping");
            return;
        }
    };
    eprintln!("[async_copy] device: {}", gpu.device_name());

    let src_host = pattern(BUF);
    let d_src = gpu.alloc::<u8>(BUF).expect("alloc src");
    d_src.copy_from_host(&src_host).expect("upload src");
    let d_dst = gpu.alloc::<u8>(BUF).expect("alloc dst");

    let mut readback = vec![0u8; BUF];
    for &(src_off, dst_off, len) in CASES {
        assert!(src_off + len <= BUF && dst_off + len <= BUF);
        // Repaint the whole destination with the guard sentinel before each
        // case so any stray write outside [dst_off, dst_off+len) is visible.
        d_dst.copy_from_host(&vec![GUARD; BUF]).expect("paint guard");

        let rc = unsafe {
            gpu::laiath_gpu_memcpy_d2d_async(
                d_dst.as_mut_ptr().add(dst_off),
                d_src.as_ptr().add(src_off),
                len as i64,
            )
        };
        assert_eq!(rc, 0, "d2d_async rc for {src_off}/{dst_off}/{len}");
        gpu.sync();

        d_dst.copy_to_host(&mut readback).expect("readback");
        let mut expected = vec![GUARD; BUF];
        expected[dst_off..dst_off + len].copy_from_slice(&src_host[src_off..src_off + len]);
        assert!(
            readback == expected,
            "d2d_async mismatch at src_off={src_off} dst_off={dst_off} len={len}: \
             first differing byte = {:?}",
            readback.iter().zip(expected.iter()).position(|(a, b)| a != b),
        );
    }
    eprintln!("[async_copy] d2d: {} cases byte-exact, guard band intact", CASES.len());
}

#[test]
fn async_h2d_copy_is_byte_exact_and_in_bounds() {
    let gpu = match GpuDevice::init() {
        Ok(g) => g,
        Err(e) => {
            eprintln!("[async_copy] GPU init failed: {e:?} — skipping");
            return;
        }
    };

    // Plain (non-USM) host memory: exercises the DMA + ordering-anchor branch
    // of `laiath_gpu_memcpy_h2d_async`, not the copy-kernel branch.
    let src_host = pattern(BUF);
    let d_dst = gpu.alloc::<u8>(BUF).expect("alloc dst");
    let mut readback = vec![0u8; BUF];

    for &(src_off, dst_off, len) in CASES {
        d_dst.copy_from_host(&vec![GUARD; BUF]).expect("paint guard");
        let rc = unsafe {
            gpu::laiath_gpu_memcpy_h2d_async(
                d_dst.as_mut_ptr().add(dst_off),
                src_host.as_ptr().add(src_off),
                len as i64,
            )
        };
        assert_eq!(rc, 0, "h2d_async rc for {src_off}/{dst_off}/{len}");
        gpu.sync();

        d_dst.copy_to_host(&mut readback).expect("readback");
        let mut expected = vec![GUARD; BUF];
        expected[dst_off..dst_off + len].copy_from_slice(&src_host[src_off..src_off + len]);
        assert!(
            readback == expected,
            "h2d_async mismatch at src_off={src_off} dst_off={dst_off} len={len}: \
             first differing byte = {:?}",
            readback.iter().zip(expected.iter()).position(|(a, b)| a != b),
        );
    }

    // Device->device through the h2d entry point — several callers (e.g.
    // gdn_state_pool's per-layer state fork) do exactly this, and it is the
    // branch that takes the ordered copy kernel.
    let d_src = gpu.alloc::<u8>(BUF).expect("alloc src");
    d_src.copy_from_host(&src_host).expect("upload src");
    for &(src_off, dst_off, len) in CASES {
        d_dst.copy_from_host(&vec![GUARD; BUF]).expect("paint guard");
        let rc = unsafe {
            gpu::laiath_gpu_memcpy_h2d_async(
                d_dst.as_mut_ptr().add(dst_off),
                d_src.as_ptr().add(src_off),
                len as i64,
            )
        };
        assert_eq!(rc, 0, "h2d_async(d2d) rc for {src_off}/{dst_off}/{len}");
        gpu.sync();

        d_dst.copy_to_host(&mut readback).expect("readback");
        let mut expected = vec![GUARD; BUF];
        expected[dst_off..dst_off + len].copy_from_slice(&src_host[src_off..src_off + len]);
        assert!(
            readback == expected,
            "h2d_async(d2d) mismatch at src_off={src_off} dst_off={dst_off} len={len}",
        );
    }
    eprintln!("[async_copy] h2d: {} host-src + {} device-src cases byte-exact",
              CASES.len(), CASES.len());
}

/// WP-R4-A1 U3: in_order ordering on the product queue (created WITHOUT enable_profiling by
/// default). `laiath_gpu_memcpy_d2d_async` then an immediately-submitted reading kernel
/// (`laiath_add(mid, zeros)`) with NO host sync in between: the kernel must see the copy's data,
/// every iteration, byte-compared. Run: `-- queue_order --test-threads=1`.
#[test]
fn queue_order_copy_then_kernel_read() {
    let gpu = match GpuDevice::init() {
        Ok(g) => g,
        Err(e) => {
            eprintln!("[queue_order] GPU init failed: {e:?} - skipping");
            return;
        }
    };
    const N: usize = 16 * 1024;
    const ITERS: usize = 1000;
    let d_src = gpu.alloc::<f32>(N).expect("alloc src");
    let d_mid = gpu.alloc::<f32>(N).expect("alloc mid");
    let d_out = gpu.alloc::<f32>(N).expect("alloc out");
    let d_zero = gpu.alloc::<f32>(N).expect("alloc zero");
    d_zero.copy_from_host(&vec![0.0f32; N]).expect("zero");
    let mut readback = vec![0.0f32; N];
    for it in 0..ITERS {
        // Positive finite values distinct per iteration (x + 0.0 == x bit-exact).
        let host: Vec<f32> = (0..N).map(|i| 1.0 + ((i * 31 + it * 7919) % 100_003) as f32 * 0.25).collect();
        d_src.copy_from_host(&host).expect("upload");
        d_mid.copy_from_host(&vec![-1.0f32; N]).expect("poison mid");
        d_out.copy_from_host(&vec![-1.0f32; N]).expect("poison out");
        let rc = unsafe {
            gpu::laiath_gpu_memcpy_d2d_async(d_mid.as_mut_ptr() as *mut u8, d_src.as_ptr() as *const u8, (N * 4) as i64)
        };
        assert_eq!(rc, 0, "d2d_async rc iter {it}");
        let rc = unsafe {
            laiath_kernels::elementwise::laiath_add(d_mid.as_ptr(), d_zero.as_ptr(), d_out.as_mut_ptr(), N as i32)
        };
        assert_eq!(rc, 0, "laiath_add rc iter {it}");
        gpu.sync();
        d_out.copy_to_host(&mut readback).expect("readback");
        let same = readback.iter().zip(host.iter()).all(|(a, b)| a.to_bits() == b.to_bits());
        assert!(
            same,
            "queue_order: kernel read stale data after async copy at iter {it}: first diff idx {:?}",
            readback.iter().zip(host.iter()).position(|(a, b)| a.to_bits() != b.to_bits()),
        );
    }
    eprintln!("[queue_order] {ITERS} iterations byte-exact (copy then kernel read, no host sync)");
}

/// Task 12-11 F3 (external-event anchor): H2D / D2D async copies issued AFTER a kernel and read by the NEXT
/// kernel on the same queue, with no sync in between, for many iterations. Per iteration i:
///   K1  src += 1                      (kernel writes the copy source; the copy must run after it)
///   d2d dst <- src in 4 copies        (one lazily anchored batch)
///   h2d hdev <- host[i] (= i + 1)     (same batch)
///   K2  out += dst; out2 += hdev      (must see the whole batch; the next K1 must not overtake the copy)
/// Every element of out / out2 must end at N(N+1)/2 exactly (small integers, exact in f32). A copy that is
/// not ordered before K2, or a K1 that overtakes the copy, leaves a smaller value. Run under the default
/// (external event), LAIATH_ASYNC_COPY_ORDERED=3 (empty-kernel anchor) and =2 (per-copy anchor).
#[laiath_test_macros::laiath_test(
    wl="ALL", suite="CI,Nightly", tier="T2", status="active", needs_gpu="inference",
    model="model-agnostic", feature="M5-spec-decode", exe="none", api="none",
    judgment="deterministic-assert",
)]
#[test]
fn async_copies_ordered_between_kernels() {
    use laiath_kernels::elementwise::laiath_esimd_add;
    let gpu = match GpuDevice::init() {
        Ok(g) => g,
        Err(e) => {
            eprintln!("[async_copy] GPU init failed: {e:?} - skipping");
            return;
        }
    };
    const N: usize = 3000;
    const L: usize = 64 * 1024; // d2d floats (256 KB)
    const LH: usize = 1024; // h2d floats per iteration
    let z = vec![0f32; L];
    let (d_src, d_dst, d_out, d_one) = (gpu.alloc::<f32>(L).unwrap(), gpu.alloc::<f32>(L).unwrap(), gpu.alloc::<f32>(L).unwrap(), gpu.alloc::<f32>(L).unwrap());
    let (d_h, d_out2) = (gpu.alloc::<f32>(LH).unwrap(), gpu.alloc::<f32>(LH).unwrap());
    for b in [&d_src, &d_dst, &d_out] {
        b.copy_from_host(&z).unwrap();
    }
    d_one.copy_from_host(&vec![1f32; L]).unwrap();
    d_out2.copy_from_host(&vec![0f32; LH]).unwrap();
    let host: Vec<f32> = (0..N).flat_map(|i| std::iter::repeat((i + 1) as f32).take(LH)).collect();
    gpu.sync();
    let q4 = (L / 4 * 4) as i64;
    for i in 0..N {
        unsafe {
            assert_eq!(laiath_esimd_add(d_src.as_ptr(), d_one.as_ptr(), d_src.as_mut_ptr(), L as i32), 0);
            for c in 0..4 {
                let off = c * (L / 4);
                assert_eq!(gpu::laiath_gpu_memcpy_d2d_async(d_dst.as_mut_ptr().add(off) as *mut u8, d_src.as_ptr().add(off) as *const u8, q4), 0);
            }
            assert_eq!(gpu::laiath_gpu_memcpy_h2d_async(d_h.as_mut_ptr() as *mut u8, host.as_ptr().add(i * LH) as *const u8, (LH * 4) as i64), 0);
            assert_eq!(laiath_esimd_add(d_out.as_ptr(), d_dst.as_ptr(), d_out.as_mut_ptr(), L as i32), 0);
            assert_eq!(laiath_esimd_add(d_out2.as_ptr(), d_h.as_ptr(), d_out2.as_mut_ptr(), LH as i32), 0);
        }
    }
    gpu.sync();
    let want = (N * (N + 1) / 2) as f32;
    let mut out = vec![0f32; L];
    d_out.copy_to_host(&mut out).unwrap();
    let mut out2 = vec![0f32; LH];
    d_out2.copy_to_host(&mut out2).unwrap();
    let bad = out.iter().filter(|&&v| v != want).count();
    let bad2 = out2.iter().filter(|&&v| v != want).count();
    let mode = std::env::var("LAIATH_ASYNC_COPY_ORDERED").unwrap_or_else(|_| "default".into());
    println!("ORDER async_copies_ordered_between_kernels mode={mode} iters={N} d2d_bad={bad}/{L} h2d_bad={bad2}/{LH} want={want} min_d2d={:?}",
             out.iter().cloned().fold(f32::INFINITY, f32::min));
    assert_eq!((bad, bad2), (0, 0), "copy/kernel ordering hazard (mode {mode})");
}

#[cfg(test)]
mod __laiath_dump {
    laiath_test_meta::dump_meta_test!();
}
