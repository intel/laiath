// Copyright (C) 2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0

//! WP-F2 A4 (RT-93): single router-kernel back-compat hashes.
//!
//! WP-F2 moved the work-item bodies of `laiath_matvec_f32w_bf16in`, `laiath_matvec_f32_batched`
//! and `laiath_top_k_softmax_batched` into shared helpers (also used by the `*_dual` kernels).
//! These kernels serve many production callers (Qwen router decode/prefill, Gemma4 router, GDN
//! prefill alpha/beta, MTP batched top-k), so their outputs must stay byte-identical.
//!
//! This file calls ONLY the single FFIs, so it compiles at the pre-WP-F2 base. It prints one
//! `ROUTER_SINGLE_HASH ...` line (FNV-1a of the output bytes) per shape on fixed-seed inputs.
//! With `ROUTER_HASH_EXPECT=<base log>` it asserts the printed line set equals the base log's.

#![cfg(feature = "sycl")]

use laiath_kernels::elementwise_q4_0 as ew;
use laiath_kernels::gpu::{DeviceBuffer, GpuDevice};

const K: usize = 8;

fn xorshift(state: &mut u64) -> u64 {
    *state ^= *state << 13;
    *state ^= *state >> 7;
    *state ^= *state << 17;
    *state
}

fn gen_f32(len: usize, seed: u64, scale: f32) -> Vec<f32> {
    let mut s = seed.wrapping_add(0x9E37_79B9_7F4A_7C15);
    (0..len)
        .map(|_| ((xorshift(&mut s) % 2_000_000) as f32 / 1_000_000.0 - 1.0) * scale)
        .collect()
}

fn f32_to_bf16_bits(v: f32) -> u16 {
    let b = v.to_bits();
    ((b + (((b >> 16) & 1) + 0x7FFF)) >> 16) as u16
}

fn fnv1a<T: Copy>(v: &[T]) -> u64 {
    let bytes = unsafe { std::slice::from_raw_parts(v.as_ptr() as *const u8, std::mem::size_of_val(v)) };
    let mut h: u64 = 0xcbf2_9ce4_8422_2325;
    for &b in bytes {
        h ^= b as u64;
        h = h.wrapping_mul(0x0000_0100_0000_01b3);
    }
    h
}

fn d2h<T: Copy + Default>(b: &DeviceBuffer<T>, n: usize) -> Vec<T> {
    let mut v = vec![T::default(); n];
    b.copy_to_host(&mut v).expect("d2h");
    v
}

fn upload<T: Copy>(gpu: &GpuDevice, v: &[T]) -> DeviceBuffer<T> {
    let b = gpu.alloc::<T>(v.len()).expect("alloc");
    b.copy_from_host(v).expect("h2d");
    b
}

fn topk_supported(n: usize) -> bool {
    matches!(n, 144 | 192 | 256)
}

/// Single top-k on device logits `[m, n]`; returns the hash line suffix.
fn topk_hash(gpu: &GpuDevice, logits: &DeviceBuffer<f32>, m: usize, n: usize) -> u64 {
    let idx = gpu.alloc::<i32>(m * K).expect("alloc idx");
    let wgt = gpu.alloc::<f32>(m * K).expect("alloc wgt");
    let rc = unsafe { ew::laiath_top_k_softmax_batched(logits.as_ptr(), idx.as_mut_ptr(), wgt.as_mut_ptr(), m as i32, n as i32, K as i32) };
    assert_eq!(rc, 0, "top-k rc m={m} n={n}");
    gpu.sync();
    fnv1a(&d2h(&idx, m * K)) ^ fnv1a(&d2h(&wgt, m * K)).rotate_left(1)
}

fn hash_lines(gpu: &GpuDevice) -> Vec<String> {
    let mut out = Vec::new();
    // bf16in router (Qwen decode, seq_len 1): (n, ncols), m = 1.
    for &(n, nc) in &[(144usize, 2048usize), (192, 2048), (256, 2048)] {
        let seed = 0x51_0000 ^ ((n as u64) << 12) ^ nc as u64;
        let w = upload(gpu, &gen_f32(n * nc, seed ^ 1, 0.05));
        let xb: Vec<u16> = gen_f32(nc, seed ^ 2, 2.0).iter().map(|&v| f32_to_bf16_bits(v)).collect();
        let x = upload(gpu, &xb);
        let lg = gpu.alloc::<f32>(n).expect("alloc lg");
        let rc = unsafe { ew::laiath_matvec_f32w_bf16in(w.as_ptr(), x.as_ptr(), lg.as_mut_ptr(), n as i32, nc as i32) };
        assert_eq!(rc, 0);
        gpu.sync();
        out.push(format!("ROUTER_SINGLE_HASH kind=bf16in n={n} ncols={nc} m=1 hash={:016x}", fnv1a(&d2h(&lg, n))));
        out.push(format!("ROUTER_SINGLE_HASH kind=topk_of_bf16in n={n} m=1 hash={:016x}", topk_hash(gpu, &lg, 1, n)));
    }
    // batched f32 matvec: Qwen router (decode/MTP verify/prefill), Gemma4 router
    // (moe_gemma4.rs:280, 128 x 2816), GDN prefill alpha/beta (utils.rs:178, 32 x 2048).
    let batched: &[(usize, usize, usize)] = &[
        (144, 2048, 1), (144, 2048, 3), (192, 2048, 1), (192, 2048, 3),
        (256, 2048, 1), (256, 2048, 2), (256, 2048, 3), (256, 2048, 6), (256, 2048, 512),
        (128, 2816, 1), (128, 2816, 64),
        (32, 2048, 512),
    ];
    for &(n, nc, m) in batched {
        let seed = 0x52_0000 ^ ((n as u64) << 20) ^ ((nc as u64) << 8) ^ m as u64;
        let w = upload(gpu, &gen_f32(n * nc, seed ^ 1, 0.05));
        let x = upload(gpu, &gen_f32(m * nc, seed ^ 2, 2.0));
        let lg = gpu.alloc::<f32>(m * n).expect("alloc lg");
        let rc = unsafe { ew::laiath_matvec_f32_batched(w.as_ptr(), x.as_ptr(), lg.as_mut_ptr(), m as i32, n as i32, nc as i32) };
        assert_eq!(rc, 0);
        gpu.sync();
        out.push(format!("ROUTER_SINGLE_HASH kind=batched n={n} ncols={nc} m={m} hash={:016x}", fnv1a(&d2h(&lg, m * n))));
        if topk_supported(n) {
            out.push(format!("ROUTER_SINGLE_HASH kind=topk_of_batched n={n} m={m} hash={:016x}", topk_hash(gpu, &lg, m, n)));
        }
    }
    // Standalone top-k on raw logits: prefill router m=64, MTP batched top-k (mtp_qwen.rs:4996,
    // n = n_experts, m = draft rows), tie rows (constant + idx/idx+32 equal values).
    for &(n, m) in &[(256usize, 64usize), (256, 3), (256, 6), (192, 6), (144, 6)] {
        let mut l = gen_f32(m * n, 0x53_0000 ^ ((n as u64) << 8) ^ m as u64, 10.0);
        for (r, row) in l.chunks_mut(n).enumerate() {
            if r % 3 == 1 {
                row.iter_mut().for_each(|v| *v = 1.5);
            } else if r % 3 == 2 {
                for i in 0..32.min(n - 32) {
                    row[i + 32] = row[i];
                }
            }
        }
        let lg = upload(gpu, &l);
        out.push(format!("ROUTER_SINGLE_HASH kind=topk_raw n={n} m={m} hash={:016x}", topk_hash(gpu, &lg, m, n)));
    }
    out
}

/// Off-path timing (prefetch OFF = single router kernels only): n = 256, hidden 2048, matvec +
/// top-k per iteration, 200 iterations over 40 distinct 2 MiB weights (cold), median of 5;
/// device stamps bracket the window. Run at base and HEAD: `single_us` must not move.
#[test]
#[ignore]
fn router_single_timing() {
    use laiath_kernels::gpu::prefetch_test;
    const W: usize = 40;
    const ITERS: usize = 200;
    let (n, nc) = (256usize, 2048usize);
    let gpu = GpuDevice::init_profiled().expect("GPU init");
    let w: Vec<_> = (0..W).map(|l| upload(&gpu, &gen_f32(n * nc, 0x7152_0000 ^ l as u64, 0.05))).collect();
    for &m in &[1usize, 3] {
        let xb: Vec<u16> = gen_f32(nc, 0x7153, 2.0).iter().map(|&v| f32_to_bf16_bits(v)).collect();
        let (xb, xf) = (upload(&gpu, &xb), upload(&gpu, &gen_f32(m * nc, 0x7154, 2.0)));
        let lg = gpu.alloc::<f32>(m * n).expect("lg");
        let idx = gpu.alloc::<i32>(m * K).expect("idx");
        let wgt = gpu.alloc::<f32>(m * K).expect("wgt");
        let mut run = || {
            gpu.sync();
            let _ = prefetch_test::times(1, 1 << 20);
            assert_eq!(prefetch_test::stamp(), 0);
            for i in 0..ITERS {
                let wp = w[i % W].as_ptr();
                let rc = unsafe {
                    if m == 1 {
                        ew::laiath_matvec_f32w_bf16in(wp, xb.as_ptr(), lg.as_mut_ptr(), n as i32, nc as i32)
                    } else {
                        ew::laiath_matvec_f32_batched(wp, xf.as_ptr(), lg.as_mut_ptr(), m as i32, n as i32, nc as i32)
                    }
                };
                assert_eq!(rc, 0);
                let rc = unsafe { ew::laiath_top_k_softmax_batched(lg.as_ptr(), idx.as_mut_ptr(), wgt.as_mut_ptr(), m as i32, n as i32, K as i32) };
                assert_eq!(rc, 0);
            }
            assert_eq!(prefetch_test::stamp(), 0);
            gpu.sync();
            let t = prefetch_test::times(1, 16).expect("stamps");
            assert_eq!(t.len(), 2);
            (t[1].0.saturating_sub(t[0].1)) as f64 / 1000.0 / ITERS as f64
        };
        run();
        let mut v: Vec<f64> = (0..5).map(|_| run()).collect();
        v.sort_by(|a, b| a.partial_cmp(b).unwrap());
        println!("ROUTER_SINGLE_TIMING n={n} m={m} route={} cache=cold single_us={:.2} raw={v:.2?}", if m == 1 { "bf16in" } else { "batched" }, v[2]);
    }
}

#[test]
fn router_single_hash() {
    let gpu = GpuDevice::init_profiled().expect("GPU init");
    let lines = hash_lines(&gpu);
    for l in &lines {
        println!("{l}");
    }
    if let Ok(p) = std::env::var("ROUTER_HASH_EXPECT") {
        let base = std::fs::read_to_string(&p).expect("read ROUTER_HASH_EXPECT");
        let mut want: Vec<&str> = base.lines().map(str::trim).filter(|l| l.starts_with("ROUTER_SINGLE_HASH ")).collect();
        let mut got: Vec<&str> = lines.iter().map(String::as_str).collect();
        want.sort_unstable();
        got.sort_unstable();
        let missing: Vec<_> = got.iter().filter(|l| !want.contains(l)).collect();
        println!("ROUTER_SINGLE_HASH_DIFF base={p} lines={} base_lines={} mismatched={}", got.len(), want.len(), missing.len());
        assert_eq!(got, want, "single router kernel outputs differ from base: {missing:?}");
    }
}

#[cfg(test)]
mod __laiath_dump {
    laiath_test_meta::dump_meta_test!();
}
