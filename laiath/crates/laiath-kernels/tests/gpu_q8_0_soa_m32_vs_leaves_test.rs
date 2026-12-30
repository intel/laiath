// Copyright (C) 2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0

//! S2/perf round 7b (task 12-11 DFlash2): `laiath_esimd_dequant_matvec_q8_0_soa_bf16in_m` takes m in [16, 32]
//! in ONE launch (it was capped at 15, so the host split m into <= 15-row leaves and re-read the weight per leaf).
//! The batched DFlash2 draft head (Q8_0 248320 x 2048, m_total 16..32) is the caller.
//!
//! * `q8_0_soa_m32_rows_bitident_vs_leaves`: every row of the merged call is bit-identical to the same row of
//!   the old host split (`quant_matvec_bf16in_kq_m_impl` balanced split, e.g. m=16 -> 8+8, m=20 -> 10+10,
//!   m=32 -> 8+8+8+8), at the draft-head shape, distinct per-row inputs, one NaN row; m = 16..=32.
//! * `q8_0_soa_m32_r2r`: the merged call twice gives the same bits (m = 16, 20, 32).
//! * `q8_0_soa_m32_all_arms_and_edges`: every (VL, K_SPLIT) arm at M_MAX 16 / 32 vs leaves, rows >= m untouched,
//!   m = 0, ncols = 128 and bf16io m = 16 refused.
//! Only the SOA-only host entry (`quant_matvec_bf16in_kq_m_soa`, DFlash2 draft head) routes m 16..=32 here
//! (`utils::q8_0_soa_merge_route`); DPAS-allowed callers keep their split.
//! * `q8_0_soa_m32_vs_leaves_bench` (ignored): warm back-to-back ms per call, leaves vs merged.
//!
//!   cargo test --release -p laiath-kernels --features sycl --test gpu_q8_0_soa_m32_vs_leaves_test -- --ignored --nocapture

#![cfg(feature = "sycl")]

use laiath_kernels::dequant::laiath_esimd_dequant_matvec_q8_0_soa_bf16in_m as q8m;
use laiath_kernels::gpu::{DeviceBuffer, GpuDevice};
use laiath_test_macros::laiath_test;

const VOCAB: usize = 248_320;
const HID: usize = 2048;
const MMAX: usize = 32;

fn lcg(s: &mut u64) -> u64 {
    *s = s.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
    *s
}

struct Fix {
    gpu: GpuDevice,
    sc: DeviceBuffer<u16>,
    va: DeviceBuffer<i8>,
    x: DeviceBuffer<u16>,
}

/// Draft-head shape Q8_0 SOA weights + MMAX distinct bf16 rows; row `nan_row` holds one NaN.
fn fixture(nan_row: usize) -> Fix {
    let gpu = GpuDevice::init().expect("GPU init");
    println!("Device: {}", gpu.device_name());
    let mut s = 0x7b5e_0007_b000_0001u64;
    let sc: Vec<u16> = (0..VOCAB * HID / 32)
        .map(|_| half::f16::from_f32(0.002 + ((lcg(&mut s) >> 40) as f32 / 16777216.0) * 0.01).to_bits())
        .collect();
    let va: Vec<i8> = (0..VOCAB * HID).map(|_| (lcg(&mut s) >> 56) as u8 as i8).collect();
    let mut x: Vec<u16> = (0..MMAX * HID)
        .map(|_| half::bf16::from_f32(((lcg(&mut s) >> 40) as f32 / 16777216.0 - 0.5) * 4.0).to_bits())
        .collect();
    x[nan_row * HID + 777] = 0x7fc0; // bf16 quiet NaN
    let d_sc = gpu.alloc::<u16>(sc.len()).unwrap();
    d_sc.copy_from_host(&sc).unwrap();
    let d_va = gpu.alloc::<i8>(va.len()).unwrap();
    d_va.copy_from_host(&va).unwrap();
    let d_x = gpu.alloc::<u16>(x.len()).unwrap();
    d_x.copy_from_host(&x).unwrap();
    Fix { gpu, sc: d_sc, va: d_va, x: d_x }
}

fn call(f: &Fix, out: &DeviceBuffer<f32>, r0: usize, m: usize) -> i32 {
    unsafe {
        q8m(f.sc.as_ptr() as *const u8, f.va.as_ptr() as *const u8, f.x.as_ptr().add(r0 * HID),
            out.as_mut_ptr().add(r0 * VOCAB), VOCAB as i32, HID as i32, m as i32)
    }
}

/// The host split the engine ran before round 7b (`quant_matvec_bf16in_kq_m_impl`, m > 15 arm, SOA route):
/// half = m / 2, recurse until each leaf is <= 15 rows.
fn leaves(f: &Fix, out: &DeviceBuffer<f32>, r0: usize, m: usize) {
    if m <= 15 {
        assert_eq!(call(f, out, r0, m), 0, "leaf r0={r0} m={m}");
        return;
    }
    let h = m / 2;
    leaves(f, out, r0, h);
    leaves(f, out, r0 + h, m - h);
}

fn dn(b: &DeviceBuffer<f32>) -> Vec<f32> {
    let mut h = vec![0f32; b.len()];
    b.copy_to_host(&mut h).unwrap();
    h
}

#[laiath_test(
    wl="ALL", suite="Nightly", tier="T2", status="ignored", needs_gpu="inference",
    model="model-agnostic", feature="M5-spec-decode,dflash2-batch", exe="none", api="none",
    judgment="deterministic-assert",
)]
#[test]
#[ignore]
fn q8_0_soa_m32_rows_bitident_vs_leaves() {
    let nan_row = 5;
    let f = fixture(nan_row);
    let a = f.gpu.alloc::<f32>(MMAX * VOCAB).unwrap();
    let b = f.gpu.alloc::<f32>(MMAX * VOCAB).unwrap();
    for m in 16..=MMAX {
        leaves(&f, &a, 0, m);
        assert_eq!(call(&f, &b, 0, m), 0, "merged m={m}");
        f.gpu.sync();
        let (ha, hb) = (dn(&a), dn(&b));
        for r in 0..m {
            let (ra, rb) = (&ha[r * VOCAB..(r + 1) * VOCAB], &hb[r * VOCAB..(r + 1) * VOCAB]);
            let nd = ra.iter().zip(rb).filter(|(x, y)| x.to_bits() != y.to_bits()).count();
            assert_eq!(nd, 0, "m={m} row {r}: {nd} of {VOCAB} logits differ bitwise from the leaf split");
            let nn = rb.iter().filter(|v| v.is_nan()).count();
            if r == nan_row {
                assert_eq!(nn, VOCAB, "m={m}: NaN row {r} must be NaN in every logit");
            } else {
                assert_eq!(nn, 0, "m={m} row {r}: NaN leaked from row {nan_row}");
                assert!(rb.iter().filter(|v| **v != 0.0).count() > VOCAB / 2, "m={m} row {r}: output looks dead");
            }
        }
        println!("Q8M32 bitident m={m}: {m} rows x {VOCAB} logits bitwise == leaf split (NaN row {nan_row} isolated)");
    }
    println!("*** PASS q8_0_soa_m32_rows_bitident_vs_leaves ***");
}

#[laiath_test(
    wl="ALL", suite="Nightly", tier="T2", status="ignored", needs_gpu="inference",
    model="model-agnostic", feature="M5-spec-decode,dflash2-batch", exe="none", api="none",
    judgment="deterministic-assert",
)]
#[test]
#[ignore]
fn q8_0_soa_m32_r2r() {
    let f = fixture(31);
    let a = f.gpu.alloc::<f32>(MMAX * VOCAB).unwrap();
    let b = f.gpu.alloc::<f32>(MMAX * VOCAB).unwrap();
    for m in [16usize, 20, 32] {
        assert_eq!(call(&f, &a, 0, m), 0);
        f.gpu.sync();
        assert_eq!(call(&f, &b, 0, m), 0);
        f.gpu.sync();
        let (ha, hb) = (dn(&a), dn(&b));
        let nd = ha[..m * VOCAB].iter().zip(&hb[..m * VOCAB]).filter(|(x, y)| x.to_bits() != y.to_bits()).count();
        assert_eq!(nd, 0, "R2R m={m}: {nd} logits differ between two runs");
        println!("Q8M32 R2R m={m}: two runs bitwise equal");
    }
    println!("*** PASS q8_0_soa_m32_r2r ***");
}

/// Every (VL, K_SPLIT) arm of the FFI at M_MAX 16 / 32: ncols 4096 -> (512, 8), 2048 / 1024 -> (512, 2),
/// 512 -> (256, 2), 256 -> (256, 1). Rows bitwise == leaf split, output rows >= m untouched (sentinel), and the
/// edges: m = 0 and ncols = 128 refused, the bf16io FFI still refuses m = 16.
#[laiath_test(
    wl="ALL", suite="Nightly", tier="T2", status="ignored", needs_gpu="inference",
    model="model-agnostic", feature="M5-spec-decode,dflash2-batch", exe="none", api="none",
    judgment="deterministic-assert",
)]
#[test]
#[ignore]
fn q8_0_soa_m32_all_arms_and_edges() {
    const N: usize = 1024;
    const SENT: f32 = -12345.5;
    let gpu = GpuDevice::init().expect("GPU init");
    for k in [4096usize, 2048, 1024, 512, 256] {
        let mut s = 0x7b5e_00a1_0000_0000u64 ^ k as u64;
        let sc: Vec<u16> = (0..N * k / 32)
            .map(|_| half::f16::from_f32(0.002 + ((lcg(&mut s) >> 40) as f32 / 16777216.0) * 0.01).to_bits())
            .collect();
        let va: Vec<i8> = (0..N * k).map(|_| (lcg(&mut s) >> 56) as u8 as i8).collect();
        let x: Vec<u16> = (0..MMAX * k)
            .map(|_| half::bf16::from_f32(((lcg(&mut s) >> 40) as f32 / 16777216.0 - 0.5) * 4.0).to_bits())
            .collect();
        let (d_sc, d_va, d_x) = (gpu.alloc::<u16>(sc.len()).unwrap(), gpu.alloc::<i8>(va.len()).unwrap(),
                                 gpu.alloc::<u16>(x.len()).unwrap());
        d_sc.copy_from_host(&sc).unwrap();
        d_va.copy_from_host(&va).unwrap();
        d_x.copy_from_host(&x).unwrap();
        let (a, b) = (gpu.alloc::<f32>(MMAX * N).unwrap(), gpu.alloc::<f32>(MMAX * N).unwrap());
        let call = |o: &DeviceBuffer<f32>, r0: usize, m: i32| unsafe {
            q8m(d_sc.as_ptr() as *const u8, d_va.as_ptr() as *const u8, d_x.as_ptr().add(r0 * k),
                o.as_mut_ptr().add(r0 * N), N as i32, k as i32, m)
        };
        fn split(m: usize, r0: usize, v: &mut Vec<(usize, usize)>) {
            if m <= 15 { v.push((r0, m)); return; }
            split(m / 2, r0, v);
            split(m - m / 2, r0 + m / 2, v);
        }
        for m in [16usize, 20, 32] {
            b.copy_from_host(&vec![SENT; MMAX * N]).unwrap();
            let mut lv = Vec::new();
            split(m, 0, &mut lv);
            for &(r0, mm) in &lv {
                assert_eq!(call(&a, r0, mm as i32), 0, "k={k} leaf ({r0},{mm})");
            }
            assert_eq!(call(&b, 0, m as i32), 0, "k={k} merged m={m}");
            gpu.sync();
            let (ha, hb) = (dn(&a), dn(&b));
            let nd = ha[..m * N].iter().zip(&hb[..m * N]).filter(|(p, q)| p.to_bits() != q.to_bits()).count();
            assert_eq!(nd, 0, "k={k} m={m}: {nd} values differ bitwise from leaves {lv:?}");
            assert!(hb[m * N..].iter().all(|v| v.to_bits() == SENT.to_bits()), "k={k} m={m}: rows >= m written");
            assert!(hb[..m * N].iter().all(|v| v.to_bits() != SENT.to_bits()), "k={k} m={m}: a row < m not written");
            println!("Q8M32-ARMS k={k} m={m}: bitwise == leaves {lv:?}, rows >= m untouched");
        }
        assert_eq!(call(&b, 0, 0), -1, "k={k}: m=0 must be refused");
        // m > 32 is served since WP-K3 (more work-groups, see pytorch_reference_test
        // `q8_0_bf16in_m_above32`); an unsupported ncols is still refused at any m.
        let rc128 = unsafe {
            q8m(d_sc.as_ptr() as *const u8, d_va.as_ptr() as *const u8, d_x.as_ptr(), b.as_mut_ptr(),
                N as i32, 128, 33)
        };
        assert_eq!(rc128, -1, "k={k}: ncols=128 must be refused");
        let o16 = gpu.alloc::<u16>(MMAX * N).unwrap();
        let rc = unsafe {
            laiath_kernels::dequant::laiath_esimd_dequant_matvec_q8_0_soa_bf16io_m(d_sc.as_ptr() as *const u8,
                d_va.as_ptr() as *const u8, d_x.as_ptr(), o16.as_mut_ptr(), N as i32, k as i32, 16)
        };
        assert_eq!(rc, -1, "k={k}: bf16io m=16 must stay refused");
        println!("Q8M32-ARMS k={k}: m=0 / ncols=128 / bf16io m=16 refused (-1)");
    }
    println!("*** PASS q8_0_soa_m32_all_arms_and_edges ***");
}

fn time_ms(gpu: &GpuDevice, iters: usize, mut f: impl FnMut()) -> f64 {
    for _ in 0..3 {
        f();
    }
    gpu.sync();
    let t0 = std::time::Instant::now();
    for _ in 0..iters {
        f();
    }
    gpu.sync();
    t0.elapsed().as_secs_f64() * 1e3 / iters as f64
}

#[laiath_test(
    wl="ALL", suite="Nightly", tier="T2", status="ignored", needs_gpu="inference",
    model="model-agnostic", feature="M5-spec-decode,dflash2-batch", exe="none", api="none",
    judgment="structural",
)]
#[test]
#[ignore]
fn q8_0_soa_m32_vs_leaves_bench() {
    let f = fixture(0);
    let o = f.gpu.alloc::<f32>(MMAX * VOCAB).unwrap();
    for m in [8usize, 16, 20, 24, 32] {
        let tl = time_ms(&f.gpu, 20, || leaves(&f, &o, 0, m));
        let tm = time_ms(&f.gpu, 20, || assert_eq!(call(&f, &o, 0, m), 0));
        println!("Q8M32-BENCH m={m} leaves={tl:.3} ms merged={tm:.3} ms ({:.2}x)", tl / tm);
    }
}

#[cfg(test)]
mod __laiath_dump {
    laiath_test_meta::dump_meta_test!();
}
