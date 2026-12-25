// Copyright (C) 2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0

//! KD-10 / KD-11 (task 11-10-qwen38-flash-next-iq2xs-s1-perf, design doc
//! KD-10-11-design.md of LAIATH PR #1795).
//!
//! KD-11: `laiath_top_k_softmax` at the qwen4exp decode router shape (n = 512, k = 10) runs the
//! rank-select fast tier; every other non-(256,8) shape runs the scalar arm, whose private arrays
//! are now `LAIATH_TOPK_K_MAX` = 16 wide; k outside [1, 16] returns -4.
//! Oracle: `route_top_k` (copy of `laiath-engine-base/src/model/forward/qwen4exp_moe.rs:168-182`):
//! stable descending sort (ties to the lower index), softmax over the selected k. Gate: identical
//! ids and order, weights within 1e-6.
//!
//! KD-10: `laiath_weighted_sum_rows` (the `m < 0` sentinel of `laiath_scaled_add_ptr_m`) must be
//! bit-equal to `laiath_zero` + rows sequential `laiath_scaled_add_ptr` launches.
//!
//! Both: run-to-run bit-exact over 8 runs with the output never re-zeroed; timing benches print
//! the per-call device time of the old and new paths.
//!
//! Needs a GPU (fails at `GpuDevice::init` otherwise, never self-skips).
//! Run:
//!   cargo test -p laiath-kernels --features sycl --release \
//!     --test gpu_kd10_kd11_test -- --test-threads=1 --nocapture

#![cfg(feature = "sycl")]

#[path = "r2r_util.rs"]
mod r2r_util;

use laiath_kernels::elementwise::{
    laiath_scaled_add_ptr, laiath_scaled_add_ptr_m, laiath_top_k_softmax, laiath_weighted_sum_rows,
    laiath_zero,
};
use laiath_kernels::gpu::{DeviceBuffer, GpuDevice};
use std::time::Instant;

const R2R_RUNS: usize = 8;
const N_EXP: usize = 512;
const TOP_K: usize = 10;
const HID: usize = 2560;

struct Rng(u64);
impl Rng {
    fn new(seed: u64) -> Self { Rng(seed.wrapping_mul(0x9E37_79B9_7F4A_7C15) | 1) }
    fn next(&mut self) -> u64 {
        self.0 ^= self.0 >> 12;
        self.0 ^= self.0 << 25;
        self.0 ^= self.0 >> 27;
        self.0.wrapping_mul(0x2545_F491_4F6C_DD1D)
    }
    fn unit(&mut self) -> f32 { ((self.next() >> 40) as f32 / (1u64 << 24) as f32) * 2.0 - 1.0 }
    fn below(&mut self, n: usize) -> usize { (self.next() % n as u64) as usize }
}

fn upload<T: Copy>(gpu: &GpuDevice, v: &[T]) -> DeviceBuffer<T> {
    let d = gpu.alloc::<T>(v.len().max(1)).unwrap();
    if !v.is_empty() {
        d.copy_from_host(v).unwrap();
    }
    d
}

fn download<T: Copy + Default>(d: &DeviceBuffer<T>, n: usize) -> Vec<T> {
    let mut h = vec![T::default(); n];
    d.copy_to_host(&mut h).unwrap();
    h
}

/// Copy of `route_top_k` (qwen4exp_moe.rs:168-182).
fn route_top_k(logits: &[f32], k: usize) -> (Vec<usize>, Vec<f32>) {
    let mut order: Vec<usize> = (0..logits.len()).collect();
    order.sort_by(|&a, &b| logits[b].partial_cmp(&logits[a]).unwrap_or(std::cmp::Ordering::Equal));
    order.truncate(k);
    let max = order.first().map_or(0.0, |&i| logits[i]);
    let mut w: Vec<f32> = order.iter().map(|&i| (logits[i] - max).exp()).collect();
    let sum: f32 = w.iter().sum();
    if sum > 0.0 {
        for v in &mut w {
            *v /= sum;
        }
    }
    (order, w)
}

/// Runs the device top-k on one row; returns (rc, ids, weights).
fn device_topk(gpu: &GpuDevice, row: &[f32], k: usize, sent: bool) -> (i32, Vec<i32>, Vec<f32>) {
    let d_l = upload(gpu, row);
    // Over-allocate by 4 with sentinels to catch writes past k.
    let d_i = upload(gpu, &vec![-7i32; k + 4]);
    let d_w = upload(gpu, &vec![-7.0f32; k + 4]);
    let rc = unsafe {
        laiath_top_k_softmax(d_l.as_ptr(), d_i.as_mut_ptr(), d_w.as_mut_ptr(), row.len() as i32, k as i32)
    };
    gpu.sync();
    let ids = download(&d_i, k + 4);
    let w = download(&d_w, k + 4);
    if sent && rc == 0 {
        assert!(ids[k..].iter().all(|&v| v == -7), "ids written past k={k}: {:?}", &ids[k..]);
        assert!(w[k..].iter().all(|&v| v == -7.0), "weights written past k={k}");
    }
    (rc, ids[..k.min(ids.len())].to_vec(), w[..k.min(w.len())].to_vec())
}

fn check_row(tag: &str, gpu: &GpuDevice, row: &[f32], k: usize) {
    let (rc, ids, w) = device_topk(gpu, row, k, true);
    assert_eq!(rc, 0, "{tag}: rc={rc}");
    let (oid, ow) = route_top_k(row, k);
    let ids_u: Vec<usize> = ids.iter().map(|&v| v as usize).collect();
    assert_eq!(ids_u, oid, "{tag}: ids differ (n={} k={k})", row.len());
    for t in 0..k {
        assert!((w[t] - ow[t]).abs() <= 1e-6, "{tag}: weight[{t}] {} vs {} (n={} k={k})", w[t], ow[t], row.len());
    }
}

fn random_row(rng: &mut Rng, n: usize) -> Vec<f32> { (0..n).map(|_| rng.unit() * 4.0).collect() }

#[laiath_test_macros::laiath_test(
    wl="ALL", suite="CI", tier="T2", status="active", needs_gpu="inference",
    model="model-agnostic", feature="dgpu-moe-3tier", exe="none", api="none",
    judgment="deterministic-assert",
)]
#[test]
fn kd11_topk_512_10_vs_route_top_k() {
    let gpu = GpuDevice::init().expect("GPU init");
    println!("Device: {}", gpu.device_name());
    let mut rng = Rng::new(1111);
    // 64 random rows.
    for r in 0..64 {
        let row = random_row(&mut rng, N_EXP);
        check_row(&format!("random{r}"), &gpu, &row, TOP_K);
    }
    // 4 rows with forced ties at the k boundary (positions 8..11 share one value).
    for r in 0..4 {
        let mut row = random_row(&mut rng, N_EXP);
        let (oid, _) = route_top_k(&row, 12);
        let v = row[oid[8]];
        for &p in &oid[9..12] {
            row[p] = v;
        }
        // Plus a tie group spread over random indices with the same value.
        let extra = rng.below(N_EXP);
        row[extra] = v;
        check_row(&format!("tie{r}"), &gpu, &row, TOP_K);
    }
    // 2 rows whose largest values sit at sorted positions 8 and 9 (the old top_val[8] edge):
    // the 9th/10th largest values are placed at high indices, distinct from the rest.
    for r in 0..2 {
        let mut row: Vec<f32> = random_row(&mut rng, N_EXP).iter().map(|v| v - 10.0).collect();
        for t in 0..8 {
            row[rng.below(400)] = 20.0 - t as f32;
        }
        row[510 - r] = 12.5;
        row[511] = 12.25;
        check_row(&format!("edge89_{r}"), &gpu, &row, TOP_K);
        let (_, ids, _) = device_topk(&gpu, &row, TOP_K, true);
        assert!(ids.contains(&511), "edge89_{r}: index 511 missing from top-10 {ids:?}");
    }
    // All-equal row: expects ids 0..9 and uniform weights.
    let row = vec![0.5f32; N_EXP];
    check_row("all_equal", &gpu, &row, TOP_K);
    let (_, ids, _) = device_topk(&gpu, &row, TOP_K, true);
    assert_eq!(ids, (0..TOP_K as i32).collect::<Vec<_>>());
    // All-equal row below -1e30: the old scalar arm (init -1e30) returned idx 0 ten times; the
    // KD-11 fast tier returns 0..9 (positive engagement fingerprint of the rank arm at n = 512).
    let row = vec![-2.0e30f32; N_EXP];
    let (rc, ids, _) = device_topk(&gpu, &row, TOP_K, true);
    assert_eq!(rc, 0);
    assert_eq!(ids, (0..TOP_K as i32).collect::<Vec<_>>(), "n=512 fast tier not engaged");
    // -0.0 / +0.0 tie: equal under partial_cmp, ties to the lower index.
    let mut row = vec![-1.0f32; N_EXP];
    row[300] = 0.0;
    row[7] = -0.0;
    check_row("signed_zero", &gpu, &row, TOP_K);
    // NaN entries are never selected ahead of finite values; ids distinct and in range.
    let mut row = random_row(&mut rng, N_EXP);
    for p in [3usize, 100, 511] {
        row[p] = f32::NAN;
    }
    let (rc, ids, w) = device_topk(&gpu, &row, TOP_K, true);
    assert_eq!(rc, 0);
    let mut s = ids.clone();
    s.sort();
    s.dedup();
    assert_eq!(s.len(), TOP_K, "NaN row: duplicate ids {ids:?}");
    assert!(ids.iter().all(|&i| (0..N_EXP as i32).contains(&i) && !row[i as usize].is_nan()));
    assert!(w.iter().all(|v| v.is_finite()));
    // Other k on the fast tier.
    for &k in &[1usize, 8, 16] {
        for r in 0..8 {
            let row = random_row(&mut rng, N_EXP);
            check_row(&format!("n512_k{k}_{r}"), &gpu, &row, k);
        }
    }
    println!("*** PASS kd11_topk_512_10_vs_route_top_k ***");
}

#[laiath_test_macros::laiath_test(
    wl="ALL", suite="CI", tier="T2", status="active", needs_gpu="inference",
    model="model-agnostic", feature="dgpu-moe-3tier", exe="none", api="none",
    judgment="deterministic-assert",
)]
#[test]
fn kd11_topk_scalar_arm_k_max_and_guards() {
    let gpu = GpuDevice::init().expect("GPU init");
    let mut rng = Rng::new(2222);
    // Scalar arm (n != 512, (n,k) != (256,8)) at k > 8: previously out of bounds.
    for &(n, k) in &[(144usize, 10usize), (511, 10), (300, 16), (128, 8), (64, 9)] {
        for r in 0..8 {
            let row = random_row(&mut rng, n);
            check_row(&format!("scalar_n{n}_k{k}_{r}"), &gpu, &row, k);
        }
        // straddle 8..9 + tie at the boundary
        let mut row = random_row(&mut rng, n);
        let (oid, _) = route_top_k(&row, k.min(n));
        row[oid[k - 1]] = row[oid[k - 2]];
        check_row(&format!("scalar_tie_n{n}_k{k}"), &gpu, &row, k);
    }
    // ESIMD (256, 8) path untouched: sanity on the selected set only (its output is unsorted).
    let row = random_row(&mut rng, 256);
    let (rc, ids, _) = device_topk(&gpu, &row, 8, true);
    assert_eq!(rc, 0);
    let (oid, _) = route_top_k(&row, 8);
    let mut a: Vec<usize> = ids.iter().map(|&v| v as usize).collect();
    let mut b = oid.clone();
    a.sort();
    b.sort();
    assert_eq!(a, b, "(256,8) ESIMD set changed");
    // Guards: k < 1 or k > 16 -> -4, outputs untouched.
    for &(n, k) in &[(512usize, 0usize), (512, 17), (144, 17), (256, 0), (512, 64)] {
        let row = random_row(&mut rng, n);
        let d_l = upload(&gpu, &row);
        let d_i = upload(&gpu, &vec![-7i32; 64]);
        let d_w = upload(&gpu, &vec![-7.0f32; 64]);
        let rc = unsafe { laiath_top_k_softmax(d_l.as_ptr(), d_i.as_mut_ptr(), d_w.as_mut_ptr(), n as i32, k as i32) };
        gpu.sync();
        assert_eq!(rc, -4, "guard n={n} k={k}: rc={rc}");
        assert!(download(&d_i, 64).iter().all(|&v| v == -7));
    }
    println!("*** PASS kd11_topk_scalar_arm_k_max_and_guards ***");
}

#[laiath_test_macros::laiath_test(
    wl="ALL", suite="CI", tier="T2", status="active", needs_gpu="inference",
    model="model-agnostic", feature="dgpu-moe-3tier", exe="none", api="none",
    judgment="deterministic-assert",
)]
#[test]
fn kd11_topk_512_10_r2r() {
    let gpu = GpuDevice::init().expect("GPU init");
    let mut rng = Rng::new(3333);
    for r in 0..4 {
        let mut row = random_row(&mut rng, N_EXP);
        if r == 3 {
            for v in row.iter_mut().step_by(3) {
                *v = 0.25;
            }
        }
        let d_l = upload(&gpu, &row);
        let d_i = gpu.alloc::<i32>(TOP_K).unwrap(); // never zeroed
        let d_w = gpu.alloc::<f32>(TOP_K).unwrap();
        r2r_util::assert_r2r_bitexact(R2R_RUNS, || {
            let rc = unsafe {
                laiath_top_k_softmax(d_l.as_ptr(), d_i.as_mut_ptr(), d_w.as_mut_ptr(), N_EXP as i32, TOP_K as i32)
            };
            assert_eq!(rc, 0);
            gpu.sync();
            let mut b: Vec<u8> = download(&d_i, TOP_K).iter().flat_map(|x| x.to_le_bytes()).collect();
            b.extend(download(&d_w, TOP_K).iter().flat_map(|x| x.to_bits().to_le_bytes()));
            b
        });
    }
    println!("*** PASS kd11_topk_512_10_r2r ({R2R_RUNS} runs x 4 rows) ***");
}

/// Old path: zero + rows sequential scaled_add_ptr launches.
fn combine_loop(dst: &DeviceBuffer<f32>, src: &DeviceBuffer<f32>, w: &DeviceBuffer<f32>, rows: usize, n: usize) {
    unsafe {
        assert_eq!(laiath_zero(dst.as_mut_ptr(), n as i32), 0);
        for t in 0..rows {
            let rc = laiath_scaled_add_ptr(dst.as_mut_ptr(), src.as_ptr().add(t * n), w.as_ptr().add(t), n as i32);
            assert_eq!(rc, 0);
        }
    }
}

#[laiath_test_macros::laiath_test(
    wl="ALL", suite="CI", tier="T2", status="active", needs_gpu="inference",
    model="model-agnostic", feature="dgpu-moe-3tier", exe="none", api="none",
    judgment="deterministic-assert",
)]
#[test]
fn kd10_combine_single_launch_bit_equal_loop() {
    let gpu = GpuDevice::init().expect("GPU init");
    let mut rng = Rng::new(1010);
    const SENT: f32 = -12345.0;
    const TAIL: usize = 64;
    for &(rows, n) in &[(TOP_K, HID), (TOP_K, 1), (TOP_K, 129), (1, HID), (16, 1000), (TOP_K, 4096 + 3)] {
        for rep in 0..4 {
            // softmax-like weights and down rows with a wide dynamic range.
            let w: Vec<f32> = (0..rows).map(|_| (rng.unit() + 1.1) / rows as f32).collect();
            let src: Vec<f32> = (0..rows * n)
                .map(|_| rng.unit() * f32::powi(2.0, (rng.below(16) as i32) - 8))
                .collect();
            let d_src = upload(&gpu, &src);
            let d_w = upload(&gpu, &w);
            let d_ref = upload(&gpu, &vec![SENT; n + TAIL]);
            let d_new = upload(&gpu, &vec![SENT; n + TAIL]);
            combine_loop(&d_ref, &d_src, &d_w, rows, n);
            let rc = unsafe { laiath_weighted_sum_rows(d_new.as_mut_ptr(), d_src.as_ptr(), d_w.as_ptr(), rows as i32, n as i32) };
            assert_eq!(rc, 0);
            gpu.sync();
            let a = download(&d_ref, n + TAIL);
            let b = download(&d_new, n + TAIL);
            for i in 0..n {
                assert_eq!(a[i].to_bits(), b[i].to_bits(), "rows={rows} n={n} rep={rep} i={i}: loop {} vs single {}", a[i], b[i]);
            }
            assert!(b[n..].iter().all(|&v| v == SENT), "rows={rows} n={n}: write past n");
            // Host fp32 mul-then-add chain cross-check (same order; the SYCL TUs are built
            // with -ffp-contract=off, so the device loop never fuses `dst += scale*src`).
            for i in (0..n).step_by((n / 7).max(1)) {
                let mut acc = 0.0f32;
                for t in 0..rows {
                    acc = acc + w[t] * src[t * n + i];
                }
                assert_eq!(acc.to_bits(), b[i].to_bits(), "host mul+add chain i={i}");
            }
        }
    }
    // Overwrite semantics: a non-zero dst is ignored.
    let d_src = upload(&gpu, &vec![1.0f32; 2 * 8]);
    let d_w = upload(&gpu, &[0.5f32, 0.25]);
    let d_dst = upload(&gpu, &vec![99.0f32; 8]);
    unsafe { assert_eq!(laiath_weighted_sum_rows(d_dst.as_mut_ptr(), d_src.as_ptr(), d_w.as_ptr(), 2, 8), 0) };
    gpu.sync();
    assert!(download(&d_dst, 8).iter().all(|&v| v == 0.75));
    // Guards.
    unsafe {
        assert_eq!(laiath_weighted_sum_rows(d_dst.as_mut_ptr(), d_src.as_ptr(), d_w.as_ptr(), 0, 8), -4);
        assert_eq!(laiath_weighted_sum_rows(d_dst.as_mut_ptr(), d_src.as_ptr(), d_w.as_ptr(), 2, -1), -4);
        assert_eq!(laiath_scaled_add_ptr_m(d_dst.as_mut_ptr(), d_src.as_ptr(), d_w.as_ptr(), i32::MIN, 8), -4);
        assert_eq!(laiath_scaled_add_ptr_m(d_dst.as_mut_ptr(), d_src.as_ptr(), d_w.as_ptr(), -2, 0), 0);
    }
    // m >= 0 contract unchanged: dst[t*n+i] += w[t]*src[t*n+i].
    let d_dst = upload(&gpu, &vec![1.0f32; 16]);
    unsafe { assert_eq!(laiath_scaled_add_ptr_m(d_dst.as_mut_ptr(), d_src.as_ptr(), d_w.as_ptr(), 2, 8), 0) };
    gpu.sync();
    let h = download(&d_dst, 16);
    assert!(h[..8].iter().all(|&v| v == 1.5) && h[8..].iter().all(|&v| v == 1.25), "{h:?}");
    println!("*** PASS kd10_combine_single_launch_bit_equal_loop ***");
}

#[laiath_test_macros::laiath_test(
    wl="ALL", suite="CI", tier="T2", status="active", needs_gpu="inference",
    model="model-agnostic", feature="dgpu-moe-3tier", exe="none", api="none",
    judgment="deterministic-assert",
)]
#[test]
fn kd10_combine_r2r() {
    let gpu = GpuDevice::init().expect("GPU init");
    let mut rng = Rng::new(2020);
    let w: Vec<f32> = (0..TOP_K).map(|_| rng.unit().abs() + 0.01).collect();
    let src: Vec<f32> = (0..TOP_K * HID).map(|_| rng.unit()).collect();
    let d_src = upload(&gpu, &src);
    let d_w = upload(&gpu, &w);
    let d_out = gpu.alloc::<f32>(HID).unwrap(); // never zeroed
    r2r_util::assert_r2r_bitexact(R2R_RUNS, || {
        let rc = unsafe { laiath_weighted_sum_rows(d_out.as_mut_ptr(), d_src.as_ptr(), d_w.as_ptr(), TOP_K as i32, HID as i32) };
        assert_eq!(rc, 0);
        gpu.sync();
        download(&d_out, HID).iter().flat_map(|x| x.to_bits().to_le_bytes()).collect()
    });
    println!("*** PASS kd10_combine_r2r ({R2R_RUNS} runs) ***");
}

/// Prints per-call wall time (launch + device, synced every call and batched) of old vs new paths.
#[laiath_test_macros::laiath_test(
    wl="ALL", suite="CI", tier="T2", status="active", needs_gpu="inference",
    model="model-agnostic", feature="dgpu-moe-3tier", exe="none", api="none",
    judgment="deterministic-assert",
)]
#[test]
fn kd10_kd11_bench() {
    let gpu = GpuDevice::init().expect("GPU init");
    let mut rng = Rng::new(4040);
    const ITERS: usize = 2000;
    // Top-k: n=512 (rank tier) vs n=511 (scalar arm, the path n=512 took before KD-11).
    for &n in &[N_EXP, N_EXP - 1] {
        let row = random_row(&mut rng, n);
        let d_l = upload(&gpu, &row);
        let d_i = gpu.alloc::<i32>(TOP_K).unwrap();
        let d_w = gpu.alloc::<f32>(TOP_K).unwrap();
        let run = || unsafe {
            assert_eq!(laiath_top_k_softmax(d_l.as_ptr(), d_i.as_mut_ptr(), d_w.as_mut_ptr(), n as i32, TOP_K as i32), 0)
        };
        for _ in 0..50 { run(); }
        gpu.sync();
        let t = Instant::now();
        for _ in 0..ITERS { run(); }
        gpu.sync();
        let batched = t.elapsed().as_secs_f64() * 1e6 / ITERS as f64;
        let t = Instant::now();
        for _ in 0..ITERS { run(); gpu.sync(); }
        let synced = t.elapsed().as_secs_f64() * 1e6 / ITERS as f64;
        println!("BENCH top_k_softmax n={n} k={TOP_K}: batched {batched:.2} us/call, synced {synced:.2} us/call");
    }
    // Combine: 1 + 10 launches vs 1 launch at (10, 2560).
    let w: Vec<f32> = (0..TOP_K).map(|_| rng.unit().abs()).collect();
    let src: Vec<f32> = (0..TOP_K * HID).map(|_| rng.unit()).collect();
    let d_src = upload(&gpu, &src);
    let d_w = upload(&gpu, &w);
    let d_out = gpu.alloc::<f32>(HID).unwrap();
    let old = || combine_loop(&d_out, &d_src, &d_w, TOP_K, HID);
    let new = || unsafe {
        assert_eq!(laiath_weighted_sum_rows(d_out.as_mut_ptr(), d_src.as_ptr(), d_w.as_ptr(), TOP_K as i32, HID as i32), 0)
    };
    for (name, f) in [("loop zero+10x scaled_add_ptr", &old as &dyn Fn()), ("weighted_sum_rows", &new as &dyn Fn())] {
        for _ in 0..50 { f(); }
        gpu.sync();
        let t = Instant::now();
        for _ in 0..ITERS { f(); }
        gpu.sync();
        let us = t.elapsed().as_secs_f64() * 1e6 / ITERS as f64;
        println!("BENCH combine (10 x {HID}) {name}: {us:.2} us/layer (batched)");
    }
}
