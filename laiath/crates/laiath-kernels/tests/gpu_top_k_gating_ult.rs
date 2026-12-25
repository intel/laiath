// Copyright (C) 2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0

//! K2 (task 11-24-minicpm5-15b-a25b-enable-s1-quality): correctness ULT for
//! `laiath_top_k_gating`, the top-K router with a gating-mode parameter.
//!
//!   1. mode SIGMOID_BIAS, n=160 k=16 (MiniCPM5 router) vs a CPU f64 oracle:
//!      s = sigmoid(logit); top-16 by s + bias; w = s / (sum s + 1e-20) * 3.66.
//!      The selected SET must match exactly (rows whose 16th/17th key gap is
//!      below the f32 noise floor are counted and excluded, at most m/16); the
//!      weight of each selected expert must match the oracle within 2e-5 rel.
//!   2. bias flips selection and never leaks into the weights (hand-built row).
//!   3. weights sum to `scale` per row.
//!   4. m-invariance: every row of an m=513 launch is bit-equal to the m=1
//!      launch on that row (decode vs prefill parity of the router).
//!   5. mode SOFTMAX (n=256 k=8) is bit-equal to `laiath_top_k_softmax` and to
//!      `laiath_top_k_softmax_decode_order_m` (the shared-body refactor).
//!   6. unsupported calls return -1 (wrong n/k for a mode, null bias, m=0).
//!   7. run-to-run: 8 launches with an interleaved launch are bit-exact.
//!
//! Run:
//! ```cmd
//! cd laiath && cargo test -p laiath-kernels --features sycl --release \
//!   --test gpu_top_k_gating_ult -- --test-threads=1 --nocapture
//! ```

#![cfg(feature = "sycl")]

#[path = "r2r_util.rs"]
mod r2r_util;

use laiath_kernels::elementwise_q4_0 as ew;
use laiath_kernels::gpu::{DeviceBuffer, GpuDevice};

const N: usize = 160;
const K: usize = 16;
const SCALE: f32 = 3.66;

struct XorShift64(u64);
impl XorShift64 {
    fn next(&mut self) -> u64 {
        let mut x = self.0;
        x ^= x << 13;
        x ^= x >> 7;
        x ^= x << 17;
        self.0 = x;
        x
    }
    /// Uniform in [lo, hi).
    fn uni(&mut self, lo: f32, hi: f32) -> f32 {
        let u = (self.next() >> 40) as f32 / (1u64 << 24) as f32;
        lo + (hi - lo) * u
    }
}

fn gen_vals(len: usize, lo: f32, hi: f32, seed: u64) -> Vec<f32> {
    let mut r = XorShift64(seed | 1);
    (0..len).map(|_| r.uni(lo, hi)).collect()
}

fn up<T: Copy>(gpu: &GpuDevice, v: &[T]) -> DeviceBuffer<T> {
    let b = gpu.alloc::<T>(v.len().max(1)).expect("alloc");
    b.copy_from_host(v).expect("h2d");
    b
}

fn down<T: Copy + Default>(b: &DeviceBuffer<T>, n: usize) -> Vec<T> {
    let mut out = vec![T::default(); n];
    b.copy_to_host(&mut out).expect("d2h");
    out
}

/// CPU f64 oracle for one row. Returns (selected ids sorted ascending, weight per
/// id in the same order, gap between the 16th and 17th selection key).
fn oracle(logits: &[f32], bias: &[f32], scale: f32) -> (Vec<i32>, Vec<f64>, f64) {
    let s: Vec<f64> = logits.iter().map(|&x| 1.0 / (1.0 + (-(x as f64)).exp())).collect();
    let mut order: Vec<usize> = (0..N).collect();
    let key = |i: usize| s[i] + bias[i] as f64;
    order.sort_by(|&a, &b| key(b).partial_cmp(&key(a)).unwrap().then(a.cmp(&b)));
    let gap = key(order[K - 1]) - key(order[K]);
    let mut sel: Vec<usize> = order[..K].to_vec();
    sel.sort();
    let sum: f64 = sel.iter().map(|&i| s[i]).sum();
    let w: Vec<f64> = sel.iter().map(|&i| s[i] / (sum + 1e-20) * scale as f64).collect();
    (sel.iter().map(|&i| i as i32).collect(), w, gap)
}

/// Run mode SIGMOID_BIAS over m rows; returns (indices, weights) as produced.
fn run_sigmoid(gpu: &GpuDevice, logits: &[f32], bias: &[f32], m: usize) -> (Vec<i32>, Vec<f32>) {
    let (dl, db) = (up(gpu, logits), up(gpu, bias));
    // NaN / -1 sentinels so a slot the kernel does not write fails the checks.
    let di = up(gpu, &vec![-1i32; m * K]);
    let dw = up(gpu, &vec![f32::NAN; m * K]);
    let rc = unsafe {
        ew::laiath_top_k_gating(dl.as_ptr(), db.as_ptr(), di.as_mut_ptr(), dw.as_mut_ptr(),
            m as i32, N as i32, K as i32, ew::TOP_K_GATING_SIGMOID_BIAS, SCALE)
    };
    assert_eq!(rc, 0, "laiath_top_k_gating sigmoid rc (m={m})");
    (down(&di, m * K), down(&dw, m * K))
}

#[laiath_test_macros::laiath_test(
    wl="ALL", suite="CI,Nightly", tier="T2", status="active", needs_gpu="inference",
    model="model-agnostic", feature="M3-batching", exe="none", api="none",
    judgment="deterministic-assert",
)]
#[test]
fn top_k_gating_sigmoid_bias_matches_cpu_oracle() {
    let gpu = GpuDevice::init().expect("GPU init");
    println!("Device: {}", gpu.device_name());
    for &(m, lo, hi, blo, bhi) in &[
        (1usize, -4.0f32, 4.0f32, -0.5f32, 0.5f32),
        (7, -8.0, 8.0, -0.05, 0.05),
        (64, -2.0, 2.0, -1.0, 1.0),
        (513, -6.0, 6.0, -0.3, 0.3),
    ] {
        let logits = gen_vals(m * N, lo, hi, 0xC0FFEE ^ m as u64);
        let bias = gen_vals(N, blo, bhi, 0xB1A5 ^ m as u64);
        let (idx, w) = run_sigmoid(&gpu, &logits, &bias, m);
        let (mut skipped, mut max_rel) = (0usize, 0f64);
        for r in 0..m {
            let row = &logits[r * N..(r + 1) * N];
            let (want_ids, want_w, gap) = oracle(row, &bias, SCALE);
            let mut got: Vec<(i32, f32)> = (0..K).map(|j| (idx[r * K + j], w[r * K + j])).collect();
            got.sort_by_key(|p| p.0);
            let sum: f32 = got.iter().map(|p| p.1).sum();
            assert!((sum - SCALE).abs() <= 1e-5 * SCALE, "m={m} row {r}: weights sum {sum} != {SCALE}");
            if gap < 1e-5 {
                skipped += 1;
                continue;
            }
            let got_ids: Vec<i32> = got.iter().map(|p| p.0).collect();
            assert_eq!(got_ids, want_ids, "m={m} row {r}: selected set");
            for (j, (_, gw)) in got.iter().enumerate() {
                let rel = ((*gw as f64) - want_w[j]).abs() / want_w[j].abs().max(1e-12);
                max_rel = max_rel.max(rel);
                assert!(rel <= 2e-5, "m={m} row {r} id {}: got {gw} want {}", want_ids[j], want_w[j]);
            }
        }
        assert!(skipped * 16 <= m, "m={m}: {skipped} near-tie rows excluded (> m/16)");
        println!("  sigmoid_bias m={m}: PASS (max rel {max_rel:.2e}, near-tie rows excluded {skipped})");
    }
}

#[laiath_test_macros::laiath_test(
    wl="ALL", suite="CI,Nightly", tier="T2", status="active", needs_gpu="inference",
    model="model-agnostic", feature="M3-batching", exe="none", api="none",
    judgment="deterministic-assert",
)]
#[test]
fn top_k_gating_bias_selects_but_does_not_weight() {
    let gpu = GpuDevice::init().expect("GPU init");
    // Experts 0..16 have logit +2 (s ~ 0.881), the rest -2 (s ~ 0.119). Bias +1.0 on
    // experts 100..104 lifts their key to ~1.119 > 0.881, so they displace four of the
    // high-logit experts; their WEIGHT must still come from s ~ 0.119 (no bias).
    let mut logits = vec![-2.0f32; N];
    for v in logits.iter_mut().take(K) {
        *v = 2.0;
    }
    // Distinct small offsets so the displaced experts are well defined (3, 2, 1, 0 lowest).
    for (i, v) in logits.iter_mut().enumerate().take(K) {
        *v += i as f32 * 0.01;
    }
    let mut bias = vec![0.0f32; N];
    for b in bias.iter_mut().skip(100).take(4) {
        *b = 1.0;
    }
    let (idx, w) = run_sigmoid(&gpu, &logits, &bias, 1);
    let (want_ids, want_w, _) = oracle(&logits, &bias, SCALE);
    let mut got: Vec<(i32, f32)> = idx.iter().copied().zip(w.iter().copied()).collect();
    got.sort_by_key(|p| p.0);
    let got_ids: Vec<i32> = got.iter().map(|p| p.0).collect();
    let expect_ids: Vec<i32> = (4..16).chain(100..104).collect();
    assert_eq!(want_ids, expect_ids, "oracle sanity");
    assert_eq!(got_ids, expect_ids, "bias must flip selection to 100..104");
    let s_low = 1.0 / (1.0 + 2.0f64.exp());
    for (j, (id, gw)) in got.iter().enumerate() {
        assert!(((*gw as f64) - want_w[j]).abs() <= 2e-5 * want_w[j], "id {id}: got {gw} want {}", want_w[j]);
    }
    // Unbiased weight of a biased expert: s_low / sum * scale, far below a biased value.
    let w100 = got.iter().find(|p| p.0 == 100).unwrap().1 as f64;
    let sum: f64 = (4..16).map(|i| 1.0 / (1.0 + (-(2.0 + i as f64 * 0.01)).exp())).sum::<f64>() + 4.0 * s_low;
    let want100 = s_low / sum * SCALE as f64;
    assert!((w100 - want100).abs() <= 2e-5 * want100, "w[100] = {w100}, unbiased want {want100}");
    let biased100 = (s_low + 1.0) / (sum + 4.0) * SCALE as f64;
    assert!((w100 - biased100).abs() > 0.1, "w[100] {w100} looks biased ({biased100})");
    println!("  bias flip: PASS (w[100] = {w100:.6}, unbiased {want100:.6})");
}

#[laiath_test_macros::laiath_test(
    wl="ALL", suite="CI,Nightly", tier="T2", status="active", needs_gpu="inference",
    model="model-agnostic", feature="M3-batching", exe="none", api="none",
    judgment="deterministic-assert",
)]
#[test]
fn top_k_gating_rows_independent_of_m() {
    let gpu = GpuDevice::init().expect("GPU init");
    let m = 513usize;
    let logits = gen_vals(m * N, -6.0, 6.0, 0x5EED);
    let bias = gen_vals(N, -0.3, 0.3, 0xB1A5);
    let (idx_m, w_m) = run_sigmoid(&gpu, &logits, &bias, m);
    for r in [0usize, 1, 15, 16, 255, 511, 512] {
        let (idx_1, w_1) = run_sigmoid(&gpu, &logits[r * N..(r + 1) * N], &bias, 1);
        assert_eq!(&idx_m[r * K..(r + 1) * K], &idx_1[..], "row {r}: indices m=513 vs m=1");
        let bm: Vec<u32> = w_m[r * K..(r + 1) * K].iter().map(|v| v.to_bits()).collect();
        let b1: Vec<u32> = w_1.iter().map(|v| v.to_bits()).collect();
        assert_eq!(bm, b1, "row {r}: weight bits m=513 vs m=1");
    }
    println!("  m-invariance: PASS (rows bit-equal m=513 vs m=1)");
}

#[laiath_test_macros::laiath_test(
    wl="ALL", suite="CI,Nightly", tier="T2", status="active", needs_gpu="inference",
    model="model-agnostic", feature="M3-batching", exe="none", api="none",
    judgment="deterministic-assert",
)]
#[test]
fn top_k_gating_softmax_mode_bit_equal_to_top_k_softmax() {
    let gpu = GpuDevice::init().expect("GPU init");
    let (n, k, m) = (256usize, 8usize, 5usize);
    let logits = gen_vals(m * n, -5.0, 5.0, 0xA11CE);
    let dl = up(&gpu, &logits);
    let gi = up(&gpu, &vec![-1i32; m * k]);
    let gw = up(&gpu, &vec![f32::NAN; m * k]);
    let rc = unsafe {
        ew::laiath_top_k_gating(dl.as_ptr(), std::ptr::null(), gi.as_mut_ptr(), gw.as_mut_ptr(),
            m as i32, n as i32, k as i32, ew::TOP_K_GATING_SOFTMAX, 1.0)
    };
    assert_eq!(rc, 0, "gating softmax rc");
    let oi = up(&gpu, &vec![-1i32; m * k]);
    let ow = up(&gpu, &vec![f32::NAN; m * k]);
    let rc = unsafe { ew::laiath_top_k_softmax_decode_order_m(dl.as_ptr(), oi.as_mut_ptr(), ow.as_mut_ptr(), n as i32, k as i32, m as i32) };
    assert_eq!(rc, 0, "decode_order_m rc");
    let (g_i, g_w) = (down(&gi, m * k), down(&gw, m * k));
    assert_eq!(g_i, down(&oi, m * k), "indices vs decode_order_m");
    let bits = |v: &[f32]| v.iter().map(|x| x.to_bits()).collect::<Vec<u32>>();
    assert_eq!(bits(&g_w), bits(&down(&ow, m * k)), "weights vs decode_order_m");
    for r in 0..m {
        let dr = up(&gpu, &logits[r * n..(r + 1) * n]);
        let si = up(&gpu, &vec![-1i32; k]);
        let sw = up(&gpu, &vec![f32::NAN; k]);
        let rc = unsafe { ew::laiath_top_k_softmax(dr.as_ptr(), si.as_mut_ptr(), sw.as_mut_ptr(), n as i32, k as i32) };
        assert_eq!(rc, 0, "top_k_softmax rc");
        assert_eq!(&g_i[r * k..(r + 1) * k], &down(&si, k)[..], "row {r} indices vs top_k_softmax");
        assert_eq!(bits(&g_w[r * k..(r + 1) * k]), bits(&down(&sw, k)), "row {r} weights vs top_k_softmax");
    }
    println!("  softmax mode: PASS (bit-equal to top_k_softmax and decode_order_m)");
}

#[laiath_test_macros::laiath_test(
    wl="ALL", suite="CI,Nightly", tier="T2", status="active", needs_gpu="inference",
    model="model-agnostic", feature="M3-batching", exe="none", api="none",
    judgment="deterministic-assert",
)]
#[test]
fn top_k_gating_rejects_unsupported_calls() {
    let gpu = GpuDevice::init().expect("GPU init");
    let dl = up(&gpu, &vec![0.0f32; 256]);
    let db = up(&gpu, &vec![0.0f32; 256]);
    let di = up(&gpu, &vec![0i32; 16]);
    let dw = up(&gpu, &vec![0.0f32; 16]);
    let call = |bias: *const f32, m: i32, n: i32, k: i32, mode: i32| unsafe {
        ew::laiath_top_k_gating(dl.as_ptr(), bias, di.as_mut_ptr(), dw.as_mut_ptr(), m, n, k, mode, SCALE)
    };
    assert_eq!(call(db.as_ptr(), 1, 256, 8, ew::TOP_K_GATING_SIGMOID_BIAS), -1, "sigmoid n=256");
    assert_eq!(call(db.as_ptr(), 1, 160, 8, ew::TOP_K_GATING_SIGMOID_BIAS), -1, "sigmoid k=8");
    assert_eq!(call(std::ptr::null(), 1, 160, 16, ew::TOP_K_GATING_SIGMOID_BIAS), -1, "sigmoid null bias");
    assert_eq!(call(db.as_ptr(), 1, 160, 16, ew::TOP_K_GATING_SOFTMAX), -1, "softmax n=160");
    assert_eq!(call(db.as_ptr(), 0, 160, 16, ew::TOP_K_GATING_SIGMOID_BIAS), -1, "m=0");
    assert_eq!(call(db.as_ptr(), 1, 160, 16, 7), -1, "unknown mode");
    println!("  unsupported calls: PASS (-1)");
}

#[laiath_test_macros::laiath_test(
    wl="ALL", suite="CI,Nightly", tier="T2", status="active", needs_gpu="inference",
    model="model-agnostic", feature="M3-batching", exe="none", api="none",
    judgment="deterministic-assert",
)]
#[test]
fn top_k_gating_sigmoid_r2r_bitexact() {
    let gpu = GpuDevice::init().expect("GPU init");
    for &m in &[1usize, 8, 81, 513] {
        let logits = gen_vals(m * N, -6.0, 6.0, 0x2A2A ^ m as u64);
        let bias = gen_vals(N, -0.3, 0.3, 0x2B2B);
        let (dl, db) = (up(&gpu, &logits), up(&gpu, &bias));
        // Outputs allocated once and never re-zeroed (residue is visible to the digest).
        let di = gpu.alloc::<i32>(m * K).expect("alloc idx");
        let dw = gpu.alloc::<f32>(m * K).expect("alloc w");
        let mi = 3usize;
        let il = up(&gpu, &gen_vals(mi * N, -3.0, 3.0, 0xBADF00D));
        let ii = gpu.alloc::<i32>(mi * K).expect("alloc il idx");
        let iw = gpu.alloc::<f32>(mi * K).expect("alloc il w");
        r2r_util::assert_r2r_bitexact(8, || {
            unsafe {
                ew::laiath_top_k_gating(il.as_ptr(), db.as_ptr(), ii.as_mut_ptr(), iw.as_mut_ptr(),
                    mi as i32, N as i32, K as i32, ew::TOP_K_GATING_SIGMOID_BIAS, SCALE);
                let rc = ew::laiath_top_k_gating(dl.as_ptr(), db.as_ptr(), di.as_mut_ptr(), dw.as_mut_ptr(),
                    m as i32, N as i32, K as i32, ew::TOP_K_GATING_SIGMOID_BIAS, SCALE);
                assert_eq!(rc, 0, "rc");
            }
            let mut bytes = Vec::with_capacity(m * K * 8);
            for v in down(&di, m * K) {
                bytes.extend_from_slice(&(v as u32).to_le_bytes());
            }
            for v in down(&dw, m * K) {
                bytes.extend_from_slice(&v.to_bits().to_le_bytes());
            }
            bytes
        });
        println!("  sigmoid_bias R2R m={m}: PASS (bit-exact across 8 runs)");
    }
}

#[cfg(test)]
mod __laiath_dump {
    laiath_test_meta::dump_meta_test!();
}
