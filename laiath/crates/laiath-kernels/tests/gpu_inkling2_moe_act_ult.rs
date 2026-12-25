// Copyright (C) 2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0

//! KD4 (task 12-08-inkling-2-mini-enable-s1-quality): correctness ULT for the
//! Inkling-2 MoE elementwise kernels.
//!
//!   Router: `laiath_top_k_gating` mode SIGMOID_BIAS at (n=128, k=8, scale=8):
//!     1. vs a CPU f64 oracle (s = sigmoid(logit); top-8 by s + bias;
//!        w = s / (sum s + 1e-20) * 8): selected SET exact (near-tie rows with a
//!        key gap < 1e-5 excluded, at most m/16), weights within 2e-5 rel.
//!     2. bias flips selection and never leaks into the weights.
//!     3. m-invariance: rows of an m=513 launch bit-equal to m=1 launches.
//!     4. R2R: 8 launches with an interleaved launch are bit-exact.
//!   Gated activation: `laiath_esimd_gated_act`:
//!     5. mode SITU (gate_cap 4, up_cap 25 and up_cap 0) vs a CPU f64 oracle over
//!        packed gate_up rows (in_stride = 2*inter) and separate planes, inter
//!        1152 (Inkling-2), 64, 100 (tail chunk), 4: per-element
//!        |err| <= 1e-4*|want| + 1e-6 and per-case cosine >= 0.9999.
//!     6. saturation: |g| = 30, |u| = 1000 stay finite and match the oracle.
//!     7. mode SWIGLU on full chunks is bit-equal to `laiath_esimd_swiglu`.
//!     8. rows-invariance: rows of a rows=513 launch bit-equal to rows=1.
//!     9. bad calls return -4 (null, rows/inter <= 0, in_stride < inter,
//!        misalignment, unknown mode, SITU gate_cap <= 0, dst overlap).
//!    10. R2R: 8 launches with an interleaved launch are bit-exact.
//!
//! Run:
//! ```cmd
//! cd laiath && cargo test -p laiath-kernels --features sycl --release \
//!   --test gpu_inkling2_moe_act_ult -- --test-threads=1 --nocapture
//! ```

#![cfg(feature = "sycl")]

#[path = "r2r_util.rs"]
mod r2r_util;

use laiath_kernels::elementwise_q4_0 as ew;
use laiath_kernels::gpu::{DeviceBuffer, GpuDevice};

const N: usize = 128;
const K: usize = 8;
const SCALE: f32 = 8.0;
const GCAP: f32 = 4.0;
const UCAP: f32 = 25.0;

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

fn bits(v: &[f32]) -> Vec<u32> {
    v.iter().map(|x| x.to_bits()).collect()
}

// ---------------------------------------------------------------------------
// Router (n=128, k=8)
// ---------------------------------------------------------------------------

fn router_oracle(logits: &[f32], bias: &[f32]) -> (Vec<i32>, Vec<f64>, f64) {
    let s: Vec<f64> = logits.iter().map(|&x| 1.0 / (1.0 + (-(x as f64)).exp())).collect();
    let mut order: Vec<usize> = (0..N).collect();
    let key = |i: usize| s[i] + bias[i] as f64;
    order.sort_by(|&a, &b| key(b).partial_cmp(&key(a)).unwrap().then(a.cmp(&b)));
    let gap = key(order[K - 1]) - key(order[K]);
    let mut sel: Vec<usize> = order[..K].to_vec();
    sel.sort();
    let sum: f64 = sel.iter().map(|&i| s[i]).sum();
    let w: Vec<f64> = sel.iter().map(|&i| s[i] / (sum + 1e-20) * SCALE as f64).collect();
    (sel.iter().map(|&i| i as i32).collect(), w, gap)
}

fn run_router(gpu: &GpuDevice, logits: &[f32], bias: &[f32], m: usize) -> (Vec<i32>, Vec<f32>) {
    let (dl, db) = (up(gpu, logits), up(gpu, bias));
    let di = up(gpu, &vec![-1i32; m * K]);
    let dw = up(gpu, &vec![f32::NAN; m * K]);
    let rc = unsafe {
        ew::laiath_top_k_gating(dl.as_ptr(), db.as_ptr(), di.as_mut_ptr(), dw.as_mut_ptr(),
            m as i32, N as i32, K as i32, ew::TOP_K_GATING_SIGMOID_BIAS, SCALE)
    };
    assert_eq!(rc, 0, "laiath_top_k_gating n=128 k=8 rc (m={m})");
    (down(&di, m * K), down(&dw, m * K))
}

#[laiath_test_macros::laiath_test(
    wl="ALL", suite="CI,Nightly", tier="T2", status="active", needs_gpu="inference",
    model="model-agnostic", feature="M3-batching", exe="none", api="none",
    judgment="deterministic-assert",
)]
#[test]
fn router_n128_k8_matches_cpu_oracle() {
    let gpu = GpuDevice::init().expect("GPU init");
    println!("Device: {}", gpu.device_name());
    for &(m, lo, hi, blo, bhi) in &[
        (1usize, -4.0f32, 4.0f32, -0.5f32, 0.5f32),
        (8, -8.0, 8.0, -0.05, 0.05),
        (64, -2.0, 2.0, -1.0, 1.0),
        (513, -6.0, 6.0, -0.3, 0.3),
    ] {
        let logits = gen_vals(m * N, lo, hi, 0x1A4C ^ m as u64);
        let bias = gen_vals(N, blo, bhi, 0xB1A5 ^ m as u64);
        let (idx, w) = run_router(&gpu, &logits, &bias, m);
        let (mut skipped, mut max_rel) = (0usize, 0f64);
        for r in 0..m {
            let (want_ids, want_w, gap) = router_oracle(&logits[r * N..(r + 1) * N], &bias);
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
        assert!(skipped * 16 <= m.max(16), "m={m}: {skipped} near-tie rows excluded (> m/16)");
        println!("  router n=128 k=8 m={m}: PASS (max rel {max_rel:.2e}, near-tie rows excluded {skipped})");
    }
}

#[laiath_test_macros::laiath_test(
    wl="ALL", suite="CI,Nightly", tier="T2", status="active", needs_gpu="inference",
    model="model-agnostic", feature="M3-batching", exe="none", api="none",
    judgment="deterministic-assert",
)]
#[test]
fn router_n128_k8_bias_selects_but_does_not_weight() {
    let gpu = GpuDevice::init().expect("GPU init");
    let mut logits = vec![-2.0f32; N];
    for (i, v) in logits.iter_mut().enumerate().take(K) {
        *v = 2.0 + i as f32 * 0.01;
    }
    let mut bias = vec![0.0f32; N];
    for b in bias.iter_mut().skip(100).take(3) {
        *b = 1.0;
    }
    let (idx, w) = run_router(&gpu, &logits, &bias, 1);
    let (want_ids, want_w, _) = router_oracle(&logits, &bias);
    let mut got: Vec<(i32, f32)> = idx.iter().copied().zip(w.iter().copied()).collect();
    got.sort_by_key(|p| p.0);
    let got_ids: Vec<i32> = got.iter().map(|p| p.0).collect();
    let expect_ids: Vec<i32> = (3..8).chain(100..103).collect();
    assert_eq!(want_ids, expect_ids, "oracle sanity");
    assert_eq!(got_ids, expect_ids, "bias must flip selection to 100..103");
    for (j, (id, gw)) in got.iter().enumerate() {
        assert!(((*gw as f64) - want_w[j]).abs() <= 2e-5 * want_w[j], "id {id}: got {gw} want {}", want_w[j]);
    }
    let s_low = 1.0 / (1.0 + 2.0f64.exp());
    let w100 = got.iter().find(|p| p.0 == 100).unwrap().1 as f64;
    let sum: f64 = (3..8).map(|i| 1.0 / (1.0 + (-(2.0 + i as f64 * 0.01)).exp())).sum::<f64>() + 3.0 * s_low;
    let want100 = s_low / sum * SCALE as f64;
    assert!((w100 - want100).abs() <= 2e-5 * want100, "w[100] = {w100}, unbiased want {want100}");
    println!("  router bias flip: PASS (w[100] = {w100:.6}, unbiased {want100:.6})");
}

#[laiath_test_macros::laiath_test(
    wl="ALL", suite="CI,Nightly", tier="T2", status="active", needs_gpu="inference",
    model="model-agnostic", feature="M3-batching", exe="none", api="none",
    judgment="deterministic-assert",
)]
#[test]
fn router_n128_k8_rows_independent_of_m() {
    let gpu = GpuDevice::init().expect("GPU init");
    let m = 513usize;
    let logits = gen_vals(m * N, -6.0, 6.0, 0x5EED);
    let bias = gen_vals(N, -0.3, 0.3, 0xB1A5);
    let (idx_m, w_m) = run_router(&gpu, &logits, &bias, m);
    for r in [0usize, 1, 7, 8, 255, 511, 512] {
        let (idx_1, w_1) = run_router(&gpu, &logits[r * N..(r + 1) * N], &bias, 1);
        assert_eq!(&idx_m[r * K..(r + 1) * K], &idx_1[..], "row {r}: indices m=513 vs m=1");
        assert_eq!(bits(&w_m[r * K..(r + 1) * K]), bits(&w_1), "row {r}: weight bits m=513 vs m=1");
    }
    println!("  router m-invariance: PASS");
}

#[laiath_test_macros::laiath_test(
    wl="ALL", suite="CI,Nightly", tier="T2", status="active", needs_gpu="inference",
    model="model-agnostic", feature="M3-batching", exe="none", api="none",
    judgment="deterministic-assert",
)]
#[test]
fn router_n128_k8_rejects_neighbours() {
    let gpu = GpuDevice::init().expect("GPU init");
    let dl = up(&gpu, &vec![0.0f32; 256]);
    let db = up(&gpu, &vec![0.0f32; 256]);
    let di = up(&gpu, &vec![0i32; 16]);
    let dw = up(&gpu, &vec![0.0f32; 16]);
    let call = |bias: *const f32, n: i32, k: i32, mode: i32| unsafe {
        ew::laiath_top_k_gating(dl.as_ptr(), bias, di.as_mut_ptr(), dw.as_mut_ptr(), 1, n, k, mode, SCALE)
    };
    assert_eq!(call(db.as_ptr(), 128, 16, ew::TOP_K_GATING_SIGMOID_BIAS), -1, "n=128 k=16");
    assert_eq!(call(db.as_ptr(), 128, 4, ew::TOP_K_GATING_SIGMOID_BIAS), -1, "n=128 k=4");
    assert_eq!(call(std::ptr::null(), 128, 8, ew::TOP_K_GATING_SIGMOID_BIAS), -1, "null bias");
    assert_eq!(call(db.as_ptr(), 128, 8, ew::TOP_K_GATING_SOFTMAX), -1, "softmax n=128");
    println!("  router n=128 neighbours: PASS (-1)");
}

#[laiath_test_macros::laiath_test(
    wl="ALL", suite="CI,Nightly", tier="T2", status="active", needs_gpu="inference",
    model="model-agnostic", feature="M3-batching", exe="none", api="none",
    judgment="deterministic-assert",
)]
#[test]
fn router_n128_k8_r2r_bitexact() {
    let gpu = GpuDevice::init().expect("GPU init");
    for &m in &[1usize, 8, 81, 513] {
        let logits = gen_vals(m * N, -6.0, 6.0, 0x2A2A ^ m as u64);
        let bias = gen_vals(N, -0.3, 0.3, 0x2B2B);
        let (dl, db) = (up(&gpu, &logits), up(&gpu, &bias));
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
        println!("  router R2R m={m}: PASS (bit-exact across 8 runs)");
    }
}

// ---------------------------------------------------------------------------
// Gated activation (SITU / SWIGLU)
// ---------------------------------------------------------------------------

fn situ_oracle(g: f32, u: f32, gcap: f32, ucap: f32) -> f64 {
    let (g, u) = (g as f64, u as f64);
    let (gc, uc) = (gcap as f64, ucap as f64);
    let act = gc * (g / gc).tanh() * (1.0 / (1.0 + (-g).exp()));
    let uu = if uc > 0.0 { uc * (u / uc).tanh() } else { u };
    act * uu
}

/// Runs gated_act on host data `src` (row-strided) and returns dst [rows*inter].
#[allow(clippy::too_many_arguments)]
fn run_act(gpu: &GpuDevice, src_gate: &[f32], src_up: Option<&[f32]>, rows: usize, inter: usize,
           in_stride: usize, mode: i32, gcap: f32, ucap: f32) -> Vec<f32> {
    let dg = up(gpu, src_gate);
    let du = src_up.map(|u| up(gpu, u));
    let dd = up(gpu, &vec![f32::NAN; rows * inter]);
    let (gp, upp) = match &du {
        Some(b) => (dg.as_ptr(), b.as_ptr()),
        // Packed: up half starts `inter` floats after the gate half.
        None => (dg.as_ptr(), unsafe { dg.as_ptr().add(inter) }),
    };
    let rc = unsafe {
        ew::laiath_esimd_gated_act(gp, upp, dd.as_mut_ptr(), rows as i32, inter as i32,
            in_stride as i32, mode, gcap, ucap)
    };
    assert_eq!(rc, 0, "gated_act rc rows={rows} inter={inter} stride={in_stride} mode={mode}");
    down(&dd, rows * inter)
}

#[laiath_test_macros::laiath_test(
    wl="ALL", suite="CI,Nightly", tier="T2", status="active", needs_gpu="inference",
    model="model-agnostic", feature="M3-batching", exe="none", api="none",
    judgment="deterministic-assert",
)]
#[test]
fn gated_act_situ_matches_cpu_oracle() {
    let gpu = GpuDevice::init().expect("GPU init");
    println!("Device: {}", gpu.device_name());
    for &(rows, inter) in &[(1usize, 1152usize), (8, 1152), (37, 1152), (513, 1152), (3, 64), (5, 100), (7, 4)] {
        for &ucap in &[UCAP, 0.0f32] {
            for &packed in &[true, false] {
                let in_stride = if packed { 2 * inter } else { inter };
                let gate = gen_vals(rows * in_stride, -12.0, 12.0, 0x5170 ^ (rows * inter) as u64);
                let upv = gen_vals(rows * inter, -60.0, 60.0, 0x0B0B ^ (rows * inter) as u64);
                // Packed rows: [gate | up]; the generated gate buffer's second half is overwritten
                // by `upv` so both layouts see the same (g, u) pairs.
                let (buf, sep_up) = if packed {
                    let mut b = gate.clone();
                    for r in 0..rows {
                        b[r * in_stride + inter..r * in_stride + 2 * inter]
                            .copy_from_slice(&upv[r * inter..(r + 1) * inter]);
                    }
                    (b, None)
                } else {
                    (gate[..rows * inter].to_vec(), Some(upv.as_slice()))
                };
                let out = run_act(&gpu, &buf, sep_up, rows, inter, in_stride, ew::GATED_ACT_SITU, GCAP, ucap);
                let (mut dot, mut na, mut nb, mut max_rel) = (0f64, 0f64, 0f64, 0f64);
                for r in 0..rows {
                    for i in 0..inter {
                        let g = buf[r * in_stride + i];
                        let u = upv[r * inter + i];
                        let want = situ_oracle(g, u, GCAP, ucap);
                        let got = out[r * inter + i] as f64;
                        assert!(got.is_finite(), "rows={rows} inter={inter} r={r} i={i}: non-finite {got}");
                        let err = (got - want).abs();
                        assert!(err <= 1e-4 * want.abs() + 1e-6,
                            "rows={rows} inter={inter} ucap={ucap} packed={packed} r={r} i={i}: g={g} u={u} got {got} want {want}");
                        if want.abs() > 1e-3 {
                            max_rel = max_rel.max(err / want.abs());
                        }
                        dot += got * want;
                        na += got * got;
                        nb += want * want;
                    }
                }
                let cos = dot / (na.sqrt() * nb.sqrt()).max(1e-300);
                assert!(cos >= 0.9999, "rows={rows} inter={inter}: cosine {cos}");
                println!("  SITU rows={rows} inter={inter} ucap={ucap} packed={packed}: PASS (cos {cos:.8}, max rel {max_rel:.2e})");
            }
        }
    }
}

#[laiath_test_macros::laiath_test(
    wl="ALL", suite="CI,Nightly", tier="T2", status="active", needs_gpu="inference",
    model="model-agnostic", feature="M3-batching", exe="none", api="none",
    judgment="deterministic-assert",
)]
#[test]
fn gated_act_situ_saturation_and_small_args() {
    let gpu = GpuDevice::init().expect("GPU init");
    let inter = 64usize;
    let mut g = vec![0.0f32; inter];
    let mut u = vec![0.0f32; inter];
    let gs = [30.0f32, -30.0, 1e-4, -1e-4, 0.0, 0.1, -0.1, 0.13, 50.0, -50.0];
    let us = [1000.0f32, -1000.0, 1e-3, -1e-3, 7.0, 0.05, -0.05, 26.0, -26.0, 3.0];
    for i in 0..inter {
        g[i] = gs[i % gs.len()] * (1.0 + (i / gs.len()) as f32 * 0.01);
        u[i] = us[i % us.len()] * (1.0 + (i / us.len()) as f32 * 0.01);
    }
    let out = run_act(&gpu, &g, Some(&u), 1, inter, inter, ew::GATED_ACT_SITU, GCAP, UCAP);
    for i in 0..inter {
        let want = situ_oracle(g[i], u[i], GCAP, UCAP);
        let got = out[i] as f64;
        assert!(got.is_finite(), "i={i}: non-finite");
        assert!((got - want).abs() <= 1e-4 * want.abs() + 1e-9, "i={i} g={} u={}: got {got} want {want}", g[i], u[i]);
    }
    println!("  SITU saturation / small args: PASS");
}

#[laiath_test_macros::laiath_test(
    wl="ALL", suite="CI,Nightly", tier="T2", status="active", needs_gpu="inference",
    model="model-agnostic", feature="M3-batching", exe="none", api="none",
    judgment="deterministic-assert",
)]
#[test]
fn gated_act_swiglu_bit_equal_to_esimd_swiglu() {
    let gpu = GpuDevice::init().expect("GPU init");
    let (rows, inter) = (8usize, 1152usize);
    let g = gen_vals(rows * inter, -10.0, 10.0, 0x5E1);
    let u = gen_vals(rows * inter, -10.0, 10.0, 0x5E2);
    let got = run_act(&gpu, &g, Some(&u), rows, inter, inter, ew::GATED_ACT_SWIGLU, 0.0, 0.0);
    let (dg, du) = (up(&gpu, &g), up(&gpu, &u));
    let dd = up(&gpu, &vec![f32::NAN; rows * inter]);
    let rc = unsafe { ew::laiath_esimd_swiglu(dg.as_ptr(), du.as_ptr(), dd.as_mut_ptr(), (rows * inter) as i32) };
    assert_eq!(rc, 0, "esimd_swiglu rc");
    assert_eq!(bits(&got), bits(&down(&dd, rows * inter)), "SWIGLU mode vs laiath_esimd_swiglu");
    println!("  SWIGLU mode: PASS (bit-equal to laiath_esimd_swiglu)");
}

#[laiath_test_macros::laiath_test(
    wl="ALL", suite="CI,Nightly", tier="T2", status="active", needs_gpu="inference",
    model="model-agnostic", feature="M3-batching", exe="none", api="none",
    judgment="deterministic-assert",
)]
#[test]
fn gated_act_rows_independent_of_rows() {
    let gpu = GpuDevice::init().expect("GPU init");
    let (rows, inter) = (513usize, 1152usize);
    let stride = 2 * inter;
    let gu = gen_vals(rows * stride, -12.0, 12.0, 0x7E57);
    let all = run_act(&gpu, &gu, None, rows, inter, stride, ew::GATED_ACT_SITU, GCAP, UCAP);
    for r in [0usize, 1, 7, 8, 255, 512] {
        let one = run_act(&gpu, &gu[r * stride..(r + 1) * stride], None, 1, inter, stride, ew::GATED_ACT_SITU, GCAP, UCAP);
        assert_eq!(bits(&all[r * inter..(r + 1) * inter]), bits(&one), "row {r}: rows=513 vs rows=1");
    }
    println!("  SITU rows-invariance: PASS");
}

#[laiath_test_macros::laiath_test(
    wl="ALL", suite="CI,Nightly", tier="T2", status="active", needs_gpu="inference",
    model="model-agnostic", feature="M3-batching", exe="none", api="none",
    judgment="deterministic-assert",
)]
#[test]
fn gated_act_rejects_bad_calls() {
    let gpu = GpuDevice::init().expect("GPU init");
    let inter = 64usize;
    let src = up(&gpu, &vec![0.0f32; 4 * inter]);
    let dst = up(&gpu, &vec![0.0f32; 4 * inter]);
    let (g, u, d) = (src.as_ptr(), unsafe { src.as_ptr().add(inter) }, dst.as_mut_ptr());
    let call = |g: *const f32, u: *const f32, d: *mut f32, rows: i32, inter: i32, stride: i32, mode: i32, gc: f32| unsafe {
        ew::laiath_esimd_gated_act(g, u, d, rows, inter, stride, mode, gc, UCAP)
    };
    let i = inter as i32;
    assert_eq!(call(g, u, d, 2, i, 2 * i, ew::GATED_ACT_SITU, GCAP), 0, "valid packed call");
    assert_eq!(call(std::ptr::null(), u, d, 2, i, 2 * i, ew::GATED_ACT_SITU, GCAP), -4, "null gate");
    assert_eq!(call(g, u, std::ptr::null_mut(), 2, i, 2 * i, ew::GATED_ACT_SITU, GCAP), -4, "null dst");
    assert_eq!(call(g, u, d, 0, i, 2 * i, ew::GATED_ACT_SITU, GCAP), -4, "rows=0");
    assert_eq!(call(g, u, d, 2, 0, 2 * i, ew::GATED_ACT_SITU, GCAP), -4, "inter=0");
    assert_eq!(call(g, u, d, 2, i, i - 4, ew::GATED_ACT_SITU, GCAP), -4, "stride<inter");
    assert_eq!(call(g, u, d, 2, i - 2, 2 * i, ew::GATED_ACT_SITU, GCAP), -4, "inter%4");
    assert_eq!(call(unsafe { g.add(1) }, u, d, 1, i, 2 * i, ew::GATED_ACT_SITU, GCAP), -4, "misaligned gate");
    assert_eq!(call(g, u, d, 2, i, 2 * i, 7, GCAP), -4, "unknown mode");
    assert_eq!(call(g, u, d, 2, i, 2 * i, ew::GATED_ACT_SITU, 0.0), -4, "SITU gate_cap=0");
    // dst overlapping the packed input span (dst = up half) is refused.
    assert_eq!(call(g, u, unsafe { src.as_mut_ptr().add(inter) }, 2, i, 2 * i, ew::GATED_ACT_SITU, GCAP), -4, "dst overlaps");
    // Exact in-place on separate planes is allowed: dst == gate, in_stride == inter, the up
    // plane [2*inter, 4*inter) is disjoint from dst [0, 2*inter).
    assert_eq!(call(g, unsafe { src.as_ptr().add(2 * inter) }, src.as_mut_ptr(), 2, i, i, ew::GATED_ACT_SITU, GCAP), 0,
        "exact in-place dst == gate");
    // dst == gate but in_stride > inter is refused (row r>0 would write into row 0's up half).
    assert_eq!(call(g, u, src.as_mut_ptr(), 2, i, 2 * i, ew::GATED_ACT_SITU, GCAP), -4, "in-place with stride");
    println!("  gated_act bad calls: PASS (-4)");
}

#[laiath_test_macros::laiath_test(
    wl="ALL", suite="CI,Nightly", tier="T2", status="active", needs_gpu="inference",
    model="model-agnostic", feature="M3-batching", exe="none", api="none",
    judgment="deterministic-assert",
)]
#[test]
fn gated_act_situ_r2r_bitexact() {
    let gpu = GpuDevice::init().expect("GPU init");
    for &(rows, inter) in &[(1usize, 1152usize), (8, 1152), (513, 1152), (5, 100)] {
        let stride = 2 * inter;
        let gu = up(&gpu, &gen_vals(rows * stride, -12.0, 12.0, 0x3C3C ^ rows as u64));
        let dd = gpu.alloc::<f32>(rows * inter).expect("alloc dst");
        let il = up(&gpu, &gen_vals(3 * stride, -3.0, 3.0, 0xBADF00D));
        let id = gpu.alloc::<f32>(3 * inter).expect("alloc il dst");
        r2r_util::assert_r2r_bitexact(8, || {
            unsafe {
                ew::laiath_esimd_gated_act(il.as_ptr(), il.as_ptr().add(inter), id.as_mut_ptr(), 3,
                    inter as i32, stride as i32, ew::GATED_ACT_SITU, GCAP, UCAP);
                let rc = ew::laiath_esimd_gated_act(gu.as_ptr(), gu.as_ptr().add(inter), dd.as_mut_ptr(),
                    rows as i32, inter as i32, stride as i32, ew::GATED_ACT_SITU, GCAP, UCAP);
                assert_eq!(rc, 0, "rc");
            }
            let mut bytes = Vec::with_capacity(rows * inter * 4);
            for v in down(&dd, rows * inter) {
                bytes.extend_from_slice(&v.to_bits().to_le_bytes());
            }
            bytes
        });
        println!("  SITU R2R rows={rows} inter={inter}: PASS (bit-exact across 8 runs)");
    }
}

// ---------------------------------------------------------------------------
// WP-PERF-R10K (task 12-08-inkling-2-mini-enable-s1-perf, plan §29.2 C-ACTBF):
// laiath_esimd_gated_act_bf16io == bf16_to_f32_copy + gated_act + f32_to_bf16_copy, bitwise.
// ---------------------------------------------------------------------------

/// Inkling-2 SITU caps (`inkling2_loop/moe.rs` SITU_GATE_CAP / SITU_UP_CAP).
const SITU_GATE_CAP: f32 = 4.0;
const SITU_UP_CAP: f32 = 25.0;
const INK2_INTER: usize = 1152;
const INK2_STRIDE: usize = 2 * INK2_INTER;

/// Host RNE f32 -> bf16 (input generation only; finite inputs).
fn bf16_rne(x: f32) -> u16 {
    let b = x.to_bits();
    (b.wrapping_add(((b >> 16) & 1) + 0x7FFF) >> 16) as u16
}

/// bf16 specials: +-0, +-inf, quiet / signalling / max-payload NaN of both signs, bf16
/// denormals, +-65504 (RNE 0x4780 and truncated 0x477F), +-max finite, +-1.
const BF16_SPECIALS: [u16; 22] = [
    0x0000, 0x8000, 0x7F80, 0xFF80, 0x7FC0, 0xFFC0, 0x7F81, 0xFF81, 0x7FFF, 0xFFFF,
    0x0001, 0x8001, 0x007F, 0x807F, 0x4780, 0xC780, 0x477F, 0xC77F, 0x7F7F, 0xFF7F,
    0x3F80, 0xBF80,
];

fn bf16_is_nan(x: u16) -> bool {
    (x & 0x7F80) == 0x7F80 && (x & 0x007F) != 0
}

fn fnv64(h: &mut u64, bytes: &[u8]) {
    for &b in bytes {
        *h ^= b as u64;
        *h = h.wrapping_mul(0x0000_0100_0000_01B3);
    }
}

/// Packed bf16 gate_up rows [rows][2304] in [-40, 40]; the last row (or, at rows=1, the first 64
/// columns of gate and up) holds the specials, gate and up at different phases.
fn actbf_input(rows: usize, seed: u64) -> Vec<u16> {
    let f = gen_vals(rows * INK2_STRIDE, -40.0, 40.0, seed);
    let mut v: Vec<u16> = f.iter().map(|&x| bf16_rne(x)).collect();
    let r = rows - 1;
    let ncols = if rows >= 2 { INK2_INTER } else { 64 };
    let ns = BF16_SPECIALS.len();
    for i in 0..ncols {
        v[r * INK2_STRIDE + i] = BF16_SPECIALS[i % ns];
        v[r * INK2_STRIDE + INK2_INTER + i] = BF16_SPECIALS[(i * 7 + 3) % ns];
    }
    v
}

/// Reference chain: widen the packed buffer, f32 gated_act, narrow.
fn actbf_ref(gpu: &GpuDevice, d_in: &DeviceBuffer<u16>, rows: usize) -> Vec<u16> {
    let d_f = gpu.alloc::<f32>(rows * INK2_STRIDE).expect("alloc f32 in");
    let d_act = up(gpu, &vec![0.0f32; rows * INK2_INTER]);
    let d_ref = up(gpu, &vec![0u16; rows * INK2_INTER]);
    unsafe {
        assert_eq!(ew::laiath_esimd_bf16_to_f32_copy(d_in.as_ptr(), d_f.as_mut_ptr(), (rows * INK2_STRIDE) as i32), 0);
        assert_eq!(ew::laiath_esimd_gated_act(d_f.as_ptr(), d_f.as_ptr().add(INK2_INTER), d_act.as_mut_ptr(),
            rows as i32, INK2_INTER as i32, INK2_STRIDE as i32, ew::GATED_ACT_SITU, SITU_GATE_CAP, SITU_UP_CAP), 0);
        assert_eq!(ew::laiath_esimd_f32_to_bf16_copy(d_act.as_ptr(), d_ref.as_mut_ptr(), (rows * INK2_INTER) as i32), 0);
    }
    gpu.sync();
    down(&d_ref, rows * INK2_INTER)
}

fn actbf_cand(gpu: &GpuDevice, d_in: &DeviceBuffer<u16>, rows: usize) -> Vec<u16> {
    // Pre-filled with a NaN pattern the kernel never produces from these inputs, so an unwritten
    // lane shows up as a diff.
    let d_c = up(gpu, &vec![0x7FA5u16; rows * INK2_INTER]);
    let rc = unsafe {
        ew::laiath_esimd_gated_act_bf16io(d_in.as_ptr(), d_in.as_ptr().add(INK2_INTER), d_c.as_mut_ptr(),
            rows as i32, INK2_INTER as i32, INK2_STRIDE as i32, ew::GATED_ACT_SITU, SITU_GATE_CAP, SITU_UP_CAP)
    };
    assert_eq!(rc, 0, "gated_act_bf16io rc rows={rows}");
    gpu.sync();
    down(&d_c, rows * INK2_INTER)
}

#[laiath_test_macros::laiath_test(
    wl="ALL", suite="CI,Nightly", tier="T2", status="active", needs_gpu="inference",
    model="model-agnostic", feature="M3-batching", exe="none", api="none",
    judgment="deterministic-assert",
)]
#[test]
fn inkling2_gated_act_bf16io_bitexact() {
    let gpu = GpuDevice::init().expect("GPU init");
    println!("Device: {}", gpu.device_name());
    let mut hash = 0xCBF2_9CE4_8422_2325u64;
    let mut shapes = 0usize;
    let mut nan_payload_only = false;
    let mut total_diff = 0usize;
    for &rows in &[1usize, 8, 13, 259, 290, 4096] {
        let inp = actbf_input(rows, 0xAC7B ^ rows as u64);
        let d_in = up(&gpu, &inp);
        let want = actbf_ref(&gpu, &d_in, rows);
        let got = actbf_cand(&gpu, &d_in, rows);
        let (mut diff, mut diff_nan_in) = (0usize, 0usize);
        for r in 0..rows {
            for i in 0..INK2_INTER {
                let o = r * INK2_INTER + i;
                if want[o] != got[o] {
                    diff += 1;
                    let (g, u) = (inp[r * INK2_STRIDE + i], inp[r * INK2_STRIDE + INK2_INTER + i]);
                    if bf16_is_nan(g) || bf16_is_nan(u) {
                        diff_nan_in += 1;
                    }
                }
            }
        }
        for v in &got {
            fnv64(&mut hash, &v.to_le_bytes());
        }
        println!("INK2-ACTBF-DIFF rows={rows} diff={diff}");
        if diff > 0 && diff == diff_nan_in {
            println!("NAN-PAYLOAD-DIFF rows={rows} n={diff}");
            nan_payload_only = true;
        }
        total_diff += diff;
        shapes += 1;
    }
    println!("INK2-ACTBF-SHAPES n={shapes}");
    println!("INK2-ACTBF-HASH {hash:016x}");
    // Blindness control: flip one gate mantissa bit (row 0, column 5) of the cand input.
    {
        let rows = 8usize;
        let inp = actbf_input(rows, 0xAC7B ^ rows as u64);
        let want = actbf_ref(&gpu, &up(&gpu, &inp), rows);
        let mut flipped = inp.clone();
        flipped[5] ^= 0x0040;
        let got = actbf_cand(&gpu, &up(&gpu, &flipped), rows);
        let ctl = want.iter().zip(&got).filter(|(a, b)| a != b).count();
        println!("INK2-ACTBF-CONTROL diff={ctl}");
        assert!(ctl > 0, "blindness control: a flipped gate bit left the output unchanged");
    }
    assert!(!nan_payload_only, "diff confined to NaN-in lanes (NAN-PAYLOAD-DIFF): contract decision for plan");
    assert_eq!(total_diff, 0, "gated_act_bf16io differs from the widen + f32 + narrow chain");
    assert_eq!(shapes, 6);
}

#[laiath_test_macros::laiath_test(
    wl="ALL", suite="CI,Nightly", tier="T2", status="active", needs_gpu="inference",
    model="model-agnostic", feature="M3-batching", exe="none", api="none",
    judgment="deterministic-assert",
)]
#[test]
fn inkling2_gated_act_bf16io_args() {
    let gpu = GpuDevice::init().expect("GPU init");
    let rows = 8usize;
    let (inter, stride) = (INK2_INTER, INK2_STRIDE);
    // One allocation: gate_up [8][2304] u16, then 8 x 1152 u16 for dst.
    let buf = up(&gpu, &vec![0x3F80u16; rows * stride + rows * inter]);
    let base = buf.as_mut_ptr();
    let (g, u) = (base as *const u16, unsafe { base.add(inter) } as *const u16);
    let dsep = up(&gpu, &vec![0u16; rows * inter]);
    let call = |g: *const u16, u: *const u16, d: *mut u16, inter: i32, stride: i32| unsafe {
        ew::laiath_esimd_gated_act_bf16io(g, u, d, rows as i32, inter, stride, ew::GATED_ACT_SITU, SITU_GATE_CAP, SITU_UP_CAP)
    };
    let (i, s) = (inter as i32, stride as i32);
    let cases: [(&str, i32, i32); 5] = [
        ("in_stride 2308", call(g, u, dsep.as_mut_ptr(), i, 2308), -4),
        ("inter 1148", call(g, u, dsep.as_mut_ptr(), 1148, s), -4),
        ("dst inside the gate span", call(g, u, unsafe { base.add(16) }, i, s), -4),
        ("dst right after the up span (u16 span bound)", call(g, u, unsafe { base.add(rows * stride) }, i, s), 0),
        ("production call", call(g, u, dsep.as_mut_ptr(), i, s), 0),
    ];
    gpu.sync();
    let mut ok = 0usize;
    for (name, got, want) in cases.iter() {
        println!("  bf16io args {name}: rc={got} want={want}");
        if got == want {
            ok += 1;
        }
    }
    println!("INK2-ACTBF-ARGS rows={} ok={ok}", cases.len());
    assert_eq!(ok, cases.len(), "gated_act_bf16io argument checks");
}

#[cfg(test)]
mod __laiath_dump {
    laiath_test_meta::dump_meta_test!();
}
