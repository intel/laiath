// Copyright (C) 2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0

//! KD6 (task 12-08-inkling-2-mini-enable-s1-quality, design
//! `.laiath/tasks/12-08-inkling-2-mini-enable-s1-quality/kd/KD6-design.md`): correctness ULT for
//! `laiath_inkling2_l2clip_scale_f32` (per-head L2 clip, pre-norm scale, per-token log tau).
//!
//! Host reference: a verbatim copy of `inkling2_loop/attention.rs:25` `l2_clip` and `:36`
//! `log_tau` (laiath-engine-base is not a dependency of this crate).
//!   1. the three Inkling-2 shapes (q 24x128 scale, k 8x128 no scale, rel_states 24x16 scale)
//!      x n_tokens {1, 3, 37, 512} x tau {null, log_tau} for q and rel, tau null only for k
//!      (k always gets a null tau: KD6-request.md:15), rows alternating above / below the
//!      threshold: per element |err| <= 1e-5*|want| + 1e-6, per-case cosine >= 0.9999;
//!   2. below threshold (no scale, no tau): out bit-equal to x;
//!   3. above threshold: ||out|| == threshold (rel 1e-5), and with tau ||out|| == threshold*tau;
//!   4. scale before the clip: a zero scale channel is exactly 0 and the norm is taken over the
//!      scaled row (control: clip-then-scale gives a different row);
//!   5. tau: tau = 1 is bit-equal to tau null; tau non-null equals (tau-null out) * tau[t] bit-exact;
//!   6. n_tokens invariance: rows of an n=512 launch bit-equal to n=1 launches;
//!   7. in place (out == x) bit-equal to out of place;
//!   8. bad calls return -1.
//!
//! Run:
//! ```cmd
//! cd laiath && cargo test -p laiath-kernels --features sycl --release \
//!   --test gpu_inkling2_l2clip_ult -- --test-threads=1 --nocapture
//! ```

#![cfg(feature = "sycl")]

use laiath_kernels::elementwise::laiath_inkling2_l2clip_scale_f32 as l2clip;
use laiath_kernels::gpu::{DeviceBuffer, GpuDevice};

const QK_CLIP: f32 = 22.627;
const REL_CLIP: f32 = 8.0;
const ALPHA: f32 = 0.1;
const FLOOR: usize = 8192;

/// Copy of `inkling2_loop/attention.rs:25`.
fn l2_clip(x: &[f32], scale: Option<&[f32]>, threshold: f32) -> Vec<f32> {
    let scaled: Vec<f32> = match scale {
        Some(s) => x.iter().zip(s).map(|(a, b)| a * b).collect(),
        None => x.to_vec(),
    };
    let norm = scaled.iter().map(|v| v * v).sum::<f32>().sqrt();
    let f = (threshold / (norm + 1e-6)).min(1.0);
    scaled.iter().map(|v| v * f).collect()
}

/// Copy of `inkling2_loop/attention.rs:36`.
fn log_tau(pos: usize, alpha: f32, floor: usize) -> f32 {
    1.0 + alpha * (((pos + 1) as f32) / floor as f32).max(1.0).ln()
}

/// splitmix64 -> [-1, 1).
fn prand(seed: u64, i: usize) -> f32 {
    let mut z = seed.wrapping_add((i as u64).wrapping_mul(0x9E37_79B9_7F4A_7C15));
    z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
    z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
    z ^= z >> 31;
    ((z >> 40) as f32 / 8_388_608.0) - 1.0
}

fn up(gpu: &GpuDevice, v: &[f32]) -> DeviceBuffer<f32> {
    let b = gpu.alloc::<f32>(v.len().max(1)).expect("alloc");
    b.copy_from_host(v).expect("h2d");
    b
}

fn down(b: &DeviceBuffer<f32>, n: usize) -> Vec<f32> {
    let mut out = vec![0f32; n];
    b.copy_to_host(&mut out).expect("d2h");
    out
}

fn bits(v: &[f32]) -> Vec<u32> {
    v.iter().map(|x| x.to_bits()).collect()
}

fn norm(v: &[f32]) -> f64 {
    v.iter().map(|&a| a as f64 * a as f64).sum::<f64>().sqrt()
}

#[derive(Clone, Copy)]
struct Shape {
    name: &'static str,
    heads: usize,
    dim: usize,
    scaled: bool,
    thr: f32,
    /// Engine passes a non-null tau for this shape (q, rel on global applications); k never.
    tau: bool,
}

const SHAPES: [Shape; 3] = [
    Shape { name: "q 24x128 scale", heads: 24, dim: 128, scaled: true, thr: QK_CLIP, tau: true },
    Shape { name: "k 8x128", heads: 8, dim: 128, scaled: false, thr: QK_CLIP, tau: false },
    Shape { name: "rel 24x16 scale", heads: 24, dim: 16, scaled: true, thr: REL_CLIP, tau: true },
];

/// Rows alternate amplitudes: even rows well above the threshold (norm ~ 3x thr), odd rows
/// well below (norm ~ 0.3x thr), every 5th row near the threshold.
fn gen_x(sh: &Shape, n: usize, seed: u64) -> Vec<f32> {
    let mut x = Vec::with_capacity(n * sh.heads * sh.dim);
    for r in 0..n * sh.heads {
        let rms_target = match r % 5 {
            4 => 1.0,
            _ if r % 2 == 0 => 3.0,
            _ => 0.3,
        } * sh.thr / (sh.dim as f32 / 3.0).sqrt(); // E[u^2] = 1/3 for u ~ U(-1,1)
        for c in 0..sh.dim {
            x.push(prand(seed, r * sh.dim + c) * rms_target);
        }
    }
    x
}

fn gen_scale(sh: &Shape, seed: u64) -> Vec<f32> {
    (0..sh.heads * sh.dim).map(|i| 0.5 + 0.5 * (prand(seed ^ 0x5CA1E, i) + 1.0)).collect()
}

fn gen_tau(n: usize, pos0: usize) -> Vec<f32> {
    (0..n).map(|t| log_tau(pos0 + t * 997, ALPHA, FLOOR)).collect()
}

fn reference(sh: &Shape, x: &[f32], scale: Option<&[f32]>, tau: Option<&[f32]>, n: usize) -> Vec<f32> {
    let mut out = Vec::with_capacity(x.len());
    for t in 0..n {
        for h in 0..sh.heads {
            let o = (t * sh.heads + h) * sh.dim;
            let s = scale.map(|s| &s[h * sh.dim..(h + 1) * sh.dim]);
            let y = l2_clip(&x[o..o + sh.dim], s, sh.thr);
            let tv = tau.map_or(1.0, |tt| tt[t]);
            out.extend(y.iter().map(|v| v * tv));
        }
    }
    out
}

/// Runs the kernel out of place; returns the output.
#[allow(clippy::too_many_arguments)]
fn run(gpu: &GpuDevice, sh: &Shape, x: &[f32], scale: Option<&[f32]>, tau: Option<&[f32]>, thr: f32, n: usize) -> Vec<f32> {
    let dx = up(gpu, x);
    let d_out = up(gpu, &vec![f32::from_bits(0x7fc0_0001); x.len()]);
    let ds = scale.map(|s| up(gpu, s));
    let dt = tau.map(|t| up(gpu, t));
    let rc = unsafe {
        l2clip(dx.as_ptr(), d_out.as_mut_ptr(), ds.as_ref().map_or(std::ptr::null(), |b| b.as_ptr()),
               dt.as_ref().map_or(std::ptr::null(), |b| b.as_ptr()), thr, n as i32, sh.heads as i32, sh.dim as i32)
    };
    assert_eq!(rc, 0, "{}: rc={rc}", sh.name);
    gpu.sync();
    down(&d_out, x.len())
}

#[laiath_test_macros::laiath_test(
    wl="ALL", suite="CI,Nightly", tier="T2", status="active", needs_gpu="inference",
    model="model-agnostic", feature="M3-batching", exe="none", api="none",
    judgment="deterministic-assert",
)]
#[test]
fn test_inkling2_l2clip_vs_host_reference() {
    let gpu = GpuDevice::init().expect("GPU init");
    println!("Device: {}", gpu.device_name());
    let mut cases = 0;
    for sh in &SHAPES {
        for &n in &[1usize, 3, 37, 512] {
            for &with_tau in if sh.tau { &[false, true][..] } else { &[false][..] } {
                let seed = (n as u64) << 16 | sh.dim as u64 | (sh.heads as u64) << 8;
                let x = gen_x(sh, n, seed);
                let scale = sh.scaled.then(|| gen_scale(sh, seed));
                let tau = with_tau.then(|| gen_tau(n, 8190));
                let want = reference(sh, &x, scale.as_deref(), tau.as_deref(), n);
                let got = run(&gpu, sh, &x, scale.as_deref(), tau.as_deref(), sh.thr, n);
                let (mut dot, mut ng, mut nw) = (0f64, 0f64, 0f64);
                for (i, (&g, &w)) in got.iter().zip(&want).enumerate() {
                    assert!((g - w).abs() <= 1e-5 * w.abs() + 1e-6,
                            "{} n={n} tau={with_tau} i={i}: got {g} want {w}", sh.name);
                    dot += g as f64 * w as f64;
                    ng += g as f64 * g as f64;
                    nw += w as f64 * w as f64;
                }
                let cos = dot / (ng.sqrt() * nw.sqrt());
                assert!(cos >= 0.9999, "{} n={n} tau={with_tau}: cosine {cos}", sh.name);
                cases += 1;
            }
        }
    }
    println!("  vs host reference: {cases} cases PASS");
}

#[laiath_test_macros::laiath_test(
    wl="ALL", suite="CI,Nightly", tier="T2", status="active", needs_gpu="inference",
    model="model-agnostic", feature="M3-batching", exe="none", api="none",
    judgment="deterministic-assert",
)]
#[test]
fn test_inkling2_l2clip_threshold_rows() {
    let gpu = GpuDevice::init().expect("GPU init");
    for sh in &SHAPES {
        let n = 5usize;
        let rows = n * sh.heads;
        // Below: norm = 0.25 thr exactly-ish, no scale, no tau -> bit-equal to x.
        let below: Vec<f32> = (0..rows * sh.dim)
            .map(|i| prand(0xB0, i) * 0.25 * sh.thr / (sh.dim as f32).sqrt()).collect();
        let kshape = Shape { scaled: false, ..*sh };
        let got = run(&gpu, &kshape, &below, None, None, sh.thr, n);
        assert_eq!(bits(&got), bits(&below), "{}: below-threshold rows changed", sh.name);
        // Above: every row clipped to the threshold, and to thr*tau with tau.
        let above: Vec<f32> = (0..rows * sh.dim).map(|i| prand(0xA0, i) * 10.0 * sh.thr).collect();
        let tau = gen_tau(n, 3 * FLOOR);
        for &with_tau in if sh.tau { &[false, true][..] } else { &[false][..] } {
            let got = run(&gpu, &kshape, &above, None, with_tau.then_some(&tau[..]), sh.thr, n);
            for r in 0..rows {
                let want = sh.thr as f64 * if with_tau { tau[r / sh.heads] as f64 } else { 1.0 };
                let nr = norm(&got[r * sh.dim..(r + 1) * sh.dim]);
                assert!((nr - want).abs() <= 1e-5 * want, "{} tau={with_tau} row {r}: norm {nr} want {want}", sh.name);
            }
        }
    }
    println!("  above/below threshold: PASS");
}

#[laiath_test_macros::laiath_test(
    wl="ALL", suite="CI,Nightly", tier="T2", status="active", needs_gpu="inference",
    model="model-agnostic", feature="M3-batching", exe="none", api="none",
    judgment="deterministic-assert",
)]
#[test]
fn test_inkling2_l2clip_scale_before_clip() {
    let gpu = GpuDevice::init().expect("GPU init");
    for sh in SHAPES.iter().filter(|s| s.scaled) {
        let n = 2usize;
        let x: Vec<f32> = (0..n * sh.heads * sh.dim).map(|i| prand(0x5C, i) * 4.0 * sh.thr).collect();
        // Scale: 2 on even channels, 0 on odd channels.
        let scale: Vec<f32> = (0..sh.heads * sh.dim).map(|i| if i % 2 == 0 { 2.0 } else { 0.0 }).collect();
        let got = run(&gpu, sh, &x, Some(&scale), None, sh.thr, n);
        for r in 0..n * sh.heads {
            let row = &got[r * sh.dim..(r + 1) * sh.dim];
            assert!(row.iter().skip(1).step_by(2).all(|&v| v == 0.0), "{}: zero-scale channel nonzero", sh.name);
            let nr = norm(row);
            assert!((nr - sh.thr as f64).abs() <= 1e-5 * sh.thr as f64, "{} row {r}: norm {nr}", sh.name);
            // Control: clip-then-scale keeps the norm of the scaled even channels, not thr.
            let xr = &x[r * sh.dim..(r + 1) * sh.dim];
            let clip_first = l2_clip(xr, None, sh.thr);
            let wrong: Vec<f32> = clip_first.iter().zip(&scale[(r % sh.heads) * sh.dim..]).map(|(a, b)| a * b).collect();
            assert!((norm(&wrong) - nr).abs() > 1e-2 * nr, "{}: control does not separate the orders", sh.name);
        }
    }
    println!("  scale before clip: PASS");
}

#[laiath_test_macros::laiath_test(
    wl="ALL", suite="CI,Nightly", tier="T2", status="active", needs_gpu="inference",
    model="model-agnostic", feature="M3-batching", exe="none", api="none",
    judgment="deterministic-assert",
)]
#[test]
fn test_inkling2_l2clip_tau_null_vs_nonnull() {
    let gpu = GpuDevice::init().expect("GPU init");
    for sh in SHAPES.iter().filter(|s| s.tau) {
        let n = 37usize;
        let x = gen_x(sh, n, 0x7A);
        let scale = sh.scaled.then(|| gen_scale(sh, 0x7A));
        let base = run(&gpu, sh, &x, scale.as_deref(), None, sh.thr, n);
        let ones = vec![1.0f32; n];
        let with_ones = run(&gpu, sh, &x, scale.as_deref(), Some(&ones), sh.thr, n);
        assert_eq!(bits(&with_ones), bits(&base), "{}: tau=1 differs from tau null", sh.name);
        let tau = gen_tau(n, 2 * FLOOR);
        assert!(tau.iter().all(|&t| t > 1.0));
        let with_tau = run(&gpu, sh, &x, scale.as_deref(), Some(&tau), sh.thr, n);
        let want: Vec<f32> = base.iter().enumerate().map(|(i, v)| v * tau[i / (sh.heads * sh.dim)]).collect();
        assert_eq!(bits(&with_tau), bits(&want), "{}: tau out != (null out) * tau", sh.name);
    }
    println!("  tau null vs non-null: PASS");
}

#[laiath_test_macros::laiath_test(
    wl="ALL", suite="CI,Nightly", tier="T2", status="active", needs_gpu="inference",
    model="model-agnostic", feature="M3-batching", exe="none", api="none",
    judgment="deterministic-assert",
)]
#[test]
fn test_inkling2_l2clip_ntokens_invariance_and_inplace() {
    let gpu = GpuDevice::init().expect("GPU init");
    for sh in &SHAPES {
        let n = 512usize;
        let row = sh.heads * sh.dim;
        let x = gen_x(sh, n, 0x1A);
        let scale = sh.scaled.then(|| gen_scale(sh, 0x1A));
        let tau = sh.tau.then(|| gen_tau(n, 10_000));
        let whole = run(&gpu, sh, &x, scale.as_deref(), tau.as_deref(), sh.thr, n);
        for &t in &[0usize, 1, 255, 511] {
            let one = run(&gpu, sh, &x[t * row..(t + 1) * row], scale.as_deref(), tau.as_ref().map(|v| &v[t..t + 1]), sh.thr, 1);
            assert_eq!(bits(&one), bits(&whole[t * row..(t + 1) * row]), "{}: token {t} n=1 != n=512", sh.name);
        }
        // In place.
        let dx = up(&gpu, &x);
        let ds = scale.as_ref().map(|s| up(&gpu, s));
        let dt = tau.as_ref().map(|v| up(&gpu, v));
        let rc = unsafe {
            l2clip(dx.as_ptr(), dx.as_mut_ptr(), ds.as_ref().map_or(std::ptr::null(), |b| b.as_ptr()),
                   dt.as_ref().map_or(std::ptr::null(), |b| b.as_ptr()), sh.thr, n as i32, sh.heads as i32, sh.dim as i32)
        };
        assert_eq!(rc, 0);
        gpu.sync();
        assert_eq!(bits(&down(&dx, x.len())), bits(&whole), "{}: in place != out of place", sh.name);
    }
    println!("  n_tokens invariance + in place: PASS");
}

#[laiath_test_macros::laiath_test(
    wl="ALL", suite="CI,Nightly", tier="T2", status="active", needs_gpu="inference",
    model="model-agnostic", feature="M3-batching", exe="none", api="none",
    judgment="deterministic-assert",
)]
#[test]
fn test_inkling2_l2clip_rejects_bad_calls() {
    let gpu = GpuDevice::init().expect("GPU init");
    let n = 4usize;
    let x = up(&gpu, &vec![1.0f32; n * 8 * 128 + 64]);
    let o = up(&gpu, &vec![0.0f32; n * 8 * 128 + 64]);
    let (xp, op) = (x.as_ptr(), o.as_mut_ptr());
    let null = std::ptr::null();
    let call = |x: *const f32, o: *mut f32, s: *const f32, thr: f32, n: i32, h: i32, d: i32| unsafe {
        l2clip(x, o, s, null, thr, n, h, d)
    };
    assert_eq!(call(xp, op, null, QK_CLIP, n as i32, 8, 128), 0, "valid call");
    gpu.sync();
    assert_eq!(call(null, op, null, QK_CLIP, 4, 8, 128), -1, "x null");
    assert_eq!(call(xp, std::ptr::null_mut(), null, QK_CLIP, 4, 8, 128), -1, "out null");
    assert_eq!(call(xp, op, null, QK_CLIP, 0, 8, 128), -1, "n_tokens 0");
    assert_eq!(call(xp, op, null, QK_CLIP, 4, 0, 128), -1, "n_heads 0");
    for d in [0, 8, 24, 64, 256] {
        assert_eq!(call(xp, op, null, QK_CLIP, 4, 8, d), -1, "dim {d}");
    }
    assert_eq!(call(xp, op, null, 0.0, 4, 8, 128), -1, "threshold 0");
    assert_eq!(call(xp, op, null, -1.0, 4, 8, 128), -1, "threshold < 0");
    assert_eq!(call(xp, op, null, f32::NAN, 4, 8, 128), -1, "threshold NaN");
    assert_eq!(call(unsafe { xp.add(1) }, op, null, QK_CLIP, 4, 8, 128), -1, "x misaligned");
    assert_eq!(call(xp, unsafe { op.add(1) }, null, QK_CLIP, 4, 8, 128), -1, "out misaligned");
    assert_eq!(call(xp, op, unsafe { xp.add(1) }, QK_CLIP, 4, 8, 128), -1, "scale misaligned");
    assert_eq!(call(xp, unsafe { (xp as *mut f32).add(64) }, null, QK_CLIP, 4, 8, 128), -1, "partial overlap");
    println!("  bad calls -> -1: PASS");
}
