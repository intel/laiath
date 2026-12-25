// Copyright (C) 2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0

//! Integration test: `laiath_inkling2_short_conv_f32` (KD3, Inkling2 stateful
//! short causal conv; design `.laiath/tasks/12-08-inkling-2-mini-enable-s1-quality/kd3-design.md`).
//!
//! Bar: BIT-EXACT against a host oracle with the kernel's f32 op order
//! (taps j = 0..K-1 oldest first, then dynamic lags 0..K-1, residual, scale).
//! Coverage:
//!   * the three model shapes (C=1024 static, C=1024 dynamic H=8, C=2304
//!     static) x n_tokens {1,2,3,5,8,9,64,300}, nonzero initial state, the
//!     state addressed at a C-SLOT channel offset inside a 6656-wide row;
//!   * state columns outside [offset, offset+C) untouched;
//!   * chunked prefill and token-by-token decode equal one whole call, output
//!     and final state, bit for bit (the 2b-1 decode/prefill/chunked premise);
//!   * two identical calls give equal bytes (run-to-run determinism);
//!   * hand-checked tap orientation (j = K-1 is the current token, lag 0 is
//!     the current token) and the bad-parameter rejections.
//!
//! Run: cargo test -p laiath-kernels --features sycl --test gpu_inkling2_short_conv_test -- --nocapture --test-threads=1

#![cfg(feature = "sycl")]

use laiath_kernels::elementwise;
use laiath_kernels::gpu::GpuDevice;

const K: usize = 4;
const SLOT_ROW: usize = 6656; // C-SLOT conv channels per slot row

/// splitmix64 -> [-1, 1).
fn prand(seed: u64, i: usize) -> f32 {
    let mut z = seed.wrapping_add((i as u64).wrapping_mul(0x9E37_79B9_7F4A_7C15));
    z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
    z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
    z ^= z >> 31;
    ((z >> 40) as f32 / 8_388_608.0) - 1.0
}

/// Host oracle. `state` is `[K-1][c]` (row 0 oldest), updated in place.
fn oracle(
    x: &[f32], w: &[f32], dyn_taps: Option<&[f32]>, state: &mut [f32],
    n: usize, c: usize, heads: usize,
) -> Vec<f32> {
    let m = if dyn_taps.is_some() { 2.0f32 } else { 1.0f32 };
    let scale = 1.0f32 / (m * K as f32 + 1.0).sqrt();
    let xx = |t: isize, ch: usize, st: &[f32]| -> f32 {
        if t >= 0 { x[t as usize * c + ch] } else { st[((K as isize - 1) + t) as usize * c + ch] }
    };
    let mut out = vec![0f32; n * c];
    for t in 0..n {
        for ch in 0..c {
            let mut acc = 0f32;
            for j in 0..K {
                let p = t as isize - (K as isize - 1) + j as isize;
                let prod = w[ch * K + j] * xx(p, ch, state);
                acc += prod;
            }
            if let Some(d) = dyn_taps {
                let h = ch / (c / heads);
                for lag in 0..K {
                    let prod = d[(t * heads + h) * K + lag] * xx(t as isize - lag as isize, ch, state);
                    acc += prod;
                }
            }
            let sum = x[t * c + ch] + acc;
            out[t * c + ch] = sum * scale;
        }
    }
    // New state = last K-1 positions of [state | x].
    let mut ns = vec![0f32; (K - 1) * c];
    for r in 0..K - 1 {
        let p = n as isize - (K as isize - 1) + r as isize;
        for ch in 0..c {
            ns[r * c + ch] = xx(p, ch, state);
        }
    }
    state.copy_from_slice(&ns);
    out
}

/// One GPU call. `slot_state` is the full `[K-1][SLOT_ROW]` slot buffer,
/// updated from the device; the kernel sees it at channel `off`.
#[allow(clippy::too_many_arguments)]
fn gpu_call(
    gpu: &GpuDevice, x: &[f32], w: &[f32], dyn_taps: Option<&[f32]>,
    slot_state: &mut [f32], off: usize, n: usize, c: usize, heads: usize,
) -> Vec<f32> {
    let d_x = gpu.alloc::<f32>(x.len()).expect("alloc x");
    d_x.copy_from_host(x).expect("h2d x");
    let d_w = gpu.alloc::<f32>(w.len()).expect("alloc w");
    d_w.copy_from_host(w).expect("h2d w");
    let d_s = gpu.alloc::<f32>(slot_state.len()).expect("alloc state");
    d_s.copy_from_host(slot_state).expect("h2d state");
    let d_o = gpu.alloc::<f32>(n * c).expect("alloc out");
    let d_d = dyn_taps.map(|d| {
        let b = gpu.alloc::<f32>(d.len()).expect("alloc dyn");
        b.copy_from_host(d).expect("h2d dyn");
        b
    });
    let dptr = d_d.as_ref().map_or(std::ptr::null(), |b| b.as_ptr());
    let rc = unsafe {
        elementwise::laiath_inkling2_short_conv_f32(
            d_x.as_ptr(), d_w.as_ptr(), dptr, d_s.as_mut_ptr().add(off), SLOT_ROW as i32,
            d_o.as_mut_ptr(), n as i32, c as i32, heads as i32, K as i32)
    };
    assert_eq!(rc, 0, "kernel rc n={n} c={c}");
    let mut out = vec![0f32; n * c];
    d_o.copy_to_host(&mut out).expect("d2h out");
    d_s.copy_to_host(slot_state).expect("d2h state");
    out
}

struct Case { name: &'static str, c: usize, heads: usize, dynamic: bool, off: usize }

const CASES: [Case; 3] = [
    Case { name: "swa_k_static_c1024", c: 1024, heads: 0, dynamic: false, off: 0 },
    Case { name: "global_v_dyn_c1024_h8", c: 1024, heads: 8, dynamic: true, off: 1024 },
    Case { name: "ffn_post_static_c2304", c: 2304, heads: 0, dynamic: false, off: 4352 },
];

fn inputs(cs: &Case, n: usize, seed: u64) -> (Vec<f32>, Vec<f32>, Option<Vec<f32>>, Vec<f32>) {
    let x: Vec<f32> = (0..n * cs.c).map(|i| prand(seed ^ 0x11, i)).collect();
    let w: Vec<f32> = (0..cs.c * K).map(|i| prand(seed ^ 0x22, i) * 0.5).collect();
    let d = cs.dynamic.then(|| (0..n * cs.heads * K).map(|i| prand(seed ^ 0x33, i) * 0.5).collect());
    // Slot state: every column nonzero (sentinel outside the window).
    let s: Vec<f32> = (0..(K - 1) * SLOT_ROW).map(|i| prand(seed ^ 0x44, i)).collect();
    (x, w, d, s)
}

fn window(slot: &[f32], off: usize, c: usize) -> Vec<f32> {
    let mut v = Vec::with_capacity((K - 1) * c);
    for r in 0..K - 1 {
        v.extend_from_slice(&slot[r * SLOT_ROW + off..r * SLOT_ROW + off + c]);
    }
    v
}

fn bits(v: &[f32]) -> Vec<u32> { v.iter().map(|f| f.to_bits()).collect() }

fn assert_bits(name: &str, got: &[f32], want: &[f32]) {
    assert_eq!(got.len(), want.len(), "{name}: length");
    let bad: Vec<usize> = (0..got.len()).filter(|&i| got[i].to_bits() != want[i].to_bits()).collect();
    if let Some(&i) = bad.first() {
        panic!("{name}: {} mismatches, first at {i}: got {} want {}", bad.len(), got[i], want[i]);
    }
}

#[laiath_test_macros::laiath_test(
    wl="ALL", suite="CI,Nightly", tier="T2", status="active", needs_gpu="inference",
    model="model-agnostic", feature="M3-batching", exe="none", api="none",
    judgment="deterministic-assert",
)]
#[test]
fn test_inkling2_short_conv_vs_oracle() {
    let gpu = GpuDevice::init().expect("GPU init");
    println!("Device: {}", gpu.device_name());
    for cs in &CASES {
        for &n in &[1usize, 2, 3, 5, 8, 9, 64, 300] {
            let seed = (n as u64) << 20 | cs.c as u64 | (cs.dynamic as u64) << 40;
            let (x, w, d, slot0) = inputs(cs, n, seed);
            let mut ref_state = window(&slot0, cs.off, cs.c);
            let want = oracle(&x, &w, d.as_deref(), &mut ref_state, n, cs.c, cs.heads.max(1));

            let mut slot_a = slot0.clone();
            let got_a = gpu_call(&gpu, &x, &w, d.as_deref(), &mut slot_a, cs.off, n, cs.c, cs.heads);
            let tag = format!("{} n={n}", cs.name);
            assert_bits(&format!("{tag} out"), &got_a, &want);
            assert_bits(&format!("{tag} state"), &window(&slot_a, cs.off, cs.c), &ref_state);
            // Columns outside the window untouched.
            for r in 0..K - 1 {
                for col in 0..SLOT_ROW {
                    if col >= cs.off && col < cs.off + cs.c { continue; }
                    let i = r * SLOT_ROW + col;
                    assert_eq!(slot_a[i].to_bits(), slot0[i].to_bits(), "{tag}: state col {col} row {r} clobbered");
                }
            }
            // Run-to-run: an identical second call gives identical bytes.
            let mut slot_b = slot0.clone();
            let got_b = gpu_call(&gpu, &x, &w, d.as_deref(), &mut slot_b, cs.off, n, cs.c, cs.heads);
            assert_eq!(bits(&got_a), bits(&got_b), "{tag}: run-to-run out");
            assert_eq!(bits(&slot_a), bits(&slot_b), "{tag}: run-to-run state");
            println!("  {tag}: bit-exact, R2R equal");
        }
    }
}

#[laiath_test_macros::laiath_test(
    wl="ALL", suite="CI,Nightly", tier="T2", status="active", needs_gpu="inference",
    model="model-agnostic", feature="M3-batching", exe="none", api="none",
    judgment="deterministic-assert",
)]
#[test]
fn test_inkling2_short_conv_chunked_equals_whole() {
    let gpu = GpuDevice::init().expect("GPU init");
    let n = 300usize;
    // Chunk plans: prefill chunks crossing the TB=8 block and the fused /
    // two-launch boundary, and pure token-by-token decode.
    let plans: [Vec<usize>; 3] = [
        vec![1, 2, 7, 8, 9, 64, 1, 3, 100, 105],
        vec![256, 44],
        vec![1; 300],
    ];
    for cs in &CASES {
        let (x, w, d, slot0) = inputs(cs, n, 0xC0FFEE ^ cs.c as u64);
        let mut slot_whole = slot0.clone();
        let whole = gpu_call(&gpu, &x, &w, d.as_deref(), &mut slot_whole, cs.off, n, cs.c, cs.heads);
        for (pi, plan) in plans.iter().enumerate() {
            assert_eq!(plan.iter().sum::<usize>(), n);
            let mut slot = slot0.clone();
            let mut out = Vec::with_capacity(n * cs.c);
            let mut t0 = 0usize;
            for &len in plan {
                let xs = &x[t0 * cs.c..(t0 + len) * cs.c];
                let ds = d.as_ref().map(|v| &v[t0 * cs.heads * K..(t0 + len) * cs.heads * K]);
                out.extend(gpu_call(&gpu, xs, &w, ds, &mut slot, cs.off, len, cs.c, cs.heads));
                t0 += len;
            }
            let tag = format!("{} plan{pi}", cs.name);
            assert_bits(&format!("{tag} out"), &out, &whole);
            assert_eq!(bits(&slot), bits(&slot_whole), "{tag}: final state");
            println!("  {tag}: chunked == whole");
        }
    }
}

/// Tap orientation by hand, independent of the oracle.
#[laiath_test_macros::laiath_test(
    wl="ALL", suite="CI,Nightly", tier="T2", status="active", needs_gpu="inference",
    model="model-agnostic", feature="M3-batching", exe="none", api="none",
    judgment="deterministic-assert",
)]
#[test]
fn test_inkling2_short_conv_tap_orientation() {
    let gpu = GpuDevice::init().expect("GPU init");
    let c = 1usize;
    let x = [2.0f32, 3.0];
    // Slot state for c=1 at off 0: rows (oldest..newest) = 10, 20, 30.
    let mut slot = vec![0f32; (K - 1) * SLOT_ROW];
    slot[0] = 10.0; slot[SLOT_ROW] = 20.0; slot[2 * SLOT_ROW] = 30.0;
    let s5 = 1.0f32 / 5.0f32.sqrt();
    // w = [0,0,0,1]: current token only -> (x + x) / sqrt(5).
    let mut st = slot.clone();
    let o = gpu_call(&gpu, &x, &[0.0, 0.0, 0.0, 1.0], None, &mut st, 0, 2, c, 0);
    assert_eq!(o, vec![(2.0f32 + 2.0) * s5, (3.0f32 + 3.0) * s5]);
    assert_eq!([st[0], st[SLOT_ROW], st[2 * SLOT_ROW]], [30.0, 2.0, 3.0]);
    // w = [1,0,0,0]: t-3 -> state rows 0 then 1.
    let mut st = slot.clone();
    let o = gpu_call(&gpu, &x, &[1.0, 0.0, 0.0, 0.0], None, &mut st, 0, 2, c, 0);
    assert_eq!(o, vec![(2.0f32 + 10.0) * s5, (3.0f32 + 20.0) * s5]);
    // Dynamic, H=1, lag 1 only: t-1 -> state row 2 at t=0, x[0] at t=1.
    let s9 = 1.0f32 / 9.0f32.sqrt();
    let dyn_taps = [0.0f32, 1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0];
    let mut st = slot.clone();
    let o = gpu_call(&gpu, &x, &[0.0; 4], Some(&dyn_taps[..]), &mut st, 0, 2, c, 1);
    assert_eq!(o, vec![(2.0f32 + 30.0) * s9, (3.0f32 + 2.0) * s9]);
}

#[laiath_test_macros::laiath_test(
    wl="ALL", suite="CI,Nightly", tier="T2", status="active", needs_gpu="inference",
    model="model-agnostic", feature="M3-batching", exe="none", api="none",
    judgment="deterministic-assert",
)]
#[test]
fn test_inkling2_short_conv_rejects_bad_params() {
    let gpu = GpuDevice::init().expect("GPU init");
    let a = gpu.alloc::<f32>(SLOT_ROW * 4).expect("alloc");
    let b = gpu.alloc::<f32>(SLOT_ROW * 4).expect("alloc");
    let call = |x: *const f32, d: *const f32, out: *mut f32, stride: i32, n: i32, c: i32, h: i32, k: i32| unsafe {
        elementwise::laiath_inkling2_short_conv_f32(x, a.as_ptr(), d, a.as_mut_ptr(), stride, out, n, c, h, k)
    };
    let s = SLOT_ROW as i32;
    let nul = std::ptr::null();
    assert_eq!(call(b.as_ptr(), nul, b.as_mut_ptr(), s, 1, 8, 0, 4), -2, "out aliases x");
    assert_eq!(call(b.as_ptr(), nul, a.as_mut_ptr(), s, 1, 8, 0, 3), -2, "K != 4");
    assert_eq!(call(b.as_ptr(), nul, a.as_mut_ptr(), s, 0, 8, 0, 4), -2, "n_tokens 0");
    assert_eq!(call(b.as_ptr(), nul, a.as_mut_ptr(), s, 1, 0, 0, 4), -2, "channels 0");
    assert_eq!(call(b.as_ptr(), nul, a.as_mut_ptr(), 4, 1, 8, 0, 4), -2, "stride < channels");
    assert_eq!(call(b.as_ptr(), b.as_ptr(), a.as_mut_ptr(), s, 1, 12, 8, 4), -2, "C % H != 0");
    assert_eq!(call(b.as_ptr(), b.as_ptr(), a.as_mut_ptr(), s, 1, 8, 0, 4), -2, "dynamic with H=0");
}

#[cfg(test)]
mod __laiath_dump {
    laiath_test_meta::dump_meta_test!();
}
