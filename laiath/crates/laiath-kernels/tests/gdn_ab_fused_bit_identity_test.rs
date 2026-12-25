// Copyright (C) 2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0

//! BIT-IDENTITY GATE for the GDN alpha+beta projection fuse in
//! `sycl/gdn_matvec_f32w_ab_fused.cpp`.
//!
//! Baseline: `laiath_matvec_f32w_bf16io_m_ab` (element_wise_int4.cpp:1141).
//! At the Qwen3.8-27B-Dense production shape (nrows = n_v_heads = 48,
//! ncols = hidden_size = 5120) the baseline's ESIMD arm is UNREACHABLE
//! (`ncols % 2048 == 1024 != 0`), so it always takes the scalar sub-group
//! fallback and issues TWO `q.submit()`s.
//!
//! Variant under test:
//!
//!   V1 `..._m_ab_fused1` — single dispatch, scalar body copied verbatim.
//!      Asserted BIT-IDENTICAL (u16-for-u16) to the baseline, plus R2R x2.
//!      This is the gate: if it ever fails, the "only the group-id mapping
//!      changed" claim is false and the variant must not be wired in.
//!
//! M grid: {1, 2, 3, 4} — MTP draft runs m=1, MTP verify runs m=3; 2 and 4
//! bracket them. Plus m=64 to cover the batched-prefill call site
//! (layers/gdn.rs:1498) which passes seq_len directly.
//!
//! Shape grid: the real (48, 5120); (48, 3072) and (48, 1024), which also miss
//! the baseline's `ncols >= 2048 && ncols % 2048 == 0` ESIMD gate and so also
//! exercise the two-dispatch scalar fallback; a RAGGED nrows=47 to exercise
//! the `row_group % nrows` split with an odd divisor; (48, 4096); and
//! (32, 2048), the incumbent GDN model's real production shape
//! (n_v_heads = 32, hidden_size = 2048). The last two are the `ncols % 2048
//! == 0` shapes that hit V1's DELEGATION guard.
//!
//! IMPORTANT — bit-identity is asserted UNCONDITIONALLY, at every grid point,
//! including the `ncols % 2048 == 0` ones. It is not branch-aware, and must
//! not be made so. For those shapes V1 does not compute anything at all: it
//! delegates to `laiath_matvec_f32w_bf16io_m_ab` itself (the guard at
//! `sycl/gdn_matvec_f32w_ab_fused.cpp:102`), so its output IS the baseline's
//! own bytes and bit-identity is trivially true — which is exactly what makes
//! the assertion valuable there. It is the regression detector for "someone
//! deleted or broke the delegation guard", which would silently downgrade the
//! incumbent model's shipping ESIMD arm to the 16-lane scalar path and change
//! its accept-rate-critical rounding. A weaker ULP-only gate on those shapes
//! would NOT catch that.
//!
//! Verified empirically, not just argued: with the guard forced off, this test
//! FAILS at (48, 4096) m=2 (alpha 1/96 mismatched) and, restricted to the
//! incumbent shape alone, at (32, 2048) m=64 (beta 2/2048). Note the m
//! dependence — at (32, 2048) with m in {1, 2, 3, 4} the scalar and ESIMD
//! summation orders happen to round to the SAME bf16 for every output, so
//! detection at the incumbent shape rests on the large-m point. Do not drop
//! m=64 from the grid thinking it only covers batched prefill.
//!
//! Run:
//!   . <path-to>/oneapi_env.sh
//!   cargo test --release -p laiath-kernels --features sycl \
//!     --test gdn_ab_fused_bit_identity_test -- --nocapture --test-threads=1

#![cfg(feature = "sycl")]

use laiath_kernels::gpu::GpuDevice;

fn f32_to_bf16(x: f32) -> u16 { half::bf16::from_f32(x).to_bits() }
fn bf16_to_f32(x: u16) -> f32 { half::bf16::from_bits(x).to_f32() }

/// bf16 ULP distance treating the bit pattern as sign-magnitude.
fn bf16_ulp(a: u16, b: u16) -> u32 {
    let key = |v: u16| -> i32 {
        if v & 0x8000 != 0 { -((v & 0x7FFF) as i32) } else { v as i32 }
    };
    (key(a) - key(b)).unsigned_abs()
}

fn lcg(seed: &mut u64) -> u64 {
    *seed = seed.wrapping_mul(2862933555777941757).wrapping_add(3037000493);
    *seed
}

/// Weight/input magnitudes chosen to sit in the same range as real GDN
/// ssm_alpha / ssm_beta rows: small f32 weights, O(1) bf16 activations, so
/// the f32 accumulator lands in a normal (non-denormal, non-saturating)
/// range where reassociation differences are actually visible rather than
/// masked by flush-to-zero.
fn make_weights(nrows: usize, ncols: usize, seed: u64) -> Vec<f32> {
    let mut s = seed;
    (0..nrows * ncols)
        .map(|_| ((lcg(&mut s) >> 40) as f32 / 8_388_608.0 - 1.0) * 0.05)
        .collect()
}

fn make_input(m: usize, ncols: usize, seed: u64) -> Vec<u16> {
    let mut s = seed;
    (0..m * ncols)
        .map(|_| f32_to_bf16(((lcg(&mut s) >> 40) as f32 / 8_388_608.0 - 1.0) * 2.0))
        .collect()
}

/// f64 reference dot product, rounded once to f32 then to bf16 — the same
/// final rounding both GPU paths perform, so any bf16 difference against this
/// is attributable to f32 accumulation error alone.
fn cpu_ref_bf16(w: &[f32], input: &[u16], nrows: usize, ncols: usize, m: usize) -> Vec<u16> {
    let mut out = vec![0u16; m * nrows];
    for t in 0..m {
        for r in 0..nrows {
            let mut acc = 0f64;
            for j in 0..ncols {
                acc += w[r * ncols + j] as f64 * bf16_to_f32(input[t * ncols + j]) as f64;
            }
            out[t * nrows + r] = f32_to_bf16(acc as f32);
        }
    }
    out
}

/// Max bf16-ULP error of `got` against `refv`.
fn max_ulp_vs_ref(got: &[u16], refv: &[u16]) -> u32 {
    got.iter().zip(refv.iter()).map(|(g, r)| bf16_ulp(*g, *r)).max().unwrap_or(0)
}

#[laiath_test_macros::laiath_test(
    wl="ALL", suite="Nightly", tier="T2", status="active", needs_gpu="inference",
    model="model-agnostic", feature="M3-batching", exe="none", api="none",
    judgment="deterministic-assert",
)]
#[test]
fn gdn_ab_fused_variants_vs_baseline() {
    let gpu = GpuDevice::init().expect("GPU init");

    // (nrows, ncols). (48, 5120) is the production Qwen3.8-27B shape; (32, 2048)
    // is the incumbent GDN model's production shape, which is the one V1's
    // `ncols % 2048 == 0` delegation guard exists to protect.
    let shapes: &[(usize, usize)] =
        &[(48, 5120), (48, 3072), (48, 1024), (47, 5120), (48, 4096), (32, 2048)];
    // 2009 and 4096: fused1 vs baseline at prefill row counts (S2 round 2).
    let ms: &[usize] = &[1, 2, 3, 4, 64, 2009, 4096];

    let mut points = 0usize;
    let mut global_worst_ulp = 0u32;

    for &(nrows, ncols) in shapes {
        let wa = make_weights(nrows, ncols, 0x1234_5678);
        let wb = make_weights(nrows, ncols, 0x9ABC_DEF0);
        let d_wa = gpu.alloc::<f32>(wa.len()).unwrap();
        d_wa.copy_from_host(&wa).unwrap();
        let d_wb = gpu.alloc::<f32>(wb.len()).unwrap();
        d_wb.copy_from_host(&wb).unwrap();

        for &m in ms {
            let input = make_input(m, ncols, 0x0F0F_1111);
            let d_in = gpu.alloc::<u16>(input.len()).unwrap();
            d_in.copy_from_host(&input).unwrap();
            let n_out = m * nrows;
            let ref_a = cpu_ref_bf16(&wa, &input, nrows, ncols, m);
            let ref_b = cpu_ref_bf16(&wb, &input, nrows, ncols, m);

            // ---------- baseline (two dispatches at ncols=5120) ----------
            let d_ba = gpu.alloc::<u16>(n_out).unwrap();
            let d_bb = gpu.alloc::<u16>(n_out).unwrap();
            unsafe {
                let rc = laiath_kernels::elementwise_q4_0::laiath_matvec_f32w_bf16io_m_ab(
                    d_wa.as_ptr(), d_wb.as_ptr(), d_in.as_ptr(),
                    d_ba.as_mut_ptr(), d_bb.as_mut_ptr(),
                    nrows as i32, ncols as i32, m as i32);
                assert_eq!(rc, 0, "({nrows},{ncols}) m={m}: baseline rc");
            }
            gpu.sync();
            let mut base_a = vec![0u16; n_out]; d_ba.copy_to_host(&mut base_a).unwrap();
            let mut base_b = vec![0u16; n_out]; d_bb.copy_to_host(&mut base_b).unwrap();
            assert!(base_a.iter().any(|&x| x != 0), "({nrows},{ncols}) m={m}: baseline alpha ALL ZERO");
            assert!(base_b.iter().any(|&x| x != 0), "({nrows},{ncols}) m={m}: baseline beta ALL ZERO");

            // ---------- V1: fused1, run twice (R2R) ----------
            let mut v1 = [(vec![0u16; n_out], vec![0u16; n_out]),
                          (vec![0u16; n_out], vec![0u16; n_out])];
            for run in 0..2 {
                let d_a = gpu.alloc::<u16>(n_out).unwrap();
                let d_b = gpu.alloc::<u16>(n_out).unwrap();
                unsafe {
                    let rc = laiath_kernels::elementwise_q4_0::laiath_matvec_f32w_bf16io_m_ab_fused1(
                        d_wa.as_ptr(), d_wb.as_ptr(), d_in.as_ptr(),
                        d_a.as_mut_ptr(), d_b.as_mut_ptr(),
                        nrows as i32, ncols as i32, m as i32);
                    assert_eq!(rc, 0, "({nrows},{ncols}) m={m} run={run}: fused1 rc");
                }
                gpu.sync();
                d_a.copy_to_host(&mut v1[run].0).unwrap();
                d_b.copy_to_host(&mut v1[run].1).unwrap();
            }
            let r2r = v1[0].0.iter().zip(v1[1].0.iter()).filter(|(a, b)| a != b).count()
                    + v1[0].1.iter().zip(v1[1].1.iter()).filter(|(a, b)| a != b).count();
            assert_eq!(r2r, 0,
                "({nrows},{ncols}) m={m}: fused1 NOT run-to-run deterministic ({r2r} diffs)");

            // STRICT bit-identity, unconditionally, at EVERY grid point.
            //
            // For shapes where the baseline takes its scalar fallback, V1
            // reproduces that arithmetic verbatim (pure index remap), so it
            // must match byte-for-byte.
            //
            // For `ncols >= 2048 && ncols % 2048 == 0` shapes — (48, 4096) and
            // the incumbent production (32, 2048) — V1 does not compute
            // anything: it DELEGATES to `laiath_matvec_f32w_bf16io_m_ab`
            // (gdn_matvec_f32w_ab_fused.cpp:102), so its output is literally
            // the baseline's own bytes. Bit-identity therefore holds there too,
            // and asserting it is what turns this test into a regression
            // detector for a deleted/broken delegation guard. Do NOT weaken
            // this to a ULP bound for those shapes: a ULP bound would happily
            // pass if V1 started answering (32, 2048) with the scalar path,
            // silently losing the incumbent's shipping ESIMD arm and changing
            // its accept-rate-critical rounding.
            assert!(v1[0].0.iter().chain(v1[0].1.iter())
                    .all(|&g| bf16_to_f32(g).is_finite()),
                "({nrows},{ncols}) m={m}: fused1 produced non-finite output");
            let mism_a = v1[0].0.iter().zip(base_a.iter()).filter(|(x, y)| x != y).count();
            let mism_b = v1[0].1.iter().zip(base_b.iter()).filter(|(x, y)| x != y).count();
            assert_eq!(mism_a + mism_b, 0,
                "({nrows},{ncols}) m={m}: fused1 NOT bit-identical to the baseline \
                 (alpha {mism_a}/{n_out}, beta {mism_b}/{n_out}) — for this shape V1 must \
                 be either a pure index remap of the baseline's scalar fallback or a \
                 straight delegation to the baseline itself; a mismatch means the \
                 `ncols % 2048 == 0` delegation guard was removed or the fuse changed \
                 the arithmetic");

            // Informational: how far the shipping baseline itself lands from an
            // f64 reference at this shape. Not a gate (V1 == baseline by the
            // assertion above, so any bound here would test the baseline, not
            // the fuse) — printed so an accuracy regression in the baseline is
            // still visible in the log.
            let b_ulp = max_ulp_vs_ref(&base_a, &ref_a).max(max_ulp_vs_ref(&base_b, &ref_b));
            global_worst_ulp = global_worst_ulp.max(b_ulp);
            let delegated = ncols >= 2048 && ncols % 2048 == 0;
            let v1_note = format!(
                "fused1 BIT-IDENTICAL{} (baseline ulpVsRef={b_ulp})",
                if delegated { " [via delegation guard]" } else { "" });

            println!("  [ab-fuse] nrows={nrows:3} ncols={ncols:5} m={m:3}: \
                      {v1_note} (x2 R2R)");
            points += 1;
        }
    }

    println!("[ab-fuse] {points} grid points PASS; global max bf16 ULP (baseline vs f64 ref) = {global_worst_ulp}");
    // 6 shapes x 7 m-values.
    assert_eq!(points, 42, "grid coverage regressed");
}

/// Perf probe at the exact production shape and cache footprint.
///
/// The decode loop calls this once per GDN layer, each layer with its OWN
/// alpha/beta weights, so the weights are cold every time. Benchmarking a
/// single 1.97 MB weight pair in a hot loop would sit entirely in cache and
/// understate the real cost, so NBUF weight pairs are rotated to reproduce
/// the real ~94 MB per-token GDN alpha/beta working set.
///
/// Reports device-visible wall time per call for baseline / V1. This is the
/// number the wiring decision should be made against.
#[laiath_test_macros::laiath_test(
    wl="ALL", suite="Nightly", tier="T2", status="active", needs_gpu="inference",
    model="model-agnostic", feature="M3-batching", exe="none", api="none",
    judgment="deterministic-assert",
)]
#[test]
fn bench_gdn_ab_variants_qwen38_production_shape() {
    let gpu = GpuDevice::init().expect("GPU init");
    let nrows = 48usize;   // n_v_heads
    let ncols = 5120usize; // hidden_size
    const NBUF: usize = 48; // ~= GDN layer count -> ~94 MB working set

    let input = make_input(4, ncols, 0x0F0F_1111);
    let d_in = gpu.alloc::<u16>(input.len()).unwrap();
    d_in.copy_from_host(&input).unwrap();

    let mut wa_bufs = Vec::with_capacity(NBUF);
    let mut wb_bufs = Vec::with_capacity(NBUF);
    for i in 0..NBUF {
        let wa = make_weights(nrows, ncols, 0x1000 + i as u64);
        let wb = make_weights(nrows, ncols, 0x9000 + i as u64);
        let da = gpu.alloc::<f32>(wa.len()).unwrap(); da.copy_from_host(&wa).unwrap();
        let db = gpu.alloc::<f32>(wb.len()).unwrap(); db.copy_from_host(&wb).unwrap();
        wa_bufs.push(da); wb_bufs.push(db);
    }

    let bytes_per_call = (2 * nrows * ncols * 4) as f64;

    for &m in &[1usize, 3usize] {
        let d_a = gpu.alloc::<u16>(m * nrows).unwrap();
        let d_b = gpu.alloc::<u16>(m * nrows).unwrap();
        let mut results = Vec::new();

        for (label, which) in [("baseline(2x submit)", 0), ("V1 fused1(1x submit)", 1)] {
            let call = |i: usize| unsafe {
                let (pa, pb) = (wa_bufs[i % NBUF].as_ptr(), wb_bufs[i % NBUF].as_ptr());
                let (oa, ob) = (d_a.as_mut_ptr(), d_b.as_mut_ptr());
                let (n, c, mm) = (nrows as i32, ncols as i32, m as i32);
                match which {
                    0 => laiath_kernels::elementwise_q4_0::laiath_matvec_f32w_bf16io_m_ab(
                            pa, pb, d_in.as_ptr(), oa, ob, n, c, mm),
                    _ => laiath_kernels::elementwise_q4_0::laiath_matvec_f32w_bf16io_m_ab_fused1(
                            pa, pb, d_in.as_ptr(), oa, ob, n, c, mm),
                }
            };
            for i in 0..NBUF { assert_eq!(call(i), 0, "{label} warmup rc"); }
            gpu.sync();

            const ITERS: usize = 20 * NBUF;
            let t0 = std::time::Instant::now();
            for i in 0..ITERS { assert_eq!(call(i), 0, "{label} rc"); }
            gpu.sync();
            let us = t0.elapsed().as_secs_f64() * 1e6 / ITERS as f64;
            let gbs = bytes_per_call / (us * 1e3);
            println!("  [ab-perf] m={m} {label:22}: {us:8.2} us/call  {gbs:6.1} GB/s");
            results.push(us);
        }
        println!("  [ab-perf] m={m} SPEEDUP vs baseline: V1 {:.2}x",
                 results[0] / results[1]);
    }
}

// ===========================================================================
// S2 perf round 2 (plan C-AB-PREFILL, case V47): the prefill-row entry
// `laiath_matvec_f32w_bf16io_m_ab_prefill` must be BYTE-IDENTICAL to fused1
// for every (nrows, ncols, m) fused1 accepts.
// ===========================================================================

#[path = "r2r_util.rs"]
mod r2r_util;

/// Token tile T of the new entry's register tile (gdn_matvec_f32w_ab_fused.cpp
/// `AB_PF_T`) and the m below which it calls fused1 itself (`AB_PF_MIN_M`).
/// Mirrored here so the grid hits the tile and threshold edges; if the .cpp
/// changes them, change these too.
const AB_PF_T: usize = 8;
const AB_PF_MIN_M: usize = 8;
const GUARD: usize = 256;
const SENT: u16 = 0xA5A5;

type AbFn = unsafe fn(*const f32, *const f32, *const u16, *mut u16, *mut u16, i32, i32, i32) -> i32;

/// One call of `f` into sentinel-guarded outputs (m*nrows + GUARD words, all
/// pre-filled 0xA5A5). Returns (alpha, beta) of full length incl. guards.
fn run_guarded(
    gpu: &GpuDevice, f: AbFn,
    d_wa: &laiath_kernels::gpu::DeviceBuffer<f32>, d_wb: &laiath_kernels::gpu::DeviceBuffer<f32>,
    d_in: &laiath_kernels::gpu::DeviceBuffer<u16>,
    nrows: usize, ncols: usize, m: usize,
) -> (Vec<u16>, Vec<u16>) {
    let n = m * nrows + GUARD;
    let sent = vec![SENT; n];
    let d_a = gpu.alloc::<u16>(n).unwrap();
    let d_b = gpu.alloc::<u16>(n).unwrap();
    d_a.copy_from_host(&sent).unwrap();
    d_b.copy_from_host(&sent).unwrap();
    gpu.sync();
    let rc = unsafe {
        f(d_wa.as_ptr(), d_wb.as_ptr(), d_in.as_ptr(), d_a.as_mut_ptr(), d_b.as_mut_ptr(),
          nrows as i32, ncols as i32, m as i32)
    };
    assert_eq!(rc, 0, "({nrows},{ncols}) m={m}: rc");
    gpu.sync();
    let mut a = vec![0u16; n];
    let mut b = vec![0u16; n];
    d_a.copy_to_host(&mut a).unwrap();
    d_b.copy_to_host(&mut b).unwrap();
    (a, b)
}

/// CPU emulation of fused1's per-output arithmetic (16 lanes, serial per-lane
/// accumulate, xor butterfly 8/4/2/1, lane 0, RNE) with or without FMA.
fn emulate_fused1(w: &[f32], x: &[u16], ncols: usize, fma: bool) -> u16 {
    let mut lanes = [0f32; 16];
    for (l, s) in lanes.iter_mut().enumerate() {
        let mut j = l;
        while j < ncols {
            let xv = bf16_to_f32(x[j]);
            *s = if fma { w[j].mul_add(xv, *s) } else { *s + w[j] * xv };
            j += 16;
        }
    }
    for off in [8usize, 4, 2, 1] {
        let prev = lanes;
        for l in 0..16 { lanes[l] = prev[l] + prev[l ^ off]; }
    }
    f32_to_bf16(lanes[0])
}

#[laiath_test_macros::laiath_test(
    wl="ALL", suite="Nightly", tier="T2", status="active", needs_gpu="inference",
    model="model-agnostic", feature="M3-batching", exe="none", api="none",
    judgment="deterministic-assert",
)]
#[test]
fn gdn_ab_prefill_vs_fused1_qwen38() {
    use laiath_kernels::elementwise_q4_0::{
        laiath_matvec_f32w_bf16io_m_ab_fused1 as fused1, laiath_matvec_f32w_bf16io_m_ab_prefill as prefill,
    };
    let gpu = GpuDevice::init().expect("GPU init");
    // The 6-shape grid of gdn_ab_fused_variants_vs_baseline plus (48, 1000)
    // (ncols not a multiple of 16 or 64). (48, 4096) and (32, 2048) delegate.
    let shapes: &[(usize, usize)] =
        &[(48, 5120), (48, 3072), (48, 1024), (47, 5120), (48, 1000), (48, 4096), (32, 2048)];
    let t = AB_PF_T;
    let mn = AB_PF_MIN_M;
    // Planned m set: the brief's list, the token-tile edges T-1, T, T+1, 2T+1,
    // and the tiled-path edges (threshold -1/0/+1, threshold + T + 1 = a
    // one-token tail tile, 2009 and 644 are ragged tails of T too).
    let mut ms: Vec<usize> = vec![1, 2, 16, 49, 64, 256, 644, 2009, 4096,
                                  t - 1, t, t + 1, 2 * t + 1,
                                  mn - 1, mn, mn + 1, mn + t + 1];
    ms.sort_unstable();
    ms.dedup();
    let planned = shapes.len() * ms.len();

    let mut points = 0usize;
    let mut fma_note = String::from("fma=untested");
    for &(nrows, ncols) in shapes {
        let wa = make_weights(nrows, ncols, 0x1234_5678);
        let wb = make_weights(nrows, ncols, 0x9ABC_DEF0);
        let d_wa = gpu.alloc::<f32>(wa.len()).unwrap();
        d_wa.copy_from_host(&wa).unwrap();
        let d_wb = gpu.alloc::<f32>(wb.len()).unwrap();
        d_wb.copy_from_host(&wb).unwrap();
        let max_m = *ms.last().unwrap();
        let input = make_input(max_m, ncols, 0x0F0F_1111);
        let d_in = gpu.alloc::<u16>(input.len()).unwrap();
        d_in.copy_from_host(&input).unwrap();

        for &m in &ms {
            let n_out = m * nrows;
            let (fa, fb) = run_guarded(&gpu, fused1, &d_wa, &d_wb, &d_in, nrows, ncols, m);
            let (pa, pb) = run_guarded(&gpu, prefill, &d_wa, &d_wb, &d_in, nrows, ncols, m);
            for (name, v) in [("fused1 alpha", &fa), ("fused1 beta", &fb), ("prefill alpha", &pa), ("prefill beta", &pb)] {
                let bad = v[n_out..].iter().filter(|&&g| g != SENT).count();
                assert_eq!(bad, 0, "({nrows},{ncols}) m={m}: {name} wrote {bad} of {GUARD} guard words");
            }
            let mism = fa[..n_out].iter().zip(&pa[..n_out]).filter(|(x, y)| x != y).count()
                + fb[..n_out].iter().zip(&pb[..n_out]).filter(|(x, y)| x != y).count();
            assert_eq!(mism, 0, "({nrows},{ncols}) m={m}: prefill NOT bit-identical to fused1 ({mism} words)");
            assert!(fa[..n_out].iter().all(|&g| g != SENT) && fb[..n_out].iter().all(|&g| g != SENT),
                "({nrows},{ncols}) m={m}: fused1 left an output word unwritten");

            // FMA contraction of fused1's compiled loop, determined against
            // its GPU bytes at one non-delegated point (all 61824 outputs:
            // enough that the two forms round to a different bf16 somewhere).
            if (nrows, ncols, m) == (48, 5120, 644) {
                let (mut ok_fma, mut ok_mul) = (0usize, 0usize);
                for tok in 0..m {
                    let xr = &input[tok * ncols..(tok + 1) * ncols];
                    for r in 0..nrows {
                        for (w, got) in [(&wa, fa[tok * nrows + r]), (&wb, fb[tok * nrows + r])] {
                            let wr = &w[r * ncols..(r + 1) * ncols];
                            ok_fma += (emulate_fused1(wr, xr, ncols, true) == got) as usize;
                            ok_mul += (emulate_fused1(wr, xr, ncols, false) == got) as usize;
                        }
                    }
                }
                let tot = 2 * m * nrows;
                fma_note = format!("fma_match={ok_fma}/{tot} mul_add_match={ok_mul}/{tot}");
            }
            println!("  [ab-prefill] nrows={nrows:3} ncols={ncols:5} m={m:4}: BIT-IDENTICAL to fused1, guards intact");
            points += 1;
        }
    }

    // Second input seed at the production shape and the largest m.
    let (nrows, ncols, m) = (48usize, 5120usize, 4096usize);
    let wa = make_weights(nrows, ncols, 0x0BAD_F00D);
    let wb = make_weights(nrows, ncols, 0x0DEA_DBEE);
    let d_wa = gpu.alloc::<f32>(wa.len()).unwrap();
    d_wa.copy_from_host(&wa).unwrap();
    let d_wb = gpu.alloc::<f32>(wb.len()).unwrap();
    d_wb.copy_from_host(&wb).unwrap();
    let input = make_input(m, ncols, 0x5EED_0002);
    let d_in = gpu.alloc::<u16>(input.len()).unwrap();
    d_in.copy_from_host(&input).unwrap();
    let (fa, fb) = run_guarded(&gpu, fused1, &d_wa, &d_wb, &d_in, nrows, ncols, m);
    let (pa, pb) = run_guarded(&gpu, prefill, &d_wa, &d_wb, &d_in, nrows, ncols, m);
    let seed2 = fa.iter().zip(&pa).filter(|(x, y)| x != y).count()
        + fb.iter().zip(&pb).filter(|(x, y)| x != y).count();

    println!("[ab-prefill] {points} grid points PASS shapes={} seed2_mismatches={seed2} {fma_note}", shapes.len());
    assert_eq!(seed2, 0, "second seed at (48,5120) m=4096: {seed2} mismatching words");
    assert_eq!(points, planned, "grid coverage regressed");
}

#[laiath_test_macros::laiath_test(
    wl="ALL", suite="Nightly", tier="T2", status="active", needs_gpu="inference",
    model="model-agnostic", feature="M3-batching", exe="none", api="none",
    judgment="deterministic-assert",
)]
#[test]
fn gdn_ab_prefill_r2r_qwen38() {
    let gpu = GpuDevice::init().expect("GPU init");
    let (nrows, ncols) = (48usize, 5120usize);
    let wa = make_weights(nrows, ncols, 0x1234_5678);
    let wb = make_weights(nrows, ncols, 0x9ABC_DEF0);
    let d_wa = gpu.alloc::<f32>(wa.len()).unwrap();
    d_wa.copy_from_host(&wa).unwrap();
    let d_wb = gpu.alloc::<f32>(wb.len()).unwrap();
    d_wb.copy_from_host(&wb).unwrap();
    let input = make_input(4096, ncols, 0x0F0F_1111);
    let d_in = gpu.alloc::<u16>(input.len()).unwrap();
    d_in.copy_from_host(&input).unwrap();
    for &m in &[4096usize, 2009] {
        let n_out = m * nrows;
        // Outputs allocated once and never re-zeroed between runs (r2r_util
        // residue invariant).
        let d_a = gpu.alloc::<u16>(n_out).unwrap();
        let d_b = gpu.alloc::<u16>(n_out).unwrap();
        r2r_util::assert_r2r_bitexact(2, || {
            let rc = unsafe {
                laiath_kernels::elementwise_q4_0::laiath_matvec_f32w_bf16io_m_ab_prefill(
                    d_wa.as_ptr(), d_wb.as_ptr(), d_in.as_ptr(), d_a.as_mut_ptr(), d_b.as_mut_ptr(),
                    nrows as i32, ncols as i32, m as i32)
            };
            assert_eq!(rc, 0, "m={m}: prefill rc");
            gpu.sync();
            let mut a = vec![0u16; n_out];
            let mut b = vec![0u16; n_out];
            d_a.copy_to_host(&mut a).unwrap();
            d_b.copy_to_host(&mut b).unwrap();
            a.iter().chain(b.iter()).flat_map(|w| w.to_le_bytes()).collect()
        });
    }
    println!("[ab-prefill-r2r] m=4096,2009 nrows=48 ncols=5120 runs=2 bytes_equal=1");
}

#[cfg(test)]
mod __laiath_dump {
    laiath_test_meta::dump_meta_test!();
}
