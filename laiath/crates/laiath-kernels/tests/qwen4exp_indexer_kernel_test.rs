// Copyright (C) 2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0

//! qwen4exp k-pool indexer + sparse paged GQA FA kernels vs a CPU (f64) reference
//! (task 11-10-qwen38-flash-next-iq2xs-s1-quality, plan.md s7 K6; design doc
//! LAIATH PR #1795, K6-indexer-sparse-fa.md).
//!
//! Reference semantics: llama.cpp src/models/qwen4exp.cpp:806-1005 (pinned 45c8ea83).
//! Geometry: idx_dim 128 x 4 heads, KPOOL 4, top_g 512 (top_k 2048), 24 q heads /
//! 2 kv heads x 256, page_size 64, fa_rank 1 of 2, permuted block table, context
//! 9001 tokens (2250 complete groups > 512: the sparse path).
//!
//! Gates: NaN guard first; raw keys bit-exact bf16 RNE; pooled keys cosine >=
//! 0.9999 and rel-L2 <= 6e-3 (bf16 storage); scores / attention cosine >= 0.9999;
//! selection exactly equal to the CPU rule (score desc, lower group first, then
//! ascending cells + tail); prefill/decode bit parity; run-to-run bit-exact (8 runs);
//! untouched pool halves / guard rows keep their sentinels; shape guards rc -4.
//!
//! Needs a GPU (fails at `GpuDevice::init` otherwise, never self-skips).
//! Run:
//!   cargo test -p laiath-kernels --features sycl --release \
//!     --test qwen4exp_indexer_kernel_test -- --test-threads=1 --nocapture

#![cfg(feature = "sycl")]

#[path = "r2r_util.rs"]
mod r2r_util;

use laiath_kernels::gpu::{DeviceBuffer, GpuDevice};
use laiath_kernels::qwen4exp_indexer::*;

const D: usize = 128;
const IH: usize = 4;
const TOP_G: usize = 512;
const NH: usize = 24;
const NKV: usize = 2;
const HD: usize = 256;
const KV_STRIDE: usize = NKV * HD;
const PAGE: usize = 64;
const N_RANKS: usize = 2;
const FA_RANK: usize = 1;
const CTX: usize = 9001;
const N_ROT: i32 = 64;
const FREQ_BASE: f32 = 1.0e7;
const EPS: f32 = 1.0e-6;
const R2R_RUNS: usize = 8;
const SENT: u16 = 0x7FC1;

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
    fn f32s(&mut self, n: usize, s: f32) -> Vec<f32> { (0..n).map(|_| self.unit() * s).collect() }
}

fn bf16_bits(v: f32) -> u16 {
    let u = v.to_bits();
    ((u + 0x7FFF + ((u >> 16) & 1)) >> 16) as u16
}
fn bf16_val(b: u16) -> f32 { f32::from_bits((b as u32) << 16) }

fn n_blocks() -> usize { CTX.div_ceil(PAGE) + 3 }

/// Permuted block table (session-local page -> pool block).
fn block_table() -> Vec<i32> {
    let nb = n_blocks();
    (0..nb).map(|i| ((i * 37 + 11) % nb) as i32).collect()
}

fn row(bt: &[i32], pos: usize) -> usize {
    (FA_RANK * n_blocks() + bt[pos / PAGE] as usize) * PAGE + pos % PAGE
}

fn rope_neox(x: &mut [f64], pos: usize) {
    let half = N_ROT as usize / 2;
    for i in 0..half {
        let th = pos as f64 * (FREQ_BASE as f64).powf(-2.0 * i as f64 / N_ROT as f64);
        let (s, c) = th.sin_cos();
        let (x0, x1) = (x[i], x[i + half]);
        x[i] = x0 * c - x1 * s;
        x[i + half] = x0 * s + x1 * c;
    }
}

fn rms_norm(x: &mut [f64], w: &[f32]) {
    let ss: f64 = x.iter().map(|v| v * v).sum::<f64>() / x.len() as f64;
    let r = 1.0 / (ss + EPS as f64).sqrt();
    for (v, &wi) in x.iter_mut().zip(w) { *v *= r * wi as f64; }
}

/// (worst rel-L2, worst cosine) over rows of width `w`; asserts the gates.
fn check_rows(tag: &str, gpu: &[f32], refv: &[f64], w: usize, rel_tol: f64, cos_tol: f64) {
    let nan = gpu.iter().filter(|v| !v.is_finite()).count();
    assert_eq!(nan, 0, "{tag}: {nan} non-finite outputs");
    let (mut worst_rel, mut worst_cos) = (0f64, 1f64);
    for (ri, (g, r)) in gpu.chunks(w).zip(refv.chunks(w)).enumerate() {
        let (mut e2, mut r2, mut g2, mut gr) = (0f64, 0f64, 0f64, 0f64);
        for i in 0..w {
            let gi = g[i] as f64;
            e2 += (gi - r[i]) * (gi - r[i]);
            r2 += r[i] * r[i];
            g2 += gi * gi;
            gr += gi * r[i];
        }
        let rel = (e2 / r2.max(1e-30)).sqrt();
        let cos = if r2 == 0.0 && g2 == 0.0 { 1.0 } else { gr / (g2.sqrt() * r2.sqrt()).max(1e-30) };
        worst_rel = worst_rel.max(rel);
        worst_cos = worst_cos.min(cos);
        assert!(rel <= rel_tol, "{tag}: row {ri} rel-L2 {rel:.3e} > {rel_tol:.0e}");
        assert!(cos >= cos_tol, "{tag}: row {ri} cosine {cos:.7} < {cos_tol}");
    }
    println!("  {tag}: worst rel-L2 {worst_rel:.3e} worst cosine {worst_cos:.8}");
}

/// CPU selection rule for the token at `pos`: top min(n_vis, top_g) groups by
/// (score desc, group asc), ascending, expanded to cells, then the tail cells.
fn cpu_select(sc: &[f32], pos: usize, top_g: usize) -> Vec<i32> {
    let n_vis = (pos + 1) / KPOOL;
    let mut g: Vec<usize> = (0..n_vis).collect();
    if n_vis > top_g {
        g.sort_by(|&a, &b| sc[b].partial_cmp(&sc[a]).unwrap().then(a.cmp(&b)));
        g.truncate(top_g);
        g.sort();
    }
    let mut out: Vec<i32> = g.iter().flat_map(|&x| (0..KPOOL).map(move |i| (KPOOL * x + i) as i32)).collect();
    for i in 0..(pos + 1) % KPOOL { out.push((KPOOL * n_vis + i) as i32); }
    out
}

fn bytes<T: Copy>(v: &[T]) -> Vec<u8> {
    let n = std::mem::size_of_val(v);
    unsafe { std::slice::from_raw_parts(v.as_ptr() as *const u8, n) }.to_vec()
}

fn to_host<T: Copy + Default>(b: &DeviceBuffer<T>, n: usize) -> Vec<T> {
    let mut h = vec![T::default(); n];
    b.copy_to_host(&mut h).unwrap();
    h
}

#[laiath_test_macros::laiath_test(
    wl="ALL", suite="CI", tier="T2", status="active", needs_gpu="inference",
    model="model-agnostic", feature="M4-sparse-attn", exe="none", api="none",
    judgment="deterministic-assert",
)]
#[test]
fn qwen4exp_idx_pool_score_select_pipeline_vs_cpu() {
    let gpu = GpuDevice::init().expect("GPU init");
    println!("Device: {}", gpu.device_name());
    let mut rng = Rng::new(4);
    let bt = block_table();
    let nb = n_blocks();
    let pool_rows = N_RANKS * nb * PAGE;

    // Raw keys with a per-dim bias (so pooled means are not ~0), norm weights in [0.5, 1.5].
    let bias = rng.f32s(D, 0.5);
    let mut k_raw = rng.f32s(CTX * D, 1.0);
    for (i, v) in k_raw.iter_mut().enumerate() { *v += bias[i % D]; }
    let k_norm: Vec<f32> = (0..D).map(|_| 1.0 + 0.5 * rng.unit()).collect();
    let q_norm: Vec<f32> = (0..D).map(|_| 1.0 + 0.5 * rng.unit()).collect();

    let d_bt = gpu.alloc::<i32>(bt.len()).unwrap();
    d_bt.copy_from_host(&bt).unwrap();
    let d_pool = gpu.alloc::<u16>(pool_rows * IDX_ROW).unwrap();
    d_pool.copy_from_host(&vec![SENT; pool_rows * IDX_ROW]).unwrap();
    let d_kraw = gpu.alloc::<f32>(CTX * D).unwrap();
    d_kraw.copy_from_host(&k_raw).unwrap();
    let d_knorm = gpu.alloc::<f32>(D).unwrap();
    d_knorm.copy_from_host(&k_norm).unwrap();
    let d_qnorm = gpu.alloc::<f32>(D).unwrap();
    d_qnorm.copy_from_host(&q_norm).unwrap();

    // Mixed prefill / decode writes: 4093 | 8 x 1 | 1901 | 2999 = 9001 positions.
    let mut calls: Vec<(usize, usize)> = vec![(0, 4093)];
    for p in 4093..4101 { calls.push((p, 1)); }
    calls.push((4101, 1901));
    calls.push((6002, 2999));
    for &(p0, m) in &calls {
        let rc = unsafe {
            laiath_qwen4exp_idx_kwrite_pool_m(
                d_pool.as_mut_ptr(), d_bt.as_ptr(), FA_RANK as i32, nb as i32, PAGE as i32,
                p0 as i32, m as i32, d_kraw.as_ptr().add(p0 * D), d_knorm.as_ptr(), N_ROT, FREQ_BASE, EPS)
        };
        assert_eq!(rc, 0, "kwrite_pool rc at {p0}+{m}");
    }
    let pool = to_host(&d_pool, pool_rows * IDX_ROW);

    // Raw keys bit-exact; pooled half only in rows 4g+3 of complete groups.
    let n_groups = CTX / KPOOL;
    let mut gpu_pooled = vec![0f32; n_groups * D];
    let mut ref_pooled = vec![0f64; n_groups * D];
    for pos in 0..CTX {
        let r = row(&bt, pos) * IDX_ROW;
        for i in 0..D { assert_eq!(pool[r + i], bf16_bits(k_raw[pos * D + i]), "raw key pos {pos} dim {i}"); }
        let complete = pos % KPOOL == 3;
        if !complete {
            assert!(pool[r + D..r + IDX_ROW].iter().all(|&v| v == SENT), "pooled half written at pos {pos}");
        }
    }
    for g in 0..n_groups {
        let r = row(&bt, KPOOL * g + 3) * IDX_ROW + D;
        let mut x = vec![0f64; D];
        for mbr in 0..KPOOL {
            let rr = row(&bt, KPOOL * g + mbr) * IDX_ROW;
            for i in 0..D { x[i] += bf16_val(pool[rr + i]) as f64; }
        }
        for v in x.iter_mut() { *v /= KPOOL as f64; }
        rms_norm(&mut x, &k_norm);
        rope_neox(&mut x, KPOOL * g);
        ref_pooled[g * D..(g + 1) * D].copy_from_slice(&x);
        for i in 0..D { gpu_pooled[g * D + i] = bf16_val(pool[r + i]); }
    }
    check_rows("pooled keys (2250 groups)", &gpu_pooled, &ref_pooled, D, 6e-3, 0.9999);
    // Unused rank-0 rows untouched.
    assert!(pool[..nb * PAGE * IDX_ROW].iter().all(|&v| v == SENT), "rank-0 rows written");

    // Query prep + scores + selection for decode (m 1 at the last position) and prefill (m 37).
    let ld_s = n_groups + 1;
    let ld_sel = sel_stride(TOP_G);
    for &(p0, m) in &[(CTX - 1, 1usize), (CTX - 37, 37usize), (2040, 24usize), (0, 9usize)] {
        let q_in = rng.f32s(m * IH * D, 1.0);
        let d_q = gpu.alloc::<f32>(m * IH * D).unwrap();
        d_q.copy_from_host(&q_in).unwrap();
        let rc = unsafe { laiath_qwen4exp_idx_q_prep_m(d_q.as_mut_ptr(), d_qnorm.as_ptr(), p0 as i32, m as i32, N_ROT, FREQ_BASE, EPS) };
        assert_eq!(rc, 0, "q_prep rc");
        let q_gpu = to_host(&d_q, m * IH * D);
        let mut q_ref = vec![0f64; m * IH * D];
        for t in 0..m {
            for h in 0..IH {
                let o = (t * IH + h) * D;
                let mut x: Vec<f64> = q_in[o..o + D].iter().map(|&v| v as f64).collect();
                rms_norm(&mut x, &q_norm);
                rope_neox(&mut x, p0 + t);
                q_ref[o..o + D].copy_from_slice(&x);
            }
        }
        check_rows(&format!("q_prep p0={p0} m={m}"), &q_gpu, &q_ref, D, 3e-3, 0.99999);

        let d_sc = gpu.alloc::<f32>(m * ld_s).unwrap();
        let rc = unsafe {
            laiath_qwen4exp_idx_score_m(d_q.as_ptr(), d_pool.as_ptr(), d_bt.as_ptr(), FA_RANK as i32, nb as i32,
                PAGE as i32, p0 as i32, m as i32, d_sc.as_mut_ptr(), ld_s as i32)
        };
        assert_eq!(rc, 0, "score rc");
        let sc = to_host(&d_sc, m * ld_s);
        let mut worst = 0f64;
        for t in 0..m {
            let n_vis = (p0 + t + 1) / KPOOL;
            for g in 0..n_vis {
                let mut s = 0f64;
                for h in 0..IH {
                    let d: f64 = (0..D).map(|i| q_gpu[(t * IH + h) * D + i] as f64 * gpu_pooled[g * D + i] as f64).sum();
                    s += d.max(0.0);
                }
                s /= (D as f64).sqrt();
                let e = (sc[t * ld_s + g] as f64 - s).abs() / (s.abs() + 1e-3);
                worst = worst.max(e);
                assert!(sc[t * ld_s + g].is_finite() && e <= 1e-4, "score t={t} g={g} gpu {} ref {s}", sc[t * ld_s + g]);
            }
        }
        println!("  scores p0={p0} m={m}: worst rel err {worst:.3e}");

        let d_sel = gpu.alloc::<i32>(m * ld_sel).unwrap();
        let run_sel = || {
            let rc = unsafe { laiath_qwen4exp_idx_select_m(d_sc.as_ptr(), ld_s as i32, p0 as i32, m as i32, TOP_G as i32, d_sel.as_mut_ptr(), ld_sel as i32) };
            assert_eq!(rc, 0, "select rc");
            to_host(&d_sel, m * ld_sel)
        };
        let sel = run_sel();
        for t in 0..m {
            let pos = p0 + t;
            let want = cpu_select(&sc[t * ld_s..(t + 1) * ld_s], pos, TOP_G);
            assert_eq!(want.len(), n_sel(pos, TOP_G));
            assert_eq!(&sel[t * ld_sel..t * ld_sel + want.len()], &want[..], "selection t={t} pos={pos}");
        }
        let last = p0 + m - 1;
        println!("  select p0={p0} m={m}: groups_total={} n_sel(last)={} ({} path)",
            (last + 1).div_ceil(KPOOL), n_sel(last, TOP_G), if (last + 1) / KPOOL > TOP_G { "sparse" } else { "all-groups" });
        r2r_util::assert_r2r_bitexact(R2R_RUNS, || {
            let ns: Vec<usize> = (0..m).map(|t| n_sel(p0 + t, TOP_G)).collect();
            let s = run_sel();
            let v: Vec<i32> = (0..m).flat_map(|t| s[t * ld_sel..t * ld_sel + ns[t]].to_vec()).collect();
            bytes(&v)
        });
    }

    // Shape guards.
    let rc1 = unsafe { laiath_qwen4exp_idx_kwrite_pool_m(d_pool.as_mut_ptr(), d_bt.as_ptr(), 1, nb as i32, 62, 0, 1, d_kraw.as_ptr(), d_knorm.as_ptr(), N_ROT, FREQ_BASE, EPS) };
    let rc2 = unsafe { laiath_qwen4exp_idx_select_m(std::ptr::null(), 4, 0, 1, TOP_G as i32, std::ptr::null_mut(), 100) };
    let rc3 = unsafe { laiath_qwen4exp_idx_score_m(std::ptr::null(), d_pool.as_ptr(), d_bt.as_ptr(), 1, nb as i32, PAGE as i32, 100, 1, std::ptr::null_mut(), 3) };
    assert_eq!((rc1, rc2, rc3), (-4, -4, -4), "shape guard rc");
    println!("*** PASS qwen4exp idx pool/score/select ***");
}

#[laiath_test_macros::laiath_test(
    wl="ALL", suite="CI", tier="T2", status="active", needs_gpu="inference",
    model="model-agnostic", feature="M4-sparse-attn", exe="none", api="none",
    judgment="deterministic-assert",
)]
#[test]
fn qwen4exp_idx_select_ties_and_boundaries() {
    let gpu = GpuDevice::init().expect("GPU init");
    let mut rng = Rng::new(17);
    // (pos_start, m, top_g, tie-heavy)
    for &(p0, m, top_g, ties) in &[
        (2040usize, 24usize, 512usize, false), (2040, 24, 512, true),
        (CTX - 31, 31, 512, false), (CTX - 31, 31, 512, true),
        (0, 40, 3, true), (60000, 3, 512, true), (60000, 3, 512, false),
    ] {
        let ld_s = (p0 + m) / KPOOL + 5;
        let sc: Vec<f32> = (0..m * ld_s).map(|_| {
            if ties { (rng.next() % 5) as f32 * 0.25 } else { rng.unit().abs() * 3.0 }
        }).collect();
        let ld_sel = sel_stride(top_g);
        let d_sc = gpu.alloc::<f32>(sc.len()).unwrap();
        d_sc.copy_from_host(&sc).unwrap();
        let d_sel = gpu.alloc::<i32>(m * ld_sel).unwrap();
        let run = || {
            let rc = unsafe { laiath_qwen4exp_idx_select_m(d_sc.as_ptr(), ld_s as i32, p0 as i32, m as i32, top_g as i32, d_sel.as_mut_ptr(), ld_sel as i32) };
            assert_eq!(rc, 0, "select rc");
            let s = to_host(&d_sel, m * ld_sel);
            (0..m).flat_map(|t| s[t * ld_sel..t * ld_sel + n_sel(p0 + t, top_g)].to_vec()).collect::<Vec<i32>>()
        };
        let got = run();
        let mut off = 0;
        for t in 0..m {
            let want = cpu_select(&sc[t * ld_s..(t + 1) * ld_s], p0 + t, top_g);
            assert_eq!(&got[off..off + want.len()], &want[..], "select p0={p0} t={t} top_g={top_g} ties={ties}");
            off += want.len();
        }
        r2r_util::assert_r2r_bitexact(R2R_RUNS, || bytes(&run()));
        println!("  select p0={p0} m={m} top_g={top_g} ties={ties}: exact, R2R ok");
    }
    println!("*** PASS qwen4exp idx select ***");
}

#[laiath_test_macros::laiath_test(
    wl="ALL", suite="CI", tier="T2", status="active", needs_gpu="inference",
    model="model-agnostic", feature="M4-sparse-attn", exe="none", api="none",
    judgment="deterministic-assert",
)]
#[test]
fn qwen4exp_sparse_fa_decode_prefill_vs_cpu() {
    let gpu = GpuDevice::init().expect("GPU init");
    let mut rng = Rng::new(23);
    let bt = block_table();
    let nb = n_blocks();
    let pool_rows = N_RANKS * nb * PAGE;
    // Random bf16 K/V for every position (rank-1 rows); exact bf16 values on both sides.
    let mut kp = vec![0u16; pool_rows * KV_STRIDE];
    let mut vp = vec![0u16; pool_rows * KV_STRIDE];
    for pos in 0..CTX {
        let r = row(&bt, pos) * KV_STRIDE;
        for i in 0..KV_STRIDE {
            kp[r + i] = bf16_bits(rng.unit());
            vp[r + i] = bf16_bits(rng.unit());
        }
    }
    let d_bt = gpu.alloc::<i32>(bt.len()).unwrap();
    d_bt.copy_from_host(&bt).unwrap();
    let d_k = gpu.alloc::<u16>(kp.len()).unwrap();
    d_k.copy_from_host(&kp).unwrap();
    let d_v = gpu.alloc::<u16>(vp.len()).unwrap();
    d_v.copy_from_host(&vp).unwrap();
    let scale = 1.0 / (HD as f32).sqrt();
    let ld_sel = sel_stride(TOP_G);
    let n_groups_max = CTX / KPOOL + 1;

    let mut decode_cache: Vec<(usize, Vec<f32>)> = Vec::new();
    for &(p0, m) in &[(0usize, 1usize), (3, 1), (5, 1), (2050, 1), (CTX - 1, 1), (CTX - 37, 37), (0, 19), (2030, 30)] {
        // Scores -> CPU selection (isolates the FA kernel from the select kernel).
        let sc: Vec<f32> = (0..m * n_groups_max).map(|_| rng.unit().abs()).collect();
        let mut sel = vec![-1i32; m * ld_sel];
        for t in 0..m {
            let s = cpu_select(&sc[t * n_groups_max..(t + 1) * n_groups_max], p0 + t, TOP_G);
            sel[t * ld_sel..t * ld_sel + s.len()].copy_from_slice(&s);
        }
        let q = rng.f32s(m * NH * HD, 4.0);
        let d_q = gpu.alloc::<f32>(q.len()).unwrap();
        d_q.copy_from_host(&q).unwrap();
        let d_sel = gpu.alloc::<i32>(sel.len()).unwrap();
        d_sel.copy_from_host(&sel).unwrap();
        // One guard row past m keeps its sentinel.
        let d_out = gpu.alloc::<f32>((m + 1) * NH * HD).unwrap();
        let sentinel = f32::from_bits(0x7F80_00A5);
        d_out.copy_from_host(&vec![sentinel; (m + 1) * NH * HD]).unwrap();
        let (na, nm) = sparse_fa_scratch_floats(m, NH, TOP_G);
        let d_pa = gpu.alloc::<f32>(na).unwrap();
        let d_pm = gpu.alloc::<f32>(nm).unwrap();
        let run = || {
            let rc = unsafe {
                laiath_qwen4exp_sparse_fa_m(d_q.as_ptr(), d_k.as_ptr(), d_v.as_ptr(), d_bt.as_ptr(),
                    FA_RANK as i32, nb as i32, PAGE as i32, KV_STRIDE as i32, d_sel.as_ptr(), ld_sel as i32,
                    p0 as i32, m as i32, TOP_G as i32, NH as i32, NKV as i32, scale,
                    d_out.as_mut_ptr(), d_pa.as_mut_ptr(), d_pm.as_mut_ptr())
            };
            assert_eq!(rc, 0, "sparse_fa rc");
            to_host(&d_out, (m + 1) * NH * HD)
        };
        let out = run();
        assert!(out[m * NH * HD..].iter().all(|v| v.to_bits() == sentinel.to_bits()), "sparse_fa wrote past m");
        let mut refv = vec![0f64; m * NH * HD];
        for t in 0..m {
            let ns = n_sel(p0 + t, TOP_G);
            let cells = &sel[t * ld_sel..t * ld_sel + ns];
            for h in 0..NH {
                let kvh = h / (NH / NKV);
                let qh = &q[(t * NH + h) * HD..(t * NH + h + 1) * HD];
                let s: Vec<f64> = cells.iter().map(|&c| {
                    let r = row(&bt, c as usize) * KV_STRIDE + kvh * HD;
                    (0..HD).map(|i| qh[i] as f64 * bf16_val(kp[r + i]) as f64).sum::<f64>() * scale as f64
                }).collect();
                let mx = s.iter().cloned().fold(f64::NEG_INFINITY, f64::max);
                let w: Vec<f64> = s.iter().map(|v| (v - mx).exp()).collect();
                let l: f64 = w.iter().sum();
                let o = &mut refv[(t * NH + h) * HD..(t * NH + h + 1) * HD];
                for (j, &c) in cells.iter().enumerate() {
                    let r = row(&bt, c as usize) * KV_STRIDE + kvh * HD;
                    for i in 0..HD { o[i] += w[j] / l * bf16_val(vp[r + i]) as f64; }
                }
            }
        }
        check_rows(&format!("sparse_fa p0={p0} m={m} n_sel(last)={}", n_sel(p0 + m - 1, TOP_G)),
            &out[..m * NH * HD], &refv, HD, 2e-3, 0.9999);
        r2r_util::assert_r2r_bitexact(R2R_RUNS, || bytes(&run()[..m * NH * HD]));
        if m == 1 { decode_cache.push((p0, out[..NH * HD].to_vec())); }

        // Prefill/decode bit parity: token t of the m-call == the m 1 call at p0 + t (same q, sel).
        if m > 1 {
            for &t in &[0usize, m / 2, m - 1] {
                let d_q1 = gpu.alloc::<f32>(NH * HD).unwrap();
                d_q1.copy_from_host(&q[t * NH * HD..(t + 1) * NH * HD]).unwrap();
                let d_s1 = gpu.alloc::<i32>(ld_sel).unwrap();
                d_s1.copy_from_host(&sel[t * ld_sel..(t + 1) * ld_sel]).unwrap();
                let d_o1 = gpu.alloc::<f32>(NH * HD).unwrap();
                let (na1, nm1) = sparse_fa_scratch_floats(1, NH, TOP_G);
                let d_pa1 = gpu.alloc::<f32>(na1).unwrap();
                let d_pm1 = gpu.alloc::<f32>(nm1).unwrap();
                let rc = unsafe {
                    laiath_qwen4exp_sparse_fa_m(d_q1.as_ptr(), d_k.as_ptr(), d_v.as_ptr(), d_bt.as_ptr(),
                        FA_RANK as i32, nb as i32, PAGE as i32, KV_STRIDE as i32, d_s1.as_ptr(), ld_sel as i32,
                        (p0 + t) as i32, 1, TOP_G as i32, NH as i32, NKV as i32, scale,
                        d_o1.as_mut_ptr(), d_pa1.as_mut_ptr(), d_pm1.as_mut_ptr())
                };
                assert_eq!(rc, 0, "decode parity rc");
                let o1 = to_host(&d_o1, NH * HD);
                assert_eq!(bytes(&o1), bytes(&out[t * NH * HD..(t + 1) * NH * HD]), "prefill/decode parity p0={p0} t={t}");
            }
            println!("  prefill/decode bit parity p0={p0} m={m}: ok");
        }
    }
    assert_eq!(decode_cache.len(), 5);

    // Shape guards: n_heads != 12 * n_kv, ld_sel too small.
    let z = std::ptr::null_mut::<f32>();
    let rc1 = unsafe { laiath_qwen4exp_sparse_fa_m(z, d_k.as_ptr(), d_v.as_ptr(), d_bt.as_ptr(), 1, nb as i32, PAGE as i32, KV_STRIDE as i32, std::ptr::null(), ld_sel as i32, 0, 1, TOP_G as i32, 16, 2, scale, z, z, z) };
    let rc2 = unsafe { laiath_qwen4exp_sparse_fa_m(z, d_k.as_ptr(), d_v.as_ptr(), d_bt.as_ptr(), 1, nb as i32, PAGE as i32, KV_STRIDE as i32, std::ptr::null(), 100, 0, 1, TOP_G as i32, NH as i32, NKV as i32, scale, z, z, z) };
    assert_eq!((rc1, rc2), (-4, -4), "shape guard rc");
    println!("*** PASS qwen4exp sparse fa ***");
}
