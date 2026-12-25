// Copyright (C) 2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0

//! ULT for the MiniCPM5 decode perf round-7 kernel changes (task
//! 11-24-minicpm5-15b-a25b-enable-s1-perf):
//!   * `laiath_esimd_dequant_matvec_q6_k_soa_aosparity` ->
//!     `submit_q6k_soa_m1_ksplit` (esimd_dequant_matvec.cpp) for 2048 x 512
//!     (shared-expert down, KS=1) and 256 x 2048 (attn_v, KS=2);
//!   * `laiath_esimd_gqa_attention_bf16_kv_decode_multiq_v2_lgrf_paged` HD=128
//!     phase 2 -> `submit_multiq_phase2_split_lgrf` (sdp_decode_multiq_v2_lgrf.cpp);
//!     its correctness gates are `gpu_fa_decode_minicpm5_parity` (cossim vs the
//!     scalar oracle, seq_q bit-parity) and `gpu_r2r_determinism_test`; this file
//!     only times that entry.
//!
//! Q6_K checks, over the gated shapes and neighbour shapes that keep the old
//! paths (Q4_K shapes are regression rows of the unchanged Q4_K paths): error
//! vs a CPU f64 oracle of the dequantised GEMV (bounded by the worst-case f32
//! summation error), bit-exact output across repeated launches into a dirty
//! output buffer, no write past `nrows`, and us/call with the weights rotated
//! over >= 128 MB so every call reads them from DRAM.
//!
//! Run: cargo test -p laiath-kernels --features sycl --release //!        --test decode_small_r7_ult -- --nocapture --test-threads=1

#![cfg(feature = "sycl")]

use laiath_kernels::dequant;
use laiath_kernels::gpu::{DeviceBuffer, GpuDevice};
use std::time::Instant;

const QK_K: usize = 256;

struct Lcg(u64);
impl Lcg {
    fn next_u64(&mut self) -> u64 {
        self.0 = self.0.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
        self.0
    }
    fn f(&mut self, lo: f32, hi: f32) -> f32 {
        let u = ((self.next_u64() >> 11) as f64) / ((1u64 << 53) as f64);
        lo + ((hi - lo) as f64 * u) as f32
    }
    fn bytes(&mut self, n: usize) -> Vec<u8> {
        (0..n).map(|_| (self.next_u64() >> 33) as u8).collect()
    }
    /// Positive normal f16 in [2^-8, 2^-3): little-endian bits.
    fn f16(&mut self) -> [u8; 2] {
        let e = 7 + (self.next_u64() >> 40) % 5;          // biased exponent 7..11
        let m = (self.next_u64() >> 30) & 0x3FF;
        (((e << 10) | m) as u16).to_le_bytes()
    }
}

fn f16_val(b: &[u8]) -> f64 {
    let h = u16::from_le_bytes([b[0], b[1]]);
    let e = ((h >> 10) & 0x1F) as i32;
    let m = (h & 0x3FF) as f64;
    assert!(e > 0 && e < 31 && h & 0x8000 == 0);
    (1.0 + m / 1024.0) * 2f64.powi(e - 15)
}

fn up<T: Copy>(gpu: &GpuDevice, h: &[T]) -> DeviceBuffer<T> {
    let d = gpu.alloc::<T>(h.len()).expect("alloc");
    d.copy_from_host(h).expect("h2d");
    d
}

fn down<T: Copy + Default>(d: &DeviceBuffer<T>, n: usize) -> Vec<T> {
    let mut h = vec![T::default(); n];
    d.copy_to_host(&mut h).expect("d2h");
    h
}

// ---------------------------------------------------------------- Q4_K SOA
struct Q4k { d: Vec<u8>, dmin: Vec<u8>, sc: Vec<u8>, qs: Vec<u8> }

fn q4k_gen(rng: &mut Lcg, nblk: usize) -> Q4k {
    let mut d = Vec::with_capacity(nblk * 2);
    let mut dmin = Vec::with_capacity(nblk * 2);
    for _ in 0..nblk { d.extend_from_slice(&rng.f16()); dmin.extend_from_slice(&rng.f16()); }
    Q4k { d, dmin, sc: rng.bytes(nblk * 12), qs: rng.bytes(nblk * 128) }
}

/// (oracle, sum of |x| * (|d sc q| + |dmin m|)) per row, f64.
fn q4k_oracle(w: &Q4k, x: &[f32], nrows: usize, ncols: usize) -> (Vec<f64>, Vec<f64>) {
    let bpr = ncols / QK_K;
    let mut o = vec![0f64; nrows];
    let mut a = vec![0f64; nrows];
    for r in 0..nrows {
        for b in 0..bpr {
            let bi = r * bpr + b;
            let d = f16_val(&w.d[bi * 2..]);
            let dm = f16_val(&w.dmin[bi * 2..]);
            let s = &w.sc[bi * 12..bi * 12 + 12];
            let q = &w.qs[bi * 128..bi * 128 + 128];
            let scm = |j: usize| -> (f64, f64) {
                if j < 4 { ((s[j] & 63) as f64, (s[j + 4] & 63) as f64) } else {
                    (((s[j + 4] & 0xF) | ((s[j - 4] >> 6) << 4)) as f64,
                     ((s[j + 4] >> 4) | ((s[j] >> 6) << 4)) as f64)
                }
            };
            for c in 0..4 {
                let (s1, m1) = scm(2 * c);
                let (s2, m2) = scm(2 * c + 1);
                for l in 0..32 {
                    let qb = q[c * 32 + l];
                    let xl = x[b * QK_K + c * 64 + l] as f64;
                    let xh = x[b * QK_K + c * 64 + 32 + l] as f64;
                    let tl = d * s1 * (qb & 0xF) as f64;
                    let th = d * s2 * (qb >> 4) as f64;
                    o[r] += (tl - dm * m1) * xl + (th - dm * m2) * xh;
                    a[r] += xl.abs() * (tl.abs() + (dm * m1).abs()) + xh.abs() * (th.abs() + (dm * m2).abs());
                }
            }
        }
    }
    (o, a)
}

// ---------------------------------------------------------------- Q6_K SOA
struct Q6k { ql: Vec<u8>, qh: Vec<u8>, sc: Vec<u8>, d: Vec<u8> }

fn q6k_gen(rng: &mut Lcg, nblk: usize) -> Q6k {
    let mut d = Vec::with_capacity(nblk * 2);
    for _ in 0..nblk { d.extend_from_slice(&rng.f16()); }
    Q6k { ql: rng.bytes(nblk * 128), qh: rng.bytes(nblk * 64), sc: rng.bytes(nblk * 16), d }
}

fn q6k_oracle(w: &Q6k, x: &[f32], nrows: usize, ncols: usize) -> (Vec<f64>, Vec<f64>) {
    let bpr = ncols / QK_K;
    let mut o = vec![0f64; nrows];
    let mut a = vec![0f64; nrows];
    for r in 0..nrows {
        for b in 0..bpr {
            let bi = r * bpr + b;
            let d = f16_val(&w.d[bi * 2..]);
            let ql = &w.ql[bi * 128..];
            let qh = &w.qh[bi * 64..];
            let sc = &w.sc[bi * 16..];
            for n in 0..2 {
                for l in 0..32 {
                    let is = l / 16;
                    let lo = ql[n * 64 + l];
                    let hi = ql[n * 64 + 32 + l];
                    let h = qh[n * 32 + l];
                    let q = [
                        ((lo & 0xF) | ((h & 3) << 4)) as i32 - 32,
                        ((hi & 0xF) | (((h >> 2) & 3) << 4)) as i32 - 32,
                        ((lo >> 4) | (((h >> 4) & 3) << 4)) as i32 - 32,
                        ((hi >> 4) | (((h >> 6) & 3) << 4)) as i32 - 32,
                    ];
                    for t in 0..4 {
                        let s = sc[n * 8 + is + 2 * t] as i8 as f64;
                        let wv = d * s * q[t] as f64;
                        let xv = x[b * QK_K + n * 128 + t * 32 + l] as f64;
                        o[r] += wv * xv;
                        a[r] += (wv * xv).abs();
                    }
                }
            }
        }
    }
    (o, a)
}

const GUARD: usize = 16;

fn check(tag: &str, y: &[f32], o: &[f64], a: &[f64], nrows: usize, ncols: usize) -> f64 {
    let mut worst_rel = 0f64;
    for r in 0..nrows {
        let e = (y[r] as f64 - o[r]).abs();
        // Worst-case f32 error of an ncols-term dot product whose terms each
        // carry <= 4 f32 roundings (scale product, fma, dequant), any order.
        let bound = (ncols as f64 + 4.0) * f32::EPSILON as f64 * a[r] + 1e-30;
        assert!(y[r].is_finite() && e <= bound,
            "{tag} {nrows}x{ncols} row {r}: got {} oracle {} err {e:.3e} bound {bound:.3e}", y[r], o[r]);
        worst_rel = worst_rel.max(e / a[r].max(1e-30));
    }
    worst_rel
}

/// Runs `launch` 4x into a dirty buffer, checks guard, R2R and the oracle.
fn run_case(gpu: &GpuDevice, tag: &str, nrows: usize, ncols: usize, o: &[f64], a: &[f64],
            launch: &dyn Fn(*mut f32) -> i32) {
    let sentinel = f32::from_bits(0x7FC0_1234);
    let d_y = up(gpu, &vec![sentinel; nrows + GUARD]);
    let mut first: Option<Vec<u32>> = None;
    for run in 0..4 {
        let rc = launch(d_y.as_mut_ptr());
        assert_eq!(rc, 0, "{tag} {nrows}x{ncols}: rc={rc}");
        gpu.sync();
        let y = down(&d_y, nrows + GUARD);
        for g in 0..GUARD {
            assert_eq!(y[nrows + g].to_bits(), sentinel.to_bits(), "{tag} {nrows}x{ncols}: write past nrows at +{g}");
        }
        let bits: Vec<u32> = y[..nrows].iter().map(|v| v.to_bits()).collect();
        match &first {
            None => first = Some(bits),
            Some(f) => assert_eq!(f, &bits, "{tag} {nrows}x{ncols}: run {run} differs from run 0"),
        }
        if run == 0 {
            let rel = check(tag, &y, o, a, nrows, ncols);
            println!("  {tag} {nrows}x{ncols}: max_err/sum|terms| {rel:.3e}");
        }
    }
}

#[laiath_test_macros::laiath_test(
    wl="ALL", suite="CI,Nightly", tier="T2", status="active", needs_gpu="inference",
    model="model-agnostic", feature="M3-batching", exe="none", api="none",
    judgment="deterministic-assert",
)]
#[test]
fn q6k_small_ksplit_match_f64_oracle() {
    let gpu = GpuDevice::init().expect("GPU init");
    let mut rng = Lcg(0x5EED_0701);
    // Q4_K regression rows (paths unchanged this round): one-row ESIMD kernel
    // 512x2048 / 256x2048 / 2048x512 / 4096x2048, scalar kernel 64x2048, 16x768.
    for &(nrows, ncols) in &[(512usize, 2048usize), (256, 2048), (2048, 512), (4096, 2048), (64, 2048), (16, 768)] {
        let nblk = nrows * ncols / QK_K;
        let w = q4k_gen(&mut rng, nblk);
        let x: Vec<f32> = (0..ncols).map(|_| rng.f(-2.0, 2.0)).collect();
        let (o, a) = q4k_oracle(&w, &x, nrows, ncols);
        let (dd, dm, ds, dq, dx) = (up(&gpu, &w.d), up(&gpu, &w.dmin), up(&gpu, &w.sc), up(&gpu, &w.qs), up(&gpu, &x));
        run_case(&gpu, "q4k", nrows, ncols, &o, &a, &|y| unsafe {
            dequant::laiath_dequant_matvec_q4_k_soa_aosparity(
                dd.as_ptr(), dm.as_ptr(), ds.as_ptr(), dq.as_ptr(), dx.as_ptr(), y, nrows as i32, ncols as i32)
        });
    }
    // Q6_K: gated shapes, then the 4-row aosparity kernel (2048x2048, 32x768).
    for &(nrows, ncols) in &[(2048usize, 512usize), (256, 2048), (2048, 2048), (32, 768)] {
        let nblk = nrows * ncols / QK_K;
        let w = q6k_gen(&mut rng, nblk);
        let x: Vec<f32> = (0..ncols).map(|_| rng.f(-2.0, 2.0)).collect();
        let (o, a) = q6k_oracle(&w, &x, nrows, ncols);
        let (dl, dh, ds, dd, dx) = (up(&gpu, &w.ql), up(&gpu, &w.qh), up(&gpu, &w.sc), up(&gpu, &w.d), up(&gpu, &x));
        run_case(&gpu, "q6k", nrows, ncols, &o, &a, &|y| unsafe {
            dequant::laiath_esimd_dequant_matvec_q6_k_soa_aosparity(
                dl.as_ptr(), dh.as_ptr(), ds.as_ptr(), dd.as_ptr(), dx.as_ptr(), y, nrows as i32, ncols as i32)
        });
    }
    println!("*** PASS q6k small K-split (and q4k regression rows) vs f64 oracle ***");
}

fn time_calls(gpu: &GpuDevice, call: &dyn Fn(usize)) -> f64 {
    for i in 0..20 { call(i); }
    gpu.sync();
    let iters = 1000;
    let mut best = f64::MAX;
    for _ in 0..3 {
        let t = Instant::now();
        for i in 0..iters { call(i); }
        gpu.sync();
        best = best.min(t.elapsed().as_secs_f64() * 1e6 / iters as f64);
    }
    best
}

#[laiath_test_macros::laiath_test(
    wl="ALL", suite="CI,Nightly", tier="T2", status="active", needs_gpu="inference",
    model="model-agnostic", feature="M3-batching", exe="none", api="none",
    judgment="deterministic-assert",
)]
#[test]
fn q6k_small_ksplit_timing() {
    let gpu = GpuDevice::init().expect("GPU init");
    let mut rng = Lcg(0x5EED_0702);
    for &(nrows, ncols) in &[(512usize, 2048usize), (256, 2048), (2048, 512)] {
        let nblk = nrows * ncols / QK_K;
        let wbytes = nblk * 144;
        let copies = ((128usize << 20) / wbytes).max(2);
        let w = q4k_gen(&mut rng, nblk * copies);
        let x: Vec<f32> = (0..ncols).map(|_| rng.f(-1.0, 1.0)).collect();
        let (dd, dm, ds, dq, dx) = (up(&gpu, &w.d), up(&gpu, &w.dmin), up(&gpu, &w.sc), up(&gpu, &w.qs), up(&gpu, &x));
        let d_y = gpu.alloc::<f32>(nrows).expect("alloc y");
        let us = time_calls(&gpu, &|i| unsafe {
            let o = (i % copies) * nblk;
            let rc = dequant::laiath_dequant_matvec_q4_k_soa_aosparity(
                dd.as_ptr().add(o * 2), dm.as_ptr().add(o * 2), ds.as_ptr().add(o * 12), dq.as_ptr().add(o * 128),
                dx.as_ptr(), d_y.as_mut_ptr(), nrows as i32, ncols as i32);
            assert_eq!(rc, 0);
        });
        println!("  q4k {nrows}x{ncols}: {us:.2} us/call ({copies} copies, {:.1} GB/s)", wbytes as f64 / (us * 1e3));
    }
    for &(nrows, ncols) in &[(2048usize, 512usize), (256, 2048)] {
        let nblk = nrows * ncols / QK_K;
        let wbytes = nblk * 210;
        let copies = ((128usize << 20) / wbytes).max(2);
        let w = q6k_gen(&mut rng, nblk * copies);
        let x: Vec<f32> = (0..ncols).map(|_| rng.f(-1.0, 1.0)).collect();
        let (dl, dh, ds, dd, dx) = (up(&gpu, &w.ql), up(&gpu, &w.qh), up(&gpu, &w.sc), up(&gpu, &w.d), up(&gpu, &x));
        let d_y = gpu.alloc::<f32>(nrows).expect("alloc y");
        let us = time_calls(&gpu, &|i| unsafe {
            let o = (i % copies) * nblk;
            let rc = dequant::laiath_esimd_dequant_matvec_q6_k_soa_aosparity(
                dl.as_ptr().add(o * 128), dh.as_ptr().add(o * 64), ds.as_ptr().add(o * 16), dd.as_ptr().add(o * 2),
                dx.as_ptr(), d_y.as_mut_ptr(), nrows as i32, ncols as i32);
            assert_eq!(rc, 0);
        });
        println!("  q6k {nrows}x{ncols}: {us:.2} us/call ({copies} copies, {:.1} GB/s)", wbytes as f64 / (us * 1e3));
    }
}

/// Times the MiniCPM5 FA decode entry (phase 1 + phase 2) at L=8192, cs=256,
/// seq_q=1, with K/V rotated over 16 layer-sized pools (phase 1 reads DRAM).
#[laiath_test_macros::laiath_test(
    wl="ALL", suite="CI,Nightly", tier="T2", status="active", needs_gpu="inference",
    model="model-agnostic", feature="M3-batching", exe="none", api="none",
    judgment="deterministic-assert",
)]
#[test]
fn minicpm5_fa_decode_timing() {
    use laiath_kernels::attention;
    const HQ: usize = 32;
    const HKV: usize = 2;
    const HD: usize = 128;
    const PAGE: usize = 64;
    const LAYERS: usize = 16;
    let gpu = GpuDevice::init().expect("GPU init");
    let mut rng = Lcg(0x5EED_0703);
    for &(attend_len, cs) in &[(8192usize, 256i32), (2048, 128)] {
        let n_pages = attend_len.div_ceil(PAGE);
        let pool = n_pages * PAGE * HKV * HD;
        let kv: Vec<u16> = (0..pool * LAYERS)
            .map(|_| half::bf16::from_f32(rng.f(-0.25, 0.25)).to_bits()).collect();
        let (d_k, d_v) = (up(&gpu, &kv), up(&gpu, &kv));
        let bt: Vec<i32> = (0..n_pages as i32).collect();
        let d_bt = up(&gpu, &bt);
        let q: Vec<f32> = (0..HQ * HD).map(|_| rng.f(-1.0, 1.0)).collect();
        let d_q = up(&gpu, &q);
        let chunk_num = attend_len.div_ceil(cs as usize);
        let d_po = gpu.alloc::<f32>(chunk_num * HQ * HD).unwrap();
        let d_pm = gpu.alloc::<f32>(chunk_num * HQ).unwrap();
        let d_pl = gpu.alloc::<f32>(chunk_num * HQ).unwrap();
        let d_out = gpu.alloc::<f32>(HQ * HD).unwrap();
        let us = time_calls(&gpu, &|i| unsafe {
            let o = (i % LAYERS) * pool;
            let rc = attention::laiath_esimd_gqa_attention_bf16_kv_decode_multiq_v2_lgrf_paged(
                d_q.as_ptr(), d_out.as_mut_ptr(), d_po.as_mut_ptr(), d_pm.as_mut_ptr(), d_pl.as_mut_ptr(),
                1, (n_pages * PAGE) as i32, HQ as i32, HKV as i32, HD as i32,
                1.0 / (HD as f32).sqrt(), (attend_len - 1) as i32, 2, cs, cs,
                d_k.as_ptr().add(o), d_v.as_ptr().add(o), d_bt.as_ptr(), PAGE as i32, 0, 0);
            assert_eq!(rc, 0);
        });
        println!("  minicpm5 fa decode L={attend_len} cs={cs} ({chunk_num} chunks): {us:.2} us/call (phase1+phase2)");
    }
}

#[cfg(test)]
mod __laiath_dump { laiath_test_meta::dump_meta_test!(); }
