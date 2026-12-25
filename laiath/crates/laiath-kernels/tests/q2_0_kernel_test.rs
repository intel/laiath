// Copyright (C) 2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0

//! Q2_0 (ggml type 42) ESIMD kernels vs the C-DEQ CPU oracle (task
//! 11-10-qwen38-flash-next-iq2xs-s1-quality, plan.md s7 K1; design doc
//! LAIATH PR #1795, K1-q2_0.md).
//!
//! Oracle: `laiath_model::dequant_ref::dequant_row(42, ..)` (f32 weights) and an
//! f64 dot. Gates per output row (one token's nrows outputs):
//!   - f32-out kernels: rel-L2 err <= 1e-3 (C-DEQ) and cosine >= 0.9999;
//!   - bf16-in/bf16-out grouped GEMM: reference on the bf16-rounded inputs,
//!     rel-L2 err <= 4e-3 (bf16 output rounding, 2^-9 per element) and
//!     cosine >= 0.9999.
//!     Plus: NaN guard first, null-slot rows exactly +0.0 with poisoned input,
//!     untouched output rows keep their sentinel, run-to-run bit-exact (8 runs),
//!     shape-guard rc = -4.
//!
//! Needs a GPU (fails at `GpuDevice::init` otherwise, never self-skips).
//! Run:
//!   cargo test -p laiath-kernels --features sycl --release \
//!     --test q2_0_kernel_test -- --test-threads=1 --nocapture

#![cfg(feature = "sycl")]

#[path = "r2r_util.rs"]
mod r2r_util;

use laiath_kernels::dequant_q2_0::{
    laiath_esimd_dequant_matvec_q2_0, laiath_esimd_dequant_matvec_q2_0_m,
    laiath_esimd_dequant_matvec_q2_0_scattered_m, laiath_esimd_ggemm_q2_0_bf16io_chunked,
};
use laiath_kernels::gpu::GpuDevice;
use laiath_model::dequant_ref::dequant_row;

const Q2_0: u32 = 42;
const QK: usize = 64;
const BB: usize = 18;
// Qwen3.8 flash-next ffn_down_exps / ffn_down_shexp: ncols 640, nrows 2560.
const N_DOWN: usize = 2560;
const K_DOWN: usize = 640;
const R2R_RUNS: usize = 8;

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
    fn f32s(&mut self, n: usize) -> Vec<f32> { (0..n).map(|_| self.unit()).collect() }
}

/// Random Q2_0 matrix: per block a signed normal fp16 d (|d| in 2^-7..2^-3) + 16 random code bytes.
fn gen_q2_0(rng: &mut Rng, nrows: usize, ncols: usize) -> Vec<u8> {
    let nb = nrows * ncols / QK;
    let mut w = vec![0u8; nb * BB];
    for blk in w.chunks_mut(BB) {
        let e = 8 + (rng.next() % 5) as u16;
        let m = (rng.next() & 0x3FF) as u16;
        let s = ((rng.next() & 1) as u16) << 15;
        blk[..2].copy_from_slice(&(s | (e << 10) | m).to_le_bytes());
        for b in &mut blk[2..] { *b = rng.next() as u8; }
    }
    w
}

fn dequant_matrix(w: &[u8], nrows: usize, ncols: usize) -> Vec<f32> {
    let rb = ncols / QK * BB;
    let mut out = vec![0f32; nrows * ncols];
    for r in 0..nrows {
        dequant_row(Q2_0, &w[r * rb..(r + 1) * rb], &mut out[r * ncols..(r + 1) * ncols]).expect("dequant_row");
    }
    out
}

/// ref[t, r] = sum_k W[r, k] * x[t, k] in f64.
fn ref_gemm(wf: &[f32], x: &[f32], m: usize, nrows: usize, ncols: usize) -> Vec<f64> {
    let mut out = vec![0f64; m * nrows];
    for t in 0..m {
        let xt = &x[t * ncols..(t + 1) * ncols];
        for r in 0..nrows {
            let wr = &wf[r * ncols..(r + 1) * ncols];
            out[t * nrows + r] = wr.iter().zip(xt).map(|(&a, &b)| a as f64 * b as f64).sum();
        }
    }
    out
}

fn bf16_bits(v: f32) -> u16 {
    let u = v.to_bits();
    ((u + 0x7FFF + ((u >> 16) & 1)) >> 16) as u16
}
fn bf16_val(b: u16) -> f32 { f32::from_bits((b as u32) << 16) }

/// Per output row: NaN guard, rel-L2 err, cosine. Returns (worst rel-L2, worst cosine).
fn check_rows(tag: &str, gpu: &[f32], refv: &[f64], m: usize, nrows: usize, rel_tol: f64) -> (f64, f64) {
    let nan = gpu.iter().filter(|v| !v.is_finite()).count();
    assert_eq!(nan, 0, "{tag}: {nan} non-finite outputs");
    let (mut worst_rel, mut worst_cos) = (0f64, 1f64);
    for t in 0..m {
        let g = &gpu[t * nrows..(t + 1) * nrows];
        let r = &refv[t * nrows..(t + 1) * nrows];
        let (mut e2, mut r2, mut g2, mut gr) = (0f64, 0f64, 0f64, 0f64);
        for i in 0..nrows {
            let gi = g[i] as f64;
            e2 += (gi - r[i]) * (gi - r[i]);
            r2 += r[i] * r[i];
            g2 += gi * gi;
            gr += gi * r[i];
        }
        let rel = (e2 / r2.max(1e-30)).sqrt();
        let cos = gr / (g2.sqrt() * r2.sqrt()).max(1e-30);
        worst_rel = worst_rel.max(rel);
        worst_cos = worst_cos.min(cos);
        assert!(rel <= rel_tol, "{tag}: token {t} rel-L2 err {rel:.3e} > {rel_tol:.0e}");
        assert!(cos >= 0.9999, "{tag}: token {t} cosine {cos:.6} < 0.9999");
    }
    println!("  {tag}: worst rel-L2 {worst_rel:.3e} worst cosine {worst_cos:.8}");
    (worst_rel, worst_cos)
}

fn f32_bytes(v: &[f32]) -> Vec<u8> { v.iter().flat_map(|x| x.to_bits().to_le_bytes()).collect() }

#[laiath_test_macros::laiath_test(
    wl="ALL", suite="CI", tier="T2", status="active", needs_gpu="inference",
    model="model-agnostic", feature="dgpu-moe-3tier", exe="none", api="none",
    judgment="deterministic-assert",
)]
#[test]
fn q2_0_matvec_vs_cpu_oracle() {
    let gpu = GpuDevice::init().expect("GPU init");
    println!("Device: {}", gpu.device_name());
    let mut rng = Rng::new(42);
    for &(nrows, ncols) in &[(N_DOWN, K_DOWN), (64, 64), (12, 128), (4, 1024), (2048, 2560)] {
        let w = gen_q2_0(&mut rng, nrows, ncols);
        let x = rng.f32s(ncols);
        let refv = ref_gemm(&dequant_matrix(&w, nrows, ncols), &x, 1, nrows, ncols);
        let dw = gpu.alloc::<u8>(w.len()).unwrap();
        let dx = gpu.alloc::<f32>(ncols).unwrap();
        let dy = gpu.alloc::<f32>(nrows).unwrap();
        dw.copy_from_host(&w).unwrap();
        dx.copy_from_host(&x).unwrap();
        let mut h = vec![0f32; nrows];
        let launch = |h: &mut Vec<f32>| {
            let rc = unsafe { laiath_esimd_dequant_matvec_q2_0(dw.as_ptr(), dx.as_ptr(), dy.as_mut_ptr(), nrows as i32, ncols as i32) };
            assert_eq!(rc, 0, "matvec rc");
            dy.copy_to_host(h).unwrap();
        };
        launch(&mut h);
        check_rows(&format!("matvec {nrows}x{ncols}"), &h, &refv, 1, nrows, 1e-3);
        r2r_util::assert_r2r_bitexact(R2R_RUNS, || { let mut v = vec![0f32; nrows]; launch(&mut v); f32_bytes(&v) });
    }
    // Shape guards: ncols % 64 != 0, nrows % 4 != 0.
    let d = gpu.alloc::<f32>(1024).unwrap();
    let rc1 = unsafe { laiath_esimd_dequant_matvec_q2_0(d.as_ptr() as *const u8, d.as_ptr(), d.as_mut_ptr(), 4, 96) };
    let rc2 = unsafe { laiath_esimd_dequant_matvec_q2_0(d.as_ptr() as *const u8, d.as_ptr(), d.as_mut_ptr(), 6, 64) };
    assert_eq!((rc1, rc2), (-4, -4), "shape guard rc");
    println!("*** PASS q2_0 matvec ***");
}

#[laiath_test_macros::laiath_test(
    wl="ALL", suite="CI", tier="T2", status="active", needs_gpu="inference",
    model="model-agnostic", feature="dgpu-moe-3tier", exe="none", api="none",
    judgment="deterministic-assert",
)]
#[test]
fn q2_0_matvec_m_vs_cpu_oracle() {
    let gpu = GpuDevice::init().expect("GPU init");
    let mut rng = Rng::new(7);
    for &(nrows, ncols) in &[(N_DOWN, K_DOWN), (8, 192)] {
        let w = gen_q2_0(&mut rng, nrows, ncols);
        let wf = dequant_matrix(&w, nrows, ncols);
        let dw = gpu.alloc::<u8>(w.len()).unwrap();
        dw.copy_from_host(&w).unwrap();
        for &m in &[1usize, 3, 8, 9, 17, 64] {
            let x = rng.f32s(m * ncols);
            let refv = ref_gemm(&wf, &x, m, nrows, ncols);
            let dx = gpu.alloc::<f32>(m * ncols).unwrap();
            // One guard row past the end must stay untouched.
            let dy = gpu.alloc::<f32>((m + 1) * nrows).unwrap();
            dx.copy_from_host(&x).unwrap();
            let sentinel = f32::from_bits(0x7F80_00A5);
            dy.copy_from_host(&vec![sentinel; (m + 1) * nrows]).unwrap();
            let run = || {
                let rc = unsafe { laiath_esimd_dequant_matvec_q2_0_m(dw.as_ptr(), dx.as_ptr(), dy.as_mut_ptr(), m as i32, nrows as i32, ncols as i32) };
                assert_eq!(rc, 0, "matvec_m rc");
                let mut h = vec![0f32; (m + 1) * nrows];
                dy.copy_to_host(&mut h).unwrap();
                h
            };
            let h = run();
            assert!(h[m * nrows..].iter().all(|v| v.to_bits() == sentinel.to_bits()), "matvec_m wrote past m rows");
            check_rows(&format!("matvec_m {nrows}x{ncols} m={m}"), &h[..m * nrows], &refv, m, nrows, 1e-3);
            r2r_util::assert_r2r_bitexact(R2R_RUNS, || f32_bytes(&run()));
        }
    }
    println!("*** PASS q2_0 matvec_m ***");
}

#[laiath_test_macros::laiath_test(
    wl="ALL", suite="CI", tier="T2", status="active", needs_gpu="inference",
    model="model-agnostic", feature="dgpu-moe-3tier", exe="none", api="none",
    judgment="deterministic-assert",
)]
#[test]
fn q2_0_scattered_m_vs_cpu_oracle_and_null_slots() {
    let gpu = GpuDevice::init().expect("GPU init");
    let mut rng = Rng::new(99);
    let (nrows, ncols) = (N_DOWN, K_DOWN);
    const N_EXP: usize = 4;
    let ws: Vec<Vec<u8>> = (0..N_EXP).map(|_| gen_q2_0(&mut rng, nrows, ncols)).collect();
    let wfs: Vec<Vec<f32>> = ws.iter().map(|w| dequant_matrix(w, nrows, ncols)).collect();
    let dws: Vec<_> = ws.iter().map(|w| { let d = gpu.alloc::<u8>(w.len()).unwrap(); d.copy_from_host(w).unwrap(); d }).collect();
    let n_batch = 10usize;
    for &m in &[1usize, 3] {
        let slots = m * n_batch;
        let map: Vec<usize> = (0..slots).map(|s| (s * 7 + 1) % N_EXP).collect();
        let x = rng.f32s(slots * ncols);
        let mut refv = vec![0f64; slots * nrows];
        for s in 0..slots {
            let r = ref_gemm(&wfs[map[s]], &x[s * ncols..(s + 1) * ncols], 1, nrows, ncols);
            refv[s * nrows..(s + 1) * nrows].copy_from_slice(&r);
        }
        let ptrs: Vec<u64> = map.iter().map(|&e| dws[e].as_ptr() as u64).collect();
        let dptr = gpu.alloc::<u64>(slots).unwrap();
        dptr.copy_from_host(&ptrs).unwrap();
        let dx = gpu.alloc::<f32>(slots * ncols).unwrap();
        dx.copy_from_host(&x).unwrap();
        let dy = gpu.alloc::<f32>(slots * nrows).unwrap();
        let run = |dp: &laiath_kernels::gpu::DeviceBuffer<u64>| {
            let rc = unsafe {
                laiath_esimd_dequant_matvec_q2_0_scattered_m(dp.as_ptr() as *const *const u8, dx.as_ptr(), dy.as_mut_ptr(),
                    nrows as i32, ncols as i32, n_batch as i32, m as i32)
            };
            assert_eq!(rc, 0, "scattered_m rc");
            let mut h = vec![0f32; slots * nrows];
            dy.copy_to_host(&mut h).unwrap();
            h
        };
        let full = run(&dptr);
        check_rows(&format!("scattered_m m={m} n_batch={n_batch}"), &full, &refv, slots, nrows, 1e-3);
        r2r_util::assert_r2r_bitexact(R2R_RUNS, || f32_bytes(&run(&dptr)));

        // Null slots (2 and the last) with NaN-poisoned input rows: +0.0 rows, others byte-identical.
        let nulls = [2usize, slots - 1];
        let mut ptrs_n = ptrs.clone();
        let mut xn = x.clone();
        for &s in &nulls {
            ptrs_n[s] = 0;
            for v in &mut xn[s * ncols..(s + 1) * ncols] { *v = f32::NAN; }
        }
        let dptr_n = gpu.alloc::<u64>(slots).unwrap();
        dptr_n.copy_from_host(&ptrs_n).unwrap();
        dx.copy_from_host(&xn).unwrap();
        dy.copy_from_host(&vec![f32::from_bits(0x7F80_00A5); slots * nrows]).unwrap();
        let hn = run(&dptr_n);
        for s in 0..slots {
            let row = &hn[s * nrows..(s + 1) * nrows];
            if nulls.contains(&s) {
                assert!(row.iter().all(|v| v.to_bits() == 0), "null slot {s} not +0.0");
            } else {
                assert_eq!(f32_bytes(row), f32_bytes(&full[s * nrows..(s + 1) * nrows]), "slot {s} changed by null neighbours");
            }
        }
        println!("  scattered_m m={m}: null slots {nulls:?} +0.0, others byte-identical");
    }
    println!("*** PASS q2_0 scattered_m ***");
}

#[laiath_test_macros::laiath_test(
    wl="ALL", suite="CI", tier="T2", status="active", needs_gpu="inference",
    model="model-agnostic", feature="dgpu-moe-3tier", exe="none", api="none",
    judgment="deterministic-assert",
)]
#[test]
fn q2_0_ggemm_chunked_vs_cpu_oracle() {
    let gpu = GpuDevice::init().expect("GPU init");
    let mut rng = Rng::new(2026);
    let (nrows, ncols) = (N_DOWN, K_DOWN);
    const N_EXP: usize = 4;
    let stride = nrows * ncols / QK * BB;
    let wall: Vec<u8> = (0..N_EXP).flat_map(|_| gen_q2_0(&mut rng, nrows, ncols)).collect();
    let wfs: Vec<Vec<f32>> = (0..N_EXP).map(|e| dequant_matrix(&wall[e * stride..(e + 1) * stride], nrows, ncols)).collect();
    // (eid, nt): nt 23 / 40 exercise the in-kernel MT loop past 16; nt 1 the tail.
    let plan: [(usize, usize); 7] = [(0, 5), (2, 16), (1, 1), (3, 23), (0, 8), (2, 40), (1, 3)];
    let gap = 2usize; // rows between chunks that no chunk covers (must keep sentinel)
    let mut chunks: Vec<i32> = Vec::new();
    let mut cursor = 0usize;
    for &(e, nt) in &plan {
        chunks.extend_from_slice(&[e as i32, cursor as i32, nt as i32]);
        cursor += nt + gap;
    }
    let rows = cursor;
    let x: Vec<f32> = rng.f32s(rows * ncols);
    let xb: Vec<u16> = x.iter().map(|&v| bf16_bits(v)).collect();
    let xr: Vec<f32> = xb.iter().map(|&b| bf16_val(b)).collect();
    let dw = gpu.alloc::<u8>(wall.len()).unwrap();
    dw.copy_from_host(&wall).unwrap();
    let dc = gpu.alloc::<i32>(chunks.len()).unwrap();
    dc.copy_from_host(&chunks).unwrap();
    let dx = gpu.alloc::<u16>(rows * ncols).unwrap();
    dx.copy_from_host(&xb).unwrap();
    let dy = gpu.alloc::<u16>(rows * nrows).unwrap();
    const SENT: u16 = 0xA5A5;

    for mode in ["resident", "slots"] {
        let dptr = gpu.alloc::<u64>(N_EXP).unwrap();
        let ptrs: Vec<u64> = (0..N_EXP).map(|e| dw.as_ptr() as u64 + (e * stride) as u64).collect();
        dptr.copy_from_host(&ptrs).unwrap();
        let run = || {
            let (wp, wb) = if mode == "slots" {
                (dptr.as_ptr() as *const *const u8, std::ptr::null())
            } else {
                (std::ptr::null(), dw.as_ptr())
            };
            let rc = unsafe {
                laiath_esimd_ggemm_q2_0_bf16io_chunked(dc.as_ptr(), (chunks.len() / 3) as i32, wp, wb, stride as i64,
                    dx.as_ptr(), dy.as_mut_ptr(), nrows as i32, ncols as i32)
            };
            assert_eq!(rc, 0, "ggemm rc");
            let mut h = vec![0u16; rows * nrows];
            dy.copy_to_host(&mut h).unwrap();
            h
        };
        dy.copy_from_host(&vec![SENT; rows * nrows]).unwrap();
        let h = run();
        let mut cur = 0usize;
        for &(e, nt) in &plan {
            let g: Vec<f32> = h[cur * nrows..(cur + nt) * nrows].iter().map(|&b| bf16_val(b)).collect();
            let refv = ref_gemm(&wfs[e], &xr[cur * ncols..(cur + nt) * ncols], nt, nrows, ncols);
            check_rows(&format!("ggemm[{mode}] eid={e} nt={nt}"), &g, &refv, nt, nrows, 4e-3);
            let gap_rows = &h[(cur + nt) * nrows..(cur + nt + gap) * nrows];
            assert!(gap_rows.iter().all(|&v| v == SENT), "ggemm[{mode}] wrote uncovered rows after eid={e}");
            cur += nt + gap;
        }
        r2r_util::assert_r2r_bitexact(R2R_RUNS, || run().iter().flat_map(|v| v.to_le_bytes()).collect());
    }

    // Null expert in slot mode: chunk rows of expert 3 become +0.0, others unchanged.
    let dptr = gpu.alloc::<u64>(N_EXP).unwrap();
    let ptrs: Vec<u64> = (0..N_EXP).map(|e| if e == 3 { 0 } else { dw.as_ptr() as u64 + (e * stride) as u64 }).collect();
    dptr.copy_from_host(&ptrs).unwrap();
    dy.copy_from_host(&vec![SENT; rows * nrows]).unwrap();
    let rc = unsafe {
        laiath_esimd_ggemm_q2_0_bf16io_chunked(dc.as_ptr(), (chunks.len() / 3) as i32, dptr.as_ptr() as *const *const u8,
            std::ptr::null(), 0, dx.as_ptr(), dy.as_mut_ptr(), nrows as i32, ncols as i32)
    };
    assert_eq!(rc, 0);
    let mut h = vec![0u16; rows * nrows];
    dy.copy_to_host(&mut h).unwrap();
    let mut cur = 0usize;
    for &(e, nt) in &plan {
        let blk = &h[cur * nrows..(cur + nt) * nrows];
        if e == 3 { assert!(blk.iter().all(|&v| v == 0), "null expert rows not +0.0"); }
        else { assert!(blk.iter().all(|&v| v != SENT), "eid={e} rows not written"); }
        cur += nt + gap;
    }
    println!("*** PASS q2_0 ggemm chunked ***");
}
