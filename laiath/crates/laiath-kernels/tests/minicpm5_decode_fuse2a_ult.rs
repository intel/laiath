// Copyright (C) 2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0

//! ULT for WP-DK2KA (MiniCPM5 m=1 decode launch cuts round 2, kernel half A).
//!
//!   - K3 `laiath_dequant_matvec_q4_k_soa_m1_seg` (esimd_dequant_matvec.cpp):
//!     one launch over up to 4 Q4_K SoA tensors sharing one f32 input equals
//!     one `laiath_dequant_matvec_q4_k_soa_aosparity` call per segment.
//!   - K5 `laiath_fused_add_rms_norm_f32add_bf16_f32out` (esimd_fused.cpp):
//!     equals `laiath_esimd_f32_to_bf16_copy(add)` then
//!     `laiath_fused_add_rms_norm_bf16_f32out`.
//!
//! Every check is byte-for-byte. `dk2a_r2r_bitwise` runs each entry twice in
//! one process. Prints `dk2a_seg_us seg=<a> four=<b>` (informational).
//!
//! Run: cargo test -p laiath-kernels --release --features sycl \
//!        --test minicpm5_decode_fuse2a_ult -- dk2a_ --nocapture --test-threads=1

#![cfg(feature = "sycl")]

use laiath_kernels::dequant::{self, LaiathQ4kSeg};
use laiath_kernels::elementwise_q4_0 as ew;
use laiath_kernels::gpu::{DeviceBuffer, GpuDevice};
use std::time::Instant;

const QK_K: usize = 256;
const NCOLS: usize = 2048;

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
    fn vec(&mut self, n: usize, lo: f32, hi: f32) -> Vec<f32> {
        (0..n).map(|_| self.f(lo, hi)).collect()
    }
    fn bf16_vec(&mut self, n: usize, lo: f32, hi: f32) -> Vec<u16> {
        (0..n).map(|_| (self.f(lo, hi).to_bits() >> 16) as u16).collect()
    }
    fn byte(&mut self) -> u8 {
        (self.next_u64() >> 56) as u8
    }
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

fn f32_mism(a: &[f32], b: &[f32]) -> usize {
    a.iter().zip(b).filter(|(x, y)| x.to_bits() != y.to_bits()).count()
}

fn u16_mism(a: &[u16], b: &[u16]) -> usize {
    a.iter().zip(b).filter(|(x, y)| x != y).count()
}

fn median_us<F: FnMut()>(gpu: &GpuDevice, mut f: F) -> f64 {
    const INNER: usize = 20;
    for _ in 0..10 { f(); }
    gpu.sync();
    let mut s: Vec<f64> = (0..50).map(|_| {
        let t = Instant::now();
        for _ in 0..INNER { f(); }
        gpu.sync();
        t.elapsed().as_secs_f64() * 1e6 / INNER as f64
    }).collect();
    s.sort_by(|a, b| a.partial_cmp(b).unwrap());
    s[25]
}

// ---------------------------------------------------------------------------
// K3
// ---------------------------------------------------------------------------

struct Q4kW {
    d: DeviceBuffer<u16>,
    dmin: DeviceBuffer<u16>,
    sc: DeviceBuffer<u8>,
    qs: DeviceBuffer<u8>,
    rows: usize,
}

fn q4k_weight(gpu: &GpuDevice, seed: u64, rows: usize) -> Q4kW {
    let plane = rows * (NCOLS / QK_K);
    let mut rng = Lcg(seed);
    let d: Vec<u16> = (0..plane).map(|_| half::f16::from_f32(rng.f(0.003, 0.015)).to_bits()).collect();
    let dmin: Vec<u16> = (0..plane).map(|_| half::f16::from_f32(rng.f(0.001, 0.007)).to_bits()).collect();
    let sc: Vec<u8> = (0..plane * 12).map(|_| rng.byte()).collect();
    let qs: Vec<u8> = (0..plane * 128).map(|_| rng.byte()).collect();
    Q4kW { d: up(gpu, &d), dmin: up(gpu, &dmin), sc: up(gpu, &sc), qs: up(gpu, &qs), rows }
}

fn seg_of(w: &Q4kW, out: *mut f32) -> LaiathQ4kSeg {
    LaiathQ4kSeg {
        d: w.d.as_ptr() as *const u8,
        dmin: w.dmin.as_ptr() as *const u8,
        sc: w.sc.as_ptr(),
        qs: w.qs.as_ptr(),
        out,
        rows: w.rows as i32,
    }
}

struct K3Set {
    ws: Vec<Q4kW>,
    input: DeviceBuffer<f32>,
}

fn k3_set(gpu: &GpuDevice, seed: u64, rows: &[usize]) -> K3Set {
    let ws = rows.iter().enumerate().map(|(i, &r)| q4k_weight(gpu, seed ^ ((i as u64 + 1) * 0x9E37), r)).collect();
    let mut rng = Lcg(seed ^ 0xA5A5);
    K3Set { ws, input: up(gpu, &rng.vec(NCOLS, -1.0, 1.0)) }
}

/// Reference: one aosparity call per segment. Returns per-segment outputs.
fn k3_old(gpu: &GpuDevice, s: &K3Set) -> Vec<Vec<f32>> {
    let outs: Vec<DeviceBuffer<f32>> = s.ws.iter().map(|w| gpu.alloc::<f32>(w.rows).unwrap()).collect();
    for (w, o) in s.ws.iter().zip(&outs) {
        let rc = unsafe {
            dequant::laiath_dequant_matvec_q4_k_soa_aosparity(
                w.d.as_ptr() as *const u8, w.dmin.as_ptr() as *const u8, w.sc.as_ptr(), w.qs.as_ptr(),
                s.input.as_ptr(), o.as_mut_ptr(), w.rows as i32, NCOLS as i32)
        };
        assert_eq!(rc, 0);
    }
    gpu.sync();
    s.ws.iter().zip(&outs).map(|(w, o)| down(o, w.rows)).collect()
}

fn k3_new(gpu: &GpuDevice, s: &K3Set) -> Vec<Vec<f32>> {
    // NaN-filled outputs so an unwritten row is a mismatch.
    let outs: Vec<DeviceBuffer<f32>> = s.ws.iter().map(|w| up(gpu, &vec![f32::NAN; w.rows])).collect();
    let segs: Vec<LaiathQ4kSeg> = s.ws.iter().zip(&outs).map(|(w, o)| seg_of(w, o.as_mut_ptr())).collect();
    let rc = unsafe { dequant::laiath_dequant_matvec_q4_k_soa_m1_seg(segs.as_ptr(), segs.len() as i32, s.input.as_ptr(), NCOLS as i32) };
    assert_eq!(rc, 0);
    gpu.sync();
    s.ws.iter().zip(&outs).map(|(w, o)| down(o, w.rows)).collect()
}

const K3_SETS: &[&[usize]] = &[&[4096, 4096, 256, 256], &[4096, 4096, 256]];

#[laiath_test_macros::laiath_test(
    wl="ALL", suite="CI,Nightly", tier="T2", status="active", needs_gpu="inference",
    model="model-agnostic", feature="M3-batching", exe="none", api="none",
    judgment="deterministic-assert",
)]
#[test]
fn dk2a_q4k_m1_seg_bitwise() {
    let gpu = GpuDevice::init().expect("GPU init");
    for (si, rows) in K3_SETS.iter().enumerate() {
        let s = k3_set(&gpu, 0xD2A3_0000 ^ si as u64, rows);
        let old = k3_old(&gpu, &s);
        let new = k3_new(&gpu, &s);
        for (k, (o, n)) in old.iter().zip(&new).enumerate() {
            let m = f32_mism(o, n);
            println!("dk2a_k3 set={rows:?} seg={k} rows={}: mism={m}", o.len());
            assert_eq!(m, 0, "segment {k} of {rows:?} differs from per-segment aosparity");
        }
    }

    // Rejections: launch nothing, non-zero return.
    let s = k3_set(&gpu, 0xD2A3_00FF, &[256]);
    let o = gpu.alloc::<f32>(256).unwrap();
    let good = seg_of(&s.ws[0], o.as_mut_ptr());
    let rc = |segs: &[LaiathQ4kSeg], n: i32, ncols: i32| unsafe {
        dequant::laiath_dequant_matvec_q4_k_soa_m1_seg(segs.as_ptr(), n, s.input.as_ptr(), ncols)
    };
    let r_ncols = rc(&[good], 1, 4096);
    let r_rows8 = rc(&[LaiathQ4kSeg { rows: 8, ..good }], 1, 2048);
    let r_n0 = rc(&[good], 0, 2048);
    let r_n5 = rc(&[good; 5], 5, 2048);
    let r_qs = rc(&[LaiathQ4kSeg { qs: unsafe { good.qs.add(1) }, ..good }], 1, 2048);
    let r_sc = rc(&[LaiathQ4kSeg { sc: unsafe { good.sc.add(1) }, ..good }], 1, 2048);
    let r_in = unsafe { dequant::laiath_dequant_matvec_q4_k_soa_m1_seg([good].as_ptr(), 1, s.input.as_ptr().add(1), 2048) };
    println!("dk2a_k3 rejects: ncols4096={r_ncols} rows8={r_rows8} n0={r_n0} n5={r_n5} qs+1={r_qs} sc+1={r_sc} input+1={r_in}");
    for r in [r_ncols, r_rows8, r_n0, r_n5, r_qs, r_sc, r_in] {
        assert_ne!(r, 0, "gate accepted an out-of-contract call");
    }

    // Informational timing: one segmented launch vs four aosparity launches.
    let s = k3_set(&gpu, 0xD2A3_0100, K3_SETS[0]);
    let outs: Vec<DeviceBuffer<f32>> = s.ws.iter().map(|w| gpu.alloc::<f32>(w.rows).unwrap()).collect();
    let segs: Vec<LaiathQ4kSeg> = s.ws.iter().zip(&outs).map(|(w, o)| seg_of(w, o.as_mut_ptr())).collect();
    let us_seg = median_us(&gpu, || unsafe {
        dequant::laiath_dequant_matvec_q4_k_soa_m1_seg(segs.as_ptr(), 4, s.input.as_ptr(), NCOLS as i32);
    });
    let us_four = median_us(&gpu, || unsafe {
        for (w, o) in s.ws.iter().zip(&outs) {
            dequant::laiath_dequant_matvec_q4_k_soa_aosparity(
                w.d.as_ptr() as *const u8, w.dmin.as_ptr() as *const u8, w.sc.as_ptr(), w.qs.as_ptr(),
                s.input.as_ptr(), o.as_mut_ptr(), w.rows as i32, NCOLS as i32);
        }
    });
    println!("dk2a_seg_us seg={us_seg:.1} four={us_four:.1}");
}

// ---------------------------------------------------------------------------
// K5
// ---------------------------------------------------------------------------

struct K5Out {
    h: Vec<u16>,
    out: Vec<u16>,
    f32: Vec<f32>,
    add_bf16: Vec<u16>,
}

fn k5_inputs(seed: u64, rows: usize, dim: usize, with_inf: bool) -> (Vec<u16>, Vec<f32>, Vec<f32>) {
    let mut rng = Lcg(seed);
    let h0 = rng.bf16_vec(rows * dim, -4.0, 4.0);
    let mut add = rng.vec(rows * dim, -2.0, 2.0);
    let w = rng.vec(dim, 0.5, 1.5);
    let n = rows * dim;
    // RNE ties (low 16 bits exactly 0x8000, both mantissa-LSB parities), one
    // below / above a tie, denormals, signed zero, values that round up to the
    // next binade. Spread over every row.
    let edges: [u32; 14] = [
        0x3F80_8000, 0x3F81_8000, 0xBF80_8000, 0xBF81_8000,
        0x3F80_7FFF, 0x3F80_8001, 0x0000_0001, 0x8000_0001,
        0x007F_FFFF, 0x0040_8000, 0x0000_0000, 0x8000_0000,
        0x3FFF_FFFF, 0x3FFF_8000,
    ];
    for (i, &e) in edges.iter().enumerate() {
        for r in 0..rows {
            add[r * dim + (i * 131 + r * 17) % dim] = f32::from_bits(e);
        }
    }
    if with_inf {
        // Last row only: +inf / -inf and a finite value that rounds to inf.
        let r = rows - 1;
        add[r * dim + 5] = f32::INFINITY;
        add[r * dim + 900] = f32::NEG_INFINITY;
        add[r * dim + 1500] = f32::from_bits(0x7F7F_FFFF);
    }
    assert_eq!(add.len(), n);
    (h0, add, w)
}

fn k5_old(gpu: &GpuDevice, h0: &[u16], add: &[f32], w: &[f32], rows: usize, dim: usize) -> K5Out {
    let n = rows * dim;
    let (dh, da, dw) = (up(gpu, h0), up(gpu, add), up(gpu, w));
    let dab = gpu.alloc::<u16>(n).unwrap();
    let dout = gpu.alloc::<u16>(n).unwrap();
    let df = gpu.alloc::<f32>(n).unwrap();
    unsafe {
        assert_eq!(ew::laiath_esimd_f32_to_bf16_copy(da.as_ptr(), dab.as_mut_ptr(), n as i32), 0);
        assert_eq!(ew::laiath_fused_add_rms_norm_bf16_f32out(dh.as_mut_ptr(), dab.as_ptr(), dw.as_ptr(), dout.as_mut_ptr(), df.as_mut_ptr(), rows as i32, dim as i32, 1e-6), 0);
    }
    gpu.sync();
    K5Out { h: down(&dh, n), out: down(&dout, n), f32: down(&df, n), add_bf16: down(&dab, n) }
}

fn k5_new(gpu: &GpuDevice, h0: &[u16], add: &[f32], w: &[f32], rows: usize, dim: usize) -> K5Out {
    let n = rows * dim;
    let (dh, da, dw) = (up(gpu, h0), up(gpu, add), up(gpu, w));
    // Poisoned outputs so an unwritten element is a mismatch.
    let dab = up(gpu, &vec![0x7FC1u16; n]);
    let dout = up(gpu, &vec![0x7FC1u16; n]);
    let df = up(gpu, &vec![f32::from_bits(0x7FC0_0001); n]);
    unsafe {
        assert_eq!(ew::laiath_fused_add_rms_norm_f32add_bf16_f32out(dh.as_mut_ptr(), da.as_ptr(), dw.as_ptr(), dout.as_mut_ptr(), df.as_mut_ptr(), dab.as_mut_ptr(), rows as i32, dim as i32, 1e-6), 0);
    }
    gpu.sync();
    let an = down(&da, n);
    assert!(an.iter().zip(add).all(|(a, b)| a.to_bits() == b.to_bits()), "add_f32 was overwritten");
    K5Out { h: down(&dh, n), out: down(&dout, n), f32: down(&df, n), add_bf16: down(&dab, n) }
}

// (rows, dim, with_inf). dim 576 (% 64 == 0, % 512 != 0) runs the
// single-thread-per-row body; 2048 runs the 8-thread body.
const K5_CASES: &[(usize, usize, bool)] = &[(1, 2048, false), (4, 2048, false), (4, 2048, true), (1, 2048, true), (2, 576, false)];

#[laiath_test_macros::laiath_test(
    wl="ALL", suite="CI,Nightly", tier="T2", status="active", needs_gpu="inference",
    model="model-agnostic", feature="M3-batching", exe="none", api="none",
    judgment="deterministic-assert",
)]
#[test]
fn dk2a_norm_f32add_bitwise() {
    let gpu = GpuDevice::init().expect("GPU init");
    for &(rows, dim, inf) in K5_CASES {
        let (h0, add, w) = k5_inputs(0xD2A5_0000 ^ (rows * 7919 + dim) as u64 ^ inf as u64, rows, dim, inf);
        let old = k5_old(&gpu, &h0, &add, &w, rows, dim);
        let new = k5_new(&gpu, &h0, &add, &w, rows, dim);
        let (mh, mo, mf, ma) = (
            u16_mism(&old.h, &new.h), u16_mism(&old.out, &new.out),
            f32_mism(&old.f32, &new.f32), u16_mism(&old.add_bf16, &new.add_bf16),
        );
        println!("dk2a_k5 rows={rows} dim={dim} inf={inf}: h mism={mh} out mism={mo} f32 mism={mf} add_bf16 mism={ma}");
        assert_eq!(mh, 0, "hidden update differs from copy + _f32out");
        assert_eq!(mo, 0, "bf16 normed differs from copy + _f32out");
        assert_eq!(mf, 0, "f32 normed differs from copy + _f32out");
        assert_eq!(ma, 0, "add_bf16 mirror differs from f32_to_bf16_copy");
    }
    let d = gpu.alloc::<u16>(2048).unwrap();
    let df = gpu.alloc::<f32>(2048).unwrap();
    unsafe {
        let (h, f) = (d.as_mut_ptr(), df.as_mut_ptr());
        let r_dim = ew::laiath_fused_add_rms_norm_f32add_bf16_f32out(h, df.as_ptr(), df.as_ptr(), h, f, h, 1, 1000, 1e-6);
        let r_null_ab = ew::laiath_fused_add_rms_norm_f32add_bf16_f32out(h, df.as_ptr(), df.as_ptr(), h, f, std::ptr::null_mut(), 1, 2048, 1e-6);
        let r_null_f = ew::laiath_fused_add_rms_norm_f32add_bf16_f32out(h, df.as_ptr(), df.as_ptr(), h, std::ptr::null_mut(), h, 1, 2048, 1e-6);
        let r_null_a = ew::laiath_fused_add_rms_norm_f32add_bf16_f32out(h, std::ptr::null(), df.as_ptr(), h, f, h, 1, 2048, 1e-6);
        println!("dk2a_k5 rejects: dim1000={r_dim} null_add_bf16={r_null_ab} null_f32={r_null_f} null_add={r_null_a}");
        assert_eq!(r_dim, -5);
        assert_eq!(r_null_ab, -4);
        assert_eq!(r_null_f, -4);
        assert_eq!(r_null_a, -4);
    }
}

// ---------------------------------------------------------------------------
// R2R in-process
// ---------------------------------------------------------------------------

#[laiath_test_macros::laiath_test(
    wl="ALL", suite="CI,Nightly", tier="T2", status="active", needs_gpu="inference",
    model="model-agnostic", feature="M3-batching", exe="none", api="none",
    judgment="deterministic-assert",
)]
#[test]
fn dk2a_r2r_bitwise() {
    let gpu = GpuDevice::init().expect("GPU init");
    for (si, rows) in K3_SETS.iter().enumerate() {
        let s = k3_set(&gpu, 0xD2A6_0000 ^ si as u64, rows);
        let (a, b) = (k3_new(&gpu, &s), k3_new(&gpu, &s));
        let m: usize = a.iter().zip(&b).map(|(x, y)| f32_mism(x, y)).sum();
        assert_eq!(m, 0, "K3 R2R set={rows:?}");
    }
    for &(rows, dim, inf) in K5_CASES {
        let (h0, add, w) = k5_inputs(0xD2A7_0000 ^ (rows * 7919 + dim) as u64 ^ inf as u64, rows, dim, inf);
        let a = k5_new(&gpu, &h0, &add, &w, rows, dim);
        let b = k5_new(&gpu, &h0, &add, &w, rows, dim);
        let m = u16_mism(&a.h, &b.h) + u16_mism(&a.out, &b.out) + f32_mism(&a.f32, &b.f32) + u16_mism(&a.add_bf16, &b.add_bf16);
        assert_eq!(m, 0, "K5 R2R rows={rows} dim={dim} inf={inf}");
    }
    println!("dk2a_r2r: K3 {} sets, K5 {} cases: 2 runs bit-exact", K3_SETS.len(), K5_CASES.len());
}

#[cfg(test)]
mod __laiath_dump {
    laiath_test_meta::dump_meta_test!();
}
