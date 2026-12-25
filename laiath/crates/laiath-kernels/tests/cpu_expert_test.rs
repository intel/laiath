// Copyright (C) 2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0

//! Host-CPU routed-expert math (10-20 WP-C1): synthetic Q4_K / Q5_K / Q6_K SOA planes, f64
//! reference, M-invariance (bit-exact) and the §C1 layout check. Needs no GPU, but the C++ TU
//! links into the sycl DLL, so the run needs `--features sycl` and a CPU with AVX2 + AVX-VNNI.
//!
//! Run:
//!   cargo test --offline -p laiath-kernels --features sycl \
//!     --test cpu_expert_test -- --test-threads=1 --nocapture

#![cfg(feature = "sycl")]

use laiath_kernels::cpu_expert::*;
use std::mem::{offset_of, size_of};

const HID: usize = 2048;
const FF: usize = 512;
const QK: usize = 256;

struct Rng(u64);
impl Rng {
    fn next(&mut self) -> u64 {
        self.0 ^= self.0 >> 12;
        self.0 ^= self.0 << 25;
        self.0 ^= self.0 >> 27;
        self.0.wrapping_mul(0x2545_F491_4F6C_DD1D)
    }
    fn byte(&mut self) -> u8 {
        (self.next() >> 24) as u8
    }
    /// uniform in [-1, 1)
    fn unit(&mut self) -> f32 {
        ((self.next() >> 40) as f32 / (1u64 << 23) as f32) - 1.0
    }
}

fn f16_bits(v: f32) -> [u8; 2] {
    half::f16::from_f32(v).to_bits().to_le_bytes()
}

/// One expert's planes: owned buffers + the 13 resolved pointers (expert_plane_offsets order).
struct Expert {
    _bufs: Vec<Vec<u8>>,
    planes: [u64; CPUEXP_NPLANES],
    down_dtype: u32,
}

fn rand_plane(rng: &mut Rng, len: usize) -> Vec<u8> {
    (0..len).map(|_| rng.byte()).collect()
}
fn f16_plane(rng: &mut Rng, nb: usize, scale: f32, signed: bool) -> Vec<u8> {
    let mut v = Vec::with_capacity(2 * nb);
    for _ in 0..nb {
        let u = rng.unit();
        let x = if signed { u * scale } else { (u.abs() + 0.25) * scale };
        v.extend_from_slice(&f16_bits(x));
    }
    v
}

fn make_expert(rng: &mut Rng, down_dtype: u32) -> Expert {
    let mut bufs: Vec<Vec<u8>> = Vec::new();
    let mut planes = [0u64; CPUEXP_NPLANES];
    let mut put = |bufs: &mut Vec<Vec<u8>>, slot: usize, b: Vec<u8>| {
        planes[slot] = b.as_ptr() as u64;
        bufs.push(b);
    };
    let nb_gu = FF * (HID / QK);
    for base in [0usize, 4] {
        put(&mut bufs, base, f16_plane(rng, nb_gu, 0.004, false));
        put(&mut bufs, base + 1, f16_plane(rng, nb_gu, 0.004, false));
        put(&mut bufs, base + 2, rand_plane(rng, 12 * nb_gu));
        put(&mut bufs, base + 3, rand_plane(rng, 128 * nb_gu));
    }
    let nb_d = HID * (FF / QK);
    if down_dtype == DT_Q5K {
        put(&mut bufs, 8, f16_plane(rng, nb_d, 0.004, false));
        put(&mut bufs, 9, f16_plane(rng, nb_d, 0.004, false));
        put(&mut bufs, 10, rand_plane(rng, 12 * nb_d));
        put(&mut bufs, 11, rand_plane(rng, 32 * nb_d));
        put(&mut bufs, 12, rand_plane(rng, 128 * nb_d));
    } else {
        put(&mut bufs, 8, rand_plane(rng, 128 * nb_d));
        put(&mut bufs, 9, rand_plane(rng, 64 * nb_d));
        let sc: Vec<u8> = (0..16 * nb_d).map(|_| (((rng.next() >> 30) % 41) as i32 - 20) as i8 as u8).collect();
        put(&mut bufs, 10, sc);
        put(&mut bufs, 11, f16_plane(rng, nb_d, 0.004, false));
    }
    Expert { _bufs: bufs, planes, down_dtype }
}

// ---- f64 reference (scalar dequant) ----
fn f16d(p: *const u8) -> f64 {
    let b = unsafe { [*p, *p.add(1)] };
    half::f16::from_bits(u16::from_le_bytes(b)).to_f64()
}
fn scale_min_k4(q: &[u8], j: usize) -> (i32, i32) {
    if j < 4 {
        ((q[j] & 63) as i32, (q[j + 4] & 63) as i32)
    } else {
        (
            ((q[j + 4] & 0xF) | ((q[j - 4] >> 6) << 4)) as i32,
            ((q[j + 4] >> 4) | ((q[j] >> 6) << 4)) as i32,
        )
    }
}
/// Dequant block `b` of a matrix given its plane pointers: `kind` 4 = Q4_K {d,dm,sc,qs}, 5 = Q5_K {d,dm,sc,qh,qs}, 6 = Q6_K {ql,qh,sc,d}.
fn ref_block(kind: u32, pl: &[u64], b: usize, out: &mut [f64]) {
    let at = |i: usize, off: usize| (pl[i] as *const u8).wrapping_add(off);
    let sl = |p: *const u8, n: usize| unsafe { std::slice::from_raw_parts(p, n) };
    if kind == 4 || kind == 5 {
        let d = f16d(at(0, 2 * b));
        let dmin = f16d(at(1, 2 * b));
        let sc = sl(at(2, 12 * b), 12);
        let (qh, qs) = if kind == 5 { (sl(at(3, 32 * b), 32), sl(at(4, 128 * b), 128)) } else { (&[][..], sl(at(3, 128 * b), 128)) };
        for c in 0..4 {
            let (s0, m0) = scale_min_k4(sc, 2 * c);
            let (s1, m1) = scale_min_k4(sc, 2 * c + 1);
            for l in 0..32 {
                let mut lo = (qs[c * 32 + l] & 0xF) as i32;
                let mut hi = (qs[c * 32 + l] >> 4) as i32;
                if kind == 5 {
                    if qh[l] & (1 << (2 * c)) != 0 { lo += 16; }
                    if qh[l] & (2 << (2 * c)) != 0 { hi += 16; }
                }
                out[c * 64 + l] = d * s0 as f64 * lo as f64 - dmin * m0 as f64;
                out[c * 64 + 32 + l] = d * s1 as f64 * hi as f64 - dmin * m1 as f64;
            }
        }
    } else {
        let ql_all = sl(at(0, 128 * b), 128);
        let qh_all = sl(at(1, 64 * b), 64);
        let sc_all = sl(at(2, 16 * b), 16);
        let d = f16d(at(3, 2 * b));
        for n in 0..2 {
            let ql = &ql_all[64 * n..];
            let qh = &qh_all[32 * n..];
            let sc = &sc_all[8 * n..];
            for l in 0..32 {
                let is = l / 16;
                let q1 = ((ql[l] & 0xF) | ((qh[l] & 3) << 4)) as i32 - 32;
                let q2 = ((ql[l + 32] & 0xF) | (((qh[l] >> 2) & 3) << 4)) as i32 - 32;
                let q3 = ((ql[l] >> 4) | (((qh[l] >> 4) & 3) << 4)) as i32 - 32;
                let q4 = ((ql[l + 32] >> 4) | (((qh[l] >> 6) & 3) << 4)) as i32 - 32;
                out[128 * n + l] = d * (sc[is] as i8) as f64 * q1 as f64;
                out[128 * n + l + 32] = d * (sc[is + 2] as i8) as f64 * q2 as f64;
                out[128 * n + l + 64] = d * (sc[is + 4] as i8) as f64 * q3 as f64;
                out[128 * n + l + 96] = d * (sc[is + 6] as i8) as f64 * q4 as f64;
            }
        }
    }
}
fn ref_matvec(kind: u32, pl: &[u64], rows: usize, bpr: usize, x: &[f64]) -> Vec<f64> {
    let mut blk = vec![0f64; QK];
    (0..rows)
        .map(|r| {
            let mut s = 0.0;
            for c in 0..bpr {
                ref_block(kind, pl, r * bpr + c, &mut blk);
                s += blk.iter().zip(&x[c * QK..(c + 1) * QK]).map(|(w, v)| w * v).sum::<f64>();
            }
            s
        })
        .collect()
}
fn ref_expert(e: &Expert, x: &[f32]) -> Vec<f64> {
    let xd: Vec<f64> = x.iter().map(|&v| v as f64).collect();
    let g = ref_matvec(4, &e.planes[0..4], FF, HID / QK, &xd);
    let u = ref_matvec(4, &e.planes[4..8], FF, HID / QK, &xd);
    let h: Vec<f64> = g.iter().zip(&u).map(|(&g, &u)| g * u / (1.0 + (-g).exp())).collect();
    let (kind, pl) = if e.down_dtype == DT_Q5K { (5, &e.planes[8..13]) } else { (6, &e.planes[8..12]) };
    ref_matvec(kind, pl, HID, FF / QK, &h)
}

// ---- window buffer ----
struct Window {
    buf: Vec<u64>,
    cap: usize,
}
impl Window {
    fn new(cap_slots: usize, seq_cap: usize) -> Self {
        let bytes = size_of::<CpuExpDescHdr>() + cap_slots * size_of::<CpuExpSlot>() + seq_cap * HID * 4;
        Window { buf: vec![0u64; bytes.div_ceil(8)], cap: cap_slots }
    }
    fn hdr(&mut self) -> &mut CpuExpDescHdr {
        unsafe { &mut *(self.buf.as_mut_ptr() as *mut CpuExpDescHdr) }
    }
    fn slot(&mut self, i: usize) -> &mut CpuExpSlot {
        unsafe { &mut *((self.buf.as_mut_ptr() as *mut u8).add(size_of::<CpuExpDescHdr>()) as *mut CpuExpSlot).add(i) }
    }
    fn x(&mut self) -> &mut [f32] {
        unsafe {
            let p = (self.buf.as_mut_ptr() as *mut u8).add(size_of::<CpuExpDescHdr>() + self.cap * size_of::<CpuExpSlot>()) as *mut f32;
            std::slice::from_raw_parts_mut(p, 16 * HID)
        }
    }
}

/// `sel[t]` = list of (expert index, weight) in ascending j. x rows are `xs[t]`.
fn run_window(experts: &[Expert], sel: &[Vec<(usize, f32)>], xs: &[Vec<f32>], numerics: u32) -> Vec<f32> {
    let n: usize = sel.iter().map(|s| s.len()).sum();
    let mut w = Window::new(n.max(1), sel.len());
    let h = w.hdr();
    *h = CpuExpDescHdr {
        seq: 1, n_slots: n as u32, seq_len: sel.len() as u32, hidden: HID as u32, ff: FF as u32,
        down_dtype: experts[0].down_dtype, numerics, cap_slots: n.max(1) as u32,
    };
    let mut i = 0;
    for (t, s) in sel.iter().enumerate() {
        for (j, &(e, wt)) in s.iter().enumerate() {
            *w.slot(i) = CpuExpSlot { tok: t as u32, j: j as u32, expert: e as u32, weight: wt, planes: experts[e].planes };
            i += 1;
        }
        w.x()[t * HID..(t + 1) * HID].copy_from_slice(&xs[t]);
    }
    let mut y = vec![0f32; sel.len() * HID];
    unsafe { cpu_expert_eval(w.buf.as_ptr() as *const CpuExpDescHdr, &mut y).expect("eval") };
    y
}

fn rel_l2(a: &[f32], r: &[f64]) -> f64 {
    let num: f64 = a.iter().zip(r).map(|(&a, &r)| (a as f64 - r).powi(2)).sum();
    let den: f64 = r.iter().map(|r| r * r).sum();
    (num / den).sqrt()
}

fn make_x(rng: &mut Rng) -> Vec<f32> {
    (0..HID).map(|_| rng.unit() * 2.0).collect()
}

fn acc_case(down_dtype: u32, numerics: u32, tag: &str, mode: &str, max: f64, max_s: &str) {
    let mut rng = Rng(0x1234_5678_9ABC_DEF1 ^ (down_dtype as u64) << 8 ^ numerics as u64);
    let experts: Vec<Expert> = (0..4).map(|_| make_expert(&mut rng, down_dtype)).collect();
    let xs: Vec<Vec<f32>> = (0..3).map(|_| make_x(&mut rng)).collect();
    let sel: Vec<Vec<(usize, f32)>> = vec![
        vec![(0, 0.6), (1, 0.4)],
        vec![(1, 0.5), (2, 0.3), (3, 0.2)],
        vec![(0, 0.25), (3, 0.75)],
    ];
    let y = run_window(&experts, &sel, &xs, numerics);
    let mut r = vec![0f64; 3 * HID];
    for (t, s) in sel.iter().enumerate() {
        for &(e, wt) in s {
            let z = ref_expert(&experts[e], &xs[t]);
            for (k, v) in z.iter().enumerate() {
                r[t * HID + k] += wt as f64 * v;
            }
        }
    }
    let rl2 = rel_l2(&y, &r);
    let ok = rl2 <= max;
    println!("[LAIATH] CPU_EXPERT_ACC mode={mode} down={tag} rel_l2={rl2:.3e} max={max_s} ok={}", ok as i32);
    assert!(ok, "mode={mode} down={tag} rel_l2={rl2} > {max}");
}

fn require_isa() -> bool {
    if !isa_ok() {
        println!("[LAIATH] CPU_EXPERT_SKIP reason=no_avx2_fma_f16c_avxvnni");
        return false;
    }
    true
}

#[laiath_test_macros::laiath_test(
    wl="ALL", suite="CI", tier="T2", status="active", needs_gpu="inference",
    model="model-agnostic", feature="cpu-expert", exe="none", api="none",
    judgment="deterministic-assert",
)]
#[test]
fn cpu_expert_accuracy_vs_f64() {
    if !require_isa() { return; }
    acc_case(DT_Q5K, NUM_INT8, "q5k", "int8", 3e-2, "3e-2");
    acc_case(DT_Q6K, NUM_INT8, "q6k", "int8", 3e-2, "3e-2");
    acc_case(DT_Q5K, NUM_F32, "q5k", "f32", 1e-5, "1e-5");
    acc_case(DT_Q6K, NUM_F32, "q6k", "f32", 1e-5, "1e-5");
}

#[laiath_test_macros::laiath_test(
    wl="ALL", suite="CI", tier="T2", status="active", needs_gpu="inference",
    model="model-agnostic", feature="cpu-expert", exe="none", api="none",
    judgment="deterministic-assert",
)]
#[test]
fn cpu_expert_m_invariance() {
    if !require_isa() { return; }
    let mut all_ok = true;
    for numerics in [NUM_INT8, NUM_F32] {
        for dt in [DT_Q5K, DT_Q6K] {
            let mut rng = Rng(0xABCD_0000_1111_2222 ^ (dt as u64) << 4 ^ numerics as u64);
            let experts: Vec<Expert> = (0..4).map(|_| make_expert(&mut rng, dt)).collect();
            let xs: Vec<Vec<f32>> = (0..3).map(|_| make_x(&mut rng)).collect();
            // expert 1 is shared by all three tokens (M=3 group), expert 0 by two, 2/3 by one each (M=1 group).
            let sel: Vec<Vec<(usize, f32)>> = vec![
                vec![(1, 0.4), (0, 0.35), (2, 0.25)],
                vec![(1, 0.5), (0, 0.5)],
                vec![(3, 0.2), (1, 0.8)],
            ];
            let y3 = run_window(&experts, &sel, &xs, numerics);
            let mut y1 = Vec::new();
            for t in 0..3 {
                y1.extend(run_window(&experts, &[sel[t].clone()], &[xs[t].clone()], numerics));
            }
            let same = y3.iter().zip(&y1).all(|(a, b)| a.to_bits() == b.to_bits());
            all_ok &= same;
            assert!(same, "M=3 != 3 x M=1 (numerics={numerics}, down_dtype={dt})");
        }
    }
    // The combined line with workers1_vs_4 (pool) is printed by cpu_expert_pool_test (WP-C2).
    println!(
        "[LAIATH] CPU_EXPERT_M_INVARIANCE modes=int8,f32 downs=q5k,q6k m3_vs_m1={} ok={}",
        if all_ok { "bitexact" } else { "DIFF" },
        all_ok as i32
    );
}

#[laiath_test_macros::laiath_test(
    wl="ALL", suite="CI", tier="T2", status="active", needs_gpu="inference",
    model="model-agnostic", feature="cpu-expert", exe="none", api="none",
    judgment="deterministic-assert",
)]
#[test]
fn cpu_desc_layout() {
    let l = cpp_layout();
    assert_eq!(l[0], size_of::<CpuExpDescHdr>() as u64, "hdr size");
    assert_eq!(l[1], size_of::<CpuExpSlot>() as u64, "slot size");
    assert_eq!(l[2], offset_of!(CpuExpSlot, weight) as u64, "slot.weight");
    assert_eq!(l[3], offset_of!(CpuExpSlot, planes) as u64, "slot.planes");
    assert_eq!(l[4], size_of::<CpuExpResult>() as u64, "result size");
    assert_eq!(l[6], CPUEXP_NPLANES as u64, "nplanes");
    assert_eq!(size_of::<CpuExpDescHdr>(), 32);
    assert_eq!(size_of::<CpuExpSlot>(), 120);
    assert_eq!(offset_of!(CpuExpDescHdr, seq), 0);
    assert_eq!(offset_of!(CpuExpDescHdr, n_slots), 4);
    assert_eq!(offset_of!(CpuExpDescHdr, cap_slots), 28);
    assert_eq!(offset_of!(CpuExpResult, done_seq), 0);
    assert_eq!(offset_of!(CpuExpResult, n_rows), 4);
}

#[cfg(test)]
mod __laiath_dump {
    laiath_test_meta::dump_meta_test!();
}
