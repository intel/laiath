// Copyright (C) 2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0

//! Muse-Glimmer IQ3_XXS m-row verify entries (sycl/esimd_muse_glimmer_verify_iq3xxs.cpp): row invariance, run-to-run
//! determinism, the AR decode entry and an f64 reference.
//!
//! Entries (dequant.rs), the ones the verify forward calls (LGRF lib, sycl/esimd_muse_glimmer_verify_iq3xxs_pair_lgrf.cpp):
//! `laiath_muse_glimmer_verify_iq3xxs_qgate_pair_lgrf` (two 4096 x 6656), `_attn_out_lgrf` (6656 x 4096),
//! `_ffn_gate_up_lgrf` (two 19968 x 6656), `_ffn_down_lgrf` (6656 x 19968); and the main-DLL entries the LGRF entries
//! call for an output that is not 16-byte aligned: `laiath_muse_glimmer_verify_iq3xxs_qgate_pair`, `_attn_out`,
//! `_ffn_gate_up`, `_ffn_down`; and the DPAS entries (sycl/esimd_muse_glimmer_verify_iq3xxs_dpas_lgrf.cpp, their own
//! numerics class): `laiath_muse_glimmer_verify_iq3xxs_qgate_pair_dpas_lgrf`, `_ffn_gate_up_dpas_lgrf`,
//! `_attn_out_dpas_lgrf`, `_ffn_down_dpas_lgrf` (with its 3 x 16 x 6656 float scratch). Input f32 [m, ncols], output f32
//! [m, nrows], m 1..=16.
//!
//! Each test, on seeded synthetic IQ3_XXS weights and a pool of 16 input vectors (N(0, 1); vectors 3 and 11 carry 8
//! outlier channels of magnitude 40..75):
//!   ROWS     for every m in 1..=16 and each rotation k in 0..16 the input row r is pool vector (r + k) % 16, so
//!            every vector visits every row position; output row r must be bit-equal to row (r + k) % 16 of the m = 16,
//!            k = 0 run, and the output words past m * nrows keep their sentinel.
//!   FLIP     positive control at m = 3: flipping mantissa bit 22 of one channel of input row 1 changes output row 1
//!            and leaves rows 0 and 2 bit-equal.
//!   R2R      the m = 16, k = 0 launch twice: byte-identical.
//!   AR       each pool vector through the entry the AR decode runs for the op (q + gate: `_decode_m1_pair`, attn out:
//!            `_decode_m1_attn_out`, ffn gate + up: `_decode_m1_ffn_gate_up`, ffn down: `laiath_dequant_matvec_iq3_xxs`):
//!            bit-equal to the verify row (maxdev printed). DPAS entries: maxdev printed, no bit-equality assert (their
//!            element-wise bound against an f64 reference is in pytorch_reference_test.rs).
//!   DECLINE  DPAS entries only: an output 4-byte but not 16-byte aligned (and for ffn down a scratch one float short)
//!            returns -1 with outputs and scratch untouched.
//!   REF      every row of the m = 16 run against an f64 dot of the exact dequantized weights
//!            (`laiath_model::dequant_ref::dequant_row(18, ..)`, exact in f32 for these weights): cosine >= 0.9999 and
//!            max |y - exact| / max |exact| <= 1e-4.
//! The tests panic when no GPU is found (`GpuDevice::init().expect`), never self-skip.
//!
//! Run: cd laiath && cargo test --release -p laiath-kernels --features sycl --test gpu_muse_glimmer_verify_rows_test --
//!      iq3xxs_qgate_pair_rows iq3xxs_attn_out_rows iq3xxs_ffn_gate_up_rows iq3xxs_ffn_down_rows
//!      iq3xxs_attn_out_lgrf_rows iq3xxs_ffn_down_lgrf_rows iq3xxs_qgate_pair_main_rows iq3xxs_ffn_gate_up_main_rows
//!      iq3xxs_qgate_pair_dpas_rows iq3xxs_ffn_gate_up_dpas_rows iq3xxs_attn_out_dpas_rows iq3xxs_ffn_down_dpas_rows
//!      --exact --nocapture --test-threads=1

#![cfg(feature = "sycl")]

use laiath_kernels::dequant;
use laiath_kernels::dequant_iq;
use laiath_kernels::gpu::{DeviceBuffer, GpuDevice};

const BB: usize = 98;
const MMAX: usize = 16;
const PAD: usize = 64;
const SENT: u32 = 0x7fc0_beef;

/// QGate and GateUp run the LGRF pair entries, AttnOut and Down the main-DLL entries; AttnOutL and DownL the LGRF
/// entries; QGateM and GateUpM the main-DLL pair entries (the unaligned-output fallback of the LGRF pair entries);
/// QGateD, GateUpD, AttnOutD and DownD the DPAS entries (sycl/esimd_muse_glimmer_verify_iq3xxs_dpas_lgrf.cpp, their own
/// numerics class: the AR step reports the deviation instead of asserting bit equality).
#[derive(Clone, Copy, PartialEq)]
enum Op { QGate, AttnOut, GateUp, Down, AttnOutL, DownL, QGateM, GateUpM, QGateD, GateUpD, AttnOutD, DownD }

/// The ffn down DPAS scratch: three K-slice planes of 16 x 6656 floats.
const DP_SCRATCH: usize = 3 * 16 * 6656;

impl Op {
    fn name(self) -> &'static str {
        match self {
            Op::QGate => "qgate_pair", Op::AttnOut => "attn_out", Op::GateUp => "ffn_gate_up", Op::Down => "ffn_down",
            Op::AttnOutL => "attn_out_lgrf", Op::DownL => "ffn_down_lgrf", Op::QGateM => "qgate_pair_main",
            Op::GateUpM => "ffn_gate_up_main", Op::QGateD => "qgate_pair_dpas", Op::GateUpD => "ffn_gate_up_dpas",
            Op::AttnOutD => "attn_out_dpas", Op::DownD => "ffn_down_dpas",
        }
    }
    /// The op whose weight shape, seed and AR decode entry this entry shares.
    fn base(self) -> Op {
        match self {
            Op::AttnOutL | Op::AttnOutD => Op::AttnOut, Op::DownL | Op::DownD => Op::Down, Op::QGateM | Op::QGateD => Op::QGate,
            Op::GateUpM | Op::GateUpD => Op::GateUp, o => o,
        }
    }
    fn dpas(self) -> bool { matches!(self, Op::QGateD | Op::GateUpD | Op::AttnOutD | Op::DownD) }
    fn shape(self) -> (usize, usize) {
        match self.base() { Op::QGate => (4096, 6656), Op::AttnOut => (6656, 4096), Op::GateUp => (19968, 6656), _ => (6656, 19968) }
    }
    fn nweights(self) -> usize { if matches!(self.base(), Op::QGate | Op::GateUp) { 2 } else { 1 } }
    fn seed(self) -> u64 {
        match self.base() { Op::QGate => 0x4d47_5646_5147_0001, Op::AttnOut => 0x4d47_5646_414f_0001, Op::GateUp => 0x4d47_5646_4655_0001, _ => 0x4d47_5646_444e_0001 }
    }
}

/// Verify entry of `op`: m rows of `x` into `y0` (and `y1` for the pair ops); `s` / `sn` = the DPAS ffn down scratch.
#[allow(clippy::too_many_arguments)]
unsafe fn verify(op: Op, w0: *const u8, w1: *const u8, x: *const f32, y0: *mut f32, y1: *mut f32, s: *mut f32, sn: i32, m: i32) -> i32 {
    let (nr, nc) = op.shape();
    let (nr, nc) = (nr as i32, nc as i32);
    unsafe {
        match op {
            Op::QGate => dequant::laiath_muse_glimmer_verify_iq3xxs_qgate_pair_lgrf(w0, w1, x, y0, y1, m, nr, nc),
            Op::AttnOut => dequant::laiath_muse_glimmer_verify_iq3xxs_attn_out(w0, x, y0, m, nr, nc),
            Op::GateUp => dequant::laiath_muse_glimmer_verify_iq3xxs_ffn_gate_up_lgrf(w0, w1, x, y0, y1, m, nr, nc),
            Op::Down => dequant::laiath_muse_glimmer_verify_iq3xxs_ffn_down(w0, x, y0, m, nr, nc),
            Op::AttnOutL => dequant::laiath_muse_glimmer_verify_iq3xxs_attn_out_lgrf(w0, x, y0, m, nr, nc),
            Op::DownL => dequant::laiath_muse_glimmer_verify_iq3xxs_ffn_down_lgrf(w0, x, y0, m, nr, nc),
            Op::QGateM => dequant::laiath_muse_glimmer_verify_iq3xxs_qgate_pair(w0, w1, x, y0, y1, m, nr, nc),
            Op::GateUpM => dequant::laiath_muse_glimmer_verify_iq3xxs_ffn_gate_up(w0, w1, x, y0, y1, m, nr, nc),
            Op::QGateD => dequant::laiath_muse_glimmer_verify_iq3xxs_qgate_pair_dpas_lgrf(w0, w1, x, y0, y1, m, nr, nc),
            Op::GateUpD => dequant::laiath_muse_glimmer_verify_iq3xxs_ffn_gate_up_dpas_lgrf(w0, w1, x, y0, y1, m, nr, nc),
            Op::AttnOutD => dequant::laiath_muse_glimmer_verify_iq3xxs_attn_out_dpas_lgrf(w0, x, y0, m, nr, nc),
            Op::DownD => dequant::laiath_muse_glimmer_verify_iq3xxs_ffn_down_dpas_lgrf(w0, x, y0, s, sn, m, nr, nc),
        }
    }
}

/// The entry the AR decode runs for `op` on one input row.
unsafe fn ar_decode(op: Op, w0: *const u8, w1: *const u8, x: *const f32, y0: *mut f32, y1: *mut f32) -> i32 {
    let (nr, nc) = op.shape();
    let (nr, nc) = (nr as i32, nc as i32);
    unsafe {
        match op.base() {
            Op::QGate => dequant::laiath_muse_glimmer_iq3xxs_decode_m1_pair(w0, w1, x, y0, y1, nr, nc),
            Op::AttnOut => dequant::laiath_muse_glimmer_iq3xxs_decode_m1_attn_out(w0, x, y0, nr, nc),
            Op::GateUp => dequant::laiath_muse_glimmer_iq3xxs_decode_m1_ffn_gate_up(w0, w1, x, y0, y1, nr, nc),
            _ => dequant_iq::laiath_dequant_matvec_iq3_xxs(w0, x, y0, nr, nc),
        }
    }
}

/// Seeded synthetic IQ3_XXS weight `[nr, nc / 256, 98]` (as `mg_iq3_synth_weight` in pytorch_reference_test.rs):
/// fp16 d = 2^e * (1 + f) with e in -13..-6, the aux scale nibble of the 8 sub-blocks walking 0..15, random grid and
/// sign ids.
fn synth_weight(nr: usize, nc: usize, next: &mut impl FnMut() -> u64) -> Vec<u8> {
    let nblk = nr * (nc / 256);
    let mut w: Vec<u8> = vec![0u8; nblk * BB];
    for c in w.chunks_exact_mut(2) { c.copy_from_slice(&(next() as u16).to_le_bytes()); }
    for b in 0..nblk {
        let blk = &mut w[b * BB..(b + 1) * BB];
        let e = -13 + (next() % 8) as i32;
        let f = (next() >> 40) as f32 / (1u64 << 24) as f32;
        let d = half::f16::from_f32((1.0 + f) * 2f32.powi(e)).to_bits().to_le_bytes();
        blk[0] = d[0];
        blk[1] = d[1];
        for s in 0..8usize {
            let o = 66 + 4 * s + 3;
            blk[o] = (blk[o] & 0x0f) | ((((b * 8 + s) % 16) as u8) << 4);
        }
    }
    w
}

struct Bufs {
    nr: usize,
    nc: usize,
    nw: usize,
    w: Vec<DeviceBuffer<u8>>,
    wh: Vec<Vec<u8>>,
    x: DeviceBuffer<f32>,
    y: Vec<DeviceBuffer<f32>>,
    s: DeviceBuffer<f32>,
    pool: Vec<Vec<f32>>,
}

impl Bufs {
    fn new(gpu: &GpuDevice, op: Op) -> Bufs {
        let (nr, nc) = op.shape();
        let nw = op.nweights();
        let mut st = op.seed();
        let mut next = move || { st ^= st << 13; st ^= st >> 7; st ^= st << 17; st };
        let wh: Vec<Vec<u8>> = (0..nw).map(|_| synth_weight(nr, nc, &mut next)).collect();
        if nw == 2 { assert_ne!(wh[0], wh[1], "{}: the two synthetic weights must differ", op.name()); }
        let mut gauss = || {
            let u1 = ((next() >> 11) as f64 + 1.0) / (1u64 << 53) as f64;
            let u2 = (next() >> 11) as f64 / (1u64 << 53) as f64;
            ((-2.0 * u1.ln()).sqrt() * (2.0 * std::f64::consts::PI * u2).cos()) as f32
        };
        let mut pool: Vec<Vec<f32>> = (0..MMAX).map(|_| (0..nc).map(|_| gauss()).collect()).collect();
        for &i in &[3usize, 11] {
            for k in 0..8usize {
                let ch = (k * 797 + 131 + i * 53) % nc;
                pool[i][ch] = if k % 2 == 0 { 40.0 + 5.0 * k as f32 } else { -(40.0 + 5.0 * k as f32) };
            }
        }
        let w: Vec<DeviceBuffer<u8>> = wh.iter().map(|h| {
            let d = gpu.alloc::<u8>(h.len()).expect("alloc w");
            d.copy_from_host(h).expect("h2d w");
            d
        }).collect();
        let x = gpu.alloc::<f32>(MMAX * nc).expect("alloc x");
        let y: Vec<DeviceBuffer<f32>> = (0..nw).map(|_| gpu.alloc::<f32>(MMAX * nr + PAD).expect("alloc y")).collect();
        let s = gpu.alloc::<f32>(DP_SCRATCH).expect("alloc scratch");
        Bufs { nr, nc, nw, w, wh, x, y, s, pool }
    }

    fn w1(&self) -> *const u8 { self.w[self.nw - 1].as_ptr() }
    fn y1(&self) -> *mut f32 { self.y[self.nw - 1].as_mut_ptr() }

    /// Uploads `rows` as input rows 0.., fills the outputs with the sentinel, runs the verify entry at m = rows.len()
    /// and returns every output buffer (MMAX * nr + PAD words each).
    fn run(&self, gpu: &GpuDevice, op: Op, rows: &[&[f32]]) -> Vec<Vec<f32>> {
        let mut xh = vec![0f32; MMAX * self.nc];
        for (r, v) in rows.iter().enumerate() { xh[r * self.nc..(r + 1) * self.nc].copy_from_slice(v); }
        self.x.copy_from_host(&xh).expect("h2d x");
        let sentinel = vec![f32::from_bits(SENT); MMAX * self.nr + PAD];
        for d in &self.y { d.copy_from_host(&sentinel).expect("h2d sentinel"); }
        let rc = unsafe {
            verify(op, self.w[0].as_ptr(), self.w1(), self.x.as_ptr(), self.y[0].as_mut_ptr(), self.y1(), self.s.as_mut_ptr(),
                DP_SCRATCH as i32, rows.len() as i32)
        };
        assert_eq!(rc, 0, "{} m={}: rc {rc}", op.name(), rows.len());
        gpu.sync();
        let out: Vec<Vec<f32>> = self.y.iter().map(|d| {
            let mut h = vec![0f32; MMAX * self.nr + PAD];
            d.copy_to_host(&mut h).expect("d2h y");
            h
        }).collect();
        for (s, h) in out.iter().enumerate() {
            let touched = h[rows.len() * self.nr..].iter().filter(|v| v.to_bits() != SENT).count();
            assert_eq!(touched, 0, "{} m={} out{s}: {touched} words past m * nrows written", op.name(), rows.len());
        }
        out
    }
}

fn bits_diff(a: &[f32], b: &[f32]) -> usize { a.iter().zip(b.iter()).filter(|(p, q)| p.to_bits() != q.to_bits()).count() }

/// Serializes the tests when run on parallel threads: each `GpuDevice` drop shuts the process-wide runtime down.
static GPU_LOCK: std::sync::Mutex<()> = std::sync::Mutex::new(());

fn rows_test(op: Op) {
    let _serial = GPU_LOCK.lock().unwrap_or_else(|e| e.into_inner());  // dropped after `gpu`
    let gpu = GpuDevice::init().expect("GPU init");
    let b = Bufs::new(&gpu, op);
    let (nr, nc) = (b.nr, b.nc);
    let tag = op.name();
    let pool: Vec<&[f32]> = b.pool.iter().map(|v| v.as_slice()).collect();

    // Base: m = 16, rotation 0 (row i = pool vector i); R2R: the same launch again, byte-identical.
    let base = b.run(&gpu, op, &pool);
    let again = b.run(&gpu, op, &pool);
    for s in 0..b.nw {
        let d = bits_diff(&base[s][..MMAX * nr], &again[s][..MMAX * nr]);
        assert_eq!(d, 0, "{tag} R2R out{s}: {d} words differ between two identical launches");
    }
    println!("MGVFY {tag} R2R: two m=16 launches byte-identical ({} words x {} outputs)", MMAX * nr, b.nw);

    // ROWS: every m, every rotation; row r equals base row (r + k) % 16 bit for bit.
    for m in 1..=MMAX {  // every served m: each m-chunk template instance and every slot of it is stored and checked
        for k in 0..MMAX {
            let rows: Vec<&[f32]> = (0..m).map(|r| pool[(r + k) % MMAX]).collect();
            let out = b.run(&gpu, op, &rows);
            for s in 0..b.nw {
                for r in 0..m {
                    let i = (r + k) % MMAX;
                    let d = bits_diff(&out[s][r * nr..(r + 1) * nr], &base[s][i * nr..(i + 1) * nr]);
                    assert_eq!(d, 0, "{tag} ROWS m={m} k={k} out{s} row {r} (vector {i}): {d} words differ from the m=16 row");
                }
            }
        }
        println!("MGVFY {tag} ROWS m={m}: all 16 rotations bit-equal to the m=16 rows, sentinel past m*nrows intact");
    }

    // FLIP: flip mantissa bit 22 of one channel of input row 1 at m = 3; row 1 changes, rows 0 and 2 do not.
    {
        let mut v1 = pool[1].to_vec();
        let ch = (nc / 3) | 1;
        v1[ch] = f32::from_bits(v1[ch].to_bits() ^ (1u32 << 22));
        let rows: Vec<&[f32]> = vec![pool[0], v1.as_slice(), pool[2]];
        let out = b.run(&gpu, op, &rows);
        for s in 0..b.nw {
            let d0 = bits_diff(&out[s][..nr], &base[s][..nr]);
            let d1 = bits_diff(&out[s][nr..2 * nr], &base[s][nr..2 * nr]);
            let d2 = bits_diff(&out[s][2 * nr..3 * nr], &base[s][2 * nr..3 * nr]);
            assert_eq!(d0, 0, "{tag} FLIP out{s}: row 0 changed in {d0} words");
            assert_eq!(d2, 0, "{tag} FLIP out{s}: row 2 changed in {d2} words");
            assert!(d1 > 0, "{tag} FLIP out{s}: row 1 did not change (positive control)");
            println!("MGVFY {tag} FLIP out{s}: row 1 changed in {d1} of {nr} words, rows 0 and 2 bit-equal");
        }
    }

    // AR: each pool vector through the AR decode entry; bit-equal to the verify row.
    {
        let d_x1 = gpu.alloc::<f32>(nc).expect("alloc x1");
        let d_a: Vec<DeviceBuffer<f32>> = (0..b.nw).map(|_| gpu.alloc::<f32>(nr).expect("alloc ar y")).collect();
        let mut maxdev = 0f64;
        let mut ndiff = 0usize;
        for i in 0..MMAX {
            d_x1.copy_from_host(pool[i]).expect("h2d x1");
            let a1 = d_a[b.nw - 1].as_mut_ptr();
            let rc = unsafe { ar_decode(op, b.w[0].as_ptr(), b.w1(), d_x1.as_ptr(), d_a[0].as_mut_ptr(), a1) };
            assert_eq!(rc, 0, "{tag} AR vector {i}: rc {rc}");
            gpu.sync();
            for s in 0..b.nw {
                let mut h = vec![0f32; nr];
                d_a[s].copy_to_host(&mut h).expect("d2h ar");
                let v = &base[s][i * nr..(i + 1) * nr];
                ndiff += bits_diff(&h, v);
                for (p, q) in h.iter().zip(v.iter()) { maxdev = maxdev.max((*p as f64 - *q as f64).abs()); }
            }
        }
        println!("MGVFY {tag} AR: verify rows vs AR decode entry over 16 vectors: {ndiff} words differ, maxdev={maxdev:e}");
        if !op.dpas() {
            assert_eq!(ndiff, 0, "{tag} AR: verify rows not bit-equal to the AR decode entry (maxdev {maxdev:e})");
        }
    }

    // DECLINE (DPAS entries): an output 4-byte but not 16-byte aligned, and for ffn down a scratch one float short,
    // return -1 with the outputs (and scratch) untouched: the DPAS entries never fall back to another entry.
    if op.dpas() {
        let sentinel = vec![f32::from_bits(SENT); MMAX * nr + PAD];
        let s_sentinel = vec![f32::from_bits(SENT); DP_SCRATCH];
        let (y0, y1, sp) = (b.y[0].as_mut_ptr(), b.y1(), b.s.as_mut_ptr());
        let mut cases: Vec<(&str, *mut f32, *mut f32, i32)> = vec![("output0_not16", unsafe { y0.add(1) }, y1, DP_SCRATCH as i32)];
        if b.nw == 2 { cases.push(("output1_not16", y0, unsafe { y1.add(3) }, DP_SCRATCH as i32)); }
        if op == Op::DownD { cases.push(("scratch_short", y0, y1, DP_SCRATCH as i32 - 1)); }
        for (name, p0, p1, sn) in cases {
            for d in &b.y { d.copy_from_host(&sentinel).expect("h2d sentinel"); }
            b.s.copy_from_host(&s_sentinel).expect("h2d scratch sentinel");
            let rc = unsafe { verify(op, b.w[0].as_ptr(), b.w1(), b.x.as_ptr(), p0, p1, sp, sn, 3) };
            gpu.sync();
            assert_eq!(rc, -1, "{tag} DECLINE {name}: rc {rc}");
            let mut touched = 0usize;
            for d in &b.y {
                let mut h = vec![0f32; MMAX * nr + PAD];
                d.copy_to_host(&mut h).expect("d2h y");
                touched += h.iter().filter(|v| v.to_bits() != SENT).count();
            }
            let mut hs = vec![0f32; DP_SCRATCH];
            b.s.copy_to_host(&mut hs).expect("d2h scratch");
            touched += hs.iter().filter(|v| v.to_bits() != SENT).count();
            assert_eq!(touched, 0, "{tag} DECLINE {name}: {touched} words written");
            println!("MGVFY {tag} DECLINE {name}: rc -1, outputs and scratch untouched");
        }
    }

    // REF: every row of the m = 16 run against the f64 dot of the exact dequantized weights.
    {
        let rb = (nc / 256) * BB;
        let mut wrow = vec![0f32; nc];
        for s in 0..b.nw {
            let (mut gr, mut g2, mut r2, mut mx, mut rmax) = (0f64, 0f64, 0f64, 0f64, 0f64);
            for n in 0..nr {
                laiath_model::dequant_ref::dequant_row(18, &b.wh[s][n * rb..(n + 1) * rb], &mut wrow).expect("dequant_row(18)");
                for (i, v) in pool.iter().enumerate() {
                    let exact: f64 = wrow.iter().zip(v.iter()).map(|(a, c)| *a as f64 * *c as f64).sum();
                    let a = base[s][i * nr + n] as f64;
                    assert!(a.is_finite(), "{tag} REF out{s}: row {i} col {n} not finite");
                    gr += a * exact; g2 += a * a; r2 += exact * exact;
                    mx = mx.max((a - exact).abs()); rmax = rmax.max(exact.abs());
                }
            }
            let cos = gr / (g2.sqrt() * r2.sqrt()).max(1e-30);
            let rel = mx / rmax.max(1e-30);
            println!("MGVFY {tag} REF out{s}: cos={cos:.9} relmax={rel:.3e} (16 rows x {nr})");
            assert!(cos >= 0.9999 && rel <= 1e-4, "{tag} REF out{s}: cos {cos} relmax {rel}");
        }
    }
    println!("*** PASS *** {tag}_rows");
}

#[laiath_test_macros::laiath_test(
    wl="ALL", suite="CI", tier="T2", status="active", needs_gpu="inference",
    model="model-agnostic", feature="M5-spec-decode", exe="none", api="none",
    judgment="deterministic-assert",
)]
#[test]
fn iq3xxs_qgate_pair_rows() { rows_test(Op::QGate); }

#[laiath_test_macros::laiath_test(
    wl="ALL", suite="CI", tier="T2", status="active", needs_gpu="inference",
    model="model-agnostic", feature="M5-spec-decode", exe="none", api="none",
    judgment="deterministic-assert",
)]
#[test]
fn iq3xxs_attn_out_rows() { rows_test(Op::AttnOut); }

#[laiath_test_macros::laiath_test(
    wl="ALL", suite="CI", tier="T2", status="active", needs_gpu="inference",
    model="model-agnostic", feature="M5-spec-decode", exe="none", api="none",
    judgment="deterministic-assert",
)]
#[test]
fn iq3xxs_ffn_gate_up_rows() { rows_test(Op::GateUp); }

#[laiath_test_macros::laiath_test(
    wl="ALL", suite="CI", tier="T2", status="active", needs_gpu="inference",
    model="model-agnostic", feature="M5-spec-decode", exe="none", api="none",
    judgment="deterministic-assert",
)]
#[test]
fn iq3xxs_ffn_down_rows() { rows_test(Op::Down); }

#[laiath_test_macros::laiath_test(
    wl="ALL", suite="CI", tier="T2", status="active", needs_gpu="inference",
    model="model-agnostic", feature="M5-spec-decode", exe="none", api="none",
    judgment="deterministic-assert",
)]
#[test]
fn iq3xxs_attn_out_lgrf_rows() { rows_test(Op::AttnOutL); }

#[laiath_test_macros::laiath_test(
    wl="ALL", suite="CI", tier="T2", status="active", needs_gpu="inference",
    model="model-agnostic", feature="M5-spec-decode", exe="none", api="none",
    judgment="deterministic-assert",
)]
#[test]
fn iq3xxs_ffn_down_lgrf_rows() { rows_test(Op::DownL); }

#[laiath_test_macros::laiath_test(
    wl="ALL", suite="CI", tier="T2", status="active", needs_gpu="inference",
    model="model-agnostic", feature="M5-spec-decode", exe="none", api="none",
    judgment="deterministic-assert",
)]
#[test]
fn iq3xxs_qgate_pair_main_rows() { rows_test(Op::QGateM); }

#[laiath_test_macros::laiath_test(
    wl="ALL", suite="CI", tier="T2", status="active", needs_gpu="inference",
    model="model-agnostic", feature="M5-spec-decode", exe="none", api="none",
    judgment="deterministic-assert",
)]
#[test]
fn iq3xxs_ffn_gate_up_main_rows() { rows_test(Op::GateUpM); }

#[laiath_test_macros::laiath_test(
    wl="ALL", suite="CI", tier="T2", status="active", needs_gpu="inference",
    model="model-agnostic", feature="M5-spec-decode", exe="none", api="none",
    judgment="deterministic-assert",
)]
#[test]
fn iq3xxs_qgate_pair_dpas_rows() { rows_test(Op::QGateD); }

#[laiath_test_macros::laiath_test(
    wl="ALL", suite="CI", tier="T2", status="active", needs_gpu="inference",
    model="model-agnostic", feature="M5-spec-decode", exe="none", api="none",
    judgment="deterministic-assert",
)]
#[test]
fn iq3xxs_ffn_gate_up_dpas_rows() { rows_test(Op::GateUpD); }

#[laiath_test_macros::laiath_test(
    wl="ALL", suite="CI", tier="T2", status="active", needs_gpu="inference",
    model="model-agnostic", feature="M5-spec-decode", exe="none", api="none",
    judgment="deterministic-assert",
)]
#[test]
fn iq3xxs_attn_out_dpas_rows() { rows_test(Op::AttnOutD); }

#[laiath_test_macros::laiath_test(
    wl="ALL", suite="CI", tier="T2", status="active", needs_gpu="inference",
    model="model-agnostic", feature="M5-spec-decode", exe="none", api="none",
    judgment="deterministic-assert",
)]
#[test]
fn iq3xxs_ffn_down_dpas_rows() { rows_test(Op::DownD); }

// ---------------------------------------------------------------------------------------------------------------------
// K/V projections and lm_head: the m-row verify entries the design names for them.
//   K, V (Q8_0 SoA 256 x 6656): `laiath_muse_glimmer_verify_q8_0_kv_soa` (sycl/esimd_q8_0_matvec_decode_m1_soa.cpp,
//        one launch for the m rows); bit-equal to the AR decode entry `laiath_muse_glimmer_q8_0_kv_decode_m1_soa`.
//   lm_head (Q4_K SoA 202048 x 6656): new `laiath_muse_glimmer_verify_q4k_lm_head`
//        (sycl/esimd_muse_glimmer_verify_kv_head.cpp); vs the AR decode entry `laiath_muse_glimmer_q4k_lm_head_m1_soa`
//        within the same 1e-5 tolerance (backend mad formation differs for the first row of each thread in the m = 1
//        entry; the AR line prints the row % 4 histogram of the differing words of vector 0).
//        (`laiath_dequant_matvec_q4_k_soa_aosparity_m` declines this shape with rc -2.)
// Each test runs ROWS (every m in 1..=16 x 16 rotations, sentinel past m * nrows), FLIP, R2R and AR (K, V bit-equal;
// lm_head within the tolerance) as the IQ3_XXS tests above; K and V also run REF (f64 dot, cosine >= 0.9999, max |y - exact| / max |exact| <= 1e-4); the lm_head f64
// reference is `test_muse_glimmer_verify_kv_head_vs_cpu_ref` in pytorch_reference_test.rs.
// Run: cd laiath && cargo test --release -p laiath-kernels --features sycl --test gpu_muse_glimmer_verify_rows_test --
//      kvhead_q8_0_k_rows kvhead_q8_0_v_rows kvhead_q4k_lm_head_rows --exact --nocapture --test-threads=1
// ---------------------------------------------------------------------------------------------------------------------

#[derive(Clone, Copy, PartialEq)]
enum KvOp { K, V, LmHead }

impl KvOp {
    fn name(self) -> &'static str { match self { KvOp::K => "kvhead_k", KvOp::V => "kvhead_v", KvOp::LmHead => "kvhead_lm_head" } }
    fn shape(self) -> (usize, usize) { if self == KvOp::LmHead { (202048, 6656) } else { (256, 6656) } }
    fn seed(self) -> u64 {
        match self { KvOp::K => 0x4d47_5646_4b50_0001, KvOp::V => 0x4d47_5646_5650_0001, KvOp::LmHead => 0x4d47_5646_4c4d_0001 }
    }
}

/// Weight planes on the device: Q8_0 [scales fp16 nr * nc/32, values i8 nr * nc]; Q4_K [d, dmin fp16 per super-block,
/// scales 12 B, qs 128 B]. `host` keeps the Q8_0 planes for REF (the Q4_K planes are dropped after the upload).
struct KvBufs {
    nr: usize,
    nc: usize,
    planes: Vec<DeviceBuffer<u8>>,
    host: Vec<Vec<u8>>,
    x: DeviceBuffer<f32>,
    y: DeviceBuffer<f32>,
    pool: Vec<Vec<f32>>,
}

impl KvBufs {
    fn new(gpu: &GpuDevice, op: KvOp) -> KvBufs {
        let (nr, nc) = op.shape();
        let mut st = op.seed();
        let mut next = move || { st ^= st << 13; st ^= st >> 7; st ^= st << 17; st };
        let unit = |v: u64| (v >> 40) as f32 / (1u64 << 24) as f32;
        let mut host: Vec<Vec<u8>> = Vec::new();
        if op == KvOp::LmHead {
            let nblk = nr * (nc / 256);
            let mut d = vec![0u8; nblk * 2];
            let mut dm = vec![0u8; nblk * 2];
            for c in d.chunks_exact_mut(2) { c.copy_from_slice(&half::f16::from_f32(2e-3 * (0.25 + unit(next()))).to_bits().to_le_bytes()); }
            for c in dm.chunks_exact_mut(2) { c.copy_from_slice(&half::f16::from_f32(1e-3 * (0.25 + unit(next()))).to_bits().to_le_bytes()); }
            let mut sc = vec![0u8; nblk * 12];
            let mut qs = vec![0u8; nblk * 128];
            for c in sc.chunks_exact_mut(8).chain(qs.chunks_exact_mut(8)) { c.copy_from_slice(&next().to_le_bytes()); }
            host.extend([d, dm, sc, qs]);
        } else {
            let mut s = vec![0u8; nr * (nc / 32) * 2];
            for c in s.chunks_exact_mut(2) { c.copy_from_slice(&half::f16::from_f32(8e-4 * (0.5 + unit(next()))).to_bits().to_le_bytes()); }
            let v: Vec<u8> = (0..nr * nc).map(|_| (((unit(next()) * 256.0) as i32 - 128).clamp(-128, 127) as i8) as u8).collect();
            host.extend([s, v]);
        }
        let mut gauss = || {
            let u1 = ((next() >> 11) as f64 + 1.0) / (1u64 << 53) as f64;
            let u2 = (next() >> 11) as f64 / (1u64 << 53) as f64;
            ((-2.0 * u1.ln()).sqrt() * (2.0 * std::f64::consts::PI * u2).cos()) as f32
        };
        let mut pool: Vec<Vec<f32>> = (0..MMAX).map(|_| (0..nc).map(|_| gauss()).collect()).collect();
        for &i in &[3usize, 11] {
            for k in 0..8usize {
                let ch = (k * 797 + 131 + i * 53) % nc;
                pool[i][ch] = if k % 2 == 0 { 40.0 + 5.0 * k as f32 } else { -(40.0 + 5.0 * k as f32) };
            }
        }
        let planes: Vec<DeviceBuffer<u8>> = host.iter().map(|h| {
            let d = gpu.alloc::<u8>(h.len() + 64).expect("alloc plane");
            d.copy_from_host(h).expect("h2d plane");
            d
        }).collect();
        if op == KvOp::LmHead { host.clear(); }
        let x = gpu.alloc::<f32>(MMAX * nc).expect("alloc x");
        let y = gpu.alloc::<f32>(MMAX * nr + PAD).expect("alloc y");
        KvBufs { nr, nc, planes, host, x, y, pool }
    }

    fn p(&self, i: usize) -> *const u8 { self.planes[i].as_ptr() }

    /// Verify entry of `op` at m = rows.len(); returns the output buffer (MMAX * nr + PAD words), sentinel checked.
    fn run(&self, gpu: &GpuDevice, op: KvOp, rows: &[&[f32]]) -> Vec<f32> {
        let (nr, nc, m) = (self.nr, self.nc, rows.len());
        let mut xh = vec![0f32; MMAX * nc];
        for (r, v) in rows.iter().enumerate() { xh[r * nc..(r + 1) * nc].copy_from_slice(v); }
        self.x.copy_from_host(&xh).expect("h2d x");
        self.y.copy_from_host(&vec![f32::from_bits(SENT); MMAX * nr + PAD]).expect("h2d sentinel");
        let (x, y) = (self.x.as_ptr(), self.y.as_mut_ptr());
        let rc = unsafe {
            match op {
                KvOp::LmHead => dequant::laiath_muse_glimmer_verify_q4k_lm_head(self.p(0), self.p(1), self.p(2), self.p(3), x, y, m as i32, nr as i32, nc as i32),
                _ => dequant::laiath_muse_glimmer_verify_q8_0_kv_soa(self.p(0), self.p(1), x, y, nr as i32, nc as i32, m as i32),
            }
        };
        assert_eq!(rc, 0, "{} m={m}: rc {rc}", op.name());
        gpu.sync();
        let mut h = vec![0f32; MMAX * nr + PAD];
        self.y.copy_to_host(&mut h).expect("d2h y");
        let touched = h[m * nr..].iter().filter(|v| v.to_bits() != SENT).count();
        assert_eq!(touched, 0, "{} m={m}: {touched} words past m * nrows written", op.name());
        h
    }

    /// The AR decode entry of `op` on device input `x` (one row) into `y`.
    fn ar(&self, op: KvOp, x: *const f32, y: *mut f32) -> i32 {
        let (nr, nc) = (self.nr as i32, self.nc as i32);
        unsafe {
            match op {
                KvOp::LmHead => dequant::laiath_muse_glimmer_q4k_lm_head_m1_soa(self.p(0), self.p(1), self.p(2), self.p(3), x, y, nr, nc),
                _ => dequant::laiath_muse_glimmer_q8_0_kv_decode_m1_soa(self.p(0), self.p(1), x, y, nr, nc),
            }
        }
    }
}

fn kvhead_rows_test(op: KvOp) {
    let _serial = GPU_LOCK.lock().unwrap_or_else(|e| e.into_inner());  // dropped after `gpu`
    let gpu = GpuDevice::init().expect("GPU init");
    let b = KvBufs::new(&gpu, op);
    let (nr, nc) = (b.nr, b.nc);
    let tag = op.name();
    let pool: Vec<&[f32]> = b.pool.iter().map(|v| v.as_slice()).collect();

    // Base: m = 16, rotation 0; R2R: the same launch again, byte-identical.
    let base = b.run(&gpu, op, &pool);
    let again = b.run(&gpu, op, &pool);
    let d = bits_diff(&base[..MMAX * nr], &again[..MMAX * nr]);
    assert_eq!(d, 0, "{tag} R2R: {d} words differ between two identical launches");
    println!("MGVFY {tag} R2R: two m=16 launches byte-identical ({} words)", MMAX * nr);

    // ROWS: every m, every rotation; row r equals base row (r + k) % 16 bit for bit.
    for m in 1..=MMAX {  // every served m: each m-chunk template instance and every slot of it is stored and checked
        for k in 0..MMAX {
            let rows: Vec<&[f32]> = (0..m).map(|r| pool[(r + k) % MMAX]).collect();
            let out = b.run(&gpu, op, &rows);
            for r in 0..m {
                let i = (r + k) % MMAX;
                let d = bits_diff(&out[r * nr..(r + 1) * nr], &base[i * nr..(i + 1) * nr]);
                assert_eq!(d, 0, "{tag} ROWS m={m} k={k} row {r} (vector {i}): {d} words differ from the m=16 row");
            }
        }
        println!("MGVFY {tag} ROWS m={m}: all 16 rotations bit-equal to the m=16 rows, sentinel past m*nrows intact");
    }

    // FLIP: flip mantissa bit 22 of one channel of input row 1 at m = 3; row 1 changes, rows 0 and 2 do not.
    {
        let mut v1 = pool[1].to_vec();
        let ch = (nc / 3) | 1;
        v1[ch] = f32::from_bits(v1[ch].to_bits() ^ (1u32 << 22));
        let out = b.run(&gpu, op, &[pool[0], v1.as_slice(), pool[2]]);
        let d0 = bits_diff(&out[..nr], &base[..nr]);
        let d1 = bits_diff(&out[nr..2 * nr], &base[nr..2 * nr]);
        let d2 = bits_diff(&out[2 * nr..3 * nr], &base[2 * nr..3 * nr]);
        assert_eq!(d0, 0, "{tag} FLIP: row 0 changed in {d0} words");
        assert_eq!(d2, 0, "{tag} FLIP: row 2 changed in {d2} words");
        assert!(d1 > 0, "{tag} FLIP: row 1 did not change (positive control)");
        println!("MGVFY {tag} FLIP: row 1 changed in {d1} of {nr} words, rows 0 and 2 bit-equal");
    }

    // AR: each pool vector through the AR decode entry: K and V bit-equal; lm_head |verify - AR| <= 1e-5 * max |AR|.
    {
        let d_x1 = gpu.alloc::<f32>(nc).expect("alloc x1");
        let d_a = gpu.alloc::<f32>(nr).expect("alloc ar y");
        let (mut maxdev, mut maxrel, mut ndiff) = (0f64, 0f64, 0usize);
        for i in 0..MMAX {
            d_x1.copy_from_host(pool[i]).expect("h2d x1");
            let rc = b.ar(op, d_x1.as_ptr(), d_a.as_mut_ptr());
            assert_eq!(rc, 0, "{tag} AR vector {i}: rc {rc}");
            gpu.sync();
            let mut h = vec![0f32; nr];
            d_a.copy_to_host(&mut h).expect("d2h ar");
            let v = &base[i * nr..(i + 1) * nr];
            ndiff += bits_diff(&h, v);
            if i == 0 {
                let mut hist = [0usize; 4];
                let mut shown = 0;
                for (n, (p, q)) in h.iter().zip(v.iter()).enumerate() {
                    if p.to_bits() != q.to_bits() {
                        hist[n % 4] += 1;
                        if shown < 6 { println!("MGVFY {tag} AR diff vector 0 row {n}: AR {p:e} verify {q:e}"); shown += 1; }
                    }
                }
                println!("MGVFY {tag} AR diff vector 0 by row % 4: {hist:?}");
            }
            let amax = h.iter().fold(0f64, |a, p| a.max((*p as f64).abs())).max(1e-30);
            let dev = h.iter().zip(v.iter()).fold(0f64, |a, (p, q)| a.max((*p as f64 - *q as f64).abs()));
            maxdev = maxdev.max(dev);
            maxrel = maxrel.max(dev / amax);
        }
        println!("MGVFY {tag} AR: verify rows vs AR decode entry over 16 vectors: {ndiff} words differ, maxdev={maxdev:e} rel={maxrel:e}");
        assert!(maxrel <= 1e-5, "{tag} AR: verify rows off the AR decode entry by {maxrel:e} of max |AR| (tolerance 1e-5)");
        if op != KvOp::LmHead {
            assert_eq!(ndiff, 0, "{tag} AR: verify rows not bit-equal to the AR decode entry (maxdev {maxdev:e})");
        }
    }

    // REF (K / V): every row of the m = 16 run against an f64 dot of the dequantized weights.
    if op != KvOp::LmHead {
        let nb = nc / 32;
        let (s, q) = (&b.host[0], &b.host[1]);
        let (mut gr, mut g2, mut r2, mut mx, mut rmax) = (0f64, 0f64, 0f64, 0f64, 0f64);
        for n in 0..nr {
            for (i, v) in pool.iter().enumerate() {
                let mut exact = 0f64;
                for k in 0..nc {
                    let sb = n * nb + k / 32;
                    let sc = half::f16::from_bits(u16::from_le_bytes([s[2 * sb], s[2 * sb + 1]])).to_f32() as f64;
                    exact += sc * (q[n * nc + k] as i8) as f64 * v[k] as f64;
                }
                let a = base[i * nr + n] as f64;
                assert!(a.is_finite(), "{tag} REF: row {i} col {n} not finite");
                gr += a * exact; g2 += a * a; r2 += exact * exact;
                mx = mx.max((a - exact).abs()); rmax = rmax.max(exact.abs());
            }
        }
        let cos = gr / (g2.sqrt() * r2.sqrt()).max(1e-30);
        let rel = mx / rmax.max(1e-30);
        println!("MGVFY {tag} REF: cos={cos:.9} relmax={rel:.3e} (16 rows x {nr})");
        assert!(cos >= 0.9999 && rel <= 1e-4, "{tag} REF: cos {cos} relmax {rel}");
    }
    println!("*** PASS *** {tag}_rows");
}

#[laiath_test_macros::laiath_test(
    wl="ALL", suite="CI", tier="T2", status="active", needs_gpu="inference",
    model="model-agnostic", feature="M5-spec-decode", exe="none", api="none",
    judgment="deterministic-assert",
)]
#[test]
fn kvhead_q8_0_k_rows() { kvhead_rows_test(KvOp::K); }

#[laiath_test_macros::laiath_test(
    wl="ALL", suite="CI", tier="T2", status="active", needs_gpu="inference",
    model="model-agnostic", feature="M5-spec-decode", exe="none", api="none",
    judgment="deterministic-assert",
)]
#[test]
fn kvhead_q8_0_v_rows() { kvhead_rows_test(KvOp::V); }

#[laiath_test_macros::laiath_test(
    wl="ALL", suite="CI", tier="T2", status="active", needs_gpu="inference",
    model="model-agnostic", feature="M5-spec-decode", exe="none", api="none",
    judgment="deterministic-assert",
)]
#[test]
fn kvhead_q4k_lm_head_rows() { kvhead_rows_test(KvOp::LmHead); }

// ---------------------------------------------------------------------------------------------------------------------
// Hidden-width RMSNorm: `laiath_muse_glimmer_verify_rms_norm_f32_6656` (sycl/esimd_elementwise.cpp), the m-row norm the
// verify forward runs for the four per-layer hidden norms and the final norm; f32 [m, 6656] in and out, weights in
// [0.5, 1.5). At eps 1e-5 and 1e-8 (the two eps values of the model) the test runs R2R, ROWS (every m in 1..=16 x 16
// rotations, sentinel past m * 6656) and FLIP as above, AR (each pool vector through the AR decode one-row entry
// `laiath_muse_glimmer_rms_norm_f32_6656`: bit-equal), IN-PLACE (dst == x at m = 16: the same bits) and REF (every
// element within 1e-6 * |ref| of a host f64 RMSNorm).
// Run: cd laiath && cargo test --release -p laiath-kernels --features sycl --test gpu_muse_glimmer_verify_rows_test --
//      hidden_rms_norm_rows --exact --nocapture --test-threads=1
// ---------------------------------------------------------------------------------------------------------------------

fn norm_rows_test() {
    use laiath_kernels::elementwise_q4_0::{
        laiath_muse_glimmer_rms_norm_f32_6656 as ar_norm, laiath_muse_glimmer_verify_rms_norm_f32_6656 as vfy_norm,
    };
    let _serial = GPU_LOCK.lock().unwrap_or_else(|e| e.into_inner());  // dropped after `gpu`
    let gpu = GpuDevice::init().expect("GPU init");
    const NC: usize = 6656;
    let mut st = 0x4d47_5646_524e_0001u64;
    let mut next = move || { st ^= st << 13; st ^= st >> 7; st ^= st << 17; st };
    let wh: Vec<f32> = (0..NC).map(|_| 0.5 + (next() >> 40) as f32 / (1u64 << 24) as f32).collect();
    let mut gauss = || {
        let u1 = ((next() >> 11) as f64 + 1.0) / (1u64 << 53) as f64;
        let u2 = (next() >> 11) as f64 / (1u64 << 53) as f64;
        ((-2.0 * u1.ln()).sqrt() * (2.0 * std::f64::consts::PI * u2).cos()) as f32
    };
    let mut pool: Vec<Vec<f32>> = (0..MMAX).map(|_| (0..NC).map(|_| gauss()).collect()).collect();
    for &i in &[3usize, 11] {
        for k in 0..8usize {
            let ch = (k * 797 + 131 + i * 53) % NC;
            pool[i][ch] = if k % 2 == 0 { 40.0 + 5.0 * k as f32 } else { -(40.0 + 5.0 * k as f32) };
        }
    }
    let pool: Vec<&[f32]> = pool.iter().map(|v| v.as_slice()).collect();
    let dw = gpu.alloc::<f32>(NC).expect("alloc w");
    dw.copy_from_host(&wh).expect("h2d w");
    let dx = gpu.alloc::<f32>(MMAX * NC).expect("alloc x");
    let dy = gpu.alloc::<f32>(MMAX * NC + PAD).expect("alloc y");
    for eps in [1e-5f32, 1e-8f32] {
        let tag = format!("hidden_rms_norm eps={eps:e}");
        let run = |rows: &[&[f32]]| -> Vec<f32> {
            let m = rows.len();
            let mut xh = vec![0f32; MMAX * NC];
            for (r, v) in rows.iter().enumerate() { xh[r * NC..(r + 1) * NC].copy_from_slice(v); }
            dx.copy_from_host(&xh).expect("h2d x");
            dy.copy_from_host(&vec![f32::from_bits(SENT); MMAX * NC + PAD]).expect("h2d sentinel");
            let rc = unsafe { vfy_norm(dx.as_ptr(), dw.as_ptr(), dy.as_mut_ptr(), m as i32, NC as i32, eps) };
            assert_eq!(rc, 0, "{tag} m={m}: rc {rc}");
            gpu.sync();
            let mut h = vec![0f32; MMAX * NC + PAD];
            dy.copy_to_host(&mut h).expect("d2h y");
            let touched = h[m * NC..].iter().filter(|v| v.to_bits() != SENT).count();
            assert_eq!(touched, 0, "{tag} m={m}: {touched} words past m * 6656 written");
            h
        };

        // R2R: the m = 16 launch twice, byte-identical.
        let base = run(&pool);
        let again = run(&pool);
        let d = bits_diff(&base[..MMAX * NC], &again[..MMAX * NC]);
        assert_eq!(d, 0, "{tag} R2R: {d} words differ between two identical launches");
        println!("MGVFY {tag} R2R: two m=16 launches byte-identical ({} words)", MMAX * NC);

        // ROWS: every m, every rotation; row r equals base row (r + k) % 16 bit for bit.
        for m in 1..=MMAX {
            for k in 0..MMAX {
                let rows: Vec<&[f32]> = (0..m).map(|r| pool[(r + k) % MMAX]).collect();
                let out = run(&rows);
                for r in 0..m {
                    let i = (r + k) % MMAX;
                    let d = bits_diff(&out[r * NC..(r + 1) * NC], &base[i * NC..(i + 1) * NC]);
                    assert_eq!(d, 0, "{tag} ROWS m={m} k={k} row {r} (vector {i}): {d} words differ from the m=16 row");
                }
            }
            println!("MGVFY {tag} ROWS m={m}: all 16 rotations bit-equal to the m=16 rows, sentinel past m*6656 intact");
        }

        // FLIP: flip mantissa bit 22 of one channel of input row 1 at m = 3; row 1 changes, rows 0 and 2 do not.
        {
            let mut v1 = pool[1].to_vec();
            let ch = (NC / 3) | 1;
            v1[ch] = f32::from_bits(v1[ch].to_bits() ^ (1u32 << 22));
            let out = run(&[pool[0], v1.as_slice(), pool[2]]);
            let d0 = bits_diff(&out[..NC], &base[..NC]);
            let d1 = bits_diff(&out[NC..2 * NC], &base[NC..2 * NC]);
            let d2 = bits_diff(&out[2 * NC..3 * NC], &base[2 * NC..3 * NC]);
            assert_eq!(d0, 0, "{tag} FLIP: row 0 changed in {d0} words");
            assert_eq!(d2, 0, "{tag} FLIP: row 2 changed in {d2} words");
            assert!(d1 > 0, "{tag} FLIP: row 1 did not change (positive control)");
            println!("MGVFY {tag} FLIP: row 1 changed in {d1} of {NC} words, rows 0 and 2 bit-equal");
        }

        // AR: each pool vector through the AR decode one-row entry; bit-equal to the verify row.
        {
            let d_x1 = gpu.alloc::<f32>(NC).expect("alloc x1");
            let d_a = gpu.alloc::<f32>(NC).expect("alloc ar y");
            let (mut ndiff, mut maxdev) = (0usize, 0f64);
            for i in 0..MMAX {
                d_x1.copy_from_host(pool[i]).expect("h2d x1");
                let rc = unsafe { ar_norm(d_x1.as_ptr(), dw.as_ptr(), d_a.as_mut_ptr(), 1, NC as i32, eps) };
                assert_eq!(rc, 0, "{tag} AR vector {i}: rc {rc}");
                gpu.sync();
                let mut h = vec![0f32; NC];
                d_a.copy_to_host(&mut h).expect("d2h ar");
                let v = &base[i * NC..(i + 1) * NC];
                ndiff += bits_diff(&h, v);
                for (p, q) in h.iter().zip(v.iter()) { maxdev = maxdev.max((*p as f64 - *q as f64).abs()); }
            }
            println!("MGVFY {tag} AR: verify rows vs AR decode entry over 16 vectors: {ndiff} words differ, maxdev={maxdev:e}");
            assert_eq!(ndiff, 0, "{tag} AR: verify rows not bit-equal to the AR decode entry (maxdev {maxdev:e})");
        }

        // IN-PLACE: dst == x at m = 16 gives the out-of-place bits.
        {
            let mut xh = vec![0f32; MMAX * NC];
            for (r, v) in pool.iter().enumerate() { xh[r * NC..(r + 1) * NC].copy_from_slice(v); }
            dx.copy_from_host(&xh).expect("h2d x");
            let rc = unsafe { vfy_norm(dx.as_ptr(), dw.as_ptr(), dx.as_mut_ptr(), MMAX as i32, NC as i32, eps) };
            assert_eq!(rc, 0, "{tag} in-place rc {rc}");
            gpu.sync();
            let mut h = vec![0f32; MMAX * NC];
            dx.copy_to_host(&mut h).expect("d2h x");
            let d = bits_diff(&h, &base[..MMAX * NC]);
            assert_eq!(d, 0, "{tag} IN-PLACE: {d} words differ from the out-of-place run");
            println!("MGVFY {tag} IN-PLACE: dst == x at m=16 bit-equal");
        }

        // REF: every element of the m = 16 run against a host f64 RMSNorm.
        {
            let mut rel = 0f64;
            for (i, v) in pool.iter().enumerate() {
                let ss: f64 = v.iter().map(|&a| a as f64 * a as f64).sum();
                let rinv = 1.0 / (ss / NC as f64 + eps as f64).sqrt();
                for c in 0..NC {
                    let exact = v[c] as f64 * rinv * wh[c] as f64;
                    let y = base[i * NC + c] as f64;
                    assert!(y.is_finite(), "{tag} REF: row {i} col {c} not finite");
                    let e = (y - exact).abs();
                    assert!(e <= 1e-6 * exact.abs(), "{tag} REF row {i} col {c}: y {y} ref {exact} err {e:e}");
                    rel = rel.max(e / exact.abs().max(1e-30));
                }
            }
            println!("MGVFY {tag} REF: max_rel_vs_f64={rel:.3e} (16 rows x {NC})");
        }
    }
    println!("*** PASS *** hidden_rms_norm_rows");
}

#[laiath_test_macros::laiath_test(
    wl="ALL", suite="CI", tier="T2", status="active", needs_gpu="inference",
    model="model-agnostic", feature="M5-spec-decode", exe="none", api="none",
    judgment="deterministic-assert",
)]
#[test]
fn hidden_rms_norm_rows() { norm_rows_test(); }
