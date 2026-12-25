// Copyright (C) 2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0

//! KD-HC shared synthetic data and GPU helpers for `laiath_q4m_hc_mix_rows_q8` (R-row hc mix, Q8_0 SOA) and its
//! m = 1 oracle `laiath_qwen4moe_hc_mix_decode_q8` (task 12-09-qwen4-35b-a3b-concurrent-decode-s1-quality,
//! wp/KD-HC.md). Included via `#[path = "q4m_hc_common.rs"] mod q4m_hc_common;` by gpu_q4m_rows_test (U1, U4, U5)
//! and gpu_r2r_determinism_test (U3), so the U4 golden hash, the U1 oracle and the U3 sequence see the same bytes.
//! Host data: deterministic xorshift, no GGUF. Weights: Q8_0 SOA (fp16 scale [rows, n_in / 32] + int8 [rows, n_in]).
#![allow(dead_code)]

#[cfg(feature = "sycl")]
use laiath_kernels::gpu::{DeviceBuffer, GpuDevice};

pub const HC: usize = 4;
pub const HIDDEN: usize = 2048;
pub const LOW_RANK: usize = 256;
pub const WIDE: usize = HC * HIDDEN;
pub const EPS: f32 = 1e-6;
/// m = 1 scratch (lo_act 256 + rinv 4), as `HC_MIX_DECODE_SCRATCH`.
pub const SCR1: usize = 260;
/// Bit pattern written into every output buffer before a call (a quiet NaN no kernel produces).
pub const SENT: u32 = 0xFFC0_5A5A;
pub const MODE_NORM_ONLY: i32 = 0;
pub const MODE_COMBINE: i32 = 1;
pub const MODE_INIT: i32 = 2;
/// (name, mode, inject) of the six U1 / U4 cases.
pub const CASES: [(&str, i32, bool); 6] = [
    ("init+inj", MODE_INIT, true), ("init", MODE_INIT, false), ("combine+inj", MODE_COMBINE, true),
    ("combine", MODE_COMBINE, false), ("norm_only+inj", MODE_NORM_ONLY, true), ("norm_only", MODE_NORM_ONLY, false),
];

pub struct Rng(u64);
impl Rng {
    pub fn new(seed: u64) -> Self { Rng(seed.wrapping_mul(0x9E37_79B9_7F4A_7C15) | 1) }
    pub fn next(&mut self) -> u64 {
        self.0 ^= self.0 >> 12;
        self.0 ^= self.0 << 25;
        self.0 ^= self.0 >> 27;
        self.0.wrapping_mul(0x2545_F491_4F6C_DD1D)
    }
    /// uniform in [0, 1)
    pub fn unit(&mut self) -> f32 { (self.next() >> 40) as f32 / (1u64 << 24) as f32 }
    /// uniform in [-a, a)
    pub fn sym(&mut self, a: f32) -> f32 { a * (2.0 * self.unit() - 1.0) }
}

/// Host weights (Q8_0 SOA) and gamma.
pub struct HcHostW {
    pub gamma: Vec<f32>,
    pub wid: Vec<u16>, pub wiq: Vec<i8>,
    pub wdd: Vec<u16>, pub wdq: Vec<i8>,
    pub wud: Vec<u16>, pub wuq: Vec<i8>,
}

fn q8(rng: &mut Rng, rows: usize, n_in: usize, amax: f32) -> (Vec<u16>, Vec<i8>) {
    let d = (0..rows * n_in / 32).map(|_| half::f16::from_f32(amax / 127.0 * (0.5 + 0.5 * rng.unit())).to_bits()).collect();
    let q = (0..rows * n_in).map(|_| ((rng.unit() * 255.0) as i32 - 127).clamp(-127, 127) as i8).collect();
    (d, q)
}

pub fn hc_host_weights() -> HcHostW {
    let mut rng = Rng::new(0x4B44_4843_0001);
    let gamma = (0..WIDE).map(|_| 1.0 + rng.sym(0.5)).collect();
    let (wid, wiq) = q8(&mut rng, HC, WIDE, 0.05);
    let (wdd, wdq) = q8(&mut rng, LOW_RANK, WIDE, 0.05);
    let (wud, wuq) = q8(&mut rng, WIDE, LOW_RANK, 0.2);
    HcHostW { gamma, wid, wiq, wdd, wdq, wud, wuq }
}

/// R rows of per-row inputs, row-major: res [R, WIDE], block_out [R, HIDDEN], inj_prev [R, HC].
#[derive(Clone)]
pub struct HcIn { pub rows: usize, pub res: Vec<f32>, pub bo: Vec<f32>, pub ip: Vec<f32> }

/// Typical rows, distinct per (seed, row).
pub fn hc_rows_in(seed: u64, rows: usize) -> HcIn {
    let mut rng = Rng::new(0x4B44_4843_1000 ^ seed);
    let res = (0..rows * WIDE).map(|_| rng.sym(3.0)).collect();
    let bo = (0..rows * HIDDEN).map(|_| rng.sym(1.0)).collect();
    let ip = (0..rows * HC).map(|_| rng.sym(3.0)).collect();
    HcIn { rows, res, bo, ip }
}

/// The R = 4 mixed set: row 0 near-zero res (|res| ~ 1e-20, eps dominates the RMS), row 1 large magnitude
/// (res and block_out ~ 1e4), row 2 inj_prev +-40 (saturated stream weights), row 3 typical.
pub fn hc_mixed_in() -> HcIn {
    let mut x = hc_rows_in(0x6D69_7864, 4);
    for v in &mut x.res[..WIDE] { *v *= 1e-20; }
    for v in &mut x.bo[..HIDDEN] { *v *= 1e-20; }
    for v in &mut x.res[WIDE..2 * WIDE] { *v *= 3.0e3; }
    for v in &mut x.bo[HIDDEN..2 * HIDDEN] { *v *= 1.0e4; }
    for (k, v) in x.ip[2 * HC..3 * HC].iter_mut().enumerate() { *v = if k % 2 == 0 { 40.0 } else { -40.0 }; }
    x
}

pub fn fnv_bits(h: u64, v: &[f32]) -> u64 {
    v.iter().flat_map(|x| x.to_bits().to_le_bytes()).fold(h, |h, b| (h ^ b as u64).wrapping_mul(0x100_0000_01b3))
}
pub const FNV0: u64 = 0xcbf2_9ce4_8422_2325;

pub fn sent(n: usize) -> Vec<f32> { vec![f32::from_bits(SENT); n] }

#[cfg(feature = "sycl")]
pub fn up<T: Copy>(gpu: &GpuDevice, v: &[T]) -> DeviceBuffer<T> {
    let b = gpu.alloc::<T>(v.len().max(1)).expect("alloc");
    b.copy_from_host(v).expect("h2d");
    b
}
#[cfg(feature = "sycl")]
pub fn dn<T: Copy + Default>(b: &DeviceBuffer<T>, n: usize) -> Vec<T> {
    let mut h = vec![T::default(); n];
    b.copy_to_host(&mut h).expect("d2h");
    h
}

#[cfg(feature = "sycl")]
pub struct HcW {
    pub gamma: DeviceBuffer<f32>,
    pub wid: DeviceBuffer<u16>, pub wiq: DeviceBuffer<i8>,
    pub wdd: DeviceBuffer<u16>, pub wdq: DeviceBuffer<i8>,
    pub wud: DeviceBuffer<u16>, pub wuq: DeviceBuffer<i8>,
}

#[cfg(feature = "sycl")]
pub fn hc_weights(gpu: &GpuDevice) -> HcW {
    let h = hc_host_weights();
    HcW {
        gamma: up(gpu, &h.gamma), wid: up(gpu, &h.wid), wiq: up(gpu, &h.wiq), wdd: up(gpu, &h.wdd),
        wdq: up(gpu, &h.wdq), wud: up(gpu, &h.wud), wuq: up(gpu, &h.wuq),
    }
}

/// Per-row outputs: res [WIDE], mixed [HIDDEN], inj_out [HC] (sentinel when no inject).
#[derive(Clone)]
pub struct HcOut { pub res: Vec<f32>, pub mixed: Vec<f32>, pub io: Vec<f32> }

/// Single-row buffer set of the m = 1 oracle (16 B aligned device allocations).
#[cfg(feature = "sycl")]
pub struct M1Bufs {
    pub res: DeviceBuffer<f32>, pub bo: DeviceBuffer<f32>, pub ip: DeviceBuffer<f32>, pub scr: DeviceBuffer<f32>,
    pub mixed: DeviceBuffer<f32>, pub io: DeviceBuffer<f32>,
}

#[cfg(feature = "sycl")]
pub fn m1_bufs(gpu: &GpuDevice) -> M1Bufs {
    M1Bufs {
        res: gpu.alloc(WIDE).unwrap(), bo: gpu.alloc(HIDDEN).unwrap(), ip: gpu.alloc(HC).unwrap(),
        scr: gpu.alloc(SCR1 + 12).unwrap(), mixed: gpu.alloc(HIDDEN).unwrap(), io: gpu.alloc(HC).unwrap(),
    }
}

/// One m = 1 `laiath_qwen4moe_hc_mix_decode_q8` call on row `t` of `x` (copied into `b` first). Returns its outputs.
#[cfg(feature = "sycl")]
pub fn m1_row(w: &HcW, b: &M1Bufs, mode: i32, inject: bool, x: &HcIn, t: usize) -> HcOut {
    use laiath_kernels::qwen4moe::laiath_qwen4moe_hc_mix_decode_q8;
    b.res.copy_from_host(&x.res[t * WIDE..(t + 1) * WIDE]).unwrap();
    b.bo.copy_from_host(&x.bo[t * HIDDEN..(t + 1) * HIDDEN]).unwrap();
    b.ip.copy_from_host(&x.ip[t * HC..(t + 1) * HC]).unwrap();
    b.mixed.copy_from_host(&sent(HIDDEN)).unwrap();
    b.io.copy_from_host(&sent(HC)).unwrap();
    let rc = unsafe {
        laiath_qwen4moe_hc_mix_decode_q8(
            mode, b.res.as_mut_ptr(), b.bo.as_ptr(), b.ip.as_ptr(), w.gamma.as_ptr(),
            if inject { w.wid.as_ptr() } else { std::ptr::null() },
            if inject { w.wiq.as_ptr() } else { std::ptr::null() },
            w.wdd.as_ptr(), w.wdq.as_ptr(), w.wud.as_ptr(), w.wuq.as_ptr(), b.scr.as_mut_ptr(), b.mixed.as_mut_ptr(),
            if inject { b.io.as_mut_ptr() } else { std::ptr::null_mut() },
            HC as i32, HIDDEN as i32, LOW_RANK as i32, EPS)
    };
    assert_eq!(rc, 0, "m = 1 hc_mix_decode_q8 rc={rc}");
    HcOut { res: dn(&b.res, WIDE), mixed: dn(&b.mixed, HIDDEN), io: dn(&b.io, HC) }
}

/// m = 1 oracle for every row of `x`.
#[cfg(feature = "sycl")]
pub fn m1_ref(w: &HcW, b: &M1Bufs, mode: i32, inject: bool, x: &HcIn) -> Vec<HcOut> {
    (0..x.rows).map(|t| m1_row(w, b, mode, inject, x, t)).collect()
}

pub fn hc_concat(a: &HcIn, b: &HcIn) -> HcIn {
    HcIn {
        rows: a.rows + b.rows, res: [a.res.clone(), b.res.clone()].concat(), bo: [a.bo.clone(), b.bo.clone()].concat(),
        ip: [a.ip.clone(), b.ip.clone()].concat(),
    }
}

/// Device buffers of the rows entry for every row of `x`: inputs uploaded, mixed / inj_out / scratch sentinel.
#[cfg(feature = "sycl")]
pub struct RowsBufs {
    pub n: usize, pub stride: usize,
    pub res: DeviceBuffer<f32>, pub bo: DeviceBuffer<f32>, pub ip: DeviceBuffer<f32>, pub scr: DeviceBuffer<f32>,
    pub mixed: DeviceBuffer<f32>, pub io: DeviceBuffer<f32>,
}

#[cfg(feature = "sycl")]
pub fn rows_bufs(gpu: &GpuDevice, x: &HcIn) -> RowsBufs {
    let (stride, ns) = laiath_kernels::qwen4moe::q4m_hc_mix_rows_scratch(x.rows);
    let b = RowsBufs {
        n: x.rows, stride, res: up(gpu, &x.res), bo: up(gpu, &x.bo), ip: up(gpu, &x.ip), scr: up(gpu, &sent(ns)),
        mixed: up(gpu, &sent(x.rows * HIDDEN)), io: up(gpu, &sent(x.rows * HC)),
    };
    for (p, what) in [(b.res.as_ptr() as usize, "res"), (b.scr.as_ptr() as usize, "scratch"), (b.mixed.as_ptr() as usize, "mixed")] {
        assert_eq!(p % 16, 0, "{what} device alloc not 16 B aligned");
    }
    b
}

/// Re-upload `x` (same row count) and reset the outputs to the sentinel.
#[cfg(feature = "sycl")]
pub fn rows_reset(b: &RowsBufs, x: &HcIn) {
    assert_eq!(b.n, x.rows);
    b.res.copy_from_host(&x.res).unwrap();
    b.bo.copy_from_host(&x.bo).unwrap();
    b.ip.copy_from_host(&x.ip).unwrap();
    b.scr.copy_from_host(&sent(b.n * b.stride)).unwrap();
    b.mixed.copy_from_host(&sent(b.n * HIDDEN)).unwrap();
    b.io.copy_from_host(&sent(b.n * HC)).unwrap();
}

/// One rows call on rows [r0, r0 + rows) of `b` (every per-row pointer offset by r0) with `stride` (None = the helper's).
#[cfg(feature = "sycl")]
#[allow(clippy::too_many_arguments)]
pub fn rows_call(w: &HcW, b: &RowsBufs, mode: i32, inject: bool, r0: usize, rows: i32, stride: Option<i32>) -> i32 {
    use laiath_kernels::qwen4moe::laiath_q4m_hc_mix_rows_q8;
    let st = stride.unwrap_or(b.stride as i32);
    unsafe {
        laiath_q4m_hc_mix_rows_q8(
            mode, b.res.as_mut_ptr().add(r0 * WIDE), b.bo.as_ptr().add(r0 * HIDDEN), b.ip.as_ptr().add(r0 * HC),
            w.gamma.as_ptr(),
            if inject { w.wid.as_ptr() } else { std::ptr::null() },
            if inject { w.wiq.as_ptr() } else { std::ptr::null() },
            w.wdd.as_ptr(), w.wdq.as_ptr(), w.wud.as_ptr(), w.wuq.as_ptr(),
            b.scr.as_mut_ptr().add(r0 * b.stride), st, b.mixed.as_mut_ptr().add(r0 * HIDDEN),
            if inject { b.io.as_mut_ptr().add(r0 * HC) } else { std::ptr::null_mut() },
            rows, HC as i32, HIDDEN as i32, LOW_RANK as i32, EPS)
    }
}

/// Everything the rows entry may write: (res, mixed, inj_out, scratch), all rows.
#[cfg(feature = "sycl")]
pub fn rows_all(b: &RowsBufs) -> (Vec<f32>, Vec<f32>, Vec<f32>, Vec<f32>) {
    (dn(&b.res, b.n * WIDE), dn(&b.mixed, b.n * HIDDEN), dn(&b.io, b.n * HC), dn(&b.scr, b.n * b.stride))
}

/// Row t of the rows outputs.
pub fn row_of(all: &(Vec<f32>, Vec<f32>, Vec<f32>, Vec<f32>), t: usize) -> HcOut {
    HcOut {
        res: all.0[t * WIDE..(t + 1) * WIDE].to_vec(), mixed: all.1[t * HIDDEN..(t + 1) * HIDDEN].to_vec(),
        io: all.2[t * HC..(t + 1) * HC].to_vec(),
    }
}

pub fn assert_row(what: &str, got: &HcOut, want: &HcOut) {
    for (k, a, b) in [("res", &got.res, &want.res), ("mixed", &got.mixed, &want.mixed), ("inj_out", &got.io, &want.io)] {
        let bad = a.iter().zip(b.iter()).filter(|(x, y)| x.to_bits() != y.to_bits()).count();
        let dmax = a.iter().zip(b.iter()).map(|(x, y)| (x - y).abs()).fold(0.0f32, f32::max);
        assert_eq!(bad, 0, "{what} {k}: {bad} of {} elements differ from the m = 1 symbol (max |d| {dmax:e})", a.len());
    }
}

/// The interleaved R sequence of U1 / U3 (delta13 RT-124).
pub const RSEQ: [usize; 8] = [4, 1, 3, 2, 4, 1, 2, 3];

/// Input of call k of RSEQ: the R = 4 calls take the mixed set, the others distinct typical rows; mode / inject
/// cycle through CASES.
pub fn seq_in(k: usize) -> (i32, bool, HcIn) {
    let r = RSEQ[k];
    let (_, mode, inject) = CASES[k % CASES.len()];
    (mode, inject, if r == 4 { hc_mixed_in() } else { hc_rows_in(0x5E9_0000 + k as u64, r) })
}

/// Runs `f` on a worker thread; the caller waits at most `secs` seconds (a GPU barrier hang fails the test instead of
/// blocking it forever).
pub fn with_guard<T: Send + 'static>(secs: u64, what: &str, f: impl FnOnce() -> T + Send + 'static) -> T {
    let (tx, rx) = std::sync::mpsc::channel::<()>();
    let h = std::thread::spawn(move || {
        let r = f();
        let _ = tx.send(());
        r
    });
    match rx.recv_timeout(std::time::Duration::from_secs(secs)) {
        Ok(()) => h.join().unwrap_or_else(|e| std::panic::resume_unwind(e)),
        Err(std::sync::mpsc::RecvTimeoutError::Timeout) => panic!("{what}: no completion in {secs} s (barrier hang?)"),
        Err(std::sync::mpsc::RecvTimeoutError::Disconnected) => match h.join() {
            Ok(_) => panic!("{what}: worker ended without a result"),
            Err(e) => std::panic::resume_unwind(e),
        },
    }
}

/// Whether path selector 1 takes the fused grid on this device, from the launcher's own verdict: one selector 1 rows
/// call (R = 1, 16 B aligned buffers) reports the path it took. With mixed aligned, the launcher falls back to the
/// two-launch path only when its residency query (rows_env in esimd_qwen4moe_hc_mix_decode.cpp) does not admit the
/// fused grid's 16 WGs on this device (e.g. the Arc 130V CI iGPU); that verdict is fixed per process. When it falls
/// back, one `HC-PATH-FALLBACK <test> sel=1 got=2` line goes to stderr outside the libtest capture, so the skipped
/// fused arm shows in the CI log. Leaves the selector at 0.
#[cfg(feature = "sycl")]
pub fn fused_fits(gpu: &GpuDevice, w: &HcW, test: &str) -> bool {
    use laiath_kernels::qwen4moe::q4m_hc_mix_rows_q8_test_path;
    use std::io::Write;
    let x = hc_rows_in(0xF05E, 1);
    let b = rows_bufs(gpu, &x);
    q4m_hc_mix_rows_q8_test_path(1);
    let rc = rows_call(w, &b, MODE_COMBINE, true, 0, 1, None);
    let got = q4m_hc_mix_rows_q8_test_path(0);
    assert_eq!(rc, 0, "{test}: fused probe rc");
    assert!(got == 1 || got == 2, "{test}: fused probe path {got}");
    if got != 1 {
        let _ = writeln!(std::io::stderr(), "HC-PATH-FALLBACK {test} sel=1 got={got}");
    }
    got == 1
}

/// `reps` passes of the interleaved sequence with path selector `path` (1 fused, 0 auto = two-launch): every rows call is
/// compared row by row with its m = 1 reference, one m = 1 call runs between consecutive pairs (also checked).
/// Returns (FNV-1a of every rows output of the last pass, the path the calls took).
#[cfg(feature = "sycl")]
pub fn interleaved(gpu: &GpuDevice, w: &HcW, m1b: &M1Bufs, path: i32, reps: usize) -> (u64, i32) {
    use laiath_kernels::qwen4moe::q4m_hc_mix_rows_q8_test_path;
    let ins: Vec<(i32, bool, HcIn)> = (0..RSEQ.len()).map(seq_in).collect();
    let refs: Vec<Vec<HcOut>> = ins.iter().map(|(m, i, x)| m1_ref(w, m1b, *m, *i, x)).collect();
    let between = hc_rows_in(0xBE7, 1);
    let between_ref = m1_row(w, m1b, MODE_COMBINE, true, &between, 0);
    let bufs: Vec<RowsBufs> = ins.iter().map(|(_, _, x)| rows_bufs(gpu, x)).collect();
    q4m_hc_mix_rows_q8_test_path(path);
    let mut taken = 0;
    let mut h = FNV0;
    for rep in 0..reps {
        h = FNV0;
        for (k, (mode, inject, x)) in ins.iter().enumerate() {
            let b = &bufs[k];
            rows_reset(b, x);
            let rc = rows_call(w, b, *mode, *inject, 0, x.rows as i32, None);
            assert_eq!(rc, 0, "interleaved rep {rep} call {k} R={}: rc", x.rows);
            let p = q4m_hc_mix_rows_q8_test_path(-1);
            assert!(taken == 0 || taken == p, "interleaved: path changed {taken} -> {p}");
            taken = p;
            let all = rows_all(b);
            for t in 0..x.rows {
                let o = row_of(&all, t);
                assert_row(&format!("interleaved path {p} rep {rep} call {k} R={} row {t}", x.rows), &o, &refs[k][t]);
                h = fnv_bits(fnv_bits(fnv_bits(h, &o.res), &o.mixed), &o.io);
            }
            if k + 1 < ins.len() {
                let o = m1_row(w, m1b, MODE_COMBINE, true, &between, 0);
                assert_row(&format!("interleaved rep {rep}: m = 1 call between calls {k} and {}", k + 1), &o, &between_ref);
            }
        }
    }
    q4m_hc_mix_rows_q8_test_path(0);
    (h, taken)
}
