// Copyright (C) 2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0

//! FIX16-K U1 (S3 quality, C-RILIFT): the grid-split SOA multi-M GEMVs
//! (Q4_K / Q5_K / Q6_K `_bf16in_m` / `_bf16io_m`) and the decode-order m-row K/V
//! kernels (`*_kv_decode_order_m`) serve ANY m in ONE launch (the old
//! `LAIATH_SOA_M_GRID_MAX = 128` bound is gone), with launch-level bit equality:
//!
//!   * grid-split: row r of the m-row launch == row r of an m = 16 launch of the
//!     same kernel over 16 rows that contain r (every row 0..m-1 is covered,
//!     rows 128..m-1 included);
//!   * decode-order K/V: row r of the m-row launch == the 1-row `_kv` kernel of the
//!     pair on input row r alone.
//!
//! m in {1, 16, 128, 129, 144, 272, 280} (280 = RA-15 upper bound of an admitted
//! ptl-win m_total, plan.md t209 / RT-243) at the Qwen3.8-27B (+ DSpine draft)
//! shapes each kernel serves, synthetic fixed-seed SOA weights, distinct
//! activation rows (row r seeded from r, RT-240). Launch count is read from the
//! kernel trace the test turns on itself (RT-239): number of JSONL events whose
//! `name` is the kernel's FFI symbol inside the call window == 1. Every lifted
//! launch is timed (submit + queue wait); the faster of its two runs must stay
//! < 1 s (half the 2 s Windows TDR, RT-236) and no single launch may reach 1.5 s.
//! The whole sweep runs twice in-process and every lifted output must be
//! bit-identical between the runs (R2R).
//!
//! Run (box, single-threaded: the trace env is process-global):
//!   cargo test --release --features sycl -p laiath-kernels --test soa_m_grid_lift_bits_test \
//!     -- --test-threads=1 --nocapture

#![cfg(feature = "sycl")]
#![allow(clippy::too_many_arguments)]

use std::collections::{BTreeMap, HashSet};
use std::time::Instant;

use laiath_kernels::dequant as dq;
use laiath_kernels::gpu::{DeviceBuffer, GpuDevice};

const QK_K: usize = 256;
const QK8_0: usize = 32;
const M_SET: [usize; 7] = [1, 16, 128, 129, 144, 272, 280];
const M_MAX: usize = 280;
const REF_M: usize = 16;
/// Half of the 2 s Windows TDR (RT-236), checked on the faster of a launch's two runs:
/// one wall-clock sample (submit + queue wait) also carries host/box noise (a CI run
/// iGPU, Q6_K lm_head m=280: run 1 907020 us, run 2 1021600 us; m=128 differed 30%).
const TDR_US: u128 = 1_000_000;
/// Every single launch, noisy or not, stays below 3/4 of the 2 s TDR.
const LAUNCH_CAP_US: u128 = 1_500_000;
/// RA-15 terms (wp/FIX16-K.md Goal 3): bytes per verify row and the target weights.
const RA15_ROW_BYTES: f64 = 153_944_064.0;
const RA15_FIXED_BYTES: f64 = 17_106_775_008.0;

// ---------------------------------------------------------------- host data

struct XorShift(u64);
impl XorShift {
    fn new(seed: u64) -> Self {
        XorShift(seed.wrapping_mul(0x9E37_79B9_7F4A_7C15) | 1)
    }
    fn next(&mut self) -> u64 {
        let mut x = self.0;
        x ^= x << 13;
        x ^= x >> 7;
        x ^= x << 17;
        self.0 = x;
        x
    }
    fn unit(&mut self) -> f32 {
        ((self.next() >> 40) as f32 / (1u64 << 24) as f32) * 2.0 - 1.0
    }
}

fn rand_bytes(n: usize, seed: u64) -> Vec<u8> {
    let mut r = XorShift::new(seed);
    let mut v = vec![0u8; n];
    for c in v.chunks_mut(8) {
        let x = r.next().to_le_bytes();
        c.copy_from_slice(&x[..c.len()]);
    }
    v
}

/// `n` f16 values in [lo, hi), little-endian bytes (Q-block d / dmin / scales).
fn rand_halves(n: usize, seed: u64, lo: f32, hi: f32) -> Vec<u8> {
    let mut r = XorShift::new(seed);
    let mut v = Vec::with_capacity(n * 2);
    for _ in 0..n {
        let u = (r.unit() + 1.0) * 0.5;
        v.extend_from_slice(&half::f16::from_f32(lo + u * (hi - lo)).to_bits().to_le_bytes());
    }
    v
}

/// M_MAX distinct bf16 activation rows of `ncols`; row r is seeded from r only.
fn activations(ncols: usize) -> Vec<u16> {
    let mut v = Vec::with_capacity(M_MAX * ncols);
    for r in 0..M_MAX {
        let mut g = XorShift::new(0xA11C_E000 ^ ((r as u64 + 1) * 0x1_0000_0001));
        for _ in 0..ncols {
            v.push(half::bf16::from_f32(g.unit()).to_bits());
        }
    }
    let rows: HashSet<&[u16]> = v.chunks(ncols).collect();
    assert_eq!(rows.len(), M_MAX, "activation rows are not pairwise distinct (ncols={ncols})");
    v
}

fn up<T: Copy>(gpu: &GpuDevice, v: &[T]) -> DeviceBuffer<T> {
    let d = gpu.alloc::<T>(v.len().max(1)).unwrap();
    d.copy_from_host(v).unwrap();
    d
}

fn down_bytes(d: &DeviceBuffer<u8>, n: usize) -> Vec<u8> {
    let mut v = vec![0u8; n];
    d.copy_to_host(&mut v).unwrap();
    v
}

fn fnv(b: &[u8]) -> u64 {
    let mut h = 0xcbf2_9ce4_8422_2325u64;
    for &x in b {
        h ^= x as u64;
        h = h.wrapping_mul(0x100_0000_01b3);
    }
    h
}

// ---------------------------------------------------------------- weights

/// SOA weight set of one dtype (component order = the FFI argument order).
struct Soa(Vec<DeviceBuffer<u8>>);
impl Soa {
    fn p(&self, i: usize) -> *const u8 {
        self.0[i].as_ptr()
    }
}

#[derive(Clone, Copy, PartialEq, Eq, Debug)]
enum Dt { Q4K, Q5K, Q6K, Q8_0 }

fn make_soa(gpu: &GpuDevice, dt: Dt, nrows: usize, ncols: usize, seed: u64) -> Soa {
    let nb = nrows * (ncols / QK_K);
    let parts: Vec<Vec<u8>> = match dt {
        // d, dmin, scales[12], qs[128]
        Dt::Q4K => vec![
            rand_halves(nb, seed + 1, 1e-3, 1e-2),
            rand_halves(nb, seed + 2, 1e-4, 1e-3),
            rand_bytes(nb * 12, seed + 3),
            rand_bytes(nb * 128, seed + 4),
        ],
        // d, dmin, scales[12], qh[32], qs[128]
        Dt::Q5K => vec![
            rand_halves(nb, seed + 1, 1e-3, 1e-2),
            rand_halves(nb, seed + 2, 1e-4, 1e-3),
            rand_bytes(nb * 12, seed + 3),
            rand_bytes(nb * 32, seed + 4),
            rand_bytes(nb * 128, seed + 5),
        ],
        // ql[128], qh[64], scales i8[16], d
        Dt::Q6K => vec![
            rand_bytes(nb * 128, seed + 1),
            rand_bytes(nb * 64, seed + 2),
            rand_bytes(nb * 16, seed + 3),
            rand_halves(nb, seed + 4, 1e-4, 1e-3),
        ],
        // scales (f16 per 32), values i8
        Dt::Q8_0 => vec![
            rand_halves(nrows * (ncols / QK8_0), seed + 1, 1e-3, 1e-2),
            rand_bytes(nrows * ncols, seed + 2),
        ],
    };
    Soa(parts.iter().map(|v| up(gpu, v)).collect())
}

// ---------------------------------------------------------------- kernels

#[derive(Clone, Copy, PartialEq, Eq, Debug)]
enum Kern {
    Q6In, Q6Io, Q4In, Q4Io, Q5In, Q5Io,
    KvQ4Q4, KvQ4Q6, KvQ8,
}

impl Kern {
    fn sym(self) -> &'static str {
        match self {
            Kern::Q6In => "laiath_esimd_dequant_matvec_q6_k_soa_bf16in_m",
            Kern::Q6Io => "laiath_esimd_dequant_matvec_q6_k_soa_bf16io_m",
            Kern::Q4In => "laiath_esimd_dequant_matvec_q4_k_soa_bf16in_m",
            Kern::Q4Io => "laiath_esimd_dequant_matvec_q4_k_soa_bf16io_m",
            Kern::Q5In => "laiath_esimd_dequant_matvec_q5_k_soa_bf16in_m",
            Kern::Q5Io => "laiath_esimd_dequant_matvec_q5_k_soa_bf16io_m",
            Kern::KvQ4Q4 => "laiath_esimd_dequant_matvec_q4_k_q4_k_soa_bf16in_kv_decode_order_m",
            Kern::KvQ4Q6 => "laiath_esimd_dequant_matvec_q4_k_q6_k_soa_bf16in_kv_decode_order_m",
            Kern::KvQ8 => "laiath_esimd_dequant_matvec_q8_0_soa_bf16in_kv_decode_order_m",
        }
    }
    fn is_kv(self) -> bool {
        matches!(self, Kern::KvQ4Q4 | Kern::KvQ4Q6 | Kern::KvQ8)
    }
    /// Output element bytes (grid-split bf16io = 2, everything else f32).
    fn esz(self) -> usize {
        match self { Kern::Q6Io | Kern::Q4Io | Kern::Q5Io => 2, _ => 4 }
    }
    /// (K / single weight dtype, V dtype for the K/V pairs).
    fn dts(self) -> (Dt, Option<Dt>) {
        match self {
            Kern::Q6In | Kern::Q6Io => (Dt::Q6K, None),
            Kern::Q4In | Kern::Q4Io => (Dt::Q4K, None),
            Kern::Q5In | Kern::Q5Io => (Dt::Q5K, None),
            Kern::KvQ4Q4 => (Dt::Q4K, Some(Dt::Q4K)),
            Kern::KvQ4Q6 => (Dt::Q4K, Some(Dt::Q6K)),
            Kern::KvQ8 => (Dt::Q8_0, Some(Dt::Q8_0)),
        }
    }
}

/// The lifted entry: one call of `k` over `m` rows. `out1` is the V output (K/V only).
unsafe fn call_m(k: Kern, w: &Soa, v: Option<&Soa>, inp: *const u16, out0: *mut u8, out1: *mut u8,
                 nrows: i32, ncols: i32, m: i32) -> i32 {
    unsafe {
        match k {
            Kern::Q6In => dq::laiath_esimd_dequant_matvec_q6_k_soa_bf16in_m(
                w.p(0), w.p(1), w.p(2), w.p(3), inp, out0 as *mut f32, nrows, ncols, m),
            Kern::Q6Io => dq::laiath_esimd_dequant_matvec_q6_k_soa_bf16io_m(
                w.p(0), w.p(1), w.p(2), w.p(3), inp, out0 as *mut u16, nrows, ncols, m),
            Kern::Q4In => dq::laiath_esimd_dequant_matvec_q4_k_soa_bf16in_m(
                w.p(0), w.p(1), w.p(2), w.p(3), inp, out0 as *mut f32, nrows, ncols, m),
            Kern::Q4Io => dq::laiath_esimd_dequant_matvec_q4_k_soa_bf16io_m(
                w.p(0), w.p(1), w.p(2), w.p(3), inp, out0 as *mut u16, nrows, ncols, m),
            Kern::Q5In => dq::laiath_esimd_dequant_matvec_q5_k_soa_bf16in_m(
                w.p(0), w.p(1), w.p(2), w.p(3), w.p(4), inp, out0 as *mut f32, nrows, ncols, m),
            Kern::Q5Io => dq::laiath_esimd_dequant_matvec_q5_k_soa_bf16io_m(
                w.p(0), w.p(1), w.p(2), w.p(3), w.p(4), inp, out0 as *mut u16, nrows, ncols, m),
            Kern::KvQ4Q4 => {
                let v = v.unwrap();
                dq::laiath_esimd_dequant_matvec_q4_k_q4_k_soa_bf16in_kv_decode_order_m(
                    w.p(0), w.p(1), w.p(2), w.p(3), v.p(0), v.p(1), v.p(2), v.p(3),
                    inp, out0 as *mut f32, out1 as *mut f32, nrows, ncols, m)
            }
            Kern::KvQ4Q6 => {
                let v = v.unwrap();
                dq::laiath_esimd_dequant_matvec_q4_k_q6_k_soa_bf16in_kv_decode_order_m(
                    w.p(0), w.p(1), w.p(2), w.p(3), v.p(0), v.p(1), v.p(2), v.p(3),
                    inp, out0 as *mut f32, out1 as *mut f32, nrows, ncols, m)
            }
            Kern::KvQ8 => {
                let v = v.unwrap();
                dq::laiath_esimd_dequant_matvec_q8_0_soa_bf16in_kv_decode_order_m(
                    w.p(0), w.p(1), v.p(0), v.p(1),
                    inp, out0 as *mut f32, out1 as *mut f32, nrows, ncols, m)
            }
        }
    }
}

/// The 1-row `_kv` kernel of a decode-order pair (the reference of row r).
unsafe fn call_kv_1row(k: Kern, w: &Soa, v: &Soa, inp: *const u16, ko: *mut f32, vo: *mut f32,
                       nrows: i32, ncols: i32) -> i32 {
    unsafe {
        match k {
            Kern::KvQ4Q4 => dq::laiath_esimd_dequant_matvec_q4_k_q4_k_soa_bf16in_kv(
                w.p(0), w.p(1), w.p(2), w.p(3), v.p(0), v.p(1), v.p(2), v.p(3), inp, ko, vo, nrows, ncols),
            Kern::KvQ4Q6 => dq::laiath_esimd_dequant_matvec_q4_k_q6_k_soa_bf16in_kv(
                w.p(0), w.p(1), w.p(2), w.p(3), v.p(0), v.p(1), v.p(2), v.p(3), inp, ko, vo, nrows, ncols),
            Kern::KvQ8 => dq::laiath_esimd_dequant_matvec_q8_0_soa_bf16in_kv(
                w.p(0), w.p(1), v.p(0), v.p(1), inp, ko, vo, nrows, ncols),
            _ => unreachable!(),
        }
    }
}

// ---------------------------------------------------------------- trace

struct Trace { path: std::path::PathBuf }
impl Trace {
    fn len(&self) -> u64 {
        laiath_kernels::trace::flush();
        std::fs::metadata(&self.path).map(|m| m.len()).unwrap_or(0)
    }
    /// Events in [from, end) whose name is exactly `sym`, and all `matvec` events.
    fn count(&self, from: u64, sym: &str) -> (usize, usize) {
        laiath_kernels::trace::flush();
        let b = std::fs::read(&self.path).expect("read trace");
        let tail = String::from_utf8_lossy(&b[from as usize..]);
        let key = format!("\"name\":\"{sym}\"");
        let n_sym = tail.lines().filter(|l| l.contains(&key)).count();
        let n_mv = tail.lines().filter(|l| l.contains("\"ph\":\"X\"") && l.contains("matvec")).count();
        (n_sym, n_mv)
    }
}

// ---------------------------------------------------------------- one (kernel, shape)

struct Row { m: usize, us: u128, hash: u64 }

fn run_shape(gpu: &GpuDevice, tr: &Trace, k: Kern, nrows: usize, ncols: usize, run: usize,
             w: &Soa, v: Option<&Soa>, act: &DeviceBuffer<u16>) -> Vec<Row> {
    let esz = k.esz();
    let row_b = nrows * esz;
    let mut rows = Vec::new();
    for &m in &M_SET {
        let o0 = gpu.alloc::<u8>(m * row_b).unwrap();
        let o1 = gpu.alloc::<u8>(if k.is_kv() { m * row_b } else { 1 }).unwrap();
        gpu.sync();
        let off = tr.len();
        let t0 = Instant::now();
        let rc = unsafe {
            call_m(k, w, v, act.as_ptr(), o0.as_mut_ptr(), o1.as_mut_ptr(), nrows as i32, ncols as i32, m as i32)
        };
        gpu.sync();
        let us = t0.elapsed().as_micros();
        assert_eq!(rc, 0, "{} m={m} {nrows}x{ncols}: rc={rc}", k.sym());
        let (launches, matvec_events) = tr.count(off, k.sym());
        assert_eq!(launches, 1, "{} m={m}: {launches} trace events of the FFI symbol (one launch per call)", k.sym());
        assert_eq!(matvec_events, 1, "{} m={m}: {matvec_events} matvec events in the call window", k.sym());
        assert!(us < LAUNCH_CAP_US, "{} m={m} {nrows}x{ncols}: launch {us} us >= {LAUNCH_CAP_US} us (3/4 TDR)", k.sym());

        let big0 = down_bytes(&o0, m * row_b);
        let big1 = if k.is_kv() { down_bytes(&o1, m * row_b) } else { Vec::new() };

        // Reference rows and the bit compare.
        let mut covered = vec![false; m];
        if k.is_kv() {
            let v = v.unwrap();
            let rk = gpu.alloc::<f32>(nrows).unwrap();
            let rv = gpu.alloc::<f32>(nrows).unwrap();
            for r in 0..m {
                let rc = unsafe {
                    call_kv_1row(k, w, v, act.as_ptr().add(r * ncols), rk.as_mut_ptr(), rv.as_mut_ptr(),
                                 nrows as i32, ncols as i32)
                };
                assert_eq!(rc, 0, "1-row _kv of {} rc={rc}", k.sym());
                gpu.sync();
                let mut a = vec![0f32; nrows];
                let mut b = vec![0f32; nrows];
                rk.copy_to_host(&mut a).unwrap();
                rv.copy_to_host(&mut b).unwrap();
                let ab: Vec<u8> = a.iter().flat_map(|x| x.to_bits().to_le_bytes()).collect();
                let bb: Vec<u8> = b.iter().flat_map(|x| x.to_bits().to_le_bytes()).collect();
                assert!(big0[r * row_b..(r + 1) * row_b] == ab[..],
                        "{} m={m} row {r}: K row != 1-row _kv kernel", k.sym());
                assert!(big1[r * row_b..(r + 1) * row_b] == bb[..],
                        "{} m={m} row {r}: V row != 1-row _kv kernel", k.sym());
                covered[r] = true;
            }
        } else {
            let ro = gpu.alloc::<u8>(REF_M * row_b).unwrap();
            let mut starts: Vec<usize> = (0..m).step_by(REF_M).collect();
            if m > REF_M && m % REF_M != 0 {
                *starts.last_mut().unwrap() = m - REF_M; // tail: an m = 16 launch ending at row m-1
            }
            for &s in &starts {
                let rc = unsafe {
                    call_m(k, w, None, act.as_ptr().add(s * ncols), ro.as_mut_ptr(), std::ptr::null_mut(),
                           nrows as i32, ncols as i32, REF_M as i32)
                };
                assert_eq!(rc, 0, "{} m=16 reference rc={rc}", k.sym());
                gpu.sync();
                let refb = down_bytes(&ro, REF_M * row_b);
                for j in 0..REF_M {
                    let r = s + j;
                    if r >= m { break; }
                    assert!(big0[r * row_b..(r + 1) * row_b] == refb[j * row_b..(j + 1) * row_b],
                            "{} m={m} row {r}: != row {j} of the m=16 launch at start {s}", k.sym());
                    covered[r] = true;
                }
            }
        }
        assert!(covered.iter().all(|&c| c), "{} m={m}: reference does not cover every row", k.sym());
        if m >= 129 {
            let differs = (128..m).any(|r| big0[r * row_b..(r + 1) * row_b] != big0[(r - 128) * row_b..(r - 127) * row_b]);
            assert!(differs, "{} m={m}: rows r and r-128 are identical for every r >= 128", k.sym());
        }
        let mut h = fnv(&big0);
        if k.is_kv() { h ^= fnv(&big1).rotate_left(1); }
        println!("SOA_M_LIFT kernel={} m={m} rows_equal=1 launches={launches} us={us} shape={nrows}x{ncols} run={run}",
                 k.sym());
        rows.push(Row { m, us, hash: h });
    }
    rows
}

/// Qwen3.8-27B target + DSpine draft shapes per lifted kernel ((nrows, ncols) =
/// (out, in); gguf-analysis.md of the epic).
fn plan() -> Vec<(Kern, usize, usize, &'static str)> {
    vec![
        (Kern::Q6In, 248320, 5120, "lm_head"),
        (Kern::Q6In, 5120, 17408, "ffn_down"),
        (Kern::Q6In, 10240, 5120, "gdn_attn_qkv"),
        (Kern::Q6Io, 5120, 6144, "attn_output"),
        (Kern::Q4In, 10240, 5120, "gdn_attn_qkv"),
        (Kern::Q4In, 6144, 5120, "gdn_attn_gate"),
        (Kern::Q4In, 12288, 5120, "fa_attn_q"),
        (Kern::Q4In, 17408, 5120, "ffn_gate_up"),
        (Kern::Q4In, 5120, 17408, "ffn_down"),
        (Kern::Q4In, 5120, 6144, "attn_output"),
        (Kern::Q4In, 4096, 5120, "draft_attn_q"),
        (Kern::Q4In, 1024, 5120, "draft_attn_kv"),
        (Kern::Q4In, 5120, 4096, "draft_attn_output"),
        (Kern::Q4In, 5120, 25600, "draft_fc"),
        (Kern::Q4Io, 5120, 6144, "attn_output"),
        (Kern::Q5In, 5120, 6144, "ssm_out"),
        (Kern::Q5Io, 5120, 6144, "ssm_out"),
        (Kern::KvQ4Q4, 1024, 5120, "fa_attn_kv"),
        (Kern::KvQ4Q6, 1024, 5120, "fa_attn_kv"),
        (Kern::KvQ8, 1024, 5120, "fa_attn_kv_q8_0"),
    ]
}

#[laiath_test_macros::laiath_test(
    wl="ALL", suite="none", tier="T2", status="active", needs_gpu="inference",
    model="model-agnostic", feature="M3-batching,M5-spec-decode", exe="none", api="none",
    judgment="deterministic-assert",
)]
#[test]
fn soa_m_grid_lift_bits() {
    // RT-239: trace on before the first kernel call (enabled() caches at first use).
    let dir = std::env::temp_dir().join(format!("soa_m_lift_{}", std::process::id()));
    std::fs::create_dir_all(&dir).unwrap();
    let path = dir.join("trace.jsonl");
    // SAFETY: single-threaded test (--test-threads=1); set before any reader.
    unsafe {
        std::env::set_var("LAIATH_TRACE_KERNELS", "1");
        std::env::set_var("LAIATH_TRACE_FILE", &path);
    }
    assert!(laiath_kernels::trace::enabled(), "kernel trace did not turn on");
    let tr = Trace { path };

    let gpu = GpuDevice::init().expect("GPU init");
    let global_mem = unsafe { laiath_kernels::gpu::laiath_gpu_global_mem_size() };
    println!("SOA_M_LIFT_BOX global_mem={global_mem}");

    let mut acts: BTreeMap<usize, DeviceBuffer<u16>> = BTreeMap::new();
    let mut hashes: BTreeMap<(usize, usize), u64> = BTreeMap::new();
    let mut first_us: BTreeMap<(usize, usize), u128> = BTreeMap::new();
    let mut lm_us: Vec<(f64, f64)> = Vec::new();
    let mut lm_max_us = 0u128;

    for (pi, &(k, nrows, ncols, tag)) in plan().iter().enumerate() {
        let act = acts.entry(ncols).or_insert_with(|| up(&gpu, &activations(ncols)));
        let (dk, dv) = k.dts();
        let w = make_soa(&gpu, dk, nrows, ncols, 0x5EED_0000 + pi as u64 * 64);
        let v = dv.map(|d| make_soa(&gpu, d, nrows, ncols, 0x5EED_8000 + pi as u64 * 64));
        println!("SOA_M_LIFT_SHAPE kernel={} shape={nrows}x{ncols} role={tag}", k.sym());
        for run in 1..=2 {
            let rows = run_shape(&gpu, &tr, k, nrows, ncols, run, &w, v.as_ref(), act);
            for r in rows {
                let key = (pi, r.m);
                match hashes.get(&key) {
                    None => { hashes.insert(key, r.hash); first_us.insert(key, r.us); }
                    Some(&h1) => {
                        assert_eq!(h1, r.hash, "R2R: {} {nrows}x{ncols} m={} run 2 != run 1", k.sym(), r.m);
                        println!("SOA_M_LIFT_R2R kernel={} shape={nrows}x{ncols} m={} identical=1", k.sym(), r.m);
                        let best = r.us.min(first_us[&key]);
                        assert!(best < TDR_US, "{} m={} {nrows}x{ncols}: faster of 2 launches {best} us >= {TDR_US} us \
                                 (TDR half, RT-236)", k.sym(), r.m);
                    }
                }
                if k == Kern::Q6In && nrows == 248320 {
                    lm_max_us = lm_max_us.max(r.us);
                    if r.m >= 129 { lm_us.push((r.m as f64, r.us as f64)); }
                }
            }
        }
        drop(w);
        drop(v);
        gpu.sync();
    }

    // Facts (RT-243): linear fit of the Q6_K LM-head launch time over m = 129/144/272/280
    // (both runs), the m at which it reaches 1 s, and the global_mem at which RA-15's
    // admitted-m bound floor((0.95 G - fixed) / row_bytes) reaches that m.
    let n = lm_us.len() as f64;
    let (sx, sy) = lm_us.iter().fold((0.0, 0.0), |a, &(x, y)| (a.0 + x, a.1 + y));
    let (mx, my) = (sx / n, sy / n);
    let sxy: f64 = lm_us.iter().map(|&(x, y)| (x - mx) * (y - my)).sum();
    let sxx: f64 = lm_us.iter().map(|&(x, _)| (x - mx) * (x - mx)).sum();
    let slope = sxy / sxx;
    let icpt = my - slope * mx;
    let m_1s = (TDR_US as f64 - icpt) / slope;
    let g_at = (m_1s.floor() * RA15_ROW_BYTES + RA15_FIXED_BYTES) / 0.95;
    println!("SOA_M_LIFT_FIT kernel=lm_head_q6_k slope_us_per_row={slope:.2} intercept_us={icpt:.1} \
              m_1s={m_1s:.0} ra15_global_mem_at_m_1s={g_at:.0} max_us={lm_max_us}");
    println!("SOA_M_LIFT_DONE shapes={} rows_per_run={}", plan().len(), plan().len() * M_SET.len());
}

#[cfg(test)]
mod __laiath_dump {
    laiath_test_meta::dump_meta_test!();
}
