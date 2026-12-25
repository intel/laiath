// Copyright (C) 2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0

//! qwen4moe MTP batch, KB3: the two m-row hc mix entries raised to `1..=80` rows in ONE launch
//! (`laiath_qwen4moe_hc_mix_decode_q8_m` m >= 2 and `laiath_qwen4moe_hc_mix_mrow_q8` m = 1 and m >= 6 run the row-tiled
//! kernel `launch_r` of sycl/esimd_qwen4moe_hc_mix_mrow.cpp; mrow m = 2..5 keep `launch` / `launch_s`), on the real
//! Q8_0 hc weights of the GGUF named by `LAIATH_Q4M_GGUF` (first shard), split to SOA as weights.rs `split_q8_to_soa`.
//!
//! `batch_hc_bitident`: for each entry x config (INIT + inject, COMBINE + inject, NORM_ONLY + inject on layer 3
//! hc_attn; COMBINE without inject on the output head mix) x R in {1, 2, 5, 8, 12, 40, 80}: ONE call over R rows
//! (each row its own residual / block_out / inj_prev); mixed, res (updated in place) and inj_out of every row r are
//! BITWISE equal to the m = 1 call `laiath_qwen4moe_hc_mix_decode_q8` on row r's buffers. Every batched call raises
//! `laiath_kernels::submit_count()` by exactly 1 (DA-13 / RT-2: no loop over rows or row tiles around a submit), and
//! rows >= R of mixed / inj_out / res are not written (NaN / sentinel kept). Control: rows differ from each other.
//! Then m = 0 and m = 81 return -4 without a submission.
//!
//! `r2r_qwen4moe_batch_hc`: each entry at R = 80 (COMBINE + inject) run twice from the same inputs (res is reset,
//! the output buffers are never cleared between runs); outputs bitwise equal (`tests/r2r_util.rs`).
//!
//! Needs a GPU and the GGUF (fails otherwise, never self-skips). Run:
//!   LAIATH_Q4M_GGUF=<shard 1> cargo test --release -p laiath-kernels --features sycl \
//!     --test gpu_qwen4moe_batch_hc_test -- --include-ignored <name> --exact --nocapture

#![cfg(feature = "sycl")]

#[path = "r2r_util.rs"]
mod r2r_util;

use std::io::{Read, Seek, SeekFrom};
use std::sync::Mutex;

use laiath_kernels::gpu::{DeviceBuffer, GpuDevice};
use laiath_kernels::hc_mix::{HC_MODE_COMBINE, HC_MODE_INIT, HC_MODE_NORM_ONLY};
use laiath_kernels::qwen4moe::{
    laiath_qwen4moe_hc_mix_decode_q8, laiath_qwen4moe_hc_mix_decode_q8_m, laiath_qwen4moe_hc_mix_mrow_q8,
    laiath_qwen4moe_hc_mix_rrow_q8, HC_MIX_DECODE_Q8_M_MAX, HC_MIX_DECODE_SCRATCH, HC_MIX_MROW_MAX, HC_MIX_RROW_ROWS_MAX,
};
use laiath_kernels::submit_count;
use laiath_model::gguf::GgufFile;
use laiath_test_macros::laiath_test;

const RS: [usize; 7] = [1, 2, 5, 8, 12, 40, 80];
const RMAX: usize = 80;
const HC: usize = 4;
const HIDDEN: usize = 2048;
const LOW_RANK: usize = 256;
const WIDE: usize = HC * HIDDEN;
const SC: usize = HC_MIX_DECODE_SCRATCH;
const Q8_BLK: usize = 34;
const DT_F32: u32 = 0;
const DT_Q8_0: u32 = 8;
const RES_SENTINEL: f32 = 12345.5;

/// The two tests share the process-wide submit counter: run them one at a time.
static SERIAL: Mutex<()> = Mutex::new(());

struct Rng(u64);
impl Rng {
    fn new(seed: u64) -> Self { Rng(seed.wrapping_mul(0x9E37_79B9_7F4A_7C15) | 1) }
    fn next(&mut self) -> u64 {
        self.0 ^= self.0 >> 12;
        self.0 ^= self.0 << 25;
        self.0 ^= self.0 >> 27;
        self.0.wrapping_mul(0x2545_F491_4F6C_DD1D)
    }
    fn normal(&mut self) -> f32 {
        let u1 = (self.next() >> 11) as f64 / (1u64 << 53) as f64;
        let u2 = (self.next() >> 11) as f64 / (1u64 << 53) as f64;
        ((-2.0 * (1.0 - u1).ln()).sqrt() * (2.0 * std::f64::consts::PI * u2).cos()) as f32
    }
}

fn up<T: Copy>(gpu: &GpuDevice, v: &[T]) -> DeviceBuffer<T> {
    let b = gpu.alloc::<T>(v.len()).unwrap();
    b.copy_from_host(v).unwrap();
    b
}
fn rd(b: &DeviceBuffer<f32>, n: usize) -> Vec<f32> {
    let mut h = vec![0f32; n];
    b.copy_to_host(&mut h[..n]).unwrap();
    h
}
fn bits(v: &[f32]) -> Vec<u32> { v.iter().map(|x| x.to_bits()).collect() }
fn bytes_f32(v: &[f32]) -> Vec<u8> { v.iter().flat_map(|x| x.to_le_bytes()).collect() }

fn read_raw(gguf: &GgufFile, name: &str, dtype: u32, dims: &[u64], nbytes: usize) -> Vec<u8> {
    let t = gguf.tensor_info(name).unwrap_or_else(|| panic!("tensor {name} missing"));
    assert_eq!(t.dtype, dtype, "{name}: dtype {} != {dtype}", t.dtype);
    assert_eq!(t.dims, dims, "{name}: dims {:?} != {dims:?}", t.dims);
    let (path, off) = gguf.tensor_location(t);
    let mut f = std::fs::File::open(path).expect("open shard");
    f.seek(SeekFrom::Start(off)).unwrap();
    let mut b = vec![0u8; nbytes];
    f.read_exact(&mut b).unwrap();
    b
}
fn f32s(b: &[u8]) -> Vec<f32> { b.chunks_exact(4).map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]])).collect() }

/// weights.rs `split_q8_to_soa`: AOS Q8_0 blocks -> (fp16 scales, int8 values).
fn split_q8_to_soa(packed: &[u8]) -> (Vec<u16>, Vec<i8>) {
    let mut scales = Vec::with_capacity(packed.len() / Q8_BLK);
    let mut values = Vec::with_capacity(packed.len() / Q8_BLK * 32);
    for blk in packed.chunks_exact(Q8_BLK) {
        scales.push(u16::from_le_bytes([blk[0], blk[1]]));
        values.extend(blk[2..].iter().map(|&q| q as i8));
    }
    (scales, values)
}

struct Soa {
    d: DeviceBuffer<u16>,
    q: DeviceBuffer<i8>,
}
fn up_soa(gpu: &GpuDevice, packed: &[u8]) -> Soa {
    let (d, q) = split_q8_to_soa(packed);
    Soa { d: up(gpu, &d), q: up(gpu, &q) }
}

struct Set {
    name: &'static str,
    gamma: DeviceBuffer<f32>,
    down: Soa,
    up: Soa,
    inject: Option<Soa>,
}

fn load_attn3(gguf: &GgufFile, gpu: &GpuDevice) -> Set {
    let rb = WIDE / 32 * Q8_BLK;
    let di = read_raw(gguf, "blk.3.hc_attn_down_inject.weight", DT_Q8_0, &[WIDE as u64, (LOW_RANK + HC) as u64],
        (LOW_RANK + HC) * rb);
    let upw = read_raw(gguf, "blk.3.hc_attn_up.weight", DT_Q8_0, &[LOW_RANK as u64, WIDE as u64],
        WIDE * (LOW_RANK / 32) * Q8_BLK);
    let gm = read_raw(gguf, "blk.3.hc_attn_norm.weight", DT_F32, &[WIDE as u64], WIDE * 4);
    Set { name: "blk.3.hc_attn", gamma: up(gpu, &f32s(&gm)), down: up_soa(gpu, &di[..LOW_RANK * rb]), up: up_soa(gpu, &upw),
        inject: Some(up_soa(gpu, &di[LOW_RANK * rb..])) }
}

fn load_head(gguf: &GgufFile, gpu: &GpuDevice) -> Set {
    let dn = read_raw(gguf, "output_hc_down.weight", DT_Q8_0, &[WIDE as u64, LOW_RANK as u64], LOW_RANK * (WIDE / 32) * Q8_BLK);
    let upw = read_raw(gguf, "output_hc_up.weight", DT_Q8_0, &[LOW_RANK as u64, WIDE as u64], WIDE * (LOW_RANK / 32) * Q8_BLK);
    let gm = read_raw(gguf, "output_hc_norm.weight", DT_F32, &[WIDE as u64], WIDE * 4);
    Set { name: "output_hc", gamma: up(gpu, &f32s(&gm)), down: up_soa(gpu, &dn), up: up_soa(gpu, &upw), inject: None }
}

struct Fix {
    gpu: GpuDevice,
    eps: f32,
    attn: Set,
    head: Set,
    res0: Vec<f32>,             // [RMAX, WIDE] input residual rows
    bo: DeviceBuffer<f32>,      // [RMAX, HIDDEN]
    inj_prev: DeviceBuffer<f32>, // [RMAX, HC]
    // batched call buffers
    res: DeviceBuffer<f32>,
    sc: DeviceBuffer<f32>,      // [RMAX, SC] (mrow uses stride LOW_RANK inside it)
    mixed: DeviceBuffer<f32>,
    inj_out: DeviceBuffer<f32>,
    // m = 1 reference buffers (one row)
    r_res: DeviceBuffer<f32>,
    r_sc: DeviceBuffer<f32>,
    r_mixed: DeviceBuffer<f32>,
    r_inj: DeviceBuffer<f32>,
}

fn fixture() -> Fix {
    let path = std::env::var("LAIATH_Q4M_GGUF").expect("LAIATH_Q4M_GGUF must name the first GGUF shard");
    let gguf = GgufFile::open(&path).expect("open gguf");
    let arch = gguf.get_str("general.architecture").expect("arch").to_string();
    let eps = gguf.get_f32(&format!("{arch}.attention.layer_norm_rms_epsilon")).unwrap_or(1e-6);
    let gpu = GpuDevice::init().expect("GPU init");
    let attn = load_attn3(&gguf, &gpu);
    let head = load_head(&gguf, &gpu);
    let mut rng = Rng::new(20261210);
    // Row t: its own scale, so a row mix-up is visible.
    let res0: Vec<f32> = (0..RMAX * WIDE).map(|i| rng.normal() * (0.5 + (i / WIDE % 7) as f32 * 0.3)).collect();
    let bo_h: Vec<f32> = (0..RMAX * HIDDEN).map(|_| rng.normal() * 0.5).collect();
    let ip_h: Vec<f32> = (0..RMAX * HC).map(|_| rng.normal() * 2.0).collect();
    Fix {
        eps,
        attn,
        head,
        bo: up(&gpu, &bo_h),
        inj_prev: up(&gpu, &ip_h),
        res: up(&gpu, &res0),
        sc: up(&gpu, &vec![0f32; RMAX * SC]),
        mixed: up(&gpu, &vec![0f32; RMAX * HIDDEN]),
        inj_out: up(&gpu, &vec![0f32; RMAX * HC]),
        r_res: up(&gpu, &vec![0f32; WIDE]),
        r_sc: up(&gpu, &vec![0f32; SC]),
        r_mixed: up(&gpu, &vec![0f32; HIDDEN]),
        r_inj: up(&gpu, &vec![0f32; HC]),
        res0,
        gpu,
    }
}

#[derive(Clone, Copy, PartialEq, Debug)]
enum Entry {
    DecodeQ8M,
    Mrow,
}

fn wptrs(w: &Set) -> (*const u16, *const i8) {
    w.inject.as_ref().map_or((std::ptr::null(), std::ptr::null()), |s| (s.d.as_ptr(), s.q.as_ptr()))
}

/// One batched call over rows 0..r of the fixture's batched buffers.
fn call_batched(f: &Fix, e: Entry, w: &Set, mode: i32, r: usize) -> i32 {
    let (wid, wiq) = wptrs(w);
    let io = if wiq.is_null() { std::ptr::null_mut() } else { f.inj_out.as_mut_ptr() };
    let bo = if mode == HC_MODE_NORM_ONLY { std::ptr::null() } else { f.bo.as_ptr() };
    let (h, n, l) = (HC as i32, HIDDEN as i32, LOW_RANK as i32);
    unsafe {
        match e {
            Entry::DecodeQ8M => laiath_qwen4moe_hc_mix_decode_q8_m(
                mode, f.res.as_mut_ptr(), bo, f.inj_prev.as_ptr(), w.gamma.as_ptr(), wid, wiq, w.down.d.as_ptr(),
                w.down.q.as_ptr(), w.up.d.as_ptr(), w.up.q.as_ptr(), f.sc.as_mut_ptr(), f.mixed.as_mut_ptr(), io,
                r as i32, h, n, l, f.eps),
            Entry::Mrow => laiath_qwen4moe_hc_mix_mrow_q8(
                mode, r as i32, f.res.as_mut_ptr(), bo, f.inj_prev.as_ptr(), w.gamma.as_ptr(), wid, wiq,
                w.down.d.as_ptr(), w.down.q.as_ptr(), w.up.d.as_ptr(), w.up.q.as_ptr(), f.sc.as_mut_ptr(),
                f.mixed.as_mut_ptr(), io, h, n, l, f.eps),
        }
    }
}

/// Reference outputs of row t: the m = 1 decode call on row t's input (mixed [HIDDEN], res [WIDE], inj_out [HC]).
fn ref_row(f: &Fix, w: &Set, mode: i32, t: usize) -> (Vec<f32>, Vec<f32>, Vec<f32>) {
    let (wid, wiq) = wptrs(w);
    f.r_res.copy_from_host(&f.res0[t * WIDE..(t + 1) * WIDE]).unwrap();
    f.r_mixed.copy_from_host(&vec![f32::NAN; HIDDEN]).unwrap();
    f.r_inj.copy_from_host(&vec![f32::NAN; HC]).unwrap();
    let io = if wiq.is_null() { std::ptr::null_mut() } else { f.r_inj.as_mut_ptr() };
    let bo = if mode == HC_MODE_NORM_ONLY { std::ptr::null() } else { unsafe { f.bo.as_ptr().add(t * HIDDEN) } };
    let rc = unsafe {
        laiath_qwen4moe_hc_mix_decode_q8(mode, f.r_res.as_mut_ptr(), bo, f.inj_prev.as_ptr().add(t * HC), w.gamma.as_ptr(),
            wid, wiq, w.down.d.as_ptr(), w.down.q.as_ptr(), w.up.d.as_ptr(), w.up.q.as_ptr(), f.r_sc.as_mut_ptr(),
            f.r_mixed.as_mut_ptr(), io, HC as i32, HIDDEN as i32, LOW_RANK as i32, f.eps)
    };
    assert_eq!(rc, 0, "m = 1 reference {} mode {mode} row {t}: rc", w.name);
    f.gpu.sync();
    (rd(&f.r_mixed, HIDDEN), rd(&f.r_res, WIDE), rd(&f.r_inj, HC))
}

/// Reset the batched buffers: res rows 0..r = input, rows >= r = sentinel; mixed / inj_out = NaN.
fn reset(f: &Fix, r: usize) {
    let mut res = f.res0[..r * WIDE].to_vec();
    res.resize(RMAX * WIDE, RES_SENTINEL);
    f.res.copy_from_host(&res).unwrap();
    f.mixed.copy_from_host(&vec![f32::NAN; RMAX * HIDDEN]).unwrap();
    f.inj_out.copy_from_host(&vec![f32::NAN; RMAX * HC]).unwrap();
    f.gpu.sync();
}

fn cmp(what: &str, got: &[f32], want: &[f32]) {
    assert_eq!(got.len(), want.len());
    if bits(got) != bits(want) {
        let n = got.iter().zip(want).filter(|(a, b)| a.to_bits() != b.to_bits()).count();
        let i = got.iter().zip(want).position(|(a, b)| a.to_bits() != b.to_bits()).unwrap();
        panic!("{what}: {n} of {} elements differ bitwise, first [{i}] got {} want {}", got.len(), got[i], want[i]);
    }
}

#[laiath_test(
    wl="ALL", suite="Nightly", tier="T1", status="ignored", needs_gpu="inference",
    model="model-agnostic", feature="M3-batching", exe="none", api="none",
    judgment="deterministic-assert",
)]
#[test]
#[ignore]
fn batch_hc_bitident() {
    let _g = SERIAL.lock().unwrap_or_else(|e| e.into_inner());
    assert_eq!(HC_MIX_MROW_MAX, RMAX);
    assert_eq!(HC_MIX_DECODE_Q8_M_MAX, RMAX);
    let f = fixture();
    let configs: [(&Set, i32); 4] = [
        (&f.attn, HC_MODE_INIT),
        (&f.attn, HC_MODE_COMBINE),
        (&f.attn, HC_MODE_NORM_ONLY),
        (&f.head, HC_MODE_COMBINE),
    ];
    let mut n_calls = 0usize;
    for &(w, mode) in &configs {
        let has_inj = w.inject.is_some();
        let refs: Vec<_> = (0..RMAX).map(|t| ref_row(&f, w, mode, t)).collect();
        assert!(refs.iter().all(|(m, r, _)| m.iter().chain(r).all(|v| v.is_finite())), "{} mode {mode}: non-finite reference", w.name);
        assert!(bits(&refs[0].0) != bits(&refs[1].0), "{} mode {mode}: rows 0 and 1 equal, row control vacuous", w.name);
        for e in [Entry::DecodeQ8M, Entry::Mrow] {
            for &r in &RS {
                reset(&f, r);
                let c0 = submit_count();
                let rc = call_batched(&f, e, w, mode, r);
                let c1 = submit_count();
                assert_eq!(rc, 0, "{e:?} {} mode {mode} R={r}: rc", w.name);
                assert_eq!(c1 - c0, 1, "{e:?} {} mode {mode} R={r}: submit_count delta", w.name);
                f.gpu.sync();
                let (mx, rs, io) = (rd(&f.mixed, RMAX * HIDDEN), rd(&f.res, RMAX * WIDE), rd(&f.inj_out, RMAX * HC));
                for t in 0..r {
                    let tag = format!("{e:?} {} mode {mode} R={r} row {t}", w.name);
                    cmp(&format!("{tag} mixed"), &mx[t * HIDDEN..(t + 1) * HIDDEN], &refs[t].0);
                    cmp(&format!("{tag} res"), &rs[t * WIDE..(t + 1) * WIDE], &refs[t].1);
                    if has_inj {
                        cmp(&format!("{tag} inj_out"), &io[t * HC..(t + 1) * HC], &refs[t].2);
                    }
                }
                // rows >= R untouched (OOB guard of the tail tile / group)
                assert!(mx[r * HIDDEN..].iter().all(|v| v.is_nan()), "{e:?} R={r}: mixed written past row R");
                assert!(io[r * HC..].iter().all(|v| v.is_nan()), "{e:?} R={r}: inj_out written past row R");
                assert!(rs[r * WIDE..].iter().all(|&v| v == RES_SENTINEL), "{e:?} R={r}: res written past row R");
                if !has_inj {
                    assert!(io.iter().all(|v| v.is_nan()), "{e:?} R={r}: inj_out written without inject");
                }
                n_calls += 1;
                println!("BATCH-HC {e:?} {:13} mode {mode} R={r:2}: {r} rows bitwise == m=1 call, submit delta 1", w.name);
            }
        }
    }
    assert_eq!(n_calls, configs.len() * 2 * RS.len());

    // Refused row counts: -4, no submission.
    let c0 = submit_count();
    for e in [Entry::DecodeQ8M, Entry::Mrow] {
        assert_eq!(call_batched(&f, e, &f.attn, HC_MODE_COMBINE, 0), -4, "{e:?} m 0");
        assert_eq!(call_batched(&f, e, &f.attn, HC_MODE_COMBINE, RMAX + 1), -4, "{e:?} m 81");
    }
    assert_eq!(submit_count(), c0, "a refused call made a submission");
    println!("*** PASS batch_hc_bitident ({n_calls} batched calls, R in {RS:?}) ***");
}

#[laiath_test(
    wl="ALL", suite="Nightly", tier="T1", status="ignored", needs_gpu="inference",
    model="model-agnostic", feature="M3-batching", exe="none", api="none",
    judgment="deterministic-assert",
)]
#[test]
#[ignore]
fn r2r_qwen4moe_batch_hc() {
    use r2r_util::assert_r2r_bitexact;
    let _g = SERIAL.lock().unwrap_or_else(|e| e.into_inner());
    let f = fixture();
    let r = RMAX;
    for e in [Entry::DecodeQ8M, Entry::Mrow] {
        // res is reset to the same input before each run (it is updated in place); mixed / inj_out / scratch are
        // allocated once and never cleared between the runs.
        assert_r2r_bitexact(2, || {
            let mut res = f.res0.clone();
            res.truncate(r * WIDE);
            f.res.copy_from_host(&res).unwrap();
            f.gpu.sync();
            assert_eq!(call_batched(&f, e, &f.attn, HC_MODE_COMBINE, r), 0);
            f.gpu.sync();
            let mut v = bytes_f32(&rd(&f.mixed, r * HIDDEN));
            v.extend(bytes_f32(&rd(&f.res, r * WIDE)));
            v.extend(bytes_f32(&rd(&f.inj_out, r * HC)));
            v
        });
        println!("R2R-BATCH-HC {e:?} R={r} ok");
    }
    println!("*** PASS r2r_qwen4moe_batch_hc ***");
}

// ---------------------------------------------------------------- 12-11 S2 KR-K1c helpers (gpu_qwen4moe_df2b_test.rs)
/// One `laiath_qwen4moe_hc_mix_rrow_q8` call over rows 0..r of the fixture's batched buffers.
fn call_rrow(f: &Fix, w: &Set, mode: i32, r: usize) -> i32 {
    let (wid, wiq) = wptrs(w);
    let io = if wiq.is_null() { std::ptr::null_mut() } else { f.inj_out.as_mut_ptr() };
    let bo = if mode == HC_MODE_NORM_ONLY { std::ptr::null() } else { f.bo.as_ptr() };
    unsafe {
        laiath_qwen4moe_hc_mix_rrow_q8(
            mode, r as i32, f.res.as_mut_ptr(), bo, f.inj_prev.as_ptr(), w.gamma.as_ptr(), wid, wiq, w.down.d.as_ptr(),
            w.down.q.as_ptr(), w.up.d.as_ptr(), w.up.q.as_ptr(), f.sc.as_mut_ptr(), f.mixed.as_mut_ptr(), io,
            HC as i32, HIDDEN as i32, LOW_RANK as i32, f.eps)
    }
}

/// Buffers of the per-session solo reference (the solo verify's `laiath_qwen4moe_hc_mix_mrow_q8` on each session's
/// rows alone), R <= 32 rows.
struct SoloBufs {
    res: DeviceBuffer<f32>,
    sc: DeviceBuffer<f32>,
    mixed: DeviceBuffer<f32>,
    inj: DeviceBuffer<f32>,
}
fn solo_bufs(gpu: &GpuDevice) -> SoloBufs {
    let n = HC_MIX_RROW_ROWS_MAX;
    SoloBufs {
        res: up(gpu, &vec![0f32; n * WIDE]),
        sc: up(gpu, &vec![0f32; n * SC]),
        mixed: up(gpu, &vec![f32::NAN; n * HIDDEN]),
        inj: up(gpu, &vec![f32::NAN; n * HC]),
    }
}
/// The solo verify's calls: `laiath_qwen4moe_hc_mix_mrow_q8` with m = n_s (`laiath_qwen4moe_hc_mix_decode_q8` for
/// n_s = 1) once per session of `ns` on row slices of
/// `sb` (inputs of the fixture rows); returns the OR of the rcs.
fn solo_mrow(f: &Fix, sb: &SoloBufs, w: &Set, mode: i32, ns: &[usize]) -> i32 {
    let (wid, wiq) = wptrs(w);
    let (mut r0, mut acc) = (0usize, 0i32);
    for &n in ns {
        acc |= unsafe {
            let io = if wiq.is_null() { std::ptr::null_mut() } else { sb.inj.as_mut_ptr().add(r0 * HC) };
            let bo = if mode == HC_MODE_NORM_ONLY { std::ptr::null() } else { f.bo.as_ptr().add(r0 * HIDDEN) };
            // A 1-row session: the solo verify's m = 1 mix (the dGPU mrow entry takes m >= 2).
            if n == 1 {
                laiath_qwen4moe_hc_mix_decode_q8(
                    mode, sb.res.as_mut_ptr().add(r0 * WIDE), bo, f.inj_prev.as_ptr().add(r0 * HC), w.gamma.as_ptr(),
                    wid, wiq, w.down.d.as_ptr(), w.down.q.as_ptr(), w.up.d.as_ptr(), w.up.q.as_ptr(),
                    sb.sc.as_mut_ptr().add(r0 * SC), sb.mixed.as_mut_ptr().add(r0 * HIDDEN), io, HC as i32,
                    HIDDEN as i32, LOW_RANK as i32, f.eps)
            } else {
                laiath_qwen4moe_hc_mix_mrow_q8(
                    mode, n as i32, sb.res.as_mut_ptr().add(r0 * WIDE), bo, f.inj_prev.as_ptr().add(r0 * HC),
                    w.gamma.as_ptr(), wid, wiq, w.down.d.as_ptr(), w.down.q.as_ptr(), w.up.d.as_ptr(), w.up.q.as_ptr(),
                    sb.sc.as_mut_ptr().add(r0 * SC), sb.mixed.as_mut_ptr().add(r0 * HIDDEN), io, HC as i32,
                    HIDDEN as i32, LOW_RANK as i32, f.eps)
            }
        };
        r0 += n;
    }
    acc
}

/// `df2b_rrow_bitident`, hc part, for each config (INIT + inject, COMBINE + inject, NORM_ONLY + inject on layer 3
/// hc_attn; COMBINE without inject on the output head mix):
///  - every R in 1..=32: ONE call (submit delta 1); mixed / res / inj_out of every row r bitwise equal to the m = 1
///    `laiath_qwen4moe_hc_mix_decode_q8` on row r; rows >= R not written;
///  - the tables N=1 {1}, N=1 {8}, N=4 {1,1,1,1}, {8,8,2,3}, 4x4, 4x8 and the ragged {8,3,5,1,7,2,6}: the R rows
///    bitwise equal to the solo verify's `laiath_qwen4moe_hc_mix_mrow_q8` on each session's rows alone (DA-1);
/// then m = 0 and m = 33 return -4 without a submission.
#[allow(dead_code)]
pub(crate) fn df2b_rrow_check() {
    assert_eq!(HC_MIX_RROW_ROWS_MAX, 32);
    assert!(SC >= LOW_RANK);
    let f = fixture();
    let sb = solo_bufs(&f.gpu);
    let rmax = HC_MIX_RROW_ROWS_MAX;
    let configs: [(&Set, i32); 4] =
        [(&f.attn, HC_MODE_INIT), (&f.attn, HC_MODE_COMBINE), (&f.attn, HC_MODE_NORM_ONLY), (&f.head, HC_MODE_COMBINE)];
    let tables: [&[usize]; 7] = [&[1], &[8], &[1, 1, 1, 1], &[8, 8, 2, 3], &[4, 4, 4, 4], &[8, 8, 8, 8], &[8, 3, 5, 1, 7, 2, 6]];
    let mut n_calls = 0usize;
    for &(w, mode) in &configs {
        let has_inj = w.inject.is_some();
        let refs: Vec<_> = (0..rmax).map(|t| ref_row(&f, w, mode, t)).collect();
        assert!(bits(&refs[0].0) != bits(&refs[1].0), "{} mode {mode}: rows 0 and 1 equal, row control vacuous", w.name);
        for r in 1..=rmax {
            reset(&f, r);
            let c0 = submit_count();
            let rc = call_rrow(&f, w, mode, r);
            let c1 = submit_count();
            assert_eq!(rc, 0, "rrow {} mode {mode} R={r}: rc", w.name);
            assert_eq!(c1 - c0, 1, "rrow {} mode {mode} R={r}: submit_count delta", w.name);
            f.gpu.sync();
            let (mx, rs, io) = (rd(&f.mixed, RMAX * HIDDEN), rd(&f.res, RMAX * WIDE), rd(&f.inj_out, RMAX * HC));
            for t in 0..r {
                let tag = format!("rrow {} mode {mode} R={r} row {t}", w.name);
                cmp(&format!("{tag} mixed"), &mx[t * HIDDEN..(t + 1) * HIDDEN], &refs[t].0);
                cmp(&format!("{tag} res"), &rs[t * WIDE..(t + 1) * WIDE], &refs[t].1);
                if has_inj {
                    cmp(&format!("{tag} inj_out"), &io[t * HC..(t + 1) * HC], &refs[t].2);
                }
            }
            assert!(mx[r * HIDDEN..].iter().all(|v| v.is_nan()), "rrow R={r}: mixed written past row R");
            assert!(io[r * HC..].iter().all(|v| v.is_nan()), "rrow R={r}: inj_out written past row R");
            assert!(rs[r * WIDE..].iter().all(|&v| v == RES_SENTINEL), "rrow R={r}: res written past row R");
            if !has_inj {
                assert!(io.iter().all(|v| v.is_nan()), "rrow R={r}: inj_out written without inject");
            }
            n_calls += 1;
        }
        for ns in tables {
            let r: usize = ns.iter().sum();
            reset(&f, r);
            assert_eq!(call_rrow(&f, w, mode, r), 0, "rrow {} mode {mode} table {ns:?}: rc", w.name);
            sb.res.copy_from_host(&f.res0[..rmax * WIDE]).unwrap();
            sb.mixed.copy_from_host(&vec![f32::NAN; rmax * HIDDEN]).unwrap();
            sb.inj.copy_from_host(&vec![f32::NAN; rmax * HC]).unwrap();
            assert_eq!(solo_mrow(&f, &sb, w, mode, ns), 0, "solo mrow {} mode {mode} table {ns:?}: rc", w.name);
            f.gpu.sync();
            let tag = format!("rrow vs solo mrow {} mode {mode} table {ns:?}", w.name);
            cmp(&format!("{tag} mixed"), &rd(&f.mixed, r * HIDDEN), &rd(&sb.mixed, r * HIDDEN));
            cmp(&format!("{tag} res"), &rd(&f.res, r * WIDE), &rd(&sb.res, r * WIDE));
            if has_inj {
                cmp(&format!("{tag} inj_out"), &rd(&f.inj_out, r * HC), &rd(&sb.inj, r * HC));
            }
            n_calls += 1;
        }
        println!("DF2B-RROW hc_mix_rrow {:13} mode {mode}: R 1..=32 bitwise == m=1 decode per row (submit delta 1), \
                  tables {tables:?} bitwise == solo mrow per session", w.name);
    }
    let c0 = submit_count();
    assert_eq!(call_rrow(&f, &f.attn, HC_MODE_COMBINE, 0), -4, "rrow m 0");
    assert_eq!(call_rrow(&f, &f.attn, HC_MODE_COMBINE, rmax + 1), -4, "rrow m 33");
    assert_eq!(submit_count(), c0, "a refused rrow call made a submission");
    println!("DF2B-RROW hc_mix_rrow ok ({n_calls} calls, refusals m 0 / 33)");
}

/// `df2b_budget`, hc row: ONE `laiath_qwen4moe_hc_mix_rrow_q8` over the rows of sessions `ns` (COMBINE + inject,
/// layer 3, the KR-K0 basis) vs the solo verify's `laiath_qwen4moe_hc_mix_mrow_q8` once per session, timed by `tm`
/// (us) on the fixture's own device. Returns (rrow, solo).
#[allow(dead_code)]
pub(crate) fn df2b_rrow_time(ns: &[usize], tm: fn(&GpuDevice, &mut dyn FnMut() -> i32) -> f64) -> (f64, f64) {
    let f = fixture();
    let sb = solo_bufs(&f.gpu);
    let r: usize = ns.iter().sum();
    reset(&f, RMAX);
    sb.res.copy_from_host(&f.res0[..HC_MIX_RROW_ROWS_MAX * WIDE]).unwrap();
    let t_rrow = tm(&f.gpu, &mut || call_rrow(&f, &f.attn, HC_MODE_COMBINE, r));
    let t_solo = tm(&f.gpu, &mut || solo_mrow(&f, &sb, &f.attn, HC_MODE_COMBINE, ns));
    f.gpu.sync();
    (t_rrow, t_solo)
}

/// R2R of `laiath_qwen4moe_hc_mix_rrow_q8` at R = 32 (COMBINE + inject): two runs from the same inputs (res reset,
/// mixed / inj_out / scratch never cleared between the runs), outputs bitwise equal (`tests/r2r_util.rs`).
#[allow(dead_code)]
pub(crate) fn df2b_rrow_r2r() {
    let f = fixture();
    let r = HC_MIX_RROW_ROWS_MAX;
    r2r_util::assert_r2r_bitexact(2, || {
        f.res.copy_from_host(&f.res0[..r * WIDE]).unwrap();
        f.gpu.sync();
        assert_eq!(call_rrow(&f, &f.attn, HC_MODE_COMBINE, r), 0);
        f.gpu.sync();
        let mut v = bytes_f32(&rd(&f.mixed, r * HIDDEN));
        v.extend(bytes_f32(&rd(&f.res, r * WIDE)));
        v.extend(bytes_f32(&rd(&f.inj_out, r * HC)));
        v
    });
    println!("R2R-DF2B hc_mix_rrow R={r} ok");
}
