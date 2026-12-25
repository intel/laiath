// Copyright (C) 2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0

//! qwen4moe MTP batch, KB8: `laiath_qwen4moe_q5k_mrow` takes 1..=`Q5K_MROW_ROWS_MAX` (320 = 4 hc streams x 80
//! draft rows) input rows in ONE launch (the batched draft eh_proj no longer loops over 80-row tiles).
//!
//! Weights: the real `blk.<n>.nextn.eh_proj.weight` (Q5_K, 2048 out x 4096 in) of `LAIATH_Q4M_GGUF`, split to the
//! SOA planes the engine uses (`split_q5k_to_soa` layout: d | dmin | scales 12 | qh 32 | qs 128 per block).
//!
//! `q5k_rows320_bitident`: for R in {1, 5, 12, 80, 81, 160, 320}, ONE call over R rows raises
//! `laiath_kernels::submit_count()` by exactly 1, and row t of the output equals the m = 1 call on row t bitwise
//! (no write past row R). The same at R in {81, 160, 320} with three matrices in one launch (the full eh_proj plus
//! two row windows of it, so the matrix-group mapping of the tiled launch is checked against the same reference).
//! Bad arguments (R = 0, 321) are refused without a submission.
//!
//! `r2r_qwen4moe_q5k_rows320`: R = 320 and R = 81 run twice on never-cleared outputs, bitwise equal.
//!
//! `q5k_rows320_timing` (informational, prints only): one R = 320 launch vs 4 x 80-row launches, and R = 3 / 80.
//!
//! Needs a GPU and the GGUF (fails otherwise, never self-skips). Run:
//!   LAIATH_Q4M_GGUF=<shard 1> cargo test --release -p laiath-kernels --features sycl \
//!     --test gpu_qwen4moe_q5k_rows320_test -- --include-ignored <name> --exact --nocapture

#![cfg(feature = "sycl")]

#[path = "r2r_util.rs"]
mod r2r_util;

use std::io::{Read, Seek, SeekFrom};
use std::sync::Mutex;
use std::time::Instant;

use laiath_kernels::gpu::{DeviceBuffer, GpuDevice};
use laiath_kernels::qwen4moe::BATCH_ROWS_MAX;
use laiath_kernels::qwen4moe_mtp_rows::{
    laiath_qwen4moe_q5k_mrow, Q5kMrowMat, Q5K_MROW_M_MAX, Q5K_MROW_ROWS_MAX,
};
use laiath_kernels::submit_count;
use laiath_model::gguf::GgufFile;
use laiath_test_macros::laiath_test;

const RS: [usize; 7] = [1, 5, 12, 80, 81, 160, 320];
const RMAX: usize = 320;
const NR: usize = 2048; // eh_proj out
const NC: usize = 4096; // eh_proj in (2 * hidden)
const BPR: usize = NC / 256;
const DT_Q5_K: u32 = 13;
/// Row windows of eh_proj used as matrices 1 and 2 of the three-matrix launch: (first row, rows).
const WIN: [(usize, usize); 2] = [(100, 64), (1000, 40)];

/// The tests share the process-wide submit counter: run them one at a time.
static SERIAL: Mutex<()> = Mutex::new(());

fn lcg(s: &mut u64) -> u64 {
    *s = s.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
    *s
}
fn unit(s: &mut u64) -> f32 {
    (lcg(s) >> 40) as f32 / (1u64 << 24) as f32
}
fn up<T: Copy>(gpu: &GpuDevice, v: &[T]) -> DeviceBuffer<T> {
    let b = gpu.alloc::<T>(v.len()).unwrap();
    b.copy_from_host(v).unwrap();
    b
}
fn rd(b: &DeviceBuffer<f32>, n: usize) -> Vec<f32> {
    let mut h = vec![0f32; n];
    b.copy_to_host(&mut h).unwrap();
    h
}
fn nan_fill(b: &DeviceBuffer<f32>, n: usize) {
    b.copy_from_host(&vec![f32::NAN; n]).unwrap();
}
fn bits(v: &[f32]) -> Vec<u32> {
    v.iter().map(|x| x.to_bits()).collect()
}
fn bytes_f32(v: &[f32]) -> Vec<u8> {
    v.iter().flat_map(|x| x.to_le_bytes()).collect()
}

/// Activation rows: row t scaled differently, some exact zeros and large values.
fn x_rows(rows: usize, ncols: usize, seed: u64) -> Vec<f32> {
    let mut s = seed;
    (0..rows * ncols)
        .map(|i| {
            let u = unit(&mut s) - 0.5;
            let t = i / ncols;
            if i % 211 == 7 { 0.0 } else if i % 503 == 11 { 40.0 * u } else { u * (1.0 + (t % 7) as f32) }
        })
        .collect()
}

struct Fix {
    gpu: GpuDevice,
    d: DeviceBuffer<u8>,
    dmin: DeviceBuffer<u8>,
    sc: DeviceBuffer<u8>,
    qh: DeviceBuffer<u8>,
    qs: DeviceBuffer<u8>,
    x: DeviceBuffer<f32>,   // [320, 4096]
    out: [DeviceBuffer<f32>; 3], // [320, nrows_i]
    refo: DeviceBuffer<f32>, // [320, 2048], m = 1 calls
}

fn fixture() -> Fix {
    assert_eq!(Q5K_MROW_ROWS_MAX, RMAX, "Q5K_MROW_ROWS_MAX");
    assert_eq!(Q5K_MROW_M_MAX, BATCH_ROWS_MAX, "Q5K_MROW_M_MAX (register tile) unchanged");
    let gpu = GpuDevice::init().expect("GPU init");
    let path = std::env::var("LAIATH_Q4M_GGUF").expect("LAIATH_Q4M_GGUF must name the first GGUF shard");
    let gguf = GgufFile::open(&path).expect("open gguf");
    let name = (0..128)
        .map(|l| format!("blk.{l}.nextn.eh_proj.weight"))
        .find(|n| gguf.tensor_info(n).is_some())
        .expect("no nextn.eh_proj in the GGUF");
    let t = gguf.tensor_info(&name).unwrap();
    assert_eq!(t.dtype, DT_Q5_K, "{name} dtype");
    let nbytes = NR * BPR * 176;
    let (p, off) = gguf.tensor_location(t);
    let mut f = std::fs::File::open(p).expect("open shard");
    f.seek(SeekFrom::Start(off)).unwrap();
    let mut raw = vec![0u8; nbytes];
    f.read_exact(&mut raw).unwrap();
    println!("Q5K-ROWS320 weight {name} dims={:?} ({path})", t.dims);
    let (mut d, mut dmin, mut sc, mut qh, mut qs) = (Vec::new(), Vec::new(), Vec::new(), Vec::new(), Vec::new());
    for b in raw.chunks_exact(176) {
        d.extend_from_slice(&b[0..2]);
        dmin.extend_from_slice(&b[2..4]);
        sc.extend_from_slice(&b[4..16]);
        qh.extend_from_slice(&b[16..48]);
        qs.extend_from_slice(&b[48..176]);
    }
    Fix {
        d: up(&gpu, &d), dmin: up(&gpu, &dmin), sc: up(&gpu, &sc), qh: up(&gpu, &qh), qs: up(&gpu, &qs),
        x: up(&gpu, &x_rows(RMAX, NC, 0x5320)),
        out: [gpu.alloc::<f32>(RMAX * NR).unwrap(), gpu.alloc::<f32>(RMAX * WIN[0].1).unwrap(),
              gpu.alloc::<f32>(RMAX * WIN[1].1).unwrap()],
        refo: gpu.alloc::<f32>(RMAX * NR).unwrap(),
        gpu,
    }
}

/// eh_proj rows [row0, row0 + nrows) as one matrix writing `out`.
fn mat(f: &Fix, row0: usize, nrows: usize, out: *mut f32) -> Q5kMrowMat {
    let blk = row0 * BPR;
    unsafe {
        Q5kMrowMat {
            d: f.d.as_ptr().add(blk * 2), dmin: f.dmin.as_ptr().add(blk * 2), sc: f.sc.as_ptr().add(blk * 12),
            qh: f.qh.as_ptr().add(blk * 32), qs: f.qs.as_ptr().add(blk * 128), out, nrows: nrows as i32,
        }
    }
}
fn mats1(f: &Fix, out: *mut f32) -> [Q5kMrowMat; 3] {
    [mat(f, 0, NR, out), Q5kMrowMat::NONE, Q5kMrowMat::NONE]
}
fn mats3(f: &Fix) -> [Q5kMrowMat; 3] {
    [mat(f, 0, NR, f.out[0].as_mut_ptr()), mat(f, WIN[0].0, WIN[0].1, f.out[1].as_mut_ptr()),
     mat(f, WIN[1].0, WIN[1].1, f.out[2].as_mut_ptr())]
}
fn call(m: [Q5kMrowMat; 3], x: *const f32, r: usize) -> i32 {
    unsafe { laiath_qwen4moe_q5k_mrow(m, x, NC as i32, r as i32) }
}
fn counted(name: &str, r: usize, f: impl FnOnce() -> i32) {
    let c0 = submit_count();
    let rc = f();
    let c1 = submit_count();
    assert_eq!(rc, 0, "{name} R={r}: rc");
    assert_eq!(c1 - c0, 1, "{name} R={r}: submit_count delta (one launch per call)");
}
fn cmp(name: &str, r: usize, row: usize, got: &[f32], want: &[f32]) {
    if bits(got) != bits(want) {
        let i = got.iter().zip(want).position(|(a, b)| a.to_bits() != b.to_bits()).unwrap();
        panic!("{name} R={r} row={row}: element {i} got {} ({:08x}) want {} ({:08x})", got[i], got[i].to_bits(), want[i], want[i].to_bits());
    }
}

#[laiath_test(
    wl="ALL", suite="Nightly", tier="T1", status="ignored", needs_gpu="inference",
    model="model-agnostic", feature="M3-batching", exe="none", api="none",
    judgment="deterministic-assert",
)]
#[test]
#[ignore]
fn q5k_rows320_bitident() {
    let _g = SERIAL.lock().unwrap_or_else(|e| e.into_inner());
    let f = fixture();
    // Reference: the m = 1 call on every row.
    for t in 0..RMAX {
        let rc = call(mats1(&f, unsafe { f.refo.as_mut_ptr().add(t * NR) }), unsafe { f.x.as_ptr().add(t * NC) }, 1);
        assert_eq!(rc, 0, "m=1 ref row {t}");
    }
    f.gpu.sync();
    let refv = rd(&f.refo, RMAX * NR);
    assert_ne!(bits(&refv[..NR]), bits(&refv[NR..2 * NR]), "rows must differ (non-vacuous)");
    assert!(refv.iter().all(|v| v.is_finite()), "reference has non-finite values");

    for &r in RS.iter() {
        // One matrix (the engine's eh_proj call).
        nan_fill(&f.out[0], RMAX * NR);
        counted("q5k_mrow eh_proj", r, || call(mats1(&f, f.out[0].as_mut_ptr()), f.x.as_ptr(), r));
        let got = rd(&f.out[0], RMAX * NR);
        for t in 0..r {
            cmp("q5k_mrow eh_proj", r, t, &got[t * NR..(t + 1) * NR], &refv[t * NR..(t + 1) * NR]);
        }
        assert!(got[r * NR..].iter().all(|v| v.is_nan()), "q5k_mrow R={r}: wrote past row R");
        // Three matrices in one launch (group mapping of the tiled path).
        if r > 80 {
            for i in 0..3 {
                nan_fill(&f.out[i], RMAX * if i == 0 { NR } else { WIN[i - 1].1 });
            }
            counted("q5k_mrow 3 mats", r, || call(mats3(&f), f.x.as_ptr(), r));
            let got0 = rd(&f.out[0], RMAX * NR);
            for t in 0..r {
                cmp("q5k_mrow 3mats mat0", r, t, &got0[t * NR..(t + 1) * NR], &refv[t * NR..(t + 1) * NR]);
            }
            assert!(got0[r * NR..].iter().all(|v| v.is_nan()), "3 mats mat0 R={r}: wrote past row R");
            for (k, &(row0, n)) in WIN.iter().enumerate() {
                let g = rd(&f.out[k + 1], RMAX * n);
                for t in 0..r {
                    let w = &refv[t * NR + row0..t * NR + row0 + n];
                    cmp(&format!("q5k_mrow 3mats mat{}", k + 1), r, t, &g[t * n..(t + 1) * n], w);
                }
                assert!(g[r * n..].iter().all(|v| v.is_nan()), "3 mats mat{} R={r}: wrote past row R", k + 1);
            }
        }
        println!("Q5K-ROWS320 R={r} ok (1 submit)");
    }
    // Bad arguments: refused without a submission.
    let c0 = submit_count();
    assert_eq!(call(mats1(&f, f.out[0].as_mut_ptr()), f.x.as_ptr(), 0), -4);
    assert_eq!(call(mats1(&f, f.out[0].as_mut_ptr()), f.x.as_ptr(), RMAX + 1), -4);
    assert_eq!(submit_count(), c0, "a refused call made a submission");
    println!("*** PASS q5k_rows320_bitident (R in {RS:?}, real eh_proj Q5_K) ***");
}

#[laiath_test(
    wl="ALL", suite="Nightly", tier="T1", status="ignored", needs_gpu="inference",
    model="model-agnostic", feature="M3-batching", exe="none", api="none",
    judgment="deterministic-assert",
)]
#[test]
#[ignore]
fn r2r_qwen4moe_q5k_rows320() {
    use r2r_util::assert_r2r_bitexact;
    let _g = SERIAL.lock().unwrap_or_else(|e| e.into_inner());
    let f = fixture();
    for r in [320usize, 81] {
        // Output buffers are allocated once (fixture) and never cleared between the runs.
        assert_r2r_bitexact(2, || {
            assert_eq!(call(mats3(&f), f.x.as_ptr(), r), 0);
            let mut v = bytes_f32(&rd(&f.out[0], r * NR));
            v.extend(bytes_f32(&rd(&f.out[1], r * WIN[0].1)));
            v.extend(bytes_f32(&rd(&f.out[2], r * WIN[1].1)));
            v
        });
        println!("R2R-Q5K-ROWS320 R={r} ok");
    }
    println!("*** PASS r2r_qwen4moe_q5k_rows320 ***");
}

#[laiath_test(
    wl="ALL", suite="Nightly", tier="T2", status="ignored", needs_gpu="inference",
    model="model-agnostic", feature="M3-batching", exe="none", api="none",
    judgment="structural",
)]
#[test]
#[ignore]
fn q5k_rows320_timing() {
    let _g = SERIAL.lock().unwrap_or_else(|e| e.into_inner());
    let f = fixture();
    let o = f.out[0].as_mut_ptr();
    let time = |label: &str, mut run: Box<dyn FnMut()>| {
        for _ in 0..5 {
            run();
        }
        f.gpu.sync();
        let n = 40;
        let t = Instant::now();
        for _ in 0..n {
            run();
        }
        f.gpu.sync();
        let us = t.elapsed().as_secs_f64() * 1e6 / n as f64;
        println!("Q5K-ROWS320-TIME {label}: {us:8.1} us  (weight {:.1} MB -> {:.0} GB/s if read once)",
            (NR * BPR * 176) as f64 / 1e6, (NR * BPR * 176) as f64 / us / 1e3);
    };
    for r in [3usize, 80, 81, 160, 320] {
        let ms = mats1(&f, o);
        let x = f.x.as_ptr();
        time(&format!("R={r} one launch"), Box::new(move || assert_eq!(call(ms, x, r), 0)));
    }
    let x = f.x.as_ptr();
    let tiles: Vec<[Q5kMrowMat; 3]> = (0..4).map(|k| mats1(&f, unsafe { o.add(k * 80 * NR) })).collect();
    time("R=320 as 4 x 80 launches (old engine loop)", Box::new(move || {
        for (k, ms) in tiles.iter().enumerate() {
            assert_eq!(call(*ms, unsafe { x.add(k * 80 * NC) }, 80), 0);
        }
    }));
    println!("*** DONE q5k_rows320_timing (informational) ***");
}
