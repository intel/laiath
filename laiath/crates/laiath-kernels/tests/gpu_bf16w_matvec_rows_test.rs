// Copyright (C) 2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0

//! qwen4moe MTP batch, KB7: `laiath_bf16w_matvec_f32io_m` raised from m <= 8 to `1..=BF16W_MATVEC_ROWS_MAX` (80)
//! rows in ONE launch (task 12-10-qwen4-mtp-batch-ptl, kernel-debug-handoff.json: the batched verify's PLE key /
//! value projections at R > 8 rows).
//!
//! `bf16w_matvec_rows_bitident`: on the real PLE weights of `LAIATH_Q4M_GGUF` (`blk.<l>.ple_key.weight` BF16
//! 8192 x 2048: K split G = 1; `blk.<l>.ple_value.weight` BF16 2048 x 2048: G = 4, SLM reduction), for every R in
//! {1, 2, 5, 8, 9, 12, 24, 40, 80}: ONE call over R rows raises `laiath_kernels::submit_count()` by exactly 1
//! (DA-13: no loop over rows / row tiles around a submit), and row r of the output equals bitwise
//!  - the m = 1 call on row r, and
//!  - the pre-KB7 m <= 8 calls (rows in tiles of 8, last tile m = R mod 8) on row r;
//! output row R (sentinel) is never written. m = 0 / 81 are refused (-4) without a submission.
//!
//! `r2r_bf16w_matvec_rows`: both weights at R = 80 and R = 12, two runs each on output buffers that are never
//! cleared between runs; outputs bitwise equal (`tests/r2r_util.rs`).
//!
//! Needs a GPU and the GGUF (fails otherwise, never self-skips). Run:
//!   LAIATH_Q4M_GGUF=<shard 1> cargo test --release -p laiath-kernels --features sycl \
//!     --test gpu_bf16w_matvec_rows_test -- --include-ignored <name> --exact --nocapture

#![cfg(feature = "sycl")]

#[path = "r2r_util.rs"]
mod r2r_util;

use std::io::{Read, Seek, SeekFrom};
use std::sync::Mutex;

use laiath_kernels::bf16w::{laiath_bf16w_matvec_f32io_m, BF16W_MATVEC_ROWS_MAX};
use laiath_kernels::gpu::{DeviceBuffer, GpuDevice};
use laiath_kernels::submit_count;
use laiath_model::gguf::GgufFile;
use laiath_test_macros::laiath_test;

const RS: [usize; 9] = [1, 2, 5, 8, 9, 12, 24, 40, 80];
const RMAX: usize = 80;
const DT_BF16: u32 = 30;
const OLD_MAX: usize = 8;

/// The two tests share the process-wide submit counter: run them one at a time.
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
    b.copy_to_host(&mut h[..n]).unwrap();
    h
}
fn bits(v: &[f32]) -> Vec<u32> {
    v.iter().map(|x| x.to_bits()).collect()
}
fn bytes_f32(v: &[f32]) -> Vec<u8> {
    v.iter().flat_map(|x| x.to_le_bytes()).collect()
}

/// Activation rows: row t scaled differently, some exact zeros and large values (PLE embedding-like range).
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

struct Mat {
    name: &'static str,
    nrows: usize,
    ncols: usize,
    w: DeviceBuffer<u16>,
    x: DeviceBuffer<f32>,
    /// Output of the call under test, `(RMAX + 1) * nrows` (row RMAX = guard).
    y: DeviceBuffer<f32>,
    /// Scratch for the reference calls.
    yr: DeviceBuffer<f32>,
}

fn load_mats(gpu: &GpuDevice) -> Vec<Mat> {
    let path = std::env::var("LAIATH_Q4M_GGUF").expect("LAIATH_Q4M_GGUF must name the first GGUF shard");
    let gguf = GgufFile::open(&path).expect("open gguf");
    let l = (0..64)
        .find(|l| gguf.tensor_info(&format!("blk.{l}.ple_key.weight")).is_some())
        .expect("no PLE layer in the GGUF");
    println!("BF16W-ROWS ple layer={l} ({path})");
    let mut out = Vec::new();
    for (name, seed) in [("ple_key", 71u64), ("ple_value", 72u64)] {
        let t = gguf.tensor_info(&format!("blk.{l}.{name}.weight")).expect("ple tensor");
        assert_eq!(t.dtype, DT_BF16, "{name} dtype");
        let (ncols, nrows) = (t.dims[0] as usize, t.dims[1] as usize);
        let (p, off) = gguf.tensor_location(t);
        let mut f = std::fs::File::open(p).expect("open shard");
        f.seek(SeekFrom::Start(off)).unwrap();
        let mut b = vec![0u8; nrows * ncols * 2];
        f.read_exact(&mut b).unwrap();
        let w: Vec<u16> = b.chunks_exact(2).map(|c| u16::from_le_bytes([c[0], c[1]])).collect();
        println!("BF16W-ROWS {name}: nrows={nrows} ncols={ncols}");
        out.push(Mat {
            name,
            nrows,
            ncols,
            w: up(gpu, &w),
            x: up(gpu, &x_rows(RMAX, ncols, seed)),
            y: gpu.alloc::<f32>((RMAX + 1) * nrows).unwrap(),
            yr: gpu.alloc::<f32>(OLD_MAX * nrows).unwrap(),
        });
    }
    out
}

/// One matvec call on rows [r0, r0 + m) of `mt.x` into `y`.
fn call(mt: &Mat, r0: usize, m: usize, y: &DeviceBuffer<f32>) -> i32 {
    unsafe {
        laiath_bf16w_matvec_f32io_m(
            mt.w.as_ptr(),
            mt.x.as_ptr().add(r0 * mt.ncols),
            y.as_mut_ptr(),
            m as i32,
            mt.nrows as i32,
            mt.ncols as i32,
        )
    }
}

#[laiath_test(
    wl="ALL", suite="Nightly", tier="T1", status="ignored", needs_gpu="inference",
    model="model-agnostic", feature="M3-batching", exe="none", api="none",
    judgment="deterministic-assert",
)]
#[test]
#[ignore]
fn bf16w_matvec_rows_bitident() {
    let _g = SERIAL.lock().unwrap_or_else(|e| e.into_inner());
    assert_eq!(BF16W_MATVEC_ROWS_MAX, RMAX);
    let gpu = GpuDevice::init().expect("GPU init");
    println!("Device: {}", gpu.device_name());
    let mats = load_mats(&gpu);
    let sentinel = f32::from_bits(0x7F80_00A5);
    for mt in &mats {
        let n = mt.nrows;
        // References: the m = 1 call per row, and the pre-KB7 m <= 8 tiles (tiles start at 0, 8, 16, ...).
        let mut ref1 = vec![0f32; RMAX * n];
        for r in 0..RMAX {
            assert_eq!(call(mt, r, 1, &mt.yr), 0, "{} m=1 row {r}", mt.name);
            ref1[r * n..(r + 1) * n].copy_from_slice(&rd(&mt.yr, n));
        }
        for &rr in &RS {
            let mut ref8 = vec![0f32; rr * n];
            for t0 in (0..rr).step_by(OLD_MAX) {
                let mm = OLD_MAX.min(rr - t0);
                assert_eq!(call(mt, t0, mm, &mt.yr), 0, "{} m<=8 tile {t0}+{mm}", mt.name);
                ref8[t0 * n..(t0 + mm) * n].copy_from_slice(&rd(&mt.yr, mm * n));
            }
            mt.y.copy_from_host(&vec![sentinel; (RMAX + 1) * n]).unwrap();
            let c0 = submit_count();
            let rc = call(mt, 0, rr, &mt.y);
            let c1 = submit_count();
            assert_eq!(rc, 0, "{} R={rr}: rc", mt.name);
            assert_eq!(c1 - c0, 1, "{} R={rr}: submit_count delta", mt.name);
            let got = rd(&mt.y, (RMAX + 1) * n);
            for r in 0..rr {
                let g = &got[r * n..(r + 1) * n];
                for (label, want) in [("m=1", &ref1[r * n..(r + 1) * n]), ("m<=8", &ref8[r * n..(r + 1) * n])] {
                    if bits(g) != bits(want) {
                        let i = g.iter().zip(want).position(|(a, b)| a.to_bits() != b.to_bits()).unwrap();
                        panic!("{} R={rr} row={r} vs {label}: element {i} got {} want {}", mt.name, g[i], want[i]);
                    }
                }
                assert!(g.iter().all(|v| v.is_finite()), "{} R={rr} row={r}: non-finite output", mt.name);
            }
            assert!(
                got[rr * n..].iter().all(|v| v.to_bits() == sentinel.to_bits()),
                "{} R={rr}: wrote past row R",
                mt.name
            );
            println!("BF16W-ROWS {} R={rr} ok (1 submit, rows == m=1 == m<=8)", mt.name);
        }
        // Bad arguments are refused without a submission.
        let c0 = submit_count();
        assert_eq!(call(mt, 0, 0, &mt.y), -4, "{} m=0", mt.name);
        assert_eq!(call(mt, 0, RMAX + 1, &mt.y), -4, "{} m=81", mt.name);
        assert_eq!(submit_count(), c0, "a refused call made a submission");
    }
    println!("*** PASS bf16w_matvec_rows_bitident (R in {RS:?}) ***");
}

#[laiath_test(
    wl="ALL", suite="Nightly", tier="T1", status="ignored", needs_gpu="inference",
    model="model-agnostic", feature="M3-batching", exe="none", api="none",
    judgment="deterministic-assert",
)]
#[test]
#[ignore]
fn r2r_bf16w_matvec_rows() {
    use r2r_util::assert_r2r_bitexact;
    let _g = SERIAL.lock().unwrap_or_else(|e| e.into_inner());
    let gpu = GpuDevice::init().expect("GPU init");
    let mats = load_mats(&gpu);
    for mt in &mats {
        for r in [80usize, 12] {
            // Output buffer allocated once (load_mats) and never cleared between the runs.
            assert_r2r_bitexact(2, || {
                assert_eq!(call(mt, 0, r, &mt.y), 0);
                bytes_f32(&rd(&mt.y, r * mt.nrows))
            });
            println!("R2R-BF16W-ROWS {} R={r} ok", mt.name);
        }
    }
    println!("*** PASS r2r_bf16w_matvec_rows ***");
}
