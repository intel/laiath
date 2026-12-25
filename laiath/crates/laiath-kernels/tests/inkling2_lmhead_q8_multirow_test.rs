// Copyright (C) 2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0

//! Inkling-2 lm_head multi-row routing (S3 perf round 1, G0): the lm_head moves from m calls of the
//! AoS Q8_0 kernel `laiath_esimd_dequant_matvec_q8_0` to one call of the bf16-in SoA kernel
//! `laiath_esimd_dequant_matvec_q8_0_soa_bf16in_m` at the lm_head shape (200058 x 2304); the bit-exact
//! AoS-parity batched kernel is measured as the alternative.
//!
//! 1. `inkling2_lmhead_q8_m_bitwise_and_row_invariant`: AoS-parity batched kernel, every row == AoS bitwise.
//! 2. `inkling2_lmhead_q8_bf16in_row_invariant_and_close`: the shipped bf16-in route is row invariant
//!    (bitwise, m = 2..8 vs m=1) and close to the f32 AoS call over the full vocabulary.
//! 3. `bench_inkling2_lmhead_q8_m`: device time of each candidate.
//!
//! Run: cargo test --release -p laiath-kernels --features sycl --test inkling2_lmhead_q8_multirow_test \
//!        -- --nocapture --test-threads=1

#![cfg(feature = "sycl")]

use laiath_kernels::dequant::{
    laiath_esimd_dequant_matvec_q8_0, laiath_esimd_dequant_matvec_q8_0_soa_aosparity_esimd_m,
    laiath_esimd_dequant_matvec_q8_0_soa_aosparity_esimd_m_sweep, laiath_esimd_dequant_matvec_q8_0_soa_bf16in_m,
};
use laiath_kernels::gpu::{DeviceBuffer, GpuDevice};
use std::time::Instant;

/// Padded lm_head rows of Inkling-2-mini (`forward::lm_head_rows`) and the hidden size.
const NROWS: usize = 200058;
const NCOLS: usize = 2304;
const QK: usize = 32;

fn lcg(seed: &mut u64) -> u64 {
    *seed = seed.wrapping_mul(2862933555777941757).wrapping_add(3037000493);
    *seed
}

/// One random Q8_0 tensor in both layouts: AoS blocks (fp16 d + 32 x i8) and the SoA split of the same bytes.
fn make_weight(seed: u64) -> (Vec<u8>, Vec<u8>, Vec<u8>) {
    let nblk = NROWS * NCOLS / QK;
    let mut s = seed;
    let mut aos = Vec::with_capacity(nblk * 34);
    let mut sc = Vec::with_capacity(nblk * 2);
    let mut vals = Vec::with_capacity(nblk * QK);
    for _ in 0..nblk {
        let d = 0.002_f32 + (lcg(&mut s) as u32 as f32) / (u32::MAX as f32) * 0.01;
        let db = half::f16::from_f32(d).to_bits().to_le_bytes();
        aos.extend_from_slice(&db);
        sc.extend_from_slice(&db);
        let r = lcg(&mut s);
        let mut x = r;
        for j in 0..QK {
            if j % 8 == 0 {
                x = lcg(&mut s) ^ r;
            }
            let v = ((x >> ((j % 8) * 8)) & 0xff) as u8;
            aos.push(v);
            vals.push(v);
        }
    }
    (aos, sc, vals)
}

fn make_rows(m: usize, seed: u64) -> Vec<f32> {
    let mut s = seed;
    (0..m * NCOLS).map(|_| ((lcg(&mut s) >> 40) as f32 / (1u64 << 24) as f32 - 0.5) * 4.0).collect()
}

struct Dev {
    gpu: GpuDevice,
    aos: DeviceBuffer<u8>,
    sc: DeviceBuffer<u8>,
    vals: DeviceBuffer<u8>,
}

fn setup() -> Dev {
    let gpu = GpuDevice::init().expect("GPU init");
    eprintln!("[lmhead_q8_m] device: {}", gpu.device_name());
    let (a, s, v) = make_weight(0x1A2B_3C4D);
    let aos = gpu.alloc::<u8>(a.len()).unwrap();
    aos.copy_from_host(&a).unwrap();
    let sc = gpu.alloc::<u8>(s.len()).unwrap();
    sc.copy_from_host(&s).unwrap();
    let vals = gpu.alloc::<u8>(v.len()).unwrap();
    vals.copy_from_host(&v).unwrap();
    Dev { gpu, aos, sc, vals }
}

/// AoS 1-row reference for every row of `rows` ([m, NCOLS]): the current lm_head call, once per row.
fn aos_rows(d: &Dev, rows: &[f32]) -> Vec<f32> {
    let m = rows.len() / NCOLS;
    let din = d.gpu.alloc::<f32>(rows.len()).unwrap();
    din.copy_from_host(rows).unwrap();
    let dout = d.gpu.alloc::<f32>(m * NROWS).unwrap();
    for r in 0..m {
        let rc = unsafe {
            laiath_esimd_dequant_matvec_q8_0(
                d.aos.as_ptr(), din.as_ptr().add(r * NCOLS), dout.as_mut_ptr().add(r * NROWS), NROWS as i32, NCOLS as i32,
            )
        };
        assert_eq!(rc, 0, "aos rc");
    }
    d.gpu.sync();
    let mut out = vec![0f32; m * NROWS];
    dout.copy_to_host(&mut out).unwrap();
    out
}

/// Batched call: `tm = 0` is the shipped entry, otherwise the TM sweep entry.
fn soa_m(d: &Dev, rows: &[f32], tm: i32) -> Vec<f32> {
    let m = rows.len() / NCOLS;
    let din = d.gpu.alloc::<f32>(rows.len()).unwrap();
    din.copy_from_host(rows).unwrap();
    let dout = d.gpu.alloc::<f32>(m * NROWS).unwrap();
    let rc = unsafe {
        if tm == 0 {
            laiath_esimd_dequant_matvec_q8_0_soa_aosparity_esimd_m(
                d.sc.as_ptr(), d.vals.as_ptr(), din.as_ptr(), dout.as_mut_ptr(), NROWS as i32, NCOLS as i32, m as i32,
            )
        } else {
            laiath_esimd_dequant_matvec_q8_0_soa_aosparity_esimd_m_sweep(
                d.sc.as_ptr(), d.vals.as_ptr(), din.as_ptr(), dout.as_mut_ptr(), NROWS as i32, NCOLS as i32, m as i32, tm,
            )
        }
    };
    assert_eq!(rc, 0, "soa_m rc (m={m} tm={tm})");
    d.gpu.sync();
    let mut out = vec![0f32; m * NROWS];
    dout.copy_to_host(&mut out).unwrap();
    out
}

fn assert_bits(tag: &str, got: &[f32], want: &[f32]) {
    assert_eq!(got.len(), want.len(), "{tag}: length");
    let mut mism = 0usize;
    let mut first = None;
    for (i, (a, b)) in got.iter().zip(want).enumerate() {
        assert!(a.is_finite(), "{tag}: idx {i} not finite");
        if a.to_bits() != b.to_bits() {
            mism += 1;
            first.get_or_insert((i, *a, *b));
        }
    }
    assert_eq!(mism, 0, "{tag}: {mism} bit mismatches, first {first:?}");
}

#[laiath_test_macros::laiath_test(
    wl = "ALL",
    suite = "Nightly",
    tier = "T2",
    status = "active",
    needs_gpu = "inference",
    model = "model-agnostic",
    feature = "M5-spec-decode",
    exe = "none",
    api = "none",
    judgment = "deterministic-assert"
)]
#[test]
fn inkling2_lmhead_q8_m_bitwise_and_row_invariant() {
    let d = setup();
    // Batched rows == AoS 1-row call per row, m = 1..8, shipped entry and every TM tile.
    for m in 1..=8usize {
        let rows = make_rows(m, 0x5EED ^ m as u64);
        let want = aos_rows(&d, &rows);
        assert_bits(&format!("m={m} default"), &soa_m(&d, &rows, 0), &want);
        for tm in [1, 2, 4, 8] {
            assert_bits(&format!("m={m} tm={tm}"), &soa_m(&d, &rows, tm), &want);
        }
        println!("  [bitwise] m={m}: default + TM{{1,2,4,8}} == AoS 1-row x {m}");
    }
    // Row invariance: one row at every position of m = 2..8 with distinct neighbours == the m=1 call.
    let target = make_rows(1, 0xA11CE);
    let solo = soa_m(&d, &target, 0);
    assert_bits("m=1 soa vs aos", &solo, &aos_rows(&d, &target));
    for m in 2..=8usize {
        for pos in 0..m {
            let mut rows = make_rows(m, 0xBEEF ^ ((m * 16 + pos) as u64));
            rows[pos * NCOLS..(pos + 1) * NCOLS].copy_from_slice(&target);
            let out = soa_m(&d, &rows, 0);
            assert_bits(&format!("row-inv m={m} pos={pos}"), &out[pos * NROWS..(pos + 1) * NROWS], &solo);
        }
        println!("  [row-invariance] m={m}: every position == m=1");
    }
}

/// bf16-in route (the shipped lm_head path): f32 rows -> `laiath_f32_to_bf16` on device -> one
/// `laiath_esimd_dequant_matvec_q8_0_soa_bf16in_m` call. One row is sent as m=2 (the row twice), as the
/// engine does: the FFI's m=1 arm is a different kernel (seq=1) whose rounding differs from the m>=2 body.
/// Returns `[m][NROWS]`.
fn bf16in_m(d: &Dev, rows: &[f32]) -> Vec<f32> {
    if rows.len() == NCOLS {
        let two: Vec<f32> = rows.iter().chain(rows.iter()).copied().collect();
        let mut out = bf16in_m(d, &two);
        out.truncate(NROWS);
        return out;
    }
    let m = rows.len() / NCOLS;
    let din = d.gpu.alloc::<f32>(rows.len()).unwrap();
    din.copy_from_host(rows).unwrap();
    let dbf = d.gpu.alloc::<u16>(rows.len()).unwrap();
    let dout = d.gpu.alloc::<f32>(m * NROWS).unwrap();
    let rc = unsafe {
        assert_eq!(laiath_kernels::elementwise::laiath_f32_to_bf16(din.as_ptr(), dbf.as_mut_ptr(), rows.len() as i32), 0);
        laiath_esimd_dequant_matvec_q8_0_soa_bf16in_m(d.sc.as_ptr(), d.vals.as_ptr(), dbf.as_ptr(), dout.as_mut_ptr(), NROWS as i32, NCOLS as i32, m as i32)
    };
    assert_eq!(rc, 0, "bf16in_m rc (m={m})");
    d.gpu.sync();
    let mut out = vec![0f32; m * NROWS];
    dout.copy_to_host(&mut out).unwrap();
    out
}

fn argmax(v: &[f32]) -> usize {
    let mut b = 0;
    for (i, x) in v.iter().enumerate() {
        if *x > v[b] {
            b = i;
        }
    }
    b
}

#[laiath_test_macros::laiath_test(
    wl = "ALL",
    suite = "Nightly",
    tier = "T2",
    status = "active",
    needs_gpu = "inference",
    model = "model-agnostic",
    feature = "M5-spec-decode",
    exe = "none",
    api = "none",
    judgment = "deterministic-assert"
)]
#[test]
fn inkling2_lmhead_q8_bf16in_row_invariant_and_close() {
    let d = setup();
    // Row invariance (bitwise): a row at every position of m = 2..8 (distinct neighbours) == the m=1 call.
    let target = make_rows(1, 0xA11CE);
    let solo = bf16in_m(&d, &target);
    for m in 2..=8usize {
        for pos in 0..m {
            let mut rows = make_rows(m, 0xBEEF ^ ((m * 16 + pos) as u64));
            rows[pos * NCOLS..(pos + 1) * NCOLS].copy_from_slice(&target);
            let out = bf16in_m(&d, &rows);
            assert_bits(&format!("bf16in row-inv m={m} pos={pos}"), &out[pos * NROWS..(pos + 1) * NROWS], &solo);
        }
        println!("  [bf16in row-invariance] m={m}: every position == m=1");
    }
    // Closeness to the f32 AoS call over the full vocabulary (bf16 input rounding only): abs-OR-rel 0.05
    // with a 3% quota (model-forward-contract default tolerance) and the argmax unless a near-tie.
    for m in [1usize, 4, 8] {
        let rows = make_rows(m, 0xD00D ^ m as u64);
        let want = aos_rows(&d, &rows);
        let got = bf16in_m(&d, &rows);
        for r in 0..m {
            let (g, w) = (&got[r * NROWS..(r + 1) * NROWS], &want[r * NROWS..(r + 1) * NROWS]);
            let mut bad = 0usize;
            let mut max_abs = 0f32;
            for (a, b) in g.iter().zip(w) {
                assert!(a.is_finite(), "bf16in not finite");
                let e = (a - b).abs();
                max_abs = max_abs.max(e);
                if e > 0.05 && e > 0.05 * b.abs() {
                    bad += 1;
                }
            }
            let (ag, aw) = (argmax(g), argmax(w));
            let margin = w[aw] - w[ag];
            println!("  [bf16in close] m={m} r={r}: max_abs={max_abs:.5} over_tol={bad} argmax {ag} vs {aw} margin {margin:.5}");
            assert!(bad * 100 <= NROWS * 3, "m={m} r={r}: {bad} logits over tolerance");
            assert!(ag == aw || margin <= 2.0 * max_abs, "m={m} r={r}: argmax {ag} vs {aw} margin {margin} (max_abs {max_abs})");
        }
    }
}

#[laiath_test_macros::laiath_test(
    wl = "ALL",
    suite = "Nightly",
    tier = "T2",
    status = "active",
    needs_gpu = "inference",
    model = "model-agnostic",
    feature = "M5-spec-decode",
    exe = "none",
    api = "none",
    judgment = "deterministic-assert"
)]
#[test]
fn bench_inkling2_lmhead_q8_m() {
    let d = setup();
    const M: usize = 8;
    const WARMUP: usize = 5;
    const ITERS: usize = 30;
    let rows = make_rows(M, 0xC0FFEE);
    let din = d.gpu.alloc::<f32>(rows.len()).unwrap();
    din.copy_from_host(&rows).unwrap();
    let bf: Vec<u16> = rows.iter().map(|x| half::bf16::from_f32(*x).to_bits()).collect();
    let dbf = d.gpu.alloc::<u16>(bf.len()).unwrap();
    dbf.copy_from_host(&bf).unwrap();
    let dout = d.gpu.alloc::<f32>(M * NROWS).unwrap();
    let weight_mb = (NROWS * NCOLS / QK * 34) as f64 / 1e6;

    let bench = |f: &dyn Fn()| -> f64 {
        for _ in 0..WARMUP {
            f();
        }
        d.gpu.sync();
        let mut us = Vec::with_capacity(ITERS);
        for _ in 0..ITERS {
            let t0 = Instant::now();
            f();
            d.gpu.sync();
            us.push(t0.elapsed().as_secs_f64() * 1e6);
        }
        us.sort_by(|a, b| a.partial_cmp(b).unwrap());
        us[ITERS / 2]
    };
    let aos1 = |r: usize| unsafe {
        assert_eq!(
            laiath_esimd_dequant_matvec_q8_0(
                d.aos.as_ptr(), din.as_ptr().add(r * NCOLS), dout.as_mut_ptr().add(r * NROWS), NROWS as i32, NCOLS as i32,
            ),
            0
        );
    };
    let t_aos1 = bench(&|| aos1(0));
    let t_aos8 = bench(&|| (0..M).for_each(aos1));
    let soa = |m: usize, tm: i32| unsafe {
        let rc = if tm == 0 {
            laiath_esimd_dequant_matvec_q8_0_soa_aosparity_esimd_m(
                d.sc.as_ptr(), d.vals.as_ptr(), din.as_ptr(), dout.as_mut_ptr(), NROWS as i32, NCOLS as i32, m as i32,
            )
        } else {
            laiath_esimd_dequant_matvec_q8_0_soa_aosparity_esimd_m_sweep(
                d.sc.as_ptr(), d.vals.as_ptr(), din.as_ptr(), dout.as_mut_ptr(), NROWS as i32, NCOLS as i32, m as i32, tm,
            )
        };
        assert_eq!(rc, 0);
    };
    let t_soa1 = bench(&|| soa(1, 0));
    println!();
    println!("=== Inkling-2 lm_head Q8_0 {NROWS} x {NCOLS} ({weight_mb:.1} MB) ===");
    println!("  LMHEAD-BENCH aos_m1        {t_aos1:9.1} us  ({:.1} GB/s)", weight_mb / 1e3 / (t_aos1 / 1e6));
    println!("  LMHEAD-BENCH soa_aospar_m1 {t_soa1:9.1} us  ({:.1} GB/s)", weight_mb / 1e3 / (t_soa1 / 1e6));
    println!("  LMHEAD-BENCH aos_m1_x8     {t_aos8:9.1} us");
    for m in [2usize, 4, 8] {
        let t = bench(&|| soa(m, 0));
        println!("  LMHEAD-BENCH soa_aospar_m{m} default(TM4) {t:9.1} us");
    }
    for tm in [1, 2, 4, 8] {
        let t = bench(&|| soa(M, tm));
        println!("  LMHEAD-BENCH soa_aospar_m8 TM={tm} {t:9.1} us  speedup vs aos x8 {:.2}x", t_aos8 / t);
    }
    let t_bf = bench(&|| unsafe {
        assert_eq!(
            laiath_esimd_dequant_matvec_q8_0_soa_bf16in_m(
                d.sc.as_ptr(), d.vals.as_ptr(), dbf.as_ptr(), dout.as_mut_ptr(), NROWS as i32, NCOLS as i32, M as i32,
            ),
            0
        );
    });
    println!("  LMHEAD-BENCH soa_bf16in_m8 {t_bf:9.1} us  speedup vs aos x8 {:.2}x", t_aos8 / t_bf);
    let t_bf1 = bench(&|| unsafe {
        assert_eq!(
            laiath_esimd_dequant_matvec_q8_0_soa_bf16in_m(
                d.sc.as_ptr(), d.vals.as_ptr(), dbf.as_ptr(), dout.as_mut_ptr(), NROWS as i32, NCOLS as i32, 1,
            ),
            0
        );
    });
    println!("  LMHEAD-BENCH soa_bf16in_m1 {t_bf1:9.1} us");
    for m in [2usize, 4] {
        let t = bench(&|| unsafe {
            assert_eq!(
                laiath_esimd_dequant_matvec_q8_0_soa_bf16in_m(
                    d.sc.as_ptr(), d.vals.as_ptr(), dbf.as_ptr(), dout.as_mut_ptr(), NROWS as i32, NCOLS as i32, m as i32,
                ),
                0
            );
        });
        println!("  LMHEAD-BENCH soa_bf16in_m{m} {t:9.1} us");
    }
}

#[cfg(test)]
mod __laiath_dump {
    laiath_test_meta::dump_meta_test!();
}
