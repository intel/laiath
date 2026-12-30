// Copyright (C) 2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0

//! Step-1 probe (scratch): at the Qwen4-35B-A3B Q8_0 dense shapes, is the m-row Q8_0 AOS-parity kernel
//! (`..._q8_0_soa_aosparity_esimd_m`) byte-identical to the per-row loop `quant_matvec_batched_soa_kq` runs at
//! m <= 64 (`..._q8_0_soa_aosparity_esimd`, one launch per row), and how much faster is it.
//! Bit identity is checked at every m in 2..=64 (every TM); timing at m = 2, 4, 27, 46, 64.
//! Run: cargo test --release -p laiath-kernels --features sycl --test qwen4_q8_mgrid_bench -- --nocapture --test-threads=1

#![cfg(feature = "sycl")]

use laiath_kernels::dequant::{
    laiath_esimd_dequant_matvec_q8_0_soa_aosparity_esimd, laiath_esimd_dequant_matvec_q8_0_soa_aosparity_esimd_m,
    laiath_esimd_dequant_matvec_q8_0_soa_aosparity_esimd_m_sweep,
};
use laiath_kernels::gpu::{DeviceBuffer, GpuDevice};
use std::time::Instant;

fn lcg(s: &mut u64) -> u64 {
    *s = s.wrapping_mul(2862933555777941757).wrapping_add(3037000493);
    *s
}

fn make(nrows: usize, ncols: usize, seed: u64) -> (Vec<u8>, Vec<u8>) {
    let bpr = ncols / 32;
    let mut s = seed;
    let mut sc = Vec::with_capacity(nrows * bpr * 2);
    for _ in 0..nrows * bpr {
        let d = 0.005f32 + (lcg(&mut s) as u32 as f32) / (u32::MAX as f32) * 0.01;
        sc.extend_from_slice(&half::f16::from_f32(d).to_bits().to_le_bytes());
    }
    let va = (0..nrows * ncols).map(|_| (((lcg(&mut s) >> 24) & 0xff) as i32 - 128) as u8).collect();
    (sc, va)
}

#[laiath_test_macros::laiath_test(
    wl = "ALL",
    suite = "Nightly",
    tier = "T2",
    status = "active",
    needs_gpu = "inference",
    model = "model-agnostic",
    feature = "M3-batching",
    exe = "none",
    api = "none",
    judgment = "deterministic-assert"
)]
#[test]
fn qwen4_q8_mgrid_probe() {
    let gpu = GpuDevice::init().unwrap();
    eprintln!("[q4q8] device: {}", gpu.device_name());
    // (site, nrows, ncols) as quant_matvec_batched_soa_kq is called (nrows = output width).
    // Shapes measured at the dense dispatch in a Q4_K_M-RADIX-DFLASH2-QWEN4 run (LAIATH_QWEN4_SMALLM_SHAPE_STATS)
    // come first; the rest are the earlier list. `LAIATH_Q4Q8_SHAPES=real` keeps only the measured ones.
    let all: &[(&str, usize, usize, bool)] = &[
        ("fa.attn_q", 8192, 2048, true),
        ("gdn.ssm_out|fa.attn_output", 2048, 4096, true),
        ("gdn.ssm_beta_alpha", 32, 2048, true),
        ("4096x2048", 4096, 2048, true),
        ("fa.attn_k|v|shexp.gate|up", 512, 2048, true),
        ("shexp.down", 2048, 512, true),
        ("gdn.attn_qkv_gate", 12288, 2048, false),
        ("gdn.ssm_beta_alpha.64", 64, 2048, false),
        ("hc.up", 8192, 256, false),
        ("hc.down_inject", 260, 8192, false),
    ];
    let real_only = std::env::var("LAIATH_Q4Q8_SHAPES").ok().as_deref() == Some("real");
    let shapes: Vec<(&str, usize, usize)> =
        all.iter().filter(|s| s.3 || !real_only).map(|s| (s.0, s.1, s.2)).collect();
    let timed_m = [2usize, 4, 27, 46, 64];
    for &(site, nr, nc) in &shapes {
        let wbytes = nr * nc + nr * nc / 32 * 2;
        let nbuf = ((96usize << 20) / wbytes).clamp(2, 48);
        let bufs: Vec<(DeviceBuffer<u8>, DeviceBuffer<u8>)> = (0..nbuf)
            .map(|i| {
                let (s, v) = make(nr, nc, 0x5150 + i as u64 * 31 + nr as u64);
                let ds = gpu.alloc::<u8>(s.len()).unwrap();
                ds.copy_from_host(&s).unwrap();
                let dv = gpu.alloc::<u8>(v.len()).unwrap();
                dv.copy_from_host(&v).unwrap();
                (ds, dv)
            })
            .collect();
        // bit identity at every m in 2..=64, timing at `timed_m`
        for m in 2usize..=64 {
            let x: Vec<f32> = (0..m * nc).map(|i| ((i as f32) * 0.0137).sin()).collect();
            let dx = gpu.alloc::<f32>(m * nc).unwrap();
            dx.copy_from_host(&x).unwrap();
            let dref = gpu.alloc::<f32>(m * nr).unwrap();
            let dm = gpu.alloc::<f32>(m * nr).unwrap();
            let rowloop = |bi: usize, out: &DeviceBuffer<f32>| unsafe {
                for t in 0..m {
                    let rc = laiath_esimd_dequant_matvec_q8_0_soa_aosparity_esimd(
                        bufs[bi].0.as_ptr(), bufs[bi].1.as_ptr(), dx.as_ptr().add(t * nc), out.as_mut_ptr().add(t * nr),
                        nr as i32, nc as i32);
                    assert_eq!(rc, 0);
                }
            };
            let mrow = |bi: usize, out: &DeviceBuffer<f32>, tm: i32| unsafe {
                let rc = if tm == 0 {
                    laiath_esimd_dequant_matvec_q8_0_soa_aosparity_esimd_m(
                        bufs[bi].0.as_ptr(), bufs[bi].1.as_ptr(), dx.as_ptr(), out.as_mut_ptr(), nr as i32, nc as i32, m as i32)
                } else {
                    laiath_esimd_dequant_matvec_q8_0_soa_aosparity_esimd_m_sweep(
                        bufs[bi].0.as_ptr(), bufs[bi].1.as_ptr(), dx.as_ptr(), out.as_mut_ptr(), nr as i32, nc as i32, m as i32, tm)
                };
                assert_eq!(rc, 0);
            };
            // bit identity (default TM and every TM)
            rowloop(0, &dref);
            gpu.sync();
            let mut r = vec![0f32; m * nr];
            dref.copy_to_host(&mut r).unwrap();
            let mut mism = 0usize;
            for tm in [0i32, 1, 2, 4, 8, 16] {
                mrow(0, &dm, tm);
                gpu.sync();
                let mut o = vec![0f32; m * nr];
                dm.copy_to_host(&mut o).unwrap();
                mism += o.iter().zip(&r).filter(|(a, b)| a.to_bits() != b.to_bits()).count();
            }
            if !timed_m.contains(&m) {
                if mism != 0 { println!("Q4Q8-MISM site={site} nrows={nr} ncols={nc} m={m} bitmism={mism}"); }
                assert_eq!(mism, 0, "{site} m={m}: m-row not byte-identical to the row loop");
                continue;
            }
            let bench = |f: &dyn Fn(usize)| -> f64 {
                for _ in 0..5 {
                    for bi in 0..nbuf { f(bi); }
                    gpu.sync();
                }
                let mut us: Vec<f64> = (0..15)
                    .map(|_| {
                        let t0 = Instant::now();
                        for bi in 0..nbuf { f(bi); }
                        gpu.sync();
                        t0.elapsed().as_secs_f64() * 1e6 / nbuf as f64
                    })
                    .collect();
                us.sort_by(|a, b| a.partial_cmp(b).unwrap());
                us[us.len() / 2]
            };
            let t_loop = bench(&|bi| rowloop(bi, &dref));
            let t_def = bench(&|bi| mrow(bi, &dm, 0));
            let mut best = (0i32, f64::MAX);
            let mut per = String::new();
            for tm in [1i32, 2, 4, 8, 16] {
                let t = bench(&|bi| mrow(bi, &dm, tm));
                per.push_str(&format!(" tm{tm}_us={t:.1}"));
                if t < best.1 { best = (tm, t); }
            }
            println!(
                "Q4Q8 site={site} nrows={nr} ncols={nc} m={m} bitmism={mism} loop_us={t_loop:.1} mrow_default_us={t_def:.1}{per} best_tm={} best_us={:.1} speedup_default={:.2}x speedup_best={:.2}x",
                best.0, best.1, t_loop / t_def, t_loop / best.1
            );
            assert_eq!(mism, 0, "{site} m={m}: m-row not byte-identical to the row loop");
        }
    }
}

#[cfg(test)]
mod __laiath_dump {
    laiath_test_meta::dump_meta_test!();
}
