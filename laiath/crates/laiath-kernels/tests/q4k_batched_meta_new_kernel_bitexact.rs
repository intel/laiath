// Copyright (C) 2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0

//! Bit-exactness gate for the seq=1 (m=1) batched-metadata Q4_K SOA bf16in
//! candidate `laiath_esimd_dequant_matvec_q4_k_soa_bf16in_batched_meta`
//! (kernel_optimizer run laiath_q4k_gemv_m1_n17408_k5120_b70_v2).
//!
//! The candidate replaces the seq=1 kernel's 14 narrow metadata sends per
//! block with 3 wide `block_load`s per K-chunk + a vectorized 6-bit unpack.
//! `utils.rs::quant_matvec_bf16in_kq_m` routes m==1 to it on `GpuFamily::BmgB70`, so it
//! must be BITWISE equal to what it replaces (`_m` at m=1) AND to the multi-M
//! `_m` kernel rows (spec-decode verify), or MTP/DSpark lose AR-equivalence
//! at temp=0. Comparison is `to_bits()`, 0 mismatches.
//!
//! Output buffers are pre-filled with DISTINCT NaN sentinels per kernel, so a
//! row either kernel fails to write shows up as a mismatch.
//!
//! Run:
//!   cargo test --release -p laiath-kernels \
//!     --features sycl \
//!     --test q4k_batched_meta_new_kernel_bitexact -- --nocapture --test-threads=1

#![cfg(feature = "sycl")]

use laiath_kernels::gpu::{DeviceBuffer, GpuDevice, GpuFamily};

const QK_K: usize = 256;
const SENTINEL_NEW: u32 = 0x7FC0_0A01;
const SENTINEL_REF: u32 = 0x7FC0_0B02;

fn f32_to_f16(x: f32) -> u16 { half::f16::from_f32(x).to_bits() }
fn f32_to_bf16(x: f32) -> u16 { half::bf16::from_f32(x).to_bits() }

fn lcg(seed: &mut u64) -> u64 {
    *seed = seed.wrapping_mul(2862933555777941757).wrapping_add(3037000493);
    *seed
}
fn urand(seed: &mut u64) -> f32 {
    ((lcg(seed) >> 40) as u32 as f32) / (1u32 << 24) as f32
}

/// Q4_K SOA fixture: per block d:fp16, dmin:fp16, scales:12B, qs:128B.
/// Fully random `scales` bytes exercise every 6-bit field incl. the `>>6`
/// high bits the vectorized unpack recombines.
fn make_q4k_soa(nrows: usize, ncols: usize, seed_base: u64)
    -> (Vec<u8>, Vec<u8>, Vec<u8>, Vec<u8>)
{
    let n_blk = nrows * (ncols / QK_K);
    let mut d = Vec::with_capacity(n_blk * 2);
    let mut dm = Vec::with_capacity(n_blk * 2);
    let mut sc = Vec::with_capacity(n_blk * 12);
    let mut qs = Vec::with_capacity(n_blk * 128);
    let mut s = seed_base;
    for _ in 0..n_blk {
        let dv = 0.001_f32 + urand(&mut s) * 0.002;
        let dmv = 0.0005_f32 + urand(&mut s) * 0.001;
        d.extend_from_slice(&f32_to_f16(dv).to_le_bytes());
        dm.extend_from_slice(&f32_to_f16(dmv).to_le_bytes());
        for _ in 0..12 { sc.push((lcg(&mut s) >> 24) as u8); }
        for _ in 0..128 { qs.push((lcg(&mut s) >> 24) as u8); }
    }
    (d, dm, sc, qs)
}

struct Fixture {
    d: DeviceBuffer<u8>,
    dm: DeviceBuffer<u8>,
    sc: DeviceBuffer<u8>,
    qs: DeviceBuffer<u8>,
}

fn upload(gpu: &GpuDevice, nrows: usize, ncols: usize, seed: u64) -> Fixture {
    let (d, dm, sc, qs) = make_q4k_soa(nrows, ncols, seed);
    let bd = gpu.alloc::<u8>(d.len()).unwrap(); bd.copy_from_host(&d).unwrap();
    let bdm = gpu.alloc::<u8>(dm.len()).unwrap(); bdm.copy_from_host(&dm).unwrap();
    let bsc = gpu.alloc::<u8>(sc.len()).unwrap(); bsc.copy_from_host(&sc).unwrap();
    let bqs = gpu.alloc::<u8>(qs.len()).unwrap(); bqs.copy_from_host(&qs).unwrap();
    Fixture { d: bd, dm: bdm, sc: bsc, qs: bqs }
}

fn make_act(m: usize, ncols: usize, seed: u64) -> Vec<u16> {
    let mut s = seed;
    (0..m * ncols)
        .map(|_| {
            let g = urand(&mut s) + urand(&mut s) + urand(&mut s) + urand(&mut s) - 2.0;
            f32_to_bf16(g)
        })
        .collect()
}

fn alloc_sentinel(gpu: &GpuDevice, len: usize, bits: u32) -> DeviceBuffer<f32> {
    let b = gpu.alloc::<f32>(len).unwrap();
    b.copy_from_host(&vec![f32::from_bits(bits); len]).unwrap();
    b
}

fn run_new(f: &Fixture, input: &DeviceBuffer<u16>, out: &DeviceBuffer<f32>, nrows: usize, ncols: usize) {
    let rc = unsafe {
        laiath_kernels::dequant::laiath_esimd_dequant_matvec_q4_k_soa_bf16in_batched_meta(
            f.d.as_ptr(), f.dm.as_ptr(), f.sc.as_ptr(), f.qs.as_ptr(),
            input.as_ptr(), out.as_mut_ptr(), nrows as i32, ncols as i32)
    };
    assert_eq!(rc, 0, "batched_meta rc nrows={nrows} ncols={ncols}");
}

fn run_ref_m(f: &Fixture, input: &DeviceBuffer<u16>, out: &DeviceBuffer<f32>, nrows: usize, ncols: usize, m: usize) {
    let rc = unsafe {
        laiath_kernels::dequant::laiath_esimd_dequant_matvec_q4_k_soa_bf16in_m(
            f.d.as_ptr(), f.dm.as_ptr(), f.sc.as_ptr(), f.qs.as_ptr(),
            input.as_ptr(), out.as_mut_ptr(), nrows as i32, ncols as i32, m as i32)
    };
    assert_eq!(rc, 0, "_m rc nrows={nrows} ncols={ncols} m={m}");
}

fn to_host(b: &DeviceBuffer<f32>, len: usize) -> Vec<f32> {
    let mut h = vec![0f32; len];
    b.copy_to_host(&mut h).unwrap();
    h
}

/// Returns (mismatch count, first mismatch description).
fn bit_diff(new: &[f32], reference: &[f32]) -> (usize, Option<String>) {
    assert_eq!(new.len(), reference.len());
    let mut n = 0usize;
    let mut first = None;
    for (i, (a, b)) in new.iter().zip(reference).enumerate() {
        if a.to_bits() != b.to_bits() {
            if first.is_none() {
                first = Some(format!("idx {i}: new={a:e} ({:#010x}) ref={b:e} ({:#010x})",
                                     a.to_bits(), b.to_bits()));
            }
            n += 1;
        }
    }
    (n, first)
}

/// Guards against a vacuous pass (e.g. both kernels writing all zeros).
fn assert_nontrivial(v: &[f32], what: &str) {
    assert!(v.iter().all(|x| x.is_finite()), "{what}: non-finite output (unwritten sentinel?)");
    let nonzero = v.iter().filter(|x| **x != 0.0).count();
    assert!(nonzero * 2 > v.len(), "{what}: only {nonzero}/{} nonzero outputs", v.len());
}

/// Production shapes (Qwen3.8-27B FFN gate/up 17408x5120 and down 5120x17408,
/// both VL=512 K_SPLIT=2): new kernel vs the exact call it replaces (`_m`,
/// m=1), plus repeat-launch bit-stability of the new kernel.
#[laiath_test_macros::laiath_test(
    wl="ALL", suite="CI,Nightly", tier="T2", status="active", needs_gpu="inference",
    model="model-agnostic", feature="M3-batching", exe="none", api="none",
    judgment="deterministic-assert",
)]
#[test]
fn batched_meta_production_shape_bitexact_vs_m1() {
    let gpu = GpuDevice::init().expect("GPU init");
    const REPEATS: usize = 5;

    for &(nrows, ncols) in &[(17408usize, 5120usize), (17410, 5120), (5120, 17408)] {
        let f = upload(&gpu, nrows, ncols, 0x5EED_B70 ^ nrows as u64);
        let act = make_act(1, ncols, 0xACE1 ^ ncols as u64);
        let d_in = gpu.alloc::<u16>(ncols).unwrap();
        d_in.copy_from_host(&act).unwrap();

        let d_ref = alloc_sentinel(&gpu, nrows, SENTINEL_REF);
        run_ref_m(&f, &d_in, &d_ref, nrows, ncols, 1);
        let h_ref = to_host(&d_ref, nrows);
        assert_nontrivial(&h_ref, "baseline _m(m=1)");

        for rep in 0..REPEATS {
            let d_new = alloc_sentinel(&gpu, nrows, SENTINEL_NEW);
            run_new(&f, &d_in, &d_new, nrows, ncols);
            let h_new = to_host(&d_new, nrows);
            let (n, first) = bit_diff(&h_new, &h_ref);
            assert_eq!(n, 0,
                "nrows={nrows} ncols={ncols} rep={rep}: {n}/{nrows} bit-mismatches vs _m(m=1); first {first:?}");
        }
        eprintln!("[bm-new] nrows={nrows} ncols={ncols}: BIT-IDENTICAL to _m(m=1), {REPEATS} launches");
    }
}

/// Product requirement stated directly: new m=1 kernel on activation row `mi`
/// == row `mi` of the multi-M `_m` kernel, across M_SUB buckets.
#[laiath_test_macros::laiath_test(
    wl="ALL", suite="CI,Nightly", tier="T2", status="active", needs_gpu="inference",
    model="model-agnostic", feature="M3-batching", exe="none", api="none",
    judgment="deterministic-assert",
)]
#[test]
fn batched_meta_production_shape_bitexact_vs_multi_m() {
    let gpu = GpuDevice::init().expect("GPU init");
    let (nrows, ncols) = (17408usize, 5120usize);
    let f = upload(&gpu, nrows, ncols, 0x5EED_B70);

    for &m in &[2usize, 4, 8] {
        let act = make_act(m, ncols, 0xD5A4 ^ m as u64);
        let d_in = gpu.alloc::<u16>(m * ncols).unwrap();
        d_in.copy_from_host(&act).unwrap();
        let d_m = alloc_sentinel(&gpu, m * nrows, SENTINEL_REF);
        run_ref_m(&f, &d_in, &d_m, nrows, ncols, m);
        let h_m = to_host(&d_m, m * nrows);
        assert_nontrivial(&h_m, "_m multi-M");

        for mi in 0..m {
            let d_in1 = gpu.alloc::<u16>(ncols).unwrap();
            d_in1.copy_from_host(&act[mi * ncols..(mi + 1) * ncols]).unwrap();
            let d_new = alloc_sentinel(&gpu, nrows, SENTINEL_NEW);
            run_new(&f, &d_in1, &d_new, nrows, ncols);
            let h_new = to_host(&d_new, nrows);
            let (n, first) = bit_diff(&h_new, &h_m[mi * nrows..(mi + 1) * nrows]);
            assert_eq!(n, 0,
                "m={m} mi={mi}: {n}/{nrows} bit-mismatches vs multi-M _m row; first {first:?}");
        }
        eprintln!("[bm-new] nrows={nrows} ncols={ncols} m={m}: every row BIT-IDENTICAL to multi-M _m");
    }
}

/// All four ncols dispatch bands at even + ragged nrows. The band predicate is
/// the batched-load row-straddle safety argument, so every band is walked:
///   8192 -> VL=512 K_SPLIT=4   5120 -> VL=512 K_SPLIT=2
///   1536 -> VL=512 K_SPLIT=1    768 -> VL=256 K_SPLIT=1 (BLOCKS_PER_ITER=1)
#[laiath_test_macros::laiath_test(
    wl="ALL", suite="CI,Nightly", tier="T2", status="active", needs_gpu="inference",
    model="model-agnostic", feature="M3-batching", exe="none", api="none",
    judgment="deterministic-assert",
)]
#[test]
fn batched_meta_all_bands_bitexact_vs_m1() {
    let gpu = GpuDevice::init().expect("GPU init");
    let shapes: [(usize, usize); 8] = [
        (512, 8192), (514, 8192),
        (512, 5120), (515, 5120),
        (512, 1536), (513, 1536),
        (512, 768),  (514, 768),
    ];
    let mut failures = Vec::new();
    for &(nrows, ncols) in &shapes {
        let f = upload(&gpu, nrows, ncols, 0x4A53 ^ ncols as u64 ^ nrows as u64);
        let act = make_act(1, ncols, 0xBEEF ^ ncols as u64);
        let d_in = gpu.alloc::<u16>(ncols).unwrap();
        d_in.copy_from_host(&act).unwrap();

        let d_ref = alloc_sentinel(&gpu, nrows, SENTINEL_REF);
        run_ref_m(&f, &d_in, &d_ref, nrows, ncols, 1);
        let h_ref = to_host(&d_ref, nrows);
        assert_nontrivial(&h_ref, "baseline _m(m=1)");

        let d_new = alloc_sentinel(&gpu, nrows, SENTINEL_NEW);
        run_new(&f, &d_in, &d_new, nrows, ncols);
        let h_new = to_host(&d_new, nrows);
        let (n, first) = bit_diff(&h_new, &h_ref);
        if n == 0 {
            eprintln!("[bm-new] nrows={nrows:<4} ncols={ncols:<5}: BIT-IDENTICAL to _m(m=1)");
        } else {
            failures.push(format!("nrows={nrows} ncols={ncols}: {n}/{nrows} mismatches; first {first:?}"));
        }
    }
    assert!(failures.is_empty(), "batched_meta NOT bit-identical to _m(m=1): {failures:#?}");
}

/// Device-name strings observed from `sycl::info::device::name` (B70, LNL
/// verified live; PTL from kernel_optimizer director_agent.md).
#[laiath_test_macros::laiath_test(
    wl="ALL", suite="CI,Nightly", tier="T1", status="active", needs_gpu="no",
    model="model-agnostic", feature="none", exe="none", api="none",
    judgment="deterministic-assert",
)]
#[test]
fn gpu_family_from_device_name() {
    assert_eq!(GpuFamily::from_device_name("Intel(R) Arc(TM) Pro B70 Graphics"), GpuFamily::BmgB70);
    assert_eq!(GpuFamily::from_device_name("Intel(R) Arc(TM) 140V GPU (16GB)"), GpuFamily::Lnl);
    assert_eq!(GpuFamily::from_device_name("Intel(R) Arc(TM) B390 GPU"), GpuFamily::Ptl);
    assert_eq!(GpuFamily::from_device_name("Intel(R) Graphics [0xb080]"), GpuFamily::Ptl);
    assert_eq!(GpuFamily::from_device_name("Intel(R) Arc(TM) B580 Graphics"), GpuFamily::Other);
    assert_eq!(GpuFamily::from_device_name(""), GpuFamily::Other);
}

/// Logs the live device's name + detected family (the evidence for which
/// Q4_K m==1 branch `quant_matvec_bf16in_kq_m` takes on this box).
#[laiath_test_macros::laiath_test(
    wl="ALL", suite="CI,Nightly", tier="T2", status="active", needs_gpu="inference",
    model="model-agnostic", feature="M3-batching", exe="none", api="none",
    judgment="deterministic-assert",
)]
#[test]
fn gpu_family_live_device() {
    let gpu = GpuDevice::init().expect("GPU init");
    let name = gpu.device_name();
    let family = gpu.gpu_family();
    eprintln!("[gpu-family] device_name={name:?} gpu_family={family:?}");
    assert_eq!(family, GpuFamily::from_device_name(&name));
}

#[cfg(test)]
mod __laiath_dump {
    laiath_test_meta::dump_meta_test!();
}
