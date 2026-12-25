// Copyright (C) 2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0

//! Bit-exact correctness harness for the fused multi-M K/V weight-projection
//! kernel (design doc: .laiath/workspace/fused_kv_multi_m_design.md, field 12).
//!
//! Covers the 3 dtype combos the fused kernel supports (Q8_0/Q8_0, Q4_K/Q4_K,
//! Q4_K/Q6_K) at the production FA K/V projection shape (nrows=512, ncols=2048,
//! per field 1: head_count_kv=2, key_length=256, embedding_length=2048) across
//! m in {2,3,4,8,15,18,32}.
//!
//! Per field 10/12, the fused kernel's `which`-arms are verbatim clones of the
//! shipped `submit_*_soa_bf16in_m` kernel bodies, so the bar is BITWISE
//! equality (raw f32 bit patterns), not a tolerance/cosine comparison.
//!
//! m in [2,15] hits the fused FFI directly (one launch). m in {18,32} exceeds
//! the FFI's m<=15 cap (field 4), so both the fused side and the 2-launch
//! reference side are driven through the SAME balanced recursive split
//! (half = m/2, matching `quant_matvec_bf16in_kv_fused_m` / the SOA arm of
//! `quant_matvec_bf16in_kq_m` in laiath-engine-base/src/model/utils.rs) —
//! those two Rust dispatch helpers are `pub(crate)` to laiath-engine-base and
//! not reachable from this crate's test target, so the split is reproduced
//! here directly against the raw FFI rather than calling the real dispatcher
//! end-to-end. This still exercises the exact kernel-level split contract
//! (per-element independence => split grouping must not change any output
//! bit) but is NOT a substitute for an engine-base-level integration test of
//! `quant_matvec_bf16in_kv_fused_m` itself; that gap is intentional (scope
//! note, not a skipped assertion).
//!
//! DPAS never enters this comparison: nrows=512 < 1024 fails the reference's
//! DPAS shape gate for every dtype (field 6), so the 2-launch reference
//! always takes the SOA `_bf16in_m` arm at every m tested.
//!
//! Run (--test-threads=1 is REQUIRED: GpuDevice owns a process-global SYCL
//! context, torn down on drop — concurrent #[test] fns race the shared
//! context and intermittently crash with STATUS_ACCESS_VIOLATION; see
//! test-suite.md / README.md for this project-wide GPU-test convention):
//!   cargo test -p laiath-kernels --release --offline --features sycl \
//!     --test gpu_fused_kv_multi_m_vs_2launch -- --nocapture --test-threads=1

#![cfg(feature = "sycl")]

use laiath_kernels::dequant::{
    laiath_esimd_dequant_matvec_q4_k_q4_k_soa_bf16in_kv,
    laiath_esimd_dequant_matvec_q4_k_q6_k_soa_bf16in_kv,
    laiath_esimd_dequant_matvec_q8_0_soa_bf16in_kv,
    laiath_esimd_dequant_matvec_q4_k_q4_k_soa_bf16in_kv_decode_order_m,
    laiath_esimd_dequant_matvec_q4_k_q6_k_soa_bf16in_kv_decode_order_m,
    laiath_esimd_dequant_matvec_q8_0_soa_bf16in_kv_decode_order_m,
    laiath_esimd_dequant_matvec_q4_k_soa_bf16in,
    laiath_esimd_dequant_matvec_q6_k_soa_bf16in,
    laiath_esimd_dequant_matvec_q5_k_soa_bf16in,
    laiath_esimd_dequant_matvec_q5_k_soa_bf16in_m,
    laiath_esimd_dequant_matvec_q8_0_soa_bf16in,
    laiath_esimd_dequant_matvec_q4_k_q4_k_soa_bf16in_kv_m,
    laiath_esimd_dequant_matvec_q4_k_q6_k_soa_bf16in_kv_m,
    laiath_esimd_dequant_matvec_q4_k_soa_bf16in_m,
    laiath_esimd_dequant_matvec_q6_k_soa_bf16in_m,
    laiath_esimd_dequant_matvec_q8_0_soa_bf16in_kv_m,
    laiath_esimd_dequant_matvec_q8_0_soa_bf16in_m,
};
use laiath_kernels::gpu::{DeviceBuffer, GpuDevice};

const NROWS: usize = 512;
const NCOLS: usize = 2048;
const QK_K: usize = 256;
const Q8_0_BLK: usize = 32;

fn lcg(seed: &mut u64) -> u64 {
    *seed = seed.wrapping_mul(2862933555777941757).wrapping_add(3037000493);
    *seed
}

fn f32_to_f16(x: f32) -> u16 {
    half::f16::from_f32(x).to_bits()
}
fn f32_to_bf16(x: f32) -> u16 {
    half::bf16::from_f32(x).to_bits()
}

/// Synthetic Q8_0 SOA weights: scales fp16 [nrows, blocks_per_row], values i8
/// [nrows, ncols] (matches q8_0_kq_view in weights.rs / q8_0_multi_m_equiv_test.rs).
fn make_q8_0_soa(nrows: usize, ncols: usize, seed_base: u64) -> (Vec<u16>, Vec<i8>) {
    let bpr = ncols / Q8_0_BLK;
    let mut s = seed_base;
    let mut scales: Vec<u16> = Vec::with_capacity(nrows * bpr);
    for _ in 0..(nrows * bpr) {
        let f = 0.005 + (lcg(&mut s) as u32 as f32) / (u32::MAX as f32) * 0.01;
        scales.push(f32_to_f16(f));
    }
    let mut values: Vec<i8> = Vec::with_capacity(nrows * ncols);
    for _ in 0..(nrows * ncols) {
        let v = ((lcg(&mut s) >> 8) & 0xff) as i32 - 128;
        values.push(v as i8);
    }
    (scales, values)
}

/// Synthetic Q4_K SOA weights (matches split_q4k_to_soa / q4k_proj_m_harness.rs):
/// per block d:fp16, dmin:fp16, scales:12B, qs:128B.
fn make_q4k_soa(nrows: usize, ncols: usize, seed_base: u64) -> (Vec<u8>, Vec<u8>, Vec<u8>, Vec<u8>) {
    let bpr = ncols / QK_K;
    let n_blk = nrows * bpr;
    let mut d = Vec::with_capacity(n_blk * 2);
    let mut dm = Vec::with_capacity(n_blk * 2);
    let mut sc = Vec::with_capacity(n_blk * 12);
    let mut qs = Vec::with_capacity(n_blk * 128);
    let mut s = seed_base;
    for _ in 0..n_blk {
        let dv = 0.001_f32 + (lcg(&mut s) as u32 as f32) / (u32::MAX as f32) * 0.002;
        let dmv = 0.0005_f32 + (lcg(&mut s) as u32 as f32) / (u32::MAX as f32) * 0.001;
        d.extend_from_slice(&f32_to_f16(dv).to_le_bytes());
        dm.extend_from_slice(&f32_to_f16(dmv).to_le_bytes());
        for _ in 0..12 {
            sc.push((lcg(&mut s) >> 24) as u8);
        }
        for _ in 0..128 {
            qs.push((lcg(&mut s) >> 24) as u8);
        }
    }
    (d, dm, sc, qs)
}

/// Synthetic Q6_K SOA weights (matches lm_head_q6k_harness.rs make_q6k_soa):
/// per block ql:128B, qh:64B, scales:16B(i8), d:fp16.
fn make_q6k_soa(nrows: usize, ncols: usize, seed_base: u64) -> (Vec<u8>, Vec<u8>, Vec<u8>, Vec<u8>) {
    let bpr = ncols / QK_K;
    let n_blk = nrows * bpr;
    let mut ql = Vec::with_capacity(n_blk * 128);
    let mut qh = Vec::with_capacity(n_blk * 64);
    let mut sc = Vec::with_capacity(n_blk * 16);
    let mut d = Vec::with_capacity(n_blk * 2);
    let mut s = seed_base;
    for _ in 0..n_blk {
        for _ in 0..128 {
            ql.push((lcg(&mut s) >> 24) as u8);
        }
        for _ in 0..64 {
            qh.push((lcg(&mut s) >> 24) as u8);
        }
        for _ in 0..16 {
            sc.push((lcg(&mut s) >> 24) as u8);
        }
        let dv = 0.001_f32 + (lcg(&mut s) as u32 as f32) / (u32::MAX as f32) * 0.002;
        d.extend_from_slice(&f32_to_f16(dv).to_le_bytes());
    }
    (ql, qh, sc, d)
}

fn make_input(m: usize, ncols: usize, seed_base: u64) -> Vec<u16> {
    let mut s = seed_base;
    let mut input: Vec<u16> = Vec::with_capacity(m * ncols);
    for _ in 0..(m * ncols) {
        let f = ((lcg(&mut s) >> 16) as u32 as f32 - 2147483648.0) / 2147483648.0;
        input.push(f32_to_bf16(f));
    }
    input
}

fn upload_u8(gpu: &GpuDevice, v: &[u8]) -> DeviceBuffer<u8> {
    let d = gpu.alloc::<u8>(v.len()).expect("alloc u8");
    d.copy_from_host(v).expect("upload u8");
    d
}
fn upload_u16(gpu: &GpuDevice, v: &[u16]) -> DeviceBuffer<u16> {
    let d = gpu.alloc::<u16>(v.len()).expect("alloc u16");
    d.copy_from_host(v).expect("upload u16");
    d
}

/// memcmp two f32 host buffers by raw bits; returns (mismatch_count, first 5 diffs).
fn bitcmp(a: &[f32], b: &[f32], label: &str) -> usize {
    assert_eq!(a.len(), b.len());
    let mut mism = 0usize;
    let mut shown = 0usize;
    for i in 0..a.len() {
        if a[i].to_bits() != b[i].to_bits() {
            mism += 1;
            if shown < 5 {
                eprintln!(
                    "  [{label}] mismatch idx={i}: fused={} ({:#010x}) 2launch={} ({:#010x})",
                    a[i],
                    a[i].to_bits(),
                    b[i],
                    b[i].to_bits()
                );
                shown += 1;
            }
        }
    }
    mism
}

// ---------------------------------------------------------------------------
// Q8_0 / Q8_0
// ---------------------------------------------------------------------------

/// Recursive fused call mirroring `quant_matvec_bf16in_kv_fused_m`'s m>15
/// balanced split (utils.rs) against the raw FFI (which itself caps at m<=15).
unsafe fn fused_q8_0_recursive(
    k_scales: *const u8, k_values: *const u8,
    v_scales: *const u8, v_values: *const u8,
    input: *const u16, k_out: *mut f32, v_out: *mut f32,
    nrows: i32, ncols: i32, m: i32,
) -> i32 {
    if m > 15 {
        let half = m / 2;
        let row_in = ncols as usize;
        let row_out = nrows as usize;
        let rc1 = unsafe {
            fused_q8_0_recursive(k_scales, k_values, v_scales, v_values, input, k_out, v_out, nrows, ncols, half)
        };
        if rc1 != 0 {
            return rc1;
        }
        return unsafe {
            fused_q8_0_recursive(
                k_scales, k_values, v_scales, v_values,
                input.add(half as usize * row_in),
                k_out.add(half as usize * row_out),
                v_out.add(half as usize * row_out),
                nrows, ncols, m - half,
            )
        };
    }
    unsafe {
        laiath_esimd_dequant_matvec_q8_0_soa_bf16in_kv_m(
            k_scales, k_values, v_scales, v_values, input, k_out, v_out, nrows, ncols, m,
        )
    }
}

/// Recursive 2-launch reference (K then V), same split as `quant_matvec_bf16in_kq_m`'s
/// SOA arm for m>15 (raw single-dtype `_m` kernel also caps at m<=15).
unsafe fn two_launch_q8_0_recursive(
    scales: *const u8, values: *const u8, input: *const u16, output: *mut f32,
    nrows: i32, ncols: i32, m: i32,
) -> i32 {
    if m > 15 {
        let half = m / 2;
        let row_in = ncols as usize;
        let row_out = nrows as usize;
        let rc1 = unsafe { two_launch_q8_0_recursive(scales, values, input, output, nrows, ncols, half) };
        if rc1 != 0 {
            return rc1;
        }
        return unsafe {
            two_launch_q8_0_recursive(
                scales, values,
                input.add(half as usize * row_in),
                output.add(half as usize * row_out),
                nrows, ncols, m - half,
            )
        };
    }
    unsafe { laiath_esimd_dequant_matvec_q8_0_soa_bf16in_m(scales, values, input, output, nrows, ncols, m) }
}

#[test]
fn q8_0_q8_0_fused_vs_2launch() {
    let gpu = GpuDevice::init().expect("GPU init");
    eprintln!("[fused-kv q8_0/q8_0] device: {}", gpu.device_name());

    let (k_scales, k_values) = make_q8_0_soa(NROWS, NCOLS, 0xA001);
    let (v_scales, v_values) = make_q8_0_soa(NROWS, NCOLS, 0xB002);
    let d_k_scales = upload_u16(&gpu, &k_scales);
    let d_k_values: DeviceBuffer<i8> = {
        let d = gpu.alloc::<i8>(k_values.len()).unwrap();
        d.copy_from_host(&k_values).unwrap();
        d
    };
    let d_v_scales = upload_u16(&gpu, &v_scales);
    let d_v_values: DeviceBuffer<i8> = {
        let d = gpu.alloc::<i8>(v_values.len()).unwrap();
        d.copy_from_host(&v_values).unwrap();
        d
    };

    let mut any_fail = false;
    for &m in &[2usize, 3, 4, 8, 15, 18, 32] {
        let input = make_input(m, NCOLS, 0xC003 + m as u64);
        let d_input = upload_u16(&gpu, &input);

        let d_k_fused = gpu.alloc::<f32>(m * NROWS).unwrap();
        let d_v_fused = gpu.alloc::<f32>(m * NROWS).unwrap();
        let rc = unsafe {
            fused_q8_0_recursive(
                d_k_scales.as_ptr() as *const u8, d_k_values.as_ptr() as *const u8,
                d_v_scales.as_ptr() as *const u8, d_v_values.as_ptr() as *const u8,
                d_input.as_ptr(), d_k_fused.as_mut_ptr(), d_v_fused.as_mut_ptr(),
                NROWS as i32, NCOLS as i32, m as i32,
            )
        };
        assert_eq!(rc, 0, "m={m}: fused kernel rc");
        gpu.sync();

        let d_k_2l = gpu.alloc::<f32>(m * NROWS).unwrap();
        let d_v_2l = gpu.alloc::<f32>(m * NROWS).unwrap();
        let rc_k = unsafe {
            two_launch_q8_0_recursive(
                d_k_scales.as_ptr() as *const u8, d_k_values.as_ptr() as *const u8,
                d_input.as_ptr(), d_k_2l.as_mut_ptr(), NROWS as i32, NCOLS as i32, m as i32,
            )
        };
        assert_eq!(rc_k, 0, "m={m}: 2-launch K kernel rc");
        let rc_v = unsafe {
            two_launch_q8_0_recursive(
                d_v_scales.as_ptr() as *const u8, d_v_values.as_ptr() as *const u8,
                d_input.as_ptr(), d_v_2l.as_mut_ptr(), NROWS as i32, NCOLS as i32, m as i32,
            )
        };
        assert_eq!(rc_v, 0, "m={m}: 2-launch V kernel rc");
        gpu.sync();

        let mut h_k_fused = vec![0f32; m * NROWS];
        d_k_fused.copy_to_host(&mut h_k_fused).unwrap();
        let mut h_v_fused = vec![0f32; m * NROWS];
        d_v_fused.copy_to_host(&mut h_v_fused).unwrap();
        let mut h_k_2l = vec![0f32; m * NROWS];
        d_k_2l.copy_to_host(&mut h_k_2l).unwrap();
        let mut h_v_2l = vec![0f32; m * NROWS];
        d_v_2l.copy_to_host(&mut h_v_2l).unwrap();

        let mism_k = bitcmp(&h_k_fused, &h_k_2l, &format!("q8_0/q8_0 m={m} K"));
        let mism_v = bitcmp(&h_v_fused, &h_v_2l, &format!("q8_0/q8_0 m={m} V"));
        println!("[q8_0/q8_0] m={m}: K mismatches={mism_k} V mismatches={mism_v} (of {} each)", m * NROWS);
        if mism_k != 0 || mism_v != 0 {
            any_fail = true;
        }
    }
    assert!(!any_fail, "Q8_0/Q8_0 fused kernel diverged from 2-launch reference at one or more m");
}

// ---------------------------------------------------------------------------
// Q4_K / Q4_K
// ---------------------------------------------------------------------------

#[allow(clippy::too_many_arguments)]
unsafe fn fused_q4_k_q4_k_recursive(
    k_d: *const u8, k_dmin: *const u8, k_scales: *const u8, k_qs: *const u8,
    v_d: *const u8, v_dmin: *const u8, v_scales: *const u8, v_qs: *const u8,
    input: *const u16, k_out: *mut f32, v_out: *mut f32,
    nrows: i32, ncols: i32, m: i32,
) -> i32 {
    if m > 15 {
        let half = m / 2;
        let row_in = ncols as usize;
        let row_out = nrows as usize;
        let rc1 = unsafe {
            fused_q4_k_q4_k_recursive(
                k_d, k_dmin, k_scales, k_qs, v_d, v_dmin, v_scales, v_qs,
                input, k_out, v_out, nrows, ncols, half,
            )
        };
        if rc1 != 0 {
            return rc1;
        }
        return unsafe {
            fused_q4_k_q4_k_recursive(
                k_d, k_dmin, k_scales, k_qs, v_d, v_dmin, v_scales, v_qs,
                input.add(half as usize * row_in),
                k_out.add(half as usize * row_out),
                v_out.add(half as usize * row_out),
                nrows, ncols, m - half,
            )
        };
    }
    unsafe {
        laiath_esimd_dequant_matvec_q4_k_q4_k_soa_bf16in_kv_m(
            k_d, k_dmin, k_scales, k_qs, v_d, v_dmin, v_scales, v_qs,
            input, k_out, v_out, nrows, ncols, m,
        )
    }
}

unsafe fn two_launch_q4_k_recursive(
    d: *const u8, dmin: *const u8, scales: *const u8, qs: *const u8,
    input: *const u16, output: *mut f32, nrows: i32, ncols: i32, m: i32,
) -> i32 {
    if m > 15 {
        let half = m / 2;
        let row_in = ncols as usize;
        let row_out = nrows as usize;
        let rc1 = unsafe { two_launch_q4_k_recursive(d, dmin, scales, qs, input, output, nrows, ncols, half) };
        if rc1 != 0 {
            return rc1;
        }
        return unsafe {
            two_launch_q4_k_recursive(
                d, dmin, scales, qs,
                input.add(half as usize * row_in),
                output.add(half as usize * row_out),
                nrows, ncols, m - half,
            )
        };
    }
    unsafe { laiath_esimd_dequant_matvec_q4_k_soa_bf16in_m(d, dmin, scales, qs, input, output, nrows, ncols, m) }
}

#[test]
fn q4_k_q4_k_fused_vs_2launch() {
    let gpu = GpuDevice::init().expect("GPU init");
    eprintln!("[fused-kv q4_k/q4_k] device: {}", gpu.device_name());

    let (kd, kdm, ksc, kqs) = make_q4k_soa(NROWS, NCOLS, 0xD001);
    let (vd, vdm, vsc, vqs) = make_q4k_soa(NROWS, NCOLS, 0xE002);
    let d_kd = upload_u8(&gpu, &kd);
    let d_kdm = upload_u8(&gpu, &kdm);
    let d_ksc = upload_u8(&gpu, &ksc);
    let d_kqs = upload_u8(&gpu, &kqs);
    let d_vd = upload_u8(&gpu, &vd);
    let d_vdm = upload_u8(&gpu, &vdm);
    let d_vsc = upload_u8(&gpu, &vsc);
    let d_vqs = upload_u8(&gpu, &vqs);

    let mut any_fail = false;
    for &m in &[2usize, 3, 4, 8, 15, 18, 32] {
        let input = make_input(m, NCOLS, 0xF003 + m as u64);
        let d_input = upload_u16(&gpu, &input);

        let d_k_fused = gpu.alloc::<f32>(m * NROWS).unwrap();
        let d_v_fused = gpu.alloc::<f32>(m * NROWS).unwrap();
        let rc = unsafe {
            fused_q4_k_q4_k_recursive(
                d_kd.as_ptr(), d_kdm.as_ptr(), d_ksc.as_ptr(), d_kqs.as_ptr(),
                d_vd.as_ptr(), d_vdm.as_ptr(), d_vsc.as_ptr(), d_vqs.as_ptr(),
                d_input.as_ptr(), d_k_fused.as_mut_ptr(), d_v_fused.as_mut_ptr(),
                NROWS as i32, NCOLS as i32, m as i32,
            )
        };
        assert_eq!(rc, 0, "m={m}: fused kernel rc");
        gpu.sync();

        let d_k_2l = gpu.alloc::<f32>(m * NROWS).unwrap();
        let d_v_2l = gpu.alloc::<f32>(m * NROWS).unwrap();
        let rc_k = unsafe {
            two_launch_q4_k_recursive(
                d_kd.as_ptr(), d_kdm.as_ptr(), d_ksc.as_ptr(), d_kqs.as_ptr(),
                d_input.as_ptr(), d_k_2l.as_mut_ptr(), NROWS as i32, NCOLS as i32, m as i32,
            )
        };
        assert_eq!(rc_k, 0, "m={m}: 2-launch K kernel rc");
        let rc_v = unsafe {
            two_launch_q4_k_recursive(
                d_vd.as_ptr(), d_vdm.as_ptr(), d_vsc.as_ptr(), d_vqs.as_ptr(),
                d_input.as_ptr(), d_v_2l.as_mut_ptr(), NROWS as i32, NCOLS as i32, m as i32,
            )
        };
        assert_eq!(rc_v, 0, "m={m}: 2-launch V kernel rc");
        gpu.sync();

        let mut h_k_fused = vec![0f32; m * NROWS];
        d_k_fused.copy_to_host(&mut h_k_fused).unwrap();
        let mut h_v_fused = vec![0f32; m * NROWS];
        d_v_fused.copy_to_host(&mut h_v_fused).unwrap();
        let mut h_k_2l = vec![0f32; m * NROWS];
        d_k_2l.copy_to_host(&mut h_k_2l).unwrap();
        let mut h_v_2l = vec![0f32; m * NROWS];
        d_v_2l.copy_to_host(&mut h_v_2l).unwrap();

        let mism_k = bitcmp(&h_k_fused, &h_k_2l, &format!("q4_k/q4_k m={m} K"));
        let mism_v = bitcmp(&h_v_fused, &h_v_2l, &format!("q4_k/q4_k m={m} V"));
        println!("[q4_k/q4_k] m={m}: K mismatches={mism_k} V mismatches={mism_v} (of {} each)", m * NROWS);
        if mism_k != 0 || mism_v != 0 {
            any_fail = true;
        }
    }
    assert!(!any_fail, "Q4_K/Q4_K fused kernel diverged from 2-launch reference at one or more m");
}

// ---------------------------------------------------------------------------
// Q4_K (K) / Q6_K (V)
// ---------------------------------------------------------------------------

#[allow(clippy::too_many_arguments)]
unsafe fn fused_q4_k_q6_k_recursive(
    k_d: *const u8, k_dmin: *const u8, k_scales: *const u8, k_qs: *const u8,
    v_ql: *const u8, v_qh: *const u8, v_scales: *const u8, v_d: *const u8,
    input: *const u16, k_out: *mut f32, v_out: *mut f32,
    nrows: i32, ncols: i32, m: i32,
) -> i32 {
    if m > 15 {
        let half = m / 2;
        let row_in = ncols as usize;
        let row_out = nrows as usize;
        let rc1 = unsafe {
            fused_q4_k_q6_k_recursive(
                k_d, k_dmin, k_scales, k_qs, v_ql, v_qh, v_scales, v_d,
                input, k_out, v_out, nrows, ncols, half,
            )
        };
        if rc1 != 0 {
            return rc1;
        }
        return unsafe {
            fused_q4_k_q6_k_recursive(
                k_d, k_dmin, k_scales, k_qs, v_ql, v_qh, v_scales, v_d,
                input.add(half as usize * row_in),
                k_out.add(half as usize * row_out),
                v_out.add(half as usize * row_out),
                nrows, ncols, m - half,
            )
        };
    }
    unsafe {
        laiath_esimd_dequant_matvec_q4_k_q6_k_soa_bf16in_kv_m(
            k_d, k_dmin, k_scales, k_qs, v_ql, v_qh, v_scales, v_d,
            input, k_out, v_out, nrows, ncols, m,
        )
    }
}

unsafe fn two_launch_q6_k_recursive(
    ql: *const u8, qh: *const u8, scales: *const u8, d: *const u8,
    input: *const u16, output: *mut f32, nrows: i32, ncols: i32, m: i32,
) -> i32 {
    if m > 15 {
        let half = m / 2;
        let row_in = ncols as usize;
        let row_out = nrows as usize;
        let rc1 = unsafe { two_launch_q6_k_recursive(ql, qh, scales, d, input, output, nrows, ncols, half) };
        if rc1 != 0 {
            return rc1;
        }
        return unsafe {
            two_launch_q6_k_recursive(
                ql, qh, scales, d,
                input.add(half as usize * row_in),
                output.add(half as usize * row_out),
                nrows, ncols, m - half,
            )
        };
    }
    unsafe { laiath_esimd_dequant_matvec_q6_k_soa_bf16in_m(ql, qh, scales, d, input, output, nrows, ncols, m) }
}

#[test]
fn q4_k_q6_k_fused_vs_2launch() {
    let gpu = GpuDevice::init().expect("GPU init");
    eprintln!("[fused-kv q4_k/q6_k] device: {}", gpu.device_name());

    let (kd, kdm, ksc, kqs) = make_q4k_soa(NROWS, NCOLS, 0x1101);
    let (vql, vqh, vsc, vd) = make_q6k_soa(NROWS, NCOLS, 0x1202);
    let d_kd = upload_u8(&gpu, &kd);
    let d_kdm = upload_u8(&gpu, &kdm);
    let d_ksc = upload_u8(&gpu, &ksc);
    let d_kqs = upload_u8(&gpu, &kqs);
    let d_vql = upload_u8(&gpu, &vql);
    let d_vqh = upload_u8(&gpu, &vqh);
    let d_vsc = upload_u8(&gpu, &vsc);
    let d_vd = upload_u8(&gpu, &vd);

    let mut any_fail = false;
    for &m in &[2usize, 3, 4, 8, 15, 18, 32] {
        let input = make_input(m, NCOLS, 0x1303 + m as u64);
        let d_input = upload_u16(&gpu, &input);

        let d_k_fused = gpu.alloc::<f32>(m * NROWS).unwrap();
        let d_v_fused = gpu.alloc::<f32>(m * NROWS).unwrap();
        let rc = unsafe {
            fused_q4_k_q6_k_recursive(
                d_kd.as_ptr(), d_kdm.as_ptr(), d_ksc.as_ptr(), d_kqs.as_ptr(),
                d_vql.as_ptr(), d_vqh.as_ptr(), d_vsc.as_ptr(), d_vd.as_ptr(),
                d_input.as_ptr(), d_k_fused.as_mut_ptr(), d_v_fused.as_mut_ptr(),
                NROWS as i32, NCOLS as i32, m as i32,
            )
        };
        assert_eq!(rc, 0, "m={m}: fused kernel rc");
        gpu.sync();

        let d_k_2l = gpu.alloc::<f32>(m * NROWS).unwrap();
        let d_v_2l = gpu.alloc::<f32>(m * NROWS).unwrap();
        let rc_k = unsafe {
            two_launch_q4_k_recursive(
                d_kd.as_ptr(), d_kdm.as_ptr(), d_ksc.as_ptr(), d_kqs.as_ptr(),
                d_input.as_ptr(), d_k_2l.as_mut_ptr(), NROWS as i32, NCOLS as i32, m as i32,
            )
        };
        assert_eq!(rc_k, 0, "m={m}: 2-launch K (Q4_K) kernel rc");
        let rc_v = unsafe {
            two_launch_q6_k_recursive(
                d_vql.as_ptr(), d_vqh.as_ptr(), d_vsc.as_ptr(), d_vd.as_ptr(),
                d_input.as_ptr(), d_v_2l.as_mut_ptr(), NROWS as i32, NCOLS as i32, m as i32,
            )
        };
        assert_eq!(rc_v, 0, "m={m}: 2-launch V (Q6_K) kernel rc");
        gpu.sync();

        let mut h_k_fused = vec![0f32; m * NROWS];
        d_k_fused.copy_to_host(&mut h_k_fused).unwrap();
        let mut h_v_fused = vec![0f32; m * NROWS];
        d_v_fused.copy_to_host(&mut h_v_fused).unwrap();
        let mut h_k_2l = vec![0f32; m * NROWS];
        d_k_2l.copy_to_host(&mut h_k_2l).unwrap();
        let mut h_v_2l = vec![0f32; m * NROWS];
        d_v_2l.copy_to_host(&mut h_v_2l).unwrap();

        let mism_k = bitcmp(&h_k_fused, &h_k_2l, &format!("q4_k/q6_k m={m} K"));
        let mism_v = bitcmp(&h_v_fused, &h_v_2l, &format!("q4_k/q6_k m={m} V"));
        println!("[q4_k/q6_k] m={m}: K mismatches={mism_k} V mismatches={mism_v} (of {} each)", m * NROWS);
        if mism_k != 0 || mism_v != 0 {
            any_fail = true;
        }
    }
    assert!(!any_fail, "Q4_K/Q6_K fused kernel diverged from 2-launch reference at one or more m");
}

// ---------------------------------------------------------------------------
// FIX11 (S3 quality, wp/FIX11.md): decode-order m-row K/V forms.
// Target shape nrows 1024 (attn_k/attn_v out), ncols 5120 (Qwen3.8-27B FA).
// ---------------------------------------------------------------------------

const D_NROWS: usize = 1024;
const D_NCOLS: usize = 5120;

/// Weights of one fused K/V pair, every plane uploaded as raw bytes, in the
/// argument order of the pair's 1-row `_kv` FFI.
struct KvPairW {
    name: &'static str,
    planes: Vec<DeviceBuffer<u8>>,
}

fn i8_bytes(v: &[i8]) -> Vec<u8> {
    v.iter().map(|&x| x as u8).collect()
}
fn u16_bytes(v: &[u16]) -> Vec<u8> {
    v.iter().flat_map(|x| x.to_le_bytes()).collect()
}

fn make_kv_pairs(gpu: &GpuDevice, ncols: usize) -> Vec<KvPairW> {
    let mut out = Vec::new();
    {
        let (ks, kv) = make_q8_0_soa(D_NROWS, ncols, 0x5A01);
        let (vs, vv) = make_q8_0_soa(D_NROWS, ncols, 0x5B02);
        out.push(KvPairW {
            name: "q8_0_q8_0",
            planes: vec![
                upload_u8(gpu, &u16_bytes(&ks)), upload_u8(gpu, &i8_bytes(&kv)),
                upload_u8(gpu, &u16_bytes(&vs)), upload_u8(gpu, &i8_bytes(&vv)),
            ],
        });
    }
    {
        let (kd, kdm, ksc, kqs) = make_q4k_soa(D_NROWS, ncols, 0x5C03);
        let (vd, vdm, vsc, vqs) = make_q4k_soa(D_NROWS, ncols, 0x5D04);
        out.push(KvPairW {
            name: "q4_k_q4_k",
            planes: [kd, kdm, ksc, kqs, vd, vdm, vsc, vqs].iter().map(|p| upload_u8(gpu, p)).collect(),
        });
    }
    {
        let (kd, kdm, ksc, kqs) = make_q4k_soa(D_NROWS, ncols, 0x5E05);
        let (vql, vqh, vsc, vd) = make_q6k_soa(D_NROWS, ncols, 0x5F06);
        out.push(KvPairW {
            name: "q4_k_q6_k",
            planes: [kd, kdm, ksc, kqs, vql, vqh, vsc, vd].iter().map(|p| upload_u8(gpu, p)).collect(),
        });
    }
    out
}

impl KvPairW {
    fn p(&self, i: usize) -> *const u8 {
        self.planes[i].as_ptr()
    }
    /// The shipped 1-row (seq=1 decode) fused `_kv` kernel of this pair.
    unsafe fn kv1(&self, input: *const u16, k_out: *mut f32, v_out: *mut f32, nrows: i32, ncols: i32) -> i32 {
        unsafe {
            match self.name {
                "q8_0_q8_0" => laiath_esimd_dequant_matvec_q8_0_soa_bf16in_kv(
                    self.p(0), self.p(1), self.p(2), self.p(3), input, k_out, v_out, nrows, ncols),
                "q4_k_q4_k" => laiath_esimd_dequant_matvec_q4_k_q4_k_soa_bf16in_kv(
                    self.p(0), self.p(1), self.p(2), self.p(3), self.p(4), self.p(5), self.p(6), self.p(7),
                    input, k_out, v_out, nrows, ncols),
                "q4_k_q6_k" => laiath_esimd_dequant_matvec_q4_k_q6_k_soa_bf16in_kv(
                    self.p(0), self.p(1), self.p(2), self.p(3), self.p(4), self.p(5), self.p(6), self.p(7),
                    input, k_out, v_out, nrows, ncols),
                _ => -1,
            }
        }
    }
}

/// FNV-1a 64 over the f32 bit patterns of `a` then `b`.
fn bits_hash(a: &[f32], b: &[f32]) -> u64 {
    let mut h: u64 = 0xcbf2_9ce4_8422_2325;
    for x in a.iter().chain(b.iter()) {
        for byte in x.to_bits().to_le_bytes() {
            h ^= byte as u64;
            h = h.wrapping_mul(0x0000_0100_0000_01b3);
        }
    }
    h
}

/// U3 golden (DA-19, decode frozen): `bits_hash` of the 1-row `_kv` kernel of each
/// pair at nrows 1024 / ncols 5120 on the fixed synthetic weights + input below,
/// captured on the tree before FIX11 touched esimd_dequant_matvec.cpp.
/// The bits are device-bound: the main DLL AOT-compiles only `ptl` (build.rs `-device ptl`),
/// every other GPU JIT-compiles the spir64 image, and the two codegens round differently.
const KV1_GOLDEN: [(&str, u64); 3] = [
    // kernel/fix11-runs/3a-u3-golden-capture.log:95-97 (box ptl-win, HEAD baa64bd3c cpp).
    ("q8_0_q8_0", 0x56c1_ec8c_8c53_0d9c),
    ("q4_k_q4_k", 0xc49c_0fce_d5c8_f0ba),
    ("q4_k_q6_k", 0xf790_1450_2a06_ceaa),
];

#[test]
fn kv1_ref_frozen() {
    let gpu = GpuDevice::init().expect("GPU init");
    let dev = gpu.device_name();
    eprintln!("[kv1_ref_frozen] device: {dev}");
    let goldens = &KV1_GOLDEN;
    let pairs = make_kv_pairs(&gpu, D_NCOLS);
    let input = make_input(1, D_NCOLS, 0x6007);
    let d_input = upload_u16(&gpu, &input);
    let mut bad = 0usize;
    for (pw, (gname, golden)) in pairs.iter().zip(goldens.iter()) {
        assert_eq!(pw.name, *gname);
        let d_k = gpu.alloc::<f32>(D_NROWS).unwrap();
        let d_v = gpu.alloc::<f32>(D_NROWS).unwrap();
        let rc = unsafe { pw.kv1(d_input.as_ptr(), d_k.as_mut_ptr(), d_v.as_mut_ptr(), D_NROWS as i32, D_NCOLS as i32) };
        assert_eq!(rc, 0, "{}: 1-row _kv rc", pw.name);
        gpu.sync();
        let mut hk = vec![0f32; D_NROWS];
        let mut hv = vec![0f32; D_NROWS];
        d_k.copy_to_host(&mut hk).unwrap();
        d_v.copy_to_host(&mut hv).unwrap();
        let h = bits_hash(&hk, &hv);
        println!("KV1_REF pair={} ncols={} bits_hash={:#018x}", pw.name, D_NCOLS, h);
        if h != *golden {
            bad += 1;
        }
    }
    assert_eq!(bad, 0, "1-row _kv kernel output moved from the golden (DA-19)");
}

impl KvPairW {
    /// The FIX11 decode-order m-row form of this pair (one launch for m rows).
    unsafe fn kvm(&self, input: *const u16, k_out: *mut f32, v_out: *mut f32, nrows: i32, ncols: i32, m: i32) -> i32 {
        unsafe {
            match self.name {
                "q8_0_q8_0" => laiath_esimd_dequant_matvec_q8_0_soa_bf16in_kv_decode_order_m(
                    self.p(0), self.p(1), self.p(2), self.p(3), input, k_out, v_out, nrows, ncols, m),
                "q4_k_q4_k" => laiath_esimd_dequant_matvec_q4_k_q4_k_soa_bf16in_kv_decode_order_m(
                    self.p(0), self.p(1), self.p(2), self.p(3), self.p(4), self.p(5), self.p(6), self.p(7),
                    input, k_out, v_out, nrows, ncols, m),
                "q4_k_q6_k" => laiath_esimd_dequant_matvec_q4_k_q6_k_soa_bf16in_kv_decode_order_m(
                    self.p(0), self.p(1), self.p(2), self.p(3), self.p(4), self.p(5), self.p(6), self.p(7),
                    input, k_out, v_out, nrows, ncols, m),
                _ => -1,
            }
        }
    }
    /// The 1-row SOA kernels (decode with LAIATH_FA_KV_FUSED=0): K then V.
    unsafe fn soa1_kv(&self, input: *const u16, k_out: *mut f32, v_out: *mut f32, nrows: i32, ncols: i32) -> i32 {
        unsafe {
            let (rk, rv) = match self.name {
                "q8_0_q8_0" => (
                    laiath_esimd_dequant_matvec_q8_0_soa_bf16in(self.p(0), self.p(1), input, k_out, nrows, ncols),
                    laiath_esimd_dequant_matvec_q8_0_soa_bf16in(self.p(2), self.p(3), input, v_out, nrows, ncols),
                ),
                "q4_k_q4_k" => (
                    laiath_esimd_dequant_matvec_q4_k_soa_bf16in(self.p(0), self.p(1), self.p(2), self.p(3), input, k_out, nrows, ncols),
                    laiath_esimd_dequant_matvec_q4_k_soa_bf16in(self.p(4), self.p(5), self.p(6), self.p(7), input, v_out, nrows, ncols),
                ),
                "q4_k_q6_k" => (
                    laiath_esimd_dequant_matvec_q4_k_soa_bf16in(self.p(0), self.p(1), self.p(2), self.p(3), input, k_out, nrows, ncols),
                    laiath_esimd_dequant_matvec_q6_k_soa_bf16in(self.p(4), self.p(5), self.p(6), self.p(7), input, v_out, nrows, ncols),
                ),
                _ => (-1, -1),
            };
            if rk != 0 { rk } else { rv }
        }
    }
}

/// Synthetic Q5_K SOA weights: per block d:fp16, dmin:fp16, scales:12B, qh:32B, qs:128B.
fn make_q5k_soa(nrows: usize, ncols: usize, seed_base: u64) -> Vec<Vec<u8>> {
    let n_blk = nrows * (ncols / QK_K);
    let (mut d, mut dm, mut sc, mut qh, mut qs) = (Vec::new(), Vec::new(), Vec::new(), Vec::new(), Vec::new());
    let mut s = seed_base;
    for _ in 0..n_blk {
        let dv = 0.001_f32 + (lcg(&mut s) as u32 as f32) / (u32::MAX as f32) * 0.002;
        let dmv = 0.0005_f32 + (lcg(&mut s) as u32 as f32) / (u32::MAX as f32) * 0.001;
        d.extend_from_slice(&f32_to_f16(dv).to_le_bytes());
        dm.extend_from_slice(&f32_to_f16(dmv).to_le_bytes());
        for _ in 0..12 { sc.push((lcg(&mut s) >> 24) as u8); }
        for _ in 0..32 { qh.push((lcg(&mut s) >> 24) as u8); }
        for _ in 0..128 { qs.push((lcg(&mut s) >> 24) as u8); }
    }
    vec![d, dm, sc, qh, qs]
}

fn dl(buf: &DeviceBuffer<f32>, n: usize) -> Vec<f32> {
    let mut h = vec![0f32; n];
    buf.copy_to_host(&mut h).unwrap();
    h
}

/// Number of rows (chunks of `nrows`) among the first `m` that differ in any f32 bit.
fn rows_differ(a: &[f32], b: &[f32], nrows: usize, m: usize) -> Vec<usize> {
    (0..m)
        .filter(|&r| {
            let (x, y) = (&a[r * nrows..(r + 1) * nrows], &b[r * nrows..(r + 1) * nrows]);
            x.iter().zip(y).any(|(p, q)| p.to_bits() != q.to_bits())
        })
        .collect()
}

const SENTINEL_BITS: u32 = 0x7fc0_dead;
const U2_MS: [usize; 8] = [1, 2, 4, 15, 16, 17, 64, 128];
const M_MAX: usize = 128;

#[test]
fn kv_decode_order_m_rows() {
    let gpu = GpuDevice::init().expect("GPU init");
    eprintln!("[kv_decode_order_m_rows] device: {}", gpu.device_name());
    let n = D_NROWS;
    let mut gated_bad = 0usize;
    for &ncols in &[4096usize, 5120] {
        let pairs = make_kv_pairs(&gpu, ncols);
        let input = make_input(M_MAX, ncols, 0x7008 + ncols as u64);
        let d_in = upload_u16(&gpu, &input);
        let in_row = |r: usize| unsafe { d_in.as_ptr().add(r * ncols) };

        for pw in &pairs {
            // 1-row references: the fused `_kv` kernel and the 1-row SOA pair, each on row r alone.
            let d_k1 = gpu.alloc::<f32>(M_MAX * n).unwrap();
            let d_v1 = gpu.alloc::<f32>(M_MAX * n).unwrap();
            let d_ks = gpu.alloc::<f32>(M_MAX * n).unwrap();
            let d_vs = gpu.alloc::<f32>(M_MAX * n).unwrap();
            for r in 0..M_MAX {
                let o = r * n;
                let rc = unsafe { pw.kv1(in_row(r), d_k1.as_mut_ptr().add(o), d_v1.as_mut_ptr().add(o), n as i32, ncols as i32) };
                assert_eq!(rc, 0, "{} kv1 rc", pw.name);
                let rc = unsafe { pw.soa1_kv(in_row(r), d_ks.as_mut_ptr().add(o), d_vs.as_mut_ptr().add(o), n as i32, ncols as i32) };
                assert_eq!(rc, 0, "{} soa1 rc", pw.name);
            }
            gpu.sync();
            let (hk1, hv1) = (dl(&d_k1, M_MAX * n), dl(&d_v1, M_MAX * n));
            let (hks, hvs) = (dl(&d_ks, M_MAX * n), dl(&d_vs, M_MAX * n));
            let mut fs: Vec<usize> = rows_differ(&hk1, &hks, n, M_MAX);
            fs.extend(rows_differ(&hv1, &hvs, n, M_MAX));
            fs.sort_unstable();
            fs.dedup();
            println!("KV_FUSED1_VS_SOA1 pair={} ncols={} rows_differ={}", pw.name, ncols, fs.len());

            for &m in &U2_MS {
                let sentinel = vec![f32::from_bits(SENTINEL_BITS); M_MAX * n];
                let d_km = gpu.alloc::<f32>(M_MAX * n).unwrap();
                let d_vm = gpu.alloc::<f32>(M_MAX * n).unwrap();
                d_km.copy_from_host(&sentinel).unwrap();
                d_vm.copy_from_host(&sentinel).unwrap();
                let rc = unsafe { pw.kvm(d_in.as_ptr(), d_km.as_mut_ptr(), d_vm.as_mut_ptr(), n as i32, ncols as i32, m as i32) };
                assert_eq!(rc, 0, "{} kvm rc m={m}", pw.name);
                gpu.sync();
                let (hkm, hvm) = (dl(&d_km, M_MAX * n), dl(&d_vm, M_MAX * n));
                let mut d: Vec<usize> = rows_differ(&hkm, &hk1, n, m);
                d.extend(rows_differ(&hvm, &hv1, n, m));
                d.sort_unstable();
                d.dedup();
                // OOB guard: rows >= m keep the sentinel.
                let tail_written = hkm[m * n..].iter().chain(&hvm[m * n..]).filter(|x| x.to_bits() != SENTINEL_BITS).count();
                println!(
                    "KV_DECODE_ORDER_M pair={} ncols={} m={} rows_differ={} first_row={:?} tail_written={}",
                    pw.name, ncols, m, d.len(), d.first(), tail_written
                );
                if !d.is_empty() || tail_written != 0 {
                    gated_bad += 1;
                }
            }
        }

        // SOA_M_VS_SOA1: the m-row SOA (`_m`) kernel vs the 1-row SOA kernel per dtype.
        // q4_k / q6_k gated (the None-arm guarantee, plan.md R-FIX11-2); q5_k / q8_0 data lines.
        let q4 = &pairs[1];
        let q6 = &pairs[2];
        let q8 = &pairs[0];
        let q5w: Vec<DeviceBuffer<u8>> = make_q5k_soa(n, ncols, 0x7109).iter().map(|p| upload_u8(&gpu, p)).collect();
        for dtype in ["q4_k", "q6_k", "q5_k", "q8_0"] {
            let gated = dtype == "q4_k" || dtype == "q6_k";
            let d_1 = gpu.alloc::<f32>(M_MAX * n).unwrap();
            for r in 0..M_MAX {
                let o = unsafe { d_1.as_mut_ptr().add(r * n) };
                let rc = unsafe {
                    match dtype {
                        "q4_k" => laiath_esimd_dequant_matvec_q4_k_soa_bf16in(q4.p(0), q4.p(1), q4.p(2), q4.p(3), in_row(r), o, n as i32, ncols as i32),
                        "q6_k" => laiath_esimd_dequant_matvec_q6_k_soa_bf16in(q6.p(4), q6.p(5), q6.p(6), q6.p(7), in_row(r), o, n as i32, ncols as i32),
                        "q5_k" => laiath_esimd_dequant_matvec_q5_k_soa_bf16in(
                            q5w[0].as_ptr(), q5w[1].as_ptr(), q5w[2].as_ptr(), q5w[3].as_ptr(), q5w[4].as_ptr(), in_row(r), o, n as i32, ncols as i32),
                        _ => laiath_esimd_dequant_matvec_q8_0_soa_bf16in(q8.p(0), q8.p(1), in_row(r), o, n as i32, ncols as i32),
                    }
                };
                assert_eq!(rc, 0, "{dtype} soa1 rc");
            }
            gpu.sync();
            let h1 = dl(&d_1, M_MAX * n);
            for &m in &[1usize, 2, 4, 16, 128] {
                let d_m = gpu.alloc::<f32>(m * n).unwrap();
                let (i, o) = (d_in.as_ptr(), d_m.as_mut_ptr());
                let rc = unsafe {
                    match dtype {
                        "q4_k" => laiath_esimd_dequant_matvec_q4_k_soa_bf16in_m(q4.p(0), q4.p(1), q4.p(2), q4.p(3), i, o, n as i32, ncols as i32, m as i32),
                        "q6_k" => laiath_esimd_dequant_matvec_q6_k_soa_bf16in_m(q6.p(4), q6.p(5), q6.p(6), q6.p(7), i, o, n as i32, ncols as i32, m as i32),
                        "q5_k" => laiath_esimd_dequant_matvec_q5_k_soa_bf16in_m(
                            q5w[0].as_ptr(), q5w[1].as_ptr(), q5w[2].as_ptr(), q5w[3].as_ptr(), q5w[4].as_ptr(), i, o, n as i32, ncols as i32, m as i32),
                        // Q8_0 `_m` caps at 15: the balanced split of quant_matvec_bf16in_kq_m.
                        _ => two_launch_q8_0_recursive(q8.p(0), q8.p(1), i, o, n as i32, ncols as i32, m as i32),
                    }
                };
                assert_eq!(rc, 0, "{dtype} _m rc m={m}");
                gpu.sync();
                let hm = dl(&d_m, m * n);
                let d = rows_differ(&hm, &h1, n, m);
                println!("SOA_M_VS_SOA1 dtype={dtype} ncols={ncols} m={m} rows_differ={}", d.len());
                if gated && !d.is_empty() {
                    gated_bad += 1;
                }
            }
        }
    }
    assert_eq!(gated_bad, 0, "decode-order m-row form (or a gated SOA_M line) not bit-equal to the 1-row kernel");
}

#[cfg(test)]
mod __laiath_dump {
    laiath_test_meta::dump_meta_test!();
}
