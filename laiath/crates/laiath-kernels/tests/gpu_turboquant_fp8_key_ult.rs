// Copyright (C) 2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0

//! TurboQuant FP8 (E4M3) KEY compress->decompress round-trip — kernel ULT.
//!
//! Validates the new k8v4 FP8-key kernels (`turboquant_fp8.cpp`) — flat and
//! paged — against the CPU reference round-trip in
//! `laiath_model::reference::turboquant::{compress_key_fp8_f64,
//! decompress_key_fp8_f64}` (which is itself bit-for-bit with the device
//! E4M3 cast). FP8 keys are LOSSY, so the gate is:
//!   1. GPU-decompressed vs CPU-reference-decompressed: cos_sim >= 0.999
//!      (the GPU MUST match the reference — same E4M3 math, only fp32->bf16
//!      rounding on the GPU store differs).
//!   2. CPU-reference-decompressed vs original: report the FP8 fidelity bound
//!      (informational — establishes that the lossy round-trip is faithful).
//!
//! Shape mirrors the real Qwen3.6 FA path: HEAD_DIM=256, N_KV_HEADS=2.
//! Random N(0, 1.5)-scaled f32 key vectors (the issue-#481 FA-K magnitude).
//!
//! Run:
//! ```cmd
//! cargo test -p laiath-kernels --release --features sycl \
//!   --test gpu_turboquant_fp8_key_ult -- --nocapture --test-threads=1
//! ```

#![cfg(feature = "sycl")]
#![allow(clippy::too_many_arguments)]

use laiath_kernels::gpu::GpuDevice;
use laiath_kernels::turboquant;
use laiath_model::reference::turboquant as cpu_ref;

const HEAD_DIM: usize = 256;
const N_KV_HEADS: usize = 2;
const KEY_PACKED_BYTES_FP8: usize = 256;
const PAGE_SIZE: usize = 128;

// Deterministic LCG (matches gpu_turboquant_paged_sdp_ult).
struct Lcg(u64);
impl Lcg {
    fn next_u64(&mut self) -> u64 {
        self.0 = self.0.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
        self.0
    }
    /// N(0, 1) sample scaled by 1.5 — the real Qwen3.6 FA-K magnitude regime
    /// (issue #481: post-RMSNorm+RoPE per-element sigma ~1.5).
    fn next_f32_keyk(&mut self) -> f32 {
        let u1 = (self.next_u64() as f64) / (u64::MAX as f64) + 1e-12;
        let u2 = (self.next_u64() as f64) / (u64::MAX as f64);
        let r = (-2.0 * u1.ln()).sqrt();
        let z = r * (2.0 * std::f64::consts::PI * u2).cos();
        (z * 1.5) as f32
    }
}

fn cossim(a: &[f32], b: &[f32]) -> f64 {
    assert_eq!(a.len(), b.len());
    let mut dot = 0.0f64;
    let mut na = 0.0f64;
    let mut nb = 0.0f64;
    for (x, y) in a.iter().zip(b.iter()) {
        let xx = *x as f64;
        let yy = *y as f64;
        dot += xx * yy;
        na += xx * xx;
        nb += yy * yy;
    }
    let denom = (na.sqrt() * nb.sqrt()).max(1e-12);
    dot / denom
}

fn bf16_bits_to_f32(bits: u16) -> f32 {
    f32::from_bits((bits as u32) << 16)
}

fn count_nans(a: &[f32]) -> usize {
    a.iter().filter(|x| x.is_nan() || x.is_infinite()).count()
}

// Hard gate: GPU output must match the CPU reference round-trip.
const COSSIM_GATE_REF: f64 = 0.999;

/// Generate `n_pos` random key vectors of shape [n_pos, N_KV_HEADS, HEAD_DIM].
fn gen_keys(n_pos: usize, seed: u64) -> Vec<f32> {
    let mut rng = Lcg(seed);
    let n = n_pos * N_KV_HEADS * HEAD_DIM;
    (0..n).map(|_| rng.next_f32_keyk()).collect()
}

/// CPU reference: decompress each (pos, head) vector via the f64 reference and
/// return a flat [n_pos, N_KV_HEADS, HEAD_DIM] f32 buffer.
fn cpu_reference_roundtrip(keys: &[f32], n_pos: usize) -> Vec<f32> {
    let mut out = vec![0f32; n_pos * N_KV_HEADS * HEAD_DIM];
    for pos in 0..n_pos {
        for head in 0..N_KV_HEADS {
            let base = (pos * N_KV_HEADS + head) * HEAD_DIM;
            let mut key = [0.0f64; 256];
            for d in 0..HEAD_DIM {
                key[d] = keys[base + d] as f64;
            }
            let (packed, scale) = cpu_ref::compress_key_fp8_f64(&key);
            let rk = cpu_ref::decompress_key_fp8_f64(&packed, scale);
            for d in 0..HEAD_DIM {
                out[base + d] = rk[d] as f32;
            }
        }
    }
    out
}

// ---------------------------------------------------------------------------
// Flat round-trip.
// ---------------------------------------------------------------------------
fn run_flat(n_pos: usize, label: &str) -> (f64, f64) {
    let gpu = GpuDevice::init().expect("GPU init failed");
    let kv_stride = N_KV_HEADS * HEAD_DIM;
    println!("\n[{label}] FLAT n_pos={n_pos} device={}", gpu.device_name());

    let keys = gen_keys(n_pos, 0x8F8F_DEAD_BEEF_u64);
    let n_elem = n_pos * kv_stride;

    // ---- GPU compress (flat) -> packed + scale.
    let d_src = gpu.alloc::<f32>(n_elem).unwrap();
    d_src.copy_from_host(&keys).unwrap();
    let d_packed = gpu.alloc::<u8>(n_pos * N_KV_HEADS * KEY_PACKED_BYTES_FP8).unwrap();
    let d_scale = gpu.alloc::<u16>(n_pos * N_KV_HEADS).unwrap();
    gpu.sync();

    let rc = unsafe {
        turboquant::laiath_turboquant_compress_keys_fp8(
            d_src.as_ptr(),
            d_packed.as_mut_ptr(),
            d_scale.as_mut_ptr(),
            0,
            n_pos as i32,
            N_KV_HEADS as i32,
            HEAD_DIM as i32,
            kv_stride as i32,
        )
    };
    assert_eq!(rc, 0, "compress_keys_fp8 rc={rc}");
    gpu.sync();

    // ---- GPU decompress (flat) -> bf16 scratch.
    let d_scratch = gpu.alloc::<u16>(n_elem).unwrap();
    let rc = unsafe {
        turboquant::laiath_turboquant_decompress_keys_fp8(
            d_packed.as_ptr(),
            d_scale.as_ptr(),
            d_scratch.as_mut_ptr(),
            0,
            n_pos as i32,
            N_KV_HEADS as i32,
            HEAD_DIM as i32,
        )
    };
    assert_eq!(rc, 0, "decompress_keys_fp8 rc={rc}");
    gpu.sync();

    let mut h_scratch = vec![0u16; n_elem];
    d_scratch.copy_to_host(&mut h_scratch).unwrap();
    let gpu_dec: Vec<f32> = h_scratch.iter().map(|&b| bf16_bits_to_f32(b)).collect();

    let ref_dec = cpu_reference_roundtrip(&keys, n_pos);

    let nan_gpu = count_nans(&gpu_dec);
    assert_eq!(nan_gpu, 0, "FLAT GPU output has {nan_gpu} NaN/Inf");

    let cs_gpu_ref = cossim(&gpu_dec, &ref_dec);
    let cs_ref_orig = cossim(&ref_dec, &keys);
    println!(
        "  gpu_turboquant_fp8_key_ult FLAT {label}: cossim(gpu,ref)={cs_gpu_ref:.6} cossim(ref,orig)={cs_ref_orig:.6}"
    );
    (cs_gpu_ref, cs_ref_orig)
}

// ---------------------------------------------------------------------------
// Paged round-trip (identity block table).
// ---------------------------------------------------------------------------
fn run_paged(n_pos: usize, label: &str) -> (f64, f64) {
    let gpu = GpuDevice::init().expect("GPU init failed");
    let kv_stride = N_KV_HEADS * HEAD_DIM;
    println!("\n[{label}] PAGED n_pos={n_pos} device={}", gpu.device_name());

    let keys = gen_keys(n_pos, 0x8F8F_FACE_0FF0_u64);

    // Identity block table sized to cover n_pos.
    let n_blocks = n_pos.div_ceil(PAGE_SIZE);
    let bt_host: Vec<i32> = (0..n_blocks as i32).collect();
    let n_blocks_per_session = bt_host.len() as i32;
    let pool_rows = n_blocks * PAGE_SIZE * N_KV_HEADS;
    let d_packed = gpu.alloc::<u8>(pool_rows * KEY_PACKED_BYTES_FP8).unwrap();
    let d_scale = gpu.alloc::<u16>(pool_rows).unwrap();
    let d_bt = gpu.alloc::<i32>(bt_host.len()).unwrap();
    d_bt.copy_from_host(&bt_host).unwrap();
    gpu.sync();

    // ---- Compress one position at a time (paged compress kernel signature).
    let kv_per_pos = kv_stride;
    let d_one_pos = gpu.alloc::<f32>(kv_per_pos).unwrap();
    for pos in 0..n_pos {
        let base = pos * kv_per_pos;
        d_one_pos.copy_from_host(&keys[base..base + kv_per_pos]).unwrap();
        let rc = unsafe {
            turboquant::laiath_turboquant_compress_keys_fp8_paged(
                d_one_pos.as_ptr(),
                d_packed.as_mut_ptr(),
                d_scale.as_mut_ptr(),
                d_bt.as_ptr(),
                n_blocks_per_session,
                PAGE_SIZE as i32,
                pos as i32,
                N_KV_HEADS as i32,
                HEAD_DIM as i32,
                kv_stride as i32,
            )
        };
        assert_eq!(rc, 0, "compress_keys_fp8_paged pos={pos} rc={rc}");
    }
    gpu.sync();

    // ---- Decompress the whole range [0, n_pos) -> bf16 scratch.
    let n_elem = n_pos * kv_stride;
    let d_scratch = gpu.alloc::<u16>(n_elem).unwrap();
    let rc = unsafe {
        turboquant::laiath_turboquant_decompress_keys_fp8_paged(
            d_packed.as_ptr(),
            d_scale.as_ptr(),
            d_bt.as_ptr(),
            d_scratch.as_mut_ptr(),
            n_blocks_per_session,
            PAGE_SIZE as i32,
            0,
            n_pos as i32,
            N_KV_HEADS as i32,
            HEAD_DIM as i32,
        )
    };
    assert_eq!(rc, 0, "decompress_keys_fp8_paged rc={rc}");
    gpu.sync();

    let mut h_scratch = vec![0u16; n_elem];
    d_scratch.copy_to_host(&mut h_scratch).unwrap();
    let gpu_dec: Vec<f32> = h_scratch.iter().map(|&b| bf16_bits_to_f32(b)).collect();

    let ref_dec = cpu_reference_roundtrip(&keys, n_pos);

    let nan_gpu = count_nans(&gpu_dec);
    assert_eq!(nan_gpu, 0, "PAGED GPU output has {nan_gpu} NaN/Inf");

    let cs_gpu_ref = cossim(&gpu_dec, &ref_dec);
    let cs_ref_orig = cossim(&ref_dec, &keys);
    println!(
        "  gpu_turboquant_fp8_key_ult PAGED {label}: cossim(gpu,ref)={cs_gpu_ref:.6} cossim(ref,orig)={cs_ref_orig:.6}"
    );
    (cs_gpu_ref, cs_ref_orig)
}

// Large-context paged round-trip with a PER-POSITION cossim scan, to localize
// any depth/page where the kernel corrupts KV. Returns
// (overall_gpu_ref_cs, overall_ref_orig_cs, worst_pos, worst_pos_cs).
fn run_paged_perpos(n_pos: usize, label: &str) -> (f64, f64, usize, f64) {
    let gpu = GpuDevice::init().expect("GPU init failed");
    let kv_stride = N_KV_HEADS * HEAD_DIM;
    println!("\n[{label}] PAGED-PERPOS n_pos={n_pos} device={}", gpu.device_name());

    let keys = gen_keys(n_pos, 0x1234_5678_9abc_def0_u64);
    let n_blocks = n_pos.div_ceil(PAGE_SIZE);
    let bt_host: Vec<i32> = (0..n_blocks as i32).collect();
    let n_blocks_per_session = bt_host.len() as i32;
    let pool_rows = n_blocks * PAGE_SIZE * N_KV_HEADS;
    let d_packed = gpu.alloc::<u8>(pool_rows * KEY_PACKED_BYTES_FP8).unwrap();
    let d_scale = gpu.alloc::<u16>(pool_rows).unwrap();
    let d_bt = gpu.alloc::<i32>(bt_host.len()).unwrap();
    d_bt.copy_from_host(&bt_host).unwrap();
    gpu.sync();

    let kv_per_pos = kv_stride;
    let d_one_pos = gpu.alloc::<f32>(kv_per_pos).unwrap();
    for pos in 0..n_pos {
        let base = pos * kv_per_pos;
        d_one_pos.copy_from_host(&keys[base..base + kv_per_pos]).unwrap();
        let rc = unsafe {
            turboquant::laiath_turboquant_compress_keys_fp8_paged(
                d_one_pos.as_ptr(), d_packed.as_mut_ptr(), d_scale.as_mut_ptr(),
                d_bt.as_ptr(), n_blocks_per_session, PAGE_SIZE as i32,
                pos as i32, N_KV_HEADS as i32, HEAD_DIM as i32, kv_stride as i32,
            )
        };
        assert_eq!(rc, 0, "compress pos={pos} rc={rc}");
    }
    gpu.sync();

    let n_elem = n_pos * kv_stride;
    let d_scratch = gpu.alloc::<u16>(n_elem).unwrap();
    let rc = unsafe {
        turboquant::laiath_turboquant_decompress_keys_fp8_paged(
            d_packed.as_ptr(), d_scale.as_ptr(), d_bt.as_ptr(), d_scratch.as_mut_ptr(),
            n_blocks_per_session, PAGE_SIZE as i32, 0, n_pos as i32,
            N_KV_HEADS as i32, HEAD_DIM as i32,
        )
    };
    assert_eq!(rc, 0, "decompress rc={rc}");
    gpu.sync();

    let mut h_scratch = vec![0u16; n_elem];
    d_scratch.copy_to_host(&mut h_scratch).unwrap();
    let gpu_dec: Vec<f32> = h_scratch.iter().map(|&b| bf16_bits_to_f32(b)).collect();
    let ref_dec = cpu_reference_roundtrip(&keys, n_pos);

    assert_eq!(count_nans(&gpu_dec), 0, "PAGED-PERPOS GPU output has NaN/Inf");

    // Per-position cossim (over both heads' kv_stride elems) to find the worst.
    let mut worst_pos = 0usize;
    let mut worst_cs = 1.0f64;
    for pos in 0..n_pos {
        let s = pos * kv_stride;
        let cs = cossim(&gpu_dec[s..s + kv_stride], &ref_dec[s..s + kv_stride]);
        if cs < worst_cs { worst_cs = cs; worst_pos = pos; }
    }
    let cs_gpu_ref = cossim(&gpu_dec, &ref_dec);
    let cs_ref_orig = cossim(&ref_dec, &keys);
    println!(
        "  gpu_turboquant_fp8_key_ult PAGED-PERPOS {label}: cossim(gpu,ref)={cs_gpu_ref:.6} cossim(ref,orig)={cs_ref_orig:.6} worst_pos={worst_pos} worst_cs={worst_cs:.6}"
    );
    (cs_gpu_ref, cs_ref_orig, worst_pos, worst_cs)
}

#[test]
fn fp8_key_flat_roundtrip_small() {
    let (cs_gpu_ref, cs_ref_orig) = run_flat(64, "flat-64");
    assert!(
        cs_gpu_ref >= COSSIM_GATE_REF,
        "FLAT cossim(gpu,ref)={cs_gpu_ref:.6} < {COSSIM_GATE_REF}",
    );
    // FP8 keys are faithful: the reference round-trip should track the original
    // very closely (8-bit, 3-mantissa). Informational lower bound.
    assert!(
        cs_ref_orig >= 0.995,
        "FLAT reference round-trip cossim(ref,orig)={cs_ref_orig:.6} unexpectedly low",
    );
}

#[test]
fn fp8_key_flat_roundtrip_multipage() {
    // 300 positions spans >1 page worth in the paged test; flat just exercises
    // a larger grid here.
    let (cs_gpu_ref, _) = run_flat(300, "flat-300");
    assert!(cs_gpu_ref >= COSSIM_GATE_REF, "FLAT-300 cossim(gpu,ref)={cs_gpu_ref:.6}");
}

#[test]
fn fp8_key_paged_roundtrip_one_page() {
    let (cs_gpu_ref, cs_ref_orig) = run_paged(100, "paged-100");
    assert!(
        cs_gpu_ref >= COSSIM_GATE_REF,
        "PAGED cossim(gpu,ref)={cs_gpu_ref:.6} < {COSSIM_GATE_REF}",
    );
    assert!(cs_ref_orig >= 0.995, "PAGED reference cossim(ref,orig)={cs_ref_orig:.6}");
}

#[test]
fn fp8_key_paged_roundtrip_multipage() {
    // 300 positions -> 3 pages (page_size=128), exercises block_table indirection
    // across page boundaries.
    let (cs_gpu_ref, _) = run_paged(300, "paged-300");
    assert!(cs_gpu_ref >= COSSIM_GATE_REF, "PAGED-300 cossim(gpu,ref)={cs_gpu_ref:.6}");
}

#[test]
fn fp8_key_paged_roundtrip_largectx() {
    // WL-11 regime: ~10K positions (~78 pages at PAGE_SIZE=128). Reproduction
    // probe for the k8v4 large-context quality failure — if the kernel
    // corrupts KV at scale (vs the 100/300-pos small tests), this catches it
    // with a deterministic cossim gate + a per-position scan to localize any
    // bad depth/page.
    let (cs_gpu_ref, cs_ref_orig, worst_pos, worst_cs) = run_paged_perpos(100000, "paged-100k");
    assert!(
        cs_gpu_ref >= COSSIM_GATE_REF,
        "PAGED-10K cossim(gpu,ref)={cs_gpu_ref:.6} < {COSSIM_GATE_REF} (worst pos={worst_pos} cs={worst_cs:.6})",
    );
    assert!(cs_ref_orig >= 0.995, "PAGED-10K reference cossim(ref,orig)={cs_ref_orig:.6}");
    // No single position may collapse — a localized bad page would show here.
    assert!(
        worst_cs >= 0.99,
        "PAGED-10K worst per-position cossim={worst_cs:.6} at pos={worst_pos} (localized corruption)",
    );
}

#[cfg(test)]
mod __laiath_dump {
    laiath_test_meta::dump_meta_test!();
}
