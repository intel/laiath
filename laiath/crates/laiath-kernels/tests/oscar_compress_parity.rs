// Copyright (C) 2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0

//! OSCAR INT2 compress kernel vs CPU-reference parity ULT (issue #528).
//!
//! Verifies the SYCL `laiath_oscar_compress` kernel produces the same packed
//! INT2 indices + (scale, zero) as the f64 CPU reference in
//! `laiath_model::reference::oscar`, and that the reconstruction cos-sim
//! against the original (pre-rotation) vector matches between paths.
//!
//! This is the decisive correctness gate for the compress side: it both
//! proves the kernel symbol is exported/linked AND that the kernel's
//! rotation-matmul + INT2-asym math matches the reference the whole feature
//! is validated against. (The end-to-end model-quality G0 still requires the
//! Qwen3.6-35B-A3B weights per #528; this test validates the kernel math
//! independent of any model.)
//!
//! Run:
//!   cargo test -p laiath-kernels --features sycl --release \
//!     --test oscar_compress_parity -- --nocapture --test-threads=1

#![cfg(feature = "sycl")]

use laiath_kernels::gpu::GpuDevice;
use laiath_kernels::oscar::{
    laiath_oscar_compress, laiath_oscar_compress_paged, laiath_oscar_decompress,
    laiath_oscar_decompress_paged, OSCAR_INT2_PACKED_BYTES,
};
use laiath_model::reference::oscar as ref_oscar;

fn bf16_to_f32(b: u16) -> f32 {
    f32::from_bits((b as u32) << 16)
}

const HEAD_DIM: usize = 256;

/// Both tests share the single GPU device/queue (`GpuDevice::init`). Running
/// them concurrently races on GPU state, so serialize via a process-wide lock —
/// makes the suite robust regardless of `--test-threads` (the TQ GPU ULTs rely
/// on the caller passing `--test-threads=1`; this guard removes that footgun).
static GPU_TEST_LOCK: std::sync::Mutex<()> = std::sync::Mutex::new(());

/// Deterministic orthogonal matrix via xorshift + Gram-Schmidt (no rand dep).
/// Returns row-major flat `[HEAD_DIM*HEAD_DIM]` f32 AND a `Vec<Vec<f64>>` view
/// for the reference.
fn orthogonal_rotation(seed: u64) -> (Vec<f32>, Vec<Vec<f64>>) {
    let mut s = seed.wrapping_mul(0x9E37_79B9_7F4A_7C15).wrapping_add(1);
    let mut next = || {
        s ^= s << 13;
        s ^= s >> 7;
        s ^= s << 17;
        ((s >> 11) as f64 / (1u64 << 53) as f64) * 2.0 - 1.0
    };
    let mut m: Vec<Vec<f64>> = (0..HEAD_DIM)
        .map(|_| (0..HEAD_DIM).map(|_| next()).collect())
        .collect();
    for i in 0..HEAD_DIM {
        for k in 0..i {
            let dot: f64 = (0..HEAD_DIM).map(|j| m[i][j] * m[k][j]).sum();
            for j in 0..HEAD_DIM {
                m[i][j] -= dot * m[k][j];
            }
        }
        let norm: f64 = (0..HEAD_DIM).map(|j| m[i][j] * m[i][j]).sum::<f64>().sqrt();
        for j in 0..HEAD_DIM {
            m[i][j] /= norm;
        }
    }
    let flat: Vec<f32> = m.iter().flat_map(|r| r.iter().map(|&x| x as f32)).collect();
    (flat, m)
}

/// Unpack one 64-byte INT2 vector (4 idx/byte) to 256 indices.
fn unpack_int2(packed: &[u8]) -> Vec<u8> {
    let mut out = Vec::with_capacity(HEAD_DIM);
    for &byte in &packed[..OSCAR_INT2_PACKED_BYTES] {
        out.push(byte & 0x3);
        out.push((byte >> 2) & 0x3);
        out.push((byte >> 4) & 0x3);
        out.push((byte >> 6) & 0x3);
    }
    out
}

fn f16_to_f32(h: u16) -> f32 {
    let sign = ((h >> 15) & 1) as u32;
    let exp = ((h >> 10) & 0x1f) as u32;
    let mant = (h & 0x3ff) as u32;
    let bits = if exp == 0 {
        if mant == 0 {
            sign << 31
        } else {
            // subnormal
            let mut e = -1i32;
            let mut m = mant;
            while m & 0x400 == 0 {
                m <<= 1;
                e -= 1;
            }
            m &= 0x3ff;
            ((sign << 31) | (((e + 127 + 15) as u32) << 23) | (m << 13)) as u32
        }
    } else if exp == 0x1f {
        (sign << 31) | 0x7f80_0000 | (mant << 13)
    } else {
        (sign << 31) | ((exp + 112) << 23) | (mant << 13)
    };
    f32::from_bits(bits)
}

#[test]
fn oscar_compress_matches_cpu_reference_single_head() {
    let _guard = GPU_TEST_LOCK.lock().unwrap_or_else(|e| e.into_inner());
    let gpu = GpuDevice::init().expect("GPU init");

    let n_positions = 8usize;
    let n_heads = 1usize;
    let kv_stride = n_heads * HEAD_DIM;

    // Deterministic source K: gaussian-ish, scaled like RMSNorm+RoPE output.
    let mut s = 0xDEAD_BEEFu64;
    let mut rng = || {
        s ^= s << 13;
        s ^= s >> 7;
        s ^= s << 17;
        ((s >> 11) as f64 / (1u64 << 53) as f64) * 2.0 - 1.0
    };
    let src: Vec<f32> = (0..n_positions * kv_stride)
        .map(|_| (rng() * 0.15) as f32)
        .collect();

    let (rot_flat, rot_ref) = orthogonal_rotation(7);

    // --- GPU path ---
    let d_src = gpu.alloc::<f32>(src.len()).unwrap();
    d_src.copy_from_host(&src).unwrap();
    let d_rot = gpu.alloc::<f32>(rot_flat.len()).unwrap();
    d_rot.copy_from_host(&rot_flat).unwrap();
    let d_packed = gpu.alloc::<u8>(n_positions * n_heads * OSCAR_INT2_PACKED_BYTES).unwrap();
    let d_scale = gpu.alloc::<u16>(n_positions * n_heads * 2).unwrap();

    let rc = unsafe {
        laiath_oscar_compress(
            d_src.as_ptr(),
            d_rot.as_ptr(),
            d_packed.as_mut_ptr(),
            d_scale.as_mut_ptr(),
            0,
            n_positions as i32,
            n_heads as i32,
            HEAD_DIM as i32,
            kv_stride as i32,
        )
    };
    assert_eq!(rc, 0, "oscar_compress kernel returned {rc}");

    let mut packed = vec![0u8; n_positions * n_heads * OSCAR_INT2_PACKED_BYTES];
    d_packed.copy_to_host(&mut packed).unwrap();
    let mut scale_raw = vec![0u16; n_positions * n_heads * 2];
    d_scale.copy_to_host(&mut scale_raw).unwrap();

    // --- Compare per (position, head) against the CPU reference ---
    let mut worst_cos = 1.0f64;
    for pos in 0..n_positions {
        let base = pos * kv_stride; // head 0
        let vec_f64: Vec<f64> = (0..HEAD_DIM).map(|i| src[base + i] as f64).collect();

        // Reference: rotate -> quantize indices + (scale, zero).
        let rotated = ref_oscar::apply_rotation_f64(&vec_f64, &rot_ref);
        let (ref_idx, ref_scale, ref_zero) = ref_oscar::quantize_int2_asym_indices(&rotated);

        // GPU: unpack indices + decode (scale, zero).
        let p0 = pos * OSCAR_INT2_PACKED_BYTES;
        let gpu_idx = unpack_int2(&packed[p0..p0 + OSCAR_INT2_PACKED_BYTES]);
        let gpu_scale = f16_to_f32(scale_raw[pos * 2]) as f64;
        let gpu_zero = f16_to_f32(scale_raw[pos * 2 + 1]) as f64;

        // (a) scale/zero agree within fp16 precision.
        assert!(
            (gpu_scale - ref_scale).abs() <= ref_scale.abs() * 1e-2 + 1e-6,
            "pos {pos}: scale mismatch gpu={gpu_scale} ref={ref_scale}"
        );
        assert!(
            (gpu_zero - ref_zero).abs() <= ref_zero.abs() * 1e-2 + 1e-2,
            "pos {pos}: zero mismatch gpu={gpu_zero} ref={ref_zero}"
        );

        // (b) Indices agree for the vast majority of elements (a handful may
        // differ by 1 at bin boundaries due to f32-vs-f64 rounding; cap at 2%).
        let mismatches = ref_idx
            .iter()
            .zip(gpu_idx.iter())
            .filter(|(a, b)| a != b)
            .count();
        assert!(
            mismatches <= HEAD_DIM / 50,
            "pos {pos}: {mismatches} index mismatches (>2%)"
        );

        // (c) Reconstruction cos-sim (original space) is high on both paths.
        let gpu_recon_rot = ref_oscar::dequantize_int2_asym(&gpu_idx, gpu_scale, gpu_zero);
        let gpu_recon = ref_oscar::apply_rotation_transpose_f64(&gpu_recon_rot, &rot_ref);
        let cos = ref_oscar::cosine_similarity(&vec_f64, &gpu_recon);
        worst_cos = worst_cos.min(cos);
    }

    println!("[oscar parity] worst reconstruction cos-sim over {n_positions} vecs = {worst_cos:.4}");
    // INT2 is lossy; on gaussian-ish data with an orthogonal rotation the
    // reconstruction should still hold a clear majority of the signal.
    assert!(worst_cos > 0.5, "worst cos-sim {worst_cos} below floor");

    // --- Full GPU roundtrip: decompress the packed K back to bf16, compare to
    // the CPU reference oscar_roundtrip_f64 (rotate->INT2->unrotate). This
    // exercises laiath_oscar_decompress and proves the inverse-rotation matmul. ---
    let d_scratch = gpu.alloc::<u16>(n_positions * n_heads * HEAD_DIM).unwrap();
    let rc = unsafe {
        laiath_oscar_decompress(
            d_packed.as_ptr(),
            d_scale.as_ptr(),
            d_rot.as_ptr(),
            d_scratch.as_mut_ptr(),
            0,
            n_positions as i32,
            n_heads as i32,
            HEAD_DIM as i32,
        )
    };
    assert_eq!(rc, 0, "oscar_decompress kernel returned {rc}");
    let mut scratch = vec![0u16; n_positions * n_heads * HEAD_DIM];
    d_scratch.copy_to_host(&mut scratch).unwrap();

    let mut worst_rt_cos = 1.0f64;
    for pos in 0..n_positions {
        let base = pos * kv_stride;
        let orig: Vec<f64> = (0..HEAD_DIM).map(|i| src[base + i] as f64).collect();
        // GPU decompressed (bf16 -> f32 -> f64), original space.
        let gpu_recon: Vec<f64> = (0..HEAD_DIM)
            .map(|i| bf16_to_f32(scratch[base + i]) as f64)
            .collect();
        // CPU reference full roundtrip in original space.
        let cpu_recon = ref_oscar::oscar_roundtrip_f64(&orig, &rot_ref);
        // GPU decompress must agree with the CPU roundtrip (both are
        // rotate->INT2->unrotate); allow bf16 output rounding slack.
        let cos_gpu_vs_cpu = ref_oscar::cosine_similarity(&gpu_recon, &cpu_recon);
        worst_rt_cos = worst_rt_cos.min(cos_gpu_vs_cpu);
    }
    println!("[oscar parity] worst GPU-decompress vs CPU-roundtrip cos-sim = {worst_rt_cos:.5}");
    assert!(
        worst_rt_cos > 0.99,
        "GPU decompress diverges from CPU reference roundtrip: {worst_rt_cos}"
    );
}

/// Concern #2 (engine wiring): paged compress->decompress round-trip through a
/// NON-TRIVIAL block table. Proves OSCAR writes/reads the same physical slots
/// the radix tree + scheduler hand it — the block-table indexing math, which
/// the flat parity test does NOT exercise. Model-free: synthetic dims + GPU.
#[test]
fn oscar_paged_roundtrip_through_block_table() {
    let _guard = GPU_TEST_LOCK.lock().unwrap_or_else(|e| e.into_inner());
    let gpu = GpuDevice::init().expect("GPU init");

    let n_heads = 2usize;
    let head_dim = HEAD_DIM;
    let kv_stride = n_heads * head_dim;
    let page_size = 16usize;
    let total_blocks = 8usize;
    // Non-identity block table: logical page p -> physical block (reversed),
    // so a bug that ignores the table (writes physical==logical) is caught.
    let n_pages = 4usize; // covers pos 0..64
    let block_table: Vec<i32> = (0..n_pages).map(|p| (n_pages - 1 - p) as i32).collect();

    let (rot_flat, rot_ref) = orthogonal_rotation(13);
    let d_rot = gpu.alloc::<f32>(rot_flat.len()).unwrap();
    d_rot.copy_from_host(&rot_flat).unwrap();

    // Pools sized [total_blocks * page_size, n_heads, ...].
    let pool_rows = total_blocks * page_size;
    let d_packed = gpu.alloc::<u8>(pool_rows * n_heads * OSCAR_INT2_PACKED_BYTES).unwrap();
    let d_scale = gpu.alloc::<u16>(pool_rows * n_heads * 2).unwrap();
    // Zero-init so unwritten slots are distinguishable.
    d_packed.copy_from_host(&vec![0u8; pool_rows * n_heads * OSCAR_INT2_PACKED_BYTES]).unwrap();

    // Write positions 0..40 (spans pages 0,1,2) one at a time (decode shape).
    let n_written = 40usize;
    let d_blk = gpu.alloc::<i32>(block_table.len()).unwrap();
    d_blk.copy_from_host(&block_table).unwrap();

    let mut s = 0xABCD_1234u64;
    let mut rng = || {
        s ^= s << 13; s ^= s >> 7; s ^= s << 17;
        ((s >> 11) as f64 / (1u64 << 53) as f64) * 2.0 - 1.0
    };
    // Keep the host-side original per pos for the reference comparison.
    let mut orig_by_pos: Vec<Vec<f32>> = Vec::new();
    for pos in 0..n_written {
        let row: Vec<f32> = (0..kv_stride).map(|_| (rng() * 0.15) as f32).collect();
        orig_by_pos.push(row.clone());
        let d_src = gpu.alloc::<f32>(kv_stride).unwrap();
        d_src.copy_from_host(&row).unwrap();
        let rc = unsafe {
            laiath_oscar_compress_paged(
                d_src.as_ptr(), d_rot.as_ptr(),
                d_packed.as_mut_ptr(), d_scale.as_mut_ptr(), d_blk.as_ptr(),
                page_size as i32, pos as i32, n_heads as i32, head_dim as i32, kv_stride as i32,
            )
        };
        assert_eq!(rc, 0, "paged compress pos {pos} returned {rc}");
    }

    // Decompress range [0, n_written) to contiguous bf16 scratch.
    let d_scratch = gpu.alloc::<u16>(n_written * n_heads * head_dim).unwrap();
    let rc = unsafe {
        laiath_oscar_decompress_paged(
            d_packed.as_ptr(), d_scale.as_ptr(), d_blk.as_ptr(), d_rot.as_ptr(),
            d_scratch.as_mut_ptr(),
            page_size as i32, 0, n_written as i32, n_heads as i32, head_dim as i32,
        )
    };
    assert_eq!(rc, 0, "paged decompress returned {rc}");
    let mut scratch = vec![0u16; n_written * n_heads * head_dim];
    d_scratch.copy_to_host(&mut scratch).unwrap();

    // Compare each (pos, head) against the CPU reference roundtrip. If the
    // block-table indirection were wrong, positions would be cross-wired and
    // cos-sim would collapse for most of them.
    let mut worst = 1.0f64;
    for pos in 0..n_written {
        for head in 0..n_heads {
            let orig: Vec<f64> = (0..head_dim)
                .map(|i| orig_by_pos[pos][head * head_dim + i] as f64)
                .collect();
            let cpu = ref_oscar::oscar_roundtrip_f64(&orig, &rot_ref);
            let gpu_recon: Vec<f64> = (0..head_dim)
                .map(|i| bf16_to_f32(scratch[(pos * n_heads + head) * head_dim + i]) as f64)
                .collect();
            worst = worst.min(ref_oscar::cosine_similarity(&cpu, &gpu_recon));
        }
    }
    println!("[oscar paged] worst paged-roundtrip vs CPU-reference cos-sim = {worst:.5}");
    assert!(worst > 0.99, "paged block-table roundtrip diverges: {worst} (indexing bug?)");
}

#[cfg(test)]
mod __laiath_dump {
    laiath_test_meta::dump_meta_test!();
}
