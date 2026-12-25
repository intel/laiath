// Copyright (C) 2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0

//! OSCAR paged pool integration test (#528): verifies that the engine-side
//! `SharedKvBackingOscar` pool's per-layer sizing + layout align with the
//! `laiath_oscar_compress_paged` / `_decompress_paged` kernel indexing
//! (`physical_row = block_table[pos/page_size]*page_size + slot`, then
//! `pool + (physical_row*n_heads + head)*64`).
//!
//! The kernel math itself is covered by the laiath-kernels ULT
//! `oscar_paged_roundtrip_through_block_table` (synthetic buffers). THIS test
//! drives the SAME kernels through the actual `SharedKvBackingOscar::alloc`
//! pool + scale buffers — catching any pool size/stride mismatch the synthetic
//! test cannot. Compress N positions through a NON-identity (reversed) block
//! table, decompress the range, compare to the CPU-reference OSCAR roundtrip.
//!
//! Run:
//!   cargo test -p laiath-engine-base --features sycl --release \
//!     --test oscar_paged_pool_test -- --nocapture --test-threads=1

#![cfg(feature = "sycl")]

use laiath_engine_base::model::shared_kv_backing::SharedKvBackingOscar;
use laiath_kernels::gpu::GpuDevice;
use laiath_kernels::oscar::{laiath_oscar_compress_paged, laiath_oscar_decompress_paged};
use laiath_model::reference::oscar as ref_oscar;

const HEAD_DIM: usize = 256;

fn bf16_to_f32(b: u16) -> f32 {
    f32::from_bits((b as u32) << 16)
}

/// Deterministic orthogonal matrix via xorshift + Gram-Schmidt (no rand dep).
fn orthogonal_rotation(seed: u64) -> (Vec<f32>, Vec<Vec<f64>>) {
    let mut s = seed.wrapping_mul(0x9E37_79B9_7F4A_7C15).wrapping_add(1);
    let mut next = || {
        s ^= s << 13; s ^= s >> 7; s ^= s << 17;
        ((s >> 11) as f64 / (1u64 << 53) as f64) * 2.0 - 1.0
    };
    let mut m: Vec<Vec<f64>> = (0..HEAD_DIM).map(|_| (0..HEAD_DIM).map(|_| next()).collect()).collect();
    for i in 0..HEAD_DIM {
        for k in 0..i {
            let dot: f64 = (0..HEAD_DIM).map(|j| m[i][j] * m[k][j]).sum();
            for j in 0..HEAD_DIM { m[i][j] -= dot * m[k][j]; }
        }
        let norm: f64 = (0..HEAD_DIM).map(|j| m[i][j] * m[i][j]).sum::<f64>().sqrt();
        for j in 0..HEAD_DIM { m[i][j] /= norm; }
    }
    let flat: Vec<f32> = m.iter().flat_map(|r| r.iter().map(|&x| x as f32)).collect();
    (flat, m)
}

#[test]
fn oscar_paged_pool_roundtrip() {
    let gpu = GpuDevice::init().expect("GPU init");

    let n_kv_heads = 2usize;
    let head_dim = HEAD_DIM;
    let kv_stride = n_kv_heads * head_dim;
    let page_size = 16usize;
    let total_blocks = 8usize;
    let num_layers = 2usize;
    let fa_idx = 1usize; // exercise a non-zero layer rank

    // Engine-side pool — the thing under test.
    let pool = SharedKvBackingOscar::alloc(
        &gpu, num_layers, total_blocks, page_size, n_kv_heads, head_dim,
    ).expect("SharedKvBackingOscar::alloc");

    // Reversed block table: logical page p -> physical block (n_pages-1-p), so
    // a bug that ignores the table (physical==logical) is caught.
    let n_pages = 4usize; // covers pos 0..64
    let block_table: Vec<i32> = (0..n_pages).map(|p| (n_pages - 1 - p) as i32).collect();
    let d_blk = gpu.alloc::<i32>(block_table.len()).unwrap();
    d_blk.copy_from_host(&block_table).unwrap();

    let (rot_flat, rot_ref) = orthogonal_rotation(0x528);
    let d_rot = gpu.alloc::<f32>(rot_flat.len()).unwrap();
    d_rot.copy_from_host(&rot_flat).unwrap();

    let n_written = 40usize; // spans pages 0,1,2
    let mut s = 0xC0FFEEu64;
    let mut rng = || { s ^= s << 13; s ^= s >> 7; s ^= s << 17;
        ((s >> 11) as f64 / (1u64 << 53) as f64) * 2.0 - 1.0 };
    let mut orig_by_pos: Vec<Vec<f32>> = Vec::new();

    for pos in 0..n_written {
        let row: Vec<f32> = (0..kv_stride).map(|_| (rng() * 0.15) as f32).collect();
        orig_by_pos.push(row.clone());
        let d_src = gpu.alloc::<f32>(kv_stride).unwrap();
        d_src.copy_from_host(&row).unwrap();
        let rc = unsafe {
            laiath_oscar_compress_paged(
                d_src.as_ptr(), d_rot.as_ptr(),
                pool.k_mut_ptr(fa_idx), pool.k_scale_mut_ptr(fa_idx), d_blk.as_ptr(),
                page_size as i32, pos as i32, n_kv_heads as i32, head_dim as i32, kv_stride as i32,
            )
        };
        assert_eq!(rc, 0, "paged compress into pool failed at pos {pos}");
    }

    // Decompress [0, n_written) to contiguous bf16 scratch.
    let d_scratch = gpu.alloc::<u16>(n_written * kv_stride).unwrap();
    let rc = unsafe {
        laiath_oscar_decompress_paged(
            pool.k_ptr(fa_idx), pool.k_scale_ptr(fa_idx), d_blk.as_ptr(),
            d_rot.as_ptr(), d_scratch.as_mut_ptr(),
            page_size as i32, 0, n_written as i32, n_kv_heads as i32, head_dim as i32,
        )
    };
    assert_eq!(rc, 0, "paged decompress from pool failed");
    let mut scratch = vec![0u16; n_written * kv_stride];
    d_scratch.copy_to_host(&mut scratch).unwrap();

    // Each (pos, head) must match the CPU-reference OSCAR roundtrip.
    let mut worst = 1.0f64;
    for pos in 0..n_written {
        for head in 0..n_kv_heads {
            let orig: Vec<f64> = (0..head_dim)
                .map(|i| orig_by_pos[pos][head * head_dim + i] as f64).collect();
            let cpu = ref_oscar::oscar_roundtrip_f64(&orig, &rot_ref);
            let gpu_recon: Vec<f64> = (0..head_dim)
                .map(|i| bf16_to_f32(scratch[(pos * n_kv_heads + head) * head_dim + i]) as f64)
                .collect();
            worst = worst.min(ref_oscar::cosine_similarity(&cpu, &gpu_recon));
        }
    }
    println!("[oscar paged pool] worst cos-sim vs CPU reference = {worst:.5}");
    assert!(worst > 0.99, "paged pool roundtrip diverges: {worst} (pool sizing/indexing bug?)");
}

#[cfg(test)]
mod __laiath_dump {
    laiath_test_meta::dump_meta_test!();
}
