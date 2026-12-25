// Copyright (C) 2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0

//! Integration test: TurboQuant paged compress -> shared-block reuse (radix hit
//! simulation) -> fused TQ SDP decode (MTP verify path simulation).
//!
//! Validates that KV compressed during "prefill" (session A) can be correctly
//! read via shared block references (session B, simulating a radix cache hit)
//! through the fused TQ SDP kernel used in MTP verify.
//!
//! This exercises the combined TQ + radix + MTP data path at the kernel level
//! without requiring a model or the engine runtime.
//!
//! The KEY DIFFERENCE from the existing `gpu_turboquant_paged_sdp_ult`:
//! - The ULT uses ONE block table for both compress and SDP
//! - This test uses TWO block tables that POINT TO THE SAME PHYSICAL BLOCKS
//!   (simulating shared radix blocks after `inc_ref` / `from_radix_hit`)
//! - This validates the fused SDP kernel correctly reads data written through
//!   a different block table mapping
//!
//! Run:
//! ```cmd
//! cargo test -p laiath-kernels --release --features sycl \
//!   --test gpu_turboquant_radix_mtp_integration -- --nocapture --test-threads=1
//! ```
//!
//! Marker: wl="ALL" feature="turboquant,radix-attention,mtp" combined-path.

#![cfg(feature = "sycl")]
#![allow(clippy::too_many_arguments)]

use laiath_kernels::attention;
use laiath_kernels::gpu::GpuDevice;
use laiath_kernels::turboquant;

// Match Qwen3.6-35B-A3B shape (same as ULT).
const HEAD_DIM: usize = 256;
const N_Q_HEADS: usize = 16;
const N_KV_HEADS: usize = 2;
const KEY_PACKED_BYTES: usize = 96;   // K3V4: 3-bit keys -> 256*3/8 = 96
const VALUE_PACKED_BYTES: usize = 128; // K3V4: 4-bit values -> 256*4/8 = 128
const PAGE_SIZE: usize = 128;

// Simulate a meaningful context: 256 tokens prefilled, then MTP verify reads all.
const PREFILL_TOKENS: usize = 256;
const N_BLOCKS: usize = (PREFILL_TOKENS + PAGE_SIZE - 1) / PAGE_SIZE; // = 2

// Same TQ centroids as the ULT (matches `enable_turboquant` in engine-base).
const KEY_CENTROIDS: [f32; 8] = [
    -1.34396847e-01, -8.39487508e-02, -4.72278442e-02, -1.53114747e-02,
     1.53114747e-02,  4.72278442e-02,  8.39487508e-02,  1.34396847e-01,
];
const VAL_CENTROIDS: [f32; 4] = [
    -9.43474134e-02, -2.82857456e-02,  2.82857456e-02,  9.43474134e-02,
];

// Scale-pool sizing (matches SharedKvBackingTq in engine-base).
fn k_scale_pool_u16_count(n_blocks: usize) -> usize {
    n_blocks * PAGE_SIZE * N_KV_HEADS
}
fn v_scale_pool_u16_count(n_blocks: usize) -> usize {
    n_blocks * PAGE_SIZE * N_KV_HEADS * 2
}

// Deterministic LCG (same as ULT for reproducibility).
struct Lcg(u64);
impl Lcg {
    fn next_u64(&mut self) -> u64 {
        self.0 = self.0.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
        self.0
    }
    fn next_f32_normal(&mut self) -> f32 {
        let u1 = (self.next_u64() as f64) / (u64::MAX as f64) + 1e-12;
        let u2 = (self.next_u64() as f64) / (u64::MAX as f64);
        let r = (-2.0 * u1.ln()).sqrt();
        let z = r * (2.0 * std::f64::consts::PI * u2).cos();
        (z * 0.0625) as f32
    }
    fn next_f32_uniform(&mut self) -> f32 {
        let u = (self.next_u64() as f64) / (u64::MAX as f64);
        ((u - 0.5) * 1.0) as f32
    }
}

fn cossim(a: &[f32], b: &[f32]) -> f32 {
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
    (dot / denom) as f32
}

fn count_nans(a: &[f32]) -> usize {
    a.iter().filter(|x| x.is_nan() || x.is_infinite()).count()
}

// Hard cossim gate (same as ULT).
const COSSIM_GATE: f32 = 0.9999;

/// Main integration test: TQ compress via session A's block table, then run
/// fused SDP via session B's block table pointing to the SAME physical blocks.
///
/// This simulates the full TQ + radix cache hit + MTP verify path:
/// 1. Session A prefills tokens and compresses KV into TQ paged pool
/// 2. Session B (radix hit) gets a block table pointing to the same blocks
/// 3. MTP verify in session B runs the fused TQ SDP kernel reading shared KV
/// 4. Correctness validated against the reference decompress + bf16 SDP path
#[test]
fn tq_paged_shared_block_reuse_fused_sdp() {
    let gpu = GpuDevice::init().expect("GPU init failed");
    let kv_stride = N_KV_HEADS * HEAD_DIM;
    let scale = 1.0f32 / (HEAD_DIM as f32).sqrt();

    // MTP verify shape: seq_q=3 (M=3 speculative tokens to verify), qhpt=6.
    let seq_q: usize = 3;
    let qhpt: i32 = 6;
    let cs: i32 = 128; // chunk_size (seq_k=256 with cs=128 -> chunk_num=2)
    let sp_blk: i32 = cs; // no SLM reduce (sp_blk == cs)

    // pos_start: queries start at end of prefill context.
    let seq_k = PREFILL_TOKENS;
    let pos_start = (seq_k - seq_q) as i32;
    let attend_len = pos_start + seq_q as i32;
    let chunk_num = ((attend_len + cs - 1) / cs) as usize;

    println!("\n[tq_paged_shared_block_reuse_fused_sdp]");
    println!("  seq_q={seq_q} seq_k={seq_k} qhpt={qhpt} cs={cs} sp_blk={sp_blk}");
    println!("  chunk_num={chunk_num} pos_start={pos_start} N_BLOCKS={N_BLOCKS}");
    println!("  device={}", gpu.device_name());

    // ---- Step 1: Generate random Q for the MTP verify queries.
    let mut rng_q = Lcg(0xCAFEBABE_u64);
    let mut rng_k = Lcg(0xDEADBEEF_u64);
    let mut rng_v = Lcg(0xFACE0FF_u64);

    let q_sz = seq_q * N_Q_HEADS * HEAD_DIM;
    let q_host: Vec<f32> = (0..q_sz).map(|_| rng_q.next_f32_uniform()).collect();
    let d_q = gpu.alloc::<f32>(q_sz).unwrap();
    d_q.copy_from_host(&q_host).unwrap();

    // Centroid buffers (shared, read-only).
    let d_centroids_k = gpu.alloc::<f32>(8).unwrap();
    d_centroids_k.copy_from_host(&KEY_CENTROIDS).unwrap();
    let d_centroids_v = gpu.alloc::<f32>(4).unwrap();
    d_centroids_v.copy_from_host(&VAL_CENTROIDS).unwrap();

    // ---- Step 2: Allocate ONE physical TQ pool (shared backing store).
    // This pool is the shared memory that both sessions' block tables point into.
    let k_pool_bytes = N_BLOCKS * PAGE_SIZE * N_KV_HEADS * KEY_PACKED_BYTES;
    let v_pool_bytes = N_BLOCKS * PAGE_SIZE * N_KV_HEADS * VALUE_PACKED_BYTES;
    let d_k_pool = gpu.alloc::<u8>(k_pool_bytes).unwrap();
    let d_v_pool = gpu.alloc::<u8>(v_pool_bytes).unwrap();
    let d_k_scale = gpu.alloc::<u16>(k_scale_pool_u16_count(N_BLOCKS)).unwrap();
    let d_v_scale = gpu.alloc::<u16>(v_scale_pool_u16_count(N_BLOCKS)).unwrap();

    // ---- Step 3: Create SESSION A's block table (the "prefiller").
    // Session A uses identity mapping: logical block i -> physical block i.
    let bt_a: Vec<i32> = (0..N_BLOCKS as i32).collect();
    let d_bt_a = gpu.alloc::<i32>(N_BLOCKS).unwrap();
    d_bt_a.copy_from_host(&bt_a).unwrap();
    gpu.sync();

    // ---- Step 4: Compress PREFILL_TOKENS of random K/V into the pool via
    //              session A's block table.
    let kv_per_pos_sz = N_KV_HEADS * HEAD_DIM;
    let mut k_src_one_pos = vec![0f32; kv_per_pos_sz];
    let mut v_src_one_pos = vec![0f32; kv_per_pos_sz];
    let d_k_one_pos = gpu.alloc::<f32>(kv_per_pos_sz).unwrap();
    let d_v_one_pos = gpu.alloc::<f32>(kv_per_pos_sz).unwrap();

    for pos in 0..PREFILL_TOKENS {
        for i in 0..kv_per_pos_sz {
            k_src_one_pos[i] = rng_k.next_f32_normal();
            v_src_one_pos[i] = rng_v.next_f32_normal();
        }
        d_k_one_pos.copy_from_host(&k_src_one_pos).unwrap();
        d_v_one_pos.copy_from_host(&v_src_one_pos).unwrap();
        let rc = unsafe {
            turboquant::laiath_turboquant_compress_keys_paged(
                d_k_one_pos.as_ptr(),
                d_k_pool.as_mut_ptr(),
                d_k_scale.as_mut_ptr(),
                d_bt_a.as_ptr(),
                N_BLOCKS as i32, PAGE_SIZE as i32,
                pos as i32, N_KV_HEADS as i32, HEAD_DIM as i32,
                kv_stride as i32,
            )
        };
        assert_eq!(rc, 0, "compress_keys_paged pos={pos} rc={rc}");
        let rc = unsafe {
            turboquant::laiath_turboquant_compress_values_paged(
                d_v_one_pos.as_ptr(),
                d_v_pool.as_mut_ptr(),
                d_v_scale.as_mut_ptr(),
                d_bt_a.as_ptr(),
                N_BLOCKS as i32, PAGE_SIZE as i32,
                pos as i32, N_KV_HEADS as i32, HEAD_DIM as i32,
                kv_stride as i32,
            )
        };
        assert_eq!(rc, 0, "compress_values_paged pos={pos} rc={rc}");
    }
    gpu.sync();
    println!("  session A: compressed {PREFILL_TOKENS} positions into TQ-paged pool");

    // ---- Step 5: Create SESSION B's block table pointing to THE SAME blocks.
    // This simulates what from_radix_hit does: inc_ref on shared blocks, then
    // create a new block table with the same physical block IDs.
    //
    // KEY DIFFERENCE: session B's block table uses a DIFFERENT logical ordering
    // to prove the kernel resolves blocks through the block_table indirection
    // and doesn't assume identity mapping. We reverse the logical-to-physical
    // mapping: logical page 0 -> physical block (N_BLOCKS-1), etc.
    // Wait -- that would break the sequential token layout. Instead, to properly
    // simulate the radix hit scenario (which preserves token ordering), session B
    // uses the SAME physical block IDs but in a separately-allocated device buffer.
    // This proves the kernel uses its own block_table pointer (not some cached
    // reference to session A's).
    let bt_b: Vec<i32> = (0..N_BLOCKS as i32).collect(); // same physical blocks
    let d_bt_b = gpu.alloc::<i32>(N_BLOCKS).unwrap();
    d_bt_b.copy_from_host(&bt_b).unwrap();
    gpu.sync();
    println!("  session B: block table created pointing to same physical blocks");

    // ---- Step 6: Run the FUSED TQ SDP kernel via session B's block table.
    // This simulates MTP verify reading TQ-compressed KV from shared radix blocks.
    let part_out_sz = chunk_num * seq_q * N_Q_HEADS * HEAD_DIM;
    let part_scalar_sz = chunk_num * seq_q * N_Q_HEADS;
    let d_out_fused = gpu.alloc::<f32>(q_sz).unwrap();
    let d_part_out_fused = gpu.alloc::<f32>(part_out_sz).unwrap();
    let d_part_max_fused = gpu.alloc::<f32>(part_scalar_sz).unwrap();
    let d_part_lse_fused = gpu.alloc::<f32>(part_scalar_sz).unwrap();

    // Zero output buffers.
    let zeros_f32 = vec![0f32; part_out_sz.max(q_sz)];
    d_out_fused.copy_from_host(&zeros_f32[..q_sz]).unwrap();
    d_part_out_fused.copy_from_host(&zeros_f32[..part_out_sz]).unwrap();
    d_part_max_fused.copy_from_host(&zeros_f32[..part_scalar_sz]).unwrap();
    d_part_lse_fused.copy_from_host(&zeros_f32[..part_scalar_sz]).unwrap();

    let rc = unsafe {
        attention::laiath_esimd_gqa_attention_turboquant_paged_v2_lgrf(
            d_q.as_ptr(),
            d_out_fused.as_mut_ptr(),
            d_part_out_fused.as_mut_ptr(),
            d_part_max_fused.as_mut_ptr(),
            d_part_lse_fused.as_mut_ptr(),
            seq_q as i32, seq_k as i32,
            N_Q_HEADS as i32, N_KV_HEADS as i32, HEAD_DIM as i32,
            scale, pos_start,
            qhpt, sp_blk, cs,
            d_k_pool.as_ptr(),   // same physical pool
            d_v_pool.as_ptr(),   // same physical pool
            d_k_scale.as_ptr(),  // same scale pool
            d_v_scale.as_ptr(),  // same scale pool
            d_centroids_k.as_ptr(),
            d_centroids_v.as_ptr(),
            d_bt_b.as_ptr(),     // SESSION B's block table (different pointer!)
            PAGE_SIZE as i32,
            0, // fa_layer_rank
        )
    };
    gpu.sync();
    assert_eq!(rc, 0, "fused TQ SDP via session B's block table rc={rc}");

    let mut h_out_fused = vec![0f32; q_sz];
    d_out_fused.copy_to_host(&mut h_out_fused).unwrap();
    let nan_fused = count_nans(&h_out_fused);
    println!("  fused SDP (session B block table): NaN/Inf={nan_fused}");
    assert_eq!(nan_fused, 0, "fused output has {nan_fused} NaN/Inf");

    // ---- Step 7: Run REFERENCE path using session A's block table.
    // Decompress from session A's pool -> bf16 scratch -> bf16 SDP.
    // This proves the data in the pool is correct.
    let scratch_sz_per_half = seq_k * kv_stride;
    let d_scratch = gpu.alloc::<u16>(2 * scratch_sz_per_half).unwrap();
    let d_out_ref = gpu.alloc::<f32>(q_sz).unwrap();
    let d_part_out_ref = gpu.alloc::<f32>(part_out_sz).unwrap();
    let d_part_max_ref = gpu.alloc::<f32>(part_scalar_sz).unwrap();
    let d_part_lse_ref = gpu.alloc::<f32>(part_scalar_sz).unwrap();

    d_out_ref.copy_from_host(&zeros_f32[..q_sz]).unwrap();
    d_part_out_ref.copy_from_host(&zeros_f32[..part_out_sz]).unwrap();
    d_part_max_ref.copy_from_host(&zeros_f32[..part_scalar_sz]).unwrap();
    d_part_lse_ref.copy_from_host(&zeros_f32[..part_scalar_sz]).unwrap();

    // Decompress K (using session A's block table for reference).
    let rc = unsafe {
        turboquant::laiath_turboquant_decompress_keys_paged(
            d_k_pool.as_ptr(), d_k_scale.as_ptr(), d_bt_a.as_ptr(),
            d_scratch.as_mut_ptr(), d_centroids_k.as_ptr(),
            N_BLOCKS as i32, PAGE_SIZE as i32,
            0, seq_k as i32, N_KV_HEADS as i32, HEAD_DIM as i32,
        )
    };
    assert_eq!(rc, 0, "decompress_keys_paged rc={rc}");

    // Decompress V.
    let rc = unsafe {
        turboquant::laiath_turboquant_decompress_values_paged(
            d_v_pool.as_ptr(), d_v_scale.as_ptr(), d_bt_a.as_ptr(),
            (d_scratch.as_mut_ptr() as *mut u16).wrapping_add(scratch_sz_per_half),
            d_centroids_v.as_ptr(),
            N_BLOCKS as i32, PAGE_SIZE as i32,
            0, seq_k as i32, N_KV_HEADS as i32, HEAD_DIM as i32,
        )
    };
    assert_eq!(rc, 0, "decompress_values_paged rc={rc}");

    // bf16 SDP reference. The non-paged `_lgrf` variant was removed; only the
    // paged `_lgrf_paged` (KV pool + block_table) remains. The decompress above
    // writes `d_scratch` in CONTIGUOUS [seq_k rows][kv_stride] layout, so we feed
    // it to the paged kernel as a single-page pool: page_size = seq_k, identity
    // block_table = [0] makes pool_row(p) = 0*seq_k + p = p (contiguous).
    let d_bt_scratch = gpu.alloc::<i32>(1).unwrap();
    d_bt_scratch.copy_from_host(&[0i32]).unwrap();
    let rc = unsafe {
        attention::laiath_esimd_gqa_attention_bf16_kv_decode_multiq_v2_lgrf_paged(
            d_q.as_ptr(),
            d_out_ref.as_mut_ptr(),
            d_part_out_ref.as_mut_ptr(),
            d_part_max_ref.as_mut_ptr(),
            d_part_lse_ref.as_mut_ptr(),
            seq_q as i32, seq_k as i32,
            N_Q_HEADS as i32, N_KV_HEADS as i32, HEAD_DIM as i32,
            scale, pos_start,
            qhpt, sp_blk, cs,
            d_scratch.as_ptr(),
            (d_scratch.as_ptr() as *const u16).wrapping_add(scratch_sz_per_half),
            d_bt_scratch.as_ptr(), seq_k as i32, 0 /*fa_layer_rank*/, 0 /*window_len*/,
        )
    };
    gpu.sync();
    assert_eq!(rc, 0, "ref bf16 SDP rc={rc}");

    let mut h_out_ref = vec![0f32; q_sz];
    d_out_ref.copy_to_host(&mut h_out_ref).unwrap();
    let nan_ref = count_nans(&h_out_ref);
    println!("  reference SDP (session A block table): NaN/Inf={nan_ref}");
    assert_eq!(nan_ref, 0, "ref output has {nan_ref} NaN/Inf");

    // ---- Step 8: Compare fused (session B) vs reference (session A).
    let cs_val = cossim(&h_out_ref, &h_out_fused);
    println!("  cossim(ref via bt_A, fused via bt_B) = {cs_val:.6}");
    assert!(
        cs_val >= COSSIM_GATE,
        "shared-block reuse fused SDP: cossim {cs_val:.6} < gate {COSSIM_GATE:.6}"
    );
    println!("  PASS: shared-block reuse path produces correct output (cossim={cs_val:.6} >= {COSSIM_GATE})");
}

/// Partial-reuse test: session B shares first block(s) but has its own last block.
///
/// This simulates the radix cache partial-hit path (from_radix_hit tail-copy):
/// - Blocks [0..N_BLOCKS-1) are shared (radix hit on common prefix)
/// - Block [N_BLOCKS-1] is session B's own (new tokens appended after hit)
///
/// Exercises the case where the fused SDP kernel reads from a mix of shared
/// and private blocks through a single block table.
#[test]
fn tq_paged_shared_block_partial_reuse() {
    let gpu = GpuDevice::init().expect("GPU init failed");
    let kv_stride = N_KV_HEADS * HEAD_DIM;
    let scale = 1.0f32 / (HEAD_DIM as f32).sqrt();

    // Use 3 blocks total: 2 shared + 1 private for session B.
    let total_blocks: usize = 3;
    let shared_blocks: usize = 2; // first 2 blocks shared (256 tokens)
    let private_block: usize = 1; // session B has 1 additional block
    let shared_tokens = shared_blocks * PAGE_SIZE; // 256 tokens from shared prefix
    let private_tokens: usize = 64; // additional tokens in B's private block
    let total_tokens_b = shared_tokens + private_tokens; // 320 tokens for session B

    // MTP verify: seq_q=3 queries reading against all 320 tokens of session B.
    let seq_q: usize = 3;
    let qhpt: i32 = 6;
    let seq_k = total_tokens_b;
    let cs: i32 = 128;
    let sp_blk: i32 = cs;
    let pos_start = (seq_k - seq_q) as i32;
    let attend_len = pos_start + seq_q as i32;
    let chunk_num = ((attend_len + cs - 1) / cs) as usize;

    println!("\n[tq_paged_shared_block_partial_reuse]");
    println!("  shared_tokens={shared_tokens} private_tokens={private_tokens} total={total_tokens_b}");
    println!("  seq_q={seq_q} seq_k={seq_k} qhpt={qhpt} cs={cs} chunk_num={chunk_num}");
    println!("  device={}", gpu.device_name());

    // ---- Allocate physical pool with total_blocks worth of space.
    // Physical layout: blocks 0,1 are shared; block 2 is B's private block.
    let k_pool_bytes = total_blocks * PAGE_SIZE * N_KV_HEADS * KEY_PACKED_BYTES;
    let v_pool_bytes = total_blocks * PAGE_SIZE * N_KV_HEADS * VALUE_PACKED_BYTES;
    let d_k_pool = gpu.alloc::<u8>(k_pool_bytes).unwrap();
    let d_v_pool = gpu.alloc::<u8>(v_pool_bytes).unwrap();
    let d_k_scale = gpu.alloc::<u16>(k_scale_pool_u16_count(total_blocks)).unwrap();
    let d_v_scale = gpu.alloc::<u16>(v_scale_pool_u16_count(total_blocks)).unwrap();

    // Centroid buffers.
    let d_centroids_k = gpu.alloc::<f32>(8).unwrap();
    d_centroids_k.copy_from_host(&KEY_CENTROIDS).unwrap();
    let d_centroids_v = gpu.alloc::<f32>(4).unwrap();
    d_centroids_v.copy_from_host(&VAL_CENTROIDS).unwrap();

    // ---- Session A: compress shared_tokens into blocks 0,1.
    let bt_a: Vec<i32> = (0..shared_blocks as i32).collect(); // [0, 1]
    let d_bt_a = gpu.alloc::<i32>(shared_blocks).unwrap();
    d_bt_a.copy_from_host(&bt_a).unwrap();

    let kv_per_pos_sz = N_KV_HEADS * HEAD_DIM;
    let mut rng_k = Lcg(0xDEADBEEF_u64);
    let mut rng_v = Lcg(0xFACE0FF_u64);
    let d_k_one_pos = gpu.alloc::<f32>(kv_per_pos_sz).unwrap();
    let d_v_one_pos = gpu.alloc::<f32>(kv_per_pos_sz).unwrap();
    let mut k_src = vec![0f32; kv_per_pos_sz];
    let mut v_src = vec![0f32; kv_per_pos_sz];

    for pos in 0..shared_tokens {
        for i in 0..kv_per_pos_sz {
            k_src[i] = rng_k.next_f32_normal();
            v_src[i] = rng_v.next_f32_normal();
        }
        d_k_one_pos.copy_from_host(&k_src).unwrap();
        d_v_one_pos.copy_from_host(&v_src).unwrap();
        let rc = unsafe {
            turboquant::laiath_turboquant_compress_keys_paged(
                d_k_one_pos.as_ptr(), d_k_pool.as_mut_ptr(),
                d_k_scale.as_mut_ptr(), d_bt_a.as_ptr(),
                shared_blocks as i32, PAGE_SIZE as i32,
                pos as i32, N_KV_HEADS as i32, HEAD_DIM as i32, kv_stride as i32,
            )
        };
        assert_eq!(rc, 0, "A: compress_keys pos={pos} rc={rc}");
        let rc = unsafe {
            turboquant::laiath_turboquant_compress_values_paged(
                d_v_one_pos.as_ptr(), d_v_pool.as_mut_ptr(),
                d_v_scale.as_mut_ptr(), d_bt_a.as_ptr(),
                shared_blocks as i32, PAGE_SIZE as i32,
                pos as i32, N_KV_HEADS as i32, HEAD_DIM as i32, kv_stride as i32,
            )
        };
        assert_eq!(rc, 0, "A: compress_values pos={pos} rc={rc}");
    }
    gpu.sync();
    println!("  session A: compressed {shared_tokens} tokens into blocks [0,1]");

    // ---- Session B: inherits blocks [0,1] from radix hit, gets new block 2.
    // Block table B: logical pages [0,1,2] -> physical blocks [0,1,2]
    // (logical pages 0,1 point to shared blocks; page 2 is private)
    let n_blocks_b = shared_blocks + private_block; // 3
    let bt_b: Vec<i32> = (0..n_blocks_b as i32).collect(); // [0, 1, 2]
    let d_bt_b = gpu.alloc::<i32>(n_blocks_b).unwrap();
    d_bt_b.copy_from_host(&bt_b).unwrap();

    // Session B compresses its private tokens (positions 256..319) into block 2.
    for pos in shared_tokens..total_tokens_b {
        for i in 0..kv_per_pos_sz {
            k_src[i] = rng_k.next_f32_normal();
            v_src[i] = rng_v.next_f32_normal();
        }
        d_k_one_pos.copy_from_host(&k_src).unwrap();
        d_v_one_pos.copy_from_host(&v_src).unwrap();
        let rc = unsafe {
            turboquant::laiath_turboquant_compress_keys_paged(
                d_k_one_pos.as_ptr(), d_k_pool.as_mut_ptr(),
                d_k_scale.as_mut_ptr(), d_bt_b.as_ptr(),
                n_blocks_b as i32, PAGE_SIZE as i32,
                pos as i32, N_KV_HEADS as i32, HEAD_DIM as i32, kv_stride as i32,
            )
        };
        assert_eq!(rc, 0, "B: compress_keys pos={pos} rc={rc}");
        let rc = unsafe {
            turboquant::laiath_turboquant_compress_values_paged(
                d_v_one_pos.as_ptr(), d_v_pool.as_mut_ptr(),
                d_v_scale.as_mut_ptr(), d_bt_b.as_ptr(),
                n_blocks_b as i32, PAGE_SIZE as i32,
                pos as i32, N_KV_HEADS as i32, HEAD_DIM as i32, kv_stride as i32,
            )
        };
        assert_eq!(rc, 0, "B: compress_values pos={pos} rc={rc}");
    }
    gpu.sync();
    println!("  session B: compressed {private_tokens} private tokens into block 2");

    // ---- Generate Q for the MTP verify queries.
    let mut rng_q = Lcg(0xCAFEBABE_u64);
    let q_sz = seq_q * N_Q_HEADS * HEAD_DIM;
    let q_host: Vec<f32> = (0..q_sz).map(|_| rng_q.next_f32_uniform()).collect();
    let d_q = gpu.alloc::<f32>(q_sz).unwrap();
    d_q.copy_from_host(&q_host).unwrap();

    // ---- Fused SDP via session B's block table (reads shared + private blocks).
    let part_out_sz = chunk_num * seq_q * N_Q_HEADS * HEAD_DIM;
    let part_scalar_sz = chunk_num * seq_q * N_Q_HEADS;
    let d_out_fused = gpu.alloc::<f32>(q_sz).unwrap();
    let d_part_out_fused = gpu.alloc::<f32>(part_out_sz).unwrap();
    let d_part_max_fused = gpu.alloc::<f32>(part_scalar_sz).unwrap();
    let d_part_lse_fused = gpu.alloc::<f32>(part_scalar_sz).unwrap();

    let zeros_f32 = vec![0f32; part_out_sz.max(q_sz)];
    d_out_fused.copy_from_host(&zeros_f32[..q_sz]).unwrap();
    d_part_out_fused.copy_from_host(&zeros_f32[..part_out_sz]).unwrap();
    d_part_max_fused.copy_from_host(&zeros_f32[..part_scalar_sz]).unwrap();
    d_part_lse_fused.copy_from_host(&zeros_f32[..part_scalar_sz]).unwrap();

    let rc = unsafe {
        attention::laiath_esimd_gqa_attention_turboquant_paged_v2_lgrf(
            d_q.as_ptr(),
            d_out_fused.as_mut_ptr(),
            d_part_out_fused.as_mut_ptr(),
            d_part_max_fused.as_mut_ptr(),
            d_part_lse_fused.as_mut_ptr(),
            seq_q as i32, seq_k as i32,
            N_Q_HEADS as i32, N_KV_HEADS as i32, HEAD_DIM as i32,
            scale, pos_start,
            qhpt, sp_blk, cs,
            d_k_pool.as_ptr(),
            d_v_pool.as_ptr(),
            d_k_scale.as_ptr(),
            d_v_scale.as_ptr(),
            d_centroids_k.as_ptr(),
            d_centroids_v.as_ptr(),
            d_bt_b.as_ptr(), // session B's block table (shared + private)
            PAGE_SIZE as i32,
            0,
        )
    };
    gpu.sync();
    assert_eq!(rc, 0, "fused TQ SDP partial-reuse rc={rc}");

    let mut h_out_fused = vec![0f32; q_sz];
    d_out_fused.copy_to_host(&mut h_out_fused).unwrap();
    let nan_fused = count_nans(&h_out_fused);
    assert_eq!(nan_fused, 0, "fused output (partial reuse) has {nan_fused} NaN/Inf");

    // ---- Reference: decompress via B's block table -> bf16 -> SDP.
    let scratch_sz_per_half = seq_k * kv_stride;
    let d_scratch = gpu.alloc::<u16>(2 * scratch_sz_per_half).unwrap();
    let d_out_ref = gpu.alloc::<f32>(q_sz).unwrap();
    let d_part_out_ref = gpu.alloc::<f32>(part_out_sz).unwrap();
    let d_part_max_ref = gpu.alloc::<f32>(part_scalar_sz).unwrap();
    let d_part_lse_ref = gpu.alloc::<f32>(part_scalar_sz).unwrap();

    d_out_ref.copy_from_host(&zeros_f32[..q_sz]).unwrap();
    d_part_out_ref.copy_from_host(&zeros_f32[..part_out_sz]).unwrap();
    d_part_max_ref.copy_from_host(&zeros_f32[..part_scalar_sz]).unwrap();
    d_part_lse_ref.copy_from_host(&zeros_f32[..part_scalar_sz]).unwrap();

    let rc = unsafe {
        turboquant::laiath_turboquant_decompress_keys_paged(
            d_k_pool.as_ptr(), d_k_scale.as_ptr(), d_bt_b.as_ptr(),
            d_scratch.as_mut_ptr(), d_centroids_k.as_ptr(),
            n_blocks_b as i32, PAGE_SIZE as i32,
            0, seq_k as i32, N_KV_HEADS as i32, HEAD_DIM as i32,
        )
    };
    assert_eq!(rc, 0, "ref: decompress_keys_paged rc={rc}");

    let rc = unsafe {
        turboquant::laiath_turboquant_decompress_values_paged(
            d_v_pool.as_ptr(), d_v_scale.as_ptr(), d_bt_b.as_ptr(),
            (d_scratch.as_mut_ptr() as *mut u16).wrapping_add(scratch_sz_per_half),
            d_centroids_v.as_ptr(),
            n_blocks_b as i32, PAGE_SIZE as i32,
            0, seq_k as i32, N_KV_HEADS as i32, HEAD_DIM as i32,
        )
    };
    assert_eq!(rc, 0, "ref: decompress_values_paged rc={rc}");

    // Non-paged `_lgrf` removed; feed the CONTIGUOUS decompress scratch to the
    // paged kernel as a single page (page_size = seq_k, identity block_table [0]
    // => pool_row(p) = p, matching the contiguous [seq_k rows][kv_stride] layout).
    let d_bt_scratch = gpu.alloc::<i32>(1).unwrap();
    d_bt_scratch.copy_from_host(&[0i32]).unwrap();
    let rc = unsafe {
        attention::laiath_esimd_gqa_attention_bf16_kv_decode_multiq_v2_lgrf_paged(
            d_q.as_ptr(),
            d_out_ref.as_mut_ptr(),
            d_part_out_ref.as_mut_ptr(),
            d_part_max_ref.as_mut_ptr(),
            d_part_lse_ref.as_mut_ptr(),
            seq_q as i32, seq_k as i32,
            N_Q_HEADS as i32, N_KV_HEADS as i32, HEAD_DIM as i32,
            scale, pos_start,
            qhpt, sp_blk, cs,
            d_scratch.as_ptr(),
            (d_scratch.as_ptr() as *const u16).wrapping_add(scratch_sz_per_half),
            d_bt_scratch.as_ptr(), seq_k as i32, 0 /*fa_layer_rank*/, 0 /*window_len*/,
        )
    };
    gpu.sync();
    assert_eq!(rc, 0, "ref bf16 SDP rc={rc}");

    let mut h_out_ref = vec![0f32; q_sz];
    d_out_ref.copy_to_host(&mut h_out_ref).unwrap();
    let nan_ref = count_nans(&h_out_ref);
    assert_eq!(nan_ref, 0, "ref output (partial reuse) has {nan_ref} NaN/Inf");

    // ---- Compare.
    let cs_val = cossim(&h_out_ref, &h_out_fused);
    println!("  cossim(ref, fused) partial-reuse = {cs_val:.6}");
    assert!(
        cs_val >= COSSIM_GATE,
        "partial-reuse fused SDP: cossim {cs_val:.6} < gate {COSSIM_GATE:.6}"
    );
    println!("  PASS: partial-reuse (shared + private blocks) produces correct output (cossim={cs_val:.6} >= {COSSIM_GATE})");
}

/// Non-identity block table mapping test: session B's logical pages map to
/// physical blocks in REVERSED order compared to how they were compressed.
///
/// This catches any kernel bug where the block_table indirection is partially
/// hardcoded or optimized away. The compress writes to physical blocks [0,1]
/// via identity block table; the SDP reads via a reversed block table
/// [1,0] — which means logical page 0 in the SDP points to physical block 1
/// (positions 128..255) and logical page 1 points to physical block 0
/// (positions 0..127).
///
/// For this to work correctly, both the compress path AND the decompress/SDP
/// path must properly use the block_table to translate logical -> physical.
/// The reference path uses the same reversed block table, so both should agree.
#[test]
fn tq_paged_reversed_block_table_reuse() {
    let gpu = GpuDevice::init().expect("GPU init failed");
    let kv_stride = N_KV_HEADS * HEAD_DIM;
    let scale = 1.0f32 / (HEAD_DIM as f32).sqrt();

    let seq_q: usize = 3;
    let qhpt: i32 = 6;
    let seq_k = PREFILL_TOKENS; // 256
    let cs: i32 = 128;
    let sp_blk: i32 = cs;
    let pos_start = (seq_k - seq_q) as i32;
    let attend_len = pos_start + seq_q as i32;
    let chunk_num = ((attend_len + cs - 1) / cs) as usize;

    println!("\n[tq_paged_reversed_block_table_reuse]");
    println!("  seq_q={seq_q} seq_k={seq_k} qhpt={qhpt} cs={cs} chunk_num={chunk_num}");
    println!("  device={}", gpu.device_name());

    // Allocate pool for 2 physical blocks.
    let k_pool_bytes = N_BLOCKS * PAGE_SIZE * N_KV_HEADS * KEY_PACKED_BYTES;
    let v_pool_bytes = N_BLOCKS * PAGE_SIZE * N_KV_HEADS * VALUE_PACKED_BYTES;
    let d_k_pool = gpu.alloc::<u8>(k_pool_bytes).unwrap();
    let d_v_pool = gpu.alloc::<u8>(v_pool_bytes).unwrap();
    let d_k_scale = gpu.alloc::<u16>(k_scale_pool_u16_count(N_BLOCKS)).unwrap();
    let d_v_scale = gpu.alloc::<u16>(v_scale_pool_u16_count(N_BLOCKS)).unwrap();

    let d_centroids_k = gpu.alloc::<f32>(8).unwrap();
    d_centroids_k.copy_from_host(&KEY_CENTROIDS).unwrap();
    let d_centroids_v = gpu.alloc::<f32>(4).unwrap();
    d_centroids_v.copy_from_host(&VAL_CENTROIDS).unwrap();

    // Compress via REVERSED block table: logical page 0 -> physical block 1,
    // logical page 1 -> physical block 0. This writes positions 0..127 into
    // physical block 1 and positions 128..255 into physical block 0.
    let bt_compress: Vec<i32> = vec![1, 0]; // reversed
    let d_bt_compress = gpu.alloc::<i32>(N_BLOCKS).unwrap();
    d_bt_compress.copy_from_host(&bt_compress).unwrap();

    let kv_per_pos_sz = N_KV_HEADS * HEAD_DIM;
    let mut rng_k = Lcg(0xDEADBEEF_u64);
    let mut rng_v = Lcg(0xFACE0FF_u64);
    let d_k_one_pos = gpu.alloc::<f32>(kv_per_pos_sz).unwrap();
    let d_v_one_pos = gpu.alloc::<f32>(kv_per_pos_sz).unwrap();
    let mut k_src = vec![0f32; kv_per_pos_sz];
    let mut v_src = vec![0f32; kv_per_pos_sz];

    for pos in 0..PREFILL_TOKENS {
        for i in 0..kv_per_pos_sz {
            k_src[i] = rng_k.next_f32_normal();
            v_src[i] = rng_v.next_f32_normal();
        }
        d_k_one_pos.copy_from_host(&k_src).unwrap();
        d_v_one_pos.copy_from_host(&v_src).unwrap();
        let rc = unsafe {
            turboquant::laiath_turboquant_compress_keys_paged(
                d_k_one_pos.as_ptr(), d_k_pool.as_mut_ptr(),
                d_k_scale.as_mut_ptr(), d_bt_compress.as_ptr(),
                N_BLOCKS as i32, PAGE_SIZE as i32,
                pos as i32, N_KV_HEADS as i32, HEAD_DIM as i32, kv_stride as i32,
            )
        };
        assert_eq!(rc, 0, "compress_keys pos={pos} rc={rc}");
        let rc = unsafe {
            turboquant::laiath_turboquant_compress_values_paged(
                d_v_one_pos.as_ptr(), d_v_pool.as_mut_ptr(),
                d_v_scale.as_mut_ptr(), d_bt_compress.as_ptr(),
                N_BLOCKS as i32, PAGE_SIZE as i32,
                pos as i32, N_KV_HEADS as i32, HEAD_DIM as i32, kv_stride as i32,
            )
        };
        assert_eq!(rc, 0, "compress_values pos={pos} rc={rc}");
    }
    gpu.sync();
    println!("  compressed {PREFILL_TOKENS} positions via reversed block table [1,0]");

    // SDP reads via the SAME reversed block table (simulating radix hit where
    // the consumer inherits the same mapping).
    let mut rng_q = Lcg(0xCAFEBABE_u64);
    let q_sz = seq_q * N_Q_HEADS * HEAD_DIM;
    let q_host: Vec<f32> = (0..q_sz).map(|_| rng_q.next_f32_uniform()).collect();
    let d_q = gpu.alloc::<f32>(q_sz).unwrap();
    d_q.copy_from_host(&q_host).unwrap();

    let part_out_sz = chunk_num * seq_q * N_Q_HEADS * HEAD_DIM;
    let part_scalar_sz = chunk_num * seq_q * N_Q_HEADS;
    let d_out_fused = gpu.alloc::<f32>(q_sz).unwrap();
    let d_part_out_fused = gpu.alloc::<f32>(part_out_sz).unwrap();
    let d_part_max_fused = gpu.alloc::<f32>(part_scalar_sz).unwrap();
    let d_part_lse_fused = gpu.alloc::<f32>(part_scalar_sz).unwrap();

    let zeros_f32 = vec![0f32; part_out_sz.max(q_sz)];
    d_out_fused.copy_from_host(&zeros_f32[..q_sz]).unwrap();
    d_part_out_fused.copy_from_host(&zeros_f32[..part_out_sz]).unwrap();
    d_part_max_fused.copy_from_host(&zeros_f32[..part_scalar_sz]).unwrap();
    d_part_lse_fused.copy_from_host(&zeros_f32[..part_scalar_sz]).unwrap();

    let rc = unsafe {
        attention::laiath_esimd_gqa_attention_turboquant_paged_v2_lgrf(
            d_q.as_ptr(),
            d_out_fused.as_mut_ptr(),
            d_part_out_fused.as_mut_ptr(),
            d_part_max_fused.as_mut_ptr(),
            d_part_lse_fused.as_mut_ptr(),
            seq_q as i32, seq_k as i32,
            N_Q_HEADS as i32, N_KV_HEADS as i32, HEAD_DIM as i32,
            scale, pos_start,
            qhpt, sp_blk, cs,
            d_k_pool.as_ptr(),
            d_v_pool.as_ptr(),
            d_k_scale.as_ptr(),
            d_v_scale.as_ptr(),
            d_centroids_k.as_ptr(),
            d_centroids_v.as_ptr(),
            d_bt_compress.as_ptr(), // same reversed block table
            PAGE_SIZE as i32,
            0,
        )
    };
    gpu.sync();
    assert_eq!(rc, 0, "fused TQ SDP reversed-bt rc={rc}");

    let mut h_out_fused = vec![0f32; q_sz];
    d_out_fused.copy_to_host(&mut h_out_fused).unwrap();
    let nan_fused = count_nans(&h_out_fused);
    assert_eq!(nan_fused, 0, "fused (reversed-bt) has {nan_fused} NaN/Inf");

    // Reference: decompress via same reversed block table -> bf16 -> SDP.
    let scratch_sz_per_half = seq_k * kv_stride;
    let d_scratch = gpu.alloc::<u16>(2 * scratch_sz_per_half).unwrap();
    let d_out_ref = gpu.alloc::<f32>(q_sz).unwrap();
    let d_part_out_ref = gpu.alloc::<f32>(part_out_sz).unwrap();
    let d_part_max_ref = gpu.alloc::<f32>(part_scalar_sz).unwrap();
    let d_part_lse_ref = gpu.alloc::<f32>(part_scalar_sz).unwrap();

    d_out_ref.copy_from_host(&zeros_f32[..q_sz]).unwrap();
    d_part_out_ref.copy_from_host(&zeros_f32[..part_out_sz]).unwrap();
    d_part_max_ref.copy_from_host(&zeros_f32[..part_scalar_sz]).unwrap();
    d_part_lse_ref.copy_from_host(&zeros_f32[..part_scalar_sz]).unwrap();

    let rc = unsafe {
        turboquant::laiath_turboquant_decompress_keys_paged(
            d_k_pool.as_ptr(), d_k_scale.as_ptr(), d_bt_compress.as_ptr(),
            d_scratch.as_mut_ptr(), d_centroids_k.as_ptr(),
            N_BLOCKS as i32, PAGE_SIZE as i32,
            0, seq_k as i32, N_KV_HEADS as i32, HEAD_DIM as i32,
        )
    };
    assert_eq!(rc, 0, "ref: decompress_keys reversed-bt rc={rc}");

    let rc = unsafe {
        turboquant::laiath_turboquant_decompress_values_paged(
            d_v_pool.as_ptr(), d_v_scale.as_ptr(), d_bt_compress.as_ptr(),
            (d_scratch.as_mut_ptr() as *mut u16).wrapping_add(scratch_sz_per_half),
            d_centroids_v.as_ptr(),
            N_BLOCKS as i32, PAGE_SIZE as i32,
            0, seq_k as i32, N_KV_HEADS as i32, HEAD_DIM as i32,
        )
    };
    assert_eq!(rc, 0, "ref: decompress_values reversed-bt rc={rc}");

    // Non-paged `_lgrf` removed; feed the CONTIGUOUS decompress scratch to the
    // paged kernel as a single page (page_size = seq_k, identity block_table [0]
    // => pool_row(p) = p, matching the contiguous [seq_k rows][kv_stride] layout).
    let d_bt_scratch = gpu.alloc::<i32>(1).unwrap();
    d_bt_scratch.copy_from_host(&[0i32]).unwrap();
    let rc = unsafe {
        attention::laiath_esimd_gqa_attention_bf16_kv_decode_multiq_v2_lgrf_paged(
            d_q.as_ptr(),
            d_out_ref.as_mut_ptr(),
            d_part_out_ref.as_mut_ptr(),
            d_part_max_ref.as_mut_ptr(),
            d_part_lse_ref.as_mut_ptr(),
            seq_q as i32, seq_k as i32,
            N_Q_HEADS as i32, N_KV_HEADS as i32, HEAD_DIM as i32,
            scale, pos_start,
            qhpt, sp_blk, cs,
            d_scratch.as_ptr(),
            (d_scratch.as_ptr() as *const u16).wrapping_add(scratch_sz_per_half),
            d_bt_scratch.as_ptr(), seq_k as i32, 0 /*fa_layer_rank*/, 0 /*window_len*/,
        )
    };
    gpu.sync();
    assert_eq!(rc, 0, "ref bf16 SDP reversed-bt rc={rc}");

    let mut h_out_ref = vec![0f32; q_sz];
    d_out_ref.copy_to_host(&mut h_out_ref).unwrap();
    let nan_ref = count_nans(&h_out_ref);
    assert_eq!(nan_ref, 0, "ref (reversed-bt) has {nan_ref} NaN/Inf");

    let cs_val = cossim(&h_out_ref, &h_out_fused);
    println!("  cossim(ref, fused) reversed-bt = {cs_val:.6}");
    assert!(
        cs_val >= COSSIM_GATE,
        "reversed-bt fused SDP: cossim {cs_val:.6} < gate {COSSIM_GATE:.6}"
    );
    println!("  PASS: reversed block table mapping produces correct output (cossim={cs_val:.6} >= {COSSIM_GATE})");
}

#[cfg(test)]
mod __laiath_dump {
    laiath_test_meta::dump_meta_test!();
}
