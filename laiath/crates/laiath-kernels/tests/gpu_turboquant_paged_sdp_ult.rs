// Copyright (C) 2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0

//! Fused-dequant TurboQuant-K3V4 paged SDP — kernel ULT.
//!
//! Verifies the new `laiath_esimd_gqa_attention_turboquant_paged_v2_lgrf`
//! kernel against the existing decompress + bf16 SDP pipeline (the path
//! it replaces on the verify hot path). Both paths consume the SAME
//! TQ-packed buffers — so any drift is purely from the fused kernel's
//! Q-FWHT-once + per-token-dot vs the reference's per-token IFWHT-then-
//! dot. The math equivalence is exact in real arithmetic, so the gap
//! is fp32 reordering only; cossim ≥ 0.999 is the gate.
//!
//! Run:
//! ```cmd
//! cmd.exe /c "<repo>\laiath\build_wl08_pagedtq.bat"
//! cargo test -p laiath-kernels --release --features sycl \
//!   --test gpu_turboquant_paged_sdp_ult -- --nocapture --test-threads=1
//! ```
//!
//! Marker rationale: wl="ALL" — kernel-level parity, no workload coupling.
//! feature="M1-cache-l1" tracks back to the WL-08 TQ paged batched-verify
//! optimization round (`.laiath/tasks/05-26-tq-fused-dequant-sdp-fuse`).

#![cfg(feature = "sycl")]
#![allow(clippy::too_many_arguments)]

use laiath_kernels::attention;
use laiath_kernels::gpu::GpuDevice;
use laiath_kernels::turboquant;

const HEAD_DIM: usize = 256;
const N_Q_HEADS: usize = 16;
const N_KV_HEADS: usize = 2;
const KEY_PACKED_BYTES: usize = 96;
// K3V4 (uniform 4-bit V): 256 * 4 / 8 = 128 bytes per token-head.
const VALUE_PACKED_BYTES: usize = 128;
const PAGE_SIZE: usize = 128;

// Same TQ centroids/boundaries as `enable_turboquant` in
// engine-base/src/model/forward.rs:1071-1085.
//
// K3V4 (issue #481 adaptive): compress kernels no longer consume `boundaries`
// (they emit per-vector RMS scales into a fp16 scale-pool instead). KEY/VAL
// boundaries from the K3V2 era are removed. K centroids are still consumed
// by the *attention* kernel for K dequant. V is uniform 4-bit (no centroid
// table) so VAL_CENTROIDS is only kept for the FFI ABI null-check.
const KEY_CENTROIDS: [f32; 8] = [
    -1.34396847e-01, -8.39487508e-02, -4.72278442e-02, -1.53114747e-02,
     1.53114747e-02,  4.72278442e-02,  8.39487508e-02,  1.34396847e-01,
];
const VAL_CENTROIDS: [f32; 4] = [
    -9.43474134e-02, -2.82857456e-02,  2.82857456e-02,  9.43474134e-02,
];

// Scale-pool sizing (matches SharedKvBackingTq in engine-base/.../shared_kv_backing.rs):
//   K scale pool: 1 fp16 per (block * page_size * head)         -> u16 count = blocks * PAGE_SIZE * N_KV_HEADS
//   V scale pool: 2 fp16 (scale, zero) per (block * page_size * head)
//                                                                -> u16 count = blocks * PAGE_SIZE * N_KV_HEADS * 2
fn k_scale_pool_u16_count(seq_k: usize) -> usize {
    let n_blocks = seq_k.div_ceil(PAGE_SIZE);
    n_blocks * PAGE_SIZE * N_KV_HEADS
}
fn v_scale_pool_u16_count(seq_k: usize) -> usize {
    let n_blocks = seq_k.div_ceil(PAGE_SIZE);
    n_blocks * PAGE_SIZE * N_KV_HEADS * 2
}

// Deterministic LCG (matches gpu_turboquant_parity_test).
struct Lcg(u64);
impl Lcg {
    fn next_u64(&mut self) -> u64 {
        self.0 = self.0.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
        self.0
    }
    fn next_f32_normal(&mut self) -> f32 {
        // Box-Muller approx; want roughly N(0, 1/sqrt(256)) which is what TQ
        // centroids were Lloyd-Max trained for. 1/sqrt(256) = 0.0625, so we
        // scale a unit-normal sample by 0.0625.
        let u1 = (self.next_u64() as f64) / (u64::MAX as f64) + 1e-12;
        let u2 = (self.next_u64() as f64) / (u64::MAX as f64);
        let r = (-2.0 * u1.ln()).sqrt();
        let z = r * (2.0 * std::f64::consts::PI * u2).cos();
        (z * 0.0625) as f32
    }
    fn next_f32_uniform(&mut self) -> f32 {
        // Q is f32 from RoPE — use a moderate-magnitude uniform (RoPE outputs
        // are bounded by 1 from the cos/sin terms; pre-scale unbounded).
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

/// Element-wise comparison summary used by every ULT shape so a single 1.0
/// cossim doesn't hide a small element-count of large diffs.
struct CompareReport {
    cossim: f32,
    max_abs: f32,
    max_rel: f32,
    mean_abs_ref: f32,
    n_diff_1em5: usize,
    n_diff_1em4: usize,
    first_diverge_idx: Option<usize>,
}

fn compare_elementwise(label_a: &str, label_b: &str, a: &[f32], b: &[f32]) -> CompareReport {
    assert_eq!(a.len(), b.len());
    let mut max_abs = 0f32;
    let mut max_rel = 0f32;
    let mut sum_abs_ref = 0f64;
    let mut n_diff_1em5 = 0usize;
    let mut n_diff_1em4 = 0usize;
    let mut first_diverge_idx: Option<usize> = None;
    for (i, (x, y)) in a.iter().zip(b.iter()).enumerate() {
        let d = (x - y).abs();
        if d > max_abs { max_abs = d; }
        if d > 1e-5 { n_diff_1em5 += 1; }
        if d > 1e-4 {
            n_diff_1em4 += 1;
            if first_diverge_idx.is_none() { first_diverge_idx = Some(i); }
        }
        let denom = x.abs().max(1e-12);
        let r = d / denom;
        if r > max_rel { max_rel = r; }
        sum_abs_ref += x.abs() as f64;
    }
    let mean_abs_ref = (sum_abs_ref / a.len() as f64) as f32;
    let cossim_val = cossim(a, b);
    println!(
        "  {label_a} vs {label_b}: cossim={cossim_val:.6} max_abs={max_abs:.3e} \
         max_rel={max_rel:.3e} mean_abs({label_a})={mean_abs_ref:.3e} \
         n>{thr1:.0e}={n_diff_1em5}/{tot} n>{thr2:.0e}={n_diff_1em4}/{tot}",
        thr1 = 1e-5,
        thr2 = 1e-4,
        tot = a.len(),
    );
    if let Some(idx) = first_diverge_idx {
        // Print up to 16 diverging elements (those exceeding 1e-4) to help
        // localize whether the drift is concentrated at one head / token slot
        // or smeared globally.
        let mut shown = 0usize;
        for (i, (x, y)) in a.iter().zip(b.iter()).enumerate() {
            if (x - y).abs() > 1e-4 {
                println!("    [{i}]  {label_a}={x:.6e}  {label_b}={y:.6e}  diff={:.3e}", x - y);
                shown += 1;
                if shown >= 16 { break; }
            }
        }
        println!("    first idx>1e-4: {idx}, total elements: {}", a.len());
    }
    CompareReport {
        cossim: cossim_val,
        max_abs,
        max_rel,
        mean_abs_ref,
        n_diff_1em5,
        n_diff_1em4,
        first_diverge_idx,
    }
}

// Allocate session paged TQ packed pool sized for `seq_k` positions, identity
// block table.
fn alloc_paged_pool_bytes(n_pos: usize, packed_bytes_per_head: usize)
    -> (usize, Vec<i32>) {
    let n_blocks = n_pos.div_ceil(PAGE_SIZE);
    let total_bytes = n_blocks * PAGE_SIZE * N_KV_HEADS * packed_bytes_per_head;
    let bt: Vec<i32> = (0..n_blocks as i32).collect();
    (total_bytes, bt)
}

// One-shot ULT runner. Uses the compress kernel (paged) to generate the
// packed pool from random f32 K/V; runs decompress+SDP and fused SDP; reports
// cossim, NaN counts.
//
// `sp_blk`: tokens per thread. When sp_blk == cs the kernel runs the no-SLM
// path (each thread owns its full chunk). When sp_blk < cs the kernel runs
// the cooperative skip-self SLM intra-chunk reduce path (cs/sp_blk threads
// per WG share the chunk and fold partials via SLM before writing one global
// partial per chunk). Both must hit cossim ≥ 0.9999 against the bf16 ref.
fn run_fused_vs_decompress(
    seq_q: usize, qhpt: i32, cs: i32, sp_blk: i32, seq_k: usize, label: &str,
) -> (f32, f64, f64) {
    let gpu = GpuDevice::init().expect("GPU init failed");
    let kv_stride = N_KV_HEADS * HEAD_DIM;
    let scale = 1.0f32 / (HEAD_DIM as f32).sqrt();

    // pos_start: place the seq_q queries at the END of the kv range so
    // attend_len = pos_start + seq_q == seq_k. This matches verify usage.
    assert!(seq_k >= seq_q, "seq_k must be >= seq_q");
    let pos_start = (seq_k - seq_q) as i32;
    let attend_len = pos_start + seq_q as i32;
    let chunk_num = ((attend_len + cs - 1) / cs) as usize;
    assert!(chunk_num <= 64, "chunk_num={chunk_num} > 64 — out of dispatch table");

    println!("\n[{label}] seq_q={seq_q} seq_k={seq_k} qhpt={qhpt} cs={cs} sp_blk={sp_blk} chunk_num={chunk_num} pos_start={pos_start}");
    println!("  device={}", gpu.device_name());
    assert_eq!(cs % sp_blk, 0, "cs={cs} must be a multiple of sp_blk={sp_blk}");

    // ---- Generate random Q (f32) and K/V (f32 source).
    let mut rng_q = Lcg(0xC0FFEE_u64);
    let mut rng_k = Lcg(0xDEADBEEF_u64);
    let mut rng_v = Lcg(0xFACE0FF_u64);

    let q_sz = seq_q * N_Q_HEADS * HEAD_DIM;
    let q_host: Vec<f32> = (0..q_sz).map(|_| rng_q.next_f32_uniform()).collect();
    // K and V source: we generate per-position f32 vectors, compress them
    // via the paged compress kernel one position at a time.
    let kv_per_pos_sz = N_KV_HEADS * HEAD_DIM;

    // ---- Allocate device buffers.
    let d_q = gpu.alloc::<f32>(q_sz).unwrap();
    d_q.copy_from_host(&q_host).unwrap();

    let d_centroids_k = gpu.alloc::<f32>(8).unwrap();
    d_centroids_k.copy_from_host(&KEY_CENTROIDS).unwrap();
    let d_centroids_v = gpu.alloc::<f32>(4).unwrap();
    d_centroids_v.copy_from_host(&VAL_CENTROIDS).unwrap();

    let (k_pool_bytes, bt_host) = alloc_paged_pool_bytes(seq_k, KEY_PACKED_BYTES);
    let (v_pool_bytes, _) = alloc_paged_pool_bytes(seq_k, VALUE_PACKED_BYTES);
    let n_blocks_per_session = bt_host.len() as i32;
    let d_k_pool = gpu.alloc::<u8>(k_pool_bytes).unwrap();
    let d_v_pool = gpu.alloc::<u8>(v_pool_bytes).unwrap();
    // K3V4: per-vector fp16 scale pools (issue #481 adaptive).
    let d_k_scale = gpu.alloc::<u16>(k_scale_pool_u16_count(seq_k)).unwrap();
    let d_v_scale = gpu.alloc::<u16>(v_scale_pool_u16_count(seq_k)).unwrap();
    let d_bt = gpu.alloc::<i32>(bt_host.len()).unwrap();
    d_bt.copy_from_host(&bt_host).unwrap();
    gpu.sync();

    // ---- Compress f32 K/V into the packed pool, position by position.
    let mut k_src_one_pos = vec![0f32; kv_per_pos_sz];
    let mut v_src_one_pos = vec![0f32; kv_per_pos_sz];
    let d_k_one_pos = gpu.alloc::<f32>(kv_per_pos_sz).unwrap();
    let d_v_one_pos = gpu.alloc::<f32>(kv_per_pos_sz).unwrap();
    for pos in 0..seq_k {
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
                d_bt.as_ptr(),
                n_blocks_per_session, PAGE_SIZE as i32,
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
                d_bt.as_ptr(),
                n_blocks_per_session, PAGE_SIZE as i32,
                pos as i32, N_KV_HEADS as i32, HEAD_DIM as i32,
                kv_stride as i32,
            )
        };
        assert_eq!(rc, 0, "compress_values_paged pos={pos} rc={rc}");
    }
    gpu.sync();
    println!("  compressed {seq_k} positions into TQ-paged pool");

    // ---- Reference path: decompress (paged) → bf16 scratch → bf16 SDP (paged).
    // STRENGTHENED: allocate FULLY SEPARATE phase1 scratch and phase2 output
    // buffers for ref vs fused, zero them all explicitly before each launch,
    // so any "leftover" content from a previous call cannot mask divergence.
    let scratch_sz_per_half = seq_k * kv_stride;
    let d_scratch = gpu.alloc::<u16>(2 * scratch_sz_per_half).unwrap();

    let part_out_sz = chunk_num * seq_q * N_Q_HEADS * HEAD_DIM;
    let part_scalar_sz = chunk_num * seq_q * N_Q_HEADS;

    // REF phase1 scratch (decompress + bf16 SDP writes here).
    let d_part_out_ref = gpu.alloc::<f32>(part_out_sz).unwrap();
    let d_part_max_ref = gpu.alloc::<f32>(part_scalar_sz).unwrap();
    let d_part_lse_ref = gpu.alloc::<f32>(part_scalar_sz).unwrap();
    let d_out_ref = gpu.alloc::<f32>(q_sz).unwrap();

    // Helper: zero a device f32 buffer to make sure stale content can't
    // accidentally pass an element-wise compare.
    let zero_buf = |buf: &laiath_kernels::gpu::DeviceBuffer<f32>, n: usize| {
        let zeros = vec![0f32; n];
        buf.copy_from_host(&zeros).unwrap();
    };
    zero_buf(&d_part_out_ref, part_out_sz);
    zero_buf(&d_part_max_ref, part_scalar_sz);
    zero_buf(&d_part_lse_ref, part_scalar_sz);
    zero_buf(&d_out_ref, q_sz);

    // Decompressed scratch is contiguous flat bf16. We route through the
    // paged LGRF SDP kernel using page_size=seq_k (single page, identity
    // block_table=[0]) so the paged kernel reads the flat layout as-is.
    // Warm + steady-state ref measurement (full pipeline: decompress K + V
    // then bf16 SDP — that's what the fused kernel replaces).
    let ref_bt_host: Vec<i32> = vec![0]; // identity: 1 page covering all seq_k
    let d_ref_bt = gpu.alloc::<i32>(1).unwrap();
    d_ref_bt.copy_from_host(&ref_bt_host).unwrap();
    let do_ref_call = |out_ptr: *mut f32| {
        let rc = unsafe {
            turboquant::laiath_turboquant_decompress_keys_paged(
                d_k_pool.as_ptr(), d_k_scale.as_ptr(), d_bt.as_ptr(),
                d_scratch.as_mut_ptr(), d_centroids_k.as_ptr(),
                n_blocks_per_session, PAGE_SIZE as i32,
                0, seq_k as i32, N_KV_HEADS as i32, HEAD_DIM as i32,
            )
        };
        assert_eq!(rc, 0, "decompress_keys_paged rc={rc}");
        let rc = unsafe {
            turboquant::laiath_turboquant_decompress_values_paged(
                d_v_pool.as_ptr(), d_v_scale.as_ptr(), d_bt.as_ptr(),
                (d_scratch.as_mut_ptr() as *mut u16).wrapping_add(scratch_sz_per_half),
                d_centroids_v.as_ptr(),
                n_blocks_per_session, PAGE_SIZE as i32,
                0, seq_k as i32, N_KV_HEADS as i32, HEAD_DIM as i32,
            )
        };
        assert_eq!(rc, 0, "decompress_values_paged rc={rc}");
        let rc = unsafe {
            attention::laiath_esimd_gqa_attention_bf16_kv_decode_multiq_v2_lgrf_paged(
                d_q.as_ptr(),
                out_ptr,
                d_part_out_ref.as_mut_ptr(),
                d_part_max_ref.as_mut_ptr(),
                d_part_lse_ref.as_mut_ptr(),
                seq_q as i32, seq_k as i32,
                N_Q_HEADS as i32, N_KV_HEADS as i32, HEAD_DIM as i32,
                scale, pos_start,
                qhpt, cs, cs,
                d_scratch.as_ptr(),
                (d_scratch.as_ptr() as *const u16).wrapping_add(scratch_sz_per_half),
                d_ref_bt.as_ptr(),
                seq_k as i32, // page_size = seq_k (single page)
                0, // fa_layer_rank
                0, // window_len = 0 = no SWA mask (Qwen)
            )
        };
        assert_eq!(rc, 0, "ref bf16 SDP (paged) rc={rc} (qhpt={qhpt} cs={cs})");
    };
    for _ in 0..2 {
        do_ref_call(d_out_ref.as_mut_ptr());
    }
    gpu.sync();
    // Final REF call: zero the scratch + output buffers freshly so the result
    // we compare against the fused path is from a clean slate (no stale lingerers).
    zero_buf(&d_part_out_ref, part_out_sz);
    zero_buf(&d_part_max_ref, part_scalar_sz);
    zero_buf(&d_part_lse_ref, part_scalar_sz);
    zero_buf(&d_out_ref, q_sz);
    let t_ref_start = std::time::Instant::now();
    do_ref_call(d_out_ref.as_mut_ptr());
    gpu.sync();
    let ref_ms = t_ref_start.elapsed().as_secs_f64() * 1000.0;
    let mut h_out_ref = vec![0f32; q_sz];
    d_out_ref.copy_to_host(&mut h_out_ref).unwrap();
    // Snapshot the REF phase1 scratch for later element-wise compare against
    // the fused path's phase1 scratch.
    let mut h_part_out_ref = vec![0f32; part_out_sz];
    let mut h_part_max_ref = vec![0f32; part_scalar_sz];
    let mut h_part_lse_ref = vec![0f32; part_scalar_sz];
    d_part_out_ref.copy_to_host(&mut h_part_out_ref).unwrap();
    d_part_max_ref.copy_to_host(&mut h_part_max_ref).unwrap();
    d_part_lse_ref.copy_to_host(&mut h_part_lse_ref).unwrap();

    // ---- Fused path: directly consume packed buffers. SEPARATE phase1
    // scratch buffers so we can compare against the REF phase1 scratch
    // element-wise (catches drift that the phase2 reduction may average out).
    let d_out_fused = gpu.alloc::<f32>(q_sz).unwrap();
    let d_part_out_fused = gpu.alloc::<f32>(part_out_sz).unwrap();
    let d_part_max_fused = gpu.alloc::<f32>(part_scalar_sz).unwrap();
    let d_part_lse_fused = gpu.alloc::<f32>(part_scalar_sz).unwrap();

    // Warm the kernel (first call carries one-shot JIT / driver setup that
    // is irrelevant for steady-state TPS).
    let warm_iters = 2;
    for _ in 0..warm_iters {
        let _ = unsafe {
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
                d_bt.as_ptr(),
                PAGE_SIZE as i32,
                0,
            )
        };
    }
    gpu.sync();

    // Final timed FUSED call: zero ALL its scratch + output buffers first so
    // we know the kernel writes a complete result and any compare-failure
    // is real divergence rather than leftover stale content.
    zero_buf(&d_part_out_fused, part_out_sz);
    zero_buf(&d_part_max_fused, part_scalar_sz);
    zero_buf(&d_part_lse_fused, part_scalar_sz);
    zero_buf(&d_out_fused, q_sz);

    let t_fused_start = std::time::Instant::now();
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
            d_bt.as_ptr(),
            PAGE_SIZE as i32,
            0,  // fa_layer_rank — caller pre-offsets pool ptr (single-layer ULT, no offset).
        )
    };
    gpu.sync();
    let fused_ms = t_fused_start.elapsed().as_secs_f64() * 1000.0;
    assert_eq!(rc, 0, "fused TQ SDP rc={rc} (qhpt={qhpt} cs={cs})");
    let mut h_out_fused = vec![0f32; q_sz];
    d_out_fused.copy_to_host(&mut h_out_fused).unwrap();
    let mut h_part_out_fused = vec![0f32; part_out_sz];
    let mut h_part_max_fused = vec![0f32; part_scalar_sz];
    let mut h_part_lse_fused = vec![0f32; part_scalar_sz];
    d_part_out_fused.copy_to_host(&mut h_part_out_fused).unwrap();
    d_part_max_fused.copy_to_host(&mut h_part_max_fused).unwrap();
    d_part_lse_fused.copy_to_host(&mut h_part_lse_fused).unwrap();

    // ---- Steady-state perf: amortize sync overhead across N iterations.
    // Single-shot timing is dominated by sync RTT (~0.3-0.5 ms). For BW%
    // measurement we need many iterations + one final sync.
    let perf_iters: usize = std::env::var("LAIATH_ULT_PERF_ITERS")
        .ok()
        .and_then(|v| v.parse().ok())
        .unwrap_or(32);
    let t_perf_start = std::time::Instant::now();
    for _ in 0..perf_iters {
        let _ = unsafe {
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
                d_bt.as_ptr(),
                PAGE_SIZE as i32,
                0,
            )
        };
    }
    gpu.sync();
    let perf_total_ms = t_perf_start.elapsed().as_secs_f64() * 1000.0;
    let fused_ms_steady = perf_total_ms / perf_iters as f64;

    // ---- Steady-state perf for the REF (decompress + bf16 SDP) path so the
    // [SWEEP] line can emit a fair fused/ref ratio. Same iter count, same
    // amortized-sync methodology as the fused path above. We re-use the
    // already-warmed `do_ref_call` closure (called twice during warmup
    // earlier; final do_ref_call after that). Output buffer is overwritten
    // every iter — we don't care about its content here, just the timing.
    let t_ref_perf_start = std::time::Instant::now();
    for _ in 0..perf_iters {
        do_ref_call(d_out_ref.as_mut_ptr());
    }
    gpu.sync();
    let ref_perf_total_ms = t_ref_perf_start.elapsed().as_secs_f64() * 1000.0;
    let ref_ms_steady = ref_perf_total_ms / perf_iters as f64;

    // Compute achieved BW: 1 session × 1 layer × seq_k tokens × N_KV_HEADS
    //                     × (KEY_PACKED_BYTES + VALUE_PACKED_BYTES) read.
    let bytes_read = (seq_k * N_KV_HEADS * (KEY_PACKED_BYTES + VALUE_PACKED_BYTES)) as f64;
    let achieved_gbs = bytes_read / (fused_ms_steady * 1.0e6);
    // Hardware: Intel Arc B390 = PTL iGPU (NOT discrete Arc B-series). Measured
    // peak DRAM bandwidth on this part is ~105 GB/s (system memory, shared with
    // CPU), NOT the 456 GB/s discrete-Arc HBM/GDDR figure. Using the discrete
    // figure as the BW% denominator under-reports kernel efficiency by ~4.3×
    // and lets architecturally-saturated kernels look like they have headroom
    // they don't have. 105 GB/s is the correct ceiling for B390 PTL iGPU —
    // confirmed by the per-iteration ULT measurements vs `clpeak --memory`
    // (see WL-08 32K bench notes).
    const PEAK_GBS: f64 = 105.0;
    let bw_pct = 100.0 * achieved_gbs / PEAK_GBS;
    println!(
        "  steady-state ({perf_iters} iters, 1 final sync): \
         fused_ms_per_iter={fused_ms_steady:.4} \
         bytes_read={bytes_read:.0} \
         achieved={achieved_gbs:.2} GB/s \
         BW%={bw_pct:.2}%",
    );

    // ---- Compare element-wise across phase1 (intermediate per-chunk
    // partials) and phase2 (final reduced output).
    let nan_ref = count_nans(&h_out_ref);
    let nan_fused = count_nans(&h_out_fused);
    println!("  ref   ms (incl 1× sync): {ref_ms:8.3}   NaN/Inf: {nan_ref}");
    println!("  fused ms (incl 1× sync): {fused_ms:8.3}   NaN/Inf: {nan_fused}");

    println!("  -- phase1 (per-chunk partials, ref vs fused) --");
    let _r_phase1_out = compare_elementwise(
        "ref_phase1_out", "fused_phase1_out",
        &h_part_out_ref, &h_part_out_fused,
    );
    let _r_phase1_max = compare_elementwise(
        "ref_phase1_max", "fused_phase1_max",
        &h_part_max_ref, &h_part_max_fused,
    );
    let _r_phase1_lse = compare_elementwise(
        "ref_phase1_lse", "fused_phase1_lse",
        &h_part_lse_ref, &h_part_lse_fused,
    );

    println!("  -- phase2 (final reduced output, ref vs fused) --");
    let r_phase2 = compare_elementwise(
        "ref_phase2", "fused_phase2",
        &h_out_ref, &h_out_fused,
    );

    assert_eq!(nan_fused, 0, "fused output has {nan_fused} NaN/Inf");
    assert!(r_phase2.cossim.is_finite(), "cossim is not finite: {}", r_phase2.cossim);

    // Single-line parseable sweep record consumed by `tq_paged_sdp_cs_full_sweep`
    // and any post-processing scripts. Grep `[SWEEP]` and split by whitespace.
    // Emits BOTH the steady-state ref ms AND the steady-state fused ms (same
    // iter count, same amortized-sync methodology) plus their ratio so a
    // post-processing script can identify shapes where TQ-fused > 1.05× bf16 ref.
    let ratio = fused_ms_steady / ref_ms_steady.max(1e-9);
    println!(
        "[SWEEP] M={M} qhpt={qhpt} seq_k={seq_k} cs={cs} sp_blk={sp_blk} \
         chunk_num={chunk_num} ref_ms={ref_ms_steady:.4} fused_ms={fused_ms_steady:.4} \
         ratio={ratio:.4} gbs={achieved_gbs:.3} bw_pct={bw_pct:.3} cossim={cossim:.6}",
        M = seq_q,
        cossim = r_phase2.cossim,
    );

    (r_phase2.cossim, ref_ms, fused_ms)
}

// ---------------------------------------------------------------------------
// Test cases — span the production dispatch shapes.
//
// Verify hot path uses qhpt by seq_q: 1→2, 2→4, 3→6, 4→4 (see
// `fa_decode_sdp_with_paging` in engine-base/src/model/layers/attention.rs).
// We sweep across small (1K) for fast cossim debug, mid (8K), and large (32K)
// — the WL-08 batched-verify production size — at each verify shape.
// ---------------------------------------------------------------------------

fn ult_assert(cs_val: f32, threshold: f32, label: &str) {
    assert!(
        cs_val >= threshold,
        "{label}: cossim {cs_val:.6} < threshold {threshold:.6}",
    );
}

// Hard cossim gate. 0.9999 (4 nines) is tighter than the original 0.999
// threshold — the latter accepted the buggy pre-multiply-scale kernel even
// though MTP accept rate dropped 11.7 pp on real prompts. With the post-
// multiply scale fix the math is reduced to the same fp32 accumulation
// order as the bf16 reference path, so 4 nines should hold easily.
const COSSIM_GATE: f32 = 0.9999;

#[laiath_test_macros::laiath_test(wl="ALL", suite="CI,Nightly", tier="T2", status="blocked", needs_gpu="inference", model="model-agnostic", feature="A1-kv-quant", exe="none", api="none")]
#[test]
fn fused_tq_sdp_seq1024_qhpt6_seq3() {
    // Verify M=3 shape at seq_k=1K (smoke; fast feedback). No-SLM path (sp_blk=cs).
    let (cs_val, _, _) = run_fused_vs_decompress(3, 6, 128, 128, 1024, "verify-M=3 seq=1K");
    ult_assert(cs_val, COSSIM_GATE, "verify-M=3 seq=1K");
}

#[laiath_test_macros::laiath_test(wl="ALL", suite="CI,Nightly", tier="T2", status="blocked", needs_gpu="inference", model="model-agnostic", feature="A1-kv-quant", exe="none", api="none")]
#[test]
fn fused_tq_sdp_seq8192_qhpt6_seq3() {
    // Verify M=3 at 8K — mid-range; covers the chunked CS=256 path.
    let (cs_val, _, _) = run_fused_vs_decompress(3, 6, 256, 256, 8192, "verify-M=3 seq=8K");
    ult_assert(cs_val, COSSIM_GATE, "verify-M=3 seq=8K");
}

#[laiath_test_macros::laiath_test(wl="ALL", suite="CI,Nightly", tier="T2", status="blocked", needs_gpu="inference", model="model-agnostic", feature="A1-kv-quant", exe="none", api="none")]
#[test]
fn fused_tq_sdp_seq32768_qhpt6_seq3() {
    // Verify M=3 at the WL-08 production 32K. CS must stay ≤ 1024 with
    // chunk_num ≤ 64 — at 32K, cs=512 gives chunk_num=64 (boundary).
    let (cs_val, ref_ms, fused_ms) = run_fused_vs_decompress(
        3, 6, 1024, 1024, 32768, "verify-M=3 seq=32K",
    );
    ult_assert(cs_val, COSSIM_GATE, "verify-M=3 seq=32K");
    let speedup = ref_ms / fused_ms.max(1e-6);
    println!("  speedup ref/fused (single shot, includes sync): {speedup:.2}×");
}

#[laiath_test_macros::laiath_test(wl="ALL", suite="CI,Nightly", tier="T2", status="blocked", needs_gpu="inference", model="model-agnostic", feature="A1-kv-quant", exe="none", api="none")]
#[test]
fn fused_tq_sdp_seq1024_qhpt2_seq1() {
    // AR / draft seq_q=1, qhpt=2. Smoke at 1K.
    let (cs_val, _, _) = run_fused_vs_decompress(1, 2, 128, 128, 1024, "AR/draft seq=1K");
    ult_assert(cs_val, COSSIM_GATE, "AR/draft seq=1K");
}

#[laiath_test_macros::laiath_test(wl="ALL", suite="CI,Nightly", tier="T2", status="blocked", needs_gpu="inference", model="model-agnostic", feature="A1-kv-quant", exe="none", api="none")]
#[test]
fn fused_tq_sdp_seq8192_qhpt4_seq2() {
    // Verify M=2 at 8K.
    let (cs_val, _, _) = run_fused_vs_decompress(2, 4, 256, 256, 8192, "verify-M=2 seq=8K");
    ult_assert(cs_val, COSSIM_GATE, "verify-M=2 seq=8K");
}

#[laiath_test_macros::laiath_test(wl="ALL", suite="CI,Nightly", tier="T2", status="blocked", needs_gpu="inference", model="model-agnostic", feature="A1-kv-quant", exe="none", api="none")]
#[test]
fn fused_tq_sdp_seq8192_qhpt4_seq4() {
    // Verify M=4 at 8K.
    let (cs_val, _, _) = run_fused_vs_decompress(4, 4, 256, 256, 8192, "verify-M=4 seq=8K");
    ult_assert(cs_val, COSSIM_GATE, "verify-M=4 seq=8K");
}

// === NEW: production verify-M=2 at the WL-08 32K shape =====================
//
// The user A/B ran B=1 1K-prompt looping verify with `--mtp-draft-size 2`
// (M=2, qhpt=4). That production shape was NOT covered by the previous ULT
// matrix — only seq=8K M=2 was. We now add the WL-08 hot-path 32K shape so
// any drift specific to M=2 + qhpt=4 + CS=1024 is caught.
#[laiath_test_macros::laiath_test(wl="ALL", suite="CI,Nightly", tier="T2", status="blocked", needs_gpu="inference", model="model-agnostic", feature="A1-kv-quant", exe="none", api="none")]
#[test]
fn fused_tq_sdp_seq32768_qhpt4_seq2() {
    let (cs_val, ref_ms, fused_ms) = run_fused_vs_decompress(
        2, 4, 1024, 1024, 32768, "verify-M=2 seq=32K (WL-08 production)",
    );
    ult_assert(cs_val, COSSIM_GATE, "verify-M=2 seq=32K");
    let speedup = ref_ms / fused_ms.max(1e-6);
    println!("  speedup ref/fused (single shot, includes sync): {speedup:.2}×");
}

// === SLM intra-chunk reduce variants (CS/SPB=2) =============================
//
// The cooperative SLM reduce path (skip-self layout,
// sdp_decode_multiq_v2_lgrf.cpp:371-482) doubles thread-WG count per chunk
// at the cost of one round-trip through SLM per pair of sp_blks. The fused
// kernel mirrors the bf16 ref's reduce ordering exactly, so cossim must
// hold at the same 0.9999 gate as the no-SLM path.
//
// SLM budget (skip-self, reduce_slots = 1):
//   QLEN=1 (Q_AXIS=8)  →  ~8 KB
//   QLEN=2 (Q_AXIS=16) → ~16 KB
//   QLEN=3 (Q_AXIS=24) → ~24 KB
//   QLEN=4 (Q_AXIS=32) → ~32 KB
// All comfortably under PTL/B390 64 KB SLM cap.

#[laiath_test_macros::laiath_test(wl="ALL", suite="CI,Nightly", tier="T2", status="blocked", needs_gpu="inference", model="model-agnostic", feature="A1-kv-quant", exe="none", api="none")]
#[test]
fn fused_tq_sdp_seq32768_qhpt6_seq3_slm2x() {
    // 32K verify M=3, CS=1024 / SPB=512 → sp_blk_num_per_t=2. WG dim 1
    // doubles to 2 threads/chunk, doubling chunk-dim occupancy on B390.
    let (cs_val, ref_ms, fused_ms) = run_fused_vs_decompress(
        3, 6, 1024, 512, 32768, "verify-M=3 seq=32K SLM2x",
    );
    ult_assert(cs_val, COSSIM_GATE, "verify-M=3 seq=32K SLM2x");
    let speedup = ref_ms / fused_ms.max(1e-6);
    println!("  speedup ref/fused (single shot, includes sync): {speedup:.2}×");
}

#[laiath_test_macros::laiath_test(wl="ALL", suite="CI,Nightly", tier="T2", status="blocked", needs_gpu="inference", model="model-agnostic", feature="A1-kv-quant", exe="none", api="none")]
#[test]
fn fused_tq_sdp_seq32768_qhpt4_seq2_slm2x() {
    // 32K verify M=2, CS=1024 / SPB=512 → sp_blk_num_per_t=2.
    let (cs_val, ref_ms, fused_ms) = run_fused_vs_decompress(
        2, 4, 1024, 512, 32768, "verify-M=2 seq=32K SLM2x",
    );
    ult_assert(cs_val, COSSIM_GATE, "verify-M=2 seq=32K SLM2x");
    let speedup = ref_ms / fused_ms.max(1e-6);
    println!("  speedup ref/fused (single shot, includes sync): {speedup:.2}×");
}

#[laiath_test_macros::laiath_test(wl="ALL", suite="CI,Nightly", tier="T2", status="blocked", needs_gpu="inference", model="model-agnostic", feature="A1-kv-quant", exe="none", api="none")]
#[test]
fn fused_tq_sdp_seq32768_qhpt4_seq4_slm2x() {
    // 32K verify M=4, CS=1024 / SPB=512 → sp_blk_num_per_t=2.
    let (cs_val, ref_ms, fused_ms) = run_fused_vs_decompress(
        4, 4, 1024, 512, 32768, "verify-M=4 seq=32K SLM2x",
    );
    ult_assert(cs_val, COSSIM_GATE, "verify-M=4 seq=32K SLM2x");
    let speedup = ref_ms / fused_ms.max(1e-6);
    println!("  speedup ref/fused (single shot, includes sync): {speedup:.2}×");
}

#[laiath_test_macros::laiath_test(wl="ALL", suite="CI,Nightly", tier="T2", status="blocked", needs_gpu="inference", model="model-agnostic", feature="A1-kv-quant", exe="none", api="none")]
#[test]
fn fused_tq_sdp_seq32768_qhpt2_seq1_slm2x() {
    // 32K AR/draft seq_q=1, qhpt=2, CS=1024 / SPB=512.
    let (cs_val, ref_ms, fused_ms) = run_fused_vs_decompress(
        1, 2, 1024, 512, 32768, "AR/draft seq=32K SLM2x",
    );
    ult_assert(cs_val, COSSIM_GATE, "AR/draft seq=32K SLM2x");
    let speedup = ref_ms / fused_ms.max(1e-6);
    println!("  speedup ref/fused (single shot, includes sync): {speedup:.2}×");
}

#[laiath_test_macros::laiath_test(wl="ALL", suite="CI,Nightly", tier="T2", status="blocked", needs_gpu="inference", model="model-agnostic", feature="A1-kv-quant", exe="none", api="none")]
#[test]
fn fused_tq_sdp_seq1024_qhpt6_seq3_slm2x() {
    // 1K verify M=3, CS=128 / SPB=64. Smoke gate for the SLM-reduce path
    // at the smallest production-relevant chunk size.
    let (cs_val, _, _) = run_fused_vs_decompress(
        3, 6, 128, 64, 1024, "verify-M=3 seq=1K SLM2x",
    );
    ult_assert(cs_val, COSSIM_GATE, "verify-M=3 seq=1K SLM2x");
}

// === Sweep tests — find best (qhpt × cs) per (seq_k × seq_q). ==============
//
// The dispatch table in the kernel pins:
//   QLEN=1 → qhpt=2; QLEN=2 → qhpt=4; QLEN=3 → qhpt=6; QLEN=4 → qhpt=4.
// CS ∈ {128, 256, 512, 1024} per QLEN. We can only sweep CS for each
// (seq_k, QLEN, qhpt) combo (qhpt is pinned at the dispatch level).
//
// Invocation:
//   cargo test -p laiath-kernels --release --features sycl \
//       --test gpu_turboquant_paged_sdp_ult tq_sweep_cs -- --nocapture
//
// Reads `LAIATH_ULT_PERF_ITERS` env var to set steady-state iteration count.
#[laiath_test_macros::laiath_test(wl="ALL", suite="CI,Nightly", tier="T2", status="blocked", needs_gpu="inference", model="model-agnostic", feature="A1-kv-quant", exe="none", api="none")]
#[test]
fn tq_sweep_cs_seq32k_m3() {
    // seq_q=3, qhpt=6 — verify M=3 at 32K. CS=512 at 32K → chunk_num=64
    // (boundary, exactly the dispatch limit). CS=1024 → chunk_num=32 (the
    // engine production config). CS=256 would give chunk_num=128 which
    // exceeds the dispatch table limit of 64 chunks.
    println!("\n=== SWEEP: 32K verify-M=3 (seq_q=3, qhpt=6) ===");
    for &cs in &[512i32, 1024i32] {
        let attend_len = 32768i32;
        let chunk_num = (attend_len + cs - 1) / cs;
        if chunk_num > 64 { continue; }
        let (cs_val, _, _) = run_fused_vs_decompress(
            3, 6, cs, cs, 32768, &format!("sweep 32K M=3 cs={cs}"),
        );
        ult_assert(cs_val, COSSIM_GATE, &format!("sweep 32K M=3 cs={cs}"));
    }
}

#[laiath_test_macros::laiath_test(wl="ALL", suite="CI,Nightly", tier="T2", status="blocked", needs_gpu="inference", model="model-agnostic", feature="A1-kv-quant", exe="none", api="none")]
#[test]
fn tq_sweep_cs_seq32k_m2() {
    println!("\n=== SWEEP: 32K verify-M=2 (seq_q=2, qhpt=4) ===");
    for &cs in &[1024i32] {
        let attend_len = 32768i32;
        let chunk_num = (attend_len + cs - 1) / cs;
        if chunk_num > 64 { continue; }
        let (cs_val, _, _) = run_fused_vs_decompress(
            2, 4, cs, cs, 32768, &format!("sweep 32K M=2 cs={cs}"),
        );
        ult_assert(cs_val, COSSIM_GATE, &format!("sweep 32K M=2 cs={cs}"));
    }
}

#[laiath_test_macros::laiath_test(wl="ALL", suite="CI,Nightly", tier="T2", status="blocked", needs_gpu="inference", model="model-agnostic", feature="A1-kv-quant", exe="none", api="none")]
#[test]
fn tq_sweep_cs_seq32k_m4() {
    println!("\n=== SWEEP: 32K verify-M=4 (seq_q=4, qhpt=4) ===");
    for &cs in &[1024i32] {
        let attend_len = 32768i32;
        let chunk_num = (attend_len + cs - 1) / cs;
        if chunk_num > 64 { continue; }
        let (cs_val, _, _) = run_fused_vs_decompress(
            4, 4, cs, cs, 32768, &format!("sweep 32K M=4 cs={cs}"),
        );
        ult_assert(cs_val, COSSIM_GATE, &format!("sweep 32K M=4 cs={cs}"));
    }
}

#[laiath_test_macros::laiath_test(wl="ALL", suite="CI,Nightly", tier="T2", status="blocked", needs_gpu="inference", model="model-agnostic", feature="A1-kv-quant", exe="none", api="none")]
#[test]
fn tq_sweep_cs_seq32k_ar() {
    println!("\n=== SWEEP: 32K AR/draft (seq_q=1, qhpt=2) ===");
    for &cs in &[1024i32] {
        let attend_len = 32768i32 + 1; // pos_start + seq_q
        let chunk_num = (attend_len + cs - 1) / cs;
        if chunk_num > 64 { continue; }
        let (cs_val, _, _) = run_fused_vs_decompress(
            1, 2, cs, cs, 32768, &format!("sweep 32K AR cs={cs}"),
        );
        ult_assert(cs_val, COSSIM_GATE, &format!("sweep 32K AR cs={cs}"));
    }
}

#[laiath_test_macros::laiath_test(wl="ALL", suite="CI,Nightly", tier="T2", status="blocked", needs_gpu="inference", model="model-agnostic", feature="A1-kv-quant", exe="none", api="none")]
#[test]
fn tq_sweep_qhpt_32k_m3() {
    // Sweep qhpt for QLEN=3 at 32K seq_k. cs=1024 (chunk_num=32). Diagnostic:
    //  - Lower qhpt: more axis_groups → more threads per WG, but more redundant
    //    K/V loads / unpack. Higher L2 pressure.
    //  - Higher qhpt: fewer threads per WG, more amortization of K/V load
    //    across axes. Risk: register spill (kicks in hard at qhpt=8).
    //
    // 2026-05-26 sweep finding: qhpt=6 is the sweet spot at 32K cs=1024.
    // Engine dispatch already pins qhpt=6 for QLEN=3 (verify M=3) — sweep
    // confirms this is correct.
    //
    // qhpt=24 was excluded — vISA backend register-allocator rejects it.
    println!("\n=== SWEEP: 32K M=3 qhpt sweep (cs=1024) ===");
    for &qhpt in &[2i32, 3, 4, 6, 8, 12] {
        let (cs_val, _, _) = run_fused_vs_decompress(
            3, qhpt, 1024, 1024, 32768, &format!("M=3 32K qhpt={qhpt}"),
        );
        ult_assert(cs_val, COSSIM_GATE, &format!("M=3 32K qhpt={qhpt}"));
    }
}

#[laiath_test_macros::laiath_test(wl="ALL", suite="CI,Nightly", tier="T2", status="blocked", needs_gpu="inference", model="model-agnostic", feature="A1-kv-quant", exe="none", api="none")]
#[test]
fn tq_sweep_seq_kverification_curve() {
    // Verify M=3 across seq_k ∈ {1K, 4K, 8K, 16K, 32K}. Confirms BW% scales
    // with seq_k (kernel arithmetic intensity is independent of seq_k once
    // chunk_num × launch overhead is amortized).
    println!("\n=== SWEEP: seq_k curve, verify M=3 (qhpt=6) ===");
    for &(seq_k, cs) in &[
        (1024usize, 128i32),
        (4096usize, 256i32),
        (8192usize, 256i32),
        (16384usize, 512i32),
        (32768usize, 1024i32),
    ] {
        let (cs_val, _, _) = run_fused_vs_decompress(
            3, 6, cs, cs, seq_k, &format!("M=3 seq={seq_k} cs={cs}"),
        );
        ult_assert(cs_val, COSSIM_GATE, &format!("M=3 seq={seq_k} cs={cs}"));
    }
}

#[laiath_test_macros::laiath_test(wl="ALL", suite="CI,Nightly", tier="T2", status="blocked", needs_gpu="inference", model="model-agnostic", feature="A1-kv-quant", exe="none", api="none")]
#[test]
fn tq_sweep_slm_perf_32k_m3() {
    // Side-by-side SLM=on vs SLM=off perf comparison at 32K M=3.
    // Reads LAIATH_ULT_PERF_ITERS for steady-state iter count.
    println!("\n=== SLM PERF: 32K verify-M=3 (qhpt=6, cs=1024) ===");
    let (cs0, _, ms0) = run_fused_vs_decompress(
        3, 6, 1024, 1024, 32768, "M=3 32K SLM-off (sp_blk=cs)",
    );
    ult_assert(cs0, COSSIM_GATE, "M=3 32K SLM-off");
    let (cs1, _, ms1) = run_fused_vs_decompress(
        3, 6, 1024, 512, 32768, "M=3 32K SLM-2x (sp_blk=cs/2)",
    );
    ult_assert(cs1, COSSIM_GATE, "M=3 32K SLM-2x");
    let speedup = ms0 / ms1.max(1e-6);
    println!("  SLM-off: {ms0:.4} ms (single-shot)");
    println!("  SLM-2x : {ms1:.4} ms (single-shot)");
    println!("  speedup SLM-off → SLM-2x: {speedup:.2}×");
}

// Cross seq_k SLM perf curve: confirms the architectural ceiling claim.
// At 32K the kernel is occupancy-saturated already (256 WGs × 4 threads =
// 1024 SIMD threads ≈ B390's ~1600 slot capacity); SLM reduce only adds
// round-trip overhead. At smaller seq_k where chunk_num × HEADKV × axis_groups
// is well below capacity, SLM reduce *might* help — this test quantifies it.
#[laiath_test_macros::laiath_test(wl="ALL", suite="CI,Nightly", tier="T2", status="blocked", needs_gpu="inference", model="model-agnostic", feature="A1-kv-quant", exe="none", api="none")]
#[test]
fn tq_sweep_slm_perf_curve_m3() {
    println!("\n=== SLM PERF CURVE: verify-M=3 (qhpt=6) — SLM-off vs SLM-2x ===");
    println!("  cols: seq_k  cs   slm-off ms   slm-2x ms   speedup");
    for &(seq_k, cs) in &[
        (1024usize, 128i32),
        (4096usize, 256i32),
        (8192usize, 256i32),
        (16384usize, 512i32),
        (32768usize, 1024i32),
    ] {
        let (_, _, ms0) = run_fused_vs_decompress(
            3, 6, cs, cs, seq_k,
            &format!("seq={seq_k} SLM-off"),
        );
        let (_, _, ms1) = run_fused_vs_decompress(
            3, 6, cs, cs / 2, seq_k,
            &format!("seq={seq_k} SLM-2x"),
        );
        let speedup = ms0 / ms1.max(1e-6);
        println!("  {seq_k:>5}  {cs:>4}  {ms0:>10.4}  {ms1:>10.4}  {speedup:>5.2}×");
    }
}

// === FULL chunk-size + SLM sweep =============================================
//
// Sweeps the entire `(M, seq_k, cs, sp_blk)` grid the kernel dispatch table
// supports (esimd_attention_turboquant_decode_paged_v2_lgrf.cpp:780+) so we
// can decide whether the engine's auto-select rule at
// `crates/laiath-engine-base/src/model/forward.rs:6228-6231` (currently:
// cs=128 if attend≤8K, 256 if ≤16K, 512 if ≤32K, else 1024) is optimal on PTL.
//
// Round-3 ULT data (32K M=3) showed cs=1024 (chunk_num=32) at 1.89 ms vs
// cs=512 (chunk_num=64) at 2.02 ms — i.e. lower occupancy was 7% FASTER,
// contradicting the "max occupancy" assumption baked into the rule.
// This sweep maps the whole production hot path so the rule can be revisited
// in a follow-up commit.
//
// Grid (per task brief):
//   M ∈ {1, 2, 3, 4}, qhpt ∈ {2, 4, 6, 4} respectively.
//   seq_k ∈ {1024, 4096, 8192, 16384, 32768}
//   cs ∈ {128, 256, 512, 1024}
//   sp_blk ∈ {cs (no-SLM), cs/2 (SLM-on)}
//   Skip combos where chunk_num = ceil(seq_k/cs) > 64.
//
// Steady-state iters: 100 (best-of via the timing already done by
// `run_fused_vs_decompress`; LAIATH_ULT_PERF_ITERS=100 expected).
//
// Each combo emits a `[SWEEP]` line via `run_fused_vs_decompress`, which a
// post-processing script (`grep '\[SWEEP\]' laiath/cs_sweep_full.log`)
// converts to CSV.
//
// Marked `#[ignore]` so default `cargo test` does not hit it; explicitly
// invoke via:
//   cargo test --release -p laiath-kernels --features sycl \
//     --test gpu_turboquant_paged_sdp_ult tq_paged_sdp_cs_full_sweep \
//     -- --nocapture --ignored --test-threads=1
// Helper: run the full (seq_k × cs × sp_blk) sweep for a single (seq_q, qhpt).
// Split into per-M tests below because long single-process sweeps occasionally
// hit a SYCL runtime / driver fault midway (observed once at M=4 16K cs=256
// after ~127 successful combos in the same process). Per-M splits keep the
// sweep robust without changing kernel state.
fn full_sweep_one_m(seq_q: usize, qhpt: i32) {
    let seq_ks: &[usize] = &[1024, 4096, 8192, 16384, 32768];
    let css: &[i32] = &[128, 256, 512, 1024];

    let mut total = 0usize;
    let mut skipped = 0usize;
    for &seq_k in seq_ks {
        for &cs in css {
            let attend_len = seq_k as i32; // pos_start + seq_q == seq_k
            let chunk_num = (attend_len + cs - 1) / cs;
            if chunk_num > 64 {
                println!(
                    "[SKIP] M={seq_q} qhpt={qhpt} seq_k={seq_k} cs={cs} \
                     chunk_num={chunk_num} > 64 (out of dispatch table)",
                );
                skipped += 1;
                continue;
            }
            // Two sp_blk values per cs: cs (no-SLM) and cs/2 (SLM-on).
            // SLM-on with cs=128 → sp_blk=64, which IS in the dispatch
            // table (DISPATCH_TQ_LGRF_PAGED(*, *, 64, 128)).
            for &sp_blk in &[cs, cs / 2] {
                if sp_blk < 1 || cs % sp_blk != 0 {
                    continue; // defensive; shouldn't happen for our css
                }
                let label = format!(
                    "fullsweep M={seq_q} seq_k={seq_k} cs={cs} sp_blk={sp_blk}",
                );
                let (cs_val, _, _) = run_fused_vs_decompress(
                    seq_q, qhpt, cs, sp_blk, seq_k, &label,
                );
                ult_assert(cs_val, COSSIM_GATE, &label);
                total += 1;
            }
        }
    }
    println!(
        "\n=== FULL CS SWEEP M={seq_q} done: {total} combos measured, {skipped} skipped ===",
    );
}

#[laiath_test_macros::laiath_test(wl="ALL", suite="CI,Nightly", tier="T2", status="blocked", needs_gpu="inference", model="model-agnostic", feature="A1-kv-quant", exe="none", api="none")]
#[test]
#[ignore]
fn tq_paged_sdp_cs_full_sweep_m1() {
    println!("\n=== FULL CS SWEEP M=1 (qhpt=2) ===");
    full_sweep_one_m(1, 2);
}

#[laiath_test_macros::laiath_test(wl="ALL", suite="CI,Nightly", tier="T2", status="blocked", needs_gpu="inference", model="model-agnostic", feature="A1-kv-quant", exe="none", api="none")]
#[test]
#[ignore]
fn tq_paged_sdp_cs_full_sweep_m2() {
    println!("\n=== FULL CS SWEEP M=2 (qhpt=4) ===");
    full_sweep_one_m(2, 4);
}

#[laiath_test_macros::laiath_test(wl="ALL", suite="CI,Nightly", tier="T2", status="blocked", needs_gpu="inference", model="model-agnostic", feature="A1-kv-quant", exe="none", api="none")]
#[test]
#[ignore]
fn tq_paged_sdp_cs_full_sweep_m3() {
    println!("\n=== FULL CS SWEEP M=3 (qhpt=6) ===");
    full_sweep_one_m(3, 6);
}

#[laiath_test_macros::laiath_test(wl="ALL", suite="CI,Nightly", tier="T2", status="blocked", needs_gpu="inference", model="model-agnostic", feature="A1-kv-quant", exe="none", api="none")]
#[test]
#[ignore]
fn tq_paged_sdp_cs_full_sweep_m4() {
    println!("\n=== FULL CS SWEEP M=4 (qhpt=4) ===");
    full_sweep_one_m(4, 4);
}

// Continuation test for `tq_paged_sdp_cs_full_sweep` — covers only the M=4
// combos at seq_k ∈ {16384, 32768} that the first run failed to reach due to
// a SYCL runtime crash on (M=4, seq_k=16384, cs=256, sp_blk=128). Splitting
// into a second test ensures process state is fresh and any driver / JIT
// caching artifact from the long sweep doesn't carry over.
//
// Skipped on the first sweep (driver crash mid-run after this point):
//   M=4 seq_k=16384 cs=256 sp_blk=128
//   M=4 seq_k=16384 cs=512  sp_blk={512, 256}
//   M=4 seq_k=16384 cs=1024 sp_blk={1024, 512}
//   M=4 seq_k=32768 cs=512  sp_blk={512, 256}
//   M=4 seq_k=32768 cs=1024 sp_blk={1024, 512}
//
// Same `[SWEEP]` line format so the post-processor can concat both logs.
#[laiath_test_macros::laiath_test(wl="ALL", suite="CI,Nightly", tier="T2", status="blocked", needs_gpu="inference", model="model-agnostic", feature="A1-kv-quant", exe="none", api="none")]
#[test]
#[ignore]
fn tq_paged_sdp_cs_full_sweep_m4_tail() {
    println!("\n=== FULL CS SWEEP — M=4 tail (seq_k ∈ {{16384, 32768}}) ===");
    let qhpt = 4i32;
    let seq_q = 4usize;
    let entries: &[(usize, i32, i32)] = &[
        // (seq_k, cs, sp_blk)
        (16384, 256, 128),
        (16384, 512, 512),
        (16384, 512, 256),
        (16384, 1024, 1024),
        (16384, 1024, 512),
        (32768, 512, 512),
        (32768, 512, 256),
        (32768, 1024, 1024),
        (32768, 1024, 512),
    ];
    for &(seq_k, cs, sp_blk) in entries {
        let attend_len = seq_k as i32;
        let chunk_num = (attend_len + cs - 1) / cs;
        if chunk_num > 64 {
            println!(
                "[SKIP] M={seq_q} qhpt={qhpt} seq_k={seq_k} cs={cs} \
                 chunk_num={chunk_num} > 64",
            );
            continue;
        }
        let label = format!(
            "fullsweep-tail M={seq_q} seq_k={seq_k} cs={cs} sp_blk={sp_blk}",
        );
        let (cs_val, _, _) = run_fused_vs_decompress(
            seq_q, qhpt, cs, sp_blk, seq_k, &label,
        );
        ult_assert(cs_val, COSSIM_GATE, &label);
    }
    println!("=== FULL CS SWEEP M=4 tail done ===");
}

// =============================================================================
// TQ-fused vs bf16-PAGED-multi-Q baseline benchmark
// =============================================================================
//
// Production fast_batched_verify in fa362f95 dispatches:
//   - TQ KV format -> laiath_esimd_gqa_attention_turboquant_paged_v2_lgrf
//   - bf16 KV format -> laiath_esimd_gqa_attention_bf16_kv_decode_multiq_v2_lgrf_paged
//
// Pre-existing run_fused_vs_decompress() compares TQ-fused vs the OLD
// fallback (gqa_attention_bf16_kv_decode_multiq_v2_lgrf - the FLAT
// non-paged kernel that only fires when fused returns rc != 0). That's
// not the right baseline: production bf16 path uses the PAGED variant,
// which LAIATH_TRACE_SYNC=1 server traces show is ~2.4x faster than
// TQ-fused at the same shape. This benchmark builds a parallel bf16
// PAGED pool from the same f32 K/V source used to seed the TQ pool and
// times the production-equivalent paged bf16 kernel against TQ-fused
// at the same shapes WL-05 actually dispatches.
//
// Running:
//   cargo test --release --features sycl -p laiath-kernels \
//     --test gpu_turboquant_paged_sdp_ult \
//     tq_vs_bf16_paged_baseline -- --nocapture --ignored
// =============================================================================

fn run_tq_vs_bf16_paged(
    seq_q: usize, qhpt: i32, cs: i32, sp_blk: i32, seq_k: usize, label: &str,
) -> (f64, f64, f32) {
    use laiath_kernels::elementwise_q4_0;

    let gpu = GpuDevice::init().expect("GPU init failed");
    let kv_stride = N_KV_HEADS * HEAD_DIM;
    let scale = 1.0f32 / (HEAD_DIM as f32).sqrt();
    let pos_start = (seq_k - seq_q) as i32;
    let attend_len = pos_start + seq_q as i32;
    let chunk_num = ((attend_len + cs - 1) / cs) as usize;
    assert!(chunk_num <= 64, "chunk_num={chunk_num} > 64");

    println!(
        "\n[{label}] seq_q={seq_q} seq_k={seq_k} qhpt={qhpt} cs={cs} sp_blk={sp_blk} chunk_num={chunk_num} pos_start={pos_start}"
    );

    let mut rng_q = Lcg(0xC0FFEE_u64);
    let mut rng_k = Lcg(0xDEADBEEF_u64);
    let mut rng_v = Lcg(0xFACE0FF_u64);

    let q_sz = seq_q * N_Q_HEADS * HEAD_DIM;
    let q_host: Vec<f32> = (0..q_sz).map(|_| rng_q.next_f32_uniform()).collect();
    let kv_per_pos_sz = N_KV_HEADS * HEAD_DIM;

    let d_q = gpu.alloc::<f32>(q_sz).unwrap();
    d_q.copy_from_host(&q_host).unwrap();

    let d_centroids_k = gpu.alloc::<f32>(8).unwrap();
    d_centroids_k.copy_from_host(&KEY_CENTROIDS).unwrap();
    let d_centroids_v = gpu.alloc::<f32>(4).unwrap();
    d_centroids_v.copy_from_host(&VAL_CENTROIDS).unwrap();

    let (k_pool_bytes, bt_host) = alloc_paged_pool_bytes(seq_k, KEY_PACKED_BYTES);
    let (v_pool_bytes, _) = alloc_paged_pool_bytes(seq_k, VALUE_PACKED_BYTES);
    let n_blocks_per_session = bt_host.len() as i32;
    let d_k_pool_tq = gpu.alloc::<u8>(k_pool_bytes).unwrap();
    let d_v_pool_tq = gpu.alloc::<u8>(v_pool_bytes).unwrap();
    let d_k_scale = gpu.alloc::<u16>(k_scale_pool_u16_count(seq_k)).unwrap();
    let d_v_scale = gpu.alloc::<u16>(v_scale_pool_u16_count(seq_k)).unwrap();
    let d_bt = gpu.alloc::<i32>(bt_host.len()).unwrap();
    d_bt.copy_from_host(&bt_host).unwrap();

    let bf16_bytes_per_head = HEAD_DIM * 2;
    let bf16_k_pool_bytes = bt_host.len() * PAGE_SIZE * N_KV_HEADS * bf16_bytes_per_head;
    let bf16_v_pool_bytes = bf16_k_pool_bytes;
    let d_k_pool_bf16 = gpu.alloc::<u16>(bf16_k_pool_bytes / 2).unwrap();
    let d_v_pool_bf16 = gpu.alloc::<u16>(bf16_v_pool_bytes / 2).unwrap();

    gpu.sync();

    let mut k_src_one_pos = vec![0f32; kv_per_pos_sz];
    let mut v_src_one_pos = vec![0f32; kv_per_pos_sz];
    let d_k_one_pos = gpu.alloc::<f32>(kv_per_pos_sz).unwrap();
    let d_v_one_pos = gpu.alloc::<f32>(kv_per_pos_sz).unwrap();
    for pos in 0..seq_k {
        for i in 0..kv_per_pos_sz {
            k_src_one_pos[i] = rng_k.next_f32_normal();
            v_src_one_pos[i] = rng_v.next_f32_normal();
        }
        d_k_one_pos.copy_from_host(&k_src_one_pos).unwrap();
        d_v_one_pos.copy_from_host(&v_src_one_pos).unwrap();
        let rc = unsafe {
            turboquant::laiath_turboquant_compress_keys_paged(
                d_k_one_pos.as_ptr(), d_k_pool_tq.as_mut_ptr(),
                d_k_scale.as_mut_ptr(), d_bt.as_ptr(),
                n_blocks_per_session, PAGE_SIZE as i32,
                pos as i32, N_KV_HEADS as i32, HEAD_DIM as i32, kv_stride as i32,
            )
        };
        assert_eq!(rc, 0);
        let rc = unsafe {
            turboquant::laiath_turboquant_compress_values_paged(
                d_v_one_pos.as_ptr(), d_v_pool_tq.as_mut_ptr(),
                d_v_scale.as_mut_ptr(), d_bt.as_ptr(),
                n_blocks_per_session, PAGE_SIZE as i32,
                pos as i32, N_KV_HEADS as i32, HEAD_DIM as i32, kv_stride as i32,
            )
        };
        assert_eq!(rc, 0);
        let rc = unsafe {
            elementwise_q4_0::laiath_kv_write_pos_bf16_paged(
                d_k_pool_bf16.as_mut_ptr(), d_bt.as_ptr(),
                0, n_blocks_per_session, PAGE_SIZE as i32,
                pos as i32, kv_stride as i32, d_k_one_pos.as_ptr(),
            )
        };
        assert_eq!(rc, 0);
        let rc = unsafe {
            elementwise_q4_0::laiath_kv_write_pos_bf16_paged(
                d_v_pool_bf16.as_mut_ptr(), d_bt.as_ptr(),
                0, n_blocks_per_session, PAGE_SIZE as i32,
                pos as i32, kv_stride as i32, d_v_one_pos.as_ptr(),
            )
        };
        assert_eq!(rc, 0);
    }
    gpu.sync();

    let part_out_sz = chunk_num * seq_q * N_Q_HEADS * HEAD_DIM;
    let part_scalar_sz = chunk_num * seq_q * N_Q_HEADS;
    let d_out = gpu.alloc::<f32>(q_sz).unwrap();
    let d_part_out = gpu.alloc::<f32>(part_out_sz).unwrap();
    let d_part_max = gpu.alloc::<f32>(part_scalar_sz).unwrap();
    let d_part_lse = gpu.alloc::<f32>(part_scalar_sz).unwrap();

    for _ in 0..2 {
        let _ = unsafe {
            attention::laiath_esimd_gqa_attention_turboquant_paged_v2_lgrf(
                d_q.as_ptr(), d_out.as_mut_ptr(),
                d_part_out.as_mut_ptr(), d_part_max.as_mut_ptr(), d_part_lse.as_mut_ptr(),
                seq_q as i32, seq_k as i32,
                N_Q_HEADS as i32, N_KV_HEADS as i32, HEAD_DIM as i32,
                scale, pos_start, qhpt, sp_blk, cs,
                d_k_pool_tq.as_ptr(), d_v_pool_tq.as_ptr(),
                d_k_scale.as_ptr(), d_v_scale.as_ptr(),
                d_centroids_k.as_ptr(), d_centroids_v.as_ptr(),
                d_bt.as_ptr(), PAGE_SIZE as i32, 0,
            )
        };
    }
    gpu.sync();
    let perf_iters = 32;
    let t0 = std::time::Instant::now();
    for _ in 0..perf_iters {
        let _ = unsafe {
            attention::laiath_esimd_gqa_attention_turboquant_paged_v2_lgrf(
                d_q.as_ptr(), d_out.as_mut_ptr(),
                d_part_out.as_mut_ptr(), d_part_max.as_mut_ptr(), d_part_lse.as_mut_ptr(),
                seq_q as i32, seq_k as i32,
                N_Q_HEADS as i32, N_KV_HEADS as i32, HEAD_DIM as i32,
                scale, pos_start, qhpt, sp_blk, cs,
                d_k_pool_tq.as_ptr(), d_v_pool_tq.as_ptr(),
                d_k_scale.as_ptr(), d_v_scale.as_ptr(),
                d_centroids_k.as_ptr(), d_centroids_v.as_ptr(),
                d_bt.as_ptr(), PAGE_SIZE as i32, 0,
            )
        };
    }
    gpu.sync();
    let tq_fused_ms = (t0.elapsed().as_secs_f64() * 1000.0) / perf_iters as f64;

    for _ in 0..2 {
        let _ = unsafe {
            attention::laiath_esimd_gqa_attention_bf16_kv_decode_multiq_v2_lgrf_paged(
                d_q.as_ptr(), d_out.as_mut_ptr(),
                d_part_out.as_mut_ptr(), d_part_max.as_mut_ptr(), d_part_lse.as_mut_ptr(),
                seq_q as i32, seq_k as i32,
                N_Q_HEADS as i32, N_KV_HEADS as i32, HEAD_DIM as i32,
                scale, pos_start, qhpt, sp_blk, cs,
                d_k_pool_bf16.as_ptr(), d_v_pool_bf16.as_ptr(),
                d_bt.as_ptr(), PAGE_SIZE as i32, 0,
                /*window_len*/ 0,
            )
        };
    }
    gpu.sync();
    let t0 = std::time::Instant::now();
    for _ in 0..perf_iters {
        let _ = unsafe {
            attention::laiath_esimd_gqa_attention_bf16_kv_decode_multiq_v2_lgrf_paged(
                d_q.as_ptr(), d_out.as_mut_ptr(),
                d_part_out.as_mut_ptr(), d_part_max.as_mut_ptr(), d_part_lse.as_mut_ptr(),
                seq_q as i32, seq_k as i32,
                N_Q_HEADS as i32, N_KV_HEADS as i32, HEAD_DIM as i32,
                scale, pos_start, qhpt, sp_blk, cs,
                d_k_pool_bf16.as_ptr(), d_v_pool_bf16.as_ptr(),
                d_bt.as_ptr(), PAGE_SIZE as i32, 0,
                /*window_len*/ 0,
            )
        };
    }
    gpu.sync();
    let bf16_paged_ms = (t0.elapsed().as_secs_f64() * 1000.0) / perf_iters as f64;

    let ratio = (tq_fused_ms / bf16_paged_ms.max(1e-9)) as f32;
    let slower = if ratio > 1.0 { "TQ" } else { "bf16" };
    println!(
        "  tq_fused_ms={tq_fused_ms:.4}  bf16_paged_ms={bf16_paged_ms:.4}  ratio={ratio:.3}  ({slower} kernel slower)"
    );
    println!(
        "[BASELINE] M={seq_q} qhpt={qhpt} seq_k={seq_k} cs={cs} sp_blk={sp_blk} tq_fused_ms={tq_fused_ms:.4} bf16_paged_ms={bf16_paged_ms:.4} ratio={ratio:.3}"
    );
    (tq_fused_ms, bf16_paged_ms, ratio)
}

#[laiath_test_macros::laiath_test(wl="ALL", suite="CI,Nightly", tier="T2", status="blocked", needs_gpu="inference", model="model-agnostic", feature="A1-kv-quant", exe="none", api="none")]
#[test]
#[ignore]
fn tq_vs_bf16_paged_baseline() {
    // bf16 v2_lgrf_paged DISPATCH_LGRF_PAGED table only has sp_blk = cs
    // (no SLM-on) for QLEN >= 3 — see sdp_decode_multiq_v2_lgrf.cpp:915-944.
    // For verify (M=3) compare both at sp_blk = cs so neither kernel falls
    // through. For M=1 also include SLM-on shapes (both kernels support).
    println!("\n=== TQ-fused vs bf16-paged baseline (production shapes) ===");
    let entries: &[(usize, i32, usize, i32, i32, &str)] = &[
        (3, 6,  8000, 128,  128, "verify M=3 8K  (no SLM)"),
        (3, 6, 16000, 256,  256, "verify M=3 16K (no SLM)"),
        (3, 6, 32000, 512,  512, "verify M=3 32K (WL-05 main, no SLM)"),
        (1, 2,  8000, 128,  128, "AR-draft M=1 8K  (no SLM)"),
        (1, 2, 16000, 256,  256, "AR-draft M=1 16K (no SLM)"),
        (1, 2, 32000, 512,  512, "AR-draft M=1 32K (no SLM)"),
        (1, 2,  8000, 128,  64,  "AR-draft M=1 8K  SLM-on (cs/2)"),
        (1, 2, 16000, 256, 128,  "AR-draft M=1 16K SLM-on (cs/2)"),
        (1, 2, 32000, 512, 256,  "AR-draft M=1 32K SLM-on (cs/2)"),
    ];
    for &(sq, qhpt, sk, cs, sp_blk, lab) in entries {
        let _ = run_tq_vs_bf16_paged(sq, qhpt, cs, sp_blk, sk, lab);
    }
    println!("=== TQ vs bf16-paged baseline done ===");
}

// =============================================================================
// Cross-context cs sweep — find the optimal chunk_size threshold per seq_k.
//
// FAST sweep: pools (TQ-packed K/V + bf16 paged K/V) are built ONCE per
// seq_k and reused across all cs values AND M-configs at that seq_k.
// Cuts pool-quantize time (the dominant cost at long contexts) by ~10×
// vs the naive run_tq_vs_bf16_paged repeated-call approach.
//
// All shapes use sp_blk == cs (no-SLM path → step 2 cooperative dequant
// is enabled). cs ∈ {128, 256, 512, 1024, 2048} where chunk_num ≤ 64;
// cs=2048 is TQ-only (bf16 dispatch tops at 1024).
//
// Run:
//   cargo test --release --features sycl -p laiath-kernels \
//     --test gpu_turboquant_paged_sdp_ult \
//     tq_cs_threshold_sweep -- --nocapture --ignored
// =============================================================================
#[laiath_test_macros::laiath_test(wl="ALL", suite="CI,Nightly", tier="T2", status="blocked", needs_gpu="inference", model="model-agnostic", feature="A1-kv-quant", exe="none", api="none")]
#[test]
#[ignore]
fn tq_cs_threshold_sweep() {
    use laiath_kernels::elementwise_q4_0;

    println!("\n=== TQ cs threshold sweep (FAST: pool reuse) ===");
    println!("All shapes sp_blk==cs (no-SLM, step 2 cooperative dequant enabled)\n");

    let gpu = GpuDevice::init().expect("GPU init failed");
    let kv_stride = N_KV_HEADS * HEAD_DIM;
    let scale = 1.0f32 / (HEAD_DIM as f32).sqrt();

    // Shared centroid buffers (one-time alloc). K3V4: compress no longer takes
    // boundaries; per-vector fp16 scales are emitted into per-seq_k scale pools.
    let d_centroids_k = gpu.alloc::<f32>(8).unwrap();
    d_centroids_k.copy_from_host(&KEY_CENTROIDS).unwrap();
    let d_centroids_v = gpu.alloc::<f32>(4).unwrap();
    d_centroids_v.copy_from_host(&VAL_CENTROIDS).unwrap();

    // Sweep grid.
    let contexts: &[(usize, &str)] = &[
        ( 1024, " 1K"),
        ( 2048, " 2K"),
        ( 4096, " 4K"),
        ( 8000, " 8K"),
        (16000, "16K"),
        (24000, "24K"),
        (32000, "32K"),
        (48000, "48K"),
        (64000, "64K"),
        (96000, "96K"),
        (128000, "128K"),
    ];
    let cs_choices: &[i32] = &[128, 256, 512, 1024, 2048];
    let m_configs: &[(usize, i32, &str)] = &[
        (3, 6, "M=3 verify"),
        (1, 2, "M=1 AR-draft"),
    ];

    // Q-buffer big enough for max M.
    let max_q_sz = 4 * N_Q_HEADS * HEAD_DIM;
    let mut rng_q_init = Lcg(0xC0FFEE_u64);
    let q_host: Vec<f32> = (0..max_q_sz).map(|_| rng_q_init.next_f32_uniform()).collect();
    let d_q = gpu.alloc::<f32>(max_q_sz).unwrap();
    d_q.copy_from_host(&q_host).unwrap();

    for &(seq_k, sk_lab) in contexts {
        println!("=========================================================");
        println!("=== seq_k={seq_k} ({sk_lab}) — building pools ONCE ===");
        let pool_t0 = std::time::Instant::now();

        // Per-seq_k pool build.
        let mut rng_k = Lcg(0xDEADBEEF_u64);
        let mut rng_v = Lcg(0xFACE0FF_u64);
        let kv_per_pos_sz = N_KV_HEADS * HEAD_DIM;
        let (k_pool_bytes, bt_host) = alloc_paged_pool_bytes(seq_k, KEY_PACKED_BYTES);
        let (v_pool_bytes, _) = alloc_paged_pool_bytes(seq_k, VALUE_PACKED_BYTES);
        let n_blocks_per_session = bt_host.len() as i32;
        let d_k_pool_tq = gpu.alloc::<u8>(k_pool_bytes).unwrap();
        let d_v_pool_tq = gpu.alloc::<u8>(v_pool_bytes).unwrap();
        let d_k_scale = gpu.alloc::<u16>(k_scale_pool_u16_count(seq_k)).unwrap();
        let d_v_scale = gpu.alloc::<u16>(v_scale_pool_u16_count(seq_k)).unwrap();
        let d_bt = gpu.alloc::<i32>(bt_host.len()).unwrap();
        d_bt.copy_from_host(&bt_host).unwrap();

        let bf16_bytes_per_head = HEAD_DIM * 2;
        let bf16_k_pool_bytes = bt_host.len() * PAGE_SIZE * N_KV_HEADS * bf16_bytes_per_head;
        let bf16_v_pool_bytes = bf16_k_pool_bytes;
        let d_k_pool_bf16 = gpu.alloc::<u16>(bf16_k_pool_bytes / 2).unwrap();
        let d_v_pool_bf16 = gpu.alloc::<u16>(bf16_v_pool_bytes / 2).unwrap();

        let mut k_src_one_pos = vec![0f32; kv_per_pos_sz];
        let mut v_src_one_pos = vec![0f32; kv_per_pos_sz];
        let d_k_one_pos = gpu.alloc::<f32>(kv_per_pos_sz).unwrap();
        let d_v_one_pos = gpu.alloc::<f32>(kv_per_pos_sz).unwrap();
        for pos in 0..seq_k {
            for i in 0..kv_per_pos_sz {
                k_src_one_pos[i] = rng_k.next_f32_normal();
                v_src_one_pos[i] = rng_v.next_f32_normal();
            }
            d_k_one_pos.copy_from_host(&k_src_one_pos).unwrap();
            d_v_one_pos.copy_from_host(&v_src_one_pos).unwrap();
            let rc = unsafe {
                turboquant::laiath_turboquant_compress_keys_paged(
                    d_k_one_pos.as_ptr(), d_k_pool_tq.as_mut_ptr(),
                    d_k_scale.as_mut_ptr(), d_bt.as_ptr(),
                    n_blocks_per_session, PAGE_SIZE as i32,
                    pos as i32, N_KV_HEADS as i32, HEAD_DIM as i32, kv_stride as i32,
                )
            };
            assert_eq!(rc, 0);
            let rc = unsafe {
                turboquant::laiath_turboquant_compress_values_paged(
                    d_v_one_pos.as_ptr(), d_v_pool_tq.as_mut_ptr(),
                    d_v_scale.as_mut_ptr(), d_bt.as_ptr(),
                    n_blocks_per_session, PAGE_SIZE as i32,
                    pos as i32, N_KV_HEADS as i32, HEAD_DIM as i32, kv_stride as i32,
                )
            };
            assert_eq!(rc, 0);
            let rc = unsafe {
                elementwise_q4_0::laiath_kv_write_pos_bf16_paged(
                    d_k_pool_bf16.as_mut_ptr(), d_bt.as_ptr(),
                    0, n_blocks_per_session, PAGE_SIZE as i32,
                    pos as i32, kv_stride as i32, d_k_one_pos.as_ptr(),
                )
            };
            assert_eq!(rc, 0);
            let rc = unsafe {
                elementwise_q4_0::laiath_kv_write_pos_bf16_paged(
                    d_v_pool_bf16.as_mut_ptr(), d_bt.as_ptr(),
                    0, n_blocks_per_session, PAGE_SIZE as i32,
                    pos as i32, kv_stride as i32, d_v_one_pos.as_ptr(),
                )
            };
            assert_eq!(rc, 0);
        }
        gpu.sync();
        println!("    pool build done in {:.1}s", pool_t0.elapsed().as_secs_f64());

        // For each M-config, sweep cs. Reuse the same pool.
        for &(seq_q, qhpt, m_lab) in m_configs {
            // Phase2 part_* buffers — sized by max chunk_num across cs values.
            // Smallest cs gives largest chunk_num; sized for cs_choices[0].
            let max_chunk_num = ((seq_k as i32) + cs_choices[0] - 1) / cs_choices[0];
            let max_chunk_num = max_chunk_num.min(64) as usize;
            let part_out_sz   = max_chunk_num * seq_q * N_Q_HEADS * HEAD_DIM;
            let part_scalar_sz = max_chunk_num * seq_q * N_Q_HEADS;
            let q_sz = seq_q * N_Q_HEADS * HEAD_DIM;
            let d_out = gpu.alloc::<f32>(q_sz).unwrap();
            let d_part_out = gpu.alloc::<f32>(part_out_sz).unwrap();
            let d_part_max = gpu.alloc::<f32>(part_scalar_sz).unwrap();
            let d_part_lse = gpu.alloc::<f32>(part_scalar_sz).unwrap();

            let pos_start = (seq_k - seq_q) as i32;
            let perf_iters = 32;

            let mut best_tq_ms = f64::MAX;
            let mut best_cs = 0i32;
            let mut best_bf_ms = f64::MAX;
            let mut best_bf_cs = 0i32;

            println!("--- {m_lab} seq_k={seq_k} ({sk_lab}) ---");
            for &cs in cs_choices {
                let attend_len = seq_k as i32;
                let chunk_num = (attend_len + cs - 1) / cs;
                if chunk_num > 64 { continue; }
                if (cs as usize) > seq_k { continue; }

                // TQ timing (warmup 2 + bench 32).
                for _ in 0..2 {
                    let _ = unsafe {
                        attention::laiath_esimd_gqa_attention_turboquant_paged_v2_lgrf(
                            d_q.as_ptr(), d_out.as_mut_ptr(),
                            d_part_out.as_mut_ptr(), d_part_max.as_mut_ptr(), d_part_lse.as_mut_ptr(),
                            seq_q as i32, seq_k as i32,
                            N_Q_HEADS as i32, N_KV_HEADS as i32, HEAD_DIM as i32,
                            scale, pos_start, qhpt, cs, cs,
                            d_k_pool_tq.as_ptr(), d_v_pool_tq.as_ptr(),
                            d_k_scale.as_ptr(), d_v_scale.as_ptr(),
                            d_centroids_k.as_ptr(), d_centroids_v.as_ptr(),
                            d_bt.as_ptr(), PAGE_SIZE as i32, 0,
                        )
                    };
                }
                gpu.sync();
                let t0 = std::time::Instant::now();
                let mut tq_rc = 0i32;
                for _ in 0..perf_iters {
                    tq_rc = unsafe {
                        attention::laiath_esimd_gqa_attention_turboquant_paged_v2_lgrf(
                            d_q.as_ptr(), d_out.as_mut_ptr(),
                            d_part_out.as_mut_ptr(), d_part_max.as_mut_ptr(), d_part_lse.as_mut_ptr(),
                            seq_q as i32, seq_k as i32,
                            N_Q_HEADS as i32, N_KV_HEADS as i32, HEAD_DIM as i32,
                            scale, pos_start, qhpt, cs, cs,
                            d_k_pool_tq.as_ptr(), d_v_pool_tq.as_ptr(),
                            d_k_scale.as_ptr(), d_v_scale.as_ptr(),
                            d_centroids_k.as_ptr(), d_centroids_v.as_ptr(),
                            d_bt.as_ptr(), PAGE_SIZE as i32, 0,
                        )
                    };
                }
                gpu.sync();
                let tq_ms = (t0.elapsed().as_secs_f64() * 1000.0) / perf_iters as f64;

                // bf16 timing (warmup 2 + bench 32).
                for _ in 0..2 {
                    let _ = unsafe {
                        attention::laiath_esimd_gqa_attention_bf16_kv_decode_multiq_v2_lgrf_paged(
                            d_q.as_ptr(), d_out.as_mut_ptr(),
                            d_part_out.as_mut_ptr(), d_part_max.as_mut_ptr(), d_part_lse.as_mut_ptr(),
                            seq_q as i32, seq_k as i32,
                            N_Q_HEADS as i32, N_KV_HEADS as i32, HEAD_DIM as i32,
                            scale, pos_start, qhpt, cs, cs,
                            d_k_pool_bf16.as_ptr(), d_v_pool_bf16.as_ptr(),
                            d_bt.as_ptr(), PAGE_SIZE as i32, 0,
                            /*window_len*/ 0,
                        )
                    };
                }
                gpu.sync();
                let t0 = std::time::Instant::now();
                let mut bf_rc = 0i32;
                for _ in 0..perf_iters {
                    bf_rc = unsafe {
                        attention::laiath_esimd_gqa_attention_bf16_kv_decode_multiq_v2_lgrf_paged(
                            d_q.as_ptr(), d_out.as_mut_ptr(),
                            d_part_out.as_mut_ptr(), d_part_max.as_mut_ptr(), d_part_lse.as_mut_ptr(),
                            seq_q as i32, seq_k as i32,
                            N_Q_HEADS as i32, N_KV_HEADS as i32, HEAD_DIM as i32,
                            scale, pos_start, qhpt, cs, cs,
                            d_k_pool_bf16.as_ptr(), d_v_pool_bf16.as_ptr(),
                            d_bt.as_ptr(), PAGE_SIZE as i32, 0,
                            /*window_len*/ 0,
                        )
                    };
                }
                gpu.sync();
                let bf16_ms = (t0.elapsed().as_secs_f64() * 1000.0) / perf_iters as f64;

                let tq_str = if tq_rc != 0 { "rc≠0".to_string() } else { format!("{tq_ms:.4}") };
                let bf_str = if bf_rc != 0 { "rc≠0".to_string() } else { format!("{bf16_ms:.4}") };
                println!(
                    "  cs={cs:>4} chunk_num={chunk_num:>3}  TQ={tq_str:>8}ms  bf16={bf_str:>8}ms"
                );
                if tq_rc == 0 && tq_ms > 0.01 && tq_ms < best_tq_ms {
                    best_tq_ms = tq_ms; best_cs = cs;
                }
                if bf_rc == 0 && bf16_ms > 0.01 && bf16_ms < best_bf_ms {
                    best_bf_ms = bf16_ms; best_bf_cs = cs;
                }
            }
            let tq_vs_bf = (best_tq_ms / best_bf_ms.max(1e-9)) as f32;
            println!(
                "[BEST] {m_lab} seq_k={seq_k} ({sk_lab}): TQ best @ cs={best_cs} = {best_tq_ms:.4}ms | bf16 best @ cs={best_bf_cs} = {best_bf_ms:.4}ms | TQ/bf16={tq_vs_bf:.3}\n"
            );
        }
    }
    println!("=== TQ cs threshold sweep done ===");
}

#[cfg(test)]
mod __laiath_dump {
    laiath_test_meta::dump_meta_test!();
}
