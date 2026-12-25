// Copyright (C) 2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0

//! OSCAR fused-kernel PERF GO/NO-GO PROBE (#528 perf thesis).
//!
//! The fused OSCAR dequant-in-attention kernel does not exist yet. Before
//! committing to writing it, this probe measures — on the REAL B390 — the cost
//! fusion would change, decomposed into three honest terms:
//!
//!   Step A  decompress K+V (INT2 -> bf16 scratch, paged)   [fusion ELIMINATES]
//!   Step B  bf16 SDP over the decompressed scratch          [fusion KEEPS,
//!                                                            but reads packed
//!                                                            INT2, ~7.5x less BW]
//!   non-fused per decode step = A + B  (the current shipped path)
//!   fused (proposed)          ≈ B with a lower-bandwidth KV read, no A
//!
//! Step B uses the SAME dispatch params the production TQ ULT validates
//! (qhpt/cs/sp_blk, pos_start = seq_k - seq_q, part_out sized
//! chunk_num*seq_q*N_Q_HEADS*HEAD_DIM) and asserts rc==0 so a shape-miss
//! early-return can never masquerade as a fast SDP. The decompress fraction of
//! a REAL decode step is the prize the fused kernel removes.
//!
//! Run (B390, release):
//!   cargo test -p laiath-kernels --features "sycl,laiath-core/sycl" --release \
//!     --test oscar_fused_perf_probe -- --nocapture --test-threads=1
#![cfg(feature = "sycl")]

use laiath_kernels::attention::laiath_esimd_gqa_attention_bf16_kv_decode_multiq_v2_lgrf_paged;
use laiath_kernels::gpu::GpuDevice;
use laiath_kernels::oscar::{laiath_oscar_compress_paged, laiath_oscar_decompress_paged, OSCAR_INT2_PACKED_BYTES};

const HEAD_DIM: usize = 256;
const N_KV_HEADS: usize = 2;
const N_Q_HEADS: usize = 16;
const PAGE_SIZE: usize = 16;

// Decode shape: 1 query token (autoregressive). Dispatch params validated by
// gpu_turboquant_paged_sdp_ult (AR/draft seq=… cases use qhpt=2, cs=sp_blk).
const SEQ_Q: usize = 1;
const QHPT: i32 = 2;

/// Median wall-time (ms) of a timed closure, draining the GPU queue each iter.
fn timed_median<F: FnMut()>(gpu: &GpuDevice, iters: usize, mut f: F) -> f64 {
    let mut samples: Vec<f64> = Vec::with_capacity(iters);
    f(); // warmup (JIT / driver one-shot)
    f();
    gpu.sync();
    for _ in 0..iters {
        let t0 = std::time::Instant::now();
        f();
        gpu.sync();
        samples.push(t0.elapsed().as_secs_f64() * 1e3);
    }
    samples.sort_by(|a, b| a.partial_cmp(b).unwrap());
    samples[samples.len() / 2]
}

fn identity_rotation_flat() -> Vec<f32> {
    let mut r = vec![0.0f32; HEAD_DIM * HEAD_DIM];
    for i in 0..HEAD_DIM {
        r[i * HEAD_DIM + i] = 1.0;
    }
    r
}

fn run_probe(gpu: &GpuDevice, seq_k: usize, cs: i32) {
    let n_pages = seq_k.div_ceil(PAGE_SIZE);
    let pool_rows = n_pages * PAGE_SIZE;
    let kv_stride = N_KV_HEADS * HEAD_DIM;

    // Dispatch geometry, mirroring the validated TQ ULT exactly.
    let pos_start = (seq_k - SEQ_Q) as i32;
    let attend_len = pos_start + SEQ_Q as i32;
    let chunk_num = ((attend_len + cs - 1) / cs) as usize;
    assert!(chunk_num <= 64, "chunk_num={chunk_num} > 64 dispatch cap (seq_k={seq_k} cs={cs})");

    // OSCAR packed pools + scales.
    let d_packed_k = gpu.alloc::<u8>(pool_rows * N_KV_HEADS * OSCAR_INT2_PACKED_BYTES).unwrap();
    let d_packed_v = gpu.alloc::<u8>(pool_rows * N_KV_HEADS * OSCAR_INT2_PACKED_BYTES).unwrap();
    let d_scale_k = gpu.alloc::<u16>(pool_rows * N_KV_HEADS * 2).unwrap();
    let d_scale_v = gpu.alloc::<u16>(pool_rows * N_KV_HEADS * 2).unwrap();
    let d_rot = gpu.alloc::<f32>(HEAD_DIM * HEAD_DIM).unwrap();
    d_rot.copy_from_host(&identity_rotation_flat()).unwrap();

    let block_table: Vec<i32> = (0..n_pages as i32).collect();
    let d_blk = gpu.alloc::<i32>(block_table.len()).unwrap();
    d_blk.copy_from_host(&block_table).unwrap();

    // Fill pools (prefill-style, one position at a time).
    {
        let mut src = vec![0.0f32; kv_stride];
        for (i, s) in src.iter_mut().enumerate() {
            *s = ((i as f32) * 0.013).sin() * 0.2;
        }
        let d_src = gpu.alloc::<f32>(kv_stride).unwrap();
        d_src.copy_from_host(&src).unwrap();
        for pos in 0..seq_k {
            unsafe {
                laiath_oscar_compress_paged(d_src.as_ptr(), d_rot.as_ptr(), d_packed_k.as_mut_ptr(), d_scale_k.as_mut_ptr(), d_blk.as_ptr(), PAGE_SIZE as i32, pos as i32, N_KV_HEADS as i32, HEAD_DIM as i32, kv_stride as i32);
                laiath_oscar_compress_paged(d_src.as_ptr(), d_rot.as_ptr(), d_packed_v.as_mut_ptr(), d_scale_v.as_mut_ptr(), d_blk.as_ptr(), PAGE_SIZE as i32, pos as i32, N_KV_HEADS as i32, HEAD_DIM as i32, kv_stride as i32);
            }
        }
        gpu.sync();
    }

    // Decode-side buffers. part_out sized as the kernel requires.
    let d_scratch_k = gpu.alloc::<u16>(pool_rows * N_KV_HEADS * HEAD_DIM).unwrap();
    let d_scratch_v = gpu.alloc::<u16>(pool_rows * N_KV_HEADS * HEAD_DIM).unwrap();
    let q: Vec<f32> = (0..N_Q_HEADS * SEQ_Q * HEAD_DIM).map(|i| ((i as f32) * 0.017).cos() * 0.1).collect();
    let d_q = gpu.alloc::<f32>(q.len()).unwrap();
    d_q.copy_from_host(&q).unwrap();
    let d_dst = gpu.alloc::<f32>(N_Q_HEADS * SEQ_Q * HEAD_DIM).unwrap();
    let part_out_sz = chunk_num * SEQ_Q * N_Q_HEADS * HEAD_DIM;
    let part_scalar_sz = chunk_num * SEQ_Q * N_Q_HEADS;
    let d_part_out = gpu.alloc::<f32>(part_out_sz).unwrap();
    let d_part_max = gpu.alloc::<f32>(part_scalar_sz).unwrap();
    let d_part_lse = gpu.alloc::<f32>(part_scalar_sz).unwrap();
    let scale = 1.0f32 / (HEAD_DIM as f32).sqrt();
    let iters = 30;

    // STEP A — decompress K+V (the term fusion eliminates).
    let ms_decompress = timed_median(gpu, iters, || unsafe {
        laiath_oscar_decompress_paged(d_packed_k.as_ptr(), d_scale_k.as_ptr(), d_blk.as_ptr(), d_rot.as_ptr(), d_scratch_k.as_mut_ptr(), PAGE_SIZE as i32, 0, seq_k as i32, N_KV_HEADS as i32, HEAD_DIM as i32);
        laiath_oscar_decompress_paged(d_packed_v.as_ptr(), d_scale_v.as_ptr(), d_blk.as_ptr(), d_rot.as_ptr(), d_scratch_v.as_mut_ptr(), PAGE_SIZE as i32, 0, seq_k as i32, N_KV_HEADS as i32, HEAD_DIM as i32);
    });

    // STEP B — bf16 SDP over scratch. Assert rc==0 (sp_blk==cs, no-SLM path,
    // matching the TQ ULT "ref bf16 SDP" call) so a shape-miss can't fake speed.
    let mut rc_seen = 0i32;
    let ms_sdp = timed_median(gpu, iters, || unsafe {
        rc_seen = laiath_esimd_gqa_attention_bf16_kv_decode_multiq_v2_lgrf_paged(
            d_q.as_ptr(), d_dst.as_mut_ptr(),
            d_part_out.as_mut_ptr(), d_part_max.as_mut_ptr(), d_part_lse.as_mut_ptr(),
            SEQ_Q as i32, seq_k as i32, N_Q_HEADS as i32, N_KV_HEADS as i32, HEAD_DIM as i32,
            scale, pos_start, QHPT, cs, cs,
            d_scratch_k.as_ptr(), d_scratch_v.as_ptr(), d_blk.as_ptr(), PAGE_SIZE as i32, 0,
            /*window_len*/ 0,
        );
    });
    assert_eq!(rc_seen, 0, "bf16 SDP rc={rc_seen} — shape miss (seq_k={seq_k} cs={cs} qhpt={QHPT}); fix dispatch before trusting timing");

    let total = ms_decompress + ms_sdp;
    let decompress_frac = ms_decompress / total * 100.0;
    println!("\n===== OSCAR FUSED PROBE (B390, seq_k={seq_k}, cs={cs}, chunks={chunk_num}) =====");
    println!("  Step A  decompress K+V (INT2->bf16 scratch) : {ms_decompress:8.4} ms/step  [fusion REMOVES]");
    println!("  Step B  bf16 SDP over scratch (rc={rc_seen})        : {ms_sdp:8.4} ms/step  [fusion keeps, lower BW]");
    println!("  non-fused decode-attn total (A+B)           : {total:8.4} ms/step");
    println!("  decompress fraction (prize fusion removes)  : {decompress_frac:8.1}%");
    println!("================================================================\n");

    assert!(ms_decompress > 0.0 && ms_decompress.is_finite());
    assert!(ms_sdp > 0.0 && ms_sdp.is_finite());
}

#[laiath_test_macros::laiath_test(wl="ALL", suite="CI,Nightly", tier="T2", status="skip", needs_gpu="inference", model="model-agnostic", feature="M3-batching", exe="none", api="none")]
#[test]
fn oscar_fused_perf_probe_8k() {
    let gpu = GpuDevice::init().expect("GPU init (B390)");
    run_probe(&gpu, 8192, 256);
}

use laiath_kernels::attention::laiath_esimd_gqa_attention_oscar_decode_paged_lgrf;

/// Direct A/B of the ACTUAL fused kernel vs the shipped (decompress + SDP)
/// decode-attention path, on identical pools. This is the honest end-to-end
/// proof that the fused kernel accelerates OSCAR decode-attention (the proxy
/// probe above only measured the terms; this calls the real kernel). Both paths
/// produce the per-token attention output; we time each at several context
/// lengths and report speedup.
fn run_ab(gpu: &GpuDevice, seq_k: usize, cs: i32) {
    let n_pages = seq_k.div_ceil(PAGE_SIZE);
    let pool_rows = n_pages * PAGE_SIZE;
    let kv_stride = N_KV_HEADS * HEAD_DIM;
    let pos_start = (seq_k - SEQ_Q) as i32;
    let attend_len = pos_start + SEQ_Q as i32;
    let chunk_num = ((attend_len + cs - 1) / cs) as usize;
    assert!(chunk_num <= 64, "chunk_num={chunk_num} > 64 (seq_k={seq_k} cs={cs})");

    let d_packed_k = gpu.alloc::<u8>(pool_rows * N_KV_HEADS * OSCAR_INT2_PACKED_BYTES).unwrap();
    let d_packed_v = gpu.alloc::<u8>(pool_rows * N_KV_HEADS * OSCAR_INT2_PACKED_BYTES).unwrap();
    let d_scale_k = gpu.alloc::<u16>(pool_rows * N_KV_HEADS * 2).unwrap();
    let d_scale_v = gpu.alloc::<u16>(pool_rows * N_KV_HEADS * 2).unwrap();
    let d_rot = gpu.alloc::<f32>(HEAD_DIM * HEAD_DIM).unwrap();
    d_rot.copy_from_host(&identity_rotation_flat()).unwrap();
    let block_table: Vec<i32> = (0..n_pages as i32).collect();
    let d_blk = gpu.alloc::<i32>(block_table.len()).unwrap();
    d_blk.copy_from_host(&block_table).unwrap();
    {
        let mut src = vec![0.0f32; kv_stride];
        for (i, s) in src.iter_mut().enumerate() { *s = ((i as f32) * 0.013).sin() * 0.2; }
        let d_src = gpu.alloc::<f32>(kv_stride).unwrap();
        d_src.copy_from_host(&src).unwrap();
        for pos in 0..seq_k {
            unsafe {
                laiath_oscar_compress_paged(d_src.as_ptr(), d_rot.as_ptr(), d_packed_k.as_mut_ptr(), d_scale_k.as_mut_ptr(), d_blk.as_ptr(), PAGE_SIZE as i32, pos as i32, N_KV_HEADS as i32, HEAD_DIM as i32, kv_stride as i32);
                laiath_oscar_compress_paged(d_src.as_ptr(), d_rot.as_ptr(), d_packed_v.as_mut_ptr(), d_scale_v.as_mut_ptr(), d_blk.as_ptr(), PAGE_SIZE as i32, pos as i32, N_KV_HEADS as i32, HEAD_DIM as i32, kv_stride as i32);
            }
        }
        gpu.sync();
    }
    let d_scratch_k = gpu.alloc::<u16>(pool_rows * N_KV_HEADS * HEAD_DIM).unwrap();
    let d_scratch_v = gpu.alloc::<u16>(pool_rows * N_KV_HEADS * HEAD_DIM).unwrap();
    let q: Vec<f32> = (0..N_Q_HEADS * SEQ_Q * HEAD_DIM).map(|i| ((i as f32) * 0.017).cos() * 0.1).collect();
    let d_q = gpu.alloc::<f32>(q.len()).unwrap();
    d_q.copy_from_host(&q).unwrap();
    let d_dst = gpu.alloc::<f32>(N_Q_HEADS * SEQ_Q * HEAD_DIM).unwrap();
    let part_out_sz = chunk_num * SEQ_Q * N_Q_HEADS * HEAD_DIM;
    let part_scalar_sz = chunk_num * SEQ_Q * N_Q_HEADS;
    let d_part_out = gpu.alloc::<f32>(part_out_sz).unwrap();
    let d_part_max = gpu.alloc::<f32>(part_scalar_sz).unwrap();
    let d_part_lse = gpu.alloc::<f32>(part_scalar_sz).unwrap();
    let scale = 1.0f32 / (HEAD_DIM as f32).sqrt();
    let iters = 30;

    // NON-FUSED: decompress K+V then bf16 SDP (the shipped decode-attn path).
    let mut rc_sdp = 0i32;
    let ms_nonfused = timed_median(gpu, iters, || unsafe {
        laiath_oscar_decompress_paged(d_packed_k.as_ptr(), d_scale_k.as_ptr(), d_blk.as_ptr(), d_rot.as_ptr(), d_scratch_k.as_mut_ptr(), PAGE_SIZE as i32, 0, seq_k as i32, N_KV_HEADS as i32, HEAD_DIM as i32);
        laiath_oscar_decompress_paged(d_packed_v.as_ptr(), d_scale_v.as_ptr(), d_blk.as_ptr(), d_rot.as_ptr(), d_scratch_v.as_mut_ptr(), PAGE_SIZE as i32, 0, seq_k as i32, N_KV_HEADS as i32, HEAD_DIM as i32);
        rc_sdp = laiath_esimd_gqa_attention_bf16_kv_decode_multiq_v2_lgrf_paged(
            d_q.as_ptr(), d_dst.as_mut_ptr(),
            d_part_out.as_mut_ptr(), d_part_max.as_mut_ptr(), d_part_lse.as_mut_ptr(),
            SEQ_Q as i32, seq_k as i32, N_Q_HEADS as i32, N_KV_HEADS as i32, HEAD_DIM as i32,
            scale, pos_start, QHPT, cs, cs,
            d_scratch_k.as_ptr(), d_scratch_v.as_ptr(), d_blk.as_ptr(), PAGE_SIZE as i32, 0,
            /*window_len*/ 0,
        );
    });
    assert_eq!(rc_sdp, 0, "non-fused SDP rc={rc_sdp} (shape miss)");

    // FUSED: the single dequant-in-attention kernel.
    let mut rc_fused = 0i32;
    let ms_fused = timed_median(gpu, iters, || unsafe {
        rc_fused = laiath_esimd_gqa_attention_oscar_decode_paged_lgrf(
            d_q.as_ptr(), d_dst.as_mut_ptr(),
            d_packed_k.as_ptr(), d_packed_v.as_ptr(), d_scale_k.as_ptr(), d_scale_v.as_ptr(),
            d_rot.as_ptr(), d_rot.as_ptr(), d_blk.as_ptr(), PAGE_SIZE as i32,
            seq_k as i32, N_Q_HEADS as i32, N_KV_HEADS as i32, HEAD_DIM as i32, scale, 0,
        );
    });
    assert_eq!(rc_fused, 0, "fused kernel rc={rc_fused}");

    let speedup = ms_nonfused / ms_fused;
    println!("\n===== OSCAR FUSED A/B (B390, seq_k={seq_k}, cs={cs}) =====");
    println!("  non-fused (decompress K+V + bf16 SDP) : {ms_nonfused:8.4} ms/step");
    println!("  fused     (dequant-in-attention)      : {ms_fused:8.4} ms/step");
    println!("  speedup (non-fused / fused)           : {speedup:8.2}x");
    println!("========================================================\n");
    assert!(ms_fused > 0.0 && ms_fused.is_finite());
    assert!(ms_nonfused > 0.0 && ms_nonfused.is_finite());
}

#[laiath_test_macros::laiath_test(wl="ALL", suite="CI,Nightly", tier="T2", status="skip", needs_gpu="inference", model="model-agnostic", feature="M3-batching", exe="none", api="none")]
#[test]
fn oscar_fused_ab_sweep() {
    let gpu = GpuDevice::init().expect("GPU init (B390)");
    // cs=256 is the SDP kernel's validated template instantiation (see the
    // 8k probe); chunk_num = ceil(seq_k/256) must stay <= 64, so seq_k <= 16384.
    run_ab(&gpu, 2048, 256);
    run_ab(&gpu, 8192, 256);
    run_ab(&gpu, 16384, 256);
}

use laiath_kernels::attention::laiath_gqa_attention_prefill_dpas_bf16_paged;

/// PREFILL probe — ⚠️ MISLEADING BASELINE, see #584. This compares decompress
/// vs `laiath_gqa_attention_prefill_dpas_bf16_paged` (the FAST DPAS prefill
/// kernel) and finds decompress = only ~3-7%, which once led to the WRONG
/// conclusion that OSCAR prefill fusion "isn't worth it" (PR #582). But OSCAR
/// prefill does NOT use the DPAS kernel — it runs decompress +
/// `fa_decode_sdp_with_paging` (the DECODE multiq SDP, which falls to slow
/// scalar/f32 tiers at seq_q>4). So this probe measures a kernel OSCAR prefill
/// never calls; the real fusion headroom is large (TQ already captures it via
/// the bf16io-causal prefill SDP / fused prefill). Kept for reference only —
/// the honest A/B is `oscar_prefill_ab_real_baseline` (fused vs OSCAR's REAL
/// decompress+multiq path). Do NOT cite this probe's % as fusion's ceiling.
fn run_prefill_probe(gpu: &GpuDevice, seq_q: usize, seq_k: usize) {
    let n_pages = seq_k.div_ceil(PAGE_SIZE);
    let pool_rows = n_pages * PAGE_SIZE;
    let kv_stride = N_KV_HEADS * HEAD_DIM;
    let d_packed_k = gpu.alloc::<u8>(pool_rows * N_KV_HEADS * OSCAR_INT2_PACKED_BYTES).unwrap();
    let d_packed_v = gpu.alloc::<u8>(pool_rows * N_KV_HEADS * OSCAR_INT2_PACKED_BYTES).unwrap();
    let d_scale_k = gpu.alloc::<u16>(pool_rows * N_KV_HEADS * 2).unwrap();
    let d_scale_v = gpu.alloc::<u16>(pool_rows * N_KV_HEADS * 2).unwrap();
    let d_rot = gpu.alloc::<f32>(HEAD_DIM * HEAD_DIM).unwrap();
    d_rot.copy_from_host(&identity_rotation_flat()).unwrap();
    let block_table: Vec<i32> = (0..n_pages as i32).collect();
    let d_blk = gpu.alloc::<i32>(block_table.len()).unwrap();
    d_blk.copy_from_host(&block_table).unwrap();
    {
        let mut src = vec![0.0f32; kv_stride];
        for (i, s) in src.iter_mut().enumerate() { *s = ((i as f32) * 0.013).sin() * 0.2; }
        let d_src = gpu.alloc::<f32>(kv_stride).unwrap();
        d_src.copy_from_host(&src).unwrap();
        for pos in 0..seq_k {
            unsafe {
                laiath_oscar_compress_paged(d_src.as_ptr(), d_rot.as_ptr(), d_packed_k.as_mut_ptr(), d_scale_k.as_mut_ptr(), d_blk.as_ptr(), PAGE_SIZE as i32, pos as i32, N_KV_HEADS as i32, HEAD_DIM as i32, kv_stride as i32);
                laiath_oscar_compress_paged(d_src.as_ptr(), d_rot.as_ptr(), d_packed_v.as_mut_ptr(), d_scale_v.as_mut_ptr(), d_blk.as_ptr(), PAGE_SIZE as i32, pos as i32, N_KV_HEADS as i32, HEAD_DIM as i32, kv_stride as i32);
            }
        }
        gpu.sync();
    }
    let d_scratch_k = gpu.alloc::<u16>(pool_rows * N_KV_HEADS * HEAD_DIM).unwrap();
    let d_scratch_v = gpu.alloc::<u16>(pool_rows * N_KV_HEADS * HEAD_DIM).unwrap();
    let q: Vec<f32> = (0..N_Q_HEADS * seq_q * HEAD_DIM).map(|i| ((i as f32) * 0.017).cos() * 0.1).collect();
    let d_q = gpu.alloc::<f32>(q.len()).unwrap();
    d_q.copy_from_host(&q).unwrap();
    let d_dst = gpu.alloc::<f32>(N_Q_HEADS * seq_q * HEAD_DIM).unwrap();
    let scale = 1.0f32 / (HEAD_DIM as f32).sqrt();
    let q_start = (seq_k - seq_q) as i32;
    let iters = 20;

    let ms_decompress = timed_median(gpu, iters, || unsafe {
        laiath_oscar_decompress_paged(d_packed_k.as_ptr(), d_scale_k.as_ptr(), d_blk.as_ptr(), d_rot.as_ptr(), d_scratch_k.as_mut_ptr(), PAGE_SIZE as i32, 0, seq_k as i32, N_KV_HEADS as i32, HEAD_DIM as i32);
        laiath_oscar_decompress_paged(d_packed_v.as_ptr(), d_scale_v.as_ptr(), d_blk.as_ptr(), d_rot.as_ptr(), d_scratch_v.as_mut_ptr(), PAGE_SIZE as i32, 0, seq_k as i32, N_KV_HEADS as i32, HEAD_DIM as i32);
    });
    // Production prefill SDP (the DPAS bf16 paged kernel prefill_from_pos uses),
    // reading the decompressed scratch as a single contiguous page-0 block.
    let mut rc = 0i32;
    let ms_sdp = timed_median(gpu, iters, || unsafe {
        rc = laiath_gqa_attention_prefill_dpas_bf16_paged(
            d_q.as_ptr(), d_dst.as_mut_ptr(),
            seq_q as i32, seq_k as i32, N_Q_HEADS as i32, N_KV_HEADS as i32, HEAD_DIM as i32,
            scale, q_start,
            d_scratch_k.as_ptr(), d_scratch_v.as_ptr(), d_blk.as_ptr(), PAGE_SIZE as i32, 0,
        );
    });
    let total = ms_decompress + ms_sdp;
    let frac = ms_decompress / total * 100.0;
    println!("\n===== OSCAR PREFILL PROBE — DPAS baseline, NOT OSCAR's real path (see #584) =====");
    println!("  (B390, seq_q={seq_q}, seq_k={seq_k}, sdp_rc={rc})");
    println!("  decompress K+V                       : {ms_decompress:8.4} ms");
    println!("  DPAS prefill SDP (NOT used by OSCAR) : {ms_sdp:8.4} ms");
    println!("  decompress fraction vs DPAS          : {frac:8.1}%  (MISLEADING — OSCAR uses the slow multiq SDP, not DPAS)");
    println!("=================================================================\n");
    assert!(ms_decompress > 0.0 && ms_sdp > 0.0);
}

#[laiath_test_macros::laiath_test(wl="ALL", suite="CI,Nightly", tier="T2", status="skip", needs_gpu="inference", model="model-agnostic", feature="M3-batching", exe="none", api="none")]
#[test]
#[ignore = "#584: misleading DPAS baseline; use oscar_prefill_ab_real_baseline instead"]
fn oscar_prefill_decompress_fraction() {
    let gpu = GpuDevice::init().expect("GPU init (B390)");
    // Realistic prefill chunks: seq_q query tokens attending over seq_k context.
    run_prefill_probe(&gpu, 512, 2048);
    run_prefill_probe(&gpu, 512, 8192);
    run_prefill_probe(&gpu, 128, 8192);
}

/// MTP-VERIFY probe (#578 follow-up). MTP-verify uses the DECODE multiq SDP
/// (`..._bf16_kv_decode_multiq_v2_lgrf_paged`) at seq_q = M (small, 2–5), NOT
/// the prefill DPAS kernel — so the SDP is cheap and decompress (paid once,
/// amortized over only M tokens) dominates, exactly like decode. This measures
/// decompress vs the real verify SDP to confirm a multi-query fused kernel is
/// worth building for the OSCAR+MTP path.
fn run_verify_probe(gpu: &GpuDevice, seq_q: usize, seq_k: usize, cs: i32) {
    let n_pages = seq_k.div_ceil(PAGE_SIZE);
    let pool_rows = n_pages * PAGE_SIZE;
    let kv_stride = N_KV_HEADS * HEAD_DIM;
    let pos_start = (seq_k - seq_q) as i32;
    let attend_len = pos_start + seq_q as i32;
    let chunk_num = ((attend_len + cs - 1) / cs) as usize;
    assert!(chunk_num <= 64, "chunk_num={chunk_num} > 64 (seq_k={seq_k} cs={cs})");
    let d_packed_k = gpu.alloc::<u8>(pool_rows * N_KV_HEADS * OSCAR_INT2_PACKED_BYTES).unwrap();
    let d_packed_v = gpu.alloc::<u8>(pool_rows * N_KV_HEADS * OSCAR_INT2_PACKED_BYTES).unwrap();
    let d_scale_k = gpu.alloc::<u16>(pool_rows * N_KV_HEADS * 2).unwrap();
    let d_scale_v = gpu.alloc::<u16>(pool_rows * N_KV_HEADS * 2).unwrap();
    let d_rot = gpu.alloc::<f32>(HEAD_DIM * HEAD_DIM).unwrap();
    d_rot.copy_from_host(&identity_rotation_flat()).unwrap();
    let block_table: Vec<i32> = (0..n_pages as i32).collect();
    let d_blk = gpu.alloc::<i32>(block_table.len()).unwrap();
    d_blk.copy_from_host(&block_table).unwrap();
    {
        let mut src = vec![0.0f32; kv_stride];
        for (i, s) in src.iter_mut().enumerate() { *s = ((i as f32) * 0.013).sin() * 0.2; }
        let d_src = gpu.alloc::<f32>(kv_stride).unwrap();
        d_src.copy_from_host(&src).unwrap();
        for pos in 0..seq_k {
            unsafe {
                laiath_oscar_compress_paged(d_src.as_ptr(), d_rot.as_ptr(), d_packed_k.as_mut_ptr(), d_scale_k.as_mut_ptr(), d_blk.as_ptr(), PAGE_SIZE as i32, pos as i32, N_KV_HEADS as i32, HEAD_DIM as i32, kv_stride as i32);
                laiath_oscar_compress_paged(d_src.as_ptr(), d_rot.as_ptr(), d_packed_v.as_mut_ptr(), d_scale_v.as_mut_ptr(), d_blk.as_ptr(), PAGE_SIZE as i32, pos as i32, N_KV_HEADS as i32, HEAD_DIM as i32, kv_stride as i32);
            }
        }
        gpu.sync();
    }
    let d_scratch_k = gpu.alloc::<u16>(pool_rows * N_KV_HEADS * HEAD_DIM).unwrap();
    let d_scratch_v = gpu.alloc::<u16>(pool_rows * N_KV_HEADS * HEAD_DIM).unwrap();
    let q: Vec<f32> = (0..N_Q_HEADS * seq_q * HEAD_DIM).map(|i| ((i as f32) * 0.017).cos() * 0.1).collect();
    let d_q = gpu.alloc::<f32>(q.len()).unwrap();
    d_q.copy_from_host(&q).unwrap();
    let d_dst = gpu.alloc::<f32>(N_Q_HEADS * seq_q * HEAD_DIM).unwrap();
    let part_out_sz = chunk_num * seq_q * N_Q_HEADS * HEAD_DIM;
    let part_scalar_sz = chunk_num * seq_q * N_Q_HEADS;
    let d_part_out = gpu.alloc::<f32>(part_out_sz).unwrap();
    let d_part_max = gpu.alloc::<f32>(part_scalar_sz).unwrap();
    let d_part_lse = gpu.alloc::<f32>(part_scalar_sz).unwrap();
    let scale = 1.0f32 / (HEAD_DIM as f32).sqrt();
    let iters = 30;

    let ms_decompress = timed_median(gpu, iters, || unsafe {
        laiath_oscar_decompress_paged(d_packed_k.as_ptr(), d_scale_k.as_ptr(), d_blk.as_ptr(), d_rot.as_ptr(), d_scratch_k.as_mut_ptr(), PAGE_SIZE as i32, 0, seq_k as i32, N_KV_HEADS as i32, HEAD_DIM as i32);
        laiath_oscar_decompress_paged(d_packed_v.as_ptr(), d_scale_v.as_ptr(), d_blk.as_ptr(), d_rot.as_ptr(), d_scratch_v.as_mut_ptr(), PAGE_SIZE as i32, 0, seq_k as i32, N_KV_HEADS as i32, HEAD_DIM as i32);
    });
    let mut rc = 0i32;
    let ms_sdp = timed_median(gpu, iters, || unsafe {
        rc = laiath_esimd_gqa_attention_bf16_kv_decode_multiq_v2_lgrf_paged(
            d_q.as_ptr(), d_dst.as_mut_ptr(),
            d_part_out.as_mut_ptr(), d_part_max.as_mut_ptr(), d_part_lse.as_mut_ptr(),
            seq_q as i32, seq_k as i32, N_Q_HEADS as i32, N_KV_HEADS as i32, HEAD_DIM as i32,
            scale, pos_start, QHPT, cs, cs,
            d_scratch_k.as_ptr(), d_scratch_v.as_ptr(), d_blk.as_ptr(), PAGE_SIZE as i32, 0,
            /*window_len*/ 0,
        );
    });
    assert_eq!(rc, 0, "verify SDP rc={rc} (shape miss seq_q={seq_q} cs={cs})");
    let total = ms_decompress + ms_sdp;
    let frac = ms_decompress / total * 100.0;
    println!("\n===== OSCAR MTP-VERIFY PROBE (B390, seq_q={seq_q}, seq_k={seq_k}, cs={cs}) =====");
    println!("  decompress K+V (fusion removes) : {ms_decompress:8.4} ms");
    println!("  verify multiq SDP (fusion keeps): {ms_sdp:8.4} ms");
    println!("  decompress fraction             : {frac:8.1}%  <- fusion's max possible win");
    println!("=================================================================\n");
    assert!(ms_decompress > 0.0 && ms_sdp > 0.0);
}

#[laiath_test_macros::laiath_test(wl="ALL", suite="CI,Nightly", tier="T2", status="skip", needs_gpu="inference", model="model-agnostic", feature="M3-batching", exe="none", api="none")]
#[test]
fn oscar_mtp_verify_decompress_fraction() {
    let gpu = GpuDevice::init().expect("GPU init (B390)");
    // MTP-verify uses the decode multiq SDP at seq_q = M (small). cs=256 is the
    // validated instantiation; seq_k <= 16384 keeps chunk_num <= 64.
    run_verify_probe(&gpu, 2, 8192, 256);
    run_verify_probe(&gpu, 4, 8192, 256);
    run_verify_probe(&gpu, 4, 2048, 256);
}

use laiath_kernels::attention::laiath_esimd_gqa_attention_oscar_decode_paged_lgrf_mq;

/// Direct A/B for MTP-verify: the fused `_mq` causal kernel vs the shipped
/// (decompress + multiq causal SDP) path at seq_q = M, on identical pools.
fn run_verify_ab(gpu: &GpuDevice, seq_q: usize, seq_k: usize, cs: i32) {
    let n_pages = seq_k.div_ceil(PAGE_SIZE);
    let pool_rows = n_pages * PAGE_SIZE;
    let kv_stride = N_KV_HEADS * HEAD_DIM;
    let pos_start = (seq_k - seq_q) as i32;
    let attend_len = pos_start + seq_q as i32;
    let chunk_num = ((attend_len + cs - 1) / cs) as usize;
    assert!(chunk_num <= 64);
    let d_pk = gpu.alloc::<u8>(pool_rows * N_KV_HEADS * OSCAR_INT2_PACKED_BYTES).unwrap();
    let d_pv = gpu.alloc::<u8>(pool_rows * N_KV_HEADS * OSCAR_INT2_PACKED_BYTES).unwrap();
    let d_sk = gpu.alloc::<u16>(pool_rows * N_KV_HEADS * 2).unwrap();
    let d_sv = gpu.alloc::<u16>(pool_rows * N_KV_HEADS * 2).unwrap();
    let d_rot = gpu.alloc::<f32>(HEAD_DIM * HEAD_DIM).unwrap();
    d_rot.copy_from_host(&identity_rotation_flat()).unwrap();
    let block_table: Vec<i32> = (0..n_pages as i32).collect();
    let d_blk = gpu.alloc::<i32>(block_table.len()).unwrap();
    d_blk.copy_from_host(&block_table).unwrap();
    {
        let mut src = vec![0.0f32; kv_stride];
        for (i, s) in src.iter_mut().enumerate() { *s = ((i as f32) * 0.013).sin() * 0.2; }
        let d_src = gpu.alloc::<f32>(kv_stride).unwrap();
        d_src.copy_from_host(&src).unwrap();
        for pos in 0..seq_k { unsafe {
            laiath_oscar_compress_paged(d_src.as_ptr(), d_rot.as_ptr(), d_pk.as_mut_ptr(), d_sk.as_mut_ptr(), d_blk.as_ptr(), PAGE_SIZE as i32, pos as i32, N_KV_HEADS as i32, HEAD_DIM as i32, kv_stride as i32);
            laiath_oscar_compress_paged(d_src.as_ptr(), d_rot.as_ptr(), d_pv.as_mut_ptr(), d_sv.as_mut_ptr(), d_blk.as_ptr(), PAGE_SIZE as i32, pos as i32, N_KV_HEADS as i32, HEAD_DIM as i32, kv_stride as i32);
        }}
        gpu.sync();
    }
    let d_sck = gpu.alloc::<u16>(pool_rows * N_KV_HEADS * HEAD_DIM).unwrap();
    let d_scv = gpu.alloc::<u16>(pool_rows * N_KV_HEADS * HEAD_DIM).unwrap();
    let q: Vec<f32> = (0..N_Q_HEADS * seq_q * HEAD_DIM).map(|i| ((i as f32) * 0.017).cos() * 0.1).collect();
    let d_q = gpu.alloc::<f32>(q.len()).unwrap();
    d_q.copy_from_host(&q).unwrap();
    let d_dst = gpu.alloc::<f32>(N_Q_HEADS * seq_q * HEAD_DIM).unwrap();
    let part_out = gpu.alloc::<f32>(chunk_num * seq_q * N_Q_HEADS * HEAD_DIM).unwrap();
    let part_max = gpu.alloc::<f32>(chunk_num * seq_q * N_Q_HEADS).unwrap();
    let part_lse = gpu.alloc::<f32>(chunk_num * seq_q * N_Q_HEADS).unwrap();
    let scale = 1.0f32 / (HEAD_DIM as f32).sqrt();
    let iters = 30;
    let mut rc1 = 0i32;
    let ms_nonfused = timed_median(gpu, iters, || unsafe {
        laiath_oscar_decompress_paged(d_pk.as_ptr(), d_sk.as_ptr(), d_blk.as_ptr(), d_rot.as_ptr(), d_sck.as_mut_ptr(), PAGE_SIZE as i32, 0, seq_k as i32, N_KV_HEADS as i32, HEAD_DIM as i32);
        laiath_oscar_decompress_paged(d_pv.as_ptr(), d_sv.as_ptr(), d_blk.as_ptr(), d_rot.as_ptr(), d_scv.as_mut_ptr(), PAGE_SIZE as i32, 0, seq_k as i32, N_KV_HEADS as i32, HEAD_DIM as i32);
        rc1 = laiath_esimd_gqa_attention_bf16_kv_decode_multiq_v2_lgrf_paged(
            d_q.as_ptr(), d_dst.as_mut_ptr(), part_out.as_mut_ptr(), part_max.as_mut_ptr(), part_lse.as_mut_ptr(),
            seq_q as i32, seq_k as i32, N_Q_HEADS as i32, N_KV_HEADS as i32, HEAD_DIM as i32,
            scale, pos_start, QHPT, cs, cs, d_sck.as_ptr(), d_scv.as_ptr(), d_blk.as_ptr(), PAGE_SIZE as i32, 0, /*window_len*/ 0);
    });
    assert_eq!(rc1, 0);
    let mut rc2 = 0i32;
    let ms_fused = timed_median(gpu, iters, || unsafe {
        rc2 = laiath_esimd_gqa_attention_oscar_decode_paged_lgrf_mq(
            d_q.as_ptr(), d_dst.as_mut_ptr(), d_pk.as_ptr(), d_pv.as_ptr(), d_sk.as_ptr(), d_sv.as_ptr(),
            d_rot.as_ptr(), d_rot.as_ptr(), d_blk.as_ptr(), PAGE_SIZE as i32,
            seq_q as i32, seq_k as i32, pos_start, N_Q_HEADS as i32, N_KV_HEADS as i32, HEAD_DIM as i32, scale, 0);
    });
    assert_eq!(rc2, 0);
    let speedup = ms_nonfused / ms_fused;
    println!("\n===== OSCAR MTP-VERIFY A/B (B390, seq_q={seq_q}, seq_k={seq_k}) =====");
    println!("  non-fused (decompress + multiq SDP) : {ms_nonfused:8.4} ms");
    println!("  fused     (_mq causal)              : {ms_fused:8.4} ms");
    println!("  speedup                             : {speedup:8.2}x");
    println!("=================================================================\n");
}

#[laiath_test_macros::laiath_test(wl="ALL", suite="CI,Nightly", tier="T2", status="skip", needs_gpu="inference", model="model-agnostic", feature="M3-batching", exe="none", api="none")]
#[test]
fn oscar_mtp_verify_ab() {
    let gpu = GpuDevice::init().expect("GPU init (B390)");
    run_verify_ab(&gpu, 2, 8192, 256);
    run_verify_ab(&gpu, 4, 8192, 256);
    run_verify_ab(&gpu, 4, 16384, 256);
}

/// PREFILL-shape A/B with the CORRECT baseline (#528 re-check). OSCAR prefill
/// actually runs `decompress_paged ×2 + fa_decode_sdp_with_paging` (the decode
/// multiq SDP — forward.rs notes it is ~3× slower than the DPAS prefill kernel,
/// which OSCAR prefill does NOT use). The earlier `oscar_prefill_decompress_fraction`
/// probe wrongly compared against the fast DPAS kernel. This measures the fused
/// `_mq` causal kernel vs OSCAR prefill's REAL path at large seq_q.
///
/// NOTE (#584): `run_verify_ab`'s non-fused leg is the DECODE multiq SDP, which
/// **shape-misses (rc=1) at prefill seq_q (128/512)** — that miss IS the finding:
/// OSCAR prefill could not use the fast multiq path at real chunk sizes and fell
/// to slow scalar/f32 tiers. The fix routes OSCAR prefill through
/// `laiath_esimd_sdp_hd256_bf16io_causal_lgrf` (the contiguous causal prefill SDP
/// TQ uses by default), validated end-to-end via the API: byte-identical output
/// with `LAIATH_OSCAR_PREFILL_BF16SDP` default vs =0, prefill ~57s vs ~65s at a
/// 40-tok prompt on B390/35B (attention win grows with context; offload-reload
/// dominates at small ctx). Ignored — the kernel-level A/B is not meaningful
/// because the old kernel rejects prefill shapes by design.
#[laiath_test_macros::laiath_test(wl="ALL", suite="CI,Nightly", tier="T2", status="skip", needs_gpu="inference", model="model-agnostic", feature="M3-batching", exe="none", api="none")]
#[test]
#[ignore = "#584: multiq SDP shape-misses at prefill seq_q (that's the point); see API e2e in oscar-fused-stage2 doc"]
fn oscar_prefill_ab_real_baseline() {
    let gpu = GpuDevice::init().expect("GPU init (B390)");
    run_verify_ab(&gpu, 128, 8192, 256);
    run_verify_ab(&gpu, 512, 8192, 256);
    run_verify_ab(&gpu, 512, 16384, 256);
}

use laiath_kernels::attention::laiath_esimd_sdp_hd256_bf16io_causal_lgrf;
use laiath_kernels::elementwise as ew;

/// #584 LEVEL-2 prefill A/B: fully-fused q-hoisted `_mq` (reads packed INT2
/// directly) vs the merged LEVEL-1 baseline (decompress ×2 + bf16io-causal
/// prefill SDP — exactly what OSCAR `prefill_from_pos` runs today). Same pools.
/// This is the honest comparison for the level-2 decision.
fn run_prefill_fused_ab(gpu: &GpuDevice, seq_q: usize, seq_k: usize) {
    let n_pages = seq_k.div_ceil(PAGE_SIZE);
    let pool_rows = n_pages * PAGE_SIZE;
    let kv_stride = N_KV_HEADS * HEAD_DIM;
    let pos_start = (seq_k - seq_q) as i32;
    let d_pk = gpu.alloc::<u8>(pool_rows * N_KV_HEADS * OSCAR_INT2_PACKED_BYTES).unwrap();
    let d_pv = gpu.alloc::<u8>(pool_rows * N_KV_HEADS * OSCAR_INT2_PACKED_BYTES).unwrap();
    let d_sk = gpu.alloc::<u16>(pool_rows * N_KV_HEADS * 2).unwrap();
    let d_sv = gpu.alloc::<u16>(pool_rows * N_KV_HEADS * 2).unwrap();
    let d_rot = gpu.alloc::<f32>(HEAD_DIM * HEAD_DIM).unwrap();
    d_rot.copy_from_host(&identity_rotation_flat()).unwrap();
    let block_table: Vec<i32> = (0..n_pages as i32).collect();
    let d_blk = gpu.alloc::<i32>(block_table.len()).unwrap();
    d_blk.copy_from_host(&block_table).unwrap();
    {
        let mut src = vec![0.0f32; kv_stride];
        for (i, s) in src.iter_mut().enumerate() { *s = ((i as f32) * 0.013).sin() * 0.2; }
        let d_src = gpu.alloc::<f32>(kv_stride).unwrap();
        d_src.copy_from_host(&src).unwrap();
        for pos in 0..seq_k { unsafe {
            laiath_oscar_compress_paged(d_src.as_ptr(), d_rot.as_ptr(), d_pk.as_mut_ptr(), d_sk.as_mut_ptr(), d_blk.as_ptr(), PAGE_SIZE as i32, pos as i32, N_KV_HEADS as i32, HEAD_DIM as i32, kv_stride as i32);
            laiath_oscar_compress_paged(d_src.as_ptr(), d_rot.as_ptr(), d_pv.as_mut_ptr(), d_sv.as_mut_ptr(), d_blk.as_ptr(), PAGE_SIZE as i32, pos as i32, N_KV_HEADS as i32, HEAD_DIM as i32, kv_stride as i32);
        }}
        gpu.sync();
    }
    // contiguous bf16 scratch for the level-1 baseline (decompress target)
    let d_sck = gpu.alloc::<u16>(pool_rows * N_KV_HEADS * HEAD_DIM).unwrap();
    let d_scv = gpu.alloc::<u16>(pool_rows * N_KV_HEADS * HEAD_DIM).unwrap();
    let qf: Vec<f32> = (0..N_Q_HEADS * seq_q * HEAD_DIM).map(|i| ((i as f32) * 0.017).cos() * 0.1).collect();
    let d_q = gpu.alloc::<f32>(qf.len()).unwrap();
    d_q.copy_from_host(&qf).unwrap();
    let d_qbf16 = gpu.alloc::<u16>(N_Q_HEADS * seq_q * HEAD_DIM).unwrap();
    let d_obf16 = gpu.alloc::<u16>(N_Q_HEADS * seq_q * HEAD_DIM).unwrap();
    let d_dst = gpu.alloc::<f32>(N_Q_HEADS * seq_q * HEAD_DIM).unwrap();
    let alpha = vec![1.0f32; N_Q_HEADS]; let d_alpha = gpu.alloc::<f32>(alpha.len()).unwrap();
    d_alpha.copy_from_host(&alpha).unwrap();
    let scale = 1.0f32 / (HEAD_DIM as f32).sqrt();
    let iters = 20;

    // LEVEL-1 baseline: decompress K+V -> contiguous bf16 scratch, then bf16io
    // causal SDP (q f32->bf16 each iter, as the engine does).
    let mut rc1 = 0i32;
    let ms_level1 = timed_median(gpu, iters, || unsafe {
        laiath_oscar_decompress_paged(d_pk.as_ptr(), d_sk.as_ptr(), d_blk.as_ptr(), d_rot.as_ptr(), d_sck.as_mut_ptr(), PAGE_SIZE as i32, 0, seq_k as i32, N_KV_HEADS as i32, HEAD_DIM as i32);
        laiath_oscar_decompress_paged(d_pv.as_ptr(), d_sv.as_ptr(), d_blk.as_ptr(), d_rot.as_ptr(), d_scv.as_mut_ptr(), PAGE_SIZE as i32, 0, seq_k as i32, N_KV_HEADS as i32, HEAD_DIM as i32);
        ew::laiath_f32_to_bf16(d_q.as_ptr(), d_qbf16.as_mut_ptr(), (N_Q_HEADS * seq_q * HEAD_DIM) as i32);
        rc1 = laiath_esimd_sdp_hd256_bf16io_causal_lgrf(
            d_qbf16.as_ptr(), d_sck.as_ptr(), d_scv.as_ptr(), d_alpha.as_ptr(), d_obf16.as_mut_ptr(),
            seq_q as i32, seq_k as i32, N_Q_HEADS as i32, N_KV_HEADS as i32, 1);
    });
    assert_eq!(rc1, 0, "level-1 bf16io SDP rc={rc1} (seq_q={seq_q})");

    // LEVEL-2: fully-fused q-hoisted _mq directly over packed INT2.
    let mut rc2 = 0i32;
    let ms_level2 = timed_median(gpu, iters, || unsafe {
        rc2 = laiath_esimd_gqa_attention_oscar_decode_paged_lgrf_mq(
            d_q.as_ptr(), d_dst.as_mut_ptr(), d_pk.as_ptr(), d_pv.as_ptr(), d_sk.as_ptr(), d_sv.as_ptr(),
            d_rot.as_ptr(), d_rot.as_ptr(), d_blk.as_ptr(), PAGE_SIZE as i32,
            seq_q as i32, seq_k as i32, pos_start, N_Q_HEADS as i32, N_KV_HEADS as i32, HEAD_DIM as i32, scale, 0);
    });
    assert_eq!(rc2, 0, "level-2 fused _mq rc={rc2} (seq_q={seq_q})");

    let speedup = ms_level1 / ms_level2;
    println!("\n===== OSCAR PREFILL LEVEL-2 A/B (B390, seq_q={seq_q}, seq_k={seq_k}) =====");
    println!("  level-1 (decompress + bf16io-causal SDP) : {ms_level1:8.4} ms");
    println!("  level-2 (fully-fused q-hoist _mq)        : {ms_level2:8.4} ms");
    println!("  speedup (level1 / level2)                : {speedup:8.2}x");
    println!("=================================================================\n");
}

#[laiath_test_macros::laiath_test(wl="ALL", suite="CI,Nightly", tier="T2", status="skip", needs_gpu="inference", model="model-agnostic", feature="M3-batching", exe="none", api="none")]
#[test]
fn oscar_prefill_level2_ab() {
    let gpu = GpuDevice::init().expect("GPU init (B390)");
    run_prefill_fused_ab(&gpu, 128, 8192);
    run_prefill_fused_ab(&gpu, 512, 8192);
    run_prefill_fused_ab(&gpu, 512, 16384);
}

// ===== Task 0 (#5): offload batched-MoE de-risking spike =====
// (import paths adjusted vs plan: laiath_dequant_matvec_q4_k lives in
// `dequant`, laiath_esimd_swiglu in `elementwise`; signatures match the
// plan's call sites verbatim.)
use laiath_kernels::dequant::{laiath_dequant_matvec_q4_k, laiath_esimd_moe_gate_up_swiglu_q4k_soa_fused,
    laiath_esimd_dequant_matvec_q4_k_soa_batched_perbatch};
use laiath_kernels::elementwise::{laiath_esimd_swiglu, laiath_scaled_add};

const INTERMEDIATE: usize = 512;
const HIDDEN: usize = 2048;
const N_USED: usize = 8;
// Q4_K block = 144 bytes / 256 weights → per-expert byte sizes:
fn q4k_bytes(nrows: usize, ncols: usize) -> usize { nrows * (ncols / 256) * 144 }

#[laiath_test_macros::laiath_test(wl="ALL", suite="CI,Nightly", tier="T2", status="skip", needs_gpu="inference", model="model-agnostic", feature="M3-batching", exe="none", api="none")]
#[test]
fn offload_batched_moe_spike() {
    let gpu = GpuDevice::init().expect("GPU init (B390)");
    let gate_bytes = q4k_bytes(INTERMEDIATE, HIDDEN);   // gate: [512,2048]
    let down_bytes = q4k_bytes(HIDDEN, INTERMEDIATE);   // down: [2048,512]
    // 8 experts, each gate/up/down filled with deterministic non-zero bytes.
    let d_gate = gpu.alloc::<u8>(N_USED * gate_bytes).unwrap();
    let d_up   = gpu.alloc::<u8>(N_USED * gate_bytes).unwrap();
    let d_down = gpu.alloc::<u8>(N_USED * down_bytes).unwrap();
    for (buf, n) in [(&d_gate, gate_bytes), (&d_up, gate_bytes), (&d_down, down_bytes)] {
        let h: Vec<u8> = (0..N_USED*n).map(|i| ((i * 7 + 1) & 0xff) as u8).collect();
        buf.copy_from_host(&h).unwrap();
    }
    let d_in = gpu.alloc::<f32>(HIDDEN).unwrap();
    d_in.copy_from_host(&vec![0.01f32; HIDDEN]).unwrap();
    let d_gate_out = gpu.alloc::<f32>(N_USED * INTERMEDIATE).unwrap();
    let d_up_out   = gpu.alloc::<f32>(N_USED * INTERMEDIATE).unwrap();
    let d_act      = gpu.alloc::<f32>(N_USED * INTERMEDIATE).unwrap();
    let d_down_out = gpu.alloc::<f32>(N_USED * HIDDEN).unwrap();
    let idx: Vec<i32> = (0..N_USED as i32).collect();
    let d_idx = gpu.alloc::<i32>(N_USED).unwrap();
    d_idx.copy_from_host(&idx).unwrap();
    let iters = 50;

    // (A) micro-dispatch path: 8 experts × {gate,up,swiglu,down}
    let ms_micro = timed_median(&gpu, iters, || unsafe {
        for e in 0..N_USED {
            let g = d_gate.as_ptr().add(e * gate_bytes);
            let u = d_up.as_ptr().add(e * gate_bytes);
            let dn = d_down.as_ptr().add(e * down_bytes);
            laiath_dequant_matvec_q4_k(g, d_in.as_ptr(), d_gate_out.as_mut_ptr().add(e*INTERMEDIATE), INTERMEDIATE as i32, HIDDEN as i32);
            laiath_dequant_matvec_q4_k(u, d_in.as_ptr(), d_up_out.as_mut_ptr().add(e*INTERMEDIATE), INTERMEDIATE as i32, HIDDEN as i32);
            laiath_esimd_swiglu(d_gate_out.as_ptr().add(e*INTERMEDIATE), d_up_out.as_ptr().add(e*INTERMEDIATE), d_act.as_mut_ptr().add(e*INTERMEDIATE), INTERMEDIATE as i32);
            laiath_dequant_matvec_q4_k(dn, d_act.as_ptr().add(e*INTERMEDIATE), d_down_out.as_mut_ptr().add(e*HIDDEN), HIDDEN as i32, INTERMEDIATE as i32);
        }
    });

    // (B) batched gate+up+swiglu over 8 experts in one dispatch (down still per-expert
    //     since no batched routed-down kernel exists — that gap is noted in the plan).
    //     NOTE: the SOA-fused kernel takes the split planes; for the spike we approximate
    //     dispatch cost by passing the same packed buffer to all four plane args (timing
    //     is dispatch-bound, not output-correct — this measures LAUNCH cost only).
    let ms_batched = timed_median(&gpu, iters, || unsafe {
        laiath_esimd_moe_gate_up_swiglu_q4k_soa_fused(
            d_gate.as_ptr(), d_gate.as_ptr(), d_gate.as_ptr(), d_gate.as_ptr(),
            d_up.as_ptr(), d_up.as_ptr(), d_up.as_ptr(), d_up.as_ptr(),
            d_idx.as_ptr(), d_in.as_ptr(), d_act.as_mut_ptr(),
            INTERMEDIATE as i32, HIDDEN as i32, N_USED as i32);
        for e in 0..N_USED {
            laiath_dequant_matvec_q4_k(d_down.as_ptr().add(e*down_bytes), d_act.as_ptr().add(e*INTERMEDIATE), d_down_out.as_mut_ptr().add(e*HIDDEN), HIDDEN as i32, INTERMEDIATE as i32);
        }
    });

    let speedup = ms_micro / ms_batched;
    println!("\n===== OFFLOAD BATCHED-MoE SPIKE (B390, M=1, n_used=8) =====");
    println!("  micro-dispatch (8x gate+up+swiglu+down)   : {ms_micro:8.4} ms");
    println!("  batched gate+up+swiglu (+per-expert down) : {ms_batched:8.4} ms");
    println!("  speedup                                   : {speedup:8.2}x");
    println!("  KILL-GATE: proceed only if speedup > ~1.5x; else batching at M=1 not worth it");
    println!("============================================================\n");
}

// ===== #5 follow-up: the EXACT soa_run gather, sync vs async d2d =====
//
// The batched-offload path's regression was traced to ExpertCache::soa_run's
// per-token gather: 13 SOA planes × 8 experts = 104 device→device copies into
// a plane-contiguous scratch. The synchronous laiath_gpu_memcpy_d2d .wait()s on
// EVERY copy (gpu_runtime.cpp), so the gather pays 104 full in-order-queue
// drains/layer (~2.7 ms) — more than the 0.85 ms it was trying to save. This
// benchmark reproduces that EXACT copy pattern (not a proxy) and measures the
// fix: issue all 104 copies async on the in-order queue + ONE drain at the end.
// (Unlike `offload_batched_moe_spike`, this exercises the literal bottleneck:
// the copy primitive and copy count soa_run actually uses.)
use laiath_kernels::gpu::{laiath_gpu_memcpy_d2d, laiath_gpu_memcpy_d2d_async};

// Split packed Q4_K bytes (144 B/block: 2 d|2 dmin|12 scales|128 qs) into the
// four SOA planes, block-major. Mirrors weights::split_q4k_to_soa for the spike.
fn split_q4k(packed: &[u8]) -> (Vec<u8>, Vec<u8>, Vec<u8>, Vec<u8>) {
    const BLK: usize = 144;
    let n = packed.len() / BLK;
    let (mut d, mut dmin, mut sc, mut qs) =
        (Vec::with_capacity(n*2), Vec::with_capacity(n*2), Vec::with_capacity(n*12), Vec::with_capacity(n*128));
    for b in 0..n {
        let s = &packed[b*BLK..(b+1)*BLK];
        d.extend_from_slice(&s[0..2]);
        dmin.extend_from_slice(&s[2..4]);
        sc.extend_from_slice(&s[4..16]);
        qs.extend_from_slice(&s[16..144]);
    }
    (d, dmin, sc, qs)
}

/// #5 follow-up: the GATHER-FREE batched leg. The bandwidth-floor result
/// (`soa_gather_sync_vs_async_d2d`) proved any per-token plane gather costs
/// >2 ms on B390 UMA — more than the 0.87 ms micro-dispatch baseline — so the
/// only way batching can win is to read each expert's SOA planes IN PLACE
/// (scattered across slots) with NO copy. This spike measures exactly that:
///   (A) baseline: 8 experts × {gate matvec, up matvec, swiglu, down matvec,
///       scaled_add} = 40 micro-dispatches over AOS weights.
///   (C) gather-free: 8 experts × {fused gate+up+swiglu (n_batch=1), SOA down
///       (n_batch=1), scaled_add} = 24 dispatches over SCATTERED SOA planes.
/// Each expert's planes live in a SEPARATE allocation (worst-case scatter),
/// exactly like the LRU cache slots `soa_slot_planes` returns.
#[laiath_test_macros::laiath_test(wl="ALL", suite="CI,Nightly", tier="T2", status="skip", needs_gpu="inference", model="model-agnostic", feature="M3-batching", exe="none", api="none")]
#[test]
fn gather_free_perslot_fused_spike() {
    let gpu = GpuDevice::init().expect("GPU init (B390)");
    let gate_bytes = q4k_bytes(INTERMEDIATE, HIDDEN);   // gate/up: [512,2048]
    let down_bytes = q4k_bytes(HIDDEN, INTERMEDIATE);   // down: [2048,512]

    // AOS weights for the baseline (one contiguous block of 8 experts each).
    let h_gate: Vec<u8> = (0..N_USED*gate_bytes).map(|i| ((i*7+1)&0xff) as u8).collect();
    let h_up:   Vec<u8> = (0..N_USED*gate_bytes).map(|i| ((i*5+3)&0xff) as u8).collect();
    let h_down: Vec<u8> = (0..N_USED*down_bytes).map(|i| ((i*3+9)&0xff) as u8).collect();
    let d_gate = gpu.alloc::<u8>(N_USED*gate_bytes).unwrap(); d_gate.copy_from_host(&h_gate).unwrap();
    let d_up   = gpu.alloc::<u8>(N_USED*gate_bytes).unwrap(); d_up.copy_from_host(&h_up).unwrap();
    let d_down = gpu.alloc::<u8>(N_USED*down_bytes).unwrap(); d_down.copy_from_host(&h_down).unwrap();

    // Scattered SOA planes — one separate allocation per expert per plane,
    // mimicking the cache's per-slot SOA regions (NOT contiguous).
    struct Planes { d: laiath_kernels::gpu::DeviceBuffer<u8>, dmin: laiath_kernels::gpu::DeviceBuffer<u8>,
                    sc: laiath_kernels::gpu::DeviceBuffer<u8>, qs: laiath_kernels::gpu::DeviceBuffer<u8> }
    let mk = |packed: &[u8]| -> Planes {
        let (d,dmin,sc,qs) = split_q4k(packed);
        let pd = gpu.alloc::<u8>(d.len()).unwrap(); pd.copy_from_host(&d).unwrap();
        let pm = gpu.alloc::<u8>(dmin.len()).unwrap(); pm.copy_from_host(&dmin).unwrap();
        let ps = gpu.alloc::<u8>(sc.len()).unwrap(); ps.copy_from_host(&sc).unwrap();
        let pq = gpu.alloc::<u8>(qs.len()).unwrap(); pq.copy_from_host(&qs).unwrap();
        Planes { d: pd, dmin: pm, sc: ps, qs: pq }
    };
    let gate_pl: Vec<Planes> = (0..N_USED).map(|e| mk(&h_gate[e*gate_bytes..(e+1)*gate_bytes])).collect();
    let up_pl:   Vec<Planes> = (0..N_USED).map(|e| mk(&h_up[e*gate_bytes..(e+1)*gate_bytes])).collect();
    let down_pl: Vec<Planes> = (0..N_USED).map(|e| mk(&h_down[e*down_bytes..(e+1)*down_bytes])).collect();

    let d_in = gpu.alloc::<f32>(HIDDEN).unwrap();
    d_in.copy_from_host(&vec![0.01f32; HIDDEN]).unwrap();
    let d_gate_out = gpu.alloc::<f32>(INTERMEDIATE).unwrap();
    let d_up_out   = gpu.alloc::<f32>(INTERMEDIATE).unwrap();
    let d_act      = gpu.alloc::<f32>(INTERMEDIATE).unwrap();
    let d_down_out = gpu.alloc::<f32>(HIDDEN).unwrap();
    let d_accum    = gpu.alloc::<f32>(HIDDEN).unwrap();
    let d_idx0 = gpu.alloc::<i32>(1).unwrap(); d_idx0.copy_from_host(&[0i32]).unwrap();
    let iters = 50;

    // (A) baseline 40 micro-dispatches over AOS.
    let ms_micro = timed_median(&gpu, iters, || unsafe {
        for e in 0..N_USED {
            let g = d_gate.as_ptr().add(e*gate_bytes);
            let u = d_up.as_ptr().add(e*gate_bytes);
            let dn = d_down.as_ptr().add(e*down_bytes);
            laiath_dequant_matvec_q4_k(g, d_in.as_ptr(), d_gate_out.as_mut_ptr(), INTERMEDIATE as i32, HIDDEN as i32);
            laiath_dequant_matvec_q4_k(u, d_in.as_ptr(), d_up_out.as_mut_ptr(), INTERMEDIATE as i32, HIDDEN as i32);
            laiath_esimd_swiglu(d_gate_out.as_ptr(), d_up_out.as_ptr(), d_act.as_mut_ptr(), INTERMEDIATE as i32);
            laiath_dequant_matvec_q4_k(dn, d_act.as_ptr(), d_down_out.as_mut_ptr(), HIDDEN as i32, INTERMEDIATE as i32);
            laiath_scaled_add(d_accum.as_mut_ptr(), d_down_out.as_ptr(), 0.125f32, HIDDEN as i32);
        }
    });

    // (C) gather-free: 24 dispatches over scattered SOA (fused g+u+swiglu, SOA down, accum).
    let ms_gf = timed_median(&gpu, iters, || unsafe {
        for e in 0..N_USED {
            laiath_esimd_moe_gate_up_swiglu_q4k_soa_fused(
                gate_pl[e].d.as_ptr(), gate_pl[e].dmin.as_ptr(), gate_pl[e].sc.as_ptr(), gate_pl[e].qs.as_ptr(),
                up_pl[e].d.as_ptr(), up_pl[e].dmin.as_ptr(), up_pl[e].sc.as_ptr(), up_pl[e].qs.as_ptr(),
                d_idx0.as_ptr(), d_in.as_ptr(), d_act.as_mut_ptr(),
                INTERMEDIATE as i32, HIDDEN as i32, 1);
            laiath_esimd_dequant_matvec_q4_k_soa_batched_perbatch(
                down_pl[e].d.as_ptr(), down_pl[e].dmin.as_ptr(), down_pl[e].sc.as_ptr(), down_pl[e].qs.as_ptr(),
                d_idx0.as_ptr(), d_act.as_ptr(), d_down_out.as_mut_ptr(),
                HIDDEN as i32, INTERMEDIATE as i32, 1);
            laiath_scaled_add(d_accum.as_mut_ptr(), d_down_out.as_ptr(), 0.125f32, HIDDEN as i32);
        }
    });

    let speedup = ms_micro / ms_gf;
    println!("\n===== GATHER-FREE PER-SLOT FUSED SPIKE (B390, M=1, n_used=8) =====");
    println!("  (A) baseline 40 micro-dispatch (AOS)       : {ms_micro:8.4} ms");
    println!("  (C) gather-free 24 dispatch (scattered SOA): {ms_gf:8.4} ms");
    println!("  speedup (A/C)                              : {speedup:8.2}x");
    println!("  KILL-GATE: wire ONLY if speedup > 1.0x (no gather → no BW penalty)");
    println!("=================================================================\n");
    assert!(ms_micro > 0.0 && ms_gf > 0.0 && ms_gf.is_finite());
}

#[laiath_test_macros::laiath_test(wl="ALL", suite="CI,Nightly", tier="T2", status="skip", needs_gpu="inference", model="model-agnostic", feature="M3-batching", exe="none", api="none")]
#[test]
fn soa_gather_sync_vs_async_d2d() {
    let gpu = GpuDevice::init().expect("GPU init (B390)");

    // Per-expert plane byte sizes for Qwen3.6 UD-Q4_K_M routed experts
    // (intermediate=512, hidden=2048 → blocks_per_expert = 512*(2048/256)=4096
    // for gate/up; down hidden=2048 rows × intermediate=512/256 → 4096 blk).
    // Q4_K planes: d=2B/blk, dmin=2B/blk, scales=12B/blk, qs=128B/blk.
    // 13 planes total: gate{d,dmin,sc,qs} up{d,dmin,sc,qs} down{d,dmin,sc,qs} + 1 unused(0).
    const D: usize = 8192;
    const DMIN: usize = 8192;
    const SC: usize = 49152;
    const QS: usize = 524288;
    let plane_sizes: [usize; 13] = [
        D, DMIN, SC, QS,   // gate
        D, DMIN, SC, QS,   // up
        D, DMIN, SC, QS,   // down (Q4_K)
        0,                 // unused (down_e)
    ];
    const N: usize = 8; // routed experts/token

    let per_expert: usize = plane_sizes.iter().sum();
    let total = per_expert * N;

    // Source "slots" (mimic 8 scattered cache slots) and the gather scratch.
    let d_src = gpu.alloc::<u8>(total).unwrap();
    d_src.copy_from_host(&vec![0x5au8; total]).unwrap();
    let d_dst = gpu.alloc::<u8>(total).unwrap();
    let src_base = d_src.as_ptr();
    let dst_base = d_dst.as_mut_ptr();

    // Plane-contiguous offsets in the scratch, exactly like soa_run.
    let mut plane_off = [0usize; 13];
    { let mut acc = 0; for i in 0..13 { plane_off[i] = acc; acc += plane_sizes[i] * N; } }

    let iters = 50;

    // (A) SYNCHRONOUS gather — the SHIPPED soa_run pattern: 104 d2d, each .wait()s.
    let ms_sync = timed_median(&gpu, iters, || {
        let mut src_cursor = 0usize;
        for e in 0..N {
            for p in 0..13 {
                let sz = plane_sizes[p];
                if sz == 0 { continue; }
                let src = unsafe { src_base.add(src_cursor) };
                let dst = unsafe { dst_base.add(plane_off[p] + e * sz) };
                let rc = unsafe { laiath_gpu_memcpy_d2d(dst, src, sz as i64) };
                assert_eq!(rc, 0, "sync d2d rc");
                src_cursor += sz;
            }
        }
    });

    // (B) ASYNC gather — the FIX: 104 async d2d on the in-order queue + ONE drain.
    let ms_async = timed_median(&gpu, iters, || {
        let mut src_cursor = 0usize;
        for e in 0..N {
            for p in 0..13 {
                let sz = plane_sizes[p];
                if sz == 0 { continue; }
                let src = unsafe { src_base.add(src_cursor) };
                let dst = unsafe { dst_base.add(plane_off[p] + e * sz) };
                let rc = unsafe { laiath_gpu_memcpy_d2d_async(dst, src, sz as i64) };
                assert_eq!(rc, 0, "async d2d rc");
                src_cursor += sz;
            }
        }
        gpu.sync(); // single drain — the next real kernel would imply this
    });

    // (C) BANDWIDTH FLOOR — one contiguous d2d of the same total bytes. If the
    //     gather is submit-bound, a single batched-gather kernel could approach
    //     this; if THIS is already ~ms, the gather is bandwidth-bound & hopeless.
    let ms_contig = timed_median(&gpu, iters, || {
        let rc = unsafe { laiath_gpu_memcpy_d2d_async(dst_base, src_base, total as i64) };
        assert_eq!(rc, 0, "contig d2d rc");
        gpu.sync();
    });

    let n_copies = N * plane_sizes.iter().filter(|&&s| s != 0).count();
    let speedup = ms_sync / ms_async;
    println!("\n===== SOA-GATHER D2D: SYNC vs ASYNC (B390, {n_copies} copies, {:.2} MB) =====",
        total as f64 / 1024.0 / 1024.0);
    println!("  sync  (per-copy .wait, shipped soa_run)  : {ms_sync:8.4} ms");
    println!("  async (all copies + ONE drain, the fix)  : {ms_async:8.4} ms");
    println!("  contig (ONE d2d, same bytes — BW floor)  : {ms_contig:8.4} ms");
    println!("  speedup (sync/async)                     : {speedup:8.2}x");
    println!("  submit-bound headroom (async/contig)     : {:8.2}x", ms_async / ms_contig);
    println!("  baseline micro-dispatch MoE compute      :   ~0.85 ms/layer (the bar to beat)");
    println!("=================================================================\n");
    assert!(ms_sync > 0.0 && ms_async > 0.0 && ms_async.is_finite());
}

// ===== Device memory-bandwidth probe (anchor the decode roofline to THIS box) =====
// Two trustworthy measurements, each forcing real completion (no coalescing):
//   (A) raw d2d: ONE large synchronous device->device copy (laiath_gpu_memcpy_d2d
//       .wait()s). Moves 2x bytes (read src + write dst). Big buffer => submit
//       overhead negligible => effective copy bandwidth.
//   (B) decode-realistic: a Q8_0 GEMV repeated with gpu.sync() EVERY iter (so the
//       driver cannot batch/skip — a no-sync 500-iter loop
//       coalesced and reported a bogus 542 GB/s). Reads weight+input each iter.
use laiath_kernels::gpu::{laiath_gpu_sync, raw_malloc_device, raw_free_tracked};
use laiath_kernels::dequant::laiath_dequant_matvec_q8_0;

#[laiath_test_macros::laiath_test(wl="ALL", suite="CI,Nightly", tier="T2", status="skip", needs_gpu="inference", model="model-agnostic", feature="M3-batching", exe="none", api="none")]
#[test]
fn device_bandwidth_probe() {
    let gpu = GpuDevice::init().expect("GPU init (B390)");

    // ---- (A) raw d2d bandwidth: 512 MB buffer, synchronous copy ----
    const BUF: usize = 512 * 1024 * 1024; // 512 MiB
    let src = raw_malloc_device(BUF);
    let dst = raw_malloc_device(BUF);
    assert!(!src.is_null() && !dst.is_null(), "alloc failed");
    // warmup
    unsafe { laiath_gpu_memcpy_d2d(dst, src, BUF as i64); laiath_gpu_sync(); }
    let iters = 20;
    let t0 = std::time::Instant::now();
    for _ in 0..iters {
        unsafe { laiath_gpu_memcpy_d2d(dst, src, BUF as i64); } // each .wait()s internally
    }
    unsafe { laiath_gpu_sync(); }
    let secs = t0.elapsed().as_secs_f64();
    // d2d moves 2x: read src + write dst.
    let gbps_d2d = (BUF as f64 * 2.0 * iters as f64) / secs / 1e9;
    raw_free_tracked(src, BUF);
    raw_free_tracked(dst, BUF);

    // ---- (B) decode-realistic Q8_0 GEMV, synced per iter ----
    // Large matrix so weight read dominates: 8192 x 8192 Q8_0.
    const NR: usize = 8192;
    const NC: usize = 8192;
    let wbytes = NR * (NC / 32) * 34; // Q8_0: 34 B / 32-elem block
    let d_w = gpu.alloc::<u8>(wbytes).unwrap();
    d_w.copy_from_host(&vec![0x10u8; wbytes]).unwrap();
    let d_in = gpu.alloc::<f32>(NC).unwrap();
    d_in.copy_from_host(&vec![0.01f32; NC]).unwrap();
    let d_out = gpu.alloc::<f32>(NR).unwrap();
    // warmup
    unsafe { laiath_dequant_matvec_q8_0(d_w.as_ptr(), d_in.as_ptr(), d_out.as_mut_ptr(), NR as i32, NC as i32); }
    gpu.sync();
    let giter = 100;
    let g0 = std::time::Instant::now();
    for _ in 0..giter {
        unsafe { laiath_dequant_matvec_q8_0(d_w.as_ptr(), d_in.as_ptr(), d_out.as_mut_ptr(), NR as i32, NC as i32); }
        gpu.sync(); // force completion — no coalescing
    }
    let gsecs = g0.elapsed().as_secs_f64();
    let bytes_iter = wbytes + NC * 4 + NR * 4;
    let gbps_gemv = (bytes_iter as f64 * giter as f64) / gsecs / 1e9;
    let gemv_us = gsecs / giter as f64 * 1e6;

    println!("\n===== DEVICE BANDWIDTH PROBE (B390, real completion) =====");
    println!("  (A) raw d2d 512MB x{iters} (2x rd+wr) : {gbps_d2d:7.1} GB/s");
    println!("  (B) Q8_0 GEMV 8192x8192 synced x{giter}: {gbps_gemv:7.1} GB/s  ({gemv_us:.0} us/iter)");
    println!("  -> use (B) as the DECODE-realistic effective BW for the roofline");
    println!("  AR roofline @ this BW: bytes/tok 2666 MB -> {:.1} tok/s (B-anchored)", gbps_gemv * 1000.0 / 2666.0);
    println!("===========================================================\n");
    assert!(gbps_d2d > 0.0 && gbps_gemv > 0.0);
}

#[cfg(test)]
mod __laiath_dump {
    laiath_test_meta::dump_meta_test!();
}
