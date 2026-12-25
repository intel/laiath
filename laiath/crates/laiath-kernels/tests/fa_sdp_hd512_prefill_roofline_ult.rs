// Copyright (C) 2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0

//! FA-SDP long-context prefill roofline microbench (gating gate for the FA-SDP
//! go/no-go — FA_SDP_PREFILL_VERDICT_2026-07-17.md).
//!
//! Drives the DEFAULT Gemma-4 FA prefill kernel
//! `laiath_esimd_sdp_hd512_bf16_causal_paged_lgrf` ("FLASH2") at the real FA
//! shape (headQ=16, headKv=2 [GQA group 8], head_dim=512, full causal) for ONE
//! representative prefill chunk (seq_q=1024) attending to a growing KV of
//! kv_len ∈ {2K, 8K, 16K, 22K}. Reports achieved TFLOP/s and GB/s vs the LNL
//! roofline anchors (30 TFLOP/s bf16-DPAS, ~60 GB/s HBM) so we can decide
//! whether the kernel has headroom or is near its roofline.
//!
//! Buffer-swept (NBUF pools > L2/L3), W20/I100 median, no server, no unitrace —
//! the honest-BW pattern from the Lever A ULT. Rotating whole KV pools per iter
//! defeats ACROSS-launch caching, so each measured launch is a cold-start chunk;
//! the kernel's OWN within-launch L2 reuse (across its 16 Q-tiles / 8 GQA-head
//! WGs) is exactly the real behavior we want to measure.
//!
//! DECISION RULE (from the verdict doc):
//!   efficiency = max(compute_LB_us, kv_once_LB_us) / measured_us
//!     ≥ ~70% → near roofline → hard NO-GO (no room on LNL).
//!     < 50%  → real slack → GO on the implicated lever (GQA head-sharing if the
//!              slack is vs the KV-once BW roofline = re-read not L2-captured;
//!              DPAS-efficiency if vs the compute roofline).
//!   kv_once_LB assumes PERFECT L2 capture (KV read once). measured ≫ kv_once_LB
//!   ⇒ the kernel re-reads KV that L2 did NOT capture ⇒ GQA-sharing headroom.
//!   measured ≈ kv_once_LB ⇒ L2 already near-perfect ⇒ no BW room.
//!
//! Run:
//!   cargo test --release -p laiath-kernels --features sycl \
//!     --test fa_sdp_hd512_prefill_roofline_ult -- --ignored --nocapture --test-threads=1

#![cfg(feature = "sycl")]

use laiath_kernels::attention::laiath_esimd_sdp_hd512_bf16_causal_paged_lgrf;
use laiath_kernels::gpu::GpuDevice;
use std::time::Instant;

const HEAD_Q: usize = 16;
const HEAD_KV: usize = 2;
const HD: usize = 512;
const SEQ_Q: usize = 1024; // one prefill chunk
const PAGE: usize = 256;

const WARMUP: usize = 20;
const ITERS: usize = 100;
const NBUF: usize = 4;

// Roofline anchors (LNL Arc 140V, SHARED_FACTS.md §Hardware).
const PEAK_TFLOPS: f64 = 30.0;
const PEAK_GBS: f64 = 60.0;

fn lcg(s: &mut u64) -> u64 {
    *s = s.wrapping_mul(2862933555777941757).wrapping_add(3037000493);
    *s
}
fn f32_to_bf16(x: f32) -> u16 { half::bf16::from_f32(x).to_bits() }
fn bf16_to_f32(b: u16) -> f32 { half::bf16::from_bits(b).to_f32() }

fn bench_us<F: FnMut(usize)>(gpu: &GpuDevice, mut launch: F) -> f64 {
    for w in 0..WARMUP { launch(w % NBUF); }
    gpu.sync();
    let mut s: Vec<f64> = Vec::with_capacity(ITERS);
    for it in 0..ITERS {
        let t0 = Instant::now();
        launch(it % NBUF);
        gpu.sync();
        s.push(t0.elapsed().as_secs_f64() * 1e6);
    }
    s.sort_by(|a, b| a.partial_cmp(b).unwrap());
    s[ITERS / 2]
}

#[laiath_test_macros::laiath_test(
    wl="ALL", suite="Nightly", tier="T2", status="active", needs_gpu="inference",
    model="model-agnostic", feature="M3-batching", exe="none", api="none",
    judgment="deterministic-assert",
)]
#[test]
#[ignore = "GPU perf microbench; run on demand via --ignored. Not test-suite gated."]
fn fa_sdp_hd512_prefill_roofline() {
    let gpu = GpuDevice::init().expect("GPU init");
    eprintln!("[fa_sdp_roofline] device: {}", gpu.device_name());

    let kv_list = [2048usize, 8192, 16384, 22528];
    let kv_max = *kv_list.iter().max().unwrap();

    // norm_alpha: [headQ, HD] all-ones f32 (plain SDP, scale folded into Q/K-norm).
    let alpha: Vec<f32> = vec![1.0f32; HEAD_Q * HD];
    let d_alpha = gpu.alloc::<f32>(alpha.len()).unwrap();
    d_alpha.copy_from_host(&alpha).unwrap();

    // Q: [seq_q, headQ, HD] bf16. Reused across kv_len (same chunk).
    let q_host: Vec<u16> = (0..SEQ_Q * HEAD_Q * HD)
        .map(|i| f32_to_bf16(((i as f32) * 0.0007).sin() * 0.5))
        .collect();
    let d_q = gpu.alloc::<u16>(q_host.len()).unwrap();
    d_q.copy_from_host(&q_host).unwrap();

    let d_out = gpu.alloc::<u16>(SEQ_Q * HEAD_Q * HD).unwrap();

    // Identity block table for the largest kv_len (reused; kernel only reads the
    // first ceil(kv_len/PAGE) entries).
    let n_blocks_max = kv_max.div_ceil(PAGE);
    let bt_host: Vec<i32> = (0..n_blocks_max as i32).collect();
    let d_bt = gpu.alloc::<i32>(bt_host.len()).unwrap();
    d_bt.copy_from_host(&bt_host).unwrap();

    // NBUF KV pools, each [total_pool_rows, headKv, HD] u16 for kv_max (> L2).
    let pool_rows_max = n_blocks_max * PAGE;
    let pool_elems = pool_rows_max * HEAD_KV * HD;
    let pool_mb = (pool_elems * 2) as f64 / 1e6;
    eprintln!(
        "[fa_sdp_roofline] headQ={HEAD_Q} headKv={HEAD_KV} HD={HD} seq_q={SEQ_Q} \
         page={PAGE} | {NBUF} pools × (K+V) {:.0}MB each ({:.0}MB total, > L2)",
        pool_mb * 2.0, pool_mb * 2.0 * NBUF as f64,
    );

    let mut k_pools: Vec<laiath_kernels::gpu::DeviceBuffer<u16>> = Vec::with_capacity(NBUF);
    let mut v_pools: Vec<laiath_kernels::gpu::DeviceBuffer<u16>> = Vec::with_capacity(NBUF);
    for bi in 0..NBUF {
        let mut s = 0xFA5D + (bi as u64) * 0x9E3779B1;
        let kh: Vec<u16> = (0..pool_elems)
            .map(|_| f32_to_bf16((lcg(&mut s) as u32 as f32 / u32::MAX as f32 - 0.5) * 0.6))
            .collect();
        let mut s2 = 0x5DAF + (bi as u64) * 0x85EBCA77;
        let vh: Vec<u16> = (0..pool_elems)
            .map(|_| f32_to_bf16((lcg(&mut s2) as u32 as f32 / u32::MAX as f32 - 0.5) * 0.6))
            .collect();
        let dk = gpu.alloc::<u16>(pool_elems).unwrap(); dk.copy_from_host(&kh).unwrap();
        let dv = gpu.alloc::<u16>(pool_elems).unwrap(); dv.copy_from_host(&vh).unwrap();
        k_pools.push(dk); v_pools.push(dv);
    }

    println!();
    println!("==== FA-SDP HD512 FLASH2 prefill roofline (Gemma4 FA layer, seq_q={SEQ_Q}) ====");
    println!("    roofline anchors: {PEAK_TFLOPS} TFLOP/s bf16-DPAS, {PEAK_GBS} GB/s HBM (LNL)");
    println!("    WARMUP={WARMUP} ITERS={ITERS} (median), buffer-swept NBUF={NBUF}");
    println!();
    println!("  {:>7}  {:>10}  {:>10} {:>8}  {:>11} {:>8}  {:>11} {:>9}  {:>7}",
        "kv_len", "meas us", "TFLOP/s", "cmp%", "KVonce GB/s", "hbm%",
        "issued GB/s", "L2-capt", "effic%");
    println!("  -------  ----------  ---------- --------  ----------- --------  ----------- ---------  -------");

    let mut min_effic = 1e9f64;

    for &kv_len in &kv_list {
        let n_blocks = kv_len.div_ceil(PAGE);
        let total_pool_blocks = n_blocks;

        // sanity + correctness-lite: rc==0 and finite non-degenerate output.
        let rc0 = unsafe {
            laiath_esimd_sdp_hd512_bf16_causal_paged_lgrf(
                d_q.as_ptr(), d_out.as_mut_ptr(), d_alpha.as_ptr(),
                SEQ_Q as i32, kv_len as i32, HEAD_Q as i32, HEAD_KV as i32, 1,
                k_pools[0].as_ptr(), v_pools[0].as_ptr(),
                d_bt.as_ptr(), PAGE as i32, n_blocks as i32,
                /*fa_layer_rank=*/ 0, total_pool_blocks as i32,
            )
        };
        gpu.sync();
        assert_eq!(rc0, 0, "FLASH2 rc != 0 at kv_len={kv_len}");
        let mut out = vec![0u16; SEQ_Q * HEAD_Q * HD];
        d_out.copy_to_host(&mut out[..]).unwrap();
        let n_finite = out.iter().filter(|&&b| bf16_to_f32(b).is_finite()).count();
        let n_nonzero = out.iter().filter(|&&b| bf16_to_f32(b) != 0.0).count();
        assert_eq!(n_finite, out.len(), "non-finite FA-SDP output at kv_len={kv_len}");
        assert!(n_nonzero > out.len() / 2, "degenerate (mostly-zero) output at kv_len={kv_len}");

        let mut rot = 0usize;
        let us = bench_us(&gpu, |bi| {
            rot += 1; let _ = rot;
            let _ = unsafe {
                laiath_esimd_sdp_hd512_bf16_causal_paged_lgrf(
                    d_q.as_ptr(), d_out.as_mut_ptr(), d_alpha.as_ptr(),
                    SEQ_Q as i32, kv_len as i32, HEAD_Q as i32, HEAD_KV as i32, 1,
                    k_pools[bi].as_ptr(), v_pools[bi].as_ptr(),
                    d_bt.as_ptr(), PAGE as i32, n_blocks as i32,
                    0, total_pool_blocks as i32,
                )
            };
        });

        // Causal pairs for a chunk at the END of [0,kv_len): queries at
        // [kv_len-seq_q .. kv_len), each attends to [0..its_pos].
        // P = seq_q*(kv_len-seq_q) + seq_q*(seq_q+1)/2.
        let p = (SEQ_Q * (kv_len - SEQ_Q)) as f64 + (SEQ_Q * (SEQ_Q + 1) / 2) as f64;
        // FLOPs = 4 * P * HD * headQ  (QK + PV, 2 FLOP/MAC).
        let flops = 4.0 * p * HD as f64 * HEAD_Q as f64;
        let tflops = flops / (us * 1e-6) / 1e12;
        let cmp_pct = tflops / PEAK_TFLOPS * 100.0;

        // KV-once bytes (perfect-L2 lower bound): each KV token's K+V read once
        // per kv-head. = kv_len * headKv * HD * 2(bf16) * 2(K+V). Plus Q+O.
        let kv_once = (kv_len * HEAD_KV * HD * 2 * 2) as f64;
        let qo = (SEQ_Q * HEAD_Q * HD * 2 * 2) as f64; // Q read + O write
        let min_bytes = kv_once + qo;
        let kvonce_gbs = min_bytes / (us * 1e-6) / 1e9;
        let hbm_pct = kvonce_gbs / PEAK_GBS * 100.0;

        // Naive fully-uncached issued KV (no reuse across the 16 Q-tiles):
        // per q-head, each of ceil(seq_q/64) tiles reads its causal KV (K+V).
        // Approx each tile ~kv_len positions at the chunk's end.
        let n_qtiles = SEQ_Q.div_ceil(64) as f64;
        let issued = HEAD_Q as f64 * n_qtiles * kv_len as f64 * (HD * 2 * 2) as f64;
        let issued_gbs = issued / (us * 1e-6) / 1e9;
        let l2_capture = issued_gbs / PEAK_GBS; // >1 ⇒ L2 serving beyond HBM peak

        // efficiency vs the binding lower-bound roofline.
        let compute_lb_us = flops / (PEAK_TFLOPS * 1e12) * 1e6;
        let kvonce_lb_us = min_bytes / (PEAK_GBS * 1e9) * 1e6;
        let roofline_lb_us = compute_lb_us.max(kvonce_lb_us);
        let effic = roofline_lb_us / us * 100.0;
        if effic < min_effic { min_effic = effic; }

        println!(
            "  {kv_len:>7}  {us:>10.1}  {tflops:>10.2} {cmp_pct:>7.1}%  {kvonce_gbs:>11.1} {hbm_pct:>7.1}%  \
             {issued_gbs:>11.0} {l2_capture:>8.1}x  {effic:>6.1}%"
        );
    }

    println!();
    println!("[fa_sdp_roofline] worst-case efficiency vs binding roofline = {min_effic:.1}%");
    println!("    DECISION: >=70% ⇒ NO-GO (near roofline); <50% ⇒ GO (slack: GQA-sharing if");
    println!("    KV-once BW is the binding roofline & measured >> it, else DPAS-efficiency).");
    println!("    'L2-capt' = issued-KV GB/s / HBM peak: >1x ⇒ within-launch L2 reuse beyond HBM.");
}

#[cfg(test)]
mod __laiath_dump {
    laiath_test_meta::dump_meta_test!();
}
