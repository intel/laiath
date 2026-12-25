// Copyright (C) 2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0

//! Real-hardware `zet` memory-bandwidth profiler test.
//!
//! This is the GATE for the whole zet feature: does a standalone
//! `zetMetricStreamer` actually decode NON-ZERO GPU memory bandwidth
//! while the engine's SYCL queue is busy? (`zesMemoryGetBandwidth` is
//! unsupported on LNL — see `sysman/memory_state.rs` — so this is the
//! only path that can.)
//!
//! `#[ignore]` by default:
//!   1. CI agents without a real Intel GPU fail `zeInit`.
//!   2. Bandwidth only registers under GPU load. The test drives its own
//!      load with a compute loop on the kernels DLL's SYCL queue (GQA
//!      attention) while the streamer samples.
//!
//! Run manually:
//!     cargo test -p laiath-kernels --features sycl --test zet_bw_real_hw \
//!         -- --ignored --nocapture
//!
//! Pass criterion: the profiler returns ≥1 OA report and a non-zero
//! read OR write GB/s during the load window. A zero result means the
//! standalone OA context did NOT observe the engine's traffic and the
//! whole approach is not viable on this box/driver.

#![cfg(all(target_os = "windows", feature = "sycl"))]

use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::Arc;
use std::time::Duration;

use laiath_kernels::gpu::GpuDevice;
use laiath_kernels::{attention, zet};

/// Spin GQA attention on the global SYCL queue to generate sustained
/// device memory traffic. Runs until `stop` is set. Mirrors the
/// device-buffer setup in `gpu_attention_test.rs` (kernel takes USM
/// device pointers, not host slices).
fn gpu_load_loop(stop: Arc<AtomicBool>) {
    let gpu = match GpuDevice::init() {
        Ok(g) => g,
        Err(_) => return, // no GPU — the main test will fail at profile time
    };

    // Modest shapes — enough to move bytes, cheap enough to loop fast.
    let seq_q = 64usize;
    let seq_k = 512usize;
    let n_q = 16usize;
    let n_kv = 4usize;
    let head_dim = 128usize;
    let scale = 1.0 / (head_dim as f32).sqrt();

    let q_size = seq_q * n_q * head_dim;
    let kv_size = seq_k * n_kv * head_dim;

    let q: Vec<f32> = (0..q_size).map(|i| ((i as f32) * 0.01).sin()).collect();
    let k: Vec<f32> = (0..kv_size).map(|i| ((i as f32) * 0.013).cos()).collect();
    let v: Vec<f32> = (0..kv_size).map(|i| ((i as f32) * 0.007).sin()).collect();

    let d_q = gpu.alloc::<f32>(q_size).expect("alloc q");
    let d_k = gpu.alloc::<f32>(kv_size).expect("alloc k");
    let d_v = gpu.alloc::<f32>(kv_size).expect("alloc v");
    let d_dst = gpu.alloc::<f32>(q_size).expect("alloc dst");
    d_q.copy_from_host(&q).expect("h2d q");
    d_k.copy_from_host(&k).expect("h2d k");
    d_v.copy_from_host(&v).expect("h2d v");

    while !stop.load(Ordering::Relaxed) {
        for _ in 0..8 {
            let _ = unsafe {
                attention::laiath_gqa_attention(
                    d_q.as_ptr(),
                    d_k.as_ptr(),
                    d_v.as_ptr(),
                    d_dst.as_mut_ptr(),
                    seq_q as i32,
                    seq_k as i32,
                    n_q as i32,
                    n_kv as i32,
                    head_dim as i32,
                    scale,
                    0,
                )
            };
        }
        // Drain the queue every iteration so `stop` is observed promptly
        // and the backlog stays bounded (an un-waited in-order queue would
        // accumulate thousands of submits and take minutes to drain at
        // thread join). The wait itself keeps the GPU continuously busy,
        // which is exactly the memory traffic the streamer must observe.
        let _ = unsafe { laiath_kernels::gpu::laiath_gpu_sync() };
    }
}

#[test]
#[ignore = "real-hw zet/MDAPI — run manually with --ignored --nocapture"]
fn zet_memory_bandwidth_is_nonzero_under_load() {
    // Kick off GPU load in the background.
    let stop = Arc::new(AtomicBool::new(false));
    let load = {
        let stop = Arc::clone(&stop);
        std::thread::spawn(move || gpu_load_loop(stop))
    };
    // Let the load ramp before sampling.
    std::thread::sleep(Duration::from_millis(300));

    let profile = match zet::profile_memory_bandwidth(Duration::from_millis(400)) {
        Ok(p) => p,
        Err(e) => {
            stop.store(true, Ordering::Relaxed);
            let _ = load.join();
            panic!("profile_memory_bandwidth failed (no GPU? tools layer absent?): {e}");
        }
    };

    stop.store(true, Ordering::Relaxed);
    let _ = load.join();

    eprintln!(
        "[zet_bw] group='{}' reports={} read={:.3} GB/s write={:.3} GB/s read_bytes={:?} write_bytes={:?}",
        profile.group_name(),
        profile.reports,
        profile.read_gbps,
        profile.write_gbps,
        profile.read_bytes,
        profile.write_bytes,
    );

    assert!(
        profile.reports > 0,
        "zet streamer produced ZERO reports over the 400ms window — \
         OA streamer not sampling on this box/driver."
    );
    assert!(
        profile.read_gbps > 0.0 || profile.write_gbps > 0.0,
        "zet reported 0 GB/s read AND write under sustained GPU load — \
         the standalone OA context did not observe the engine's memory \
         traffic; the zet approach is not viable here."
    );
}

#[cfg(test)]
mod __laiath_dump {
    laiath_test_meta::dump_meta_test!();
}
