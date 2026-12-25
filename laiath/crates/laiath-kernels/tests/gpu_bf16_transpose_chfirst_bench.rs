// Copyright (C) 2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0

//! Correctness + perf microbench for `laiath_esimd_transpose_seq_chfirst_bf16`.
//!
//! This is the dominant TTFT cost in the bf16 GDN prefill conv-chain (measured
//! ~28.97 ms/chunk vs 6.69 ms/chunk for the f32 equivalent at seq=4096). The
//! transpose is a PURE data move: src[seq, qkv_dim] (bf16) -> dst[qkv_dim, seq]
//! (bf16), raw 16-bit pattern moved verbatim. We verify bit-exact transpose and
//! time it at the production Qwen3.6 GDN shape (qkv_dim = 8192) for seq in
//! {1024, 4096}.
//!
//! Run:
//!   . <path-to>/oneapi_env.sh   (or export the oneAPI PATH)
//!   cargo test --release -p laiath-kernels --features sycl \
//!     --test gpu_bf16_transpose_chfirst_bench -- --nocapture --test-threads=1

#![cfg(feature = "sycl")]

use laiath_kernels::gpu::GpuDevice;
use std::time::Instant;

// Qwen3.6 GDN: qkv_dim = 2*n_qk_heads*s_k + n_v_heads*s_v
//             = 2*16*128 + 32*128 = 4096 + 4096 = 8192
const QKV_DIM: usize = 8192;

fn cpu_transpose(src: &[u16], seq: usize, qkv_dim: usize) -> Vec<u16> {
    // src[seq, qkv_dim] -> dst[qkv_dim, seq]
    let mut dst = vec![0u16; seq * qkv_dim];
    for t in 0..seq {
        for c in 0..qkv_dim {
            dst[c * seq + t] = src[t * qkv_dim + c];
        }
    }
    dst
}

fn run_shape(gpu: &GpuDevice, seq: usize) {
    let n = seq * QKV_DIM;
    // Deterministic pseudo-random bf16 bit patterns (any 16-bit value is a
    // valid bf16; the kernel never interprets them, just moves them).
    let src: Vec<u16> = (0..n)
        .map(|i| {
            let x = (i as u64).wrapping_mul(2654435761) ^ (i as u64 >> 13);
            (x & 0xFFFF) as u16
        })
        .collect();

    let d_src = gpu.alloc::<u16>(n).unwrap();
    d_src.copy_from_host(&src).unwrap();
    let d_dst = gpu.alloc::<u16>(n).unwrap();

    // ---- correctness ----
    let rc = unsafe {
        laiath_kernels::elementwise::laiath_esimd_transpose_seq_chfirst_bf16(
            d_src.as_ptr(),
            d_dst.as_mut_ptr(),
            seq as i32,
            QKV_DIM as i32,
        )
    };
    assert_eq!(rc, 0, "kernel returned error");
    gpu.sync();

    let mut got = vec![0u16; n];
    d_dst.copy_to_host(&mut got).unwrap();
    let want = cpu_transpose(&src, seq, QKV_DIM);

    let mut diffs = 0usize;
    let mut first_bad = None;
    for i in 0..n {
        if got[i] != want[i] {
            diffs += 1;
            if first_bad.is_none() {
                first_bad = Some((i, got[i], want[i]));
            }
        }
    }
    if diffs != 0 {
        let (i, g, w) = first_bad.unwrap();
        panic!(
            "transpose MISMATCH seq={seq}: {diffs}/{n} differ; first @ idx {i} got=0x{g:04x} want=0x{w:04x}"
        );
    }
    println!("[seq={seq}] transpose bit-exact OK ({n} elems)");

    // ---- perf ----
    let warmup = 5;
    let iters = 50;
    for _ in 0..warmup {
        unsafe {
            laiath_kernels::elementwise::laiath_esimd_transpose_seq_chfirst_bf16(
                d_src.as_ptr(), d_dst.as_mut_ptr(), seq as i32, QKV_DIM as i32,
            );
        }
    }
    gpu.sync();

    let mut us: Vec<f64> = Vec::with_capacity(iters);
    for _ in 0..iters {
        let t0 = Instant::now();
        unsafe {
            laiath_kernels::elementwise::laiath_esimd_transpose_seq_chfirst_bf16(
                d_src.as_ptr(), d_dst.as_mut_ptr(), seq as i32, QKV_DIM as i32,
            );
        }
        gpu.sync();
        us.push(t0.elapsed().as_secs_f64() * 1e6);
    }
    us.sort_by(|a, b| a.partial_cmp(b).unwrap());
    let median = us[iters / 2];
    let bytes = (n * 2 * 2) as f64; // read + write, 2 bytes each
    let bw = bytes / 1e9 / (median / 1e6);
    println!(
        "[seq={seq}] bf16 transpose: median {:.3} ms  ({:.1} GB/s, {} MB moved)",
        median / 1000.0,
        bw,
        (bytes / (1024.0 * 1024.0)) as u32
    );
}

#[laiath_test_macros::laiath_test(
    wl="ALL", suite="Nightly", tier="T2", status="active", needs_gpu="inference",
    model="model-agnostic", feature="M3-batching", exe="none", api="none",
    judgment="deterministic-assert",
)]
#[test]
fn bf16_transpose_chfirst_correctness_and_perf() {
    let gpu = GpuDevice::init().unwrap();
    run_shape(&gpu, 1024);
    run_shape(&gpu, 4096);
}

#[cfg(test)]
mod __laiath_dump {
    laiath_test_meta::dump_meta_test!();
}
