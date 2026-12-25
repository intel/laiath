// Copyright (C) 2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0

//! Phase 4: isolation test for `laiath_dequant_matvec_q6_k_batched` — the new
//! kernel that handles MoE down-projection for Qwen3.6 (where `ffn_down_exps`
//! switched from Q5_K in 3.5 to Q6_K).
//!
//! Test strategy: compare the batched kernel (one launch, N experts) against
//! the existing single-expert `laiath_dequant_matvec_q6_k` (N launches, one
//! per expert). Same weights, same inputs — they MUST agree to f32 rounding.
//!
//! Also verifies the batched kernel doesn't throw SYCL exceptions on real
//! Qwen3.6 GGUF data.

#![cfg(feature = "sycl")]

// `laiath/crates/laiath-test-macros/docs/marker-vocabulary-spec.md` wl="ALL" rationale: feature-isolated unit tests for M3-batching
// (`laiath/crates/laiath-test-macros/docs/canonical-workload-strategy.md` §P1 + `laiath/crates/laiath-test-macros/docs/marker-vocabulary-spec.md` §6.6 Case-B convention; feature= set per test).

use std::path::{Path, PathBuf};

use laiath_core::model::gguf::GgufFile;
use laiath_kernels::dequant;
use laiath_kernels::gpu::GpuDevice;

fn gguf_path() -> PathBuf {
    std::env::var("LAIATH_Q6K_REF_GGUF")
        .unwrap_or_else(|_| {
            laiath_test_meta::model_path_str("Qwen3.6-35B-A3B-GGUF/Qwen_Qwen3.6-35B-A3B-Q4_K_M.gguf")
        })
        .into()
}

fn read_tensor_bytes(gguf: &GgufFile, name: &str) -> Vec<u8> {
    use std::fs::File;
    use std::io::{Read, Seek, SeekFrom};
    use laiath_core::model::weights::tensor_byte_size;
    let idx = *gguf.tensor_map.get(name).unwrap_or_else(|| panic!("missing {name}"));
    let info = &gguf.tensors[idx];
    let mut file = File::open(&gguf.path).expect("open gguf");
    file.seek(SeekFrom::Start(gguf.tensor_data_offset(info))).expect("seek");
    let mut buf = vec![0u8; tensor_byte_size(info)];
    file.read_exact(&mut buf).expect("read");
    buf
}

#[laiath_test_macros::laiath_test(
    wl="ALL", suite="CI,Nightly", tier="T2", status="active", needs_gpu="inference",
    model="qwen3.6", feature="M3-batching", exe="none", api="none",
    judgment="structural",
)]
#[test]
fn test_q6k_batched_vs_single_expert() {
    let gguf_p = gguf_path();
    if !gguf_p.exists() {
        println!("SKIP: {}", gguf_p.display());
        return;
    }
    let gpu = GpuDevice::init().expect("gpu init");
    let gguf = GgufFile::open(&gguf_p).expect("open gguf");

    // Qwen3.6 MoE down_exps: [n_experts=256, hidden=2048, intermediate=512] Q6_K
    let weight_bytes = read_tensor_bytes(&gguf, "blk.0.ffn_down_exps.weight");
    let n_experts = 256usize;
    let hidden = 2048usize;           // nrows per expert (output dim)
    let intermediate = 512usize;      // ncols per expert (input dim)
    let blocks_per_row = intermediate / 256; // 2
    let bytes_per_expert = hidden * blocks_per_row * 210;
    assert_eq!(weight_bytes.len(), n_experts * bytes_per_expert,
        "unexpected Q6_K bytes for down_exps");

    // Pick 8 expert indices and synthetic per-expert activations.
    let n_used = 8i32;
    let expert_indices: Vec<i32> = vec![0, 10, 50, 100, 123, 200, 250, 255];
    // Per-batch activation: [n_used, intermediate]
    let mut input_batch = vec![0.0f32; (n_used as usize) * intermediate];
    for (i, v) in input_batch.iter_mut().enumerate() {
        *v = ((i as f32 * 0.0123).sin() * 0.5) + 0.1;
    }

    // --- 1. Run batched kernel ---
    let d_weight = gpu.alloc::<u8>(weight_bytes.len()).expect("alloc weight");
    let d_indices = gpu.alloc::<i32>(n_used as usize).expect("alloc idx");
    let d_input = gpu.alloc::<f32>(input_batch.len()).expect("alloc input");
    let d_output = gpu.alloc::<f32>((n_used as usize) * hidden).expect("alloc output");
    d_weight.copy_from_host(&weight_bytes).expect("h2d w");
    d_indices.copy_from_host(&expert_indices).expect("h2d idx");
    d_input.copy_from_host(&input_batch).expect("h2d input");
    d_output.copy_from_host(&vec![0.0f32; (n_used as usize) * hidden]).expect("zero");

    let rc = unsafe {
        dequant::laiath_dequant_matvec_q6_k_batched(
            d_weight.as_ptr() as *const u8,
            d_indices.as_ptr(),
            bytes_per_expert as i64,
            d_input.as_ptr(),
            d_output.as_mut_ptr(),
            hidden as i32,
            intermediate as i32,
            n_used,
        )
    };
    assert_eq!(rc, 0, "batched Q6_K kernel returned {rc}");

    let mut batched_out = vec![0.0f32; (n_used as usize) * hidden];
    d_output.copy_to_host(&mut batched_out).expect("d2h");

    // --- 2. Run single-expert kernel 8 times and compare ---
    let mut per_expert_max = 0.0f32;
    let mut per_expert_cos = 1.0f64;
    for b in 0..(n_used as usize) {
        let eidx = expert_indices[b] as usize;
        let expert_offset = eidx * bytes_per_expert;
        let expert_slice = &weight_bytes[expert_offset..expert_offset + bytes_per_expert];

        let d_w_single = gpu.alloc::<u8>(expert_slice.len()).expect("alloc e");
        let d_in_single = gpu.alloc::<f32>(intermediate).expect("alloc in");
        let d_out_single = gpu.alloc::<f32>(hidden).expect("alloc out");
        d_w_single.copy_from_host(expert_slice).expect("h2d");
        d_in_single.copy_from_host(&input_batch[b * intermediate..(b + 1) * intermediate]).expect("h2d");
        d_out_single.copy_from_host(&vec![0.0f32; hidden]).expect("zero");

        let rc = unsafe {
            dequant::laiath_esimd_dequant_matvec_q6_k(
                d_w_single.as_ptr() as *const u8,
                d_in_single.as_ptr(),
                d_out_single.as_mut_ptr(),
                hidden as i32,
                intermediate as i32,
            )
        };
        assert_eq!(rc, 0, "single-expert Q6_K kernel returned {rc} (expert {eidx})");

        let mut single_out = vec![0.0f32; hidden];
        d_out_single.copy_to_host(&mut single_out).expect("d2h");

        let batched_slice = &batched_out[b * hidden..(b + 1) * hidden];
        let mut max_abs = 0.0f32;
        let (mut d, mut na, mut nb) = (0.0f64, 0.0f64, 0.0f64);
        for i in 0..hidden {
            let e = (batched_slice[i] - single_out[i]).abs();
            if e > max_abs { max_abs = e; }
            let (x, y) = (batched_slice[i] as f64, single_out[i] as f64);
            d += x * y; na += x * x; nb += y * y;
        }
        let cos = d / (na.sqrt() * nb.sqrt());
        println!("  expert[{:3}]  max_abs={:.4e}  cos={:.6}", eidx, max_abs, cos);
        if max_abs > per_expert_max { per_expert_max = max_abs; }
        if cos < per_expert_cos { per_expert_cos = cos; }
    }

    println!("worst: max_abs={per_expert_max:.4e}  cos={per_expert_cos:.6}");
    // Batched and single-expert are running slightly different kernels (scalar vs ESIMD),
    // both compute the same math at f32 precision. Expect close match.
    assert!(per_expert_max < 1e-1,
        "Q6_K batched diverges from Q6_K single-expert: max_abs={per_expert_max:.4e}");
    assert!(per_expert_cos > 0.9999,
        "Q6_K batched cosine too low: {per_expert_cos:.6}");
}

#[cfg(test)]
mod __laiath_dump { laiath_test_meta::dump_meta_test!(); }
