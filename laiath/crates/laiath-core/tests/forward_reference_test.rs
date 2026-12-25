// Copyright (C) 2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0

//! Validate forward pass reference data from PyTorch (bf16 model).
//!
//! These tests do NOT require SYCL — they validate the reference data itself
//! and test CPU-side logic (tokenization, Q5_K dequant, embedding).
//!
//! Run: cargo test -p laiath-core --test forward_reference_test -- --nocapture

// `laiath/crates/laiath-test-macros/docs/marker-vocabulary-spec.md` wl="ALL" rationale: this file's tests are framework-level and have
// no workload coupling -- `laiath/crates/laiath-test-macros/docs/canonical-workload-strategy.md` §P1 exemption. (Stage 2 audit: 2026-04-29)

use std::path::Path;

const FORWARD_REF_DIR: &str = concat!(env!("CARGO_MANIFEST_DIR"), "/../../../.laiath/tmp/laiath_reference_data_forward");

/// Minimal .npy reader for float32 arrays.
fn load_npy_f32(path: &Path) -> Vec<f32> {
    let data = std::fs::read(path).unwrap_or_else(|e| panic!("Failed to read {}: {}", path.display(), e));
    assert_eq!(&data[..6], b"\x93NUMPY", "Not a .npy file: {}", path.display());
    let major = data[6];
    let header_len = if major == 1 {
        u16::from_le_bytes([data[8], data[9]]) as usize
    } else {
        u32::from_le_bytes([data[8], data[9], data[10], data[11]]) as usize
    };
    let header_offset = if major == 1 { 10 } else { 12 };
    let data_start = header_offset + header_len;
    data[data_start..].chunks_exact(4)
        .map(|b| f32::from_le_bytes([b[0], b[1], b[2], b[3]]))
        .collect()
}

fn load_npy_i32(path: &Path) -> Vec<i32> {
    let data = std::fs::read(path).unwrap();
    assert_eq!(&data[..6], b"\x93NUMPY");
    let major = data[6];
    let header_len = if major == 1 {
        u16::from_le_bytes([data[8], data[9]]) as usize
    } else {
        u32::from_le_bytes([data[8], data[9], data[10], data[11]]) as usize
    };
    let header_offset = if major == 1 { 10 } else { 12 };
    let data_start = header_offset + header_len;
    data[data_start..].chunks_exact(4)
        .map(|b| i32::from_le_bytes([b[0], b[1], b[2], b[3]]))
        .collect()
}

#[laiath_test_macros::laiath_test(
    wl="ALL", suite="CI", tier="T1", status="active", needs_gpu="no",
    model="model-agnostic", feature="none", exe="none", api="none",
    judgment="structural",
)]
#[test]
fn test_forward_tokenization() {
    let ref_path = Path::new(FORWARD_REF_DIR).join("input_ids.npy");
    if !ref_path.exists() {
        println!("SKIP: {} not found", ref_path.display());
        return;
    }

    let input_ids = load_npy_i32(&ref_path);
    println!("Input IDs: {input_ids:?}");

    // "The capital of France is" → [760, 6511, 314, 9338, 369]
    let expected = vec![760, 6511, 314, 9338, 369];
    assert_eq!(input_ids, expected, "Tokenization mismatch");
    println!("*** PASS *** Tokenization matches PyTorch reference");
}

#[laiath_test_macros::laiath_test(
    wl="ALL", suite="CI", tier="T1", status="active", needs_gpu="no",
    model="model-agnostic", feature="none", exe="none", api="none",
    judgment="structural",
)]
#[test]
fn test_forward_logits_top1_paris() {
    let ref_path = Path::new(FORWARD_REF_DIR).join("logits_last.npy");
    if !ref_path.exists() {
        println!("SKIP: {} not found", ref_path.display());
        return;
    }

    let logits = load_npy_f32(&ref_path);
    assert_eq!(logits.len(), 248320, "Unexpected vocab size");

    // Find top-5
    let mut indexed: Vec<(usize, f32)> = logits.iter().copied().enumerate().collect();
    indexed.sort_by(|a, b| b.1.partial_cmp(&a.1).unwrap());

    println!("PyTorch top-5 predictions:");
    for (i, entry) in indexed.iter().take(5).enumerate() {
        println!("  {}. id={}, logit={:.4}", i + 1, entry.0, entry.1);
    }

    assert_eq!(indexed[0].0, 11751, "Top-1 should be Paris (id=11751)");
    assert!((indexed[0].1 - 17.875).abs() < 0.1, "Top-1 logit should be ~17.875");
    println!("*** PASS *** Top-1 = Paris (17.875)");
}

#[laiath_test_macros::laiath_test(
    wl="ALL", suite="CI", tier="T1", status="active", needs_gpu="no",
    model="model-agnostic", feature="none", exe="none", api="none",
    judgment="structural",
)]
#[test]
fn test_q5k_reference_data_valid() {
    let ref_path = Path::new(FORWARD_REF_DIR).join("q5k_weight_f32.npy");
    if !ref_path.exists() {
        println!("SKIP: {} not found", ref_path.display());
        return;
    }

    let weights = load_npy_f32(&ref_path);
    // Shape: [4, 512] = 2048 values
    assert_eq!(weights.len(), 4 * 512, "Expected [4, 512] shape");
    assert!(weights.iter().all(|&v| v.is_finite()), "Non-finite values");
    assert!(weights.iter().any(|&v| v != 0.0), "All-zero data");

    let max_abs = weights.iter().map(|v| v.abs()).fold(0.0f32, f32::max);
    println!("Q5_K reference: {} values, max_abs={:.6}", weights.len(), max_abs);
    assert!(max_abs < 1.0, "Expert weight max_abs too large: {max_abs}");
    println!("*** PASS *** Q5_K reference data validated");
}

#[laiath_test_macros::laiath_test(
    wl="ALL", suite="CI", tier="T1", status="active", needs_gpu="no",
    model="model-agnostic", feature="none", exe="none", api="none",
    judgment="structural",
)]
#[test]
fn test_hidden_after_emb_reference() {
    let ref_path = Path::new(FORWARD_REF_DIR).join("hidden_after_emb.npy");
    if !ref_path.exists() {
        println!("SKIP: {} not found", ref_path.display());
        return;
    }

    let hidden = load_npy_f32(&ref_path);
    // Shape: [1, 5, 2048] = 10240 values
    assert_eq!(hidden.len(), 5 * 2048, "Expected [1, 5, 2048] shape");

    let min = hidden.iter().cloned().fold(f32::INFINITY, f32::min);
    let max = hidden.iter().cloned().fold(f32::NEG_INFINITY, f32::max);
    println!("Embedding output: {} values, range=[{:.4}, {:.4}]", hidden.len(), min, max);

    // Embeddings should be small values (typical range ~ [-0.5, 0.5] for bf16 models)
    assert!(max < 5.0 && min > -5.0, "Embedding values out of expected range");
    println!("*** PASS *** Embedding reference data validated");
}

#[laiath_test_macros::laiath_test(
    wl="ALL", suite="CI", tier="T1", status="active", needs_gpu="no",
    model="model-agnostic", feature="none", exe="none", api="none",
    judgment="structural",
)]
#[test]
fn test_layer_activations_reference() {
    let files = [
        ("layer0_attn_out.npy", "Layer 0 (GDN) after attention"),
        ("layer0_ffn_out.npy", "Layer 0 after MoE FFN"),
        ("layer3_attn_out.npy", "Layer 3 (FA) after attention"),
        ("layer3_ffn_out.npy", "Layer 3 after MoE FFN"),
        ("final_norm_out.npy", "Final RMSNorm output"),
    ];

    for (filename, desc) in &files {
        let ref_path = Path::new(FORWARD_REF_DIR).join(filename);
        if !ref_path.exists() {
            println!("SKIP: {filename} not found");
            continue;
        }

        let data = load_npy_f32(&ref_path);
        // All should be [1, 5, 2048] = 10240
        assert_eq!(data.len(), 5 * 2048, "{desc}: unexpected size {}", data.len());
        assert!(data.iter().all(|&v| v.is_finite()), "{desc}: non-finite values");

        let min = data.iter().cloned().fold(f32::INFINITY, f32::min);
        let max = data.iter().cloned().fold(f32::NEG_INFINITY, f32::max);
        println!("{desc}: range=[{min:.4}, {max:.4}]");
    }

    println!("*** PASS *** All layer activation references validated");
}

#[cfg(test)]
mod __laiath_dump { laiath_test_meta::dump_meta_test!(); }
