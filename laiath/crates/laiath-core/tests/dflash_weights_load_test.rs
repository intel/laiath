// Copyright (C) 2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0

//! Integration test: load the DFlash-b16 draft via `DFlashWeights::
//! load_from_safetensors`, assert the high-level struct is populated
//! correctly (shapes, dtypes, target_layer_ids, mask_token_id).
//!
//! Run:
//!   cargo test -p laiath-core --features sycl \
//!     --test dflash_weights_load_test -- --nocapture --test-threads=1
//!
//! Skips cleanly if the draft model isn't present. Override the default
//! path via `QWEN3_8B_DFLASH_PATH`.

#![cfg(feature = "sycl")]

// `laiath/crates/laiath-test-macros/docs/marker-vocabulary-spec.md` wl="ALL" rationale: feature-isolated unit tests for M5-spec-decode
// (`laiath/crates/laiath-test-macros/docs/canonical-workload-strategy.md` §P1 + `laiath/crates/laiath-test-macros/docs/marker-vocabulary-spec.md` §6.6 Case-B convention; feature= set per test).

use std::path::PathBuf;
use std::time::Instant;

use laiath_core::model::weights_dflash::{build_target_layer_ids, DFlashWeights};
use laiath_kernels::gpu::GpuDevice;

const TARGET_VOCAB_SIZE: usize = 151936; // Qwen3-8B

fn default_draft_path() -> PathBuf {
    std::env::var("QWEN3_8B_DFLASH_PATH")
        .map(PathBuf::from)
        .unwrap_or_else(|_| {
            laiath_test_meta::model_path("Qwen3-8B-DFlash-b16")
        })
}

#[laiath_test_macros::laiath_test(
    wl="ALL", suite="CI,Nightly", tier="T2", status="active", needs_gpu="inference",
    model="qwen3-8b-dflash", feature="M5-spec-decode", exe="none", api="none",
    judgment="deterministic-assert",
)]
#[test]
fn load_dflash_b16_draft() {
    let draft_dir = default_draft_path();
    let config_path = draft_dir.join("config.json");
    if !config_path.exists() {
        eprintln!(
            "[skip] {config_path:?} not found — set QWEN3_8B_DFLASH_PATH \
             or drop the model in place"
        );
        return;
    }

    let gpu = GpuDevice::init().expect("init GPU");
    eprintln!("[dflash-test] device: {}", gpu.device_name());

    let t0 = Instant::now();
    let w = DFlashWeights::load_from_safetensors(&draft_dir, TARGET_VOCAB_SIZE, &gpu)
        .expect("load DFlash draft");
    let load_s = t0.elapsed().as_secs_f64();

    // ---- Top-level fields ----
    assert_eq!(w.config.n_hidden_layers, 5);
    assert_eq!(w.config.num_target_layers, 36);
    assert_eq!(w.config.block_size, 16);
    assert_eq!(w.config.hidden_size, 4096);
    assert_eq!(w.config.n_heads, 32);
    assert_eq!(w.config.n_kv_heads, 8);
    assert_eq!(w.config.head_dim, 128);
    assert_eq!(w.config.intermediate_size, 12288);
    assert!((w.config.rms_eps - 1e-6).abs() < 1e-9);
    assert!((w.config.rope_theta - 1_000_000.0).abs() < 1.0);

    assert_eq!(w.block_size, 16);
    assert_eq!(w.mask_token_id, TARGET_VOCAB_SIZE as u32);
    assert_eq!(w.mask_token_id, 151936, "mask_token_id must equal target_vocab_size");
    assert_eq!(w.target_layer_ids, vec![1, 9, 17, 25, 33]);
    assert_eq!(w.hidden_size, 4096);
    assert_eq!(w.head_dim, 128);
    assert_eq!(w.n_heads, 32);
    assert_eq!(w.n_kv_heads, 8);
    assert_eq!(w.intermediate_size, 12288);

    // ---- Global tensors ----
    // fc: [hidden, n_extract * hidden] = [4096, 5 * 4096] = 83_886_080 u16 elems
    let expected_fc = 4096 * 5 * 4096;
    assert_eq!(w.fc.elem_count(), expected_fc, "fc element count");
    assert_eq!(w.hidden_norm.len(), 4096, "hidden_norm element count");
    assert_eq!(w.norm.len(), 4096, "norm element count");

    // End-to-end readback of the final norm — confirms the GPU upload
    // actually landed real BF16-converted-to-F32 data (not all zeros and
    // not NaN/inf).
    let mut host_norm = vec![0f32; 4096];
    w.norm.copy_to_host(&mut host_norm).expect("d2h norm.weight");
    let n_nonzero = host_norm.iter().filter(|&&x| x != 0.0).count();
    assert!(n_nonzero > 4000,
        "norm.weight readback has {n_nonzero}/4096 nonzero entries (expected ~4096)");
    let any_nonfinite = host_norm.iter().any(|&x| !x.is_finite());
    assert!(!any_nonfinite, "norm.weight contains NaN or inf");

    // ---- Per-layer shape audit ----
    assert_eq!(w.layers.len(), 5);
    let hidden = w.hidden_size;
    let n_heads = w.n_heads;
    let n_kv = w.n_kv_heads;
    let hd = w.head_dim;
    let inter = w.intermediate_size;
    for (i, layer) in w.layers.iter().enumerate() {
        assert_eq!(layer.input_norm.len(),     hidden, "layer {i} input_norm");
        assert_eq!(layer.post_attn_norm.len(), hidden, "layer {i} post_attn_norm");
        assert_eq!(layer.q_norm.len(), hd, "layer {i} q_norm");
        assert_eq!(layer.k_norm.len(), hd, "layer {i} k_norm");

        assert_eq!(layer.q_proj.elem_count(), n_heads * hd * hidden, "layer {i} q_proj");
        assert_eq!(layer.k_proj.elem_count(), n_kv    * hd * hidden, "layer {i} k_proj");
        assert_eq!(layer.v_proj.elem_count(), n_kv    * hd * hidden, "layer {i} v_proj");
        assert_eq!(layer.o_proj.elem_count(), hidden * n_heads * hd, "layer {i} o_proj");

        assert_eq!(layer.gate_proj.elem_count(), inter * hidden, "layer {i} gate_proj");
        assert_eq!(layer.up_proj.elem_count(),   inter * hidden, "layer {i} up_proj");
        assert_eq!(layer.down_proj.elem_count(), hidden * inter, "layer {i} down_proj");
    }

    // ---- Report ----
    // Total BF16 u16 elements across all DeviceBuffer<u16> tensors.
    let u16_elems: usize = std::iter::once(w.fc.elem_count())
        .chain(w.layers.iter().flat_map(|l| [
            l.q_proj.elem_count(), l.k_proj.elem_count(), l.v_proj.elem_count(), l.o_proj.elem_count(),
            l.gate_proj.elem_count(), l.up_proj.elem_count(), l.down_proj.elem_count(),
        ]))
        .sum();
    let f32_elems: usize = std::iter::once(w.hidden_norm.len() + w.norm.len())
        .chain(w.layers.iter().map(|l| {
            l.input_norm.len() + l.post_attn_norm.len()
                + l.q_norm.len() + l.k_norm.len()
        }))
        .sum();
    let bytes = u16_elems * 2 + f32_elems * 4;
    let gb = bytes as f64 / 1e9;
    eprintln!(
        "[ok] DFlash-b16 draft loaded in {load_s:.2} s — {:.2} GB uploaded \
         ({u16_elems} BF16 elems + {f32_elems} F32 elems)",
        gb,
    );
}

// ---------------------------------------------------------------------------
// build_target_layer_ids smoke tests (no GPU, duplicate the unit tests here
// so they show up in the integration-test report too).
// ---------------------------------------------------------------------------

#[laiath_test_macros::laiath_test(
    wl="ALL", suite="CI,Nightly", tier="T2", status="active", needs_gpu="inference",
    model="qwen3-8b-dflash", feature="M5-spec-decode", exe="none", api="none",
    judgment="deterministic-assert",
)]
#[test]
fn target_layer_ids_smoke() {
    assert_eq!(build_target_layer_ids(36, 5), vec![1, 9, 17, 25, 33]);
    assert_eq!(build_target_layer_ids(40, 5), vec![1, 10, 19, 28, 37]);
    assert_eq!(build_target_layer_ids(36, 1), vec![18]);
}

#[cfg(test)]
mod __laiath_dump { laiath_test_meta::dump_meta_test!(); }
