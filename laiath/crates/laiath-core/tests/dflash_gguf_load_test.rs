// Copyright (C) 2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0

//! Integration test: load the DSpark draft via `DFlashWeights::
//! load_from_gguf`, assert the high-level struct is populated correctly
//! (shapes, config fields, target_layer_ids), and cross-check the loaded
//! `fc` tensor byte-for-byte against the same tensor loaded via
//! `load_from_safetensors` from the original `.safetensors` file — this is
//! the proof the GGUF conversion (and this loader) is lossless, per
//! ADR-008 §5.1.
//!
//! Run:
//!   cargo test -p laiath-core --features sycl \
//!     --test dflash_gguf_load_test -- --nocapture --test-threads=1
//!
//! Skips cleanly if the model directory isn't present. Override the
//! default path via `DSPARK_MODEL_DIR`.

#![cfg(feature = "sycl")]

// `laiath/crates/laiath-test-macros/docs/marker-vocabulary-spec.md` wl="ALL" rationale: feature-isolated unit tests for M5-spec-decode
// (`laiath/crates/laiath-test-macros/docs/canonical-workload-strategy.md` §P1 + `laiath/crates/laiath-test-macros/docs/marker-vocabulary-spec.md` §6.6 Case-B convention; feature= set per test).

use std::path::PathBuf;
use std::time::Instant;

use laiath_core::model::weights_dflash::DFlashWeights;
use laiath_kernels::gpu::GpuDevice;

const TARGET_VOCAB_SIZE: usize = 151936; // Qwen3.8-27B (dense) shares the target's vocab table

fn model_dir() -> PathBuf {
    std::env::var("DSPARK_MODEL_DIR")
        .map(PathBuf::from)
        .unwrap_or_else(|_| laiath_test_meta::model_path("Qwen3.8-27B-GGUF"))
}

#[laiath_test_macros::laiath_test(
    wl="ALL", suite="CI,Nightly", tier="T2", status="active", needs_gpu="inference",
    model="model-agnostic", feature="M5-spec-decode", exe="none", api="none",
    judgment="deterministic-assert",
)]
#[test]
fn load_dspark_gguf_draft() {
    let dir = model_dir();
    let gguf_path = dir.join("dspark.gguf");
    if !gguf_path.exists() {
        eprintln!(
            "[skip] {gguf_path:?} not found — set DSPARK_MODEL_DIR or drop the model in place"
        );
        return;
    }

    let gpu = GpuDevice::init().expect("init GPU");
    eprintln!("[dspark-gguf-test] device: {}", gpu.device_name());

    let t0 = Instant::now();
    let w = DFlashWeights::load_from_gguf(&gguf_path, TARGET_VOCAB_SIZE, &gpu)
        .expect("load DSpark draft from gguf");
    let load_s = t0.elapsed().as_secs_f64();

    // ---- Config fields (ADR-008 R1's settled tap convention) ----
    assert_eq!(w.config.target_layer_ids, Some(vec![4, 16, 28, 40, 52]));
    assert_eq!(w.config.hidden_size, 5120);
    assert_eq!(w.config.n_heads, 40);
    assert_eq!(w.config.n_kv_heads, 8);
    assert_eq!(w.config.head_dim, 128);
    assert_eq!(w.config.intermediate_size, 10240);
    assert_eq!(w.config.block_size, 7);
    assert_eq!(w.config.n_hidden_layers, 5);
    assert!((w.config.rms_eps - 1e-6).abs() < 1e-9);
    assert!((w.config.rope_theta - 10_000_000.0).abs() < 1.0);
    assert_eq!(w.config.rope_scaling_type.as_deref(), Some("yarn"));
    assert!((w.config.rope_scaling_factor.unwrap() - 32.0).abs() < 1e-3);
    assert_eq!(w.config.rope_scaling_original_max_position, Some(8192));
    assert_eq!(w.config.mask_token_id, Some(248077));

    // ---- Top-level struct fields ----
    assert_eq!(w.target_layer_ids, vec![4, 16, 28, 40, 52]);
    assert_eq!(w.hidden_size, 5120);
    assert_eq!(w.head_dim, 128);
    assert_eq!(w.n_heads, 40);
    assert_eq!(w.n_kv_heads, 8);
    assert_eq!(w.intermediate_size, 10240);
    assert_eq!(w.block_size, 7);
    assert_eq!(w.mask_token_id, TARGET_VOCAB_SIZE as u32);
    assert_eq!(w.layers.len(), 5);

    // ---- Shape audit ----
    let expected_fc = 5120 * 5 * 5120;
    assert_eq!(w.fc.elem_count(), expected_fc, "fc element count");
    assert_eq!(w.hidden_norm.len(), 5120, "hidden_norm element count");
    assert_eq!(w.norm.len(), 5120, "norm element count");
    for (i, layer) in w.layers.iter().enumerate() {
        assert_eq!(layer.input_norm.len(), 5120, "layer {i} input_norm");
        assert_eq!(layer.post_attn_norm.len(), 5120, "layer {i} post_attn_norm");
        assert_eq!(layer.q_norm.len(), 128, "layer {i} q_norm");
        assert_eq!(layer.k_norm.len(), 128, "layer {i} k_norm");
        assert_eq!(layer.q_proj.elem_count(), 40 * 128 * 5120, "layer {i} q_proj");
        assert_eq!(layer.k_proj.elem_count(), 8 * 128 * 5120, "layer {i} k_proj");
        assert_eq!(layer.v_proj.elem_count(), 8 * 128 * 5120, "layer {i} v_proj");
        assert_eq!(layer.o_proj.elem_count(), 5120 * 40 * 128, "layer {i} o_proj");
        assert_eq!(layer.gate_proj.elem_count(), 10240 * 5120, "layer {i} gate_proj");
        assert_eq!(layer.up_proj.elem_count(), 10240 * 5120, "layer {i} up_proj");
        assert_eq!(layer.down_proj.elem_count(), 5120 * 10240, "layer {i} down_proj");
    }

    eprintln!("[ok] DSpark gguf draft loaded in {load_s:.2} s");

    // ---- Bit-for-bit cross-check against the safetensors path ----
    // The GGUF conversion is claimed byte-identical BF16 (container-format
    // change only, no requantization) — the actual proof is comparing GPU-
    // resident bytes from both loaders for the same tensor, not re-reading
    // the claim.
    let safetensors_path = dir.join("dspark.safetensors");
    if !safetensors_path.exists() {
        eprintln!(
            "[skip cross-check] {safetensors_path:?} not found — gguf-only shape/config \
             assertions above still ran and passed"
        );
        return;
    }

    let w2 = DFlashWeights::load_from_safetensors(&dir, TARGET_VOCAB_SIZE, &gpu)
        .expect("load DSpark draft from safetensors");
    assert_eq!(w2.fc.elem_count(), w.fc.elem_count(), "fc element count mismatch between loaders");

    // Both DSpark loaders keep `fc` BF16-resident (ADR-011's SOA residency is
    // DFlash2-only), so the raw bf16 bits are still directly comparable.
    let gguf_fc = w.fc.as_bf16().expect("DSpark gguf fc must stay BF16-resident");
    let st_fc = w2.fc.as_bf16().expect("DSpark safetensors fc must stay BF16-resident");
    let mut gguf_fc_bits = vec![0u16; gguf_fc.len()];
    gguf_fc.copy_to_host(&mut gguf_fc_bits).expect("d2h gguf fc");
    let mut st_fc_bits = vec![0u16; st_fc.len()];
    st_fc.copy_to_host(&mut st_fc_bits).expect("d2h safetensors fc");

    assert_eq!(
        gguf_fc_bits, st_fc_bits,
        "fc.weight bits differ between the gguf and safetensors loaders — the GGUF \
         conversion is supposed to be a byte-identical BF16 container change"
    );
    eprintln!(
        "[ok] fc.weight bit-for-bit identical between gguf and safetensors loaders \
         ({} u16 elements)",
        w.fc.elem_count(),
    );
}

#[cfg(test)]
mod __laiath_dump { laiath_test_meta::dump_meta_test!(); }
