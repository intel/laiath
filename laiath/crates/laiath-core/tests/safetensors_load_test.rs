// Copyright (C) 2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0

//! Integration test: load Qwen3-8B (multi-shard) + Qwen3-8B-DFlash-b16
//! (single-shard) safetensors headers, assert expected tensor names and
//! shapes are present, spot-check tensor byte sizes.
//!
//! Run:
//!   cargo test -p laiath-core --test safetensors_load_test -- --nocapture
//!
//! These tests assume the models live on disk at the default paths. They
//! short-circuit as "OK (skipped)" if the models aren't present so CI on
//! a clean checkout doesn't fail — but if the files exist, shape checks
//! are strict.

use std::path::PathBuf;

use laiath_core::model::safetensors::{SafetensorDtype, SafetensorsIndex};

fn default_base_path() -> PathBuf {
    std::env::var("QWEN3_8B_PATH")
        .map(PathBuf::from)
        .unwrap_or_else(|_| laiath_test_meta::model_path("Qwen3-8B"))
}

fn default_draft_path() -> PathBuf {
    std::env::var("QWEN3_8B_DFLASH_PATH")
        .map(PathBuf::from)
        .unwrap_or_else(|_| {
            laiath_test_meta::model_path("Qwen3-8B-DFlash-b16")
        })
}

// note: T2 (kernel-numerics tier with model-derived fixtures) per `laiath/crates/laiath-test-macros/docs/canonical-workload-strategy.md` §P6 — test
// asserts on Qwen3-8B safetensors shapes/dtypes drawn from the real on-disk model.
// wl=WL-04 (canonical dense agent workload anchor for qwen3-8b) per `laiath/crates/laiath-test-macros/docs/canonical-workload-strategy.md` §3.
#[laiath_test_macros::laiath_test(
    wl="WL-04", suite="CI", tier="T2", status="active", needs_gpu="no",
    model="qwen3-8b", feature="none", exe="none", api="none",
    judgment="deterministic-assert",
)]
#[test]
fn test_load_qwen3_8b_multi_shard() {
    let base = default_base_path();
    let index_json = base.join("model.safetensors.index.json");
    if !index_json.exists() {
        eprintln!("[skip] {index_json:?} not found — set QWEN3_8B_PATH or drop the model in place");
        return;
    }

    let mut idx = SafetensorsIndex::load_multi_shard(&index_json)
        .expect("load multi-shard index");

    assert_eq!(idx.num_shards(), 5, "Qwen3-8B ships as 5 shards");

    // Must have the embedding table, the LM head, and all 36 layers'
    // per-layer tensors. Qwen3 HF naming: model.layers.{i}.self_attn.{q,k,v,o}_proj
    // plus mlp.{gate,up,down}_proj, plus norms, plus lm_head.
    assert!(idx.tensor_info("model.embed_tokens.weight").is_some());
    assert!(idx.tensor_info("lm_head.weight").is_some());
    assert!(idx.tensor_info("model.norm.weight").is_some());

    let embed = idx.tensor_info("model.embed_tokens.weight").unwrap();
    assert_eq!(embed.dtype, SafetensorDtype::Bf16);
    assert_eq!(embed.shape, vec![151936, 4096],
        "Qwen3-8B embedding should be [vocab=151936, hidden=4096]");

    let lm_head = idx.tensor_info("lm_head.weight").unwrap();
    assert_eq!(lm_head.dtype, SafetensorDtype::Bf16);
    assert_eq!(lm_head.shape, vec![151936, 4096]);

    // Spot-check layer 0 tensors.
    for (tensor, expected_shape) in [
        ("model.layers.0.self_attn.q_proj.weight", vec![4096, 4096]),
        ("model.layers.0.self_attn.k_proj.weight", vec![1024, 4096]),
        ("model.layers.0.self_attn.v_proj.weight", vec![1024, 4096]),
        ("model.layers.0.self_attn.o_proj.weight", vec![4096, 4096]),
        ("model.layers.0.self_attn.q_norm.weight", vec![128]),
        ("model.layers.0.self_attn.k_norm.weight", vec![128]),
        ("model.layers.0.mlp.gate_proj.weight",    vec![12288, 4096]),
        ("model.layers.0.mlp.up_proj.weight",      vec![12288, 4096]),
        ("model.layers.0.mlp.down_proj.weight",    vec![4096, 12288]),
        ("model.layers.0.input_layernorm.weight",  vec![4096]),
        ("model.layers.0.post_attention_layernorm.weight", vec![4096]),
    ] {
        let info = idx.tensor_info(tensor)
            .unwrap_or_else(|| panic!("missing tensor {tensor}"));
        assert_eq!(info.shape, expected_shape,
            "tensor {tensor} shape mismatch");
        assert_eq!(info.dtype, SafetensorDtype::Bf16,
            "tensor {tensor} should be bf16");
    }

    // All 36 layers present.
    for layer in 0..36 {
        let name = format!("model.layers.{layer}.self_attn.q_proj.weight");
        assert!(idx.tensor_info(&name).is_some(), "missing {name}");
    }
    let layer_36 = "model.layers.36.self_attn.q_proj.weight".to_string();
    assert!(idx.tensor_info(&layer_36).is_none(),
        "Qwen3-8B has 36 layers (0..35), but found {layer_36}");

    // Read one small tensor end-to-end to verify the file-seek path.
    let norm = idx.read_tensor_bf16("model.norm.weight").expect("read final norm");
    assert_eq!(norm.len(), 4096, "final norm is [hidden=4096]");
    // RMSNorm weights are typically near 1.0 — spot-check at least one non-zero bf16.
    assert!(norm.iter().any(|&x| x != 0),
        "final norm is all-zero — likely a wrong byte slice");

    eprintln!(
        "[ok] Qwen3-8B multi-shard load: {} tensors, {} shards, {:.2} GB declared",
        idx.tensor_names().count(),
        idx.num_shards(),
        idx.total_tensor_bytes() as f64 / 1e9
    );
}

// note: T2 — loads Qwen3-8B-DFlash-b16 draft head; specific to qwen3-8b-dflash model.
// wl=WL-07 (speculative decoding workload anchor) per `laiath/crates/laiath-test-macros/docs/canonical-workload-strategy.md` §3 + §2.5 (M5 spec-decode).
#[laiath_test_macros::laiath_test(
    wl="WL-07", suite="CI", tier="T2", status="active", needs_gpu="no",
    model="qwen3-8b-dflash", feature="M5-spec-decode", exe="none", api="none",
    judgment="deterministic-assert",
)]
#[test]
fn test_load_dflash_draft_single_shard() {
    let draft_dir = default_draft_path();
    let path = draft_dir.join("model.safetensors");
    if !path.exists() {
        eprintln!("[skip] {path:?} not found");
        return;
    }

    let mut idx = SafetensorsIndex::load_single(&path).expect("load draft");
    assert_eq!(idx.num_shards(), 1);

    // DFlash-b16 per modeling_dflash.py: 5 layers, hidden=4096, heads=32,
    // kv_heads=8, head_dim=128, intermediate=12288.
    assert!(idx.tensor_info("fc.weight").is_some());
    assert!(idx.tensor_info("hidden_norm.weight").is_some());
    assert!(idx.tensor_info("norm.weight").is_some());

    let fc = idx.tensor_info("fc.weight").unwrap();
    assert_eq!(fc.dtype, SafetensorDtype::Bf16);
    assert_eq!(fc.shape, vec![4096, 5 * 4096],
        "fc projects concat of 5 layers' hiddens: [hidden=4096, 5*hidden=20480]");

    let hnorm = idx.tensor_info("hidden_norm.weight").unwrap();
    assert_eq!(hnorm.shape, vec![4096]);

    for layer in 0..5 {
        for (tensor, expected) in [
            (format!("layers.{layer}.self_attn.q_proj.weight"), vec![4096, 4096]),
            (format!("layers.{layer}.self_attn.k_proj.weight"), vec![1024, 4096]),
            (format!("layers.{layer}.self_attn.v_proj.weight"), vec![1024, 4096]),
            (format!("layers.{layer}.self_attn.o_proj.weight"), vec![4096, 4096]),
            (format!("layers.{layer}.self_attn.q_norm.weight"), vec![128]),
            (format!("layers.{layer}.self_attn.k_norm.weight"), vec![128]),
            (format!("layers.{layer}.mlp.gate_proj.weight"),    vec![12288, 4096]),
            (format!("layers.{layer}.mlp.up_proj.weight"),      vec![12288, 4096]),
            (format!("layers.{layer}.mlp.down_proj.weight"),    vec![4096, 12288]),
            (format!("layers.{layer}.input_layernorm.weight"),  vec![4096]),
            (format!("layers.{layer}.post_attention_layernorm.weight"), vec![4096]),
        ] {
            let info = idx.tensor_info(&tensor)
                .unwrap_or_else(|| panic!("missing {tensor}"));
            assert_eq!(info.shape, expected, "shape mismatch for {tensor}");
            assert_eq!(info.dtype, SafetensorDtype::Bf16, "dtype for {tensor}");
        }
    }

    // No 6th layer.
    assert!(idx.tensor_info("layers.5.self_attn.q_proj.weight").is_none(),
        "DFlash-b16 has 5 layers (0..4)");

    // Read fc and sanity-check size: 4096 * 20480 * 2 bytes = 167 MB.
    let fc_bytes = idx.read_tensor_bytes("fc.weight").expect("read fc");
    assert_eq!(fc_bytes.len(), 4096 * 20480 * 2);

    eprintln!(
        "[ok] DFlash-b16 single-shard load: {} tensors, {:.2} GB declared",
        idx.tensor_names().count(),
        idx.total_tensor_bytes() as f64 / 1e9
    );
}

#[cfg(test)]
mod __laiath_dump { laiath_test_meta::dump_meta_test!(); }
