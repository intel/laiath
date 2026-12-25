// Copyright (C) 2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0

//! ADR-007 Phase 1 acceptance — arch registration + GDN geometry.
//!
//! Gated on env vars pointing at the real GGUFs (header/metadata-only parse,
//! no GPU, no tensor data read). Skips if unset.
//!
//! Run:
//!   set LAIATH_TEST_QWEN35MOE_GGUF=$LAIATH_MODEL_DIR/Qwen3.6-35B-A3B-GGUF/Qwen3.6-35B-A3B-UD-Q4_K_M.gguf
//!   set LAIATH_TEST_QWEN38_GGUF=$LAIATH_MODEL_DIR/Qwen3.8-27B-GGUF/Qwen3.8-27B-Q4_K_M.gguf
//!   cargo test -p laiath-engine-base --test qwen38_config_test --no-default-features -- --nocapture

use laiath_engine_base::model::config::{ModelArch, ModelConfig};
use laiath_engine_base::model::gguf::GgufFile;

#[test]
fn incumbent_qwen35moe_qkv_dim_unchanged() {
    let Some(path) = std::env::var("LAIATH_TEST_QWEN35MOE_GGUF").ok() else {
        eprintln!("LAIATH_TEST_QWEN35MOE_GGUF not set — skipping");
        return;
    };
    let gguf = GgufFile::open(&path).expect("open");
    let cfg = ModelConfig::from_gguf(&gguf).expect("from_gguf");
    assert_eq!(cfg.arch_tag(), ModelArch::Qwen35Moe);
    assert_eq!(cfg.gdn().qkv_dim(), 8192, "incumbent qkv_dim must stay 8192");
    assert_eq!(cfg.gdn().n_qk_heads, 16);
    assert_eq!(cfg.gdn().n_v_heads, 32);
    // Remaining GdnConfig fields, pinned at their pre-ADR-007 values so the
    // restructured GDN block is a byte-identical no-op for the incumbent.
    assert_eq!(cfg.gdn().group_count, 16);
    assert_eq!(cfg.gdn().inner_size, 4096);
    assert_eq!(cfg.gdn().s_k, 128);
    assert_eq!(cfg.gdn().s_v, 128);
    assert_eq!(cfg.gdn().conv_kernel, 4);
}

#[test]
fn new_qwen35_dense_registered_with_correct_geometry() {
    let Some(path) = std::env::var("LAIATH_TEST_QWEN38_GGUF").ok() else {
        eprintln!("LAIATH_TEST_QWEN38_GGUF not set — skipping");
        return;
    };
    let gguf = GgufFile::open(&path).expect("open");
    let cfg = ModelConfig::from_gguf(&gguf).expect("from_gguf");
    assert_eq!(cfg.arch, "qwen35");
    assert_eq!(cfg.arch_tag(), ModelArch::Qwen35Dense);
    assert_eq!(cfg.gdn().qkv_dim(), 10240, "new model qkv_dim must be 10240");
    assert_eq!(cfg.gdn().n_qk_heads, 16, "n_qk_heads must come from ssm.group_count, not n_heads (24)");
    assert_eq!(cfg.gdn().n_v_heads, 48);
    // ADR-007 §4.4: scratch.rs:600 calls config.moe() unconditionally — this
    // must not panic for a dense model with no expert_count key.
    let moe = cfg.moe();
    assert_eq!(moe.n_experts, 1);
    assert_eq!(moe.n_experts_used, 1);
    assert_eq!(moe.intermediate_size, 1);
    assert_eq!(moe.shared_intermediate, 17408);
}

#[cfg(test)]
mod __laiath_dump {
    laiath_test_meta::dump_meta_test!();
}
