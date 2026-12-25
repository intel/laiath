// Copyright (C) 2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0

//! Parse Qwen3-8B's `config.json` and sanity-check the derived
//! `Qwen3DenseConfig`. No GPU involvement.

use std::path::PathBuf;

use laiath_core::model::dense::Qwen3DenseConfig;

fn default_base_path() -> PathBuf {
    std::env::var("QWEN3_8B_PATH")
        .map(PathBuf::from)
        .unwrap_or_else(|_| laiath_test_meta::model_path("Qwen3-8B"))
}

// note: parses Qwen3-8B's config.json (no GPU involvement per file header).
// wl=WL-04 — canonical dense agent workload anchor for qwen3-8b per `laiath/crates/laiath-test-macros/docs/canonical-workload-strategy.md` §3.
// needs_gpu=no — pure JSON parse, no device used.
#[laiath_test_macros::laiath_test(
    wl="WL-04", suite="CI,Nightly", tier="T2", status="active", needs_gpu="no",
    model="qwen3-8b", feature="none", exe="none", api="none",
    judgment="deterministic-assert",
)]
#[test]
fn parses_qwen3_8b_config() {
    let path = default_base_path().join("config.json");
    if !path.exists() {
        eprintln!("[skip] {path:?} not found");
        return;
    }

    let cfg = Qwen3DenseConfig::from_hf_config_json(&path).expect("parse config.json");

    assert_eq!(cfg.arch, "qwen3");
    assert_eq!(cfg.hidden_size, 4096);
    assert_eq!(cfg.n_layers, 36);
    assert_eq!(cfg.n_heads, 32);
    assert_eq!(cfg.n_kv_heads, 8);
    assert_eq!(cfg.head_dim, 128);
    assert_eq!(cfg.intermediate_size, 12288);
    assert_eq!(cfg.vocab_size, 151936);
    assert!((cfg.rms_eps - 1e-6).abs() < 1e-9);
    assert!((cfg.rope_theta - 1_000_000.0).abs() < 1.0);
    assert_eq!(cfg.rope_dim, 128);
    assert_eq!(cfg.max_position, 40960);
    assert_eq!(cfg.bos_token_id, 151643);
    assert_eq!(cfg.eos_token_id, 151645);
    assert!(!cfg.tie_word_embeddings, "Qwen3-8B does NOT tie lm_head to embed");

    // Math sanity: n_heads * head_dim == hidden_size for Qwen3-8B.
    assert_eq!(cfg.n_heads * cfg.head_dim, cfg.hidden_size);
    // GQA replication: n_heads / n_kv_heads = 4.
    assert_eq!(cfg.n_heads % cfg.n_kv_heads, 0);
    assert_eq!(cfg.n_heads / cfg.n_kv_heads, 4);

    eprintln!("[ok] Qwen3DenseConfig parsed: {cfg:#?}");
}

#[cfg(test)]
mod __laiath_dump { laiath_test_meta::dump_meta_test!(); }
