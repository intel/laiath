// Copyright (C) 2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0

//! End-to-end test for Flash-MoE expert streaming.
//!
//! Verifies that the streaming forward path (ExpertCache + pinned layers)
//! produces the same top-1 prediction as the baseline for known prompts.
//!
//! Run:
//!   export PATH="/c/Program Files (x86)/Intel/oneAPI/compiler/latest/bin:$PATH"
//!   cargo test -p laiath-core --features sycl --test streaming_moe_test -- --nocapture --test-threads=1

#![cfg(feature = "sycl")]

use std::path::Path;

const DEFAULT_GGUF_PATH: &str = "Qwen3.5-35B-A3B-GGUF/Qwen3.5-35B-A3B-Q4_K_M.gguf";

fn gguf_path() -> String {
    std::env::var("LAIATH_TEST_GGUF").unwrap_or_else(|_| laiath_test_meta::model_path_str(DEFAULT_GGUF_PATH))
}

#[laiath_test_macros::laiath_test(
    wl="WL-04", suite="Nightly", tier="T3", status="active", needs_gpu="inference",
    model="qwen3.5-moe", feature="none", exe="none", api="none",
    judgment="deterministic-assert",
)]
#[test]
fn test_streaming_forward_correctness() {
    use laiath_core::model::gguf::GgufFile;
    use laiath_core::model::tokenizer::Tokenizer;
    use laiath_core::model::weights::ModelWeights;
    use laiath_core::model::forward;
    use laiath_core::model::generate::argmax;
    use laiath_core::model::expert_cache::{ExpertCache, ExpertCacheConfig};
    use laiath_core::cache::Session;
    use laiath_kernels::gpu::GpuDevice;

    let gp = gguf_path();
    if !Path::new(&gp).exists() {
        println!("SKIP: GGUF model not found at {}", gp);
        return;
    }

    eprintln!("[streaming_test] Parsing GGUF...");
    let gguf = GgufFile::open(&gp).expect("GGUF open failed");
    let tokenizer = Tokenizer::from_gguf(&gguf).expect("Tokenizer init failed");
    let gpu = GpuDevice::init().expect("GPU init failed");

    // Load weights with CPU cache (required for ExpertCache)
    eprintln!("[streaming_test] Loading weights (streaming mode)...");
    let mut weights = ModelWeights::load_global(&gguf, &gpu).expect("load_global failed");
    weights.preload_weights().expect("preload_weights failed");

    // Create pinned layers and expert cache
    eprintln!("[streaming_test] Pinning non-expert layers...");
    let pinned = weights.pin_streaming_layers(&gpu).expect("pin_streaming_layers failed");

    let (gate_bytes, up_bytes, down_bytes) = weights.expert_byte_sizes();
    let mut expert_cache = ExpertCache::new(&ExpertCacheConfig {
        vram_budget: 512 * 1024 * 1024, // 512 MB
        gate_exp_bytes: gate_bytes,
        up_exp_bytes: up_bytes,
        down_exp_bytes: down_bytes,
        n_experts: weights.n_experts,
        n_layers: weights.n_layers,
    }).expect("ExpertCache init failed");

    // Test prompt
    let prompt = "The capital of France is";
    let input_ids: Vec<u32> = tokenizer.encode(prompt);
    eprintln!("[streaming_test] Input: {:?} ({} tokens)", prompt, input_ids.len());

    // Run streaming prefill
    let max_ctx = input_ids.len() + 16;
    let mut session = Session::new(
        &weights.layer_types,
        weights.n_kv_heads,
        weights.head_dim,
        max_ctx,
        weights.config.gdn_geometry(),
    );

    let result = forward::int4::prefill_streaming(
        &weights, &input_ids, &mut session, &gpu,
        &mut expert_cache, Some(&pinned),
    ).expect("prefill_streaming failed");

    let top_id = argmax(&result.logits);
    let top_text = tokenizer.decode(&[top_id]);
    eprintln!("[streaming_test] Top-1 prediction: id={} text={:?}", top_id, top_text);

    // Verify ExpertCache was actually used
    let (hits, misses) = expert_cache.snapshot();
    let total_lookups = hits + misses;
    eprintln!("[streaming_test] ExpertCache: {} hits, {} misses ({:.1}% hit rate)",
        hits, misses,
        if total_lookups > 0 { 100.0 * hits as f64 / total_lookups as f64 } else { 0.0 });
    assert!(total_lookups > 0, "ExpertCache was not used at all");

    // The top-1 token should be "Paris" (token 11751) or similar correct answer.
    // We check the token text rather than exact ID for robustness.
    let top_lower = top_text.trim().to_lowercase();
    assert!(
        top_lower.contains("paris") || top_id == 11751,
        "Expected 'Paris' but got id={} text={:?}", top_id, top_text
    );

    eprintln!("[streaming_test] PASSED: streaming forward produces correct output");
}

#[cfg(test)]
mod __laiath_dump { laiath_test_meta::dump_meta_test!(); }
