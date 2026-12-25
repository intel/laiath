// Copyright (C) 2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0

//! E2E verification of DPAS prefill attention with a long prompt.
//!
//! Uses a multi-paragraph prompt to push seq_len well above 64 (DPAS threshold).
//! Verifies both correctness (meaningful output) and that DPAS path is triggered.
//!
//! Run:
//!   export PATH="/c/Program Files (x86)/Intel/oneAPI/compiler/latest/bin:$PATH"
//!   cargo test -p laiath-core --features sycl --release --test dpas_long_prompt_test -- --nocapture --test-threads=1

#![cfg(feature = "sycl")]

// `laiath/crates/laiath-test-macros/docs/marker-vocabulary-spec.md` wl="ALL" rationale: feature-isolated unit tests for M3-batching
// (`laiath/crates/laiath-test-macros/docs/canonical-workload-strategy.md` §P1 + `laiath/crates/laiath-test-macros/docs/marker-vocabulary-spec.md` §6.6 Case-B convention; feature= set per test).

const GGUF_PATH: &str = "Qwen3.5-35B-A3B-GGUF/Qwen3.5-35B-A3B-Q4_K_M.gguf";

#[laiath_test_macros::laiath_test(
    wl="ALL", suite="CI,Nightly", tier="T2", status="active", needs_gpu="inference",
    model="qwen3.5-moe", feature="M3-batching", exe="none", api="none",
    judgment="deterministic-assert",
)]
#[test]
fn test_dpas_long_prompt_e2e() {
    use laiath_core::model::gguf::GgufFile;
    use laiath_core::model::tokenizer::{Tokenizer, ChatMessage};
    use laiath_core::model::weights::ModelWeights;
    use laiath_core::model::generate::{generate_cached, GenerateConfig};
    use laiath_kernels::gpu::GpuDevice;
    use std::time::Instant;

    let gguf = GgufFile::open(laiath_test_meta::model_path(GGUF_PATH)).expect("GGUF open");
    let tokenizer = Tokenizer::from_gguf(&gguf).expect("tokenizer");
    let gpu = GpuDevice::init().expect("GPU init");

    println!("=== DPAS Long Prompt E2E Test ===");
    println!("Device: {}", gpu.device_name());

    // Long multi-paragraph prompt to ensure seq >> 64
    let long_prompt = "\
I'm writing an essay about European geography and need your help. \
Here is what I have so far: Europe is a continent with diverse cultures, \
languages, and histories. It contains approximately 44 countries, \
ranging from large nations like Russia and France to tiny states like \
Vatican City and Monaco. The European Union, founded in 1993, currently \
has 27 member states and uses the euro as its common currency in many \
of those nations. Major European capitals include London, Paris, Berlin, \
Rome, Madrid, and many others.\n\n\
Based on the above context, please answer: What is the capital of France? \
Answer in exactly one word.";

    let messages = vec![
        ChatMessage::system("You are a geography expert. Answer precisely and concisely."),
        ChatMessage::user(long_prompt),
    ];

    let prompt_ids = tokenizer.apply_chat_template(&messages, true, Some(false));
    let seq_len = prompt_ids.len();

    println!("\n--- Prompt Info ---");
    println!("Prompt length: {} tokens", seq_len);
    println!("DPAS threshold: 64 tokens");
    println!("DPAS active: {} (seq_len >= 64)", seq_len >= 64);
    assert!(seq_len >= 64, "Prompt too short ({seq_len}). Need >= 64 for DPAS.");
    assert!(seq_len >= 100, "Prompt should be well above 64. Got {seq_len}.");

    // Show the tokenized prompt (first and last few tokens)
    println!("\nFirst 10 token IDs: {:?}", &prompt_ids[..10.min(prompt_ids.len())]);
    println!("Last 10 token IDs: {:?}", &prompt_ids[prompt_ids.len().saturating_sub(10)..]);

    // Decode back to verify tokenization
    let decoded = tokenizer.decode(&prompt_ids[..20.min(prompt_ids.len())]);
    println!("First 20 tokens decoded: {:?}", decoded);

    // Load weights
    let mut weights = ModelWeights::load_global(&gguf, &gpu).expect("load_global");
    println!("\n--- Loading weights ---");
    let t0 = Instant::now();
    weights.preload_weights().expect("preload_weights");
    weights.cache_all_layers(&gpu).expect("cache_all_layers");
    println!("All layers cached in {:.1}s", t0.elapsed().as_secs_f64());

    // Generate
    let config = GenerateConfig { max_new_tokens: 15, stop_on_eos: true, ..Default::default() };
    println!("\n--- Running prefill ({} tokens, DPAS path) + decode ---", seq_len);
    let t0 = Instant::now();
    let generated_ids = generate_cached(&weights, &tokenizer, prompt_ids.clone(), &config, &gpu)
        .expect("generate_cached");
    let gen_time = t0.elapsed();

    let generated_text = tokenizer.decode(&generated_ids);

    println!("\n========================================");
    println!("  DPAS Long Prompt E2E Results");
    println!("========================================");
    println!("Prompt:     {} tokens (DPAS: active)", seq_len);
    println!("Generated:  {} tokens", generated_ids.len());
    println!("Time:       {:.2}s", gen_time.as_secs_f64());
    println!("Token IDs:  {:?}", generated_ids);
    println!("Output:     {:?}", generated_text);
    println!("========================================");

    // Verify output
    let text_lower = generated_text.to_lowercase();
    let has_paris = text_lower.contains("paris");
    println!("\nContains 'Paris': {}", has_paris);

    assert!(has_paris, "Expected 'Paris' in output, got: {:?}", generated_text);
    println!("\n*** PASS *** DPAS E2E with {} token prefill", seq_len);
}

#[cfg(test)]
mod __laiath_dump { laiath_test_meta::dump_meta_test!(); }
