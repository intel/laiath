// Copyright (C) 2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0

//! End-to-end test for KV-cache-enabled generation (Phase 3).
//!
//! Verifies that `generate_cached()` (O(n) decode) produces the same answer as
//! the existing `generate()` (O(n²) decode). Both should output "Paris".
//!
//! Run:
//!   export PATH="/c/Program Files (x86)/Intel/oneAPI/compiler/latest/bin:$PATH"
//!   cargo test -p laiath-core --features sycl --test e2e_generate_cached_test -- --nocapture --test-threads=1

#![cfg(feature = "sycl")]

const GGUF_PATH: &str = "Qwen3.5-35B-A3B-GGUF/Qwen3.5-35B-A3B-Q4_K_M.gguf";

#[laiath_test_macros::laiath_test(
    wl="WL-04", suite="Nightly", tier="T3", status="active", needs_gpu="inference",
    model="qwen3.5-moe", feature="M1-cache-l1", exe="none", api="none",
    judgment="structural",
)]
#[test]
fn test_e2e_generate_cached_capital_of_france() {
    use laiath_core::model::gguf::GgufFile;
    use laiath_core::model::tokenizer::{Tokenizer, ChatMessage};
    use laiath_core::model::weights::ModelWeights;
    use laiath_core::model::generate::{generate_cached, GenerateConfig};
    use laiath_kernels::gpu::GpuDevice;

    let gguf = GgufFile::open(laiath_test_meta::model_path(GGUF_PATH)).expect("GGUF open");
    let tokenizer = Tokenizer::from_gguf(&gguf).expect("tokenizer");
    let gpu = GpuDevice::init().expect("GPU init");
    println!("Device: {}", gpu.device_name());

    let messages = vec![
        ChatMessage::system("You are a helpful assistant."),
        ChatMessage::user("What is the capital of France? Answer in one word."),
    ];
    let prompt_ids = tokenizer.apply_chat_template(
        &messages,
        /*add_generation_prompt=*/ true,
        Some(/*enable_thinking=*/ false));
    println!("Prompt: {} tokens", prompt_ids.len());

    let mut weights = ModelWeights::load_global(&gguf, &gpu).expect("load_global");

    // Pre-load all tensor data into CPU memory to avoid GGUF file I/O per decode step
    weights.preload_weights().expect("preload_weights");

    // generate_cached uses prefill + decode loop (O(n) per token)
    let config = GenerateConfig { max_new_tokens: 5, stop_on_eos: true, ..Default::default() };
    let generated_ids = generate_cached(&weights, &tokenizer, prompt_ids, &config, &gpu)
        .expect("generate_cached");

    println!("Generated token IDs: {:?}", generated_ids);
    let generated_text = tokenizer.decode(&generated_ids);
    println!("Generated text: {:?}", generated_text);

    assert!(
        generated_text.to_lowercase().contains("paris"),
        "Expected 'Paris' in generated text, got: {:?}",
        generated_text,
    );
    println!("\n*** PASS *** generate_cached produced 'Paris'");
}

#[cfg(test)]
mod __laiath_dump { laiath_test_meta::dump_meta_test!(); }
