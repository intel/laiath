// Copyright (C) 2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0

//! Verify DPAS prefill attention is triggered and correct for longer prompts.
//!
//! DPAS crossover is at seq >= 64. This test uses a prompt that produces >= 64 tokens
//! after chat template expansion, ensuring the DPAS path in FA layers is exercised.
//!
//! Run:
//!   export PATH="/c/Program Files (x86)/Intel/oneAPI/compiler/latest/bin:$PATH"
//!   cargo test -p laiath-core --features sycl --release --test dpas_prefill_test -- --nocapture --test-threads=1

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
fn test_dpas_prefill_long_prompt() {
    use laiath_core::model::gguf::GgufFile;
    use laiath_core::model::tokenizer::{Tokenizer, ChatMessage};
    use laiath_core::model::weights::ModelWeights;
    use laiath_core::model::generate::{generate_cached, GenerateConfig};
    use laiath_kernels::gpu::GpuDevice;

    let gguf = GgufFile::open(laiath_test_meta::model_path(GGUF_PATH)).expect("GGUF open");
    let tokenizer = Tokenizer::from_gguf(&gguf).expect("tokenizer");
    let gpu = GpuDevice::init().expect("GPU init");
    println!("Device: {}", gpu.device_name());

    // Longer prompt to push seq_len >= 64 (DPAS crossover point)
    let messages = vec![
        ChatMessage::system("You are a helpful and knowledgeable geography assistant. Answer questions accurately and concisely."),
        ChatMessage::user("I'm planning a trip to Europe. Can you tell me the capital cities of France, Germany, and Italy? Just list the capitals, one per line."),
    ];

    let prompt_ids = tokenizer.apply_chat_template(&messages, true, Some(false));
    let seq_len = prompt_ids.len();
    println!("Prompt: {} tokens (DPAS threshold: 64)", seq_len);
    assert!(seq_len >= 64, "Prompt too short ({seq_len} tokens). Need >= 64 for DPAS test.");

    let mut weights = ModelWeights::load_global(&gguf, &gpu).expect("load_global");
    weights.preload_weights().expect("preload_weights");
    weights.cache_all_layers(&gpu).expect("cache_all_layers");

    let config = GenerateConfig { max_new_tokens: 20, stop_on_eos: true, ..Default::default() };
    let generated_ids = generate_cached(&weights, &tokenizer, prompt_ids, &config, &gpu)
        .expect("generate_cached");

    let generated_text = tokenizer.decode(&generated_ids);
    println!("\nGenerated: {:?}", generated_text);
    println!("Seq len: {} (>= 64: DPAS path should be active for FA layers)", seq_len);

    // Verify output mentions at least one capital
    let text_lower = generated_text.to_lowercase();
    let has_capital = text_lower.contains("paris") || text_lower.contains("berlin")
        || text_lower.contains("rome") || text_lower.contains("roma");
    assert!(has_capital, "Expected a European capital in output, got: {:?}", generated_text);

    println!("\n*** PASS *** DPAS prefill attention verified at seq_len={}", seq_len);
}

#[cfg(test)]
mod __laiath_dump { laiath_test_meta::dump_meta_test!(); }
