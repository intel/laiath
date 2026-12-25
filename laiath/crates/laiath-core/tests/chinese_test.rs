// Copyright (C) 2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0

//! Quick test: Chinese prompt ("the capital of France")
//!
//! Run:
//!   export PATH="/c/Program Files (x86)/Intel/oneAPI/compiler/latest/bin:$PATH"
//!   cargo test -p laiath-core --features sycl --release --test chinese_test -- --nocapture --test-threads=1

#![cfg(feature = "sycl")]

const GGUF_PATH: &str = "Qwen3.5-35B-A3B-GGUF/Qwen3.5-35B-A3B-Q4_K_M.gguf";

// WL-04 (default agent workload) — multilingual decode is a generic agent path.
#[laiath_test_macros::laiath_test(
    wl="WL-04", suite="Nightly", tier="T3", status="active", needs_gpu="inference",
    model="qwen3.5-moe", feature="none", exe="none", api="none",
    judgment="deterministic-assert",
)]
#[test]
fn test_chinese_capital_of_france() {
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
        ChatMessage::user("法国的首都是哪里？请用一个词回答。"),
    ];
    let prompt_ids = tokenizer.apply_chat_template(&messages, true, Some(false));
    println!("Prompt: {} tokens", prompt_ids.len());
    println!("Prompt text decoded: {:?}", tokenizer.decode(&prompt_ids));

    let mut weights = ModelWeights::load_global(&gguf, &gpu).expect("load_global");
    weights.preload_weights().expect("preload_weights");

    let config = GenerateConfig { max_new_tokens: 10, stop_on_eos: true, ..Default::default() };
    let generated_ids = generate_cached(&weights, &tokenizer, prompt_ids, &config, &gpu)
        .expect("generate_cached");

    println!("\nGenerated token IDs: {:?}", generated_ids);
    let generated_text = tokenizer.decode(&generated_ids);
    println!("Generated text: {:?}", generated_text);
    println!("\n=== Output: {} ===", generated_text);
}

#[cfg(test)]
mod __laiath_dump { laiath_test_meta::dump_meta_test!(); }
