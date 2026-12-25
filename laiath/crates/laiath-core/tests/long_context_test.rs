// Copyright (C) 2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0

//! Long context test: verify correctness with longer prompts.
//!
//! Tests progressively longer inputs to find limits and measure scaling.
//!
//! Run:
//!   export PATH="/c/Program Files (x86)/Intel/oneAPI/compiler/latest/bin:$PATH"
//!   cargo test -p laiath-core --features sycl --test long_context_test -- --nocapture --test-threads=1

#![cfg(feature = "sycl")]

const GGUF_PATH: &str = "Qwen3.5-35B-A3B-GGUF/Qwen3.5-35B-A3B-Q4_K_M.gguf";

#[laiath_test_macros::laiath_test(
    wl="WL-06", suite="Nightly", tier="T3", status="active", needs_gpu="inference",
    model="qwen3.5-moe", feature="none", exe="none", api="none",
    judgment="deterministic-assert",
)]
#[test]
fn test_long_context() {
    use laiath_core::model::gguf::GgufFile;
    use laiath_core::model::tokenizer::{Tokenizer, ChatMessage};
    use laiath_core::model::weights::ModelWeights;
    use laiath_core::model::generate::{generate_cached, GenerateConfig};
    use laiath_kernels::gpu::GpuDevice;
    use std::time::Instant;

    let gguf = GgufFile::open(laiath_test_meta::model_path(GGUF_PATH)).expect("GGUF open");
    let tokenizer = Tokenizer::from_gguf(&gguf).expect("tokenizer");
    let gpu = GpuDevice::init().expect("GPU init");

    let mut weights = ModelWeights::load_global(&gguf, &gpu).expect("load_global");
    weights.preload_weights().expect("preload_weights");

    // Build progressively longer prompts
    let long_text = "The history of artificial intelligence began in antiquity, with myths, \
        stories and rumors of artificial beings endowed with intelligence or consciousness by \
        master craftsmen. The seeds of modern AI were planted by philosophers who attempted to \
        describe the process of human thinking as the mechanical manipulation of symbols. This \
        work culminated in the invention of the programmable digital computer in the 1940s, a \
        machine based on the abstract essence of mathematical reasoning. This device and the \
        ideas behind it inspired a handful of scientists to begin seriously discussing the \
        possibility of building an electronic brain. The field of AI research was founded at a \
        workshop held on the campus of Dartmouth College during the summer of 1956. Those who \
        attended would become the leaders of AI research for decades. Many of them predicted \
        that a machine as intelligent as a human being would exist in no more than a generation, \
        and they were given millions of dollars to make this vision come true. Eventually, it \
        became obvious that commercial developers and researchers had grossly underestimated the \
        difficulty of the project. In 1974, in response to the criticism from James Lighthill and \
        ongoing pressure from congress, the U.S. and British governments cut off exploratory \
        research in AI. The next few years would later be called an AI winter.";

    // Test: encode the long text to see token count
    let long_tokens = tokenizer.encode(long_text);
    println!("Long text: {} chars → {} tokens", long_text.len(), long_tokens.len());

    // Test different prompt lengths
    let test_cases: Vec<(&str, usize)> = vec![
        ("Short (40 tokens - baseline)", 0),
        ("Medium (~200 tokens)", 200),
        ("Long (~500 tokens)", 500),
    ];

    for (label, extra_tokens) in &test_cases {
        // Build prompt with padding
        let user_msg = if *extra_tokens == 0 {
            "What is the capital of France? Answer in one word.".to_string()
        } else {
            // Repeat text to reach target token count, then ask question
            let mut text = String::new();
            let sentences: Vec<&str> = long_text.split(". ").collect();
            let mut tok_count = 0;
            for s in sentences.iter().cycle() {
                let chunk = format!("{}. ", s);
                let chunk_toks = tokenizer.encode(&chunk).len();
                if tok_count + chunk_toks > *extra_tokens { break; }
                text.push_str(&chunk);
                tok_count += chunk_toks;
            }
            format!("Here is some background: {}\n\nBased on the above, what is the capital of France? Answer in one word.", text)
        };

        let messages = vec![
            ChatMessage::system("You are a helpful assistant."),
            ChatMessage::user(&user_msg),
        ];
        let prompt_ids = tokenizer.apply_chat_template(&messages, true, Some(false));
        let prompt_len = prompt_ids.len();

        println!("\n=== {} ===", label);
        println!("Prompt: {} tokens", prompt_len);

        let config = GenerateConfig { max_new_tokens: 5, stop_on_eos: true, ..Default::default() };

        let t0 = Instant::now();
        let result = generate_cached(&weights, &tokenizer, prompt_ids, &config, &gpu);
        let elapsed = t0.elapsed();

        match result {
            Ok(ids) => {
                let text = tokenizer.decode(&ids);
                let prefill_ms = elapsed.as_millis();
                println!("Generated: {:?} ({} tokens)", text, ids.len());
                println!("Total time: {}ms ({:.1} ms/prompt_token)",
                    prefill_ms, prefill_ms as f64 / prompt_len as f64);

                // For all cases, answer should mention Paris
                assert!(
                    text.to_lowercase().contains("paris"),
                    "{}: Expected 'Paris', got {:?}", label, text,
                );
                println!("✅ Correct");
            }
            Err(e) => {
                println!("❌ FAILED: {}", e);
                panic!("{}: generation failed: {}", label, e);
            }
        }
    }

    println!("\n*** PASS *** All long context tests passed");
}

#[cfg(test)]
mod __laiath_dump { laiath_test_meta::dump_meta_test!(); }
