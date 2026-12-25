// Copyright (C) 2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0

//! KV Cache correctness test: generate_cached must produce identical tokens as an
//! uncached greedy loop (full-sequence `forward::int4::forward` per token).
//!
//! This is the most critical correctness test for Phase 3.
//! Both paths should produce the exact same token sequence since they use
//! the same model weights and greedy (argmax) sampling.
//!
//! Run:
//!   export PATH="/c/Program Files (x86)/Intel/oneAPI/compiler/latest/bin:$PATH"
//!   cargo test -p laiath-core --features sycl --test kv_cache_correctness_test -- --nocapture --test-threads=1

#![cfg(feature = "sycl")]

// `laiath/crates/laiath-test-macros/docs/marker-vocabulary-spec.md` wl="ALL" rationale: feature-isolated unit tests for M1-cache-l1
// (`laiath/crates/laiath-test-macros/docs/canonical-workload-strategy.md` §P1 + `laiath/crates/laiath-test-macros/docs/marker-vocabulary-spec.md` §6.6 Case-B convention; feature= set per test).

const DEFAULT_GGUF_PATH: &str = "Qwen3.5-35B-A3B-GGUF/Qwen3.5-35B-A3B-Q4_K_M.gguf";

fn gguf_path() -> String {
    std::env::var("LAIATH_TEST_GGUF").unwrap_or_else(|_| laiath_test_meta::model_path_str(DEFAULT_GGUF_PATH))
}

#[laiath_test_macros::laiath_test(
    wl="ALL", suite="CI,Nightly", tier="T2", status="active", needs_gpu="inference",
    model="qwen3.5-moe", feature="M1-cache-l1", exe="none", api="none",
    judgment="deterministic-assert",
)]
#[test]
fn test_kv_cache_matches_uncached() {
    use laiath_core::model::gguf::GgufFile;
    use laiath_core::model::tokenizer::{Tokenizer, ChatMessage};
    use laiath_core::model::weights::ModelWeights;
    use laiath_core::model::generate::{argmax, generate_cached, GenerateConfig};
    use laiath_core::model::forward::int4::forward;
    use laiath_kernels::gpu::GpuDevice;

    let gguf = GgufFile::open(&gguf_path()).expect("GGUF open");
    let tokenizer = Tokenizer::from_gguf(&gguf).expect("tokenizer");
    let gpu = GpuDevice::init().expect("GPU init");
    println!("Device: {}", gpu.device_name());

    let messages = vec![
        ChatMessage::system("You are a helpful assistant."),
        ChatMessage::user("My name is Alice."),
    ];
    let prompt_ids = tokenizer.apply_chat_template(&messages, true, Some(false));
    println!("Prompt: {} tokens", prompt_ids.len());

    let mut weights = ModelWeights::load_global(&gguf, &gpu).expect("load_global");
    weights.preload_weights().expect("preload_weights");

    // Force 15 tokens without EOS stopping — to catch decode degradation.
    let config = GenerateConfig { max_new_tokens: 15, stop_on_eos: false, ..Default::default() };

    // --- Path A: uncached (Phase 2 O(n²) generate) ---
    // The library `generate()` loop was removed in 46b24f6ce; this is its
    // body verbatim: one full-sequence `forward` (no KV cache) per token.
    println!("\n=== Running uncached generate ===");
    let mut uncached_ids: Vec<u32> = Vec::new();
    let mut ids = prompt_ids.clone();
    for _ in 0..config.max_new_tokens {
        let result = forward(&weights, &ids, &gpu).expect("uncached forward");
        let next_id = argmax(&result.logits);
        uncached_ids.push(next_id);
        ids.push(next_id);
        if config.stop_on_eos && next_id == tokenizer.eos_token_id {
            break;
        }
    }
    let uncached_text = tokenizer.decode(&uncached_ids);
    println!("Uncached: {:?} → {:?}", uncached_ids, uncached_text);

    // --- Path B: cached (Phase 3 KV cache generate) ---
    println!("\n=== Running cached generate ===");
    let cached_ids = generate_cached(&weights, &tokenizer, prompt_ids, &config, &gpu)
        .expect("cached generate");
    let cached_text = tokenizer.decode(&cached_ids);
    println!("Cached:   {:?} → {:?}", cached_ids, cached_text);

    // --- Compare ---
    assert_eq!(
        uncached_ids, cached_ids,
        "Token sequences differ!\n  uncached: {:?}\n  cached:   {:?}",
        uncached_ids, cached_ids,
    );
    println!("\n*** PASS *** cached and uncached produce identical tokens: {:?}", cached_text);
}

#[cfg(test)]
mod __laiath_dump { laiath_test_meta::dump_meta_test!(); }
