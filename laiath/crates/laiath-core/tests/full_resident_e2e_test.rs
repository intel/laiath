// Copyright (C) 2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0

//! E2E test with all 40 layers resident (25GB shared memory).
//! Tests multiple seq lengths to verify both scalar and DPAS attention paths.
//!
//! Run:
//!   export PATH="/c/Program Files (x86)/Intel/oneAPI/compiler/latest/bin:$PATH"
//!   cargo test -p laiath-core --features sycl --release --test full_resident_e2e_test -- --nocapture --test-threads=1

#![cfg(feature = "sycl")]

const DEFAULT_GGUF_PATH: &str = "Qwen3.5-35B-A3B-GGUF/Qwen3.5-35B-A3B-Q4_K_M.gguf";

fn gguf_path() -> String {
    std::env::var("LAIATH_TEST_GGUF").unwrap_or_else(|_| laiath_test_meta::model_path_str(DEFAULT_GGUF_PATH))
}

#[laiath_test_macros::laiath_test(
    wl="WL-04", suite="Nightly", tier="T3", status="active", needs_gpu="inference",
    model="qwen3.5-moe", feature="none", exe="none", api="none",
    judgment="structural",
)]
#[test]
fn test_full_resident_multi_seq() {
    use laiath_core::model::gguf::GgufFile;
    use laiath_core::model::tokenizer::{Tokenizer, ChatMessage};
    use laiath_core::model::weights::ModelWeights;
    use laiath_kernels::gpu::GpuDevice;
    use std::time::Instant;

    let gguf = GgufFile::open(&gguf_path()).expect("GGUF open");
    let tokenizer = Tokenizer::from_gguf(&gguf).expect("tokenizer");
    let gpu = GpuDevice::init().expect("GPU init");
    println!("Device: {}", gpu.device_name());
    println!("GPU Memory: {} MB", gpu.global_mem_size() / (1024 * 1024));

    // Load ALL 40 layers resident
    let t0 = Instant::now();
    let mut weights = ModelWeights::load_global(&gguf, &gpu).expect("load_global");
    weights.preload_weights().expect("preload_weights");
    weights.cache_all_layers(&gpu).expect("cache_all_layers");
    // Production weight layout: the engine's streamed-weights path is
    // load_global + preload + cache_all_layers + convert_layers_q8_to_soa
    // (laiath-engine-base lib.rs:784-798).
    weights.convert_layers_q8_to_soa(&gpu).expect("convert_layers_q8_to_soa");
    let load_time = t0.elapsed();
    println!("\nAll {} layers cached in {:.1}s", weights.n_layers, load_time.as_secs_f64());

    let config = laiath_core::model::generate::GenerateConfig { max_new_tokens: 10, stop_on_eos: true, ..Default::default() };

    // Test cases: different prompts -> different seq lengths
    let test_cases: Vec<(&str, Vec<ChatMessage>, &str)> = vec![
        // Short prompt (seq ~28, scalar attention path)
        ("short_28tok",
         vec![ChatMessage::user("What is the capital of France? One word.")],
         "paris"),

        // Medium prompt (seq ~40, scalar attention path)
        ("medium_40tok",
         vec![
            ChatMessage::system("You are a helpful assistant."),
            ChatMessage::user("What is the capital of France? Answer in one word."),
         ],
         "paris"),

        // Long prompt (seq ~71, DPAS attention path)
        ("long_71tok",
         vec![
            ChatMessage::system("You are a helpful and knowledgeable geography assistant. Answer questions accurately and concisely."),
            ChatMessage::user("I'm planning a trip to Europe. Can you tell me the capital cities of France, Germany, and Italy? Just list the capitals, one per line."),
         ],
         "paris"),

        // Very long prompt (seq ~168, DPAS attention path)
        ("vlong_168tok",
         vec![
            ChatMessage::system("You are a geography expert. Answer precisely and concisely."),
            ChatMessage::user("I'm writing an essay about European geography and need your help. \
Here is what I have so far: Europe is a continent with diverse cultures, \
languages, and histories. It contains approximately 44 countries, \
ranging from large nations like Russia and France to tiny states like \
Vatican City and Monaco. The European Union, founded in 1993, currently \
has 27 member states and uses the euro as its common currency in many \
of those nations. Major European capitals include London, Paris, Berlin, \
Rome, Madrid, and many others.\n\n\
Based on the above context, please answer: What is the capital of France? \
Answer in exactly one word."),
         ],
         "paris"),
    ];

    println!("\n{:<15} {:>6} {:>8} {:>10} {:>10} {:>12} {:>8}",
        "Test", "Tokens", "Path", "Prefill", "Decode", "Output", "Status");
    println!("{}", "-".repeat(75));

    let mut all_pass = true;
    for (name, messages, expected) in &test_cases {
        let prompt_ids = tokenizer.apply_chat_template(messages, true, Some(false));
        let seq_len = prompt_ids.len();
        let attn_path = if seq_len >= 64 { "DPAS" } else { "scalar" };

        let mut session = laiath_core::cache::Session::new(
            &weights.layer_types,
            weights.n_kv_heads,
            weights.head_dim,
            seq_len + 20,
            weights.config.gdn_geometry(),
        );

        let t0 = Instant::now();
        let prefill_result = laiath_core::model::forward::int4::prefill(
            &weights, &prompt_ids, &mut session, &gpu).expect("prefill");
        let prefill_ms = t0.elapsed().as_millis();

        let first_token = laiath_core::model::generate::argmax(&prefill_result.logits);
        let first_text = tokenizer.decode(&[first_token]);

        // One decode step
        let t0 = Instant::now();
        let _decode_result = laiath_core::model::forward::int4::decode_step(
            &weights, first_token, &mut session, &gpu, None, None).expect("decode");
        let decode_ms = t0.elapsed().as_millis();

        let pass = first_text.to_lowercase().contains(expected);
        let status = if pass { "PASS" } else { "FAIL" };
        if !pass { all_pass = false; }

        println!("{:<15} {:>6} {:>8} {:>8}ms {:>8}ms {:>12} {:>8}",
            name, seq_len, attn_path, prefill_ms, decode_ms,
            format!("{:?}", first_text.trim()), status);
        if !pass {
            let top5 = |logits: &[f32]| {
                let mut idx: Vec<usize> = (0..logits.len()).collect();
                idx.sort_by(|&a, &b| logits[b].partial_cmp(&logits[a]).unwrap_or(std::cmp::Ordering::Equal));
                idx.iter().take(5)
                    .map(|&i| (i, format!("{:.2}", logits[i]), tokenizer.decode(&[i as u32])))
                    .collect::<Vec<_>>()
            };
            println!("    first_token={first_token} text={first_text:?} top5={:?}", top5(&prefill_result.logits));
        }
    }

    println!("{}", "-".repeat(75));
    assert!(all_pass, "Some tests failed!");
    println!("\n*** ALL PASS *** Full resident E2E with scalar + DPAS paths verified");
}

#[cfg(test)]
mod __laiath_dump { laiath_test_meta::dump_meta_test!(); }
