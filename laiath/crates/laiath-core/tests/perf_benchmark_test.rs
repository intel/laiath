// Copyright (C) 2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0

//! Performance benchmark: measures prefill and decode timing.
//!
//! Reports:
//!   - Weight preload time
//!   - Prefill latency (prompt → first token)
//!   - Decode latency (per token, average over N tokens)
//!   - Total generation time
//!   - Tokens per second
//!
//! Run:
//!   export PATH="/c/Program Files (x86)/Intel/oneAPI/compiler/latest/bin:$PATH"
//!   cargo test -p laiath-core --features sycl --test perf_benchmark_test -- --nocapture --test-threads=1

#![cfg(feature = "sycl")]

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
fn test_perf_benchmark() {
    use laiath_core::model::gguf::GgufFile;
    use laiath_core::model::tokenizer::{Tokenizer, ChatMessage};
    use laiath_core::model::weights::ModelWeights;
    use laiath_core::model::generate::{GenerateConfig, argmax};
    use laiath_core::model::forward::int4::{prefill, decode_step};
    use laiath_core::cache::Session;
    use laiath_kernels::gpu::GpuDevice;
    use std::time::Instant;

    let gguf = GgufFile::open(&gguf_path()).expect("GGUF open");
    let tokenizer = Tokenizer::from_gguf(&gguf).expect("tokenizer");
    let gpu = GpuDevice::init().expect("GPU init");
    println!("Device: {}", gpu.device_name());

    // --- Weight loading ---
    let t0 = Instant::now();
    let mut weights = ModelWeights::load_global(&gguf, &gpu).expect("load_global");
    let global_load_ms = t0.elapsed().as_millis();

    let t0 = Instant::now();
    weights.preload_weights().expect("preload_weights");
    let preload_ms = t0.elapsed().as_millis();

    // --- Prompt ---
    let messages = vec![
        ChatMessage::system("You are a helpful assistant."),
        ChatMessage::user("What is the capital of France? Answer in one word."),
    ];
    let prompt_ids = tokenizer.apply_chat_template(&messages, true, Some(false));
    let prompt_len = prompt_ids.len();

    // --- Prefill ---
    let max_tokens = 10;
    let mut session = Session::new(
        &weights.layer_types,
        weights.n_kv_heads,
        weights.head_dim,
        prompt_len + max_tokens + 16,
        weights.config.gdn_geometry(),
    );

    let t0 = Instant::now();
    let prefill_result = prefill(&weights, &prompt_ids, &mut session, &gpu)
        .expect("prefill");
    let prefill_ms = t0.elapsed().as_millis();
    let first_token = argmax(&prefill_result.logits);

    // --- Decode loop ---
    let mut generated = vec![first_token];
    let mut decode_times_ms = Vec::new();

    for _ in 1..max_tokens {
        let last = *generated.last().unwrap();
        if last == tokenizer.eos_token_id { break; }

        let t0 = Instant::now();
        let result = decode_step(&weights, last, &mut session, &gpu, None, None)
            .expect("decode_step");
        let decode_ms = t0.elapsed().as_millis();
        decode_times_ms.push(decode_ms);

        let next_id = argmax(&result.logits);
        generated.push(next_id);
    }

    let generated_text = tokenizer.decode(&generated);

    // --- Report ---
    let total_decode_ms: u128 = decode_times_ms.iter().sum();
    let avg_decode_ms = if decode_times_ms.is_empty() { 0 }
        else { total_decode_ms / decode_times_ms.len() as u128 };
    let total_gen_ms = prefill_ms + total_decode_ms;
    let total_tokens = generated.len();
    let tokens_per_sec = if total_gen_ms > 0 {
        (total_tokens as f64) / (total_gen_ms as f64 / 1000.0)
    } else { 0.0 };

    println!("\n========================================");
    println!("  LAIATH Performance Benchmark");
    println!("========================================");
    println!("Device:          {}", gpu.device_name());
    println!("Model:           Qwen3.5-35B-A3B Q4_K_M");
    println!("Prompt:          {} tokens", prompt_len);
    println!("Generated:       {} tokens → {:?}", total_tokens, generated_text);
    println!("----------------------------------------");
    println!("Global load:     {} ms", global_load_ms);
    println!("Weight preload:  {} ms ({:.1} GB)", preload_ms, 20.5);
    println!("Prefill:         {} ms ({} tokens → {:.1} ms/token)",
        prefill_ms, prompt_len, prefill_ms as f64 / prompt_len as f64);
    println!("Decode steps:    {}", decode_times_ms.len());
    for (i, &ms) in decode_times_ms.iter().enumerate() {
        println!("  step {}: {} ms", i + 1, ms);
    }
    println!("Avg decode:      {} ms/token", avg_decode_ms);
    println!("Total gen:       {} ms", total_gen_ms);
    println!("Throughput:      {:.2} tokens/s", tokens_per_sec);
    println!("========================================\n");

    // Sanity check: generated something reasonable
    assert!(total_tokens >= 1, "No tokens generated");
    assert!(prefill_ms > 0, "Prefill too fast (likely broken)");

    println!("*** PASS *** Performance benchmark complete");
}

#[cfg(test)]
mod __laiath_dump { laiath_test_meta::dump_meta_test!(); }
