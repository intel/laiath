// Copyright (C) 2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0

//! Multi-turn corruption regression test.
//!
//! Reproduces the bug where turn 3+ of a multi-turn conversation generates all
//! exclamation marks ("!!!!..."). Mimics the exact laiath-bench code path:
//! full-load weights, fresh Session per turn, GpuSessionCache for decode.
//!
//! The test runs 3 turns of "who are you" and asserts that turn 3's output is
//! coherent (not degenerate "!" tokens).
//!
//! Run:
//!   export PATH="/c/Program Files (x86)/Intel/oneAPI/compiler/latest/bin:$PATH"
//!   cargo test -p laiath-core --features sycl --release \
//!     --test multiturn_corruption_test -- --nocapture --test-threads=1

#![cfg(feature = "sycl")]

use std::env;

fn gguf_path() -> String {
    env::var("LAIATH_TEST_GGUF").unwrap_or_else(|_|
        laiath_test_meta::model_path_str("Qwen3.5-35B-A3B-GGUF/Qwen3.5-35B-A3B-Q4_K_M.gguf")
    )
}

/// Run N turns of the same prompt through the exact laiath-bench code path.
/// Returns generated text per turn and logits[0] of each first decode step.
fn run_multi_turn(
    n_turns: usize,
    user_msg: &str,
    max_tokens: usize,
    enable_thinking: bool,
) -> Vec<(String, Vec<u32>)> {
    use laiath_core::model::gguf::GgufFile;
    use laiath_core::model::tokenizer::{Tokenizer, ChatMessage};
    use laiath_core::model::weights::ModelWeights;
    use laiath_core::model::generate::argmax;
    use laiath_core::model::forward::int4::{prefill_with_cache, decode_step, GpuSessionCache};
    use laiath_core::cache::Session;
    use laiath_kernels::gpu::GpuDevice;

    let path = gguf_path();
    let gguf = GgufFile::open(&path).expect("GGUF open");
    let tokenizer = Tokenizer::from_gguf(&gguf).expect("tokenizer");
    let gpu = GpuDevice::init().expect("GPU init");

    let mut weights = ModelWeights::load(&gguf, &gpu).expect("load");
    weights.convert_layers_q8_to_soa(&gpu).expect("SOA convert");

    let system = "You are a helpful assistant.";
    let mut messages: Vec<ChatMessage> = vec![ChatMessage::system(system)];
    let mut results = Vec::new();

    for turn in 0..n_turns {
        messages.push(ChatMessage::user(user_msg));

        let prompt_ids = tokenizer.apply_chat_template(&messages, true, Some(enable_thinking));
        let prompt_len = prompt_ids.len();
        eprintln!("[Turn {}] prompt_len={}", turn + 1, prompt_len);

        let max_ctx = prompt_len + max_tokens + 16;
        let mut session = Session::new(
            &weights.layer_types,
            weights.n_kv_heads,
            weights.head_dim,
            max_ctx,
            weights.config.gdn_geometry(),
        );

        // The paged cache is built BEFORE prefill and owns blocks for the
        // prompt: `from_session_standalone` uploads only GDN state (not host
        // FA K/V) and leaves the block table empty (session_cache.rs:1328-1333).
        let mut gpu_cache = GpuSessionCache::from_session_standalone(&session, &weights, &gpu)
            .expect("gpu_cache");
        gpu_cache.ensure_paged_block_capacity_self(prompt_len - 1).expect("paged blocks (prompt)");
        let prefill_result = prefill_with_cache(
            &weights, &prompt_ids, &mut session, &gpu, Some(&mut gpu_cache), Vec::new(), &mut Vec::new(),
        ).expect("prefill");

        let mut logits = prefill_result.logits;
        let first_token = argmax(&logits);
        let mut generated = vec![first_token];

        let eos = tokenizer.eos_token_id;

        if first_token != eos {
            for _step in 1..max_tokens {
                let last = *generated.last().unwrap();
                gpu_cache.ensure_paged_block_capacity_self(session.pos).expect("paged blocks (decode)");
                let result = decode_step(&weights, last, &mut session, &gpu, Some(&mut gpu_cache), None)
                    .expect("decode_step");
                logits = result.logits;
                let next_id = argmax(&logits);
                generated.push(next_id);
                if next_id == eos {
                    break;
                }
            }
        }

        // Check for NaN in logits from the last decode step
        let nan_count = logits.iter().filter(|v| v.is_nan()).count();
        let inf_count = logits.iter().filter(|v| v.is_infinite()).count();
        if nan_count > 0 || inf_count > 0 {
            eprintln!("[Turn {}] WARNING: logits contain {} NaN, {} Inf", turn + 1, nan_count, inf_count);
        }

        // Check for top-5 logits
        let mut indexed: Vec<(usize, f32)> = logits.iter().enumerate().map(|(i, &v)| (i, v)).collect();
        indexed.sort_by(|a, b| b.1.partial_cmp(&a.1).unwrap_or(std::cmp::Ordering::Equal));
        eprintln!("[Turn {}] top-5 logits: {:?}", turn + 1,
            indexed[..5].iter().map(|(i, v)| (i, format!("{:.2}", v))).collect::<Vec<_>>());

        // Sync back for multi-turn (even though session is dropped, test mirrors bench path)
        gpu_cache.sync_to_session(&mut session, &weights).expect("sync");

        let display_tokens: Vec<u32> = generated.iter()
            .copied()
            .filter(|&id| id != eos)
            .collect();
        let response = tokenizer.decode(&display_tokens);
        eprintln!("[Turn {}] generated {} tokens: {:?}", turn + 1, generated.len(),
            if response.len() > 100 { &response[..100] } else { &response });

        messages.push(ChatMessage::assistant(&response));
        results.push((response, generated));
    }

    results
}

#[laiath_test_macros::laiath_test(
    wl="WL-02", suite="Nightly", tier="T3", status="active", needs_gpu="inference",
    model="qwen3.5-moe", feature="M1-cache-l1", exe="none", api="none",
    judgment="deterministic-assert",
)]
#[test]
fn test_multiturn_3_turns_no_corruption() {
    let results = run_multi_turn(3, "who are you", 32, false);

    for (turn, (text, tokens)) in results.iter().enumerate() {
        // Check that the response is NOT all exclamation marks
        let excl_count = text.chars().filter(|&c| c == '!').count();
        let total_chars = text.len().max(1);
        let excl_ratio = excl_count as f64 / total_chars as f64;

        eprintln!("[Turn {}] excl_ratio={:.2} ({}/{})", turn + 1, excl_ratio, excl_count, total_chars);

        assert!(
            excl_ratio < 0.5,
            "Turn {} output is degenerate (>50% exclamation marks): {:?}",
            turn + 1, &text[..text.len().min(200)],
        );

        // Also check that token 0 doesn't dominate (token 0 = "!" in Qwen BPE, indicates NaN logits)
        let zero_count = tokens.iter().filter(|&&t| t == 0).count();
        assert!(
            zero_count < tokens.len() / 2,
            "Turn {} has >50% token-0 (NaN logits indicator): {} of {} tokens",
            turn + 1, zero_count, tokens.len(),
        );
    }

    eprintln!("\n*** PASS *** 3-turn multi-turn conversation is coherent");
}

#[laiath_test_macros::laiath_test(
    wl="WL-02", suite="Nightly", tier="T3", status="active", needs_gpu="inference",
    model="qwen3.5-moe", feature="M1-cache-l1", exe="none", api="none",
    judgment="deterministic-assert",
)]
#[test]
fn test_multiturn_single_turn_baseline() {
    // Sanity: single turn should always work
    let results = run_multi_turn(1, "What is the capital of France? Answer in one word.", 10, false);
    let (text, _) = &results[0];
    assert!(
        text.to_lowercase().contains("paris"),
        "Single-turn baseline failed: {:?}", text,
    );
    eprintln!("\n*** PASS *** Single-turn baseline produces 'Paris'");
}

#[laiath_test_macros::laiath_test(
    wl="WL-02", suite="Nightly", tier="T3", status="active", needs_gpu="inference",
    model="qwen3.5-moe", feature="M1-cache-l1", exe="none", api="none",
    judgment="deterministic-assert",
)]
#[test]
fn test_multiturn_5_turns_long_conversation() {
    // Stress: 5 turns of the same question. This builds up a large prompt.
    let results = run_multi_turn(5, "Tell me a joke", 32, false);

    for (turn, (text, tokens)) in results.iter().enumerate() {
        let excl_count = text.chars().filter(|&c| c == '!').count();
        let total_chars = text.len().max(1);
        let excl_ratio = excl_count as f64 / total_chars as f64;

        assert!(
            excl_ratio < 0.5,
            "Turn {} output is degenerate: {:?}",
            turn + 1, &text[..text.len().min(200)],
        );
    }

    eprintln!("\n*** PASS *** 5-turn conversation remains coherent");
}

/// Helper: run a prefill + short decode at a target token count.
/// Constructs a prompt of exactly `target_len` tokens by padding a base
/// message with repeated filler text. Asserts no NaN and coherent output.
#[cfg(feature = "sycl")]
fn run_dpas_tiling_test(
    weights: &laiath_core::model::weights::ModelWeights,
    tokenizer: &laiath_core::model::tokenizer::Tokenizer,
    gpu: &laiath_kernels::gpu::GpuDevice,
    target_len: usize,
) {
    use laiath_core::model::tokenizer::ChatMessage;
    use laiath_core::model::generate::argmax;
    use laiath_core::model::forward::int4::{prefill_with_cache, decode_step, GpuSessionCache};
    use laiath_core::cache::Session;

    let eos = tokenizer.eos_token_id;

    // Build a prompt that reaches at least target_len tokens.
    // Start with a base, then pad with repeated filler.
    let base_system = "You are a helpful assistant.";
    let base_user = "What is the capital of France?";
    let filler = " Please also explain the history of European geography, \
        including rivers, mountains, and trade routes.";

    let mut user_msg = base_user.to_string();
    loop {
        let msgs = vec![
            ChatMessage::system(base_system),
            ChatMessage::user(&user_msg),
        ];
        let ids = tokenizer.apply_chat_template(&msgs, true, Some(false));
        if ids.len() >= target_len {
            let prompt_ids = ids;
            let prompt_len = prompt_ids.len();
            eprintln!("[dpas_tiling_{}] actual prompt_len={}", target_len, prompt_len);
            assert!(prompt_len >= target_len,
                "Failed to reach target {}, got {}", target_len, prompt_len);

            let max_ctx = prompt_len + 32;
            let mut session = Session::new(
                &weights.layer_types, weights.n_kv_heads, weights.head_dim, max_ctx,
                weights.config.gdn_geometry(),
            );

            // Paged cache before prefill, blocks allocated (see run_multi_turn).
            let mut gc = GpuSessionCache::from_session_standalone(&session, weights, gpu).expect("gc");
            gc.ensure_paged_block_capacity_self(prompt_len - 1).expect("paged blocks (prompt)");
            let t0 = std::time::Instant::now();
            let res = prefill_with_cache(
                weights, &prompt_ids, &mut session, gpu, Some(&mut gc), Vec::new(), &mut Vec::new(),
            ).expect("prefill");
            let ms = t0.elapsed().as_millis();
            eprintln!("[dpas_tiling_{}] prefill {:.0}ms", target_len, ms as f64);

            // No NaN in logits
            let nan_count = res.logits.iter().filter(|v| v.is_nan()).count();
            assert_eq!(nan_count, 0,
                "[dpas_tiling_{}] prefill logits contain {} NaN", target_len, nan_count);

            // Decode 8 tokens to verify KV cache integrity
            let first = argmax(&res.logits);
            let mut generated = vec![first];
            if first != eos {
                for _ in 1..8 {
                    let last = *generated.last().unwrap();
                    gc.ensure_paged_block_capacity_self(session.pos).expect("paged blocks (decode)");
                    let r = decode_step(weights, last, &mut session, gpu, Some(&mut gc), None).expect("dec");
                    let nan_d = r.logits.iter().filter(|v| v.is_nan()).count();
                    assert_eq!(nan_d, 0,
                        "[dpas_tiling_{}] decode logits contain {} NaN at pos {}",
                        target_len, nan_d, session.pos);
                    let next = argmax(&r.logits);
                    generated.push(next);
                    if next == eos { break; }
                }
            }

            let resp = tokenizer.decode(
                &generated.iter().copied().filter(|&id| id != eos).collect::<Vec<_>>());
            eprintln!("[dpas_tiling_{}] generated {} tokens: {:?}",
                target_len, generated.len(), &resp[..resp.len().min(80)]);

            // Token 0 dominance = NaN logits
            let zero_count = generated.iter().filter(|&&t| t == 0).count();
            assert!(zero_count == 0,
                "[dpas_tiling_{}] token-0 (NaN indicator) found: {}/{}",
                target_len, zero_count, generated.len());

            eprintln!("[dpas_tiling_{}] PASS", target_len);
            return;
        }
        user_msg.push_str(filler);
    }
}

/// DPAS online softmax tiling: test at 300 tokens (just above old MAX_SEQ=256).
#[laiath_test_macros::laiath_test(
    wl="WL-02", suite="Nightly", tier="T3", status="active", needs_gpu="inference",
    model="qwen3.5-moe", feature="M1-cache-l1", exe="none", api="none",
    judgment="deterministic-assert",
)]
#[test]
fn test_dpas_tiling_300() {
    use laiath_core::model::gguf::GgufFile;
    use laiath_core::model::tokenizer::Tokenizer;
    use laiath_core::model::weights::ModelWeights;
    use laiath_kernels::gpu::GpuDevice;

    let gguf = GgufFile::open(&gguf_path()).expect("GGUF");
    let tok = Tokenizer::from_gguf(&gguf).expect("tok");
    let gpu = GpuDevice::init().expect("GPU");
    let mut w = ModelWeights::load(&gguf, &gpu).expect("load");
    w.convert_layers_q8_to_soa(&gpu).expect("SOA");

    run_dpas_tiling_test(&w, &tok, &gpu, 300);
    eprintln!("\n*** PASS *** DPAS tiling at 300 tokens");
}

/// DPAS online softmax tiling: test at 512 tokens (exercises many rescale iterations).
#[laiath_test_macros::laiath_test(
    wl="WL-02", suite="Nightly", tier="T3", status="active", needs_gpu="inference",
    model="qwen3.5-moe", feature="M1-cache-l1", exe="none", api="none",
    judgment="deterministic-assert",
)]
#[test]
fn test_dpas_tiling_512() {
    use laiath_core::model::gguf::GgufFile;
    use laiath_core::model::tokenizer::Tokenizer;
    use laiath_core::model::weights::ModelWeights;
    use laiath_kernels::gpu::GpuDevice;

    let gguf = GgufFile::open(&gguf_path()).expect("GGUF");
    let tok = Tokenizer::from_gguf(&gguf).expect("tok");
    let gpu = GpuDevice::init().expect("GPU");
    let mut w = ModelWeights::load(&gguf, &gpu).expect("load");
    w.convert_layers_q8_to_soa(&gpu).expect("SOA");

    run_dpas_tiling_test(&w, &tok, &gpu, 512);
    eprintln!("\n*** PASS *** DPAS tiling at 512 tokens");
}

/// DPAS online softmax tiling: test at 1024 tokens (stress test for rescale accumulation).
#[laiath_test_macros::laiath_test(
    wl="WL-02", suite="Nightly", tier="T3", status="active", needs_gpu="inference",
    model="qwen3.5-moe", feature="M1-cache-l1", exe="none", api="none",
    judgment="deterministic-assert",
)]
#[test]
fn test_dpas_tiling_1024() {
    use laiath_core::model::gguf::GgufFile;
    use laiath_core::model::tokenizer::Tokenizer;
    use laiath_core::model::weights::ModelWeights;
    use laiath_kernels::gpu::GpuDevice;

    let gguf = GgufFile::open(&gguf_path()).expect("GGUF");
    let tok = Tokenizer::from_gguf(&gguf).expect("tok");
    let gpu = GpuDevice::init().expect("GPU");
    let mut w = ModelWeights::load(&gguf, &gpu).expect("load");
    w.convert_layers_q8_to_soa(&gpu).expect("SOA");

    run_dpas_tiling_test(&w, &tok, &gpu, 1024);
    eprintln!("\n*** PASS *** DPAS tiling at 1024 tokens");
}

#[cfg(test)]
mod __laiath_dump { laiath_test_meta::dump_meta_test!(); }
