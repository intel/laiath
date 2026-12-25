// Copyright (C) 2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0

//! 30 E2E tests: 10 single-turn + 10 multi-turn + 10 thinking.
//! Uses the optimized decode path (GpuSessionCache) to verify correctness.
//!
//! Run:
//!   export PATH="/c/Program Files (x86)/Intel/oneAPI/compiler/latest/bin:$PATH"
//!   cargo test -p laiath-core --features sycl --test e2e_30_test -- --nocapture --test-threads=1

#![cfg(feature = "sycl")]

const DEFAULT_GGUF_PATH: &str = "Qwen3.5-35B-A3B-GGUF/Qwen3.5-35B-A3B-Q4_K_M.gguf";

fn gguf_path() -> String {
    std::env::var("LAIATH_TEST_GGUF").unwrap_or_else(|_| laiath_test_meta::model_path_str(DEFAULT_GGUF_PATH))
}

use laiath_core::model::gguf::GgufFile;
use laiath_core::model::tokenizer::{Tokenizer, ChatMessage};
use laiath_core::model::weights::ModelWeights;
use laiath_core::model::forward::int4::{prefill_with_cache, decode_step, GpuSessionCache};
use laiath_core::model::generate::argmax;
use laiath_core::cache::Session;
use laiath_kernels::gpu::GpuDevice;

/// Run a single conversation and return generated text.
fn run_conversation(
    messages: &[ChatMessage],
    weights: &ModelWeights,
    tokenizer: &Tokenizer,
    gpu: &GpuDevice,
    max_tokens: usize,
    enable_thinking: bool,
) -> String {
    let prompt_ids = tokenizer.apply_chat_template(messages, true, Some(enable_thinking));
    let max_ctx = prompt_ids.len() + max_tokens + 16;
    let mut session = Session::new(&weights.layer_types, weights.n_kv_heads, weights.head_dim, max_ctx, weights.config.gdn_geometry());

    // The paged cache is built BEFORE prefill and owns blocks for the prompt:
    // `from_session_standalone` uploads only GDN state (not host FA K/V) and
    // leaves the block table empty (session_cache.rs:1328-1333), so a
    // session-only prefill followed by paged decode would read/write
    // unallocated blocks.
    let mut gpu_cache = GpuSessionCache::from_session_standalone(&session, weights, gpu).expect("gpu_cache");
    gpu_cache.ensure_paged_block_capacity_self(prompt_ids.len() - 1).expect("paged blocks (prompt)");
    let prefill_result = prefill_with_cache(
        weights, &prompt_ids, &mut session, gpu, Some(&mut gpu_cache), Vec::new(), &mut Vec::new(),
    ).expect("prefill");

    let eos = tokenizer.eos_token_id;
    let think_end_id = tokenizer.token_id("</think>");
    let mut seen_think_end = !enable_thinking;

    let mut logits = prefill_result.logits;
    if !seen_think_end { logits[eos as usize] = f32::NEG_INFINITY; }
    let first = argmax(&logits);

    let mut generated = vec![first];
    if Some(first) == think_end_id { seen_think_end = true; }

    if first != eos || !seen_think_end {
        for _ in 1..max_tokens {
            let last = *generated.last().unwrap();
            gpu_cache.ensure_paged_block_capacity_self(session.pos).expect("paged blocks (decode)");
            let result = decode_step(weights, last, &mut session, gpu, Some(&mut gpu_cache), None)
                .expect("decode_step");
            let mut logits = result.logits;
            if !seen_think_end { logits[eos as usize] = f32::NEG_INFINITY; }
            let next = argmax(&logits);
            generated.push(next);
            if Some(next) == think_end_id { seen_think_end = true; }
            if next == eos && seen_think_end { break; }
        }
    }

    gpu_cache.sync_to_session(&mut session, weights).expect("sync");

    let display: Vec<u32> = generated.iter().copied()
        .filter(|&id| id != eos)
        .collect();
    tokenizer.decode(&display)
}

/// Check if answer contains expected keyword (case-insensitive)
fn contains_ci(text: &str, keyword: &str) -> bool {
    text.to_lowercase().contains(&keyword.to_lowercase())
}

// ============================================================================
// Single-turn tests (10)
// ============================================================================

struct SingleTurnTest {
    question: &'static str,
    expected: &'static [&'static str], // any of these keywords must appear
}

const SINGLE_TURN_TESTS: &[SingleTurnTest] = &[
    SingleTurnTest { question: "What is the capital of France? Answer in one word.", expected: &["Paris"] },
    SingleTurnTest { question: "What is the largest planet in our solar system? Answer in one word.", expected: &["Jupiter"] },
    SingleTurnTest { question: "Who wrote \"Romeo and Juliet\"? Answer in one word.", expected: &["Shakespeare"] },
    SingleTurnTest { question: "What language is spoken in Brazil? Answer in one word.", expected: &["Portuguese"] },
    SingleTurnTest { question: "What is H2O commonly known as? Answer in one word.", expected: &["Water", "water"] },
    SingleTurnTest { question: "How many legs does a spider have? Answer with just the number.", expected: &["8"] },
    SingleTurnTest { question: "What is the opposite of \"hot\"? Answer in one word.", expected: &["Cold", "cold"] },
    SingleTurnTest { question: "What color do you get when you mix red and blue? Answer in one word.", expected: &["Purple", "purple"] },
    SingleTurnTest { question: "Translate \"hello world\" to Chinese.", expected: &["你好", "世界"] },
    SingleTurnTest { question: "What is 2 + 3? Answer with just the number.", expected: &["5"] },
];

#[laiath_test_macros::laiath_test(
    wl="WL-04", suite="Nightly", tier="T3", status="active", needs_gpu="inference",
    model="qwen3.5-moe", feature="none", exe="none", api="none",
    judgment="structural",
)]
#[test]
fn test_e2e_single_turn_10() {
    let gguf = GgufFile::open(&gguf_path()).expect("GGUF open");
    let tokenizer = Tokenizer::from_gguf(&gguf).expect("tokenizer");
    let gpu = GpuDevice::init().expect("GPU init");
    let weights = ModelWeights::load(&gguf, &gpu).expect("load");

    let mut passed = 0;
    let mut failed_tests = Vec::new();

    for (i, test) in SINGLE_TURN_TESTS.iter().enumerate() {
        let messages = vec![
            ChatMessage::system("You are a helpful assistant."),
            ChatMessage::user(test.question),
        ];
        let answer = run_conversation(&messages, &weights, &tokenizer, &gpu, 20, false);
        let ok = test.expected.iter().any(|kw| contains_ci(&answer, kw));
        if ok {
            passed += 1;
            eprintln!("[PASS] Single {}: {:?} → {:?}", i + 1, test.question, answer.trim());
        } else {
            failed_tests.push(format!("Single {}: expected {:?}, got {:?}", i + 1, test.expected, answer.trim()));
            eprintln!("[FAIL] Single {}: expected {:?}, got {:?}", i + 1, test.expected, answer.trim());
        }
    }

    eprintln!("\nSingle-turn: {}/{} passed", passed, SINGLE_TURN_TESTS.len());
    assert!(failed_tests.is_empty(), "Failed tests:\n{}", failed_tests.join("\n"));
}

// ============================================================================
// Multi-turn tests (10)
// ============================================================================

struct MultiTurnTest {
    name: &'static str,
    turns: &'static [&'static str],
    expected_in_last: &'static [&'static str],
}

const MULTI_TURN_TESTS: &[MultiTurnTest] = &[
    MultiTurnTest { name: "Name Memory", turns: &["My name is Alice.", "What is my name?"], expected_in_last: &["Alice"] },
    MultiTurnTest { name: "Pet Names", turns: &["I have a cat named Luna.", "I also have a dog named Max.", "What are my pets' names?"], expected_in_last: &["Luna", "Max"] },
    MultiTurnTest { name: "Number Memory", turns: &["Remember the number 42.", "What number did I ask you to remember?"], expected_in_last: &["42"] },
    MultiTurnTest { name: "Follow-up", turns: &["What is the capital of Japan?", "What language do they speak there?"], expected_in_last: &["Japanese"] },
    MultiTurnTest { name: "Math Chain", turns: &["What is 10 + 5?", "Now double that result."], expected_in_last: &["30"] },
    MultiTurnTest { name: "Correction", turns: &["My country's capital is Vienna.", "What is the capital of my country?"], expected_in_last: &["Vienna"] },
    MultiTurnTest { name: "Language Switch", turns: &["Reply to me in Chinese from now on.", "What is water?"], expected_in_last: &["水"] },
    MultiTurnTest { name: "Color", turns: &["What color is the sky?", "And what color is grass?"], expected_in_last: &["green", "Green"] },
    MultiTurnTest { name: "Capital Chain", turns: &["What is the capital of France?", "And what about Germany?"], expected_in_last: &["Berlin"] },
    MultiTurnTest { name: "Simple Math", turns: &["What is 7 * 8?"], expected_in_last: &["56"] },
];

#[laiath_test_macros::laiath_test(
    wl="WL-04", suite="Nightly", tier="T3", status="active", needs_gpu="inference",
    model="qwen3.5-moe", feature="none", exe="none", api="none",
    judgment="structural",
)]
#[test]
fn test_e2e_multi_turn_10() {
    let gguf = GgufFile::open(&gguf_path()).expect("GGUF open");
    let tokenizer = Tokenizer::from_gguf(&gguf).expect("tokenizer");
    let gpu = GpuDevice::init().expect("GPU init");
    let weights = ModelWeights::load(&gguf, &gpu).expect("load");

    let mut passed = 0;
    let mut failed_tests = Vec::new();

    for (i, test) in MULTI_TURN_TESTS.iter().enumerate() {
        // Build multi-turn messages
        let mut messages = vec![ChatMessage::system("You are a helpful assistant.")];
        let mut last_answer = String::new();
        for (t, turn) in test.turns.iter().enumerate() {
            messages.push(ChatMessage::user(*turn));
            last_answer = run_conversation(&messages, &weights, &tokenizer, &gpu, 40, false);
            messages.push(ChatMessage::assistant(&last_answer));
        }

        let ok = test.expected_in_last.iter().all(|kw| contains_ci(&last_answer, kw));
        if ok {
            passed += 1;
            eprintln!("[PASS] Multi {}: {} → {:?}", i + 1, test.name, last_answer.trim());
        } else {
            failed_tests.push(format!("Multi {} ({}): expected {:?}, got {:?}", i + 1, test.name, test.expected_in_last, last_answer.trim()));
            eprintln!("[FAIL] Multi {} ({}): expected {:?}, got {:?}", i + 1, test.name, test.expected_in_last, last_answer.trim());
        }
    }

    eprintln!("\nMulti-turn: {}/{} passed", passed, MULTI_TURN_TESTS.len());
    assert!(failed_tests.is_empty(), "Failed tests:\n{}", failed_tests.join("\n"));
}

// ============================================================================
// Thinking tests (10)
// ============================================================================

struct ThinkingTest {
    question: &'static str,
    expected: &'static [&'static str],
}

const THINKING_TESTS: &[ThinkingTest] = &[
    ThinkingTest { question: "A farmer has 17 sheep. All but 9 run away. How many are left?", expected: &["9"] },
    ThinkingTest { question: "If it takes 5 machines 5 minutes to make 5 widgets, how long would it take 100 machines to make 100 widgets?", expected: &["5"] },
    ThinkingTest { question: "A bat and a ball cost $1.10 together. The bat costs $1 more than the ball. How much does the ball cost?", expected: &["0.05", "5 cent"] },
    ThinkingTest { question: "If you overtake the person in 2nd place in a race, what place are you in?", expected: &["2nd", "second"] },
    ThinkingTest { question: "Tom is taller than Jane. Jane is taller than Mary. Who is the shortest?", expected: &["Mary"] },
    ThinkingTest { question: "What comes next: 2, 6, 12, 20, 30, ?", expected: &["42"] },
    ThinkingTest { question: "What is 15 * 17?", expected: &["255"] },
    ThinkingTest { question: "If I have 3 apples and give away 1, how many do I have?", expected: &["2"] },
    ThinkingTest { question: "How many times does the letter 'e' appear in the word 'Mercedes'?", expected: &["3"] },
    ThinkingTest { question: "What is 2 + 3?", expected: &["5"] },
];

#[laiath_test_macros::laiath_test(
    wl="WL-04", suite="Nightly", tier="T3", status="active", needs_gpu="inference",
    model="qwen3.5-moe", feature="none", exe="none", api="none",
    judgment="structural",
)]
#[test]
fn test_e2e_thinking_10() {
    let gguf = GgufFile::open(&gguf_path()).expect("GGUF open");
    let tokenizer = Tokenizer::from_gguf(&gguf).expect("tokenizer");
    let gpu = GpuDevice::init().expect("GPU init");
    let weights = ModelWeights::load(&gguf, &gpu).expect("load");

    let mut passed = 0;
    let mut failed_tests = Vec::new();

    for (i, test) in THINKING_TESTS.iter().enumerate() {
        let messages = vec![
            ChatMessage::system("You are a helpful assistant."),
            ChatMessage::user(test.question),
        ];
        let answer = run_conversation(&messages, &weights, &tokenizer, &gpu, 300, true);

        // Strip thinking tags from answer
        let visible = if let Some(pos) = answer.find("</think>") {
            answer[pos + 8..].trim().to_string()
        } else {
            answer.clone()
        };

        let ok = test.expected.iter().any(|kw| contains_ci(&visible, kw));
        if ok {
            passed += 1;
            eprintln!("[PASS] Think {}: {:?}", i + 1, visible.chars().take(80).collect::<String>());
        } else {
            failed_tests.push(format!("Think {}: expected {:?}, got {:?}", i + 1, test.expected, visible.chars().take(100).collect::<String>()));
            eprintln!("[FAIL] Think {}: expected {:?}, got {:?}", i + 1, test.expected, visible.chars().take(100).collect::<String>());
        }
    }

    eprintln!("\nThinking: {}/{} passed", passed, THINKING_TESTS.len());
    assert!(failed_tests.is_empty(), "Failed tests:\n{}", failed_tests.join("\n"));
}

#[cfg(test)]
mod __laiath_dump { laiath_test_meta::dump_meta_test!(); }
