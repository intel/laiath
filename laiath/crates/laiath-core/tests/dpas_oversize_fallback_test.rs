// Copyright (C) 2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0

//! E2E regression test for the DPAS > 256 token fallback path.
//!
//! BUG HISTORY 2026-04-22: the DPAS prefill kernel's on-register
//! `scores[]`/`attn_w[]` buffers silently overflowed when seq_k > 256,
//! producing NaN for the first 4 M-tiles (tokens 0..31). Any tool-call
//! request with a realistic `tools` array exceeded this boundary (e.g.
//! scenario 02 tokenizes to 289 ids), degenerating the model into a
//! `5555…` loop. The fix in `layers::attention::fa_forward` narrowed
//! the DPAS dispatch condition from `seq_len >= 64` to
//! `(64..=256).contains(&seq_len)`, routing oversized prompts to the
//! SLM kernel (which handles up to MAX_SEQ_LEN=4096 correctly).
//!
//! This test exercises the Rust dispatcher end-to-end: it builds a
//! prompt that tokenizes to > 256 ids, runs a real forward pass, and
//! asserts the generated output is neither NaN-contaminated nor a
//! degenerate single-character loop (the pre-fix symptom). Without the
//! dispatcher guard this test would reproduce the `5555…` regression.
//!
//! Complements the cheaper kernel-direct tests in
//! `laiath-kernels/tests/gpu_attention_test.rs`:
//!   - `test_gpu_gqa_attention_prefill_dpas_rejects_seq_k_over_256`
//!   - `test_gpu_gqa_attention_slm_handles_seq_k_over_256`
//!
//! Run:
//!   export PATH="/c/Program Files (x86)/Intel/oneAPI/compiler/latest/bin:$PATH"
//!   cargo test -p laiath-core --features sycl --release \
//!     --test dpas_oversize_fallback_test -- --nocapture --test-threads=1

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
fn test_dpas_oversize_fallback_produces_sane_output() {
    use laiath_core::model::generate::{generate_cached, GenerateConfig};
    use laiath_core::model::gguf::GgufFile;
    use laiath_core::model::tokenizer::{ChatMessage, Tokenizer};
    use laiath_core::model::weights::ModelWeights;
    use laiath_kernels::gpu::GpuDevice;

    let gguf = GgufFile::open(laiath_test_meta::model_path(GGUF_PATH)).expect("GGUF open");
    let tokenizer = Tokenizer::from_gguf(&gguf).expect("tokenizer");
    let gpu = GpuDevice::init().expect("GPU init");

    // A long multi-paragraph prompt designed to tokenize above 256 ids.
    // Empirically around 400-500 tokens on Qwen3.5 BPE — well into the
    // DPAS_MAX_SEQ=256 fallback band that used to corrupt.
    let oversize_prompt = "\
You are helping me review a long passage. Below is text from a travel guide, \
followed by a single-word question that has a clear answer anywhere in the \
passage. Answer in exactly one word.\n\n\
Paragraph 1: Paris is the capital and most populous city of France. \
Situated on the River Seine in the north of France, at the heart of the \
Île-de-France region, Paris is a major European city and a global centre \
for art, fashion, gastronomy, and culture. Its 19th-century cityscape \
is crossed by wide boulevards and the River Seine.\n\n\
Paragraph 2: Beyond landmarks such as the Eiffel Tower and the 12th-century \
Gothic Notre-Dame cathedral, the city is known for its cafe culture and \
designer boutiques along the Rue du Faubourg Saint-Honoré. The Louvre, \
a former royal palace, is the world's largest art museum and houses the \
Mona Lisa.\n\n\
Paragraph 3: The Paris region had an estimated GDP of over 700 billion \
euros in recent years, making it one of the wealthiest regions in Europe. \
The city's economy is dominated by services, tourism, and fashion. Paris \
is home to the headquarters of numerous multinational companies and \
international organisations, including UNESCO and the OECD.\n\n\
Question: Based on the paragraphs above, what is the capital of France? \
Answer in exactly one word.";

    let messages = vec![
        ChatMessage::system("You are a precise geography assistant."),
        ChatMessage::user(oversize_prompt),
    ];
    let prompt_ids = tokenizer.apply_chat_template(&messages, true, Some(false));
    let seq_len = prompt_ids.len();

    println!("=== DPAS Oversize Fallback E2E ===");
    println!("Prompt length: {seq_len} tokens");
    println!("DPAS_MAX_SEQ: 256  →  oversize fallback active: {}", seq_len > 256);
    assert!(
        seq_len > 256,
        "Regression-test prompt must tokenize above 256 (DPAS_MAX_SEQ). Got {seq_len}. \
         Edit the prompt to be longer, or this test no longer covers the fallback path."
    );

    let mut weights = ModelWeights::load_global(&gguf, &gpu).expect("load_global");
    weights.preload_weights().expect("preload_weights");
    weights.cache_all_layers(&gpu).expect("cache_all_layers");

    let config = GenerateConfig { max_new_tokens: 15, stop_on_eos: true, ..Default::default() };
    let generated_ids =
        generate_cached(&weights, &tokenizer, prompt_ids.clone(), &config, &gpu)
            .expect("generate_cached");
    let generated_text = tokenizer.decode(&generated_ids);

    println!("Generated: {} tokens", generated_ids.len());
    println!("Output:    {:?}", generated_text);

    // --- Sanity invariants (the anti-regression checks) ---
    // 1. Produced at least one token.
    assert!(
        !generated_ids.is_empty(),
        "Forward pass produced zero output tokens — the generator likely hit a NaN/error \
         path before sampling. Inspect `fa_forward` dispatch for regressions."
    );

    // 2. Decoded text is non-empty and not a single-character loop.
    //    Pre-fix, scenario 02 emitted 256 copies of '5' or '!'. Any such
    //    single-byte dominance over the decoded output signals the bug is
    //    back.
    let trimmed = generated_text.trim();
    assert!(!trimmed.is_empty(), "Generated text is empty after trim: {generated_text:?}");
    let distinct_chars: std::collections::HashSet<char> = trimmed.chars().collect();
    assert!(
        distinct_chars.len() > 1 || trimmed.chars().count() == 1,
        "Generated text is a degenerate single-character loop ({} copies of {:?}) — \
         the DPAS > 256 NaN bug has regressed. Check `fa_forward` in \
         `laiath-core::model::layers::attention` for the `(64..=256)` dispatch guard.",
        trimmed.chars().count(),
        trimmed.chars().next().unwrap()
    );

    // 3. Semantic weak-check: answer should mention Paris (the passage
    //    says so ten times). This is a soft signal that the model's
    //    hidden-state chain survived intact through 40 layers, not just
    //    that it avoided outright NaN.
    assert!(
        generated_text.to_lowercase().contains("paris"),
        "Expected generated answer to contain 'Paris' (the passage names it explicitly). \
         Got: {generated_text:?}. If tokens look random, the FA SLM-fallback path is \
         producing numerically wrong output — compare against HF reference via \
         `scripts/compare_layer_hidden.py`."
    );

    println!("*** PASS *** DPAS oversize fallback produced sane output for seq_len={seq_len}");
}

#[cfg(test)]
mod __laiath_dump { laiath_test_meta::dump_meta_test!(); }
