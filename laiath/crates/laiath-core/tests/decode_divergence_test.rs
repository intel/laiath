// Copyright (C) 2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0

//! Decode divergence diagnostic: find the exact layer where decode_step diverges from forward.
//!
//! Runs both paths (uncached forward vs cached decode_step) to step 3 (first divergence),
//! dumps per-layer hidden states, and reports max error at each layer.
//!
//! Run:
//!   export PATH="/c/Program Files (x86)/Intel/oneAPI/compiler/latest/bin:$PATH"
//!   cargo test -p laiath-core --features sycl --test decode_divergence_test -- --nocapture --test-threads=1

#![cfg(feature = "sycl")]

// `laiath/crates/laiath-test-macros/docs/marker-vocabulary-spec.md` wl="ALL" rationale: feature-isolated unit tests for M3-batching
// (`laiath/crates/laiath-test-macros/docs/canonical-workload-strategy.md` §P1 + `laiath/crates/laiath-test-macros/docs/marker-vocabulary-spec.md` §6.6 Case-B convention; feature= set per test).

const DEFAULT_GGUF_PATH: &str = "Qwen3.5-35B-A3B-GGUF/Qwen3.5-35B-A3B-Q4_K_M.gguf";

fn gguf_path() -> String {
    std::env::var("LAIATH_TEST_GGUF").unwrap_or_else(|_| laiath_test_meta::model_path_str(DEFAULT_GGUF_PATH))
}

#[laiath_test_macros::laiath_test(
    wl="ALL", suite="CI,Nightly", tier="T2", status="active", needs_gpu="inference",
    model="qwen3.5-moe", feature="M3-batching", exe="none", api="none",
    judgment="deterministic-assert",
)]
#[test]
fn test_decode_divergence_layer_by_layer() {
    use laiath_core::model::gguf::GgufFile;
    use laiath_core::model::tokenizer::{Tokenizer, ChatMessage};
    use laiath_core::model::weights::ModelWeights;
    use laiath_core::model::generate::argmax;
    use laiath_core::model::forward::int4::{forward, prefill, decode_step};
    use laiath_core::cache::Session;
    use laiath_kernels::gpu::GpuDevice;

    let gguf = GgufFile::open(&gguf_path()).expect("GGUF open");
    let tokenizer = Tokenizer::from_gguf(&gguf).expect("tokenizer");
    let gpu = GpuDevice::init().expect("GPU init");

    let messages = vec![
        ChatMessage::system("You are a helpful assistant."),
        ChatMessage::user("My name is Alice."),
    ];
    let prompt_ids = tokenizer.apply_chat_template(&messages, true, Some(false));
    println!("Prompt: {} tokens", prompt_ids.len());

    let mut weights = ModelWeights::load_global(&gguf, &gpu).expect("load_global");
    weights.preload_weights().expect("preload_weights");

    // === Path A: Uncached (forward) — generate 3 tokens ===
    println!("\n=== Path A: Uncached forward ===");
    let mut ids_a = prompt_ids.clone();
    let mut generated_a = Vec::new();
    for step in 0..3 {
        let result = forward(&weights, &ids_a, &gpu).expect("forward");
        let next_id = argmax(&result.logits);
        let text = tokenizer.decode(&[next_id]);
        println!("  step={step} next_id={next_id} text={text:?}");
        generated_a.push(next_id);
        ids_a.push(next_id);
    }

    // Step 3: run forward with dump enabled
    println!("\n=== Path A: Step 3 with hidden dump ===");
    unsafe { std::env::set_var("LAIATH_DUMP_HIDDEN", concat!(env!("CARGO_MANIFEST_DIR"), "/../../../.laiath/tmp/laiath_debug_dump/uncached_step3")) };
    let result_a = forward(&weights, &ids_a, &gpu).expect("forward step3");
    let next_a = argmax(&result_a.logits);
    unsafe { std::env::remove_var("LAIATH_DUMP_HIDDEN") };
    println!("  step=3 next_id={next_a} text={:?}", tokenizer.decode(&[next_a]));

    // Also dump step 1 for comparison (right after prefill, should be very close)
    println!("\n=== Path A: Step 1 with hidden dump ===");
    let ids_a_step1: Vec<u32> = prompt_ids.iter().chain(&generated_a[..1]).copied().collect();
    unsafe { std::env::set_var("LAIATH_DUMP_HIDDEN", concat!(env!("CARGO_MANIFEST_DIR"), "/../../../.laiath/tmp/laiath_debug_dump/uncached_step1")) };
    let _ = forward(&weights, &ids_a_step1, &gpu).expect("forward step1");
    unsafe { std::env::remove_var("LAIATH_DUMP_HIDDEN") };

    // === Path B: Cached (prefill + decode_step) — generate 3 tokens ===
    println!("\n=== Path B: Cached decode ===");
    let max_ctx = prompt_ids.len() + 20;
    let mut session = Session::new(
        &weights.layer_types,
        weights.n_kv_heads,
        weights.head_dim,
        max_ctx,
        weights.config.gdn_geometry(),
    );

    let prefill_result = prefill(&weights, &prompt_ids, &mut session, &gpu).expect("prefill");
    let first = argmax(&prefill_result.logits);
    println!("  prefill first_token={first} text={:?}", tokenizer.decode(&[first]));

    let mut generated_b = vec![first];

    // Step 1 with dump
    unsafe { std::env::set_var("LAIATH_DUMP_DECODE", concat!(env!("CARGO_MANIFEST_DIR"), "/../../../.laiath/tmp/laiath_debug_dump/cached_step1")) };
    let result_step1 = decode_step(&weights, first, &mut session, &gpu, None, None).expect("decode_step 1");
    unsafe { std::env::remove_var("LAIATH_DUMP_DECODE") };
    let next1 = argmax(&result_step1.logits);
    println!("  step=1 next_id={next1} text={:?}", tokenizer.decode(&[next1]));
    generated_b.push(next1);

    // Step 2 without dump
    let result_step2 = decode_step(&weights, next1, &mut session, &gpu, None, None).expect("decode_step 2");
    let next2 = argmax(&result_step2.logits);
    println!("  step=2 next_id={next2} text={:?}", tokenizer.decode(&[next2]));
    generated_b.push(next2);

    // Step 3: run decode_step with dump enabled
    println!("\n=== Path B: Step 3 with hidden dump ===");
    unsafe { std::env::set_var("LAIATH_DUMP_DECODE", concat!(env!("CARGO_MANIFEST_DIR"), "/../../../.laiath/tmp/laiath_debug_dump/cached_step3")) };
    let last = *generated_b.last().unwrap();
    let result_b = decode_step(&weights, last, &mut session, &gpu, None, None).expect("decode_step step3");
    let next_b = argmax(&result_b.logits);
    unsafe { std::env::remove_var("LAIATH_DUMP_DECODE") };
    println!("  step=3 next_id={next_b} text={:?}", tokenizer.decode(&[next_b]));

    // === Compare per-layer hidden states at step 1 ===
    println!("\n=== Layer-by-layer comparison (step 1 — first decode) ===");
    compare_dumps(
        concat!(env!("CARGO_MANIFEST_DIR"), "/../../../.laiath/tmp/laiath_debug_dump/uncached_step1"),
        concat!(env!("CARGO_MANIFEST_DIR"), "/../../../.laiath/tmp/laiath_debug_dump/cached_step1"),
        ids_a_step1.len(), weights.hidden_size, weights.n_layers,
    );

    // === Compare per-layer hidden states at step 3 ===
    println!("\n=== Layer-by-layer comparison (step 3 — first token divergence) ===");
    let seq_len_a = ids_a.len(); // prompt + 3 generated tokens
    compare_dumps(
        concat!(env!("CARGO_MANIFEST_DIR"), "/../../../.laiath/tmp/laiath_debug_dump/uncached_step3"),
        concat!(env!("CARGO_MANIFEST_DIR"), "/../../../.laiath/tmp/laiath_debug_dump/cached_step3"),
        seq_len_a, weights.hidden_size, weights.n_layers,
    );

    // Also compare logits
    let top5_a = top_k_indices(&result_a.logits, 5);
    let top5_b = top_k_indices(&result_b.logits, 5);
    println!("\n=== Logits comparison ===");
    println!("  Uncached top5: {:?}", top5_a.iter().map(|&i| (i, tokenizer.decode(&[i as u32]))).collect::<Vec<_>>());
    println!("  Cached   top5: {:?}", top5_b.iter().map(|&i| (i, tokenizer.decode(&[i as u32]))).collect::<Vec<_>>());

}

fn compare_dumps(uncached_dir: &str, cached_dir: &str, uncached_seq_len: usize, hidden_size: usize, n_layers: usize) {
    let mut first_bad_layer = None;
    for il in 0..n_layers {
        let path_a = format!("{uncached_dir}/hidden_after_layer_{il:02}.npy");
        let path_b = format!("{cached_dir}/hidden_after_layer_{il:02}.npy");

        let data_a = match std::fs::read(&path_a) {
            Ok(d) => d,
            Err(e) => { println!("  Layer {il}: SKIP ({e})"); continue; }
        };
        let data_b = match std::fs::read(&path_b) {
            Ok(d) => d,
            Err(e) => { println!("  Layer {il}: SKIP ({e})"); continue; }
        };

        let floats_a = parse_npy_f32(&data_a);
        let floats_b = parse_npy_f32(&data_b);

        // Uncached: extract LAST token's hidden state
        let last_offset = (uncached_seq_len - 1) * hidden_size;
        let slice_a = &floats_a[last_offset..last_offset + hidden_size];
        let slice_b = &floats_b[..hidden_size];

        let max_err = slice_a.iter().zip(slice_b.iter())
            .map(|(a, b)| (a - b).abs())
            .fold(0.0f32, f32::max);
        let mean_err = slice_a.iter().zip(slice_b.iter())
            .map(|(a, b)| (a - b).abs())
            .sum::<f32>() / hidden_size as f32;

        let layer_type = if il % 4 == 3 { "FA" } else { "GDN" };
        let status = if max_err < 1e-3 { "OK" } else if max_err < 1e-1 { "WARN" } else { "FAIL" };
        println!("  Layer {:2} ({:3}): max_err={:.6} mean_err={:.6} [{}]", il, layer_type, max_err, mean_err, status);

        if max_err >= 1e-1 && first_bad_layer.is_none() {
            first_bad_layer = Some(il);
        }
    }
    if let Some(layer) = first_bad_layer {
        println!("  *** FIRST DIVERGENCE at layer {layer} ***");
    } else {
        println!("  *** All layers match within tolerance ***");
    }
}

fn parse_npy_f32(data: &[u8]) -> Vec<f32> {
    // Simple .npy parser: skip magic(6) + version(2) + header_len(2) + header
    assert!(data.len() >= 10, "npy too short");
    let header_len = u16::from_le_bytes([data[8], data[9]]) as usize;
    let data_start = 10 + header_len;
    let float_data = &data[data_start..];
    float_data.chunks_exact(4)
        .map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]]))
        .collect()
}

fn top_k_indices(logits: &[f32], k: usize) -> Vec<usize> {
    let mut indexed: Vec<(usize, f32)> = logits.iter().enumerate().map(|(i, &v)| (i, v)).collect();
    indexed.sort_by(|a, b| b.1.partial_cmp(&a.1).unwrap());
    indexed.iter().take(k).map(|&(i, _)| i).collect()
}

#[cfg(test)]
mod __laiath_dump { laiath_test_meta::dump_meta_test!(); }
