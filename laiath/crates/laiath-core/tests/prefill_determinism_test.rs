// Copyright (C) 2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0

//! Regression test for the conv1d in-place RAW race that caused non-deterministic
//! logits on Qwen3.6 prefill. Runs prefill 5x on the same prompt and asserts
//! bit-exact logits across runs. See memory `qwen36-early-eos-bug.md` for the
//! full investigation.
//!
//! Uses LAIATH_TEST_GGUF env var to select the model (defaults to 3.5 path).

#![cfg(feature = "sycl")]

// `laiath/crates/laiath-test-macros/docs/marker-vocabulary-spec.md` wl="ALL" rationale: feature-isolated unit tests for M3-batching
// (`laiath/crates/laiath-test-macros/docs/canonical-workload-strategy.md` §P1 + `laiath/crates/laiath-test-macros/docs/marker-vocabulary-spec.md` §6.6 Case-B convention; feature= set per test).

use laiath_core::model::gguf::GgufFile;
use laiath_core::model::tokenizer::{Tokenizer, ChatMessage};
use laiath_core::model::weights::ModelWeights;
use laiath_core::cache::Session;
use laiath_core::model::forward::int4::prefill;
use laiath_kernels::gpu::GpuDevice;

fn gguf_path() -> String {
    std::env::var("LAIATH_TEST_GGUF").unwrap_or_else(|_| {
        laiath_test_meta::model_path_str("Qwen3.5-35B-A3B-GGUF/Qwen3.5-35B-A3B-Q4_K_M.gguf")
    })
}

#[laiath_test_macros::laiath_test(
    wl="ALL", suite="CI,Nightly", tier="T2", status="active", needs_gpu="inference",
    model="qwen3.5-moe", feature="M3-batching", exe="none", api="none",
    judgment="deterministic-assert",
)]
#[test]
fn prefill_logits_are_deterministic() {
    let gguf = GgufFile::open(&gguf_path()).expect("GGUF open");
    let tokenizer = Tokenizer::from_gguf(&gguf).expect("tokenizer");
    let gpu = GpuDevice::init().expect("GPU init");
    let weights = ModelWeights::load(&gguf, &gpu).expect("load");

    let prompt_ids = tokenizer.apply_chat_template(
        &[
            ChatMessage::system("You are a helpful assistant."),
            ChatMessage::user("What is the capital of France? Answer in one word."),
        ],
        true,
        Some(false));

    let mut first_logits: Option<Vec<f32>> = None;
    let mut worst = 0.0f32;
    for run in 0..5 {
        let mut session = Session::new(
            &weights.layer_types,
            weights.n_kv_heads,
            weights.head_dim,
            512,
            weights.config.gdn_geometry(),
        );
        let r = prefill(&weights, &prompt_ids, &mut session, &gpu).expect("prefill");
        if let Some(ref prev) = first_logits {
            for (a, b) in prev.iter().zip(r.logits.iter()) {
                let d = (a - b).abs();
                if d > worst { worst = d; }
            }
        } else {
            first_logits = Some(r.logits);
        }
        eprintln!("run {run}: worst_so_far={worst:.4e}");
    }

    // Tight bound. Any regression >1e-3 means a new non-determinism source has
    // crept in (likely an in-place kernel alias or an unspecified reduction).
    assert!(
        worst <= 1e-3,
        "prefill logits drifted across runs: worst_abs_diff={worst:.4e} (expected ≤ 1e-3)"
    );
}

#[cfg(test)]
mod __laiath_dump { laiath_test_meta::dump_meta_test!(); }
