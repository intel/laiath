// Copyright (C) 2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0

//! ADR-009 §12 task 11 end-to-end smoke test for `dflash2_generate`.
//!
//! Loads the real Qwen3.8-27B target + DFlash2 draft, cold-prefills a short
//! real prompt (same pattern as `spec_decode::dspark`'s driver: the caller
//! owns admission/cold-prefill, writing the prompt's tap hiddens directly
//! into `thc_gpu` via `set_extract_layers_gpu_bf16` around
//! `prefill_with_cache_qwen`), then runs `dflash2_generate`'s round loop and
//! asserts it completes without error, produces a decodable, non-degenerate
//! token sequence, and reports plausible per-round acceptance lengths.
//!
//! This is NOT a numerical-parity test against the PyTorch/llama.cpp
//! reference (that is ADR-009 §7 stage 7 / §8's job, `check`-owned) — the
//! bar here is "the whole driver runs end to end on real weights and
//! produces something that isn't obviously broken".
//!
//! Run:
//!   cargo test -p laiath-core --features sycl --release \
//!     --test dflash2_generate_smoke_test -- --nocapture --test-threads=1
//!
//! Skips cleanly if either GGUF isn't present. Override via
//! `DFLASH2_TARGET_GGUF` / `DFLASH2_DRAFT_GGUF`.

#![cfg(feature = "sycl")]

use std::path::PathBuf;

use laiath_core::cache::Session;
use laiath_core::model::forward::qwen::phase_state::{clear_extract_layers, set_extract_layers_gpu_bf16};
use laiath_core::model::forward::qwen::prefill::prefill_with_cache_qwen;
use laiath_core::model::gguf::GgufFile;
use laiath_core::model::session_cache::GpuSessionCache;
use laiath_core::model::tokenizer::Tokenizer;
use laiath_core::model::weights::ModelWeights;
use laiath_core::model::weights_dflash::DFlashWeights;
use laiath_core::model::drafts::dflash::DFlashRoundScratch;
use laiath_core::model::gdn_pertok_pool::GdnPertokPool;
use laiath_core::spec_decode::dflash2::{dflash2_generate, DFlash2GenerateConfig, DFlash2SharedScratch};
use laiath_core::spec_decode::dspark::alloc_thc_gpu_bf16;
use laiath_kernels::gpu::GpuDevice;

fn target_gguf_path() -> PathBuf {
    std::env::var("DFLASH2_TARGET_GGUF")
        .map(PathBuf::from)
        .unwrap_or_else(|_| {
            laiath_test_meta::model_path("Qwen3.8-27B-GGUF/Qwen3.8-27B-Q4_K_M.gguf")
        })
}

fn draft_gguf_path() -> PathBuf {
    std::env::var("DFLASH2_DRAFT_GGUF")
        .map(PathBuf::from)
        .unwrap_or_else(|_| {
            laiath_test_meta::model_path("Qwen3.8-27B-GGUF/Qwen3.8-27B-DFlash2-Q4_K_M.gguf")
        })
}

#[laiath_test_macros::laiath_test(
    wl="ALL", suite="Nightly", tier="T2", status="active", needs_gpu="inference",
    model="model-agnostic", feature="M5-spec-decode,dflash2", exe="none", api="none",
    judgment="structural",
)]
#[test]
fn dflash2_generate_runs_end_to_end_on_real_weights() {
    let target_path = target_gguf_path();
    let draft_path = draft_gguf_path();
    if !target_path.exists() {
        eprintln!("[skip] target gguf not found at {target_path:?}");
        return;
    }
    if !draft_path.exists() {
        eprintln!("[skip] draft gguf not found at {draft_path:?}");
        return;
    }

    let gpu = GpuDevice::init().expect("GPU init");
    eprintln!("[dflash2-smoke] device={}", gpu.device_name());

    eprintln!("[dflash2-smoke] loading target…");
    let t0 = std::time::Instant::now();
    let target_gguf = GgufFile::open(&target_path).expect("open target gguf");
    let tokenizer = Tokenizer::from_gguf(&target_gguf).expect("tokenizer");
    let mut weights = ModelWeights::load(&target_gguf, &gpu).expect("load target");
    // Builds `output_kq_soa` (the lm_head SOA shadow `quant_matvec_bf16in_kq_m`
    // reads) — normally done by the engine's init pipeline; a standalone test
    // must do it explicitly (see `cb_batch_n_m_verify_paged_equiv_test.rs`).
    weights.convert_layers_q8_to_soa(&gpu).expect("convert_layers_q8_to_soa");
    eprintln!("[dflash2-smoke] target loaded in {:.1}s", t0.elapsed().as_secs_f64());

    eprintln!("[dflash2-smoke] loading DFlash2 draft…");
    let t0 = std::time::Instant::now();
    let draft = DFlashWeights::load(&draft_path, weights.vocab_size, &gpu)
        .expect("load DFlash2 draft");
    eprintln!("[dflash2-smoke] draft loaded in {:.1}s", t0.elapsed().as_secs_f64());
    assert!(draft.selector_hidden_proj.is_some(), "loaded draft is not a DFlash2 checkpoint");

    let prompt_ids = tokenizer.encode("The capital of France is");
    assert!(!prompt_ids.is_empty(), "tokenizer produced an empty prompt");
    let prompt_len = prompt_ids.len();
    let max_new_tokens = 32usize;
    let width = draft.block_size;
    let max_ctx = prompt_len + max_new_tokens + width;

    eprintln!(
        "[dflash2-smoke] prompt_len={prompt_len} max_new_tokens={max_new_tokens} \
         block_size={width} max_ctx={max_ctx}",
    );

    let mut session = Session::new(
        &weights.layer_types, weights.n_kv_heads, weights.head_dim,
        max_ctx, weights.config.gdn_geometry(),
    );
    let mut gpu_cache = GpuSessionCache::from_session_standalone(&session, &weights, &gpu)
        .expect("gpu_cache alloc");

    let target_layers = draft.target_layer_ids.clone();
    let n_extract = target_layers.len();
    let hidden = weights.hidden_size;
    let thc_gpu = alloc_thc_gpu_bf16(n_extract, hidden, max_ctx, &gpu).expect("thc_gpu alloc");

    set_extract_layers_gpu_bf16(&target_layers, thc_gpu.as_mut_ptr(), 0);
    gpu_cache.ensure_paged_block_capacity_self(prompt_len.saturating_sub(1))
        .expect("ensure_paged_block_capacity_self (cold prefill)");
    let mut computed_embeddings: Vec<(usize, std::sync::Arc<Vec<f32>>)> = Vec::new();
    let prefill = prefill_with_cache_qwen(
        &weights, &prompt_ids, &mut session, &gpu, Some(&mut gpu_cache),
        Vec::new(), &mut computed_embeddings,
    ).expect("cold prefill");
    clear_extract_layers();

    let first_token = prefill.next_token.unwrap_or_else(|| {
        prefill.logits.iter().enumerate()
            .fold((0usize, f32::MIN), |(bi, bv), (i, &v)| if v > bv { (i, v) } else { (bi, bv) })
            .0 as u32
    });
    eprintln!("[dflash2-smoke] cold prefill done, first_token={first_token}");

    // ADR-016 Change 3: this smoke test keeps the pre-Change-5 monolithic
    // one-shot cold prefill (unchanged above), so `chunk_t = max_ctx` here
    // is correct — the ctx-ingest slab loop still degenerates to one
    // iteration, exercising the same code path DSpark/DFlash1's `alloc()`
    // does, not the chunked-slab path (that's covered by the accept-guard
    // E2E run per this task's report, since it needs the real 27B model).
    let (mut dflash_ctx, mut dflash_round) = DFlashRoundScratch::alloc_bf16_thc(&draft, width, max_ctx, max_ctx, &gpu)
        .expect("dflash scratch alloc");

    let cfg = DFlash2GenerateConfig {
        max_new_tokens,
        mask_token_id: draft.mask_token_id,
        stop_token_ids: vec![tokenizer.eos_token_id],
        max_context: Some(max_ctx),
        eos_token_id: tokenizer.eos_token_id,
        // ADR-016 Change 5: this smoke test's `thc_gpu` (above) is still the
        // old absolute-addressed, `max_ctx`-sized buffer — not windowed.
        windowed_thc: false,
    };

    // ADR-017 018-3b R9: `DFlash2SharedScratch` is now hoisted to
    // engine-init in production (`lib.rs`) — this standalone test builds
    // its own instance, mirroring the production call site.
    let drafts = width - 1;
    let embd_dtype = laiath_core::model::weight_util::tensor_dtype(&weights.gguf, "token_embd.weight");
    let shared_scratch = DFlash2SharedScratch::alloc(
        width, drafts, /*max_n_sessions=*/ 1, hidden, weights.vocab_size,
        draft.config.selector_rank.expect("selector_rank"),
        draft.config.selector_top_k.expect("selector_top_k"),
        embd_dtype, weights.token_embd.as_ptr(), draft.mask_token_id, &gpu,
    ).expect("DFlash2SharedScratch::alloc");

    let mut gdn_pool = GdnPertokPool::new(1);
    let t0 = std::time::Instant::now();
    let result = dflash2_generate(
        &weights, &draft, &prompt_ids, first_token, thc_gpu, &cfg, &shared_scratch,
        &mut session, &mut gpu_cache, &mut gdn_pool, &mut dflash_ctx, &mut dflash_round, &gpu,
    ).expect("dflash2_generate");
    let dt_s = t0.elapsed().as_secs_f64();

    let new_tokens = &result.output_ids[prompt_len.min(result.output_ids.len())..];
    let text = tokenizer.decode(new_tokens);
    eprintln!(
        "[dflash2-smoke] rounds={} acceptance_lengths={:?} new_tokens={} wallclock={dt_s:.2}s",
        result.rounds, result.acceptance_lengths, new_tokens.len(),
    );
    eprintln!("[dflash2-smoke] decoded output: {text:?}");

    assert!(result.rounds > 0, "dflash2_generate produced zero rounds");
    assert!(!new_tokens.is_empty(), "dflash2_generate produced no new tokens");
    assert!(
        result.acceptance_lengths.iter().all(|&a| (1..=width).contains(&a)),
        "acceptance_lengths out of [1, {width}] range: {:?}", result.acceptance_lengths,
    );

    let mean_accept_len =
        result.acceptance_lengths.iter().sum::<usize>() as f64 / result.rounds as f64;
    eprintln!("[dflash2-smoke] mean_accept_len={mean_accept_len:.3}");
    assert!(
        (1.0..=8.0).contains(&mean_accept_len),
        "mean_accept_len {mean_accept_len:.3} outside the sane [1,8] range",
    );

    eprintln!("*** dflash2_generate_runs_end_to_end_on_real_weights: PASS ***");
}

#[cfg(test)]
mod __laiath_dump { laiath_test_meta::dump_meta_test!(); }
