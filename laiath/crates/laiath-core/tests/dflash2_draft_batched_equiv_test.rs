// Copyright (C) 2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0

//! ADR-018 real-batching (draft-side) — correctness equivalence test.
//!
//! Asserts `dflash2_draft_step_batched`'s per-session `chosen`/
//! `block_ids_final` output is bit-identical to running `dflash2_draft_step`
//! sequentially, per session, at N=2,3,4 co-batched sessions (mirrors the
//! `cb_batch_n_m_verify_paged_equiv_test.rs` convention — no such fixture
//! exists yet for DFlash2's draft side, so this is a new test built on the
//! same real-GGUF-gated pattern `dflash2_generate_smoke_test.rs` already
//! uses).
//!
//! `dflash2_draft_step`/`dflash2_draft_step_batched` touch ONLY the draft's
//! own `DFlashCtxCache`/`DFlashRoundScratch`/`DFlash2SharedScratch`/host
//! `DFlash2SlotState` — never the target model's session/KV cache — so ONE
//! cold prefill per session (producing `session`/`gpu_cache`/`thc_gpu`) is
//! safely reused, read-only, by BOTH the sequential and batched runs; only
//! the draft-side ctx caches and slot states need to be independent, fresh
//! copies per run.
//!
//! Run:
//!   cargo test -p laiath-core --features sycl --release \
//!     --test dflash2_draft_batched_equiv_test -- --nocapture --test-threads=1
//!
//! Skips cleanly if either GGUF isn't present. Override via
//! `DFLASH2_TARGET_GGUF` / `DFLASH2_DRAFT_GGUF`.

#![cfg(feature = "sycl")]

use std::path::PathBuf;

use laiath_core::cache::Session;
use laiath_core::model::drafts::dflash::{DFlashCtxCache, DFlashRoundScratch};
use laiath_core::model::forward::qwen::phase_state::{clear_extract_layers, set_extract_layers_gpu_bf16};
use laiath_core::model::forward::qwen::prefill::prefill_with_cache_qwen;
use laiath_core::model::gguf::GgufFile;
use laiath_core::model::session_cache::GpuSessionCache;
use laiath_core::model::tokenizer::Tokenizer;
use laiath_core::model::weights::ModelWeights;
use laiath_core::model::weights_dflash::DFlashWeights;
use laiath_core::spec_decode::dflash2::{
    dflash2_draft_step, dflash2_draft_step_batched, DFlash2RoundCtx, DFlash2SessionScratch,
    DFlash2SharedScratch, DFlash2SlotState,
};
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

/// One session's fixed (never-mutated-by-the-draft-step) fixtures, built
/// once via a real cold prefill and reused, read-only, by both the
/// sequential and batched runs.
#[allow(dead_code)] // `session`/`gpu_cache` are kept alive for RAII only — the draft step never touches them.
struct SessionFixture {
    session: Session,
    gpu_cache: GpuSessionCache,
    thc_gpu: laiath_kernels::gpu::DeviceBuffer<u16>,
    output_ids: Vec<u32>,
    prompt_len: usize,
}

fn build_session_fixture(
    weights: &ModelWeights,
    target_layers: &[usize],
    max_ctx: usize,
    prompt: &str,
    tokenizer: &Tokenizer,
    gpu: &GpuDevice,
) -> SessionFixture {
    let prompt_ids = tokenizer.encode(prompt);
    assert!(!prompt_ids.is_empty(), "tokenizer produced an empty prompt for {prompt:?}");
    let prompt_len = prompt_ids.len();

    let mut session = Session::new(
        &weights.layer_types, weights.n_kv_heads, weights.head_dim,
        max_ctx, weights.config.gdn_geometry(),
    );
    let mut gpu_cache = GpuSessionCache::from_session_standalone(&session, weights, gpu)
        .expect("gpu_cache alloc");

    let n_extract = target_layers.len();
    let hidden = weights.hidden_size;
    let thc_gpu = alloc_thc_gpu_bf16(n_extract, hidden, max_ctx, gpu).expect("thc_gpu alloc");

    set_extract_layers_gpu_bf16(target_layers, thc_gpu.as_mut_ptr(), 0);
    gpu_cache.ensure_paged_block_capacity_self(prompt_len.saturating_sub(1))
        .expect("ensure_paged_block_capacity_self (cold prefill)");
    let mut computed_embeddings: Vec<(usize, std::sync::Arc<Vec<f32>>)> = Vec::new();
    let prefill = prefill_with_cache_qwen(
        weights, &prompt_ids, &mut session, gpu, Some(&mut gpu_cache),
        Vec::new(), &mut computed_embeddings,
    ).expect("cold prefill");
    clear_extract_layers();

    let first_token = prefill.next_token.unwrap_or_else(|| {
        prefill.logits.iter().enumerate()
            .fold((0usize, f32::MIN), |(bi, bv), (i, &v)| if v > bv { (i, v) } else { (bi, bv) })
            .0 as u32
    });

    let mut output_ids = prompt_ids;
    output_ids.push(first_token);

    SessionFixture { session, gpu_cache, thc_gpu, output_ids, prompt_len }
}

fn fresh_slot_state(fx: &SessionFixture, max_new_tokens: usize, max_length: usize) -> DFlash2SlotState {
    DFlash2SlotState {
        scratch_index: 0,
        phase: laiath_core::spec_decode::dflash2::DFlash2Phase::ReadyToDraft,
        chosen: Vec::new(),
        block_ids_final: Vec::new(),
        pos_start: 0,
        ctx_len: 0,
        output_ids: fx.output_ids.clone(),
        start: fx.prompt_len,
        rounds: 0,
        acceptance_lengths: Vec::new(),
        stop_hit: None,
        max_new_tokens,
        max_length,
        prompt_len: fx.prompt_len,
        stop_token_ids: Vec::new(),
        windowed_thc: false,
        snap_host_chain: Vec::new(),
        snap_host_chain_pending: None,
    }
}

/// Runs the equivalence check for `n` co-batched sessions.
fn run_equiv_check(n: usize) {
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
    eprintln!("[dflash2-draft-batched-equiv n={n}] device={}", gpu.device_name());

    let target_gguf = GgufFile::open(&target_path).expect("open target gguf");
    let tokenizer = Tokenizer::from_gguf(&target_gguf).expect("tokenizer");
    let mut weights = ModelWeights::load(&target_gguf, &gpu).expect("load target");
    weights.convert_layers_q8_to_soa(&gpu).expect("convert_layers_q8_to_soa");

    let draft = DFlashWeights::load(&draft_path, weights.vocab_size, &gpu).expect("load DFlash2 draft");
    assert!(draft.selector_hidden_proj.is_some(), "loaded draft is not a DFlash2 checkpoint");
    let width = draft.block_size;
    eprintln!("[dflash2-draft-batched-equiv n={n}] width(block_size)={width}");

    // N distinct short prompts so ctx_len genuinely varies across the
    // co-batched group (not just a degenerate all-identical case).
    const PROMPTS: [&str; 4] = [
        "Hello world, this is a short test prompt for",
        "The capital of France is",
        "The capital of Germany is",
        "In the beginning, the universe was",
    ];
    assert!(n <= PROMPTS.len(), "run_equiv_check: n={n} exceeds fixture prompt pool");

    let max_new_tokens = 16usize;
    // Sized off the LONGEST prompt among the group, uniform for every
    // session's scratch (`DFlashRoundScratch`/`DFlashCtxCache` are each
    // allocated once per group at a shared `max_ctx`).
    let mut max_ctx = 0usize;
    let target_layers = draft.target_layer_ids.clone();
    let hidden = weights.hidden_size;

    // First pass: tokenize to find the max prompt_len bound (cheap, no GPU
    // alloc yet) so every session's fixture is built against the same
    // `max_ctx`.
    for p in &PROMPTS[0..n] {
        let ids = tokenizer.encode(p);
        eprintln!("[dflash2-draft-batched-equiv n={n}] prompt {p:?} -> {} tokens", ids.len());
        max_ctx = max_ctx.max(ids.len() + max_new_tokens + width);
    }
    eprintln!("[dflash2-draft-batched-equiv n={n}] max_ctx={max_ctx}");

    let fixtures: Vec<SessionFixture> = PROMPTS[0..n].iter()
        .map(|p| build_session_fixture(&weights, &target_layers, max_ctx, p, &tokenizer, &gpu))
        .collect();

    let rctx = DFlash2RoundCtx::from_weights(&draft, &weights, tokenizer.eos_token_id)
        .expect("DFlash2RoundCtx::from_weights");

    let drafts = width - 1;
    let embd_dtype = laiath_core::model::weight_util::tensor_dtype(&weights.gguf, "token_embd.weight");
    let shared_scratch = DFlash2SharedScratch::alloc(
        width, drafts, /*max_n_sessions=*/ n, hidden, weights.vocab_size,
        draft.config.selector_rank.expect("selector_rank"),
        draft.config.selector_top_k.expect("selector_top_k"),
        embd_dtype, weights.token_embd.as_ptr(), draft.mask_token_id, &gpu,
    ).expect("DFlash2SharedScratch::alloc");

    let session_scratches: Vec<DFlash2SessionScratch> = fixtures.iter()
        .map(|fx| DFlash2SessionScratch {
            // `DFlash2SessionScratch` owns `thc_gpu` by value in production
            // (moved in/out of the slot via `Option::take`); this test
            // instead builds a NON-OWNING alias via `borrow_bytes` (drop is a
            // no-op, `fx` retains ownership) — safe because
            // `dflash2_draft_step{,_batched}` only ever READ
            // `session_scratch.thc_gpu` (feeding `ingest_ctx_rows`), never
            // write it; both the sequential and batched runs below share
            // this same read-only view, and `fixtures` outlives both.
            thc_gpu: laiath_kernels::gpu::DeviceBuffer::borrow_bytes(&fx.thc_gpu, 0, fx.thc_gpu.len()),
        })
        .collect();

    // ==== Sequential baseline: n independent ctx caches, one shared
    //      n_slots=1 round scratch, `dflash2_draft_step` called n times. ====
    let mut ctx_seq: Vec<DFlashCtxCache> = (0..n)
        .map(|_| DFlashCtxCache::alloc(&draft, width, max_ctx, &gpu).expect("ctx_seq alloc"))
        .collect();
    let (_discard_ctx, mut round_seq) =
        DFlashRoundScratch::alloc_bf16_thc(&draft, width, max_ctx, max_ctx, &gpu).expect("round_seq alloc");

    let mut slots_seq: Vec<DFlash2SlotState> = fixtures.iter()
        .map(|fx| fresh_slot_state(fx, max_new_tokens, fx.prompt_len + max_new_tokens))
        .collect();

    for i in 0..n {
        dflash2_draft_step(
            &draft, &weights, &rctx, &session_scratches[i], &shared_scratch,
            &mut ctx_seq[i], &mut round_seq, &gpu, &mut slots_seq[i],
        ).unwrap_or_else(|e| panic!("sequential dflash2_draft_step session {i} failed: {e}"));
    }

    // ==== Batched: n fresh ctx caches, ONE n_slots=n round scratch, ONE
    //      `dflash2_draft_step_batched` call. ====
    let mut ctx_batched: Vec<DFlashCtxCache> = (0..n)
        .map(|_| DFlashCtxCache::alloc(&draft, width, max_ctx, &gpu).expect("ctx_batched alloc"))
        .collect();
    let (_discard_ctx2, mut round_batched) = DFlashRoundScratch::alloc_bf16_thc_pooled(
        &draft, width, max_ctx, max_ctx, n, &gpu,
    ).expect("round_batched alloc");

    let mut slots_batched: Vec<DFlash2SlotState> = fixtures.iter()
        .map(|fx| fresh_slot_state(fx, max_new_tokens, fx.prompt_len + max_new_tokens))
        .collect();

    {
        let session_scratch_refs: Vec<&DFlash2SessionScratch> = session_scratches.iter().collect();
        let mut ctx_refs: Vec<&mut DFlashCtxCache> = ctx_batched.iter_mut().collect();
        let mut slot_refs: Vec<&mut DFlash2SlotState> = slots_batched.iter_mut().collect();
        dflash2_draft_step_batched(
            &draft, &weights, &rctx, &session_scratch_refs, &shared_scratch,
            &mut ctx_refs, &mut round_batched, &gpu, &mut slot_refs,
        ).unwrap_or_else(|e| panic!("dflash2_draft_step_batched (n={n}) failed: {e}"));
    }

    // ==== Compare ====
    for i in 0..n {
        eprintln!(
            "[dflash2-draft-batched-equiv n={n}] session {i}: seq.chosen={:?} batched.chosen={:?}",
            slots_seq[i].chosen, slots_batched[i].chosen,
        );
        assert_eq!(
            slots_seq[i].chosen, slots_batched[i].chosen,
            "n={n} session {i}: batched `chosen` diverges from sequential",
        );
        assert_eq!(
            slots_seq[i].block_ids_final, slots_batched[i].block_ids_final,
            "n={n} session {i}: batched `block_ids_final` diverges from sequential",
        );
    }
    eprintln!("[dflash2-draft-batched-equiv n={n}] PASS: batched matches sequential for all {n} sessions");
}

#[laiath_test_macros::laiath_test(
    wl="ALL", suite="Nightly", tier="T2", status="active", needs_gpu="inference",
    model="model-agnostic", feature="M5-spec-decode,dflash2-batch", exe="none", api="none",
    judgment="deterministic-assert",
)]
#[test]
fn dflash2_draft_batched_matches_sequential_n2() {
    run_equiv_check(2);
}

#[laiath_test_macros::laiath_test(
    wl="ALL", suite="Nightly", tier="T2", status="active", needs_gpu="inference",
    model="model-agnostic", feature="M5-spec-decode,dflash2-batch", exe="none", api="none",
    judgment="deterministic-assert",
)]
#[test]
fn dflash2_draft_batched_matches_sequential_n3() {
    run_equiv_check(3);
}

#[laiath_test_macros::laiath_test(
    wl="ALL", suite="Nightly", tier="T2", status="active", needs_gpu="inference",
    model="model-agnostic", feature="M5-spec-decode,dflash2-batch", exe="none", api="none",
    judgment="deterministic-assert",
)]
#[test]
fn dflash2_draft_batched_matches_sequential_n4() {
    run_equiv_check(4);
}

#[cfg(test)]
mod __laiath_dump { laiath_test_meta::dump_meta_test!(); }
