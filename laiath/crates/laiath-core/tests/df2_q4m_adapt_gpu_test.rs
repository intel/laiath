// Copyright (C) 2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0

//! t290 WP-S1p10b U19 (RT-96): the DFlash2 draft tokens do not depend on the round's verify width. The draft lm_head runs on
//! the SOA tier for every `sel = verify_width - 1`, so `dflash2_draft_step` from the same state gives the same
//! `slot.chosen[..5]` at `rctx.verify_width` 6, 7 and 8 (before the pin, sel >= 6 switched to the DPAS fp16 route).
//! WP-S1p11 U17 (`dflash2_generate_lookup_windowed_equiv`, RT-92 / RT-94): a windowed-thc `dflash2_generate` with lookup
//! rounds forced (`lookup=force` in the controller tune) gives the same output ids as a run with lookup off, the draft
//! ctx watermark holds (no bail), and the draft's ctx K rows (layer 0) match those of the lookup-off run.
//!
//! WP-S1p12 U22 (`dflash2_generate_conf_cut_equiv`, RT-109 / RT-112 / RT-121): the R4-1 per-round confidence cut is lossless.
//! A windowed-thc run with `conf=1.0` (every drafter round cut to one draft) equals a fixed-width-2 run token for token;
//! `conf=0.95` runs with cuts and wider verifies; a fixed width 4 run with `conf=1.0` never cuts.
//!
//! Missing env or file panics (no skip, so a skip cannot pass).
//!
//! Run:
//!   DFLASH2_TARGET_GGUF=<qwen4moe gguf> DFLASH2_DRAFT_GGUF=<dflash2 draft gguf> cargo test -p laiath-core \
//!     --features sycl --release --test df2_q4m_adapt_gpu_test -- --ignored --exact --nocapture --test-threads=1 \
//!     df2_draft_chosen_sel_invariant

#![cfg(feature = "sycl")]

use std::path::PathBuf;
use std::sync::{Arc, Mutex};

use laiath_cache::backend::KvCacheBackend;
use laiath_cache::cache::KVCacheCoordinator;
use laiath_cache::memory::BlockPool;
use laiath_cache::radix::RadixTree;
use laiath_cache::SharedBlockPool;

use laiath_core::cache::Session;
use laiath_core::model::drafts::dflash::{dflash_ingest_ctx, DFlashCtxCache, DFlashRoundScratch};
use laiath_core::model::forward::int4::GpuSessionCache;
use laiath_core::model::forward::qwen::phase_state::{clear_extract_layers, set_extract_layers_gpu_bf16};
use laiath_core::model::forward::qwen4moe_prefill::prefill_qwen4moe;
use laiath_core::model::gdn_pertok_pool::GdnPertokPool;
use laiath_core::model::generate::argmax;
use laiath_core::model::gguf::GgufFile;
use laiath_core::model::shared_kv_backing::SharedKvBacking;
use laiath_core::model::tokenizer::Tokenizer;
use laiath_core::model::weights::ModelWeights;
use laiath_core::model::weights_dflash::DFlashWeights;
use laiath_core::spec_decode::dflash2::{
    dflash2_draft_step, dflash2_generate, DFlash2GenerateConfig, DFlash2Phase, DFlash2RoundCtx, DFlash2SessionScratch,
    DFlash2SharedScratch, DFlash2SlotState,
};
use laiath_core::spec_decode::dflash2_adapt::{CutStats, LookupMode, LookupStats, Tune};
use laiath_core::spec_decode::dspark::alloc_thc_gpu_bf16;
use laiath_kernels::gpu::GpuDevice;

fn env_path(name: &str) -> PathBuf {
    let p = PathBuf::from(std::env::var(name).unwrap_or_else(|_| panic!("{name} must name a GGUF file")));
    assert!(p.exists(), "{name}={p:?} does not exist");
    p
}

/// Deterministic small-magnitude bf16 pattern (|x| in [0.125, 0.5), random sign) for the target-hidden buffer.
fn thc_pattern(n: usize) -> Vec<u16> {
    let mut x = 0x9E37_79B9u32;
    (0..n)
        .map(|_| {
            x ^= x << 13;
            x ^= x >> 17;
            x ^= x << 5;
            (((x >> 16) & 1) as u16) << 15 | 0x3E00 | ((x & 0x7F) as u16) | (((x >> 8) & 1) as u16) << 7
        })
        .collect()
}

#[laiath_test_macros::laiath_test(
    wl="ALL", suite="none", tier="T3", status="ignored", needs_gpu="inference",
    model="qwen4-35b-a3b", feature="M5-spec-decode,dflash2-batch", exe="none", api="none",
    judgment="deterministic-assert",
)]
#[test]
#[ignore] // requires DFLASH2_TARGET_GGUF (qwen4moe) + DFLASH2_DRAFT_GGUF + a real GPU
fn df2_draft_chosen_sel_invariant() {
    let target_path = env_path("DFLASH2_TARGET_GGUF");
    let draft_path = env_path("DFLASH2_DRAFT_GGUF");
    let gpu = GpuDevice::init().expect("GPU init");
    let target_gguf = GgufFile::open(&target_path).expect("open target gguf");
    let tokenizer = Tokenizer::from_gguf(&target_gguf).expect("tokenizer");
    let mut weights = ModelWeights::load(&target_gguf, &gpu).expect("load target");
    weights.convert_layers_q8_to_soa(&gpu).expect("convert_layers_q8_to_soa");
    let draft = DFlashWeights::load(&draft_path, weights.vocab_size, &gpu).expect("load DFlash2 draft");
    assert!(draft.selector_hidden_proj.is_some(), "loaded draft is not a DFlash2 checkpoint");
    let width = draft.block_size;
    assert!(width >= 8, "block_size {width} < 8: widths 6, 7, 8 cannot all run");

    let prompt = "Read the log below and answer with one short sentence about its first entry. Entry 0: the barge \
                  number 7 travelled from Aldburg to Brissa carrying 2 crates. Entry 1: the barge number 20 travelled \
                  from Brissa to Corvane carrying 3 crates.";
    let mut output_ids = tokenizer.encode(prompt);
    let prompt_len = output_ids.len();
    assert!(prompt_len >= 16, "prompt too short ({prompt_len} tokens)");
    output_ids.push(output_ids[prompt_len / 2]); // an arbitrary anchor token
    let max_new_tokens = 16usize;
    let max_ctx = prompt_len + max_new_tokens + width;

    let target_layers = draft.target_layer_ids.clone();
    let hidden = weights.hidden_size;
    let thc_gpu = alloc_thc_gpu_bf16(target_layers.len(), hidden, max_ctx, &gpu).expect("thc_gpu alloc");
    thc_gpu.copy_from_host(&thc_pattern(max_ctx * target_layers.len() * hidden)).expect("thc upload");
    let session_scratch = DFlash2SessionScratch { thc_gpu };

    let drafts = width - 1;
    let embd_dtype = laiath_core::model::weight_util::tensor_dtype(&weights.gguf, "token_embd.weight");
    let shared = DFlash2SharedScratch::alloc(
        width, drafts, 1, hidden, weights.vocab_size,
        draft.config.selector_rank.expect("selector_rank"),
        draft.config.selector_top_k.expect("selector_top_k"),
        embd_dtype, weights.token_embd.as_ptr(), draft.mask_token_id, &gpu,
    )
    .expect("DFlash2SharedScratch::alloc");

    let mut rctx = DFlash2RoundCtx::from_weights(&draft, &weights, tokenizer.eos_token_id).expect("round ctx");

    let mut runs: Vec<(usize, Vec<u32>)> = Vec::new();
    for vw in [6usize, 7, 8] {
        rctx.verify_width = vw;
        // Same state every time: fresh ctx cache + round scratch + slot at the same `start`.
        let mut ctx = DFlashCtxCache::alloc(&draft, width, max_ctx, &gpu).expect("ctx alloc");
        let (_c, mut round) =
            DFlashRoundScratch::alloc_bf16_thc(&draft, width, max_ctx, max_ctx, &gpu).expect("round alloc");
        let mut slot = DFlash2SlotState {
            scratch_index: 0,
            phase: DFlash2Phase::ReadyToDraft,
            chosen: Vec::new(),
            block_ids_final: Vec::new(),
            pos_start: 0,
            ctx_len: 0,
            output_ids: output_ids.clone(),
            start: prompt_len,
            rounds: 0,
            acceptance_lengths: Vec::new(),
            stop_hit: None,
            max_new_tokens,
            max_length: prompt_len + max_new_tokens,
            prompt_len,
            stop_token_ids: Vec::new(),
            windowed_thc: false,
            snap_host_chain: Vec::new(),
            snap_host_chain_pending: None,
        };
        dflash2_draft_step(&draft, &weights, &rctx, &session_scratch, &shared, &mut ctx, &mut round, &gpu, &mut slot)
            .unwrap_or_else(|e| panic!("dflash2_draft_step at verify_width {vw} failed: {e}"));
        assert!(slot.chosen.len() >= 5, "verify_width {vw}: chosen has {} tokens", slot.chosen.len());
        println!("verify_width={vw} chosen={:?}", slot.chosen);
        runs.push((vw, slot.chosen[..5].to_vec()));
    }
    for (vw, c) in &runs[1..] {
        assert_eq!(c, &runs[0].1, "chosen[..5] at verify_width {vw} differs from verify_width {}", runs[0].0);
    }
}

// ---------------------------------------------------------------------------------------------------------------
// U17: lookup rounds in windowed-thc mode (WP-S1p11, RT-92 / RT-94)
// ---------------------------------------------------------------------------------------------------------------

const LK_MAX_CTX: usize = 1024;
const LK_NEW_TOKENS: usize = 96;
/// Paged-KV block size of the test rig (the prompt loop below is bounded by its 2-element array; no spawn, no recursion).
const LK_PAGE: usize = 64;

struct LkRig {
    coord: Arc<Mutex<KVCacheCoordinator>>,
    fa_backing: Arc<SharedKvBacking>,
}

fn lk_rig(weights: &ModelWeights, gpu: &GpuDevice) -> LkRig {
    let n_fa_layers =
        weights.layer_types.iter().filter(|lt| matches!(lt, laiath_cache::LayerType::FullAttention)).count();
    let kv_stride = weights.n_kv_heads * weights.head_dim;
    let total_blocks = LK_MAX_CTX.div_ceil(LK_PAGE) + 8;
    let shared_fa = Arc::new(SharedBlockPool::new(0, n_fa_layers, total_blocks, LK_PAGE, kv_stride));
    let radix = Arc::new(RadixTree::new());
    let backend = KvCacheBackend::new(shared_fa, None, radix);
    let pool = BlockPool::with_blocks(total_blocks.max(64), LK_MAX_CTX, 16);
    let coord = KVCacheCoordinator::new(pool, weights.layer_types.clone()).with_backend(backend);
    let coord = Arc::new(Mutex::new(coord));
    let fa_backing = {
        let g = coord.lock().expect("coord poisoned");
        let b = g.backend().expect("backend");
        let d = &b.shared_fa_pool;
        let a = SharedKvBacking::alloc(gpu, d.num_layers(), d.total_blocks_per_layer(), d.page_size(), d.kv_stride())
            .expect("alloc fa_backing");
        Arc::new(a.with_qwen4moe_idx(gpu).expect("with_qwen4moe_idx"))
    };
    LkRig { coord, fa_backing }
}

struct LkRun {
    ids: Vec<u32>,
    rounds: usize,
    stats: LookupStats,
    ctx: DFlashCtxCache,
}

/// One windowed-thc generation: chunk-style priming (one chunk) + `dflash2_generate` with the controller tune's
/// lookup mode set in-process (`mode`), never through a process env var.
#[allow(clippy::too_many_arguments)]
fn lk_run(
    weights: &ModelWeights,
    draft: &DFlashWeights,
    gpu: &GpuDevice,
    shared: &DFlash2SharedScratch,
    rig: &LkRig,
    eos: u32,
    prompt_ids: &[u32],
    mode: LookupMode,
) -> LkRun {
    let width = draft.block_size;
    let prompt_len = prompt_ids.len();
    let target_layers = draft.target_layer_ids.clone();
    let n_extract = target_layers.len();
    let hidden = weights.hidden_size;

    let mut session = Session::new(&weights.layer_types, weights.n_kv_heads, weights.head_dim, LK_MAX_CTX, weights.config.gdn_geometry());
    let mut gpu_cache = {
        let g = rig.coord.lock().expect("coord poisoned");
        let backend = g.backend().expect("backend");
        GpuSessionCache::from_session_with_paged(
            &session, weights, gpu, backend, None, Some(rig.fa_backing.clone()), None, None, None, rig.coord.clone(),
        )
        .expect("from_session_with_paged")
    };
    gpu_cache.allocate_paged_blocks(&rig.coord, prompt_len).expect("allocate prompt blocks");

    let thc_gpu = alloc_thc_gpu_bf16(n_extract, hidden, prompt_len + width, gpu).expect("thc_gpu alloc");
    let (mut ctx, mut round) =
        DFlashRoundScratch::alloc_bf16_thc(draft, width, LK_MAX_CTX, LK_MAX_CTX, gpu).expect("round alloc");
    ctx.invalidate_ctx_cache();

    // The same priming as the engine's chunked cold prefill with one chunk: capture at local row 0, then ingest.
    set_extract_layers_gpu_bf16(&target_layers, thc_gpu.as_mut_ptr(), 0);
    let r = prefill_qwen4moe(weights, prompt_ids, &mut session, gpu, Some(&mut gpu_cache), 0).expect("prefill_qwen4moe");
    clear_extract_layers();
    dflash_ingest_ctx(draft, &thc_gpu, prompt_len, &mut ctx, &mut round).expect("prompt ingest");
    let first_token = argmax(&r.logits);
    println!("lk_run (lookup {mode:?}): prefill first token {first_token}");
    assert_eq!(ctx.valid_ctx_len(), prompt_len, "priming watermark");

    round.ctl.tune.lookup = mode;
    let cfg = DFlash2GenerateConfig {
        max_new_tokens: LK_NEW_TOKENS,
        mask_token_id: draft.mask_token_id,
        stop_token_ids: Vec::new(),
        max_context: Some(LK_MAX_CTX),
        eos_token_id: eos,
        windowed_thc: true,
    };
    let mut gdn_pool = GdnPertokPool::new(1);
    let res = dflash2_generate(
        weights, draft, prompt_ids, first_token, thc_gpu, &cfg, shared, &mut session, &mut gpu_cache, &mut gdn_pool,
        &mut ctx, &mut round, gpu,
    )
    .unwrap_or_else(|e| panic!("dflash2_generate (lookup {mode:?}) failed (a watermark bail is an Err): {e}"));
    LkRun { ids: res.output_ids, rounds: res.rounds, stats: round.ctl.lk_stats.clone(), ctx }
}

fn bf16_to_f32(x: u16) -> f32 {
    f32::from_bits((x as u32) << 16)
}

/// Cosine similarity of two row slices.
fn lk_cosine(a: &[u16], b: &[u16]) -> f64 {
    let (mut dot, mut na, mut nb) = (0f64, 0f64, 0f64);
    for (&x, &y) in a.iter().zip(b) {
        let (x, y) = (bf16_to_f32(x) as f64, bf16_to_f32(y) as f64);
        dot += x * y;
        na += x * x;
        nb += y * y;
    }
    dot / (na.sqrt() * nb.sqrt()).max(1e-30)
}

#[laiath_test_macros::laiath_test(
    wl="ALL", suite="none", tier="T3", status="ignored", needs_gpu="inference",
    model="qwen4-35b-a3b", feature="M5-spec-decode,dflash2-batch", exe="none", api="none",
    judgment="deterministic-assert",
)]
#[test]
#[ignore] // requires DFLASH2_TARGET_GGUF (qwen4moe) + DFLASH2_DRAFT_GGUF + a real GPU
fn dflash2_generate_lookup_windowed_equiv() {
    // The two runs prefill the same prompt separately; a qwen4moe prefill of more than 64 tokens is not run-to-run
    // deterministic by default (oneDNN), so the first generated token itself could differ (U17-r25: output index 118 =
    // the prefill argmax, set before any lookup or draft round). Read once per process, before any prefill.
    unsafe { std::env::set_var("LAIATH_PREFILL_ONEDNN_DETERMINISTIC", "1") };
    let target_path = env_path("DFLASH2_TARGET_GGUF");
    let draft_path = env_path("DFLASH2_DRAFT_GGUF");
    let gpu = GpuDevice::init().expect("GPU init");
    let target_gguf = GgufFile::open(&target_path).expect("open target gguf");
    let tokenizer = Tokenizer::from_gguf(&target_gguf).expect("tokenizer");
    let mut weights = ModelWeights::load(&target_gguf, &gpu).expect("load target");
    weights.convert_layers_q8_to_soa(&gpu).expect("convert_layers_q8_to_soa");
    let draft = DFlashWeights::load(&draft_path, weights.vocab_size, &gpu).expect("load DFlash2 draft");
    assert!(draft.selector_hidden_proj.is_some(), "loaded draft is not a DFlash2 checkpoint");
    let width = draft.block_size;
    let hidden = weights.hidden_size;
    let embd_dtype = laiath_core::model::weight_util::tensor_dtype(&weights.gguf, "token_embd.weight");
    let shared = DFlash2SharedScratch::alloc(
        width, width - 1, 1, hidden, weights.vocab_size,
        draft.config.selector_rank.expect("selector_rank"),
        draft.config.selector_top_k.expect("selector_top_k"),
        embd_dtype, weights.token_embd.as_ptr(), draft.mask_token_id, &gpu,
    )
    .expect("DFlash2SharedScratch::alloc");
    let rig = lk_rig(&weights, &gpu);
    let (n_kv, hd) = (draft.config.n_kv_heads, draft.config.head_dim);

    let span = "The barge number 7 travelled from Aldburg to Brissa carrying 2 crates, then the barge number 20 \
                travelled from Brissa to Corvane carrying 3 crates. ";
    // Family 1: a repeated span (the continuation keeps repeating it). Family 2: a copy-span request.
    let prompts = [
        span.repeat(3),
        format!("Copy the following sentence exactly.\nSentence: {span}\nCopy: The barge number 7 travelled from"),
    ];

    let (mut total_used, mut total_after) = (0u32, 0u32);
    for (pi, text) in prompts.iter().enumerate() {
        let prompt_ids = tokenizer.encode(text);
        let prompt_len = prompt_ids.len();
        assert!(prompt_len >= 32 && prompt_len + LK_NEW_TOKENS + width < LK_MAX_CTX, "prompt {pi}: {prompt_len} tokens");

        let a = lk_run(&weights, &draft, &gpu, &shared, &rig, tokenizer.eos_token_id, &prompt_ids, LookupMode::Force);
        let b = lk_run(&weights, &draft, &gpu, &shared, &rig, tokenizer.eos_token_id, &prompt_ids, LookupMode::Off);
        println!(
            "prompt {pi}: len={prompt_len} A rounds={} used={} accepted={} after_lookup={} | B rounds={} used={}",
            a.rounds, a.stats.used, a.stats.accepted, a.stats.draft_after_lookup, b.rounds, b.stats.used,
        );
        // Positive control: the off run took no lookup round.
        assert_eq!(b.stats.used, 0, "prompt {pi}: the lookup=off run took lookup rounds");
        // (i) output ids equal exactly.
        if let Some(i) = a.ids.iter().zip(&b.ids).position(|(x, y)| x != y) {
            println!("prompt {pi}: first differing output index {i} (prompt_len {prompt_len}): A {} B {}", a.ids[i], b.ids[i]);
        }
        assert_eq!(a.ids, b.ids, "prompt {pi}: lookup output differs from the lookup-off run");
        // (iii) draft ctx K rows [prompt_len, min(valid_A, valid_B)) match per row.
        let hi = a.ctx.valid_ctx_len().min(b.ctx.valid_ctx_len());
        assert!(hi > prompt_len + 4, "prompt {pi}: too few generated rows ingested (valid A {}, B {})",
            a.ctx.valid_ctx_len(), b.ctx.valid_ctx_len());
        let row = n_kv * hd;
        let ka = a.ctx.ctx_k_rows_layer0_host(prompt_len, hi, n_kv, hd).expect("A ctx K rows");
        let kb = b.ctx.ctx_k_rows_layer0_host(prompt_len, hi, n_kv, hd).expect("B ctx K rows");
        let mut worst = 1.0f64;
        for r in 0..(hi - prompt_len) {
            let c = lk_cosine(&ka[r * row..(r + 1) * row], &kb[r * row..(r + 1) * row]);
            worst = worst.min(c);
            assert!(c >= 0.999, "prompt {pi}: ctx K row {} cosine {c:.6} < 0.999", prompt_len + r);
        }
        println!("prompt {pi}: ctx K rows [{prompt_len},{hi}) worst cosine {worst:.6}");
        total_used += a.stats.used;
        total_after += a.stats.draft_after_lookup;
    }
    // (ii) lookup rounds happened, drafting resumed after one, and no watermark bail fired (every run returned Ok).
    assert!(total_used >= 2, "only {total_used} lookup rounds in total");
    assert!(total_after >= 1, "no draft round followed a lookup round");
}

// ---------------------------------------------------------------------------------------------------------------
// U22: the confidence cut is lossless (WP-S1p12, R4-1, RT-109 / RT-112 / RT-121)
// ---------------------------------------------------------------------------------------------------------------

const CC_NEW_TOKENS: usize = 96;

struct CutRun {
    ids: Vec<u32>,
    rounds: usize,
    stats: CutStats,
}

/// One windowed-thc generation with the controller `tune` set in-process (never through `LAIATH_DFLASH2_ADAPT_TUNE`).
/// `fixed_w = Some(w)` sets `LAIATH_DFLASH2_VERIFY_WIDTH` for this run only (the fixed route; removed afterwards);
/// `None` is the adaptive route.
#[allow(clippy::too_many_arguments)]
fn cut_run(
    weights: &ModelWeights,
    draft: &DFlashWeights,
    gpu: &GpuDevice,
    shared: &DFlash2SharedScratch,
    rig: &LkRig,
    eos: u32,
    prompt_ids: &[u32],
    tune: Tune,
    fixed_w: Option<usize>,
    new_tokens: usize,
) -> CutRun {
    let width = draft.block_size;
    let prompt_len = prompt_ids.len();
    let target_layers = draft.target_layer_ids.clone();
    let n_extract = target_layers.len();
    let hidden = weights.hidden_size;

    let mut session = Session::new(&weights.layer_types, weights.n_kv_heads, weights.head_dim, LK_MAX_CTX, weights.config.gdn_geometry());
    let mut gpu_cache = {
        let g = rig.coord.lock().expect("coord poisoned");
        let backend = g.backend().expect("backend");
        GpuSessionCache::from_session_with_paged(
            &session, weights, gpu, backend, None, Some(rig.fa_backing.clone()), None, None, None, rig.coord.clone(),
        )
        .expect("from_session_with_paged")
    };
    gpu_cache.allocate_paged_blocks(&rig.coord, prompt_len).expect("allocate prompt blocks");

    let thc_gpu = alloc_thc_gpu_bf16(n_extract, hidden, prompt_len + width, gpu).expect("thc_gpu alloc");
    let (mut ctx, mut round) =
        DFlashRoundScratch::alloc_bf16_thc(draft, width, LK_MAX_CTX, LK_MAX_CTX, gpu).expect("round alloc");
    ctx.invalidate_ctx_cache();

    set_extract_layers_gpu_bf16(&target_layers, thc_gpu.as_mut_ptr(), 0);
    let r = prefill_qwen4moe(weights, prompt_ids, &mut session, gpu, Some(&mut gpu_cache), 0).expect("prefill_qwen4moe");
    clear_extract_layers();
    dflash_ingest_ctx(draft, &thc_gpu, prompt_len, &mut ctx, &mut round).expect("prompt ingest");
    let first_token = argmax(&r.logits);
    assert_eq!(ctx.valid_ctx_len(), prompt_len, "priming watermark");

    round.ctl.tune = tune;
    let cfg = DFlash2GenerateConfig {
        max_new_tokens: new_tokens,
        mask_token_id: draft.mask_token_id,
        stop_token_ids: Vec::new(),
        max_context: Some(LK_MAX_CTX),
        eos_token_id: eos,
        windowed_thc: true,
    };
    // `dflash2_generate` reads these per call. Single-threaded test (`--test-threads=1`).
    unsafe {
        std::env::remove_var("LAIATH_DFLASH2_ADAPT_TUNE");
        match fixed_w {
            Some(w) => std::env::set_var("LAIATH_DFLASH2_VERIFY_WIDTH", w.to_string()),
            None => std::env::remove_var("LAIATH_DFLASH2_VERIFY_WIDTH"),
        }
    }
    let mut gdn_pool = GdnPertokPool::new(1);
    let res = dflash2_generate(
        weights, draft, prompt_ids, first_token, thc_gpu, &cfg, shared, &mut session, &mut gpu_cache, &mut gdn_pool,
        &mut ctx, &mut round, gpu,
    );
    unsafe { std::env::remove_var("LAIATH_DFLASH2_VERIFY_WIDTH") };
    let res = res.unwrap_or_else(|e| panic!("dflash2_generate (tune {tune:?}, fixed {fixed_w:?}) failed: {e}"));
    CutRun { ids: res.output_ids, rounds: res.rounds, stats: round.ctl.cut_stats.clone() }
}

/// RT-112: `dflash2_draft_step` at the same `slot.start` gives a bit-equal `slot.chosen[0]` at verify widths 2..=5 (the
/// draft chain's first token does not depend on `sel`); a mismatch is a draft-side defect, not a cut defect.
fn rt112_pre_assert(weights: &ModelWeights, draft: &DFlashWeights, gpu: &GpuDevice, eos: u32, prompt_ids: &[u32]) {
    let width = draft.block_size;
    let hidden = weights.hidden_size;
    let prompt_len = prompt_ids.len();
    let max_new_tokens = 16usize;
    let max_ctx = prompt_len + max_new_tokens + width;
    let target_layers = draft.target_layer_ids.clone();
    let thc_gpu = alloc_thc_gpu_bf16(target_layers.len(), hidden, max_ctx, gpu).expect("thc_gpu alloc");
    thc_gpu.copy_from_host(&thc_pattern(max_ctx * target_layers.len() * hidden)).expect("thc upload");
    let session_scratch = DFlash2SessionScratch { thc_gpu };
    let embd_dtype = laiath_core::model::weight_util::tensor_dtype(&weights.gguf, "token_embd.weight");
    let shared = DFlash2SharedScratch::alloc(
        width, width - 1, 1, hidden, weights.vocab_size,
        draft.config.selector_rank.expect("selector_rank"),
        draft.config.selector_top_k.expect("selector_top_k"),
        embd_dtype, weights.token_embd.as_ptr(), draft.mask_token_id, gpu,
    )
    .expect("DFlash2SharedScratch::alloc");
    let mut rctx = DFlash2RoundCtx::from_weights(draft, weights, eos).expect("round ctx");
    let mut output_ids = prompt_ids.to_vec();
    output_ids.push(prompt_ids[prompt_len / 2]); // an arbitrary anchor token
    let mut firsts: Vec<(usize, u32)> = Vec::new();
    for vw in 2..=5usize {
        rctx.verify_width = vw;
        let mut ctx = DFlashCtxCache::alloc(draft, width, max_ctx, gpu).expect("ctx alloc");
        let (_c, mut round) =
            DFlashRoundScratch::alloc_bf16_thc(draft, width, max_ctx, max_ctx, gpu).expect("round alloc");
        let mut slot = DFlash2SlotState {
            scratch_index: 0,
            phase: DFlash2Phase::ReadyToDraft,
            chosen: Vec::new(),
            block_ids_final: Vec::new(),
            pos_start: 0,
            ctx_len: 0,
            output_ids: output_ids.clone(),
            start: prompt_len,
            rounds: 0,
            acceptance_lengths: Vec::new(),
            stop_hit: None,
            max_new_tokens,
            max_length: prompt_len + max_new_tokens,
            prompt_len,
            stop_token_ids: Vec::new(),
            windowed_thc: false,
            snap_host_chain: Vec::new(),
            snap_host_chain_pending: None,
        };
        dflash2_draft_step(draft, weights, &rctx, &session_scratch, &shared, &mut ctx, &mut round, gpu, &mut slot)
            .unwrap_or_else(|e| panic!("dflash2_draft_step at verify_width {vw} failed: {e}"));
        assert_eq!(slot.chosen.len(), vw - 1, "verify_width {vw}: chosen length");
        firsts.push((vw, slot.chosen[0]));
    }
    for (vw, c) in &firsts[1..] {
        assert_eq!(*c, firsts[0].1, "RT-112 draft-side sel variance: chosen[0] at verify_width {vw} != at {}", firsts[0].0);
    }
}

#[laiath_test_macros::laiath_test(
    wl="ALL", suite="none", tier="T3", status="ignored", needs_gpu="inference",
    model="qwen4-35b-a3b", feature="M5-spec-decode,dflash2-batch", exe="none", api="none",
    judgment="deterministic-assert",
)]
#[test]
#[ignore] // requires DFLASH2_TARGET_GGUF (qwen4moe) + DFLASH2_DRAFT_GGUF + a real GPU
fn dflash2_generate_conf_cut_equiv() {
    unsafe { std::env::set_var("LAIATH_PREFILL_ONEDNN_DETERMINISTIC", "1") };
    let target_path = env_path("DFLASH2_TARGET_GGUF");
    let draft_path = env_path("DFLASH2_DRAFT_GGUF");
    let gpu = GpuDevice::init().expect("GPU init");
    let target_gguf = GgufFile::open(&target_path).expect("open target gguf");
    let tokenizer = Tokenizer::from_gguf(&target_gguf).expect("tokenizer");
    let mut weights = ModelWeights::load(&target_gguf, &gpu).expect("load target");
    weights.convert_layers_q8_to_soa(&gpu).expect("convert_layers_q8_to_soa");
    let draft = DFlashWeights::load(&draft_path, weights.vocab_size, &gpu).expect("load DFlash2 draft");
    assert!(draft.selector_hidden_proj.is_some(), "loaded draft is not a DFlash2 checkpoint");
    let width = draft.block_size;
    assert!(width >= 6, "block_size {width} < 6: the adaptive arms need widths above 5");
    let hidden = weights.hidden_size;
    let embd_dtype = laiath_core::model::weight_util::tensor_dtype(&weights.gguf, "token_embd.weight");
    let shared = DFlash2SharedScratch::alloc(
        width, width - 1, 1, hidden, weights.vocab_size,
        draft.config.selector_rank.expect("selector_rank"),
        draft.config.selector_top_k.expect("selector_top_k"),
        embd_dtype, weights.token_embd.as_ptr(), draft.mask_token_id, &gpu,
    )
    .expect("DFlash2SharedScratch::alloc");
    let rig = lk_rig(&weights, &gpu);

    // U17 prompt family 1: a repeated span (the continuation keeps repeating it).
    let span = "The barge number 7 travelled from Aldburg to Brissa carrying 2 crates, then the barge number 20 \
                travelled from Brissa to Corvane carrying 3 crates. ";
    let prompt_ids = tokenizer.encode(&span.repeat(3));
    let prompt_len = prompt_ids.len();
    assert!(prompt_len >= 32 && prompt_len + CC_NEW_TOKENS + width < LK_MAX_CTX, "prompt: {prompt_len} tokens");
    let eos = tokenizer.eos_token_id;

    // RT-112 pre-assert first: a draft-side width variance is not a cut defect.
    rt112_pre_assert(&weights, &draft, &gpu, eos, &prompt_ids);

    let tune = |conf: f32| Tune { lookup: LookupMode::Off, conf: Some(conf), ..Tune::default() };

    // (C) adaptive, lookup off, conf = 1.0: strict cut, every drafter round verifies 1 draft (m = 2). Explore rounds are
    // never cut (they measure min(cur+2, max_w)), so C turns the explore cadence off (`explore = u32::MAX`) to make
    // "every verify at m = 2" exact (except the max_tokens tail rounds, which verify at their clamped width, FIX5).
    let c_tune = Tune { explore: u32::MAX, ..tune(1.0) };
    let c = cut_run(&weights, &draft, &gpu, &shared, &rig, eos, &prompt_ids, c_tune, None, CC_NEW_TOKENS);
    println!("C: rounds={} cut={} m_hist={:?}", c.rounds, c.stats.cut, c.stats.m_hist);
    // (D) fixed width 2.
    let d = cut_run(&weights, &draft, &gpu, &shared, &rig, eos, &prompt_ids, Tune::default(), Some(2), CC_NEW_TOKENS);
    println!("D: rounds={} m_hist={:?}", d.rounds, d.stats.m_hist);
    // (i) same chain prefix (RT-96) and the same m = 2 verify.
    if let Some(i) = c.ids.iter().zip(&d.ids).position(|(x, y)| x != y) {
        println!("first differing output index {i} (prompt_len {prompt_len}): C {} D {}", c.ids[i], d.ids[i]);
    }
    assert_eq!(c.ids, d.ids, "conf=1.0 cut output differs from the fixed-width-2 run");
    // (ii) every C verify at m = 2, and at least one round was cut from a picked width above 2.
    assert!(c.stats.cut >= 1, "no round was cut (a cut needs a picked width > 2)");
    // every C verify at m = 2, except the max_tokens tail rounds, which verify at their clamped width (q4m_verify_width, FIX5).
    assert_eq!((c.stats.m_hist[1] + c.stats.m_hist[2]) as usize, c.rounds,
        "C: every round verified at m = 2 (m = 1 only on the max_tokens tail, FIX5): {:?}", c.stats.m_hist);
    assert!(c.stats.m_hist[1] <= 2, "C: m = 1 outside the max_tokens tail (at most starts cap_idx-1, cap_idx): {:?}",
        c.stats.m_hist);
    assert!(c.stats.m_hist[3..].iter().all(|&n| n == 0), "C verified above m = 2: {:?}", c.stats.m_hist);

    // (B) conf = 0.95, lookup off: cut rounds beside rounds verified above m = 2, and no bail (an Err panics in cut_run).
    let b = cut_run(&weights, &draft, &gpu, &shared, &rig, eos, &prompt_ids, tune(0.95), None, CC_NEW_TOKENS);
    println!("B: rounds={} cut={} m_hist={:?}", b.rounds, b.stats.cut, b.stats.m_hist);
    assert!(b.stats.cut >= 1, "conf=0.95: no cut round {:?}", b.stats);
    assert!(b.stats.m_hist[3..].iter().any(|&n| n > 0), "conf=0.95: no round verified above m = 2: {:?}", b.stats.m_hist);

    // (E) RT-121: a fixed width never cuts, with conf = 1.0 set in the tune.
    let e = cut_run(&weights, &draft, &gpu, &shared, &rig, eos, &prompt_ids, tune(1.0), Some(4), 24);
    println!("E: rounds={} cut={} m_hist={:?}", e.rounds, e.stats.cut, e.stats.m_hist);
    assert_eq!(e.stats.cut, 0, "fixed width 4: a round was cut");
    // every verify at m = 4, except the max_tokens tail rounds, which verify at their clamped width (q4m_verify_width, FIX5).
    assert_eq!(e.stats.m_hist[1..=4].iter().sum::<u32>() as usize, e.rounds,
        "fixed width 4: every verify at m = 4 (narrower only on the max_tokens tail, FIX5): {:?}", e.stats.m_hist);
    assert!(e.stats.m_hist[1] <= 2 && e.stats.m_hist[2] <= 1 && e.stats.m_hist[3] <= 1,
        "fixed width 4: a narrowed round outside the max_tokens tail: {:?}", e.stats.m_hist);
}
