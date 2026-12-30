// Copyright (C) 2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0

//! Gemma 4 batched N x M verify and batched draft: equivalence, launch count,
//! work-item scaling and run-to-run identity.
//!
//! Evidence formulas: `.laiath/tasks/12-25-gemma4-assistant-mtp/plan.md` section
//! 16.4 (EQUIV, LAUNCH, ITEMS, R2R); cases V15, V16, V17 of that task.
//!
//! Gate (a missing variable is a failure, never a skip): `LAIATH_TEST_GPU=1`,
//! `LAIATH_TEST_GEMMA4_GGUF` (target), `LAIATH_TEST_GEMMA4_MTP_GGUF` (published
//! draft). The launch/items tests also need `LAIATH_TRACE_KERNELS=1` and an
//! absolute `LAIATH_TRACE_FILE`; the R2R test needs an absolute
//! `LAIATH_TEST_G4CB_R2R_SHA`. Run with `--test-threads=1`.
//!
//! State model: a "copy" of a prefilled state is a second prefilled cache of the
//! same prompt; between arms a session is rewound by resetting `Session::pos`
//! (paged KV rows at positions >= pos are never attended). Sessions that run
//! with `skip_row0` (the driver's first round) start at `prompt_len - 1`, whose
//! KV row is the one the prefill wrote and no arm overwrites.

#![cfg(feature = "sycl")]

use std::collections::BTreeSet;
use std::io::{Read, Seek, SeekFrom};
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::{Mutex, MutexGuard, OnceLock};

use laiath_cache::cache::Session;
use laiath_cache::LayerType;
use laiath_engine_base::model::drafts::gemma4_mtp::{
    batched_mtp_draft_step_gemma4_n_sessions, mtp_post_projection_batched, Gemma4BatchedDraftInput,
    Gemma4DraftPrevHidden, Gemma4MtpEmbedSource, MtpBatchedScratchGemma4, MtpMainKvSideChannel,
};
use laiath_engine_base::model::forward::int4::{
    batched_verify_n_sessions_m_gemma4, batched_verify_n_sessions_m_gemma4_rows, decode_step_gemma4,
    prefill_with_cache_gemma4, verify_seq_gemma4, verify_seq_gemma4_rows, DecodeOpts, GpuSessionCache,
    VerifyRowsWant,
};
use laiath_engine_base::model::gguf::GgufFile;
use laiath_engine_base::model::generate::argmax;
use laiath_engine_base::model::mtp_gemma4::MtpHeadWeightsGemma4Soa;
use laiath_engine_base::model::tokenizer::{ChatMessage, Tokenizer};
use laiath_engine_base::model::utils::g4_batch_rowloop_hits;
use laiath_engine_base::model::weight_util::tensor_dtype;
use laiath_engine_base::model::weights::ModelWeights;
use laiath_kernels::gpu::GpuDevice;

// ---------------------------------------------------------------------------
// Verdict constants (fixed here, never read from a trace shape).
// ---------------------------------------------------------------------------

const NEAR_TIE_MARGIN: f32 = 3.5;
const MATRIX_N: [usize; 3] = [1, 2, 4];
const MATRIX_M: [usize; 2] = [2, 3];
const RAGGED_M: [usize; 4] = [1, 2, 3, 3];
/// Sessions 1 and 3 run with the seed-row skip in the ragged arms (never the
/// M==1 session 0).
const RAGGED_SKIP: [bool; 4] = [false, true, false, true];
const ROLLBACK_ACCEPTS: [usize; 4] = [0, 1, 2, 3];
const ABOVE_CAP_M: usize = 8;
/// Uniform (n, mx) launch configurations; the first one is the items base.
const LAUNCH_CFGS: [(usize, usize); 11] =
    [(1, 1), (2, 1), (4, 1), (1, 2), (2, 2), (4, 2), (1, 3), (2, 3), (4, 3), (1, 8), (4, 8)];
const DRAFT_N: [usize; 3] = [1, 2, 4];
const MIXED_SPEC_K: [[usize; 4]; 2] = [[2, 1, 2, 2], [2, 1, 1, 1]];
const M1_ROUNDS: usize = 16;
const R2R_REPEATS: usize = 3;
const MAX_CONTEXT: usize = 4096;
const EOS_ID: u32 = 1;

/// SDP query rows per row group (< 8). The kernel reports it through
/// `laiath_esimd_gemma4_sdp_paged_nsess_row_group`, not through the trace shape.
const SDP_ROW_GROUP: Option<u64> = Some(4);
const GROUPED_TILE: u64 = 4;
const GROUPED_LANES: u64 = 16;
const GROUPED_GATE_UP_ROWS_PER_ITEM: u64 = 2;
const GROUPED_DOWN_ROWS_PER_ITEM: u64 = 4;
const BF16IN_M_TILE: u64 = 32;
/// Register tile of the Q8_0 m-grid entry: 16 for the tied LM head
/// (nrows >= 65536), 4 for every other shape.
const MGRID_TILE_DENSE: u64 = 4;
const MGRID_TILE_LM_HEAD: u64 = 16;

const SDP_P1: &str = "laiath_esimd_gemma4_sdp_paged_nsess_mrows";
const SDP_MERGE: &str = "laiath_esimd_gemma4_sdp_paged_nsess_merge";
const KV_WRITE: &str = "laiath_kv_write_pos_bf16_paged_m_nsess_ragged";
const GATHER_Q8: &str = "laiath_gather_rows_q8_0_scaled_f32";
/// Split (scales, values) form of the same gather, for a SOA embedding table.
const GATHER_Q8_SOA: &str = "laiath_gather_rows_q8_0_soa_scaled_f32";
const GATHER_STRIDED: &str = "laiath_gather_rows_f32_strided";
const MGRID: &str = "laiath_esimd_dequant_matvec_q8_0_soa_aosparity_m";
const BUCKET: &str = "laiath_moe_bucket_topk_active";
const GROUPED_GATE_UP: &str = "laiath_esimd_moe_grouped_gate_up_geglu_q4k_soa_bf16in";
const GROUPED_DOWN_Q5: &str = "laiath_esimd_moe_grouped_down_q5_1_soa";
const GROUPED_DOWN_Q8: &str = "laiath_esimd_moe_grouped_down_q8_0_soa";
const WEIGHTED_SUM: &str = "laiath_moe_weighted_sum_f32_m_rows";
const BF16IN_M: &str = "laiath_esimd_dequant_matvec_q8_0_soa_bf16in_m";
const ARGMAX_SESS: &str = "laiath_argmax_f32_m_sessmask";

/// Every entry must appear under the call tags; one of the two gather forms is
/// enough for the Q8_0 gather.
const COVER: &[&[&str]] = &[
    &[SDP_P1],
    &[SDP_MERGE],
    &[KV_WRITE],
    &[GATHER_Q8, GATHER_Q8_SOA],
    &[GATHER_STRIDED],
    &[MGRID],
    &[BUCKET],
    &[GROUPED_GATE_UP],
    &[GROUPED_DOWN_Q5],
    &[GROUPED_DOWN_Q8],
    &[ARGMAX_SESS],
    &[WEIGHTED_SUM],
    &[BF16IN_M],
];

const FALLBACK: &[&str] = &[
    "laiath_esimd_gqa_attention_bf16_kv_decode_multiq_v2_lgrf_paged",
    "laiath_kv_write_pos_bf16_paged_m",
    "laiath_argmax_f32",
    "laiath_dequant_matvec_q4_k_soa_aosparity",
    "laiath_dequant_matvec_q5_k_soa_aosparity",
    "laiath_esimd_dequant_matvec_q6_k_soa_aosparity",
    "laiath_esimd_dequant_matvec_q8_0_soa_aosparity_esimd",
    "laiath_esimd_dequant_matvec_q8_0",
    "laiath_scaled_add_ptr",
    "laiath_esimd_moe_gate_up_geglu_q4k_fused_soa_bf16in_rows4",
    "laiath_esimd_moe_gate_up_geglu_q4k_fused_soa_bf16in",
    "laiath_esimd_dequant_matvec_q5_1_soa_batched_perbatch",
    "laiath_esimd_dequant_matvec_q8_0_soa_batched_perbatch",
    "laiath_moe_bucket_topk",
];

/// Kernels whose in-kernel loops are reviewed (reduction axis or register tile):
/// the new batched entries plus the existing kernels on the path
/// (design-alignment rows of the task).
const REVIEWED: &[&str] = &[
    SDP_P1,
    SDP_MERGE,
    KV_WRITE,
    GATHER_Q8,
    GATHER_Q8_SOA,
    GATHER_STRIDED,
    MGRID,
    BUCKET,
    GROUPED_GATE_UP,
    GROUPED_DOWN_Q5,
    GROUPED_DOWN_Q8,
    "laiath_esimd_rms_norm",
    "laiath_esimd_add",
    "laiath_esimd_geglu",
    "laiath_esimd_logit_softcap",
    "laiath_esimd_mul_scalar",
    "laiath_rope_neox",
    "laiath_rope_neox_proportional",
    "laiath_softmax_then_topk_renorm_batched",
    "laiath_matvec_f32_batched",
    "laiath_gather_rows_f32_to_bf16",
    "laiath_esimd_f32_to_bf16_copy",
    WEIGHTED_SUM,
    ARGMAX_SESS,
    "laiath_argmax_f32_m",
    BF16IN_M,
    "laiath_zero",
];

/// Row-carrying kernels whose work-items `cb_items_scaling` checks.
const ITEMS: &[&[&str]] = &[
    &[SDP_P1],
    &[SDP_MERGE],
    &[KV_WRITE],
    &[GATHER_Q8, GATHER_Q8_SOA],
    &[GATHER_STRIDED],
    &[MGRID],
    &[GROUPED_GATE_UP],
    &[GROUPED_DOWN_Q5],
    &[GROUPED_DOWN_Q8],
    &[WEIGHTED_SUM],
    &[BF16IN_M],
];

// ---------------------------------------------------------------------------
// Shared GPU pass
// ---------------------------------------------------------------------------

static LIVE_CACHES: AtomicUsize = AtomicUsize::new(0);
static LIVE_CACHES_MAX: AtomicUsize = AtomicUsize::new(0);

struct LiveGuard;

impl LiveGuard {
    fn new() -> Self {
        let now = LIVE_CACHES.fetch_add(1, Ordering::SeqCst) + 1;
        LIVE_CACHES_MAX.fetch_max(now, Ordering::SeqCst);
        LiveGuard
    }
}

impl Drop for LiveGuard {
    fn drop(&mut self) {
        LIVE_CACHES.fetch_sub(1, Ordering::SeqCst);
    }
}

struct Model {
    gpu: GpuDevice,
    weights: ModelWeights,
    mtp: MtpHeadWeightsGemma4Soa,
    prompts: Vec<Vec<u32>>,
    embed_dtype: u32,
}

/// One prefilled session.
struct Sess {
    session: Session,
    cache: GpuSessionCache,
    prompt: Vec<u32>,
    first_pred: u32,
    /// Prefill hidden of the last prompt token (seeds the draft).
    hidden: Vec<f32>,
    _live: LiveGuard,
}

struct Ctx {
    model: Model,
    /// The batched arms.
    base: Vec<Sess>,
    /// Copies of the same prefill states for the solo (N=1) and reference runs.
    copy: Vec<Sess>,
}

// SAFETY: the tests run with --test-threads=1 and every access goes through the
// mutex; the device handles are process-wide and not tied to a thread.
unsafe impl Send for Ctx {}

fn env_required(name: &str) -> String {
    std::env::var(name).unwrap_or_else(|_| panic!("{name} must be set for this test"))
}

/// Four distinct chat prompts of different lengths; the last one is longer than
/// the 1024-token sliding window.
fn build_prompts(tok: &Tokenizer) -> Vec<Vec<u32>> {
    let targets: [usize; 4] = [0, 200, 500, 1200];
    let topics = [
        "Explain why the sky is blue.",
        "Write a Python function that merges two sorted lists, then explain it.",
        "Describe how ocean tides work and why there are two high tides a day.",
        "Summarize the history of the printing press and its effect on literacy.",
    ];
    topics
        .iter()
        .zip(targets)
        .map(|(topic, target)| {
            let mut text = topic.to_string();
            let mut line = 0usize;
            loop {
                let ids = tok.apply_chat_template(&[ChatMessage::user(&text)], true, Some(false));
                if ids.len() > target {
                    return ids;
                }
                line += 1;
                text.push_str(&format!("\nNote {line}: keep point {line} short and concrete. {topic}"));
            }
        })
        .collect()
}

fn ctx() -> MutexGuard<'static, Ctx> {
    static CTX: OnceLock<Mutex<Ctx>> = OnceLock::new();
    CTX.get_or_init(|| {
        assert_eq!(env_required("LAIATH_TEST_GPU"), "1", "LAIATH_TEST_GPU must be 1");
        let path = env_required("LAIATH_TEST_GEMMA4_GGUF");
        let draft_path = env_required("LAIATH_TEST_GEMMA4_MTP_GGUF");
        let gpu = GpuDevice::init().expect("GPU init");
        let gguf = GgufFile::open(&path).expect("open target");
        let tok = Tokenizer::from_gguf(&gguf).expect("tokenizer");
        let prompts = build_prompts(&tok);
        assert!(prompts[3].len() > 1024, "longest prompt must exceed the sliding window");
        let mut weights = ModelWeights::load(&gguf, &gpu).expect("load target");
        weights.convert_layers_q8_to_soa(&gpu).expect("convert_layers_q8_to_soa");
        let mtp = MtpHeadWeightsGemma4Soa::load(&draft_path, &gpu).expect("load draft");
        let embed_dtype = tensor_dtype(&weights.gguf, "token_embd.weight");
        let model = Model { gpu, weights, mtp, prompts, embed_dtype };
        Mutex::new(Ctx { model, base: Vec::new(), copy: Vec::new() })
    })
    .lock()
    .unwrap_or_else(|e| e.into_inner())
}

fn prefill(model: &Model, prompt: &[u32]) -> Sess {
    let w = &model.weights;
    let live = LiveGuard::new();
    let mut session = Session::new_paged(&w.layer_types, 8, 256, MAX_CONTEXT, w.config.gdn_geometry());
    let mut cache = GpuSessionCache::from_session_standalone(&session, w, &model.gpu).expect("session cache");
    if let Some(coord) = cache.coord.clone() {
        cache.allocate_paged_blocks(&coord, prompt.len()).expect("allocate blocks");
    }
    let pre = prefill_with_cache_gemma4(w, prompt, &mut session, &model.gpu, Some(&mut cache)).expect("prefill");
    Sess {
        session,
        cache,
        prompt: prompt.to_vec(),
        first_pred: argmax(&pre.logits),
        hidden: pre.hidden_state.expect("prefill hidden"),
        _live: live,
    }
}

fn prefill_set(model: &Model) -> Vec<Sess> {
    model.prompts.iter().map(|p| prefill(model, p)).collect()
}

impl Ctx {
    fn ensure_base(&mut self) {
        if self.base.is_empty() {
            self.base = prefill_set(&self.model);
        }
    }

    fn ensure_copy(&mut self) {
        if self.copy.is_empty() {
            self.copy = prefill_set(&self.model);
        }
    }
}

/// Set every session to its arm start: `prompt_len`, or `prompt_len - 1` when
/// the arm skips that session's seed-row write.
fn rewind(set: &mut [Sess], skip: &[bool]) {
    for (i, s) in set.iter_mut().enumerate() {
        let skipped = skip.get(i).copied().unwrap_or(false);
        s.session.pos = s.prompt.len() - usize::from(skipped);
    }
}

/// `m` real token ids of session `s` for arm `arm`, so two arms never write the
/// same KV content; a skipped seed row is the last prompt token.
fn stream(s: &Sess, arm: usize, m: usize, skip: bool) -> Vec<u32> {
    let len = s.prompt.len();
    let mut t: Vec<u32> = (0..m).map(|j| s.prompt[(1 + arm * 9 + j) % len]).collect();
    if skip {
        t[0] = s.prompt[len - 1];
    }
    t
}

/// One row of a verify result: next token and the post-norm hidden bits (the LM
/// head input, so equal bits mean equal logit rows).
#[derive(Clone, PartialEq, Eq, Debug)]
struct Row {
    token: u32,
    hidden: Vec<u32>,
}

fn bits(v: &[f32]) -> Vec<u32> {
    v.iter().map(|x| x.to_bits()).collect()
}

/// One batched call over the sessions `idx` (ascending), `tokens[k]` / `skip[k]`
/// belonging to `idx[k]`. Advances each session's `pos`.
fn verify_batched(model: &Model, set: &mut [Sess], idx: &[usize], tokens: &[Vec<u32>], skip: &[bool]) -> Vec<Vec<Row>> {
    let mut sessions: Vec<&mut Session> = Vec::with_capacity(idx.len());
    let mut caches: Vec<&mut GpuSessionCache> = Vec::with_capacity(idx.len());
    for (i, s) in set.iter_mut().enumerate() {
        if idx.contains(&i) {
            sessions.push(&mut s.session);
            caches.push(&mut s.cache);
        }
    }
    assert_eq!(sessions.len(), idx.len(), "session index out of range");
    let mask_eos = vec![false; idx.len()];
    let out = batched_verify_n_sessions_m_gemma4(
        &model.weights, tokens, &mut sessions, &mut caches, &model.gpu, EOS_ID, &mask_eos, true, skip,
    )
    .expect("batched verify");
    assert_eq!(out.len(), idx.len(), "one result per session");
    out.into_iter()
        .zip(tokens)
        .map(|(r, t)| {
            let hidden = r.hidden_states.expect("want_hidden");
            assert_eq!(r.next_tokens.len(), t.len(), "one next token per row");
            assert_eq!(hidden.len(), t.len(), "one hidden per row");
            r.next_tokens
                .into_iter()
                .zip(hidden)
                .map(|(token, h)| Row { token, hidden: bits(&h) })
                .collect()
        })
        .collect()
}

/// The same entry with one session.
fn verify_solo(model: &Model, set: &mut [Sess], i: usize, tokens: &[u32], skip: bool) -> Vec<Row> {
    verify_batched(model, set, &[i], &[tokens.to_vec()], &[skip]).remove(0)
}

fn count_equal(a: &[Row], b: &[Row]) -> usize {
    a.iter().zip(b).filter(|(x, y)| x == y).count()
}

fn top2_gap(logits: &[f32]) -> f32 {
    let (mut a, mut b) = (f32::NEG_INFINITY, f32::NEG_INFINITY);
    for &x in logits {
        if x > a {
            b = a;
            a = x;
        } else if x > b {
            b = x;
        }
    }
    a - b
}

/// Reference top-2 logit gap at row `j` of `tokens` from position `start`,
/// by sequential decode on a throwaway copy of the prefill state.
fn reference_gap(model: &Model, prompt: &[u32], start: usize, tokens: &[u32], j: usize) -> f32 {
    let mut s = prefill(model, prompt);
    s.session.pos = start;
    let mut gap = f32::INFINITY;
    for &t in &tokens[..=j] {
        let r = decode_step_gemma4(
            &model.weights, t, &mut s.session, &model.gpu, Some(&mut s.cache), DecodeOpts::default(),
        )
        .expect("reference decode");
        gap = top2_gap(&r.logits);
    }
    gap
}

fn print_mem() {
    let max = LIVE_CACHES_MAX.load(Ordering::SeqCst);
    println!("CB_MEM live_caches_max={max}");
    assert!(max <= 9, "live session caches {max} exceed the bound of 9");
}

// ---------------------------------------------------------------------------
// Draft calls (the only place that touches the batched draft API)
// ---------------------------------------------------------------------------

/// The frozen main-KV view of a session (layer 28 = last sliding-window layer,
/// layer 29 = last full-attention layer), as the engine builds it.
fn side_channel(s: &Sess, layer_types: &[LayerType]) -> MtpMainKvSideChannel {
    assert_eq!(layer_types.len(), 30, "Gemma 4 26B has 30 layers");
    assert_eq!(layer_types[28], LayerType::SlidingWindow);
    assert_eq!(layer_types[29], LayerType::FullAttention);
    let swa = s.cache.sub_idx(28);
    let fa = s.cache.sub_idx(29);
    let backing = s.cache.fa_backing.as_ref().expect("fa_backing");
    let bt = s.cache.fa_block_tables_dev.as_ref().expect("block tables");
    MtpMainKvSideChannel {
        swa_k_pool: backing.k_mut_ptr(swa),
        swa_v_pool: backing.v_mut_ptr(swa),
        swa_block_table_dev: bt[swa].as_ptr(),
        swa_fa_rank: swa as i32,
        fa_k_pool: backing.k_mut_ptr(fa),
        fa_v_pool: backing.v_mut_ptr(fa),
        fa_block_table_dev: bt[fa].as_ptr(),
        fa_fa_rank: fa as i32,
        page_size: s.cache.page_size as i32,
        blocks_per_session: bt[0].len() as i32,
    }
}

/// Per session: draft-0 (token, hidden bits) and, for spec_k 2, draft-1.
struct Chain {
    d0: Vec<(u32, Vec<u32>)>,
    d1: Vec<Option<(u32, Vec<u32>)>>,
}

/// Draft 0 over the sessions `idx`, one batched post-projection, draft 1 over the
/// sessions whose `spec_k` is 2.
fn draft_chain(
    model: &Model,
    set: &[Sess],
    idx: &[usize],
    spec_k: &[usize],
    buf: &mut MtpBatchedScratchGemma4,
) -> Chain {
    let w = &model.weights;
    let n = idx.len();
    let channels: Vec<MtpMainKvSideChannel> =
        idx.iter().map(|&i| side_channel(&set[i], &w.layer_types)).collect();
    let embed = Gemma4MtpEmbedSource::MainEmbed {
        bytes: &w.token_embd_cpu,
        dtype: model.embed_dtype,
        hidden: w.hidden_size,
        device_soa: w.output_soa.as_ref().map(|(s, v)| (s, v)),
    };
    let inputs0: Vec<Gemma4BatchedDraftInput<'_>> = idx
        .iter()
        .zip(&channels)
        .map(|(&i, side_channel)| {
            let s = &set[i];
            let pos = s.prompt.len() - 1;
            Gemma4BatchedDraftInput {
                prev_hidden: Gemma4DraftPrevHidden::Host(&s.hidden),
                prev_token_id: s.prompt[pos],
                draft_pos: pos,
                kv_seq_k: Some(pos.max(1)),
                side_channel,
            }
        })
        .collect();
    let out0 = batched_mtp_draft_step_gemma4_n_sessions(&model.mtp, &inputs0, buf, &model.gpu, embed)
        .expect("draft 0");
    assert_eq!(out0.len(), n);
    let d0: Vec<(u32, Vec<u32>)> = out0
        .iter()
        .map(|r| (r.token_id, bits(r.hidden_state.as_ref().expect("draft-0 hidden"))))
        .collect();
    let mut d1: Vec<Option<(u32, Vec<u32>)>> = vec![None; n];
    let subset: Vec<usize> = (0..n).filter(|&k| spec_k[k] == 2).collect();
    if !subset.is_empty() {
        mtp_post_projection_batched(&model.mtp, &model.gpu, buf, n).expect("post projection");
        let inputs1: Vec<Gemma4BatchedDraftInput<'_>> = subset
            .iter()
            .map(|&k| {
                let pos = set[idx[k]].prompt.len() - 1;
                Gemma4BatchedDraftInput {
                    prev_hidden: Gemma4DraftPrevHidden::PostProjection { row: k },
                    prev_token_id: d0[k].0,
                    draft_pos: pos + 1,
                    kv_seq_k: Some(pos.max(1)),
                    side_channel: &channels[k],
                }
            })
            .collect();
        let out1 = batched_mtp_draft_step_gemma4_n_sessions(&model.mtp, &inputs1, buf, &model.gpu, embed)
            .expect("draft 1");
        assert_eq!(out1.len(), subset.len());
        for (&k, r) in subset.iter().zip(&out1) {
            d1[k] = Some((r.token_id, bits(r.hidden_state.as_ref().expect("draft-1 hidden"))));
        }
    }
    Chain { d0, d1 }
}

fn draft_scratch(model: &Model, n: usize) -> MtpBatchedScratchGemma4 {
    MtpBatchedScratchGemma4::alloc(&model.gpu, &model.mtp, model.weights.hidden_size, n).expect("draft scratch")
}

// ---------------------------------------------------------------------------
// V15: equivalence
// ---------------------------------------------------------------------------

#[laiath_test_macros::laiath_test(
    wl="ALL", suite="none", tier="T3", status="active", needs_gpu="inference",
    model="gemma4", feature="M3-batching", exe="none", api="none",
    judgment="deterministic-assert",
)]
#[test]
fn cb_verify_equiv_matrix() {
    let mut guard = ctx();
    guard.ensure_base();
    guard.ensure_copy();
    let Ctx { model, base, copy } = &mut *guard;
    let mut all_ok = true;
    let mut arm = 0usize;
    for &n in &MATRIX_N {
        for &m in &MATRIX_M {
            arm += 1;
            let idx: Vec<usize> = (0..n).collect();
            let tokens: Vec<Vec<u32>> = idx.iter().map(|&i| stream(&base[i], arm, m, false)).collect();
            rewind(base, &[]);
            let batched = verify_batched(model, base, &idx, &tokens, &vec![false; n]);
            let (mut bits_ok, mut ref_ok, mut neartie) = (0usize, 0usize, 0usize);
            for i in 0..n {
                rewind(copy, &[]);
                let solo = verify_solo(model, copy, i, &tokens[i], false);
                bits_ok += count_equal(&batched[i], &solo);
                rewind(copy, &[]);
                let start = copy[i].session.pos;
                let s = &mut copy[i];
                let reference = verify_seq_gemma4(
                    &model.weights, &tokens[i], &mut s.session, &model.gpu, Some(&mut s.cache),
                    start, EOS_ID, false, false, false,
                )
                .expect("verify_seq_gemma4");
                for j in 0..m {
                    if batched[i][j].token == reference.next_tokens[j] {
                        ref_ok += 1;
                    } else {
                        let gap = reference_gap(model, &copy[i].prompt, start, &tokens[i], j);
                        println!("CB_REF_DIFF n={n} m={m} session={i} row={j} gap={gap}");
                        if gap < NEAR_TIE_MARGIN {
                            ref_ok += 1;
                            neartie += 1;
                        }
                    }
                }
            }
            println!("CB_EQUIV n={n} m={m} rows={} bits_ok={bits_ok} ref_ok={ref_ok} neartie={neartie}", n * m);
            all_ok &= bits_ok == n * m && ref_ok == n * m;
        }
    }
    print_mem();
    assert!(all_ok, "a batched row differs from its solo call or from the reference");
}

#[laiath_test_macros::laiath_test(
    wl="ALL", suite="none", tier="T3", status="active", needs_gpu="inference",
    model="gemma4", feature="M3-batching", exe="none", api="none",
    judgment="deterministic-assert",
)]
#[test]
fn cb_verify_ragged_mixed() {
    let mut guard = ctx();
    guard.ensure_base();
    guard.ensure_copy();
    let Ctx { model, base, copy } = &mut *guard;
    let tokens: Vec<Vec<u32>> =
        (0..4).map(|i| stream(&base[i], 20, RAGGED_M[i], RAGGED_SKIP[i])).collect();
    rewind(base, &RAGGED_SKIP);
    let batched = verify_batched(model, base, &[0, 1, 2, 3], &tokens, &RAGGED_SKIP);
    let mut bits_ok = 0;
    for i in 0..4 {
        rewind(copy, &RAGGED_SKIP);
        let solo = verify_solo(model, copy, i, &tokens[i], RAGGED_SKIP[i]);
        bits_ok += count_equal(&batched[i], &solo);
    }
    let rows: usize = RAGGED_M.iter().sum();
    println!("CB_RAGGED rows={rows} bits_ok={bits_ok}");
    print_mem();
    assert_eq!(bits_ok, rows);
}

/// Host logits rows of a mixed-M batch (M = {3, 1}) with one and with both sessions sampled: each session's rows are
/// bit-equal to the rows of the same entry run for that session alone (the split of the one device-to-host copy), and
/// agree with `verify_seq_gemma4_rows` row by row (same argmax outside a near-tie).
#[laiath_test_macros::laiath_test(
    wl="ALL", suite="none", tier="T3", status="active", needs_gpu="inference",
    model="gemma4", feature="M3-batching", exe="none", api="none",
    judgment="deterministic-assert",
)]
#[test]
fn cb_verify_rows_mixed_m() {
    const M: [usize; 2] = [3, 1];
    let mut guard = ctx();
    guard.ensure_base();
    guard.ensure_copy();
    let Ctx { model, base, copy } = &mut *guard;
    let vocab = model.weights.vocab_size;
    let tokens: Vec<Vec<u32>> = (0..2).map(|i| stream(&base[i], 60, M[i], false)).collect();

    // Per session: the rows of the batched entry run alone, after the reference check.
    let solo: Vec<Vec<u32>> = (0..2)
        .map(|i| {
            rewind(copy, &[]);
            let s = &mut copy[i];
            let (_, rows) = batched_verify_n_sessions_m_gemma4_rows(
                &model.weights, &tokens[i..=i], &mut [&mut s.session], &mut [&mut s.cache], &model.gpu, EOS_ID,
                &[false], true, &[false], &[VerifyRowsWant::HostRows],
            )
            .expect("solo batched verify");
            let alone = rows[0].rows.clone().expect("solo rows");
            assert_eq!(alone.len(), M[i] * vocab);

            rewind(copy, &[]);
            let s = &mut copy[i];
            let start = s.session.pos;
            let (_, reference) = verify_seq_gemma4_rows(
                &model.weights, &tokens[i], &mut s.session, &model.gpu, Some(&mut s.cache), start, EOS_ID,
                false, false, false, VerifyRowsWant::HostRows,
            )
            .expect("verify_seq_gemma4_rows");
            let reference = reference.rows.expect("reference rows");
            assert_eq!(reference.len(), alone.len());
            for (j, (a, r)) in alone.chunks_exact(vocab).zip(reference.chunks_exact(vocab)).enumerate() {
                let gap = top2_gap(r);
                assert!(argmax(a) == argmax(r) || gap < NEAR_TIE_MARGIN, "session {i} row {j}: gap={gap}");
            }
            bits(&alone)
        })
        .collect();

    for want in [[VerifyRowsWant::HostRows, VerifyRowsWant::None], [VerifyRowsWant::HostRows; 2]] {
        rewind(base, &[]);
        let (first, rest) = base.split_at_mut(1);
        let (a, b) = (&mut first[0], &mut rest[0]);
        let (_, rows) = batched_verify_n_sessions_m_gemma4_rows(
            &model.weights, &tokens, &mut [&mut a.session, &mut b.session], &mut [&mut a.cache, &mut b.cache],
            &model.gpu, EOS_ID, &[false; 2], true, &[false; 2], &want,
        )
        .expect("batched verify");
        assert_eq!(rows.len(), 2);
        for i in 0..2 {
            match (&rows[i].rows, want[i]) {
                (None, VerifyRowsWant::None) => {}
                (Some(r), VerifyRowsWant::HostRows) => assert!(bits(r) == solo[i], "session {i} rows differ"),
                (got, _) => panic!("session {i}: rows present = {}, against the request", got.is_some()),
            }
        }
    }
    print_mem();
}

#[laiath_test_macros::laiath_test(
    wl="ALL", suite="none", tier="T3", status="active", needs_gpu="inference",
    model="gemma4", feature="M3-batching", exe="none", api="none",
    judgment="deterministic-assert",
)]
#[test]
fn cb_rollback_mixed_accept() {
    let mut guard = ctx();
    guard.ensure_base();
    guard.ensure_copy();
    let Ctx { model, base, copy } = &mut *guard;
    let idx = [0usize, 1, 2, 3];
    let first: Vec<Vec<u32>> = idx.iter().map(|&i| stream(&base[i], 30, 3, false)).collect();
    let next: Vec<Vec<u32>> = idx.iter().map(|&i| stream(&base[i], 31, 3, false)).collect();
    let no_skip = [false; 4];
    rewind(base, &[]);
    let starts: Vec<usize> = base.iter().map(|s| s.session.pos).collect();
    verify_batched(model, base, &idx, &first, &no_skip);
    for i in idx {
        base[i].session.pos = starts[i] + ROLLBACK_ACCEPTS[i];
    }
    let batched = verify_batched(model, base, &idx, &next, &no_skip);
    let mut ok = 0;
    for i in idx {
        rewind(copy, &[]);
        let start = copy[i].session.pos;
        verify_solo(model, copy, i, &first[i], false);
        copy[i].session.pos = start + ROLLBACK_ACCEPTS[i];
        let solo = verify_solo(model, copy, i, &next[i], false);
        ok += usize::from(batched[i] == solo);
    }
    println!("CB_ROLLBACK sessions=4 ok={ok}");
    print_mem();
    assert_eq!(ok, 4);
}

#[laiath_test_macros::laiath_test(
    wl="ALL", suite="none", tier="T3", status="active", needs_gpu="inference",
    model="gemma4", feature="M3-batching", exe="none", api="none",
    judgment="deterministic-assert",
)]
#[test]
fn cb_verify_above_cap() {
    let mut guard = ctx();
    guard.ensure_base();
    guard.ensure_copy();
    let Ctx { model, base, copy } = &mut *guard;
    let idx = [0usize, 1, 2, 3];
    let tokens: Vec<Vec<u32>> = idx.iter().map(|&i| stream(&base[i], 40, ABOVE_CAP_M, false)).collect();
    rewind(base, &[]);
    let batched = verify_batched(model, base, &idx, &tokens, &[false; 4]);
    let mut bits_ok = 0;
    for i in idx {
        rewind(copy, &[]);
        let solo = verify_solo(model, copy, i, &tokens[i], false);
        bits_ok += count_equal(&batched[i], &solo);
    }
    let rows = idx.len() * ABOVE_CAP_M;
    println!("CB_ABOVE_CAP rows={rows} bits_ok={bits_ok}");
    print_mem();
    assert_eq!(bits_ok, rows);
}

#[laiath_test_macros::laiath_test(
    wl="ALL", suite="none", tier="T3", status="active", needs_gpu="inference",
    model="gemma4", feature="M3-batching", exe="none", api="none",
    judgment="deterministic-assert",
)]
#[test]
fn cb_draft_equiv() {
    let mut guard = ctx();
    guard.ensure_base();
    let Ctx { model, base, .. } = &mut *guard;
    let mut solo_buf = draft_scratch(model, 1);
    let solo: Vec<Chain> = (0..4).map(|i| draft_chain(model, base, &[i], &[2], &mut solo_buf)).collect();
    let mut all_ok = true;
    for &n in &DRAFT_N {
        let idx: Vec<usize> = (0..n).collect();
        let mut buf = draft_scratch(model, n);
        let chain = draft_chain(model, base, &idx, &vec![2; n], &mut buf);
        let ok = (0..n).filter(|&i| chain.d0[i] == solo[i].d0[0] && chain.d1[i] == solo[i].d1[0]).count();
        println!("CB_DRAFT n={n} ok={ok}");
        all_ok &= ok == n;
    }
    let spec_k = MIXED_SPEC_K[0];
    let mut buf = draft_scratch(model, 4);
    let chain = draft_chain(model, base, &[0, 1, 2, 3], &spec_k, &mut buf);
    let subset: Vec<usize> = (0..4).filter(|&i| spec_k[i] == 2).collect();
    let ok = subset.iter().filter(|&&i| chain.d1[i].is_some() && chain.d1[i] == solo[i].d1[0]).count();
    println!("CB_DRAFT_SUBSET n=4 sub={} ok={ok}", subset.len());
    print_mem();
    assert!(all_ok, "a batched draft differs from its N=1 pass");
    assert_eq!(ok, subset.len(), "the subset draft differs from the N=1 chain");
}

#[laiath_test_macros::laiath_test(
    wl="ALL", suite="none", tier="T3", status="active", needs_gpu="inference",
    model="gemma4", feature="M3-batching", exe="none", api="none",
    judgment="deterministic-assert",
)]
#[test]
fn cb_verify_m1_decode() {
    let mut guard = ctx();
    guard.ensure_base();
    guard.ensure_copy();
    let Ctx { model, base, copy } = &mut *guard;
    let idx = [0usize, 1, 2, 3];
    rewind(base, &[]);
    rewind(copy, &[]);
    let starts: Vec<usize> = base.iter().map(|s| s.session.pos).collect();
    let mut cur: Vec<u32> = base.iter().map(|s| s.first_pred).collect();
    let mut produced: Vec<Vec<u32>> = vec![Vec::new(); 4];
    let mut bits_ok = 0;
    for _ in 0..M1_ROUNDS {
        let tokens: Vec<Vec<u32>> = cur.iter().map(|&t| vec![t]).collect();
        let batched = verify_batched(model, base, &idx, &tokens, &[false; 4]);
        for i in idx {
            let solo = verify_solo(model, copy, i, &tokens[i], false);
            bits_ok += count_equal(&batched[i], &solo);
            cur[i] = batched[i][0].token;
            produced[i].push(cur[i]);
        }
    }
    // Reference: the single-session greedy decode of the same prefill.
    let mut decode_ok = 0;
    for i in idx {
        let mut s = prefill(model, &base[i].prompt);
        s.session.pos = starts[i];
        let mut feed = s.first_pred;
        let mut ok = true;
        for (step, &got) in produced[i].iter().enumerate() {
            let r = decode_step_gemma4(
                &model.weights, feed, &mut s.session, &model.gpu, Some(&mut s.cache), DecodeOpts::default(),
            )
            .expect("greedy decode");
            let want = r.next_token.expect("decode next_token");
            if want != got {
                let gap = top2_gap(&r.logits);
                println!("CB_M1_DIFF session={i} step={step} gap={gap}");
                ok = gap < NEAR_TIE_MARGIN;
                break;
            }
            feed = want;
        }
        decode_ok += usize::from(ok);
    }
    println!("CB_M1_DECODE sessions=4 steps={M1_ROUNDS} bits_ok={bits_ok} decode_ok={decode_ok}");
    print_mem();
    assert_eq!(bits_ok, 4 * M1_ROUNDS);
    assert_eq!(decode_ok, 4);
}

// ---------------------------------------------------------------------------
// Trace reading (V16)
// ---------------------------------------------------------------------------

fn trace_path() -> String {
    assert!(laiath_kernels::trace::enabled(), "LAIATH_TRACE_KERNELS=1 is required");
    let p = env_required("LAIATH_TRACE_FILE");
    assert!(std::path::Path::new(&p).is_absolute(), "LAIATH_TRACE_FILE must be absolute");
    p
}

fn trace_offset(path: &str) -> u64 {
    laiath_kernels::trace::flush();
    std::fs::metadata(path).map(|m| m.len()).unwrap_or(0)
}

fn json_field<'a>(line: &'a str, key: &str) -> Option<&'a str> {
    let pat = format!("\"{key}\":\"");
    let i = line.find(&pat)? + pat.len();
    let j = line[i..].find('"')? + i;
    Some(&line[i..j])
}

#[derive(Clone, Debug)]
struct Ev {
    name: String,
    shape: String,
    fwd: String,
}

impl Ev {
    fn is_runtime(&self) -> bool {
        self.name.starts_with("laiath_gpu_")
    }

    fn field(&self, key: &str) -> Option<u64> {
        self.shape.split_whitespace().find_map(|kv| {
            let (k, v) = kv.split_once('=')?;
            if k == key { v.parse().ok() } else { None }
        })
    }
}

/// Kernel, memcpy and sync events written since `from` (allocations, frees and
/// other runtime queries are not counted).
fn events_since(path: &str, from: u64) -> Vec<Ev> {
    laiath_kernels::trace::flush();
    let mut f = std::fs::File::open(path).expect("trace file");
    f.seek(SeekFrom::Start(from)).expect("trace seek");
    let mut text = String::new();
    f.read_to_string(&mut text).expect("trace read");
    text.lines()
        .filter(|l| l.contains("\"ph\":\"X\""))
        .filter_map(|l| {
            let name = json_field(l, "name")?;
            if name.starts_with("laiath_gpu_")
                && !(name.starts_with("laiath_gpu_memcpy") || name.starts_with("laiath_gpu_sync"))
            {
                return None;
            }
            Some(Ev {
                name: name.to_string(),
                shape: json_field(l, "shape").unwrap_or("").to_string(),
                fwd: json_field(l, "fwd").unwrap_or("").to_string(),
            })
        })
        .collect()
}

/// Events of one measured call and the tag prefixes that call may use.
struct Window {
    events: Vec<Ev>,
    tags: Vec<String>,
}

impl Window {
    /// Events whose tag is not this call's: each prefix admits one exact value.
    fn foreign(&self) -> usize {
        let mut exact: Vec<Option<&str>> = vec![None; self.tags.len()];
        let mut foreign = 0;
        for e in &self.events {
            match self.tags.iter().position(|t| e.fwd.starts_with(t.as_str())) {
                Some(k) if *exact[k].get_or_insert(e.fwd.as_str()) == e.fwd => {}
                _ => foreign += 1,
            }
        }
        foreign
    }

    fn sync_mid(&self) -> usize {
        let last_kernel = self.events.iter().rposition(|e| !e.is_runtime()).unwrap_or(0);
        self.events[..last_kernel].iter().filter(|e| e.name.starts_with("laiath_gpu_sync")).count()
    }

    fn kernels(&self) -> usize {
        self.events.iter().filter(|e| !e.is_runtime()).count()
    }

    fn named(&self, name: &str) -> usize {
        self.events.iter().filter(|e| e.name == name).count()
    }
}

/// Warm-up call, then the measured one, both from the same positions.
fn verify_window(model: &Model, path: &str, set: &mut [Sess], m: &[usize], skip: &[bool]) -> Window {
    let n = m.len();
    let mx = *m.iter().max().expect("at least one session");
    let idx: Vec<usize> = (0..n).collect();
    let tokens: Vec<Vec<u32>> = idx.iter().map(|&i| stream(&set[i], 50, m[i], skip[i])).collect();
    rewind(set, skip);
    verify_batched(model, set, &idx, &tokens, skip);
    rewind(set, skip);
    let from = trace_offset(path);
    verify_batched(model, set, &idx, &tokens, skip);
    let events = events_since(path, from);
    rewind(set, &[]);
    Window { events, tags: vec![format!("g4_verify|b={n}|m={mx}|c=")] }
}

fn draft_window(model: &Model, path: &str, set: &[Sess], spec_k: &[usize]) -> Window {
    let n = spec_k.len();
    let idx: Vec<usize> = (0..n).collect();
    let mut buf = draft_scratch(model, n);
    draft_chain(model, set, &idx, spec_k, &mut buf);
    let from = trace_offset(path);
    draft_chain(model, set, &idx, spec_k, &mut buf);
    let events = events_since(path, from);
    let sub = spec_k.iter().filter(|&&k| k == 2).count();
    Window {
        events,
        tags: vec![
            format!("g4_draft|b={n}|k=0|c="),
            format!("g4_postproj|b={n}|c="),
            format!("g4_draft|b={sub}|k=1|c="),
        ],
    }
}

/// Every measured launch window of the V16 process.
struct Launches {
    /// In `LAUNCH_CFGS` order.
    verify: Vec<Window>,
    ragged: Window,
    /// In `DRAFT_N` order.
    draft: Vec<Window>,
    /// In `MIXED_SPEC_K` order.
    mixed: Vec<Window>,
    rowloop_hits: u64,
}

impl Launches {
    fn all(&self) -> impl Iterator<Item = &Window> {
        self.verify.iter().chain(std::iter::once(&self.ragged)).chain(&self.draft).chain(&self.mixed)
    }
}

fn launches() -> &'static Launches {
    static DATA: OnceLock<Launches> = OnceLock::new();
    DATA.get_or_init(|| {
        let path = trace_path();
        let mut guard = ctx();
        guard.ensure_base();
        let Ctx { model, base, .. } = &mut *guard;
        let hits_before = g4_batch_rowloop_hits();
        let verify = LAUNCH_CFGS
            .iter()
            .map(|&(n, mx)| verify_window(model, &path, base, &vec![mx; n], &vec![false; n]))
            .collect();
        let ragged = verify_window(model, &path, base, &RAGGED_M, &RAGGED_SKIP);
        let draft = DRAFT_N.iter().map(|&n| draft_window(model, &path, base, &vec![2; n])).collect();
        let mixed = MIXED_SPEC_K.iter().map(|k| draft_window(model, &path, base, k)).collect();
        let rowloop_hits = g4_batch_rowloop_hits() - hits_before;
        Launches { verify, ragged, draft, mixed, rowloop_hits }
    })
}

/// SDP, grouped-MoE and matvec shapes report the constants of this test.
fn tile_mismatches(l: &Launches) -> Vec<String> {
    let mut bad = Vec::new();
    let row_group = laiath_kernels::attention::laiath_esimd_gemma4_sdp_paged_nsess_row_group() as u64;
    if row_group != SDP_ROW_GROUP.unwrap() {
        bad.push(format!("{SDP_P1}: kernel row group {row_group}, expected {SDP_ROW_GROUP:?}"));
    }
    for w in l.all() {
        let is_verify = w.tags[0].starts_with("g4_verify");
        let mut lm_head_tiles = 0usize;
        for e in &w.events {
            let ok = match e.name.as_str() {
                // The shape is `n= m= gi=`; the row group is checked once above.
                SDP_P1 => true,
                GROUPED_GATE_UP | GROUPED_DOWN_Q5 | GROUPED_DOWN_Q8 => {
                    e.field("tile") == Some(GROUPED_TILE) && e.field("lanes") == Some(GROUPED_LANES)
                }
                BF16IN_M => e.field("tile") == Some(BF16IN_M_TILE),
                MGRID => {
                    if e.field("tile") == Some(MGRID_TILE_LM_HEAD) {
                        lm_head_tiles += 1;
                        true
                    } else {
                        e.field("tile") == Some(MGRID_TILE_DENSE)
                    }
                }
                _ => true,
            };
            if !ok {
                bad.push(format!("{} {}", e.name, e.shape));
            }
        }
        // The tied LM head runs through the m-grid entry once per verify call.
        let want = usize::from(is_verify);
        if lm_head_tiles != want {
            bad.push(format!("{}: LM-head tiles {lm_head_tiles}, expected {want}", w.tags[0]));
        }
    }
    bad.sort();
    bad.dedup();
    bad
}

struct WindowChecks {
    foreign: usize,
    sync_mid: usize,
    unknown: BTreeSet<String>,
    fallback: BTreeSet<String>,
    missing: Vec<&'static str>,
    tile_bad: Vec<String>,
    rowloop_hits: u64,
}

/// Print the whole-run lines and return their values.
fn window_checks(l: &Launches) -> WindowChecks {
    let mut seen = BTreeSet::new();
    let (mut foreign, mut sync_mid) = (0, 0);
    for w in l.all() {
        foreign += w.foreign();
        sync_mid += w.sync_mid();
        seen.extend(w.events.iter().filter(|e| !e.is_runtime()).map(|e| e.name.clone()));
    }
    let unknown: BTreeSet<String> = seen.iter().filter(|n| !REVIEWED.contains(&n.as_str())).cloned().collect();
    let fallback: BTreeSet<String> = seen.iter().filter(|n| FALLBACK.contains(&n.as_str())).cloned().collect();
    let missing: Vec<&'static str> =
        COVER.iter().filter(|alts| !alts.iter().any(|a| seen.contains(*a))).map(|alts| alts[0]).collect();
    let tile_bad = tile_mismatches(l);
    let rowloop_hits = l.rowloop_hits;
    println!("CB_WINDOW foreign={foreign}");
    println!("CB_SYNC mid={sync_mid}");
    println!("CB_UNKNOWN names={} {unknown:?}", unknown.len());
    println!("CB_FALLBACK names={} {fallback:?}", fallback.len());
    println!("CB_COVER missing={} {missing:?}", missing.len());
    println!("CB_ROWLOOP hits={rowloop_hits}");
    println!("CB_TILE ok={} {tile_bad:?}", u8::from(tile_bad.is_empty()));
    WindowChecks { foreign, sync_mid, unknown, fallback, missing, tile_bad, rowloop_hits }
}

fn assert_window_checks(c: &WindowChecks) {
    assert_eq!(c.foreign, 0, "events outside their call tag");
    assert_eq!(c.sync_mid, 0, "host sync in the middle of a call");
    assert!(c.unknown.is_empty(), "unreviewed kernels: {:?}", c.unknown);
    assert!(c.fallback.is_empty(), "forbidden kernels: {:?}", c.fallback);
    assert!(c.missing.is_empty(), "expected kernels never ran: {:?}", c.missing);
    assert_eq!(c.rowloop_hits, 0, "a per-row loop ran inside the batched scope");
    assert!(
        c.tile_bad.is_empty(),
        "tile / row-group mismatch (SDP_ROW_GROUP = {SDP_ROW_GROUP:?}): {:?}",
        c.tile_bad
    );
}

// ---------------------------------------------------------------------------
// V16: launch counts and work-item scaling
// ---------------------------------------------------------------------------

#[laiath_test_macros::laiath_test(
    wl="ALL", suite="none", tier="T3", status="active", needs_gpu="inference",
    model="gemma4", feature="M3-batching", exe="none", api="none",
    judgment="deterministic-assert",
)]
#[test]
fn cb_verify_launch_count_constant() {
    let l = launches();
    let mut counts = BTreeSet::new();
    for (&(n, mx), w) in LAUNCH_CFGS.iter().zip(&l.verify) {
        println!("CB_LAUNCH n={n} m={mx} events={}", w.events.len());
        counts.insert(w.events.len());
    }
    println!("CB_LAUNCH n=4 m=ragged events={}", l.ragged.events.len());
    let uniform = LAUNCH_CFGS.iter().position(|&c| c == (4, 3)).expect("(4,3) config");
    let constant = counts.len() == 1
        && !counts.contains(&0)
        && l.ragged.events.len() == l.verify[uniform].events.len();
    println!("CB_LAUNCH_CONST verify={}", u8::from(constant));
    let checks = window_checks(l);
    assert!(constant, "the event count of a verify call depends on N, M or raggedness");
    assert_window_checks(&checks);
}

#[laiath_test_macros::laiath_test(
    wl="ALL", suite="none", tier="T3", status="active", needs_gpu="inference",
    model="gemma4", feature="M3-batching", exe="none", api="none",
    judgment="deterministic-assert",
)]
#[test]
fn cb_draft_launch_count_constant() {
    let l = launches();
    let mut counts = BTreeSet::new();
    for (&n, w) in DRAFT_N.iter().zip(&l.draft) {
        println!("CB_LAUNCH_DRAFT n={n} events={}", w.events.len());
        counts.insert(w.events.len());
    }
    let uniform = &l.draft[DRAFT_N.iter().position(|&n| n == 4).expect("n=4")];
    let mut mixed_ok = true;
    for (k, w) in MIXED_SPEC_K.iter().zip(&l.mixed) {
        // One strided gather per draft step, as in the uniform chain.
        let gathers = w.named(GATHER_STRIDED);
        println!("CB_LAUNCH_MIXED spec_k={k:?} events={} kernels={} strided={gathers}", w.events.len(), w.kernels());
        mixed_ok &= gathers == 2
            && gathers == uniform.named(GATHER_STRIDED)
            && w.events.len() == uniform.events.len()
            && w.kernels() == uniform.kernels();
    }
    mixed_ok &= l.mixed[0].events.len() == l.mixed[1].events.len();
    // Every chain has K=2, so one Q8_0 embed gather per draft step is 2.
    let mut embed_ok = true;
    for w in l.draft.iter().chain(&l.mixed) {
        embed_ok &= w.named(GATHER_Q8) + w.named(GATHER_Q8_SOA) == 2;
    }
    println!("CB_DRAFT_EMBED ok={}", u8::from(embed_ok));
    let constant = counts.len() == 1 && !counts.contains(&0) && mixed_ok;
    println!("CB_LAUNCH_CONST draft={}", u8::from(constant));
    let checks = window_checks(l);
    assert!(constant, "the event count of a draft chain depends on N or on the k=2 subset");
    assert!(embed_ok, "a draft window does not have exactly one Q8_0 embed gather per draft step");
    assert_window_checks(&checks);
}

/// Work-items of the `ordinal`-th `name` event of `w`.
fn gi_at(w: &Window, name: &str, ordinal: usize) -> Option<u64> {
    w.events.iter().filter(|e| e.name == name).nth(ordinal)?.field("gi")
}

struct MoeDims {
    n_experts: u64,
    top_k: u64,
    gate_up_rows: u64,
    down_rows: u64,
}

impl MoeDims {
    fn grouped_items(&self, name: &str, t: u64) -> u64 {
        let (rows, per_item) = if name == GROUPED_GATE_UP {
            (self.gate_up_rows, GROUPED_GATE_UP_ROWS_PER_ITEM)
        } else {
            (self.down_rows, GROUPED_DOWN_ROWS_PER_ITEM)
        };
        let slots = self.n_experts.min(t * self.top_k);
        slots * t.div_ceil(GROUPED_TILE) * (rows / (per_item * GROUPED_LANES)) * GROUPED_LANES
    }
}

/// Scaling of one window's `name` events against the base window (same call
/// shape at the smallest size), matched by position. `n` / `t` are the sessions
/// and rows of the window, `base_t` the rows of the base.
fn items_ok(name: &str, w: &Window, base: &Window, n: u64, t: u64, base_n: u64, moe: &MoeDims) -> bool {
    let count = w.named(name);
    if count != base.named(name) {
        return false;
    }
    // The weighted-sum shape is `m= k= n=` (no `gi=`): `m` is the row count.
    if name == WEIGHTED_SUM {
        return w.events.iter().filter(|e| e.name == name).all(|e| e.field("m") == Some(t));
    }
    let base_t = base_n;
    (0..count).all(|k| {
        let (Some(gi), Some(gi0)) = (gi_at(w, name, k), gi_at(base, name, k)) else { return false };
        let tile = w.events.iter().filter(|e| e.name == name).nth(k).and_then(|e| e.field("tile"));
        match name {
            SDP_P1 => gi * base_n == gi0 * n,
            MGRID => tile.is_some_and(|tm| gi == t.div_ceil(tm) * gi0),
            BF16IN_M => gi == t.div_ceil(BF16IN_M_TILE) * gi0,
            GROUPED_GATE_UP | GROUPED_DOWN_Q5 | GROUPED_DOWN_Q8 => gi == moe.grouped_items(name, t),
            _ => gi * base_t == gi0 * t,
        }
    })
}

#[laiath_test_macros::laiath_test(
    wl="ALL", suite="none", tier="T3", status="active", needs_gpu="inference",
    model="gemma4", feature="M3-batching", exe="none", api="none",
    judgment="deterministic-assert",
)]
#[test]
fn cb_items_scaling() {
    let path = trace_path();
    let guard = ctx();
    let model = &guard.model;
    let cfg = model.weights.config.moe();
    let moe = MoeDims {
        n_experts: cfg.n_experts as u64,
        top_k: cfg.n_experts_used as u64,
        gate_up_rows: cfg.intermediate_size as u64,
        down_rows: model.weights.hidden_size as u64,
    };
    // Equal session lengths: four states of one prompt. Dropped at the end.
    let mut set: Vec<Sess> = (0..4).map(|_| prefill(model, &model.prompts[1])).collect();
    let verify: Vec<Window> = LAUNCH_CFGS
        .iter()
        .map(|&(n, mx)| verify_window(model, &path, &mut set, &vec![mx; n], &vec![false; n]))
        .collect();
    let draft: Vec<Window> = DRAFT_N.iter().map(|&n| draft_window(model, &path, &set, &vec![2; n])).collect();

    let mut all_ok = true;
    for alts in ITEMS {
        let mut seen = false;
        for &name in *alts {
            if !verify.iter().chain(&draft).any(|w| w.named(name) > 0) {
                continue;
            }
            seen = true;
            let mut ok = true;
            for (&(n, mx), w) in LAUNCH_CFGS.iter().zip(&verify) {
                if name == SDP_P1 {
                    // N-linear at equal Mx, against N=1 at that Mx.
                    let at_mx = LAUNCH_CFGS.iter().position(|&c| c == (1, mx)).expect("N=1 config");
                    ok &= items_ok(name, w, &verify[at_mx], n as u64, (n * mx) as u64, 1, &moe);
                } else {
                    ok &= items_ok(name, w, &verify[0], n as u64, (n * mx) as u64, 1, &moe);
                }
            }
            // The SDP row group is below 8, so work-items grow from Mx 1 to Mx 8.
            if name == SDP_P1 || name == SDP_MERGE {
                for n in [1usize, 4] {
                    let at = |mx| LAUNCH_CFGS.iter().position(|&c| c == (n, mx)).expect("config");
                    let (lo, hi) = (&verify[at(1)], &verify[at(8)]);
                    ok &= (0..lo.named(name)).all(|k| gi_at(hi, name, k) > gi_at(lo, name, k));
                }
            }
            // The bf16in entry uses another block split at m=1, so its base is N=2.
            let base_n = if name == BF16IN_M { 2u64 } else { 1 };
            let base = &draft[DRAFT_N.iter().position(|&n| n as u64 == base_n).expect("base N")];
            for (&n, w) in DRAFT_N.iter().zip(&draft) {
                if n as u64 >= base_n {
                    ok &= items_ok(name, w, base, n as u64, n as u64, base_n, &moe);
                }
            }
            println!("CB_ITEMS kernel={name} ok={}", u8::from(ok));
            all_ok &= ok;
        }
        if !seen {
            println!("CB_ITEMS kernel={} ok=0 (never ran)", alts[0]);
            all_ok = false;
        }
    }
    set.clear();
    println!("CB_ITEMS_ALL ok={}", u8::from(all_ok));
    assert!(all_ok, "work-items of a row-carrying kernel do not scale with sessions and rows");
}

// ---------------------------------------------------------------------------
// V17: run-to-run identity
// ---------------------------------------------------------------------------

/// SHA-256 (no hashing crate among this crate's dependencies).
fn sha256_hex(data: &[u8]) -> String {
    const K: [u32; 64] = [
        0x428a2f98, 0x71374491, 0xb5c0fbcf, 0xe9b5dba5, 0x3956c25b, 0x59f111f1, 0x923f82a4, 0xab1c5ed5,
        0xd807aa98, 0x12835b01, 0x243185be, 0x550c7dc3, 0x72be5d74, 0x80deb1fe, 0x9bdc06a7, 0xc19bf174,
        0xe49b69c1, 0xefbe4786, 0x0fc19dc6, 0x240ca1cc, 0x2de92c6f, 0x4a7484aa, 0x5cb0a9dc, 0x76f988da,
        0x983e5152, 0xa831c66d, 0xb00327c8, 0xbf597fc7, 0xc6e00bf3, 0xd5a79147, 0x06ca6351, 0x14292967,
        0x27b70a85, 0x2e1b2138, 0x4d2c6dfc, 0x53380d13, 0x650a7354, 0x766a0abb, 0x81c2c92e, 0x92722c85,
        0xa2bfe8a1, 0xa81a664b, 0xc24b8b70, 0xc76c51a3, 0xd192e819, 0xd6990624, 0xf40e3585, 0x106aa070,
        0x19a4c116, 0x1e376c08, 0x2748774c, 0x34b0bcb5, 0x391c0cb3, 0x4ed8aa4a, 0x5b9cca4f, 0x682e6ff3,
        0x748f82ee, 0x78a5636f, 0x84c87814, 0x8cc70208, 0x90befffa, 0xa4506ceb, 0xbef9a3f7, 0xc67178f2,
    ];
    let mut h: [u32; 8] =
        [0x6a09e667, 0xbb67ae85, 0x3c6ef372, 0xa54ff53a, 0x510e527f, 0x9b05688c, 0x1f83d9ab, 0x5be0cd19];
    let mut msg = data.to_vec();
    msg.push(0x80);
    while msg.len() % 64 != 56 {
        msg.push(0);
    }
    msg.extend_from_slice(&((data.len() as u64) * 8).to_be_bytes());
    for block in msg.chunks_exact(64) {
        let mut w = [0u32; 64];
        for (i, c) in block.chunks_exact(4).enumerate() {
            w[i] = u32::from_be_bytes([c[0], c[1], c[2], c[3]]);
        }
        for i in 16..64 {
            let s0 = w[i - 15].rotate_right(7) ^ w[i - 15].rotate_right(18) ^ (w[i - 15] >> 3);
            let s1 = w[i - 2].rotate_right(17) ^ w[i - 2].rotate_right(19) ^ (w[i - 2] >> 10);
            w[i] = w[i - 16].wrapping_add(s0).wrapping_add(w[i - 7]).wrapping_add(s1);
        }
        let [mut a, mut b, mut c, mut d, mut e, mut f, mut g, mut hh] = h;
        for i in 0..64 {
            let s1 = e.rotate_right(6) ^ e.rotate_right(11) ^ e.rotate_right(25);
            let ch = (e & f) ^ (!e & g);
            let t1 = hh.wrapping_add(s1).wrapping_add(ch).wrapping_add(K[i]).wrapping_add(w[i]);
            let s0 = a.rotate_right(2) ^ a.rotate_right(13) ^ a.rotate_right(22);
            let maj = (a & b) ^ (a & c) ^ (b & c);
            let t2 = s0.wrapping_add(maj);
            hh = g;
            g = f;
            f = e;
            e = d.wrapping_add(t1);
            d = c;
            c = b;
            b = a;
            a = t1.wrapping_add(t2);
        }
        for (x, v) in h.iter_mut().zip([a, b, c, d, e, f, g, hh]) {
            *x = x.wrapping_add(v);
        }
    }
    h.iter().map(|x| format!("{x:08x}")).collect()
}

fn result_bytes(rows: &[Vec<Row>]) -> Vec<u8> {
    rows.iter()
        .flatten()
        .flat_map(|r| std::iter::once(r.token).chain(r.hidden.iter().copied()))
        .flat_map(u32::to_le_bytes)
        .collect()
}

#[laiath_test_macros::laiath_test(
    wl="ALL", suite="none", tier="T3", status="active", needs_gpu="inference",
    model="gemma4", feature="M3-batching", exe="none", api="none",
    judgment="deterministic-assert",
)]
#[test]
fn cb_verify_r2r() {
    assert_eq!(
        sha256_hex(b"abc"),
        "ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad"
    );
    let sha_path = env_required("LAIATH_TEST_G4CB_R2R_SHA");
    assert!(std::path::Path::new(&sha_path).is_absolute(), "LAIATH_TEST_G4CB_R2R_SHA must be absolute");
    let mut guard = ctx();
    guard.ensure_base();
    let Ctx { model, base, .. } = &mut *guard;
    let idx = [0usize, 1, 2, 3];
    let tokens: Vec<Vec<u32>> = idx.iter().map(|&i| stream(&base[i], 60, 3, false)).collect();
    let runs: Vec<Vec<u8>> = (0..R2R_REPEATS)
        .map(|_| {
            rewind(base, &[]);
            result_bytes(&verify_batched(model, base, &idx, &tokens, &[false; 4]))
        })
        .collect();
    let same = runs.iter().all(|r| *r == runs[0]);
    println!("CB_R2R repeats={R2R_REPEATS} same={}", u8::from(same));
    assert!(same, "repeat runs differ");
    let sha = sha256_hex(&runs[0]);
    match std::fs::read_to_string(&sha_path) {
        Ok(first) => {
            let cross = first.trim() == sha;
            println!("CB_R2R cross={}", u8::from(cross));
            assert!(cross, "this process differs from the first one: {sha} != {}", first.trim());
        }
        Err(e) if e.kind() == std::io::ErrorKind::NotFound => {
            std::fs::write(&sha_path, &sha).expect("write the SHA file");
            println!("CB_R2R first=1");
        }
        Err(e) => panic!("cannot read {sha_path}: {e}"),
    }
}

// ---------------------------------------------------------------------------
// Timing: one batched verify call against the separate calls
// ---------------------------------------------------------------------------

/// Median of a non-empty sample; an even count averages the two middle values.
fn median_ms(mut v: Vec<f64>) -> f64 {
    v.sort_by(f64::total_cmp);
    let mid = v.len() / 2;
    if v.len() % 2 == 0 {
        (v[mid - 1] + v[mid]) / 2.0
    } else {
        v[mid]
    }
}

/// One batched N x 3 verify call is faster than N `verify_seq_gemma4` calls on
/// the same sessions. Both arms read their tokens back to the host, so each
/// timed span ends with the device work done. The arm order alternates per
/// repetition so that neither arm always runs second.
#[laiath_test_macros::laiath_test(
    wl="ALL", suite="none", tier="T3", status="active", needs_gpu="inference",
    model="gemma4", feature="M3-batching", exe="none", api="none",
    judgment="deterministic-assert",
)]
#[test]
fn cb_verify_fused_vs_separate_timing() {
    const WARMUP: usize = 3;
    const REPS: usize = 10;
    const M: usize = 3;
    let mut guard = ctx();
    guard.ensure_base();
    let Ctx { model, base, .. } = &mut *guard;
    for n in [2usize, 4] {
        let idx: Vec<usize> = (0..n).collect();
        let tokens: Vec<Vec<u32>> = idx.iter().map(|&i| stream(&base[i], 0, M, false)).collect();
        let mut sep = Vec::with_capacity(REPS);
        let mut fused = Vec::with_capacity(REPS);
        for rep in 0..WARMUP + REPS {
            let order = if rep % 2 == 0 { [false, true] } else { [true, false] };
            for is_fused in order {
                rewind(base, &[false; 4]);
                let t0 = std::time::Instant::now();
                if is_fused {
                    verify_batched(model, base, &idx, &tokens, &vec![false; n]);
                } else {
                    for i in 0..n {
                        let s = &mut base[i];
                        let start = s.prompt.len();
                        verify_seq_gemma4(
                            &model.weights, &tokens[i], &mut s.session, &model.gpu, Some(&mut s.cache),
                            start, EOS_ID, false, true, false,
                        )
                        .expect("verify_seq_gemma4");
                    }
                }
                let ms = t0.elapsed().as_secs_f64() * 1e3;
                if rep >= WARMUP {
                    let arm = if is_fused { &mut fused } else { &mut sep };
                    arm.push(ms);
                }
            }
        }
        let (sep_ms, fused_ms) = (median_ms(sep), median_ms(fused));
        let ratio = sep_ms / fused_ms;
        println!("G4P fused n={n} m={M} reps={REPS} sep_ms={sep_ms:.3} fused_ms={fused_ms:.3} ratio={ratio:.4}");
        assert!(ratio > 1.0, "n={n}: fused {fused_ms:.3} ms is not faster than separate {sep_ms:.3} ms");
    }
}

#[cfg(test)]
mod __laiath_dump {
    laiath_test_meta::dump_meta_test!();
}
