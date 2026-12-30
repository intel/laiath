// Copyright (C) 2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0

//! V11 support: GPU equivalence of the qwen4moe fused N x M verify (`batched_verify_n_sessions_m_qwen4moe`, cb_spec
//! phase 2, WP4) against the single-session `verify_qwen4moe` (verify vs verify; no MTP draft is read by the verify
//! tests) and, from WP4b, the batched MTP draft `batched_draft_qwen4moe` against the solo `mtp_forward_qwen4moe`
//! (`test_q4m_draft_batched_equiv`, the draft leg of `test_q4m_cb_tally_constant`, `q4m_cb_draft_launch_probe_{n1,n4}`).
//!
//! Shape (plan.md 7.5 C-UNIT-SHAPE, RT-2 / RT-21): N DISTINCT prompts of distinct lengths, one shared paged KV
//! backing (the engine pool shape), per session a golden chain from the solo decode with top1-top2 margins; a
//! session's window is the first run of steps whose margin is >= 2.0 (constants of
//! `cb_batch_n_m_verify_paged_equiv_test.rs:63-65`). Each session verifies ITS OWN golden window (never one token
//! list for all sessions); every grid test runs the batched call unrotated and with the sessions in a rotated row
//! order and asserts per-session equality both times. An inequality on a margin >= 2.0 row is a FAIL (C-EQ-MS), not
//! a tolerance.
//!
//! Run (the row-cap and tally knobs are read once; `test_q4m_verify_above_fa_cap` re-runs itself in a child process
//! when an earlier test of the same process already read the cap):
//!   LAIATH_TEST_GGUF=<qwen4moe gguf> cargo test -p laiath-core --features sycl,diagnostics --release \
//!     --test q4m_cb_batch_n_m_verify_equiv_test -- --ignored --exact <test name> --nocapture --test-threads=1

#![cfg(feature = "sycl")]

use std::sync::{Arc, Mutex, Once};

use laiath_cache::backend::KvCacheBackend;
use laiath_cache::cache::KVCacheCoordinator;
use laiath_cache::memory::BlockPool;
use laiath_cache::radix::RadixTree;
use laiath_cache::SharedBlockPool;

use laiath_core::cache::Session;
use laiath_core::model::forward::int4::{decode_step_fast_logprobs, GpuSessionCache};
use laiath_core::model::forward::qwen4moe_batched::{
    batched_decode_n_sessions_qwen4moe, batched_verify_n_sessions_m_qwen4moe, q4m_cb_expected_tally, q4m_cb_row_cap,
    q4m_cb_draft_tally, q4m_cb_tally_reset, q4m_cb_tally_snapshot, q4m_verify_logits_dev,
};
use laiath_core::model::forward::qwen4moe_mtp::{
    batched_draft_qwen4moe, batched_draft_qwen4moe_with, mtp_forward_qwen4moe, DraftSessionIn, DraftStream, HcIn, MtpNeed,
};
use laiath_core::model::forward::qwen4moe_prefill::prefill_qwen4moe;
use laiath_core::model::forward::qwen4moe_verify::{verify_qwen4moe, verify_qwen4moe_snap, Qwen4MoeRowSnaps};
use laiath_core::model::generate::argmax;
use laiath_core::model::gguf::GgufFile;
use laiath_core::model::mtp_qwen4moe::{
    q4m_pre_verify, q4m_rollback_session, Q4mPreVerify, Qwen4MoeMtpKv, Qwen4MoeMtpScratch,
};
use laiath_core::model::shared_kv_backing::SharedKvBacking;
use laiath_core::model::tokenizer::{ChatMessage, Tokenizer};
use laiath_core::model::weights::ModelWeights;
use laiath_kernels::gpu::GpuDevice;

/// Top-1 vs top-2 logit gap below which a golden position is a near-tie and is not compared (constants of
/// `cb_batch_n_m_verify_paged_equiv_test.rs:63-65`).
const NEAR_TIE_LOGIT_MARGIN: f32 = 2.0;
/// Golden decode steps searched for a near-tie-free window.
const MAX_GOLDEN_STEPS: usize = 48;
/// Target prompt lengths in tokens (about; the generator rounds up to a whole log entry).
const PROMPT_LENS: [usize; 4] = [40, 600, 2000, 3000];

/// One shared lock: `GpuDevice` drop shuts the device down, so the tests of this file never overlap.
static GPU_LOCK: Mutex<()> = Mutex::new(());

fn init_env() {
    static ONCE: Once = Once::new();
    // The tally counters are read-once from the environment: set before any body call of this process.
    ONCE.call_once(|| unsafe { std::env::set_var("LAIATH_Q4M_CB_TALLY", "1") });
}

fn gguf_path() -> String {
    std::env::var("LAIATH_TEST_GGUF").expect("LAIATH_TEST_GGUF must name a qwen4moe GGUF")
}

fn top2_margin(logits: &[f32]) -> f32 {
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

// Fields drop in declaration order: `weights` must drop before `gpu`, because `GpuDevice::drop` shuts the queue down
// and `laiath_gpu_free` is a no-op without a queue (the ~22.7 GB of weights would stay resident for the next test of
// the same process and its load would run out of VRAM).
struct Model {
    weights: ModelWeights,
    tokenizer: Tokenizer,
    gpu: GpuDevice,
}

fn load_model() -> Model {
    let path = gguf_path();
    eprintln!("[q4m-cb-nm] gguf = {path}");
    let gguf = GgufFile::open(&path).expect("GGUF open");
    let tokenizer = Tokenizer::from_gguf(&gguf).expect("tokenizer");
    let gpu = GpuDevice::init().expect("GPU init");
    let mut weights = ModelWeights::load(&gguf, &gpu).expect("load");
    // The engine chases `load` with this pass (batched projections read the SOA copies).
    weights.convert_layers_q8_to_soa(&gpu).expect("convert_layers_q8_to_soa");
    Model { gpu, weights, tokenizer }
}

/// Chat-templated prompt of about `target` tokens; distinct text per `k`.
fn make_prompt(tok: &Tokenizer, k: usize, target: usize) -> Vec<u32> {
    const THINGS: [&str; 8] = ["barge", "truck", "mule", "train", "drone", "ferry", "cart", "sled"];
    const PLACES: [&str; 6] = ["Aldburg", "Brissa", "Corvane", "Dunmore", "Estrel", "Fallowick"];
    let build = |count: usize| -> Vec<u32> {
        let mut t = String::from("Read the log below and answer with one short sentence about its first entry.\n");
        for i in 0..count {
            t.push_str(&format!(
                "Entry {i}: the {} number {} travelled from {} to {} carrying {} crates.\n",
                THINGS[(i * 7 + k * 3) % 8], i * 13 + k * 101 + 7, PLACES[(i + k) % 6], PLACES[(i * 5 + k * 2 + 1) % 6], i * 3 + k + 2,
            ));
        }
        tok.apply_chat_template(&[ChatMessage::user(&t)], true, Some(false))
    };
    let base = build(1).len();
    let per = ((build(21).len() - base) / 20).max(1);
    let mut count = (target.saturating_sub(base) / per).max(1);
    while build(count).len() < target {
        count += 1;
    }
    build(count)
}

struct PagedRig {
    coord: Arc<Mutex<KVCacheCoordinator>>,
    fa_backing: Arc<SharedKvBacking>,
}

/// The engine pool shape: ONE KV backing + one coordinator shared by every session of the rig.
fn build_rig(weights: &ModelWeights, gpu: &GpuDevice, max_ctx: usize, max_sessions: usize) -> PagedRig {
    let n_fa_layers =
        weights.layer_types.iter().filter(|lt| matches!(lt, laiath_cache::LayerType::FullAttention)).count();
    let page_size = 64usize;
    let kv_stride = weights.n_kv_heads * weights.head_dim;
    let blocks_per_session = max_ctx.div_ceil(page_size);
    let total_blocks = max_sessions * blocks_per_session + 8;
    let shared_fa = Arc::new(SharedBlockPool::new(0, n_fa_layers, total_blocks, page_size, kv_stride));
    let radix = Arc::new(RadixTree::new());
    let backend = KvCacheBackend::new(shared_fa, None, radix);
    let pool = BlockPool::with_blocks((max_sessions * blocks_per_session + 8).max(64), max_ctx, 16);
    let coord = KVCacheCoordinator::new(pool, weights.layer_types.clone()).with_backend(backend);
    let coord_arc = Arc::new(Mutex::new(coord));
    let fa_backing = {
        let g = coord_arc.lock().expect("coord poisoned");
        let b = g.backend().expect("backend");
        let d = &b.shared_fa_pool;
        let a = SharedKvBacking::alloc(gpu, d.num_layers(), d.total_blocks_per_layer(), d.page_size(), d.kv_stride())
            .expect("alloc fa_backing");
        // qwen4moe: the per-FA-layer index pool, as the engine pool attaches it.
        Arc::new(a.with_qwen4moe_idx(gpu).expect("with_qwen4moe_idx"))
    };
    PagedRig { coord: coord_arc, fa_backing }
}

/// A fresh prefilled session on `rig`; returns (session, cache, first token, its top1-top2 margin).
fn prefill_paged(m: &Model, rig: &PagedRig, prompt: &[u32], max_ctx: usize) -> (Session, GpuSessionCache, u32, f32) {
    let w = &m.weights;
    let mut session = Session::new(&w.layer_types, w.n_kv_heads, w.head_dim, max_ctx, w.config.gdn_geometry());
    let mut gc = {
        let g = rig.coord.lock().expect("coord poisoned");
        let backend = g.backend().expect("backend");
        GpuSessionCache::from_session_with_paged(
            &session, w, &m.gpu, backend, None, Some(rig.fa_backing.clone()), None, None, None, rig.coord.clone(),
        )
        .expect("from_session_with_paged")
    };
    gc.allocate_paged_blocks(&rig.coord, prompt.len()).expect("allocate prompt blocks");
    let r = prefill_qwen4moe(w, prompt, &mut session, &m.gpu, Some(&mut gc), 0).expect("prefill_qwen4moe");
    let first = argmax(&r.logits);
    (session, gc, first, top2_margin(&r.logits))
}

/// Golden chain of one prompt: `tokens[0]` from the prefill, `tokens[j + 1]` from the solo decode fed `tokens[j]`.
struct Golden {
    prompt: Vec<u32>,
    tokens: Vec<u32>,
    /// margin[j] = top1 - top2 of the logits that produced tokens[j].
    margin: Vec<f32>,
}

fn golden_chain(m: &Model, prompt: Vec<u32>, max_ctx: usize, eos: u32) -> Golden {
    let rig = build_rig(&m.weights, &m.gpu, max_ctx, 1);
    let (mut s, mut gc, g0, m0) = prefill_paged(m, &rig, &prompt, max_ctx);
    let (mut tokens, mut margin) = (vec![g0], vec![m0]);
    while tokens.len() <= MAX_GOLDEN_STEPS && *tokens.last().unwrap() != eos {
        let tok = *tokens.last().unwrap();
        gc.ensure_paged_block_capacity(&rig.coord, s.pos).expect("ensure blocks (golden)");
        let r = decode_step_fast_logprobs(&m.weights, tok, &mut s, &m.gpu, Some(&mut gc), eos, false, 2)
            .expect("decode_step_fast_logprobs (golden)");
        let l = r.logprobs.expect("golden logprobs");
        assert_eq!(l.top[0].0, r.next_token, "golden top-1 != next token");
        margin.push(l.top[0].1 - l.top[1].1);
        tokens.push(r.next_token);
    }
    Golden { prompt, tokens, margin }
}

/// First start `w` such that the `len` outputs tokens[w + 1 ..= w + len] all have margin >= 2.0 (fails loudly).
fn find_window(g: &Golden, len: usize, what: &str) -> usize {
    for w in 0..g.tokens.len().saturating_sub(len + 1) {
        if (1..=len).all(|i| g.margin[w + i] >= NEAR_TIE_LOGIT_MARGIN) {
            return w;
        }
    }
    panic!("{what}: no near-tie-free window of {len} steps in {} golden steps (margins {:?})", g.tokens.len(), g.margin);
}

fn setup(m: &Model, n_prompts: usize) -> (Vec<Golden>, usize, u32) {
    let eos = m.tokenizer.eos_token_id;
    let prompts: Vec<Vec<u32>> = (0..n_prompts).map(|k| make_prompt(&m.tokenizer, k, PROMPT_LENS[k])).collect();
    let max_ctx = prompts.iter().map(|p| p.len()).max().unwrap() + MAX_GOLDEN_STEPS + 64;
    eprintln!(
        "[q4m-cb-nm] prompt lens {:?} max_ctx={max_ctx} near_tie_margin={NEAR_TIE_LOGIT_MARGIN}",
        prompts.iter().map(|p| p.len()).collect::<Vec<_>>()
    );
    assert!(prompts.windows(2).all(|w| w[0] != w[1]), "prompts must be distinct");
    let goldens: Vec<Golden> = prompts.into_iter().map(|p| golden_chain(m, p, max_ctx, eos)).collect();
    (goldens, max_ctx, eos)
}

/// One live session: prefilled and advanced solo (golden tokens) to its window start `w`.
struct Live {
    s: Session,
    gc: GpuSessionCache,
}

fn live_at(m: &Model, rig: &PagedRig, gold: &Golden, w: usize, max_ctx: usize, eos: u32) -> Live {
    let (mut s, mut gc, first, _) = prefill_paged(m, rig, &gold.prompt, max_ctx);
    assert_eq!(first, gold.tokens[0], "first token differs from the golden prefill");
    for j in 0..w {
        gc.ensure_paged_block_capacity(&rig.coord, s.pos).expect("ensure blocks (advance)");
        let r = decode_step_fast_logprobs(&m.weights, gold.tokens[j], &mut s, &m.gpu, Some(&mut gc), eos, false, 1)
            .expect("decode_step_fast_logprobs (advance)");
        // The advance feeds the golden token, so an output flip does not change the state; only a flip on a
        // margin >= 2.0 row is a FAIL (C-EQ-MS, header), a near-tie flip is logged.
        if r.next_token != gold.tokens[j + 1] {
            assert!(
                gold.margin[j + 1] < NEAR_TIE_LOGIT_MARGIN,
                "advance step {j} left the golden chain: left {} right {} golden margin {}",
                r.next_token,
                gold.tokens[j + 1],
                gold.margin[j + 1]
            );
            eprintln!(
                "[q4m-cb-nm] NEAR-TIE-ADVANCE step {j}: live {} golden {} golden margin {:.3}",
                r.next_token,
                gold.tokens[j + 1],
                gold.margin[j + 1]
            );
        }
    }
    Live { s, gc }
}

/// The verify input of session `pid` at window start `w`: its OWN golden tokens `tokens[w .. w + mm]`.
fn window_ids(g: &Golden, w: usize, mm: usize) -> Vec<u32> {
    g.tokens[w..w + mm].to_vec()
}

fn ensure_range(rig: &PagedRig, l: &mut Live, mm: usize) {
    l.gc.ensure_paged_block_capacity(&rig.coord, l.s.pos + mm - 1).expect("ensure blocks (verify)");
}

/// Disjoint `&mut` of `lives` in row order `ord` (pids).
fn pick<'a>(lives: &'a mut [Live], ord: &[usize]) -> (Vec<&'a mut Session>, Vec<&'a mut GpuSessionCache>) {
    let mut slots: Vec<Option<&'a mut Live>> = lives.iter_mut().map(Some).collect();
    let (mut ss, mut cs) = (Vec::new(), Vec::new());
    for &p in ord {
        let l = slots[p].take().expect("pid listed twice");
        ss.push(&mut l.s);
        cs.push(&mut l.gc);
    }
    (ss, cs)
}

/// Solo reference: each session through `verify_qwen4moe` on its own window; returns argmax per pid.
fn solo_pass(
    m: &Model, goldens: &[Golden], wins: &[usize], mm: usize, max_ctx: usize, eos: u32,
) -> Vec<Vec<u32>> {
    let n = wins.len();
    let rig = build_rig(&m.weights, &m.gpu, max_ctx, n + 1);
    let mut out = Vec::new();
    for p in 0..n {
        let mut l = live_at(m, &rig, &goldens[p], wins[p], max_ctx, eos);
        ensure_range(&rig, &mut l, mm);
        let ids = window_ids(&goldens[p], wins[p], mm);
        let v = verify_qwen4moe(&m.weights, &ids, &mut l.s, &m.gpu, &mut l.gc, false, false).expect("verify_qwen4moe (solo)");
        out.push(v.argmax);
    }
    out
}

/// Batched pass: all sessions in row order `ord` through ONE `batched_verify_n_sessions_m_qwen4moe`; returns argmax
/// per pid.
fn batched_pass(
    m: &Model, goldens: &[Golden], wins: &[usize], ord: &[usize], mm: usize, max_ctx: usize, eos: u32,
) -> Vec<Vec<u32>> {
    let n = wins.len();
    let rig = build_rig(&m.weights, &m.gpu, max_ctx, n + 1);
    let mut lives: Vec<Live> = (0..n).map(|p| live_at(m, &rig, &goldens[p], wins[p], max_ctx, eos)).collect();
    let mut snaps: Vec<Qwen4MoeRowSnaps> = (0..n).map(|_| Qwen4MoeRowSnaps::new()).collect();
    for p in 0..n {
        ensure_range(&rig, &mut lives[p], mm);
        snaps[p].ensure(&m.gpu, &lives[p].gc, mm - 1).expect("snaps ensure");
    }
    let ids: Vec<Vec<u32>> = ord.iter().map(|&p| window_ids(&goldens[p], wins[p], mm)).collect();
    let id_refs: Vec<&[u32]> = ids.iter().map(|v| v.as_slice()).collect();
    let snap_refs: Vec<&Qwen4MoeRowSnaps> = ord.iter().map(|&p| &snaps[p]).collect();
    let (mut sr, mut cr) = pick(&mut lives, ord);
    let r = batched_verify_n_sessions_m_qwen4moe(&m.weights, &id_refs, &mut sr, &mut cr, &m.gpu, &snap_refs, false, false)
        .expect("batched_verify_n_sessions_m_qwen4moe");
    let mut out = vec![Vec::new(); n];
    for (row, &p) in ord.iter().enumerate() {
        out[p] = r[row].argmax.clone();
    }
    out
}

fn rotated(n: usize) -> Vec<usize> {
    let mut o: Vec<usize> = (0..n).collect();
    o.rotate_left(1.min(n - 1));
    o
}

#[laiath_test_macros::laiath_test(
    wl="ALL", suite="none", tier="T3", status="ignored", needs_gpu="inference",
    model="qwen4-35b-a3b", feature="qwen4moe-batched-decode", exe="none", api="none",
    judgment="deterministic-assert",
)]
#[test]
#[ignore] // requires a qwen4moe GGUF (LAIATH_TEST_GGUF) + a real GPU
fn test_q4m_verify_n_m_equiv() {
    let _g = GPU_LOCK.lock().unwrap_or_else(|e| e.into_inner());
    init_env();
    let m = load_model();
    let (goldens, max_ctx, eos) = setup(&m, 4);
    for n in 1..=4usize {
        for mm in [2usize, 3] {
            let wins: Vec<usize> = (0..n).map(|p| find_window(&goldens[p], mm, &format!("prompt {p}"))).collect();
            let solo = solo_pass(&m, &goldens, &wins, mm, max_ctx, eos);
            for p in 0..n {
                assert_eq!(
                    solo[p], goldens[p].tokens[wins[p] + 1..=wins[p] + mm],
                    "N={n} M={mm}: solo verify != golden for prompt {p} (window {})", wins[p]
                );
            }
            for ord in [(0..n).collect::<Vec<_>>(), rotated(n)] {
                let b = batched_pass(&m, &goldens, &wins, &ord, mm, max_ctx, eos);
                for p in 0..n {
                    assert_eq!(b[p], solo[p], "N={n} M={mm} order {ord:?}: batched != per-session verify for prompt {p}");
                }
            }
            eprintln!("[q4m-cb-nm] N={n} M={mm} PASS: batched == per-session verify at every (session, position), rotated too");
        }
    }
}

/// The logits rows a `want_logits` verify keeps on the device are the rows its argmax came from, and keeping them
/// does not change the argmax. (The D2H here is the test's oracle; the served path draws from the device rows.)
#[laiath_test_macros::laiath_test(
    wl="ALL", suite="none", tier="T3", status="ignored", needs_gpu="inference",
    model="qwen4-35b-a3b", feature="qwen4moe-batched-decode", exe="none", api="none",
    judgment="deterministic-assert",
)]
#[test]
#[ignore] // requires a qwen4moe GGUF (LAIATH_TEST_GGUF) + a real GPU
fn verify_logits_rows_match_argmax() {
    let _g = GPU_LOCK.lock().unwrap_or_else(|e| e.into_inner());
    init_env();
    let m = load_model();
    let (goldens, max_ctx, eos) = setup(&m, 2);
    const N: usize = 2;
    const MM: usize = 3;
    let vocab = m.weights.vocab_size;
    let wins: Vec<usize> = (0..N).map(|p| find_window(&goldens[p], MM, &format!("prompt {p}"))).collect();

    // One batched verify over fresh sessions: the per-session argmax lists and, when asked, the host copy of the rows.
    let run = |want_logits: bool| -> (Vec<Vec<u32>>, Option<Vec<f32>>) {
        let rig = build_rig(&m.weights, &m.gpu, max_ctx, N + 1);
        let mut lives: Vec<Live> = (0..N).map(|p| live_at(&m, &rig, &goldens[p], wins[p], max_ctx, eos)).collect();
        let mut snaps: Vec<Qwen4MoeRowSnaps> = (0..N).map(|_| Qwen4MoeRowSnaps::new()).collect();
        for p in 0..N {
            ensure_range(&rig, &mut lives[p], MM);
            snaps[p].ensure(&m.gpu, &lives[p].gc, MM - 1).expect("snaps ensure");
        }
        let ids: Vec<Vec<u32>> = (0..N).map(|p| window_ids(&goldens[p], wins[p], MM)).collect();
        let id_refs: Vec<&[u32]> = ids.iter().map(|v| v.as_slice()).collect();
        let snap_refs: Vec<&Qwen4MoeRowSnaps> = snaps.iter().collect();
        let (mut sr, mut cr) = pick(&mut lives, &[0, 1]);
        let r = batched_verify_n_sessions_m_qwen4moe(&m.weights, &id_refs, &mut sr, &mut cr, &m.gpu, &snap_refs, false, want_logits)
            .expect("batched_verify_n_sessions_m_qwen4moe");
        let rows = want_logits.then(|| {
            let ptr = q4m_verify_logits_dev(&*cr[0], 0, N * MM, vocab).expect("verify logits rows");
            d2h_f32(ptr, N * MM * vocab)
        });
        (r.into_iter().map(|v| v.argmax).collect(), rows)
    };

    let (with, rows) = run(true);
    let rows = rows.expect("rows asked");
    for s in 0..N {
        for t in 0..MM {
            let row = &rows[(s * MM + t) * vocab..(s * MM + t + 1) * vocab];
            // Lowest index of the maximum.
            let best = (1..vocab).fold(0, |b, i| if row[i] > row[b] { i } else { b });
            assert_eq!(best as u32, with[s][t], "session {s} row {t}: logits argmax != device argmax");
        }
    }
    let (without, _) = run(false);
    assert_eq!(with, without, "keeping the logits rows changed the greedy argmax");
}

#[laiath_test_macros::laiath_test(
    wl="ALL", suite="none", tier="T3", status="ignored", needs_gpu="inference",
    model="qwen4-35b-a3b", feature="qwen4moe-batched-decode", exe="none", api="none",
    judgment="deterministic-assert",
)]
#[test]
#[ignore] // requires a qwen4moe GGUF (LAIATH_TEST_GGUF) + a real GPU
fn test_q4m_verify_mixed_accept_rollback() {
    let _g = GPU_LOCK.lock().unwrap_or_else(|e| e.into_inner());
    init_env();
    let m = load_model();
    let (goldens, max_ctx, eos) = setup(&m, 3);
    const MM: usize = 3;
    // Session 0 accepts both drafts, session 1 rejects at position 0 (a = 0), session 2 accepts 1 of 2 (a = 1).
    let acc = [2usize, 0, 1];
    // A window long enough for round 1 (MM outputs) and round 2 (starting after a + 1 committed rows, MM outputs).
    let wins: Vec<usize> = (0..3).map(|p| find_window(&goldens[p], 2 + 1 + MM, &format!("prompt {p}"))).collect();
    // Round 1 ids: golden up to the accept length, a wrong draft after it. Round 2: golden from the committed point.
    let ids1: Vec<Vec<u32>> = (0..3)
        .map(|p| {
            let mut v = window_ids(&goldens[p], wins[p], MM);
            for t in acc[p] + 1..MM {
                v[t] = v[t].wrapping_add(17) % 100_000 + 1000; // never the golden token (checked below)
                assert_ne!(v[t], goldens[p].tokens[wins[p] + t], "wrong draft equals the golden token");
            }
            v
        })
        .collect();
    let ids2: Vec<Vec<u32>> = (0..3).map(|p| goldens[p].tokens[wins[p] + acc[p] + 1..wins[p] + acc[p] + 1 + MM].to_vec()).collect();
    let want2: Vec<Vec<u32>> = (0..3).map(|p| goldens[p].tokens[wins[p] + acc[p] + 2..=wins[p] + acc[p] + 1 + MM].to_vec()).collect();

    for batched in [false, true] {
        for ord in [vec![0usize, 1, 2], vec![1usize, 2, 0]] {
            if !batched && ord != [0, 1, 2] {
                continue;
            }
            let rig = build_rig(&m.weights, &m.gpu, max_ctx, 4);
            let mut lives: Vec<Live> = (0..3).map(|p| live_at(&m, &rig, &goldens[p], wins[p], max_ctx, eos)).collect();
            let mut snaps: Vec<Qwen4MoeRowSnaps> = (0..3).map(|_| Qwen4MoeRowSnaps::new()).collect();
            let pre_pos: Vec<usize> = lives.iter().map(|l| l.s.pos).collect();
            for p in 0..3 {
                ensure_range(&rig, &mut lives[p], MM);
                snaps[p].ensure(&m.gpu, &lives[p].gc, MM - 1).expect("snaps ensure");
            }
            // The production pre-verify capture, right before the verify.
            let pres: Vec<Q4mPreVerify> = lives.iter_mut().map(|l| q4m_pre_verify(&l.gc, &mut l.s)).collect();
            // Round 1.
            let mut a1: Vec<Vec<u32>> = vec![Vec::new(); 3];
            if batched {
                let id_refs: Vec<&[u32]> = ord.iter().map(|&p| ids1[p].as_slice()).collect();
                let snap_refs: Vec<&Qwen4MoeRowSnaps> = ord.iter().map(|&p| &snaps[p]).collect();
                let (mut sr, mut cr) = pick(&mut lives, &ord);
                let r = batched_verify_n_sessions_m_qwen4moe(&m.weights, &id_refs, &mut sr, &mut cr, &m.gpu, &snap_refs, false, false)
                    .expect("batched verify (round 1)");
                for (row, &p) in ord.iter().enumerate() {
                    a1[p] = r[row].argmax.clone();
                }
            } else {
                for p in 0..3 {
                    let l = &mut lives[p];
                    let v = verify_qwen4moe_snap(&m.weights, &ids1[p], &mut l.s, &m.gpu, &mut l.gc, false, false, Some(&snaps[p]))
                        .expect("solo verify (round 1)");
                    a1[p] = v.argmax;
                }
            }
            for p in 0..3 {
                // Rows 0..=a are decided by golden inputs: argmax equals the golden outputs there.
                assert_eq!(
                    a1[p][..=acc[p]], goldens[p].tokens[wins[p] + 1..=wins[p] + 1 + acc[p]],
                    "batched={batched} order {ord:?}: round 1 accepted rows of prompt {p}"
                );
                // Commit a + 1 rows, restore slot a when the verify ran past it.
                if acc[p] + 1 < MM {
                    let accepted = &ids1[p][..=acc[p]];
                    let l = &mut lives[p];
                    q4m_rollback_session(&m.weights, &mut snaps[p], &mut l.gc, &mut l.s, &pres[p], accepted)
                        .expect("production rollback");
                }
                assert_eq!(lives[p].s.pos, pre_pos[p] + acc[p] + 1, "prompt {p}: committed position");
            }
            // Round 2 from each session's own committed point.
            let mut a2: Vec<Vec<u32>> = vec![Vec::new(); 3];
            for p in 0..3 {
                ensure_range(&rig, &mut lives[p], MM);
            }
            if batched {
                let id_refs: Vec<&[u32]> = ord.iter().map(|&p| ids2[p].as_slice()).collect();
                for p in 0..3 {
                    snaps[p].ensure(&m.gpu, &lives[p].gc, MM - 1).expect("snaps ensure (round 2)");
                }
                let snap_refs: Vec<&Qwen4MoeRowSnaps> = ord.iter().map(|&p| &snaps[p]).collect();
                let (mut sr, mut cr) = pick(&mut lives, &ord);
                let r = batched_verify_n_sessions_m_qwen4moe(&m.weights, &id_refs, &mut sr, &mut cr, &m.gpu, &snap_refs, false, false)
                    .expect("batched verify (round 2)");
                for (row, &p) in ord.iter().enumerate() {
                    a2[p] = r[row].argmax.clone();
                }
            } else {
                for p in 0..3 {
                    let l = &mut lives[p];
                    // K-M14 lazy GDN commit: a plain verify reads the live GDN states, so the round-1 snapshot verify
                    // is resolved and its pending rows applied first (the production order, mtp_qwen4moe.rs do_verify).
                    snaps[p].resolve_open(&mut l.gc).expect("lazy resolve (round 2)");
                    snaps[p].materialize(&mut l.gc).expect("lazy materialize (round 2)");
                    a2[p] = verify_qwen4moe(&m.weights, &ids2[p], &mut l.s, &m.gpu, &mut l.gc, false, false)
                        .expect("solo verify (round 2)")
                        .argmax;
                }
            }
            for p in 0..3 {
                assert_eq!(
                    a2[p], want2[p],
                    "batched={batched} order {ord:?}: round 2 after rollback (a = {}) of prompt {p} != golden", acc[p]
                );
            }
            eprintln!("[q4m-cb-nm] mixed accept rollback batched={batched} order {ord:?} PASS");
        }
    }
}

#[laiath_test_macros::laiath_test(
    wl="ALL", suite="none", tier="T3", status="ignored", needs_gpu="inference",
    model="qwen4-35b-a3b", feature="qwen4moe-batched-decode", exe="none", api="none",
    judgment="deterministic-assert",
)]
#[test]
#[ignore] // requires a qwen4moe GGUF (LAIATH_TEST_GGUF) + a real GPU; re-runs itself in a child process when the cap was already read
fn test_q4m_verify_above_fa_cap() {
    let _g = GPU_LOCK.lock().unwrap_or_else(|e| e.into_inner());
    // The row-cap knob is read once by the host at its first use: set it before any host call of this process.
    unsafe { std::env::set_var("LAIATH_Q4M_CB_ROW_CAP", "8") };
    init_env();
    const CHILD: &str = "LAIATH_Q4M_CB_CAP_CHILD";
    if q4m_cb_row_cap() != Some(8) && std::env::var_os(CHILD).is_none() {
        // An earlier test of this process read the cap (libtest runs the named tests in name order in one process,
        // and the earlier tests dropped their GpuDevice): run this test alone in a child process of this binary,
        // where the host reads the cap after it is set.
        let exe = std::env::current_exe().expect("current_exe");
        eprintln!("[q4m-cb-nm] row cap already read in this process: re-running test_q4m_verify_above_fa_cap in a child");
        let st = std::process::Command::new(exe)
            .args(["--ignored", "--exact", "--nocapture", "--test-threads=1", "test_q4m_verify_above_fa_cap"])
            .env("LAIATH_Q4M_CB_ROW_CAP", "8")
            .env(CHILD, "1")
            .status()
            .expect("spawn the child test process");
        assert!(st.success(), "child run of test_q4m_verify_above_fa_cap failed: {st}");
        return;
    }
    assert_eq!(q4m_cb_row_cap(), Some(8), "LAIATH_Q4M_CB_ROW_CAP was read before this test set it (child process)");
    let m = load_model();
    let (goldens, max_ctx, eos) = setup(&m, 4);
    let (n, mm) = (4usize, 5usize);
    let wins: Vec<usize> = (0..n).map(|p| find_window(&goldens[p], mm, &format!("prompt {p}"))).collect();
    let solo = solo_pass(&m, &goldens, &wins, mm, max_ctx, eos);
    let n_fa = m.weights.layer_types.iter().filter(|lt| matches!(lt, laiath_cache::LayerType::FullAttention)).count() as u64;
    for ord in [(0..n).collect::<Vec<_>>(), rotated(n)] {
        q4m_cb_tally_reset();
        let b = batched_pass(&m, &goldens, &wins, &ord, mm, max_ctx, eos);
        // The window prefill / advance steps do not touch the counters (they run the prefill / decode bodies); the one
        // batched call does. R = 20 at cap 8 = ceil(20 / 8) = 3 row-range launches per FA op.
        let t: std::collections::HashMap<_, _> = q4m_cb_tally_snapshot().into_iter().collect();
        assert_eq!(t["indexer"], n_fa * 3, "indexer tally at R=20 cap 8");
        assert_eq!(t["fa_write"], n_fa * 2 * 3, "fa_write tally (glue + K/V write) at R=20 cap 8");
        assert_eq!(t["sparse_fa"], 0, "sparse_fa runs inside the fused indexer entry");
        assert_eq!(t["fallback"], 0, "a body path reached a prefill / chain route");
        for p in 0..n {
            assert_eq!(b[p], solo[p], "N=4 M=5 cap 8 order {ord:?}: batched != per-session verify for prompt {p}");
        }
    }
    eprintln!("[q4m-cb-nm] above the FA cap (R=20, cap 8) PASS: one batched path, 3 row-range launches per FA op");
}

#[laiath_test_macros::laiath_test(
    wl="ALL", suite="none", tier="T3", status="ignored", needs_gpu="inference",
    model="qwen4-35b-a3b", feature="qwen4moe-batched-decode", exe="none", api="none",
    judgment="deterministic-assert",
)]
#[test]
#[ignore] // requires a qwen4moe GGUF (LAIATH_TEST_GGUF) + a real GPU
fn test_q4m_cb_tally_constant() {
    let _g = GPU_LOCK.lock().unwrap_or_else(|e| e.into_inner());
    init_env();
    let m = load_model();
    let eos = m.tokenizer.eos_token_id;
    let lens = [40usize, 60, 80, 100];
    let prompts: Vec<Vec<u32>> = (0..4).map(|k| make_prompt(&m.tokenizer, k, lens[k])).collect();
    let max_ctx = prompts.iter().map(|p| p.len()).max().unwrap() + 64;

    // Fresh prefilled sessions (+ snapshot slots) for `n` prompts.
    let fresh = |n: usize, mm: usize| {
        let rig = build_rig(&m.weights, &m.gpu, max_ctx, n);
        let mut lives = Vec::new();
        let mut firsts = Vec::new();
        for p in prompts.iter().take(n) {
            let (s, gc, first, _) = prefill_paged(&m, &rig, p, max_ctx);
            lives.push(Live { s, gc });
            firsts.push(first);
        }
        let mut snaps: Vec<Qwen4MoeRowSnaps> = (0..n).map(|_| Qwen4MoeRowSnaps::new()).collect();
        for p in 0..n {
            ensure_range(&rig, &mut lives[p], mm);
            if mm >= 2 {
                snaps[p].ensure(&m.gpu, &lives[p].gc, mm - 1).expect("snaps ensure");
            }
        }
        (rig, lives, firsts, snaps)
    };
    let verify_call = |n: usize, mm: usize| -> Vec<(&'static str, u64)> {
        let (_rig, mut lives, firsts, snaps) = fresh(n, mm);
        let ids: Vec<Vec<u32>> = firsts.iter().map(|&f| vec![f; mm]).collect();
        let id_refs: Vec<&[u32]> = ids.iter().map(|v| v.as_slice()).collect();
        let snap_refs: Vec<&Qwen4MoeRowSnaps> = snaps.iter().collect();
        let ord: Vec<usize> = (0..n).collect();
        let (mut sr, mut cr) = pick(&mut lives, &ord);
        q4m_cb_tally_reset();
        batched_verify_n_sessions_m_qwen4moe(&m.weights, &id_refs, &mut sr, &mut cr, &m.gpu, &snap_refs, false, false)
            .expect("batched verify");
        q4m_cb_tally_snapshot()
    };
    let check = |what: &str, got: &[(&'static str, u64)], rows: usize, mm: usize| {
        let exp = q4m_cb_expected_tally(&m.weights, rows, mm).expect("expected tally");
        for ((k, g), (ek, e)) in got.iter().zip(exp.iter()) {
            assert_eq!(k, ek);
            assert_eq!(g, e, "{what}: tally {k} = {g}, expected {e}");
            // RT-177: every non-FA kind is one call at R <= 20 (cap 20); only conv (fused into gdn), sparse_fa (fused
            // into the indexer) and fallback expect 0; every other expected value must be non-vacuous.
            if *k == "conv" || *k == "sparse_fa" || *k == "fallback" {
                assert_eq!(*e, 0, "{what}: {k} expects 0");
            } else {
                assert!(*e > 0, "{what}: expected tally of {k} is 0 (vacuous)");
            }
        }
        assert!(rows <= 20, "{what}: R = {rows} above the cap-20 grid of this test");
    };
    let mut by_nm: Vec<((usize, usize), Vec<(&'static str, u64)>)> = Vec::new();
    for n in [1usize, 2, 4] {
        for mm in [1usize, 2, 3, 5] {
            let got = verify_call(n, mm);
            check(&format!("verify N={n} M={mm}"), &got, n * mm, mm);
            eprintln!("[q4m-cb-nm] verify N={n} M={mm} tally {got:?}");
            by_nm.push(((n, mm), got));
        }
    }
    // Constant in N and M for every kind at the default caps (R <= 20): the first entry is the base.
    let base = by_nm[0].1.clone();
    for ((n, mm), got) in &by_nm[1..] {
        for ((k, g), (_, b)) in got.iter().zip(base.iter()) {
            // `head` is one call per range of 20 rows; `fa_write` / `indexer` one range at the default cap: all constant.
            // `hc` is one launch per mix at 2..=5 rows (the m-row kernel) and 2 otherwise (rows kernel): still constant
            // in N and M within each band, and `check` above already matched it to `q4m_cb_expected_tally`.
            if *k == "hc" {
                continue;
            }
            assert_eq!(g, b, "kind {k} not constant: base (N=1, M=1) {b}, N={n} M={mm} {g}");
        }
    }
    // AR wrapper at N in {2, 4}.
    for n in [2usize, 4] {
        let (_rig, mut lives, firsts, _) = fresh(n, 1);
        let ord: Vec<usize> = (0..n).collect();
        let (mut sr, mut cr) = pick(&mut lives, &ord);
        let flags = vec![false; n];
        q4m_cb_tally_reset();
        batched_decode_n_sessions_qwen4moe(&m.weights, &firsts, &mut sr, &mut cr, &m.gpu, eos, &flags, &flags, 0)
            .expect("batched AR");
        let got = q4m_cb_tally_snapshot();
        check(&format!("AR N={n}"), &got, n, 1);
        for ((k, g), (_, b)) in got.iter().zip(base.iter()) {
            if *k == "hc" {
                continue; // matched to q4m_cb_expected_tally by `check` (m-row band at 2..=5 rows)
            }
            assert_eq!(g, b, "AR N={n}: kind {k} differs from the verify base");
        }
    }
    // Negative control: four N = 1 verify calls give 4 x one call, more than one N = 4 call.
    let one = verify_call(1, 2);
    let (rig, mut lives, firsts, snaps) = fresh(4, 2);
    q4m_cb_tally_reset();
    for p in 0..4 {
        let ids = vec![firsts[p]; 2];
        let id_refs: Vec<&[u32]> = vec![ids.as_slice()];
        let snap_refs: Vec<&Qwen4MoeRowSnaps> = vec![&snaps[p]];
        let (mut sr, mut cr) = pick(&mut lives, &[p]);
        batched_verify_n_sessions_m_qwen4moe(&m.weights, &id_refs, &mut sr, &mut cr, &m.gpu, &snap_refs, false, false)
            .expect("single-session verify call");
    }
    let _ = &rig;
    let looped = q4m_cb_tally_snapshot();
    for ((k, l), (_, o)) in looped.iter().zip(one.iter()) {
        assert_eq!(*l, 4 * *o, "negative control: 4 one-session calls gave {l} for {k}, expected 4 x {o}");
    }
    let four = &by_nm.iter().find(|(nm, _)| *nm == (4, 2)).expect("N=4 M=2 entry").1;
    assert!(
        looped.iter().zip(four.iter()).any(|((_, l), (_, b))| *l > *b),
        "negative control is vacuous: the looped count equals the batched N=4 count"
    );
    draft_tally_leg(&m, &prompts);
    eprintln!("[q4m-cb-nm] tally constant in N and M, looped control = 4 x single PASS");
}

/// Draft leg of `test_q4m_cb_tally_constant` (WP4b, delta17 RT-176): `batched_draft_qwen4moe` at N in {1, 2, 4}, kind
/// `draft`. The draft step (m = 1 row per session) counts the same number of kernel FFI call sites for every N
/// (R <= 5 keeps eh_proj at one 20-row launch); the catch-up form (m = 2) differs from it ONLY by the extra `eh_proj`
/// launches of `ceil(4 R / 20)` (the Q5_K m-row kernel takes 20 rows per launch); the negative control runs four
/// one-session calls and must count 4 x one call.
fn draft_tally_leg(m: &Model, prompts: &[Vec<u32>]) {
    let wide = 4 * m.weights.hidden_size;
    let mut sets = draft_sets(m, 4);
    for p in 0..4 {
        let h = synth_h(100 + p as u64, DRAFT_TALLY_POS, wide);
        mtp_prefix(m, &mut sets[p], &prompts[p], &h, DRAFT_TALLY_POS);
    }
    let count = |sets: &mut Vec<Qwen4MoeMtpScratch>, pids: &[usize], mm: usize| -> u64 {
        let ids: Vec<Vec<u32>> = pids.iter().map(|&p| prompts[p][DRAFT_TALLY_POS..DRAFT_TALLY_POS + mm].to_vec()).collect();
        let hs: Vec<Vec<f32>> = pids.iter().map(|&p| synth_h(200 + p as u64, mm, wide)).collect();
        let inputs: Vec<DraftSessionIn<'_>> = (0..pids.len())
            .map(|i| DraftSessionIn { h: HcIn::Host(&hs[i]), ids: &ids[i], pos0: DRAFT_TALLY_POS })
            .collect();
        let mut refs = pick_sets(sets, pids);
        q4m_cb_tally_reset();
        batched_draft_qwen4moe(&m.weights, mtp_head(m), &mut refs, &inputs, &m.gpu).expect("batched draft (tally)");
        q4m_cb_draft_tally()
    };
    let base = count(&mut sets, &[0], 1);
    assert!(base > 0, "draft tally of one session is 0 (vacuous)");
    for pids in [vec![0usize, 1], vec![0, 1, 2, 3]] {
        let c = count(&mut sets, &pids, 1);
        assert_eq!(c, base, "draft tally N={} m=1: {c} != N=1 {base} (a per-session loop in the draft)", pids.len());
    }
    for pids in [vec![0usize], vec![0, 1], vec![0, 1, 2, 3]] {
        let rows = pids.len() * 2;
        let c = count(&mut sets, &pids, 2);
        let want = base + (4 * rows).div_ceil(20) as u64 - 1;
        assert_eq!(c, want, "draft tally N={} m=2: {c} != N=1 base {base} + eh_proj chunks", pids.len());
    }
    // Negative control: four one-session calls give 4 x one call, more than the one N = 4 call.
    let mut looped = 0u64;
    for p in 0..4usize {
        looped += count(&mut sets, &[p], 1);
    }
    assert_eq!(looped, 4 * base, "negative control: four one-session draft calls gave {looped}, expected 4 x {base}");
    assert!(looped > count(&mut sets, &[0, 1, 2, 3], 1), "draft negative control is vacuous");
    eprintln!("[q4m-cb-nm] draft tally constant in N (m=1 base {base}), catch-up differs only by eh_proj chunks, looped = 4 x single PASS");
}

/// LAUNCH-PROBE body (WP4, delta17 RT-178, prd.md:54): the process prefills the SAME four prompts whatever `mm` is,
/// then runs one WARM-UP verify forward over all four sessions and ONE measured verify forward over the same four
/// (N = 4, R = 4 x `mm`). Everything but the verify forwards' own launches is identical in the m2 / m3 / m5
/// processes, so the total device `Calls` of the unitrace `-d` summaries differ only by launches that depend on M; the
/// ULT command compares the three totals. Bounded: the 4 prompts and 2 calls, no other loop.
fn launch_probe(mm: usize) {
    let _g = GPU_LOCK.lock().unwrap_or_else(|e| e.into_inner());
    init_env();
    let m = load_model();
    let lens = [40usize, 60, 80, 100];
    let prompts: Vec<Vec<u32>> = (0..4).map(|k| make_prompt(&m.tokenizer, k, lens[k])).collect();
    let max_ctx = prompts.iter().map(|p| p.len()).max().unwrap() + 64;
    let rig = build_rig(&m.weights, &m.gpu, max_ctx, 4);
    let (mut lives, mut firsts) = (Vec::new(), Vec::new());
    for p in &prompts {
        let (s, gc, first, _) = prefill_paged(&m, &rig, p, max_ctx);
        lives.push(Live { s, gc });
        firsts.push(first);
    }
    let mut snaps: Vec<Qwen4MoeRowSnaps> = (0..4).map(|_| Qwen4MoeRowSnaps::new()).collect();
    for p in 0..4 {
        snaps[p].ensure(&m.gpu, &lives[p].gc, mm - 1).expect("snaps ensure");
    }
    for label in ["warm-up", "measured"] {
        for l in lives.iter_mut() {
            ensure_range(&rig, l, mm);
        }
        let ids: Vec<Vec<u32>> = firsts.iter().map(|&f| vec![f; mm]).collect();
        let id_refs: Vec<&[u32]> = ids.iter().map(|v| v.as_slice()).collect();
        let snap_refs: Vec<&Qwen4MoeRowSnaps> = snaps.iter().collect();
        let (mut sr, mut cr) = pick(&mut lives, &[0, 1, 2, 3]);
        q4m_cb_tally_reset();
        let r = batched_verify_n_sessions_m_qwen4moe(&m.weights, &id_refs, &mut sr, &mut cr, &m.gpu, &snap_refs, false, false)
            .expect("batched_verify_n_sessions_m_qwen4moe (launch probe)");
        println!("LAUNCH-PROBE-RUN m={mm} {label} rows={} tally={:?}", 4 * mm, q4m_cb_tally_snapshot());
        for (f, v) in firsts.iter_mut().zip(r.iter()) {
            *f = v.argmax[mm - 1];
        }
    }
}

#[laiath_test_macros::laiath_test(
    wl="ALL", suite="none", tier="T3", status="ignored", needs_gpu="inference",
    model="qwen4-35b-a3b", feature="qwen4moe-batched-decode", exe="none", api="none",
    judgment="deterministic-assert",
)]
#[test]
#[ignore] // requires a qwen4moe GGUF (LAIATH_TEST_GGUF) + a real GPU; run under unitrace -d
fn q4m_cb_launch_probe_m2() {
    launch_probe(2);
}

#[laiath_test_macros::laiath_test(
    wl="ALL", suite="none", tier="T3", status="ignored", needs_gpu="inference",
    model="qwen4-35b-a3b", feature="qwen4moe-batched-decode", exe="none", api="none",
    judgment="deterministic-assert",
)]
#[test]
#[ignore] // requires a qwen4moe GGUF (LAIATH_TEST_GGUF) + a real GPU; run under unitrace -d
fn q4m_cb_launch_probe_m3() {
    launch_probe(3);
}

#[laiath_test_macros::laiath_test(
    wl="ALL", suite="none", tier="T3", status="ignored", needs_gpu="inference",
    model="qwen4-35b-a3b", feature="qwen4moe-batched-decode", exe="none", api="none",
    judgment="deterministic-assert",
)]
#[test]
#[ignore] // requires a qwen4moe GGUF (LAIATH_TEST_GGUF) + a real GPU; run under unitrace -d
fn q4m_cb_launch_probe_m5() {
    launch_probe(5);
}

// ---------------------------------------------------------------------------------------------------------
// WP4b: batched MTP draft vs the solo `mtp_forward_qwen4moe`
// ---------------------------------------------------------------------------------------------------------

/// MTP KV positions of the draft tests (the pool of `Qwen4MoeMtpKv::alloc_sets` is sized once).
const DRAFT_CTX: usize = 256;
/// MTP KV prefix length of the tally / probe draft calls.
const DRAFT_TALLY_POS: usize = 20;
/// Chained single-row draft steps after the catch-up call.
const DRAFT_CHAIN: usize = 3;

fn mtp_head(m: &Model) -> &laiath_core::model::arch::qwen4moe_mtp::Qwen4MoeMtpHead {
    m.weights.qwen4moe.as_ref().and_then(|g| g.mtp.as_ref()).expect("MTP head not loaded (LAIATH_NO_MTP set?)")
}

/// Deterministic synthetic stream rows in [-1, 1): the draft math runs on any finite `h`, equality does not need the
/// main model stream.
fn synth_h(seed: u64, rows: usize, wide: usize) -> Vec<f32> {
    let mut x = seed.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
    (0..rows * wide)
        .map(|_| {
            x = x.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
            ((x >> 40) as f32 / (1u64 << 24) as f32 - 0.5) * 2.0
        })
        .collect()
}

/// `n` MTP sets on ONE shared KV backing (the pool shape, RT-181): set i owns its own pages.
fn draft_sets(m: &Model, n: usize) -> Vec<Qwen4MoeMtpScratch> {
    Qwen4MoeMtpKv::alloc_sets(&m.gpu, DRAFT_CTX, n)
        .expect("alloc_sets")
        .into_iter()
        .map(|kv| Qwen4MoeMtpScratch::new_with_kv(&m.gpu, &m.weights, kv).expect("MTP scratch set"))
        .collect()
}

/// Disjoint `&mut` of `sets` in row order `ord` (set index = pid).
fn pick_sets<'a>(sets: &'a mut [Qwen4MoeMtpScratch], ord: &[usize]) -> Vec<&'a mut Qwen4MoeMtpScratch> {
    let mut slots: Vec<Option<&'a mut Qwen4MoeMtpScratch>> = sets.iter_mut().map(Some).collect();
    ord.iter().map(|&p| slots[p].take().expect("pid listed twice")).collect()
}

/// MTP KV rows of positions `[0, n)` from `ids` and host stream rows `h` (>= n - 1 rows): row r pairs (h_{r-1}, e(t_r)),
/// position 0 pairs a zero h; slices of at most 64 rows.
fn mtp_prefix(m: &Model, sc: &mut Qwen4MoeMtpScratch, ids: &[u32], h: &[f32], n: usize) {
    if n == 0 {
        return;
    }
    let wide = 4 * m.weights.hidden_size;
    let mut hprev = vec![0.0f32; wide];
    hprev.extend_from_slice(&h[..(n - 1) * wide]);
    let mut p = 0usize;
    while p < n {
        let c = (n - p).min(64);
        mtp_forward_qwen4moe(
            &m.weights, mtp_head(m), sc, HcIn::Host(&hprev[p * wide..(p + c) * wide]), &ids[p..p + c], p, MtpNeed::KvOnly, &m.gpu,
        )
        .expect("MTP prefix slice");
        p += c;
    }
}

fn d2h_f32(ptr: *const f32, n: usize) -> Vec<f32> {
    let mut v = vec![0.0f32; n];
    unsafe {
        laiath_kernels::gpu::laiath_gpu_memcpy_d2h_raw(v.as_mut_ptr() as *mut u8, ptr as *const u8, (n * std::mem::size_of::<f32>()) as i64);
    }
    v
}

/// One draft scenario: tokens of positions `[0, pos0 + mm)`, host stream rows of the same positions, a catch-up call of
/// `mm` rows at `[pos0, pos0 + mm)` (row r pairs `h_{pos0 + r - 1}` with `t_{pos0 + r}`), then `DRAFT_CHAIN` chained
/// single-row steps feeding back the previous argmax and last-row stream.
struct DraftCase {
    ids: Vec<u32>,
    h: Vec<f32>,
    pos0: usize,
    mm: usize,
}

fn draft_case(m: &Model, tok: &[u32], k: usize, pos0: usize, mm: usize) -> DraftCase {
    let wide = 4 * m.weights.hidden_size;
    assert!(tok.len() >= pos0 + mm, "prompt {k} has {} < {} tokens", tok.len(), pos0 + mm);
    DraftCase { ids: tok[..pos0 + mm].to_vec(), h: synth_h(7 + k as u64, pos0 + mm, wide), pos0, mm }
}

/// The h rows of the catch-up call: `h_{pos0 - 1} .. h_{pos0 + mm - 2}`.
fn catchup_h<'a>(m: &Model, c: &'a DraftCase) -> &'a [f32] {
    let wide = 4 * m.weights.hidden_size;
    &c.h[(c.pos0 - 1) * wide..(c.pos0 - 1 + c.mm) * wide]
}

type DraftStep = (u32, Vec<f32>);

/// Solo reference: the catch-up call and the chain through `mtp_forward_qwen4moe` on a standalone scratch.
fn draft_solo(m: &Model, c: &DraftCase) -> Vec<DraftStep> {
    let wide = 4 * m.weights.hidden_size;
    let mut sc = Qwen4MoeMtpScratch::new(&m.gpu, &m.weights, DRAFT_CTX).expect("solo MTP scratch");
    mtp_prefix(m, &mut sc, &c.ids, &c.h, c.pos0);
    let call = |sc: &mut Qwen4MoeMtpScratch, h: &[f32], ids: &[u32], pos0: usize| -> DraftStep {
        let r = mtp_forward_qwen4moe(&m.weights, mtp_head(m), sc, HcIn::Host(h), ids, pos0, MtpNeed::Draft { logits: false }, &m.gpu)
            .expect("solo draft call");
        (r.argmax.expect("solo argmax"), d2h_f32(unsafe { r.hc_out.add((ids.len() - 1) * wide) }, wide))
    };
    let mut out: Vec<DraftStep> = vec![call(&mut sc, catchup_h(m, c), &c.ids[c.pos0..c.pos0 + c.mm], c.pos0)];
    for j in 1..=DRAFT_CHAIN {
        let (d, st) = out[j - 1].clone();
        out.push(call(&mut sc, &st, &[d], c.pos0 + c.mm + j - 1));
    }
    out
}

/// Batched run of every case (set i = case i, ONE shared backing) in row order `ord`: the catch-up call over all
/// sessions (ragged row counts), then the chain steps, each ONE `batched_draft_qwen4moe` call. `ids_override`
/// replaces the catch-up tokens of one case (the positive control). `dev`: the served hand-off (`DraftStream::Device`,
/// each chain step reads the previous call's stream row as `HcIn::Device`; the recorded stream is read back from it).
fn draft_batched(
    m: &Model, cases: &[DraftCase], ord: &[usize], ids_override: Option<(usize, Vec<u32>)>, dev: bool,
) -> Vec<Vec<DraftStep>> {
    let n = cases.len();
    let wide = 4 * m.weights.hidden_size;
    let mut sets = draft_sets(m, n);
    for (p, c) in cases.iter().enumerate() {
        mtp_prefix(m, &mut sets[p], &c.ids, &c.h, c.pos0);
    }
    let mut out: Vec<Vec<DraftStep>> = vec![Vec::new(); n];
    let mut sdev: Vec<Option<*const f32>> = vec![None; n];
    for step in 0..=DRAFT_CHAIN {
        let (mut ids, mut hs, mut pos0): (Vec<Vec<u32>>, Vec<Vec<f32>>, Vec<usize>) = (Vec::new(), Vec::new(), Vec::new());
        for (p, c) in cases.iter().enumerate() {
            if step == 0 {
                let mut t = c.ids[c.pos0..c.pos0 + c.mm].to_vec();
                if let Some((q, o)) = ids_override.as_ref() {
                    if *q == p {
                        t = o.clone();
                    }
                }
                ids.push(t);
                hs.push(catchup_h(m, c).to_vec());
                pos0.push(c.pos0);
            } else {
                let (d, st) = out[p][step - 1].clone();
                ids.push(vec![d]);
                hs.push(st);
                pos0.push(c.pos0 + c.mm + step - 1);
            }
        }
        let inputs: Vec<DraftSessionIn<'_>> = ord
            .iter()
            .map(|&p| {
                let h = match sdev[p] {
                    Some(d) if dev && step > 0 => HcIn::Device(d),
                    _ => HcIn::Host(&hs[p]),
                };
                DraftSessionIn { h, ids: &ids[p], pos0: pos0[p] }
            })
            .collect();
        let mut refs = pick_sets(&mut sets, ord);
        let r = if dev {
            batched_draft_qwen4moe_with(&m.weights, mtp_head(m), &mut refs, &inputs, &m.gpu, DraftStream::Device)
                .expect("batched_draft_qwen4moe_with (device stream)")
        } else {
            batched_draft_qwen4moe(&m.weights, mtp_head(m), &mut refs, &inputs, &m.gpu).expect("batched_draft_qwen4moe")
        };
        assert_eq!(r.len(), ord.len());
        for (row, &p) in ord.iter().enumerate() {
            let st = if dev {
                let d = r[row].stream_dev.expect("device stream row");
                sdev[p] = Some(d);
                d2h_f32(d, wide)
            } else {
                r[row].stream.clone()
            };
            assert_eq!(st.len(), wide, "stream width of session {p}");
            out[p].push((r[row].argmax, st));
        }
    }
    out
}

#[laiath_test_macros::laiath_test(
    wl="ALL", suite="none", tier="T3", status="ignored", needs_gpu="inference",
    model="qwen4-35b-a3b", feature="qwen4moe-batched-decode", exe="none", api="none",
    judgment="deterministic-assert",
)]
#[test]
#[ignore] // requires a qwen4moe GGUF (LAIATH_TEST_GGUF) + a real GPU
fn test_q4m_draft_batched_equiv() {
    let _g = GPU_LOCK.lock().unwrap_or_else(|e| e.into_inner());
    init_env();
    let m = load_model();
    let prompts: Vec<Vec<u32>> = (0..4).map(|k| make_prompt(&m.tokenizer, k, [40usize, 60, 80, 100][k])).collect();
    // Ragged catch-up row counts (a_s + 1): the draft groups sessions of equal m (here {1, 2, 3, 3}); distinct positions.
    let pos0s = [17usize, 23, 29, 31];
    let mms = [3usize, 1, 2, 3];
    let all: Vec<DraftCase> = (0..4).map(|k| draft_case(&m, &prompts[k], k, pos0s[k], mms[k])).collect();
    let solo: Vec<Vec<DraftStep>> = all.iter().map(|c| draft_solo(&m, c)).collect();
    for n in [1usize, 2, 4] {
        let cases: Vec<DraftCase> = (0..n).map(|k| draft_case(&m, &prompts[k], k, pos0s[k], mms[k])).collect();
        for ord in [(0..n).collect::<Vec<_>>(), rotated(n)] {
            for dev in [false, true] {
                let b = draft_batched(&m, &cases, &ord, None, dev);
                for p in 0..n {
                    for (step, (got, want)) in b[p].iter().zip(solo[p].iter()).enumerate() {
                        assert_eq!(
                            got.0, want.0,
                            "N={n} order {ord:?} dev={dev} session {p} step {step}: draft argmax {} != solo {}", got.0, want.0
                        );
                        let first_diff = got.1.iter().zip(want.1.iter()).position(|(a, b)| a.to_bits() != b.to_bits());
                        assert!(
                            first_diff.is_none(),
                            "N={n} order {ord:?} dev={dev} session {p} step {step}: stream differs at element {:?} (batched {:?} solo {:?})",
                            first_diff, first_diff.map(|i| got.1[i]), first_diff.map(|i| want.1[i])
                        );
                    }
                }
                eprintln!(
                    "[q4m-cb-nm] draft N={n} order {ord:?} dev={dev} PASS: catch-up m {:?} + {DRAFT_CHAIN} chain steps == solo, bitwise",
                    &mms[..n]
                );
            }
        }
    }
    // Positive control: one different catch-up token in session 0 must change session 0 draft (the comparison is not
    // vacuous), while the session that did not change keeps matching solo.
    let cases: Vec<DraftCase> = (0..2).map(|k| draft_case(&m, &prompts[k], k, pos0s[k], mms[k])).collect();
    let mut bad = cases[0].ids[cases[0].pos0..cases[0].pos0 + cases[0].mm].to_vec();
    bad[0] = bad[0].wrapping_add(1234) % 100_000 + 1000;
    let b = draft_batched(&m, &cases, &[0, 1], Some((0, bad)), false);
    assert!(
        b[0][0].0 != solo[0][0].0 || b[0][0].1.iter().zip(solo[0][0].1.iter()).any(|(a, b)| a.to_bits() != b.to_bits()),
        "positive control: a mutated catch-up token left session 0 draft equal to solo"
    );
    assert!(
        b[1][0].1.iter().zip(solo[1][0].1.iter()).all(|(a, b)| a.to_bits() == b.to_bits()),
        "positive control: the mutation of session 0 moved session 1 (cross-session bleed)"
    );
    eprintln!("[q4m-cb-nm] draft positive control PASS (a mutated token changes only its own session)");
}

/// LAUNCH-PROBE body of the draft (WP4b, plan.md 30.2): the process builds four MTP sets with the same prefix, runs one
/// WARM-UP draft step over `n` of them and ONE measured step (m = 1 row per session, so R = n). Everything but the draft
/// step own launches is identical in the n1 / n4 processes, so the total device `Calls` of the unitrace `-d` summaries
/// differ only by launches that depend on N; the ULT command compares the two totals. Bounded: four prefixes and 2
/// calls, no other loop.
fn draft_launch_probe(n: usize) {
    let _g = GPU_LOCK.lock().unwrap_or_else(|e| e.into_inner());
    init_env();
    let m = load_model();
    let wide = 4 * m.weights.hidden_size;
    let prompts: Vec<Vec<u32>> = (0..4).map(|k| make_prompt(&m.tokenizer, k, [40usize, 60, 80, 100][k])).collect();
    let mut sets = draft_sets(&m, 4);
    for p in 0..4 {
        mtp_prefix(&m, &mut sets[p], &prompts[p], &synth_h(300 + p as u64, DRAFT_TALLY_POS, wide), DRAFT_TALLY_POS);
    }
    let pids: Vec<usize> = (0..n).collect();
    for label in ["warm-up", "measured"] {
        let ids: Vec<Vec<u32>> = pids.iter().map(|&p| vec![prompts[p][DRAFT_TALLY_POS]]).collect();
        let hs: Vec<Vec<f32>> = pids.iter().map(|&p| synth_h(400 + p as u64, 1, wide)).collect();
        let inputs: Vec<DraftSessionIn<'_>> =
            (0..n).map(|i| DraftSessionIn { h: HcIn::Host(&hs[i]), ids: &ids[i], pos0: DRAFT_TALLY_POS }).collect();
        let mut refs = pick_sets(&mut sets, &pids);
        q4m_cb_tally_reset();
        batched_draft_qwen4moe(&m.weights, mtp_head(&m), &mut refs, &inputs, &m.gpu).expect("batched draft (launch probe)");
        println!("LAUNCH-PROBE-RUN draft n={n} {label} rows={n} tally={}", q4m_cb_draft_tally());
    }
}

#[laiath_test_macros::laiath_test(
    wl="ALL", suite="none", tier="T3", status="ignored", needs_gpu="inference",
    model="qwen4-35b-a3b", feature="qwen4moe-batched-decode", exe="none", api="none",
    judgment="deterministic-assert",
)]
#[test]
#[ignore] // requires a qwen4moe GGUF (LAIATH_TEST_GGUF) + a real GPU; run under unitrace -d
fn q4m_cb_draft_launch_probe_n1() {
    draft_launch_probe(1);
}

#[laiath_test_macros::laiath_test(
    wl="ALL", suite="none", tier="T3", status="ignored", needs_gpu="inference",
    model="qwen4-35b-a3b", feature="qwen4moe-batched-decode", exe="none", api="none",
    judgment="deterministic-assert",
)]
#[test]
#[ignore] // requires a qwen4moe GGUF (LAIATH_TEST_GGUF) + a real GPU; run under unitrace -d
fn q4m_cb_draft_launch_probe_n4() {
    draft_launch_probe(4);
}
