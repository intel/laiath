// Copyright (C) 2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0

//! Bonsai 27B (Hadamard-rotated, type-143) N-session x ragged-M batched verify / AR / draft:
//! GPU equivalence and launch-tally tests (task 12-12-bonsai27b-batch-decode, WP-S1q4, case V03).
//!
//! Every batched row must equal the single-session rotated route (`fast_batched_verify_qwen` /
//! `decode_step_fast` on a fresh solo session of the same prompt). The C-LAUNCH tally
//! (`rot_cb_tally`) must be constant in N and M and must be seen through the two serving entries.
//!
//! Run (V03):
//!   cd laiath && ONEAPI_DEVICE_SELECTOR=level_zero:0 LAIATH_BONSAI27B_GGUF=<bonsai mtp gguf> \
//!     cargo test -p laiath-core --release --features sycl --test bonsai_cb_n_m_verify_equiv_test \
//!     -- rot_cb_verify_n_m_equiv rot_cb_verify_ragged_mixed_accept rot_cb_verify_above_fa_cap \
//!     rot_cb_tally_constant_in_n_m rot_cb_ar_join_leave rot_cb_r2r_repeat \
//!     rot_cb_draft_rows_equal_solo rot_cb_serving_entry_tally --exact --nocapture --test-threads=1
//! A missing GGUF prints `SKIP: <reason>` (a SKIP is a non-PASS case result).

#![cfg(feature = "sycl")]

use std::collections::HashMap;
use std::sync::{Arc, Mutex, Once};

use laiath_cache::backend::KvCacheBackend;
use laiath_cache::cache::KVCacheCoordinator;
use laiath_cache::memory::BlockPool;
use laiath_cache::radix::RadixTree;
use laiath_cache::SharedBlockPool;

use laiath_core::cache::Session;
use laiath_core::model::forward::int4::{
    batched_decode_n_sessions_lp_qwen, batched_verify_n_sessions_m_qwen, decode_step_fast,
    fast_batched_verify_qwen, prefill_with_cache_qwen, GpuSessionCache,
};
use laiath_core::model::forward::qwen::batched_rot::{
    rot_cb_expected_tally, rot_cb_tally, rot_cb_tally_reset,
};
use laiath_core::model::gdn_pertok_pool::GdnPertokPool;
use laiath_core::model::generate::argmax;
use laiath_core::model::gguf::GgufFile;
use laiath_core::model::mtp::{
    batched_mtp_draft_step_n_sessions, mtp_draft_step_chained, mtp_draft_step_soa, mtp_prefill_soa,
    MtpHeadWeightsSoa, MtpPagedSideChannel, MtpPagedSideChannelBatched, MtpScratchBuffersSoa,
    SessionMtpInputs,
};
use laiath_core::model::mtp_scratch_pool::MtpBatchedScratch;
use laiath_core::model::shared_kv_backing::SharedKvBacking;
use laiath_core::model::tokenizer::{ChatMessage, Tokenizer};
use laiath_core::model::weights::ModelWeights;
use laiath_kernels::gpu::GpuDevice;

const DEFAULT_GGUF: &str = "Ternary-Bonsai-2.5-27B-GGUF/Ternary-Bonsai-2.5-27B-PTQ1_0-mtp.gguf";

struct Model {
    gpu: GpuDevice,
    weights: ModelWeights,
    tokenizer: Tokenizer,
    gguf_path: String,
    eos: u32,
    vocab: usize,
    n_fa: usize,
}

struct SendModel(Model);
// SAFETY: the model is only ever touched while the `GPU_LOCK` guard is held (one test at a time).
unsafe impl Send for SendModel {}

/// One shared lock + lazily loaded model: `GpuDevice` drop shuts the device down, so the model is
/// loaded once per process and never dropped; the tests never overlap.
static GPU_LOCK: Mutex<Option<SendModel>> = Mutex::new(None);

fn init_env() {
    static ONCE: Once = Once::new();
    // The C-LAUNCH tally gate is read once per process: set before any forward runs.
    ONCE.call_once(|| unsafe { std::env::set_var("LAIATH_ROT_CB_TALLY", "1") });
}

fn load_model() -> Option<Model> {
    let path = std::env::var("LAIATH_BONSAI27B_GGUF").unwrap_or_else(|_| laiath_test_meta::model_path_str(DEFAULT_GGUF));
    if !std::path::Path::new(&path).exists() {
        eprintln!("SKIP: Bonsai GGUF not found at {path} (set LAIATH_BONSAI27B_GGUF)");
        return None;
    }
    assert_ne!(
        std::env::var("LAIATH_ROT_VERIFY_SEQ").ok().as_deref(),
        Some("1"),
        "the batched route is under test; unset LAIATH_ROT_VERIFY_SEQ"
    );
    eprintln!("[rot-cb] gguf = {path}");
    let gguf = GgufFile::open(&path).expect("open bonsai gguf");
    let tokenizer = Tokenizer::from_gguf(&gguf).expect("tokenizer");
    let gpu = GpuDevice::init().expect("GPU init");
    let mut weights = ModelWeights::load(&gguf, &gpu).expect("load bonsai");
    weights.convert_layers_q8_to_soa(&gpu).expect("convert_layers_q8_to_soa");
    assert!(weights.hadamard.is_some(), "Bonsai trunk must be Hadamard-rotated");
    let n_fa = weights
        .layer_types
        .iter()
        .filter(|lt| matches!(lt, laiath_cache::LayerType::FullAttention))
        .count();
    let eos = tokenizer.eos_token_id;
    let vocab = weights.vocab_size;
    Some(Model { gpu, weights, tokenizer, gguf_path: path, eos, vocab, n_fa })
}

/// `init_env()` first, then the shared model under the GPU lock; returns without running `f` (after
/// the SKIP line) when the GGUF is absent.
fn with_model(f: impl FnOnce(&Model)) {
    init_env();
    let mut g = GPU_LOCK.lock().unwrap_or_else(|e| e.into_inner());
    if g.is_none() {
        match load_model() {
            Some(m) => *g = Some(SendModel(m)),
            None => return,
        }
    }
    f(&g.as_ref().expect("model loaded").0);
}

// ---------------------------------------------------------------------------------------------
// Rig helpers (standalone paged sessions: each session owns its KV backing)
// ---------------------------------------------------------------------------------------------

/// Distinct chat-templated prompt number `k` (about 30-45 tokens).
fn prompt_ids(m: &Model, k: usize) -> Vec<u32> {
    const THINGS: [&str; 8] = ["river", "lantern", "compass", "orchard", "harbor", "violin", "glacier", "market"];
    const PLACES: [&str; 6] = ["Aldburg", "Brissa", "Corvane", "Dunmore", "Estrel", "Fallowick"];
    let text = format!(
        "Case {k}: the {} number {} was carried from {} to {} by traveller {}. \
         Say in one short sentence what was carried.",
        THINGS[(k * 3 + 1) % 8], k * 37 + 11, PLACES[k % 6], PLACES[(k * 5 + 2) % 6], k * 13 + 5,
    );
    m.tokenizer.apply_chat_template(&[ChatMessage::user(&text)], true, Some(false))
}

fn max_ctx_of(prompt: &[u32]) -> usize {
    prompt.len() + 64
}

fn prefill(m: &Model, prompt: &[u32]) -> (Session, GpuSessionCache, u32) {
    let w = &m.weights;
    let max_context = max_ctx_of(prompt);
    let mut sess = Session::new_paged(
        &w.layer_types, w.n_kv_heads, w.head_dim, max_context, w.config.gdn_geometry(),
    );
    let mut cache = GpuSessionCache::from_session_standalone(&sess, w, &m.gpu)
        .expect("from_session_standalone");
    if let Some(coord) = cache.coord.clone() {
        cache.allocate_paged_blocks(&coord, max_context).expect("allocate_paged_blocks");
    }
    let mut emb: Vec<(usize, Arc<Vec<f32>>)> = Vec::new();
    let pre = prefill_with_cache_qwen(w, prompt, &mut sess, &m.gpu, Some(&mut cache), Vec::new(), &mut emb)
        .expect("prefill");
    let first = argmax(&pre.logits);
    (sess, cache, first)
}

fn build_batch(m: &Model, prompts: &[Vec<u32>]) -> Vec<(Session, GpuSessionCache)> {
    prompts.iter().map(|p| { let (s, c, _) = prefill(m, p); (s, c) }).collect()
}

/// `chain[0]` = prefill argmax, `chain[i + 1]` = solo `decode_step_fast` fed `chain[i]`; `len` tokens.
fn ar_chain(m: &Model, prompt: &[u32], len: usize) -> Vec<u32> {
    let (mut s, mut c, first) = prefill(m, prompt);
    let mut chain = vec![first];
    while chain.len() < len {
        let r = decode_step_fast(&m.weights, *chain.last().unwrap(), &mut s, &m.gpu, Some(&mut c), m.eos, false, false)
            .expect("decode_step_fast (chain)");
        chain.push(r.next_token);
    }
    chain
}

fn read_logits(m: &Model, cache: &GpuSessionCache, rows: usize) -> Vec<f32> {
    m.gpu.sync();
    let mut v = vec![0.0f32; rows * m.vocab];
    cache.verify_logits_batch.as_ref().expect("verify_logits_batch")
        .copy_to_host(&mut v).expect("verify logits d2h");
    v
}

/// (next token, hidden row) of one M=1 `fast_batched_verify_qwen` call made with `want_hidden`.
fn one_step(next: Vec<u32>, hidden: Option<Vec<Vec<f32>>>) -> (u32, Vec<f32>) {
    let mut h = hidden.expect("M=1 verify with want_hidden returns the hidden row");
    assert_eq!((next.len(), h.len()), (1, 1), "M=1 verify returns one token and one hidden row");
    (next[0], h.remove(0))
}

fn bits_eq(a: &[f32], b: &[f32]) -> bool {
    a.len() == b.len() && a.iter().zip(b).all(|(x, y)| x.to_bits() == y.to_bits())
}

struct Solo {
    next: Vec<u32>,
    logits: Vec<f32>,
    hidden: Option<Vec<Vec<f32>>>,
}

/// N=1 oracle: fresh solo session of `prompt`, one `fast_batched_verify_qwen` of `toks`.
/// M=1 routes to `decode_step_fast` (verify.rs m == 1), which writes no `verify_logits_batch`:
/// `logits` stays empty there and the caller compares tokens + hidden rows instead.
fn oracle_verify(m: &Model, prompt: &[u32], toks: &[u32], want_hidden: bool) -> Solo {
    let (mut s, mut c, _) = prefill(m, prompt);
    let mut pool = GdnPertokPool::new(1);
    let r = fast_batched_verify_qwen(&m.weights, toks, &mut s, &m.gpu, &mut c, &mut pool, 0, m.eos, false, want_hidden)
        .expect("fast_batched_verify_qwen (oracle)");
    let logits = if toks.len() >= 2 { read_logits(m, &c, toks.len()) } else { Vec::new() };
    Solo { next: r.next_tokens, logits, hidden: r.hidden_states }
}

fn pick<'a>(
    owned: &'a mut [(Session, GpuSessionCache)],
    idx: &[usize],
) -> (Vec<&'a mut Session>, Vec<&'a mut GpuSessionCache>) {
    let (mut ss, mut cs) = (Vec::new(), Vec::new());
    for (i, (s, c)) in owned.iter_mut().enumerate() {
        if idx.contains(&i) {
            ss.push(s);
            cs.push(c);
        }
    }
    (ss, cs)
}

type VerifyOut = Vec<(Vec<u32>, Option<Vec<Vec<f32>>>)>;

/// The serving verify entry over every session of `owned` (slots 0..n).
fn entry_verify(
    m: &Model,
    owned: &mut [(Session, GpuSessionCache)],
    toks: &[Vec<u32>],
    pool: &mut GdnPertokPool,
    want_hidden: bool,
) -> VerifyOut {
    let n = owned.len();
    let idx: Vec<usize> = (0..n).collect();
    let slots: Vec<usize> = (0..n).collect();
    let masks = vec![false; n];
    let (mut ss, mut cs) = pick(owned, &idx);
    let r = batched_verify_n_sessions_m_qwen(
        &m.weights, toks, &mut ss, &mut cs, &m.gpu, pool, &slots, m.eos, &masks, want_hidden,
    )
    .expect("batched_verify_n_sessions_m_qwen");
    r.into_iter().map(|x| (x.next_tokens, x.hidden_states)).collect()
}

/// Number of (session, position) rows of `logits` (batched, row = session start + j) that differ
/// bitwise from the solo oracle rows, plus argmax differences.
fn row_mismatches(m: &Model, ms: &[usize], logits: &[f32], res: &VerifyOut, solos: &[&Solo]) -> usize {
    let mut bad = 0usize;
    let mut row0 = 0usize;
    for (s, &mm) in ms.iter().enumerate() {
        for j in 0..mm {
            let b = &logits[(row0 + j) * m.vocab..(row0 + j + 1) * m.vocab];
            let o = &solos[s].logits[j * m.vocab..(j + 1) * m.vocab];
            if !bits_eq(b, o) || res[s].0[j] != solos[s].next[j] {
                bad += 1;
            }
        }
        row0 += mm;
    }
    bad
}

fn expected_tally(m: &Model, cache: &GpuSessionCache) -> [u32; 6] {
    rot_cb_expected_tally(cache.gdn_states.len(), m.n_fa)
}

// ---------------------------------------------------------------------------------------------
// 1. rot_cb_verify_n_m_equiv
// ---------------------------------------------------------------------------------------------

#[laiath_test_macros::laiath_test(wl="ALL", suite="none", tier="T3", status="active", needs_gpu="inference", model="qwen3.8", feature="M3-batching,M5-spec-decode", exe="none", api="none", judgment="deterministic-assert")]
#[test]
fn rot_cb_verify_n_m_equiv() {
    with_model(|m| {
        let prompts: Vec<Vec<u32>> = (0..4).map(|k| prompt_ids(m, k)).collect();
        let chains: Vec<Vec<u32>> = prompts.iter().map(|p| ar_chain(m, p, 3)).collect();
        let mut oracles: HashMap<(usize, usize), Solo> = HashMap::new();
        for &n in &[1usize, 2, 4] {
            for &mm in &[2usize, 3] {
                for p in 0..n {
                    oracles.entry((p, mm)).or_insert_with(|| oracle_verify(m, &prompts[p], &chains[p][..mm], false));
                }
                let mut owned = build_batch(m, &prompts[..n]);
                let toks: Vec<Vec<u32>> = (0..n).map(|p| chains[p][..mm].to_vec()).collect();
                let mut pool = GdnPertokPool::new(n);
                let res = entry_verify(m, &mut owned, &toks, &mut pool, false);
                let logits = read_logits(m, &owned[0].1, n * mm);
                let solos: Vec<&Solo> = (0..n).map(|p| &oracles[&(p, mm)]).collect();
                let bad = row_mismatches(m, &vec![mm; n], &logits, &res, &solos);
                println!("ROWEQ n={n} m={mm} rows={} mismatches={bad}", n * mm);
                assert_eq!(bad, 0, "batched rows != single-session rotated route at n={n} m={mm}");
            }
        }
    });
}

// ---------------------------------------------------------------------------------------------
// 2. rot_cb_verify_ragged_mixed_accept (RT-53)
// ---------------------------------------------------------------------------------------------

#[laiath_test_macros::laiath_test(wl="ALL", suite="none", tier="T3", status="active", needs_gpu="inference", model="qwen3.8", feature="M3-batching,M5-spec-decode", exe="none", api="none", judgment="deterministic-assert")]
#[test]
fn rot_cb_verify_ragged_mixed_accept() {
    with_model(|m| {
        let ms = [1usize, 3, 2, 3];
        // commit_idx < M-1 in slots 1..3 (forced partial accept); slot 0 is the M=1 row.
        let commit = [0usize, 1, 0, 1];
        let n = ms.len();
        let prompts: Vec<Vec<u32>> = (0..n).map(|k| prompt_ids(m, k)).collect();
        let chains: Vec<Vec<u32>> = prompts.iter().map(|p| ar_chain(m, p, 3)).collect();
        let toks: Vec<Vec<u32>> = (0..n).map(|s| chains[s][..ms[s]].to_vec()).collect();

        let mut owned = build_batch(m, &prompts);
        let starts: Vec<usize> = owned.iter().map(|(s, _)| s.pos).collect();
        let mut pool = GdnPertokPool::new(n);
        let res = entry_verify(m, &mut owned, &toks, &mut pool, false);

        // Full byte count of a rotated rollback that restored the f32 state + f32 conv + bf16 conv.
        let full_bytes = |c: &GpuSessionCache| -> usize {
            (0..c.gdn_conv_states_bf16.len())
                .map(|i| c.gdn_states[i].len() * 4 + c.gdn_conv_states[i].len() * 4 + c.gdn_conv_states[i].len() * 2)
                .sum()
        };
        let mut restored = 0usize;
        for (s, (sess, cache)) in owned.iter_mut().enumerate() {
            let rb = cache.rollback_gdn_to_committed(&pool, s, sess, starts[s], commit[s]);
            assert_eq!(sess.pos, starts[s] + commit[s] + 1, "slot {s}: session pos after rollback");
            if rb == full_bytes(cache) {
                restored += 1;
            }
        }
        // Next step of every session, batched side. The step is M=1, which routes to
        // `decode_step_fast` (no `verify_logits_batch` write): compare its next token and its
        // hidden row (the lm-head input; same route on both sides) instead of logits.
        let mut one = GdnPertokPool::new(1);
        let mut got: Vec<(u32, Vec<f32>)> = Vec::new();
        let mut next_tok: Vec<u32> = Vec::new();
        for (s, (sess, cache)) in owned.iter_mut().enumerate() {
            let nt = res[s].0[commit[s]];
            next_tok.push(nt);
            let r = fast_batched_verify_qwen(&m.weights, &[nt], sess, &m.gpu, cache, &mut one, 0, m.eos, false, true)
                .expect("next step (batched side)");
            got.push(one_step(r.next_tokens, r.hidden_states));
        }
        // Oracle: the same rollback through the N=1 route.
        let mut all_bitwise = true;
        for s in 0..n {
            let (mut sess, mut cache, _) = prefill(m, &prompts[s]);
            let start = sess.pos;
            let mut p1 = GdnPertokPool::new(1);
            let r = fast_batched_verify_qwen(&m.weights, &toks[s], &mut sess, &m.gpu, &mut cache, &mut p1, 0, m.eos, false, false)
                .expect("oracle verify");
            cache.rollback_gdn_to_committed(&p1, 0, &mut sess, start, commit[s]);
            let nt = r.next_tokens[commit[s]];
            let r1 = fast_batched_verify_qwen(&m.weights, &[nt], &mut sess, &m.gpu, &mut cache, &mut p1, 0, m.eos, false, true)
                .expect("next step (oracle)");
            let want = one_step(r1.next_tokens, r1.hidden_states);
            if nt != next_tok[s] || got[s].0 != want.0 || !bits_eq(&got[s].1, &want.1) {
                all_bitwise = false;
                eprintln!("[rot-cb] ragged slot {s}: next-step token/hidden differ from the N=1 oracle");
            }
        }
        println!(
            "RAGGED m=1,3,2,3 next_bitwise={} conv_f32_restored={restored}/{n}", all_bitwise as u8,
        );
        assert!(all_bitwise, "next-step token/hidden after per-session rollback != N=1 oracle");
        assert_eq!(restored, n, "every slot must restore its conv_f32 rows (per-slot pool flag)");
    });
}

// ---------------------------------------------------------------------------------------------
// 3. rot_cb_verify_above_fa_cap
// ---------------------------------------------------------------------------------------------

#[laiath_test_macros::laiath_test(wl="ALL", suite="none", tier="T3", status="active", needs_gpu="inference", model="qwen3.8", feature="M3-batching,M5-spec-decode", exe="none", api="none", judgment="deterministic-assert")]
#[test]
fn rot_cb_verify_above_fa_cap() {
    with_model(|m| {
        let (n, mm) = (6usize, 3usize);
        let prompts: Vec<Vec<u32>> = (0..n).map(|k| prompt_ids(m, k)).collect();
        let chains: Vec<Vec<u32>> = prompts.iter().map(|p| ar_chain(m, p, mm)).collect();
        let solos: Vec<Solo> = (0..n).map(|p| oracle_verify(m, &prompts[p], &chains[p][..mm], false)).collect();
        let mut owned = build_batch(m, &prompts);
        let toks: Vec<Vec<u32>> = chains.clone();
        let mut pool = GdnPertokPool::new(n);
        rot_cb_tally_reset();
        let res = entry_verify(m, &mut owned, &toks, &mut pool, false);
        let t = rot_cb_tally();
        let logits = read_logits(m, &owned[0].1, n * mm);
        let refs: Vec<&Solo> = solos.iter().collect();
        let bad = row_mismatches(m, &vec![mm; n], &logits, &res, &refs);
        println!("FACAP n={n} m={mm} rows={} batch_n={} mismatches={bad}", n * mm, t.last_batch_n);
        assert_eq!(t.last_batch_n as usize, n, "18 rows must stay ONE batched path");
        assert_eq!(bad, 0, "rows above the FA fast-path cap differ from the N=1 route");
    });
}

// ---------------------------------------------------------------------------------------------
// 4. rot_cb_tally_constant_in_n_m
// ---------------------------------------------------------------------------------------------

#[laiath_test_macros::laiath_test(wl="ALL", suite="none", tier="T3", status="active", needs_gpu="inference", model="qwen3.8", feature="M3-batching,M5-spec-decode", exe="none", api="none", judgment="deterministic-assert")]
#[test]
fn rot_cb_tally_constant_in_n_m() {
    with_model(|m| {
        let mut all_equal = true;
        for &n in &[1usize, 2, 4] {
            for &mm in &[2usize, 3] {
                let prompts: Vec<Vec<u32>> = (0..n).map(|k| prompt_ids(m, k)).collect();
                let mut owned = Vec::new();
                let mut toks: Vec<Vec<u32>> = Vec::new();
                for p in &prompts {
                    let (s, c, first) = prefill(m, p);
                    owned.push((s, c));
                    // Tokens only drive the launch count: any in-vocab ids do.
                    toks.push((0..mm).map(|j| (first + 7 * j as u32) % m.vocab as u32).collect());
                }
                let want = expected_tally(m, &owned[0].1);
                let mut pool = GdnPertokPool::new(n);
                rot_cb_tally_reset();
                let _ = entry_verify(m, &mut owned, &toks, &mut pool, false);
                let t = rot_cb_tally();
                let equal = t.launches_per_op == want;
                println!(
                    "TALLY n={n} m={mm} equal={} batch_n={} seq_q={} launches={:?} expected={want:?}",
                    equal as u8, t.last_batch_n, t.last_seq_q, t.launches_per_op,
                );
                all_equal &= equal && t.last_batch_n as usize == n && t.last_seq_q as usize == mm;
            }
        }
        assert!(all_equal, "the C-LAUNCH tally is not constant in (N, M) / != rot_cb_expected_tally");
    });
}

// ---------------------------------------------------------------------------------------------
// 5. rot_cb_ar_join_leave
// ---------------------------------------------------------------------------------------------

#[laiath_test_macros::laiath_test(wl="ALL", suite="none", tier="T3", status="active", needs_gpu="inference", model="qwen3.8", feature="M3-batching", exe="none", api="none", judgment="deterministic-assert")]
#[test]
fn rot_cb_ar_join_leave() {
    with_model(|m| {
        const LEN: usize = 4; // local AR steps per session
        let n = 4usize;
        let prompts: Vec<Vec<u32>> = (0..n).map(|k| prompt_ids(m, k)).collect();
        let chains: Vec<Vec<u32>> = prompts.iter().map(|p| ar_chain(m, p, LEN + 1)).collect();
        let mut owned = build_batch(m, &prompts);
        // Session s joins at tick s and leaves after LEN local steps: N = 1,2,3,4,3,2,1.
        let mut local = vec![0usize; n];
        let mut sessions_ok = vec![true; n];
        let mut seen_n: Vec<usize> = Vec::new();
        for t in 0..(n + LEN - 1) {
            let active: Vec<usize> = (0..n).filter(|&s| t >= s && local[s] < LEN).collect();
            seen_n.push(active.len());
            let feed: Vec<u32> = active.iter().map(|&s| chains[s][local[s]]).collect();
            let got: Vec<u32> = if active.len() == 1 {
                let s = active[0];
                let (sess, cache) = &mut owned[s];
                vec![decode_step_fast(&m.weights, feed[0], sess, &m.gpu, Some(cache), m.eos, false, false)
                    .expect("decode_step_fast (N=1)").next_token]
            } else {
                let (mut ss, mut cs) = pick(&mut owned, &active);
                let masks = vec![false; active.len()];
                batched_decode_n_sessions_lp_qwen(
                    &m.weights, &feed, &mut ss, &mut cs, &m.gpu, m.eos, &masks, &masks, 0,
                )
                .expect("batched_decode_n_sessions_lp_qwen")
                .next_tokens
            };
            for (i, &s) in active.iter().enumerate() {
                if got[i] != chains[s][local[s] + 1] {
                    sessions_ok[s] = false;
                    eprintln!("[rot-cb] join/leave tick {t} session {s} step {}: got {} want {}",
                        local[s], got[i], chains[s][local[s] + 1]);
                }
                local[s] += 1;
            }
        }
        let eq = sessions_ok.iter().all(|&b| b);
        println!("JOINLEAVE n={n} sessions_eq={} active_n_per_tick={seen_n:?}", eq as u8);
        assert!(eq, "a batched AR session diverged from its solo decode");
        assert!(seen_n.contains(&1) && seen_n.contains(&2) && seen_n.contains(&4), "N=1,2,4 not all exercised");
    });
}

// ---------------------------------------------------------------------------------------------
// 6. rot_cb_r2r_repeat
// ---------------------------------------------------------------------------------------------

#[laiath_test_macros::laiath_test(wl="ALL", suite="none", tier="T3", status="active", needs_gpu="inference", model="qwen3.8", feature="M3-batching,M5-spec-decode", exe="none", api="none", judgment="deterministic-assert")]
#[test]
fn rot_cb_r2r_repeat() {
    with_model(|m| {
        let (n, mm) = (4usize, 3usize);
        let prompts: Vec<Vec<u32>> = (0..n).map(|k| prompt_ids(m, k)).collect();
        let chains: Vec<Vec<u32>> = prompts.iter().map(|p| ar_chain(m, p, mm)).collect();
        let mut runs: Vec<(Vec<f32>, VerifyOut)> = Vec::new();
        for _ in 0..2 {
            let mut owned = build_batch(m, &prompts);
            let mut pool = GdnPertokPool::new(n);
            let res = entry_verify(m, &mut owned, &chains, &mut pool, true);
            runs.push((read_logits(m, &owned[0].1, n * mm), res));
        }
        let logits_eq = bits_eq(&runs[0].0, &runs[1].0);
        let toks_eq = runs[0].1.iter().zip(&runs[1].1).all(|(a, b)| a.0 == b.0);
        let hid_eq = runs[0].1.iter().zip(&runs[1].1).all(|(a, b)| match (&a.1, &b.1) {
            (Some(x), Some(y)) => x.iter().zip(y).all(|(p, q)| bits_eq(p, q)),
            _ => false,
        });
        let ok = logits_eq && toks_eq && hid_eq;
        println!("R2R n={n} m={mm} bitwise={} logits={} tokens={} hidden={}",
            ok as u8, logits_eq as u8, toks_eq as u8, hid_eq as u8);
        assert!(ok, "two identical N x M verifies differ");
    });
}

// ---------------------------------------------------------------------------------------------
// 7. rot_cb_draft_rows_equal_solo (RT-47, RT-56, RT-57)
// ---------------------------------------------------------------------------------------------

struct PagedRig {
    coord: Arc<Mutex<KVCacheCoordinator>>,
    fa_backing: Arc<SharedKvBacking>,
    mtp_backing: Arc<SharedKvBacking>,
}

fn build_paged_rig(weights: &ModelWeights, gpu: &GpuDevice, max_ctx: usize, max_concurrent: usize) -> PagedRig {
    let n_fa_layers = weights.layer_types.iter()
        .filter(|lt| matches!(lt, laiath_cache::LayerType::FullAttention)).count();
    let page_size = 64usize;
    let kv_stride = weights.n_kv_heads * weights.head_dim;
    let blocks_per_session = max_ctx.div_ceil(page_size);
    let total_blocks = max_concurrent * blocks_per_session * 3 + 8;
    let shared_fa = Arc::new(SharedBlockPool::new(0, n_fa_layers, total_blocks, page_size, kv_stride));
    let shared_mtp = Arc::new(SharedBlockPool::new(1, 1, total_blocks, page_size, kv_stride));
    let radix = Arc::new(RadixTree::new());
    let backend = KvCacheBackend::new(shared_fa, Some(shared_mtp), radix);
    let pool = BlockPool::with_blocks(total_blocks.max(64), max_ctx, 16);
    let coord = KVCacheCoordinator::new(pool, weights.layer_types.clone()).with_backend(backend);
    let coord_arc = Arc::new(Mutex::new(coord));
    let fa_backing = {
        let g = coord_arc.lock().expect("coord poisoned");
        let b = g.backend().expect("backend");
        let d = &b.shared_fa_pool;
        Arc::new(
            SharedKvBacking::alloc(gpu, d.num_layers(), d.total_blocks_per_layer(), d.page_size(), d.kv_stride())
                .expect("alloc fa_backing"),
        )
    };
    let mtp_backing = Arc::new(
        SharedKvBacking::alloc(gpu, 1, total_blocks, page_size, kv_stride).expect("alloc mtp_backing"),
    );
    PagedRig { coord: coord_arc, fa_backing, mtp_backing }
}

/// One drafting session: trunk prefill + MTP prefill done; `last_hidden`/`first` seed the draft.
struct DraftSess {
    cache: GpuSessionCache,
    scratch: MtpScratchBuffersSoa,
    first: u32,
    last_hidden: Vec<f32>,
    start_pos: usize,
}

fn draft_sess(
    m: &Model, mtp: &MtpHeadWeightsSoa, rig: &PagedRig, prompt: &[u32], k: usize,
) -> DraftSess {
    let w = &m.weights;
    let max_ctx = max_ctx_of(prompt);
    let session = Session::new(&w.layer_types, w.n_kv_heads, w.head_dim, max_ctx, w.config.gdn_geometry());
    let mut session = session;
    let mut gc = {
        let g = rig.coord.lock().expect("coord poisoned");
        let backend = g.backend().expect("backend");
        GpuSessionCache::from_session_with_paged(
            &session, w, &m.gpu, backend, None, Some(rig.fa_backing.clone()), None, None,
            Some(rig.mtp_backing.clone()), rig.coord.clone(),
        )
        .expect("from_session_with_paged")
    };
    gc.allocate_paged_blocks(&rig.coord, prompt.len()).expect("allocate prompt blocks");
    let r = prefill_with_cache_qwen(w, prompt, &mut session, &m.gpu, Some(&mut gc), Vec::new(), &mut Vec::new())
        .expect("prefill (paged)");
    let first = argmax(&r.logits);
    let all_hidden = r.all_hidden_states.expect("prefill must return all_hidden_states for the MTP prefill");
    let h = w.hidden_size;
    let last_hidden = all_hidden[(prompt.len() - 1) * h..prompt.len() * h].to_vec();
    let mut scratch = MtpScratchBuffersSoa::alloc(&m.gpu, w, max_ctx, rig.mtp_backing.clone())
        .expect("mtp scratch alloc");
    let mtp_paged = gc.mtp_block_table_dev.as_ref().map(|bt| MtpPagedSideChannel {
        block_table_dev: bt.as_ptr(),
        page_size: gc.page_size as i32,
        n_blocks_per_session: max_ctx.div_ceil(gc.page_size) as i32,
    }).expect("mtp_block_table_dev present");
    mtp_prefill_soa(mtp, w, &all_hidden, prompt, &mut scratch, &m.gpu, Some(mtp_paged), None)
        .expect("mtp_prefill_soa");
    gc.ensure_paged_block_capacity(&rig.coord, prompt.len() + k).expect("ensure draft blocks");
    DraftSess { cache: gc, scratch, first, last_hidden, start_pos: prompt.len() }
}

/// Solo draft (`mtp_draft_step_soa` / `mtp_draft_step_chained`, the `mtp_draft_step_inner_opt` path):
/// returns (tokens, MTP KV delta).
fn solo_draft(m: &Model, mtp: &MtpHeadWeightsSoa, prompt: &[u32], k: usize) -> (Vec<u32>, usize) {
    let rig = build_paged_rig(&m.weights, &m.gpu, max_ctx_of(prompt), 2);
    let mut d = draft_sess(m, mtp, &rig, prompt, k);
    let max_ctx = max_ctx_of(prompt);
    let paged = MtpPagedSideChannel {
        block_table_dev: d.cache.mtp_block_table_dev.as_ref().expect("mtp bt").as_ptr(),
        page_size: d.cache.page_size as i32,
        n_blocks_per_session: max_ctx.div_ceil(d.cache.page_size) as i32,
    };
    let ckpt = d.scratch.kv.kv_pos();
    let mut tokens = Vec::with_capacity(k);
    for step in 0..k {
        if step == 0 {
            let r = mtp_draft_step_soa(
                mtp, &m.weights, Some(d.last_hidden.as_slice()), d.first, d.start_pos,
                &mut d.scratch, &m.gpu, false, Some(paged),
            ).expect("mtp_draft_step_soa (solo)");
            tokens.push(r.token_id);
        } else {
            let prev = unsafe { d.scratch.argmax_out.as_ptr().add(step - 1) as *const i32 };
            mtp_draft_step_chained(
                mtp, &m.weights, None, prev, d.start_pos + step, &mut d.scratch, &m.gpu, false, step, Some(paged),
            ).expect("mtp_draft_step_chained (solo)");
            tokens.push(u32::MAX);
        }
    }
    if k > 1 {
        let mut host = vec![0i32; 8];
        d.scratch.argmax_out.copy_to_host(&mut host).expect("argmax D2H");
        for step in 1..k {
            tokens[step] = host[step] as u32;
        }
    }
    (tokens, d.scratch.kv.kv_pos() - ckpt)
}

/// One `batched_mtp_draft_step_n_sessions` call over `prompts` at `k0`; every session's list is
/// then truncated to `keep[s]` (C-CAP) with its MTP KV rolled back to `checkpoint + keep[s]`.
/// Returns (draft tokens per session, MTP KV delta per session after the rollback).
fn batched_draft(
    m: &Model, mtp: &MtpHeadWeightsSoa, prompts: &[Vec<u32>], k0: usize, keep: &[usize],
) -> (Vec<Vec<u32>>, Vec<usize>) {
    let n = prompts.len();
    let max_ctx = prompts.iter().map(|p| max_ctx_of(p)).max().unwrap();
    let rig = build_paged_rig(&m.weights, &m.gpu, max_ctx, n + 1);
    let mut ds: Vec<DraftSess> = prompts.iter().map(|p| draft_sess(m, mtp, &rig, p, k0)).collect();
    let block_tables: Vec<*const i32> =
        ds.iter().map(|d| d.cache.mtp_block_table_dev.as_ref().expect("mtp bt").as_ptr()).collect();
    let n_blocks: Vec<i32> = ds.iter().map(|d| max_ctx.div_ceil(d.cache.page_size) as i32).collect();
    let paged = MtpPagedSideChannelBatched {
        block_tables_dev: &block_tables,
        page_size: ds[0].cache.page_size as i32,
        n_blocks_per_session: &n_blocks,
    };
    let mut draft_tokens: Vec<Vec<u32>> = (0..n).map(|_| Vec::with_capacity(k0)).collect();
    let mut ckpts: Vec<usize> = vec![0; n];
    {
        let mut inputs: Vec<SessionMtpInputs<'_>> = Vec::with_capacity(n);
        let mut scratch_refs: Vec<&mut MtpScratchBuffersSoa> = Vec::with_capacity(n);
        for ((d, dt), ck) in ds.iter_mut().zip(draft_tokens.iter_mut()).zip(ckpts.iter_mut()) {
            inputs.push(SessionMtpInputs {
                last_confirmed: d.first,
                last_hidden: d.last_hidden.as_slice(),
                draft_start_pos: d.start_pos,
                draft_tokens: dt,
                mtp_kv_checkpoint: ck,
            });
            scratch_refs.push(&mut d.scratch);
        }
        let mut batched_scratch = MtpBatchedScratch::alloc(&m.gpu, &m.weights, n).expect("MtpBatchedScratch alloc");
        batched_mtp_draft_step_n_sessions(
            mtp, &m.weights, &mut inputs, &mut scratch_refs, &mut batched_scratch, paged, k0, &m.gpu, m.eos,
            0, std::ptr::null_mut(), std::ptr::null_mut(), std::ptr::null_mut(),
        )
        .expect("batched_mtp_draft_step_n_sessions");
    }
    let mut kv_delta = Vec::with_capacity(n);
    for s in 0..n {
        draft_tokens[s].truncate(keep[s]);
        if keep[s] < k0 {
            ds[s].scratch.kv.set_kv_pos(ckpts[s] + keep[s]);
        }
        kv_delta.push(ds[s].scratch.kv.kv_pos() - ckpts[s]);
    }
    (draft_tokens, kv_delta)
}

fn load_mtp_head(m: &Model) -> MtpHeadWeightsSoa {
    let gguf = GgufFile::open(&m.gguf_path).expect("open gguf (mtp head)");
    let blk = m.weights.config.mtp_block_idx.expect("GGUF has no embedded MTP block");
    MtpHeadWeightsSoa::load_embedded(&gguf, &m.gguf_path, blk, &m.gpu).expect("embedded MTP head load")
}

#[laiath_test_macros::laiath_test(wl="ALL", suite="none", tier="T3", status="active", needs_gpu="inference", model="qwen3.8", feature="M3-batching,M5-spec-decode", exe="none", api="none", judgment="deterministic-assert")]
#[test]
fn rot_cb_draft_rows_equal_solo() {
    with_model(|m| {
        let mtp = load_mtp_head(m);
        // (a) N=4 distinct prompts, k=2: batched vs four solo drafts from the same state.
        let n = 4usize;
        let k = 2usize;
        let prompts: Vec<Vec<u32>> = (0..n).map(|i| prompt_ids(m, i)).collect();
        let (bat, kv) = batched_draft(m, &mtp, &prompts, k, &vec![k; n]);
        let mut bad_a = 0usize;
        for s in 0..n {
            let (solo, solo_kv) = solo_draft(m, &mtp, &prompts[s], k);
            if bat[s] != solo || kv[s] != solo_kv {
                bad_a += 1;
                eprintln!("[rot-cb] draft a: session {s} batched {:?} (kv +{}) solo {solo:?} (kv +{solo_kv})", bat[s], kv[s]);
            }
        }
        println!("DRAFTEQ n={n} k={k} mismatches={bad_a}");

        // (b) N=2 at k0=3, session 1's list truncated to 1 (C-CAP).
        let prompts_b: Vec<Vec<u32>> = (0..2).map(|i| prompt_ids(m, 10 + i)).collect();
        let (bat_b, kv_b) = batched_draft(m, &mtp, &prompts_b, 3, &[3, 1]);
        let (solo0, solo0_kv) = solo_draft(m, &mtp, &prompts_b[0], 3);
        let (solo1_k3, _) = solo_draft(m, &mtp, &prompts_b[1], 3);
        let (solo1_k1, solo1_kv) = solo_draft(m, &mtp, &prompts_b[1], 1);
        let mut bad_b = 0usize;
        if bat_b[0] != solo0 || kv_b[0] != solo0_kv { bad_b += 1; }
        if bat_b[1].len() != 1 || bat_b[1][..] != solo1_k3[..1] || bat_b[1] != solo1_k1 || kv_b[1] != solo1_kv {
            bad_b += 1;
        }
        if bad_b != 0 {
            eprintln!(
                "[rot-cb] draft b: batched {bat_b:?} (kv {kv_b:?}) solo0 {solo0:?} (kv +{solo0_kv}) \
                 solo1_k3 {solo1_k3:?} solo1_k1 {solo1_k1:?} (kv +{solo1_kv})"
            );
        }
        println!("DRAFTEQ n=2 k=3 trunc=1 mismatches={bad_b}");
        assert_eq!(bad_a, 0, "batched draft rows != solo draft (n=4 k=2)");
        assert_eq!(bad_b, 0, "batched draft with a truncated list != solo (n=2 k=3 trunc=1)");
    });
}

/// D11 (RT-141, RT-144; V18 / V13): the dense rotated head takes the ONE batched pass. N=4, k=2:
/// the shared predicate says fused, the per-session loop counter does not move, and the draft
/// tokens equal four solo drafts (DRAFTEQ solo parity: same SOA kernels, bf16 conversion).
#[laiath_test_macros::laiath_test(wl="ALL", suite="none", tier="T3", status="active", needs_gpu="inference", model="qwen3.8", feature="M3-batching,M5-spec-decode", exe="none", api="none", judgment="deterministic-assert")]
#[test]
fn rot_cb_dense_draft_fused() {
    use laiath_core::model::mtp::{mtp_batched_draft_fused, MTP_DRAFT_PER_SESSION_CALLS};
    use std::sync::atomic::Ordering;
    with_model(|m| {
        let mtp = load_mtp_head(m);
        let n = 4usize;
        let k = 2usize;
        let prompts: Vec<Vec<u32>> = (0..n).map(|i| prompt_ids(m, i)).collect();

        // The predicate, evaluated on the same kind of scratch the batched call receives.
        let rig = build_paged_rig(&m.weights, &m.gpu, max_ctx_of(&prompts[0]), 2);
        let mut probe: Vec<MtpScratchBuffersSoa> = (0..n)
            .map(|_| MtpScratchBuffersSoa::alloc(&m.gpu, &m.weights, max_ctx_of(&prompts[0]), rig.mtp_backing.clone())
                .expect("mtp scratch alloc"))
            .collect();
        let refs: Vec<&mut MtpScratchBuffersSoa> = probe.iter_mut().collect();
        let fused = mtp_batched_draft_fused(&mtp, &refs);
        drop(refs);
        drop(probe);

        let before = MTP_DRAFT_PER_SESSION_CALLS.load(Ordering::Relaxed);
        let (bat, _kv) = batched_draft(m, &mtp, &prompts, k, &vec![k; n]);
        let per_session = MTP_DRAFT_PER_SESSION_CALLS.load(Ordering::Relaxed) - before;

        let mut mismatches = 0usize;
        for s in 0..n {
            let (solo, _) = solo_draft(m, &mtp, &prompts[s], k);
            if bat[s] != solo {
                mismatches += 1;
                eprintln!("[rot-cb] dense fused: session {s} batched {:?} solo {solo:?}", bat[s]);
            }
        }
        println!(
            "DENSEFUSED n={n} k={k} fused={} per_session_calls={per_session} mismatches={mismatches}",
            fused as u8,
        );
        assert!(fused, "mtp_batched_draft_fused is false on the rotated dense head");
        assert_eq!(per_session, 0, "per-session draft loop ran under a fused batched step");
        assert_eq!(mismatches, 0, "fused batched dense draft tokens != solo (n=4 k=2)");
    });
}

// ---------------------------------------------------------------------------------------------
// 8. rot_cb_serving_entry_tally (RT-61, RT-62, RT-66..RT-68)
// ---------------------------------------------------------------------------------------------

/// One verify leg through the serving entry: fresh rig, one call, tally + tokens + hidden vs N=1 oracle.
fn verify_leg(m: &Model, label: &str, ms: &[usize]) {
    let n = ms.len();
    let prompts: Vec<Vec<u32>> = (0..n).map(|k| prompt_ids(m, k)).collect();
    let chains: Vec<Vec<u32>> = prompts.iter().map(|p| ar_chain(m, p, 3)).collect();
    let toks: Vec<Vec<u32>> = (0..n).map(|s| chains[s][..ms[s]].to_vec()).collect();
    let mut owned = build_batch(m, &prompts);
    let want = expected_tally(m, &owned[0].1);
    let mut pool = GdnPertokPool::new(n);
    rot_cb_tally_reset();
    let res = entry_verify(m, &mut owned, &toks, &mut pool, true);
    let t = rot_cb_tally();
    let max_m = *ms.iter().max().unwrap();
    let equal = t.launches_per_op == want;
    let shape_ok = t.last_batch_n as usize == n && t.last_seq_q as usize == max_m;
    drop(owned);
    // Oracle: a separate solo session per prompt (peak residency N + 1), never an advanced session.
    let (mut tokens_eq, mut hidden_eq) = (true, true);
    for s in 0..n {
        let o = oracle_verify(m, &prompts[s], &toks[s], true);
        if res[s].0 != o.next {
            tokens_eq = false;
        }
        match (&res[s].1, &o.hidden) {
            (Some(b), Some(w)) if b.len() == ms[s] && w.len() == ms[s] => {
                if !b.iter().zip(w).all(|(x, y)| bits_eq(x, y)) {
                    hidden_eq = false;
                }
            }
            _ => hidden_eq = false,
        }
    }
    // Uniform legs print one value (`m=3`), ragged legs the per-session list (`m=1,3,2,3`): WP-S1q4.md:56-59.
    let mlist = if ms.iter().all(|&x| x == ms[0]) {
        ms[0].to_string()
    } else {
        ms.iter().map(|x| x.to_string()).collect::<Vec<_>>().join(",")
    };
    println!(
        "TALLY entry={label} n={n} m={mlist} equal={} batch_n={} tokens_eq={} hidden_eq={}",
        equal as u8, t.last_batch_n, tokens_eq as u8, hidden_eq as u8,
    );
    assert!(equal, "{label}: launches {:?} != expected {want:?}", t.launches_per_op);
    assert!(shape_ok, "{label}: tally batch_n={} seq_q={} (want {n}, {max_m})", t.last_batch_n, t.last_seq_q);
    assert!(tokens_eq, "{label}: next_tokens != N=1 oracle");
    assert!(hidden_eq, "{label}: hidden rows != N=1 oracle (bitwise)");
}

#[laiath_test_macros::laiath_test(wl="ALL", suite="none", tier="T3", status="active", needs_gpu="inference", model="qwen3.8", feature="M3-batching,M5-spec-decode", exe="none", api="none", judgment="deterministic-assert")]
#[test]
fn rot_cb_serving_entry_tally() {
    with_model(|m| {
        // (a) verify N=4 M=3, (b) ragged 1,3,2,3, (d) N=6 M=3 (18 rows > LM_HEAD_MAX_M 15).
        verify_leg(m, "verify", &[3, 3, 3, 3]);
        verify_leg(m, "verify_ragged", &[1, 3, 2, 3]);

        // (c) AR entry at N=4 (one token per session).
        let n = 4usize;
        let prompts: Vec<Vec<u32>> = (0..n).map(|k| prompt_ids(m, k)).collect();
        let mut owned = Vec::new();
        let mut firsts = Vec::new();
        for p in &prompts {
            let (s, c, f) = prefill(m, p);
            owned.push((s, c));
            firsts.push(f);
        }
        let want = expected_tally(m, &owned[0].1);
        let idx: Vec<usize> = (0..n).collect();
        let masks = vec![false; n];
        rot_cb_tally_reset();
        let r = {
            let (mut ss, mut cs) = pick(&mut owned, &idx);
            batched_decode_n_sessions_lp_qwen(&m.weights, &firsts, &mut ss, &mut cs, &m.gpu, m.eos, &masks, &masks, 0)
                .expect("batched_decode_n_sessions_lp_qwen")
        };
        let t = rot_cb_tally();
        drop(owned);
        let mut tokens_eq = true;
        for s in 0..n {
            let (mut sess, mut cache, f) = prefill(m, &prompts[s]);
            let o = decode_step_fast(&m.weights, f, &mut sess, &m.gpu, Some(&mut cache), m.eos, false, false)
                .expect("decode_step_fast (oracle)");
            if o.next_token != r.next_tokens[s] {
                tokens_eq = false;
            }
        }
        let equal = t.launches_per_op == want;
        println!(
            "TALLY entry=ar n=4 m=1 equal={} batch_n={} tokens_eq={}", equal as u8, t.last_batch_n, tokens_eq as u8,
        );
        assert!(equal, "ar: launches {:?} != expected {want:?}", t.launches_per_op);
        assert_eq!((t.last_batch_n as usize, t.last_seq_q), (n, 1), "ar: tally batch_n / seq_q");
        assert!(tokens_eq, "ar: next_tokens != decode_step_fast oracle");

        verify_leg(m, "verify", &[3, 3, 3, 3, 3, 3]);
    });
}
