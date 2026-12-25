// Copyright (C) 2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0

//! P02 / P03 support: GPU equivalence of the qwen4moe N-row batched host (`qwen4moe_batched`, cb_ar phase 1)
//! against the single-session `decode_step_qwen4moe` (AR vs AR; no MTP code is read here).
//!
//! Shape (plan.md 7.5 C-UNIT-SHAPE, C-LP, C-TALLY): N DISTINCT prompts of distinct lengths (about 40 / 600 / 2000 /
//! 3000 tokens), one shared paged KV backing (the engine pool shape), per session a golden chain from the solo
//! decode with top1-top2 margins; a session's window is the first run of steps whose margin is >= 2.0 (constants
//! of `cb_batch_n_m_verify_paged_equiv_test.rs`). Each batched step feeds every session its OWN golden token
//! (teacher forcing) and asserts batched == golden per (session, step); the same sessions in a rotated row order
//! give the same per-session outputs.
//!
//! Run:
//!   LAIATH_TEST_GGUF=<qwen4moe gguf> cargo test -p laiath-core --features sycl --release \
//!     --test q4m_cb_batch_n_equiv_test -- --ignored --nocapture --test-threads=1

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
    batched_decode_n_sessions_qwen4moe, forward_rows_qwen4moe, q4m_cb_expected_tally, q4m_cb_tally_reset,
    q4m_cb_tally_snapshot, RowsHead,
};
use laiath_core::model::forward::qwen4moe_prefill::prefill_qwen4moe;
use laiath_core::model::generate::argmax;
use laiath_core::model::gguf::GgufFile;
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
/// Logprobs top-k used by the golden chain and the batched logprobs rows.
const LP_K: u8 = 3;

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

struct Model {
    gpu: GpuDevice,
    weights: ModelWeights,
    tokenizer: Tokenizer,
}

fn load_model() -> Model {
    let path = gguf_path();
    eprintln!("[q4m-cb-equiv] gguf = {path}");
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
    /// lp[j] = the top-k (id, logprob) of the step that produced tokens[j] (empty for j = 0).
    lp: Vec<Vec<(u32, f32)>>,
}

fn golden_chain(m: &Model, prompt: Vec<u32>, max_ctx: usize, eos: u32) -> Golden {
    let rig = build_rig(&m.weights, &m.gpu, max_ctx, 1);
    let (mut s, mut gc, g0, m0) = prefill_paged(m, &rig, &prompt, max_ctx);
    let (mut tokens, mut margin, mut lp) = (vec![g0], vec![m0], vec![Vec::new()]);
    while tokens.len() <= MAX_GOLDEN_STEPS && *tokens.last().unwrap() != eos {
        let tok = *tokens.last().unwrap();
        gc.ensure_paged_block_capacity(&rig.coord, s.pos).expect("ensure blocks (golden)");
        let r = decode_step_fast_logprobs(&m.weights, tok, &mut s, &m.gpu, Some(&mut gc), eos, false, LP_K)
            .expect("decode_step_fast_logprobs (golden)");
        let l = r.logprobs.expect("golden logprobs");
        assert_eq!(l.top[0].0, r.next_token, "golden top-1 != next token");
        margin.push(l.top[0].1 - l.top[1].1);
        lp.push(l.top.clone());
        tokens.push(r.next_token);
    }
    Golden { prompt, tokens, margin, lp }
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

/// One planned session: prompt index, golden window start / length, join step, end step (exclusive).
#[derive(Clone, Copy)]
struct Spec {
    pid: usize,
    w: usize,
    len: usize,
    join: usize,
    end: usize,
}

struct StepOut {
    next: u32,
    lp: Option<Vec<(u32, f32)>>,
    chosen_lp: Option<f32>,
}

/// Runs the planned lockstep; per global step the active specs (in `specs` order = row order) go through ONE
/// batched call. Returns `out[pid][i]` = the batched output of prompt `pid` at its window step `i`; asserts every
/// output equals the golden token. `lp_pid[pid]` asks for logprobs on that prompt's row.
#[allow(clippy::too_many_arguments)]
fn run_plan(
    m: &Model, goldens: &[Golden], specs: &[Spec], lp_pid: &[bool], max_ctx: usize, eos: u32, direct_n1: bool,
) -> Vec<Vec<StepOut>> {
    let rig = build_rig(&m.weights, &m.gpu, max_ctx, specs.len() + 1);
    let mut live: Vec<Option<(Session, GpuSessionCache)>> = specs.iter().map(|_| None).collect();
    let mut outs: Vec<Vec<StepOut>> = goldens.iter().map(|_| Vec::new()).collect();
    let total = specs.iter().map(|s| s.end).max().unwrap();
    for g in 0..total {
        // Joins: a freshly prefilled session, advanced solo to its window start.
        for (i, sp) in specs.iter().enumerate() {
            if sp.join == g {
                let gold = &goldens[sp.pid];
                let (mut s, mut gc, first, _) = prefill_paged(m, &rig, &gold.prompt, max_ctx);
                assert_eq!(first, gold.tokens[0], "prompt {} first token differs from the golden prefill", sp.pid);
                for j in 0..sp.w {
                    gc.ensure_paged_block_capacity(&rig.coord, s.pos).expect("ensure blocks (advance)");
                    let r = decode_step_fast_logprobs(&m.weights, gold.tokens[j], &mut s, &m.gpu, Some(&mut gc), eos, false, 1)
                        .expect("decode_step_fast_logprobs (advance)");
                    assert_eq!(r.next_token, gold.tokens[j + 1], "advance step {j} of prompt {} left the golden chain", sp.pid);
                }
                eprintln!("[q4m-cb-equiv] step {g}: session {i} (prompt {}, {} tokens) joins at pos {}", sp.pid, gold.prompt.len(), s.pos);
                live[i] = Some((s, gc));
            }
        }
        let active: Vec<usize> = (0..specs.len()).filter(|&i| specs[i].join <= g && g < specs[i].end).collect();
        if active.is_empty() {
            continue;
        }
        let tokens: Vec<u32> = active.iter().map(|&i| goldens[specs[i].pid].tokens[specs[i].w + (g - specs[i].join)]).collect();
        let want_lp: Vec<bool> = active.iter().map(|&i| lp_pid[specs[i].pid]).collect();
        let mask: Vec<bool> = active.iter().map(|_| false).collect();
        // Block tables first (the caller's duty, as state.rs does per step).
        for &i in &active {
            let (s, gc) = live[i].as_mut().unwrap();
            gc.ensure_paged_block_capacity(&rig.coord, s.pos).expect("ensure blocks (decode)");
        }
        // Disjoint &mut of the active entries.
        let mut sess_refs: Vec<&mut Session> = Vec::new();
        let mut cache_refs: Vec<&mut GpuSessionCache> = Vec::new();
        for (idx, slot) in live.iter_mut().enumerate() {
            if active.contains(&idx) {
                let (s, c) = slot.as_mut().unwrap();
                sess_refs.push(s);
                cache_refs.push(c);
            }
        }
        let (next, lps): (Vec<u32>, Vec<Option<(f32, Vec<(u32, f32)>)>>) = if direct_n1 && active.len() == 1 {
            // N = 1: call the row body directly (no wrapper).
            let ids = [[tokens[0]]];
            let id_refs: Vec<&[u32]> = ids.iter().map(|a| a.as_slice()).collect();
            let head = RowsHead { eos_id: eos, mask_eos: &mask, want_logprobs: &want_lp, top_k: LP_K };
            let r = forward_rows_qwen4moe(
                &m.weights, &id_refs, &mut sess_refs, &mut cache_refs, &m.gpu, &head, "ar", &std::cell::Cell::new(false),
            )
            .expect("forward_rows_qwen4moe (N=1)");
            sess_refs[0].pos += 1;
            (r.next_tokens, r.logprobs.into_iter().map(|l| l.map(|l| (l.chosen_logprob, l.top))).collect())
        } else {
            let r = batched_decode_n_sessions_qwen4moe(
                &m.weights, &tokens, &mut sess_refs, &mut cache_refs, &m.gpu, eos, &mask, &want_lp, LP_K,
            )
            .expect("batched_decode_n_sessions_qwen4moe");
            (r.next_tokens, r.logprobs.into_iter().map(|l| l.map(|l| (l.chosen_logprob, l.top))).collect())
        };
        for (k, &i) in active.iter().enumerate() {
            let sp = specs[i];
            let step = g - sp.join;
            let gold = &goldens[sp.pid];
            let expect = gold.tokens[sp.w + step + 1];
            assert_eq!(
                next[k], expect,
                "batched != golden: step {g} (session {i}, prompt {} len {}, window step {step}, margin {:.2}, n={}): batched {} golden {expect}",
                sp.pid, gold.prompt.len(), gold.margin[sp.w + step + 1], active.len(), next[k]
            );
            let (chosen_lp, lp) = match &lps[k] {
                Some((c, t)) => (Some(*c), Some(t.clone())),
                None => (None, None),
            };
            outs[sp.pid].push(StepOut { next: next[k], lp, chosen_lp });
        }
    }
    outs
}

/// `LAIATH_Q4M_CB_PROMPT_MAX`: a prompt-length cap (default-prefill twin, case P02D). Unset keeps `PROMPT_LENS`.
/// 63 stays below the `m >= 64` bf16 gate and the `m > 64` dense gate of the oneDNN prefill.
fn prompt_cap() -> Option<usize> {
    let c: usize = std::env::var("LAIATH_Q4M_CB_PROMPT_MAX").ok()?.trim().parse().expect("LAIATH_Q4M_CB_PROMPT_MAX is a number");
    assert!((16..=63).contains(&c), "LAIATH_Q4M_CB_PROMPT_MAX={c} must be in 16..=63");
    Some(c)
}

/// The `make_prompt` shape (same chat template, instruction header, ONE log entry for `k`), shortened word by word
/// inside the log entry until the templated length is `<= cap`.
fn make_short_prompt(tok: &Tokenizer, k: usize, cap: usize) -> Vec<u32> {
    const THINGS: [&str; 8] = ["barge", "truck", "mule", "train", "drone", "ferry", "cart", "sled"];
    const PLACES: [&str; 6] = ["Aldburg", "Brissa", "Corvane", "Dunmore", "Estrel", "Fallowick"];
    let entry = format!(
        "Entry 0: the {} number {} travelled from {} to {} carrying {} crates.",
        THINGS[(k * 3) % 8], k * 101 + 7, PLACES[k % 6], PLACES[(k * 2 + 1) % 6], k + 2,
    );
    let words: Vec<&str> = entry.split(' ').collect();
    for n in (1..=words.len()).rev() {
        let t = format!(
            "Read the log below and answer with one short sentence about its first entry.\n{}\n",
            words[..n].join(" ")
        );
        let ids = tok.apply_chat_template(&[ChatMessage::user(&t)], true, Some(false));
        if ids.len() <= cap {
            return ids;
        }
    }
    panic!("prompt {k}: even one log-entry word exceeds the prompt cap {cap}");
}

fn setup(m: &Model, n_prompts: usize) -> (Vec<Golden>, usize, u32) {
    let eos = m.tokenizer.eos_token_id;
    let cap = prompt_cap();
    let prompts: Vec<Vec<u32>> = (0..n_prompts)
        .map(|k| match cap {
            Some(c) => make_short_prompt(&m.tokenizer, k, c),
            None => make_prompt(&m.tokenizer, k, PROMPT_LENS[k]),
        })
        .collect();
    if let Some(c) = cap {
        assert!(prompts.iter().all(|p| p.len() <= c), "every prompt length must be <= the cap {c}");
    }
    let max_ctx = prompts.iter().map(|p| p.len()).max().unwrap() + MAX_GOLDEN_STEPS + 64;
    eprintln!(
        "[q4m-cb-equiv] prompt lens {:?} max_ctx={max_ctx} near_tie_margin={NEAR_TIE_LOGIT_MARGIN}",
        prompts.iter().map(|p| p.len()).collect::<Vec<_>>()
    );
    assert!(prompts.windows(2).all(|w| w[0] != w[1]), "prompts must be distinct");
    let goldens: Vec<Golden> = prompts.into_iter().map(|p| golden_chain(m, p, max_ctx, eos)).collect();
    (goldens, max_ctx, eos)
}

#[laiath_test_macros::laiath_test(
    wl="ALL", suite="none", tier="T3", status="ignored", needs_gpu="inference",
    model="qwen4-35b-a3b", feature="qwen4moe-batched-decode", exe="none", api="none",
    judgment="deterministic-assert",
)]
#[test]
#[ignore] // requires a qwen4moe GGUF (LAIATH_TEST_GGUF) + a real GPU
fn test_q4m_batch_n_equiv_n1234() {
    let _g = GPU_LOCK.lock().unwrap_or_else(|e| e.into_inner());
    init_env();
    let m = load_model();
    let (goldens, max_ctx, eos) = setup(&m, 4);
    for n in 1..=4usize {
        let specs: Vec<Spec> = (0..n)
            .map(|p| {
                let w = find_window(&goldens[p], 4, &format!("prompt {p}"));
                Spec { pid: p, w, len: 4, join: 0, end: 4 }
            })
            .collect();
        let lp = [false; 4];
        let base = run_plan(&m, &goldens, &specs, &lp, max_ctx, eos, n == 1);
        // The same sessions in a rotated row order: per-session outputs must not move.
        let mut rot = specs.clone();
        rot.rotate_left(1.min(n - 1));
        let rotated = run_plan(&m, &goldens, &rot, &lp, max_ctx, eos, n == 1);
        for p in 0..n {
            let a: Vec<u32> = base[p].iter().map(|o| o.next).collect();
            let b: Vec<u32> = rotated[p].iter().map(|o| o.next).collect();
            assert_eq!(a, b, "N={n}: prompt {p} output changed under a rotated row order");
            assert_eq!(a.len(), specs[p].len, "N={n}: prompt {p} compared {} steps", a.len());
        }
        eprintln!("[q4m-cb-equiv] N={n} PASS: batched == golden for every (session, step), rotated order identical");
    }
}

#[laiath_test_macros::laiath_test(
    wl="ALL", suite="none", tier="T3", status="ignored", needs_gpu="inference",
    model="qwen4-35b-a3b", feature="qwen4moe-batched-decode", exe="none", api="none",
    judgment="deterministic-assert",
)]
#[test]
#[ignore] // requires a qwen4moe GGUF (LAIATH_TEST_GGUF) + a real GPU
fn test_q4m_batch_n_ragged_join_leave() {
    let _g = GPU_LOCK.lock().unwrap_or_else(|e| e.into_inner());
    init_env();
    let m = load_model();
    let (goldens, max_ctx, eos) = setup(&m, 4);
    // Steps 0..2: {0, 1, 2}; session 1 leaves after step 2; session 3 (freshly prefilled) joins at step 3:
    // steps 3..5: {0, 2, 3}; step 6: {3} alone (N = 1 through the wrapper).
    let win = |p: usize, len: usize| find_window(&goldens[p], len, &format!("prompt {p}"));
    let specs = [
        Spec { pid: 0, w: win(0, 6), len: 6, join: 0, end: 6 },
        Spec { pid: 1, w: win(1, 3), len: 3, join: 0, end: 3 },
        Spec { pid: 2, w: win(2, 6), len: 6, join: 0, end: 6 },
        Spec { pid: 3, w: win(3, 4), len: 4, join: 3, end: 7 },
    ];
    let out = run_plan(&m, &goldens, &specs, &[false; 4], max_ctx, eos, false);
    for sp in &specs {
        assert_eq!(out[sp.pid].len(), sp.len, "prompt {} compared {} of {} steps", sp.pid, out[sp.pid].len(), sp.len);
    }
    eprintln!("[q4m-cb-equiv] ragged join/leave PASS (leave after step 2, join at step 3, N 3 -> 3 -> 1)");
}

#[laiath_test_macros::laiath_test(
    wl="ALL", suite="none", tier="T3", status="ignored", needs_gpu="inference",
    model="qwen4-35b-a3b", feature="qwen4moe-batched-decode", exe="none", api="none",
    judgment="deterministic-assert",
)]
#[test]
#[ignore] // requires a qwen4moe GGUF (LAIATH_TEST_GGUF) + a real GPU
fn test_q4m_batch_n_logprobs_rows() {
    let _g = GPU_LOCK.lock().unwrap_or_else(|e| e.into_inner());
    init_env();
    let m = load_model();
    let (goldens, max_ctx, eos) = setup(&m, 4);
    let specs: Vec<Spec> = (0..4)
        .map(|p| Spec { pid: p, w: find_window(&goldens[p], 4, &format!("prompt {p}")), len: 4, join: 0, end: 4 })
        .collect();
    // Rows 1 and 3 ask for logprobs; rows 0 and 2 stay on the argmax path in the same batch.
    let lp_rows = [false, true, false, true];
    let out = run_plan(&m, &goldens, &specs, &lp_rows, max_ctx, eos, false);
    let mut max_dev = 0.0f32;
    for sp in &specs {
        for (step, o) in out[sp.pid].iter().enumerate() {
            if !lp_rows[sp.pid] {
                assert!(o.lp.is_none() && o.chosen_lp.is_none(), "prompt {} did not ask for logprobs but got some", sp.pid);
                continue;
            }
            let j = sp.w + step + 1;
            let (gtop, gchosen) = (&goldens[sp.pid].lp[j], goldens[sp.pid].lp[j][0].1);
            let top = o.lp.as_ref().expect("logprobs row has top-k");
            assert_eq!(top[0].0, goldens[sp.pid].tokens[j], "prompt {} step {step}: top-1 id != golden token", sp.pid);
            assert_eq!(o.next, top[0].0, "prompt {} step {step}: chosen token != top-1", sp.pid);
            // Second id: compared when it is separated from the third by the margin (a 2nd/3rd near-tie may flip).
            if gtop[1].1 - gtop[2].1 >= NEAR_TIE_LOGIT_MARGIN {
                assert_eq!(top[1].0, gtop[1].0, "prompt {} step {step}: top-2 id differs from the solo decode", sp.pid);
            } else {
                eprintln!("[lp-skip] prompt {} step {step}: top-2/top-3 gap {:.2} < {NEAR_TIE_LOGIT_MARGIN}", sp.pid, gtop[1].1 - gtop[2].1);
            }
            let chosen = o.chosen_lp.expect("chosen logprob");
            let devs = [(chosen - gchosen).abs(), (top[0].1 - gtop[0].1).abs(), (top[1].1 - gtop[1].1).abs()];
            let dev = devs.iter().cloned().fold(0.0f32, f32::max);
            assert!(dev <= 2.0, "prompt {} step {step}: logprob deviation {dev:.3} > 2.0 (batched {chosen:.3}/{:.3} golden {gchosen:.3}/{:.3})",
                    sp.pid, top[1].1, gtop[1].1);
            max_dev = max_dev.max(dev);
        }
    }
    eprintln!("[lp-dev] max={max_dev:.4}");
}

#[laiath_test_macros::laiath_test(
    wl="ALL", suite="none", tier="T3", status="ignored", needs_gpu="inference",
    model="qwen4-35b-a3b", feature="qwen4moe-batched-decode", exe="none", api="none",
    judgment="deterministic-assert",
)]
#[test]
#[ignore] // requires a qwen4moe GGUF (LAIATH_TEST_GGUF) + a real GPU
fn test_q4m_ar_tally_constant() {
    let _g = GPU_LOCK.lock().unwrap_or_else(|e| e.into_inner());
    init_env();
    let m = load_model();
    let eos = m.tokenizer.eos_token_id;
    let lens = [40usize, 60, 80, 100];
    let prompts: Vec<Vec<u32>> = (0..4).map(|k| make_prompt(&m.tokenizer, k, lens[k])).collect();
    let max_ctx = prompts.iter().map(|p| p.len()).max().unwrap() + 64;

    // One batched call over `n` freshly prefilled sessions; returns the tally of that one call.
    let one_call = |n: usize| -> Vec<(&'static str, u64)> {
        let rig = build_rig(&m.weights, &m.gpu, max_ctx, n);
        let mut sessions = Vec::new();
        let mut caches = Vec::new();
        let mut tokens = Vec::new();
        for p in prompts.iter().take(n) {
            let (s, c, first, _) = prefill_paged(&m, &rig, p, max_ctx);
            sessions.push(s);
            caches.push(c);
            tokens.push(first);
        }
        for (s, c) in sessions.iter().zip(caches.iter_mut()) {
            c.ensure_paged_block_capacity(&rig.coord, s.pos).expect("ensure blocks");
        }
        let mut sr: Vec<&mut Session> = sessions.iter_mut().collect();
        let mut cr: Vec<&mut GpuSessionCache> = caches.iter_mut().collect();
        let flags = vec![false; n];
        q4m_cb_tally_reset();
        batched_decode_n_sessions_qwen4moe(&m.weights, &tokens, &mut sr, &mut cr, &m.gpu, eos, &flags, &flags, 0)
            .expect("batched_decode_n_sessions_qwen4moe");
        q4m_cb_tally_snapshot()
    };

    let mut by_n: Vec<(usize, Vec<(&'static str, u64)>)> = Vec::new();
    for n in [1usize, 2, 4] {
        let got = one_call(n);
        let exp = q4m_cb_expected_tally(&m.weights, n, 1).expect("expected tally");
        for ((k, g), (ek, e)) in got.iter().zip(exp.iter()) {
            assert_eq!(k, ek);
            assert_eq!(g, e, "N={n}: tally {k} = {g}, expected {e}");
            // At m == 1 `conv` is fused into `gdn` and `sparse_fa` into the fused indexer (0 FFI calls each, so a
            // host still making a separate sparse FA call fails here); every other kind must be non-vacuous.
            if *k == "fallback" {
                assert_eq!(*g, 0, "N={n}: a body path reached a prefill / chain route (fallback tally {g})");
            }
            if *k == "conv" || *k == "sparse_fa" || *k == "fallback" {
                assert_eq!(*e, 0, "{k} is fused at m == 1 or never taken");
            } else {
                assert!(*e > 0, "N={n}: expected tally of {k} is 0 (vacuous)");
            }
        }
        eprintln!("[q4m-cb-equiv] N={n} tally {:?}", got);
        by_n.push((n, got));
    }
    // Constant in N for every kind, the head included (one `lm_head_rows` call per range of at most 5 rows).
    // `hc` is one launch per mix at 2..=5 rows (the m-row kernel) and 2 at one row (rows kernel): it is constant
    // within each band (N=2 == N=4 below), and the per-N check above already matched it to `q4m_cb_expected_tally`.
    let base = &by_n[0].1;
    for (n, got) in &by_n[1..] {
        for ((k, g), (_, b)) in got.iter().zip(base.iter()) {
            if *k == "hc" {
                continue;
            }
            assert_eq!(g, b, "kind {k} grew with N: N=1 {b}, N={n} {g}");
        }
    }
    let hc_of = |t: &Vec<(&'static str, u64)>| t.iter().find(|(k, _)| *k == "hc").map(|(_, v)| *v);
    assert_eq!(hc_of(&by_n[2].1), hc_of(&by_n[1].1), "kind hc grew with N within the m-row band (N=2 vs N=4)");

    // Negative control: N = 4 calls with ONE session each give 4x the single-session count (the counter counts
    // real launches, and a host that looped over sessions would show this growth in one call).
    let rig = build_rig(&m.weights, &m.gpu, max_ctx, 4);
    let mut loops: Vec<(Session, GpuSessionCache, u32)> = Vec::new();
    for p in prompts.iter().take(4) {
        let (s, c, first, _) = prefill_paged(&m, &rig, p, max_ctx);
        loops.push((s, c, first));
    }
    q4m_cb_tally_reset();
    for (s, c, first) in loops.iter_mut() {
        c.ensure_paged_block_capacity(&rig.coord, s.pos).expect("ensure blocks");
        let mut sr: Vec<&mut Session> = vec![s];
        let mut cr: Vec<&mut GpuSessionCache> = vec![c];
        batched_decode_n_sessions_qwen4moe(&m.weights, &[*first], &mut sr, &mut cr, &m.gpu, eos, &[false], &[false], 0)
            .expect("single-session call");
    }
    let looped = q4m_cb_tally_snapshot();
    for ((k, l), (_, b)) in looped.iter().zip(base.iter()) {
        assert_eq!(*l, 4 * *b, "negative control: 4 one-session calls gave {l} for {k}, expected 4 x {b}");
    }
    let batched4 = &by_n[2].1;
    assert!(
        looped.iter().zip(batched4.iter()).any(|((_, l), (_, b))| *l > *b),
        "negative control is vacuous: the looped count equals the batched N=4 count"
    );
    eprintln!("[q4m-cb-equiv] tally constant in N, looped control = 4 x single PASS");
}

/// LAUNCH-PROBE body (WP-ROWS3, prd.md:54): the process prefills the SAME four prompts whatever `n` is and runs one
/// WARM-UP forward over all four sessions, then ONE measured forward over the first `n` sessions (`forward_rows_qwen4moe`
/// at m == 1, through the AR wrapper). Everything but the measured forward is identical in the n = 1 and n = 4
/// process, so the total device `Calls` of the unitrace `-d` summary of the two processes differ by the launch count of
/// the measured forward only; the ULT command compares the two totals. Bounded: no loop beyond the 4 prompts and 2 calls.
fn launch_probe(n: usize) {
    let _g = GPU_LOCK.lock().unwrap_or_else(|e| e.into_inner());
    init_env();
    let m = load_model();
    let eos = m.tokenizer.eos_token_id;
    let lens = [40usize, 60, 80, 100];
    let prompts: Vec<Vec<u32>> = (0..4).map(|k| make_prompt(&m.tokenizer, k, lens[k])).collect();
    let max_ctx = prompts.iter().map(|p| p.len()).max().unwrap() + 64;
    let rig = build_rig(&m.weights, &m.gpu, max_ctx, 4);
    let (mut sessions, mut caches, mut tokens) = (Vec::new(), Vec::new(), Vec::new());
    for p in &prompts {
        let (s, c, first, _) = prefill_paged(&m, &rig, p, max_ctx);
        sessions.push(s);
        caches.push(c);
        tokens.push(first);
    }
    let flags = [false; 4];
    // (take, label): warm-up over all four, then the measured forward over the first `n`.
    for (take, label) in [(4usize, "warm-up"), (n, "measured")] {
        for (s, c) in sessions.iter().zip(caches.iter_mut()).take(take) {
            c.ensure_paged_block_capacity(&rig.coord, s.pos).expect("ensure blocks");
        }
        let mut sr: Vec<&mut Session> = sessions.iter_mut().take(take).collect();
        let mut cr: Vec<&mut GpuSessionCache> = caches.iter_mut().take(take).collect();
        q4m_cb_tally_reset();
        let r = batched_decode_n_sessions_qwen4moe(
            &m.weights, &tokens[..take], &mut sr, &mut cr, &m.gpu, eos, &flags[..take], &flags[..take], 0,
        )
        .expect("batched_decode_n_sessions_qwen4moe (launch probe)");
        println!("LAUNCH-PROBE-RUN n={n} {label} rows={take} tally={:?}", q4m_cb_tally_snapshot());
        for (t, nt) in tokens.iter_mut().zip(r.next_tokens.iter()) {
            *t = *nt;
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
fn q4m_cb_launch_probe_n1() {
    launch_probe(1);
}

#[laiath_test_macros::laiath_test(
    wl="ALL", suite="none", tier="T3", status="ignored", needs_gpu="inference",
    model="qwen4-35b-a3b", feature="qwen4moe-batched-decode", exe="none", api="none",
    judgment="deterministic-assert",
)]
#[test]
#[ignore] // requires a qwen4moe GGUF (LAIATH_TEST_GGUF) + a real GPU; run under unitrace -d
fn q4m_cb_launch_probe_n4() {
    launch_probe(4);
}
