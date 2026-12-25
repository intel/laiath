// Copyright (C) 2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0

//! WP-S1q4 U1: the qwen4moe width-8 verify with per-row rollback (C-VERIFY, DA-6). From a 16-token prefill, 8 AR
//! generated tokens are verified in ONE pass: the per-row argmax equals the AR token except where the AR top-2 margin is
//! below 2.0. Then for accept a in {0, 3, 7}: restore the snapshot of row a, decode 4 more tokens and compare with a
//! fresh AR session fed the same a + 1 tokens. Legs: the exact leg (max abs logit diff <= 1e-5) runs under
//! `LAIATH_Q4M_VERIFY_FA_AR=1`; the route leg compares argmax only at rows whose AR top-2 margin is >= 2.0
//! (near-tie rows are unchecked).
//!
//! Run:
//!   LAIATH_TEST_GGUF=<qwen4moe gguf> cargo test -p laiath-core --features sycl --release \
//!     --test df2_q4m_verify_test -- --ignored --exact --nocapture --test-threads=1 df2_q4m_verify_m8_rollback_equiv

#![cfg(feature = "sycl")]

use std::sync::{Arc, Mutex};

use laiath_cache::backend::KvCacheBackend;
use laiath_cache::cache::KVCacheCoordinator;
use laiath_cache::memory::BlockPool;
use laiath_cache::radix::RadixTree;
use laiath_cache::SharedBlockPool;

use laiath_core::cache::Session;
use laiath_core::model::forward::int4::{decode_step_fast_logprobs, GpuSessionCache};
use laiath_core::model::forward::qwen4moe_prefill::prefill_qwen4moe;
use laiath_core::model::forward::qwen4moe_verify::{verify_qwen4moe, verify_qwen4moe_snap, Qwen4MoeRowSnaps, VERIFY_M_MAX};
use laiath_core::model::generate::argmax;
use laiath_core::model::gguf::GgufFile;
use laiath_core::model::mtp_qwen4moe::{q4m_pre_verify, q4m_rollback_session};
use laiath_core::model::shared_kv_backing::SharedKvBacking;
use laiath_core::model::tokenizer::{ChatMessage, Tokenizer};
use laiath_core::model::weights::ModelWeights;
use laiath_kernels::gpu::GpuDevice;

const N_PREFILL: usize = 16;
const M: usize = 8;
const FOLLOW: usize = 4;
const MAX_CTX: usize = 128;
const NEAR_TIE_LOGIT_MARGIN: f32 = 2.0;
/// Exact leg bound (LAIATH_Q4M_VERIFY_FA_AR=1): both sessions run the same decode kernels on a copied state, so the spec
/// is equality; see WP-S1q4.md `## U6 criterion (t35)`. The route leg has no logit bound, argmax rules only; see WP-S1q4.md `## U6 route leg re-spec (t41)`. Near-tie rows: no token check (t43).
const EXACT_TOL: f32 = 1e-5;

static GPU_LOCK: Mutex<()> = Mutex::new(());

struct Rig {
    coord: Arc<Mutex<KVCacheCoordinator>>,
    fa_backing: Arc<SharedKvBacking>,
}

fn build_rig(weights: &ModelWeights, gpu: &GpuDevice) -> Rig {
    let n_fa_layers =
        weights.layer_types.iter().filter(|lt| matches!(lt, laiath_cache::LayerType::FullAttention)).count();
    let page_size = 64usize;
    let kv_stride = weights.n_kv_heads * weights.head_dim;
    let total_blocks = MAX_CTX.div_ceil(page_size) + 8;
    let shared_fa = Arc::new(SharedBlockPool::new(0, n_fa_layers, total_blocks, page_size, kv_stride));
    let radix = Arc::new(RadixTree::new());
    let backend = KvCacheBackend::new(shared_fa, None, radix);
    let pool = BlockPool::with_blocks(total_blocks.max(64), MAX_CTX, 16);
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
    Rig { coord, fa_backing }
}

fn prompt(tok: &Tokenizer) -> Vec<u32> {
    let mut t = String::from("Read the log below and answer with one short sentence about its first entry.\n");
    for i in 0..10 {
        t.push_str(&format!("Entry {i}: the barge number {} travelled from Aldburg to Brissa carrying {} crates.\n", i * 13 + 7, i + 2));
    }
    let ids = tok.apply_chat_template(&[ChatMessage::user(&t)], true, Some(false));
    assert!(ids.len() >= N_PREFILL, "prompt shorter than {N_PREFILL} tokens");
    ids[..N_PREFILL].to_vec()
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

fn top2_tokens(logits: &[f32]) -> (u32, u32) {
    let (mut a, mut b) = (f32::NEG_INFINITY, f32::NEG_INFINITY);
    let (mut ia, mut ib) = (0u32, 0u32);
    for (i, &x) in logits.iter().enumerate() {
        if x > a {
            b = a;
            ib = ia;
            a = x;
            ia = i as u32;
        } else if x > b {
            b = x;
            ib = i as u32;
        }
    }
    (ia, ib)
}

/// A fresh prefilled session; returns (session, cache, first token, its top-2 margin).
fn prefill(w: &ModelWeights, gpu: &GpuDevice, rig: &Rig, ids: &[u32]) -> (Session, GpuSessionCache, u32, f32) {
    let mut s = Session::new(&w.layer_types, w.n_kv_heads, w.head_dim, MAX_CTX, w.config.gdn_geometry());
    let mut gc = {
        let g = rig.coord.lock().expect("coord poisoned");
        let backend = g.backend().expect("backend");
        GpuSessionCache::from_session_with_paged(
            &s, w, gpu, backend, None, Some(rig.fa_backing.clone()), None, None, None, rig.coord.clone(),
        )
        .expect("from_session_with_paged")
    };
    gc.allocate_paged_blocks(&rig.coord, ids.len()).expect("allocate prompt blocks");
    let r = prefill_qwen4moe(w, ids, &mut s, gpu, Some(&mut gc), 0).expect("prefill_qwen4moe");
    (s, gc, argmax(&r.logits), top2_margin(&r.logits))
}

/// Plain m = 1 verify of `tok` (the AR-equivalent step) returning its logits row.
fn step_logits(w: &ModelWeights, gpu: &GpuDevice, rig: &Rig, s: &mut Session, gc: &mut GpuSessionCache, tok: u32) -> Vec<f32> {
    gc.ensure_paged_block_capacity(&rig.coord, s.pos).expect("ensure blocks (follow)");
    verify_qwen4moe(w, &[tok], s, gpu, gc, true, false).expect("verify m=1").logits.expect("logits")
}

#[laiath_test_macros::laiath_test(
    wl="ALL", suite="none", tier="T3", status="ignored", needs_gpu="inference",
    model="qwen4-35b-a3b", feature="qwen4moe-batched-decode", exe="none", api="none",
    judgment="deterministic-assert",
)]
#[test]
#[ignore] // requires a qwen4moe GGUF (LAIATH_TEST_GGUF) + a real GPU
fn df2_q4m_verify_m8_rollback_equiv() {
    run_equiv(&[M], &|_| vec![0usize, 3, 7]);
}

/// WP-S1p1 U2 (C-WIDTH): the same equivalence for every verify width W in 2..=8 with accept a in {0, W-2, W-1}; a = W-1
/// is the full accept (RT-73): no restore, pos += W, all W rows kept.
#[laiath_test_macros::laiath_test(
    wl="ALL", suite="none", tier="T3", status="ignored", needs_gpu="inference",
    model="qwen4-35b-a3b", feature="qwen4moe-batched-decode", exe="none", api="none",
    judgment="deterministic-assert",
)]
#[test]
#[ignore] // requires a qwen4moe GGUF (LAIATH_TEST_GGUF) + a real GPU
fn df2_q4m_verify_width_rollback_equiv() {
    let widths: Vec<usize> = (2..=M).collect();
    run_equiv(&widths, &|w| {
        let mut v = vec![0usize, w - 2, w - 1];
        v.dedup();
        v
    });
}

/// A short counting prompt (full chat template, thinking off): its continuation "1, 2, 3, ..." is decided by wide top-2
/// margins, so most U16 rows are compared (the `prompt` above is cut mid-sentence and is near-tie almost everywhere).
fn count_prompt(tok: &Tokenizer) -> Vec<u32> {
    let msg = "Count from 1 to 100, separated by commas. Write nothing else.";
    tok.apply_chat_template(&[ChatMessage::user(msg)], true, Some(false))
}

/// t290 U16 (RT-99): ONE session runs a mixed-width verify sequence, each step a verify of width m with `a` accepted
/// drafts (a = m - 1 is a full accept, no restore), the rest of the window carrying wrong drafts, then a rollback to row a
/// and 2 follow steps. The golden chain comes from plain m = 1 steps on a second session. After every step: `session.pos`
/// is exact; the argmax of rows 0..=a and of both follow steps equals the m = 1 chain wherever the chain's top-2 margin
/// is >= 2.0 (near-tie rows are unchecked, as in `run_equiv`: the m-row verify route is not bit-equal to m = 1, e.g. the
/// mid-sentence prompt's 0.21 near-tie at chain row 3 flips between the routes, U16-r25 / U11-r25 logs). At least half of
/// all checks must be compared rows, so a near-tie chain cannot pass vacuously.
#[laiath_test_macros::laiath_test(
    wl="ALL", suite="none", tier="T3", status="ignored", needs_gpu="inference",
    model="qwen4-35b-a3b", feature="qwen4moe-batched-decode", exe="none", api="none",
    judgment="deterministic-assert",
)]
#[test]
#[ignore] // requires a qwen4moe GGUF (LAIATH_TEST_GGUF) + a real GPU
fn df2_q4m_verify_mixed_width_seq_equiv() {
    let _g = GPU_LOCK.lock().unwrap_or_else(|e| e.into_inner());
    let path = std::env::var("LAIATH_TEST_GGUF").expect("LAIATH_TEST_GGUF must name a qwen4moe GGUF");
    let gguf = GgufFile::open(&path).expect("GGUF open");
    let tokenizer = Tokenizer::from_gguf(&gguf).expect("tokenizer");
    let gpu = GpuDevice::init().expect("GPU init");
    let mut w = ModelWeights::load(&gguf, &gpu).expect("load");
    w.convert_layers_q8_to_soa(&gpu).expect("convert_layers_q8_to_soa");
    let ids = count_prompt(&tokenizer);
    let n_prefill = ids.len();
    // (m, a): m verified rows, a accepted drafts.
    const STEPS: [(usize, usize); 6] = [(5, 4), (3, 0), (8, 7), (2, 1), (8, 6), (4, 1)];
    const CHAIN: usize = 48; // consumed: sum(a + 3) = 37, plus the last window's reach
    assert!(STEPS.iter().map(|&(_, a)| a + 3).sum::<usize>() + 8 <= CHAIN, "chain too short for the steps");
    assert!(n_prefill + CHAIN + 1 <= MAX_CTX, "prompt of {n_prefill} tokens leaves no room for the chain");
    let (mut checks, mut compared) = (0usize, 0usize);

    // Golden chain: logits_after[j] = logits of the m = 1 step that feeds tokens[j]; tokens[j + 1] = its argmax.
    let (tokens, logits_after) = {
        let rig = build_rig(&w, &gpu);
        let (mut s, mut gc, g0, _) = prefill(&w, &gpu, &rig, &ids);
        let (mut tokens, mut logits_after) = (vec![g0], Vec::new());
        for j in 0..CHAIN {
            let l = step_logits(&w, &gpu, &rig, &mut s, &mut gc, tokens[j]);
            tokens.push(argmax(&l));
            logits_after.push(l);
        }
        (tokens, logits_after)
    };

    let rig = build_rig(&w, &gpu);
    let (mut s, mut gc, first, _) = prefill(&w, &gpu, &rig, &ids);
    assert_eq!(first, tokens[0], "prefill token differs from the golden chain");
    let mut snaps = Qwen4MoeRowSnaps::new();
    snaps.ensure(&gpu, &gc, VERIFY_M_MAX - 1).expect("snaps ensure");
    let mut c = 0usize; // chain index of the next window's anchor token
    for (k, &(m, a)) in STEPS.iter().enumerate() {
        assert_eq!(s.pos, n_prefill + c, "step {k}: position before the window");
        let mut window: Vec<u32> = tokens[c..c + m].to_vec();
        for r in (a + 1)..m {
            window[r] = tokens[c + r] ^ 1; // wrong draft: differs from the AR token of that row
        }
        gc.ensure_paged_block_capacity(&rig.coord, s.pos + m - 1).expect("ensure blocks (verify)");
        snaps.resolve_open(&mut gc).expect("resolve");
        let pre = q4m_pre_verify(&gc, &mut s);
        let pos0 = s.pos;
        let v = verify_qwen4moe_snap(&w, &window, &mut s, &gpu, &mut gc, false, false, Some(&snaps)).expect("verify");
        assert_eq!(v.argmax.len(), m, "step {k}");
        assert_eq!(s.pos, pos0 + m, "step {k}: verify advance");
        for r in 0..=a {
            let want = &logits_after[c + r];
            let mg = top2_margin(want);
            checks += 1;
            if mg < NEAR_TIE_LOGIT_MARGIN {
                println!("step {k} (m={m} a={a}) near-tie verify row {r}: argmax {} AR {} margin {mg:.3}", v.argmax[r], argmax(want));
                continue;
            }
            compared += 1;
            assert_eq!(v.argmax[r], argmax(want), "step {k} (m={m} a={a}): verify row {r} argmax != AR (margin {mg:.3})");
        }
        if a + 1 < m {
            q4m_rollback_session(&w, &mut snaps, &mut gc, &mut s, &pre, &window[..=a]).expect("rollback");
        }
        assert_eq!(s.pos, pos0 + a + 1, "step {k}: committed position");
        snaps.resolve_open(&mut gc).expect("lazy resolve");
        snaps.materialize(&mut gc).expect("lazy materialize");
        for i in 0..2 {
            let j = c + a + 1 + i;
            let got = step_logits(&w, &gpu, &rig, &mut s, &mut gc, tokens[j]);
            let d = got.iter().zip(&logits_after[j]).map(|(x, y)| (x - y).abs()).fold(0f32, f32::max);
            let (ga, wa, mg) = (argmax(&got), argmax(&logits_after[j]), top2_margin(&logits_after[j]));
            println!("step {k} (m={m} a={a}) follow {i}: max_abs_logit_diff={d:.7} argmax {ga} vs {wa} margin={mg:.3}");
            checks += 1;
            if mg >= NEAR_TIE_LOGIT_MARGIN {
                compared += 1;
                assert_eq!(ga, wa, "step {k} (m={m} a={a}) follow {i}: argmax differs from AR (margin {mg:.3}, max abs diff {d})");
            }
        }
        c += a + 3;
        assert_eq!(s.pos, n_prefill + c, "step {k}: position after the follow steps");
    }
    snaps.settle(&mut gc).expect("settle");
    println!("U16 rows compared={compared} of {checks} (near-tie unchecked={})", checks - compared);
    assert!(2 * compared >= checks, "only {compared} of {checks} checks were outside the near-tie band");
}

/// S1/perf setup hotspot: one snapshot set kept across generations (`dflash2_generate` holds it in the engine-owned
/// round scratch) gives bit-identical verify argmax and follow logits to a fresh set, and reuses its allocations.
/// Each generation: fresh session + cache, W=3 verify, rollback to a=0, 2 follow steps, settle.
#[laiath_test_macros::laiath_test(
    wl="ALL", suite="none", tier="T3", status="ignored", needs_gpu="inference",
    model="qwen4-35b-a3b", feature="qwen4moe-batched-decode", exe="none", api="none",
    judgment="deterministic-assert",
)]
#[test]
#[ignore] // requires a qwen4moe GGUF (LAIATH_TEST_GGUF) + a real GPU
fn df2_q4m_snaps_reuse_equiv() {
    let _g = GPU_LOCK.lock().unwrap_or_else(|e| e.into_inner());
    let path = std::env::var("LAIATH_TEST_GGUF").expect("LAIATH_TEST_GGUF must name a qwen4moe GGUF");
    let gguf = GgufFile::open(&path).expect("GGUF open");
    let tokenizer = Tokenizer::from_gguf(&gguf).expect("tokenizer");
    let eos = tokenizer.eos_token_id;
    let gpu = GpuDevice::init().expect("GPU init");
    let mut w = ModelWeights::load(&gguf, &gpu).expect("load");
    w.convert_layers_q8_to_soa(&gpu).expect("convert_layers_q8_to_soa");
    let ids = prompt(&tokenizer);
    const W: usize = 3;
    const SLOTS: usize = VERIFY_M_MAX - 1; // dflash2_generate allocates width - 1 = 7 slots for block size 8

    // Draft ids: the AR chain (W tokens) from one golden session.
    let tokens: Vec<u32> = {
        let rig = build_rig(&w, &gpu);
        let (mut s, mut gc, g0, _) = prefill(&w, &gpu, &rig, &ids);
        let mut t = vec![g0];
        while t.len() < W + 2 {
            gc.ensure_paged_block_capacity(&rig.coord, s.pos).expect("ensure blocks (golden)");
            let r = decode_step_fast_logprobs(&w, *t.last().unwrap(), &mut s, &gpu, Some(&mut gc), eos, false, 1)
                .expect("decode (golden)");
            t.push(r.next_token);
        }
        t
    };

    // One generation with `snaps`; returns (verify argmax, follow logits).
    let generation = |snaps: &mut Qwen4MoeRowSnaps| -> (Vec<u32>, Vec<Vec<f32>>) {
        let rig = build_rig(&w, &gpu);
        let (mut s, mut gc, _, _) = prefill(&w, &gpu, &rig, &ids);
        if !snaps.recycle(&gc) {
            *snaps = Qwen4MoeRowSnaps::new();
        }
        snaps.ensure(&gpu, &gc, SLOTS).expect("snaps ensure");
        gc.ensure_paged_block_capacity(&rig.coord, s.pos + W - 1).expect("ensure blocks (verify)");
        snaps.resolve_open(&mut gc).expect("resolve");
        let pre = q4m_pre_verify(&gc, &mut s);
        let v = verify_qwen4moe_snap(&w, &tokens[..W], &mut s, &gpu, &mut gc, false, false, Some(&*snaps))
            .expect("verify");
        q4m_rollback_session(&w, snaps, &mut gc, &mut s, &pre, &tokens[..1]).expect("rollback a=0");
        snaps.resolve_open(&mut gc).expect("lazy resolve");
        snaps.materialize(&mut gc).expect("lazy materialize");
        let follow: Vec<Vec<f32>> = (0..2).map(|i| step_logits(&w, &gpu, &rig, &mut s, &mut gc, tokens[1 + i])).collect();
        snaps.settle(&mut gc).expect("settle");
        (v.argmax, follow)
    };

    let mut fresh = Qwen4MoeRowSnaps::new();
    let want = generation(&mut fresh);
    let mut kept = Qwen4MoeRowSnaps::new();
    let _first = generation(&mut kept);
    let bytes_before = kept.bytes();
    assert!(kept.slots() == SLOTS && bytes_before > 0, "first generation did not allocate the set");
    let got = generation(&mut kept);
    assert_eq!(kept.slots(), SLOTS, "reused set changed its slot count");
    assert_eq!(kept.bytes(), bytes_before, "reused set reallocated");
    assert_eq!(got.0, want.0, "verify argmax differs with a reused snapshot set");
    for (i, (g, f)) in got.1.iter().zip(&want.1).enumerate() {
        let d = g.iter().zip(f).map(|(x, y)| (x - y).abs()).fold(0f32, f32::max);
        println!("follow {i}: max_abs_logit_diff={d:.7}");
        assert!(d == 0.0, "follow {i}: logits differ with a reused snapshot set (max abs diff {d})");
    }
}

fn run_equiv(widths: &[usize], accepts: &dyn Fn(usize) -> Vec<usize>) {
    let _g = GPU_LOCK.lock().unwrap_or_else(|e| e.into_inner());
    assert!(VERIFY_M_MAX >= M, "VERIFY_M_MAX = {VERIFY_M_MAX} < {M}");
    let path = std::env::var("LAIATH_TEST_GGUF").expect("LAIATH_TEST_GGUF must name a qwen4moe GGUF");
    let gguf = GgufFile::open(&path).expect("GGUF open");
    let tokenizer = Tokenizer::from_gguf(&gguf).expect("tokenizer");
    let eos = tokenizer.eos_token_id;
    let gpu = GpuDevice::init().expect("GPU init");
    let mut w = ModelWeights::load(&gguf, &gpu).expect("load");
    w.convert_layers_q8_to_soa(&gpu).expect("convert_layers_q8_to_soa");
    let ids = prompt(&tokenizer);
    let exact = std::env::var("LAIATH_Q4M_VERIFY_FA_AR").is_ok_and(|v| v == "1");
    let tol = EXACT_TOL;
    println!("[df2-q4m-arm] igpu_kernels={}", u8::from(laiath_kernels::gpu::q4m_igpu_batch_kernels()));
    eprintln!("[df2-q4m-verify] leg={} tol={}",if exact { "exact" } else { "route" }, if exact { "1e-5" } else { "none" });
    let mut failures: Vec<String> = Vec::new();

    // Golden AR chain: tokens[0] from the prefill, tokens[j + 1] from the decode fed tokens[j]; margin[j] produced tokens[j].
    // top2[j] = the AR top-1 / top-2 tokens at the step that produced tokens[j] (j >= 1; the prefill slot is unused).
    let (tokens, margin, top2) = {
        let rig = build_rig(&w, &gpu);
        let (mut s, mut gc, g0, m0) = prefill(&w, &gpu, &rig, &ids);
        let (mut tokens, mut margin, mut top2) = (vec![g0], vec![m0], vec![(g0, g0)]);
        while tokens.len() < M + FOLLOW + 1 {
            let tok = *tokens.last().unwrap();
            assert_ne!(tok, eos, "golden chain hit EOS after {} tokens", tokens.len());
            gc.ensure_paged_block_capacity(&rig.coord, s.pos).expect("ensure blocks (golden)");
            let r = decode_step_fast_logprobs(&w, tok, &mut s, &gpu, Some(&mut gc), eos, false, 2).expect("decode (golden)");
            let l = r.logprobs.expect("golden logprobs");
            margin.push(l.top[0].1 - l.top[1].1);
            top2.push((l.top[0].0, l.top[1].0));
            tokens.push(r.next_token);
        }
        (tokens, margin, top2)
    };
    eprintln!("[df2-q4m-verify] golden tokens {tokens:?} margins {margin:.2?}");

    for &m in widths {
    for a in accepts(m) {
        let rig = build_rig(&w, &gpu);
        let (mut s, mut gc, first, _) = prefill(&w, &gpu, &rig, &ids);
        assert_eq!(first, tokens[0], "prefill token differs from the golden chain");
        let mut snaps = Qwen4MoeRowSnaps::new();
        gc.ensure_paged_block_capacity(&rig.coord, s.pos + m - 1).expect("ensure blocks (verify)");
        snaps.ensure(&gpu, &gc, m - 1).expect("snaps ensure");
        let pre = q4m_pre_verify(&gc, &mut s);
        let pos0 = s.pos;
        let v = verify_qwen4moe_snap(&w, &tokens[..m], &mut s, &gpu, &mut gc, false, false, Some(&snaps))
            .expect("verify m=W (one pass)");
        assert_eq!(v.argmax.len(), m);
        assert_eq!(s.pos, pos0 + m, "verify did not advance the position by {m}");
        // Near-tie rule (margin < 2.0): no token check, the AR top-2 depends on the route that built it
        // (WP-S1q4.md `## U6 near-tie re-spec (t43)`); every other row must equal the AR token.
        let mut compared = 0;
        for r in 0..m {
            if margin[r + 1] < NEAR_TIE_LOGIT_MARGIN {
                let (t1, t2) = top2[r + 1];
                eprintln!("[df2-q4m-verify] W={m} a={a} near-tie verify row {r}: argmax {} AR {} top2 ({t1}, {t2}) margin {:.3}", v.argmax[r], tokens[r + 1], margin[r + 1]);
                continue;
            }
            compared += 1;
            assert_eq!(v.argmax[r], tokens[r + 1], "W={m} a={a}: verify row {r} argmax != AR token (margin {:.3})", margin[r + 1]);
        }
        eprintln!("[df2-q4m-verify] W={m} a={a} rows compared exactly={compared} near-tie (unchecked)={}", m - compared);
        // Keep rows 0..=a: slot a becomes the live state, the position the accepted length.
        // a = m - 1 is the full accept: no restore, all m rows kept.
        if a + 1 < m {
            q4m_rollback_session(&w, &mut snaps, &mut gc, &mut s, &pre, &tokens[..=a]).expect("rollback");
        }
        assert_eq!(s.pos, pos0 + a + 1, "a={a}: committed position");
        snaps.resolve_open(&mut gc).expect("lazy resolve");
        snaps.materialize(&mut gc).expect("lazy materialize");
        let got: Vec<Vec<f32>> = (0..FOLLOW).map(|i| step_logits(&w, &gpu, &rig, &mut s, &mut gc, tokens[a + 1 + i])).collect();

        // Fresh AR session fed the same a + 1 tokens.
        let rig2 = build_rig(&w, &gpu);
        let (mut s2, mut gc2, _, _) = prefill(&w, &gpu, &rig2, &ids);
        for j in 0..=a {
            gc2.ensure_paged_block_capacity(&rig2.coord, s2.pos).expect("ensure blocks (ref)");
            decode_step_fast_logprobs(&w, tokens[j], &mut s2, &gpu, Some(&mut gc2), eos, false, 1).expect("decode (ref)");
        }
        // `s` already advanced by FOLLOW steps above; the reference must sit at the committed position.
        assert_eq!(s2.pos, pos0 + a + 1, "a={a}: reference position");
        let want: Vec<Vec<f32>> = (0..FOLLOW).map(|i| step_logits(&w, &gpu, &rig2, &mut s2, &mut gc2, tokens[a + 1 + i])).collect();

        for i in 0..FOLLOW {
            let d = got[i].iter().zip(&want[i]).map(|(x, y)| (x - y).abs()).fold(0f32, f32::max);
            let (ga, wa) = (argmax(&got[i]), argmax(&want[i]));
            let (t1, t2) = top2_tokens(&want[i]);
            let wm = top2_margin(&want[i]);
            println!("a={a} follow {i}: max_abs_logit_diff={d:.7} argmax {ga} vs {wa} ref_top2=({t1},{t2}) margin={wm:.3}");
            if exact && d > tol {
                failures.push(format!("a={a} follow {i}: max abs logit diff {d} exceeds tol {tol} (leg exact={exact})"));
            }
            if (exact || wm >= NEAR_TIE_LOGIT_MARGIN) && ga != wa {
                failures.push(format!("a={a} follow {i}: argmax differs after rollback ({ga} vs {wa})"));
            }
        }
        eprintln!("[df2-q4m-verify] W={m} a={a} done");
    }
    }
    assert!(failures.is_empty(), "{failures:#?}");
}

/// WP2 (D8, C-BITID): one-pass verify of m in 2..=8 rows gives per-row logits bitwise equal to AR decode, on the
/// served path (default env). Reference: `decode_step` (full host logits) at each golden-chain step; its argmax is
/// cross-checked against `decode_step_fast_logprobs`' next_token (the served fast path) on an identically prepared rig.
/// gate: at=laiath/crates/laiath-core/tests/df2_q4m_verify_test.rs:268 fact=RA-2 skip=/SKIP: not an integrated GPU/
///
/// Run:
///   LAIATH_TEST_GGUF=<qwen4moe gguf> cargo test -p laiath-core --features sycl --release \
///     --test df2_q4m_verify_test -- --ignored --exact --nocapture --test-threads=1 df2_q4m_verify_rows_m2_8_bitident
#[laiath_test_macros::laiath_test(
    wl="ALL", suite="none", tier="T3", status="ignored", needs_gpu="inference",
    model="qwen4-35b-a3b", feature="qwen4moe-batched-decode", exe="none", api="none",
    judgment="deterministic-assert",
)]
#[test]
#[ignore] // requires a qwen4moe GGUF (LAIATH_TEST_GGUF) + an integrated GPU
fn df2_q4m_verify_rows_m2_8_bitident() {
    let _g = GPU_LOCK.lock().unwrap_or_else(|e| e.into_inner());
    assert!(
        std::env::var("LAIATH_Q4M_VERIFY_FA_AR").map_or(true, |v| v != "1"),
        "LAIATH_Q4M_VERIFY_FA_AR=1 is set: this test judges the served path"
    );
    let path = std::env::var("LAIATH_TEST_GGUF").expect("LAIATH_TEST_GGUF must name a qwen4moe GGUF");
    let gguf = GgufFile::open(&path).expect("GGUF open");
    let tokenizer = Tokenizer::from_gguf(&gguf).expect("tokenizer");
    let eos = tokenizer.eos_token_id;
    let gpu = GpuDevice::init().expect("GPU init");
    if !laiath_kernels::gpu::q4m_igpu_batch_kernels() {
        println!("SKIP: not an integrated GPU (q4m_igpu_batch_kernels=false)");
        return;
    }
    let mut w = ModelWeights::load(&gguf, &gpu).expect("load");
    w.convert_layers_q8_to_soa(&gpu).expect("convert_layers_q8_to_soa");
    let ids = prompt(&tokenizer);
    println!("[df2-q4m-bitid] ref_fn=decode_step_fast_logprobs (logits from decode_step, next_token cross-checked)");

    // Golden chain on the served fast path.
    let tokens = {
        let rig = build_rig(&w, &gpu);
        let (mut s, mut gc, g0, _) = prefill(&w, &gpu, &rig, &ids);
        let mut tokens = vec![g0];
        while tokens.len() < 2 * M {
            let tok = *tokens.last().unwrap();
            assert_ne!(tok, eos, "golden chain hit EOS after {} tokens", tokens.len());
            gc.ensure_paged_block_capacity(&rig.coord, s.pos).expect("ensure blocks (golden)");
            let r = decode_step_fast_logprobs(&w, tok, &mut s, &gpu, Some(&mut gc), eos, false, 2).expect("decode (golden)");
            tokens.push(r.next_token);
        }
        tokens
    };

    // Reference logits: a second identically prepared rig stepped with decode_step.
    let refs: Vec<Vec<f32>> = {
        let rig = build_rig(&w, &gpu);
        let (mut s, mut gc, first, _) = prefill(&w, &gpu, &rig, &ids);
        assert_eq!(first, tokens[0], "prefill token differs from the golden chain");
        (0..2 * M)
            .map(|j| {
                gc.ensure_paged_block_capacity(&rig.coord, s.pos).expect("ensure blocks (ref)");
                let r = laiath_core::model::forward::int4::decode_step(&w, tokens[j], &mut s, &gpu, Some(&mut gc), None)
                    .expect("decode_step (ref)");
                assert_eq!(r.logits.len(), w.vocab_size, "decode_step returned no full logits");
                if j + 1 < tokens.len() {
                    assert_eq!(
                        argmax(&r.logits), tokens[j + 1],
                        "decode_step argmax != decode_step_fast_logprobs next_token at step {j}"
                    );
                }
                r.logits
            })
            .collect()
    };
    let vocab = w.vocab_size;

    let mut failed = false;
    for m in 2usize..=8 {
        let rig = build_rig(&w, &gpu);
        let (mut s, mut gc, first, _) = prefill(&w, &gpu, &rig, &ids);
        assert_eq!(first, tokens[0], "prefill token differs from the golden chain");
        let mut snaps = Qwen4MoeRowSnaps::new();
        gc.ensure_paged_block_capacity(&rig.coord, s.pos + m - 1).expect("ensure blocks (verify)");
        snaps.ensure(&gpu, &gc, m - 1).expect("snaps ensure");
        let pos0 = s.pos;
        let v = verify_qwen4moe_snap(&w, &tokens[..m], &mut s, &gpu, &mut gc, true, false, Some(&snaps))
            .unwrap_or_else(|e| panic!("verify m={m}: {e}"));
        assert_eq!(s.pos, pos0 + m, "verify did not advance the position by {m}");
        let lg = v.logits.expect("verify logits");
        assert_eq!(lg.len(), m * vocab, "verify logits shape");
        let mut equal = 0usize;
        for r in 0..m {
            let row = &lg[r * vocab..(r + 1) * vocab];
            match row.iter().zip(&refs[r]).position(|(a, b)| a.to_bits() != b.to_bits()) {
                None => equal += 1,
                Some(i) => {
                    failed = true;
                    println!(
                        "[df2-q4m-bitid] diff m={m} row={r} first_idx={i} ar={:08x} verify={:08x}",
                        refs[r][i].to_bits(), row[i].to_bits()
                    );
                }
            }
        }
        println!("[df2-q4m-bitid] m={m} rows={m} equal={equal}");
    }

    // Served head (RT-210): want_logits=false runs the one-pass LM head `laiath_qwen4moe_lm_head_rows_q8_0`; its per-row
    // argmax must equal the argmax of the AR reference rows.
    for m in 2usize..=8 {
        let rig = build_rig(&w, &gpu);
        let (mut s, mut gc, first, _) = prefill(&w, &gpu, &rig, &ids);
        assert_eq!(first, tokens[0], "prefill token differs from the golden chain");
        let mut snaps = Qwen4MoeRowSnaps::new();
        gc.ensure_paged_block_capacity(&rig.coord, s.pos + m - 1).expect("ensure blocks (head verify)");
        snaps.ensure(&gpu, &gc, m - 1).expect("snaps ensure");
        let v = verify_qwen4moe_snap(&w, &tokens[..m], &mut s, &gpu, &mut gc, false, false, Some(&snaps))
            .unwrap_or_else(|e| panic!("head verify m={m}: {e}"));
        assert_eq!(v.argmax.len(), m, "head verify argmax length");
        let mut eq = 0usize;
        for r in 0..m {
            let want = argmax(&refs[r]);
            if v.argmax[r] == want {
                eq += 1;
            } else {
                failed = true;
                println!("[df2-q4m-bitid] head diff m={m} row={r} ar={want} head={}", v.argmax[r]);
            }
        }
        println!("[df2-q4m-bitid] head m={m} argmax_equal={eq}");
    }

    // Rollback leg (RT-05): verify M rows, roll back to the accepted prefix tokens[..=a], then a second M-row verify of
    // tokens[a+1 .. a+1+M] must equal the AR logits bitwise (the restored state is checked through its consumers).
    for a in [0usize, 3, 6] {
        let rig = build_rig(&w, &gpu);
        let (mut s, mut gc, first, _) = prefill(&w, &gpu, &rig, &ids);
        assert_eq!(first, tokens[0], "prefill token differs from the golden chain");
        let mut snaps = Qwen4MoeRowSnaps::new();
        gc.ensure_paged_block_capacity(&rig.coord, s.pos + M - 1).expect("ensure blocks (rollback verify 1)");
        snaps.ensure(&gpu, &gc, M - 1).expect("snaps ensure");
        let pre = q4m_pre_verify(&gc, &mut s);
        let pos0 = s.pos;
        verify_qwen4moe_snap(&w, &tokens[..M], &mut s, &gpu, &mut gc, false, false, Some(&snaps))
            .unwrap_or_else(|e| panic!("rollback a={a}: verify 1: {e}"));
        q4m_rollback_session(&w, &mut snaps, &mut gc, &mut s, &pre, &tokens[..=a]).expect("rollback");
        snaps.resolve_open(&mut gc).expect("lazy resolve");
        snaps.materialize(&mut gc).expect("lazy materialize");
        assert_eq!(s.pos, pos0 + a + 1, "rollback a={a}: committed position");
        let _pre2 = q4m_pre_verify(&gc, &mut s);
        gc.ensure_paged_block_capacity(&rig.coord, s.pos + M - 1).expect("ensure blocks (rollback verify 2)");
        snaps.ensure(&gpu, &gc, M - 1).expect("snaps ensure (2)");
        let v = verify_qwen4moe_snap(&w, &tokens[a + 1..a + 1 + M], &mut s, &gpu, &mut gc, true, false, Some(&snaps))
            .unwrap_or_else(|e| panic!("rollback a={a}: verify 2: {e}"));
        let lg = v.logits.expect("verify logits (rollback)");
        assert_eq!(lg.len(), M * vocab, "rollback verify logits shape");
        let mut equal = 0usize;
        for r in 0..M {
            let row = &lg[r * vocab..(r + 1) * vocab];
            let rf = &refs[a + 1 + r];
            match row.iter().zip(rf).position(|(x, y)| x.to_bits() != y.to_bits()) {
                None => equal += 1,
                Some(i) => {
                    failed = true;
                    println!(
                        "[df2-q4m-bitid] diff rollback a={a} row={r} first_idx={i} ar={:08x} verify={:08x}",
                        rf[i].to_bits(), row[i].to_bits()
                    );
                }
            }
        }
        println!("[df2-q4m-bitid] rollback a={a} rows={M} equal={equal}");
    }
    assert!(!failed, "verify rows differ bitwise from AR decode (see [df2-q4m-bitid] diff lines)");
}

/// Golden AR tokens (`n` of them, the first from the prefill) on the served fast path.
fn golden_tokens(w: &ModelWeights, gpu: &GpuDevice, ids: &[u32], eos: u32, n: usize) -> Vec<u32> {
    let rig = build_rig(w, gpu);
    let (mut s, mut gc, g0, _) = prefill(w, gpu, &rig, ids);
    let mut tokens = vec![g0];
    while tokens.len() < n {
        let tok = *tokens.last().unwrap();
        assert_ne!(tok, eos, "golden chain hit EOS after {} tokens", tokens.len());
        gc.ensure_paged_block_capacity(&rig.coord, s.pos).expect("ensure blocks (golden)");
        let r = decode_step_fast_logprobs(w, tok, &mut s, gpu, Some(&mut gc), eos, false, 2).expect("decode (golden)");
        tokens.push(r.next_token);
    }
    tokens
}

/// Kernel record counts by name from the host trace written since byte offset `from` (`laiath_gpu_*` runtime events are
/// not kernels). Plain string search as `mtp_qwen4moe.rs` `trace_counts_since`.
fn trace_counts_since(path: &str, from: u64) -> std::collections::BTreeMap<String, usize> {
    use std::io::{Read, Seek, SeekFrom};
    laiath_kernels::trace::flush();
    let mut out = std::collections::BTreeMap::new();
    let Ok(mut f) = std::fs::File::open(path) else { return out };
    if f.seek(SeekFrom::Start(from)).is_err() {
        return out;
    }
    let mut buf = String::new();
    let _ = f.read_to_string(&mut buf);
    for line in buf.lines() {
        if !line.contains("\"ph\":\"X\"") {
            continue;
        }
        let pat = "\"name\":\"";
        let Some(i) = line.find(pat) else { continue };
        let rest = &line[i + pat.len()..];
        let Some(j) = rest.find('"') else { continue };
        let name = &rest[..j];
        if name.starts_with("laiath_gpu_") {
            continue;
        }
        *out.entry(name.to_string()).or_insert(0) += 1;
    }
    out
}

fn trace_len(path: &str) -> u64 {
    laiath_kernels::trace::flush();
    std::fs::metadata(path).map(|m| m.len()).unwrap_or(0)
}

/// One verify of `tokens[..m]` on a fresh rig + prefill with `want_logits=false` and snaps for m - 1 rows (the served
/// head). `before_call` runs right before the verify call (counter / trace snapshot point).
fn verify_once(
    w: &ModelWeights,
    gpu: &GpuDevice,
    ids: &[u32],
    tokens: &[u32],
    m: usize,
    before_call: &mut dyn FnMut(),
) -> Result<(), String> {
    let rig = build_rig(w, gpu);
    let (mut s, mut gc, first, _) = prefill(w, gpu, &rig, ids);
    assert_eq!(first, tokens[0], "prefill token differs from the golden chain");
    let mut snaps = Qwen4MoeRowSnaps::new();
    gc.ensure_paged_block_capacity(&rig.coord, s.pos + m - 1).expect("ensure blocks (verify)");
    snaps.ensure(gpu, &gc, m - 1).expect("snaps ensure");
    laiath_kernels::trace::flush();
    before_call();
    verify_qwen4moe_snap(w, &tokens[..m], &mut s, gpu, &mut gc, false, false, Some(&snaps))
        .map(|_| ())
        .map_err(|e| format!("{e:#}"))
}

/// R8 + R18 (C-LAUNCH): one verify call issues the same kernel calls at every m in 2..=8 (count and per-name multiset
/// equal to m = 2's), so no per-row loop runs ("THE VERIFY MUST M x N REAL MULTI TOKEN TOGETHER"). Positive checks beyond
/// the multiset (the `_m`/snap variants record under the decode kernel's name, so the multiset alone cannot name the
/// variant): each required m-row name is present with m = 2's count (the 8 groups: `laiath_qwen4moe_hc_mix_mrow_q8`,
/// `laiath_ple_mix_rows_snap_f32`, `laiath_qwen4moe_gdn_inproj_rows`, `laiath_qwen4moe_gdn_core1_rows` or `..._lazy`,
/// `laiath_qwen4moe_fa_verify_glue`, `laiath_qwen4moe_idx_attn_mrow2`, one of
/// `laiath_qwen4moe_moe_{q4k,iq4xs,q5k}_decode_rows`, `laiath_qwen4moe_lm_head_rows_q8_0`); `laiath_ple_mix_f32` is
/// absent; the `laiath_kernels::submit_count()` delta equals m = 2's (catches a C++-side row loop); `rowloop_hits` and
/// `refused` are unchanged.
/// `submits=` counts submit sites, not kernels: the hc-mix decode entry counts its own submits, so `rows_loop_q8` rows
/// double-count (flatness only), and KD4's submit count per hc-mix call is a fixed s in {1, 2}, so `submits=submits_m2`
/// still holds.
/// Residual blind spots (plan.md 19.12.5): `forward/qwen4moe_moe_offload.rs:325,405` and untraced m-row dequant wrappers.
/// Box debug leg (not a gate, not a ULT row): debug may run `unitrace --chrome-kernel-logging -o <task>/scratch/ze`
/// around this cargo command to count device kernel appends per m; when unitrace is absent the leg is skipped.
/// gate: SKIP when not an integrated GPU (`q4m_igpu_batch_kernels() == false`, also under `LAIATH_Q4M_FORCE_DGPU_KERNELS=1`).
///
/// Run:
///   LAIATH_TRACE_KERNELS=1 LAIATH_TRACE_FILE=<path> LAIATH_TEST_GGUF=<qwen4moe gguf> cargo test -p laiath-core \
///     --features sycl --release --test df2_q4m_verify_test -- --ignored --exact --nocapture --test-threads=1 df2_q4m_verify_launches_flat
#[laiath_test_macros::laiath_test(
    wl="ALL", suite="none", tier="T3", status="ignored", needs_gpu="inference",
    model="qwen4-35b-a3b", feature="qwen4moe-batched-decode", exe="none", api="none",
    judgment="deterministic-assert",
)]
#[test]
#[ignore] // requires a qwen4moe GGUF (LAIATH_TEST_GGUF) + an integrated GPU + LAIATH_TRACE_KERNELS=1 / LAIATH_TRACE_FILE
fn df2_q4m_verify_launches_flat() {
    use laiath_core::model::forward::qwen4moe_verify_rule::verify_totals;
    let _g = GPU_LOCK.lock().unwrap_or_else(|e| e.into_inner());
    assert!(
        std::env::var("LAIATH_Q4M_VERIFY_FA_AR").map_or(true, |v| v != "1"),
        "LAIATH_Q4M_VERIFY_FA_AR=1 is set: this test judges the served path"
    );
    let trace_path = std::env::var("LAIATH_TRACE_FILE").unwrap_or_default();
    assert!(
        laiath_kernels::trace::enabled() && !trace_path.is_empty(),
        "LAIATH_TRACE_KERNELS=1 and LAIATH_TRACE_FILE=<path> are required (trace::enabled() is read once per process)"
    );
    let path = std::env::var("LAIATH_TEST_GGUF").expect("LAIATH_TEST_GGUF must name a qwen4moe GGUF");
    let gguf = GgufFile::open(&path).expect("GGUF open");
    let tokenizer = Tokenizer::from_gguf(&gguf).expect("tokenizer");
    let eos = tokenizer.eos_token_id;
    let gpu = GpuDevice::init().expect("GPU init");
    if !laiath_kernels::gpu::q4m_igpu_batch_kernels() {
        println!("SKIP: not an integrated GPU (q4m_igpu_batch_kernels=false)");
        return;
    }
    let mut w = ModelWeights::load(&gguf, &gpu).expect("load");
    w.convert_layers_q8_to_soa(&gpu).expect("convert_layers_q8_to_soa");
    let ids = prompt(&tokenizer);
    let tokens = golden_tokens(&w, &gpu, &ids, eos, M + 1);

    // Warm-up (RT-207): one unmeasured verify at every m so one-time allocations are done.
    for m in 2usize..=M {
        verify_once(&w, &gpu, &ids, &tokens, m, &mut || {}).unwrap_or_else(|e| panic!("warm-up verify m={m}: {e}"));
    }

    // Each required group: any of the names, shown with m = 2's count.
    const REQUIRED: [&[&str]; 8] = [
        &["laiath_qwen4moe_hc_mix_mrow_q8"],
        &["laiath_ple_mix_rows_snap_f32"],
        &["laiath_qwen4moe_gdn_inproj_rows"],
        &["laiath_qwen4moe_gdn_core1_rows", "laiath_qwen4moe_gdn_core1_rows_lazy"],
        &["laiath_qwen4moe_fa_verify_glue"],
        &["laiath_qwen4moe_idx_attn_mrow2"],
        &[
            "laiath_qwen4moe_moe_q4k_decode_rows",
            "laiath_qwen4moe_moe_iq4xs_decode_rows",
            "laiath_qwen4moe_moe_q5k_decode_rows",
        ],
        &["laiath_qwen4moe_lm_head_rows_q8_0"],
    ];
    let mut failed = false;
    let mut base: Option<(std::collections::BTreeMap<String, usize>, u64)> = None;
    for m in 2usize..=M {
        let (mut from, mut sub0, mut tot0) = (0u64, 0u64, None);
        verify_once(&w, &gpu, &ids, &tokens, m, &mut || {
            from = trace_len(&trace_path);
            sub0 = laiath_kernels::submit_count();
            tot0 = Some(verify_totals());
        })
        .unwrap_or_else(|e| panic!("verify m={m}: {e}"));
        let counts = trace_counts_since(&trace_path, from);
        let subs = laiath_kernels::submit_count() - sub0;
        let (t0, t1) = (tot0.expect("totals snapshot"), verify_totals());
        let (rowloop, refused) = (t1.rowloop_hits - t0.rowloop_hits, t1.refused - t0.refused);
        let calls: usize = counts.values().sum();
        let (base_counts, base_subs) = base.get_or_insert_with(|| (counts.clone(), subs)).clone();
        let calls_m2: usize = base_counts.values().sum();
        let same = counts == base_counts;
        let mut req_ok = 0usize;
        for group in REQUIRED {
            let ok = group.iter().any(|n| {
                let c = counts.get(*n).copied().unwrap_or(0);
                c > 0 && c == base_counts.get(*n).copied().unwrap_or(0)
            });
            if ok {
                req_ok += 1;
            } else {
                println!("[df2-q4m-launch] required missing m={m} names={group:?}");
            }
        }
        let ple_loop = counts.get("laiath_ple_mix_f32").copied().unwrap_or(0);
        println!(
            "[df2-q4m-launch] m={m} calls={calls} calls_m2={calls_m2} same_names={} required={req_ok}/{} submits={subs} submits_m2={base_subs} rowloop_hits={rowloop} refused={refused}",
            u8::from(same),
            REQUIRED.len()
        );
        if !same {
            failed = true;
            let mut names: Vec<&String> = counts.keys().chain(base_counts.keys()).collect();
            names.sort();
            names.dedup();
            for n in names {
                let (c, c2) = (counts.get(n).copied().unwrap_or(0), base_counts.get(n).copied().unwrap_or(0));
                if c != c2 {
                    println!("[df2-q4m-launch] diff m={m} name={n} count={c} count_m2={c2}");
                }
            }
        }
        if req_ok != REQUIRED.len() || ple_loop != 0 || subs != base_subs || rowloop != 0 || refused != 0 {
            failed = true;
            println!("[df2-q4m-launch] fail m={m} req_ok={req_ok} ple_mix_f32={ple_loop} submits={subs}/{base_subs} rowloop={rowloop} refused={refused}");
        }
    }
    assert!(!failed, "verify launches are not flat across m (see [df2-q4m-launch] lines)");
}

/// Rev 2b positive control for the strict-gate counters (iGPU only; each mode is its own cargo call, knobs are read once
/// per process). One fresh rig + prefill and one `verify_qwen4moe_snap(.., want_logits=false, ..)` of tokens[..8] with 7
/// snaps (fault mode: tokens[..5] with 4 snaps, the widest m that reaches the o_proj sites), totals read before and after.
///   mode knob:  LAIATH_Q4M_VERIFY_FA_DO=0 LAIATH_Q4M_VERIFY_FA_AR=1 -> Ok, `rowloop_hits` rose >= 1, `refused` unchanged.
///   mode fault: LAIATH_Q4M_VERIFY_FA_DO=0 LAIATH_Q4M_VERIFY_FAULT=fa_out_rows,fa_out_rows_bf16in -> Err containing
///               `qwen4moe verify m-row decline on iGPU: op=fa_out_rows`, `refused` rose by exactly 1.
/// Neither env set: the test panics (no vacuous pass).
///
/// Run (needs LAIATH_TEST_GGUF):
///   LAIATH_Q4M_VERIFY_FA_DO=0 LAIATH_Q4M_VERIFY_FA_AR=1 cargo test -p laiath-core --features sycl --release \
///     --test df2_q4m_verify_test -- --ignored --exact --nocapture --test-threads=1 df2_q4m_verify_counters_positive
///   LAIATH_Q4M_VERIFY_FA_DO=0 LAIATH_Q4M_VERIFY_FAULT=fa_out_rows,fa_out_rows_bf16in (same cargo line)
#[laiath_test_macros::laiath_test(
    wl="ALL", suite="none", tier="T3", status="ignored", needs_gpu="inference",
    model="qwen4-35b-a3b", feature="qwen4moe-batched-decode", exe="none", api="none",
    judgment="deterministic-assert",
)]
#[test]
#[ignore] // requires a qwen4moe GGUF (LAIATH_TEST_GGUF) + an integrated GPU + the mode env
fn df2_q4m_verify_counters_positive() {
    use laiath_core::model::forward::qwen4moe_verify_rule::verify_totals;
    let _g = GPU_LOCK.lock().unwrap_or_else(|e| e.into_inner());
    let env = |k: &str| std::env::var(k).unwrap_or_default();
    let knob = env("LAIATH_Q4M_VERIFY_FA_DO") == "0" && env("LAIATH_Q4M_VERIFY_FA_AR") == "1";
    let fault = env("LAIATH_Q4M_VERIFY_FA_DO") == "0" && env("LAIATH_Q4M_VERIFY_FAULT").contains("fa_out_rows");
    assert!(
        knob || fault,
        "set a mode env: knob = LAIATH_Q4M_VERIFY_FA_DO=0 LAIATH_Q4M_VERIFY_FA_AR=1; \
         fault = LAIATH_Q4M_VERIFY_FA_DO=0 LAIATH_Q4M_VERIFY_FAULT=fa_out_rows,fa_out_rows_bf16in"
    );
    let path = std::env::var("LAIATH_TEST_GGUF").expect("LAIATH_TEST_GGUF must name a qwen4moe GGUF");
    let gguf = GgufFile::open(&path).expect("GGUF open");
    let tokenizer = Tokenizer::from_gguf(&gguf).expect("tokenizer");
    let eos = tokenizer.eos_token_id;
    let gpu = GpuDevice::init().expect("GPU init");
    if !laiath_kernels::gpu::q4m_igpu_batch_kernels() {
        println!("SKIP: not an integrated GPU (q4m_igpu_batch_kernels=false)");
        return;
    }
    let mut w = ModelWeights::load(&gguf, &gpu).expect("load");
    w.convert_layers_q8_to_soa(&gpu).expect("convert_layers_q8_to_soa");
    let ids = prompt(&tokenizer);
    let tokens = golden_tokens(&w, &gpu, &ids, eos, M + 1);
    // The o_proj fault sites (`fa_gate_out_verify*`) are reached only through `fa_indexer_verify_mrow`, which takes
    // m 2..=IDX_ATTN_MROW_MAX (5); with FA-DO off at m 6..8 the FA layer runs `fa_indexer_prefill` (WP5.md S6 row),
    // so the fault mode verifies IDX_ATTN_MROW_MAX rows. The knob mode keeps M rows.
    let m = if knob { M } else { laiath_kernels::qwen4moe::IDX_ATTN_MROW_MAX };
    let mut t0 = None;
    let res = verify_once(&w, &gpu, &ids, &tokens, m, &mut || t0 = Some(verify_totals()));
    let (t0, t1) = (t0.expect("totals snapshot"), verify_totals());
    let (rowloop, refused) = (t1.rowloop_hits - t0.rowloop_hits, t1.refused - t0.refused);
    if knob {
        res.unwrap_or_else(|e| panic!("mode knob: verify must return Ok: {e}"));
        assert!(rowloop >= 1, "mode knob: rowloop_hits did not rise (delta {rowloop})");
        assert_eq!(refused, 0, "mode knob: refused changed");
        println!("[df2-q4m-ctl] mode=knob rowloop_hits={rowloop} refused=0");
    } else {
        let text = res.expect_err("mode fault: verify must return Err");
        let marker = "qwen4moe verify m-row decline on iGPU: op=fa_out_rows";
        assert!(text.contains(marker), "mode fault: error text lacks `{marker}`: {text}");
        assert_eq!(refused, 1, "mode fault: refused must rise by exactly 1");
        let op = if text.contains("op=fa_out_rows_bf16in") { "fa_out_rows_bf16in" } else { "fa_out_rows" };
        println!("[df2-q4m-ctl] mode=fault op={op} refused=1");
    }
}
