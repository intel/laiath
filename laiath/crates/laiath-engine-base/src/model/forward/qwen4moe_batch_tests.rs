// Copyright (C) 2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0

//! qwen4moe batch forward equivalence GPU tests (WP-S1q9, Build+ULT row U4).
//!
//! The batched verify (`verify_qwen4moe_batch`, M sessions x n_s rows in one launch per kernel) and the batched draft
//! (`draft_qwen4moe_batch`) are compared bit for bit against the single-session entries run on each session alone
//! (`verify_qwen4moe_snap` with `Qwen4MoeRowSnaps`, `mtp_forward_qwen4moe`): per-row argmax, h rows, MTP head KV rows,
//! the live GDN / conv / PLE states and the PLE histories. The launch counters of one verify forward and one draft
//! step must not depend on M, on the row counts or on the step kind (a serial loop over sessions or rows fails them).
//!
//! The M batch sessions share ONE paged KV backing (and one MTP sub-pool backing), as the engine pool does: the
//! batched forward refuses sessions with private pools. The solo references use `from_session_standalone`.
//!
//! Run (on a GPU box, foreground, under a box lock):
//! `LAIATH_Q4M_GGUF=<first shard> cargo test --release -p laiath-engine-base --features sycl --lib -- --ignored --exact
//!  model::forward::qwen4moe_batch_tests::<name> --nocapture`

use std::sync::{Arc, Mutex};

use laiath_cache::cache::KVCacheCoordinator;
use laiath_cache::memory::BlockPool;
use laiath_cache::radix::RadixTree;
use laiath_cache::{KvCacheBackend, SharedBlockPool};
use laiath_kernels::gpu::{DeviceBuffer, GpuDevice};

use crate::cache::Session;
use crate::model::arch::qwen4moe_mtp::Qwen4MoeMtpHead;
use crate::model::forward::qwen4moe::ple_history_sync;
use crate::model::forward::qwen4moe_mtp::{mtp_forward_qwen4moe, HcIn, MtpNeed};
use crate::model::forward::qwen4moe_prefill::{prefill_qwen4moe, push_keep, HC, QWEN4MOE_GPU_TEST_LOCK};
use crate::model::forward::qwen4moe_verify::{verify_qwen4moe_snap, Qwen4MoeRowSnaps, VerifyOut};
use crate::model::gguf::GgufFile;
use crate::model::mtp_qwen4moe::{
    commit_many, restore_many, Q4mCommitEntry, Q4mHcSrc, Q4mSessPool, Q4mSessState, Q4mShared, Qwen4MoeMtpScratch,
    KV_STRIDE,
};
use crate::model::session_cache::GpuSessionCache;
use crate::model::shared_kv_backing::SharedKvBacking;
use crate::model::weights::ModelWeights;

use super::qwen::phase_state::{clear_extract_layers, set_extract_layers_gpu_bf16};
use super::qwen4moe_batch::{
    verify_qwen4moe_batch, verify_qwen4moe_df2, Df2Capture, Q4mVerifyEntry, Q4mVerifyOut, R_SERVE_MAX,
};
use crate::spec_decode::dspark::alloc_thc_gpu_bf16;
use super::qwen4moe_mtp_batch::{draft_qwen4moe_batch, Q4mDraftEntry, Q4mDraftOut};

const IDX_ROW: usize = laiath_kernels::qwen4exp_indexer::IDX_ROW;
const KPOOL: usize = laiath_kernels::qwen4exp_indexer::KPOOL;

/// Positions of every session (trunk and MTP head).
const CTX: usize = 256;
/// Prompt length of session s is `BASE_LEN + 4 * s` (below 64: one prefill pass, bit-deterministic; a multiple of 4:
/// the indexer pool groups of the verify rows start on a group boundary).
const BASE_LEN: usize = 28;
/// Head positions of the first draft step of session s (multiples of 4; rows below them stay zero in both sides).
const HEAD_POS0: [usize; 5] = [0, 8, 4, 16, 12];

// ---------------------------------------------------------------------------------------------------------------
// Fixture and helpers (copied from the private `mod tests` of qwen4moe_verify.rs / qwen4moe_mtp.rs)
// ---------------------------------------------------------------------------------------------------------------

/// Field order = drop order: the weights go before the device.
struct Fx {
    weights: ModelWeights,
    gpu: GpuDevice,
}

fn fixture() -> Fx {
    let path = std::env::var("LAIATH_Q4M_GGUF").expect("LAIATH_Q4M_GGUF must name the first GGUF shard");
    let gguf = GgufFile::open(&path).expect("open gguf");
    let gpu = GpuDevice::init().expect("GPU init");
    let mut weights = ModelWeights::load(&gguf, &gpu).expect("load weights");
    weights.convert_layers_q8_to_soa(&gpu).expect("convert_layers_q8_to_soa");
    assert!(
        weights.qwen4moe.as_ref().is_some_and(|g| g.mtp.is_some()),
        "MTP head not loaded (LAIATH_NO_MTP set?)"
    );
    Fx { weights, gpu }
}

fn head_of(fx: &Fx) -> &Qwen4MoeMtpHead {
    fx.weights.qwen4moe.as_ref().and_then(|g| g.mtp.as_ref()).expect("MTP head")
}

fn wide_of(fx: &Fx) -> usize {
    HC * fx.weights.hidden_size
}

/// Prompt of session `s`: a repeated block, shifted per session.
fn prompt(s: usize, n: usize) -> Vec<u32> {
    (0..n as u32).map(|i| 1000 + ((i % 16) * 131 + i / 16 + 37 * s as u32) % 5000).collect()
}

fn plen(s: usize) -> usize {
    BASE_LEN + 4 * s
}

fn argmax_of(v: &[f32]) -> usize {
    v.iter().enumerate().max_by(|a, b| a.1.total_cmp(b.1)).map(|(i, _)| i).unwrap()
}

fn rd_f32(b: &DeviceBuffer<f32>) -> Vec<f32> {
    let mut v = vec![0.0f32; b.len()];
    b.copy_to_host(&mut v).expect("readback f32");
    v
}

fn rd_u16(b: &DeviceBuffer<u16>) -> Vec<u16> {
    let mut v = vec![0u16; b.len()];
    b.copy_to_host(&mut v).expect("readback u16");
    v
}

fn assert_bits(tag: &str, a: &[f32], b: &[f32]) {
    assert_eq!(a.len(), b.len(), "{tag}: length {} != {}", a.len(), b.len());
    if let Some(i) = a.iter().zip(b).position(|(x, y)| x.to_bits() != y.to_bits()) {
        panic!("{tag}: first bitwise difference at {i}: {:e} vs {:e} (n={})", a[i], b[i], a.len());
    }
}

fn assert_bits_u16(tag: &str, a: &[u16], b: &[u16]) {
    assert_eq!(a.len(), b.len(), "{tag}: length {} != {}", a.len(), b.len());
    if let Some(i) = a.iter().zip(b).position(|(x, y)| x != y) {
        panic!("{tag}: first difference at {i}: {:#06x} vs {:#06x} (n={})", a[i], b[i], a.len());
    }
}

/// `pos`, PLE histories, every GDN state / conv state and the PLE conv state of two sessions are equal bit for bit.
fn assert_state_eq(tag: &str, a: (&Session, &GpuSessionCache), b: (&Session, &GpuSessionCache)) {
    assert_eq!(a.0.pos, b.0.pos, "{tag}: session.pos");
    assert_eq!(a.0.ple_history, b.0.ple_history, "{tag}: session.ple_history");
    assert_eq!(a.1.ple_history, b.1.ple_history, "{tag}: gc.ple_history");
    assert_eq!(a.1.gdn_states.len(), b.1.gdn_states.len(), "{tag}: GDN layer count");
    for i in 0..a.1.gdn_states.len() {
        assert_bits(&format!("{tag} gdn_states[{i}]"), &rd_f32(&a.1.gdn_states[i]), &rd_f32(&b.1.gdn_states[i]));
        assert_bits(
            &format!("{tag} gdn_conv_states[{i}]"), &rd_f32(&a.1.gdn_conv_states[i]), &rd_f32(&b.1.gdn_conv_states[i]),
        );
    }
    let (pa, pb) = (a.1.ple_conv_state.as_ref(), b.1.ple_conv_state.as_ref());
    assert_eq!(pa.is_some(), pb.is_some(), "{tag}: ple_conv_state presence");
    if let (Some(pa), Some(pb)) = (pa, pb) {
        assert_bits(&format!("{tag} ple_conv_state"), &rd_f32(pa), &rd_f32(pb));
    }
}

// ---------------------------------------------------------------------------------------------------------------
// Shared paged rig (one KV backing + one MTP sub-pool backing for all M batch sessions)
// ---------------------------------------------------------------------------------------------------------------

struct Rig {
    coord: Arc<Mutex<KVCacheCoordinator>>,
    fa: Arc<SharedKvBacking>,
    mtp: Arc<SharedKvBacking>,
}

fn rig(fx: &Fx, max_sessions: usize) -> Rig {
    let w = &fx.weights;
    let n_fa = w.layer_types.iter().filter(|lt| matches!(lt, laiath_cache::LayerType::FullAttention)).count();
    let page = 64usize;
    let kv_stride = w.n_kv_heads * w.head_dim;
    let total = max_sessions * CTX.div_ceil(page) * 2 + 8;
    let shared_fa = Arc::new(SharedBlockPool::new(0, n_fa, total, page, kv_stride));
    let shared_mtp = Arc::new(SharedBlockPool::new(1, 1, total, page, KV_STRIDE));
    let backend = KvCacheBackend::new(shared_fa, Some(shared_mtp), Arc::new(RadixTree::new()));
    let pool = BlockPool::with_blocks(total.max(64), page, page);
    let coord = Arc::new(Mutex::new(KVCacheCoordinator::new(pool, w.layer_types.clone()).with_backend(backend)));
    let fa = Arc::new(
        SharedKvBacking::alloc(&fx.gpu, n_fa, total, page, kv_stride)
            .and_then(|b| b.with_qwen4moe_idx(&fx.gpu))
            .expect("alloc fa backing"),
    );
    let mtp = Arc::new(
        SharedKvBacking::alloc(&fx.gpu, 1, total, page, KV_STRIDE)
            .and_then(|b| b.with_qwen4moe_idx(&fx.gpu))
            .expect("alloc mtp backing"),
    );
    Rig { coord, fa, mtp }
}

fn new_session(fx: &Fx) -> Session {
    let w = &fx.weights;
    Session::new(&w.layer_types, w.n_kv_heads, w.head_dim, CTX, w.config.gdn_geometry())
}

fn new_paged(fx: &Fx, rig: &Rig) -> (Session, GpuSessionCache) {
    let session = new_session(fx);
    let gc = {
        let g = rig.coord.lock().expect("coord poisoned");
        let backend = g.backend().expect("backend");
        GpuSessionCache::from_session_with_paged(
            &session, &fx.weights, &fx.gpu, backend, None, Some(rig.fa.clone()), None, None, Some(rig.mtp.clone()),
            rig.coord.clone(),
        )
        .expect("from_session_with_paged")
    };
    (session, gc)
}

/// Zero the three pools of the MTP sub-pool (rows below a session's head position then compare equal to the solo
/// scratch, which is zeroed too).
fn zero_mtp_pool(b: &SharedKvBacking) {
    b.k[0].copy_from_host(&vec![0u16; b.k[0].len()]).expect("zero k");
    b.v[0].copy_from_host(&vec![0u16; b.v[0].len()]).expect("zero v");
    b.idx[0].copy_from_host(&vec![0u16; b.idx[0].len()]).expect("zero idx");
}

// ---------------------------------------------------------------------------------------------------------------
// The batch side: M sessions prefilled on the shared rig
// ---------------------------------------------------------------------------------------------------------------

struct Batch {
    sess: Vec<Session>,
    gcs: Vec<GpuSessionCache>,
    sts: Vec<Q4mSessState>,
    /// Verify ids per session: `[x0, drafts..]`, `ns[s]` of them.
    ids: Vec<Vec<u32>>,
}

fn make_batch(fx: &Fx, rig: &Rig, pool: &mut Q4mSessPool, ns: &[usize]) -> Batch {
    let mut b = Batch { sess: Vec::new(), gcs: Vec::new(), sts: Vec::new(), ids: Vec::new() };
    for (s, &n) in ns.iter().enumerate() {
        let (mut session, mut gc) = new_paged(fx, rig);
        let p = prompt(s, plen(s));
        gc.ensure_paged_block_capacity_self(p.len() - 1).expect("paged blocks (prompt)");
        let r = prefill_qwen4moe(&fx.weights, &p, &mut session, &fx.gpu, Some(&mut gc), 0).expect("prefill");
        let mut ids = vec![argmax_of(&r.logits) as u32];
        ids.extend((1..n as u32).map(|j| 2000 + 101 * s as u32 + 17 * j));
        gc.ensure_paged_block_capacity_self(p.len() + n - 1).expect("paged blocks (verify)");
        let mut st = pool.acquire().expect("free session state");
        st.kv
            .bind_shared_view(&rig.mtp, gc.mtp_block_table_dev.as_ref().expect("mtp block table"), CTX)
            .expect("bind head KV");
        b.sess.push(session);
        b.gcs.push(gc);
        b.sts.push(st);
        b.ids.push(ids);
    }
    b
}

fn run_verify(fx: &Fx, sh: &mut Q4mShared, b: &mut Batch) -> Q4mVerifyOut {
    let mut entries: Vec<Q4mVerifyEntry<'_>> = b
        .sess
        .iter_mut()
        .zip(b.gcs.iter_mut())
        .zip(b.sts.iter_mut())
        .zip(b.ids.iter())
        .map(|(((session, gc), st), ids)| Q4mVerifyEntry { session, gc, st, ids })
        .collect();
    verify_qwen4moe_batch(&fx.weights, &fx.gpu, &mut entries, sh, false).expect("batched verify")
}

/// Resolve the open lazy verify and apply the pending log rows: the live GDN states are readable afterwards.
fn settle_live(b: &mut Batch) {
    for (st, gc) in b.sts.iter_mut().zip(b.gcs.iter_mut()) {
        st.row_snaps.resolve_open(gc).expect("resolve_open");
        st.row_snaps.materialize(gc).expect("materialize");
    }
}

/// Hand the session states back (settles the GDN handle flips, unbinds the head KV).
fn finish(mut b: Batch, pool: &mut Q4mSessPool) {
    for (mut st, gc) in b.sts.drain(..).zip(b.gcs.iter_mut()) {
        st.release(gc).expect("release session state");
        pool.release(st);
    }
}

fn row_starts(ns: &[usize]) -> Vec<usize> {
    let mut r0 = 0;
    ns.iter().map(|&n| { let s = r0; r0 += n; s }).collect()
}

// ---------------------------------------------------------------------------------------------------------------
// The solo side: one session alone through the single-session entries
// ---------------------------------------------------------------------------------------------------------------

struct Solo {
    session: Session,
    gc: GpuSessionCache,
    snaps: Qwen4MoeRowSnaps,
    out: VerifyOut,
    pre_gc_ple: Vec<u32>,
    pre_sess_ple: Vec<u32>,
    pre_pos: usize,
}

/// Prefill session `s` on its own standalone cache and verify `ids` with row snapshots (`want_hc_rows`), the way the
/// solo MTP loop does (`do_verify`, no-replay arm).
fn solo_verify(fx: &Fx, s: usize, ids: &[u32]) -> Solo {
    solo_verify_with(fx, s, ids, false, None)
}

/// [`solo_verify`] that can also return the host logits rows (`want_logits`) and write the DFlash2 capture of the
/// verify (not of the prefill) to `capture = (target layers, thc base)` from row 0.
fn solo_verify_with(fx: &Fx, s: usize, ids: &[u32], want_logits: bool, capture: Option<(&[usize], *mut u16)>) -> Solo {
    let mut session = new_session(fx);
    let mut gc = GpuSessionCache::from_session_standalone(&session, &fx.weights, &fx.gpu).expect("gpu cache");
    let p = prompt(s, plen(s));
    gc.ensure_paged_block_capacity_self(p.len() - 1).expect("paged blocks (prompt)");
    prefill_qwen4moe(&fx.weights, &p, &mut session, &fx.gpu, Some(&mut gc), 0).expect("solo prefill");
    let n = ids.len();
    let mut snaps = Qwen4MoeRowSnaps::new();
    snaps.ensure(&fx.gpu, &gc, (n - 1).max(1)).expect("snapshot slots");
    gc.flush_gdn_f32_shadow();
    ple_history_sync(&gc.ple_history, &mut session.ple_history);
    let (pre_gc_ple, pre_sess_ple, pre_pos) = (gc.ple_history.clone(), session.ple_history.clone(), session.pos);
    gc.ensure_paged_block_capacity_self(session.pos + n - 1).expect("paged blocks (verify)");
    if let Some((layers, thc)) = capture {
        set_extract_layers_gpu_bf16(layers, thc, 0);
    }
    let out = verify_qwen4moe_snap(&fx.weights, ids, &mut session, &fx.gpu, &mut gc, want_logits, true, Some(&snaps));
    clear_extract_layers();
    let out = out.expect("solo verify");
    Solo { session, gc, snaps, out, pre_gc_ple, pre_sess_ple, pre_pos }
}

/// The solo no-replay rollback to `a` accepted drafts (`do_replay`): slot `a` live, histories rebuilt, `pos` rewound.
/// A full accept (`a + 1 == ids.len()`) resolves the open lazy verify instead.
fn solo_commit(fx: &Fx, so: &mut Solo, ids: &[u32], a: usize, host_bookkeeping: bool) {
    if a + 1 == ids.len() {
        so.snaps.resolve_open(&mut so.gc).expect("solo resolve_open");
        return;
    }
    so.snaps.restore(a, &mut so.gc).expect("solo restore");
    if host_bookkeeping {
        let keep = fx.weights.qwen4moe.as_ref().map_or(0, |g| g.ple_params.ngram_size.saturating_sub(1));
        let (mut gh, mut sh) = (so.pre_gc_ple.clone(), so.pre_sess_ple.clone());
        for &t in &ids[..=a] {
            push_keep(&mut gh, t, keep);
            push_keep(&mut sh, t, keep);
        }
        so.gc.ple_history = gh;
        so.session.ple_history = sh;
        so.session.pos = so.pre_pos + a + 1;
    }
}

fn solo_finish(so: &mut Solo) {
    so.snaps.settle(&mut so.gc).expect("solo settle");
}

// ---------------------------------------------------------------------------------------------------------------
// Test 1: batch_verify_equals_solo
// ---------------------------------------------------------------------------------------------------------------

/// One batched verify of `ns.len()` sessions (`ns[s]` rows, different prompt lengths) against the solo verify of each
/// session alone: argmax and h row of every (session, row), then every live state. Returns (launches, rows).
fn verify_case(fx: &Fx, sh: &mut Q4mShared, ns: &[usize]) -> (u32, u32) {
    let wide = wide_of(fx);
    let rig = rig(fx, ns.len());
    let mut pool = Q4mSessPool::new(&fx.gpu, ns.len()).expect("session pool");
    let mut b = make_batch(fx, &rig, &mut pool, ns);
    let out = run_verify(fx, sh, &mut b);
    let rows: usize = ns.iter().sum();
    assert_eq!(out.rows as usize, rows, "Q4mVerifyOut.rows for {ns:?}");
    assert!(out.launches > 0, "no kernel launch counted for {ns:?}");
    let hs: Vec<Vec<f32>> =
        row_starts(ns).iter().zip(ns).map(|(&r0, &n)| sh.h_rows_host(r0, n).expect("h rows")).collect();
    settle_live(&mut b);
    for s in 0..ns.len() {
        // An n_s = 1 row (an AR row of a round) runs the decode-order chain, as the AR decode step does. The solo
        // 1-row verify takes the prefill-shaped chain instead (`run_chunk` gates every decode-order arm on m >= 2), so
        // its solo reference is row 0 of a 2-row snapshot verify (row t == the AR decode at pos + t), rolled back to
        // that row.
        let n1 = ns[s] == 1;
        let solo_ids: Vec<u32> = if n1 { vec![b.ids[s][0], 2999] } else { b.ids[s].clone() };
        let mut so = solo_verify(fx, s, &solo_ids);
        assert_eq!(out.argmax[s].len(), ns[s], "{ns:?} session {s}: argmax rows");
        assert_eq!(out.argmax[s][..], so.out.argmax[..ns[s]], "{ns:?} session {s}: argmax differs from the solo verify");
        let solo_h = so.out.hc_rows.as_ref().expect("solo hc rows");
        assert_eq!(solo_h.len(), solo_ids.len() * wide);
        for t in 0..ns[s] {
            assert_bits(
                &format!("{ns:?} session {s} h row {t}"), &hs[s][t * wide..(t + 1) * wide], &solo_h[t * wide..(t + 1) * wide],
            );
        }
        if n1 {
            solo_commit(fx, &mut so, &solo_ids, 0, true);
        } else {
            so.snaps.resolve_open(&mut so.gc).expect("solo resolve_open");
        }
        so.snaps.materialize(&mut so.gc).expect("solo materialize");
        assert_state_eq(&format!("{ns:?} session {s}"), (&b.sess[s], &b.gcs[s]), (&so.session, &so.gc));
        solo_finish(&mut so);
    }
    let r = (out.launches, out.rows);
    finish(b, &mut pool);
    println!("verify_case ns={ns:?} rows={} launches={}", r.1, r.0);
    r
}

#[laiath_test_macros::laiath_test(
    wl="ALL", suite="Nightly", tier="T1", status="ignored", needs_gpu="inference",
    model="model-agnostic", feature="qwen4moe-verify", exe="none", api="none",
    judgment="deterministic-assert",
)]
#[test]
#[ignore]
fn batch_verify_equals_solo() {
    let _g = QWEN4MOE_GPU_TEST_LOCK.lock().unwrap_or_else(|e| e.into_inner());
    let fx = fixture();
    let mut sh = Q4mShared::new(&fx.gpu, &fx.weights, CTX).expect("Q4mShared::new");
    let mut cases = 0usize;
    for m in [1usize, 2, 4] {
        for n in [2usize, 3] {
            verify_case(&fx, &mut sh, &vec![n; m]);
            cases += 1;
        }
    }
    // ragged row counts, 9 rows > FA_VERIFY_GLUE_M_MAX is still one launch per kernel
    verify_case(&fx, &mut sh, &[3, 1, 2, 3]);
    cases += 1;
    assert_eq!(cases, 7, "case count");
}

// ---------------------------------------------------------------------------------------------------------------
// Test: mtp_batch_logits_rows_match_argmax (the logits rows a sampled MTP round draws from)
// ---------------------------------------------------------------------------------------------------------------

/// Two sessions with ragged row counts (3 and 2) through `verify_qwen4moe_batch` with logits rows: the device rows a
/// sampled session draws from (`df2_logits_dev`) have, row by row, the returned argmax as their lowest-index maximum.
#[laiath_test_macros::laiath_test(
    wl="ALL", suite="Nightly", tier="T1", status="ignored", needs_gpu="inference",
    model="model-agnostic", feature="qwen4moe-verify", exe="none", api="none",
    judgment="deterministic-assert",
)]
#[test]
#[ignore]
fn mtp_batch_logits_rows_match_argmax() {
    let _g = QWEN4MOE_GPU_TEST_LOCK.lock().unwrap_or_else(|e| e.into_inner());
    let fx = fixture();
    let mut sh = Q4mShared::new(&fx.gpu, &fx.weights, CTX).expect("Q4mShared::new");
    let ns = [3usize, 2];
    let rows: usize = ns.iter().sum();
    let vocab = fx.weights.vocab_size;
    let rig = rig(&fx, ns.len());
    let mut pool = Q4mSessPool::new(&fx.gpu, ns.len()).expect("session pool");
    let mut b = make_batch(&fx, &rig, &mut pool, &ns);
    let out = {
        let mut entries: Vec<Q4mVerifyEntry<'_>> = b
            .sess
            .iter_mut()
            .zip(b.gcs.iter_mut())
            .zip(b.sts.iter_mut())
            .zip(b.ids.iter())
            .map(|(((session, gc), st), ids)| Q4mVerifyEntry { session, gc, st, ids })
            .collect();
        verify_qwen4moe_batch(&fx.weights, &fx.gpu, &mut entries, &mut sh, true).expect("batched verify")
    };
    let lr = out.logits_rows.expect("logits rows were asked for");
    assert_eq!((lr.vocab, lr.rows), (vocab, rows), "logits rows descriptor");
    let dev = sh.df2_logits_dev(0, rows, vocab).expect("device rows");
    assert_eq!(dev, lr.ptr, "device pointer of row 0");
    // The host copy reads the same device rows (from row 0).
    let logits = sh.df2_logits_host(0, rows, vocab).expect("logits rows readback");
    let argmax: Vec<u32> = out.argmax.iter().flatten().copied().collect();
    assert_eq!(argmax.len(), rows, "argmax rows");
    for (r, row) in logits.chunks_exact(vocab).enumerate() {
        let best = (1..vocab).fold(0, |best, i| if row[i] > row[best] { i } else { best });
        assert_eq!(best as u32, argmax[r], "row {r}: argmax of the logits row");
    }
    finish(b, &mut pool);
}

// ---------------------------------------------------------------------------------------------------------------
// Test: verify_df2_mtp_route_capture_logits (the DFlash2 entry on an integrated GPU)
// ---------------------------------------------------------------------------------------------------------------

/// Cosine of two logits rows and their largest absolute difference.
fn row_distance(a: &[f32], b: &[f32]) -> (f64, f32) {
    assert_eq!(a.len(), b.len(), "row length");
    let (mut ab, mut aa, mut bb, mut max_abs) = (0f64, 0f64, 0f64, 0f32);
    for (&x, &y) in a.iter().zip(b) {
        assert!(x.is_finite() && y.is_finite(), "non-finite logit");
        ab += f64::from(x) * f64::from(y);
        aa += f64::from(x) * f64::from(x);
        bb += f64::from(y) * f64::from(y);
        max_abs = max_abs.max((x - y).abs());
    }
    (ab / (aa.sqrt() * bb.sqrt()), max_abs)
}

/// The accepted distance of the m-row entries (a numeric reformulation) from the solo verify.
fn rows_close(a: &[f32], b: &[f32]) -> bool {
    let (cos, max_abs) = row_distance(a, b);
    cos >= 0.9999 || max_abs <= 1e-3
}

fn zeroed_thc(fx: &Fx, n_layers: usize, rows: usize) -> DeviceBuffer<u16> {
    let thc = alloc_thc_gpu_bf16(n_layers, fx.weights.hidden_size, rows, &fx.gpu).expect("thc_gpu alloc");
    thc.copy_from_host(&vec![0u16; thc.len()]).expect("zero thc");
    thc
}

/// Result of one ragged DFlash2 verify from freshly prefilled sessions.
struct Df2Run {
    ids: Vec<Vec<u32>>,
    argmax: Vec<Vec<u32>>,
    /// `[rows, vocab]`, session order.
    logits: Vec<f32>,
    /// Capture rows per session.
    cap: Vec<Vec<u16>>,
}

fn df2_run(fx: &Fx, sh: &mut Q4mShared, ns: &[usize], layers: &[usize]) -> Df2Run {
    let rig = rig(fx, ns.len());
    let mut pool = Q4mSessPool::new(&fx.gpu, ns.len()).expect("session pool");
    let mut b = make_batch(fx, &rig, &mut pool, ns);
    let thc: Vec<DeviceBuffer<u16>> = ns.iter().map(|&n| zeroed_thc(fx, layers.len(), n)).collect();
    // A row the verify does not write cannot compare equal to the previous run's.
    if let Some(l) = sh.df2_logits.as_ref() {
        l.copy_from_host(&vec![f32::NAN; l.len()]).expect("NaN fill");
    }
    let targets: Vec<(*mut u16, usize)> = thc.iter().map(|t| (t.as_mut_ptr(), 0)).collect();
    let capture = Df2Capture { layers, targets: &targets };
    let out = {
        let mut entries: Vec<Q4mVerifyEntry<'_>> = b
            .sess
            .iter_mut()
            .zip(b.gcs.iter_mut())
            .zip(b.sts.iter_mut())
            .zip(b.ids.iter())
            .map(|(((session, gc), st), ids)| Q4mVerifyEntry { session, gc, st, ids })
            .collect();
        verify_qwen4moe_df2(&fx.weights, &fx.gpu, &mut entries, sh, true, Some(&capture)).expect("ragged verify")
    };
    let rows: usize = ns.iter().sum();
    let lr = out.logits_rows.expect("logits rows were asked for");
    assert_eq!((lr.vocab, lr.rows), (fx.weights.vocab_size, rows), "logits rows descriptor");
    let logits = sh.df2_logits_host(0, rows, fx.weights.vocab_size).expect("logits rows readback");
    let cap = thc.iter().map(rd_u16).collect();
    let ids = b.ids.clone();
    finish(b, &mut pool);
    Df2Run { ids, argmax: out.argmax, logits, cap }
}

/// Two sessions (8 and 5 rows) through `verify_qwen4moe_df2` with logits rows and capture on an integrated GPU,
/// against the solo verify of each session from the same state: argmax equal, logits rows within tolerance, capture
/// rows bit equal. Then the same call again from a fresh state: bit-equal results (run to run).
#[laiath_test_macros::laiath_test(
    wl="ALL", suite="Nightly", tier="T1", status="ignored", needs_gpu="inference",
    model="model-agnostic", feature="qwen4moe-verify", exe="none", api="none",
    judgment="deterministic-assert",
)]
#[test]
#[ignore]
fn verify_df2_mtp_route_capture_logits() {
    let _g = QWEN4MOE_GPU_TEST_LOCK.lock().unwrap_or_else(|e| e.into_inner());
    let fx = fixture();
    if !laiath_kernels::gpu::q4m_igpu_batch_kernels() {
        println!("SKIP: not an integrated GPU (q4m_igpu_batch_kernels=false)");
        return;
    }
    let (n_layers, hidden, vocab) = (fx.weights.n_layers, fx.weights.hidden_size, fx.weights.vocab_size);
    let layers = vec![0, 1, n_layers / 2, n_layers - 2];
    let ns = [8usize, 5];
    let r0s = row_starts(&ns);
    let row_w = layers.len() * hidden;
    let mut sh = Q4mShared::with_rows_max(&fx.gpu, &fx.weights, CTX, R_SERVE_MAX).expect("Q4mShared (DFlash2 rows)");

    let run = df2_run(&fx, &mut sh, &ns, &layers);
    for (s, &n) in ns.iter().enumerate() {
        let thc = zeroed_thc(&fx, layers.len(), n);
        let mut so = solo_verify_with(&fx, s, &run.ids[s], true, Some((&layers, thc.as_mut_ptr())));
        assert_eq!(run.argmax[s][..], so.out.argmax[..n], "session {s}: argmax differs from the solo verify");
        let solo_logits = so.out.logits.as_ref().expect("solo logits");
        for t in 0..n {
            let got = &run.logits[(r0s[s] + t) * vocab..(r0s[s] + t + 1) * vocab];
            let want = &solo_logits[t * vocab..(t + 1) * vocab];
            let (cos, max_abs) = row_distance(got, want);
            println!("DF2MTP session {s} row {t} cos={cos:.7} max_abs={max_abs:e}");
            assert!(rows_close(got, want), "session {s} row {t}: logits differ: cos={cos} max_abs={max_abs:e}");
        }
        let solo_cap = rd_u16(&thc);
        assert!(solo_cap.iter().any(|&x| x != 0), "session {s}: the solo capture wrote nothing");
        assert_bits_u16(&format!("session {s} capture rows"), &run.cap[s], &solo_cap);
        so.snaps.resolve_open(&mut so.gc).expect("solo resolve_open");
        solo_finish(&mut so);
    }
    // Positive controls: rows of the two sessions differ, so a row or a scatter of the wrong session cannot pass.
    assert!(!rows_close(&run.logits[..vocab], &run.logits[r0s[1] * vocab..(r0s[1] + 1) * vocab]), "control: logits");
    assert_ne!(run.cap[0][..row_w], run.cap[1][..row_w], "control: capture");

    let again = df2_run(&fx, &mut sh, &ns, &layers);
    assert_eq!(again.ids, run.ids, "R2R: verify ids");
    assert_eq!(again.argmax, run.argmax, "R2R: argmax");
    assert_bits("R2R logits rows", &again.logits, &run.logits);
    for s in 0..ns.len() {
        assert_bits_u16(&format!("R2R session {s} capture rows"), &again.cap[s], &run.cap[s]);
    }
}

// ---------------------------------------------------------------------------------------------------------------
// Test 2 / 5: batch_draft_equals_solo, batch_draft_launch_count_constant
// ---------------------------------------------------------------------------------------------------------------

/// Gather rows `0..end` of a paged pool (`stride` words per row) addressed by `table` into one contiguous buffer.
fn gather_rows(buf: &[u16], table: &[i32], page: usize, stride: usize, end: usize) -> Vec<u16> {
    let mut v = Vec::with_capacity(end * stride);
    for t in 0..end {
        let o = (table[t / page] as usize * page + t % page) * stride;
        v.extend_from_slice(&buf[o..o + stride]);
    }
    v
}

/// K / V rows `0..end`, the raw indexer half of rows `0..end` and the pooled indexer half of the groups complete at
/// `end`, compared bit for bit between the batch session's (gathered) rows and the solo scratch's identity layout.
fn assert_kv_rows_eq(tag: &str, end: usize, batch: (&[u16], &[u16], &[u16]), solo: (&[u16], &[u16], &[u16])) {
    assert_bits_u16(&format!("{tag} K"), batch.0, &solo.0[..end * KV_STRIDE]);
    assert_bits_u16(&format!("{tag} V"), batch.1, &solo.1[..end * KV_STRIDE]);
    for t in 0..end {
        let (b, s) = (&batch.2[t * IDX_ROW..(t + 1) * IDX_ROW], &solo.2[t * IDX_ROW..(t + 1) * IDX_ROW]);
        assert_bits_u16(&format!("{tag} idx raw row {t}"), &b[..IDX_ROW / 2], &s[..IDX_ROW / 2]);
        if t < KPOOL * (end / KPOOL) {
            assert_bits_u16(&format!("{tag} idx pooled row {t}"), &b[IDX_ROW / 2..], &s[IDX_ROW / 2..]);
        }
    }
}

/// Verify M sessions (`ns[s]` rows) to get their h rows, then draft step 1 (ragged catch-up rows = the verify ids at
/// head positions `HEAD_POS0[s]..`) and a chain step (one row per session, the step-1 argmax) through the batched
/// draft. With `solo`, every session's argmax and head KV rows are compared with `mtp_forward_qwen4moe` run on that
/// session alone. Returns the two `Q4mDraftOut`.
fn draft_case(fx: &Fx, sh: &mut Q4mShared, ns: &[usize], solo: bool) -> (Q4mDraftOut, Q4mDraftOut) {
    let (w, head, wide) = (&fx.weights, head_of(fx), wide_of(fx));
    let m = ns.len();
    let rig = rig(fx, m);
    let mut pool = Q4mSessPool::new(&fx.gpu, m).expect("session pool");
    let mut b = make_batch(fx, &rig, &mut pool, ns);
    run_verify(fx, sh, &mut b);
    let r0s = row_starts(ns);
    let hs: Vec<Vec<f32>> = r0s.iter().zip(ns).map(|(&r0, &n)| sh.h_rows_host(r0, n).expect("h rows")).collect();
    zero_mtp_pool(&rig.mtp);
    let pos1: Vec<usize> = (0..m).map(|s| HEAD_POS0[s] + ns[s]).collect();
    for (st, &r0) in b.sts.iter_mut().zip(&r0s) {
        st.hc_src = Q4mHcSrc::Batch(r0);
    }
    let out1 = {
        let mut entries: Vec<Q4mDraftEntry<'_>> = b
            .gcs
            .iter_mut()
            .zip(b.sts.iter_mut())
            .zip(b.ids.iter())
            .zip(HEAD_POS0.iter())
            .map(|(((gc, st), ids), &pos0)| Q4mDraftEntry { gc, st, toks: ids, pos0 })
            .collect();
        draft_qwen4moe_batch(w, head, &fx.gpu, &mut entries, sh).expect("batched draft step 1")
    };
    assert_eq!(out1.rows as usize, ns.iter().sum::<usize>(), "step 1 rows for {ns:?}");
    assert!(out1.launches > 0, "no draft launch counted for {ns:?}");
    let chain: Vec<Vec<u32>> = out1.argmax.iter().map(|&t| vec![t]).collect();
    let out2 = {
        let mut entries: Vec<Q4mDraftEntry<'_>> = b
            .gcs
            .iter_mut()
            .zip(b.sts.iter_mut())
            .zip(chain.iter())
            .zip(pos1.iter())
            .map(|(((gc, st), toks), &pos0)| Q4mDraftEntry { gc, st, toks, pos0 })
            .collect();
        draft_qwen4moe_batch(w, head, &fx.gpu, &mut entries, sh).expect("batched draft chain step")
    };
    assert_eq!(out2.rows as usize, m, "chain step rows for {ns:?}");
    println!(
        "draft_case ns={ns:?} step1 rows={} launches={} chain rows={} launches={} argmax {:?} -> {:?}",
        out1.rows, out1.launches, out2.rows, out2.launches, out1.argmax, out2.argmax
    );

    if solo {
        let bk = (rd_u16(&rig.mtp.k[0]), rd_u16(&rig.mtp.v[0]), rd_u16(&rig.mtp.idx[0]));
        let page = rig.mtp.page_size;
        assert_eq!(rig.mtp.idx_row, IDX_ROW, "MTP sub-pool index row width");
        let mut sc = Qwen4MoeMtpScratch::new(&fx.gpu, w, CTX).expect("solo mtp scratch");
        for s in 0..m {
            let tag = format!("{ns:?} session {s}");
            sc.kv.zero_for_test().expect("zero solo head KV");
            let o1 = mtp_forward_qwen4moe(
                w, head, &mut sc, HcIn::Host(&hs[s]), &b.ids[s], HEAD_POS0[s], MtpNeed::Draft { logits: false }, &fx.gpu,
            )
            .expect("solo draft step 1");
            let a1 = o1.argmax.expect("solo step 1 argmax");
            assert_eq!(out1.argmax[s], a1, "{tag}: step 1 draft argmax differs from solo mtp_forward_qwen4moe");
            let last = unsafe { o1.hc_out.add((ns[s] - 1) * wide) };
            let o2 = mtp_forward_qwen4moe(
                w, head, &mut sc, HcIn::Device(last), &[a1], pos1[s], MtpNeed::Draft { logits: false }, &fx.gpu,
            )
            .expect("solo draft chain step");
            assert_eq!(out2.argmax[s], o2.argmax.expect("solo chain argmax"), "{tag}: chain draft argmax differs from solo");
            // head KV rows 0..pos1 + 1 (rows below HEAD_POS0 are zero on both sides)
            let end = pos1[s] + 1;
            let table = b.gcs[s].mtp_block_table.as_ref().expect("mtp block table");
            let gathered = (
                gather_rows(&bk.0, table, page, KV_STRIDE, end),
                gather_rows(&bk.1, table, page, KV_STRIDE, end),
                gather_rows(&bk.2, table, page, IDX_ROW, end),
            );
            let sv = sc.kv.read_back_for_test().expect("solo head KV");
            assert_kv_rows_eq(&tag, end, (&gathered.0, &gathered.1, &gathered.2), (&sv.0, &sv.1, &sv.2));
        }
    }
    finish(b, &mut pool);
    (out1, out2)
}

#[laiath_test_macros::laiath_test(
    wl="ALL", suite="Nightly", tier="T1", status="ignored", needs_gpu="inference",
    model="model-agnostic", feature="qwen4moe-verify", exe="none", api="none",
    judgment="deterministic-assert",
)]
#[test]
#[ignore]
fn batch_draft_equals_solo() {
    let _g = QWEN4MOE_GPU_TEST_LOCK.lock().unwrap_or_else(|e| e.into_inner());
    let fx = fixture();
    let mut sh = Q4mShared::new(&fx.gpu, &fx.weights, CTX).expect("Q4mShared::new");
    let mut cases = 0usize;
    // [5, 5, 5, 5, 3]: R = 23 rows, so the 4R = 92 hc-stream rows of eh_proj exceed 80 (one KB8 launch).
    for ns in [vec![3usize], vec![2, 3], vec![3, 1, 2, 3], vec![5, 5, 5, 5, 3]] {
        draft_case(&fx, &mut sh, &ns, true);
        cases += 1;
    }
    assert_eq!(cases, 4, "case count");
}

#[laiath_test_macros::laiath_test(
    wl="ALL", suite="Nightly", tier="T1", status="ignored", needs_gpu="inference",
    model="model-agnostic", feature="qwen4moe-verify", exe="none", api="none",
    judgment="deterministic-assert",
)]
#[test]
#[ignore]
fn batch_draft_launch_count_constant() {
    let _g = QWEN4MOE_GPU_TEST_LOCK.lock().unwrap_or_else(|e| e.into_inner());
    let fx = fixture();
    let mut sh = Q4mShared::new(&fx.gpu, &fx.weights, CTX).expect("Q4mShared::new");
    let mut counts: Vec<(String, u32)> = Vec::new();
    // [5, 5, 5, 5, 3]: step 1 R = 23 > 20, so 4R = 92 eh_proj stream rows exceed one 80-row tile; a row-tile loop
    // around the eh_proj launch would count more launches there than at small R.
    for ns in [vec![3usize], vec![3, 2], vec![3, 1, 2, 3], vec![5, 5, 5, 5, 3]] {
        let (o1, o2) = draft_case(&fx, &mut sh, &ns, false);
        counts.push((format!("{ns:?} step 1 (R={})", o1.rows), o1.launches));
        counts.push((format!("{ns:?} chain (R={})", o2.rows), o2.launches));
    }
    println!("draft launches: {counts:?}");
    assert_eq!(counts.len(), 8);
    assert!(counts.iter().any(|(w, _)| w.contains("(R=23)")), "no draft case with 4R > 80");
    let want = counts[0].1;
    for (what, l) in &counts {
        assert_eq!(*l, want, "draft launches of {what} = {l}, but {} = {want}: not constant in M / R / step kind", counts[0].0);
    }
}

// ---------------------------------------------------------------------------------------------------------------
// Test 3: batch_commit_partial_accept
// ---------------------------------------------------------------------------------------------------------------

/// M = 3 sessions of 3 rows verified together, accepted drafts a = 0, 1, 2 (kept rows 1, 2, 3; a = 2 is a full accept).
/// `use_commit_many`: the engine commit (`commit_many`: states, histories and positions); else `restore_many` for the
/// rejecting sessions (states only; the caller owns the histories) and `resolve_open` on the full accept.
fn commit_case(fx: &Fx, sh: &mut Q4mShared, use_commit_many: bool) {
    let accepts = [0usize, 1, 2];
    let ns = [3usize; 3];
    let rig = rig(fx, ns.len());
    let mut pool = Q4mSessPool::new(&fx.gpu, ns.len()).expect("session pool");
    let mut b = make_batch(fx, &rig, &mut pool, &ns);
    let out = run_verify(fx, sh, &mut b);
    assert_eq!(out.rows, 9);
    if use_commit_many {
        let mut entries: Vec<Q4mCommitEntry<'_>> = b
            .sess
            .iter_mut()
            .zip(b.gcs.iter_mut())
            .zip(b.sts.iter_mut())
            .zip(accepts.iter())
            .map(|(((session, gc), st), &a)| Q4mCommitEntry { session, gc, st, a, kept: a + 1 })
            .collect();
        commit_many(&mut entries, sh).expect("commit_many");
    } else {
        let mut items: Vec<(&mut Q4mSessState, &mut GpuSessionCache, usize)> = Vec::new();
        for ((st, gc), &a) in b.sts.iter_mut().zip(b.gcs.iter_mut()).zip(accepts.iter()) {
            if a + 1 == 3 {
                st.row_snaps.resolve_open(gc).expect("resolve_open (full accept)");
            } else {
                items.push((st, gc, a));
            }
        }
        restore_many(&mut items, sh).expect("restore_many");
    }
    for (st, gc) in b.sts.iter_mut().zip(b.gcs.iter_mut()) {
        st.row_snaps.materialize(gc).expect("materialize");
    }
    for (s, &a) in accepts.iter().enumerate() {
        let mut so = solo_verify(fx, s, &b.ids[s]);
        solo_commit(fx, &mut so, &b.ids[s], a, use_commit_many);
        so.snaps.materialize(&mut so.gc).expect("solo materialize");
        let kind = if use_commit_many { "commit_many" } else { "restore_many" };
        assert_state_eq(&format!("{kind} session {s} (a={a})"), (&b.sess[s], &b.gcs[s]), (&so.session, &so.gc));
        solo_finish(&mut so);
    }
    println!("commit_case use_commit_many={use_commit_many} accepts={accepts:?} ok");
    finish(b, &mut pool);
}

#[laiath_test_macros::laiath_test(
    wl="ALL", suite="Nightly", tier="T1", status="ignored", needs_gpu="inference",
    model="model-agnostic", feature="qwen4moe-verify", exe="none", api="none",
    judgment="deterministic-assert",
)]
#[test]
#[ignore]
fn batch_commit_partial_accept() {
    let _g = QWEN4MOE_GPU_TEST_LOCK.lock().unwrap_or_else(|e| e.into_inner());
    let fx = fixture();
    let mut sh = Q4mShared::new(&fx.gpu, &fx.weights, CTX).expect("Q4mShared::new");
    // restore_many: states of the rejecting sessions after the one multi-copy launch (a wrong / missing session in
    // the table would leave that session's conv / PLE state at the verified-all-rows value and differ from the solo).
    commit_case(&fx, &mut sh, false);
    // commit_many: the same plus pos and both PLE histories.
    commit_case(&fx, &mut sh, true);
}

// ---------------------------------------------------------------------------------------------------------------
// Test D32: solo_one_row_snap_verify_equals_batch_row
// ---------------------------------------------------------------------------------------------------------------

/// FA K / V / indexer rows `0..end` of every FA layer of a session (gathered through its block table).
fn fa_rows(gc: &GpuSessionCache, end: usize) -> Vec<(Vec<u16>, Vec<u16>, Vec<u16>)> {
    let bk = gc.fa_backing.as_ref().expect("FA backing");
    let tables = gc.fa_block_tables.as_ref().expect("FA block tables");
    assert_eq!(bk.idx_row, IDX_ROW, "FA backing index row width");
    (0..tables.len())
        .map(|r| {
            (
                gather_rows(&rd_u16(&bk.k[r]), &tables[r], bk.page_size, bk.kv_stride, end),
                gather_rows(&rd_u16(&bk.v[r]), &tables[r], bk.page_size, bk.kv_stride, end),
                gather_rows(&rd_u16(&bk.idx[r]), &tables[r], bk.page_size, IDX_ROW, end),
            )
        })
        .collect()
}

/// One session of `ns` verified as the batch row `ns[s]` (= 1) and, alone, as the solo 1-id snapshot verify, then one
/// draft step from the h row on both sides; the full published state is compared bit for bit (C-SOLO1).
fn solo_one_row_case(fx: &Fx, sh: &mut Q4mShared, ns: &[usize], s: usize) {
    assert_eq!(ns[s], 1, "the compared session is the one-row session");
    let (w, head, wide) = (&fx.weights, head_of(fx), wide_of(fx));
    let tag = format!("{ns:?} session {s}");
    let rig = rig(fx, ns.len());
    let mut pool = Q4mSessPool::new(&fx.gpu, ns.len()).expect("session pool");
    let mut b = make_batch(fx, &rig, &mut pool, ns);
    let out = run_verify(fx, sh, &mut b);
    let r0s = row_starts(ns);
    let hs: Vec<Vec<f32>> = r0s.iter().zip(ns).map(|(&r0, &n)| sh.h_rows_host(r0, n).expect("h rows")).collect();
    // batch draft step (head KV below HEAD_POS0 zero on both sides)
    zero_mtp_pool(&rig.mtp);
    for (st, &r0) in b.sts.iter_mut().zip(&r0s) {
        st.hc_src = Q4mHcSrc::Batch(r0);
    }
    let dout = {
        let mut entries: Vec<Q4mDraftEntry<'_>> = b
            .gcs
            .iter_mut()
            .zip(b.sts.iter_mut())
            .zip(b.ids.iter())
            .zip(HEAD_POS0.iter())
            .map(|(((gc, st), ids), &pos0)| Q4mDraftEntry { gc, st, toks: ids, pos0 })
            .collect();
        draft_qwen4moe_batch(w, head, &fx.gpu, &mut entries, sh).expect("batched draft step")
    };
    let bk = (rd_u16(&rig.mtp.k[0]), rd_u16(&rig.mtp.v[0]), rd_u16(&rig.mtp.idx[0]));
    settle_live(&mut b);

    // solo: the 1-id snapshot verify (m = 1 with snaps)
    let ids = b.ids[s].clone();
    assert_eq!(ids.len(), 1);
    let mut so = solo_verify(fx, s, &ids);
    assert_eq!(out.argmax[s][..], so.out.argmax[..], "{tag}: argmax differs from the solo 1-id snapshot verify");
    let solo_h: Vec<f32> = so.out.hc_rows.clone().expect("solo hc rows");
    assert_eq!(solo_h.len(), wide);
    assert_bits(&format!("{tag} host h row"), &hs[s], &solo_h);
    // the device stream row the carry reads (`decode_end` when b2.dev)
    let dev_row = {
        let pf = so.gc.chunked_scratch.as_ref().and_then(|c| c.qwen4moe_pf.as_ref()).expect("solo verify stream scratch");
        rd_f32(&pf.res)
    };
    assert_bits(&format!("{tag} device stream h row"), &hs[s], &dev_row[..wide]);
    solo_commit(fx, &mut so, &ids, 0, true);
    so.snaps.materialize(&mut so.gc).expect("solo materialize");
    assert_state_eq(&tag, (&b.sess[s], &b.gcs[s]), (&so.session, &so.gc));

    // FA K / V / indexer rows 0..=pos of every FA layer
    let end = so.pre_pos + 1;
    let (bf, sf) = (fa_rows(&b.gcs[s], end), fa_rows(&so.gc, end));
    assert_eq!(bf.len(), sf.len(), "{tag}: FA layer count");
    for (r, (x, y)) in bf.iter().zip(&sf).enumerate() {
        assert_bits_u16(&format!("{tag} FA layer {r} K"), &x.0, &y.0);
        assert_bits_u16(&format!("{tag} FA layer {r} V"), &x.1, &y.1);
        for t in 0..end {
            let (p, q) = (&x.2[t * IDX_ROW..(t + 1) * IDX_ROW], &y.2[t * IDX_ROW..(t + 1) * IDX_ROW]);
            assert_bits_u16(&format!("{tag} FA layer {r} idx raw row {t}"), &p[..IDX_ROW / 2], &q[..IDX_ROW / 2]);
            if t < KPOOL * (end / KPOOL) {
                assert_bits_u16(&format!("{tag} FA layer {r} idx pooled row {t}"), &p[IDX_ROW / 2..], &q[IDX_ROW / 2..]);
            }
        }
    }

    // one draft step from the h row: head argmax and the head KV rows 0..=HEAD_POS0[s]
    let mut sc = Qwen4MoeMtpScratch::new(&fx.gpu, w, CTX).expect("solo mtp scratch");
    sc.kv.zero_for_test().expect("zero solo head KV");
    let o1 = mtp_forward_qwen4moe(
        w, head, &mut sc, HcIn::Host(&solo_h), &ids, HEAD_POS0[s], MtpNeed::Draft { logits: false }, &fx.gpu,
    )
    .expect("solo draft step");
    assert_eq!(dout.argmax[s], o1.argmax.expect("solo draft argmax"), "{tag}: head argmax differs from solo");
    let hend = HEAD_POS0[s] + 1;
    let table = b.gcs[s].mtp_block_table.as_ref().expect("mtp block table");
    let page = rig.mtp.page_size;
    let gathered = (
        gather_rows(&bk.0, table, page, KV_STRIDE, hend),
        gather_rows(&bk.1, table, page, KV_STRIDE, hend),
        gather_rows(&bk.2, table, page, IDX_ROW, hend),
    );
    let sv = sc.kv.read_back_for_test().expect("solo head KV");
    assert_kv_rows_eq(&tag, hend, (&gathered.0, &gathered.1, &gathered.2), (&sv.0, &sv.1, &sv.2));
    solo_finish(&mut so);
    finish(b, &mut pool);
    println!("solo_one_row_case ns={ns:?} session {s} ok");
}

#[laiath_test_macros::laiath_test(
    wl="ALL", suite="Nightly", tier="T1", status="ignored", needs_gpu="inference",
    model="model-agnostic", feature="qwen4moe-verify", exe="none", api="none",
    judgment="deterministic-assert",
)]
#[test]
#[ignore]
fn solo_one_row_snap_verify_equals_batch_row() {
    let _g = QWEN4MOE_GPU_TEST_LOCK.lock().unwrap_or_else(|e| e.into_inner());
    let fx = fixture();
    let mut sh = Q4mShared::new(&fx.gpu, &fx.weights, CTX).expect("Q4mShared::new");
    solo_one_row_case(&fx, &mut sh, &[1], 0);
    solo_one_row_case(&fx, &mut sh, &[3, 1], 1);
}

// ---------------------------------------------------------------------------------------------------------------
// Test 4: batch_launch_count_constant
// ---------------------------------------------------------------------------------------------------------------

#[laiath_test_macros::laiath_test(
    wl="ALL", suite="Nightly", tier="T1", status="ignored", needs_gpu="inference",
    model="model-agnostic", feature="qwen4moe-verify", exe="none", api="none",
    judgment="deterministic-assert",
)]
#[test]
#[ignore]
fn batch_launch_count_constant() {
    let _g = QWEN4MOE_GPU_TEST_LOCK.lock().unwrap_or_else(|e| e.into_inner());
    let fx = fixture();
    let mut sh = Q4mShared::new(&fx.gpu, &fx.weights, CTX).expect("Q4mShared::new");
    let cfgs: [Vec<usize>; 5] = [vec![1], vec![3], vec![3, 3], vec![3, 3, 3, 3], vec![3, 1, 2, 3]];
    let mut counts: Vec<(Vec<usize>, u32, u32)> = Vec::new();
    for ns in &cfgs {
        let rig = rig(&fx, ns.len());
        let mut pool = Q4mSessPool::new(&fx.gpu, ns.len()).expect("session pool");
        let mut b = make_batch(&fx, &rig, &mut pool, ns);
        let out = run_verify(&fx, &mut sh, &mut b);
        println!("launch count ns={ns:?} rows={} launches={}", out.rows, out.launches);
        counts.push((ns.clone(), out.rows, out.launches));
        settle_live(&mut b);
        finish(b, &mut pool);
    }
    assert_eq!(counts.len(), 5);
    let want = counts[0].2;
    assert!(want > 0, "no launch counted");
    for (ns, rows, l) in &counts {
        assert_eq!(
            *l, want,
            "verify launches of ns={ns:?} (R={rows}) = {l}, but ns={:?} = {want}: not one launch per kernel for all rows",
            counts[0].0
        );
    }
}
