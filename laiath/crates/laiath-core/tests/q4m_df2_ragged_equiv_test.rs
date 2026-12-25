// Copyright (C) 2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0

//! WP-S2q3b U1 (runs as WP-BUILD-ULT-S2q U7): the ragged DFlash2 verify host (`verify_qwen4moe_df2`: N sessions of
//! M_s = 1..=8 rows in ONE launch per kernel, capture v2 staging + scatter, logits seam, `commit_many` per tick) against
//! N solo runs of the single-session entries (`verify_qwen4moe_snap` + `q4m_rollback_session`).
//!
//! Tests: `ragged_rounds_match_solo` (RT-S2-3, RT-S2-8, RT-S2D-9), `ragged_launches_independent_of_n` (RT-S2-2),
//! `ragged_logits_rows_match_solo`, `ragged_round_timing` (S2-T budgets, verify leg). WP-S2q5 adds
//! `draft_batched_matches_solo` to THIS file and reuses the fixtures below: [`Fx`] / [`fixture`] (target weights, the
//! drafter weights and its `target_layer_ids`, the GPU), [`Rig`] / [`rig`] (one shared paged KV backing), [`Lane`] /
//! [`make_lane`] (a session prefilled to a start position with its zeroed `thc_gpu`, windowed or absolute), [`Batch`]
//! (N lanes + N `Q4mSessState` with `verify` / `commit`), [`Solo`] (the same N lanes through the single-session
//! entries), [`Plan`] / [`run_case`] (the round tables) and the bit-compare helpers.
//!
//! The ragged side and the solo side prefill the same prompts on separate paged rigs; the prefill is made
//! deterministic (`LAIATH_PREFILL_ONEDNN_DETERMINISTIC`, set once before any prefill) because a prefill of more than
//! 64 tokens is not run-to-run bit-stable by default. An `n_s = 1` row of a round runs the decode-order chain, so its
//! solo reference is row 0 of a 2-row snapshot verify rolled back to that row (d-t39-n1-oracle, as the S1 batch tests).
//!
//! Missing `DFLASH2_TARGET_GGUF` / `DFLASH2_DRAFT_GGUF` panics (no skip, so a skip cannot pass).
//!
//! Run:
//!   DFLASH2_TARGET_GGUF=<qwen4moe gguf> DFLASH2_DRAFT_GGUF=<dflash2 draft gguf> ONEAPI_DEVICE_SELECTOR=level_zero:0 \
//!     cargo test --offline -p laiath-core --features sycl --release --test q4m_df2_ragged_equiv_test -- --ignored \
//!     --exact <test name> --test-threads=1 --nocapture

#![cfg(feature = "sycl")]

use std::sync::{Arc, Mutex, Once};
use std::time::Instant;

use laiath_cache::backend::KvCacheBackend;
use laiath_cache::cache::KVCacheCoordinator;
use laiath_cache::memory::BlockPool;
use laiath_cache::radix::RadixTree;
use laiath_cache::SharedBlockPool;

use laiath_core::cache::Session;
use laiath_core::model::forward::int4::GpuSessionCache;
use laiath_core::model::forward::qwen::phase_state::{clear_extract_layers, set_extract_layers_gpu_bf16};
use laiath_core::model::forward::qwen4moe_batch::{
    verify_qwen4moe_df2, Df2Capture, Q4mVerifyEntry, Q4mVerifyOut, R_SERVE_MAX,
};
use laiath_core::model::forward::qwen4moe_prefill::prefill_qwen4moe;
use laiath_core::model::forward::qwen4moe_verify::{verify_qwen4moe_snap, Qwen4MoeRowSnaps, VerifyOut};
use laiath_core::model::gguf::GgufFile;
use laiath_core::model::mtp_qwen4moe::{
    commit_many, q4m_pre_verify, q4m_rollback_session, Q4mCommitEntry, Q4mPreVerify, Q4mSessPool, Q4mSessState,
    Q4mShared,
};
use laiath_core::model::shared_kv_backing::SharedKvBacking;
use laiath_core::model::weights::ModelWeights;
use laiath_core::model::weights_dflash::DFlashWeights;
use laiath_core::spec_decode::dspark::alloc_thc_gpu_bf16;
use laiath_kernels::gpu::{DeviceBuffer, GpuDevice};

/// Positions per session (trunk).
const MAX_CTX: usize = 768;
const PAGE: usize = 64;
/// Test-local thc window rows: a session whose start is `THC_WINDOW_ROWS + 1` is the windowed one (its `thc_gpu`
/// holds 16 rows and every round writes at local row 0, as `windowed_thc` does); every other session's `thc_gpu` is
/// absolute (round rows land at `slot.start + t`).
const THC_WINDOW_ROWS: usize = 128;
/// Spare rows after `start` in an absolute `thc_gpu` (at most 5 rounds of 8 rows, or the 12 timing rounds of 5 rows).
const THC_SLACK: usize = 96;
/// Second id of the 2-row solo reference of an `n_s = 1` row (its logits are never compared).
const FILLER_ID: u32 = 2999;
/// Starts of the four sessions of the N=3 / N=4 tables: absolute, absolute, windowed (`THC_WINDOW_ROWS + 1`), absolute.
const STARTS4: [usize; 4] = [37, 610, THC_WINDOW_ROWS + 1, 200];

/// One lock: `GpuDevice` drop shuts the device down, so the tests of this file never overlap.
static GPU_LOCK: Mutex<()> = Mutex::new(());

fn env_path(name: &str) -> String {
    let p = std::env::var(name).unwrap_or_else(|_| panic!("{name} must name a GGUF file"));
    assert!(std::path::Path::new(&p).exists(), "{name}={p:?} does not exist");
    p
}

/// Field order = drop order: the drafter and the weights go before the device.
struct Fx {
    draft: DFlashWeights,
    weights: ModelWeights,
    gpu: GpuDevice,
    /// The drafter's `target_layer_ids` (19/23/27/31/35).
    layers: Vec<usize>,
}

fn fixture() -> Fx {
    static ONCE: Once = Once::new();
    // Read once per process, before any prefill.
    ONCE.call_once(|| unsafe { std::env::set_var("LAIATH_PREFILL_ONEDNN_DETERMINISTIC", "1") });
    let target = env_path("DFLASH2_TARGET_GGUF");
    let draft_path = env_path("DFLASH2_DRAFT_GGUF");
    let gpu = GpuDevice::init().expect("GPU init");
    let gguf = GgufFile::open(&target).expect("open target gguf");
    let mut weights = ModelWeights::load(&gguf, &gpu).expect("load target");
    weights.convert_layers_q8_to_soa(&gpu).expect("convert_layers_q8_to_soa");
    let draft = DFlashWeights::load(&draft_path, weights.vocab_size, &gpu).expect("load DFlash2 draft");
    let layers = draft.target_layer_ids.clone();
    assert!(!layers.is_empty() && layers.len() <= 5, "drafter target layers {layers:?}");
    Fx { draft, weights, gpu, layers }
}

fn prompt(seed: usize, n: usize) -> Vec<u32> {
    (0..n as u32).map(|i| 1000 + ((i % 16) * 131 + i / 16 + 37 * seed as u32) % 5000).collect()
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
    unsafe { laiath_kernels::gpu::laiath_gpu_sync() };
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
// Paged rig and lanes
// ---------------------------------------------------------------------------------------------------------------

struct Rig {
    coord: Arc<Mutex<KVCacheCoordinator>>,
    fa: Arc<SharedKvBacking>,
}

/// ONE KV backing + one coordinator shared by every session of the rig (the engine pool shape).
fn rig(fx: &Fx, max_sessions: usize) -> Rig {
    let w = &fx.weights;
    let n_fa = w.layer_types.iter().filter(|lt| matches!(lt, laiath_cache::LayerType::FullAttention)).count();
    let kv_stride = w.n_kv_heads * w.head_dim;
    let total = max_sessions * MAX_CTX.div_ceil(PAGE) * 2 + 8;
    let shared_fa = Arc::new(SharedBlockPool::new(0, n_fa, total, PAGE, kv_stride));
    let backend = KvCacheBackend::new(shared_fa, None, Arc::new(RadixTree::new()));
    let pool = BlockPool::with_blocks(total.max(64), PAGE, PAGE);
    let coord = Arc::new(Mutex::new(KVCacheCoordinator::new(pool, w.layer_types.clone()).with_backend(backend)));
    let fa = {
        let g = coord.lock().expect("coord poisoned");
        let d = &g.backend().expect("backend").shared_fa_pool;
        let a = SharedKvBacking::alloc(&fx.gpu, d.num_layers(), d.total_blocks_per_layer(), d.page_size(), d.kv_stride())
            .expect("alloc fa backing");
        Arc::new(a.with_qwen4moe_idx(&fx.gpu).expect("with_qwen4moe_idx"))
    };
    Rig { coord, fa }
}

/// One session prefilled to `start`, with its own zeroed `thc_gpu` (`[rows, n_extract * hidden]` bf16).
struct Lane {
    session: Session,
    gc: GpuSessionCache,
    thc: DeviceBuffer<u16>,
    windowed: bool,
}

impl Lane {
    /// Row of `thc` the next verify round writes its first row at: `slot.start` (absolute) or 0 (windowed).
    fn thc_row0(&self) -> usize {
        if self.windowed { 0 } else { self.session.pos }
    }
}

/// Prefill the prompt of `start` tokens (seed = `start`) on `rig`; returns the lane and the greedy first token.
fn make_lane(fx: &Fx, rig: &Rig, start: usize) -> (Lane, u32) {
    let w = &fx.weights;
    let windowed = start == THC_WINDOW_ROWS + 1;
    let mut session = Session::new(&w.layer_types, w.n_kv_heads, w.head_dim, MAX_CTX, w.config.gdn_geometry());
    let mut gc = {
        let g = rig.coord.lock().expect("coord poisoned");
        GpuSessionCache::from_session_with_paged(
            &session, w, &fx.gpu, g.backend().expect("backend"), None, Some(rig.fa.clone()), None, None, None,
            rig.coord.clone(),
        )
        .expect("from_session_with_paged")
    };
    let p = prompt(start, start);
    gc.ensure_paged_block_capacity_self(p.len() - 1).expect("paged blocks (prompt)");
    let r = prefill_qwen4moe(w, &p, &mut session, &fx.gpu, Some(&mut gc), 0).expect("prefill");
    assert_eq!(session.pos, start, "prefill position");
    let rows = if windowed { 16 } else { start + THC_SLACK };
    let thc = alloc_thc_gpu_bf16(fx.layers.len(), w.hidden_size, rows, &fx.gpu).expect("thc_gpu alloc");
    thc.copy_from_host(&vec![0u16; thc.len()]).expect("zero thc");
    (Lane { session, gc, thc, windowed }, argmax_of(&r.logits) as u32)
}

// ---------------------------------------------------------------------------------------------------------------
// The ragged side
// ---------------------------------------------------------------------------------------------------------------

struct Batch {
    lanes: Vec<Lane>,
    sts: Vec<Q4mSessState>,
    /// Greedy first token of each lane (the pending token of round 1).
    first: Vec<u32>,
    _rig: Rig,
}

impl Batch {
    fn new(fx: &Fx, pool: &mut Q4mSessPool, starts: &[usize]) -> Self {
        let r = rig(fx, starts.len());
        let (mut lanes, mut sts, mut first) = (Vec::new(), Vec::new(), Vec::new());
        for &s in starts {
            let (l, t) = make_lane(fx, &r, s);
            lanes.push(l);
            first.push(t);
            sts.push(pool.acquire().expect("free session state"));
        }
        Self { lanes, sts, first, _rig: r }
    }

    /// One ragged verify through `verify_qwen4moe_df2`: `ids[i]` is lane `i`'s `[pending, drafts..]`, the entries are
    /// built in `order`; `cap` installs the capture (every lane's own `thc_gpu`).
    fn verify(
        &mut self, fx: &Fx, sh: &mut Q4mShared, ids: &[Vec<u32>], order: &[usize], want_logits: bool, cap: bool,
    ) -> Q4mVerifyOut {
        for (i, l) in self.lanes.iter_mut().enumerate() {
            let need = l.session.pos + ids[i].len() - 1;
            l.gc.ensure_paged_block_capacity_self(need).expect("paged blocks (verify)");
        }
        let targets: Vec<(*mut u16, usize)> =
            order.iter().map(|&i| (self.lanes[i].thc.as_mut_ptr(), self.lanes[i].thc_row0())).collect();
        let mut ls: Vec<Option<&mut Lane>> = self.lanes.iter_mut().map(Some).collect();
        let mut ss: Vec<Option<&mut Q4mSessState>> = self.sts.iter_mut().map(Some).collect();
        let mut entries: Vec<Q4mVerifyEntry<'_>> = Vec::new();
        for &i in order {
            let l = ls[i].take().expect("order names a lane once");
            let st = ss[i].take().expect("order names a lane once");
            entries.push(Q4mVerifyEntry { session: &mut l.session, gc: &mut l.gc, st, ids: &ids[i] });
        }
        let capture = Df2Capture { layers: &fx.layers, targets: &targets };
        verify_qwen4moe_df2(&fx.weights, &fx.gpu, &mut entries, sh, want_logits, cap.then_some(&capture))
            .expect("ragged verify")
    }

    /// `commit_many` once for every lane (`kept[i]` rows stay), then the live GDN states are made readable.
    fn commit(&mut self, sh: &mut Q4mShared, kept: &[usize], materialize: bool) {
        let mut es: Vec<Q4mCommitEntry<'_>> = self
            .lanes
            .iter_mut()
            .zip(self.sts.iter_mut())
            .zip(kept)
            .map(|((l, st), &k)| Q4mCommitEntry { session: &mut l.session, gc: &mut l.gc, st, a: k - 1, kept: k })
            .collect();
        commit_many(&mut es, sh).expect("commit_many");
        if materialize {
            for (l, st) in self.lanes.iter_mut().zip(self.sts.iter_mut()) {
                st.row_snaps.materialize(&mut l.gc).expect("materialize");
            }
        }
    }

    fn finish(mut self, pool: &mut Q4mSessPool) {
        for (mut st, l) in self.sts.drain(..).zip(self.lanes.iter_mut()) {
            st.release(&mut l.gc).expect("release session state");
            pool.release(st);
        }
    }
}

// ---------------------------------------------------------------------------------------------------------------
// The solo side: each lane alone through the single-session entries
// ---------------------------------------------------------------------------------------------------------------

struct Solo {
    lanes: Vec<Lane>,
    snaps: Vec<Qwen4MoeRowSnaps>,
    pre: Vec<Option<Q4mPreVerify>>,
    /// The ids each lane verified last (an `n_s = 1` row verified `[id, FILLER_ID]`).
    last_ids: Vec<Vec<u32>>,
    first: Vec<u32>,
    _rig: Rig,
}

impl Solo {
    fn new(fx: &Fx, starts: &[usize]) -> Self {
        let r = rig(fx, starts.len());
        let (mut lanes, mut first) = (Vec::new(), Vec::new());
        for &s in starts {
            let (l, t) = make_lane(fx, &r, s);
            lanes.push(l);
            first.push(t);
        }
        let n = starts.len();
        Self {
            lanes, snaps: (0..n).map(|_| Qwen4MoeRowSnaps::new()).collect(), pre: (0..n).map(|_| None).collect(),
            last_ids: vec![Vec::new(); n], first, _rig: r,
        }
    }

    /// Verify `ids` of lane `i` with row snapshots and the capture installed at the lane's thc row.
    fn verify(&mut self, fx: &Fx, i: usize, ids: &[u32], cap: bool) -> VerifyOut {
        let ids_s: Vec<u32> = if ids.len() == 1 { vec![ids[0], FILLER_ID] } else { ids.to_vec() };
        let n = ids_s.len();
        let l = &mut self.lanes[i];
        let snaps = &mut self.snaps[i];
        snaps.resolve_open(&mut l.gc).expect("solo resolve_open");
        snaps.ensure(&fx.gpu, &l.gc, (n - 1).max(1)).expect("solo snapshot slots");
        l.gc.flush_gdn_f32_shadow();
        self.pre[i] = Some(q4m_pre_verify(&l.gc, &mut l.session));
        l.gc.ensure_paged_block_capacity_self(l.session.pos + n - 1).expect("paged blocks (solo verify)");
        if cap {
            set_extract_layers_gpu_bf16(&fx.layers, l.thc.as_mut_ptr(), if l.windowed { 0 } else { l.session.pos });
        }
        let r = verify_qwen4moe_snap(&fx.weights, &ids_s, &mut l.session, &fx.gpu, &mut l.gc, true, false, Some(&*snaps));
        clear_extract_layers();
        self.last_ids[i] = ids_s;
        r.expect("solo verify")
    }

    /// The solo no-replay commit keeping `kept` rows of the last verify, then the live states are made readable.
    fn commit(&mut self, fx: &Fx, i: usize, kept: usize) {
        let ids_s = self.last_ids[i].clone();
        let l = &mut self.lanes[i];
        let snaps = &mut self.snaps[i];
        if kept == ids_s.len() {
            snaps.resolve_open(&mut l.gc).expect("solo resolve_open (full accept)");
        } else {
            let pre = self.pre[i].as_ref().expect("a verify ran");
            q4m_rollback_session(&fx.weights, snaps, &mut l.gc, &mut l.session, pre, &ids_s[..kept]).expect("solo rollback");
        }
        snaps.materialize(&mut l.gc).expect("solo materialize");
    }

    fn finish(mut self) {
        for (snaps, l) in self.snaps.iter_mut().zip(self.lanes.iter_mut()) {
            snaps.settle(&mut l.gc).expect("solo settle");
        }
    }
}

// ---------------------------------------------------------------------------------------------------------------
// Round tables
// ---------------------------------------------------------------------------------------------------------------

/// One round: `ns[i]` rows of lane `i`, `kept[i]` rows kept after it, entries built in `order`.
struct Plan {
    ns: Vec<usize>,
    kept: Vec<usize>,
    order: Vec<usize>,
}

fn plan(ns: &[usize], kept: &[usize], order: &[usize]) -> Plan {
    assert!(ns.len() == kept.len() && ns.len() == order.len(), "plan lengths");
    assert!(ns.iter().zip(kept).all(|(&n, &k)| (1..=n).contains(&k)), "kept within n_s: {ns:?} {kept:?}");
    Plan { ns: ns.to_vec(), kept: kept.to_vec(), order: order.to_vec() }
}

/// Restores `LAIATH_DFLASH2_CAPTURE` when dropped (also on a panic).
struct CaptureEnv(Option<String>);

impl CaptureEnv {
    fn set(value: &str) -> Self {
        let old = std::env::var("LAIATH_DFLASH2_CAPTURE").ok();
        unsafe { std::env::set_var("LAIATH_DFLASH2_CAPTURE", value) };
        Self(old)
    }
}

impl Drop for CaptureEnv {
    fn drop(&mut self) {
        unsafe {
            match &self.0 {
                Some(v) => std::env::set_var("LAIATH_DFLASH2_CAPTURE", v),
                None => std::env::remove_var("LAIATH_DFLASH2_CAPTURE"),
            }
        }
    }
}

/// Run the round tables `plans` on the ragged side and on N solo lanes with the same prompts and ids; after every round
/// compare argmax, the thc rows, the logits rows (when `want_logits`) and, after the commit, the GDN / conv / PLE state
/// and histories. Returns the `launches` of each round.
fn run_case(fx: &Fx, sh: &mut Q4mShared, tag: &str, starts: &[usize], plans: &[Plan], want_logits: bool) -> Vec<u32> {
    let n_sess = starts.len();
    let hidden = fx.weights.hidden_size;
    let vocab = fx.weights.vocab_size;
    let row_w = fx.layers.len() * hidden;
    let mut pool = Q4mSessPool::new(&fx.gpu, n_sess.max(1)).expect("session pool");
    let mut b = Batch::new(fx, &mut pool, starts);
    let mut so = Solo::new(fx, starts);
    assert_eq!(b.first, so.first, "{tag}: the two prefills differ (first tokens)");
    let mut pending = b.first.clone();
    let mut launches = Vec::new();
    for (round, p) in plans.iter().enumerate() {
        assert_eq!(p.ns.len(), n_sess, "{tag} round {round}: plan size");
        let ids: Vec<Vec<u32>> = (0..n_sess)
            .map(|i| {
                let mut v = vec![pending[i]];
                v.extend((1..p.ns[i] as u32).map(|j| 2000 + 101 * i as u32 + 17 * j + 1000 * round as u32));
                v
            })
            .collect();
        let rtag = format!("{tag} round {round} ns={:?} kept={:?} order={:?}", p.ns, p.kept, p.order);
        // Row start of each lane in entry order, and the thc row the round writes at.
        let mut row0 = vec![0usize; n_sess];
        let mut acc = 0;
        for &i in &p.order {
            row0[i] = acc;
            acc += p.ns[i];
        }
        let thc_row0: Vec<usize> = b.lanes.iter().map(|l| l.thc_row0()).collect();

        let out = b.verify(fx, sh, &ids, &p.order, want_logits, true);
        assert_eq!(out.rows as usize, acc, "{rtag}: Q4mVerifyOut.rows");
        assert!(out.launches > 0, "{rtag}: no kernel launch counted");
        launches.push(out.launches);
        // Round-order sanity of the result: argmax rows per entry.
        for (k, &i) in p.order.iter().enumerate() {
            assert_eq!(out.argmax[k].len(), p.ns[i], "{rtag}: argmax rows of lane {i}");
        }
        if want_logits {
            let lr = out.logits_rows.expect("logits rows were asked for");
            assert_eq!((lr.vocab, lr.rows), (vocab, acc), "{rtag}: logits rows descriptor");
        } else {
            assert!(out.logits_rows.is_none(), "{rtag}: logits rows present without want_logits (DA-4)");
        }

        let thc_b: Vec<Vec<u16>> = b.lanes.iter().map(|l| rd_u16(&l.thc)).collect();
        let mut first_rows: Vec<Vec<u16>> = Vec::new();
        for (k, &i) in p.order.iter().enumerate() {
            let n = p.ns[i];
            let sv = so.verify(fx, i, &ids[i], true);
            assert_eq!(out.argmax[k][..], sv.argmax[..n], "{rtag}: lane {i} argmax differs from the solo verify");
            if want_logits {
                let got = sh.df2_logits_host(row0[i], n, vocab).expect("logits rows readback");
                let solo = sv.logits.as_ref().expect("solo logits");
                assert_bits(&format!("{rtag}: lane {i} logits rows"), &got, &solo[..n * vocab]);
            }
            // thc rows of the round: [thc_row0, thc_row0 + n) of the lane's buffer, bit equal to the solo capture.
            let thc_s = rd_u16(&so.lanes[i].thc);
            let (lo, hi) = (thc_row0[i] * row_w, (thc_row0[i] + n) * row_w);
            let got = &thc_b[i][lo..hi];
            assert!(got.iter().any(|&x| x != 0), "{rtag}: lane {i} thc rows are all zero (the scatter wrote nothing)");
            assert_bits_u16(&format!("{rtag}: lane {i} thc rows"), got, &thc_s[lo..hi]);
            first_rows.push(got[..row_w].to_vec());
        }
        // Positive control of the thc compare: two sessions' first rows differ, so a scatter into the wrong
        // session's buffer could not equal its solo rows.
        if first_rows.len() > 1 {
            assert_ne!(first_rows[0], first_rows[1], "{rtag}: control: two sessions captured identical rows");
        }

        // Commit both sides, then compare the live state.
        b.commit(sh, &p.kept, true);
        for i in 0..n_sess {
            so.commit(fx, i, p.kept[i]);
        }
        for i in 0..n_sess {
            assert_state_eq(&format!("{rtag}: lane {i}"), (&b.lanes[i].session, &b.lanes[i].gc), (&so.lanes[i].session, &so.lanes[i].gc));
        }
        if n_sess > 1 && round == 0 {
            // Positive control of the state compare: another session's GDN state is not this one's.
            let (x, y) = (rd_f32(&b.lanes[0].gc.gdn_states[0]), rd_f32(&so.lanes[1].gc.gdn_states[0]));
            assert!(x.iter().zip(&y).any(|(p, q)| p.to_bits() != q.to_bits()), "{rtag}: control: states of two sessions are equal");
        }
        // The next pending token: the greedy successor of the last kept row.
        for (k, &i) in p.order.iter().enumerate() {
            pending[i] = out.argmax[k][p.kept[i] - 1];
        }
        println!("{rtag}: ok launches={}", out.launches);
    }
    b.finish(&mut pool);
    so.finish();
    launches
}

// ---------------------------------------------------------------------------------------------------------------
// Tests
// ---------------------------------------------------------------------------------------------------------------

fn shared(fx: &Fx) -> Q4mShared {
    Q4mShared::with_rows_max(&fx.gpu, &fx.weights, MAX_CTX, R_SERVE_MAX).expect("Q4mShared::with_rows_max(R_SERVE_MAX)")
}

#[laiath_test_macros::laiath_test(
    wl="ALL", suite="none", tier="T3", status="ignored", needs_gpu="inference",
    model="qwen4-35b-a3b", feature="M5-spec-decode,dflash2-batch", exe="none", api="none",
    judgment="deterministic-assert",
)]
#[test]
#[ignore] // requires DFLASH2_TARGET_GGUF (qwen4moe) + DFLASH2_DRAFT_GGUF + a real GPU
fn ragged_rounds_match_solo() {
    let _g = GPU_LOCK.lock().unwrap_or_else(|e| e.into_inner());
    let fx = fixture();
    let mut sh = shared(&fx);
    // The staging buffer is part of `bytes()` (RT-S2D-4): 5 x 32 x 2048 x 2 B = 655,360 B at least.
    assert!(sh.bytes() >= 5 * R_SERVE_MAX * fx.weights.hidden_size * 2, "Q4mShared::bytes() {} misses the staging", sh.bytes());

    // N=3 {A abs 37, B abs 610, C windowed 129}: three consecutive rounds (RT-S2-3).
    //   round 1: M_s {1, 8, 5}, kept {1, M_s, partial 3}
    //   round 2: A's M_s 1 -> 6, kept {2, 5, 5}
    //   round 3: entry order permuted (2, 0, 1), M_s {3, 4, 7}, kept {3, 1, 4}
    let s3 = &STARTS4[..3];
    let n3 = [
        plan(&[1, 8, 5], &[1, 8, 3], &[0, 1, 2]),
        plan(&[6, 8, 5], &[2, 5, 5], &[0, 1, 2]),
        plan(&[3, 4, 7], &[3, 1, 4], &[2, 0, 1]),
    ];
    run_case(&fx, &mut sh, "N=3", s3, &n3, true);

    // t439 RT-S2D-9: round 1 of the N=3 table once more with the `mean` tap stage (thc rows vs solo at the same value).
    {
        let _env = CaptureEnv::set("mean");
        run_case(&fx, &mut sh, "N=3 capture=mean", s3, &n3[..1], false);
    }
    {
        let _env = CaptureEnv::set("s0");
        run_case(&fx, &mut sh, "N=3 capture=s0", s3, &n3[..1], false);
    }

    // N=4 {8, 8, 2, 3}, then a second round with a permuted order.
    let n4 = [
        plan(&[8, 8, 2, 3], &[8, 3, 2, 1], &[0, 1, 2, 3]),
        plan(&[8, 1, 6, 8], &[1, 1, 6, 5], &[3, 1, 0, 2]),
    ];
    run_case(&fx, &mut sh, "N=4", &STARTS4, &n4, true);

    // RT-S2-8: N=1 {1}, N=1 {8}, N=4 {1, 1, 1, 1}.
    run_case(&fx, &mut sh, "N=1 {1}", &STARTS4[..1], &[plan(&[1], &[1], &[0])], true);
    run_case(&fx, &mut sh, "N=1 {8}", &STARTS4[..1], &[plan(&[8], &[5], &[0])], true);
    run_case(&fx, &mut sh, "N=4 {1,1,1,1}", &STARTS4, &[plan(&[1, 1, 1, 1], &[1, 1, 1, 1], &[0, 1, 2, 3])], true);
}

#[laiath_test_macros::laiath_test(
    wl="ALL", suite="none", tier="T3", status="ignored", needs_gpu="inference",
    model="qwen4-35b-a3b", feature="M5-spec-decode,dflash2-batch", exe="none", api="none",
    judgment="deterministic-assert",
)]
#[test]
#[ignore] // requires DFLASH2_TARGET_GGUF (qwen4moe) + DFLASH2_DRAFT_GGUF + a real GPU
fn ragged_launches_independent_of_n() {
    let _g = GPU_LOCK.lock().unwrap_or_else(|e| e.into_inner());
    let fx = fixture();
    let mut sh = shared(&fx);
    // Prompts below 64 tokens: the launch count does not depend on the position.
    let starts = [37usize, 41, 45, 49];
    let cfgs: [&[usize]; 5] = [&[4], &[1], &[1, 5, 8], &[8, 8, 2, 3], &[1, 1, 1, 1]];
    let mut counts: Vec<(usize, usize, u32)> = Vec::new();
    for ns in cfgs {
        let mut pool = Q4mSessPool::new(&fx.gpu, ns.len()).expect("pool");
        let mut b = Batch::new(&fx, &mut pool, &starts[..ns.len()]);
        let ids: Vec<Vec<u32>> = ns
            .iter()
            .enumerate()
            .map(|(i, &n)| {
                let mut v = vec![b.first[i]];
                v.extend((1..n as u32).map(|j| 2000 + 101 * i as u32 + 17 * j));
                v
            })
            .collect();
        let order: Vec<usize> = (0..ns.len()).collect();
        let out = b.verify(&fx, &mut sh, &ids, &order, false, true);
        let r: usize = ns.iter().sum();
        assert_eq!(out.rows as usize, r, "rows of {ns:?}");
        println!("DF2B-LAUNCHES n={} r={} launches={}", ns.len(), r, out.launches);
        counts.push((ns.len(), r, out.launches));
        b.commit(&mut sh, &vec![1; ns.len()], false);
        b.finish(&mut pool);
    }
    let want = counts[0].2;
    assert!(want > 0, "no launches counted");
    for (n, r, l) in &counts {
        assert_eq!(*l, want, "launches at n={n} r={r} = {l}, but at n=1 r=4 = {want}: not independent of N / R (RT-S2-2)");
    }
    // Positive control: a serial loop over sessions (two N=1 verifies) counts twice the launches of one round, so the
    // equality above fails for such a host.
    let mut serial = 0u32;
    for i in 0..2 {
        let mut pool = Q4mSessPool::new(&fx.gpu, 1).expect("pool");
        let mut b = Batch::new(&fx, &mut pool, &starts[i..i + 1]);
        let ids = vec![vec![b.first[0], 2001, 2002, 2003]];
        serial += b.verify(&fx, &mut sh, &ids, &[0], false, true).launches;
        b.commit(&mut sh, &[1], false);
        b.finish(&mut pool);
    }
    assert_eq!(serial, 2 * want, "control: two serial N=1 verifies");
    assert_ne!(serial, want, "control: the serial count equals the batched count (the check could not fail)");
}

#[laiath_test_macros::laiath_test(
    wl="ALL", suite="none", tier="T3", status="ignored", needs_gpu="inference",
    model="qwen4-35b-a3b", feature="M5-spec-decode,dflash2-batch", exe="none", api="none",
    judgment="deterministic-assert",
)]
#[test]
#[ignore] // requires DFLASH2_TARGET_GGUF (qwen4moe) + DFLASH2_DRAFT_GGUF + a real GPU
fn ragged_logits_rows_match_solo() {
    let _g = GPU_LOCK.lock().unwrap_or_else(|e| e.into_inner());
    let fx = fixture();
    let mut sh = shared(&fx);
    let vocab = fx.weights.vocab_size;
    // Logits rows of a ragged round (`want_logits`) equal the solo verify's logits rows, row `sess_row0[s] + t`.
    run_case(&fx, &mut sh, "logits N=3", &STARTS4[..3], &[plan(&[3, 8, 5], &[3, 2, 1], &[1, 2, 0])], true);

    // The logits switch: a want_logits round names the buffer and its row argmax equals the head's argmax rows; a
    // greedy round (want_logits false) carries no logits rows and yields the same argmax (DA-4).
    let starts = [37usize, 41];
    let mut pool = Q4mSessPool::new(&fx.gpu, 4).expect("pool");
    let mut ws = Batch::new(&fx, &mut pool, &starts);
    let mut gr = Batch::new(&fx, &mut pool, &starts);
    let mk = |b: &Batch| -> Vec<Vec<u32>> { (0..2).map(|i| vec![b.first[i], 2001 + i as u32, 2002, 2003]).collect() };
    let (ids1, ids2) = (mk(&ws), mk(&gr));
    let o1 = ws.verify(&fx, &mut sh, &ids1, &[0, 1], true, false);
    let lr = o1.logits_rows.expect("want_logits names the buffer");
    assert_eq!((lr.vocab, lr.rows), (vocab, 8), "logits descriptor");
    for r in 0..8 {
        let row = sh.df2_logits_host(r, 1, vocab).expect("row readback");
        let (s, t) = (r / 4, r % 4);
        assert_eq!(argmax_of(&row) as u32, o1.argmax[s][t], "argmax of logits row {r} vs the head argmax");
    }
    let o2 = gr.verify(&fx, &mut sh, &ids2, &[0, 1], false, false);
    assert!(o2.logits_rows.is_none(), "greedy round carries logits rows");
    assert_eq!(o1.argmax, o2.argmax, "argmax with and without logits");
    ws.commit(&mut sh, &[1, 1], false);
    gr.commit(&mut sh, &[1, 1], false);
    ws.finish(&mut pool);
    gr.finish(&mut pool);
}

/// d-rebase-rule9-knobs reviewer check: per-session solo-vs-ragged logits rows bitwise at session widths 1, 2, 5, 8 and
/// round totals R in {2, 3, 5, 6, 10, 11, 32}, across the MoE `*_rrow` delegation bounds (R <= R_SOLO runs the solo
/// rows entries: iq4 3, q4k 5, q5k 10; above them the R-row kernels). The rows must be bit-equal with no knob env set:
/// the drafter load requested the exact verify kernels (`Q4M-EXACT-VERIFY` line).
#[laiath_test_macros::laiath_test(
    wl="ALL", suite="none", tier="T3", status="ignored", needs_gpu="inference",
    model="qwen4-35b-a3b", feature="M5-spec-decode,dflash2-batch", exe="none", api="none",
    judgment="deterministic-assert",
)]
#[test]
#[ignore] // requires DFLASH2_TARGET_GGUF (qwen4moe) + DFLASH2_DRAFT_GGUF + a real GPU
fn ragged_logits_delegation_bounds() {
    let _g = GPU_LOCK.lock().unwrap_or_else(|e| e.into_inner());
    let fx = fixture();
    let mut sh = shared(&fx);
    let cases: [(&str, &[usize], &[usize]); 9] = [
        ("R=2 {2}", &[2], &[2]),
        ("R=2 {1,1}", &[1, 1], &[1, 1]),
        ("R=3 {1,2}", &[1, 2], &[1, 2]),
        ("R=5 {5}", &[5], &[5]),
        ("R=6 {1,5}", &[1, 5], &[1, 5]),
        ("R=10 {5,5}", &[5, 5], &[5, 5]),
        ("R=10 {2,8}", &[2, 8], &[2, 8]),
        ("R=11 {1,2,8}", &[1, 2, 8], &[1, 2, 8]),
        ("R=32 {8,8,8,8}", &[8, 8, 8, 8], &[8, 8, 8, 8]),
    ];
    for (tag, ns, kept) in cases {
        let order: Vec<usize> = (0..ns.len()).collect();
        run_case(&fx, &mut sh, tag, &STARTS4[..ns.len()], &[plan(ns, kept, &order)], true);
        println!("DF2B-BOUNDS {tag} logits rows bit-equal to solo");
    }
}

fn median(v: &mut Vec<f64>) -> f64 {
    v.sort_by(|a, b| a.total_cmp(b));
    v[v.len() / 2]
}

#[laiath_test_macros::laiath_test(
    wl="ALL", suite="none", tier="T3", status="ignored", needs_gpu="inference",
    model="qwen4-35b-a3b", feature="M5-spec-decode,dflash2-batch", exe="none", api="none",
    judgment="deterministic-assert",
)]
#[test]
#[ignore] // requires DFLASH2_TARGET_GGUF (qwen4moe) + DFLASH2_DRAFT_GGUF + a real GPU
fn ragged_round_timing() {
    let _g = GPU_LOCK.lock().unwrap_or_else(|e| e.into_inner());
    let fx = fixture();
    let mut sh = shared(&fx);
    // Gate (d-df2-t463-s2b-budget-treatment): rule (a) at round level, the ragged verify leg never slower than the N
    // solo verifies of the same lanes and ids measured in this run, within the 5 % noise band
    // (d-df2-t460-delegated-rows-noise). The S2-T round budgets (ms, M_s 5 fixed) are design targets: printed as
    // report-only `budget_ms= budget_ok=`, not asserted. The round here is the verify leg (verify + capture + commit +
    // sync); the batched draft leg of the budget is added by WP-S2q5 (`draft_ms` is 0 until then).
    const NOISE_BAND: f64 = 1.05;
    let mut bad = Vec::new();
    for (n, budget) in [(1usize, 17.8f64), (2, 31.5), (4, 59.0)] {
        let starts = [37usize, 41, 45, 49];
        // The solo reference: the same lanes through `verify_qwen4moe_snap` (capture installed), m = 5, full accept;
        // per round the sum of the N solo verify times (each synced), median of rounds 2..12.
        let solo_ms = {
            let mut so = Solo::new(&fx, &starts[..n]);
            let mut pending = so.first.clone();
            let mut per_round = Vec::new();
            for round in 0..12 {
                let mut sum = 0.0;
                for i in 0..n {
                    let mut ids = vec![pending[i]];
                    ids.extend((1..5u32).map(|j| 2000 + 101 * i as u32 + 17 * j + 100 * round as u32));
                    let t0 = Instant::now();
                    let sv = so.verify(&fx, i, &ids, true);
                    fx.gpu.sync();
                    sum += t0.elapsed().as_secs_f64() * 1e3;
                    so.commit(&fx, i, 5);
                    pending[i] = sv.argmax[4];
                }
                if round >= 2 {
                    per_round.push(sum);
                }
            }
            so.finish();
            median(&mut per_round)
        };
        let mut pool = Q4mSessPool::new(&fx.gpu, n).expect("pool");
        let mut b = Batch::new(&fx, &mut pool, &starts[..n]);
        let order: Vec<usize> = (0..n).collect();
        let mut pending = b.first.clone();
        let (mut verify_ms, mut round_ms) = (Vec::new(), Vec::new());
        for round in 0..12 {
            let ids: Vec<Vec<u32>> = (0..n)
                .map(|i| {
                    let mut v = vec![pending[i]];
                    v.extend((1..5u32).map(|j| 2000 + 101 * i as u32 + 17 * j + 100 * round as u32));
                    v
                })
                .collect();
            let t0 = Instant::now();
            let out = b.verify(&fx, &mut sh, &ids, &order, false, true);
            fx.gpu.sync();
            let t1 = Instant::now();
            // Full accept of every row: the lazy verify resolves on the host (the next round continues from it).
            b.commit(&mut sh, &vec![5; n], false);
            fx.gpu.sync();
            let t2 = Instant::now();
            for i in 0..n {
                pending[i] = out.argmax[i][4];
            }
            if round >= 2 {
                verify_ms.push((t1 - t0).as_secs_f64() * 1e3);
                round_ms.push((t2 - t0).as_secs_f64() * 1e3);
            }
        }
        let (v, r) = (median(&mut verify_ms), median(&mut round_ms));
        let rule_a = solo_ms * NOISE_BAND;
        let ok = v <= rule_a;
        println!("DF2B-ROUND n={n} m=5 verify_ms={v:.2} draft_ms=0.00 round_ms={r:.2} solo_verify_ms={solo_ms:.2} \
                  rule_a_ms={rule_a:.2} budget_ms={budget:.1} budget_ok={} (report-only, design target) ok={}",
                 (r <= budget) as u8, ok as u8);
        b.finish(&mut pool);
        if !ok {
            bad.push(format!("n={n}: ragged verify {v:.2} ms > {NOISE_BAND} x solo {solo_ms:.2} ms"));
        }
    }
    assert!(bad.is_empty(), "rule (a) at round level missed: {bad:?}");
}

// ---------------------------------------------------------------------------------------------------------------
// WP-S2q5: the batched qwen4moe draft (block-causal, per-session head rows) against the solo draft step
// ---------------------------------------------------------------------------------------------------------------

/// Deterministic bf16 thc rows (distinct per session `seed`), so the ctx the drafter reads differs across sessions.
fn synthetic_thc(fx: &Fx, start: usize, seed: u64) -> DeviceBuffer<u16> {
    let rows = start + THC_SLACK;
    let thc = alloc_thc_gpu_bf16(fx.layers.len(), fx.weights.hidden_size, rows, &fx.gpu).expect("thc_gpu alloc");
    let mut x = 0x9E37_79B9_7F4A_7C15u64 ^ seed.wrapping_mul(0xD1B5_4A32_D192_ED03);
    let host: Vec<u16> = (0..thc.len())
        .map(|_| {
            x ^= x << 13;
            x ^= x >> 7;
            x ^= x << 17;
            let f = ((x % 2001) as f32 - 1000.0) / 2000.0;
            (f.to_bits() >> 16) as u16
        })
        .collect();
    thc.copy_from_host(&host).expect("h2d thc");
    thc
}

#[laiath_test_macros::laiath_test(
    wl="ALL", suite="none", tier="T3", status="ignored", needs_gpu="inference",
    model="qwen4-35b-a3b", feature="M5-spec-decode,dflash2-batch", exe="none", api="none",
    judgment="deterministic-assert",
)]
#[test]
#[ignore] // requires DFLASH2_TARGET_GGUF (qwen4moe) + DFLASH2_DRAFT_GGUF + a real GPU
fn draft_batched_matches_solo() {
    use laiath_core::model::drafts::dflash::{DFlashCtxCache, DFlashRoundScratch};
    use laiath_core::spec_decode::dflash2::{
        dflash2_draft_step, dflash2_draft_step_batched_widths, DFlash2Phase, DFlash2RoundCtx, DFlash2SessionScratch,
        DFlash2SharedScratch, DFlash2SlotState,
    };
    let _g = GPU_LOCK.lock().unwrap_or_else(|e| e.into_inner());
    let fx = fixture();
    let (draft, weights, gpu) = (&fx.draft, &fx.weights, &fx.gpu);
    assert_eq!(draft.config.is_causal, Some(true), "the DFlash2 qwen4moe drafter must be block-causal");
    let width = draft.block_size;
    let n_max = STARTS4.len();
    let mut rctx = DFlash2RoundCtx::from_weights(draft, weights, 0).expect("DFlash2RoundCtx::from_weights");
    let embd_dtype = laiath_core::model::weight_util::tensor_dtype(&weights.gguf, "token_embd.weight");
    let scratch = DFlash2SharedScratch::alloc(
        width, width - 1, n_max, weights.hidden_size, weights.vocab_size,
        draft.config.selector_rank.expect("selector_rank"), draft.config.selector_top_k.expect("selector_top_k"),
        embd_dtype, weights.token_embd.as_ptr(), draft.mask_token_id, gpu,
    ).expect("DFlash2SharedScratch::alloc");

    let thcs: Vec<DeviceBuffer<u16>> =
        STARTS4.iter().enumerate().map(|(i, &s)| synthetic_thc(&fx, s, i as u64 + 1)).collect();
    let sess: Vec<DFlash2SessionScratch> = thcs.iter()
        .map(|t| DFlash2SessionScratch { thc_gpu: DeviceBuffer::borrow_bytes(t, 0, t.len()) })
        .collect();
    let mk_slot = |i: usize| DFlash2SlotState {
        scratch_index: 0,
        phase: DFlash2Phase::ReadyToDraft,
        chosen: Vec::new(),
        block_ids_final: Vec::new(),
        pos_start: 0,
        ctx_len: 0,
        output_ids: prompt(STARTS4[i], STARTS4[i] + 1),
        start: STARTS4[i],
        rounds: 0,
        acceptance_lengths: Vec::new(),
        stop_hit: None,
        max_new_tokens: 16,
        max_length: STARTS4[i] + 16,
        prompt_len: STARTS4[i],
        stop_token_ids: Vec::new(),
        windowed_thc: false,
        snap_host_chain: Vec::new(),
        snap_host_chain_pending: None,
    };

    // Solo reference per (session, width >= 2): fresh ctx cache, the n_slots = 1 round scratch, `verify_width = w`.
    let (_d, mut round_solo) =
        DFlashRoundScratch::alloc_bf16_thc(draft, width, MAX_CTX, MAX_CTX, gpu).expect("round_solo");
    let mut solo = |i: usize, w: usize| -> (Vec<u32>, Vec<u32>) {
        let mut ctx = DFlashCtxCache::alloc(draft, width, MAX_CTX, gpu).expect("solo ctx");
        let mut slot = mk_slot(i);
        rctx.verify_width = w;
        dflash2_draft_step(draft, weights, &rctx, &sess[i], &scratch, &mut ctx, &mut round_solo, gpu, &mut slot)
            .unwrap_or_else(|e| panic!("solo dflash2_draft_step session {i} w={w}: {e}"));
        (slot.chosen, slot.block_ids_final)
    };
    let mut refs: std::collections::HashMap<(usize, usize), (Vec<u32>, Vec<u32>)> = Default::default();
    // Distinct widths per session; head row totals (sum of width - 1): case 1 has one sel = 0 session, 7 + 3 + 1 + 0
    // = 11 rows; case 2 2 + 7 + 4 = 13; case 3 7; case 4 (all width 8) 28 rows and case 5 (permuted) 7 + 7 + 3 + 1
    // = 18 rows, both above the 15-row leaf split of the head matvec / matmul / draft_topk.
    let cases: [(&[usize], &[usize]); 5] = [
        (&[0, 1, 2, 3], &[8, 4, 2, 1]),
        (&[0, 1, 2], &[3, 8, 5]),
        (&[3], &[8]),
        (&[0, 1, 2, 3], &[8, 8, 8, 8]),
        (&[3, 2, 1, 0], &[8, 8, 4, 2]),
    ];
    let mut need: Vec<(usize, usize)> = vec![(0, 8), (1, 8), (1, 4), (1, 5)]; // the controls
    for (order, ws) in cases {
        need.extend(order.iter().copied().zip(ws.iter().copied()).filter(|&(_, w)| w >= 2));
    }
    for (i, w) in need {
        if !refs.contains_key(&(i, w)) {
            let r = solo(i, w);
            refs.insert((i, w), r);
        }
    }

    let (_d2, mut round_b) =
        DFlashRoundScratch::alloc_bf16_thc_pooled(draft, width, MAX_CTX, MAX_CTX, n_max, gpu).expect("round_b");
    let mut batched = |order: &[usize], ws: &[usize]| -> Vec<(Vec<u32>, Vec<u32>)> {
        let mut ctxs: Vec<DFlashCtxCache> = order.iter()
            .map(|_| DFlashCtxCache::alloc(draft, width, MAX_CTX, gpu).expect("batched ctx")).collect();
        let mut slots: Vec<DFlash2SlotState> = order.iter().map(|&i| mk_slot(i)).collect();
        let sref: Vec<&DFlash2SessionScratch> = order.iter().map(|&i| &sess[i]).collect();
        let mut cref: Vec<&mut DFlashCtxCache> = ctxs.iter_mut().collect();
        let mut slref: Vec<&mut DFlash2SlotState> = slots.iter_mut().collect();
        dflash2_draft_step_batched_widths(
            draft, weights, &rctx, &sref, &scratch, &mut cref, &mut round_b, gpu, &mut slref, Some(ws),
        ).unwrap_or_else(|e| panic!("batched draft order={order:?} widths={ws:?}: {e}"));
        slots.into_iter().map(|s| (s.chosen, s.block_ids_final)).collect()
    };

    for (order, ws) in cases {
        let got = batched(order, ws);
        for (pos, (&i, &w)) in order.iter().zip(ws).enumerate() {
            let tag = format!("order={order:?} widths={ws:?} session {i} (w={w})");
            assert_eq!(got[pos].1.len(), w, "{tag}: block_ids_final length");
            if w < 2 {
                assert!(got[pos].0.is_empty(), "{tag}: width 1 drafts nothing");
                assert_eq!(got[pos].1, vec![mk_slot(i).output_ids[STARTS4[i]]], "{tag}: width 1 block is the anchor");
            } else {
                let want = &refs[&(i, w)];
                assert_eq!(got[pos].0, want.0, "{tag}: chosen != solo");
                assert_eq!(got[pos].1, want.1, "{tag}: block_ids_final != solo");
            }
        }
    }

    // Positive control 1: swap the inputs of sessions 0 and 1 (same widths). Position 0 now carries session 1's
    // anchor and ctx, so it must equal session 1's solo draft and NOT session 0's (the equality above is not vacuous).
    let sw = batched(&[1, 0], &[8, 8]);
    let (s0, s1) = (&refs[&(0, 8)], &refs[&(1, 8)]);
    assert_ne!(s0.1, s1.1, "control premise: sessions 0 and 1 must have different solo drafts");
    assert_eq!(sw[0].1, s1.1, "swapped position 0 must equal session 1's solo draft");
    assert_ne!(sw[0].1, s0.1, "control: a swapped input must change the draft");
    // Positive control 2: a changed width changes the draft block (session 1 at w=5 is not its w=4 draft).
    let w5 = batched(&[0, 1, 2, 3], &[8, 5, 2, 1]);
    assert_eq!(w5[1].1, refs[&(1, 5)].1, "w=5 batched == solo w=5");
    assert_ne!(w5[1].1, refs[&(1, 4)].1, "control: a changed width must change the draft block");
}
