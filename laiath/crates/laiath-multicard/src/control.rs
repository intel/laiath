// Copyright (C) 2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0

//! `McRuntime`: lockstep control of the two card workers (plan.md sections 3, 5.1, 5.2, 2.3f, 2.3g; WP2b).
//!
//! The control thread (the engine driver thread when served, the main thread in the harness) sends the same
//! command to both workers and waits for both replies. It owns the host GDN slot ids (`GdnSlotIds`), the
//! push-only release queue and the per-slot `SessionMirror`. The error path: the first `Err` reply host-signals
//! the call's unsignalled events (so the healthy rank is not left waiting), drains the peer's reply under the
//! post-error drain bound (`LAIATH_MC_ERROR_DRAIN_S`, default 600 s, armed only after an error) and marks the
//! runtime failed; a failed runtime refuses every later call until it is re-created.
//!
//! Each worker sits behind a small "lane" thread that forwards its replies into one shared channel, so the
//! control thread can wait for whichever rank answers first (`CardWorker::recv` blocks on one rank only).

use std::collections::{HashMap, VecDeque};
use std::path::PathBuf;
use std::sync::mpsc::{channel, RecvTimeoutError, Receiver, Sender};
use std::sync::{Arc, Mutex};
use std::thread::JoinHandle;
use std::time::{Duration, Instant};

use anyhow::{anyhow, bail, ensure, Result};
use laiath_engine_base::cache::KVCacheCoordinator;
use laiath_engine_base::model::forward_result::ForwardResult;
use laiath_kernels::gpu::GpuDevice;
use laiath_multicard_kernels::mc_peer::{self, SharedCtx};
use laiath_cache::GdnSlotId;

use crate::card::{CardBackend, CardDevice, CardReply, CardWorker, RankOut};
use crate::comm::{Collective, McSync, PeerLink, StepComm, Transport};
use crate::forward_qwen4moe::decode_step_sharded;
use crate::forward_qwen4moe_prefill::{live_to_pool, pool_to_live, prefill_step_sharded, stash_to_pool, GdnStash, PrefillScratch};
use crate::loader;
use crate::memory::{McChecks, RankInit, RankState, SlotBlockIds};
use crate::shard::ShardSpec;

/// Host wait bound of the M2 sync (`laiath_mc_wait_coll`, 30 s); documented here, enforced in the C++ layer.
pub const M2_TIMEOUT_S: u64 = 30;
/// Default post-error drain bound (RT-50; PROXY, V18 re-measures).
pub const DEFAULT_ERROR_DRAIN_S: u64 = 600;
/// Collective-count inputs of the shared event pool (plan 2.3: `N_ev = 2 * n_layers * ceil(max_ctx / m_cap) + 1`).
const N_LAYERS: usize = 40;
const M_CAP: usize = 2048;
/// `MC-ENV` constants: the S1 default sync mode and the V03 engine choice (plan 2.6 measurement note).
const MC_SYNC: &str = "m2";
const MC_ENGINE: &str = "copy";

/// Backend command of a card worker (`CardBackend::Cmd`). `Shutdown` is `CardCmd::Shutdown` of card.rs.
#[derive(Debug, Clone, PartialEq)]
pub enum McCmd {
    /// Load the prepared rank file (path from `loader::prepare_rank_files`).
    Load(PathBuf),
    Prefill { slot: usize, ids: Vec<u32>, pos0: usize, snap_at: Option<usize> },
    /// `want_logits`: rank 0 also returns the gathered full-vocabulary row (opt-in, see `decode_reply_encode`).
    Decode { slot: usize, token: u32, pos: usize, want_logits: bool },
    GdnSnapshot { slot: usize, at: usize, gdn_slot: GdnSlotId },
    GdnRestore { slot: usize, from: GdnSlotId },
    BlockCopy { src: usize, dst: usize },
    SlotFree { slot: usize },
    /// One `dec_ref` per listed slot (the `GdnReleaseCallback` contract).
    GdnRelease { slots: Vec<GdnSlotId> },
    /// One `inc_ref` (RT-47).
    GdnIncRef { slot: GdnSlotId },
}

/// A backend the runtime can drive. `arm_coll_fault` is the `coll<k>` fault-injection hook (RT-28): the named
/// rank returns an error at collective `k` of its next call without pushing. Default: ignored.
pub trait McBackend: CardBackend<Cmd = McCmd> {
    fn arm_coll_fault(&mut self, _k: u32) {}
}

/// Per-call options of `prefill` / `decode`.
#[derive(Debug, Clone, Copy, Default)]
pub struct StepOpts {
    pub snap_at: Option<usize>,
    /// Decode only: return rank 0's full-vocabulary logits row in `McStep.out.logits` (default off: argmax token only).
    pub want_logits: bool,
}

/// Rank 0 Decode reply words. Flag off: `[next_token, McChecks words...]` (unchanged). Flag on:
/// `[next_token, n, n x f32 bits, McChecks words...]`.
pub fn decode_reply_encode(next: Option<u32>, logits: Option<&[f32]>, checks: &[u32]) -> Vec<u32> {
    let mut w: Vec<u32> = next.into_iter().collect();
    if let Some(l) = logits {
        w.push(l.len() as u32);
        w.extend(l.iter().map(|f| f.to_bits()));
    }
    w.extend_from_slice(checks);
    w
}

/// Inverse of `decode_reply_encode` for rank 0: `(next_token, logits, checks words)`. A reply shorter than its
/// declared logits row is an error.
pub fn decode_reply_parse(words: &[u32], want_logits: bool) -> Result<(Option<u32>, Vec<f32>, &[u32])> {
    let next = words.first().copied();
    if !want_logits {
        return Ok((next, Vec::new(), words.get(1..).unwrap_or(&[])));
    }
    ensure!(words.len() >= 2, "decode reply too short for a logits row: {} words", words.len());
    let n = words[1] as usize;
    ensure!(words.len() >= 2 + n, "decode reply logits row is short: declared {n} f32, {} words follow", words.len() - 2);
    let row = words[2..2 + n].iter().map(|b| f32::from_bits(*b)).collect();
    Ok((next, row, &words[2 + n..]))
}

/// Result of one step: rank 0's output and each worker's post-step session position (RT-33).
pub struct McStep {
    pub out: ForwardResult,
    pub pos: [usize; 2],
    /// Per-rank cross-check records of a decode step with `check_replicated` (DA-4); `None` otherwise.
    pub checks: Option<[McChecks; 2]>,
}

/// Runtime configuration (C-STEP).
pub struct McConfig {
    pub devices: Vec<i32>,
    pub model: PathBuf,
    pub cache_dir: PathBuf,
    pub max_ctx: usize,
    pub total_blocks: usize,
    pub gdn_slots: u32,
    /// The driver's coordinator when served; `None` in the harness (which builds its own).
    pub coord: Option<Arc<Mutex<KVCacheCoordinator>>>,
    pub loopback: bool,
    pub check_replicated: bool,
}

/// Host-side GDN slot ids with reference counts (plan 5.1). Free list is FIFO.
pub struct GdnSlotIds {
    refs: Vec<u32>,
    free: VecDeque<u32>,
}

impl GdnSlotIds {
    pub fn new(n: u32) -> Self {
        Self { refs: vec![0; n as usize], free: (0..n).collect() }
    }
    /// Takes a free id with refcount 1.
    pub fn alloc(&mut self) -> Option<GdnSlotId> {
        let i = self.free.pop_front()?;
        self.refs[i as usize] = 1;
        Some(GdnSlotId(i))
    }
    pub fn inc_ref(&mut self, id: GdnSlotId) -> bool {
        match self.refs.get_mut(id.0 as usize) {
            Some(r) if *r > 0 => {
                *r += 1;
                true
            }
            _ => false,
        }
    }
    /// One `dec_ref`; returns true when the id became free. A release of an unreferenced id is ignored.
    pub fn dec_ref(&mut self, id: GdnSlotId) -> bool {
        match self.refs.get_mut(id.0 as usize) {
            Some(r) if *r > 0 => {
                *r -= 1;
                if *r == 0 {
                    self.free.push_back(id.0);
                    return true;
                }
                false
            }
            _ => false,
        }
    }
    pub fn refs(&self, id: GdnSlotId) -> u32 {
        self.refs.get(id.0 as usize).copied().unwrap_or(0)
    }
    pub fn free_count(&self) -> usize {
        self.free.len()
    }
    /// Sum of every id's reference count (the `MC-GDN-REFS` host figure).
    pub fn ref_sum(&self) -> u64 {
        self.refs.iter().map(|r| *r as u64).sum()
    }
}

/// `MC-POOL` diagnostics line (`LAIATH_MC_POOL_TRACE=1`, one per rank after every routed command). The host GDN ids
/// are mirrored on both cards, so `gdn_free` is the same for both ranks; `blocks_free` is the one coordinator's.
pub fn mc_pool_line(rank: usize, gdn_free: usize, blocks_free: i64, snap_skipped: u64) -> String {
    format!("MC-POOL rank={rank} gdn_free={gdn_free} blocks_free={blocks_free} snap_skipped={snap_skipped}")
}

/// `MC-GDN-REFS` diagnostics line: `host` = sum of `GdnSlotIds` refs, `radix` = slot refs held by tree entries plus
/// live sessions' snapshots (mirror and inherited); `equal` is the RT-47/48 invariant.
pub fn mc_gdn_refs_line(host: u64, radix: u64) -> String {
    format!("MC-GDN-REFS host={host} radix={radix} equal={}", (host == radix) as u8)
}

/// Push-only release queue: any thread pushes slot ids released by the radix tree; the control thread drains it
/// before the next command.
#[derive(Clone, Default)]
pub struct GdnReleaseQueue(Arc<Mutex<Vec<GdnSlotId>>>);

impl GdnReleaseQueue {
    pub fn push(&self, ids: &[GdnSlotId]) {
        self.0.lock().unwrap().extend_from_slice(ids);
    }
    fn take(&self) -> Vec<GdnSlotId> {
        std::mem::take(&mut *self.0.lock().unwrap())
    }
}

/// Snapshots recorded for one slot's session: `(position, gdn slot)` (RT-26).
#[derive(Debug, Default, Clone, PartialEq)]
pub struct SessionMirror {
    pub snaps: Vec<(usize, GdnSlotId)>,
}

static EMPTY_MIRROR: SessionMirror = SessionMirror { snaps: Vec::new() };

/// Fault-injection knob (`LAIATH_MC_FAULT_INJECT`, RT-28 / RT-53).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum FaultKind {
    /// The rank returns an error at collective `k` of the next call.
    Coll(u32),
    /// The rank's worker latches its view fault during the next call.
    Sync,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct FaultSpec {
    pub rank: usize,
    pub kind: FaultKind,
}

impl FaultSpec {
    /// `rank<r>:coll<k>` or `rank<r>:sync`.
    pub fn parse(s: &str) -> Option<FaultSpec> {
        let (r, k) = s.trim().split_once(':')?;
        let rank: usize = r.strip_prefix("rank")?.parse().ok()?;
        if rank > 1 {
            return None;
        }
        let kind = if k == "sync" { FaultKind::Sync } else { FaultKind::Coll(k.strip_prefix("coll")?.parse().ok()?) };
        Some(FaultSpec { rank, kind })
    }
    /// Read once by `McRuntime::new`; inert when unset or malformed.
    pub fn from_env() -> Option<FaultSpec> {
        laiath_diag::diag_env!("LAIATH_MC_FAULT_INJECT").ok().and_then(|v| FaultSpec::parse(&v))
    }
}

/// Wraps a backend with the end-of-call fault check (RT-53) and the fault-injection knob.
struct Guarded<B: McBackend> {
    inner: B,
    fault: Option<FaultKind>,
}

impl<B: McBackend> CardBackend for Guarded<B> {
    type Cmd = McCmd;

    fn make_device(&mut self, rank: usize, l0_index: i32) -> Result<Option<CardDevice>> {
        self.inner.make_device(rank, l0_index)
    }

    fn init(&mut self, rank: usize, gpu: &GpuDevice) -> Result<()> {
        self.inner.init(rank, gpu)
    }

    fn exec(&mut self, rank: usize, gpu: &GpuDevice, cmd: McCmd) -> Result<RankOut> {
        if matches!(cmd, McCmd::Prefill { .. } | McCmd::Decode { .. }) {
            if let Some(f) = self.fault.take() {
                match f {
                    FaultKind::Sync => gpu.latch_fault(),
                    FaultKind::Coll(k) => self.inner.arm_coll_fault(k),
                }
            }
        }
        let r = self.inner.exec(rank, gpu, cmd);
        // RT-53: a latched view fault (a failed sync inside the call) is an error even when the call returned Ok.
        if gpu.take_fault() && r.is_ok() {
            return Err(anyhow!("rank {rank}: GPU sync fault latched during the call"));
        }
        r
    }
}

enum LaneMsg {
    Run(McCmd),
    Stop,
}

/// Pump thread owning one `CardWorker`: forwards each command and its reply, so replies of both ranks arrive on
/// one channel.
struct Lane {
    tx: Sender<LaneMsg>,
    join: Option<JoinHandle<()>>,
}

fn gone(rank: usize) -> CardReply {
    CardReply { rank, result: Err(anyhow!("rank {rank} worker thread exited")) }
}

fn spawn_lane<B: McBackend>(rank: usize, l0: i32, backend: Guarded<B>, out: Sender<CardReply>) -> Lane {
    let (tx, rx) = channel::<LaneMsg>();
    let join = std::thread::Builder::new()
        .name(format!("mc-lane-{rank}"))
        .spawn(move || {
            let worker = CardWorker::spawn(rank, l0, backend);
            // init reply first
            let init = worker.recv().unwrap_or_else(|_| gone(rank));
            let _ = out.send(init);
            while let Ok(m) = rx.recv() {
                match m {
                    LaneMsg::Stop => break,
                    LaneMsg::Run(c) => {
                        let rep = match worker.send(c) {
                            Ok(()) => worker.recv().unwrap_or_else(|_| gone(rank)),
                            Err(e) => CardReply { rank, result: Err(e) },
                        };
                        if out.send(rep).is_err() {
                            break;
                        }
                    }
                }
            }
            drop(worker); // shuts the card thread down
        })
        .expect("spawn mc lane thread");
    Lane { tx, join: Some(join) }
}

/// Rows of the `mc.error_drain` moment block: thread run state and wchan of the card thread of `rank`.
fn thread_rows(rank: usize, replied: [bool; 2]) -> Result<Vec<String>, &'static str> {
    let mut rows = vec![format!("rank={rank} replied={} peer_replied={}", replied[rank] as u8, replied[1 - rank] as u8)];
    #[cfg(target_os = "linux")]
    {
        let want = format!("mc-card-{rank}");
        let rd = std::fs::read_dir("/proc/self/task").map_err(|_| "no-proc")?;
        for e in rd.flatten() {
            let p = e.path();
            let comm = std::fs::read_to_string(p.join("comm")).unwrap_or_default();
            if comm.trim() != want {
                continue;
            }
            let stat = std::fs::read_to_string(p.join("stat")).unwrap_or_default();
            let state = stat.rsplit_once(')').and_then(|(_, t)| t.trim().chars().next()).unwrap_or('?');
            let wchan = std::fs::read_to_string(p.join("wchan")).unwrap_or_default();
            rows.push(format!(
                "rank={rank} tid={} state={state} wchan={}",
                e.file_name().to_string_lossy(),
                wchan.trim()
            ));
        }
    }
    Ok(rows)
}

fn drain_bound_from_env() -> Duration {
    let s = std::env::var("LAIATH_MC_ERROR_DRAIN_S").ok().and_then(|v| v.trim().parse::<u64>().ok());
    Duration::from_secs(s.unwrap_or(DEFAULT_ERROR_DRAIN_S))
}

/// Two-card lockstep runtime.
pub struct McRuntime<B: McBackend> {
    lanes: Vec<Lane>,
    out_rx: Receiver<CardReply>,
    failed: bool,
    /// A drain expired: the card threads may be wedged, so Drop does not join them.
    wedged: bool,
    drain_bound: Duration,
    /// Host-signals the call's unsignalled events (plan 2.3g).
    error_release: Box<dyn Fn() + Send + Sync>,
    gdn: GdnSlotIds,
    release_q: GdnReleaseQueue,
    mirrors: HashMap<usize, SessionMirror>,
    /// Keeps the shared Level Zero context alive until the lanes are gone (declared last: dropped last).
    _shared: Option<Arc<SharedCtx>>,
    _marker: std::marker::PhantomData<fn() -> B>,
}

impl<B: McBackend> McRuntime<B> {
    /// Production constructor. Forces the deterministic prefill path (C-DET), prints `MC-ENV`, prepares both
    /// rank files on this thread (`prepare(rank, &cfg)`, normally `loader::prepare_rank_files`, RT-49), creates
    /// the shared Level Zero context and event pool, then spawns the workers; `make_backend(rank, l0, rank_file,
    /// shared)` builds each rank's backend, whose `init` loads the prepared file.
    pub fn new<P, F>(cfg: McConfig, mut prepare: P, mut make_backend: F) -> Result<Self>
    where
        P: FnMut(usize, &McConfig) -> Result<PathBuf>,
        F: FnMut(usize, i32, PathBuf, Arc<SharedCtx>) -> B,
    {
        if cfg.devices.len() != 2 {
            bail!("McRuntime needs exactly 2 devices, got {}", cfg.devices.len());
        }
        laiath_engine_base::model::utils::force_prefill_onednn_deterministic();
        // SAFETY: FFI getter, no pointers. Since issue 301 the getter is also 1 from the env default, so `det=` no longer proves the force.
        let det = unsafe { laiath_kernels::onednn::laiath_get_prefill_onednn_deterministic() } == 1;
        let knob = std::env::var_os("LAIATH_PREFILL_ONEDNN_DETERMINISTIC").is_some();
        println!(
            "MC-ENV det={} knob={} sync={MC_SYNC} engine={MC_ENGINE}",
            if det { "forced" } else { "off" },
            if knob { "set" } else { "unset" }
        );
        let files = [prepare(0, &cfg)?, prepare(1, &cfg)?];
        let transport = if cfg.loopback { Transport::Loopback } else { Transport::Peer };
        let l0 = transport.l0_pair(cfg.devices[0], cfg.devices[1]);
        let shared = Arc::new(SharedCtx::new(&l0).map_err(|rc| anyhow!("laiath_mc_shared_ze_context rc={rc}"))?);
        let n_ev = StepComm::new(N_LAYERS, cfg.max_ctx, M_CAP).n_ev();
        shared.events_init(n_ev as i32).map_err(|rc| anyhow!("laiath_mc_events_init({n_ev}) rc={rc}"))?;
        let [f0, f1] = files;
        let backends = [make_backend(0, l0[0], f0, shared.clone()), make_backend(1, l0[1], f1, shared.clone())];
        let mut rt = Self::from_backends(backends, l0, cfg.gdn_slots, FaultSpec::from_env())?;
        rt.error_release = Box::new(move || {
            let _ = mc_peer::events_release(n_ev as i32);
        });
        rt._shared = Some(shared);
        Ok(rt)
    }

    /// Spawns both workers on ready-made backends and waits for both init replies. Used by `new` and by tests
    /// (FakeBackend). `fault` is the parsed `LAIATH_MC_FAULT_INJECT` (None = inert).
    pub fn from_backends(backends: [B; 2], l0: [i32; 2], gdn_slots: u32, fault: Option<FaultSpec>) -> Result<Self> {
        let (out_tx, out_rx) = channel::<CardReply>();
        let mut lanes = Vec::with_capacity(2);
        for (rank, b) in backends.into_iter().enumerate() {
            let f = fault.filter(|f| f.rank == rank).map(|f| f.kind);
            lanes.push(spawn_lane(rank, l0[rank], Guarded { inner: b, fault: f }, out_tx.clone()));
        }
        drop(out_tx);
        let mut rt = McRuntime {
            lanes,
            out_rx,
            failed: false,
            wedged: false,
            drain_bound: drain_bound_from_env(),
            error_release: Box::new(|| {}),
            gdn: GdnSlotIds::new(gdn_slots),
            release_q: GdnReleaseQueue::default(),
            mirrors: HashMap::new(),
            _shared: None,
            _marker: std::marker::PhantomData,
        };
        let mut errs = Vec::new();
        for _ in 0..2 {
            match rt.out_rx.recv() {
                Ok(CardReply { rank, result: Err(e) }) => errs.push(format!("rank {rank}: {e:#}")),
                Ok(_) => {}
                Err(_) => errs.push("worker lane exited during init".to_string()),
            }
        }
        if !errs.is_empty() {
            rt.failed = true;
            bail!("McRuntime init failed: {}", errs.join("; "));
        }
        Ok(rt)
    }

    /// Post-error drain bound (tests; production reads `LAIATH_MC_ERROR_DRAIN_S`).
    pub fn with_drain_bound(mut self, bound: Duration) -> Self {
        self.drain_bound = bound;
        self
    }

    /// Replaces the host-signal hook run on the first error of a call (tests).
    pub fn with_error_release(mut self, f: Box<dyn Fn() + Send + Sync>) -> Self {
        self.error_release = f;
        self
    }

    pub fn is_failed(&self) -> bool {
        self.failed
    }

    fn ensure_ok(&self) -> Result<()> {
        if self.failed {
            bail!("McRuntime is failed (an earlier call errored); re-create it");
        }
        Ok(())
    }

    /// Sends `cmd` to both workers and waits for both replies (error path in the module doc).
    fn dispatch(&mut self, cmd: McCmd) -> Result<[RankOut; 2]> {
        for (r, lane) in self.lanes.iter().enumerate() {
            if lane.tx.send(LaneMsg::Run(cmd.clone())).is_err() {
                self.failed = true;
                (self.error_release)();
                bail!("rank {r} lane exited");
            }
        }
        let mut got: [Option<Result<RankOut>>; 2] = [None, None];
        let mut err_at: Option<Instant> = None;
        while got.iter().any(|g| g.is_none()) {
            let rep = match err_at {
                None => self.out_rx.recv().map_err(|_| RecvTimeoutError::Disconnected),
                Some(t0) => self.out_rx.recv_timeout(self.drain_bound.saturating_sub(t0.elapsed())),
            };
            let rep = match rep {
                Ok(r) => r,
                Err(RecvTimeoutError::Disconnected) => {
                    self.failed = true;
                    self.wedged = true;
                    bail!("McRuntime: worker lanes exited");
                }
                Err(RecvTimeoutError::Timeout) => {
                    // Moment site mc.error_drain: rows are read before the runtime is torn down.
                    let replied = [got[0].is_some(), got[1].is_some()];
                    let waited = err_at.map(|t| t.elapsed().as_millis()).unwrap_or(0);
                    for r in (0..2).filter(|r| !replied[*r]) {
                        let detail = format!("rank={r} waited_ms={waited} bound_ms={}", self.drain_bound.as_millis());
                        laiath_engine_base::moment::deadline_miss("mc.error_drain", &detail, || thread_rows(r, replied));
                    }
                    self.failed = true;
                    self.wedged = true;
                    bail!("McRuntime: peer did not drain within {} ms after an error", self.drain_bound.as_millis());
                }
            };
            let is_err = rep.result.is_err();
            got[rep.rank] = Some(rep.result);
            if is_err && err_at.is_none() {
                self.failed = true;
                (self.error_release)();
                err_at = Some(Instant::now());
            }
        }
        let [a, b] = got;
        match (a.unwrap(), b.unwrap()) {
            (Ok(a), Ok(b)) => Ok([a, b]),
            (a, b) => {
                let msgs: Vec<String> = [(0, a), (1, b)]
                    .into_iter()
                    .filter_map(|(r, x)| x.err().map(|e| format!("rank {r}: {e:#}")))
                    .collect();
                bail!("McRuntime call failed: {}", msgs.join("; "))
            }
        }
    }

    /// Applies queued releases to the host ids and sends them to both workers (same order) before any command.
    fn drain_releases(&mut self) -> Result<()> {
        let ids = self.release_q.take();
        if ids.is_empty() {
            return Ok(());
        }
        for id in &ids {
            self.gdn.dec_ref(*id);
        }
        self.dispatch(McCmd::GdnRelease { slots: ids }).map(|_| ())
    }

    /// Pending releases, then `cmd`.
    fn command(&mut self, cmd: McCmd) -> Result<[RankOut; 2]> {
        self.ensure_ok()?;
        self.drain_releases()?;
        self.dispatch(cmd)
    }

    /// Reply layout of the real backend (`RankBackend`): a Prefill reply of rank 0 carries the last row's full-vocabulary
    /// logits as f32 bits, rank 1's is empty; a Decode reply of rank 0 carries `[next_token, McChecks words...]`, rank 1's
    /// carries the `McChecks` words (empty without `check_replicated`).
    fn step(&mut self, cmd: McCmd) -> Result<McStep> {
        let is_prefill = matches!(cmd, McCmd::Prefill { .. });
        let want_logits = matches!(cmd, McCmd::Decode { want_logits: true, .. });
        let [o0, o1] = self.command(cmd)?;
        let mut out = ForwardResult {
            logits: Vec::new(),
            all_logits: None,
            hidden_state: None,
            all_hidden_states: None,
            next_token: None,
            logprobs: None,
        };
        let mut checks = None;
        if is_prefill {
            out.logits = o0.tokens.iter().map(|b| f32::from_bits(*b)).collect();
        } else {
            let (next, row, cw) = decode_reply_parse(&o0.tokens, want_logits)?;
            out.next_token = next;
            out.logits = row;
            if !cw.is_empty() {
                checks = McChecks::from_words(cw).zip(McChecks::from_words(&o1.tokens)).map(|(a, b)| [a, b]);
            }
        }
        Ok(McStep { out, pos: [o0.pos, o1.pos], checks })
    }

    pub fn prefill(&mut self, slot: usize, ids: &[u32], pos0: usize, opts: StepOpts) -> Result<McStep> {
        self.step(McCmd::Prefill { slot, ids: ids.to_vec(), pos0, snap_at: opts.snap_at })
    }

    pub fn decode(&mut self, slot: usize, token: u32, pos: usize, opts: StepOpts) -> Result<McStep> {
        self.step(McCmd::Decode { slot, token, pos, want_logits: opts.want_logits })
    }

    /// Slot-level commands: `GdnSnapshot, GdnRestore, BlockCopy, SlotFree, GdnRelease, GdnIncRef`.
    pub fn slot_cmd(&mut self, cmd: McCmd) -> Result<()> {
        match cmd {
            McCmd::GdnRelease { slots } => {
                self.ensure_ok()?;
                self.release_q.push(&slots);
                self.drain_releases()
            }
            McCmd::GdnIncRef { slot } => self.gdn_inc_ref(slot),
            McCmd::GdnSnapshot { slot, at, gdn_slot } => {
                self.command(McCmd::GdnSnapshot { slot, at, gdn_slot })?;
                self.mirrors.entry(slot).or_default().snaps.push((at, gdn_slot));
                Ok(())
            }
            McCmd::SlotFree { slot } => {
                self.command(McCmd::SlotFree { slot })?;
                self.mirrors.remove(&slot);
                Ok(())
            }
            // A restore reads the pool slot of `from`: it must be a live host id after the pending releases (an
            // evicted or never-allocated snapshot is refused here, never restored from stale pool bytes).
            McCmd::GdnRestore { slot, from } => {
                self.ensure_ok()?;
                self.drain_releases()?;
                ensure!(self.gdn.refs(from) > 0, "GdnRestore: gdn slot {} is not live (no host reference)", from.0);
                self.dispatch(McCmd::GdnRestore { slot, from }).map(|_| ())
            }
            c @ McCmd::BlockCopy { .. } => self.command(c).map(|_| ()),
            other => bail!("slot_cmd does not accept {other:?}"),
        }
    }

    /// Host refcount +1 and `GdnIncRef` to both workers in command order (RT-47).
    pub fn gdn_inc_ref(&mut self, slot: GdnSlotId) -> Result<()> {
        self.ensure_ok()?;
        self.drain_releases()?;
        if !self.gdn.inc_ref(slot) {
            bail!("gdn_inc_ref: slot {} is not allocated", slot.0);
        }
        self.dispatch(McCmd::GdnIncRef { slot }).map(|_| ())
    }

    /// Allocates a host GDN slot id, evicting through `evict_one` when none is free (RT-48; bound `num_slots * 64`
    /// like `alloc_with_evict_kind`). `Ok(None)`: nothing is evictable, the caller skips the snapshot.
    pub fn gdn_alloc(&mut self, evict_one: &mut dyn FnMut() -> bool) -> Result<Option<GdnSlotId>> {
        self.ensure_ok()?;
        let max_iters = (self.gdn.refs.len().saturating_mul(64)).max(1024);
        let mut evicted = 0usize;
        loop {
            self.drain_releases()?;
            if let Some(id) = self.gdn.alloc() {
                if evicted > 0 {
                    println!("MC-GDN-EVICT cause=gdn_alloc n={evicted}");
                }
                return Ok(Some(id));
            }
            if evicted >= max_iters || !evict_one() {
                // A last drain: the failed eviction may still have queued releases.
                self.drain_releases()?;
                let r = self.gdn.alloc();
                if r.is_some() && evicted > 0 {
                    println!("MC-GDN-EVICT cause=gdn_alloc n={evicted}");
                }
                return Ok(r);
            }
            evicted += 1;
        }
    }

    /// Number of free host GDN slot ids (`MC-POOL`).
    pub fn gdn_free_count(&self) -> usize {
        self.gdn.free_count()
    }

    /// Sum of the host GDN reference counts (`MC-GDN-REFS`).
    pub fn gdn_ref_sum(&self) -> u64 {
        self.gdn.ref_sum()
    }

    /// Hands the slot's snapshot list (and its reference counts) to the caller and clears the mirror: the
    /// caller either gives each id to a radix entry or releases it with `GdnRelease`.
    pub fn session_snaps_take(&mut self, slot: usize) -> Vec<(usize, GdnSlotId)> {
        self.mirrors.get_mut(&slot).map(|m| std::mem::take(&mut m.snaps)).unwrap_or_default()
    }

    /// Releases one of the slot's own snapshots (cap eviction): out of the mirror, then `GdnRelease` to both workers.
    pub fn drop_session_snap(&mut self, slot: usize, id: GdnSlotId) -> Result<()> {
        if let Some(m) = self.mirrors.get_mut(&slot) {
            m.snaps.retain(|(_, g)| *g != id);
        }
        self.slot_cmd(McCmd::GdnRelease { slots: vec![id] })
    }

    pub fn gdn_release_sender(&self) -> GdnReleaseQueue {
        self.release_q.clone()
    }

    pub fn gdn_refs(&self, id: GdnSlotId) -> u32 {
        self.gdn.refs(id)
    }

    pub fn session_mirror(&self, slot: usize) -> &SessionMirror {
        self.mirrors.get(&slot).unwrap_or(&EMPTY_MIRROR)
    }

    /// Flushes pending releases. Calls are synchronous (each returns after both workers replied, and each worker
    /// drains its pushes at its call end, plan 2.3f), so nothing else can be outstanding.
    pub fn drain_all(&mut self) -> Result<()> {
        self.ensure_ok()?;
        self.drain_releases()
    }
}

impl<B: McBackend> Drop for McRuntime<B> {
    fn drop(&mut self) {
        for l in &self.lanes {
            let _ = l.tx.send(LaneMsg::Stop);
        }
        for l in &mut self.lanes {
            if let Some(j) = l.join.take() {
                if self.wedged {
                    // A wedged card thread would block the join forever; leave the lane detached.
                    drop(j);
                } else {
                    let _ = j.join();
                }
            }
        }
    }
}

/// Driver-side session advance after one `McRuntime::prefill` / `decode` step (plan 5.2, RT-33): the driver's
/// `Session.pos` moves by the step's token count and must equal both workers' post-step position. A mismatch is
/// an `Err` (the caller fails the request; the runtime is not reusable after it). On `Err` the session is untouched.
pub fn advance_driver_session(session: &mut laiath_engine_base::cache::Session, step: &McStep, ids: &[u32]) -> Result<()> {
    let want = session.pos + ids.len();
    ensure!(
        step.pos[0] == want && step.pos[1] == want,
        "multicard session position mismatch: driver {} + {} tokens = {want}, worker positions {:?}",
        session.pos,
        ids.len(),
        step.pos
    );
    session.pos = want;
    Ok(())
}

// ------------------------------------------------------------------------------------------------------------
// Real backend (WP4b): routes the `McCmd`s to the sharded forward and the per-card memory of one rank.
// ------------------------------------------------------------------------------------------------------------

use core::ffi::c_void;
use laiath_multicard_kernels::mc_peer::DeviceCtx;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::Condvar;

// Plan 2.3g: a healthy call has no host wall-clock bound. The host barrier between the two ranks and the init
// address exchange are bounded only by the liveness bound `drain_bound_from_env()` (`LAIATH_MC_ERROR_DRAIN_S`,
// default 600 s, longer than any legal call or cold weight load). A rank that errors or panics sets `abort` first
// (`collective_call`, `init`, `RankBackend::drop`), so a healthy peer leaves the wait at once; the bound only
// covers a peer that is gone without a word.

/// Rank-to-rank host exchange of one runtime: receive-buffer addresses (init) and the per-call barrier.
#[derive(Default)]
struct Exchange {
    addrs: Mutex<[[usize; 3]; 2]>,
    abort: AtomicBool,
    bar: Mutex<(u64, u32)>,
    cv: Condvar,
}

impl Exchange {
    fn barrier(&self, rank: usize) -> Result<()> {
        let mut g = self.bar.lock().map_err(|_| anyhow!("call barrier mutex poisoned"))?;
        let gen_ = g.0;
        g.1 += 1;
        if g.1 == 2 {
            g.1 = 0;
            g.0 += 1;
            self.cv.notify_all();
            return Ok(());
        }
        let bound = drain_bound_from_env();
        let deadline = Instant::now() + bound;
        loop {
            if g.0 != gen_ {
                return Ok(());
            }
            if self.abort.load(Ordering::SeqCst) {
                return Err(anyhow!("peer rank aborted the call"));
            }
            let left = deadline.saturating_duration_since(Instant::now());
            if left.is_zero() {
                // Moment site mc.call_barrier: nothing is printed while the lock is held.
                drop(g);
                let detail = format!("rank={rank} bound_ms={}", bound.as_millis());
                laiath_engine_base::moment::deadline_miss("mc.call_barrier", &detail, || Ok(vec![format!("rank={rank} peer_arrived=0")]));
                return Err(anyhow!("call barrier timeout after {} s (rank {rank})", bound.as_secs()));
            }
            g = self.cv.wait_timeout(g, left.min(Duration::from_millis(50))).map_err(|_| anyhow!("call barrier mutex poisoned"))?.0;
        }
    }
}

/// What both rank backends of one runtime share (build once, pass to both `RankBackend::new`).
pub struct RankShared {
    pub specs: [ShardSpec; 2],
    pub max_ctx: usize,
    pub total_blocks: usize,
    pub gdn_slots: u32,
    pub check_replicated: bool,
    /// The one coordinator and the block-id space over it (plan 5.1; the driver's `state.coord` when served, the
    /// harness' own otherwise).
    pub coord: Arc<Mutex<KVCacheCoordinator>>,
    pub ids: Arc<SlotBlockIds>,
    xch: Exchange,
}

impl RankShared {
    pub fn new(cfg: &McConfig, specs: [ShardSpec; 2], coord: Arc<Mutex<KVCacheCoordinator>>) -> Arc<Self> {
        Arc::new(Self {
            specs,
            max_ctx: cfg.max_ctx,
            total_blocks: cfg.total_blocks,
            gdn_slots: cfg.gdn_slots,
            check_replicated: cfg.check_replicated,
            ids: Arc::new(SlotBlockIds::new(coord.clone())),
            coord,
            xch: Exchange::default(),
        })
    }
}

/// `LAIATH_MC_FAULT_INJECT` `coll<k>` (RT-28): errors at collective `k` of the call without pushing.
struct FaultLink<'a> {
    inner: &'a PeerLink,
    fail_at: Option<u32>,
    seen: std::cell::Cell<u32>,
}

// Used on the worker thread of the rank only (the trait bound is the sole reason for `Send`).
unsafe impl Send for FaultLink<'_> {}

impl FaultLink<'_> {
    fn gate(&self) -> Result<()> {
        let k = self.seen.get();
        self.seen.set(k + 1);
        if self.fail_at == Some(k) {
            bail!("injected failure at collective {k} (rank {})", self.inner.rank);
        }
        Ok(())
    }
}

impl Collective for FaultLink<'_> {
    fn rank(&self) -> usize {
        self.inner.rank
    }
    fn all_reduce2(&self, sc: &mut StepComm, buf: *mut f32, n: usize) -> Result<()> {
        self.gate()?;
        self.inner.all_reduce2(sc, buf, n)
    }
    fn gather_rows(&self, sc: &mut StepComm, src_rank1: *const f32, dst_rank0: *mut f32, bytes: usize) -> Result<()> {
        self.gate()?;
        self.inner.gather_rows(sc, src_rank1, dst_rank0, bytes)
    }
}

/// One card's backend: loads the rank file, builds pools and the Level Zero push link in `init`, then runs the
/// `McCmd`s on the worker thread. Prefill / Decode are collective calls (drain + event reset at the call end, plan 2.3f);
/// the slot commands are card-local and need no peer.
pub struct RankBackend {
    rank: usize,
    l0: i32,
    file: PathBuf,
    shared_ctx: Arc<SharedCtx>,
    rs: Arc<RankShared>,
    state: Option<RankState>,
    link: Option<PeerLink>,
    rx: Vec<*mut c_void>,
    ps: PrefillScratch,
    sc: StepComm,
    fault: Option<u32>,
    /// GDN state captured by a prefill at `snap_at`, per slot, until the host's `GdnSnapshot` writes it into the pool.
    stashes: HashMap<usize, GdnStash>,
    /// Position and PLE history of each snapshot written into a pool slot (restored by `GdnRestore`; host data, replicated).
    snap_pos: HashMap<u32, usize>,
    ple_hist: HashMap<u32, Vec<u32>>,
}

// Raw USM pointers belong to the card of this backend's worker thread.
unsafe impl Send for RankBackend {}

fn rc_err(rc: i32, what: &str) -> anyhow::Error {
    anyhow!("{what} rc={rc}")
}

impl RankBackend {
    /// `make_backend` closure body of `McRuntime::new`: `|rank, l0, file, shared| RankBackend::new(rank, l0, file, shared, rs.clone())`.
    pub fn new(rank: usize, l0: i32, file: PathBuf, shared_ctx: Arc<SharedCtx>, rs: Arc<RankShared>) -> Self {
        Self {
            rank,
            l0,
            file,
            shared_ctx,
            sc: StepComm::new(N_LAYERS, rs.max_ctx, M_CAP),
            rs,
            state: None,
            link: None,
            rx: Vec::new(),
            ps: PrefillScratch::default(),
            fault: None,
            stashes: HashMap::new(),
            snap_pos: HashMap::new(),
            ple_hist: HashMap::new(),
        }
    }

    fn init_inner(&mut self, rank: usize, gpu: &GpuDevice) -> Result<()> {
        let ctx = DeviceCtx::new(self.l0, &self.shared_ctx).map_err(|rc| rc_err(rc, "ctx create"))?;
        ctx.bind().map_err(|rc| rc_err(rc, "ctx bind"))?;
        let spec = &self.rs.specs[rank];
        let weights = loader::load_rank(&self.file, spec, gpu)?;
        let hidden = weights.hidden_size;
        let init = RankInit {
            rank,
            l0_index: self.l0,
            expert_base: spec.experts.start,
            n_router: spec.geo.n_experts,
            lm_rows: spec.vocab_rows.len(),
            total_blocks: self.rs.total_blocks,
            max_ctx: self.rs.max_ctx,
            gdn_slots: self.rs.gdn_slots,
            check_replicated: self.rs.check_replicated,
        };
        let lm_bytes = init.lm_rows * 4;
        self.state = Some(RankState::new(gpu, weights, init, self.rs.coord.clone(), self.rs.ids.clone())?);
        // Receive buffers: two all-reduce slots (one chunk of M_CAP rows) and the gather target (logits half).
        let ar = M_CAP * hidden * 4;
        let rx = [
            ctx.rx_alloc(ar).map_err(|rc| rc_err(rc, "rx alloc"))?,
            ctx.rx_alloc(ar).map_err(|rc| rc_err(rc, "rx alloc"))?,
        ];
        let g = ctx.rx_alloc(lm_bytes.max(16)).map_err(|rc| rc_err(rc, "gather rx alloc"))?;
        self.rx = vec![rx[0], rx[1], g];
        let x = &self.rs.xch;
        x.addrs.lock().map_err(|_| anyhow!("rx exchange mutex poisoned"))?[rank] = [rx[0] as usize, rx[1] as usize, g as usize];
        let bound = drain_bound_from_env();
        let deadline = Instant::now() + bound;
        let peer = loop {
            let p = x.addrs.lock().map_err(|_| anyhow!("rx exchange mutex poisoned"))?[1 - rank];
            if p[0] != 0 {
                break p;
            }
            if x.abort.load(Ordering::SeqCst) {
                bail!("peer rank failed during init");
            }
            if Instant::now() > deadline {
                // Moment site mc.rx_exchange: the peer's addresses never arrived within the bound.
                let detail = format!("rank={rank} bound_ms={}", bound.as_millis());
                laiath_engine_base::moment::deadline_miss("mc.rx_exchange", &detail, || Ok(vec![format!("rank={rank} peer_addr_seen=0")]));
                bail!("peer rx addresses never arrived (rank {rank})");
            }
            std::thread::sleep(Duration::from_millis(1));
        };
        self.link = Some(PeerLink {
            rank,
            ctx,
            sync: McSync::M2,
            own_rx: rx,
            peer_rx: [peer[0] as *mut c_void, peer[1] as *mut c_void],
            own_gather_rx: g,
            peer_gather_rx: peer[2] as *mut c_void,
        });
        Ok(())
    }

    /// One collective call: pre-drain, barrier, `body`, drain of the pushes, barrier, event reset (rank 0), barrier,
    /// `MC-COLL`. Any error marks the exchange aborted before it is returned, so the peer's barrier ends.
    fn collective_call<T>(
        &mut self, body: impl FnOnce(&mut RankState, &mut PrefillScratch, &dyn Collective, &mut StepComm) -> Result<T>,
    ) -> Result<T> {
        let rank = self.rank;
        let rs = self.rs.clone();
        let fault = self.fault.take();
        let (link, state, ps, sc) = (&self.link, &mut self.state, &mut self.ps, &mut self.sc);
        let r = (|| -> Result<T> {
            let link = link.as_ref().ok_or_else(|| anyhow!("rank {rank} backend not initialised"))?;
            let st = state.as_mut().ok_or_else(|| anyhow!("rank {rank} backend not initialised"))?;
            link.ctx.drain(rank as i32, -1).map_err(|rc| rc_err(rc, "pre drain"))?;
            rs.xch.barrier(rank)?;
            let fl = FaultLink { inner: link, fail_at: fault, seen: std::cell::Cell::new(0) };
            let v = body(st, ps, &fl, sc)?;
            let last = sc.last_id().map(|x| x as i32).unwrap_or(-1);
            link.ctx.drain(rank as i32, last).map_err(|rc| rc_err(rc, "drain"))?;
            rs.xch.barrier(rank)?;
            if rank == 0 {
                mc_peer::events_reset(sc.ids() as i32).map_err(|rc| rc_err(rc, "events_reset"))?;
            }
            rs.xch.barrier(rank)?;
            sc.end_call();
            Ok(v)
        })();
        if r.is_err() {
            rs.xch.abort.store(true, Ordering::SeqCst);
        }
        r
    }

    fn st(&mut self) -> Result<&mut RankState> {
        let rank = self.rank;
        self.state.as_mut().ok_or_else(|| anyhow!("rank {rank} backend not initialised"))
    }

    /// Copies one KV block of every FA layer (K, V and index rows) from block `src` to block `dst`.
    fn block_copy(&mut self, src: usize, dst: usize) -> Result<()> {
        let st = self.st()?;
        let total = st.mem.total_blocks;
        ensure!(src < total && dst < total, "block_copy {src} -> {dst}: outside the {total} blocks");
        let backing = st.mem.backing.clone();
        let words = backing.block_words();
        let idx_words = st.mem.geo.page * laiath_kernels::qwen4exp_indexer::IDX_ROW;
        let cp = |dst_p: *mut u16, src_p: *const u16, n: usize| -> Result<()> {
            // SAFETY: both addresses lie inside the pools of this card (block ids checked above).
            let rc = unsafe { laiath_kernels::gpu::laiath_gpu_memcpy_d2d(dst_p as *mut u8, src_p as *const u8, (n * 2) as i64) };
            ensure!(rc == 0, "block_copy d2d rc={rc}");
            Ok(())
        };
        for l in 0..st.mem.geo.fa_layers {
            unsafe {
                cp(backing.k_mut_ptr(l).add(dst * words), backing.k_ptr(l).add(src * words), words)?;
                cp(backing.v_mut_ptr(l).add(dst * words), backing.v_ptr(l).add(src * words), words)?;
                cp(backing.idx_mut_ptr(l).add(dst * idx_words), backing.idx_ptr(l).add(src * idx_words), idx_words)?;
            }
        }
        // SAFETY: FFI sync of the bound card's queue.
        ensure!(unsafe { laiath_kernels::gpu::laiath_gpu_sync() } == 0, "block_copy sync failed");
        Ok(())
    }
}

impl CardBackend for RankBackend {
    type Cmd = McCmd;

    fn init(&mut self, rank: usize, gpu: &GpuDevice) -> Result<()> {
        let r = self.init_inner(rank, gpu);
        if r.is_err() {
            self.rs.xch.abort.store(true, Ordering::SeqCst);
            if self.link.is_none() {
                let _ = mc_peer::ctx_unbind();
            }
        }
        r
    }

    fn exec(&mut self, rank: usize, gpu: &GpuDevice, cmd: McCmd) -> Result<RankOut> {
        match cmd {
            // The rank file is loaded in `init` (the path came with the backend, RT-49).
            McCmd::Load(_) => Ok(RankOut::default()),
            McCmd::Prefill { slot, ids, pos0, snap_at } => {
                let out = self.collective_call(|st, ps, comm, sc| prefill_step_sharded(st, ps, gpu, comm, sc, slot, &ids, pos0, snap_at))?;
                if let Some(stash) = out.stash {
                    self.stashes.insert(slot, stash);
                }
                let tokens = if rank == 0 { out.result.logits.iter().map(|f| f.to_bits()).collect() } else { Vec::new() };
                Ok(RankOut { pos: out.pos, tokens })
            }
            McCmd::Decode { slot, token, pos, want_logits } => {
                let out = self.collective_call(|st, _ps, comm, sc| decode_step_sharded(st, gpu, comm, sc, slot, token, pos, want_logits))?;
                let checks = out.checks.as_ref().map(|c| c.to_words()).unwrap_or_default();
                let row = (want_logits && rank == 0).then_some(out.result.logits.as_slice());
                let tokens = decode_reply_encode(out.result.next_token, row, &checks);
                Ok(RankOut { pos: out.pos, tokens })
            }
            McCmd::GdnSnapshot { slot, at, gdn_slot } => {
                let stash = self.stashes.get(&slot).filter(|s| s.pos == at);
                let st = self.state.as_mut().ok_or_else(|| anyhow!("rank {rank} backend not initialised"))?;
                let pool = st.mem.gdn_pool.clone();
                let hist = if let Some(stash) = stash {
                    stash_to_pool(stash, &pool, gdn_slot)?;
                    stash.ple_history.clone()
                } else {
                    let sl = st.mem.slot_mut(slot).ok_or_else(|| anyhow!("GdnSnapshot: slot {slot} is not open"))?;
                    ensure!(sl.session.pos == at, "GdnSnapshot: slot {slot} is at pos {}, no stash at {at}", sl.session.pos);
                    live_to_pool(&mut sl.gc, &pool, gdn_slot)?;
                    sl.gc.ple_history.clone()
                };
                self.snap_pos.insert(gdn_slot.0, at);
                self.ple_hist.insert(gdn_slot.0, hist);
                Ok(RankOut { pos: at, tokens: Vec::new() })
            }
            McCmd::GdnRestore { slot, from } => {
                let pos = *self.snap_pos.get(&from.0).ok_or_else(|| anyhow!("GdnRestore: pool slot {} holds no snapshot", from.0))?;
                let hist = self.ple_hist.get(&from.0).cloned().unwrap_or_default();
                let st = self.state.as_mut().ok_or_else(|| anyhow!("rank {rank} backend not initialised"))?;
                let pool = st.mem.gdn_pool.clone();
                let RankState { weights, mem, .. } = st;
                let sl = mem.open_slot(slot, weights, gpu)?;
                pool_to_live(&mut sl.gc, &pool, from)?;
                sl.session.pos = pos;
                sl.session.ple_history = hist.clone();
                sl.gc.ple_history = hist;
                Ok(RankOut { pos, tokens: Vec::new() })
            }
            McCmd::BlockCopy { src, dst } => {
                self.block_copy(src, dst)?;
                Ok(RankOut::default())
            }
            McCmd::SlotFree { slot } => {
                self.stashes.remove(&slot);
                self.st()?.mem.free_slot(slot)?;
                Ok(RankOut::default())
            }
            // The host `GdnSlotIds` is the only refcount; a worker pool slot is plain device storage addressed by id.
            McCmd::GdnRelease { .. } | McCmd::GdnIncRef { .. } => Ok(RankOut::default()),
        }
    }
}

impl McBackend for RankBackend {
    fn arm_coll_fault(&mut self, k: u32) {
        self.fault = Some(k);
    }
}

impl Drop for RankBackend {
    fn drop(&mut self) {
        // A worker thread that unwinds (panic) drops its backend: end the peer's wait at once (plan 2.3g).
        self.rs.xch.abort.store(true, Ordering::SeqCst);
        // Device memory (pools, scratch, stashes) is freed while the context is still bound; then the receive
        // buffers and the unbind.
        self.stashes.clear();
        self.ps = PrefillScratch::default();
        self.state = None;
        if let Some(link) = self.link.take() {
            // SAFETY: the buffers were allocated by this link's context and are freed once.
            unsafe {
                for p in self.rx.drain(..) {
                    link.ctx.free(p);
                }
            }
            let _ = mc_peer::ctx_unbind();
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::sync::atomic::{AtomicBool, Ordering};
    use std::sync::Condvar;

    /// Number of collectives the fake decode walks (81, like one decode call).
    const N_COLL: u32 = 81;

    /// Shared fake "network": per-rank collective progress plus a released flag (the host-signal of 2.3g).
    #[derive(Default)]
    struct Net {
        m: Mutex<[u32; 2]>,
        cv: Condvar,
        released: AtomicBool,
    }

    impl Net {
        fn release(&self) {
            self.released.store(true, Ordering::SeqCst);
            let _g = self.m.lock().unwrap();
            self.cv.notify_all();
        }
        /// Rank `r` reached collective `k`; wait until the peer did too or the net was released (20 s safety).
        fn sync(&self, r: usize, k: u32) {
            let mut g = self.m.lock().unwrap();
            g[r] = k + 1;
            self.cv.notify_all();
            let deadline = Instant::now() + Duration::from_secs(20);
            while g[1 - r] < k + 1 && !self.released.load(Ordering::SeqCst) {
                let left = deadline.saturating_duration_since(Instant::now());
                if left.is_zero() {
                    return;
                }
                g = self.cv.wait_timeout(g, left).unwrap().0;
            }
        }
    }

    struct FakeBackend {
        net: Arc<Net>,
        log: Arc<Mutex<Vec<String>>>,
        pos: HashMap<usize, usize>,
        fail_at: Option<u32>,
        decode_sleep: Duration,
        latch_fault: bool,
        /// The fake card's GDN pool: pool slot id -> position of the snapshot written into it (`GdnSnapshot`).
        snaps: Arc<Mutex<HashMap<u32, usize>>>,
    }

    impl FakeBackend {
        fn new(net: &Arc<Net>) -> (Self, Arc<Mutex<Vec<String>>>) {
            let log = Arc::new(Mutex::new(Vec::new()));
            let b = FakeBackend {
                net: net.clone(),
                log: log.clone(),
                pos: HashMap::new(),
                fail_at: None,
                decode_sleep: Duration::ZERO,
                latch_fault: false,
                snaps: Arc::new(Mutex::new(HashMap::new())),
            };
            (b, log)
        }
    }

    impl CardBackend for FakeBackend {
        type Cmd = McCmd;
        fn exec(&mut self, rank: usize, gpu: &GpuDevice, cmd: McCmd) -> Result<RankOut> {
            self.log.lock().unwrap().push(format!("{cmd:?}"));
            match cmd {
                McCmd::Prefill { slot, ids, pos0, .. } => {
                    // Like the real worker: a prefill at pos0 > 0 continues the slot's own session position.
                    if pos0 > 0 && self.pos.get(&slot) != Some(&pos0) {
                        return Err(anyhow!("prefill rank {rank}: slot {slot} session pos {:?} != command pos {pos0}", self.pos.get(&slot)));
                    }
                    let p = pos0 + ids.len();
                    self.pos.insert(slot, p);
                    Ok(RankOut { pos: p, tokens: vec![1] })
                }
                McCmd::Decode { slot, pos, want_logits, .. } => {
                    std::thread::sleep(self.decode_sleep);
                    if self.latch_fault {
                        gpu.latch_fault();
                    }
                    for k in 0..N_COLL {
                        if self.fail_at.take_if(|f| *f == k).is_some() {
                            return Err(anyhow!("injected failure at collective {k} (rank {rank})"));
                        }
                        self.net.sync(rank, k);
                    }
                    let p = pos + 1;
                    self.pos.insert(slot, p);
                    let row = [0.5f32, -1.0, 2.0];
                    let tokens = if want_logits && rank == 0 { decode_reply_encode(Some(7), Some(&row), &[]) } else { vec![7] };
                    Ok(RankOut { pos: p, tokens })
                }
                McCmd::GdnSnapshot { at, gdn_slot, .. } => {
                    self.snaps.lock().unwrap().insert(gdn_slot.0, at);
                    Ok(RankOut { pos: at, tokens: Vec::new() })
                }
                McCmd::GdnRestore { slot, from } => {
                    let at = *self
                        .snaps
                        .lock()
                        .unwrap()
                        .get(&from.0)
                        .ok_or_else(|| anyhow!("rank {rank}: pool slot {} holds no snapshot", from.0))?;
                    self.pos.insert(slot, at);
                    Ok(RankOut { pos: at, tokens: Vec::new() })
                }
                McCmd::SlotFree { slot } => {
                    self.pos.remove(&slot);
                    Ok(RankOut::default())
                }
                _ => Ok(RankOut::default()),
            }
        }
    }

    impl McBackend for FakeBackend {
        fn arm_coll_fault(&mut self, k: u32) {
            self.fail_at = Some(k);
        }
    }

    type Logs = [Arc<Mutex<Vec<String>>>; 2];

    fn mk(slots: u32, fault: Option<FaultSpec>, cfg: impl Fn(usize, &mut FakeBackend)) -> (McRuntime<FakeBackend>, Logs, Arc<Net>) {
        let net = Arc::new(Net::default());
        let (mut b0, l0) = FakeBackend::new(&net);
        let (mut b1, l1) = FakeBackend::new(&net);
        cfg(0, &mut b0);
        cfg(1, &mut b1);
        let n2 = net.clone();
        let rt = McRuntime::from_backends([b0, b1], [0, 1], slots, fault)
            .unwrap()
            .with_error_release(Box::new(move || n2.release()));
        (rt, [l0, l1], net)
    }

    type Pools = [Arc<Mutex<HashMap<u32, usize>>>; 2];

    /// Like `mk`, plus a handle on each fake card's GDN pool.
    fn mk_pools(slots: u32) -> (McRuntime<FakeBackend>, Logs, Pools) {
        let net = Arc::new(Net::default());
        let (b0, l0) = FakeBackend::new(&net);
        let (b1, l1) = FakeBackend::new(&net);
        let pools = [b0.snaps.clone(), b1.snaps.clone()];
        let rt = McRuntime::from_backends([b0, b1], [0, 1], slots, None).unwrap();
        (rt, [l0, l1], pools)
    }

    fn pos_of(log: &[String], needle: &str) -> usize {
        log.iter().position(|l| l.contains(needle)).unwrap_or_else(|| panic!("no `{needle}` in {log:?}"))
    }

    #[laiath_test_macros::laiath_test(
        wl="ALL", suite="Pre-Checkin,CI", tier="T1", status="active", needs_gpu="no",
        model="model-agnostic", feature="none", exe="none", api="none",
        judgment="deterministic-assert",
    )]
    #[test]
    fn decode_logits_reply_roundtrip() {
        let (mut rt, _l, _n) = mk(4, None, |_, _| {});
        rt.prefill(0, &[1, 2, 3], 0, StepOpts::default()).unwrap();
        // Flag off: reply unchanged, no logits row.
        let off = rt.decode(0, 9, 3, StepOpts::default()).unwrap();
        assert_eq!(off.out.next_token, Some(7));
        assert!(off.out.logits.is_empty());
        // Flag on: rank 0's row comes back bit-exact next to the token.
        let on = rt.decode(0, 9, 4, StepOpts { want_logits: true, ..StepOpts::default() }).unwrap();
        assert_eq!(on.out.next_token, Some(7));
        assert_eq!(on.out.logits, vec![0.5f32, -1.0, 2.0]);
        // Pure layout: checks words follow the row; a short row (declared 3, two present) is an error.
        let w = decode_reply_encode(Some(5), Some(&[1.0, 2.0, 3.0]), &[11, 12]);
        let (n, row, cw) = decode_reply_parse(&w, true).unwrap();
        assert_eq!((n, row, cw), (Some(5), vec![1.0, 2.0, 3.0], &[11u32, 12][..]));
        assert_eq!(decode_reply_encode(Some(5), None, &[11]), vec![5, 11], "flag-off layout is [token, checks...]");
        assert!(decode_reply_parse(&w[..w.len() - 4], true).is_err(), "negative control: truncated logits row");
        assert!(decode_reply_parse(&[5], true).is_err());
    }

    #[laiath_test_macros::laiath_test(
        wl="ALL", suite="Pre-Checkin,CI", tier="T1", status="active", needs_gpu="no",
        model="model-agnostic", feature="none", exe="none", api="none",
        judgment="deterministic-assert",
    )]
    #[test]
    fn lockstep_same_cmds() {
        let (mut rt, logs, _n) = mk(4, None, |_, _| {});
        let s = rt.prefill(0, &[1, 2, 3], 0, StepOpts::default()).unwrap();
        assert_eq!(s.pos, [3, 3]);
        let s = rt.decode(0, 9, 3, StepOpts::default()).unwrap();
        assert_eq!(s.pos, [4, 4]);
        assert_eq!(s.out.next_token, Some(7));
        rt.slot_cmd(McCmd::SlotFree { slot: 0 }).unwrap();
        let (a, b) = (logs[0].lock().unwrap().clone(), logs[1].lock().unwrap().clone());
        assert_eq!(a.len(), 3);
        assert_eq!(a, b, "both workers see the same command sequence");
    }

    #[laiath_test_macros::laiath_test(
        wl="ALL", suite="Pre-Checkin,CI", tier="T1", status="active", needs_gpu="no",
        model="model-agnostic", feature="none", exe="none", api="none",
        judgment="deterministic-assert",
    )]
    #[test]
    fn worker_error_releases_peer() {
        let (rt, logs, _n) = mk(4, None, |r, b| {
            if r == 1 {
                b.fail_at = Some(40);
            }
        });
        let mut rt = rt.with_drain_bound(Duration::from_secs(5));
        let t0 = Instant::now();
        let e = rt.decode(0, 9, 0, StepOpts::default()).err().expect("decode must fail");
        assert!(t0.elapsed() < Duration::from_secs(5), "returned within the drain bound");
        assert!(format!("{e:#}").contains("rank 1"), "{e:#}");
        assert!(rt.is_failed());
        // rank 0 was released (it replied, i.e. its worker is free), and the next call is refused.
        assert!(rt.decode(0, 9, 0, StepOpts::default()).is_err());
        assert_eq!(logs[0].lock().unwrap().len(), 1, "no further command reached rank 0");
    }

    #[laiath_test_macros::laiath_test(
        wl="ALL", suite="Pre-Checkin,CI", tier="T1", status="active", needs_gpu="no",
        model="model-agnostic", feature="none", exe="none", api="none",
        judgment="deterministic-assert",
    )]
    #[test]
    fn gdn_release_queued_before_next_cmd() {
        let (mut rt, logs, _n) = mk(4, None, |_, _| {});
        let a = rt.gdn_alloc(&mut || false).unwrap().unwrap();
        let b = rt.gdn_alloc(&mut || false).unwrap().unwrap();
        let q = rt.gdn_release_sender();
        let h = std::thread::spawn(move || {
            q.push(&[a]);
            q.push(&[b]);
        });
        h.join().unwrap();
        rt.decode(0, 9, 0, StepOpts::default()).unwrap();
        let (l0, l1) = (logs[0].lock().unwrap().clone(), logs[1].lock().unwrap().clone());
        assert_eq!(l0, l1);
        assert!(pos_of(&l0, "GdnRelease") < pos_of(&l0, "Decode"));
        assert!(l0[0].contains(&format!("{a:?}")) && l0[0].contains(&format!("{b:?}")), "{l0:?}");
        assert_eq!(rt.gdn_refs(a), 0);
        assert_eq!(rt.gdn_refs(b), 0);
    }

    #[laiath_test_macros::laiath_test(
        wl="ALL", suite="Pre-Checkin,CI", tier="T1", status="active", needs_gpu="no",
        model="model-agnostic", feature="none", exe="none", api="none",
        judgment="deterministic-assert",
    )]
    #[test]
    fn gdn_alloc_evicts_one_and_releases_first() {
        let (mut rt, logs, _n) = mk(4, None, |_, _| {});
        let ids: Vec<GdnSlotId> = (0..4).map(|_| rt.gdn_alloc(&mut || false).unwrap().unwrap()).collect();
        assert!(rt.gdn_alloc(&mut || false).unwrap().is_none(), "nothing evictable");
        let q = rt.gdn_release_sender();
        let victim = ids[2];
        let mut evictions = 0;
        let got = rt
            .gdn_alloc(&mut || {
                evictions += 1;
                q.push(&[victim]);
                true
            })
            .unwrap()
            .unwrap();
        assert_eq!(evictions, 1);
        assert_eq!(got, victim);
        rt.slot_cmd(McCmd::GdnSnapshot { slot: 0, at: 64, gdn_slot: got }).unwrap();
        for l in &logs {
            let l = l.lock().unwrap().clone();
            assert!(pos_of(&l, "GdnRelease") < pos_of(&l, "GdnSnapshot"), "{l:?}");
        }
        assert_eq!(rt.session_mirror(0).snaps, vec![(64, got)]);
    }

    #[laiath_test_macros::laiath_test(
        wl="ALL", suite="Pre-Checkin,CI", tier="T1", status="active", needs_gpu="no",
        model="model-agnostic", feature="none", exe="none", api="none",
        judgment="deterministic-assert",
    )]
    #[test]
    fn gdn_inc_ref_mirrored() {
        let (mut rt, logs, _n) = mk(4, None, |_, _| {});
        let id = rt.gdn_alloc(&mut || false).unwrap().unwrap();
        rt.gdn_inc_ref(id).unwrap();
        assert_eq!(rt.gdn_refs(id), 2);
        rt.slot_cmd(McCmd::GdnRelease { slots: vec![id] }).unwrap();
        assert_eq!(rt.gdn_refs(id), 1, "one release keeps the slot allocated");
        rt.slot_cmd(McCmd::GdnRelease { slots: vec![id] }).unwrap();
        assert_eq!(rt.gdn_refs(id), 0, "the second release frees it");
        for l in &logs {
            let l = l.lock().unwrap().clone();
            assert_eq!(l.len(), 3, "{l:?}");
            assert!(l[0].contains("GdnIncRef") && l[1].contains("GdnRelease") && l[2].contains("GdnRelease"), "{l:?}");
        }
    }

    #[laiath_test_macros::laiath_test(
        wl="ALL", suite="Pre-Checkin,CI", tier="T1", status="active", needs_gpu="no",
        model="model-agnostic", feature="none", exe="none", api="none",
        judgment="deterministic-assert",
    )]
    #[test]
    fn drain_bound_not_armed_on_healthy_call() {
        let (rt, _l, _n) = mk(4, None, |_, b| b.decode_sleep = Duration::from_secs(3));
        let mut rt = rt.with_drain_bound(Duration::from_secs(1));
        rt.decode(0, 9, 0, StepOpts::default()).expect("a slow healthy call is not bounded by the drain bound");
        assert!(!rt.is_failed());
    }

    #[laiath_test_macros::laiath_test(
        wl="ALL", suite="Pre-Checkin,CI", tier="T1", status="active", needs_gpu="no",
        model="model-agnostic", feature="none", exe="none", api="none",
        judgment="deterministic-assert",
    )]
    #[test]
    fn worker_fault_flag_is_error() {
        let (rt, _l, _n) = mk(4, None, |r, b| b.latch_fault = r == 1);
        let mut rt = rt.with_drain_bound(Duration::from_secs(5));
        let e = rt.decode(0, 9, 0, StepOpts::default()).err().expect("latched fault is an error");
        assert!(format!("{e:#}").contains("fault"), "{e:#}");
        assert!(rt.is_failed());
        assert!(rt.decode(0, 9, 0, StepOpts::default()).is_err());
    }

    #[laiath_test_macros::laiath_test(
        wl="ALL", suite="Pre-Checkin,CI", tier="T1", status="active", needs_gpu="no",
        model="model-agnostic", feature="none", exe="none", api="none",
        judgment="deterministic-assert",
    )]
    #[test]
    fn slot_ids_mirrored() {
        // alloc -> snapshot -> fork (restore into a second slot) -> block copy -> free: every command reaches both
        // workers with identical ids and order.
        let (mut rt, logs, _n) = mk(4, None, |_, _| {});
        let a = rt.gdn_alloc(&mut || false).unwrap().unwrap();
        rt.slot_cmd(McCmd::GdnSnapshot { slot: 0, at: 64, gdn_slot: a }).unwrap();
        rt.gdn_inc_ref(a).unwrap();
        rt.slot_cmd(McCmd::GdnRestore { slot: 1, from: a }).unwrap();
        rt.slot_cmd(McCmd::BlockCopy { src: 5, dst: 9 }).unwrap();
        rt.slot_cmd(McCmd::SlotFree { slot: 1 }).unwrap();
        rt.slot_cmd(McCmd::SlotFree { slot: 0 }).unwrap();
        let b = rt.gdn_alloc(&mut || false).unwrap().unwrap();
        assert_ne!(a, b, "a live id is not handed out twice");
        let (l0, l1) = (logs[0].lock().unwrap().clone(), logs[1].lock().unwrap().clone());
        assert_eq!(l0, l1, "both workers see identical commands and ids");
        assert_eq!(l0.len(), 6, "{l0:?}");
        assert!(l0[0].contains("GdnSnapshot") && l0[0].contains(&format!("{a:?}")), "{l0:?}");
        assert!(l0[2].contains("GdnRestore") && l0[2].contains(&format!("{a:?}")), "{l0:?}");
        assert!(l0[3].contains("BlockCopy") && l0[3].contains("src: 5") && l0[3].contains("dst: 9"), "{l0:?}");
        assert_eq!(rt.session_mirror(0).snaps, Vec::new(), "SlotFree clears the mirror");
    }

    #[laiath_test_macros::laiath_test(
        wl="ALL", suite="Pre-Checkin,CI", tier="T1", status="active", needs_gpu="no",
        model="model-agnostic", feature="none", exe="none", api="none",
        judgment="deterministic-assert",
    )]
    #[test]
    fn session_pos_lockstep() {
        use laiath_cache::cache::{GdnGeometry, Session};
        let mut sess = Session::new_paged(&[laiath_cache::LayerType::FullAttention], 1, 8, 16, GdnGeometry::NONE);
        let (mut rt, _logs, _n) = mk(4, None, |_, _| {});
        let prompt: Vec<u32> = (0..10).collect();
        let mut done = 0usize;
        for chunk in prompt.chunks(4) {
            let step = rt.prefill(0, chunk, done, StepOpts::default()).unwrap();
            advance_driver_session(&mut sess, &step, chunk).unwrap();
            done += chunk.len();
            assert_eq!([sess.pos; 2], step.pos, "driver pos == both worker pos after a prefill chunk");
            assert_eq!(sess.pos, done);
        }
        for i in 0..5 {
            let step = rt.decode(0, 9, sess.pos, StepOpts::default()).unwrap();
            advance_driver_session(&mut sess, &step, &[9]).unwrap();
            assert_eq!([sess.pos; 2], step.pos);
            assert_eq!(sess.pos, prompt.len() + i + 1);
        }
        assert_eq!(sess.pos, prompt.len() + 5);
        // A forced mismatch is an Err and leaves the session untouched.
        let mut step = rt.decode(0, 9, sess.pos, StepOpts::default()).unwrap();
        step.pos[1] += 1;
        let before = sess.pos;
        assert!(advance_driver_session(&mut sess, &step, &[9]).is_err());
        assert_eq!(sess.pos, before);
    }

    #[laiath_test_macros::laiath_test(
        wl="ALL", suite="Pre-Checkin,CI", tier="T1", status="active", needs_gpu="no",
        model="model-agnostic", feature="none", exe="none", api="none",
        judgment="deterministic-assert",
    )]
    #[test]
    fn gdn_release_mirrored() {
        use std::collections::BTreeMap;
        let (mut rt, logs, pools) = mk_pools(4);
        // Evictions are pushed from a second thread (the radix hook runs on whichever thread evicts).
        let (req_tx, req_rx) = channel::<GdnSlotId>();
        let (ack_tx, ack_rx) = channel::<()>();
        let q = rt.gdn_release_sender();
        let pusher = std::thread::spawn(move || {
            for id in req_rx {
                q.push(&[id]);
                ack_tx.send(()).unwrap();
            }
        });
        // Live snapshots `(session tag, id)`, oldest first; one host reference each.
        let mut holders: VecDeque<(usize, GdnSlotId)> = VecDeque::new();
        let check = |rt: &McRuntime<FakeBackend>, holders: &VecDeque<(usize, GdnSlotId)>| {
            for id in (0..4).map(GdnSlotId) {
                let want = holders.iter().filter(|(_, h)| *h == id).count() as u32;
                assert_eq!(rt.gdn_refs(id), want, "host refs of slot {}", id.0);
            }
            assert_eq!(rt.gdn_ref_sum(), holders.len() as u64);
            assert_eq!(*pools[0].lock().unwrap(), *pools[1].lock().unwrap(), "both fake pools are equal");
        };
        let mut reused = 0;
        let mut seen: Vec<GdnSlotId> = Vec::new();
        for i in 0..6usize {
            let at = 64 * (i + 1);
            let id = rt
                .gdn_alloc(&mut || {
                    let Some((_, victim)) = holders.pop_front() else { return false };
                    req_tx.send(victim).unwrap();
                    ack_rx.recv().unwrap();
                    true
                })
                .unwrap()
                .expect("an evictable holder frees an id");
            if seen.contains(&id) {
                reused += 1;
            }
            seen.push(id);
            rt.slot_cmd(McCmd::GdnSnapshot { slot: 0, at, gdn_slot: id }).unwrap();
            holders.push_back((i, id));
            check(&rt, &holders);
            for p in &pools {
                assert_eq!(p.lock().unwrap().get(&id.0), Some(&at), "slot {} carries session {i}'s snapshot only", id.0);
            }
        }
        assert_eq!(reused, 2, "6 snapshots on 4 slots reuse 2 evicted ids");
        let (l0, l1) = (logs[0].lock().unwrap().clone(), logs[1].lock().unwrap().clone());
        assert_eq!(l0, l1, "both workers see the same release / snapshot order");
        assert_eq!(l0.iter().filter(|l| l.contains("GdnRelease")).count(), 2);
        drop(req_tx);
        pusher.join().unwrap();

        // RT-47: entry B inherits entry A's slot with an inc_ref; the slot is only reused after both let go.
        let (mut rt, logs, _pools) = mk_pools(4);
        let mut entries: BTreeMap<&str, Vec<GdnSlotId>> = BTreeMap::new();
        let refs_equal = |rt: &McRuntime<FakeBackend>, entries: &BTreeMap<&str, Vec<GdnSlotId>>| {
            assert_eq!(rt.gdn_ref_sum(), entries.values().map(|v| v.len() as u64).sum::<u64>(), "host refs == sum of entry refs");
        };
        let s = rt.gdn_alloc(&mut || false).unwrap().unwrap();
        rt.slot_cmd(McCmd::GdnSnapshot { slot: 0, at: 64, gdn_slot: s }).unwrap();
        entries.insert("A", vec![s]);
        refs_equal(&rt, &entries);
        rt.gdn_inc_ref(s).unwrap();
        entries.insert("B", vec![s]);
        refs_equal(&rt, &entries);
        assert_eq!(rt.gdn_refs(s), 2);
        // A is evicted: the slot stays allocated for B.
        rt.slot_cmd(McCmd::GdnRelease { slots: entries.remove("A").unwrap() }).unwrap();
        refs_equal(&rt, &entries);
        let others: Vec<GdnSlotId> = (0..3).map(|_| rt.gdn_alloc(&mut || false).unwrap().unwrap()).collect();
        assert!(!others.contains(&s), "the slot held by B is not reallocated");
        assert!(rt.gdn_alloc(&mut || false).unwrap().is_none(), "pool is full while B holds the slot");
        entries.insert("C", others);
        refs_equal(&rt, &entries);
        // B is evicted: now the id is free and handed out again.
        rt.slot_cmd(McCmd::GdnRelease { slots: entries.remove("B").unwrap() }).unwrap();
        refs_equal(&rt, &entries);
        assert_eq!(rt.gdn_alloc(&mut || false).unwrap(), Some(s), "the id is reused after the last holder released it");
        let (l0, l1) = (logs[0].lock().unwrap().clone(), logs[1].lock().unwrap().clone());
        assert_eq!(l0, l1);
        assert!(l0.iter().any(|l| l.contains("GdnIncRef")) && l0.iter().filter(|l| l.contains("GdnRelease")).count() == 2, "{l0:?}");
    }

    #[laiath_test_macros::laiath_test(
        wl="ALL", suite="Pre-Checkin,CI", tier="T1", status="active", needs_gpu="no",
        model="model-agnostic", feature="none", exe="none", api="none",
        judgment="deterministic-assert",
    )]
    #[test]
    fn radix_hit_restore_sequence() {
        // Session 1 prefills 130 tokens with a snapshot at 64 and finishes (its snapshot is now owned by a radix entry).
        let (mut rt, logs, _pools) = mk_pools(4);
        let ids: Vec<u32> = (0..130).collect();
        let a = rt.gdn_alloc(&mut || false).unwrap().unwrap();
        rt.prefill(0, &ids[..64], 0, StepOpts::default()).unwrap();
        rt.slot_cmd(McCmd::GdnSnapshot { slot: 0, at: 64, gdn_slot: a }).unwrap();
        let taken = rt.session_snaps_take(0);
        assert_eq!(taken, vec![(64, a)], "the entry takes the session's snapshot with its reference");
        assert_eq!(rt.gdn_refs(a), 1);
        rt.prefill(0, &ids[64..], 64, StepOpts::default()).unwrap();
        rt.slot_cmd(McCmd::SlotFree { slot: 0 }).unwrap();
        // Session 2 hits the entry at 64: restore, then prefill the suffix from pos0 = matched.
        rt.slot_cmd(McCmd::GdnRestore { slot: 0, from: a }).unwrap();
        let step = rt.prefill(0, &ids[64..], 64, StepOpts::default()).unwrap();
        assert_eq!(step.pos, [130, 130], "both workers continue from the restored position");
        for l in &logs {
            let l = l.lock().unwrap().clone();
            let (r, p) = (pos_of(&l, "GdnRestore"), l.iter().rposition(|x| x.contains("Prefill")).unwrap());
            assert!(r < p, "restore comes before the suffix prefill: {l:?}");
            assert!(l[p].contains("pos0: 64"), "{}", l[p]);
            assert!(l[r].contains(&format!("{a:?}")) && l[r].contains("slot: 0"), "{}", l[r]);
        }
        // Negative control 1: the hit's snapshot slot was released (evicted): the restore is refused on the host and
        // reaches neither worker (never a silent cold prefill from stale pool bytes).
        rt.slot_cmd(McCmd::SlotFree { slot: 0 }).unwrap();
        rt.slot_cmd(McCmd::GdnRelease { slots: vec![a] }).unwrap();
        let n_before = logs[0].lock().unwrap().len();
        let e = rt.slot_cmd(McCmd::GdnRestore { slot: 0, from: a }).err().expect("restore of a released slot is refused");
        assert!(format!("{e:#}").contains("not live"), "{e:#}");
        assert!(!rt.is_failed(), "a host-side refusal does not fail the runtime");
        for l in &logs {
            assert_eq!(l.lock().unwrap().len(), n_before, "the refused restore reached no worker");
        }
        // Negative control 2: a prefill at pos0 > 0 without a restore is an error (the fake continues the slot's position).
        let (mut rt2, _l2, _p2) = mk_pools(4);
        assert!(rt2.prefill(0, &ids[64..], 64, StepOpts::default()).is_err(), "no restore -> no continuation");
    }

    #[laiath_test_macros::laiath_test(
        wl="ALL", suite="Pre-Checkin,CI", tier="T1", status="active", needs_gpu="no",
        model="model-agnostic", feature="none", exe="none", api="none",
        judgment="deterministic-assert",
    )]
    #[test]
    fn barrier_waits_healthy_peer_past_old_bound() {
        // The wait is bounded by LAIATH_MC_ERROR_DRAIN_S only (plan 2.3g), not by a fixed constant.
        // SAFETY: the unit tests of this crate run with --test-threads=1; no other thread reads the environment.
        unsafe { std::env::set_var("LAIATH_MC_ERROR_DRAIN_S", "5") };
        let xch = Arc::new(Exchange::default());
        // Healthy peer arrives after 2 s (well inside the 5 s bound): rank 0 returns Ok.
        let x1 = xch.clone();
        let h = std::thread::spawn(move || {
            std::thread::sleep(Duration::from_secs(2));
            x1.barrier(1)
        });
        let t0 = Instant::now();
        xch.barrier(0).expect("a healthy peer that arrives late never fails the wait");
        assert!(t0.elapsed() >= Duration::from_millis(1500), "rank 0 really waited: {:?}", t0.elapsed());
        h.join().unwrap().unwrap();
        // Negative control: with `abort` set by the peer, rank 0 returns Err at once, long before the bound.
        let xch = Arc::new(Exchange::default());
        let x1 = xch.clone();
        let h = std::thread::spawn(move || {
            std::thread::sleep(Duration::from_millis(100));
            x1.abort.store(true, Ordering::SeqCst);
        });
        let t0 = Instant::now();
        assert!(xch.barrier(0).is_err(), "abort ends the wait with an error");
        assert!(t0.elapsed() < Duration::from_secs(2), "abort ends the wait well before the 5 s bound: {:?}", t0.elapsed());
        h.join().unwrap();
        unsafe { std::env::remove_var("LAIATH_MC_ERROR_DRAIN_S") };
    }
}
