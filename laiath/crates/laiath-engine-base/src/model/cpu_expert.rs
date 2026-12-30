// Copyright (C) 2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0

//! CPU-side expert compute for host-tier experts (dGPU 3-tier SMoE). Task `10-20-smoe-cpu-expert-impl`, WP-E1.
//!
//! Host state and pure decision logic of the CPU expert path (plan §3.3-§3.5, §3.7, §12 RT-2): knob parsing, init
//! decision + echo, per-layer eligibility, the auto enable policy, window seq/parity, the `CpuWindow` guard, the
//! maintenance idle/drain decisions, join-timeout latch, stats lines. Everything except `CpuBuffers` is sycl-free so the
//! unit tests run without features; FFI calls live in the callers (WP-E2a/E2b) and `laiath-kernels`.
//!
//! Lock order (RT-10): the `Mutex`es here are never held across `with_decode_ssd_pool`; the only legal order is
//! pool lock -> CpuExpert (idle check, policy feed).

use std::collections::{BTreeMap, BTreeSet};
use std::sync::atomic::{AtomicBool, AtomicPtr, AtomicU32, Ordering};
use std::sync::{Arc, Mutex, OnceLock};
use std::time::{Duration, Instant};

// ---------------------------------------------------------------------------------------------------------------------
// Knobs (plan §3.3)
// ---------------------------------------------------------------------------------------------------------------------

/// `LAIATH_MOE_CPU_EXPERTS`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum CpuGate {
    Off,
    Auto,
    Force,
}

/// `LAIATH_MOE_CPU_EXPERTS_NUMERICS`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum CpuNumerics {
    Int8,
    F32,
}

/// `LAIATH_MOE_CPU_EXPERTS_DIAG`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum CpuDiag {
    None,
    Sync,
    NoDrain,
    Verify,
    NoCombine,
}

impl CpuNumerics {
    pub fn as_str(self) -> &'static str {
        match self {
            CpuNumerics::Int8 => "int8",
            CpuNumerics::F32 => "f32",
        }
    }
}

impl CpuDiag {
    pub fn as_str(self) -> &'static str {
        match self {
            CpuDiag::None => "none",
            CpuDiag::Sync => "sync",
            CpuDiag::NoDrain => "nodrain",
            CpuDiag::Verify => "verify",
            CpuDiag::NoCombine => "nocombine",
        }
    }
}

/// unset/`0`/`off` -> Off; `1`/`on`/`auto` -> Auto; `force` -> Force; anything else -> Off plus the offending value (warn).
pub fn parse_gate(v: Option<&str>) -> (CpuGate, Option<String>) {
    match v.map(|s| s.trim().to_ascii_lowercase()).as_deref() {
        None | Some("") | Some("0") | Some("off") => (CpuGate::Off, None),
        Some("1") | Some("on") | Some("auto") => (CpuGate::Auto, None),
        Some("force") => (CpuGate::Force, None),
        Some(other) => (CpuGate::Off, Some(other.to_string())),
    }
}

/// unset/`int8` -> Int8; `f32` -> F32; anything else -> Int8 plus the offending value.
pub fn parse_numerics(v: Option<&str>) -> (CpuNumerics, Option<String>) {
    match v.map(|s| s.trim().to_ascii_lowercase()).as_deref() {
        None | Some("") | Some("int8") => (CpuNumerics::Int8, None),
        Some("f32") => (CpuNumerics::F32, None),
        Some(other) => (CpuNumerics::Int8, Some(other.to_string())),
    }
}

/// unset/`none` -> None; `sync` | `nodrain` | `verify` | `nocombine`; anything else -> None plus the offending value.
pub fn parse_diag(v: Option<&str>) -> (CpuDiag, Option<String>) {
    match v.map(|s| s.trim().to_ascii_lowercase()).as_deref() {
        None | Some("") | Some("none") => (CpuDiag::None, None),
        Some("sync") => (CpuDiag::Sync, None),
        Some("nodrain") => (CpuDiag::NoDrain, None),
        Some("verify") => (CpuDiag::Verify, None),
        Some("nocombine") => (CpuDiag::NoCombine, None),
        Some(other) => (CpuDiag::None, Some(other.to_string())),
    }
}

/// CPU list `"0-3,8,10-11"` -> sorted, deduplicated ids. Unset/empty -> `Ok(None)` (auto selection by the pool);
/// malformed -> `Err(value)`.
pub fn parse_cpu_list(v: Option<&str>) -> Result<Option<Vec<usize>>, String> {
    let s = match v.map(str::trim) {
        None | Some("") => return Ok(None),
        Some(s) => s,
    };
    let bad = || s.to_string();
    let mut set = BTreeSet::new();
    for part in s.split(',') {
        let part = part.trim();
        if let Some((a, b)) = part.split_once('-') {
            let (a, b) = (a.trim().parse::<usize>().map_err(|_| bad())?, b.trim().parse::<usize>().map_err(|_| bad())?);
            if a > b {
                return Err(bad());
            }
            set.extend(a..=b);
        } else {
            set.insert(part.parse::<usize>().map_err(|_| bad())?);
        }
    }
    Ok(Some(set.into_iter().collect()))
}

// ---------------------------------------------------------------------------------------------------------------------
// Init decision + eligibility (plan §3.3, Q2)
// ---------------------------------------------------------------------------------------------------------------------

/// `LAIATH_MOE_CPU_EXPERTS_PROMOTE_AFTER`: unset/empty/`0` -> off; 2..=64 -> `Some(n)`; anything else -> off plus the
/// offending value (the caller warns and sets `bad_knob`).
pub fn parse_promote_after(v: Option<&str>) -> (Option<u16>, Option<String>) {
    match v.map(str::trim) {
        None | Some("") | Some("0") => (None, None),
        Some(s) => match s.parse::<u16>() {
            Ok(n) if (2..=64).contains(&n) => (Some(n), None),
            _ => (None, Some(s.to_string())),
        },
    }
}

/// The OR of the four malformed-knob inputs of the init decision (NUMERICS, DIAG, CPUS, PROMOTE_AFTER).
#[cfg_attr(not(any(test, feature = "sycl")), allow(dead_code))]
pub(crate) fn bad_knob_of(num_warn: bool, diag_warn: bool, cpus_err: bool, promote_warn: bool) -> bool {
    num_warn || diag_warn || cpus_err || promote_warn
}

/// Everything the init decision reads. `bad_knob` = a malformed NUMERICS / CPUS / DIAG / PROMOTE_AFTER value.
#[derive(Clone, Copy, Debug)]
pub struct InitInputs {
    pub gate: CpuGate,
    pub gate_warn: bool,
    pub bad_knob: bool,
    pub table_active: bool,
    /// Qwen4Moe dGPU tiered boot without a device table: the stream path may use the CPU experts (C-ACT).
    pub stream_ok: bool,
    pub avxvnni: bool,
}

/// `Ok(())` -> the path may be on; `Err(reason)` -> off with that `reason=`:
/// `bad_value` | `gate_off` | `table_off` | `no_avxvnni` | `pool_start`. `pool_start` runs only when every other check
/// passed (it spawns the workers) and returns whether they started.
pub fn init_decision(i: &InitInputs, pool_start: impl FnOnce() -> bool) -> Result<(), &'static str> {
    if i.gate_warn {
        return Err("bad_value");
    }
    if i.gate == CpuGate::Off {
        return Err("gate_off");
    }
    if i.bad_knob {
        return Err("bad_value");
    }
    if !(i.table_active || i.stream_ok) {
        return Err("table_off");
    }
    if !i.avxvnni {
        return Err("no_avxvnni");
    }
    if !pool_start() {
        return Err("pool_start");
    }
    Ok(())
}

/// Per-layer eligibility (Q2): gate/up dtype 12 and layer down dtype 13 or 14; every other layer keeps the PCIe path.
pub fn layer_eligible(gate_dtype: u32, up_dtype: u32, down_dtype: u32) -> bool {
    gate_dtype == 12 && up_dtype == 12 && (down_dtype == 13 || down_dtype == 14)
}

pub struct InitEcho<'a> {
    pub on: bool,
    pub source: &'a str,
    pub force: bool,
    pub numerics: CpuNumerics,
    pub workers: usize,
    pub cpus: &'a str,
    pub bound: &'a str,
    pub diag: CpuDiag,
    pub reason: &'a str,
    pub promote_after: Option<u16>,
}

/// `[moe_cpu] init state= source= mode= numerics= workers= cpus= bound= isa= q_on= q_off= diag= reason= promote_after=` (DA-7).
pub fn init_line(e: &InitEcho) -> String {
    format!(
        "[moe_cpu] init state={} source={} mode={} numerics={} workers={} cpus={} bound={} isa=avxvnni q_on={} q_off={} diag={} reason={} promote_after={}",
        if e.on { "on" } else { "off" },
        e.source,
        if e.force { "force" } else { "auto" },
        e.numerics.as_str(),
        e.workers,
        e.cpus,
        e.bound,
        Q_ON,
        Q_OFF,
        e.diag.as_str(),
        e.reason,
        e.promote_after.map_or_else(|| "off".to_string(), |n| n.to_string())
    )
}

// ---------------------------------------------------------------------------------------------------------------------
// Enable policy (plan §3.4, DA-6)
// ---------------------------------------------------------------------------------------------------------------------

pub const Q_ON: f64 = 0.05;
pub const Q_OFF: f64 = 0.035;
/// Minimum decisions between two state changes.
pub const POLICY_DWELL: u32 = 2;
/// Lookups pooled before one decision: 64 AR tokens x 40 MoE layers x 8 experts (plan §14).
pub const POLICY_WINDOW_LOOKUPS: u64 = 20_480;

/// `q = d_host_reads / (d_host_reads + d_vram_reads)`; `None` when there were no lookups in the interval.
pub fn policy_q(d_host_reads: u64, d_vram_reads: u64) -> Option<f64> {
    let tot = d_host_reads + d_vram_reads;
    if tot == 0 {
        None
    } else {
        Some(d_host_reads as f64 / tot as f64)
    }
}

/// Auto policy state. `applied` is what `layer_active` reads; `latched` is the state decided by the last evaluation and
/// becomes `applied` at the next forward boundary only.
#[derive(Clone, Debug)]
pub struct Policy {
    force: bool,
    applied: bool,
    latched: bool,
    evals_since_change: u32,
    last_q: f64,
    acc_host: u64,
    acc_vram: u64,
}

impl Policy {
    /// Auto starts off; force starts on and ignores evaluations. The first auto evaluation may already change state.
    pub fn new(force: bool) -> Self {
        Policy { force, applied: force, latched: force, evals_since_change: POLICY_DWELL, last_q: 0.0, acc_host: 0, acc_vram: 0 }
    }

    /// Evaluate one scan-step interval; decides once the pooled window is full. Returns the newly latched state when it changed.
    pub fn evaluate(&mut self, d_host_reads: u64, d_vram_reads: u64) -> Option<bool> {
        if self.force {
            return None;
        }
        self.acc_host += d_host_reads;
        self.acc_vram += d_vram_reads;
        if self.acc_host + self.acc_vram < POLICY_WINDOW_LOOKUPS {
            return None;
        }
        let q = policy_q(self.acc_host, self.acc_vram)?;
        self.acc_host = 0;
        self.acc_vram = 0;
        self.last_q = q;
        let want = if q >= Q_ON {
            true
        } else if q < Q_OFF {
            false
        } else {
            self.latched
        };
        let can_change = self.evals_since_change >= POLICY_DWELL;
        self.evals_since_change = self.evals_since_change.saturating_add(1);
        if want != self.latched && can_change {
            self.latched = want;
            self.evals_since_change = 1; // the changing evaluation counts: the next change is allowed POLICY_DWELL decisions later
            return Some(want);
        }
        None
    }

    /// Forward boundary: apply the latched state. Returns the new state when it changed.
    pub fn apply_boundary(&mut self) -> Option<bool> {
        if self.applied != self.latched {
            self.applied = self.latched;
            Some(self.applied)
        } else {
            None
        }
    }

    pub fn applied(&self) -> bool {
        self.applied
    }

    pub fn latched(&self) -> bool {
        self.latched
    }

    pub fn last_q(&self) -> f64 {
        self.last_q
    }
}

/// `[moe_cpu] policy state=on|off q=<f> folds=<n> step=<n>`.
pub fn policy_line(on: bool, q: f64, folds: u64, step: u64) -> String {
    format!("[moe_cpu] policy state={} q={:.4} folds={} step={}", if on { "on" } else { "off" }, q, folds, step)
}

// ---------------------------------------------------------------------------------------------------------------------
// Maintenance decisions (plan §3.5, DA-3)
// ---------------------------------------------------------------------------------------------------------------------

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum MaintDecision {
    Proceed,
    /// A window is armed: return Ok without any table/host-slot change.
    DeferBusy,
}

pub fn maint_decision(idle: bool) -> MaintDecision {
    if idle {
        MaintDecision::Proceed
    } else {
        MaintDecision::DeferBusy
    }
}

/// Drain (`raw_copy_queue_wait_tiers`) at the end of `table_maintain` iff the step submitted an H2D AND (the state before
/// the step OR the state latched by this step's evaluation is on) AND diag != nodrain.
pub fn drain_decision(submitted_h2d: bool, state_before: bool, state_latched: bool, diag: CpuDiag) -> bool {
    submitted_h2d && (state_before || state_latched) && diag != CpuDiag::NoDrain
}

// ---------------------------------------------------------------------------------------------------------------------
// Buffer layout and growth (plan §3.2 §C1, §3.7)
// ---------------------------------------------------------------------------------------------------------------------

/// `CpuExpDesc` header: seq, n_slots, seq_len, hidden, ff, down_dtype, numerics, cap_slots (8 x u32).
pub const DESC_HEADER_BYTES: usize = 32;
/// `Slot { u32 tok; u32 j; u32 expert; f32 weight; u64 planes[13] }`.
pub const SLOT_BYTES: usize = 16 + 13 * 8;
/// `CpuExpResult` header: done_seq, n_rows.
pub const RES_HEADER_BYTES: usize = 8;

/// `seq_cap = max(8, max_concurrent * (K + 1))` rows.
pub fn seq_cap_for(max_concurrent: usize, mtp_k: usize) -> usize {
    8usize.max(max_concurrent * (mtp_k + 1))
}

static SEQ_CAP_HINT: std::sync::atomic::AtomicUsize = std::sync::atomic::AtomicUsize::new(0);

/// Process-wide `seq_cap_for(max_concurrent, K)` hint set by the engine before the tiered-pool init (plan §3.7).
pub fn set_seq_cap_hint(n: usize) {
    SEQ_CAP_HINT.store(n, Ordering::Relaxed);
}

pub fn desc_bytes(seq_cap: usize, cap_slots: usize, hidden: usize) -> usize {
    DESC_HEADER_BYTES + cap_slots * SLOT_BYTES + seq_cap * hidden * 4
}

pub fn res_bytes(seq_cap: usize, hidden: usize) -> usize {
    RES_HEADER_BYTES + seq_cap * hidden * 4
}

/// A larger `seq_len` than the buffers hold regrows them.
pub fn needs_regrow(seq_cap: usize, seq_len: usize) -> bool {
    seq_len > seq_cap
}

/// Regrow only after `laiath_gpu_sync()` (drained) and with the pool idle (DA-4).
pub fn regrow_allowed(idle: bool, drained: bool) -> bool {
    idle && drained
}

/// Window parity: window w reuses the buffers of window w-2.
pub fn parity(seq: u32) -> usize {
    (seq & 1) as usize
}

/// `done_seq` words (indexed by parity) the regrown result buffers start with, so the idle rule
/// `done_seq(parity(a)) == a` stays true for the last armed seq `a` (0 = none): the other parity holds `a - 1`.
pub fn regrow_done_words(a: u32) -> [u32; 2] {
    if a == 0 {
        return [0, 0];
    }
    let mut w = [0u32; 2];
    w[parity(a)] = a;
    w[1 - parity(a)] = a - 1;
    w
}

/// A joined window is usable only if the pool processed it: slots exported -> the pool reported all rows.
pub fn joined_valid(n_slots: u32, n_rows: u32, seq_len: usize) -> bool {
    n_slots == 0 || n_rows as usize == seq_len
}

/// Number of exported slot plane-0 pointers inside the ring `[lo, hi)` or vram `[lo, hi)` ranges
/// `(vram_lo, vram_hi, ring_lo, ring_hi)`; empty ranges never match, null pointers never match.
pub fn count_in_ranges(p0s: &[u64], ranges: (u64, u64, u64, u64)) -> u64 {
    let inr = |p: u64, lo: u64, hi: u64| lo < hi && p >= lo && p < hi;
    p0s.iter().filter(|&&p| p != 0 && (inr(p, ranges.0, ranges.1) || inr(p, ranges.2, ranges.3))).count() as u64
}

/// The host writes the desc header of window `seq` only after window `seq - 2` was joined (seq starts at 1).
pub fn header_write_allowed(seq: u32, joined_upto: u32) -> bool {
    seq <= 2 || joined_upto >= seq - 2
}

/// Reads `res[p].done_seq`; abstracted so the guard logic is testable without pinned memory.
pub trait DoneProbe: Send + Sync {
    fn done_seq(&self, parity: usize) -> u32;

    /// Worker rows for the deadline-miss MOMENT block (plan §17.3); the caller puts its leader row in front. `Err` is
    /// the `reason=<token>` of the block. Default: this probe has no pool to read.
    fn phases(&self) -> Result<Vec<String>, &'static str> {
        Err("no-phases")
    }
}

/// Production probe: pointers to the two pinned `CpuExpResult` headers (null before allocation -> 0).
#[derive(Default)]
pub struct PinnedDone {
    ptrs: [AtomicPtr<u32>; 2],
}

impl PinnedDone {
    pub fn set(&self, parity: usize, p: *mut u32) {
        self.ptrs[parity].store(p, Ordering::Release);
    }
}

impl DoneProbe for PinnedDone {
    fn done_seq(&self, parity: usize) -> u32 {
        let p = self.ptrs[parity].load(Ordering::Acquire);
        if p.is_null() {
            0
        } else {
            // SAFETY: points at the live pinned result header; written by the pool leader with release semantics.
            unsafe { std::ptr::read_volatile(p) }
        }
    }

    /// One row per pool worker (`w=<i> phase= seq= in_phase_ms= cpu=<bound>`); `pool-not-started` when the pool has no
    /// workers. Without `sycl` there is no pool: the trait default (`no-phases`) applies.
    #[cfg(feature = "sycl")]
    fn phases(&self) -> Result<Vec<String>, &'static str> {
        let ws = laiath_kernels::cpu_expert::pool_phases();
        if ws.is_empty() {
            return Err("pool-not-started");
        }
        let bound = laiath_kernels::cpu_expert::pool_bound();
        let mut rows = crate::moment::format_pool_rows("", &ws);
        rows.remove(0); // the empty leader row: the caller owns the leader row
        Ok(rows
            .into_iter()
            .enumerate()
            .map(|(i, r)| format!("{r} cpu={}", bound.get(i).copied().unwrap_or(-1)))
            .collect())
    }
}

/// Pinned window buffers (two parities). Allocated through `HostBuffer::new` (no `raw_malloc_host` exists).
#[cfg(feature = "sycl")]
pub struct CpuBuffers {
    desc: [laiath_kernels::gpu::HostBuffer; 2],
    res: [laiath_kernels::gpu::HostBuffer; 2],
    pub seq_cap: usize,
    pub cap_slots: usize,
    pub hidden: usize,
}

#[cfg(feature = "sycl")]
impl CpuBuffers {
    fn alloc_one(bytes: usize) -> Result<laiath_kernels::gpu::HostBuffer, String> {
        let b = laiath_kernels::gpu::HostBuffer::new(bytes).map_err(|e| format!("cpu_expert pinned alloc {bytes} B: {e:?}"))?;
        // SAFETY: freshly allocated `bytes` bytes; zeroed so desc.seq / done_seq start at 0.
        unsafe { std::ptr::write_bytes(b.as_mut_ptr(), 0, bytes) };
        Ok(b)
    }

    fn alloc(seq_cap: usize, n_used: usize, hidden: usize, done: &PinnedDone, armed: u32) -> Result<Self, String> {
        let cap_slots = seq_cap * n_used;
        let (db, rb) = (desc_bytes(seq_cap, cap_slots, hidden), res_bytes(seq_cap, hidden));
        let s = CpuBuffers {
            desc: [Self::alloc_one(db)?, Self::alloc_one(db)?],
            res: [Self::alloc_one(rb)?, Self::alloc_one(rb)?],
            seq_cap,
            cap_slots,
            hidden,
        };
        // Seed the done words before publishing them (F1): the idle rule must hold for the last armed seq.
        let words = regrow_done_words(armed);
        for p in 0..2 {
            // SAFETY: freshly allocated, zeroed result buffer of at least RES_HEADER_BYTES.
            unsafe { std::ptr::write_volatile(s.res[p].as_mut_ptr() as *mut u32, words[p]) };
        }
        done.set(0, s.res[0].as_mut_ptr() as *mut u32);
        done.set(1, s.res[1].as_mut_ptr() as *mut u32);
        Ok(s)
    }

    pub fn new(seq_cap: usize, n_used: usize, hidden: usize, done: &PinnedDone) -> Result<Self, String> {
        Self::alloc(seq_cap.max(8), n_used, hidden, done, 0)
    }

    /// Grow to hold `seq_len` rows. `Ok(false)` = nothing to do; `Err` = growth needed but not allowed now (caller must
    /// `laiath_gpu_sync()` and wait for idle first) or the allocation failed.
    pub fn regrow(
        &mut self,
        seq_len: usize,
        n_used: usize,
        idle: bool,
        drained: bool,
        done: &PinnedDone,
        armed: u32,
    ) -> Result<bool, String> {
        if !needs_regrow(self.seq_cap, seq_len) {
            return Ok(false);
        }
        if !regrow_allowed(idle, drained) {
            return Err(format!("cpu_expert regrow to {seq_len} rows needs drain + idle (idle={idle} drained={drained})"));
        }
        *self = Self::alloc(seq_len, n_used, self.hidden, done, armed)?;
        Ok(true)
    }

    pub fn desc_ptr(&self, parity: usize) -> *mut u8 {
        self.desc[parity].as_mut_ptr()
    }

    pub fn res_ptr(&self, parity: usize) -> *mut u8 {
        self.res[parity].as_mut_ptr()
    }
}

// ---------------------------------------------------------------------------------------------------------------------
// Stats (plan §3.5 D21, DA-7)
// ---------------------------------------------------------------------------------------------------------------------

/// Cap on retained per-window samples used for the medians.
const SAMPLE_CAP: usize = 4096;

/// One finished window as seen by the caller (per-expert CPU time comes from the pool stats).
#[derive(Clone, Copy, Debug, Default)]
pub struct WindowRecord {
    /// Rows (`seq_len`) of the window.
    pub rows: u32,
    /// Lookups of the window (`seq_len * n_used`).
    pub lookups: u64,
    /// Slots computed on the CPU (0 for diag=sync).
    pub cpu_slots: u64,
    /// CPU time per expert in us (0 when `cpu_slots == 0`).
    pub cpu_us_per_expert: f64,
    /// The window ran in a forward that also ran maintenance.
    pub maint_fwd: bool,
    pub pf_on: bool,
    /// The combine was enqueued.
    pub combined: bool,
    /// CPU slots that were prefetch-staged (must stay 0, RT-1).
    pub staged_to_cpu: u64,
}

#[derive(Default)]
struct StatsInner {
    windows: u64,
    experts_cpu: u64,
    experts_gpu: u64,
    combines: u64,
    combine_skipped: u64,
    maint_drains: u64,
    maint_overlap: u64,
    maint_deferred_busy: u64,
    staged_to_cpu: u64,
    rows_hist: BTreeMap<u32, u64>,
    samples_all: Vec<f64>,
    samples_m1: Vec<f64>,
    samples_maint: Vec<f64>,
    samples_nomaint: Vec<f64>,
    samples_pf: Vec<f64>,
    samples_nopf: Vec<f64>,
    v_calls: u64,
    v_seq_lens: BTreeSet<u32>,
    v_rel_max: f64,
    v_aog_max: f64,
    v_fails: u64,
}

fn push_sample(v: &mut Vec<f64>, x: f64) {
    if v.len() >= SAMPLE_CAP {
        v.remove(0);
    }
    v.push(x);
}

fn median(v: &[f64]) -> Option<f64> {
    if v.is_empty() {
        return None;
    }
    let mut s = v.to_vec();
    s.sort_by(|a, b| a.partial_cmp(b).unwrap_or(std::cmp::Ordering::Equal));
    Some(s[s.len() / 2])
}

fn fmt_opt(x: Option<f64>) -> String {
    x.map_or_else(|| "na".to_string(), |v| format!("{v:.2}"))
}

fn ratio(num: &[f64], den: &[f64]) -> Option<f64> {
    match (median(num), median(den)) {
        (Some(n), Some(d)) if d > 0.0 => Some(n / d),
        _ => None,
    }
}

/// Per-call verify bound (§3.8): `4e-2 + 6e-3 x a_over_g`.
pub fn verify_bound(a_over_g: f64) -> f64 {
    4e-2 + 6e-3 * a_over_g
}

/// Counter snapshot for the stats line / tests.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct StatsSnapshot {
    pub armed: u64,
    pub joined: u64,
    pub windows: u64,
    pub experts_cpu: u64,
    pub experts_gpu: u64,
    pub combines: u64,
    pub combine_skipped: u64,
    pub join_timeouts: u64,
    pub abandoned: u64,
    pub maint_drains: u64,
    pub maint_overlap: u64,
    pub maint_deferred_busy: u64,
    pub staged_to_cpu: u64,
}

// ---------------------------------------------------------------------------------------------------------------------
// CpuExpert
// ---------------------------------------------------------------------------------------------------------------------

/// Join bound (plan §3.5).
pub const JOIN_TIMEOUT: Duration = Duration::from_secs(2);

pub const REASON_JOIN_TIMEOUT: &str = "join_timeout";
pub const REASON_ABANDONED: &str = "abandoned";

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum BeginError {
    /// Latched off (join_timeout / abandoned) or never enabled for this layer: take the PCIe path.
    Off,
    /// The previous window is still running (only after an abandoned/timed-out one); take the PCIe path.
    Busy,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct JoinTimeout;

pub struct CpuExpert {
    probe: Arc<dyn DoneProbe>,
    timeout: Duration,
    diag: CpuDiag,
    next_seq: AtomicU32,
    /// Last armed window seq (0 = none yet).
    armed: AtomicU32,
    joined_upto: AtomicU32,
    latched_off: AtomicBool,
    off_reason: Mutex<Option<&'static str>>,
    policy: Mutex<Policy>,
    /// Mirror of `Policy::applied` for lock-free `layer_active`.
    applied: AtomicBool,
    eligible: OnceLock<Vec<bool>>,
    stats: Mutex<StatsInner>,
    n_armed: AtomicU32,
    n_joined: AtomicU32,
    n_join_timeouts: AtomicU32,
    n_abandoned: AtomicU32,
    /// diag=verify sampling: windows since the last verified one; whether any window was verified yet.
    v_since: AtomicU32,
    v_first_done: AtomicBool,
}

impl CpuExpert {
    pub fn new(probe: Arc<dyn DoneProbe>, force: bool, diag: CpuDiag) -> Self {
        let policy = Policy::new(force);
        CpuExpert {
            probe,
            timeout: JOIN_TIMEOUT,
            diag,
            next_seq: AtomicU32::new(1),
            armed: AtomicU32::new(0),
            joined_upto: AtomicU32::new(0),
            latched_off: AtomicBool::new(false),
            off_reason: Mutex::new(None),
            applied: AtomicBool::new(policy.applied()),
            policy: Mutex::new(policy),
            eligible: OnceLock::new(),
            stats: Mutex::new(StatsInner::default()),
            n_armed: AtomicU32::new(0),
            n_joined: AtomicU32::new(0),
            n_join_timeouts: AtomicU32::new(0),
            n_abandoned: AtomicU32::new(0),
            v_since: AtomicU32::new(0),
            v_first_done: AtomicBool::new(false),
        }
    }

    /// Override the join bound (tests).
    pub fn with_timeout(mut self, t: Duration) -> Self {
        self.timeout = t;
        self
    }

    pub fn diag(&self) -> CpuDiag {
        self.diag
    }

    /// Per-layer eligibility, set once at init (`layer_eligible` per layer).
    pub fn set_layers(&self, eligible: Vec<bool>) {
        let _ = self.eligible.set(eligible);
    }

    /// The policy state applied at the last forward boundary AND eligible layer AND not latched off.
    pub fn layer_active(&self, layer: usize) -> bool {
        self.applied.load(Ordering::Acquire)
            && !self.latched_off.load(Ordering::Acquire)
            && self.eligible.get().and_then(|e| e.get(layer)).copied().unwrap_or(false)
    }

    // -- latch ---------------------------------------------------------------------------------------------------

    pub fn latch_off(&self, reason: &'static str) {
        let mut r = self.off_reason.lock().unwrap();
        if r.is_none() {
            *r = Some(reason);
            eprintln!("[moe_cpu] latched off reason={reason}");
        }
        self.latched_off.store(true, Ordering::Release);
    }

    pub fn off_reason(&self) -> Option<&'static str> {
        *self.off_reason.lock().unwrap_or_else(std::sync::PoisonError::into_inner)
    }

    // -- idle rule (DA-3) ----------------------------------------------------------------------------------------

    /// Armed seq == done seq. No window was ever armed -> idle.
    pub fn armed_seq(&self) -> u32 {
        self.armed.load(Ordering::Acquire)
    }

    pub fn idle(&self) -> bool {
        let a = self.armed.load(Ordering::Acquire);
        a == 0 || self.probe.done_seq(parity(a)) == a
    }

    /// Entry check of `table_maintain` / `table_seed_from_heat` / `release_prefill_pins`: busy -> defer (counted).
    pub fn maint_check(&self) -> MaintDecision {
        let d = maint_decision(self.idle());
        if d == MaintDecision::DeferBusy {
            self.stats.lock().unwrap().maint_deferred_busy += 1;
        }
        d
    }

    pub fn record_drain(&self) {
        self.stats.lock().unwrap().maint_drains += 1;
    }

    /// A window started while a maintenance DMA was possibly still in flight (diag=nodrain contention A/B).
    pub fn record_maint_overlap(&self) {
        self.stats.lock().unwrap().maint_overlap += 1;
    }

    // -- policy --------------------------------------------------------------------------------------------------

    /// Feed one scan-step interval (`did_sync && scan_due`). Returns the newly latched state when it changed; it takes
    /// effect at `forward_boundary`.
    pub fn policy_evaluate(&self, d_host_reads: u64, d_vram_reads: u64) -> Option<bool> {
        self.policy.lock().unwrap_or_else(std::sync::PoisonError::into_inner).evaluate(d_host_reads, d_vram_reads)
    }

    /// The state latched by the last evaluation (for the drain decision "state latched by this step").
    pub fn policy_latched(&self) -> bool {
        self.policy.lock().unwrap().latched()
    }

    /// Return of `table_maintain`: apply a latched change; returns the policy echo line when the state changed.
    pub fn forward_boundary(&self, folds: u64, step: u64) -> Option<String> {
        let mut p = self.policy.lock().unwrap_or_else(std::sync::PoisonError::into_inner);
        let changed = p.apply_boundary()?;
        self.applied.store(changed, Ordering::Release);
        Some(policy_line(changed, p.last_q(), folds, step))
    }

    // -- windows -------------------------------------------------------------------------------------------------

    /// Start a window: allocates `seq`, marks the pool busy (workers start as soon as the export stores `desc.seq`).
    /// The caller writes the desc header, enqueues the export and calls the FFI arm; on any failure before the export
    /// is enqueued it calls `CpuWindow::cancel_unsubmitted`.
    pub fn begin(&self) -> Result<CpuWindow<'_>, BeginError> {
        if self.latched_off.load(Ordering::Acquire) {
            return Err(BeginError::Off);
        }
        if !self.idle() {
            return Err(BeginError::Busy);
        }
        let seq = self.next_seq.fetch_add(1, Ordering::AcqRel);
        debug_assert!(header_write_allowed(seq, self.joined_upto.load(Ordering::Acquire)));
        let prev_armed = self.armed.swap(seq, Ordering::AcqRel);
        self.n_armed.fetch_add(1, Ordering::Relaxed);
        Ok(CpuWindow { owner: self, seq, prev_armed, done: false })
    }

    /// Spin until `done_seq(parity(seq)) == seq` or the bound passes.
    fn wait_done(&self, seq: u32) -> bool {
        let start = Instant::now();
        loop {
            if self.probe.done_seq(parity(seq)) == seq {
                return true;
            }
            if start.elapsed() >= self.timeout {
                return false;
            }
            std::hint::spin_loop();
        }
    }

    /// The join bound passed at `site` (`cpu_expert.join` / `cpu_expert.drop`): print the DEADLINE-MISS line and the
    /// MOMENT block (leader row, then the pool's worker rows) at this moment. Called before `latch_off`; changes no
    /// deadline, latch or fallback (plan §17.3).
    fn deadline_miss(&self, site: &str, seq: u32, waited_ms: u128) {
        let leader = format!(
            "seq={seq} waited_ms={waited_ms} done_seq={} armed_seq={} timeout_ms={}",
            self.probe.done_seq(parity(seq)),
            self.armed_seq(),
            self.timeout.as_millis()
        );
        crate::moment::deadline_miss(site, &leader, || {
            let workers = self.probe.phases()?;
            let mut rows = vec![leader.clone()];
            rows.extend(workers);
            Ok(rows)
        });
    }

    // -- stats ---------------------------------------------------------------------------------------------------

    /// Account one joined window (the combine decision is already made by the caller).
    pub fn record_window(&self, w: &WindowRecord) {
        let mut s = self.stats.lock().unwrap();
        s.windows += 1;
        s.experts_cpu += w.cpu_slots;
        s.experts_gpu += w.lookups.saturating_sub(w.cpu_slots);
        if w.combined {
            s.combines += 1;
        } else {
            s.combine_skipped += 1;
        }
        s.staged_to_cpu += w.staged_to_cpu;
        *s.rows_hist.entry(w.rows).or_insert(0) += 1;
        if w.cpu_slots > 0 {
            let x = w.cpu_us_per_expert;
            push_sample(&mut s.samples_all, x);
            if w.rows == 1 {
                push_sample(&mut s.samples_m1, x);
            }
            push_sample(if w.maint_fwd { &mut s.samples_maint } else { &mut s.samples_nomaint }, x);
            push_sample(if w.pf_on { &mut s.samples_pf } else { &mut s.samples_nopf }, x);
        }
    }

    /// diag=verify only: this window is sampled (the first one, then every 16th). The shadow compare is skipped when the
    /// window ends up with `n_slots == 0`; it then stays due (`verify_done` is called only for a compared window).
    pub fn verify_sample_due(&self) -> bool {
        self.diag == CpuDiag::Verify && (!self.v_first_done.load(Ordering::Relaxed) || self.v_since.fetch_add(1, Ordering::Relaxed) >= 15)
    }

    pub fn verify_done(&self) {
        self.v_first_done.store(true, Ordering::Relaxed);
        self.v_since.store(0, Ordering::Relaxed);
    }

    /// Cumulative `maint_drains + maint_overlap`: a change across `table_maintain` marks a forward whose maintenance
    /// submitted tier copies (the `maint_fwd` sample split).
    pub fn maint_mark(&self) -> u64 {
        let s = self.stats.lock().unwrap();
        s.maint_drains + s.maint_overlap
    }

    pub fn record_verify(&self, seq_len: u32, rel_l2: f64, a_over_g: f64) {
        let mut s = self.stats.lock().unwrap();
        s.v_calls += 1;
        s.v_seq_lens.insert(seq_len);
        s.v_rel_max = s.v_rel_max.max(rel_l2);
        s.v_aog_max = s.v_aog_max.max(a_over_g);
        if rel_l2 > verify_bound(a_over_g) {
            s.v_fails += 1;
        }
    }

    pub fn snapshot(&self) -> StatsSnapshot {
        let s = self.stats.lock().unwrap();
        StatsSnapshot {
            armed: self.n_armed.load(Ordering::Relaxed) as u64,
            joined: self.n_joined.load(Ordering::Relaxed) as u64,
            windows: s.windows,
            experts_cpu: s.experts_cpu,
            experts_gpu: s.experts_gpu,
            combines: s.combines,
            combine_skipped: s.combine_skipped,
            join_timeouts: self.n_join_timeouts.load(Ordering::Relaxed) as u64,
            abandoned: self.n_abandoned.load(Ordering::Relaxed) as u64,
            maint_drains: s.maint_drains,
            maint_overlap: s.maint_overlap,
            maint_deferred_busy: s.maint_deferred_busy,
            staged_to_cpu: s.staged_to_cpu,
        }
    }

    /// `[moe_cpu] stats windows= experts_cpu= experts_gpu= combines= combine_skipped= join_timeouts= abandoned=
    /// maint_drains= maint_overlap= maint_deferred_busy= cpu_us_med= cpu_us_m1= maint_ratio= pf_ratio= rows_hist=
    /// staged_to_cpu=` (DA-7). `rows_hist` is `rows:count,...` (`none` when empty).
    pub fn stats_line(&self) -> String {
        let snap = self.snapshot();
        let s = self.stats.lock().unwrap();
        let hist = if s.rows_hist.is_empty() {
            "none".to_string()
        } else {
            s.rows_hist.iter().map(|(r, c)| format!("{r}:{c}")).collect::<Vec<_>>().join(",")
        };
        format!(
            "[moe_cpu] stats windows={} experts_cpu={} experts_gpu={} combines={} combine_skipped={} join_timeouts={} abandoned={} \
             maint_drains={} maint_overlap={} maint_deferred_busy={} cpu_us_med={} cpu_us_m1={} maint_ratio={} pf_ratio={} \
             rows_hist={} staged_to_cpu={}",
            snap.windows,
            snap.experts_cpu,
            snap.experts_gpu,
            snap.combines,
            snap.combine_skipped,
            snap.join_timeouts,
            snap.abandoned,
            snap.maint_drains,
            snap.maint_overlap,
            snap.maint_deferred_busy,
            fmt_opt(median(&s.samples_all)),
            fmt_opt(median(&s.samples_m1)),
            fmt_opt(ratio(&s.samples_maint, &s.samples_nomaint)),
            fmt_opt(ratio(&s.samples_pf, &s.samples_nopf)),
            hist,
            snap.staged_to_cpu
        )
    }

    /// `[moe_cpu] verify calls= seq_lens= rel_l2_max= a_over_g_max= fails=` (diag=verify only; `None` when no call ran).
    pub fn verify_line(&self) -> Option<String> {
        let s = self.stats.lock().unwrap_or_else(std::sync::PoisonError::into_inner);
        if s.v_calls == 0 {
            return None;
        }
        let lens = s.v_seq_lens.iter().map(|l| l.to_string()).collect::<Vec<_>>().join(",");
        Some(format!(
            "[moe_cpu] verify calls={} seq_lens={} rel_l2_max={:.5} a_over_g_max={:.4} fails={}",
            s.v_calls, lens, s.v_rel_max, s.v_aog_max, s.v_fails
        ))
    }
}

/// One in-flight window. `join` is the normal consumer; dropping it unjoined (early `?`/`return Err` between `begin`
/// and `join`) waits for `done_seq`, never combines, latches the path off and counts `abandoned` (RT-2).
pub struct CpuWindow<'a> {
    owner: &'a CpuExpert,
    seq: u32,
    prev_armed: u32,
    done: bool,
}

impl CpuWindow<'_> {
    pub fn seq(&self) -> u32 {
        self.seq
    }

    pub fn parity(&self) -> usize {
        parity(self.seq)
    }

    /// Wait for the pool (bounded). `Ok` -> the caller enqueues the combine when `n_slots > 0`. `Err(JoinTimeout)` ->
    /// the path is latched off (`join_timeout`); the pool stays busy until the leader stores `done_seq`.
    pub fn join(mut self) -> Result<(), JoinTimeout> {
        self.done = true;
        let o = self.owner;
        let t0 = Instant::now();
        if o.wait_done(self.seq) {
            o.joined_upto.store(self.seq, Ordering::Release);
            o.n_joined.fetch_add(1, Ordering::Relaxed);
            Ok(())
        } else {
            o.deadline_miss("cpu_expert.join", self.seq, t0.elapsed().as_millis());
            o.n_join_timeouts.fetch_add(1, Ordering::Relaxed);
            o.latch_off(REASON_JOIN_TIMEOUT);
            Err(JoinTimeout)
        }
    }

    /// Failure before the export kernel was enqueued: nothing can write `desc.seq`, so release the busy mark without
    /// latching. Must not be used once the export is enqueued.
    pub fn cancel_unsubmitted(mut self) {
        self.done = true;
        self.owner.armed.store(self.prev_armed, Ordering::Release);
        self.owner.n_armed.fetch_sub(1, Ordering::Relaxed);
        // Give the seq back: the pool processes windows strictly in order, a skipped seq would stall it (F2).
        if self.owner.next_seq.compare_exchange(self.seq + 1, self.seq, Ordering::AcqRel, Ordering::Acquire).is_err() {
            self.owner.latch_off("seq_gap");
        }
    }
}

impl Drop for CpuWindow<'_> {
    fn drop(&mut self) {
        if self.done {
            return;
        }
        let o = self.owner;
        let t0 = Instant::now();
        if o.wait_done(self.seq) {
            o.joined_upto.store(self.seq, Ordering::Release);
            o.n_joined.fetch_add(1, Ordering::Relaxed);
            o.latch_off(REASON_ABANDONED);
        } else {
            o.deadline_miss("cpu_expert.drop", self.seq, t0.elapsed().as_millis());
            o.n_join_timeouts.fetch_add(1, Ordering::Relaxed);
            o.latch_off(REASON_JOIN_TIMEOUT);
        }
        o.n_abandoned.fetch_add(1, Ordering::Relaxed);
    }
}

// ---------------------------------------------------------------------------------------------------------------------
// diag=verify math (plan §3.8, DA-11): sycl-free so it is unit-testable
// ---------------------------------------------------------------------------------------------------------------------

fn bf16_to_f32(x: u16) -> f32 {
    f32::from_bits((x as u32) << 16)
}

/// `(rel, a_over_g)` of one shadow compare over bf16 buffers `a0` (GPU experts + shared expert), `a1` (after the combine)
/// and `g` (the CPU slots computed by the GPU): `rel = ||(a1 - a0) - g||_2 / ||g||_2`, `a_over_g = max(||a0||, ||a1||) / ||g||`.
/// `None` when `||g|| == 0` (nothing to compare).
pub fn verify_rel(a0: &[u16], a1: &[u16], g: &[u16]) -> Option<(f64, f64)> {
    let n = a0.len().min(a1.len()).min(g.len());
    let (mut num, mut gg, mut n0, mut n1) = (0f64, 0f64, 0f64, 0f64);
    for i in 0..n {
        let (x0, x1, gv) = (bf16_to_f32(a0[i]) as f64, bf16_to_f32(a1[i]) as f64, bf16_to_f32(g[i]) as f64);
        let d = (x1 - x0) - gv;
        num += d * d;
        gg += gv * gv;
        n0 += x0 * x0;
        n1 += x1 * x1;
    }
    if gg <= 0.0 {
        return None;
    }
    let gn = gg.sqrt();
    Some((num.sqrt() / gn, n0.sqrt().max(n1.sqrt()) / gn))
}

/// Default worker CPUs (plan §3.3): Linux hybrid -> first 4 of `/sys/devices/cpu_atom/cpus`; else the last 4 logical CPUs,
/// never CPU 0.
#[cfg(feature = "sycl")]
fn auto_cpus() -> Vec<usize> {
    #[cfg(target_os = "linux")]
    if let Ok(s) = std::fs::read_to_string("/sys/devices/cpu_atom/cpus") {
        if let Ok(Some(v)) = parse_cpu_list(Some(s.trim())) {
            if !v.is_empty() {
                return v.into_iter().take(4).collect();
            }
        }
    }
    let n = std::thread::available_parallelism().map_or(1, |n| n.get());
    (n.saturating_sub(4).max(1)..n).collect()
}

#[cfg(feature = "sycl")]
fn join_ids<T: std::fmt::Display>(v: &[T]) -> String {
    if v.is_empty() {
        "none".to_string()
    } else {
        v.iter().map(|x| x.to_string()).collect::<Vec<_>>().join(",")
    }
}

// ---------------------------------------------------------------------------------------------------------------------
// Runtime (sycl): process-wide instance, init at table activation, window begin/join helpers (WP-E2a)
// ---------------------------------------------------------------------------------------------------------------------

/// How the runtime was activated: with a device expert table, or on a table-less qwen4moe stream boot.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum CpuMode {
    Table,
    Stream,
}

/// Process-wide CPU-expert runtime; set once at table activation iff the path is on (`rt()` is `None` otherwise).
#[cfg(feature = "sycl")]
pub struct CpuRt {
    mode: CpuMode,
    pub cpu: Arc<CpuExpert>,
    bufs: Mutex<CpuBuffers>,
    done: Arc<PinnedDone>,
    pub numerics: CpuNumerics,
    pub n_used: usize,
    pub hidden: usize,
    pub ff: usize,
    last_layer: std::sync::atomic::AtomicUsize,
    maint_fwd: AtomicBool,
}

#[cfg(feature = "sycl")]
static RT: OnceLock<CpuRt> = OnceLock::new();

#[cfg(feature = "sycl")]
pub fn rt() -> Option<&'static CpuRt> {
    RT.get()
}

/// Request-end / close hook: the `[moe_cpu] stats` line and, with diag=verify, the `[moe_cpu] verify` line.
#[cfg(feature = "sycl")]
pub fn print_lines() {
    if let Some(r) = RT.get() {
        let line = r.cpu.stats_line();
        eprintln!("{line}");
        super::expert_ssd_store::publish_stream_line("cpu", &line);
        if let Some(v) = r.cpu.verify_line() {
            eprintln!("{v}");
        }
    }
}

/// Init at table activation (after `set_table_active`, plan §3.3): decide, start the pool, allocate the window buffers,
/// install the guard/policy into the host pool and print the one `[moe_cpu] init` line (also when off).
/// `pool: None` = a boot without the tiered pool (resident / iGPU / legacy): the line prints off with `table_off`
/// (or `gate_off` / `bad_value`, D30) and nothing starts.
#[cfg(feature = "sycl")]
pub fn init_at_table_activation(
    w: &super::weights::ModelWeights,
    pool: Option<&mut super::expert_host_pool::HostSoaPool>,
    stream_ok: bool,
) {
    use super::expert_ssd_store as ess;
    let (gate, gate_warn) = ess::cpu_experts_gate();
    let (numerics, num_warn) = ess::cpu_experts_numerics();
    let (diag, diag_warn) = ess::cpu_experts_diag();
    let cpus_cfg = ess::cpu_experts_cpus();
    let (promote_after, pa_warn) = ess::cpu_experts_promote_after();
    for (name, v) in [
        ("LAIATH_MOE_CPU_EXPERTS", &gate_warn),
        ("LAIATH_MOE_CPU_EXPERTS_NUMERICS", &num_warn),
        ("LAIATH_MOE_CPU_EXPERTS_DIAG", &diag_warn),
        ("LAIATH_MOE_CPU_EXPERTS_PROMOTE_AFTER", &pa_warn),
    ] {
        if let Some(v) = v {
            eprintln!("[moe_cpu] warn unknown {name}={v:?}");
        }
    }
    if let Err(v) = &cpus_cfg {
        eprintln!("[moe_cpu] warn malformed LAIATH_MOE_CPU_EXPERTS_CPUS={v:?}");
    }
    let table_active = pool.is_some() && ess::table_active();
    let inputs = InitInputs {
        gate,
        gate_warn: gate_warn.is_some(),
        bad_knob: bad_knob_of(num_warn.is_some(), diag_warn.is_some(), cpus_cfg.is_err(), pa_warn.is_some()),
        table_active,
        stream_ok,
        avxvnni: laiath_kernels::cpu_expert::isa_ok(),
    };
    let cpu_ids: Vec<usize> = match &cpus_cfg {
        Ok(Some(v)) => v.clone(),
        _ => auto_cpus(),
    };
    let (n_used, hidden, ff) = (w.n_experts_used, w.hidden_size, w.intermediate_size);
    let mut bufs: Option<CpuBuffers> = None;
    let done = Arc::new(PinnedDone::default());
    let decision = init_decision(&inputs, || {
        if cpu_ids.is_empty() {
            return false;
        }
        match CpuBuffers::new(seq_cap_for(1, 0).max(SEQ_CAP_HINT.load(Ordering::Relaxed)), n_used, hidden, &done) {
            Ok(b) => bufs = Some(b),
            Err(e) => {
                eprintln!("[moe_cpu] {e}");
                return false;
            }
        }
        let ids32: Vec<i32> = cpu_ids.iter().map(|&c| c as i32).collect();
        let num = if numerics == CpuNumerics::F32 { laiath_kernels::cpu_expert::NUM_F32 } else { laiath_kernels::cpu_expert::NUM_INT8 };
        match laiath_kernels::cpu_expert::pool_start(&ids32, num) {
            Ok(()) => true,
            Err(rc) => {
                eprintln!("[moe_cpu] pool_start failed rc={rc}");
                false
            }
        }
    });
    let force = gate == CpuGate::Force;
    let source = ess::cpu_experts_source();
    match decision {
        Ok(()) => {
            let bound = laiath_kernels::cpu_expert::pool_bound();
            let cpu = Arc::new(CpuExpert::new(done.clone(), force, diag));
            cpu.set_layers(
                w.layers.iter().map(|l| layer_eligible(l.moe.gate_exp_dtype, l.moe.up_exp_dtype, l.moe.down_exp_dtype)).collect(),
            );
            if let Some(pool) = pool {
                pool.set_cpu_expert(cpu.clone()); // Some on every tiered boot (table or stream)
                pool.set_promote_after(promote_after);
            }
            let rt = CpuRt {
                mode: if table_active { CpuMode::Table } else { CpuMode::Stream },
                cpu,
                bufs: Mutex::new(bufs.take().expect("buffers allocated by the pool start closure")),
                done,
                numerics,
                n_used,
                hidden,
                ff,
                last_layer: std::sync::atomic::AtomicUsize::new(usize::MAX),
                maint_fwd: AtomicBool::new(false),
            };
            let _ = RT.set(rt);
            eprintln!(
                "{}",
                init_line(&InitEcho {
                    on: true,
                    source,
                    force,
                    numerics,
                    workers: cpu_ids.len(),
                    cpus: &join_ids(&cpu_ids),
                    bound: &join_ids(&bound),
                    diag,
                    reason: "ok",
                    promote_after,
                })
            );
        }
        Err(reason) => {
            drop(bufs);
            eprintln!(
                "{}",
                init_line(&InitEcho { on: false, source, force, numerics, workers: 0, cpus: "none", bound: "none", diag, reason, promote_after })
            );
        }
    }
}

/// Everything `begin_window` needs from the layer call (resolved device arrays, routing, x).
#[cfg(feature = "sycl")]
pub struct BeginArgs {
    /// Resolved plane arrays (`ptrs[p * n_total + s]`), plane 0 base.
    pub ptrs: *mut u64,
    pub n_planes: usize,
    pub n_total: usize,
    pub topk_idx: *const i32,
    pub topk_wgt: *const f32,
    /// f32 rows of the gate/up input (`seq_len * hidden`).
    pub x: *const f32,
    pub seq_len: usize,
    pub down_dtype: u32,
    /// `(vram_lo, vram_hi, ring_lo, ring_hi)`.
    pub ranges: (u64, u64, u64, u64),
}

/// Inputs of a host-written (stream mode) window: the host already knows the pool split (C-WIN).
#[cfg(feature = "sycl")]
pub struct HostBeginArgs {
    pub slots: Vec<laiath_kernels::cpu_expert::CpuExpSlot>,
    /// Device f32 rows of the gate/up input (`seq_len * hidden`).
    pub x_dev: *const f32,
    pub seq_len: usize,
    pub down_dtype: u32,
}

/// CPU slots of a layer call from the flat routing entries: `entries[i] = (expert id, record base pointer)`,
/// `tok = i / k`, `j = i % k`, `weight = wgt[i]`; the 13 planes are the record base plus the Q4k plane offsets.
#[cfg(feature = "sycl")]
pub fn host_slots(
    entries: &[(u32, u64)],
    wgt: &[f32],
    k: usize,
    gate_len: usize,
    up_len: usize,
    down_len: usize,
    down_dtype: u32,
) -> Result<Vec<laiath_kernels::cpu_expert::CpuExpSlot>, anyhow::Error> {
    anyhow::ensure!(k > 0 && entries.len() == wgt.len(), "host_slots: bad shape (k={k} n={} w={})", entries.len(), wgt.len());
    let (offs, n_planes) = super::expert_table::expert_plane_offsets(gate_len, up_len, down_len, down_dtype)?;
    anyhow::ensure!(n_planes == 13, "host_slots: {n_planes} planes, the CPU pool reads 13");
    Ok(entries
        .iter()
        .zip(wgt)
        .enumerate()
        .map(|(i, (&(expert, base), &weight))| {
            let mut planes = [0u64; 13];
            for (p, o) in planes.iter_mut().zip(offs.iter()) {
                *p = base + *o;
            }
            laiath_kernels::cpu_expert::CpuExpSlot { tok: (i / k) as u32, j: (i % k) as u32, expert, weight, planes }
        })
        .collect())
}

/// Header fields other than `seq` / `n_slots`.
///
/// # Safety
/// `desc` must point to at least `DESC_HEADER_BYTES` writable bytes.
#[cfg(feature = "sycl")]
unsafe fn write_desc_hdr(desc: *mut u8, seq_len: u32, hidden: u32, ff: u32, down_dtype: u32, numerics: u32, cap_slots: u32) {
    let hdr = desc as *mut laiath_kernels::cpu_expert::CpuExpDescHdr;
    std::ptr::write_volatile(std::ptr::addr_of_mut!((*hdr).seq_len), seq_len);
    std::ptr::write_volatile(std::ptr::addr_of_mut!((*hdr).hidden), hidden);
    std::ptr::write_volatile(std::ptr::addr_of_mut!((*hdr).ff), ff);
    std::ptr::write_volatile(std::ptr::addr_of_mut!((*hdr).down_dtype), down_dtype);
    std::ptr::write_volatile(std::ptr::addr_of_mut!((*hdr).numerics), numerics);
    std::ptr::write_volatile(std::ptr::addr_of_mut!((*hdr).cap_slots), cap_slots);
}

/// Slot records after the header, then `n_slots`.
///
/// # Safety
/// `desc` must have room for `DESC_HEADER_BYTES + slots.len() * SLOT_BYTES` bytes.
#[cfg(feature = "sycl")]
unsafe fn write_desc_slots(desc: *mut u8, slots: &[laiath_kernels::cpu_expert::CpuExpSlot]) {
    let base = desc.add(DESC_HEADER_BYTES) as *mut laiath_kernels::cpu_expert::CpuExpSlot;
    for (i, s) in slots.iter().enumerate() {
        std::ptr::write_unaligned(base.add(i), *s);
    }
    let hdr = desc as *mut laiath_kernels::cpu_expert::CpuExpDescHdr;
    std::ptr::write_volatile(std::ptr::addr_of_mut!((*hdr).n_slots), slots.len() as u32);
}

/// Publish the window: a release fence, then the volatile `seq` store the pool polls.
///
/// # Safety
/// `desc` must point to a live descriptor header.
#[cfg(feature = "sycl")]
unsafe fn publish_desc_seq(desc: *mut u8, seq: u32) {
    std::sync::atomic::fence(Ordering::Release);
    let hdr = desc as *mut laiath_kernels::cpu_expert::CpuExpDescHdr;
    // `seq` is a 4-byte-aligned u32 of the repr(C) header: a release store is the publish the pool's acquire poll pairs with.
    std::sync::atomic::AtomicU32::from_ptr(std::ptr::addr_of_mut!((*hdr).seq)).store(seq, Ordering::Release);
}

/// An enqueued window. Dropping it unjoined (early exit) waits, never combines and latches the path off.
#[cfg(feature = "sycl")]
pub struct ActiveWindow {
    win: CpuWindow<'static>,
    desc: *mut u8,
    res: *mut u8,
    seq_len: usize,
    ranges: (u64, u64, u64, u64),
    cap_slots: usize,
    stats0: Option<laiath_kernels::cpu_expert::CpuExpPoolStats>,
    /// diag=verify sampled window: the resolved plane arrays before the export (`n_planes * n_total` u64).
    saved_ptrs: Option<Vec<u64>>,
}

#[cfg(feature = "sycl")]
pub struct Joined {
    pub n_slots: u32,
    y: *const f32,
    seq_len: usize,
    cpu_us_per_expert: f64,
    /// Exported slots whose plane 0 lies in the ring / vram ranges (must stay 0, RT-1).
    staged_to_cpu: u64,
    /// diag=verify: pre-export plane arrays (see `ActiveWindow`).
    pub saved_ptrs: Option<Vec<u64>>,
}

#[cfg(feature = "sycl")]
impl CpuRt {
    pub fn mode(&self) -> CpuMode {
        self.mode
    }

    /// Grow the pinned buffers when `seq_len` needs it (only while idle). `false` = take the PCIe path for this call.
    fn ensure_capacity(&self, b: &mut CpuBuffers, seq_len: usize) -> bool {
        if needs_regrow(b.seq_cap, seq_len) {
            if !self.cpu.idle() {
                return false;
            }
            // SAFETY: plain FFI sync; the old buffers may still be read by an enqueued combine.
            unsafe { laiath_kernels::gpu::laiath_gpu_sync() };
            if let Err(e) = b.regrow(seq_len, self.n_used, true, true, &self.done, self.cpu.armed_seq()) {
                eprintln!("[moe_cpu] {e}");
                self.cpu.latch_off("regrow_failed");
                return false;
            }
        }
        true
    }

    /// Header fields the host owns (window w-2 was joined); `seq` / `n_slots` are written by the export kernel or the host path.
    fn write_hdr_fields(&self, desc: *mut u8, seq_len: usize, down_dtype: u32, cap_slots: usize) {
        let num = if self.numerics == CpuNumerics::F32 { laiath_kernels::cpu_expert::NUM_F32 } else { laiath_kernels::cpu_expert::NUM_INT8 };
        // SAFETY: `desc` is a live pinned buffer of at least DESC_HEADER_BYTES.
        unsafe {
            write_desc_hdr(desc, seq_len as u32, self.hidden as u32, self.ff as u32, down_dtype, num, cap_slots as u32);
        }
    }

    /// Arm the pool on both parities' buffers for window `seq`.
    fn arm_pool(&self, b: &CpuBuffers, seq: u32) -> Result<(), anyhow::Error> {
        let descs = [
            b.desc_ptr(0) as *mut laiath_kernels::cpu_expert::CpuExpDescHdr,
            b.desc_ptr(1) as *mut laiath_kernels::cpu_expert::CpuExpDescHdr,
        ];
        let ress = [
            b.res_ptr(0) as *mut laiath_kernels::cpu_expert::CpuExpResult,
            b.res_ptr(1) as *mut laiath_kernels::cpu_expert::CpuExpResult,
        ];
        // SAFETY: both parities' buffers live for the process (regrow happens only idle, under the buffers lock).
        if let Err(rc) = unsafe { laiath_kernels::cpu_expert::pool_arm(descs, ress, seq) } {
            // The window is already marked busy: the guard's Drop waits (bounded) and latches the path off.
            return Err(anyhow::anyhow!("cpu expert pool_arm failed rc={rc}"));
        }
        Ok(())
    }

    /// Stream-mode window (C-WIN): the host writes the slot records (no export kernel), copies x into the desc x area
    /// (blocking D2H), then publishes `desc.seq` and arms the pool. `Ok(None)` = take the PCIe path for this call.
    pub fn begin_window_host(&'static self, a: &HostBeginArgs) -> Result<Option<ActiveWindow>, anyhow::Error> {
        if a.slots.is_empty() {
            return Ok(None);
        }
        let mut b = self.bufs.lock().unwrap();
        if !self.ensure_capacity(&mut b, a.seq_len) || a.slots.len() > b.cap_slots {
            return Ok(None);
        }
        let win = match self.cpu.begin() {
            Ok(w) => w,
            Err(_) => return Ok(None),
        };
        let p = win.parity();
        let (desc, res) = (b.desc_ptr(p), b.res_ptr(p));
        let cap_slots = b.cap_slots;
        self.write_hdr_fields(desc, a.seq_len, a.down_dtype, cap_slots);
        // SAFETY: `desc` is a live pinned buffer of `desc_bytes(seq_cap, cap_slots, hidden)`; slots.len() <= cap_slots.
        unsafe { write_desc_slots(desc, &a.slots) };
        // x area follows the slot records; blocking D2H (the producer of x has finished when it returns).
        // SAFETY: the x area holds seq_cap * hidden f32 and seq_len <= seq_cap after ensure_capacity.
        let x_dst = unsafe { desc.add(DESC_HEADER_BYTES + cap_slots * SLOT_BYTES) };
        if laiath_kernels::gpu::raw_memcpy_d2h(x_dst, a.x_dev as *const u8, a.seq_len * self.hidden * 4) != 0 {
            win.cancel_unsubmitted();
            eprintln!("[moe_cpu] host window x copy refused");
            return Ok(None);
        }
        // SAFETY: as above; the release fence orders every store before the seq publish.
        unsafe { publish_desc_seq(desc, win.seq()) };
        self.arm_pool(&b, win.seq())?;
        Ok(Some(ActiveWindow {
            win,
            desc,
            res,
            seq_len: a.seq_len,
            ranges: (0, 0, 0, 0),
            cap_slots,
            stats0: laiath_kernels::cpu_expert::pool_stats(),
            saved_ptrs: None,
        }))
    }

    /// Enqueue the f32 combine iff the window computed any slot (stream mode: the layer output is f32).
    pub fn combine_f32(&self, j: &Joined, out_f32: *mut f32) -> Result<(), anyhow::Error> {
        if j.n_slots == 0 {
            return Ok(());
        }
        let rc = laiath_kernels::gpu::raw_moe_cpu_combine_f32(j.y, out_f32, self.hidden, j.seq_len);
        anyhow::ensure!(rc == 0, "laiath_moe_cpu_combine_f32 failed (rc={rc})");
        Ok(())
    }

    /// Enqueue the export and arm the pool (plan §3.1 step 2). `Ok(None)` = take the PCIe path for this layer call
    /// (latched off, previous window still running, buffers cannot grow now, or the export refused).
    pub fn begin_window(&'static self, a: &BeginArgs) -> Result<Option<ActiveWindow>, anyhow::Error> {
        let mut b = self.bufs.lock().unwrap();
        if !self.ensure_capacity(&mut b, a.seq_len) {
            return Ok(None);
        }
        let saved = if self.cpu.verify_sample_due() {
            // SAFETY: plain FFI sync; the resolve/patch kernels must have landed before the readback.
            unsafe { laiath_kernels::gpu::laiath_gpu_sync() };
            let mut v = vec![0u64; a.n_planes * a.n_total];
            (laiath_kernels::gpu::raw_memcpy_d2h(v.as_mut_ptr() as *mut u8, a.ptrs as *const u8, v.len() * 8) == 0).then_some(v)
        } else {
            None
        };
        let win = match self.cpu.begin() {
            Ok(w) => w,
            Err(_) => return Ok(None),
        };
        let p = win.parity();
        let (desc, res) = (b.desc_ptr(p), b.res_ptr(p));
        // Header fields the host owns (seq / n_slots are written by the export kernel); window w-2 was joined.
        self.write_hdr_fields(desc, a.seq_len, a.down_dtype, b.cap_slots);
        let rc = laiath_kernels::gpu::raw_moe_cpu_export(
            a.ptrs,
            a.n_planes,
            a.n_total,
            a.topk_idx,
            a.topk_wgt,
            a.x,
            a.seq_len,
            self.hidden,
            (a.ranges.0, a.ranges.1),
            (a.ranges.2, a.ranges.3),
            self.cpu.diag() != CpuDiag::Sync,
            desc,
            win.seq(),
        );
        if rc != 0 {
            // Nothing was submitted (ffi guards): release the busy mark, no latch; later windows may retry.
            win.cancel_unsubmitted();
            eprintln!("[moe_cpu] export refused rc={rc}");
            return Ok(None);
        }
        self.arm_pool(&b, win.seq())?;
        Ok(Some(ActiveWindow {
            win,
            desc,
            res,
            seq_len: a.seq_len,
            ranges: a.ranges,
            cap_slots: b.cap_slots,
            stats0: laiath_kernels::cpu_expert::pool_stats(),
            saved_ptrs: saved,
        }))
    }

    /// Bounded wait for the pool (plan §3.1 step 5). On timeout the path is latched off and `Err` is returned.
    pub fn join_wait(&self, a: ActiveWindow) -> Result<Joined, anyhow::Error> {
        let ActiveWindow { win, desc, res, seq_len, ranges, cap_slots, stats0, saved_ptrs } = a;
        let cpu = self.cpu.clone();
        if win.join().is_err() {
            return Err(anyhow::anyhow!("cpu expert join timed out after {:?}; path latched off", JOIN_TIMEOUT));
        }
        std::sync::atomic::fence(Ordering::Acquire);
        let hdr = desc as *const laiath_kernels::cpu_expert::CpuExpDescHdr;
        // SAFETY: the export kernel wrote `n_slots` before `desc.seq`; the pool acquired `seq` before storing `done_seq`.
        let n_slots = unsafe { std::ptr::read_volatile(std::ptr::addr_of!((*hdr).n_slots)) };
        // SAFETY: `res` is the live pinned result buffer; the pool stored `n_rows` before `done_seq`.
        let n_rows = unsafe {
            std::ptr::read_volatile(std::ptr::addr_of!((*(res as *const laiath_kernels::cpu_expert::CpuExpResult)).n_rows))
        };
        if !joined_valid(n_slots, n_rows, seq_len) {
            // The pool rejected the window after the export nulled its slots on the GPU: the layer result is incomplete.
            cpu.latch_off("invalid_window");
            return Err(anyhow::anyhow!("cpu expert window rejected by the pool (n_slots={n_slots} n_rows={n_rows} seq_len={seq_len})"));
        }
        let staged_to_cpu = if n_slots > 0 {
            let n = (n_slots as usize).min(cap_slots);
            // SAFETY: the export wrote `n_slots` (<= cap_slots) CpuExpSlot records after the desc header.
            let slots = unsafe {
                std::slice::from_raw_parts(desc.add(DESC_HEADER_BYTES) as *const laiath_kernels::cpu_expert::CpuExpSlot, n)
            };
            let p0s: Vec<u64> = slots.iter().map(|s| s.planes[0]).collect();
            count_in_ranges(&p0s, ranges)
        } else {
            0
        };
        let cpu_us_per_expert = match (stats0, laiath_kernels::cpu_expert::pool_stats()) {
            (Some(s0), Some(s1)) if s1.experts > s0.experts => {
                (s1.ns_all.saturating_sub(s0.ns_all)) as f64 / (s1.experts - s0.experts) as f64 / 1000.0
            }
            _ => 0.0,
        };
        Ok(Joined {
            n_slots,
            // SAFETY: `res` is the live pinned result buffer; y follows the 8 B header.
            y: unsafe { res.add(RES_HEADER_BYTES) } as *const f32,
            seq_len,
            cpu_us_per_expert,
            staged_to_cpu,
            saved_ptrs,
        })
    }

    /// Enqueue the combine iff the window computed any slot (plan §3.1 step 5).
    pub fn combine(&self, j: &Joined, accum_bf16: *mut u16) -> Result<(), anyhow::Error> {
        if j.n_slots == 0 {
            return Ok(());
        }
        let rc = laiath_kernels::gpu::raw_moe_cpu_combine(j.y, accum_bf16, self.hidden, j.seq_len);
        anyhow::ensure!(rc == 0, "laiath_moe_cpu_combine failed (rc={rc})");
        Ok(())
    }

    /// Account the finished window. `combined` = whether the caller enqueued the combine.
    pub fn finish(&self, j: &Joined, pf_on: bool, combined: bool) {
        self.cpu.record_window(&WindowRecord {
            rows: j.seq_len as u32,
            lookups: (j.seq_len * self.n_used) as u64,
            cpu_slots: j.n_slots as u64,
            cpu_us_per_expert: j.cpu_us_per_expert,
            maint_fwd: self.maint_fwd.load(Ordering::Relaxed),
            pf_on,
            combined: window_combined(j.n_slots, combined),
            staged_to_cpu: j.staged_to_cpu, // RT-1: counted from the exported slots; reported, never latched
        });
    }

    /// Tracks the `maint_fwd` sample split: called after `table_maintain(layer)` with the `maint_mark()` taken before it.
    pub fn maint_done(&self, layer: usize, mark_before: u64) {
        let last = self.last_layer.swap(layer, Ordering::Relaxed);
        if last == usize::MAX || layer <= last {
            self.maint_fwd.store(false, Ordering::Relaxed);
        }
        if self.cpu.maint_mark() != mark_before {
            self.maint_fwd.store(true, Ordering::Relaxed);
        }
    }
}

/// A window counts as combined only when it had CPU slots and the caller enqueued the combine.
#[cfg(any(feature = "sycl", test))]
fn window_combined(n_slots: u32, combined: bool) -> bool {
    n_slots > 0 && combined
}

#[cfg(all(test, feature = "sycl"))]
mod host_window_tests {
    // WP-S1q3 (U4, U5): the host-written window's pure parts.
    use super::*;
    use laiath_kernels::cpu_expert::{CpuExpDescHdr, CpuExpSlot};

    const GATE: usize = 589_824;
    const UP: usize = 589_824;
    const DOWN: usize = 720_896;

    #[laiath_test_macros::laiath_test(
        wl="ALL", suite="Pre-Checkin,CI", tier="T1", status="active", needs_gpu="no",
        model="model-agnostic", feature="cpu-expert", exe="none", api="none",
        judgment="deterministic-assert",
    )]
    #[test]
    fn host_slots_planes_are_record_base_plus_offsets() {
        let base = 0x10000u64;
        let entries = [(7u32, base), (9, base + 0x200000), (7, base)];
        let wgt = [0.5f32, 0.25, 0.125];
        let s = host_slots(&entries, &wgt, 2, GATE, UP, DOWN, 13).unwrap();
        let (offs, n) = super::super::expert_table::expert_plane_offsets(GATE, UP, DOWN, 13).unwrap();
        assert_eq!(n, 13);
        assert_eq!(s.len(), 3);
        for (i, sl) in s.iter().enumerate() {
            for p in 0..13 {
                assert_eq!(sl.planes[p], entries[i].1 + offs[p], "slot {i} plane {p}");
            }
            assert_eq!((sl.tok, sl.j, sl.expert, sl.weight), ((i / 2) as u32, (i % 2) as u32, entries[i].0, wgt[i]));
        }
        // The last plane (Q5_K qs) ends at the record end: base + gate + up + down.
        let d_nb = DOWN / 176;
        let last_len = (DOWN - d_nb * (2 + 2 + 12 + 32)) as u64;
        assert_eq!(s[0].planes[12] + last_len, base + 1_900_544);
        assert_eq!(GATE + UP + DOWN, 1_900_544);
        // Mismatched weight count / k = 0 are refused.
        assert!(host_slots(&entries, &wgt[..2], 2, GATE, UP, DOWN, 13).is_err());
        assert!(host_slots(&entries, &wgt, 0, GATE, UP, DOWN, 13).is_err());
    }

    #[laiath_test_macros::laiath_test(
        wl="ALL", suite="Pre-Checkin,CI", tier="T1", status="active", needs_gpu="no",
        model="model-agnostic", feature="cpu-expert", exe="none", api="none",
        judgment="deterministic-assert",
    )]
    #[test]
    fn host_window_desc_layout_two_slots() {
        let (cap_slots, hidden, seq_cap) = (4usize, 8usize, 2usize);
        let n = desc_bytes(seq_cap, cap_slots, hidden);
        let mut words = vec![0xA5A5_A5A5_A5A5_A5A5u64; n.div_ceil(8)]; // poison: every untouched byte stays 0xA5
        let desc = words.as_mut_ptr() as *mut u8;
        let slots = host_slots(&[(3, 0x1000), (5, 0x9000)], &[1.0, 2.0], 2, GATE, UP, DOWN, 13).unwrap();
        // SAFETY: `desc` has `desc_bytes(..)` writable bytes.
        unsafe {
            write_desc_hdr(desc, 1, hidden as u32, 16, 13, laiath_kernels::cpu_expert::NUM_INT8, cap_slots as u32);
            write_desc_slots(desc, &slots);
            // seq is not yet published
            let hdr = desc as *const CpuExpDescHdr;
            assert_eq!(std::ptr::read_volatile(std::ptr::addr_of!((*hdr).seq)), 0xA5A5_A5A5);
            publish_desc_seq(desc, 42);
            assert_eq!(std::ptr::read_volatile(std::ptr::addr_of!((*hdr).seq)), 42);
            assert_eq!(std::ptr::read_volatile(std::ptr::addr_of!((*hdr).n_slots)), 2);
            assert_eq!(std::ptr::read_volatile(std::ptr::addr_of!((*hdr).seq_len)), 1);
            assert_eq!(std::ptr::read_volatile(std::ptr::addr_of!((*hdr).hidden)), hidden as u32);
            assert_eq!(std::ptr::read_volatile(std::ptr::addr_of!((*hdr).ff)), 16);
            assert_eq!(std::ptr::read_volatile(std::ptr::addr_of!((*hdr).down_dtype)), 13);
            assert_eq!(std::ptr::read_volatile(std::ptr::addr_of!((*hdr).cap_slots)), cap_slots as u32);
            for (i, want) in slots.iter().enumerate() {
                let got = std::ptr::read_unaligned((desc.add(DESC_HEADER_BYTES) as *const CpuExpSlot).add(i));
                assert_eq!((got.tok, got.j, got.expert, got.weight, got.planes), (want.tok, want.j, want.expert, want.weight, want.planes));
            }
            // slot records stop at slot 2: slot 3 and the x area keep the poison
            let tail = std::slice::from_raw_parts(desc.add(DESC_HEADER_BYTES + 2 * SLOT_BYTES), SLOT_BYTES);
            assert!(tail.iter().all(|&b| b == 0xA5));
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::sync::atomic::AtomicU32;

    #[derive(Default)]
    struct TestDone([AtomicU32; 2]);
    impl TestDone {
        fn land(&self, seq: u32) {
            self.0[parity(seq)].store(seq, Ordering::Release);
        }
    }
    impl DoneProbe for TestDone {
        fn done_seq(&self, p: usize) -> u32 {
            self.0[p].load(Ordering::Acquire)
        }
    }

    fn mk(force: bool, timeout_ms: u64) -> (CpuExpert, Arc<TestDone>) {
        let d = Arc::new(TestDone::default());
        (CpuExpert::new(d.clone(), force, CpuDiag::None).with_timeout(Duration::from_millis(timeout_ms)), d)
    }

    #[laiath_test_macros::laiath_test(
        wl="ALL", suite="Pre-Checkin,CI", tier="T1", status="active", needs_gpu="no",
        model="model-agnostic", feature="M2-cache-l2,cpu-expert", exe="none", api="none",
        judgment="deterministic-assert",
    )]
    #[test]
    fn cpu_knob_parse_matrix() {
        for v in [None, Some(""), Some("0"), Some("off"), Some("OFF")] {
            assert_eq!(parse_gate(v), (CpuGate::Off, None), "{v:?}");
        }
        for v in ["1", "on", "auto", "Auto"] {
            assert_eq!(parse_gate(Some(v)), (CpuGate::Auto, None), "{v}");
        }
        assert_eq!(parse_gate(Some("force")), (CpuGate::Force, None));
        assert_eq!(parse_gate(Some("junk")), (CpuGate::Off, Some("junk".to_string())));

        assert_eq!(parse_numerics(None), (CpuNumerics::Int8, None));
        assert_eq!(parse_numerics(Some("int8")), (CpuNumerics::Int8, None));
        assert_eq!(parse_numerics(Some("f32")), (CpuNumerics::F32, None));
        assert_eq!(parse_numerics(Some("bf16")), (CpuNumerics::Int8, Some("bf16".to_string())));

        assert_eq!(parse_diag(None), (CpuDiag::None, None));
        assert_eq!(parse_diag(Some("none")), (CpuDiag::None, None));
        assert_eq!(parse_diag(Some("sync")), (CpuDiag::Sync, None));
        assert_eq!(parse_diag(Some("nodrain")), (CpuDiag::NoDrain, None));
        assert_eq!(parse_diag(Some("verify")), (CpuDiag::Verify, None));
        assert_eq!(parse_diag(Some("nocombine")), (CpuDiag::NoCombine, None));
        assert_eq!(CpuDiag::NoCombine.as_str(), "nocombine");
        assert_eq!(parse_diag(Some("x")), (CpuDiag::None, Some("x".to_string())));

        assert_eq!(parse_cpu_list(None), Ok(None));
        assert_eq!(parse_cpu_list(Some("")), Ok(None));
        assert_eq!(parse_cpu_list(Some("0-3,8,10-11,2")), Ok(Some(vec![0, 1, 2, 3, 8, 10, 11])));
        assert_eq!(parse_cpu_list(Some("5")), Ok(Some(vec![5])));
        assert_eq!(parse_cpu_list(Some("3-1")), Err("3-1".to_string()));
        assert_eq!(parse_cpu_list(Some("a,b")), Err("a,b".to_string()));
    }

    #[laiath_test_macros::laiath_test(
        wl="ALL", suite="Pre-Checkin,CI", tier="T1", status="active", needs_gpu="no",
        model="model-agnostic", feature="M2-cache-l2,cpu-expert", exe="none", api="none",
        judgment="deterministic-assert",
    )]
    #[test]
    fn cpu_init_decision_matrix() {
        let ok = InitInputs { gate: CpuGate::Auto, gate_warn: false, bad_knob: false, table_active: true, stream_ok: false, avxvnni: true };
        assert_eq!(init_decision(&ok, || true), Ok(()));
        assert_eq!(init_decision(&InitInputs { gate: CpuGate::Force, ..ok }, || true), Ok(()));
        assert_eq!(init_decision(&InitInputs { gate: CpuGate::Off, ..ok }, || true), Err("gate_off"));
        assert_eq!(init_decision(&InitInputs { gate: CpuGate::Off, gate_warn: true, ..ok }, || true), Err("bad_value"));
        assert_eq!(init_decision(&InitInputs { bad_knob: true, ..ok }, || true), Err("bad_value"));
        assert_eq!(init_decision(&InitInputs { table_active: false, ..ok }, || true), Err("table_off"));
        assert_eq!(init_decision(&InitInputs { table_active: false, stream_ok: true, ..ok }, || true), Ok(()));
        assert_eq!(init_decision(&InitInputs { gate: CpuGate::Off, table_active: false, stream_ok: true, ..ok }, || true), Err("gate_off"));
        assert_eq!(init_decision(&InitInputs { avxvnni: false, ..ok }, || true), Err("no_avxvnni"));
        assert_eq!(init_decision(&ok, || false), Err("pool_start"));
        // the pool is only started when every other check passed
        let mut started = false;
        let _ = init_decision(&InitInputs { table_active: false, ..ok }, || {
            started = true;
            true
        });
        assert!(!started);
        let _ = init_decision(&InitInputs { gate: CpuGate::Off, ..ok }, || {
            started = true;
            true
        });
        assert!(!started);

        // Q2 eligibility: gate/up 12, down 13/14 only
        assert!(layer_eligible(12, 12, 13));
        assert!(layer_eligible(12, 12, 14));
        assert!(!layer_eligible(12, 12, 12));
        assert!(!layer_eligible(12, 12, 15));
        assert!(!layer_eligible(13, 12, 13));
        assert!(!layer_eligible(12, 13, 13));
        let (e, _) = mk(true, 10);
        e.set_layers(vec![true, false]);
        assert!(e.layer_active(0) && !e.layer_active(1) && !e.layer_active(2));

        let line = init_line(&InitEcho {
            on: false,
            source: "env",
            force: false,
            numerics: CpuNumerics::Int8,
            workers: 0,
            cpus: "none",
            bound: "none",
            diag: CpuDiag::None,
            reason: "gate_off",
            promote_after: None,
        });
        assert_eq!(
            line,
            "[moe_cpu] init state=off source=env mode=auto numerics=int8 workers=0 cpus=none bound=none isa=avxvnni q_on=0.05 q_off=0.035 diag=none reason=gate_off promote_after=off"
        );
        assert!(init_line(&InitEcho {
            on: true,
            source: "env",
            force: false,
            numerics: CpuNumerics::Int8,
            workers: 1,
            cpus: "0",
            bound: "yes",
            diag: CpuDiag::None,
            reason: "ok",
            promote_after: Some(2),
        })
        .ends_with(" reason=ok promote_after=2"));
        // RT-157: a bad PROMOTE_AFTER value refuses the whole CPU-expert runtime
        assert_eq!(
            init_decision(&InitInputs { bad_knob: bad_knob_of(false, false, false, true), ..ok }, || true),
            Err("bad_value")
        );
    }

    #[laiath_test_macros::laiath_test(
        wl="ALL", suite="Pre-Checkin,CI", tier="T1", status="active", needs_gpu="no",
        model="model-agnostic", feature="M2-cache-l2,cpu-expert", exe="none", api="none",
        judgment="deterministic-assert",
    )]
    #[test]
    fn parse_promote_after_values() {
        assert_eq!(parse_promote_after(None), (None, None));
        assert_eq!(parse_promote_after(Some("")), (None, None));
        assert_eq!(parse_promote_after(Some("0")), (None, None));
        assert_eq!(parse_promote_after(Some("2")), (Some(2), None));
        assert_eq!(parse_promote_after(Some(" 64 ")), (Some(64), None));
        for bad in ["1", "65", "x", "-3", "2.5"] {
            assert_eq!(parse_promote_after(Some(bad)), (None, Some(bad.to_string())), "{bad}");
        }
    }

    #[laiath_test_macros::laiath_test(
        wl="ALL", suite="Pre-Checkin,CI", tier="T1", status="active", needs_gpu="no",
        model="model-agnostic", feature="M2-cache-l2,cpu-expert", exe="none", api="none",
        judgment="deterministic-assert",
    )]
    #[test]
    fn bad_knob_of_inputs() {
        assert!(!bad_knob_of(false, false, false, false));
        assert!(bad_knob_of(true, false, false, false));
        assert!(bad_knob_of(false, true, false, false));
        assert!(bad_knob_of(false, false, true, false));
        assert!(bad_knob_of(false, false, false, true));
    }

    #[laiath_test_macros::laiath_test(
        wl="ALL", suite="Pre-Checkin,CI", tier="T1", status="active", needs_gpu="no",
        model="model-agnostic", feature="M2-cache-l2,cpu-expert", exe="none", api="none",
        judgment="deterministic-assert",
    )]
    #[test]
    fn cpu_policy_transition_matrix() {
        // q helper
        assert_eq!(policy_q(0, 0), None);
        assert_eq!(policy_q(1, 3), Some(0.25));
        // (start state, q class) x (dwell >= POLICY_DWELL / <): every evaluation is one full pooled window
        let w = POLICY_WINDOW_LOOKUPS;
        let hi = (w / 2, w / 2);
        let mid_h = (w as f64 * (Q_ON + Q_OFF) / 2.0) as u64; // Q_OFF <= q < Q_ON
        let mid = (mid_h, w - mid_h);
        let lo = (w / 100, w - w / 100);
        for (start_on, (host, vram), want_on) in [
            (false, hi, true),
            (false, mid, false), // between: stays off
            (false, lo, false),
            (true, hi, true),
            (true, mid, true), // between: hysteresis keeps on
            (true, lo, false),
        ] {
            // dwell satisfied: change allowed immediately
            let mut p = Policy::new(false);
            if start_on {
                assert_eq!(p.evaluate(hi.0, hi.1), Some(true));
                assert_eq!(p.apply_boundary(), Some(true));
                for _ in 0..POLICY_DWELL {
                    assert_eq!(p.evaluate(hi.0, hi.1), None);
                }
            }
            let ch = p.evaluate(host, vram);
            assert_eq!(p.latched(), want_on, "start_on={start_on} host={host}");
            assert_eq!(ch.is_some(), want_on != start_on);
            // change applies at the forward boundary only
            assert_eq!(p.applied(), start_on);
            assert_eq!(p.apply_boundary().is_some(), want_on != start_on);
            assert_eq!(p.applied(), want_on);

            // dwell not yet satisfied: a change right after the previous one is suppressed
            if want_on != start_on {
                let mut p = Policy::new(false);
                if start_on {
                    p.evaluate(hi.0, hi.1);
                    p.apply_boundary();
                    for _ in 0..POLICY_DWELL {
                        p.evaluate(hi.0, hi.1);
                    }
                }
                assert!(p.evaluate(host, vram).is_some()); // the change itself
                p.apply_boundary();
                for _ in 0..(POLICY_DWELL - 1) {
                    // opposite q: held by dwell
                    let (h, v) = if want_on { lo } else { hi };
                    assert_eq!(p.evaluate(h, v), None);
                    assert_eq!(p.latched(), want_on);
                }
                let (h, v) = if want_on { lo } else { hi };
                assert_eq!(p.evaluate(h, v), Some(!want_on), "evaluation POLICY_DWELL after the change reverts");
            }
        }
        // zero lookups -> no change, no dwell consumed
        let mut p = Policy::new(false);
        assert_eq!(p.evaluate(0, 0), None);
        assert!(!p.latched());
        // force bypass: on from the start, evaluations ignored
        let mut f = Policy::new(true);
        assert!(f.applied());
        assert_eq!(f.evaluate(0, w), None);
        assert!(f.latched() && f.apply_boundary().is_none() && f.applied());
        // echo
        assert_eq!(policy_line(true, 0.123456, 3, 12), "[moe_cpu] policy state=on q=0.1235 folds=3 step=12");
        // CpuExpert: change visible to layer_active only after the boundary
        let (e, _) = mk(false, 10);
        e.set_layers(vec![true]);
        assert!(!e.layer_active(0));
        assert_eq!(e.policy_evaluate(w / 2, w / 2), Some(true));
        assert!(e.policy_latched() && !e.layer_active(0));
        let line = e.forward_boundary(1, 4).expect("boundary applies");
        assert!(line.starts_with("[moe_cpu] policy state=on q=0.5000"));
        assert!(e.layer_active(0));
        assert!(e.forward_boundary(2, 8).is_none());
    }

    #[laiath_test_macros::laiath_test(
        wl="ALL", suite="Pre-Checkin,CI", tier="T1", status="active", needs_gpu="no",
        model="model-agnostic", feature="M2-cache-l2,cpu-expert", exe="none", api="none",
        judgment="deterministic-assert",
    )]
    #[test]
    fn cpu_policy_window_rows() {
        let w = POLICY_WINDOW_LOOKUPS;
        let qw = w / 4;
        // (a) quarter windows pool: no decision until the pool is full
        let mut p = Policy::new(false);
        for _ in 0..3 {
            assert_eq!(p.evaluate(qw / 2, qw - qw / 2), None);
            assert!(!p.latched());
        }
        assert_eq!(p.evaluate(qw / 2, qw - qw / 2), Some(true));
        // (b) the decision uses the pooled q, not the last interval's
        let mut p = Policy::new(false);
        assert_eq!(p.evaluate(qw / 2, qw - qw / 2), None);
        assert_eq!(p.evaluate(qw / 2, qw - qw / 2), None);
        assert_eq!(p.evaluate(qw / 2, qw - qw / 2), None);
        assert_eq!(p.evaluate(0, qw), Some(true)); // pooled q = 0.375 >= Q_ON although the last quarter had q = 0
        // (c) after a decision the pool is empty
        assert_eq!(p.evaluate(qw / 100, qw - qw / 100), None);
        // (d) a sub-window call does not advance dwell
        let hi = (w / 2, w / 2);
        let lo = (w / 100, w - w / 100);
        let mut p = Policy::new(false);
        assert_eq!(p.evaluate(hi.0, hi.1), Some(true));
        assert_eq!(p.evaluate(1, 1), None); // sub-window: pooled, no dwell consumed
        for _ in 0..(POLICY_DWELL - 1) {
            assert_eq!(p.evaluate(lo.0, lo.1), None);
        }
        assert_eq!(p.evaluate(lo.0, lo.1), Some(false));
    }

    #[laiath_test_macros::laiath_test(
        wl="ALL", suite="Pre-Checkin,CI", tier="T1", status="active", needs_gpu="no",
        model="model-agnostic", feature="M2-cache-l2,cpu-expert", exe="none", api="none",
        judgment="deterministic-assert",
    )]
    #[test]
    fn cpu_window_parity_rows() {
        assert_eq!(parity(1), 1);
        assert_eq!(parity(2), 0);
        assert_eq!(parity(7), 1);
        let (e, d) = mk(false, 50);
        let w1 = e.begin().unwrap();
        assert_eq!((w1.seq(), w1.parity()), (1, 1)); // seq starts at 1
        d.land(1);
        assert!(w1.join().is_ok(), "joined thread panicked");
        let w2 = e.begin().unwrap();
        assert_eq!((w2.seq(), w2.parity()), (2, 0));
        d.land(2);
        assert!(w2.join().is_ok(), "joined thread panicked");
        let w3 = e.begin().unwrap();
        assert_eq!((w3.seq(), w3.parity()), (3, 1));
        d.land(3);
        assert!(w3.join().is_ok(), "joined thread panicked");
        // header write only after join(w-2)
        assert!(header_write_allowed(1, 0) && header_write_allowed(2, 0));
        assert!(!header_write_allowed(3, 0));
        assert!(header_write_allowed(3, 1));
        assert!(!header_write_allowed(5, 2) && header_write_allowed(5, 3));
        // regrow only after drain + idle
        assert!(!needs_regrow(8, 8) && needs_regrow(8, 9));
        for (idle, drained, ok) in [(true, true, true), (true, false, false), (false, true, false), (false, false, false)] {
            assert_eq!(regrow_allowed(idle, drained), ok);
        }
        assert_eq!(seq_cap_for(1, 3), 8);
        assert_eq!(seq_cap_for(4, 3), 16);
        assert_eq!(SLOT_BYTES, 120);
        assert_eq!(desc_bytes(8, 64, 2048), 32 + 64 * 120 + 8 * 2048 * 4);
        assert_eq!(res_bytes(8, 2048), 8 + 8 * 2048 * 4);
        // an armed window blocks the next begin (busy) until it lands
        let (e, d) = mk(false, 50);
        let w = e.begin().unwrap();
        assert!(!e.idle());
        assert_eq!(e.begin().err(), Some(BeginError::Busy));
        d.land(w.seq());
        assert!(w.join().is_ok(), "joined thread panicked");
        assert!(e.idle());
        // F1: regrown result buffers keep the idle rule true for the last armed seq
        for a in [0u32, 1, 2, 7] {
            let words = regrow_done_words(a);
            assert_eq!(words[parity(a)], a, "a={a}");
            if a >= 1 {
                assert_eq!(words[1 - parity(a)], a - 1, "a={a}");
            }
            let (e, d) = mk(false, 50);
            for _ in 0..a {
                let w = e.begin().unwrap();
                d.land(w.seq());
                assert!(w.join().is_ok(), "joined thread panicked");
            }
            assert_eq!(e.armed_seq(), a);
            // simulate the regrow: new buffers loaded from the helper's words
            d.0[0].store(words[0], Ordering::Release);
            d.0[1].store(words[1], Ordering::Release);
            assert!(e.idle(), "a={a}");
            let w = e.begin().unwrap();
            assert_eq!(w.seq(), a + 1);
            d.land(w.seq());
            assert!(w.join().is_ok(), "joined thread panicked");
        }
    }

    #[laiath_test_macros::laiath_test(
        wl="ALL", suite="Pre-Checkin,CI", tier="T1", status="active", needs_gpu="no",
        model="model-agnostic", feature="M2-cache-l2,cpu-expert", exe="none", api="none",
        judgment="deterministic-assert",
    )]
    #[test]
    fn cpu_maint_requires_idle() {
        assert_eq!(maint_decision(true), MaintDecision::Proceed);
        assert_eq!(maint_decision(false), MaintDecision::DeferBusy);
        let (e, d) = mk(false, 50);
        assert_eq!(e.maint_check(), MaintDecision::Proceed);
        assert_eq!(e.snapshot().maint_deferred_busy, 0);
        let w = e.begin().unwrap();
        assert!(!e.idle());
        assert_eq!(e.maint_check(), MaintDecision::DeferBusy);
        assert_eq!(e.maint_check(), MaintDecision::DeferBusy);
        assert_eq!(e.snapshot().maint_deferred_busy, 2);
        d.land(w.seq());
        assert!(e.idle());
        assert!(w.join().is_ok(), "joined thread panicked");
        assert_eq!(e.maint_check(), MaintDecision::Proceed);
        assert_eq!(e.snapshot().maint_deferred_busy, 2);
    }

    #[laiath_test_macros::laiath_test(
        wl="ALL", suite="Pre-Checkin,CI", tier="T1", status="active", needs_gpu="no",
        model="model-agnostic", feature="M2-cache-l2,cpu-expert", exe="none", api="none",
        judgment="deterministic-assert",
    )]
    #[test]
    fn cpu_abandon_window_rows() {
        // (a) guard dropped between begin and join: waits done_seq, no combine, latched abandoned
        let (e, d) = mk(false, 2000);
        let landed = {
            let d = d.clone();
            let w = e.begin().unwrap();
            let seq = w.seq();
            let t = std::thread::spawn(move || {
                std::thread::sleep(Duration::from_millis(30));
                d.land(seq);
            });
            drop(w); // early exit
            t
        };
        assert!(landed.join().is_ok(), "joined thread panicked");
        let s = e.snapshot();
        assert_eq!((s.abandoned, s.combines, s.join_timeouts), (1, 0, 0));
        assert_eq!(e.off_reason(), Some("abandoned"));
        assert!(e.idle());
        assert_eq!(e.begin().err(), Some(BeginError::Off)); // no later arm
        e.set_layers(vec![true]);
        assert!(!e.layer_active(0));

        // (b) held worker past the bound (via the guard Drop): latched join_timeout, busy until done lands
        let (e, d) = mk(false, 20);
        let w = e.begin().unwrap();
        let seq = w.seq();
        drop(w);
        assert_eq!(e.off_reason(), Some("join_timeout"));
        let s = e.snapshot();
        assert_eq!((s.abandoned, s.join_timeouts), (1, 1));
        assert!(!e.idle());
        assert_eq!(e.maint_check(), MaintDecision::DeferBusy);
        assert_eq!(e.begin().err(), Some(BeginError::Off));
        d.land(seq);
        assert!(e.idle());
        assert_eq!(e.maint_check(), MaintDecision::Proceed);
        assert_eq!(e.snapshot().maint_deferred_busy, 1);

        // cancel_unsubmitted: no latch, no stall
        let (e, _d) = mk(false, 20);
        let w = e.begin().unwrap();
        let s0 = w.seq();
        w.cancel_unsubmitted();
        assert!(e.idle() && e.off_reason().is_none());
        assert_eq!(e.snapshot().armed, 0);
        // F2: the seq is given back (the pool consumes seqs strictly in order)
        let w = e.begin().unwrap();
        assert_eq!(w.seq(), s0);
        drop(w);
    }

    #[laiath_test_macros::laiath_test(
        wl="ALL", suite="Pre-Checkin,CI", tier="T1", status="active", needs_gpu="no",
        model="model-agnostic", feature="M2-cache-l2,cpu-expert", exe="none", api="none",
        judgment="deterministic-assert",
    )]
    #[test]
    fn cpu_drain_decision_rows() {
        for submitted in [false, true] {
            for before in [false, true] {
                for latched in [false, true] {
                    for diag in [CpuDiag::None, CpuDiag::Sync, CpuDiag::NoDrain, CpuDiag::Verify] {
                        let want = submitted && (before || latched) && diag != CpuDiag::NoDrain;
                        assert_eq!(drain_decision(submitted, before, latched, diag), want);
                    }
                }
            }
        }
        // same-call off -> on flip drains
        assert!(drain_decision(true, false, true, CpuDiag::None));
        assert!(!drain_decision(true, false, false, CpuDiag::None));
        assert!(!drain_decision(true, true, true, CpuDiag::NoDrain));
    }

    #[laiath_test_macros::laiath_test(
        wl="ALL", suite="Pre-Checkin,CI", tier="T1", status="active", needs_gpu="no",
        model="model-agnostic", feature="M2-cache-l2,cpu-expert", exe="none", api="none",
        judgment="deterministic-assert",
    )]
    #[test]
    fn cpu_join_timeout_latches_off() {
        let (e, d) = mk(false, 20);
        e.set_layers(vec![true]);
        let w = e.begin().unwrap();
        let seq = w.seq();
        assert_eq!(w.join(), Err(JoinTimeout));
        assert_eq!(e.off_reason(), Some("join_timeout"));
        assert_eq!(e.snapshot().join_timeouts, 1);
        assert!(!e.layer_active(0));
        assert_eq!(e.begin().err(), Some(BeginError::Off));
        assert!(!e.idle()); // busy until the leader lands
        d.land(seq);
        assert!(e.idle());
        assert_eq!(e.begin().err(), Some(BeginError::Off)); // still no later arm
    }

    /// Probe with worker rows: `panic_in_phases` proves `phases` is never called while the thread unwinds.
    #[derive(Default)]
    struct PhaseProbe {
        done: TestDone,
        panic_in_phases: bool,
        phases_called: AtomicBool,
    }
    impl DoneProbe for PhaseProbe {
        fn done_seq(&self, p: usize) -> u32 {
            self.done.done_seq(p)
        }
        fn phases(&self) -> Result<Vec<String>, &'static str> {
            self.phases_called.store(true, Ordering::SeqCst);
            if self.panic_in_phases {
                // the violation is the call itself (`phases_called`, asserted false by the test); an error keeps
                // the unwinding thread from a double panic
                return Err("phases must not run while unwinding");
            }
            Ok(vec!["w=0 phase=hold seq=1 in_phase_ms=25 cpu=3".to_string()])
        }
    }

    fn phase_cpu(probe: Arc<PhaseProbe>) -> CpuExpert {
        CpuExpert::new(probe, false, CpuDiag::None).with_timeout(Duration::from_millis(20))
    }

    #[laiath_test_macros::laiath_test(
        wl="ALL", suite="Pre-Checkin,CI", tier="T1", status="active", needs_gpu="no",
        model="model-agnostic", feature="cpu-expert", exe="none", api="none",
        judgment="deterministic-assert",
    )]
    #[test]
    fn join_timeout_emits_moment() {
        // cpu_expert.join: leader row (seq, waited, done_seq, armed_seq, timeout) then the probe's worker row
        crate::moment::take_test_blocks();
        let e = phase_cpu(Arc::new(PhaseProbe::default()));
        let w = e.begin().unwrap();
        assert_eq!(w.join(), Err(JoinTimeout));
        let b = crate::moment::take_test_blocks();
        assert_eq!(b.len(), 1, "{b:?}");
        let s = &b[0];
        assert!(s.contains("MOMENT site=cpu_expert.join pid="), "{s}");
        assert!(s.contains("status=ok rows=2\n"), "{s}");
        assert!(s.contains(" seq=1 waited_ms="), "{s}");
        assert!(s.contains(" done_seq=0 armed_seq=1 timeout_ms=20\n"), "{s}");
        assert!(s.contains("w=0 phase=hold seq=1 in_phase_ms=25 cpu=3\n"), "{s}");
        assert!(s.contains("MOMENT-END site=cpu_expert.join pid="), "{s}");
        // latch and counters are unchanged by the dump
        assert_eq!(e.off_reason(), Some("join_timeout"));
        assert_eq!(e.snapshot().join_timeouts, 1);

        // cpu_expert.drop: the abandoned window's timeout branch dumps the same rows under its own site
        let e = phase_cpu(Arc::new(PhaseProbe::default()));
        drop(e.begin().unwrap());
        let b = crate::moment::take_test_blocks();
        assert_eq!(b.len(), 1, "{b:?}");
        assert!(b[0].contains("MOMENT site=cpu_expert.drop pid="), "{}", b[0]);
        assert!(b[0].contains("status=ok rows=2\n"), "{}", b[0]);
        assert_eq!(e.off_reason(), Some("join_timeout"));

        // a window that lands in time prints nothing
        let p = Arc::new(PhaseProbe::default());
        let e = CpuExpert::new(p.clone(), false, CpuDiag::None).with_timeout(Duration::from_millis(500));
        let w = e.begin().unwrap();
        p.done.land(w.seq());
        assert_eq!(w.join(), Ok(()));
        assert!(crate::moment::take_test_blocks().is_empty());
    }

    #[laiath_test_macros::laiath_test(
        wl="ALL", suite="Pre-Checkin,CI", tier="T1", status="active", needs_gpu="no",
        model="model-agnostic", feature="cpu-expert", exe="none", api="none",
        judgment="deterministic-assert",
    )]
    #[test]
    fn join_timeout_moment_failed_without_phases() {
        crate::moment::take_test_blocks();
        let (e, _d) = mk(false, 20); // TestDone keeps the default `phases` -> no-phases
        let w = e.begin().unwrap();
        assert_eq!(w.join(), Err(JoinTimeout));
        let b = crate::moment::take_test_blocks();
        assert_eq!(b.len(), 1, "{b:?}");
        assert!(b[0].contains("MOMENT site=cpu_expert.join pid="), "{}", b[0]);
        assert!(b[0].contains("status=failed reason=no-phases\n"), "{}", b[0]);
        assert!(b[0].contains("MOMENT-END site=cpu_expert.join pid="), "{}", b[0]);
        // the latch still happens after a failed dump
        assert_eq!(e.off_reason(), Some("join_timeout"));
    }

    #[laiath_test_macros::laiath_test(
        wl="ALL", suite="Pre-Checkin,CI", tier="T1", status="active", needs_gpu="no",
        model="model-agnostic", feature="cpu-expert", exe="none", api="none",
        judgment="deterministic-assert",
    )]
    #[test]
    fn drop_during_unwind_no_abort() {
        // A window dropped while its thread unwinds and times out: no abort, no double panic, `phases` never called
        // (`phases_called` is asserted false), and the block says `reason=unwinding`. The thread-local capture is read by a guard
        // declared before the window, so it drops after the window's `Drop`.
        struct Capture(Arc<Mutex<Vec<String>>>);
        impl Drop for Capture {
            fn drop(&mut self) {
                *self.0.lock().unwrap() = crate::moment::take_test_blocks();
            }
        }
        let probe = Arc::new(PhaseProbe { panic_in_phases: true, ..Default::default() });
        let blocks = Arc::new(Mutex::new(Vec::new()));
        let (p2, b2) = (probe.clone(), blocks.clone());
        let r = std::thread::spawn(move || {
            let _cap = Capture(b2);
            let e = phase_cpu(p2);
            let _w = e.begin().unwrap();
            panic!("unwind with the window in flight");
        })
        .join();
        assert!(r.is_err());
        assert!(!probe.phases_called.load(Ordering::SeqCst), "phases ran while unwinding");
        let b = blocks.lock().unwrap();
        assert_eq!(b.len(), 1, "{b:?}");
        assert!(b[0].contains("MOMENT site=cpu_expert.drop pid="), "{}", b[0]);
        assert!(b[0].contains("status=failed reason=unwinding\n"), "{}", b[0]);
    }

    /// RA-12: the real `PinnedDone` over a held 2-worker pool reports the held workers; after `pool_stop` it reports
    /// `pool-not-started`. Needs two spare logical CPUs and the AVX ISA of the pool TU; skips (returns) otherwise.
    #[cfg(feature = "sycl")]
    #[laiath_test_macros::laiath_test(
        wl="ALL", suite="CI", tier="T2", status="active", needs_gpu="inference",
        model="model-agnostic", feature="cpu-expert", exe="none", api="none",
        judgment="deterministic-assert",
    )]
    #[test]
    fn pinned_done_join_timeout_moment() {
        use laiath_kernels::cpu_expert as pool;
        struct PoolGuard;
        impl Drop for PoolGuard {
            fn drop(&mut self) {
                pool::pool_hold(false);
                pool::pool_stop();
            }
        }
        let avail = std::thread::available_parallelism().map(|v| v.get()).unwrap_or(1);
        if !pool::isa_ok() || avail < 3 {
            eprintln!(
                "SKIP: pinned_done_join_timeout_moment needs the cpu-expert pool ISA and >= 3 CPUs (isa_ok={} cpus={})",
                pool::isa_ok(),
                avail
            );
            return;
        }
        let _g = PoolGuard;
        // never CPU 0: the last two logical CPUs
        let cpus = [(avail - 2) as i32, (avail - 1) as i32];
        pool::pool_start(&cpus, pool::NUM_INT8).expect("pool_start");

        // Two parity desc + result buffers (heap, stable addresses); window 1 carries zero slots (valid, completes at once).
        let dbytes = std::mem::size_of::<pool::CpuExpDescHdr>() + std::mem::size_of::<pool::CpuExpSlot>() + 16;
        let rbytes = std::mem::size_of::<pool::CpuExpResult>() + 16;
        let mut desc = [vec![0u64; dbytes.div_ceil(8)], vec![0u64; dbytes.div_ceil(8)]];
        let mut res = [vec![0u64; rbytes.div_ceil(8)], vec![0u64; rbytes.div_ceil(8)]];
        let d = [desc[0].as_mut_ptr() as *mut pool::CpuExpDescHdr, desc[1].as_mut_ptr() as *mut pool::CpuExpDescHdr];
        let r = [res[0].as_mut_ptr() as *mut pool::CpuExpResult, res[1].as_mut_ptr() as *mut pool::CpuExpResult];
        let done = Arc::new(PinnedDone::default());
        done.set(0, r[0] as *mut u32);
        done.set(1, r[1] as *mut u32);
        let e = CpuExpert::new(done.clone(), false, CpuDiag::None).with_timeout(Duration::from_millis(20));
        let w = e.begin().unwrap();
        let seq = w.seq();
        let p = parity(seq);
        unsafe {
            (*d[p]).n_slots = 0;
            (*d[p]).cap_slots = 1;
            std::sync::atomic::AtomicU32::from_ptr(std::ptr::addr_of_mut!((*d[p]).seq)).store(seq, Ordering::Release);
        }
        crate::moment::take_test_blocks();
        pool::pool_hold(true);
        unsafe { pool::pool_arm(d, r, seq).expect("arm") };
        // every worker reaches the hold loop (bounded poll, 5 s); only then does the join time out
        let t0 = Instant::now();
        while !pool::pool_phases().iter().all(|w| w.name() == "hold") || pool::pool_phases().len() != cpus.len() {
            assert!(t0.elapsed() < Duration::from_secs(5), "workers never reached hold");
            std::thread::sleep(Duration::from_millis(5));
        }
        assert_eq!(w.join(), Err(JoinTimeout));
        let b = crate::moment::take_test_blocks();
        assert_eq!(b.len(), 1, "{b:?}");
        assert!(b[0].contains("status=ok rows=3\n"), "{}", b[0]);
        assert!(b[0].contains("w=0 phase=hold"), "{}", b[0]);
        assert!(b[0].contains("cpu="), "{}", b[0]);

        // release: the window completes, then the stopped pool reports no workers
        pool::pool_hold(false);
        let t1 = Instant::now();
        while done.done_seq(p) != seq {
            assert!(t1.elapsed() < Duration::from_secs(10), "window did not complete after release");
            std::thread::sleep(Duration::from_millis(5));
        }
        pool::pool_stop();
        assert_eq!(done.phases(), Err("pool-not-started"));
    }

    #[laiath_test_macros::laiath_test(
        wl="ALL", suite="Pre-Checkin,CI", tier="T1", status="active", needs_gpu="no",
        model="model-agnostic", feature="M2-cache-l2,cpu-expert", exe="none", api="none",
        judgment="deterministic-assert",
    )]
    #[test]
    fn cpu_stats_accounting() {
        let (e, d) = mk(false, 50);
        for i in 0..6u32 {
            let w = e.begin().unwrap();
            d.land(w.seq());
            assert!(w.join().is_ok(), "joined thread panicked");
            let rows = if i < 4 { 1 } else { 3 };
            let lookups = rows as u64 * 8;
            let cpu = (i as u64 % 4) + if i == 5 { 0 } else { 1 };
            e.record_window(&WindowRecord {
                rows,
                lookups,
                cpu_slots: cpu,
                cpu_us_per_expert: 30.0 + i as f64,
                maint_fwd: i % 2 == 0,
                pf_on: i >= 3,
                combined: cpu > 0,
                staged_to_cpu: 0,
            });
        }
        e.record_drain();
        // F3: joined_valid matrix
        assert!(joined_valid(0, 0, 1) && joined_valid(3, 1, 1));
        assert!(!joined_valid(3, 0, 1) && !joined_valid(3, 2, 3));
        // F4: count_in_ranges (vram, ring); empty ranges and null pointers never match
        let r = (0x1000u64, 0x2000, 0x8000, 0x9000);
        assert_eq!(count_in_ranges(&[0x1000, 0x1fff, 0x2000, 0x8000, 0x8fff, 0x9000, 0, 0x500], r), 4);
        assert_eq!(count_in_ranges(&[0, 0x10, 0x8000], (0, 0, 0x8000, 0x8000)), 0);
        assert_eq!(count_in_ranges(&[0, 5], (0, 10, 0, 0)), 1); // null excluded even inside [0, hi)
        let s = e.snapshot();
        assert_eq!(s.armed, 6);
        assert_eq!(s.armed, s.joined);
        assert_eq!(s.windows, 6);
        let lookups: u64 = 4 * 8 + 2 * 24;
        assert_eq!(s.experts_cpu + s.experts_gpu, lookups);
        assert_eq!(s.combines + s.combine_skipped, 6);
        assert_eq!((s.maint_drains, s.abandoned, s.join_timeouts), (1, 0, 0));
        let line = e.stats_line();
        assert!(line.starts_with("[moe_cpu] stats windows=6 experts_cpu="), "{line}");
        assert!(line.contains(" rows_hist=1:4,3:2 staged_to_cpu=0"), "{line}");
        assert!(line.contains(" maint_ratio=") && !line.contains("maint_ratio=na"), "{line}");
        // empty stats print na ratios and none hist
        let (e2, _) = mk(false, 10);
        let l2 = e2.stats_line();
        assert!(l2.contains("cpu_us_med=na cpu_us_m1=na maint_ratio=na pf_ratio=na rows_hist=none"), "{l2}");
        // verify accumulator
        assert!(e2.verify_line().is_none());
        e2.record_verify(1, 0.01, 1.0);
        e2.record_verify(3, 0.5, 1.0);
        let v = e2.verify_line().unwrap();
        assert!(v.contains("calls=2 seq_lens=1,3 rel_l2_max=0.50000 a_over_g_max=1.0000 fails=1"), "{v}");
        assert!((verify_bound(1.0) - 0.046).abs() < 1e-12);
        // verify_rel: delta == G -> rel 0; a doubled combine -> rel 1; empty G -> None
        let bf = |x: f32| (x.to_bits() >> 16) as u16;
        let a0: Vec<u16> = [1.0f32, 2.0, -3.0, 0.5].iter().map(|&x| bf(x)).collect();
        let g: Vec<u16> = [0.5f32, -0.25, 1.0, 2.0].iter().map(|&x| bf(x)).collect();
        let a1: Vec<u16> = [1.5f32, 1.75, -2.0, 2.5].iter().map(|&x| bf(x)).collect();
        let (rel, aog) = verify_rel(&a0, &a1, &g).unwrap();
        assert!(rel < 1e-6 && aog > 0.0, "{rel} {aog}");
        let a1_dbl: Vec<u16> = [2.0f32, 1.5, -1.0, 4.5].iter().map(|&x| bf(x)).collect();
        assert!((verify_rel(&a0, &a1_dbl, &g).unwrap().0 - 1.0).abs() < 1e-6);
        assert!(verify_rel(&a0, &a1, &[0u16; 4]).is_none());
        // PinnedDone: null -> 0, set -> volatile read
        let pd = PinnedDone::default();
        assert_eq!(pd.done_seq(0), 0);
        let mut cell = 7u32;
        pd.set(1, &mut cell as *mut u32);
        assert_eq!(pd.done_seq(1), 7);
    }
}

#[cfg(test)]
mod cov_tests {
    use super::*;

    #[derive(Default)]
    struct CovDone([AtomicU32; 2]);
    impl CovDone {
        fn land(&self, seq: u32) {
            self.0[parity(seq)].store(seq, Ordering::Release);
        }
    }
    impl DoneProbe for CovDone {
        fn done_seq(&self, p: usize) -> u32 {
            self.0[p].load(Ordering::Acquire)
        }
    }

    fn cov_mk(force: bool, diag: CpuDiag) -> (CpuExpert, Arc<CovDone>) {
        let d = Arc::new(CovDone::default());
        (CpuExpert::new(d.clone(), force, diag).with_timeout(Duration::from_millis(30)), d)
    }

    fn bf(x: f32) -> u16 {
        (x.to_bits() >> 16) as u16
    }

    #[laiath_test_macros::laiath_test(
        wl="ALL", suite="Pre-Checkin,CI", tier="T1", status="active", needs_gpu="no",
        model="model-agnostic", feature="M2-cache-l2,cpu-expert", exe="none", api="none",
        judgment="deterministic-assert",
    )]
    #[test]
    fn cpu_expert_matches_naive() {
        // enums + echo lines
        assert_eq!(CpuNumerics::Int8.as_str(), "int8");
        assert_eq!(CpuNumerics::F32.as_str(), "f32");
        for (d, s) in [(CpuDiag::None, "none"), (CpuDiag::Sync, "sync"), (CpuDiag::NoDrain, "nodrain"), (CpuDiag::Verify, "verify")] {
            assert_eq!(d.as_str(), s);
        }
        let echo = InitEcho { on: true, source: "env", force: true, numerics: CpuNumerics::F32, workers: 4, cpus: "0-3", bound: "yes", diag: CpuDiag::Sync, reason: "none", promote_after: None };
        let l = init_line(&echo);
        assert!(l.contains("state=on source=env mode=force numerics=f32 workers=4 cpus=0-3 bound=yes") && l.contains("diag=sync reason=none"), "{l}");
        let echo = InitEcho { on: false, force: false, ..echo };
        let l = init_line(&echo);
        assert!(l.contains("state=off") && l.contains("mode=auto"), "{l}");
        assert_eq!(policy_line(false, 0.0123456, 3, 9), "[moe_cpu] policy state=off q=0.0123 folds=3 step=9");
        assert!(policy_line(true, 0.5, 1, 2).contains("state=on"));

        // init decision order; pool_start runs only on the last step
        let ok = InitInputs { gate: CpuGate::Auto, gate_warn: false, bad_knob: false, table_active: true, stream_ok: false, avxvnni: true };
        let mut called = false;
        assert_eq!(init_decision(&InitInputs { gate_warn: true, ..ok }, || { called = true; true }), Err("bad_value"));
        assert_eq!(init_decision(&InitInputs { bad_knob: true, ..ok }, || { called = true; true }), Err("bad_value"));
        assert_eq!(init_decision(&InitInputs { table_active: false, ..ok }, || { called = true; true }), Err("table_off"));
        assert_eq!(init_decision(&InitInputs { avxvnni: false, ..ok }, || { called = true; true }), Err("no_avxvnni"));
        assert!(!called);
        assert_eq!(init_decision(&InitInputs { table_active: false, stream_ok: true, ..ok }, || { called = true; true }), Ok(()));
        assert!(called);
        assert_eq!(init_decision(&ok, || false), Err("pool_start"));
        assert_eq!(init_decision(&ok, || true), Ok(()));

        // layer eligibility vs naive truth table
        for g in [11u32, 12] {
            for u in [11u32, 12] {
                for d in [12u32, 13, 14] {
                    assert_eq!(layer_eligible(g, u, d), g == 12 && u == 12 && d != 12, "{g} {u} {d}");
                }
            }
        }

        // policy_q, drain / maint / regrow helpers vs naive
        assert_eq!(policy_q(0, 0), None);
        assert_eq!(policy_q(1, 3), Some(0.25));
        assert_eq!(maint_decision(true), MaintDecision::Proceed);
        assert_eq!(maint_decision(false), MaintDecision::DeferBusy);
        for sub in [false, true] {
            for before in [false, true] {
                for latched in [false, true] {
                    for diag in [CpuDiag::None, CpuDiag::NoDrain] {
                        assert_eq!(drain_decision(sub, before, latched, diag), sub && (before || latched) && diag != CpuDiag::NoDrain);
                    }
                }
            }
        }
        assert_eq!(seq_cap_for(1, 0), 8);
        assert_eq!(seq_cap_for(16, 3), 64);
        set_seq_cap_hint(0); // the default value: no effect on other tests
        assert_eq!(desc_bytes(8, 4, 16), DESC_HEADER_BYTES + 4 * SLOT_BYTES + 8 * 16 * 4);
        assert_eq!(res_bytes(8, 16), RES_HEADER_BYTES + 8 * 16 * 4);
        assert!(needs_regrow(8, 9) && !needs_regrow(8, 8));
        assert!(regrow_allowed(true, true) && !regrow_allowed(true, false) && !regrow_allowed(false, true));
        assert_eq!(parity(3), 1);
        assert_eq!(regrow_done_words(0), [0, 0]);
        assert_eq!(regrow_done_words(5), [4, 5]);
        assert_eq!(regrow_done_words(4), [4, 3]);
        assert!(joined_valid(0, 99, 3) && joined_valid(2, 3, 3) && !joined_valid(2, 2, 3));
        let ranges = (100u64, 200, 300, 400);
        let p0s = [0u64, 100, 199, 200, 299, 300, 399, 400];
        let naive = p0s.iter().filter(|&&p| p != 0 && ((100..200).contains(&p) || (300..400).contains(&p))).count() as u64;
        assert_eq!(count_in_ranges(&p0s, ranges), naive);
        assert_eq!(count_in_ranges(&p0s, (0, 0, 0, 0)), 0);
        assert!(header_write_allowed(1, 0) && header_write_allowed(2, 0) && !header_write_allowed(3, 0) && header_write_allowed(3, 1));

        // Policy hysteresis
        let mut auto = Policy::new(false);
        assert!(!auto.applied() && !auto.latched());
        assert_eq!(auto.evaluate(1, 1), None); // below the window
        assert_eq!(auto.evaluate(POLICY_WINDOW_LOOKUPS, 0), Some(true));
        assert_eq!(auto.apply_boundary(), Some(true));
        assert_eq!(auto.apply_boundary(), None);
        assert!(auto.applied() && auto.latched() && auto.last_q() > Q_ON);
        // mid band keeps the latched state and the dwell blocks a flip
        assert_eq!(auto.evaluate(POLICY_WINDOW_LOOKUPS / 25, POLICY_WINDOW_LOOKUPS), None);
        assert_eq!(auto.evaluate(0, POLICY_WINDOW_LOOKUPS), Some(false));
        let mut frc = Policy::new(true);
        assert!(frc.applied());
        assert_eq!(frc.evaluate(0, POLICY_WINDOW_LOOKUPS), None);

        // verify math vs naive f64
        let a0: Vec<u16> = [1.0f32, 2.0, -3.0, 0.5].iter().map(|&x| bf(x)).collect();
        let g: Vec<u16> = [0.5f32, -0.25, 1.0, 2.0].iter().map(|&x| bf(x)).collect();
        let a1 = a0.clone(); // the combine added nothing
        let (rel, aog) = verify_rel(&a0, &a1, &g).unwrap();
        let gg: f64 = [0.5f64, -0.25, 1.0, 2.0].iter().map(|x| x * x).sum();
        let n0: f64 = [1.0f64, 2.0, -3.0, 0.5].iter().map(|x| x * x).sum();
        assert!((rel - 1.0).abs() < 1e-9, "{rel}");
        assert!((aog - n0.sqrt() / gg.sqrt()).abs() < 1e-9, "{aog}");
        assert!(verify_rel(&[], &[], &[]).is_none());

        // CpuExpert: layers, policy, verify sampling
        let (e, d) = cov_mk(false, CpuDiag::Verify);
        assert_eq!(e.diag(), CpuDiag::Verify);
        assert!(!e.layer_active(0));
        e.set_layers(vec![true, false]);
        e.set_layers(vec![false, false]); // second set ignored
        assert_eq!(e.policy_evaluate(POLICY_WINDOW_LOOKUPS, 0), Some(true));
        assert!(e.policy_latched());
        assert!(!e.layer_active(0)); // not applied until the boundary
        let line = e.forward_boundary(7, 11).unwrap();
        assert!(line.contains("state=on") && line.contains("folds=7 step=11"), "{line}");
        assert!(e.forward_boundary(7, 12).is_none());
        assert!(e.layer_active(0) && !e.layer_active(1) && !e.layer_active(9));
        assert!(e.verify_sample_due()); // first window
        e.verify_done();
        for _ in 0..15 {
            assert!(!e.verify_sample_due());
        }
        assert!(e.verify_sample_due());
        let (nv, _) = cov_mk(false, CpuDiag::None);
        assert!(!nv.verify_sample_due());

        // window lifecycle: begin -> busy -> join
        assert!(e.idle());
        let w = e.begin().unwrap();
        assert_eq!((w.seq(), w.parity(), e.armed_seq()), (1, 1, 1));
        assert!(!e.idle());
        assert_eq!(e.maint_check(), MaintDecision::DeferBusy);
        assert!(matches!(e.begin(), Err(BeginError::Busy)));
        d.land(1);
        assert!(w.join().is_ok());
        assert!(e.idle());
        assert_eq!(e.maint_check(), MaintDecision::Proceed);
        // cancel_unsubmitted gives the seq back
        let w2 = e.begin().unwrap();
        assert_eq!(w2.seq(), 2);
        w2.cancel_unsubmitted();
        assert_eq!(e.armed_seq(), 1);
        let w2b = e.begin().unwrap();
        assert_eq!(w2b.seq(), 2);
        d.land(2);
        assert!(w2b.join().is_ok(), "joined thread panicked");
        // a seq consumed before the cancel -> seq_gap latch
        let w3 = e.begin().unwrap();
        e.next_seq.fetch_add(1, Ordering::AcqRel);
        w3.cancel_unsubmitted();
        assert_eq!(e.off_reason(), Some("seq_gap"));
        assert!(matches!(e.begin(), Err(BeginError::Off)));
        assert!(!e.layer_active(0));
        e.latch_off("other"); // the first reason sticks
        assert_eq!(e.off_reason(), Some("seq_gap"));

        // join timeout and both drop paths (bounded by the 30 ms with_timeout)
        let (e2, _d2) = cov_mk(true, CpuDiag::None);
        let w = e2.begin().unwrap();
        assert_eq!(w.join(), Err(JoinTimeout));
        assert_eq!(e2.off_reason(), Some(REASON_JOIN_TIMEOUT));
        let (e3, d3) = cov_mk(true, CpuDiag::None);
        let w = e3.begin().unwrap();
        d3.land(1);
        drop(w);
        assert_eq!(e3.off_reason(), Some(REASON_ABANDONED));
        assert_eq!(e3.snapshot().abandoned, 1);
        let (e4, _d4) = cov_mk(true, CpuDiag::None);
        let w = e4.begin().unwrap();
        drop(w);
        assert_eq!(e4.off_reason(), Some(REASON_JOIN_TIMEOUT));
        let s4 = e4.snapshot();
        assert_eq!((s4.join_timeouts, s4.abandoned), (1, 1));

        // stats accounting vs naive
        e.record_drain();
        e.record_maint_overlap();
        assert_eq!(e.maint_mark(), 2);
        let recs = [
            WindowRecord { rows: 1, lookups: 8, cpu_slots: 4, cpu_us_per_expert: 10.0, maint_fwd: true, pf_on: true, combined: true, staged_to_cpu: 0 },
            WindowRecord { rows: 3, lookups: 24, cpu_slots: 0, cpu_us_per_expert: 0.0, maint_fwd: false, pf_on: false, combined: false, staged_to_cpu: 1 },
            WindowRecord { rows: 1, lookups: 8, cpu_slots: 8, cpu_us_per_expert: 20.0, maint_fwd: false, pf_on: false, combined: true, staged_to_cpu: 0 },
        ];
        for r in &recs {
            e.record_window(r);
        }
        let s = e.snapshot();
        assert_eq!((s.windows, s.experts_cpu, s.experts_gpu, s.combines, s.combine_skipped, s.staged_to_cpu), (3, 12, 28, 2, 1, 1));
        assert_eq!((s.maint_drains, s.maint_overlap, s.maint_deferred_busy), (1, 1, 1));
        // finish accounting: NoCombine counts combine_skipped, default counts combines
        // (a table-style call with diag NoCombine passes `combined = false`, so it counts combine_skipped)
        for (diag, combined, want_combines, want_skipped) in [(CpuDiag::None, true, 1u64, 0u64), (CpuDiag::NoCombine, false, 0, 1), (CpuDiag::None, false, 0, 1)] {
            let (r, _d) = cov_mk(true, diag);
            r.record_window(&WindowRecord { rows: 1, lookups: 8, cpu_slots: 4, cpu_us_per_expert: 1.0, maint_fwd: false, pf_on: false, combined: window_combined(4, combined), staged_to_cpu: 0 });
            let ss = r.snapshot();
            assert_eq!((ss.combines, ss.combine_skipped), (want_combines, want_skipped));
        }
        let sl = e.stats_line();
        assert!(sl.contains("rows_hist=1:2,3:1") && sl.contains("cpu_us_med=20.00 cpu_us_m1=20.00"), "{sl}");
        assert!(sl.contains("maint_ratio=0.50 pf_ratio=0.50"), "{sl}");
        // sample cap eviction and helpers
        let mut v: Vec<f64> = (0..SAMPLE_CAP).map(|i| i as f64).collect();
        push_sample(&mut v, -1.0);
        assert_eq!((v.len(), v[0], *v.last().unwrap()), (SAMPLE_CAP, 1.0, -1.0));
        assert_eq!(median(&[]), None);
        assert_eq!(ratio(&[1.0], &[0.0]), None);
        assert_eq!(fmt_opt(None), "na");
    }
}

#[cfg(test)]
mod cov_tests_w2 {
    // WP20b1 wave-2 coverage tests (plan 19, W2-MOD: the existing `cov_tests` module is left untouched).
    use super::*;

    /// Closure@106 (`bad`): every malformed shape returns the trimmed whole string as `Err`.
    #[laiath_test_macros::laiath_test(
        wl="ALL", suite="Pre-Checkin,CI", tier="T1", status="active", needs_gpu="no",
        model="model-agnostic", feature="M2-cache-l2,cpu-expert", exe="none", api="none",
        judgment="deterministic-assert",
    )]
    #[test]
    fn wp20b1_parse_cpu_list_malformed_returns_input() {
        assert_eq!(parse_cpu_list(Some(" x ")), Err("x".to_string()));
        assert_eq!(parse_cpu_list(Some("1-y")), Err("1-y".to_string()));
        assert_eq!(parse_cpu_list(Some("z-3")), Err("z-3".to_string()));
        assert_eq!(parse_cpu_list(Some("5-2")), Err("5-2".to_string()));
        assert_eq!(parse_cpu_list(Some("1,q")), Err("1,q".to_string()));
        assert_eq!(parse_cpu_list(Some("2-3,1")), Ok(Some(vec![1, 2, 3])));
    }

    #[cfg(feature = "sycl")]
    #[laiath_test_macros::laiath_test(
        wl="ALL", suite="Pre-Checkin,CI", tier="T1", status="active", needs_gpu="no",
        model="model-agnostic", feature="M2-cache-l2,cpu-expert", exe="none", api="none",
        judgment="deterministic-assert",
    )]
    #[test]
    fn wp20b1_join_ids_formats_list() {
        assert_eq!(join_ids::<usize>(&[]), "none");
        assert_eq!(join_ids(&[4usize, 5, 6]), "4,5,6");
        assert_eq!(join_ids(&[-1i32]), "-1");
    }

    #[cfg(feature = "sycl")]
    fn cov_gpu(name: &str) -> laiath_kernels::gpu::GpuDevice {
        match laiath_kernels::gpu::GpuDevice::init() {
            Ok(g) => {
                eprintln!("GPU_RAN={name}");
                g
            }
            Err(e) => panic!("{name}: GPU init failed (never skips): {e:?}"),
        }
    }

    /// A process-local `CpuRt` (never the `RT` global) over fresh pinned buffers; leaked for `&'static`.
    #[cfg(feature = "sycl")]
    fn cov_rt(seq_cap: usize, diag: CpuDiag, timeout: Duration) -> &'static CpuRt {
        let (n_used, hidden) = (2usize, 4usize);
        let done = Arc::new(PinnedDone::default());
        let bufs = CpuBuffers::new(seq_cap, n_used, hidden, &done).unwrap();
        let cpu = Arc::new(CpuExpert::new(done.clone(), false, diag).with_timeout(timeout));
        Box::leak(Box::new(CpuRt {
            mode: CpuMode::Table,
            cpu,
            bufs: Mutex::new(bufs),
            done,
            numerics: CpuNumerics::Int8,
            n_used,
            hidden,
            ff: 8,
            last_layer: std::sync::atomic::AtomicUsize::new(usize::MAX),
            maint_fwd: AtomicBool::new(false),
        }))
    }

    /// Plays the pool for window `seq`: result header `n_rows`, desc `n_slots`, then `done_seq` last.
    #[cfg(feature = "sycl")]
    fn cov_land(desc: *mut u8, res: *mut u8, seq: u32, n_slots: u32, n_rows: u32, plane0: u64) {
        // SAFETY: desc/res are live pinned buffers of the runtime (header + >= 1 slot; res header 8 B).
        unsafe {
            let hdr = desc as *mut laiath_kernels::cpu_expert::CpuExpDescHdr;
            std::ptr::write_volatile(std::ptr::addr_of_mut!((*hdr).n_slots), n_slots);
            let slot = desc.add(DESC_HEADER_BYTES) as *mut laiath_kernels::cpu_expert::CpuExpSlot;
            std::ptr::write_volatile(std::ptr::addr_of_mut!((*slot).planes[0]), plane0);
            std::ptr::write_volatile((res as *mut u32).add(1), n_rows);
            std::ptr::write_volatile(res as *mut u32, seq);
        }
    }

    #[cfg(feature = "sycl")]
    fn cov_active(rt: &'static CpuRt, seq_len: usize, ranges: (u64, u64, u64, u64)) -> (ActiveWindow, *mut u8, *mut u8, u32) {
        let win = rt.cpu.begin().unwrap();
        let (seq, p) = (win.seq(), win.parity());
        let (desc, res, cap_slots) = {
            let b = rt.bufs.lock().unwrap();
            (b.desc_ptr(p), b.res_ptr(p), b.cap_slots)
        };
        (ActiveWindow { win, desc, res, seq_len, ranges, cap_slots, stats0: None, saved_ptrs: Some(vec![7]) }, desc, res, seq)
    }

    /// CpuBuffers alloc_one / alloc / new / regrow / desc_ptr / res_ptr; oracle: `regrow_done_words` and `needs_regrow`
    /// (pure helpers of this file already unit-tested in `tests`).
    #[cfg(feature = "sycl")]
    #[laiath_test_macros::laiath_test(
        wl="ALL", suite="CI", tier="T2", status="active", needs_gpu="inference",
        model="model-agnostic", feature="M2-cache-l2,cpu-expert", exe="none", api="none",
        judgment="deterministic-assert",
    )]
    #[test]
    fn wp20b1_cpu_buffers_alloc_and_regrow() {
        let _g = cov_gpu("wp20b1_cpu_buffers_alloc_and_regrow");
        let done = PinnedDone::default();
        let mut b = CpuBuffers::new(2, 3, 16, &done).unwrap();
        assert_eq!((b.seq_cap, b.cap_slots, b.hidden), (8, 24, 16));
        assert!(!b.desc_ptr(0).is_null() && !b.res_ptr(1).is_null());
        assert_ne!(b.desc_ptr(0), b.desc_ptr(1));
        assert_ne!(b.res_ptr(0), b.res_ptr(1));
        // SAFETY: live zeroed pinned buffers.
        assert_eq!(unsafe { std::ptr::read_volatile(b.desc_ptr(0) as *const u32) }, 0);
        assert_eq!((done.done_seq(0), done.done_seq(1)), (0, 0));
        // nothing to do
        assert_eq!(b.regrow(8, 3, true, true, &done, 0), Ok(false));
        // needed but not allowed now
        let e = b.regrow(20, 3, false, true, &done, 0).unwrap_err();
        assert!(e.contains("needs drain + idle") && e.contains("idle=false"), "{e}");
        assert_eq!(b.seq_cap, 8);
        // grown with the idle rule seeded for armed seq 5 (odd parity holds 5, the other 4)
        assert_eq!(b.regrow(20, 3, true, true, &done, 5), Ok(true));
        assert_eq!((b.seq_cap, b.cap_slots), (20, 60));
        let words = regrow_done_words(5);
        assert_eq!((done.done_seq(0), done.done_seq(1)), (words[0], words[1]));
        assert_eq!((words[0], words[1]), (4, 5));
    }

    /// join_wait success (n_slots > 0, plane-0 in the vram range), combine with no slots, finish accounting.
    #[cfg(feature = "sycl")]
    #[laiath_test_macros::laiath_test(
        wl="ALL", suite="CI", tier="T2", status="active", needs_gpu="inference",
        model="model-agnostic", feature="M2-cache-l2,cpu-expert", exe="none", api="none",
        judgment="deterministic-assert",
    )]
    #[test]
    fn wp20b1_join_wait_ok_finish_combine() {
        let _g = cov_gpu("wp20b1_join_wait_ok_finish_combine");
        let rt = cov_rt(8, CpuDiag::None, Duration::from_millis(200));
        let (aw, desc, res, seq) = cov_active(rt, 3, (0x1000, 0x2000, 0, 0));
        cov_land(desc, res, seq, 1, 3, 0x1500);
        let j = rt.join_wait(aw).unwrap();
        assert_eq!((j.n_slots, j.seq_len, j.staged_to_cpu), (1, 3, 1));
        assert_eq!(j.saved_ptrs, Some(vec![7]));
        // SAFETY: `res` is a live buffer of >= RES_HEADER_BYTES.
        assert_eq!(j.y as usize, unsafe { res.add(RES_HEADER_BYTES) } as usize);
        rt.finish(&j, true, true);
        {
            let s = rt.cpu.stats.lock().unwrap();
            assert_eq!((s.windows, s.experts_cpu, s.combines, s.combine_skipped, s.staged_to_cpu), (1, 1, 1, 0, 1));
        }
        // second window: the pool computed no slot -> combine is a no-op and the window counts as skipped
        let (aw, desc, res, seq) = cov_active(rt, 2, (0, 0, 0, 0));
        cov_land(desc, res, seq, 0, 0, 0);
        let j = rt.join_wait(aw).unwrap();
        assert_eq!((j.n_slots, j.staged_to_cpu), (0, 0));
        assert!(rt.combine(&j, std::ptr::null_mut()).is_ok());
        rt.finish(&j, false, true);
        let s = rt.cpu.stats.lock().unwrap();
        assert_eq!((s.windows, s.combines, s.combine_skipped), (2, 1, 1));
    }

    /// join_wait failures: pool rejected the window (invalid_window latch) and the bounded wait expiring (join_timeout).
    #[cfg(feature = "sycl")]
    #[laiath_test_macros::laiath_test(
        wl="ALL", suite="CI", tier="T2", status="active", needs_gpu="inference",
        model="model-agnostic", feature="M2-cache-l2,cpu-expert", exe="none", api="none",
        judgment="deterministic-assert",
    )]
    #[test]
    fn wp20b1_join_wait_invalid_and_timeout() {
        let _g = cov_gpu("wp20b1_join_wait_invalid_and_timeout");
        crate::moment::take_test_blocks();
        let rt = cov_rt(8, CpuDiag::None, Duration::from_millis(200));
        let (aw, desc, res, seq) = cov_active(rt, 3, (0, 0, 0, 0));
        cov_land(desc, res, seq, 1, 0, 0); // slots exported but the pool reported 0 rows
        let e = rt.join_wait(aw).err().expect("invalid window");
        assert!(e.to_string().contains("rejected by the pool") && e.to_string().contains("n_slots=1 n_rows=0 seq_len=3"), "{e}");
        assert_eq!(rt.cpu.off_reason(), Some("invalid_window"));

        let rt = cov_rt(8, CpuDiag::None, Duration::from_millis(20));
        let (aw, _, _, _) = cov_active(rt, 1, (0, 0, 0, 0)); // done_seq never lands
        let e = rt.join_wait(aw).err().expect("join timeout");
        assert!(e.to_string().contains("timed out") && e.to_string().contains("latched off"), "{e}");
        assert_eq!(rt.cpu.off_reason(), Some(REASON_JOIN_TIMEOUT));
        crate::moment::take_test_blocks();
    }

    /// maint_done tracks the `maint_fwd` split: reset on a layer wrap, set when the maintenance mark moved.
    #[cfg(feature = "sycl")]
    #[laiath_test_macros::laiath_test(
        wl="ALL", suite="CI", tier="T2", status="active", needs_gpu="inference",
        model="model-agnostic", feature="M2-cache-l2,cpu-expert", exe="none", api="none",
        judgment="deterministic-assert",
    )]
    #[test]
    fn wp20b1_maint_done_tracks_split() {
        let _g = cov_gpu("wp20b1_maint_done_tracks_split");
        let rt = cov_rt(8, CpuDiag::None, Duration::from_millis(50));
        let mark = rt.cpu.maint_mark();
        rt.maint_done(3, mark); // first call (last == MAX) resets, mark unchanged
        assert!(!rt.maint_fwd.load(Ordering::Relaxed));
        assert_eq!(rt.last_layer.load(Ordering::Relaxed), 3);
        rt.maint_done(5, mark.wrapping_add(1)); // forward progress, mark moved
        assert!(rt.maint_fwd.load(Ordering::Relaxed));
        rt.maint_done(6, rt.cpu.maint_mark()); // progress, mark unchanged: flag stays
        assert!(rt.maint_fwd.load(Ordering::Relaxed));
        rt.maint_done(2, rt.cpu.maint_mark()); // layer <= last: wrap resets
        assert!(!rt.maint_fwd.load(Ordering::Relaxed));
        assert_eq!(rt.last_layer.load(Ordering::Relaxed), 2);
    }

    /// begin_window early exits: busy pool with a regrow needed, regrow then a latched path, verify sample readback.
    #[cfg(feature = "sycl")]
    #[laiath_test_macros::laiath_test(
        wl="ALL", suite="CI", tier="T2", status="active", needs_gpu="inference",
        model="model-agnostic", feature="M2-cache-l2,cpu-expert", exe="none", api="none",
        judgment="deterministic-assert",
    )]
    #[test]
    fn wp20b1_begin_window_early_exits() {
        use laiath_kernels::gpu::{raw_free_tracked, raw_malloc_device_only};
        let _g = cov_gpu("wp20b1_begin_window_early_exits");
        let dptrs = raw_malloc_device_only(16) as *mut u64;
        assert!(!dptrs.is_null());
        let args = |seq_len: usize| BeginArgs {
            ptrs: dptrs,
            n_planes: 1,
            n_total: 2,
            topk_idx: std::ptr::null(),
            topk_wgt: std::ptr::null(),
            x: std::ptr::null(),
            seq_len,
            down_dtype: 0,
            ranges: (0, 0, 0, 0),
        };
        // busy pool + regrow needed -> PCIe path, buffers unchanged
        let rt = cov_rt(8, CpuDiag::None, Duration::from_millis(50));
        let w = rt.cpu.begin().unwrap(); // armed, done_seq not landed -> not idle
        assert!(!rt.cpu.idle());
        assert!(rt.begin_window(&args(20)).unwrap().is_none());
        assert_eq!(rt.bufs.lock().unwrap().seq_cap, 8);
        w.cancel_unsubmitted();
        assert!(rt.cpu.idle());
        // idle: buffers regrow, the latched path then refuses the window
        rt.cpu.latch_off("cov_w2");
        assert!(rt.begin_window(&args(20)).unwrap().is_none());
        assert_eq!(rt.bufs.lock().unwrap().seq_cap, 20);
        // diag=verify: the first window is sampled (device plane array read back), latched path still refuses
        let rt = cov_rt(8, CpuDiag::Verify, Duration::from_millis(50));
        rt.cpu.latch_off("cov_w2");
        assert!(rt.begin_window(&args(4)).unwrap().is_none());
        assert_eq!(rt.cpu.off_reason(), Some("cov_w2"));
        raw_free_tracked(dptrs as *mut u8, 16);
    }
}

#[cfg(test)]
mod cov_tests_w3 {
    // WP28g3 wave-3 coverage tests (plan 20.5, W3-MOD: the existing test modules are left untouched).
    #[allow(unused_imports)]
    use super::*;

    #[cfg(feature = "sycl")]
    fn w3_gpu(name: &str) -> laiath_kernels::gpu::GpuDevice {
        match laiath_kernels::gpu::GpuDevice::init() {
            Ok(g) => {
                eprintln!("GPU_RAN={name}");
                g
            }
            Err(e) => panic!("{name}: GPU init failed (never skips): {e:?}"),
        }
    }

    /// A process-local `CpuRt` (never the `RT` global) over fresh pinned buffers; leaked for `&'static`.
    #[cfg(feature = "sycl")]
    fn w3_rt(seq_cap: usize, diag: CpuDiag, timeout: Duration) -> &'static CpuRt {
        let (n_used, hidden) = (2usize, 4usize);
        let done = Arc::new(PinnedDone::default());
        let bufs = CpuBuffers::new(seq_cap, n_used, hidden, &done).unwrap();
        let cpu = Arc::new(CpuExpert::new(done.clone(), false, diag).with_timeout(timeout));
        Box::leak(Box::new(CpuRt {
            mode: CpuMode::Table,
            cpu,
            bufs: Mutex::new(bufs),
            done,
            numerics: CpuNumerics::Int8,
            n_used,
            hidden,
            ff: 8,
            last_layer: std::sync::atomic::AtomicUsize::new(usize::MAX),
            maint_fwd: AtomicBool::new(false),
        }))
    }

    /// Device buffers for one `begin_window` call: `(ptrs[1 x 2] zeroed, topk_idx[2], topk_wgt[2], x[2 x 4])`.
    #[cfg(feature = "sycl")]
    fn w3_dev() -> (*mut u8, *mut u8, *mut u8, *mut u8) {
        use laiath_kernels::gpu::{raw_malloc_device_only, raw_memcpy_h2d};
        let (ptrs, idx, wgt, x) = (raw_malloc_device_only(16), raw_malloc_device_only(8), raw_malloc_device_only(8), raw_malloc_device_only(32));
        assert!(!ptrs.is_null() && !idx.is_null() && !wgt.is_null() && !x.is_null());
        let zeros = [0u8; 32];
        for (p, n) in [(ptrs, 16usize), (idx, 8), (wgt, 8), (x, 32)] {
            assert_eq!(raw_memcpy_h2d(p, zeros.as_ptr(), n), 0);
        }
        (ptrs, idx, wgt, x)
    }

    #[cfg(feature = "sycl")]
    fn w3_dev_free(d: (*mut u8, *mut u8, *mut u8, *mut u8)) {
        use laiath_kernels::gpu::raw_free_tracked;
        // SAFETY: plain FFI sync; the export kernel must have retired before its buffers are freed.
        unsafe { laiath_kernels::gpu::laiath_gpu_sync() };
        raw_free_tracked(d.0, 16);
        raw_free_tracked(d.1, 8);
        raw_free_tracked(d.2, 8);
        raw_free_tracked(d.3, 32);
    }

    #[cfg(feature = "sycl")]
    fn w3_args(d: (*mut u8, *mut u8, *mut u8, *mut u8)) -> BeginArgs {
        BeginArgs {
            ptrs: d.0 as *mut u64,
            n_planes: 1,
            n_total: 2,
            topk_idx: d.1 as *const i32,
            topk_wgt: d.2 as *const f32,
            x: d.3 as *const f32,
            seq_len: 2,
            down_dtype: 13,
            ranges: (0, 0, 0, 0),
        }
    }

    /// CpuBuffers::alloc_one: a pinned allocation the runtime refuses maps to the `cpu_expert pinned alloc` error (closure@457).
    #[cfg(feature = "sycl")]
    #[laiath_test_macros::laiath_test(
        wl="ALL", suite="CI", tier="T2", status="active", needs_gpu="inference",
        model="model-agnostic", feature="M2-cache-l2,cpu-expert", exe="none", api="none",
        judgment="deterministic-assert",
    )]
    #[test]
    fn wp28g3_alloc_one_refused_maps_to_error() {
        let _g = w3_gpu("wp28g3_alloc_one_refused_maps_to_error");
        let bytes = 1usize << 60;
        let e = CpuBuffers::alloc_one(bytes).err().expect("a 1 EiB pinned allocation must be refused");
        assert!(e.contains("cpu_expert pinned alloc") && e.contains(&bytes.to_string()), "{e}");
    }

    /// auto_cpus: whichever branch the host takes (hybrid atom list or last-4 logical CPUs) yields 1..=4 ascending ids.
    #[cfg(feature = "sycl")]
    #[laiath_test_macros::laiath_test(
        wl="ALL", suite="Pre-Checkin,CI", tier="T1", status="active", needs_gpu="no",
        model="model-agnostic", feature="M2-cache-l2,cpu-expert", exe="none", api="none",
        judgment="deterministic-assert",
    )]
    #[test]
    fn wp28g3_auto_cpus_shape() {
        let v = auto_cpus();
        assert!(!v.is_empty() && v.len() <= 4, "{v:?}");
        assert!(v.windows(2).all(|w| w[0] < w[1]), "{v:?}");
        let n = std::thread::available_parallelism().map_or(1, |n| n.get());
        if !std::path::Path::new("/sys/devices/cpu_atom/cpus").exists() {
            // fallback arm: the last four logical CPUs, never CPU 0 on a multi-core host
            assert_eq!(v, (n.saturating_sub(4).max(1)..n).collect::<Vec<_>>());
        }
    }

    /// begin_window: a regrow the allocator refuses latches `regrow_failed`; an export the ffi refuses (null routing
    /// arrays) writes the descriptor header, hands the window back and does not latch.
    #[cfg(feature = "sycl")]
    #[laiath_test_macros::laiath_test(
        wl="ALL", suite="CI", tier="T2", status="active", needs_gpu="inference",
        model="model-agnostic", feature="M2-cache-l2,cpu-expert", exe="none", api="none",
        judgment="deterministic-assert",
    )]
    #[test]
    fn wp28g3_begin_window_regrow_failed_and_export_refused() {
        let _g = w3_gpu("wp28g3_begin_window_regrow_failed_and_export_refused");
        let d = w3_dev();
        let rt = w3_rt(8, CpuDiag::None, Duration::from_millis(50));
        let huge = BeginArgs { seq_len: 1usize << 40, ..w3_args(d) };
        assert!(rt.begin_window(&huge).unwrap().is_none());
        assert_eq!(rt.cpu.off_reason(), Some("regrow_failed"));
        assert_eq!(rt.bufs.lock().unwrap().seq_cap, 8);

        // diag=verify: the first window is sampled (device plane array read back), then the export is refused
        let rt = w3_rt(8, CpuDiag::Verify, Duration::from_millis(50));
        let refused = BeginArgs { topk_idx: std::ptr::null(), ..w3_args(d) };
        assert!(rt.begin_window(&refused).unwrap().is_none());
        assert_eq!(rt.cpu.off_reason(), None);
        assert!(rt.cpu.idle());
        assert_eq!(rt.cpu.armed_seq(), 0);
        let desc = rt.bufs.lock().unwrap().desc_ptr(parity(1));
        let hdr = desc as *const laiath_kernels::cpu_expert::CpuExpDescHdr;
        // SAFETY: `desc` is a live pinned buffer of at least DESC_HEADER_BYTES, written by begin_window.
        let got = unsafe {
            [
                std::ptr::read_volatile(std::ptr::addr_of!((*hdr).seq_len)),
                std::ptr::read_volatile(std::ptr::addr_of!((*hdr).hidden)),
                std::ptr::read_volatile(std::ptr::addr_of!((*hdr).ff)),
                std::ptr::read_volatile(std::ptr::addr_of!((*hdr).down_dtype)),
                std::ptr::read_volatile(std::ptr::addr_of!((*hdr).numerics)),
                std::ptr::read_volatile(std::ptr::addr_of!((*hdr).cap_slots)),
            ]
        };
        assert_eq!(got, [2, 4, 8, 13, laiath_kernels::cpu_expert::NUM_INT8, 16]);
        w3_dev_free(d);
    }

    /// begin_window: the export is enqueued but the pool is not started, so `pool_arm` fails; the guard's Drop waits
    /// (bounded 20 ms), latches `join_timeout` and counts the window abandoned.
    #[cfg(feature = "sycl")]
    #[laiath_test_macros::laiath_test(
        wl="ALL", suite="CI", tier="T2", status="active", needs_gpu="inference",
        model="model-agnostic", feature="M2-cache-l2,cpu-expert", exe="none", api="none",
        judgment="deterministic-assert",
    )]
    #[test]
    fn wp28g3_begin_window_pool_arm_failed() {
        let _g = w3_gpu("wp28g3_begin_window_pool_arm_failed");
        laiath_kernels::cpu_expert::pool_stop(); // no pool: pool_arm returns -1
        crate::moment::take_test_blocks();
        let d = w3_dev();
        let rt = w3_rt(8, CpuDiag::None, Duration::from_millis(20));
        let e = rt.begin_window(&w3_args(d)).err().expect("pool_arm must fail without a pool");
        assert!(e.to_string().contains("cpu expert pool_arm failed rc=-1"), "{e}");
        assert_eq!(rt.cpu.off_reason(), Some(REASON_JOIN_TIMEOUT));
        assert_eq!(rt.cpu.snapshot().abandoned, 1);
        w3_dev_free(d);
        crate::moment::take_test_blocks();
    }

    /// begin_window -> join_wait -> combine -> finish over a real started pool: the window exports no CPU slot
    /// (every plane pointer is 0), so the pool completes it empty and the combine is skipped.
    #[cfg(feature = "sycl")]
    #[laiath_test_macros::laiath_test(
        wl="ALL", suite="CI", tier="T2", status="active", needs_gpu="inference",
        model="model-agnostic", feature="M2-cache-l2,cpu-expert", exe="none", api="none",
        judgment="deterministic-assert",
    )]
    #[test]
    fn wp28g3_begin_window_join_with_real_pool() {
        use laiath_kernels::cpu_expert as pool;
        struct PoolGuard;
        impl Drop for PoolGuard {
            fn drop(&mut self) {
                pool::pool_hold(false);
                pool::pool_stop();
            }
        }
        let _g = w3_gpu("wp28g3_begin_window_join_with_real_pool");
        let avail = std::thread::available_parallelism().map(|v| v.get()).unwrap_or(1);
        assert!(pool::isa_ok() && avail >= 3, "cpu-expert pool needs avx2/fma/f16c/avxvnni and >= 3 CPUs (isa_ok={} cpus={avail})", pool::isa_ok());
        pool::pool_stop();
        let _p = PoolGuard;
        // never CPU 0: the last two logical CPUs
        pool::pool_start(&[(avail - 2) as i32, (avail - 1) as i32], pool::NUM_INT8).expect("pool_start");
        let d = w3_dev();
        let rt = w3_rt(8, CpuDiag::None, Duration::from_secs(5));
        let aw = rt.begin_window(&w3_args(d)).unwrap().expect("window armed on the real pool");
        assert_eq!(aw.seq_len, 2);
        assert!(aw.saved_ptrs.is_none() && aw.stats0.is_some());
        let j = rt.join_wait(aw).unwrap();
        assert_eq!((j.n_slots, j.staged_to_cpu, j.seq_len), (0, 0, 2));
        assert_eq!(j.cpu_us_per_expert, 0.0);
        assert!(rt.combine(&j, std::ptr::null_mut()).is_ok());
        rt.finish(&j, false, true);
        {
            let s = rt.cpu.stats.lock().unwrap();
            assert_eq!((s.windows, s.experts_cpu, s.combines, s.combine_skipped), (1, 0, 0, 1));
        }
        w3_dev_free(d);
    }

    /// combine: a window with slots but an unusable result pointer reports the ffi return code.
    #[cfg(feature = "sycl")]
    #[laiath_test_macros::laiath_test(
        wl="ALL", suite="CI", tier="T2", status="active", needs_gpu="inference",
        model="model-agnostic", feature="M2-cache-l2,cpu-expert", exe="none", api="none",
        judgment="deterministic-assert",
    )]
    #[test]
    fn wp28g3_combine_ffi_failure_is_an_error() {
        let _g = w3_gpu("wp28g3_combine_ffi_failure_is_an_error");
        let rt = w3_rt(8, CpuDiag::None, Duration::from_millis(50));
        let j = Joined { n_slots: 1, y: std::ptr::null(), seq_len: 1, cpu_us_per_expert: 0.0, staged_to_cpu: 0, saved_ptrs: None };
        let e = rt.combine(&j, std::ptr::null_mut()).unwrap_err();
        assert!(e.to_string().contains("laiath_moe_cpu_combine failed (rc=-1)"), "{e}");
    }
}
