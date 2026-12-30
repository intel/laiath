// Copyright (C) 2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0

//! qwen4moe M-token verify forward (S2 C-VERIFY; plan §3 step 2, §4): the S1 prefill body over M <= 8 rows with
//! the head on EVERY row. Writes main FA KV and the indexer rows at `[P, P + M)`, advances GDN / PLE state and
//! `session.pos += M` (rollback is the caller's). M = 1 runs the same M-row body (no delegation to
//! `decode_step_qwen4moe`: its stream is private and it returns only the 2048 collapsed row).
//! No stop / eos logic here: the argmax is unmasked. Every rc != 0 is an `anyhow::bail!`.

#![cfg(feature = "sycl")]

use anyhow::{bail, Result};
use laiath_kernels::elementwise_q4_0 as elementwise;
use laiath_kernels::gpu::{DeviceBuffer, GpuDevice};
use laiath_kernels::hc_mix as k5;

use crate::model::arch::qwen4moe_kv::Qwen4MoeKv;
use crate::model::scratch::ScratchBuffers;
use crate::model::session_cache::GpuSessionCache;
use crate::model::weights::ModelWeights;

use super::qwen4moe::ple_history_sync;
use super::qwen4moe_prefill::{
    check_rc, hc_a, hc_bcde, hc_group_bf16, hc_low_rank, hc_mix_rows, run_chunk, verify_perrow_hc, Qwen4MoePrefillScratch,
    HC,
};

/// Largest verify run (1 + the draft depth).
pub const VERIFY_M_MAX: usize = 8;
const _: () = assert!(VERIFY_M_MAX == super::qwen4moe_verify_rule::VERIFY_M_MAX_RULE);

/// R18 refuse helper: guards one per-row loop of the verify path. On the iGPU (`q4m_igpu_batch_kernels`, so
/// `LAIATH_Q4M_FORCE_DGPU_KERNELS=1` keeps PR #349's dGPU behaviour) a verify of m = 2..=8 rows refuses the loop
/// unless the env `knob` allows it; a dGPU does nothing here (no counter, no line).
pub(crate) fn igpu_verify_rowloop_refuse(op: &'static str, m: usize, verify: bool, knob: bool) -> Result<()> {
    use super::qwen4moe_verify_rule as rule;
    let igpu = laiath_kernels::gpu::q4m_igpu_batch_kernels();
    if rule::verify_rowloop_refused(igpu, verify, m, knob) {
        rule::note_refused();
        bail!("qwen4moe verify m-row decline on iGPU: op={op} m={m} (per-row loop refused, plan 19.2)");
    }
    if rule::verify_rowloop_counted(igpu, verify, m, knob) {
        rule::note_rowloop();
        if rule::first_rowloop_line("helper", op) {
            eprintln!("[q4m_verify] rowloop op={op} m={m} knob={}", u8::from(knob));
        }
    }
    Ok(())
}

/// Result of [`verify_qwen4moe`], one entry per verified row.
pub struct VerifyOut {
    /// Greedy next token after each row (unmasked argmax of that row's logits).
    pub argmax: Vec<u32>,
    /// `[m, vocab]` host logits, when asked.
    pub logits: Option<Vec<f32>>,
    /// `[m, HC * hidden]` post-last-layer 8192-wide stream per row (the stream C-MTPFWD consumes), when asked.
    pub hc_rows: Option<Vec<f32>>,
}

/// Snapshot slots per GDN layer / PLE (the state after verify rows 0..VERIFY_M_MAX - 2).
pub const SNAP_SLOTS: usize = VERIFY_M_MAX - 1;

/// Device pointers of one GDN layer's per-row snapshot slots (slot t = the state after verify row t).
#[derive(Clone, Copy)]
pub(crate) struct RowSnapLayer {
    pub(crate) gdn: [*mut f32; SNAP_SLOTS],
    pub(crate) conv: [*mut f32; SNAP_SLOTS],
    /// Allocated slots (rows `0..n` can be kept).
    pub(crate) n: usize,
    /// K-M14 lazy commit of this layer ([`verify_gdn_lazy`]); `None` = the per-row slot snapshots.
    pub(crate) lazy: Option<LazyLayer>,
}

/// K-M14 lazy GDN commit of one layer: the live state is `base` (the cache buffer) plus `pending` log rows of
/// `log[cur]` not yet applied. A lazy verify replays them in-kernel, logs its own rows and stores only the state
/// after its last row (into gdn slot 0); [`Qwen4MoeRowSnaps::restore`] then just extends `pending`, a full accept
/// swaps slot 0 in ([`Qwen4MoeRowSnaps::resolve_open`]), and [`Qwen4MoeRowSnaps::materialize`] applies the rows.
#[derive(Clone, Copy)]
pub(crate) struct LazyLayer {
    pub(crate) log: [*mut f32; 2],
    pub(crate) cell: *const LazyCell,
}

/// The five launch arguments of one layer's lazy verify (`laiath_qwen4moe_gdn_core1_rows_lazy`; C-BUNDLE rows).
#[derive(Clone, Copy)]
pub(crate) struct LazyArgs {
    pub(crate) log_rd: *const f32,
    pub(crate) log_wr: *mut f32,
    pub(crate) n_rep: i32,
    pub(crate) log_off: i32,
    pub(crate) write_base: i32,
}

/// Host bookkeeping of one layer's lazy commit (atomics: the verify updates it through a shared reference).
#[derive(Default)]
pub(crate) struct LazyCell {
    /// Log rows of `log[cur]` the live state still lacks.
    pending: std::sync::atomic::AtomicUsize,
    /// Which of the two log buffers holds them.
    cur: std::sync::atomic::AtomicUsize,
    /// Rows of the last lazy verify not yet resolved (0 = none); its rows start at log row `off` of `log[cur]`.
    open_m: std::sync::atomic::AtomicUsize,
    off: std::sync::atomic::AtomicUsize,
}

impl LazyLayer {
    fn cell(&self) -> &LazyCell {
        // SAFETY: `cell` points into the `Qwen4MoeRowSnaps` the layer was made from, alive for the verify.
        unsafe { &*self.cell }
    }

    /// Launch arguments of a lazy verify of `m` rows on this layer (the "compute args" half of [`Self::run`]);
    /// `None` while an earlier verify is still open (`open_m > 0`). Reads the cell, writes nothing.
    pub(crate) fn launch_args(&self, m: usize) -> Option<LazyArgs> {
        use std::sync::atomic::Ordering::Relaxed;
        let c = self.cell();
        if c.open_m.load(Relaxed) > 0 {
            return None;
        }
        let (pending, cur) = (c.pending.load(Relaxed), c.cur.load(Relaxed));
        let flip = pending + m > laiath_kernels::qwen4moe::GDN_LAZY_LOG_ROWS;
        let (wcur, off) = if flip { (cur ^ 1, 0) } else { (cur, pending) };
        Some(LazyArgs {
            log_rd: self.log[cur], log_wr: self.log[wcur], n_rep: pending as i32, log_off: off as i32,
            write_base: flip as i32,
        })
    }

    /// Record the open verify of `m` rows after its launch with `args` succeeded (the "record on success" half of
    /// [`Self::run`]); `args` is the value [`Self::launch_args`] returned for the same `m`, the cell unchanged since.
    pub(crate) fn commit(&self, m: usize, args: &LazyArgs) {
        use std::sync::atomic::Ordering::Relaxed;
        let c = self.cell();
        let cur = c.cur.load(Relaxed);
        let wcur = if args.write_base != 0 { cur ^ 1 } else { cur };
        c.cur.store(wcur, Relaxed);
        c.pending.store(args.log_off as usize, Relaxed);
        c.open_m.store(m, Relaxed);
        c.off.store(args.log_off as usize, Relaxed);
    }

    /// Run this layer's m rows through `launch` (gets log_rd, log_wr, n_rep, log_off, write_base) and record the
    /// open verify on success.
    pub(crate) fn run(&self, m: usize, launch: impl FnOnce(*const f32, *mut f32, i32, i32, i32) -> i32) -> i32 {
        let Some(a) = self.launch_args(m) else {
            return -4;
        };
        let rc = launch(a.log_rd, a.log_wr, a.n_rep, a.log_off, a.write_base);
        if rc == 0 {
            self.commit(m, &a);
        }
        rc
    }

    /// Apply the pending rows to `live` in place (m = 0 launch); no-op when none.
    pub(crate) fn materialize(&self, live: *mut f32) -> Result<()> {
        materialize_cell(self.cell(), self.log, live)
    }
}

fn materialize_cell(c: &LazyCell, log: [*mut f32; 2], live: *mut f32) -> Result<()> {
    use std::sync::atomic::Ordering::Relaxed;
    anyhow::ensure!(c.open_m.load(Relaxed) == 0, "qwen4moe lazy GDN: materialize with an open verify");
    let pending = c.pending.load(Relaxed);
    if pending == 0 {
        return Ok(());
    }
    let (n_qk, n_v, sk, hid) = laiath_kernels::qwen4moe::GDN_CORE_DECODE_SHAPE;
    let n = std::ptr::null::<f32>();
    let rc = unsafe {
        laiath_kernels::qwen4moe::laiath_qwen4moe_gdn_core1_rows_lazy(
            n, n, n, n, std::ptr::null(), std::ptr::null(), live, std::ptr::null_mut(),
            log[c.cur.load(Relaxed)], std::ptr::null_mut(), pending as i32, 0, 1,
            n, n, n, n, std::ptr::null(), std::ptr::null(), std::ptr::null_mut(), std::ptr::null_mut(),
            std::ptr::null_mut(), 0, n_qk as i32, n_v as i32, sk as i32, hid as i32)
    };
    anyhow::ensure!(rc == 0, "qwen4moe lazy GDN: materialize {pending} rows rc={rc}");
    c.pending.store(0, Relaxed);
    Ok(())
}

/// `LAIATH_Q4M_GDN_LAZY` (read once; default on, `0` disables; needs [`verify_gdn_commit`]): K-M14 lazy GDN commit
/// of the snapshot verify (one 2 MiB state store per layer and verify instead of m; see [`LazyLayer`]).
pub(crate) fn verify_gdn_lazy() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| verify_gdn_commit() && laiath_diag::diag_env!("LAIATH_Q4M_GDN_LAZY").map_or(true, |v| v != "0"))
}

/// f32 elements of one lazy replay log (`Qwen4MoeRowSnaps::ensure` allocates two per GDN layer).
fn lazy_log_elems() -> usize {
    laiath_kernels::qwen4moe::GDN_LAZY_LOG_ROW * laiath_kernels::qwen4moe::GDN_LAZY_LOG_ROWS
}

/// Device bytes of the lazy replay logs of `n_gdn` GDN layers: `n_gdn x 2 x GDN_LAZY_LOG_ROW x GDN_LAZY_LOG_ROWS x 4`
/// (0 when the lazy commit is off). The C-POOL `verify_pf` term.
pub(crate) fn verify_lazy_log_bytes(n_gdn: usize, lazy: bool) -> u64 {
    if !lazy {
        return 0;
    }
    n_gdn as u64 * 2 * lazy_log_elems() as u64 * 4
}

/// Copy list (`dst[i][0..n[i]] = src[i][0..n[i]]`, f32 device pointers) built by
/// [`Qwen4MoeRowSnaps::restore_collect`] and issued by the caller as one multi-copy launch.
#[derive(Default)]
pub(crate) struct CopyList {
    pub(crate) src: Vec<*const f32>,
    pub(crate) dst: Vec<*mut f32>,
    pub(crate) n: Vec<i32>,
}

/// Per-row recurrent-state snapshots of a verify (no-replay rollback): for every allocated slot t the f32 GDN state
/// and conv state of every GDN layer and the PLE conv state after verify row t. The verify fills slots
/// `0..m - 1`; [`Qwen4MoeRowSnaps::restore`] copies slot `a` back after `a + 1` accepted rows. FA K/V, the indexer
/// and the MTP KV are positional (rows past the kept position are rewritten before any read), the bf16 state
/// copies are not written by the f32 verify, and the PLE token histories are host-side (rebuilt by the caller).
pub struct Qwen4MoeRowSnaps {
    gdn: Vec<Vec<DeviceBuffer<f32>>>,
    conv: Vec<Vec<DeviceBuffer<f32>>>,
    ple: Vec<DeviceBuffer<f32>>,
    /// K-M14 lazy commit: two replay logs per GDN layer and the per-layer bookkeeping (empty when off).
    log: Vec<[DeviceBuffer<f32>; 2]>,
    lz: Vec<LazyCell>,
    /// `LAIATH_Q4M_VERIFY_GDN_COMMIT` flip mode: the device addresses `gc.gdn_states[i]` held before the first
    /// flip since the last [`Qwen4MoeRowSnaps::settle`] (empty = nothing flipped). The flip moves buffer handles
    /// between `gc` and the slots; `settle` moves every original handle back into `gc` with the live content.
    home: Vec<usize>,
}

impl Default for Qwen4MoeRowSnaps {
    fn default() -> Self {
        Self::new()
    }
}

impl Qwen4MoeRowSnaps {
    pub fn new() -> Self {
        Self { gdn: Vec::new(), conv: Vec::new(), ple: Vec::new(), log: Vec::new(), lz: Vec::new(), home: Vec::new() }
    }

    /// Slots allocated.
    pub fn slots(&self) -> usize {
        self.gdn.len()
    }

    /// Device bytes held.
    pub fn bytes(&self) -> usize {
        let f = std::mem::size_of::<f32>();
        self.gdn.iter().chain(&self.conv).flatten().map(|b| b.len() * f).sum::<usize>()
            + self.ple.iter().map(|b| b.len() * f).sum::<usize>()
            + self.log.iter().flatten().map(|b| b.len() * f).sum::<usize>()
    }

    /// Grow to `n` slots (<= SNAP_SLOTS) shaped like `gc` (never shrinks; shapes are fixed per session cache).
    pub fn ensure(&mut self, gpu: &GpuDevice, gc: &GpuSessionCache, n: usize) -> Result<()> {
        anyhow::ensure!(n <= SNAP_SLOTS, "qwen4moe row snapshots: {n} slots > {SNAP_SLOTS}");
        let Some(ple) = gc.ple_conv_state.as_ref() else {
            bail!("qwen4moe row snapshots: GpuSessionCache has no ple_conv_state");
        };
        while self.gdn.len() < n {
            let mut g = Vec::with_capacity(gc.gdn_states.len());
            for b in &gc.gdn_states {
                g.push(gpu.alloc::<f32>(b.len())?);
            }
            let mut c = Vec::with_capacity(gc.gdn_conv_states.len());
            for b in &gc.gdn_conv_states {
                c.push(gpu.alloc::<f32>(b.len())?);
            }
            self.gdn.push(g);
            self.conv.push(c);
            self.ple.push(gpu.alloc::<f32>(ple.len())?);
        }
        if verify_gdn_lazy() && self.log.len() != gc.gdn_states.len() {
            let n = lazy_log_elems();
            anyhow::ensure!(
                self.lz.iter().all(|c| c.pending.load(std::sync::atomic::Ordering::Relaxed) == 0
                    && c.open_m.load(std::sync::atomic::Ordering::Relaxed) == 0),
                "qwen4moe row snapshots: lazy log realloc with pending rows"
            );
            self.log.clear();
            for _ in &gc.gdn_states {
                self.log.push([gpu.alloc::<f32>(n)?, gpu.alloc::<f32>(n)?]);
            }
            self.lz = (0..gc.gdn_states.len()).map(|_| LazyCell::default()).collect();
        }
        for t in 0..self.gdn.len() {
            anyhow::ensure!(
                self.gdn[t].len() == gc.gdn_states.len() && self.conv[t].len() == gc.gdn_conv_states.len()
                    && self.gdn[t].iter().zip(&gc.gdn_states).all(|(a, b)| a.len() == b.len())
                    && self.conv[t].iter().zip(&gc.gdn_conv_states).all(|(a, b)| a.len() == b.len())
                    && self.ple[t].len() == ple.len(),
                "qwen4moe row snapshots: the session cache shape changed"
            );
        }
        Ok(())
    }

    /// S1/perf (setup hotspot): ready a set kept from an earlier generation for the next one on `gc`, so a caller
    /// can hold one set across requests instead of allocating and freeing every slot per request. True when the set
    /// is settled (no flipped handle, no pending or open lazy row) and every held slot and log matches `gc`'s shapes;
    /// the lazy bookkeeping is then reset to its fresh state. Slot contents are stale, which is the same as a fresh
    /// allocation: a verify writes slot t at row t before any [`Self::restore`] reads it. False: drop the set and
    /// start from [`Self::new`].
    pub fn recycle(&mut self, gc: &GpuSessionCache) -> bool {
        use std::sync::atomic::Ordering::Relaxed;
        if !self.home.is_empty() || self.lz.iter().any(|c| c.pending.load(Relaxed) != 0 || c.open_m.load(Relaxed) != 0) {
            return false;
        }
        let Some(ple) = gc.ple_conv_state.as_ref() else {
            return false;
        };
        let shapes_ok = (0..self.gdn.len()).all(|t| {
            self.gdn[t].len() == gc.gdn_states.len() && self.conv[t].len() == gc.gdn_conv_states.len()
                && self.gdn[t].iter().zip(&gc.gdn_states).all(|(a, b)| a.len() == b.len())
                && self.conv[t].iter().zip(&gc.gdn_conv_states).all(|(a, b)| a.len() == b.len())
                && self.ple[t].len() == ple.len()
        });
        if !shapes_ok || (!self.log.is_empty() && self.log.len() != gc.gdn_states.len()) {
            return false;
        }
        for c in self.lz.iter_mut() {
            *c = LazyCell::default();
        }
        true
    }

    /// Slot pointers of GDN layer `gdn_idx`.
    pub(crate) fn layer(&self, gdn_idx: usize) -> RowSnapLayer {
        let mut l = RowSnapLayer {
            gdn: [std::ptr::null_mut(); SNAP_SLOTS], conv: [std::ptr::null_mut(); SNAP_SLOTS], n: self.gdn.len(),
            lazy: None,
        };
        if verify_gdn_lazy() && gdn_idx < self.log.len() && !self.gdn.is_empty() {
            l.lazy = Some(LazyLayer {
                log: [self.log[gdn_idx][0].as_mut_ptr(), self.log[gdn_idx][1].as_mut_ptr()],
                cell: &self.lz[gdn_idx] as *const LazyCell,
            });
        }
        for t in 0..self.gdn.len() {
            l.gdn[t] = self.gdn[t][gdn_idx].as_mut_ptr();
            l.conv[t] = self.conv[t][gdn_idx].as_mut_ptr();
        }
        l
    }

    /// Device pointer of PLE conv snapshot slot `t` (the batched PLE rows entry fills it, WP4b).
    pub(crate) fn ple_slot_ptr(&self, t: usize) -> Result<*mut f32> {
        self.ple
            .get(t)
            .map(|b| b.as_mut_ptr())
            .ok_or_else(|| anyhow::anyhow!("qwen4moe row snapshots: no PLE slot {t}"))
    }

    /// Device pointers of PLE slots `0..n` when each holds exactly `elems` floats (K-M13 m-row PLE mix); `None`
    /// when fewer slots are allocated, `n` exceeds the kernel's snapshot count, or a slot has another length.
    pub(crate) fn ple_slot_ptrs(&self, n: usize, elems: usize) -> Option<Vec<*mut f32>> {
        if n > laiath_kernels::ple::ple_mix_snap_max() || n > self.ple.len() {
            return None;
        }
        self.ple[..n].iter().map(|b| (b.len() == elems).then(|| b.as_mut_ptr())).collect()
    }

    /// Copy the live PLE conv state into slot `t` (ordered on the in-order queue).
    pub(crate) fn save_ple(&self, t: usize, live: &DeviceBuffer<f32>) -> Result<()> {
        let dst = self.ple.get(t).ok_or_else(|| anyhow::anyhow!("qwen4moe row snapshots: no PLE slot {t}"))?;
        d2d_async("ple save", dst, live)
    }

    /// Make slot `t` (the state after verify row t) the live state. The caller sets `session.pos` and the PLE token
    /// histories. Default: device copies slot -> live of every GDN state, GDN conv state and the PLE conv state.
    /// With [`verify_gdn_commit`]: the GDN state buffers of slot `t` and of `gc` swap handles (no copy; the live
    /// state then IS the slot's bytes, and the slot holds the old live buffer, which the next verify overwrites
    /// before any read: row t writes slot t), and the conv / PLE copies run as one `laiath_qwen4moe_multi_copy_f32`
    /// launch (the per-copy path if the kernel refuses). Every flip must be undone by [`Self::settle`] before `gc`
    /// is used outside the MTP round loop or dropped.
    pub fn restore(&mut self, t: usize, gc: &mut GpuSessionCache) -> Result<()> {
        anyhow::ensure!(t < self.gdn.len(), "qwen4moe row snapshots: restore slot {t} of {}", self.gdn.len());
        if !verify_gdn_commit() {
            for (d, s) in gc.gdn_states.iter().zip(&self.gdn[t]) {
                d2d_async("gdn restore", d, s)?;
            }
            for (d, s) in gc.gdn_conv_states.iter().zip(&self.conv[t]) {
                d2d_async("gdn conv restore", d, s)?;
            }
            if let Some(d) = gc.ple_conv_state.as_ref() {
                d2d_async("ple conv restore", d, &self.ple[t])?;
            }
            return Ok(());
        }
        let mut list = CopyList::default();
        self.restore_collect(t, gc, &mut list)?;
        let (src, dst, n) = (list.src, list.dst, list.n);
        if src.is_empty() {
            return Ok(());
        }
        let rc = if src.len() <= laiath_kernels::qwen4moe_verify_commit::MULTI_COPY_MAX {
            unsafe { laiath_kernels::qwen4moe_verify_commit::laiath_qwen4moe_multi_copy_f32(&src, &dst, &n) }
        } else {
            -4
        };
        if rc == -4 {
            for (d, s) in gc.gdn_conv_states.iter().zip(&self.conv[t]) {
                d2d_async("gdn conv restore", d, s)?;
            }
            if let Some(d) = gc.ple_conv_state.as_ref() {
                d2d_async("ple conv restore", d, &self.ple[t])?;
            }
            return Ok(());
        }
        anyhow::ensure!(rc == 0, "qwen4moe row snapshots: conv restore multi-copy rc={rc}");
        Ok(())
    }

    /// The host part of the [`verify_gdn_commit`] restore of slot `t` (everything [`Self::restore`] does except the
    /// device copy launch): swaps the GDN state handles (open lazy layers move their `pending` instead), sets
    /// `home`, and appends the conv / PLE copies (slot -> live) to `out` without launching. [`Self::restore`] issues
    /// `out` as one `multi_copy_f32`; `restore_many` (`mtp_qwen4moe.rs`) concatenates the lists of many sessions
    /// into ONE `multi_copy_tab_f32`. The caller must issue `out` before any kernel reads the conv / PLE state.
    pub(crate) fn restore_collect(&mut self, t: usize, gc: &mut GpuSessionCache, out: &mut CopyList) -> Result<()> {
        anyhow::ensure!(verify_gdn_commit(), "qwen4moe row snapshots: restore_collect needs LAIATH_Q4M_VERIFY_GDN_COMMIT");
        anyhow::ensure!(t < self.gdn.len(), "qwen4moe row snapshots: restore slot {t} of {}", self.gdn.len());
        anyhow::ensure!(
            gc.gdn_states.len() == self.gdn[t].len() && gc.gdn_conv_states.len() == self.conv[t].len(),
            "qwen4moe row snapshots: restore into a cache of a different shape"
        );
        for (d, s) in gc.gdn_states.iter().zip(&self.gdn[t]) {
            anyhow::ensure!(d.len() == s.len(), "qwen4moe row snapshots: gdn flip len {} != {}", d.len(), s.len());
        }
        if self.home.is_empty() {
            self.home = gc.gdn_states.iter().map(|b| b.as_ptr() as usize).collect();
        }
        for (i, (d, s)) in gc.gdn_states.iter_mut().zip(self.gdn[t].iter_mut()).enumerate() {
            // K-M14: a layer of an open lazy verify keeps its base; the kept rows become pending log rows.
            if let Some(c) = self.lz.get(i) {
                use std::sync::atomic::Ordering::Relaxed;
                let om = c.open_m.load(Relaxed);
                if om > 0 {
                    anyhow::ensure!(t + 1 < om, "qwen4moe row snapshots: lazy restore of row {t} of {om}");
                    c.pending.store(c.off.load(Relaxed) + t + 1, Relaxed);
                    c.open_m.store(0, Relaxed);
                    continue;
                }
            }
            std::mem::swap(d, s);
        }
        for (d, s) in gc.gdn_conv_states.iter().zip(&self.conv[t]) {
            anyhow::ensure!(d.len() == s.len(), "qwen4moe row snapshots: gdn conv len {} != {}", d.len(), s.len());
            out.src.push(s.as_ptr());
            out.dst.push(d.as_mut_ptr());
            out.n.push(s.len() as i32);
        }
        if let Some(d) = gc.ple_conv_state.as_ref() {
            let s = &self.ple[t];
            anyhow::ensure!(d.len() == s.len(), "qwen4moe row snapshots: ple conv len {} != {}", d.len(), s.len());
            out.src.push(s.as_ptr());
            out.dst.push(d.as_mut_ptr());
            out.n.push(s.len() as i32);
        }
        Ok(())
    }

    /// Undo every GDN state flip of [`Self::restore`] since the last settle: each `gc.gdn_states[i]` gets back the
    /// buffer it held before (its arena alias) with the current live content (one ordered device copy per flipped
    /// layer, once per generation), and the slots get back their own allocations. No-op when nothing was flipped.
    pub fn settle(&mut self, gc: &mut GpuSessionCache) -> Result<()> {
        self.resolve_open(gc)?;
        self.materialize(gc)?;
        if self.home.is_empty() {
            return Ok(());
        }
        anyhow::ensure!(
            self.home.len() == gc.gdn_states.len(),
            "qwen4moe row snapshots: settle into a cache of a different shape"
        );
        for i in 0..self.home.len() {
            let h = self.home[i];
            if gc.gdn_states[i].as_ptr() as usize == h {
                continue;
            }
            let Some(t) = (0..self.gdn.len()).find(|&t| self.gdn[t][i].as_ptr() as usize == h) else {
                bail!("qwen4moe row snapshots: settle lost the home buffer of GDN layer {i}");
            };
            std::mem::swap(&mut gc.gdn_states[i], &mut self.gdn[t][i]);
            d2d_async("gdn settle", &gc.gdn_states[i], &self.gdn[t][i])?;
        }
        self.home.clear();
        Ok(())
    }
}

impl Qwen4MoeRowSnaps {
    /// K-M14: the last lazy verify got no [`Self::restore`] (every row kept): its slot 0 (the state after its last
    /// row) becomes the live state by a handle swap, as the commit-mode restore does. Call before anything reads
    /// the cache's GDN states after a verify (the next verify, [`Self::settle`]).
    pub fn resolve_open(&mut self, gc: &mut GpuSessionCache) -> Result<()> {
        use std::sync::atomic::Ordering::Relaxed;
        if !self.lz.iter().any(|c| c.open_m.load(Relaxed) > 0) {
            return Ok(());
        }
        anyhow::ensure!(
            !self.gdn.is_empty() && self.gdn[0].len() == gc.gdn_states.len() && self.lz.len() == gc.gdn_states.len(),
            "qwen4moe row snapshots: lazy resolve into a cache of a different shape"
        );
        if self.home.is_empty() {
            self.home = gc.gdn_states.iter().map(|b| b.as_ptr() as usize).collect();
        }
        for (i, c) in self.lz.iter().enumerate() {
            if c.open_m.load(Relaxed) == 0 {
                continue;
            }
            std::mem::swap(&mut gc.gdn_states[i], &mut self.gdn[0][i]);
            c.pending.store(0, Relaxed);
            c.open_m.store(0, Relaxed);
        }
        Ok(())
    }

    /// K-M14: apply every layer's pending log rows to the live GDN states (one m = 0 launch per such layer). Call
    /// before a GDN state reader that is not a lazy verify (a plain verify, [`Self::settle`]).
    pub fn materialize(&mut self, gc: &mut GpuSessionCache) -> Result<()> {
        for (i, c) in self.lz.iter().enumerate() {
            let live = gc.gdn_states.get(i).map(|b| b.as_mut_ptr())
                .ok_or_else(|| anyhow::anyhow!("qwen4moe row snapshots: lazy materialize of layer {i}"))?;
            materialize_cell(c, [self.log[i][0].as_mut_ptr(), self.log[i][1].as_mut_ptr()], live)?;
        }
        Ok(())
    }
}

/// `LAIATH_Q4M_VERIFY_GDN_COMMIT` (read once; default on, `0` disables): the no-replay rollback
/// ([`Qwen4MoeRowSnaps::restore`]) makes the kept slot live by swapping the GDN state buffer handles of the slot and
/// the cache (30 x 2 MiB copies -> none) and copies the conv / PLE states in one launch (31 copies -> 1); the live
/// state bytes after the rollback are the same as with the copies.
pub(crate) fn verify_gdn_commit() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var("LAIATH_Q4M_VERIFY_GDN_COMMIT").map_or(true, |v| v != "0"))
}

/// Ordered async device copy `dst <- src` of equal-length buffers (anchored before the next kernel).
pub(crate) fn d2d_async(what: &str, dst: &DeviceBuffer<f32>, src: &DeviceBuffer<f32>) -> Result<()> {
    anyhow::ensure!(dst.len() == src.len(), "qwen4moe row snapshots: {what} len {} != {}", dst.len(), src.len());
    let rc = unsafe {
        laiath_kernels::gpu::laiath_gpu_memcpy_d2d_async(
            dst.as_mut_ptr() as *mut u8, src.as_ptr() as *const u8, (src.len() * std::mem::size_of::<f32>()) as i64,
        )
    };
    anyhow::ensure!(rc == 0, "qwen4moe row snapshots: {what} rc={rc}");
    Ok(())
}

/// Verify `ids` (1..=8 tokens) at `[session.pos, session.pos + ids.len())`. The caller has made the paged KV
/// blocks cover the range (`ensure_paged_block_capacity_self`).
pub fn verify_qwen4moe(
    weights: &ModelWeights,
    ids: &[u32],
    session: &mut crate::cache::Session,
    gpu: &GpuDevice,
    gc: &mut GpuSessionCache,
    want_logits: bool,
    want_hc_rows: bool,
) -> Result<VerifyOut> {
    verify_qwen4moe_snap(weights, ids, session, gpu, gc, want_logits, want_hc_rows, None)
}

/// [`verify_qwen4moe`] that also fills `snaps` slots `0..m - 1` with the recurrent state after each row (m >= 2,
/// `snaps` holding at least m - 1 slots); `None` is the plain verify.
#[allow(clippy::too_many_arguments)]
pub fn verify_qwen4moe_snap(
    weights: &ModelWeights,
    ids: &[u32],
    session: &mut crate::cache::Session,
    gpu: &GpuDevice,
    gc: &mut GpuSessionCache,
    want_logits: bool,
    want_hc_rows: bool,
    snaps: Option<&Qwen4MoeRowSnaps>,
) -> Result<VerifyOut> {
    verify_qwen4moe_snap_rows(weights, ids, session, gpu, gc, want_logits, want_hc_rows, snaps, None)
}

/// [`verify_qwen4moe_snap`] that also leaves the `[m, vocab]` f32 logits rows of the call on the device in
/// `logits_rows` (row r at `r * vocab`, the same values a host copy of `want_logits` holds), with no host copy of them:
/// the sampled verify draws its targets from there. `None` is [`verify_qwen4moe_snap`].
#[allow(clippy::too_many_arguments)]
pub fn verify_qwen4moe_snap_rows(
    weights: &ModelWeights,
    ids: &[u32],
    session: &mut crate::cache::Session,
    gpu: &GpuDevice,
    gc: &mut GpuSessionCache,
    want_logits: bool,
    want_hc_rows: bool,
    snaps: Option<&Qwen4MoeRowSnaps>,
    logits_rows: Option<&DeviceBuffer<f32>>,
) -> Result<VerifyOut> {
    let m = ids.len();
    if let Some(l) = logits_rows {
        anyhow::ensure!(
            l.len() >= m * weights.vocab_size,
            "qwen4moe verify: device logits rows hold {} values, {m} rows of {} need more", l.len(), weights.vocab_size
        );
    }
    super::qwen4moe_verify_rule::note_verify_call(m);
    // Every scoped note and refuse of this call counts only inside an iGPU verify (RT-242).
    let _scope = super::qwen4moe_verify_rule::VerifyScope::enter(laiath_kernels::gpu::q4m_igpu_batch_kernels() && m >= 2);
    if let Some(sn) = snaps {
        anyhow::ensure!(
            m < 2 || sn.slots() + 1 >= m,
            "qwen4moe verify: {m} rows need {} snapshot slots, {} held", m - 1, sn.slots()
        );
    }
    anyhow::ensure!((1..=VERIFY_M_MAX).contains(&m), "qwen4moe verify: {m} rows not in 1..={VERIFY_M_MAX}");
    let start_pos = session.pos;
    anyhow::ensure!(
        start_pos + m <= session.max_context,
        "context overflow: {start_pos} + {m} > {}", session.max_context
    );
    let Some(g4) = weights.qwen4moe.as_ref() else {
        bail!("qwen4moe verify: model has no qwen4moe globals");
    };
    let hidden = weights.hidden_size;
    let eps = weights.config.rms_eps;
    let vocab = weights.vocab_size;
    let low_rank = hc_low_rank(weights)?;
    let kv = Qwen4MoeKv::from_gguf(&weights.gguf, &weights.config).map_err(|e| anyhow::anyhow!(e))?;
    crate::spec_decode::dflash2::g_mark(6);

    ple_history_sync(&gc.ple_history, &mut session.ple_history);
    crate::spec_decode::dflash2::g_mark(7);

    // Same scratch acquisition as the prefill (`gc.chunked_scratch`); a 2048-row prefill scratch already covers M <= 8.
    // t316: a fresh verify scratch is sized for VERIFY_M_MAX rows, not this call's m. Sized at m, the first wider
    // verify of a request dropped and re-created it mid-request (t314 exp-5: 100-133 ms per first m=3 -> m=5 round,
    // 139-149 ms first m=7; steady 3,5 alternation costs nothing extra once it is wide enough).
    let m_alloc = m.max(VERIFY_M_MAX);
    let reuse = gc.chunked_scratch.is_some() && gc.chunked_scratch_seq_len >= m;
    let mut buf = if reuse {
        gc.chunked_scratch.take().expect("checked is_some")
    } else {
        let mtp_bp_reserve = if gc.mtp_bp_reserve_cap > 0 {
            crate::model::scratch::mtp_bp_layout_for_weights(weights, gc.mtp_bp_reserve_cap).bytes
        } else {
            0
        };
        gc.chunked_scratch = None;
        let b = ScratchBuffers::alloc_soa_opt(
            gpu, crate::model::forward::gemma4::prefill_dense_m_bucket(m_alloc), 1, weights,
            /*allow_fadonor=*/ false, mtp_bp_reserve,
        )?;
        gc.chunked_scratch_seq_len = m_alloc;
        b
    };
    let had = buf.qwen4moe_pf.as_ref().is_some_and(|s| s.m_cap >= m);
    // The prefill rows scratch too (grow-only): VERIFY_M_MAX rows at once instead of the next wider m (t316).
    Qwen4MoePrefillScratch::ensure(&mut buf.qwen4moe_pf, gpu, weights, low_rank, &g4.ple_params, m_alloc)?;
    let mut s = buf.qwen4moe_pf.take().expect("qwen4moe_pf ensured");
    if !had {
        // DA-23: once per process, the row-proportional part of the verify scratch (the fixed 64-row MoE scratch excluded).
        static PRINTED: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);
        if !PRINTED.swap(true, std::sync::atomic::Ordering::Relaxed) {
            let per_row = 3 * HC * s.hidden + 2 * HC + s.low_rank + 3 * s.hidden + s.emb_len + s.conv_channels + HC;
            eprintln!("[q4m_mtp] alloc verify bytes={}", s.m_cap * per_row * std::mem::size_of::<f32>());
        }
    }

    crate::spec_decode::dflash2::g_mark(8);
    let result = verify_body(
        weights, g4, &kv, ids, session, gpu, gc, &mut buf, &mut s, eps, vocab, hidden, want_logits, want_hc_rows, snaps,
        logits_rows.map(|l| l.as_mut_ptr()),
    );

    buf.qwen4moe_pf = Some(s);
    gc.chunked_scratch_seq_len = gc.chunked_scratch_seq_len.max(m);
    gc.chunked_scratch = Some(buf);
    let out = result?;
    session.pos += m;
    Ok(out)
}

/// `LAIATH_Q4M_VERIFY_HEAD_ROWS` (default on; `0` disables): the verify LM head runs as one m-row pass
/// ([`verify_head_rows_weight`]) instead of m per-row matvec + argmax pairs.
fn verify_head_rows() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var("LAIATH_Q4M_VERIFY_HEAD_ROWS").map_or(true, |v| v != "0"))
}

/// `LAIATH_Q4M_VERIFY_HEAD_DPAS` (read once; default off, `1` enables): the verify LM head + argmax of m <= 8 rows runs
/// the dGPU XMX kernel `laiath_qwen4moe_lm_head_rows_q8_0_dpas` (one pass over the Q8_0 weight, m-flat cost; row r
/// bitwise independent of m / position / other rows, tolerance vs the m = 1 aosparity kernel) instead of
/// `laiath_qwen4moe_lm_head_rows_q8_0` (bit-equal to m = 1, cost grows with m). Not on the iGPU.
pub(crate) fn verify_head_dpas() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| {
        laiath_diag::diag_env!("LAIATH_Q4M_VERIFY_HEAD_DPAS").is_ok_and(|v| v == "1")
            && !laiath_kernels::gpu::q4m_igpu_batch_kernels()
    })
}

/// The verify m-row LM head + argmax (no logits): the XMX kernel when [`verify_head_dpas`] and m <= 8 (falls back when
/// it refuses the shape, rc -5), else `laiath_qwen4moe_lm_head_rows_q8_0`.
#[allow(clippy::too_many_arguments)]
pub(crate) unsafe fn verify_head_rows_call(
    sc: *const u16, va: *const i8, x: *const f32, argmax: *mut i32, vocab: i32, hidden: i32, m: i32,
) -> i32 {
    use laiath_kernels::q8_0_dpas_rows as qd;
    unsafe {
        if verify_head_dpas() && (1..=qd::Q8_DPAS_ROWS_M_MAX as i32).contains(&m) {
            let rc = qd::laiath_qwen4moe_lm_head_rows_q8_0_dpas(sc, va, x, std::ptr::null_mut(), argmax, vocab, hidden, m);
            if rc != -5 {
                return rc;
            }
        }
        laiath_kernels::qwen4moe_lm_head::laiath_qwen4moe_lm_head_rows_q8_0(sc, va, x, std::ptr::null_mut(), argmax, vocab, hidden, m)
    }
}

/// The Q8_0 SOA (scales, values) of the output weight when the one-pass head applies: knob on, m within the
/// kernel's range, and the per-row head (`quant_matvec_batched_soa_kq`, m = 1) would run the Q8_0 aosparity kernel
/// (dtype Q8_0 with a `KQuantSoa::Q8_0` view and its SOA routing gates at their defaults), so the result is the same.
fn verify_head_rows_weight(weights: &ModelWeights, m: usize, vocab: usize, hidden: usize) -> Option<(*const u16, *const i8)> {
    static SOA_Q8: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    let soa_q8 = *SOA_Q8.get_or_init(|| {
        std::env::var("LAIATH_PREFILL_SOA_KQ").ok().as_deref() != Some("0")
            && std::env::var("LAIATH_PREFILL_SOA_KQ_Q8_0").ok().as_deref() != Some("0")
    });
    if !verify_head_rows() || !soa_q8 || m == 0 || m > laiath_kernels::qwen4moe_lm_head::LM_HEAD_ROWS_M_MAX
        || weights.output_dtype != 8 || hidden % 256 != 0
    {
        return None;
    }
    match &weights.output_kq_soa {
        Some(crate::model::weights::KQuantSoa::Q8_0 { scales, values }) if scales.len() >= vocab * hidden / 32 * 2 => {
            Some((scales.as_ptr() as *const u16, values.as_ptr() as *const i8))
        }
        _ => None,
    }
}

#[allow(clippy::too_many_arguments)]
fn verify_body(
    weights: &ModelWeights,
    g4: &crate::model::arch::qwen4moe::Qwen4MoeGlobals,
    kv: &Qwen4MoeKv,
    ids: &[u32],
    session: &mut crate::cache::Session,
    gpu: &GpuDevice,
    gc: &mut GpuSessionCache,
    buf: &mut ScratchBuffers,
    s: &mut Qwen4MoePrefillScratch,
    eps: f32,
    vocab: usize,
    hidden: usize,
    want_logits: bool,
    want_hc_rows: bool,
    snaps: Option<&Qwen4MoeRowSnaps>,
    logits_dev: Option<*mut f32>,
) -> Result<VerifyOut> {
    let m = ids.len();
    let pos0 = session.pos;
    let pos_delta = session.mrope_position_delta;
    run_chunk(weights, g4, kv, ids, pos0, session, gpu, gc, buf, s, snaps, 0, None, pos_delta)?;

    // Snapshot verify (WP-R1A, LAIATH_Q4M_VERIFY_PERROW_HC): the head mix of every row is the AR decode head mix
    // (COMBINE + output hc down/up + collapse into `s.mixed` row r, res updated in place as hc_a does).
    let head_rows = snaps.is_some()
        && m <= VERIFY_M_MAX
        && verify_perrow_hc()
        && (HC, hidden, s.low_rank) == laiath_kernels::qwen4moe::HC_MIX_DECODE_SHAPE
        && s.lo.len() >= s.low_rank + HC;
    if head_rows {
        unsafe {
            hc_mix_rows(
                s, k5::HC_MODE_COMBINE, s.block_out.as_ptr(), 0, weights.output_norm.as_ptr(), None,
                &g4.output_hc_down, &g4.output_hc_up, s.mixed.as_mut_ptr(), eps, m, weights.n_layers, "head",
            )?;
        }
    } else {
        // One batched head COMBINE over the M rows (adds the last layer's MoE output to the stream, writes `xn`).
        unsafe {
            hc_a(
                s, k5::HC_MODE_COMBINE, s.block_out.as_ptr(), 0, weights.output_norm.as_ptr(),
                std::ptr::null(), true, false, eps, 0, m,
            )?;
        }
    }

    let mut argmax = Vec::with_capacity(m);
    let mut logits = if want_logits { Vec::with_capacity(m * vocab) } else { Vec::new() };
    let mut row_logits = vec![0.0f32; if want_logits { vocab } else { 0 }];
    // BF16 views of the output hc (widened once into `hc_w` for the Q8_0 SOA variant; nothing else widens in the loop).
    let (w_down_head, w_up_head) = if head_rows {
        (std::ptr::null(), std::ptr::null())
    } else {
        let (_, d, u) = unsafe { hc_group_bf16(s, None, &g4.output_hc_down, &g4.output_hc_up)? };
        (d, u)
    };
    // Without host logits every row's argmax goes to its own `argmax_out` slot and the m ids come back in ONE
    // readback after the last row (no queue drain between the rows' heads). Same kernels, same order.
    // LAIATH_Q4M_VERIFY_HEAD_ROWS: the m rows' LM head + argmax in ONE pass over the Q8_0 output weight
    // (`laiath_qwen4moe_lm_head_rows_q8_0`: logits bit-identical to the per-row aosparity matvec, argmax equal to
    // `laiath_argmax_f32`), only where the per-row call below would reach that same aosparity kernel.
    let head_one_pass = if !want_logits && buf.argmax_out.len() >= m { verify_head_rows_weight(weights, m, vocab, hidden) } else { None };
    if let Some((sc, va)) = head_one_pass {
        if !head_rows {
            igpu_verify_rowloop_refuse("head_hc_rows", m, snaps.is_some(), !verify_perrow_hc())?;
            for r in 0..m {
                unsafe {
                    hc_bcde(s, w_down_head, w_up_head, s.mixed.as_mut_ptr().add(r * hidden), r, 1)?;
                }
            }
        }
        // `logits_dev`: the exact one-pass head also writes the m logits rows there (bit-identical to the per-row
        // matvec), as the ragged batch verify's head does when it writes logits.
        let rc = unsafe {
            match logits_dev {
                Some(p) => laiath_kernels::qwen4moe_lm_head::laiath_qwen4moe_lm_head_rows_q8_0(
                    sc, va, s.mixed.as_ptr(), p, buf.argmax_out.as_mut_ptr(), vocab as i32, hidden as i32, m as i32,
                ),
                None => verify_head_rows_call(
                    sc, va, s.mixed.as_ptr(), buf.argmax_out.as_mut_ptr(), vocab as i32, hidden as i32, m as i32,
                ),
            }
        };
        check_rc("verify LM head rows", rc)?;
        let mut a = vec![0i32; m];
        crate::spec_decode::dflash2::g_mark(15);
        buf.argmax_out.copy_to_host(&mut a)?;
        argmax.extend(a.iter().map(|&t| t as u32));
    } else if !want_logits && buf.argmax_out.len() >= m {
        igpu_verify_rowloop_refuse("head_lm_rows", m, snaps.is_some(), !verify_head_rows())?;
        for r in 0..m {
            if !head_rows {
                unsafe {
                    hc_bcde(s, w_down_head, w_up_head, s.mixed.as_mut_ptr().add(r * hidden), r, 1)?;
                }
            }
            let row = unsafe { s.mixed.as_ptr().add(r * hidden) };
            // `logits_dev`: row r's logits go straight to its device row (same kernels, no copy).
            let out = match logits_dev {
                Some(p) => unsafe { p.add(r * vocab) },
                None => buf.logits.as_mut_ptr(),
            };
            let rc = unsafe {
                crate::model::utils::quant_matvec_batched_soa_kq(
                    weights.output_dtype, weights.output.as_ptr(), &weights.output_soa, &weights.output_kq_soa,
                    row, out, 1, vocab as i32, hidden as i32, gpu,
                )
            };
            check_rc("verify LM head", rc)?;
            let rc = unsafe { elementwise::laiath_argmax_f32(out, vocab as i32, 0, 0, buf.argmax_out.as_mut_ptr().add(r)) };
            check_rc("verify argmax", rc)?;
        }
        let mut a = vec![0i32; m];
        crate::spec_decode::dflash2::g_mark(15);
        buf.argmax_out.copy_to_host(&mut a)?;
        argmax.extend(a.iter().map(|&t| t as u32));
    }
    let per_row = argmax.is_empty();
    if per_row {
        // The full-logit readback (tests, logprob requests) is the knob; the served greedy verify never gets here.
        igpu_verify_rowloop_refuse("head_logits_rows", m, snaps.is_some(), want_logits)?;
    }
    for r in (0..m).filter(|_| per_row) {
        if !head_rows {
            unsafe {
                hc_bcde(s, w_down_head, w_up_head, s.mixed.as_mut_ptr().add(r * hidden), r, 1)?;
            }
        }
        let row = unsafe { s.mixed.as_ptr().add(r * hidden) };
        // LM head on the weight's own dtype, one row at a time (the S1 last-row head).
        let rc = unsafe {
            crate::model::utils::quant_matvec_batched_soa_kq(
                weights.output_dtype, weights.output.as_ptr(), &weights.output_soa, &weights.output_kq_soa,
                row, buf.logits.as_mut_ptr(), 1, vocab as i32, hidden as i32, gpu,
            )
        };
        check_rc("verify LM head", rc)?;
        let rc = unsafe {
            elementwise::laiath_argmax_f32(buf.logits.as_ptr(), vocab as i32, 0, 0, buf.argmax_out.as_mut_ptr())
        };
        check_rc("verify argmax", rc)?;
        if let Some(p) = logits_dev {
            let rc = unsafe {
                laiath_kernels::gpu::laiath_gpu_memcpy_d2d_async(
                    p.add(r * vocab) as *mut u8, buf.logits.as_ptr() as *const u8, (vocab * std::mem::size_of::<f32>()) as i64,
                )
            };
            check_rc("verify logits row copy", rc)?;
        }
        let mut a = [0i32; 1];
        crate::spec_decode::dflash2::g_mark(15);
        buf.argmax_out.copy_to_host(&mut a)?;
        argmax.push(a[0] as u32);
        if want_logits {
            buf.logits.copy_to_host(&mut row_logits)?;
            logits.extend_from_slice(&row_logits);
        }
    }

    let hc_rows = if want_hc_rows {
        let n = m * HC * hidden;
        let mut v = vec![0.0f32; n];
        unsafe {
            laiath_kernels::gpu::laiath_gpu_memcpy_d2h_raw(
                v.as_mut_ptr() as *mut u8,
                s.res.as_ptr() as *const u8,
                (n * std::mem::size_of::<f32>()) as i64,
            );
        }
        Some(v)
    } else {
        None
    };
    Ok(VerifyOut { argmax, logits: want_logits.then_some(logits), hc_rows })
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::cache::Session;
    use crate::model::forward::qwen4moe::decode_step_qwen4moe;
    use crate::model::forward::qwen4moe_prefill::{
        prefill_qwen4moe, prefill_qwen4moe_with, QWEN4MOE_GPU_TEST_LOCK, Q4M_MTP_PREFILL_SLICE,
    };
    use crate::model::forward_result::DecodeOpts;
    use crate::model::gguf::GgufFile;

    /// C-POOL `verify_pf`: the lazy replay logs are `n_gdn x 2 x ROW x ROWS x 4` bytes, 0 when lazy is off.
    #[laiath_test_macros::laiath_test(
        wl="ALL", suite="Pre-Checkin,CI", tier="T1", status="active", needs_gpu="no",
        model="model-agnostic", feature="none", exe="none", api="none",
        judgment="deterministic-assert",
    )]
    #[test]
    fn verify_lazy_log_bytes() {
        use laiath_kernels::qwen4moe::{GDN_LAZY_LOG_ROW, GDN_LAZY_LOG_ROWS};
        assert_eq!(super::verify_lazy_log_bytes(30, true), 11_919_360);
        assert_eq!(super::verify_lazy_log_bytes(30, false), 0);
        assert_eq!(
            super::verify_lazy_log_bytes(30, true),
            30 * 2 * (GDN_LAZY_LOG_ROW * GDN_LAZY_LOG_ROWS) as u64 * 4
        );
        // Positive control: a layer count off by one changes the value.
        assert_ne!(super::verify_lazy_log_bytes(29, true), 11_919_360);
    }

    /// Repeated-block prompt: the in-context copy makes the continuation decisive.
    fn prompt(n: usize) -> Vec<u32> {
        (0..n as u32).map(|i| 1000 + ((i % 16) * 131) % 5000).collect()
    }

    fn fresh(weights: &ModelWeights, gpu: &GpuDevice) -> (Session, GpuSessionCache) {
        let session = Session::new(
            &weights.layer_types, weights.n_kv_heads, weights.head_dim, 256, weights.config.gdn_geometry(),
        );
        let gc = GpuSessionCache::from_session_standalone(&session, weights, gpu).expect("gpu cache");
        (session, gc)
    }

    fn argmax_of(v: &[f32]) -> usize {
        v.iter().enumerate().max_by(|a, b| a.1.total_cmp(b.1)).map(|(i, _)| i).unwrap()
    }

    fn log_softmax(x: &[f32]) -> Vec<f64> {
        let mx = x.iter().cloned().fold(f32::NEG_INFINITY, f32::max) as f64;
        let ln_s = x.iter().map(|v| (*v as f64 - mx).exp()).sum::<f64>().ln();
        x.iter().map(|v| *v as f64 - mx - ln_s).collect()
    }

    fn top2(v: &[f32]) -> (usize, usize) {
        let a = argmax_of(v);
        let b = v.iter().enumerate().filter(|(i, _)| *i != a).max_by(|x, y| x.1.total_cmp(y.1)).map(|(i, _)| i).unwrap();
        (a, b)
    }

    fn load(path: &str) -> (GgufFile,) {
        (GgufFile::open(path).expect("open gguf"),)
    }

    fn prefilled(weights: &ModelWeights, gpu: &GpuDevice, ids: &[u32]) -> (Session, GpuSessionCache, Vec<f32>) {
        let (mut session, mut gc) = fresh(weights, gpu);
        gc.ensure_paged_block_capacity_self(ids.len() - 1).expect("paged blocks");
        let r = prefill_qwen4moe(weights, ids, &mut session, gpu, Some(&mut gc), 0).expect("prefill");
        (session, gc, r.logits)
    }

    fn d2h(ptr: *const f32, n: usize) -> Vec<f32> {
        let mut v = vec![0.0f32; n];
        unsafe {
            laiath_kernels::gpu::laiath_gpu_memcpy_d2h_raw(
                v.as_mut_ptr() as *mut u8, ptr as *const u8, (n * std::mem::size_of::<f32>()) as i64,
            );
        }
        v
    }

    /// U1 (R6): verify([x0]) argmax == decode argmax of x0; M=4 verify of the greedy continuation returns the AR
    /// tokens (printed) and the 4 rows, teacher-forced on AR's tokens, stay within the 2b-1 decode-pair KL bound
    /// vs the AR decode rows (mean <= 0.01 `2b1.kl_mean.decode_pair`, max <= 0.1 `2b1.kl_max`, a PROXY row, plan.md 11b-r7; NaN-safe: p = 0 terms add 0, KLs asserted finite); prints MROW_DELTA.
    #[laiath_test_macros::laiath_test(
        wl="ALL", suite="Nightly", tier="T1", status="ignored", needs_gpu="inference",
        model="model-agnostic", feature="qwen4moe-verify", exe="none", api="none",
        judgment="deterministic-assert",
    )]
    #[test]
    #[ignore]
    fn verify_matches_decode_argmax() {
        let path = std::env::var("LAIATH_Q4M_GGUF").expect("LAIATH_Q4M_GGUF must name the first GGUF shard");
        let (gguf,) = load(&path);
        let _g = QWEN4MOE_GPU_TEST_LOCK.lock().unwrap_or_else(|e| e.into_inner());
        let gpu = GpuDevice::init().expect("GPU init");
        let mut weights = ModelWeights::load(&gguf, &gpu).expect("load weights");
        weights.convert_layers_q8_to_soa(&gpu).expect("convert_layers_q8_to_soa");
        let weights = weights;
        let ids = prompt(32);

        // AR reference: x0 from the prefill, then 4 decode steps; keep every step's logits.
        let (mut sd, mut gd, l0) = prefilled(&weights, &gpu, &ids);
        let mut toks = vec![argmax_of(&l0) as u32];
        let mut ar_logits: Vec<Vec<f32>> = Vec::new();
        for i in 0..4 {
            gd.ensure_paged_block_capacity_self(ids.len() + i).expect("paged blocks (decode)");
            let r = decode_step_qwen4moe(&weights, toks[i], &mut sd, &gpu, Some(&mut gd), DecodeOpts::default())
                .expect("decode step");
            toks.push(argmax_of(&r.logits) as u32);
            ar_logits.push(r.logits);
        }
        // toks = [x0, y0, y1, y2, y3]; ar_logits[i] = logits after feeding toks[i].
        println!("U1 AR tokens {toks:?}");

        // M = 1.
        let (mut s1, mut g1, _) = prefilled(&weights, &gpu, &ids);
        g1.ensure_paged_block_capacity_self(ids.len()).expect("paged blocks");
        let v1 = verify_qwen4moe(&weights, &toks[..1], &mut s1, &gpu, &mut g1, true, false).expect("verify m=1");
        assert_eq!(s1.pos, ids.len() + 1);
        println!("U1 M=1 verify argmax={} decode argmax={}", v1.argmax[0], toks[1]);
        assert_eq!(v1.argmax[0], toks[1], "verify([x0]) argmax differs from decode_step_qwen4moe(x0)");

        // M = 4.
        let (mut s4, mut g4, _) = prefilled(&weights, &gpu, &ids);
        g4.ensure_paged_block_capacity_self(ids.len() + 3).expect("paged blocks");
        let v4 = verify_qwen4moe(&weights, &toks[..4], &mut s4, &gpu, &mut g4, true, true).expect("verify m=4");
        assert_eq!(s4.pos, ids.len() + 4);
        let vl = v4.logits.as_ref().expect("logits");
        let vocab = weights.vocab_size;
        let mut max_delta = 0.0f64;
        let mut first_bad: Option<usize> = None;
        let mut kls: Vec<f64> = Vec::new();
        for r in 0..4 {
            let row = &vl[r * vocab..(r + 1) * vocab];
            let ar = &ar_logits[r];
            let (t1, t2) = top2(ar);
            let (lv, la) = (log_softmax(row), log_softmax(ar));
            for id in [t1, t2] {
                max_delta = max_delta.max((lv[id] - la[id]).abs());
            }
            if v4.argmax[r] != toks[r + 1] && first_bad.is_none() {
                first_bad = Some(r);
                let margin = ar[t1] - ar[t2];
                println!("U1 first mismatch row={r} verify={} ar={} ar_top2_margin={margin:.4}", v4.argmax[r], toks[r + 1]);
            }
            // KL(ar || row), the me_metrics.kl(ref, cand) direction.
            // a term with p = 0 adds 0 (0 * log 0 = 0)
            kls.push(la.iter().zip(&lv).map(|(a, b)| if a.exp() == 0.0 { 0.0 } else { a.exp() * (a - b) }).sum());
        }
        assert!(kls.iter().all(|k| k.is_finite()), "U1 M=4 non-finite KL {kls:?}");
        let kl_mean = kls.iter().sum::<f64>() / kls.len() as f64;
        let kl_max = kls.iter().cloned().fold(0.0f64, |m, k| if !(k <= m) { k } else { m });
        println!("U1 M=4 kl_mean={kl_mean:e} kl_max={kl_max:e}");
        assert!(kl_mean <= 0.01, "U1 M=4 KL mean {kl_mean} > 0.01 (2b1.kl_mean.decode_pair)");
        assert!(kl_max <= 0.1, "U1 M=4 KL max {kl_max} > 0.1 (2b1.kl_max, PROXY row)");
        println!("MROW_DELTA max_abs_logprob={max_delta:.6e}");
        println!("U1 M=4 verify argmax={:?} ar={:?}", v4.argmax, &toks[1..5]);
        assert_eq!(v4.hc_rows.as_ref().map(|v| v.len()), Some(4 * HC * weights.hidden_size));
        assert!(v4.hc_rows.unwrap().iter().any(|x| *x != 0.0), "hc_rows all zero");
        if first_bad.is_none() {
            assert_eq!(v4.argmax, toks[1..5].to_vec());
        }
    }

    /// U3 (D12 / DA-21): at the default env verify M=1..5 and one 64-row hooked prefill slice are bit-deterministic
    /// across two sessions; a 130-row chunk calls the hook ceil(130/64) = 3 times.
    #[laiath_test_macros::laiath_test(
        wl="ALL", suite="Nightly", tier="T1", status="ignored", needs_gpu="inference",
        model="model-agnostic", feature="qwen4moe-verify", exe="none", api="none",
        judgment="deterministic-assert",
    )]
    #[test]
    #[ignore]
    fn verify_det_default_env() {
        if let Ok(v) = std::env::var("LAIATH_PREFILL_ONEDNN_DETERMINISTIC") {
            panic!("LAIATH_PREFILL_ONEDNN_DETERMINISTIC is set ({v}); this test needs the default env (unset)");
        }
        println!("DET-ENV unset");
        let path = std::env::var("LAIATH_Q4M_GGUF").expect("LAIATH_Q4M_GGUF must name the first GGUF shard");
        let (gguf,) = load(&path);
        let _g = QWEN4MOE_GPU_TEST_LOCK.lock().unwrap_or_else(|e| e.into_inner());
        let gpu = GpuDevice::init().expect("GPU init");
        let mut weights = ModelWeights::load(&gguf, &gpu).expect("load weights");
        weights.convert_layers_q8_to_soa(&gpu).expect("convert_layers_q8_to_soa");
        let weights = weights;
        let ids = prompt(32);
        let cont: Vec<u32> = (0..5u32).map(|i| 2000 + i * 17).collect();
        let max_abs = |a: &[f32], b: &[f32]| -> f32 {
            assert_eq!(a.len(), b.len());
            a.iter().zip(b).map(|(x, y)| (x - y).abs()).fold(0.0f32, |m, d| if d.is_nan() || d > m { d } else { m })
        };

        for m in 1..=5usize {
            let mut outs = Vec::new();
            for _ in 0..2 {
                let (mut s, mut g, _) = prefilled(&weights, &gpu, &ids);
                g.ensure_paged_block_capacity_self(ids.len() + m - 1).expect("paged blocks");
                outs.push(verify_qwen4moe(&weights, &cont[..m], &mut s, &gpu, &mut g, true, true).expect("verify"));
            }
            let d_h = max_abs(outs[0].hc_rows.as_ref().unwrap(), outs[1].hc_rows.as_ref().unwrap());
            let d_l = max_abs(outs[0].logits.as_ref().unwrap(), outs[1].logits.as_ref().unwrap());
            println!("U3 verify M={m} argmax_eq={} hc_rows max_abs_diff={d_h:e} logits max_abs_diff={d_l:e}", outs[0].argmax == outs[1].argmax);
            assert_eq!(outs[0].argmax, outs[1].argmax, "verify M={m} argmax differs between runs");
            assert_eq!(d_h, 0.0, "verify M={m} hc_rows differ");
            assert_eq!(d_l, 0.0, "verify M={m} logits differ");
        }

        // One 64-row hooked slice, twice: hc_rows and the host logits of the chunk's last row.
        let chunk: Vec<u32> = (0..64u32).map(|i| 3000 + (i * 29) % 4000).collect();
        let mut runs: Vec<(Vec<f32>, Vec<f32>)> = Vec::new();
        for _ in 0..2 {
            let (mut s, mut g, _) = prefilled(&weights, &gpu, &ids);
            g.ensure_paged_block_capacity_self(ids.len() + chunk.len() - 1).expect("paged blocks");
            let mut seen: Vec<f32> = Vec::new();
            let mut calls = 0usize;
            let mut hook = |c: &super::super::qwen4moe_prefill::ChunkRows<'_>| -> Result<()> {
                calls += 1;
                assert_eq!(c.m, c.ids.len());
                seen.extend(d2h(c.hc_rows, c.m * HC * weights.hidden_size));
                Ok(())
            };
            let r = prefill_qwen4moe_with(&weights, &chunk, &mut s, &gpu, Some(&mut g), ids.len(), Some(&mut hook))
                .expect("hooked prefill");
            assert_eq!(calls, 1, "64-row chunk must call the hook once");
            assert_eq!(s.pos, ids.len() + chunk.len());
            runs.push((seen, r.logits));
        }
        let (dh, dl) = (max_abs(&runs[0].0, &runs[1].0), max_abs(&runs[0].1, &runs[1].1));
        println!("U3 hook64 hc_rows max_abs_diff={dh:e} logits max_abs_diff={dl:e}");
        assert!(runs[0].0.iter().any(|x| *x != 0.0), "hook hc_rows all zero");
        assert_eq!(dh, 0.0, "hooked 64-row hc_rows differ between runs");
        assert_eq!(dl, 0.0, "hooked 64-row logits differ between runs");

        // 130-row chunk: ceil(130 / 64) = 3 slices, rows in order, pos0 advancing by the slice.
        let big: Vec<u32> = (0..130u32).map(|i| 1500 + (i * 41) % 4000).collect();
        let (mut s, mut g, _) = prefilled(&weights, &gpu, &ids);
        g.ensure_paged_block_capacity_self(ids.len() + big.len() - 1).expect("paged blocks");
        let mut slices: Vec<(usize, usize)> = Vec::new();
        let mut hook = |c: &super::super::qwen4moe_prefill::ChunkRows<'_>| -> Result<()> {
            slices.push((c.pos0, c.m));
            Ok(())
        };
        prefill_qwen4moe_with(&weights, &big, &mut s, &gpu, Some(&mut g), ids.len(), Some(&mut hook)).expect("hooked prefill 130");
        let want = vec![(32, 64), (96, 64), (160, 2)];
        println!("U3 slices={slices:?} (slice cap {Q4M_MTP_PREFILL_SLICE})");
        assert_eq!(slices, want, "130-row chunk slices");
    }

    /// The sampled verify draws from the device rows of [`verify_qwen4moe_snap_rows`]: from the same state they equal
    /// the host rows of `want_logits` bit for bit, and the argmax is the same (m = 1, 4, 8 with row snapshots).
    #[laiath_test_macros::laiath_test(
        wl="ALL", suite="Nightly", tier="T1", status="ignored", needs_gpu="inference",
        model="model-agnostic", feature="qwen4moe-verify", exe="none", api="none",
        judgment="deterministic-assert",
    )]
    #[test]
    #[ignore]
    fn verify_snap_rows_dev_equals_host_logits() {
        let path = std::env::var("LAIATH_Q4M_GGUF").expect("LAIATH_Q4M_GGUF must name the first GGUF shard");
        let (gguf,) = load(&path);
        let _g = QWEN4MOE_GPU_TEST_LOCK.lock().unwrap_or_else(|e| e.into_inner());
        let gpu = GpuDevice::init().expect("GPU init");
        let mut weights = ModelWeights::load(&gguf, &gpu).expect("load weights");
        weights.convert_layers_q8_to_soa(&gpu).expect("convert_layers_q8_to_soa");
        let weights = weights;
        let vocab = weights.vocab_size;
        let ids = prompt(32);
        let cont: Vec<u32> = (0..VERIFY_M_MAX as u32).map(|i| 2000 + i * 17).collect();

        for m in [1usize, 4, 8] {
            // One verify of `cont[..m]` with row snapshots from a fresh prefill of `ids`.
            let run = |want_logits: bool, rows: Option<&DeviceBuffer<f32>>| -> VerifyOut {
                let (mut s, mut g, _) = prefilled(&weights, &gpu, &ids);
                g.ensure_paged_block_capacity_self(ids.len() + m - 1).expect("paged blocks");
                let mut snaps = Qwen4MoeRowSnaps::new();
                snaps.ensure(&gpu, &g, VERIFY_M_MAX - 1).expect("row snapshots");
                verify_qwen4moe_snap_rows(
                    &weights, &cont[..m], &mut s, &gpu, &mut g, want_logits, false, Some(&snaps), rows,
                )
                .expect("verify")
            };
            let host = run(true, None);
            let want = host.logits.as_ref().expect("host logits");
            assert_eq!(want.len(), m * vocab);
            // NaN fill: a row the verify does not write cannot compare equal.
            let dev = gpu.alloc::<f32>(m * vocab).expect("device rows");
            dev.copy_from_host(&vec![f32::NAN; m * vocab]).expect("NaN fill");
            let out = run(false, Some(&dev));
            assert!(out.logits.is_none(), "m={m}: the device-rows call returned host logits");
            let got = d2h(dev.as_ptr(), m * vocab);
            assert!(want.iter().all(|v| v.is_finite()), "m={m}: non-finite host logits");
            let diff = got.iter().zip(want).position(|(a, b)| a.to_bits() != b.to_bits());
            println!("DEVROWS m={m} first_diff={diff:?} argmax={:?} host_argmax={:?}", out.argmax, host.argmax);
            assert_eq!(diff, None, "m={m}: device rows differ from the host rows");
            assert_eq!(out.argmax, host.argmax, "m={m}: argmax differs");
            assert_eq!(out.argmax.len(), m);
        }
    }
}
