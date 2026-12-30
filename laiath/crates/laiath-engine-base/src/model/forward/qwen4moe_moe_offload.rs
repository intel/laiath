// Copyright (C) 2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0

//! qwen4moe MoE expert-offload arm (task 12-10-qwen4-moe-offload-16g, WP3; contracts C-GATE, C-PTR, C-EQ, C-LOG).
//!
//! For an offloaded trunk layer (`Qwen4Offload::is_offloaded`) decode (m = 1) and verify rows (2 <= m <= 5 per call;
//! a wider verify runs one call per range of at most 5 rows, `moe_offload_rows`) run the KD1 pair per band instead of
//! the resident fused kernels:
//!
//! 1. `laiath_qwen4moe_moe_{iq4xs,q4k,q5k}_route`: router + top-8 + shared-expert by-products into the scratch.
//! 2. Blocking D2H of `topk_idx` (m*k), which retires the route kernel on the in-order queue.
//! 3. `begin_batch` + `fetch_layer_unlocked` (locked `get_or_fetch_all` fallback): one record per (row, slot).
//!    DA-1 (`HostSoaPool::claim_layer`): the D2H precedes `begin_batch`; do not reorder.
//! 4. The record base pointers, token-major (entry `t*k + j` = record of expert `idx[t*k + j]`), go to the device
//!    table `Qwen4MoeMoeScratch::rec_tbl`.
//! 5. `laiath_qwen4moe_moe_{..}_experts`: routed gate/up + down over the records + shared expert, no residual.
//!
//! Row r of `out` equals the resident m = 1 fused kernel on row r bit for bit (KD1, C-EQ). No fallback to another
//! route: any mismatch or rc != 0 is an error naming layer, expert or op.

#![cfg(feature = "sycl")]

use std::sync::atomic::{AtomicU64, Ordering};

use anyhow::{bail, Result};
use laiath_kernels::qwen4moe as kd1;

use super::qwen4moe_moe::{check_rc, Qwen4MoeMoeScratch, DTYPE_IQ4_XS, DTYPE_Q4_K, DTYPE_Q5_K};
use crate::model::expert_host_pool::CombinedExpertData;
use crate::model::ssd_io_pool::{fetch_layer_unlocked, fetch_layer_unlocked_resolved, record_locked_layer, SsdIoPool};
use crate::model::{expert_host_pool, expert_ssd_store};
use crate::model::weights::{ModelWeights, MoeWeights};

const DTYPE_Q6_K: u32 = 14;
const DTYPE_Q8_0: u32 = 8;

/// The three KD1 record bands (by routed gate dtype).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) enum Band {
    Iq4xs,
    Q4k,
    Q5k,
}

impl Band {
    pub(super) fn of(gate_dtype: u32) -> Option<Band> {
        match gate_dtype {
            DTYPE_IQ4_XS => Some(Band::Iq4xs),
            DTYPE_Q4_K => Some(Band::Q4k),
            DTYPE_Q5_K => Some(Band::Q5k),
            _ => None,
        }
    }

    fn name(self) -> &'static str {
        match self {
            Band::Iq4xs => "iq4xs",
            Band::Q4k => "q4k",
            Band::Q5k => "q5k",
        }
    }

    /// (gate, up, down) dtypes the band's records hold.
    pub(super) fn dtypes(self) -> (u32, u32, u32) {
        match self {
            Band::Iq4xs => (DTYPE_IQ4_XS, DTYPE_IQ4_XS, DTYPE_Q5_K),
            Band::Q4k => (DTYPE_Q4_K, DTYPE_Q4_K, DTYPE_Q5_K),
            Band::Q5k => (DTYPE_Q5_K, DTYPE_Q5_K, DTYPE_Q6_K),
        }
    }

    /// (gate, up, down) record plane lengths in bytes (KD1 C-PTR layout).
    pub(super) fn rec_lens(self) -> (usize, usize, usize) {
        match self {
            Band::Iq4xs => kd1::MOE_OFFLOAD_REC_IQ4XS,
            Band::Q4k => kd1::MOE_OFFLOAD_REC_Q4K,
            Band::Q5k => kd1::MOE_OFFLOAD_REC_Q5K,
        }
    }

    fn shape(self) -> (usize, usize, usize, usize) {
        match self {
            Band::Iq4xs => kd1::MOE_IQ4XS_DECODE_SHAPE,
            Band::Q4k => kd1::MOE_Q4K_DECODE_SHAPE,
            Band::Q5k => kd1::MOE_Q5K_DECODE_SHAPE,
        }
    }
}

/// C-LOG: one `[q4m_offload] layer=<L> route=<r> phase=<p>` line per (layer, route, phase), `phase` decode, verify or
/// prefill (the on-demand arm of a short prefill chunk; it has its own slot so it does not hide the decode line).
fn note_route(il: usize, band: Band, phase: &str) {
    static SEEN: [AtomicU64; 9] = [
        AtomicU64::new(0), AtomicU64::new(0), AtomicU64::new(0),
        AtomicU64::new(0), AtomicU64::new(0), AtomicU64::new(0),
        AtomicU64::new(0), AtomicU64::new(0), AtomicU64::new(0),
    ];
    let phase_slot = match phase {
        "verify" => 1,
        "prefill" => 2,
        _ => 0,
    };
    let slot = &SEEN[band as usize * 3 + phase_slot];
    if il < 64 {
        let bit = 1u64 << il;
        if slot.fetch_or(bit, Ordering::Relaxed) & bit != 0 {
            return;
        }
    }
    eprintln!("[q4m_offload] layer={il} route={} phase={phase}", band.name());
}

/// C-H-DUMP bubble totals (cumulative since boot, single-session meaning): offloaded layer calls, rows (sum of m),
/// time inside the top-k `copy_to_host`, time from its return to the experts-kernel enqueue.
static BUBBLE_CALLS: AtomicU64 = AtomicU64::new(0);
static BUBBLE_ROWS: AtomicU64 = AtomicU64::new(0);
static BUBBLE_D2H_US: AtomicU64 = AtomicU64::new(0);
static BUBBLE_HOST_US: AtomicU64 = AtomicU64::new(0);

fn note_bubble(m: usize, d2h_us: u64, host_us: u64) {
    BUBBLE_CALLS.fetch_add(1, Ordering::Relaxed);
    BUBBLE_ROWS.fetch_add(m as u64, Ordering::Relaxed);
    BUBBLE_D2H_US.fetch_add(d2h_us, Ordering::Relaxed);
    BUBBLE_HOST_US.fetch_add(host_us, Ordering::Relaxed);
}

/// The `[q4m_offload] bubble ...` line (C-H-DUMP); never resets the totals.
fn bubble_line() -> String {
    format!(
        "[q4m_offload] bubble calls={} rows={} d2h_wait_us={} host_us={}",
        BUBBLE_CALLS.load(Ordering::Relaxed),
        BUBBLE_ROWS.load(Ordering::Relaxed),
        BUBBLE_D2H_US.load(Ordering::Relaxed),
        BUBBLE_HOST_US.load(Ordering::Relaxed),
    )
}

/// Request-end print of the bubble totals (called from `log_stream_tier_stats`); silent when no offloaded call ran.
pub(crate) fn print_bubble() {
    if BUBBLE_CALLS.load(Ordering::Relaxed) > 0 {
        let line = bubble_line();
        eprintln!("{line}");
        crate::model::expert_ssd_store::publish_stream_line("bubble", &line);
    }
}

/// C-PTR: the record base pointers in (row, slot) order, one per `experts` entry (`experts` is the flattened top-k,
/// `recs[i]` the pool record fetched for `experts[i]`). Every record must carry the band's dtypes (`expected`, the
/// layer's `gate/up/down_exp_dtype`), the band's plane lengths and a 64 B aligned base; else an error naming layer,
/// expert and both dtypes.
pub(super) fn record_table(
    il: usize, band: Band, expected: (u32, u32, u32), experts: &[usize], recs: &[CombinedExpertData],
) -> Result<Vec<u64>> {
    if experts.len() != recs.len() {
        bail!("qwen4moe offload layer={il}: {} records for {} experts", recs.len(), experts.len());
    }
    let lens = band.rec_lens();
    let mut tbl = Vec::with_capacity(recs.len());
    for (&e, r) in experts.iter().zip(recs) {
        let got = (r.gate_dtype, r.up_dtype, r.down_dtype);
        if got != expected {
            bail!("qwen4moe offload layer={il} expert={e}: record dtypes gate/up/down {}/{}/{} != layer dtypes {}/{}/{}",
                  got.0, got.1, got.2, expected.0, expected.1, expected.2);
        }
        if (r.gate_len, r.up_len, r.down_len) != lens {
            bail!("qwen4moe offload layer={il} expert={e}: record lens gate/up/down {}/{}/{} != {}/{}/{} of the {} band",
                  r.gate_len, r.up_len, r.down_len, lens.0, lens.1, lens.2, band.name());
        }
        if r.data.is_null() || (r.data as usize) % kd1::MOE_OFFLOAD_REC_ALIGN != 0 {
            bail!("qwen4moe offload layer={il} expert={e}: record base {:p} not {} B aligned", r.data, kd1::MOE_OFFLOAD_REC_ALIGN);
        }
        tbl.push(r.data as u64);
    }
    Ok(tbl)
}

/// Fetch the records of `flat` (token-major top-k) for layer `il` through the host pool (reuse of
/// `moe_forward_streaming_qwen`'s fetch: unlocked claim/read/publish, locked `get_or_fetch_all` fallback; no SMOE).
fn fetch_records(weights: &ModelWeights, il: usize, flat: &[usize]) -> Result<Vec<CombinedExpertData>> {
    // DA-1: the caller's blocking D2H of the top-k precedes this `begin_batch`.
    weights.with_decode_ssd_pool(|pool| {
        pool.begin_batch();
        Ok(())
    })?;
    let unlocked_io = match SsdIoPool::global() {
        Some(io) if weights.with_decode_ssd_pool(|p| Ok(p.unlocked_eligible()))? => Some(io),
        _ => None,
    };
    if let Some(io) = unlocked_io {
        return fetch_layer_unlocked(|f| weights.with_decode_ssd_pool(|p| f(p)), io, il, flat, None);
    }
    record_locked_layer();
    let mut out = Vec::with_capacity(flat.len());
    weights.with_decode_ssd_pool(|pool| {
        for &e in flat {
            out.push(pool.get_or_fetch_all(il, e)?.clone());
        }
        Ok(())
    })?;
    Ok(out)
}

/// C-CAND: the 16-entry candidate list of one row for the SMOE rule. Slots 0..k are the kernel's top-k ids in kernel
/// order (raw logits alongside); the rest are the highest logits outside them, stable descending (lower index first on
/// ties, as `route_top_k`); a NaN logit sorts last. Returns (ids, raw logits), both of length 16.
fn smoe_top16(logits: &[f32], kernel_ids: &[usize]) -> (Vec<usize>, Vec<f32>) {
    let mut ids: Vec<usize> = kernel_ids.to_vec();
    let mut raw: Vec<f32> = kernel_ids.iter().map(|&e| logits[e]).collect();
    let key = |v: f32| if v.is_nan() { f32::NEG_INFINITY } else { v };
    let mut rest: Vec<usize> = (0..logits.len()).filter(|e| !kernel_ids.contains(e)).collect();
    rest.sort_by(|&a, &b| key(logits[b]).partial_cmp(&key(logits[a])).expect("keys are not NaN"));
    for &e in rest.iter().take(16usize.saturating_sub(ids.len())) {
        ids.push(e);
        raw.push(logits[e]);
    }
    (ids, raw)
}

/// C-ID: `None` when the resolved ids equal the wanted ones, else the resolved ids as the kernel's i32 `topk_idx`.
fn resolved_rewrite(flat: &[usize], resolved: &[usize]) -> Option<Vec<i32>> {
    if flat == resolved {
        None
    } else {
        Some(resolved.iter().map(|&e| e as i32).collect())
    }
}

/// SMOE variant of `fetch_records`: the top-16 context goes to the pool before `begin_batch`; returns the records and
/// the effective (post-substitution) expert id per entry. `row_k` entries per token row.
fn fetch_records_smoe(
    weights: &ModelWeights, il: usize, flat: &[usize], top16_idx: &[usize], top16_raw: &[f32], m: usize, k: usize,
    alpha: f32,
) -> Result<(Vec<CombinedExpertData>, Vec<usize>)> {
    // DA-1: the caller's blocking D2H of the top-k precedes this `begin_batch`.
    weights.with_decode_ssd_pool(|pool| {
        pool.set_topk_context(flat, &[], top16_idx, top16_raw, m);
        pool.begin_batch();
        Ok(())
    })?;
    let unlocked_io = match SsdIoPool::global() {
        Some(io) if weights.with_decode_ssd_pool(|p| Ok(p.unlocked_eligible()))? => Some(io),
        _ => None,
    };
    if let Some(io) = unlocked_io {
        return fetch_layer_unlocked_resolved(
            |f| weights.with_decode_ssd_pool(|p| f(p)), io, il, flat, Some(alpha), Some(k),
        );
    }
    record_locked_layer();
    let mut out = Vec::with_capacity(flat.len());
    let mut resolved = Vec::with_capacity(flat.len());
    weights.with_decode_ssd_pool(|pool| {
        for (i, &e) in flat.iter().enumerate() {
            let eff = pool.try_smoe_substitute_row(il, e, Some(i / k), alpha).unwrap_or(e);
            resolved.push(eff);
            out.push(pool.get_or_fetch_all(il, eff)?.clone());
        }
        Ok(())
    })?;
    Ok((out, resolved))
}

/// `record_table` for a split fetch (C-NULL): a `None` record (flat entry served by the CPU) becomes a 0 entry, every
/// `Some` record keeps today's dtype / length / alignment checks.
pub(super) fn record_table_split(
    il: usize, band: Band, expected: (u32, u32, u32), experts: &[usize], recs: &[Option<CombinedExpertData>],
) -> Result<Vec<u64>> {
    if experts.len() != recs.len() {
        bail!("qwen4moe offload layer={il}: {} records for {} experts", recs.len(), experts.len());
    }
    let (mut es, mut rs) = (Vec::with_capacity(recs.len()), Vec::with_capacity(recs.len()));
    for (&e, r) in experts.iter().zip(recs) {
        if let Some(r) = r {
            es.push(e);
            rs.push(r.clone());
        }
    }
    let mut some = record_table(il, band, expected, &es, &rs)?.into_iter();
    Ok(recs.iter().map(|r| if r.is_some() { some.next().expect("one entry per Some record") } else { 0 }).collect())
}

/// Options of the split arm (C-WIN / C-DIAG): `split` runs the CPU split for the Q4_K band (the GPU-only reference is
/// `split: false`), `combine` adds the CPU result into `out` (false = the DIAG nocombine negative control).
#[derive(Clone, Copy, Debug)]
pub(super) struct SplitOpts {
    pub split: bool,
    pub combine: bool,
}

/// What a call did: flat entry indices (and expert ids) served by the CPU window, zero entries of the uploaded table.
#[derive(Debug, Default)]
#[cfg_attr(not(test), allow(dead_code))]
pub(super) struct SplitInfo {
    pub cpu: Vec<usize>,
    pub cpu_experts: Vec<usize>,
    pub null_entries: usize,
}

/// Unpins the CPU ring on every exit of the split arm (after the join, or on an error).
struct PinGuard<'a>(&'a ModelWeights);

impl Drop for PinGuard<'_> {
    fn drop(&mut self) {
        let _ = self.0.with_decode_ssd_pool(|p| {
            p.release_cpu_pins();
            Ok(())
        });
    }
}

/// CPU slot records of the split: `cpu[n] = (flat index, host-slot base)`; token / slot come from the flat index.
fn host_slot_records(
    band: Band, expected: (u32, u32, u32), flat: &[usize], wgt: &[f32], k: usize, cpu: &[(usize, *const u8)],
) -> Result<Vec<laiath_kernels::cpu_expert::CpuExpSlot>> {
    let mut entries: Vec<(u32, u64)> = flat.iter().map(|&e| (e as u32, 0u64)).collect();
    for &(i, p) in cpu {
        entries[i].1 = p as u64;
    }
    let (gl, ul, dl) = band.rec_lens();
    let all = crate::model::cpu_expert::host_slots(&entries, wgt, k, gl, ul, dl, expected.2)?;
    Ok(cpu.iter().map(|&(i, _)| all[i]).collect())
}

/// Test seam: runs after `join_wait`, before the CPU pins are released (layer, flat top-k, CPU entries).
#[cfg(test)]
type JoinHook = Box<dyn Fn(usize, &[usize], &[(usize, *const u8)]) + Send>;
#[cfg(test)]
static JOIN_HOOK: std::sync::Mutex<Option<JoinHook>> = std::sync::Mutex::new(None);

/// MoE of offloaded layer `il` over `m` rows (1..=5; more rows: [`moe_offload_rows`]) at `x` into `out` (routed +
/// gated shared expert, no residual).
/// `phase` is `decode`, `verify` or `prefill` (the on-demand arm of a short prefill chunk; the caller feeds the CPU stream
/// boundary once per layer through [`prefill_cpu_boundary`]). With a stream CPU runtime the host-tier experts of an active layer
/// are computed on the CPU (every m in 1..=MOE_OFFLOAD_M_MAX: AR decode and MTP verify), else today's statements run unchanged.
#[allow(clippy::too_many_arguments)]
pub(super) fn moe_offload(
    moe: &MoeWeights, weights: &ModelWeights, il: usize, x: *const f32, out: *mut f32, m: usize,
    s: &mut Qwen4MoeMoeScratch, phase: &str,
) -> Result<()> {
    offload_core(moe, weights, il, x, out, m, s, phase, None).map(|_| ())
}

/// [`moe_offload`] over any `m >= 1` rows: one call per range of at most `MOE_OFFLOAD_M_MAX` rows (the KD1 pair takes
/// 1..=5). Rows are independent of the call width (C-EQ; test `offload_verify_wide_rows_match_single_rows`), so the
/// split changes no output bit. The ranges
/// share the scratch of `s` one after another: each call's blocking top-k D2H retires the previous range's experts
/// kernel on the in-order queue before its record table and pool fetch replace the previous ones.
#[allow(clippy::too_many_arguments)]
pub(super) fn moe_offload_rows(
    moe: &MoeWeights, weights: &ModelWeights, il: usize, x: *const f32, out: *mut f32, m: usize,
    s: &mut Qwen4MoeMoeScratch, phase: &str,
) -> Result<()> {
    if m == 0 {
        bail!("qwen4moe offload layer={il}: m=0");
    }
    let hidden = weights.hidden_size;
    for (r0, len) in kd1::q4m_rows_ranges(m, Some(kd1::MOE_OFFLOAD_M_MAX)) {
        // SAFETY: r0 + len <= m, and `x` / `out` hold m rows of `hidden` f32 (the caller's contract).
        let (xt, ot) = unsafe { (x.add(r0 * hidden), out.add(r0 * hidden)) };
        moe_offload(moe, weights, il, xt, ot, len, s, phase)?;
    }
    Ok(())
}

/// The CPU stream boundary of layer `il` for one on-demand prefill chunk: called once before the chunk's `moe_offload`
/// ranges, so the chunk counts as one forward per layer, like a decode or verify call. No-op without a stream runtime.
pub(super) fn prefill_cpu_boundary(weights: &ModelWeights, il: usize) -> Result<()> {
    use crate::model::cpu_expert::{self, CpuMode};
    if cpu_expert::rt().is_some_and(|r| r.mode() == CpuMode::Stream) {
        weights.with_decode_ssd_pool(|p| {
            p.cpu_stream_boundary(il);
            Ok(())
        })?;
    }
    Ok(())
}

/// `moe_offload` with the split decided by the caller (tests: a0 `combine: false`, a1 `combine: true`, the GPU-only
/// reference `split: false` on the same input). `split: true` needs a stream runtime and the legacy SMOE flag off; a
/// band other than Q4_K runs today's path.
#[allow(clippy::too_many_arguments)]
#[cfg_attr(not(test), allow(dead_code))]
pub(super) fn moe_offload_split(
    moe: &MoeWeights, weights: &ModelWeights, il: usize, x: *const f32, out: *mut f32, m: usize,
    s: &mut Qwen4MoeMoeScratch, phase: &str, opts: SplitOpts,
) -> Result<SplitInfo> {
    offload_core(moe, weights, il, x, out, m, s, phase, Some(opts))
}

#[allow(clippy::too_many_arguments)]
fn offload_core(
    moe: &MoeWeights, weights: &ModelWeights, il: usize, x: *const f32, out: *mut f32, m: usize,
    s: &mut Qwen4MoeMoeScratch, phase: &str, opts: Option<SplitOpts>,
) -> Result<SplitInfo> {
    use crate::model::cpu_expert::{self, CpuDiag, CpuMode};
    let (hidden, ffn, n_experts, k) = (weights.hidden_size, weights.intermediate_size, weights.n_experts, weights.n_experts_used);
    let dtype = moe.gate_exp_dtype;
    let Some(band) = Band::of(dtype) else {
        bail!("qwen4moe offload layer={il} dtype={dtype} op=route: gate/up dtype has no offload route");
    };
    if m == 0 || m > kd1::MOE_OFFLOAD_M_MAX {
        bail!("qwen4moe offload layer={il}: m={m} outside 1..={}", kd1::MOE_OFFLOAD_M_MAX);
    }
    if !s.matches(n_experts, k, ffn, hidden) {
        bail!("qwen4moe moe layer={il}: MoE scratch dims do not match the model");
    }
    let name = band.name();
    if (hidden, ffn, n_experts, k) != band.shape() {
        bail!("qwen4moe offload layer={il} dtype={dtype} op={name}: shape (hidden {hidden}, ffn {ffn}, experts {n_experts}, k {k}) unsupported");
    }
    let expected = (moe.gate_exp_dtype, moe.up_exp_dtype, moe.down_exp_dtype);
    if expected != band.dtypes() {
        bail!("qwen4moe offload layer={il} dtype={dtype} op=route: gate/up/down dtypes {}/{}/{} not {}/{}/{}",
              expected.0, expected.1, expected.2, band.dtypes().0, band.dtypes().1, band.dtypes().2);
    }
    // The records hold the legacy (verbatim) Q5_K qh layout only: refuse LAIATH_Q5K_SHUFFLE as the resident arms do.
    static Q5K_SHUFFLE: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    if *Q5K_SHUFFLE.get_or_init(|| {
        std::env::var("LAIATH_Q5K_SHUFFLE").ok().and_then(|v| v.chars().next()).is_some_and(|c| "1yYtT".contains(c))
    }) {
        bail!("qwen4moe offload layer={il} dtype={dtype} op={name}: LAIATH_Q5K_SHUFFLE set, the records hold the legacy Q5_K qh layout only");
    }
    let (Some((gs, gv)), Some((us, uv)), Some((ds, dv))) = (&moe.gate_shexp_soa, &moe.up_shexp_soa, &moe.down_shexp_soa) else {
        bail!("qwen4moe offload layer={il} dtype={dtype} op={name}: shared expert has no Q8_0 SOA view");
    };
    if moe.shexp_dtype != DTYPE_Q8_0 || moe.up_shexp_dtype != DTYPE_Q8_0 || moe.down_shexp_dtype != DTYPE_Q8_0 {
        bail!("qwen4moe offload layer={il} dtype={dtype} op={name}: shared expert dtypes {} / {} / {} not Q8_0",
              moe.shexp_dtype, moe.up_shexp_dtype, moe.down_shexp_dtype);
    }
    let bf16_router = if band == Band::Iq4xs {
        None
    } else {
        match moe.gate_inp_bf16.as_ref() {
            Some(r) => Some(r),
            None => bail!("qwen4moe offload layer={il} dtype={dtype} op={name}: no bf16 router (gate_inp_bf16 is None)"),
        }
    };
    note_route(il, band, phase);

    let (gsc, gva) = (gs.as_ptr() as *const u16, gv.as_ptr() as *const i8);
    let (usc, uva) = (us.as_ptr() as *const u16, uv.as_ptr() as *const i8);
    let (dsc, dva) = (ds.as_ptr() as *const u16, dv.as_ptr() as *const i8);
    let gate_inp_shexp = moe.gate_inp_shexp.as_ptr() as *const f32;
    let (h, f, ne, kk, mm) = (hidden as i32, ffn as i32, n_experts as i32, k as i32, m as i32);
    let route_op = match band {
        Band::Iq4xs => "moe_iq4xs_route",
        Band::Q4k => "moe_q4k_route",
        Band::Q5k => "moe_q5k_route",
    };
    let experts_op = match band {
        Band::Iq4xs => "moe_iq4xs_experts",
        Band::Q4k => "moe_q4k_experts",
        Band::Q5k => "moe_q5k_experts",
    };

    // 1. route
    let timing = step_timing_enabled();
    let t_route = timing.then(std::time::Instant::now);
    let rc = unsafe {
        match band {
            Band::Iq4xs => kd1::laiath_qwen4moe_moe_iq4xs_route(
                x, moe.gate_inp.as_ptr() as *const f32, gsc, gva, usc, uva, gate_inp_shexp,
                s.logits.as_mut_ptr(), s.topk_idx.as_mut_ptr(), s.topk_wgt.as_mut_ptr(), s.sh_act.as_mut_ptr(),
                s.sh_scalar.as_mut_ptr(), h, f, ne, kk, mm),
            Band::Q4k => kd1::laiath_qwen4moe_moe_q4k_route(
                x, bf16_router.expect("checked above").as_ptr(), gsc, gva, usc, uva, gate_inp_shexp,
                s.logits.as_mut_ptr(), s.topk_idx.as_mut_ptr(), s.topk_wgt.as_mut_ptr(), s.sh_act.as_mut_ptr(),
                s.sh_scalar.as_mut_ptr(), s.sh_down.as_mut_ptr(), h, f, ne, kk, mm),
            Band::Q5k => kd1::laiath_qwen4moe_moe_q5k_route(
                x, bf16_router.expect("checked above").as_ptr(), gsc, gva, usc, uva, dsc, dva, gate_inp_shexp,
                s.logits.as_mut_ptr(), s.topk_idx.as_mut_ptr(), s.topk_wgt.as_mut_ptr(), s.sh_act.as_mut_ptr(),
                s.sh_scalar.as_mut_ptr(), s.sh_down.as_mut_ptr(), s.sh_gate.as_mut_ptr(), s.q5k_ctr.as_mut_ptr(),
                h, f, ne, kk, mm),
        }
    };
    check_rc(il, dtype, route_op, rc)?;

    // 2. blocking D2H of the top-k (retires the route kernel; precedes begin_batch, DA-1)
    let mut idx = vec![0i32; m * k];
    let d2h_t0 = std::time::Instant::now();
    s.topk_idx.copy_to_host(&mut idx)?;
    let host_t0 = std::time::Instant::now();
    let d2h_us = host_t0.duration_since(d2h_t0).as_micros() as u64;
    step_add(&STEP_ROUTE_WAIT_US, t_route);
    let mut flat = Vec::with_capacity(m * k);
    for &e in &idx {
        if e < 0 || e as usize >= n_experts {
            bail!("qwen4moe offload layer={il} dtype={dtype} op={route_op}: router returned expert {e} outside 0..{n_experts}");
        }
        flat.push(e as usize);
    }

    // Stream CPU runtime (qwen4moe tiered boot with LAIATH_MOE_CPU_EXPERTS): policy boundary, then the split decision.
    let stream_rt = cpu_expert::rt().filter(|r| r.mode() == CpuMode::Stream);
    let legacy = expert_ssd_store::legacy_smoe_enabled();
    let (do_split, combine) = match opts {
        Some(o) => {
            if o.split && stream_rt.is_none() {
                bail!("qwen4moe offload layer={il}: split requested without a stream CPU runtime");
            }
            if o.split && legacy {
                bail!("qwen4moe offload layer={il}: split requested with the legacy SMOE flag on");
            }
            (o.split && band == Band::Q4k, o.combine)
        }
        None => match stream_rt {
            Some(r) => {
                // A prefill chunk spans several calls per layer: `prefill_cpu_boundary` feeds it once.
                if phase != "prefill" {
                    weights.with_decode_ssd_pool(|p| {
                        p.cpu_stream_boundary(il);
                        Ok(())
                    })?;
                }
                (band == Band::Q4k && !legacy && r.cpu.layer_active(il), r.cpu.diag() != CpuDiag::NoCombine)
            }
            None => (false, true),
        },
    };
    // Declared first so it drops last: an unjoined window (error exit) is waited before the pins are released.
    let mut _pin_guard: Option<PinGuard> = None;
    let mut info = SplitInfo::default();
    let mut win: Option<cpu_expert::ActiveWindow> = None;
    let mut cpu_hold: Vec<(usize, *const u8)> = Vec::new();

    // 3. pool fetch, 4. record table
    let tbl = if do_split {
        let rt = stream_rt.expect("split implies a stream runtime");
        // Same lock pattern as `fetch_records`; the D2H of the top-k above precedes it (DA-1).
        weights.with_decode_ssd_pool(|pool| {
            pool.begin_batch();
            Ok(())
        })?;
        let mut wgt = vec![0f32; m * k];
        s.topk_wgt.copy_to_host(&mut wgt)?;
        let t = timing.then(std::time::Instant::now);
        let split = weights.with_decode_ssd_pool(|p| p.fetch_split_for_cpu(il, &flat))?;
        step_add(&STEP_FETCH_US, t);
        _pin_guard = Some(PinGuard(weights));
        let tbl = record_table_split(il, band, expected, &flat, &split.recs)?;
        let slots = host_slot_records(band, expected, &flat, &wgt, k, &split.cpu)?;
        let args = cpu_expert::HostBeginArgs { slots, x_dev: x, seq_len: m, down_dtype: expected.2 };
        match rt.begin_window_host(&args)? {
            Some(w) => {
                win = Some(w);
                cpu_hold = split.cpu.clone();
                tbl
            }
            None => {
                // PCIe path for this call: unpin, fetch the CPU entries through the tiered fetch, full table.
                weights.with_decode_ssd_pool(|p| {
                    p.release_cpu_pins();
                    Ok(())
                })?;
                let mut recs: Vec<CombinedExpertData> = Vec::with_capacity(flat.len());
                for (i, r) in split.recs.iter().enumerate() {
                    recs.push(match r {
                        Some(r) => r.clone(),
                        None => weights.with_decode_ssd_pool(|p| Ok(p.get_or_fetch_all(il, flat[i])?.clone()))?,
                    });
                }
                record_table(il, band, expected, &flat, &recs)?
            }
        }
    } else {
        // C-FLAG: substitution only when the legacy flag is on; off keeps the merged statements unchanged (DA-1).
        let smoe = legacy.then_some(expert_host_pool::TABLE_SMOE_MAX_ALPHA);
        let (recs, resolved) = match smoe {
            None => {
                let t = timing.then(std::time::Instant::now);
                let r = (fetch_records(weights, il, &flat)?, flat.clone());
                step_add(&STEP_FETCH_US, t);
                r
            }
            Some(alpha) => {
                let t = timing.then(std::time::Instant::now);
                let mut logits = vec![0f32; m * n_experts];
                s.logits.copy_to_host(&mut logits)?;
                step_add(&STEP_D2H_LOGITS_US, t);
                let t = timing.then(std::time::Instant::now);
                let (mut t16_idx, mut t16_raw) = (Vec::with_capacity(m * 16), Vec::with_capacity(m * 16));
                for t in 0..m {
                    let (i16, r16) = smoe_top16(&logits[t * n_experts..(t + 1) * n_experts], &flat[t * k..(t + 1) * k]);
                    t16_idx.extend(i16);
                    t16_raw.extend(r16);
                }
                step_add(&STEP_TOP16_US, t);
                let t = timing.then(std::time::Instant::now);
                let r = fetch_records_smoe(weights, il, &flat, &t16_idx, &t16_raw, m, k, alpha)?;
                step_add(&STEP_FETCH_US, t);
                r
            }
        };
        // C-ID: the kernels read `topk_idx`; write the resolved ids back only when a slot changed. `topk_wgt` is kept.
        let t = timing.then(std::time::Instant::now);
        if let Some(v) = resolved_rewrite(&flat, &resolved) {
            s.topk_idx.copy_from_host(&v)?;
        }
        step_add(&STEP_UPLOAD_US, t);
        record_table(il, band, expected, &resolved, &recs)?
    };
    info.null_entries = tbl.iter().filter(|&&v| v == 0).count();
    let t = timing.then(std::time::Instant::now);
    s.rec_tbl.copy_from_host(&tbl)?;
    step_add(&STEP_UPLOAD_US, t);
    let rec = s.rec_tbl.as_ptr() as *const *const u8;

    // 5. experts
    note_bubble(m, d2h_us, host_t0.elapsed().as_micros() as u64);
    let (idxp, wgtp) = (s.topk_idx.as_ptr(), s.topk_wgt.as_ptr());
    let t_enq = timing.then(std::time::Instant::now);
    let rc = unsafe {
        match band {
            Band::Iq4xs => kd1::laiath_qwen4moe_moe_iq4xs_experts(
                x, rec, dsc, dva, out, idxp, wgtp, s.act.as_mut_ptr(), s.sh_act.as_ptr(), s.sh_scalar.as_ptr(),
                h, f, ne, kk, mm),
            Band::Q4k => kd1::laiath_qwen4moe_moe_q4k_experts(
                rec, dsc, dva, out, idxp, wgtp, s.act.as_mut_ptr(), s.sh_act.as_ptr(), s.sh_scalar.as_ptr(),
                s.sh_down.as_ptr(), h, f, ne, kk, mm),
            Band::Q5k => kd1::laiath_qwen4moe_moe_q5k_experts(
                rec, dsc, dva, out, idxp, wgtp, s.act.as_mut_ptr(), s.sh_act.as_ptr(), s.sh_scalar.as_ptr(),
                s.sh_down.as_ptr(), s.sh_gate.as_ptr(), h, f, ne, kk, mm),
        }
    };
    step_add(&STEP_ENQUEUE_US, t_enq);
    if timing {
        step_call_done();
    }
    check_rc(il, dtype, experts_op, rc)?;

    // 6. CPU window: join (bounded; a timeout latches the path off and returns the error), combine, account.
    if let Some(w) = win.take() {
        let rt = stream_rt.expect("a window implies a stream runtime");
        let j = rt.join_wait(w)?;
        #[cfg(test)]
        if let Some(h) = JOIN_HOOK.lock().unwrap_or_else(|e| e.into_inner()).as_ref() {
            h(il, &flat, &cpu_hold);
        }
        if combine {
            rt.combine_f32(&j, out)?;
        }
        rt.finish(&j, false, combine);
        info.cpu = cpu_hold.iter().map(|c| c.0).collect();
        info.cpu_experts = info.cpu.iter().map(|&i| flat[i]).collect();
    }
    Ok(info)
}

/// `LAIATH_Q4M_STEP_TIMING=1` (read once): per-call timing split of `moe_offload`, printed every 2560 calls.
fn step_timing_enabled() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| {
        laiath_diag::diag_env!("LAIATH_Q4M_STEP_TIMING").ok().and_then(|v| v.chars().next()).is_some_and(|c| "1yYtT".contains(c))
    })
}

static STEP_CALLS: AtomicU64 = AtomicU64::new(0);
static STEP_ROUTE_WAIT_US: AtomicU64 = AtomicU64::new(0);
static STEP_D2H_LOGITS_US: AtomicU64 = AtomicU64::new(0);
static STEP_TOP16_US: AtomicU64 = AtomicU64::new(0);
static STEP_FETCH_US: AtomicU64 = AtomicU64::new(0);
static STEP_UPLOAD_US: AtomicU64 = AtomicU64::new(0);
static STEP_ENQUEUE_US: AtomicU64 = AtomicU64::new(0);

/// Add the time since `t` (None = timing off) to `acc`.
fn step_add(acc: &AtomicU64, t: Option<std::time::Instant>) {
    if let Some(t) = t {
        acc.fetch_add(t.elapsed().as_micros() as u64, Ordering::Relaxed);
    }
}

/// Count one timed call; every 2560 calls print the cumulative sums.
fn step_call_done() {
    let n = STEP_CALLS.fetch_add(1, Ordering::Relaxed) + 1;
    if n % 2560 == 0 {
        let g = |a: &AtomicU64| a.load(Ordering::Relaxed);
        eprintln!(
            "[q4m_step] calls={n} route_wait_us={} d2h_logits_us={} top16_us={} fetch_us={} upload_us={} enqueue_us={}",
            g(&STEP_ROUTE_WAIT_US), g(&STEP_D2H_LOGITS_US), g(&STEP_TOP16_US), g(&STEP_FETCH_US),
            g(&STEP_UPLOAD_US), g(&STEP_ENQUEUE_US),
        );
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::model::bf16_act;
    use crate::model::expert_ssd_store::{convert_if_needed, install_offload_decision, moe_ssd_store_dir};
    use crate::model::forward::qwen4moe_moe::{
        moe_decode_layer, moe_iq4xs_decode_fused, moe_iq4xs_decode_rows_fused, moe_q4k_decode_fused,
        moe_q4k_decode_rows_fused, moe_q5k_decode_fused, moe_q5k_decode_rows_fused, moe_verify_rows,
    };
    use crate::model::gguf::GgufFile;
    use crate::model::moe_offload_policy::OffloadDecision;
    use crate::model::scratch::ScratchBuffers;
    use crate::model::weights::WeightCache;
    use laiath_kernels::gpu::{DeviceBuffer, GpuDevice};

    fn rec(data: usize, dt: (u32, u32, u32), lens: (usize, usize, usize)) -> CombinedExpertData {
        CombinedExpertData {
            gate_dtype: dt.0, up_dtype: dt.1, down_dtype: dt.2, data: data as *const u8,
            gate_len: lens.0, up_len: lens.1, down_len: lens.2,
        }
    }

    /// R5 / R6 / U1 (host only): the pointer table follows the flattened top-k in (row, slot) order, also for experts
    /// repeated across rows; a record of another dtype, length or alignment is an error naming layer and expert.
    #[laiath_test_macros::laiath_test(
        wl="ALL", suite="Pre-Checkin,CI", tier="T1", status="active", needs_gpu="no",
        model="model-agnostic", feature="none", exe="none", api="none",
        judgment="deterministic-assert",
    )]
    #[test]
    fn record_table_follows_topk() {
        let (m, k) = (3usize, 8usize);
        // Experts 5 and 9 repeat across rows 0, 1 and 2.
        let topk: Vec<usize> = vec![
            5, 9, 1, 2, 3, 4, 6, 7, //
            9, 5, 8, 2, 10, 11, 12, 13, //
            14, 15, 5, 9, 16, 17, 18, 19,
        ];
        assert_eq!(topk.len(), m * k);
        let dt = Band::Q4k.dtypes();
        let lens = Band::Q4k.rec_lens();
        // The base address of expert e is distinct per expert and 64 B aligned; a repeated expert repeats its record.
        let base = |e: usize| 0x1000_0000usize + e * 0x40_0000;
        let recs: Vec<CombinedExpertData> = topk.iter().map(|&e| rec(base(e), dt, lens)).collect();
        let tbl = record_table(8, Band::Q4k, dt, &topk, &recs).expect("table");
        assert_eq!(tbl.len(), m * k);
        for t in 0..m {
            for j in 0..k {
                assert_eq!(tbl[t * k + j], base(topk[t * k + j]) as u64, "entry t={t} j={j}");
            }
        }
        assert_eq!(tbl[0], tbl[9], "expert 5 in row 0 slot 0 and row 1 slot 1 shares one record");

        // Control: a record of another dtype (a Q5_K-band record for a Q4_K layer) is refused with layer + expert.
        let mut bad = recs.clone();
        bad[10].gate_dtype = DTYPE_Q5_K;
        let err = record_table(8, Band::Q4k, dt, &topk, &bad).unwrap_err().to_string();
        assert!(err.contains("layer=8") && err.contains(&format!("expert={}", topk[10])), "{err}");
        assert!(err.contains("13/12/13") && err.contains("12/12/13"), "both dtypes named: {err}");
        // A wrong plane length and a misaligned base are errors too.
        let mut bad = recs.clone();
        bad[3].up_len += 1;
        assert!(record_table(8, Band::Q4k, dt, &topk, &bad).is_err());
        let mut bad = recs.clone();
        bad[4].data = (base(topk[4]) + 8) as *const u8;
        assert!(record_table(8, Band::Q4k, dt, &topk, &bad).is_err());
        // The same IQ4_XS records do not pass for the Q4_K layer.
        assert!(record_table(8, Band::Iq4xs, Band::Iq4xs.dtypes(), &topk, &recs).is_err());
    }

    /// R5 / U6 (host only, C-NULL): a `None` record (CPU-served entry) is a 0 table entry; every `Some` record keeps
    /// today's dtype / length / alignment checks; with no `None` the table equals `record_table`.
    #[laiath_test_macros::laiath_test(
        wl="ALL", suite="Pre-Checkin,CI", tier="T1", status="active", needs_gpu="no",
        model="model-agnostic", feature="cpu-expert", exe="none", api="none",
        judgment="deterministic-assert",
    )]
    #[test]
    fn record_table_split_zeroes_cpu_entries() {
        let topk: Vec<usize> = vec![5, 9, 1, 2, 3, 4, 6, 7];
        let dt = Band::Q4k.dtypes();
        let lens = Band::Q4k.rec_lens();
        let base = |e: usize| 0x1000_0000usize + e * 0x40_0000;
        let full: Vec<CombinedExpertData> = topk.iter().map(|&e| rec(base(e), dt, lens)).collect();
        let mut recs: Vec<Option<CombinedExpertData>> = full.iter().cloned().map(Some).collect();
        // No CPU entry: identical to `record_table`.
        let all = record_table_split(8, Band::Q4k, dt, &topk, &recs).expect("table");
        assert_eq!(all, record_table(8, Band::Q4k, dt, &topk, &full).unwrap());
        assert!(all.iter().all(|&v| v != 0));
        // Entries 1 and 6 on the CPU: 0 there, the other entries keep their record base.
        recs[1] = None;
        recs[6] = None;
        let t = record_table_split(8, Band::Q4k, dt, &topk, &recs).expect("split table");
        for (i, &e) in topk.iter().enumerate() {
            let want = if i == 1 || i == 6 { 0 } else { base(e) as u64 };
            assert_eq!(t[i], want, "entry {i}");
        }
        // Control: the checks of every Some record stay (dtype, length, alignment), also next to a None entry.
        let mut bad = recs.clone();
        bad[2].as_mut().unwrap().gate_dtype = DTYPE_Q5_K;
        let err = record_table_split(8, Band::Q4k, dt, &topk, &bad).unwrap_err().to_string();
        assert!(err.contains("layer=8") && err.contains(&format!("expert={}", topk[2])), "{err}");
        let mut bad = recs.clone();
        bad[3].as_mut().unwrap().down_len += 1;
        assert!(record_table_split(8, Band::Q4k, dt, &topk, &bad).is_err());
        let mut bad = recs.clone();
        bad[4].as_mut().unwrap().data = (base(topk[4]) + 8) as *const u8;
        assert!(record_table_split(8, Band::Q4k, dt, &topk, &bad).is_err());
        assert!(record_table_split(8, Band::Q4k, dt, &topk[..7], &recs).is_err(), "length mismatch refused");
    }

    fn bits(v: &[f32]) -> Vec<u32> {
        v.iter().map(|f| f.to_bits()).collect()
    }

    fn read<T: Copy + Default>(b: &DeviceBuffer<T>, n: usize) -> Vec<T> {
        let mut v = vec![T::default(); n];
        b.copy_to_host(&mut v).expect("d2h");
        v
    }

    /// Requests the exact qwen4moe verify kernels (`q4m_request_exact_verify`) for the test `name`. When a knob was
    /// already read in this process, the test runs alone in exactly one child of this binary (guard env
    /// `Q4M_EXACT_VERIFY_CHILD=1`; the child never spawns again), where the request comes before any kernel. Returns
    /// true when the caller runs its body inline, false when the child ran it and passed.
    fn exact_verify_or_child(name: &str) -> bool {
        let child = std::env::var("Q4M_EXACT_VERIFY_CHILD").ok().as_deref() == Some("1");
        let latched = laiath_kernels::qwen4moe::q4m_request_exact_verify();
        if latched == 0 {
            return true;
        }
        assert!(!child, "child: {latched} exact-verify knob read(s) before the request");
        let exe = std::env::current_exe().expect("current_exe");
        // The child inherits the environment, `LAIATH_Q4M_GGUF` included.
        let out = std::process::Command::new(exe)
            .args(["--exact", name, "--include-ignored", "--test-threads=1", "--nocapture"])
            .env("Q4M_EXACT_VERIFY_CHILD", "1")
            .output()
            .expect("spawn child");
        let stdout = String::from_utf8_lossy(&out.stdout);
        println!("{stdout}{}", String::from_utf8_lossy(&out.stderr));
        assert!(out.status.success(), "exact-verify child of {name} failed: {:?}", out.status);
        assert!(stdout.contains("test result: ok. 1 passed"), "child did not run {name}");
        false
    }

    /// R5 / R6 / U2: per band (layers 0 IQ4_XS, 8 Q4_K, 32 Q5_K) the offload arm over the PRODUCTION store equals the
    /// resident fused kernels bit for bit: m = 1 (output, `topk_idx`, `topk_wgt`) and m = 3 against both the m-row
    /// fused kernel and the m = 1 kernel per row (the two `moe_verify_rows` modes of `LAIATH_Q4M_VERIFY_MOE_MROW`).
    /// Control: another input row changes the output.
    /// The m-row reference must be the exact m-row kernel: on a dGPU the default m-row kernels take the relaxed
    /// union-major FMA path (tolerance contract vs m = 1, not bits; `LAIATH_Q4M_MOE_*ROWS_FMA`), so the test requests
    /// the exact verify kernels for its process before any kernel reads those knobs. Each knob is read once per process:
    /// when an earlier test of this binary already read one, the test runs in a child process of this binary instead.
    #[laiath_test_macros::laiath_test(
        wl="ALL", suite="Nightly", tier="T1", status="ignored", needs_gpu="inference",
        model="model-agnostic", feature="moe-ssd-offload", exe="none", api="none",
        judgment="deterministic-assert",
    )]
    #[test]
    #[ignore]
    fn offload_arm_bitequal_resident_per_band() {
        let path = std::env::var("LAIATH_Q4M_GGUF").expect("LAIATH_Q4M_GGUF must name the first GGUF shard");
        let gguf = GgufFile::open(&path).expect("open gguf");
        let _g = crate::model::forward::qwen4moe_prefill::QWEN4MOE_GPU_TEST_LOCK.lock().unwrap_or_else(|e| e.into_inner());
        if !exact_verify_or_child("model::forward::qwen4moe_moe_offload::tests::offload_arm_bitequal_resident_per_band") {
            return;
        }
        let gpu = GpuDevice::init().expect("GPU init");

        // Offload on, no substitution; a small host pool (about 1000 slots) fits the 16 GiB box.
        install_offload_decision(OffloadDecision {
            offload: true, substitution: false, prefill_arena: false, legacy_substitution: false,
            source: "explicit", reason: "explicit",
        })
        .expect("install offload decision");
        // U3b / RT-1: this test runs in its own process with the legacy substitution off.
        assert!(!expert_ssd_store::legacy_smoe_enabled(), "U3b: legacy substitution must be off");
        println!("U3b test=offload_arm_bitequal_resident_per_band decision.legacy_substitution={}", expert_ssd_store::legacy_smoe_enabled() as u8);
        crate::model::weights::install_q4m_pool_fraction(0.1);
        let mut weights = ModelWeights::load(&gguf, &gpu).expect("load offload weights");
        weights.convert_layers_q8_to_soa(&gpu).expect("convert_layers_q8_to_soa");
        let weights = weights;
        assert!(weights.qwen4_offload.is_some(), "offload weights expected (Qwen4Moe + offload decision)");

        // The PRODUCTION store (same call as lib.rs): first run on a box writes all layers, later runs skip.
        let wc = WeightCache::load(&gguf).expect("weight cache");
        convert_if_needed(&moe_ssd_store_dir(&gguf.path), &gguf, &wc, weights.n_layers, weights.n_experts)
            .expect("convert_if_needed");

        let (hidden, ffn, k, n_experts) = (weights.hidden_size, weights.intermediate_size, weights.n_experts_used, weights.n_experts);
        let mut buf = ScratchBuffers::alloc_soa(&gpu, 1, 1, &weights).expect("scratch");
        let mut s_off = Qwen4MoeMoeScratch::alloc(&gpu, n_experts, k, ffn, hidden).expect("offload scratch");
        let mut s_ref = Qwen4MoeMoeScratch::alloc(&gpu, n_experts, k, ffn, hidden).expect("reference scratch");
        let row = |seed: u32| -> Vec<f32> {
            (0..hidden as u32)
                .map(|i| (((i.wrapping_mul(2654435761).wrapping_add(seed.wrapping_mul(7919))) >> 8) & 0xffff) as f32 / 32768.0 - 1.0)
                .collect()
        };
        let m3 = 3usize;
        let xdev = gpu.alloc::<f32>(m3 * hidden).unwrap();
        let o_off = gpu.alloc::<f32>(m3 * hidden).unwrap();
        let o_ref = gpu.alloc::<f32>(m3 * hidden).unwrap();

        for (il, want_dtype) in [(0usize, DTYPE_IQ4_XS), (8, DTYPE_Q4_K), (32, DTYPE_Q5_K)] {
            assert!(weights.qwen4_offload.as_ref().unwrap().is_offloaded(il, &weights.layers), "layer {il} must be offloaded");
            let mut layer = weights.load_layer(il, &gpu).expect("load resident layer");
            let dtype = layer.moe.gate_exp_dtype;
            assert_eq!(dtype, want_dtype, "layer {il} gate dtype");
            if dtype != DTYPE_IQ4_XS && bf16_act::is_enabled() && layer.moe.gate_inp_bf16.is_none() {
                let n = layer.moe.gate_inp.len();
                let b = gpu.alloc::<u16>(n).expect("alloc gate_inp_bf16");
                let rc = unsafe {
                    laiath_kernels::elementwise_q4_0::laiath_esimd_f32_to_bf16_copy(layer.moe.gate_inp.as_ptr() as *const f32, b.as_mut_ptr(), n as i32)
                };
                assert_eq!(rc, 0, "gate_inp bf16 conversion");
                layer.moe.gate_inp_bf16 = Some(b);
            }
            let moe_ref = &layer.moe;
            let moe_off = &weights.layers[il].moe;

            // m = 1 on row 1 (and control row 2).
            let (x1, x2) = (row(1), row(2));
            xdev.copy_from_host(&x1).unwrap();
            let run1 = |s: &mut Qwen4MoeMoeScratch, o: &DeviceBuffer<f32>, offload: bool, buf: &mut ScratchBuffers| {
                if offload {
                    moe_decode_layer(moe_off, &weights, il, xdev.as_ptr(), o.as_mut_ptr(), 1, s, buf, &gpu).expect("offload m=1");
                } else {
                    let r = match dtype {
                        DTYPE_IQ4_XS => moe_iq4xs_decode_fused(moe_ref, &weights, il, xdev.as_ptr(), o.as_mut_ptr(), s),
                        DTYPE_Q4_K => moe_q4k_decode_fused(moe_ref, &weights, il, xdev.as_ptr(), o.as_mut_ptr(), s),
                        _ => moe_q5k_decode_fused(moe_ref, &weights, il, xdev.as_ptr(), o.as_mut_ptr(), s),
                    };
                    r.expect("resident m=1");
                }
                gpu.sync();
            };
            run1(&mut s_off, &o_off, true, &mut buf);
            run1(&mut s_ref, &o_ref, false, &mut buf);
            let (got, want) = (read(&o_off, hidden), read(&o_ref, hidden));
            assert!(want.iter().any(|v| *v != 0.0), "layer {il}: reference output is all zero");
            assert_eq!(bits(&got), bits(&want), "layer {il} m=1: offload output != resident fused");
            assert_eq!(read(&s_off.topk_idx, k), read(&s_ref.topk_idx, k), "layer {il} m=1 topk_idx");
            assert_eq!(bits(&read(&s_off.topk_wgt, k)), bits(&read(&s_ref.topk_wgt, k)), "layer {il} m=1 topk_wgt");
            // Control: another input row changes the offload output.
            xdev.copy_from_host(&x2).unwrap();
            run1(&mut s_off, &o_off, true, &mut buf);
            assert_ne!(bits(&read(&o_off, hidden)), bits(&got), "layer {il} control: a different row gives the same output");

            // m = 3: rows 1, 2, 3.
            let mut x3 = row(1);
            x3.extend(row(2));
            x3.extend(row(3));
            xdev.copy_from_host(&x3).unwrap();
            moe_verify_rows(&weights, il, xdev.as_ptr(), o_off.as_mut_ptr(), m3, &mut s_off).expect("offload m=3");
            gpu.sync();
            let got3 = read(&o_off, m3 * hidden);
            // (i) the m-row fused kernel (LAIATH_Q4M_VERIFY_MOE_MROW on).
            let r = match dtype {
                DTYPE_IQ4_XS => moe_iq4xs_decode_rows_fused(moe_ref, &weights, il, xdev.as_ptr(), o_ref.as_mut_ptr(), m3, &mut s_ref),
                DTYPE_Q4_K => moe_q4k_decode_rows_fused(moe_ref, &weights, il, xdev.as_ptr(), o_ref.as_mut_ptr(), m3, &mut s_ref),
                _ => moe_q5k_decode_rows_fused(moe_ref, &weights, il, xdev.as_ptr(), o_ref.as_mut_ptr(), m3, &mut s_ref),
            };
            r.expect("resident m-row");
            gpu.sync();
            assert_eq!(bits(&got3), bits(&read(&o_ref, m3 * hidden)), "layer {il} m=3: offload != m-row fused");
            assert_eq!(read(&s_off.topk_idx, m3 * k), read(&s_ref.topk_idx, m3 * k), "layer {il} m=3 topk_idx");
            assert_eq!(bits(&read(&s_off.topk_wgt, m3 * k)), bits(&read(&s_ref.topk_wgt, m3 * k)), "layer {il} m=3 topk_wgt");
            // (ii) the m = 1 fused kernel per row (MROW = 0).
            for t in 0..m3 {
                let (xt, ot) = unsafe { (xdev.as_ptr().add(t * hidden), o_ref.as_mut_ptr().add(t * hidden)) };
                let r = match dtype {
                    DTYPE_IQ4_XS => moe_iq4xs_decode_fused(moe_ref, &weights, il, xt, ot, &mut s_ref),
                    DTYPE_Q4_K => moe_q4k_decode_fused(moe_ref, &weights, il, xt, ot, &mut s_ref),
                    _ => moe_q5k_decode_fused(moe_ref, &weights, il, xt, ot, &mut s_ref),
                };
                r.expect("resident per-row");
            }
            gpu.sync();
            assert_eq!(bits(&got3), bits(&read(&o_ref, m3 * hidden)), "layer {il} m=3: offload != m=1 fused per row");
            println!("offload layer={il} band={:?} m=1 and m=3 bit-equal to both resident references", Band::of(dtype));
        }
    }

    /// U1 (R4, C-CAND): slots 0..8 are the kernel ids in kernel order (even one with a lower logit than an outsider),
    /// slots 8..16 the highest outside logits, descending, tie -> lower index, a NaN last, no repeats.
    #[laiath_test_macros::laiath_test(
        wl="ALL", suite="Pre-Checkin,CI", tier="T1", status="active", needs_gpu="no",
        model="model-agnostic", feature="moe-ssd-offload", exe="none", api="none",
        judgment="deterministic-assert",
    )]
    #[test]
    fn smoe_top16_excludes_kernel_top8() {
        let mut logits: Vec<f32> = (0..256).map(|i| -10.0 - i as f32 * 0.001).collect();
        let kernel = [5usize, 200, 17, 3, 90, 41, 66, 12];
        for (j, &e) in kernel.iter().enumerate() {
            logits[e] = 20.0 - j as f32;
        }
        logits[200] = -50.0; // a kernel id with a lower logit than every outsider
        for (e, v) in [(30, 9.0), (31, 8.0), (32, 7.0), (33, 6.0), (34, 5.5), (20, 5.0), (40, 5.0), (50, 5.0), (70, 5.0)] {
            logits[e] = v;
        }
        logits[99] = f32::NAN;
        let (ids, raw) = smoe_top16(&logits, &kernel);
        assert_eq!((ids.len(), raw.len()), (16, 16));
        assert_eq!(&ids[..8], &kernel);
        assert_eq!(&ids[8..], &[30, 31, 32, 33, 34, 20, 40, 50], "ties at the cut keep the lower index, 70 and NaN 99 are out");
        assert!(raw[8..].windows(2).all(|w| w[0] >= w[1]), "slots 8..16 descend: {:?}", &raw[8..]);
        assert_eq!(raw[1].to_bits(), (-50.0f32).to_bits(), "raw logit of a kernel id is kept");
        let mut sorted = ids.clone();
        sorted.sort();
        sorted.dedup();
        assert_eq!(sorted.len(), 16, "no id repeats");
        // Positive control: a plain top-16 by logit (no exclusion of the kernel ids) differs.
        let mut naive: Vec<usize> = (0..256).collect();
        naive.sort_by(|&a, &b| logits[b].total_cmp(&logits[a]));
        assert_ne!(&naive[..16], &ids[..], "control: the exclusion changes the list");
    }

    /// U2 (R5, R19, C-ID): the ids are rewritten only on a change; the alpha the arm uses is the PROXY constant 0.35.
    #[laiath_test_macros::laiath_test(
        wl="ALL", suite="Pre-Checkin,CI", tier="T1", status="active", needs_gpu="no",
        model="model-agnostic", feature="moe-ssd-offload", exe="none", api="none",
        judgment="deterministic-assert",
    )]
    #[test]
    fn smoe_resolved_rewrite_only_on_change() {
        let flat = vec![1usize, 2, 3, 4, 5, 6, 7, 8];
        assert_eq!(resolved_rewrite(&flat, &flat.clone()), None);
        let mut changed = flat.clone();
        changed[3] = 99;
        assert_eq!(resolved_rewrite(&flat, &changed), Some(vec![1, 2, 3, 99, 5, 6, 7, 8]));
        assert_eq!(expert_host_pool::TABLE_SMOE_MAX_ALPHA, 0.35f32);
    }

    // ---- GPU tests (one process each, RT-1) -------------------------------------------------------------------

    struct Rig {
        _gguf: GgufFile,
        gpu: GpuDevice,
        weights: ModelWeights,
        hidden: usize,
        ffn: usize,
        k: usize,
        ne: usize,
    }

    /// Caller holds `QWEN4MOE_GPU_TEST_LOCK`. Installs the decision with `legacy` and asserts it (RT-1).
    fn rig(legacy: bool, tag: &str, test: &str) -> Rig {
        rig_with(legacy, tag, test, None)
    }

    /// `rig()` plus the dGPU 3-tier pool: `init_decode_ssd_pool_tiered` runs before the first `with_decode_ssd_pool`, so
    /// `init_at_table_activation` reads the process env and decides the CPU runtime (table mode stays off on this GGUF,
    /// weights.rs:6882-6885). `host_mb` sizes the host tier, `pool_fraction` the VRAM slab (of layers x experts).
    fn rig_tiered(host_mb: usize, pool_fraction: f64) -> Rig {
        rig_with(false, "V03", "rig_tiered", Some((host_mb, pool_fraction)))
    }

    fn rig_with(legacy: bool, tag: &str, test: &str, tiered: Option<(usize, f64)>) -> Rig {
        let path = std::env::var("LAIATH_Q4M_GGUF").expect("LAIATH_Q4M_GGUF must name the first GGUF shard");
        let gguf = GgufFile::open(&path).expect("open gguf");
        let gpu = GpuDevice::init().expect("GPU init");
        install_offload_decision(OffloadDecision {
            offload: true, substitution: false, prefill_arena: false, legacy_substitution: legacy,
            source: "explicit", reason: "explicit",
        })
        .expect("install offload decision");
        assert_eq!(expert_ssd_store::legacy_smoe_enabled(), legacy, "{tag}: decision.legacy_substitution");
        println!("{tag} test={test} decision.legacy_substitution={}", legacy as u8);
        crate::model::weights::install_q4m_pool_fraction(0.1);
        let mut weights = ModelWeights::load(&gguf, &gpu).expect("load offload weights");
        weights.convert_layers_q8_to_soa(&gpu).expect("convert_layers_q8_to_soa");
        assert!(weights.qwen4_offload.is_some(), "offload weights expected");
        let wc = WeightCache::load(&gguf).expect("weight cache");
        convert_if_needed(&moe_ssd_store_dir(&gguf.path), &gguf, &wc, weights.n_layers, weights.n_experts)
            .expect("convert_if_needed");
        if let Some((host_mb, pool_fraction)) = tiered {
            let s = expert_host_pool::store_slot_bytes(&moe_ssd_store_dir(&gguf.path), weights.n_layers);
            assert!(s > 0, "store slot bytes");
            let vram_slots = (((weights.n_layers * weights.n_experts) as f64 * pool_fraction).floor() as usize).max(16);
            let host_slots_max = host_mb * 1024 * 1024 / s;
            let budget = crate::model::expert_tiers::TierBudget {
                vram_slots, host_slots_max, host_budget_bytes: host_slots_max * s, host_shrunk: false,
                coverage_full: false, kv_budget: 0,
            };
            weights.init_decode_ssd_pool_tiered(&gpu, &budget, true).expect("init_decode_ssd_pool_tiered");
            println!("{tag} tiered pool vram_slots={vram_slots} host_slots_max={host_slots_max} slot_bytes={s}");
        }
        let (hidden, ffn, k, ne) = (weights.hidden_size, weights.intermediate_size, weights.n_experts_used, weights.n_experts);
        Rig { _gguf: gguf, gpu, weights, hidden, ffn, k, ne }
    }

    impl Rig {
        fn scratch(&self) -> Qwen4MoeMoeScratch {
            Qwen4MoeMoeScratch::alloc(&self.gpu, self.ne, self.k, self.ffn, self.hidden).expect("scratch")
        }
        fn row(&self, seed: u32) -> Vec<f32> {
            (0..self.hidden as u32)
                .map(|i| (((i.wrapping_mul(2654435761).wrapping_add(seed.wrapping_mul(7919))) >> 8) & 0xffff) as f32 / 32768.0 - 1.0)
                .collect()
        }
        fn upload(&self, seeds: &[u32]) -> DeviceBuffer<f32> {
            let x: Vec<f32> = seeds.iter().flat_map(|&s| self.row(s)).collect();
            let d = self.gpu.alloc::<f32>(x.len()).unwrap();
            d.copy_from_host(&x).unwrap();
            d
        }
        fn out(&self, m: usize) -> DeviceBuffer<f32> {
            self.gpu.alloc::<f32>(m * self.hidden).unwrap()
        }
        fn warm(&self, il: usize, es: &[usize]) {
            self.weights
                .with_decode_ssd_pool(|p| {
                    for &e in es {
                        p.get_or_fetch_all(il, e)?;
                    }
                    Ok(())
                })
                .expect("pre-warm");
        }
        fn resident(&self, il: usize) -> Vec<bool> {
            self.weights
                .with_decode_ssd_pool(|p| Ok((0..self.ne).map(|e| p.contains(il, e)).collect()))
                .expect("residency")
        }
    }

    /// (floats that differ in bits, max |a - b|) of two equal-length slices.
    fn diff_stats(a: &[f32], b: &[f32]) -> (usize, f32) {
        a.iter().zip(b).fold((0, 0f32), |(n, mx), (x, y)| {
            if x.to_bits() == y.to_bits() { (n, mx) } else { (n + 1, mx.max((x - y).abs())) }
        })
    }

    /// Wide verify under offload, per band (layers 0 IQ4_XS, 8 Q4_K, 32 Q5_K): `moe_verify_rows` over every
    /// m in 2..=VERIFY_M_MAX completes, including m > MOE_OFFLOAD_M_MAX (a DFlash2 verify is up to 8 rows), and
    /// (a) for m > 5 equals direct `moe_offload` calls over the ranges (0, 5), (5, m - 5) bit for bit (no row dropped
    /// or reordered, the ranges share the scratch safely); (b) row t equals the offload pair on row t alone (m = 1)
    /// bit for bit (C-EQ). Diagnostic only: bits and max |diff| against the resident m = 1 fused kernel per row.
    /// Control: one direct `moe_offload` wider than 5 rows is still refused (the call the old verify made).
    #[laiath_test_macros::laiath_test(
        wl="ALL", suite="Nightly", tier="T1", status="ignored", needs_gpu="inference",
        model="model-agnostic", feature="moe-ssd-offload", exe="none", api="none",
        judgment="deterministic-assert",
    )]
    #[test]
    #[ignore]
    fn offload_verify_wide_rows_match_single_rows() {
        let _g = crate::model::forward::qwen4moe_prefill::QWEN4MOE_GPU_TEST_LOCK.lock().unwrap_or_else(|e| e.into_inner());
        let r = rig(false, "WIDE", "offload_verify_wide_rows_match_single_rows");
        let (w, hidden) = (&r.weights, r.hidden);
        let mmax = crate::model::forward::qwen4moe_verify::VERIFY_M_MAX;
        let cap = kd1::MOE_OFFLOAD_M_MAX;
        assert!(mmax > cap, "the wide rows must exceed the offload kernel row cap");
        let seeds: Vec<u32> = (1..=mmax as u32).collect();
        let x = r.upload(&seeds);
        let (mut s_w, mut s_1, mut s_ref) = (r.scratch(), r.scratch(), r.scratch());
        let (o_w, o_split, o_1, o_ref) = (r.out(mmax), r.out(mmax), r.out(mmax), r.out(mmax));
        let mut fails = Vec::new();
        for (il, want_dtype) in [(0usize, DTYPE_IQ4_XS), (8, DTYPE_Q4_K), (32, DTYPE_Q5_K)] {
            assert!(w.qwen4_offload.as_ref().unwrap().is_offloaded(il, &w.layers), "layer {il} must be offloaded");
            let moe_off = &w.layers[il].moe;
            assert_eq!(moe_off.gate_exp_dtype, want_dtype, "layer {il} gate dtype");
            let row_ptrs = |t: usize, o: &DeviceBuffer<f32>| unsafe { (x.as_ptr().add(t * hidden), o.as_mut_ptr().add(t * hidden)) };
            // References: the offload pair on each row alone, and the resident m = 1 fused kernel on each row.
            let mut layer = w.load_layer(il, &r.gpu).expect("load resident layer");
            ensure_bf16(&r.gpu, &mut layer.moe);
            for t in 0..mmax {
                let (xt, ot) = row_ptrs(t, &o_1);
                moe_offload(moe_off, w, il, xt, ot, 1, &mut s_1, "decode").expect("offload m=1");
                let (xt, ot) = row_ptrs(t, &o_ref);
                let rc = match want_dtype {
                    DTYPE_IQ4_XS => moe_iq4xs_decode_fused(&layer.moe, w, il, xt, ot, &mut s_ref),
                    DTYPE_Q4_K => moe_q4k_decode_fused(&layer.moe, w, il, xt, ot, &mut s_ref),
                    _ => moe_q5k_decode_fused(&layer.moe, w, il, xt, ot, &mut s_ref),
                };
                rc.expect("resident m=1");
            }
            r.gpu.sync();
            let (one, res) = (read(&o_1, mmax * hidden), read(&o_ref, mmax * hidden));
            for t in 0..mmax {
                assert!(one[t * hidden..(t + 1) * hidden].iter().any(|v| *v != 0.0), "layer {il} row {t}: offload m=1 row is all zero");
            }
            for m in 2..=mmax {
                moe_verify_rows(w, il, x.as_ptr(), o_w.as_mut_ptr(), m, &mut s_w)
                    .unwrap_or_else(|e| panic!("layer {il} m={m}: wide offload verify failed: {e}"));
                r.gpu.sync();
                let got = read(&o_w, m * hidden);
                assert!(got.iter().all(|v| v.is_finite()), "layer {il} m={m}: non-finite output");
                let split = if m > cap {
                    let (x0, o0) = row_ptrs(0, &o_split);
                    moe_offload(moe_off, w, il, x0, o0, cap, &mut s_1, "verify").expect("direct range 0");
                    let (x5, o5) = row_ptrs(cap, &o_split);
                    moe_offload(moe_off, w, il, x5, o5, m - cap, &mut s_1, "verify").expect("direct range 1");
                    r.gpu.sync();
                    let (n, mx) = diff_stats(&got, &read(&o_split, m * hidden));
                    if n != 0 {
                        fails.push(format!("layer {il} m={m}: wide != direct ranges ({n} floats, max {mx:e})"));
                    }
                    format!("{n}/{mx:e}")
                } else {
                    "-".to_string()
                };
                let (n1, m1) = diff_stats(&got, &one[..m * hidden]);
                if n1 != 0 {
                    fails.push(format!("layer {il} m={m}: wide != offload m=1 per row ({n1} floats, max {m1:e})"));
                }
                let (nr, mr) = diff_stats(&got, &res[..m * hidden]);
                println!("WIDE layer={il} m={m} vs_ranges={split} vs_offload_m1={n1}/{m1:e} vs_resident_m1={nr}/{mr:e}");
            }
            let err = moe_offload(moe_off, w, il, x.as_ptr(), o_w.as_mut_ptr(), mmax, &mut s_w, "verify")
                .expect_err("a direct call wider than the kernel cap must be refused");
            assert!(err.to_string().contains(&format!("m={mmax} outside 1..={cap}")), "{err}");
            println!("WIDE layer={il} control: direct m={mmax} refused: {err}");
        }
        assert!(fails.is_empty(), "WIDE failures:\n{}", fails.join("\n"));
    }

    fn subs() -> u64 {
        expert_ssd_store::legacy_smoe_subs_total()
    }

    fn ensure_bf16(gpu: &GpuDevice, moe: &mut MoeWeights) {
        if moe.gate_exp_dtype != DTYPE_IQ4_XS && bf16_act::is_enabled() && moe.gate_inp_bf16.is_none() {
            let n = moe.gate_inp.len();
            let b = gpu.alloc::<u16>(n).expect("alloc gate_inp_bf16");
            let rc = unsafe {
                laiath_kernels::elementwise_q4_0::laiath_esimd_f32_to_bf16_copy(moe.gate_inp.as_ptr() as *const f32, b.as_mut_ptr(), n as i32)
            };
            assert_eq!(rc, 0, "gate_inp bf16 conversion");
            moe.gate_inp_bf16 = Some(b);
        }
    }

    /// The route kernel alone (same launch as `moe_offload` step 1): returns (flat top-k ids, logits `m * ne`).
    fn route_only(w: &ModelWeights, moe: &MoeWeights, il: usize, x: *const f32, m: usize, s: &mut Qwen4MoeMoeScratch) -> (Vec<usize>, Vec<f32>) {
        let (hidden, ffn, ne, k) = (w.hidden_size, w.intermediate_size, w.n_experts, w.n_experts_used);
        let band = Band::of(moe.gate_exp_dtype).expect("band");
        let (Some((gs, gv)), Some((us, uv)), Some((ds, dv))) = (&moe.gate_shexp_soa, &moe.up_shexp_soa, &moe.down_shexp_soa) else {
            panic!("shared expert SOA missing");
        };
        let (gsc, gva) = (gs.as_ptr() as *const u16, gv.as_ptr() as *const i8);
        let (usc, uva) = (us.as_ptr() as *const u16, uv.as_ptr() as *const i8);
        let (dsc, dva) = (ds.as_ptr() as *const u16, dv.as_ptr() as *const i8);
        let gate_inp_shexp = moe.gate_inp_shexp.as_ptr() as *const f32;
        let (h, f, nee, kk, mm) = (hidden as i32, ffn as i32, ne as i32, k as i32, m as i32);
        let bf = moe.gate_inp_bf16.as_ref().map(|b| b.as_ptr());
        let rc = unsafe {
            match band {
                Band::Iq4xs => kd1::laiath_qwen4moe_moe_iq4xs_route(
                    x, moe.gate_inp.as_ptr() as *const f32, gsc, gva, usc, uva, gate_inp_shexp,
                    s.logits.as_mut_ptr(), s.topk_idx.as_mut_ptr(), s.topk_wgt.as_mut_ptr(), s.sh_act.as_mut_ptr(),
                    s.sh_scalar.as_mut_ptr(), h, f, nee, kk, mm),
                Band::Q4k => kd1::laiath_qwen4moe_moe_q4k_route(
                    x, bf.expect("bf16 router"), gsc, gva, usc, uva, gate_inp_shexp,
                    s.logits.as_mut_ptr(), s.topk_idx.as_mut_ptr(), s.topk_wgt.as_mut_ptr(), s.sh_act.as_mut_ptr(),
                    s.sh_scalar.as_mut_ptr(), s.sh_down.as_mut_ptr(), h, f, nee, kk, mm),
                Band::Q5k => kd1::laiath_qwen4moe_moe_q5k_route(
                    x, bf.expect("bf16 router"), gsc, gva, usc, uva, dsc, dva, gate_inp_shexp,
                    s.logits.as_mut_ptr(), s.topk_idx.as_mut_ptr(), s.topk_wgt.as_mut_ptr(), s.sh_act.as_mut_ptr(),
                    s.sh_scalar.as_mut_ptr(), s.sh_down.as_mut_ptr(), s.sh_gate.as_mut_ptr(), s.q5k_ctr.as_mut_ptr(),
                    h, f, nee, kk, mm),
            }
        };
        assert_eq!(rc, 0, "route rc layer {il}");
        let idx = read(&s.topk_idx, m * k);
        let logits = read(&s.logits, m * ne);
        (idx.iter().map(|&e| e as usize).collect(), logits)
    }

    /// One row analysed alone: (top-8 ids, 16-entry candidate ids, raw logits of the 16).
    fn analyze(r: &Rig, w: &ModelWeights, moe: &MoeWeights, il: usize, seed: u32, s: &mut Qwen4MoeMoeScratch) -> (Vec<usize>, Vec<usize>, Vec<f32>) {
        let x = r.upload(&[seed]);
        let (flat, logits) = route_only(w, moe, il, x.as_ptr(), 1, s);
        let (ids, raw) = smoe_top16(&logits, &flat);
        (flat, ids, raw)
    }

    /// Host copy of the rule: the substitute `try_smoe_substitute_row` returns for `wanted` of one row.
    fn expected_sub(ids: &[usize], raw: &[f32], k: usize, wanted: usize, resident: &[bool]) -> Option<usize> {
        if resident[wanted] {
            return None;
        }
        let pos = ids[..k].iter().position(|&e| e == wanted)?;
        let (miss, s9) = (raw[pos], raw[k]);
        if !miss.is_finite() || !s9.is_finite() {
            return None;
        }
        let a_miss = if s9.abs() > 0.0 { (miss - s9).max(0.0).exp() - 1.0 } else { 1e9 };
        if a_miss > expert_host_pool::TABLE_SMOE_MAX_ALPHA {
            return None;
        }
        (k..16).find(|&i| {
            let a_sub = if s9.abs() > 0.0 { 1.0 - (-(s9 - raw[i]).max(0.0)).exp() } else { 1e9 };
            resident[ids[i]] && raw[i].is_finite() && a_sub <= expert_host_pool::TABLE_SMOE_MAX_ALPHA
        })
        .map(|i| ids[i])
    }

    fn resident_run(w: &ModelWeights, moe: &MoeWeights, il: usize, x: *const f32, o: *mut f32, m: usize, s: &mut Qwen4MoeMoeScratch) {
        let r = match (moe.gate_exp_dtype, m) {
            (DTYPE_IQ4_XS, 1) => moe_iq4xs_decode_fused(moe, w, il, x, o, s),
            (DTYPE_Q4_K, 1) => moe_q4k_decode_fused(moe, w, il, x, o, s),
            (_, 1) => moe_q5k_decode_fused(moe, w, il, x, o, s),
            (DTYPE_IQ4_XS, _) => moe_iq4xs_decode_rows_fused(moe, w, il, x, o, m, s),
            (DTYPE_Q4_K, _) => moe_q4k_decode_rows_fused(moe, w, il, x, o, m, s),
            (_, _) => moe_q5k_decode_rows_fused(moe, w, il, x, o, m, s),
        };
        r.expect("resident kernel");
    }

    /// U3a (R10, R19; D19, RT-23, RT-4): substitution ON but no candidate resident -> output bits equal the resident
    /// kernels and no substitution fires (m = 1 and m = 3 disjoint rows); then the in-batch sub-case.
    #[laiath_test_macros::laiath_test(
        wl="ALL", suite="Nightly", tier="T1", status="ignored", needs_gpu="inference",
        model="model-agnostic", feature="moe-ssd-offload", exe="none", api="none",
        judgment="deterministic-assert",
    )]
    #[test]
    #[ignore]
    fn subst_on_cold_pool_bitequal_resident() {
        let _g = crate::model::forward::qwen4moe_prefill::QWEN4MOE_GPU_TEST_LOCK.lock().unwrap_or_else(|e| e.into_inner());
        let r = rig(true, "U3a", "subst_on_cold_pool_bitequal_resident");
        let (w, k) = (&r.weights, r.k);
        let (mut s_off, mut s_ref, mut s_an) = (r.scratch(), r.scratch(), r.scratch());
        for (il, want_dtype) in [(0usize, DTYPE_IQ4_XS), (8, DTYPE_Q4_K), (32, DTYPE_Q5_K)] {
            let mut layer = w.load_layer(il, &r.gpu).expect("load resident layer");
            assert_eq!(layer.moe.gate_exp_dtype, want_dtype, "layer {il} gate dtype");
            ensure_bf16(&r.gpu, &mut layer.moe);
            let moe_ref = &layer.moe;
            let moe_off = &w.layers[il].moe;

            // m = 1, cold pool: no candidate is resident.
            let x = r.upload(&[1]);
            let (o_off, o_ref) = (r.out(5), r.out(5));
            let d0 = subs();
            moe_offload(moe_off, w, il, x.as_ptr(), o_off.as_mut_ptr(), 1, &mut s_off, "decode").expect("offload m=1");
            r.gpu.sync();
            resident_run(w, moe_ref, il, x.as_ptr(), o_ref.as_mut_ptr(), 1, &mut s_ref);
            r.gpu.sync();
            assert_eq!(bits(&read(&o_off, r.hidden)), bits(&read(&o_ref, r.hidden)), "layer {il} m=1: != resident");
            assert_eq!(subs() - d0, 0, "layer {il} m=1: substitution fired on a cold pool");

            // m = 3: seeded scan for rows whose ranks 9..16 are disjoint from every other row's top-8 and not resident.
            let resident = r.resident(il);
            let mut chosen: Vec<(u32, Vec<usize>, Vec<usize>)> = Vec::new();
            let mut tried = 0u32;
            for seed in 2u32..200 {
                tried = seed;
                let (top8, ids, _) = analyze(&r, w, moe_off, il, seed, &mut s_an);
                let cands = ids[k..].to_vec();
                if cands.iter().any(|&c| resident[c]) || top8.iter().any(|e| cands.contains(e)) {
                    continue;
                }
                if chosen.iter().all(|(_, t, c)| !c.iter().any(|e| top8.contains(e)) && !cands.iter().any(|e| t.contains(e))) {
                    chosen.push((seed, top8, cands));
                    if chosen.len() == 3 {
                        break;
                    }
                }
            }
            if chosen.len() < 3 {
                panic!("U3 no disjoint row set after {tried} seeds");
            }
            println!("U3 m=3 cross_row_candidates=0 layer={il} seeds={:?}", chosen.iter().map(|c| c.0).collect::<Vec<_>>());
            let seeds: Vec<u32> = chosen.iter().map(|c| c.0).collect();
            let x3 = r.upload(&seeds);
            let d1 = subs();
            moe_offload(moe_off, w, il, x3.as_ptr(), o_off.as_mut_ptr(), 3, &mut s_off, "verify").expect("offload m=3");
            r.gpu.sync();
            resident_run(w, moe_ref, il, x3.as_ptr(), o_ref.as_mut_ptr(), 3, &mut s_ref);
            r.gpu.sync();
            assert_eq!(bits(&read(&o_off, 3 * r.hidden)), bits(&read(&o_ref, 3 * r.hidden)), "layer {il} m=3: != resident m-row");
            assert_eq!(subs() - d1, 0, "layer {il} m=3: substitution fired with disjoint candidates");

            if il == 8 {
                // In-batch sub-case: c in top8(a) and in ranks 9..16 of b; e in top8(b) is the miss; c is non-resident
                // before the call and Pending after row a's claim, so row b substitutes it (documented behaviour).
                let resident = r.resident(il);
                let rows: Vec<(u32, Vec<usize>, Vec<usize>, Vec<f32>)> = (200u32..260)
                    .map(|sd| {
                        let (t, i, rw) = analyze(&r, w, moe_off, il, sd, &mut s_an);
                        (sd, t, i, rw)
                    })
                    .collect();
                // Replays claim_layer's walk (row a's slots, then row b's, kernel order): each entry first tries its
                // own row's substitute against what is resident or already claimed, so a miss of row a can itself
                // be substituted and is then not the slot row a leaves Pending.
                let walk = |row: &(u32, Vec<usize>, Vec<usize>, Vec<f32>), res: &mut [bool]| -> Vec<usize> {
                    row.1
                        .iter()
                        .map(|&e| {
                            let eff = expected_sub(&row.2, &row.3, k, e, &res[..]).unwrap_or(e);
                            res[eff] = true;
                            eff
                        })
                        .collect()
                };
                let mut found = None;
                'scan: for a in &rows {
                    for b in &rows {
                        if a.0 == b.0 {
                            continue;
                        }
                        let mut res2 = resident.clone();
                        let eff_a = walk(a, &mut res2);
                        let eff_b = walk(b, &mut res2);
                        for (slot, (&e, &c)) in b.1.iter().zip(&eff_b).enumerate() {
                            // c: a substitute of row b that was cold before the call and that row a's claim made Pending
                            if c != e && !resident[c] && eff_a.contains(&c) {
                                found = Some((a.0, b.0, slot, e, c, eff_a.clone(), eff_b.clone()));
                                break 'scan;
                            }
                        }
                    }
                }
                let (sa, sb, slot, e, c, eff_a, eff_b) = found.expect("U3 no in-batch row pair in 60 seeds");
                let x2 = r.upload(&[sa, sb]);
                let d2 = subs();
                moe_offload(moe_off, w, il, x2.as_ptr(), o_off.as_mut_ptr(), 2, &mut s_off, "verify").expect("offload in-batch");
                r.gpu.sync();
                assert!(subs() - d2 > 0, "U3 in-batch: no substitution fired");
                let idx: Vec<usize> = read(&s_off.topk_idx, 2 * k).iter().map(|&v| v as usize).collect();
                assert_eq!(
                    idx[k + slot], c,
                    "U3 in-batch: row b slot {slot} does not hold substitute {c} for {e} (resolved a={:?} b={:?}, replay a={eff_a:?} b={eff_b:?})",
                    &idx[..k], &idx[k..]
                );
                println!(
                    "U3 m=3 in-batch rows=({sa},{sb}) miss={e} substitute={c} delta={} replay_match=a:{} b:{}",
                    subs() - d2, idx[..k] == eff_a[..], idx[k..] == eff_b[..]
                );
            }
        }
    }

    /// U4 (R3, R6; RT-5, RT-24): per-row substitution inside one m = 2 call equals the m = 1 run of each row.
    #[laiath_test_macros::laiath_test(
        wl="ALL", suite="Nightly", tier="T1", status="ignored", needs_gpu="inference",
        model="model-agnostic", feature="moe-ssd-offload", exe="none", api="none",
        judgment="deterministic-assert",
    )]
    #[test]
    #[ignore]
    fn subst_rows_match_per_row() {
        let _g = crate::model::forward::qwen4moe_prefill::QWEN4MOE_GPU_TEST_LOCK.lock().unwrap_or_else(|e| e.into_inner());
        let r = rig(true, "U4", "subst_rows_match_per_row");
        let (w, k, il) = (&r.weights, r.k, 8usize);
        let moe = &w.layers[il].moe;
        let (mut s2, mut s1, mut s_an) = (r.scratch(), r.scratch(), r.scratch());
        let rows: Vec<(u32, Vec<usize>, Vec<usize>, Vec<f32>)> = (1u32..80)
            .map(|sd| {
                let (t, i, rw) = analyze(&r, w, moe, il, sd, &mut s_an);
                (sd, t, i, rw)
            })
            .collect();
        // First alpha-ok candidate of a row for a miss `e` assuming all its candidates resident.
        let cand_for = |row: &(u32, Vec<usize>, Vec<usize>, Vec<f32>), e: usize| -> Option<usize> {
            let all = vec![true; r.ne];
            let mut res = all;
            res[e] = false;
            expected_sub(&row.2, &row.3, k, e, &res)
        };
        let mut pick = None;
        'scan: for a in &rows {
            for b in &rows {
                if a.0 >= b.0 {
                    continue;
                }
                for &e in a.1.iter().filter(|e| b.1.contains(e)) {
                    let (Some(sa), Some(sb)) = (cand_for(a, e), cand_for(b, e)) else { continue };
                    // The candidates must not be top-8 members of either row (they would be warmed as such).
                    if sa != sb && sa != e && sb != e && !a.1.contains(&sa) && !b.1.contains(&sa) && !a.1.contains(&sb) && !b.1.contains(&sb) {
                        pick = Some((a, b, e, sa, sb));
                        break 'scan;
                    }
                }
            }
        }
        let Some((a, b, e, sa, sb)) = pick else { panic!("U4 no qualifying row pair after {} seeds", rows.len()) };
        // Pre-warm every top-8 expert other than e and each row's candidate; e stays non-resident.
        let warm: Vec<usize> = a.1.iter().chain(b.1.iter()).copied().filter(|&x| x != e).chain([sa, sb]).collect();
        r.warm(il, &warm);
        let res = r.resident(il);
        assert!(!res[e], "U4: e must be non-resident");
        let (xa, xb) = (expected_sub(&a.2, &a.3, k, e, &res), expected_sub(&b.2, &b.3, k, e, &res));
        assert_eq!((xa, xb), (Some(sa), Some(sb)), "U4: first resident candidate per row");
        let x2 = r.upload(&[a.0, b.0]);
        let o2 = r.out(2);
        let d0 = subs();
        moe_offload(moe, w, il, x2.as_ptr(), o2.as_mut_ptr(), 2, &mut s2, "verify").expect("m=2");
        r.gpu.sync();
        assert_eq!(subs() - d0, 2, "U4: smoe_subs delta after m=2");
        let idx = read(&s2.topk_idx, 2 * k);
        for (t, (row, sub)) in [(a, sa), (b, sb)].iter().enumerate() {
            let slot = row.1.iter().position(|&x| x == e).unwrap();
            assert_eq!(idx[t * k + slot] as usize, *sub, "U4: row {t} slot of e holds its own substitute");
        }
        assert!(!r.resident(il)[e], "U4: e still non-resident");
        let got = read(&o2, 2 * r.hidden);
        for (t, row) in [a, b].iter().enumerate() {
            let x1 = r.upload(&[row.0]);
            let o1 = r.out(1);
            moe_offload(moe, w, il, x1.as_ptr(), o1.as_mut_ptr(), 1, &mut s1, "decode").expect("m=1");
            r.gpu.sync();
            assert_eq!(bits(&got[t * r.hidden..(t + 1) * r.hidden]), bits(&read(&o1, r.hidden)), "U4: m=2 row {t} != m=1");
        }

        // R6 forced case: two misses of one row resolve to the same candidate; equals the m=1 run of that row.
        let res0 = r.resident(il);
        let mut forced = None;
        'f: for row in &rows {
            let misses: Vec<usize> = row.1.iter().copied().filter(|&x| !res0[x]).collect();
            if misses.len() < 2 {
                continue;
            }
            let mut res = res0.clone();
            for &c in &row.2[k..] {
                res[c] = true;
            }
            let subs_of: Vec<(usize, usize)> = misses.iter().filter_map(|&m| expected_sub(&row.2, &row.3, k, m, &res).map(|c| (m, c))).collect();
            for i in 0..subs_of.len() {
                for j in i + 1..subs_of.len() {
                    if subs_of[i].1 == subs_of[j].1 {
                        forced = Some((row, subs_of[i].1));
                        break 'f;
                    }
                }
            }
        }
        let (row, c) = forced.expect("U4 no row with two misses sharing one candidate");
        r.warm(il, &row.2[k..]);
        let xf = r.upload(&[row.0, rows[0].0]);
        let of = r.out(2);
        let d1 = subs();
        moe_offload(moe, w, il, xf.as_ptr(), of.as_mut_ptr(), 2, &mut s2, "verify").expect("forced m=2");
        r.gpu.sync();
        assert!(subs() - d1 >= 2, "U4 forced: both misses substitute (candidate {c})");
        let idxf = read(&s2.topk_idx, 2 * k);
        assert!(idxf[..k].iter().filter(|&&v| v as usize == c).count() >= 2, "U4 forced: candidate {c} twice in row 0");
        let x1 = r.upload(&[row.0]);
        let o1 = r.out(1);
        moe_offload(moe, w, il, x1.as_ptr(), o1.as_mut_ptr(), 1, &mut s1, "decode").expect("forced m=1");
        r.gpu.sync();
        assert_eq!(bits(&read(&of, r.hidden)), bits(&read(&o1, r.hidden)), "U4 forced: m=2 row 0 != m=1");
    }

    fn bf16_rne(x: f32) -> f32 {
        let b = x.to_bits();
        f32::from_bits((b.wrapping_add(0x7fff + ((b >> 16) & 1)) >> 16) << 16)
    }

    /// U5 (R3, R4, R19; RT-3, RT-24): the rule fires on the device logits: kernel top-8, logits vs host recompute, and
    /// every changed slot satisfies the alpha rule with a resident substitute from the row's ranks 9..16.
    #[laiath_test_macros::laiath_test(
        wl="ALL", suite="Nightly", tier="T1", status="ignored", needs_gpu="inference",
        model="model-agnostic", feature="moe-ssd-offload", exe="none", api="none",
        judgment="deterministic-assert",
    )]
    #[test]
    #[ignore]
    fn subst_fired_rule_on_device_logits() {
        let _g = crate::model::forward::qwen4moe_prefill::QWEN4MOE_GPU_TEST_LOCK.lock().unwrap_or_else(|e| e.into_inner());
        let r = rig(true, "U5", "subst_fired_rule_on_device_logits");
        let (w, k, ne, hidden) = (&r.weights, r.k, r.ne, r.hidden);
        let thr = expert_host_pool::TABLE_SMOE_MAX_ALPHA;
        let (mut s, mut s_an) = (r.scratch(), r.scratch());
        for (il, want_dtype) in [(0usize, DTYPE_IQ4_XS), (8, DTYPE_Q4_K), (32, DTYPE_Q5_K)] {
            let mut layer = w.load_layer(il, &r.gpu).expect("load layer");
            assert_eq!(layer.moe.gate_exp_dtype, want_dtype);
            ensure_bf16(&r.gpu, &mut layer.moe);
            let moe = &w.layers[il].moe;
            // Host router weights (F32 band: f32; K bands: bf16 weights x bf16(x)).
            let wr: Vec<f32> = if want_dtype == DTYPE_IQ4_XS {
                let mut v = vec![0f32; ne * hidden];
                moe.gate_inp.copy_to_host(&mut v).expect("router d2h");
                v
            } else {
                let mut v = vec![0u16; ne * hidden];
                moe.gate_inp_bf16.as_ref().expect("bf16 router").copy_to_host(&mut v).expect("router d2h");
                v.iter().map(|&u| f32::from_bits((u as u32) << 16)).collect()
            };
            // Rows whose rule would fire when their ranks 9..16 are resident and their top-8 are not.
            let mut qualifying = Vec::new();
            for seed in 1u32..300 {
                let (top8, ids, raw) = analyze(&r, w, moe, il, seed, &mut s_an);
                let mut res = vec![false; ne];
                for &c in &ids[k..] {
                    res[c] = true;
                }
                if top8.iter().any(|&e| expected_sub(&ids, &raw, k, e, &res).is_some()) {
                    qualifying.push(seed);
                    if qualifying.len() == 3 {
                        break;
                    }
                }
            }
            assert!(!qualifying.is_empty(), "U5 no substitution fired: no qualifying row for layer {il}");
            for m in [1usize, qualifying.len().min(3)] {
                let seeds = &qualifying[..m];
                let x = r.upload(seeds);
                // Route alone first; pre-warm each row's ranks 9..16.
                let (flat0, _) = route_only(w, moe, il, x.as_ptr(), m, &mut s_an);
                for t in 0..m {
                    let (_, ids, _) = analyze(&r, w, moe, il, seeds[t], &mut s_an);
                    r.warm(il, &ids[k..]);
                }
                let before = r.resident(il);
                let d0 = subs();
                let o = r.out(m);
                moe_offload(moe, w, il, x.as_ptr(), o.as_mut_ptr(), m, &mut s, "verify").expect("offload");
                r.gpu.sync();
                let delta = subs() - d0;
                let idx: Vec<usize> = read(&s.topk_idx, m * k).iter().map(|&v| v as usize).collect();
                let logits = read(&s.logits, m * ne);
                let mut fired = 0u64;
                for t in 0..m {
                    let lr = &logits[t * ne..(t + 1) * ne];
                    // (i) kernel top-8 under the tie rule equals the route's top-8.
                    let mut order: Vec<usize> = (0..ne).collect();
                    order.sort_by(|&a, &b| lr[b].total_cmp(&lr[a]));
                    assert_eq!(&order[..k], &flat0[t * k..(t + 1) * k], "U5 layer {il} row {t}: logits top-8 != route top-8");
                    // (ii) logits vs host recompute.
                    let xr = r.row(seeds[t]);
                    let xr: Vec<f32> = if want_dtype == DTYPE_IQ4_XS { xr } else { xr.iter().map(|&v| bf16_rne(v)).collect() };
                    for e in 0..ne {
                        let want: f32 = wr[e * hidden..(e + 1) * hidden].iter().zip(&xr).map(|(a, b)| a * b).sum();
                        assert!((lr[e] - want).abs() <= 1e-3 * want.abs().max(1.0), "U5 layer {il} row {t} expert {e}: logit {} vs host {want}", lr[e]);
                    }
                    // (iii) every changed slot follows the rule.
                    let (ids, raw) = smoe_top16(lr, &flat0[t * k..(t + 1) * k]);
                    for j in 0..k {
                        let (wanted, got) = (flat0[t * k + j], idx[t * k + j]);
                        if got == wanted {
                            continue;
                        }
                        fired += 1;
                        assert!(!before[wanted], "U5: wanted {wanted} was resident");
                        let (l_miss, s9) = (lr[wanted], raw[k]);
                        assert!((l_miss - s9).exp() - 1.0 <= thr + 1e-4, "U5: alpha_miss of {wanted} above {thr}");
                        assert!(ids[k..].contains(&got) && before[got], "U5: substitute {got} not a resident rank 9..16 candidate");
                    }
                }
                assert_eq!(delta, fired, "U5 layer {il} m={m}: smoe_subs delta != changed slots");
                if fired == 0 {
                    panic!("U5 no substitution fired layer {il} m={m}");
                }
                println!("U5 layer={il} m={m} fired={fired}");
            }
        }
    }

    // ---- V03: CPU split vs GPU-only (one process per runtime config: the CPU runtime is a process-wide OnceLock) ----

    use crate::model::cpu_expert::{verify_bound, CpuMode, REASON_JOIN_TIMEOUT};

    /// Per-call verify cap on a_over_g: `verify_bound(50) = 0.34 < 1`, so a dropped combine (rel ~ 1) fails.
    const AOG_CAP: f64 = 50.0;
    const V03_HOST_MB: usize = 600;
    const V03_POOL_FRACTION: f64 = 0.005;

    /// Prints the `CPU_RT` line first; `Some(rt)` only for a stream runtime, else the `SKIP:` line (no row ran).
    fn stream_rt_or_skip(test: &str) -> Option<&'static crate::model::cpu_expert::CpuRt> {
        match crate::model::cpu_expert::rt() {
            Some(rt) => {
                let mode = match rt.mode() {
                    CpuMode::Stream => "stream",
                    CpuMode::Table => "table",
                };
                println!("CPU_RT mode={mode} numerics={} test={test}", rt.numerics.as_str());
                if rt.mode() == CpuMode::Stream {
                    return Some(rt);
                }
                println!("SKIP: {test}: CPU runtime mode={mode}, a stream runtime is required");
            }
            None => {
                println!("CPU_RT mode=none numerics=na test={test}");
                println!("SKIP: {test}: no CPU runtime on this boot (LAIATH_MOE_CPU_EXPERTS unset, AVX-VNNI missing or init off)");
            }
        }
        None
    }

    /// `rel` / `a_over_g` as `cpu_expert::verify_rel` (cpu_expert.rs:1036) over f32 buffers: `rel = ||(a1 - a0) - g|| /
    /// ||g||`, `a_over_g = max(||a0||, ||a1||) / ||g||`; `None` when `||g|| == 0`.
    fn verify_rel_f32(a0: &[f32], a1: &[f32], g: &[f32]) -> Option<(f64, f64)> {
        let (mut num, mut gg, mut n0, mut n1) = (0f64, 0f64, 0f64, 0f64);
        for i in 0..a0.len().min(a1.len()).min(g.len()) {
            let (x0, x1, gv) = (a0[i] as f64, a1[i] as f64, g[i] as f64);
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

    /// Positive control for `verify_rel_f32`: the combine with one CPU slot dropped is `a1d = a1 - c` (`c` = that slot's
    /// contribution at its true router weight). Returns `(rel, aog, ratio)` of the metric on `(a0, a1d, g)` and
    /// `ratio = ||c|| / ||g||`; `None` when `||g|| == 0`.
    fn drop_slot_rel(a0: &[f32], a1: &[f32], c: &[f32], g: &[f32]) -> Option<(f64, f64, f64)> {
        let a1d: Vec<f32> = a1.iter().zip(c).map(|(a, d)| a - d).collect();
        let (rel, aog) = verify_rel_f32(a0, &a1d, g)?;
        let norm = |v: &[f32]| v.iter().map(|&x| (x as f64) * (x as f64)).sum::<f64>().sqrt();
        Some((rel, aog, norm(c) / norm(g)))
    }

    /// The expert in `cpu_experts` with the smallest router logit (softmax and the top-k renormalisation are monotonic in
    /// the logit, so it is the CPU slot with the smallest router weight); `None` when `cpu_experts` is empty.
    fn min_weight_slot(cpu_experts: &[usize], logits: &[f32]) -> Option<usize> {
        cpu_experts.iter().copied().min_by(|&a, &b| logits[a].total_cmp(&logits[b]))
    }

    fn fnv1a(b: &[u8]) -> u64 {
        b.iter().fold(0xcbf2_9ce4_8422_2325u64, |h, &x| (h ^ x as u64).wrapping_mul(0x0000_0100_0000_01b3))
    }

    /// One `m`-row call of layer `il` on the rows at `x` through `moe_offload_split`: (output `m * hidden`, what the call did).
    fn split_call(r: &Rig, s: &mut Qwen4MoeMoeScratch, il: usize, x: &DeviceBuffer<f32>, m: usize, opts: SplitOpts) -> (Vec<f32>, SplitInfo) {
        let o = r.out(m);
        let phase = if m == 1 { "decode" } else { "verify" };
        let info = moe_offload_split(&r.weights.layers[il].moe, &r.weights, il, x.as_ptr(), o.as_mut_ptr(), m, s, phase, opts)
            .expect("moe_offload_split");
        r.gpu.sync();
        (read(&o, m * r.hidden), info)
    }

    fn pins(r: &Rig) -> usize {
        r.weights.with_decode_ssd_pool(|p| Ok(p.cpu_pin_count())).expect("cpu_pin_count")
    }

    /// Q4_K-band layer whose experts refill the VRAM tier between calls; not one of the checked layers 8, 20, 31.
    const V03_FILLER_LAYER: usize = 15;

    /// Demote every VRAM-resident expert of layer `il` to the host tier (a CPU slot is a host-resident key that is not in
    /// VRAM, `fetch_split_for_cpu`): passes over `vram_slots + k` distinct filler keys, one batch per fetch, until no key
    /// of `il` is VRAM-resident (at most 16 passes; whatever stays resident is served by the GPU and the call may not count).
    fn demote_layer_to_host(r: &Rig, il: usize) {
        let vram_slots = (((r.weights.n_layers * r.weights.n_experts) as f64 * V03_POOL_FRACTION).floor() as usize).max(16);
        let n = (vram_slots + r.k).min(r.ne);
        r.weights
            .with_decode_ssd_pool(|p| {
                for _ in 0..16 {
                    if !(0..r.ne).any(|e| p.contains(il, e)) {
                        break;
                    }
                    for e in 0..n {
                        p.begin_batch();
                        p.get_or_fetch_all(V03_FILLER_LAYER, e)?;
                    }
                }
                Ok(())
            })
            .expect("filler pass");
    }

    const SPLIT_ON: SplitOpts = SplitOpts { split: true, combine: true };
    const SPLIT_NOCOMBINE: SplitOpts = SplitOpts { split: true, combine: false };
    const SPLIT_OFF: SplitOpts = SplitOpts { split: false, combine: false };

    /// V03 / R2 R3 R4 R5 R6 R7: split vs GPU-only per layer with the shipped verify metric (int8 and f32 invocations),
    /// ineligible bands untouched, and (int8 only) the D4 demotion phase.
    #[laiath_test_macros::laiath_test(
        wl="ALL", suite="Nightly", tier="T1", status="ignored", needs_gpu="inference",
        model="model-agnostic", feature="cpu-expert", exe="none", api="none",
        judgment="deterministic-assert",
    )]
    #[test]
    #[ignore]
    fn cpu_split_matches_gpu_only_q4k() {
        let test = "cpu_split_matches_gpu_only_q4k";
        let _g = crate::model::forward::qwen4moe_prefill::QWEN4MOE_GPU_TEST_LOCK.lock().unwrap_or_else(|e| e.into_inner());
        let r = rig_tiered(V03_HOST_MB, V03_POOL_FRACTION);
        let Some(rt) = stream_rt_or_skip(test) else { return };
        let numerics = rt.numerics;
        let mut s = r.scratch();

        // Layers 8, 20, 31 (Q4_K band, CPU-eligible): a0 split without combine, a1 with, ref = GPU-only.
        let (mut calls_min, mut rel_max, mut aog_max, mut excluded) = (usize::MAX, 0f64, 0f64, 0usize);
        let (mut real_min, mut detected_min, mut skipped_total) = (usize::MAX, usize::MAX, 0usize);
        let (mut rel_drop_min, mut ratio_min) = (f64::MAX, f64::MAX);
        for il in [8usize, 20, 31] {
            assert_eq!(Band::of(r.weights.layers[il].moe.gate_exp_dtype), Some(Band::Q4k), "layer {il} band");
            let (mut counted, mut tried) = (0usize, 0u32);
            let (mut real, mut detected, mut skipped) = (0usize, 0usize, 0usize);
            while counted < 8 && tried < 512 {
                tried += 1;
                let x = r.upload(&[tried + 1000 * il as u32]);
                // The GPU-only reference first (it loads the row's top-8 into VRAM), then demote them to the host tier
                // so the split calls find host-resident keys; the cold pool alone gives none (V03-20261216T112251Z).
                let (rf, _) = split_call(&r, &mut s, il, &x, 1, SPLIT_OFF);
                demote_layer_to_host(&r, il);
                let (a0, i0) = split_call(&r, &mut s, il, &x, 1, SPLIT_NOCOMBINE);
                let (a1, i1) = split_call(&r, &mut s, il, &x, 1, SPLIT_ON);
                if i0.cpu.is_empty() || i0.cpu != i1.cpu || i0.cpu_experts != i1.cpu_experts {
                    continue;
                }
                let g: Vec<f32> = rf.iter().zip(&a0).map(|(a, b)| a - b).collect();
                let Some((rel, aog)) = verify_rel_f32(&a0, &a1, &g) else { continue };
                if aog > AOG_CAP {
                    excluded += 1;
                    continue;
                }
                assert!(
                    rel <= verify_bound(aog),
                    "layer {il} seed {tried}: rel {rel} > verify_bound({aog}) = {} ({} CPU slots)", verify_bound(aog), i0.cpu.len()
                );
                counted += 1;
                rel_max = rel_max.max(rel);
                aog_max = aog_max.max(aog);

                // DROP_CONTROL: drop the minimum-router-weight CPU slot (a real slot, its true weight) from the combine.
                if i0.cpu.len() >= 2 {
                    let (_, logits) = route_only(&r.weights, &r.weights.layers[il].moe, il, x.as_ptr(), 1, &mut s);
                    let Some(e_j) = min_weight_slot(&i0.cpu_experts, &logits) else { continue };
                    r.weights
                        .with_decode_ssd_pool(|p| {
                            p.begin_batch();
                            p.get_or_fetch_all(il, e_j)?;
                            Ok(())
                        })
                        .expect("fetch dropped slot");
                    let (a0j, i0j) = split_call(&r, &mut s, il, &x, 1, SPLIT_NOCOMBINE);
                    let mut want = i0.cpu_experts.clone();
                    want.retain(|&e| e != e_j);
                    let (mut got, mut want_s) = (i0j.cpu_experts.clone(), want);
                    got.sort_unstable();
                    want_s.sort_unstable();
                    if got != want_s {
                        skipped += 1;
                        continue;
                    }
                    let c: Vec<f32> = a0j.iter().zip(&a0).map(|(b, a)| b - a).collect();
                    let Some((rel_d, aog_d, ratio)) = drop_slot_rel(&a0, &a1, &c, &g) else { continue };
                    real += 1;
                    if aog_d <= AOG_CAP && rel_d > verify_bound(aog_d) {
                        detected += 1;
                    }
                    rel_drop_min = rel_drop_min.min(rel_d);
                    ratio_min = ratio_min.min(ratio);
                }
            }
            assert!(counted >= 8, "layer {il}: only {counted} counted calls in {tried} rows (excluded so far {excluded})");
            calls_min = calls_min.min(counted);
            assert_eq!(pins(&r), 0, "layer {il}: CPU pins left after the calls");
            assert!(real >= 1 && detected >= 1, "layer {il}: DROP_CONTROL detected {detected} of {real}, skipped {skipped}");
            real_min = real_min.min(real);
            detected_min = detected_min.min(detected);
            skipped_total += skipped;
        }
        println!(
            "CPU_SPLIT_LAYERS numerics={} checked=3 calls_min={calls_min} rel_max={rel_max:.5} aog_max={aog_max:.3} aog_cap=50 excluded={excluded} fails=0",
            numerics.as_str()
        );
        println!(
            "DROP_CONTROL numerics={} layers=3 slot=min_weight real_calls_min={real_min} detected_min={detected_min} skipped={skipped_total} rel_drop_min={rel_drop_min:.5} ratio_min={ratio_min:.5}",
            numerics.as_str()
        );

        // Layers 0 (IQ4_XS) and 32 (Q5_K gate/up): no CPU slot; split-on and the production arm equal the reference.
        let mut cpu_slots = 0usize;
        for il in [0usize, 32] {
            for seed in 1u32..=4 {
                let x = r.upload(&[seed]);
                let (rf, _) = split_call(&r, &mut s, il, &x, 1, SPLIT_OFF);
                let (sp, info) = split_call(&r, &mut s, il, &x, 1, SPLIT_ON);
                cpu_slots += info.cpu.len();
                assert_eq!(bits(&sp), bits(&rf), "layer {il} seed {seed}: split-on != reference");
                let o = r.out(1);
                moe_offload(&r.weights.layers[il].moe, &r.weights, il, x.as_ptr(), o.as_mut_ptr(), 1, &mut s, "decode").expect("production arm");
                r.gpu.sync();
                assert_eq!(bits(&read(&o, r.hidden)), bits(&rf), "layer {il} seed {seed}: production arm != reference");
            }
        }
        assert_eq!(cpu_slots, 0, "layers 0 and 32 opened CPU slots");
        println!("CPU_SPLIT_BANDS layers=0,32 cpu_slots=0 bitequal=1");

        // D4 phase (int8 only): a full host tier is refilled by pass-2 demotions while CPU slots are pinned.
        if matches!(numerics, crate::model::cpu_expert::CpuNumerics::Int8) {
            d4_phase(&r, &mut s);
        }
    }

    /// `split_call` plus the rejected-row state check (D): no CPU pin and an idle CPU runtime after every call.
    #[allow(clippy::too_many_arguments)]
    fn rows_call(
        r: &Rig, rt: &crate::model::cpu_expert::CpuRt, calls: &mut usize, s: &mut Qwen4MoeMoeScratch, il: usize,
        x: &DeviceBuffer<f32>, m: usize, opts: SplitOpts,
    ) -> (Vec<f32>, SplitInfo) {
        let out = split_call(r, s, il, x, m, opts);
        *calls += 1;
        assert_eq!(pins(r), 0, "layer {il} m={m} call {}: CPU pins left", *calls);
        assert!(rt.cpu.idle(), "layer {il} m={m} call {}: CPU runtime not idle after the call", *calls);
        out
    }

    /// Sorted CPU expert ids of row `t` in a call (`SplitInfo.cpu` holds flat indices, row = index / k).
    fn row_cpu_experts(info: &SplitInfo, t: usize, k: usize) -> Vec<usize> {
        let mut v: Vec<usize> = info.cpu.iter().zip(&info.cpu_experts).filter(|p| *p.0 / k == t).map(|p| *p.1).collect();
        v.sort_unstable();
        v
    }

    /// True when one expert id is in the CPU entries of at least two distinct rows.
    fn has_shared_cpu_expert(info: &SplitInfo, k: usize) -> bool {
        let mut rows_of: std::collections::HashMap<usize, std::collections::BTreeSet<usize>> = std::collections::HashMap::new();
        for (&i, &e) in info.cpu.iter().zip(&info.cpu_experts) {
            rows_of.entry(e).or_default().insert(i / k);
        }
        rows_of.values().any(|rows| rows.len() >= 2)
    }

    /// V34 / RH2 RH3 (round H): hotness gate N = 2 on the real pool. Per layer, in this order: GPU-only reference,
    /// demote the layer to the host tier, a0 pre-call without combine (its CPU keys reach count 1), a GPU-only
    /// re-reference (closes the episodes, count 0) and a second demotion, call 1 (CPU-served, count 1; judged by the
    /// shipped verify metric against g = rf - a0), call 2 on the same row (every CPU key of call
    /// 1 is promoted by the gate, no CPU entry, output bit-equal to the reference, `gate_promotions` grows by exactly
    /// the number of call-1 CPU keys); then one m = 3 call of one row repeated (one decision per distinct key).
    #[laiath_test_macros::laiath_test(
        wl="ALL", suite="Nightly", tier="T1", status="ignored", needs_gpu="inference",
        model="model-agnostic", feature="cpu-expert", exe="none", api="none",
        judgment="deterministic-assert",
    )]
    #[test]
    #[ignore]
    fn cpu_split_hot_gate_q4k() {
        let test = "cpu_split_hot_gate_q4k";
        let _g = crate::model::forward::qwen4moe_prefill::QWEN4MOE_GPU_TEST_LOCK.lock().unwrap_or_else(|e| e.into_inner());
        let r = rig_tiered(V03_HOST_MB, V03_POOL_FRACTION);
        let Some(rt) = stream_rt_or_skip(test) else { return };
        let mut s = r.scratch();
        let mut calls = 0usize;
        const TRIES: u32 = 256;
        r.weights
            .with_decode_ssd_pool(|p| {
                p.set_promote_after(Some(2));
                Ok(())
            })
            .expect("set_promote_after");
        let gate_promotions = |r: &Rig| r.weights.with_decode_ssd_pool(|p| Ok(p.gate_promotions())).expect("gate_promotions");
        let host_only = |r: &Rig, il: usize, e: usize| {
            r.weights.with_decode_ssd_pool(|p| Ok(p.host_slot_ptr((il, e)).is_some() && !p.contains(il, e))).expect("host_only")
        };
        let (mut promoted_calls_min, mut cpu_calls_checked) = (usize::MAX, 0usize);
        let (mut rel_max, mut aog_max, mut excluded, mut mismatched) = (0f64, 0f64, 0usize, 0usize);
        for il in [8usize, 20, 31] {
            assert_eq!(Band::of(r.weights.layers[il].moe.gate_exp_dtype), Some(Band::Q4k), "layer {il} band");
            let (mut promoted, mut tried) = (0usize, 0u32);
            while promoted < 2 && tried < TRIES {
                tried += 1;
                let x = r.upload(&[tried + 1000 * il as u32 + 60_000]);
                // (1) reference, (2) demote, (3) host-resident keys of x's top-k
                let (rf, _) = rows_call(&r, rt, &mut calls, &mut s, il, &x, 1, SPLIT_OFF);
                demote_layer_to_host(&r, il);
                let (topk, _) = route_only(&r.weights, &r.weights.layers[il].moe, il, x.as_ptr(), 1, &mut s);
                if topk.iter().filter(|&&e| host_only(&r, il, e)).count() < 2 {
                    continue;
                }
                // (3a) a0 pre-call without combine (advances use_count of its CPU keys to 1)
                let (a0, i0) = rows_call(&r, rt, &mut calls, &mut s, il, &x, 1, SPLIT_NOCOMBINE);
                let mut c0 = i0.cpu_experts.clone();
                c0.sort_unstable();
                c0.dedup();
                // (3b) re-reference (VRAM insert closes each episode, count -> 0), then demote again
                rows_call(&r, rt, &mut calls, &mut s, il, &x, 1, SPLIT_OFF);
                demote_layer_to_host(&r, il);
                for &e in &c0 {
                    let h = r.weights.with_decode_ssd_pool(|p| Ok(p.hot_count((il, e)))).unwrap();
                    assert_eq!(h, 0, "layer {il} seed {tried}: key {e} hot_count {h} after the re-reference");
                }
                let (topk, _) = route_only(&r.weights, &r.weights.layers[il].moe, il, x.as_ptr(), 1, &mut s);
                if topk.iter().filter(|&&e| host_only(&r, il, e)).count() < 2 {
                    continue;
                }
                // (4) call 1: CPU-served keys
                let (a1, i1) = rows_call(&r, rt, &mut calls, &mut s, il, &x, 1, SPLIT_ON);
                let mut c1 = i1.cpu_experts.clone();
                c1.sort_unstable();
                c1.dedup();
                assert!(!c1.is_empty(), "layer {il} seed {tried}: call 1 had no CPU key");
                // Shipped verify metric (as V03): rel = ||(a1 - a0) - g|| / ||g||, g = rf - a0, same CPU set as a0.
                if !i0.cpu.is_empty() && i0.cpu == i1.cpu && i0.cpu_experts == i1.cpu_experts {
                    let g: Vec<f32> = rf.iter().zip(&a0).map(|(a, b)| a - b).collect();
                    if let Some((rel, aog)) = verify_rel_f32(&a0, &a1, &g) {
                        if aog > AOG_CAP {
                            excluded += 1;
                        } else {
                            assert!(
                                rel <= verify_bound(aog),
                                "layer {il} seed {tried}: CPU-branch rel {rel} > verify_bound({aog}) = {} ({} CPU slots)",
                                verify_bound(aog), i0.cpu.len()
                            );
                            cpu_calls_checked += 1;
                            rel_max = rel_max.max(rel);
                            aog_max = aog_max.max(aog);
                        }
                    }
                } else {
                    mismatched += 1;
                }
                let g0 = gate_promotions(&r);
                // (5) call 2, nothing in between
                let (a2, i2) = rows_call(&r, rt, &mut calls, &mut s, il, &x, 1, SPLIT_ON);
                let gd = gate_promotions(&r) - g0;
                for &e in &c1 {
                    assert!(r.weights.with_decode_ssd_pool(|p| Ok(p.contains(il, e))).unwrap(), "layer {il} seed {tried}: key {e} not promoted");
                }
                assert!(i2.cpu.is_empty(), "layer {il} seed {tried}: call 2 still has {} CPU entries", i2.cpu.len());
                assert_eq!(bits(&a2), bits(&rf), "layer {il} seed {tried}: promoted call != reference");
                assert_eq!(gd as usize, c1.len(), "layer {il} seed {tried}: gate_promotions delta");
                promoted += 1;
            }
            assert!(promoted >= 1, "layer {il}: no promoted call in {tried} rows");
            promoted_calls_min = promoted_calls_min.min(promoted);
        }

        // One decision per distinct key per call: one row repeated 3 times (identical top-k).
        let il = 8usize;
        let mut one_decision = false;
        for tried in 1..=TRIES {
            let sd = tried + 70_000;
            let x = r.upload(&[sd, sd, sd]);
            rows_call(&r, rt, &mut calls, &mut s, il, &x, 3, SPLIT_OFF);
            demote_layer_to_host(&r, il);
            let (topk, _) = route_only(&r.weights, &r.weights.layers[il].moe, il, x.as_ptr(), 3, &mut s);
            let Some(&e) = topk.iter().find(|&&e| host_only(&r, il, e)) else { continue };
            let h0 = r.weights.with_decode_ssd_pool(|p| Ok(p.hot_count((il, e)))).unwrap();
            let (_, info) = rows_call(&r, rt, &mut calls, &mut s, il, &x, 3, SPLIT_ON);
            let in_rows = info.cpu_experts.iter().filter(|&&c| c == e).count();
            assert_eq!(in_rows, 3, "key {e} not CPU-served in all 3 rows");
            let h1 = r.weights.with_decode_ssd_pool(|p| Ok(p.hot_count((il, e)))).unwrap();
            assert_eq!(h1, h0 + 1, "key {e}: hot_count advanced {h0} -> {h1}, not by one decision");
            one_decision = true;
            break;
        }
        assert!(one_decision, "no one-decision row found in {TRIES} seeds");
        assert_eq!(pins(&r), 0);
        assert!(rt.cpu.idle());
        assert!(cpu_calls_checked >= 1, "no call-1 CPU branch was checked with the shipped metric (excluded={excluded} mismatched={mismatched})");
        println!("HOT_GATE_CPU_METRIC rel_max={rel_max:.5} aog_max={aog_max:.3} aog_cap=50 excluded={excluded} mismatched={mismatched}");
        println!(
            "HOT_GATE_ROWS promote_after=2 layers=3 promoted_calls_min={promoted_calls_min} promoted_bitequal=1 gate_promotions_delta_ok=1 cpu_calls_checked={cpu_calls_checked} cpu_rel_fails=0 one_decision=1 pins_after=0 idle_after=1"
        );
    }

    /// V20 / R9 R7 R10 (S2): the CPU split over `m` = 2..=5 rows (MTP verify) per layer: shipped metric, per-row equality
    /// with the m = 1 call, DROP_CONTROL at m = 3, rejected-row state, production gate; shared-expert rows and the
    /// m > 1 fallback (L2-RT RT-81, RT-87).
    #[laiath_test_macros::laiath_test(
        wl="ALL", suite="Nightly", tier="T1", status="ignored", needs_gpu="inference",
        model="model-agnostic", feature="cpu-expert", exe="none", api="none",
        judgment="deterministic-assert",
    )]
    #[test]
    #[ignore]
    fn cpu_split_verify_rows_q4k() {
        let test = "cpu_split_verify_rows_q4k";
        let _g = crate::model::forward::qwen4moe_prefill::QWEN4MOE_GPU_TEST_LOCK.lock().unwrap_or_else(|e| e.into_inner());
        let r = rig_tiered(V03_HOST_MB, V03_POOL_FRACTION);
        let Some(rt) = stream_rt_or_skip(test) else { return };
        let numerics = rt.numerics;
        let k = r.k;
        let mut s = r.scratch();
        let mut calls = 0usize;
        const TRIES: u32 = 256;
        // Rows of one call: `seed*10 + t` (distinct rows), or an explicit seed list.
        let rows = |seed: u32, m: usize| -> Vec<u32> { (0..m as u32).map(|t| seed * 10 + t).collect() };

        // (a) shipped metric per m-row call.
        let (mut calls_min, mut rel_max, mut aog_max, mut excluded) = (usize::MAX, 0f64, 0f64, 0usize);
        for il in [8usize, 20, 31] {
            assert_eq!(Band::of(r.weights.layers[il].moe.gate_exp_dtype), Some(Band::Q4k), "layer {il} band");
            for m in 2usize..=5 {
                let (mut counted, mut tried) = (0usize, 0u32);
                while counted < 2 && tried < TRIES {
                    tried += 1;
                    let x = r.upload(&rows(tried + 1000 * il as u32 + 20_000 * m as u32, m));
                    let (rf, _) = rows_call(&r, rt, &mut calls, &mut s, il, &x, m, SPLIT_OFF);
                    demote_layer_to_host(&r, il);
                    let (a0, i0) = rows_call(&r, rt, &mut calls, &mut s, il, &x, m, SPLIT_NOCOMBINE);
                    let (a1, i1) = rows_call(&r, rt, &mut calls, &mut s, il, &x, m, SPLIT_ON);
                    if i0.cpu.is_empty() || i0.cpu != i1.cpu || i0.cpu_experts != i1.cpu_experts {
                        continue;
                    }
                    let g: Vec<f32> = rf.iter().zip(&a0).map(|(a, b)| a - b).collect();
                    let Some((rel, aog)) = verify_rel_f32(&a0, &a1, &g) else { continue };
                    if aog > AOG_CAP {
                        excluded += 1;
                        continue;
                    }
                    assert!(
                        rel <= verify_bound(aog),
                        "layer {il} m={m} seed {tried}: rel {rel} > verify_bound({aog}) = {} ({} CPU slots)", verify_bound(aog), i0.cpu.len()
                    );
                    counted += 1;
                    rel_max = rel_max.max(rel);
                    aog_max = aog_max.max(aog);
                }
                assert!(counted >= 2, "layer {il} m={m}: only {counted} counted calls in {tried} tries (excluded so far {excluded})");
                calls_min = calls_min.min(counted);
            }
        }
        println!(
            "CPU_ROWS numerics={} layers=3 ms=2,3,4,5 calls_min={calls_min} rel_max={rel_max:.5} aog_max={aog_max:.3} aog_cap=50 excluded={excluded} fails=0",
            numerics.as_str()
        );

        // (b) per-row equality of an m-row call with the m = 1 call on the same row.
        let (mut counted_min, mut cpu_rows_min, mut set_skipped_total) = (usize::MAX, usize::MAX, 0usize);
        for il in [8usize, 20, 31] {
            for m in 2usize..=5 {
                let (mut counted, mut cpu_rows, mut tried) = (0usize, 0usize, 0u32);
                while cpu_rows < 1 && tried < TRIES {
                    tried += 1;
                    let seeds = rows(tried + 1000 * il as u32 + 30_000 * m as u32, m);
                    let x = r.upload(&seeds);
                    demote_layer_to_host(&r, il);
                    // Settling call: its misses fill VRAM, so the calls below have no miss and no demotion.
                    rows_call(&r, rt, &mut calls, &mut s, il, &x, m, SPLIT_ON);
                    let (b, ib) = rows_call(&r, rt, &mut calls, &mut s, il, &x, m, SPLIT_ON);
                    for t in 0..m {
                        let xt = r.upload(&[seeds[t]]);
                        let (c, ic) = rows_call(&r, rt, &mut calls, &mut s, il, &xt, 1, SPLIT_ON);
                        let mut c_set = ic.cpu_experts.clone();
                        c_set.sort_unstable();
                        if c_set != row_cpu_experts(&ib, t, k) {
                            set_skipped_total += 1;
                            continue;
                        }
                        counted += 1;
                        if !c_set.is_empty() {
                            cpu_rows += 1;
                        }
                        assert_eq!(
                            bits(&b[t * r.hidden..(t + 1) * r.hidden]), bits(&c),
                            "layer {il} m={m} row {t}: m-row output != m = 1 output ({} CPU experts)", c_set.len()
                        );
                    }
                }
                assert!(cpu_rows >= 1, "layer {il} m={m}: no counted row with a CPU slot in {tried} tries");
                counted_min = counted_min.min(counted);
                cpu_rows_min = cpu_rows_min.min(cpu_rows);
            }
        }
        println!(
            "ROWS_MATCH numerics={} pairs=12 counted_min={counted_min} cpu_rows_min={cpu_rows_min} mismatched=0 set_skipped={set_skipped_total}",
            numerics.as_str()
        );

        // (c) DROP_CONTROL at m = 3: drop the CPU expert of the CPU entry with the smallest router weight.
        let (mut real_min, mut detected_min) = (usize::MAX, usize::MAX);
        for il in [8usize, 20, 31] {
            let m = 3usize;
            let (mut real, mut detected, mut tried) = (0usize, 0usize, 0u32);
            while detected < 1 && tried < TRIES {
                tried += 1;
                let x = r.upload(&rows(tried + 1000 * il as u32 + 40_000, m));
                let (rf, _) = rows_call(&r, rt, &mut calls, &mut s, il, &x, m, SPLIT_OFF);
                demote_layer_to_host(&r, il);
                let (a0, i0) = rows_call(&r, rt, &mut calls, &mut s, il, &x, m, SPLIT_NOCOMBINE);
                let (a1, i1) = rows_call(&r, rt, &mut calls, &mut s, il, &x, m, SPLIT_ON);
                if i0.cpu.is_empty() || i0.cpu != i1.cpu || i0.cpu_experts != i1.cpu_experts {
                    continue;
                }
                let mut distinct = i0.cpu_experts.clone();
                distinct.sort_unstable();
                distinct.dedup();
                if distinct.len() < 2 {
                    continue;
                }
                let g: Vec<f32> = rf.iter().zip(&a0).map(|(a, b)| a - b).collect();
                let Some((rel, aog)) = verify_rel_f32(&a0, &a1, &g) else { continue };
                if aog > AOG_CAP || rel > verify_bound(aog) {
                    continue;
                }
                // Minimum top-k router WEIGHT over the CPU entries (flat index i -> wgt[i]); logits of different rows
                // are not on one softmax scale.
                route_only(&r.weights, &r.weights.layers[il].moe, il, x.as_ptr(), m, &mut s);
                let mut wgt = vec![0f32; m * k];
                s.topk_wgt.copy_to_host(&mut wgt).expect("topk_wgt d2h");
                let e_j = i0
                    .cpu
                    .iter()
                    .zip(&i0.cpu_experts)
                    .min_by(|a, b| wgt[*a.0].total_cmp(&wgt[*b.0]))
                    .map(|p| *p.1)
                    .expect("non-empty CPU set");
                r.weights
                    .with_decode_ssd_pool(|p| {
                        p.begin_batch();
                        p.get_or_fetch_all(il, e_j)?;
                        Ok(())
                    })
                    .expect("fetch dropped expert");
                let (a0j, i0j) = rows_call(&r, rt, &mut calls, &mut s, il, &x, m, SPLIT_NOCOMBINE);
                let mut want = i0.cpu_experts.clone();
                want.retain(|&e| e != e_j);
                let mut got = i0j.cpu_experts.clone();
                got.sort_unstable();
                want.sort_unstable();
                if got != want {
                    continue;
                }
                let c: Vec<f32> = a0j.iter().zip(&a0).map(|(b, a)| b - a).collect();
                let Some((rel_d, aog_d, _)) = drop_slot_rel(&a0, &a1, &c, &g) else { continue };
                real += 1;
                if aog_d <= AOG_CAP && rel_d > verify_bound(aog_d) {
                    detected += 1;
                }
            }
            assert!(real >= 1 && detected >= 1, "layer {il}: DROP_CONTROL at m=3 detected {detected} of {real} in {tried} tries");
            real_min = real_min.min(real);
            detected_min = detected_min.min(detected);
        }
        println!(
            "DROP_CONTROL_ROWS numerics={} m=3 layers=3 real_calls_min={real_min} detected_min={detected_min}",
            numerics.as_str()
        );

        // (f) shared-expert rows: all rows one seed, and rows 0 / m-1 equal with the rest distinct.
        let (mut shared_min, mut mismatched, mut compared_min) = (usize::MAX, 0usize, usize::MAX);
        for il in [8usize, 20, 31] {
            for m in 2usize..=5 {
                let (mut shared, mut tried, mut compared) = (0usize, 0u32, 0usize);
                // A pair needs a shared-CPU-expert call AND >= 1 compared row, in that same search.
                while (shared < 1 || compared < 1) && tried < TRIES {
                    tried += 1;
                    let sd = tried + 1000 * il as u32 + 50_000 * m as u32;
                    let same: Vec<u32> = vec![sd; m];
                    let mut mixed: Vec<u32> = (0..m as u32).map(|t| sd + 100 + t).collect();
                    mixed[0] = sd;
                    mixed[m - 1] = sd;
                    let (x_same, x_mixed, x0) = (r.upload(&same), r.upload(&mixed), r.upload(&[sd]));
                    demote_layer_to_host(&r, il);
                    rows_call(&r, rt, &mut calls, &mut s, il, &x_mixed, m, SPLIT_ON); // settling
                    let (c0, ic0) = rows_call(&r, rt, &mut calls, &mut s, il, &x0, 1, SPLIT_ON);
                    let mut c0_set = ic0.cpu_experts.clone();
                    c0_set.sort_unstable();
                    for (x, seeds) in [(&x_same, &same), (&x_mixed, &mixed)] {
                        let (b, ib) = rows_call(&r, rt, &mut calls, &mut s, il, x, m, SPLIT_ON);
                        if has_shared_cpu_expert(&ib, k) {
                            shared += 1;
                        }
                        for t in 0..m {
                            if seeds[t] != sd || row_cpu_experts(&ib, t, k) != c0_set {
                                continue;
                            }
                            compared += 1;
                            if bits(&b[t * r.hidden..(t + 1) * r.hidden]) != bits(&c0) {
                                mismatched += 1;
                            }
                        }
                    }
                }
                assert!(shared >= 1, "layer {il} m={m}: no shared-CPU-expert call in {tried} tries");
                assert!(compared >= 1, "layer {il} m={m}: no compared row in {tried} tries");
                assert_eq!(mismatched, 0, "layer {il} m={m}: a duplicate row differs from the m = 1 call");
                shared_min = shared_min.min(shared);
                compared_min = compared_min.min(compared);
            }
        }
        println!(
            "ROWS_SHARED numerics={} pairs=12 shared_cpu_calls_min={shared_min} mismatched=0 compared_min={compared_min}",
            numerics.as_str()
        );

        // (e) production gate: layer 20 at m = 3 opens a window; layers 0 and 32 stay GPU-only and bit-equal.
        let mut production_windows = 0u64;
        let mut tried = 0u32;
        while production_windows < 1 && tried < TRIES {
            tried += 1;
            let x = r.upload(&rows(tried + 60_000, 3));
            rows_call(&r, rt, &mut calls, &mut s, 20, &x, 3, SPLIT_OFF);
            demote_layer_to_host(&r, 20);
            let w0 = rt.cpu.snapshot().windows;
            let o = r.out(3);
            moe_offload(&r.weights.layers[20].moe, &r.weights, 20, x.as_ptr(), o.as_mut_ptr(), 3, &mut s, "verify").expect("production arm");
            r.gpu.sync();
            production_windows += rt.cpu.snapshot().windows - w0;
            assert_eq!(pins(&r), 0, "production call left CPU pins");
            assert!(rt.cpu.idle(), "production call left the CPU runtime busy");
        }
        assert!(production_windows >= 1, "production moe_offload at m=3 opened no window in {tried} tries");
        let mut cpu_slots = 0usize;
        for il in [0usize, 32] {
            for seed in 1u32..=4 {
                let x = r.upload(&rows(seed, 3));
                let (rf, _) = rows_call(&r, rt, &mut calls, &mut s, il, &x, 3, SPLIT_OFF);
                let (sp, info) = rows_call(&r, rt, &mut calls, &mut s, il, &x, 3, SPLIT_ON);
                cpu_slots += info.cpu.len();
                assert_eq!(bits(&sp), bits(&rf), "layer {il} seed {seed}: split-on != reference at m=3");
                let o = r.out(3);
                moe_offload(&r.weights.layers[il].moe, &r.weights, il, x.as_ptr(), o.as_mut_ptr(), 3, &mut s, "verify").expect("production arm");
                r.gpu.sync();
                assert_eq!(bits(&read(&o, 3 * r.hidden)), bits(&rf), "layer {il} seed {seed}: production arm != reference at m=3");
            }
        }
        assert_eq!(cpu_slots, 0, "layers 0 and 32 opened CPU slots at m=3");
        println!("ROWS_GATE layer=20 m=3 production_windows={production_windows} bands_0_32_bitequal=1 cpu_slots_0_32=0");

        // (g) m > 1 fallback: a held window makes begin_window_host return Ok(None) on a call with a shared CPU expert
        // (armed with no work submitted, so it never lands and the runtime stays busy until it is cancelled).
        {
            let (il, m) = (20usize, 3usize);
            let moe = &r.weights.layers[il].moe;
            let mut s_an = r.scratch();
            let mut held = None;
            for n in 0u32..TRIES {
                let sd = 70_000 + n;
                let x = r.upload(&[sd, sd + 101, sd]);
                // Reference first: it promotes the row's host-tier keys to VRAM; demote and probe after it (FIX2).
                let (rf, _) = split_call(&r, &mut s, il, &x, m, SPLIT_OFF);
                demote_layer_to_host(&r, il);
                let (flat, _) = route_only(&r.weights, moe, il, x.as_ptr(), m, &mut s_an);
                let split = r
                    .weights
                    .with_decode_ssd_pool(|p| {
                        p.begin_batch();
                        p.fetch_split_for_cpu(il, &flat)
                    })
                    .expect("fetch_split_for_cpu");
                let probe = SplitInfo {
                    cpu: split.cpu.iter().map(|&(i, _)| i).collect(),
                    cpu_experts: split.cpu.iter().map(|&(i, _)| flat[i]).collect(),
                    null_entries: 0,
                };
                r.weights.with_decode_ssd_pool(|p| { p.release_cpu_pins(); Ok(()) }).expect("release");
                if probe.cpu.is_empty() || !has_shared_cpu_expert(&probe, k) {
                    continue;
                }
                let shared: Vec<usize> = {
                    let mut rows_of: std::collections::HashMap<usize, std::collections::BTreeSet<usize>> = std::collections::HashMap::new();
                    for (&i, &e) in probe.cpu.iter().zip(&probe.cpu_experts) {
                        rows_of.entry(e).or_default().insert(i / k);
                    }
                    rows_of.into_iter().filter(|(_, rs)| rs.len() >= 2).map(|(e, _)| e).collect()
                };
                held = Some((x, rf, shared, probe.cpu.len()));
                break;
            }
            let (x, rf, shared, host_cpu_entries) = held.expect("no 3-row call with a shared host-tier CPU expert in 256 tries");
            assert!(host_cpu_entries >= 1, "probe has no CPU entry");
            // No call fetched layer 20 since the hold: a shared CPU expert must still be host-tier only, else the
            // busy-runtime fallback cannot run (begin_window_host would return Ok(None) from empty slots).
            let nonresident = r
                .weights
                .with_decode_ssd_pool(|p| Ok(shared.iter().any(|&e| !p.contains(20, e))))
                .expect("contains");
            assert!(nonresident, "every shared CPU expert is VRAM-resident before the SPLIT_ON call: the fallback is not exercised");
            let win = rt.cpu.begin().expect("arm the held window");
            assert!(!rt.cpu.idle(), "the held window left the runtime idle");
            let (sp, info) = split_call(&r, &mut s, il, &x, m, SPLIT_ON);
            assert_eq!(bits(&sp), bits(&rf), "held-window m=3 call != SPLIT_OFF");
            assert!(info.cpu.is_empty(), "held-window m=3 call opened a CPU window");
            assert_eq!(info.null_entries, 0, "held-window m=3 call uploaded a 0 table entry");
            let pins_after = pins(&r);
            assert_eq!(pins_after, 0, "held-window m=3 call left CPU pins");
            win.cancel_unsubmitted();
            println!("ROWS_FALLBACK m=3 bitequal_split_off=1 null_entries=0 pins_after={pins_after} host_cpu_entries={host_cpu_entries}");
        }

        let (pins_after, idle_after) = (pins(&r), rt.cpu.idle() as u8);
        assert_eq!((pins_after, idle_after), (0, 1));
        println!("ROWS_STATE calls={calls} pins_after={pins_after} idle_after={idle_after}");
    }

    /// U12: `drop_slot_rel` and `min_weight_slot` on synthetic orthogonal slot vectors (host only).
    #[test]
    fn drop_slot_control_formula() {
        let mut g = vec![0f32; 16];
        let mut slots = vec![vec![0f32; 16]; 4];
        for (j, nrm) in [1.0f32, 1.0, 1.0, 0.25].iter().enumerate() {
            slots[j][j] = *nrm;
            g[j] = *nrm;
        }
        let a0 = vec![0.01f32; 16];
        let a1: Vec<f32> = a0.iter().zip(&g).map(|(a, b)| a + b).collect();
        let (rel, _, ratio) = drop_slot_rel(&a0, &a1, &slots[3], &g).expect("some");
        assert!((rel - 0.25 / 1.75).abs() < 1e-6, "rel {rel}");
        assert!((ratio - 0.25 / 1.75).abs() < 1e-9, "ratio {ratio}");
        let (rel_u, _, _) = drop_slot_rel(&a0, &a1, &slots[0], &g).expect("some");
        assert!((rel_u - 1.0 / 1.75).abs() < 1e-6, "rel_u {rel_u}");
        let (rel_0, _, ratio_0) = drop_slot_rel(&a0, &a1, &vec![0f32; 16], &g).expect("some");
        assert!(rel_0.abs() < 1e-6 && ratio_0 == 0.0, "rel_0 {rel_0}");
        assert!(drop_slot_rel(&a0, &a1, &slots[0], &vec![0f32; 16]).is_none());

        let mut logits = vec![1.0f32; 12];
        logits[7] = -3.0;
        assert_eq!(min_weight_slot(&[3, 7, 9], &logits), Some(7));
        assert_eq!(min_weight_slot(&[], &logits), None);
    }

    fn d4_phase(r: &Rig, s: &mut Qwen4MoeMoeScratch) {
        use std::sync::atomic::AtomicUsize;
        // Fill the host tier past its capacity with GPU-only demotion traffic over the eligible layers.
        for n in 0u32..240 {
            let x = r.upload(&[50_000 + n]);
            split_call(r, s, 8 + (n as usize % 24), &x, 1, SPLIT_OFF);
        }
        // Hash every CPU slot at join against the cold-store record (read_expert_combined_into).
        static CHECKED: AtomicUsize = AtomicUsize::new(0);
        static MISMATCH: AtomicUsize = AtomicUsize::new(0);
        let dir = moe_ssd_store_dir(&r._gguf.path);
        *super::JOIN_HOOK.lock().unwrap() = Some(Box::new(move |layer: usize, flat: &[usize], cpu: &[(usize, *const u8)]| {
            let (mut f, hdr) = expert_ssd_store::open_combined(&dir, layer).expect("open_combined");
            // The calls rotate over layers 8..31: the record length is this layer's (gate + up + down records).
            let reclen = (hdr.gate_record_len + hdr.up_record_len + hdr.down_record_len) as usize;
            let n = hdr.padded_block_len as usize;
            let padded = (n + 4095) / 4096 * 4096;
            let mut raw = vec![0u8; padded + 4096];
            let off = (4096 - raw.as_ptr() as usize % 4096) % 4096;
            for &(i, p) in cpu {
                expert_ssd_store::read_expert_combined_into(&mut f, &hdr, flat[i], 0..n, &mut raw[off..off + padded])
                    .expect("cold record read");
                // SAFETY: `p` is a CPU-pinned host slot of at least one record.
                let host = unsafe { std::slice::from_raw_parts(p, reclen) };
                CHECKED.fetch_add(1, Ordering::Relaxed);
                if fnv1a(host) != fnv1a(&raw[off..off + reclen]) {
                    MISMATCH.fetch_add(1, Ordering::Relaxed);
                }
            }
        }));

        let (mut calls, mut demotions, mut cpu_hits, mut redemand) = (0usize, 0usize, 0usize, 0usize);
        let mut prev_cpu: Option<usize> = None;
        for n in 0u32..512 {
            // Rotate over the eligible layers 8..31 in order: one layer alone keeps its working set in the host tier and
            // gives no VRAM churn (V03-20261216T115335Z: 14 demotions in 512 layer-8 calls, none of a layer-8 key); in
            // rotation the LFRU victims of call n-1 are the keys of the layer visited 23 calls ago, which call n requests.
            let il = 8 + (n as usize % 24);
            let x = r.upload(&[90_000 + n]);
            let (_, info) = split_call(r, s, il, &x, 1, SPLIT_ON);
            assert_eq!(pins(r), 0, "D4 call {n}: CPU pins left after release");
            // Keys demoted by the PREVIOUS call (the batch the begin_batch of this call closed).
            let dem = r.weights.with_decode_ssd_pool(|p| Ok(p.demoted_keys_last_batch())).expect("demoted keys");
            if let Some(pc) = prev_cpu {
                if !dem.is_empty() && pc >= 1 {
                    calls += 1;
                    demotions += dem.len();
                    cpu_hits += pc;
                }
            }
            if prev_cpu.is_some() && info.cpu_experts.iter().any(|&e| dem.contains(&(il, e))) {
                redemand += 1;
            }
            prev_cpu = Some(info.cpu.len());
            if calls >= 8 && redemand >= 1 {
                break;
            }
        }
        *super::JOIN_HOOK.lock().unwrap() = None;
        let (checked, mismatch) = (CHECKED.load(Ordering::Relaxed), MISMATCH.load(Ordering::Relaxed));
        assert!(calls >= 1, "D4: no call with a pass-2 demotion and a CPU host hit");
        assert!(redemand >= 1, "D4: no call served a key demoted by the previous call");
        assert!(checked >= 1, "D4: no CPU slot hashed");
        assert_eq!(mismatch, 0, "D4: CPU slot bytes differ from the cold-store record");
        let pins_after = pins(r);
        assert_eq!(pins_after, 0);
        println!(
            "D4_CHECK calls={calls} demotions={demotions} cpu_hits={cpu_hits} redemand={redemand} hash_mismatch={mismatch} pins_after={pins_after}"
        );
    }

    /// V03 fallbacks (own process, runs last): a held window makes `begin_window_host` return `Ok(None)` and a latched-off
    /// runtime refuses the window (the held window is armed with no work submitted, so it never lands and the runtime
    /// stays busy until it is cancelled: a real window frees the runtime as soon as its CPU work lands, `idle()`); both calls give output bit-equal to the GPU-only reference, no 0 table entry, no pin.
    #[laiath_test_macros::laiath_test(
        wl="ALL", suite="Nightly", tier="T1", status="ignored", needs_gpu="inference",
        model="model-agnostic", feature="cpu-expert", exe="none", api="none",
        judgment="deterministic-assert",
    )]
    #[test]
    #[ignore]
    fn cpu_split_fallback_matches_gpu_only() {
        let test = "cpu_split_fallback_matches_gpu_only";
        let _g = crate::model::forward::qwen4moe_prefill::QWEN4MOE_GPU_TEST_LOCK.lock().unwrap_or_else(|e| e.into_inner());
        let r = rig_tiered(V03_HOST_MB, V03_POOL_FRACTION);
        let Some(rt) = stream_rt_or_skip(test) else { return };
        let (il, hidden) = (8usize, r.hidden);
        let moe = &r.weights.layers[il].moe;
        let (mut s, mut s_an) = (r.scratch(), r.scratch());

        // Warm the host tier with GPU-only traffic, then find a row with >= 1 host-tier hit.
        for n in 0u32..200 {
            let x = r.upload(&[7_000 + n]);
            split_call(&r, &mut s, 8 + (n as usize % 24), &x, 1, SPLIT_OFF);
        }
        let mut held = None;
        for n in 0u32..512 {
            let x = r.upload(&[20_000 + n]);
            // The GPU-only reference goes first: it promotes the row's host-tier keys to VRAM, so the demotion and the
            // host-tier probe below must come after it (FIX2: otherwise no fallback branch is reached).
            let (rf, _) = split_call(&r, &mut s, il, &x, 1, SPLIT_OFF);
            demote_layer_to_host(&r, il);
            let (flat, _) = route_only(&r.weights, moe, il, x.as_ptr(), 1, &mut s_an);
            let split = r
                .weights
                .with_decode_ssd_pool(|p| {
                    p.begin_batch();
                    p.fetch_split_for_cpu(il, &flat)
                })
                .expect("fetch_split_for_cpu");
            r.weights.with_decode_ssd_pool(|p| { p.release_cpu_pins(); Ok(()) }).expect("release");
            if split.cpu.is_empty() {
                continue;
            }
            let host_experts: Vec<usize> = split.cpu.iter().map(|&(i, _)| flat[i]).collect();
            held = Some((x, rf, host_experts));
            break;
        }
        let (x, rf, host_experts) = held.expect("no row with a host-tier hit in 512 rows");
        let host_resident = |r: &Rig| {
            r.weights
                .with_decode_ssd_pool(|p| Ok(host_experts.iter().any(|&e| !p.contains(il, e))))
                .expect("contains")
        };

        // (i) the held window keeps the runtime busy: Ok(None), PCIe path, bit-equal to the reference.
        assert!(host_resident(&r), "(i): every probe CPU expert is VRAM-resident, the busy-runtime branch cannot run");
        let win = rt.cpu.begin().expect("arm the held window");
        assert!(!rt.cpu.idle(), "(i): the held window left the runtime idle");
        let (sp, info) = split_call(&r, &mut s, il, &x, 1, SPLIT_ON);
        let ok_none = bits(&sp) == bits(&rf);
        assert!(ok_none, "held-window call != reference");
        assert!(info.cpu.is_empty(), "held-window call opened a CPU window");
        assert_eq!(info.null_entries, 0, "held-window call uploaded a 0 table entry");
        let pins_i = pins(&r);
        assert_eq!(pins_i, 0, "held-window call left CPU pins");
        win.cancel_unsubmitted();
        assert!(rt.cpu.idle(), "(i): the runtime stayed busy after the held window was cancelled");

        // (ii) a latched-off runtime: the window is refused, same result.
        rt.cpu.latch_off(REASON_JOIN_TIMEOUT);
        demote_layer_to_host(&r, il);
        assert!(host_resident(&r), "(ii): every probe CPU expert is VRAM-resident, the latched branch cannot run");
        let (sp2, info2) = split_call(&r, &mut s, il, &x, 1, SPLIT_ON);
        let latched = bits(&sp2) == bits(&rf);
        assert!(latched, "latched-off call != reference");
        assert!(info2.cpu.is_empty() && info2.null_entries == 0, "latched-off call opened a window or uploaded a 0 entry");
        let pins_after = pins(&r) + pins_i;
        assert_eq!(pins_after, 0);
        assert_eq!(rf.len(), hidden);
        println!(
            "FALLBACK ok_none_bitequal={} latched_bitequal={} null_entries={} pins_after={pins_after}",
            ok_none as u8, latched as u8, info.null_entries + info2.null_entries
        );
    }
}
