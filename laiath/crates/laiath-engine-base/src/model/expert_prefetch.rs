// Copyright (C) 2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0

//! dGPU table-path expert prefetch, task `10-18-dgpu-prefetch` (WP-0): the device predictor of plan §3.2
//! and the measurement probe of plan §4.1.
//!
//! The pure parts (gates, host-key ranking, `ProbeAcc`) are sycl-free and unit-tested; `Predictor` owns the
//! device buffers and reuses the router kernels (layers/moe_qwen.rs router block). It never writes
//! `router_logits` or `moe_g_topk_*` (DA-8): the smoe resolve reads `router_logits` after the router.

use std::collections::BTreeMap;

/// `P` values the probe reports coverage / cost for (plan §4.1).
pub const PROBE_PS: [usize; 4] = [1, 2, 4, 8];

/// Cap on the retained per-layer interval samples of the probe (oldest dropped).
const PROBE_US_CAP: usize = 8192;

/// Pure gate (DA-8): launch the next-layer predictor only on a streamed decode/verify step in table mode,
/// when prefetch or the probe is on and a next layer exists. Prefill passes `is_streaming_step=false`.
pub fn predictor_wanted(is_streaming_step: bool, table_mode: bool, layer: usize, n_layers: usize, enabled: bool) -> bool {
    is_streaming_step && table_mode && enabled && layer + 1 < n_layers
}

/// Router route of one table-mode k=8 layer step (plan §17.11.4, DA-28). `Dual*`: the router launch also computes layer
/// L+1's prediction (no separate predictor launch). `Legacy`: single router + `Predictor::launch` (seq_len 1 without a
/// bf16 input copy). `None`: single router only (prefetch off / probe-less latched overlay, RT-100).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum PredRoute {
    None,
    DualBf16in,
    DualBatched,
    Legacy,
}

/// Pure route decision. `wanted` = [`predictor_wanted`]; `live` = the pool consumes a prediction (overlay live or probe on).
pub fn pred_route(seq_len: usize, has_bf16: bool, wanted: bool, live: bool) -> PredRoute {
    if !wanted || !live {
        PredRoute::None
    } else if seq_len == 1 {
        if has_bf16 { PredRoute::DualBf16in } else { PredRoute::Legacy }
    } else {
        PredRoute::DualBatched
    }
}

/// True when `laiath_top_k_softmax_batched` serves the shape (mirrors its guard in element_wise_int4.cpp:
/// n in {144,192,256} and k = 8); every other shape uses `laiath_top_k_softmax_rows`.
pub fn pred_topk_batched(n_experts: usize, n_used: usize) -> bool {
    matches!(n_experts, 144 | 192 | 256) && n_used == 8
}

/// Result of the dual router attempt (RT-92). `Fallback`: the layer must run the single router + single top-k.
#[derive(Debug, PartialEq)]
pub enum DualOutcome<Row> {
    Dual(Row),
    Fallback { reason: &'static str, detail: String },
}

/// Hand-out then dual launch; a hand-out `Err`/`None` or a nonzero dual rc is a `Fallback` (never an error to the caller).
pub fn try_dual<Row>(handout: impl FnOnce() -> anyhow::Result<Option<Row>>, dual: impl FnOnce(&Row) -> i32) -> DualOutcome<Row> {
    match handout() {
        Err(e) => DualOutcome::Fallback { reason: "handout", detail: format!("{e:#}") },
        Ok(None) => DualOutcome::Fallback { reason: "handout", detail: "no row".to_string() },
        Ok(Some(row)) => match dual(&row) {
            0 => DualOutcome::Dual(row),
            rc => DualOutcome::Fallback { reason: "rc", detail: format!("rc={rc}") },
        },
    }
}

/// RT-89 per-route counters (independent of `Predictor::launches`).
#[derive(Default, Clone, Debug, PartialEq, Eq)]
pub struct PredRouteStats {
    pub dual_bf16in: u64,
    pub dual_batched: u64,
    pub legacy: u64,
    pub fallback: u64,
    pub layer_steps: u64,
}

impl PredRouteStats {
    /// One table-mode k=8 router call with a layer+1 target.
    pub fn count_step(&mut self, route: PredRoute) {
        self.layer_steps += 1;
        if route == PredRoute::Legacy {
            self.legacy += 1;
        }
    }

    /// Record a dual attempt. Returns `(new pred_last row, latch the overlay off)`: a fallback leaves no row and latches.
    pub fn apply<Row: Copy>(&mut self, route: PredRoute, outcome: &DualOutcome<Row>) -> (Option<Row>, bool) {
        match outcome {
            DualOutcome::Dual(row) => {
                if route == PredRoute::DualBatched { self.dual_batched += 1 } else { self.dual_bf16in += 1 }
                (Some(*row), false)
            }
            DualOutcome::Fallback { .. } => {
                self.fallback += 1;
                (None, true)
            }
        }
    }

    pub fn line(&self) -> String {
        format!(
            "[moe_tiers] pred route dual_bf16in={} dual_batched={} legacy={} fallback={} layer_steps={}",
            self.dual_bf16in, self.dual_batched, self.legacy, self.fallback, self.layer_steps
        )
    }
}

/// Staging slots per parity set (plan §3.3, provisional; the ring holds `2 * PREFETCH_P`).
pub const PREFETCH_P: usize = 4;

/// Minimum summed predicted weight for a key to be staged (plan §12.4, `w < PREFETCH_MIN_WGT` dropped). The `tau=` of
/// the V22 pick `PROBE_RULE_PICK scope=all4 req=warm p=4 tau=0.1 subst=0` (warm useful rate 0.68-0.79 at coverage
/// 0.57-0.63, warm deltas of `.laiath/tasks/10-18-dgpu-prefetch/runs/V22-20261019T050325Z.log`, `V22-20261019T051614Z.log`).
pub const PREFETCH_MIN_WGT: f32 = 0.1;

/// Compiled default of `LAIATH_MOE_TABLE_PREFETCH` (plan §3.7 / §4.3). Default rule (plan §16.3): ON only once V12 `row=stress ok=1`
/// and `row=stress_neg detection=proven`, V20 with the compiled default ON, V21 and V23 PASS and `PF_VERDICT_POOLED` is
/// FLAG_ON/SHIP; the flip is its own commit. User decision 2026-10-19 (L2-RT RT-59): shipped
/// ON; only a pooled FLAG_OFF turns it off again.
/// Result (plan §18): pooled FLAG_OFF, so the compiled default is false (opt-in). Enable with `--moe-prefetch` or
/// `LAIATH_MOE_TABLE_PREFETCH=1`; `LAIATH_MOE_TABLE_PREFETCH=0` is an explicit off (and wins over the flag).
pub const TABLE_PREFETCH_DEFAULT: bool = false;

/// Under `LAIATH_MOE_TIERS_VERIFY=1` the patched pointers are read back on every N-th forward (DA-4).
pub const PATCH_VERIFY_EVERY: u64 = 4;

/// `LAIATH_MOE_TABLE_PREFETCH` parse (DA-6): unset -> `TABLE_PREFETCH_DEFAULT`, "0" -> off, anything else -> on.
pub fn parse_table_prefetch(v: Option<&str>) -> bool {
    match v {
        None => TABLE_PREFETCH_DEFAULT,
        Some(s) => super::expert_tiers::parse_flag_default_on(Some(s)),
    }
}

/// `LAIATH_MOE_PF_DIAG` parse (plan §17.4, DA-25): unset / "0" / anything but "1" -> off.
pub fn parse_pf_diag(v: Option<&str>) -> bool {
    v == Some("1")
}

/// `LAIATH_MOE_PF_ABLATE` overhead-ablation arm (plan §17.4, DA-26). Numerics are unchanged in every arm: no READY tag ever
/// points at bytes that were not copied. `Dry` / `NoCopy` act only once the worker flag bits exist (WP-Lb / WP-P2); until
/// then they parse and echo `pending=1` and behave as production on.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum PfAblate {
    None,
    Pred,
    Dry,
    NoCopy,
    NoPatch,
}

impl PfAblate {
    pub fn name(self) -> &'static str {
        match self {
            PfAblate::None => "none",
            PfAblate::Pred => "pred",
            PfAblate::Dry => "dry",
            PfAblate::NoCopy => "nocopy",
            PfAblate::NoPatch => "nopatch",
        }
    }

    /// `pred`: the predictor launches but nothing is staged.
    pub fn skips_stage(self) -> bool {
        self == PfAblate::Pred
    }

    /// `pred`, `nopatch`: nothing is re-pointed.
    pub fn skips_patch(self) -> bool {
        matches!(self, PfAblate::Pred | PfAblate::NoPatch)
    }
}

/// Parse `LAIATH_MOE_PF_ABLATE`: unset -> none; `pred|dry|nocopy|nopatch`; anything else -> none + the offending value.
pub fn parse_pf_ablate(v: Option<&str>) -> (PfAblate, Option<String>) {
    match v {
        None => (PfAblate::None, None),
        Some("pred") => (PfAblate::Pred, None),
        Some("dry") => (PfAblate::Dry, None),
        Some("nocopy") => (PfAblate::NoCopy, None),
        Some("nopatch") => (PfAblate::NoPatch, None),
        Some(o) => (PfAblate::None, Some(o.to_string())),
    }
}

/// Init echo of the ablate knob: `[moe_tiers] table prefetch ablate=<x>[ warn=<value>][ pending=1]`.
pub fn pf_ablate_echo(a: PfAblate, warn: Option<&str>) -> String {
    let mut s = format!("[moe_tiers] table prefetch ablate={}", a.name());
    if let Some(w) = warn {
        s.push_str(&format!(" warn={w}"));
    }
    if matches!(a, PfAblate::Dry | PfAblate::NoCopy) {
        s.push_str(" pending=1");
    }
    s
}

/// Cumulative counters read at a request end under `LAIATH_MOE_PF_DIAG` (worker counters, table totals, folded `pf`).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct PfReqSnap {
    pub tokens: u64,
    pub forwards: u64,
    pub queued: u64,
    pub shed: u64,
    pub done: u64,
    pub copies: u64,
    /// Folded device `[issued, useful, late, wasted]`.
    pub pf: [u64; 4],
}

impl PfReqSnap {
    /// Delta since `prev` (saturating: a counter reset reads as 0, never wraps).
    pub fn since(&self, prev: &PfReqSnap) -> PfReqSnap {
        let d = |a: u64, b: u64| a.saturating_sub(b);
        PfReqSnap {
            tokens: d(self.tokens, prev.tokens),
            forwards: d(self.forwards, prev.forwards),
            queued: d(self.queued, prev.queued),
            shed: d(self.shed, prev.shed),
            done: d(self.done, prev.done),
            copies: d(self.copies, prev.copies),
            pf: [d(self.pf[0], prev.pf[0]), d(self.pf[1], prev.pf[1]), d(self.pf[2], prev.pf[2]), d(self.pf[3], prev.pf[3])],
        }
    }
}

/// Per-request diag line (plan §17.4 WP-P1 form); `None` when DIAG is off (no line, caller makes no stats call).
pub fn pf_req_line(diag: bool, req: u64, d: &PfReqSnap) -> Option<String> {
    diag.then(|| {
        format!(
            "[moe_tiers] pf diag req={req} tokens={} forwards={} queued={} shed={} done={} copies={} issued={} useful={} late={} wasted={}",
            d.tokens, d.forwards, d.queued, d.shed, d.done, d.copies, d.pf[0], d.pf[1], d.pf[2], d.pf[3]
        )
    })
}

/// Worker-job fate (plan §17.3).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum PfJobFate {
    Shed,
    Empty,
    Selected,
}

/// Why a predicted candidate key was or was not staged (plan §17.3).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum PfDrop {
    Vram,
    MinWgt,
    Rank,
    Chosen,
}

/// One popped worker job of the diag log: target `layer` / `parity` of generation `generation`, the candidates it saw
/// `(key, summed weight, reason)` and steady-clock microsecond stamps (0 = not reached).
#[derive(Clone, Debug)]
pub struct PfDiagJob {
    pub generation: u32,
    pub layer: usize,
    pub parity: usize,
    pub fate: PfJobFate,
    pub candidates: Vec<(u32, f32, PfDrop)>,
    pub t_push: u64,
    pub t_marker_seen: u64,
    pub t_select_done: u64,
    pub t_publish_submitted: u64,
}

/// Decoded patch-log record (plan §17.3 packing; WP-La emits this packing or updates [`pf_rec_unpack`] in the same commit).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct PfRec {
    pub generation: u16,
    pub key: u32,
    /// 0 host, 1 vram, 2 null.
    pub src: u8,
    /// 0 none, 1 useful, 2 repointed-again, 3 late, 4 lag, 5 unsel.
    pub outcome: u8,
    pub rank: u8,
    pub tok: u8,
}

/// `generation:16 | key:31 | src:2 | outcome:3 | rank:4 | tok:8`, MSB first.
pub fn pf_rec_pack(r: &PfRec) -> u64 {
    ((r.generation as u64) << 48)
        | ((r.key as u64 & MAX_KEY) << 17)
        | ((r.src as u64 & 3) << 15)
        | ((r.outcome as u64 & 7) << 12)
        | ((r.rank as u64 & 15) << 8)
        | r.tok as u64
}

pub fn pf_rec_unpack(w: u64) -> PfRec {
    PfRec {
        generation: (w >> 48) as u16,
        key: ((w >> 17) & MAX_KEY) as u32,
        src: ((w >> 15) & 3) as u8,
        outcome: ((w >> 12) & 7) as u8,
        rank: ((w >> 8) & 15) as u8,
        tok: w as u8,
    }
}

/// Join result of [`pf_diag_join`] (plan §17.4 classes). Class sums == `host_reads`.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct PfDiag {
    pub tokens: u64,
    pub forwards: u64,
    pub jobs: u64,
    pub shed: u64,
    pub empty: u64,
    pub selected: u64,
    pub staged_keys: u64,
    pub host_reads: u64,
    pub useful: u64,
    pub repointed: u64,
    pub late: u64,
    pub lag_copy: u64,
    pub lag_select: u64,
    pub shed_reads: u64,
    pub nojob: u64,
    pub drop_minwgt: u64,
    pub drop_rank: u64,
    pub drop_vram: u64,
    pub unpredicted: u64,
    /// Not a class: nojob reads whose key was staged by a job of the same generation and layer with the other parity.
    pub parity_mismatch: u64,
    pub staged_read_host: u64,
    pub staged_read_vram: u64,
    pub staged_unread: u64,
    /// Per router rank: host reads, host reads whose key was staged, host reads that were useful.
    pub rank_reads: [u64; 8],
    pub rank_staged: [u64; 8],
    pub rank_useful: [u64; 8],
    pub t_marker_us: (u64, u64),
    pub t_select_us: (u64, u64),
    pub t_publish_us: (u64, u64),
    /// Set by the caller from the device record log's overflow counter.
    pub dropped_records: u64,
}

fn pct(v: &mut [u64], p: f64) -> u64 {
    if v.is_empty() {
        return 0;
    }
    v.sort_unstable();
    let rank = ((p * v.len() as f64).ceil() as usize).clamp(1, v.len());
    v[rank - 1]
}

/// Join the worker job log with the patch record log (plan §17.4, DA-25). `n_experts` maps a record's key to its layer;
/// `n_used` bounds the per-rank rows (at most 8).
pub fn pf_diag_join(jobs: &[PfDiagJob], records: &[u64], n_used: usize, n_experts: usize) -> PfDiag {
    use std::collections::{HashMap, HashSet};
    let ne = n_experts.max(1);
    let max_rank = n_used.clamp(1, 8) - 1;
    let mut d = PfDiag::default();
    let mut by_gl: HashMap<(u16, usize), Vec<&PfDiagJob>> = HashMap::new();
    let mut staged: HashSet<(u16, u32)> = HashSet::new();
    let (mut m, mut s, mut p) = (Vec::new(), Vec::new(), Vec::new());
    for j in jobs {
        d.jobs += 1;
        match j.fate {
            PfJobFate::Shed => d.shed += 1,
            PfJobFate::Empty => d.empty += 1,
            PfJobFate::Selected => d.selected += 1,
        }
        by_gl.entry((j.generation as u16, j.layer)).or_default().push(j);
        for &(k, _, why) in &j.candidates {
            if why == PfDrop::Chosen {
                staged.insert((j.generation as u16, k));
            }
        }
        if j.fate != PfJobFate::Shed && j.t_push > 0 && j.t_marker_seen > 0 && j.t_select_done > 0 && j.t_publish_submitted > 0 {
            m.push(j.t_marker_seen.saturating_sub(j.t_push));
            s.push(j.t_select_done.saturating_sub(j.t_marker_seen));
            p.push(j.t_publish_submitted.saturating_sub(j.t_select_done));
        }
    }
    d.staged_keys = staged.len() as u64;
    d.t_marker_us = (pct(&mut m, 0.5), pct(&mut m, 0.99));
    d.t_select_us = (pct(&mut s, 0.5), pct(&mut s, 0.99));
    d.t_publish_us = (pct(&mut p, 0.5), pct(&mut p, 0.99));

    let mut host_keys: HashSet<(u16, u32)> = HashSet::new();
    let mut vram_keys: HashSet<(u16, u32)> = HashSet::new();
    let mut gens: HashMap<u16, u8> = HashMap::new();
    for &w in records {
        let r = pf_rec_unpack(w);
        let g = gens.entry(r.generation).or_insert(0);
        *g = (*g).max(r.tok);
        match r.src {
            1 => {
                vram_keys.insert((r.generation, r.key));
                continue;
            }
            0 => {}
            _ => continue,
        }
        host_keys.insert((r.generation, r.key));
        d.host_reads += 1;
        let rk = (r.rank as usize).min(max_rank);
        d.rank_reads[rk] += 1;
        if staged.contains(&(r.generation, r.key)) {
            d.rank_staged[rk] += 1;
        }
        match r.outcome {
            1 => {
                d.useful += 1;
                d.rank_useful[rk] += 1;
            }
            2 => d.repointed += 1,
            3 => d.late += 1,
            4 => d.lag_copy += 1,
            // 5 = unsel; 0 / 6 / 7 on a host read is not a valid kernel outcome: classed with unsel so the sum holds.
            _ => {
                let layer = r.key as usize / ne;
                let want = layer % 2;
                let cands = by_gl.get(&(r.generation, layer)).map(|v| v.as_slice()).unwrap_or(&[]);
                match cands.iter().find(|j| j.parity == want) {
                    None => {
                        d.nojob += 1;
                        if cands.iter().any(|j| j.candidates.iter().any(|&(k, _, w)| k == r.key && w == PfDrop::Chosen)) {
                            d.parity_mismatch += 1;
                        }
                    }
                    Some(j) if j.fate == PfJobFate::Shed => d.shed_reads += 1,
                    Some(j) => match j.candidates.iter().find(|c| c.0 == r.key).map(|c| c.2) {
                        Some(PfDrop::Chosen) => d.lag_select += 1,
                        Some(PfDrop::MinWgt) => d.drop_minwgt += 1,
                        Some(PfDrop::Rank) => d.drop_rank += 1,
                        Some(PfDrop::Vram) => d.drop_vram += 1,
                        None => d.unpredicted += 1,
                    },
                }
            }
        }
    }
    for k in &staged {
        if host_keys.contains(k) {
            d.staged_read_host += 1;
        } else if vram_keys.contains(k) {
            d.staged_read_vram += 1;
        } else {
            d.staged_unread += 1;
        }
    }
    d.forwards = gens.len() as u64;
    d.tokens = gens.values().map(|&t| t as u64 + 1).sum();
    d
}

impl PfDiag {
    /// The full per-request line of plan §17.4.
    pub fn line(&self, req: u64) -> String {
        let ratio = |a: u64, b: u64| if b == 0 { "n/a".to_string() } else { format!("{:.3}", a as f64 / b as f64) };
        let mut s = format!(
            "[moe_tiers] pf diag req={req} tokens={} forwards={} jobs={} shed={} empty={} selected={} staged_keys={} host_reads={} useful={} repointed={} \
             late={} lag_copy={} lag_select={} shed_reads={} nojob={} drop_minwgt={} drop_rank={} drop_vram={} unpredicted={} parity_mismatch={} \
             staged_read_host={} staged_read_vram={} staged_unread={}",
            self.tokens, self.forwards, self.jobs, self.shed, self.empty, self.selected, self.staged_keys, self.host_reads, self.useful,
            self.repointed, self.late, self.lag_copy, self.lag_select, self.shed_reads, self.nojob, self.drop_minwgt, self.drop_rank,
            self.drop_vram, self.unpredicted, self.parity_mismatch, self.staged_read_host, self.staged_read_vram, self.staged_unread,
        );
        for r in 0..8 {
            s.push_str(&format!(" cov{r}={}", ratio(self.rank_staged[r], self.rank_reads[r])));
        }
        for r in 0..8 {
            s.push_str(&format!(" useful{r}={}", ratio(self.rank_useful[r], self.rank_reads[r])));
        }
        s.push_str(&format!(
            " t_marker_us_p50={} t_select_us_p50={} t_publish_us_p50={} t_marker_us_p99={} t_select_us_p99={} t_publish_us_p99={} dropped_records={}",
            self.t_marker_us.0, self.t_select_us.0, self.t_publish_us.0, self.t_marker_us.1, self.t_select_us.1, self.t_publish_us.1,
            self.dropped_records
        ));
        s
    }
}

/// Pure gate (DA-8): stage layer `target` (= predicted layer, >= 1 because layer 0 is never predicted) on a
/// streamed decode/verify step. `live` = prefetch on and not disabled by a stage error. Prefill passes
/// `is_streaming_step=false`. `n_tok * n_used` must fit the stage FFI cap.
pub fn stage_wanted(is_streaming_step: bool, table_mode: bool, target: usize, n_layers: usize, live: bool, n_tok: usize, n_used: usize) -> bool {
    let n_pred = n_tok * n_used;
    is_streaming_step && table_mode && live && target >= 1 && target < n_layers && n_pred > 0 && n_pred <= laiath_kernels::gpu::PREFETCH_MAX_PRED
}

/// Pure gate (DA-8): patch layer `layer` after its resolve. Never on prefill (prefill does not bump the
/// generation, so a patch there would match the last decode forward's READY tags) and never on layer 0.
pub fn patch_wanted(is_streaming_step: bool, table_mode: bool, layer: usize, live: bool) -> bool {
    is_streaming_step && table_mode && live && layer >= 1
}

/// Tag word (plan §3.4): `generation << 32 | key << 1 | ready`; 0 = invalid.
pub fn tag_encode(generation: u32, key: u32, ready: bool) -> u64 {
    ((generation as u64) << 32) | ((key as u64) << 1) | ready as u64
}

/// PF_VERIFY candidates (plan §10.2): every READY slot `j` of ANY generation as `(j, key)`. A slot's bytes stay valid
/// until a later select turns it over, so the request-end compare reads the key's current location.
pub fn pf_verify_candidates(tags: &[u64]) -> Vec<(usize, usize)> {
    tags.iter().enumerate().filter(|&(_, &t)| t & 1 == 1).map(|(j, &t)| (j, ((t >> 1) & 0x7FFF_FFFF) as usize)).collect()
}

/// Next generation: wraps skipping 0 (0 is the invalid tag).
pub fn next_generation(g: u32) -> u32 {
    match g.wrapping_add(1) {
        0 => 1,
        n => n,
    }
}

const MAX_KEY: u64 = 0x7FFF_FFFF;

fn in_slab(v: u64, lo: u64, hi: u64) -> bool {
    v != 0 && v >= lo && v < hi
}

/// Ranking key on f32 bits: larger = higher rank; -0 == +0; NaN lowest (as the device select).
fn rank_key(x: f32) -> u32 {
    let mut b = x.to_bits();
    if (b & 0x7FFF_FFFF) > 0x7F80_0000 {
        return 0;
    }
    if b == 0x8000_0000 {
        b = 0;
    }
    if b & 0x8000_0000 != 0 { !b } else { b | 0x8000_0000 }
}

/// Device overlay state mirrored on the host: `tags[2P]`, `used[2P]`, `plan[2P]`, `pf[4]` = issued, useful, late, wasted.
#[derive(Clone, Debug, PartialEq)]
pub struct OvModel {
    pub tags: Vec<u64>,
    pub used: Vec<u32>,
    pub plan: Vec<u64>,
    pub pf: [u32; 4],
}

impl OvModel {
    pub fn new(p: usize) -> Self {
        Self { tags: vec![0; 2 * p], used: vec![0; 2 * p], plan: vec![0; 2 * p], pf: [0; 4] }
    }
}

/// Plan §3.4 select: union of `idx` keys (summed weight), drop keys whose table pointer is 0 or inside
/// `[lo, hi)`, rank by summed weight desc then key asc, take <= `p`. Returns `(expert, table base pointer)`.
pub fn select_ref(table_layer: &[u64], idx: &[i32], wgt: &[f32], key_base: u32, lo: u64, hi: u64, p: usize) -> Vec<(u32, u64)> {
    select_ref_min_wgt(table_layer, idx, wgt, key_base, lo, hi, p, 0.0, &|_| false)
}

/// `select_ref` plus plan §12.4: a candidate whose summed weight is `w < min_wgt` (strict) is dropped before ranking
/// (`min_wgt = 0.0` reproduces `select_ref`), and `skip(expert)` drops a candidate (probe `subst=1` rows).
#[allow(clippy::too_many_arguments)]
pub fn select_ref_min_wgt(
    table_layer: &[u64], idx: &[i32], wgt: &[f32], key_base: u32, lo: u64, hi: u64, p: usize, min_wgt: f32, skip: &dyn Fn(u32) -> bool,
) -> Vec<(u32, u64)> {
    let mut keys: Vec<(u32, f32)> = Vec::new();
    for (k, &e) in idx.iter().enumerate() {
        if e < 0 || key_base as u64 + e as u64 > MAX_KEY {
            continue;
        }
        match keys.iter_mut().find(|x| x.0 == e as u32) {
            Some(x) => x.1 += wgt[k],
            None => keys.push((e as u32, wgt[k])),
        }
    }
    let mut c: Vec<(u32, f32, u64)> = keys
        .into_iter()
        .map(|(e, w)| (e, w, table_layer[e as usize]))
        .filter(|&(e, w, b)| b != 0 && !in_slab(b, lo, hi) && w.partial_cmp(&min_wgt) != Some(std::cmp::Ordering::Less) && !skip(e))
        .collect();
    c.sort_by(|a, b| rank_key(b.1).cmp(&rank_key(a.1)).then(a.0.cmp(&b.0)));
    c.truncate(p);
    c.into_iter().map(|(e, _, b)| (e, b)).collect()
}

/// Select half of a stage: chosen rank `r` -> ring slot `parity * p + r`: an overwritten READY slot with
/// `used == 0` counts wasted; tag := (generation, key, PENDING), used := 0, plan := source. Unchosen slots of the
/// parity get `plan := 0` (tag kept). `issued += n`.
pub fn select_apply(o: &mut OvModel, sel: &[(u32, u64)], generation: u32, key_base: u32, p: usize, parity: usize) {
    for r in 0..p {
        let j = parity * p + r;
        if let Some(&(e, b)) = sel.get(r) {
            if o.tags[j] & 1 == 1 && o.used[j] == 0 {
                o.pf[3] += 1;
            }
            o.tags[j] = tag_encode(generation, key_base + e, false);
            o.used[j] = 0;
            o.plan[j] = b;
        } else {
            o.plan[j] = 0;
        }
    }
    o.pf[0] += sel.len() as u32;
}

/// Publish half of a stage (after the copy): planned slots of the parity become READY.
pub fn publish_apply(o: &mut OvModel, p: usize, parity: usize) {
    for j in parity * p..parity * p + p {
        if o.plan[j] != 0 {
            o.tags[j] |= 1;
        }
    }
}

/// Plan §3.4 patch on host arrays (`ptrs` plane-major `ptrs[pl * n_total + i]`); returns the re-pointed entries.
#[allow(clippy::too_many_arguments)]
pub fn patch_ref(
    o: &mut OvModel, ptrs: &mut [u64], n_total: usize, idx: &[i32], offs: &[u64], key_base: u32, lo: u64, hi: u64,
    slots: u64, slot_bytes: usize, p: usize, parity: usize, generation: u32,
) -> Vec<usize> {
    let mut rep = Vec::new();
    for i in 0..n_total {
        let e = idx[i];
        if e < 0 || key_base as u64 + e as u64 > MAX_KEY {
            continue;
        }
        let ptr0 = ptrs[i];
        if ptr0 == 0 || in_slab(ptr0, lo, hi) {
            continue;
        }
        let want = tag_encode(generation, key_base + e as u32, false);
        let js = parity * p..parity * p + p;
        if let Some(j) = js.clone().find(|&j| o.tags[j] == want | 1) {
            for (pl, &off) in offs.iter().enumerate() {
                ptrs[pl * n_total + i] = slots + (j * slot_bytes) as u64 + off;
            }
            if o.used[j] == 0 {
                o.used[j] = 1;
                o.pf[1] += 1;
            }
            rep.push(i);
        } else if js.clone().any(|j| o.tags[j] == want) {
            o.pf[2] += 1;
        }
    }
    rep
}

/// Request-end fold of the device `pf[4]` into 64-bit totals (plan §8: only after a side-queue drain).
#[derive(Default, Clone, Debug)]
pub struct PfFold {
    prev: [u32; 4],
    pub totals: [u64; 4],
}

impl PfFold {
    /// Fold the device counters `pf` (monotonic u32, wrapping). Refused (`None`, nothing changes) unless the
    /// side queue was drained first. Returns the delta added.
    pub fn fold(&mut self, pf: [u32; 4], drained: bool) -> Option<[u64; 4]> {
        if !drained {
            return None;
        }
        let mut d = [0u64; 4];
        for i in 0..4 {
            d[i] = pf[i].wrapping_sub(self.prev[i]) as u64;
            self.totals[i] += d[i];
            self.prev[i] = pf[i];
        }
        Some(d)
    }
}

/// Stage/patch error latch: the first FFI error disables prefetch for the process (the table is never touched).
#[derive(Default, Clone, Debug)]
pub struct PfDisable {
    disabled: bool,
    skipped: u64,
}

impl PfDisable {
    pub fn is_disabled(&self) -> bool {
        self.disabled
    }

    /// Stages skipped because the worker job FIFO was full (rc 1): prefetch stays on.
    pub fn skipped(&self) -> u64 {
        self.skipped
    }

    /// Stage FFI result: rc 1 = skipped (counted, nothing else changes); any other nonzero rc (-1 rejected / error,
    /// -2 latched worker error or drain timeout) disables like [`Self::note_rc`].
    pub fn note_stage_rc(&mut self, rc: i32) -> Option<String> {
        if rc == 1 {
            self.skipped += 1;
            return None;
        }
        self.note_rc("stage", rc)
    }

    /// Record an FFI result. `Some(log line)` exactly once, on the first nonzero `rc`.
    pub fn note_rc(&mut self, what: &str, rc: i32) -> Option<String> {
        if rc == 0 || self.disabled {
            return None;
        }
        self.disabled = true;
        Some(format!("[moe_tiers] table prefetch off reason={what}_error rc={rc}"))
    }
}

/// Side-queue drain accounting (plan §13.3, DA-17): every `raw_moe_prefetch_drain` call is timed; rc 1 = timeout, after
/// which prefetch is off for the process and the overlay / predictor memory is never freed.
#[derive(Default, Clone, Debug, PartialEq)]
pub struct DrainStats {
    pub n: u64,
    pub us_max: u64,
    pub timeouts: u64,
}

impl DrainStats {
    /// Record one drain (`us` elapsed, `rc` result). `Some(log line)` exactly once, on the first timeout.
    pub fn note(&mut self, us: u64, rc: i32) -> Option<String> {
        self.n += 1;
        self.us_max = self.us_max.max(us);
        if rc == 0 {
            return None;
        }
        self.timeouts += 1;
        (self.timeouts == 1).then(|| "[moe_tiers] table prefetch off reason=drain_timeout".to_string())
    }

    pub fn timed_out(&self) -> bool {
        self.timeouts > 0
    }

    /// ` pf_drain_n=<n> pf_drain_us_max=<n> pf_drain_timeouts=<n>` (stats-line suffix).
    pub fn fields(&self) -> String {
        format!(" pf_drain_n={} pf_drain_us_max={} pf_drain_timeouts={}", self.n, self.us_max, self.timeouts)
    }
}

/// Memory a stage may still read or write (ring, plan, tags, predictor rows) is freed only if no drain timed out.
pub fn free_allowed(stats: &DrainStats) -> bool {
    !stats.timed_out()
}

static DRAIN: std::sync::Mutex<DrainStats> = std::sync::Mutex::new(DrainStats { n: 0, us_max: 0, timeouts: 0 });

/// Process-wide drain accounting (all six DA-3 sites go through [`drain_timed`]).
pub fn drain_stats() -> DrainStats {
    DRAIN.lock().unwrap_or_else(|e| e.into_inner()).clone()
}

/// Timed `raw_moe_prefetch_drain`: `0` = drained; `1` = timeout (latched in the engine): prefetch is switched off for the
/// process (`table prefetch off reason=drain_timeout`, printed once) and the caller must not free stage-visible memory.
#[cfg(feature = "sycl")]
pub fn drain_timed() -> i32 {
    let t0 = std::time::Instant::now();
    let rc = laiath_kernels::gpu::raw_moe_prefetch_drain();
    let us = t0.elapsed().as_micros().min(u64::MAX as u128) as u64;
    let line = DRAIN.lock().unwrap_or_else(|e| e.into_inner()).note(us, rc);
    if let Some(l) = line {
        eprintln!("{l}");
        super::expert_ssd_store::set_table_prefetch_enabled(false);
    }
    rc
}

/// Host-state keys of the layer-`layer` prediction, ranked by summed predicted weight over the tokens
/// (desc), ties by key (asc). `pred_idx`/`pred_wgt` are `[seq_len x n_used]` flat; `is_host(expert)` says
/// whether the expert's table pointer is outside the VRAM slab. Returned keys are `layer * n_experts + e`.
pub fn rank_union_host(
    pred_idx: &[i32], pred_wgt: &[f32], layer: usize, n_experts: usize, is_host: &dyn Fn(usize) -> bool,
) -> Vec<usize> {
    let mut sum: BTreeMap<usize, f32> = BTreeMap::new();
    for (&e, &w) in pred_idx.iter().zip(pred_wgt.iter()) {
        if e < 0 || e as usize >= n_experts {
            continue;
        }
        let e = e as usize;
        if is_host(e) {
            *sum.entry(e).or_insert(0.0) += w;
        }
    }
    let mut v: Vec<(usize, f32)> = sum.into_iter().collect();
    v.sort_by(|a, b| b.1.total_cmp(&a.1).then(a.0.cmp(&b.0)));
    v.into_iter().map(|(e, _)| layer * n_experts + e).collect()
}

fn median(v: &[u32]) -> u32 {
    let mut s = v.to_vec();
    s.sort_unstable();
    s.get(s.len() / 2).copied().unwrap_or(0)
}

/// Probe selection-rule grid (plan §12.4): `(p, tau, subst)`; subst=0 for P in {1,2,4} x tau, subst=1 for P=4 x tau.
pub const PROBE_RULE_PS: [usize; 3] = [1, 2, 4];
pub const PROBE_RULE_TAUS: [f32; 6] = [0.0, 0.05, 0.1, 0.15, 0.2, 0.3];

pub fn probe_rules() -> Vec<(usize, f32, bool)> {
    let mut v = Vec::new();
    for &p in &PROBE_RULE_PS {
        for &t in &PROBE_RULE_TAUS {
            v.push((p, t, false));
        }
    }
    for &t in &PROBE_RULE_TAUS {
        v.push((4, t, true));
    }
    v
}

/// Keys (`target * n_experts + e`) each `probe_rules()` rule would stage for layer `target`. `table_layer` = the
/// target layer's table row; `logits` = the predictor's `[n_tok x n_experts]` logits, used by the subst=1 rows only
/// through `super::expert_table::table_substitute_ref` (the host implementation of the smoe resolve rule, evaluated on the
/// predicted top-n_used): a key is dropped when every token that predicted it would be substituted.
#[allow(clippy::too_many_arguments)]
pub fn probe_rule_sets(
    table_layer: &[u64], pred_idx: &[i32], pred_wgt: &[f32], logits: &[f32], target: usize, n_experts: usize, n_used: usize,
    lo: u64, hi: u64, max_alpha: f32,
) -> Vec<Vec<usize>> {
    let subst = super::expert_table::table_substitute_ref(logits, pred_idx, n_experts, n_used, table_layer, lo, hi, max_alpha, 0).subst;
    let all_subst = |e: u32| {
        let mut any = false;
        for (i, &x) in pred_idx.iter().enumerate() {
            if x == e as i32 {
                any = true;
                if subst[i].is_none() {
                    return false;
                }
            }
        }
        any
    };
    let key_base = (target * n_experts) as u32;
    let no_skip = |_: u32| false;
    probe_rules()
        .into_iter()
        .map(|(p, tau, sub)| {
            let skip: &dyn Fn(u32) -> bool = if sub { &all_subst } else { &no_skip };
            select_ref_min_wgt(table_layer, pred_idx, pred_wgt, key_base, lo, hi, p, tau, skip)
                .into_iter()
                .map(|(e, _)| target * n_experts + e as usize)
                .collect()
        })
        .collect()
}

/// Probe accumulator (plan §4.1). One `observe` call per streamed layer, in layer order within a forward.
#[derive(Default)]
pub struct ProbeAcc {
    steps: u64,
    layers: u64,
    host_reads: u64,
    cov_hit: [u64; 4],
    cost_sum: [u64; 4],
    preds: u64,
    host_keys_sum: u64,
    host_us: Vec<u32>,
    vram_us: Vec<u32>,
    /// (target layer, ranked host-state predicted keys) made at the previous layer.
    pending: Option<(usize, Vec<usize>)>,
    /// (previous layer, it had >= 1 host read)
    prev: Option<(usize, bool)>,
    /// Per `probe_rules()` rule: (staged, useful) totals.
    rule_tot: Vec<(u64, u64)>,
    /// (target layer, per-rule staged keys) set by `set_rules` at the previous layer.
    rule_pending: Option<(usize, Vec<Vec<usize>>)>,
}

impl ProbeAcc {
    pub fn new() -> Self {
        Self::default()
    }

    /// `host_read_keys`: key of every resolved slot whose plane-0 pointer is outside the VRAM slab
    /// (post-substitution host reads). `dt_us`: wall time since the previous layer's probe sync; it is
    /// attributed to the PREVIOUS layer (its MoE compute, the part that pays for its host reads, runs in
    /// that interval). `next_pred_host_ranked`: (ranked host-state predicted keys of layer + 1, number of host-state
    /// keys of layer + 1 in the table = the population a random prefetcher draws from: the V22 chance baseline).
    /// `layers` counts PREDICTED layers (a prediction made at layer - 1 targeted this layer): 1..n-1 per forward.
    pub fn observe(
        &mut self, layer: usize, host_read_keys: &[usize], dt_us: Option<u32>, next_pred_host_ranked: Option<(Vec<usize>, usize)>,
    ) {
        let new_forward = self.prev.is_none_or(|(l, _)| layer <= l);
        if new_forward {
            self.steps += 1;
            self.pending = None;
            self.rule_pending = None;
        } else if let (Some(dt), Some((_, had_host))) = (dt_us, self.prev) {
            let v = if had_host { &mut self.host_us } else { &mut self.vram_us };
            if v.len() >= PROBE_US_CAP {
                v.remove(0);
            }
            v.push(dt);
        }
        self.host_reads += host_read_keys.len() as u64;
        if let Some((target, sets)) = self.rule_pending.take() {
            if target == layer {
                for (t, keys) in self.rule_tot.iter_mut().zip(sets.iter()) {
                    t.1 += keys.iter().filter(|k| host_read_keys.contains(k)).count() as u64;
                }
            }
        }
        if let Some((target, ranked)) = self.pending.take() {
            if target == layer {
                self.layers += 1;
                for &k in host_read_keys {
                    for (i, &p) in PROBE_PS.iter().enumerate() {
                        if ranked[..p.min(ranked.len())].contains(&k) {
                            self.cov_hit[i] += 1;
                        }
                    }
                }
            }
        }
        if let Some((r, layer_host_keys)) = next_pred_host_ranked {
            self.preds += 1;
            self.host_keys_sum += layer_host_keys as u64;
            for (i, &p) in PROBE_PS.iter().enumerate() {
                self.cost_sum[i] += p.min(r.len()) as u64;
            }
            self.pending = Some((layer + 1, r));
        }
        self.prev = Some((layer, !host_read_keys.is_empty()));
    }

    /// Per-rule staged key sets for layer `layer + 1` (call after `observe(layer, ..)`; `sets` in `probe_rules()` order).
    pub fn set_rules(&mut self, layer: usize, sets: Vec<Vec<usize>>) {
        if self.rule_tot.is_empty() {
            self.rule_tot = vec![(0, 0); sets.len()];
        }
        for (t, k) in self.rule_tot.iter_mut().zip(sets.iter()) {
            t.0 += k.len() as u64;
        }
        self.rule_pending = Some((layer + 1, sets));
    }

    /// One `[moe_tiers] prefetch probe rule ...` row per `probe_rules()` rule (plan §12.4), after `line()`.
    pub fn rule_lines(&self) -> Vec<String> {
        probe_rules()
            .into_iter()
            .enumerate()
            .map(|(i, (p, tau, sub))| {
                let (staged, useful) = self.rule_tot.get(i).copied().unwrap_or((0, 0));
                format!(
                    "[moe_tiers] prefetch probe rule p={p} tau={tau} subst={} staged={staged} useful={useful} host_reads={}",
                    sub as u8, self.host_reads
                )
            })
            .collect()
    }

    /// `[moe_tiers] prefetch probe ...` (plan §4.1 verbatim; consumed by the WP-V parsers).
    pub fn line(&self) -> String {
        let cov = |i: usize| if self.host_reads == 0 { 0.0 } else { self.cov_hit[i] as f64 / self.host_reads as f64 };
        let per_pred = |x: u64| if self.preds == 0 { 0.0 } else { x as f64 / self.preds as f64 };
        format!(
            "[moe_tiers] prefetch probe steps={} layers={} host_reads={} cov1={:.4} cov2={:.4} cov4={:.4} cov8={:.4} \
             cost1={:.3} cost2={:.3} cost4={:.3} cost8={:.3} layer_us_host_med={} layer_us_vram_med={} host_keys_per_layer={:.3}",
            self.steps,
            self.layers,
            self.host_reads,
            cov(0),
            cov(1),
            cov(2),
            cov(3),
            per_pred(self.cost_sum[0]),
            per_pred(self.cost_sum[1]),
            per_pred(self.cost_sum[2]),
            per_pred(self.cost_sum[3]),
            median(&self.host_us),
            median(&self.vram_us),
            per_pred(self.host_keys_sum),
        )
    }
}

/// Rows in the predictor's `pred_idx`/`pred_wgt` output ring (FIX3): launch n writes row `n % PRED_ROWS`, so a
/// select still queued on the side queue is not overwritten by the next layer's predictor launch.
#[cfg(feature = "sycl")]
const PRED_ROWS: usize = 4;

/// Device predictor (plan §3.2): next layer's `gate_inp` x the router's own input -> top-k, in buffers
/// owned here (grow-only behind a device drain). The pointers returned by `launch` stay valid until the
/// next `launch` that regrows or the drop.
#[cfg(feature = "sycl")]
pub struct Predictor {
    logits: *mut f32,
    idx: *mut i32,
    wgt: *mut f32,
    cap_tok: usize,
    cap_experts: usize,
    cap_used: usize,
    /// Launches so far; selects the output row.
    launches: usize,
}

#[cfg(feature = "sycl")]
impl Default for Predictor {
    fn default() -> Self {
        Self::new()
    }
}

#[cfg(feature = "sycl")]
impl Predictor {
    pub fn new() -> Self {
        Self {
            logits: std::ptr::null_mut(),
            idx: std::ptr::null_mut(),
            wgt: std::ptr::null_mut(),
            cap_tok: 0,
            cap_experts: 0,
            cap_used: 0,
            launches: 0,
        }
    }

    fn free(&mut self) {
        use laiath_kernels::gpu::raw_free_tracked;
        if !self.logits.is_null() {
            raw_free_tracked(self.logits as *mut u8, self.cap_tok * self.cap_experts * 4);
        }
        if !self.idx.is_null() {
            raw_free_tracked(self.idx as *mut u8, PRED_ROWS * self.cap_tok * self.cap_used * 4);
        }
        if !self.wgt.is_null() {
            raw_free_tracked(self.wgt as *mut u8, PRED_ROWS * self.cap_tok * self.cap_used * 4);
        }
        self.logits = std::ptr::null_mut();
        self.idx = std::ptr::null_mut();
        self.wgt = std::ptr::null_mut();
        self.cap_tok = 0;
    }

    /// Grow-only. DA-3 site 1: the old buffers may still be read by in-flight kernels (main queue) and by a
    /// pending stage's select on the side queue, so drain both before freeing.
    fn ensure(&mut self, seq_len: usize, n_experts: usize, n_used: usize) -> anyhow::Result<()> {
        use laiath_kernels::gpu::raw_malloc_device_only;
        if !self.logits.is_null() && seq_len <= self.cap_tok && n_experts <= self.cap_experts && n_used <= self.cap_used {
            return Ok(());
        }
        // SAFETY: plain FFI sync.
        unsafe { laiath_kernels::gpu::laiath_gpu_sync() };
        anyhow::ensure!(drain_timed() == 0, "prefetch drain timeout: predictor buffers are not freed");
        self.free();
        let (l, i, w) = (
            raw_malloc_device_only(seq_len * n_experts * 4) as *mut f32,
            raw_malloc_device_only(PRED_ROWS * seq_len * n_used * 4) as *mut i32,
            raw_malloc_device_only(PRED_ROWS * seq_len * n_used * 4) as *mut f32,
        );
        if l.is_null() || i.is_null() || w.is_null() {
            for (p, b) in [(l as *mut u8, seq_len * n_experts * 4), (i as *mut u8, PRED_ROWS * seq_len * n_used * 4), (w as *mut u8, PRED_ROWS * seq_len * n_used * 4)] {
                if !p.is_null() {
                    laiath_kernels::gpu::raw_free_tracked(p, b);
                }
            }
            anyhow::bail!("predictor alloc failed (seq_len={seq_len} n_experts={n_experts} n_used={n_used})");
        }
        self.logits = l;
        self.idx = i;
        self.wgt = w;
        self.cap_tok = seq_len;
        self.cap_experts = n_experts;
        self.cap_used = n_used;
        eprintln!("[moe_tiers] pred grow n_tok={seq_len}");
        Ok(())
    }

    /// Device logits `[seq_len x n_experts]` of the most recent `launch` (probe readback only).
    pub fn logits_ptr(&self) -> *const f32 {
        self.logits
    }

    /// Row hand-out for the dual router kernels (WP-F2h): `ensure` + the next `PRED_ROWS` ring row. Returns device
    /// `(logits [seq_len x n_experts], idx, wgt [seq_len x n_used])`; the caller writes them (dual launch, or
    /// `launch`'s own matvec + top-k). Never aliases the router's own buffers.
    pub fn handout(&mut self, seq_len: usize, n_experts: usize, n_used: usize) -> anyhow::Result<(*mut f32, *mut i32, *mut f32)> {
        self.ensure(seq_len, n_experts, n_used)?;
        let off = (self.launches % PRED_ROWS) * self.cap_tok * self.cap_used;
        self.launches += 1;
        // SAFETY: each row holds cap_tok * cap_used >= seq_len * n_used elements inside the PRED_ROWS-row allocation.
        Ok((self.logits, unsafe { self.idx.add(off) }, unsafe { self.wgt.add(off) }))
    }

    /// Enqueue the next layer's router math on the main queue: matvec of `next_gate_inp` with the router's
    /// own input variant (`seq_len == 1` with a bf16 copy: `laiath_matvec_f32w_bf16in`; else
    /// `laiath_matvec_f32_batched` on the f32 input), then top-k softmax (k = `n_used`): `laiath_top_k_softmax_batched`
    /// when [`pred_topk_batched`] accepts the shape, else `laiath_top_k_softmax_rows`.
    /// Returns device `(pred_idx, pred_wgt)` `[seq_len x n_used]` in the next row of the `PRED_ROWS` ring.
    ///
    /// # Safety
    /// All pointers are device buffers valid for the shapes given.
    #[allow(clippy::too_many_arguments)]
    pub unsafe fn launch(
        &mut self,
        next_gate_inp: *const f32,
        router_in_f32: *const f32,
        router_in_bf16: Option<*const u16>,
        seq_len: usize,
        n_experts: usize,
        hidden: usize,
        n_used: usize,
    ) -> anyhow::Result<(*const i32, *const f32)> {
        use laiath_kernels::elementwise_q4_0 as ew;
        let (logits, idx, wgt) = self.handout(seq_len, n_experts, n_used)?;
        let rc = match (seq_len, router_in_bf16) {
            (1, Some(bf)) => ew::laiath_matvec_f32w_bf16in(next_gate_inp, bf, logits, n_experts as i32, hidden as i32),
            _ => ew::laiath_matvec_f32_batched(next_gate_inp, router_in_f32, logits, seq_len as i32, n_experts as i32, hidden as i32),
        };
        anyhow::ensure!(rc == 0, "predictor matvec failed (rc={rc})");
        let batched = pred_topk_batched(n_experts, n_used);
        let rc = if batched {
            ew::laiath_top_k_softmax_batched(logits, idx, wgt, seq_len as i32, n_experts as i32, n_used as i32)
        } else {
            // logits is dense `[seq_len x n_experts]`, so stride = n_experts.
            laiath_kernels::elementwise::laiath_top_k_softmax_rows(logits, n_experts as i32, idx, wgt, n_experts as i32, n_used as i32, seq_len as i32)
        };
        anyhow::ensure!(rc == 0, "predictor top-k failed (rc={rc}, batched={batched})");
        Ok((idx as *const i32, wgt as *const f32))
    }
}

#[cfg(feature = "sycl")]
impl Drop for Predictor {
    fn drop(&mut self) {
        if !self.logits.is_null() {
            // SAFETY: plain FFI sync; in-flight kernels may still read the buffers.
            unsafe { laiath_kernels::gpu::laiath_gpu_sync() };
            if drain_timed() == 0 {
                self.free();
            }
        }
    }
}

/// `PrefetchOverlay::try_new` error: the prefetch copy engine / worker could not be created (plan §12.3 / §13.3).
#[derive(Debug)]
pub struct NoCopyEngine;

impl std::fmt::Display for NoCopyEngine {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str("no_copy_engine")
    }
}

impl std::error::Error for NoCopyEngine {}

/// Device overlay of plan §3.4: tag/used/plan/pf words and a `2 x P` staging ring of `slot_bytes` slots. Owned by
/// `DeviceTable`; never touches the expert table (DA-1). Every free drains the side queue first (DA-3 site 4).
#[cfg(feature = "sycl")]
pub struct PrefetchOverlay {
    tags: *mut u64,
    used: *mut u32,
    /// HOST USM `u64[4P]` mirror (`[src(2P), ready_tag(2P)]`, WP-Oa hand-off): written by the prefetch worker.
    plan: *mut u64,
    plan_buf: Option<laiath_kernels::gpu::HostBuffer>,
    pf: *mut u32,
    slots: *mut u8,
    tier_engine: &'static str,
    p: usize,
    slot_bytes: usize,
    generation: u32,
    fold: PfFold,
    err: PfDisable,
    /// Table forwards seen (drives the patch-verify cadence).
    forwards: u64,
}

#[cfg(feature = "sycl")]
impl PrefetchOverlay {
    fn alloc_zero(bytes: usize) -> *mut u8 {
        let p = laiath_kernels::gpu::raw_malloc_device_only(bytes);
        if !p.is_null() {
            let z = vec![0u8; bytes];
            if laiath_kernels::gpu::raw_memcpy_h2d(p, z.as_ptr(), bytes) != 0 {
                laiath_kernels::gpu::raw_free_tracked(p, bytes);
                return std::ptr::null_mut();
            }
        }
        p
    }

    /// `plan` is host USM `u64[4P]`. Initializes the prefetch engine (copy-engine queue + worker): [`NoCopyEngine`] when
    /// unavailable (caller prints `reason=no_copy_engine`); fails otherwise (caller prints `source=alloc`) when any
    /// allocation fails.
    pub fn try_new(p: usize, slot_bytes: usize) -> anyhow::Result<Self> {
        anyhow::ensure!((1..=laiath_kernels::gpu::PREFETCH_MAX_P).contains(&p) && slot_bytes > 0, "prefetch overlay: bad shape p={p} slot_bytes={slot_bytes}");
        if laiath_kernels::gpu::raw_moe_prefetch_init() < 0 {
            return Err(NoCopyEngine.into());
        }
        let tier_engine = if laiath_kernels::gpu::raw_moe_prefetch_tier_engine() == 0 { "same" } else { "distinct" };
        let n = 2 * p;
        let mut o = Self {
            tags: std::ptr::null_mut(),
            used: std::ptr::null_mut(),
            plan: std::ptr::null_mut(),
            plan_buf: None,
            pf: std::ptr::null_mut(),
            slots: std::ptr::null_mut(),
            tier_engine,
            p,
            slot_bytes,
            generation: 1,
            fold: PfFold::default(),
            err: PfDisable::default(),
            forwards: 0,
        };
        o.tags = Self::alloc_zero(n * 8) as *mut u64;
        o.used = Self::alloc_zero(n * 4) as *mut u32;
        if let Ok(b) = laiath_kernels::gpu::HostBuffer::new(2 * n * 8) {
            // SAFETY: `b` owns 4P u64 of host USM.
            unsafe { std::ptr::write_bytes(b.as_mut_ptr(), 0, 2 * n * 8) };
            o.plan = b.as_mut_ptr() as *mut u64;
            o.plan_buf = Some(b);
        }
        o.pf = Self::alloc_zero(16) as *mut u32;
        o.slots = laiath_kernels::gpu::raw_malloc_device_only(n * slot_bytes);
        // A partial allocation is released by Drop.
        anyhow::ensure!(
            !o.tags.is_null() && !o.used.is_null() && !o.plan.is_null() && !o.pf.is_null() && !o.slots.is_null(),
            "prefetch overlay alloc failed (p={p} slot_bytes={slot_bytes})"
        );
        Ok(o)
    }

    pub fn p(&self) -> usize {
        self.p
    }

    pub fn slot_bytes(&self) -> usize {
        self.slot_bytes
    }

    /// `same` / `distinct`: the prefetch copy engine vs the tier copy queue's engine (init line `tier_engine=`).
    pub fn tier_engine(&self) -> &'static str {
        self.tier_engine
    }

    /// Stages skipped on a full job FIFO.
    pub fn skipped(&self) -> u64 {
        self.err.skipped()
    }

    pub fn generation(&self) -> u32 {
        self.generation
    }

    pub fn slots_ptr(&self) -> *const u8 {
        self.slots
    }

    pub fn forwards(&self) -> u64 {
        self.forwards
    }

    /// Prefetch is live until the first stage/patch FFI error or a drain timeout.
    pub fn live(&self) -> bool {
        !self.err.is_disabled() && !drain_stats().timed_out()
    }

    /// Per-forward bump (`table_maintain` new_forward): older tags stop matching.
    pub fn new_forward(&mut self) {
        self.generation = next_generation(self.generation);
        self.forwards += 1;
    }

    /// DA-3: wait for every side-queue submission.
    /// Returns the drain rc (`1` = timeout: prefetch is then off and nothing may be freed).
    pub fn drain() -> i32 {
        drain_timed()
    }

    fn note_line(line: Option<String>) {
        if let Some(line) = line {
            eprintln!("{line}");
            crate::model::expert_ssd_store::set_table_prefetch_enabled(false);
        }
    }

    /// Latch prefetch off for the process (RT-92: a dual-route fallback); same effect and log line as a stage error.
    pub fn latch_off(&mut self, what: &str) {
        self.note_rc(what, -1);
    }

    fn note_rc(&mut self, what: &str, rc: i32) -> bool {
        Self::note_line(self.err.note_rc(what, rc));
        rc == 0
    }

    /// Enqueue the stage of layer `target` (side queue, depends on the main-queue marker taken inside the FFI).
    /// `pred_idx`/`pred_wgt` are the predictor's device outputs. `min_wgt`: plan §12.4 (`PREFETCH_MIN_WGT` in production).
    /// rc 1 (job FIFO full) counts a skip and stays on. False = error (prefetch then disabled).
    #[allow(clippy::too_many_arguments)]
    pub fn stage(
        &mut self, table_layer: *const u64, pred_idx: *const i32, pred_wgt: *const f32, n_tok: usize, n_used: usize,
        target: usize, n_experts: usize, vram_lo: u64, vram_hi: u64, min_wgt: f32,
    ) -> bool {
        let rc = laiath_kernels::gpu::raw_moe_prefetch_stage(&laiath_kernels::gpu::PrefetchStage {
            table_layer,
            pred_idx,
            pred_wgt,
            n_tok,
            n_used,
            key_base: (target * n_experts) as u32,
            vram_lo,
            vram_hi,
            tags: self.tags,
            used: self.used,
            plan: self.plan,
            slots: self.slots,
            slot_bytes: self.slot_bytes,
            p: self.p,
            parity: target % 2,
            generation: self.generation,
            pf: self.pf,
            min_wgt,
        });
        Self::note_line(self.err.note_stage_rc(rc));
        rc == 0 || rc == 1
    }

    /// Main-queue patch of layer `layer`'s resolved `ptrs` (after the resolve; plane layout `ptrs + p * n_total`).
    #[allow(clippy::too_many_arguments)]
    pub fn patch(
        &mut self, ptrs: *mut u64, n_total: usize, cap_total: usize, topk_idx: *const i32, plane_offs: &[u64], layer: usize,
        n_experts: usize, vram_lo: u64, vram_hi: u64,
    ) -> bool {
        let rc = laiath_kernels::gpu::raw_moe_prefetch_patch(&laiath_kernels::gpu::PrefetchPatch {
            ptrs,
            n_total,
            cap_total,
            topk_idx,
            plane_offs,
            key_base: (layer * n_experts) as u32,
            vram_lo,
            vram_hi,
            tags: self.tags,
            used: self.used,
            slots: self.slots,
            slot_bytes: self.slot_bytes,
            p: self.p,
            parity: layer % 2,
            generation: self.generation,
            pf: self.pf,
        });
        self.note_rc("patch", rc)
    }

    /// Device read-back of the whole overlay (drains the side queue first); tests and the verify paths.
    pub fn read_state(&self) -> Option<OvModel> {
        if Self::drain() != 0 {
            return None;
        }
        // SAFETY: plain FFI sync.
        unsafe { laiath_kernels::gpu::laiath_gpu_sync() };
        let n = 2 * self.p;
        let mut o = OvModel::new(self.p);
        let mut pf = [0u32; 4];
        let ok = laiath_kernels::gpu::raw_memcpy_d2h(o.tags.as_mut_ptr() as *mut u8, self.tags as *const u8, n * 8) == 0
            && laiath_kernels::gpu::raw_memcpy_d2h(o.used.as_mut_ptr() as *mut u8, self.used as *const u8, n * 4) == 0
            && {
                // SAFETY: `plan` is host USM of 4P u64; the worker is drained.
                unsafe { std::ptr::copy_nonoverlapping(self.plan as *const u64, o.plan.as_mut_ptr(), n) };
                true
            }
            && laiath_kernels::gpu::raw_memcpy_d2h(pf.as_mut_ptr() as *mut u8, self.pf as *const u8, 16) == 0;
        o.pf = pf;
        ok.then_some(o)
    }

    /// Request-end fold (DA-3 site 3): drain, read `pf`, fold into the totals. Returns the delta added
    /// (`None` on a read error).
    pub fn fold_counters(&mut self) -> Option<[u64; 4]> {
        let st = self.read_state()?;
        self.fold.fold(st.pf, true)
    }

    /// Cumulative folded `[issued, useful, late, wasted]`.
    pub fn totals(&self) -> [u64; 4] {
        self.fold.totals
    }

    /// Copy `slot_bytes` of ring slot `j` to the host (after a drain + sync).
    pub fn read_slot(&self, j: usize) -> Option<Vec<u8>> {
        let mut v = vec![0u8; self.slot_bytes];
        let src = self.slots.wrapping_add(j * self.slot_bytes);
        (laiath_kernels::gpu::raw_memcpy_d2h(v.as_mut_ptr(), src as *const u8, self.slot_bytes) == 0).then_some(v)
    }

    /// Test only (WP-S1q35c): the device address range `[lo, hi)` of the `2 x P` staging ring.
    #[cfg(test)]
    pub(crate) fn ring_range(&self) -> (u64, u64) {
        let lo = self.slots as u64;
        (lo, lo + (2 * self.p * self.slot_bytes) as u64)
    }
}

#[cfg(feature = "sycl")]
impl Drop for PrefetchOverlay {
    fn drop(&mut self) {
        // DA-3 site 4: a pending stage writes tags/used/plan/slots/pf and reads the plan. After a drain timeout the
        // worker may still touch them: never free (plan 13.3).
        let drained = Self::drain() == 0;
        // SAFETY: plain FFI sync.
        unsafe { laiath_kernels::gpu::laiath_gpu_sync() };
        if !drained || !free_allowed(&drain_stats()) {
            std::mem::forget(self.plan_buf.take());
            return;
        }
        let n = 2 * self.p;
        for (p, b) in [
            (self.tags as *mut u8, n * 8),
            (self.used as *mut u8, n * 4),
            (self.pf as *mut u8, 16),
            (self.slots, n * self.slot_bytes),
        ] {
            if !p.is_null() {
                laiath_kernels::gpu::raw_free_tracked(p, b);
            }
        }
    }
}

// ---------------------------------------------------------------------------------------------
// MiniCPM5 S5 predictor prefetch (S1 quality WP4, plan.md §C-PF). Host only: the decode layer loop
// feeds `ffn_norm` rows in and calls `Mc5AosSlotPool::prefetch` with the predicted set itself.
// ---------------------------------------------------------------------------------------------
use super::router_predictor as mc5_rp;

/// Load-time resolve of the two knobs (`LAIATH_MC5_PREFETCH`, `LAIATH_MC5_PREDICTOR_GGUF`).
/// `Ok(None)` = prefetch off (no predictor is loaded); `Ok(Some(path))` = on with the predictor path.
/// On with offload off, or on without a predictor path, is a load error (no silent off).
pub fn mc5_prefetch_resolve(
    prefetch_env: Option<&str>,
    offload_on: bool,
    predictor_path: Option<&str>,
) -> anyhow::Result<Option<String>> {
    if prefetch_env != Some("1") {
        return Ok(None);
    }
    if !offload_on {
        anyhow::bail!("LAIATH_MC5_PREFETCH=1 needs MiniCPM5 expert offload, but offload is off");
    }
    match predictor_path.map(str::trim).filter(|p| !p.is_empty()) {
        Some(p) => Ok(Some(p.to_string())),
        None => anyhow::bail!("LAIATH_MC5_PREFETCH=1 needs LAIATH_MC5_PREDICTOR_GGUF=<predictor gguf>"),
    }
}

/// Load-time resolve of `LAIATH_MC5_PREFETCH_VERIFY` (S1 quality WP3, plan.md C-VPF): not "1" ->
/// off; "1" needs the S5 prefetch itself on (no silent off); else on. Default off.
pub fn mc5_prefetch_verify_resolve(env: Option<&str>, prefetch_on: bool) -> anyhow::Result<bool> {
    if env != Some("1") {
        return Ok(false);
    }
    if !prefetch_on {
        anyhow::bail!("LAIATH_MC5_PREFETCH_VERIFY=1 needs LAIATH_MC5_PREFETCH=1 (verify-route prefetch uses the S5 predictor)");
    }
    Ok(true)
}

/// Pure helper of `Mc5PfRuntime::commit_verify`: the first `n` rows (clamped to the buffer length)
/// in order; `pending` is always left empty (the rest are dropped).
pub fn mc5_take_committed<T>(pending: &mut Vec<T>, n: usize) -> Vec<T> {
    let n = n.min(pending.len());
    let mut all = std::mem::take(pending);
    all.truncate(n);
    all
}

/// Decode-context gate (DA-7 [invariant]): the hook runs only for single-session AR decode.
/// `ar_ok` is `DecodeOpts::mc5_prefetch_ok` (set only by the AR callers); `m` is the row count of
/// the forward; `verify`, `batched` and `prefill` name the other contexts and each forces it off.
pub fn mc5_prefetch_ctx(on: bool, ar_ok: bool, m: usize, verify: bool, batched: bool, prefill: bool) -> bool {
    on && ar_ok && m == 1 && !verify && !batched && !prefill
}

/// Per-process hook state: the predictor weights, the previous row's all-layer state and the
/// current step's collected norms / real top-k (pushed once per step).
pub struct Mc5PfRuntime {
    pred: mc5_rp::PredictorHost,
    rs: mc5_rp::RowState,
    n_layers: usize,
    norms: Vec<f32>,
    topks: Vec<i32>,
    rows: usize,
    last_pos: Option<usize>,
    /// Verify rows of the current forward (all-layer norms, all-layer top-k), pushed to `rs` only
    /// by `commit_verify` for the committed prefix (C-VPF).
    pending: Vec<(Vec<f32>, Vec<i32>)>,
    verify_pos: usize,
}

impl Mc5PfRuntime {
    pub fn new(pred: mc5_rp::PredictorHost, n_layers: usize) -> Self {
        Self {
            pred,
            rs: mc5_rp::RowState::new(n_layers, mc5_rp::N_EMBD, mc5_rp::TOP_K),
            n_layers,
            norms: vec![0.0; n_layers * mc5_rp::N_EMBD],
            topks: vec![0; n_layers * mc5_rp::TOP_K],
            rows: 0,
            last_pos: None,
            pending: Vec::new(),
            verify_pos: 0,
        }
    }

    /// Start of a decode step at `pos`. A step that does not directly follow the last pushed row
    /// (new sequence, prefill in between, or a failed step) resets the row state. Returns whether
    /// a previous adjacent row exists, i.e. whether this step may score and prefetch; the first
    /// decode row of a sequence returns false (RowState has no t-1).
    pub fn begin_step(&mut self, pos: usize) -> bool {
        if self.last_pos.map(|p| p + 1) != Some(pos) {
            self.rs.reset();
            self.rows = 0;
        }
        self.rows >= 1
    }

    /// Sequence start: drop the previous row state so the next decode row is a first row.
    pub fn reset_row(&mut self) {
        self.rs.reset();
        self.rows = 0;
        self.last_pos = None;
    }

    /// Store block `il`'s `ffn_norm` row of the current step.
    pub fn record_norm(&mut self, il: usize, x: &[f32]) {
        self.norms[il * mc5_rp::N_EMBD..(il + 1) * mc5_rp::N_EMBD].copy_from_slice(x);
    }

    /// Predicted top-16 of block `il + 1` from block `il`'s current `ffn_norm` (recorded) and the
    /// previous row's `ffn_norm` of block `il + 1` (`cur_norm`: during step t the pushed state is
    /// row t-1, so `RowState::y` would be row t-2). `None` outside the predictor's blocks or on
    /// the first decode row.
    pub fn predict(&self, il: usize) -> Option<Vec<usize>> {
        self.predict_from(il, &self.norms[il * mc5_rp::N_EMBD..(il + 1) * mc5_rp::N_EMBD])
    }

    fn predict_from(&self, il: usize, x: &[f32]) -> Option<Vec<usize>> {
        let b = il + 1;
        if self.rows < 1 || b < self.pred.first || b > self.pred.last || b >= self.n_layers {
            return None;
        }
        let (w, w2, bias) = self.pred.block(b);
        let y = self.rs.cur_norm(b);
        let tk = mc5_rp::cpu_topk(w, Some(w2), bias, x, Some(y), mc5_rp::TOP_K);
        Some(tk.ids.iter().map(|&e| e as usize).collect())
    }

    /// Start of a verify forward of `m` rows at `pos_start` (C-VPF): drop stale pending rows, reset
    /// the row state when `pos_start` does not directly follow the last committed row, size pending.
    pub fn verify_begin(&mut self, pos_start: usize, m: usize) {
        self.pending.clear();
        if self.last_pos.map(|p| p + 1) != Some(pos_start) {
            self.rs.reset();
            self.rows = 0;
        }
        self.verify_pos = pos_start;
        let (nl, ne, k) = (self.n_layers, mc5_rp::N_EMBD, mc5_rp::TOP_K);
        self.pending = (0..m).map(|_| (vec![0.0; nl * ne], vec![0; nl * k])).collect();
    }

    /// Store block `il` of every pending row (`norms_m` is `[m * N_EMBD]`, `topk_m` is `[m * TOP_K]`)
    /// and return the predicted ids of block `il + 1` for row 0 (its own norm of block `il` and the
    /// last committed row's norm of block `il + 1`). `None` on the first row of a sequence, on the
    /// last layer, or when the shapes do not match the pending buffer. Never touches `rs`.
    pub fn verify_record(&mut self, il: usize, norms_m: &[f32], topk_m: &[i32]) -> Option<Vec<i32>> {
        let (ne, k) = (mc5_rp::N_EMBD, mc5_rp::TOP_K);
        let m = self.pending.len();
        if m == 0 || il >= self.n_layers || norms_m.len() != m * ne || topk_m.len() != m * k {
            return None;
        }
        for (r, (n, t)) in self.pending.iter_mut().enumerate() {
            n[il * ne..(il + 1) * ne].copy_from_slice(&norms_m[r * ne..(r + 1) * ne]);
            t[il * k..(il + 1) * k].copy_from_slice(&topk_m[r * k..(r + 1) * k]);
        }
        self.predict_from(il, &norms_m[..ne]).map(|v| v.into_iter().map(|e| e as i32).collect())
    }

    /// End of the round: push the first `n` pending rows to `RowState` in order, drop the rest.
    /// Returns `(committed, dropped)`; pending is empty afterwards.
    pub fn commit_verify(&mut self, n: usize) -> (usize, usize) {
        let total = self.pending.len();
        let kept = mc5_take_committed(&mut self.pending, n);
        for (norm, topk) in &kept {
            self.rs.push(norm, topk);
        }
        if !kept.is_empty() {
            self.rows += kept.len();
            self.last_pos = Some(self.verify_pos + kept.len() - 1);
        }
        (kept.len(), total - kept.len())
    }

    /// Store block `il`'s real router top-16 of the current step.
    pub fn record_topk(&mut self, il: usize, ids: &[i32]) {
        self.topks[il * mc5_rp::TOP_K..(il + 1) * mc5_rp::TOP_K].copy_from_slice(&ids[..mc5_rp::TOP_K]);
    }

    /// End of the step at `pos`: push the collected all-layer row (once per step).
    pub fn end_step(&mut self, pos: usize) {
        self.rs.push(&self.norms, &self.topks);
        self.rows += 1;
        self.last_pos = Some(pos);
    }
}

static MC5_PF_ON: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);
static MC5_PF: std::sync::Mutex<Option<Mc5PfRuntime>> = std::sync::Mutex::new(None);

/// True once `mc5_prefetch_init` loaded a predictor (the single prefetch gate; feeds the
/// `MC5-OFFLOAD-STATE ... prefetch=<0|1>` load line).
pub fn mc5_prefetch_on() -> bool {
    MC5_PF_ON.load(std::sync::atomic::Ordering::Relaxed)
}

/// Load-time init (reads both knobs once). Off: no predictor load, returns false. On: loads and
/// validates the predictor against the target (`PredictorHost::load` error text on a missing or
/// mismatching file) and returns true. Errors when on with offload off or without a path.
pub fn mc5_prefetch_init(offload_on: bool, n_layers: usize, dims: mc5_rp::TargetDims) -> anyhow::Result<bool> {
    let env = std::env::var("LAIATH_MC5_PREFETCH").ok();
    let path = std::env::var("LAIATH_MC5_PREDICTOR_GGUF").ok();
    let Some(path) = mc5_prefetch_resolve(env.as_deref(), offload_on, path.as_deref())? else {
        MC5_PF_ON.store(false, std::sync::atomic::Ordering::Relaxed);
        return Ok(false);
    };
    let pred = mc5_rp::PredictorHost::load(&path, &dims)?;
    *MC5_PF.lock().map_err(|_| anyhow::anyhow!("MC5 prefetch state lock poisoned"))? =
        Some(Mc5PfRuntime::new(pred, n_layers));
    MC5_PF_ON.store(true, std::sync::atomic::Ordering::Relaxed);
    Ok(true)
}

/// Run `f` on the hook state; `None` when prefetch is off or the lock is poisoned.
pub fn mc5_prefetch_with<R>(f: impl FnOnce(&mut Mc5PfRuntime) -> R) -> Option<R> {
    let mut g = MC5_PF.lock().ok()?;
    g.as_mut().map(f)
}

/// Slot ids for `ids`, same order (DA-3 [invariant]); -1 for an id with no slot. Host-compiled so the
/// order rule is unit-tested without `--features sycl`; `Mc5AosSlotPool::remap` calls it.
pub fn mc5_remap_slots(slot_of: &std::collections::HashMap<usize, usize>, ids: &[usize]) -> Vec<i32> {
    ids.iter().map(|e| slot_of.get(e).map_or(-1, |&s| s as i32)).collect()
}

/// Distinct expert ids of a routed-id block, first-seen order (plan.md §15.1, RT-28). Host-compiled
/// so the dedup is unit-tested without `--features sycl`; the MiniCPM5 offload arm calls it.
pub fn mc5_distinct_experts(ids: &[i32]) -> Vec<usize> {
    let mut real: Vec<usize> = Vec::with_capacity(ids.len().min(64));
    for &e in ids {
        if !real.contains(&(e as usize)) { real.push(e as usize); }
    }
    real
}

// ---- S1 quality WP2: verify scope, verify-prefetch counters, MC5-POOL line (plan.md §C-SCOPE/§C-POOL) ----

thread_local! {
    static MC5_IN_VERIFY: std::cell::Cell<bool> = const { std::cell::Cell::new(false) };
}
static MC5_VERIFY_FORWARDS: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
static MC5_VPF_COMMITTED: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
static MC5_VPF_DROPPED: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);

/// RAII marker of one batched verify forward on this thread; drop restores the previous flag.
/// The outermost `enter()` (previous flag false) counts one forward in `mc5_verify_forwards()`.
pub struct Mc5VerifyScope {
    prev: bool,
}

impl Mc5VerifyScope {
    pub fn enter() -> Self {
        let prev = MC5_IN_VERIFY.with(|c| c.replace(true));
        if !prev {
            MC5_VERIFY_FORWARDS.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
            MC5_VERIFY_HOOK.with(|c| c.set(None));
        }
        Self { prev }
    }
}

impl Drop for Mc5VerifyScope {
    fn drop(&mut self) {
        MC5_IN_VERIFY.with(|c| c.set(self.prev));
    }
}

/// True while this thread is inside a `Mc5VerifyScope`.
pub fn mc5_in_verify() -> bool {
    MC5_IN_VERIFY.with(|c| c.get())
}

static MC5_VPF_ON: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);

thread_local! {
    /// Position of the next verify forward, set by the speculative driver (`mc5_verify_set_pos`).
    static MC5_VERIFY_POS: std::cell::Cell<Option<usize>> = const { std::cell::Cell::new(None) };
    /// Per verify forward: `None` = not yet begun, `Some(active)` = begun (active = hook records rows).
    static MC5_VERIFY_HOOK: std::cell::Cell<Option<bool>> = const { std::cell::Cell::new(None) };
}

/// True when `LAIATH_MC5_PREFETCH_VERIFY=1` resolved on at load.
pub fn mc5_vpf_on() -> bool {
    MC5_VPF_ON.load(std::sync::atomic::Ordering::Relaxed)
}

/// Load-time init: resolve the verify-prefetch knob (needs the S5 prefetch on).
pub fn mc5_prefetch_verify_init(prefetch_on: bool) -> anyhow::Result<bool> {
    let env = std::env::var("LAIATH_MC5_PREFETCH_VERIFY").ok();
    let on = mc5_prefetch_verify_resolve(env.as_deref(), prefetch_on)?;
    MC5_VPF_ON.store(on, std::sync::atomic::Ordering::Relaxed);
    Ok(on)
}

/// The speculative driver names the absolute position of the verify forward it is about to run.
pub fn mc5_verify_set_pos(pos_start: usize) {
    MC5_VERIFY_POS.with(|c| c.set(Some(pos_start)));
}

/// First MoE layer of a verify forward calls this with its row count `m`: begins the pending
/// buffer once per forward and returns whether the hook records rows (knob on, predictor loaded,
/// a position was named). Later layers of the same forward get the cached answer.
pub fn mc5_verify_hook_begin(m: usize) -> bool {
    if let Some(a) = MC5_VERIFY_HOOK.with(|c| c.get()) {
        return a;
    }
    let active = match MC5_VERIFY_POS.with(|c| c.take()) {
        Some(p) => mc5_prefetch_with(|rt| rt.verify_begin(p, m)).is_some(),
        None => false,
    };
    MC5_VERIFY_HOOK.with(|c| c.set(Some(active)));
    active
}

/// After the round commit: keep the first `n` verify rows in the predictor state and count
/// committed + dropped. No-op with the knob off.
pub fn mc5_vpf_commit(n: usize) {
    if !mc5_vpf_on() {
        return;
    }
    if let Some((c, d)) = mc5_prefetch_with(|rt| rt.commit_verify(n)) {
        mc5_vpf_add(c as u64, d as u64);
    }
}

/// Process-wide count of outermost verify-scope entries (verify forwards).
pub fn mc5_verify_forwards() -> u64 {
    MC5_VERIFY_FORWARDS.load(std::sync::atomic::Ordering::Relaxed)
}

/// Verify-prefetch rows kept (`committed`) and dropped (`dropped`) at commit time.
pub fn mc5_vpf_add(committed: u64, dropped: u64) {
    MC5_VPF_COMMITTED.fetch_add(committed, std::sync::atomic::Ordering::Relaxed);
    MC5_VPF_DROPPED.fetch_add(dropped, std::sync::atomic::Ordering::Relaxed);
}

pub fn mc5_vpf_counts() -> (u64, u64) {
    (
        MC5_VPF_COMMITTED.load(std::sync::atomic::Ordering::Relaxed),
        MC5_VPF_DROPPED.load(std::sync::atomic::Ordering::Relaxed),
    )
}

/// Per-request delta of the MiniCPM5 pool counters; `line` renders the `MC5-POOL` log line.
#[derive(Copy, Clone, Debug, Default, PartialEq)]
pub struct Mc5PoolDelta {
    pub blocks: u64,
    pub rows: u64,
    pub verify_blocks: u64,
    pub verify_rows: u64,
    pub hit_num: u64,
    pub hit_den: u64,
    pub cov_num: u64,
    pub cov_den: u64,
    pub stall_ms: f64,
    pub issued: u64,
    pub useful: u64,
    pub wasted: u64,
    pub verify_forwards: u64,
    pub verify_chunks: u64,
    pub evictions: u64,
    pub verify_issued: u64,
    pub dec_hit_num: u64,
    pub dec_hit_den: u64,
    pub dec_cov_num: u64,
    pub dec_cov_den: u64,
    pub vpf_committed: u64,
    pub vpf_dropped: u64,
    pub moe_layers: u64,
    pub verify_experts: u64,
}

impl Mc5PoolDelta {
    pub fn line(&self, path: &str) -> String {
        let rate = |n: u64, d: u64| if d == 0 { 0.0 } else { n as f64 / d as f64 };
        format!(
            "[LAIATH] MC5-POOL path={path} blocks={} rows={} verify_blocks={} verify_rows={} \
             hit={:.4} coverage={:.4} stall_ms={:.1} issued={} useful={} wasted={} \
             verify_forwards={} verify_chunks={} evictions={} verify_issued={} \
             dec_hit={:.4} dec_coverage={:.4} vpf_committed={} vpf_dropped={} moe_layers={} tier=host-dram verify_experts={}",
            self.blocks, self.rows, self.verify_blocks, self.verify_rows,
            rate(self.hit_num, self.hit_den), rate(self.cov_num, self.cov_den), self.stall_ms,
            self.issued, self.useful, self.wasted,
            self.verify_forwards, self.verify_chunks, self.evictions, self.verify_issued,
            rate(self.dec_hit_num, self.dec_hit_den), rate(self.dec_cov_num, self.dec_cov_den),
            self.vpf_committed, self.vpf_dropped, self.moe_layers, self.verify_experts,
        )
    }
}

/// WP-S1q35c (test only): number of `i` in `k..p0.len()` with `lo <= p0[i] < hi` (rows t >= 1 whose resolved plane-0
/// pointer lies inside the staging ring). Plain `cfg(test)`: compiles without the `sycl` feature.
#[cfg(test)]
pub(crate) fn ring_t12_count(p0: &[u64], k: usize, lo: u64, hi: u64) -> usize {
    p0.iter().skip(k).filter(|&&p| p >= lo && p < hi).count()
}

#[cfg(test)]
mod tests {
    use super::*;

    /// WP-S1q35c U2: only rows t >= 1 (index >= k) inside `[lo, hi)` count; `hi` is excluded.
    #[laiath_test_macros::laiath_test(
        wl="ALL", suite="Pre-Checkin,CI", tier="T1", status="active", needs_gpu="no",
        model="model-agnostic", feature="moe-ssd-offload", exe="none", api="none",
        judgment="deterministic-assert",
    )]
    #[test]
    fn ring_t12_count_table() {
        let (lo, hi) = (1000u64, 2000u64);
        let p0 = [1500, 1500, 5000, 1500, lo - 1, hi];
        assert_eq!(ring_t12_count(&p0, 2, lo, hi), 1);
        assert_eq!(ring_t12_count(&[], 2, lo, hi), 0);
        assert_eq!(ring_t12_count(&[1500; 6], 2, lo, hi), 4);
    }

    /// S1 quality WP2 (V02, §C-SCOPE): the flag is set inside the scope and restored on drop, a
    /// nested enter keeps it set after its own drop, and only the outermost enter counts a forward.
    /// Positive control: with the scope dropped the flag is false again.
    #[laiath_test_macros::laiath_test(
        wl="ALL", suite="Pre-Checkin,CI", tier="T1", status="active", needs_gpu="no",
        model="model-agnostic", feature="moe-ssd-offload", exe="none", api="none",
        judgment="deterministic-assert",
    )]
    #[test]
    fn mc5_verify_scope_sets_and_clears() {
        assert!(!mc5_in_verify());
        let f0 = mc5_verify_forwards();
        {
            let _outer = Mc5VerifyScope::enter();
            assert!(mc5_in_verify());
            assert_eq!(mc5_verify_forwards(), f0 + 1, "outer enter counts one forward");
            {
                let _inner = Mc5VerifyScope::enter();
                assert!(mc5_in_verify());
                assert_eq!(mc5_verify_forwards(), f0 + 1, "nested enter counts none");
            }
            assert!(mc5_in_verify(), "inner drop restores the outer (true) flag");
        }
        assert!(!mc5_in_verify(), "outer drop clears the flag");
        let _again = Mc5VerifyScope::enter();
        assert_eq!(mc5_verify_forwards(), f0 + 2, "a second outer enter counts again");
    }

    /// S1 quality WP2 (V02, §C-POOL): exact MC5-POOL text for a filled delta; every rate is 0.0000
    /// for a zero denominator (positive control: the default delta).
    #[laiath_test_macros::laiath_test(
        wl="ALL", suite="Pre-Checkin,CI", tier="T1", status="active", needs_gpu="no",
        model="model-agnostic", feature="moe-ssd-offload", exe="none", api="none",
        judgment="deterministic-assert",
    )]
    #[test]
    fn mc5_pool_line_format() {
        let d = Mc5PoolDelta {
            blocks: 54, rows: 100, verify_blocks: 27, verify_rows: 80,
            hit_num: 3, hit_den: 4, cov_num: 1, cov_den: 3, stall_ms: 12.34,
            issued: 7, useful: 5, wasted: 2, verify_forwards: 1, verify_chunks: 31,
            evictions: 9, verify_issued: 4,
            dec_hit_num: 1, dec_hit_den: 2, dec_cov_num: 2, dec_cov_den: 8,
            vpf_committed: 6, vpf_dropped: 3, moe_layers: 27,
            verify_experts: 500,
        };
        assert_eq!(
            d.line("dspark"),
            "[LAIATH] MC5-POOL path=dspark blocks=54 rows=100 verify_blocks=27 verify_rows=80 \
             hit=0.7500 coverage=0.3333 stall_ms=12.3 issued=7 useful=5 wasted=2 \
             verify_forwards=1 verify_chunks=31 evictions=9 verify_issued=4 \
             dec_hit=0.5000 dec_coverage=0.2500 vpf_committed=6 vpf_dropped=3 moe_layers=27 tier=host-dram verify_experts=500"
        );
        assert_eq!(
            Mc5PoolDelta::default().line("ar"),
            "[LAIATH] MC5-POOL path=ar blocks=0 rows=0 verify_blocks=0 verify_rows=0 \
             hit=0.0000 coverage=0.0000 stall_ms=0.0 issued=0 useful=0 wasted=0 \
             verify_forwards=0 verify_chunks=0 evictions=0 verify_issued=0 \
             dec_hit=0.0000 dec_coverage=0.0000 vpf_committed=0 vpf_dropped=0 moe_layers=0 tier=host-dram verify_experts=0"
        );
    }

    /// S1 perf WP-SR1 (V11, RT-28): dedup table. Positive control: identical rows collapse to 16 (a
    /// non-deduplicating count would give 64).
    #[laiath_test_macros::laiath_test(
        wl="ALL", suite="Pre-Checkin,CI", tier="T1", status="active", needs_gpu="no",
        model="model-agnostic", feature="moe-ssd-offload", exe="none", api="none",
        judgment="deterministic-assert",
    )]
    #[test]
    fn mc5_distinct_experts_table() {
        let row: Vec<i32> = (0..16).collect();
        let same: Vec<i32> = row.iter().chain(&row).chain(&row).chain(&row).copied().collect();
        assert_eq!(mc5_distinct_experts(&same).len(), 16);
        let disjoint: Vec<i32> = (0..64).collect();
        assert_eq!(mc5_distinct_experts(&disjoint).len(), 64);
        let overlap: Vec<i32> = (0..16).chain(8..24).collect();
        assert_eq!(mc5_distinct_experts(&overlap).len(), 24);
        assert_eq!(mc5_distinct_experts(&[5, 3, 5, 9, 3, 1]), vec![5, 3, 9, 1]);
    }

    #[laiath_test_macros::laiath_test(
        wl="ALL", suite="Pre-Checkin,CI", tier="T1", status="active", needs_gpu="no",
        model="model-agnostic", feature="moe-ssd-offload", exe="none", api="none",
        judgment="deterministic-assert",
    )]
    #[test]
    fn mc5_prefetch_verify_resolve_table() {
        assert!(!mc5_prefetch_verify_resolve(None, true).unwrap());
        assert!(!mc5_prefetch_verify_resolve(Some("0"), true).unwrap());
        assert!(!mc5_prefetch_verify_resolve(Some(""), false).unwrap());
        assert!(mc5_prefetch_verify_resolve(Some("1"), true).unwrap());
        let e = mc5_prefetch_verify_resolve(Some("1"), false).unwrap_err().to_string();
        assert!(e.contains("LAIATH_MC5_PREFETCH=1"), "{e}");
    }

    #[laiath_test_macros::laiath_test(
        wl="ALL", suite="Pre-Checkin,CI", tier="T1", status="active", needs_gpu="no",
        model="model-agnostic", feature="moe-ssd-offload", exe="none", api="none",
        judgment="deterministic-assert",
    )]
    #[test]
    fn mc5_prefetch_ctx_verify_off() {
        for m in 1..=16usize {
            assert!(!mc5_prefetch_ctx(true, true, m, true, false, false), "verify stays off, m={m}");
        }
        // Positive control: the same call outside verify with m == 1 is on.
        assert!(mc5_prefetch_ctx(true, true, 1, false, false, false));
    }

    #[laiath_test_macros::laiath_test(
        wl="ALL", suite="Pre-Checkin,CI", tier="T1", status="active", needs_gpu="no",
        model="model-agnostic", feature="moe-ssd-offload", exe="none", api="none",
        judgment="deterministic-assert",
    )]
    #[test]
    fn mc5_take_committed_drops_rejected() {
        let mut p: Vec<u32> = (0..5).collect();
        assert_eq!(mc5_take_committed(&mut p, 2), vec![0, 1]);
        assert!(p.is_empty());
        let mut p: Vec<u32> = (0..5).collect();
        assert_eq!(mc5_take_committed(&mut p, 9), vec![0, 1, 2, 3, 4]);
        assert!(p.is_empty());
        let mut p: Vec<u32> = (0..5).collect();
        assert!(mc5_take_committed(&mut p, 0).is_empty());
        assert!(p.is_empty());
    }

    #[laiath_test_macros::laiath_test(
        wl="ALL", suite="Pre-Checkin,CI", tier="T1", status="active", needs_gpu="no",
        model="model-agnostic", feature="moe-ssd-offload", exe="none", api="none",
        judgment="deterministic-assert",
    )]
    #[test]
    fn mc5_pf_commit_verify_keeps_committed() {
        let n = 160 * mc5_rp::N_EMBD;
        let pred = mc5_rp::PredictorHost {
            first: 1, last: 2, w_pred: vec![0f32; 2 * n], w_prev: vec![0f32; 2 * n], bias: vec![0f32; 2 * 160],
        };
        let mut rt = Mc5PfRuntime::new(pred, 3);
        let (ne, k) = (mc5_rp::N_EMBD, mc5_rp::TOP_K);
        // One committed AR-style row so the runtime has rows >= 1 at pos 9.
        for il in 0..3 {
            rt.record_norm(il, &vec![0.5f32; ne]);
            rt.record_topk(il, &[1; 16]);
        }
        rt.end_step(9);
        let p = 10usize;
        rt.verify_begin(p, 6);
        // Row r carries norm value (r + 1) and top-k id (r + 1) in every block.
        for il in 0..3 {
            let norms: Vec<f32> = (0..6).flat_map(|r| vec![(r + 1) as f32; ne]).collect();
            let topk: Vec<i32> = (0..6).flat_map(|r| vec![r + 1; k]).collect();
            rt.verify_record(il, &norms, &topk);
        }
        assert_eq!(rt.rows, 1, "recording never pushes to RowState");
        assert_eq!(rt.commit_verify(2), (2, 4));
        assert!(rt.pending.is_empty());
        assert_eq!(rt.rows, 3, "RowState gained exactly the 2 committed rows");
        assert_eq!(rt.last_pos, Some(p + 1));
        // Rows 0 then 1 in order: cur is row 1, prev (y) is row 0.
        for il in 0..3 {
            assert!(rt.rs.cur_norm(il).iter().all(|&v| v == 2.0), "cur_norm = row 1");
            assert!(rt.rs.y(il).iter().all(|&v| v == 1.0), "y = row 0");
            assert!(rt.rs.real(il).iter().all(|&v| v == 2), "real = row 1");
            assert!(rt.rs.prev_real(il).iter().all(|&v| v == 1), "prev_real = row 0");
        }
        // A second verify_begin at a non-adjacent position resets the row.
        rt.verify_begin(p + 50, 3);
        assert_eq!(rt.rows, 0);
        assert_eq!(rt.pending.len(), 3);
        // Positive control: an adjacent position keeps the row state.
        let mut rt2_rows = rt.rows;
        rt.commit_verify(1);
        rt2_rows += 1;
        assert_eq!(rt.rows, rt2_rows);
        rt.verify_begin(p + 50 + 1, 2);
        assert_eq!(rt.rows, 1, "adjacent pos keeps rows");
    }

    #[laiath_test_macros::laiath_test(
        wl="ALL", suite="Pre-Checkin,CI", tier="T1", status="active", needs_gpu="no",
        model="model-agnostic", feature="moe-ssd-offload", exe="none", api="none",
        judgment="deterministic-assert",
    )]
    #[test]
    fn mc5_remap_slots_order_dups_absent() {
        let slot_of: std::collections::HashMap<usize, usize> =
            [(7, 0), (2, 3), (9, 1), (40, 2)].into_iter().collect();
        let rows: &[(&[usize], &[i32])] = &[
            (&[7, 2, 9, 40], &[0, 3, 1, 2]),
            (&[40, 9, 2, 7], &[2, 1, 3, 0]),
            (&[2, 7, 2], &[3, 0, 3]),
            (&[5, 7, 160], &[-1, 0, -1]),
            (&[], &[]),
        ];
        for (ids, want) in rows {
            let out = mc5_remap_slots(&slot_of, ids);
            assert_eq!(&out[..], *want, "ids {ids:?}");
            assert_eq!(out.len(), ids.len());
        }
    }

    #[laiath_test_macros::laiath_test(
        wl="ALL", suite="Pre-Checkin,CI", tier="T1", status="active", needs_gpu="no",
        model="model-agnostic", feature="moe-ssd-offload", exe="none", api="none",
        judgment="deterministic-assert",
    )]
    #[test]
    fn mc5_prefetch_off_by_default() {
        // Unset / not "1" -> off, no predictor path is even consulted.
        assert_eq!(mc5_prefetch_resolve(None, true, Some("p.gguf")).unwrap(), None);
        assert_eq!(mc5_prefetch_resolve(Some("0"), true, Some("p.gguf")).unwrap(), None);
        assert_eq!(mc5_prefetch_resolve(Some(""), true, None).unwrap(), None);
        // Off also with offload off: nothing to refuse.
        assert_eq!(mc5_prefetch_resolve(None, false, None).unwrap(), None);
        // Positive control: the same arguments with the knob on resolve to the path.
        assert_eq!(
            mc5_prefetch_resolve(Some("1"), true, Some("p.gguf")).unwrap(),
            Some("p.gguf".to_string())
        );
        // No test turns the process gate on, and with it off the ctx is off whatever the caller says.
        assert!(!mc5_prefetch_on());
        assert!(!mc5_prefetch_ctx(mc5_prefetch_on(), true, 1, false, false, false));
        assert!(mc5_prefetch_with(|_| ()).is_none());
    }

    #[laiath_test_macros::laiath_test(
        wl="ALL", suite="Pre-Checkin,CI", tier="T1", status="active", needs_gpu="no",
        model="model-agnostic", feature="moe-ssd-offload", exe="none", api="none",
        judgment="deterministic-assert",
    )]
    #[test]
    fn mc5_prefetch_only_ar_single_session() {
        // (name, ar_ok, m, verify, batched, prefill, want)
        let table: [(&str, bool, usize, bool, bool, bool, bool); 7] = [
            ("ar m=1", true, 1, false, false, false, true),
            ("caller not AR (verify m=1 short-circuit)", false, 1, false, false, false, false),
            ("verify rows", true, 1, true, false, false, false),
            ("verify m>1", true, 4, true, false, false, false),
            ("batched", true, 1, false, true, false, false),
            ("prefill", true, 64, false, false, true, false),
            ("m>1", true, 2, false, false, false, false),
        ];
        for (name, ar_ok, m, verify, batched, prefill, want) in table {
            assert_eq!(mc5_prefetch_ctx(true, ar_ok, m, verify, batched, prefill), want, "{name}");
            // Gate off: never on.
            assert!(!mc5_prefetch_ctx(false, ar_ok, m, verify, batched, prefill), "{name} gate off");
        }
    }

    #[laiath_test_macros::laiath_test(
        wl="ALL", suite="Pre-Checkin,CI", tier="T1", status="active", needs_gpu="no",
        model="model-agnostic", feature="moe-ssd-offload", exe="none", api="none",
        judgment="deterministic-assert",
    )]
    #[test]
    fn mc5_prefetch_predictor_required_when_on() {
        // On + offload off = error.
        let e = mc5_prefetch_resolve(Some("1"), false, Some("p.gguf")).unwrap_err().to_string();
        assert!(e.contains("offload"), "{e}");
        // On + predictor path missing or empty = error.
        assert!(mc5_prefetch_resolve(Some("1"), true, None).is_err());
        assert!(mc5_prefetch_resolve(Some("1"), true, Some("  ")).is_err());
        // On + a predictor file that does not exist = load error from `PredictorHost::load`.
        let dims = mc5_rp::TargetDims { n_embd: 2048, n_expert: 160, top_k: 16, first_moe_block: 1, n_blocks: 28 };
        assert!(mc5_rp::PredictorHost::load("laiath-mc5-predictor-does-not-exist.gguf", &dims).is_err());
    }

    #[laiath_test_macros::laiath_test(
        wl="ALL", suite="Pre-Checkin,CI", tier="T1", status="active", needs_gpu="no",
        model="model-agnostic", feature="moe-ssd-offload", exe="none", api="none",
        judgment="deterministic-assert",
    )]
    #[test]
    fn mc5_prefetch_row_state_y_input() {
        // 3 layers, predictor blocks 1..=2. w_pred = 0; w_prev of experts 100..115 = 1 on every
        // input, so the predicted set is 100..115 only when y carries a positive norm.
        let n = 160 * mc5_rp::N_EMBD;
        let mut w_prev = vec![0f32; 2 * n];
        for blk in 0..2 {
            for e in 100..116 {
                let r = blk * n + e * mc5_rp::N_EMBD;
                w_prev[r..r + mc5_rp::N_EMBD].iter_mut().for_each(|v| *v = 1.0);
            }
        }
        let pred = mc5_rp::PredictorHost { first: 1, last: 2, w_pred: vec![0f32; 2 * n], w_prev, bias: vec![0f32; 2 * 160] };
        let mut rt = Mc5PfRuntime::new(pred, 3);
        let ones = vec![1f32; mc5_rp::N_EMBD];
        let want: Vec<usize> = (100..116).collect();
        // First decode row of a sequence: no t-1, nothing predicted.
        assert!(!rt.begin_step(10));
        rt.record_norm(0, &ones);
        assert_eq!(rt.predict(0), None);
        for il in 0..3 {
            rt.record_norm(il, &ones);
            rt.record_topk(il, &[7; 16]);
        }
        rt.end_step(10);
        // Second row: y of block il+1 is row t-1's norm of that block.
        assert!(rt.begin_step(11));
        rt.record_norm(0, &vec![0f32; mc5_rp::N_EMBD]);
        assert_eq!(rt.predict(0), Some(want.clone()));
        // Last block and out-of-range have no successor.
        rt.record_norm(2, &ones);
        assert_eq!(rt.predict(2), None);
        rt.end_step(11);
        // A non-adjacent position (new sequence) resets: first row again.
        assert!(!rt.begin_step(50));
        assert_eq!(rt.predict(0), None);
    }

    #[laiath_test_macros::laiath_test(
        wl="ALL", suite="Pre-Checkin,CI", tier="T1", status="active", needs_gpu="no",
        model="model-agnostic", feature="moe-ssd-offload", exe="none", api="none",
        judgment="deterministic-assert",
    )]
    #[test]
    fn mc5_pf_reset_row_clears_state() {
        let pred = mc5_rp::PredictorHost {
            first: 1,
            last: 2,
            w_pred: vec![0f32; 2 * 160 * mc5_rp::N_EMBD],
            w_prev: vec![0f32; 2 * 160 * mc5_rp::N_EMBD],
            bias: vec![0f32; 2 * 160],
        };
        let mut rt = Mc5PfRuntime::new(pred, 3);
        let ones = vec![1f32; mc5_rp::N_EMBD];
        assert!(!rt.begin_step(10));
        for il in 0..3 {
            rt.record_norm(il, &ones);
            rt.record_topk(il, &[7; 16]);
        }
        rt.end_step(10);
        // Without a reset the adjacent step would score.
        assert!(rt.begin_step(11));
        rt.reset_row();
        assert!(!rt.begin_step(11), "adjacent pos after reset_row must be a first row");
    }

    #[laiath_test_macros::laiath_test(
        wl="ALL", suite="Pre-Checkin,CI", tier="T1", status="active", needs_gpu="no",
        model="model-agnostic", feature="M2-cache-l2,dgpu-moe-3tier", exe="none", api="none",
        judgment="deterministic-assert",
    )]
    #[test]
    fn pred_route_matrix() {
        for seq_len in [1usize, 3, 6] {
            for has_bf16 in [false, true] {
                for wanted in [false, true] {
                    for live in [false, true] {
                        let want = if !wanted || !live {
                            PredRoute::None
                        } else if seq_len > 1 {
                            PredRoute::DualBatched
                        } else if has_bf16 {
                            PredRoute::DualBf16in
                        } else {
                            PredRoute::Legacy
                        };
                        assert_eq!(pred_route(seq_len, has_bf16, wanted, live), want, "{seq_len} {has_bf16} {wanted} {live}");
                    }
                }
            }
        }
        // bf16 copy is irrelevant for batched; wanted && !live (RT-100) never launches a predictor
        assert_eq!(pred_route(6, true, true, true), PredRoute::DualBatched);
        assert_eq!(pred_route(1, true, true, false), PredRoute::None);
    }

    #[laiath_test_macros::laiath_test(
        wl="ALL", suite="Pre-Checkin,CI", tier="T1", status="active", needs_gpu="no",
        model="model-agnostic", feature="M2-cache-l2,dgpu-moe-3tier", exe="none", api="none",
        judgment="deterministic-assert",
    )]
    #[test]
    fn pred_topk_batched_table() {
        for (n, k) in [(256usize, 8usize), (192, 8), (144, 8)] {
            assert!(pred_topk_batched(n, k), "{n} {k}");
        }
        for (n, k) in [(512usize, 10usize), (512, 8), (256, 10), (128, 8), (0, 8)] {
            assert!(!pred_topk_batched(n, k), "{n} {k}");
        }
        eprintln!("RAN pred_topk_batched_table rows=8");
    }

    #[laiath_test_macros::laiath_test(
        wl="ALL", suite="Pre-Checkin,CI", tier="T1", status="active", needs_gpu="no",
        model="model-agnostic", feature="M2-cache-l2,dgpu-moe-3tier", exe="none", api="none",
        judgment="deterministic-assert",
    )]
    #[test]
    fn pred_route_handout_fail() {
        type Row = (usize, usize);
        // healthy dual: row kept, no latch
        let mut st = PredRouteStats::default();
        st.count_step(PredRoute::DualBf16in);
        let o = try_dual(|| Ok(Some((1usize, 2usize))), |_| 0);
        assert_eq!(st.apply::<Row>(PredRoute::DualBf16in, &o), (Some((1, 2)), false));
        assert_eq!((st.dual_bf16in, st.fallback, st.layer_steps), (1, 0, 1));
        // fake hand-out Err, hand-out None, dual rc -1: fallback (single router), pred_last None, latched, never launches dual
        let cases: [(&str, DualOutcome<Row>, bool); 3] = [
            ("Err", try_dual(|| Err(anyhow::anyhow!("drain timeout")), |_| panic!("dual must not run")), false),
            ("None", try_dual::<Row>(|| Ok(None), |_| panic!("dual must not run")), false),
            ("rc", try_dual(|| Ok(Some((1usize, 2usize))), |_| -1), true),
        ];
        for (name, o, dual_ran) in cases {
            let mut st = PredRouteStats::default();
            st.count_step(PredRoute::DualBatched);
            let DualOutcome::Fallback { reason, .. } = &o else { panic!("{name}: expected fallback") };
            assert_eq!(*reason, if dual_ran { "rc" } else { "handout" }, "{name}");
            let (pred_last, latch) = st.apply::<Row>(PredRoute::DualBatched, &o);
            assert_eq!(pred_last, None, "{name}: pred_last None => table_prefetch_stage never stages");
            assert!(latch, "{name}: overlay latched off");
            assert_eq!((st.fallback, st.dual_batched, st.dual_bf16in, st.layer_steps), (1, 0, 0, 1), "{name}");
        }
        let mut st = PredRouteStats::default();
        st.count_step(PredRoute::Legacy);
        assert!(st.line().ends_with("dual_bf16in=0 dual_batched=0 legacy=1 fallback=0 layer_steps=1"), "{}", st.line());
    }

    #[laiath_test_macros::laiath_test(
        wl="ALL", suite="Pre-Checkin,CI", tier="T1", status="active", needs_gpu="no",
        model="model-agnostic", feature="M2-cache-l2,dgpu-moe-3tier", exe="none", api="none",
        judgment="deterministic-assert",
    )]
    #[test]
    fn predictor_gate_matrix() {
        for streaming in [false, true] {
            for table in [false, true] {
                for enabled in [false, true] {
                    for layer in [0usize, 5, 38, 39] {
                        let want = streaming && table && enabled && layer + 1 < 40;
                        assert_eq!(predictor_wanted(streaming, table, layer, 40, enabled), want, "{streaming} {table} {enabled} {layer}");
                    }
                }
            }
        }
        // prefill (is_streaming_step=false) never predicts, last layer has no next layer
        assert!(!predictor_wanted(false, true, 3, 40, true));
        assert!(!predictor_wanted(true, true, 39, 40, true));
        assert!(predictor_wanted(true, true, 0, 40, true));
        // stage/patch rows (RT-08): prefill, non-table, layer 0 target, past the last layer
        assert!(!stage_wanted(false, true, 3, 40, true, 1, 8) && !patch_wanted(false, true, 3, true));
        assert!(!stage_wanted(true, false, 3, 40, true, 1, 8) && !patch_wanted(true, false, 3, true));
        assert!(!stage_wanted(true, true, 0, 40, true, 1, 8) && !patch_wanted(true, true, 0, true));
        assert!(!stage_wanted(true, true, 40, 40, true, 1, 8));
        assert!(stage_wanted(true, true, 39, 40, true, 1, 8) && patch_wanted(true, true, 39, true));
    }

    #[laiath_test_macros::laiath_test(
        wl="ALL", suite="Pre-Checkin,CI", tier="T1", status="active", needs_gpu="no",
        model="model-agnostic", feature="M2-cache-l2,dgpu-moe-3tier", exe="none", api="none",
        judgment="deterministic-assert",
    )]
    #[test]
    fn rank_union_orders_by_weight_then_key() {
        // 2 tokens x n_used 3; experts 1..=7 host, others VRAM (is_host false for e >= 8)
        let idx = [3, 5, 9, 5, 3, 2];
        let wgt = [0.5f32, 0.3, 0.2, 0.4, 0.4, 0.2];
        let r = rank_union_host(&idx, &wgt, 2, 16, &|e| e < 8);
        // sums: 3 -> 0.9, 5 -> 0.7, 2 -> 0.2 ; 9 dropped (VRAM)
        assert_eq!(r, vec![2 * 16 + 3, 2 * 16 + 5, 2 * 16 + 2]);
        // tie -> key asc
        let r = rank_union_host(&[7, 4], &[0.5, 0.5], 0, 16, &|_| true);
        assert_eq!(r, vec![4, 7]);
        // out-of-range / negative indices ignored
        assert!(rank_union_host(&[-1, 99], &[1.0, 1.0], 0, 16, &|_| true).is_empty());
    }

    #[laiath_test_macros::laiath_test(
        wl="ALL", suite="Pre-Checkin,CI", tier="T1", status="active", needs_gpu="no",
        model="model-agnostic", feature="M2-cache-l2,dgpu-moe-3tier", exe="none", api="none",
        judgment="deterministic-assert",
    )]
    #[test]
    fn probe_acc_coverage() {
        let mut a = ProbeAcc::new();
        // forward 1: layer 0 reads nothing, predicts host keys for layer 1 (100 host-state keys in layer 1)
        a.observe(0, &[], None, Some((vec![10, 11, 12, 13, 14], 100)));
        // layer 1: reads 11,99,14,11 ; interval attributed to layer 0 (no host reads) -> vram_us
        a.observe(1, &[11, 99, 14, 11], Some(100), Some((vec![20, 21], 50)));
        // layer 2: reads 21 ; interval attributed to layer 1 (host reads) -> host_us
        a.observe(2, &[21], Some(300), None);
        // forward 2 starts: dt must not be recorded
        a.observe(0, &[], Some(9999), Some((vec![], 30)));
        let l = a.line();
        // layers = predicted layers only (1 and 2 of forward 1; layer 0 is never predicted)
        assert!(l.contains("steps=2 layers=2 host_reads=5 "), "{l}");
        // reads at predicted layers: layer1 {11,99,14,11} vs [10..14]; layer2 {21} vs [20,21]
        // cov1: top1=[10] -> 0 ; [20] -> 0  => 0/5
        assert!(l.contains("cov1=0.0000 "), "{l}");
        // cov2: [10,11] -> 11,11 = 2 ; [20,21] -> 21 = 1  => 3/5
        assert!(l.contains("cov2=0.6000 "), "{l}");
        // cov4: [10..13] -> 11,11 = 2 ; +21 => 3/5
        assert!(l.contains("cov4=0.6000 "), "{l}");
        // cov8: all 5 keys, 99 is not predicted => 4/5 (11,14,11,21)
        assert!(l.contains("cov8=0.8000 "), "{l}");
        // preds: 3 (len 5, 2, 0); cost1 = (1+1+0)/3, cost8 = (5+2+0)/3
        assert!(l.contains("cost1=0.667 "), "{l}");
        assert!(l.contains("cost8=2.333 "), "{l}");
        assert!(l.contains("layer_us_host_med=300 layer_us_vram_med=100 "), "{l}");
        // host_keys_per_layer = mean host-state keys of the predicted layer (100 + 50 + 30) / 3 = chance population
        assert!(l.ends_with("host_keys_per_layer=60.000"), "{l}");
    }

    #[laiath_test_macros::laiath_test(
        wl="ALL", suite="Pre-Checkin,CI", tier="T1", status="active", needs_gpu="no",
        model="model-agnostic", feature="M2-cache-l2,dgpu-moe-3tier", exe="none", api="none",
        judgment="deterministic-assert",
    )]
    #[test]
    fn probe_acc_empty_line_is_zero() {
        let l = ProbeAcc::new().line();
        assert!(l.contains("steps=0 layers=0 host_reads=0 cov1=0.0000"), "{l}");
        assert!(l.ends_with("host_keys_per_layer=0.000"), "{l}");
    }

    /// Plan §12.4 probe rule rows: canned layer with a staged-but-substituted key (not useful under subst=1), the P cap,
    /// tau above every weight -> staged 0, and the printed row format.
    #[laiath_test_macros::laiath_test(
        wl="ALL", suite="Pre-Checkin,CI", tier="T1", status="active", needs_gpu="no",
        model="model-agnostic", feature="M2-cache-l2,dgpu-moe-3tier", exe="none", api="none",
        judgment="deterministic-assert",
    )]
    #[test]
    fn probe_rule_rows() {
        let (ne, n_used, target) = (20usize, 2usize, 3usize);
        let (lo, hi) = (0x1_0000_0000u64, 0x2_0000_0000u64);
        let mut table = vec![0x7F00_0000_0000u64 + 0x1000; ne];
        table[2] = lo + 0x100; // VRAM candidate the substitution lands on
        let mut logits = vec![-5.0f32; ne];
        logits[0] = 2.0;
        logits[1] = 1.0; // near the best non-top-k candidate (e2 = 0.9, VRAM) -> substituted
        logits[2] = 0.9;
        let rules = probe_rules();
        assert_eq!(rules.len(), 24);
        assert_eq!(rules.iter().filter(|r| r.2).count(), 6);
        let sets = probe_rule_sets(&table, &[0, 1], &[0.8, 0.15], &logits, target, ne, n_used, lo, hi, 0.35);
        let at = |p: usize, tau: f32, sub: bool| rules.iter().position(|&(rp, rt, rs)| rp == p && rt == tau && rs == sub).unwrap();
        assert_eq!(sets[at(4, 0.0, false)], vec![60, 61]);
        assert_eq!(sets[at(4, 0.15, false)], vec![60, 61]); // strict: w == tau stays
        assert_eq!(sets[at(4, 0.2, false)], vec![60]);
        assert_eq!(sets[at(1, 0.0, false)], vec![60]); // P cap
        assert_eq!(sets[at(4, 0.0, true)], vec![60]); // e1 substituted -> dropped
        // tau above every weight -> nothing staged
        let none = probe_rule_sets(&table, &[0, 1], &[0.2, 0.1], &logits, target, ne, n_used, lo, hi, 0.35);
        assert!(none[at(4, 0.3, false)].is_empty() && none[at(1, 0.3, false)].is_empty() && none[at(4, 0.3, true)].is_empty());
        assert_eq!(none[at(4, 0.2, false)], vec![60]);
        // accumulator: layer-3 post-substitution host reads are {60, 65}; the staged-but-substituted key 61 is not one
        let mut a = ProbeAcc::new();
        a.observe(2, &[], None, None);
        a.set_rules(2, sets);
        a.observe(3, &[60, 65], Some(10), None);
        let l = a.rule_lines();
        assert_eq!(l.len(), 24);
        assert_eq!(l[at(4, 0.0, false)], "[moe_tiers] prefetch probe rule p=4 tau=0 subst=0 staged=2 useful=1 host_reads=2");
        assert_eq!(l[at(4, 0.0, true)], "[moe_tiers] prefetch probe rule p=4 tau=0 subst=1 staged=1 useful=1 host_reads=2");
        assert_eq!(l[at(4, 0.05, false)], "[moe_tiers] prefetch probe rule p=4 tau=0.05 subst=0 staged=2 useful=1 host_reads=2");
        assert_eq!(l[at(4, 0.3, false)], "[moe_tiers] prefetch probe rule p=4 tau=0.3 subst=0 staged=1 useful=1 host_reads=2");
        // a new forward drops the pending rule sets (no stale credit)
        a.set_rules(3, probe_rule_sets(&table, &[0, 1], &[0.8, 0.15], &logits, 4, ne, n_used, lo, hi, 0.35));
        a.observe(1, &[80], None, None);
        assert_eq!(a.rule_lines()[at(4, 0.0, false)], "[moe_tiers] prefetch probe rule p=4 tau=0 subst=0 staged=4 useful=1 host_reads=3");
    }

    /// DA-8 (RT-08): stage and patch gates, same axes as the predictor gate.
    #[laiath_test_macros::laiath_test(
        wl="ALL", suite="Pre-Checkin,CI", tier="T1", status="active", needs_gpu="no",
        model="model-agnostic", feature="M2-cache-l2,dgpu-moe-3tier", exe="none", api="none",
        judgment="deterministic-assert",
    )]
    #[test]
    fn stage_patch_gate_matrix() {
        for streaming in [false, true] {
            for table in [false, true] {
                for live in [false, true] {
                    for t in [0usize, 1, 5, 39, 40] {
                        let want = streaming && table && live && (1..40).contains(&t);
                        assert_eq!(stage_wanted(streaming, table, t, 40, live, 3, 8), want, "stage {streaming} {table} {live} {t}");
                    }
                    for l in [0usize, 1, 39] {
                        let want = streaming && table && live && l >= 1;
                        assert_eq!(patch_wanted(streaming, table, l, live), want, "patch {streaming} {table} {live} {l}");
                    }
                }
            }
        }
        // prefill never stages or patches (is_streaming_step=false)
        assert!(!stage_wanted(false, true, 5, 40, true, 1, 8));
        assert!(!patch_wanted(false, true, 5, true));
        // layer 0 is never a target; the stage FFI caps n_tok * n_used at 64
        assert!(!stage_wanted(true, true, 0, 40, true, 1, 8));
        assert!(stage_wanted(true, true, 1, 40, true, 8, 8));
        assert!(!stage_wanted(true, true, 1, 40, true, 9, 8));
        assert!(!stage_wanted(true, true, 1, 40, true, 0, 8));
    }

    #[laiath_test_macros::laiath_test(
        wl="ALL", suite="Pre-Checkin,CI", tier="T1", status="active", needs_gpu="no",
        model="model-agnostic", feature="M2-cache-l2,dgpu-moe-3tier", exe="none", api="none",
        judgment="deterministic-assert",
    )]
    #[test]
    fn table_prefetch_knob_parse() {
        assert_eq!(parse_table_prefetch(None), TABLE_PREFETCH_DEFAULT);
        assert!(!parse_table_prefetch(None), "temporarily default OFF until the I5 deadlock fix lands: unset -> off");
        const { assert!(!TABLE_PREFETCH_DEFAULT) };
        assert!(!parse_table_prefetch(Some("0")));
        for v in ["1", "yes", "", "00", "on"] {
            assert!(parse_table_prefetch(Some(v)), "{v:?}");
        }
        // plan §17.4 (DA-25/26): DIAG unset / 0 -> off, 1 -> on.
        assert!(!parse_pf_diag(None));
        assert!(!parse_pf_diag(Some("0")));
        assert!(parse_pf_diag(Some("1")));
        // ABLATE unset -> none; the four arms parse; anything else -> none + the value echoed as warn.
        assert_eq!(parse_pf_ablate(None), (PfAblate::None, None));
        for (v, a) in [("pred", PfAblate::Pred), ("dry", PfAblate::Dry), ("nocopy", PfAblate::NoCopy), ("nopatch", PfAblate::NoPatch)] {
            assert_eq!(parse_pf_ablate(Some(v)), (a, None), "{v}");
            assert_eq!(a.name(), v);
        }
        assert_eq!(parse_pf_ablate(Some("bogus")), (PfAblate::None, Some("bogus".to_string())));
        assert_eq!(parse_pf_ablate(Some("")), (PfAblate::None, Some(String::new())));
        assert_eq!(pf_ablate_echo(PfAblate::None, None), "[moe_tiers] table prefetch ablate=none");
        assert_eq!(pf_ablate_echo(PfAblate::None, Some("bogus")), "[moe_tiers] table prefetch ablate=none warn=bogus");
        assert_eq!(pf_ablate_echo(PfAblate::NoPatch, None), "[moe_tiers] table prefetch ablate=nopatch");
        assert_eq!(pf_ablate_echo(PfAblate::Dry, None), "[moe_tiers] table prefetch ablate=dry pending=1");
        // gates: production path (none) and the pending arms skip nothing; pred skips stage + patch; nopatch skips patch only.
        for a in [PfAblate::None, PfAblate::Dry, PfAblate::NoCopy] {
            assert!(!a.skips_stage() && !a.skips_patch(), "{a:?}");
        }
        assert!(PfAblate::Pred.skips_stage() && PfAblate::Pred.skips_patch());
        assert!(!PfAblate::NoPatch.skips_stage() && PfAblate::NoPatch.skips_patch());
    }

    /// Plan §17.3 / §17.4, DA-25: canned worker-job and patch logs; every host read lands in exactly one class.
    #[laiath_test_macros::laiath_test(
        wl="ALL", suite="Pre-Checkin,CI", tier="T1", status="active", needs_gpu="no",
        model="model-agnostic", feature="M2-cache-l2,dgpu-moe-3tier", exe="none", api="none",
        judgment="deterministic-assert",
    )]
    #[test]
    fn pf_diag_join_classes() {
        use PfDrop::*;
        let ne = 100usize;
        let job = |layer: usize, parity: usize, fate, cands: Vec<(u32, f32, PfDrop)>, t: [u64; 4]| PfDiagJob {
            generation: 5, layer, parity, fate, candidates: cands,
            t_push: t[0], t_marker_seen: t[1], t_select_done: t[2], t_publish_submitted: t[3],
        };
        let jobs = vec![
            job(1, 1, PfJobFate::Selected, vec![(101, 0.5, Chosen), (102, 0.3, Chosen), (103, 0.05, MinWgt), (104, 0.2, Rank), (105, 0.1, Vram), (108, 0.1, Chosen), (109, 0.1, Chosen)], [10, 20, 50, 80]),
            job(2, 0, PfJobFate::Shed, vec![(201, 0.4, Rank)], [0, 0, 0, 0]),
            job(3, 1, PfJobFate::Empty, vec![], [100, 105, 107, 108]),
            // layer 4 wants parity 0; the only job of (gen 5, layer 4) carries parity 1 and staged key 401.
            job(4, 1, PfJobFate::Selected, vec![(401, 0.9, Chosen)], [0, 0, 0, 0]),
        ];
        // (key, src, outcome, rank, tok): 13 host reads, one vram read of a staged key, one null entry.
        let recs: [(u32, u8, u8, u8, u8); 15] = [
            (101, 0, 1, 0, 0), // useful
            (102, 0, 3, 1, 0), // late
            (106, 0, 4, 0, 1), // lag_copy
            (101, 0, 5, 1, 1), // unsel, key chosen -> lag_select
            (103, 0, 5, 0, 0), // drop_minwgt
            (104, 0, 5, 1, 0), // drop_rank
            (105, 0, 5, 0, 0), // drop_vram
            (107, 0, 5, 1, 0), // unpredicted (job exists, key not a candidate)
            (201, 0, 5, 0, 0), // job shed
            (301, 0, 5, 1, 0), // unpredicted (empty job, no candidate)
            (401, 0, 5, 0, 0), // nojob + parity_mismatch
            (501, 0, 5, 1, 0), // nojob
            (102, 0, 2, 0, 0), // repointed-again
            (108, 1, 0, 0, 0), // vram read of a staged key
            (7, 2, 0, 0, 0),   // null entry: not a read
        ];
        let words: Vec<u64> = recs.iter().map(|&(key, src, outcome, rank, tok)| pf_rec_pack(&PfRec { generation: 5, key, src, outcome, rank, tok })).collect();
        for &w in &words {
            assert_eq!(pf_rec_pack(&pf_rec_unpack(w)), w);
        }
        let d = pf_diag_join(&jobs, &words, 2, ne);
        assert_eq!((d.jobs, d.shed, d.empty, d.selected), (4, 1, 1, 2));
        assert_eq!(d.host_reads, 13);
        assert_eq!((d.useful, d.repointed, d.late, d.lag_copy, d.lag_select), (1, 1, 1, 1, 1));
        assert_eq!((d.shed_reads, d.nojob, d.drop_minwgt, d.drop_rank, d.drop_vram, d.unpredicted), (1, 2, 1, 1, 1, 2));
        assert_eq!(d.parity_mismatch, 1);
        let sum = d.useful + d.repointed + d.late + d.lag_copy + d.lag_select + d.shed_reads + d.nojob + d.drop_minwgt + d.drop_rank + d.drop_vram + d.unpredicted;
        assert_eq!(sum, d.host_reads, "class sums == host_reads");
        assert_eq!(d.rank_reads.iter().sum::<u64>(), d.host_reads);
        assert_eq!((d.rank_reads[0], d.rank_reads[1]), (7, 6));
        assert_eq!((d.rank_staged[0], d.rank_staged[1]), (3, 2));
        assert_eq!((d.rank_useful[0], d.rank_useful[1]), (1, 0));
        // staged keys 101 102 108 109 401: read_host {101,102,401}, read_vram {108}, unread {109}
        assert_eq!((d.staged_keys, d.staged_read_host, d.staged_read_vram, d.staged_unread), (5, 3, 1, 1));
        assert_eq!(d.staged_read_host + d.staged_read_vram + d.staged_unread, d.staged_keys);
        assert_eq!((d.forwards, d.tokens), (1, 2));
        // timings: non-shed jobs with every stamp: A (10,30,30), C (5,2,1)
        assert_eq!((d.t_marker_us, d.t_select_us, d.t_publish_us), ((5, 10), (2, 30), (1, 30)));
        let line = d.line(3);
        assert!(line.starts_with("[moe_tiers] pf diag req=3 tokens=2 forwards=1 jobs=4 shed=1 empty=1 selected=2 staged_keys=5 host_reads=13 useful=1 "), "{line}");
        for k in ["lag_copy=1", "lag_select=1", "shed_reads=1", "nojob=2", "drop_minwgt=1", "drop_rank=1", "drop_vram=1", "unpredicted=2", "parity_mismatch=1",
                  "staged_read_host=3", "staged_read_vram=1", "staged_unread=1", "cov0=0.429", "cov1=0.333", "cov2=n/a", "useful0=0.143", "useful1=0.000",
                  "t_marker_us_p50=5", "t_publish_us_p99=30", "dropped_records=0"] {
            assert!(line.contains(k), "{k} in {line}");
        }
        // empty inputs: zero line, no panic
        assert_eq!(pf_diag_join(&[], &[], 8, ne).host_reads, 0);
        // diag off -> no per-request line; on -> the WP-P1 counters line from deltas
        let cur = PfReqSnap { tokens: 40, forwards: 20, queued: 700, shed: 30, done: 660, copies: 900, pf: [900, 400, 20, 480] };
        let prev = PfReqSnap { tokens: 10, forwards: 5, queued: 200, shed: 10, done: 180, copies: 300, pf: [300, 100, 10, 190] };
        assert_eq!(pf_req_line(false, 2, &cur.since(&prev)), None);
        assert_eq!(
            pf_req_line(true, 2, &cur.since(&prev)).unwrap(),
            "[moe_tiers] pf diag req=2 tokens=30 forwards=15 queued=500 shed=20 done=480 copies=600 issued=600 useful=300 late=10 wasted=290"
        );
        assert_eq!(prev.since(&cur), PfReqSnap::default(), "saturating");
    }

    /// Plan §12.4: `w < min_wgt` (strict) is dropped before ranking; `w == min_wgt` stays; `min_wgt = 0.0` is `select_ref`;
    /// the production constant is the V22 pick.
    #[laiath_test_macros::laiath_test(
        wl="ALL", suite="Pre-Checkin,CI", tier="T1", status="active", needs_gpu="no",
        model="model-agnostic", feature="M2-cache-l2,dgpu-moe-3tier", exe="none", api="none",
        judgment="deterministic-assert",
    )]
    #[test]
    fn select_ref_min_wgt_rows() {
        assert_eq!(PREFETCH_MIN_WGT, 0.1);
        let (ne, p, key_base) = (32usize, 4usize, 64u32);
        let (lo, hi) = (0x1_0000_0000u64, 0x2_0000_0000u64);
        let host = |e: usize| 0x7F00_0000_0000u64 + (e as u64) * 0x1000;
        let table: Vec<u64> = (0..ne).map(|e| if e % 8 == 0 { lo + 0x100 * e as u64 } else { host(e) }).collect();
        let mut rng = Rng(0x1234_5678_9ABC_DEF1);
        let mut kept_eq = 0;
        let mut changed = 0;
        for n_tok in [1usize, 3, 6] {
            for _ in 0..40 {
                let n_used = 8;
                let mut idx = Vec::new();
                let mut wgt = Vec::new();
                for _ in 0..n_tok {
                    for _ in 0..n_used {
                        idx.push(rng.below(ne) as i32);
                        wgt.push((1 + rng.below(8)) as f32 * 0.05);
                    }
                }
                let base = select_ref(&table, &idx, &wgt, key_base, lo, hi, p);
                assert_eq!(select_ref_min_wgt(&table, &idx, &wgt, key_base, lo, hi, p, 0.0, &|_| false), base, "min_wgt 0.0 == v1");
                // summed weight of an expert
                let sum = |e: u32| idx.iter().zip(wgt.iter()).filter(|&(&i, _)| i as u32 == e).map(|(_, &w)| w).fold(0.0f32, |a, w| a + w);
                for min in [0.1f32, 0.3, 100.0] {
                    let got = select_ref_min_wgt(&table, &idx, &wgt, key_base, lo, hi, p, min, &|_| false);
                    assert!(got.iter().all(|&(e, _)| { let s = sum(e); s.is_nan() || s >= min }), "dropped key leaked: min={min} {got:?}");
                    if min == 100.0 {
                        assert!(got.is_empty());
                    }
                    if got != base {
                        changed += 1;
                    }
                }
                // w == min_wgt stays: use the exact summed weight of the top key as the bound
                if let Some(&(e, _)) = base.first() {
                    let w = sum(e);
                    let got = select_ref_min_wgt(&table, &idx, &wgt, key_base, lo, hi, p, w, &|_| false);
                    assert!(got.iter().any(|&(x, _)| x == e), "w == min_wgt must stay");
                    kept_eq += 1;
                }
            }
        }
        assert!(kept_eq > 0 && changed > 0, "rows vacuous: kept_eq={kept_eq} changed={changed}");
    }

    /// Plan §3.3: stage rc 1 (job FIFO full) -> `pf_skipped += 1`, prefetch stays on, nothing else changes; rc < 0
    /// (-1 rejected, -2 latched worker error / drain timeout) -> the `stage_error` disable carrying `rc=<n>`.
    #[laiath_test_macros::laiath_test(
        wl="ALL", suite="Pre-Checkin,CI", tier="T1", status="active", needs_gpu="no",
        model="model-agnostic", feature="M2-cache-l2,dgpu-moe-3tier", exe="none", api="none",
        judgment="deterministic-assert",
    )]
    #[test]
    fn stage_skip_counts() {
        let mut d = PfDisable::default();
        assert!(d.note_stage_rc(0).is_none());
        assert_eq!(d.skipped(), 0);
        assert!(d.note_stage_rc(1).is_none());
        assert!(d.note_stage_rc(1).is_none());
        assert_eq!(d.skipped(), 2);
        assert!(!d.is_disabled(), "skip keeps prefetch on");
        let line = d.note_stage_rc(-2).expect("latched error disables");
        assert!(line.contains("table prefetch off reason=stage_error rc=-2"), "{line}");
        assert!(d.is_disabled());
        assert_eq!(d.skipped(), 2);
        let mut e = PfDisable::default();
        assert!(e.note_stage_rc(-1).expect("rejected disables").contains("reason=stage_error rc=-1"));
        assert_eq!(e.skipped(), 0);
    }

    /// Plan §13.3: a drain that reports a timeout (canned rc 1) -> `table prefetch off reason=drain_timeout` once, the
    /// overlay memory is never freed afterwards, and the stats suffix shows `pf_drain_timeouts=1`.
    #[laiath_test_macros::laiath_test(
        wl="ALL", suite="Pre-Checkin,CI", tier="T1", status="active", needs_gpu="no",
        model="model-agnostic", feature="M2-cache-l2,dgpu-moe-3tier", exe="none", api="none",
        judgment="deterministic-assert",
    )]
    #[test]
    fn drain_timeout_disables_prefetch() {
        let mut d = DrainStats::default();
        assert!(d.note(120, 0).is_none());
        assert!(free_allowed(&d) && !d.timed_out());
        let line = d.note(1_000_000, 1).expect("first timeout logs");
        assert_eq!(line, "[moe_tiers] table prefetch off reason=drain_timeout");
        assert!(d.timed_out());
        assert!(!free_allowed(&d), "overlay / predictor memory must never be freed after a timeout");
        assert!(d.note(5, 1).is_none(), "printed once");
        assert!(d.note(7, 0).is_none());
        assert!(!free_allowed(&d), "the latch is permanent");
        assert_eq!(d.fields(), " pf_drain_n=4 pf_drain_us_max=1000000 pf_drain_timeouts=2");
        let mut one = DrainStats::default();
        one.note(9, 1);
        assert!(one.fields().ends_with("pf_drain_timeouts=1"));
        // the gates take `live`: a timed-out process stages and patches nothing
        assert!(!stage_wanted(true, true, 5, 40, !d.timed_out(), 1, 8));
        assert!(!patch_wanted(true, true, 5, !d.timed_out()));
    }

    struct Rng(u64);
    impl Rng {
        fn next(&mut self) -> u64 {
            self.0 ^= self.0 >> 12;
            self.0 ^= self.0 << 25;
            self.0 ^= self.0 >> 27;
            self.0.wrapping_mul(0x2545_F491_4F6C_DD1D)
        }
        fn below(&mut self, n: usize) -> usize {
            (self.next() % n as u64) as usize
        }
        fn unit(&mut self) -> f32 {
            (self.next() >> 40) as f32 / (1u64 << 24) as f32
        }
    }

    const LO: u64 = 0x10_0000;
    const HI: u64 = 0x20_0000;

    /// Table row: expert `e` is VRAM (inside the slab) when `vram(e)`, else a host pointer.
    fn table_row(e_n: usize, vram: &dyn Fn(usize) -> bool) -> Vec<u64> {
        (0..e_n).map(|e| if vram(e) { LO + 64 * e as u64 } else { 0x4000_0000 + 4096 * e as u64 }).collect()
    }

    #[laiath_test_macros::laiath_test(
        wl="ALL", suite="Pre-Checkin,CI", tier="T1", status="active", needs_gpu="no",
        model="model-agnostic", feature="M2-cache-l2,dgpu-moe-3tier", exe="none", api="none",
        judgment="deterministic-assert",
    )]
    #[test]
    fn select_ref_matrix() {
        // hand rows: ties by key asc, cap P, VRAM and null pointers dropped
        let tab = table_row(16, &|e| e == 4);
        let r = select_ref(&tab, &[9, 3, 5, 4], &[0.25; 4], 0, LO, HI, 2);
        assert_eq!(r.iter().map(|x| x.0).collect::<Vec<_>>(), vec![3, 5], "tie -> key asc, VRAM key 4 dropped, cap 2");
        assert_eq!(r[0].1, tab[3]);
        let mut tab0 = tab.clone();
        tab0[3] = 0;
        let r = select_ref(&tab0, &[3, 5], &[0.9, 0.1], 0, LO, HI, 4);
        assert_eq!(r.iter().map(|x| x.0).collect::<Vec<_>>(), vec![5], "null table pointer dropped");
        // summed weight across tokens beats a single large weight
        let r = select_ref(&tab, &[1, 2, 2], &[0.5, 0.3, 0.3], 0, LO, HI, 4);
        assert_eq!(r.iter().map(|x| x.0).collect::<Vec<_>>(), vec![2, 1]);
        // out-of-range key (key_base + e past 2^31 - 1) and negative dropped
        assert!(select_ref(&tab, &[-1, 2], &[1.0, 1.0], 0x7FFF_FFFF, LO, HI, 4).is_empty());
        assert!(select_ref(&tab, &[-1], &[1.0], 0, LO, HI, 4).is_empty());
        // V30/V31 shape: P=4, n_used 8, 40 layers x 256 experts = 10240 keys, n_tok 1/3/6
        let mut rng = Rng(0x1234_5678_9ABC_DEF1);
        for n_tok in [1usize, 3, 6] {
            for round in 0..200 {
                let layer = 1 + rng.below(39);
                let tab = table_row(256, &|e| (e * 7 + round) % 5 == 0);
                let mut idx = Vec::new();
                let mut wgt = Vec::new();
                for _ in 0..n_tok {
                    let mut seen = Vec::new();
                    while seen.len() < 8 {
                        let e = rng.below(256) as i32;
                        if !seen.contains(&e) {
                            seen.push(e);
                        }
                    }
                    idx.extend(seen);
                    wgt.extend((0..8).map(|_| rng.unit()));
                }
                let sel = select_ref(&tab, &idx, &wgt, (layer * 256) as u32, LO, HI, 4);
                assert!(sel.len() <= 4);
                let sum = |e: u32| idx.iter().zip(&wgt).filter(|&(&i, _)| i as u32 == e).map(|(_, &w)| w).sum::<f32>();
                let host: std::collections::BTreeSet<u32> =
                    idx.iter().map(|&e| e as u32).filter(|&e| !in_slab(tab[e as usize], LO, HI)).collect();
                assert_eq!(sel.len(), host.len().min(4), "n_tok {n_tok}");
                for w in sel.windows(2) {
                    let (a, b) = (sum(w[0].0), sum(w[1].0));
                    assert!(a > b || (a == b && w[0].0 < w[1].0), "order {sel:?}");
                }
                for &(e, b) in &sel {
                    assert!(host.contains(&e) && b == tab[e as usize]);
                }
                // anything left out ranks no better than the worst kept
                if let Some(&(last, _)) = sel.last() {
                    for &e in host.iter().filter(|&&e| !sel.iter().any(|x| x.0 == e)) {
                        assert!(sum(e) < sum(last) || (sum(e) == sum(last) && e > last));
                    }
                }
            }
        }
    }

    /// 3 planes of a 4-slot ring (P=2) over `n` entries: ptrs[pl * n + i] = base + off[pl].
    fn mk_ptrs(bases: &[u64], offs: &[u64]) -> Vec<u64> {
        let n = bases.len();
        let mut v = vec![0u64; n * offs.len()];
        for (pl, &o) in offs.iter().enumerate() {
            for i in 0..n {
                v[pl * n + i] = bases[i].wrapping_add(if bases[i] == 0 { 0 } else { o });
            }
        }
        v
    }

    #[laiath_test_macros::laiath_test(
        wl="ALL", suite="Pre-Checkin,CI", tier="T1", status="active", needs_gpu="no",
        model="model-agnostic", feature="M2-cache-l2,dgpu-moe-3tier", exe="none", api="none",
        judgment="deterministic-assert",
    )]
    #[test]
    fn patch_ref_matrix() {
        let (p, sb, slots, generation) = (2usize, 1024usize, 0x8000_0000u64, 7u32);
        let offs = [0u64, 128, 512];
        let host = |k: u64| 0x4000_0000 + 4096 * k;
        // parity 1 (layer 3): slots 2,3. slot 2 READY key 3*16+5, slot 3 PENDING key 3*16+6
        let mut o = OvModel::new(p);
        o.tags[2] = tag_encode(generation, 3 * 16 + 5, true);
        o.tags[3] = tag_encode(generation, 3 * 16 + 6, false);
        o.tags[0] = tag_encode(generation, 3 * 16 + 7, true); // parity 0: must be ignored for layer 3
        let idx = [5, 6, 7, 5, 8, -1];
        // entries: host READY hit, host PENDING, host key in wrong parity, VRAM(in-slab) 5, null ptr, idx -1
        let bases = [host(5), host(6), host(7), LO + 8, 0, host(9)];
        let mut ptrs = mk_ptrs(&bases, &offs);
        let orig = ptrs.clone();
        let rep = patch_ref(&mut o, &mut ptrs, 6, &idx, &offs, 3 * 16, LO, HI, slots, sb, p, 1, generation);
        assert_eq!(rep, vec![0]);
        for (pl, &off) in offs.iter().enumerate() {
            assert_eq!(ptrs[pl * 6], slots + 2 * sb as u64 + off, "plane {pl} re-pointed to slot 2");
            for i in 1..6 {
                assert_eq!(ptrs[pl * 6 + i], orig[pl * 6 + i], "entry {i} untouched");
            }
        }
        assert_eq!(o.used, vec![0, 0, 1, 0]);
        assert_eq!(o.pf, [0, 1, 1, 0], "useful 1 (slot 2), late 1 (PENDING slot 3)");
        // a second reader of the same slot re-points but credits useful once
        let mut ptrs = mk_ptrs(&[host(5), host(5)], &offs);
        let rep = patch_ref(&mut o, &mut ptrs, 2, &[5, 5], &offs, 3 * 16, LO, HI, slots, sb, p, 1, generation);
        assert_eq!(rep, vec![0, 1]);
        assert_eq!(o.pf[1], 1);
        // other generation: nothing
        let mut o2 = o.clone();
        let mut ptrs = mk_ptrs(&[host(5)], &offs);
        assert!(patch_ref(&mut o2, &mut ptrs, 1, &[5], &offs, 3 * 16, LO, HI, slots, sb, p, 1, generation + 1).is_empty());
        assert_eq!(o2, o);
    }

    #[laiath_test_macros::laiath_test(
        wl="ALL", suite="Pre-Checkin,CI", tier="T1", status="active", needs_gpu="no",
        model="model-agnostic", feature="M2-cache-l2,dgpu-moe-3tier", exe="none", api="none",
        judgment="deterministic-assert",
    )]
    #[test]
    fn overlay_tag_transition_matrix() {
        let (p, sb, slots) = (1usize, 64usize, 0x8000_0000u64);
        let tab = table_row(16, &|_| false);
        let sel = |e: i32| select_ref(&tab, &[e], &[1.0], 0, LO, HI, p);
        let patch = |o: &mut OvModel, e: i32, g: u32| {
            let mut ptrs = mk_ptrs(&[tab[e as usize]], &[0]);
            patch_ref(o, &mut ptrs, 1, &[e], &[0], 0, LO, HI, slots, sb, p, 0, g).len()
        };
        let mut o = OvModel::new(p);
        assert_eq!(o.tags, vec![0, 0], "invalid at start");
        // select -> PENDING(g1,5)
        select_apply(&mut o, &sel(5), 1, 0, p, 0);
        assert_eq!((o.tags[0], o.used[0], o.pf), (tag_encode(1, 5, false), 0, [1, 0, 0, 0]));
        // PENDING patch -> late, pointer kept
        assert_eq!(patch(&mut o, 5, 1), 0);
        assert_eq!(o.pf, [1, 0, 1, 0]);
        // publish -> READY
        publish_apply(&mut o, p, 0);
        assert_eq!(o.tags[0], tag_encode(1, 5, true));
        // READY patch -> used, useful
        assert_eq!(patch(&mut o, 5, 1), 1);
        assert_eq!((o.used[0], o.pf), (1, [1, 1, 1, 0]));
        // generation bump: the old tag no longer matches (neither useful nor late)
        assert_eq!(next_generation(1), 2);
        assert_eq!(patch(&mut o, 5, 2), 0);
        assert_eq!(o.pf, [1, 1, 1, 0]);
        // re-select over a used READY slot -> not wasted; PENDING (g2,6)
        select_apply(&mut o, &sel(6), 2, 0, p, 0);
        assert_eq!((o.tags[0], o.used[0], o.pf), (tag_encode(2, 6, false), 0, [2, 1, 1, 0]));
        // re-select over a PENDING slot (never published) -> not wasted
        select_apply(&mut o, &sel(7), 2, 0, p, 0);
        assert_eq!((o.tags[0], o.pf), (tag_encode(2, 7, false), [3, 1, 1, 0]));
        // publish, then re-select over an UNUSED READY slot -> wasted
        publish_apply(&mut o, p, 0);
        select_apply(&mut o, &sel(8), 3, 0, p, 0);
        assert_eq!((o.tags[0], o.pf), (tag_encode(3, 8, false), [4, 1, 1, 1]));
        // empty selection keeps the tag but drops the plan; nothing becomes READY
        select_apply(&mut o, &[], 3, 0, p, 0);
        assert_eq!((o.plan[0], o.tags[0]), (0, tag_encode(3, 8, false)));
        publish_apply(&mut o, p, 0);
        assert_eq!(o.tags[0], tag_encode(3, 8, false));
        // generation wrap skips 0
        assert_eq!(next_generation(u32::MAX), 1);
        // the other parity is independent
        let mut o = OvModel::new(1);
        select_apply(&mut o, &sel(5), 1, 0, 1, 1);
        assert_eq!((o.tags[0], o.tags[1]), (0, tag_encode(1, 5, false)));
    }

    // ---- interleaving model (DA-2, DA-3) ---------------------------------------------------------------------

    #[derive(Clone, Copy, PartialEq, Debug)]
    enum Bytes {
        Empty,
        Torn,
        Key(u32),
    }

    #[derive(Clone, Copy)]
    enum MainOp {
        Pred,
        Patch(usize),
        Moe(usize),
        Maint { reuse: bool, free: bool },
    }

    #[derive(Clone, Copy)]
    struct Stage {
        target: usize,
        /// Main-queue index of the predictor op the stage's marker follows.
        pred_pos: usize,
        /// Submitted by the host only after the maintenance sync.
        after_maint: bool,
        /// Host-captured stage arguments: generation and predictor-buffer version.
        generation: u32,
        pred_ver: u32,
    }

    #[derive(Clone)]
    struct W {
        tag: [Option<(u32, u32, bool)>; 2],
        ring: [Bytes; 2],
        plan: [Option<usize>; 2],
        host: [Bytes; 6],
        table_host: [usize; 4],
        cur_gen: u32,
        pred_ver: u32,
        resolved: [Option<usize>; 4],
        bad: bool,
    }

    impl W {
        fn new() -> W {
            W {
                tag: [None; 2],
                ring: [Bytes::Empty; 2],
                plan: [None; 2],
                host: [Bytes::Key(0), Bytes::Key(1), Bytes::Key(2), Bytes::Key(3), Bytes::Empty, Bytes::Empty],
                table_host: [0, 1, 2, 3],
                cur_gen: 1,
                pred_ver: 0,
                resolved: [None; 4],
                bad: false,
            }
        }
    }

    struct Cfg<'a> {
        main: &'a [MainOp],
        stages: &'a [Stage],
        marker: bool,
        drain: bool,
        maint_pos: usize,
        pre_maint_side: usize,
    }

    /// Enumerate every interleaving of the in-order main queue and the in-order side queue (4 ops per stage:
    /// select, copy start, copy end, publish). Returns `(interleavings explored, violating ones)`; a violation
    /// ends that branch.
    fn explore(c: &Cfg, w: W, mi: usize, si: usize, tot: &mut (u64, u64)) {
        if w.bad {
            tot.0 += 1;
            tot.1 += 1;
            return;
        }
        if mi == c.main.len() && si == 4 * c.stages.len() {
            tot.0 += 1;
            return;
        }
        if mi < c.main.len() {
            let mut n = w.clone();
            let ok = match c.main[mi] {
                MainOp::Pred => true,
                MainOp::Patch(l) => {
                    n.resolved[l] = match n.tag[l % 2] {
                        Some((g, k, true)) if g == n.cur_gen && k == l as u32 => Some(l % 2),
                        _ => None,
                    };
                    true
                }
                MainOp::Moe(l) => {
                    if let Some(j) = n.resolved[l] {
                        n.bad |= n.ring[j] != Bytes::Key(l as u32);
                    }
                    true
                }
                MainOp::Maint { reuse, free } => {
                    // device_sync / predictor regrow drain the side queue first (DA-3 sites 1 and 2)
                    let drained = si == c.pre_maint_side;
                    if (reuse || free) && c.drain && !drained {
                        false
                    } else {
                        n.cur_gen += 1;
                        n.resolved = [None; 4];
                        if reuse {
                            n.table_host[1] = 4;
                            n.host[4] = n.host[1];
                            n.host[1] = Bytes::Key(99);
                        }
                        if free {
                            n.pred_ver += 1;
                        }
                        true
                    }
                }
            };
            if ok {
                explore(c, n, mi + 1, si, tot);
            }
        }
        if si < 4 * c.stages.len() {
            let st = c.stages[si / 4];
            let par = st.target % 2;
            let kind = si % 4;
            let allowed = kind != 0 || ((!c.marker || mi > st.pred_pos) && (!st.after_maint || mi > c.maint_pos));
            if allowed {
                let mut n = w;
                match kind {
                    0 => {
                        n.bad |= n.pred_ver != st.pred_ver; // select reads the (possibly freed) predictor buffer
                        n.tag[par] = Some((st.generation, st.target as u32, false));
                        n.plan[par] = Some(n.table_host[st.target]);
                    }
                    1 => n.ring[par] = Bytes::Torn,
                    2 => {
                        let b = n.host[n.plan[par].unwrap()];
                        n.bad |= b != Bytes::Key(st.target as u32); // the copy source must still hold its key
                        n.ring[par] = b;
                    }
                    _ => n.tag[par] = Some((st.generation, st.target as u32, true)),
                }
                explore(c, n, mi, si + 1, tot);
            }
        }
    }

    /// One forward over layers 0..4 (stage targets 1, 2, 3: parity 1 is reused by target 3 while layer 1 reads it).
    fn run_single_forward(marker: bool) -> (u64, u64) {
        let main = [
            MainOp::Pred,
            MainOp::Moe(0),
            MainOp::Pred,
            MainOp::Patch(1),
            MainOp::Moe(1),
            MainOp::Pred,
            MainOp::Patch(2),
            MainOp::Moe(2),
            MainOp::Patch(3),
            MainOp::Moe(3),
        ];
        let pred_pos = [0usize, 2, 5];
        let stages: Vec<Stage> = (0..3)
            .map(|s| Stage { target: s + 1, pred_pos: pred_pos[s], after_maint: false, generation: 1, pred_ver: 0 })
            .collect();
        let c = Cfg { main: &main, stages: &stages, marker, drain: true, maint_pos: usize::MAX, pre_maint_side: 0 };
        let mut tot = (0, 0);
        explore(&c, W::new(), 0, 0, &mut tot);
        tot
    }

    /// Two forwards of two layers with a maintenance step between them (host-slot reuse and/or predictor free).
    fn run_two_forwards(reuse: bool, free: bool, drain: bool) -> (u64, u64) {
        let main = [
            MainOp::Pred,
            MainOp::Moe(0),
            MainOp::Patch(1),
            MainOp::Moe(1),
            MainOp::Maint { reuse, free },
            MainOp::Pred,
            MainOp::Moe(0),
            MainOp::Patch(1),
            MainOp::Moe(1),
        ];
        let stages = [
            Stage { target: 1, pred_pos: 0, after_maint: false, generation: 1, pred_ver: 0 },
            Stage { target: 1, pred_pos: 5, after_maint: true, generation: 2, pred_ver: free as u32 },
        ];
        let c = Cfg { main: &main, stages: &stages, marker: true, drain, maint_pos: 4, pre_maint_side: 4 };
        let mut tot = (0, 0);
        explore(&c, W::new(), 0, 0, &mut tot);
        tot
    }

    #[laiath_test_macros::laiath_test(
        wl="ALL", suite="Pre-Checkin,CI", tier="T1", status="active", needs_gpu="no",
        model="model-agnostic", feature="M2-cache-l2,dgpu-moe-3tier", exe="none", api="none",
        judgment="deterministic-assert",
    )]
    #[test]
    fn overlay_interleavings_valid_bytes() {
        // positive rows: every interleaving reads valid bytes
        let (n, bad) = run_single_forward(true);
        assert!(n > 100_000 && bad == 0, "marker row: {n} interleavings, {bad} violations");
        for (reuse, free) in [(true, false), (false, true), (true, true), (false, false)] {
            let (n, bad) = run_two_forwards(reuse, free, true);
            assert!(n > 1_000 && bad == 0, "drain row reuse={reuse} free={free}: {n} interleavings, {bad} violations");
        }
        // the generation guard alone covers a Maint with neither reuse nor free even without the drain
        assert_eq!(run_two_forwards(false, false, false).1, 0);
        // negative rows must fail: no marker (parity slot overwritten under its reader)
        assert!(run_single_forward(false).1 > 0, "no-marker row must violate");
        // no drain before host-slot reuse (copy source clobbered)
        assert!(run_two_forwards(true, false, false).1 > 0, "host reuse without drain must violate");
        // no drain before the predictor buffer is freed (select reads a freed buffer)
        assert!(run_two_forwards(false, true, false).1 > 0, "pred free without drain must violate");
    }

    #[laiath_test_macros::laiath_test(
        wl="ALL", suite="Pre-Checkin,CI", tier="T1", status="active", needs_gpu="no",
        model="model-agnostic", feature="M2-cache-l2,dgpu-moe-3tier", exe="none", api="none",
        judgment="deterministic-assert",
    )]
    #[test]
    fn pf_accounting_conservation() {
        let (p, sb, slots) = (4usize, 256usize, 0x8000_0000u64);
        let mut rng = Rng(0xA5A5_1234_0F0F_7777);
        for trial in 0..50 {
            let mut o = OvModel::new(p);
            let tab = table_row(256, &|e| e % 3 == 0);
            let mut generation = 1u32;
            for step in 0..200 {
                if rng.below(8) == 0 {
                    generation = next_generation(generation);
                }
                let target = 1 + rng.below(39);
                let parity = target % 2;
                let n_tok = [1usize, 3, 6][rng.below(3)];
                let idx: Vec<i32> = (0..n_tok * 8).map(|_| rng.below(256) as i32).collect();
                let wgt: Vec<f32> = (0..n_tok * 8).map(|_| rng.unit()).collect();
                let kb = (target * 256) as u32;
                let sel = select_ref(&tab, &idx, &wgt, kb, LO, HI, p);
                select_apply(&mut o, &sel, generation, kb, p, parity);
                publish_apply(&mut o, p, parity);
                // patch layer `target` with a fresh top-k of 8 distinct experts per token
                let mut tk = Vec::new();
                for _ in 0..n_tok {
                    let mut seen = Vec::new();
                    while seen.len() < 8 {
                        let e = if rng.below(2) == 0 && !sel.is_empty() { sel[rng.below(sel.len())].0 as i32 } else { rng.below(256) as i32 };
                        if !seen.contains(&e) {
                            seen.push(e);
                        }
                    }
                    tk.extend(seen);
                }
                let n_total = tk.len();
                let bases: Vec<u64> = tk.iter().map(|&e| tab[e as usize]).collect();
                let mut ptrs = mk_ptrs(&bases, &[0, 64]);
                patch_ref(&mut o, &mut ptrs, n_total, &tk, &[0, 64], kb, LO, HI, slots, sb, p, parity, generation);
                // quiescence: every issued slot is useful, wasted, or still live and unused
                let live_unused = (0..2 * p).filter(|&j| o.tags[j] & 1 == 1 && o.used[j] == 0).count() as u32;
                assert_eq!(o.pf[1] + o.pf[3] + live_unused, o.pf[0], "trial {trial} step {step}: {:?}", o.pf);
            }
        }
    }

    #[laiath_test_macros::laiath_test(
        wl="ALL", suite="Pre-Checkin,CI", tier="T1", status="active", needs_gpu="no",
        model="model-agnostic", feature="M2-cache-l2,dgpu-moe-3tier", exe="none", api="none",
        judgment="deterministic-assert",
    )]
    #[test]
    fn pf_fold_after_drain_monotonic() {
        let mut f = PfFold::default();
        // refused until the side queue is drained; nothing changes
        assert!(f.fold([5, 1, 1, 1], false).is_none());
        assert_eq!(f.totals, [0; 4]);
        assert_eq!(f.fold([5, 1, 2, 1], true), Some([5, 1, 2, 1]));
        assert_eq!(f.totals, [5, 1, 2, 1]);
        // folding the same snapshot again adds nothing (monotonic, no double count)
        assert_eq!(f.fold([5, 1, 2, 1], true), Some([0; 4]));
        let mut last = f.totals;
        for pf in [[9u32, 3, 2, 2], [9, 3, 4, 2], [40, 20, 9, 5]] {
            f.fold(pf, true).unwrap();
            for (i, (t, l)) in f.totals.iter().zip(last.iter()).enumerate() {
                assert!(t >= l, "monotonic {i}");
            }
            last = f.totals;
        }
        assert_eq!(f.totals, [40, 20, 9, 5]);
        // the device u32 wraps: the delta stays correct
        assert_eq!(f.fold([2, 20, 9, 5], true), Some([(2u32.wrapping_sub(40)) as u64, 0, 0, 0]));
    }

    #[laiath_test_macros::laiath_test(
        wl="ALL", suite="Pre-Checkin,CI", tier="T1", status="active", needs_gpu="no",
        model="model-agnostic", feature="M2-cache-l2,dgpu-moe-3tier", exe="none", api="none",
        judgment="deterministic-assert",
    )]
    #[test]
    fn pf_verify_candidates_any_generation() {
        // READY slots of an OLDER generation (g-1 only) are still candidates, with the right keys
        let (g, old) = (7u32, 6u32);
        let tags = vec![tag_encode(old, 11, true), tag_encode(old, 12, true), tag_encode(old, 13, false), 0, tag_encode(g, 40, true)];
        assert_eq!(pf_verify_candidates(&tags), vec![(0, 11), (1, 12), (4, 40)]);
        // PENDING / empty tags only: no candidates
        assert!(pf_verify_candidates(&[tag_encode(g, 3, false), 0, tag_encode(old, 9, false)]).is_empty());
        assert!(pf_verify_candidates(&[]).is_empty());
        // mixed generations: every READY slot
        let mixed = [tag_encode(1, 1, true), tag_encode(2, 2, true), tag_encode(3, 3, true), tag_encode(2, 4, false)];
        assert_eq!(pf_verify_candidates(&mixed), vec![(0, 1), (1, 2), (2, 3)]);
    }

    #[laiath_test_macros::laiath_test(
        wl="ALL", suite="Pre-Checkin,CI", tier="T1", status="active", needs_gpu="no",
        model="model-agnostic", feature="M2-cache-l2,dgpu-moe-3tier", exe="none", api="none",
        judgment="deterministic-assert",
    )]
    #[test]
    fn stage_error_disables_prefetch() {
        let mut d = PfDisable::default();
        assert!(!d.is_disabled());
        assert!(d.note_rc("stage", 0).is_none());
        assert!(!d.is_disabled());
        let line = d.note_rc("stage", -1).expect("first error logs");
        assert!(line.contains("table prefetch off reason=stage_error"), "{line}");
        assert!(d.is_disabled());
        // once: no repeat line, stays off, even for a later ok rc
        assert!(d.note_rc("stage", -1).is_none());
        assert!(d.note_rc("patch", 0).is_none());
        assert!(d.is_disabled());
        // the gates take `live = !disabled`: a disabled overlay stages and patches nothing
        assert!(!stage_wanted(true, true, 5, 40, !d.is_disabled(), 1, 8));
        assert!(!patch_wanted(true, true, 5, !d.is_disabled()));
    }
}

#[cfg(all(test, feature = "sycl"))]
mod sycl_tests {
    use super::*;
    use laiath_kernels::gpu::{raw_free_tracked, raw_malloc_device_only, raw_memcpy_d2h, raw_memcpy_h2d};

    fn dev(bytes: usize) -> *mut u8 {
        let p = raw_malloc_device_only(bytes);
        assert!(!p.is_null());
        p
    }

    fn dev_from<T: Copy>(v: &[T]) -> *mut u8 {
        let p = dev(v.len() * std::mem::size_of::<T>());
        assert_eq!(raw_memcpy_h2d(p, v.as_ptr() as *const u8, v.len() * std::mem::size_of::<T>()), 0);
        p
    }

    fn read<T: Copy + Default>(p: *const u8, n: usize) -> Vec<T> {
        let mut v = vec![T::default(); n];
        assert_eq!(unsafe { laiath_kernels::gpu::laiath_gpu_sync() }, 0);
        assert_eq!(raw_memcpy_d2h(v.as_mut_ptr() as *mut u8, p, n * std::mem::size_of::<T>()), 0);
        v
    }

    /// DA-8 / RT-04: the predictor, fed layer L+1's own router input with L+1's `gate_inp`, equals the
    /// router top-k of L+1 (seq_len 1 via bf16in, seq_len 3 via f32 batched).
    #[laiath_test_macros::laiath_test(
        wl="ALL", suite="CI", tier="T2", status="active", needs_gpu="inference",
        model="model-agnostic", feature="M2-cache-l2,dgpu-moe-3tier", exe="none", api="none",
        judgment="deterministic-assert",
    )]
    #[test]
    fn predictor_identity_vs_router() {
        use laiath_kernels::elementwise_q4_0 as ew;
        let _g = match laiath_kernels::gpu::GpuDevice::init() {
            Ok(g) => {
                eprintln!("GPU_RAN=predictor_identity_vs_router");
                g
            }
            Err(e) => panic!("predictor_identity_vs_router: GPU init failed (never skips): {e:?}"),
        };
        let (ne, hidden, n_used) = (256usize, 2048usize, 8usize);
        let mut x = 0x9E37_79B9_7F4A_7C15u64;
        let mut rnd = move || {
            x ^= x << 13;
            x ^= x >> 7;
            x ^= x << 17;
            ((x >> 11) as f32 / (1u64 << 53) as f32 - 0.5) * 0.2
        };
        let gate: Vec<f32> = (0..ne * hidden).map(|_| rnd()).collect();
        let gate_d = dev_from(&gate);
        let mut pred = Predictor::new();
        for seq_len in [1usize, 3] {
            let input: Vec<f32> = (0..seq_len * hidden).map(|_| rnd() * 10.0).collect();
            // bf16-rounded f32 so the bf16in router and the f32 path see the same values
            let bf: Vec<u16> = input.iter().map(|f| (f.to_bits() >> 16) as u16).collect();
            let input_r: Vec<f32> = bf.iter().map(|&b| f32::from_bits((b as u32) << 16)).collect();
            let in_f32 = dev_from(&input_r);
            let in_bf16 = dev_from(&bf);
            // reference: the router sequence (moe_qwen.rs router block)
            let logits = dev(seq_len * ne * 4);
            let (ri, rw) = (dev(seq_len * n_used * 4), dev(seq_len * n_used * 4));
            unsafe {
                let rc = if seq_len == 1 {
                    ew::laiath_matvec_f32w_bf16in(gate_d as *const f32, in_bf16 as *const u16, logits as *mut f32, ne as i32, hidden as i32)
                } else {
                    ew::laiath_matvec_f32_batched(gate_d as *const f32, in_f32 as *const f32, logits as *mut f32, seq_len as i32, ne as i32, hidden as i32)
                };
                assert_eq!(rc, 0);
                assert_eq!(ew::laiath_top_k_softmax_batched(logits as *const f32, ri as *mut i32, rw as *mut f32, seq_len as i32, ne as i32, n_used as i32), 0);
            }
            let (pi, pw) = unsafe {
                pred.launch(gate_d as *const f32, in_f32 as *const f32, Some(in_bf16 as *const u16), seq_len, ne, hidden, n_used).unwrap()
            };
            let (got_i, got_w): (Vec<i32>, Vec<f32>) = (read(pi as *const u8, seq_len * n_used), read(pw as *const u8, seq_len * n_used));
            let (want_i, want_w): (Vec<i32>, Vec<f32>) = (read(ri, seq_len * n_used), read(rw, seq_len * n_used));
            assert_eq!(got_i, want_i, "seq_len {seq_len} idx");
            assert_eq!(got_w, want_w, "seq_len {seq_len} wgt");
            for (p, b) in [(in_f32, seq_len * hidden * 4), (in_bf16, seq_len * hidden * 2), (logits, seq_len * ne * 4), (ri, seq_len * n_used * 4), (rw, seq_len * n_used * 4)] {
                raw_free_tracked(p, b);
            }
        }
        drop(pred);
        raw_free_tracked(gate_d, ne * hidden * 4);
    }

    struct Xs(u64);
    impl Xs {
        fn next(&mut self) -> u64 {
            self.0 ^= self.0 << 13;
            self.0 ^= self.0 >> 7;
            self.0 ^= self.0 << 17;
            self.0
        }
        fn below(&mut self, n: usize) -> usize {
            (self.next() % n as u64) as usize
        }
    }

    /// Clears the test flags and drains the side queue even when a test panics (never frees under a stage).
    struct Quiesce;
    impl Drop for Quiesce {
        fn drop(&mut self) {
            laiath_kernels::gpu::prefetch_test::set_flags(0);
            PrefetchOverlay::drain();
        }
    }

    fn distinct(rng: &mut Xs, n: usize, below: usize) -> Vec<i32> {
        let mut v: Vec<i32> = Vec::new();
        while v.len() < n {
            let e = rng.below(below) as i32;
            if !v.contains(&e) {
                v.push(e);
            }
        }
        v
    }

    /// Engine-base overlay on real pinned memory vs `select_ref` / `patch_ref` (plan §3.4): stage of layer 2
    /// (3 tokens x 8 predictions, ties included), then the patch of layer 2's resolved pointers.
    #[laiath_test_macros::laiath_test(
        wl="ALL", suite="CI", tier="T2", status="active", needs_gpu="inference",
        model="model-agnostic", feature="M2-cache-l2,dgpu-moe-3tier", exe="none", api="none",
        judgment="deterministic-assert",
    )]
    #[test]
    fn prefetch_overlay_matches_ref() {
        use laiath_kernels::gpu::HostBuffer;
        let _g = match laiath_kernels::gpu::GpuDevice::init() {
            Ok(g) => {
                eprintln!("GPU_RAN=prefetch_overlay_matches_ref");
                g
            }
            Err(e) => panic!("prefetch_overlay_matches_ref: GPU init failed (never skips): {e:?}"),
        };
        let _q = Quiesce;
        let (ne, p, layer) = (64usize, PREFETCH_P, 2usize);
        let offs = [0u64, 1024, 1536];
        let rec = 3584usize;
        let mut rng = Xs(0x5EED_0042_1357_9BDF);
        let mut recs = vec![0u8; ne * rec];
        for b in recs.iter_mut() {
            *b = rng.next() as u8;
        }
        let host = HostBuffer::new(ne * rec).expect("pinned host buffer");
        // SAFETY: `host` owns ne * rec bytes.
        unsafe { std::ptr::copy_nonoverlapping(recs.as_ptr(), host.as_mut_ptr(), ne * rec) };
        let slab = dev_from(&recs);
        let (lo, hi) = (slab as u64, slab as u64 + (ne * rec) as u64);
        let table: Vec<u64> =
            (0..ne).map(|e| if e % 4 == 0 { lo + (e * rec) as u64 } else { host.as_ptr() as u64 + (e * rec) as u64 }).collect();
        let dtable = dev_from(&table);

        // predictions: 3 tokens x 8, weights on a 1/4 grid so sums tie
        let n_tok = 3usize;
        let mut pidx = Vec::new();
        for _ in 0..n_tok {
            pidx.extend(distinct(&mut rng, 8, ne));
        }
        let pwgt: Vec<f32> = (0..n_tok * 8).map(|_| (1 + rng.below(4)) as f32 * 0.25).collect();
        let (dpi, dpw) = (dev_from(&pidx), dev_from(&pwgt));

        let mut ov = PrefetchOverlay::try_new(p, rec).expect("overlay alloc");
        let generation = ov.generation();
        let key_base = (layer * ne) as u32;
        assert!(ov.stage(dtable as *const u64, dpi as *const i32, dpw as *const f32, n_tok, 8, layer, ne, lo, hi, 0.0));
        PrefetchOverlay::drain();

        let mut want = OvModel::new(p);
        let sel = select_ref(&table, &pidx, &pwgt, key_base, lo, hi, p);
        assert!(!sel.is_empty());
        select_apply(&mut want, &sel, generation, key_base, p, layer % 2);
        publish_apply(&mut want, p, layer % 2);
        let got = ov.read_state().expect("overlay readback");
        assert_eq!(got, want, "stage: device overlay vs refs");
        for (r, &(e, _)) in sel.iter().enumerate() {
            let j = (layer % 2) * p + r;
            assert_eq!(ov.read_slot(j).unwrap(), recs[e as usize * rec..(e as usize + 1) * rec], "slot {j} holds key {e}");
        }

        // patch: layer 2's resolved pointers (planes = table[e] + offs) for 3 tokens x 2 experts, half from the staged set
        let mut tk = Vec::new();
        for t in 0..3 {
            let a = sel[t % sel.len()].0 as i32;
            let mut b = rng.below(ne) as i32;
            while b == a {
                b = rng.below(ne) as i32;
            }
            tk.extend([a, b]);
        }
        let n_total = tk.len();
        let base_ptrs: Vec<u64> = (0..n_total * offs.len()).map(|i| table[tk[i % n_total] as usize] + offs[i / n_total]).collect();
        let mut ptrs = base_ptrs.clone();
        let (dptrs, dtk) = (dev_from(&ptrs), dev_from(&tk));
        assert!(ov.patch(dptrs as *mut u64, n_total, n_total, dtk as *const i32, &offs, layer, ne, lo, hi));
        let got_ptrs: Vec<u64> = read(dptrs, ptrs.len());
        let rep = patch_ref(&mut want, &mut ptrs, n_total, &tk, &offs, key_base, lo, hi, ov.slots_ptr() as u64, rec, p, layer % 2, generation);
        assert_eq!(got_ptrs, ptrs, "patch: ptrs vs ref");
        assert!(!rep.is_empty(), "no entry was re-pointed: the case would prove nothing");
        let st = ov.read_state().unwrap();
        assert_eq!(st, want, "patch: overlay counters vs ref");
        assert_eq!(ov.fold_counters(), Some([st.pf[0] as u64, st.pf[1] as u64, st.pf[2] as u64, st.pf[3] as u64]));
        // generation bump: the same patch matches nothing
        ov.new_forward();
        assert_eq!(ov.generation(), generation + 1);
        let dptrs2 = dev_from(&base_ptrs);
        assert!(ov.patch(dptrs2 as *mut u64, n_total, n_total, dtk as *const i32, &offs, layer, ne, lo, hi));
        let again: Vec<u64> = read(dptrs2, base_ptrs.len());
        assert_eq!(again, base_ptrs, "stale generation must not re-point");
        drop(ov);
        for (p, b) in [(dptrs, ptrs.len() * 8), (dptrs2, ptrs.len() * 8), (dtk, tk.len() * 4), (dpi, pidx.len() * 4), (dpw, pwgt.len() * 4), (dtable, ne * 8), (slab, ne * rec)] {
            raw_free_tracked(p, b);
        }
    }

    /// DA-3 site 1 (RT-02): a predictor regrow (n_tok 1 -> 6) while a stage's select is still pending on the
    /// side queue must wait for it. The select is held behind the test gate; the regrow call must block until
    /// the gate opens, after which the staged keys are the n_tok=1 prediction and the counters are exact.
    #[laiath_test_macros::laiath_test(
        wl="ALL", suite="CI", tier="T2", status="active", needs_gpu="inference",
        model="model-agnostic", feature="M2-cache-l2,dgpu-moe-3tier", exe="none", api="none",
        judgment="deterministic-assert",
    )]
    #[test]
    fn prefetch_pred_regrow_drains_side() {
        use laiath_kernels::gpu::{prefetch_test, HostBuffer};
        let _g = match laiath_kernels::gpu::GpuDevice::init() {
            Ok(g) => {
                eprintln!("GPU_RAN=prefetch_pred_regrow_drains_side");
                g
            }
            Err(e) => panic!("prefetch_pred_regrow_drains_side: GPU init failed (never skips): {e:?}"),
        };
        let _q = Quiesce;
        let (ne, hidden, n_used, p, sb) = (256usize, 256usize, 8usize, PREFETCH_P, 4096usize); // ne: top_k_softmax_batched supports n in {144,192,256}
        let mut rng = Xs(0xC0FF_EE00_1234_5678);
        let mut f = move || ((rng.next() >> 11) as f32 / (1u64 << 53) as f32 - 0.5) * 0.4;
        let gate: Vec<f32> = (0..ne * hidden).map(|_| f()).collect();
        let x1: Vec<f32> = (0..hidden).map(|_| f() * 10.0).collect();
        let x6: Vec<f32> = (0..6 * hidden).map(|_| f() * 10.0).collect();
        let (dgate, dx1, dx6) = (dev_from(&gate), dev_from(&x1), dev_from(&x6));
        let host = HostBuffer::new(ne * sb).expect("pinned host buffer");
        let hbytes: Vec<u8> = (0..ne * sb).map(|i| (i as u32).wrapping_mul(2654435761) as u8).collect();
        // SAFETY: `host` owns ne * sb bytes.
        unsafe { std::ptr::copy_nonoverlapping(hbytes.as_ptr(), host.as_mut_ptr(), ne * sb) };
        let table: Vec<u64> = (0..ne).map(|e| host.as_ptr() as u64 + (e * sb) as u64).collect();
        let dtable = dev_from(&table);
        let (lo, hi) = (0x1000u64, 0x2000u64);
        let mut ov = PrefetchOverlay::try_new(p, sb).unwrap();
        let mut pred = Predictor::new();
        let (pi, pw) = unsafe { pred.launch(dgate as *const f32, dx1 as *const f32, None, 1, ne, hidden, n_used).unwrap() };
        let (ridx, rwgt): (Vec<i32>, Vec<f32>) = (read(pi as *const u8, n_used), read(pw as *const u8, n_used));
        let want = select_ref(&table, &ridx, &rwgt, ne as u32, lo, hi, p);
        assert_eq!(want.len(), p);

        prefetch_test::set_flags(prefetch_test::HOLD_PRE);
        assert!(ov.stage(dtable as *const u64, pi, pw, 1, n_used, 1, ne, lo, hi, 0.0));
        let opener = std::thread::spawn(|| {
            std::thread::sleep(std::time::Duration::from_millis(400));
            prefetch_test::set_flags(0);
        });
        let t0 = std::time::Instant::now();
        // regrow (n_tok 1 -> 6): drains main + side before freeing the buffers the held select will read
        unsafe { pred.launch(dgate as *const f32, dx6 as *const f32, None, 6, ne, hidden, n_used).unwrap() };
        let waited = t0.elapsed();
        assert!(opener.join().is_ok(), "joined thread panicked");
        assert!(waited >= std::time::Duration::from_millis(300), "regrow returned after {waited:?}: it did not wait for the held side-queue select");
        let st = ov.read_state().unwrap();
        for (r, &(e, _)) in want.iter().enumerate() {
            assert_eq!(st.tags[p + r], tag_encode(ov.generation(), ne as u32 + e, true), "slot {r}");
        }
        assert_eq!(st.pf, [want.len() as u32, 0, 0, 0], "counters exact");
        drop(pred);
        drop(ov);
        for (p, b) in [(dgate, ne * hidden * 4), (dx1, hidden * 4), (dx6, 6 * hidden * 4), (dtable, ne * 8)] {
            raw_free_tracked(p, b);
        }
    }

    /// FIX13 (V26): the predictor serves the Qwen3.8 router shape (n 512, k 10) through the rows kernel at m = 1
    /// and m = 3 (the batched kernel refuses it), and the k = 8 / n 256 shape still launches on the batched kernel.
    #[laiath_test_macros::laiath_test(
        wl="ALL", suite="CI", tier="T2", status="active", needs_gpu="inference",
        model="model-agnostic", feature="M2-cache-l2,dgpu-moe-3tier", exe="none", api="none",
        judgment="deterministic-assert",
    )]
    #[test]
    fn prefetch_pred_rows_shape_n512_k10() {
        let _g = match laiath_kernels::gpu::GpuDevice::init() {
            Ok(g) => {
                eprintln!("GPU_RAN=prefetch_pred_rows_shape_n512_k10");
                g
            }
            Err(e) => panic!("prefetch_pred_rows_shape_n512_k10: GPU init failed (never skips): {e:?}"),
        };
        let _q = Quiesce;
        let (ne, hidden, n_used) = (512usize, 64usize, 10usize);
        let perm = |e: usize| ((e * 389) % 512) as f32 * 0.25;
        let mut gate = vec![0f32; ne * hidden];
        for e in 0..ne {
            gate[e * hidden] = perm(e);
        }
        let mut x1 = vec![0f32; hidden];
        x1[0] = 1.0;
        let x3: Vec<f32> = x1.iter().chain(x1.iter()).chain(x1.iter()).copied().collect();
        let (dgate, dx1, dx3) = (dev_from(&gate), dev_from(&x1), dev_from(&x3));
        // host top-10 of the distinct logits
        let mut order: Vec<usize> = (0..ne).collect();
        order.sort_by(|&a, &b| perm(b).partial_cmp(&perm(a)).unwrap());
        let top: Vec<usize> = order[..n_used].to_vec();
        let lmax = perm(top[0]);
        let denom: f32 = top.iter().map(|&e| (perm(e) - lmax).exp()).sum();
        let mut want_set = top.clone();
        want_set.sort_unstable();
        let mut pred = Predictor::new();
        for (seq_len, dx) in [(1usize, dx1), (3usize, dx3)] {
            let (pi, pw) = unsafe { pred.launch(dgate as *const f32, dx as *const f32, None, seq_len, ne, hidden, n_used).unwrap() };
            let idx: Vec<i32> = read(pi as *const u8, seq_len * n_used);
            let wgt: Vec<f32> = read(pw as *const u8, seq_len * n_used);
            for t in 0..seq_len {
                let (ti, tw) = (&idx[t * n_used..(t + 1) * n_used], &wgt[t * n_used..(t + 1) * n_used]);
                let mut got: Vec<usize> = ti.iter().map(|&v| v as usize).collect();
                got.sort_unstable();
                assert_eq!(got, want_set, "m={seq_len} token {t}: top-10 set");
                let sum: f32 = tw.iter().sum();
                assert!((sum - 1.0).abs() < 1e-5, "m={seq_len} token {t}: weight sum {sum}");
                assert!(tw.iter().all(|&w| w > 0.0), "m={seq_len} token {t}: weights {tw:?}");
                let slot = ti.iter().position(|&v| v as usize == top[0]).expect("top expert selected");
                let want_w = 1.0 / denom;
                assert!((tw[slot] - want_w).abs() < 1e-5, "m={seq_len} token {t}: top weight {} vs {want_w}", tw[slot]);
            }
        }
        // old shape on the same predictor (regrow path, batched kernel)
        let (ne2, k2) = (256usize, 8usize);
        let gate2 = vec![0.01f32; ne2 * hidden];
        let dgate2 = dev_from(&gate2);
        let r = unsafe { pred.launch(dgate2 as *const f32, dx1 as *const f32, None, 1, ne2, hidden, k2) };
        assert!(r.is_ok(), "n=256 k=8 launch: {:?}", r.err());
        assert_eq!(unsafe { laiath_kernels::gpu::laiath_gpu_sync() }, 0);
        drop(pred);
        for (p, b) in [(dgate, ne * hidden * 4), (dx1, hidden * 4), (dx3, 3 * hidden * 4), (dgate2, ne2 * hidden * 4)] {
            raw_free_tracked(p, b);
        }
        eprintln!("RAN prefetch_pred_rows_shape_n512_k10 rows_m1=1 rows_m3=1 batched=1");
    }

    /// FIX3 (RT-15): predictor launches #2 and #3 land while select(#1) is still held on the side queue; the
    /// staged keys must still be launch #1's prediction (a single shared output buffer fails this).
    #[laiath_test_macros::laiath_test(
        wl="ALL", suite="CI", tier="T2", status="active", needs_gpu="inference",
        model="model-agnostic", feature="M2-cache-l2,dgpu-moe-3tier", exe="none", api="none",
        judgment="deterministic-assert",
    )]
    #[test]
    fn prefetch_pred_rows_survive_side_lag() {
        use laiath_kernels::gpu::{prefetch_test, HostBuffer};
        let _g = match laiath_kernels::gpu::GpuDevice::init() {
            Ok(g) => {
                eprintln!("GPU_RAN=prefetch_pred_rows_survive_side_lag");
                g
            }
            Err(e) => panic!("prefetch_pred_rows_survive_side_lag: GPU init failed (never skips): {e:?}"),
        };
        let _q = Quiesce;
        let (ne, hidden, n_used, p, sb) = (256usize, 256usize, 8usize, PREFETCH_P, 4096usize); // ne: top_k_softmax_batched supports n in {144,192,256}
        let mut rng = Xs(0xABCD_0042_7777_1111);
        let mut f = move || ((rng.next() >> 11) as f32 / (1u64 << 53) as f32 - 0.5) * 0.4;
        let gate: Vec<f32> = (0..ne * hidden).map(|_| f()).collect();
        let xs: Vec<Vec<f32>> = (0..3).map(|_| (0..hidden).map(|_| f() * 10.0).collect()).collect();
        let dgate = dev_from(&gate);
        let dxs: Vec<*mut u8> = xs.iter().map(|x| dev_from(x)).collect();
        let host = HostBuffer::new(ne * sb).expect("pinned host buffer");
        let hbytes: Vec<u8> = (0..ne * sb).map(|i| (i as u32).wrapping_mul(2654435761) as u8).collect();
        // SAFETY: `host` owns ne * sb bytes.
        unsafe { std::ptr::copy_nonoverlapping(hbytes.as_ptr(), host.as_mut_ptr(), ne * sb) };
        let table: Vec<u64> = (0..ne).map(|e| host.as_ptr() as u64 + (e * sb) as u64).collect();
        let dtable = dev_from(&table);
        let (lo, hi) = (0x1000u64, 0x2000u64);
        let mut ov = PrefetchOverlay::try_new(p, sb).unwrap();
        let mut pred = Predictor::new();
        let l = |pred: &mut Predictor, i: usize| unsafe {
            pred.launch(dgate as *const f32, dxs[i] as *const f32, None, 1, ne, hidden, n_used).unwrap()
        };
        let (pi, pw) = l(&mut pred, 0);
        let (ridx, rwgt): (Vec<i32>, Vec<f32>) = (read(pi as *const u8, n_used), read(pw as *const u8, n_used));
        let want = select_ref(&table, &ridx, &rwgt, ne as u32, lo, hi, p);
        assert_eq!(want.len(), p);

        prefetch_test::set_flags(prefetch_test::HOLD_PRE);
        assert!(ov.stage(dtable as *const u64, pi, pw, 1, n_used, 1, ne, lo, hi, 0.0));
        let (pi2, pw2) = l(&mut pred, 1);
        let (pi3, pw3) = l(&mut pred, 2);
        assert!(pi2 != pi && pi3 != pi && pi3 != pi2 && pw2 != pw && pw3 != pw, "launches must use distinct rows");
        assert_eq!(unsafe { laiath_kernels::gpu::laiath_gpu_sync() }, 0);
        prefetch_test::set_flags(0);
        PrefetchOverlay::drain();
        let st = ov.read_state().unwrap();
        for (r, &(e, _)) in want.iter().enumerate() {
            assert_eq!(st.tags[p + r], tag_encode(ov.generation(), ne as u32 + e, true), "slot {r}");
        }
        assert_eq!(st.pf, [want.len() as u32, 0, 0, 0], "counters exact");
        drop(pred);
        drop(ov);
        for (p, b) in [(dgate, ne * hidden * 4), (dxs[0], hidden * 4), (dxs[1], hidden * 4), (dxs[2], hidden * 4), (dtable, ne * 8)] {
            raw_free_tracked(p, b);
        }
    }
}

#[cfg(test)]
mod cov_tests {
    use super::*;

    fn job(generation: u32, layer: usize, parity: usize, fate: PfJobFate, candidates: Vec<(u32, f32, PfDrop)>, t: [u64; 4]) -> PfDiagJob {
        PfDiagJob {
            generation,
            layer,
            parity,
            fate,
            candidates,
            t_push: t[0],
            t_marker_seen: t[1],
            t_select_done: t[2],
            t_publish_submitted: t[3],
        }
    }

    fn rec(generation: u16, key: u32, src: u8, outcome: u8, rank: u8, tok: u8) -> u64 {
        pf_rec_pack(&PfRec { generation, key, src, outcome, rank, tok })
    }

    #[laiath_test_macros::laiath_test(
        wl="ALL", suite="Pre-Checkin,CI", tier="T1", status="active", needs_gpu="no",
        model="model-agnostic", feature="M2-cache-l2,dgpu-moe-3tier", exe="none", api="none",
        judgment="deterministic-assert",
    )]
    #[test]
    fn prefetch_plan_orders_experts() {
        // ---- route stats + dual attempt ----
        let mut st = PredRouteStats::default();
        st.count_step(PredRoute::Legacy);
        st.count_step(PredRoute::DualBf16in);
        assert_eq!(st.apply(PredRoute::DualBf16in, &DualOutcome::Dual(7u32)), (Some(7), false));
        assert_eq!(st.apply(PredRoute::DualBatched, &DualOutcome::Dual(8u32)), (Some(8), false));
        let fb: DualOutcome<u32> = DualOutcome::Fallback { reason: "rc", detail: String::new() };
        assert_eq!(st.apply(PredRoute::DualBatched, &fb), (None, true));
        assert!(st.line().ends_with("dual_bf16in=1 dual_batched=1 legacy=1 fallback=1 layer_steps=2"), "{}", st.line());
        match try_dual(|| Err::<Option<i32>, _>(anyhow::anyhow!("boom")), |_| 0) {
            DualOutcome::Fallback { reason, detail } => assert_eq!((reason, detail.contains("boom")), ("handout", true)),
            o => panic!("{o:?}"),
        }
        assert_eq!(
            try_dual(|| Ok::<Option<i32>, anyhow::Error>(None), |_| 0),
            DualOutcome::Fallback { reason: "handout", detail: "no row".to_string() }
        );
        assert_eq!(try_dual(|| Ok::<_, anyhow::Error>(Some(5)), |_| 0), DualOutcome::Dual(5));
        assert_eq!(
            try_dual(|| Ok::<_, anyhow::Error>(Some(5)), |_| 3),
            DualOutcome::Fallback { reason: "rc", detail: "rc=3".to_string() }
        );

        // ---- knobs ----
        assert_eq!(parse_table_prefetch(None), TABLE_PREFETCH_DEFAULT);
        assert!(!parse_table_prefetch(Some("0")) && parse_table_prefetch(Some("1")));
        assert!(parse_pf_diag(Some("1")) && !parse_pf_diag(Some("0")) && !parse_pf_diag(None));
        for (s, want) in [("pred", PfAblate::Pred), ("dry", PfAblate::Dry), ("nocopy", PfAblate::NoCopy), ("nopatch", PfAblate::NoPatch)] {
            assert_eq!(parse_pf_ablate(Some(s)), (want, None));
            assert_eq!(want.name(), s);
        }
        assert_eq!(parse_pf_ablate(None), (PfAblate::None, None));
        assert_eq!(parse_pf_ablate(Some("bad")), (PfAblate::None, Some("bad".to_string())));
        assert_eq!(PfAblate::None.name(), "none");
        assert!(PfAblate::Pred.skips_stage() && !PfAblate::NoPatch.skips_stage());
        assert!(PfAblate::Pred.skips_patch() && PfAblate::NoPatch.skips_patch() && !PfAblate::Dry.skips_patch());
        assert_eq!(pf_ablate_echo(PfAblate::None, None), "[moe_tiers] table prefetch ablate=none");
        assert_eq!(pf_ablate_echo(PfAblate::Dry, None), "[moe_tiers] table prefetch ablate=dry pending=1");
        assert_eq!(pf_ablate_echo(PfAblate::None, Some("bad")), "[moe_tiers] table prefetch ablate=none warn=bad");

        // ---- request snapshot ----
        let a = PfReqSnap { tokens: 5, forwards: 2, queued: 9, shed: 1, done: 8, copies: 7, pf: [4, 3, 2, 1] };
        let b = PfReqSnap { tokens: 7, forwards: 1, queued: 9, shed: 0, done: 9, copies: 7, pf: [1, 5, 2, 0] };
        let d = b.since(&a);
        assert_eq!((d.tokens, d.forwards, d.shed, d.done), (2, 0, 0, 1));
        assert_eq!(d.pf, [0, 2, 0, 0]);
        assert!(pf_req_line(false, 3, &d).is_none());
        let l = pf_req_line(true, 3, &d).unwrap();
        assert!(l.starts_with("[moe_tiers] pf diag req=3 tokens=2 forwards=0") && l.ends_with("wasted=0"), "{l}");

        // ---- record packing ----
        let r = PfRec { generation: 0xBEEF, key: 0x123_4567, src: 2, outcome: 5, rank: 9, tok: 200 };
        assert_eq!(pf_rec_unpack(pf_rec_pack(&r)), r);

        // ---- diag join: every class ----
        use PfDrop::*;
        let jobs = vec![
            job(1, 1, 1, PfJobFate::Selected, vec![(10, 0.5, Chosen), (11, 0.05, MinWgt), (12, 0.2, Rank), (13, 0.3, Vram)], [100, 110, 130, 135]),
            job(1, 2, 0, PfJobFate::Shed, vec![], [0, 0, 0, 0]),
            job(1, 3, 1, PfJobFate::Empty, vec![], [200, 205, 215, 216]),
            job(1, 4, 1, PfJobFate::Selected, vec![(40, 0.4, Chosen), (41, 0.3, Chosen), (42, 0.2, Chosen)], [300, 320, 330, 333]),
        ];
        let records = vec![
            rec(1, 10, 0, 1, 0, 0),  // useful, staged
            rec(1, 11, 0, 5, 0, 0),  // dropped by min weight
            rec(1, 12, 0, 5, 0, 0),  // dropped by rank
            rec(1, 13, 0, 5, 0, 0),  // dropped by vram
            rec(1, 19, 0, 5, 0, 0),  // unpredicted
            rec(1, 25, 0, 5, 0, 0),  // shed job
            rec(1, 40, 0, 5, 0, 0),  // no job of the wanted parity, but staged by the other parity
            rec(1, 31, 0, 0, 0, 0),  // invalid outcome classed with unsel, empty job
            rec(1, 14, 0, 2, 7, 0),  // repointed, rank clamped
            rec(1, 15, 0, 3, 0, 0),  // late
            rec(1, 16, 0, 4, 0, 0),  // lag copy
            rec(1, 10, 0, 5, 0, 1),  // staged but not selected in time
            rec(1, 41, 1, 1, 0, 0),  // vram read of a staged key
            rec(1, 99, 2, 0, 0, 0),  // null source ignored
        ];
        let dj = pf_diag_join(&jobs, &records, 4, 10);
        assert_eq!((dj.jobs, dj.shed, dj.empty, dj.selected), (4, 1, 1, 2));
        assert_eq!(dj.host_reads, 12);
        assert_eq!((dj.useful, dj.repointed, dj.late, dj.lag_copy, dj.lag_select), (1, 1, 1, 1, 1));
        assert_eq!((dj.drop_minwgt, dj.drop_rank, dj.drop_vram, dj.unpredicted), (1, 1, 1, 2));
        assert_eq!((dj.shed_reads, dj.nojob, dj.parity_mismatch), (1, 1, 1));
        assert_eq!(
            dj.useful + dj.repointed + dj.late + dj.lag_copy + dj.lag_select + dj.drop_minwgt + dj.drop_rank + dj.drop_vram
                + dj.unpredicted + dj.shed_reads + dj.nojob,
            dj.host_reads,
            "class sums equal host_reads"
        );
        assert_eq!((dj.staged_keys, dj.staged_read_host, dj.staged_read_vram, dj.staged_unread), (4, 2, 1, 1));
        assert_eq!((dj.forwards, dj.tokens), (1, 2));
        assert_eq!(dj.rank_reads.iter().sum::<u64>(), 12);
        assert_eq!(dj.rank_reads[3], 1);
        assert_eq!((dj.rank_useful[0], dj.rank_staged[0]), (1, 3));
        assert_eq!(dj.t_marker_us, (10, 20));
        assert_eq!(dj.t_select_us, (10, 20));
        assert_eq!(dj.t_publish_us, (3, 5));
        let line = dj.line(9);
        assert!(line.contains("req=9") && line.contains("host_reads=12") && line.contains(" cov1=n/a") && line.contains(" cov0=0.273"), "{line}");
        let empty = pf_diag_join(&[], &[], 0, 0);
        assert_eq!(empty, PfDiag::default());
        assert!(empty.line(1).contains("t_marker_us_p50=0"));

        // ---- gates, tags, generations ----
        assert!(stage_wanted(true, true, 1, 10, true, 1, 8));
        assert!(!stage_wanted(true, true, 0, 10, true, 1, 8) && !stage_wanted(true, true, 10, 10, true, 1, 8));
        assert!(!stage_wanted(true, true, 1, 10, true, 0, 8) && !stage_wanted(true, true, 1, 10, true, 9, 8));
        assert!(!stage_wanted(false, true, 1, 10, true, 1, 8) && !stage_wanted(true, true, 1, 10, false, 1, 8));
        assert!(patch_wanted(true, true, 1, true) && !patch_wanted(true, true, 0, true) && !patch_wanted(true, false, 1, true));
        assert_eq!(tag_encode(5, 7, true), (5u64 << 32) | (7 << 1) | 1);
        let tags = [0, tag_encode(1, 3, true), tag_encode(2, 4, false), tag_encode(3, 5, true)];
        assert_eq!(pf_verify_candidates(&tags), vec![(1, 3), (3, 5)]);
        assert_eq!((next_generation(5), next_generation(u32::MAX), next_generation(0)), (6, 1, 1));

        // ---- select: union, slab / zero pointer drops, weight order, NaN and -0, min weight, skip ----
        let table = [100u64, 0, 300, 400, 500, 600];
        let (lo, hi) = (400u64, 500u64);
        let idx = [0, 2, 3, 1, 4, 2, -1];
        let wgt = [0.5, 0.2, 0.9, 0.9, 0.7, 0.4, 1.0];
        assert_eq!(select_ref(&table, &idx, &wgt, 0, lo, hi, 2), vec![(4, 500), (2, 300)]);
        assert_eq!(select_ref(&table, &idx, &wgt, 0, lo, hi, 9), vec![(4, 500), (2, 300), (0, 100)]);
        assert_eq!(select_ref_min_wgt(&table, &idx, &wgt, 0, lo, hi, 9, 0.65, &|_| false), vec![(4, 500)]);
        assert_eq!(select_ref_min_wgt(&table, &idx, &wgt, 0, lo, hi, 9, 0.0, &|e| e == 4), vec![(2, 300), (0, 100)]);
        assert_eq!(select_ref(&table, &[0, 2], &[f32::NAN, 0.1], 0, lo, hi, 2), vec![(2, 300), (0, 100)]);
        assert_eq!(select_ref(&table, &[0, 2], &[-0.0, 0.0], 0, lo, hi, 2), vec![(0, 100), (2, 300)]);
        assert!(select_ref(&table, &[1], &[1.0], 0x7FFF_FFFF, lo, hi, 2).is_empty(), "key past the 31-bit cap");

        // ---- overlay model: select, publish, patch, wasted ----
        let p = 2usize;
        let mut o = OvModel::new(p);
        select_apply(&mut o, &[(4, 500), (2, 300)], 1, 10, p, 0);
        assert_eq!((o.tags[0], o.tags[1], o.plan[0], o.pf[0]), (tag_encode(1, 14, false), tag_encode(1, 12, false), 500, 2));
        publish_apply(&mut o, p, 0);
        assert_eq!((o.tags[0] & 1, o.tags[1] & 1), (1, 1));
        let mut ptrs = vec![0x7000u64, 0x7100, 0x7000, 0x7100]; // 2 planes x 2 entries
        let rep = patch_ref(&mut o, &mut ptrs, 2, &[4, 9], &[0, 64], 10, 0x1000, 0x2000, 0x10000, 256, p, 0, 1);
        assert_eq!(rep, vec![0]);
        assert_eq!((ptrs[0], ptrs[2], ptrs[1]), (0x10000, 0x10000 + 64, 0x7100));
        assert_eq!((o.used[0], o.pf[1]), (1, 1));
        // a patch of an already-used slot adds no useful count; skipped entries are untouched
        let mut ptrs = vec![0x7000u64, 0, 0x1500];
        let rep = patch_ref(&mut o, &mut ptrs, 3, &[-1, 4, 4], &[0], 10, 0x1000, 0x2000, 0x10000, 256, p, 0, 1);
        assert!(rep.is_empty() && ptrs == [0x7000, 0, 0x1500]);
        // re-select over slot 1 (READY, never used) counts it wasted; slot 0 (used) does not
        select_apply(&mut o, &[(5, 600), (6, 700)], 2, 10, p, 0);
        assert_eq!((o.pf[3], o.pf[0], o.used[0], o.used[1]), (1, 4, 0, 0));
        // a PENDING match is a late count
        let mut o2 = OvModel::new(p);
        select_apply(&mut o2, &[(2, 300)], 2, 10, p, 1);
        assert_eq!(o2.plan[3], 0, "unchosen slot of the parity has no plan");
        let mut ptrs = vec![0x7000u64];
        let rep = patch_ref(&mut o2, &mut ptrs, 1, &[2], &[0], 10, 0x1000, 0x2000, 0x10000, 256, p, 1, 2);
        assert!(rep.is_empty());
        assert_eq!((o2.pf[2], ptrs[0]), (1, 0x7000));

        // ---- counter fold, error latch, drain accounting ----
        let mut f = PfFold::default();
        assert!(f.fold([5, 3, 2, 1], false).is_none());
        assert_eq!(f.fold([5, 3, 2, 1], true), Some([5, 3, 2, 1]));
        assert_eq!(f.fold([4, 3, 2, 1], true).unwrap()[0], u32::MAX as u64, "wrapping delta");
        assert_eq!(f.totals[0], 5 + u32::MAX as u64);
        let mut dis = PfDisable::default();
        assert!(dis.note_stage_rc(1).is_none() && dis.note_rc("x", 0).is_none());
        assert_eq!((dis.skipped(), dis.is_disabled()), (1, false));
        assert_eq!(dis.note_stage_rc(-1).as_deref(), Some("[moe_tiers] table prefetch off reason=stage_error rc=-1"));
        assert!(dis.is_disabled() && dis.note_rc("patch", -2).is_none());
        let mut ds = DrainStats::default();
        assert!(free_allowed(&ds));
        assert!(ds.note(5, 0).is_none());
        assert_eq!(ds.note(9, 1).as_deref(), Some("[moe_tiers] table prefetch off reason=drain_timeout"));
        assert!(ds.note(3, 1).is_none());
        assert_eq!((ds.n, ds.us_max, ds.timeouts), (3, 9, 2));
        assert!(ds.timed_out() && !free_allowed(&ds));
        assert_eq!(ds.fields(), " pf_drain_n=3 pf_drain_us_max=9 pf_drain_timeouts=2");
        let _ = drain_stats();

        // ---- host rank ----
        let ranked = rank_union_host(&[3, 1, 3, -1, 99, 2], &[0.5, 0.9, 0.4, 1.0, 1.0, 0.9], 2, 10, &|e| e != 2);
        assert_eq!(ranked, vec![21, 23], "tie on summed weight broken by key");

        // ---- probe accumulator ----
        let mut pa = ProbeAcc::new();
        assert_eq!(pa.rule_lines().len(), 24);
        pa.observe(2, &[], None, Some((vec![10, 11, 12], 5)));
        pa.observe(3, &[11, 99], None, None);
        assert_eq!(
            pa.line(),
            "[moe_tiers] prefetch probe steps=1 layers=1 host_reads=2 cov1=0.0000 cov2=0.5000 cov4=0.5000 cov8=0.5000 \
             cost1=1.000 cost2=2.000 cost4=3.000 cost8=3.000 layer_us_host_med=0 layer_us_vram_med=0 host_keys_per_layer=5.000"
        );
        let mut pb = ProbeAcc::new();
        for i in 0..PROBE_US_CAP + 5 {
            pb.observe(0, &[7], None, None);
            pb.observe(1, &[], Some(i as u32), None);
        }
        assert!(pb.line().contains("layer_us_host_med=4101"), "{}", pb.line());
    }
}

#[cfg(all(test, feature = "sycl"))]
mod cov_tests_w2 {
    // WP20b1 wave-2 coverage tests (plan 19, W2-MOD: the existing `cov_tests` module is left untouched).
    use super::*;

    fn cov_gpu(name: &str) -> laiath_kernels::gpu::GpuDevice {
        match laiath_kernels::gpu::GpuDevice::init() {
            Ok(g) => {
                eprintln!("GPU_RAN={name}");
                g
            }
            Err(e) => panic!("{name}: GPU init failed (never skips): {e:?}"),
        }
    }

    /// `Predictor::default` equals `new` (no buffers), and `handout` allocates so `logits_ptr` points at its logits.
    #[laiath_test_macros::laiath_test(
        wl="ALL", suite="CI", tier="T2", status="active", needs_gpu="inference",
        model="model-agnostic", feature="M2-cache-l2,dgpu-moe-3tier", exe="none", api="none",
        judgment="deterministic-assert",
    )]
    #[test]
    fn wp20b1_predictor_default_handout_logits_ptr() {
        let _g = cov_gpu("wp20b1_predictor_default_handout_logits_ptr");
        let mut pred = Predictor::default();
        assert!(pred.logits_ptr().is_null());
        let (l, i, w) = pred.handout(2, 16, 4).unwrap();
        assert!(!l.is_null() && !i.is_null() && !w.is_null());
        assert_eq!(pred.logits_ptr(), l as *const f32);
        drop(pred);
        PrefetchOverlay::drain();
    }

    /// Overlay accessors (`p`, `slot_bytes`, `tier_engine`, `forwards`, `live`) and `latch_off` (the dual-route fallback:
    /// same effect as a stage error, prefetch no longer live). `latch_off` stores `false` into the table-prefetch flag,
    /// whose default is already `false` and which no test sets, so the process-global is unchanged.
    #[laiath_test_macros::laiath_test(
        wl="ALL", suite="CI", tier="T2", status="active", needs_gpu="inference",
        model="model-agnostic", feature="M2-cache-l2,dgpu-moe-3tier", exe="none", api="none",
        judgment="deterministic-assert",
    )]
    #[test]
    fn wp20b1_overlay_accessors_and_latch_off() {
        let _g = cov_gpu("wp20b1_overlay_accessors_and_latch_off");
        let (p, sb) = (PREFETCH_P, 4096usize);
        let mut ov = PrefetchOverlay::try_new(p, sb).unwrap();
        assert_eq!((ov.p(), ov.slot_bytes()), (p, sb));
        assert!(["same", "distinct"].contains(&ov.tier_engine()), "{}", ov.tier_engine());
        assert_eq!(ov.forwards(), 0);
        ov.new_forward();
        assert_eq!(ov.forwards(), 1);
        assert!(ov.live());
        ov.latch_off("cov_w2");
        assert!(!ov.live());
        PrefetchOverlay::drain();
        drop(ov);
    }
}

#[cfg(all(test, feature = "sycl"))]
mod cov_tests_w3 {
    // WP28g2 wave-3 coverage tests (plan 20.5, W3-MOD: the existing `cov_tests` and `cov_tests_w2` modules are left untouched).
    // RESIDUE expert_prefetch.rs alloc_zero@1152 needs a failing device malloc or h2d copy, a device fault that cannot be triggered
    // RESIDUE expert_prefetch.rs read_state@1331 needs a latched drain timeout or a failing device d2h copy, a device fault
    use super::*;

    fn cov_gpu(name: &str) -> laiath_kernels::gpu::GpuDevice {
        match laiath_kernels::gpu::GpuDevice::init() {
            Ok(g) => {
                eprintln!("GPU_RAN={name}");
                g
            }
            Err(e) => panic!("{name}: GPU init failed (never skips): {e:?}"),
        }
    }

    /// `observe`: rule staging totals on the target layer, a stale rule target, and the vram-latency window eviction.
    #[laiath_test_macros::laiath_test(
        wl="ALL", suite="CI", tier="T2", status="active", needs_gpu="inference",
        model="model-agnostic", feature="M2-cache-l2,dgpu-moe-3tier", exe="none", api="none",
        judgment="deterministic-assert",
    )]
    #[test]
    fn wp28g2_probe_observe_rules_and_vram_window() {
        let _g = cov_gpu("wp28g2_probe_observe_rules_and_vram_window");
        let mut pa = ProbeAcc::new();
        pa.observe(0, &[], None, Some((vec![10, 11], 4)));
        pa.set_rules(0, vec![vec![10, 11], vec![12]]);
        pa.observe(1, &[10, 12], Some(7), None);
        let rl = pa.rule_lines();
        assert_eq!(rl.len(), 24);
        assert!(rl[0].contains("staged=2 useful=1"), "{}", rl[0]);
        assert!(rl[1].contains("staged=1 useful=1"), "{}", rl[1]);
        assert!(rl[2].contains("staged=0 useful=0"), "{}", rl[2]);
        let line = pa.line();
        assert!(line.contains("layers=1") && line.contains("host_reads=2") && line.contains("cov1=0.5000"), "{line}");
        assert!(line.contains("layer_us_vram_med=7"), "{line}");
        // rules staged for layer 2, observed at layer 3: the stale target adds no useful count
        pa.set_rules(1, vec![vec![5]]);
        pa.observe(3, &[5], None, None);
        let rl = pa.rule_lines();
        assert!(rl[0].contains("staged=3 useful=1"), "{}", rl[0]);
        // vram window: a previous layer without host reads attributes its latency to vram_us, capped at PROBE_US_CAP
        let mut pc = ProbeAcc::new();
        for i in 0..PROBE_US_CAP + 5 {
            pc.observe(0, &[], None, None);
            pc.observe(1, &[], Some(i as u32), None);
        }
        let line = pc.line();
        assert!(line.contains("layer_us_vram_med=4101") && line.contains("layer_us_host_med=0"), "{line}");
    }

    /// The process-wide drain accounting survives a poisoned mutex (`drain_stats` and `drain_timed` recover the guard).
    #[laiath_test_macros::laiath_test(
        wl="ALL", suite="CI", tier="T2", status="active", needs_gpu="inference",
        model="model-agnostic", feature="M2-cache-l2,dgpu-moe-3tier", exe="none", api="none",
        judgment="deterministic-assert",
    )]
    #[test]
    fn wp28g2_drain_stats_recover_from_poison() {
        let _g = cov_gpu("wp28g2_drain_stats_recover_from_poison");
        let before = drain_stats();
        let poisoned = std::thread::spawn(|| {
            let _guard = DRAIN.lock().unwrap();
            panic!("wp28g2 deliberate poison");
        })
        .join();
        assert!(poisoned.is_err() && DRAIN.is_poisoned());
        let s = drain_stats();
        assert_eq!((s.n, s.us_max, s.timeouts), (before.n, before.us_max, before.timeouts));
        let rc = drain_timed();
        assert_eq!(rc, 0);
        // SAFETY of state: the poison is cleared in the same test so later tests see a healthy mutex.
        DRAIN.clear_poison();
        assert!(!DRAIN.is_poisoned());
        assert_eq!(drain_stats().n, before.n + 1, "the poisoned drain_timed still recorded its sample");
    }

    /// `Predictor::ensure`: capacity reuse keeps the buffers and advances the output ring row; each of seq_len,
    /// n_experts, n_used growing reallocates and raises its cap.
    #[laiath_test_macros::laiath_test(
        wl="ALL", suite="CI", tier="T2", status="active", needs_gpu="inference",
        model="model-agnostic", feature="M2-cache-l2,dgpu-moe-3tier", exe="none", api="none",
        judgment="deterministic-assert",
    )]
    #[test]
    fn wp28g2_predictor_ensure_reuse_and_grow() {
        let _g = cov_gpu("wp28g2_predictor_ensure_reuse_and_grow");
        let mut pred = Predictor::new();
        let (l1, i1, _w1) = pred.handout(2, 16, 4).unwrap();
        assert_eq!((pred.cap_tok, pred.cap_experts, pred.cap_used), (2, 16, 4));
        // same shape and smaller shapes reuse the buffers; the row advances by cap_tok * cap_used elements
        let (l2, i2, _w2) = pred.handout(2, 16, 4).unwrap();
        assert_eq!(l2, l1);
        assert_eq!(i2 as usize, i1 as usize + 2 * 4 * std::mem::size_of::<i32>());
        let (l3, _, _) = pred.handout(1, 8, 2).unwrap();
        assert_eq!((l3, pred.cap_tok, pred.cap_experts, pred.cap_used), (l1, 2, 16, 4));
        // seq_len growth
        pred.handout(3, 16, 4).unwrap();
        assert_eq!((pred.cap_tok, pred.cap_experts, pred.cap_used), (3, 16, 4));
        // n_experts growth
        pred.handout(3, 32, 4).unwrap();
        assert_eq!((pred.cap_tok, pred.cap_experts, pred.cap_used), (3, 32, 4));
        // n_used growth
        pred.handout(3, 32, 6).unwrap();
        assert_eq!((pred.cap_tok, pred.cap_experts, pred.cap_used), (3, 32, 6));
        assert!(!pred.logits_ptr().is_null());
        drop(pred);
        PrefetchOverlay::drain();
    }

    /// `PrefetchOverlay::try_new` shape validation, the maximum valid `p`, and `Drop` of an overlay whose pointers are all null.
    #[laiath_test_macros::laiath_test(
        wl="ALL", suite="CI", tier="T2", status="active", needs_gpu="inference",
        model="model-agnostic", feature="M2-cache-l2,dgpu-moe-3tier", exe="none", api="none",
        judgment="deterministic-assert",
    )]
    #[test]
    fn wp28g2_overlay_try_new_bad_shape_and_null_drop() {
        let _g = cov_gpu("wp28g2_overlay_try_new_bad_shape_and_null_drop");
        for (p, sb, want) in [
            (0usize, 4096usize, "bad shape p=0 slot_bytes=4096"),
            (laiath_kernels::gpu::PREFETCH_MAX_P + 1, 4096, "bad shape"),
            (1, 0, "bad shape p=1 slot_bytes=0"),
        ] {
            let e = PrefetchOverlay::try_new(p, sb).err().expect("bad shape must be rejected");
            assert!(e.to_string().contains(want), "p={p} sb={sb}: {e}");
        }
        let max = PrefetchOverlay::try_new(laiath_kernels::gpu::PREFETCH_MAX_P, 64).unwrap();
        assert_eq!((max.p(), max.slot_bytes()), (laiath_kernels::gpu::PREFETCH_MAX_P, 64));
        drop(max);
        // an overlay with no allocation (a failed `try_new` leaves this state): Drop frees nothing and does not crash
        let null_ov = PrefetchOverlay {
            tags: std::ptr::null_mut(),
            used: std::ptr::null_mut(),
            plan: std::ptr::null_mut(),
            plan_buf: None,
            pf: std::ptr::null_mut(),
            slots: std::ptr::null_mut(),
            tier_engine: "same",
            p: 1,
            slot_bytes: 64,
            generation: 1,
            fold: PfFold::default(),
            err: PfDisable::default(),
            forwards: 0,
        };
        assert!(null_ov.slots_ptr().is_null() && null_ov.live());
        drop(null_ov);
        PrefetchOverlay::drain();
    }
}
