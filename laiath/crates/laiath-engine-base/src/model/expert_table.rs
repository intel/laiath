// Copyright (C) 2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0

//! Device-resident expert table: pure, sycl-free logic.
//!
//! Task `10-10-dgpu-smoe-perf` (plan §3.4, §3.5, §4 "WP-Da"). Everything here is
//! decision logic with a mockable IO trait; WP-Db wires the FFI into [`TableIo`].
//!
//! * [`expert_plane_offsets`] — per-record plane offsets (== the legacy pointer
//!   arithmetic in `layers/moe_qwen.rs`).
//! * [`TableMaint`] — per-key location state machine with the 3-point promotion
//!   protocol (A: issue D2H of the victim; B: apply victim -> host, issue H2D;
//!   C: apply promotee -> VRAM, release the host slot).
//! * [`plan_prefill_sources`] — per-layer gather source classification.
//! * Pure gates: [`table_init_decision`], [`smoe_substitution_active`],
//!   [`prefill_gather_mode`].
//!
//! A key is `layer * n_experts + expert`.

use anyhow::{bail, Result};

// ---------------------------------------------------------------------------
// Plane offsets
// ---------------------------------------------------------------------------

/// Down dtype (ggml Q2_0) that selects the qwen4exp 3-plane layout; no other arch uses it.
pub const QWEN4EXP_DOWN_DTYPE: u32 = 42;

/// Single definition of "this qwen4exp layer may use the table": gate == up in the K2 set
/// {IQ2_XXS 16, IQ2_S 22, IQ1_M 29} and Q2_0 down (C-A2 rev. t103, DA-25).
pub fn qwen4exp_layer_table_ok(gate: u32, up: u32, down: u32) -> bool {
    gate == up && matches!(gate, 16 | 22 | 29) && down == QWEN4EXP_DOWN_DTYPE
}

/// qwen4exp slot (native GGUF AOS bytes, gate|up|down back to back): one plane each, no SoA split
/// (plan-approach-v2 C-A2). Returns `([0, gate_len, gate_len+up_len, 0..], 3)`.
pub fn qwen4exp_plane_offsets(gate_len: usize, up_len: usize) -> ([u64; 13], usize) {
    let mut o = [0u64; 13];
    o[1] = gate_len as u64;
    o[2] = (gate_len + up_len) as u64;
    (o, 3)
}

/// Byte offset of every plane inside an expert's combined record
/// `[gate|up|down]`. Order == the pointer-array order of the scattered kernels:
/// gate d, dm, sc, qs; up d, dm, sc, qs; then the 2..=5 down planes (dp0..dp4).
/// Returns `(offsets, n_planes)`; unused entries are 0.
pub fn expert_plane_offsets(
    gate_len: usize,
    up_len: usize,
    down_len: usize,
    down_dtype: u32,
) -> Result<([u64; 13], usize)> {
    if down_dtype == QWEN4EXP_DOWN_DTYPE {
        return Ok(qwen4exp_plane_offsets(gate_len, up_len));
    }
    let mut o = [0u64; 13];
    // Q4_K gate / up planes (144 B blocks): d, dm, sc, qs.
    let q4k = |base: usize, len: usize| {
        let nb = len / 144;
        let (d, dm, sc) = (nb * 2, nb * 2, nb * 12);
        [base, base + d, base + d + dm, base + d + dm + sc]
    };
    for (i, v) in q4k(0, gate_len).into_iter().enumerate() {
        o[i] = v as u64;
    }
    for (i, v) in q4k(gate_len, up_len).into_iter().enumerate() {
        o[4 + i] = v as u64;
    }
    let db = gate_len + up_len;
    let down: Vec<usize> = match down_dtype {
        12 => {
            let nb = down_len / 144;
            let (a, b, c) = (nb * 2, nb * 2, nb * 12);
            vec![db, db + a, db + a + b, db + a + b + c]
        }
        13 => {
            let nb = down_len / 176;
            let (a, b, c, qh) = (nb * 2, nb * 2, nb * 12, nb * 32);
            vec![db, db + a, db + a + b, db + a + b + c, db + a + b + c + qh]
        }
        14 => {
            let nb = down_len / 210;
            let (ql, qh, sc) = (nb * 128, nb * 64, nb * 16);
            vec![db, db + ql, db + ql + qh, db + ql + qh + sc]
        }
        8 => {
            let nb = down_len / 34;
            vec![db, db + nb * 2]
        }
        other => bail!("down dtype {other}"),
    };
    for (i, v) in down.iter().enumerate() {
        o[8 + i] = *v as u64;
    }
    Ok((o, 8 + down.len()))
}

// ---------------------------------------------------------------------------
// Gates (pure)
// ---------------------------------------------------------------------------

/// Outcome of table initialisation (plan §3.4 "Activation").
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum TableMode {
    On,
    /// reason: `env` | `coverage` | `fill_error` (the `[moe_tiers] table off reason=` text).
    Off(&'static str),
}

/// Decide whether the table is active. `fill` (the init fill) only runs when the
/// env switch is on and coverage is full; a fill error turns the table off.
pub fn table_init_decision(
    env_enabled: bool,
    coverage_full: bool,
    fill: impl FnOnce() -> Result<()>,
) -> TableMode {
    if !env_enabled {
        return TableMode::Off("env");
    }
    if !coverage_full {
        return TableMode::Off("coverage");
    }
    match fill() {
        Ok(()) => TableMode::On,
        Err(_) => TableMode::Off("fill_error"),
    }
}

/// C-A3 boot echo of the table decision (`[moe_tiers] table mode=on planes=3 coverage_full=1 ...` or
/// `[moe_tiers] table mode=off reason=<..>`).
pub fn table_mode_echo(
    mode: TableMode, planes: usize, coverage_full: bool, vram_slots: usize, host_slots: usize,
) -> String {
    match mode {
        TableMode::On => format!(
            "[moe_tiers] table mode=on planes={planes} coverage_full={} vram_slots={vram_slots} host_slots={host_slots}",
            coverage_full as u8
        ),
        TableMode::Off(r) => format!("[moe_tiers] table mode=off reason={r}"),
    }
}

/// Legacy (non-table) SMOE substitution: host-side top-16 + `try_smoe_substitute`.
/// Off in table mode, where substitution happens inside the device resolve instead
/// ([`table_smoe_substitution_active`]).
pub fn smoe_substitution_active(smoe_enabled: bool, table_active: bool) -> bool {
    smoe_enabled && !table_active
}

/// Table-mode SMOE substitution (10-16 plan §2.3): the smoe resolve variant runs only for
/// decode / MTP-verify steps (`is_streaming_step`); prefill keeps the base resolve.
pub fn table_smoe_substitution_active(smoe_enabled: bool, table_active: bool, is_streaming_step: bool) -> bool {
    smoe_enabled && table_active && is_streaming_step
}

/// Per-entry result of [`table_substitute_ref`].
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct TableSubstRef {
    /// For entry `i` (token `i / n_used`): the substituting expert id, if any.
    pub subst: Vec<Option<usize>>,
    pub subs: u32,
    pub host_demand: u32,
}

/// Total-order key of an f32 logit: -0 == +0, NaN lowest (the kernel's `rank_key`).
fn rank_key(x: f32) -> u32 {
    if x.is_nan() {
        return 0;
    }
    let b = if x == 0.0 { 0 } else { x.to_bits() };
    if b >> 31 != 0 { !b } else { b | 0x8000_0000 }
}

fn f32_finite_bits(x: f32) -> bool {
    (x.to_bits() >> 23) & 0xff != 0xff
}

/// `max(x - y, 0) <= t` (t >= 0) by one IEEE subtraction and a bit compare (no fast-math ordering).
fn diff_le(x: f32, y: f32, t: f32) -> bool {
    let d = x - y;
    d.is_sign_negative() || d.to_bits() <= t.to_bits()
}

/// Host reference of the device SMOE resolve's choice rule (WP-K-design.md point 3/4). Entry `i`
/// belongs to token `i / n_used`; `logits` is `[n_tok x n_experts]`, `topk` `[n_tok x n_used]`,
/// `table[e]` the layer's table row. VRAM residency = `vram_lo <= v < vram_hi`, `v != 0`.
#[allow(clippy::too_many_arguments)] // host oracle mirrors the device kernel argument list
pub fn table_substitute_ref(
    logits: &[f32], topk: &[i32], n_experts: usize, n_used: usize, table: &[u64],
    vram_lo: u64, vram_hi: u64, max_alpha: f32, logits_stride: usize,
) -> TableSubstRef {
    let stride = if logits_stride == 0 { n_experts } else { logits_stride };
    let (t_miss, t_sub) = laiath_kernels::gpu::smoe_alpha_thresholds(max_alpha);
    let in_vram = |v: u64| v != 0 && vram_lo <= v && v < vram_hi;
    let mut out = TableSubstRef { subst: vec![None; topk.len()], subs: 0, host_demand: 0 };
    for (i, &idx) in topk.iter().enumerate() {
        if idx < 0 || idx as usize >= n_experts {
            continue;
        }
        let b = table[idx as usize];
        if b == 0 || in_vram(b) {
            continue;
        }
        out.host_demand += 1;
        let t = i / n_used;
        let row = &logits[t * stride..t * stride + n_experts];
        let set = &topk[t * n_used..(t + 1) * n_used];
        let mut cands: Vec<usize> = (0..n_experts).filter(|&e| !set.contains(&(e as i32))).collect();
        cands.sort_by(|&a, &c| rank_key(row[c]).cmp(&rank_key(row[a])).then(a.cmp(&c)));
        cands.truncate(16usize.saturating_sub(n_used));
        let Some(&first) = cands.first() else { continue };
        let l_miss = row[idx as usize];
        let s = row[first];
        if !f32_finite_bits(l_miss) || !f32_finite_bits(s) || s == 0.0 || !diff_le(l_miss, s, t_miss) {
            continue;
        }
        for &c in &cands {
            let lc = row[c];
            if f32_finite_bits(lc) && diff_le(s, lc, t_sub) && in_vram(table[c]) {
                out.subst[i] = Some(c);
                out.subs += 1;
                break;
            }
        }
    }
    out
}

/// Device prefill gather vs host assembly. `staging_slots > 0` needs the staging
/// allocation to have succeeded; `0` (pure zero-copy) needs none.
pub fn prefill_gather_mode(device_gather_env: bool, staging_slots: usize, staging_alloc_ok: bool) -> bool {
    device_gather_env && (staging_slots == 0 || staging_alloc_ok)
}

// ---------------------------------------------------------------------------
// Prefill gather source plan
// ---------------------------------------------------------------------------

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum GatherSrc {
    /// source is a VRAM slot, read in place.
    Vram,
    /// copied to staging index k first.
    Staged(usize),
    /// pinned host record read over PCIe by the gather kernel.
    ZeroCopy,
}

/// Classify one layer's experts: VRAM in place, the first `stg` non-VRAM staged,
/// the rest zero-copy.
pub fn plan_prefill_sources(is_vram: &[bool], stg: usize) -> Vec<GatherSrc> {
    let mut next = 0usize;
    is_vram
        .iter()
        .map(|&v| {
            if v {
                GatherSrc::Vram
            } else if next < stg {
                next += 1;
                GatherSrc::Staged(next - 1)
            } else {
                GatherSrc::ZeroCopy
            }
        })
        .collect()
}

// ---------------------------------------------------------------------------
// Resolve pointer buffer sizing (RT-14)
// ---------------------------------------------------------------------------

/// Bytes of the resolve output `ptrs[13 * n_total]` u64 for one call
/// (`n_total` = seq_len x n_used of THIS call).
pub fn resolve_ptrs_bytes(n_total: usize) -> usize {
    13 * n_total * 8
}

/// Grow-only decision: the buffer of `cap_bytes` must be regrown for a call of `n_total`.
pub fn needs_regrow(cap_bytes: usize, n_total: usize) -> bool {
    cap_bytes < resolve_ptrs_bytes(n_total)
}

// ---------------------------------------------------------------------------
// Table maintenance
// ---------------------------------------------------------------------------

/// Where a key's bytes are readable by the device table.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum Loc {
    Vram(usize),
    Host(usize),
}

/// Host-side per-key tracking. The device table always maps a key to a slot
/// holding valid bytes: `Demoting` is still served from `slot`, `Promoting` from
/// `host`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum KeyState {
    Vram(usize),
    Host(usize),
    Demoting { slot: usize, host_out: usize },
    Promoting { host: usize, slot: usize },
}

#[derive(Debug, Clone, Copy)]
pub struct TableMaintCfg {
    pub promote_max: usize,
    pub maint_every: u64,
    pub lfru: bool,
}

/// IO the maintenance state machine drives. Real impl in WP-Db, mock in tests.
/// `step` never calls `pins` from inside an IO call and never nests IO calls.
pub trait TableIo {
    fn d2h_tier(&mut self, slot: usize, host: usize) -> Result<()>;
    fn h2d_tier(&mut self, host: usize, slot: usize) -> Result<()>;
    fn wait_tier(&mut self) -> Result<()>;
    fn device_sync(&mut self);
    /// Ordered table update (<= 512 entries per call; `promote_max` is capped to that).
    fn apply(&mut self, updates: &[(usize, Loc)]) -> Result<()>;
    fn read_hits(&mut self, out: &mut [u32]) -> Result<()>;
    /// Optional (`LAIATH_MOE_TIERS_VERIFY`): is `slot` byte-identical to `key`'s
    /// SSD record? Default: not verifying.
    fn verify(&mut self, _key: usize, _slot: usize) -> Result<bool> {
        Ok(true)
    }
}

#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct TableCounters {
    pub steps: u64,
    pub promotions: u64,
    pub demotions: u64,
    pub deferred_pinned: u64,
    pub maint_errors: u64,
    pub verify_mismatch: u64,
    pub syncs: u64,
    /// Phase-A scans that read the hit counters (WP-S1q82); I1: `scans` is the sum of the stop reasons.
    pub scans: u64,
    pub scan_idle: u64,
    pub stop_free_host: u64,
    pub stop_pm: u64,
    pub stop_score: u64,
    pub stop_no_victim: u64,
    pub scan_full: u64,
    /// Promotions started / via a free VRAM slot / during `seed_point`; I2 balance with `promo_aborted`.
    pub promo_started: u64,
    pub promo_free_slot: u64,
    pub seed_started: u64,
    pub promo_aborted: u64,
    pub b_orphan: u64,
    /// I3: `demotions == demo_scan + demo_seed`.
    pub demo_scan: u64,
    pub demo_seed: u64,
}

/// Why the last `start_promotions` call returned.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum ScanStop {
    NoVictim,
    Score,
    FreeHost,
    Exhausted,
}

/// 64 maintenance steps' worth of the profile's per-step hit rate; a verify step carries about 2.4 rows
/// (perf/sweep-4k-8k-16k.md:27), so this is about 2-3x the prefill seed's per-layer 64*k prior
/// (weights.rs:7399); the larger prior holds profile keys through request-1 noise and fades as decode ages it.
pub const PROFILE_PRIOR_STEPS: u64 = 64;

const PROFILE_MAGIC: &[u8; 4] = b"LXPF";
const PROFILE_HEADER: usize = 24;

/// Table profile file (C-PROF): LE `LXPF`, u32 version 1, u32 n_layers, u32 n_experts, u64 steps,
/// then n_layers*n_experts u64 counts (key = l*n_experts + e).
pub fn encode_table_profile(n_layers: usize, n_experts: usize, steps: u64, counts: &[u64]) -> Vec<u8> {
    let mut b = Vec::with_capacity(PROFILE_HEADER + 8 * counts.len());
    b.extend_from_slice(PROFILE_MAGIC);
    b.extend_from_slice(&1u32.to_le_bytes());
    b.extend_from_slice(&(n_layers as u32).to_le_bytes());
    b.extend_from_slice(&(n_experts as u32).to_le_bytes());
    b.extend_from_slice(&steps.to_le_bytes());
    for c in counts {
        b.extend_from_slice(&c.to_le_bytes());
    }
    b
}

/// Parse a table profile; returns `(counts, steps)`. Errs on bad magic, version != 1, shape mismatch,
/// size != 24 + 8*keys, steps == 0.
pub fn parse_table_profile(bytes: &[u8], n_layers: usize, n_experts: usize) -> Result<(Vec<u64>, u64)> {
    if bytes.len() < PROFILE_HEADER {
        bail!("table profile: {} bytes < {PROFILE_HEADER} header", bytes.len());
    }
    if &bytes[0..4] != PROFILE_MAGIC {
        bail!("table profile: bad magic");
    }
    let u32_at = |o: usize| u32::from_le_bytes(bytes[o..o + 4].try_into().unwrap());
    let version = u32_at(4);
    if version != 1 {
        bail!("table profile: version {version} != 1");
    }
    let (fl, fe) = (u32_at(8) as usize, u32_at(12) as usize);
    if fl != n_layers || fe != n_experts {
        bail!("table profile: shape {fl}x{fe} != table {n_layers}x{n_experts}");
    }
    let steps = u64::from_le_bytes(bytes[16..24].try_into().unwrap());
    let keys = n_layers * n_experts;
    if bytes.len() != PROFILE_HEADER + 8 * keys {
        bail!("table profile: size {} != {}", bytes.len(), PROFILE_HEADER + 8 * keys);
    }
    if steps == 0 {
        bail!("table profile: steps == 0");
    }
    let counts = bytes[PROFILE_HEADER..]
        .chunks_exact(8)
        .map(|c| u64::from_le_bytes(c.try_into().unwrap()))
        .collect();
    Ok((counts, steps))
}

/// Read and parse a table profile file (`build_table` calls only this).
pub fn load_table_profile(path: &std::path::Path, n_layers: usize, n_experts: usize) -> Result<(Vec<u64>, u64)> {
    let bytes = std::fs::read(path).map_err(|e| anyhow::anyhow!("read {}: {e}", path.display()))?;
    parse_table_profile(&bytes, n_layers, n_experts)
}

pub struct TableMaint {
    n_experts: usize,
    cfg: TableMaintCfg,
    state: Vec<KeyState>,
    freq: Vec<u64>,
    lru_tick: Vec<u64>,
    last_hits: Vec<u32>,
    /// Sum of the per-key hit-counter deltas seen by `phase_a` (no prior; the table profile source).
    hit_sum: Vec<u64>,
    /// Built from a saved table profile (`try_new_profiled(.., Some(..))`).
    profiled: bool,
    /// VRAM keys of a profiled placement that differ from the id-order split.
    profile_changed: usize,
    busy: Vec<bool>,
    /// Victims paired while `seed_point` ran (demotion split, WP-S1q82).
    seed_victim: Vec<bool>,
    /// True while `seed_point` runs its `start_promotions`.
    in_seed: bool,
    /// Set by `start_promotions` before each return.
    last_stop: ScanStop,
    free_host: Vec<usize>,
    /// host slots whose free waits for a prefill unpin.
    deferred_free: Vec<usize>,
    /// VRAM slots without an owner (after a failed H2D / verify).
    free_vram: Vec<usize>,
    /// (victim, promotee) after A.
    pending_b: Vec<(usize, usize)>,
    /// promotees after B.
    pending_c: Vec<usize>,
    /// prefill-heat seeding queue (host keys, hottest first), drained by [`TableMaint::seed_point`].
    seed: Vec<usize>,
    steps: u64,
    counters: TableCounters,
    /// Diagnostics only (`laiath_diag::ENABLED`): promotions / demotions per layer (layer = key / n_experts).
    layer_promo: Vec<u64>,
    layer_demo: Vec<u64>,
    /// Diagnostics only (WP-S1q44): host microseconds per maintenance phase, last 1024 samples each
    /// (`[A, B, C, sel]`; A = device sync + hits scan + selection + demotion submit, sel = the victim
    /// selection inside A). Stays empty unless `laiath_diag::ENABLED`.
    phase_us: [Vec<u32>; 4],
    /// Diagnostics only (WP-S1q85, written only under `laiath_diag::ENABLED && scan_log()`): scores of the first 4
    /// victims of the last `select_victims` (NaN when fewer) and promotions started by the last phase-A scan.
    last_vict: [f64; 4],
    last_started: u32,
}

/// `LAIATH_Q4E_SCAN_LOG=1` (diag only, WP-S1q85): one `[q4e_scan]` line per phase-A scan (read once; off by default).
fn scan_log() -> bool {
    static V: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    // unit tests (diagnostics build) run with the log on so the counter consistency test needs no env.
    *V.get_or_init(|| cfg!(test) || laiath_diag::diag_env!("LAIATH_Q4E_SCAN_LOG").ok().as_deref() == Some("1"))
}

/// `[q4e_scan]` line of one phase-A scan; `-` stands for a missing score, `top` / `vict` show at most 4.
#[cfg_attr(not(feature = "diagnostics"), allow(dead_code))]
fn scan_log_line(step: u64, cands: usize, kept: usize, top: &[f64], vict: &[f64], started: u32, stop: &str) -> String {
    let fmt = |s: &[f64]| {
        (0..4)
            .map(|i| match s.get(i) {
                Some(v) if !v.is_nan() => format!("{v:.4}"),
                _ => "-".to_string(),
            })
            .collect::<Vec<_>>()
            .join(",")
    };
    format!(
        "[q4e_scan] step={step} cands={cands} kept={kept} top={} vict={} started={started} stop={stop}",
        fmt(top),
        fmt(vict)
    )
}

/// Victim order of phase A / seeding: ascending `(score, key)`. NaN compares equal (never produced:
/// `score` is `freq/age` or `-tick`); `key` is unique, so the order is total.
fn victim_cmp(a: &(f64, usize), b: &(f64, usize)) -> std::cmp::Ordering {
    a.0.partial_cmp(&b.0).unwrap_or(std::cmp::Ordering::Equal).then(a.1.cmp(&b.1))
}

/// The `m` smallest of `scored` under [`victim_cmp`], in that order: identical to sorting everything and
/// taking the first `m` (total order, unique keys), but O(n + m log m) instead of O(n log n).
fn select_victims(mut scored: Vec<(f64, usize)>, m: usize) -> Vec<usize> {
    if m == 0 || scored.is_empty() {
        return Vec::new();
    }
    if m < scored.len() {
        scored.select_nth_unstable_by(m - 1, victim_cmp);
        scored.truncate(m);
    }
    scored.sort_by(victim_cmp);
    scored.into_iter().map(|(_, k)| k).collect()
}

impl TableMaint {
    /// Id-order split (plan §3.4): layer `l` gets `floor(n_vram/L) + (l < n_vram % L)`
    /// VRAM experts (ids 0..), the rest go to host. Slots are assigned in key order;
    /// the remaining host slots are free. Errors when `n_vram + n_host < keys`.
    pub fn try_new(
        n_layers: usize,
        n_experts: usize,
        n_vram: usize,
        n_host: usize,
        cfg: TableMaintCfg,
    ) -> Result<Self> {
        Self::try_new_profiled(n_layers, n_experts, n_vram, n_host, cfg, None)
    }

    /// `try_new` extended (not duplicated): `prof = None` is exactly the id-order split above.
    /// With a table profile `(counts, steps)` the VRAM set is the `n_vram` keys with the largest prior over
    /// ALL layers (ties: lower key), `prior[k] = counts[k] * PROFILE_PRIOR_STEPS / steps`, `freq = prior`.
    pub fn try_new_profiled(
        n_layers: usize,
        n_experts: usize,
        n_vram: usize,
        n_host: usize,
        cfg: TableMaintCfg,
        prof: Option<(&[u64], u64)>,
    ) -> Result<Self> {
        let keys = n_layers * n_experts;
        let n_vram = n_vram.min(keys);
        if n_vram + n_host < keys {
            bail!("table coverage: vram {n_vram} + host {n_host} < {keys} keys");
        }
        let (base, rem) = (n_vram / n_layers.max(1), n_vram % n_layers.max(1));
        let nv_idorder = |l: usize| (base + usize::from(l < rem)).min(n_experts);
        let mut freq = vec![0u64; keys];
        let mut in_vram = vec![false; keys];
        let mut profile_changed = 0usize;
        if let Some((counts, steps)) = prof {
            if counts.len() != keys || steps == 0 {
                bail!("table profile: counts {} / steps {steps} do not fit {keys} keys", counts.len());
            }
            for (k, f) in freq.iter_mut().enumerate() {
                *f = (counts[k] as u128 * PROFILE_PRIOR_STEPS as u128 / steps as u128) as u64;
            }
            let mut order: Vec<usize> = (0..keys).collect();
            order.sort_by(|&a, &b| freq[b].cmp(&freq[a]).then(a.cmp(&b)));
            for &k in order.iter().take(n_vram) {
                in_vram[k] = true;
                if k % n_experts.max(1) >= nv_idorder(k / n_experts.max(1)) {
                    profile_changed += 1;
                }
            }
        } else {
            for l in 0..n_layers {
                for e in 0..nv_idorder(l) {
                    in_vram[l * n_experts + e] = true;
                }
            }
        }
        let (mut v, mut h) = (0usize, 0usize);
        let mut state = Vec::with_capacity(keys);
        for &vr in &in_vram {
            if vr {
                state.push(KeyState::Vram(v));
                v += 1;
            } else {
                state.push(KeyState::Host(h));
                h += 1;
            }
        }
        let mut cfg = cfg;
        cfg.promote_max = cfg.promote_max.min(512);
        Ok(Self {
            n_experts,
            cfg,
            state,
            freq,
            lru_tick: vec![0; keys],
            last_hits: vec![0; keys],
            hit_sum: vec![0; keys],
            profiled: prof.is_some(),
            profile_changed,
            busy: vec![false; keys],
            seed_victim: vec![false; keys],
            in_seed: false,
            last_stop: ScanStop::Exhausted,
            last_vict: [f64::NAN; 4],
            last_started: 0,
            free_host: (h..n_host).rev().collect(),
            deferred_free: Vec::new(),
            free_vram: (v..n_vram).rev().collect(),
            pending_b: Vec::new(),
            pending_c: Vec::new(),
            seed: Vec::new(),
            steps: 0,
            counters: TableCounters::default(),
            layer_promo: vec![0; n_layers],
            layer_demo: vec![0; n_layers],
            phase_us: Default::default(),
        })
    }

    /// Diagnostics only: `Some(now)` in a diagnostics build, `None` (no clock read) otherwise.
    fn diag_now() -> Option<std::time::Instant> {
        laiath_diag::ENABLED.then(std::time::Instant::now)
    }

    /// Diagnostics only: record the span since `t` for phase `i` (0 A, 1 B, 2 C, 3 sel).
    fn stamp(&mut self, i: usize, t: Option<std::time::Instant>) {
        if let Some(t) = t {
            self.stamp_us(i, t.elapsed().as_micros().min(u32::MAX as u128) as u32);
        }
    }

    fn stamp_us(&mut self, i: usize, us: u32) {
        let v = &mut self.phase_us[i];
        if v.len() >= 1024 {
            v.remove(0);
        }
        v.push(us);
    }

    /// Diagnostics only: median host microseconds `[A, B, C, sel]` over the last 1024 passes that ran the
    /// phase (0 when none); all zero unless `laiath_diag::ENABLED`.
    pub fn phase_us_med(&self) -> [u32; 4] {
        let mut out = [0u32; 4];
        for (o, v) in out.iter_mut().zip(self.phase_us.iter()) {
            let mut s = v.clone();
            s.sort_unstable();
            *o = s.get(s.len() / 2).copied().unwrap_or(0);
        }
        out
    }

    /// Cumulative (promotions, demotions) per layer; stays zero unless `laiath_diag::ENABLED`.
    pub fn layer_swaps(&self) -> (&[u64], &[u64]) {
        (&self.layer_promo, &self.layer_demo)
    }

    fn note_layer_swap(&mut self, key: usize, promo: bool) {
        if laiath_diag::ENABLED {
            let v = if promo { &mut self.layer_promo } else { &mut self.layer_demo };
            if let Some(c) = v.get_mut(key / self.n_experts.max(1)) {
                *c += 1;
            }
        }
    }

    /// Callers gate on coverage first (see [`table_init_decision`]).
    pub fn new(n_layers: usize, n_experts: usize, n_vram: usize, n_host: usize, cfg: TableMaintCfg) -> Self {
        Self::try_new(n_layers, n_experts, n_vram, n_host, cfg).expect("table coverage must be full")
    }

    pub fn n_keys(&self) -> usize {
        self.state.len()
    }

    pub fn n_experts(&self) -> usize {
        self.n_experts
    }

    pub fn key_state(&self, key: usize) -> KeyState {
        self.state[key]
    }

    /// Current table mapping of every key (the initial device-table fill after `new`).
    pub fn initial_placement(&self) -> Vec<Loc> {
        (0..self.state.len()).map(|k| self.source_of(k)).collect()
    }

    /// Current device-table mapping of `key` (what a prefill snapshot pins).
    pub fn source_of(&self, key: usize) -> Loc {
        match self.state[key] {
            KeyState::Vram(d) => Loc::Vram(d),
            KeyState::Host(h) => Loc::Host(h),
            KeyState::Demoting { slot, .. } => Loc::Vram(slot),
            KeyState::Promoting { host, .. } => Loc::Host(host),
        }
    }

    /// A prefill ring released `loc`: a free deferred behind that pin may proceed.
    pub fn on_unpin(&mut self, loc: Loc) {
        if let Loc::Host(h) = loc {
            if let Some(p) = self.deferred_free.iter().position(|&x| x == h) {
                self.deferred_free.swap_remove(p);
                self.free_host.push(h);
            }
        }
    }

    pub fn counters(&self) -> TableCounters {
        let mut c = self.counters;
        c.steps = self.steps;
        c
    }

    /// WP-S1q78: true when the next [`Self::step`] (counted as step `steps + 1`) does not take the early return at
    /// its top, i.e. it runs the device sync and the phases. Same predicate as `step`.
    pub fn will_run(&self) -> bool {
        let scan_due = (self.steps + 1) % self.cfg.maint_every.max(1) == 0;
        scan_due || !self.pending_b.is_empty() || !self.pending_c.is_empty()
    }

    /// True when the placement came from a saved table profile.
    pub fn profiled(&self) -> bool {
        self.profiled
    }

    /// Number of VRAM keys of a profiled placement that the id-order split would have put on host.
    pub fn profile_changed(&self) -> usize {
        self.profile_changed
    }

    /// Per-key sum of the device hit-counter deltas seen by the maintenance scans (no profile or
    /// seed prior; the source of a saved table profile). On qwen4exp the counts are decode + verify
    /// rows (rejected draft rows included): the only table resolves are `moe_decode`
    /// (qwen4exp_moe.rs:398) and `moe_rows` (:732); a multi-row prefill uses the prefill gather
    /// (qwen4exp_moe.rs:2019) and never touches the device hits; a 1-row prefill call at pos > 0 is
    /// the decode step (qwen4exp_prefill.rs:572-574) and counts as one decode step. Other table models
    /// (moe_qwen.rs:2325 base resolve on prefill) also count prefill: a profile is validated for
    /// qwen4exp only.
    pub fn decode_hits(&self) -> Vec<u64> {
        self.hit_sum.clone()
    }

    fn score(&self, k: usize) -> f64 {
        if self.cfg.lfru {
            // Copied from expert_host_pool.rs score_occupied_for_evict (LFRU).
            let age = self.steps.saturating_sub(self.lru_tick[k]) + 1;
            self.freq[k] as f64 / age as f64
        } else {
            -(self.lru_tick[k] as f64)
        }
    }

    /// One maintenance point; called once per decode/verify forward under the pool lock.
    /// IO errors are rolled back and counted (`maint_errors`); serving continues.
    pub fn step(&mut self, io: &mut dyn TableIo, pins: &dyn Fn(Loc) -> bool) -> Result<()> {
        self.steps += 1;
        let scan_due = self.steps % self.cfg.maint_every.max(1) == 0;
        if !scan_due && self.pending_b.is_empty() && self.pending_c.is_empty() {
            return Ok(());
        }
        // Step-boundary claim made a fact: earlier readers of any slot touched below retired.
        let t_sync = Self::diag_now();
        io.device_sync();
        self.counters.syncs += 1;
        let sync_us = t_sync.map_or(0, |t| t.elapsed().as_micros().min(u32::MAX as u128) as u32);
        let (run_c, run_b) = (!self.pending_c.is_empty(), !self.pending_b.is_empty());
        let t = Self::diag_now();
        self.phase_c(io, pins);
        if run_c {
            self.stamp(2, t);
        }
        let t = Self::diag_now();
        self.phase_b(io, pins);
        if run_b {
            self.stamp(1, t);
        }
        if scan_due {
            let t = Self::diag_now();
            self.phase_a(io, pins);
            if let Some(t) = t {
                let us = t.elapsed().as_micros().min(u32::MAX as u128) as u32;
                self.stamp_us(0, us.saturating_add(sync_us));
            }
        }
        Ok(())
    }

    /// Prefill-heat seeding (10-10 P4: the id-order init split starts decode with ~30 % host reads).
    /// `heat[k]` = prefill top-k selections of key `k` since the previous seed. Per layer the heat is
    /// rescaled to `prior_hits` decode-equivalent hits and added to the LFRU frequency; the recency tick
    /// is NOT refreshed (only decode hits do that), so the prior is at full weight on a cold table
    /// (tick 0, step 0) and fades as decode steps age it: a repeated prompt whose prefill-hot experts
    /// decode never uses cannot re-promote them over decode-hot ones every request (B70 conv probe:
    /// refreshing the tick made seed and decode maintenance swap ~250 keys per request). The host
    /// keys this prefill heated whose new score beats the coldest VRAM keys (the same
    /// `score(e) > score(v)` rule as phase A) are queued hottest first, at most `max_swaps`; [`Self::seed_point`] moves them through the normal
    /// A/B/C protocol. LRU mode (`lfru == false`) is not seeded. Returns the number queued.
    pub fn seed_heat(&mut self, heat: &[u64], prior_hits: u64, max_swaps: usize) -> usize {
        if !self.cfg.lfru || max_swaps == 0 || heat.len() != self.state.len() {
            return 0;
        }
        let ne = self.n_experts.max(1);
        let mut heated = vec![false; self.state.len()];
        for (l, row) in heat.chunks(ne).enumerate() {
            let total: u64 = row.iter().sum();
            if total == 0 {
                continue;
            }
            for (e, &h) in row.iter().enumerate() {
                let add = (h as u128 * prior_hits as u128 / total as u128) as u64;
                if add > 0 {
                    self.freq[l * ne + e] += add;
                    heated[l * ne + e] = true;
                }
            }
        }
        // Candidates: host keys this prefill heated. The decode promotion backlog (host keys with only
        // decode hits) is left to phase A: draining it here too cost the next request's TTFT 30-130 ms
        // (B70 1K perf shape: TTFT median 663-681 -> 601-617 ms, decode TPS unchanged).
        let key_cmp = |a: &f64, b: &f64| a.partial_cmp(b).unwrap_or(std::cmp::Ordering::Equal);
        let mut cands: Vec<usize> = (0..self.state.len())
            .filter(|&k| heated[k] && matches!(self.state[k], KeyState::Host(_)) && !self.busy[k])
            .collect();
        cands.sort_by(|&a, &b| key_cmp(&self.score(b), &self.score(a)).then(a.cmp(&b)));
        let mut victims: Vec<usize> =
            (0..self.state.len()).filter(|&k| matches!(self.state[k], KeyState::Vram(_)) && !self.busy[k]).collect();
        victims.sort_by(|&a, &b| key_cmp(&self.score(a), &self.score(b)).then(a.cmp(&b)));
        let n = cands
            .iter()
            .zip(victims.iter())
            .take(max_swaps)
            .take_while(|&(&e, &v)| self.score(e) > self.score(v))
            .count();
        cands.truncate(n);
        self.seed = cands;
        n
    }

    /// Seeding work (queue or in-flight B/C phases) remains.
    pub fn seed_pending(&self) -> bool {
        !(self.seed.is_empty() && self.pending_b.is_empty() && self.pending_c.is_empty())
    }

    /// One seeding maintenance point: the same sync rule and C -> B -> A order as [`Self::step`]
    /// (one `device_sync` before any apply / slot reuse), with phase A fed from the seed queue
    /// instead of the hit scan; the LFRU clock does not advance. Starts at most
    /// `min(promote_max, free host slots)` promotions. Returns [`Self::seed_pending`].
    pub fn seed_point(&mut self, io: &mut dyn TableIo, pins: &dyn Fn(Loc) -> bool) -> Result<bool> {
        if !self.seed_pending() {
            return Ok(false);
        }
        io.device_sync();
        self.counters.syncs += 1;
        self.phase_c(io, pins);
        self.phase_b(io, pins);
        if !self.seed.is_empty() {
            let n = self.cfg.promote_max.min(self.free_host.len() + self.free_vram.len()).min(self.seed.len());
            let cands: Vec<usize> = self.seed[..n].to_vec();
            self.in_seed = true;
            let (consumed, more) = self.start_promotions(io, pins, &cands);
            self.in_seed = false;
            if more {
                self.seed.drain(..consumed);
            } else {
                self.seed.clear(); // no victim with a lower score left
            }
        }
        Ok(self.seed_pending())
    }

    fn release_host(&mut self, h: usize, pins: &dyn Fn(Loc) -> bool) {
        if pins(Loc::Host(h)) {
            self.deferred_free.push(h);
        } else {
            self.free_host.push(h);
        }
    }

    /// C: promotee bytes are in the slot -> table maps it to VRAM, host slot released.
    fn phase_c(&mut self, io: &mut dyn TableIo, pins: &dyn Fn(Loc) -> bool) {
        if self.pending_c.is_empty() {
            return;
        }
        if io.wait_tier().is_err() {
            self.counters.maint_errors += 1; // retry next step, mapping unchanged
            return;
        }
        let mut ok: Vec<(usize, usize, usize)> = Vec::new(); // (key, host, slot)
        for e in std::mem::take(&mut self.pending_c) {
            let KeyState::Promoting { host, slot } = self.state[e] else { continue };
            match io.verify(e, slot) {
                Ok(true) => ok.push((e, host, slot)),
                r => {
                    if matches!(r, Ok(false)) {
                        self.counters.verify_mismatch += 1;
                    } else {
                        self.counters.maint_errors += 1;
                    }
                    // slot content untrusted: abandon, e keeps its host copy.
                    self.state[e] = KeyState::Host(host);
                    self.busy[e] = false;
                    self.free_vram.push(slot);
                    self.counters.promo_aborted += 1;
                }
            }
        }
        if ok.is_empty() {
            return;
        }
        let upd: Vec<(usize, Loc)> = ok.iter().map(|&(e, _, s)| (e, Loc::Vram(s))).collect();
        if io.apply(&upd).is_err() {
            self.counters.maint_errors += 1;
            self.pending_c = ok.into_iter().map(|t| t.0).collect(); // retry
            return;
        }
        for (e, h, s) in ok {
            self.state[e] = KeyState::Vram(s);
            self.busy[e] = false;
            self.counters.promotions += 1;
            self.note_layer_swap(e, true);
            self.release_host(h, pins);
        }
    }

    /// B: victim leaves the slot (table -> its host copy), then the promotee's H2D targets it.
    fn phase_b(&mut self, io: &mut dyn TableIo, pins: &dyn Fn(Loc) -> bool) {
        if self.pending_b.is_empty() {
            return;
        }
        let mut run: Vec<(usize, usize)> = Vec::new();
        let mut deferred: Vec<(usize, usize)> = Vec::new();
        for (v, e) in std::mem::take(&mut self.pending_b) {
            let KeyState::Demoting { slot, .. } = self.state[v] else { continue };
            if pins(Loc::Vram(slot)) {
                self.counters.deferred_pinned += 1;
                deferred.push((v, e));
            } else {
                run.push((v, e));
            }
        }
        self.pending_b = deferred;
        if run.is_empty() {
            return;
        }
        let upd: Vec<(usize, Loc)> = run
            .iter()
            .map(|&(v, _)| match self.state[v] {
                KeyState::Demoting { host_out, .. } => (v, Loc::Host(host_out)),
                _ => unreachable!(),
            })
            .collect();
        if io.wait_tier().is_err() || io.apply(&upd).is_err() {
            // roll back: nothing changed on the device table; cancel the pairs.
            self.counters.maint_errors += 1;
            for (v, e) in run {
                if let KeyState::Demoting { slot, host_out } = self.state[v] {
                    self.state[v] = KeyState::Vram(slot);
                    self.free_host.push(host_out);
                }
                self.busy[v] = false;
                self.busy[e] = false;
                self.seed_victim[v] = false;
                self.counters.promo_aborted += 1;
            }
            return;
        }
        for (v, e) in run {
            let KeyState::Demoting { slot, host_out } = self.state[v] else { continue };
            self.state[v] = KeyState::Host(host_out);
            self.busy[v] = false;
            self.counters.demotions += 1;
            if self.seed_victim[v] {
                self.counters.demo_seed += 1;
                self.seed_victim[v] = false;
            } else {
                self.counters.demo_scan += 1;
            }
            self.note_layer_swap(v, false);
            let KeyState::Host(h) = self.state[e] else {
                self.counters.promo_aborted += 1;
                self.counters.b_orphan += 1;
                continue;
            };
            if io.h2d_tier(h, slot).is_ok() {
                self.state[e] = KeyState::Promoting { host: h, slot };
                self.pending_c.push(e);
            } else {
                // v is already served from host; the slot may be half-written -> free, not v's.
                self.counters.maint_errors += 1;
                self.counters.promo_aborted += 1;
                self.busy[e] = false;
                self.free_vram.push(slot);
            }
        }
    }

    /// A: read hit counters, pick promotions.
    fn phase_a(&mut self, io: &mut dyn TableIo, pins: &dyn Fn(Loc) -> bool) {
        let n = self.state.len();
        let mut cur = vec![0u32; n];
        if io.read_hits(&mut cur).is_err() {
            self.counters.maint_errors += 1;
            return;
        }
        self.counters.scans += 1;
        let mut cands: Vec<usize> = Vec::new();
        // Parallel per-key arrays (`cur`, `last_hits`, `freq`, `lru_tick`, `state`, `busy`)
        // share one index; an iterator over one of them would not be clearer.
        #[allow(clippy::needless_range_loop)]
        for k in 0..n {
            let delta = cur[k].wrapping_sub(self.last_hits[k]);
            self.last_hits[k] = cur[k];
            if delta > 0 {
                self.freq[k] += delta as u64;
                self.hit_sum[k] += delta as u64;
                self.lru_tick[k] = self.steps;
                if matches!(self.state[k], KeyState::Host(_)) && !self.busy[k] {
                    cands.push(k);
                }
            }
        }
        let log = laiath_diag::ENABLED && scan_log();
        if log {
            self.last_started = 0;
            self.last_vict = [f64::NAN; 4];
        }
        if cands.is_empty() {
            self.counters.scan_idle += 1;
            if log {
                eprintln!("{}", scan_log_line(self.steps, 0, 0, &[], &[], 0, "idle"));
            }
            return;
        }
        let key_cmp = |a: &f64, b: &f64| a.partial_cmp(b).unwrap_or(std::cmp::Ordering::Equal);
        cands.sort_by(|&a, &b| key_cmp(&self.score(b), &self.score(a)).then(a.cmp(&b)));
        let pm_cut = cands.len() > self.cfg.promote_max;
        let n_cands = cands.len();
        cands.truncate(self.cfg.promote_max);
        let started0 = self.counters.promo_started;
        self.start_promotions(io, pins, &cands);
        if log {
            self.last_started = (self.counters.promo_started - started0) as u32;
            let top: Vec<f64> = cands.iter().take(4).map(|&k| self.score(k)).collect();
            let stop = match self.last_stop {
                ScanStop::NoVictim => "no_victim",
                ScanStop::Score => "score",
                ScanStop::FreeHost => "free_host",
                ScanStop::Exhausted if pm_cut => "pm",
                ScanStop::Exhausted => "full",
            };
            eprintln!(
                "{}",
                scan_log_line(self.steps, n_cands, cands.len(), &top, &self.last_vict, self.last_started, stop)
            );
        }
        match self.last_stop {
            ScanStop::NoVictim => self.counters.stop_no_victim += 1,
            ScanStop::Score => self.counters.stop_score += 1,
            ScanStop::FreeHost => self.counters.stop_free_host += 1,
            ScanStop::Exhausted if pm_cut => self.counters.stop_pm += 1,
            ScanStop::Exhausted => self.counters.scan_full += 1,
        }
    }

    /// Phase A pairing: start promotions of `cands` (hottest first) over the coldest unpinned,
    /// non-transitioning VRAM victims. Returns `(consumed, more)`: candidates processed, and
    /// `false` when it stopped because no victim with a lower score is left (`true` when the list
    /// was exhausted or a free host slot was missing).
    fn start_promotions(&mut self, io: &mut dyn TableIo, pins: &dyn Fn(Loc) -> bool, cands: &[usize]) -> (usize, bool) {
        let n = self.state.len();
        let t_sel = Self::diag_now();
        // Each score computed once; at most `cands.len()` victims are consumed (one per demotion, and a
        // demotion happens at most once per candidate), so only that many smallest are ordered.
        let scored: Vec<(f64, usize)> = (0..n)
            .filter(|&k| match self.state[k] {
                KeyState::Vram(d) => !self.busy[k] && !pins(Loc::Vram(d)),
                _ => false,
            })
            .map(|k| (self.score(k), k))
            .collect();
        let victims = select_victims(scored, cands.len());
        if laiath_diag::ENABLED && scan_log() {
            self.last_vict = [f64::NAN; 4];
            for (i, &v) in victims.iter().take(4).enumerate() {
                self.last_vict[i] = self.score(v);
            }
        }
        self.stamp(3, t_sel);
        let mut vi = 0usize;
        for (i, &e) in cands.iter().enumerate() {
            let KeyState::Host(h) = self.state[e] else { continue };
            if self.busy[e] {
                continue;
            }
            if let Some(d) = self.free_vram.pop() {
                // unowned slot: no reader, no demotion needed.
                if io.h2d_tier(h, d).is_ok() {
                    self.state[e] = KeyState::Promoting { host: h, slot: d };
                    self.busy[e] = true;
                    self.pending_c.push(e);
                    self.counters.promo_started += 1;
                    self.counters.promo_free_slot += 1;
                    if self.in_seed {
                        self.counters.seed_started += 1;
                    }
                } else {
                    self.counters.maint_errors += 1;
                    self.free_vram.push(d);
                }
                continue;
            }
            let Some(&v) = victims.get(vi) else {
                self.last_stop = ScanStop::NoVictim;
                return (i, false);
            };
            if self.score(e) <= self.score(v) {
                self.last_stop = ScanStop::Score;
                return (i, false);
            }
            let KeyState::Vram(d) = self.state[v] else { continue };
            let Some(h_out) = self.free_host.pop() else {
                self.last_stop = ScanStop::FreeHost;
                return (i, true);
            };
            if io.d2h_tier(d, h_out).is_err() {
                self.counters.maint_errors += 1;
                self.free_host.push(h_out);
                continue;
            }
            vi += 1;
            self.state[v] = KeyState::Demoting { slot: d, host_out: h_out };
            self.busy[v] = true;
            self.busy[e] = true;
            self.pending_b.push((v, e));
            self.counters.promo_started += 1;
            if self.in_seed {
                self.counters.seed_started += 1;
                self.seed_victim[v] = true;
            }
        }
        self.last_stop = ScanStop::Exhausted;
        (cands.len(), true)
    }

    /// Promotions started but not yet applied or aborted (I2: `promo_started == promotions + promo_aborted + inflight`).
    pub fn inflight(&self) -> u64 {
        (self.pending_b.len() + self.pending_c.len()) as u64
    }
}

// ---------------------------------------------------------------------------
// Tests
// ---------------------------------------------------------------------------

#[cfg(test)]
mod tests {
    use super::*;
    use std::cell::{Cell, RefCell};
    use std::collections::HashSet;
    use std::rc::Rc;

    struct Xorshift(u64);
    impl Xorshift {
        fn next(&mut self) -> u64 {
            let mut x = self.0;
            x ^= x << 13;
            x ^= x >> 7;
            x ^= x << 17;
            self.0 = x;
            x
        }
        fn below(&mut self, n: usize) -> usize {
            (self.next() % n as u64) as usize
        }
        fn unit(&mut self) -> f64 {
            (self.next() >> 11) as f64 / (1u64 << 53) as f64
        }
    }

    #[derive(Clone, Copy, PartialEq, Eq, Debug, Hash)]
    enum Op {
        D2h,
        H2d,
        Wait,
        Apply,
        Hits,
        Verify,
        Sync,
    }

    /// Models async tier copies (executed at `wait_tier`), table contents and
    /// slot contents (content == key id), so every apply/readback is validated.
    pub(super) struct MockIo {
        vram: Vec<i64>,
        host: Vec<i64>,
        table: Vec<Loc>,
        inflight: Vec<(bool, usize, usize)>, // (is_d2h, from, to) resolved at wait
        pub(super) hits: Vec<u32>,
        synced: bool,
        in_call: Rc<Cell<bool>>,
        fail: HashSet<(Op, u64)>, // (op, nth call of that op)
        fail_prob: f64,
        rng: Xorshift,
        calls: std::collections::HashMap<&'static str, u64>,
        n_calls: [u64; 7],
        verify_bad: HashSet<usize>,
        log: Rc<RefCell<Vec<Op>>>,
        /// (is_d2h, key) of every tier copy issued, key = content of the source slot.
        xfers: Vec<(bool, usize)>,
        /// invariant violations seen by the mock (re-entrancy, bad slot, apply without sync);
        /// `check_table` / `assert_clean` fail the test when any was recorded.
        violations: Vec<String>,
    }

    impl MockIo {
        pub(super) fn new(m: &TableMaint, n_vram: usize, n_host: usize) -> Self {
            let mut vram = vec![-1i64; n_vram];
            let mut host = vec![-1i64; n_host];
            let table = m.initial_placement();
            for (k, l) in table.iter().enumerate() {
                match *l {
                    Loc::Vram(d) => vram[d] = k as i64,
                    Loc::Host(h) => host[h] = k as i64,
                }
            }
            Self {
                vram,
                host,
                table,
                inflight: vec![],
                hits: vec![0; m.n_keys()],
                synced: false,
                in_call: Rc::new(Cell::new(false)),
                fail: HashSet::new(),
                fail_prob: 0.0,
                rng: Xorshift(0x9E3779B97F4A7C15),
                calls: Default::default(),
                n_calls: [0; 7],
                verify_bad: HashSet::new(),
                log: Rc::new(RefCell::new(vec![])),
                xfers: vec![],
                violations: vec![],
            }
        }
        fn assert_clean(&self) {
            assert!(self.violations.is_empty(), "mock invariant violations: {:?}", self.violations);
        }
        fn enter(&mut self, op: Op) -> Result<()> {
            if self.in_call.get() {
                self.violations.push(format!("re-entrant TableIo call {op:?}"));
            }
            self.in_call.set(true);
            self.log.borrow_mut().push(op);
            let i = op as usize;
            self.n_calls[i] += 1;
            let n = self.n_calls[i];
            let inject = self.fail.contains(&(op, n))
                || (self.fail_prob > 0.0 && self.rng.unit() < self.fail_prob);
            let _ = &self.calls;
            if inject {
                self.in_call.set(false);
                bail!("injected {op:?} #{n}");
            }
            Ok(())
        }
        fn leave(&mut self) {
            self.in_call.set(false);
        }
        /// every key's table entry points at a slot holding that key's bytes.
        fn check_table(&self) {
            self.assert_clean();
            for (k, l) in self.table.iter().enumerate() {
                let c = match *l {
                    Loc::Vram(d) => self.vram[d],
                    Loc::Host(h) => self.host[h],
                };
                assert_eq!(c, k as i64, "table[{k}]={l:?} holds {c}");
            }
        }
    }

    impl TableIo for MockIo {
        fn d2h_tier(&mut self, slot: usize, host: usize) -> Result<()> {
            self.enter(Op::D2h)?;
            self.xfers.push((true, self.vram[slot].max(0) as usize));
            self.inflight.push((true, slot, host));
            self.leave();
            Ok(())
        }
        fn h2d_tier(&mut self, host: usize, slot: usize) -> Result<()> {
            self.enter(Op::H2d)?;
            self.xfers.push((false, self.host[host].max(0) as usize));
            self.inflight.push((false, host, slot));
            self.leave();
            Ok(())
        }
        fn wait_tier(&mut self) -> Result<()> {
            self.enter(Op::Wait)?;
            for (is_d2h, a, b) in std::mem::take(&mut self.inflight) {
                if is_d2h {
                    self.host[b] = self.vram[a];
                } else {
                    self.vram[b] = self.host[a];
                }
            }
            self.leave();
            Ok(())
        }
        fn device_sync(&mut self) {
            if self.in_call.get() {
                self.violations.push("re-entrant device_sync".to_string());
            }
            self.synced = true;
            self.log.borrow_mut().push(Op::Sync);
        }
        fn apply(&mut self, updates: &[(usize, Loc)]) -> Result<()> {
            self.enter(Op::Apply)?;
            if updates.len() > 512 {
                self.violations.push(format!("apply of {} updates exceeds 512", updates.len()));
            }
            for &(k, l) in updates {
                let c = match l {
                    Loc::Vram(d) => self.vram[d],
                    Loc::Host(h) => self.host[h],
                };
                if c != k as i64 {
                    self.violations.push(format!("apply {k}->{l:?}: slot holds {c} (not valid bytes)"));
                    continue;
                }
                // moving a key OFF a VRAM slot requires a sync since the last step start
                if matches!(self.table[k], Loc::Vram(_)) && matches!(l, Loc::Host(_)) && !self.synced {
                    self.violations.push("demote apply without device_sync".to_string());
                }
                self.table[k] = l;
            }
            self.leave();
            Ok(())
        }
        fn read_hits(&mut self, out: &mut [u32]) -> Result<()> {
            self.enter(Op::Hits)?;
            out.copy_from_slice(&self.hits);
            self.leave();
            Ok(())
        }
        fn verify(&mut self, key: usize, slot: usize) -> Result<bool> {
            self.enter(Op::Verify)?;
            let ok = self.vram[slot] == key as i64 && !self.verify_bad.contains(&key);
            self.leave();
            Ok(ok)
        }
    }

    pub(super) fn cfg(p: usize, every: u64) -> TableMaintCfg {
        TableMaintCfg { promote_max: p, maint_every: every, lfru: true }
    }

    /// Partition invariant: every VRAM/host slot is owned by exactly one key or
    /// sits in exactly one free list; every key sits in exactly one state.
    pub(super) fn check_accounting(m: &TableMaint, n_vram: usize, n_host: usize) {
        let mut v = vec![0u32; n_vram];
        let mut h = vec![0u32; n_host];
        for s in &m.state {
            match *s {
                KeyState::Vram(d) => v[d] += 1,
                KeyState::Host(x) => h[x] += 1,
                KeyState::Demoting { slot, host_out } => {
                    v[slot] += 1;
                    h[host_out] += 1;
                }
                KeyState::Promoting { host, slot } => {
                    v[slot] += 1;
                    h[host] += 1;
                }
            }
        }
        for &d in &m.free_vram {
            v[d] += 1;
        }
        for &x in m.free_host.iter().chain(m.deferred_free.iter()) {
            h[x] += 1;
        }
        assert!(v.iter().all(|&c| c == 1), "vram slot accounting {v:?}");
        assert!(h.iter().all(|&c| c == 1), "host slot accounting");
    }

    pub(super) fn no_pins() -> impl Fn(Loc) -> bool {
        |_| false
    }

    // -- plane offsets --------------------------------------------------

    /// The legacy push arithmetic of layers/moe_qwen.rs (base = 0), verbatim.
    fn legacy_offsets(gl: usize, ul: usize, dl: usize, dt: u32) -> Vec<usize> {
        let mut r = vec![];
        let base = 0usize;
        let nb = gl / 144;
        let (d, dm, sc) = (nb * 2, nb * 2, nb * 12);
        r.extend([base, base + d, base + d + dm, base + d + dm + sc]);
        let up = base + gl;
        let nb = ul / 144;
        let (d, dm, sc) = (nb * 2, nb * 2, nb * 12);
        r.extend([up, up + d, up + d + dm, up + d + dm + sc]);
        let db = gl + ul;
        match dt {
            12 => {
                let nb = dl / 144;
                let (a, b, c) = (nb * 2, nb * 2, nb * 12);
                r.extend([db, db + a, db + a + b, db + a + b + c]);
            }
            13 => {
                let nb = dl / 176;
                let (a, b, c, qh) = (nb * 2, nb * 2, nb * 12, nb * 32);
                r.extend([db, db + a, db + a + b, db + a + b + c, db + a + b + c + qh]);
            }
            14 => {
                let nb = dl / 210;
                let (ql, qh, sc) = (nb * 128, nb * 64, nb * 16);
                r.extend([db, db + ql, db + ql + qh, db + ql + qh + sc]);
            }
            8 => {
                let nb = dl / 34;
                r.extend([db, db + nb * 2]);
            }
            _ => unreachable!(),
        }
        r
    }

    #[laiath_test_macros::laiath_test(
        wl="ALL", suite="Pre-Checkin,CI", tier="T1", status="active", needs_gpu="no",
        model="model-agnostic", feature="M2-cache-l2,dgpu-moe-3tier", exe="none", api="none",
        judgment="deterministic-assert",
    )]
    #[test]
    fn plane_offsets_match_legacy_push() {
        // production: 2048 x 512 Q4_K gate/up (hidden 2048, inter 512), down by dtype.
        let (gl, ul) = (2048 * 512 / 256 * 144, 2048 * 512 / 256 * 144);
        for (dt, bsz, blk) in [(12u32, 144usize, 256usize), (13, 176, 256), (14, 210, 256), (8, 34, 32)] {
            for nb_scale in [1usize, 7, 4096] {
                let dl = nb_scale * bsz;
                let (offs, n) = expert_plane_offsets(gl, ul, dl, dt).unwrap();
                let want = legacy_offsets(gl, ul, dl, dt);
                assert_eq!(n, want.len(), "dtype {dt}");
                let got: Vec<usize> = offs[..n].iter().map(|&x| x as usize).collect();
                assert_eq!(got, want, "dtype {dt} nb {nb_scale}");
                assert!(offs[n..].iter().all(|&x| x == 0));
                let _ = blk;
            }
        }
        assert_eq!(expert_plane_offsets(1, 1, 1, 12).unwrap().1, 12);
        assert_eq!(expert_plane_offsets(144, 144, 176, 13).unwrap().1, 13);
        assert!(expert_plane_offsets(144, 144, 144, 99).is_err());
    }

    // -- gates ------------------------------------------------------------

    #[laiath_test_macros::laiath_test(
        wl="ALL", suite="Pre-Checkin,CI", tier="T1", status="active", needs_gpu="no",
        model="model-agnostic", feature="M2-cache-l2,dgpu-moe-3tier", exe="none", api="none",
        judgment="deterministic-assert",
    )]
    #[test]
    fn table_fill_error_falls_back() {
        let ran = Cell::new(false);
        let m = table_init_decision(true, true, || {
            ran.set(true);
            bail!("ssd read")
        });
        assert!(ran.get());
        assert_eq!(m, TableMode::Off("fill_error"));
        assert_eq!(table_init_decision(true, true, || Ok(())), TableMode::On);
    }

    #[laiath_test_macros::laiath_test(
        wl="ALL", suite="Pre-Checkin,CI", tier="T1", status="active", needs_gpu="no",
        model="model-agnostic", feature="M2-cache-l2,dgpu-moe-3tier", exe="none", api="none",
        judgment="deterministic-assert",
    )]
    #[test]
    fn table_requires_full_coverage() {
        let ran = Cell::new(false);
        let m = table_init_decision(true, false, || {
            ran.set(true);
            Ok(())
        });
        assert_eq!(m, TableMode::Off("coverage"));
        assert!(!ran.get(), "fill must not run without coverage");
        assert_eq!(table_init_decision(false, true, || Ok(())), TableMode::Off("env"));
        // the state machine itself refuses partial coverage
        assert!(TableMaint::try_new(4, 16, 20, 43, cfg(4, 1)).is_err());
        assert!(TableMaint::try_new(4, 16, 20, 44, cfg(4, 1)).is_ok());
    }

    #[laiath_test_macros::laiath_test(
        wl="ALL", suite="Pre-Checkin,CI", tier="T1", status="active", needs_gpu="no",
        model="model-agnostic", feature="M2-cache-l2,dgpu-moe-3tier", exe="none", api="none",
        judgment="deterministic-assert",
    )]
    #[test]
    fn plane_offsets_qwen4exp_3plane() {
        let (gl, ul, dl) = (335_872usize, 335_872usize, 838_656usize);
        let (offs, n) = expert_plane_offsets(gl, ul, dl, QWEN4EXP_DOWN_DTYPE).unwrap();
        assert_eq!(n, 3);
        assert_eq!(offs[..3], [0u64, gl as u64, (gl + ul) as u64]);
        assert!(offs[3..].iter().all(|&x| x == 0));
        // positive control: another down dtype does not take the 3-plane arm
        assert_ne!(expert_plane_offsets(gl, ul, dl, 12).unwrap().1, 3);
    }

    #[laiath_test_macros::laiath_test(
        wl="ALL", suite="Pre-Checkin,CI", tier="T1", status="active", needs_gpu="no",
        model="model-agnostic", feature="M2-cache-l2,dgpu-moe-3tier", exe="none", api="none",
        judgment="deterministic-assert",
    )]
    #[test]
    fn qwen4exp_layer_table_ok_rejects_mixed() {
        assert!(qwen4exp_layer_table_ok(22, 22, 42));
        assert!(qwen4exp_layer_table_ok(16, 16, 42));
        assert!(qwen4exp_layer_table_ok(29, 29, 42));
        assert!(!qwen4exp_layer_table_ok(22, 16, 42));
        assert!(!qwen4exp_layer_table_ok(12, 12, 42));
        assert!(!qwen4exp_layer_table_ok(22, 22, 12));
    }

    #[laiath_test_macros::laiath_test(
        wl="ALL", suite="Pre-Checkin,CI", tier="T1", status="active", needs_gpu="no",
        model="model-agnostic", feature="M2-cache-l2,dgpu-moe-3tier", exe="none", api="none",
        judgment="deterministic-assert",
    )]
    #[test]
    fn table_decision_qwen4exp() {
        let off = |env, cov| table_init_decision(env, cov, || Ok(()));
        let line = |m| table_mode_echo(m, 3, true, 14000, 9831);
        assert_eq!(line(off(true, false)), "[moe_tiers] table mode=off reason=coverage");
        assert_eq!(line(off(false, true)), "[moe_tiers] table mode=off reason=env");
        assert_eq!(
            line(off(true, true)),
            "[moe_tiers] table mode=on planes=3 coverage_full=1 vram_slots=14000 host_slots=9831"
        );
    }

    #[laiath_test_macros::laiath_test(
        wl="ALL", suite="Pre-Checkin,CI", tier="T1", status="active", needs_gpu="no",
        model="model-agnostic", feature="M2-cache-l2,dgpu-moe-3tier,smoe-substitution", exe="none", api="none",
        judgment="deterministic-assert",
    )]
    #[test]
    fn table_mode_smoe_gate() {
        // legacy host-side substitution stays off in table mode
        for smoe in [false, true] {
            assert!(!smoe_substitution_active(smoe, true));
        }
        assert!(smoe_substitution_active(true, false));
        assert!(!smoe_substitution_active(false, false));
        // table-mode device substitution: smoe && table && decode/verify only (never prefill)
        for smoe in [false, true] {
            for table in [false, true] {
                for streaming in [false, true] {
                    assert_eq!(
                        table_smoe_substitution_active(smoe, table, streaming),
                        smoe && table && streaming,
                        "smoe={smoe} table={table} streaming={streaming}"
                    );
                }
            }
        }
        assert!(!table_smoe_substitution_active(true, true, false), "prefill never substitutes");
    }

    #[laiath_test_macros::laiath_test(
        wl="ALL", suite="Pre-Checkin,CI", tier="T1", status="active", needs_gpu="no",
        model="model-agnostic", feature="M2-cache-l2,dgpu-moe-3tier,smoe-substitution", exe="none", api="none",
        judgment="deterministic-assert",
    )]
    #[test]
    fn table_substitute_ref_matrix() {
        const LO: u64 = 0x1000;
        const HI: u64 = 0x2000;
        const V: u64 = 0x1100; // in slab
        const H: u64 = 0x9000; // host
        let ne = 8usize;
        // experts 0,1 in top-2 of token 0; ranks 3.. are 2,3,4,...
        let mut table = vec![V; ne];
        table[0] = H; // requested, host
        let row0 = [3.0f32, 2.9, 2.8, 2.7, 2.6, 0.1, 0.0, -1.0];
        let row1 = [3.0f32, 2.9, 2.8, 2.7, 2.6, 0.1, 0.0, -1.0];
        // token 1 has a big gap between L_miss (idx 0) and S -> no substitution
        let row2 = [9.0f32, 0.5, 0.4, 0.3, 0.2, 0.1, 0.0, -1.0];
        let mut logits = Vec::new();
        for r in [row0, row1, row2] {
            logits.extend_from_slice(&r);
        }
        // n_used=2, 3 tokens; expert 0 requested by tokens 0 and 2 (same expert, different token rows)
        let topk = [0, 1, 1, 2, 0, 1];
        let r = table_substitute_ref(&logits, &topk, ne, 2, &table, LO, HI, 0.35, 0);
        assert_eq!(r.host_demand, 2);
        // token 0: L_miss=3.0, S=2.8 (expert 2): alpha_miss = e^0.2-1 = 0.22 <= .35; c=2 alpha_sub 0 -> sub 2
        assert_eq!(r.subst[0], Some(2));
        // token 2: 9.0 - 0.4 = 8.6 -> alpha_miss huge -> none
        assert_eq!(r.subst[4], None);
        assert_eq!(r.subs, 1);
        assert!(r.subs <= r.host_demand);
        // VRAM-resident requests are untouched
        assert_eq!(r.subst[1], None);

        // candidate host-resident -> skipped for the next one
        let mut t2 = table.clone();
        t2[2] = H;
        let r = table_substitute_ref(&logits[..ne], &[0, 1], ne, 2, &t2, LO, HI, 0.35, 0);
        assert_eq!(r.subst[0], Some(3), "expert 2 is host-resident; 3 (2.7, within alpha_sub) supplies");
        // alpha_sub edge: candidate too far below S -> none
        let mut far = logits[..ne].to_vec();
        far[3] = 2.8 - 1.0;
        let r = table_substitute_ref(&far, &[0, 1], ne, 2, &t2, LO, HI, 0.35, 0);
        // ranks by logit: 4 (2.6) is next after 2 (2.8); 2.8-2.6=.2 <= -ln(.65)=.43 -> 4
        assert_eq!(r.subst[0], Some(4));
        // pointer exactly at hi is host (excluded); at lo is VRAM
        let mut t3 = table.clone();
        t3[2] = HI;
        t3[3] = LO;
        let r = table_substitute_ref(&logits[..ne], &[0, 1], ne, 2, &t3, LO, HI, 0.35, 0);
        assert_eq!(r.subst[0], Some(3));
        // alpha 0 -> only exact ties pass: tie rank order picks the lower expert id
        let tie = [0.5f32, 1.0, 0.5, 0.5, 0.5, 0.5, 0.5, 0.5];
        let r = table_substitute_ref(&tie, &[0, 1], ne, 2, &table, LO, HI, 0.0, 0);
        assert_eq!(r.subst[0], Some(2));
        // S == 0 (either sign) -> legacy "no substitution"
        for z in [0.0f32, -0.0] {
            let zr = [0.1f32, 0.05, z, -0.1, -0.2, -0.3, -0.4, -0.5];
            let r = table_substitute_ref(&zr, &[0, 1], ne, 2, &table, LO, HI, 0.9, 0);
            assert_eq!((r.subst[0], r.host_demand), (None, 1));
        }
        // NaN L_miss -> none
        let mut nan = logits[..ne].to_vec();
        nan[0] = f32::NAN;
        assert_eq!(table_substitute_ref(&nan, &[0, 1], ne, 2, &table, LO, HI, 0.35, 0).subst[0], None);
        // n_used >= 16: no candidates
        let big_ne = 20;
        let tb = vec![H; big_ne];
        let bl: Vec<f32> = (0..big_ne).map(|i| i as f32).collect();
        let bk: Vec<i32> = (0..16).collect();
        let r = table_substitute_ref(&bl, &bk, big_ne, 16, &tb, LO, HI, 0.35, 0);
        assert_eq!((r.subs, r.host_demand), (0, 16));
        // empty slab: everything filled is host demand, nothing substitutes
        let r = table_substitute_ref(&logits[..ne], &[0, 1], ne, 2, &table, LO, LO, 0.35, 0);
        assert_eq!((r.subs, r.host_demand), (0, 2));
    }

    #[laiath_test_macros::laiath_test(
        wl="ALL", suite="Pre-Checkin,CI", tier="T1", status="active", needs_gpu="no",
        model="model-agnostic", feature="M2-cache-l2,dgpu-moe-3tier,smoe-substitution", exe="none", api="none",
        judgment="deterministic-assert",
    )]
    #[test]
    fn table_substitute_ref_strided() {
        const LO: u64 = 0x1000;
        const HI: u64 = 0x2000;
        const V: u64 = 0x1100;
        const H: u64 = 0x9000;
        let ne = 8usize;
        let mut table = vec![V; ne];
        table[0] = H;
        // 2 tokens, stride 9; slot 8 of row 0 is 9.0 so a stride-8 read of token 1 sees [9.0, 3.0, 2.9, ...]
        let row = [3.0f32, 2.9, 2.8, 2.7, 2.6, 0.1, 0.0, -1.0];
        let mut logits = Vec::new();
        for _ in 0..2 {
            logits.extend_from_slice(&row);
            logits.push(9.0);
        }
        // token 0 requests resident experts (no demand); token 1 requests host expert 0
        let topk = [2, 3, 0, 1];
        let strided = table_substitute_ref(&logits, &topk, ne, 2, &table, LO, HI, 0.35, 9);
        assert_eq!(strided.host_demand, 1);
        assert_eq!(strided.subst[2], Some(2), "stride 9: L_miss=3.0, S=2.8 -> expert 2");
        let misread = table_substitute_ref(&logits, &topk, ne, 2, &table, LO, HI, 0.35, 0);
        assert_eq!(misread.subst[2], None, "stride 8 misreads token 1 (L_miss=9.0) -> no substitution");
        assert_ne!(strided.subst, misread.subst);
    }

    #[laiath_test_macros::laiath_test(
        wl="ALL", suite="Pre-Checkin,CI", tier="T1", status="active", needs_gpu="no",
        model="model-agnostic", feature="M2-cache-l2,dgpu-moe-3tier", exe="none", api="none",
        judgment="deterministic-assert",
    )]
    #[test]
    fn gather_plan_overflow_zero_copy() {
        // 100 vram, 200 non-vram, STG 128 -> 128 staged then 72 zero-copy.
        let is_vram: Vec<bool> = (0..300).map(|i| i % 3 == 0).collect();
        let n_non = is_vram.iter().filter(|v| !**v).count();
        let p = plan_prefill_sources(&is_vram, 128);
        assert_eq!(p.len(), 300);
        let staged: Vec<usize> = p.iter().filter_map(|s| if let GatherSrc::Staged(k) = s { Some(*k) } else { None }).collect();
        assert_eq!(staged, (0..128).collect::<Vec<_>>(), "unique dense staging indices");
        assert_eq!(p.iter().filter(|s| **s == GatherSrc::ZeroCopy).count(), n_non - 128);
        for (i, s) in p.iter().enumerate() {
            assert_eq!(is_vram[i], *s == GatherSrc::Vram);
        }
        // warm 32K layer (153.6 vram / 102.2 host): everything staged at STG=128
        let warm: Vec<bool> = (0..256).map(|i| i < 154).collect();
        assert!(!plan_prefill_sources(&warm, 128).contains(&GatherSrc::ZeroCopy));
        // STG=0: pure zero-copy
        let z = plan_prefill_sources(&is_vram, 0);
        assert!(z.iter().all(|s| matches!(s, GatherSrc::Vram | GatherSrc::ZeroCopy)));
    }

    #[laiath_test_macros::laiath_test(
        wl="ALL", suite="Pre-Checkin,CI", tier="T1", status="active", needs_gpu="no",
        model="model-agnostic", feature="M2-cache-l2,dgpu-moe-3tier", exe="none", api="none",
        judgment="deterministic-assert",
    )]
    #[test]
    fn gather_plan_staging_absent_falls_back() {
        assert!(prefill_gather_mode(true, 128, true));
        assert!(!prefill_gather_mode(true, 128, false), "staging alloc failed -> host assembly");
        assert!(prefill_gather_mode(true, 0, false), "STG=0 needs no staging");
        assert!(!prefill_gather_mode(false, 128, true));
    }

    // -- state machine ----------------------------------------------------

    /// small shape: 4 layers x 16 experts, 24 vram, 48 host slots (64 keys).
    fn small() -> (TableMaint, MockIo) {
        let m = TableMaint::new(4, 16, 24, 48, cfg(4, 1));
        let io = MockIo::new(&m, 24, 48);
        (m, io)
    }

    fn hot(io: &mut MockIo, key: usize, n: u32) {
        io.hits[key] += n;
    }

    /// MockIo plus an in-flight reader on every VRAM slot that retires only on `device_sync` (WP12 WAR rule).
    struct BusyIo {
        inner: MockIo,
        retired: bool,
        violations: Vec<String>,
        hits_seen: Vec<u32>,
    }

    impl TableIo for BusyIo {
        fn d2h_tier(&mut self, slot: usize, host: usize) -> Result<()> {
            if !self.retired {
                self.violations.push(format!("d2h from slot {slot} before device_sync"));
            }
            self.inner.d2h_tier(slot, host)
        }
        fn h2d_tier(&mut self, host: usize, slot: usize) -> Result<()> {
            if !self.retired {
                self.violations.push(format!("h2d into slot {slot} before device_sync"));
            }
            self.inner.h2d_tier(host, slot)
        }
        fn wait_tier(&mut self) -> Result<()> {
            self.inner.wait_tier()
        }
        fn device_sync(&mut self) {
            self.retired = true;
            self.inner.device_sync()
        }
        fn apply(&mut self, updates: &[(usize, Loc)]) -> Result<()> {
            self.inner.apply(updates)
        }
        fn read_hits(&mut self, out: &mut [u32]) -> Result<()> {
            self.inner.read_hits(out)?;
            self.hits_seen = out.to_vec();
            Ok(())
        }
    }

    #[laiath_test_macros::laiath_test(
        wl="ALL", suite="Pre-Checkin,CI", tier="T1", status="active", needs_gpu="no",
        model="model-agnostic", feature="M2-cache-l2,dgpu-moe-3tier", exe="none", api="none",
        judgment="deterministic-assert",
    )]
    #[test]
    fn maint_slot_busy_until_event() {
        let (mut m, io) = small();
        let (mut m_ref, mut io_ref) = small();
        let mut busy = BusyIo { inner: io, retired: false, violations: vec![], hits_seen: vec![] };
        for k in 12..16 {
            hot(&mut busy.inner, k, 30);
            hot(&mut io_ref, k, 30);
        }
        let recorded = busy.inner.hits.clone();
        for _ in 0..4 {
            busy.retired = false; // a new round's readers are in flight again
            m.step(&mut busy, &no_pins()).unwrap();
            m_ref.step(&mut io_ref, &no_pins()).unwrap();
        }
        assert!(busy.violations.is_empty(), "copy before the readers retired: {:?}", busy.violations);
        assert_eq!(busy.hits_seen, recorded, "phase A read the counts recorded before the step");
        assert!(m.counters().demotions > 0 && m.counters().promotions > 0, "{:?}", m.counters());
        assert_eq!(m.counters(), m_ref.counters(), "policy counters equal the unchanged synchronous run");
        busy.inner.check_table();
    }

    /// WP-S1q78: the overlapped maintenance view of `BusyIo`: the readers retire at "pre" (the verify drained point),
    /// the step's `device_sync` skips the retire flag when `drained`, and phase A reads a hit snapshot taken at "pre".
    struct SnapIo {
        busy: BusyIo,
        snap: Option<Vec<u32>>,
        drained: bool,
    }

    impl TableIo for SnapIo {
        fn d2h_tier(&mut self, slot: usize, host: usize) -> Result<()> {
            self.busy.d2h_tier(slot, host)
        }
        fn h2d_tier(&mut self, host: usize, slot: usize) -> Result<()> {
            self.busy.h2d_tier(host, slot)
        }
        fn wait_tier(&mut self) -> Result<()> {
            self.busy.wait_tier()
        }
        fn device_sync(&mut self) {
            if !self.drained {
                self.busy.device_sync();
            }
        }
        fn apply(&mut self, updates: &[(usize, Loc)]) -> Result<()> {
            self.busy.apply(updates)
        }
        fn read_hits(&mut self, out: &mut [u32]) -> Result<()> {
            match &self.snap {
                Some(s) => {
                    out.copy_from_slice(s);
                    self.busy.hits_seen = out.to_vec();
                    Ok(())
                }
                None => self.busy.read_hits(out),
            }
        }
    }

    /// HOOK-CHANGE-TRIAGE n/a (new test). WP-S1q78 C3/C4: maintenance split into pre (retire + hit snapshot) and
    /// post (step with a skipped sync, snapshot hits) decides exactly like the serial step; `will_run` equals the
    /// step's run condition; the positive control (readers never retired) must record WAR violations.
    #[laiath_test_macros::laiath_test(
        wl="ALL", suite="Pre-Checkin,CI", tier="T1", status="active", needs_gpu="no",
        model="model-agnostic", feature="M2-cache-l2,dgpu-moe-3tier", exe="none", api="none",
        judgment="deterministic-assert",
    )]
    #[test]
    fn maint_overlap_snapshot_equals_serial() {
        let mk = || {
            let m = TableMaint::new(4, 16, 24, 48, cfg(4, 3));
            let io = MockIo::new(&m, 24, 48);
            (m, io)
        };
        let (mut m, io) = mk();
        let (mut m_ref, mut io_ref) = mk();
        let mut sio = SnapIo {
            busy: BusyIo { inner: io, retired: false, violations: vec![], hits_seen: vec![] },
            snap: None,
            drained: true,
        };
        let mut ran = 0;
        for round in 0..8usize {
            for k in 12..16 {
                let n = 10 + (round as u32 + k as u32) % 7;
                hot(&mut sio.busy.inner, k, n);
                hot(&mut io_ref, k, n);
            }
            // "pre": the verify's argmax readback retired the round's readers. That drained point is the sync the
            // demote rule needs, so both views of it are set: BusyIo's WAR flag and MockIo's sync-before-demote flag.
            sio.busy.retired = true;
            sio.busy.inner.synced = true;
            let will = m.will_run();
            let scan_due = (m.counters().steps + 1) % 3 == 0;
            sio.snap = scan_due.then(|| sio.busy.inner.hits.clone());
            let syncs0 = m.counters().syncs;
            // "post": after the draft chain; the sync is skipped (drained).
            m.step(&mut sio, &no_pins()).unwrap();
            m_ref.step(&mut io_ref, &no_pins()).unwrap();
            let ran_now = m.counters().syncs > syncs0;
            assert_eq!(will, ran_now, "round {round}: will_run != step's run condition");
            ran += ran_now as u32;
            // the next round's readers are in flight again
            sio.busy.retired = false;
            sio.busy.inner.synced = false;
        }
        assert!(ran >= 2, "scan steps must run, ran={ran}");
        assert!(sio.busy.violations.is_empty(), "WAR violations: {:?}", sio.busy.violations);
        assert!(m.counters().demotions > 0 && m.counters().promotions > 0, "{:?}", m.counters());
        assert_eq!(m.counters(), m_ref.counters(), "policy counters equal the serial MockIo run");
        sio.busy.inner.check_table();

        // Positive control: readers never retired at "pre" and the sync skipped => the mock must see violations.
        let (mut m2, io2) = small();
        let mut bad = SnapIo {
            busy: BusyIo { inner: io2, retired: false, violations: vec![], hits_seen: vec![] },
            snap: None,
            drained: true,
        };
        for k in 12..16 {
            hot(&mut bad.busy.inner, k, 30);
        }
        for _ in 0..4 {
            m2.step(&mut bad, &no_pins()).unwrap();
        }
        assert!(!bad.busy.violations.is_empty(), "control: a skipped sync with live readers must be a violation");
        assert!(
            bad.busy.inner.violations.iter().any(|v| v == "demote apply without device_sync"),
            "control: a demote with no retire point must trip the mock's sync rule: {:?}",
            bad.busy.inner.violations
        );
    }

    /// MockIo plus a call-order record of the tier copies, waits and applies (WP18b / DA-41).
    #[derive(Debug, Clone, Copy, PartialEq)]
    enum Ev {
        D2h(usize, usize),
        H2d(usize, usize),
        Wait,
        Apply(Loc),
    }
    struct OrderIo {
        inner: MockIo,
        ev: Vec<Ev>,
    }
    impl TableIo for OrderIo {
        fn d2h_tier(&mut self, slot: usize, host: usize) -> Result<()> {
            self.ev.push(Ev::D2h(slot, host));
            self.inner.d2h_tier(slot, host)
        }
        fn h2d_tier(&mut self, host: usize, slot: usize) -> Result<()> {
            self.ev.push(Ev::H2d(host, slot));
            self.inner.h2d_tier(host, slot)
        }
        fn wait_tier(&mut self) -> Result<()> {
            self.ev.push(Ev::Wait);
            self.inner.wait_tier()
        }
        fn device_sync(&mut self) {
            self.inner.device_sync()
        }
        fn apply(&mut self, updates: &[(usize, Loc)]) -> Result<()> {
            for &(_, l) in updates {
                self.ev.push(Ev::Apply(l));
            }
            self.inner.apply(updates)
        }
        fn read_hits(&mut self, out: &mut [u32]) -> Result<()> {
            self.inner.read_hits(out)
        }
    }

    /// WP18b / DA-41: an async demotion d2h is retired by a `wait_tier` before its host slot is applied/read
    /// and before any h2d into its freed VRAM slot.
    #[laiath_test_macros::laiath_test(
        wl="ALL", suite="Pre-Checkin,CI", tier="T1", status="active", needs_gpu="no",
        model="model-agnostic", feature="M2-cache-l2,dgpu-moe-3tier", exe="none", api="none",
        judgment="deterministic-assert",
    )]
    #[test]
    fn table_demote_async_retired_at_phase_b() {
        let (mut m, inner) = small();
        let mut io = OrderIo { inner, ev: vec![] };
        for k in 12..16 {
            hot(&mut io.inner, k, 30);
        }
        for _ in 0..6 {
            m.step(&mut io, &no_pins()).unwrap();
        }
        let ev = io.ev.clone();
        let mut n_d2h = 0;
        for (i, e) in ev.iter().enumerate() {
            let Ev::D2h(slot, host) = *e else { continue };
            n_d2h += 1;
            let wait = ev[i + 1..].iter().position(|x| *x == Ev::Wait).map(|p| i + 1 + p);
            let wait = wait.unwrap_or_else(|| panic!("d2h({slot},{host}) never retired by a wait: {ev:?}"));
            for x in &ev[i + 1..wait] {
                assert_ne!(*x, Ev::Apply(Loc::Host(host)), "host slot {host} applied before the wait: {ev:?}");
                if let Ev::H2d(_, d) = *x {
                    assert_ne!(d, slot, "h2d into VRAM slot {slot} before the d2h retired: {ev:?}");
                }
            }
        }
        assert!(n_d2h > 0 && m.counters().demotions > 0, "no demotion exercised: {ev:?}");
        io.inner.check_table();
    }

    #[laiath_test_macros::laiath_test(
        wl="ALL", suite="Pre-Checkin,CI", tier="T1", status="active", needs_gpu="no",
        model="model-agnostic", feature="M2-cache-l2,dgpu-moe-3tier", exe="none", api="none",
        judgment="deterministic-assert",
    )]
    #[test]
    fn table_step_default_sync() {
        let (mut m, mut io) = small();
        hot(&mut io, 15, 50);
        m.step(&mut io, &no_pins()).unwrap(); // A leaves a pending B
        assert!(!m.pending_b.is_empty());
        let (syncs0, log0) = (m.counters().syncs, io.log.borrow().len());
        m.step(&mut io, &no_pins()).unwrap(); // default entry with pending work
        assert_eq!(m.counters().syncs, syncs0 + 1, "one device_sync per step");
        assert_eq!(io.log.borrow()[log0], Op::Sync, "device_sync is the first IO of the step");
        io.assert_clean();
    }

    #[laiath_test_macros::laiath_test(
        wl="ALL", suite="Pre-Checkin,CI", tier="T1", status="active", needs_gpu="no",
        model="model-agnostic", feature="M2-cache-l2,dgpu-moe-3tier", exe="none", api="none",
        judgment="deterministic-assert",
    )]
    #[test]
    fn table_phase_matrix() {
        // key 15 (layer 0, host) is hot; victim = a VRAM key. Matrix: victim slot pinned?
        // x promotee host slot pinned? Phases A (step 1), B (step 2), C (step 3).
        for vpin in [false, true] {
            for hpin in [false, true] {
                let (mut m, mut io) = small();
                let v_slots: HashSet<usize> = (0..24).collect();
                let pinned: RefCell<HashSet<Loc>> = RefCell::new(HashSet::new());
                let pins = |l: Loc| pinned.borrow().contains(&l);
                let KeyState::Host(h) = m.key_state(15) else { panic!() };
                if hpin {
                    pinned.borrow_mut().insert(Loc::Host(h));
                }
                if vpin {
                    for &d in &v_slots {
                        pinned.borrow_mut().insert(Loc::Vram(d));
                    }
                }
                hot(&mut io, 15, 50);
                // A
                io.synced = false;
                m.step(&mut io, &pins).unwrap();
                io.check_table();
                if vpin {
                    // every VRAM slot pinned: no victim chosen at all
                    assert_eq!(m.key_state(15), KeyState::Host(h));
                    assert!(m.pending_b.is_empty());
                    assert_eq!(m.counters().demotions, 0);
                    continue;
                }
                assert!(matches!(m.key_state(15), KeyState::Host(_)), "A leaves table unchanged");
                assert_eq!(m.pending_b.len(), 1);
                let (v, _) = m.pending_b[0];
                let KeyState::Demoting { slot: d, host_out } = m.key_state(v) else { panic!() };
                assert_eq!(m.source_of(v), Loc::Vram(d), "victim still served from VRAM after A");
                // B
                io.synced = false;
                m.step(&mut io, &pins).unwrap();
                io.check_table();
                assert_eq!(m.key_state(v), KeyState::Host(host_out));
                assert_eq!(m.key_state(15), KeyState::Promoting { host: h, slot: d });
                assert_eq!(m.source_of(15), Loc::Host(h), "promotee still served from host after B");
                // C
                io.synced = false;
                m.step(&mut io, &pins).unwrap();
                io.check_table();
                assert_eq!(m.key_state(15), KeyState::Vram(d));
                assert_eq!(io.table[15], Loc::Vram(d));
                if hpin {
                    assert!(m.deferred_free.contains(&h) && !m.free_host.contains(&h));
                    m.on_unpin(Loc::Host(h));
                }
                assert!(m.free_host.contains(&h) && m.deferred_free.is_empty());
                check_accounting(&m, 24, 48);
                let c = m.counters();
                assert_eq!((c.promotions, c.demotions, c.maint_errors), (1, 1, 0));
            }
        }
    }

    #[laiath_test_macros::laiath_test(
        wl="ALL", suite="Pre-Checkin,CI", tier="T1", status="active", needs_gpu="no",
        model="model-agnostic", feature="M2-cache-l2,dgpu-moe-3tier", exe="none", api="none",
        judgment="deterministic-assert",
    )]
    #[test]
    fn table_accounting_conserved() {
        let (mut m, mut io) = small();
        let mut rng = Xorshift(12345);
        for step in 0..300 {
            for _ in 0..8 {
                let k = rng.below(64);
                io.hits[k] = io.hits[k].wrapping_add(1 + rng.below(5) as u32);
            }
            io.synced = false;
            m.step(&mut io, &no_pins()).unwrap();
            check_accounting(&m, 24, 48);
            io.check_table();
            let _ = step;
        }
        assert!(m.counters().promotions > 0);
        // u32 wrap of the monotonic hit counters is handled (wrapping_sub)
        for h in io.hits.iter_mut() {
            *h = u32::MAX - 1;
        }
        m.step(&mut io, &no_pins()).unwrap();
        for h in io.hits.iter_mut() {
            *h = h.wrapping_add(10);
        }
        m.step(&mut io, &no_pins()).unwrap();
        check_accounting(&m, 24, 48);
        io.assert_clean();
    }

    #[laiath_test_macros::laiath_test(
        wl="ALL", suite="Pre-Checkin,CI", tier="T1", status="active", needs_gpu="no",
        model="model-agnostic", feature="M2-cache-l2,dgpu-moe-3tier", exe="none", api="none",
        judgment="deterministic-assert",
    )]
    #[test]
    fn scan_log_line_format() {
        let line = scan_log_line(7, 12, 8, &[1.5, 0.25], &[0.1], 3, "score");
        assert_eq!(
            line,
            "[q4e_scan] step=7 cands=12 kept=8 top=1.5000,0.2500,-,- vict=0.1000,-,-,- started=3 stop=score"
        );
        let idle = scan_log_line(1, 0, 0, &[], &[], 0, "idle");
        assert_eq!(idle, "[q4e_scan] step=1 cands=0 kept=0 top=-,-,-,- vict=-,-,-,- started=0 stop=idle");
        let nan = scan_log_line(2, 1, 1, &[2.0], &[f64::NAN, 0.5], 1, "no_victim");
        assert!(nan.contains("vict=-,0.5000,-,-"), "{nan}");
        for s in ["idle", "free_host", "pm", "score", "no_victim", "full"] {
            assert!(scan_log_line(0, 0, 0, &[], &[], 0, s).ends_with(&format!("stop={s}")));
        }
    }

    #[cfg(feature = "diagnostics")]
    #[laiath_test_macros::laiath_test(
        wl="ALL", suite="Pre-Checkin,CI", tier="T1", status="active", needs_gpu="no",
        model="model-agnostic", feature="M2-cache-l2,dgpu-moe-3tier", exe="none", api="none",
        judgment="deterministic-assert",
    )]
    #[test]
    fn scan_log_counts_match_counters() {
        let (mut m, mut io) = small();
        let mut rng = Xorshift(777);
        let mut started_sum = 0u64;
        let scans0 = m.counters().scans;
        for _ in 0..200 {
            for _ in 0..8 {
                let k = rng.below(64);
                io.hits[k] = io.hits[k].wrapping_add(1 + rng.below(5) as u32);
            }
            io.synced = false;
            m.step(&mut io, &no_pins()).unwrap();
            started_sum += m.last_started as u64;
        }
        let c = m.counters();
        assert!(c.scans > scans0 && started_sum > 0);
        assert_eq!(started_sum, c.promo_started - c.seed_started);
    }

    #[laiath_test_macros::laiath_test(
        wl="ALL", suite="Pre-Checkin,CI", tier="T1", status="active", needs_gpu="no",
        model="model-agnostic", feature="M2-cache-l2,dgpu-moe-3tier", exe="none", api="none",
        judgment="deterministic-assert",
    )]
    #[test]
    fn table_pinned_slot_defers_phase_b() {
        let (mut m, mut io) = small();
        let pinned: RefCell<HashSet<Loc>> = RefCell::new(HashSet::new());
        let pins = |l: Loc| pinned.borrow().contains(&l);
        hot(&mut io, 15, 50);
        m.step(&mut io, &pins).unwrap(); // A
        let (v, e) = m.pending_b[0];
        let KeyState::Demoting { slot: d, .. } = m.key_state(v) else { panic!() };
        pinned.borrow_mut().insert(Loc::Vram(d)); // prefill ring pins v's slot after A
        let before = io.log.borrow().len();
        for _ in 0..5 {
            m.step(&mut io, &pins).unwrap();
            assert_eq!(io.vram[d], v as i64, "pinned slot not overwritten");
            assert_eq!(io.table[v], Loc::Vram(d), "pinned victim stays mapped");
            io.check_table();
        }
        assert_eq!(m.counters().deferred_pinned, 5);
        assert!(!io.log.borrow()[before..].contains(&Op::H2d) && !io.log.borrow()[before..].contains(&Op::Apply));
        pinned.borrow_mut().clear();
        m.step(&mut io, &pins).unwrap(); // B
        m.step(&mut io, &pins).unwrap(); // C
        assert_eq!(m.key_state(e), KeyState::Vram(d));
        assert!(matches!(m.key_state(v), KeyState::Host(_)));
        check_accounting(&m, 24, 48);
        // a pinned VRAM slot is never chosen as a victim in the first place
        let (mut m2, mut io2) = small();
        let KeyState::Vram(d0) = m2.key_state(0) else { panic!() };
        let pin0 = move |l: Loc| l == Loc::Vram(d0);
        for k in 20..30 {
            if matches!(m2.key_state(k), KeyState::Host(_)) {
                hot(&mut io2, k, 40);
            }
        }
        for _ in 0..30 {
            m2.step(&mut io2, &pin0).unwrap();
            assert_eq!(m2.key_state(0), KeyState::Vram(d0));
        }
        io.assert_clean();
        io2.assert_clean();
    }

    #[laiath_test_macros::laiath_test(
        wl="ALL", suite="Pre-Checkin,CI", tier="T1", status="active", needs_gpu="no",
        model="model-agnostic", feature="M2-cache-l2,dgpu-moe-3tier", exe="none", api="none",
        judgment="deterministic-assert",
    )]
    #[test]
    fn table_rollback_on_copy_error() {
        // each injection point; afterwards the table is valid + accounting holds, the
        // error is counted, and a later clean run still promotes.
        for (op, nth) in [(Op::D2h, 1), (Op::Wait, 1), (Op::Apply, 1), (Op::H2d, 1), (Op::Wait, 2), (Op::Apply, 2), (Op::Hits, 1), (Op::Verify, 1)] {
            let (mut m, mut io) = small();
            io.fail.insert((op, nth));
            hot(&mut io, 15, 50);
            for _ in 0..6 {
                io.synced = false;
                m.step(&mut io, &no_pins()).unwrap();
                io.check_table();
                check_accounting(&m, 24, 48);
            }
            assert!(m.counters().maint_errors >= 1, "{op:?}#{nth} counted");
            // pre-phase state restored for A..B failures: victim not lost
            for _ in 0..40 {
                hot(&mut io, 15, 1);
                hot(&mut io, 14, 1);
                io.synced = false;
                m.step(&mut io, &no_pins()).unwrap();
                io.check_table();
                check_accounting(&m, 24, 48);
            }
            assert!(m.pending_b.is_empty() && m.pending_c.is_empty());
            assert!(matches!(m.key_state(15), KeyState::Vram(_)), "{op:?}#{nth}: recovers and promotes");
        }
    }

    #[laiath_test_macros::laiath_test(
        wl="ALL", suite="Pre-Checkin,CI", tier="T1", status="active", needs_gpu="no",
        model="model-agnostic", feature="M2-cache-l2,dgpu-moe-3tier", exe="none", api="none",
        judgment="deterministic-assert",
    )]
    #[test]
    fn table_verify_mismatch_never_maps_bad_slot() {
        let (mut m, mut io) = small();
        io.verify_bad.insert(15);
        hot(&mut io, 15, 50);
        for _ in 0..6 {
            m.step(&mut io, &no_pins()).unwrap();
            io.check_table();
            check_accounting(&m, 24, 48);
        }
        assert_eq!(m.counters().verify_mismatch, 1);
        assert!(matches!(m.key_state(15), KeyState::Host(_)));
    }

    #[laiath_test_macros::laiath_test(
        wl="ALL", suite="Pre-Checkin,CI", tier="T1", status="active", needs_gpu="no",
        model="model-agnostic", feature="M2-cache-l2,dgpu-moe-3tier", exe="none", api="none",
        judgment="deterministic-assert",
    )]
    #[test]
    fn table_io_not_reentrant() {
        let (mut m, mut io) = small();
        let in_call = io.in_call.clone();
        // pins is the pool-lock domain: it must never run inside an IO call.
        let pins = |_l: Loc| {
            assert!(!in_call.get(), "pins called inside TableIo call");
            false
        };
        let mut rng = Xorshift(77);
        for _ in 0..200 {
            for _ in 0..6 {
                let k = rng.below(64);
                io.hits[k] += 3;
            }
            m.step(&mut io, &pins).unwrap();
        }
        assert!(m.counters().promotions > 0);
        assert!(!io.log.borrow().is_empty());
        io.assert_clean();
    }

    #[laiath_test_macros::laiath_test(
        wl="ALL", suite="Pre-Checkin,CI", tier="T1", status="active", needs_gpu="no",
        model="model-agnostic", feature="M2-cache-l2,dgpu-moe-3tier", exe="none", api="none",
        judgment="deterministic-assert",
    )]
    #[test]
    fn table_churn_with_pins_errors_and_verify() {
        // random hits + random prefill pins + random IO errors + verify mismatches:
        // accounting, table validity and pinned-slot stability hold at every step.
        let (mut m, mut io) = small();
        io.fail_prob = 0.05;
        let mut rng = Xorshift(0xDEADBEEF);
        // (key, loc): a prefill ring that pinned key's source at snapshot time.
        let mut held: Vec<(usize, Loc)> = Vec::new();
        for step in 0..600 {
            for _ in 0..10 {
                let k = rng.below(64);
                io.hits[k] = io.hits[k].wrapping_add(1 + rng.below(4) as u32);
            }
            if rng.below(3) == 0 {
                let k = rng.below(64);
                held.push((k, m.source_of(k)));
            }
            if rng.below(4) == 0 && !held.is_empty() {
                let (_, l) = held.swap_remove(rng.below(held.len()));
                if !held.iter().any(|(_, x)| *x == l) {
                    m.on_unpin(l);
                }
            }
            if step % 50 == 0 {
                io.verify_bad.clear();
                io.verify_bad.insert(rng.below(64));
            }
            let pin_set: HashSet<Loc> = held.iter().map(|(_, l)| *l).collect();
            io.synced = false;
            m.step(&mut io, &|l| pin_set.contains(&l)).unwrap();
            io.check_table();
            check_accounting(&m, 24, 48);
            for (k, l) in &held {
                let c = match *l {
                    Loc::Vram(d) => io.vram[d],
                    Loc::Host(h) => io.host[h],
                };
                assert_eq!(c, *k as i64, "pinned {l:?} for key {k} overwritten at step {step}");
            }
        }
        // drain
        io.fail_prob = 0.0;
        for (_, l) in held.drain(..) {
            m.on_unpin(l);
        }
        for _ in 0..10 {
            m.step(&mut io, &no_pins()).unwrap();
        }
        assert!(m.pending_b.is_empty() && m.pending_c.is_empty() && m.deferred_free.is_empty());
        check_accounting(&m, 24, 48);
        let c = m.counters();
        assert!(c.promotions > 0 && c.maint_errors > 0 && c.deferred_pinned > 0, "{c:?}");
        io.assert_clean();
    }

    // -- production shape --------------------------------------------------

    const L: usize = 40;
    const E: usize = 256;
    const N1: usize = 6144;
    const NH: usize = 4128;

    #[laiath_test_macros::laiath_test(
        wl="ALL", suite="Pre-Checkin,CI", tier="T1", status="active", needs_gpu="no",
        model="model-agnostic", feature="M2-cache-l2,dgpu-moe-3tier", exe="none", api="none",
        judgment="deterministic-assert",
    )]
    #[test]
    fn table_state_shape_production() {
        let m = TableMaint::new(L, E, N1, NH, cfg(32, 4));
        let place = m.initial_placement();
        assert_eq!(place.len(), L * E);
        let (mut vs, mut hs) = (HashSet::new(), HashSet::new());
        for (k, l) in place.iter().enumerate() {
            let layer = k / E;
            match *l {
                Loc::Vram(d) => {
                    assert!(d < N1 && vs.insert(d));
                    // id-order split: ids 0..n_l are VRAM
                    let n_l = N1 / L + usize::from(layer < N1 % L);
                    assert!(k % E < n_l);
                }
                Loc::Host(h) => {
                    assert!(h < NH && hs.insert(h));
                }
            }
        }
        assert_eq!((vs.len(), hs.len()), (6144, 4096));
        assert_eq!(m.free_host.len(), 32);
        // 48 lookups/step (mc 2 x (K+1) 3 x 8 experts): none resolves to null/out-of-range
        let mut rng = Xorshift(5);
        for _ in 0..1000 {
            for _ in 0..48 {
                let k = rng.below(L * E);
                assert!(matches!(m.source_of(k), Loc::Vram(d) if d < N1) || matches!(m.source_of(k), Loc::Host(h) if h < NH));
            }
        }
        check_accounting(&m, N1, NH);
    }

    #[laiath_test_macros::laiath_test(
        wl="ALL", suite="Pre-Checkin,CI", tier="T1", status="active", needs_gpu="no",
        model="model-agnostic", feature="M2-cache-l2,dgpu-moe-3tier", exe="none", api="none",
        judgment="deterministic-assert",
    )]
    #[test]
    fn table_promote_converges() {
        // Zipf(s) routing over 256 experts per layer, a random hot-set permutation per
        // layer, 48 lookups/step/layer, P=32, maintenance every 4 steps. The hit rate of
        // the last 50 of 200 steps (VRAM-resolved lookups) must reach >= 0.90.
        const S: f64 = 1.5;
        let mut m = TableMaint::new(L, E, N1, NH, cfg(32, 4));
        let mut io = MockIo::new(&m, N1, NH);
        let mut rng = Xorshift(0xC0FFEE);
        let mut cdf = Vec::with_capacity(E);
        let mut acc = 0.0;
        for r in 0..E {
            acc += 1.0 / ((r + 1) as f64).powf(S);
            cdf.push(acc);
        }
        let tot = acc;
        let perms: Vec<Vec<usize>> = (0..L)
            .map(|_| {
                let mut p: Vec<usize> = (0..E).collect();
                for i in (1..E).rev() {
                    p.swap(i, rng.below(i + 1));
                }
                p
            })
            .collect();
        let (mut hit, mut tot_l) = (0usize, 0usize);
        let mut first_rate = 0.0;
        for step in 0..200 {
            let (mut sh, mut st) = (0usize, 0usize);
            for (l, perm) in perms.iter().enumerate().take(L) {
                for _ in 0..48 {
                    let u = rng.unit() * tot;
                    let r = cdf.partition_point(|&c| c < u).min(E - 1);
                    let key = l * E + perm[r];
                    io.hits[key] = io.hits[key].wrapping_add(1);
                    st += 1;
                    if matches!(io.table[key], Loc::Vram(_)) {
                        sh += 1;
                    }
                }
            }
            if step == 0 {
                first_rate = sh as f64 / st as f64;
            }
            if step >= 150 {
                hit += sh;
                tot_l += st;
            }
            io.synced = false;
            m.step(&mut io, &no_pins()).unwrap();
        }
        let rate = hit as f64 / tot_l as f64;
        io.check_table();
        check_accounting(&m, N1, NH);
        eprintln!("promote_converges first={first_rate:.3} final={rate:.3} {:?}", m.counters());
        assert!(rate >= 0.90, "final hit rate {rate:.3} (first {first_rate:.3})");
        assert!(rate > first_rate);
        assert_eq!(m.counters().maint_errors, 0);
    }

    /// Per-layer Zipf(1.5) routing over a random hot-set permutation: `n` lookups per layer into `out`.
    fn zipf_heat(rng: &mut Xorshift, perms: &[Vec<usize>], n: usize, out: &mut [u32]) {
        let mut cdf = Vec::with_capacity(E);
        let mut acc = 0.0;
        for r in 0..E {
            acc += 1.0 / ((r + 1) as f64).powf(1.5);
            cdf.push(acc);
        }
        for (l, p) in perms.iter().enumerate() {
            for _ in 0..n {
                let u = rng.unit() * acc;
                let r = cdf.partition_point(|&c| c < u).min(E - 1);
                let k = l * E + p[r];
                out[k] = out[k].wrapping_add(1);
            }
        }
    }

    fn vram_frac(io: &MockIo, hits: &[u32]) -> f64 {
        let (mut v, mut t) = (0u64, 0u64);
        for (k, &h) in hits.iter().enumerate() {
            t += h as u64;
            if matches!(io.table[k], Loc::Vram(_)) {
                v += h as u64;
            }
        }
        v as f64 / t.max(1) as f64
    }

    #[laiath_test_macros::laiath_test(
        wl="ALL", suite="Pre-Checkin,CI", tier="T1", status="active", needs_gpu="no",
        model="model-agnostic", feature="M2-cache-l2,dgpu-moe-3tier", exe="none", api="none",
        judgment="deterministic-assert",
    )]
    #[test]
    fn table_seed_heat_orders_by_prefill_heat() {
        // Production shape. A 1K-token prefill (8 selections/token/layer) of the same routing distribution
        // that decode then draws from seeds the table: after the seeding points, every host key scores
        // <= every VRAM key, the decode VRAM hit fraction of the first step is >= 0.9 (id-order: ~0.6),
        // each seeding point is one sync first + no double transitions, re-seeding the same ordering
        // queues nothing, and a decode-only backlog is not seeded (phase A promotes it).
        let mut rng = Xorshift(0x5EED);
        let perms: Vec<Vec<usize>> = (0..L)
            .map(|_| {
                let mut p: Vec<usize> = (0..E).collect();
                for i in (1..E).rev() {
                    p.swap(i, rng.below(i + 1));
                }
                p
            })
            .collect();
        let mut pre = vec![0u32; L * E];
        zipf_heat(&mut rng, &perms, 8000, &mut pre);
        let heat: Vec<u64> = pre.iter().map(|&h| h as u64).collect();
        let mut dec = vec![0u32; L * E];
        zipf_heat(&mut rng, &perms, 48, &mut dec);

        let mut m = TableMaint::new(L, E, N1, NH, cfg(32, 4));
        let mut io = MockIo::new(&m, N1, NH);
        let cold = vram_frac(&io, &dec);
        let queued = m.seed_heat(&heat, 512, 4096);
        assert!(queued > 500, "queued {queued}");
        let mut points = 0usize;
        loop {
            let (log0, x0) = (io.log.borrow().len(), io.xfers.len());
            let busy: HashSet<usize> = (0..m.n_keys())
                .filter(|&k| matches!(m.key_state(k), KeyState::Demoting { .. } | KeyState::Promoting { .. }))
                .collect();
            io.synced = false;
            let more = m.seed_point(&mut io, &no_pins()).unwrap();
            let log: Vec<Op> = io.log.borrow()[log0..].to_vec();
            if !log.is_empty() {
                assert_eq!(log[0], Op::Sync, "seed point must sync first: {log:?}");
                assert_eq!(log.iter().filter(|&&o| o == Op::Sync).count(), 1);
                assert!(!log.contains(&Op::Hits), "seeding does not scan hits");
            }
            let mut seen = HashSet::new();
            for &(_, k) in &io.xfers[x0..] {
                assert!(!busy.contains(&k) && seen.insert(k), "key {k}: double transition");
            }
            io.check_table();
            check_accounting(&m, N1, NH);
            points += 1;
            assert!(points <= 4 * queued + 8, "seeding does not terminate");
            if !more {
                break;
            }
        }
        let c = m.counters();
        assert_eq!((c.promotions as usize, c.demotions as usize, c.steps, c.maint_errors), (queued, queued, 0, 0), "{c:?}");
        let host_max = (0..m.n_keys()).filter(|&k| matches!(m.key_state(k), KeyState::Host(_))).map(|k| m.score(k)).fold(0.0, f64::max);
        let vram_min = (0..m.n_keys()).filter(|&k| matches!(m.key_state(k), KeyState::Vram(_))).map(|k| m.score(k)).fold(f64::MAX, f64::min);
        assert!(host_max <= vram_min, "host max score {host_max} > VRAM min {vram_min}");
        let seeded = vram_frac(&io, &dec);
        eprintln!("seed queued={queued} points={points} decode vram frac cold={cold:.3} seeded={seeded:.3}");
        assert!(seeded >= 0.90 && seeded > cold + 0.2, "cold {cold:.3} seeded {seeded:.3}");
        // same ordering again: nothing to move; cap and LRU mode respected
        assert_eq!(m.seed_heat(&heat, 512, 4096), 0);
        // decode-only backlog (host keys with decode hits, no prefill heat) is left to phase A
        let backlog: Vec<usize> = (0..m.n_keys()).filter(|&k| matches!(m.key_state(k), KeyState::Host(_))).step_by(19).take(200).collect();
        for &k in &backlog {
            io.hits[k] += 30;
        }
        for _ in 0..4 {
            io.synced = false;
            m.step(&mut io, &no_pins()).unwrap();
        }
        assert_eq!(m.seed_heat(&vec![0; L * E], 512, 4096), 0, "no heat, no seeding");
        for _ in 0..200 {
            for &k in &backlog {
                io.hits[k] += 3; // decode keeps using them
            }
            io.synced = false;
            m.step(&mut io, &no_pins()).unwrap();
        }
        assert!(backlog.iter().all(|&k| matches!(m.key_state(k), KeyState::Vram(_))), "phase A promotes the backlog");
        io.check_table();
        check_accounting(&m, N1, NH);
        let mut m2 = TableMaint::new(L, E, N1, NH, cfg(32, 4));
        assert_eq!(m2.seed_heat(&heat, 512, 100), 100);
        let mut m3 = TableMaint::new(L, E, N1, NH, TableMaintCfg { promote_max: 32, maint_every: 4, lfru: false });
        assert_eq!(m3.seed_heat(&heat, 512, 4096), 0);
        let mut io3 = MockIo::new(&m3, N1, NH);
        assert!(!m3.seed_point(&mut io3, &no_pins()).unwrap());
        io3.assert_clean();
        // pins: a pinned VRAM slot is never a seeding victim
        let mut m4 = TableMaint::new(L, E, N1, NH, cfg(32, 4));
        let mut io4 = MockIo::new(&m4, N1, NH);
        let pinned = |l: Loc| matches!(l, Loc::Vram(d) if d % 5 == 0);
        let before: Vec<KeyState> = (0..m4.n_keys()).map(|k| m4.key_state(k)).collect();
        m4.seed_heat(&heat, 512, 4096);
        while m4.seed_point(&mut io4, &pinned).unwrap() {}
        for (k, b) in before.iter().enumerate() {
            if let KeyState::Vram(d) = *b {
                if d % 5 == 0 {
                    assert_eq!(m4.key_state(k), *b, "pinned VRAM key {k} moved");
                }
            }
        }
        io4.check_table();
        check_accounting(&m4, N1, NH);
    }

    #[laiath_test_macros::laiath_test(
        wl="ALL", suite="Pre-Checkin,CI", tier="T1", status="active", needs_gpu="no",
        model="model-agnostic", feature="M2-cache-l2,dgpu-moe-3tier", exe="none", api="none",
        judgment="deterministic-assert",
    )]
    #[test]
    fn table_io_order() {
        // 40x256 production shape with pins. Per step: any IO is preceded by exactly one
        // device_sync (before every apply and before a vacated/freed slot is reused); no key
        // that is Promoting/Demoting at step start gets a new tier copy; no key is copied twice.
        let mut m = TableMaint::new(L, E, N1, NH, cfg(32, 2));
        let mut io = MockIo::new(&m, N1, NH);
        let mut rng = Xorshift(0xBEEF);
        let pins = |l: Loc| match l {
            Loc::Vram(d) => d % 7 == 0,
            Loc::Host(h) => h % 11 == 0,
        };
        let (mut maint_steps, mut busy_steps) = (0usize, 0usize);
        for _ in 0..120 {
            for _ in 0..L * 48 {
                // hot set: first 16 ids of each layer plus noise over all keys
                let l = rng.below(L);
                let e = if rng.unit() < 0.8 { rng.below(16) + 100 } else { rng.below(E) };
                let k = l * E + e;
                io.hits[k] = io.hits[k].wrapping_add(1);
            }
            let busy: HashSet<usize> = (0..m.n_keys())
                .filter(|&k| matches!(m.key_state(k), KeyState::Demoting { .. } | KeyState::Promoting { .. }))
                .collect();
            let (log0, x0, sy0) = (io.log.borrow().len(), io.xfers.len(), m.counters().syncs);
            io.synced = false;
            m.step(&mut io, &pins).unwrap();
            let log: Vec<Op> = io.log.borrow()[log0..].to_vec();
            if log.is_empty() {
                assert_eq!(m.counters().syncs, sy0);
                continue;
            }
            maint_steps += 1;
            assert_eq!(log[0], Op::Sync, "first IO of a maintenance step must be the sync: {log:?}");
            assert_eq!(log.iter().filter(|&&o| o == Op::Sync).count(), 1, "one sync per step: {log:?}");
            assert_eq!(m.counters().syncs, sy0 + 1);
            let mut seen = HashSet::new();
            for &(_, k) in &io.xfers[x0..] {
                assert!(!busy.contains(&k), "key {k} already in transition got a new copy");
                assert!(seen.insert(k), "key {k} copied twice in one step");
            }
            if !busy.is_empty() {
                busy_steps += 1;
            }
            io.check_table();
        }
        assert!(maint_steps > 0 && busy_steps > 0, "{maint_steps} {busy_steps}");
        assert!(io.xfers.iter().any(|x| x.0) && io.xfers.iter().any(|x| !x.0));
        check_accounting(&m, N1, NH);
    }

    #[laiath_test_macros::laiath_test(
        wl="ALL", suite="Pre-Checkin,CI", tier="T1", status="active", needs_gpu="no",
        model="model-agnostic", feature="M2-cache-l2,dgpu-moe-3tier", exe="none", api="none",
        judgment="deterministic-assert",
    )]
    #[test]
    fn resolve_ptrs_capacity() {
        const N_USED: usize = 8;
        assert_eq!(resolve_ptrs_bytes(0), 0);
        assert_eq!(resolve_ptrs_bytes(48), 13 * 48 * 8);
        let mut cap = 0usize;
        let mut prev_cap = 0usize;
        // n_total = seq_len x n_used, seq_len = mc x (K+1) x tokens-per-seq (multi-token)
        for tokens in [1usize, 2, 5, 64, 512] {
            for mc in 1..=4usize {
                for k in 1..=3usize {
                    let n_total = mc * (k + 1) * tokens * N_USED;
                    let want = resolve_ptrs_bytes(n_total);
                    assert_eq!(want, 13 * n_total * 8);
                    let regrow = needs_regrow(cap, n_total);
                    assert_eq!(regrow, cap < want);
                    if regrow {
                        cap = want;
                    }
                    assert!(cap >= want, "cap {cap} < {want} (mc {mc} K {k} tok {tokens})");
                    assert!(cap >= prev_cap, "grow-only");
                    prev_cap = cap;
                    assert!(!needs_regrow(cap, n_total));
                }
            }
        }
        // after the largest call, every smaller call fits without regrow
        for n_total in [1usize, 8, 24, 48, 4 * 4 * 512 * N_USED] {
            assert!(!needs_regrow(cap, n_total));
        }
        assert!(needs_regrow(cap, 4 * 4 * 512 * N_USED + 1));
    }

    /// I1: every scan has exactly one stop reason.
    fn s82_i1(m: &TableMaint) {
        let c = m.counters();
        assert_eq!(
            c.scans,
            c.scan_idle + c.stop_free_host + c.stop_pm + c.stop_score + c.stop_no_victim + c.scan_full,
            "I1 {c:?}"
        );
    }

    /// I2 + I3 + slot accounting.
    fn s82_balance(m: &TableMaint, n_vram: usize, n_host: usize) {
        let c = m.counters();
        assert_eq!(c.promo_started, c.promotions + c.promo_aborted + m.inflight(), "I2 {c:?}");
        assert_eq!(c.demotions, c.demo_scan + c.demo_seed, "I3 {c:?}");
        check_accounting(m, n_vram, n_host);
    }

    #[laiath_test_macros::laiath_test(
        wl="ALL", suite="Pre-Checkin,CI", tier="T1", status="active", needs_gpu="no",
        model="model-agnostic", feature="M2-cache-l2,dgpu-moe-3tier", exe="none", api="none",
        judgment="deterministic-assert",
    )]
    #[test]
    fn scan_stop_reasons_partition_scans() {
        // 1 layer x 4 experts: keys 0,1 in VRAM, keys 2,3 on host.
        let all_vram_pinned = |l: Loc| matches!(l, Loc::Vram(_));
        let free = |_: Loc| false;
        // (name, promote_max, n_host, hot-frozen VRAM keys, pins all VRAM, hits, expected counter picker)
        type Pick = fn(&TableCounters) -> [u64; 6];
        let pick: Pick = |c| [c.scan_idle, c.stop_free_host, c.stop_pm, c.stop_score, c.stop_no_victim, c.scan_full];
        let cases: Vec<(&str, usize, usize, bool, bool, Vec<u32>, [u64; 6])> = vec![
            ("idle", 4, 4, false, false, vec![0, 0, 0, 0], [1, 0, 0, 0, 0, 0]),
            ("free_host", 4, 2, false, false, vec![0, 0, 5, 0], [0, 1, 0, 0, 0, 0]),
            ("pm", 1, 4, false, false, vec![0, 0, 5, 4], [0, 0, 1, 0, 0, 0]),
            ("score", 4, 4, true, false, vec![0, 0, 1, 0], [0, 0, 0, 1, 0, 0]),
            ("no_victim", 4, 4, false, true, vec![0, 0, 5, 0], [0, 0, 0, 0, 1, 0]),
            ("full", 4, 4, false, false, vec![0, 0, 5, 0], [0, 0, 0, 0, 0, 1]),
        ];
        for (name, pm, n_host, hot_vram, pin, hits, want) in cases {
            let mut m = TableMaint::new(1, 4, 2, n_host, cfg(pm, 1));
            let mut io = MockIo::new(&m, 2, n_host);
            if hot_vram {
                m.freq[0] = 100;
                m.freq[1] = 100;
            }
            io.hits = hits;
            if pin {
                m.phase_a(&mut io, &all_vram_pinned);
            } else {
                m.phase_a(&mut io, &free);
            }
            assert_eq!(m.counters().scans, 1, "{name}");
            assert_eq!(pick(&m.counters()), want, "{name}");
            s82_i1(&m);
        }
    }

    #[laiath_test_macros::laiath_test(
        wl="ALL", suite="Pre-Checkin,CI", tier="T1", status="active", needs_gpu="no",
        model="model-agnostic", feature="M2-cache-l2,dgpu-moe-3tier", exe="none", api="none",
        judgment="deterministic-assert",
    )]
    #[test]
    fn promo_balance_and_demotion_split() {
        let pins = no_pins();
        let mut m = TableMaint::new(1, 4, 2, 4, cfg(4, 1));
        let mut io = MockIo::new(&m, 2, 4);
        // seed pairs (0,2),(1,3); the first promotee H2D (B) fails, key 3 later fails verify (C)
        m.freq[2] = 5;
        m.freq[3] = 4;
        m.seed = vec![2, 3];
        io.fail.insert((Op::H2d, 1));
        io.verify_bad.insert(3);
        assert!(m.seed_point(&mut io, &pins).unwrap());
        let c = m.counters();
        assert_eq!((c.promo_started, c.seed_started, c.promo_free_slot, m.inflight()), (2, 2, 0, 2));
        s82_balance(&m, 2, 4);
        m.seed_point(&mut io, &pins).unwrap(); // B: demotions land, key 2 h2d error, key 3 goes to C
        let c = m.counters();
        assert_eq!((c.demotions, c.demo_seed, c.demo_scan, c.promo_aborted, c.b_orphan), (2, 2, 0, 1, 0));
        s82_balance(&m, 2, 4);
        m.seed_point(&mut io, &pins).unwrap(); // C: key 3 verify mismatch
        let c = m.counters();
        assert_eq!((c.verify_mismatch, c.promo_aborted, c.promotions), (1, 2, 0));
        assert_eq!(m.inflight(), 0);
        s82_balance(&m, 2, 4);
        io.verify_bad.clear();
        // scan path: both promotees take the two unowned VRAM slots
        io.hits = vec![0, 0, 5, 5];
        m.step(&mut io, &pins).unwrap();
        let c = m.counters();
        assert_eq!((c.promo_free_slot, c.seed_started), (2, 2));
        s82_balance(&m, 2, 4);
        m.step(&mut io, &pins).unwrap(); // C maps them
        assert_eq!(m.counters().promotions, 2);
        s82_balance(&m, 2, 4);
        // keys 0,1 turn hot: scan pairs demote 2 and 3 (not seed victims)
        io.hits = vec![50, 50, 5, 5];
        m.step(&mut io, &pins).unwrap();
        s82_balance(&m, 2, 4);
        m.step(&mut io, &pins).unwrap(); // B
        let c = m.counters();
        assert_eq!((c.demotions, c.demo_seed, c.demo_scan), (4, 2, 2));
        s82_balance(&m, 2, 4);
        m.step(&mut io, &pins).unwrap(); // C
        let c = m.counters();
        assert_eq!((c.promo_started, c.promotions, c.promo_aborted, m.inflight()), (6, 4, 2, 0));
        s82_balance(&m, 2, 4);
        s82_i1(&m);
        io.check_table();
    }
}

#[cfg(test)]
mod cov_tests {
    use super::*;

    /// Implements only the required methods: `verify` stays the trait default.
    struct NoVerifyIo;
    impl TableIo for NoVerifyIo {
        fn d2h_tier(&mut self, _slot: usize, _host: usize) -> Result<()> { Ok(()) }
        fn h2d_tier(&mut self, _host: usize, _slot: usize) -> Result<()> { Ok(()) }
        fn wait_tier(&mut self) -> Result<()> { Ok(()) }
        fn device_sync(&mut self) {}
        fn apply(&mut self, _updates: &[(usize, Loc)]) -> Result<()> { Ok(()) }
        fn read_hits(&mut self, _out: &mut [u32]) -> Result<()> { Ok(()) }
    }

    #[laiath_test_macros::laiath_test(
        wl="ALL", suite="Pre-Checkin,CI", tier="T1", status="active", needs_gpu="no",
        model="model-agnostic", feature="M2-cache-l2,dgpu-moe-3tier", exe="none", api="none",
        judgment="deterministic-assert",
    )]
    #[test]
    fn wp20a2_default_verify_and_n_experts() {
        // trait default: "not verifying" = byte-identical (value fixed by the default body)
        let mut io = NoVerifyIo;
        assert!(io.verify(3, 1).unwrap());
        // n_experts echoes the constructor argument; n_keys = layers x experts
        let m = TableMaint::new(3, 5, 8, 8, TableMaintCfg { promote_max: 4, maint_every: 1, lfru: true });
        assert_eq!(m.n_experts(), 5);
        assert_eq!(m.n_keys(), 15);
    }
}

#[cfg(test)]
mod cov_tests_w3 {
    // WP28g3 wave-3 coverage tests (plan 20.5, W3-MOD: the existing test modules are left untouched).
    use super::tests::{cfg, check_accounting, no_pins, MockIo};
    use super::*;

    /// Scriptable `TableIo`: each op can be made to fail; every successful call is recorded.
    #[derive(Default)]
    struct ScriptIo {
        fail_d2h: bool,
        fail_h2d: bool,
        fail_wait: bool,
        fail_apply: bool,
        hits: Vec<u32>,
        applied: Vec<Vec<(usize, Loc)>>,
        d2h: Vec<(usize, usize)>,
        h2d: Vec<(usize, usize)>,
    }

    impl TableIo for ScriptIo {
        fn d2h_tier(&mut self, slot: usize, host: usize) -> Result<()> {
            if self.fail_d2h {
                bail!("d2h");
            }
            self.d2h.push((slot, host));
            Ok(())
        }
        fn h2d_tier(&mut self, host: usize, slot: usize) -> Result<()> {
            if self.fail_h2d {
                bail!("h2d");
            }
            self.h2d.push((host, slot));
            Ok(())
        }
        fn wait_tier(&mut self) -> Result<()> {
            if self.fail_wait {
                bail!("wait");
            }
            Ok(())
        }
        fn device_sync(&mut self) {}
        fn apply(&mut self, updates: &[(usize, Loc)]) -> Result<()> {
            if self.fail_apply {
                bail!("apply");
            }
            self.applied.push(updates.to_vec());
            Ok(())
        }
        fn read_hits(&mut self, out: &mut [u32]) -> Result<()> {
            out.copy_from_slice(&self.hits);
            Ok(())
        }
    }

    fn w3_cfg(lfru: bool) -> TableMaintCfg {
        TableMaintCfg { promote_max: 4, maint_every: 1, lfru }
    }

    /// 1 layer x 4 experts: keys 0,1 in VRAM slots 0,1; keys 2,3 in host slots 0,1; free host slots [3, 2].
    fn w3_mk() -> TableMaint {
        TableMaint::new(1, 4, 2, 4, w3_cfg(true))
    }

    fn w3_no_pins(_: Loc) -> bool {
        false
    }

    #[laiath_test_macros::laiath_test(
        wl="ALL", suite="Pre-Checkin,CI", tier="T1", status="active", needs_gpu="no",
        model="model-agnostic", feature="M2-cache-l2,smoe-substitution", exe="none", api="none",
        judgment="deterministic-assert",
    )]
    #[test]
    fn wp28g3_substitute_ref_skip_arms() {
        const LO: u64 = 0x1000;
        const HI: u64 = 0x2000;
        const V: u64 = 0x1100;
        const H: u64 = 0x9000;
        // out-of-range expert ids (negative / >= n_experts) are never host demand
        let r = table_substitute_ref(&[1.0, 0.5, 0.2, 0.1], &[-1, 7], 4, 2, &[V; 4], LO, HI, 0.35, 0);
        assert_eq!((r.subst.clone(), r.subs, r.host_demand), (vec![None, None], 0, 0));
        // an unmapped table entry (0) is skipped
        let r = table_substitute_ref(&[1.0, 0.5, 0.2, 0.1], &[0, 1], 4, 2, &[0, V, V, V], LO, HI, 0.35, 0);
        assert_eq!((r.subs, r.host_demand), (0, 0));
        // n_experts == n_used: no candidate rank left
        let r = table_substitute_ref(&[1.0, 0.5], &[0, 1], 2, 2, &[H, V], LO, HI, 0.35, 0);
        assert_eq!((r.subst.clone(), r.subs, r.host_demand), (vec![None, None], 0, 1));
        // non-finite best candidate (+inf ranks first) -> no substitution
        let r = table_substitute_ref(&[3.0, 2.9, f32::INFINITY, 1.0], &[0, 1], 4, 2, &[H, V, V, V], LO, HI, 0.35, 0);
        assert_eq!((r.subst[0], r.subs, r.host_demand), (None, 0, 1));
        // best candidate host-resident, the next one NaN (ranks last, non-finite): nothing qualifies
        let r = table_substitute_ref(&[3.0, 2.9, 2.8, f32::NAN], &[0, 1], 4, 2, &[H, V, H, V], LO, HI, 0.35, 0);
        assert_eq!((r.subst[0], r.subs, r.host_demand), (None, 0, 1));
    }

    #[laiath_test_macros::laiath_test(
        wl="ALL", suite="Pre-Checkin,CI", tier="T1", status="active", needs_gpu="no",
        model="model-agnostic", feature="M2-cache-l2,dgpu-moe-3tier", exe="none", api="none",
        judgment="deterministic-assert",
    )]
    #[test]
    fn wp28g3_phase_b_pin_defer_then_apply_rollback() {
        let mut m = w3_mk();
        let mut io = ScriptIo { hits: vec![0, 0, 5, 0], ..Default::default() };
        m.step(&mut io, &w3_no_pins).unwrap();
        assert_eq!(m.key_state(0), KeyState::Demoting { slot: 0, host_out: 2 });
        assert_eq!(m.key_state(2), KeyState::Host(0));
        assert_eq!(io.d2h, vec![(0, 2)]);
        // the victim slot is pinned by a prefill ring: phase B defers, nothing is applied
        m.step(&mut io, &|l| l == Loc::Vram(0)).unwrap();
        assert_eq!(m.counters().deferred_pinned, 1);
        assert_eq!(m.key_state(0), KeyState::Demoting { slot: 0, host_out: 2 });
        assert!(io.applied.is_empty());
        // unpinned but the table apply fails: rolled back, victim keeps its slot, host slot returned
        io.fail_apply = true;
        m.step(&mut io, &w3_no_pins).unwrap();
        assert_eq!(m.counters().maint_errors, 1);
        assert_eq!(m.counters().demotions, 0);
        assert_eq!(m.key_state(0), KeyState::Vram(0));
        assert_eq!(m.key_state(2), KeyState::Host(0));
        assert!(m.free_host.contains(&2));
        assert!(!m.busy[0] && !m.busy[2]);
    }

    #[laiath_test_macros::laiath_test(
        wl="ALL", suite="Pre-Checkin,CI", tier="T1", status="active", needs_gpu="no",
        model="model-agnostic", feature="M2-cache-l2,dgpu-moe-3tier", exe="none", api="none",
        judgment="deterministic-assert",
    )]
    #[test]
    fn wp28g3_phase_b_wait_failure_rolls_back() {
        let mut m = w3_mk();
        let mut io = ScriptIo { hits: vec![0, 0, 5, 0], ..Default::default() };
        m.step(&mut io, &w3_no_pins).unwrap();
        io.fail_wait = true;
        m.step(&mut io, &w3_no_pins).unwrap();
        // wait_tier failed first: apply was never attempted
        assert!(io.applied.is_empty());
        assert_eq!(m.counters().maint_errors, 1);
        assert_eq!(m.key_state(0), KeyState::Vram(0));
        assert_eq!(m.key_state(2), KeyState::Host(0));
        assert!(m.pending_b.is_empty());
    }

    #[laiath_test_macros::laiath_test(
        wl="ALL", suite="Pre-Checkin,CI", tier="T1", status="active", needs_gpu="no",
        model="model-agnostic", feature="M2-cache-l2,dgpu-moe-3tier", exe="none", api="none",
        judgment="deterministic-assert",
    )]
    #[test]
    fn wp28g3_phase_b_h2d_failure_then_free_vram_promotion() {
        let mut m = w3_mk();
        let mut io = ScriptIo { hits: vec![0, 0, 5, 0], ..Default::default() };
        m.step(&mut io, &w3_no_pins).unwrap();
        // the demotion lands but the promotee's H2D fails: v is served from host, the slot becomes free
        io.fail_h2d = true;
        m.step(&mut io, &w3_no_pins).unwrap();
        assert_eq!(io.applied, vec![vec![(0, Loc::Host(2))]]);
        assert_eq!((m.counters().demotions, m.counters().maint_errors), (1, 1));
        assert_eq!(m.key_state(0), KeyState::Host(2));
        assert_eq!(m.key_state(2), KeyState::Host(0));
        assert_eq!(m.free_vram, vec![0]);
        // free VRAM slot path: the H2D fails again -> slot returned to the free list
        io.hits = vec![0, 0, 5, 7];
        m.step(&mut io, &w3_no_pins).unwrap();
        assert_eq!(m.counters().maint_errors, 2);
        assert_eq!(m.key_state(3), KeyState::Host(1));
        assert_eq!(m.free_vram, vec![0]);
        // H2D works: key 3 is promoted into the unowned slot without any demotion
        io.fail_h2d = false;
        io.hits = vec![0, 0, 5, 9];
        m.step(&mut io, &w3_no_pins).unwrap();
        assert_eq!(m.key_state(3), KeyState::Promoting { host: 1, slot: 0 });
        assert_eq!(io.h2d, vec![(1, 0)]);
        assert_eq!(m.counters().demotions, 1);
        // phase C maps it to VRAM
        m.step(&mut io, &w3_no_pins).unwrap();
        assert_eq!(m.key_state(3), KeyState::Vram(0));
        assert_eq!(m.counters().promotions, 1);
        assert!(m.free_vram.is_empty());
    }

    #[laiath_test_macros::laiath_test(
        wl="ALL", suite="Pre-Checkin,CI", tier="T1", status="active", needs_gpu="no",
        model="model-agnostic", feature="M2-cache-l2,dgpu-moe-3tier", exe="none", api="none",
        judgment="deterministic-assert",
    )]
    #[test]
    fn wp28g3_start_promotions_arms() {
        let pins_all_vram = |l: Loc| matches!(l, Loc::Vram(_));
        let mut io = ScriptIo::default();
        // a candidate that is not host-resident is skipped
        let mut m = w3_mk();
        assert_eq!(m.start_promotions(&mut io, &w3_no_pins, &[0]), (1, true));
        // a busy candidate is skipped
        let mut m = w3_mk();
        m.busy[2] = true;
        assert_eq!(m.start_promotions(&mut io, &w3_no_pins, &[2]), (1, true));
        // every VRAM victim pinned: no victim left, stop at index 0
        let mut m = w3_mk();
        m.freq[2] = 5;
        assert_eq!(m.start_promotions(&mut io, &pins_all_vram, &[2]), (0, false));
        assert_eq!(m.key_state(2), KeyState::Host(0));
        // candidate not hotter than the coldest victim: stop
        let mut m = w3_mk();
        assert_eq!(m.start_promotions(&mut io, &w3_no_pins, &[2]), (0, false));
        // no free host slot for the demotion copy: stop with `more`
        let mut m = TableMaint::new(1, 4, 2, 2, w3_cfg(true));
        m.freq[2] = 5;
        assert_eq!(m.start_promotions(&mut io, &w3_no_pins, &[2]), (0, true));
        assert!(io.d2h.is_empty());
        // d2h error: counted, the host slot is returned, the pair is not started
        let mut m = w3_mk();
        m.freq[2] = 5;
        let mut bad = ScriptIo { fail_d2h: true, ..Default::default() };
        assert_eq!(m.start_promotions(&mut bad, &w3_no_pins, &[2]), (1, true));
        assert_eq!(m.counters().maint_errors, 1);
        assert_eq!(m.free_host.len(), 2);
        assert_eq!(m.key_state(0), KeyState::Vram(0));
        assert_eq!(m.key_state(2), KeyState::Host(0));
        // two hot candidates pair with the two coldest victims in order
        let mut m = w3_mk();
        m.freq[2] = 5;
        m.freq[3] = 4;
        assert_eq!(m.start_promotions(&mut io, &w3_no_pins, &[2, 3]), (2, true));
        assert_eq!(m.pending_b, vec![(0, 2), (1, 3)]);
        assert!(matches!(m.key_state(0), KeyState::Demoting { slot: 0, .. }));
        assert!(matches!(m.key_state(1), KeyState::Demoting { slot: 1, .. }));
    }

    #[laiath_test_macros::laiath_test(
        wl="ALL", suite="Pre-Checkin,CI", tier="T1", status="active", needs_gpu="no",
        model="model-agnostic", feature="M2-cache-l2,dgpu-moe-3tier", exe="none", api="none",
        judgment="deterministic-assert",
    )]
    #[test]
    fn wp28g3_seed_heat_guards_and_ranking() {
        // LRU mode, zero swaps and a wrong-length heat vector never seed
        let mut lru = TableMaint::new(1, 4, 2, 4, w3_cfg(false));
        assert_eq!(lru.seed_heat(&[0, 0, 10, 0], 5, 2), 0);
        let mut m = w3_mk();
        assert_eq!(m.seed_heat(&[0, 0, 10, 0], 5, 0), 0);
        assert_eq!(m.seed_heat(&[0, 0, 10], 5, 2), 0);
        assert!(!m.seed_pending());
        // 2 layers x 4 experts: keys 0,1 / 4,5 in VRAM, 2,3 / 6,7 on host
        let mk2 = || TableMaint::new(2, 4, 4, 8, w3_cfg(true));
        let mut m = mk2();
        // layer 0: key 0 rounds to 0 added hits, key 2 gets 10 * 5 / 11 = 4; layer 1 has no heat
        assert_eq!(m.seed_heat(&[1, 0, 10, 0, 0, 0, 0, 0], 5, 8), 1);
        assert_eq!(m.freq, vec![0, 0, 4, 0, 0, 0, 0, 0]);
        assert_eq!(m.seed, vec![2]);
        assert!(m.seed_pending());
        // all-zero heat: nothing heated, the queue is replaced by an empty one
        assert_eq!(m.seed_heat(&[0; 8], 5, 8), 0);
        assert!(!m.seed_pending());
        // every VRAM victim hotter than the candidate: take_while stops at once
        let mut m = mk2();
        for k in [0, 1, 4, 5] {
            m.freq[k] = 100;
        }
        assert_eq!(m.seed_heat(&[0, 0, 10, 0, 0, 0, 0, 0], 5, 8), 0);
        assert_eq!(m.freq[2], 5);
        // max_swaps caps the queue, hottest first
        let mut m = mk2();
        assert_eq!(m.seed_heat(&[0, 0, 10, 10, 0, 0, 0, 0], 10, 1), 1);
        assert_eq!(m.freq[2], 5);
        assert_eq!(m.freq[3], 5);
        assert_eq!(m.seed, vec![2]);
    }

    #[laiath_test_macros::laiath_test(
        wl="ALL", suite="Pre-Checkin,CI", tier="T1", status="active", needs_gpu="no",
        model="model-agnostic", feature="M2-cache-l2,dgpu-moe-3tier", exe="none", api="none",
        judgment="deterministic-assert",
    )]
    #[test]
    fn wp28g3_seed_point_protocol_and_no_victim_clear() {
        let mut m = w3_mk();
        let mut io = ScriptIo::default();
        assert_eq!(m.seed_heat(&[0, 0, 10, 0], 5, 2), 1);
        // point 1: A (queue -> demote copy), point 2: B (demote lands, H2D), point 3: C (promotion lands)
        assert!(m.seed_point(&mut io, &w3_no_pins).unwrap());
        assert!(m.seed.is_empty());
        assert!(m.seed_point(&mut io, &w3_no_pins).unwrap());
        assert!(!m.seed_point(&mut io, &w3_no_pins).unwrap());
        assert_eq!(m.key_state(2), KeyState::Vram(0));
        assert_eq!(m.key_state(0), KeyState::Host(2));
        assert_eq!((m.counters().promotions, m.counters().demotions, m.counters().syncs), (1, 1, 3));
        // nothing pending: no sync, no work
        assert!(!m.seed_point(&mut io, &w3_no_pins).unwrap());
        assert_eq!(m.counters().syncs, 3);
        // no unpinned victim: the queue is cleared and nothing moves
        let mut m = w3_mk();
        assert_eq!(m.seed_heat(&[0, 0, 10, 0], 5, 2), 1);
        let pins_all_vram = |l: Loc| matches!(l, Loc::Vram(_));
        assert!(!m.seed_point(&mut io, &pins_all_vram).unwrap());
        assert!(m.seed.is_empty());
        assert_eq!(m.key_state(2), KeyState::Host(0));
    }

    // -- table profile (WP-S1q20) -----------------------------------------

    #[laiath_test_macros::laiath_test(
        wl="ALL", suite="Pre-Checkin,CI", tier="T1", status="active", needs_gpu="no",
        model="model-agnostic", feature="M2-cache-l2,dgpu-moe-3tier", exe="none", api="none",
        judgment="deterministic-assert",
    )]
    #[test]
    fn table_profile_codec() {
        let counts = vec![1u64, 0, 7, u64::MAX, 3, 4, 5, 6];
        let b = encode_table_profile(2, 4, 99, &counts);
        assert_eq!(b.len(), 24 + 8 * 8);
        assert_eq!(parse_table_profile(&b, 2, 4).unwrap(), (counts.clone(), 99));
        let mut bad = b.clone();
        bad[0] = b'X';
        assert!(parse_table_profile(&bad, 2, 4).unwrap_err().to_string().contains("magic"));
        let mut v2 = b.clone();
        v2[4] = 2;
        assert!(parse_table_profile(&v2, 2, 4).unwrap_err().to_string().contains("version"));
        assert!(parse_table_profile(&b, 2, 5).unwrap_err().to_string().contains("shape"));
        assert!(parse_table_profile(&b[..b.len() - 8], 2, 4).unwrap_err().to_string().contains("size"));
        let z = encode_table_profile(2, 4, 0, &counts);
        assert!(parse_table_profile(&z, 2, 4).unwrap_err().to_string().contains("steps"));

        let dir = std::path::Path::new(concat!(env!("CARGO_MANIFEST_DIR"), "/../../../.laiath/tmp/run"))
            .join(format!("table_profile_codec_{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        let missing = dir.join("absent.lxpf");
        assert!(load_table_profile(&missing, 2, 4).unwrap_err().to_string().contains("read"));
        let big = dir.join("big.lxpf");
        std::fs::write(&big, encode_table_profile(47, 512, 5, &vec![1u64; 47 * 512])).unwrap();
        assert!(load_table_profile(&big, 48, 512).is_err(), "shape mismatch");
        let ok = dir.join("ok.lxpf");
        std::fs::write(&ok, &b).unwrap();
        assert_eq!(load_table_profile(&ok, 2, 4).unwrap(), (counts, 99));

        let (a, c) = (dir.join("a"), dir.join("c"));
        std::fs::write(&a, b"x").unwrap();
        std::fs::write(&c, b"y").unwrap();
        let (a, c) = (a.to_str().unwrap(), c.to_str().unwrap());
        assert_eq!(super::super::expert_ssd_store::profile_save_path_of(Some(a), Some(a)), (None, true));
        assert_eq!(super::super::expert_ssd_store::profile_save_path_of(Some(a), Some(c)), (Some(c), false));
        assert_eq!(super::super::expert_ssd_store::profile_save_path_of(None, Some(c)), (Some(c), false));
        let _ = std::fs::remove_dir_all(&dir);
        println!("RAN table_profile_codec");
    }

    #[laiath_test_macros::laiath_test(
        wl="ALL", suite="Pre-Checkin,CI", tier="T1", status="active", needs_gpu="no",
        model="model-agnostic", feature="M2-cache-l2,dgpu-moe-3tier", exe="none", api="none",
        judgment="deterministic-assert",
    )]
    #[test]
    fn table_profile_placement() {
        let mut counts = vec![0u64; 24];
        // layer 0 has no hot key; layers 1 and 2 carry ties (9/17, 12/20) and a tie at the VRAM edge (8/21).
        for (k, c) in [(9, 50), (12, 40), (15, 30), (10, 20), (8, 5), (17, 50), (20, 40), (23, 10), (19, 7), (21, 5)] {
            counts[k] = c;
        }
        let steps = 128u64;
        let m = TableMaint::try_new_profiled(3, 8, 9, 16, cfg(4, 1), Some((&counts, steps))).unwrap();
        assert!(m.profiled());
        let vram_keys = [8usize, 9, 10, 12, 15, 17, 19, 20, 23];
        let mut slot = 0;
        for k in 0..24 {
            if vram_keys.contains(&k) {
                assert_eq!(m.key_state(k), KeyState::Vram(slot), "key {k}");
                slot += 1;
            }
        }
        assert_eq!(slot, 9);
        assert!((0..8).all(|k| matches!(m.key_state(k), KeyState::Host(_))), "layer 0 has no VRAM key");
        let mut h = 0;
        for k in (0..24).filter(|k| !vram_keys.contains(k)) {
            assert_eq!(m.key_state(k), KeyState::Host(h), "key {k}");
            h += 1;
        }
        for k in 0..24 {
            assert_eq!(m.freq[k], counts[k] * 64 / steps);
            assert_eq!(m.lru_tick[k], 0);
        }
        assert_eq!(m.profile_changed(), 5);
        check_accounting(&m, 9, 16);

        let plain = TableMaint::try_new(3, 8, 9, 16, cfg(4, 1)).unwrap();
        let none = TableMaint::try_new_profiled(3, 8, 9, 16, cfg(4, 1), None).unwrap();
        assert!(!none.profiled() && !plain.profiled());
        assert_eq!(none.initial_placement(), plain.initial_placement());
        assert!(none.freq.iter().all(|&f| f == 0));
        println!("RAN table_profile_placement");
    }

    #[laiath_test_macros::laiath_test(
        wl="ALL", suite="Pre-Checkin,CI", tier="T1", status="active", needs_gpu="no",
        model="model-agnostic", feature="M2-cache-l2,dgpu-moe-3tier", exe="none", api="none",
        judgment="deterministic-assert",
    )]
    #[test]
    fn table_profile_decode_hits() {
        let mut m = TableMaint::new(2, 4, 4, 8, cfg(1, 1));
        let mut io = MockIo::new(&m, 4, 8);
        io.hits[3] += 5;
        m.step(&mut io, &no_pins()).unwrap();
        io.hits[3] += 2;
        io.hits[6] += 1;
        m.step(&mut io, &no_pins()).unwrap();
        let d = m.decode_hits();
        assert_eq!((d[3], d[6], d[0]), (7, 1, 0));
        // wrap: the first scan adds 0xFFFF_FFF0, the 0xFFFF_FFF0 -> 0x10 step adds 0x20.
        io.hits[5] = 0xFFFF_FFF0;
        m.step(&mut io, &no_pins()).unwrap();
        assert_eq!(m.decode_hits()[5], 0xFFFF_FFF0);
        io.hits[5] = 0x10;
        m.step(&mut io, &no_pins()).unwrap();
        assert_eq!(m.decode_hits()[5], 0xFFFF_FFF0 + 0x20);
        let steps = m.counters().steps;
        let b = encode_table_profile(2, 4, steps, &m.decode_hits());
        assert_eq!(parse_table_profile(&b, 2, 4).unwrap(), (m.decode_hits(), steps));

        // a profiled table: decode_hits holds the deltas only, never the prior.
        let counts = vec![0u64, 64, 0, 0, 0, 0, 128, 0];
        let mut p = TableMaint::try_new_profiled(2, 4, 4, 8, cfg(1, 1), Some((&counts, 64))).unwrap();
        let mut pio = MockIo::new(&p, 4, 8);
        pio.hits[1] += 3;
        pio.hits[2] += 4;
        p.step(&mut pio, &no_pins()).unwrap();
        let dh = p.decode_hits();
        assert_eq!(dh, vec![0, 3, 4, 0, 0, 0, 0, 0]);
        assert_ne!(dh, p.freq);
        println!("RAN table_profile_decode_hits");
    }

    /// Local PRNG (the sibling `tests::Xorshift` is private to its module).
    struct SelRng(u64);
    impl SelRng {
        fn next(&mut self) -> u64 {
            let mut x = self.0;
            x ^= x << 13;
            x ^= x >> 7;
            x ^= x << 17;
            self.0 = x;
            x
        }
        fn below(&mut self, n: usize) -> usize {
            (self.next() % n as u64) as usize
        }
        fn unit(&mut self) -> f64 {
            (self.next() >> 11) as f64 / (1u64 << 53) as f64
        }
    }

    /// WP-S1q44 reference: the pre-change selection (full sort of the victims by `(score asc, key)`,
    /// score recomputed in each comparison, first `m` consumed).
    fn old_select(keys: &[usize], score: &[f64], m: usize) -> Vec<usize> {
        let key_cmp = |a: &f64, b: &f64| a.partial_cmp(b).unwrap_or(std::cmp::Ordering::Equal);
        let mut victims: Vec<usize> = keys.to_vec();
        victims.sort_by(|&a, &b| key_cmp(&score[a], &score[b]).then(a.cmp(&b)));
        victims.truncate(m);
        victims
    }

    fn new_select(keys: &[usize], score: &[f64], m: usize) -> Vec<usize> {
        select_victims(keys.iter().map(|&k| (score[k], k)).collect(), m)
    }

    /// `kind`: 0 = distinct scores, 1 = all equal, 2 = few distinct values (many ties), 3 = LRU-style
    /// negative scores incl. -0.0, 4 = layer skew (one layer cold, the rest hot).
    fn gen_scores(r: &mut SelRng, n: usize, kind: usize) -> Vec<f64> {
        (0..n)
            .map(|k| match kind {
                0 => r.unit() * 100.0,
                1 => 3.0,
                2 => r.below(4) as f64 / 2.0,
                3 => -(r.below(6) as f64),
                _ => {
                    if k / 64 == 0 {
                        r.below(3) as f64 * 0.01
                    } else {
                        1.0 + r.below(5) as f64
                    }
                }
            })
            .collect()
    }

    #[laiath_test_macros::laiath_test(
        wl="ALL", suite="Pre-Checkin,CI", tier="T1", status="active", needs_gpu="no",
        model="model-agnostic", feature="M2-cache-l2,dgpu-moe-3tier", exe="none", api="none",
        judgment="deterministic-assert",
    )]
    #[test]
    fn table_select_matches_full_sort() {
        let mut r = SelRng(0x9E37_79B9_7F4A_7C15);
        let mut cases = 0usize;
        for seed in 0..400usize {
            let n = [1usize, 2, 5, 33, 64, 200, 1000][seed % 7];
            let kind = seed % 5;
            let score = gen_scores(&mut r, n, kind);
            // a random subset of keys are victims (non-victims model busy / pinned / host keys)
            let keys: Vec<usize> = (0..n).filter(|_| r.below(4) != 0).collect();
            // m: below, around and above the victim count, and around PROMOTE_MAX
            for m in [0usize, 1, 2, 31, 32, 33, keys.len().saturating_sub(1), keys.len(), keys.len() + 5, r.below(40)] {
                assert_eq!(new_select(&keys, &score, m), old_select(&keys, &score, m), "seed={seed} kind={kind} n={n} m={m}");
                cases += 1;
            }
        }
        // fewer victims than PROMOTE_MAX, explicitly
        let score = vec![1.0; 10];
        let keys: Vec<usize> = (0..10).collect();
        assert_eq!(new_select(&keys, &score, 32), old_select(&keys, &score, 32));
        assert_eq!(new_select(&keys, &score, 32), keys);
        println!("RAN table_select_matches_full_sort cases={cases}");
    }

    #[laiath_test_macros::laiath_test(
        wl="ALL", suite="Pre-Checkin,CI", tier="T1", status="active", needs_gpu="no",
        model="model-agnostic", feature="M2-cache-l2,dgpu-moe-3tier", exe="none", api="none",
        judgment="deterministic-assert",
    )]
    #[test]
    fn table_select_matches_through_the_table() {
        // The production score() path: an LFRU table with ties, victims taken by the real selection equal the
        // old full sort over the same candidate set.
        let mut r = SelRng(0xDEAD_BEEF_1234_5678);
        for seed in 0..60 {
            let (nl, ne) = (4usize, 16usize);
            let mut m = TableMaint::new(nl, ne, 24, 64, cfg(1, 8));
            for k in 0..nl * ne {
                m.freq[k] = r.below(5) as u64;
                m.lru_tick[k] = r.below(3) as u64;
            }
            m.steps = 10;
            let vk: Vec<usize> = (0..nl * ne).filter(|&k| matches!(m.state[k], KeyState::Vram(_))).collect();
            let score: Vec<f64> = (0..nl * ne).map(|k| m.score(k)).collect();
            for want in [1usize, 8, 24, 40] {
                let new = select_victims(vk.iter().map(|&k| (m.score(k), k)).collect(), want);
                assert_eq!(new, old_select(&vk, &score, want), "seed={seed} want={want}");
            }
        }
    }

    #[laiath_test_macros::laiath_test(
        wl="ALL", suite="Pre-Checkin,CI", tier="T1", status="active", needs_gpu="no",
        model="model-agnostic", feature="M2-cache-l2,dgpu-moe-3tier", exe="none", api="none",
        judgment="deterministic-assert",
    )]
    #[test]
    fn table_select_mutation_control() {
        // Positive control: the equivalence check above is not vacuous. With many ties a reference using a
        // wrong tie-break (key descending) must differ from the selection.
        let n = 200usize;
        let score = vec![2.0f64; n];
        let keys: Vec<usize> = (0..n).collect();
        let mut wrong = keys.clone();
        wrong.sort_by(|&a, &b| score[a].partial_cmp(&score[b]).unwrap().then(b.cmp(&a)));
        wrong.truncate(32);
        assert_ne!(new_select(&keys, &score, 32), wrong);
        // and a wrong direction (score descending) differs on distinct scores
        let score2: Vec<f64> = (0..n).map(|k| k as f64).collect();
        let mut wrong2 = keys.clone();
        wrong2.sort_by(|&a, &b| score2[b].partial_cmp(&score2[a]).unwrap().then(a.cmp(&b)));
        wrong2.truncate(32);
        assert_ne!(new_select(&keys, &score2, 32), wrong2);
        assert_eq!(new_select(&keys, &score2, 32), old_select(&keys, &score2, 32));
    }
}
