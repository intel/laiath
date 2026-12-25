// Copyright (C) 2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0

//! S1 quality WP3 (plan 6.3, C-BUDGET): `LAIATH_MEM_BUDGET_GIB` memory-budget emulation
//! for UMA boxes, the qwen4moe iGPU load-time fit check (D13) and the budget KV gate.
//!
//! All functions are pure (env / /proc reads are in the two thin `read_*` wrappers) so the
//! unit tests need no device. Knob unset = off: callers take today's code path.

use super::expert_tiers::OS_RESERVE_BYTES;

/// Env knob: total-memory budget in GiB (2^30 B).
pub const BUDGET_ENV: &str = "LAIATH_MEM_BUDGET_GIB";

const GIB: u64 = 1 << 30;

/// Parse the knob value. `None` / empty = off. Non-numeric or <= 0 = error naming the value.
pub fn budget_bytes_from(v: Option<&str>) -> Result<Option<u64>, String> {
    let Some(raw) = v else { return Ok(None) };
    let s = raw.trim();
    if s.is_empty() {
        return Ok(None);
    }
    match s.parse::<u64>() {
        Ok(g) if g > 0 => Ok(Some(g.saturating_mul(GIB))),
        _ => Err(format!(
            "{BUDGET_ENV}={raw:?} is not a positive integer number of GiB"
        )),
    }
}

/// Read the knob from the environment.
pub fn budget_bytes() -> Result<Option<u64>, String> {
    budget_bytes_from(std::env::var(BUDGET_ENV).ok().as_deref())
}

/// Parse `/proc/meminfo` text: `(MemTotal, MemAvailable)` in bytes.
pub fn parse_meminfo(text: &str) -> (Option<u64>, Option<u64>) {
    let mut total = None;
    let mut avail = None;
    for line in text.lines() {
        let kb = |rest: &str| -> Option<u64> {
            rest.split_whitespace().next()?.parse::<u64>().ok().map(|k| k * 1024)
        };
        if let Some(r) = line.strip_prefix("MemTotal:") {
            total = kb(r);
        } else if let Some(r) = line.strip_prefix("MemAvailable:") {
            avail = kb(r);
        }
    }
    (total, avail)
}

/// `(MemTotal, MemAvailable)` of this host; `(None, None)` where /proc/meminfo is absent.
pub fn read_meminfo() -> (Option<u64>, Option<u64>) {
    std::fs::read_to_string("/proc/meminfo")
        .map(|t| parse_meminfo(&t))
        .unwrap_or((None, None))
}

/// `min(MemAvailable, budget - OS_RESERVE - weights_live)`, saturating.
pub fn budget_available(mem_available: u64, budget: u64, weights_live: u64) -> u64 {
    let b = budget
        .saturating_sub(OS_RESERVE_BYTES as u64)
        .saturating_sub(weights_live);
    mem_available.min(b)
}

/// `min(sysman, budget - OS_RESERVE)`, saturating.
pub fn device_cap(sysman: u64, budget: u64) -> u64 {
    sysman.min(budget.saturating_sub(OS_RESERVE_BYTES as u64))
}

/// D13: resident weights must fit GPU-visible memory. `visible = min(ttm, sysman)` (ttm
/// unknown = sysman). Ok = the `[qwen4moe_fit] ok` line; Err = the load error text.
pub fn igpu_fit_check(needed: u64, ttm: Option<u64>, sysman: u64) -> Result<String, String> {
    let visible = ttm.map_or(sysman, |t| t.min(sysman));
    let pages = ttm.map_or_else(|| "unknown".to_string(), |t| (t / 4096).to_string());
    if needed <= visible {
        Ok(format!(
            "[qwen4moe_fit] ok visible={visible} needed={needed} ttm_pages_limit={pages}"
        ))
    } else {
        Err(format!(
            "qwen4moe iGPU fit: GPU-visible memory {visible} B (ttm pages_limit {pages} pages) < resident weights {needed} B; \
             set /sys/module/ttm/parameters/pages_limit >= {} pages",
            needed.div_ceil(4096)
        ))
    }
}

/// D13 `needed`: bytes of every GGUF tensor except the PLE table, which is host-only for both
/// PLE sources (SSD reader, or the file mmap's page cache), so it never takes GPU-visible memory.
pub fn qwen4moe_resident_bytes<'a>(
    tensors: impl IntoIterator<Item = &'a crate::model::gguf::TensorInfo>,
) -> u64 {
    tensors
        .into_iter()
        .filter(|t| t.name != crate::model::arch::qwen4moe_ple::Qwen4MoePle::TENSOR)
        .map(|t| crate::model::weight_util::tensor_byte_size(t) as u64)
        .sum()
}

/// True for `blk.{i}.ffn_{gate,up,down}_exps.weight` with `i < n_layers`.
fn is_trunk_routed_expert_tensor(name: &str, n_layers: usize) -> bool {
    let Some(rest) = name.strip_prefix("blk.") else { return false };
    let Some((idx, tail)) = rest.split_once('.') else { return false };
    let Ok(i) = idx.parse::<usize>() else { return false };
    i < n_layers
        && matches!(
            tail,
            "ffn_gate_exps.weight" | "ffn_up_exps.weight" | "ffn_down_exps.weight"
        )
}

/// Stage bytes: the largest per-layer routed expert byte total over the trunk layers `0..n_layers`
/// (one full layer staged for prefill).
pub fn qwen4moe_offload_stage_bytes<'a>(
    tensors: impl IntoIterator<Item = &'a crate::model::gguf::TensorInfo>,
    n_layers: usize,
) -> u64 {
    let mut per_layer = vec![0u64; n_layers];
    for t in tensors {
        if is_trunk_routed_expert_tensor(&t.name, n_layers) {
            let i: usize = t.name["blk.".len()..].split('.').next().and_then(|s| s.parse().ok()).unwrap_or(0);
            per_layer[i] += crate::model::weight_util::tensor_byte_size(t) as u64;
        }
    }
    per_layer.into_iter().max().unwrap_or(0)
}

/// Offload resident set: `qwen4moe_resident_bytes` minus the routed expert tensors of the trunk
/// layers `0..n_layers` (they stream from the SSD store). Block `n_layers` (the MTP head) stays counted
/// when `mtp_loaded`; when false (`--no-mtp`, the loader skips the head) every `blk.<n_layers>.*` tensor is excluded too.
pub fn qwen4moe_offload_resident_bytes<'a>(
    tensors: impl IntoIterator<Item = &'a crate::model::gguf::TensorInfo>,
    n_layers: usize,
    mtp_loaded: bool,
) -> u64 {
    let head_prefix = format!("blk.{n_layers}.");
    qwen4moe_resident_bytes(tensors.into_iter().filter(|t| {
        !is_trunk_routed_expert_tensor(&t.name, n_layers) && (mtp_loaded || !t.name.starts_with(&head_prefix))
    }))
}

/// Minimum pool slots: 3 layers x top-k 8 x verify rows 5.
pub const Q4M_OFFLOAD_MIN_SLOTS: usize = 3 * 8 * 5;

/// GDN snapshot slots of the Qwen4 iGPU offload arm (P-GATE value).
/// Evidence: `.laiath/tasks/12-11-qwen4-smoe-substitution/runs/P01-20261214T121241Z.log`.
/// GDN 16 pass-2 AR 2K tok_s: base 17.72, repeat 17.17, diag 17.65; SPREAD (largest pairwise
/// `100 x |a - b| / mean(a, b)`) = 3.15; ref16 (largest of the three) = 17.72; bar = ref16 x (1 - SPREAD/100) = 17.16.
/// gdn8: 19.44 tok/s, hit 0.8812; diag (GDN 16): hit 0.8321.
/// Rule: N = the smallest of {8, 16} with `tok_s(N) >= ref16 x (1 - SPREAD/100)` and `hit(N) >= hit(diag)`.
/// N = 4 is excluded by the three-conversation floor: the cache region is N - reserved_live (2)
/// (`gdn_state_pool.rs`), an 8K conversation holds one slot, and three such conversations must stay
/// cached, so N - 2 >= 3. The arm runs only at `--max-concurrent 1` (`q4m_offload_load_refusal`), so the
/// constant has no concurrency term. `LAIATH_GDN_SNAPSHOT_SLOTS` raises the number of cached prefixes (N - 2).
pub const Q4M_OFFLOAD_GDN_SLOTS: usize = 8;

/// GDN snapshot slots for the Qwen4 iGPU offload arm: the env value wins, else `Q4M_OFFLOAD_GDN_SLOTS`.
pub fn q4m_offload_gdn_slots(env: Option<u32>) -> usize {
    env.map_or(Q4M_OFFLOAD_GDN_SLOTS, |s| s as usize)
}

/// Offload KV-side reserve (pure, numbers only): FA KV pool + GDN snapshot pool (`n_gdn` layers x
/// `gdn_slots` x `gdn_elems` x 4) + MTP KV + `k_rows` per-row verify snapshot sets (one slot each).
/// The PLE conv elems of `gate_bytes` need `ple_params`, unknown before load: left in headroom.
pub fn q4m_offload_kv_reserve(
    fa_pool_bytes: u64,
    n_gdn: usize,
    gdn_slots: usize,
    gdn_elems: usize,
    mtp_kv_bytes: u64,
    k_rows: usize,
) -> u64 {
    let row_sets = (k_rows as u64).saturating_mul(gdn_pool_bytes(n_gdn, 1, gdn_elems));
    fa_pool_bytes
        .saturating_add(gdn_pool_bytes(n_gdn, gdn_slots, gdn_elems))
        .saturating_add(mtp_kv_bytes)
        .saturating_add(row_sets)
}

/// Device work buffers of the Qwen4 offload arm that live next to the pool (C-POOL `work` term), each a
/// function of dims and rows (plan.md 21.9).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct Q4mWork {
    pub scratch_pf: u64,
    pub verify_pf: u64,
    pub pf_routed: u64,
    pub pf_shexp: u64,
    pub attn_pf: u64,
    pub sess_gdn: u64,
}

impl Q4mWork {
    /// Saturating sum of the six parts.
    pub fn total(&self) -> u64 {
        [self.scratch_pf, self.verify_pf, self.pf_routed, self.pf_shexp, self.attn_pf, self.sess_gdn]
            .into_iter()
            .fold(0u64, |a, b| a.saturating_add(b))
    }
}

/// C-POOL: `floor((visible - resident - stage - kv_reserve - work - headroom) / slot_bytes)`; fewer than
/// `Q4M_OFFLOAD_MIN_SLOTS` (or an over-committed budget) is an Err naming every term.
pub fn q4m_offload_pool_slots(
    visible: u64,
    resident: u64,
    stage: u64,
    kv_reserve: u64,
    work: u64,
    headroom: u64,
    slot_bytes: u64,
) -> Result<usize, String> {
    let remaining = visible
        .checked_sub(resident)
        .and_then(|r| r.checked_sub(stage))
        .and_then(|r| r.checked_sub(kv_reserve))
        .and_then(|r| r.checked_sub(work))
        .and_then(|r| r.checked_sub(headroom));
    let slots = match (remaining, slot_bytes) {
        (Some(r), s) if s > 0 => Some(r / s),
        _ => None,
    };
    match slots {
        Some(n) if n >= Q4M_OFFLOAD_MIN_SLOTS as u64 => {
            // n * slot_bytes <= remaining <= visible, so no overflow; checked for the contract.
            n.checked_mul(slot_bytes).ok_or_else(|| "pool bytes overflow".to_string())?;
            Ok(n as usize)
        }
        _ => Err(format!(
            "qwen4moe expert offload: pool would have {} slots < MIN_SLOTS {} \
             (visible={visible} resident={resident} stage={stage} kv_reserve={kv_reserve} \
             work={work} headroom={headroom} slot_bytes={slot_bytes}); lower --max-ctx / LAIATH_Q4M_OFFLOAD_HEADROOM_MB \
             or raise /sys/module/ttm/parameters/pages_limit",
            slots.map_or_else(|| "0 (over-committed)".to_string(), |n| n.to_string()),
            Q4M_OFFLOAD_MIN_SLOTS
        )),
    }
}

/// Prefill-chunk (`m_cap`) candidates for the offload pool sizing: `m0`, then the multiples of 256 below `m0`
/// (largest first) down to 256.
pub fn q4m_offload_mcap_candidates(m0: usize) -> Vec<usize> {
    let mut v = vec![m0];
    let mut m = if m0 % 256 == 0 { m0.saturating_sub(256) } else { m0 / 256 * 256 };
    while m >= 256 {
        v.push(m);
        m -= 256;
    }
    v
}

/// First candidate whose `slots_at` is Ok, returned with its slots; none Ok is the Err of the last candidate.
pub fn q4m_offload_pick_mcap(
    cands: &[usize],
    mut slots_at: impl FnMut(usize) -> Result<usize, String>,
) -> Result<(usize, usize), String> {
    let mut last = "no m_cap candidate".to_string();
    for &m in cands {
        match slots_at(m) {
            Ok(n) => return Ok((m, n)),
            Err(e) => last = e,
        }
    }
    Err(last)
}

/// Pool cushion (live session + retained radix entries multiplier) of rung R0: the value `lib.rs` hardcoded
/// before the rungs and the runtime default for `max_concurrent` 1 (plan.md 22.8).
pub const Q4M_OFFLOAD_CUSHION: usize = 2;

/// Pool cushion of rung R1 (plan.md 22.2 K1): 838,860,800 B of FA KV at 32K, 512 + 8 blocks.
pub const Q4M_OFFLOAD_R1_CUSHION: usize = 1;

/// GDN snapshot slots of rung R1 (plan.md 22.2 K2: 197,591,040 B). Source: the three-conversation floor
/// documented on `Q4M_OFFLOAD_GDN_SLOTS` (N - reserved_live 2 >= 3), so 5 is the smallest legal N.
pub const Q4M_OFFLOAD_R1_GDN_SLOTS: usize = 5;

/// One KV-side sizing rung of the offload arm: pool cushion and GDN snapshot slots (`rung` 0 = R0, 1 = R1).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Q4mKvRung {
    pub rung: u8,
    pub cushion: usize,
    pub gdn_slots: usize,
}

/// Rungs in try order: R0 = (env cushion or 2, env gdn or `Q4M_OFFLOAD_GDN_SLOTS`), R1 = (env cushion or 1,
/// env gdn or 5). R1 is dropped when it equals R0 (both terms pinned by env: one rung, today's behaviour).
pub fn q4m_offload_rungs(env_cushion: Option<usize>, env_gdn: Option<u32>) -> Vec<Q4mKvRung> {
    let r0 = Q4mKvRung {
        rung: 0,
        cushion: env_cushion.unwrap_or(Q4M_OFFLOAD_CUSHION),
        gdn_slots: q4m_offload_gdn_slots(env_gdn),
    };
    let r1 = Q4mKvRung {
        rung: 1,
        cushion: env_cushion.unwrap_or(Q4M_OFFLOAD_R1_CUSHION),
        gdn_slots: env_gdn.map_or(Q4M_OFFLOAD_R1_GDN_SLOTS, |s| s as usize),
    };
    if r1.cushion == r0.cushion && r1.gdn_slots == r0.gdn_slots {
        vec![r0]
    } else {
        vec![r0, r1]
    }
}

/// Rung x `m_cap` pick: every rung but the last is tried at `m0` only, in order; the last rung runs the whole
/// `q4m_offload_pick_mcap` ladder. Returns (rung, m, slots); none Ok is the Err of the last try.
pub fn q4m_offload_pick_rung_mcap(
    rungs: &[Q4mKvRung],
    m0: usize,
    mut slots_at: impl FnMut(Q4mKvRung, usize) -> Result<usize, String>,
) -> Result<(Q4mKvRung, usize, usize), String> {
    let Some((&last, head)) = rungs.split_last() else {
        return Err("no kv rung".to_string());
    };
    for &r in head {
        if let Ok(n) = slots_at(r, m0) {
            return Ok((r, m0, n));
        }
    }
    q4m_offload_pick_mcap(&q4m_offload_mcap_candidates(m0), |m| slots_at(last, m)).map(|(m, n)| (last, m, n))
}

/// Bytes of the paged MTP KV backing of one layer (RT-112): per block `page_size x kv_stride x 2 (K+V) x 2 (bf16)`
/// plus the u16 idx pool (`idx_elems_per_block x 2`), as `SharedKvBacking::alloc` + `with_qwen4moe_idx` allocate it.
pub fn q4m_mtp_sub_pool_bytes(
    pool_blocks: usize,
    page_size: usize,
    kv_stride: usize,
    idx_elems_per_block: usize,
) -> u64 {
    (pool_blocks as u64).saturating_mul(
        (page_size as u64)
            .saturating_mul(kv_stride as u64)
            .saturating_mul(4)
            .saturating_add((idx_elems_per_block as u64).saturating_mul(2)),
    )
}

static Q4M_KV_RUNG: std::sync::OnceLock<Q4mKvRung> = std::sync::OnceLock::new();

/// Install the rung chosen at load (first install wins; called only by the offload sizing block).
pub fn install_q4m_kv_rung(r: Q4mKvRung) {
    let _ = Q4M_KV_RUNG.set(r);
}

/// The installed rung (None before the offload sizing block ran, or off the offload arm).
pub fn q4m_kv_rung() -> Option<Q4mKvRung> {
    Q4M_KV_RUNG.get().copied()
}

/// Load-time refusals for Qwen4Moe expert offload (C-BATCH, RT-5). Offload off: always Ok.
pub fn q4m_offload_load_refusal(
    offload: bool,
    max_concurrent: usize,
    verify_perrow_moe: bool,
) -> Result<(), String> {
    if !offload {
        return Ok(());
    }
    if max_concurrent != 1 {
        return Err(format!(
            "qwen4moe expert offload supports max_concurrent 1 (got {max_concurrent})"
        ));
    }
    if !verify_perrow_moe {
        return Err(
            "qwen4moe expert offload requires per-row verify MoE (LAIATH_Q4M_VERIFY_PERROW_MOE=0)"
                .to_string(),
        );
    }
    Ok(())
}

/// GDN snapshot pool bytes: `n_gdn_layers * slots * elems * 4` (f32 state + conv).
pub fn gdn_pool_bytes(n_gdn_layers: usize, slots: usize, elems: usize) -> u64 {
    (n_gdn_layers as u64) * (slots as u64) * (elems as u64) * 4
}

/// qwen4exp MTP head / verify work scratch margin (fixed).
pub const Q4E_MTP_WORK_BYTES: u64 = 32 << 20;

/// C-MRESERVE: qwen4exp MTP request-time device bytes (the scratch allocates lazily at the first MTP request).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Q4eMtpReserve {
    pub head_kv: u64,
    pub snapshot: u64,
    pub work: u64,
    pub hook: u64,
    pub total: u64,
}

/// Row-checkpoint slot cap (`qwen4moe_verify::SNAP_SLOTS`; 4 = `K_MAX` without the sycl feature).
#[cfg(feature = "sycl")]
const Q4E_SLOT_CAP: usize = crate::model::forward::qwen4moe_verify::SNAP_SLOTS;
#[cfg(not(feature = "sycl"))]
const Q4E_SLOT_CAP: usize = 4;

/// WP-S1q13 (RT-86): row-checkpoint slots at the served draft length `k` (the result of
/// `mtp_qwen4moe_policy::parse_k`; an invalid value serves 2, as `state.rs` does).
pub fn q4e_mtp_slots(k: Result<usize, String>) -> usize {
    k.unwrap_or(2).min(crate::model::mtp_qwen4moe_policy::K_MAX).min(Q4E_SLOT_CAP).max(1)
}

/// Head KV + per-row recurrent checkpoints (`slots` x (one f32 GDN set + the PLE conv state + half a set when
/// the bf16 shadows exist, RT-93)) + work scratch + chunk-sized hook rows (`hook_rows * hook_row_bytes`; the
/// caller passes `min(max_ctx, c_eff + 1)`, `c_eff` the prefill chunk of the chunked route).
pub fn q4e_mtp_reserve(
    head_kv: u64,
    gdn_set_bytes: u64,
    hook_row_bytes: u64,
    hook_rows: usize,
    slots: usize,
    ple_conv_bytes: u64,
    kv_bf16: bool,
) -> Q4eMtpReserve {
    let per_slot = gdn_set_bytes
        .saturating_add(ple_conv_bytes)
        .saturating_add(if kv_bf16 { gdn_set_bytes / 2 } else { 0 });
    let snapshot = (slots as u64).saturating_mul(per_slot);
    let work = Q4E_MTP_WORK_BYTES;
    let hook = (hook_rows as u64).saturating_mul(hook_row_bytes);
    let total = head_kv.saturating_add(snapshot).saturating_add(work).saturating_add(hook);
    Q4eMtpReserve { head_kv, snapshot, work, hook, total }
}

/// Pool SIZING / FITTING bytes per block: the trunk bytes plus, when the qwen4exp MTP head is loaded, the head
/// pool's per-block bytes. DA-44: the head pool is indexed by the trunk block ids, so it grows with the pool; this
/// ports the q4m precedent (`mtp_mul` in lib.rs, which counts an index-aliased head pool per block). Consumers
/// that allocate or report the trunk pool keep `fa_per_block`.
#[cfg(feature = "sycl")]
pub fn kv_plan_per_block_bytes(fa_per_block: u64, q4e_head_loaded: bool, page: usize) -> u64 {
    if q4e_head_loaded {
        fa_per_block
            .saturating_add(crate::model::forward::qwen4exp_mtp::Qwen4ExpMtpKv::bytes_for_blocks(1, page))
    } else {
        fa_per_block
    }
}

/// C-FITFN: post-alloc decision; `None` = free device memory unknown.
pub fn q4e_mtp_fits(free: Option<u64>, need: u64) -> Option<bool> {
    free.map(|f| f >= need)
}

/// Per-session bytes of the Qwen4Moe MTP batch engine (`Qwen4MoeRowSnaps::bytes` of an instance `ensure`d for
/// `slots` rows: per slot one f32 GDN state + conv set (`slot_bytes`, all GDN layers) and one PLE conv state, plus
/// two lazy replay logs per GDN layer of `log_elems` f32 each (0 when the lazy commit is off)). The head KV of a
/// batch session lives in the engine MTP sub-pool (inside the KV pool), so it adds nothing here. The conv twins
/// (`Q4mSessState::conv_twin`, the batched verify's host-swap partner of each live GDN conv state) add
/// `n_gdn_layers * conv_len * 4` per session (`conv_len` = f32 elements of one layer's conv state).
pub fn q4m_sess_bytes(
    slot_bytes: u64, ple_elems: usize, slots: usize, n_gdn_layers: usize, log_elems: usize, conv_len: usize,
) -> u64 {
    (slots as u64) * (slot_bytes + ple_elems as u64 * 4)
        + (n_gdn_layers as u64) * 2 * (log_elems as u64) * 4
        + (n_gdn_layers as u64) * (conv_len as u64) * 4
}

/// Budget KV gate: KV pool + GDN snapshot pool + MTP term must fit `kv_budget` (equality is Ok).
/// `mtp_sessions` is how many per-session MTP terms `mtp_bytes` holds (printed only).
#[allow(clippy::too_many_arguments)]
pub fn kv_fit(
    kv_pool_bytes: u64,
    gdn_pool: u64,
    mtp_bytes: u64,
    kv_budget: u64,
    cushion: usize,
    pool_blocks: usize,
    max_ctx: usize,
    mtp_sessions: usize,
) -> Result<String, String> {
    if kv_pool_bytes.saturating_add(gdn_pool).saturating_add(mtp_bytes) <= kv_budget {
        Ok(format!(
            "[mem_budget] kv ok kv_pool={kv_pool_bytes} gdn_pool={gdn_pool} mtp={mtp_bytes} kv_budget={kv_budget} \
             cushion={cushion} pool_blocks={pool_blocks} mtp_sessions={mtp_sessions}"
        ))
    } else {
        Err(format!(
            "[mem_budget] refused kv_pool={kv_pool_bytes} gdn_pool={gdn_pool} mtp={mtp_bytes} kv_budget={kv_budget} \
             cushion={cushion} mtp_sessions={mtp_sessions} max_ctx={max_ctx}: lower --max-ctx or raise {BUDGET_ENV}"
        ))
    }
}

/// `kv_budget` after the DFlash2 drafter's host-resident bytes (selector codebooks) are deducted (saturating).
pub fn kv_budget_after_draft(kv_budget: u64, draft_host: u64) -> u64 {
    kv_budget.saturating_sub(draft_host)
}

/// Which helper makes the GDN snapshot slots budget-derived; picks the refusal hint text.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum GdnHelper {
    Mtp,
    Dflash2,
}

/// GDN snapshot slot count and its source. `env` set -> env (`env`); MTP head loaded and budget on ->
/// `min(default, floor((kv_budget - kv_pool - mtp_bytes) / slot_bytes))` (`mtp-derived`); else `default`.
/// Fewer than `reserved + 1` slots is a loud refusal naming the terms.
#[allow(clippy::too_many_arguments)]
pub fn gdn_snapshot_slots(
    env: Option<u32>,
    default: usize,
    kv_budget: u64,
    kv_pool: u64,
    mtp_bytes: u64,
    slot_bytes: u64,
    reserved: usize,
    budget_on: bool,
    mtp: bool,
    helper: GdnHelper,
) -> Result<(usize, &'static str), String> {
    if let Some(n) = env {
        return Ok((n as usize, "env"));
    }
    if !(mtp && budget_on) || slot_bytes == 0 {
        return Ok((default, "default"));
    }
    let free = kv_budget.saturating_sub(kv_pool).saturating_sub(mtp_bytes);
    let n = default.min((free / slot_bytes) as usize);
    if n < reserved + 1 {
        let hint = match helper {
            GdnHelper::Mtp => "set LAIATH_NO_MTP=1",
            GdnHelper::Dflash2 => "drop --dflash2-draft",
        };
        return Err(format!(
            "[mem_budget] refused gdn_slots={n} < reserved+1={} (kv_budget={kv_budget} kv_pool={kv_pool} \
             mtp={mtp_bytes} slot_bytes={slot_bytes}): lower --max-ctx, raise {BUDGET_ENV}, or {hint}",
            reserved + 1
        ));
    }
    Ok((n, "mtp-derived"))
}

#[cfg(test)]
mod tests {
    use super::*;

    const G: u64 = 1 << 30;

    #[laiath_test_macros::laiath_test(
        wl="ALL", suite="Pre-Checkin,CI", tier="T1", status="active", needs_gpu="no",
        model="model-agnostic", feature="none", exe="none", api="none",
        judgment="deterministic-assert",
    )]
    #[test]
    fn budget_knob_parse_and_cap() {
        assert_eq!(budget_bytes_from(None), Ok(None));
        assert_eq!(budget_bytes_from(Some("")), Ok(None));
        assert_eq!(budget_bytes_from(Some("32")), Ok(Some(34_359_738_368)));
        for bad in ["0", "-1", "abc"] {
            let e = budget_bytes_from(Some(bad)).unwrap_err();
            assert!(e.contains(bad), "{e}");
        }
        let os = OS_RESERVE_BYTES as u64;
        assert_eq!(os, 4 * G);
        let sysman = 43 * G + G / 2;
        assert_eq!(device_cap(sysman, 32 * G), 28 * G);
        assert_eq!(device_cap(16 * G, 32 * G), 16 * G);
        let w = (22.04 * G as f64) as u64;
        assert_eq!(budget_available(40 * G, 32 * G, w), 32 * G - 4 * G - w);
        assert!(budget_available(5 * G, 32 * G, w) <= 5 * G);
        assert_eq!(budget_available(40 * G, 32 * G, 40 * G), 0);
        assert_eq!(budget_available(40 * G, 2 * G, 0), 0);
        let (t, a) = parse_meminfo("MemTotal:  1000 kB\nMemFree: 5 kB\nMemAvailable:  400 kB\n");
        assert_eq!((t, a), (Some(1_024_000), Some(409_600)));
    }

    #[laiath_test_macros::laiath_test(
        wl="ALL", suite="Pre-Checkin,CI", tier="T1", status="active", needs_gpu="no",
        model="model-agnostic", feature="none", exe="none", api="none",
        judgment="deterministic-assert",
    )]
    #[test]
    fn kv_fit_gate() {
        assert_eq!(gdn_pool_bytes(3, 4, 5), 3 * 4 * 5 * 4);
        let kv_budget = (1.57 * G as f64) as u64;
        let gdn = gdn_pool_bytes(30, 16, 100_000);
        let ok = kv_fit(1_061_683_200, gdn, 0, kv_budget, 1, 648, 40960, 0).unwrap();
        assert!(ok.starts_with("[mem_budget] kv ok kv_pool=1061683200"), "{ok}");
        assert!(ok.contains("cushion=1 pool_blocks=648"), "{ok}");
        let err = kv_fit(3_368_550_400, gdn, 0, kv_budget, 1, 2056, 131072, 0).unwrap_err();
        assert!(err.starts_with("[mem_budget] refused"), "{err}");
        assert!(
            err.contains("max_ctx=131072: lower --max-ctx or raise LAIATH_MEM_BUDGET_GIB"),
            "{err}"
        );
        // equality at the bound is Ok
        assert!(kv_fit(1000, 500, 0, 1500, 1, 64, 8, 0).is_ok());
        assert!(kv_fit(1000, 501, 0, 1500, 1, 64, 8, 0).is_err());
        assert!(kv_fit(1000, 400, 100, 1500, 1, 64, 8, 4).unwrap().ends_with("mtp_sessions=4"));
        assert!(kv_fit(1000, 400, 101, 1500, 1, 64, 8, 4).is_err());
        let m = GdnHelper::Mtp;
        assert_eq!(gdn_snapshot_slots(Some(7), 16, 0, 0, 0, 10, 2, true, true, m), Ok((7, "env")));
        assert_eq!(gdn_snapshot_slots(None, 16, 1000, 0, 0, 10, 2, true, false, m), Ok((16, "default")));
        assert_eq!(gdn_snapshot_slots(None, 16, 1000, 500, 100, 100, 2, true, true, m), Ok((4, "mtp-derived")));
        assert!(gdn_snapshot_slots(None, 16, 1000, 500, 300, 100, 2, true, true, m).is_err());
    }

    #[laiath_test_macros::laiath_test(
        wl="ALL", suite="Pre-Checkin,CI", tier="T1", status="active", needs_gpu="no",
        model="model-agnostic", feature="none", exe="none", api="none",
        judgment="deterministic-assert",
    )]
    #[test]
    fn kv_budget_after_draft_table() {
        assert_eq!(kv_budget_after_draft(10 * G, 0), 10 * G);
        assert_eq!(kv_budget_after_draft(10 * G, 508_559_360), 10 * G - 508_559_360);
        assert_eq!(kv_budget_after_draft(100, 508_559_360), 0);
    }

    #[laiath_test_macros::laiath_test(
        wl="ALL", suite="Pre-Checkin,CI", tier="T1", status="active", needs_gpu="no",
        model="model-agnostic", feature="none", exe="none", api="none",
        judgment="deterministic-assert",
    )]
    #[test]
    fn gdn_slots_dflash2_derived() {
        let d = GdnHelper::Dflash2;
        // free = 1000 - 500 - 100 = 400 -> 4 slots of 100, under default 16
        assert_eq!(gdn_snapshot_slots(None, 16, 1000, 500, 100, 100, 2, true, true, d), Ok((4, "mtp-derived")));
        // exactly reserved+1 = 3 slots is Ok; one byte less than 3 slots refuses
        assert_eq!(gdn_snapshot_slots(None, 16, 900, 500, 100, 100, 2, true, true, d), Ok((3, "mtp-derived")));
        assert!(gdn_snapshot_slots(None, 16, 899, 500, 100, 100, 2, true, true, d).is_err());
    }

    #[laiath_test_macros::laiath_test(
        wl="ALL", suite="Pre-Checkin,CI", tier="T1", status="active", needs_gpu="no",
        model="model-agnostic", feature="none", exe="none", api="none",
        judgment="deterministic-assert",
    )]
    #[test]
    fn dflash2_row_snap_term() {
        let slot_bytes = 1000u64;
        assert!(q4m_sess_bytes(slot_bytes, 10, 7, 3, 5, 7) >= 7 * slot_bytes);
        let e_d = gdn_snapshot_slots(None, 16, 1000, 500, 300, 100, 2, true, true, GdnHelper::Dflash2).unwrap_err();
        assert!(!e_d.contains("LAIATH_NO_MTP"), "{e_d}");
        assert!(e_d.ends_with("or drop --dflash2-draft"), "{e_d}");
        let e_m = gdn_snapshot_slots(None, 16, 1000, 500, 300, 100, 2, true, true, GdnHelper::Mtp).unwrap_err();
        assert!(e_m.ends_with("or set LAIATH_NO_MTP=1"), "{e_m}");
    }

    #[laiath_test_macros::laiath_test(
        wl="ALL", suite="Pre-Checkin,CI", tier="T1", status="active", needs_gpu="no",
        model="model-agnostic", feature="none", exe="none", api="none",
        judgment="deterministic-assert",
    )]
    #[test]
    fn igpu_fit_check_message() {
        let needed = 23_664_328_800u64;
        let ok = igpu_fit_check(needed, Some((30.8 * G as f64) as u64), (43.5 * G as f64) as u64)
            .unwrap();
        assert!(ok.starts_with("[qwen4moe_fit] ok visible="), "{ok}");
        let e = igpu_fit_check(needed, Some(16 * G), (43.5 * G as f64) as u64).unwrap_err();
        assert!(e.contains("pages_limit >= 5777425 pages"), "{e}");
        let u = igpu_fit_check(needed, None, (43.5 * G as f64) as u64).unwrap();
        assert!(u.contains("ttm_pages_limit=unknown"), "{u}");
    }

    #[laiath_test_macros::laiath_test(
        wl="ALL", suite="Pre-Checkin,CI", tier="T1", status="active", needs_gpu="no",
        model="model-agnostic", feature="none", exe="none", api="none",
        judgment="deterministic-assert",
    )]
    #[test]
    fn q4m_sess_bytes_counts_conv_twins() {
        let base = q4m_sess_bytes(1000, 10, 2, 3, 5, 0);
        assert_eq!(base, 2 * (1000 + 40) + 3 * 2 * 5 * 4);
        assert_eq!(q4m_sess_bytes(1000, 10, 2, 3, 5, 7) - base, 3 * 7 * 4);
    }

    #[laiath_test_macros::laiath_test(
        wl="ALL", suite="Pre-Checkin,CI", tier="T1", status="active", needs_gpu="no",
        model="model-agnostic", feature="none", exe="none", api="none",
        judgment="deterministic-assert",
    )]
    #[test]
    fn qwen4moe_resident_bytes_excludes_ple() {
        use crate::model::gguf::TensorInfo;
        // F32 (dtype 0): 4 B per element, block size 1.
        let t = |name: &str, bytes: u64| TensorInfo {
            name: name.to_string(),
            n_dims: 1,
            dims: vec![bytes / 4],
            dtype: 0,
            offset: 0,
            n_elements: bytes / 4,
            shard: 0,
        };
        let a = 20_000_000_000u64;
        let b = 3_664_328_800u64;
        let ple = 11_520_258_048u64;
        let tensors = vec![t("blk.0.ffn_up.weight", a), t(crate::model::arch::qwen4moe_ple::Qwen4MoePle::TENSOR, ple), t("output.weight", b)];
        let resident = qwen4moe_resident_bytes(&tensors);
        assert_eq!(resident, a + b);
        let full: u64 = tensors.iter().map(|x| crate::model::weight_util::tensor_byte_size(x) as u64).sum();
        assert_eq!(full, a + b + ple);
        assert_ne!(full, resident);
        let visible = 33_096_048_640u64;
        let sysman = 46_706_941_952u64;
        assert!(igpu_fit_check(resident, Some(visible), sysman).is_ok());
        assert!(igpu_fit_check(full, Some(visible), sysman).is_err());
    }

    #[laiath_test_macros::laiath_test(
        wl="ALL", suite="Pre-Checkin,CI", tier="T1", status="active", needs_gpu="no",
        model="model-agnostic", feature="none", exe="none", api="none",
        judgment="deterministic-assert",
    )]
    #[test]
    fn q4e_mtp_reserve_terms() {
        // hidden 2560, HC 4 -> 4 * 2560 * 4 B per hook row.
        let row = 4u64 * 2560 * 4;
        let (head_kv, set) = (1_000_000u64, 6_000_000u64);
        let mut cases = 0usize;
        for slots in [1usize, 2, 4] {
            for bf16 in [false, true] {
                for ple in [0u64, 1_000] {
                    let r = q4e_mtp_reserve(head_kv, set, row, 8192, slots, ple, bf16);
                    let per = set + ple + if bf16 { set / 2 } else { 0 };
                    assert_eq!(r.snapshot, slots as u64 * per, "slots={slots} bf16={bf16} ple={ple}");
                    assert_eq!(r.hook, 8192 * row);
                    assert_eq!(r.work, 32 << 20);
                    assert_eq!(r.head_kv, head_kv);
                    assert_eq!(r.total, r.head_kv + r.snapshot + r.work + r.hook);
                    cases += 1;
                }
            }
        }
        assert_eq!(q4e_mtp_reserve(head_kv, set, row, 8192, 2, 0, false).hook, 335_544_320);
        // WP-S1q16 (DA-47): the hook term is `hook_rows * row`, chunk-sized (c_eff + 1), not prompt-sized.
        for hook_rows in [4097usize, 17408] {
            let r = q4e_mtp_reserve(head_kv, set, row, hook_rows, 2, 0, false);
            assert_eq!(r.hook, hook_rows as u64 * row, "hook_rows={hook_rows}");
            assert_eq!(r.total, r.head_kv + r.snapshot + r.work + r.hook);
        }
        #[cfg(feature = "sycl")]
        {
            use crate::model::forward::qwen4exp_mtp::Qwen4ExpMtpKv;
            assert_eq!(Qwen4ExpMtpKv::head_blocks(540, 33024, 64), 540);
            assert_eq!(Qwen4ExpMtpKv::head_blocks(0, 1300, 64), 29);
            assert_eq!(
                Qwen4ExpMtpKv::bytes_for_blocks(540, 64),
                540 * 64 * (2 * 512 * 2 + 256 * 2),
                "head KV bytes follow the block count"
            );
        }
        // RT-86: slots 4, gdn_set 117,669,888, no ple, bf16 -> 4 * (set + set / 2) = 706,019,328.
        let r4 = q4e_mtp_reserve(0, 117_669_888, row, 0, 4, 0, true);
        assert_eq!(r4.snapshot, 706_019_328);
        // The slot count comes from the served reader.
        use crate::model::mtp_qwen4moe_policy::parse_k_value;
        assert_eq!(q4e_mtp_slots(parse_k_value(None)), 2);
        assert_eq!(q4e_mtp_slots(parse_k_value(Some("4"))), 4);
        assert_eq!(q4e_mtp_slots(parse_k_value(Some("9"))), 2);
        assert_eq!(q4e_mtp_slots(parse_k_value(Some("0"))), 2);
        assert_eq!(q4e_mtp_slots(Ok(1)), 1);
        println!("RAN q4e_mtp_reserve max_ctx=8192 hook={} cases={cases}", r4.hook.max(8192 * row));
    }

    #[laiath_test_macros::laiath_test(
        wl="ALL", suite="Pre-Checkin,CI", tier="T1", status="active", needs_gpu="no",
        model="model-agnostic", feature="none", exe="none", api="none",
        judgment="deterministic-assert",
    )]
    #[test]
    fn qwen4moe_offload_resident_excludes_trunk_routed() {
        use crate::model::gguf::TensorInfo;
        let t = |name: &str, bytes: u64| TensorInfo {
            name: name.to_string(),
            n_dims: 1,
            dims: vec![bytes / 4],
            dtype: 0,
            offset: 0,
            n_elements: bytes / 4,
            shard: 0,
        };
        let tensors = vec![
            t("blk.0.ffn_gate_exps.weight", 4000),
            t("blk.0.ffn_up_exps.weight", 4000),
            t("blk.0.ffn_down_exps.weight", 4000),
            t("blk.39.ffn_down_exps.weight", 8000),
            t("blk.40.ffn_gate_exps.weight", 400),
            t("blk.40.ffn_down_exps.weight", 800),
            t("blk.0.ffn_gate_shexp.weight", 40),
            t("output.weight", 80),
            t(crate::model::arch::qwen4moe_ple::Qwen4MoePle::TENSOR, 1_000_000),
        ];
        // trunk routed (blk.0 x3, blk.39) and PLE excluded; blk.40 and non-routed counted.
        assert_eq!(qwen4moe_offload_resident_bytes(&tensors, 40, true), 400 + 800 + 40 + 80);
        // positive control: with n_layers = 0 nothing is excluded except PLE.
        assert_eq!(
            qwen4moe_offload_resident_bytes(&tensors, 0, true),
            qwen4moe_resident_bytes(&tensors)
        );
    }

    #[laiath_test_macros::laiath_test(
        wl="ALL", suite="Pre-Checkin,CI", tier="T1", status="active", needs_gpu="no",
        model="model-agnostic", feature="none", exe="none", api="none",
        judgment="deterministic-assert",
    )]
    #[test]
    fn qwen4moe_offload_resident_bytes_mtp_flag() {
        use crate::model::gguf::TensorInfo;
        let t = |name: &str, bytes: u64| TensorInfo {
            name: name.to_string(),
            n_dims: 1,
            dims: vec![bytes / 4],
            dtype: 0,
            offset: 0,
            n_elements: bytes / 4,
            shard: 0,
        };
        let tensors = vec![
            t("blk.0.ffn_gate_exps.weight", 4000),
            t("blk.39.ffn_down_exps.weight", 8000),
            t("blk.40.ffn_gate_exps.weight", 400),
            t("blk.40.ffn_down_exps.weight", 800),
            t("blk.40.attn_q.weight", 160),
            t("blk.0.ffn_gate_shexp.weight", 40),
            t("output.weight", 80),
        ];
        let on = qwen4moe_offload_resident_bytes(&tensors, 40, true);
        let off = qwen4moe_offload_resident_bytes(&tensors, 40, false);
        assert_eq!(on, 400 + 800 + 160 + 40 + 80);
        assert_eq!(off, 40 + 80);
        assert!(off < on);
    }

    #[laiath_test_macros::laiath_test(
        wl="ALL", suite="Pre-Checkin,CI", tier="T1", status="active", needs_gpu="no",
        model="model-agnostic", feature="none", exe="none", api="none",
        judgment="deterministic-assert",
    )]
    #[test]
    fn q4m_work_total() {
        let w = Q4mWork { scratch_pf: 1, verify_pf: 20, pf_routed: 300, pf_shexp: 4000, attn_pf: 50_000, sess_gdn: 600_000 };
        assert_eq!(w.total(), 654_321);
        assert_eq!(Q4mWork::default().total(), 0);
        let big = Q4mWork { sess_gdn: u64::MAX, attn_pf: 5, ..Default::default() };
        assert_eq!(big.total(), u64::MAX);
    }

    #[laiath_test_macros::laiath_test(
        wl="ALL", suite="Pre-Checkin,CI", tier="T1", status="active", needs_gpu="no",
        model="model-agnostic", feature="none", exe="none", api="none",
        judgment="deterministic-assert",
    )]
    #[test]
    fn q4m_offload_pool_slots_from_budget() {
        // (a) kv_reserve. MTP KV bytes_for(2048) = 32 blocks: K+V 2*32*64*512*2 = 4_194_304,
        // idx 32*64*256*2 = 1_048_576, table 32*4 = 128 -> 5_243_008.
        assert_eq!(q4m_offload_kv_reserve(117_964_800, 30, 16, 524_288, 5_243_008, 2), 1_255_669_888);
        assert_eq!(q4m_offload_kv_reserve(117_964_800, 30, 16, 524_288, 0, 0), 1_124_597_760);
        // (b) table
        let (vis, stage, kv, head, slot) =
            (7_928_442_880u64, 589_299_712u64, 1_255_669_888u64, 1_073_741_824u64, 2_301_952u64);
        assert_eq!(q4m_offload_pool_slots(vis, 3_500_000_000, stage, kv, 0, head, slot), Ok(655));
        assert_eq!(q4m_offload_pool_slots(vis, 3_900_000_000, stage, kv, 0, head, slot), Ok(482));
        // (c) 119 slots -> Err naming every term
        let e = q4m_offload_pool_slots(vis, 4_735_799_168, stage, kv, 0, head, slot).unwrap_err();
        for k in ["visible=", "resident=", "stage=", "kv_reserve=", "work=", "headroom="] {
            assert!(e.contains(k), "{e}");
        }
        assert!(e.contains("119 slots"), "{e}");
        // (d) over-committed: Err, no wrap
        assert!(q4m_offload_pool_slots(vis, 7_000_000_000, stage, kv, 0, head, slot).is_err());
        // (e) boundary
        assert_eq!(q4m_offload_pool_slots(vis, 4_733_497_216, stage, kv, 0, head, slot), Ok(120));
        assert!(q4m_offload_pool_slots(vis, 4_733_497_217, stage, kv, 0, head, slot).is_err());
        // (e2) work term: 10 slots of work = 10 fewer slots; the boundary moves by work.
        assert_eq!(q4m_offload_pool_slots(vis, 3_500_000_000, stage, kv, 10 * slot, head, slot), Ok(645));
        assert_eq!(q4m_offload_pool_slots(vis, 4_733_497_216 - 10 * slot, stage, kv, 10 * slot, head, slot), Ok(120));
        assert!(q4m_offload_pool_slots(vis, 4_733_497_217 - 10 * slot, stage, kv, 10 * slot, head, slot).is_err());
        // (f) new default GDN slots (R31): one GDN slot = gdn_pool_bytes(30, 1, 548_864) = 65_863_680 B
        // (P01 KVSPLIT-SUM gdn_pool 1_053_818_880 / 16); 16 -> 8 slots frees 8 x 65_863_680 B = 228.9 pool slots.
        let elems = 548_864usize;
        assert_eq!(gdn_pool_bytes(30, 1, elems), 65_863_680);
        let slots_for = |gdn: usize| {
            let kv_g = q4m_offload_kv_reserve(117_964_800, 30, gdn, elems, 5_243_008, 2);
            // equal nonzero work on both arms: the gain is unchanged
            q4m_offload_pool_slots(vis, 3_500_000_000, stage, kv_g, 400_000_000, head, slot).unwrap()
        };
        let gain = slots_for(Q4M_OFFLOAD_GDN_SLOTS) - slots_for(16);
        assert!(gain == 228 || gain == 229, "gain {gain}");
    }

    #[laiath_test_macros::laiath_test(
        wl="ALL", suite="Pre-Checkin,CI", tier="T1", status="active", needs_gpu="no",
        model="model-agnostic", feature="none", exe="none", api="none",
        judgment="deterministic-assert",
    )]
    #[test]
    fn q4m_offload_pick_mcap_steps() {
        assert_eq!(q4m_offload_mcap_candidates(2048), vec![2048, 1792, 1536, 1280, 1024, 768, 512, 256]);
        assert_eq!(q4m_offload_mcap_candidates(1000), vec![1000, 768, 512, 256]);
        // synthetic budget: slots = F - m, Err below 120 slots (the err text names work=)
        let f = 1700usize;
        let slots_at = |m: usize| -> Result<usize, String> {
            match f.checked_sub(m) {
                Some(n) if n >= 120 => Ok(n),
                _ => Err(format!("too few slots at m={m} work={m}")),
            }
        };
        let c = q4m_offload_mcap_candidates(2048);
        // 2048 and 1792 fail, 1536 is the largest fitting (164 slots)
        assert_eq!(q4m_offload_pick_mcap(&c, slots_at), Ok((1536, 164)));
        // m0 fits: no further call
        let mut calls = 0usize;
        let r = q4m_offload_pick_mcap(&c, |m| {
            calls += 1;
            Ok(m / 2)
        });
        assert_eq!(r, Ok((2048, 1024)));
        assert_eq!(calls, 1);
        // none fits: the last candidate's Err
        let e = q4m_offload_pick_mcap(&c, |m| Err(format!("no fit m={m} work=1"))).unwrap_err();
        assert!(e.contains("work=") && e.contains("m=256"), "{e}");
    }

    #[laiath_test_macros::laiath_test(
        wl="ALL", suite="Pre-Checkin,CI", tier="T1", status="active", needs_gpu="no",
        model="model-agnostic", feature="none", exe="none", api="none",
        judgment="deterministic-assert",
    )]
    #[test]
    fn q4e_head_pool_fill_fits() {
        #[cfg(feature = "sycl")]
        {
            use crate::model::expert_tiers::{dgpu_kv_pool_blocks, KvBound, KvFillInputs};
            use crate::model::forward::qwen4exp_mtp::Qwen4ExpMtpKv;
            let fa = 1_966_080u64;
            assert_eq!(kv_plan_per_block_bytes(fa, false, 64), fa);
            assert_eq!(kv_plan_per_block_bytes(fa, true, 64), fa + 163_840);
            let inputs = |max_ctx: usize, gdn: u64, budget: u64, per_block: u64| KvFillInputs {
                kv_budget: budget,
                gdn_pool_bytes: gdn,
                fa_per_block_bytes: per_block,
                lower_blocks: (2 * max_ctx.div_ceil(64) + 8) as u64,
                max_ctx,
                page_size: 64,
                max_concurrent: 1,
                gdn_snapshot_slots: 14,
                bonus_bytes: 1 << 30,
            };
            // Pool bytes + head pool bytes minus the slack the ctx-sized reserve term already holds.
            let violates = |max_ctx: usize, gdn: u64, budget: u64, pool: u64| -> bool {
                let head = Qwen4ExpMtpKv::bytes_for_blocks(Qwen4ExpMtpKv::head_blocks(pool as usize, max_ctx, 64), 64);
                pool * fa + head > budget - gdn + Qwen4ExpMtpKv::bytes_for(max_ctx)
            };
            let mut rows = 0usize;
            for max_ctx in [8192usize, 17408, 33024] {
                for gdn in [0u64, 1_883_242_496] {
                    for extra in [1_000_000_000u64, 1_500_000_000, 4_000_000_000, 20_000_000_000] {
                        let budget = gdn + extra;
                        let f = dgpu_kv_pool_blocks(&inputs(max_ctx, gdn, budget, kv_plan_per_block_bytes(fa, true, 64)));
                        rows += 1;
                        if f.bound == KvBound::Lower {
                            continue;
                        }
                        assert!(
                            !violates(max_ctx, gdn, budget, f.pool_blocks),
                            "head pool unbudgeted max_ctx={max_ctx} gdn={gdn} budget={budget} pool={} bound={}",
                            f.pool_blocks,
                            f.bound.as_str()
                        );
                    }
                }
            }
            // Negative control: sizing with the trunk bytes only leaves the head pool unbudgeted.
            let neg = dgpu_kv_pool_blocks(&inputs(8192, 0, 1_000_000_000, fa));
            assert_eq!((neg.fill, neg.bound), (508, KvBound::Fill));
            assert!(violates(8192, 0, 1_000_000_000, neg.pool_blocks), "negative control must violate");
            println!("RAN q4e_head_pool_fill_fits rows={rows} neg=1");
        }
        #[cfg(not(feature = "sycl"))]
        println!("RAN q4e_head_pool_fill_fits rows=0 neg=0 (no sycl)");
    }

    #[laiath_test_macros::laiath_test(
        wl="ALL", suite="Pre-Checkin,CI", tier="T1", status="active", needs_gpu="no",
        model="model-agnostic", feature="none", exe="none", api="none",
        judgment="deterministic-assert",
    )]
    #[test]
    fn q4m_offload_rungs_order_and_pins() {
        let r = |rung: u8, cushion: usize, gdn_slots: usize| Q4mKvRung { rung, cushion, gdn_slots };
        assert_eq!(q4m_offload_rungs(None, None), vec![r(0, 2, 8), r(1, 1, 5)]);
        assert_eq!(q4m_offload_rungs(Some(3), None), vec![r(0, 3, 8), r(1, 3, 5)]);
        assert_eq!(q4m_offload_rungs(None, Some(16)), vec![r(0, 2, 16), r(1, 1, 16)]);
        assert_eq!(q4m_offload_rungs(Some(2), Some(8)), vec![r(0, 2, 8)]);
        // call order: (R0, m0), (R1, m0), then the R1 ladder
        let rungs = q4m_offload_rungs(None, None);
        let mut calls: Vec<(u8, usize)> = vec![];
        let e = q4m_offload_pick_rung_mcap(&rungs, 2048, |q, m| {
            calls.push((q.rung, m));
            Err(format!("no fit m={m}"))
        })
        .unwrap_err();
        assert!(e.contains("m=256"), "{e}");
        assert_eq!(
            calls,
            vec![(0, 2048), (1, 2048), (1, 1792), (1, 1536), (1, 1280), (1, 1024), (1, 768), (1, 512), (1, 256)]
        );
        // Ok at (R0, m0): exactly one call
        let mut n_calls = 0usize;
        let got = q4m_offload_pick_rung_mcap(&rungs, 2048, |_, _| {
            n_calls += 1;
            Ok(77)
        });
        assert_eq!(got, Ok((rungs[0], 2048, 77)));
        assert_eq!(n_calls, 1);
        // one rung = pick_mcap over the whole ladder (same result, same calls)
        let one = q4m_offload_rungs(Some(2), Some(8));
        let (mut ca, mut cb) = (vec![], vec![]);
        let f = |m: usize| if m <= 1280 { Ok(m / 2) } else { Err(format!("no fit m={m}")) };
        let a = q4m_offload_pick_rung_mcap(&one, 2048, |_, m| {
            ca.push(m);
            f(m)
        });
        let b = q4m_offload_pick_mcap(&q4m_offload_mcap_candidates(2048), |m| {
            cb.push(m);
            f(m)
        });
        assert_eq!(a.map(|(_, m, n)| (m, n)), b);
        assert_eq!(ca, cb);
    }

    #[laiath_test_macros::laiath_test(
        wl="ALL", suite="Pre-Checkin,CI", tier="T1", status="active", needs_gpu="no",
        model="model-agnostic", feature="none", exe="none", api="none",
        judgment="deterministic-assert",
    )]
    #[test]
    fn q4m_rung_r0_logged_keys() {
        let (vis, res, stage, head, slot, work) =
            (7_928_385_536u64, 3_503_885_824u64, 589_299_712u64, 1_073_741_824u64, 2_301_952u64, 1_171_888_947u64);
        let (n_gdn, elems, k_rows) = (30usize, 548_864usize, 2usize);
        // (fa_pool, mtp_kv, mtp_sub blocks, today's reserve, reserve + mtp_sub, slots)
        let keys = [
            (117_964_800u64, 5_243_008u64, 72usize, 781_844_608u64, 793_641_088u64, 345usize),
            (170_393_600, 7_864_512, 104, 836_894_912, 853_934_272, 319),
            (484_966_400, 23_593_536, 296, 1_167_196_736, 1_215_693_376, 162),
        ];
        let sub = [11_796_480u64, 17_039_360, 48_496_640];
        for (i, (fa, mtp_kv, blocks, today, with_sub, slots)) in keys.into_iter().enumerate() {
            let base = q4m_offload_kv_reserve(fa, n_gdn, 8, elems, mtp_kv, k_rows);
            assert_eq!(base, today);
            let s = q4m_mtp_sub_pool_bytes(blocks, 64, 512, 16_384);
            assert_eq!(s, sub[i]);
            assert_eq!(base + s, with_sub);
            let rungs = q4m_offload_rungs(None, None);
            let got = q4m_offload_pick_rung_mcap(&rungs, 2048, |_, m| {
                assert_eq!(m, 2048);
                q4m_offload_pool_slots(vis, res, stage, with_sub, work, head, slot)
            });
            assert_eq!(got, Ok((rungs[0], 2048, slots)));
        }
        // AR key (mtp_sub 0): exactly today's reserve
        assert_eq!(q4m_offload_kv_reserve(117_964_800, n_gdn, 8, elems, 0, 0), 117_964_800 + 8 * 65_863_680);
    }

    #[laiath_test_macros::laiath_test(
        wl="ALL", suite="Pre-Checkin,CI", tier="T1", status="active", needs_gpu="no",
        model="model-agnostic", feature="none", exe="none", api="none",
        judgment="deterministic-assert",
    )]
    #[test]
    fn q4m_rung_32k_mtp_arithmetic() {
        let (vis, res, stage, head, slot) =
            (7_928_385_536u64, 3_503_885_824u64, 589_299_712u64, 1_073_741_824u64, 2_301_952u64);
        let (n_gdn, elems, mtp_kv, k_rows) = (30usize, 548_864usize, 83_888_128u64, 2usize);
        let r0 = q4m_offload_kv_reserve(1_690_828_800, n_gdn, 8, elems, mtp_kv, k_rows)
            + q4m_mtp_sub_pool_bytes(1032, 64, 512, 16_384);
        let r1 = q4m_offload_kv_reserve(851_968_000, n_gdn, 5, elems, mtp_kv, k_rows)
            + q4m_mtp_sub_pool_bytes(520, 64, 512, 16_384);
        assert_eq!(r0, 2_602_436_608);
        assert_eq!(r1, 1_482_098_688);
        assert_eq!(q4m_offload_pool_slots(vis, res, stage, r0, 0, head, slot).map_err(|_| ()), Err(()));
        assert_eq!(q4m_offload_pool_slots(vis, res, stage, r1, 0, head, slot), Ok(555));
        let work_at = |m: usize| -> u64 {
            match m {
                2048 => 1_235_109_012,
                1792 => 1_108_830_356,
                1536 => 982_551_700,
                1280 => 856_273_044,
                _ => 856_273_044, // below 1280 never probed in this test
            }
        };
        let rungs = q4m_offload_rungs(None, None);
        let mut calls: Vec<(u8, usize, Option<usize>)> = vec![];
        let got = q4m_offload_pick_rung_mcap(&rungs, 2048, |q, m| {
            let kv = if q.rung == 0 { r0 } else { r1 };
            let r = q4m_offload_pool_slots(vis, res, stage, kv, work_at(m), head, slot);
            calls.push((q.rung, m, r.as_ref().ok().copied()));
            r
        });
        assert_eq!(got, Ok((rungs[1], 1536, 128)));
        assert_eq!(
            calls,
            vec![(0, 2048, None), (1, 2048, None), (1, 1792, None), (1, 1536, Some(128))]
        );
        // slots at the failed R1 tries (19, 74)
        let at = |m: usize| q4m_offload_pool_slots(vis, res, stage, r1, work_at(m), head, slot);
        assert!(at(2048).unwrap_err().contains("19 slots"));
        assert!(at(1792).unwrap_err().contains("74 slots"));
    }

    #[laiath_test_macros::laiath_test(
        wl="ALL", suite="Pre-Checkin,CI", tier="T1", status="active", needs_gpu="no",
        model="model-agnostic", feature="none", exe="none", api="none",
        judgment="deterministic-assert",
    )]
    #[test]
    fn q4e_mtp_fits_cases() {
        assert_eq!(q4e_mtp_fits(Some(99), 100), Some(false));
        assert_eq!(q4e_mtp_fits(Some(100), 100), Some(true));
        assert_eq!(q4e_mtp_fits(None, 100), None);
        println!("RAN q4e_mtp_fits cases=3");
    }

    #[laiath_test_macros::laiath_test(
        wl="ALL", suite="Pre-Checkin,CI", tier="T1", status="active", needs_gpu="no",
        model="model-agnostic", feature="none", exe="none", api="none",
        judgment="deterministic-assert",
    )]
    #[test]
    fn q4m_mtp_sub_pool_bytes_per_block() {
        assert_eq!(q4m_mtp_sub_pool_bytes(1, 64, 512, 16_384), 163_840);
        assert_eq!(q4m_mtp_sub_pool_bytes(296, 64, 512, 16_384), 48_496_640);
        assert_eq!(q4m_mtp_sub_pool_bytes(520, 64, 512, 16_384), 85_196_800);
        assert_eq!(q4m_mtp_sub_pool_bytes(0, 64, 512, 16_384), 0);
    }

    #[laiath_test_macros::laiath_test(
        wl="ALL", suite="Pre-Checkin,CI", tier="T1", status="active", needs_gpu="no",
        model="model-agnostic", feature="none", exe="none", api="none",
        judgment="deterministic-assert",
    )]
    #[test]
    fn q4m_offload_gdn_slots_env_wins() {
        assert_eq!(q4m_offload_gdn_slots(Some(9)), 9);
        assert_eq!(q4m_offload_gdn_slots(None), Q4M_OFFLOAD_GDN_SLOTS);
        // three-conversation floor: reserved_live 2 + 3 cached prefixes
        assert!(Q4M_OFFLOAD_GDN_SLOTS >= 5);
    }

    #[laiath_test_macros::laiath_test(
        wl="ALL", suite="Pre-Checkin,CI", tier="T1", status="active", needs_gpu="no",
        model="model-agnostic", feature="none", exe="none", api="none",
        judgment="deterministic-assert",
    )]
    #[test]
    fn q4m_offload_load_refusals() {
        assert_eq!(q4m_offload_load_refusal(true, 1, true), Ok(()));
        assert_eq!(
            q4m_offload_load_refusal(true, 2, true).unwrap_err(),
            "qwen4moe expert offload supports max_concurrent 1 (got 2)"
        );
        assert_eq!(
            q4m_offload_load_refusal(true, 1, false).unwrap_err(),
            "qwen4moe expert offload requires per-row verify MoE (LAIATH_Q4M_VERIFY_PERROW_MOE=0)"
        );
        assert_eq!(q4m_offload_load_refusal(false, 4, false), Ok(()));
    }
}
