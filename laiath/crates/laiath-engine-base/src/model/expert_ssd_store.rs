// Copyright (C) 2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0

//! On-disk SOA-only expert store for the MoE SSD-offload prototype
//! (`docs/features/moe-expert-ssd-offload.md`).
//!
//! **SOA-only, zero AOS.** For every (layer, {gate, up, down}) the packed
//! GGUF AOS bytes for all experts are read from the `WeightCache` mmap
//! *only as a conversion-time source* — they are split into the SAME
//! pre-split SOA planes `write_soa_planes` computes at VRAM-upload time, and
//! only those SOA planes are written to disk. Raw AOS bytes are never
//! persisted and never held in memory beyond the conversion step. A pool
//! miss therefore never re-does the AOS→SOA CPU split — it does a single
//! `pread` of a fixed-size SOA-only record. Any dtype without a SOA-only
//! kernel path returns an explicit "unsupported" error at conversion time
//! (see `append_soa_only`) rather than silently falling back to AOS.
//!
//! Layout: `{dir}/manifest.essd` (geometry tag, gates "already converted") +
//! `{dir}/l{layer:03}_{gate,up,down}.soa` (one file per layer per expert
//! type — "one pool per MoE layer, types stored separately"). No index is
//! needed: `record_offset = header_len + expert_idx * record_len`.
//!
//! Down's dtype (Q4_K/Q5_K/Q6_K/Q8_0) varies per layer, so its SOA plane set
//! varies per layer too — this is why the store keeps one manifest tag field
//! per layer rather than a single global dtype.

use std::fs::File;
use std::io::{Read, Seek, SeekFrom, Write};
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicU64, AtomicBool, Ordering};

use super::disk_backing::{crc32, write_object_atomic};
use super::gguf::GgufFile;
use super::moe_offload_policy::{install_into, legacy_decision, OffloadDecision};
use super::weight_util::tensor_byte_size;
use super::weights::{split_q4k_to_soa, split_q5_1_to_soa, split_q5k_to_soa, split_q6k_to_soa, WeightCache};

const MANIFEST_MAGIC: &[u8; 4] = b"ESSM";
const FILE_MAGIC: &[u8; 4] = b"ESSD";
// Bumped from 1 -> 2 when the on-disk record shape dropped raw AOS bytes
// entirely (SOA-only correction). A store converted under version 1 (which
// held `[AOS][SOA]` per record) MUST be treated as stale and reconverted —
// never misread as the new SOA-only shape.
const FORMAT_VERSION: u32 = 2;

/// Which expert-weight type a `.soa` file holds.
#[derive(Copy, Clone, Debug, PartialEq, Eq)]
pub enum ExpertKind {
    Gate,
    Up,
    Down,
}

impl ExpertKind {
    fn suffix(self) -> &'static str {
        match self {
            ExpertKind::Gate => "gate",
            ExpertKind::Up => "up",
            ExpertKind::Down => "down",
        }
    }
    fn tag(self) -> u8 {
        match self {
            ExpertKind::Gate => 0,
            ExpertKind::Up => 1,
            ExpertKind::Down => 2,
        }
    }
}

fn file_path(dir: &Path, layer: usize, kind: ExpertKind) -> PathBuf {
    dir.join(format!("l{:03}_{}.soa", layer, kind.suffix()))
}

fn manifest_path(dir: &Path) -> PathBuf {
    dir.join("manifest.essd")
}

/// Per-layer geometry the manifest tag is derived from. Any change here
/// invalidates a previously-converted store (forces reconversion) rather
/// than risking a stale-layout read.
struct LayerGeometry {
    gate_bytes: usize,
    up_bytes: usize,
    down_bytes: usize,
    down_dtype: u32,
}

/// Resolve the GGUF tensor name for a given routed-expert kind, per model
/// architecture. Gemma4 fuses gate+up into a single `ffn_gate_up_exps`
/// tensor and ships no separate `ffn_up_exps` tensor at all — `Up` resolves
/// to `None` by design (not a missing-tensor error) for that arch. All other
/// architectures (e.g. Qwen) keep the existing 3-separate-tensor layout.
fn kind_tensor_name(gguf: &GgufFile, layer: usize, kind: ExpertKind) -> Option<String> {
    let arch = gguf.get_str("general.architecture").unwrap_or("");
    if arch == "gemma4" {
        match kind {
            ExpertKind::Gate => Some(format!("blk.{layer}.ffn_gate_up_exps.weight")),
            ExpertKind::Up => None,
            ExpertKind::Down => Some(format!("blk.{layer}.ffn_down_exps.weight")),
        }
    } else {
        Some(format!("blk.{layer}.ffn_{}_exps.weight", kind.suffix()))
    }
}

fn layer_geometry(gguf: &GgufFile, layer: usize, n_experts: usize) -> Option<LayerGeometry> {
    let per_expert = |kind: ExpertKind| -> Option<(usize, u32)> {
        let name = kind_tensor_name(gguf, layer, kind)?;
        let idx = *gguf.tensor_map.get(name.as_str())?;
        let info = &gguf.tensors[idx];
        Some((tensor_byte_size(info) / n_experts.max(1), info.dtype))
    };
    let (gate_bytes, _) = per_expert(ExpertKind::Gate)?;
    // Up is genuinely absent (by design) for Gemma4 — `kind_tensor_name`
    // returning `None` must not abort the whole layer's geometry lookup, so
    // it's handled separately from Gate/Down (whose tensor must exist).
    let up_bytes = match kind_tensor_name(gguf, layer, ExpertKind::Up) {
        None => 0, // Gemma4: no separate Up tensor (fused into Gate).
        Some(_) => per_expert(ExpertKind::Up)?.0,
    };
    let (down_bytes, down_dtype) = per_expert(ExpertKind::Down)?;
    Some(LayerGeometry { gate_bytes, up_bytes, down_bytes, down_dtype })
}

/// `ExpertKind::Down`'s dtype tag for Q5_1 (see `append_soa_only`'s `7 =>`
/// arm). `Gemma4SlotPool` (`expert_slot_pool.rs`) is Q5_1-only — any layer
/// whose down-experts aren't Q5_1 (e.g. layer 29's Q8_0 in the UD-Q4_K_M
/// quant) has no slot arena there and must stay fully resident instead of
/// being skip-loaded for SSD-offload.
const DOWN_DTYPE_Q5_1: u32 = 7;

/// True if `layer`'s routed down-experts are Q5_1 (poolable by
/// `Gemma4SlotPool`). Non-Gemma4 archs (Qwen) don't use the slot pool at all,
/// so callers should only consult this for `general.architecture == "gemma4"`.
/// Defaults to `false` (i.e. "don't skip-load / treat as non-poolable") if
/// the down tensor can't be resolved, so an unexpected GGUF shape fails safe
/// toward "keep it resident" rather than silently mis-routing to a
/// non-existent pool slot.
pub(crate) fn layer_down_dtype_is_poolable(gguf: &GgufFile, layer: usize) -> bool {
    let name = match kind_tensor_name(gguf, layer, ExpertKind::Down) {
        Some(n) => n,
        None => return false,
    };
    match gguf.tensor_map.get(name.as_str()) {
        Some(&idx) => gguf.tensors[idx].dtype == DOWN_DTYPE_Q5_1,
        None => false,
    }
}

/// FNV-1a geometry tag over every layer's per-expert byte sizes + down dtype.
/// Mirrors `disk_backing::ModelTag::from_geometry`'s "cheap first gate"
/// design, sized for this store's own fields (not KV/GDN geometry).
fn geometry_tag(gguf: &GgufFile, n_layers: usize, n_experts: usize) -> [u8; 32] {
    let mut bytes = [0u8; 32];
    for chunk in 0..4u64 {
        let mut h: u64 = 0xcbf29ce484222325 ^ chunk.wrapping_mul(0x100000001b3);
        let fnv = |h: &mut u64, b: u8| {
            *h ^= b as u64;
            *h = h.wrapping_mul(0x100000001b3);
        };
        let fnv_u64 = |h: &mut u64, v: u64| {
            for k in 0..8 {
                fnv(h, ((v >> (k * 8)) & 0xff) as u8);
            }
        };
        fnv_u64(&mut h, n_layers as u64);
        fnv_u64(&mut h, n_experts as u64);
        for layer in 0..n_layers {
            if let Some(g) = layer_geometry(gguf, layer, n_experts) {
                fnv_u64(&mut h, g.gate_bytes as u64);
                fnv_u64(&mut h, g.up_bytes as u64);
                fnv_u64(&mut h, g.down_bytes as u64);
                fnv_u64(&mut h, g.down_dtype as u64);
            }
        }
        bytes[(chunk as usize) * 8..(chunk as usize) * 8 + 8].copy_from_slice(&h.to_le_bytes());
    }
    bytes
}

fn write_manifest(dir: &Path, tag: &[u8; 32], n_layers: usize) -> std::io::Result<()> {
    let mut out = Vec::with_capacity(4 + 4 + 32 + 8);
    out.extend_from_slice(MANIFEST_MAGIC);
    out.extend_from_slice(&FORMAT_VERSION.to_le_bytes());
    out.extend_from_slice(tag);
    out.extend_from_slice(&(n_layers as u64).to_le_bytes());
    write_object_atomic(&manifest_path(dir), &out, 0)
}

/// Returns `Some(true)` if an existing manifest matches `tag`/`n_layers`
/// (conversion can be skipped), `Some(false)` if it exists but is stale, and
/// `None` if no manifest is present yet.
fn manifest_matches(dir: &Path, tag: &[u8; 32], n_layers: usize) -> Option<bool> {
    let mut f = File::open(manifest_path(dir)).ok()?;
    let mut buf = Vec::new();
    f.read_to_end(&mut buf).ok()?;
    if buf.len() < 4 + 4 + 32 + 8 {
        return Some(false);
    }
    if &buf[0..4] != MANIFEST_MAGIC {
        return Some(false);
    }
    let version = u32::from_le_bytes(buf[4..8].try_into().unwrap());
    let stored_tag = &buf[8..40];
    let stored_n_layers = u64::from_le_bytes(buf[40..48].try_into().unwrap());
    Some(version == FORMAT_VERSION && stored_tag == tag && stored_n_layers == n_layers as u64)
}

/// Split `aos` (raw packed K-quant bytes for one expert — used only as the
/// conversion-time source, never itself written to `out`) into its SOA
/// planes, in the exact plane order `ExpertCache::write_soa_planes` uses,
/// and append ONLY those planes to `out`. Returns the record length (sum of
/// plane lengths). Every dtype without a SOA-only kernel path returns an
/// explicit unsupported error instead of falling back to AOS — see the
/// `other` arm below.
fn append_soa_only(out: &mut Vec<u8>, aos: &[u8], dtype: u32, layer: usize) -> Result<usize, anyhow::Error> {
    let start = out.len();
    match dtype {
        12 => {
            let (d, dmin, sc, qs) = split_q4k_to_soa(aos);
            out.extend_from_slice(&d);
            out.extend_from_slice(&dmin);
            out.extend_from_slice(&sc);
            out.extend_from_slice(&qs);
        }
        13 => {
            let (d, dmin, sc, qh, qs) = split_q5k_to_soa(aos);
            out.extend_from_slice(&d);
            out.extend_from_slice(&dmin);
            out.extend_from_slice(&sc);
            out.extend_from_slice(&qh);
            out.extend_from_slice(&qs);
        }
        14 => {
            let (ql, qh, sc, d) = split_q6k_to_soa(aos);
            out.extend_from_slice(&ql);
            out.extend_from_slice(&qh);
            out.extend_from_slice(&sc);
            out.extend_from_slice(&d);
        }
        7 => {
            let (d, m, qh, qs) = split_q5_1_to_soa(aos);
            out.extend_from_slice(&d);
            out.extend_from_slice(&m);
            out.extend_from_slice(&qh);
            out.extend_from_slice(&qs);
        }
        8 => {
            const Q8_BLOCK: usize = 34;
            let n_blocks = aos.len() / Q8_BLOCK;
            let mut scales = Vec::with_capacity(n_blocks * 2);
            let mut values = Vec::with_capacity(n_blocks * 32);
            for blk in 0..n_blocks {
                let src = &aos[blk * Q8_BLOCK..(blk + 1) * Q8_BLOCK];
                scales.extend_from_slice(&src[0..2]);
                values.extend_from_slice(&src[2..34]);
            }
            out.extend_from_slice(&scales);
            out.extend_from_slice(&values);
        }
        23 => {
            // IQ4_XS (136 B / 256 values) has no SOA form; the resident Qwen4
            // IQ4_XS kernels read AOS (forward/qwen4moe_moe.rs), so the record
            // is the expert's AOS bytes verbatim.
            out.extend_from_slice(aos);
        }
        other => {
            return Err(anyhow::anyhow!(
                "expert_ssd_store: unsupported dtype {other} on layer {layer}"
            ));
        }
    }
    Ok(out.len() - start)
}

/// Header fields of a `.soa` file, as needed to compute a record's byte
/// offset and validate a read (`HostSoaPool`'s reader, Section C). No
/// `aos_len` field — records are SOA-planes-only, there is no AOS prefix to
/// skip over.
#[derive(Copy, Clone, Debug)]
pub struct SoaFileHeader {
    pub layer: u32,
    pub kind_tag: u8,
    pub dtype: u32,
    pub n_experts: u32,
    pub record_len: u32,
}

pub const SOA_FILE_HEADER_LEN: usize = 4 + 4 + 4 + 1 + 4 + 4 + 4 + 4;

fn read_header(f: &mut File) -> Result<SoaFileHeader, anyhow::Error> {
    let mut buf = [0u8; SOA_FILE_HEADER_LEN];
    f.seek(SeekFrom::Start(0))?;
    f.read_exact(&mut buf)?;
    if &buf[0..4] != FILE_MAGIC {
        return Err(anyhow::anyhow!("expert_ssd_store: bad file magic"));
    }
    let version = u32::from_le_bytes(buf[4..8].try_into().unwrap());
    if version != FORMAT_VERSION {
        return Err(anyhow::anyhow!("expert_ssd_store: bad version {version}"));
    }
    let layer = u32::from_le_bytes(buf[8..12].try_into().unwrap());
    let kind_tag = buf[12];
    let dtype = u32::from_le_bytes(buf[13..17].try_into().unwrap());
    let n_experts = u32::from_le_bytes(buf[17..21].try_into().unwrap());
    let record_len = u32::from_le_bytes(buf[21..25].try_into().unwrap());
    Ok(SoaFileHeader { layer, kind_tag, dtype, n_experts, record_len })
}

static RESOLVED: std::sync::OnceLock<OffloadDecision> = std::sync::OnceLock::new();

/// Today's env semantics (`== "1"` each) for processes that never install a
/// decision. Reads env directly; must not call the getters below (reentrant
/// `OnceLock` init).
fn legacy_env_decision() -> OffloadDecision {
    let var = |k: &str| std::env::var(k).ok();
    legacy_decision(
        var("LAIATH_MOE_SSD_ENABLE").as_deref(),
        var("LAIATH_SMOE_ENABLE").as_deref(),
        var("LAIATH_SMOE_PREFILL_ARENA").as_deref(),
    )
}

/// The process-wide offload decision (installed by the engine, else legacy env).
pub(crate) fn resolved_offload() -> &'static OffloadDecision {
    RESOLVED.get_or_init(legacy_env_decision)
}

/// Last published copy of each request-end counter line of the streaming tiered pool, by stream key
/// (`tiers`, `paging`, `hot`, `cpu`, `bubble`). The metrics scrape reads only this store, never the pool.
static STREAM_LINES: std::sync::Mutex<std::collections::BTreeMap<&'static str, String>> =
    std::sync::Mutex::new(std::collections::BTreeMap::new());

/// Store `line`, the exact string printed to stderr, as the latest one for `key`.
pub(crate) fn publish_stream_line(key: &'static str, line: &str) {
    STREAM_LINES.lock().unwrap_or_else(|e| e.into_inner()).insert(key, line.to_string());
}

/// The `k=v` tokens of a counter line as a JSON object; other tokens (bracket tag, line name) are ignored.
/// All digits -> u64, a decimal -> f64, a comma list of all-digit items -> array of u64, anything else -> string.
pub(crate) fn parse_kv_line(line: &str) -> serde_json::Value {
    let digits = |s: &str| !s.is_empty() && s.bytes().all(|b| b.is_ascii_digit());
    let value = |s: &str| -> serde_json::Value {
        if digits(s) {
            if let Ok(n) = s.parse::<u64>() {
                return n.into();
            }
        }
        let unsigned = s.strip_prefix('-').unwrap_or(s);
        if unsigned.split_once('.').is_some_and(|(a, b)| digits(a) && digits(b)) {
            if let Ok(f) = s.parse::<f64>() {
                return f.into();
            }
        }
        if s.contains(',') {
            if let Ok(items) = s.split(',').map(str::parse::<u64>).collect::<Result<Vec<_>, _>>() {
                if s.split(',').all(digits) {
                    return items.into();
                }
            }
        }
        s.into()
    };
    let map: serde_json::Map<String, serde_json::Value> = line
        .split_whitespace()
        .filter_map(|tok| tok.split_once('='))
        .map(|(k, v)| (k.to_string(), value(v)))
        .collect();
    map.into()
}

/// `moe_offload` metrics object for the installed decision (engine-side; see
/// `moe_offload_policy::offload_metrics_json`), plus the published counter lines under `stream`.
pub fn resolved_offload_metrics_json() -> serde_json::Value {
    let mut v = super::moe_offload_policy::offload_metrics_json(resolved_offload());
    for (key, line) in STREAM_LINES.lock().unwrap_or_else(|e| e.into_inner()).iter() {
        v["stream"][*key] = parse_kv_line(line);
    }
    if table_active() {
        // 10-16 WP-S: table-mode substitution counters (folded in at `table_maintain`).
        v["smoe_subs"] = TABLE_SMOE_SUBS.load(std::sync::atomic::Ordering::Relaxed).into();
        v["host_demand"] = TABLE_HOST_DEMAND.load(std::sync::atomic::Ordering::Relaxed).into();
        // 10-18 plan §3.8: prefetch counters (folded at the request end, after a side-queue drain).
        let c = |i: usize| TABLE_PF[i].load(std::sync::atomic::Ordering::Relaxed);
        let d = super::expert_prefetch::drain_stats();
        v["prefetch"] = serde_json::json!({
            "enabled": TABLE_PF_ENABLED.load(std::sync::atomic::Ordering::Relaxed),
            "issued": c(0), "useful": c(1), "late": c(2), "wasted": c(3), "bytes": c(4),
            "skipped": TABLE_PF_SKIPPED.load(std::sync::atomic::Ordering::Relaxed),
            "drain_n": d.n, "drain_us_max": d.us_max, "drain_timeouts": d.timeouts,
        });
    }
    if let Some(n) = offload_smoe_subs(
        resolved_offload().offload,
        table_active(),
        TABLE_SMOE_SUBS.load(std::sync::atomic::Ordering::Relaxed),
        LEGACY_SMOE_SUBS.load(std::sync::atomic::Ordering::Relaxed),
    ) {
        v["smoe_subs"] = n.into();
    }
    v["decode_read_bytes"] = DECODE_READ_BYTES.load(std::sync::atomic::Ordering::Relaxed).into();
    v["prefill_read_bytes"] = PREFILL_READ_BYTES.load(std::sync::atomic::Ordering::Relaxed).into();
    v
}

/// Which `smoe_subs` value `moe_offload` metrics report: table mode its folded counter,
/// legacy (host-pool) mode the legacy counter when offload is enabled, else none.
fn offload_smoe_subs(enabled: bool, table_active: bool, table_subs: u64, legacy_subs: u64) -> Option<u64> {
    if table_active {
        Some(table_subs)
    } else if enabled {
        Some(legacy_subs)
    } else {
        None
    }
}

static LEGACY_SMOE_SUBS: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);

/// Count one legacy (host-pool) substitution for `moe_offload.smoe_subs`.
#[cfg(feature = "sycl")]
pub(crate) fn add_legacy_smoe_sub() {
    LEGACY_SMOE_SUBS.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
}

#[cfg(all(test, feature = "sycl"))]
pub(crate) fn legacy_smoe_subs_total() -> u64 {
    LEGACY_SMOE_SUBS.load(std::sync::atomic::Ordering::Relaxed)
}

static TABLE_PF_ENABLED: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);
/// issued, useful, late, wasted, bytes
static TABLE_PF: [std::sync::atomic::AtomicU64; 5] = [
    std::sync::atomic::AtomicU64::new(0), std::sync::atomic::AtomicU64::new(0), std::sync::atomic::AtomicU64::new(0),
    std::sync::atomic::AtomicU64::new(0), std::sync::atomic::AtomicU64::new(0),
];

static TABLE_PF_SKIPPED: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);

/// Publish the cumulative stage-skip count (job FIFO full) for `moe_offload.prefetch.skipped`.
pub fn set_table_prefetch_skipped(n: u64) {
    TABLE_PF_SKIPPED.store(n, std::sync::atomic::Ordering::Relaxed);
}

/// Publish whether the table prefetch overlay is live (`moe_offload.prefetch.enabled`).
pub fn set_table_prefetch_enabled(on: bool) {
    TABLE_PF_ENABLED.store(on, std::sync::atomic::Ordering::Relaxed);
}

/// Add request-end prefetch deltas (`[issued, useful, late, wasted]`, `bytes`) to the process-wide metrics counters.
pub fn add_table_prefetch_counts(d: [u64; 4], bytes: u64) {
    for (i, v) in d.iter().chain(std::iter::once(&bytes)).enumerate() {
        TABLE_PF[i].fetch_add(*v, std::sync::atomic::Ordering::Relaxed);
    }
}

static TABLE_SMOE_SUBS: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
static TABLE_HOST_DEMAND: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);

/// Add table-mode substitution deltas to the process-wide metrics counters.
pub fn add_table_smoe_counts(subs: u64, host_demand: u64) {
    TABLE_SMOE_SUBS.fetch_add(subs, std::sync::atomic::Ordering::Relaxed);
    TABLE_HOST_DEMAND.fetch_add(host_demand, std::sync::atomic::Ordering::Relaxed);
}

/// Install the engine's resolved decision; Err if a different one is already
/// in place. Must run before any getter is read.
pub fn install_offload_decision(d: OffloadDecision) -> anyhow::Result<()> {
    install_into(&RESOLVED, d)
}

/// Offload on/off. Engine-installed decision (`LAIATH_MOE_SSD_ENABLE`
/// "1" -> on, anything else off, resolved by `moe_offload_policy`); with no install, `=1` turns the
/// whole feature on and anything else leaves today's mmap-only behavior
/// byte-identical (no conversion, no `HostSoaPool`).
pub fn moe_ssd_enabled() -> bool {
    moe_ssd_predicate(resolved_offload().offload, mc5_offload_enabled())
}

/// Pure body of `moe_ssd_enabled`: MiniCPM5 expert offload (own slot-pool arm inside
/// `moe_forward_minicpm5`) masks the generic streaming dispatch (RT-37).
pub(crate) fn moe_ssd_predicate(offload: bool, mc5: bool) -> bool {
    offload && !mc5
}

/// MiniCPM5 expert-offload flag (S1 quality WP3). Set once at engine start / bench start.
static MC5_OFFLOAD: std::sync::OnceLock<bool> = std::sync::OnceLock::new();

/// Shared reader: never initialises the cell, so an early read does not latch `false` (RT-49).
pub(crate) fn flag_get(cell: &std::sync::OnceLock<bool>) -> bool {
    cell.get().copied().unwrap_or(false)
}

/// Set-once install: Ok on first set or an equal value, Err on a conflicting value.
pub(crate) fn install_flag_into(cell: &std::sync::OnceLock<bool>, v: bool) -> anyhow::Result<()> {
    if cell.set(v).is_ok() {
        return Ok(());
    }
    let cur = flag_get(cell);
    if cur == v {
        Ok(())
    } else {
        anyhow::bail!("MiniCPM5 offload flag already installed as {cur}, cannot install {v}")
    }
}

/// The generic offload decision seen by every `resolved_offload()` reader: all-off under
/// MiniCPM5 offload (RT-45), unchanged otherwise.
pub(crate) fn generic_decision_under_mc5(d: OffloadDecision, mc5: bool) -> OffloadDecision {
    if mc5 { legacy_decision(None, None, None) } else { d }
}

/// Install MiniCPM5 offload. `true` first installs the all-off generic decision (Ok on an equal
/// value, Err on a conflicting one), then sets the flag.
pub fn install_mc5_offload(on: bool) -> anyhow::Result<()> {
    if on {
        // Input value is irrelevant: `mc5 = true` yields the all-off decision.
        install_offload_decision(generic_decision_under_mc5(legacy_decision(None, None, None), true))?;
    }
    install_flag_into(&MC5_OFFLOAD, on)
}

pub fn mc5_offload_enabled() -> bool {
    flag_get(&MC5_OFFLOAD)
}

/// Fraction of each layer's expert footprint the host `HostSoaPool` keeps
/// resident (Section C). Default 0.6, per the user's tentative 60% pool size.
pub fn moe_ssd_pool_fraction() -> f64 {
    static FRACTION: std::sync::OnceLock<f64> = std::sync::OnceLock::new();
    *FRACTION.get_or_init(|| {
        std::env::var("LAIATH_MOE_SSD_POOL_FRACTION")
            .ok()
            .and_then(|v| v.parse().ok())
            .unwrap_or(0.6)
    })
}

/// Pure parse of `LAIATH_MOE_DGPU_TIERS`: anything but "0" (or unset) enables the
/// dGPU 3-tier pool (task 10-08-dgpu-smoe-3tier, plan §3.11).
fn parse_dgpu_tiers(v: Option<&str>) -> bool {
    v != Some("0")
}

/// Default host tier size in MiB for every arch but qwen4exp.
pub const HOST_TIER_MB_DEFAULT: usize = 8192;
/// Default host tier size in MiB for qwen4exp: full host coverage (S1-perf WP4 twin profiling/twin:
/// ssd_reads 319955 -> 23962, host_drops -> 0):
/// (24576 - 14745) + STG 32 = 9863 slots x the 4096-padded slot 1511424 B = 14216.6 MiB -> 14217. The earlier
/// 14208 used the unpadded 1510400 B and gave 9857 slots, so coverage_full = 0 (debug-graph-3 exp-2).
pub const HOST_TIER_MB_DEFAULT_QWEN4EXP: usize = 14217;

/// Pure parse of `LAIATH_MOE_HOST_TIER_MB` (unparsable -> `default_mb`).
fn parse_host_tier_mb(v: Option<&str>, default_mb: usize) -> usize {
    v.and_then(|s| s.trim().parse().ok()).unwrap_or(default_mb)
}

/// Pure parse of `LAIATH_MOE_PREFILL_FROM_TIERS`: anything but "0" enables it.
fn parse_prefill_from_tiers(v: Option<&str>) -> bool {
    v != Some("0")
}

/// `LAIATH_MOE_DGPU_TIERS=0` disables the dGPU 3-tier path (A/B + rollback).
pub fn dgpu_tiers_enabled() -> bool {
    static FLAG: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *FLAG.get_or_init(|| parse_dgpu_tiers(std::env::var("LAIATH_MOE_DGPU_TIERS").ok().as_deref()))
}

/// Requested pinned host tier size in MiB (`LAIATH_MOE_HOST_TIER_MB`, default 8192; 14217 for qwen4exp).
pub fn moe_host_tier_mb_for(qwen4exp: bool) -> usize {
    let default_mb = if qwen4exp { HOST_TIER_MB_DEFAULT_QWEN4EXP } else { HOST_TIER_MB_DEFAULT };
    parse_host_tier_mb(std::env::var("LAIATH_MOE_HOST_TIER_MB").ok().as_deref(), default_mb)
}

/// `LAIATH_MOE_PREFILL_FROM_TIERS=0` keeps tiered decode but SSD-only prefill (WP5).
pub fn prefill_from_tiers_enabled() -> bool {
    static FLAG: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *FLAG.get_or_init(|| {
        parse_prefill_from_tiers(std::env::var("LAIATH_MOE_PREFILL_FROM_TIERS").ok().as_deref())
    })
}

/// `LAIATH_MOE_KV_BONUS_MB` (default 1024): KV bonus above resident-equivalent (plan 10-10 §3.2).
pub fn moe_kv_bonus_mb() -> u64 {
    static V: std::sync::OnceLock<u64> = std::sync::OnceLock::new();
    *V.get_or_init(|| super::expert_tiers::parse_moe_kv_bonus_mb(std::env::var("LAIATH_MOE_KV_BONUS_MB").ok().as_deref()))
}

/// `LAIATH_MOE_DEVICE_GATHER=0` -> host image assembly (default on).
pub fn device_gather_enabled() -> bool {
    static V: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *V.get_or_init(|| super::expert_tiers::parse_flag_default_on(std::env::var("LAIATH_MOE_DEVICE_GATHER").ok().as_deref()))
}

/// `LAIATH_MOE_PREFILL_STAGING_SLOTS` (default 128; 0 = all zero-copy).
pub fn prefill_staging_slots() -> usize {
    static V: std::sync::OnceLock<usize> = std::sync::OnceLock::new();
    *V.get_or_init(|| super::expert_tiers::parse_prefill_staging_slots(std::env::var("LAIATH_MOE_PREFILL_STAGING_SLOTS").ok().as_deref()))
}

/// `LAIATH_MOE_SLOT_TABLE=0` -> per-layer host path (default on).
pub fn slot_table_enabled() -> bool {
    static V: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *V.get_or_init(|| super::expert_tiers::parse_flag_default_on(std::env::var("LAIATH_MOE_SLOT_TABLE").ok().as_deref()))
}

/// `LAIATH_MOE_TABLE_PREFETCH`: dGPU table-mode next-layer expert prefetch (task `10-18-dgpu-prefetch`, DA-6).
/// Unset -> `expert_prefetch::TABLE_PREFETCH_DEFAULT`, "0" -> off, anything else -> on.
pub fn table_prefetch_enabled() -> bool {
    static V: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *V.get_or_init(|| super::expert_prefetch::parse_table_prefetch(std::env::var("LAIATH_MOE_TABLE_PREFETCH").ok().as_deref()))
}

/// `source=` of the table prefetch init line: `env` when `LAIATH_MOE_TABLE_PREFETCH` is set (incl. via `--moe-prefetch`).
pub fn table_prefetch_source() -> &'static str {
    if std::env::var_os("LAIATH_MOE_TABLE_PREFETCH").is_some() { "env" } else { "default" }
}

/// `LAIATH_MOE_PREFETCH_PROBE=1`: diagnostic WP-0 probe of the table-path next-layer predictor (default off;
/// syncs per streamed layer, so accuracy legs only). Task `10-18-dgpu-prefetch` plan §4.1.
pub fn table_prefetch_probe() -> bool {
    static V: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *V.get_or_init(|| laiath_diag::diag_env!("LAIATH_MOE_PREFETCH_PROBE").ok().as_deref() == Some("1"))
}

/// `LAIATH_MOE_PF_DIAG=1`: per-request prefetch worker-counter line (default off; plan §17.4 WP-P1).
pub fn table_pf_diag() -> bool {
    static V: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *V.get_or_init(|| super::expert_prefetch::parse_pf_diag(laiath_diag::diag_env!("LAIATH_MOE_PF_DIAG").ok().as_deref()))
}

/// `LAIATH_MOE_PF_ABLATE` (default none) and the unknown value it was set to, if any (plan §17.4 WP-P1).
pub fn table_pf_ablate() -> (super::expert_prefetch::PfAblate, Option<String>) {
    static V: std::sync::OnceLock<(super::expert_prefetch::PfAblate, Option<String>)> = std::sync::OnceLock::new();
    V.get_or_init(|| super::expert_prefetch::parse_pf_ablate(laiath_diag::diag_env!("LAIATH_MOE_PF_ABLATE").ok().as_deref())).clone()
}

/// `LAIATH_MOE_TABLE_PROMOTE_MAX` (default 32).
pub fn table_promote_max() -> usize {
    static V: std::sync::OnceLock<usize> = std::sync::OnceLock::new();
    *V.get_or_init(|| super::expert_tiers::parse_table_promote_max(std::env::var("LAIATH_MOE_TABLE_PROMOTE_MAX").ok().as_deref()))
}

/// `LAIATH_MOE_TABLE_MAINT_EVERY`; unset, 0 or non-numeric = `default`
/// (`expert_tiers::table_maint_default`).
pub fn table_maint_every(default: usize) -> usize {
    super::expert_tiers::parse_table_maint_every(std::env::var("LAIATH_MOE_TABLE_MAINT_EVERY").ok().as_deref(), default)
}

/// `LAIATH_MOE_TABLE_SEED_MAX` (default 4096; 0 = no prefill-heat seeding of the device table).
pub fn table_seed_max() -> usize {
    static V: std::sync::OnceLock<usize> = std::sync::OnceLock::new();
    *V.get_or_init(|| super::expert_tiers::parse_table_seed_max(std::env::var("LAIATH_MOE_TABLE_SEED_MAX").ok().as_deref()))
}

fn env_nonempty(name: &str) -> Option<String> {
    std::env::var(name).ok().filter(|s| !s.is_empty())
}

/// `LAIATH_MOE_TABLE_PROFILE`: table boot placement profile file (unset or empty = none).
pub fn table_profile_path() -> Option<&'static str> {
    static V: std::sync::OnceLock<Option<String>> = std::sync::OnceLock::new();
    V.get_or_init(|| env_nonempty("LAIATH_MOE_TABLE_PROFILE")).as_deref()
}

/// Never load and save one file in one boot: `(None, true)` when both name the same file (equal
/// strings, or both exist and canonicalize equal), else `(save, false)`.
pub fn profile_save_path_of<'a>(load: Option<&'a str>, save: Option<&'a str>) -> (Option<&'a str>, bool) {
    if let (Some(l), Some(s)) = (load, save) {
        let same = l == s
            || match (std::fs::canonicalize(l), std::fs::canonicalize(s)) {
                (Ok(a), Ok(b)) => a == b,
                _ => false,
            };
        if same {
            return (None, true);
        }
    }
    (save, false)
}

/// `LAIATH_MOE_TABLE_PROFILE_SAVE`: write the table decode-hit profile at request end (disabled when it
/// names the same file as `LAIATH_MOE_TABLE_PROFILE`).
pub fn table_profile_save_path() -> Option<&'static str> {
    static V: std::sync::OnceLock<Option<String>> = std::sync::OnceLock::new();
    V.get_or_init(|| {
        let save = env_nonempty("LAIATH_MOE_TABLE_PROFILE_SAVE");
        let (p, disabled) = profile_save_path_of(table_profile_path(), save.as_deref());
        if disabled {
            eprintln!("[moe_tiers] table profile save disabled: same path as LAIATH_MOE_TABLE_PROFILE");
        }
        p.map(str::to_owned)
    })
    .as_deref()
}

/// `LAIATH_MOE_CPU_EXPERTS` (task `10-20-smoe-cpu-expert-impl`, plan §3.3) and the unknown value it was set to, if any.
pub fn cpu_experts_gate() -> (super::cpu_expert::CpuGate, Option<String>) {
    static V: std::sync::OnceLock<(super::cpu_expert::CpuGate, Option<String>)> = std::sync::OnceLock::new();
    V.get_or_init(|| super::cpu_expert::parse_gate(std::env::var("LAIATH_MOE_CPU_EXPERTS").ok().as_deref())).clone()
}

/// `source=` of the CPU-expert init line: `env` when `LAIATH_MOE_CPU_EXPERTS` is set (incl. via `--moe-cpu-experts`).
pub fn cpu_experts_source() -> &'static str {
    if std::env::var_os("LAIATH_MOE_CPU_EXPERTS").is_some() { "env" } else { "default" }
}

/// `LAIATH_MOE_CPU_EXPERTS_NUMERICS` (`int8` default | `f32`) and the unknown value it was set to, if any.
pub fn cpu_experts_numerics() -> (super::cpu_expert::CpuNumerics, Option<String>) {
    static V: std::sync::OnceLock<(super::cpu_expert::CpuNumerics, Option<String>)> = std::sync::OnceLock::new();
    V.get_or_init(|| super::cpu_expert::parse_numerics(std::env::var("LAIATH_MOE_CPU_EXPERTS_NUMERICS").ok().as_deref())).clone()
}

/// `LAIATH_MOE_CPU_EXPERTS_CPUS` worker CPU list: `Ok(None)` = auto selection, `Err(value)` = malformed.
pub fn cpu_experts_cpus() -> Result<Option<Vec<usize>>, String> {
    static V: std::sync::OnceLock<Result<Option<Vec<usize>>, String>> = std::sync::OnceLock::new();
    V.get_or_init(|| super::cpu_expert::parse_cpu_list(std::env::var("LAIATH_MOE_CPU_EXPERTS_CPUS").ok().as_deref())).clone()
}

/// `LAIATH_MOE_CPU_EXPERTS_PROMOTE_AFTER` (2..=64; unset or `0` = off) and the offending value, if any.
pub fn cpu_experts_promote_after() -> (Option<u16>, Option<String>) {
    static V: std::sync::OnceLock<(Option<u16>, Option<String>)> = std::sync::OnceLock::new();
    V.get_or_init(|| super::cpu_expert::parse_promote_after(std::env::var("LAIATH_MOE_CPU_EXPERTS_PROMOTE_AFTER").ok().as_deref())).clone()
}

/// `LAIATH_MOE_CPU_EXPERTS_DIAG` (`none` default | `sync` | `nodrain` | `verify`) and the unknown value, if any.
pub fn cpu_experts_diag() -> (super::cpu_expert::CpuDiag, Option<String>) {
    static V: std::sync::OnceLock<(super::cpu_expert::CpuDiag, Option<String>)> = std::sync::OnceLock::new();
    V.get_or_init(|| super::cpu_expert::parse_diag(laiath_diag::diag_env!("LAIATH_MOE_CPU_EXPERTS_DIAG").ok().as_deref())).clone()
}

/// Process-wide "dGPU 3-tier pool is active" flag (task 10-08-dgpu-smoe-3tier).
/// Set once by `ModelWeights::init_decode_ssd_pool_tiered`; read lock-free by
/// `moe_qwen.rs` (copy barrier, prefetch gate). Always false on iGPU.
static DGPU_TIERS_ACTIVE: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);

pub fn dgpu_tiers_active() -> bool {
    DGPU_TIERS_ACTIVE.load(std::sync::atomic::Ordering::Acquire)
}

pub fn set_dgpu_tiers_active() {
    DGPU_TIERS_ACTIVE.store(true, std::sync::atomic::Ordering::Release);
}

/// Process-wide "device-resident expert table is active" flag (task 10-10-dgpu-smoe-perf, plan §3.4).
/// Set by `ModelWeights::init_decode_ssd_pool_tiered` only after the table init fill succeeded;
/// read lock-free by `moe_qwen.rs` (table branch) and `weights.rs` (warm-start / ExpertCache skip).
/// Implies `dgpu_tiers_active()`; always false on iGPU.
static TABLE_ACTIVE: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);

pub fn table_active() -> bool {
    TABLE_ACTIVE.load(std::sync::atomic::Ordering::Acquire)
}

pub fn set_table_active() {
    TABLE_ACTIVE.store(true, std::sync::atomic::Ordering::Release);
}

/// dGPU 3-tier (Linux): `open_combined` opens the store with `O_DIRECT`, like `FILE_FLAG_NO_BUFFERING`
/// on Windows. Buffered reads of the ~20 GB store churn the page cache at the host memory limit during a
/// cold prefill, and the kernel's reclaim then backs the pinned host tier's TT buffer objects up to swap
/// (xe `ttm_pool_restore_commit`/`shmem_swapin_folio`; decode fell to 0.3 tok/s and a copy-engine job
/// timed out on the B70, task 10-08-dgpu-smoe-3tier F-TTM). Set before the tiered pool opens its files.
static STORE_DIRECT_IO: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);

pub fn set_store_direct_io(on: bool) {
    STORE_DIRECT_IO.store(on, std::sync::atomic::Ordering::Release);
}

#[cfg(all(target_os = "linux", target_arch = "x86_64"))]
thread_local! {
    /// Page-aligned bounce buffer for `O_DIRECT` reads into non-pinnable destinations.
    static DIRECT_BOUNCE: std::cell::RefCell<Vec<u8>> = const { std::cell::RefCell::new(Vec::new()) };
}

/// `LAIATH_SSD_POOL_STATS=1` turns on `HostSoaPool`'s expert-level/call-level
/// hit-miss counters (see `expert_host_pool.rs`). Off by default so baseline
/// SSD-offload runs pay zero extra bookkeeping cost.
pub fn ssd_pool_stats_enabled() -> bool {
    static FLAG: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *FLAG.get_or_init(|| std::env::var("LAIATH_SSD_POOL_STATS").as_deref() == Ok("1"))
}

/// Test only (V27, WP-S1q35g): per-arm override of [`q4e_smoe_enabled`]: 0 = env, 1 = off, 2 = on.
#[cfg(test)]
static Q4E_SMOE_TEST: std::sync::atomic::AtomicU8 = std::sync::atomic::AtomicU8::new(0);

/// Test only: force the call-site flag for the following resolves (`None` = back to the env value).
#[cfg(test)]
pub fn set_q4e_smoe_for_test(on: Option<bool>) {
    let v = match on {
        None => 0,
        Some(false) => 1,
        Some(true) => 2,
    };
    Q4E_SMOE_TEST.store(v, std::sync::atomic::Ordering::Relaxed);
}

/// `LAIATH_Q4E_SMOE=1` (WP-S1q35f): the qwen4exp table resolve runs the substitution variant on decode and
/// verify rows. Opt-in, default off; never derived from `smoe_enabled()` (default on for a dGPU).
pub fn q4e_smoe_enabled() -> bool {
    #[cfg(test)]
    match Q4E_SMOE_TEST.load(std::sync::atomic::Ordering::Relaxed) {
        1 => return false,
        2 => return true,
        _ => {}
    }
    static V: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *V.get_or_init(|| std::env::var("LAIATH_Q4E_SMOE").as_deref() == Ok("1"))
}

/// Table-mode device SMOE substitution decision (dGPU default on with offload;
/// iGPU `== "1"`).
pub fn smoe_enabled() -> bool {
    resolved_offload().substitution
}

/// `LAIATH_SMOE_ENABLE=1` enables the legacy host-side SMOE substitution: when
/// an expert misses the pool, the host scans top-16 raw logits for a
/// pool-resident substitute within α≤0.35 of S_{k+1}. Requires
/// `LAIATH_MOE_SSD_ENABLE=1`. Base `== "1"` semantics on every platform.
pub fn legacy_smoe_enabled() -> bool {
    resolved_offload().legacy_substitution
}

/// `LAIATH_SSD_POOL_LFRU=0` disables frequency-weighted LRU eviction,
/// falling back to pure LRU (`min_by_key(lru_tick)`). LFRU is default-on
/// because it consistently outperforms LRU in MTP-verify workloads.
pub fn ssd_pool_lfru_enabled() -> bool {
    static FLAG: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *FLAG.get_or_init(|| std::env::var("LAIATH_SSD_POOL_LFRU").as_deref() != Ok("0"))
}

/// `LAIATH_SSD_POOL_PREDICT_PREFETCH=1` turns on cross-layer predictive
/// prefetch: layer N's router INPUT is fed through layer N+1's gate weights
/// (a proxy for N+1's true router input, which isn't available until N's
/// full block — including its own MoE — finishes) to guess N+1's likely
/// top-k experts, and the top `ssd_pool_predict_prefetch_p()` of those not
/// already resident are prefetched into the pool on a background thread
/// while layer N's own real MoE kernels run. Fires once per layer per
/// streaming step — decode OR MTP verify — using token 0 (or the only
/// token, for decode) as the router-input proxy; excluded for prefill
/// (`is_streaming_step`/`t == 0` gate lives at the call site). Off by
/// default.
pub fn ssd_pool_predict_prefetch_enabled() -> bool {
    static FLAG: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *FLAG.get_or_init(|| std::env::var("LAIATH_SSD_POOL_PREDICT_PREFETCH").as_deref() == Ok("1"))
}

/// Whether the dedicated background evict thread's `try_evict()` request is
/// actually dispatched at the token-boundary call sites (decode.rs/verify.rs).
/// Default on. Set `LAIATH_SSD_POOL_EVICT_THREAD_ENABLE=0` to disable it for
/// an A/B baseline: `SsdPrefetchState`'s evict worker thread is still spawned
/// (whenever `moe_ssd_enabled()`) but never receives work, so `free_list` is
/// never proactively refilled and every real miss beyond the initial reserve
/// falls through to the synchronous fallback evict path
/// (`ssd_pool_evict_batch()`, default 1) — matching the pre-P3 behavior.
pub fn ssd_pool_evict_thread_enabled() -> bool {
    static FLAG: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *FLAG.get_or_init(|| std::env::var("LAIATH_SSD_POOL_EVICT_THREAD_ENABLE").as_deref() != Ok("0"))
}

/// `LAIATH_SSD_POOL_EVICT_TRACE=1` emits one `[ssd_pool_evict_trace]` line per
/// evicted slot (tick/layer/expert/freq/age/score/source) and one
/// `[ssd_pool_miss_trace]` line per real (non-prefetch) miss (tick/layer/
/// expert) — used to directly correlate "which expert got evicted when" with
/// "which expert got missed when" for the batch-vs-reactive eviction-quality
/// investigation. Off by default (high log volume: O(expert_attempts) lines).
pub fn ssd_pool_evict_trace_enabled() -> bool {
    static FLAG: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *FLAG.get_or_init(|| laiath_diag::diag_env!("LAIATH_SSD_POOL_EVICT_TRACE").as_deref() == Ok("1"))
}

/// Number of predicted next-layer experts to prefetch per decode step.
/// Default 1 — see the user's bandwidth-budget note: at ~30 tok/s AR decode,
/// one layer's compute window is ~0.83ms (1000/30/40), and one expert's SSD
/// read is ~0.5ms at the measured ~4GB/s random-read throughput, so only
/// p=1 (or maybe 2) fits without the predictive prefetch itself becoming
/// the bottleneck.
pub fn ssd_pool_predict_prefetch_p() -> usize {
    static P: std::sync::OnceLock<usize> = std::sync::OnceLock::new();
    *P.get_or_init(|| {
        std::env::var("LAIATH_SSD_POOL_PREDICT_PREFETCH_P")
            .ok()
            .and_then(|v| v.parse().ok())
            .unwrap_or(1)
    })
}

/// Number of slots `HostSoaPool` reserves as an always-`Free` buffer (pushed
/// into `free_list` at construction) so the decode-path miss/prefetch hot
/// path can pop a slot in O(1) instead of running the O(capacity) LFRU scan
/// inline. Hard-capped at `capacity / 10` even if the env var requests more
/// (the reserve must not eat a large fraction of the pool).
///
/// Default **0** (batch eviction off). The batch-vs-reactive investigation
/// (trace-instrumented A/B, `LAIATH_SSD_POOL_EVICT_TRACE=1`) showed the
/// background evict thread topping this reserve up via `score_occupied_for_evict`
/// in batches of N picks victims with measurably higher (less-cold) LFRU
/// scores than the synchronous single-victim fallback ever would (observed
/// score_max 0.0013 for batch=100 vs 0.0005 for batch=1 fallback-only, on the
/// same workload), and those victims get re-requested sooner on average
/// (median gap 25581 vs 33848 ticks) — i.e. batching trades eviction quality
/// for reduced scan frequency, and the quality loss dominates: expert miss
/// rate rose from 3.45% (reserve=0, fallback-only) to 4.84-5.2% (reserve=200,
/// batch=100), even when capacity was over-provisioned by +200 to hold
/// `occupied_count` at parity or above the reserve=0 baseline at every
/// instant. Set `LAIATH_SSD_POOL_FREE_RESERVE=200` (+ `ssd_pool_evict_thread_batch`)
/// to re-enable the background batch-eviction path for further experiments.
pub fn ssd_pool_free_reserve() -> usize {
    static V: std::sync::OnceLock<usize> = std::sync::OnceLock::new();
    *V.get_or_init(|| {
        std::env::var("LAIATH_SSD_POOL_FREE_RESERVE")
            .ok()
            .and_then(|v| v.parse().ok())
            .unwrap_or(0)
    })
}

/// Number of `Occupied` slots the synchronous fallback evict path (hit when
/// `free_list` is empty on a real miss, i.e. the background evict thread has
/// fallen behind) transfers to `Free` in one go. Default 1: this path scores
/// victims from a SINGLE snapshot to serve exactly one miss, so evicting a
/// large batch off that one stale snapshot means dozens of subsequent
/// slot-needs (real misses + prefetch draws) get served speculatively from
/// eviction decisions that are increasingly out of date, over-evicting
/// `Occupied` slots that workloads with short-term expert-reuse locality
/// would have wanted kept. Precise on-demand (1 slot per real miss) matches
/// the pre-refactor `find_evict_slot()` behavior. Tunable via
/// `LAIATH_SSD_POOL_EVICT_BATCH` if amortizing the scoring cost across a
/// batch is ever worth revisiting.
pub fn ssd_pool_evict_batch() -> usize {
    static V: std::sync::OnceLock<usize> = std::sync::OnceLock::new();
    *V.get_or_init(|| {
        std::env::var("LAIATH_SSD_POOL_EVICT_BATCH")
            .ok()
            .and_then(|v| v.parse().ok())
            .unwrap_or(1)
    })
}

/// Number of `Occupied` slots the background evict thread (`refill_free_reserve`)
/// transfers to `Free` per invocation, capping the deficit it will close in one
/// scoring pass even if `reserve - free_list.len()` is larger (e.g. right after
/// startup). Keeps the LFRU snapshot the thread scores against from going stale
/// across too large a batch. Default 100. Tunable via
/// `LAIATH_SSD_POOL_EVICT_THREAD_BATCH`. Distinct from `ssd_pool_evict_batch()`,
/// which sizes the synchronous on-demand fallback (hit only when `free_list` is
/// already empty on a real miss).
pub fn ssd_pool_evict_thread_batch() -> usize {
    static V: std::sync::OnceLock<usize> = std::sync::OnceLock::new();
    *V.get_or_init(|| {
        std::env::var("LAIATH_SSD_POOL_EVICT_THREAD_BATCH")
            .ok()
            .and_then(|v| v.parse().ok())
            .unwrap_or(100)
    })
}

/// Fraction of `padded_block_len` the sharded-prefetch first stage reads
/// (snapped to the nearest gate/up/down plane boundary — see
/// `partial_read_boundary`). Default `1.0` (the full block, so a correct
/// prediction needs no `candidate_complete` read); `0.667` reads gate+up first
/// and defers down to the real per-layer hit path.
pub fn ssd_pool_partial_frac() -> f64 {
    static V: std::sync::OnceLock<f64> = std::sync::OnceLock::new();
    *V.get_or_init(|| parse_partial_frac(std::env::var("LAIATH_SSD_POOL_PARTIAL_FRAC").ok().as_deref()))
}

/// Pure parse of `LAIATH_SSD_POOL_PARTIAL_FRAC`: unset or unparsable -> 1.0.
pub fn parse_partial_frac(v: Option<&str>) -> f64 {
    v.and_then(|s| s.parse().ok()).unwrap_or(1.0)
}

/// Pure parse of `LAIATH_SSD_IO_THREADS`: unset or unparsable -> 4, clamped to 16;
/// `0` selects the legacy locked read path.
pub fn parse_io_threads(v: Option<&str>) -> usize {
    v.and_then(|s| s.trim().parse::<usize>().ok()).unwrap_or(4).min(16)
}

/// SSD IO thread count (`LAIATH_SSD_IO_THREADS`, default 4, 0 = legacy locked
/// path). Prints `[ssd_io] threads=<N>` to stderr once on first read.
pub fn ssd_io_threads() -> usize {
    static V: std::sync::OnceLock<usize> = std::sync::OnceLock::new();
    *V.get_or_init(|| {
        let n = parse_io_threads(std::env::var("LAIATH_SSD_IO_THREADS").ok().as_deref());
        eprintln!("[ssd_io] threads={n}{}", if n == 0 { " (legacy locked path)" } else { "" });
        n
    })
}

/// Number of extra slots `HostSoaPool` allocates ON TOP OF `capacity`,
/// dedicated exclusively to predictive prefetch (`get_or_fetch_partial`).
/// These live in their own `prefetch_free_list` / eviction range
/// (`[capacity, capacity + this)`), entirely separate from the main
/// `free_list` and the main real-miss fallback-evict scan
/// (`[0, capacity)`) — a wrong prefetch guess can only ever cost churn
/// within this dedicated pool, never disturb the base cache the real
/// decode path relies on. Default 40 (prefetches exactly
/// `ssd_pool_predict_prefetch_p()` experts per layer, so 40 slots gives
/// generous headroom for in-flight Candidates + reclaim lag before this
/// pool itself needs its own single-victim fallback evict).
pub fn ssd_pool_prefetch_reserve_slots() -> usize {
    static V: std::sync::OnceLock<usize> = std::sync::OnceLock::new();
    *V.get_or_init(|| {
        std::env::var("LAIATH_SSD_POOL_PREFETCH_RESERVE_SLOTS")
            .ok()
            .and_then(|v| v.parse().ok())
            .unwrap_or(40)
    })
}

/// Default on-disk store location: the GGUF file's parent dir +
/// `<model_stem>_expert_ssd`, overridable via `LAIATH_MOE_SSD_STORE_DIR`.
pub fn moe_ssd_store_dir(gguf_path: &Path) -> PathBuf {
    if let Ok(dir) = std::env::var("LAIATH_MOE_SSD_STORE_DIR") {
        return PathBuf::from(dir);
    }
    let stem = gguf_path
        .file_stem()
        .and_then(|s| s.to_str())
        .unwrap_or("model");
    gguf_path
        .parent()
        .map(|p| p.join(format!("{stem}_expert_ssd")))
        .unwrap_or_else(|| PathBuf::from(format!("{stem}_expert_ssd")))
}

/// Bytes of one layer's full expert image (gate+up+down, all experts).
fn layer_img_bytes(g: &LayerGeometry, n_experts: usize) -> u64 {
    (g.gate_bytes as u64 + g.up_bytes as u64 + g.down_bytes as u64) * n_experts as u64
}

/// Sum over MoE layers of the expert image bytes: the on-disk store size.
pub(crate) fn store_need_bytes(gguf: &GgufFile, n_layers: usize, n_experts: usize) -> u64 {
    (0..n_layers)
        .filter_map(|l| layer_geometry(gguf, l, n_experts))
        .map(|g| layer_img_bytes(&g, n_experts))
        .sum()
}

/// True iff `dir` holds a complete store for this model (manifest matches the
/// geometry tag). A store that is Ready when the conversion lock is taken is
/// never cleaned by this boot (RT-14 / FIX1).
pub(crate) fn store_ready(dir: &Path, gguf: &GgufFile, n_layers: usize, n_experts: usize) -> bool {
    manifest_matches(dir, &geometry_tag(gguf, n_layers, n_experts), n_layers) == Some(true)
}

/// Advisory exclusive lock on `<dir>/.laiath_convert.lock` serializing first-run
/// store conversion across processes sharing one store dir (RT-14). Released when
/// dropped; the kernel releases it on process death, so no stale-lock reaping.
/// Hand-declared FFI (`flock` / `LockFileEx`), no-new-dependency pattern
/// (rustc 1.88 has no stable `File::lock`).
pub(crate) struct ConvertLock {
    _file: File,
}

pub(crate) const CONVERT_LOCK_FILE: &str = ".laiath_convert.lock";

#[cfg(all(target_os = "linux", target_arch = "x86_64"))]
fn try_lock_exclusive(f: &File) -> bool {
    use std::os::unix::io::AsRawFd;
    unsafe extern "C" {
        fn flock(fd: i32, operation: i32) -> i32;
    }
    const LOCK_EX: i32 = 2;
    const LOCK_NB: i32 = 4;
    unsafe { flock(f.as_raw_fd(), LOCK_EX | LOCK_NB) == 0 }
}

#[cfg(target_os = "windows")]
fn try_lock_exclusive(f: &File) -> bool {
    use std::os::windows::io::AsRawHandle;
    #[repr(C)]
    struct Overlapped {
        internal: usize,
        internal_high: usize,
        offset: u32,
        offset_high: u32,
        h_event: *mut std::ffi::c_void,
    }
    unsafe extern "system" {
        fn LockFileEx(
            file: *mut std::ffi::c_void,
            flags: u32,
            reserved: u32,
            bytes_low: u32,
            bytes_high: u32,
            overlapped: *mut Overlapped,
        ) -> i32;
    }
    const LOCKFILE_FAIL_IMMEDIATELY: u32 = 0x1;
    const LOCKFILE_EXCLUSIVE_LOCK: u32 = 0x2;
    let mut ov = Overlapped { internal: 0, internal_high: 0, offset: 0, offset_high: 0, h_event: std::ptr::null_mut() };
    unsafe {
        LockFileEx(f.as_raw_handle(), LOCKFILE_EXCLUSIVE_LOCK | LOCKFILE_FAIL_IMMEDIATELY, 0, 1, 0, &mut ov) != 0
    }
}

#[cfg(not(any(all(target_os = "linux", target_arch = "x86_64"), target_os = "windows")))]
fn try_lock_exclusive(_f: &File) -> bool {
    true
}

impl ConvertLock {
    /// One attempt. `Ok(None)` = held by another opener; `Err` = the lock file
    /// cannot be opened (e.g. read-only store dir).
    pub(crate) fn try_acquire(dir: &Path) -> std::io::Result<Option<ConvertLock>> {
        let f = std::fs::OpenOptions::new()
            .read(true)
            .write(true)
            .create(true)
            .truncate(false)
            .open(dir.join(CONVERT_LOCK_FILE))?;
        Ok(if try_lock_exclusive(&f) { Some(ConvertLock { _file: f }) } else { None })
    }

    /// Poll `try_acquire` every `poll` up to `cap`. `Ok(None)` = no lock file can
    /// be created (read-only dir: nothing can be converted there, the caller
    /// proceeds unlocked); `Err` = still held by another process after `cap`.
    pub(crate) fn acquire(
        dir: &Path,
        poll: std::time::Duration,
        cap: std::time::Duration,
    ) -> Result<Option<ConvertLock>, String> {
        let t0 = std::time::Instant::now();
        loop {
            match Self::try_acquire(dir) {
                Err(_) => return Ok(None),
                Ok(Some(l)) => return Ok(Some(l)),
                Ok(None) => {}
            }
            if t0.elapsed() >= cap {
                return Err(format!(
                    "{} held by another process for {:.0}s",
                    dir.join(CONVERT_LOCK_FILE).display(),
                    t0.elapsed().as_secs_f64()
                ));
            }
            std::thread::sleep(poll);
        }
    }
}

/// Store preparation before weight load (plan §2.2 step 4, FIX1): create `dir`,
/// take the conversion lock (bounded wait `cap`), then — under the lock — call
/// `on_first_run` (only if the store was not Ready) and `convert`. Errors are
/// returned as-is, no cleanup. No lock file (read-only dir) => proceed unlocked
/// (nothing can be written there).
pub(crate) fn prepare_store_serialized(
    dir: &Path,
    is_ready: impl Fn() -> bool,
    on_first_run: impl FnOnce(),
    convert: impl FnOnce() -> Result<(), String>,
    poll: std::time::Duration,
    cap: std::time::Duration,
) -> Result<(), String> {
    std::fs::create_dir_all(dir).map_err(|e| format!("create store dir: {e}"))?;
    let lock = ConvertLock::acquire(dir, poll, cap).map_err(|e| format!("convert lock: {e}"))?;
    let ready = is_ready();
    if !ready && lock.is_some() {
        on_first_run();
    }
    let r = convert();
    drop(lock);
    r
}

// ---------------------------------------------------------------------------
// MiniCPM5 Q3_K AoS record kind (plan §C-STORE). Separate
// from the `.soa` / combined formats above, which stay byte-for-byte unchanged.
// File `{dir}/l{L:03}.aos`: header | record[0..n_experts], record e =
// gate[e] | up[e] | down[e] (raw GGUF Q3_K bytes, no split).
// ---------------------------------------------------------------------------

const AOS_Q3K_MAGIC: &[u8; 8] = b"LAIAOSQ3";
const AOS_Q3K_VERSION: u32 = 1;
const AOS_Q3K_DTYPE: u32 = 11;
/// magic 8 + version 4 + dtype 4 + n_experts 4 + record_bytes 8.
pub const AOS_Q3K_HEADER_LEN: usize = 28;
/// MiniCPM5 geometry (gguf-analysis Tensor diff): bytes of one expert matrix.
pub const MC5_AOS_MAT_BYTES: usize = 450_560;
pub const MC5_AOS_N_EXPERTS: usize = 160;
pub const MC5_AOS_RECORD_BYTES: usize = 3 * MC5_AOS_MAT_BYTES;

/// Header of an `.aos` file.
#[derive(Copy, Clone, Debug, PartialEq, Eq)]
pub struct AosQ3kHeader {
    pub n_experts: u32,
    pub record_bytes: u64,
}

pub fn aos_q3k_file_path(dir: &Path, layer: usize) -> PathBuf {
    dir.join(format!("l{layer:03}.aos"))
}

fn parse_aos_q3k_header(buf: &[u8]) -> Result<AosQ3kHeader, anyhow::Error> {
    if buf.len() < AOS_Q3K_HEADER_LEN {
        anyhow::bail!("aos store: header truncated ({} bytes)", buf.len());
    }
    if &buf[0..8] != AOS_Q3K_MAGIC {
        anyhow::bail!("aos store: bad magic");
    }
    let u32_at = |o: usize| u32::from_le_bytes(buf[o..o + 4].try_into().unwrap());
    if u32_at(8) != AOS_Q3K_VERSION {
        anyhow::bail!("aos store: unsupported version {}", u32_at(8));
    }
    if u32_at(12) != AOS_Q3K_DTYPE {
        anyhow::bail!("aos store: dtype {} is not Q3_K (11)", u32_at(12));
    }
    Ok(AosQ3kHeader {
        n_experts: u32_at(16),
        record_bytes: u64::from_le_bytes(buf[20..28].try_into().unwrap()),
    })
}

/// Validate the `.aos` file at `path` (header + exact length) and return its header.
pub fn read_aos_q3k_header(path: &Path) -> Result<AosQ3kHeader, anyhow::Error> {
    let mut f = File::open(path)?;
    let mut buf = [0u8; AOS_Q3K_HEADER_LEN];
    f.read_exact(&mut buf)?;
    let h = parse_aos_q3k_header(&buf)?;
    let want = AOS_Q3K_HEADER_LEN as u64 + h.n_experts as u64 * h.record_bytes;
    let got = f.metadata()?.len();
    if got != want {
        anyhow::bail!("aos store: {} length {got} != expected {want}", path.display());
    }
    Ok(h)
}

/// Read one layer's `.aos` payload (`n_experts * record_bytes` bytes, header
/// stripped) after validating the header. Used by WP2's `Mc5HostAos`.
pub fn read_aos_q3k_layer(dir: &Path, layer: usize) -> Result<Vec<u8>, anyhow::Error> {
    let path = aos_q3k_file_path(dir, layer);
    let h = read_aos_q3k_header(&path)?;
    let mut f = File::open(&path)?;
    f.seek(SeekFrom::Start(AOS_Q3K_HEADER_LEN as u64))?;
    let mut payload = vec![0u8; h.n_experts as usize * h.record_bytes as usize];
    f.read_exact(&mut payload)?;
    Ok(payload)
}

/// Write one layer file from the three full tensors (`n_experts * mat_bytes`
/// each, expert index slowest dim). Temp file + rename, so a crash leaves no
/// valid-looking partial file.
fn write_aos_q3k_layer(
    path: &Path,
    n_experts: usize,
    mat_bytes: usize,
    gate: &[u8],
    up: &[u8],
    down: &[u8],
) -> Result<(), anyhow::Error> {
    for (name, t) in [("gate", gate), ("up", up), ("down", down)] {
        if t.len() != n_experts * mat_bytes {
            anyhow::bail!("aos store: {name} tensor is {} bytes, expected {}", t.len(), n_experts * mat_bytes);
        }
    }
    let tmp = aos_q3k_tmp_path(path);
    let res = (|| -> Result<(), anyhow::Error> {
        {
            let mut w = std::io::BufWriter::new(File::create(&tmp)?);
            w.write_all(AOS_Q3K_MAGIC)?;
            w.write_all(&AOS_Q3K_VERSION.to_le_bytes())?;
            w.write_all(&AOS_Q3K_DTYPE.to_le_bytes())?;
            w.write_all(&(n_experts as u32).to_le_bytes())?;
            w.write_all(&((3 * mat_bytes) as u64).to_le_bytes())?;
            for e in 0..n_experts {
                let r = e * mat_bytes..(e + 1) * mat_bytes;
                w.write_all(&gate[r.clone()])?;
                w.write_all(&up[r.clone()])?;
                w.write_all(&down[r])?;
            }
            w.flush()?;
        }
        std::fs::rename(&tmp, path)?;
        Ok(())
    })();
    if res.is_err() {
        let _ = std::fs::remove_file(&tmp);
    }
    res
}

/// Per-process unique temp path next to `path` (concurrent converters never share an inode).
fn aos_q3k_tmp_path(path: &Path) -> std::path::PathBuf {
    path.with_extension(format!("aostmp.{}", std::process::id()))
}

/// True iff `path` holds a valid `.aos` file of exactly this geometry.
fn aos_q3k_layer_valid(path: &Path, n_experts: usize, record_bytes: usize) -> bool {
    matches!(
        read_aos_q3k_header(path),
        Ok(h) if h.n_experts as usize == n_experts && h.record_bytes as usize == record_bytes
    )
}

/// Q3_K AoS arm of `convert_if_needed` (MiniCPM5): one `.aos` per MoE layer,
/// reused when valid.
fn convert_aos_q3k(
    dir: &Path,
    gguf: &GgufFile,
    weight_cache: &WeightCache,
    n_layers: usize,
    n_experts: usize,
) -> Result<(), anyhow::Error> {
    std::fs::create_dir_all(dir)?;
    let t0 = std::time::Instant::now();
    let mut written = 0usize;
    for layer in 0..n_layers {
        // Dense layers (layer 0) carry no routed expert tensors.
        if layer_geometry(gguf, layer, n_experts).is_none() {
            continue;
        }
        let mut mats: Vec<(&[u8], usize)> = Vec::with_capacity(3);
        for kind in [ExpertKind::Gate, ExpertKind::Up, ExpertKind::Down] {
            let name = kind_tensor_name(gguf, layer, kind)
                .ok_or_else(|| anyhow::anyhow!("aos store: no {} tensor on layer {layer}", kind.suffix()))?;
            let idx = *gguf.tensor_map.get(name.as_str())
                .ok_or_else(|| anyhow::anyhow!("aos store: tensor not found: {name}"))?;
            let info = &gguf.tensors[idx];
            if info.dtype != AOS_Q3K_DTYPE {
                anyhow::bail!("aos store: {name} dtype {} is not Q3_K (11)", info.dtype);
            }
            let total = tensor_byte_size(info);
            mats.push((weight_cache.slice(info.offset, total), total / n_experts.max(1)));
        }
        let mat_bytes = mats[0].1;
        if mats.iter().any(|m| m.1 != mat_bytes) {
            anyhow::bail!("aos store: layer {layer} gate/up/down per-expert bytes differ");
        }
        let path = aos_q3k_file_path(dir, layer);
        if aos_q3k_layer_valid(&path, n_experts, 3 * mat_bytes) {
            continue;
        }
        write_aos_q3k_layer(&path, n_experts, mat_bytes, mats[0].0, mats[1].0, mats[2].0)?;
        written += 1;
    }
    eprintln!(
        "[expert_ssd_store] aos q3k store at {}: wrote {written} layer file(s) in {:.1}s",
        dir.display(), t0.elapsed().as_secs_f64()
    );
    Ok(())
}

/// D22: MiniCPM5 offload needs an explicit store dir (no GGUF-adjacent
/// default). Pure on its inputs (no env access) so tests need no env mutation.
/// `Ok(None)` = not MiniCPM5 or offload off; `Err` = MiniCPM5 offload with the
/// dir unset/empty.
pub fn resolve_mc5_offload(
    is_minicpm5: bool,
    ssd_env: Option<&str>,
    store_dir_env: Option<&str>,
) -> Result<Option<PathBuf>, anyhow::Error> {
    if !is_minicpm5 || ssd_env != Some("1") {
        return Ok(None);
    }
    match store_dir_env {
        Some(d) if !d.is_empty() => Ok(Some(PathBuf::from(d))),
        _ => Err(anyhow::anyhow!(
            "MiniCPM5 expert offload requires LAIATH_MOE_SSD_STORE_DIR to be set (no default store dir)"
        )),
    }
}

/// Convert (if not already converted) the whole model's routed experts into
/// the on-disk combined store at `dir`. Writes `.combined_expt` files
/// directly from GGUF — no intermediate per-kind `.soa` files.
/// Idempotent: a manifest whose geometry tag matches the current model is
/// treated as "already converted, skip".
pub fn convert_if_needed(
    dir: &Path,
    gguf: &GgufFile,
    weight_cache: &WeightCache,
    n_layers: usize,
    n_experts: usize,
) -> Result<(), anyhow::Error> {
    // MiniCPM5 (Q3_K): separate AoS record kind, before the manifest skip.
    if gguf.get_str("general.architecture").ok() == Some("minicpm5") {
        return convert_aos_q3k(dir, gguf, weight_cache, n_layers, n_experts);
    }
    let tag = geometry_tag(gguf, n_layers, n_experts);
    if manifest_matches(dir, &tag, n_layers) == Some(true) {
        eprintln!("[expert_ssd_store] on-disk store at {} already converted, skipping", dir.display());
        // Migration: if the store only has old .soa files (no combined yet),
        // convert them to combined format now.
        if !has_combined(dir, 0) {
            convert_all_to_combined(dir, n_layers)?;
        }
        return Ok(());
    }

    std::fs::create_dir_all(dir)?;
    let t0 = std::time::Instant::now();
    for layer in 0..n_layers {
        if layer_geometry(gguf, layer, n_experts).is_none() {
            continue; // non-MoE layer (e.g. dense layers in a hybrid arch)
        }
        convert_layer_direct_to_combined(dir, gguf, weight_cache, layer, n_experts)?;
    }
    // Manifest written LAST: a crash mid-conversion leaves no manifest, so the
    // next run's `manifest_matches` returns None and reconverts from scratch.
    write_manifest(dir, &tag, n_layers)?;

    // Migration: delete old per-kind .soa files if they exist.
    for layer in 0..n_layers {
        for kind in [ExpertKind::Gate, ExpertKind::Up, ExpertKind::Down] {
            let p = file_path(dir, layer, kind);
            if p.exists() { let _ = std::fs::remove_file(&p); }
        }
    }

    eprintln!(
        "[expert_ssd_store] converted {} layers to combined format in {} in {:.1}s",
        n_layers, dir.display(), t0.elapsed().as_secs_f64()
    );
    Ok(())
}

/// Write one layer's combined `.combined_expt` file directly from GGUF
/// tensors — no intermediate `.soa` files.
fn convert_layer_direct_to_combined(
    dir: &Path,
    gguf: &GgufFile,
    weight_cache: &WeightCache,
    layer: usize,
    n_experts: usize,
) -> Result<CombinedHeader, anyhow::Error> {
    let path = combined_file_path(dir, layer);
    if path.exists() { std::fs::remove_file(&path)?; }

    // Read / convert each kind from GGUF in memory. `kind_tensor_name`
    // returning `None` (Gemma4's Up — fused into Gate, no separate tensor)
    // is a by-design zero-length record, not an error.
    let make_payload = |kind: ExpertKind| -> Result<(Vec<u8>, usize, u32), anyhow::Error> {
        let name = match kind_tensor_name(gguf, layer, kind) {
            Some(name) => name,
            None => return Ok((Vec::new(), 0, 0)),
        };
        let idx = *gguf.tensor_map.get(name.as_str())
            .ok_or_else(|| anyhow::anyhow!("expert_ssd_store: tensor not found: {name}"))?;
        let info = &gguf.tensors[idx];
        let dtype = info.dtype;
        let per_expert_bytes = super::weights::tensor_byte_size(info) / n_experts.max(1);
        let mut payload = Vec::new();
        let mut record_len = 0usize;
        for expert_idx in 0..n_experts {
            let aos = weight_cache.slice(
                info.offset + (expert_idx * per_expert_bytes) as u64,
                per_expert_bytes,
            );
            let this_rec = append_soa_only(&mut payload, aos, dtype, layer)?;
            if expert_idx == 0 { record_len = this_rec; }
        }
        Ok((payload, record_len, dtype))
    };

    let (gate_payload, gate_rec, gate_dtype) = make_payload(ExpertKind::Gate)?;
    let (up_payload,   up_rec,   up_dtype)   = make_payload(ExpertKind::Up)?;
    let (down_payload, down_rec, down_dtype) = make_payload(ExpertKind::Down)?;

    let padded = align_sector(gate_rec + up_rec + down_rec);

    let mut out = Vec::with_capacity(COMBINED_HEADER_LEN + n_experts * padded);
    out.extend_from_slice(COMBINED_MAGIC);
    out.extend_from_slice(&(layer as u32).to_le_bytes());
    out.extend_from_slice(&(n_experts as u32).to_le_bytes());
    out.extend_from_slice(&gate_dtype.to_le_bytes());
    out.extend_from_slice(&up_dtype.to_le_bytes());
    out.extend_from_slice(&down_dtype.to_le_bytes());
    out.extend_from_slice(&(gate_rec as u32).to_le_bytes());
    out.extend_from_slice(&(up_rec as u32).to_le_bytes());
    out.extend_from_slice(&(down_rec as u32).to_le_bytes());
    out.extend_from_slice(&(padded as u32).to_le_bytes());
    out.extend_from_slice(&0u32.to_le_bytes()); // crc placeholder
    debug_assert!(out.len() <= COMBINED_HEADER_LEN);
    out.resize(COMBINED_HEADER_LEN, 0u8);

    for e in 0..n_experts {
        let goff = e * gate_rec;
        let uoff = e * up_rec;
        let doff = e * down_rec;
        out.extend_from_slice(&gate_payload[goff..goff + gate_rec]);
        out.extend_from_slice(&up_payload[uoff..uoff + up_rec]);
        out.extend_from_slice(&down_payload[doff..doff + down_rec]);
        let written = gate_rec + up_rec + down_rec;
        let pad = padded - written;
        out.extend(std::iter::repeat_n(0u8, pad));
    }

    let crc = crc32(&out[COMBINED_HEADER_LEN..]);
    out[COMBINED_HEADER_DATA_LEN - 4..COMBINED_HEADER_DATA_LEN].copy_from_slice(&crc.to_le_bytes());

    let mut f = File::create(&path)?;
    f.write_all(&out)?;
    f.flush()?;

    Ok(CombinedHeader {
        layer: layer as u32, n_experts: n_experts as u32,
        gate_dtype, up_dtype, down_dtype,
        gate_record_len: gate_rec as u32, up_record_len: up_rec as u32,
        down_record_len: down_rec as u32, padded_block_len: padded as u32,
    })
}

/// Legacy: convert per-kind .soa files to combined per-layer .combined_expt
/// files. Only used for migration of old stores that still have .soa files.
/// New conversions go through `convert_layer_direct_to_combined` directly.
pub fn convert_all_to_combined(dir: &Path, n_layers: usize) -> Result<(), anyhow::Error> {
    if has_combined(dir, 0) {
        eprintln!("[expert_ssd_store] combined files already present, skipping");
        return Ok(());
    }
    let t0 = std::time::Instant::now();
    for layer in 0..n_layers {
        convert_layer_to_combined(dir, layer)?;
    }
    eprintln!("[expert_ssd_store] converted {} layers to combined format in {:.1}s",
        n_layers, t0.elapsed().as_secs_f64());
    // Delete .soa files after migration to combined.
    for layer in 0..n_layers {
        for kind in [ExpertKind::Gate, ExpertKind::Up, ExpertKind::Down] {
            let p = file_path(dir, layer, kind);
            if p.exists() { let _ = std::fs::remove_file(&p); }
        }
    }
    Ok(())
}

/// Read one expert's full record (SOA planes only, no AOS) directly off
/// disk. Used by `HostSoaPool::get_or_fetch` (Section C) on a pool miss.
pub fn read_expert_record(
    dir: &Path,
    layer: usize,
    kind: ExpertKind,
    expert_idx: usize,
) -> Result<(SoaFileHeader, Vec<u8>), anyhow::Error> {
    let mut f = File::open(file_path(dir, layer, kind))?;
    let header = read_header(&mut f)?;
    if expert_idx as u32 >= header.n_experts {
        return Err(anyhow::anyhow!(
            "expert_ssd_store: expert_idx {expert_idx} out of range ({} experts)",
            header.n_experts
        ));
    }
    let record_off = SOA_FILE_HEADER_LEN as u64 + expert_idx as u64 * header.record_len as u64;
    let mut record = vec![0u8; header.record_len as usize];
    f.seek(SeekFrom::Start(record_off))?;
    f.read_exact(&mut record)?;
    Ok((header, record))
}

/// Bulk sequential read of an entire (layer, kind) `.soa` file's payload —
/// used by the prefill read-ahead pool (`expert_prefill_pool.rs`), which
/// wants a whole layer's worth of experts at once rather than one
/// `read_expert_record` per expert. Since the file is SOA-planes-only (no
/// AOS prefix to skip or de-interleave), this is a single sequential
/// `read_exact` over the whole post-header region — simpler than an
/// AOS-concatenation reader would have been.
///
/// Prefers reading from the combined `.combined_expt` file when it exists
/// (single read + extract); falls back to per-kind `.soa` files for
/// backward compatibility.
pub fn read_layer_soa_concat(
    dir: &Path,
    layer: usize,
    kind: ExpertKind,
) -> Result<(SoaFileHeader, Vec<u8>), anyhow::Error> {
    // Prefer combined file when available.
    let combined_path = combined_file_path(dir, layer);
    if combined_path.exists() {
        return read_layer_kind_from_combined(dir, layer, kind);
    }
    // Fallback: old per-kind .soa files.
    let mut f = File::open(file_path(dir, layer, kind))?;
    let header = read_header(&mut f)?;
    let total = header.n_experts as usize * header.record_len as usize;
    let mut payload = vec![0u8; total];
    f.seek(SeekFrom::Start(SOA_FILE_HEADER_LEN as u64))?;
    f.read_exact(&mut payload)?;
    Ok((header, payload))
}

/// Read all experts' per-kind SOA payload from a combined `.combined_expt`
/// file, returning a `.soa`-compatible (header, payload) pair.
/// The combined file stores experts as [gate|up|down|pad] blocks; this
/// extracts the per-kind plane and concatenates across experts.
fn read_layer_kind_from_combined(
    dir: &Path,
    layer: usize,
    kind: ExpertKind,
) -> Result<(SoaFileHeader, Vec<u8>), anyhow::Error> {
    let (_f, hdr) = open_combined(dir, layer)?;
    let path = combined_file_path(dir, layer);
    let mut f = std::fs::File::open(&path)?;
    let n = hdr.n_experts as usize;
    let padded = hdr.padded_block_len as usize;
    let (rec_len, dtype) = match kind {
        ExpertKind::Gate => (hdr.gate_record_len as usize, hdr.gate_dtype),
        ExpertKind::Up   => (hdr.up_record_len as usize,   hdr.up_dtype),
        ExpertKind::Down => (hdr.down_record_len as usize, hdr.down_dtype),
    };
    let offset_in_block = match kind {
        ExpertKind::Gate => 0,
        ExpertKind::Up   => hdr.gate_record_len as usize,
        ExpertKind::Down => hdr.gate_record_len as usize + hdr.up_record_len as usize,
    };

    let mut payload = vec![0u8; n * rec_len];
    for e in 0..n {
        let block_off = COMBINED_HEADER_LEN + e * padded + offset_in_block;
        f.seek(SeekFrom::Start(block_off as u64))?;
        let dst = &mut payload[e * rec_len..(e + 1) * rec_len];
        f.read_exact(dst)?;
    }

    let header = SoaFileHeader {
        layer: layer as u32,
        kind_tag: kind.tag(),
        dtype,
        n_experts: n as u32,
        record_len: rec_len as u32,
    };
    Ok((header, payload))
}

/// Read ALL THREE kinds' (gate, up, down) SOA payloads for a layer from the
/// combined `.combined_expt` file in a single pass: one sequential walk over
/// experts in file order, instead of the three independent walks the caller
/// previously made via three separate `read_layer_kind_from_combined` calls.
/// Each expert's block is already contiguous (`[gate|up|down|pad]`,
/// `padded_block_len` bytes) so reading the whole padded block per expert
/// advances the file cursor straight to the next expert's block with no
/// per-expert seek — versus the 3-pass reader's 3 strided seek+read_exact
/// calls per expert (one per kind).
///
/// Handle count: 2 opens per layer (the `open_combined` header read + one
/// buffered payload handle) versus 6 for the old 3x`read_layer_soa_concat`
/// path. The payload handle is a *plain* `File::open`, deliberately not the
/// `open_combined` one: on Windows that handle carries
/// `FILE_FLAG_NO_BUFFERING`, which additionally requires the destination
/// buffer address to be sector-aligned — a plain `Vec<u8>` is not. Same
/// reason `read_layer_kind_from_combined` re-opens.
///
/// Used by the prefill read-ahead pool (`expert_prefill_pool.rs`), which
/// wants a whole layer's gate/up/down planes at once. Returns the same
/// `(gate, up, down)` concatenated-across-experts payload shape that three
/// `read_layer_kind_from_combined`/`read_layer_soa_concat` calls would
/// produce.
#[allow(clippy::type_complexity)] // (gate, up, down) payload tuple mirrors the three single-kind readers
pub(crate) fn read_layer_all_kinds_from_combined(
    dir: &Path,
    layer: usize,
    direct: bool,
) -> Result<(Vec<u8>, Vec<u8>, Vec<u8>), anyhow::Error> {
    #[cfg(all(target_os = "linux", target_arch = "x86_64"))]
    if direct {
        if let Some(r) = read_layer_all_kinds_direct(dir, layer) {
            return r;
        }
    }
    #[cfg(not(all(target_os = "linux", target_arch = "x86_64")))]
    let _ = direct;
    read_layer_all_kinds_buffered(dir, layer)
}

/// Padded blocks per `O_DIRECT` read of `read_layer_all_kinds_direct`.
#[cfg(all(target_os = "linux", target_arch = "x86_64"))]
const PREFILL_DIRECT_CHUNK_BLOCKS: usize = 16;

#[cfg(all(target_os = "linux", target_arch = "x86_64"))]
thread_local! {
    /// Sector-aligned chunk buffer of the direct prefill reader (reused across layers on the pool worker).
    static PREFILL_DIRECT_BUF: std::cell::RefCell<Vec<u8>> = const { std::cell::RefCell::new(Vec::new()) };
}
#[cfg(test)]
thread_local! {
    /// Test hooks: force the `O_DIRECT` open to fail; record every fallback reason taken (before the print-once gate).
    static TEST_FORCE_DIRECT_OPEN_ERR: std::cell::Cell<bool> = const { std::cell::Cell::new(false) };
    static TEST_DIRECT_FALLBACKS: std::cell::RefCell<Vec<String>> = const { std::cell::RefCell::new(Vec::new()) };
}

/// Print `[q4m_prefill] direct_io fallback reason=<reason>` once per `gate`.
#[cfg(all(target_os = "linux", target_arch = "x86_64"))]
fn note_direct_fallback(gate: &AtomicBool, reason: &str) {
    #[cfg(test)]
    TEST_DIRECT_FALLBACKS.with(|v| v.borrow_mut().push(reason.to_string()));
    if !gate.swap(true, Ordering::Relaxed) {
        eprintln!("[q4m_prefill] direct_io fallback reason={reason}");
    }
}

/// `O_DIRECT` arm of `read_layer_all_kinds_from_combined`. `None` = take the buffered body (open error, unaligned
/// geometry, `EINVAL` on a read, or a header the buffered body reports); no partial result and no counter is used then.
#[cfg(all(target_os = "linux", target_arch = "x86_64"))]
#[allow(clippy::type_complexity)]
fn read_layer_all_kinds_direct(
    dir: &Path,
    layer: usize,
) -> Option<Result<(Vec<u8>, Vec<u8>, Vec<u8>), anyhow::Error>> {
    use std::os::unix::fs::OpenOptionsExt;
    const O_DIRECT: i32 = 0o40000; // x86_64 Linux
    const EINVAL: i32 = 22; // no libc dependency in this crate
    static FB_OPEN: AtomicBool = AtomicBool::new(false);
    static FB_UNALIGNED: AtomicBool = AtomicBool::new(false);
    static FB_EINVAL: AtomicBool = AtomicBool::new(false);

    let (_hdr_file, hdr) = open_combined(dir, layer).ok()?;
    let n = hdr.n_experts as usize;
    let padded = hdr.padded_block_len as usize;
    let gate_rec = hdr.gate_record_len as usize;
    let up_rec = hdr.up_record_len as usize;
    let down_rec = hdr.down_record_len as usize;
    let planes = gate_rec + up_rec + down_rec;
    if planes > padded || padded == 0 {
        return None; // the buffered body reports the corrupt header
    }
    if padded % SECTOR_SIZE != 0 || COMBINED_HEADER_LEN % SECTOR_SIZE != 0 {
        note_direct_fallback(&FB_UNALIGNED, &format!("unaligned padded={padded}"));
        return None;
    }
    let path = combined_file_path(dir, layer);
    #[cfg(test)]
    let forced = TEST_FORCE_DIRECT_OPEN_ERR.with(|c| c.get());
    #[cfg(not(test))]
    let forced = false;
    let opened = if forced {
        Err(std::io::Error::from_raw_os_error(EINVAL))
    } else {
        std::fs::OpenOptions::new().read(true).custom_flags(O_DIRECT).open(&path)
    };
    let mut f = match opened {
        Ok(f) => f,
        Err(e) => {
            note_direct_fallback(&FB_OPEN, &e.to_string());
            return None;
        }
    };

    let mut gate = vec![0u8; n * gate_rec];
    let mut up = vec![0u8; n * up_rec];
    let mut down = vec![0u8; n * down_rec];
    let r = PREFILL_DIRECT_BUF.with(|b| -> Option<Result<(), anyhow::Error>> {
        let mut b = b.borrow_mut();
        let chunk_cap = PREFILL_DIRECT_CHUNK_BLOCKS * padded;
        if b.len() < chunk_cap + SECTOR_SIZE {
            b.resize(chunk_cap + SECTOR_SIZE, 0);
        }
        let off = b.as_ptr().align_offset(SECTOR_SIZE);
        if let Err(e) = f.seek(SeekFrom::Start(COMBINED_HEADER_LEN as u64)) {
            return Some(Err(e.into()));
        }
        let mut e0 = 0usize;
        while e0 < n {
            let cnt = PREFILL_DIRECT_CHUNK_BLOCKS.min(n - e0);
            let len = cnt * padded;
            if let Err(err) = f.read_exact(&mut b[off..off + len]) {
                if err.raw_os_error() == Some(EINVAL) {
                    note_direct_fallback(&FB_EINVAL, "einval");
                    return None;
                }
                return Some(Err(anyhow::anyhow!(
                    "combined layer {layer}: reading experts {e0}..{}/{n} ({len} B at offset {}) \
                     failed: {err} ({})",
                    e0 + cnt,
                    COMBINED_HEADER_LEN + e0 * padded,
                    path.display(),
                )));
            }
            for k in 0..cnt {
                let e = e0 + k;
                let block = &b[off + k * padded..off + (k + 1) * padded];
                gate[e * gate_rec..(e + 1) * gate_rec].copy_from_slice(&block[0..gate_rec]);
                up[e * up_rec..(e + 1) * up_rec].copy_from_slice(&block[gate_rec..gate_rec + up_rec]);
                down[e * down_rec..(e + 1) * down_rec].copy_from_slice(&block[gate_rec + up_rec..planes]);
            }
            e0 += cnt;
        }
        Some(Ok(()))
    });
    match r? {
        Ok(()) => {
            // Same counters as the buffered body (per expert padded), added once the whole layer is read.
            let total = (n * padded) as u64;
            DISK_BYTES_READ.fetch_add(total, Ordering::Relaxed);
            PREFILL_READ_BYTES.fetch_add(total, Ordering::Relaxed);
            #[cfg(test)]
            PREFILL_READ_BYTES_TL.with(|c| c.set(c.get() + total));
            DISK_READ_COUNT.fetch_add(n as u64, Ordering::Relaxed);
            Some(Ok((gate, up, down)))
        }
        Err(e) => Some(Err(e)),
    }
}

#[allow(clippy::type_complexity)]
fn read_layer_all_kinds_buffered(
    dir: &Path,
    layer: usize,
) -> Result<(Vec<u8>, Vec<u8>, Vec<u8>), anyhow::Error> {
    let (_hdr_file, hdr) = open_combined(dir, layer)?;
    let path = combined_file_path(dir, layer);
    let mut f = std::fs::File::open(&path)?;
    let n = hdr.n_experts as usize;
    let padded = hdr.padded_block_len as usize;
    let gate_rec = hdr.gate_record_len as usize;
    let up_rec = hdr.up_record_len as usize;
    let down_rec = hdr.down_record_len as usize;

    // The three planes must fit inside one padded block; otherwise the
    // per-plane slicing below would panic on a corrupt/mismatched header
    // instead of reporting it. (Writers set `padded = align_sector(sum)`.)
    let planes = gate_rec + up_rec + down_rec;
    if planes > padded {
        return Err(anyhow::anyhow!(
            "combined layer {layer}: header planes gate={gate_rec}+up={up_rec}+down={down_rec} \
             = {planes} B exceed padded_block_len={padded} B ({})",
            path.display(),
        ));
    }

    let mut gate = vec![0u8; n * gate_rec];
    let mut up = vec![0u8; n * up_rec];
    let mut down = vec![0u8; n * down_rec];

    f.seek(SeekFrom::Start(COMBINED_HEADER_LEN as u64))?;
    let mut block = vec![0u8; padded];
    for e in 0..n {
        // Every writer pads the LAST block too, so a full `padded`-byte read
        // is in-bounds for every expert; a short read means a truncated file.
        f.read_exact(&mut block).map_err(|err| {
            anyhow::anyhow!(
                "combined layer {layer}: reading expert {e}/{n} block ({padded} B at offset {}) \
                 failed: {err} ({})",
                COMBINED_HEADER_LEN + e * padded,
                path.display(),
            )
        })?;
        gate[e * gate_rec..(e + 1) * gate_rec].copy_from_slice(&block[0..gate_rec]);
        up[e * up_rec..(e + 1) * up_rec].copy_from_slice(&block[gate_rec..gate_rec + up_rec]);
        down[e * down_rec..(e + 1) * down_rec]
            .copy_from_slice(&block[gate_rec + up_rec..planes]);
        // Process-wide disk counters (same ones `expert_slot_pool` /
        // `read_expert_combined_into` feed). NOTE: the old 3-pass prefill
        // path did NOT count its reads, so `[ssd_pool_disk]` totals now
        // include prefill traffic that used to be invisible.
        DISK_BYTES_READ.fetch_add(padded as u64, Ordering::Relaxed);
        PREFILL_READ_BYTES.fetch_add(padded as u64, Ordering::Relaxed);
        #[cfg(test)]
        PREFILL_READ_BYTES_TL.with(|c| c.set(c.get() + padded as u64));
        DISK_READ_COUNT.fetch_add(1, Ordering::Relaxed);
    }

    Ok((gate, up, down))
}

// =========================================================================
// Combined per-layer file format (Step 3): gate+up+down in one file,
// one contiguous 64-byte-aligned block per expert.  One disk read per
// pool miss (instead of 3).
// =========================================================================

/// Header for the combined per-layer expert file.
#[derive(Copy, Clone, Debug)]
pub struct CombinedHeader {
    pub layer: u32,
    pub n_experts: u32,
    pub gate_dtype: u32,
    pub up_dtype: u32,
    pub down_dtype: u32,
    pub gate_record_len: u32,
    pub up_record_len: u32,
    pub down_record_len: u32,
    /// Per-expert block size, aligned to 64.
    pub padded_block_len: u32,
}

const COMBINED_MAGIC: &[u8; 4] = b"EXPT";
/// Sector-aligned header size for FILE_FLAG_NO_BUFFERING (unbuffered I/O).
/// The actual data fields occupy only the first 44 bytes; the remaining
/// 4096-44 bytes are zero-padding so every expert block starts at a
/// 4096-byte-aligned offset.
const COMBINED_HEADER_LEN: usize = 4096; // padded to sector boundary
const COMBINED_HEADER_DATA_LEN: usize = 44; // actual fields before padding
const SECTOR_SIZE: usize = 4096;

static DISK_BYTES_READ: AtomicU64 = AtomicU64::new(0);
static DISK_READ_COUNT: AtomicU64 = AtomicU64::new(0);
/// Bytes read by per-expert reads (`read_expert_combined_into`: decode / verify misses, and dGPU tiered prefill misses)
/// and by `read_layer_all_kinds_from_combined` (prefill layer reads); `moe_offload` metrics
/// `decode_read_bytes` / `prefill_read_bytes`.
static DECODE_READ_BYTES: AtomicU64 = AtomicU64::new(0);
static PREFILL_READ_BYTES: AtomicU64 = AtomicU64::new(0);
#[cfg(test)]
thread_local! {
    /// Per-thread mirrors of the two counters above, so a test can assert exact deltas while sibling tests
    /// read through the same process-wide statics.
    static DECODE_READ_BYTES_TL: std::cell::Cell<u64> = const { std::cell::Cell::new(0) };
    static PREFILL_READ_BYTES_TL: std::cell::Cell<u64> = const { std::cell::Cell::new(0) };
}
pub fn disk_bytes_read() -> u64 { DISK_BYTES_READ.load(Ordering::Relaxed) }
/// Process-wide bytes of whole-layer prefill reads (they run on the prefetch worker thread).
#[cfg_attr(not(all(test, feature = "sycl")), allow(dead_code))]
pub(crate) fn prefill_read_bytes() -> u64 { PREFILL_READ_BYTES.load(Ordering::Relaxed) }
pub fn disk_read_count() -> u64 { DISK_READ_COUNT.load(Ordering::Relaxed) }
pub fn disk_read_reset() {
    DISK_BYTES_READ.store(0, Ordering::Relaxed);
    DISK_READ_COUNT.store(0, Ordering::Relaxed);
}

fn align_sector(x: usize) -> usize { (x + SECTOR_SIZE - 1) & !(SECTOR_SIZE - 1) }

pub fn combined_file_path(dir: &Path, layer: usize) -> PathBuf {
    dir.join(format!("l{layer:03}.combined_expt"))
}

/// Check if the combined file exists for this layer.
pub fn has_combined(dir: &Path, layer: usize) -> bool {
    combined_file_path(dir, layer).exists()
}

/// Read one expert's combined block (gate+up+down SOA, 64B aligned) from
/// the combined per-layer file.  Returns the header + raw block bytes.
/// Open a layer's combined file once and read its header. Callers that fetch
/// many experts from the same layer over time (e.g. `HostSoaPool`) should
/// cache the returned `File`+`CombinedHeader` and reuse `read_expert_combined_at`
/// instead of re-opening per fetch — on Windows/NTFS, `File::open` + the
/// header re-read costs far more than the actual seek+read of one expert's
/// (padded, ~1-2MB) block, and dominated per-miss latency in profiling.
pub fn open_combined(dir: &Path, layer: usize) -> Result<(File, CombinedHeader), anyhow::Error> {
    let path = combined_file_path(dir, layer);
    #[cfg(windows)]
    let mut f = {
        use std::os::windows::fs::OpenOptionsExt;
        const FILE_FLAG_NO_BUFFERING: u32 = 0x20000000;
        let f = std::fs::OpenOptions::new()
            .read(true)
            .custom_flags(FILE_FLAG_NO_BUFFERING)
            .open(&path)?;
        static LOGGED_NOBUF: AtomicBool = AtomicBool::new(false);
        if !LOGGED_NOBUF.swap(true, Ordering::Relaxed) {
            eprintln!("[expert_ssd_store] FILE_FLAG_NO_BUFFERING ACTIVE first={}", path.display());
        }
        f
    };
    #[cfg(all(target_os = "linux", target_arch = "x86_64"))]
    let mut f = {
        use std::os::unix::fs::OpenOptionsExt;
        const O_DIRECT: i32 = 0o40000; // x86_64 Linux
        let direct = STORE_DIRECT_IO.load(Ordering::Acquire)
            .then(|| std::fs::OpenOptions::new().read(true).custom_flags(O_DIRECT).open(&path).ok())
            .flatten();
        match direct {
            Some(f) => f,
            None => File::open(&path)?, // flag off, or a filesystem without O_DIRECT (tmpfs)
        }
    };
    #[cfg(not(any(windows, all(target_os = "linux", target_arch = "x86_64"))))]
    let mut f = File::open(&path)?;

    // Read full sector-aligned header block (4096 bytes); only the first
    // COMBINED_HEADER_DATA_LEN (44) bytes carry real fields — the rest is
    // zero-padding for sector alignment. The buffer itself is sector-aligned too
    // (O_DIRECT / FILE_FLAG_NO_BUFFERING require it).
    let mut hdr_raw = vec![0u8; COMBINED_HEADER_LEN + SECTOR_SIZE];
    let hdr_off = hdr_raw.as_ptr().align_offset(SECTOR_SIZE);
    let hdr_buf = &mut hdr_raw[hdr_off..hdr_off + COMBINED_HEADER_LEN];
    f.read_exact(hdr_buf)?;
    if &hdr_buf[0..4] != COMBINED_MAGIC {
        return Err(anyhow::anyhow!("combined file: bad magic"));
    }
    let hdr = CombinedHeader {
        layer:            u32::from_le_bytes(hdr_buf[4..8].try_into().unwrap()),
        n_experts:        u32::from_le_bytes(hdr_buf[8..12].try_into().unwrap()),
        gate_dtype:       u32::from_le_bytes(hdr_buf[12..16].try_into().unwrap()),
        up_dtype:         u32::from_le_bytes(hdr_buf[16..20].try_into().unwrap()),
        down_dtype:       u32::from_le_bytes(hdr_buf[20..24].try_into().unwrap()),
        gate_record_len:  u32::from_le_bytes(hdr_buf[24..28].try_into().unwrap()),
        up_record_len:    u32::from_le_bytes(hdr_buf[28..32].try_into().unwrap()),
        down_record_len:  u32::from_le_bytes(hdr_buf[32..36].try_into().unwrap()),
        padded_block_len: u32::from_le_bytes(hdr_buf[36..40].try_into().unwrap()),
    };
    Ok((f, hdr))
}

/// Read one expert's block using an already-open file + its cached header.
/// Sector-aligned for FILE_FLAG_NO_BUFFERING.
pub fn read_expert_combined_at(
    f: &mut File, hdr: &CombinedHeader, expert_idx: usize,
) -> Result<Vec<u8>, anyhow::Error> {
    if expert_idx as u32 >= hdr.n_experts {
        return Err(anyhow::anyhow!("combined: expert {expert_idx} >= {}", hdr.n_experts));
    }
    let padded = hdr.padded_block_len as usize;
    let off = COMBINED_HEADER_LEN as u64 + expert_idx as u64 * padded as u64;
    f.seek(SeekFrom::Start(off))?;
    // Overallocate for potential sector-padding (bench/test paths only).
    let mut block = vec![0u8; padded];
    f.read_exact(&mut block)?;
    Ok(block)
}

/// Read `[range.start, range.end)` of one expert's combined block directly
/// into `dst` (`dst` is typically a slice over a USM buffer,
/// `sycl::malloc_shared` — CPU-writable). When `FILE_FLAG_NO_BUFFERING` is
/// active (Windows), every read must be sector-aligned: file offset, buffer
/// address, AND read size must all be multiples of `SECTOR_SIZE` (4096).
/// `dst.len()` may be larger than `range.end - range.start` — only the first
/// `padded_len` bytes are populated (extra bytes are untouched).
pub fn read_expert_combined_into(
    f: &mut File, hdr: &CombinedHeader, expert_idx: usize,
    range: std::ops::Range<usize>, dst: &mut [u8],
) -> Result<(), anyhow::Error> {
    if expert_idx as u32 >= hdr.n_experts {
        return Err(anyhow::anyhow!("combined: expert {expert_idx} >= {}", hdr.n_experts));
    }
    debug_assert!(range.end <= hdr.padded_block_len as usize);
    let data_len = range.end - range.start;
    // FILE_FLAG_NO_BUFFERING: read size must be a sector multiple.
    let padded_len = align_sector(data_len);
    debug_assert!(dst.len() >= padded_len, "dst too small: {} < {padded_len}", dst.len());

    // Sector-alignment checks (critical for FILE_FLAG_NO_BUFFERING).
    debug_assert!(dst.as_ptr() as usize % SECTOR_SIZE == 0,
        "dst not sector-aligned: {:p}", dst.as_ptr());
    let file_off = COMBINED_HEADER_LEN as u64 + expert_idx as u64 * hdr.padded_block_len as u64 + range.start as u64;
    debug_assert!(file_off % SECTOR_SIZE as u64 == 0,
        "file offset not sector-aligned: {file_off}");

    f.seek(SeekFrom::Start(file_off))?;
    #[cfg(all(target_os = "linux", target_arch = "x86_64"))]
    if STORE_DIRECT_IO.load(Ordering::Acquire) {
        // O_DIRECT handle (`open_combined`): the kernel pins the destination pages for the DMA, which
        // fails with EFAULT on xe USM/BO mappings (the pinned host tier, its staging slots) -> read into
        // a page-aligned anonymous bounce buffer, then copy (a buffered read copies out of the page cache
        // the same way, so the copy count is unchanged).
        DIRECT_BOUNCE.with(|b| -> Result<(), anyhow::Error> {
            let mut b = b.borrow_mut();
            if b.len() < padded_len + SECTOR_SIZE {
                b.resize(padded_len + SECTOR_SIZE, 0);
            }
            let off = b.as_ptr().align_offset(SECTOR_SIZE);
            f.read_exact(&mut b[off..off + padded_len])?;
            dst[..padded_len].copy_from_slice(&b[off..off + padded_len]);
            Ok(())
        })?;
    } else {
        f.read_exact(&mut dst[..padded_len])?;
    }
    #[cfg(not(all(target_os = "linux", target_arch = "x86_64")))]
    f.read_exact(&mut dst[..padded_len])?;
    DISK_BYTES_READ.fetch_add(padded_len as u64, Ordering::Relaxed);
    DECODE_READ_BYTES.fetch_add(padded_len as u64, Ordering::Relaxed);
    #[cfg(test)]
    DECODE_READ_BYTES_TL.with(|c| c.set(c.get() + padded_len as u64));
    DISK_READ_COUNT.fetch_add(1, Ordering::Relaxed);
    Ok(())
}

/// Read one expert's combined block (gate+up+down SOA, 64B aligned) from
/// the combined per-layer file, opening it fresh each call. Convenience for
/// one-off/test callers; hot paths should use `open_combined` +
/// `read_expert_combined_at` and cache the handle themselves.
pub fn read_expert_combined(
    dir: &Path, layer: usize, expert_idx: usize,
) -> Result<(CombinedHeader, Vec<u8>), anyhow::Error> {
    let (mut f, hdr) = open_combined(dir, layer)?;
    let block = read_expert_combined_at(&mut f, &hdr, expert_idx)?;
    Ok((hdr, block))
}

/// Compute where a sharded prefetch's first-stage read should stop, snapped
/// to the nearest plane boundary (end of gate, end of gate+up, or 0) to
/// `frac * padded_block_len` — see the plan doc's "sliced prefetch protocol" section.
/// Snapping to a plane boundary (rather than an arbitrary byte offset) keeps
/// `loaded_planes` a clean 3-bit mask with no "half a plane" states.
pub fn partial_read_boundary(hdr: &CombinedHeader, frac: f64) -> usize {
    let target = (hdr.padded_block_len as f64 * frac) as usize;
    let candidates = [
        0usize,
        hdr.gate_record_len as usize,
        hdr.gate_record_len as usize + hdr.up_record_len as usize,
        hdr.padded_block_len as usize, // full block: f64→1.0 snaps here → no completion read
    ];
    *candidates
        .iter()
        .min_by_key(|&&c| (c as i64 - target as i64).unsigned_abs())
        .unwrap()
}

/// Convert old per-kind `.soa` files for one layer into the new combined
/// format.  Returns the CombinedHeader for use by the caller.
pub fn convert_layer_to_combined(dir: &Path, layer: usize) -> Result<CombinedHeader, anyhow::Error> {
    let path = combined_file_path(dir, layer);
    if path.exists() { std::fs::remove_file(&path)?; }

    // Read old per-kind files
    let (gate_hdr, gate_payload) = read_layer_soa_concat(dir, layer, ExpertKind::Gate)?;
    let (up_hdr,   up_payload)   = read_layer_soa_concat(dir, layer, ExpertKind::Up)?;
    let (down_hdr, down_payload) = read_layer_soa_concat(dir, layer, ExpertKind::Down)?;

    let n_experts = gate_hdr.n_experts as usize;
    let gate_rec = gate_hdr.record_len as usize;
    let up_rec   = up_hdr.record_len as usize;
    let down_rec = down_hdr.record_len as usize;
    let padded   = align_sector(gate_rec + up_rec + down_rec);

    let mut out = Vec::with_capacity(COMBINED_HEADER_LEN + n_experts * padded);
    out.extend_from_slice(COMBINED_MAGIC);
    out.extend_from_slice(&(layer as u32).to_le_bytes());
    out.extend_from_slice(&(n_experts as u32).to_le_bytes());
    out.extend_from_slice(&gate_hdr.dtype.to_le_bytes());
    out.extend_from_slice(&up_hdr.dtype.to_le_bytes());
    out.extend_from_slice(&down_hdr.dtype.to_le_bytes());
    out.extend_from_slice(&(gate_rec as u32).to_le_bytes());
    out.extend_from_slice(&(up_rec as u32).to_le_bytes());
    out.extend_from_slice(&(down_rec as u32).to_le_bytes());
    out.extend_from_slice(&(padded as u32).to_le_bytes());
    out.extend_from_slice(&0u32.to_le_bytes()); // crc placeholder
    // Pad header to COMBINED_HEADER_LEN (4096) for sector-aligned reads.
    debug_assert!(out.len() <= COMBINED_HEADER_LEN);
    out.resize(COMBINED_HEADER_LEN, 0u8);

    for e in 0..n_experts {
        let goff = e * gate_rec;
        let uoff = e * up_rec;
        let doff = e * down_rec;
        out.extend_from_slice(&gate_payload[goff..goff + gate_rec]);
        out.extend_from_slice(&up_payload[uoff..uoff + up_rec]);
        out.extend_from_slice(&down_payload[doff..doff + down_rec]);
        // pad to 64-byte alignment
        let written = gate_rec + up_rec + down_rec;
        let pad = padded - written;
        out.extend(std::iter::repeat_n(0u8, pad));
    }

    let crc = crc32(&out[COMBINED_HEADER_LEN..]);
    // CRC placeholder is at byte offset 40 (the last u32 before header padding),
    // not at the end of the padded header.
    out[COMBINED_HEADER_DATA_LEN - 4..COMBINED_HEADER_DATA_LEN].copy_from_slice(&crc.to_le_bytes());

    let mut f = File::create(&path)?;
    f.write_all(&out)?;
    f.flush()?;

    let hdr = CombinedHeader {
        layer: layer as u32, n_experts: n_experts as u32,
        gate_dtype: gate_hdr.dtype, up_dtype: up_hdr.dtype, down_dtype: down_hdr.dtype,
        gate_record_len: gate_rec as u32, up_record_len: up_rec as u32,
        down_record_len: down_rec as u32, padded_block_len: padded as u32,
    };
    Ok(hdr)
}

/// Test-only fixture writer: builds a `.soa` file directly from raw AOS
/// bytes (bypassing `GgufFile`/`WeightCache`), for `expert_host_pool`'s
/// `HostSoaPool` round-trip tests. `experts_aos` is only the conversion-time
/// source — the on-disk layout is SOA planes only (no AOS) so
/// `read_expert_record` reads it identically.
#[cfg(test)]
pub(crate) fn write_expert_record_file_for_test(
    dir: &Path,
    layer: usize,
    kind: ExpertKind,
    dtype: u32,
    experts_aos: &[Vec<u8>],
) -> Result<(), anyhow::Error> {
    let mut payload = Vec::new();
    let mut record_len = 0usize;
    for (i, aos) in experts_aos.iter().enumerate() {
        let this_record_len = append_soa_only(&mut payload, aos, dtype, layer)?;
        if i == 0 {
            record_len = this_record_len;
        }
    }

    let mut out = Vec::with_capacity(SOA_FILE_HEADER_LEN + payload.len());
    out.extend_from_slice(FILE_MAGIC);
    out.extend_from_slice(&FORMAT_VERSION.to_le_bytes());
    out.extend_from_slice(&(layer as u32).to_le_bytes());
    out.push(kind.tag());
    out.extend_from_slice(&(dtype).to_le_bytes());
    out.extend_from_slice(&(experts_aos.len() as u32).to_le_bytes());
    out.extend_from_slice(&(record_len as u32).to_le_bytes());
    out.extend_from_slice(&crc32(&payload).to_le_bytes());
    out.extend_from_slice(&payload);

    std::fs::create_dir_all(dir)?;
    std::fs::write(file_path(dir, layer, kind), out)?;
    Ok(())
}

/// Test-only fixture writer: builds a `.combined_expt` file directly from
/// raw AOS bytes for a single layer (gate_up + down; Gemma4 has no separate
/// `up` kind, so `up_rec` is always 0 here), bypassing `GgufFile`/
/// `WeightCache`/`convert_layer_direct_to_combined`'s GGUF-tensor-lookup path
/// entirely. Mirrors `write_expert_record_file_for_test`'s per-kind `.soa`
/// writer but produces the on-disk shape `Gemma4SlotPool` (via
/// `expert_ssd_store::open_combined`/`read_expert_combined_into`) actually
/// reads, letting `expert_slot_pool`'s tests build a synthetic store without
/// needing a real GGUF file.
#[cfg(test)]
pub(crate) fn write_combined_record_file_for_test(
    dir: &Path,
    layer: usize,
    n_experts: usize,
    gate_up_dtype: u32,
    gate_up_aos: &[Vec<u8>],
    down_dtype: u32,
    down_aos: &[Vec<u8>],
) -> Result<CombinedHeader, anyhow::Error> {
    assert_eq!(gate_up_aos.len(), n_experts);
    assert_eq!(down_aos.len(), n_experts);
    std::fs::create_dir_all(dir)?;

    let mut gate_payload = Vec::new();
    let mut gate_rec = 0usize;
    for (i, aos) in gate_up_aos.iter().enumerate() {
        let len = append_soa_only(&mut gate_payload, aos, gate_up_dtype, layer)?;
        if i == 0 { gate_rec = len; }
    }
    let mut down_payload = Vec::new();
    let mut down_rec = 0usize;
    for (i, aos) in down_aos.iter().enumerate() {
        let len = append_soa_only(&mut down_payload, aos, down_dtype, layer)?;
        if i == 0 { down_rec = len; }
    }
    let up_rec = 0usize;
    let padded = align_sector(gate_rec + up_rec + down_rec);

    let path = combined_file_path(dir, layer);
    let mut out = Vec::with_capacity(COMBINED_HEADER_LEN + n_experts * padded);
    out.extend_from_slice(COMBINED_MAGIC);
    out.extend_from_slice(&(layer as u32).to_le_bytes());
    out.extend_from_slice(&(n_experts as u32).to_le_bytes());
    out.extend_from_slice(&gate_up_dtype.to_le_bytes());
    out.extend_from_slice(&0u32.to_le_bytes()); // up_dtype: none for Gemma4
    out.extend_from_slice(&down_dtype.to_le_bytes());
    out.extend_from_slice(&(gate_rec as u32).to_le_bytes());
    out.extend_from_slice(&(up_rec as u32).to_le_bytes());
    out.extend_from_slice(&(down_rec as u32).to_le_bytes());
    out.extend_from_slice(&(padded as u32).to_le_bytes());
    out.extend_from_slice(&0u32.to_le_bytes()); // crc placeholder
    debug_assert!(out.len() <= COMBINED_HEADER_LEN);
    out.resize(COMBINED_HEADER_LEN, 0u8);

    for e in 0..n_experts {
        let goff = e * gate_rec;
        let doff = e * down_rec;
        out.extend_from_slice(&gate_payload[goff..goff + gate_rec]);
        out.extend_from_slice(&down_payload[doff..doff + down_rec]);
        let written = gate_rec + up_rec + down_rec;
        out.extend(std::iter::repeat_n(0u8, padded - written));
    }

    let crc = crc32(&out[COMBINED_HEADER_LEN..]);
    out[COMBINED_HEADER_DATA_LEN - 4..COMBINED_HEADER_DATA_LEN].copy_from_slice(&crc.to_le_bytes());

    let mut f = File::create(&path)?;
    f.write_all(&out)?;
    f.flush()?;

    Ok(CombinedHeader {
        layer: layer as u32, n_experts: n_experts as u32,
        gate_dtype: gate_up_dtype, up_dtype: 0, down_dtype,
        gate_record_len: gate_rec as u32, up_record_len: up_rec as u32,
        down_record_len: down_rec as u32, padded_block_len: padded as u32,
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    // Synthetic Q4_K expert bytes: 144 bytes/block, use a small nrows*ncols so
    // one "expert" is a handful of blocks — enough to exercise the split.
    fn synth_q4k_expert(n_blocks: usize) -> Vec<u8> {
        (0..n_blocks * 144).map(|i| (i % 251) as u8).collect()
    }

    #[laiath_test_macros::laiath_test(
        wl="ALL", suite="Pre-Checkin,CI", tier="T1", status="active", needs_gpu="no",
        model="model-agnostic", feature="moe-ssd-offload", exe="none", api="none",
        judgment="deterministic-assert",
    )]
    #[test]
    fn mc5_offload_masks_moe_ssd() {
        assert!(!moe_ssd_predicate(false, false));
        assert!(!moe_ssd_predicate(false, true));
        assert!(moe_ssd_predicate(true, false));
        assert!(!moe_ssd_predicate(true, true));
    }

    #[laiath_test_macros::laiath_test(
        wl="ALL", suite="Pre-Checkin,CI", tier="T1", status="active", needs_gpu="no",
        model="model-agnostic", feature="moe-ssd-offload", exe="none", api="none",
        judgment="deterministic-assert",
    )]
    #[test]
    fn mc5_offload_flag_set_once_no_latch() {
        let cell: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
        // An early read gives false and must leave the cell empty (no latch).
        assert!(!flag_get(&cell));
        assert!(cell.get().is_none());
        assert!(install_flag_into(&cell, true).is_ok());
        assert!(flag_get(&cell));
        assert!(install_flag_into(&cell, true).is_ok());
        assert!(install_flag_into(&cell, false).is_err());
        assert!(flag_get(&cell));
    }

    #[laiath_test_macros::laiath_test(
        wl="ALL", suite="Pre-Checkin,CI", tier="T1", status="active", needs_gpu="no",
        model="model-agnostic", feature="moe-ssd-offload", exe="none", api="none",
        judgment="deterministic-assert",
    )]
    #[test]
    fn mc5_offload_generic_decision_off() {
        let d_on = legacy_decision(Some("1"), Some("1"), Some("1"));
        assert!(d_on.offload && d_on.substitution && d_on.prefill_arena && d_on.legacy_substitution);
        let off = generic_decision_under_mc5(d_on, true);
        assert!(!off.offload && !off.substitution && !off.prefill_arena && !off.legacy_substitution);
        assert_eq!(generic_decision_under_mc5(d_on, false), d_on);
    }

    #[laiath_test_macros::laiath_test(
        wl="ALL", suite="Pre-Checkin,CI", tier="T1", status="active", needs_gpu="no",
        model="model-agnostic", feature="moe-ssd-offload", exe="none", api="none",
        judgment="deterministic-assert",
    )]
    #[test]
    fn expert_tiers_env_defaults() {
        // unset -> defaults
        assert!(parse_dgpu_tiers(None));
        assert_eq!(parse_host_tier_mb(None, HOST_TIER_MB_DEFAULT), 8192);
        assert_eq!(parse_host_tier_mb(None, HOST_TIER_MB_DEFAULT_QWEN4EXP), 14217);
        assert!(parse_prefill_from_tiers(None));
        // explicit values
        assert!(!parse_dgpu_tiers(Some("0")));
        assert!(parse_dgpu_tiers(Some("1")));
        assert_eq!(parse_host_tier_mb(Some("0"), HOST_TIER_MB_DEFAULT), 0);
        assert_eq!(parse_host_tier_mb(Some("4096"), HOST_TIER_MB_DEFAULT), 4096);
        assert_eq!(parse_host_tier_mb(Some("junk"), HOST_TIER_MB_DEFAULT), 8192);
        assert!(!parse_prefill_from_tiers(Some("0")));
        assert!(parse_prefill_from_tiers(Some("1")));
    }

    #[laiath_test_macros::laiath_test(
        wl="ALL", suite="Pre-Checkin,CI", tier="T1", status="active", needs_gpu="no",
        model="model-agnostic", feature="moe-ssd-offload", exe="none", api="none",
        judgment="deterministic-assert",
    )]
    #[test]
    fn record_round_trip_matches_split_q4k() {
        let aos = synth_q4k_expert(4);
        let mut payload = Vec::new();
        let record_len = append_soa_only(&mut payload, &aos, 12, 0).unwrap();

        // SOA-only: no AOS-sized slack anywhere in the record — it must be
        // exactly the concatenated SOA planes, nothing more.
        let (d, dmin, sc, qs) = split_q4k_to_soa(&aos);
        let mut expect = Vec::new();
        expect.extend_from_slice(&d);
        expect.extend_from_slice(&dmin);
        expect.extend_from_slice(&sc);
        expect.extend_from_slice(&qs);
        assert_eq!(payload, expect);
        assert_eq!(record_len, expect.len());
        assert!(
            record_len < aos.len() + expect.len(),
            "record must not also carry the raw AOS bytes (record_len={record_len}, aos.len()={})",
            aos.len()
        );
    }

    #[laiath_test_macros::laiath_test(
        wl="ALL", suite="Pre-Checkin,CI", tier="T1", status="active", needs_gpu="no",
        model="model-agnostic", feature="moe-ssd-offload", exe="none", api="none",
        judgment="deterministic-assert",
    )]
    #[test]
    fn unsupported_dtype_returns_error_not_aos_fallback() {
        let aos = synth_q4k_expert(2);
        let mut payload = Vec::new();
        let err = append_soa_only(&mut payload, &aos, 999, 0).unwrap_err();
        assert!(err.to_string().contains("unsupported dtype"));
        assert!(payload.is_empty(), "no bytes (AOS or otherwise) may be written on an unsupported dtype");
    }

    #[laiath_test_macros::laiath_test(
        wl="ALL", suite="Pre-Checkin,CI", tier="T1", status="active", needs_gpu="no",
        model="model-agnostic", feature="moe-ssd-offload", exe="none", api="none",
        judgment="deterministic-assert",
    )]
    #[test]
    fn on_disk_file_size_has_no_aos_slack() {
        let dir = std::env::temp_dir().join(format!("essd_filesize_test_{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);

        let n_experts = 3;
        // append_soa_only requires all experts in a file to share one record_len,
        // so use a uniform block count for this size check.
        let experts: Vec<Vec<u8>> = (0..n_experts).map(|_| synth_q4k_expert(4)).collect();
        write_expert_record_file_for_test(&dir, 0, ExpertKind::Gate, 12, &experts).unwrap();

        let mut expect_payload = Vec::new();
        let record_len = append_soa_only(&mut expect_payload, &experts[0], 12, 0).unwrap();

        let file_len = std::fs::metadata(file_path(&dir, 0, ExpertKind::Gate)).unwrap().len() as usize;
        assert_eq!(
            file_len,
            SOA_FILE_HEADER_LEN + n_experts * record_len,
            "on-disk file must be EXACTLY header + n_experts*record_len — any extra bytes \
             would mean AOS (or other) slack snuck into the SOA-only format"
        );

        // Reading it back must byte-match the concatenated SOA-only payload
        // (already covered functionally by record_round_trip_matches_split_q4k
        // for a single record; this confirms the same holds across the whole
        // multi-expert on-disk file via the bulk reader).
        let (header, payload) = read_layer_soa_concat(&dir, 0, ExpertKind::Gate).unwrap();
        assert_eq!(header.n_experts as usize, n_experts);
        assert_eq!(header.record_len as usize, record_len);
        assert_eq!(payload.len(), n_experts * record_len);
        for (i, expert) in experts.iter().enumerate() {
            let mut expect = Vec::new();
            append_soa_only(&mut expect, expert, 12, 0).unwrap();
            assert_eq!(&payload[i * record_len..(i + 1) * record_len], &expect[..]);
        }

        let _ = std::fs::remove_dir_all(&dir);
    }

    #[laiath_test_macros::laiath_test(
        wl="ALL", suite="Pre-Checkin,CI", tier="T1", status="active", needs_gpu="no",
        model="model-agnostic", feature="moe-ssd-offload", exe="none", api="none",
        judgment="deterministic-assert",
    )]
    #[test]
    fn partial_read_boundary_snaps_to_plane_edges() {
        let hdr = CombinedHeader {
            layer: 0, n_experts: 1,
            gate_dtype: 12, up_dtype: 12, down_dtype: 12,
            gate_record_len: 600, up_record_len: 600, down_record_len: 600,
            padded_block_len: 1792, // align64(1800)
        };
        // frac=0 -> boundary 0
        assert_eq!(partial_read_boundary(&hdr, 0.0), 0);
        // frac=0.333 -> ~597, closest to gate_record_len=600
        assert_eq!(partial_read_boundary(&hdr, 0.333), 600);
        // frac=0.667 -> ~1195, closest to gate+up=1200
        assert_eq!(partial_read_boundary(&hdr, 0.667), 1200);
        // frac=1.0 -> the full-block candidate (padded_block_len)
        assert_eq!(partial_read_boundary(&hdr, 1.0), 1792);
    }

    // Synthetic Q5_1 AOS bytes for one expert: 24 bytes/block
    // (2B d + 2B m + 4B qh + 16B qs), each plane tagged with a distinct byte
    // pattern per block AND per expert (`expert_seed`) so a mis-split or a
    // mis-ordered concat (wrong expert's bytes at a given offset) would both
    // be caught, matching `split_q5_1_to_soa`'s field order `d, m, qh, qs`.
    fn synth_q5_1_expert(expert_seed: u8, n_blocks: usize) -> Vec<u8> {
        let mut out = Vec::with_capacity(n_blocks * 24);
        for blk in 0..n_blocks {
            let tag = expert_seed.wrapping_add(blk as u8);
            out.push(0xA0u8.wrapping_add(tag));
            out.push(0xA1u8.wrapping_add(tag));
            out.push(0xB0u8.wrapping_add(tag));
            out.push(0xB1u8.wrapping_add(tag));
            for k in 0..4u8 {
                out.push(0xC0u8.wrapping_add(tag).wrapping_add(k));
            }
            for k in 0..16u8 {
                out.push(0xD0u8.wrapping_add(tag).wrapping_add(k));
            }
        }
        out
    }

    #[laiath_test_macros::laiath_test(
        wl="ALL", suite="Pre-Checkin,CI", tier="T1", status="active", needs_gpu="no",
        model="model-agnostic", feature="moe-ssd-offload", exe="none", api="none",
        judgment="deterministic-assert",
    )]
    #[test]
    fn append_soa_only_iq4xs_record_is_verbatim() {
        // 2 IQ4_XS blocks (136 B each).
        let src: Vec<u8> = (0..272usize).map(|i| (i * 7 + 3) as u8).collect();
        let mut out = vec![0xEEu8; 5]; // pre-existing prefix must be preserved
        let n = append_soa_only(&mut out, &src, 23, 0).unwrap();
        assert_eq!(n, 272);
        assert_eq!(&out[..5], &[0xEEu8; 5]);
        assert_eq!(&out[5..], &src[..]);
        let err = append_soa_only(&mut out, &src, 99, 0).unwrap_err();
        assert!(err.to_string().contains("unsupported dtype 99"), "{err}");
    }

    #[laiath_test_macros::laiath_test(
        wl="ALL", suite="Pre-Checkin,CI", tier="T1", status="active", needs_gpu="no",
        model="model-agnostic", feature="moe-ssd-offload", exe="none", api="none",
        judgment="deterministic-assert",
    )]
    #[test]
    fn qwen4_band_record_lens() {
        use crate::model::weight_util::tensor_byte_size_for_dtype;
        // Per-expert [2048,512] = 4096 blocks of 256 values.
        let n_elem = 2048usize * 512;
        let rec_len = |dtype: u32| -> usize {
            let bytes = tensor_byte_size_for_dtype(dtype, n_elem);
            let aos = vec![0u8; bytes];
            let mut out = Vec::new();
            append_soa_only(&mut out, &aos, dtype, 0).unwrap()
        };
        let (iq4, q4, q5, q6) = (rec_len(23), rec_len(12), rec_len(13), rec_len(14));
        assert_eq!(iq4 + iq4 + q5, 557056 + 557056 + 720896);
        assert_eq!(q4 + q4 + q5, 1900544);
        assert_eq!(q5 + q5 + q6, 2301952);
    }

    #[laiath_test_macros::laiath_test(
        wl="ALL", suite="Pre-Checkin,CI", tier="T1", status="active", needs_gpu="no",
        model="model-agnostic", feature="moe-ssd-offload", exe="none", api="none",
        judgment="deterministic-assert",
    )]
    #[test]
    fn geometry_tag_iq4xs_vs_q4k_differs() {
        use crate::model::gguf::TensorInfo;
        use std::collections::HashMap;
        let n_experts = 4usize;
        let build = |gate_up_dtype: u32| -> GgufFile {
            let mut tensors = Vec::new();
            let mut tensor_map = HashMap::new();
            for (suffix, dtype) in [("gate", gate_up_dtype), ("up", gate_up_dtype), ("down", 13u32)] {
                let name = format!("blk.0.ffn_{suffix}_exps.weight");
                tensor_map.insert(name.clone(), tensors.len());
                tensors.push(TensorInfo {
                    name,
                    n_dims: 3,
                    dims: vec![2048, 512, n_experts as u64],
                    dtype,
                    offset: 0,
                    n_elements: 2048 * 512 * n_experts as u64,
                    shard: 0,
                });
            }
            GgufFile {
                path: PathBuf::from("in-memory.gguf"),
                version: 3,
                metadata: HashMap::new(),
                tensors,
                tensor_map,
                data_offset: 0,
                alignment: 32,
                shards: Vec::new(),
            }
        };
        let t_iq4 = geometry_tag(&build(23), 1, n_experts);
        let t_q4 = geometry_tag(&build(12), 1, n_experts);
        assert_ne!(t_iq4, t_q4);
        assert_eq!(t_iq4, geometry_tag(&build(23), 1, n_experts));
    }

    #[laiath_test_macros::laiath_test(
        wl="ALL", suite="Pre-Checkin,CI", tier="T1", status="active", needs_gpu="no",
        model="model-agnostic", feature="moe-ssd-offload", exe="none", api="none",
        judgment="deterministic-assert",
    )]
    #[test]
    fn append_soa_only_dtype7_q5_1_plane_layout_and_length() {
        let n_experts = 3usize;
        let n_blocks_per_expert = 4usize;
        let experts: Vec<Vec<u8>> = (0..n_experts)
            .map(|e| synth_q5_1_expert((e * 17) as u8, n_blocks_per_expert))
            .collect();

        let mut payload = Vec::new();
        let mut record_len = 0usize;
        for (i, aos) in experts.iter().enumerate() {
            let this_len = append_soa_only(&mut payload, aos, 7, 0).unwrap();
            if i == 0 { record_len = this_len; }
            assert_eq!(this_len, record_len, "all experts must share one record_len");
        }

        // (a) total length: n_experts * (2+2+4+16) * n_blocks_per_expert.
        let expected_record_len = (2 + 2 + 4 + 16) * n_blocks_per_expert;
        assert_eq!(record_len, expected_record_len);
        assert_eq!(payload.len(), n_experts * expected_record_len);

        // (b) plane order within each expert's record is d, m, qh, qs
        // (matching `Q5_1SoaExperts`'s field order), verified via the
        // distinct per-plane byte-pattern tags.
        let d_len = 2 * n_blocks_per_expert;
        let m_len = 2 * n_blocks_per_expert;
        let qh_len = 4 * n_blocks_per_expert;
        let qs_len = 16 * n_blocks_per_expert;
        for e in 0..n_experts {
            let rec = &payload[e * record_len..(e + 1) * record_len];
            let (d, rest) = rec.split_at(d_len);
            let (m, rest) = rest.split_at(m_len);
            let (qh, qs) = rest.split_at(qh_len);
            assert_eq!(qh.len(), qh_len);
            assert_eq!(qs.len(), qs_len);

            for blk in 0..n_blocks_per_expert {
                let tag = (e as u8).wrapping_mul(17).wrapping_add(blk as u8);
                assert_eq!(d[blk * 2], 0xA0u8.wrapping_add(tag), "expert {e} d block {blk} byte0");
                assert_eq!(d[blk * 2 + 1], 0xA1u8.wrapping_add(tag), "expert {e} d block {blk} byte1");
                assert_eq!(m[blk * 2], 0xB0u8.wrapping_add(tag), "expert {e} m block {blk} byte0");
                assert_eq!(m[blk * 2 + 1], 0xB1u8.wrapping_add(tag), "expert {e} m block {blk} byte1");
                for k in 0..4 {
                    assert_eq!(
                        qh[blk * 4 + k],
                        0xC0u8.wrapping_add(tag).wrapping_add(k as u8),
                        "expert {e} qh block {blk} byte {k}"
                    );
                }
                for k in 0..16 {
                    assert_eq!(
                        qs[blk * 16 + k],
                        0xD0u8.wrapping_add(tag).wrapping_add(k as u8),
                        "expert {e} qs block {blk} byte {k}"
                    );
                }
            }
        }
    }

    #[laiath_test_macros::laiath_test(
        wl="ALL", suite="Pre-Checkin,CI", tier="T1", status="active", needs_gpu="no",
        model="model-agnostic", feature="moe-ssd-offload", exe="none", api="none",
        judgment="deterministic-assert",
    )]
    #[test]
    fn manifest_gates_reconversion() {
        let dir = std::env::temp_dir().join(format!(
            "essd_test_{}",
            std::process::id()
        ));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).unwrap();

        let tag = [7u8; 32];
        assert_eq!(manifest_matches(&dir, &tag, 4), None);
        write_manifest(&dir, &tag, 4).unwrap();
        assert_eq!(manifest_matches(&dir, &tag, 4), Some(true));
        assert_eq!(manifest_matches(&dir, &tag, 5), Some(false));
        let other_tag = [8u8; 32];
        assert_eq!(manifest_matches(&dir, &other_tag, 4), Some(false));

        let _ = std::fs::remove_dir_all(&dir);
    }

    // ---- S1 quality WP1: MiniCPM5 Q3_K AoS record kind ----

    // Three synthetic tensors of `n` experts x `mat` bytes, distinct per matrix/expert/byte.
    fn synth_aos_tensors(n: usize, mat: usize) -> [Vec<u8>; 3] {
        let mk = |salt: usize| -> Vec<u8> {
            (0..n * mat).map(|i| ((i / mat) * 7 + i * 3 + salt) as u8).collect()
        };
        [mk(1), mk(101), mk(201)]
    }

    #[laiath_test_macros::laiath_test(
        wl="ALL", suite="Pre-Checkin,CI", tier="T1", status="active", needs_gpu="no",
        model="model-agnostic", feature="moe-ssd-offload", exe="none", api="none",
        judgment="deterministic-assert",
    )]
    #[test]
    fn aos_q3k_record_roundtrip() {
        let dir = tmp_dir("aos_roundtrip");
        std::fs::create_dir_all(&dir).unwrap();
        let (n, mat) = (MC5_AOS_N_EXPERTS, 64usize);
        let [g, u, d] = synth_aos_tensors(n, mat);
        let path = aos_q3k_file_path(&dir, 5);
        assert!(path.ends_with("l005.aos"));
        write_aos_q3k_layer(&path, n, mat, &g, &u, &d).unwrap();

        let h = read_aos_q3k_header(&path).unwrap();
        assert_eq!(h.n_experts as usize, n);
        assert_eq!(h.record_bytes as usize, 3 * mat);
        let payload = read_aos_q3k_layer(&dir, 5).unwrap();
        assert_eq!(payload.len(), n * 3 * mat);
        for e in 0..n {
            let rec = &payload[e * 3 * mat..(e + 1) * 3 * mat];
            assert_eq!(&rec[..mat], &g[e * mat..(e + 1) * mat], "gate e{e}");
            assert_eq!(&rec[mat..2 * mat], &u[e * mat..(e + 1) * mat], "up e{e}");
            assert_eq!(&rec[2 * mat..], &d[e * mat..(e + 1) * mat], "down e{e}");
        }
        // Contract constants.
        assert_eq!(MC5_AOS_RECORD_BYTES, 1_351_680);
        assert_eq!(AOS_Q3K_HEADER_LEN, 28);
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[laiath_test_macros::laiath_test(
        wl="ALL", suite="Pre-Checkin,CI", tier="T1", status="active", needs_gpu="no",
        model="model-agnostic", feature="moe-ssd-offload", exe="none", api="none",
        judgment="deterministic-assert",
    )]
    #[test]
    fn aos_q3k_tmp_name_per_process() {
        let dir = tmp_dir("aos_tmp_name");
        std::fs::create_dir_all(&dir).unwrap();
        let (n, mat) = (4usize, 16usize);
        let [g, u, d] = synth_aos_tensors(n, mat);
        let path = aos_q3k_file_path(&dir, 2);
        let tmp = aos_q3k_tmp_path(&path);
        let pid = std::process::id().to_string();
        assert!(tmp.to_string_lossy().ends_with(&format!("aostmp.{pid}")), "{tmp:?}");
        assert_ne!(tmp, path);
        write_aos_q3k_layer(&path, n, mat, &g, &u, &d).unwrap();
        assert!(!tmp.exists(), "tmp left behind");
        let payload = read_aos_q3k_layer(&dir, 2).unwrap();
        let mut want = Vec::new();
        for e in 0..n {
            want.extend_from_slice(&g[e * mat..(e + 1) * mat]);
            want.extend_from_slice(&u[e * mat..(e + 1) * mat]);
            want.extend_from_slice(&d[e * mat..(e + 1) * mat]);
        }
        assert_eq!(payload, want);
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[laiath_test_macros::laiath_test(
        wl="ALL", suite="Pre-Checkin,CI", tier="T1", status="active", needs_gpu="no",
        model="model-agnostic", feature="moe-ssd-offload", exe="none", api="none",
        judgment="deterministic-assert",
    )]
    #[test]
    fn aos_q3k_store_rejects_bad_magic() {
        let dir = tmp_dir("aos_bad_magic");
        std::fs::create_dir_all(&dir).unwrap();
        let (n, mat) = (4usize, 16usize);
        let [g, u, d] = synth_aos_tensors(n, mat);
        let path = aos_q3k_file_path(&dir, 1);
        write_aos_q3k_layer(&path, n, mat, &g, &u, &d).unwrap();
        // Positive control: the unmutated file reads fine.
        assert!(read_aos_q3k_layer(&dir, 1).is_ok());
        let mut bytes = std::fs::read(&path).unwrap();
        bytes[0] ^= 0xFF;
        std::fs::write(&path, &bytes).unwrap();
        let err = read_aos_q3k_layer(&dir, 1).unwrap_err();
        assert!(err.to_string().contains("bad magic"), "{err}");
        // Truncated file is rejected by the length check.
        bytes[0] ^= 0xFF;
        bytes.pop();
        std::fs::write(&path, &bytes).unwrap();
        assert!(read_aos_q3k_layer(&dir, 1).is_err());
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[laiath_test_macros::laiath_test(
        wl="ALL", suite="Pre-Checkin,CI", tier="T1", status="active", needs_gpu="no",
        model="model-agnostic", feature="moe-ssd-offload", exe="none", api="none",
        judgment="deterministic-assert",
    )]
    #[test]
    fn soa_format_unchanged_for_qwen_dtypes() {
        // Hand-written Q4_K reference (block 144 B = d2 | dmin2 | sc12 | qs128),
        // independent of split_q4k_to_soa: planes d, dmin, sc, qs concatenated.
        let n_blocks = 2usize;
        let aos = synth_q4k_expert(n_blocks);
        let mut expect = Vec::new();
        for (lo, hi) in [(0usize, 2usize), (2, 4), (4, 16), (16, 144)] {
            for b in 0..n_blocks {
                expect.extend_from_slice(&aos[b * 144 + lo..b * 144 + hi]);
            }
        }
        let mut out = Vec::new();
        let rec = append_soa_only(&mut out, &aos, 12, 0).unwrap();
        assert_eq!(rec, 2 * 144);
        assert_eq!(out, expect);
        assert_eq!(crc32(&out), crc32(&expect));
        // The Q3_K dtype keeps no SOA arm (separate AoS kind).
        assert!(append_soa_only(&mut Vec::new(), &aos, 11, 0).is_err());
        assert_eq!(FORMAT_VERSION, 2);
        assert_eq!(FILE_MAGIC, b"ESSD");
    }

    #[laiath_test_macros::laiath_test(
        wl="ALL", suite="Pre-Checkin,CI", tier="T1", status="active", needs_gpu="no",
        model="model-agnostic", feature="moe-ssd-offload", exe="none", api="none",
        judgment="deterministic-assert",
    )]
    #[test]
    fn mc5_store_dir_required() {
        let err = resolve_mc5_offload(true, Some("1"), None).unwrap_err();
        assert!(err.to_string().contains("LAIATH_MOE_SSD_STORE_DIR"), "{err}");
        assert!(resolve_mc5_offload(true, Some("1"), Some("")).is_err());
        assert_eq!(
            resolve_mc5_offload(true, Some("1"), Some("/x/store")).unwrap(),
            Some(PathBuf::from("/x/store"))
        );
        // Not MiniCPM5, or ssd off: None, never an error.
        assert_eq!(resolve_mc5_offload(false, Some("1"), None).unwrap(), None);
        assert_eq!(resolve_mc5_offload(true, None, None).unwrap(), None);
        assert_eq!(resolve_mc5_offload(true, Some("0"), None).unwrap(), None);
    }

    #[laiath_test_macros::laiath_test(
        wl="ALL", suite="Pre-Checkin,CI", tier="T1", status="active", needs_gpu="no",
        model="model-agnostic", feature="moe-ssd-offload", exe="none", api="none",
        judgment="deterministic-assert",
    )]
    #[test]
    fn aos_q3k_store_reuse_valid() {
        let dir = tmp_dir("aos_reuse");
        std::fs::create_dir_all(&dir).unwrap();
        let (n, mat) = (8usize, 32usize);
        let [g, u, d] = synth_aos_tensors(n, mat);
        let path = aos_q3k_file_path(&dir, 2);
        assert!(!aos_q3k_layer_valid(&path, n, 3 * mat), "absent file is not valid");
        write_aos_q3k_layer(&path, n, mat, &g, &u, &d).unwrap();
        assert!(aos_q3k_layer_valid(&path, n, 3 * mat));
        assert!(!aos_q3k_layer_valid(&path, n + 1, 3 * mat), "geometry mismatch is not valid");
        let before = std::fs::metadata(&path).unwrap();
        // The convert loop only writes when !valid; a valid file is left untouched.
        if !aos_q3k_layer_valid(&path, n, 3 * mat) {
            write_aos_q3k_layer(&path, n, mat, &g, &u, &d).unwrap();
        }
        let after = std::fs::metadata(&path).unwrap();
        assert_eq!(before.len(), after.len());
        assert_eq!(before.modified().unwrap(), after.modified().unwrap());
        // A corrupt (bad magic) file is invalid -> would be rewritten.
        let mut bytes = std::fs::read(&path).unwrap();
        bytes[1] ^= 0xFF;
        std::fs::write(&path, &bytes).unwrap();
        assert!(!aos_q3k_layer_valid(&path, n, 3 * mat));
        let _ = std::fs::remove_dir_all(&dir);
    }

    // ---- WP-E1: store probes (task 10-16-dgpu-smoe-default) ----

    fn tmp_dir(name: &str) -> PathBuf {
        let d = std::env::temp_dir().join(format!("laiath_essd_{}_{}", name, std::process::id()));
        let _ = std::fs::remove_dir_all(&d);
        d
    }

    #[laiath_test_macros::laiath_test(
        wl="ALL", suite="Pre-Checkin,CI", tier="T1", status="active", needs_gpu="no",
        model="model-agnostic", feature="moe-ssd-offload", exe="none", api="none",
        judgment="deterministic-assert",
    )]
    #[test]
    fn convert_lock_serializes() {
        let dir = tmp_dir("convert_lock");
        std::fs::create_dir_all(&dir).unwrap();
        let held = ConvertLock::try_acquire(&dir).unwrap().expect("first open takes the lock");
        let d2 = dir.clone();
        let busy = match std::thread::spawn(move || ConvertLock::try_acquire(&d2).unwrap().is_none()).join() { Ok(v) => v, Err(_) => panic!("joined thread panicked") };
        assert!(busy, "a second open must not get the lock while the first holds it");
        let ms = std::time::Duration::from_millis(1);
        // a waiter times out without converting or cleaning anything
        let mut converted = false;
        std::fs::write(combined_file_path(&dir, 0), b"other boot's layer").unwrap();
        let r = prepare_store_serialized(&dir, || false, || {}, || { converted = true; Ok(()) }, ms, ms);
        assert!(r.unwrap_err().contains("convert lock"));
        assert!(!converted);
        assert!(combined_file_path(&dir, 0).exists(), "lock-wait timeout must not clean");
        drop(held);
        let d3 = dir.clone();
        let free = match std::thread::spawn(move || ConvertLock::try_acquire(&d3).unwrap().is_some()).join() { Ok(v) => v, Err(_) => panic!("joined thread panicked") };
        assert!(free, "the lock is free after the holder dropped it");
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[laiath_test_macros::laiath_test(
        wl="ALL", suite="Pre-Checkin,CI", tier="T1", status="active", needs_gpu="no",
        model="model-agnostic", feature="moe-ssd-offload", exe="none", api="none",
        judgment="deterministic-assert",
    )]
    #[test]
    fn convert_lock_released_on_drop() {
        let dir = tmp_dir("convert_lock_drop");
        std::fs::create_dir_all(&dir).unwrap();
        let ms = std::time::Duration::from_millis(1);
        for _ in 0..3 {
            let l = ConvertLock::acquire(&dir, ms, ms).unwrap();
            assert!(l.is_some());
        }
        let _ = std::fs::remove_dir_all(&dir);
    }

    fn real_gguf_path() -> PathBuf {
        let p = std::env::var("LAIATH_REAL_GGUF")
            .expect("LAIATH_REAL_GGUF must be set for real_gguf_ tests (never skipped)");
        let p = PathBuf::from(p);
        assert!(p.exists(), "LAIATH_REAL_GGUF {} does not exist", p.display());
        p
    }

    #[laiath_test_macros::laiath_test(
        wl="ALL", suite="Pre-Checkin,CI", tier="T1", status="ignored", needs_gpu="no",
        model="model-agnostic", feature="moe-ssd-offload", exe="none", api="none",
        judgment="deterministic-assert",
    )]
    #[test]
    #[ignore]
    fn real_gguf_store_ready_model_cfg_tag() {
        let path = real_gguf_path();
        let gguf = GgufFile::open(&path).expect("open gguf");
        let cfg = super::super::config::ModelConfig::from_gguf(&gguf).expect("model cfg");
        let n_experts = cfg.moe.as_ref().expect("moe cfg").n_experts;
        let dir = moe_ssd_store_dir(&path);
        assert!(
            store_ready(&dir, &gguf, cfg.n_layers, n_experts),
            "existing store at {} must be recognised via the model_cfg-derived tag",
            dir.display()
        );
    }

    #[laiath_test_macros::laiath_test(
        wl="ALL", suite="Pre-Checkin,CI", tier="T1", status="ignored", needs_gpu="no",
        model="model-agnostic", feature="moe-ssd-offload", exe="none", api="none",
        judgment="deterministic-assert",
    )]
    #[test]
    #[ignore]
    fn real_gguf_convert_layers_match_store() {
        let path = real_gguf_path();
        let gguf = GgufFile::open(&path).expect("open gguf");
        let cfg = super::super::config::ModelConfig::from_gguf(&gguf).expect("model cfg");
        let n_experts = cfg.moe.as_ref().expect("moe cfg").n_experts;
        let store = moe_ssd_store_dir(&path);
        let wc = WeightCache::load(&gguf).expect("weight cache");
        let out = tmp_dir("real_conv");
        std::fs::create_dir_all(&out).unwrap();
        for layer in 0..2 {
            convert_layer_direct_to_combined(&out, &gguf, &wc, layer, n_experts).expect("convert layer");
            let got = std::fs::read(combined_file_path(&out, layer)).unwrap();
            let want = std::fs::read(combined_file_path(&store, layer))
                .unwrap_or_else(|e| panic!("existing store layer {layer}: {e}"));
            assert_eq!(got.len(), want.len(), "layer {layer} length");
            assert!(got == want, "layer {layer} bytes differ from existing store");
        }
        let _ = std::fs::remove_dir_all(&out);
    }

    #[laiath_test_macros::laiath_test(
        wl="ALL", suite="Pre-Checkin,CI", tier="T1", status="active", needs_gpu="no",
        model="model-agnostic", feature="moe-ssd-offload", exe="none", api="none",
        judgment="deterministic-assert",
    )]
    #[test]
    fn legacy_smoe_subs_metrics_selection() {
        assert_eq!(offload_smoe_subs(true, false, 7, 3), Some(3));
        assert_eq!(offload_smoe_subs(true, true, 7, 3), Some(7));
        assert_eq!(offload_smoe_subs(false, false, 7, 3), None);
        println!("LEGACY_SMOE_SUBS rows=3 ok");
    }
}

#[cfg(test)]
mod cov_tests {
    use super::*;

    fn cov_dir(name: &str) -> PathBuf {
        let d = std::env::temp_dir().join(format!("laiath_cov_essd_{}_{}", name, std::process::id()));
        let _ = std::fs::remove_dir_all(&d);
        std::fs::create_dir_all(&d).unwrap();
        d
    }

    fn q4k(kind_seed: usize, e: usize, n_blocks: usize) -> Vec<u8> {
        (0..n_blocks * 144).map(|i| ((i + kind_seed * 31 + e * 13) % 251) as u8).collect()
    }

    fn write_layer(dir: &Path, layer: usize, n_experts: usize) {
        for (ks, kind) in [ExpertKind::Gate, ExpertKind::Up, ExpertKind::Down].into_iter().enumerate() {
            let experts: Vec<Vec<u8>> = (0..n_experts).map(|e| q4k(ks, e, 2)).collect();
            write_expert_record_file_for_test(dir, layer, kind, 12, &experts).unwrap();
        }
    }

    #[laiath_test_macros::laiath_test(
        wl="ALL", suite="Pre-Checkin,CI", tier="T1", status="active", needs_gpu="no",
        model="model-agnostic", feature="moe-ssd-offload", exe="none", api="none",
        judgment="deterministic-assert",
    )]
    #[test]
    fn store_write_read_roundtrip() {
        let dir = cov_dir("roundtrip");
        let n = 3usize;
        write_layer(&dir, 0, n);

        // Per-kind .soa records.
        let kinds = [ExpertKind::Gate, ExpertKind::Up, ExpertKind::Down];
        let mut recs: Vec<Vec<Vec<u8>>> = Vec::new();
        for kind in kinds {
            let (h, r0) = read_expert_record(&dir, 0, kind, 0).unwrap();
            assert_eq!(h.n_experts as usize, n);
            assert_eq!(h.dtype, 12);
            assert_eq!(h.kind_tag, kind.tag());
            assert_eq!(h.record_len as usize, r0.len());
            let mut v = vec![r0];
            for e in 1..n {
                v.push(read_expert_record(&dir, 0, kind, e).unwrap().1);
            }
            recs.push(v);
        }
        let rec_len = recs[0][0].len();
        assert_eq!(rec_len, 288);
        assert!(read_expert_record(&dir, 0, ExpertKind::Gate, n).unwrap_err().to_string().contains("out of range"));
        assert!(read_expert_record(&dir, 9, ExpertKind::Gate, 0).is_err(), "missing layer file");

        // Pre-conversion bulk read goes through the .soa fallback.
        let (uh, up_payload) = read_layer_soa_concat(&dir, 0, ExpertKind::Up).unwrap();
        assert_eq!(uh.n_experts as usize, n);
        assert_eq!(up_payload, recs[1].concat());

        // Convert to combined and read back every way.
        assert!(!has_combined(&dir, 0));
        let hdr = convert_layer_to_combined(&dir, 0).unwrap();
        assert!(has_combined(&dir, 0));
        assert_eq!(hdr.n_experts as usize, n);
        assert_eq!(hdr.gate_record_len as usize, rec_len);
        assert_eq!(hdr.padded_block_len as usize, 4096);
        for e in 0..n {
            let (h2, block) = read_expert_combined(&dir, 0, e).unwrap();
            assert_eq!(h2.padded_block_len, hdr.padded_block_len);
            assert_eq!(&block[..rec_len], &recs[0][e][..]);
            assert_eq!(&block[rec_len..2 * rec_len], &recs[1][e][..]);
            assert_eq!(&block[2 * rec_len..3 * rec_len], &recs[2][e][..]);
            assert!(block[3 * rec_len..].iter().all(|&b| b == 0), "padding is zero");
        }
        let (mut f, h3) = open_combined(&dir, 0).unwrap();
        assert!(read_expert_combined_at(&mut f, &h3, n).unwrap_err().to_string().contains(">="));
        // `into` read with a sector-aligned destination.
        let mut buf = vec![0u8; 4096 * 2];
        let off = buf.as_ptr().align_offset(4096);
        read_expert_combined_into(&mut f, &h3, 1, 0..4096, &mut buf[off..off + 4096]).unwrap();
        assert_eq!(&buf[off..off + rec_len], &recs[0][1][..]);
        assert!(read_expert_combined_into(&mut f, &h3, n, 0..4096, &mut buf[off..off + 4096]).is_err());
        assert!(disk_bytes_read() >= 4096 && disk_read_count() >= 1);
        drop(f);

        // Combined-preferring bulk reads.
        for (i, kind) in kinds.into_iter().enumerate() {
            let (_, payload) = read_layer_soa_concat(&dir, 0, kind).unwrap();
            assert_eq!(payload, recs[i].concat(), "{kind:?}");
        }
        let (g, u, d) = read_layer_all_kinds_from_combined(&dir, 0, false).unwrap();
        assert_eq!((g, u, d), (recs[0].concat(), recs[1].concat(), recs[2].concat()));

        // Plane-boundary snapping.
        assert_eq!(partial_read_boundary(&hdr, 0.0), 0);
        assert_eq!(partial_read_boundary(&hdr, 0.1), rec_len);
        assert_eq!(partial_read_boundary(&hdr, 0.2), 2 * rec_len);
        assert_eq!(partial_read_boundary(&hdr, 1.0), 4096);

        // Header whose planes exceed the padded block, and a truncated combined file.
        let bad = cov_dir("bad_planes");
        let mut raw = std::fs::read(combined_file_path(&dir, 0)).unwrap();
        raw[36..40].copy_from_slice(&512u32.to_le_bytes()); // padded_block_len < planes
        std::fs::write(combined_file_path(&bad, 0), &raw).unwrap();
        assert!(read_layer_all_kinds_from_combined(&bad, 0, false).unwrap_err().to_string().contains("exceed padded_block_len"));
        raw[36..40].copy_from_slice(&4096u32.to_le_bytes());
        raw.truncate(4096 + 4096 + 100);
        std::fs::write(combined_file_path(&bad, 1), &raw).unwrap();
        assert!(read_layer_all_kinds_from_combined(&bad, 1, false).unwrap_err().to_string().contains("failed"));

        // Bad magic / short header of a combined file.
        std::fs::write(combined_file_path(&bad, 2), vec![0u8; 4096]).unwrap();
        assert!(open_combined(&bad, 2).unwrap_err().to_string().contains("bad magic"));
        std::fs::write(combined_file_path(&bad, 3), vec![0u8; 20]).unwrap();
        assert!(open_combined(&bad, 3).is_err());
        assert!(open_combined(&bad, 4).is_err(), "missing file");

        // Bad .soa headers: magic, version, truncated header, truncated record.
        let soa = file_path(&bad, 5, ExpertKind::Gate);
        std::fs::write(&soa, vec![0u8; SOA_FILE_HEADER_LEN]).unwrap();
        assert!(read_expert_record(&bad, 5, ExpertKind::Gate, 0).unwrap_err().to_string().contains("bad file magic"));
        let mut v = Vec::from(&FILE_MAGIC[..]);
        v.extend_from_slice(&99u32.to_le_bytes());
        v.resize(SOA_FILE_HEADER_LEN, 0);
        std::fs::write(&soa, &v).unwrap();
        assert!(read_expert_record(&bad, 5, ExpertKind::Gate, 0).unwrap_err().to_string().contains("bad version 99"));
        std::fs::write(&soa, &v[..10]).unwrap();
        assert!(read_expert_record(&bad, 5, ExpertKind::Gate, 0).is_err());
        write_layer(&bad, 6, 2);
        let p6 = file_path(&bad, 6, ExpertKind::Gate);
        let len = std::fs::metadata(&p6).unwrap().len();
        std::fs::OpenOptions::new().write(true).open(&p6).unwrap().set_len(len - 100).unwrap();
        assert!(read_expert_record(&bad, 6, ExpertKind::Gate, 1).is_err(), "truncated record");

        // Dtype arms of the SOA writer.
        for (dt, bytes) in [(13u32, 176usize), (14, 210), (8, 34), (7, 24)] {
            let aos = vec![(0..bytes).map(|i| i as u8).collect::<Vec<u8>>()];
            write_expert_record_file_for_test(&bad, 7, ExpertKind::Gate, dt, &aos).unwrap();
            let (h, r) = read_expert_record(&bad, 7, ExpertKind::Gate, 0).unwrap();
            assert_eq!(h.dtype, dt);
            assert!(!r.is_empty());
        }
        let err = write_expert_record_file_for_test(&bad, 7, ExpertKind::Gate, 99, &[vec![0u8; 8]]).unwrap_err();
        assert!(err.to_string().contains("unsupported dtype 99"));

        // Legacy bulk conversion: skips when present, converts + removes .soa otherwise.
        convert_all_to_combined(&dir, 1).unwrap();
        let multi = cov_dir("convert_all");
        write_layer(&multi, 0, 2);
        write_layer(&multi, 1, 2);
        convert_all_to_combined(&multi, 2).unwrap();
        assert!(has_combined(&multi, 0) && has_combined(&multi, 1));
        assert!(!file_path(&multi, 1, ExpertKind::Down).exists());

        // Pure knobs / helpers.
        assert_eq!(parse_partial_frac(None), 1.0);
        assert_eq!(parse_partial_frac(Some("0.5")), 0.5);
        assert_eq!(parse_partial_frac(Some("x")), 1.0);
        assert_eq!(parse_io_threads(Some(" 8 ")), 8);
        assert_eq!(offload_smoe_subs(false, true, 5, 9), Some(5));
        assert_eq!(offload_smoe_subs(true, false, 5, 9), Some(9));
        assert_eq!(offload_smoe_subs(false, false, 5, 9), None);
        if std::env::var("LAIATH_MOE_SSD_STORE_DIR").is_err() {
            let p = moe_ssd_store_dir(Path::new("models/qwen.gguf"));
            assert!(p.ends_with("qwen_expert_ssd"), "{}", p.display());
            assert_eq!(moe_ssd_store_dir(Path::new("m.gguf")), PathBuf::from("m_expert_ssd"));
        }
        add_table_smoe_counts(1, 2);
        add_table_prefetch_counts([1, 1, 1, 1], 64);
        set_table_prefetch_skipped(3);
        set_table_prefetch_enabled(true);
        assert!(resolved_offload_metrics_json().is_object());

        // prepare_store_serialized: ready store skips on_first_run, not-ready runs it once.
        let ms = std::time::Duration::from_millis(1);
        let prep = cov_dir("prepare");
        let (mut first, mut conv) = (0, 0);
        prepare_store_serialized(&prep, || true, || first += 1, || { conv += 1; Ok(()) }, ms, ms).unwrap();
        assert_eq!((first, conv), (0, 1));
        prepare_store_serialized(&prep, || false, || first += 1, || { conv += 1; Err("boom".into()) }, ms, ms).unwrap_err();
        assert_eq!((first, conv), (1, 2));

        for d in [&dir, &bad, &multi, &prep] {
            let _ = std::fs::remove_dir_all(d);
        }
    }
}

#[cfg(test)]
mod cov_tests_w2 {
    use super::*;

    #[laiath_test_macros::laiath_test(
        wl="ALL", suite="CI", tier="T1", status="active", needs_gpu="no",
        model="model-agnostic", feature="moe-ssd-offload", exe="none", api="none",
        judgment="deterministic-assert",
    )]
    #[test]
    fn stream_metrics_parse_kv_line() {
        let tiers = parse_kv_line("[moe_tiers] stats vram_hits=12 host_hits=3 ssd_reads=4 accounting_ok=1 drains=0");
        assert_eq!(
            tiers,
            serde_json::json!({"vram_hits": 12, "host_hits": 3, "ssd_reads": 4, "accounting_ok": 1, "drains": 0})
        );
        let cpu = parse_kv_line("[moe_cpu] stats windows=7 cpu_us_med=none maint_ratio=1.25 rows_hist=1:5,3:2 staged_to_cpu=0");
        assert_eq!(cpu["windows"].as_u64(), Some(7));
        assert_eq!(cpu["cpu_us_med"].as_str(), Some("none"));
        assert_eq!(cpu["maint_ratio"].as_f64(), Some(1.25));
        assert_eq!(cpu["rows_hist"].as_str(), Some("1:5,3:2"));
        let paging = parse_kv_line("[moe_tiers] paging fwds=2 fwd_hist=0,1,1,0,0,0,0,0 layer_host=3,0 layer_ssd=4,5");
        assert_eq!(paging["fwds"].as_u64(), Some(2));
        assert_eq!(paging["fwd_hist"], serde_json::json!([0, 1, 1, 0, 0, 0, 0, 0]));
        assert_eq!(paging["layer_ssd"], serde_json::json!([4, 5]));
        assert!(paging.get("paging").is_none() && paging.as_object().unwrap().len() == 4);
    }

    #[laiath_test_macros::laiath_test(
        wl="ALL", suite="Pre-Checkin,CI", tier="T1", status="active", needs_gpu="no",
        model="model-agnostic", feature="moe-ssd-offload", exe="none", api="none",
        judgment="deterministic-assert",
    )]
    #[test]
    fn wp20b2_prepare_store_serialized_create_dir_failure() {
        // A store dir whose parent is a regular file cannot be created: the
        // `create store dir` map_err closure runs and neither callback fires.
        let base = std::env::temp_dir().join(format!("laiath_w2_essd_blocker_{}", std::process::id()));
        let _ = std::fs::remove_file(&base);
        std::fs::write(&base, b"not a dir").unwrap();
        let dir = base.join("store");
        let ms = std::time::Duration::from_millis(5);
        let mut called = 0usize;
        let r = prepare_store_serialized(&dir, || false, || called += 1, || Ok(()), ms, ms);
        let e = r.unwrap_err();
        assert!(e.starts_with("create store dir:"), "got: {e}");
        assert_eq!(called, 0);
        let _ = std::fs::remove_file(&base);
    }

    #[laiath_test_macros::laiath_test(
        wl="ALL", suite="Pre-Checkin,CI", tier="T1", status="active", needs_gpu="no",
        model="model-agnostic", feature="moe-ssd-offload", exe="none", api="none",
        judgment="deterministic-assert",
    )]
    #[test]
    fn wp20b2_disk_read_reset_zeroes_counters() {
        DISK_BYTES_READ.fetch_add(4096, Ordering::Relaxed);
        DISK_READ_COUNT.fetch_add(3, Ordering::Relaxed);
        assert!(disk_bytes_read() >= 4096);
        assert!(disk_read_count() >= 3);
        disk_read_reset();
        assert_eq!(disk_bytes_read(), 0);
        assert_eq!(disk_read_count(), 0);
    }

    /// R30: one `read_expert_combined_into` adds the padded length to the decode counter only; one
    /// `read_layer_all_kinds_from_combined` adds n * padded to the prefill counter only. Run alone (`--exact`):
    /// the counters are process-wide.
    #[laiath_test_macros::laiath_test(
        wl="ALL", suite="Pre-Checkin,CI", tier="T1", status="active", needs_gpu="no",
        model="model-agnostic", feature="none", exe="none", api="none",
        judgment="deterministic-assert",
    )]
    #[test]
    fn read_byte_counters_split() {
        let dir = std::env::temp_dir().join(format!("laiath_r30_readbytes_{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        let n = 3usize;
        let aos: Vec<Vec<u8>> = (0..n).map(|e| (0..2 * 144).map(|i| ((i + e * 7) % 251) as u8).collect()).collect();
        let hdr = write_combined_record_file_for_test(&dir, 0, n, 12, &aos, 12, &aos).unwrap();
        let padded = hdr.padded_block_len as usize;
        // Thread-local mirrors: sibling tests bump the process-wide statics concurrently.
        let rd = |c: &'static std::thread::LocalKey<std::cell::Cell<u64>>| c.with(|v| v.get());

        let (d0, p0) = (rd(&DECODE_READ_BYTES_TL), rd(&PREFILL_READ_BYTES_TL));
        let (mut f, h) = open_combined(&dir, 0).unwrap();
        let mut buf = vec![0u8; padded * 2];
        let off = buf.as_ptr().align_offset(SECTOR_SIZE);
        read_expert_combined_into(&mut f, &h, 1, 0..padded, &mut buf[off..off + padded]).unwrap();
        assert_eq!(rd(&DECODE_READ_BYTES_TL) - d0, padded as u64);
        assert_eq!(rd(&PREFILL_READ_BYTES_TL) - p0, 0);

        let (d1, p1) = (rd(&DECODE_READ_BYTES_TL), rd(&PREFILL_READ_BYTES_TL));
        read_layer_all_kinds_from_combined(&dir, 0, false).unwrap();
        assert_eq!(rd(&DECODE_READ_BYTES_TL) - d1, 0);
        assert_eq!(rd(&PREFILL_READ_BYTES_TL) - p1, (n * padded) as u64);
        let _ = std::fs::remove_dir_all(&dir);
    }

    /// Store dir on the crate's own target dir (a disk filesystem; `/tmp` may be tmpfs, where `O_DIRECT` can fail).
    #[cfg(all(target_os = "linux", target_arch = "x86_64"))]
    fn direct_fixture_dir(name: &str) -> PathBuf {
        let d = Path::new(env!("CARGO_MANIFEST_DIR"))
            .join("../../target")
            .join(format!("prefill_direct_{name}_{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&d);
        std::fs::create_dir_all(&d).unwrap();
        d
    }

    #[cfg(all(target_os = "linux", target_arch = "x86_64"))]
    fn direct_fixture_store(dir: &Path, n: usize) {
        let aos: Vec<Vec<u8>> = (0..n).map(|e| (0..2 * 144).map(|i| ((i * 3 + e * 7) % 251) as u8).collect()).collect();
        write_combined_record_file_for_test(dir, 0, n, 12, &aos, 12, &aos).unwrap();
    }

    /// WP-S1q6 R32: `direct = true` returns the same planes as `direct = false` (40 experts = chunks of 16, 16, 8)
    /// and adds the same disk counters; the direct arm ran (no fallback recorded). Run alone (`--exact`).
    #[cfg(all(target_os = "linux", target_arch = "x86_64"))]
    #[laiath_test_macros::laiath_test(
        wl="ALL", suite="Pre-Checkin,CI", tier="T1", status="active", needs_gpu="no",
        model="model-agnostic", feature="moe-ssd-offload", exe="none", api="none",
        judgment="deterministic-assert",
    )]
    #[test]
    fn prefill_direct_equals_buffered() {
        let dir = direct_fixture_dir("equal");
        let n = 40usize;
        direct_fixture_store(&dir, n);
        let padded = open_combined(&dir, 0).unwrap().1.padded_block_len as usize;
        assert_eq!(padded % SECTOR_SIZE, 0);
        let rd = |c: &'static std::thread::LocalKey<std::cell::Cell<u64>>| c.with(|v| v.get());
        let p0 = rd(&PREFILL_READ_BYTES_TL);
        let buffered = read_layer_all_kinds_from_combined(&dir, 0, false).unwrap();
        let p1 = rd(&PREFILL_READ_BYTES_TL);
        TEST_DIRECT_FALLBACKS.with(|v| v.borrow_mut().clear());
        let direct = read_layer_all_kinds_from_combined(&dir, 0, true).unwrap();
        let p2 = rd(&PREFILL_READ_BYTES_TL);
        assert_eq!(buffered, direct, "direct planes differ from buffered planes");
        assert_eq!(p1 - p0, (n * padded) as u64);
        assert_eq!(p2 - p1, p1 - p0, "prefill byte counter differs");
        let fb = TEST_DIRECT_FALLBACKS.with(|v| v.borrow().clone());
        assert!(fb.is_empty(), "direct arm fell back: {fb:?}");
        let _ = std::fs::remove_dir_all(&dir);
    }

    /// WP-S1q6 R32: a failing `O_DIRECT` open takes the buffered body, same bytes, fallback line recorded.
    #[cfg(all(target_os = "linux", target_arch = "x86_64"))]
    #[laiath_test_macros::laiath_test(
        wl="ALL", suite="Pre-Checkin,CI", tier="T1", status="active", needs_gpu="no",
        model="model-agnostic", feature="moe-ssd-offload", exe="none", api="none",
        judgment="deterministic-assert",
    )]
    #[test]
    fn prefill_direct_fallback_equal_bytes() {
        let dir = direct_fixture_dir("fallback");
        direct_fixture_store(&dir, 5);
        let buffered = read_layer_all_kinds_from_combined(&dir, 0, false).unwrap();
        TEST_DIRECT_FALLBACKS.with(|v| v.borrow_mut().clear());
        TEST_FORCE_DIRECT_OPEN_ERR.with(|c| c.set(true));
        let r = read_layer_all_kinds_from_combined(&dir, 0, true);
        TEST_FORCE_DIRECT_OPEN_ERR.with(|c| c.set(false));
        assert_eq!(r.unwrap(), buffered);
        let fb = TEST_DIRECT_FALLBACKS.with(|v| v.borrow().clone());
        assert_eq!(fb.len(), 1, "expected one open-error fallback: {fb:?}");
        let _ = std::fs::remove_dir_all(&dir);
    }

    /// WP-S1q6 RT-31: a padded block that is 64-aligned but not 4096-aligned takes the buffered body.
    #[cfg(all(target_os = "linux", target_arch = "x86_64"))]
    #[laiath_test_macros::laiath_test(
        wl="ALL", suite="Pre-Checkin,CI", tier="T1", status="active", needs_gpu="no",
        model="model-agnostic", feature="moe-ssd-offload", exe="none", api="none",
        judgment="deterministic-assert",
    )]
    #[test]
    fn prefill_direct_unaligned_falls_back() {
        let dir = direct_fixture_dir("unaligned");
        let (n, padded, rec) = (3usize, 192usize, 64usize);
        let mut out = Vec::new();
        out.extend_from_slice(COMBINED_MAGIC);
        for v in [0u32, n as u32, 12, 12, 12, rec as u32, rec as u32, rec as u32, padded as u32, 0] {
            out.extend_from_slice(&v.to_le_bytes());
        }
        out.resize(COMBINED_HEADER_LEN, 0u8);
        for i in 0..n * padded {
            out.push((i % 251) as u8);
        }
        std::fs::write(combined_file_path(&dir, 0), &out).unwrap();
        let buffered = read_layer_all_kinds_from_combined(&dir, 0, false).unwrap();
        TEST_DIRECT_FALLBACKS.with(|v| v.borrow_mut().clear());
        let direct = read_layer_all_kinds_from_combined(&dir, 0, true).unwrap();
        assert_eq!(direct, buffered);
        let fb = TEST_DIRECT_FALLBACKS.with(|v| v.borrow().clone());
        assert_eq!(fb, vec![format!("unaligned padded={padded}")]);
        let _ = std::fs::remove_dir_all(&dir);
    }
}

#[cfg(test)]
mod cov_tests_w3 {
    use super::*;

    #[laiath_test_macros::laiath_test(
        wl="ALL", suite="Pre-Checkin,CI", tier="T1", status="active", needs_gpu="no",
        model="model-agnostic", feature="moe-ssd-offload", exe="none", api="none",
        judgment="deterministic-assert",
    )]
    #[test]
    fn wp28g1_manifest_matches_rejects_malformed_manifests() {
        let dir = std::env::temp_dir().join(format!("laiath_w3_essd_manifest_{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).unwrap();
        let tag = [7u8; 32];
        let path = manifest_path(&dir);
        let mut good = Vec::new();
        good.extend_from_slice(MANIFEST_MAGIC);
        good.extend_from_slice(&FORMAT_VERSION.to_le_bytes());
        good.extend_from_slice(&tag);
        good.extend_from_slice(&4u64.to_le_bytes());

        // Well-formed manifest matches.
        std::fs::write(&path, &good).unwrap();
        assert_eq!(manifest_matches(&dir, &tag, 4), Some(true));

        // Truncated manifest: shorter than the fixed header.
        std::fs::write(&path, &good[..good.len() - 1]).unwrap();
        assert_eq!(manifest_matches(&dir, &tag, 4), Some(false));

        // Wrong magic.
        let mut bad_magic = good.clone();
        bad_magic[0] = b'X';
        std::fs::write(&path, &bad_magic).unwrap();
        assert_eq!(manifest_matches(&dir, &tag, 4), Some(false));

        // Stale format version.
        let mut bad_ver = good.clone();
        bad_ver[4..8].copy_from_slice(&(FORMAT_VERSION + 1).to_le_bytes());
        std::fs::write(&path, &bad_ver).unwrap();
        assert_eq!(manifest_matches(&dir, &tag, 4), Some(false));

        let _ = std::fs::remove_dir_all(&dir);
    }

    // RESIDUE model/expert_ssd_store.rs resolved_offload_metrics_json@323 table_active() branch flips a process-wide one-way AtomicBool (TABLE_ACTIVE) other tests read
    // RESIDUE model/expert_ssd_store.rs ssd_pool_predict_prefetch_p@694 and closures @330 @431 @696 @699 @729 @751 @769 @797 @799 @817 @819 @822 are OnceLock initialisers of process globals (W2-GLOBAL)
}
