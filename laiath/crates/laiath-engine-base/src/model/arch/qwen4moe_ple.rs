// Copyright (C) 2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0

//! qwen4moe per-layer-embedding (PLE) host side (a separate copy of the Flash Next PLE module, adapted; C-SEP).
//!
//! The PLE rows are never uploaded to the device: per token the host hashes the 3-gram over the
//! token history into 16 row ids, gathers the 16 x `head_dim` IQ4_NL rows from the
//! `per_layer_token_embd.weight` mmap slice, dequantises them with the CPU reference and uploads
//! `emb_len` f32 per token. Unlike the Flash Next copy, head dim, row length and conv channels are
//! read from the GGUF metadata (`PleParams`), not compiled in.

use crate::model::gguf::{GgufFile, TensorInfo};
use crate::model::weight_util::{tensor_byte_size, tensor_byte_size_for_dtype};

/// ggml type id of IQ4_NL.
pub const PLE_ROW_DTYPE: u32 = 20;
/// Row ids per token: `(ngram_size - 1) * heads_per_ngram`.
pub const PLE_N_HEADS: usize = 16;

/// PLE hyper-parameters read from the GGUF metadata (`{arch}.ple.*`, `{arch}.embedding_length*`).
#[derive(Debug, Clone)]
pub struct PleParams {
    pub ngram_size: usize,
    pub heads_per_ngram: usize,
    /// `ple.conv_kernel`; the conv state keeps `conv_kernel - 1` columns per n-gram slot.
    pub conv_kernel: usize,
    pub eos_token_id: u64,
    pub image_token_id: u64,
    pub layer_multipliers: [u64; 3],
    pub head_offsets: [u64; PLE_N_HEADS],
    pub head_vocab_sizes: [u64; PLE_N_HEADS],
    /// `{arch}.embedding_length_per_layer_input`: elements per gathered row.
    pub head_dim: usize,
    /// Floats per token handed to the device: `PLE_N_HEADS * head_dim`.
    pub emb_len: usize,
    /// Channels of the PLE conv: `hyper_connection.count * embedding_length`.
    pub conv_channels: usize,
    /// `{arch}.ple.layers[0]`: the layer that carries the PLE tensors.
    pub layer: usize,
}

fn ple_u32(gguf: &GgufFile, key: &str) -> Result<usize, String> {
    gguf.get_u32(key).map(|v| v as usize).map_err(|e| format!("qwen4moe ple metadata: {e}"))
}

fn ple_array<const N: usize>(gguf: &GgufFile, key: &str) -> Result<[u64; N], String> {
    let v = gguf.get_u64_array(key).map_err(|e| format!("qwen4moe ple metadata: {e}"))?;
    <[u64; N]>::try_from(v.as_slice())
        .map_err(|_| format!("qwen4moe ple metadata: key {key} has {} entries, expected {N}", v.len()))
}

impl PleParams {
    /// Read `{arch}.ple.*` (`arch` = `general.architecture`). A missing key or a wrong array length is an
    /// error that names the key; `image_token_id` is optional (default 0), `hyper_connection.count`
    /// defaults to 4 (the forward's `HC`).
    pub fn from_meta(gguf: &GgufFile) -> Result<PleParams, String> {
        let arch = gguf
            .get_str("general.architecture")
            .map_err(|e| format!("qwen4moe ple metadata: {e}"))?
            .to_string();
        let k = |s: &str| format!("{arch}.{s}");
        let ngram_size = ple_u32(gguf, &k("ple.ngram_size"))?;
        let heads_per_ngram = ple_u32(gguf, &k("ple.heads_per_ngram"))?;
        if !(2..=3).contains(&ngram_size) || (ngram_size - 1) * heads_per_ngram != PLE_N_HEADS {
            return Err(format!(
                "qwen4moe ple metadata: ngram_size {ngram_size} x heads_per_ngram {heads_per_ngram} does not give {PLE_N_HEADS} heads"
            ));
        }
        let conv_kernel = ple_u32(gguf, &k("ple.conv_kernel"))?;
        let eos_token_id = ple_u32(gguf, &k("ple.eos_token_id"))? as u64;
        let image_token_id = gguf.get_u32(&k("ple.image_token_id")).unwrap_or(0) as u64;
        let head_dim = ple_u32(gguf, &k("embedding_length_per_layer_input"))?;
        if head_dim == 0 {
            return Err("qwen4moe ple metadata: embedding_length_per_layer_input is 0".to_string());
        }
        let embedding_length = ple_u32(gguf, &k("embedding_length"))?;
        let hc = gguf.get_u32(&k("hyper_connection.count")).map(|v| v as usize).unwrap_or(4);
        let layers = ple_array_vec(gguf, &k("ple.layers"))?;
        let layer = *layers.first().ok_or_else(|| format!("qwen4moe ple metadata: key {} is empty", k("ple.layers")))? as usize;
        Ok(PleParams {
            ngram_size,
            heads_per_ngram,
            conv_kernel,
            eos_token_id,
            image_token_id,
            layer_multipliers: ple_array::<3>(gguf, &k("ple.layer_multipliers"))?,
            head_offsets: ple_array::<PLE_N_HEADS>(gguf, &k("ple.head_offsets"))?,
            head_vocab_sizes: ple_array::<PLE_N_HEADS>(gguf, &k("ple.head_vocab_sizes"))?,
            head_dim,
            emb_len: head_dim * PLE_N_HEADS,
            conv_channels: hc * embedding_length,
            layer,
        })
    }

    /// Columns of the PLE conv history state: `(conv_kernel - 1) * ngram_size`.
    pub fn conv_hist_cols(&self) -> usize {
        (self.conv_kernel - 1) * self.ngram_size
    }
}

fn ple_array_vec(gguf: &GgufFile, key: &str) -> Result<Vec<u64>, String> {
    gguf.get_u64_array(key).map_err(|e| format!("qwen4moe ple metadata: {e}"))
}

/// Elements of the PLE conv state per sequence: `conv_hist_cols * conv_channels` (one source for the
/// state pool and the forward checks).
pub fn ple_state_elems(p: &PleParams) -> usize {
    p.conv_hist_cols() * p.conv_channels
}

/// Host-only handle of `per_layer_token_embd.weight`: no device allocation, never read whole.
/// Rows are gathered at lookup time from `WeightCache::slice_tensor(&info, table_bytes())`.
#[derive(Debug, Clone)]
pub struct Qwen4MoePle {
    pub info: TensorInfo,
    pub row_bytes: usize,
    /// Bytes of the table uploaded to the device during the weight load (counted at the upload sites,
    /// filled after the load; 0 until then). `[mem] ple placement=host bytes_device=0` proves none.
    pub bytes_device: usize,
}

impl Qwen4MoePle {
    pub const TENSOR: &'static str = "per_layer_token_embd.weight";

    /// `head_dim` = `PleParams::head_dim` (the row length in elements).
    pub fn from_gguf(gguf: &GgufFile, head_dim: usize) -> Result<Self, String> {
        let info = gguf
            .tensor_info(Self::TENSOR)
            .ok_or_else(|| format!("qwen4moe ple: tensor {} missing", Self::TENSOR))?
            .clone();
        if info.dtype != PLE_ROW_DTYPE {
            return Err(format!("qwen4moe ple: {} dtype {} != {PLE_ROW_DTYPE}", Self::TENSOR, info.dtype));
        }
        let row_bytes = tensor_byte_size_for_dtype(PLE_ROW_DTYPE, head_dim);
        Ok(Self { info, row_bytes, bytes_device: 0 })
    }

    /// Byte size of the whole table tensor (the length to pass to `slice_tensor`).
    pub fn table_bytes(&self) -> usize {
        tensor_byte_size(&self.info)
    }
}

/// The 16 PLE row ids of the last token of `history` (oldest first, the current token last).
/// A predecessor missing from `history` or equal to `eos_token_id` cuts the window: it and
/// everything older read as EOS. The token's own EOS does not cut its own context.
pub fn ple_row_ids(history: &[u32], p: &PleParams) -> [i32; PLE_N_HEADS] {
    assert!(!history.is_empty(), "ple_row_ids needs the current token");
    let n_gram = p.ngram_size;
    let cur = history.len() - 1;
    let mut ctx = vec![0u64; n_gram];
    ctx[0] = history[cur] as u64;
    let mut cut = false;
    for s in 1..n_gram {
        let t: Option<u64> = if cut || s > cur { None } else { Some(history[cur - s] as u64) };
        cut = cut || t.is_none_or(|v| v == p.eos_token_id);
        ctx[s] = if cut { p.eos_token_id } else { t.unwrap() };
    }
    let mut out = [0i32; PLE_N_HEADS];
    for n in 2..=n_gram {
        let mut mixed = ctx[0].wrapping_mul(p.layer_multipliers[0]);
        for (c, m) in ctx[1..n].iter().zip(&p.layer_multipliers[1..n]) {
            mixed ^= c.wrapping_mul(*m);
        }
        let base = (n - 2) * p.heads_per_ngram;
        for g in 0..p.heads_per_ngram {
            let h = base + g;
            out[h] = (mixed % p.head_vocab_sizes[h] + p.head_offsets[h]) as i32;
        }
    }
    out
}

/// Dequantise the 16 rows named by `ids` out of the `per_layer_token_embd` bytes
/// (`row_bytes` per row) into `out[head_dim * PLE_N_HEADS]`, head-major (`row k` -> `out[k*head_dim..]`).
pub fn gather_rows(table: &[u8], row_bytes: usize, head_dim: usize, ids: &[i32; PLE_N_HEADS], out: &mut [f32]) -> Result<(), String> {
    let emb_len = head_dim * PLE_N_HEADS;
    if out.len() != emb_len {
        return Err(format!("ple out len {} != {emb_len}", out.len()));
    }
    for (k, &id) in ids.iter().enumerate() {
        let lo = id as usize * row_bytes;
        let src = table
            .get(lo..lo + row_bytes)
            .ok_or_else(|| format!("ple row {id} outside the table ({} bytes)", table.len()))?;
        laiath_model::dequant_ref::dequant_row(PLE_ROW_DTYPE, src, &mut out[k * head_dim..(k + 1) * head_dim])?;
    }
    Ok(())
}

/// Batched `gather_rows` over `ids.len()` tokens (`out` = `ids.len() * head_dim * PLE_N_HEADS` floats, token order).
/// Defined equal to calling `gather_rows` per token (D23): each unique row id is read and dequantised once,
/// in ascending id order, then scattered to every (token, head) slot that names it.
pub fn gather_rows_batched(table: &[u8], row_bytes: usize, head_dim: usize, ids: &[[i32; PLE_N_HEADS]], out: &mut [f32]) -> Result<(), String> {
    gather_core(head_dim, ids, out, |id| {
        let lo = id as usize * row_bytes;
        table
            .get(lo..lo + row_bytes)
            .ok_or_else(|| format!("ple row {id} outside the table ({} bytes)", table.len()))
    })
}

/// The shared gather core (C-GATHER): `row(id)` returns the `row_bytes` bytes of table row `id`; each unique id is
/// looked up and dequantised once, in ascending id order, then scattered to every slot that names it.
fn gather_core<'a>(head_dim: usize, ids: &[[i32; PLE_N_HEADS]], out: &mut [f32], row: impl Fn(i32) -> Result<&'a [u8], String>) -> Result<(), String> {
    let emb_len = head_dim * PLE_N_HEADS;
    if out.len() != ids.len() * emb_len {
        return Err(format!("ple out len {} != {}", out.len(), ids.len() * emb_len));
    }
    let mut slots: Vec<(i32, usize)> = Vec::with_capacity(ids.len() * PLE_N_HEADS);
    for (t, tok_ids) in ids.iter().enumerate() {
        for (k, &id) in tok_ids.iter().enumerate() {
            slots.push((id, t * PLE_N_HEADS + k));
        }
    }
    slots.sort_unstable();
    let mut deq = vec![0f32; head_dim];
    let mut cur: Option<i32> = None;
    for &(id, slot) in &slots {
        if cur != Some(id) {
            let src = row(id)?;
            laiath_model::dequant_ref::dequant_row(PLE_ROW_DTYPE, src, &mut deq)?;
            cur = Some(id);
        }
        out[slot * head_dim..(slot + 1) * head_dim].copy_from_slice(&deq);
    }
    Ok(())
}

/// Where the prefetcher reads table rows from (C-SRC).
#[derive(Clone)]
enum PleRowSource {
    Mmap(TablePtr),
    Ssd(std::sync::Arc<super::qwen4moe_ple_ssd::PleSsdRows>),
}

/// Source label of the `[ple_prefetch] stats` line.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum PleSourceKind {
    Mmap,
    Ssd,
}

impl PleSourceKind {
    pub fn as_str(self) -> &'static str {
        match self {
            PleSourceKind::Mmap => "mmap",
            PleSourceKind::Ssd => "ssd",
        }
    }
}

/// Gather `ids` through the shared core from either source (the worker and the sync fallback both call this).
fn gather_from(src: &PleRowSource, row_bytes: usize, head_dim: usize, ids: &[[i32; PLE_N_HEADS]]) -> Result<Vec<f32>, String> {
    match src {
        PleRowSource::Mmap(tp) => gather_all(tp.slice(), row_bytes, head_dim, ids),
        PleRowSource::Ssd(s) => {
            let mut uniq: Vec<i32> = ids.iter().flatten().copied().collect();
            uniq.sort_unstable();
            uniq.dedup();
            let map = s.rows(&uniq)?;
            let mut out = vec![0f32; ids.len() * head_dim * PLE_N_HEADS];
            gather_core(head_dim, ids, &mut out, |id| {
                map.get(&id).map(|v| v.as_slice()).ok_or_else(|| format!("ple row {id} missing from the ssd rows"))
            })?;
            Ok(out)
        }
    }
}

const FNV_BASIS: u64 = 0xcbf2_9ce4_8422_2325;
const FNV_PRIME: u64 = 0x1000_0000_01b3;

/// Fold the little-endian bytes of `v` into the running FNV-1a 64 hash `h`.
fn fnv_fold(mut h: u64, v: &[f32]) -> u64 {
    for f in v {
        for b in f.to_le_bytes() {
            h ^= b as u64;
            h = h.wrapping_mul(FNV_PRIME);
        }
    }
    h
}

/// Gather `ids.len()` token rows back to back (`ids.len() * head_dim * PLE_N_HEADS` floats), via `gather_rows_batched`.
fn gather_all(table: &[u8], row_bytes: usize, head_dim: usize, ids: &[[i32; PLE_N_HEADS]]) -> Result<Vec<f32>, String> {
    let mut out = vec![0f32; ids.len() * head_dim * PLE_N_HEADS];
    gather_rows_batched(table, row_bytes, head_dim, ids, &mut out)?;
    Ok(out)
}

/// `LAIATH_QWEN4MOE_PLE_PREFETCH`: `0` = synchronous gather (today's path), anything else or unset = async.
/// Returns `(async, source)` with source `default` or `env`.
pub fn ple_prefetch_mode() -> (bool, &'static str) {
    match std::env::var("LAIATH_QWEN4MOE_PLE_PREFETCH") {
        Ok(v) => (v.trim() != "0", "env"),
        Err(_) => (true, "default"),
    }
}

/// Raw view of the PLE table bytes (host mmap). The owner of the mapping outlives the prefetcher
/// (`ModelWeights` declares `qwen4moe` before `weight_cache`, so it drops first).
#[derive(Clone, Copy)]
struct TablePtr(*const u8, usize);
// SAFETY: the table is an immutable read-only mapping that outlives every holder (see above).
unsafe impl Send for TablePtr {}
unsafe impl Sync for TablePtr {}
impl TablePtr {
    fn slice(&self) -> &[u8] {
        // SAFETY: pointer and length come from a live `&[u8]` the caller guarantees outlives `self`.
        unsafe { std::slice::from_raw_parts(self.0, self.1) }
    }
}

/// `LAIATH_G_PLE_ADVISE_WORKER=1` (read once, default off): see `Job::Gather::advise`.
fn g_ple_advise_worker() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| laiath_diag::diag_env!("LAIATH_G_PLE_ADVISE_WORKER").is_ok_and(|v| v == "1"))
}

/// `LAIATH_G_PLE_POPULATE=1` (read once, default off): see `PlePrefetcher` construction from the mmap.
fn g_ple_populate() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var("LAIATH_G_PLE_POPULATE").is_ok_and(|v| v == "1"))
}

/// MADV_WILLNEED of every in-range row of `ids` (advisory; failures ignored).
fn advise_rows(table: &TablePtr, row_bytes: usize, ids: &[[i32; PLE_N_HEADS]]) {
    for tok_ids in ids {
        for &id in tok_ids {
            let lo = (id as usize).saturating_mul(row_bytes);
            if let Some(hi) = lo.checked_add(row_bytes) {
                if id >= 0 && hi <= table.1 {
                    // SAFETY: `lo..hi` lies inside the live table mapping (`TablePtr` contract).
                    let _ = crate::model::weights::platform::advise_willneed_range(unsafe { table.0.add(lo) }, row_bytes);
                }
            }
        }
    }
}

enum Job {
    /// `advise`: q4m_dec G (`LAIATH_G_PLE_ADVISE_WORKER=1`), the worker issues the MADV_WILLNEED advise of every row
    /// itself before the gather (instead of the issuing engine thread).
    Gather { seq: u64, ids: Vec<[i32; PLE_N_HEADS]>, advise: bool },
    /// Cache warm-up (SSD source): read the rows and drop them; never answered, never counted as outstanding.
    Warm { ids: Vec<[i32; PLE_N_HEADS]> },
    #[cfg(test)]
    Panic,
    /// Test gate: the worker blocks until the sender is signalled or dropped.
    #[cfg(test)]
    Hold(std::sync::mpsc::Receiver<()>),
}

struct Done {
    seq: u64,
    rows: Result<Vec<f32>, String>,
    gather_us: u64,
}

struct Inner {
    tx: Option<std::sync::mpsc::Sender<Job>>,
    rx: Option<std::sync::mpsc::Receiver<Done>>,
    handle: Option<std::thread::JoinHandle<()>>,
    next_seq: u64,
    outstanding: Option<(u64, Vec<[i32; PLE_N_HEADS]>)>,
    dead: bool,
}

/// Request-scoped counters (DA-6 stats line).
#[derive(Debug, Clone, Default)]
pub struct PleStats {
    pub issued: u64,
    pub collected: u64,
    pub wait_us_total: u64,
    pub wait_us_max: u64,
    pub rows_total: u64,
    pub rows_unique: u64,
    pub sync_gather_us_total: u64,
    pub stale: u64,
    pub dropped: u64,
    pub entry_issued: u64,
    pub drain_issued: u64,
    pub worker_gather_us_total: u64,
    /// Row ranges advised MADV_WILLNEED at issue time (WP18a), and advise calls that failed (not echoed).
    pub advise_rows: u64,
    pub advise_fail: u64,
    /// `warm` jobs posted, unique rows they asked for, and the worker time spent on them (filled from `WarmCtr`).
    pub warm_issued: u64,
    pub warm_rows: u64,
    pub warm_us_total: u64,
    /// Batched path: issues built from more than one session's ids, the most sessions in one union issue,
    /// and `warm_union` calls carrying more than one session's sets.
    pub union_issues: u64,
    pub union_sessions_max: u64,
    pub union_warms: u64,
}

/// Warm counters shared with the worker thread.
#[derive(Default)]
struct WarmCtr {
    issued: std::sync::atomic::AtomicU64,
    rows: std::sync::atomic::AtomicU64,
    us: std::sync::atomic::AtomicU64,
}

/// Decode steps whose layer-1 row upload fell back to the blocking `copy_from_host` (no pinned buffer; WP18a).
/// Process-wide monotonic total plus the part already echoed by the stats line.
static PIN_FALLBACK: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
static PIN_FALLBACK_REPORTED: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);

pub fn note_pin_fallback() {
    PIN_FALLBACK.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
}

pub fn pin_fallback_count() -> u64 {
    PIN_FALLBACK.load(std::sync::atomic::Ordering::Relaxed)
}

/// Prefill-only counters (RT-S6 line): chunks collected, rows read, distinct ids, worker wait.
#[derive(Default)]
struct PrefillCell {
    chunks: u64,
    rows_total: u64,
    wait_us_total: u64,
    seen: std::collections::HashSet<i32>,
}

#[derive(Default)]
struct StatsCell {
    s: PleStats,
    seen: std::collections::HashSet<i32>,
}

/// Persistent worker that gathers PLE rows from the host mmap while the GPU runs layer 0 (C-PF).
/// `issue` posts the ids of the token about to be decoded, `collect` returns their rows. One
/// outstanding issue; a mismatch / no issue falls back to a synchronous gather on the caller thread.
pub struct PlePrefetcher {
    src: PleRowSource,
    row_bytes: usize,
    /// `LAIATH_QWEN4MOE_PLE_ROWHASH=1`, read once at construction (C-ROWHASH).
    rowhash: bool,
    /// Running FNV-1a 64 over the accepted collect outputs; reset when the stats line is taken.
    rows_fnv: std::sync::Mutex<u64>,
    head_dim: usize,
    sync_only: bool,
    inner: std::sync::Mutex<Inner>,
    stats: std::sync::Mutex<StatsCell>,
    prefill: std::sync::Mutex<PrefillCell>,
    alive: std::sync::Arc<()>,
    /// Latest issued seq: the worker skips a queued `Gather` whose seq is below it.
    latest: std::sync::Arc<std::sync::atomic::AtomicU64>,
    warm: std::sync::Arc<WarmCtr>,
    #[cfg(test)]
    ran: std::sync::Arc<std::sync::atomic::AtomicU64>,
}

impl PlePrefetcher {
    /// # Safety
    /// `table[..len]` must stay mapped and unchanged until the prefetcher is dropped.
    /// `async_mode == false` spawns no worker: `issue` is a no-op and `collect` gathers synchronously.
    pub unsafe fn new(table: *const u8, len: usize, row_bytes: usize, head_dim: usize, async_mode: bool) -> Self {
        if g_ple_populate() {
            // q4m_dec G (`LAIATH_G_PLE_POPULATE=1`, default off): map the whole table in the background
            // (MADV_POPULATE_READ, 64 MiB steps), so the per-round row gathers of a speculative verify (5-8 tokens x 16
            // new n-gram rows, ~70% never touched before in the request) take no page faults on the critical path.
            let tp = TablePtr(table, len);
            let _ = std::thread::Builder::new().name("ple-populate".into()).spawn(move || {
                let tp = tp;
                let t0 = std::time::Instant::now();
                const STEP: usize = 64 << 20;
                let (mut off, mut fail) = (0usize, 0usize);
                while off < tp.1 {
                    let n = STEP.min(tp.1 - off);
                    // SAFETY: `off..off + n` lies inside the live table mapping (`TablePtr` contract).
                    if crate::model::weights::platform::populate_read_range(unsafe { tp.0.add(off) }, n).is_err() {
                        fail += 1;
                    }
                    off += n;
                }
                eprintln!("[ple_populate] bytes={} ms={:.0} fail_steps={fail}", tp.1, t0.elapsed().as_secs_f64() * 1e3);
            });
        }
        Self::build(PleRowSource::Mmap(TablePtr(table, len)), row_bytes, head_dim, async_mode)
    }

    /// Prefetcher over the SSD row reader (no mapping; no advise). `row_bytes` comes from `rows`.
    pub fn new_ssd(rows: std::sync::Arc<super::qwen4moe_ple_ssd::PleSsdRows>, row_bytes: usize, head_dim: usize, async_mode: bool) -> Self {
        Self::build(PleRowSource::Ssd(rows), row_bytes, head_dim, async_mode)
    }

    pub fn is_ssd(&self) -> bool {
        matches!(self.src, PleRowSource::Ssd(_))
    }

    fn source_kind(&self) -> PleSourceKind {
        if self.is_ssd() {
            PleSourceKind::Ssd
        } else {
            PleSourceKind::Mmap
        }
    }

    fn build(src: PleRowSource, row_bytes: usize, head_dim: usize, async_mode: bool) -> Self {
        let rowhash = laiath_diag::diag_env!("LAIATH_QWEN4MOE_PLE_ROWHASH").map(|v| v.trim() == "1").unwrap_or(false);
        let wsrc = src.clone();
        let alive = std::sync::Arc::new(());
        let latest = std::sync::Arc::new(std::sync::atomic::AtomicU64::new(0));
        let warm = std::sync::Arc::new(WarmCtr::default());
        #[cfg(test)]
        let ran =std::sync::Arc::new(std::sync::atomic::AtomicU64::new(0));
        let (mut tx, mut rx, mut handle) = (None, None, None);
        if async_mode {
            let (job_tx, job_rx) = std::sync::mpsc::channel::<Job>();
            let (done_tx, done_rx) = std::sync::mpsc::channel::<Done>();
            let token = alive.clone();
            let wlatest = latest.clone();
            let wwarm = warm.clone();
            #[cfg(test)]
            let wran = ran.clone();
            let h = std::thread::Builder::new()
                .name("ple-prefetch".into())
                .spawn(move || {
                    let _token = token;
                    for job in job_rx {
                        match job {
                            Job::Gather { seq, ids, advise } => {
                                if seq < wlatest.load(std::sync::atomic::Ordering::SeqCst) {
                                    continue; // superseded: nobody collects it
                                }
                                if advise {
                                    if let PleRowSource::Mmap(table) = &wsrc {
                                        advise_rows(table, row_bytes, &ids);
                                    }
                                }
                                #[cfg(test)]
                                wran.fetch_add(1, std::sync::atomic::Ordering::SeqCst);
                                let t0 = std::time::Instant::now();
                                let rows = gather_from(&wsrc, row_bytes, head_dim, &ids);
                                let gather_us = (t0.elapsed().as_micros() as u64).max(1);
                                if done_tx.send(Done { seq, rows, gather_us }).is_err() {
                                    break;
                                }
                            }
                            Job::Warm { ids } => {
                                if let PleRowSource::Ssd(s) = &wsrc {
                                    let mut uniq: Vec<i32> = ids.iter().flatten().copied().collect();
                                    uniq.sort_unstable();
                                    uniq.dedup();
                                    let t0 = std::time::Instant::now();
                                    let _ = s.rows(&uniq); // fills the CLOCK cache; the rows are dropped
                                    let us = (t0.elapsed().as_micros() as u64).max(1);
                                    wwarm.rows.fetch_add(uniq.len() as u64, std::sync::atomic::Ordering::Relaxed);
                                    wwarm.us.fetch_add(us, std::sync::atomic::Ordering::Relaxed);
                                }
                            }
                            #[cfg(test)]
                            Job::Panic => panic!("ple prefetch worker: test panic"),
                            #[cfg(test)]
                            Job::Hold(r) => {
                                let _ = r.recv();
                            }
                        }
                    }
                })
                .expect("spawn ple-prefetch worker");
            tx = Some(job_tx);
            rx = Some(done_rx);
            handle = Some(h);
        }
        Self {
            src,
            row_bytes,
            rowhash,
            rows_fnv: std::sync::Mutex::new(FNV_BASIS),
            head_dim,
            sync_only: !async_mode,
            inner: std::sync::Mutex::new(Inner { tx, rx, handle, next_seq: 0, outstanding: None, dead: false }),
            stats: std::sync::Mutex::new(StatsCell::default()),
            prefill: std::sync::Mutex::new(PrefillCell::default()),
            alive,
            latest,
            warm,
            #[cfg(test)]
            ran,
        }
    }

    pub fn is_async(&self) -> bool {
        !self.sync_only
    }

    /// Post `ids` to the worker; a second issue while one is outstanding replaces it (`dropped += 1`).
    pub fn issue(&self, ids: Vec<[i32; PLE_N_HEADS]>) {
        self.issue_kind(ids, 0);
    }

    /// Warm the SSD row cache with `ids` on the worker (SSD source + async mode only; no-op otherwise or on a dead
    /// worker). Never touches `outstanding` or `dropped`; the rows read are dropped.
    pub fn warm(&self, ids: Vec<[i32; PLE_N_HEADS]>) {
        if self.sync_only || !self.is_ssd() || ids.is_empty() {
            return;
        }
        let Ok(st) = self.inner.lock() else { return };
        if st.dead {
            return;
        }
        if matches!(st.tx.as_ref().map(|tx| tx.send(Job::Warm { ids }).is_ok()), Some(true)) {
            self.warm.issued.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
        }
    }

    /// Batched verify: concatenate every session's id sets (session order) and post them as ONE `issue`.
    /// Returns the number of id sets issued.
    pub fn issue_union(&self, per_session: &[Vec<[i32; PLE_N_HEADS]>]) -> usize {
        let ids: Vec<[i32; PLE_N_HEADS]> = per_session.iter().flatten().copied().collect();
        let n = ids.len();
        let sessions = per_session.iter().filter(|v| !v.is_empty()).count() as u64;
        if sessions > 1 {
            if let Ok(mut c) = self.stats.lock() {
                c.s.union_issues += 1;
                c.s.union_sessions_max = c.s.union_sessions_max.max(sessions);
            }
        }
        self.issue(ids);
        n
    }

    /// Batched draft: all sessions' next-token id sets warmed in ONE `warm` call (one worker job).
    pub fn warm_union(&self, per_session: &[Vec<[i32; PLE_N_HEADS]>]) {
        let ids: Vec<[i32; PLE_N_HEADS]> = per_session.iter().flatten().copied().collect();
        let sessions = per_session.iter().filter(|v| !v.is_empty()).count();
        if sessions > 1 {
            if let Ok(mut c) = self.stats.lock() {
                c.s.union_warms += 1;
            }
        }
        self.warm(ids);
    }

    /// `issue` from the previous step's drained point (`drain_issued += 1`).
    pub fn issue_drain(&self, ids: Vec<[i32; PLE_N_HEADS]>) {
        self.issue_kind(ids, 2);
    }

    /// `issue` plus the issue-time MADV_WILLNEED advise of every row (kind 3): for small chunks such as a
    /// speculative verify block, whose rows are new n-grams that are usually not resident. The advise starts
    /// all row reads at once instead of the worker faulting them in one by one. Counted like a plain issue.
    pub fn issue_advised(&self, ids: Vec<[i32; PLE_N_HEADS]>) {
        self.issue_kind(ids, 3);
    }

    /// Decode-entry fallback: returns true when the outstanding ids differ from `ids` and an issue was
    /// attempted (`entry_issued += 1` when the worker is alive). On a dead worker nothing is posted or
    /// counted and the next `collect` returns Err. Sync mode: no-op, false.
    pub fn ensure_issued(&self, ids: Vec<[i32; PLE_N_HEADS]>) -> bool {
        if self.sync_only {
            return false;
        }
        if let Ok(st) = self.inner.lock() {
            if matches!(&st.outstanding, Some((_, o)) if *o == ids) {
                return false;
            }
        }
        self.issue_kind(ids, 1);
        true
    }

    /// Clear the outstanding issue (`dropped += 1` when one existed); queued older jobs are skipped.
    pub fn drop_outstanding(&self) {
        let Ok(mut st) = self.inner.lock() else { return };
        self.latest.store(st.next_seq, std::sync::atomic::Ordering::SeqCst);
        if st.outstanding.take().is_some() {
            if let Ok(mut s) = self.stats.lock() {
                s.s.dropped += 1;
            }
        }
    }

    /// kind: 0 plain, 1 entry fallback, 2 drain, 3 plain + advise (`issue_advised`).
    fn issue_kind(&self, ids: Vec<[i32; PLE_N_HEADS]>, kind: u8) {
        if self.sync_only {
            return;
        }
        // WP18a: fault the rows in concurrently (the worker's gather then finds them resident). Advisory only.
        // The decode issue kinds (1 entry fallback, 2 drain) and kind 3 (small verify chunk) advise; kind 0 (prefill
        // chunk entry, tests) does not.
        let (mut advised, mut failed) = (0u64, 0u64);
        // q4m_dec G: the small-verify-chunk advise (kind 3, ~70 us of madvise calls for 5-8 rows x 16 heads on the
        // serial draft -> verify host path) moves to the worker; its counts then stay out of the stats.
        // With `LAIATH_G_PLE_POPULATE=1` the table is mapped up front, so kind 3 advises nothing at all.
        let populated = kind == 3 && g_ple_populate() && matches!(self.src, PleRowSource::Mmap(_));
        let worker_advise = kind == 3 && !populated && g_ple_advise_worker() && matches!(self.src, PleRowSource::Mmap(_));
        if let (PleRowSource::Mmap(table), true) = (&self.src, kind != 0 && !worker_advise && !populated) {
            for tok_ids in &ids {
                for &id in tok_ids {
                    let lo = (id as usize).saturating_mul(self.row_bytes);
                    match lo.checked_add(self.row_bytes) {
                        Some(hi) if id >= 0 && hi <= table.1 => {
                            // SAFETY: `lo..hi` lies inside the live table mapping (`TablePtr` contract).
                            match crate::model::weights::platform::advise_willneed_range(unsafe { table.0.add(lo) }, self.row_bytes) {
                                Ok(()) => advised += 1,
                                Err(_) => failed += 1,
                            }
                        }
                        _ => failed += 1,
                    }
                }
            }
        }
        let Ok(mut st) = self.inner.lock() else { return };
        if st.dead {
            return;
        }
        if let Ok(mut s) = self.stats.lock() {
            s.s.advise_rows += advised;
            s.s.advise_fail += failed;
        }
        let seq = st.next_seq;
        st.next_seq += 1;
        self.latest.store(seq, std::sync::atomic::Ordering::SeqCst);
        let sent = match st.tx.as_ref() {
            Some(tx) => tx.send(Job::Gather { seq, ids: ids.clone(), advise: worker_advise }).is_ok(),
            None => false,
        };
        if sent {
            let replaced = st.outstanding.replace((seq, ids)).is_some();
            if let Ok(mut s) = self.stats.lock() {
                s.s.issued += 1;
                match kind {
                    1 => s.s.entry_issued += 1,
                    2 => s.s.drain_issued += 1,
                    _ => {}
                }
                if replaced {
                    s.s.dropped += 1;
                }
            }
        } else {
            st.dead = true;
            st.outstanding = None;
        }
    }

    /// Rows of `needed` (`needed.len() * head_dim * PLE_N_HEADS` floats). Blocks on the worker when the outstanding
    /// issue equals `needed`; otherwise (mismatch, nothing issued, sync mode) gathers on the caller thread.
    /// A dead worker is an `Err`.
    pub fn collect(&self, needed: &[[i32; PLE_N_HEADS]]) -> Result<Vec<f32>, String> {
        self.collect_inner(needed, false)
    }

    /// `collect` for a prefill chunk: same rows, plus the RT-S6 prefill counters.
    pub fn collect_prefill(&self, needed: &[[i32; PLE_N_HEADS]]) -> Result<Vec<f32>, String> {
        self.collect_inner(needed, true)
    }

    fn collect_inner(&self, needed: &[[i32; PLE_N_HEADS]], prefill: bool) -> Result<Vec<f32>, String> {
        let mut wait_us = 0u64;
        let mut st = self.inner.lock().map_err(|_| "ple prefetch: state poisoned".to_string())?;
        if st.dead {
            return Err("ple prefetch: worker is dead".to_string());
        }
        let out = match st.outstanding.take() {
            Some((seq, ids)) if ids.as_slice() == needed => {
                let t0 = std::time::Instant::now();
                let rx = st.rx.as_ref().expect("async mode has a result channel");
                let (rows, gather_us) = loop {
                    match rx.recv() {
                        Ok(d) if d.seq == seq => {
                            break (d.rows, d.gather_us);
                        }
                        Ok(_) => continue, // result of a replaced / stale issue
                        Err(_) => {
                            st.dead = true;
                            return Err("ple prefetch: worker is dead".to_string());
                        }
                    }
                };
                let us = t0.elapsed().as_micros() as u64;
                wait_us = us;
                if let Ok(mut s) = self.stats.lock() {
                    s.s.collected += 1;
                    s.s.wait_us_total += us;
                    s.s.wait_us_max = s.s.wait_us_max.max(us);
                    if !prefill {
                        s.s.worker_gather_us_total += gather_us;
                    }
                }
                rows?
            }
            other => {
                let stale = !self.sync_only;
                let had = other.is_some();
                drop(other);
                drop(st);
                let t0 = std::time::Instant::now();
                let rows = gather_from(&self.src, self.row_bytes, self.head_dim, needed)?;
                let us = t0.elapsed().as_micros() as u64;
                if let Ok(mut s) = self.stats.lock() {
                    s.s.sync_gather_us_total += us;
                    if stale {
                        s.s.stale += 1;
                        if had {
                            s.s.dropped += 1;
                        }
                    }
                }
                rows
            }
        };
        // C-ROWHASH: the accept point (after the worker or the sync fallback resolved `out`); a discarded or stale
        // worker result never reaches here.
        if self.rowhash {
            let mut h = self.rows_fnv.lock().unwrap_or_else(|p| p.into_inner());
            *h = fnv_fold(*h, &out);
        }
        if let Ok(mut s) = self.stats.lock() {
            for ids in needed {
                s.s.rows_total += ids.len() as u64;
                for &id in ids {
                    if s.seen.insert(id) {
                        s.s.rows_unique += 1;
                    }
                }
            }
        }
        if prefill {
            if let Ok(mut p) = self.prefill.lock() {
                p.chunks += 1;
                p.wait_us_total += wait_us;
                for ids in needed {
                    p.rows_total += ids.len() as u64;
                    for &id in ids {
                        p.seen.insert(id);
                    }
                }
            }
        }
        Ok(out)
    }

    pub fn stats(&self) -> PleStats {
        let mut s = self.stats.lock().map(|s| s.s.clone()).unwrap_or_default();
        let o = std::sync::atomic::Ordering::Relaxed;
        s.warm_issued = self.warm.issued.load(o);
        s.warm_rows = self.warm.rows.load(o);
        s.warm_us_total = self.warm.us.load(o);
        s
    }

    /// The request-end stats line (counters reset); `None` when no row was collected since the last call.
    pub fn take_stats_line(&self) -> Option<String> {
        let mut c = self.stats.lock().ok()?;
        let mut s = std::mem::take(&mut *c).s;
        let o = std::sync::atomic::Ordering::Relaxed;
        s.warm_issued = self.warm.issued.swap(0, o);
        s.warm_rows = self.warm.rows.swap(0, o);
        s.warm_us_total = self.warm.us.swap(0, o);
        if s.rows_total == 0 && s.issued == 0 && s.warm_issued == 0 {
            return None;
        }
        let total = pin_fallback_count();
        let pin_fb = total.saturating_sub(PIN_FALLBACK_REPORTED.swap(total, std::sync::atomic::Ordering::Relaxed));
        let mut line = format!(
            "[ple_prefetch] stats issued={} collected={} wait_us_total={} wait_us_max={} rows_total={} rows_unique={} sync_gather_us_total={} stale={} dropped={} entry_issued={} drain_issued={} worker_gather_us_total={} pin_fallback={} advise_rows={} source={} warm_issued={} warm_rows={} warm_us_total={} union_issues={} union_sessions_max={} union_warms={}",
            s.issued, s.collected, s.wait_us_total, s.wait_us_max, s.rows_total, s.rows_unique, s.sync_gather_us_total, s.stale,
            s.dropped, s.entry_issued, s.drain_issued, s.worker_gather_us_total, pin_fb, s.advise_rows,
            self.source_kind().as_str(), s.warm_issued, s.warm_rows, s.warm_us_total,
            s.union_issues, s.union_sessions_max, s.union_warms
        );
        if self.rowhash {
            let mut h = self.rows_fnv.lock().unwrap_or_else(|p| p.into_inner());
            line.push_str(&format!(" rows_fnv={:016x}", *h));
            *h = FNV_BASIS;
        }
        Some(line)
    }

    /// SSD source miss counter (0 for the mmap source); callers take deltas.
    pub fn ssd_miss_count(&self) -> u64 {
        match &self.src {
            PleRowSource::Ssd(s) => s.miss_count(),
            PleRowSource::Mmap(_) => 0,
        }
    }

    /// The `[ple_ssd] stats` line of the SSD source (counters reset); `None` for the mmap source.
    pub fn take_ssd_stats_line(&self) -> Option<String> {
        match &self.src {
            PleRowSource::Ssd(s) => s.take_stats_line(),
            PleRowSource::Mmap(_) => None,
        }
    }

    /// The RT-S6 prefill line (counters reset); `None` when no prefill chunk was collected since the last call.
    pub fn take_prefill_line(&self) -> Option<String> {
        let mut c = self.prefill.lock().ok()?;
        let p = std::mem::take(&mut *c);
        if p.chunks == 0 {
            return None;
        }
        let unique = p.seen.len() as u64;
        Some(format!(
            "[ple_prefetch] prefill chunks={} rows_total={} rows_unique={} unique_lt_total={} wait_us_total={}",
            p.chunks, p.rows_total, unique, (unique < p.rows_total) as u8, p.wait_us_total
        ))
    }

    /// Print the request-end stats line to stderr when there is one.
    pub fn log_stats(&self) {
        self.drop_outstanding();
        if let Some(l) = self.take_prefill_line() {
            eprintln!("{l}");
        }
        if let Some(l) = self.take_stats_line() {
            eprintln!("{l}");
        }
        if let Some(l) = self.take_ssd_stats_line() {
            eprintln!("{l}");
        }
    }

    #[cfg(test)]
    fn alive_token(&self) -> std::sync::Weak<()> {
        std::sync::Arc::downgrade(&self.alive)
    }

    #[cfg(test)]
    fn poison_worker(&self) {
        if let Ok(st) = self.inner.lock() {
            if let Some(tx) = st.tx.as_ref() {
                let _ = tx.send(Job::Panic);
            }
        }
    }
}

impl Drop for PlePrefetcher {
    fn drop(&mut self) {
        let mut st = self.inner.lock().unwrap_or_else(|p| p.into_inner());
        st.tx = None; // closes the job channel: the worker leaves its loop
        if let Some(h) = st.handle.take() {
            let _ = h.join();
        }
        drop(st);
        let _ = &self.alive;
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Test inputs (what the header would carry); everything else below is derived from them.
    const HD: usize = 128;
    const EMB: usize = HD * PLE_N_HEADS;
    const EMBD: usize = 2048;
    const HC: usize = 4;
    const PLE_LAYER: u64 = 1;
    /// The GGUF arch string is a runtime value (`general.architecture`); the file carries no literal of it.
    fn arch() -> String {
        concat!("qwen4", "exp").to_string()
    }

    fn params() -> PleParams {
        let mut offs = [0u64; PLE_N_HEADS];
        let mut vocab = [0u64; PLE_N_HEADS];
        for h in 0..PLE_N_HEADS {
            vocab[h] = 20_000_003 + 10 * h as u64; // stand-in vocab sizes (formula input only)
            offs[h] = if h == 0 { 0 } else { offs[h - 1] + vocab[h - 1] };
        }
        PleParams {
            ngram_size: 3,
            heads_per_ngram: 8,
            conv_kernel: 4,
            eos_token_id: 248044,
            image_token_id: 248056,
            layer_multipliers: [0x9E37_79B9_7F4A_7C15, 0xC2B2_AE3D_27D4_EB4F, 0x1656_67B1_9E37_79F9],
            head_offsets: offs,
            head_vocab_sizes: vocab,
            head_dim: HD,
            emb_len: EMB,
            conv_channels: HC * EMBD,
            layer: PLE_LAYER as usize,
        }
    }

    fn meta_gguf(skip: Option<&str>, short_offsets: bool) -> GgufFile {
        use crate::model::gguf::GgufValue;
        let p = params();
        let a = arch();
        let mut md = std::collections::HashMap::new();
        let arr = |v: &[u64]| GgufValue::Array(v.iter().map(|x| GgufValue::U64(*x)).collect());
        md.insert("general.architecture".to_string(), GgufValue::String(a.clone()));
        md.insert(format!("{a}.ple.ngram_size"), GgufValue::U32(3));
        md.insert(format!("{a}.ple.heads_per_ngram"), GgufValue::U32(8));
        md.insert(format!("{a}.ple.conv_kernel"), GgufValue::U32(4));
        md.insert(format!("{a}.ple.eos_token_id"), GgufValue::U32(248044));
        md.insert(format!("{a}.ple.image_token_id"), GgufValue::U32(248056));
        md.insert(format!("{a}.ple.layer_multipliers"), arr(&p.layer_multipliers));
        let offs = if short_offsets { &p.head_offsets[..15] } else { &p.head_offsets[..] };
        md.insert(format!("{a}.ple.head_offsets"), arr(offs));
        md.insert(format!("{a}.ple.head_vocab_sizes"), arr(&p.head_vocab_sizes));
        md.insert(format!("{a}.ple.layers"), arr(&[PLE_LAYER]));
        md.insert(format!("{a}.embedding_length_per_layer_input"), GgufValue::U32(HD as u32));
        md.insert(format!("{a}.embedding_length"), GgufValue::U32(EMBD as u32));
        md.insert(format!("{a}.hyper_connection.count"), GgufValue::U32(HC as u32));
        if let Some(k) = skip {
            md.remove(&format!("{a}.{k}"));
        }
        GgufFile {
            path: std::path::PathBuf::new(),
            version: 3,
            metadata: md,
            tensors: Vec::new(),
            tensor_map: std::collections::HashMap::new(),
            data_offset: 0,
            alignment: 32,
            shards: Vec::new(),
        }
    }

    #[laiath_test_macros::laiath_test(
        wl="ALL", suite="Pre-Checkin,CI", tier="T1", status="active", needs_gpu="no",
        model="model-agnostic", feature="qwen4moe-ple", exe="none", api="none",
        judgment="deterministic-assert",
    )]
    #[test]
    fn ple_params_from_meta() {
        let want = params();
        let got = PleParams::from_meta(&meta_gguf(None, false)).expect("from_meta");
        assert_eq!(got.ngram_size, want.ngram_size);
        assert_eq!(got.heads_per_ngram, want.heads_per_ngram);
        assert_eq!(got.conv_kernel, 4);
        assert_eq!(got.eos_token_id, want.eos_token_id);
        assert_eq!(got.image_token_id, want.image_token_id);
        assert_eq!(got.layer_multipliers, want.layer_multipliers);
        assert_eq!(got.head_offsets, want.head_offsets);
        assert_eq!(got.head_vocab_sizes, want.head_vocab_sizes);
        assert_eq!(got.conv_hist_cols(), (want.conv_kernel - 1) * want.ngram_size);
        // Dims come from the header, derived from the inputs (not from compiled-in constants).
        assert_eq!((got.head_dim, got.emb_len, got.conv_channels, got.layer), (HD, HD * PLE_N_HEADS, HC * EMBD, PLE_LAYER as usize));
        assert_eq!(ple_state_elems(&got), got.conv_hist_cols() * HC * EMBD);
        // Positive controls: a short array and a missing key each fail and name the key.
        let e = PleParams::from_meta(&meta_gguf(None, true)).unwrap_err();
        assert!(e.contains(".ple.head_offsets"), "{e}");
        for key in ["ple.eos_token_id", "embedding_length_per_layer_input", "embedding_length", "ple.layers"] {
            let e = PleParams::from_meta(&meta_gguf(Some(key), false)).unwrap_err();
            assert!(e.contains(key), "{key}: {e}");
        }
        // image_token_id and hyper_connection.count are optional (count defaults to 4).
        let g = PleParams::from_meta(&meta_gguf(Some("ple.image_token_id"), false)).unwrap();
        assert_eq!(g.image_token_id, 0);
        let g = PleParams::from_meta(&meta_gguf(Some("hyper_connection.count"), false)).unwrap();
        assert_eq!(g.conv_channels, HC * EMBD);
        // Positive control: a different head width changes every derived dim (the fields are read, not constants).
        let mut gg = meta_gguf(None, false);
        gg.metadata.insert(format!("{}.embedding_length_per_layer_input", arch()), crate::model::gguf::GgufValue::U32(160));
        let g = PleParams::from_meta(&gg).unwrap();
        assert_eq!((g.head_dim, g.emb_len), (160, 160 * PLE_N_HEADS));
    }

    /// F7 formula written out by hand for one token context (a, b, c = token, prev, prev2).
    fn hand(a: u64, b: u64, c: u64, p: &PleParams) -> [i32; PLE_N_HEADS] {
        let m = p.layer_multipliers;
        let two = a.wrapping_mul(m[0]) ^ b.wrapping_mul(m[1]);
        let three = two ^ c.wrapping_mul(m[2]);
        let mut o = [0i32; PLE_N_HEADS];
        for g in 0..8 {
            o[g] = (two % p.head_vocab_sizes[g] + p.head_offsets[g]) as i32;
            o[8 + g] = (three % p.head_vocab_sizes[8 + g] + p.head_offsets[8 + g]) as i32;
        }
        o
    }

    #[laiath_test_macros::laiath_test(
        wl="ALL", suite="Pre-Checkin,CI", tier="T1", status="active", needs_gpu="no",
        model="model-agnostic", feature="qwen4moe-ple", exe="none", api="none",
        judgment="deterministic-assert",
    )]
    #[test]
    fn ple_row_ids_golden() {
        let p = params();
        let e = p.eos_token_id;
        let toks: [u32; 8] = [11, 248044, 22, 33, 248056, 44, 55, 66];
        for i in 0..toks.len() {
            let h = &toks[..=i];
            let t = |k: usize| -> Option<u64> { if k <= i { Some(toks[i - k] as u64) } else { None } };
            // hand-derived context: a missing or EOS predecessor cuts the window to EOS.
            let a = toks[i] as u64;
            let (b, c) = match t(1) {
                None => (e, e),
                Some(x) if x == e => (e, e),
                Some(x) => match t(2) {
                    None => (x, e),
                    Some(y) if y == e => (x, e),
                    Some(y) => (x, y),
                },
            };
            assert_eq!(ple_row_ids(h, &p), hand(a, b, c, &p), "token index {i}");
        }
        // The token's own EOS does not cut its own context: [.., 22, 248044] keeps 22 as b.
        let own = ple_row_ids(&[9, 22, 248044], &p);
        assert_eq!(own, hand(248044, 22, 9, &p));
        // The history resets at both 248044 and 248056 ids: tokens before an EOS never matter.
        assert_eq!(ple_row_ids(&[1, 2, 248044, 7, 8], &p), ple_row_ids(&[5, 6, 248044, 7, 8], &p));
        // Positive control: a different token before the cut-free window changes the ids.
        assert_ne!(ple_row_ids(&[1, 7, 8], &p), ple_row_ids(&[5, 7, 8], &p));
        // 248056 as the current token hashes as itself (image stand-in), no special casing.
        assert_eq!(ple_row_ids(&[3, 248056], &p), hand(248056, 3, e, &p));
    }

    const SYN_ROWS: usize = 64;

    /// Synthetic IQ4_NL table: `SYN_ROWS` rows of `row_bytes`, 18-byte blocks (f16 scale + 16 nibble bytes)
    /// with a finite scale so equal rows compare equal as floats.
    fn synth_table() -> (Vec<u8>, usize) {
        let row_bytes = tensor_byte_size_for_dtype(PLE_ROW_DTYPE, HD);
        let mut t = vec![0u8; SYN_ROWS * row_bytes];
        let mut x = 0x1234_5678u32;
        for (i, b) in t.iter_mut().enumerate() {
            x = x.wrapping_mul(1664525).wrapping_add(1013904223);
            *b = (x >> 24) as u8;
            if i % 18 == 1 {
                *b = 0x3c; // f16 high byte: scale ~1.0 .. 2.0
            }
        }
        (t, row_bytes)
    }

    fn syn_ids(seed: i32) -> [i32; PLE_N_HEADS] {
        let mut o = [0i32; PLE_N_HEADS];
        for (k, v) in o.iter_mut().enumerate() {
            *v = (seed * 7 + k as i32 * 5) % SYN_ROWS as i32;
        }
        o
    }

    fn prefetcher(t: &[u8], rb: usize) -> PlePrefetcher {
        // SAFETY: `t` outlives the prefetcher in every test below (dropped first / declared earlier).
        unsafe { PlePrefetcher::new(t.as_ptr(), t.len(), rb, HD, true) }
    }

    fn bits(v: &[f32]) -> Vec<u32> {
        v.iter().map(|f| f.to_bits()).collect()
    }

    #[laiath_test_macros::laiath_test(
        wl="ALL", suite="Pre-Checkin,CI", tier="T1", status="active", needs_gpu="no",
        model="model-agnostic", feature="qwen4moe-ple", exe="none", api="none",
        judgment="deterministic-assert",
    )]
    #[test]
    fn prefetch_matches_sync() {
        let (t, rb) = synth_table();
        let pf = prefetcher(&t, rb);
        for seed in 0..8 {
            let ids = syn_ids(seed);
            let mut want = vec![0f32; EMB];
            gather_rows(&t, rb, HD, &ids, &mut want).unwrap();
            pf.issue(vec![ids]);
            let got = pf.collect(&[ids]).unwrap();
            assert_eq!(bits(&got), bits(&want), "seed {seed}");
        }
        let s = pf.stats();
        assert_eq!((s.issued, s.collected, s.stale), (8, 8, 0));
        // Positive control: rows of different ids differ, so the equality above is not vacuous.
        let mut other = vec![0f32; EMB];
        gather_rows(&t, rb, HD, &syn_ids(100), &mut other).unwrap();
        pf.issue(vec![syn_ids(0)]);
        let got = pf.collect(&[syn_ids(0)]).unwrap();
        assert_ne!(bits(&got), bits(&other));
    }

    /// R4/R7: the real header gives the Qwen4-35B-A3B PLE dims (head 128, 16 heads, emb 2048, conv 8192,
    /// state 73728, 160003584 rows). Control: the Flash Next head width 160 would not match.
    #[laiath_test_macros::laiath_test(
        wl="ALL", suite="Nightly", tier="T1", status="ignored", needs_gpu="no",
        model="model-agnostic", feature="qwen4moe-ple", exe="none", api="none",
        judgment="deterministic-assert",
    )]
    #[test]
    #[ignore]
    fn ple_params_real_header() {
        let path = std::env::var("LAIATH_Q4M_GGUF").expect("LAIATH_Q4M_GGUF must name the first GGUF shard");
        let gguf = GgufFile::open(&path).expect("open gguf");
        let p = PleParams::from_meta(&gguf).expect("ple params");
        let ple = Qwen4MoePle::from_gguf(&gguf, p.head_dim).expect("ple tensor");
        eprintln!(
            "ple head_dim={} emb_len={} conv_channels={} state={} layer={} rows={} row_bytes={}",
            p.head_dim, p.emb_len, p.conv_channels, ple_state_elems(&p), p.layer, ple.info.dims[1], ple.row_bytes
        );
        assert_eq!(p.head_dim, 128);
        assert_eq!(p.heads_per_ngram * (p.ngram_size - 1), 16);
        assert_eq!(p.emb_len, 2048);
        assert_eq!(p.conv_channels, 8192);
        assert_eq!(ple_state_elems(&p), 3 * 3 * 8192);
        assert_eq!(ple.info.dims[1], 160_003_584);
        assert_eq!(ple.row_bytes, 72);
        assert_eq!(p.layer, 1);
        assert_ne!(p.head_dim, 160, "control: not the Flash Next width");
    }

    #[laiath_test_macros::laiath_test(
        wl="ALL", suite="Nightly", tier="T1", status="ignored", needs_gpu="no",
        model="model-agnostic", feature="qwen4moe-ple", exe="none", api="none",
        judgment="deterministic-assert",
    )]
    #[test]
    #[ignore]
    fn prefetch_matches_sync_real_table() {
        let path = std::env::var("LAIATH_Q4M_GGUF").expect("LAIATH_Q4M_GGUF must name the first GGUF shard");
        let gguf = GgufFile::open(&path).expect("open gguf");
        let params = PleParams::from_meta(&gguf).expect("ple params");
        let ple = Qwen4MoePle::from_gguf(&gguf, params.head_dim).expect("ple tensor");
        let wc = crate::model::weights::WeightCache::load(&gguf).expect("weight cache");
        let table = wc.slice_tensor(&ple.info, ple.table_bytes());
        let pf = unsafe { PlePrefetcher::new(table.as_ptr(), table.len(), ple.row_bytes, params.head_dim, true) };
        let hist: Vec<u32> = vec![11, 4021, 99_000, 123_456, 7, 248_044, 31_337, 5];
        for i in 1..=hist.len() {
            let ids = ple_row_ids(&hist[..i], &params);
            let mut want = vec![0f32; params.emb_len];
            gather_rows(table, ple.row_bytes, params.head_dim, &ids, &mut want).unwrap();
            pf.issue(vec![ids]);
            let got = pf.collect(&[ids]).unwrap();
            assert_eq!(bits(&got), bits(&want), "history prefix {i}");
        }
        assert_eq!(pf.stats().stale, 0);
        drop(pf);
    }

    #[laiath_test_macros::laiath_test(
        wl="ALL", suite="Pre-Checkin,CI", tier="T1", status="active", needs_gpu="no",
        model="model-agnostic", feature="qwen4moe-ple", exe="none", api="none",
        judgment="deterministic-assert",
    )]
    #[test]
    fn ple_prefetcher_drop_joins() {
        let (t, rb) = synth_table();
        let pf = prefetcher(&t, rb);
        let token = pf.alive_token();
        assert!(token.upgrade().is_some(), "worker holds the token while alive");
        pf.issue(vec![syn_ids(3)]); // drop from the outstanding state
        drop(pf);
        assert!(token.upgrade().is_none(), "worker thread must be joined by drop");
        // idle state too
        let pf = prefetcher(&t, rb);
        let token = pf.alive_token();
        drop(pf);
        assert!(token.upgrade().is_none());
        // worker panicked (state lock may be poisoned): drop still joins
        let pf = prefetcher(&t, rb);
        let token = pf.alive_token();
        pf.poison_worker();
        drop(pf);
        assert!(token.upgrade().is_none(), "drop after a panicked worker must join");
        // `inner` poisoned by a panicking lock holder: drop still joins
        let pf = prefetcher(&t, rb);
        let token = pf.alive_token();
        std::thread::scope(|s| {
            let r = s
                .spawn(|| {
                    let _g = pf.inner.lock().unwrap();
                    panic!("poison inner");
                })
                .join();
            assert!(r.is_err());
        });
        assert!(pf.inner.is_poisoned());
        drop(pf);
        assert!(token.upgrade().is_none(), "drop after a poisoned inner lock must join");
    }

    #[laiath_test_macros::laiath_test(
        wl="ALL", suite="Pre-Checkin,CI", tier="T1", status="active", needs_gpu="no",
        model="model-agnostic", feature="qwen4moe-ple", exe="none", api="none",
        judgment="deterministic-assert",
    )]
    #[test]
    fn ple_prefetcher_state_table() {
        let (t, rb) = synth_table();
        let rows = |ids: [i32; PLE_N_HEADS]| {
            let mut o = vec![0f32; EMB];
            gather_rows(&t, rb, HD, &ids, &mut o).unwrap();
            bits(&o)
        };
        let (a, b) = (syn_ids(1), syn_ids(2));
        // idle collect: sync rows, never blocks, counted stale.
        let pf = prefetcher(&t, rb);
        assert_eq!(bits(&pf.collect(&[a]).unwrap()), rows(a));
        assert_eq!(pf.stats().stale, 1);
        assert_eq!(pf.stats().collected, 0);
        // second issue replaces the outstanding one: collect returns the latest ids' rows.
        pf.issue(vec![a]);
        pf.issue(vec![b]);
        assert_eq!(bits(&pf.collect(&[b]).unwrap()), rows(b));
        assert_eq!(pf.stats().stale, 1);
        // a collect that follows is idle again (the outstanding slot was consumed).
        assert_eq!(bits(&pf.collect(&[b]).unwrap()), rows(b));
        assert_eq!(pf.stats().stale, 2);
        // dead worker: collect is an Err, drop still joins.
        let pf = prefetcher(&t, rb);
        let token = pf.alive_token();
        pf.poison_worker();
        pf.issue(vec![a]);
        assert!(pf.collect(&[a]).is_err());
        assert!(pf.collect(&[a]).is_err(), "stays dead");
        drop(pf);
        assert!(token.upgrade().is_none());
    }

    #[laiath_test_macros::laiath_test(
        wl="ALL", suite="Pre-Checkin,CI", tier="T1", status="active", needs_gpu="no",
        model="model-agnostic", feature="qwen4moe-ple", exe="none", api="none",
        judgment="deterministic-assert",
    )]
    #[test]
    fn prefetch_stale_ids_fall_back_sync() {
        let (t, rb) = synth_table();
        let pf = prefetcher(&t, rb);
        let (issued, needed) = (syn_ids(4), syn_ids(5));
        let mut want = vec![0f32; EMB];
        gather_rows(&t, rb, HD, &needed, &mut want).unwrap();
        pf.issue(vec![issued]);
        let got = pf.collect(&[needed]).unwrap();
        assert_eq!(bits(&got), bits(&want));
        let s = pf.stats();
        assert_eq!((s.issued, s.collected, s.stale), (1, 0, 1));
        // Positive control: rows of the issued ids are not the needed rows.
        let mut other = vec![0f32; EMB];
        gather_rows(&t, rb, HD, &issued, &mut other).unwrap();
        assert_ne!(bits(&got), bits(&other));
    }

    /// DA-41 (d): over an mmap-backed table, rows gathered after the issue-time `advise_willneed_range`
    /// equal `gather_rows` on the plain table; `advise_rows` = 16 per step; a misaligned start is `Ok`.
    /// Control: a row id outside the table is counted as a failed advise, not advised as a hit.
    #[laiath_test_macros::laiath_test(
        wl="ALL", suite="Pre-Checkin,CI", tier="T1", status="active", needs_gpu="no",
        model="model-agnostic", feature="qwen4moe-ple", exe="none", api="none",
        judgment="deterministic-assert",
    )]
    #[test]
    fn ple_willneed_rows_equal() {
        let (t, rb) = synth_table();
        let mut map = memmap2::MmapMut::map_anon(t.len()).expect("anon map");
        map.copy_from_slice(&t);
        let map = map.make_read_only().expect("read-only");
        let pf = unsafe { PlePrefetcher::new(map.as_ptr(), map.len(), rb, HD, true) };
        for seed in 0..4 {
            let ids = syn_ids(seed);
            let mut want = vec![0f32; EMB];
            gather_rows(&t, rb, HD, &ids, &mut want).unwrap();
            pf.issue_drain(vec![ids]);
            assert_eq!(pf.stats().advise_rows, 16 * (seed as u64 + 1));
            let got = pf.collect(&[ids]).unwrap();
            assert_eq!(bits(&got), bits(&want), "seed {seed}");
        }
        assert_eq!(pf.stats().advise_fail, 0);
        // A misaligned start still returns Ok.
        crate::model::weights::platform::advise_willneed_range(unsafe { map.as_ptr().add(1) }, 10).unwrap();
        // Control A: a prefill-shaped kind-0 issue advises nothing.
        let before = pf.stats();
        pf.issue(vec![syn_ids(0); 4]);
        assert_eq!(pf.stats().advise_rows, before.advise_rows);
        assert_eq!(pf.stats().advise_fail, before.advise_fail);
        // Control B: an id past the table counts one failure and 15 advised rows.
        let before = pf.stats();
        let mut bad = syn_ids(0);
        bad[0] = SYN_ROWS as i32 + 5;
        pf.issue_drain(vec![bad]);
        assert_eq!(pf.stats().advise_fail, before.advise_fail + 1);
        assert_eq!(pf.stats().advise_rows, before.advise_rows + 15);
    }

    #[laiath_test_macros::laiath_test(
        wl="ALL", suite="Pre-Checkin,CI", tier="T1", status="active", needs_gpu="no",
        model="model-agnostic", feature="qwen4moe-ple", exe="none", api="none",
        judgment="deterministic-assert",
    )]
    #[test]
    fn ple_prefetcher_drain_issue_table() {
        let (t, rb) = synth_table();
        let rows = |ids: [i32; PLE_N_HEADS]| {
            let mut o = vec![0f32; EMB];
            gather_rows(&t, rb, HD, &ids, &mut o).unwrap();
            bits(&o)
        };
        let (a, b, c) = (syn_ids(1), syn_ids(2), syn_ids(3));
        // (1) matched ensure_issued after a drain issue does nothing.
        let pf = prefetcher(&t, rb);
        pf.issue_drain(vec![a]);
        assert!(!pf.ensure_issued(vec![a]));
        let s = pf.stats();
        assert_eq!((s.issued, s.entry_issued, s.drain_issued), (1, 0, 1));
        // (3) a matched decode collect adds the worker gather time; collect_prefill adds none.
        assert_eq!(bits(&pf.collect(&[a]).unwrap()), rows(a));
        let w = pf.stats().worker_gather_us_total;
        assert!(w > 0, "worker_gather_us_total {w}");
        pf.issue(vec![a, b]);
        pf.collect_prefill(&[a, b]).unwrap();
        assert_eq!(pf.stats().worker_gather_us_total, w);
        // (2) a mismatching ensure_issued replaces the drain issue.
        let pf = prefetcher(&t, rb);
        pf.issue_drain(vec![a]);
        assert!(pf.ensure_issued(vec![b]));
        let s = pf.stats();
        assert_eq!((s.dropped, s.entry_issued, s.drain_issued), (1, 1, 1));
        assert_eq!(bits(&pf.collect(&[b]).unwrap()), rows(b));
        assert_eq!(pf.stats().stale, 0);
        // (4) drop_outstanding, then a collect is a sync gather (stale).
        let pf = prefetcher(&t, rb);
        pf.issue_drain(vec![a]);
        pf.drop_outstanding();
        assert_eq!(pf.stats().dropped, 1);
        assert_eq!(bits(&pf.collect(&[a]).unwrap()), rows(a));
        let s = pf.stats();
        assert_eq!((s.stale, s.dropped), (1, 1));
        // (5) drop at close, then ensure_issued re-issues.
        let pf = prefetcher(&t, rb);
        pf.issue_drain(vec![a]);
        pf.drop_outstanding();
        assert!(pf.ensure_issued(vec![a]));
        assert_eq!(pf.stats().entry_issued, 1);
        assert_eq!(bits(&pf.collect(&[a]).unwrap()), rows(a));
        // (6) stats line keys and the issued == collected + dropped invariant after the close drop.
        let pf = prefetcher(&t, rb);
        pf.issue_drain(vec![a]);
        pf.collect(&[a]).unwrap();
        assert!(pf.ensure_issued(vec![b]));
        pf.drop_outstanding(); // what log_stats does first
        let line = pf.take_stats_line().expect("stats line");
        let tail = line.split(" stale=").nth(1).expect("stale key");
        let kv: Vec<&str> = tail.split(' ').collect();
        assert_eq!(&kv[0], &"0", "{line}");
        assert_eq!(&kv[1..4], &["dropped=1", "entry_issued=1", "drain_issued=1"], "{line}");
        // WP18a: ` pin_fallback=<n> advise_rows=<n>` follow worker_gather_us_total; 2 issues x 16 rows advised.
        // WP1b: a trailing `source=mmap|ssd` follows; with the row hash off no `rows_fnv=` key appears.
        // Batched MTP: `union_issues= union_sessions_max= union_warms=` trail the warm keys.
        assert!(kv[4].starts_with("worker_gather_us_total=") && kv.len() == 14, "{line}");
        // M-3: `warm_issued= warm_rows= warm_us_total=` trail the source key.
        assert_eq!(&kv[8..11], &["warm_issued=0", "warm_rows=0", "warm_us_total=0"], "{line}");
        assert_eq!(&kv[11..], &["union_issues=0", "union_sessions_max=0", "union_warms=0"], "{line}");
        assert!(kv[5].starts_with("pin_fallback="), "{line}");
        assert_eq!(kv[6], "advise_rows=32", "{line}");
        assert_eq!(kv[7], "source=mmap", "{line}");
        assert!(!line.contains("rows_fnv="), "{line}");
        assert!(line.contains("issued=2 collected=1 "), "{line}"); // 2 == 1 + 1
        // (7) skip: A, B, C queued behind a held worker; only C runs.
        let pf = prefetcher(&t, rb);
        let (gate_tx, gate_rx) = std::sync::mpsc::channel::<()>();
        assert!(pf.inner.lock().unwrap().tx.as_ref().unwrap().send(Job::Hold(gate_rx)).is_ok(), "send failed: receiver dropped");
        pf.issue(vec![a]);
        pf.issue(vec![b]);
        pf.issue(vec![c]);
        assert!(gate_tx.send(()).is_ok(), "send failed: receiver dropped");
        assert_eq!(bits(&pf.collect(&[c]).unwrap()), rows(c));
        let ran = pf.ran.load(std::sync::atomic::Ordering::SeqCst);
        assert!(ran < 3, "worker ran {ran} jobs");
        let s = pf.stats();
        assert_eq!((s.issued, s.collected, s.dropped), (3, 1, 2));
    }

    #[laiath_test_macros::laiath_test(
        wl="ALL", suite="Pre-Checkin,CI", tier="T1", status="active", needs_gpu="no",
        model="model-agnostic", feature="qwen4moe-ple", exe="none", api="none",
        judgment="deterministic-assert",
    )]
    #[test]
    fn gather_rows_batched_matches_loop() {
        let (t, rb) = synth_table();
        // 12 tokens x 16 ids drawn from a 64-row table: repeats within and across tokens are certain.
        let mut ids: Vec<[i32; PLE_N_HEADS]> = (0..12).map(|s| syn_ids(s % 5)).collect();
        ids[3] = [7; PLE_N_HEADS];
        let mut want = vec![0f32; ids.len() * EMB];
        for (i, r) in ids.iter().enumerate() {
            gather_rows(&t, rb, HD, r, &mut want[i * EMB..(i + 1) * EMB]).unwrap();
        }
        let mut got = vec![0f32; ids.len() * EMB];
        gather_rows_batched(&t, rb, HD, &ids, &mut got).unwrap();
        assert_eq!(bits(&got), bits(&want));
        let flat: std::collections::HashSet<i32> = ids.iter().flatten().copied().collect();
        assert!(flat.len() < ids.len() * PLE_N_HEADS, "ids must repeat for the dedup path to run");
        // Positive control: a mutated id changes the output, so the equality is not vacuous.
        let mut ids2 = ids.clone();
        ids2[5][2] = (ids2[5][2] + 1) % SYN_ROWS as i32;
        let mut other = vec![0f32; ids.len() * EMB];
        gather_rows_batched(&t, rb, HD, &ids2, &mut other).unwrap();
        assert_ne!(bits(&other), bits(&want));
        // Error paths match the loop: out of range id, wrong out length.
        assert!(gather_rows_batched(&t, rb, HD, &[[SYN_ROWS as i32; PLE_N_HEADS]], &mut got[..EMB]).is_err());
        assert!(gather_rows_batched(&t, rb, HD, &ids, &mut got[..EMB]).is_err());
        // The prefetcher's multi-token issue returns the same rows.
        let pf = prefetcher(&t, rb);
        pf.issue(ids.clone());
        assert_eq!(bits(&pf.collect_prefill(&ids).unwrap()), bits(&want));
        let line = pf.take_prefill_line().expect("prefill line");
        assert!(line.contains("chunks=1") && line.contains("unique_lt_total=1"), "{line}");
    }

    /// An SSD-source prefetcher over a file holding `t` (buffered reads: tmpfs has no O_DIRECT).
    fn ssd_pf(t: &[u8], rb: usize, name: &str, async_mode: bool) -> (PlePrefetcher, std::path::PathBuf) {
        let dir = std::path::PathBuf::from(concat!(env!("CARGO_MANIFEST_DIR"), "/../../../.laiath/tmp/run"));
        std::fs::create_dir_all(&dir).unwrap();
        let path = dir.join(format!("ple_pf_{name}_{}.bin", std::process::id()));
        std::fs::write(&path, t).unwrap();
        let rows = super::super::qwen4moe_ple_ssd::PleSsdRows::open_with_threads(&path, 0, rb, SYN_ROWS as u64, 1 << 20, false, 1).unwrap();
        (PlePrefetcher::new_ssd(std::sync::Arc::new(rows), rb, HD, async_mode), path)
    }

    fn mmap_pf(t: &[u8], rb: usize, async_mode: bool) -> PlePrefetcher {
        // SAFETY: `t` outlives the prefetcher in the tests below.
        unsafe { PlePrefetcher::new(t.as_ptr(), t.len(), rb, HD, async_mode) }
    }

    /// Value of the space-separated `key=` field of a stats line.
    fn field<'a>(line: &'a str, key: &str) -> &'a str {
        line.split(' ').find_map(|p| p.strip_prefix(key)).unwrap_or_else(|| panic!("no {key} in {line}"))
    }

    /// Per-token reference rows (today's `gather_rows` loop).
    fn ref_rows(t: &[u8], rb: usize, ids: &[[i32; PLE_N_HEADS]]) -> Vec<f32> {
        let mut out = vec![0f32; ids.len() * EMB];
        for (i, r) in ids.iter().enumerate() {
            gather_rows(t, rb, HD, r, &mut out[i * EMB..(i + 1) * EMB]).unwrap();
        }
        out
    }

    #[laiath_test_macros::laiath_test(
        wl="ALL", suite="Pre-Checkin,CI", tier="T1", status="active", needs_gpu="no",
        model="model-agnostic", feature="qwen4moe-ple", exe="none", api="none",
        judgment="deterministic-assert",
    )]
    #[test]
    fn prefetcher_ssd_source_equals_mmap() {
        let (t, rb) = synth_table();
        let prefill: Vec<[i32; PLE_N_HEADS]> = (0..6).map(|s| syn_ids(s % 4)).collect();
        for async_mode in [true, false] {
            let mm = mmap_pf(&t, rb, async_mode);
            let (ssd, path) = ssd_pf(&t, rb, if async_mode { "eq_a" } else { "eq_s" }, async_mode);
            assert!(ssd.is_ssd() && !mm.is_ssd());
            for seed in 0..5 {
                let a = syn_ids(seed);
                mm.issue(vec![a]);
                ssd.issue(vec![a]);
                let (x, y) = (mm.collect(&[a]).unwrap(), ssd.collect(&[a]).unwrap());
                assert_eq!(bits(&x), bits(&y), "async={async_mode} seed {seed}");
                assert_eq!(bits(&y), bits(&ref_rows(&t, rb, &[a])));
            }
            mm.issue(prefill.clone());
            ssd.issue(prefill.clone());
            let (x, y) = (mm.collect_prefill(&prefill).unwrap(), ssd.collect_prefill(&prefill).unwrap());
            assert_eq!(bits(&x), bits(&y), "prefill async={async_mode}");
            // RT-43: the Ssd prefetcher reports `[ple_ssd]` reads, the Mmap one has no line.
            let l = ssd.take_ssd_stats_line().expect("ssd line");
            assert!(l.starts_with("[ple_ssd] stats "), "{l}");
            assert!(field(&l, "reads=").parse::<u64>().unwrap() > 0, "{l}");
            assert!(mm.take_ssd_stats_line().is_none());
            assert!(field(&ssd.take_stats_line().unwrap(), "source=") == "ssd");
            assert!(field(&mm.take_stats_line().unwrap(), "source=") == "mmap");
            drop(ssd);
            let _ = std::fs::remove_file(path);
        }
        // Positive control: different ids give different rows, so the equality is not vacuous.
        let mm = mmap_pf(&t, rb, false);
        assert_ne!(bits(&mm.collect(&[syn_ids(0)]).unwrap()), bits(&mm.collect(&[syn_ids(1)]).unwrap()));
    }

    #[laiath_test_macros::laiath_test(
        wl="ALL", suite="Pre-Checkin,CI", tier="T1", status="active", needs_gpu="no",
        model="model-agnostic", feature="qwen4moe-ple", exe="none", api="none",
        judgment="deterministic-assert",
    )]
    #[test]
    fn prefetcher_mmap_unchanged() {
        let (t, rb) = synth_table();
        let mut ids: Vec<[i32; PLE_N_HEADS]> = (0..12).map(|s| syn_ids(s % 5)).collect();
        ids[3] = [7; PLE_N_HEADS];
        // Frozen copy of the pre-refactor `gather_rows_batched` (sort slots, dequantise each unique id once).
        let frozen_batched = |ids: &[[i32; PLE_N_HEADS]]| -> Vec<f32> {
            let mut out = vec![0f32; ids.len() * EMB];
            let mut slots: Vec<(i32, usize)> = Vec::new();
            for (tk, tok) in ids.iter().enumerate() {
                for (k, &id) in tok.iter().enumerate() {
                    slots.push((id, tk * PLE_N_HEADS + k));
                }
            }
            slots.sort_unstable();
            let mut row = vec![0f32; HD];
            let mut cur: Option<i32> = None;
            for &(id, slot) in &slots {
                if cur != Some(id) {
                    let lo = id as usize * rb;
                    laiath_model::dequant_ref::dequant_row(PLE_ROW_DTYPE, &t[lo..lo + rb], &mut row).unwrap();
                    cur = Some(id);
                }
                out[slot * HD..(slot + 1) * HD].copy_from_slice(&row);
            }
            out
        };
        let want_loop = ref_rows(&t, rb, &ids);
        let want_batched = frozen_batched(&ids);
        assert_eq!(bits(&want_loop), bits(&want_batched));
        let mut got = vec![0f32; ids.len() * EMB];
        gather_rows_batched(&t, rb, HD, &ids, &mut got).unwrap();
        assert_eq!(bits(&got), bits(&want_batched));
        for async_mode in [true, false] {
            let pf = mmap_pf(&t, rb, async_mode);
            pf.issue(ids.clone());
            assert_eq!(bits(&pf.collect_prefill(&ids).unwrap()), bits(&want_loop), "async={async_mode}");
            let one = [ids[0]];
            assert_eq!(bits(&pf.collect(&one).unwrap()), bits(&ref_rows(&t, rb, &one)));
            assert_eq!(field(&pf.take_stats_line().unwrap(), "source="), "mmap");
        }
        // Positive control: a mutated id changes the output.
        let mut ids2 = ids.clone();
        ids2[5][2] = (ids2[5][2] + 1) % SYN_ROWS as i32;
        assert_ne!(bits(&frozen_batched(&ids2)), bits(&want_batched));
    }

    #[laiath_test_macros::laiath_test(
        wl="ALL", suite="Pre-Checkin,CI", tier="T1", status="active", needs_gpu="no",
        model="model-agnostic", feature="qwen4moe-ple", exe="none", api="none",
        judgment="deterministic-assert",
    )]
    #[test]
    fn prefetcher_ssd_stale_collect() {
        let (t, rb) = synth_table();
        let (a, b) = (syn_ids(1), syn_ids(2));
        let (pf, path) = ssd_pf(&t, rb, "stale", true);
        let (gate_tx, gate_rx) = std::sync::mpsc::channel::<()>();
        assert!(pf.inner.lock().unwrap().tx.as_ref().unwrap().send(Job::Hold(gate_rx)).is_ok(), "send failed: receiver dropped");
        pf.issue(vec![a]); // queued behind the held worker
        let got = pf.collect(&[b]).unwrap(); // ids not issued: sync SSD gather on the caller thread
        assert_eq!(bits(&got), bits(&ref_rows(&t, rb, &[b])));
        let s = pf.stats();
        assert_eq!((s.issued, s.collected, s.stale), (1, 0, 1));
        assert!(gate_tx.send(()).is_ok(), "send failed: receiver dropped");
        // Positive control: the rows of the issued ids are not the needed rows.
        assert_ne!(bits(&got), bits(&ref_rows(&t, rb, &[a])));
        drop(pf);
        let _ = std::fs::remove_file(path);
    }

    /// Independent FNV-1a 64 over the `to_le_bytes` of `v`.
    fn fnv_ref(v: &[f32]) -> u64 {
        let mut h = 0xcbf2_9ce4_8422_2325u64;
        for f in v {
            for b in f.to_le_bytes() {
                h = (h ^ b as u64).wrapping_mul(0x1000_0000_01b3);
            }
        }
        h
    }

    #[laiath_test_macros::laiath_test(
        wl="ALL", suite="Pre-Checkin,CI", tier="T1", status="active", needs_gpu="no",
        model="model-agnostic", feature="qwen4moe-ple", exe="none", api="none",
        judgment="deterministic-assert",
    )]
    #[test]
    fn prefetcher_rowhash_equal() {
        let (t, rb) = synth_table();
        // Steps with repeated ids (within a token and across tokens/steps).
        let steps: Vec<Vec<[i32; PLE_N_HEADS]>> = vec![
            vec![syn_ids(1)],
            vec![syn_ids(1)],
            vec![[7; PLE_N_HEADS], syn_ids(2), syn_ids(2)],
            vec![syn_ids(3)],
            vec![syn_ids(1), syn_ids(3)],
        ];
        let expect_of = |steps: &[Vec<[i32; PLE_N_HEADS]>]| -> u64 {
            let all: Vec<f32> = steps.iter().flat_map(|s| ref_rows(&t, rb, s)).collect();
            fnv_ref(&all)
        };
        let want = expect_of(&steps);
        let run = |pf: &PlePrefetcher| -> String {
            for s in &steps {
                pf.issue(s.clone());
                pf.collect(s).unwrap();
            }
            pf.take_stats_line().expect("stats line")
        };
        let hash_of = |line: &str| field(line, "rows_fnv=").to_string();
        let want_hex = format!("{want:016x}");

        let mut mm = mmap_pf(&t, rb, true);
        mm.rowhash = true;
        assert_eq!(hash_of(&run(&mm)), want_hex, "(a) mmap async");

        let (mut ssd_a, p1) = ssd_pf(&t, rb, "rh_a", true);
        ssd_a.rowhash = true;
        assert_eq!(hash_of(&run(&ssd_a)), want_hex, "(b) ssd async");

        let (mut ssd_s, p2) = ssd_pf(&t, rb, "rh_s", false);
        ssd_s.rowhash = true;
        assert_eq!(hash_of(&run(&ssd_s)), want_hex, "(c) ssd sync");

        // (d) stale: junk issue behind a held worker, collect of non-issued ids (sync fallback), release,
        // drop the pending job, continue; the junk result is never hashed.
        let (mut ssd_d, p3) = ssd_pf(&t, rb, "rh_d", true);
        ssd_d.rowhash = true;
        let (gate_tx, gate_rx) = std::sync::mpsc::channel::<()>();
        assert!(ssd_d.inner.lock().unwrap().tx.as_ref().unwrap().send(Job::Hold(gate_rx)).is_ok(), "send failed: receiver dropped");
        ssd_d.issue(vec![syn_ids(9)]);
        ssd_d.collect(&steps[0]).unwrap();
        assert!(gate_tx.send(()).is_ok(), "send failed: receiver dropped");
        ssd_d.drop_outstanding();
        for s in &steps[1..] {
            ssd_d.issue(s.clone());
            ssd_d.collect(s).unwrap();
        }
        let line = ssd_d.take_stats_line().expect("stats line");
        assert_eq!(hash_of(&line), want_hex, "(d) ssd async stale: {line}");

        // The hash resets when the line is taken: one more step hashes from the basis.
        mm.issue(steps[0].clone());
        mm.collect(&steps[0]).unwrap();
        assert_eq!(hash_of(&mm.take_stats_line().unwrap()), format!("{:016x}", expect_of(&steps[..1])));

        // Positive control: a different sequence hashes differently.
        assert_ne!(expect_of(&steps[1..]), want);

        // Off: no `rows_fnv=` key.
        let mut off = mmap_pf(&t, rb, false);
        off.rowhash = false;
        off.collect(&steps[0]).unwrap();
        assert!(!off.take_stats_line().unwrap().contains("rows_fnv="));

        drop(ssd_a);
        drop(ssd_s);
        drop(ssd_d);
        for p in [p1, p2, p3] {
            let _ = std::fs::remove_file(p);
        }
    }
}
