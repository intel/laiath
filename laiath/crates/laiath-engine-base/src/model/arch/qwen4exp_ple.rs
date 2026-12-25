// Copyright (C) 2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0

//! qwen4exp per-layer-embedding (PLE) host side (WP5, plan C-PLE, F7).
//!
//! The PLE rows are never uploaded to the device (DA-6): per token the host hashes the
//! 3-gram over the token history into 16 row ids, gathers the 16 x 160 IQ4_NL rows from
//! the `per_layer_token_embd.weight` mmap slice, dequantises them with the C-DEQ CPU
//! reference and uploads 2560 f32 per token. Formula: reference `qwen4exp.cpp:1300-1360`.

use crate::model::gguf::{GgufFile, TensorInfo};
use crate::model::weight_util::{tensor_byte_size, tensor_byte_size_for_dtype};

/// ggml type id of IQ4_NL (C-DTYPE).
pub const PLE_ROW_DTYPE: u32 = 20;
/// Elements per gathered row (`ple_head_dim`).
pub const PLE_HEAD_DIM: usize = 160;
/// Row ids per token: `(ngram_size - 1) * heads_per_ngram`.
pub const PLE_N_HEADS: usize = 16;
/// Floats per token handed to the device.
pub const PLE_EMB_LEN: usize = PLE_HEAD_DIM * PLE_N_HEADS;
/// Conv1d kernel of the PLE conv (`ple_conv1d[4, 10240]`); state keeps `kernel - 1` columns.
pub const PLE_CONV_KERNEL: usize = 4;
/// Channels of the PLE conv (`10240 = 4 x 2560`).
pub const PLE_CONV_CHANNELS: usize = 10240;

/// PLE hyper-parameters read from the GGUF metadata (`ple.*`, gguf-analysis.md L58-61).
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
}

fn ple_u32(gguf: &GgufFile, key: &str) -> Result<usize, String> {
    gguf.get_u32(key).map(|v| v as usize).map_err(|e| format!("qwen4exp ple metadata: {e}"))
}

fn ple_array<const N: usize>(gguf: &GgufFile, key: &str) -> Result<[u64; N], String> {
    let v = gguf.get_u64_array(key).map_err(|e| format!("qwen4exp ple metadata: {e}"))?;
    <[u64; N]>::try_from(v.as_slice())
        .map_err(|_| format!("qwen4exp ple metadata: key {key} has {} entries, expected {N}", v.len()))
}

impl PleParams {
    /// Read `qwen4exp.ple.*` (C-PLE). A missing key or a wrong array length is an error that
    /// names the key; `image_token_id` is optional (default 0).
    pub fn from_meta(gguf: &GgufFile) -> Result<PleParams, String> {
        let ngram_size = ple_u32(gguf, "qwen4exp.ple.ngram_size")?;
        let heads_per_ngram = ple_u32(gguf, "qwen4exp.ple.heads_per_ngram")?;
        if !(2..=3).contains(&ngram_size) || (ngram_size - 1) * heads_per_ngram != PLE_N_HEADS {
            return Err(format!(
                "qwen4exp ple metadata: ngram_size {ngram_size} x heads_per_ngram {heads_per_ngram} does not give {PLE_N_HEADS} heads"
            ));
        }
        let conv_kernel = ple_u32(gguf, "qwen4exp.ple.conv_kernel")?;
        let eos_token_id = ple_u32(gguf, "qwen4exp.ple.eos_token_id")? as u64;
        let image_token_id = gguf.get_u32("qwen4exp.ple.image_token_id").unwrap_or(0) as u64;
        Ok(PleParams {
            ngram_size,
            heads_per_ngram,
            conv_kernel,
            eos_token_id,
            image_token_id,
            layer_multipliers: ple_array::<3>(gguf, "qwen4exp.ple.layer_multipliers")?,
            head_offsets: ple_array::<PLE_N_HEADS>(gguf, "qwen4exp.ple.head_offsets")?,
            head_vocab_sizes: ple_array::<PLE_N_HEADS>(gguf, "qwen4exp.ple.head_vocab_sizes")?,
        })
    }

    /// Columns of the PLE conv history state: `(conv_kernel - 1) * ngram_size`.
    pub fn conv_hist_cols(&self) -> usize {
        (self.conv_kernel - 1) * self.ngram_size
    }
}

/// Host-only handle of `per_layer_token_embd.weight` (DA-6): no device allocation, never read whole.
/// Rows are gathered at lookup time from `WeightCache::slice_tensor(&info, table_bytes())`.
#[derive(Debug, Clone)]
pub struct Qwen4ExpPle {
    pub info: TensorInfo,
    pub row_bytes: usize,
    /// Bytes of the table uploaded to the device during the weight load (counted at the upload sites,
    /// filled after the load; 0 until then). `[mem] ple placement=host bytes_device=0` proves none.
    pub bytes_device: usize,
}

impl Qwen4ExpPle {
    pub const TENSOR: &'static str = "per_layer_token_embd.weight";

    pub fn from_gguf(gguf: &GgufFile) -> Result<Self, String> {
        let info = gguf
            .tensor_info(Self::TENSOR)
            .ok_or_else(|| format!("qwen4exp ple: tensor {} missing", Self::TENSOR))?
            .clone();
        if info.dtype != PLE_ROW_DTYPE {
            return Err(format!("qwen4exp ple: {} dtype {} != {PLE_ROW_DTYPE}", Self::TENSOR, info.dtype));
        }
        let row_bytes = tensor_byte_size_for_dtype(PLE_ROW_DTYPE, PLE_HEAD_DIM);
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
/// (`row_bytes` per row) into `out[PLE_EMB_LEN]`, head-major (`row k` -> `out[k*160..]`).
pub fn gather_rows(table: &[u8], row_bytes: usize, ids: &[i32; PLE_N_HEADS], out: &mut [f32]) -> Result<(), String> {
    if out.len() != PLE_EMB_LEN {
        return Err(format!("ple out len {} != {PLE_EMB_LEN}", out.len()));
    }
    for (k, &id) in ids.iter().enumerate() {
        let lo = id as usize * row_bytes;
        let src = table
            .get(lo..lo + row_bytes)
            .ok_or_else(|| format!("ple row {id} outside the table ({} bytes)", table.len()))?;
        laiath_model::dequant_ref::dequant_row(PLE_ROW_DTYPE, src, &mut out[k * PLE_HEAD_DIM..(k + 1) * PLE_HEAD_DIM])?;
    }
    Ok(())
}

/// Batched `gather_rows` over `ids.len()` tokens (`out` = `ids.len() * PLE_EMB_LEN` floats, token order).
/// Defined equal to calling `gather_rows` per token (D23): each unique row id is read and dequantised once,
/// in ascending id order, then scattered to every (token, head) slot that names it.
pub fn gather_rows_batched(table: &[u8], row_bytes: usize, ids: &[[i32; PLE_N_HEADS]], out: &mut [f32]) -> Result<(), String> {
    if out.len() != ids.len() * PLE_EMB_LEN {
        return Err(format!("ple out len {} != {}", out.len(), ids.len() * PLE_EMB_LEN));
    }
    let mut slots: Vec<(i32, usize)> = Vec::with_capacity(ids.len() * PLE_N_HEADS);
    for (t, tok_ids) in ids.iter().enumerate() {
        for (k, &id) in tok_ids.iter().enumerate() {
            slots.push((id, t * PLE_N_HEADS + k));
        }
    }
    slots.sort_unstable();
    let mut row = [0f32; PLE_HEAD_DIM];
    let mut cur: Option<i32> = None;
    for &(id, slot) in &slots {
        if cur != Some(id) {
            let lo = id as usize * row_bytes;
            let src = table
                .get(lo..lo + row_bytes)
                .ok_or_else(|| format!("ple row {id} outside the table ({} bytes)", table.len()))?;
            laiath_model::dequant_ref::dequant_row(PLE_ROW_DTYPE, src, &mut row)?;
            cur = Some(id);
        }
        out[slot * PLE_HEAD_DIM..(slot + 1) * PLE_HEAD_DIM].copy_from_slice(&row);
    }
    Ok(())
}

/// Gather `ids.len()` token rows back to back (`ids.len() * PLE_EMB_LEN` floats), via `gather_rows_batched`.
fn gather_all(table: &[u8], row_bytes: usize, ids: &[[i32; PLE_N_HEADS]]) -> Result<Vec<f32>, String> {
    let mut out = vec![0f32; ids.len() * PLE_EMB_LEN];
    gather_rows_batched(table, row_bytes, ids, &mut out)?;
    Ok(out)
}

/// `LAIATH_QWEN4EXP_PLE_PREFETCH`: `0` = synchronous gather (today's path), anything else or unset = async.
/// Returns `(async, source)` with source `default` or `env`.
pub fn ple_prefetch_mode() -> (bool, &'static str) {
    match std::env::var("LAIATH_QWEN4EXP_PLE_PREFETCH") {
        Ok(v) => (v.trim() != "0", "env"),
        Err(_) => (true, "default"),
    }
}

/// Raw view of the PLE table bytes (host mmap). The owner of the mapping outlives the prefetcher
/// (`ModelWeights` declares `qwen4exp` before `weight_cache`, so it drops first).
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

enum Job {
    Gather { seq: u64, ids: Vec<[i32; PLE_N_HEADS]> },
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
    table: TablePtr,
    row_bytes: usize,
    sync_only: bool,
    inner: std::sync::Mutex<Inner>,
    stats: std::sync::Mutex<StatsCell>,
    prefill: std::sync::Mutex<PrefillCell>,
    alive: std::sync::Arc<()>,
    /// Latest issued seq: the worker skips a queued `Gather` whose seq is below it.
    latest: std::sync::Arc<std::sync::atomic::AtomicU64>,
    #[cfg(test)]
    ran: std::sync::Arc<std::sync::atomic::AtomicU64>,
}

impl PlePrefetcher {
    /// # Safety
    /// `table[..len]` must stay mapped and unchanged until the prefetcher is dropped.
    /// `async_mode == false` spawns no worker: `issue` is a no-op and `collect` gathers synchronously.
    pub unsafe fn new(table: *const u8, len: usize, row_bytes: usize, async_mode: bool) -> Self {
        let tp = TablePtr(table, len);
        let alive = std::sync::Arc::new(());
        let latest = std::sync::Arc::new(std::sync::atomic::AtomicU64::new(0));
        #[cfg(test)]
        let ran = std::sync::Arc::new(std::sync::atomic::AtomicU64::new(0));
        let (mut tx, mut rx, mut handle) = (None, None, None);
        if async_mode {
            let (job_tx, job_rx) = std::sync::mpsc::channel::<Job>();
            let (done_tx, done_rx) = std::sync::mpsc::channel::<Done>();
            let token = alive.clone();
            let wlatest = latest.clone();
            #[cfg(test)]
            let wran = ran.clone();
            let h = std::thread::Builder::new()
                .name("ple-prefetch".into())
                .spawn(move || {
                    let _token = token;
                    for job in job_rx {
                        match job {
                            Job::Gather { seq, ids } => {
                                if seq < wlatest.load(std::sync::atomic::Ordering::SeqCst) {
                                    continue; // superseded: nobody collects it
                                }
                                #[cfg(test)]
                                wran.fetch_add(1, std::sync::atomic::Ordering::SeqCst);
                                let t0 = std::time::Instant::now();
                                let rows = gather_all(tp.slice(), row_bytes, &ids);
                                let gather_us = (t0.elapsed().as_micros() as u64).max(1);
                                if done_tx.send(Done { seq, rows, gather_us }).is_err() {
                                    break;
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
            table: tp,
            row_bytes,
            sync_only: !async_mode,
            inner: std::sync::Mutex::new(Inner { tx, rx, handle, next_seq: 0, outstanding: None, dead: false }),
            stats: std::sync::Mutex::new(StatsCell::default()),
            prefill: std::sync::Mutex::new(PrefillCell::default()),
            alive,
            latest,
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

    /// `issue` from the previous step's drained point (`drain_issued += 1`).
    pub fn issue_drain(&self, ids: Vec<[i32; PLE_N_HEADS]>) {
        self.issue_kind(ids, 2);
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

    /// kind: 0 plain, 1 entry fallback, 2 drain.
    fn issue_kind(&self, ids: Vec<[i32; PLE_N_HEADS]>, kind: u8) {
        if self.sync_only {
            return;
        }
        // WP18a: fault the rows in concurrently (the worker's gather then finds them resident). Advisory only.
        // Only the decode issue kinds (1 entry fallback, 2 drain) advise; kind 0 (prefill chunk entry, tests) does not.
        let (mut advised, mut failed) = (0u64, 0u64);
        if kind != 0 {
            for tok_ids in &ids {
                for &id in tok_ids {
                    let lo = (id as usize).saturating_mul(self.row_bytes);
                    match lo.checked_add(self.row_bytes) {
                        Some(hi) if id >= 0 && hi <= self.table.1 => {
                            // SAFETY: `lo..hi` lies inside the live table mapping (`TablePtr` contract).
                            match crate::model::weights::platform::advise_willneed_range(unsafe { self.table.0.add(lo) }, self.row_bytes) {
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
            Some(tx) => tx.send(Job::Gather { seq, ids: ids.clone() }).is_ok(),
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

    /// Rows of `needed` (`needed.len() * PLE_EMB_LEN` floats). Blocks on the worker when the outstanding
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
                let mut rows = vec![0f32; needed.len() * PLE_EMB_LEN];
                for (t, ids) in needed.iter().enumerate() {
                    gather_rows(self.table.slice(), self.row_bytes, ids, &mut rows[t * PLE_EMB_LEN..(t + 1) * PLE_EMB_LEN])?;
                }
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
        self.stats.lock().map(|s| s.s.clone()).unwrap_or_default()
    }

    /// The request-end stats line (counters reset); `None` when no row was collected since the last call.
    pub fn take_stats_line(&self) -> Option<String> {
        let mut c = self.stats.lock().ok()?;
        let s = std::mem::take(&mut *c).s;
        if s.rows_total == 0 && s.issued == 0 {
            return None;
        }
        let total = pin_fallback_count();
        let pin_fb = total.saturating_sub(PIN_FALLBACK_REPORTED.swap(total, std::sync::atomic::Ordering::Relaxed));
        Some(format!(
            "[ple_prefetch] stats issued={} collected={} wait_us_total={} wait_us_max={} rows_total={} rows_unique={} sync_gather_us_total={} stale={} dropped={} entry_issued={} drain_issued={} worker_gather_us_total={} pin_fallback={} advise_rows={}",
            s.issued, s.collected, s.wait_us_total, s.wait_us_max, s.rows_total, s.rows_unique, s.sync_gather_us_total, s.stale,
            s.dropped, s.entry_issued, s.drain_issued, s.worker_gather_us_total, pin_fb, s.advise_rows
        ))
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
        }
    }

    fn meta_gguf(skip: Option<&str>, short_offsets: bool) -> GgufFile {
        use crate::model::gguf::GgufValue;
        let p = params();
        let mut md = std::collections::HashMap::new();
        let arr = |v: &[u64]| GgufValue::Array(v.iter().map(|x| GgufValue::U64(*x)).collect());
        md.insert("qwen4exp.ple.ngram_size".to_string(), GgufValue::U32(3));
        md.insert("qwen4exp.ple.heads_per_ngram".to_string(), GgufValue::U32(8));
        md.insert("qwen4exp.ple.conv_kernel".to_string(), GgufValue::U32(4));
        md.insert("qwen4exp.ple.eos_token_id".to_string(), GgufValue::U32(248044));
        md.insert("qwen4exp.ple.image_token_id".to_string(), GgufValue::U32(248056));
        md.insert("qwen4exp.ple.layer_multipliers".to_string(), arr(&p.layer_multipliers));
        let offs = if short_offsets { &p.head_offsets[..15] } else { &p.head_offsets[..] };
        md.insert("qwen4exp.ple.head_offsets".to_string(), arr(offs));
        md.insert("qwen4exp.ple.head_vocab_sizes".to_string(), arr(&p.head_vocab_sizes));
        if let Some(k) = skip {
            md.remove(k);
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
        model="model-agnostic", feature="qwen4exp-ple", exe="none", api="none",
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
        assert_eq!(got.conv_hist_cols(), 9);
        // Positive controls: a short array and a missing key each fail and name the key.
        let e = PleParams::from_meta(&meta_gguf(None, true)).unwrap_err();
        assert!(e.contains("qwen4exp.ple.head_offsets"), "{e}");
        let e = PleParams::from_meta(&meta_gguf(Some("qwen4exp.ple.eos_token_id"), false)).unwrap_err();
        assert!(e.contains("qwen4exp.ple.eos_token_id"), "{e}");
        // image_token_id is optional.
        let g = PleParams::from_meta(&meta_gguf(Some("qwen4exp.ple.image_token_id"), false)).unwrap();
        assert_eq!(g.image_token_id, 0);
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
        model="model-agnostic", feature="qwen4exp-ple", exe="none", api="none",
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
        let row_bytes = tensor_byte_size_for_dtype(PLE_ROW_DTYPE, PLE_HEAD_DIM);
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
        unsafe { PlePrefetcher::new(t.as_ptr(), t.len(), rb, true) }
    }

    fn bits(v: &[f32]) -> Vec<u32> {
        v.iter().map(|f| f.to_bits()).collect()
    }

    #[laiath_test_macros::laiath_test(
        wl="ALL", suite="Pre-Checkin,CI", tier="T1", status="active", needs_gpu="no",
        model="model-agnostic", feature="qwen4exp-ple", exe="none", api="none",
        judgment="deterministic-assert",
    )]
    #[test]
    fn prefetch_matches_sync() {
        let (t, rb) = synth_table();
        let pf = prefetcher(&t, rb);
        for seed in 0..8 {
            let ids = syn_ids(seed);
            let mut want = vec![0f32; PLE_EMB_LEN];
            gather_rows(&t, rb, &ids, &mut want).unwrap();
            pf.issue(vec![ids]);
            let got = pf.collect(&[ids]).unwrap();
            assert_eq!(bits(&got), bits(&want), "seed {seed}");
        }
        let s = pf.stats();
        assert_eq!((s.issued, s.collected, s.stale), (8, 8, 0));
        // Positive control: rows of different ids differ, so the equality above is not vacuous.
        let mut other = vec![0f32; PLE_EMB_LEN];
        gather_rows(&t, rb, &syn_ids(100), &mut other).unwrap();
        pf.issue(vec![syn_ids(0)]);
        let got = pf.collect(&[syn_ids(0)]).unwrap();
        assert_ne!(bits(&got), bits(&other));
    }

    #[laiath_test_macros::laiath_test(
        wl="ALL", suite="Nightly", tier="T1", status="ignored", needs_gpu="no",
        model="model-agnostic", feature="qwen4exp-ple", exe="none", api="none",
        judgment="deterministic-assert",
    )]
    #[test]
    #[ignore]
    fn prefetch_matches_sync_real_table() {
        let path = std::env::var("LAIATH_PLE_GGUF").expect("LAIATH_PLE_GGUF must name the first GGUF shard");
        let gguf = GgufFile::open(&path).expect("open gguf");
        let params = PleParams::from_meta(&gguf).expect("ple params");
        let ple = Qwen4ExpPle::from_gguf(&gguf).expect("ple tensor");
        let wc = crate::model::weights::WeightCache::load(&gguf).expect("weight cache");
        let table = wc.slice_tensor(&ple.info, ple.table_bytes());
        let pf = unsafe { PlePrefetcher::new(table.as_ptr(), table.len(), ple.row_bytes, true) };
        let hist: Vec<u32> = vec![11, 4021, 99_000, 123_456, 7, 248_044, 31_337, 5];
        for i in 1..=hist.len() {
            let ids = ple_row_ids(&hist[..i], &params);
            let mut want = vec![0f32; PLE_EMB_LEN];
            gather_rows(table, ple.row_bytes, &ids, &mut want).unwrap();
            pf.issue(vec![ids]);
            let got = pf.collect(&[ids]).unwrap();
            assert_eq!(bits(&got), bits(&want), "history prefix {i}");
        }
        assert_eq!(pf.stats().stale, 0);
        drop(pf);
    }

    #[laiath_test_macros::laiath_test(
        wl="ALL", suite="Pre-Checkin,CI", tier="T1", status="active", needs_gpu="no",
        model="model-agnostic", feature="qwen4exp-ple", exe="none", api="none",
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
        model="model-agnostic", feature="qwen4exp-ple", exe="none", api="none",
        judgment="deterministic-assert",
    )]
    #[test]
    fn ple_prefetcher_state_table() {
        let (t, rb) = synth_table();
        let rows = |ids: [i32; PLE_N_HEADS]| {
            let mut o = vec![0f32; PLE_EMB_LEN];
            gather_rows(&t, rb, &ids, &mut o).unwrap();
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
        model="model-agnostic", feature="qwen4exp-ple", exe="none", api="none",
        judgment="deterministic-assert",
    )]
    #[test]
    fn prefetch_stale_ids_fall_back_sync() {
        let (t, rb) = synth_table();
        let pf = prefetcher(&t, rb);
        let (issued, needed) = (syn_ids(4), syn_ids(5));
        let mut want = vec![0f32; PLE_EMB_LEN];
        gather_rows(&t, rb, &needed, &mut want).unwrap();
        pf.issue(vec![issued]);
        let got = pf.collect(&[needed]).unwrap();
        assert_eq!(bits(&got), bits(&want));
        let s = pf.stats();
        assert_eq!((s.issued, s.collected, s.stale), (1, 0, 1));
        // Positive control: rows of the issued ids are not the needed rows.
        let mut other = vec![0f32; PLE_EMB_LEN];
        gather_rows(&t, rb, &issued, &mut other).unwrap();
        assert_ne!(bits(&got), bits(&other));
    }

    /// DA-41 (d): over an mmap-backed table, rows gathered after the issue-time `advise_willneed_range`
    /// equal `gather_rows` on the plain table; `advise_rows` = 16 per step; a misaligned start is `Ok`.
    /// Control: a row id outside the table is counted as a failed advise, not advised as a hit.
    #[laiath_test_macros::laiath_test(
        wl="ALL", suite="Pre-Checkin,CI", tier="T1", status="active", needs_gpu="no",
        model="model-agnostic", feature="qwen4exp-ple", exe="none", api="none",
        judgment="deterministic-assert",
    )]
    #[test]
    fn ple_willneed_rows_equal() {
        let (t, rb) = synth_table();
        let mut map = memmap2::MmapMut::map_anon(t.len()).expect("anon map");
        map.copy_from_slice(&t);
        let map = map.make_read_only().expect("read-only");
        let pf = unsafe { PlePrefetcher::new(map.as_ptr(), map.len(), rb, true) };
        for seed in 0..4 {
            let ids = syn_ids(seed);
            let mut want = vec![0f32; PLE_EMB_LEN];
            gather_rows(&t, rb, &ids, &mut want).unwrap();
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
        model="model-agnostic", feature="qwen4exp-ple", exe="none", api="none",
        judgment="deterministic-assert",
    )]
    #[test]
    fn ple_prefetcher_drain_issue_table() {
        let (t, rb) = synth_table();
        let rows = |ids: [i32; PLE_N_HEADS]| {
            let mut o = vec![0f32; PLE_EMB_LEN];
            gather_rows(&t, rb, &ids, &mut o).unwrap();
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
        assert!(kv[4].starts_with("worker_gather_us_total=") && kv.len() == 7, "{line}");
        assert!(kv[5].starts_with("pin_fallback="), "{line}");
        assert_eq!(kv[6], "advise_rows=32", "{line}");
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
        model="model-agnostic", feature="qwen4exp-ple", exe="none", api="none",
        judgment="deterministic-assert",
    )]
    #[test]
    fn gather_rows_batched_matches_loop() {
        let (t, rb) = synth_table();
        // 12 tokens x 16 ids drawn from a 64-row table: repeats within and across tokens are certain.
        let mut ids: Vec<[i32; PLE_N_HEADS]> = (0..12).map(|s| syn_ids(s % 5)).collect();
        ids[3] = [7; PLE_N_HEADS];
        let mut want = vec![0f32; ids.len() * PLE_EMB_LEN];
        for (i, r) in ids.iter().enumerate() {
            gather_rows(&t, rb, r, &mut want[i * PLE_EMB_LEN..(i + 1) * PLE_EMB_LEN]).unwrap();
        }
        let mut got = vec![0f32; ids.len() * PLE_EMB_LEN];
        gather_rows_batched(&t, rb, &ids, &mut got).unwrap();
        assert_eq!(bits(&got), bits(&want));
        let flat: std::collections::HashSet<i32> = ids.iter().flatten().copied().collect();
        assert!(flat.len() < ids.len() * PLE_N_HEADS, "ids must repeat for the dedup path to run");
        // Positive control: a mutated id changes the output, so the equality is not vacuous.
        let mut ids2 = ids.clone();
        ids2[5][2] = (ids2[5][2] + 1) % SYN_ROWS as i32;
        let mut other = vec![0f32; ids.len() * PLE_EMB_LEN];
        gather_rows_batched(&t, rb, &ids2, &mut other).unwrap();
        assert_ne!(bits(&other), bits(&want));
        // Error paths match the loop: out of range id, wrong out length.
        assert!(gather_rows_batched(&t, rb, &[[SYN_ROWS as i32; PLE_N_HEADS]], &mut got[..PLE_EMB_LEN]).is_err());
        assert!(gather_rows_batched(&t, rb, &ids, &mut got[..PLE_EMB_LEN]).is_err());
        // The prefetcher's multi-token issue returns the same rows.
        let pf = prefetcher(&t, rb);
        pf.issue(ids.clone());
        assert_eq!(bits(&pf.collect_prefill(&ids).unwrap()), bits(&want));
        let line = pf.take_prefill_line().expect("prefill line");
        assert!(line.contains("chunks=1") && line.contains("unique_lt_total=1"), "{line}");
    }
}
