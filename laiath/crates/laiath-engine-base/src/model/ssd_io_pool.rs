// Copyright (C) 2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0

//! Persistent SSD read-thread pool + the claim / read / publish layer fetch
//! (task 10-14-ssd-pool-unlocked-read, contracts C2 and C5).
//!
//! `fetch_layer_unlocked` claims every needed slot of a layer under the pool
//! lock (`HostSoaPool::claim_layer`), runs the SSD reads on `SsdIoPool` threads
//! with NO pool lock held, then publishes the results under the lock. Each IO
//! thread keeps its own `NO_BUFFERING` file handles (reads seek, so a handle
//! cannot be shared).

use std::collections::HashMap;
use std::path::PathBuf;
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::mpsc::{channel, Receiver, Sender};
use std::sync::{Arc, Mutex, OnceLock};
use std::time::{Duration, Instant};

use super::expert_host_pool::{CombinedExpertData, HostSoaPool, ReadJob, ReadKind};
use super::expert_ssd_store::{self, CombinedHeader};

// ---- C5 stats (process-wide) ------------------------------------------------

/// `fetch_layer_unlocked` calls.
pub static UNLOCKED_LAYERS: AtomicU64 = AtomicU64::new(0);
/// Legacy locked-loop layers (bumped by `moe_forward_streaming_qwen`, WP1c).
pub static LOCKED_LAYERS: AtomicU64 = AtomicU64::new(0);
/// Non-prefetch jobs read by IO threads.
pub static IO_READS: AtomicU64 = AtomicU64::new(0);
/// `ReadKind::PrefetchFirst` jobs read by IO threads (WP2).
pub static PREFETCH_IO_READS: AtomicU64 = AtomicU64::new(0);
/// `read_batch` calls whose jobs contain a `PrefetchFirst` job (WP2 round count).
pub static PREFETCH_READ_BATCHES: AtomicU64 = AtomicU64::new(0);
/// Inline (caller-thread) read wall of prefetch batches with >= 2 jobs, ns / calls.
pub static PREFETCH_INLINE_NANOS: AtomicU64 = AtomicU64::new(0);
pub static PREFETCH_INLINE_CALLS: AtomicU64 = AtomicU64::new(0);
/// Prefetch reads done by the legacy locked `get_or_fetch_partial` (WP2 bumps).
pub static LOCKED_PREFETCH_READS: AtomicU64 = AtomicU64::new(0);
/// Files opened by `read_one` (test hook for the handle-reuse test).
pub(crate) static FILE_OPENS: AtomicU64 = AtomicU64::new(0);
/// Expert-store read counters (memprof sampler): preads issued, bytes read, nanoseconds spent in them.
static STORE_READS: AtomicU64 = AtomicU64::new(0);
static STORE_BYTES: AtomicU64 = AtomicU64::new(0);
static STORE_READ_NS: AtomicU64 = AtomicU64::new(0);

/// `(store_reads, store_bytes, store_read_ns)` since process start.
pub fn store_io_counters() -> (u64, u64, u64) {
    (
        STORE_READS.load(Ordering::Relaxed),
        STORE_BYTES.load(Ordering::Relaxed),
        STORE_READ_NS.load(Ordering::Relaxed),
    )
}

/// Foreign-Pending stall warnings printed by `fetch_layer_unlocked` (test hook).
pub(crate) static FOREIGN_WAIT_WARNS: AtomicU64 = AtomicU64::new(0);
static FETCH_HOLD_CALLS: AtomicU64 = AtomicU64::new(0);
static FETCH_HOLD_NANOS: AtomicU64 = AtomicU64::new(0);
static FETCH_HOLD_MAX_NANOS: AtomicU64 = AtomicU64::new(0);

fn record_fetch_hold(d: Duration) {
    let n = d.as_nanos() as u64;
    FETCH_HOLD_CALLS.fetch_add(1, Ordering::Relaxed);
    FETCH_HOLD_NANOS.fetch_add(n, Ordering::Relaxed);
    FETCH_HOLD_MAX_NANOS.fetch_max(n, Ordering::Relaxed);
}

/// Bump the legacy locked-layer counter.
pub fn record_locked_layer() {
    LOCKED_LAYERS.fetch_add(1, Ordering::Relaxed);
}

/// Bump the legacy locked prefetch-read counter.
pub fn record_locked_prefetch_read() {
    LOCKED_PREFETCH_READS.fetch_add(1, Ordering::Relaxed);
}

/// The `[ssd_io] unlocked_layers=...` line (plan.md section 13 C5), or `None`
/// when no counter has moved yet.
pub fn stats_line() -> Option<String> {
    let u = UNLOCKED_LAYERS.load(Ordering::Relaxed);
    let l = LOCKED_LAYERS.load(Ordering::Relaxed);
    let r = IO_READS.load(Ordering::Relaxed);
    let pr = PREFETCH_IO_READS.load(Ordering::Relaxed);
    let lp = LOCKED_PREFETCH_READS.load(Ordering::Relaxed);
    let c = FETCH_HOLD_CALLS.load(Ordering::Relaxed);
    if u == 0 && l == 0 && r == 0 && pr == 0 && lp == 0 && c == 0 {
        return None;
    }
    let total = FETCH_HOLD_NANOS.load(Ordering::Relaxed);
    let max = FETCH_HOLD_MAX_NANOS.load(Ordering::Relaxed);
    let avg_us = if c > 0 { (total as f64 / c as f64) / 1000.0 } else { 0.0 };
    Some(format!(
        "[ssd_io] unlocked_layers={} locked_layers={} io_reads={} prefetch_io_reads={} locked_prefetch_reads={} fetch_hold calls={} avg_us={:.3} max_us={:.1}",
        u, l, r, pr, lp, c, avg_us, max as f64 / 1000.0
    ))
}

// ---- IO thread pool -----------------------------------------------------------

/// Where the jobs of one `read_batch` read from: the store directory plus the
/// header of every layer the jobs touch.
pub struct LayerFiles {
    pub dir: PathBuf,
    pub hdrs: HashMap<usize, CombinedHeader>,
}

struct Task {
    idx: usize,
    job: ReadJob,
    dir: PathBuf,
    hdr: CombinedHeader,
    tx: Sender<(usize, Result<(), anyhow::Error>)>,
}

type SpawnFn<'a> =
    dyn Fn(std::thread::Builder, Box<dyn FnOnce() + Send + 'static>) -> std::io::Result<std::thread::JoinHandle<()>> + 'a;

fn real_spawn(b: std::thread::Builder, f: Box<dyn FnOnce() + Send + 'static>) -> std::io::Result<std::thread::JoinHandle<()>> {
    b.spawn(f)
}

/// `n` reader threads, or `None` for the legacy locked path: `n == 0`, or a
/// thread spawn failure (one stderr line, no panic).
fn pool_for(n: usize, spawn: &SpawnFn<'_>) -> Option<SsdIoPool> {
    if n == 0 {
        return None;
    }
    match SsdIoPool::try_new_with(n, spawn) {
        Ok(p) => Some(p),
        Err(e) => {
            eprintln!("[ssd_io] io thread spawn failed ({e}); using the legacy locked path");
            None
        }
    }
}

pub struct SsdIoPool {
    tx: Mutex<Sender<Task>>,
    threads: usize,
}

impl SsdIoPool {
    /// Spawn `threads` (>= 1) persistent reader threads. Tests only: production
    /// goes through `global()` / `pool_for`, which fall back on a spawn failure.
    pub fn new(threads: usize) -> Self {
        Self::try_new_with(threads, &real_spawn).expect("spawn ssd io thread")
    }

    /// `new` with an injectable spawn. On an Err after k threads spawned, `tx`
    /// drops on return, so the k workers' `recv` fails and they exit.
    fn try_new_with(threads: usize, spawn: &SpawnFn<'_>) -> std::io::Result<Self> {
        assert!(threads >= 1);
        let (tx, rx) = channel::<Task>();
        let rx = Arc::new(Mutex::new(rx));
        for i in 0..threads {
            let rx = rx.clone();
            spawn(std::thread::Builder::new().name(format!("ssd-io-{i}")), Box::new(move || worker(rx)))?;
        }
        Ok(Self { tx: Mutex::new(tx), threads })
    }

    /// The process-wide pool; `None` when `LAIATH_SSD_IO_THREADS=0` (legacy path).
    pub fn global() -> Option<&'static SsdIoPool> {
        static G: OnceLock<Option<SsdIoPool>> = OnceLock::new();
        G.get_or_init(|| pool_for(expert_ssd_store::ssd_io_threads(), &real_spawn)).as_ref()
    }

    pub fn threads(&self) -> usize {
        self.threads
    }

    /// Run the jobs and block until all are done: the calling thread reads the
    /// first job itself, the IO threads read the rest. Results are in `jobs`
    /// order. No pool lock may be held by the caller.
    ///
    /// The inline read skips one hand-off (worker wake ~117 us + reply wake on
    /// this box, task debug-graph exp-10): a 1-job batch then costs one QD1 read.
    pub fn read_batch(&self, jobs: &[ReadJob], files: &LayerFiles) -> Vec<Result<(), anyhow::Error>> {
        let mut results: Vec<Option<Result<(), anyhow::Error>>> = (0..jobs.len()).map(|_| None).collect();
        let (rtx, rrx) = channel();
        let mut sent = 0usize;
        let mut inline: Option<Task> = None;
        let has_prefetch = jobs.iter().any(|j| j.kind == ReadKind::PrefetchFirst);
        if has_prefetch {
            PREFETCH_READ_BATCHES.fetch_add(1, Ordering::Relaxed);
        }
        {
            let tx = self.tx.lock().unwrap();
            for (idx, job) in jobs.iter().enumerate() {
                match files.hdrs.get(&job.layer) {
                    None => results[idx] = Some(Err(anyhow::anyhow!("read_batch: no header for layer {}", job.layer))),
                    Some(hdr) => {
                        if job.kind == ReadKind::PrefetchFirst {
                            PREFETCH_IO_READS.fetch_add(1, Ordering::Relaxed);
                        } else {
                            IO_READS.fetch_add(1, Ordering::Relaxed);
                        }
                        let t = Task { idx, job: job.clone(), dir: files.dir.clone(), hdr: *hdr, tx: rtx.clone() };
                        if inline.is_none() {
                            inline = Some(t);
                        } else if tx.send(t).is_ok() {
                            sent += 1;
                        } else {
                            results[idx] = Some(Err(anyhow::anyhow!("read_batch: io pool is down")));
                        }
                    }
                }
            }
        }
        drop(rtx);
        if let Some(t) = inline {
            let t0 = std::time::Instant::now();
            results[t.idx] = Some(if t.job.kind == ReadKind::PrefetchFirst {
                prefetch_inline_read(&t)
            } else {
                CALLER_FILES.with(|f| read_and_keep(&mut f.borrow_mut(), &t))
            });
            if has_prefetch && jobs.len() >= 2 {
                PREFETCH_INLINE_NANOS.fetch_add(t0.elapsed().as_nanos() as u64, Ordering::Relaxed);
                PREFETCH_INLINE_CALLS.fetch_add(1, Ordering::Relaxed);
            }
        }
        for _ in 0..sent {
            match rrx.recv() {
                Ok((idx, r)) => results[idx] = Some(r),
                Err(_) => break, // a worker died without answering
            }
        }
        results
            .into_iter()
            .map(|r| r.unwrap_or_else(|| Err(anyhow::anyhow!("read_batch: io thread did not answer"))))
            .collect()
    }
}

fn worker(rx: Arc<Mutex<Receiver<Task>>>) {
    let mut files: HashMap<(PathBuf, usize), std::fs::File> = HashMap::new();
    loop {
        let task = match rx.lock().unwrap().recv() {
            Ok(t) => t,
            Err(_) => return,
        };
        let r = read_and_keep(&mut files, &task);
        let _ = task.tx.send((task.idx, r));
    }
}

thread_local! {
    /// `NO_BUFFERING` handles of a `read_batch` caller thread (its inline read).
    static CALLER_FILES: std::cell::RefCell<HashMap<(PathBuf, usize), std::fs::File>> =
        std::cell::RefCell::new(HashMap::new());
}

/// Handles of the prefetch caller inline reads, shared across the per-step
/// prefetch worker threads (a thread-local would reopen the file every step).
/// Process-wide: it outlives tests, so a test store must have a unique name and
/// must never be truncated or rewritten while its handle can be cached here.
static PREFETCH_CALLER_FILES: OnceLock<Mutex<HashMap<(PathBuf, usize), std::fs::File>>> = OnceLock::new();

/// Inline read of a `PrefetchFirst` job: check the (dir, layer) handle out of
/// `PREFETCH_CALLER_FILES` (one owner, so seeks cannot interleave), read with
/// no lock held, check it back in. A caller that finds none opens its own; the
/// first handle checked in wins and an extra one is dropped.
fn prefetch_inline_read(t: &Task) -> Result<(), anyhow::Error> {
    let key = (t.dir.clone(), t.job.layer);
    let shared = PREFETCH_CALLER_FILES.get_or_init(|| Mutex::new(HashMap::new()));
    let mut local: HashMap<(PathBuf, usize), std::fs::File> = HashMap::new();
    if let Some(f) = shared.lock().unwrap().remove(&key) {
        local.insert(key.clone(), f);
    }
    let r = read_and_keep(&mut local, t);
    if let Some(f) = local.remove(&key) {
        shared.lock().unwrap().entry(key).or_insert(f);
    }
    r
}

/// `read_one`, dropping a possibly stale handle on error so a retry reopens the
/// file. A panicking read becomes an Err, so its slot is rolled back instead of
/// staying Pending forever (and an IO worker survives).
fn read_and_keep(files: &mut HashMap<(PathBuf, usize), std::fs::File>, t: &Task) -> Result<(), anyhow::Error> {
    let r = match std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| read_one(files, t))) {
        Ok(r) => r,
        Err(p) => {
            let msg = p
                .downcast_ref::<&str>()
                .map(|s| s.to_string())
                .or_else(|| p.downcast_ref::<String>().cloned())
                .unwrap_or_default();
            Err(anyhow::anyhow!("ssd read panicked: {msg}"))
        }
    };
    if r.is_err() {
        files.remove(&(t.dir.clone(), t.job.layer));
    }
    r
}

fn read_one(files: &mut HashMap<(PathBuf, usize), std::fs::File>, t: &Task) -> Result<(), anyhow::Error> {
    let key = (t.dir.clone(), t.job.layer);
    if !files.contains_key(&key) {
        let (f, _hdr) = expert_ssd_store::open_combined(&t.dir, t.job.layer)?;
        FILE_OPENS.fetch_add(1, Ordering::Relaxed);
        files.insert(key.clone(), f);
    }
    let f = files.get_mut(&key).unwrap();
    // SAFETY: the slot is Pending (exclusively owned by this job until
    // `publish`) and `dst_cap` bytes are valid at `dst`.
    let dst = unsafe { std::slice::from_raw_parts_mut(t.job.dst.0, t.job.dst_cap) };
    let t0 = Instant::now();
    let r = expert_ssd_store::read_expert_combined_into(f, &t.hdr, t.job.expert_idx, t.job.range.clone(), dst);
    if r.is_ok() {
        STORE_READS.fetch_add(1, Ordering::Relaxed);
        STORE_BYTES.fetch_add(t.job.range.len() as u64, Ordering::Relaxed);
        STORE_READ_NS.fetch_add(t0.elapsed().as_nanos() as u64, Ordering::Relaxed);
    }
    r
}

// ---- claim / read / publish -----------------------------------------------------

/// Run `f` through one `with_pool` call, timing the time inside it (`fetch_hold`).
fn locked<T, W>(
    with_pool: &W, f: impl FnOnce(&mut HostSoaPool) -> Result<T, anyhow::Error>,
) -> Result<T, anyhow::Error>
where
    W: Fn(&mut dyn FnMut(&mut HostSoaPool) -> Result<(), anyhow::Error>) -> Result<(), anyhow::Error>,
{
    let mut f = Some(f);
    let mut out: Option<T> = None;
    with_pool(&mut |pool| {
        let t0 = Instant::now();
        let r = (f.take().expect("with_pool ran the closure twice"))(pool);
        record_fetch_hold(t0.elapsed());
        out = Some(r?);
        Ok(())
    })?;
    out.ok_or_else(|| anyhow::anyhow!("with_pool did not run the closure"))
}

/// Interval of the stall warning while waiting on a foreign Pending slot (the
/// wait itself has no time limit: the slot is published or rolled back by its owner).
/// One exception: at each warning the waiter probes the pool lock, and a poisoned
/// lock (the owner can never publish) makes `fetch_layer_unlocked` return Err.
const FOREIGN_WAIT_WARN: Duration = if cfg!(test) { Duration::from_millis(100) } else { Duration::from_secs(30) };

/// Fetch every `wanted` (flattened (t,k), legacy order) expert of `layer`:
/// claim under the lock, read with no lock, publish under the lock; foreign
/// Pending keys (another claimer's read) are waited on outside the lock.
/// Returns the combined data per `wanted` entry, in order (after SMOE).
pub fn fetch_layer_unlocked<W>(
    with_pool: W, io: &SsdIoPool, layer: usize, wanted: &[usize], smoe: Option<f32>,
) -> Result<Vec<CombinedExpertData>, anyhow::Error>
where
    W: Fn(&mut dyn FnMut(&mut HostSoaPool) -> Result<(), anyhow::Error>) -> Result<(), anyhow::Error>,
{
    fetch_layer_unlocked_resolved(with_pool, io, layer, wanted, smoe, None).map(|(r, _)| r)
}

/// `fetch_layer_unlocked` that also returns the effective (post-SMOE) expert id per `wanted`
/// entry. `row_k = Some(k)` makes entry i substitute from token row `i / k`'s top-16 list.
pub fn fetch_layer_unlocked_resolved<W>(
    with_pool: W, io: &SsdIoPool, layer: usize, wanted: &[usize], smoe: Option<f32>,
    row_k: Option<usize>,
) -> Result<(Vec<CombinedExpertData>, Vec<usize>), anyhow::Error>
where
    W: Fn(&mut dyn FnMut(&mut HostSoaPool) -> Result<(), anyhow::Error>) -> Result<(), anyhow::Error>,
{
    UNLOCKED_LAYERS.fetch_add(1, Ordering::Relaxed);

    // Collect (peek_ready, no touch) runs inside the last lock the call takes anyway.
    let collect = |pool: &mut HostSoaPool, resolved: &[usize]| -> Result<Vec<CombinedExpertData>, anyhow::Error> {
        resolved
            .iter()
            .map(|&e| {
                pool.peek_ready(layer, e)
                    .ok_or_else(|| anyhow::anyhow!("fetch_layer_unlocked: layer {layer} expert {e} not ready"))
            })
            .collect()
    };

    // 1. claim
    let (claim, dir, hdr, gen_cv, mut done) = locked(&with_pool, |pool| {
        let claim = pool.claim_layer(layer, wanted, smoe, row_k)?;
        let (dir, hdr) = pool
            .layer_store_info(layer)
            .ok_or_else(|| anyhow::anyhow!("fetch_layer_unlocked: layer {layer} has no open store file"))?;
        let done = if claim.jobs.is_empty() && claim.foreign.is_empty() {
            Some(collect(pool, &claim.resolved)?)
        } else {
            None
        };
        Ok((claim, dir, hdr, pool.generation(), done))
    })?;
    let files = LayerFiles { dir, hdrs: HashMap::from([(layer, hdr)]) };
    let resolved = claim.resolved.clone();
    let mut jobs = claim.jobs;
    let mut foreign = claim.foreign;
    let mut seen_gen = claim.generation;

    let started = Instant::now();
    let mut next_warn = FOREIGN_WAIT_WARN;
    while done.is_none() {
        // 2 + 3. read (no lock) then publish
        if !jobs.is_empty() {
            let results = io.read_batch(&jobs, &files);
            done = locked(&with_pool, |pool| {
                pool.publish(&jobs, &results)?;
                if foreign.is_empty() { Ok(Some(collect(pool, &resolved)?)) } else { Ok(None) }
            })?;
        }
        if foreign.is_empty() {
            break;
        }
        // 4. foreign Pending: wait for a generation change, then re-claim those keys.
        let (m, cv) = &*gen_cv;
        loop {
            {
                let mut g = m.lock().unwrap();
                while *g == seen_gen && started.elapsed() < next_warn {
                    g = cv.wait_timeout(g, Duration::from_millis(50)).unwrap().0;
                }
                if *g != seen_gen {
                    break;
                }
            } // gen guard dropped: lock order is pool -> gen (claim/publish take gen under the pool lock)
            FOREIGN_WAIT_WARNS.fetch_add(1, Ordering::Relaxed);
            eprintln!(
                "[ssd_io] layer {layer}: still waiting on a pending slot after {:.0} s",
                started.elapsed().as_secs_f64()
            );
            next_warn += FOREIGN_WAIT_WARN;
            // R17 exception: a poisoned pool lock means the slot's owner can never publish.
            match std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| with_pool(&mut |_| Ok(())))) {
                Ok(r) => r?,
                Err(_) => anyhow::bail!(
                    "fetch_layer_unlocked: layer {layer}: ssd pool lock poisoned while waiting on a pending slot (its owner cannot publish)"
                ),
            }
        }
        // Keys are already effective (post-SMOE), so no substitution on the re-claim.
        let (again, got) = locked(&with_pool, |pool| {
            let again = pool.claim_layer(layer, &foreign, None, None)?;
            let got = if again.jobs.is_empty() && again.foreign.is_empty() {
                Some(collect(pool, &resolved)?)
            } else {
                None
            };
            Ok((again, got))
        })?;
        done = got;
        jobs = again.jobs;
        foreign = again.foreign;
        seen_gen = again.generation;
    }

    let records = done
        .ok_or_else(|| anyhow::anyhow!("fetch_layer_unlocked: layer {layer} finished without a collect"))?;
    Ok((records, resolved))
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::model::expert_host_pool::tests as hp;
    use crate::model::expert_host_pool::{read_kind_stats, ssd_expert_stats_snapshot};
    use std::time::Instant;

    fn mutex_pool(m: &Mutex<HostSoaPool>)
        -> impl Fn(&mut dyn FnMut(&mut HostSoaPool) -> Result<(), anyhow::Error>) -> Result<(), anyhow::Error> + '_
    {
        move |f: &mut dyn FnMut(&mut HostSoaPool) -> Result<(), anyhow::Error>| {
            let mut g = m.lock().unwrap();
            f(&mut g)
        }
    }

    fn block_bytes(c: &CombinedExpertData, n: usize) -> Vec<u8> {
        unsafe { std::slice::from_raw_parts(c.data, n) }.to_vec()
    }

    #[laiath_test_macros::laiath_test(
        wl="ALL", suite="CI", tier="T2", status="active", needs_gpu="inference",
        model="model-agnostic", feature="moe-ssd-offload", exe="none", api="none",
        judgment="deterministic-assert",
    )]
    #[test]
    fn io_threads_parse_default_and_zero() {
        use expert_ssd_store::parse_io_threads;
        assert_eq!(parse_io_threads(None), 4);
        assert_eq!(parse_io_threads(Some("0")), 0);
        assert_eq!(parse_io_threads(Some("1")), 1);
        assert_eq!(parse_io_threads(Some("garbage")), 4);
        assert_eq!(parse_io_threads(Some("")), 4);
        assert_eq!(parse_io_threads(Some("-3")), 4);
        assert_eq!(parse_io_threads(Some("16")), 16);
        assert_eq!(parse_io_threads(Some("17")), 16);
        assert_eq!(parse_io_threads(Some("1000")), 16);
    }

    #[laiath_test_macros::laiath_test(
        wl="ALL", suite="CI", tier="T2", status="active", needs_gpu="inference",
        model="model-agnostic", feature="moe-ssd-offload", exe="none", api="none",
        judgment="deterministic-assert",
    )]
    #[test]
    fn io_pool_reads_match_expected_block() {
        let Some(_gpu) = hp::pending_gpu("io_pool_reads_match_expected_block") else { return };
        let dir = hp::make_big_store("io_match", 12);
        let mut pool = HostSoaPool::new(dir.clone(), 1, 12, 4.0);
        pool.partial_frac = 0.667;
        hp::add_prefetch_reserve(&mut pool, 2);
        pool.begin_batch();
        pool.get_or_fetch_partial(0, 3).unwrap().expect("prefetch reserve slot");
        let claim = pool.claim_layer(0, &[0, 1, 2, 3, 4, 5], None, None).unwrap();
        assert_eq!(claim.jobs.len(), 6);
        assert!(claim.jobs.iter().any(|j| j.kind == ReadKind::CandidateComplete), "need a candidate-complete job");
        assert!(claim.jobs.iter().any(|j| j.kind == ReadKind::FullMiss));
        let (d, hdr) = pool.layer_store_info(0).unwrap();
        let files = LayerFiles { dir: d, hdrs: HashMap::from([(0, hdr)]) };
        let io = SsdIoPool::new(4);
        assert_eq!(io.threads(), 4);
        let res = io.read_batch(&claim.jobs, &files);
        assert!(res.iter().all(|r| r.is_ok()), "{:?}", res.iter().filter_map(|r| r.as_ref().err()).collect::<Vec<_>>());
        pool.publish(&claim.jobs, &res).unwrap();
        let n = hdr.padded_block_len as usize;
        for e in 0..6 {
            let c = pool.lookup_ready(0, e).expect("occupied after publish");
            assert_eq!(block_bytes(&c, n), hp::expected_block(&dir, 0, e), "expert {e} bytes differ");
        }
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[laiath_test_macros::laiath_test(
        wl="ALL", suite="CI", tier="T2", status="active", needs_gpu="inference",
        model="model-agnostic", feature="moe-ssd-offload", exe="none", api="none",
        judgment="deterministic-assert",
    )]
    #[test]
    fn fetch_layer_resolved_returns_effective_ids() {
        let Some(_gpu) = hp::pending_gpu("fetch_layer_resolved_returns_effective_ids") else { return };
        let dir = hp::make_big_store("io_resolved", 12);
        let pool = Mutex::new(HostSoaPool::new(dir.clone(), 1, 12, 4.0));
        let io = SsdIoPool::new(4);
        let k = 2usize;
        let wanted = [1usize, 2, 3, 4];
        // 2 rows x 16: row 0 candidate 10 at rank 3, row 1 candidate 11 at rank 3.
        let mut t16: Vec<usize> = vec![1, 2, 10]; t16.extend((0..13).map(|i| 100 + i));
        t16.extend([3, 4, 11]); t16.extend((0..13).map(|i| 100 + i));
        let raw: Vec<f32> = (0..32).map(|i| 5.0 - 0.02 * (i % 16) as f32).collect();
        {
            let mut p = pool.lock().unwrap();
            p.begin_batch();
            p.set_topk_context(&wanted, &[0.5f32; 4], &t16, &raw, 2);
        }
        // pre-load the candidates (no SMOE: ids stay as asked)
        fetch_layer_unlocked(mutex_pool(&pool), &io, 0, &[10, 11], None).unwrap();
        let n = pool.lock().unwrap().layer_store_info(0).unwrap().1.padded_block_len as usize;

        let (recs, resolved) =
            fetch_layer_unlocked_resolved(mutex_pool(&pool), &io, 0, &wanted, Some(0.35), Some(k)).unwrap();
        assert_eq!(resolved, vec![10, 10, 11, 11], "row-specific substitutes");
        assert_eq!(recs.len(), resolved.len());
        for (r, &e) in recs.iter().zip(resolved.iter()) {
            assert_eq!(block_bytes(r, n), hp::expected_block(&dir, 0, e), "record is not expert {e}'s");
        }
        // smoe None: resolved == wanted
        let (recs, resolved) =
            fetch_layer_unlocked_resolved(mutex_pool(&pool), &io, 0, &wanted, None, Some(k)).unwrap();
        assert_eq!(resolved, wanted.to_vec());
        for (r, &e) in recs.iter().zip(resolved.iter()) {
            assert_eq!(block_bytes(r, n), hp::expected_block(&dir, 0, e));
        }
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[laiath_test_macros::laiath_test(
        wl="ALL", suite="CI", tier="T2", status="active", needs_gpu="inference",
        model="model-agnostic", feature="moe-ssd-offload", exe="none", api="none",
        judgment="deterministic-assert",
    )]
    #[test]
    fn io_pool_error_rolls_back() {
        let Some(_gpu) = hp::pending_gpu("io_pool_error_rolls_back") else { return };
        let dir = hp::make_big_store("io_err", 6);
        // Cut the last expert's block short: its read_exact fails, the others succeed.
        let path = expert_ssd_store::combined_file_path(&dir, 0);
        let (_f, hdr) = expert_ssd_store::open_combined(&dir, 0).unwrap();
        drop(_f);
        let block = hdr.padded_block_len as u64;
        std::fs::OpenOptions::new().write(true).open(&path).unwrap().set_len(4096 + 5 * block + 4096).unwrap();

        let pool = Mutex::new(HostSoaPool::new(dir.clone(), 1, 6, 4.0));
        pool.lock().unwrap().begin_batch();
        let io = SsdIoPool::new(4);
        let err = fetch_layer_unlocked(mutex_pool(&pool), &io, 0, &[0, 1, 5], None);
        assert!(err.is_err(), "truncated expert must fail the fetch");
        {
            let mut p = pool.lock().unwrap();
            assert!(!p.contains(0, 5), "failed slot must be rolled back (key removed)");
            assert!(p.lookup_ready(0, 0).is_some() && p.lookup_ready(0, 1).is_some(), "other jobs publish");
        }
        // No slot stays Pending: a re-fetch neither hangs on a foreign Pending nor loses the good keys.
        let t0 = Instant::now();
        let again = fetch_layer_unlocked(mutex_pool(&pool), &io, 0, &[5], None);
        assert!(again.is_err());
        let ok = fetch_layer_unlocked(mutex_pool(&pool), &io, 0, &[0, 1], None);
        assert_eq!(ok.unwrap().len(), 2);
        assert!(t0.elapsed() < Duration::from_secs(2), "re-fetch took {:?}", t0.elapsed());
        assert!(!pool.lock().unwrap().contains(0, 5));
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[laiath_test_macros::laiath_test(
        wl="ALL", suite="CI", tier="T2", status="active", needs_gpu="inference",
        model="model-agnostic", feature="moe-ssd-offload", exe="none", api="none",
        judgment="deterministic-assert",
    )]
    #[test]
    fn fetch_layer_unlocked_matches_locked() {
        let Some(_gpu) = hp::pending_gpu("fetch_layer_unlocked_matches_locked") else { return };
        let dir = hp::make_big_store("io_twin", 12);
        let n_of = |p: &HostSoaPool| p.layer_store_info(0).unwrap().1.padded_block_len as usize;
        let steps: [&[usize]; 3] = [&[3, 5, 3, 7, 5, 9, 2, 3], &[1, 5, 7, 7, 11, 0], &[9, 9, 4, 5, 2, 8]];

        let mut a = HostSoaPool::new(dir.clone(), 1, 12, 4.0);
        a.partial_frac = 0.667;
        hp::add_prefetch_reserve(&mut a, 2);
        let mut b = HostSoaPool::new(dir.clone(), 1, 12, 4.0);
        b.partial_frac = 0.667;
        hp::add_prefetch_reserve(&mut b, 2);
        hp::enable_stats(&mut a);
        hp::enable_stats(&mut b);
        for p in [&mut a, &mut b] {
            p.begin_batch();
            p.get_or_fetch_partial(0, 5).unwrap().expect("candidate to complete");
        }
        let b = Mutex::new(b);
        let io = SsdIoPool::new(4);
        let k0 = read_kind_stats();
        let g0 = ssd_expert_stats_snapshot();
        let mut legacy_bytes = Vec::new();
        for s in steps {
            a.begin_batch();
            for &e in s {
                let c = a.get_or_fetch_all(0, e).unwrap().clone();
                legacy_bytes.push(block_bytes(&c, n_of(&a)));
            }
        }
        let k1 = read_kind_stats();
        let g1 = ssd_expert_stats_snapshot();
        let mut unlocked_bytes = Vec::new();
        for s in steps {
            b.lock().unwrap().begin_batch();
            let v = fetch_layer_unlocked(mutex_pool(&b), &io, 0, s, None).unwrap();
            assert_eq!(v.len(), s.len());
            let n = n_of(&b.lock().unwrap());
            unlocked_bytes.extend(v.iter().map(|c| block_bytes(c, n)));
        }
        let k2 = read_kind_stats();
        let g2 = ssd_expert_stats_snapshot();
        assert_eq!(legacy_bytes, unlocked_bytes, "expert bytes differ");
        let b = b.into_inner().unwrap();
        assert_eq!(hp::key_map(&a), hp::key_map(&b), "key_to_slot differs");
        assert_eq!(a.snapshot().1, b.snapshot().1, "miss count differs");
        assert_eq!(hp::stats_snap(&a), hp::stats_snap(&b), "PoolStats differ");
        for (name, p) in [("legacy", &a), ("unlocked", &b)] {
            let w = f64::from_bits(hp::stats_snap(p).2);
            assert!(w.fract() != 0.0, "{name}: weighted_misses {w} is an integer; candidate-complete not exercised");
        }
        assert_eq!((g1.0 - g0.0, g1.1 - g0.1), (g2.0 - g1.0, g2.1 - g1.1), "global SSD_EXPERT hits/misses deltas differ");
        let d = |x: ((u64, u64), (u64, u64), (u64, u64)), y: ((u64, u64), (u64, u64), (u64, u64))|
            (y.0 .1 - x.0 .1, y.1 .1 - x.1 .1, y.2 .1 - x.2 .1);
        assert_eq!(d(k0, k1), d(k1, k2), "read-kind call counters differ");
        if expert_ssd_store::ssd_pool_stats_enabled() {
            assert!(d(k0, k1).0 > 0, "full_miss read calls must be > 0");
        } else {
            assert_eq!((d(k0, k1), d(k1, k2)), ((0, 0, 0), (0, 0, 0)), "read-kind counters only count when LAIATH_SSD_POOL_STATS=1");
        }
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[laiath_test_macros::laiath_test(
        wl="ALL", suite="CI", tier="T2", status="active", needs_gpu="inference",
        model="model-agnostic", feature="moe-ssd-offload", exe="none", api="none",
        judgment="deterministic-assert",
    )]
    #[test]
    fn fetch_layer_unlocked_lock_count() {
        let Some(_gpu) = hp::pending_gpu("fetch_layer_unlocked_lock_count") else { return };
        let dir = hp::make_big_store("io_lockcount", 12);
        let pool = Mutex::new(HostSoaPool::new(dir.clone(), 1, 12, 4.0));
        pool.lock().unwrap().begin_batch();
        let io = SsdIoPool::new(4);
        let calls = std::cell::Cell::new(0usize);
        let counting = |f: &mut dyn FnMut(&mut HostSoaPool) -> Result<(), anyhow::Error>| {
            calls.set(calls.get() + 1);
            mutex_pool(&pool)(f)
        };
        let v = fetch_layer_unlocked(&counting, &io, 0, &[1, 2, 3], None).unwrap();
        assert_eq!(v.len(), 3);
        assert_eq!(calls.get(), 2, "miss layer without foreign keys: claim + publish");
        calls.set(0);
        let v = fetch_layer_unlocked(&counting, &io, 0, &[3, 2, 1, 1], None).unwrap();
        assert_eq!(v.len(), 4);
        assert_eq!(calls.get(), 1, "all-hit layer: claim only");
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[laiath_test_macros::laiath_test(
        wl="ALL", suite="CI", tier="T2", status="active", needs_gpu="inference",
        model="model-agnostic", feature="moe-ssd-offload", exe="none", api="none",
        judgment="deterministic-assert",
    )]
    #[test]
    fn partial_frac_parse_default_one() {
        use expert_ssd_store::{parse_partial_frac, partial_read_boundary, ssd_pool_partial_frac};
        assert_eq!(parse_partial_frac(None), 1.0);
        assert_eq!(parse_partial_frac(Some("0.667")), 0.667);
        assert_eq!(parse_partial_frac(Some("garbage")), 1.0);
        assert_eq!(ssd_pool_partial_frac(), 1.0, "run with LAIATH_SSD_POOL_PARTIAL_FRAC unset");
        let dir = hp::make_big_store("io_frac_default", 2);
        let (_f, hdr) = expert_ssd_store::open_combined(&dir, 0).unwrap();
        assert_eq!(partial_read_boundary(&hdr, 1.0), hdr.padded_block_len as usize);
        let Some(_gpu) = hp::pending_gpu("partial_frac_parse_default_one") else {
            let _ = std::fs::remove_dir_all(&dir);
            return;
        };
        let pool = HostSoaPool::new(dir.clone(), 1, 2, 4.0);
        assert_eq!(pool.partial_frac, ssd_pool_partial_frac());
        let _ = std::fs::remove_dir_all(&dir);
    }

    /// Read one job as a 1-job batch on a fresh short-lived thread.
    fn read_on_new_thread(io: &SsdIoPool, job: &ReadJob, dir: &std::path::Path, hdr: CombinedHeader) {
        let res = std::thread::scope(|sc| {
            sc.spawn(|| {
                let files = LayerFiles { dir: dir.to_path_buf(), hdrs: HashMap::from([(0, hdr)]) };
                io.read_batch(std::slice::from_ref(job), &files)
            })
            .join()
            .unwrap()
        });
        assert!(res[0].is_ok(), "{:?}", res[0]);
    }

    fn job_bytes(job: &ReadJob, n: usize) -> Vec<u8> {
        unsafe { std::slice::from_raw_parts(job.dst.0, n) }.to_vec()
    }

    #[laiath_test_macros::laiath_test(
        wl="ALL", suite="CI", tier="T2", status="active", needs_gpu="inference",
        model="model-agnostic", feature="moe-ssd-offload", exe="none", api="none",
        judgment="deterministic-assert",
    )]
    #[test]
    fn prefetch_inline_handle_reused() {
        let Some(_gpu) = hp::pending_gpu("prefetch_inline_handle_reused") else { return };
        let opens = || FILE_OPENS.load(Ordering::Relaxed);
        let io = SsdIoPool::new(1);
        let dir_a = hp::make_big_store("io_handle_reuse_a", 12);
        let mut pa = HostSoaPool::new(dir_a.clone(), 1, 12, 4.0);
        pa.partial_frac = 0.667;
        hp::add_prefetch_reserve(&mut pa, 4);
        pa.begin_batch();
        let j0 = pa.claim_partial(0, 0).expect("reserve slot");
        let j1 = pa.claim_partial(0, 1).expect("reserve slot");
        let (da, ha) = pa.layer_store_info(0).unwrap();
        let boundary = j0.range.end;
        assert!(boundary > 0 && boundary < ha.padded_block_len as usize, "need a real partial read");

        // Two consecutive short-lived prefetch callers: one open in total.
        let o0 = opens();
        read_on_new_thread(&io, &j0, &da, ha);
        read_on_new_thread(&io, &j1, &da, ha);
        assert_eq!(opens() - o0, 1, "prefetch inline handle must be reused across threads");
        assert_eq!(job_bytes(&j0, boundary), hp::expected_block(&dir_a, 0, 0)[..boundary]);
        assert_eq!(job_bytes(&j1, boundary), hp::expected_block(&dir_a, 0, 1)[..boundary]);

        // Main-path (FullMiss) inline reads stay thread-local: one open per thread.
        let claim = pa.claim_layer(0, &[8, 9], None, None).unwrap();
        assert!(claim.jobs.iter().all(|j| j.kind == ReadKind::FullMiss));
        let n = ha.padded_block_len as usize;
        let o1 = opens();
        for j in &claim.jobs {
            read_on_new_thread(&io, j, &da, ha);
            assert_eq!(job_bytes(j, n), hp::expected_block(&dir_a, 0, j.expert_idx));
        }
        assert_eq!(opens() - o1, 2, "main-path inline handles stay thread-local");

        // A second store dir: one more open, bytes from that dir.
        let dir_b = hp::make_big_store("io_handle_reuse_b", 12);
        let mut pb = HostSoaPool::new(dir_b.clone(), 1, 12, 4.0);
        pb.partial_frac = 0.667;
        hp::add_prefetch_reserve(&mut pb, 2);
        pb.begin_batch();
        let jb = pb.claim_partial(0, 5).expect("reserve slot");
        let (db, hb) = pb.layer_store_info(0).unwrap();
        let o2 = opens();
        read_on_new_thread(&io, &jb, &db, hb);
        assert_eq!(opens() - o2, 1);
        assert_eq!(job_bytes(&jb, boundary), hp::expected_block(&dir_b, 0, 5)[..boundary]);

        // By-hand check-out: the next prefetch read opens its own handle; the map keeps one.
        let key = (da.clone(), 0usize);
        let shared = PREFETCH_CALLER_FILES.get().expect("map initialised by the reads above");
        let held = shared.lock().unwrap().remove(&key).expect("handle cached after the reads");
        let j2 = pa.claim_partial(0, 2).expect("reserve slot");
        let o3 = opens();
        read_on_new_thread(&io, &j2, &da, ha);
        assert_eq!(opens() - o3, 1, "no cached handle: the read opens its own");
        assert_eq!(job_bytes(&j2, boundary), hp::expected_block(&dir_a, 0, 2)[..boundary]);
        {
            let mut m = shared.lock().unwrap();
            m.entry(key.clone()).or_insert(held);
            assert_eq!(m.keys().filter(|k| **k == key).count(), 1);
        }
        let _ = std::fs::remove_dir_all(&dir_a);
        let _ = std::fs::remove_dir_all(&dir_b);
    }

    #[laiath_test_macros::laiath_test(
        wl="ALL", suite="CI", tier="T2", status="active", needs_gpu="inference",
        model="model-agnostic", feature="moe-ssd-offload", exe="none", api="none",
        judgment="deterministic-assert",
    )]
    #[test]
    fn foreign_wait_outlasts_warn_interval() {
        let Some(_gpu) = hp::pending_gpu("foreign_wait_outlasts_warn_interval") else { return };
        let dir = hp::make_big_store("io_foreign_wait", 8);
        let mut p = HostSoaPool::new(dir.clone(), 1, 8, 4.0);
        p.partial_frac = 0.667;
        hp::add_prefetch_reserve(&mut p, 2);
        p.begin_batch();
        let pool = Arc::new(Mutex::new(p));
        let io = Arc::new(SsdIoPool::new(2));
        let reader = SsdIoPool::new(1);
        for (e, publish_err) in [(3usize, false), (4usize, true)] {
            let (job, d, hdr) = {
                let mut g = pool.lock().unwrap();
                let j = g.claim_partial(0, e).expect("reserve slot");
                let (d, h) = g.layer_store_info(0).unwrap();
                (j, d, h)
            };
            let files = LayerFiles { dir: d, hdrs: HashMap::from([(0, hdr)]) };
            let mut res = reader.read_batch(std::slice::from_ref(&job), &files);
            assert!(res[0].is_ok());
            let n = hdr.padded_block_len as usize;
            let w0 = FOREIGN_WAIT_WARNS.load(Ordering::Relaxed);
            let (p2, io2) = (pool.clone(), io.clone());
            let h = std::thread::spawn(move || {
                fetch_layer_unlocked(mutex_pool(&p2), &io2, 0, &[e], None)
                    .map(|v| v.iter().map(|c| block_bytes(c, n)).collect::<Vec<_>>())
            });
            std::thread::sleep(Duration::from_millis(350));
            let t0 = Instant::now();
            while FOREIGN_WAIT_WARNS.load(Ordering::Relaxed) - w0 < 3 && t0.elapsed() < Duration::from_secs(2) {
                std::thread::sleep(Duration::from_millis(10));
            }
            assert!(!h.is_finished(), "main must keep waiting on the foreign Pending key");
            let warns = FOREIGN_WAIT_WARNS.load(Ordering::Relaxed) - w0;
            assert!(warns >= 3, "only {warns} stall warnings");
            let r = if publish_err { Err(anyhow::anyhow!("injected read failure")) } else { res.remove(0) };
            // The Err path hands the read error back after rolling the slot back.
            let pub_res = pool.lock().unwrap().publish_candidate(&job, r);
            assert_eq!(pub_res.is_err(), publish_err);
            let bytes = h.join().unwrap_or_else(|_| panic!("joined thread panicked")).unwrap();
            assert_eq!(bytes[0], hp::expected_block(&dir, 0, e), "expert {e} (publish_err={publish_err})");
        }
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[laiath_test_macros::laiath_test(
        wl="ALL", suite="CI", tier="T2", status="active", needs_gpu="inference",
        model="model-agnostic", feature="moe-ssd-offload", exe="none", api="none",
        judgment="deterministic-assert",
    )]
    #[test]
    fn foreign_wait_probe_fails_on_poison() {
        let Some(_gpu) = hp::pending_gpu("foreign_wait_probe_fails_on_poison") else { return };
        let dir = hp::make_big_store("io_poison_wait", 8);
        let mut p = HostSoaPool::new(dir.clone(), 1, 8, 4.0);
        hp::add_prefetch_reserve(&mut p, 2);
        p.begin_batch();
        let pool = Arc::new(Mutex::new(p));
        let io = Arc::new(SsdIoPool::new(2));
        let wait_warn = |w0: u64| {
            let t0 = Instant::now();
            while FOREIGN_WAIT_WARNS.load(Ordering::Relaxed) - w0 < 1 && t0.elapsed() < Duration::from_secs(2) {
                std::thread::sleep(Duration::from_millis(10));
            }
            assert!(FOREIGN_WAIT_WARNS.load(Ordering::Relaxed) - w0 >= 1, "no stall warning");
        };

        // Leg 1: a publisher holding the pool lock must not deadlock against the probe.
        let (job, n) = {
            let mut g = pool.lock().unwrap();
            let j = g.claim_partial(0, 3).expect("reserve slot");
            let (_, h) = g.layer_store_info(0).unwrap();
            (j, h.padded_block_len as usize)
        };
        let w0 = FOREIGN_WAIT_WARNS.load(Ordering::Relaxed);
        let (p2, io2) = (pool.clone(), io.clone());
        let h = std::thread::spawn(move || {
            fetch_layer_unlocked(mutex_pool(&p2), &io2, 0, &[3], None)
                .map(|v| v.iter().map(|c| block_bytes(c, n)).collect::<Vec<_>>())
        });
        wait_warn(w0);
        let p3 = pool.clone();
        let helper = std::thread::spawn(move || {
            let mut g = p3.lock().unwrap();
            std::thread::sleep(Duration::from_millis(300));
            let _ = g.publish_candidate(&job, Err(anyhow::anyhow!("injected")));
        });
        let t0 = Instant::now();
        while !helper.is_finished() && t0.elapsed() < Duration::from_secs(3) {
            std::thread::sleep(Duration::from_millis(10));
        }
        assert!(helper.is_finished(), "publisher deadlocked against the waiter's probe");
        assert!(helper.join().is_ok(), "joined thread panicked");
        let bytes = h.join().unwrap_or_else(|_| panic!("joined thread panicked")).unwrap();
        assert_eq!(bytes[0], hp::expected_block(&dir, 0, 3));

        // Leg 2: a poisoned pool lock makes the waiter fail.
        {
            let mut g = pool.lock().unwrap();
            g.claim_partial(0, 4).expect("reserve slot");
        }
        let w0 = FOREIGN_WAIT_WARNS.load(Ordering::Relaxed);
        let (p2, io2) = (pool.clone(), io.clone());
        let h = std::thread::spawn(move || {
            fetch_layer_unlocked(mutex_pool(&p2), &io2, 0, &[4], None).map(|_| ())
        });
        wait_warn(w0);
        let p3 = pool.clone();
        let poisoner = std::thread::spawn(move || {
            let _g = p3.lock().unwrap();
            panic!("test: poison the ssd pool lock");
        });
        assert!(poisoner.join().is_err());
        assert!(pool.is_poisoned());
        let t0 = Instant::now();
        while !h.is_finished() && t0.elapsed() < Duration::from_secs(2) {
            std::thread::sleep(Duration::from_millis(10));
        }
        assert!(h.is_finished(), "waiter must fail on a poisoned pool lock");
        let err = h.join().unwrap_or_else(|_| panic!("joined thread panicked")).unwrap_err();
        assert!(
            err.to_string().contains("ssd pool lock poisoned while waiting on a pending slot"),
            "unexpected error: {err}"
        );
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[laiath_test_macros::laiath_test(
        wl="ALL", suite="CI", tier="T2", status="active", needs_gpu="inference",
        model="model-agnostic", feature="moe-ssd-offload", exe="none", api="none",
        judgment="deterministic-assert",
    )]
    #[test]
    fn io_pool_read_panic_is_err() {
        let dir = hp::make_big_store("io_panic", 4);
        let (_f, hdr) = expert_ssd_store::open_combined(&dir, 0).unwrap();
        drop(_f);
        let n = hdr.padded_block_len as usize;
        // Sector-aligned destination buffers (one per job).
        let mut bufs: Vec<Vec<u8>> = (0..4).map(|_| vec![0u8; n + 4096]).collect();
        let job = |buf: &mut Vec<u8>, e: usize, cap: usize| {
            let off = (4096 - buf.as_ptr() as usize % 4096) % 4096;
            ReadJob {
                slot: e,
                layer: 0,
                expert_idx: e,
                range: 0..n,
                dst: crate::model::expert_host_pool::SendPtr(unsafe { buf.as_mut_ptr().add(off) }),
                dst_cap: cap,
                kind: ReadKind::FullMiss,
                claimed_at: None,
            }
        };
        let files = LayerFiles { dir: dir.clone(), hdrs: HashMap::from([(0, hdr)]) };
        let io = SsdIoPool::new(1);
        let (b01, b23) = bufs.split_at_mut(2);
        let bad = [job(&mut b01[0], 0, 512), job(&mut b01[1], 1, 512)];
        let res = io.read_batch(&bad, &files);
        assert_eq!(res.len(), 2);
        for r in &res {
            let e = r.as_ref().expect_err("a too-small dst must fail");
            assert!(e.to_string().contains("panicked"), "{e}");
        }
        // The same pool (its single worker) still serves valid batches: job 0 inline, job 1 on the worker.
        let good = [job(&mut b23[0], 2, n), job(&mut b23[1], 3, n)];
        let res = io.read_batch(&good, &files);
        assert!(res.iter().all(|r| r.is_ok()), "{res:?}");
        for j in &good {
            assert_eq!(job_bytes(j, n), hp::expected_block(&dir, 0, j.expert_idx));
        }
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[laiath_test_macros::laiath_test(
        wl="ALL", suite="CI", tier="T2", status="active", needs_gpu="inference",
        model="model-agnostic", feature="moe-ssd-offload", exe="none", api="none",
        judgment="deterministic-assert",
    )]
    #[test]
    fn io_pool_spawn_failure_falls_back() {
        use std::sync::atomic::AtomicUsize;
        let handles: Mutex<Vec<std::thread::JoinHandle<()>>> = Mutex::new(Vec::new());
        let calls = AtomicUsize::new(0);
        let failing = |b: std::thread::Builder, f: Box<dyn FnOnce() + Send + 'static>| {
            if calls.fetch_add(1, Ordering::SeqCst) >= 2 {
                return Err(std::io::Error::new(std::io::ErrorKind::Other, "injected spawn failure"));
            }
            let h = b.spawn(f)?;
            handles.lock().unwrap().push(h);
            Ok(std::thread::spawn(|| {}))
        };
        assert!(SsdIoPool::try_new_with(4, &failing).is_err());
        assert_eq!(handles.lock().unwrap().len(), 2, "two threads spawned before the failure");
        let t0 = Instant::now();
        while !handles.lock().unwrap().iter().all(|h| h.is_finished()) {
            assert!(t0.elapsed() < Duration::from_secs(2), "spawned workers must exit after the failure");
            std::thread::sleep(Duration::from_millis(5));
        }
        calls.store(0, Ordering::SeqCst);
        assert!(pool_for(4, &failing).is_none());
        assert!(pool_for(0, &real_spawn).is_none());
        assert_eq!(pool_for(2, &real_spawn).map(|p| p.threads()), Some(2));
    }
}

#[cfg(test)]
mod cov_tests {
    use super::*;
    use crate::model::expert_host_pool::SendPtr;
    use crate::model::expert_ssd_store::write_combined_record_file_for_test;

    const BLK: usize = 4096;

    fn synth_q4k(seed: usize, n_blocks: usize) -> Vec<u8> {
        (0..n_blocks * 144).map(|i| ((i + seed * 7) % 251) as u8).collect()
    }

    fn job(layer: usize, expert_idx: usize, dst: *mut u8, kind: ReadKind) -> ReadJob {
        ReadJob {
            slot: expert_idx,
            layer,
            expert_idx,
            range: 0..BLK,
            dst: SendPtr(dst),
            dst_cap: BLK,
            kind,
            claimed_at: None,
        }
    }

    #[laiath_test_macros::laiath_test(
        wl="ALL", suite="Pre-Checkin,CI", tier="T1", status="active", needs_gpu="no",
        model="model-agnostic", feature="moe-ssd-offload", exe="none", api="none",
        judgment="deterministic-assert",
    )]
    #[test]
    fn io_pool_reads_ranges() {
        // Unique name: PREFETCH_CALLER_FILES is process-wide and caches handles by dir.
        let dir = std::env::temp_dir().join(format!("laiath_cov_iopool_{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        let n_experts = 3usize;
        let aos: Vec<Vec<u8>> = (0..n_experts).map(|e| synth_q4k(e, 2)).collect();
        let hdr = write_combined_record_file_for_test(&dir, 0, n_experts, 12, &aos, 12, &aos).unwrap();
        assert_eq!(hdr.padded_block_len as usize, BLK);
        let raw = std::fs::read(expert_ssd_store::combined_file_path(&dir, 0)).unwrap();
        let want = |e: usize| raw[BLK + e * BLK..BLK + (e + 1) * BLK].to_vec();

        // Sector-aligned host destination: n_experts blocks.
        let mut buf = vec![0u8; BLK * (n_experts + 1)];
        let off = buf.as_ptr().align_offset(BLK);
        let base = unsafe { buf.as_mut_ptr().add(off) };
        let files = LayerFiles { dir: dir.clone(), hdrs: HashMap::from([(0usize, hdr)]) };

        // Pool shape + the spawn fallbacks.
        let io = SsdIoPool::new(2);
        assert_eq!(io.threads(), 2);
        assert!(pool_for(0, &real_spawn).is_none());
        assert!(pool_for(1, &real_spawn).is_some());
        let failing = |_b: std::thread::Builder,
                       _f: Box<dyn FnOnce() + Send + 'static>|
         -> std::io::Result<std::thread::JoinHandle<()>> { Err(std::io::Error::new(std::io::ErrorKind::Other, "no threads")) };
        assert!(pool_for(2, &failing).is_none());

        // Plain batch: first job reads inline, the rest on the IO threads.
        let jobs: Vec<ReadJob> = (0..n_experts)
            .map(|e| job(0, e, unsafe { base.add(e * BLK) }, if e == 1 { ReadKind::CandidateComplete } else { ReadKind::FullMiss }))
            .collect();
        let res = io.read_batch(&jobs, &files);
        assert_eq!(res.len(), n_experts);
        assert!(res.iter().all(|r| r.is_ok()), "{:?}", res.iter().filter_map(|r| r.as_ref().err()).collect::<Vec<_>>());
        for e in 0..n_experts {
            let got = unsafe { std::slice::from_raw_parts(base.add(e * BLK), BLK) };
            assert_eq!(got, &want(e)[..], "expert {e} bytes differ");
        }

        // Prefetch batch (inline PrefetchFirst + worker PrefetchFirst), reversed order.
        unsafe { std::ptr::write_bytes(base, 0, BLK * n_experts) };
        let pb0 = PREFETCH_READ_BATCHES.load(Ordering::Relaxed);
        let jobs = vec![
            job(0, 2, base, ReadKind::PrefetchFirst),
            job(0, 0, unsafe { base.add(BLK) }, ReadKind::PrefetchFirst),
        ];
        let res = io.read_batch(&jobs, &files);
        assert!(res.iter().all(|r| r.is_ok()));
        assert!(PREFETCH_READ_BATCHES.load(Ordering::Relaxed) > pb0);
        assert_eq!(unsafe { std::slice::from_raw_parts(base, BLK) }, &want(2)[..]);
        assert_eq!(unsafe { std::slice::from_raw_parts(base.add(BLK), BLK) }, &want(0)[..]);
        // Single-job prefetch batch reuses the checked-in shared handle.
        let res = io.read_batch(&jobs[..1], &files);
        assert!(res[0].is_ok());

        // Error arms: no header for the layer, expert out of range.
        let jobs = vec![job(7, 0, base, ReadKind::FullMiss), job(0, 9, base, ReadKind::FullMiss), job(0, 1, base, ReadKind::FullMiss)];
        let res = io.read_batch(&jobs, &files);
        assert!(res[0].as_ref().unwrap_err().to_string().contains("no header for layer 7"));
        assert!(res[1].as_ref().unwrap_err().to_string().contains("expert 9"));
        assert!(res[2].is_ok());

        // Truncated record (worker thread) and bad / short header files.
        let tdir = std::env::temp_dir().join(format!("laiath_cov_iopool_trunc_{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&tdir);
        let thdr = write_combined_record_file_for_test(&tdir, 0, n_experts, 12, &aos, 12, &aos).unwrap();
        std::fs::OpenOptions::new()
            .write(true)
            .open(expert_ssd_store::combined_file_path(&tdir, 0))
            .unwrap()
            .set_len((BLK + BLK + 100) as u64)
            .unwrap();
        std::fs::write(expert_ssd_store::combined_file_path(&tdir, 1), vec![0u8; BLK]).unwrap(); // bad magic
        std::fs::write(expert_ssd_store::combined_file_path(&tdir, 2), vec![0u8; 10]).unwrap(); // short header
        let tfiles = LayerFiles { dir: tdir.clone(), hdrs: HashMap::from([(0usize, thdr), (1, thdr), (2, thdr)]) };
        let jobs = vec![
            job(0, 0, base, ReadKind::FullMiss),
            job(0, 2, unsafe { base.add(BLK) }, ReadKind::FullMiss),
            job(1, 0, base, ReadKind::FullMiss),
            job(2, 0, base, ReadKind::FullMiss),
        ];
        let res = io.read_batch(&jobs, &tfiles);
        assert!(res[0].is_ok());
        assert!(res[1].is_err(), "truncated expert must fail");
        assert!(res[2].as_ref().unwrap_err().to_string().contains("bad magic"));
        assert!(res[3].is_err());

        // Counters + stats line.
        record_locked_layer();
        record_locked_prefetch_read();
        record_fetch_hold(Duration::from_micros(5));
        let line = stats_line().expect("counters moved");
        assert!(line.starts_with("[ssd_io] unlocked_layers="), "{line}");
        assert!(line.contains("fetch_hold calls="));

        let _ = std::fs::remove_dir_all(&dir);
        let _ = std::fs::remove_dir_all(&tdir);
    }
}

#[cfg(test)]
mod cov_tests_w2 {
    use super::*;
    use crate::model::expert_host_pool::SendPtr;
    use crate::model::expert_ssd_store::write_combined_record_file_for_test;

    const BLK: usize = 4096;

    #[laiath_test_macros::laiath_test(
        wl="ALL", suite="Pre-Checkin,CI", tier="T1", status="active", needs_gpu="no",
        model="model-agnostic", feature="moe-ssd-offload", exe="none", api="none",
        judgment="deterministic-assert",
    )]
    #[test]
    fn wp21c_locked_errors_when_with_pool_skips_closure() {
        // Same shape as `mutex_pool` in `tests`, but the callback never runs `f`.
        let skip = |_f: &mut dyn FnMut(&mut HostSoaPool) -> Result<(), anyhow::Error>| Ok(());
        let err = locked(&skip, |_pool| Ok(5u32)).err().expect("closure never ran").to_string();
        assert!(err.contains("with_pool did not run the closure"), "{err}");
    }

    #[laiath_test_macros::laiath_test(
        wl="ALL", suite="Pre-Checkin,CI", tier="T1", status="active", needs_gpu="no",
        model="model-agnostic", feature="moe-ssd-offload", exe="none", api="none",
        judgment="deterministic-assert",
    )]
    #[test]
    fn wp21c_fetch_layer_without_open_store_file_errors() {
        // No store directory: HostSoaPool::new opens no layer file, so an empty
        // `wanted` claims fine and `layer_store_info` is None.
        let dir = std::env::temp_dir().join(format!("laiath_cov_w2_nostore_{}", std::process::id()));
        let m = Mutex::new(HostSoaPool::new(dir, 1, 4, 1.0));
        let with_pool = |f: &mut dyn FnMut(&mut HostSoaPool) -> Result<(), anyhow::Error>| {
            let mut g = m.lock().unwrap();
            f(&mut g)
        };
        let io = SsdIoPool::new(1);
        let err = fetch_layer_unlocked(with_pool, &io, 0, &[], None).err().expect("no store file").to_string();
        assert!(err.contains("layer 0 has no open store file"), "{err}");
    }

    #[laiath_test_macros::laiath_test(
        wl="ALL", suite="Pre-Checkin,CI", tier="T1", status="active", needs_gpu="no",
        model="model-agnostic", feature="moe-ssd-offload", exe="none", api="none",
        judgment="deterministic-assert",
    )]
    #[test]
    fn wp21c_read_panic_with_static_str_payload_becomes_err() {
        // range.end > padded_block_len trips the message-less debug_assert in
        // read_expert_combined_into: a static-str panic payload.
        let dir = std::env::temp_dir().join(format!("laiath_cov_w2_panic_{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        let aos: Vec<Vec<u8>> = (0..2usize)
            .map(|e| (0..2 * 144).map(|i| ((i + e * 7) % 251) as u8).collect())
            .collect();
        let hdr = write_combined_record_file_for_test(&dir, 0, 2, 12, &aos, 12, &aos).unwrap();
        assert_eq!(hdr.padded_block_len as usize, BLK);
        let mut buf = vec![0u8; BLK * 4];
        let off = buf.as_ptr().align_offset(BLK);
        let base = unsafe { buf.as_mut_ptr().add(off) };
        let j = ReadJob {
            slot: 0,
            layer: 0,
            expert_idx: 0,
            range: 0..2 * BLK,
            dst: SendPtr(base),
            dst_cap: 2 * BLK,
            kind: ReadKind::FullMiss,
            claimed_at: None,
        };
        let files = LayerFiles { dir: dir.clone(), hdrs: HashMap::from([(0usize, hdr)]) };
        let io = SsdIoPool::new(1);
        let res = io.read_batch(&[j], &files);
        assert_eq!(res.len(), 1);
        if cfg!(debug_assertions) {
            let e = res[0].as_ref().unwrap_err().to_string();
            assert!(e.contains("ssd read panicked: assertion failed"), "{e}");
        } else {
            assert!(res[0].is_ok(), "release build has no debug_assert, the read succeeds");
        }
        let _ = std::fs::remove_dir_all(&dir);
    }
}

#[cfg(test)]
mod cov_tests_w3 {
    use super::*;
    use crate::model::expert_host_pool::SendPtr;
    use crate::model::expert_ssd_store::write_combined_record_file_for_test;

    const BLK: usize = 4096;

    fn wp28h2_job(expert_idx: usize, dst: *mut u8) -> ReadJob {
        ReadJob {
            slot: expert_idx,
            layer: 0,
            expert_idx,
            range: 0..BLK,
            dst: SendPtr(dst),
            dst_cap: BLK,
            kind: ReadKind::FullMiss,
            claimed_at: None,
        }
    }

    // Writes a 2-expert layer-0 store under a unique dir and returns (dir, header, raw file bytes).
    fn wp28h2_store(tag: &str) -> (PathBuf, CombinedHeader, Vec<u8>) {
        let dir = std::env::temp_dir().join(format!("laiath_cov_w3_{tag}_{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        let aos: Vec<Vec<u8>> = (0..2usize)
            .map(|e| (0..2 * 144).map(|i| ((i + e * 7) % 251) as u8).collect())
            .collect();
        let hdr = write_combined_record_file_for_test(&dir, 0, 2, 12, &aos, 12, &aos).unwrap();
        assert_eq!(hdr.padded_block_len as usize, BLK);
        let raw = std::fs::read(expert_ssd_store::combined_file_path(&dir, 0)).unwrap();
        (dir, hdr, raw)
    }

    #[laiath_test_macros::laiath_test(
        wl="ALL", suite="Pre-Checkin,CI", tier="T1", status="active", needs_gpu="no",
        model="model-agnostic", feature="moe-ssd-offload", exe="none", api="none",
        judgment="deterministic-assert",
    )]
    #[test]
    fn wp28h2_read_batch_reports_pool_down() {
        let (dir, hdr, raw) = wp28h2_store("down");
        let mut buf = vec![0u8; BLK * 3];
        let off = buf.as_ptr().align_offset(BLK);
        let base = unsafe { buf.as_mut_ptr().add(off) };
        // A pool whose receiver is gone: the inline job reads, the queued job cannot be sent.
        let (tx, rx) = channel::<Task>();
        drop(rx);
        let io = SsdIoPool { tx: Mutex::new(tx), threads: 1 };
        let files = LayerFiles { dir: dir.clone(), hdrs: HashMap::from([(0usize, hdr)]) };
        let res = io.read_batch(&[wp28h2_job(0, base), wp28h2_job(1, unsafe { base.add(BLK) })], &files);
        assert_eq!(res.len(), 2);
        assert!(res[0].is_ok(), "{:?}", res[0]);
        assert_eq!(unsafe { std::slice::from_raw_parts(base, BLK) }, &raw[BLK..2 * BLK]);
        let e = res[1].as_ref().unwrap_err().to_string();
        assert!(e.contains("io pool is down"), "{e}");
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[laiath_test_macros::laiath_test(
        wl="ALL", suite="Pre-Checkin,CI", tier="T1", status="active", needs_gpu="no",
        model="model-agnostic", feature="moe-ssd-offload", exe="none", api="none",
        judgment="deterministic-assert",
    )]
    #[test]
    fn wp28h2_read_batch_worker_dies_without_answer() {
        let (dir, hdr, _raw) = wp28h2_store("dead");
        let mut buf = vec![0u8; BLK * 3];
        let off = buf.as_ptr().align_offset(BLK);
        let base = unsafe { buf.as_mut_ptr().add(off) };
        // A "worker" that takes one task and drops it unanswered, then exits (one recv, bounded).
        let (tx, rx) = channel::<Task>();
        let h = std::thread::spawn(move || {
            let _ = rx.recv();
        });
        let io = SsdIoPool { tx: Mutex::new(tx), threads: 1 };
        let files = LayerFiles { dir: dir.clone(), hdrs: HashMap::from([(0usize, hdr)]) };
        let res = io.read_batch(&[wp28h2_job(0, base), wp28h2_job(1, unsafe { base.add(BLK) })], &files);
        assert!(h.join().is_ok(), "joined thread panicked");
        assert_eq!(res.len(), 2);
        assert!(res[0].is_ok(), "{:?}", res[0]);
        let e = res[1].as_ref().unwrap_err().to_string();
        assert!(e.contains("io thread did not answer"), "{e}");
        let _ = std::fs::remove_dir_all(&dir);
    }
}
