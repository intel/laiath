// Copyright (C) 2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0

//! Prefill SOA read-ahead pool (Task #6 of
//! `docs/features/moe-expert-ssd-offload.md`).
//!
//! Host-RAM-to-host-RAM double buffer: a background worker thread reads a
//! whole layer's {gate, up, down} SOA planes (all experts) off the on-disk
//! SOA store (`expert_ssd_store::read_layer_soa_concat`) while the CPU is
//! otherwise blocked on the *current* layer's `gpu.sync()`, so the next
//! layer's disk I/O overlaps that layer's GPU compute. **SOA-only, zero
//! AOS** — same store the decode `HostSoaPool` reads, so once
//! `LAIATH_MOE_SSD_ENABLE=1` no expert bytes are ever re-read from the GGUF
//! mmap.
//!
//! No GPU involvement here, so none of `HostSoaPool`'s VRAM-copy-in-flight
//! hazard applies: `take()` only ever hands back a completed, no-longer-
//! mutated `Arc`, built entirely under the shared mutex before being
//! published.

use std::collections::HashMap;
use std::path::PathBuf;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::mpsc::{self, Receiver, Sender};
use std::sync::{Arc, Condvar, Mutex};
use std::thread::JoinHandle;

use super::expert_ssd_store::{self, ExpertKind};

/// One layer's full routed-expert set, SOA planes only (no AOS), one
/// concatenated buffer per weight kind — exactly what
/// `expert_ssd_store::read_layer_soa_concat` returns for that (layer, kind).
pub struct PrefillLayerSoa {
    pub gate: Vec<u8>,
    pub up: Vec<u8>,
    pub down: Vec<u8>,
}

/// The one error `request`/`take` can hit that isn't about a specific layer:
/// the shared mutex is poisoned, i.e. some thread panicked while holding it
/// (only the worker ever touches it outside of `request`/`take`, and neither
/// of those can panic under the guard). Factored out so the three `take`
/// lock sites report it identically.
fn poisoned_err() -> anyhow::Error {
    anyhow::anyhow!("expert_prefill_pool: shared mutex poisoned (worker thread panicked)")
}

/// `LAIATH_Q4M_PREFILL_DIRECT_IO`: whole-layer prefill store reads with `O_DIRECT` (Linux x86_64 only; `0` = buffered).
/// Read only by the Qwen4 offload arm (`qwen4moe_moe_stage.rs`), never by the generic pool.
pub fn prefill_direct_io() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| {
        cfg!(all(target_os = "linux", target_arch = "x86_64"))
            && std::env::var("LAIATH_Q4M_PREFILL_DIRECT_IO").map_or(true, |v| v != "0")
    })
}

fn load_layer_soa(store_dir: &PathBuf, layer: usize, direct: bool) -> Result<PrefillLayerSoa, anyhow::Error> {
    // Combined-store single-pass reader: one sequential walk over experts
    // (2 file opens) instead of three separate
    // `read_layer_soa_concat`/`read_layer_kind_from_combined` calls (6 file
    // opens + 3x strided seeks per layer). Falls back to the old per-kind
    // `.soa` reader for stores that predate the combined-file format (same
    // fallback `read_layer_soa_concat` itself already implements).
    if expert_ssd_store::has_combined(store_dir, layer) {
        let (gate, up, down) = expert_ssd_store::read_layer_all_kinds_from_combined(store_dir, layer, direct)?;
        return Ok(PrefillLayerSoa { gate, up, down });
    }
    let (_, gate) = expert_ssd_store::read_layer_soa_concat(store_dir, layer, ExpertKind::Gate)?;
    let (_, up) = expert_ssd_store::read_layer_soa_concat(store_dir, layer, ExpertKind::Up)?;
    let (_, down) = expert_ssd_store::read_layer_soa_concat(store_dir, layer, ExpertKind::Down)?;
    Ok(PrefillLayerSoa { gate, up, down })
}

struct Shared {
    /// Completed layers, bounded to 2 resident entries (double buffer).
    ready: HashMap<usize, Arc<PrefillLayerSoa>>,
    /// Layers requested but not yet completed (avoids double-enqueue).
    in_flight: std::collections::HashSet<usize>,
    /// Insertion order of `ready` entries, oldest first — for eviction.
    order: Vec<usize>,
    shutdown: bool,
}

/// Double-buffered background prefetch pool for prefill's next-layer SOA
/// bytes. `request(layer)` is non-blocking; `take(layer)` blocks until that
/// layer's bytes are ready, then removes the entry (enforcing the
/// double-buffer bound: at most 2 layers resident at once).
pub struct PrefillPrefetchPool {
    /// `Option` so `Drop` can take+drop the real sender (not a clone) to
    /// close the channel — that's what unblocks the worker's `rx.recv()`
    /// when it's idle-waiting, letting `join()` return. Always `Some` while
    /// the pool is alive; only `None` after/during `drop`.
    tx: Option<Sender<usize>>,
    shared: Arc<(Mutex<Shared>, Condvar)>,
    worker: Option<JoinHandle<()>>,
    n_layers: usize,
    /// Whole-layer reads use `O_DIRECT`. `false` from `new`; only the Qwen4 offload stage path sets it.
    direct_io: Arc<AtomicBool>,
    /// `set_direct_io` was called (the worker prints `[q4m_prefill] direct_io=<0|1>` once for such a pool).
    direct_io_set: Arc<AtomicBool>,
}

impl PrefillPrefetchPool {
    pub fn new(store_dir: PathBuf, n_layers: usize) -> Self {
        let shared = Arc::new((
            Mutex::new(Shared {
                ready: HashMap::new(),
                in_flight: std::collections::HashSet::new(),
                order: Vec::new(),
                shutdown: false,
            }),
            Condvar::new(),
        ));
        let (tx, rx): (Sender<usize>, Receiver<usize>) = mpsc::channel();

        let worker_shared = Arc::clone(&shared);
        let direct_io = Arc::new(AtomicBool::new(false));
        let direct_io_set = Arc::new(AtomicBool::new(false));
        let (w_direct, w_set) = (Arc::clone(&direct_io), Arc::clone(&direct_io_set));
        let worker = std::thread::spawn(move || {
            let mut logged = false;
            let (lock, cvar) = &*worker_shared;
            while let Ok(layer) = rx.recv() {
                {
                    let guard = lock.lock().unwrap();
                    if guard.shutdown {
                        break;
                    }
                }
                let direct = w_direct.load(Ordering::Relaxed);
                if !logged && w_set.load(Ordering::Relaxed) {
                    logged = true;
                    eprintln!("[q4m_prefill] direct_io={}", direct as u8);
                }
                let layer_soa = load_layer_soa(&store_dir, layer, direct);
                let mut guard = lock.lock().unwrap();
                if guard.shutdown {
                    break;
                }
                guard.in_flight.remove(&layer);
                match layer_soa {
                    Ok(soa) => {
                        // Double-buffer bound: evict the oldest resident
                        // entry (not the one just inserted) once a 3rd
                        // would otherwise become resident.
                        while guard.order.len() >= 2 {
                            let oldest = guard.order.remove(0);
                            guard.ready.remove(&oldest);
                        }
                        guard.ready.insert(layer, Arc::new(soa));
                        guard.order.push(layer);
                    }
                    Err(e) => {
                        eprintln!("[expert_prefill_pool] layer {layer} prefetch failed: {e}");
                    }
                }
                cvar.notify_all();
            }
        });

        Self { tx: Some(tx), shared, worker: Some(worker), n_layers, direct_io, direct_io_set }
    }

    /// Select `O_DIRECT` whole-layer reads for jobs the worker starts from now on.
    pub fn set_direct_io(&self, on: bool) {
        self.direct_io.store(on, Ordering::Relaxed);
        self.direct_io_set.store(true, Ordering::Relaxed);
    }

    pub fn direct_io(&self) -> bool {
        self.direct_io.load(Ordering::Relaxed)
    }

    /// Non-blocking: enqueue `layer` for background prefetch. No-op if out
    /// of range, already resident, or already in flight.
    pub fn request(&self, layer: usize) {
        if layer >= self.n_layers {
            return;
        }
        let (lock, _cvar) = &*self.shared;
        let mut guard = match lock.lock() {
            Ok(g) => g,
            // Poisoned: worker thread panicked while holding the lock.
            // There's no caller to fail here (`request` returns `()`), so
            // don't unwrap/panic — just skip the enqueue and return.
            Err(_) => return,
        };
        if guard.ready.contains_key(&layer) || guard.in_flight.contains(&layer) {
            return;
        }
        guard.in_flight.insert(layer);
        drop(guard);
        // `self.tx` is only `None` during/after `drop` — never observable
        // from a live `&self` call, so `unwrap` is safe here. The `send`
        // itself can still fail if the worker thread has already exited
        // (e.g. it panicked). `request` has no caller to fail (it returns
        // `()`), so the enqueue is simply dropped — no retry loop, no
        // panic; the subsequent `take(layer)` is what surfaces the fault as
        // an `Err`. What must NOT be dropped is the bookkeeping:
        if self.tx.as_ref().unwrap().send(layer).is_err() {
            // undo the `in_flight` marker, since a layer left marked in-flight
            // with no worker to clear it would make every later
            // `take(layer)` block on a condvar nobody will ever notify
            // (and every later `request(layer)` a silent no-op). Rolling it
            // back keeps `take`'s dead-worker detection reachable.
            if let Ok(mut g) = lock.lock() {
                g.in_flight.remove(&layer);
            }
        }
    }

    /// Blocks until `layer`'s SOA bytes are ready, then removes it from the
    /// resident set (so a caller can never observe a layer that's still
    /// being written — the worker only publishes under the same mutex
    /// `take` waits on).
    ///
    /// Concurrent-caller safety: if `layer` is neither resident nor
    /// in-flight (e.g. it was already consumed by a previous `take`, or this
    /// call raced ahead of the `request` that would have enqueued it), it is
    /// re-enqueued here before waiting — otherwise the condvar wait would
    /// never be woken and this call would hang forever. Only a single-
    /// threaded profiler called `take` when this function was first written
    /// (safe to assume `request` had already run); concurrent prefill call
    /// sites make that assumption unsafe.
    ///
    /// The re-enqueue is bounded by `MAX_TAKE_ENQUEUES`: the worker also
    /// clears `in_flight` *without publishing* when the disk read fails
    /// (`load_layer_soa` -> `Err`), so an unreadable/absent store record
    /// would otherwise turn this loop into an unbounded
    /// re-enqueue -> fail -> re-enqueue livelock, hammering the disk and
    /// flooding stderr forever instead of surfacing the fault. Legitimate
    /// re-enqueues (double-buffer eviction racing a waiter) need at most a
    /// couple of rounds, so the bound is generous.
    ///
    /// Returns `Err` (instead of panicking) when:
    /// - `layer` is out of range (`>= n_layers`) — the worker can never
    ///   publish it, so blocking would hang forever.
    /// - the store record is unreadable after `MAX_TAKE_ENQUEUES` retries
    ///   (see above).
    /// - the background worker thread has already exited (the enqueue
    ///   `send` failed) — waiting on the condvar would then hang forever
    ///   since a dead worker never publishes.
    /// - the shared mutex is poisoned (the worker panicked while holding
    ///   it) — treated the same as a dead worker.
    ///
    /// Residual (documented, not handled) hang window: if the worker dies
    /// *while* `layer` is already marked `in_flight` — i.e. it panicked
    /// between `in_flight.insert` and the publish, without poisoning the
    /// mutex — this call takes the `cvar.wait` branch and never issues the
    /// `send` that would detect the dead worker. `load_layer_soa` returns
    /// `Err` rather than panicking on every I/O fault, so reaching that
    /// window needs an abort-class panic (e.g. allocation failure) inside
    /// the read. Closing it would mean a timed `wait_timeout` poll, which
    /// is a deliberate non-goal here (a false timeout on a slow-but-healthy
    /// SSD read would be worse than the window it removes).
    pub fn take(&self, layer: usize) -> Result<Arc<PrefillLayerSoa>, anyhow::Error> {
        /// Max self-enqueues one `take` call will issue before declaring the
        /// store unreadable. See the doc comment above.
        const MAX_TAKE_ENQUEUES: usize = 8;
        let (lock, cvar) = &*self.shared;
        if layer >= self.n_layers {
            return Err(anyhow::anyhow!(
                "expert_prefill_pool: take({layer}) out of range (n_layers={}) — \
                 the worker can never publish it, so this would block forever",
                self.n_layers,
            ));
        }
        let mut guard = lock.lock().map_err(|_| poisoned_err())?;
        let mut enqueues = 0usize;
        loop {
            if let Some(entry) = guard.ready.remove(&layer) {
                guard.order.retain(|&l| l != layer);
                return Ok(entry);
            }
            if !guard.in_flight.contains(&layer) {
                if enqueues >= MAX_TAKE_ENQUEUES {
                    return Err(anyhow::anyhow!(
                        "expert_prefill_pool: layer {layer} failed to materialise after \
                         {MAX_TAKE_ENQUEUES} prefetch attempts — the SOA store record is \
                         unreadable (see the preceding \
                         '[expert_prefill_pool] layer {layer} prefetch failed' lines)",
                    ));
                }
                enqueues += 1;
                guard.in_flight.insert(layer);
                drop(guard);
                // `self.tx` is only `None` during/after `drop` — never
                // observable from a live `&self` call, so `unwrap` is safe.
                // A `send` failure here means the worker thread has already
                // exited — waiting on the condvar below would then hang
                // forever, so treat it the same as MAX_TAKE_ENQUEUES
                // exhaustion and fail immediately instead of proceeding.
                if self.tx.as_ref().unwrap().send(layer).is_err() {
                    // Undo the `in_flight` marker before bailing out — see
                    // `request`'s identical rollback: leaving it set would
                    // turn every later `take(layer)` into an un-notifiable
                    // condvar wait instead of this same fast failure.
                    if let Ok(mut g) = lock.lock() {
                        g.in_flight.remove(&layer);
                    }
                    return Err(anyhow::anyhow!(
                        "expert_prefill_pool: layer {layer} enqueue failed — \
                         background prefetch worker thread has exited"
                    ));
                }
                guard = lock.lock().map_err(|_| poisoned_err())?;
                continue;
            }
            guard = cvar.wait(guard).map_err(|_| poisoned_err())?;
        }
    }
}

impl Drop for PrefillPrefetchPool {
    fn drop(&mut self) {
        {
            let (lock, cvar) = &*self.shared;
            let mut guard = lock.lock().unwrap();
            guard.shutdown = true;
            cvar.notify_all();
        }
        // Drop the REAL sender (not a clone) to close the channel — this is
        // what unblocks the worker's `rx.recv()` when it's idle-waiting with
        // no pending messages, letting it observe `Err` and exit its loop.
        // A clone here would only bump+drop the sender refcount, leaving the
        // real sender (and thus the channel) open — the worker would then
        // block in `rx.recv()` forever and `h.join()` below would hang.
        self.tx.take();
        if let Some(h) = self.worker.take() {
            let _ = h.join();
        }
    }
}

// ---------------------------------------------------------------------------
// dGPU 3-tier prefill image assembly (task 10-08-dgpu-smoe-3tier, WP5).
//
// Builds the SAME `PrefillLayerSoa` image `load_layer_soa` reads from SSD, but
// sources each expert from tier 1 (VRAM slot, async D2H on the copy queue), tier 2
// (pinned host slot, CPU memcpy) or SSD (misses only). Image bytes are identical
// by construction: every source holds the expert's combined block
// `[gate|up|down|pad]`, and the image is a pure per-kind slice copy of it.
// ---------------------------------------------------------------------------

/// Max SSD-read blocks of one layer retained for insertion into the host tier
/// (bounds the transient scratch to ~RETAIN x S bytes on a cold layer).
const SSD_RETAIN_MAX: usize = 128;
/// VRAM experts copied per D2H batch (bounce buffer slots).
const BOUNCE_SLOTS: usize = 32;

fn align_up(x: usize, a: usize) -> usize {
    (x + a - 1) / a * a
}

/// Pure transform: copy expert `e`'s three planes out of its combined `block`
/// (`[gate|up|down|..]`, plane lengths `gate_len/up_len/down_len`) into the
/// per-kind concatenated image (expert `e` at `[e*len, (e+1)*len)`).
pub fn slot_to_layer_image(
    block: &[u8], gate_len: usize, up_len: usize, down_len: usize, e: usize, img: &mut PrefillLayerSoa,
) {
    let planes = gate_len + up_len + down_len;
    assert!(block.len() >= planes, "slot_to_layer_image: block {} B < planes {} B", block.len(), planes);
    img.gate[e * gate_len..(e + 1) * gate_len].copy_from_slice(&block[..gate_len]);
    img.up[e * up_len..(e + 1) * up_len].copy_from_slice(&block[gate_len..gate_len + up_len]);
    img.down[e * down_len..(e + 1) * down_len].copy_from_slice(&block[gate_len + up_len..planes]);
}

/// Copy primitives for the VRAM leg (real: copy-queue D2H into a pinned bounce
/// buffer + `raw_copy_queue_wait`; tests: plain memcpy).
pub struct TierImageIo<'a> {
    pub d2h: &'a mut dyn FnMut(*mut u8, *const u8, usize) -> Result<(), anyhow::Error>,
    pub wait: &'a mut dyn FnMut() -> Result<(), anyhow::Error>,
    /// `bounce_slots` blocks of `bounce_stride` bytes (>= gate+up+down).
    pub bounce: *mut u8,
    pub bounce_stride: usize,
    pub bounce_slots: usize,
}

/// Result of `assemble_layer_from_tiers`.
pub struct TierAssembly {
    pub soa: PrefillLayerSoa,
    /// `(expert_idx, block ptr)` of SSD-read experts retained for host-tier insertion;
    /// pointers into `ssd_scratch` (valid while `self` lives), each block >= slot_bytes.
    pub ssd_read: Vec<(usize, *const u8)>,
    #[allow(dead_code)]
    ssd_scratch: Vec<u8>,
    pub n_vram: usize,
    pub n_host: usize,
    pub n_ssd: usize,
}

/// Assemble `layer`'s prefill image from `sources` (one per expert). No locks held.
/// SAFETY contract: every `Vram`/`Host` pointer is a pinned (not evictable) slot of
/// `>= gate+up+down` readable bytes; `io.bounce` is a writable region of
/// `bounce_slots * bounce_stride` bytes.
pub fn assemble_layer_from_tiers(
    store_dir: &std::path::Path, layer: usize, n_experts: usize,
    sources: &[super::expert_host_pool::ExpertSource], slot_bytes: usize, io: &mut TierImageIo<'_>,
) -> Result<TierAssembly, anyhow::Error> {
    use super::expert_host_pool::ExpertSource;
    anyhow::ensure!(sources.len() == n_experts, "assemble: {} sources for {n_experts} experts", sources.len());
    let (mut f, hdr) = expert_ssd_store::open_combined(store_dir, layer)?;
    anyhow::ensure!(
        hdr.n_experts as usize == n_experts,
        "assemble: layer {layer} store has {} experts, expected {n_experts}", hdr.n_experts
    );
    let (gl, ul, dl) = (hdr.gate_record_len as usize, hdr.up_record_len as usize, hdr.down_record_len as usize);
    let planes = gl + ul + dl;
    let padded = hdr.padded_block_len as usize;
    anyhow::ensure!(planes <= padded, "assemble: layer {layer} planes {planes} > padded {padded}");
    anyhow::ensure!(io.bounce_stride >= planes && io.bounce_slots > 0, "assemble: bounce buffer too small");

    let prof = super::prefill_soa_arena::prefill_profile_enabled();
    let t_alloc = std::time::Instant::now();
    let mut soa = PrefillLayerSoa {
        gate: vec![0u8; n_experts * gl],
        up: vec![0u8; n_experts * ul],
        down: vec![0u8; n_experts * dl],
    };
    let (mut n_vram, mut n_host, mut n_ssd) = (0usize, 0usize, 0usize);
    for s in sources {
        match s {
            ExpertSource::Vram(_) => n_vram += 1,
            ExpertSource::Host(_) => n_host += 1,
            ExpertSource::Ssd => n_ssd += 1,
        }
    }

    let alloc_us = t_alloc.elapsed().as_micros();
    let t_host = std::time::Instant::now();
    // tier 2: pinned host slots, CPU memcpy
    for (e, s) in sources.iter().enumerate() {
        if let ExpertSource::Host(p) = s {
            // SAFETY: see fn contract.
            let block = unsafe { std::slice::from_raw_parts(*p, planes) };
            slot_to_layer_image(block, gl, ul, dl, e, &mut soa);
        }
    }

    let host_us = t_host.elapsed().as_micros();
    let t_ssd = std::time::Instant::now();
    // tier 3: SSD misses (sector-aligned scratch; first `retained` blocks are kept for insertion)
    let retained = n_ssd.min(SSD_RETAIN_MAX);
    let stride = align_up(padded.max(slot_bytes), 4096);
    let blocks = retained + usize::from(n_ssd > retained);
    let mut scratch = vec![0u8; blocks * stride + 4096];
    let base_off = (4096 - scratch.as_ptr() as usize % 4096) % 4096;
    let mut ssd_idx: Vec<usize> = Vec::with_capacity(retained);
    let mut j = 0usize;
    for (e, s) in sources.iter().enumerate() {
        if !matches!(s, ExpertSource::Ssd) {
            continue;
        }
        let blk = if j < retained { j } else { retained };
        let off = base_off + blk * stride;
        let dst = &mut scratch[off..off + stride];
        expert_ssd_store::read_expert_combined_into(&mut f, &hdr, e, 0..padded, dst)?;
        slot_to_layer_image(&dst[..planes], gl, ul, dl, e, &mut soa);
        if j < retained {
            ssd_idx.push(e);
        }
        j += 1;
    }
    let ssd_read: Vec<(usize, *const u8)> = ssd_idx
        .iter()
        .enumerate()
        .map(|(b, &e)| (e, unsafe { scratch.as_ptr().add(base_off + b * stride) }))
        .collect();

    let ssd_us = t_ssd.elapsed().as_micros();
    let (mut d2h_submit_us, mut d2h_wait_us, mut bounce_us) = (0u128, 0u128, 0u128);
    // tier 1: VRAM slots, async D2H in chunks through the bounce buffer
    let vram: Vec<(usize, *const u8)> = sources
        .iter()
        .enumerate()
        .filter_map(|(e, s)| if let ExpertSource::Vram(p) = s { Some((e, *p)) } else { None })
        .collect();
    for chunk in vram.chunks(io.bounce_slots) {
        let t = std::time::Instant::now();
        for (k, &(_, p)) in chunk.iter().enumerate() {
            // SAFETY: k < bounce_slots, bounce region is bounce_slots * stride bytes.
            (io.d2h)(unsafe { io.bounce.add(k * io.bounce_stride) }, p, planes)?;
        }
        d2h_submit_us += t.elapsed().as_micros();
        let t = std::time::Instant::now();
        (io.wait)()?;
        d2h_wait_us += t.elapsed().as_micros();
        let t = std::time::Instant::now();
        for (k, &(e, _)) in chunk.iter().enumerate() {
            let block = unsafe {
                std::slice::from_raw_parts(io.bounce.add(k * io.bounce_stride) as *const u8, planes)
            };
            slot_to_layer_image(block, gl, ul, dl, e, &mut soa);
        }
        bounce_us += t.elapsed().as_micros();
    }
    if prof {
        eprintln!(
            "[prefill-prof] stage=assemble layer={layer} vram={n_vram} host={n_host} ssd={n_ssd} image_alloc_us={alloc_us} \
             host_memcpy_us={host_us} ssd_us={ssd_us} d2h_submit_us={d2h_submit_us} d2h_wait_us={d2h_wait_us} bounce_memcpy_us={bounce_us} \
             image_bytes={}",
            soa.gate.len() + soa.up.len() + soa.down.len()
        );
    }

    Ok(TierAssembly { soa, ssd_read, ssd_scratch: scratch, n_vram, n_host, n_ssd })
}

/// Production wrapper: real copy-queue D2H into a process-wide pinned bounce buffer.
pub fn assemble_layer_from_tiers_gpu(
    store_dir: &std::path::Path, layer: usize, n_experts: usize,
    sources: &[super::expert_host_pool::ExpertSource], slot_bytes: usize,
) -> Result<TierAssembly, anyhow::Error> {
    use laiath_kernels::gpu::{raw_copy_queue_wait, raw_memcpy_d2h_copy_queue, HostBuffer};
    static BOUNCE: Mutex<Option<HostBuffer>> = Mutex::new(None);
    let (_f, hdr) = expert_ssd_store::open_combined(store_dir, layer)?;
    let planes = (hdr.gate_record_len + hdr.up_record_len + hdr.down_record_len) as usize;
    let stride = align_up(planes, 64);
    let need = stride * BOUNCE_SLOTS;
    let mut g = BOUNCE.lock().map_err(|_| anyhow::anyhow!("prefill bounce mutex poisoned"))?;
    if g.as_ref().map_or(true, |b| b.size() < need) {
        *g = None;
        *g = Some(HostBuffer::new(need).map_err(|e| anyhow::anyhow!("prefill bounce alloc {need} B failed: {e:?}"))?);
    }
    let bounce = g.as_ref().unwrap().as_mut_ptr();
    let mut d2h = |h: *mut u8, d: *const u8, n: usize| -> Result<(), anyhow::Error> {
        let rc = raw_memcpy_d2h_copy_queue(h, d, n);
        anyhow::ensure!(rc == 0, "prefill D2H copy failed (rc={rc})");
        Ok(())
    };
    let mut wait = || -> Result<(), anyhow::Error> {
        let rc = raw_copy_queue_wait();
        anyhow::ensure!(rc == 0, "prefill copy-queue wait failed (rc={rc})");
        Ok(())
    };
    let mut io = TierImageIo { d2h: &mut d2h, wait: &mut wait, bounce, bounce_stride: stride, bounce_slots: BOUNCE_SLOTS };
    assemble_layer_from_tiers(store_dir, layer, n_experts, sources, slot_bytes, &mut io)
}


#[cfg(test)]
mod tests {
    use super::*;
    use crate::model::expert_ssd_store::write_expert_record_file_for_test;

    fn synth_q4k_expert(seed: u8, n_blocks: usize) -> Vec<u8> {
        (0..n_blocks * 144).map(|i| seed.wrapping_add(i as u8)).collect()
    }

    fn make_layer_store(dir: &std::path::Path, layer: usize, n_experts: usize) -> Vec<Vec<Vec<u8>>> {
        let mut per_kind = Vec::new();
        // Each kind uses a distinct seed offset and block count so gate/up/down
        // planes are never byte-identical for the same expert -- a test that let
        // them collide would be blind to a permuted/mislabeled plane split in the
        // reader under test (the exact bug class the intra-block offset math in
        // read_layer_all_kinds_from_combined is at risk of).
        for (kind, kind_tag, n_blocks) in [
            (ExpertKind::Gate, 0u8, 2usize),
            (ExpertKind::Up, 97u8, 3usize),
            (ExpertKind::Down, 193u8, 4usize),
        ] {
            let experts: Vec<Vec<u8>> = (0..n_experts)
                .map(|i| synth_q4k_expert(((layer * 10 + i) as u8).wrapping_add(kind_tag), n_blocks))
                .collect();
            write_expert_record_file_for_test(dir, layer, kind, 12, &experts).unwrap();
            per_kind.push(experts);
        }
        per_kind
    }

    fn test_dir(name: &str) -> std::path::PathBuf {
        let dir = std::env::temp_dir().join(format!("essd_prefillpool_test_{}_{}", std::process::id(), name));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).unwrap();
        dir
    }

    /// WP-S1q6 RT-45: a pool from `new` reads buffered; `set_direct_io` flips the flag; a layer read through a
    /// `new` pool equals the buffered planes.
    #[laiath_test_macros::laiath_test(
        wl="ALL", suite="CI", tier="T1", status="active", needs_gpu="no",
        model="model-agnostic", feature="moe-ssd-offload", exe="none", api="none",
        judgment="deterministic-assert",
    )]
    #[test]
    fn new_pool_direct_io_off() {
        let dir = test_dir("direct_off");
        make_layer_store(&dir, 0, 4);
        expert_ssd_store::convert_layer_to_combined(&dir, 0).unwrap();
        let pool = PrefillPrefetchPool::new(dir.clone(), 1);
        assert!(!pool.direct_io());
        let expected = expert_ssd_store::read_layer_all_kinds_from_combined(&dir, 0, false).unwrap();
        pool.request(0);
        let got = pool.take(0).expect("take(0)");
        assert_eq!((got.gate.clone(), got.up.clone(), got.down.clone()), expected);
        pool.set_direct_io(true);
        assert!(pool.direct_io());
        pool.set_direct_io(false);
        assert!(!pool.direct_io());
    }

    #[laiath_test_macros::laiath_test(
        wl="ALL", suite="CI", tier="T2", status="active", needs_gpu="inference",
        model="model-agnostic", feature="moe-ssd-offload", exe="none", api="none",
        judgment="deterministic-assert",
    )]
    #[test]
    fn request_take_returns_correct_bytes() {
        let dir = test_dir("basic");
        make_layer_store(&dir, 0, 4);
        make_layer_store(&dir, 1, 4);

        let pool = PrefillPrefetchPool::new(dir.clone(), 4);
        pool.request(0);
        pool.request(1);

        let (_, expected_gate0) = expert_ssd_store::read_layer_soa_concat(&dir, 0, ExpertKind::Gate).unwrap();
        let layer0 = pool.take(0).expect("take(0) should succeed");
        assert_eq!(layer0.gate, expected_gate0);

        let (_, expected_down1) = expert_ssd_store::read_layer_soa_concat(&dir, 1, ExpertKind::Down).unwrap();
        let layer1 = pool.take(1).expect("take(1) should succeed");
        assert_eq!(layer1.down, expected_down1);

        let _ = std::fs::remove_dir_all(&dir);
    }

    #[laiath_test_macros::laiath_test(
        wl="ALL", suite="CI", tier="T2", status="active", needs_gpu="inference",
        model="model-agnostic", feature="moe-ssd-offload", exe="none", api="none",
        judgment="deterministic-assert",
    )]
    #[test]
    fn double_buffer_evicts_oldest_when_a_third_arrives() {
        let dir = test_dir("doublebuffer");
        for layer in 0..3 {
            make_layer_store(&dir, layer, 2);
        }

        let pool = PrefillPrefetchPool::new(dir.clone(), 3);
        // Fire all 3 requests before taking anything: the worker processes
        // them in order, so by the time layer 2 is inserted the double
        // buffer (capacity 2) must have evicted layer 0 (the oldest).
        pool.request(0);
        pool.request(1);
        pool.request(2);

        // Layers 1 and 2 must be the two still resident — deterministic
        // since they were requested (and thus processed) after layer 0.
        let (_, expected_gate2) = expert_ssd_store::read_layer_soa_concat(&dir, 2, ExpertKind::Gate).unwrap();
        let layer2 = pool.take(2).expect("take(2) should succeed");
        assert_eq!(layer2.gate, expected_gate2);

        let (_, expected_gate1) = expert_ssd_store::read_layer_soa_concat(&dir, 1, ExpertKind::Gate).unwrap();
        let layer1 = pool.take(1).expect("take(1) should succeed");
        assert_eq!(layer1.gate, expected_gate1);

        // Layer 0 was evicted before we ever called `take(0)` — re-request
        // it and confirm the pool re-fetches it correctly from disk.
        pool.request(0);
        let (_, expected_gate0) = expert_ssd_store::read_layer_soa_concat(&dir, 0, ExpertKind::Gate).unwrap();
        let layer0 = pool.take(0).expect("take(0) should succeed");
        assert_eq!(layer0.gate, expected_gate0);

        let _ = std::fs::remove_dir_all(&dir);
    }

    /// Deadline for the two `take`-liveness regression tests below. Without
    /// it a regression would HANG the test binary (an un-woken condvar wait
    /// never returns) and surface as an opaque CI timeout instead of a named
    /// failure. `JoinHandle` has no timed join in std, so the work runs on a
    /// spawned thread and completion is signalled over a channel; on timeout
    /// the thread is simply abandoned (the test binary is about to abort).
    const TAKE_DEADLINE: std::time::Duration = std::time::Duration::from_secs(30);

    fn run_with_deadline(what: &str, f: impl FnOnce() + Send + 'static) {
        let (done_tx, done_rx) = std::sync::mpsc::channel::<()>();
        std::thread::spawn(move || {
            f();
            let _ = done_tx.send(());
        });
        assert!(
            done_rx.recv_timeout(TAKE_DEADLINE).is_ok(),
            "{what}: did not complete within {TAKE_DEADLINE:?} -- `take` is deadlocked \
             (or panicked before signalling; check the captured stderr above)",
        );
    }

    /// Regression test for the `take` deadlock fix: a `take(layer)` call
    /// with NO prior `request(layer)` on that thread must not hang forever.
    /// Simulates a second concurrent caller racing ahead of (or arriving
    /// after) the `request` that would normally seed the layer.
    #[laiath_test_macros::laiath_test(
        wl="ALL", suite="CI", tier="T2", status="active", needs_gpu="inference",
        model="model-agnostic", feature="moe-ssd-offload", exe="none", api="none",
        judgment="deterministic-assert",
    )]
    #[test]
    fn take_without_prior_request_does_not_hang() {
        let dir = test_dir("take_no_request");
        make_layer_store(&dir, 0, 3);

        let (_, expected_gate0) =
            expert_ssd_store::read_layer_soa_concat(&dir, 0, ExpertKind::Gate).unwrap();
        let dir2 = dir.clone();
        run_with_deadline("take_without_prior_request", move || {
            let pool = PrefillPrefetchPool::new(dir2, 1);
            // No `pool.request(0)` call at all -- `take` alone must self-enqueue.
            let layer0 = pool.take(0).expect("take(0) should succeed");
            assert_eq!(layer0.gate, expected_gate0);
        });

        let _ = std::fs::remove_dir_all(&dir);
    }

    /// Two threads calling `take` for the same layer concurrently, with no
    /// `request` ever issued: both must complete (neither should hang), and
    /// both must observe correct bytes. This is the shape S1 makes reachable
    /// once prefill can request/take the same layer index from concurrent
    /// callers.
    #[laiath_test_macros::laiath_test(
        wl="ALL", suite="CI", tier="T2", status="active", needs_gpu="inference",
        model="model-agnostic", feature="moe-ssd-offload", exe="none", api="none",
        judgment="deterministic-assert",
    )]
    #[test]
    fn concurrent_take_same_layer_does_not_deadlock() {
        let dir = test_dir("concurrent_take");
        make_layer_store(&dir, 0, 3);

        let (_, expected_gate0) =
            expert_ssd_store::read_layer_soa_concat(&dir, 0, ExpertKind::Gate).unwrap();
        let dir2 = dir.clone();
        run_with_deadline("concurrent_take_same_layer", move || {
            let pool = std::sync::Arc::new(PrefillPrefetchPool::new(dir2, 1));
            let pool2 = std::sync::Arc::clone(&pool);
            let expected2 = expected_gate0.clone();
            let h = std::thread::spawn(move || {
                let layer0 = pool2.take(0).expect("take(0) should succeed");
                assert_eq!(layer0.gate, expected2);
            });

            let layer0 = pool.take(0).expect("take(0) should succeed");
            assert_eq!(layer0.gate, expected_gate0);
            assert!(h.join().is_ok(), "joined thread panicked");
        });

        let _ = std::fs::remove_dir_all(&dir);
    }

    /// Correctness gate for the Stage 1 single-pass combined-store reader:
    /// its three returned buffers must be BYTE-IDENTICAL to what the OLD
    /// 3-pass path (three separate `read_layer_soa_concat` calls, which
    /// dispatch to `read_layer_kind_from_combined` once a combined file
    /// exists) would have produced. Uses a mixed expert count across 3
    /// layers to catch any per-expert offset-arithmetic bug that a uniform
    /// count might hide, including the single-expert boundary (layer 2)
    /// where a stride bug is invisible because the stride is never applied.
    /// The final `PrefillPrefetchPool` round-trip covers the wiring in
    /// `load_layer_soa`'s `has_combined` branch, not just the reader itself.
    #[laiath_test_macros::laiath_test(
        wl="ALL", suite="CI", tier="T2", status="active", needs_gpu="inference",
        model="model-agnostic", feature="moe-ssd-offload", exe="none", api="none",
        judgment="deterministic-assert",
    )]
    #[test]
    fn read_layer_all_kinds_matches_old_three_pass_reader() {
        let dir = test_dir("all_kinds_combined");
        make_layer_store(&dir, 0, 5);
        make_layer_store(&dir, 1, 3);
        make_layer_store(&dir, 2, 1);

        for layer in 0..3 {
            expert_ssd_store::convert_layer_to_combined(&dir, layer).unwrap();
        }

        for layer in [0usize, 1, 2] {
            let (_, expected_gate) =
                expert_ssd_store::read_layer_soa_concat(&dir, layer, ExpertKind::Gate).unwrap();
            let (_, expected_up) =
                expert_ssd_store::read_layer_soa_concat(&dir, layer, ExpertKind::Up).unwrap();
            let (_, expected_down) =
                expert_ssd_store::read_layer_soa_concat(&dir, layer, ExpertKind::Down).unwrap();

            let (gate, up, down) =
                expert_ssd_store::read_layer_all_kinds_from_combined(&dir, layer, false).unwrap();
            assert_eq!(gate, expected_gate, "layer {layer} gate mismatch");
            assert_eq!(up, expected_up, "layer {layer} up mismatch");
            assert_eq!(down, expected_down, "layer {layer} down mismatch");

            // Same bytes when fetched through the pool (i.e. through
            // `load_layer_soa`'s combined-store branch), not just via a
            // direct reader call.
            let pool = PrefillPrefetchPool::new(dir.clone(), 3);
            pool.request(layer);
            let pooled = pool.take(layer).expect("take(layer) should succeed");
            assert_eq!(pooled.gate, expected_gate, "layer {layer} pooled gate mismatch");
            assert_eq!(pooled.up, expected_up, "layer {layer} pooled up mismatch");
            assert_eq!(pooled.down, expected_down, "layer {layer} pooled down mismatch");
        }

        let _ = std::fs::remove_dir_all(&dir);
    }

    #[laiath_test_macros::laiath_test(
        wl="ALL", suite="CI", tier="T2", status="active", needs_gpu="inference",
        model="model-agnostic", feature="moe-ssd-offload", exe="none", api="none",
        judgment="deterministic-assert",
    )]
    #[test]
    fn out_of_range_request_is_noop() {
        let dir = test_dir("oob");
        make_layer_store(&dir, 0, 2);
        let pool = PrefillPrefetchPool::new(dir.clone(), 1);
        pool.request(5); // out of range, must not panic or enqueue
        pool.request(0);
        let layer0 = pool.take(0).expect("take(0) should succeed");
        assert!(layer0.gate.len() > 0);
        let _ = std::fs::remove_dir_all(&dir);
    }

    /// Regression test for the `take` panic->Result fix: an unreadable
    /// store (empty/nonexistent dir, no record for the requested layer)
    /// must surface as `Err`, not hang or panic. Wrapped with the deadline
    /// harness so a regression back to the old livelock/hang shows up as a
    /// named test failure instead of an opaque CI timeout.
    #[laiath_test_macros::laiath_test(
        wl="ALL", suite="CI", tier="T2", status="active", needs_gpu="inference",
        model="model-agnostic", feature="moe-ssd-offload", exe="none", api="none",
        judgment="deterministic-assert",
    )]
    #[test]
    fn take_on_unreadable_store_returns_err_not_panic() {
        let dir = test_dir("unreadable_store");
        // Deliberately do NOT call `make_layer_store` -- the dir exists but
        // has no record for layer 0, so `load_layer_soa` will fail.
        let dir2 = dir.clone();
        run_with_deadline("take_on_unreadable_store_returns_err_not_panic", move || {
            let pool = PrefillPrefetchPool::new(dir2, 1);
            let result = pool.take(0);
            assert!(result.is_err(), "take(0) on an unreadable store must return Err, not hang/panic");
        });

        let _ = std::fs::remove_dir_all(&dir);
    }

    #[laiath_test_macros::laiath_test(
        wl="ALL", suite="CI", tier="T2", status="active", needs_gpu="inference",
        model="model-agnostic", feature="moe-ssd-offload", exe="none", api="none",
        judgment="deterministic-assert",
    )]
    #[test]
    fn take_out_of_range_returns_err() {
        let dir = test_dir("out_of_range_take");
        make_layer_store(&dir, 0, 2);
        let pool = PrefillPrefetchPool::new(dir.clone(), 1);
        let result = pool.take(5);
        assert!(result.is_err(), "take(5) with n_layers=1 must return Err, not panic");
        let _ = std::fs::remove_dir_all(&dir);
    }

    // ---- dGPU 3-tier prefill image (WP5) ----

    #[laiath_test_macros::laiath_test(
        wl="ALL", suite="CI", tier="T2", status="active", needs_gpu="inference",
        model="model-agnostic", feature="moe-ssd-offload", exe="none", api="none",
        judgment="deterministic-assert",
    )]
    #[test]
    fn expert_tiers_prefill_image_from_records() {
        let (gl, ul, dl, n) = (5usize, 7usize, 9usize, 4usize);
        let blocks: Vec<Vec<u8>> = (0..n)
            .map(|e| (0..32).map(|i| (e as u8).wrapping_mul(37).wrapping_add(i as u8 * 3 + 1)).collect())
            .collect();
        let mut img = PrefillLayerSoa { gate: vec![0; n * gl], up: vec![0; n * ul], down: vec![0; n * dl] };
        // out of order, to prove placement is by expert index
        for e in [2usize, 0, 3, 1] {
            slot_to_layer_image(&blocks[e], gl, ul, dl, e, &mut img);
        }
        for e in 0..n {
            assert_eq!(&img.gate[e * gl..(e + 1) * gl], &blocks[e][..gl], "gate e={e}");
            assert_eq!(&img.up[e * ul..(e + 1) * ul], &blocks[e][gl..gl + ul], "up e={e}");
            assert_eq!(&img.down[e * dl..(e + 1) * dl], &blocks[e][gl + ul..gl + ul + dl], "down e={e}");
        }
    }

    /// Whole padded block of `e`, sector-aligned copy kept alive in `keep` (mock VRAM / host slot).
    fn block_copy(dir: &std::path::Path, layer: usize, e: usize, keep: &mut Vec<Vec<u8>>) -> *const u8 {
        let (mut f, hdr) = expert_ssd_store::open_combined(dir, layer).unwrap();
        let n = hdr.padded_block_len as usize;
        let mut raw = vec![0u8; n + 4096];
        let off = (4096 - raw.as_ptr() as usize % 4096) % 4096;
        expert_ssd_store::read_expert_combined_into(&mut f, &hdr, e, 0..n, &mut raw[off..off + n]).unwrap();
        let p = unsafe { raw.as_ptr().add(off) };
        keep.push(raw);
        p
    }

    #[laiath_test_macros::laiath_test(
        wl="ALL", suite="CI", tier="T2", status="active", needs_gpu="inference",
        model="model-agnostic", feature="moe-ssd-offload", exe="none", api="none",
        judgment="deterministic-assert",
    )]
    #[test]
    fn expert_tiers_prefill_image_matches_store() {
        use crate::model::expert_host_pool::ExpertSource;
        let dir = test_dir("tiers_image");
        let n_experts = 8usize;
        for layer in 0..2 {
            make_layer_store(&dir, layer, n_experts);
            expert_ssd_store::convert_layer_to_combined(&dir, layer).unwrap();
        }
        for layer in 0..2usize {
            let want = load_layer_soa(&dir, layer, false).unwrap();
            let (_f, hdr) = expert_ssd_store::open_combined(&dir, layer).unwrap();
            let slot_bytes = hdr.padded_block_len as usize;
            let mut keep = Vec::new();
            // mix: e%3==0 -> mock VRAM, 1 -> host, 2 -> SSD
            let sources: Vec<ExpertSource> = (0..n_experts)
                .map(|e| match e % 3 {
                    0 => ExpertSource::Vram(block_copy(&dir, layer, e, &mut keep)),
                    1 => ExpertSource::Host(block_copy(&dir, layer, e, &mut keep)),
                    _ => ExpertSource::Ssd,
                })
                .collect();
            let mut bounce = vec![0u8; 3 * 4096];
            let mut d2h_calls = 0usize;
            let mut waits = 0usize;
            let mut d2h = |h: *mut u8, d: *const u8, n: usize| -> Result<(), anyhow::Error> {
                d2h_calls += 1;
                unsafe { std::ptr::copy_nonoverlapping(d, h, n) };
                Ok(())
            };
            let mut wait = || -> Result<(), anyhow::Error> {
                waits += 1;
                Ok(())
            };
            let mut io = TierImageIo {
                d2h: &mut d2h, wait: &mut wait, bounce: bounce.as_mut_ptr(),
                bounce_stride: 4096, bounce_slots: 2, // 3 vram experts / 2 slots -> 2 chunks
            };
            let asm = assemble_layer_from_tiers(&dir, layer, n_experts, &sources, slot_bytes, &mut io).unwrap();
            drop(io);
            assert_eq!((asm.n_vram, asm.n_host, asm.n_ssd), (3, 3, 2));
            assert_eq!(asm.soa.gate, want.gate, "layer {layer} gate");
            assert_eq!(asm.soa.up, want.up, "layer {layer} up");
            assert_eq!(asm.soa.down, want.down, "layer {layer} down");
            assert_eq!(d2h_calls, 3);
            assert_eq!(waits, 2);
            // retained SSD blocks are exactly the SSD experts, each holding that expert's block
            let ssd_ids: Vec<usize> = asm.ssd_read.iter().map(|&(e, _)| e).collect();
            assert_eq!(ssd_ids, vec![2, 5]);
            for &(e, p) in &asm.ssd_read {
                let got = unsafe { std::slice::from_raw_parts(p, slot_bytes) };
                let mut k = Vec::new();
                let exp = block_copy(&dir, layer, e, &mut k);
                assert_eq!(got, unsafe { std::slice::from_raw_parts(exp, slot_bytes) });
            }
        }
        let _ = std::fs::remove_dir_all(&dir);
    }
}

#[cfg(test)]
mod cov_tests {
    use super::*;
    use crate::model::expert_host_pool::ExpertSource;
    use crate::model::expert_ssd_store::write_expert_record_file_for_test;

    fn cov_synth(seed: u8, n_blocks: usize) -> Vec<u8> {
        (0..n_blocks * 144).map(|i| seed.wrapping_add(i as u8)).collect()
    }

    fn cov_store(dir: &std::path::Path, layer: usize, n_experts: usize) {
        for (kind, tag, n_blocks) in [
            (ExpertKind::Gate, 0u8, 2usize),
            (ExpertKind::Up, 97u8, 3usize),
            (ExpertKind::Down, 193u8, 4usize),
        ] {
            let experts: Vec<Vec<u8>> =
                (0..n_experts).map(|i| cov_synth(((layer * 10 + i) as u8).wrapping_add(tag), n_blocks)).collect();
            write_expert_record_file_for_test(dir, layer, kind, 12, &experts).unwrap();
        }
    }

    fn cov_dir(name: &str) -> std::path::PathBuf {
        let dir = std::env::temp_dir().join(format!("qpc_prefillpool_cov_{}_{}", std::process::id(), name));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).unwrap();
        dir
    }

    #[laiath_test_macros::laiath_test(
        wl="ALL", suite="Pre-Checkin,CI", tier="T1", status="active", needs_gpu="no",
        model="model-agnostic", feature="moe-ssd-offload", exe="none", api="none",
        judgment="deterministic-assert",
    )]
    #[test]
    fn pool_acquire_release_cycle() {
        assert_eq!(align_up(0, 64), 0);
        assert_eq!(align_up(1, 4096), 4096);
        assert_eq!(align_up(4096, 4096), 4096);
        assert_eq!(align_up(4097, 4096), 8192);
        assert!(poisoned_err().to_string().contains("poisoned"));

        let dir = cov_dir("cycle");
        for layer in 0..3 {
            cov_store(&dir, layer, 3);
        }
        expert_ssd_store::convert_layer_to_combined(&dir, 2).unwrap();

        // acquire (request/take) and release (take removes the entry); every plane equals the store reader
        let pool = PrefillPrefetchPool::new(dir.clone(), 3);
        pool.request(7); // out of range: no-op
        pool.request(0);
        pool.request(0); // already in flight or resident: no-op
        pool.request(2); // combined-store branch of load_layer_soa
        for layer in [0usize, 2] {
            let got = pool.take(layer).unwrap();
            for (kind, plane) in [(ExpertKind::Gate, &got.gate), (ExpertKind::Up, &got.up), (ExpertKind::Down, &got.down)] {
                let (_, want) = expert_ssd_store::read_layer_soa_concat(&dir, layer, kind).unwrap();
                assert_eq!(plane, &want, "layer {layer} {kind:?}");
            }
        }
        // released layer 0 is not resident: take re-enqueues itself and returns the same bytes again
        let again = pool.take(0).unwrap();
        let (_, want_gate0) = expert_ssd_store::read_layer_soa_concat(&dir, 0, ExpertKind::Gate).unwrap();
        assert_eq!(again.gate, want_gate0);
        assert!(pool.take(9).is_err());
        // double buffer: three requests in order, the oldest is evicted, a later take still delivers it
        pool.request(0);
        pool.request(1);
        pool.request(2);
        assert!(pool.take(2).is_ok());
        assert!(pool.take(1).is_ok());
        assert!(pool.take(0).is_ok());
        drop(pool); // Drop closes the channel and joins the worker

        // unreadable store: bounded retries end in Err
        let empty = cov_dir("cycle_empty");
        let bad = PrefillPrefetchPool::new(empty.clone(), 1);
        bad.request(0);
        assert!(bad.take(0).is_err());
        drop(bad);

        // assemble_layer_from_tiers error paths on the combined layer 2
        let (_f, hdr) = expert_ssd_store::open_combined(&dir, 2).unwrap();
        let slot_bytes = hdr.padded_block_len as usize;
        let mut bounce = vec![0u8; 4096];
        let mut keep = vec![0u8; 4096];
        let mut ok_d2h = |_h: *mut u8, _d: *const u8, _n: usize| -> Result<(), anyhow::Error> { Ok(()) };
        let mut ok_wait = || -> Result<(), anyhow::Error> { Ok(()) };
        {
            let mut io = TierImageIo { d2h: &mut ok_d2h, wait: &mut ok_wait, bounce: bounce.as_mut_ptr(), bounce_stride: 4096, bounce_slots: 2 };
            // source count differs from n_experts
            let r = assemble_layer_from_tiers(&dir, 2, 3, &[ExpertSource::Ssd], slot_bytes, &mut io);
            assert!(r.err().unwrap().to_string().contains("sources for"));
            // store has 3 experts, caller says 2
            let two = [ExpertSource::Ssd, ExpertSource::Ssd];
            let r = assemble_layer_from_tiers(&dir, 2, 2, &two, slot_bytes, &mut io);
            assert!(r.err().unwrap().to_string().contains("expected 2"));
            // no combined file for layer 1
            let three = [ExpertSource::Ssd, ExpertSource::Ssd, ExpertSource::Ssd];
            assert!(assemble_layer_from_tiers(&dir, 1, 3, &three, slot_bytes, &mut io).is_err());
        }
        {
            let mut io = TierImageIo { d2h: &mut ok_d2h, wait: &mut ok_wait, bounce: bounce.as_mut_ptr(), bounce_stride: 0, bounce_slots: 2 };
            let three = [ExpertSource::Ssd, ExpertSource::Ssd, ExpertSource::Ssd];
            let r = assemble_layer_from_tiers(&dir, 2, 3, &three, slot_bytes, &mut io);
            assert!(r.err().unwrap().to_string().contains("bounce buffer too small"));
        }
        let vram = [ExpertSource::Vram(keep.as_ptr()), ExpertSource::Ssd, ExpertSource::Host(keep.as_mut_ptr() as *const u8)];
        let mut bad_d2h = |_h: *mut u8, _d: *const u8, _n: usize| -> Result<(), anyhow::Error> { Err(anyhow::anyhow!("d2h boom")) };
        {
            let mut io = TierImageIo { d2h: &mut bad_d2h, wait: &mut ok_wait, bounce: bounce.as_mut_ptr(), bounce_stride: 4096, bounce_slots: 2 };
            let r = assemble_layer_from_tiers(&dir, 2, 3, &vram, slot_bytes, &mut io);
            assert!(r.err().unwrap().to_string().contains("d2h boom"));
        }
        let mut bad_wait = || -> Result<(), anyhow::Error> { Err(anyhow::anyhow!("wait boom")) };
        {
            let mut io = TierImageIo { d2h: &mut ok_d2h, wait: &mut bad_wait, bounce: bounce.as_mut_ptr(), bounce_stride: 4096, bounce_slots: 2 };
            let r = assemble_layer_from_tiers(&dir, 2, 3, &vram, slot_bytes, &mut io);
            assert!(r.err().unwrap().to_string().contains("wait boom"));
        }
        let _ = std::fs::remove_dir_all(&dir);
        let _ = std::fs::remove_dir_all(&empty);
    }
}

#[cfg(test)]
mod cov_tests_w2 {
    use super::*;

    fn w2_dir(name: &str) -> std::path::PathBuf {
        let dir = std::env::temp_dir().join(format!("qpc_prefillpool_w2_{}_{}", std::process::id(), name));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).unwrap();
        dir
    }

    // Poison the pool mutex from a scoped thread (panic while holding the guard).
    fn w2_poison(pool: &PrefillPrefetchPool) {
        let _ = std::thread::scope(|s| {
            s.spawn(|| {
                let _g = pool.shared.0.lock().unwrap();
                panic!("wp20b2 deliberate poison");
            })
            .join()
        });
        assert!(pool.shared.0.is_poisoned());
    }

    #[laiath_test_macros::laiath_test(
        wl="ALL", suite="Pre-Checkin,CI", tier="T1", status="active", needs_gpu="no",
        model="model-agnostic", feature="moe-ssd-offload", exe="none", api="none",
        judgment="deterministic-assert",
    )]
    #[test]
    fn wp20b2_take_on_poisoned_mutex_errors() {
        let dir = w2_dir("poison_take");
        let pool = PrefillPrefetchPool::new(dir.clone(), 2);
        w2_poison(&pool);
        // request on a poisoned mutex is a silent no-op
        pool.request(0);
        let e = pool.take(0).err().unwrap();
        assert!(e.to_string().contains("poisoned"), "got: {e}");
        // Drop unwraps the lock: clear the poison first
        pool.shared.0.clear_poison();
        drop(pool);
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[laiath_test_macros::laiath_test(
        wl="ALL", suite="Pre-Checkin,CI", tier="T1", status="active", needs_gpu="no",
        model="model-agnostic", feature="moe-ssd-offload", exe="none", api="none",
        judgment="deterministic-assert",
    )]
    #[test]
    fn wp20b2_take_condvar_wait_poisoned_errors() {
        let dir = w2_dir("poison_wait");
        let pool = PrefillPrefetchPool::new(dir.clone(), 2);
        // layer 0 is marked in flight with no worker job: take blocks on the condvar
        pool.shared.0.lock().unwrap().in_flight.insert(0);
        let r = std::thread::scope(|s| {
            let waiter = s.spawn(|| pool.take(0).err().map(|e| e.to_string()));
            // bounded: the poisoner runs once after 300 ms, then notifies
            std::thread::sleep(std::time::Duration::from_millis(300));
            w2_poison(&pool);
            pool.shared.1.notify_all();
            waiter.join().unwrap_or_else(|_| panic!("joined thread panicked"))
        });
        let msg = r.expect("take must return Err on a poisoned mutex");
        assert!(msg.contains("poisoned"), "got: {msg}");
        pool.shared.0.clear_poison();
        drop(pool);
        let _ = std::fs::remove_dir_all(&dir);
    }
}

#[cfg(test)]
mod cov_tests_w3 {
    // WP28g2 wave-3 coverage tests (plan 20.5, W3-MOD: the existing `cov_tests` and `cov_tests_w2` modules are left untouched).
    // RESIDUE expert_prefill_pool.rs new@87 shutdown re-check after the layer load: a race window between two lock acquisitions of the worker thread
    // RESIDUE expert_prefill_pool.rs assemble_layer_from_tiers@360 planes>padded and the profile print: a corrupt header and a OnceLock env global
    use super::*;
    use crate::model::expert_host_pool::ExpertSource;
    use crate::model::expert_ssd_store::write_expert_record_file_for_test;

    fn w3_dir(name: &str) -> std::path::PathBuf {
        let dir = std::env::temp_dir().join(format!("qpc_prefillpool_w3_{}_{}", std::process::id(), name));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).unwrap();
        dir
    }

    fn w3_store(dir: &std::path::Path, layer: usize, n_experts: usize) {
        for (kind, tag, n_blocks) in [
            (ExpertKind::Gate, 0u8, 2usize),
            (ExpertKind::Up, 97u8, 3usize),
            (ExpertKind::Down, 193u8, 4usize),
        ] {
            let experts: Vec<Vec<u8>> = (0..n_experts)
                .map(|i| {
                    let seed = ((layer * 10 + i) as u8).wrapping_add(tag);
                    (0..n_blocks * 144).map(|j| seed.wrapping_add(j as u8)).collect()
                })
                .collect();
            write_expert_record_file_for_test(dir, layer, kind, 12, &experts).unwrap();
        }
    }

    /// A pool whose worker has exited: `request` and `take` roll the in-flight marker back and `take` fails fast.
    #[laiath_test_macros::laiath_test(
        wl="ALL", suite="Pre-Checkin,CI", tier="T1", status="active", needs_gpu="no",
        model="model-agnostic", feature="moe-ssd-offload", exe="none", api="none",
        judgment="deterministic-assert",
    )]
    #[test]
    fn wp28g2_dead_worker_request_take_roll_back() {
        let dir = w3_dir("dead");
        let mut pool = PrefillPrefetchPool::new(dir.clone(), 2);
        // shutdown is set before the message is sent: the worker sees it on its first check and exits
        pool.shared.0.lock().unwrap().shutdown = true;
        assert!(pool.tx.as_ref().unwrap().send(0).is_ok(), "send failed: receiver dropped");
        assert!(pool.worker.take().unwrap().join().is_ok(), "joined thread panicked");
        pool.request(1);
        assert!(pool.shared.0.lock().unwrap().in_flight.is_empty(), "request rolled the marker back");
        let e = pool.take(0).err().expect("take on a dead worker must fail");
        assert!(e.to_string().contains("enqueue failed"), "got: {e}");
        assert!(pool.shared.0.lock().unwrap().in_flight.is_empty(), "take rolled the marker back");
        drop(pool);
        let _ = std::fs::remove_dir_all(&dir);
    }

    /// `assemble_layer_from_tiers`: more SSD misses than `SSD_RETAIN_MAX` (the overflow shares one scratch block), and a
    /// Vram/Host mix with one bounce slot (two D2H chunks); every image equals the per-kind store read.
    #[laiath_test_macros::laiath_test(
        wl="ALL", suite="Pre-Checkin,CI", tier="T1", status="active", needs_gpu="no",
        model="model-agnostic", feature="moe-ssd-offload", exe="none", api="none",
        judgment="deterministic-assert",
    )]
    #[test]
    fn wp28g2_assemble_retain_overflow_and_vram_chunks() {
        let dir = w3_dir("assemble");
        let n = SSD_RETAIN_MAX + 2;
        w3_store(&dir, 0, n);
        w3_store(&dir, 1, 3);
        expert_ssd_store::convert_layer_to_combined(&dir, 0).unwrap();
        expert_ssd_store::convert_layer_to_combined(&dir, 1).unwrap();
        let mut bounce = vec![0u8; 4096 * 2];
        let mut d2h = |h: *mut u8, d: *const u8, len: usize| -> Result<(), anyhow::Error> {
            // SAFETY: `d` is a live test block of >= len bytes, `h` a bounce slot of >= len bytes.
            unsafe { std::ptr::copy_nonoverlapping(d, h, len) };
            Ok(())
        };
        let mut wait = || -> Result<(), anyhow::Error> { Ok(()) };

        // layer 0: all SSD, 130 misses > 128 retained
        let (_f, hdr) = expert_ssd_store::open_combined(&dir, 0).unwrap();
        let slot_bytes = hdr.padded_block_len as usize;
        let sources = vec![ExpertSource::Ssd; n];
        let mut io = TierImageIo { d2h: &mut d2h, wait: &mut wait, bounce: bounce.as_mut_ptr(), bounce_stride: 4096, bounce_slots: 2 };
        let asm = assemble_layer_from_tiers(&dir, 0, n, &sources, slot_bytes, &mut io).unwrap();
        assert_eq!((asm.n_vram, asm.n_host, asm.n_ssd), (0, 0, n));
        assert_eq!(asm.ssd_read.len(), SSD_RETAIN_MAX);
        for (kind, plane) in [(ExpertKind::Gate, &asm.soa.gate), (ExpertKind::Up, &asm.soa.up), (ExpertKind::Down, &asm.soa.down)] {
            let (_, want) = expert_ssd_store::read_layer_soa_concat(&dir, 0, kind).unwrap();
            assert_eq!(plane, &want, "{kind:?}");
        }
        let gl = asm.soa.gate.len() / n;
        for &(e, p) in [asm.ssd_read[0], asm.ssd_read[SSD_RETAIN_MAX - 1]].iter() {
            assert!(e < SSD_RETAIN_MAX);
            // SAFETY: `p` points into the live `ssd_scratch` of `asm`, a block of >= slot_bytes bytes.
            let head = unsafe { std::slice::from_raw_parts(p, gl) };
            assert_eq!(head, &asm.soa.gate[e * gl..(e + 1) * gl], "retained block of expert {e}");
        }
        drop(asm);

        // layer 1: tier blocks equal the store's combined blocks; two Vram experts through one bounce slot
        let (_f1, hdr1) = expert_ssd_store::open_combined(&dir, 1).unwrap();
        let slot_bytes1 = hdr1.padded_block_len as usize;
        let planes: Vec<(ExpertKind, Vec<u8>)> = [ExpertKind::Gate, ExpertKind::Up, ExpertKind::Down]
            .into_iter()
            .map(|k| (k, expert_ssd_store::read_layer_soa_concat(&dir, 1, k).unwrap().1))
            .collect();
        let block = |e: usize| -> Vec<u8> {
            let mut b = Vec::new();
            for (_, pl) in &planes {
                let len = pl.len() / 3;
                b.extend_from_slice(&pl[e * len..(e + 1) * len]);
            }
            b
        };
        let blocks = [block(0), block(1), block(2)];
        let tiers = [
            ExpertSource::Vram(blocks[0].as_ptr()),
            ExpertSource::Host(blocks[1].as_ptr()),
            ExpertSource::Vram(blocks[2].as_ptr()),
        ];
        let mut io1 = TierImageIo { d2h: &mut d2h, wait: &mut wait, bounce: bounce.as_mut_ptr(), bounce_stride: 4096, bounce_slots: 1 };
        let asm1 = assemble_layer_from_tiers(&dir, 1, 3, &tiers, slot_bytes1, &mut io1).unwrap();
        assert_eq!((asm1.n_vram, asm1.n_host, asm1.n_ssd), (2, 1, 0));
        assert!(asm1.ssd_read.is_empty());
        for (kind, plane) in [(ExpertKind::Gate, &asm1.soa.gate), (ExpertKind::Up, &asm1.soa.up), (ExpertKind::Down, &asm1.soa.down)] {
            let want = &planes.iter().find(|(k, _)| *k == kind).unwrap().1;
            assert_eq!(plane, want, "{kind:?}");
        }
        drop(asm1);
        let _ = std::fs::remove_dir_all(&dir);
    }
}
