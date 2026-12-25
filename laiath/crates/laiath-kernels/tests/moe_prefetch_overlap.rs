// Copyright (C) 2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0

//! V12 (10-18 dgpu-prefetch, WP-Oc; plan §12.1, §12.5, §13.2-§13.4, §14.2-§14.3; DA-12, DA-13,
//! DA-17): overlap / stall / stress rows of the copy-engine prefetch worker against the
//! production FFI (`laiath_moe_prefetch_stage` / `_drain`), no server.
//!
//! Rows (one `[LAIATH] OVERLAP_BENCH row=...` line each, printed even when ok=0; the gated
//! fields are asserted after the print):
//!   neg        EU copy via the test flag on a decode-shaped stream: serialized iff the in-run no-copy twin
//!              (hk = 0) is clean, >= 2 delivered copies / token and (ratio - ratio_fixed) / delivered
//!              >= 0.002 (plan §15.3, §17.2 item 1 AMENDED)
//!   readback   production readback FFI: bytes, order, copy engine free (route eu) vs the
//!              LAIATH_READBACK_COPY_ENGINE=1 child (plan §15.2, WP-R)
//!   engine     production stage + worker + copy engine on the decode-shaped stream (plan §13.4)
//!   stall      HOLD_WORKER phases A / B (plan §13.3, §14.2)
//!   stress     >= 28 s of the production cross-thread mix under a GPU-free watchdog (§13.2)
//!   stress_neg the 10-10 pattern in a child process (reported only)
//!
//! Decode-shaped main stream: 39 layers x `STREAM_KPT` VRAM-streaming kernels per token (the
//! production AR decode count, see the constant) reading the production VRAM bytes per token
//! (`PROD_BYTES_PER_TOK`) at the AR token time, each token started by the production 12 B +
//! 8 KiB main-queue uploads, framed by two stamp kernels and ended by a 4-byte main-queue D2H +
//! host wait; on legs drain every 4 tokens. The baseline (off leg) is the same stream with no
//! stage call, no marker, no worker.
//!
//! No row submits a compute-queue command with a dependency on another queue (I12): the main
//! stream is main-queue kernels / copies only; tier copies use `g_copy_queue` and are host-waited.
//!
//! Needs a GPU (fails at `GpuDevice::init` otherwise, never self-skips). The neg, engine and
//! stress_neg rows are B70 / dGPU-only (V12 is a [B70] case): on an integrated (UMA) GPU they
//! print `row=<row> BLOCKED platform=igpu` and return (see `blocked_on_igpu`); the stall row's
//! main_ratio gate is too (`row=stall_ratio BLOCKED`, the rest of the row still gates);
//! `LAIATH_V12_FORCE_RUN=1` runs them on an iGPU anyway.
//! Run:
//!   cargo test --release --offline -p laiath-kernels --features sycl \
//!     --test moe_prefetch_overlap -- --test-threads=1 --nocapture

#![cfg(feature = "sycl")]
#![allow(clippy::too_many_arguments)]

use laiath_kernels::gpu::{
    prefetch_test, raw_copy_queue_wait_tiers, raw_free_tracked, raw_malloc_device_only, raw_memcpy_d2h,
    raw_memcpy_h2d, raw_memcpy_h2d_copy_queue_tiers, raw_moe_prefetch_drain, raw_moe_prefetch_init,
    raw_moe_prefetch_stage, raw_moe_prefetch_tier_engine, GpuDevice, HostBuffer, PlatformKind, PrefetchStage,
};
use std::io::Write;
use std::sync::atomic::{AtomicBool, AtomicU32, AtomicU64, Ordering};
use std::sync::Arc;
use std::time::{Duration, Instant};

// ---------------------------------------------------------------------------
// Constants (validation-testset.yaml V12 / DA-12 / DA-17; do not change)

/// Production AR decode main-queue commands per token: host trace (`LAIATH_TRACE_KERNELS=1`) of
/// the V30 AR on-leg config (`--no-mtp --max-concurrent 1 --max-ctx 10240 --ssd-moe-enable`,
/// `LAIATH_MOE_TABLE_PREFETCH=1`, perf-sweep 8K prompt, 64 generated tokens, B70, HEAD
/// 1779718a8): median per decode round 619 kernels + 15 memcpy = 634 (runtime calls excluded).
/// Log: `.laiath/tasks/10-18-dgpu-prefetch/research/WP-Oc-prod-kpt.log`.
const PROD_KPT: usize = 634;
/// That engine turned prefetch off at its first stage (rc -1, device plan until WP-H3b), so the
/// trace has no patch kernel: the stream adds one per MoE layer for the on-state count.
const PATCH_PER_TOK: usize = 39;
const STREAM_KPT: usize = PROD_KPT + PATCH_PER_TOK;
const LAYERS: usize = 39;
/// Expert record / ring slot (2.04 MB, plan §3.1).
const SLOT: usize = 2_039_808;
const P: usize = 4;
/// Staged layers per token (one host key each): 32 copies / token, one job per layer on layers
/// 0..32 (per-layer copy load ~0.1 ms of a ~0.31 ms AR layer, plan §12.2 / §14.2 timing).
const STAGED_LAYERS: usize = 32;
const MIN_COPIES_PER_TOK: usize = 26;
/// AR 8K token time (plan §12.2: 12.1 ms, 82.8 tps): the main stream is calibrated to it.
const TOKEN_MS_TARGET: f64 = 12.1;
/// VRAM bytes an AR decode token reads (model arithmetic, Qwen3.6-35B-A3B Q4_K_M: 8 routed
/// experts x 2.04 MB x 39 MoE layers = 637 MB + shared experts ~80 MB + attention / GDN
/// projections ~400 MB + Q6_K lm_head 248320 x 2048 ~417 MB ~= 1.55 GB, i.e. ~128 GB/s at
/// 12.1 ms). The main stream reads this much per token and fills the rest of the token time
/// with ALU work, so the copy engine sees decode-like VRAM pressure, not a saturated bus.
const PROD_BYTES_PER_TOK: f64 = 1.55e9;
const TOKENS: usize = 64;
const TRIALS: usize = 7;
const NEG_TRIALS: usize = 5;
const DRAIN_EVERY: usize = 4;
const RATIO_MAX: f64 = 1.03;
/// The stall row compares two ~2.2 s legs; on an iGPU (UMA, shared DRAM, no dedicated VRAM) their
/// run-to-run spread is about +-3% (seen 0.9987 to 1.0326 on the CI 130V box with the worker held), so
/// 1.03 flakes there. A blocked main would cost far more than 5%, so the row still bites.
const STALL_RATIO_MAX_IGPU: f64 = 1.05;
/// row=neg (plan §15.3, §17.2 item 1 AMENDED, DA-21): serialized iff the no-copy twin is clean (fixed_ok),
/// copies_done_per_tok >= NEG_MIN_DONE and (ratio - ratio_fixed) / copies_done_per_tok >= NEG_MIN_PER_COPY.
const NEG_MIN_DONE: f64 = 2.0;
const NEG_MIN_PER_COPY: f64 = 0.002;
/// In-run no-copy twin (hk = 0, same staging): its ratio must stay within this of the off leg.
const NEG_MAX_FIXED: f64 = 1.025;
const MIN_GBPS: f64 = 15.0;
const MIN_OVERLAP: f64 = 0.8;
const TIER_CONTENDED_MIN: usize = 10;
/// tier bound = tier_alone_p99 + 2 x P x 2.04 MB / 15 GB/s (plan §14.3).
const TIER_GBPS_FLOOR: f64 = 15.0;
const STALL_HOLD_S: f64 = 2.0;
/// Held / base leg trials of the stall row; its `main_ratio` is the median (odd count).
const STALL_TRIALS: usize = 3;
const STALL_MIN_KERNELS: usize = 2000;
const STAGE_US_MAX: f64 = 50.0;
const DRAIN_BOUND_MS: u64 = 1000;
const DRAIN_HELD_MAX_MS: f64 = 1100.0;
const STRESS_SECS: u64 = 30;
const STRESS_MIN_SECS: u64 = 28;
const STRESS_MIN_STAGES: u64 = 16_000;
const STRESS_MIN_PROD_LAUNCHES: u64 = 16_000;
const STRESS_MIN_WORKER_COPIES: u64 = 1_600;
const WATCHDOG_S: u64 = 10;
const NEG_CHILD_ENV: &str = "LAIATH_PF_STRESS_NEG";
const NEG_CHILD_TEST: &str = "v12_z_stress_neg_child";

/// Main-stream kernel: `prefetch_test::hash` over NT device ranges of `len` bytes (one
/// work-group of 256 per range), rotating over WINDOWS disjoint VRAM windows.
const NT: usize = 160;
const MAXLEN: usize = 128 * 1024;
const WINDOWS: usize = 24;

/// Prefetch world: E keys per layer table; keys 0..64 in pinned host memory, 64..128 in VRAM
/// (dropped by select).
const E: usize = 128;
const HOST_KEYS: usize = 64;
const N_USED: usize = 8;

// ---------------------------------------------------------------------------
// Helpers

struct Rng(u64);
impl Rng {
    fn new(seed: u64) -> Self { Rng(seed.wrapping_mul(0x9E37_79B9_7F4A_7C15) | 1) }
    fn next(&mut self) -> u64 {
        self.0 ^= self.0 >> 12;
        self.0 ^= self.0 << 25;
        self.0 ^= self.0 >> 27;
        self.0.wrapping_mul(0x2545_F491_4F6C_DD1D)
    }
    fn fill(&mut self, dst: &mut [u8]) {
        for c in dst.chunks_mut(8) {
            let v = self.next().to_le_bytes();
            c.copy_from_slice(&v[..c.len()]);
        }
    }
}

fn as_bytes<T: Copy>(v: &[T]) -> &[u8] {
    unsafe { std::slice::from_raw_parts(v.as_ptr() as *const u8, std::mem::size_of_val(v)) }
}
fn host_slice(h: &HostBuffer) -> &mut [u8] { unsafe { std::slice::from_raw_parts_mut(h.as_mut_ptr(), h.size()) } }

/// Device allocation; on a panic, drop quiesces the worker first (flags cleared, drain) so a
/// failing row never frees memory a stage still reads or writes.
struct Dev {
    p: *mut u8,
    n: usize,
}
impl Dev {
    fn new(n: usize) -> Self {
        let n = n.max(8);
        let p = raw_malloc_device_only(n);
        assert!(!p.is_null(), "raw_malloc_device_only({n})");
        Dev { p, n }
    }
    fn from<T: Copy>(v: &[T]) -> Self {
        let d = Dev::new(std::mem::size_of_val(v));
        let b = as_bytes(v);
        assert_eq!(raw_memcpy_h2d(d.p, b.as_ptr(), b.len()), 0, "h2d");
        d
    }
    fn zeroed(n: usize) -> Self { Dev::from(&vec![0u8; n.max(8)]) }
    fn bytes(&self) -> Vec<u8> {
        let mut v = vec![0u8; self.n];
        assert_eq!(raw_memcpy_d2h(v.as_mut_ptr(), self.p, self.n), 0, "d2h");
        v
    }
    fn u64s(&self) -> Vec<u64> { self.bytes().chunks_exact(8).map(|c| u64::from_le_bytes(c.try_into().unwrap())).collect() }
}
impl Drop for Dev {
    fn drop(&mut self) {
        if std::thread::panicking() {
            prefetch_test::set_flags(0);
            let _ = raw_moe_prefetch_drain();
        }
        raw_free_tracked(self.p, self.n);
    }
}

fn gpu_sync() -> i32 { unsafe { laiath_kernels::gpu::laiath_gpu_sync() } }

fn median(mut v: Vec<f64>) -> f64 {
    assert!(!v.is_empty());
    v.sort_by(|a, b| a.partial_cmp(b).unwrap());
    v[v.len() / 2]
}
/// Nearest-rank percentile (q in 0..=1).
fn pct(mut v: Vec<f64>, q: f64) -> f64 {
    assert!(!v.is_empty());
    v.sort_by(|a, b| a.partial_cmp(b).unwrap());
    let k = ((q * v.len() as f64).ceil() as usize).clamp(1, v.len());
    v[k - 1]
}

// ---------------------------------------------------------------------------
// Decode-shaped main stream

struct Main {
    _vram: Dev,
    ptrs: Vec<Dev>,
    out: Dev,
    len: u64,
    spin: u32,
    k: usize,
    kpt: usize,
    host4: Vec<u8>,
    up: Dev,
    up_src: Vec<u8>,
}
impl Main {
    fn new(kpt: usize) -> Main {
        assert!(kpt >= LAYERS, "kernels per token {kpt} < {LAYERS} layers");
        let vram = Dev::new(WINDOWS * NT * MAXLEN);
        let ptrs = (0..WINDOWS)
            .map(|w| Dev::from(&(0..NT).map(|i| vram.p as u64 + ((w * NT + i) * MAXLEN) as u64).collect::<Vec<u64>>()))
            .collect();
        Main { _vram: vram, ptrs, out: Dev::zeroed(NT * 8), len: 16 * 1024, spin: 0, k: 0, kpt, host4: vec![0u8; 4], up: Dev::new(8192 + 64), up_src: vec![7u8; 8192] }
    }
    fn kernel(&mut self) -> i32 {
        let w = &self.ptrs[self.k % WINDOWS];
        self.k += 1;
        prefetch_test::hash(w.p as *const u64, NT, &[self.len], self.spin, self.out.p as *mut u64)
    }
    /// Kernels of layer `l` (prod_kpt spread over 39 layers).
    fn per_layer(&self, l: usize) -> usize { self.kpt / LAYERS + usize::from(l < self.kpt % LAYERS) }
    /// Token-start main-queue uploads of the production decode (trace: 12 B + 8 KiB H2D).
    fn uploads(&mut self) -> i32 {
        let a = raw_memcpy_h2d(self.up.p, self.up_src.as_ptr(), 12);
        let b = raw_memcpy_h2d(unsafe { self.up.p.add(64) }, self.up_src.as_ptr(), 8192);
        a | b
    }
    /// Main-queue 4-byte D2H + host wait (the sampled-token readback).
    fn d2h_wait(&mut self) -> i32 { raw_memcpy_d2h(self.host4.as_mut_ptr(), self.out.p, 4) }
}

/// Ring, table, host records, predictions (one host key per job for engine / neg / stall;
/// four for stress).
struct Pf {
    host: HostBuffer,
    _slab: Dev,
    table: Dev,
    lo: u64,
    hi: u64,
    idx: Dev,
    wgt: Dev,
    tags: Dev,
    used: Dev,
    plan: HostBuffer,
    slots: Dev,
    pf: Dev,
    slot: usize,
    hk: usize,
}
impl Pf {
    fn new(slot: usize, hk: usize, seed: u64) -> Pf {
        assert!((0..=P).contains(&hk));
        let host = HostBuffer::new(HOST_KEYS * slot).expect("malloc_host records");
        Rng::new(seed).fill(host_slice(&host));
        let slab = Dev::new((E - HOST_KEYS) * 64);
        let (lo, hi) = (slab.p as u64, slab.p as u64 + ((E - HOST_KEYS) * 64) as u64);
        let table: Vec<u64> = (0..E)
            .map(|k| if k < HOST_KEYS { host.as_ptr() as u64 + (k * slot) as u64 } else { lo + ((k - HOST_KEYS) * 64) as u64 })
            .collect();
        // Two prediction variants (token parity) x LAYERS x N_USED: hk host keys then VRAM keys.
        let mut idx = Vec::new();
        let mut wgt = Vec::new();
        for v in 0..2 {
            for l in 0..LAYERS {
                for i in 0..N_USED {
                    if i < hk {
                        idx.push(((l * hk + i + v * 32) % HOST_KEYS) as i32);
                        wgt.push(1.0f32 - 0.1 * i as f32);
                    } else {
                        idx.push((HOST_KEYS + (l + i) % (E - HOST_KEYS)) as i32);
                        wgt.push(0.05f32);
                    }
                }
            }
        }
        let plan = HostBuffer::new(32 * P).expect("malloc_host plan mirror");
        host_slice(&plan).fill(0);
        Pf {
            host,
            _slab: slab,
            table: Dev::from(&table),
            lo,
            hi,
            idx: Dev::from(&idx),
            wgt: Dev::from(&wgt),
            tags: Dev::zeroed(16 * P),
            used: Dev::zeroed(8 * P),
            plan,
            slots: Dev::new(2 * P * slot),
            pf: Dev::zeroed(16),
            slot,
            hk,
        }
    }
    fn stage(&self, l: usize, v: usize, generation: u32) -> i32 {
        let off = (v * LAYERS + l) * N_USED;
        raw_moe_prefetch_stage(&PrefetchStage {
            table_layer: self.table.p as *const u64,
            pred_idx: unsafe { (self.idx.p as *const i32).add(off) },
            pred_wgt: unsafe { (self.wgt.p as *const f32).add(off) },
            n_tok: 1,
            n_used: N_USED,
            key_base: (l * E) as u32,
            vram_lo: self.lo,
            vram_hi: self.hi,
            tags: self.tags.p as *mut u64,
            used: self.used.p as *mut u32,
            plan: self.plan.as_mut_ptr() as *mut u64,
            slots: self.slots.p,
            slot_bytes: self.slot,
            p: P,
            parity: l % 2,
            generation,
            pf: self.pf.p as *mut u32,
            min_wgt: 0.0,
        })
    }
    /// After a drain: every READY slot holds its key's host record. (checked, bad)
    fn check_bytes(&self) -> (usize, usize) {
        let tags = self.tags.u64s();
        let slots = self.slots.bytes();
        let host = host_slice(&self.host);
        let (mut checked, mut bad) = (0, 0);
        for (j, &t) in tags.iter().enumerate() {
            if t & 1 == 0 {
                continue;
            }
            let e = (((t >> 1) & 0x7FFF_FFFF) as usize) % E;
            checked += 1;
            if e >= HOST_KEYS || slots[j * self.slot..(j + 1) * self.slot] != host[e * self.slot..(e + 1) * self.slot] {
                bad += 1;
            }
        }
        (checked, bad)
    }
}

/// Host-waited tier copy on `g_copy_queue` (2.04 MB pinned host -> VRAM).
struct Tier {
    src: HostBuffer,
    dst: Dev,
}
impl Tier {
    fn new() -> Tier {
        let src = HostBuffer::new(SLOT).expect("malloc_host tier src");
        host_slice(&src).fill(0x3C);
        Tier { src, dst: Dev::new(SLOT) }
    }
    /// Submit + host wait; returns the waited time in us, or None on an FFI error.
    fn copy_wait_us(&self) -> Option<f64> {
        let t = Instant::now();
        if raw_memcpy_h2d_copy_queue_tiers(self.dst.p, self.src.as_ptr(), SLOT) != 0 || raw_copy_queue_wait_tiers() != 0 {
            return None;
        }
        Some(t.elapsed().as_secs_f64() * 1e6)
    }
}

#[derive(Clone, Copy, PartialEq, Eq)]
enum Side {
    Off,
    On,
}

#[derive(Default)]
struct LegOut {
    ms: f64,
    stage_us: Vec<f64>,
    rc0: u64,
    rc1: u64,
    rc_err: u64,
    drain_err: u64,
    ffi_err: u64,
    tier: Vec<(f64, bool)>,
}

/// One leg of `tokens` decode-shaped tokens. On legs stage layers 0..stage_layers (after the
/// layer's first kernel, as the router), drain every `drain_every` tokens (0 = never). With
/// `tier`, one host-waited tier copy per token after the token is enqueued (on legs: submitted
/// once the worker has a copy in flight, polled <= 3 ms; `contended` = in flight at submit).
fn run_leg(
    m: &mut Main, pf: Option<&Pf>, side: Side, tokens: usize, stage_layers: usize, drain_every: usize,
    tier: Option<&Tier>, gen0: u32,
) -> LegOut {
    let mut o = LegOut::default();
    let t0 = Instant::now();
    for t in 0..tokens {
        let generation = gen0.wrapping_add(t as u32).max(1);
        if m.uploads() != 0 {
            o.ffi_err += 1;
        }
        if prefetch_test::stamp() != 0 {
            o.ffi_err += 1;
        }
        for l in 0..LAYERS {
            if m.kernel() != 0 {
                o.ffi_err += 1;
            }
            if side == Side::On && l < stage_layers {
                let pf = pf.expect("on leg needs a prefetch world");
                let ts = Instant::now();
                let rc = pf.stage(l, t % 2, generation);
                o.stage_us.push(ts.elapsed().as_secs_f64() * 1e6);
                match rc {
                    0 => o.rc0 += 1,
                    1 => o.rc1 += 1,
                    _ => o.rc_err += 1,
                }
            }
            for _ in 1..m.per_layer(l) {
                if m.kernel() != 0 {
                    o.ffi_err += 1;
                }
            }
        }
        if prefetch_test::stamp() != 0 {
            o.ffi_err += 1;
        }
        if let Some(tc) = tier {
            let mut contended = false;
            if side == Side::On {
                let tw = Instant::now();
                while tw.elapsed() < Duration::from_millis(3) {
                    if prefetch_test::copy_busy() == Some(true) {
                        break;
                    }
                    std::hint::spin_loop();
                }
                contended = prefetch_test::copy_busy() == Some(true);
            }
            match tc.copy_wait_us() {
                Some(us) => o.tier.push((us, contended)),
                None => o.ffi_err += 1,
            }
        }
        if m.d2h_wait() != 0 {
            o.ffi_err += 1;
        }
        if side == Side::On && drain_every > 0 && (t + 1) % drain_every == 0 && raw_moe_prefetch_drain() != 0 {
            o.drain_err += 1;
        }
    }
    o.ms = t0.elapsed().as_secs_f64() * 1e3;
    o
}

/// Production-shaped main stream: each token reads ~PROD_BYTES_PER_TOK of VRAM (kernel length)
/// and takes ~TOKEN_MS_TARGET (the remainder filled with per-work-item ALU spin, no memory
/// traffic). Returns the off-leg token time (ms).
fn calibrate(m: &mut Main) -> f64 {
    fn measure(m: &mut Main, spin: u32) -> f64 {
        m.spin = spin;
        median((0..3).map(|_| run_leg(m, None, Side::Off, 6, 0, 0, None, 1).ms / 6.0).collect())
    }
    m.len = (((PROD_BYTES_PER_TOK / m.kpt as f64 / NT as f64) as u64 / 256) * 256).clamp(256, MAXLEN as u64);
    measure(m, 0); // warm-up
    let t0 = measure(m, 0);
    let (s1, s2) = (256u32, 4096u32);
    let mut spin = 0u32;
    let mut t = t0;
    if t0 < TOKEN_MS_TARGET {
        let (t1, t2) = (measure(m, s1), measure(m, s2));
        let slope = ((t2 - t1) / (s2 - s1) as f64).max(1e-9);
        spin = (s1 as f64 + (TOKEN_MS_TARGET - t1) / slope).clamp(0.0, 1e7) as u32;
        t = measure(m, spin);
    }
    let _ = prefetch_test::times(1, 1 << 20); // drop the calibration stamps
    let bytes = (m.kpt as u64 * NT as u64 * m.len) as f64;
    eprintln!(
        "[v12] calibrate kpt={} len={} bytes_per_tok={:.0}MB spin0_ms={t0:.2} spin={spin} token_ms={t:.2} target={TOKEN_MS_TARGET} main_vram_gbps={:.0}",
        m.kpt,
        m.len,
        bytes / 1e6,
        bytes / (t * 1e6)
    );
    t
}

/// Stamps of a leg: per token (begin, end) kernels -> device windows [begin.start, end.end].
fn windows(stamps: &[(u64, u64)]) -> Vec<(u64, u64)> {
    let mut w: Vec<(u64, u64)> = stamps.chunks_exact(2).map(|c| (c[0].0, c[1].1)).collect();
    w.sort();
    let mut u: Vec<(u64, u64)> = Vec::new();
    for (s, e) in w {
        match u.last_mut() {
            Some(last) if s <= last.1 => last.1 = last.1.max(e),
            _ => u.push((s, e)),
        }
    }
    u
}
/// (copy time inside the windows, total copy time) in ns.
fn overlap_ns(copies: &[(u64, u64)], win: &[(u64, u64)]) -> (u64, u64) {
    let (mut inside, mut total) = (0u64, 0u64);
    for &(s, e) in copies {
        total += e.saturating_sub(s);
        for &(ws, we) in win {
            let (a, b) = (s.max(ws), e.min(we));
            if b > a {
                inside += b - a;
            }
        }
    }
    (inside, total)
}

fn stats_delta(a: &prefetch_test::Stats, b: &prefetch_test::Stats) -> prefetch_test::Stats {
    prefetch_test::Stats {
        queued: b.queued - a.queued,
        skipped: b.skipped - a.skipped,
        done: b.done - a.done,
        discarded: b.discarded - a.discarded,
        copies: b.copies - a.copies,
        copy_bytes: b.copy_bytes - a.copy_bytes,
        publishes: b.publishes - a.publishes,
        latch: b.latch,
        in_fifo: b.in_fifo,
        worker_started: b.worker_started,
        shed: b.shed - a.shed,
    }
}

fn print_line(s: &str) {
    let mut e = std::io::stderr().lock();
    let _ = writeln!(e, "{s}");
    let _ = e.flush();
}

// ---------------------------------------------------------------------------
// Rows

/// row=neg: the test-only EU copy (side compute queue) on the same stream serializes with it.
/// Its side-queue publish is starved while main is busy (WP-Oa design doc §9), so only the main
/// slowdown is gated.
#[laiath_test_macros::laiath_test(
    wl="ALL", suite="CI", tier="T2", status="active", needs_gpu="inference",
    model="model-agnostic", feature="dgpu-moe-3tier", exe="none", api="none",
    judgment="deterministic-assert",
)]
#[test]
fn v12_a_neg_eu_copy() {
    let gpu = GpuDevice::init_profiled().expect("GPU init");
    if blocked_on_igpu(&gpu, "neg", "UMA: run-to-run spread of the 1-4% serialization signal (no-copy twin 1.009-1.039, per_copy 0.0023-0.0048 vs 0.002) cannot tell serialization") {
        return;
    }
    let mut m = Main::new(STREAM_KPT);
    calibrate(&mut m);
    let pf = Pf::new(SLOT, 1, 0x5EED_0001);
    // No-copy twin: same staging path, zero host keys (VRAM keys only), so it issues no EU copy.
    let pf0 = Pf::new(SLOT, 0, 0x5EED_0002);
    prefetch_test::set_flags(prefetch_test::EU_COPY);
    let _ = run_leg(&mut m, Some(&pf), Side::On, 8, STAGED_LAYERS, DRAIN_EVERY, None, 1);
    let _ = run_leg(&mut m, Some(&pf0), Side::On, 8, STAGED_LAYERS, DRAIN_EVERY, None, 1);
    let _ = run_leg(&mut m, None, Side::Off, 8, 0, 0, None, 1);
    let (mut offs, mut ons, mut fixeds, mut ratios, mut ratios_fixed) =
        (Vec::new(), Vec::new(), Vec::new(), Vec::new(), Vec::new());
    let mut errs = 0u64;
    // Separate stats deltas for the On legs and the Fixed (twin) legs.
    let (mut d_on, mut d_fix) = (prefetch_test::Stats::default(), prefetch_test::Stats::default());
    // 0 = Off, 1 = On, 2 = Fixed; rotated by trial.
    let orders: [[u8; 3]; 3] = [[0, 1, 2], [1, 2, 0], [2, 0, 1]];
    for trial in 0..NEG_TRIALS {
        let (mut off, mut on, mut fixed) = (0.0, 0.0, 0.0);
        for leg in orders[trial % 3] {
            let (w, side) = match leg {
                0 => (None, Side::Off),
                1 => (Some(&pf), Side::On),
                _ => (Some(&pf0), Side::On),
            };
            let s0 = prefetch_test::stats();
            let o = run_leg(&mut m, w, side, TOKENS, STAGED_LAYERS, DRAIN_EVERY, None, 1000 + trial as u32 * 100);
            let d = stats_delta(&s0, &prefetch_test::stats());
            errs += o.rc_err + o.ffi_err + o.drain_err;
            let acc = match leg {
                1 => Some((&mut d_on, &mut on)),
                2 => Some((&mut d_fix, &mut fixed)),
                _ => None,
            };
            match acc {
                Some((a, ms)) => {
                    a.queued += d.queued;
                    a.skipped += d.skipped;
                    a.done += d.done;
                    a.discarded += d.discarded;
                    a.copies += d.copies;
                    a.shed += d.shed;
                    *ms = o.ms;
                }
                None => off = o.ms,
            }
        }
        eprintln!("[v12 neg] trial={trial} off_ms={off:.1} on_ms={on:.1} fixed_ms={fixed:.1} ratio={:.4} ratio_fixed={:.4}", on / off, fixed / off);
        offs.push(off);
        ons.push(on);
        fixeds.push(fixed);
        ratios.push(on / off);
        ratios_fixed.push(fixed / off);
    }
    prefetch_test::set_flags(0);
    assert_eq!(raw_moe_prefetch_drain(), 0, "neg: final drain");
    let _ = prefetch_test::times(1, 1 << 20);
    let (ratio, ratio_fixed) = (median(ratios), median(ratios_fixed));
    let d = &d_on;
    // EU copies actually issued (one host key per processed job, hk = 1): the worker sheds what
    // it cannot reach, so the rule is normalized by the delivered copies (plan §15.3, DA-21).
    let eu_done_per_tok = (d.done - d.shed - d.discarded) as f64 * pf.hk as f64 / (NEG_TRIALS * TOKENS) as f64;
    let fixed_ok = d_fix.copies == 0 && d_fix.done >= 1 && ratio_fixed <= NEG_MAX_FIXED;
    let per_copy = if eu_done_per_tok > 0.0 { (ratio - ratio_fixed) / eu_done_per_tok } else { 0.0 };
    let serialized = fixed_ok && eu_done_per_tok >= NEG_MIN_DONE && per_copy >= NEG_MIN_PER_COPY;
    eprintln!(
        "[v12 neg] jobs queued={} skipped={} shed={} done={} discarded={} eu_copies_done_per_tok={eu_done_per_tok:.2} fixed_done={} fixed_copies={} errors={errs}",
        d.queued, d.skipped, d.shed, d.done, d.discarded, d_fix.done, d_fix.copies
    );
    print_line(&format!(
        "[LAIATH] OVERLAP_BENCH row=neg mech=eu_copy copies_per_tok={} copies_done_per_tok={eu_done_per_tok:.2} main_alone_ms={:.2} main_with_side_ms={:.2} main_fixed_ms={:.2} ratio={ratio:.4} ratio_fixed={ratio_fixed:.4} fixed_copies={} fixed_done={} max_fixed={NEG_MAX_FIXED} fixed_ok={} min_done={NEG_MIN_DONE} per_copy={per_copy:.5} min_per_copy={NEG_MIN_PER_COPY} serialized={}",
        STAGED_LAYERS * pf.hk,
        median(offs),
        median(ons),
        median(fixeds),
        d_fix.copies,
        d_fix.done,
        fixed_ok as u32,
        serialized as u32
    ));
    assert_eq!(errs, 0, "neg: stage / drain / FFI errors");
    assert!(
        serialized,
        "neg: fixed_ok {fixed_ok} (ratio_fixed {ratio_fixed:.4}, max {NEG_MAX_FIXED}, fixed_copies {}, fixed_done {}), ratio {ratio:.4}, copies_done_per_tok {eu_done_per_tok:.2} (min {NEG_MIN_DONE}), per_copy {per_copy:.5} (min {NEG_MIN_PER_COPY}): the row cannot tell serialization",
        d_fix.copies, d_fix.done
    );
    drop(pf);
    drop(pf0);
    drop(m);
    gpu.sync();
    eprintln!("GPU_RAN=v12_a_neg_eu_copy");
}

// ---------------------------------------------------------------------------
// row=readback (plan §15.2, DA-20): the production readback FFI (`raw_memcpy_d2h`) routes small
// readbacks through a main-queue copy kernel (route eu), so the copy engine stays free while the
// readback waits on the main stream; `LAIATH_READBACK_COPY_ENGINE=1` (re-exec'd child) is the
// memcpy-route control.

const RB_MAX: usize = 65536;
const RB_ORDERED_ITERS: usize = 3_000;
/// Main-queue spin kernel of the copy-engine probe (the readback waits behind it).
const RB_SPIN_MS: f64 = 40.0;
/// The probe releases the held worker this long after this thread entered the readback FFI.
const RB_RELEASE_MS: u64 = 2;
const RB_CHILD_ENV: &str = "LAIATH_V12_READBACK_CHILD";
const RB_CHILD_TEST: &str = "v12_y_readback_child";
const RB_ROUTE_ENV: &str = "LAIATH_READBACK_COPY_ENGINE";
const RB_CHILD_SECS: u64 = 120;

/// Main-queue `prefetch_test::hash` of one 4 KiB range after `spin`; output = one u64.
struct SpinK {
    _data: Dev,
    ptr_a: Dev,
    ptr_null: Dev,
    out: Dev,
}
impl SpinK {
    fn new() -> SpinK {
        let mut v = vec![0u8; 4096];
        Rng::new(0x5EED_00B0).fill(&mut v);
        let data = Dev::from(&v);
        let ptr_a = Dev::from(&vec![data.p as u64]);
        SpinK { _data: data, ptr_a, ptr_null: Dev::from(&vec![0u64]), out: Dev::zeroed(8) }
    }
    /// `null`: the kernel writes 0 (null pointer) instead of the range hash.
    fn launch(&self, spin: u32, null: bool) -> i32 {
        let p = if null { &self.ptr_null } else { &self.ptr_a };
        prefetch_test::hash(p.p as *const u64, 1, &[4096], spin, self.out.p as *mut u64)
    }
    /// Spin count whose kernel takes >= `ms` (host wall incl. a sync), and that time.
    fn calibrate(&self, ms: f64) -> (u32, f64) {
        let mut spin: u64 = 1 << 12;
        // Warm-up (not timed): a cold first launch (JIT, module load) can alone exceed `ms`.
        assert_eq!(self.launch(spin as u32, false), 0, "spin kernel warm-up");
        assert_eq!(gpu_sync(), 0);
        loop {
            let t = Instant::now();
            assert_eq!(self.launch(spin as u32, false), 0, "spin kernel");
            assert_eq!(gpu_sync(), 0);
            let took = t.elapsed().as_secs_f64() * 1e3;
            if took >= ms || spin >= u32::MAX as u64 / 4 {
                return (spin as u32, took);
            }
            let f = (ms * 1.2 / took.max(1e-3)).clamp(2.0, 64.0);
            spin = ((spin as f64 * f) as u64).min(u32::MAX as u64 / 4);
        }
    }
}

/// B70 / dGPU-only rows: true (row BLOCKED, prints why) on an integrated (UMA) GPU, unless
/// FORCE_RUN_ENV=1 (the row then runs and gates as on a dGPU).
/// Unblock: drop this gate once a B70 / dGPU node exists in CI.
const FORCE_RUN_ENV: &str = "LAIATH_V12_FORCE_RUN";
fn blocked_on_igpu(gpu: &GpuDevice, row: &str, why: &str) -> bool {
    if gpu.platform_kind() != PlatformKind::IntegratedUMA {
        return false;
    }
    if std::env::var(FORCE_RUN_ENV).as_deref() == Ok("1") {
        print_line(&format!("[LAIATH] OVERLAP_BENCH row={row} FORCE_RUN platform=igpu ({FORCE_RUN_ENV}=1)"));
        return false;
    }
    print_line(&format!(
        "[LAIATH] OVERLAP_BENCH row={row} BLOCKED platform=igpu reason=\"{why}\" unblock=\"re-enable when a B70/dGPU node exists in CI\""
    ));
    true
}

fn read_u64(p: *const u8) -> Option<u64> {
    let mut b = [0u8; 8];
    (raw_memcpy_d2h(b.as_mut_ptr(), p, 8) == 0).then(|| u64::from_le_bytes(b))
}

/// Copy-engine probe: main queue = stamp, ~RB_SPIN_MS spin kernel, stamp, then the production
/// readback of the spin kernel's output on this thread. One prefetch stage job (one 2.04 MB
/// copy-engine slot copy) is queued before the spin with the worker held; a helper thread (no
/// GPU call: a test flag store only) releases the worker RB_RELEASE_MS after this thread entered
/// the readback FFI, so every copy-engine command of the job is submitted after the readback.
/// bcs_free = the readback returned the kernel's value (`expect`, the range hash; the output
/// holds 0 before) and the job's slot copy ended (device timestamp) before the second stamp
/// started (= after the spin kernel ended).
fn bcs_free_probe(sk: &SpinK, spin: u32, expect: u64) -> (bool, String) {
    if raw_moe_prefetch_init() != 0 {
        return (false, "prefetch_init_failed".into());
    }
    assert_eq!(sk.launch(0, true), 0, "readback probe: clear the output");
    let pf = Pf::new(SLOT, 1, 0x5EED_00B1);
    // Worker started and idle; recorder empty.
    let _ = pf.stage(1, 1, 1);
    assert_eq!(raw_moe_prefetch_drain(), 0, "readback probe: warm-up drain");
    assert_eq!(gpu_sync(), 0);
    let _ = prefetch_test::times(0, 1 << 20);
    let _ = prefetch_test::times(1, 1 << 20);
    prefetch_test::set_flags(prefetch_test::HOLD_WORKER | prefetch_test::RECORD);
    let stage_rc = pf.stage(0, 0, 2);
    let k_rc = prefetch_test::stamp() | sk.launch(spin, false) | prefetch_test::stamp();
    let entered = Arc::new(AtomicBool::new(false));
    let releaser = {
        let entered = entered.clone();
        std::thread::spawn(move || {
            while !entered.load(Ordering::Acquire) {
                std::thread::yield_now();
            }
            std::thread::sleep(Duration::from_millis(RB_RELEASE_MS));
            prefetch_test::set_flags(prefetch_test::RECORD);
        })
    };
    let tr = Instant::now();
    entered.store(true, Ordering::Release);
    let mut b = [0xFFu8; 8];
    let rb_rc = raw_memcpy_d2h(b.as_mut_ptr(), sk.out.p, 8);
    let rb_ms = tr.elapsed().as_secs_f64() * 1e3;
    let _ = releaser.join();
    let drain_rc = raw_moe_prefetch_drain();
    let sync_rc = gpu_sync();
    let copies = prefetch_test::times(0, 1 << 20).unwrap_or_default();
    let stamps = prefetch_test::times(1, 1 << 20).unwrap_or_default();
    prefetch_test::set_flags(0);
    let value_ok = rb_rc == 0 && u64::from_le_bytes(b) == expect;
    let (bcs_free, detail) = match (copies.first(), stamps.get(1)) {
        (Some(c), Some(s2)) if stamps.len() == 2 => {
            let w0 = stamps[0].0;
            let rel = |t: u64| (t as f64 - w0 as f64) / 1e6;
            (
                value_ok && stage_rc == 0 && k_rc == 0 && drain_rc == 0 && sync_rc == 0 && c.1 < s2.0,
                format!(
                    "copies={} copy=[{:.3},{:.3}]ms spin_end={:.3}ms readback_ms={rb_ms:.2} value_ok={} stage_rc={stage_rc} drain_rc={drain_rc}",
                    copies.len(),
                    rel(c.0),
                    rel(c.1),
                    rel(s2.0),
                    value_ok as u32
                ),
            )
        }
        _ => (
            false,
            format!(
                "copies={} stamps={} readback_ms={rb_ms:.2} value_ok={} stage_rc={stage_rc} k_rc={k_rc} drain_rc={drain_rc}",
                copies.len(),
                stamps.len(),
                value_ok as u32
            ),
        ),
    };
    drop(pf);
    (bcs_free, detail)
}

/// row=readback (plan §15.2, DA-20).
#[laiath_test_macros::laiath_test(
    wl="ALL", suite="CI", tier="T2", status="active", needs_gpu="inference",
    model="model-agnostic", feature="dgpu-moe-3tier", exe="none", api="none",
    judgment="deterministic-assert",
)]
#[test]
fn v12_a2_readback() {
    use std::io::{BufRead, BufReader};
    use std::process::{Command, Stdio};
    let gpu = GpuDevice::init_profiled().expect("GPU init");
    // The eu route is on only while prefetch is initialized: init it before (1)-(3).
    assert_eq!(raw_moe_prefetch_init(), 0, "copy engine + worker unavailable");
    let route = if std::env::var(RB_ROUTE_ENV).as_deref() == Ok("1") { "memcpy" } else { "eu" };
    let mut rng = Rng::new(0x5EED_00B2);

    // (1) bytes: every size x src offset (device src; host-USM src on a subset) into a host dst
    // at a varying offset, guard bytes on both sides of dst untouched; the same through
    // laiath_gpu_memcpy_d2d into a pre-filled device buffer (the whole buffer checked after).
    const BIG: usize = (1 << 20) + 256;
    let mut src_h = vec![0u8; BIG];
    rng.fill(&mut src_h);
    let src = Dev::from(&src_h);
    let hsrc = HostBuffer::new(2 * RB_MAX).expect("malloc_host readback src");
    rng.fill(host_slice(&hsrc));
    let sizes = [
        1usize, 2, 3, 4, 5, 7, 8, 12, 13, 16, 63, 64, 100, 255, 256, 257, 1000, 1023, 4096, 8191, 8192, 24576, 32769,
        65535, 65536,
    ];
    let src_offs = [0usize, 1, 2, 3, 4, 8, 61];
    const GUARD: usize = 32;
    let (mut combos, mut bad, mut first_bad) = (0usize, 0usize, String::new());
    let mut note = |what: String, bad: &mut usize| {
        *bad += 1;
        if first_bad.is_empty() {
            first_bad = what;
        }
    };
    for (i, &n) in sizes.iter().enumerate() {
        for (j, &so) in src_offs.iter().enumerate() {
            for host_src in [false, true] {
                if host_src && j > 1 {
                    continue;
                }
                let doff = (i + j) % 3;
                let mut dst = vec![0xA5u8; GUARD + doff + n + GUARD];
                let (sp, sh): (*const u8, &[u8]) = if host_src {
                    (unsafe { hsrc.as_ptr().add(so) }, &host_slice(&hsrc)[so..so + n])
                } else {
                    (unsafe { src.p.add(so) }, &src_h[so..so + n])
                };
                let rc = raw_memcpy_d2h(unsafe { dst.as_mut_ptr().add(GUARD + doff) }, sp, n);
                combos += 1;
                let guards_ok = dst[..GUARD + doff].iter().all(|&x| x == 0xA5) && dst[GUARD + doff + n..].iter().all(|&x| x == 0xA5);
                if rc != 0 || &dst[GUARD + doff..GUARD + doff + n] != sh || !guards_ok {
                    note(format!("d2h n={n} src_off={so} host_src={host_src} dst_off={doff} rc={rc} guards_ok={guards_ok}"), &mut bad);
                }
            }
        }
    }
    // d2d: device -> device at offsets, sizes up to and past RB_MAX (memcpy route beyond it).
    let x_init = vec![0x5Cu8; 2 * RB_MAX + 256];
    let x = Dev::from(&x_init);
    for (i, &n) in sizes.iter().chain([RB_MAX + 1, RB_MAX + 4096].iter()).enumerate() {
        let so = src_offs[i % src_offs.len()];
        let doff = 64 + (i % 5);
        assert_eq!(raw_memcpy_h2d(x.p, x_init.as_ptr(), x_init.len()), 0, "d2d reset");
        let rc = unsafe { laiath_kernels::gpu::laiath_gpu_memcpy_d2d(x.p.add(doff), src.p.add(so), n as i64) };
        combos += 1;
        let got = x.bytes();
        let ok = rc == 0
            && got[..doff].iter().all(|&v| v == 0x5C)
            && got[doff..doff + n] == src_h[so..so + n]
            && got[doff + n..x_init.len()].iter().all(|&v| v == 0x5C);
        if !ok {
            note(format!("d2d n={n} src_off={so} dst_off={doff} rc={rc}"), &mut bad);
        }
    }
    let bytes_ok = bad == 0;

    // (2) large (> RB_MAX, memcpy route): exact.
    let mut large_ok = true;
    for (n, so) in [(RB_MAX + 1, 0usize), (2 * RB_MAX + 3, 5), (1 << 20, 64)] {
        let mut dst = vec![0u8; n];
        large_ok &= raw_memcpy_d2h(dst.as_mut_ptr(), unsafe { src.p.add(so) }, n) == 0 && dst[..] == src_h[so..so + n];
    }

    // (3) ordered: kernel then readback with no sync in between; outputs alternate (range hash /
    // 0) so a readback that ran before its kernel reads the previous iteration's value. Every 4th
    // iteration also a d2d of the output then a readback of the copy.
    let sk = SpinK::new();
    let (spin_long, spin_ms) = sk.calibrate(RB_SPIN_MS);
    assert_eq!(sk.launch(0, false), 0);
    assert_eq!(gpu_sync(), 0);
    let h = read_u64(sk.out.p).expect("hash readback");
    let spin_small = ((spin_long as f64) * 0.02 / spin_ms.max(1e-3)).max(1.0) as u32; // ~20 us
    let y = Dev::zeroed(8);
    let (mut ordered_iters, mut ordered_bad) = (0usize, 0usize);
    let to = Instant::now();
    for it in 0..RB_ORDERED_ITERS {
        let null = it % 2 == 1;
        let want = if null { 0 } else { h };
        let k = sk.launch(spin_small, null);
        let got = read_u64(sk.out.p);
        let mut ok = k == 0 && got == Some(want);
        if it % 4 == 0 {
            let rc = unsafe { laiath_kernels::gpu::laiath_gpu_memcpy_d2d(y.p, sk.out.p, 8) };
            ok &= rc == 0 && read_u64(y.p) == Some(want);
        }
        ordered_iters += 1;
        if !ok {
            ordered_bad += 1;
        }
    }
    let ordered_ms = to.elapsed().as_secs_f64() * 1e3;
    let ordered_ok = h != 0 && ordered_bad == 0;

    // (4) copy engine free during the production readback (this process: route eu).
    let (bcs_free, detail) = bcs_free_probe(&sk, spin_long, h);

    // (5) control: the same probe in a re-exec'd child with LAIATH_READBACK_COPY_ENGINE=1.
    let exe = std::env::current_exe().expect("current_exe");
    let mut child = Command::new(exe)
        .args([RB_CHILD_TEST, "--exact", "--ignored", "--nocapture", "--test-threads=1"])
        .env(RB_CHILD_ENV, "1")
        .env(RB_ROUTE_ENV, "1")
        .stdout(Stdio::piped())
        .stderr(Stdio::piped())
        .spawn()
        .expect("spawn the readback control child");
    let pipe = |r: Box<dyn std::io::Read + Send>| {
        std::thread::spawn(move || BufReader::new(r).lines().map_while(Result::ok).collect::<Vec<String>>())
    };
    let out = pipe(Box::new(child.stdout.take().unwrap()));
    let err = pipe(Box::new(child.stderr.take().unwrap()));
    let t0 = Instant::now();
    let code = loop {
        if let Some(st) = child.try_wait().expect("try_wait") {
            break st.code().unwrap_or(-1);
        }
        if t0.elapsed() > Duration::from_secs(RB_CHILD_SECS) {
            let _ = child.kill();
            let _ = child.wait();
            break -2;
        }
        std::thread::sleep(Duration::from_millis(100));
    };
    let lines: Vec<String> = out.join().unwrap_or_default().into_iter().chain(err.join().unwrap_or_default()).collect();
    let child_route_memcpy = lines.iter().any(|l| l.contains("[LAIATH] readback route=memcpy source=env"));
    let mut control: i32 = -1;
    for l in &lines {
        if l.contains("READBACK_CHILD") || l.contains("panicked") || l.contains("readback route=") {
            eprintln!("[child] {l}");
        }
        if let Some(v) = l.split("READBACK_CHILD bcs_free=").nth(1) {
            control = v.split_whitespace().next().and_then(|s| s.parse().ok()).unwrap_or(-1);
        }
    }
    let control_ok = code == 0 && child_route_memcpy && control == 0;
    eprintln!(
        "[v12 readback] combos={combos} bad={bad} first_bad={first_bad:?} large_ok={} h={h:#x} spin_long={spin_long} spin_ms={spin_ms:.1} spin_small={spin_small} ordered_iters={ordered_iters} ordered_bad={ordered_bad} ordered_ms={ordered_ms:.0} probe: {detail} control_child_exit={code} control_route_memcpy={}",
        large_ok as u32, child_route_memcpy as u32
    );
    let ok = route == "eu" && bytes_ok && ordered_ok && large_ok && bcs_free && control_ok;
    print_line(&format!(
        "[LAIATH] OVERLAP_BENCH row=readback route={route} max_bytes={RB_MAX} sizes={combos} bytes_ok={} ordered_iters={ordered_iters} ordered_ok={} large_ok={} bcs_free={} control=memcpy control_bcs_free={control} ok={}",
        bytes_ok as u32,
        ordered_ok as u32,
        large_ok as u32,
        bcs_free as u32,
        ok as u32
    ));
    drop(sk);
    drop(y);
    drop(x);
    drop(hsrc);
    drop(src);
    gpu.sync();
    assert!(ok, "readback row ok=0 (see the OVERLAP_BENCH line)");
    eprintln!("GPU_RAN=v12_a2_readback");
}

/// The readback control child (only through `v12_a2_readback`, env LAIATH_V12_READBACK_CHILD=1
/// and LAIATH_READBACK_COPY_ENGINE=1): the copy-engine probe on the memcpy route.
#[laiath_test_macros::laiath_test(
    wl="ALL", suite="CI", tier="T2", status="ignored", needs_gpu="inference",
    model="model-agnostic", feature="dgpu-moe-3tier", exe="none", api="none",
    judgment="deterministic-assert",
)]
#[test]
#[ignore = "child process of v12_a2_readback (re-exec with LAIATH_V12_READBACK_CHILD=1)"]
fn v12_y_readback_child() {
    if std::env::var(RB_CHILD_ENV).as_deref() != Ok("1") {
        eprintln!("[v12 readback child] {RB_CHILD_ENV} not set: nothing to do");
        return;
    }
    let gpu = GpuDevice::init_profiled().expect("GPU init");
    let sk = SpinK::new();
    let (spin_long, _) = sk.calibrate(RB_SPIN_MS);
    assert_eq!(sk.launch(0, false), 0);
    assert_eq!(gpu_sync(), 0);
    let h = read_u64(sk.out.p).expect("hash readback");
    let (bcs_free, detail) = bcs_free_probe(&sk, spin_long, h);
    print_line(&format!("[LAIATH] READBACK_CHILD bcs_free={} {detail}", bcs_free as u32));
    drop(sk);
    gpu.sync();
}

// row=readback_default (12-16 df2-e2e-rb): on a dGPU the eu route is the default with no prefetch
// worker (DFlash2 / MTP / AR never start one). A re-exec'd child with LAIATH_READBACK_COPY_ENGINE
// unset and no prefetch init must echo `route=eu source=dgpu` and keep kernel -> readback order.
const RB_DEF_CHILD_ENV: &str = "LAIATH_V12_READBACK_DEFAULT_CHILD";
const RB_DEF_CHILD_TEST: &str = "v12_y_readback_default_child";
const RB_DEF_ITERS: usize = 4000;

/// row=readback_default: dGPU default route = eu without prefetch, bytes in order.
#[laiath_test_macros::laiath_test(
    wl="ALL", suite="CI", tier="T2", status="active", needs_gpu="inference",
    model="model-agnostic", feature="dgpu-moe-3tier", exe="none", api="none",
    judgment="deterministic-assert",
)]
#[test]
fn v12_a3_readback_default() {
    use std::io::{BufRead, BufReader};
    use std::process::{Command, Stdio};
    {
        let gpu = GpuDevice::init_profiled().expect("GPU init");
        if blocked_on_igpu(&gpu, "readback_default", "iGPU default route is memcpy (LNL -4.6% decode)") {
            return;
        }
    }
    let exe = std::env::current_exe().expect("current_exe");
    let out = Command::new(exe)
        .args([RB_DEF_CHILD_TEST, "--exact", "--ignored", "--nocapture", "--test-threads=1"])
        .env(RB_DEF_CHILD_ENV, "1")
        .env_remove(RB_ROUTE_ENV)
        .stdout(Stdio::piped())
        .stderr(Stdio::piped())
        .output()
        .expect("spawn the readback default child");
    let lines: Vec<String> = BufReader::new(&out.stdout[..])
        .lines()
        .chain(BufReader::new(&out.stderr[..]).lines())
        .map_while(Result::ok)
        .collect();
    let route_eu = lines.iter().any(|l| l.contains("[LAIATH] readback route=eu source=dgpu"));
    let mut bad: i64 = -1;
    for l in &lines {
        if l.contains("READBACK_DEFAULT_CHILD") || l.contains("panicked") || l.contains("readback route=") {
            eprintln!("[child] {l}");
        }
        if let Some(v) = l.split("READBACK_DEFAULT_CHILD ordered_bad=").nth(1) {
            bad = v.split_whitespace().next().and_then(|s| s.parse().ok()).unwrap_or(-1);
        }
    }
    let code = out.status.code().unwrap_or(-1);
    let ok = code == 0 && route_eu && bad == 0;
    print_line(&format!(
        "[LAIATH] OVERLAP_BENCH row=readback_default child_exit={code} route_eu_dgpu={} ordered_iters={RB_DEF_ITERS} ordered_bad={bad} ok={}",
        route_eu as u32, ok as u32
    ));
    assert!(ok, "readback_default row ok=0 (see the OVERLAP_BENCH line)");
    eprintln!("GPU_RAN=v12_a3_readback_default");
}

/// The readback default child (only through `v12_a3_readback_default`): no prefetch init, route
/// from the platform default; kernel then readback with no sync, outputs alternate (hash / 0),
/// every 4th iteration a d2d of the output then a readback of the copy.
#[laiath_test_macros::laiath_test(
    wl="ALL", suite="CI", tier="T2", status="ignored", needs_gpu="inference",
    model="model-agnostic", feature="dgpu-moe-3tier", exe="none", api="none",
    judgment="deterministic-assert",
)]
#[test]
#[ignore = "child process of v12_a3_readback_default (re-exec with LAIATH_V12_READBACK_DEFAULT_CHILD=1)"]
fn v12_y_readback_default_child() {
    if std::env::var(RB_DEF_CHILD_ENV).as_deref() != Ok("1") {
        eprintln!("[v12 readback default child] {RB_DEF_CHILD_ENV} not set: nothing to do");
        return;
    }
    let gpu = GpuDevice::init_profiled().expect("GPU init");
    let sk = SpinK::new();
    let (spin_long, spin_ms) = sk.calibrate(5.0);
    assert_eq!(sk.launch(0, false), 0);
    assert_eq!(gpu_sync(), 0);
    let h = read_u64(sk.out.p).expect("hash readback");
    let spin_small = ((spin_long as f64) * 0.02 / spin_ms.max(1e-3)).max(1.0) as u32; // ~20 us
    let y = Dev::zeroed(8);
    let mut bad = if h == 0 { 1usize } else { 0 };
    for it in 0..RB_DEF_ITERS {
        let null = it % 2 == 1;
        let want = if null { 0 } else { h };
        let k = sk.launch(spin_small, null);
        let mut ok = k == 0 && read_u64(sk.out.p) == Some(want);
        if it % 4 == 0 {
            let rc = unsafe { laiath_kernels::gpu::laiath_gpu_memcpy_d2d(y.p, sk.out.p, 8) };
            ok &= rc == 0 && read_u64(y.p) == Some(want);
        }
        if !ok {
            bad += 1;
        }
    }
    print_line(&format!("[LAIATH] READBACK_DEFAULT_CHILD ordered_bad={bad} h={h:#x} spin_small={spin_small}"));
    drop(y);
    drop(sk);
    gpu.sync();
}

/// row=engine (plan §13.4, §14.3): production stage + worker + copy engine on the decode-shaped
/// stream vs the same stream with no stage / marker / worker.
#[laiath_test_macros::laiath_test(
    wl="ALL", suite="CI", tier="T2", status="active", needs_gpu="inference",
    model="model-agnostic", feature="dgpu-moe-3tier", exe="none", api="none",
    judgment="deterministic-assert",
)]
#[test]
fn v12_b_engine() {
    let gpu = GpuDevice::init_profiled().expect("GPU init");
    if blocked_on_igpu(&gpu, "engine", "UMA: side copies share DRAM with a bus-saturated main stream") {
        return;
    }
    assert_eq!(raw_moe_prefetch_init(), 0, "copy engine + worker unavailable");
    let tier_engine = match raw_moe_prefetch_tier_engine() {
        0 => "same",
        1 => "distinct",
        x => panic!("tier_engine={x}"),
    };
    let mut m = Main::new(STREAM_KPT);
    let token_ms = calibrate(&mut m);
    let pf = Pf::new(SLOT, 1, 0x5EED_0002);
    let tier = Tier::new();
    prefetch_test::set_flags(prefetch_test::RECORD);
    // Warm-up (worker start, first-use paths); not measured.
    let _ = run_leg(&mut m, Some(&pf), Side::On, 8, STAGED_LAYERS, DRAIN_EVERY, Some(&tier), 1);
    let _ = run_leg(&mut m, None, Side::Off, 8, 0, 0, Some(&tier), 1);
    assert_eq!(raw_moe_prefetch_drain(), 0);
    let _ = prefetch_test::times(0, 1 << 20);
    let _ = prefetch_test::times(1, 1 << 20);
    let s0 = prefetch_test::stats();

    let (mut offs, mut ons, mut ratios) = (Vec::new(), Vec::new(), Vec::new());
    let (mut gbps, mut alone, mut waits) = (Vec::new(), Vec::new(), Vec::new());
    let (mut contended, mut errs, mut skipped_rc) = (0usize, 0u64, 0u64);
    let (mut inside, mut total) = (0u64, 0u64);
    let mut copies_done_min = usize::MAX;
    let (mut checked, mut bad) = (0usize, 0usize);
    let mut stage_us = Vec::new();
    // Worker per-job phases (us): marker + I4 wait, reads, table, submit; and pop-to-pop gap.
    let mut phase: [Vec<f64>; 5] = Default::default();
    let _ = prefetch_test::phases(1 << 20);
    for trial in 0..TRIALS {
        let order = if trial % 2 == 0 { [Side::Off, Side::On] } else { [Side::On, Side::Off] };
        let (mut off, mut on) = (0.0, 0.0);
        for side in order {
            let o = run_leg(&mut m, Some(&pf), side, TOKENS, STAGED_LAYERS, DRAIN_EVERY, Some(&tier), 1000 + trial as u32 * 100);
            errs += o.rc_err + o.ffi_err + o.drain_err;
            assert_eq!(gpu_sync(), 0);
            let stamps = prefetch_test::times(1, 1 << 20).expect("stamp times");
            assert_eq!(stamps.len(), 2 * TOKENS, "stamps per leg");
            if side == Side::On {
                on = o.ms;
                skipped_rc += o.rc1;
                stage_us.extend(o.stage_us.iter().copied());
                assert_eq!(raw_moe_prefetch_drain(), 0, "engine: drain after the on leg");
                let copies = prefetch_test::times(0, 1 << 20).expect("copy times");
                let ph = prefetch_test::phases(1 << 20).expect("worker phases");
                for (k, j) in ph.iter().enumerate() {
                    for q in 0..4 {
                        if j[q + 1] >= j[q] && j[q + 1] != 0 {
                            phase[q].push((j[q + 1] - j[q]) as f64 / 1e3);
                        }
                    }
                    if k > 0 && j[0] > ph[k - 1][4] {
                        phase[4].push((j[0] - ph[k - 1][4]) as f64 / 1e3);
                    }
                }
                copies_done_min = copies_done_min.min(copies.len() / TOKENS);
                for &(s, e) in &copies {
                    assert!(e > s, "copy timestamps");
                    gbps.push(SLOT as f64 / (e - s) as f64);
                }
                let win = windows(&stamps);
                if trial == 0 && !copies.is_empty() && !win.is_empty() {
                    // Clock sanity: copy-engine and main-queue timestamps share the device timeline.
                    let w0 = win[0].0;
                    eprintln!(
                        "[v12 engine] clock win0=[0,{:.3}] ms copy0=[{:.3},{:.3}] ms last_win_end={:.3} last_copy_end={:.3} ms",
                        (win[0].1 - w0) as f64 / 1e6,
                        (copies[0].0 as f64 - w0 as f64) / 1e6,
                        (copies[0].1 as f64 - w0 as f64) / 1e6,
                        (win[win.len() - 1].1 as f64 - w0 as f64) / 1e6,
                        (copies[copies.len() - 1].1 as f64 - w0 as f64) / 1e6
                    );
                }
                if trial == 0 {
                    // Copy-engine activity inside the first two tokens (start ms + duration us).
                    for (k, w) in win.iter().take(2).enumerate() {
                        let v: Vec<String> = copies
                            .iter()
                            .filter(|c| c.0 >= w.0 && c.0 < w.1 + 2_000_000)
                            .map(|c| format!("{:.2}+{:.0}", (c.0 - w.0) as f64 / 1e6, (c.1 - c.0) as f64 / 1e3))
                            .collect();
                        eprintln!("[v12 diag] win{k} len={:.2}ms copies(start_ms+dur_us)={v:?}", (w.1 - w.0) as f64 / 1e6);
                    }
                }
                let (i, t) = overlap_ns(&copies, &win);
                inside += i;
                total += t;
                for &(us, c) in &o.tier {
                    waits.push(us);
                    contended += c as usize;
                }
                let (c, b) = pf.check_bytes();
                checked += c;
                bad += b;
                eprintln!(
                    "[v12 engine] trial={trial} on_ms={on:.1} copies_done={} overlap={:.3} tier_contended={}",
                    copies.len(),
                    i as f64 / t.max(1) as f64,
                    o.tier.iter().filter(|x| x.1).count()
                );
            } else {
                off = o.ms;
                alone.extend(o.tier.iter().map(|x| x.0));
            }
        }
        eprintln!("[v12 engine] trial={trial} off_ms={off:.1} on_ms={on:.1} ratio={:.4}", on / off);
        offs.push(off);
        ons.push(on);
        ratios.push(on / off);
    }
    prefetch_test::set_flags(0);
    assert_eq!(raw_moe_prefetch_drain(), 0);
    let d = stats_delta(&s0, &prefetch_test::stats());
    let processed = d.done - d.shed - d.discarded;
    let planned = processed * pf.hk as u64;
    let published = d.publishes;
    let bytes_ok = checked > 0 && bad == 0 && d.copy_bytes == published * SLOT as u64 && d.copies == published;
    // rc 1 skips seen by the stage calls of the measured on legs (== the worker's skip counter).
    let skipped = d.skipped.max(skipped_rc);
    let ratio = median(ratios);
    let overlap = inside as f64 / total.max(1) as f64;
    let copy_gbps = if gbps.is_empty() { 0.0 } else { median(gbps) };
    let copies_done = if copies_done_min == usize::MAX { 0 } else { copies_done_min };
    let kernels_per_tok = STREAM_KPT + 2; // + the two stamp kernels
    let kpt_ok = kernels_per_tok >= PROD_KPT;
    let alone_p99 = pct(alone, 0.99);
    let wait_p99 = pct(waits, 0.99);
    let bound = alone_p99 + 2.0 * P as f64 * SLOT as f64 / (TIER_GBPS_FLOOR * 1e9) * 1e6;
    let tier_ok = wait_p99 <= bound && contended >= TIER_CONTENDED_MIN;
    let ok = ratio <= RATIO_MAX
        && overlap >= MIN_OVERLAP
        && copy_gbps >= MIN_GBPS
        && skipped == 0
        && copies_done >= MIN_COPIES_PER_TOK
        && kpt_ok
        && published == planned
        && bytes_ok
        && tier_ok
        && TRIALS >= 5
        && errs == 0;
    let p50 = |v: &Vec<f64>| if v.is_empty() { -1.0 } else { pct(v.clone(), 0.5) };
    let p90 = |v: &Vec<f64>| if v.is_empty() { -1.0 } else { pct(v.clone(), 0.9) };
    eprintln!(
        "[v12 engine] worker_us p50/p90 marker_wait={:.0}/{:.0} reads={:.0}/{:.0} table={:.0}/{:.0} submit={:.0}/{:.0} idle_between_jobs={:.0}/{:.0} jobs={}",
        p50(&phase[0]), p90(&phase[0]), p50(&phase[1]), p90(&phase[1]), p50(&phase[2]), p90(&phase[2]),
        p50(&phase[3]), p90(&phase[3]), p50(&phase[4]), p90(&phase[4]), phase[0].len()
    );
    eprintln!(
        "[v12 engine] detail token_ms={token_ms:.2} jobs queued={} done={} shed={} discarded={} copies={} stage_us_p50={:.1} p99={:.1} tier_alone_p99_us={alone_p99:.0} bytes_checked={checked} bytes_bad={bad} errors={errs}",
        d.queued,
        d.done,
        d.shed,
        d.discarded,
        d.copies,
        pct(stage_us.clone(), 0.5),
        pct(stage_us, 0.99)
    );
    print_line(&format!(
        "[LAIATH] OVERLAP_BENCH row=engine mech=bcs_worker layers={LAYERS} copies_per_tok={} copies_done_per_tok={copies_done} skipped={skipped} tokens={TOKENS} kernels_per_tok={kernels_per_tok} prod_kpt={PROD_KPT} kpt_ok={} main_alone_ms={:.2} main_with_side_ms={:.2} ratio={ratio:.4} max={RATIO_MAX} overlap_frac={overlap:.3} min_overlap={MIN_OVERLAP} copy_gbps={copy_gbps:.1} min_gbps={} planned={planned} published={published} bytes_ok={} tier_engine={tier_engine} tier_wait_p99_us={:.0} tier_bound_us={:.0} tier_contended={contended} tier_ok={} trials={TRIALS} ok={}",
        STAGED_LAYERS * pf.hk,
        kpt_ok as u32,
        median(offs),
        median(ons),
        MIN_GBPS as u32,
        bytes_ok as u32,
        wait_p99,
        bound,
        tier_ok as u32,
        ok as u32
    ));
    assert_eq!(errs, 0, "engine: stage / drain / FFI errors");
    assert!(ok, "engine row ok=0 (see the OVERLAP_BENCH line)");
    drop(tier);
    drop(pf);
    drop(m);
    gpu.sync();
    eprintln!("GPU_RAN=v12_b_engine");
}

/// row=stall (plan §13.3, §14.2): a held worker never blocks main; bounded drain latches.
#[laiath_test_macros::laiath_test(
    wl="ALL", suite="CI", tier="T2", status="active", needs_gpu="inference",
    model="model-agnostic", feature="dgpu-moe-3tier", exe="none", api="none",
    judgment="deterministic-assert",
)]
#[test]
fn v12_c_stall() {
    let gpu = GpuDevice::init_profiled().expect("GPU init");
    let mut m = Main::new(STREAM_KPT);
    let token_ms = calibrate(&mut m);
    let pf = Pf::new(SLOT, 1, 0x5EED_0003);
    // Worker started and idle before phase A.
    let _ = run_leg(&mut m, Some(&pf), Side::On, 4, LAYERS, DRAIN_EVERY, None, 1);
    assert_eq!(raw_moe_prefetch_drain(), 0);
    let n_a = ((STALL_HOLD_S * 1e3 / token_ms).ceil() as usize).max(1);
    let base1 = run_leg(&mut m, None, Side::Off, n_a, 0, 0, None, 1).ms;
    let s0 = prefetch_test::stats();
    // Phase A: worker held; a stage per layer; no drain while held.
    prefetch_test::set_flags(prefetch_test::HOLD_WORKER);
    let a = run_leg(&mut m, Some(&pf), Side::On, n_a, LAYERS, 0, None, 5000);
    let held_ms = a.ms;
    prefetch_test::set_flags(0);
    let tr = Instant::now();
    let rc_rel = raw_moe_prefetch_drain();
    let drain_after_release_ms = tr.elapsed().as_secs_f64() * 1e3;
    let d = stats_delta(&s0, &prefetch_test::stats());
    let base2 = run_leg(&mut m, None, Side::Off, n_a, 0, 0, None, 1).ms;
    let main_kernels = n_a * STREAM_KPT;
    // The ratio is the median over STALL_TRIALS held legs, each against the mean of its two
    // neighbouring base legs (one ~2.2 s pair flaked at 1.0776 on the 140V). Trial 0 is phase A;
    // the extra trials repeat hold / stage / release + drain and do not enter the counters above.
    let mut ratios = vec![held_ms / ((base1 + base2) / 2.0)];
    let mut base_prev = base2;
    let mut extra_err = 0u64;
    for k in 1..STALL_TRIALS {
        prefetch_test::set_flags(prefetch_test::HOLD_WORKER);
        let gen0 = 5000u32.wrapping_add((k * (n_a + 1)) as u32);
        let t = run_leg(&mut m, Some(&pf), Side::On, n_a, LAYERS, 0, None, gen0);
        prefetch_test::set_flags(0);
        if raw_moe_prefetch_drain() != 0 {
            extra_err += 1;
        }
        extra_err += t.rc_err + t.ffi_err;
        let base_next = run_leg(&mut m, None, Side::Off, n_a, 0, 0, None, 1).ms;
        ratios.push(t.ms / ((base_prev + base_next) / 2.0));
        base_prev = base_next;
    }
    let main_ratio = median(ratios.clone());
    let ratio_max = if gpu.platform_kind() == PlatformKind::IntegratedUMA { STALL_RATIO_MAX_IGPU } else { RATIO_MAX };
    // The ratio gate alone is B70 / dGPU-only; the functional gates below (stage time, publishes,
    // bounded drain, latch, errors) stay on for every platform. A held worker that blocked main
    // would not finish the held leg at all (the worker is released only after it).
    let ratio_gated = !blocked_on_igpu(
        &gpu,
        "stall_ratio",
        "UMA: base-vs-base spread of the main legs exceeds the bar (CI B390: base legs 8237.9 / 9825.6 ms, \
         held-leg trial ratios 1.0865 / 1.2743 / 0.8420)",
    );
    let stage_p99 = pct(a.stage_us.clone(), 0.99);
    let processed = d.done - d.shed - d.discarded;
    let planned = processed * pf.hk as u64;
    let published_eq_planned = rc_rel == 0
        && d.publishes == planned
        && d.copies == d.publishes
        && d.done == d.queued
        && d.queued == a.rc0
        && a.rc_err == 0;
    // Phase B: held again, drain is bounded and latches.
    prefetch_test::set_flags(prefetch_test::HOLD_WORKER);
    let tb = Instant::now();
    let rc_held = raw_moe_prefetch_drain();
    let drain_held_ms = tb.elapsed().as_secs_f64() * 1e3;
    let latched = rc_held == 1 && prefetch_test::stats().latch & 2 != 0;
    prefetch_test::set_flags(0);
    let ok = main_kernels >= STALL_MIN_KERNELS
        && stage_p99 <= STAGE_US_MAX
        && (!ratio_gated || main_ratio <= ratio_max)
        && published_eq_planned
        && drain_held_ms <= DRAIN_HELD_MAX_MS
        && latched
        && a.ffi_err == 0
        && extra_err == 0;
    eprintln!(
        "[v12 stall] detail token_ms={token_ms:.2} tokens={n_a} held_ms={held_ms:.1} base_ms={base1:.1}/{base2:.1} accepted={} rc1={} rc_err={} queued={} done={} shed={} discarded={} processed={processed} planned={planned} published={} rc_release={rc_rel} rc_held={rc_held} stage_us_p50={:.1} ratios={ratios:.4?} extra_err={extra_err}",
        a.rc0,
        a.rc1,
        a.rc_err,
        d.queued,
        d.done,
        d.shed,
        d.discarded,
        d.publishes,
        pct(a.stage_us.clone(), 0.5)
    );
    print_line(&format!(
        "[LAIATH] OVERLAP_BENCH row=stall main_kernels={main_kernels} stage_us_p99={:.0} max={} rc1={} main_ratio={main_ratio:.4} max={ratio_max} trials={STALL_TRIALS} drain_after_release_ms={:.0} published_eq_planned={} drain_held_ms={:.0} bound_ms={DRAIN_BOUND_MS} latched={} ok={}",
        stage_p99.ceil(),
        STAGE_US_MAX as u32,
        a.rc1,
        drain_after_release_ms.ceil(),
        published_eq_planned as u32,
        drain_held_ms.ceil(),
        latched as u32,
        ok as u32
    ));
    // After a drain timeout the ring / plan / tag memory must never be freed (I8): leaked. The
    // runtime teardown (GpuDevice drop) replaces the latched worker state once it exits.
    std::mem::forget(pf);
    assert_eq!(gpu_sync(), 0);
    let _ = prefetch_test::times(1, 1 << 20); // release the stamp events before the runtime teardown
    drop(m);
    assert!(ok, "stall row ok=0 (see the OVERLAP_BENCH line)");
    gpu.sync();
    eprintln!("GPU_RAN=v12_c_stall");
}

// ---------------------------------------------------------------------------
// Watchdog (plan §13.2): no SYCL / L0 call; reads atomics only; 10 s without progress ->
// prints the hang line and `_exit(3)` (no atexit handler, no static destructor, no GPU call).

unsafe extern "C" {
    fn _exit(code: i32) -> !;
}

const SITES: [&str; 14] = [
    "start", "kernel", "stage", "gpu_sync", "usm_alloc", "usm_free", "drain", "tier_copy", "loop", "memcpy_main",
    "done", "monitor", "prod_launch", "host_touch",
];

struct Wd {
    progress: [AtomicU64; 2],
    site: [AtomicU32; 2],
    stages: AtomicU64,
    stop: AtomicBool,
    mon: [AtomicU64; 5], // queued, done, copies, shed, in_fifo (worker stats via a monitor thread)
    mon_ticks: AtomicU64,
    prod: AtomicU64,
    copies0: AtomicU64,
}
impl Wd {
    fn new() -> Arc<Wd> {
        Arc::new(Wd {
            progress: [AtomicU64::new(0), AtomicU64::new(0)],
            site: [AtomicU32::new(0), AtomicU32::new(0)],
            stages: AtomicU64::new(0),
            stop: AtomicBool::new(false),
            mon: [AtomicU64::new(0), AtomicU64::new(0), AtomicU64::new(0), AtomicU64::new(0), AtomicU64::new(0)],
            mon_ticks: AtomicU64::new(0),
            prod: AtomicU64::new(0),
            copies0: AtomicU64::new(0),
        })
    }
    fn at(&self, th: usize, site: usize) {
        self.site[th].store(site as u32, Ordering::Relaxed);
        self.progress[th].fetch_add(1, Ordering::Relaxed);
    }
}

/// `threads`: progress slots watched (a hang = any watched slot without progress for 10 s).
/// `line(wd, hang_fields)` formats the hang line.
fn spawn_watchdog(
    wd: Arc<Wd>, threads: usize, t0: Instant, line: fn(&Wd, u64, &str) -> String,
) -> std::thread::JoinHandle<()> {
    std::thread::spawn(move || {
        let mut last = [u64::MAX; 2];
        let mut since = [Instant::now(); 2];
        while !wd.stop.load(Ordering::Acquire) {
            std::thread::sleep(Duration::from_millis(100));
            for th in 0..threads {
                let p = wd.progress[th].load(Ordering::Relaxed);
                if p != last[th] {
                    last[th] = p;
                    since[th] = Instant::now();
                } else if since[th].elapsed() >= Duration::from_secs(WATCHDOG_S) && !wd.stop.load(Ordering::Acquire) {
                    let site = |k: usize| SITES.get(wd.site[k].load(Ordering::Relaxed) as usize).copied().unwrap_or("?");
                    let fields = format!("hang=1 engine_last={} worker_last={}", site(0), worker_site(&wd, threads));
                    let s = line(&wd, t0.elapsed().as_secs(), &fields);
                    let mut e = std::io::stderr();
                    let _ = writeln!(e, "{s}");
                    let _ = e.flush();
                    let mut o = std::io::stdout();
                    let _ = o.flush();
                    unsafe { _exit(3) };
                }
            }
        }
    })
}

/// Worker state from the monitor's last stats() snapshot (or the second thread's last site).
fn worker_site(wd: &Wd, threads: usize) -> String {
    if threads > 1 {
        return SITES.get(wd.site[1].load(Ordering::Relaxed) as usize).copied().unwrap_or("?").to_string();
    }
    let v: Vec<u64> = wd.mon.iter().map(|a| a.load(Ordering::Relaxed)).collect();
    let state = if v[1] >= v[0] { "idle" } else { "job" };
    format!("{state}_q{}_d{}_c{}_s{}_f{}_t{}", v[0], v[1], v[2], v[3], v[4], wd.mon_ticks.load(Ordering::Relaxed))
}

// ---------------------------------------------------------------------------
// row=stress / row=stress_neg (plan §13.2, §16.2, DA-23): one mix function, run by the parent
// (production submission path) and by the re-exec'd stress_neg child (test-only pre-fix path).
//
// The 10-19 production deadlock (WP-I5, kernel-debug-handoff-2.json): libze ABBA between the
// engine thread's main-queue kernel append (holds the CCS CSR lock, then
// `sharedMakeResidentAllocationsLock`, then -- migrating a CPU-domain shared-USM allocation back
// to the GPU -- `stopDirectSubmissionForCopyEngine` takes the regular BCS CSR lock) and the
// worker's copy-engine append (holds that BCS CSR lock, then wants
// `sharedMakeResidentAllocationsLock`). `prod_launch` reproduces the engine half: production FFI
// kernels (incl. `laiath_rms_norm_rope_neox_per_head_mrope`) on shared-USM buffers the host
// writes every token (`host_touch`, as decode does with its shared control buffers).

const STRESS_NEG_BUDGET_S: u64 = 60;
/// Production decode shapes (Qwen3.6-35B-A3B): 16 q heads / 2 kv heads x head_dim 256, n_rot 64,
/// hidden 2048, mrope_section [11, 11, 10].
const PL_QH: usize = 16;
const PL_KH: usize = 2;
const PL_HD: usize = 256;
const PL_HIDDEN: usize = 2048;

/// Shared-USM (`raw_malloc_device` = `malloc_shared`) buffer.
struct Shared {
    p: *mut u8,
    n: usize,
}
impl Shared {
    fn new(n: usize) -> Shared {
        let p = laiath_kernels::gpu::raw_malloc_device(n);
        assert!(!p.is_null(), "raw_malloc_device({n})");
        unsafe { std::ptr::write_bytes(p, 0, n) };
        Shared { p, n }
    }
    fn f32s(&self) -> *mut f32 { self.p as *mut f32 }
}
impl Drop for Shared {
    fn drop(&mut self) { raw_free_tracked(self.p, self.n) }
}

/// Engine-thread production FFI launches of one layer (`prod_launch`).
struct ProdLaunch {
    q: Shared,
    k: Shared,
    qo: Shared,
    ko: Shared,
    w: Shared,
    pos: Shared,
    h: Shared,
    hw: Shared,
    ho: Shared,
    section: Shared,
}
impl ProdLaunch {
    const PER_LAYER: u64 = 4;
    fn new() -> ProdLaunch {
        let f = |n: usize| Shared::new(n * 4);
        let p = ProdLaunch {
            q: f(PL_QH * PL_HD),
            k: f(PL_KH * PL_HD),
            qo: f(PL_QH * PL_HD),
            ko: f(PL_KH * PL_HD),
            w: f(PL_HD),
            pos: f(3),
            h: f(PL_HIDDEN),
            hw: f(PL_HIDDEN),
            ho: f(PL_HIDDEN),
            section: Shared::new(3 * std::mem::size_of::<i32>()),
        };
        // mrope_section is read by the kernel: it must be USM. Written once here, never read on the host.
        unsafe { std::slice::from_raw_parts_mut(p.section.p as *mut i32, 3) }.copy_from_slice(&[11, 11, 10]);
        // Host writes (CPU touch) of the inputs.
        for (b, n, v) in [(&p.q, PL_QH * PL_HD, 0.01f32), (&p.k, PL_KH * PL_HD, 0.02), (&p.w, PL_HD, 1.0), (&p.h, PL_HIDDEN, 0.03), (&p.hw, PL_HIDDEN, 1.0)] {
            let s = unsafe { std::slice::from_raw_parts_mut(b.f32s(), n) };
            for (i, x) in s.iter_mut().enumerate() {
                *x = v * (1.0 + (i % 7) as f32);
            }
        }
        p
    }
    /// `host_touch`: the host writes the token's positions into the shared buffer (the CPU
    /// access moves the allocation to the CPU domain; the next launch migrates it back).
    fn host_touch(&self, t: usize) {
        let s = unsafe { std::slice::from_raw_parts_mut(self.pos.p as *mut i32, 3) };
        s.fill(t as i32);
    }
    /// The layer's launches (PER_LAYER); returns the number of FFI errors.
    fn launch(&self) -> u64 {
        use laiath_kernels::elementwise_q4_0 as ew;
        let pos = self.pos.p as *const i32;
        let sec = self.section.p as *const i32;
        let rc = unsafe {
            [
                ew::laiath_rms_norm_rope_neox_per_head_mrope(self.q.f32s(), self.w.f32s(), pos, sec, self.qo.f32s(), 1, PL_QH as i32, PL_HD as i32, 64, 1.0e7, 1e-6),
                ew::laiath_rms_norm_rope_neox_per_head_mrope(self.k.f32s(), self.w.f32s(), pos, sec, self.ko.f32s(), 1, PL_KH as i32, PL_HD as i32, 64, 1.0e7, 1e-6),
                ew::laiath_rms_norm(self.h.f32s(), self.hw.f32s(), self.ho.f32s(), 1, PL_HIDDEN as i32, 1e-6),
                ew::laiath_silu(self.ho.f32s(), self.ho.f32s(), PL_HIDDEN as i32),
            ]
        };
        rc.iter().filter(|&&r| r != 0).count() as u64
    }
}

struct StressOut {
    secs: u64,
    stages: u64,
    prod_launches: u64,
    worker_copies: u64,
    tokens: u64,
    rc1: u64,
    errors: u64,
    err_kinds: Vec<String>,
    d: prefetch_test::Stats,
}

fn stress_fields(wd: &Wd) -> String {
    format!(
        "stages={} prod_launches={} worker_copies={}",
        wd.stages.load(Ordering::Relaxed),
        wd.prod.load(Ordering::Relaxed),
        wd.mon[2].load(Ordering::Relaxed).saturating_sub(wd.copies0.load(Ordering::Relaxed))
    )
}

/// The stress mix (plan §13.2 + §16.2), on this (engine) thread for `secs`: per layer a bench
/// kernel, marker + stage, the layer's production launches, the rest of the layer's bench
/// kernels; per token a host write to the shared positions buffer and `laiath_gpu_sync`; USM
/// alloc / free every 16 tokens; one host-waited `g_copy_queue` 2 MB tier copy + drain every 4
/// tokens. The worker runs real jobs (marker wait, copy-engine reads, copies, publishes). A
/// GPU-free watchdog prints `line(wd, secs, "hang=1 ...")` and `_exit(3)` after 10 s without
/// progress.
fn stress_mix(secs: u64, line: fn(&Wd, u64, &str) -> String) -> StressOut {
    let mut m = Main::new(4 * LAYERS);
    m.len = 16 * 1024;
    let pf = Pf::new(64 * 1024, 4, 0x5EED_0004);
    let tier = Tier::new();
    let prod = ProdLaunch::new();
    let wd = Wd::new();
    let s0 = prefetch_test::stats();
    wd.copies0.store(s0.copies, Ordering::Relaxed);
    let t0 = Instant::now();
    let dog = spawn_watchdog(wd.clone(), 1, t0, line);
    let mon = {
        let wd = wd.clone();
        std::thread::spawn(move || {
            while !wd.stop.load(Ordering::Acquire) {
                let s = prefetch_test::stats();
                for (k, v) in [s.queued, s.done, s.copies, s.shed, s.in_fifo].into_iter().enumerate() {
                    wd.mon[k].store(v, Ordering::Relaxed);
                }
                wd.mon_ticks.fetch_add(1, Ordering::Relaxed);
                std::thread::sleep(Duration::from_millis(100));
            }
        })
    };
    let (mut errors, mut rc1, mut tokens) = (0u64, 0u64, 0u64);
    let mut err_kinds: Vec<String> = Vec::new();
    let mut err = |what: String, n: &mut u64| {
        *n += 1;
        if err_kinds.len() < 8 {
            err_kinds.push(what);
        }
    };
    while t0.elapsed() < Duration::from_secs(secs) {
        let t = tokens as usize;
        let generation = (t as u32).wrapping_add(1).max(1);
        wd.at(0, 13);
        prod.host_touch(t);
        for l in 0..LAYERS {
            wd.at(0, 1);
            if m.kernel() != 0 {
                err(format!("kernel t={t}"), &mut errors);
            }
            wd.at(0, 2);
            match pf.stage(l, t % 2, generation) {
                0 => {
                    wd.stages.fetch_add(1, Ordering::Relaxed);
                }
                1 => rc1 += 1,
                rc => err(format!("stage rc={rc} t={t}"), &mut errors),
            }
            wd.at(0, 12);
            let e = prod.launch();
            if e != 0 {
                err(format!("prod_launch errors={e} t={t}"), &mut errors);
            }
            wd.prod.fetch_add(ProdLaunch::PER_LAYER, Ordering::Relaxed);
            for _ in 1..m.per_layer(l) {
                wd.at(0, 1);
                if m.kernel() != 0 {
                    err(format!("kernel t={t}"), &mut errors);
                }
            }
        }
        wd.at(0, 3);
        if gpu_sync() != 0 {
            err(format!("gpu_sync t={t}"), &mut errors);
        }
        if t % 16 == 15 {
            wd.at(0, 4);
            let p = raw_malloc_device_only(1 << 20);
            if p.is_null() {
                err(format!("usm alloc t={t}"), &mut errors);
            } else {
                wd.at(0, 5);
                raw_free_tracked(p, 1 << 20);
            }
        }
        if t % 4 == 3 {
            wd.at(0, 7);
            if tier.copy_wait_us().is_none() {
                err(format!("tier copy t={t}"), &mut errors);
            }
            wd.at(0, 6);
            let rc = raw_moe_prefetch_drain();
            if rc != 0 {
                err(format!("drain rc={rc} t={t}"), &mut errors);
            }
        }
        wd.at(0, 8);
        tokens += 1;
    }
    wd.at(0, 6);
    if raw_moe_prefetch_drain() != 0 {
        err("final drain".into(), &mut errors);
    }
    let secs = t0.elapsed().as_secs();
    wd.at(0, 10);
    wd.stop.store(true, Ordering::Release);
    let _ = dog.join();
    let _ = mon.join();
    let d = stats_delta(&s0, &prefetch_test::stats());
    if d.discarded != 0 || d.latch != 0 {
        err(format!("worker discarded={} latch={}", d.discarded, d.latch), &mut errors);
    }
    assert_eq!(gpu_sync(), 0);
    let out = StressOut {
        secs,
        stages: wd.stages.load(Ordering::Relaxed),
        prod_launches: wd.prod.load(Ordering::Relaxed),
        worker_copies: d.copies,
        tokens,
        rc1,
        errors,
        err_kinds,
        d,
    };
    drop(prod);
    drop(tier);
    drop(pf);
    drop(m);
    out
}

const STRESS_MIX: &str = "marker_wait,gpu_sync,usm,drain,tier_copy,prod_launch";

fn stress_line(wd: &Wd, secs: u64, fields: &str) -> String {
    format!(
        "[LAIATH] OVERLAP_BENCH row=stress mech=bcs_worker path={} mix={STRESS_MIX} seconds={secs} {} {fields} errors=0 ok=0",
        prefetch_test::submit_path(),
        stress_fields(wd)
    )
}

/// row=stress (plan §13.2, §16.2): the mix on the production submission path for STRESS_SECS;
/// gated: seconds >= 28, stages >= 16000, prod_launches >= 16000, worker copies >= 1600, no
/// hang, no error.
#[laiath_test_macros::laiath_test(
    wl="ALL", suite="CI", tier="T2", status="active", needs_gpu="inference",
    model="model-agnostic", feature="dgpu-moe-3tier", exe="none", api="none",
    judgment="deterministic-assert",
)]
#[test]
fn v12_d_stress() {
    let gpu = GpuDevice::init_profiled().expect("GPU init");
    assert_eq!(raw_moe_prefetch_init(), 0, "copy engine + worker unavailable");
    let o = stress_mix(STRESS_SECS, stress_line);
    // After the mix: "l0_submit_lock" needs the lock to have intercepted appends.
    let path = prefetch_test::submit_path();
    let ok = path != "pre_fix"
        && o.secs >= STRESS_MIN_SECS
        && o.stages >= STRESS_MIN_STAGES
        && o.prod_launches >= STRESS_MIN_PROD_LAUNCHES
        && o.worker_copies >= STRESS_MIN_WORKER_COPIES
        && o.errors == 0;
    eprintln!(
        "[v12 stress] detail tokens={} rc1={} queued={} done={} shed={} copies={} publishes={} errors={} first_errors={:?}",
        o.tokens, o.rc1, o.d.queued, o.d.done, o.d.shed, o.d.copies, o.d.publishes, o.errors, o.err_kinds
    );
    print_line(&format!(
        "[LAIATH] OVERLAP_BENCH row=stress mech=bcs_worker path={path} mix={STRESS_MIX} seconds={} stages={} prod_launches={} worker_copies={} hang=0 errors={} ok={}",
        o.secs,
        o.stages,
        o.prod_launches,
        o.worker_copies,
        o.errors,
        ok as u32
    ));
    assert!(ok, "stress row ok=0 (see the OVERLAP_BENCH line)");
    gpu.sync();
    eprintln!("GPU_RAN=v12_d_stress");
}

/// row=stress_neg (plan §16.2, DA-23; gated): re-exec this test binary filtered to the child
/// test, which runs the identical mix on the test-only pre-fix worker submission path for
/// <= 60 s under the same watchdog. detection=proven iff the child printed hang=1 on the pre-fix
/// path, exited 3, and the hang was detected within the budget.
#[laiath_test_macros::laiath_test(
    wl="ALL", suite="CI", tier="T2", status="active", needs_gpu="inference",
    model="model-agnostic", feature="dgpu-moe-3tier", exe="none", api="none",
    judgment="deterministic-assert",
)]
#[test]
fn v12_e_stress_neg() {
    use std::io::{BufRead, BufReader};
    use std::process::{Command, Stdio};
    {
        // Platform probe only; dropped (shutdown) before the child starts.
        let gpu = GpuDevice::init_profiled().expect("GPU init");
        if blocked_on_igpu(&gpu, "stress_neg", "the 10-10 libze deadlock reproduces on B70; the iGPU driver does not hang") {
            return;
        }
    }
    let exe = std::env::current_exe().expect("current_exe");
    let mut child = Command::new(exe)
        .args([NEG_CHILD_TEST, "--exact", "--ignored", "--nocapture", "--test-threads=1"])
        .env(NEG_CHILD_ENV, "1")
        .stdout(Stdio::piped())
        .stderr(Stdio::piped())
        .spawn()
        .expect("spawn the stress_neg child");
    let pipe = |r: Box<dyn std::io::Read + Send>| {
        std::thread::spawn(move || BufReader::new(r).lines().map_while(Result::ok).collect::<Vec<String>>())
    };
    let out = pipe(Box::new(child.stdout.take().unwrap()));
    let err = pipe(Box::new(child.stderr.take().unwrap()));
    let t0 = Instant::now();
    let budget = Duration::from_secs(STRESS_NEG_BUDGET_S + WATCHDOG_S + 60);
    let code = loop {
        if let Some(st) = child.try_wait().expect("try_wait") {
            break st.code().unwrap_or(-1);
        }
        if t0.elapsed() > budget {
            let _ = child.kill();
            let _ = child.wait();
            break -2;
        }
        std::thread::sleep(Duration::from_millis(200));
    };
    let lines: Vec<String> = out.join().unwrap_or_default().into_iter().chain(err.join().unwrap_or_default()).collect();
    let (mut hang, mut secs_to_hang, mut path) = (false, -1.0f64, String::from("?"));
    for l in &lines {
        if l.contains("STRESS_NEG_CHILD") || l.contains("panicked") || l.contains("error") {
            eprintln!("[child] {l}");
        }
        if l.contains("STRESS_NEG_CHILD") {
            if let Some(v) = l.split(" path=").nth(1) {
                path = v.split_whitespace().next().unwrap_or("?").to_string();
            }
            if l.contains("hang=1") {
                hang = true;
                if let Some(v) = l.split(" seconds=").nth(1) {
                    secs_to_hang = v.split_whitespace().next().and_then(|s| s.parse().ok()).unwrap_or(-1.0);
                }
            }
        }
    }
    let proven = hang && code == 3 && path == "pre_fix" && (0.0..=STRESS_NEG_BUDGET_S as f64).contains(&secs_to_hang);
    let detection = if proven { "proven" } else { "unproven" };
    print_line(&format!(
        "[LAIATH] OVERLAP_BENCH row=stress_neg path={path} mix={STRESS_MIX} child_exit={code} hang={} secs_to_hang={secs_to_hang:.1} budget_s={STRESS_NEG_BUDGET_S} detection={detection}",
        hang as u32
    ));
    assert!(proven, "stress_neg: the pre-fix child did not hang within {STRESS_NEG_BUDGET_S} s (detection=unproven)");
}

fn neg_child_line(wd: &Wd, secs: u64, fields: &str) -> String {
    format!(
        "[LAIATH] STRESS_NEG_CHILD path={} mix={STRESS_MIX} seconds={secs} {} {fields}",
        prefetch_test::submit_path(),
        stress_fields(wd)
    )
}

/// The stress_neg child (only through `v12_e_stress_neg`, env LAIATH_PF_STRESS_NEG=1): the stress
/// mix on the test-only pre-fix submission path for <= STRESS_NEG_BUDGET_S.
#[laiath_test_macros::laiath_test(
    wl="ALL", suite="CI", tier="T2", status="ignored", needs_gpu="inference",
    model="model-agnostic", feature="dgpu-moe-3tier", exe="none", api="none",
    judgment="deterministic-assert",
)]
#[test]
#[ignore = "child process of v12_e_stress_neg (re-exec with LAIATH_PF_STRESS_NEG=1)"]
fn v12_z_stress_neg_child() {
    if std::env::var(NEG_CHILD_ENV).as_deref() != Ok("1") {
        eprintln!("[v12 stress_neg child] {NEG_CHILD_ENV} not set: nothing to do");
        return;
    }
    let gpu = GpuDevice::init_profiled().expect("GPU init");
    assert_eq!(raw_moe_prefetch_init(), 0, "copy engine + worker unavailable");
    prefetch_test::set_flags(prefetch_test::PRE_FIX_SUBMIT);
    let o = stress_mix(STRESS_NEG_BUDGET_S, neg_child_line);
    print_line(&format!(
        "[LAIATH] STRESS_NEG_CHILD path={} mix={STRESS_MIX} seconds={} stages={} prod_launches={} worker_copies={} hang=0 errors={}",
        prefetch_test::submit_path(),
        o.secs,
        o.stages,
        o.prod_launches,
        o.worker_copies,
        o.errors
    ));
    prefetch_test::set_flags(0);
    gpu.sync();
}

#[cfg(test)]
mod __laiath_dump {
    laiath_test_meta::dump_meta_test!();
}
