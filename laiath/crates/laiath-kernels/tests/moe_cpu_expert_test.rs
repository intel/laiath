// Copyright (C) 2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0

//! 10-20 CPU-side expert compute (plan §3.2 §C1/§C3/§C5): the SYCL export kernel
//! (`laiath_moe_cpu_export`) and combine kernel (`laiath_moe_cpu_combine`).
//!
//! Needs a GPU (fails at `GpuDevice::init` otherwise; never self-skips). Every
//! buffer is filled with distinct pseudo-random bytes and surrounded by sentinel
//! guards, so an equality can only come from the kernel under test and an
//! out-of-bounds write fails a guard check. Each case runs the kernel twice on
//! fresh copies of the same inputs and requires byte-identical outputs.
//!
//! Run:
//!   cargo test --offline -p laiath-kernels --features sycl \
//!     --test moe_cpu_expert_test -- --test-threads=1 --nocapture

#![cfg(feature = "sycl")]

use half::bf16;
use laiath_kernels::cpu_expert as cpu;
use laiath_kernels::cpu_expert::{CpuExpDescHdr, CpuExpResult};
use laiath_kernels::dequant::{
    laiath_esimd_dequant_matvec_q5_k_soa_batched_perbatch_scattered_m,
    laiath_esimd_dequant_matvec_q6_k_soa_batched_perbatch_scattered_m,
    laiath_esimd_moe_gate_up_swiglu_q4k_soa_fused_scattered_m, laiath_moe_scattered_weighted_accum_bf16_m,
};
use std::sync::atomic::{AtomicU32, Ordering};
use std::time::{Duration, Instant};
use laiath_kernels::gpu::{
    raw_free_tracked, raw_malloc_device_only, raw_memcpy_d2h, raw_memcpy_h2d, raw_moe_cpu_combine,
    raw_moe_cpu_export, GpuDevice, HostBuffer,
};

const HIDDEN: usize = 2048;
const FF: usize = 512;
const N_USED: usize = 8;
const SEQ_CAP: usize = 6;
const CAP_SLOTS: usize = SEQ_CAP * N_USED;
const HDR: usize = 32; // CpuExpDescHdr
const SLOT: usize = 120; // CpuExpSlot
const X_OFF: usize = HDR + CAP_SLOTS * SLOT;
const DESC_BYTES: usize = X_OFF + SEQ_CAP * HIDDEN * 4;
const GUARD: usize = 4096;
const SENTINEL: u8 = 0xA5;
const PTR_GUARD_WORDS: usize = 64;
// Q4_K gate/up (FF x HIDDEN), down HIDDEN x FF.
const NB_GU: usize = FF * HIDDEN / 256;
const NB_DOWN: usize = HIDDEN * FF / 256;

struct Rng(u64);
impl Rng {
    fn new(seed: u64) -> Self { Rng(seed.wrapping_mul(0x9E37_79B9_7F4A_7C15) | 1) }
    fn next(&mut self) -> u64 {
        self.0 ^= self.0 >> 12;
        self.0 ^= self.0 << 25;
        self.0 ^= self.0 >> 27;
        self.0.wrapping_mul(0x2545_F491_4F6C_DD1D)
    }
    fn below(&mut self, n: usize) -> usize { (self.next() % n as u64) as usize }
    /// Normal-range f32 in about [-4, 4] (never zero / denormal).
    fn f32n(&mut self) -> f32 {
        let m = (self.next() >> 40) as u32 & 0x7F_FFFF;
        let e = 125 + (self.next() % 4) as u32; // 2^-2 .. 2^1
        let s = (self.next() & 1) as u32;
        f32::from_bits((s << 31) | (e << 23) | m)
    }
}

fn dev_alloc(n: usize) -> *mut u8 {
    let p = raw_malloc_device_only(n);
    assert!(!p.is_null(), "raw_malloc_device_only({n}) returned null");
    p
}
fn h2d(dst: *mut u8, src: &[u8]) {
    assert_eq!(raw_memcpy_h2d(dst, src.as_ptr(), src.len()), 0, "raw_memcpy_h2d");
}
fn d2h(src: *const u8, n: usize) -> Vec<u8> {
    let mut v = vec![0u8; n];
    assert_eq!(raw_memcpy_d2h(v.as_mut_ptr(), src, n), 0, "raw_memcpy_d2h");
    v
}
fn host_slice(h: &HostBuffer) -> &mut [u8] {
    unsafe { std::slice::from_raw_parts_mut(h.as_mut_ptr(), h.size()) }
}
fn as_bytes<T: Copy>(v: &[T]) -> &[u8] {
    unsafe { std::slice::from_raw_parts(v.as_ptr() as *const u8, std::mem::size_of_val(v)) }
}
fn u64s(b: &[u8]) -> Vec<u64> {
    b.chunks_exact(8).map(|c| u64::from_le_bytes(c.try_into().unwrap())).collect()
}
fn rd_u32(b: &[u8], off: usize) -> u32 { u32::from_le_bytes(b[off..off + 4].try_into().unwrap()) }
fn wr_u32(b: &mut [u8], off: usize, v: u32) { b[off..off + 4].copy_from_slice(&v.to_le_bytes()); }

/// Plane offsets inside one expert record [gate | up | down] (moe_tier_ops_test.rs:375 / expert_plane_offsets).
fn plane_offs(dtype: u32) -> (Vec<u64>, usize) {
    let gl = NB_GU * 144;
    let mut v = Vec::new();
    for base in [0, gl] {
        let nb = NB_GU;
        v.extend([base, base + nb * 2, base + nb * 4, base + nb * 16]);
    }
    let b = 2 * gl;
    let nb = NB_DOWN;
    let dl = match dtype {
        13 => { v.extend([b, b + nb * 2, b + nb * 4, b + nb * 16, b + nb * 48]); nb * 176 }
        14 => { v.extend([b, b + nb * 128, b + nb * 192, b + nb * 208]); nb * 210 }
        _ => unreachable!(),
    };
    (v.into_iter().map(|x| x as u64).collect(), b + dl)
}

#[derive(Clone, Copy, Debug, PartialEq)]
enum Kind {
    /// Host-tier `malloc_host` slot (-> CPU).
    Host,
    /// VRAM-slab slot (-> GPU).
    Vram,
    /// Host request substituted by a VRAM expert (smoe resolve, base in the slab) (-> GPU).
    Subst,
    /// Host request re-pointed by the prefetch patch to the separate staging ring (RT-1) (-> GPU).
    Ring,
    /// Unmapped / idx < 0: every plane 0 (-> GPU, i.e. untouched).
    Null,
    /// Plane-0 pointer exactly `vram_hi` (half-open edge, outside the slab) (-> CPU).
    VramHiEdge,
    /// Plane-0 pointer exactly `ring_hi` (outside the ring) (-> CPU).
    RingHiEdge,
}
const KINDS: [Kind; 7] = [Kind::Host, Kind::Vram, Kind::Subst, Kind::Ring, Kind::Null, Kind::VramHiEdge, Kind::RingHiEdge];

fn is_cpu(k: Kind, select: bool) -> bool {
    select && matches!(k, Kind::Host | Kind::VramHiEdge | Kind::RingHiEdge)
}

struct Arena {
    slot_bytes: usize,
    vram: *mut u8,
    vram_n: usize,
    ring: *mut u8,
    ring_n: usize,
    host: HostBuffer,
    host_n: usize,
}
impl Arena {
    fn vram_range(&self) -> (u64, u64) { (self.vram as u64, self.vram as u64 + (self.vram_n * self.slot_bytes) as u64) }
    fn ring_range(&self) -> (u64, u64) { (self.ring as u64, self.ring as u64 + (self.ring_n * self.slot_bytes) as u64) }
}

/// One case's inputs: per-slot kind, base, expert id, weights, x.
struct Case {
    kinds: Vec<Kind>,
    bases: Vec<u64>,
    idx: Vec<i32>,
    wgt: Vec<f32>,
    x: Vec<f32>,
}

fn make_case(ar: &Arena, rng: &mut Rng, seq_len: usize, ring_slot_for_down: Option<usize>) -> Case {
    let n_total = seq_len * N_USED;
    let mut kinds: Vec<Kind> = (0..n_total).map(|_| KINDS[rng.below(KINDS.len())]).collect();
    // Every kind at least once (n_total >= 8 > 7), at a rotating position.
    for (k, &kind) in KINDS.iter().enumerate() {
        kinds[(k + seq_len) % n_total] = kind;
    }
    if let Some(s) = ring_slot_for_down {
        assert_eq!(kinds[s], Kind::Ring);
    }
    let (vlo, vhi) = ar.vram_range();
    let (_, rhi) = ar.ring_range();
    let sb = ar.slot_bytes as u64;
    let mut bases = Vec::new();
    let mut idx = Vec::new();
    for (s, &k) in kinds.iter().enumerate() {
        let host_e = rng.below(100) as i32; // host-tier experts 0..99, VRAM experts 100..199
        let (b, e) = match k {
            Kind::Host => (ar.host.as_ptr() as u64 + rng.below(ar.host_n) as u64 * sb, host_e),
            Kind::Vram => (vlo + rng.below(ar.vram_n) as u64 * sb, 100 + rng.below(100) as i32),
            Kind::Subst => (vlo + rng.below(ar.vram_n) as u64 * sb, host_e),
            Kind::Ring => {
                let r = if Some(s) == ring_slot_for_down { 1 } else { rng.below(ar.ring_n) };
                (ar.ring as u64 + r as u64 * sb, host_e)
            }
            Kind::Null => (0, if rng.below(2) == 0 { -1 } else { 200 + rng.below(56) as i32 }),
            Kind::VramHiEdge => (vhi, host_e),
            Kind::RingHiEdge => (rhi, host_e),
        };
        bases.push(b);
        idx.push(e);
    }
    let wgt = (0..n_total).map(|_| rng.f32n()).collect();
    let x = (0..seq_len * HIDDEN).map(|_| rng.f32n()).collect();
    Case { kinds, bases, idx, wgt, x }
}

/// Resolved arrays `ptrs[p * n_total + s]` exactly as the resolve / smoe / prefetch patch write them.
fn resolved(c: &Case, offs: &[u64]) -> Vec<u64> {
    let n_total = c.bases.len();
    let mut v = vec![0u64; offs.len() * n_total];
    for (p, &o) in offs.iter().enumerate() {
        for (s, &b) in c.bases.iter().enumerate() {
            v[p * n_total + s] = if b != 0 { b + o } else { 0 };
        }
    }
    v
}

struct ExportOut {
    rc: i32,
    desc: Vec<u8>,
    ptrs: Vec<u64>,
}

#[allow(clippy::too_many_arguments)]
fn run_export(
    gpu: &GpuDevice, ar: &Arena, c: &Case, offs: &[u64], seq_len: usize, select: bool, seq: u32, dtype: u32,
) -> ExportOut {
    let n_total = c.bases.len();
    let n_planes = offs.len();
    let ptr_words = 13 * n_total + PTR_GUARD_WORDS;
    let guard_word = u64::from_le_bytes([SENTINEL; 8]);
    let mut ptr_img = vec![guard_word; ptr_words];
    ptr_img[..n_planes * n_total].copy_from_slice(&resolved(c, offs));
    let dptrs = dev_alloc(ptr_words * 8);
    h2d(dptrs, as_bytes(&ptr_img));
    let didx = dev_alloc(n_total * 4);
    h2d(didx, as_bytes(&c.idx));
    let dwgt = dev_alloc(n_total * 4);
    h2d(dwgt, as_bytes(&c.wgt));
    let dx = dev_alloc(seq_len * HIDDEN * 4);
    h2d(dx, as_bytes(&c.x));

    let desc = HostBuffer::new(DESC_BYTES + GUARD).expect("desc HostBuffer");
    let d = host_slice(&desc);
    d.fill(SENTINEL);
    // Host-written header (§C1, `begin`): old seq of this parity, a stale n_slots, the shape.
    for (i, v) in [seq.wrapping_sub(2), 0xDEAD_BEEF, seq_len as u32, HIDDEN as u32, FF as u32, dtype, 0, CAP_SLOTS as u32]
        .into_iter()
        .enumerate()
    {
        wr_u32(d, 4 * i, v);
    }
    gpu.sync();
    let rc = raw_moe_cpu_export(
        dptrs as *mut u64, n_planes, n_total, didx as *const i32, dwgt as *const f32, dx as *const f32,
        seq_len, HIDDEN, ar.vram_range(), ar.ring_range(), select, desc.as_mut_ptr(), seq,
    );
    gpu.sync();
    let out = ExportOut { rc, desc: host_slice(&desc).to_vec(), ptrs: u64s(&d2h(dptrs, ptr_words * 8)) };
    for (p, n) in [(dptrs, ptr_words * 8), (didx, n_total * 4), (dwgt, n_total * 4), (dx, seq_len * HIDDEN * 4)] {
        raw_free_tracked(p, n);
    }
    out
}

/// Checks one export against the §C3 reference; returns (n_cpu, n_gpu).
fn check_export(o: &ExportOut, c: &Case, offs: &[u64], seq_len: usize, select: bool, seq: u32, dtype: u32, what: &str) -> (usize, usize) {
    assert_eq!(o.rc, 0, "{what}: export rc");
    let n_total = c.bases.len();
    let n_planes = offs.len();
    let d = &o.desc;
    // Header: seq published, n_slots, host-written fields untouched.
    let want_cpu: Vec<usize> = (0..n_total).filter(|&s| is_cpu(c.kinds[s], select)).collect();
    assert_eq!(rd_u32(d, 0), seq, "{what}: seq not published");
    assert_eq!(rd_u32(d, 4) as usize, want_cpu.len(), "{what}: n_slots");
    for (i, v) in [seq_len as u32, HIDDEN as u32, FF as u32, dtype, 0, CAP_SLOTS as u32].into_iter().enumerate() {
        assert_eq!(rd_u32(d, 8 + 4 * i), v, "{what}: header field {} changed", i + 2);
    }
    // Slot records, ascending s.
    let src = resolved(c, offs);
    for (k, &s) in want_cpu.iter().enumerate() {
        let r = &d[HDR + k * SLOT..HDR + (k + 1) * SLOT];
        assert_eq!(rd_u32(r, 0) as usize, s / N_USED, "{what}: slot {k} tok");
        assert_eq!(rd_u32(r, 4) as usize, s % N_USED, "{what}: slot {k} j");
        assert_eq!(rd_u32(r, 8), c.idx[s] as u32, "{what}: slot {k} expert");
        assert_eq!(rd_u32(r, 12), c.wgt[s].to_bits(), "{what}: slot {k} weight != topk_wgt[s]");
        let planes = u64s(&r[16..]);
        for p in 0..13 {
            let want = if p < n_planes { src[p * n_total + s] } else { 0 };
            assert_eq!(planes[p], want, "{what}: slot {k} (s={s}) plane {p}");
        }
    }
    assert!(
        d[HDR + want_cpu.len() * SLOT..X_OFF].iter().all(|&b| b == SENTINEL),
        "{what}: write past n_slots records"
    );
    // x rows exact, nothing after seq_len * hidden.
    let xb = as_bytes(&c.x);
    assert_eq!(&d[X_OFF..X_OFF + xb.len()], xb, "{what}: x rows");
    assert!(d[X_OFF + xb.len()..].iter().all(|&b| b == SENTINEL), "{what}: write past x rows / desc end");
    // Resolved arrays: CPU slots nulled on every plane, every other entry unchanged, guards intact.
    let guard_word = u64::from_le_bytes([SENTINEL; 8]);
    for p in 0..n_planes {
        for s in 0..n_total {
            let want = if is_cpu(c.kinds[s], select) { 0 } else { src[p * n_total + s] };
            assert_eq!(o.ptrs[p * n_total + s], want, "{what}: ptrs[{p}][{s}] kind {:?}", c.kinds[s]);
        }
    }
    assert!(o.ptrs[n_planes * n_total..].iter().all(|&w| w == guard_word), "{what}: ptrs write past n_planes * n_total");
    (want_cpu.len(), n_total - want_cpu.len())
}

/// GPU down projection of one slot through its post-export Q6_K down planes (n_batch = m = 1).
fn gpu_down_row(gpu: &GpuDevice, ptrs: &[u64], n_total: usize, s: usize) -> Vec<f32> {
    let planes: Vec<u64> = (8..12).map(|p| ptrs[p * n_total + s]).collect();
    assert!(planes.iter().all(|&v| v != 0), "ring slot planes nulled");
    let dpl = dev_alloc(4 * 8);
    h2d(dpl, as_bytes(&planes));
    let act = vec![1.0f32; FF];
    let dact = dev_alloc(FF * 4);
    h2d(dact, as_bytes(&act));
    let dout = dev_alloc(HIDDEN * 4);
    h2d(dout, &vec![0u8; HIDDEN * 4]);
    gpu.sync();
    let pp = dpl as *const *const u8;
    let rc = unsafe {
        laiath_esimd_dequant_matvec_q6_k_soa_batched_perbatch_scattered_m(
            pp, pp.add(1), pp.add(2), pp.add(3), dact as *const f32, dout as *mut f32,
            HIDDEN as i32, FF as i32, 1, 1,
        )
    };
    assert_eq!(rc, 0, "q6k down scattered_m rc");
    gpu.sync();
    let out: Vec<f32> = d2h(dout, HIDDEN * 4).chunks_exact(4).map(|c| f32::from_le_bytes(c.try_into().unwrap())).collect();
    for (p, n) in [(dpl, 32), (dact, FF * 4), (dout, HIDDEN * 4)] {
        raw_free_tracked(p, n);
    }
    out
}

#[laiath_test_macros::laiath_test(
    wl="ALL", suite="CI", tier="T2", status="active", needs_gpu="inference",
    model="model-agnostic", feature="cpu-expert", exe="none", api="none",
    judgment="deterministic-assert",
)]
#[test]
fn cpu_export_selection_matrix() {
    let gpu = GpuDevice::init().expect("GPU init");
    let (offs14, slot_bytes) = plane_offs(14);
    let (offs13, slot_bytes13) = plane_offs(13);
    let slot_bytes = slot_bytes.max(slot_bytes13);
    // Synthetic VRAM slab and a SEPARATE device allocation for the prefetch staging ring
    // (PrefetchOverlay::try_new: raw_malloc_device_only(2P x slot_bytes), P = 1 here). Each
    // allocation has one spare slot past its range, so the `*_hi` edge pointers lie inside their
    // own allocation and can never fall into the other range (two allocations may be adjacent).
    let ar = Arena {
        slot_bytes,
        vram: dev_alloc(5 * slot_bytes),
        vram_n: 4,
        ring: dev_alloc(3 * slot_bytes),
        ring_n: 2,
        host: HostBuffer::new(4 * slot_bytes).expect("host tier HostBuffer"),
        host_n: 4,
    };
    let (rlo, rhi) = ar.ring_range();
    let (vlo, vhi) = ar.vram_range();
    assert!(rhi <= vlo || rlo >= vhi, "ring must lie outside the slab");
    // Ring slot 1 down planes: real Q6_K data (ql = 0x11, qh = 0, scales = 1, d = f16 1.0), so the
    // GPU down row of a ring-patched slot is computable and non-zero.
    {
        let nb = NB_DOWN;
        let mut down = vec![0u8; nb * 210];
        down[..nb * 128].fill(0x11);
        down[nb * 192..nb * 208].fill(1);
        for c in down[nb * 208..].chunks_exact_mut(2) {
            c.copy_from_slice(&half::f16::from_f32(1.0).to_bits().to_le_bytes());
        }
        h2d(unsafe { ar.ring.add(slot_bytes + offs14[8] as usize) }, &down);
        gpu.sync();
    }

    let mut rng = Rng::new(0xC0E1);
    let mut seq = 7u32;
    let mut rows = 0usize;
    for (dtype, offs) in [(14u32, &offs14), (13u32, &offs13)] {
        for seq_len in [1usize, 3, 6] {
            let n_total = seq_len * N_USED;
            // The slot make_case forces to Kind::Ring (KINDS index 3); it uses ring slot 1 (real data).
            let ring_s = (dtype == 14).then_some((3 + seq_len) % n_total);
            let c = make_case(&ar, &mut rng, seq_len, ring_s);
            for select in [true, false] {
                let what = format!("dtype={dtype} seq_len={seq_len} select={}", select as u8);
                let a = run_export(&gpu, &ar, &c, offs, seq_len, select, seq, dtype);
                let (n_cpu, n_gpu) = check_export(&a, &c, offs, seq_len, select, seq, dtype, &what);
                // Same inputs again: byte-identical outputs (determinism).
                let b = run_export(&gpu, &ar, &c, offs, seq_len, select, seq, dtype);
                assert_eq!(a.desc, b.desc, "{what}: desc differs between two runs");
                assert_eq!(a.ptrs, b.ptrs, "{what}: ptrs differ between two runs");
                if !select {
                    assert_eq!(n_cpu, 0, "{what}: select=0 must export no slot");
                }
                if let (Some(s), true) = (ring_s, select) {
                    let y = gpu_down_row(&gpu, &a.ptrs, n_total, s);
                    let nz = y.iter().filter(|v| v.is_finite() && **v != 0.0).count();
                    assert_eq!(nz, HIDDEN, "{what}: ring-patched slot's GPU down row has {nz}/{HIDDEN} non-zero finite entries");
                    eprintln!("[cpu_export] {what} ring_slot={s} gpu_down_row[0]={} nonzero={nz}", y[0]);
                }
                let kinds: Vec<String> = KINDS.iter().map(|k| format!("{k:?}={}", c.kinds.iter().filter(|x| *x == k).count())).collect();
                eprintln!("[cpu_export] {what} n_total={n_total} cpu={n_cpu} gpu={n_gpu} {} ok", kinds.join(","));
                seq += 1;
                rows += 1;
            }
        }
    }

    // Guards: nothing submitted (seq not touched) on a header mismatch, n_total > cap_slots,
    // a device-memory desc, an inverted range or seq == 0.
    {
        let n_total = N_USED;
        // Sized for the largest n_total any guard call passes, so a guard that wrongly accepted
        // would still stay in bounds (and then fail on the seq check below).
        let ptr_bytes = 13 * (CAP_SLOTS + N_USED) * 8;
        let dptrs = dev_alloc(ptr_bytes);
        h2d(dptrs, &vec![0u8; ptr_bytes]);
        let iw_bytes = (CAP_SLOTS + N_USED) * 4;
        let x_bytes = 3 * HIDDEN * 4;
        let didx = dev_alloc(iw_bytes);
        let dwgt = dev_alloc(iw_bytes);
        let dx = dev_alloc(x_bytes);
        let desc = HostBuffer::new(DESC_BYTES).expect("desc");
        let d = host_slice(&desc);
        d.fill(0);
        for (i, v) in [5u32, 0, 1, HIDDEN as u32, FF as u32, 14, 0, CAP_SLOTS as u32].into_iter().enumerate() {
            wr_u32(d, 4 * i, v);
        }
        let call = |n_total: usize, seq_len: usize, ring: (u64, u64), desc_p: *mut u8, seq: u32| {
            raw_moe_cpu_export(
                dptrs as *mut u64, 12, n_total, didx as *const i32, dwgt as *const f32, dx as *const f32, seq_len,
                HIDDEN, ar.vram_range(), ring, true, desc_p, seq,
            )
        };
        assert_eq!(call(3 * n_total, 3, (0, 0), desc.as_mut_ptr(), 9), -1, "header seq_len mismatch");
        assert_eq!(call(CAP_SLOTS + N_USED, 1, (0, 0), desc.as_mut_ptr(), 9), -1, "n_total > cap_slots");
        assert_eq!(call(n_total, 1, (2, 1), desc.as_mut_ptr(), 9), -1, "ring_lo > ring_hi");
        assert_eq!(call(n_total, 1, (0, 0), desc.as_mut_ptr(), 0), -1, "seq == 0");
        assert_eq!(call(2 * n_total + 1, 2, (0, 0), desc.as_mut_ptr(), 9), -1, "n_total % seq_len");
        assert_eq!(call(n_total, 1, (0, 0), dx, 9), -1, "device desc");
        gpu.sync();
        assert_eq!(rd_u32(host_slice(&desc), 0), 5, "a rejected call wrote seq");
        for (p, n) in [(dptrs, ptr_bytes), (didx, iw_bytes), (dwgt, iw_bytes), (dx, x_bytes)] {
            raw_free_tracked(p, n);
        }
    }
    raw_free_tracked(ar.vram, 5 * slot_bytes);
    raw_free_tracked(ar.ring, 3 * slot_bytes);
    eprintln!("[LAIATH] CPU_EXPORT rows={rows} kinds=host,vram,subst,ring,null,vram_hi_edge,ring_hi_edge ok=1");
}

#[laiath_test_macros::laiath_test(
    wl="ALL", suite="CI", tier="T2", status="active", needs_gpu="inference",
    model="model-agnostic", feature="cpu-expert", exe="none", api="none",
    judgment="deterministic-assert",
)]
#[test]
fn cpu_combine_exact() {
    let gpu = GpuDevice::init().expect("GPU init");
    let mut rng = Rng::new(0xC0B1);
    let tail = 64usize; // accum elements past seq_len * hidden (must stay untouched)
    for seq_len in [1usize, 3, 6] {
        let n = seq_len * HIDDEN;
        // accum: bf16 values; first two pairs are exact RNE ties (1.0 + 2^-8 -> 1.0, 0x3F81 + 2^-8 -> 0x3F82).
        let mut acc: Vec<u16> = (0..n + tail).map(|_| bf16::from_f32(rng.f32n()).to_bits()).collect();
        let res = HostBuffer::new(8 + (n + tail) * 4).expect("result HostBuffer");
        let mut y: Vec<f32> = (0..n).map(|_| rng.f32n()).collect();
        acc[0] = 0x3F80;
        y[0] = 2f32.powi(-8);
        acc[1] = 0x3F81;
        y[1] = 2f32.powi(-8);
        acc[2] = 0xBF80;
        y[2] = 1.0; // exact cancellation -> +0
        {
            let r = host_slice(&res);
            r[..8].copy_from_slice(&[0u8; 8]);
            r[8..8 + n * 4].copy_from_slice(as_bytes(&y));
            for c in r[8 + n * 4..].chunks_exact_mut(4) {
                c.copy_from_slice(&f32::NAN.to_le_bytes()); // never read
            }
        }
        let want: Vec<u16> = (0..n + tail)
            .map(|i| if i < n { bf16::from_f32(bf16::from_bits(acc[i]).to_f32() + y[i]).to_bits() } else { acc[i] })
            .collect();
        assert_eq!(want[0], 0x3F80);
        assert_eq!(want[1], 0x3F82);
        let mut outs = Vec::new();
        for _ in 0..2 {
            let dacc = dev_alloc((n + tail) * 2);
            h2d(dacc, as_bytes(&acc));
            gpu.sync();
            let yp = unsafe { res.as_ptr().add(8) } as *const f32;
            assert_eq!(raw_moe_cpu_combine(yp, dacc as *mut u16, HIDDEN, seq_len), 0, "combine rc");
            gpu.sync();
            let got: Vec<u16> = d2h(dacc, (n + tail) * 2).chunks_exact(2).map(|c| u16::from_le_bytes([c[0], c[1]])).collect();
            raw_free_tracked(dacc, (n + tail) * 2);
            outs.push(got);
        }
        for (run, got) in outs.iter().enumerate() {
            if let Some(i) = (0..n + tail).find(|&i| got[i] != want[i]) {
                panic!(
                    "seq_len={seq_len} run {run}: accum[{i}] = {:#06x}, want {:#06x} (acc {:#06x} y {})",
                    got[i], want[i], acc[i], if i < n { y[i] } else { f32::NAN }
                );
            }
        }
        assert_eq!(outs[0], outs[1], "seq_len={seq_len}: two runs differ");
        eprintln!("[cpu_combine] seq_len={seq_len} n={n} tail={tail} exact ok");
    }
    // Guards: null / host-only (non-USM) pointers and zero dims rejected.
    let dacc = dev_alloc(HIDDEN * 2);
    let yv = vec![0f32; HIDDEN];
    assert_eq!(raw_moe_cpu_combine(std::ptr::null(), dacc as *mut u16, HIDDEN, 1), -1);
    assert_eq!(raw_moe_cpu_combine(yv.as_ptr(), dacc as *mut u16, HIDDEN, 1), -1, "non-USM y");
    assert_eq!(raw_moe_cpu_combine(yv.as_ptr(), dacc as *mut u16, 0, 1), -1);
    gpu.sync();
    raw_free_tracked(dacc, HIDDEN * 2);
    eprintln!("[LAIATH] CPU_COMBINE seq_len=1,3,6 bitexact=1 ok=1");
}

// ======================================================================================
// WP-Ka2: rows that need the CPU math (laiath_cpu_expert_eval) and the pool (WP-C1 / WP-C2).
// CPU_VS_GPU, LAYER_EMU (+ M invariance), CPU_RACE.
// ======================================================================================

/// One expert record [gate | up | down] of random quant bytes with sane f16 scale planes
/// (outputs stay in a range where the SwiGLU does not saturate).
fn gen_record(dt: u32, rng: &mut Rng) -> Vec<u8> {
    let (offs, sb) = plane_offs(dt);
    let mut r: Vec<u8> = (0..sb).map(|_| (rng.next() >> 24) as u8).collect();
    fn half_plane(r: &mut [u8], off: u64, nb: usize, rng: &mut Rng) {
        let o = off as usize;
        for c in r[o..o + 2 * nb].chunks_exact_mut(2) {
            let v = ((rng.next() >> 40) as f32 / (1u64 << 24) as f32 + 0.25) * 0.0004;
            c.copy_from_slice(&half::f16::from_f32(v).to_bits().to_le_bytes());
        }
    }
    for p in [0usize, 1, 4, 5] {
        half_plane(&mut r, offs[p], NB_GU, rng);
    }
    if dt == 13 {
        half_plane(&mut r, offs[8], NB_DOWN, rng);
        half_plane(&mut r, offs[9], NB_DOWN, rng);
    } else {
        half_plane(&mut r, offs[11], NB_DOWN, rng);
        let o = offs[10] as usize;
        for b in r[o..o + 16 * NB_DOWN].iter_mut() {
            *b = (((rng.next() >> 30) % 41) as i32 - 20) as i8 as u8;
        }
    }
    r
}

fn rel_l2(a: &[f32], b: &[f32]) -> f64 {
    assert_eq!(a.len(), b.len());
    let (mut num, mut den) = (0f64, 0f64);
    for (x, y) in a.iter().zip(b) {
        num += (*x as f64 - *y as f64).powi(2);
        den += (*y as f64).powi(2);
    }
    (num / den.max(1e-300)).sqrt()
}
fn f32s(b: &[u8]) -> Vec<f32> {
    b.chunks_exact(4).map(|c| f32::from_le_bytes(c.try_into().unwrap())).collect()
}
fn bf16s(b: &[u8]) -> Vec<f32> {
    b.chunks_exact(2).map(|c| bf16::from_bits(u16::from_le_bytes([c[0], c[1]])).to_f32()).collect()
}
fn test_cpus(n: usize) -> Vec<i32> {
    let avail = std::thread::available_parallelism().map(|v| v.get()).unwrap_or(1);
    if avail <= 1 {
        return vec![0];
    }
    let n = n.min(avail - 1);
    ((avail - n)..avail).map(|c| c as i32).collect()
}

/// Stops the pool (and clears the hold flag) on every exit path.
struct PoolGuard;
impl Drop for PoolGuard {
    fn drop(&mut self) {
        cpu::pool_hold(false);
        cpu::pool_stop();
    }
}

/// Two parity descriptors + two result buffers in pinned host USM (what the engine allocates).
struct Win {
    desc: [HostBuffer; 2],
    res: [HostBuffer; 2],
}
impl Win {
    fn new() -> Self {
        let mk = |n: usize| {
            let h = HostBuffer::new(n).expect("window HostBuffer");
            host_slice(&h).fill(0);
            h
        };
        let rb = 8 + SEQ_CAP * HIDDEN * 4;
        Win { desc: [mk(DESC_BYTES), mk(DESC_BYTES)], res: [mk(rb), mk(rb)] }
    }
    fn dptr(&self, p: usize) -> *mut CpuExpDescHdr { self.desc[p].as_mut_ptr() as *mut CpuExpDescHdr }
    fn rptr(&self, p: usize) -> *mut CpuExpResult { self.res[p].as_mut_ptr() as *mut CpuExpResult }
    /// Host-written header of window `seq` (`begin`): old seq of this parity, stale n_slots, the shape.
    fn begin(&self, seq: u32, seq_len: usize, dt: u32, numerics: u32) {
        let d = host_slice(&self.desc[(seq & 1) as usize]);
        for (i, v) in [seq.wrapping_sub(2), 0xDEAD_BEEF, seq_len as u32, HIDDEN as u32, FF as u32, dt, numerics, CAP_SLOTS as u32]
            .into_iter()
            .enumerate()
        {
            wr_u32(d, 4 * i, v);
        }
    }
    fn arm(&self, seq: u32) {
        unsafe { cpu::pool_arm([self.dptr(0), self.dptr(1)], [self.rptr(0), self.rptr(1)], seq).expect("pool_arm") };
    }
    fn done_seq(&self, p: usize) -> u32 {
        unsafe { AtomicU32::from_ptr(&mut (*self.rptr(p)).done_seq).load(Ordering::Acquire) }
    }
    fn n_rows(&self, p: usize) -> u32 { unsafe { (*self.rptr(p)).n_rows } }
    fn wait_done(&self, seq: u32, timeout: Duration) {
        let p = (seq & 1) as usize;
        let t0 = Instant::now();
        while self.done_seq(p) != seq {
            assert!(t0.elapsed() < timeout, "CPU window {seq} not done after {timeout:?} (done_seq={})", self.done_seq(p));
            std::hint::spin_loop();
        }
    }
    fn y_ptr(&self, p: usize) -> *const f32 { unsafe { (self.rptr(p) as *const u8).add(8) as *const f32 } }
    fn y(&self, p: usize, n: usize) -> Vec<f32> { unsafe { std::slice::from_raw_parts(self.y_ptr(p), n).to_vec() } }
}

/// GPU gate/up + SwiGLU, down and (optionally) the weighted bf16 accumulate over resolved plane
/// arrays `dptrs[p * n_total + s]` (device). `n_total = n_used * seq_len`; null planes are skipped.
#[allow(clippy::too_many_arguments)]
fn gpu_forward(
    dptrs: *mut u64, dt: u32, n_total: usize, n_used: usize, seq_len: usize, dx: *mut u8, dact: *mut u8, ddown: *mut u8,
    accum: Option<(*mut u8, *mut u8)>,
) {
    let a = |p: usize| unsafe { dptrs.add(p * n_total) } as *const *const u8;
    let rc = unsafe {
        laiath_esimd_moe_gate_up_swiglu_q4k_soa_fused_scattered_m(
            a(0), a(1), a(2), a(3), a(4), a(5), a(6), a(7), dx as *const f32, dact as *mut f32, FF as i32, HIDDEN as i32,
            n_used as i32, seq_len as i32,
        )
    };
    assert_eq!(rc, 0, "gate/up scattered_m rc");
    let rc = unsafe {
        match dt {
            13 => laiath_esimd_dequant_matvec_q5_k_soa_batched_perbatch_scattered_m(
                a(8), a(9), a(10), a(11), a(12), dact as *const f32, ddown as *mut f32, HIDDEN as i32, FF as i32,
                n_used as i32, seq_len as i32,
            ),
            14 => laiath_esimd_dequant_matvec_q6_k_soa_batched_perbatch_scattered_m(
                a(8), a(9), a(10), a(11), dact as *const f32, ddown as *mut f32, HIDDEN as i32, FF as i32, n_used as i32,
                seq_len as i32,
            ),
            _ => unreachable!(),
        }
    };
    assert_eq!(rc, 0, "down scattered_m rc");
    if let Some((dwgt, dacc)) = accum {
        let rc = unsafe {
            laiath_moe_scattered_weighted_accum_bf16_m(
                ddown as *const f32, dwgt as *const f32, dacc as *mut u16, HIDDEN as i32, n_used as i32, seq_len as i32,
            )
        };
        assert_eq!(rc, 0, "weighted accum rc");
    }
}

/// Fills a window buffer (header | slots | x) for the single-thread CPU eval.
fn fill_desc(buf: &mut [u8], dt: u32, numerics: u32, seq_len: usize, slots: &[(u32, u32, u32, f32, Vec<u64>)], x: &[f32]) {
    buf.fill(0);
    for (i, v) in [1u32, slots.len() as u32, seq_len as u32, HIDDEN as u32, FF as u32, dt, numerics, CAP_SLOTS as u32]
        .into_iter()
        .enumerate()
    {
        wr_u32(buf, 4 * i, v);
    }
    for (k, (tok, j, e, w, planes)) in slots.iter().enumerate() {
        let r = HDR + k * SLOT;
        wr_u32(buf, r, *tok);
        wr_u32(buf, r + 4, *j);
        wr_u32(buf, r + 8, *e);
        wr_u32(buf, r + 12, w.to_bits());
        for (p, v) in planes.iter().enumerate() {
            buf[r + 16 + 8 * p..r + 24 + 8 * p].copy_from_slice(&v.to_le_bytes());
        }
    }
    buf[X_OFF..X_OFF + x.len() * 4].copy_from_slice(as_bytes(x));
}

#[laiath_test_macros::laiath_test(
    wl="ALL", suite="CI", tier="T2", status="active", needs_gpu="inference",
    model="model-agnostic", feature="cpu-expert", exe="none", api="none",
    judgment="deterministic-assert",
)]
#[test]
fn cpu_vs_gpu_per_expert() {
    assert!(cpu::isa_ok(), "CPU expert needs avx2+fma+f16c+avxvnni");
    let gpu = GpuDevice::init().expect("GPU init");
    let mut rng = Rng::new(0xC0DE);
    let n_experts = 4usize;
    let mut rep = [(0f64, 0usize); 2]; // [int8, f32]: (max rel-L2, n)
    let desc = HostBuffer::new(DESC_BYTES).expect("desc");
    for dt in [13u32, 14] {
        let (offs, sb) = plane_offs(dt);
        let n_planes = offs.len();
        for e in 0..n_experts {
            let rec = gen_record(dt, &mut rng);
            let x: Vec<f32> = (0..HIDDEN).map(|_| rng.f32n()).collect();
            let host_planes: Vec<u64> = offs.iter().map(|o| rec.as_ptr() as u64 + o).collect();
            let dev = dev_alloc(sb);
            h2d(dev, &rec);
            let dev_ptrs: Vec<u64> = offs.iter().map(|o| dev as u64 + o).collect();
            let dptrs = dev_alloc(n_planes * 8);
            h2d(dptrs, as_bytes(&dev_ptrs));
            let dx = dev_alloc(HIDDEN * 4);
            h2d(dx, as_bytes(&x));
            let dact = dev_alloc(FF * 4);
            let ddown = dev_alloc(HIDDEN * 4);
            gpu.sync();
            gpu_forward(dptrs as *mut u64, dt, 1, 1, 1, dx, dact, ddown, None);
            gpu.sync();
            let z_gpu = f32s(&d2h(ddown, HIDDEN * 4));
            assert!(z_gpu.iter().all(|v| v.is_finite()) && z_gpu.iter().any(|v| *v != 0.0), "dt={dt} e={e}: GPU output degenerate");
            for (mi, numerics) in [cpu::NUM_INT8, cpu::NUM_F32].into_iter().enumerate() {
                let mut planes = host_planes.clone();
                planes.resize(13, 0);
                fill_desc(host_slice(&desc), dt, numerics, 1, &[(0, 0, e as u32, 1.0, planes)], &x);
                let mut y = vec![0f32; HIDDEN];
                unsafe { cpu::cpu_expert_eval(desc.as_ptr() as *const CpuExpDescHdr, &mut y).expect("cpu eval") };
                let r = rel_l2(&y, &z_gpu);
                eprintln!("[cpu_vs_gpu] dt={dt} expert={e} numerics={} rel_l2={r:.3e}", ["int8", "f32"][mi]);
                rep[mi].0 = rep[mi].0.max(r);
                rep[mi].1 += 1;
            }
            for (p, n) in [(dev, sb), (dptrs, n_planes * 8), (dx, HIDDEN * 4), (dact, FF * 4), (ddown, HIDDEN * 4)] {
                raw_free_tracked(p, n);
            }
        }
    }
    let mut all_ok = true;
    for (mi, (name, bound, bound_s)) in [("int8", 4e-2f64, "4e-2"), ("f32", 5e-3, "5e-3")].into_iter().enumerate() {
        let (mx, n) = rep[mi];
        let ok = mx <= bound;
        all_ok &= ok;
        eprintln!("[LAIATH] CPU_VS_GPU mode={name} rel_l2_max={mx:.3e} max={bound_s} n={n} ok={}", ok as u8);
    }
    assert!(all_ok, "CPU_VS_GPU bound exceeded");
}

/// Synthetic layer: `NH` host-tier experts (pinned host USM) + `NV` VRAM-slab experts of one down dtype.
const NH: usize = 6;
const NV: usize = 6;
struct Layer {
    dt: u32,
    offs: Vec<u64>,
    sb: usize,
    host: HostBuffer,
    vram: *mut u8,
}
impl Layer {
    fn new(dt: u32, rng: &mut Rng) -> Self {
        let (offs, sb) = plane_offs(dt);
        let host = HostBuffer::new(NH * sb).expect("host tier");
        let vram = dev_alloc(NV * sb);
        for e in 0..NH + NV {
            let rec = gen_record(dt, rng);
            if e < NH {
                host_slice(&host)[e * sb..(e + 1) * sb].copy_from_slice(&rec);
            } else {
                h2d(unsafe { vram.add((e - NH) * sb) }, &rec);
            }
        }
        Layer { dt, offs, sb, host, vram }
    }
    fn base(&self, e: usize) -> u64 {
        if e < NH { self.host.as_ptr() as u64 + (e * self.sb) as u64 } else { self.vram as u64 + ((e - NH) * self.sb) as u64 }
    }
    fn vram_range(&self) -> (u64, u64) { (self.vram as u64, self.vram as u64 + (NV * self.sb) as u64) }
}
impl Drop for Layer {
    fn drop(&mut self) { raw_free_tracked(self.vram, NV * self.sb); }
}

/// Routing + inputs of one layer call: per token N_USED distinct experts (>= 2 host and >= 2 VRAM each).
struct LayerCase {
    seq_len: usize,
    idx: Vec<i32>,
    wgt: Vec<f32>,
    x: Vec<f32>,
    ptrs: Vec<u64>, // [p * n_total + s]
}
fn layer_case(l: &Layer, rng: &mut Rng, seq_len: usize) -> LayerCase {
    let n_total = seq_len * N_USED;
    let (mut idx, mut wgt) = (Vec::new(), Vec::new());
    for _ in 0..seq_len {
        let mut perm: Vec<usize> = (0..NH + NV).collect();
        for i in (1..perm.len()).rev() {
            perm.swap(i, rng.below(i + 1));
        }
        let raw: Vec<f32> = (0..N_USED).map(|_| rng.f32n().abs()).collect();
        let sum: f32 = raw.iter().sum();
        for j in 0..N_USED {
            idx.push(perm[j] as i32);
            wgt.push(raw[j] / sum);
        }
    }
    let x = (0..seq_len * HIDDEN).map(|_| rng.f32n()).collect();
    let mut ptrs = vec![0u64; l.offs.len() * n_total];
    for (p, &o) in l.offs.iter().enumerate() {
        for s in 0..n_total {
            ptrs[p * n_total + s] = l.base(idx[s] as usize) + o;
        }
    }
    LayerCase { seq_len, idx, wgt, x, ptrs }
}
/// Token `t` of a case as a seq_len=1 case on the same table.
fn token_case(c: &LayerCase, n_planes: usize, t: usize) -> LayerCase {
    let n_total = c.seq_len * N_USED;
    let mut ptrs = vec![0u64; n_planes * N_USED];
    for p in 0..n_planes {
        ptrs[p * N_USED..(p + 1) * N_USED].copy_from_slice(&c.ptrs[p * n_total + t * N_USED..p * n_total + (t + 1) * N_USED]);
    }
    LayerCase {
        seq_len: 1,
        idx: c.idx[t * N_USED..(t + 1) * N_USED].to_vec(),
        wgt: c.wgt[t * N_USED..(t + 1) * N_USED].to_vec(),
        x: c.x[t * HIDDEN..(t + 1) * HIDDEN].to_vec(),
        ptrs,
    }
}

struct DevSet {
    dptrs: *mut u8,
    didx: *mut u8,
    dwgt: *mut u8,
    dx: *mut u8,
    dact: *mut u8,
    ddown: *mut u8,
    dacc: *mut u8,
    n_planes: usize,
    n_total: usize,
    seq_len: usize,
}
impl DevSet {
    fn new(c: &LayerCase, n_planes: usize) -> Self {
        let n_total = c.seq_len * N_USED;
        let up = |b: &[u8]| {
            let d = dev_alloc(b.len());
            h2d(d, b);
            d
        };
        DevSet {
            dptrs: up(as_bytes(&c.ptrs)),
            didx: up(as_bytes(&c.idx)),
            dwgt: up(as_bytes(&c.wgt)),
            dx: up(as_bytes(&c.x)),
            dact: dev_alloc(n_total * FF * 4),
            ddown: dev_alloc(n_total * HIDDEN * 4),
            dacc: dev_alloc(c.seq_len * HIDDEN * 2),
            n_planes,
            n_total,
            seq_len: c.seq_len,
        }
    }
}
impl Drop for DevSet {
    fn drop(&mut self) {
        let (n, s) = (self.n_total, self.seq_len);
        for (p, b) in [
            (self.dptrs, self.n_planes * n * 8), (self.didx, n * 4), (self.dwgt, n * 4), (self.dx, s * HIDDEN * 4),
            (self.dact, n * FF * 4), (self.ddown, n * HIDDEN * 4), (self.dacc, s * HIDDEN * 2),
        ] {
            raw_free_tracked(p, b);
        }
    }
}

/// GPU-only routed layer (every expert through the GPU kernels) -> bf16 accumulator bytes.
fn layer_gpu_only(gpu: &GpuDevice, l: &Layer, c: &LayerCase) -> Vec<u8> {
    let d = DevSet::new(c, l.offs.len());
    gpu.sync();
    gpu_forward(d.dptrs as *mut u64, l.dt, d.n_total, N_USED, c.seq_len, d.dx, d.dact, d.ddown, Some((d.dwgt, d.dacc)));
    gpu.sync();
    d2h(d.dacc, c.seq_len * HIDDEN * 2)
}

/// One integrated call: export + null skip + GPU kernels + CPU pool window + combine, in the engine's order
/// (arm, export, GPU work, host join of done_seq, combine). Returns the bf16 accumulator bytes.
fn layer_emulated(gpu: &GpuDevice, l: &Layer, c: &LayerCase, win: &Win, seq: &mut u32, numerics: u32) -> Vec<u8> {
    let d = DevSet::new(c, l.offs.len());
    let s = *seq;
    *seq += 1;
    let p = (s & 1) as usize;
    gpu.sync();
    win.begin(s, c.seq_len, l.dt, numerics);
    win.arm(s);
    let rc = raw_moe_cpu_export(
        d.dptrs as *mut u64, l.offs.len(), d.n_total, d.didx as *const i32, d.dwgt as *const f32, d.dx as *const f32,
        c.seq_len, HIDDEN, l.vram_range(), (0, 0), true, win.dptr(p) as *mut u8, s,
    );
    assert_eq!(rc, 0, "export rc");
    gpu_forward(d.dptrs as *mut u64, l.dt, d.n_total, N_USED, c.seq_len, d.dx, d.dact, d.ddown, Some((d.dwgt, d.dacc)));
    win.wait_done(s, Duration::from_secs(30));
    assert!(win.n_rows(p) > 0, "window {s}: no CPU slot (case must hold host experts)");
    assert_eq!(raw_moe_cpu_combine(win.y_ptr(p), d.dacc as *mut u16, HIDDEN, c.seq_len), 0, "combine rc");
    gpu.sync();
    d2h(d.dacc, c.seq_len * HIDDEN * 2)
}

#[laiath_test_macros::laiath_test(
    wl="ALL", suite="CI", tier="T2", status="active", needs_gpu="inference",
    model="model-agnostic", feature="cpu-expert", exe="none", api="none",
    judgment="deterministic-assert",
)]
#[test]
fn layer_emu_vs_gpu_only() {
    assert!(cpu::isa_ok(), "CPU expert needs avx2+fma+f16c+avxvnni");
    let gpu = GpuDevice::init().expect("GPU init");
    let _g = PoolGuard;
    cpu::pool_start(&test_cpus(4), cpu::NUM_INT8).expect("pool_start");
    let win = Win::new();
    let mut seq = 1u32;
    let mut rng = Rng::new(0x1A7E);
    let layers = [Layer::new(13, &mut rng), Layer::new(14, &mut rng)];
    let mut all_ok = true;
    for seq_len in [1usize, 3, 6] {
        let mut worst = 0f64;
        for l in &layers {
            let c = layer_case(l, &mut rng, seq_len);
            let want = bf16s(&layer_gpu_only(&gpu, l, &c));
            for (mode, numerics) in [("int8", cpu::NUM_INT8), ("f32", cpu::NUM_F32)] {
                let got = bf16s(&layer_emulated(&gpu, l, &c, &win, &mut seq, numerics));
                let r = rel_l2(&got, &want);
                eprintln!("[layer_emu] dt={} seq_len={seq_len} mode={mode} rel_l2={r:.3e}", l.dt);
                worst = worst.max(r);
            }
        }
        let ok = worst <= 4e-2;
        all_ok &= ok;
        eprintln!("[LAIATH] LAYER_EMU seq_len={seq_len} rel_l2={worst:.3e} max=4e-2 ok={}", ok as u8);
    }
    assert!(all_ok, "LAYER_EMU bound exceeded");
}

/// Consecutive windows on one desc parity carry DIFFERENT data (3 rotating cases): a CPU pool that
/// reads the desc before the export's stores have all landed (seq visible, slots / x partly old)
/// computes a wrong window. `layer_emu_vs_gpu_only` alone misses it: its windows mostly repeat a
/// case, so a stale line equals the new one (iGPU: ~1 in 10 runs flaked, ~15% of these windows).
#[laiath_test_macros::laiath_test(
    wl="ALL", suite="CI", tier="T2", status="active", needs_gpu="inference",
    model="model-agnostic", feature="cpu-expert", exe="none", api="none",
    judgment="deterministic-assert",
)]
#[test]
fn layer_emu_rotating_cases_vs_gpu_only() {
    assert!(cpu::isa_ok(), "CPU expert needs avx2+fma+f16c+avxvnni");
    let gpu = GpuDevice::init().expect("GPU init");
    let _g = PoolGuard;
    cpu::pool_start(&test_cpus(4), cpu::NUM_INT8).expect("pool_start");
    let win = Win::new();
    let mut seq = 1u32;
    let mut rng = Rng::new(0x1A80);
    let layers = [Layer::new(13, &mut rng), Layer::new(14, &mut rng)];
    let (mut bad, mut total) = (0, 0);
    for seq_len in [1usize, 3, 6] {
        for l in &layers {
            let cases: Vec<LayerCase> = (0..3).map(|_| layer_case(l, &mut rng, seq_len)).collect();
            let wants: Vec<Vec<f32>> = cases.iter().map(|c| bf16s(&layer_gpu_only(&gpu, l, c))).collect();
            for numerics in [cpu::NUM_INT8, cpu::NUM_F32] {
                for i in 0..150 {
                    let k = i % 3;
                    let got = bf16s(&layer_emulated(&gpu, l, &cases[k], &win, &mut seq, numerics));
                    total += 1;
                    if rel_l2(&got, &wants[k]) > 4e-2 {
                        bad += 1;
                    }
                }
            }
        }
    }
    eprintln!("[LAIATH] LAYER_EMU_ROTATING bad={bad} of {total} ok={}", (bad == 0) as u8);
    assert_eq!(bad, 0, "{bad} of {total} windows differ from the GPU-only layer");
}

#[laiath_test_macros::laiath_test(
    wl="ALL", suite="CI", tier="T2", status="active", needs_gpu="inference",
    model="model-agnostic", feature="cpu-expert", exe="none", api="none",
    judgment="deterministic-assert",
)]
#[test]
fn layer_emu_m3_vs_3xm1_bitexact() {
    assert!(cpu::isa_ok(), "CPU expert needs avx2+fma+f16c+avxvnni");
    let gpu = GpuDevice::init().expect("GPU init");
    let _g = PoolGuard;
    cpu::pool_start(&test_cpus(4), cpu::NUM_INT8).expect("pool_start");
    let win = Win::new();
    let mut seq = 1u32;
    let mut rng = Rng::new(0x1A7F);
    let mut all_eq = true;
    for dt in [13u32, 14] {
        let l = Layer::new(dt, &mut rng);
        let c = layer_case(&l, &mut rng, 3);
        for (mode, numerics) in [("int8", cpu::NUM_INT8), ("f32", cpu::NUM_F32)] {
            let a3 = layer_emulated(&gpu, &l, &c, &win, &mut seq, numerics);
            for t in 0..3 {
                let a1 = layer_emulated(&gpu, &l, &token_case(&c, l.offs.len(), t), &win, &mut seq, numerics);
                let row = &a3[t * HIDDEN * 2..(t + 1) * HIDDEN * 2];
                let eq = row == &a1[..];
                if !eq {
                    let i = (0..HIDDEN).find(|&i| row[2 * i..2 * i + 2] != a1[2 * i..2 * i + 2]).unwrap();
                    eprintln!(
                        "[layer_emu_inv] dt={dt} mode={mode} token {t}: first diff at {i}: {:02x?} vs {:02x?}",
                        &row[2 * i..2 * i + 2], &a1[2 * i..2 * i + 2]
                    );
                }
                all_eq &= eq;
            }
            eprintln!("[layer_emu_inv] dt={dt} mode={mode} done all_eq_so_far={all_eq}");
        }
    }
    eprintln!(
        "[LAIATH] LAYER_EMU_INVARIANCE modes=int8,f32 m3_vs_3xm1={} ok={}",
        if all_eq { "bitexact" } else { "DIFF" },
        all_eq as u8
    );
    assert!(all_eq, "seq_len=3 integrated call != 3 x seq_len=1 calls");
}

#[laiath_test_macros::laiath_test(
    wl="ALL", suite="CI", tier="T2", status="active", needs_gpu="inference",
    model="model-agnostic", feature="cpu-expert", exe="none", api="none",
    judgment="deterministic-assert",
)]
#[test]
fn cpu_race_parity_reuse() {
    assert!(cpu::isa_ok(), "CPU expert needs avx2+fma+f16c+avxvnni");
    let gpu = GpuDevice::init().expect("GPU init");
    const N: usize = 2400;
    const NPL: usize = 12; // Q6_K down
    const NHOST: usize = 4;
    let mut rng = Rng::new(0x4ACE);
    let (offs, sb) = plane_offs(14);
    let host = HostBuffer::new(NHOST * sb).expect("host tier");
    for e in 0..NHOST {
        host_slice(&host)[e * sb..(e + 1) * sb].copy_from_slice(&gen_record(14, &mut rng));
    }
    // Per-window inputs, all resident on the device up front (the export nulls its ptr table in place).
    let mut ptrs = Vec::with_capacity(N * NPL * N_USED);
    let (mut idx, mut wgt, mut xs) = (Vec::new(), Vec::new(), Vec::with_capacity(N * HIDDEN));
    for _ in 0..N {
        let es: Vec<usize> = (0..N_USED).map(|_| rng.below(NHOST)).collect();
        for p in 0..NPL {
            for &e in &es {
                ptrs.push(host.as_ptr() as u64 + (e * sb) as u64 + offs[p]);
            }
        }
        idx.extend(es.iter().map(|&e| e as i32));
        let raw: Vec<f32> = (0..N_USED).map(|_| rng.f32n().abs()).collect();
        let sum: f32 = raw.iter().sum();
        wgt.extend(raw.iter().map(|w| w / sum));
        xs.extend((0..HIDDEN).map(|_| rng.f32n()));
    }
    let up = |b: &[u8]| {
        let d = dev_alloc(b.len());
        h2d(d, b);
        d
    };
    let (dptrs, didx, dwgt, dx) = (up(as_bytes(&ptrs)), up(as_bytes(&idx)), up(as_bytes(&wgt)), up(as_bytes(&xs)));
    let dacc = dev_alloc(HIDDEN * 2);
    h2d(dacc, &vec![0u8; HIDDEN * 2]);
    gpu.sync();

    let _g = PoolGuard;
    cpu::pool_start(&test_cpus(4), cpu::NUM_INT8).expect("pool_start");
    let win = Win::new();
    // Window w (1-based, seq = w) uses parity w & 1; window w + 2 reuses the buffers of w.
    let submit = |w: usize| {
        let s = w as u32;
        win.begin(s, 1, 14, cpu::NUM_INT8);
        win.arm(s);
        let i = w - 1;
        let rc = raw_moe_cpu_export(
            unsafe { (dptrs as *mut u64).add(i * NPL * N_USED) },
            NPL,
            N_USED,
            unsafe { (didx as *const i32).add(i * N_USED) },
            unsafe { (dwgt as *const f32).add(i * N_USED) },
            unsafe { (dx as *const f32).add(i * HIDDEN) },
            1,
            HIDDEN,
            (0, 0),
            (0, 0),
            true,
            win.dptr((s & 1) as usize) as *mut u8,
            s,
        );
        assert_eq!(rc, 0, "export rc (window {w})");
    };
    let (mut stale_x, mut cpu_y_bad) = (0usize, 0usize);
    let mut model = vec![0u16; HIDDEN];
    let mut yref = vec![0f32; HIDDEN];
    submit(1);
    for w in 1..=N {
        // No host wait between submits: window w + 1 goes to the queue before window w is joined.
        if w < N {
            submit(w + 1);
        }
        let s = w as u32;
        let p = (s & 1) as usize;
        win.wait_done(s, Duration::from_secs(30));
        let d = host_slice(&win.desc[p]);
        if rd_u32(d, 0) != s || rd_u32(d, 4) as usize != N_USED || d[X_OFF..X_OFF + HIDDEN * 4] != *as_bytes(&xs[(w - 1) * HIDDEN..w * HIDDEN]) {
            stale_x += 1;
        }
        unsafe { cpu::cpu_expert_eval(win.dptr(p) as *const CpuExpDescHdr, &mut yref).expect("eval") };
        let y = win.y(p, HIDDEN);
        if win.n_rows(p) != 1 || y.iter().zip(&yref).any(|(a, b)| a.to_bits() != b.to_bits()) {
            cpu_y_bad += 1;
        }
        for (m, yv) in model.iter_mut().zip(&yref) {
            *m = bf16::from_f32(bf16::from_bits(*m).to_f32() + yv).to_bits();
        }
        assert_eq!(raw_moe_cpu_combine(win.y_ptr(p), dacc as *mut u16, HIDDEN, 1), 0, "combine rc (window {w})");
    }
    gpu.sync();
    let got: Vec<u16> = d2h(dacc, HIDDEN * 2).chunks_exact(2).map(|c| u16::from_le_bytes([c[0], c[1]])).collect();
    let acc_bad = got.iter().zip(&model).filter(|(a, b)| a != b).count();
    let stale_y = cpu_y_bad + acc_bad;
    let ok = stale_x == 0 && stale_y == 0;
    eprintln!("[cpu_race] windows={N} cpu_y_bad={cpu_y_bad} final accum mismatches={acc_bad}");
    eprintln!("[LAIATH] CPU_RACE windows={N} parity_reuse={} stale_y={stale_y} stale_x={stale_x} ok={}", N - 2, ok as u8);
    for (p, n) in [(dptrs, ptrs.len() * 8), (didx, idx.len() * 4), (dwgt, wgt.len() * 4), (dx, xs.len() * 4), (dacc, HIDDEN * 2)] {
        raw_free_tracked(p, n);
    }
    assert!(ok, "CPU_RACE: stale_x={stale_x} cpu_y_bad={cpu_y_bad} acc_bad={acc_bad} (stale_y={stale_y})");
}

#[cfg(test)]
mod __laiath_dump {
    laiath_test_meta::dump_meta_test!();
}
