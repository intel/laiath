// Copyright (C) 2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0

//! dGPU SMoE next-layer expert prefetch (10-18 WP-K, plan §3.3-3.4, §6): side-queue
//! stage (select -> copy -> publish), main-queue patch, drain; overlay race stress with
//! negative controls (RT-05) and the resolve-preservation check (RT-11).
//!
//! Needs a GPU (fails at `GpuDevice::init` otherwise, never self-skips). The overlay rule is
//! re-implemented here (`select_ref` / `stage_ref` / `patch_ref`) so every device result is
//! compared with an independent host model.
//!
//! Run:
//!   cargo test --offline -p laiath-kernels --features sycl \
//!     --test moe_prefetch_test -- --test-threads=1 --nocapture

#![cfg(feature = "sycl")]
#![allow(clippy::too_many_arguments)]

use laiath_kernels::gpu::{
    prefetch_test, raw_free_tracked, raw_malloc_device_only, raw_memcpy_d2h, raw_memcpy_h2d,
    raw_moe_prefetch_drain, raw_moe_prefetch_hash_slots, raw_moe_prefetch_patch, raw_moe_prefetch_stage,
    raw_moe_resolve_expert_ptrs,
    raw_moe_resolve_layer_expert_ptrs_smoe, GpuDevice, HostBuffer, PlatformKind, PrefetchPatch, PrefetchStage, SmoeSubst,
};
use std::collections::BTreeSet;
use std::time::{Duration, Instant};

const SENTINEL: u8 = 0xA5;
const GUARD: usize = 4096;
const MAX_KEY: u64 = 0x7FFF_FFFF;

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
    fn below(&mut self, n: usize) -> usize { (self.next() % n as u64) as usize }
    fn unit(&mut self) -> f32 { (self.next() >> 40) as f32 / (1u64 << 24) as f32 }
}

fn as_bytes<T: Copy>(v: &[T]) -> &[u8] {
    unsafe { std::slice::from_raw_parts(v.as_ptr() as *const u8, std::mem::size_of_val(v)) }
}
fn host_slice(h: &HostBuffer) -> &mut [u8] { unsafe { std::slice::from_raw_parts_mut(h.as_mut_ptr(), h.size()) } }

/// Device allocation. Tests drain the side queue before dropping anything a stage touches
/// (the DA-3 rule); on a panic, drop quiesces it first (flags cleared, gates opened, drain)
/// so a failing test never frees memory a stage still reads or writes.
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
    fn zeroed(n: usize) -> Self {
        let d = Dev::new(n);
        d.fill(0);
        d
    }
    fn from<T: Copy>(v: &[T]) -> Self {
        let d = Dev::new(std::mem::size_of_val(v));
        d.put(v);
        d
    }
    fn put<T: Copy>(&self, v: &[T]) { self.put_at(0, v) }
    fn put_at<T: Copy>(&self, off: usize, v: &[T]) {
        let b = as_bytes(v);
        assert!(off + b.len() <= self.n, "put_at out of range");
        if !b.is_empty() {
            assert_eq!(raw_memcpy_h2d(unsafe { self.p.add(off) }, b.as_ptr(), b.len()), 0, "h2d");
        }
    }
    fn fill(&self, b: u8) { self.put(&vec![b; self.n]) }
    fn bytes(&self) -> Vec<u8> {
        let mut v = vec![0u8; self.n];
        assert_eq!(raw_memcpy_d2h(v.as_mut_ptr(), self.p, self.n), 0, "d2h");
        v
    }
    fn u64s(&self) -> Vec<u64> { self.bytes().chunks_exact(8).map(|c| u64::from_le_bytes(c.try_into().unwrap())).collect() }
    fn u32s(&self) -> Vec<u32> { self.bytes().chunks_exact(4).map(|c| u32::from_le_bytes(c.try_into().unwrap())).collect() }
    fn u64p(&self) -> *mut u64 { self.p as *mut u64 }
    fn u32p(&self) -> *mut u32 { self.p as *mut u32 }
    fn i32p(&self) -> *const i32 { self.p as *const i32 }
    fn f32p(&self) -> *const f32 { self.p as *const f32 }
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

fn tag(generation: u32, key: u32, ready: bool) -> u64 { ((generation as u64) << 32) | ((key as u64) << 1) | ready as u64 }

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

fn mix64(mut z: u64) -> u64 {
    z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
    z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
    z ^ (z >> 31)
}
/// Host twin of `laiath_moe_prefetch_test_hash`.
fn word_hash(b: &[u8]) -> u64 {
    b.chunks_exact(8).enumerate().fold(0u64, |h, (k, c)| {
        let w = u64::from_le_bytes(c.try_into().unwrap());
        h.wrapping_add(mix64(w ^ (k as u64).wrapping_mul(0x9E37_79B9_7F4A_7C15).wrapping_add(0x632B_E59B_D9B4_E019)))
    })
}

fn in_slab(v: u64, lo: u64, hi: u64) -> bool { v != 0 && v >= lo && v < hi }

/// Plan §3.4 select: union of predictions (weights summed in prediction order), drop keys
/// whose table pointer is 0 or inside the slab, rank by weight desc then key asc, take p.
/// Returns (expert, table pointer).
fn select_ref(table: &[u64], idx: &[i32], wgt: &[f32], key_base: u32, lo: u64, hi: u64, p: usize) -> Vec<(u32, u64)> {
    select_ref_w(table, idx, wgt, key_base, lo, hi, p, 0.0)
}

/// `select_ref` + plan §12.4: a key whose summed weight is `w < min_wgt` (strict) is dropped
/// before ranking: the same clause as `expert_prefetch::select_ref_min_wgt` (WP-H3a).
fn select_ref_w(
    table: &[u64], idx: &[i32], wgt: &[f32], key_base: u32, lo: u64, hi: u64, p: usize, min_wgt: f32,
) -> Vec<(u32, u64)> {
    let mut c: Vec<(u32, f32, u64)> = summed_keys(idx, wgt, key_base)
        .into_iter()
        .map(|(e, w)| (e, w, table[e as usize]))
        .filter(|&(_, w, b)| b != 0 && !in_slab(b, lo, hi) && !(w < min_wgt))
        .collect();
    c.sort_by(|a, b| rank_key(b.1).cmp(&rank_key(a.1)).then(a.0.cmp(&b.0)));
    c.truncate(p);
    c.into_iter().map(|(e, _, b)| (e, b)).collect()
}

/// Union of the usable predicted keys with their weights summed in prediction order.
fn summed_keys(idx: &[i32], wgt: &[f32], key_base: u32) -> Vec<(u32, f32)> {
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
    keys
}

#[derive(Clone, Debug, PartialEq)]
struct Ov {
    tags: Vec<u64>,
    used: Vec<u32>,
    plan: Vec<u64>,
    pf: [u32; 4],
}

/// Overlay state after select + copy + publish of one stage.
fn stage_ref(o: &mut Ov, sel: &[(u32, u64)], generation: u32, key_base: u32, p: usize, parity: usize) {
    for r in 0..p {
        let j = parity * p + r;
        if let Some(&(e, b)) = sel.get(r) {
            if o.tags[j] & 1 == 1 && o.used[j] == 0 {
                o.pf[3] += 1;
            }
            o.tags[j] = tag(generation, key_base + e, true);
            o.used[j] = 0;
            o.plan[j] = b;
        } else {
            o.plan[j] = 0;
        }
    }
    o.pf[0] += sel.len() as u32;
}

/// Plan §3.4 patch on host arrays; returns the re-pointed entry indices.
fn patch_ref(
    o: &mut Ov, ptrs: &mut [u64], n_total: usize, idx: &[i32], offs: &[u64], key_base: u32, lo: u64, hi: u64,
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
        let want = tag(generation, key_base + e as u32, false);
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

/// Host-USM plan mirror of the v2 stage contract: `[src(2p), ready_tag(2p)]` u64 (zeroed).
fn plan_mirror(p: usize) -> HostBuffer {
    let h = HostBuffer::new(32 * p).expect("malloc_host plan mirror");
    host_slice(&h).fill(0);
    h
}
/// The first `n` u64 words of a host buffer.
fn host_u64s(h: &HostBuffer, n: usize) -> Vec<u64> {
    host_slice(h)[..n * 8].chunks_exact(8).map(|c| u64::from_le_bytes(c.try_into().unwrap())).collect()
}

/// Staging ring: tags/used [2p], plan mirror (host USM) [4p], slots [2p * slot_bytes] between
/// sentinel guards.
struct Ring {
    tags: Dev,
    used: Dev,
    plan: HostBuffer,
    slots: Dev,
    p: usize,
    sb: usize,
}
impl Ring {
    fn new(p: usize, sb: usize) -> Ring {
        let r = Ring {
            tags: Dev::zeroed(16 * p),
            used: Dev::zeroed(8 * p),
            plan: plan_mirror(p),
            slots: Dev::new(GUARD + 2 * p * sb + GUARD),
            p,
            sb,
        };
        r.slots.fill(SENTINEL);
        r
    }
    fn base(&self) -> u64 { self.slots.p as u64 + GUARD as u64 }
    fn slot_of(&self, ptr: u64) -> Option<usize> {
        let b = self.base();
        (ptr >= b && ptr < b + (2 * self.p * self.sb) as u64).then(|| ((ptr - b) / self.sb as u64) as usize)
    }
    /// `plan` of the model = the mirror's src words (the ready-tag words are the tags' READY values).
    fn state(&self, pf: &Dev) -> Ov {
        let pfv = pf.u32s();
        Ov { tags: self.tags.u64s(), used: self.used.u32s(), plan: host_u64s(&self.plan, 2 * self.p), pf: [pfv[0], pfv[1], pfv[2], pfv[3]] }
    }
    fn set_state(&self, o: &Ov, pf: &Dev) {
        self.tags.put(&o.tags);
        self.used.put(&o.used);
        host_slice(&self.plan)[..16 * self.p].copy_from_slice(as_bytes(&o.plan));
        pf.put(&o.pf);
    }
    fn stage(
        &self, table_layer: *const u64, pi: *const i32, pw: *const f32, n_tok: usize, n_used: usize, key_base: u32,
        lo: u64, hi: u64, parity: usize, generation: u32, pf: *mut u32,
    ) -> i32 {
        self.stage_w(table_layer, pi, pw, n_tok, n_used, key_base, lo, hi, parity, generation, pf, 0.0)
    }
    fn stage_w(
        &self, table_layer: *const u64, pi: *const i32, pw: *const f32, n_tok: usize, n_used: usize, key_base: u32,
        lo: u64, hi: u64, parity: usize, generation: u32, pf: *mut u32, min_wgt: f32,
    ) -> i32 {
        raw_moe_prefetch_stage(&PrefetchStage {
            table_layer, pred_idx: pi, pred_wgt: pw, n_tok, n_used, key_base, vram_lo: lo, vram_hi: hi,
            tags: self.tags.u64p(), used: self.used.u32p(), plan: self.plan.as_mut_ptr() as *mut u64,
            slots: unsafe { self.slots.p.add(GUARD) }, slot_bytes: self.sb, p: self.p, parity, generation, pf, min_wgt,
        })
    }
    fn patch(
        &self, ptrs: *mut u64, n_total: usize, topk: *const i32, offs: &[u64], key_base: u32, lo: u64, hi: u64,
        parity: usize, generation: u32, pf: *mut u32,
    ) -> i32 {
        raw_moe_prefetch_patch(&PrefetchPatch {
            ptrs, n_total, cap_total: n_total, topk_idx: topk, plane_offs: offs, key_base, vram_lo: lo, vram_hi: hi,
            tags: self.tags.u64p(), used: self.used.u32p(), slots: unsafe { self.slots.p.add(GUARD) },
            slot_bytes: self.sb, p: self.p, parity, generation, pf,
        })
    }
}

/// Expert records: `nk` keys of `rec` bytes, all in pinned host memory; keys with
/// `vram[k]` also have a byte-identical copy in the device slab. table[k] = slab copy or host.
struct World {
    rec: usize,
    offs: Vec<u64>,
    lens: Vec<u64>,
    host: HostBuffer,
    recs: Vec<u8>,
    _slab: Dev, // owns the VRAM copies the table points at
    table: Vec<u64>,
    dtable: Dev,
    lo: u64,
    hi: u64,
    hashes: Vec<u64>, // [nk x n_planes]
}
impl World {
    fn new(seed: u64, nk: usize, lens: &[u64], vram_pct: usize) -> World {
        let rec: usize = lens.iter().sum::<u64>() as usize;
        let mut offs = Vec::new();
        let mut o = 0u64;
        for &l in lens {
            offs.push(o);
            o += l;
        }
        let mut rng = Rng::new(seed);
        let mut recs = vec![0u8; nk * rec];
        rng.fill(&mut recs);
        let host = HostBuffer::new(nk * rec).expect("malloc_host");
        host_slice(&host).copy_from_slice(&recs);
        let slab = Dev::new(nk * rec);
        slab.put(&recs);
        let (lo, hi) = (slab.p as u64, slab.p as u64 + (nk * rec) as u64);
        let table: Vec<u64> = (0..nk)
            .map(|k| if rng.below(100) < vram_pct { lo + (k * rec) as u64 } else { host.as_ptr() as u64 + (k * rec) as u64 })
            .collect();
        let dtable = Dev::from(&table);
        let mut w = World { rec, offs, lens: lens.to_vec(), host, recs, _slab: slab, table, dtable, lo, hi, hashes: vec![] };
        w.rehash();
        w
    }
    fn rehash(&mut self) {
        let nk = self.table.len();
        let mut h = Vec::with_capacity(nk * self.lens.len());
        for k in 0..nk {
            for (p, &l) in self.lens.iter().enumerate() {
                let s = k * self.rec + self.offs[p] as usize;
                h.push(word_hash(&self.recs[s..s + l as usize]));
            }
        }
        self.hashes = h;
    }
    fn host_rec(&self, k: usize) -> &[u8] { &self.recs[k * self.rec..(k + 1) * self.rec] }
    fn is_host(&self, k: usize) -> bool { !in_slab(self.table[k], self.lo, self.hi) }
}

/// Top-n distinct experts per token from `e` (random order).
fn rand_topk(rng: &mut Rng, n_tok: usize, n_used: usize, e: usize) -> Vec<i32> {
    let mut v = Vec::new();
    for _ in 0..n_tok {
        let mut ids: Vec<usize> = (0..e).collect();
        for k in (1..ids.len()).rev() {
            ids.swap(k, rng.below(k + 1));
        }
        v.extend(ids[..n_used].iter().map(|&x| x as i32));
    }
    v
}

fn median_time(n: usize, mut f: impl FnMut() -> f64) -> f64 {
    let mut v: Vec<f64> = (0..n).map(|_| f()).collect();
    v.sort_by(|a, b| a.partial_cmp(b).unwrap());
    v[n / 2]
}

/// Units (of 256 spin iterations) so that `measure(units)` ~= target seconds (linear fit).
fn fit_units(target: f64, mut measure: impl FnMut(u32) -> f64) -> u32 {
    let (u1, u2) = (64u32, 1024u32);
    let t1 = median_time(3, || measure(u1));
    let t2 = median_time(3, || measure(u2));
    let k = ((t2 - t1) / (u2 - u1) as f64).max(1e-10);
    let t0 = t1 - k * u1 as f64;
    ((target - t0) / k).clamp(1.0, 16_000_000.0) as u32
}

// ---------------------------------------------------------------------------
// Tests

#[laiath_test_macros::laiath_test(
    wl="ALL", suite="CI", tier="T2", status="active", needs_gpu="inference",
    model="model-agnostic", feature="dgpu-moe-3tier", exe="none", api="none",
    judgment="deterministic-assert",
)]
#[test]
fn prefetch_rejects_bad_args() {
    let gpu = GpuDevice::init().expect("GPU init");
    assert_eq!(raw_moe_prefetch_drain(), 0, "drain without a side queue");
    let w = World::new(1, 64, &[256, 256], 30);
    let ring = Ring::new(4, w.rec);
    let pf = Dev::zeroed(16);
    let mut rng = Rng::new(2);
    let pi = Dev::from(&rand_topk(&mut rng, 2, 8, 64));
    let pw = Dev::from(&[0.5f32; 16]);
    ring.tags.fill(0x3C);
    ring.used.fill(0x3C);
    host_slice(&ring.plan).fill(0x3C);
    pf.fill(0x3C);
    let before = (ring.tags.bytes(), ring.used.bytes(), host_slice(&ring.plan).to_vec(), pf.bytes(), ring.slots.bytes());
    let t = w.dtable.p as *const u64;
    let dev_plan = Dev::zeroed(32 * 4);
    let good = PrefetchStage {
        table_layer: t, pred_idx: pi.i32p(), pred_wgt: pw.f32p(), n_tok: 2, n_used: 8, key_base: 0,
        vram_lo: w.lo, vram_hi: w.hi, tags: ring.tags.u64p(), used: ring.used.u32p(), plan: ring.plan.as_mut_ptr() as *mut u64,
        slots: unsafe { ring.slots.p.add(GUARD) }, slot_bytes: ring.sb, p: 4, parity: 0, generation: 1, pf: pf.u32p(),
        min_wgt: 0.0,
    };
    let nul = std::ptr::null_mut();
    let bad: Vec<(&str, PrefetchStage)> = vec![
        ("p=0", PrefetchStage { p: 0, ..good }),
        ("p=9", PrefetchStage { p: 9, ..good }),
        ("parity=2", PrefetchStage { parity: 2, ..good }),
        ("generation=0", PrefetchStage { generation: 0, ..good }),
        ("n_tok*n_used=65", PrefetchStage { n_tok: 13, n_used: 5, ..good }),
        ("n_used=65", PrefetchStage { n_tok: 1, n_used: 65, ..good }),
        ("slot_bytes=0", PrefetchStage { slot_bytes: 0, ..good }),
        ("lo>hi", PrefetchStage { vram_lo: w.hi, vram_hi: w.lo, ..good }),
        ("key_base=2^31", PrefetchStage { key_base: 0x8000_0000, ..good }),
        ("null table", PrefetchStage { table_layer: std::ptr::null(), ..good }),
        ("null pred_idx", PrefetchStage { pred_idx: std::ptr::null(), ..good }),
        ("null pred_wgt", PrefetchStage { pred_wgt: std::ptr::null(), ..good }),
        ("null tags", PrefetchStage { tags: nul as *mut u64, ..good }),
        ("null used", PrefetchStage { used: nul as *mut u32, ..good }),
        ("null plan", PrefetchStage { plan: nul as *mut u64, ..good }),
        ("device plan (mirror must be host USM)", PrefetchStage { plan: dev_plan.u64p(), ..good }),
        ("null slots", PrefetchStage { slots: nul, ..good }),
        ("null pf", PrefetchStage { pf: nul as *mut u32, ..good }),
        ("ring overflow", PrefetchStage { slot_bytes: usize::MAX / 4, ..good }),
    ];
    for (what, s) in &bad {
        assert_eq!(raw_moe_prefetch_stage(s), -1, "stage {what}");
    }
    assert_eq!(raw_moe_prefetch_stage(&PrefetchStage { n_tok: 0, ..good }), 0, "n_tok=0 no-op");
    let ptrs = Dev::zeroed(2 * 16 * 8);
    let topk = Dev::from(&[0i32; 16]);
    let offs = [0u64, 256];
    let gp = PrefetchPatch {
        ptrs: ptrs.u64p(), n_total: 16, cap_total: 16, topk_idx: topk.i32p(), plane_offs: &offs, key_base: 0,
        vram_lo: w.lo, vram_hi: w.hi, tags: ring.tags.u64p(), used: ring.used.u32p(),
        slots: unsafe { ring.slots.p.add(GUARD) }, slot_bytes: ring.sb, p: 4, parity: 0, generation: 1, pf: pf.u32p(),
    };
    let offs14 = [0u64; 14];
    let badp: Vec<(&str, PrefetchPatch)> = vec![
        ("n_total>cap", PrefetchPatch { cap_total: 15, ..gp }),
        ("n_planes=0", PrefetchPatch { plane_offs: &[], ..gp }),
        ("n_planes=14", PrefetchPatch { plane_offs: &offs14, ..gp }),
        ("p=0", PrefetchPatch { p: 0, ..gp }),
        ("p=9", PrefetchPatch { p: 9, ..gp }),
        ("parity=2", PrefetchPatch { parity: 2, ..gp }),
        ("generation=0", PrefetchPatch { generation: 0, ..gp }),
        ("slot_bytes=0", PrefetchPatch { slot_bytes: 0, ..gp }),
        ("lo>hi", PrefetchPatch { vram_lo: w.hi, vram_hi: w.lo, ..gp }),
        ("key_base=2^31", PrefetchPatch { key_base: 0x8000_0000, ..gp }),
        ("null ptrs", PrefetchPatch { ptrs: nul as *mut u64, ..gp }),
        ("null topk", PrefetchPatch { topk_idx: std::ptr::null(), ..gp }),
        ("null tags", PrefetchPatch { tags: std::ptr::null(), ..gp }),
        ("null used", PrefetchPatch { used: nul as *mut u32, ..gp }),
        ("null slots", PrefetchPatch { slots: std::ptr::null(), ..gp }),
        ("null pf", PrefetchPatch { pf: nul as *mut u32, ..gp }),
    ];
    for (what, s) in &badp {
        assert_eq!(raw_moe_prefetch_patch(s), -1, "patch {what}");
    }
    assert_eq!(raw_moe_prefetch_patch(&PrefetchPatch { n_total: 0, ..gp }), 0, "n_total=0 no-op");
    assert_eq!(raw_moe_prefetch_drain(), 0);
    gpu.sync();
    let after = (ring.tags.bytes(), ring.used.bytes(), host_slice(&ring.plan).to_vec(), pf.bytes(), ring.slots.bytes());
    assert!(before == after, "a rejected call wrote overlay state");
    assert!(ptrs.u64s().iter().all(|&x| x == 0), "a rejected patch wrote ptrs");
    eprintln!("GPU_RAN=prefetch_rejects_bad_args");
}

#[laiath_test_macros::laiath_test(
    wl="ALL", suite="CI", tier="T2", status="active", needs_gpu="inference",
    model="model-agnostic", feature="dgpu-moe-3tier", exe="none", api="none",
    judgment="deterministic-assert",
)]
#[test]
fn prefetch_select_matches_ref() {
    let gpu = GpuDevice::init().expect("GPU init");
    let e_n = 256usize;
    let sb = 512usize;
    let mut rng = Rng::new(0x5E1E);
    // Host records (real, copied); fake VRAM pointers in [lo, hi) just below the host buffer
    // (never dereferenced: select drops them); a few unfilled entries; hi itself is a host record.
    let host = HostBuffer::new(e_n * sb).expect("malloc_host");
    let mut recs = vec![0u8; e_n * sb];
    rng.fill(&mut recs);
    host_slice(&host).copy_from_slice(&recs);
    let hb = host.as_ptr() as u64;
    let (lo, hi) = (hb - (1 << 20), hb);
    let pf = Dev::zeroed(16);
    let pi = Dev::zeroed(64 * 4);
    let pw = Dev::zeroed(64 * 4);
    let dtab = Dev::zeroed(e_n * 8);
    let mut cases = 0usize;
    let mut picked = 0usize;
    let (mut min_rows, mut min_eq_kept, mut min_changed, mut min_above_empty) = (0usize, 0usize, 0usize, 0usize);
    for p in [1usize, 4, 8] {
        let ring = Ring::new(p, sb);
        for (n_tok, n_used) in [(1usize, 8usize), (3, 8), (6, 8), (8, 8), (16, 4), (1, 1), (64, 1)] {
            for mode in 0..4 {
                for parity in 0..2 {
                    cases += 1;
                    let table: Vec<u64> = (0..e_n)
                        .map(|e| match rng.below(20) {
                            0 => 0,
                            1..=8 => lo + (rng.below(1 << 20) as u64 & !7),
                            _ => hb + (e * sb) as u64,
                        })
                        .collect();
                    let mut table = table;
                    table[e_n - 1] = lo; // inside
                    table[0] = hi; // == hi: outside (host record 0)
                    dtab.put(&table);
                    let span = if mode == 1 { 24 } else { e_n };
                    let n = n_tok * n_used;
                    let idx: Vec<i32> =
                        (0..n).map(|_| if rng.below(16) == 0 { -1 } else { rng.below(span) as i32 }).collect();
                    let wgt: Vec<f32> = (0..n)
                        .map(|_| match mode {
                            0 => rng.unit(),
                            1 => (rng.below(8) as f32) / 8.0, // ties
                            2 => match rng.below(10) {
                                0 => f32::NAN,
                                1 => f32::INFINITY,
                                2 => -0.0,
                                3 => 0.0,
                                4 => -rng.unit(),
                                _ => rng.unit(),
                            },
                            _ => 0.25, // all equal: key asc decides
                        })
                        .collect();
                    pi.put(&idx);
                    pw.put(&wgt);
                    let key_base = [0u32, 7 * e_n as u32, (MAX_KEY as u32) - 100][cases % 3];
                    let generation = 1 + rng.below(1000) as u32;
                    // Prior ring state: READY (used 0 / 1), PENDING, invalid.
                    let mut o = Ov { tags: vec![0; 2 * p], used: vec![0; 2 * p], plan: vec![0x77; 2 * p], pf: [3, 5, 7, 9] };
                    for j in 0..2 * p {
                        o.tags[j] = match rng.below(4) {
                            0 => 0,
                            1 => tag(generation.wrapping_sub(1).max(1), rng.below(1000) as u32, true),
                            2 => tag(generation, rng.below(1000) as u32, false),
                            _ => tag(generation, rng.below(1000) as u32, true),
                        };
                        o.used[j] = rng.below(2) as u32;
                    }
                    ring.set_state(&o, &pf);
                    // min_wgt rows (plan §12.4): 0.0 (v1), == a candidate's summed weight (kept:
                    // strict), the candidates' median weight, above every finite weight.
                    let cand: Vec<(u32, f32)> = summed_keys(&idx, &wgt, key_base)
                        .into_iter()
                        .filter(|&(e, _)| table[e as usize] != 0 && !in_slab(table[e as usize], lo, hi))
                        .collect();
                    let finite: Vec<f32> = cand.iter().map(|c| c.1).filter(|x| x.is_finite()).collect();
                    let min_kind = cases % 4;
                    let min_wgt = match (min_kind, finite.is_empty()) {
                        (0, _) | (_, true) => 0.0,
                        (1, _) => finite[rng.below(finite.len())],
                        (2, _) => {
                            let mut s = finite.clone();
                            s.sort_by(|a, b| a.partial_cmp(b).unwrap());
                            s[s.len() / 2]
                        }
                        _ => {
                            let mx = finite.iter().cloned().fold(f32::MIN, f32::max);
                            if mx >= 0.0 { mx * 2.0 + 1.0 } else { 0.0 }
                        }
                    };
                    let sel = select_ref_w(&table, &idx, &wgt, key_base, lo, hi, p, min_wgt);
                    let v1 = select_ref(&table, &idx, &wgt, key_base, lo, hi, p);
                    if min_wgt != 0.0 {
                        min_rows += 1;
                        // Kept iff its weight is not below min_wgt (strict): the equal-weight key survives.
                        if min_kind == 1 && sel.iter().any(|s| cand.iter().any(|c| c.0 == s.0 && c.1 == min_wgt)) {
                            min_eq_kept += 1;
                        }
                        if sel != v1 {
                            min_changed += 1;
                        }
                        if min_kind == 3 && !cand.is_empty() && cand.iter().all(|c| c.1.is_finite()) {
                            assert!(sel.is_empty(), "min_wgt above every weight staged {sel:?}");
                            min_above_empty += 1;
                        }
                    }
                    stage_ref(&mut o, &sel, generation, key_base, p, parity);
                    let rc = ring.stage_w(dtab.p as *const u64, pi.i32p(), pw.f32p(), n_tok, n_used, key_base, lo, hi, parity, generation, pf.u32p(), min_wgt);
                    assert_eq!(rc, 0, "stage rejected a valid call");
                    assert_eq!(raw_moe_prefetch_drain(), 0);
                    let got = ring.state(&pf);
                    assert_eq!(got, o, "p={p} n_tok={n_tok} n_used={n_used} mode={mode} parity={parity} min_wgt={min_wgt} sel={sel:?}");
                    let slots = ring.slots.bytes();
                    for (r, &(e, _)) in sel.iter().enumerate() {
                        let j = parity * p + r;
                        let s = &slots[GUARD + j * sb..GUARD + (j + 1) * sb];
                        assert!(s == &recs[e as usize * sb..(e as usize + 1) * sb], "slot {j} bytes != record {e}");
                    }
                    picked += sel.len();
                }
            }
        }
    }
    gpu.sync();
    eprintln!(
        "[select] cases={cases} picked={picked} min_wgt_rows={min_rows} eq_kept={min_eq_kept} changed={min_changed} above_empty={min_above_empty}"
    );
    assert!(min_eq_kept > 0 && min_changed > 0 && min_above_empty > 0, "min_wgt rows vacuous");
    eprintln!("GPU_RAN=prefetch_select_matches_ref");
}

#[laiath_test_macros::laiath_test(
    wl="ALL", suite="CI", tier="T2", status="active", needs_gpu="inference",
    model="model-agnostic", feature="dgpu-moe-3tier", exe="none", api="none",
    judgment="deterministic-assert",
)]
#[test]
fn prefetch_copy_bytes_exact() {
    let gpu = GpuDevice::init().expect("GPU init");
    // Production record S (dtype 14), an odd size (byte path) and a 3-chunk + tail size.
    for (case, sb) in [2_039_808usize, 40_003, 3 * 16_384 + 16].into_iter().enumerate() {
        let p = 4usize;
        let e_n = 16usize;
        let mut rng = Rng::new(0xC0 + case as u64);
        let stride = sb + 3; // odd source offsets for the odd case
        let host = HostBuffer::new(e_n * stride + 64).expect("malloc_host");
        rng.fill(host_slice(&host));
        let srcoff = |e: usize| if case == 1 { e * stride + 3 } else { e * sb };
        let table: Vec<u64> = (0..e_n).map(|e| host.as_ptr() as u64 + srcoff(e) as u64).collect();
        let dtab = Dev::from(&table);
        let ring = Ring::new(p, sb);
        let pf = Dev::zeroed(16);
        let mut ts = Vec::new();
        // Parity 1 with 4 keys, then parity 0 with 3 keys (one prediction unusable: -1).
        for (parity, preds) in [(1usize, vec![3i32, 9, 1, 14, 3]), (0, vec![5, -1, 11, 2])] {
            let wgt: Vec<f32> = (0..preds.len()).map(|k| 1.0 - k as f32 * 0.1).collect();
            let (pi, pw) = (Dev::from(&preds), Dev::from(&wgt));
            let t0 = Instant::now();
            assert_eq!(ring.stage(dtab.p as *const u64, pi.i32p(), pw.f32p(), 1, preds.len(), 0, 0, 0, parity, 1, pf.u32p()), 0);
            assert_eq!(raw_moe_prefetch_drain(), 0);
            ts.push(t0.elapsed().as_secs_f64());
        }
        let got = ring.slots.bytes();
        let src = host_slice(&host);
        let want_keys: [(usize, Option<usize>); 8] =
            [(0, Some(5)), (1, Some(11)), (2, Some(2)), (3, None), (4, Some(3)), (5, Some(9)), (6, Some(1)), (7, Some(14))];
        assert!(got[..GUARD].iter().all(|&b| b == SENTINEL), "case {case}: head guard");
        assert!(got[GUARD + 8 * sb..].iter().all(|&b| b == SENTINEL), "case {case}: tail guard");
        for (j, k) in want_keys {
            let s = &got[GUARD + j * sb..GUARD + (j + 1) * sb];
            match k {
                Some(e) => {
                    if s != &src[srcoff(e)..srcoff(e) + sb] {
                        let at = s.iter().zip(&src[srcoff(e)..]).position(|(a, b)| a != b).unwrap();
                        panic!("case {case} sb={sb}: slot {j} != record {e} at byte {at}");
                    }
                }
                None => assert!(s.iter().all(|&b| b == SENTINEL), "case {case}: unplanned slot {j} written"),
            }
        }
        let pfv = pf.u32s();
        assert_eq!(pfv[..4], [7, 0, 0, 0], "case {case}: issued");
        eprintln!(
            "[copy] sb={sb} slots=4+3 stage+drain_ms={:.3}/{:.3} GBps~{:.1}",
            ts[0] * 1e3, ts[1] * 1e3, (4 * sb) as f64 / ts[0] / 1e9
        );
    }
    gpu.sync();
    eprintln!("GPU_RAN=prefetch_copy_bytes_exact");
}

/// One layer: stage(T) drained, resolve, patch, reader hash; returns (ptrs, hashes, ref ptrs).
struct LayerRun {
    base: Vec<u64>,
    ptrs: Vec<u64>,
    hash: Vec<u64>,
}
fn run_layer(
    w: &World, ring: &Ring, pf: &Dev, topk: &[i32], key_base: u32, parity: usize, generation: u32, spin: u32,
) -> LayerRun {
    let n = topk.len();
    let np = w.offs.len();
    let dk = Dev::from(topk);
    let ptrs = Dev::new(np * n * 8);
    let hash = Dev::zeroed(np * n * 8);
    assert_eq!(raw_moe_resolve_expert_ptrs(w.dtable.p as *const u64, dk.i32p(), n, &w.offs, ptrs.u64p(), n, std::ptr::null_mut()), 0);
    gpu_sync();
    let base = ptrs.u64s();
    assert_eq!(ring.patch(ptrs.u64p(), n, dk.i32p(), &w.offs, key_base, w.lo, w.hi, parity, generation, pf.u32p()), 0);
    assert_eq!(prefetch_test::hash(ptrs.u64p(), n, &w.lens, spin, hash.u64p()), 0);
    gpu_sync();
    LayerRun { base, ptrs: ptrs.u64s(), hash: hash.u64s() }
}
/// Host wait on the main queue only (never the side queue).
fn gpu_sync() { assert_eq!(unsafe { laiath_kernels::gpu::laiath_gpu_sync() }, 0, "laiath_gpu_sync") }

/// Every (entry, plane) reads the bytes of its own key: returns mismatches.
fn hash_mismatches(w: &World, topk: &[i32], ptrs: &[u64], hash: &[u64]) -> usize {
    let n = topk.len();
    let np = w.offs.len();
    let mut bad = 0;
    for i in 0..n {
        if topk[i] < 0 {
            continue;
        }
        for p in 0..np {
            if ptrs[p * n + i] != 0 && hash[p * n + i] != w.hashes[topk[i] as usize * np + p] {
                bad += 1;
            }
        }
    }
    bad
}

#[laiath_test_macros::laiath_test(
    wl="ALL", suite="CI", tier="T2", status="active", needs_gpu="inference",
    model="model-agnostic", feature="dgpu-moe-3tier", exe="none", api="none",
    judgment="deterministic-assert",
)]
#[test]
fn prefetch_patch_bytes_equal() {
    let gpu = GpuDevice::init().expect("GPU init");
    let lens = [2048u64, 2048, 12_288, 512, 2048, 2048, 12_288, 512, 1024, 1024, 4096, 256, 8192];
    let e_n = 64usize;
    let w = World::new(0xB17E, e_n, &lens, 40);
    let p = 4usize;
    let ring = Ring::new(p, w.rec);
    let pf = Dev::zeroed(16);
    let mut rng = Rng::new(0xFEED);
    let mut total_rep = 0usize;
    for (case, (n_tok, n_used)) in [(1usize, 8usize), (3, 8), (6, 8)].into_iter().enumerate() {
        // Tokens share experts (duplicates across tokens): useful counts once per slot.
        let mut topk = rand_topk(&mut rng, n_tok, n_used, e_n);
        if n_tok > 1 {
            for t in 1..n_tok {
                topk[t * n_used] = topk[0];
            }
        }
        topk[n_used - 1] = -1;
        // Prediction: the used experts (host ones get staged, VRAM ones dropped) + noise.
        let mut pidx = topk.clone();
        for x in pidx.iter_mut() {
            if rng.below(5) == 0 {
                *x = rng.below(e_n) as i32;
            }
        }
        let pwgt: Vec<f32> = (0..pidx.len()).map(|_| rng.unit()).collect();
        let (pi, pw) = (Dev::from(&pidx), Dev::from(&pwgt));
        let (key_base, parity, generation) = (e_n as u32 * 3, (case + 1) % 2, 10 + case as u32);
        let mut o = ring.state(&pf);
        let sel = select_ref(&w.table, &pidx, &pwgt, key_base, w.lo, w.hi, p);
        stage_ref(&mut o, &sel, generation, key_base, p, parity);
        assert_eq!(ring.stage(w.dtable.p as *const u64, pi.i32p(), pw.f32p(), n_tok, n_used, key_base, w.lo, w.hi, parity, generation, pf.u32p()), 0);
        assert_eq!(raw_moe_prefetch_drain(), 0);
        let r = run_layer(&w, &ring, &pf, &topk, key_base, parity, generation, 0);
        let mut want = r.base.clone();
        let rep = patch_ref(&mut o, &mut want, topk.len(), &topk, &w.offs, key_base, w.lo, w.hi, ring.base(), w.rec, p, parity, generation);
        assert!(!rep.is_empty(), "case {case}: nothing re-pointed (vacuous)");
        assert_eq!(r.ptrs, want, "case {case}: patched ptrs != patch_ref");
        assert_eq!(ring.state(&pf), o, "case {case}: overlay state / counters");
        assert_eq!(hash_mismatches(&w, &topk, &r.ptrs, &r.hash), 0, "case {case}: a patched pointer reads other bytes");
        // Each re-pointed entry is a non-substituted host read of a staged key.
        for &i in &rep {
            let e = topk[i] as usize;
            assert!(w.is_host(e) && sel.iter().any(|s| s.0 as usize == e), "case {case}: entry {i} re-pointed wrongly");
        }
        let uniq: BTreeSet<usize> = rep.iter().map(|&i| ring.slot_of(r.ptrs[i]).unwrap()).collect();
        eprintln!("[patch] case={case} n_total={} staged={} repointed={} slots_used={}", topk.len(), sel.len(), rep.len(), uniq.len());
        total_rep += rep.len();
    }
    assert!(total_rep > 0);
    gpu.sync();
    eprintln!("GPU_RAN=prefetch_patch_bytes_equal");
}

#[laiath_test_macros::laiath_test(
    wl="ALL", suite="CI", tier="T2", status="active", needs_gpu="inference",
    model="model-agnostic", feature="dgpu-moe-3tier", exe="none", api="none",
    judgment="deterministic-assert",
)]
#[test]
fn prefetch_patch_off_identity() {
    let gpu = GpuDevice::init().expect("GPU init");
    let lens = [4096u64, 4096, 1024];
    let e_n = 64usize;
    let w = World::new(0x0FF, e_n, &lens, 30);
    let p = 4usize;
    let ring = Ring::new(p, w.rec);
    let pf = Dev::zeroed(16);
    let mut rng = Rng::new(0x1D);
    let topk = rand_topk(&mut rng, 3, 8, e_n);
    let (key_base, parity, generation) = (2 * e_n as u32, 1usize, 42u32);
    let host_keys: Vec<u32> = topk.iter().filter(|&&e| w.is_host(e as usize)).map(|&e| e as u32).collect();
    let vram_keys: Vec<u32> = topk.iter().filter(|&&e| !w.is_host(e as usize)).map(|&e| e as u32).collect();
    assert!(host_keys.len() >= 4 && !vram_keys.is_empty());
    let k = |e: u32| key_base + e;
    // Tag sets of `parity` that must never match (other parity holds exact READY matches).
    let variants: Vec<(&str, Vec<u64>)> = vec![
        ("invalid", vec![0; p]),
        ("wrong generation", host_keys[..p].iter().map(|&e| tag(generation - 1, k(e), true)).collect()),
        ("wrong key (other layer)", host_keys[..p].iter().map(|&e| tag(generation, k(e) + e_n as u32, true)).collect()),
        ("pending wrong generation", host_keys[..p].iter().map(|&e| tag(generation + 1, k(e), false)).collect()),
        ("ready vram key", vec![tag(generation, k(vram_keys[0]), true), 0, 0, 0]),
    ];
    for (what, tv) in variants {
        let mut tags = vec![0u64; 2 * p];
        tags[parity * p..parity * p + p].copy_from_slice(&tv);
        for r in 0..p {
            tags[(1 - parity) * p + r] = tag(generation, k(host_keys[r]), true);
        }
        let o = Ov { tags, used: vec![0; 2 * p], plan: vec![0; 2 * p], pf: [0; 4] };
        ring.set_state(&o, &pf);
        let r = run_layer(&w, &ring, &pf, &topk, key_base, parity, generation, 0);
        assert_eq!(r.ptrs, r.base, "{what}: ptrs not byte-identical to the resolve");
        assert_eq!(ring.state(&pf), o, "{what}: overlay state / counters changed");
        assert_eq!(hash_mismatches(&w, &topk, &r.ptrs, &r.hash), 0, "{what}");
        eprintln!("[off] {what}: identical");
    }
    gpu.sync();
    eprintln!("GPU_RAN=prefetch_patch_off_identity");
}

#[laiath_test_macros::laiath_test(
    wl="ALL", suite="CI", tier="T2", status="active", needs_gpu="inference",
    model="model-agnostic", feature="dgpu-moe-3tier", exe="none", api="none",
    judgment="deterministic-assert",
)]
#[test]
fn prefetch_late_never_used() {
    let gpu = GpuDevice::init().expect("GPU init");
    let lens = [4096u64, 4096, 1024];
    let e_n = 64usize;
    let w = World::new(0x1A7E, e_n, &lens, 30);
    let p = 4usize;
    let ring = Ring::new(p, w.rec);
    let pf = Dev::zeroed(16);
    let mut rng = Rng::new(0x1A);
    let topk = rand_topk(&mut rng, 3, 8, e_n);
    let pwgt: Vec<f32> = (0..topk.len()).map(|_| rng.unit()).collect();
    let (pi, pw) = (Dev::from(&topk), Dev::from(&pwgt));
    let (key_base, parity, generation) = (e_n as u32, 1usize, 5u32);
    let sel = select_ref(&w.table, &topk, &pwgt, key_base, w.lo, w.hi, p);
    assert!(!sel.is_empty());
    let pending: Vec<u64> = sel.iter().map(|&(e, _)| tag(generation, key_base + e, false)).collect();

    // Gate between select and copy: tags go PENDING, no slot byte is written.
    prefetch_test::set_flags(prefetch_test::HOLD_MID);
    assert_eq!(ring.stage(w.dtable.p as *const u64, pi.i32p(), pw.f32p(), 3, 8, key_base, w.lo, w.hi, parity, generation, pf.u32p()), 0);
    let t0 = Instant::now();
    loop {
        // The select's tag stores and its pf[0] add are both observed before going on.
        let t = ring.tags.u64s();
        if t[parity * p..parity * p + sel.len()] == pending[..] && pf.u32s()[0] == sel.len() as u32 {
            break;
        }
        assert!(t0.elapsed() < Duration::from_secs(10), "select did not run behind the gate: {t:x?}");
        std::thread::sleep(Duration::from_millis(1));
    }
    let r = run_layer(&w, &ring, &pf, &topk, key_base, parity, generation, 0); // main queue syncs while side is held
    let held = ring.tags.u64s();
    assert_eq!(held[parity * p..parity * p + sel.len()], pending[..], "gate opened early");
    assert_eq!(r.ptrs, r.base, "a PENDING slot was used");
    assert_eq!(hash_mismatches(&w, &topk, &r.ptrs, &r.hash), 0);
    let s = ring.slots.bytes();
    assert!(s.iter().all(|&b| b == SENTINEL), "slot bytes written before the copy was released");
    let staged: Vec<u32> = sel.iter().map(|x| x.0).collect();
    let eligible = topk.iter().filter(|&&e| e >= 0 && w.is_host(e as usize) && staged.contains(&(e as u32))).count();
    let pfv = pf.u32s();
    assert_eq!(pfv[..4], [sel.len() as u32, 0, eligible as u32, 0], "issued, useful, late (per entry), wasted");

    // Release: READY, the next patch of the same layer uses every staged key.
    prefetch_test::set_flags(0);
    assert_eq!(raw_moe_prefetch_drain(), 0);
    let r2 = run_layer(&w, &ring, &pf, &topk, key_base, parity, generation, 0);
    let rep = (0..topk.len()).filter(|&i| ring.slot_of(r2.ptrs[i]).is_some()).count();
    assert_eq!(rep, eligible, "after release every eligible entry is re-pointed");
    assert_eq!(hash_mismatches(&w, &topk, &r2.ptrs, &r2.hash), 0);
    let pfv = pf.u32s();
    assert_eq!(pfv[1], sel.len() as u32, "useful once per slot");
    eprintln!("[late] staged={} eligible={eligible} late={} then useful={}", sel.len(), pfv[2], pfv[1]);
    gpu.sync();
    eprintln!("GPU_RAN=prefetch_late_never_used");
}

/// Plan §14.2 I13: a job the worker pops after its successor job's marker completed writes
/// nothing (no PENDING tag, used, mirror word, copy or publish; counted `shed`), the successor
/// is processed; control row: a successor whose marker is still pending (main queue behind a
/// host gate) sheds nothing.
#[laiath_test_macros::laiath_test(
    wl="ALL", suite="CI", tier="T2", status="active", needs_gpu="inference",
    model="model-agnostic", feature="dgpu-moe-3tier", exe="none", api="none",
    judgment="deterministic-assert",
)]
#[test]
fn prefetch_shed_stale_job() {
    let gpu = GpuDevice::init().expect("GPU init");
    let lens = [8192u64, 8192];
    let e_n = 64usize;
    let w = World::new(0x5ED, e_n, &lens, 0); // every key host-resident
    let p = 4usize;
    let ring = Ring::new(p, w.rec);
    let t = w.dtable.p as *const u64;
    let pw = Dev::from(&[4.0f32, 3.0, 2.0, 1.0]); // rank r = prediction r
    let (kc, ka, kb) = (Dev::from(&[0i32, 1, 2, 3]), Dev::from(&[8i32, 9, 10, 11]), Dev::from(&[16i32, 17, 18, 19]));
    let (pf_c, pf_n, pf_n1) = (Dev::zeroed(16), Dev::zeroed(16), Dev::zeroed(16));
    let ready = |generation: u32, k0: u32| -> Vec<u64> { (0..p as u32).map(|r| tag(generation, k0 + r, true)).collect() };
    let slot_is = |slots: &[u8], j: usize, k: usize| slots[GUARD + j * w.rec..GUARD + (j + 1) * w.rec] == *w.host_rec(k);

    // A processed job: parity 1 = READY keys 0..4 (generation 1).
    assert_eq!(ring.stage(t, kc.i32p(), pw.f32p(), 1, 4, 0, w.lo, w.hi, 1, 1, pf_c.u32p()), 0);
    assert_eq!(raw_moe_prefetch_drain(), 0);
    let tags0 = ring.tags.u64s();
    let used0 = ring.used.u32s();
    let mirror0 = host_u64s(&ring.plan, 4 * p);
    let slots0 = ring.slots.bytes();
    assert_eq!(tags0[p..2 * p], ready(1, 0)[..], "setup: parity 1 not READY");
    let s0 = prefetch_test::stats();

    // Shed row: job n (parity 1, keys 8..12) and job n + 1 (parity 0, keys 16..20) wait behind
    // HOLD_WORKER while the main queue completes both markers; then the worker pops job n.
    prefetch_test::set_flags(prefetch_test::HOLD_WORKER);
    assert_eq!(ring.stage(t, ka.i32p(), pw.f32p(), 1, 4, 0, w.lo, w.hi, 1, 2, pf_n.u32p()), 0);
    assert_eq!(ring.stage(t, kb.i32p(), pw.f32p(), 1, 4, 0, w.lo, w.hi, 0, 2, pf_n1.u32p()), 0);
    gpu_sync(); // both markers complete
    prefetch_test::set_flags(0);
    assert_eq!(raw_moe_prefetch_drain(), 0);
    let s1 = prefetch_test::stats();
    let (tags1, used1, mirror1, slots1) = (ring.tags.u64s(), ring.used.u32s(), host_u64s(&ring.plan, 4 * p), ring.slots.bytes());
    assert_eq!(s1.queued - s0.queued, 2);
    assert_eq!(s1.done - s0.done, 2, "both jobs popped");
    assert_eq!(s1.shed - s0.shed, 1, "job n not shed although job n+1's marker had completed");
    // Job n wrote nothing: parity-1 tags, used, mirror words (src and READY), slot bytes, its pf.
    assert_eq!(tags1[p..2 * p], tags0[p..2 * p], "shed job wrote tags");
    assert_eq!(used1[p..2 * p], used0[p..2 * p], "shed job wrote used");
    assert_eq!(mirror1[p..2 * p], mirror0[p..2 * p], "shed job wrote mirror src words");
    assert_eq!(mirror1[3 * p..4 * p], mirror0[3 * p..4 * p], "shed job wrote mirror READY words");
    assert!(slots1[GUARD + p * w.rec..GUARD + 2 * p * w.rec] == slots0[GUARD + p * w.rec..GUARD + 2 * p * w.rec], "shed job copied");
    assert_eq!(pf_n.u32s()[..4], [0, 0, 0, 0], "shed job counted");
    // Job n + 1 processed: parity 0 READY keys 16..20 with their bytes.
    assert_eq!(tags1[..p], ready(2, 16)[..], "successor not processed");
    assert!((0..p).all(|r| slot_is(&slots1, r, 16 + r)), "successor bytes");
    assert_eq!(pf_n1.u32s()[..4], [4, 0, 0, 0]);
    assert_eq!(s1.copies - s0.copies, 4, "copies: successor only");

    // Control row: job n + 1's marker is behind a host gate on the main queue when the worker
    // pops job n -> job n is processed (nothing shed), then job n + 1 after the gate opens.
    let gate_ptr = Dev::from(&[w.table[0]]);
    let gate_out = Dev::zeroed(16);
    prefetch_test::set_flags(prefetch_test::HOLD_WORKER);
    assert_eq!(ring.stage(t, ka.i32p(), pw.f32p(), 1, 4, 0, w.lo, w.hi, 1, 3, pf_n.u32p()), 0);
    gpu_sync(); // job n's marker complete
    prefetch_test::set_flags(prefetch_test::HOLD_WORKER | prefetch_test::HOLD_MAIN);
    assert_eq!(prefetch_test::hash(gate_ptr.u64p(), 1, &lens[..1], 0, gate_out.u64p()), 0); // gate closes main
    assert_eq!(ring.stage(t, kb.i32p(), pw.f32p(), 1, 4, 0, w.lo, w.hi, 0, 3, pf_n1.u32p()), 0); // marker behind the gate
    prefetch_test::set_flags(prefetch_test::HOLD_MAIN); // release the worker, keep the gate
    let tw = Instant::now();
    while prefetch_test::stats().done - s1.done < 1 {
        assert!(tw.elapsed() < Duration::from_secs(10), "control: job n not processed while the gate is closed");
        std::thread::sleep(Duration::from_micros(200));
    }
    prefetch_test::set_flags(0); // open the gate
    gpu_sync();
    assert_eq!(raw_moe_prefetch_drain(), 0);
    let s2 = prefetch_test::stats();
    let (tags2, slots2) = (ring.tags.u64s(), ring.slots.bytes());
    assert_eq!(s2.shed, s1.shed, "control: a job was shed although its successor's marker was pending");
    assert_eq!(s2.done - s1.done, 2);
    assert_eq!(tags2[p..2 * p], ready(3, 8)[..], "control: job n not processed");
    assert_eq!(tags2[..p], ready(3, 16)[..], "control: job n+1 not processed");
    assert!((0..p).all(|r| slot_is(&slots2, p + r, 8 + r) && slot_is(&slots2, r, 16 + r)), "control: bytes");
    assert_eq!(pf_n.u32s()[..4], [4, 0, 0, 4], "control: job n issued 4, overwrote 4 unused READY slots (wasted)");
    eprintln!("[shed] shed_row shed={} control_row shed={}", s1.shed - s0.shed, s2.shed - s1.shed);
    gpu.sync();
    eprintln!("GPU_RAN=prefetch_shed_stale_job");
}

/// Plan §13.1 (RT-36 / RT-54, DA-16): bytes written by the copy engine and published by its
/// 8-byte READY tag are what a later CCS kernel reads through the patched pointer, even when a
/// CCS reader warmed its caches with the slot's previous key right before the copy. Per
/// iteration on the main queue: warm reader (hash of every slot of the parity = the old keys),
/// stage (marker after the warm reader; worker: BCS copy + BCS publish of 4 new keys), control
/// reader (hashes the slots directly, no READY check: must see old-key hashes sometimes, which
/// proves the hash separates old from new bytes), [paced iterations: a host wait for the job and
/// a main-queue delay], resolve, patch (system-scope acquire tag load), reader through the
/// patched pointers. A read through a READY-patched pointer whose hash != the new key's is stale.
#[laiath_test_macros::laiath_test(
    wl="ALL", suite="CI", tier="T2", status="active", needs_gpu="inference",
    model="model-agnostic", feature="dgpu-moe-3tier", exe="none", api="none",
    judgment="deterministic-assert",
)]
#[test]
fn prefetch_bcs_publish_cache_coherence() {
    let gpu = GpuDevice::init().expect("GPU init");
    let p = 4usize;
    let e_n = 64usize;
    let rec = 65_536usize;
    let w = World::new(0xC0E, e_n, &[rec as u64], 0); // every key host-resident
    let ring = Ring::new(p, w.rec);
    let t = w.dtable.p as *const u64;
    let pw = Dev::from(&[4.0f32, 3.0, 2.0, 1.0]); // rank r = prediction r -> slot parity * p + r
    let key_hash: Vec<u64> = (0..e_n).map(|k| word_hash(w.host_rec(k))).collect();
    let sentinel_hash = word_hash(&vec![SENTINEL; rec]);
    let iters = 5000usize;
    let keys_of = |it: usize| -> Vec<i32> { (0..p).map(|r| ((it * p + r) % e_n) as i32).collect() };
    // Per-iteration device arrays (slot pointers of the parity are fixed per parity).
    let slot_ptrs: Vec<Dev> = (0..2).map(|par| Dev::from(&(0..p).map(|r| ring.base() + ((par * p + r) * rec) as u64).collect::<Vec<u64>>())).collect();
    let dkeys = Dev::from(&(0..iters).flat_map(keys_of).collect::<Vec<i32>>());
    let dptrs = Dev::zeroed(iters * p * 8);
    let warm = Dev::zeroed(iters * p * 8);
    let ctl = Dev::zeroed(iters * p * 8);
    let rd = Dev::zeroed(iters * p * 8);
    let dpf = Dev::zeroed(iters * 16);
    let delay_ptr = Dev::from(&[w.table[0]]);
    let delay_out = Dev::zeroed(16);
    // Main-queue delay kernel of ~400 us of device time (paced iterations: the copies usually
    // complete before the patch). Slope fit only: the host sync overhead of a measurement exceeds
    // the target, so the fit's intercept is not used.
    let delay_iters = {
        let mut measure = |u: u32| {
            median_time(3, || {
                let t0 = Instant::now();
                assert_eq!(prefetch_test::hash(delay_ptr.u64p(), 1, &[4096], u * 256, delay_out.u64p()), 0);
                gpu_sync();
                t0.elapsed().as_secs_f64()
            })
        };
        let (t1, t2) = (measure(64), measure(1024));
        let k = ((t2 - t1) / 960.0).max(1e-10);
        ((400e-6 / k).clamp(1.0, 1e6) as u32).saturating_mul(256)
    };
    // Source hashes on the device (the verify-dev "device hash of the source key") == host.
    let src = Dev::from(&w.table);
    let src_hash = Dev::zeroed(e_n * 8);
    assert_eq!(raw_moe_prefetch_hash_slots(src.u64p(), e_n, rec, src_hash.u64p()), 0);
    gpu_sync();
    assert_eq!(src_hash.u64s(), key_hash, "hash_slots(source) != host word hash");
    assert_eq!(raw_moe_prefetch_drain(), 0);
    let s0 = prefetch_test::stats();
    let at = |d: &Dev, it: usize, b: usize| unsafe { d.p.add(it * b) };
    let t0 = Instant::now();
    for it in 0..iters {
        let par = it % 2;
        let generation = it as u32 + 1;
        let paced = it % 4 != 3; // every 4th iteration races (no host wait, no delay)
        let k = at(&dkeys, it, p * 4) as *const i32;
        let pf = at(&dpf, it, 16) as *mut u32;
        assert_eq!(raw_moe_prefetch_hash_slots(slot_ptrs[par].u64p(), p, rec, at(&warm, it, p * 8) as *mut u64), 0);
        let rc = ring.stage(t, k, pw.f32p(), 1, p, 0, w.lo, w.hi, par, generation, pf);
        assert_eq!(rc, 0, "iteration {it}: stage rc");
        assert_eq!(raw_moe_prefetch_hash_slots(slot_ptrs[par].u64p(), p, rec, at(&ctl, it, p * 8) as *mut u64), 0);
        if paced {
            let tw = Instant::now();
            loop {
                let st = prefetch_test::stats();
                if st.done == st.queued {
                    break;
                }
                assert!(tw.elapsed() < Duration::from_secs(10), "iteration {it}: worker stuck");
                std::thread::yield_now();
            }
            assert_eq!(prefetch_test::hash(delay_ptr.u64p(), 1, &[4096], delay_iters, delay_out.u64p()), 0);
        } else {
            let tw = Instant::now();
            while prefetch_test::stats().in_fifo >= 4 {
                assert!(tw.elapsed() < Duration::from_secs(10), "iteration {it}: worker FIFO did not drain");
                std::thread::yield_now();
            }
        }
        let ptrs = at(&dptrs, it, p * 8) as *mut u64;
        assert_eq!(raw_moe_resolve_expert_ptrs(t, k, p, &w.offs, ptrs, p, std::ptr::null_mut()), 0);
        assert_eq!(ring.patch(ptrs, p, k, &w.offs, 0, w.lo, w.hi, par, generation, pf), 0);
        assert_eq!(raw_moe_prefetch_hash_slots(ptrs, p, rec, at(&rd, it, p * 8) as *mut u64), 0);
    }
    gpu_sync();
    assert_eq!(raw_moe_prefetch_drain(), 0);
    let dt = t0.elapsed();
    let s1 = prefetch_test::stats();
    let (ptrs, warm, ctl, rd, pf) = (dptrs.u64s(), warm.u64s(), ctl.u64s(), rd.u64s(), dpf.u32s());
    // Host model of each slot's occupant (a shed job, issued == 0, leaves the old occupant).
    let mut occ: Vec<Option<usize>> = vec![None; 2 * p];
    let hash_of = |o: Option<usize>| o.map_or(sentinel_hash, |k| key_hash[k]);
    let (mut ready_reads, mut stale, mut control_old, mut control_new, mut warm_old, mut host_reads, mut shed_seen) =
        (0u64, 0u64, 0u64, 0u64, 0u64, 0u64, 0u64);
    for it in 0..iters {
        let par = it % 2;
        let keys = keys_of(it);
        let processed = pf[it * 4] != 0;
        if processed {
            assert_eq!(pf[it * 4], p as u32, "iteration {it}: issued");
        } else {
            shed_seen += 1;
        }
        for r in 0..p {
            let j = par * p + r;
            let (old, new) = (hash_of(occ[j]), key_hash[keys[r] as usize]);
            assert_ne!(old, new, "fixture: old and new key of slot {j} equal");
            warm_old += (warm[it * p + r] == old) as u64;
            if processed {
                control_old += (ctl[it * p + r] == old) as u64;
                control_new += (ctl[it * p + r] == new) as u64;
            }
            match ring.slot_of(ptrs[it * p + r]) {
                Some(js) => {
                    assert!(processed && js == j, "iteration {it} entry {r}: patched to slot {js}, want {j}");
                    ready_reads += 1;
                    if rd[it * p + r] != new {
                        stale += 1;
                        eprintln!(
                            "[coherence] STALE it={it} slot={j} old_match={} hash={:x}",
                            rd[it * p + r] == old, rd[it * p + r]
                        );
                    }
                }
                None => {
                    assert_eq!(ptrs[it * p + r], w.table[keys[r] as usize], "iteration {it} entry {r}: not the resolve pointer");
                    assert_eq!(rd[it * p + r], new, "iteration {it} entry {r}: host read hash");
                    host_reads += 1;
                }
            }
            if processed {
                occ[j] = Some(keys[r] as usize);
            }
        }
    }
    let shed = s1.shed - s0.shed;
    assert!(shed_seen <= shed, "iterations with nothing issued {shed_seen} > shed {shed}");
    let ok = ready_reads >= 10_000 && stale == 0 && control_old > 0;
    eprintln!(
        "[coherence] iters={iters} ms={:.0} host_reads={host_reads} control_new={control_new} warm_old={warm_old}/{} shed={shed} delay_iters={delay_iters}",
        dt.as_secs_f64() * 1e3,
        iters * p
    );
    eprintln!("[LAIATH] BCS_COHERENCE ready_reads={ready_reads} stale={stale} control_old={control_old} ok={}", ok as u32);
    assert!(ok, "BCS publish coherence: ready_reads={ready_reads} stale={stale} control_old={control_old}");
    gpu.sync();
    eprintln!("GPU_RAN=prefetch_bcs_publish_cache_coherence");
}

/// Race stress world: NL layers x E experts per forward; 4 planes of a 32 KiB record.
const R_NL: usize = 8;
const R_E: usize = 64;
const R_USED: usize = 8;
const R_MAXT: usize = 3 * R_USED;
const R_P: usize = 4;
const R_LENS: [u64; 4] = [8192, 8192, 12_288, 4096];
/// Max layers the enqueue loop runs ahead of the main queue (v2 job FIFO depth is 64).
const R_LAG: usize = 24;
/// The enqueue loop stages only while the worker FIFO holds fewer jobs (outside hold forwards).
const R_FIFO_ROOM: u64 = 48;

struct RaceSchedule {
    steps: usize,
    n_tok: Vec<usize>,      // per step
    topk: Vec<Vec<i32>>,    // per step
    pidx: Vec<Vec<i32>>,    // per step: prediction for layer l + 1 (empty at the last layer)
    pwgt: Vec<Vec<f32>>,
}
fn race_schedule(seed: u64, forwards: usize) -> RaceSchedule {
    let mut rng = Rng::new(seed);
    let steps = forwards * R_NL;
    let n_tok: Vec<usize> = (0..steps).map(|s| if (s / R_NL) % 2 == 0 { 1 } else { 3 }).collect();
    let topk: Vec<Vec<i32>> = (0..steps).map(|s| rand_topk(&mut rng, n_tok[s], R_USED, R_E)).collect();
    let mut pidx = Vec::new();
    let mut pwgt = Vec::new();
    for s in 0..steps {
        if s % R_NL + 1 < R_NL {
            let mut v = topk[s + 1].clone();
            for x in v.iter_mut() {
                if rng.below(4) == 0 {
                    *x = rng.below(R_E) as i32;
                }
            }
            pwgt.push((0..v.len()).map(|_| (1 + rng.below(16)) as f32 / 16.0).collect());
            pidx.push(v);
        } else {
            pidx.push(vec![]);
            pwgt.push(vec![]);
        }
    }
    RaceSchedule { steps, n_tok, topk, pidx, pwgt }
}

#[derive(Default, Debug)]
struct RaceStats {
    useful: u64,
    late: u64,
    stale: u64,
    overwrites_after_read: u64,
    mismatch: u64,
    wasted: u64,
    issued: u64,
}

/// Race result: hazard counters over every step and over the non-hold (natural-overlap) steps
/// only; jobs shed by the worker (I13, stats delta) and the shed jobs the host model saw (a
/// non-empty reference select whose step issued nothing).
struct RaceOut {
    all: RaceStats,
    natural: RaceStats,
    shed: u64,
    shed_seen: u64,
}

/// Enqueue the whole schedule with no queue wait, then verify. `phase(fwd)` -> (slow copy units,
/// reader spin iterations, hold).
///
/// I13 shed: a job the worker pops after its successor's marker completed writes nothing. The
/// model learns which steps were shed from the step's own `pf` (issued == 0 although the
/// reference select is non-empty) and bounds that count by the worker's shed counter; a step the
/// worker dropped without counting it would exceed the bound.
///
/// Hold forwards (side lags): every stage of the forward goes behind a host gate between its
/// select and its copy (HOLD_MID), so the main queue runs the forward's patches while the side
/// queue is parked: the patch right after the first held stage sees PENDING tags (late; its
/// select ran during the previous layer's slow reader), later patches see tags their select
/// never wrote (stale). The gate opens at the next forward, once
/// the main-queue reader of the hold forward's last layer has written its hash (polled in host
/// USM; this never waits on a queue). Needed on B70 (10-18 V10 / overlap diagnosis): an in-order
/// kernel enqueued while its predecessor is unfinished waits for every kernel in flight on the
/// engine, other queues included, so a slow copy alone never lets the main queue run ahead of
/// the side queue (every patch saw its stage complete: late = stale = 0).
fn race_run(w: &World, sch: &RaceSchedule, phase: &dyn Fn(usize) -> (u32, u32, bool)) -> RaceOut {
    let np = R_LENS.len();
    let ring = Ring::new(R_P, w.rec);
    let steps = sch.steps;
    let flat = |v: &Vec<Vec<i32>>, stride: usize| {
        let mut f = vec![-1i32; steps * stride];
        for (s, x) in v.iter().enumerate() {
            f[s * stride..s * stride + x.len()].copy_from_slice(x);
        }
        f
    };
    let dtopk = Dev::from(&flat(&sch.topk, R_MAXT));
    let dpidx = Dev::from(&flat(&sch.pidx, R_MAXT));
    let mut pw = vec![0f32; steps * R_MAXT];
    for (s, x) in sch.pwgt.iter().enumerate() {
        pw[s * R_MAXT..s * R_MAXT + x.len()].copy_from_slice(x);
    }
    let dpwgt = Dev::from(&pw);
    let dptrs = Dev::zeroed(steps * np * R_MAXT * 8);
    // Reader hashes in host USM: the enqueue loop observes main-queue progress for hold forwards.
    let hhash = HostBuffer::new(steps * np * R_MAXT * 8).expect("malloc_host");
    host_slice(&hhash).fill(0);
    let dpf = Dev::zeroed(steps * 16);
    let tb = w.dtable.p as *const u64;
    let at = |base: *mut u8, s: usize, bytes: usize| unsafe { base.add(s * bytes) };
    gpu_sync();
    assert_eq!(raw_moe_prefetch_drain(), 0);
    let st0 = prefetch_test::stats();
    let t0 = Instant::now();
    let mut cur_flags = u32::MAX;
    let mut holds = 0usize;
    let mut skipped = vec![false; steps];
    for s in 0..steps {
        let (l, fwd) = (s % R_NL, s / R_NL);
        let generation = fwd as u32 + 1;
        let (cu, rspin, hold) = phase(fwd);
        let flags = prefetch_test::slow_copy(cu) | if hold { prefetch_test::HOLD_MID } else { 0 };
        if flags != cur_flags {
            if l == 0 && hold {
                // v2: the worker processes a job only after its marker; start the hold forward
                // with the worker idle so the held select is this forward's first (late).
                let tw = Instant::now();
                loop {
                    let st = prefetch_test::stats();
                    if st.done == st.queued {
                        break;
                    }
                    assert!(tw.elapsed() < Duration::from_secs(30), "hold forward {fwd}: worker did not go idle");
                    std::thread::sleep(Duration::from_micros(50));
                }
            }
            if l == 0 && fwd > 0 && phase(fwd - 1).2 && !hold {
                // Open the gate only after the main queue ran the whole hold forward.
                let last = at(hhash.as_mut_ptr(), s - 1, np * R_MAXT * 8) as *const u64;
                let tw = Instant::now();
                while unsafe { std::ptr::read_volatile(last) } == 0 {
                    assert!(tw.elapsed() < Duration::from_secs(30), "hold forward {}: main queue did not reach its last layer", fwd - 1);
                    std::thread::sleep(Duration::from_micros(100));
                }
                holds += 1;
            }
            prefetch_test::set_flags(flags);
            cur_flags = flags;
        }
        if s >= R_LAG {
            // v2 worker FIFO (depth 64): like the engine (one forward ahead at most), stay <= R_LAG
            // layers ahead of the main queue's reader; polled in host USM, never a queue wait.
            let back = at(hhash.as_mut_ptr(), s - R_LAG, np * R_MAXT * 8) as *const u64;
            let tw = Instant::now();
            while unsafe { std::ptr::read_volatile(back) } == 0 {
                assert!(tw.elapsed() < Duration::from_secs(30), "step {s}: main queue did not reach step {}", s - R_LAG);
                std::thread::sleep(Duration::from_micros(50));
            }
        }
        if !hold && l + 1 < R_NL {
            // ... and leave FIFO room: the slow EU-copy phases make the worker lag for real (its
            // side-queue publish kernel waits for the busy compute engine). Never inside a hold
            // forward (the held worker frees no room): backlog <= R_FIFO_ROOM + R_NL < 64.
            let tw = Instant::now();
            while prefetch_test::stats().in_fifo >= R_FIFO_ROOM {
                assert!(tw.elapsed() < Duration::from_secs(30), "step {s}: worker FIFO did not drain");
                std::thread::sleep(Duration::from_micros(50));
            }
        }
        let n = sch.n_tok[s] * R_USED;
        let pf = at(dpf.p, s, 16) as *mut u32;
        if l + 1 < R_NL {
            let rc = ring.stage(
                unsafe { tb.add((l + 1) * R_E) }, at(dpidx.p, s, R_MAXT * 4) as *const i32,
                at(dpwgt.p, s, R_MAXT * 4) as *const f32, sch.n_tok[s], R_USED, ((l + 1) * R_E) as u32, w.lo, w.hi,
                (l + 1) % 2, generation, pf,
            );
            // rc 1 = job FIFO full (the worker lags, e.g. the slow-copy phase): nothing queued,
            // tags untouched; the model below stages nothing for this step.
            assert!(rc == 0 || rc == 1, "stage step {s}: rc {rc}");
            skipped[s] = rc == 1;
        }
        let ptrs = at(dptrs.p, s, np * R_MAXT * 8) as *mut u64;
        let topk = at(dtopk.p, s, R_MAXT * 4) as *const i32;
        assert_eq!(raw_moe_resolve_expert_ptrs(unsafe { tb.add(l * R_E) }, topk, n, &w.offs, ptrs, n, std::ptr::null_mut()), 0);
        assert_eq!(ring.patch(ptrs, n, topk, &w.offs, (l * R_E) as u32, w.lo, w.hi, l % 2, generation, pf), 0);
        assert_eq!(prefetch_test::hash(ptrs, n, &w.lens, rspin, at(hhash.as_mut_ptr(), s, np * R_MAXT * 8) as *mut u64), 0);
    }
    let t_enq = t0.elapsed();
    gpu_sync();
    prefetch_test::set_flags(0); // opens any gate still closed before the side drain
    assert_eq!(raw_moe_prefetch_drain(), 0);
    let t_all = t0.elapsed();
    let st1 = prefetch_test::stats();
    let hash: Vec<u64> = host_slice(&hhash).chunks_exact(8).map(|c| u64::from_le_bytes(c.try_into().unwrap())).collect();
    let (ptrs, pf) = (dptrs.u64s(), dpf.u32s());
    assert_eq!(st1.done - st0.done, st1.queued - st0.queued, "jobs neither processed, shed nor discarded");
    assert_eq!(st1.discarded, st0.discarded, "jobs discarded");

    // Verify against the host model.
    let mut st = RaceStats::default();
    let mut nat = RaceStats::default();
    let mut shed_seen = 0u64;
    let mut ov = Ov { tags: vec![0; 2 * R_P], used: vec![0; 2 * R_P], plan: vec![0; 2 * R_P], pf: [0; 4] };
    let mut read_since_write = [false; 2 * R_P];
    let mut staged_unused = [false; 2 * R_P];
    let mut sel_prev: Vec<(u32, u64)> = vec![];
    let mut ptr_errors = 0u64;
    for s in 0..steps {
        let l = s % R_NL;
        let generation = (s / R_NL) as u32 + 1;
        let natural = !phase(s / R_NL).2;
        let (mut oar, mut late_s, mut stale_s, mut useful_s) = (0u64, 0u64, 0u64, 0u64);
        let n = sch.n_tok[s] * R_USED;
        let topk = &sch.topk[s];
        let row = &w.table[l * R_E..(l + 1) * R_E];
        // Stage issued at this step (target l + 1, parity (l + 1) % 2).
        let sel_now = if l + 1 < R_NL && !skipped[s] {
            let mut sel = select_ref(&w.table[(l + 1) * R_E..(l + 2) * R_E], &sch.pidx[s], &sch.pwgt[s], ((l + 1) * R_E) as u32, w.lo, w.hi, R_P);
            if !sel.is_empty() && pf[s * 4] == 0 {
                shed_seen += 1; // I13: the worker shed this job, nothing was written
                sel.clear();
            }
            for r in 0..sel.len() {
                let j = ((l + 1) % 2) * R_P + r;
                oar += read_since_write[j] as u64;
                st.wasted += staged_unused[j] as u64;
                read_since_write[j] = false;
                staged_unused[j] = true;
            }
            stage_ref(&mut ov, &sel, generation, ((l + 1) * R_E) as u32, R_P, (l + 1) % 2);
            st.issued += sel.len() as u64;
            sel
        } else {
            vec![]
        };
        // Patch of layer l: eligible = host reads of keys staged for l (by step s - 1, same forward).
        let staged: Vec<u32> = if l > 0 { sel_prev.iter().map(|x| x.0).collect() } else { vec![] };
        let p_s = &ptrs[s * np * R_MAXT..s * np * R_MAXT + np * n];
        let h_s = &hash[s * np * R_MAXT..s * np * R_MAXT + np * n];
        let mut eligible = 0u64;
        let mut rep = 0u64;
        let mut slots_used = BTreeSet::new();
        for i in 0..n {
            let e = topk[i] as usize;
            let host_read = !in_slab(row[e], w.lo, w.hi);
            if host_read && staged.contains(&(e as u32)) {
                eligible += 1;
            }
            if let Some(j) = ring.slot_of(p_s[i]) {
                rep += 1;
                let ok_slot = j / R_P == l % 2 && j % R_P < sel_prev.len() && sel_prev[j % R_P].0 as usize == e;
                let ok_planes = (0..np).all(|p| p_s[p * n + i] == ring.base() + (j * w.rec) as u64 + w.offs[p]);
                if !(ok_slot && ok_planes && host_read && l > 0) {
                    ptr_errors += 1;
                }
                slots_used.insert(j);
                read_since_write[j] = true;
                staged_unused[j] = false;
            } else if p_s[i] != row[e] {
                ptr_errors += 1; // not re-pointed: must be the resolve's pointer
            }
            for p in 0..np {
                if h_s[p * n + i] != w.hashes[(l * R_E + e) * np + p] {
                    st.mismatch += 1;
                }
            }
        }
        let late = pf[s * 4 + 2] as u64;
        assert!(rep + late <= eligible, "step {s}: repointed {rep} + late {late} > eligible {eligible}");
        stale_s += eligible - rep - late;
        late_s += late;
        useful_s += pf[s * 4 + 1] as u64;
        assert_eq!(pf[s * 4 + 1] as usize, slots_used.len(), "step {s}: useful != distinct slots read");
        let add = |b: &mut RaceStats| {
            b.overwrites_after_read += oar;
            b.late += late_s;
            b.stale += stale_s;
            b.useful += useful_s;
        };
        add(&mut st);
        if natural {
            add(&mut nat);
        }
        sel_prev = sel_now;
    }
    let issued: u64 = (0..steps).map(|s| pf[s * 4] as u64).sum();
    let wasted: u64 = (0..steps).map(|s| pf[s * 4 + 3] as u64).sum();
    assert_eq!(issued, st.issued, "issued");
    assert_eq!(wasted, st.wasted, "wasted");
    st.mismatch += ptr_errors;
    let shed = st1.shed - st0.shed;
    assert!(shed_seen <= shed, "model saw {shed_seen} shed steps, worker shed {shed}: a job was dropped uncounted");
    let n_skipped = skipped.iter().filter(|&&x| x).count();
    let staged_steps = (0..steps).filter(|&s| s % R_NL + 1 < R_NL).count();
    eprintln!(
        "[race] steps={steps} holds={holds} enqueue_ms={:.1} total_ms={:.1} issued={issued} wasted={wasted} skipped={n_skipped}/{staged_steps} shed={shed} shed_seen={shed_seen} ptr_errors={ptr_errors}",
        t_enq.as_secs_f64() * 1e3, t_all.as_secs_f64() * 1e3
    );
    assert!(n_skipped * 4 < staged_steps, "rc 1 skips {n_skipped} of {staged_steps}: the stress would prove little");
    RaceOut { all: st, natural: nat, shed, shed_seen }
}

/// Calibrated (copy units, reader iterations) for target copy / reader times in seconds.
fn calibrate(w: &World, copy_s: f64, read_s: f64) -> (u32, u32) {
    let ring = Ring::new(R_P, w.rec);
    let pf = Dev::zeroed(16);
    let pidx: Vec<i32> = (0..R_E as i32).filter(|&e| w.is_host(e as usize)).take(R_P).collect();
    let (pi, pw) = (Dev::from(&pidx), Dev::from(&vec![1.0f32; pidx.len()]));
    let copy_units = fit_units(copy_s, |u| {
        prefetch_test::set_flags(prefetch_test::slow_copy(u));
        let t = Instant::now();
        assert_eq!(ring.stage(w.dtable.p as *const u64, pi.i32p(), pw.f32p(), 1, pidx.len(), 0, w.lo, w.hi, 0, 1, pf.u32p()), 0);
        assert_eq!(raw_moe_prefetch_drain(), 0);
        prefetch_test::set_flags(0);
        t.elapsed().as_secs_f64()
    });
    let topk: Vec<i32> = (0..R_MAXT as i32).collect();
    let dk = Dev::from(&topk);
    let ptrs = Dev::new(R_LENS.len() * R_MAXT * 8);
    let out = Dev::new(R_LENS.len() * R_MAXT * 8);
    assert_eq!(raw_moe_resolve_expert_ptrs(w.dtable.p as *const u64, dk.i32p(), R_MAXT, &w.offs, ptrs.u64p(), R_MAXT, std::ptr::null_mut()), 0);
    let read_units = fit_units(read_s, |u| {
        let t = Instant::now();
        assert_eq!(prefetch_test::hash(ptrs.u64p(), R_MAXT, &w.lens, u * 256, out.u64p()), 0);
        gpu_sync();
        t.elapsed().as_secs_f64()
    });
    (copy_units, read_units.saturating_mul(256))
}

#[laiath_test_macros::laiath_test(
    wl="ALL", suite="CI", tier="T2", status="active", needs_gpu="inference",
    model="model-agnostic", feature="dgpu-moe-3tier", exe="none", api="none",
    judgment="deterministic-assert",
)]
#[test]
fn prefetch_race_hash() {
    let gpu = GpuDevice::init().expect("GPU init");
    let w = World::new(0x2ACE, R_NL * R_E, &R_LENS, 50);
    // Slow reader ~0.4 ms (worker ahead: useful, slots overwritten after their read), medium
    // reader ~0.1 ms, fast reader (worker races the main queue); in the second half every 8th
    // forward is a hold forward (worker lags: late / stale, see race_run). v2: copies run on the
    // copy engine, so the v1 slow-copy phases (EU-copy spin) no longer exist; the worker lags
    // for real behind fast forwards, and the non-hold forwards alone reach every hazard state
    // (gated separately; B70 WP-Ob: natural late 282 / stale 2225, shed jobs 607 of 1792).
    let (_, rd_slow) = calibrate(&w, 1.2e-3, 0.4e-3);
    let (_, rd_med) = calibrate(&w, 0.4e-3, 0.1e-3);
    eprintln!("[race] calib read_slow_iters={rd_slow} read_med_iters={rd_med}");
    let sch = race_schedule(0x5EED, 256); // 2048 layers
    // Hold forwards run the slow reader: the select released by a stage's marker has run long
    // before the main queue reaches the next layer's patch, which then sees PENDING (late).
    let phase = move |fwd: usize| match (fwd % 4, fwd >= 128 && fwd % 8 == 4) {
        (_, true) => (0, rd_slow, true),
        (0, _) => (0, rd_slow, false),
        (1, _) => (0, 0, false),
        (2, _) => (0, rd_med, false),
        _ => (0, 0, false),
    };
    let out = race_run(&w, &sch, &phase);
    let (st, nat) = (&out.all, &out.natural);
    eprintln!(
        "[race] natural useful={} late={} stale_tag={} overwrites_after_read={} shed={} shed_seen={}",
        nat.useful, nat.late, nat.stale, nat.overwrites_after_read, out.shed, out.shed_seen
    );
    eprintln!(
        "[LAIATH] RACE_STATS useful={} late={} stale_tag={} overwrites_after_read={} mismatch={}",
        st.useful, st.late, st.stale, st.overwrites_after_read, st.mismatch
    );
    assert_eq!(st.mismatch, 0, "a reader saw bytes of another key: {st:?}");
    // Reaching every hazard state is a race-coverage property tuned on a dGPU (B70): on an iGPU
    // the worker sheds ~78% of jobs, so useful / overwrites_after_read land at 0 to 7 and the
    // coverage asserts flake (~1 in 3 runs on LNL/130V). The correctness assert above (no reader
    // saw another key's bytes) still runs everywhere; re-enable the coverage asserts on iGPU
    // together with the V12 rows once a B70/dGPU node exists in CI.
    if gpu.platform_kind() == PlatformKind::IntegratedUMA {
        eprintln!("[LAIATH] RACE_COVERAGE BLOCKED platform=igpu unblock=\"re-enable when a B70/dGPU node exists in CI\"");
    } else {
        assert!(st.useful > 0 && st.late > 0 && st.stale > 0 && st.overwrites_after_read > 0, "hazard state not reached: {st:?}");
        // WP-Ob: every hazard state is also reached by natural overlap (no HOLD_MID forward).
        assert!(
            nat.useful > 0 && nat.late > 0 && nat.stale > 0 && nat.overwrites_after_read > 0,
            "hazard state not reached by natural overlap: {nat:?}"
        );
    }
    gpu.sync();
    eprintln!("GPU_RAN=prefetch_race_hash");
}

#[laiath_test_macros::laiath_test(
    wl="ALL", suite="CI", tier="T2", status="active", needs_gpu="inference",
    model="model-agnostic", feature="dgpu-moe-3tier", exe="none", api="none",
    judgment="deterministic-assert",
)]
#[test]
fn prefetch_race_hash_negative_controls() {
    let gpu = GpuDevice::init().expect("GPU init");
    let lens = [8192u64, 8192];
    let e_n = 64usize;
    let w = World::new(0x4E6, 4 * e_n, &lens, 0); // every key host-resident
    let p = 4usize;
    let ring = Ring::new(p, w.rec);
    let pf = Dev::zeroed(16);
    // Slow copy (~50 ms) for the drain rows.
    let copy_units = {
        let pi = Dev::from(&[0i32, 1, 2, 3]);
        let pw = Dev::from(&[1.0f32; 4]);
        fit_units(0.05, |u| {
            prefetch_test::set_flags(prefetch_test::slow_copy(u));
            let t = Instant::now();
            assert_eq!(ring.stage(w.dtable.p as *const u64, pi.i32p(), pw.f32p(), 1, 4, 0, w.lo, w.hi, 0, 1, pf.u32p()), 0);
            assert_eq!(raw_moe_prefetch_drain(), 0);
            prefetch_test::set_flags(0);
            t.elapsed().as_secs_f64()
        })
    };
    eprintln!("[neg] copy_units={copy_units}");
    let trials = 4usize;
    let mut marker_mismatch = [0usize; 2]; // [kept, dropped]
    let mut drain_mismatch = [0usize; 2];
    for (row, dropped) in [("marker", false), ("marker", true), ("drain", false), ("drain", true)] {
        for t in 0..trials {
            ring.set_state(&Ov { tags: vec![0; 2 * p], used: vec![0; 2 * p], plan: vec![0; 2 * p], pf: [0; 4] }, &pf);
            let generation = 1 + t as u32;
            if row == "marker" {
                // Layer 1 staged (keys 0..4 of row 1) and patched; its reader is held behind a
                // host gate on the main queue; then layer 3 is staged into the same parity while
                // that reader is still pending. The marker (a main-queue barrier behind the
                // reader) must keep the stage from overwriting the slots before the reader ran.
                // A gate, not a long reader kernel: on B70 a kernel enqueued behind an unfinished
                // in-order predecessor waits for every kernel in flight on the engine, other
                // queues included (overlap diagnosis 10-18, sqbench CHAIN / NEGLIKE), so a stage
                // never overlaps an in-flight reader and a dropped marker could not show (V10 run
                // 1: marker_mismatch=0). The gate keeps the reader off the GPU instead.
                let k1: Vec<i32> = (0..4).collect();
                let pi = Dev::from(&k1);
                let pw = Dev::from(&[1.0f32; 4]);
                let row1 = unsafe { (w.dtable.p as *const u64).add(e_n) };
                let row3 = unsafe { (w.dtable.p as *const u64).add(3 * e_n) };
                assert_eq!(ring.stage(row1, pi.i32p(), pw.f32p(), 1, 4, e_n as u32, w.lo, w.hi, 1, generation, pf.u32p()), 0);
                assert_eq!(raw_moe_prefetch_drain(), 0);
                let dk = Dev::from(&k1);
                let ptrs = Dev::new(2 * 4 * 8);
                let out = Dev::zeroed(2 * 4 * 8);
                assert_eq!(raw_moe_resolve_expert_ptrs(row1, dk.i32p(), 4, &w.offs, ptrs.u64p(), 4, std::ptr::null_mut()), 0);
                assert_eq!(ring.patch(ptrs.u64p(), 4, dk.i32p(), &w.offs, e_n as u32, w.lo, w.hi, 1, generation, pf.u32p()), 0);
                // The patch must have read layer 1's READY tags before the layer-3 stage below
                // rewrites them: with the marker dropped nothing orders that stage after the patch.
                gpu_sync();
                prefetch_test::set_flags(prefetch_test::HOLD_MAIN);
                assert_eq!(prefetch_test::hash(ptrs.u64p(), 4, &w.lens, 0, out.u64p()), 0);
                prefetch_test::set_flags(prefetch_test::HOLD_MAIN | if dropped { prefetch_test::DROP_MARKER } else { 0 });
                assert_eq!(ring.stage(row3, pi.i32p(), pw.f32p(), 1, 4, 3 * e_n as u32, w.lo, w.hi, 1, generation, pf.u32p()), 0);
                if dropped {
                    // Nothing orders this stage after the gated reader: it completes first.
                    assert_eq!(raw_moe_prefetch_drain(), 0);
                } else {
                    std::thread::sleep(Duration::from_millis(20)); // it may not run: it waits on the marker
                }
                prefetch_test::set_flags(0); // opens the gate: the reader runs
                gpu_sync();
                assert_eq!(raw_moe_prefetch_drain(), 0);
                let pv = ptrs.u64s();
                assert!((0..4).all(|i| ring.slot_of(pv[i]).is_some()), "marker row: layer 1 not re-pointed");
                let keys: Vec<i32> = k1.iter().map(|&e| e + e_n as i32).collect();
                marker_mismatch[dropped as usize] += hash_mismatches(&w, &keys, &pv, &out.u64s());
            } else {
                // Slow copy of 4 host keys, then a release_host-style overwrite of the sources.
                let k: Vec<i32> = (0..4).collect();
                let pi = Dev::from(&k);
                let pw = Dev::from(&[1.0f32; 4]);
                prefetch_test::set_flags(prefetch_test::slow_copy(copy_units));
                assert_eq!(ring.stage(w.dtable.p as *const u64, pi.i32p(), pw.f32p(), 1, 4, 0, w.lo, w.hi, 0, generation, pf.u32p()), 0);
                prefetch_test::set_flags(if dropped { prefetch_test::DROP_DRAIN } else { 0 });
                assert_eq!(raw_moe_prefetch_drain(), 0);
                let orig: Vec<u8> = w.recs[..4 * w.rec].to_vec();
                let mut fresh = vec![0u8; 4 * w.rec];
                Rng::new(0xD0 + t as u64).fill(&mut fresh);
                host_slice(&w.host)[..4 * w.rec].copy_from_slice(&fresh);
                prefetch_test::set_flags(0);
                assert_eq!(raw_moe_prefetch_drain(), 0);
                let s = ring.slots.bytes();
                drain_mismatch[dropped as usize] +=
                    (0..4).filter(|&j| s[GUARD + j * w.rec..GUARD + (j + 1) * w.rec] != orig[j * w.rec..(j + 1) * w.rec]).count();
                host_slice(&w.host)[..4 * w.rec].copy_from_slice(&orig);
            }
        }
        eprintln!("[neg] row={row} dropped={dropped} done");
    }
    eprintln!(
        "[LAIATH] RACE_NEG marker_mismatch={} drain_mismatch={} (kept rows: marker={} drain={})",
        marker_mismatch[1], drain_mismatch[1], marker_mismatch[0], drain_mismatch[0]
    );
    assert_eq!(marker_mismatch[0], 0, "marker kept: mismatch");
    assert_eq!(drain_mismatch[0], 0, "drain kept: mismatch");
    assert!(marker_mismatch[1] > 0, "dropped marker not detected: the stress cannot fail");
    assert!(drain_mismatch[1] > 0, "dropped drain not detected: the stress cannot fail");
    gpu.sync();
    eprintln!("GPU_RAN=prefetch_race_hash_negative_controls");
}

#[laiath_test_macros::laiath_test(
    wl="ALL", suite="CI", tier="T2", status="active", needs_gpu="inference",
    model="model-agnostic", feature="dgpu-moe-3tier", exe="none", api="none",
    judgment="deterministic-assert",
)]
#[test]
fn prefetch_patch_preserves_resolve_outputs() {
    let gpu = GpuDevice::init().expect("GPU init");
    let nl = 6usize;
    let e_n = 64usize;
    let n_used = 8usize;
    let n_tok = 3usize;
    let n = n_tok * n_used;
    let lens = [1024u64, 1024, 1536, 512];
    let w = World::new(0x9E5, nl * e_n, &lens, 50);
    let mut rng = Rng::new(0x9E6);
    // Router logits per layer and the true top-k (rank: logit desc, ties lower id). Spread +-3:
    // with +-0.6 every logit gap is inside max_alpha 0.35 and SMoE substitutes nearly every host
    // read (V10: subs=65 repointed=0); +-3 leaves non-substituted host reads for the patch.
    let logits: Vec<Vec<f32>> = (0..nl).map(|_| (0..n_tok * e_n).map(|_| (rng.unit() * 2.0 - 1.0) * 3.0).collect()).collect();
    let topk: Vec<Vec<i32>> = logits
        .iter()
        .map(|lg| {
            let mut v = Vec::new();
            for t in 0..n_tok {
                let row = &lg[t * e_n..(t + 1) * e_n];
                let mut ids: Vec<usize> = (0..e_n).collect();
                ids.sort_by(|&x, &y| row[y].partial_cmp(&row[x]).unwrap().then(x.cmp(&y)));
                v.extend(ids[..n_used].iter().map(|&x| x as i32));
            }
            v
        })
        .collect();
    let dlog: Vec<Dev> = logits.iter().map(|l| Dev::from(l)).collect();
    let dtopk: Vec<Dev> = topk.iter().map(|t| Dev::from(t)).collect();
    let pw = Dev::from(&vec![1.0f32; n]);
    let run = |with_pf: bool| -> (Vec<u32>, Vec<u32>, Vec<Vec<u64>>, usize) {
        let hits = Dev::zeroed(nl * e_n * 4);
        let cnt = Dev::zeroed(2 * nl * 4); // subs[nl], host_demand[nl]
        let ring = Ring::new(4, w.rec);
        let pf = Dev::zeroed(16);
        let mut out = Vec::new();
        let mut rep = 0usize;
        for l in 0..nl {
            if with_pf && l + 1 < nl {
                let rc = ring.stage(
                    unsafe { (w.dtable.p as *const u64).add((l + 1) * e_n) }, dtopk[l + 1].i32p(), pw.f32p(), n_tok, n_used,
                    ((l + 1) * e_n) as u32, w.lo, w.hi, (l + 1) % 2, 1, pf.u32p(),
                );
                assert_eq!(rc, 0);
                assert_eq!(raw_moe_prefetch_drain(), 0);
            }
            let ptrs = Dev::zeroed(4 * n * 8);
            let smoe = SmoeSubst {
                router_logits: dlog[l].f32p(), n_experts: e_n, n_used, logits_stride: 0, vram_lo: w.lo, vram_hi: w.hi, max_alpha: 0.35,
                subs: cnt.u32p(), host_demand: unsafe { cnt.u32p().add(nl) },
            };
            let rc = raw_moe_resolve_layer_expert_ptrs_smoe(
                w.dtable.p as *const u64, hits.u32p(), nl, l, dtopk[l].i32p(), n, &w.offs, ptrs.u64p(), n, &smoe,
            );
            assert_eq!(rc, 0);
            if with_pf {
                assert_eq!(ring.patch(ptrs.u64p(), n, dtopk[l].i32p(), &w.offs, (l * e_n) as u32, w.lo, w.hi, l % 2, 1, pf.u32p()), 0);
            }
            gpu_sync();
            let v = ptrs.u64s();
            rep += (0..n).filter(|&i| ring.slot_of(v[i]).is_some()).count();
            out.push(v);
        }
        gpu_sync();
        (hits.u32s(), cnt.u32s(), out, rep)
    };
    let (hits_a, cnt_a, ptrs_a, _) = run(false);
    let (hits_b, cnt_b, ptrs_b, rep) = run(true);
    assert_eq!(hits_a, hits_b, "hits changed by stage+patch");
    assert_eq!(cnt_a, cnt_b, "subs / host_demand changed by stage+patch");
    let subs: u32 = cnt_a[..nl].iter().sum();
    assert!(subs > 0 && rep > 0, "vacuous: subs={subs} repointed={rep}");
    let mut repointed = 0;
    for l in 0..nl {
        for i in 0..n {
            let (a, b) = (&ptrs_a[l], &ptrs_b[l]);
            let e = topk[l][i] as usize;
            let b_in_ring = (0..4).all(|p| b[p * n + i] != a[p * n + i]);
            if b_in_ring {
                // Re-pointed only a non-substituted host read of its own key.
                assert_eq!(a[i], w.table[l * e_n + e] + w.offs[0], "layer {l} entry {i}: substituted entry re-pointed");
                assert!(w.is_host(l * e_n + e), "layer {l} entry {i}: VRAM entry re-pointed");
                repointed += 1;
            } else {
                for p in 0..4 {
                    assert_eq!(a[p * n + i], b[p * n + i], "layer {l} entry {i} plane {p}: non-repointed ptr changed");
                }
            }
        }
    }
    assert_eq!(repointed, rep);
    eprintln!("[preserve] layers={nl} subs={subs} repointed={rep}");
    gpu.sync();
    eprintln!("GPU_RAN=prefetch_patch_preserves_resolve_outputs");
}

#[laiath_test_macros::laiath_test(
    wl="ALL", suite="CI", tier="T2", status="active", needs_gpu="inference",
    model="model-agnostic", feature="dgpu-moe-3tier", exe="none", api="none",
    judgment="deterministic-assert",
)]
#[test]
fn prefetch_recycle_and_teardown_drain_side() {
    let lens = [16_384u64, 16_384];
    let e_n = 16usize;
    // (a) laiath_gpu_recycle_queue drains the side queue before deleting the main queues.
    let units = {
        let gpu = GpuDevice::init().expect("GPU init");
        let w = World::new(0x2EC, e_n, &lens, 0);
        let ring = Ring::new(4, w.rec);
        let pf = Dev::zeroed(16);
        let pi = Dev::from(&[0i32, 1, 2, 3]);
        let pw = Dev::from(&[1.0f32; 4]);
        let units = fit_units(0.15, |u| {
            prefetch_test::set_flags(prefetch_test::slow_copy(u));
            let t = Instant::now();
            assert_eq!(ring.stage(w.dtable.p as *const u64, pi.i32p(), pw.f32p(), 1, 4, 0, w.lo, w.hi, 0, 1, pf.u32p()), 0);
            assert_eq!(raw_moe_prefetch_drain(), 0);
            prefetch_test::set_flags(0);
            t.elapsed().as_secs_f64()
        });
        prefetch_test::set_flags(prefetch_test::slow_copy(units));
        assert_eq!(ring.stage(w.dtable.p as *const u64, pi.i32p(), pw.f32p(), 1, 4, 0, w.lo, w.hi, 1, 7, pf.u32p()), 0);
        prefetch_test::set_flags(0);
        let t = Instant::now();
        gpu.recycle_queue();
        let dt = t.elapsed();
        let tags = ring.tags.u64s(); // main queue (new) only; no side drain here
        let want: Vec<u64> = (0..4).map(|e| tag(7, e, true)).collect();
        assert_eq!(tags[4..8], want[..], "recycle returned before the side queue finished (tags not READY)");
        eprintln!("[recycle] slow stage then recycle: {:.1} ms, tags READY", dt.as_secs_f64() * 1e3);
        units
    };
    // (b) runtime teardown drains the side queue: slots in host USM, checked after shutdown.
    let gpu = GpuDevice::init().expect("GPU init");
    let w = World::new(0x7EA, e_n, &lens, 0);
    let p = 4usize;
    let host_slots = HostBuffer::new(2 * p * w.rec).expect("malloc_host");
    host_slice(&host_slots).fill(SENTINEL);
    let (tags, used, plan, pf) = (Dev::zeroed(16 * p), Dev::zeroed(8 * p), plan_mirror(p), Dev::zeroed(16));
    let pi = Dev::from(&[0i32, 1, 2, 3]);
    let pw = Dev::from(&[1.0f32; 4]);
    prefetch_test::set_flags(prefetch_test::slow_copy(units)); // ~150 ms copy in flight at shutdown
    let rc = raw_moe_prefetch_stage(&PrefetchStage {
        table_layer: w.dtable.p as *const u64, pred_idx: pi.i32p(), pred_wgt: pw.f32p(), n_tok: 1, n_used: 4, key_base: 0,
        vram_lo: w.lo, vram_hi: w.hi, tags: tags.u64p(), used: used.u32p(), plan: plan.as_mut_ptr() as *mut u64,
        slots: host_slots.as_mut_ptr(), slot_bytes: w.rec, p, parity: 0, generation: 1, pf: pf.u32p(), min_wgt: 0.0,
    });
    assert_eq!(rc, 0);
    prefetch_test::set_flags(0);
    let t = Instant::now();
    drop(gpu); // laiath_gpu_shutdown: side queue first
    let dt = t.elapsed();
    let s = host_slice(&host_slots);
    for j in 0..4 {
        assert!(s[j * w.rec..(j + 1) * w.rec] == *w.host_rec(j), "slot {j} incomplete after teardown");
    }
    eprintln!("[teardown] shutdown with an in-flight slow copy: {:.1} ms, slots complete", dt.as_secs_f64() * 1e3);
    // Buffers outlive the runtime here (frees after shutdown are no-ops): intentional leak.
    std::mem::forget((tags, used, plan, pf, pi, pw, w));
    eprintln!("GPU_RAN=prefetch_recycle_and_teardown_drain_side");
}

#[cfg(test)]
mod __laiath_dump {
    laiath_test_meta::dump_meta_test!();
}
