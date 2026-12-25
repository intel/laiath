// Copyright (C) 2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0

//! dGPU SMoE tier ops (10-10 WP-K, plan §4): prefill SoA gather, kernel event
//! wait/release, device expert-table resolve, ordered table apply.
//!
//! Needs a GPU (fails at `GpuDevice::init` otherwise). Every buffer holds
//! distinct pseudo-random bytes, so an equality can only come from the kernel
//! under test; destination buffers carry sentinel guard bands so an
//! out-of-bounds write fails the byte comparison.
//!
//! Run:
//!   cargo test --offline -p laiath-kernels --features sycl \
//!     --test moe_tier_ops_test -- --test-threads=1 --nocapture

#![cfg(feature = "sycl")]

use laiath_kernels::gpu::{
    depend_on_copies, kernel_events_live, raw_free_tracked, raw_gpu_event_wait_release,
    raw_malloc_device_only, raw_memcpy_d2h, raw_memcpy_h2d, raw_memcpy_h2d_copy_queue,
    raw_moe_prefill_gather_soa, raw_moe_resolve_expert_ptrs, raw_moe_resolve_expert_ptrs_smoe,
    raw_moe_resolve_layer_expert_ptrs, raw_moe_resolve_layer_expert_ptrs_smoe, raw_moe_table_apply,
    smoe_alpha_thresholds, GatherPlane, GpuDevice, HostBuffer, SmoeSubst,
};
use std::cmp::Ordering;
use std::time::Instant;

const N_EXPERTS: usize = 256;
// Qwen3.6-35B-A3B expert shapes: gate/up 512x2048 Q4_K, down 2048x512.
const NB_GU: usize = 512 * 2048 / 256;
const NB_DOWN_K: usize = 2048 * 512 / 256;
const NB_DOWN_Q8: usize = 2048 * 512 / 32;
const SENTINEL: u8 = 0xA5;
const GUARD: usize = 64 * 1024;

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
fn u32s(b: &[u8]) -> Vec<u32> {
    b.chunks_exact(4).map(|c| u32::from_le_bytes(c.try_into().unwrap())).collect()
}
fn median(mut v: Vec<f64>) -> f64 {
    v.sort_by(|a, b| a.partial_cmp(b).unwrap());
    v[v.len() / 2]
}

/// Plane (record offset, len) list of one expert record `[gate|up|down]`, in the
/// order of moe_qwen.rs:1948-1972 (gate d,dm,sc,qs; up d,dm,sc,qs; down planes).
fn record_planes(down_dtype: u32) -> (Vec<(usize, usize)>, usize) {
    let gl = NB_GU * 144;
    let mut v = Vec::new();
    for base in [0, gl] {
        let nb = NB_GU;
        v.push((base, nb * 2));
        v.push((base + nb * 2, nb * 2));
        v.push((base + nb * 4, nb * 12));
        v.push((base + nb * 16, nb * 128));
    }
    let db = 2 * gl;
    let sizes: Vec<usize> = match down_dtype {
        12 => [2, 2, 12, 128].iter().map(|s| s * NB_DOWN_K).collect(),
        13 => [2, 2, 12, 32, 128].iter().map(|s| s * NB_DOWN_K).collect(),
        14 => [128, 64, 16, 2].iter().map(|s| s * NB_DOWN_K).collect(),
        8 => [2, 32].iter().map(|s| s * NB_DOWN_Q8).collect(),
        _ => unreachable!(),
    };
    let mut off = db;
    for s in sizes {
        v.push((off, s));
        off += s;
    }
    (v, off)
}

/// Plane-major image descriptors for `n` experts (prefill_soa_arena layout).
fn image_planes(rec: &[(usize, usize)], n: usize) -> (Vec<GatherPlane>, usize) {
    let mut out = Vec::new();
    let mut dst = 0usize;
    for &(src_off, len) in rec {
        out.push(GatherPlane { src_off: src_off as u64, len: len as u64, dst_off: dst as u64 });
        dst += n * len;
    }
    (out, dst)
}

/// Host reference of the gather: image[dst_off + e*len + j] = rec_e[src_off + j].
fn reference_image(recs: &[&[u8]], planes: &[GatherPlane], total: usize) -> Vec<u8> {
    let mut img = vec![SENTINEL; total];
    for p in planes {
        let (so, l, d) = (p.src_off as usize, p.len as usize, p.dst_off as usize);
        for (e, r) in recs.iter().enumerate() {
            img[d + e * l..d + (e + 1) * l].copy_from_slice(&r[so..so + l]);
        }
    }
    img
}

/// Run one gather into `dst` (sentinel-filled, with guard bands), wait, and
/// return the whole buffer (guards included).
fn gather_and_read(
    gpu: &GpuDevice, src_tab: &HostBuffer, n: usize, planes: &[GatherPlane], dst: *mut u8,
    image_bytes: usize,
) -> (Vec<u8>, f64) {
    let total = GUARD + image_bytes + GUARD;
    h2d(dst, &vec![SENTINEL; total]);
    gpu.sync();
    let t0 = Instant::now();
    let ev = raw_moe_prefill_gather_soa(
        src_tab.as_ptr() as *const *const u8, n, planes, unsafe { dst.add(GUARD) },
    )
    .expect("gather rejected a valid descriptor");
    assert_ne!(ev, 0, "gather returned no event");
    assert_eq!(raw_gpu_event_wait_release(ev), 0, "event wait");
    let secs = t0.elapsed().as_secs_f64();
    gpu.sync();
    (d2h(dst, total), secs)
}

fn check_image(got: &[u8], want: &[u8], what: &str) {
    let img = &got[GUARD..GUARD + want.len()];
    assert!(got[..GUARD].iter().all(|&b| b == SENTINEL), "{what}: head guard overwritten");
    assert!(got[GUARD + want.len()..].iter().all(|&b| b == SENTINEL), "{what}: tail guard overwritten");
    if img != want {
        let first = img.iter().zip(want).position(|(a, b)| a != b).unwrap();
        panic!("{what}: image mismatch at byte {first} of {}", want.len());
    }
}

#[laiath_test_macros::laiath_test(
    wl="ALL", suite="CI", tier="T2", status="active", needs_gpu="inference",
    model="model-agnostic", feature="dgpu-moe-3tier", exe="none", api="none",
    judgment="deterministic-assert",
)]
#[test]
fn gather_bytes_exact_mixed_sources() {
    let gpu = GpuDevice::init().expect("GPU init");
    let live0 = kernel_events_live();
    for (case, dtype) in [12u32, 13, 14, 8].into_iter().enumerate() {
        let (rec, s) = record_planes(dtype);
        if dtype == 14 {
            assert_eq!(s, 2_039_808, "production record size S");
        }
        let stride = s.div_ceil(4096) * 4096;
        let (planes, image_bytes) = image_planes(&rec, N_EXPERTS);
        assert_eq!(image_bytes, N_EXPERTS * s);

        // Records (host reference) and a source kind per expert: 0 VRAM, 1 staged, 2 pinned host.
        let mut rng = Rng::new(0xC0DE + case as u64);
        let mut recs = vec![0u8; N_EXPERTS * stride];
        rng.fill(&mut recs);
        let kind: Vec<usize> = (0..N_EXPERTS).map(|_| rng.below(3)).collect();
        let n_kind = |k: usize| kind.iter().filter(|&&x| x == k).count().max(1);
        let vram = dev_alloc(n_kind(0) * stride);
        let stg = dev_alloc(n_kind(1) * stride);
        let stg_src = HostBuffer::new(n_kind(1) * stride).expect("malloc_host");
        let host = HostBuffer::new(n_kind(2) * stride).expect("malloc_host");
        let src_tab = HostBuffer::new(N_EXPERTS * 8).expect("malloc_host");
        let mut slot = [0usize; 3];
        let mut tab = vec![0u64; N_EXPERTS];
        for e in 0..N_EXPERTS {
            let r = &recs[e * stride..(e + 1) * stride];
            let k = kind[e];
            let off = slot[k] * stride;
            slot[k] += 1;
            tab[e] = match k {
                0 => {
                    h2d(unsafe { vram.add(off) }, r);
                    vram as u64 + off as u64
                }
                1 => {
                    // Production staging: async H2D on the copy queue + depend_on_copies().
                    host_slice(&stg_src)[off..off + stride].copy_from_slice(r);
                    let d = unsafe { stg.add(off) };
                    assert_eq!(raw_memcpy_h2d_copy_queue(d, unsafe { stg_src.as_ptr().add(off) }, stride), 0);
                    d as u64
                }
                _ => {
                    host_slice(&host)[off..off + stride].copy_from_slice(r);
                    host.as_ptr() as u64 + off as u64
                }
            };
        }
        host_slice(&src_tab).copy_from_slice(as_bytes(&tab));
        assert_eq!(depend_on_copies(), 0);

        let rec_refs: Vec<&[u8]> = (0..N_EXPERTS).map(|e| &recs[e * stride..(e + 1) * stride]).collect();
        let want = reference_image(&rec_refs, &planes, image_bytes);
        let dst = dev_alloc(GUARD + image_bytes + GUARD);
        // Three repeats into the same arena (re-sentinelled): byte-exact every time.
        let mut t_mixed = Vec::new();
        for rep in 0..3 {
            let (got, secs) = gather_and_read(&gpu, &src_tab, N_EXPERTS, &planes, dst, image_bytes);
            check_image(&got, &want, &format!("dtype {dtype} rep {rep}"));
            t_mixed.push(secs);
        }

        // Informational bandwidth: every expert from VRAM (slots reused cyclically).
        let nv = n_kind(0);
        let vtab: Vec<u64> = (0..N_EXPERTS).map(|e| vram as u64 + ((e % nv) * stride) as u64).collect();
        host_slice(&src_tab).copy_from_slice(as_bytes(&vtab));
        let vrefs: Vec<&[u8]> = (0..N_EXPERTS)
            .map(|e| {
                let src_e = (0..N_EXPERTS).filter(|&x| kind[x] == 0).nth(e % nv).unwrap();
                &recs[src_e * stride..(src_e + 1) * stride]
            })
            .collect();
        let vwant = reference_image(&vrefs, &planes, image_bytes);
        let mut t_vram = Vec::new();
        for rep in 0..3 {
            let (got, secs) = gather_and_read(&gpu, &src_tab, N_EXPERTS, &planes, dst, image_bytes);
            check_image(&got, &vwant, &format!("dtype {dtype} vram rep {rep}"));
            t_vram.push(secs);
        }
        let gb = image_bytes as f64 / 1e9;
        eprintln!(
            "[gather] dtype={dtype} S={s} planes={} image_bytes={image_bytes} vram={} staged={} host={} \
             mixed_ms={:.2} mixed_GBps={:.1} vram_ms={:.2} vram_GBps={:.1}",
            planes.len(), slot[0], slot[1], slot[2],
            median(t_mixed.clone()) * 1e3, gb / median(t_mixed), median(t_vram.clone()) * 1e3, gb / median(t_vram)
        );
        for (p, n) in [(dst, GUARD + image_bytes + GUARD), (vram, n_kind(0) * stride), (stg, n_kind(1) * stride)] {
            raw_free_tracked(p, n);
        }
    }

    // Odd shapes: unaligned offsets / lengths (byte path), an empty plane, a
    // multi-chunk plane with a tail, 7 experts split over VRAM and pinned host.
    let n = 7usize;
    let rec_len = 32 * 1024;
    let shape = [(3usize, 1001usize), (1100, 7), (2048, 17_600), (0, 0), (20_003, 33)];
    let mut planes = Vec::new();
    let mut dst = 0usize;
    for (so, l) in shape {
        planes.push(GatherPlane { src_off: so as u64, len: l as u64, dst_off: dst as u64 });
        dst += n * l + 5; // gaps between planes stay sentinel
    }
    let image_bytes = dst;
    let mut rng = Rng::new(77);
    let mut recs = vec![0u8; n * rec_len];
    rng.fill(&mut recs);
    let vram = dev_alloc(n * rec_len);
    let host = HostBuffer::new(n * rec_len).expect("malloc_host");
    let src_tab = HostBuffer::new(n * 8).expect("malloc_host");
    let mut tab = vec![0u64; n];
    for e in 0..n {
        let r = &recs[e * rec_len..(e + 1) * rec_len];
        if e % 2 == 0 {
            h2d(unsafe { vram.add(e * rec_len) }, r);
            tab[e] = vram as u64 + (e * rec_len) as u64;
        } else {
            host_slice(&host)[e * rec_len..(e + 1) * rec_len].copy_from_slice(r);
            tab[e] = host.as_ptr() as u64 + (e * rec_len) as u64;
        }
    }
    host_slice(&src_tab).copy_from_slice(as_bytes(&tab));
    let rec_refs: Vec<&[u8]> = (0..n).map(|e| &recs[e * rec_len..(e + 1) * rec_len]).collect();
    let want = reference_image(&rec_refs, &planes, image_bytes);
    let dbuf = dev_alloc(GUARD + image_bytes + GUARD);
    for rep in 0..3 {
        let (got, _) = gather_and_read(&gpu, &src_tab, n, &planes, dbuf, image_bytes);
        check_image(&got, &want, &format!("odd shapes rep {rep}"));
    }
    raw_free_tracked(dbuf, GUARD + image_bytes + GUARD);
    raw_free_tracked(vram, n * rec_len);
    assert_eq!(kernel_events_live(), live0, "event handles leaked");
    eprintln!("GPU_RAN=gather_bytes_exact_mixed_sources");
}

#[laiath_test_macros::laiath_test(
    wl="ALL", suite="CI", tier="T2", status="active", needs_gpu="inference",
    model="model-agnostic", feature="dgpu-moe-3tier", exe="none", api="none",
    judgment="deterministic-assert",
)]
#[test]
fn gather_rejects_bad_descriptor() {
    let gpu = GpuDevice::init().expect("GPU init");
    let live0 = kernel_events_live();
    let n = 4usize;
    let len = 4096usize;
    let src = dev_alloc(n * len);
    let mut rng = Rng::new(5);
    let mut recs = vec![0u8; n * len];
    rng.fill(&mut recs);
    h2d(src, &recs);
    let src_tab = HostBuffer::new(n * 8).expect("malloc_host");
    let tab: Vec<u64> = (0..n).map(|e| src as u64 + (e * len) as u64).collect();
    host_slice(&src_tab).copy_from_slice(as_bytes(&tab));
    let tabp = src_tab.as_ptr() as *const *const u8;
    let dst = dev_alloc(GUARD + 2 * n * len + GUARD);
    let dbase = unsafe { dst.add(GUARD) };
    let ok = [
        GatherPlane { src_off: 0, len: 2048, dst_off: 0 },
        GatherPlane { src_off: 2048, len: 2048, dst_off: (n * 2048) as u64 },
    ];

    let rejected = |what: &str, r: Result<u64, i32>| {
        assert!(r.is_err(), "{what}: expected rejection, got {r:?}");
    };
    rejected("n_planes=0", raw_moe_prefill_gather_soa(tabp, n, &[], dbase));
    rejected("n_planes=17", raw_moe_prefill_gather_soa(tabp, n, &[ok[0]; 17], dbase));
    rejected("null dst", raw_moe_prefill_gather_soa(tabp, n, &ok, std::ptr::null_mut()));
    rejected("null src_tab", raw_moe_prefill_gather_soa(std::ptr::null(), n, &ok, dbase));
    let overlap = [ok[0], GatherPlane { src_off: 2048, len: 2048, dst_off: (n * 2048 - 16) as u64 }];
    rejected("overlapping dst planes", raw_moe_prefill_gather_soa(tabp, n, &overlap, dbase));
    let huge = [GatherPlane { src_off: 0, len: u64::MAX / 2, dst_off: 0 }];
    rejected("len*n overflow", raw_moe_prefill_gather_soa(tabp, n, &huge, dbase));
    let src_ovf = [GatherPlane { src_off: u64::MAX - 8, len: 64, dst_off: 0 }];
    rejected("src_off+len overflow", raw_moe_prefill_gather_soa(tabp, n, &src_ovf, dbase));
    let null_tab = HostBuffer::new(n * 8).expect("malloc_host");
    let mut t2 = tab.clone();
    t2[2] = 0;
    host_slice(&null_tab).copy_from_slice(as_bytes(&t2));
    rejected("null src_tab entry", raw_moe_prefill_gather_soa(null_tab.as_ptr() as _, n, &ok, dbase));
    let plain: Vec<u64> = tab.clone(); // not USM: the device could not read it
    rejected("non-USM src_tab", raw_moe_prefill_gather_soa(plain.as_ptr() as _, n, &ok, dbase));
    let dev_tab = dev_alloc(n * 8);
    h2d(dev_tab, as_bytes(&tab));
    rejected("device-only src_tab", raw_moe_prefill_gather_soa(dev_tab as _, n, &ok, dbase));
    let plain_dst = vec![0u8; 2 * n * len];
    rejected("non-USM dst", raw_moe_prefill_gather_soa(tabp, n, &ok, plain_dst.as_ptr() as *mut u8));
    assert_eq!(kernel_events_live(), live0, "a rejected gather registered an event");
    assert_eq!(raw_moe_prefill_gather_soa(tabp, 0, &ok, dbase), Ok(0), "n_experts=0 is a no-op");

    // Resolve / apply reject too.
    let tbl = dev_alloc(64 * 8);
    let idx = dev_alloc(64 * 4);
    let out = dev_alloc(64 * 13 * 8);
    let (t, i, o) = (tbl as *const u64, idx as *const i32, out as *mut u64);
    let nul = std::ptr::null_mut();
    assert_eq!(raw_moe_resolve_expert_ptrs(t, i, 8, &[], o, 64, nul), -1, "resolve n_planes=0");
    assert_eq!(raw_moe_resolve_expert_ptrs(t, i, 8, &[0; 14], o, 64, nul), -1, "resolve n_planes=14");
    assert_eq!(raw_moe_resolve_expert_ptrs(std::ptr::null(), i, 8, &[0], o, 64, nul), -1, "resolve null table");
    assert_eq!(raw_moe_resolve_expert_ptrs(t, i, 8, &[0], std::ptr::null_mut(), 64, nul), -1, "resolve null out");
    assert_eq!(raw_moe_table_apply(tbl as *mut u64, &[0; 513], &[0; 513]), -1, "apply n=513");
    assert_eq!(raw_moe_table_apply(tbl as *mut u64, &[1, -1], &[1, 2]), -1, "apply idx<0");
    assert_eq!(raw_moe_table_apply(tbl as *mut u64, &[1, 2], &[1]), -1, "apply len mismatch");
    assert_eq!(raw_moe_table_apply(std::ptr::null_mut(), &[1], &[1]), -1, "apply null table");

    // A valid call after all the rejections is still byte-exact.
    let rec_refs: Vec<&[u8]> = (0..n).map(|e| &recs[e * len..(e + 1) * len]).collect();
    let want = reference_image(&rec_refs, &ok, 2 * n * 2048);
    let (got, _) = gather_and_read(&gpu, &src_tab, n, &ok, dst, 2 * n * 2048);
    check_image(&got[..GUARD + 2 * n * 2048 + GUARD], &want, "valid after rejections");
    for (p, b) in [(src, n * len), (dst, GUARD + 2 * n * len + GUARD), (dev_tab, n * 8), (tbl, 512), (idx, 256), (out, 64 * 13 * 8)] {
        raw_free_tracked(p, b);
    }
    eprintln!("GPU_RAN=gather_rejects_bad_descriptor");
}

/// Plane offsets inside an expert record, upload order of moe_qwen.rs:2008-2013.
fn plane_offs(gl: usize, ul: usize, dl: usize, dtype: u32) -> Vec<u64> {
    let mut v = Vec::new();
    for (base, len) in [(0, gl), (gl, ul)] {
        let nb = len / 144;
        v.extend([base, base + nb * 2, base + nb * 4, base + nb * 16]);
    }
    let b = gl + ul;
    match dtype {
        12 => { let nb = dl / 144; v.extend([b, b + nb * 2, b + nb * 4, b + nb * 16]); }
        13 => { let nb = dl / 176; v.extend([b, b + nb * 2, b + nb * 4, b + nb * 16, b + nb * 48]); }
        14 => { let nb = dl / 210; v.extend([b, b + nb * 128, b + nb * 192, b + nb * 208]); }
        8 => { let nb = dl / 34; v.extend([b, b + nb * 2]); }
        _ => unreachable!(),
    }
    v.into_iter().map(|x| x as u64).collect()
}

/// Host-side pointer arrays exactly as the moe_qwen.rs:1948-1972 push loop builds them.
fn legacy_push_arrays(bases: &[u64], gl: usize, ul: usize, dl: usize, dtype: u32) -> Vec<Vec<u64>> {
    let (mut gd, mut gdm, mut gsc, mut gqs) = (vec![], vec![], vec![], vec![]);
    let (mut udv, mut udm, mut usc, mut uqs) = (vec![], vec![], vec![], vec![]);
    let (mut dp0, mut dp1, mut dp2, mut dp3, mut dp4) = (vec![], vec![], vec![], vec![], vec![]);
    for &base in bases {
        let base = base as usize;
        let nb = gl / 144; let (d, dm, sc) = (nb * 2, nb * 2, nb * 12);
        gd.push(base); gdm.push(base + d); gsc.push(base + d + dm); gqs.push(base + d + dm + sc);
        let up = base + gl;
        let nb = ul / 144; let (d, dm, sc) = (nb * 2, nb * 2, nb * 12);
        udv.push(up); udm.push(up + d); usc.push(up + d + dm); uqs.push(up + d + dm + sc);
        let db = base + gl + ul;
        match dtype {
            12 => { let nb = dl / 144; let (a, b, c) = (nb * 2, nb * 2, nb * 12);
                    dp0.push(db); dp1.push(db + a); dp2.push(db + a + b); dp3.push(db + a + b + c); }
            13 => { let nb = dl / 176; let (a, b, c, qh) = (nb * 2, nb * 2, nb * 12, nb * 32);
                    dp0.push(db); dp1.push(db + a); dp2.push(db + a + b); dp3.push(db + a + b + c);
                    dp4.push(db + a + b + c + qh); }
            14 => { let nb = dl / 210; let (ql, qh, sc) = (nb * 128, nb * 64, nb * 16);
                    dp0.push(db); dp1.push(db + ql); dp2.push(db + ql + qh); dp3.push(db + ql + qh + sc); }
            8 => { let nb = dl / 34; dp0.push(db); dp1.push(db + nb * 2); }
            _ => unreachable!(),
        }
    }
    [gd, gdm, gsc, gqs, udv, udm, usc, uqs, dp0, dp1, dp2, dp3, dp4]
        .into_iter()
        .filter(|v| !v.is_empty())
        .map(|v| v.into_iter().map(|x| x as u64).collect())
        .collect()
}

#[laiath_test_macros::laiath_test(
    wl="ALL", suite="CI", tier="T2", status="active", needs_gpu="inference",
    model="model-agnostic", feature="dgpu-moe-3tier", exe="none", api="none",
    judgment="deterministic-assert",
)]
#[test]
fn resolve_matches_host_arrays() {
    let gpu = GpuDevice::init().expect("GPU init");
    let gl = NB_GU * 144;
    let mut rng = Rng::new(0xBEEF);
    // Table: plausible distinct, 4 KiB-aligned record bases (never dereferenced).
    let table: Vec<u64> = (0..N_EXPERTS).map(|_| 0x7000_0000_0000 + (rng.next() % (1 << 30)) * 4096).collect();
    let dtab = dev_alloc(N_EXPERTS * 8);
    h2d(dtab, as_bytes(&table));
    for dtype in [12u32, 13, 14, 8] {
        let dl = match dtype { 12 => NB_DOWN_K * 144, 13 => NB_DOWN_K * 176, 14 => NB_DOWN_K * 210, _ => NB_DOWN_Q8 * 34 };
        let offs = plane_offs(gl, gl, dl, dtype);
        for n_total in [8usize, 24, 48] {
            let topk: Vec<i32> = (0..n_total).map(|_| rng.below(N_EXPERTS) as i32).collect();
            let didx = dev_alloc(n_total * 4);
            h2d(didx, as_bytes(&topk));
            let cap = 13 * n_total + 64; // trailing guard words
            let dout = dev_alloc(cap * 8);
            h2d(dout, &vec![SENTINEL; cap * 8]);
            gpu.sync();
            let rc = raw_moe_resolve_expert_ptrs(
                dtab as *const u64, didx as *const i32, n_total, &offs, dout as *mut u64, n_total, std::ptr::null_mut(),
            );
            assert_eq!(rc, 0);
            gpu.sync();
            let got = u64s(&d2h(dout, cap * 8));
            let bases: Vec<u64> = topk.iter().map(|&i| table[i as usize]).collect();
            let want: Vec<u64> = legacy_push_arrays(&bases, gl, gl, dl, dtype).concat();
            assert_eq!(want.len(), offs.len() * n_total);
            assert_eq!(&got[..want.len()], &want[..], "dtype {dtype} n_total {n_total}");
            let guard = u64::from_le_bytes([SENTINEL; 8]);
            assert!(got[want.len()..].iter().all(|&w| w == guard), "dtype {dtype} n_total {n_total}: OOB write");
            raw_free_tracked(didx, n_total * 4);
            raw_free_tracked(dout, cap * 8);
        }
        eprintln!("[resolve] dtype={dtype} planes={} ok", offs.len());
    }
    raw_free_tracked(dtab, N_EXPERTS * 8);
    eprintln!("GPU_RAN=resolve_matches_host_arrays");
}

#[laiath_test_macros::laiath_test(
    wl="ALL", suite="CI", tier="T2", status="active", needs_gpu="inference",
    model="model-agnostic", feature="dgpu-moe-3tier", exe="none", api="none",
    judgment="deterministic-assert",
)]
#[test]
fn resolve_hits_count() {
    let gpu = GpuDevice::init().expect("GPU init");
    let mut rng = Rng::new(0xFACE);
    let mut table: Vec<u64> = (0..N_EXPERTS).map(|e| 0x1000_0000 + (e as u64) * 0x20_0000).collect();
    table[255] = 0; // unfilled entry: pointers 0, not counted
    let dtab = dev_alloc(N_EXPERTS * 8);
    h2d(dtab, as_bytes(&table));
    let hits = dev_alloc(N_EXPERTS * 4);
    h2d(hits, &vec![0u8; N_EXPERTS * 4]);
    let n_total = 48usize;
    let iters = 200usize;
    let offs = [0u64, 0x100, 0x2000];
    let dout = dev_alloc(iters * offs.len() * n_total * 8);
    let mut want = vec![0u32; N_EXPERTS];
    let mut want_ptrs = Vec::new();
    // Distinct index buffers per iteration (no host sync inside the loop).
    let didx = dev_alloc(iters * n_total * 4);
    let mut all_idx = Vec::new();
    for _ in 0..iters {
        for _ in 0..n_total {
            let i = if rng.below(10) == 0 { 255 } else { rng.below(N_EXPERTS) };
            all_idx.push(i as i32);
        }
    }
    h2d(didx, as_bytes(&all_idx));
    gpu.sync();
    for it in 0..iters {
        let idx = &all_idx[it * n_total..(it + 1) * n_total];
        let out = unsafe { (dout as *mut u64).add(it * offs.len() * n_total) };
        let hp = if it % 5 == 4 { std::ptr::null_mut() } else { hits as *mut u32 }; // some uncounted calls
        let rc = raw_moe_resolve_expert_ptrs(
            dtab as *const u64, unsafe { (didx as *const i32).add(it * n_total) }, n_total, &offs, out, n_total, hp,
        );
        assert_eq!(rc, 0);
        for p in 0..offs.len() {
            for &i in idx {
                let b = table[i as usize];
                want_ptrs.push(if b == 0 { 0 } else { b + offs[p] });
            }
        }
        if !hp.is_null() {
            for &i in idx {
                if table[i as usize] != 0 {
                    want[i as usize] += 1;
                }
            }
        }
    }
    gpu.sync();
    let got = u32s(&d2h(hits, N_EXPERTS * 4));
    assert_eq!(got, want, "hit counters");
    assert_eq!(got[255], 0);
    let gp = u64s(&d2h(dout, iters * offs.len() * n_total * 8));
    assert_eq!(gp, want_ptrs, "resolved pointers");
    eprintln!("[hits] total={} max={}", want.iter().sum::<u32>(), want.iter().max().unwrap());
    for (p, b) in [(dtab, N_EXPERTS * 8), (hits, N_EXPERTS * 4), (dout, iters * offs.len() * n_total * 8), (didx, iters * n_total * 4)] {
        raw_free_tracked(p, b);
    }
    eprintln!("GPU_RAN=resolve_hits_count");
}

#[laiath_test_macros::laiath_test(
    wl="ALL", suite="CI", tier="T2", status="active", needs_gpu="inference",
    model="model-agnostic", feature="dgpu-moe-3tier", exe="none", api="none",
    judgment="deterministic-assert",
)]
#[test]
fn table_apply_in_order() {
    let gpu = GpuDevice::init().expect("GPU init");
    let e = N_EXPERTS;
    let mut host_table: Vec<u64> = (0..e as u64).map(|i| 0xA000_0000 + i * 8).collect();
    let dtab = dev_alloc(e * 8);
    h2d(dtab, as_bytes(&host_table));
    gpu.sync();
    // 1000 x (apply then resolve) on the queue with no host sync: each resolve
    // must observe the value applied just before it.
    let iters = 1000usize;
    let idx_all: Vec<i32> = (0..iters).map(|k| ((k * 37) % e) as i32).collect();
    let didx = dev_alloc(iters * 4);
    h2d(didx, as_bytes(&idx_all));
    let dout = dev_alloc(iters * 8);
    gpu.sync();
    let mut want = Vec::with_capacity(iters);
    for k in 0..iters {
        let mut idx = [idx_all[k]];
        let mut val = [0xB000_0000_0000u64 + (k as u64) * 0x1000];
        assert_eq!(raw_moe_table_apply(dtab as *mut u64, &idx, &val), 0);
        want.push(val[0]);
        host_table[idx[0] as usize] = val[0];
        // Clobber the host arrays: the apply must have copied them at submit.
        idx[0] = 0;
        val[0] = 0xDEAD;
        let _ = (idx, val);
        let rc = raw_moe_resolve_expert_ptrs(
            dtab as *const u64, unsafe { (didx as *const i32).add(k) }, 1, &[0],
            unsafe { (dout as *mut u64).add(k) }, 1, std::ptr::null_mut(),
        );
        assert_eq!(rc, 0);
    }
    gpu.sync();
    assert_eq!(u64s(&d2h(dout, iters * 8)), want, "resolve did not see the preceding apply");
    assert_eq!(u64s(&d2h(dtab, e * 8)), host_table, "table after 1000 applies");

    // One 512-entry apply (8 launches) with duplicate indices: last write wins.
    let mut rng = Rng::new(9);
    let idx: Vec<i32> = (0..512).map(|_| rng.below(e) as i32).collect();
    let val: Vec<u64> = (0..512).map(|k| 0xC000_0000_0000u64 + k as u64).collect();
    assert_eq!(raw_moe_table_apply(dtab as *mut u64, &idx, &val), 0);
    for (i, v) in idx.iter().zip(&val) {
        host_table[*i as usize] = *v;
    }
    gpu.sync();
    assert_eq!(u64s(&d2h(dtab, e * 8)), host_table, "512-entry apply (last write wins)");
    assert_eq!(raw_moe_table_apply(dtab as *mut u64, &[], &[]), 0, "n=0 no-op");
    for (p, b) in [(dtab, e * 8), (didx, iters * 4), (dout, iters * 8)] {
        raw_free_tracked(p, b);
    }
    eprintln!("GPU_RAN=table_apply_in_order");
}

#[laiath_test_macros::laiath_test(
    wl="ALL", suite="CI", tier="T2", status="active", needs_gpu="inference",
    model="model-agnostic", feature="dgpu-moe-3tier", exe="none", api="none",
    judgment="deterministic-assert",
)]
#[test]
fn event_wait_release_idempotent_zero() {
    let gpu = GpuDevice::init().expect("GPU init");
    let live0 = kernel_events_live();
    for _ in 0..3 {
        assert_eq!(raw_gpu_event_wait_release(0), 0, "ev 0 is a no-op");
    }
    assert_eq!(raw_gpu_event_wait_release(u64::MAX), -1, "unknown handle");
    let n = 8usize;
    let len = 64 * 1024;
    let src = dev_alloc(n * len);
    let mut recs = vec![0u8; n * len];
    Rng::new(3).fill(&mut recs);
    h2d(src, &recs);
    let src_tab = HostBuffer::new(n * 8).expect("malloc_host");
    let tab: Vec<u64> = (0..n).map(|e| src as u64 + (e * len) as u64).collect();
    host_slice(&src_tab).copy_from_slice(as_bytes(&tab));
    let planes = [GatherPlane { src_off: 0, len: len as u64, dst_off: 0 }];
    let dst = dev_alloc(n * len);
    gpu.sync();
    let ev = raw_moe_prefill_gather_soa(src_tab.as_ptr() as _, n, &planes, dst).unwrap();
    assert_ne!(ev, 0);
    assert_eq!(kernel_events_live(), live0 + 1);
    assert_eq!(raw_gpu_event_wait_release(ev), 0);
    assert_eq!(kernel_events_live(), live0);
    assert_eq!(raw_gpu_event_wait_release(ev), -1, "double release reports the stale handle");
    assert_eq!(raw_gpu_event_wait_release(0), 0);

    // 100 in flight, released in reverse order; handles unique.
    let evs: Vec<u64> = (0..100)
        .map(|_| raw_moe_prefill_gather_soa(src_tab.as_ptr() as _, n, &planes, dst).unwrap())
        .collect();
    let mut uniq = evs.clone();
    uniq.sort();
    uniq.dedup();
    assert_eq!(uniq.len(), 100, "duplicate event handles");
    assert_eq!(kernel_events_live(), live0 + 100);
    for &ev in evs.iter().rev() {
        assert_eq!(raw_gpu_event_wait_release(ev), 0);
    }
    assert_eq!(kernel_events_live(), live0);
    gpu.sync();
    assert!(d2h(dst, n * len) == recs, "gather result after 100 repeats");
    raw_free_tracked(src, n * len);
    raw_free_tracked(dst, n * len);
    eprintln!("GPU_RAN=event_wait_release_idempotent_zero");
}

#[laiath_test_macros::laiath_test(
    wl="ALL", suite="CI", tier="T2", status="active", needs_gpu="inference",
    model="model-agnostic", feature="dgpu-moe-3tier", exe="none", api="none",
    judgment="deterministic-assert",
)]
#[test]
fn resolve_capacity_guard() {
    let gpu = GpuDevice::init().expect("GPU init");
    let (n_layers, e) = (40usize, N_EXPERTS);
    let table: Vec<u64> = (0..(n_layers * e) as u64).map(|k| 0x4000_0000 + k * 0x1000).collect();
    let dtab = dev_alloc(n_layers * e * 8);
    h2d(dtab, as_bytes(&table));
    let hits = dev_alloc(n_layers * e * 4);
    h2d(hits, &vec![0u8; n_layers * e * 4]);
    let offs: Vec<u64> = (0..13u64).map(|p| p * 0x100).collect();
    let cap = 24usize; // grow-only buffer sized 13 * cap
    let guard_words = 256usize;
    let words = 13 * cap + guard_words;
    let dout = dev_alloc(words * 8);
    let n_max = 2 * cap;
    let topk: Vec<i32> = (0..n_max).map(|i| ((i * 7) % e) as i32).collect();
    let didx = dev_alloc(n_max * 4);
    h2d(didx, as_bytes(&topk));
    let guard = u64::from_le_bytes([SENTINEL; 8]);
    let reset = || {
        h2d(dout, &vec![SENTINEL; words * 8]);
        gpu.sync();
    };
    let (t, h, i, o) = (dtab as *const u64, hits as *mut u32, didx as *const i32, dout as *mut u64);

    // n_total > cap_total: rc != 0 and NOTHING written (not even inside the buffer).
    reset();
    for n_total in [cap + 1, 2 * cap] {
        assert_ne!(raw_moe_resolve_expert_ptrs(t, i, n_total, &offs, o, cap, h), 0, "n_total {n_total} > cap {cap}");
    }
    assert_ne!(raw_moe_resolve_layer_expert_ptrs(t, h, n_layers, e, 3, i, cap + 1, &offs, o, cap), 0);
    gpu.sync();
    assert!(u64s(&d2h(dout, words * 8)).iter().all(|&w| w == guard), "rejected resolve wrote out_ptrs");

    // Layer guard: layer_idx >= L rejected, no write; null table rejected.
    for bad in [n_layers, n_layers + 1, usize::MAX] {
        assert_eq!(raw_moe_resolve_layer_expert_ptrs(t, h, n_layers, e, bad, i, 8, &offs, o, cap), -1, "layer {bad}");
    }
    assert_eq!(raw_moe_resolve_layer_expert_ptrs(std::ptr::null(), h, n_layers, e, 0, i, 8, &offs, o, cap), -1);
    gpu.sync();
    assert!(u64s(&d2h(dout, words * 8)).iter().all(|&w| w == guard), "rejected layer resolve wrote out_ptrs");
    assert!(u32s(&d2h(hits, n_layers * e * 4)).iter().all(|&x| x == 0), "rejected resolve counted hits");

    // n_total == cap_total at the last layer: exact fill, guard words after 13*cap untouched.
    reset();
    let layer = n_layers - 1;
    assert_eq!(raw_moe_resolve_layer_expert_ptrs(t, h, n_layers, e, layer, i, cap, &offs, o, cap), 0);
    gpu.sync();
    let got = u64s(&d2h(dout, words * 8));
    for p in 0..13 {
        for k in 0..cap {
            let want = table[layer * e + topk[k] as usize] + offs[p];
            assert_eq!(got[p * cap + k], want, "plane {p} slot {k}");
        }
    }
    assert!(got[13 * cap..].iter().all(|&w| w == guard), "write past 13 * cap_total");
    let hv = u32s(&d2h(hits, n_layers * e * 4));
    let mut want_hits = vec![0u32; n_layers * e];
    for &x in &topk[..cap] {
        want_hits[layer * e + x as usize] += 1;
    }
    assert_eq!(hv, want_hits, "hits land in the layer's row only");
    for (p, b) in [(dtab, n_layers * e * 8), (hits, n_layers * e * 4), (dout, words * 8), (didx, n_max * 4)] {
        raw_free_tracked(p, b);
    }
    eprintln!("GPU_RAN=resolve_capacity_guard");
}

// ---------------------------------------------------------------------------
// 10-16 WP-K: table-mode SMOE substitution resolve (plan §2.3, wp/WP-K-design.md).

const SMOE_TOP_N: usize = 16;
const SLAB_LO: u64 = 0x1_0000_0000;
const HOST_BASE: u64 = 0x7F00_0000_0000;

/// Rank order of token row experts: logit descending (-0 == +0, NaN last), ties -> lower id.
fn smoe_rank_cmp(row: &[f32], x: usize, y: usize) -> Ordering {
    let (a, b) = (row[x], row[y]);
    let by_logit = match (a.is_nan(), b.is_nan()) {
        (true, true) => Ordering::Equal,
        (true, false) => Ordering::Greater,
        (false, true) => Ordering::Less,
        (false, false) => b.partial_cmp(&a).unwrap(),
    };
    by_logit.then(x.cmp(&y))
}

#[derive(Clone)]
struct SmoeCase {
    table: Vec<u64>,
    topk: Vec<i32>,
    logits: Vec<f32>,
    n_experts: usize,
    n_used: usize,
    /// Row stride of `logits` in floats; 0 = n_experts (the kernel's sentinel).
    stride: usize,
    lo: u64,
    hi: u64,
    alpha: f32,
}

struct SmoeOut {
    base: Vec<u64>,
    subbed: Vec<bool>,
    subs: u32,
    host_demand: u32,
    hits: Vec<u32>,
}

/// Host reference of the substitution rule, written as a plain sort + linear scan
/// (the kernel's successive-max scan with early exit must agree with it).
fn smoe_ref(c: &SmoeCase) -> SmoeOut {
    let (t_miss, t_sub) = smoe_alpha_thresholds(c.alpha);
    let in_vram = |v: u64| v != 0 && v >= c.lo && v < c.hi;
    let e_n = c.n_experts;
    let st = if c.stride > 0 { c.stride } else { e_n };
    let mut o = SmoeOut { base: vec![], subbed: vec![], subs: 0, host_demand: 0, hits: vec![0; c.table.len()] };
    for (i, &idx) in c.topk.iter().enumerate() {
        let b = if idx >= 0 { c.table[idx as usize] } else { 0 };
        let mut sub = None;
        if b != 0 && !in_vram(b) {
            o.host_demand += 1;
            let t = i / c.n_used;
            let row = &c.logits[t * st..t * st + e_n];
            let top = &c.topk[t * c.n_used..(t + 1) * c.n_used];
            let miss = idx as usize;
            if miss < e_n && row[miss].is_finite() {
                let mut cands: Vec<usize> = (0..e_n).filter(|&e| !top.contains(&(e as i32))).collect();
                cands.sort_by(|&x, &y| smoe_rank_cmp(row, x, y));
                cands.truncate(SMOE_TOP_N.saturating_sub(c.n_used));
                if let Some(&first) = cands.first() {
                    let s = row[first];
                    if s.is_finite() && s != 0.0 && (row[miss] - s).max(0.0) <= t_miss {
                        sub = cands
                            .iter()
                            .find(|&&e| row[e].is_finite() && (s - row[e]).max(0.0) <= t_sub && in_vram(c.table[e]))
                            .copied();
                    }
                }
            }
        }
        // Hit credit (plan 2.3a O2): the expert actually read (substituted-in, else requested).
        if b != 0 {
            o.hits[sub.unwrap_or(idx as usize)] += 1;
        }
        o.subs += sub.is_some() as u32;
        o.subbed.push(sub.is_some());
        o.base.push(sub.map_or(b, |e| c.table[e]));
    }
    o
}

fn plane_major(bases: &[u64], offs: &[u64]) -> Vec<u64> {
    offs.iter().flat_map(|&o| bases.iter().map(move |&b| if b == 0 { 0 } else { b + o })).collect()
}

/// Uploads one case, runs the smoe resolve once (hits + both counters), returns
/// (out_ptrs incl. 64 guard words, subs, host_demand, hits).
fn smoe_device(gpu: &GpuDevice, c: &SmoeCase, offs: &[u64]) -> (Vec<u64>, u32, u32, Vec<u32>) {
    let n_total = c.topk.len();
    let dtab = dev_alloc(c.table.len() * 8);
    h2d(dtab, as_bytes(&c.table));
    let didx = dev_alloc(n_total * 4);
    h2d(didx, as_bytes(&c.topk));
    let dlog = dev_alloc(c.logits.len() * 4);
    h2d(dlog, as_bytes(&c.logits));
    let words = offs.len() * n_total + 64;
    let dout = dev_alloc(words * 8);
    h2d(dout, &vec![SENTINEL; words * 8]);
    let dcnt = dev_alloc(8);
    h2d(dcnt, &[0u8; 8]);
    let dhits = dev_alloc(c.table.len() * 4);
    h2d(dhits, &vec![0u8; c.table.len() * 4]);
    gpu.sync();
    let smoe = SmoeSubst {
        router_logits: dlog as *const f32, n_experts: c.n_experts, n_used: c.n_used, logits_stride: c.stride,
        vram_lo: c.lo, vram_hi: c.hi, max_alpha: c.alpha,
        subs: dcnt as *mut u32, host_demand: (dcnt as *mut u32).wrapping_add(1),
    };
    let rc = raw_moe_resolve_expert_ptrs_smoe(
        dtab as *const u64, didx as *const i32, n_total, offs, dout as *mut u64, n_total, dhits as *mut u32, &smoe,
    );
    assert_eq!(rc, 0, "smoe resolve rejected a valid call");
    gpu.sync();
    let out = u64s(&d2h(dout, words * 8));
    let cnt = u32s(&d2h(dcnt, 8));
    let hits = u32s(&d2h(dhits, c.table.len() * 4));
    for (p, b) in [(dtab, c.table.len() * 8), (didx, n_total * 4), (dlog, c.logits.len() * 4), (dout, words * 8), (dcnt, 8), (dhits, c.table.len() * 4)] {
        raw_free_tracked(p, b);
    }
    (out, cnt[0], cnt[1], hits)
}

/// Device result == host reference (pointers, guard words, counters, hits); returns the reference.
fn check_smoe(gpu: &GpuDevice, c: &SmoeCase, offs: &[u64], what: &str) -> SmoeOut {
    let want = smoe_ref(c);
    let (out, subs, hd, hits) = smoe_device(gpu, c, offs);
    let wp = plane_major(&want.base, offs);
    if out[..wp.len()] != wp[..] {
        let k = out.iter().zip(&wp).position(|(a, b)| a != b).unwrap();
        let (p, i) = (k / c.topk.len(), k % c.topk.len());
        panic!("{what}: plane {p} entry {i}: got {:#x} want {:#x} (ref subbed={})", out[k], wp[k], want.subbed[i]);
    }
    let guard = u64::from_le_bytes([SENTINEL; 8]);
    assert!(out[wp.len()..].iter().all(|&w| w == guard), "{what}: write past n_planes * n_total");
    assert_eq!((subs, hd), (want.subs, want.host_demand), "{what}: (subs, host_demand)");
    assert_eq!(hits, want.hits, "{what}: hits (expert read)");
    want
}

fn next_logit(rng: &mut Rng, mode: usize) -> f32 {
    let u = (rng.next() >> 40) as f32 / (1u64 << 24) as f32; // [0, 1)
    match mode {
        0 => (u * 2.0 - 1.0) * 0.6,                       // dense: many alpha-qualified ranks
        1 => ((u * 16.0).floor() - 8.0) / 8.0,            // quantized: many exact ties
        2 => (u * 2.0 - 1.0) * 3.0,                       // spread: few qualify
        _ => match rng.below(24) {                        // specials sprinkled in
            0 => f32::NAN,
            1 => f32::INFINITY,
            2 => f32::NEG_INFINITY,
            3 => 0.0,
            4 => -0.0,
            _ => (u * 2.0 - 1.0) * 0.6,
        },
    }
}

/// Random table: ~p_vram/10 in the slab, a few unfilled (0), rest host; slab
/// boundary values (lo in, hi out, lo-1 out) planted on the last three experts.
fn smoe_table(rng: &mut Rng, n_experts: usize, p_vram: usize) -> (Vec<u64>, u64, u64) {
    let (lo, hi) = (SLAB_LO, SLAB_LO + (n_experts as u64) * 0x1000);
    let mut t: Vec<u64> = (0..n_experts)
        .map(|e| match rng.below(20) {
            0 => 0,
            r if r < 1 + 2 * p_vram => lo + (rng.below(n_experts) as u64) * 0x1000,
            _ => HOST_BASE + (e as u64) * 0x20_0000,
        })
        .collect();
    if n_experts >= 12 {
        t[n_experts - 1] = hi;
        t[n_experts - 2] = lo;
        t[n_experts - 3] = lo - 1;
    }
    (t, lo, hi)
}

/// Top-k per token: the true top-n_used by rank order (production), or a random distinct set.
fn smoe_topk(rng: &mut Rng, logits: &[f32], n_experts: usize, n_used: usize, n_tok: usize, random: bool) -> Vec<i32> {
    let mut v = Vec::new();
    for t in 0..n_tok {
        let row = &logits[t * n_experts..(t + 1) * n_experts];
        let mut ids: Vec<usize> = (0..n_experts).collect();
        if random {
            for k in (1..ids.len()).rev() {
                ids.swap(k, rng.below(k + 1));
            }
        } else {
            ids.sort_by(|&x, &y| smoe_rank_cmp(row, x, y));
        }
        v.extend(ids[..n_used].iter().map(|&e| e as i32));
    }
    v
}

#[laiath_test_macros::laiath_test(
    wl="ALL", suite="CI", tier="T2", status="active", needs_gpu="inference",
    model="model-agnostic", feature="dgpu-moe-3tier", exe="none", api="none",
    judgment="deterministic-assert",
)]
#[test]
fn resolve_smoe_matches_ref() {
    let gpu = GpuDevice::init().expect("GPU init");
    let gl = NB_GU * 144;
    let offs13 = plane_offs(gl, gl, NB_DOWN_K * 210, 14);
    let mut rng = Rng::new(0x5E0E);
    let (mut cases, mut subs, mut kept, mut host) = (0usize, 0u32, 0u32, 0u32);
    for n_experts in [256usize, 128, 40, 12] {
        for n_used in [1usize, 2, 4, 8, 10, 15, 16] {
            if n_used > n_experts {
                continue;
            }
            for (k, n_tok) in [1usize, 3, 4, 16].into_iter().enumerate() {
                for mode in 0..4 {
                    let alpha = [0.35f32, 0.35, 0.1, 0.0, 0.9][(cases + k) % 5];
                    let logits: Vec<f32> = (0..n_tok * n_experts).map(|_| next_logit(&mut rng, mode)).collect();
                    let (table, lo, hi) = smoe_table(&mut rng, n_experts, [6, 1, 9][(cases + mode) % 3]);
                    let topk = smoe_topk(&mut rng, &logits, n_experts, n_used, n_tok, (cases + mode) % 4 == 3);
                    let c = SmoeCase { table, topk, logits, n_experts, n_used, stride: 0, lo, hi, alpha };
                    let offs: &[u64] = if cases % 3 == 2 { &[0] } else { &offs13 };
                    let what = format!("E={n_experts} k={n_used} tok={n_tok} mode={mode} alpha={alpha}");
                    let r = check_smoe(&gpu, &c, offs, &what);
                    subs += r.subs;
                    host += r.host_demand;
                    kept += r.host_demand - r.subs;
                    cases += 1;
                }
            }
        }
    }
    eprintln!("[smoe_ref] cases={cases} host_demand={host} subs={subs} host_kept={kept}");
    assert!(subs >= 100 && kept >= 100, "random cases must exercise both outcomes (subs={subs}, kept={kept})");

    // Exact alpha edges (thresholds compared as logit differences, RT-09) and S == 0.
    // One token, E = 32, k = 8: expert 0 = the host-resident request, 1..7 resident top-k,
    // 8 = rank k+1 (S), 9 = rank k+2, the rest host-resident far below.
    let (tm, ts) = smoe_alpha_thresholds(0.35);
    let up = |x: f32| f32::from_bits(x.to_bits() + 1);
    let down = |x: f32| f32::from_bits(x.to_bits() - 1);
    let edge = |l_miss: f32, s: f32, l9: f32, vram8: bool| {
        let mut table: Vec<u64> = (0..32u64).map(|e| HOST_BASE + e * 0x20_0000).collect();
        for e in 1..8 {
            table[e] = SLAB_LO + e as u64 * 0x1000;
        }
        if vram8 {
            table[8] = SLAB_LO + 0x8000;
        }
        table[9] = SLAB_LO + 0x9000;
        let mut logits = vec![-100.0f32; 32];
        logits[0] = l_miss;
        for e in 1..8 {
            logits[e] = 10.0 + e as f32;
        }
        logits[8] = s;
        logits[9] = l9;
        SmoeCase {
            table, topk: (0..8).collect(), logits, n_experts: 32, n_used: 8, stride: 0,
            lo: SLAB_LO, hi: SLAB_LO + 0x10_0000, alpha: 0.35,
        }
    };
    assert!(up(2.0 * tm) - tm > tm && 2.0 * ts - down(ts) > ts, "edge construction");
    let expect = [
        ("miss at ln(1+a)", edge(2.0 * tm, tm, -50.0, true), Some(SLAB_LO + 0x8000)),
        ("miss above ln(1+a)", edge(up(2.0 * tm), tm, -50.0, true), None),
        ("sub at -ln(1-a)", edge(2.0 * ts, 2.0 * ts, ts, false), Some(SLAB_LO + 0x9000)),
        ("sub above -ln(1-a)", edge(2.0 * ts, 2.0 * ts, down(ts), false), None),
        ("S == +0", edge(0.0, 0.0, 0.0, true), None),
        ("S == -0", edge(0.0, -0.0, 0.0, true), None),
        ("miss below S", edge(-1.0, 0.5, 0.5, true), Some(SLAB_LO + 0x8000)),
    ];
    for (what, c, want) in expect {
        let r = check_smoe(&gpu, &c, &offs13, what);
        assert_eq!(r.subbed[0].then_some(r.base[0]), want, "{what}");
        assert!(!r.subbed[1..].iter().any(|&s| s), "{what}: resident entries never substitute");
    }
    // n_used = 16: no candidate ranks -> never substitutes.
    let mut c = edge(0.5, 0.5, 0.5, true);
    c.topk = (0..16).collect();
    c.n_used = 16;
    c.logits.iter_mut().for_each(|l| *l = 0.5);
    assert_eq!(check_smoe(&gpu, &c, &offs13, "n_used=16").subs, 0);
    eprintln!("GPU_RAN=resolve_smoe_matches_ref");
}

#[laiath_test_macros::laiath_test(
    wl="ALL", suite="CI", tier="T2", status="active", needs_gpu="inference",
    model="model-agnostic", feature="dgpu-moe-3tier", exe="none", api="none",
    judgment="deterministic-assert",
)]
#[test]
fn resolve_smoe_zero_subs_identity() {
    let gpu = GpuDevice::init().expect("GPU init");
    let gl = NB_GU * 144;
    let mut rng = Rng::new(0x1D);
    for dtype in [12u32, 13, 14, 8] {
        let dl = match dtype { 12 => NB_DOWN_K * 144, 13 => NB_DOWN_K * 176, 14 => NB_DOWN_K * 210, _ => NB_DOWN_Q8 * 34 };
        let offs = plane_offs(gl, gl, dl, dtype);
        for (n_used, n_tok) in [(8usize, 1usize), (8, 3), (8, 6), (4, 12)] {
            let n_total = n_used * n_tok;
            let logits: Vec<f32> = (0..n_tok * N_EXPERTS).map(|_| next_logit(&mut rng, 0)).collect();
            let topk = smoe_topk(&mut rng, &logits, N_EXPERTS, n_used, n_tok, false);
            // (a) every entry in the slab, (b) every entry host-resident (no VRAM candidate),
            // (c) mixed residency with alpha 0 and continuous logits (no exact ties -> no subs).
            let all_vram: Vec<u64> = (0..N_EXPERTS as u64).map(|e| SLAB_LO + e * 0x1000).collect();
            let all_host: Vec<u64> = (0..N_EXPERTS as u64).map(|e| HOST_BASE + e * 0x20_0000).collect();
            let mixed: Vec<u64> = (0..N_EXPERTS).map(|e| if e % 2 == 0 { all_vram[e] } else { all_host[e] }).collect();
            for (what, table, alpha) in [("all-vram", all_vram, 0.35f32), ("all-host", all_host, 0.35), ("mixed a=0", mixed, 0.0)] {
                let hi = SLAB_LO + N_EXPERTS as u64 * 0x1000;
                let c = SmoeCase { table: table.clone(), topk: topk.clone(), logits: logits.clone(), n_experts: N_EXPERTS, n_used, stride: 0, lo: SLAB_LO, hi, alpha };
                let tag = format!("{what} dtype {dtype} n_total {n_total}");
                let r = check_smoe(&gpu, &c, &offs, &tag);
                assert_eq!(r.subs, 0, "{tag}: expected no substitution");
                // Byte-identical to laiath_moe_resolve_expert_ptrs on the same inputs.
                let dtab = dev_alloc(N_EXPERTS * 8);
                h2d(dtab, as_bytes(&table));
                let didx = dev_alloc(n_total * 4);
                h2d(didx, as_bytes(&topk));
                let words = offs.len() * n_total + 64;
                let dout = dev_alloc(words * 8);
                h2d(dout, &vec![SENTINEL; words * 8]);
                let dhits = dev_alloc(N_EXPERTS * 4);
                h2d(dhits, &vec![0u8; N_EXPERTS * 4]);
                gpu.sync();
                assert_eq!(raw_moe_resolve_expert_ptrs(dtab as *const u64, didx as *const i32, n_total, &offs, dout as *mut u64, n_total, dhits as *mut u32), 0);
                gpu.sync();
                let base = u64s(&d2h(dout, words * 8));
                let base_hits = u32s(&d2h(dhits, N_EXPERTS * 4));
                let (smoe_out, _, _, smoe_hits) = smoe_device(&gpu, &c, &offs);
                assert_eq!(smoe_out, base, "{tag}: smoe resolve != base resolve (incl. guard words)");
                assert_eq!(smoe_hits, base_hits, "{tag}: smoe hits_layer != base resolve hits_layer");
                for (p, b) in [(dtab, N_EXPERTS * 8), (didx, n_total * 4), (dout, words * 8), (dhits, N_EXPERTS * 4)] {
                    raw_free_tracked(p, b);
                }
            }
        }
        eprintln!("[smoe_identity] dtype={dtype} planes={} ok", offs.len());
    }
    eprintln!("GPU_RAN=resolve_smoe_zero_subs_identity");
}

#[laiath_test_macros::laiath_test(
    wl="ALL", suite="CI", tier="T2", status="active", needs_gpu="inference",
    model="model-agnostic", feature="dgpu-moe-3tier", exe="none", api="none",
    judgment="deterministic-assert",
)]
#[test]
fn resolve_smoe_counts_read_hits() {
    let gpu = GpuDevice::init().expect("GPU init");
    let mut rng = Rng::new(0xC0C0);
    let (n_used, iters) = (8usize, 200usize);
    let (table, lo, hi) = smoe_table(&mut rng, N_EXPERTS, 6);
    let dtab = dev_alloc(N_EXPERTS * 8);
    h2d(dtab, as_bytes(&table));
    let hits = dev_alloc(N_EXPERTS * 4);
    h2d(hits, &vec![0u8; N_EXPERTS * 4]);
    let cnt = dev_alloc(8);
    h2d(cnt, &[0u8; 8]);
    let offs = [0u64, 0x100, 0x2000];
    // Per-iteration inputs in distinct buffers; no host sync inside the loop (MTP verify = 3 tokens).
    let toks: Vec<usize> = (0..iters).map(|it| [1, 3][it % 2]).collect();
    let (mut all_idx, mut all_log, mut idx_at, mut log_at) = (vec![], vec![], vec![], vec![]);
    for &n_tok in &toks {
        let logits: Vec<f32> = (0..n_tok * N_EXPERTS).map(|_| next_logit(&mut rng, 0)).collect();
        idx_at.push(all_idx.len());
        log_at.push(all_log.len());
        all_idx.extend(smoe_topk(&mut rng, &logits, N_EXPERTS, n_used, n_tok, false));
        all_log.extend(logits);
    }
    let didx = dev_alloc(all_idx.len() * 4);
    h2d(didx, as_bytes(&all_idx));
    let dlog = dev_alloc(all_log.len() * 4);
    h2d(dlog, as_bytes(&all_log));
    let out_words: usize = toks.iter().map(|t| t * n_used * offs.len()).sum();
    let dout = dev_alloc(out_words * 8);
    gpu.sync();
    let (mut want_hits, mut want_ptrs, mut want_subs, mut want_hd, mut fired) = (vec![0u32; N_EXPERTS], vec![], 0u32, 0u32, 0u32);
    let mut out_at = 0usize;
    for (it, &n_tok) in toks.iter().enumerate() {
        let n_total = n_tok * n_used;
        let c = SmoeCase {
            table: table.clone(), topk: all_idx[idx_at[it]..idx_at[it] + n_total].to_vec(),
            logits: all_log[log_at[it]..log_at[it] + n_tok * N_EXPERTS].to_vec(),
            n_experts: N_EXPERTS, n_used, stride: 0, lo, hi, alpha: 0.35,
        };
        let r = smoe_ref(&c);
        let count_hits = it % 5 != 4;
        let count_subs = it % 7 != 6;
        let smoe = SmoeSubst {
            router_logits: unsafe { (dlog as *const f32).add(log_at[it]) }, n_experts: N_EXPERTS, n_used, logits_stride: 0,
            vram_lo: lo, vram_hi: hi, max_alpha: 0.35,
            subs: if count_subs { cnt as *mut u32 } else { std::ptr::null_mut() },
            host_demand: if count_subs { (cnt as *mut u32).wrapping_add(1) } else { std::ptr::null_mut() },
        };
        let rc = raw_moe_resolve_expert_ptrs_smoe(
            dtab as *const u64, unsafe { (didx as *const i32).add(idx_at[it]) }, n_total, &offs,
            unsafe { (dout as *mut u64).add(out_at) }, n_total,
            if count_hits { hits as *mut u32 } else { std::ptr::null_mut() }, &smoe,
        );
        assert_eq!(rc, 0);
        out_at += n_total * offs.len();
        want_ptrs.extend(plane_major(&r.base, &offs));
        if count_hits {
            want_hits.iter_mut().zip(&r.hits).for_each(|(w, h)| *w += h);
        }
        if count_subs {
            want_subs += r.subs;
            want_hd += r.host_demand;
        }
        fired += r.subs;
    }
    gpu.sync();
    assert!(want_subs > 20, "substitutions must fire (got {want_subs})");
    assert_eq!(u64s(&d2h(dout, out_words * 8)), want_ptrs, "resolved pointers");
    let got_hits = u32s(&d2h(hits, N_EXPERTS * 4));
    assert_eq!(got_hits, want_hits, "hits count the expert read (substituted-in, else requested)");
    let got_cnt = u32s(&d2h(cnt, 8));
    assert_eq!((got_cnt[0], got_cnt[1]), (want_subs, want_hd), "(subs, host_demand)");
    assert!(got_cnt[0] <= got_cnt[1], "subs <= host_demand");
    eprintln!("[smoe_hits] iters={iters} subs={want_subs} host_demand={want_hd} fired_total={fired} hits_total={}", got_hits.iter().sum::<u32>());
    for (p, b) in [(dtab, N_EXPERTS * 8), (hits, N_EXPERTS * 4), (cnt, 8), (didx, all_idx.len() * 4), (dlog, all_log.len() * 4), (dout, out_words * 8)] {
        raw_free_tracked(p, b);
    }
    eprintln!("GPU_RAN=resolve_smoe_counts_read_hits");
}

#[laiath_test_macros::laiath_test(
    wl="ALL", suite="CI", tier="T2", status="active", needs_gpu="inference",
    model="model-agnostic", feature="dgpu-moe-3tier", exe="none", api="none",
    judgment="deterministic-assert",
)]
#[test]
fn resolve_smoe_vram_range() {
    let gpu = GpuDevice::init().expect("GPU init");
    // Real allocations: a device-only slab for experts 0..64 and pinned host memory for 64..256.
    let stride = 4096usize;
    let n_slab = 64usize;
    let slab = dev_alloc(n_slab * stride);
    let host = HostBuffer::new((N_EXPERTS - n_slab) * stride).expect("malloc_host");
    let (lo, hi) = (slab as u64, slab as u64 + (n_slab * stride) as u64);
    let mut table: Vec<u64> = (0..N_EXPERTS)
        .map(|e| if e < n_slab { lo + (e * stride) as u64 } else { host.as_ptr() as u64 + ((e - n_slab) * stride) as u64 })
        .collect();
    table[N_EXPERTS - 1] = hi; // one past the slab: outside
    table[N_EXPERTS - 2] = lo; // first slab byte: inside
    let n_used = 8usize;
    let n_tok = 6usize;
    // Flat logits: every alpha is 0, so every host-resident request has a qualifying candidate.
    let logits = vec![1.0f32; n_tok * N_EXPERTS];
    let mut rng = Rng::new(0xAB);
    let mut topk = smoe_topk(&mut rng, &logits, N_EXPERTS, n_used, n_tok, true);
    topk[0] = (N_EXPERTS - 1) as i32;
    topk[1] = (N_EXPERTS - 2) as i32;
    topk[2] = 3;
    let offs = [0u64, 0x40];
    let c = SmoeCase { table: table.clone(), topk: topk.clone(), logits, n_experts: N_EXPERTS, n_used, stride: 0, lo, hi, alpha: 0.35 };
    let r = check_smoe(&gpu, &c, &offs, "real slab");
    let in_slab = |v: u64| v >= lo && v < hi;
    for (i, &idx) in topk.iter().enumerate() {
        let req = table[idx as usize];
        assert_eq!(r.subbed[i], !in_slab(req), "entry {i} expert {idx}: substitutes iff outside the slab");
        assert!(in_slab(r.base[i]), "entry {i}: resolved base must be in the slab");
        if !r.subbed[i] {
            assert_eq!(r.base[i], req, "entry {i}: slab request kept");
        }
    }
    assert!(r.subbed[0] && !r.subbed[1], "hi is outside, lo is inside");
    assert_eq!(r.subs, r.host_demand, "flat logits: every host request substitutes");
    // Empty slab range: nothing is VRAM -> no substitution, every request is host demand.
    let empty = SmoeCase { lo, hi: lo, ..c };
    let r = check_smoe(&gpu, &empty, &offs, "empty slab");
    assert_eq!((r.subs, r.host_demand as usize), (0, topk.len()));
    raw_free_tracked(slab, n_slab * stride);
    eprintln!("GPU_RAN=resolve_smoe_vram_range");
}

#[laiath_test_macros::laiath_test(
    wl="ALL", suite="CI", tier="T2", status="active", needs_gpu="inference",
    model="model-agnostic", feature="dgpu-moe-3tier", exe="none", api="none",
    judgment="deterministic-assert",
)]
#[test]
fn resolve_smoe_guards() {
    let gpu = GpuDevice::init().expect("GPU init");
    let (n_layers, e, n_used) = (40usize, N_EXPERTS, 8usize);
    // Every third expert in the slab, the rest host-resident.
    let table: Vec<u64> = (0..(n_layers * e) as u64)
        .map(|k| if k % 3 == 0 { SLAB_LO + (k % e as u64) * 0x1000 } else { HOST_BASE + k * 0x1000 })
        .collect();
    let dtab = dev_alloc(n_layers * e * 8);
    h2d(dtab, as_bytes(&table));
    let hits = dev_alloc(n_layers * e * 4);
    let cnt = dev_alloc(2 * n_layers * 4);
    let offs: Vec<u64> = (0..13u64).map(|p| p * 0x100).collect();
    let cap = 24usize;
    let words = 13 * cap + 256;
    let dout = dev_alloc(words * 8);
    let n_max = 2 * cap;
    let topk: Vec<i32> = (0..n_max).map(|i| ((i * 7) % e) as i32).collect();
    let didx = dev_alloc(n_max * 4);
    h2d(didx, as_bytes(&topk));
    let logits = vec![0.5f32; (n_max / n_used) * e];
    let dlog = dev_alloc(logits.len() * 4);
    h2d(dlog, as_bytes(&logits));
    let guard = u64::from_le_bytes([SENTINEL; 8]);
    let reset = || {
        h2d(dout, &vec![SENTINEL; words * 8]);
        h2d(hits, &vec![0u8; n_layers * e * 4]);
        h2d(cnt, &vec![0u8; 2 * n_layers * 4]);
        gpu.sync();
    };
    let (t, h, i, o) = (dtab as *const u64, hits as *mut u32, didx as *const i32, dout as *mut u64);
    let ok = SmoeSubst {
        router_logits: dlog as *const f32, n_experts: e, n_used, logits_stride: 0, vram_lo: SLAB_LO, vram_hi: SLAB_LO + 0x10_0000,
        max_alpha: 0.35, subs: cnt as *mut u32, host_demand: (cnt as *mut u32).wrapping_add(n_layers),
    };
    let untouched = |what: &str| {
        gpu.sync();
        assert!(u64s(&d2h(dout, words * 8)).iter().all(|&w| w == guard), "{what}: rejected call wrote out_ptrs");
        assert!(u32s(&d2h(hits, n_layers * e * 4)).iter().all(|&x| x == 0), "{what}: rejected call counted hits");
        assert!(u32s(&d2h(cnt, 2 * n_layers * 4)).iter().all(|&x| x == 0), "{what}: rejected call counted");
    };

    reset();
    let bad: Vec<(&str, SmoeSubst)> = vec![
        ("null logits", SmoeSubst { router_logits: std::ptr::null(), ..ok }),
        ("n_experts=0", SmoeSubst { n_experts: 0, ..ok }),
        ("n_used=0", SmoeSubst { n_used: 0, ..ok }),
        ("n_used>n_experts", SmoeSubst { n_experts: 4, n_used: 8, ..ok }),
        ("n_total%n_used", SmoeSubst { n_used: 5, ..ok }),
        ("lo>hi", SmoeSubst { vram_lo: 2, vram_hi: 1, ..ok }),
        ("alpha NaN", SmoeSubst { max_alpha: f32::NAN, ..ok }),
        ("alpha inf", SmoeSubst { max_alpha: f32::INFINITY, ..ok }),
        ("alpha 1", SmoeSubst { max_alpha: 1.0, ..ok }),
        ("alpha <0", SmoeSubst { max_alpha: -0.01, ..ok }),
        ("logits_stride=n_experts-1", SmoeSubst { logits_stride: e - 1, ..ok }),
        ("logits_stride=1", SmoeSubst { logits_stride: 1, ..ok }),
    ];
    for (what, s) in &bad {
        assert_eq!(raw_moe_resolve_expert_ptrs_smoe(t, i, 16, &offs, o, cap, h, s), -1, "{what}");
    }
    // Capacity guard (RT-14 class): n_total > cap_total -> -1, nothing written.
    for n_total in [cap + 8, 2 * cap] {
        assert_eq!(raw_moe_resolve_expert_ptrs_smoe(t, i, n_total, &offs, o, cap, h, &ok), -1, "n_total {n_total} > cap");
    }
    assert_eq!(raw_moe_resolve_expert_ptrs_smoe(t, i, 16, &[], o, cap, h, &ok), -1, "n_planes=0");
    assert_eq!(raw_moe_resolve_expert_ptrs_smoe(t, i, 16, &[0; 14], o, cap, h, &ok), -1, "n_planes=14");
    assert_eq!(raw_moe_resolve_expert_ptrs_smoe(std::ptr::null(), i, 16, &offs, o, cap, h, &ok), -1, "null table");
    assert_eq!(raw_moe_resolve_expert_ptrs_smoe(t, i, 16, &offs, std::ptr::null_mut(), cap, h, &ok), -1, "null out");
    // Layer guard (RT-28 class).
    for bad in [n_layers, n_layers + 1, usize::MAX] {
        assert_eq!(raw_moe_resolve_layer_expert_ptrs_smoe(t, h, n_layers, bad, i, 16, &offs, o, cap, &ok), -1, "layer {bad}");
    }
    assert_eq!(raw_moe_resolve_layer_expert_ptrs_smoe(std::ptr::null(), h, n_layers, 0, i, 16, &offs, o, cap, &ok), -1);
    assert_eq!(raw_moe_resolve_layer_expert_ptrs_smoe(t, h, n_layers, 2, i, cap + 8, &offs, o, cap, &ok), -1);
    untouched("guards");

    // n_total == cap_total at the last layer: exact fill, counters land in the layer's slot only.
    reset();
    let layer = n_layers - 1;
    let row: Vec<u64> = table[layer * e..(layer + 1) * e].to_vec();
    assert_eq!(raw_moe_resolve_layer_expert_ptrs_smoe(t, h, n_layers, layer, i, cap, &offs, o, cap, &ok), 0);
    gpu.sync();
    let c = SmoeCase {
        table: row, topk: topk[..cap].to_vec(), logits: logits[..(cap / n_used) * e].to_vec(),
        n_experts: e, n_used, stride: 0, lo: ok.vram_lo, hi: ok.vram_hi, alpha: 0.35,
    };
    let want = smoe_ref(&c);
    let got = u64s(&d2h(dout, words * 8));
    assert_eq!(&got[..13 * cap], &plane_major(&want.base, &offs)[..], "layer {layer} pointers");
    assert!(got[13 * cap..].iter().all(|&w| w == guard), "write past 13 * cap_total");
    let mut want_hits = vec![0u32; n_layers * e];
    want_hits[layer * e..].copy_from_slice(&want.hits);
    assert_eq!(u32s(&d2h(hits, n_layers * e * 4)), want_hits, "hits land in the layer's row only");
    let mut want_cnt = vec![0u32; 2 * n_layers];
    want_cnt[layer] = want.subs;
    want_cnt[n_layers + layer] = want.host_demand;
    assert_eq!(u32s(&d2h(cnt, 2 * n_layers * 4)), want_cnt, "per-layer (subs, host_demand) slots");
    assert!(want.subs > 0 && want.host_demand >= want.subs, "layer case exercises the per-layer subs slot");
    for (p, b) in [(dtab, n_layers * e * 8), (hits, n_layers * e * 4), (cnt, 2 * n_layers * 4), (dout, words * 8), (didx, n_max * 4), (dlog, logits.len() * 4)] {
        raw_free_tracked(p, b);
    }
    eprintln!("GPU_RAN=resolve_smoe_guards");
}

/// KS35a UK1 (DA-108): `logits_stride` > 0 reads token t's router logits at `t * stride`.
/// q4e verify rows carry the shared-gate row, so their logits stride is n_experts + 1.
#[laiath_test_macros::laiath_test(
    wl="ALL", suite="CI", tier="T2", status="active", needs_gpu="inference",
    model="model-agnostic", feature="dgpu-moe-3tier", exe="none", api="none",
    judgment="deterministic-assert",
)]
#[test]
fn resolve_smoe_strided() {
    let gpu = GpuDevice::init().expect("GPU init");
    let (n_tok, n_used, e_n) = (3usize, 10usize, 512usize);
    let stride = e_n + 1;
    let mut rng = Rng::new(0x5713);
    // Real rows: dense logits in [-0.6, 0.6). Experts 0 (token 1) and 1 (token 2) sit far below,
    // so they are never in those tokens' top-k and never a real candidate.
    let mut rows: Vec<f32> = (0..n_tok * e_n).map(|_| next_logit(&mut rng, 0)).collect();
    rows[e_n] = -1.0;
    rows[2 * e_n + 1] = -1.0;
    let topk = smoe_topk(&mut rng, &rows, e_n, n_used, n_tok, false);
    // Strided buffer: row t at t * 513; slot 512 of each row = 5.0. Read at stride 512, that
    // slot lands at expert 0 of token 1 and expert 1 of token 2 and wins as rank n_used+1
    // (S = 5.0, the only candidate within alpha); experts 0 and 1 are VRAM-resident, so the
    // misread substitutes them.
    let mut logits = vec![0.0f32; n_tok * stride];
    for t in 0..n_tok {
        logits[t * stride..t * stride + e_n].copy_from_slice(&rows[t * e_n..(t + 1) * e_n]);
        logits[t * stride + e_n] = 5.0;
    }
    let (mut table, lo, hi) = smoe_table(&mut rng, e_n, 6);
    table[0] = lo + 0x1000;
    table[1] = lo + 0x2000;
    let offs = [0u64, 0x40, 0x2000];
    let c513 = SmoeCase { table, topk, logits, n_experts: e_n, n_used, stride, lo, hi, alpha: 0.35 };
    // Device at stride 513 == host reference at stride 513 == reference on the compact rows.
    let r513 = check_smoe(&gpu, &c513, &offs, "stride 513");
    let compact = smoe_ref(&SmoeCase { logits: rows, stride: 0, ..c513.clone() });
    assert_eq!((&r513.base, r513.subs, r513.host_demand), (&compact.base, compact.subs, compact.host_demand), "strided ref != compact-row ref");
    assert_eq!(r513.hits, compact.hits, "strided ref hits != compact-row ref hits");
    assert!(r513.subs > 0, "stride 513 must substitute (subs={}, host_demand={})", r513.subs, r513.host_demand);
    // Non-vacuous: the same buffer read at stride 512 resolves differently.
    let c512 = SmoeCase { stride: e_n, ..c513.clone() };
    let r512 = check_smoe(&gpu, &c512, &offs, "stride 512");
    assert_ne!((&r513.base, &r513.hits), (&r512.base, &r512.hits), "stride 512 read must differ from stride 513");
    // RT-q38-11: stride 0 (sentinel) on the same buffer == stride 512, bit for bit (pointers incl.
    // guard words, counters, hits).
    let c0 = SmoeCase { stride: 0, ..c513.clone() };
    let d0 = smoe_device(&gpu, &c0, &offs);
    let d512 = smoe_device(&gpu, &c512, &offs);
    assert_eq!(d0, d512, "stride 0 must equal stride n_experts");
    eprintln!(
        "[smoe_strided] subs513={} hd513={} subs512={} subs0={} n_total={}",
        r513.subs, r513.host_demand, r512.subs, d0.1, c513.topk.len()
    );
    eprintln!("GPU_RAN=resolve_smoe_strided");
}

#[cfg(test)]
mod __laiath_dump {
    laiath_test_meta::dump_meta_test!();
}
