// Copyright (C) 2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0

// KD3 (multi-card TP2 / EP) kernel proofs of the laiath-multicard-kernels forks, for pytorch_reference_test.rs
// (included there in `mod kd3_tp2`). Copied from laiath-kernels/tests/support/kd3_tp2_shapes.rs at c909df022 (shared
// helpers :16-122 verbatim; the per-family proofs retargeted at the `laiath_mc_qwen4moe_*` forks, KDLL-2a..2d).
//
// No reference tensors exist for the per-card shapes, so every proof is the brief's fallback: the per-card call of the
// fork (laiath_mc_kernels image) against the single-card base entry of laiath-kernels at its full shape (laiath_kernels
// image) on identical (synthetic, seeded) inputs. The base entries are called at full shapes only (no `*_TP2` const,
// `_ep` wrapper or `MoeEp` of laiath-kernels), so these proofs survive the single-card revert (plan 18.12 D-a).
//  - Row / head splits whose per-output arithmetic is unchanged (GDN in-proj rows, GDN core per-head state and conv
//    tail) are compared bit for bit.
//  - Splits that turn one sum into a sum of per-card partials (GDN ssm_out over v heads) compare rank0 + rank1 with
//    the single-card output by cosine and max relative error.
// Every test also repeats one per-card call and requires the same bits (in-process run-to-run).

use laiath_kernels::gpu::{DeviceBuffer, GpuDevice};
use laiath_kernels::qwen4moe as q4m;
use laiath_multicard_kernels::qwen4moe_mc as mc;

pub struct Rng(u64);

impl Rng {
    pub fn new(seed: u64) -> Self {
        Rng(seed.wrapping_mul(0x9E37_79B9_7F4A_7C15) | 1)
    }
    pub fn next(&mut self) -> u64 {
        self.0 ^= self.0 >> 12;
        self.0 ^= self.0 << 25;
        self.0 ^= self.0 >> 27;
        self.0.wrapping_mul(0x2545_F491_4F6C_DD1D)
    }
    pub fn normal(&mut self) -> f32 {
        let u1 = (self.next() >> 11) as f64 / (1u64 << 53) as f64;
        let u2 = (self.next() >> 11) as f64 / (1u64 << 53) as f64;
        ((-2.0 * (1.0 - u1).ln()).sqrt() * (2.0 * std::f64::consts::PI * u2).cos()) as f32
    }
    pub fn normals(&mut self, n: usize, s: f32) -> Vec<f32> {
        (0..n).map(|_| self.normal() * s).collect()
    }
    pub fn bytes(&mut self, n: usize) -> Vec<u8> {
        let mut v = Vec::with_capacity(n + 8);
        while v.len() < n {
            v.extend_from_slice(&self.next().to_le_bytes());
        }
        v.truncate(n);
        v
    }
    /// A positive fp16 in [2^(e-15), 2^(e-14)) where `base` = e << 10.
    pub fn small_f16(&mut self, base: u16) -> u16 {
        base + (self.next() % 0x400) as u16
    }
}

/// `n` bytes tiled from `pool` with a rotating start (large weight planes without per-byte host RNG cost).
pub fn tiled(pool: &[u8], n: usize, salt: usize) -> Vec<u8> {
    let mut v = Vec::with_capacity(n);
    let mut off = (salt * 7919) % pool.len();
    while v.len() < n {
        let take = (pool.len() - off).min(n - v.len());
        v.extend_from_slice(&pool[off..off + take]);
        off = (off + take + 4099) % pool.len();
    }
    v
}

pub fn up<T: Copy>(gpu: &GpuDevice, v: &[T]) -> DeviceBuffer<T> {
    let d = gpu.alloc::<T>(v.len().max(1)).expect("alloc");
    if !v.is_empty() {
        d.copy_from_host(v).expect("h2d");
    }
    d
}

pub fn d2h<T: Copy + Default>(b: &DeviceBuffer<T>, n: usize) -> Vec<T> {
    let mut h = vec![T::default(); n];
    b.copy_to_host(&mut h).expect("d2h");
    h
}

pub fn bf16(v: f32) -> u16 {
    let b = v.to_bits();
    ((b + 0x7FFF + ((b >> 16) & 1)) >> 16) as u16
}

pub fn f16_to_f32(h: u16) -> f32 {
    let s = ((h >> 15) as u32) << 31;
    let e = ((h >> 10) & 0x1F) as i32;
    let m = (h & 0x3FF) as u32;
    if e == 0 {
        let v = m as f32 * (1.0 / 16_777_216.0);
        return if s != 0 { -v } else { v };
    }
    if e == 31 {
        return f32::from_bits(s | 0x7F80_0000 | (m << 13));
    }
    f32::from_bits(s | (((e - 15 + 127) as u32) << 23) | (m << 13))
}

pub fn assert_bits(tag: &str, got: &[f32], want: &[f32]) {
    assert_eq!(got.len(), want.len(), "{tag}: length");
    let bad: Vec<usize> = (0..got.len()).filter(|&i| got[i].to_bits() != want[i].to_bits()).collect();
    if let Some(&i) = bad.first() {
        panic!("{tag}: {} of {} elements differ; first at {i}: got {} want {}", bad.len(), got.len(), got[i], want[i]);
    }
}

/// rank-sum vs single-card: every element finite, cosine >= cos_min, max |d| / max |want| <= rel_max.
pub fn assert_close(tag: &str, got: &[f32], want: &[f32], cos_min: f64, rel_max: f64) {
    assert_eq!(got.len(), want.len(), "{tag}: length");
    let nf = got.iter().chain(want).filter(|v| !v.is_finite()).count();
    assert_eq!(nf, 0, "{tag}: {nf} non-finite values");
    let (mut dot, mut ng, mut nw, mut md, mut mw) = (0f64, 0f64, 0f64, 0f64, 0f64);
    for (&g, &w) in got.iter().zip(want) {
        let (g, w) = (g as f64, w as f64);
        dot += g * w;
        ng += g * g;
        nw += w * w;
        md = md.max((g - w).abs());
        mw = mw.max(w.abs());
    }
    let cos = dot / (ng.sqrt() * nw.sqrt());
    let rel = md / mw;
    println!("{tag}: cos {cos:.9} max|d| {md:.3e} max|want| {mw:.3e} rel {rel:.3e}");
    assert!(cos >= cos_min, "{tag}: cos {cos} < {cos_min}");
    assert!(rel <= rel_max, "{tag}: rel {rel} > {rel_max}");
}

// ------------------------------------------------------------------------------------------------------------------
// GDN fused in-proj: TP2 fork (4096, 16, 2048, 2048) vs single-card base entry (8192, 32, 4096, 2048).
// ------------------------------------------------------------------------------------------------------------------

pub fn gdn_inproj_4096_16() {
    const K: usize = 2048;
    const KB: usize = K / 32;
    let rows = [8192usize, 32, 32, 4096];
    let gpu = GpuDevice::init().expect("GPU init");
    let mut rng = Rng::new(0x4D31);
    let pool = rng.bytes(1 << 22);
    let w: Vec<(Vec<u16>, Vec<u8>)> = rows
        .iter()
        .enumerate()
        .map(|(i, &r)| ((0..r * KB).map(|_| rng.small_f16(0x1000)).collect(), tiled(&pool, r * K, i + 1)))
        .collect();
    let dw: Vec<(DeviceBuffer<u16>, DeviceBuffer<u8>)> = w.iter().map(|(s, v)| (up(&gpu, s), up(&gpu, v))).collect();
    let xh = rng.normals(K, 1.0);
    let x = up(&gpu, &xh);
    // n: row counts of the call; half h: rows [h n, (h + 1) n) of every projection (the shard slice); fork: the
    // laiath_mc TP2 fork (m = 1), else the single-card base entry.
    let call = |half: usize, n: [usize; 4], fork: bool| -> (i32, Vec<Vec<f32>>) {
        let outs: Vec<DeviceBuffer<f32>> = n.iter().map(|&r| up(&gpu, &vec![f32::NAN; r])).collect();
        let p = |i: usize| unsafe {
            let o = half * n[i];
            (dw[i].0.as_ptr().add(o * KB), dw[i].1.as_ptr().add(o * K) as *const i8)
        };
        let (p0, p1, p2, p3) = (p(0), p(1), p(2), p(3));
        let (o0, o1, o2, o3) = (outs[0].as_mut_ptr(), outs[1].as_mut_ptr(), outs[2].as_mut_ptr(), outs[3].as_mut_ptr());
        let rc = unsafe {
            if fork {
                mc::laiath_mc_qwen4moe_gdn_inproj_tp2(
                    x.as_ptr(), p0.0, p0.1, p1.0, p1.1, p2.0, p2.1, p3.0, p3.1, o0, o1, o2, o3,
                    n[0] as i32, n[1] as i32, n[3] as i32, K as i32, 1)
            } else {
                q4m::laiath_qwen4moe_gdn_inproj_decode(
                    x.as_ptr(), p0.0, p0.1, p1.0, p1.1, p2.0, p2.1, p3.0, p3.1, o0, o1, o2, o3,
                    n[0] as i32, n[1] as i32, n[3] as i32, K as i32)
            }
        };
        (rc, outs.iter().zip(n).map(|(b, r)| d2h(b, r)).collect())
    };
    let tp = [rows[0] / 2, rows[1] / 2, rows[2] / 2, rows[3] / 2];
    assert_eq!(mc::GDN_INPROJ_DECODE_SHAPE_TP2, (tp[0], tp[1], tp[3], K));
    assert_eq!(q4m::GDN_INPROJ_DECODE_SHAPE, (rows[0], rows[1], rows[3], K));
    let (rc, full) = call(0, rows, false);
    assert_eq!(rc, 0, "single-card in-proj rc");
    // CPU oracle on a few rows (also pins the SOA row-major layout the half slices rely on).
    for &(i, r) in &[(0usize, 0usize), (0, 8191), (1, 31), (2, 5), (3, 2055)] {
        let (s, v) = &w[i];
        let (mut acc, mut mag) = (0f64, 0f64);
        for b in 0..KB {
            let d = f16_to_f32(s[r * KB + b]) as f64;
            for e in 0..32 {
                let t = d * (v[r * K + b * 32 + e] as i8) as f64 * xh[b * 32 + e] as f64;
                acc += t;
                mag += t.abs();
            }
        }
        let g = full[i][r] as f64;
        assert!((g - acc).abs() <= 1e-4 * mag + 1e-6, "proj {i} row {r}: gpu {g} cpu {acc} (mag {mag})");
    }
    for half in 0..2 {
        let (rc, t) = call(half, tp, true);
        assert_eq!(rc, 0, "TP2 fork in-proj rc (half {half})");
        for i in 0..4 {
            assert_bits(&format!("in-proj proj {i} half {half}"), &t[i], &full[i][half * tp[i]..(half + 1) * tp[i]]);
        }
    }
    let (_, a) = call(1, tp, true);
    let (_, b) = call(1, tp, true);
    for i in 0..4 {
        assert_bits(&format!("in-proj r2r proj {i}"), &b[i], &a[i]);
    }
    // Negative controls: the fork takes the TP2 instance only. A mixed shape (TP2 qkv / gate, single-card n_ab) and
    // the single-card shape (the base entry's) are refused with -4, no launch.
    let (rc, _) = call(0, [tp[0], rows[1], rows[2], tp[3]], true);
    assert_eq!(rc, -4, "mixed in-proj shape must be refused by the fork");
    let (rc, _) = call(0, rows, true);
    assert_eq!(rc, -4, "single-card in-proj shape must be refused by the fork");
    println!("*** PASS *** gdn in-proj TP2 fork (4096, 16, 2048) == single-card rows, both halves, bit-exact; r2r equal");
}

// ------------------------------------------------------------------------------------------------------------------
// GDN core: TP2 fork (8, 16, 128, 2048) per rank vs single-card base entry (16, 32, 128, 2048).
// ------------------------------------------------------------------------------------------------------------------

struct GdnIn {
    qkv: Vec<f32>,
    alpha: Vec<f32>,
    beta: Vec<f32>,
    gate: Vec<f32>,
    cs: Vec<f32>,
    st: Vec<f32>,
    cw: Vec<f32>,
    a: Vec<f32>,
    dt: Vec<f32>,
    osc: Vec<u16>,
    ova: Vec<u8>,
}

/// (rc, out [2048], state after, conv_state_new). nqk 16: the single-card base entry; nqk 8: the TP2 fork (m = 1).
fn gdn_core_run(gpu: &GpuDevice, i: &GdnIn, nrm: &DeviceBuffer<f32>, nqk: usize) -> (i32, Vec<f32>, Vec<f32>, Vec<f32>) {
    let nv = 2 * nqk;
    let fork = nqk == 8;
    let (on, pn) = if fork { mc::gdn_core_decode_scratch(nv) } else { q4m::GDN_CORE_DECODE_SCRATCH };
    let (qkv, al, be, ga) = (up(gpu, &i.qkv), up(gpu, &i.alpha), up(gpu, &i.beta), up(gpu, &i.gate));
    let (cs, st, cw, a, dt) = (up(gpu, &i.cs), up(gpu, &i.st), up(gpu, &i.cw), up(gpu, &i.a), up(gpu, &i.dt));
    let (osc, ova) = (up(gpu, &i.osc), up(gpu, &i.ova));
    let out = up(gpu, &vec![f32::NAN; 2048]);
    let csn = up(gpu, &vec![f32::NAN; i.cs.len()]);
    let (o, p) = (gpu.alloc::<f32>(on).unwrap(), gpu.alloc::<f32>(pn).unwrap());
    let rc = unsafe {
        if fork {
            mc::laiath_mc_qwen4moe_gdn_core_decode_tp2(
                qkv.as_ptr(), al.as_ptr(), be.as_ptr(), ga.as_ptr(), cs.as_ptr(), st.as_mut_ptr(), cw.as_ptr(),
                a.as_ptr(), dt.as_ptr(), nrm.as_ptr(), osc.as_ptr(), ova.as_ptr() as *const i8,
                out.as_mut_ptr(), csn.as_mut_ptr(), o.as_mut_ptr(), p.as_mut_ptr(),
                nqk as i32, nv as i32, 128, 2048, 1, std::ptr::null_mut())
        } else {
            q4m::laiath_qwen4moe_gdn_core_decode(
                qkv.as_ptr(), al.as_ptr(), be.as_ptr(), ga.as_ptr(), cs.as_ptr(), st.as_mut_ptr(), cw.as_ptr(),
                a.as_ptr(), dt.as_ptr(), nrm.as_ptr(), osc.as_ptr(), ova.as_ptr() as *const i8,
                out.as_mut_ptr(), csn.as_mut_ptr(), o.as_mut_ptr(), p.as_mut_ptr(),
                nqk as i32, nv as i32, 128, 2048)
        }
    };
    (rc, d2h(&out, 2048), d2h(&st, i.st.len()), d2h(&csn, i.cs.len()))
}

pub fn gdn_core_8_16() {
    const SK: usize = 128;
    const HID: usize = 2048;
    const SS: usize = SK * SK;
    let (nqk, nv) = (16usize, 32usize);
    let (qn, kdim) = (4 * nqk * SK, nv * SK);
    let gpu = GpuDevice::init().expect("GPU init");
    let mut rng = Rng::new(0x4D32);
    let full = GdnIn {
        qkv: rng.normals(qn, 1.0),
        alpha: rng.normals(nv, 1.0),
        beta: rng.normals(nv, 1.0),
        gate: rng.normals(kdim, 1.0),
        cs: rng.normals(qn * 3, 0.5),
        st: rng.normals(nv * SS, 0.05),
        cw: rng.normals(qn * 4, 0.3),
        a: (0..nv).map(|_| -(0.5 + (rng.next() % 1000) as f32 / 1000.0)).collect(),
        dt: rng.normals(nv, 0.3),
        osc: (0..HID * kdim / 32).map(|_| rng.small_f16(0x1000)).collect(),
        ova: rng.bytes(HID * kdim),
    };
    let nrm = up(&gpu, &(0..SK).map(|_| 1.0 + 0.1 * rng.normal()).collect::<Vec<f32>>());
    assert_eq!(q4m::GDN_CORE_DECODE_SHAPE, (nqk, nv, SK, HID));
    let (rc, out_f, st_f, csn_f) = gdn_core_run(&gpu, &full, &nrm, nqk);
    assert_eq!(rc, 0, "single-card gdn core rc");
    assert_eq!(mc::GDN_CORE_DECODE_SHAPE_TP2, (8, 16, SK, HID));
    // Rank r (plan §3): qk heads 8r..8r+7; v heads {8r..8r+7, 16+8r..16+8r+7} (local v head l reads local qk l % 8).
    let vmap = |r: usize, l: usize| if l < 8 { 8 * r + l } else { 16 + 8 * r + (l - 8) };
    let chan = |r: usize, c: usize| -> usize {
        if c < 1024 {
            (8 * r + c / 128) * SK + c % 128
        } else if c < 2048 {
            let c = c - 1024;
            nqk * SK + (8 * r + c / 128) * SK + c % 128
        } else {
            let c = c - 2048;
            2 * nqk * SK + vmap(r, c / 128) * SK + c % 128
        }
    };
    let mut sum = vec![0f32; HID];
    let mut rank0: Option<GdnIn> = None;
    for r in 0..2 {
        let lq = 4096usize;
        let mut li = GdnIn {
            qkv: (0..lq).map(|c| full.qkv[chan(r, c)]).collect(),
            alpha: (0..16).map(|l| full.alpha[vmap(r, l)]).collect(),
            beta: (0..16).map(|l| full.beta[vmap(r, l)]).collect(),
            gate: (0..16 * SK).map(|e| full.gate[vmap(r, e / SK) * SK + e % SK]).collect(),
            cs: (0..lq * 3).map(|e| full.cs[chan(r, e / 3) * 3 + e % 3]).collect(),
            st: (0..16 * SS).map(|e| full.st[vmap(r, e / SS) * SS + e % SS]).collect(),
            cw: (0..lq * 4).map(|e| full.cw[chan(r, e / 4) * 4 + e % 4]).collect(),
            a: (0..16).map(|l| full.a[vmap(r, l)]).collect(),
            dt: (0..16).map(|l| full.dt[vmap(r, l)]).collect(),
            osc: Vec::with_capacity(HID * 64),
            ova: Vec::with_capacity(HID * 2048),
        };
        // ssm_out column slice: local K = the rank's 16 v heads (in local order), whole 128-column blocks.
        for row in 0..HID {
            for l in 0..16 {
                let g = vmap(r, l);
                li.osc.extend_from_slice(&full.osc[row * 128 + g * 4..row * 128 + g * 4 + 4]);
                li.ova.extend_from_slice(&full.ova[row * kdim + g * SK..row * kdim + (g + 1) * SK]);
            }
        }
        let (rc, out, st, csn) = gdn_core_run(&gpu, &li, &nrm, 8);
        assert_eq!(rc, 0, "TP2 fork gdn core rc (rank {r})");
        let want_st: Vec<f32> = (0..16 * SS).map(|e| st_f[vmap(r, e / SS) * SS + e % SS]).collect();
        assert_bits(&format!("gdn core state rank {r}"), &st, &want_st);
        let want_cs: Vec<f32> = (0..lq * 3).map(|e| csn_f[chan(r, e / 3) * 3 + e % 3]).collect();
        assert_bits(&format!("gdn core conv_state_new rank {r}"), &csn, &want_cs);
        for (s, o) in sum.iter_mut().zip(&out) {
            *s += *o;
        }
        if r == 0 {
            let (_, out_b, _, _) = gdn_core_run(&gpu, &li, &nrm, 8);
            assert_bits("gdn core r2r rank 0 out", &out_b, &out);
            rank0 = Some(li);
        }
    }
    assert_close("gdn core out rank0 + rank1 vs single card", &sum, &out_f, 0.99999, 1e-4);
    // Negative controls: the fork takes the TP2 instance only. TP2 qk heads with 32 v heads, and the single-card
    // (16, 32) heads (the base entry's shape), are refused with -4, no launch. Buffers sized for the full shape so
    // the shape check, not a size or overlap check, is what refuses.
    let li = rank0.unwrap();
    let (on, pn) = q4m::GDN_CORE_DECODE_SCRATCH;
    let bufs = (up(&gpu, &full.qkv), up(&gpu, &full.st), up(&gpu, &vec![0f32; 2048]), up(&gpu, &vec![0f32; full.cs.len()]),
                gpu.alloc::<f32>(on).unwrap(), gpu.alloc::<f32>(pn).unwrap(), up(&gpu, &li.osc), up(&gpu, &li.ova));
    for (nq, nvh) in [(8, 32), (16, 32)] {
        let rc = unsafe {
            mc::laiath_mc_qwen4moe_gdn_core_decode_tp2(
                bufs.0.as_ptr(), bufs.0.as_ptr(), bufs.0.as_ptr(), bufs.0.as_ptr(), bufs.0.as_ptr(), bufs.1.as_mut_ptr(),
                bufs.0.as_ptr(), bufs.0.as_ptr(), bufs.0.as_ptr(), nrm.as_ptr(), bufs.6.as_ptr(), bufs.7.as_ptr() as *const i8,
                bufs.2.as_mut_ptr(), bufs.3.as_mut_ptr(), bufs.4.as_mut_ptr(), bufs.5.as_mut_ptr(), nq, nvh, 128, 2048, 1,
                std::ptr::null_mut())
        };
        assert_eq!(rc, -4, "({nq}, {nvh}) gdn core shape must be refused by the fork");
    }
    println!("*** PASS *** gdn core TP2 fork (8, 16): state + conv tail bit-exact per head, out sum == single card");
}

// ------------------------------------------------------------------------------------------------------------------
// idx_attn decode (indexer + sparse FA): TP2 fork 8 q / 1 kv, kv stride 256 vs single-card base entry 16 / 2 / 512.
// ------------------------------------------------------------------------------------------------------------------

pub fn sparse_fa_8_1() {
    const HID: usize = 2048;
    const HD: usize = 256;
    const PAGE: usize = 64;
    const MAXC: usize = 4096;
    const NB: usize = MAXC / PAGE;
    const ROWS: usize = NB * PAGE;
    const IDXR: usize = 256;
    const TOPG: i32 = 512;
    let gpu = GpuDevice::init().expect("GPU init");
    let mut rng = Rng::new(0x4D33);
    let bfv = |v: Vec<f32>| -> Vec<u16> { v.into_iter().map(bf16).collect() };
    let iq = up(&gpu, &bfv(rng.normals(512 * HID, 0.02)));
    let ik = up(&gpu, &bfv(rng.normals(128 * HID, 0.02)));
    let qn = up(&gpu, &(0..128).map(|_| 1.0 + 0.1 * rng.normal()).collect::<Vec<f32>>());
    let kn = up(&gpu, &(0..128).map(|_| 1.0 + 0.1 * rng.normal()).collect::<Vec<f32>>());
    let pool0 = bfv(rng.normals(ROWS * IDXR, 1.0));
    let bt = up(&gpu, &(0..NB as i32).collect::<Vec<i32>>());
    let x = up(&gpu, &rng.normals(HID, 1.0));
    let faq = rng.normals(16 * HD, 1.0);
    let kf = bfv(rng.normals(ROWS * 512, 1.0));
    let vf = bfv(rng.normals(ROWS * 512, 1.0));
    let col = |src: &[u16], r: usize| -> Vec<u16> {
        (0..ROWS).flat_map(|row| src[row * 512 + r * HD..row * 512 + (r + 1) * HD].iter().copied()).collect()
    };
    let (kpf, vpf) = (up(&gpu, &kf), up(&gpu, &vf));
    let kps = [up(&gpu, &col(&kf, 0)), up(&gpu, &col(&kf, 1))];
    let vps = [up(&gpu, &col(&vf, 0)), up(&gpu, &col(&vf, 1))];
    // The fork's scratch layout is the base entry's (same fixed part, same scores region).
    assert_eq!(mc::idx_attn_decode_tp2_scratch(MAXC), q4m::idx_attn_decode_scratch(MAXC));
    let (sn, cn) = mc::idx_attn_decode_tp2_scratch(MAXC);
    assert_eq!(mc::IDX_ATTN_DECODE_SHAPE_TP2, (8, 1, 256, HD));
    assert!(mc::idx_attn_decode_tp2_unsupported(MAXC, PAGE, HID, 8, 1, HD, TOPG as usize).is_none());
    assert!(mc::idx_attn_decode_tp2_unsupported(MAXC, PAGE, HID, 16, 2, HD, TOPG as usize).is_some());
    assert!(mc::idx_attn_decode_tp2_unsupported(MAXC, PAGE, HID, 8, 2, HD, TOPG as usize).is_some());
    assert!(q4m::idx_attn_decode_unsupported(MAXC, PAGE, HID, 16, 2, HD, TOPG as usize).is_none());
    // (rc, out [nh, 256], idx_pool after). fork false: the single-card base entry; true: the TP2 fork (m = 1).
    let run = |fork: bool, fq: &[f32], kp: &DeviceBuffer<u16>, vp: &DeviceBuffer<u16>, kvs: i32, nh: usize, nkv: i32,
               pos: usize| -> (i32, Vec<f32>, Vec<u16>) {
        let pool = up(&gpu, &pool0);
        let fqd = up(&gpu, fq);
        let out = up(&gpu, &vec![f32::NAN; nh * HD]);
        let scr = gpu.alloc::<f32>(sn).unwrap();
        let ctr = up(&gpu, &vec![0u32; cn]);
        let rc = unsafe {
            if fork {
                mc::laiath_mc_qwen4moe_idx_attn_decode_tp2(
                    x.as_ptr(), iq.as_ptr(), ik.as_ptr(), qn.as_ptr(), kn.as_ptr(), pool.as_mut_ptr(), bt.as_ptr(), 0,
                    NB as i32, PAGE as i32, fqd.as_ptr(), kp.as_ptr(), vp.as_ptr(), kvs, ROWS as i32, pos as i32, TOPG,
                    nh as i32, nkv, HID as i32, 64, 1.0e7, 1e-6, 1.0 / 16.0, out.as_mut_ptr(), scr.as_mut_ptr(),
                    ctr.as_mut_ptr())
            } else {
                q4m::laiath_qwen4moe_idx_attn_decode(
                    x.as_ptr(), iq.as_ptr(), ik.as_ptr(), qn.as_ptr(), kn.as_ptr(), pool.as_mut_ptr(), bt.as_ptr(), 0,
                    NB as i32, PAGE as i32, fqd.as_ptr(), kp.as_ptr(), vp.as_ptr(), kvs, ROWS as i32, pos as i32, TOPG,
                    nh as i32, nkv, HID as i32, 64, 1.0e7, 1e-6, 1.0 / 16.0, out.as_mut_ptr(), scr.as_mut_ptr(),
                    ctr.as_mut_ptr())
            }
        };
        (rc, d2h(&out, nh * HD), d2h(&pool, ROWS * IDXR))
    };
    // pos 300: 75 visible groups (all selected); pos 3003 / 3001: 750 groups > top_g 512 (sparse select), with and
    // without the group pooling of pos % 4 == 3.
    for &pos in &[300usize, 3001, 3003] {
        let (rc, of, pf) = run(false, &faq, &kpf, &vpf, 512, 16, 2, pos);
        assert_eq!(rc, 0, "single-card idx_attn rc pos {pos}");
        assert!(of.iter().all(|v| v.is_finite()), "single-card idx_attn non-finite pos {pos}");
        for r in 0..2 {
            let (rc, o, p) = run(true, &faq[r * 8 * HD..(r + 1) * 8 * HD], &kps[r], &vps[r], 256, 8, 1, pos);
            assert_eq!(rc, 0, "TP2 fork idx_attn rc pos {pos} rank {r}");
            assert_bits(&format!("idx_attn out pos {pos} rank {r}"), &o, &of[r * 8 * HD..(r + 1) * 8 * HD]);
            assert!(p == pf, "idx_attn idx_pool pos {pos} rank {r} differs from single card");
        }
    }
    let (_, a, _) = run(true, &faq[..8 * HD], &kps[0], &vps[0], 256, 8, 1, 3001);
    let (_, b, _) = run(true, &faq[..8 * HD], &kps[0], &vps[0], 256, 8, 1, 3001);
    assert_bits("idx_attn r2r rank 0", &b, &a);
    // Negative controls: the fork takes the TP2 FA shape only. 8 / 1 heads at the single-card stride 512, and the
    // single-card 16 / 2 / 512 heads (the base entry's shape, on full-size buffers), are refused with -4.
    let (rc, _, _) = run(true, &faq[..8 * HD], &kps[0], &vps[0], 512, 8, 1, 300);
    assert_eq!(rc, -4, "8 q / 1 kv at kv_stride 512 must be refused by the fork");
    let (rc, _, _) = run(true, &faq, &kpf, &vpf, 512, 16, 2, 300);
    assert_eq!(rc, -4, "16 q / 2 kv at kv_stride 512 must be refused by the fork");
    println!("*** PASS *** idx_attn decode TP2 fork (8 q / 1 kv, stride 256) == single-card heads 8r..8r+7, bit-exact");
}

// ------------------------------------------------------------------------------------------------------------------
// KDLL-2c: copied from laiath-kernels tests/support/kd3_tp2_shapes.rs at c909df022 (:402-848 without
// single_card_site_uses_shared_intermediate and its call, D-m). The per-card calls go to the forks
// mc::laiath_mc_qwen4moe_moe_*_decode_ep; the reference is the single-card base entry (`run_legacy`).
// MoE fused decode, EP (expert_base, n_local) + TP2 shared expert (shared_ffn 256).
// ------------------------------------------------------------------------------------------------------------------

pub const HIDDEN: usize = 2048;
pub const FFN: usize = 512;
pub const NR: usize = 256;
pub const TOPK: usize = 8;
/// Blocks per expert of every K-quant plane here (gate/up 512 rows x 8 blocks, down 2048 rows x 2 blocks).
const BPE: usize = 4096;
/// Bytes per IQ4_XS expert (512 rows x 8 blocks x 136 B).
const IQ4_ES: usize = 557_056;
const TAIL: usize = 64;
const CAN: u32 = 0x7FA5_A5A5;

#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum Arm {
    Iq4,
    Q4k,
    Q5k,
}

pub struct Planes {
    b: Vec<DeviceBuffer<u8>>,
    per: Vec<usize>,
}

const Q5K: &[(usize, bool)] = &[(2, true), (2, true), (12, false), (32, false), (128, false)];
const Q4K: &[(usize, bool)] = &[(2, true), (2, true), (12, false), (128, false)];
const Q6K: &[(usize, bool)] = &[(128, false), (64, false), (16, false), (2, true)];

impl Planes {
    pub fn make(gpu: &GpuDevice, rng: &mut Rng, pool: &[u8], nblocks: usize, layout: &[(usize, bool)], salt: usize) -> Self {
        let mut b = Vec::new();
        let mut per = Vec::new();
        for (i, &(p, f16)) in layout.iter().enumerate() {
            let v: Vec<u8> = if f16 {
                let mut v = Vec::with_capacity(nblocks * 2);
                for _ in 0..nblocks {
                    v.extend_from_slice(&rng.small_f16(0x0800).to_le_bytes());
                }
                v
            } else {
                tiled(pool, nblocks * p, salt * 31 + i)
            };
            b.push(up(gpu, &v));
            per.push(p);
        }
        Planes { b, per }
    }
    pub fn p(&self, i: usize, blk: usize) -> *const u8 {
        unsafe { self.b[i].as_ptr().add(blk * self.per[i]) }
    }
}

pub struct ShHost {
    gsc: Vec<u16>,
    gva: Vec<u8>,
    usc: Vec<u16>,
    uva: Vec<u8>,
    dsc: Vec<u16>,
    dva: Vec<u8>,
    gin: Vec<f32>,
}

impl ShHost {
    pub fn new(rng: &mut Rng) -> Self {
        let mut sc = |n: usize| -> Vec<u16> { (0..n).map(|_| rng.small_f16(0x1000)).collect() };
        let (gsc, usc, dsc) = (sc(FFN * HIDDEN / 32), sc(FFN * HIDDEN / 32), sc(HIDDEN * FFN / 32));
        ShHost {
            gsc,
            usc,
            dsc,
            gva: rng.bytes(FFN * HIDDEN),
            uva: rng.bytes(FFN * HIDDEN),
            dva: rng.bytes(HIDDEN * FFN),
            gin: rng.normals(HIDDEN, 0.05),
        }
    }
}

pub struct ShDev {
    gsc: DeviceBuffer<u16>,
    gva: DeviceBuffer<u8>,
    usc: DeviceBuffer<u16>,
    uva: DeviceBuffer<u8>,
    dsc: DeviceBuffer<u16>,
    dva: DeviceBuffer<u8>,
    gin: DeviceBuffer<f32>,
}

impl ShDev {
    pub fn full(gpu: &GpuDevice, h: &ShHost) -> Self {
        ShDev {
            gsc: up(gpu, &h.gsc), gva: up(gpu, &h.gva), usc: up(gpu, &h.usc), uva: up(gpu, &h.uva),
            dsc: up(gpu, &h.dsc), dva: up(gpu, &h.dva), gin: up(gpu, &h.gin),
        }
    }
    /// TP2 half r of the shared expert: gate / up rows [256 r, 256 r + 256), down columns [256 r, 256 r + 256).
    pub fn tp(gpu: &GpuDevice, h: &ShHost, r: usize) -> Self {
        const S: usize = FFN / 2;
        let rows = |sc: &[u16], va: &[u8]| -> (Vec<u16>, Vec<u8>) {
            (sc[r * S * 64..(r + 1) * S * 64].to_vec(), va[r * S * HIDDEN..(r + 1) * S * HIDDEN].to_vec())
        };
        let (gsc, gva) = rows(&h.gsc, &h.gva);
        let (usc, uva) = rows(&h.usc, &h.uva);
        let mut dsc = Vec::with_capacity(HIDDEN * 8);
        let mut dva = Vec::with_capacity(HIDDEN * S);
        for row in 0..HIDDEN {
            dsc.extend_from_slice(&h.dsc[row * 16 + r * 8..row * 16 + r * 8 + 8]);
            dva.extend_from_slice(&h.dva[row * FFN + r * S..row * FFN + (r + 1) * S]);
        }
        ShDev {
            gsc: up(gpu, &gsc), gva: up(gpu, &gva), usc: up(gpu, &usc), uva: up(gpu, &uva),
            dsc: up(gpu, &dsc), dva: up(gpu, &dva), gin: up(gpu, &h.gin),
        }
    }
    /// The full shared expert with its down scales zeroed (contributes exactly 0).
    pub fn zero_down(gpu: &GpuDevice, h: &ShHost) -> Self {
        let mut s = Self::full(gpu, h);
        s.dsc = up(gpu, &vec![0u16; h.dsc.len()]);
        s
    }
}

pub struct Scr {
    out: DeviceBuffer<f32>,
    logits: DeviceBuffer<f32>,
    idx: DeviceBuffer<i32>,
    wgt: DeviceBuffer<f32>,
    act: DeviceBuffer<f32>,
    sha: DeviceBuffer<f32>,
    ssc: DeviceBuffer<f32>,
    xr: DeviceBuffer<f32>,
    xs: DeviceBuffer<f32>,
    ctr: DeviceBuffer<u32>,
    sffn: usize,
}

fn canf(gpu: &GpuDevice, n: usize) -> DeviceBuffer<f32> {
    up(gpu, &vec![f32::from_bits(CAN); n + TAIL])
}

fn tail_ok_f32(tag: &str, b: &DeviceBuffer<f32>, n: usize) {
    let h = d2h(b, n + TAIL);
    let bad = h[n..].iter().filter(|v| v.to_bits() != CAN).count();
    assert_eq!(bad, 0, "{tag}: {bad} canary words after element {n} overwritten");
}

impl Scr {
    /// Scratch with a 64-word canary tail after every buffer; `sha` sized exactly `sffn`.
    pub fn new(gpu: &GpuDevice, sffn: usize) -> Self {
        Scr {
            out: canf(gpu, HIDDEN), logits: canf(gpu, NR), idx: up(gpu, &vec![CAN as i32; TOPK + TAIL]),
            wgt: canf(gpu, TOPK), act: canf(gpu, TOPK * FFN), sha: canf(gpu, sffn), ssc: canf(gpu, 1),
            xr: canf(gpu, HIDDEN), xs: canf(gpu, HIDDEN / 32), ctr: up(gpu, &vec![0u32; 16]), sffn,
        }
    }
    pub fn check(&self, tag: &str) {
        tail_ok_f32(&format!("{tag} out"), &self.out, HIDDEN);
        tail_ok_f32(&format!("{tag} logits"), &self.logits, NR);
        tail_ok_f32(&format!("{tag} wgt"), &self.wgt, TOPK);
        tail_ok_f32(&format!("{tag} act"), &self.act, TOPK * FFN);
        tail_ok_f32(&format!("{tag} sha"), &self.sha, self.sffn);
        tail_ok_f32(&format!("{tag} ssc"), &self.ssc, 1);
        tail_ok_f32(&format!("{tag} xr"), &self.xr, HIDDEN);
        tail_ok_f32(&format!("{tag} xs"), &self.xs, HIDDEN / 32);
        let i = d2h(&self.idx, TOPK + TAIL);
        assert!(i[TOPK..].iter().all(|&v| v as u32 == CAN), "{tag} idx: canary overwritten");
    }
    pub fn out(&self) -> Vec<f32> {
        d2h(&self.out, HIDDEN)
    }
    pub fn idx(&self) -> Vec<i32> {
        d2h(&self.idx, TOPK)
    }
    pub fn wgt(&self) -> Vec<f32> {
        d2h(&self.wgt, TOPK)
    }
    pub fn act(&self) -> Vec<f32> {
        d2h(&self.act, TOPK * FFN)
    }
    pub fn logits(&self) -> Vec<f32> {
        d2h(&self.logits, NR)
    }
}

pub struct MoeModel {
    pub arm: Arm,
    pub router: Vec<f32>,
    rf: DeviceBuffer<f32>,
    rb: DeviceBuffer<u16>,
    iqg: Option<DeviceBuffer<u8>>,
    iqu: Option<DeviceBuffer<u8>>,
    g: Option<Planes>,
    u: Option<Planes>,
    d: Planes,
}

fn iq4_raw(rng: &mut Rng, pool: &[u8], salt: usize) -> Vec<u8> {
    let mut v = tiled(pool, NR * IQ4_ES, salt);
    for blk in 0..NR * IQ4_ES / 136 {
        let h = rng.small_f16(0x0800).to_le_bytes();
        v[blk * 136] = h[0];
        v[blk * 136 + 1] = h[1];
    }
    v
}

impl MoeModel {
    pub fn new(gpu: &GpuDevice, arm: Arm, seed: u64) -> Self {
        let mut rng = Rng::new(seed);
        let pool = rng.bytes(1 << 22);
        let router = rng.normals(NR * HIDDEN, 0.05);
        let rf = up(gpu, &router);
        let rb = up(gpu, &router.iter().map(|&v| bf16(v)).collect::<Vec<u16>>());
        let nb = NR * BPE;
        let (iqg, iqu, g, u, d) = match arm {
            Arm::Iq4 => (Some(up(gpu, &iq4_raw(&mut rng, &pool, 1))), Some(up(gpu, &iq4_raw(&mut rng, &pool, 2))),
                         None, None, Planes::make(gpu, &mut rng, &pool, nb, Q5K, 3)),
            Arm::Q4k => (None, None, Some(Planes::make(gpu, &mut rng, &pool, nb, Q4K, 1)),
                         Some(Planes::make(gpu, &mut rng, &pool, nb, Q4K, 2)), Planes::make(gpu, &mut rng, &pool, nb, Q5K, 3)),
            Arm::Q5k => (None, None, Some(Planes::make(gpu, &mut rng, &pool, nb, Q5K, 1)),
                         Some(Planes::make(gpu, &mut rng, &pool, nb, Q5K, 2)), Planes::make(gpu, &mut rng, &pool, nb, Q6K, 3)),
        };
        MoeModel { arm, router, rf, rb, iqg, iqu, g, u, d }
    }

    /// The fork (`mc::laiath_mc_qwen4moe_moe_*_decode_ep`) of the arm; routed weight pointers start at local expert
    /// 0 = global `base`.
    pub fn run(&self, sh: &ShDev, x: &DeviceBuffer<f32>, s: &Scr, base: usize, nl: usize, sffn: usize) -> i32 {
        let bb = base * BPE;
        let d = &self.d;
        let (h, f, n, k) = (HIDDEN as i32, FFN as i32, NR as i32, TOPK as i32);
        let (b, l, sf) = (base as i32, nl as i32, sffn as i32);
        let (gsc, gva, usc, uva) = (sh.gsc.as_ptr(), sh.gva.as_ptr() as *const i8, sh.usc.as_ptr(), sh.uva.as_ptr() as *const i8);
        let (dsc, dva, gin) = (sh.dsc.as_ptr(), sh.dva.as_ptr() as *const i8, sh.gin.as_ptr());
        unsafe {
            match self.arm {
                Arm::Iq4 => mc::laiath_mc_qwen4moe_moe_iq4xs_decode_ep(
                    x.as_ptr(), self.rf.as_ptr(), self.iqg.as_ref().unwrap().as_ptr().add(base * IQ4_ES),
                    self.iqu.as_ref().unwrap().as_ptr().add(base * IQ4_ES),
                    d.p(0, bb) as *const u16, d.p(1, bb) as *const u16, d.p(2, bb), d.p(3, bb), d.p(4, bb),
                    gsc, gva, usc, uva, dsc, dva, gin,
                    s.out.as_mut_ptr(), s.logits.as_mut_ptr(), s.idx.as_mut_ptr(), s.wgt.as_mut_ptr(), s.act.as_mut_ptr(),
                    s.sha.as_mut_ptr(), s.ssc.as_mut_ptr(), h, f, n, k, b, l, sf),
                Arm::Q4k => {
                    let (g, u) = (self.g.as_ref().unwrap(), self.u.as_ref().unwrap());
                    mc::laiath_mc_qwen4moe_moe_q4k_decode_ep(
                        x.as_ptr(), self.rb.as_ptr(),
                        g.p(0, bb) as *const u16, g.p(1, bb) as *const u16, g.p(2, bb), g.p(3, bb),
                        u.p(0, bb) as *const u16, u.p(1, bb) as *const u16, u.p(2, bb), u.p(3, bb),
                        d.p(0, bb) as *const u16, d.p(1, bb) as *const u16, d.p(2, bb), d.p(3, bb), d.p(4, bb),
                        gsc, gva, usc, uva, dsc, dva, gin,
                        s.out.as_mut_ptr(), s.logits.as_mut_ptr(), s.idx.as_mut_ptr(), s.wgt.as_mut_ptr(),
                        s.act.as_mut_ptr(), s.sha.as_mut_ptr(), s.ssc.as_mut_ptr(), s.xr.as_mut_ptr(), h, f, n, k, b, l, sf)
                }
                Arm::Q5k => {
                    let (g, u) = (self.g.as_ref().unwrap(), self.u.as_ref().unwrap());
                    mc::laiath_mc_qwen4moe_moe_q5k_decode_ep(
                        x.as_ptr(), self.rb.as_ptr(),
                        g.p(0, bb) as *const u16, g.p(1, bb) as *const u16, g.p(2, bb), g.p(3, bb), g.p(4, bb),
                        u.p(0, bb) as *const u16, u.p(1, bb) as *const u16, u.p(2, bb), u.p(3, bb), u.p(4, bb),
                        d.p(0, bb), d.p(1, bb), d.p(2, bb) as *const i8, d.p(3, bb) as *const u16,
                        gsc, gva, usc, uva, dsc, dva, gin,
                        s.out.as_mut_ptr(), s.logits.as_mut_ptr(), s.idx.as_mut_ptr(), s.wgt.as_mut_ptr(),
                        s.act.as_mut_ptr(), s.sha.as_mut_ptr(), s.ssc.as_mut_ptr(), s.xr.as_mut_ptr(), s.xs.as_mut_ptr(),
                        s.ctr.as_mut_ptr(), h, f, n, k, b, l, sf)
                }
            }
        }
    }

    /// The single-card base entry of the arm (laiath-kernels image, full shape): the reference.
    pub fn run_legacy(&self, sh: &ShDev, x: &DeviceBuffer<f32>, s: &Scr) -> i32 {
        let d = &self.d;
        let (h, f, n, k) = (HIDDEN as i32, FFN as i32, NR as i32, TOPK as i32);
        let (gsc, gva, usc, uva) = (sh.gsc.as_ptr(), sh.gva.as_ptr() as *const i8, sh.usc.as_ptr(), sh.uva.as_ptr() as *const i8);
        let (dsc, dva, gin) = (sh.dsc.as_ptr(), sh.dva.as_ptr() as *const i8, sh.gin.as_ptr());
        unsafe {
            match self.arm {
                Arm::Iq4 => q4m::laiath_qwen4moe_moe_iq4xs_decode(
                    x.as_ptr(), self.rf.as_ptr(), self.iqg.as_ref().unwrap().as_ptr(), self.iqu.as_ref().unwrap().as_ptr(),
                    d.p(0, 0) as *const u16, d.p(1, 0) as *const u16, d.p(2, 0), d.p(3, 0), d.p(4, 0),
                    gsc, gva, usc, uva, dsc, dva, gin,
                    s.out.as_mut_ptr(), s.logits.as_mut_ptr(), s.idx.as_mut_ptr(), s.wgt.as_mut_ptr(), s.act.as_mut_ptr(),
                    s.sha.as_mut_ptr(), s.ssc.as_mut_ptr(), h, f, n, k),
                Arm::Q4k => {
                    let (g, u) = (self.g.as_ref().unwrap(), self.u.as_ref().unwrap());
                    q4m::laiath_qwen4moe_moe_q4k_decode(
                        x.as_ptr(), self.rb.as_ptr(),
                        g.p(0, 0) as *const u16, g.p(1, 0) as *const u16, g.p(2, 0), g.p(3, 0),
                        u.p(0, 0) as *const u16, u.p(1, 0) as *const u16, u.p(2, 0), u.p(3, 0),
                        d.p(0, 0) as *const u16, d.p(1, 0) as *const u16, d.p(2, 0), d.p(3, 0), d.p(4, 0),
                        gsc, gva, usc, uva, dsc, dva, gin,
                        s.out.as_mut_ptr(), s.logits.as_mut_ptr(), s.idx.as_mut_ptr(), s.wgt.as_mut_ptr(),
                        s.act.as_mut_ptr(), s.sha.as_mut_ptr(), s.ssc.as_mut_ptr(), s.xr.as_mut_ptr(), h, f, n, k)
                }
                Arm::Q5k => {
                    let (g, u) = (self.g.as_ref().unwrap(), self.u.as_ref().unwrap());
                    q4m::laiath_qwen4moe_moe_q5k_decode(
                        x.as_ptr(), self.rb.as_ptr(),
                        g.p(0, 0) as *const u16, g.p(1, 0) as *const u16, g.p(2, 0), g.p(3, 0), g.p(4, 0),
                        u.p(0, 0) as *const u16, u.p(1, 0) as *const u16, u.p(2, 0), u.p(3, 0), u.p(4, 0),
                        d.p(0, 0), d.p(1, 0), d.p(2, 0) as *const i8, d.p(3, 0) as *const u16,
                        gsc, gva, usc, uva, dsc, dva, gin,
                        s.out.as_mut_ptr(), s.logits.as_mut_ptr(), s.idx.as_mut_ptr(), s.wgt.as_mut_ptr(),
                        s.act.as_mut_ptr(), s.sha.as_mut_ptr(), s.ssc.as_mut_ptr(), s.xr.as_mut_ptr(), s.xs.as_mut_ptr(),
                        s.ctr.as_mut_ptr(), h, f, n, k)
                }
            }
        }
    }
}

/// act rows of top-8 slots whose expert is outside [base, base + nl) are exactly 0; the local ones are not all 0.
fn act_rows_ok(tag: &str, s: &Scr, idx: &[i32], base: usize, nl: usize) {
    let act = s.act();
    for (j, &e) in idx.iter().enumerate() {
        let row = &act[j * FFN..(j + 1) * FFN];
        let local = (e as usize) >= base && (e as usize) < base + nl;
        if local {
            assert!(row.iter().any(|&v| v != 0.0) && row.iter().all(|v| v.is_finite()), "{tag}: local slot {j} (expert {e}) act");
        } else {
            assert!(row.iter().all(|&v| v.to_bits() == 0), "{tag}: non-local slot {j} (expert {e}) act not 0");
        }
    }
}

fn split_present(idx: &[i32]) {
    assert!(idx.iter().any(|&e| e < 128) && idx.iter().any(|&e| e >= 128),
        "seeded top-8 {idx:?} must hit both EP halves (pick another seed)");
}

pub fn moe_shared256_routed512(arm: Arm) {
    let gpu = GpuDevice::init().expect("GPU init");
    let m = MoeModel::new(&gpu, arm, 0x4D3_40 + arm as u64);
    let mut rng = Rng::new(0x4D3_50 + arm as u64);
    let sh = ShHost::new(&mut rng);
    let (shf, sh0, sh1) = (ShDev::full(&gpu, &sh), ShDev::tp(&gpu, &sh, 0), ShDev::tp(&gpu, &sh, 1));
    let x = up(&gpu, &rng.normals(HIDDEN, 1.0));
    let tag = format!("{arm:?}");
    let sf = Scr::new(&gpu, FFN);
    assert_eq!(m.run_legacy(&shf, &x, &sf), 0, "{tag}: single-card base entry rc");
    sf.check(&format!("{tag} single"));
    let s0 = Scr::new(&gpu, FFN / 2);
    assert_eq!(m.run(&sh0, &x, &s0, 0, 128, FFN / 2), 0, "{tag}: rank 0 rc");
    s0.check(&format!("{tag} rank0"));
    let s1 = Scr::new(&gpu, FFN / 2);
    assert_eq!(m.run(&sh1, &x, &s1, 128, 128, FFN / 2), 0, "{tag}: rank 1 rc");
    s1.check(&format!("{tag} rank1"));
    let (idf, wf) = (sf.idx(), sf.wgt());
    split_present(&idf);
    for (r, s) in [(0, &s0), (1, &s1)] {
        assert_eq!(s.idx(), idf, "{tag}: rank {r} top-8 ids differ from single card");
        assert_bits(&format!("{tag} rank {r} top-8 weights"), &s.wgt(), &wf);
        assert_bits(&format!("{tag} rank {r} router logits"), &s.logits(), &sf.logits());
    }
    act_rows_ok(&format!("{tag} rank0"), &s0, &idf, 0, 128);
    act_rows_ok(&format!("{tag} rank1"), &s1, &idf, 128, 128);
    let of = sf.out();
    let sum: Vec<f32> = s0.out().iter().zip(s1.out()).map(|(a, b)| a + b).collect();
    assert_close(&format!("{tag} out rank0 + rank1 vs single card"), &sum, &of, 0.99999, 1e-4);
    // The fork at the single-card instance (0, 256, 512) == the single-card base entry, bit for bit, across the
    // two images (laiath_mc_kernels vs laiath_kernels).
    let sl = Scr::new(&gpu, FFN);
    assert_eq!(m.run(&shf, &x, &sl, 0, NR, FFN), 0, "{tag}: fork _ep(0, 256, 512) rc");
    sl.check(&format!("{tag} fork single"));
    assert_eq!(sl.idx(), idf, "{tag}: fork _ep(0, 256, 512) top-8 ids");
    assert_bits(&format!("{tag} fork _ep(0, 256, 512) weights vs base entry"), &sl.wgt(), &wf);
    assert_bits(&format!("{tag} fork _ep(0, 256, 512) logits vs base entry"), &sl.logits(), &sf.logits());
    assert_bits(&format!("{tag} fork _ep(0, 256, 512) out vs base entry"), &sl.out(), &of);
    // In-process r2r of a rank call.
    let sb = Scr::new(&gpu, FFN / 2);
    assert_eq!(m.run(&sh0, &x, &sb, 0, 128, FFN / 2), 0);
    assert_bits(&format!("{tag} r2r rank 0"), &sb.out(), &s0.out());
    println!("*** PASS *** MoE {tag} EP 2 x 128 + shared TP2 256 (fork): ids / weights equal, out sum == single card; fork (0, 256, 512) == base entry bits");
}

pub fn moe_ep_base128() {
    let gpu = GpuDevice::init().expect("GPU init");
    let m = MoeModel::new(&gpu, Arm::Iq4, 0x4D3_60);
    let mut rng = Rng::new(0x4D3_61);
    let sh = ShHost::new(&mut rng);
    let (shf, shz) = (ShDev::full(&gpu, &sh), ShDev::zero_down(&gpu, &sh));
    let x = up(&gpu, &rng.normals(HIDDEN, 1.0));
    let sf = Scr::new(&gpu, FFN);
    assert_eq!(m.run_legacy(&shf, &x, &sf), 0, "single-card base entry rc");
    let s0 = Scr::new(&gpu, FFN);
    assert_eq!(m.run(&shf, &x, &s0, 0, 128, FFN), 0, "rank 0 (base 0) rc");
    let s1 = Scr::new(&gpu, FFN);
    assert_eq!(m.run(&shz, &x, &s1, 128, 128, FFN), 0, "rank 1 (base 128) rc");
    s0.check("ep rank0");
    s1.check("ep rank1");
    let idf = sf.idx();
    split_present(&idf);
    assert_eq!(s1.idx(), idf, "base 128: top-8 ids");
    act_rows_ok("ep base 0", &s0, &idf, 0, 128);
    act_rows_ok("ep base 128", &s1, &idf, 128, 128);
    let sum: Vec<f32> = s0.out().iter().zip(s1.out()).map(|(a, b)| a + b).collect();
    assert_close("ep base0 + base128 vs single card", &sum, &sf.out(), 0.99999, 1e-4);
    let sb = Scr::new(&gpu, FFN);
    assert_eq!(m.run(&shz, &x, &sb, 128, 128, FFN), 0);
    assert_bits("ep r2r base 128", &sb.out(), &s1.out());
    // Negative controls (no launch): range past the router, empty range, unsupported shared ffn.
    let sn = Scr::new(&gpu, FFN);
    assert_eq!(m.run(&shf, &x, &sn, 129, 128, FFN), -4, "base 129 + 128 > 256 must be refused");
    assert_eq!(m.run(&shf, &x, &sn, 0, 0, FFN), -4, "n_local 0 must be refused");
    assert_eq!(m.run(&shf, &x, &sn, 0, 128, 384), -4, "shared_ffn 384 must be refused");
    println!("*** PASS *** MoE EP expert_base 128 / n_local 128: ids equal, non-local act 0, sum == single card");
}

/// RT-30, m = 1: an EP rank's router logits / top-8 buffers are sized by the router width; nothing is written past
/// them, and the logits of experts >= n_local (global 128..255) are the router's (CPU f64 oracle).
pub fn router_logits_guard_m1() {
    let gpu = GpuDevice::init().expect("GPU init");
    let m = MoeModel::new(&gpu, Arm::Iq4, 0x4D3_70);
    let mut rng = Rng::new(0x4D3_71);
    let sh = ShHost::new(&mut rng);
    let sh1 = ShDev::tp(&gpu, &sh, 1);
    let xh = rng.normals(HIDDEN, 1.0);
    let x = up(&gpu, &xh);
    let s = Scr::new(&gpu, FFN / 2);
    assert_eq!(m.run(&sh1, &x, &s, 128, 128, FFN / 2), 0, "rank 1 rc");
    s.check("guard m1 rank1");
    let lg = s.logits();
    for &e in &[0usize, 127, 128, 200, 255] {
        let (mut acc, mut mag) = (0f64, 0f64);
        for i in 0..HIDDEN {
            let t = m.router[e * HIDDEN + i] as f64 * xh[i] as f64;
            acc += t;
            mag += t.abs();
        }
        assert!((lg[e] as f64 - acc).abs() <= 1e-5 * mag + 1e-6, "logit {e}: gpu {} cpu {acc}", lg[e]);
    }
    println!("*** PASS *** router logits guard m=1: 256 logits correct, canaries intact (logits / idx / wgt / act / sha)");
}

// ------------------------------------------------------------------------------------------------------------------
// KDLL-2d: copied from laiath-kernels tests/support/kd3_tp2_shapes.rs at c909df022 (:850-875 and :925-1280 without
// prefill_sites_ok and its call, D-m). The per-card calls go to the forks mc::laiath_mc_qwen4moe_moe_{iq4_prefill,
// kq_prefill,q5k_decode_rows}_ep (the m = 1 trailing slice to the KDLL-2c fork mc::laiath_mc_qwen4moe_moe_q5k_decode_ep);
// every legacy check calls the single-card base entry (laiath_qwen4moe_moe_{iq4,kq}_prefill, _q5k_decode_rows,
// _q5k_decode) at the single-card values, so it compares the laiath_kernels image with the laiath_mc_kernels image.
// router_logits_guard_m2048 targets the fork at (expert_base 0, n_local 256).
// ------------------------------------------------------------------------------------------------------------------

/// RT-30, m = 2048: the prefill route (the fork `laiath_mc_qwen4moe_moe_iq4_prefill_ep` at the single-card EP
/// values (0, 256), KDLL-2d) at the largest row count writes nothing past its scratch or output.
pub fn router_logits_guard_m2048() {
    const M: usize = 2048;
    let gpu = GpuDevice::init().expect("GPU init");
    let m = MoeModel::new(&gpu, Arm::Iq4, 0x4D3_80);
    let mut rng = Rng::new(0x4D3_81);
    let x = up(&gpu, &rng.normals(M * HIDDEN, 1.0));
    let out = canf(&gpu, M * HIDDEN);
    let sb = q4m::moe_iq4_prefill_scratch_bytes(M);
    let scr = up(&gpu, &vec![0xA5u8; sb + 4096]);
    let d = &m.d;
    let call = |bytes: usize| unsafe {
        mc::laiath_mc_qwen4moe_moe_iq4_prefill_ep(
            x.as_ptr(), m.rf.as_ptr(), m.iqg.as_ref().unwrap().as_ptr(), m.iqu.as_ref().unwrap().as_ptr(),
            d.p(0, 0) as *const u16, d.p(1, 0) as *const u16, d.p(2, 0), d.p(3, 0), d.p(4, 0),
            out.as_mut_ptr(), scr.as_mut_ptr(), bytes as i64, M as i32, HIDDEN as i32, FFN as i32, NR as i32, TOPK as i32, 0, NR as i32)
    };
    assert_eq!(call(sb - 1), -4, "a scratch one byte short must be refused");
    assert_eq!(call(sb), 0, "prefill m=2048 rc");
    tail_ok_f32("prefill out", &out, M * HIDDEN);
    let o = d2h(&out, M * HIDDEN);
    assert!(o.iter().all(|v| v.is_finite()), "prefill out non-finite");
    let st = d2h(&scr, sb + 4096);
    assert!(st[sb..].iter().all(|&b| b == 0xA5), "prefill wrote past moe_iq4_prefill_scratch_bytes({M})");
    println!("*** PASS *** router logits guard m=2048: prefill scratch {sb} B and out canaries intact");
}

// ------------------------------------------------------------------------------------------------------------------
// KD3b: MoE prefill EP arms (grouped IQ4_XS / Q4_K `_ep` prefill kernels; Q5_K through m-row `_ep` slices) and the
// m > 1 rows route. Same method as KD3a: per-card calls vs the single-card call on identical seeded inputs.
// ------------------------------------------------------------------------------------------------------------------

impl MoeModel {
    /// Grouped prefill entry of an IQ4_XS / Q4_K model over `m` rows (routed part only): the `_ep` symbol, or the
    /// pre-KD3b symbol when `legacy` (single-card values only). Routed weight pointers start at global `base`.
    #[allow(clippy::too_many_arguments)]
    pub fn run_prefill(&self, x: *const f32, out: *mut f32, scr: *mut u8, bytes: usize, m: usize, base: usize, nl: usize,
                       legacy: bool) -> i32 {
        let bb = base * BPE;
        let d = &self.d;
        let (h, f, n, k, mi) = (HIDDEN as i32, FFN as i32, NR as i32, TOPK as i32, m as i32);
        let (b, l) = (base as i32, nl as i32);
        assert!(!legacy || (base == 0 && nl == NR), "the legacy symbol takes the single-card values only");
        unsafe {
            match self.arm {
                Arm::Iq4 => {
                    let g = self.iqg.as_ref().unwrap().as_ptr().add(base * IQ4_ES);
                    let u = self.iqu.as_ref().unwrap().as_ptr().add(base * IQ4_ES);
                    let (dd, dm) = (d.p(0, bb) as *const u16, d.p(1, bb) as *const u16);
                    if legacy {
                        q4m::laiath_qwen4moe_moe_iq4_prefill(x, self.rf.as_ptr(), g, u, dd, dm, d.p(2, bb), d.p(3, bb), d.p(4, bb),
                            out, scr, bytes as i64, mi, h, f, n, k)
                    } else {
                        mc::laiath_mc_qwen4moe_moe_iq4_prefill_ep(x, self.rf.as_ptr(), g, u, dd, dm, d.p(2, bb), d.p(3, bb), d.p(4, bb),
                            out, scr, bytes as i64, mi, h, f, n, k, b, l)
                    }
                }
                Arm::Q4k => {
                    let (g, u) = (self.g.as_ref().unwrap(), self.u.as_ref().unwrap());
                    if legacy {
                        q4m::laiath_qwen4moe_moe_kq_prefill(x, self.rb.as_ptr(),
                            g.p(0, bb) as *const u16, g.p(1, bb) as *const u16, g.p(2, bb), g.p(3, bb),
                            u.p(0, bb) as *const u16, u.p(1, bb) as *const u16, u.p(2, bb), u.p(3, bb),
                            d.p(0, bb) as *const u16, d.p(1, bb) as *const u16, d.p(2, bb), d.p(3, bb), d.p(4, bb),
                            out, scr, bytes as i64, mi, h, f, n, k)
                    } else {
                        mc::laiath_mc_qwen4moe_moe_kq_prefill_ep(x, self.rb.as_ptr(),
                            g.p(0, bb) as *const u16, g.p(1, bb) as *const u16, g.p(2, bb), g.p(3, bb),
                            u.p(0, bb) as *const u16, u.p(1, bb) as *const u16, u.p(2, bb), u.p(3, bb),
                            d.p(0, bb) as *const u16, d.p(1, bb) as *const u16, d.p(2, bb), d.p(3, bb), d.p(4, bb),
                            out, scr, bytes as i64, mi, h, f, n, k, b, l)
                    }
                }
                Arm::Q5k => panic!("no grouped Q5_K prefill kernel (the Q5_K EP route is m-row slices)"),
            }
        }
    }
}

/// Global top-8 ids / weights of `m` rows read back from a grouped prefill scratch (host copy `st`).
fn prefill_topk(st: &[u8], m: usize) -> (Vec<i32>, Vec<f32>) {
    let (io, wo) = mc::moe_prefill_topk_offsets(m);
    let w4 = |o: usize, i: usize| [st[o + 4 * i], st[o + 4 * i + 1], st[o + 4 * i + 2], st[o + 4 * i + 3]];
    ((0..m * TOPK).map(|i| i32::from_le_bytes(w4(io, i))).collect(),
     (0..m * TOPK).map(|i| f32::from_le_bytes(w4(wo, i))).collect())
}

fn is_local(e: i32, base: usize, nl: usize) -> bool {
    (e as usize) >= base && (e as usize) < base + nl
}

/// One prefill case at `rows` rows: legacy == `_ep` single card bit for bit; ranks (0, 128) / (128, 128) keep the
/// global ids / weights bit for bit, a row with no local slot is exactly 0, rank sum == single card; r2r; canaries
/// after out and scratch.
fn prefill_case(gpu: &GpuDevice, m: &MoeModel, x: &DeviceBuffer<f32>, rows: usize, need_split: bool) {
    let tag = format!("{:?} prefill m={rows}", m.arm);
    let sb = q4m::moe_iq4_prefill_scratch_bytes(rows).max(q4m::moe_kq_prefill_scratch_bytes(rows));
    let run = |base: usize, nl: usize, legacy: bool| -> (Vec<f32>, Vec<i32>, Vec<f32>) {
        let o = canf(gpu, rows * HIDDEN);
        let s = up(gpu, &vec![0xA5u8; sb + 4096]);
        let rc = m.run_prefill(x.as_ptr(), o.as_mut_ptr(), s.as_mut_ptr(), sb, rows, base, nl, legacy);
        assert_eq!(rc, 0, "{tag}: rc base {base} n_local {nl} legacy {legacy}");
        tail_ok_f32(&format!("{tag} out base {base}"), &o, rows * HIDDEN);
        let st = d2h(&s, sb + 4096);
        assert!(st[sb..].iter().all(|&b| b == 0xA5), "{tag}: base {base} wrote past the scratch ({sb} B)");
        let (ids, w) = prefill_topk(&st, rows);
        (d2h(&o, rows * HIDDEN), ids, w)
    };
    let (of, idf, wf) = run(0, NR, false);
    assert!(of.iter().all(|v| v.is_finite()), "{tag}: single-card out non-finite");
    assert!(idf.iter().all(|&e| (0..NR as i32).contains(&e)), "{tag}: id outside 0..256");
    let (ol, idl, wl) = run(0, NR, true);
    assert_bits(&format!("{tag} legacy symbol vs _ep single"), &ol, &of);
    assert_eq!(idl, idf, "{tag}: legacy ids");
    assert_bits(&format!("{tag} legacy weights"), &wl, &wf);
    if need_split {
        split_present(&idf);
    }
    let mut parts = Vec::new();
    for (base, nl) in [(0usize, 128usize), (128, 128)] {
        let (o, ids, w) = run(base, nl, false);
        assert_eq!(ids, idf, "{tag}: base {base} top-8 ids differ from single card");
        assert_bits(&format!("{tag} base {base} top-8 weights"), &w, &wf);
        let mut empty = 0usize;
        for t in 0..rows {
            if !idf[t * TOPK..(t + 1) * TOPK].iter().any(|&e| is_local(e, base, nl)) {
                empty += 1;
                assert!(o[t * HIDDEN..(t + 1) * HIDDEN].iter().all(|v| v.to_bits() == 0),
                    "{tag}: base {base} row {t} has no local slot but its out row is not 0");
            }
        }
        println!("{tag}: base {base}: {empty} rows with no local slot (out exactly 0)");
        parts.push(o);
    }
    let sum: Vec<f32> = parts[0].iter().zip(&parts[1]).map(|(a, b)| a + b).collect();
    assert_close(&format!("{tag} rank0 + rank1 vs single card"), &sum, &of, 0.99999, 1e-4);
    let (o2, _, _) = run(128, 128, false);
    assert_bits(&format!("{tag} r2r base 128"), &o2, &parts[1]);
}

pub fn moe_ep_prefill(arm: Arm) {
    assert!(matches!(arm, Arm::Iq4 | Arm::Q4k));
    let gpu = GpuDevice::init().expect("GPU init");
    let m = MoeModel::new(&gpu, arm, 0x4D3B_10 + arm as u64);
    let mut rng = Rng::new(0x4D3B_20 + arm as u64);
    // 300 rows: 5 routing chunks (the last partial), many partial 32-pair tiles; plus m = 2 (the EP m > 1 decode).
    const ROWS: usize = 300;
    let x = up(&gpu, &rng.normals(ROWS * HIDDEN, 1.0));
    prefill_case(&gpu, &m, &x, ROWS, true);
    prefill_case(&gpu, &m, &x, 2, false);
    // Negative controls (no launch): range past the router, empty range.
    let sb = q4m::moe_kq_prefill_scratch_bytes(2).max(q4m::moe_iq4_prefill_scratch_bytes(2));
    let (o, s) = (canf(&gpu, 2 * HIDDEN), up(&gpu, &vec![0u8; sb]));
    assert_eq!(m.run_prefill(x.as_ptr(), o.as_mut_ptr(), s.as_mut_ptr(), sb, 2, 129, 128, false), -4, "base 129 + 128 > 256");
    assert_eq!(m.run_prefill(x.as_ptr(), o.as_mut_ptr(), s.as_mut_ptr(), sb, 2, 0, 0, false), -4, "n_local 0");
    println!("*** PASS *** MoE {arm:?} prefill EP 2 x 128: ids / weights equal, empty rows 0, sum == single card, legacy == _ep");
}

/// Scratch for `m` rows of the Q5_K m-row / m = 1 entries, with a canary tail after every buffer.
pub struct ScrM {
    out: DeviceBuffer<f32>,
    logits: DeviceBuffer<f32>,
    idx: DeviceBuffer<i32>,
    wgt: DeviceBuffer<f32>,
    act: DeviceBuffer<f32>,
    sha: DeviceBuffer<f32>,
    ssc: DeviceBuffer<f32>,
    xr: DeviceBuffer<f32>,
    xs: DeviceBuffer<f32>,
    ctr: DeviceBuffer<u32>,
    m: usize,
}

impl ScrM {
    pub fn new(gpu: &GpuDevice, m: usize) -> Self {
        ScrM {
            out: canf(gpu, m * HIDDEN), logits: canf(gpu, m * NR), idx: up(gpu, &vec![CAN as i32; m * TOPK + TAIL]),
            wgt: canf(gpu, m * TOPK), act: canf(gpu, m * TOPK * FFN), sha: canf(gpu, m * FFN), ssc: canf(gpu, m),
            xr: canf(gpu, m * HIDDEN), xs: canf(gpu, m * (HIDDEN / 32)), ctr: up(gpu, &vec![0u32; 16]), m,
        }
    }
    pub fn check(&self, tag: &str) {
        let m = self.m;
        tail_ok_f32(&format!("{tag} out"), &self.out, m * HIDDEN);
        tail_ok_f32(&format!("{tag} logits"), &self.logits, m * NR);
        tail_ok_f32(&format!("{tag} wgt"), &self.wgt, m * TOPK);
        tail_ok_f32(&format!("{tag} act"), &self.act, m * TOPK * FFN);
        tail_ok_f32(&format!("{tag} sha"), &self.sha, m * FFN);
        tail_ok_f32(&format!("{tag} ssc"), &self.ssc, m);
        tail_ok_f32(&format!("{tag} xr"), &self.xr, m * HIDDEN);
        tail_ok_f32(&format!("{tag} xs"), &self.xs, m * (HIDDEN / 32));
        let i = d2h(&self.idx, m * TOPK + TAIL);
        assert!(i[m * TOPK..].iter().all(|&v| v as u32 == CAN), "{tag} idx: canary overwritten");
        assert!(d2h(&self.ctr, 16).iter().all(|&c| c == 0), "{tag}: arrival tickets not reset to 0");
    }
    pub fn out(&self) -> Vec<f32> {
        d2h(&self.out, self.m * HIDDEN)
    }
    pub fn idx(&self) -> Vec<i32> {
        d2h(&self.idx, self.m * TOPK)
    }
    pub fn wgt(&self) -> Vec<f32> {
        d2h(&self.wgt, self.m * TOPK)
    }
    pub fn act(&self) -> Vec<f32> {
        d2h(&self.act, self.m * TOPK * FFN)
    }
}

#[derive(Clone, Copy, PartialEq, Eq, Debug)]
enum Q5Call {
    /// `laiath_qwen4moe_moe_q5k_decode_rows_ep` over n rows.
    Rows,
    /// The pre-KD3b `laiath_qwen4moe_moe_q5k_decode_rows` (single-card values only).
    RowsLegacy,
    /// The fork `laiath_mc_qwen4moe_moe_q5k_decode_ep` on row r0 (n = 1).
    Decode,
    /// The single-card base entry `laiath_qwen4moe_moe_q5k_decode` on row r0 (n = 1; single-card values only).
    DecodeLegacy,
}

impl MoeModel {
    /// One Q5_K call on rows [r0, r0 + n) of `x` / `s` (row-offset pointers; the tickets at ctr[0..n]).
    #[allow(clippy::too_many_arguments)]
    fn q5k_call(&self, sh: &ShDev, x: &DeviceBuffer<f32>, s: &ScrM, r0: usize, n: usize, base: usize, nl: usize,
                sffn: usize, call: Q5Call) -> i32 {
        assert_eq!(self.arm, Arm::Q5k);
        let bb = base * BPE;
        let d = &self.d;
        let (g, u) = (self.g.as_ref().unwrap(), self.u.as_ref().unwrap());
        let (h, f, nr, k) = (HIDDEN as i32, FFN as i32, NR as i32, TOPK as i32);
        let (b, l, sf, mi) = (base as i32, nl as i32, sffn as i32, n as i32);
        let (gsc, gva, usc, uva) = (sh.gsc.as_ptr(), sh.gva.as_ptr() as *const i8, sh.usc.as_ptr(), sh.uva.as_ptr() as *const i8);
        let (dsc, dva, gin) = (sh.dsc.as_ptr(), sh.dva.as_ptr() as *const i8, sh.gin.as_ptr());
        unsafe {
            let xp = x.as_ptr().add(r0 * HIDDEN);
            let (out, lg, id, wg) = (s.out.as_mut_ptr().add(r0 * HIDDEN), s.logits.as_mut_ptr().add(r0 * NR),
                                     s.idx.as_mut_ptr().add(r0 * TOPK), s.wgt.as_mut_ptr().add(r0 * TOPK));
            let (ac, sa, sc) = (s.act.as_mut_ptr().add(r0 * TOPK * FFN), s.sha.as_mut_ptr().add(r0 * FFN), s.ssc.as_mut_ptr().add(r0));
            let (xr, xs, ct) = (s.xr.as_mut_ptr().add(r0 * HIDDEN), s.xs.as_mut_ptr().add(r0 * (HIDDEN / 32)), s.ctr.as_mut_ptr());
            let (g0, g1, g2, g3, g4) = (g.p(0, bb) as *const u16, g.p(1, bb) as *const u16, g.p(2, bb), g.p(3, bb), g.p(4, bb));
            let (u0, u1, u2, u3, u4) = (u.p(0, bb) as *const u16, u.p(1, bb) as *const u16, u.p(2, bb), u.p(3, bb), u.p(4, bb));
            let (d0, d1, d2, d3) = (d.p(0, bb), d.p(1, bb), d.p(2, bb) as *const i8, d.p(3, bb) as *const u16);
            match call {
                Q5Call::Rows => mc::laiath_mc_qwen4moe_moe_q5k_decode_rows_ep(xp, self.rb.as_ptr(), g0, g1, g2, g3, g4,
                    u0, u1, u2, u3, u4, d0, d1, d2, d3, gsc, gva, usc, uva, dsc, dva, gin,
                    out, lg, id, wg, ac, sa, sc, xr, xs, ct, h, f, nr, k, mi, b, l, sf),
                Q5Call::RowsLegacy => {
                    assert!(base == 0 && nl == NR && sffn == FFN);
                    q4m::laiath_qwen4moe_moe_q5k_decode_rows(xp, self.rb.as_ptr(), g0, g1, g2, g3, g4,
                        u0, u1, u2, u3, u4, d0, d1, d2, d3, gsc, gva, usc, uva, dsc, dva, gin,
                        out, lg, id, wg, ac, sa, sc, xr, xs, ct, h, f, nr, k, mi)
                }
                Q5Call::Decode => {
                    assert_eq!(n, 1);
                    mc::laiath_mc_qwen4moe_moe_q5k_decode_ep(xp, self.rb.as_ptr(), g0, g1, g2, g3, g4,
                        u0, u1, u2, u3, u4, d0, d1, d2, d3, gsc, gva, usc, uva, dsc, dva, gin,
                        out, lg, id, wg, ac, sa, sc, xr, xs, ct, h, f, nr, k, b, l, sf)
                }
                Q5Call::DecodeLegacy => {
                    assert!(n == 1 && base == 0 && nl == NR && sffn == FFN);
                    q4m::laiath_qwen4moe_moe_q5k_decode(xp, self.rb.as_ptr(), g0, g1, g2, g3, g4,
                        u0, u1, u2, u3, u4, d0, d1, d2, d3, gsc, gva, usc, uva, dsc, dva, gin,
                        out, lg, id, wg, ac, sa, sc, xr, xs, ct, h, f, nr, k)
                }
            }
        }
    }

    /// The engine's Q5_K EP route (forward/qwen4moe_moe.rs moe_ep_rows): slices of up to 5 rows through the m-row
    /// entry, a single trailing row through the m = 1 entry.
    #[allow(clippy::too_many_arguments)]
    fn q5k_slices(&self, sh: &ShDev, x: &DeviceBuffer<f32>, s: &ScrM, m: usize, base: usize, nl: usize, sffn: usize,
                  legacy: bool) {
        let mut r0 = 0;
        while r0 < m {
            let n = q4m::MOE_Q4K_DECODE_ROWS_M_MAX.min(m - r0);
            let call = match (n == 1, legacy) {
                (true, false) => Q5Call::Decode,
                (true, true) => Q5Call::DecodeLegacy,
                (false, true) => Q5Call::RowsLegacy,
                (false, false) => Q5Call::Rows,
            };
            let rc = self.q5k_call(sh, x, s, r0, n, base, nl, sffn, call);
            assert_eq!(rc, 0, "q5k slice r0 {r0} n {n} base {base} rc");
            r0 += n;
        }
    }
}

/// Per row: the act rows of slots whose expert is outside [base, base + nl) are exactly 0, the local ones are not all 0.
fn act_rows_ok_m(tag: &str, s: &ScrM, idx: &[i32], base: usize, nl: usize) {
    let act = s.act();
    for (p, &e) in idx.iter().enumerate() {
        let row = &act[p * FFN..(p + 1) * FFN];
        if is_local(e, base, nl) {
            assert!(row.iter().any(|&v| v != 0.0) && row.iter().all(|v| v.is_finite()), "{tag}: local pair {p} (expert {e}) act");
        } else {
            assert!(row.iter().all(|&v| v.to_bits() == 0), "{tag}: non-local pair {p} (expert {e}) act not 0");
        }
    }
}

/// Q5_K EP over `m` rows through `run` (the slice route or one m-row call) for the single card and both ranks:
/// ids / weights bit-equal, non-local act 0, rank sum == single card, every row bit-equal to the m = 1 `_ep` decode of
/// that row with the same EP values, r2r. Returns nothing; panics on a failed check.
fn q5k_ep_case(gpu: &GpuDevice, md: &MoeModel, sh: &ShHost, x: &DeviceBuffer<f32>, m: usize, tag: &str,
               run: &dyn Fn(&ShDev, &ScrM, usize, usize, usize)) {
    let (shf, sh0, sh1) = (ShDev::full(gpu, sh), ShDev::tp(gpu, sh, 0), ShDev::tp(gpu, sh, 1));
    let sf = ScrM::new(gpu, m);
    run(&shf, &sf, 0, NR, FFN);
    sf.check(&format!("{tag} single"));
    let (idf, wf, of) = (sf.idx(), sf.wgt(), sf.out());
    assert!(of.iter().all(|v| v.is_finite()), "{tag}: single-card out non-finite");
    split_present(&idf);
    let mut parts = Vec::new();
    for (r, base, shd) in [(0usize, 0usize, &sh0), (1, 128, &sh1)] {
        let s = ScrM::new(gpu, m);
        run(shd, &s, base, 128, FFN / 2);
        s.check(&format!("{tag} rank{r}"));
        assert_eq!(s.idx(), idf, "{tag}: rank {r} ids");
        assert_bits(&format!("{tag} rank {r} weights"), &s.wgt(), &wf);
        act_rows_ok_m(&format!("{tag} rank{r}"), &s, &idf, base, 128);
        // Row contract: each row == the m = 1 `_ep` decode of that row (same EP values), bit for bit.
        let sd = ScrM::new(gpu, m);
        for t in 0..m {
            assert_eq!(md.q5k_call(shd, x, &sd, t, 1, base, 128, FFN / 2, Q5Call::Decode), 0, "{tag}: rank {r} decode row {t}");
        }
        assert_bits(&format!("{tag} rank {r} rows vs m=1 _ep decode per row"), &s.out(), &sd.out());
        // In-process r2r.
        let sb = ScrM::new(gpu, m);
        run(shd, &sb, base, 128, FFN / 2);
        assert_bits(&format!("{tag} rank {r} r2r"), &sb.out(), &s.out());
        parts.push(s.out());
    }
    let sum: Vec<f32> = parts[0].iter().zip(&parts[1]).map(|(a, b)| a + b).collect();
    assert_close(&format!("{tag} rank0 + rank1 vs single card"), &sum, &of, 0.99999, 1e-4);
}

pub fn moe_ep_prefill_q5k() {
    let gpu = GpuDevice::init().expect("GPU init");
    let md = MoeModel::new(&gpu, Arm::Q5k, 0x4D3B_30);
    let mut rng = Rng::new(0x4D3B_31);
    let sh = ShHost::new(&mut rng);
    // 11 rows = slices 5 + 5 + 1 (the m-row entry twice, the m = 1 entry once), as moe_ep_rows runs a prefill chunk.
    const M: usize = 11;
    let x = up(&gpu, &rng.normals(M * HIDDEN, 1.0));
    let run = |shd: &ShDev, s: &ScrM, base: usize, nl: usize, sffn: usize| md.q5k_slices(shd, &x, s, M, base, nl, sffn, false);
    q5k_ep_case(&gpu, &md, &sh, &x, M, "Q5k prefill slices m=11", &run);
    // Single card unchanged: the pre-KD3b m-row symbol == `_ep` (0, 256, 512) over the same slices, bit for bit.
    let shf = ShDev::full(&gpu, &sh);
    let (se, sl) = (ScrM::new(&gpu, M), ScrM::new(&gpu, M));
    md.q5k_slices(&shf, &x, &se, M, 0, NR, FFN, false);
    md.q5k_slices(&shf, &x, &sl, M, 0, NR, FFN, true);
    assert_bits("Q5k prefill legacy rows symbol vs _ep single", &sl.out(), &se.out());
    println!("*** PASS *** MoE Q5k prefill EP (m-row slices 5 + 5 + 1): ids / weights equal, rows == m=1 _ep, sum == single card");
}

pub fn moe_ep_rows_m2() {
    let gpu = GpuDevice::init().expect("GPU init");
    let md = MoeModel::new(&gpu, Arm::Q5k, 0x4D3B_40);
    let mut rng = Rng::new(0x4D3B_41);
    let sh = ShHost::new(&mut rng);
    const M: usize = 2;
    let x = up(&gpu, &rng.normals(M * HIDDEN, 1.0));
    let run = |shd: &ShDev, s: &ScrM, base: usize, nl: usize, sffn: usize| {
        assert_eq!(md.q5k_call(shd, &x, s, 0, M, base, nl, sffn, Q5Call::Rows), 0, "rows_ep m=2 rc base {base}");
    };
    q5k_ep_case(&gpu, &md, &sh, &x, M, "Q5k rows_ep m=2", &run);
    let shf = ShDev::full(&gpu, &sh);
    let (se, sl) = (ScrM::new(&gpu, M), ScrM::new(&gpu, M));
    assert_eq!(md.q5k_call(&shf, &x, &se, 0, M, 0, NR, FFN, Q5Call::Rows), 0);
    assert_eq!(md.q5k_call(&shf, &x, &sl, 0, M, 0, NR, FFN, Q5Call::RowsLegacy), 0);
    assert_bits("Q5k rows m=2 legacy symbol vs _ep single", &sl.out(), &se.out());
    // Negative controls (no launch): m = 1 on the m-row entry, range past the router, empty range, shared ffn 384.
    let sn = ScrM::new(&gpu, M);
    assert_eq!(md.q5k_call(&shf, &x, &sn, 0, 1, 0, NR, FFN, Q5Call::Rows), -4, "rows_ep m=1 must be refused");
    assert_eq!(md.q5k_call(&shf, &x, &sn, 0, M, 129, 128, FFN, Q5Call::Rows), -4, "base 129 + 128 > 256");
    assert_eq!(md.q5k_call(&shf, &x, &sn, 0, M, 0, 0, FFN, Q5Call::Rows), -4, "n_local 0");
    assert_eq!(md.q5k_call(&shf, &x, &sn, 0, M, 0, NR, 384, Q5Call::Rows), -4, "shared_ffn 384");
    println!("*** PASS *** MoE Q5k rows_ep m=2 EP 2 x 128 + shared 256: rows == m=1 _ep, sum == single card, legacy == _ep");
}
