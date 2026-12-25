// Copyright (C) 2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0

//! ULT for WP-DK2KB (MiniCPM5 m=1 decode launch cuts round 2, kernel half B).
//!
//!   - K4 `laiath_rope_neox_mrope_qk_kvw` (element_wise.cpp): equals
//!     `laiath_rope_neox_mrope_qk` (n_tokens 1) then
//!     `laiath_kv_write_pos_bf16_paged_m_nsess` (n_sessions 1, m 1) on q, k
//!     and both pools; untouched pool bytes stay as they were.
//!   - K6 `laiath_esimd_gqa_attention_bf16_kv_decode_multiq_v2_lgrf_paged_gated`
//!     (sdp_decode_multiq_v2_lgrf.cpp): equals the ungated entry then
//!     `laiath_esimd_sigmoid_mul(gate, dst, dst)`.
//!
//! Every check is byte-for-byte. `dk2b_r2r_bitwise` runs each entry twice in
//! one process. Prints `dk2b_kvw_us` and `dk2b_gated_us` (informational).
//!
//! Run: cargo test -p laiath-kernels --release --features sycl \
//!        --test minicpm5_decode_fuse2b_ult -- dk2b_ --nocapture --test-threads=1

#![cfg(feature = "sycl")]
#![allow(clippy::too_many_arguments)]

use laiath_kernels::attention;
use laiath_kernels::elementwise_q4_0 as ew;
use laiath_kernels::gpu::{DeviceBuffer, GpuDevice};
use std::time::Instant;

const NQ: usize = 32;
const NK: usize = 2;
const HD: usize = 128;
const KV_STRIDE: usize = NK * HD;
const PAGE: usize = 64;
const THETA: f32 = 10000.0;

struct Lcg(u64);
impl Lcg {
    fn next_u64(&mut self) -> u64 {
        self.0 = self.0.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
        self.0
    }
    fn f(&mut self, lo: f32, hi: f32) -> f32 {
        let u = ((self.next_u64() >> 11) as f64) / ((1u64 << 53) as f64);
        lo + ((hi - lo) as f64 * u) as f32
    }
    fn vec(&mut self, n: usize, lo: f32, hi: f32) -> Vec<f32> {
        (0..n).map(|_| self.f(lo, hi)).collect()
    }
    fn u16s(&mut self, n: usize) -> Vec<u16> {
        (0..n).map(|_| (self.next_u64() >> 48) as u16).collect()
    }
    fn bf16_vec(&mut self, n: usize, lo: f32, hi: f32) -> Vec<u16> {
        (0..n).map(|_| half::bf16::from_f32(self.f(lo, hi)).to_bits()).collect()
    }
}

fn up<T: Copy>(gpu: &GpuDevice, h: &[T]) -> DeviceBuffer<T> {
    let d = gpu.alloc::<T>(h.len()).expect("alloc");
    d.copy_from_host(h).expect("h2d");
    d
}

fn down<T: Copy + Default>(d: &DeviceBuffer<T>, n: usize) -> Vec<T> {
    let mut h = vec![T::default(); n];
    d.copy_to_host(&mut h).expect("d2h");
    h
}

fn f32_mism(a: &[f32], b: &[f32]) -> usize {
    a.iter().zip(b).filter(|(x, y)| x.to_bits() != y.to_bits()).count()
}

fn u16_mism(a: &[u16], b: &[u16]) -> usize {
    a.iter().zip(b).filter(|(x, y)| x != y).count()
}

fn median_us<F: FnMut()>(gpu: &GpuDevice, mut f: F) -> f64 {
    const INNER: usize = 20;
    for _ in 0..10 { f(); }
    gpu.sync();
    let mut s: Vec<f64> = (0..50).map(|_| {
        let t = Instant::now();
        for _ in 0..INNER { f(); }
        gpu.sync();
        t.elapsed().as_secs_f64() * 1e6 / INNER as f64
    }).collect();
    s.sort_by(|a, b| a.partial_cmp(b).unwrap());
    s[25]
}

fn scramble(n: usize, seed: u64) -> Vec<i32> {
    let mut rng = Lcg(seed);
    let mut bt: Vec<i32> = (0..n as i32).collect();
    for i in (1..n).rev() {
        let j = (rng.next_u64() as usize) % (i + 1);
        bt.swap(i, j);
    }
    bt
}

// ---------------------------------------------------------------------------
// K4
// ---------------------------------------------------------------------------

/// One K4 setup: q/k/v inputs, rope positions, two identical poisoned pool
/// pairs, a device block table and the n=1 bundle `[k, v, bt, pos, nblk]`
/// (decode.rs `kv_write_bundle_n1` layout with one FA layer).
struct K4 {
    q: Vec<f32>,
    k: Vec<f32>,
    v: Vec<f32>,
    pool0: Vec<u16>,
    d_pos: DeviceBuffer<i32>,
    d_sec: DeviceBuffer<i32>,
    _d_bt: DeviceBuffer<i32>,
    d_v: DeviceBuffer<f32>,
    kp: [DeviceBuffer<u16>; 2],
    vp: [DeviceBuffer<u16>; 2],
    bundle: [DeviceBuffer<u64>; 2],
    pos: i64,
    nblk: usize,
    bt: Vec<i32>,
}

fn k4_setup(gpu: &GpuDevice, seed: u64, pos: i64, nblk: usize, n_rot: usize) -> K4 {
    let mut rng = Lcg(seed);
    let q = rng.vec(NQ * HD, -2.0, 2.0);
    let k = rng.vec(NK * HD, -2.0, 2.0);
    let v = rng.vec(KV_STRIDE, -3.0, 3.0);
    let pool0 = rng.u16s(nblk * PAGE * KV_STRIDE);
    let bt = scramble(nblk, seed ^ 0xDEAD_BEEF);
    let p = pos.max(0) as i32;
    let sec = [(n_rot / 2) as i32, 0, 0];
    let d_bt = up(gpu, &bt);
    let kp = [up(gpu, &pool0), up(gpu, &pool0)];
    let vp = [up(gpu, &pool0), up(gpu, &pool0)];
    let mk = |i: usize| up(gpu, &[kp[i].as_ptr() as u64, vp[i].as_ptr() as u64, d_bt.as_ptr() as u64, pos as u64, nblk as u64]);
    let bundle = [mk(0), mk(1)];
    K4 {
        d_pos: up(gpu, &[p, p, p]),
        d_sec: up(gpu, &sec),
        d_v: up(gpu, &v),
        q, k, v, pool0, _d_bt: d_bt, kp, vp, bundle, pos, nblk, bt,
    }
}

/// Old sequence on pool set 0: `_qk` (n_tokens 1) then nsess (n 1, m 1).
fn k4_old(s: &K4, dq: &DeviceBuffer<f32>, dk: &DeviceBuffer<f32>, n_rot: usize) {
    let b = s.bundle[0].as_ptr();
    unsafe {
        assert_eq!(ew::laiath_rope_neox_mrope_qk(dq.as_mut_ptr(), dk.as_mut_ptr(), s.d_pos.as_ptr(), s.d_sec.as_ptr(),
            1, NQ as i32, NK as i32, HD as i32, n_rot as i32, THETA), 0);
        assert_eq!(ew::laiath_kv_write_pos_bf16_paged_m_nsess(b, b.add(1), b.add(2), b.add(3), b.add(4),
            1, PAGE as i32, KV_STRIDE as i32, 1, dk.as_ptr(), s.d_v.as_ptr()), 0);
    }
}

/// Fused K4 on pool set 1.
fn k4_new(s: &K4, dq: &DeviceBuffer<f32>, dk: &DeviceBuffer<f32>, n_rot: usize) -> i32 {
    let b = s.bundle[1].as_ptr();
    unsafe {
        ew::laiath_rope_neox_mrope_qk_kvw(dq.as_mut_ptr(), dk.as_mut_ptr(), s.d_v.as_ptr(), s.d_pos.as_ptr(), s.d_sec.as_ptr(),
            NQ as i32, NK as i32, HD as i32, n_rot as i32, THETA,
            b, b.add(1), b.add(2), b.add(3), b.add(4), PAGE as i32, KV_STRIDE as i32)
    }
}

/// Pool row the write lands in, or None when the nsess kernel skips it.
fn k4_row(s: &K4) -> Option<usize> {
    if s.pos < 0 { return None; }
    let page = s.pos as usize / PAGE;
    if page >= s.nblk { return None; }
    Some(s.bt[page] as usize * PAGE + s.pos as usize % PAGE)
}

/// Mismatches of `pool` against the initial bytes outside `row`.
fn untouched_mism(pool: &[u16], pool0: &[u16], row: Option<usize>) -> usize {
    pool.iter().zip(pool0).enumerate().filter(|(i, (a, b))| {
        let r = i / KV_STRIDE;
        Some(r) != row && a != b
    }).count()
}

#[laiath_test_macros::laiath_test(
    wl="ALL", suite="CI,Nightly", tier="T2", status="active", needs_gpu="inference",
    model="model-agnostic", feature="M3-batching", exe="none", api="none",
    judgment="deterministic-assert",
)]
#[test]
fn dk2b_rope_kvw_bitwise() {
    let gpu = GpuDevice::init().expect("GPU init");
    // (pos, nblk, n_rot): pos 0; pos 8191 (last slot of page 127); the page
    // boundary 63 | 64; a skipped row (page == nblk) and pos < 0; n_rot 64
    // (pass-through dims, two-call fallback inside the entry).
    let cases: &[(i64, usize, usize)] = &[
        (0, 130, 128), (8191, 130, 128), (63, 130, 128), (64, 130, 128),
        (130 * PAGE as i64, 130, 128), (-1, 130, 128), (8191, 130, 64),
    ];
    for (ci, &(pos, nblk, n_rot)) in cases.iter().enumerate() {
        let s = k4_setup(&gpu, 0xD2B0 + ci as u64, pos, nblk, n_rot);
        let (dq_o, dk_o) = (up(&gpu, &s.q), up(&gpu, &s.k));
        let (dq_n, dk_n) = (up(&gpu, &s.q), up(&gpu, &s.k));
        k4_old(&s, &dq_o, &dk_o, n_rot);
        assert_eq!(k4_new(&s, &dq_n, &dk_n, n_rot), 0);
        gpu.sync();
        let n = s.pool0.len();
        let (qo, qn) = (down(&dq_o, s.q.len()), down(&dq_n, s.q.len()));
        let (ko, kn) = (down(&dk_o, s.k.len()), down(&dk_n, s.k.len()));
        let (kpo, kpn) = (down(&s.kp[0], n), down(&s.kp[1], n));
        let (vpo, vpn) = (down(&s.vp[0], n), down(&s.vp[1], n));
        let row = k4_row(&s);
        let mq = f32_mism(&qo, &qn);
        let mk = f32_mism(&ko, &kn);
        let mkp = u16_mism(&kpo, &kpn);
        let mvp = u16_mism(&vpo, &vpn);
        let ut = untouched_mism(&kpn, &s.pool0, row) + untouched_mism(&vpn, &s.pool0, row);
        // The row the write targets must actually change (v is not the poison).
        let row_changed = row.map(|r| {
            let span = r * KV_STRIDE..(r + 1) * KV_STRIDE;
            u16_mism(&vpn[span.clone()], &s.pool0[span.clone()]) > 0 && u16_mism(&kpn[span.clone()], &s.pool0[span]) > 0
        });
        // Old q must differ from the input (rope ran) unless pos 0.
        let roped = f32_mism(&qo, &s.q);
        println!("dk2b_kvw pos={pos} nblk={nblk} n_rot={n_rot} row={row:?}: mism q={mq} k={mk} kpool={mkp} vpool={mvp} untouched={ut} row_changed={row_changed:?} roped_q={roped}");
        assert_eq!(mq + mk + mkp + mvp, 0, "K4 differs from _qk + nsess (pos={pos})");
        assert_eq!(ut, 0, "K4 changed pool bytes outside the target row (pos={pos})");
        if let Some(c) = row_changed { assert!(c, "K4 target row unchanged (pos={pos})"); }
        if pos > 0 { assert!(roped > 0, "rope did not change q (pos={pos})"); }
        let _ = &s.v;
    }

    // Rejects (-4) before any launch.
    let s = k4_setup(&gpu, 0xD2BF, 5, 4, 128);
    let (dq, dk) = (up(&gpu, &s.q), up(&gpu, &s.k));
    let b = s.bundle[1].as_ptr();
    let call = |v: *const f32, sec: *const i32, nr: i32, page: i32, stride: i32, bb: *const u64| unsafe {
        ew::laiath_rope_neox_mrope_qk_kvw(dq.as_mut_ptr(), dk.as_mut_ptr(), v, s.d_pos.as_ptr(), sec,
            NQ as i32, NK as i32, HD as i32, nr, THETA, bb, b.add(1), b.add(2), b.add(3), b.add(4), page, stride)
    };
    let (v, sec) = (s.d_v.as_ptr(), s.d_sec.as_ptr());
    let rej = [
        call(std::ptr::null(), sec, 128, PAGE as i32, KV_STRIDE as i32, b),
        call(v, std::ptr::null(), 128, PAGE as i32, KV_STRIDE as i32, b),
        call(v, sec, 127, PAGE as i32, KV_STRIDE as i32, b),
        call(v, sec, 256, PAGE as i32, KV_STRIDE as i32, b),
        call(v, sec, 128, 0, KV_STRIDE as i32, b),
        call(v, sec, 128, PAGE as i32, KV_STRIDE as i32 + 1, b),
        call(v, sec, 128, PAGE as i32, KV_STRIDE as i32, std::ptr::null()),
    ];
    println!("dk2b_kvw rejects={rej:?}");
    assert!(rej.iter().all(|&r| r == -4), "K4 rejects: {rej:?}");
    // Positive control: the same arguments with valid values are accepted.
    assert_eq!(call(v, sec, 128, PAGE as i32, KV_STRIDE as i32, b), 0);
    gpu.sync();

    // Timing (informational): fused vs back to back, and _qk alone.
    let s = k4_setup(&gpu, 0xD2BE, 8191, 130, 128);
    let (dq, dk) = (up(&gpu, &s.q), up(&gpu, &s.k));
    let us_two = median_us(&gpu, || k4_old(&s, &dq, &dk, 128));
    let us_fused = median_us(&gpu, || { k4_new(&s, &dq, &dk, 128); });
    let us_qk = median_us(&gpu, || unsafe {
        ew::laiath_rope_neox_mrope_qk(dq.as_mut_ptr(), dk.as_mut_ptr(), s.d_pos.as_ptr(), s.d_sec.as_ptr(),
            1, NQ as i32, NK as i32, HD as i32, 128, THETA);
    });
    println!("dk2b_kvw_us fused={us_fused:.1} two={us_two:.1} qk_alone={us_qk:.1}");
}

// ---------------------------------------------------------------------------
// K6
// ---------------------------------------------------------------------------

struct K6 {
    d_q: DeviceBuffer<f32>,
    d_k: DeviceBuffer<u16>,
    d_v: DeviceBuffer<u16>,
    d_bt: DeviceBuffer<i32>,
    d_gate: DeviceBuffer<f32>,
    pool_pos: usize,
    seq_q: usize,
    pos_start: i32,
    qhpt: i32,
    cs: i32,
}

fn cs_for(attend: i32) -> i32 {
    if attend <= 4096 { 128 } else if attend <= 8192 { 256 } else if attend <= 24000 { 512 } else { 1024 }
}

fn k6_setup(gpu: &GpuDevice, seed: u64, pool_pos: usize, seq_q: usize, attend: i32) -> K6 {
    let mut rng = Lcg(seed);
    let n = seq_q * NQ * HD;
    let q = rng.vec(n, -0.5, 0.5);
    let k = rng.bf16_vec(pool_pos * KV_STRIDE, -0.5, 0.5);
    let v = rng.bf16_vec(pool_pos * KV_STRIDE, -1.0, 1.0);
    let mut gate = rng.vec(n, -6.0, 6.0);
    // Large +/- gates (sigmoid saturates to exactly 0 / 1, exp overflows).
    let big = [30.0f32, -30.0, 88.0, -88.0, 100.0, -100.0, 1e4, -1e4, 0.0, -0.0];
    for (i, g) in gate.iter_mut().enumerate() {
        if i % 97 < big.len() { *g = big[i % 97]; }
    }
    let bt = scramble(pool_pos / PAGE, seed ^ 0xBEEF);
    let qhpt = match seq_q { 1 => 2, 2 => 4, 3 => 6, _ => 4 };
    K6 {
        d_q: up(gpu, &q), d_k: up(gpu, &k), d_v: up(gpu, &v), d_bt: up(gpu, &bt), d_gate: up(gpu, &gate),
        pool_pos, seq_q, pos_start: attend - seq_q as i32, qhpt, cs: cs_for(attend),
    }
}

struct Parts { o: DeviceBuffer<f32>, m: DeviceBuffer<f32>, l: DeviceBuffer<f32>, dst: DeviceBuffer<f32> }

fn parts(gpu: &GpuDevice, s: &K6) -> Parts {
    let chunk_num = ((s.pos_start + s.seq_q as i32 + s.cs - 1) / s.cs) as usize;
    Parts {
        o: gpu.alloc::<f32>(chunk_num * s.seq_q * NQ * HD).unwrap(),
        m: gpu.alloc::<f32>(chunk_num * s.seq_q * NQ).unwrap(),
        l: gpu.alloc::<f32>(chunk_num * s.seq_q * NQ).unwrap(),
        dst: gpu.alloc::<f32>(s.seq_q * NQ * HD).unwrap(),
    }
}

fn k6_old(s: &K6, p: &Parts) {
    let n = (s.seq_q * NQ * HD) as i32;
    unsafe {
        assert_eq!(attention::laiath_esimd_gqa_attention_bf16_kv_decode_multiq_v2_lgrf_paged(
            s.d_q.as_ptr(), p.dst.as_mut_ptr(), p.o.as_mut_ptr(), p.m.as_mut_ptr(), p.l.as_mut_ptr(),
            s.seq_q as i32, s.pool_pos as i32, NQ as i32, NK as i32, HD as i32, 1.0 / (HD as f32).sqrt(),
            s.pos_start, s.qhpt, s.cs, s.cs, s.d_k.as_ptr(), s.d_v.as_ptr(), s.d_bt.as_ptr(), PAGE as i32, 0, 0), 0);
        assert_eq!(ew::laiath_esimd_sigmoid_mul(s.d_gate.as_ptr(), p.dst.as_ptr(), p.dst.as_mut_ptr(), n), 0);
    }
}

fn k6_new(s: &K6, p: &Parts) -> i32 {
    unsafe {
        attention::laiath_esimd_gqa_attention_bf16_kv_decode_multiq_v2_lgrf_paged_gated(
            s.d_q.as_ptr(), p.dst.as_mut_ptr(), p.o.as_mut_ptr(), p.m.as_mut_ptr(), p.l.as_mut_ptr(),
            s.seq_q as i32, s.pool_pos as i32, NQ as i32, NK as i32, HD as i32, 1.0 / (HD as f32).sqrt(),
            s.pos_start, s.qhpt, s.cs, s.cs, s.d_k.as_ptr(), s.d_v.as_ptr(), s.d_bt.as_ptr(), PAGE as i32, 0, 0,
            s.d_gate.as_ptr())
    }
}

#[laiath_test_macros::laiath_test(
    wl="ALL", suite="CI,Nightly", tier="T2", status="active", needs_gpu="inference",
    model="model-agnostic", feature="M3-batching", exe="none", api="none",
    judgment="deterministic-assert",
)]
#[test]
fn dk2b_phase2_gated_bitwise() {
    let gpu = GpuDevice::init().expect("GPU init");
    // (pool_pos = seq_k, seq_q, attend_len)
    let cases: &[(usize, usize, i32)] = &[
        (8192, 1, 8192), (8192, 1, 1000), (8192, 2, 8192), (8192, 4, 5000), (8192, 1, 1),
    ];
    for (ci, &(pool_pos, seq_q, attend)) in cases.iter().enumerate() {
        let s = k6_setup(&gpu, 0xD2B6 + ci as u64, pool_pos, seq_q, attend);
        let (po, pn) = (parts(&gpu, &s), parts(&gpu, &s));
        k6_old(&s, &po);
        assert_eq!(k6_new(&s, &pn), 0);
        gpu.sync();
        let n = seq_q * NQ * HD;
        let (o, g) = (down(&po.dst, n), down(&pn.dst, n));
        let m = f32_mism(&o, &g);
        let zeros = o.iter().filter(|x| **x == 0.0).count();
        let nonfinite = o.iter().filter(|x| !x.is_finite()).count();
        println!("dk2b_gated seq_k={pool_pos} seq_q={seq_q} attend={attend} cs={}: mism={m}/{n} zeros_old={zeros} nonfinite_old={nonfinite}", s.cs);
        assert_eq!(nonfinite, 0);
        assert_eq!(m, 0, "K6 gated differs from ungated + sigmoid_mul (seq_q={seq_q} attend={attend})");
    }
    // Rejects: head_dim != 128 and a null gate return 1 before any launch.
    let s = k6_setup(&gpu, 0xD2BA, 1024, 1, 512);
    let p = parts(&gpu, &s);
    let rej = unsafe {
        [
            attention::laiath_esimd_gqa_attention_bf16_kv_decode_multiq_v2_lgrf_paged_gated(
                s.d_q.as_ptr(), p.dst.as_mut_ptr(), p.o.as_mut_ptr(), p.m.as_mut_ptr(), p.l.as_mut_ptr(),
                1, 1024, 16, 2, 256, 0.0625, 511, 2, 128, 128, s.d_k.as_ptr(), s.d_v.as_ptr(), s.d_bt.as_ptr(), PAGE as i32, 0, 0,
                s.d_gate.as_ptr()),
            attention::laiath_esimd_gqa_attention_bf16_kv_decode_multiq_v2_lgrf_paged_gated(
                s.d_q.as_ptr(), p.dst.as_mut_ptr(), p.o.as_mut_ptr(), p.m.as_mut_ptr(), p.l.as_mut_ptr(),
                1, 1024, NQ as i32, NK as i32, HD as i32, 0.088, 511, 2, 128, 128, s.d_k.as_ptr(), s.d_v.as_ptr(), s.d_bt.as_ptr(), PAGE as i32, 0, 0,
                std::ptr::null()),
        ]
    };
    println!("dk2b_gated rejects={rej:?}");
    assert_eq!(rej, [1, 1]);
    assert_eq!(k6_new(&s, &p), 0, "positive control");
    gpu.sync();

    // Timing (informational) at seq_k 8192, seq_q 1.
    let s = k6_setup(&gpu, 0xD2BB, 8192, 1, 8192);
    let p = parts(&gpu, &s);
    let us_two = median_us(&gpu, || k6_old(&s, &p));
    let us_gated = median_us(&gpu, || { k6_new(&s, &p); });
    println!("dk2b_gated_us gated={us_gated:.1} two={us_two:.1}");
}

#[laiath_test_macros::laiath_test(
    wl="ALL", suite="CI,Nightly", tier="T2", status="active", needs_gpu="inference",
    model="model-agnostic", feature="M3-batching", exe="none", api="none",
    judgment="deterministic-assert",
)]
#[test]
fn dk2b_r2r_bitwise() {
    let gpu = GpuDevice::init().expect("GPU init");
    // K4: two runs from identical inputs into fresh pools.
    let mut outs = Vec::new();
    for _ in 0..2 {
        let s = k4_setup(&gpu, 0xD2B9, 8191, 130, 128);
        let (dq, dk) = (up(&gpu, &s.q), up(&gpu, &s.k));
        assert_eq!(k4_new(&s, &dq, &dk, 128), 0);
        gpu.sync();
        let n = s.pool0.len();
        outs.push((down(&dq, s.q.len()), down(&dk, s.k.len()), down(&s.kp[1], n), down(&s.vp[1], n)));
    }
    let m4 = f32_mism(&outs[0].0, &outs[1].0) + f32_mism(&outs[0].1, &outs[1].1)
        + u16_mism(&outs[0].2, &outs[1].2) + u16_mism(&outs[0].3, &outs[1].3);
    // K6: two runs on the same inputs.
    let s = k6_setup(&gpu, 0xD2B8, 8192, 1, 8192);
    let mut g = Vec::new();
    for _ in 0..2 {
        let p = parts(&gpu, &s);
        assert_eq!(k6_new(&s, &p), 0);
        gpu.sync();
        g.push(down(&p.dst, NQ * HD));
    }
    let m6 = f32_mism(&g[0], &g[1]);
    println!("dk2b_r2r mism kvw={m4} gated={m6}");
    assert_eq!(m4 + m6, 0, "run-to-run divergence");
}

#[cfg(test)]
mod __laiath_dump {
    laiath_test_meta::dump_meta_test!();
}
