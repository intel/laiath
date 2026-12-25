// Copyright (C) 2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0

//! R2R batch-invariance fix — U4: the decode-order m-row
//! ops are bit-equal, row by row, to their 1-row (seq=1 decode) kernels on edge
//! shapes the e2e probe never reaches (tails, ladder rungs, cs buckets, m > 16).
//! Synthetic weights, `to_bits` equality, no tolerance; every output is
//! pre-filled with a NaN sentinel so a row no kernel writes fails the compare.
//!
//!   1. Q8_0 `_bf16in_decode_order_m` / `_bf16io_decode_order_m` vs `_soa_bf16in`
//!      / `_soa_bf16io` per row, m in {1,2,5,16,17}, ncols in {256..4096},
//!      nrows = 4k+3. `LAIATH_DECODE_ORDER_Q8_WR` is read once per process in
//!      the kernel library: the `=0` form runs in ONE child process of this same
//!      test binary (`--exact`, guard env `R2R_ROWPARITY_CHILD=1`; the child
//!      never spawns, so the spawn count is exactly 1).
//!   2. `..._decode_v2_lgrf_paged_nsess` vs the 1-session `..._multiq_v2_lgrf_paged`
//!      (seq_q=1, qhpt 2, sp_blk=cs) for attend lengths hitting cs 128/256/512/
//!      1024/2048 in one batch, 16/2 and 24/4, random block tables.
//!   3. `laiath_top_k_softmax_decode_order_m` vs `laiath_top_k_softmax` (n=256 k=8,
//!      ties included).
//!   4. `laiath_moe_fused_decode_order_m` vs `laiath_moe_fused` (bf16 I/O) per
//!      token (Q4_K gate/up, Q5_K and Q6_K down, Q8_0 shexp; hidden 2048, inter
//!      512, 256 experts top-8, m in {2,3,16}).
//!
//! Run:
//! ```cmd
//! cd laiath && cargo test -p laiath-kernels --features sycl --release \
//!   --test decode_order_m_rowparity_ult -- --test-threads=1 --nocapture
//! ```

#![cfg(feature = "sycl")]
#![allow(clippy::too_many_arguments)]

use laiath_kernels::gpu::{DeviceBuffer, GpuDevice};
use laiath_kernels::{attention, dequant, elementwise_q4_0 as ew};

struct XorShift(u64);
impl XorShift {
    fn next(&mut self) -> u64 {
        let mut x = self.0;
        x ^= x << 13;
        x ^= x >> 7;
        x ^= x << 17;
        self.0 = x;
        x
    }
    fn unit(&mut self) -> f32 {
        (self.next() >> 40) as f32 / (1u64 << 24) as f32
    }
    /// bf16 bits of a value in about [-0.25, 0.25).
    fn bf16(&mut self) -> u16 {
        half::bf16::from_f32((self.unit() - 0.5) * 0.5).to_bits()
    }
    fn f32(&mut self) -> f32 {
        (self.unit() - 0.5) * 2.0
    }
}

fn rand_bytes(n: usize, rng: &mut XorShift) -> Vec<u8> {
    let mut v = Vec::with_capacity(n + 8);
    while v.len() < n {
        v.extend_from_slice(&rng.next().to_le_bytes());
    }
    v.truncate(n);
    v
}

/// n fp16 bit patterns of small positive scales (never NaN/Inf).
fn f16_plane(n: usize, rng: &mut XorShift) -> Vec<u16> {
    (0..n).map(|_| half::f16::from_f32(0.002 + 0.01 * rng.unit()).to_bits()).collect()
}

fn up<T: Copy>(gpu: &GpuDevice, h: &[T]) -> DeviceBuffer<T> {
    let d = gpu.alloc::<T>(h.len()).expect("alloc");
    d.copy_from_host(h).expect("h2d");
    d
}

fn nan_f32(gpu: &GpuDevice, n: usize) -> DeviceBuffer<f32> {
    up(gpu, &vec![f32::NAN; n])
}

fn nan_u16(gpu: &GpuDevice, n: usize) -> DeviceBuffer<u16> {
    up(gpu, &vec![0x7FC0u16; n])
}

fn host_f32(d: &DeviceBuffer<f32>, n: usize) -> Vec<f32> {
    let mut h = vec![0f32; n];
    d.copy_to_host(&mut h).unwrap();
    h
}

fn host_u16(d: &DeviceBuffer<u16>, n: usize) -> Vec<u16> {
    let mut h = vec![0u16; n];
    d.copy_to_host(&mut h).unwrap();
    h
}

// ---------------------------------------------------------------------------
// 1. Q8_0 GEMV
// ---------------------------------------------------------------------------

fn q8_rowparity() {
    let gpu = GpuDevice::init().expect("GPU init");
    let wr = std::env::var("LAIATH_DECODE_ORDER_Q8_WR").unwrap_or_else(|_| "<unset>".into());
    let mut rng = XorShift(0x5EED_0008_0000_0001);
    let mut checked = 0usize;
    for &ncols in &[256usize, 512, 1024, 2048, 4096] {
        for &nrows in &[7usize, 403, 2051] {
            let nb = nrows * (ncols / 32);
            let scales = f16_plane(nb, &mut rng);
            let values = rand_bytes(nb * 32, &mut rng);
            let d_sc = up(&gpu, &scales);
            let d_val = up(&gpu, &values);
            for &m in &[1usize, 2, 5, 16, 17, 33, 129] { // t215: 33, 129 = multi-chunk one launch, no 128 bound
                let inp: Vec<u16> = (0..m * ncols).map(|_| rng.bf16()).collect();
                let d_in = up(&gpu, &inp);
                // bf16in -> f32
                let d_out = nan_f32(&gpu, m * nrows);
                let rc = unsafe {
                    dequant::laiath_esimd_dequant_matvec_q8_0_soa_bf16in_decode_order_m(
                        d_sc.as_ptr() as *const u8, d_val.as_ptr(), d_in.as_ptr(), d_out.as_mut_ptr(),
                        nrows as i32, ncols as i32, m as i32)
                };
                assert_eq!(rc, 0, "bf16in decode_order_m rc={rc} m={m} nrows={nrows} ncols={ncols}");
                gpu.sync();
                let got = host_f32(&d_out, m * nrows);
                for r in 0..m {
                    let d_ref = nan_f32(&gpu, nrows);
                    let rc = unsafe {
                        dequant::laiath_esimd_dequant_matvec_q8_0_soa_bf16in(
                            d_sc.as_ptr() as *const u8, d_val.as_ptr(),
                            d_in.as_ptr().add(r * ncols), d_ref.as_mut_ptr(),
                            nrows as i32, ncols as i32)
                    };
                    assert_eq!(rc, 0, "1-row bf16in rc={rc}");
                    gpu.sync();
                    let want = host_f32(&d_ref, nrows);
                    let n_diff = (0..nrows).filter(|&i| got[r * nrows + i].to_bits() != want[i].to_bits()).count();
                    assert_eq!(n_diff, 0,
                        "Q8_WR={wr} bf16in row {r}/{m} nrows={nrows} ncols={ncols}: {n_diff} elements differ from the 1-row kernel");
                    checked += 1;
                }
                // bf16io -> bf16
                let d_outb = nan_u16(&gpu, m * nrows);
                let rc = unsafe {
                    dequant::laiath_esimd_dequant_matvec_q8_0_soa_bf16io_decode_order_m(
                        d_sc.as_ptr() as *const u8, d_val.as_ptr(), d_in.as_ptr(), d_outb.as_mut_ptr(),
                        nrows as i32, ncols as i32, m as i32)
                };
                assert_eq!(rc, 0, "bf16io decode_order_m rc={rc} m={m} nrows={nrows} ncols={ncols}");
                gpu.sync();
                let gotb = host_u16(&d_outb, m * nrows);
                for r in 0..m {
                    let d_ref = nan_u16(&gpu, nrows);
                    let rc = unsafe {
                        dequant::laiath_esimd_dequant_matvec_q8_0_soa_bf16io(
                            d_sc.as_ptr() as *const u8, d_val.as_ptr(),
                            d_in.as_ptr().add(r * ncols), d_ref.as_mut_ptr(),
                            nrows as i32, ncols as i32)
                    };
                    assert_eq!(rc, 0, "1-row bf16io rc={rc}");
                    gpu.sync();
                    let want = host_u16(&d_ref, nrows);
                    let n_diff = (0..nrows).filter(|&i| gotb[r * nrows + i] != want[i]).count();
                    assert_eq!(n_diff, 0,
                        "Q8_WR={wr} bf16io row {r}/{m} nrows={nrows} ncols={ncols}: {n_diff} elements differ from the 1-row kernel");
                    checked += 1;
                }
            }
        }
    }
    println!("  Q8_0 decode-order m-row (Q8_WR={wr}): {checked} row compares bit-equal");
}

#[laiath_test_macros::laiath_test(
    wl="ALL", suite="none", tier="T2", status="active", needs_gpu="inference",
    model="model-agnostic", feature="M3-batching", exe="none", api="none",
    judgment="deterministic-assert",
)]
#[test]
fn decode_order_q8_rowparity_default_wr() {
    // Default form (LAIATH_DECODE_ORDER_Q8_WR unset: weight-reuse on). When a caller
    // exports the variable the compare simply runs in that form.
    q8_rowparity();
}

#[laiath_test_macros::laiath_test(
    wl="ALL", suite="none", tier="T2", status="active", needs_gpu="inference",
    model="model-agnostic", feature="M3-batching", exe="none", api="none",
    judgment="deterministic-assert",
)]
#[test]
fn decode_order_q8_rowparity_wr_off() {
    // The `=0` form needs its own process (env read once). Parent: spawn exactly
    // one child of this binary for this one test; child (guard env set): compare.
    if std::env::var("R2R_ROWPARITY_CHILD").ok().as_deref() == Some("1") {
        assert_eq!(std::env::var("LAIATH_DECODE_ORDER_Q8_WR").ok().as_deref(), Some("0"));
        q8_rowparity();
        return;
    }
    let exe = std::env::current_exe().expect("current_exe");
    let out = std::process::Command::new(exe)
        .args(["--exact", "decode_order_q8_rowparity_wr_off", "--test-threads=1", "--nocapture"])
        .env("LAIATH_DECODE_ORDER_Q8_WR", "0")
        .env("R2R_ROWPARITY_CHILD", "1")
        .output()
        .expect("spawn child");
    let text = format!("{}{}", String::from_utf8_lossy(&out.stdout), String::from_utf8_lossy(&out.stderr));
    println!("{text}");
    assert!(out.status.success(), "Q8_WR=0 child failed: {:?}", out.status);
    assert!(text.contains("Q8_WR=0): "), "child did not run the Q8_WR=0 compare");
}

// ---------------------------------------------------------------------------
// 2. N-session v2_lgrf SDP vs 1-session multiq
// ---------------------------------------------------------------------------

const HEAD_DIM: usize = 256;
const PAGE_SIZE: usize = 64;

fn v2_cs(attend_len: i32, n_heads: usize, n_kv: usize) -> i32 {
    // Copy of `v2_lgrf_decode_cs` (attention_qwen.rs).
    let cs_max = if n_heads == 24 && n_kv == 4 { 4096 } else { 2048 };
    if attend_len <= 4096 { 128 }
    else if attend_len <= 8192 { 256 }
    else if attend_len <= 24000 { 512 }
    else if attend_len <= 48000 { 1024 }
    else if attend_len <= 131072 { 2048 }
    else { cs_max }
}

struct Sess {
    attend_len: i32,
    d_k: DeviceBuffer<u16>,
    d_v: DeviceBuffer<u16>,
    d_bt: DeviceBuffer<i32>,
}

fn make_sess(gpu: &GpuDevice, attend_len: i32, n_kv: usize, seed: u64) -> Sess {
    let n_blocks = (attend_len as usize).div_ceil(PAGE_SIZE) + 1;
    let elems = n_blocks * PAGE_SIZE * n_kv * HEAD_DIM;
    let mut rng = XorShift(seed | 1);
    let k: Vec<u16> = (0..elems).map(|_| rng.bf16()).collect();
    let v: Vec<u16> = (0..elems).map(|_| rng.bf16()).collect();
    let mut bt: Vec<i32> = (0..n_blocks as i32).collect();
    for i in (1..n_blocks).rev() {
        let j = (rng.next() as usize) % (i + 1);
        bt.swap(i, j);
    }
    Sess { attend_len, d_k: up(gpu, &k), d_v: up(gpu, &v), d_bt: up(gpu, &bt) }
}

fn sdp_rowparity(n_heads: usize, n_kv: usize, lens: &[i32]) {
    let gpu = GpuDevice::init().expect("GPU init");
    let row = n_heads * HEAD_DIM;
    let n = lens.len();
    let scale = 1.0 / (HEAD_DIM as f32).sqrt();
    let stride = 256 * 4 * n_heads; // MAX_CHUNK_TOTAL * CASCADE_VERIFY_M * n_heads
    let sess: Vec<Sess> = lens.iter().enumerate()
        .map(|(i, &l)| make_sess(&gpu, l, n_kv, 0x9E37_79B9_7F4A_7C15 ^ ((i as u64 + 1) << 20) ^ l as u64))
        .collect();
    let mut rng = XorShift(0xC0FF_EE00_1234_5678 ^ n_heads as u64);
    let q_all: Vec<f32> = (0..n * row).map(|_| rng.f32()).collect();

    // 1-session reference per session.
    let mut want: Vec<Vec<f32>> = Vec::new();
    let mut cs_v: Vec<i32> = Vec::new();
    let mut max_chunk = 0i32;
    for (i, s) in sess.iter().enumerate() {
        let cs = v2_cs(s.attend_len, n_heads, n_kv);
        let chunks = (s.attend_len + cs - 1) / cs;
        assert!(chunks <= 64, "length {} not Tier 0 (chunks={chunks})", s.attend_len);
        max_chunk = max_chunk.max(chunks);
        cs_v.push(cs);
        let d_q = up(&gpu, &q_all[i * row..(i + 1) * row]);
        let d_out = nan_f32(&gpu, row);
        let parts = 64 * n_heads;
        let d_po = gpu.alloc::<f32>(parts * HEAD_DIM).unwrap();
        let d_pm = gpu.alloc::<f32>(parts).unwrap();
        let d_pl = gpu.alloc::<f32>(parts).unwrap();
        let rc = unsafe {
            attention::laiath_esimd_gqa_attention_bf16_kv_decode_multiq_v2_lgrf_paged(
                d_q.as_ptr(), d_out.as_mut_ptr(),
                d_po.as_mut_ptr(), d_pm.as_mut_ptr(), d_pl.as_mut_ptr(),
                1, s.attend_len, n_heads as i32, n_kv as i32, HEAD_DIM as i32, scale, s.attend_len - 1,
                2, cs, cs,
                s.d_k.as_ptr(), s.d_v.as_ptr(), s.d_bt.as_ptr(), PAGE_SIZE as i32, 0, 0)
        };
        assert_eq!(rc, 0, "1-session rc={rc} attend_len={} cs={cs}", s.attend_len);
        gpu.sync();
        let h = host_f32(&d_out, row);
        assert!(h.iter().all(|x| x.is_finite()), "1-session row {i} not finite");
        want.push(h);
    }
    let want_cs: Vec<i32> = cs_v.clone();
    for (&l, &c) in lens.iter().zip(&want_cs) {
        println!("  {n_heads}/{n_kv} attend_len={l} cs={c}");
    }

    // One batch, in the given order and reversed.
    for order in [(0..n).collect::<Vec<_>>(), (0..n).rev().collect::<Vec<_>>()] {
        let (mut kp, mut vp, mut btp, mut att, mut cs) = (vec![], vec![], vec![], vec![], vec![]);
        let mut q = Vec::new();
        for &i in &order {
            q.extend_from_slice(&q_all[i * row..(i + 1) * row]);
            kp.push(sess[i].d_k.as_ptr() as u64);
            vp.push(sess[i].d_v.as_ptr() as u64);
            btp.push(sess[i].d_bt.as_ptr() as u64);
            att.push(sess[i].attend_len);
            cs.push(cs_v[i]);
        }
        let d_q = up(&gpu, &q);
        let d_out = nan_f32(&gpu, n * row);
        let d_po = nan_f32(&gpu, n * stride * HEAD_DIM);
        let d_pm = nan_f32(&gpu, n * stride);
        let d_pl = nan_f32(&gpu, n * stride);
        let d_kp = up(&gpu, &kp);
        let d_vp = up(&gpu, &vp);
        let d_btp = up(&gpu, &btp);
        let d_att = up(&gpu, &att);
        let d_cs = up(&gpu, &cs);
        let rc = unsafe {
            attention::laiath_esimd_gqa_attention_bf16_kv_decode_v2_lgrf_paged_nsess(
                d_q.as_ptr(), d_out.as_mut_ptr(),
                d_po.as_mut_ptr(), d_pm.as_mut_ptr(), d_pl.as_mut_ptr(), stride as i32,
                n as i32, n_heads as i32, n_kv as i32, HEAD_DIM as i32, scale, 2, max_chunk,
                d_kp.as_ptr() as *const *const u16, d_vp.as_ptr() as *const *const u16,
                d_btp.as_ptr() as *const *const i32, d_att.as_ptr(), d_cs.as_ptr(), PAGE_SIZE as i32)
        };
        assert_eq!(rc, 0, "nsess rc={rc}");
        gpu.sync();
        let got = host_f32(&d_out, n * row);
        for (slot, &i) in order.iter().enumerate() {
            let n_diff = (0..row).filter(|&e| got[slot * row + e].to_bits() != want[i][e].to_bits()).count();
            assert_eq!(n_diff, 0,
                "{n_heads}/{n_kv} order {order:?} slot {slot} (attend_len {}, cs {}): {n_diff}/{row} elements differ from the 1-session kernel",
                sess[i].attend_len, cs_v[i]);
        }
        println!("  {n_heads}/{n_kv} order {order:?}: all rows bit-equal to the 1-session kernel");
    }
}

#[laiath_test_macros::laiath_test(
    wl="ALL", suite="none", tier="T2", status="active", needs_gpu="inference",
    model="model-agnostic", feature="M3-batching", exe="none", api="none",
    judgment="deterministic-assert",
)]
#[test]
fn decode_order_sdp_nsess_cs_buckets_16_2() {
    // cs 128 (200), 256 (5000), 512 (10000), 1024 (30000), 2048 (70000).
    sdp_rowparity(16, 2, &[200, 5000, 10000, 30000, 70000]);
}

#[laiath_test_macros::laiath_test(
    wl="ALL", suite="none", tier="T2", status="active", needs_gpu="inference",
    model="model-agnostic", feature="M3-batching", exe="none", api="none",
    judgment="deterministic-assert",
)]
#[test]
fn decode_order_sdp_nsess_cs_buckets_24_4() {
    sdp_rowparity(24, 4, &[200, 5000, 10000, 30000, 70000]);
}

// ---------------------------------------------------------------------------
// 3. top-k softmax
// ---------------------------------------------------------------------------

#[laiath_test_macros::laiath_test(
    wl="ALL", suite="none", tier="T2", status="active", needs_gpu="inference",
    model="model-agnostic", feature="M3-batching", exe="none", api="none",
    judgment="deterministic-assert",
)]
#[test]
fn decode_order_top_k_softmax_rowparity() {
    let gpu = GpuDevice::init().expect("GPU init");
    let (n, k) = (256usize, 8usize);
    let mut rng = XorShift(0x70B_7070_0000_0003);
    for &m in &[1usize, 2, 5, 16, 17] {
        // Coarse grid of logits so ties are plentiful; row 0 is all-equal.
        let mut logits: Vec<f32> = (0..m * n).map(|_| ((rng.f32() * 4.0).round()) / 4.0).collect();
        for x in &mut logits[..n] {
            *x = 0.5;
        }
        let d_l = up(&gpu, &logits);
        let d_idx = up(&gpu, &vec![-1i32; m * k]);
        let d_w = nan_f32(&gpu, m * k);
        let rc = unsafe {
            ew::laiath_top_k_softmax_decode_order_m(d_l.as_ptr(), d_idx.as_mut_ptr(), d_w.as_mut_ptr(),
                n as i32, k as i32, m as i32)
        };
        assert_eq!(rc, 0, "top_k decode_order_m rc={rc} m={m}");
        gpu.sync();
        let mut got_i = vec![0i32; m * k];
        d_idx.copy_to_host(&mut got_i).unwrap();
        let got_w = host_f32(&d_w, m * k);
        for r in 0..m {
            let d_i1 = up(&gpu, &vec![-1i32; k]);
            let d_w1 = nan_f32(&gpu, k);
            let rc = unsafe {
                ew::laiath_top_k_softmax(d_l.as_ptr().add(r * n), d_i1.as_mut_ptr(), d_w1.as_mut_ptr(),
                    n as i32, k as i32)
            };
            assert_eq!(rc, 0, "1-row top_k rc={rc}");
            gpu.sync();
            let mut wi = vec![0i32; k];
            d_i1.copy_to_host(&mut wi).unwrap();
            let ww = host_f32(&d_w1, k);
            assert_eq!(&got_i[r * k..(r + 1) * k], &wi[..], "m={m} row {r}: indices differ");
            for j in 0..k {
                assert_eq!(got_w[r * k + j].to_bits(), ww[j].to_bits(), "m={m} row {r} slot {j}: weight bits differ");
            }
        }
        println!("  top_k_softmax decode_order_m m={m}: all rows bit-equal");
    }
}

// ---------------------------------------------------------------------------
// 4. MoE
// ---------------------------------------------------------------------------

const HIDDEN: usize = 2048;
const INTER: usize = 512;
const N_EXP: usize = 256;
const TOP: usize = 8;

fn moe_rowparity(down_dtype: i32, m: usize, rng: &mut XorShift, gpu: &GpuDevice, w: &MoeW) {
    let inp: Vec<u16> = (0..m * HIDDEN).map(|_| rng.bf16()).collect();
    // Distinct experts per token, positive weights summing to 1.
    let mut idx = Vec::with_capacity(m * TOP);
    let mut wgt = Vec::with_capacity(m * TOP);
    for _ in 0..m {
        let mut pick: Vec<i32> = Vec::new();
        while pick.len() < TOP {
            let e = (rng.next() % N_EXP as u64) as i32;
            if !pick.contains(&e) {
                pick.push(e);
            }
        }
        let raw: Vec<f32> = (0..TOP).map(|_| 0.1 + rng.unit()).collect();
        let s: f32 = raw.iter().sum();
        idx.extend(pick);
        wgt.extend(raw.iter().map(|x| x / s));
    }
    let gate_inp: Vec<f32> = (0..HIDDEN).map(|_| rng.f32() * 0.05).collect();
    let d_in = up(gpu, &inp);
    let d_idx = up(gpu, &idx);
    let d_wgt = up(gpu, &wgt);
    let d_gi = up(gpu, &gate_inp);

    let nu8 = std::ptr::null::<u8>();
    let p = |b: &DeviceBuffer<u8>| b.as_ptr();
    let ph = |b: &DeviceBuffer<u16>| b.as_ptr() as *const u8;
    let (d5, d6) = (&w.down5, &w.down6);

    let d_acc = nan_u16(gpu, m * HIDDEN);
    let rc = unsafe {
        ew::laiath_moe_fused_decode_order_m(
            ph(&w.g_d), ph(&w.g_dmin), p(&w.g_sc), p(&w.g_qs),
            ph(&w.u_d), ph(&w.u_dmin), p(&w.u_sc), p(&w.u_qs),
            d5.as_ref().map_or(nu8, |x| ph(&x.d)), d5.as_ref().map_or(nu8, |x| ph(&x.dmin)),
            d5.as_ref().map_or(nu8, |x| p(&x.sc)), d5.as_ref().map_or(nu8, |x| p(&x.qh)),
            d5.as_ref().map_or(nu8, |x| p(&x.qs)),
            d6.as_ref().map_or(nu8, |x| p(&x.ql)), d6.as_ref().map_or(nu8, |x| p(&x.qh)),
            d6.as_ref().map_or(nu8, |x| p(&x.sc)), d6.as_ref().map_or(nu8, |x| ph(&x.d)),
            ph(&w.sg_sc), p(&w.sg_v), ph(&w.su_sc), p(&w.su_v), ph(&w.sd_sc), p(&w.sd_v),
            d_gi.as_ptr(),
            d_in.as_ptr(), d_acc.as_mut_ptr(),
            d_idx.as_ptr(), d_wgt.as_ptr(),
            TOP as i32, INTER as i32, HIDDEN as i32, INTER as i32,
            12, down_dtype, 8, m as i32)
    };
    assert_eq!(rc, 0, "moe decode_order_m rc={rc} down_dtype={down_dtype} m={m}");
    gpu.sync();
    let got = host_u16(&d_acc, m * HIDDEN);

    // Scratch of the 1-token reference (generously sized).
    let big = TOP * HIDDEN.max(INTER) * 2;
    let s_gate = nan_f32(gpu, big);
    let s_up = nan_f32(gpu, big);
    let s_act = nan_f32(gpu, big);
    let s_down = nan_f32(gpu, big);
    let s_sg = nan_f32(gpu, big);
    let s_su = nan_f32(gpu, big);
    let s_sa = nan_f32(gpu, big);
    let s_sd = nan_f32(gpu, big);
    let s_sc = nan_f32(gpu, 64);
    // f32 accum: the kernel memsets it unconditionally (element_wise_int4.cpp
    // `q.memset(accum, ...)`), so it must be a real buffer, as in moe_qwen.rs.
    let s_acc32 = nan_f32(gpu, HIDDEN);
    for t in 0..m {
        let d_ref = nan_u16(gpu, HIDDEN);
        let rc = unsafe {
            ew::laiath_moe_fused(
                nu8, nu8, nu8, nu8, nu8, nu8,
                d_gi.as_ptr(),
                std::ptr::null(), s_acc32.as_mut_ptr(),
                d_idx.as_ptr().add(t * TOP), d_wgt.as_ptr().add(t * TOP),
                TOP as i32, INTER as i32, HIDDEN as i32, INTER as i32,
                0, 0, 0,
                s_gate.as_mut_ptr(), s_up.as_mut_ptr(), s_act.as_mut_ptr(), s_down.as_mut_ptr(),
                s_sg.as_mut_ptr(), s_su.as_mut_ptr(), s_sa.as_mut_ptr(), s_sd.as_mut_ptr(),
                s_sc.as_mut_ptr(),
                down_dtype, 8, 12, 8,
                nu8, nu8, nu8, nu8, nu8, nu8,
                nu8, nu8, nu8, nu8, nu8, nu8,
                d_in.as_ptr().add(t * HIDDEN), d_ref.as_mut_ptr(),
                // gate/up Q4_K
                ph(&w.g_d), ph(&w.g_dmin), p(&w.g_sc), p(&w.g_qs),
                ph(&w.u_d), ph(&w.u_dmin), p(&w.u_sc), p(&w.u_qs),
                // gate/up Q5_K (unused)
                nu8, nu8, nu8, nu8, nu8,
                nu8, nu8, nu8, nu8, nu8,
                // shexp Q8_0
                ph(&w.sg_sc), p(&w.sg_v), ph(&w.su_sc), p(&w.su_v), ph(&w.sd_sc), p(&w.sd_v),
                // shexp Q6_K (unused)
                nu8, nu8, nu8, nu8, nu8, nu8, nu8, nu8, nu8, nu8, nu8, nu8,
                // down Q4_K (unused)
                nu8, nu8, nu8, nu8,
                // down Q6_K
                d6.as_ref().map_or(nu8, |x| p(&x.ql)), d6.as_ref().map_or(nu8, |x| p(&x.qh)),
                d6.as_ref().map_or(nu8, |x| p(&x.sc)), d6.as_ref().map_or(nu8, |x| ph(&x.d)),
                // down Q8_0 (unused)
                nu8, nu8,
                // down Q5_K
                d5.as_ref().map_or(nu8, |x| ph(&x.d)), d5.as_ref().map_or(nu8, |x| ph(&x.dmin)),
                d5.as_ref().map_or(nu8, |x| p(&x.sc)), d5.as_ref().map_or(nu8, |x| p(&x.qh)),
                d5.as_ref().map_or(nu8, |x| p(&x.qs)),
                0,
                // shexp Q4_K (unused)
                nu8, nu8, nu8, nu8, nu8, nu8, nu8, nu8, nu8, nu8, nu8, nu8)
        };
        assert_eq!(rc, 0, "1-token moe_fused rc={rc} down_dtype={down_dtype}");
        gpu.sync();
        let want = host_u16(&d_ref, HIDDEN);
        let n_diff = (0..HIDDEN).filter(|&i| got[t * HIDDEN + i] != want[i]).count();
        assert_eq!(n_diff, 0,
            "moe down_dtype={down_dtype} m={m} token {t}: {n_diff}/{HIDDEN} bf16 elements differ from the 1-token kernel");
    }
    println!("  moe decode_order_m down_dtype={down_dtype} m={m}: all tokens bit-equal");
}

struct Down5 { d: DeviceBuffer<u16>, dmin: DeviceBuffer<u16>, sc: DeviceBuffer<u8>, qh: DeviceBuffer<u8>, qs: DeviceBuffer<u8> }
struct Down6 { ql: DeviceBuffer<u8>, qh: DeviceBuffer<u8>, sc: DeviceBuffer<u8>, d: DeviceBuffer<u16> }

struct MoeW {
    g_d: DeviceBuffer<u16>, g_dmin: DeviceBuffer<u16>, g_sc: DeviceBuffer<u8>, g_qs: DeviceBuffer<u8>,
    u_d: DeviceBuffer<u16>, u_dmin: DeviceBuffer<u16>, u_sc: DeviceBuffer<u8>, u_qs: DeviceBuffer<u8>,
    down5: Option<Down5>,
    down6: Option<Down6>,
    sg_sc: DeviceBuffer<u16>, sg_v: DeviceBuffer<u8>,
    su_sc: DeviceBuffer<u16>, su_v: DeviceBuffer<u8>,
    sd_sc: DeviceBuffer<u16>, sd_v: DeviceBuffer<u8>,
}

fn build_moe(gpu: &GpuDevice, down_dtype: i32, rng: &mut XorShift) -> MoeW {
    // Per-expert K-quant block count: rows * ncols / 256 (gate/up: INTER x HIDDEN;
    // down: HIDDEN x INTER) -> the same count.
    let blocks = N_EXP * INTER * HIDDEN / 256;
    let q4 = |rng: &mut XorShift| (
        up(gpu, &f16_plane(blocks, rng)), up(gpu, &f16_plane(blocks, rng)),
        up(gpu, &rand_bytes(blocks * 12, rng)), up(gpu, &rand_bytes(blocks * 128, rng)));
    let (g_d, g_dmin, g_sc, g_qs) = q4(rng);
    let (u_d, u_dmin, u_sc, u_qs) = q4(rng);
    let (down5, down6) = if down_dtype == 13 {
        (Some(Down5 {
            d: up(gpu, &f16_plane(blocks, rng)), dmin: up(gpu, &f16_plane(blocks, rng)),
            sc: up(gpu, &rand_bytes(blocks * 12, rng)), qh: up(gpu, &rand_bytes(blocks * 32, rng)),
            qs: up(gpu, &rand_bytes(blocks * 128, rng)) }), None)
    } else {
        (None, Some(Down6 {
            ql: up(gpu, &rand_bytes(blocks * 128, rng)), qh: up(gpu, &rand_bytes(blocks * 64, rng)),
            sc: up(gpu, &rand_bytes(blocks * 16, rng)), d: up(gpu, &f16_plane(blocks, rng)) }))
    };
    // Q8_0 shexp: SOA scales (f16 per 32) + values (i8).
    let nb = INTER * HIDDEN / 32;
    MoeW {
        g_d, g_dmin, g_sc, g_qs, u_d, u_dmin, u_sc, u_qs, down5, down6,
        sg_sc: up(gpu, &f16_plane(nb, rng)), sg_v: up(gpu, &rand_bytes(nb * 32, rng)),
        su_sc: up(gpu, &f16_plane(nb, rng)), su_v: up(gpu, &rand_bytes(nb * 32, rng)),
        sd_sc: up(gpu, &f16_plane(nb, rng)), sd_v: up(gpu, &rand_bytes(nb * 32, rng)),
    }
}

fn moe_all_m(down_dtype: i32) {
    let gpu = GpuDevice::init().expect("GPU init");
    let mut rng = XorShift(0xA0E0_0000_0000_0000 | down_dtype as u64);
    let w = build_moe(&gpu, down_dtype, &mut rng);
    for &m in &[2usize, 3, 16] {
        moe_rowparity(down_dtype, m, &mut rng, &gpu, &w);
    }
}

#[laiath_test_macros::laiath_test(
    wl="ALL", suite="none", tier="T2", status="active", needs_gpu="inference",
    model="model-agnostic", feature="M3-batching", exe="none", api="none",
    judgment="deterministic-assert",
)]
#[test]
fn decode_order_moe_rowparity_q5k_down() {
    moe_all_m(13);
}

#[laiath_test_macros::laiath_test(
    wl="ALL", suite="none", tier="T2", status="active", needs_gpu="inference",
    model="model-agnostic", feature="M3-batching", exe="none", api="none",
    judgment="deterministic-assert",
)]
#[test]
fn decode_order_moe_rowparity_q6k_down() {
    moe_all_m(14);
}

#[cfg(test)]
mod __laiath_dump {
    laiath_test_meta::dump_meta_test!();
}
