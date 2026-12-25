// Copyright (C) 2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0

//! R2R batch-invariance fix — U2: the N-session
//! decode-order SDP is bit-equal, row by row, to the seq_q=1 solo decode of
//! each session, for both solo tiers:
//!   - Tier 0: `laiath_esimd_gqa_attention_bf16_kv_decode_multiq_v2_lgrf_paged`
//!     (seq_q=1, qhpt 2, cs from the `v2_lgrf_decode_cs` ladder) when the chunk
//!     count is <= 64; N-session form
//!     `laiath_esimd_gqa_attention_bf16_kv_decode_v2_lgrf_paged_nsess`.
//!   - Tier 3: `laiath_esimd_gqa_attention_bf16_kv_decode_chunked_paged` with
//!     `cs = max(128, ((attend_len + 63) / 64 + 15) & !15)` past that range;
//!     N-session form `laiath_esimd_gqa_attention_bf16_kv_decode_chunked_paged_nsess`.
//!     The tier choice and the signed-cs array mirror `decode_order_sdp_nsess`
//!     (`laiath-engine-base/src/model/layers/attention_qwen.rs`): cs > 0 = Tier 0,
//!     cs < 0 = Tier 3 with cs = -cs; one launch pair per tier group.
//!
//! Each session has its own bf16 paged pool and a scrambled block table. The
//! dst rows and part_* buffers are pre-filled with a NaN sentinel so a row no
//! kernel writes, or a part_* slot read before it is written, fails the bit
//! compare. A negative control runs the Tier-3 kernel alone and checks that
//! the Tier-0 rows keep the sentinel (each kernel serves only its own tier).
//!
//! Run:
//! ```cmd
//! cd laiath && cargo test -p laiath-kernels --features sycl --release \
//!   --test decode_order_nsess_sdp_ult -- --test-threads=1 --nocapture
//! ```

#![cfg(feature = "sycl")]
#![allow(clippy::too_many_arguments)]

use laiath_kernels::attention;
use laiath_kernels::gpu::{DeviceBuffer, GpuDevice};

const HEAD_DIM: usize = 256;
const PAGE_SIZE: usize = 64;
// Engine value: MAX_CHUNK_TOTAL (256) * CASCADE_VERIFY_M (4) * n_heads.
fn part_session_stride(n_heads: usize) -> usize {
    256 * 4 * n_heads
}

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
    /// bf16 bits of a value in about [-0.25, 0.25).
    fn bf16(&mut self) -> u16 {
        let u = (self.next() >> 40) as f32 / (1u64 << 24) as f32;
        half::bf16::from_f32((u - 0.5) * 0.5).to_bits()
    }
    fn f32(&mut self) -> f32 {
        let u = (self.next() >> 40) as f32 / (1u64 << 24) as f32;
        (u - 0.5) * 2.0
    }
}

/// Copy of `v2_lgrf_decode_cs` (attention_qwen.rs).
fn v2_cs(attend_len: i32, n_heads: usize, n_kv: usize) -> i32 {
    let cs_max = if n_heads == 24 && n_kv == 4 { 4096 } else { 2048 };
    if attend_len <= 4096 { 128 }
    else if attend_len <= 8192 { 256 }
    else if attend_len <= 24000 { 512 }
    else if attend_len <= 48000 { 1024 }
    else if attend_len <= 131072 { 2048 }
    else { cs_max }
}

/// Signed cs as `decode_order_sdp_nsess` computes it.
fn signed_cs(attend_len: i32, n_heads: usize, n_kv: usize) -> i32 {
    let cs0 = v2_cs(attend_len, n_heads, n_kv);
    if (attend_len + cs0 - 1) / cs0 <= 64 {
        cs0
    } else {
        let cs3 = std::cmp::max(128, ((attend_len + 63) / 64 + 15) & !15);
        assert!((attend_len + cs3 - 1) / cs3 <= 64);
        -cs3
    }
}

fn chunk_num(attend_len: i32, scs: i32) -> i32 {
    let cs = scs.abs();
    (attend_len + cs - 1) / cs
}

struct Sess {
    attend_len: i32,
    d_k: DeviceBuffer<u16>,
    d_v: DeviceBuffer<u16>,
    d_bt: DeviceBuffer<i32>,
}

fn make_sess(gpu: &GpuDevice, attend_len: i32, n_kv: usize, seed: u64) -> Sess {
    let n_blocks = (attend_len as usize).div_ceil(PAGE_SIZE) + 1; // one spare page
    let elems = n_blocks * PAGE_SIZE * n_kv * HEAD_DIM;
    let mut rng = XorShift(seed | 1);
    let k: Vec<u16> = (0..elems).map(|_| rng.bf16()).collect();
    let v: Vec<u16> = (0..elems).map(|_| rng.bf16()).collect();
    // Scrambled block table (Fisher-Yates over all physical pages).
    let mut bt: Vec<i32> = (0..n_blocks as i32).collect();
    for i in (1..n_blocks).rev() {
        let j = (rng.next() as usize) % (i + 1);
        bt.swap(i, j);
    }
    let d_k = gpu.alloc::<u16>(elems).unwrap();
    d_k.copy_from_host(&k).unwrap();
    let d_v = gpu.alloc::<u16>(elems).unwrap();
    d_v.copy_from_host(&v).unwrap();
    let d_bt = gpu.alloc::<i32>(n_blocks).unwrap();
    d_bt.copy_from_host(&bt).unwrap();
    Sess { attend_len, d_k, d_v, d_bt }
}

fn nan_fill(buf: &DeviceBuffer<f32>, n: usize) {
    buf.copy_from_host(&vec![f32::NAN; n]).unwrap();
}

/// Solo seq_q=1 decode of one session, routed as `fa_decode_sdp_with_paging`.
fn solo(gpu: &GpuDevice, s: &Sess, q_row: &[f32], n_heads: usize, n_kv: usize, scale: f32) -> Vec<f32> {
    let row = n_heads * HEAD_DIM;
    let d_q = gpu.alloc::<f32>(row).unwrap();
    d_q.copy_from_host(q_row).unwrap();
    let d_out = gpu.alloc::<f32>(row).unwrap();
    nan_fill(&d_out, row);
    let parts = 64 * n_heads;
    let d_po = gpu.alloc::<f32>(parts * HEAD_DIM).unwrap();
    let d_pm = gpu.alloc::<f32>(parts).unwrap();
    let d_pl = gpu.alloc::<f32>(parts).unwrap();
    let scs = signed_cs(s.attend_len, n_heads, n_kv);
    let pos = s.attend_len - 1;
    let seq_k = s.attend_len;
    let rc = unsafe {
        if scs > 0 {
            attention::laiath_esimd_gqa_attention_bf16_kv_decode_multiq_v2_lgrf_paged(
                d_q.as_ptr(), d_out.as_mut_ptr(),
                d_po.as_mut_ptr(), d_pm.as_mut_ptr(), d_pl.as_mut_ptr(),
                1, seq_k, n_heads as i32, n_kv as i32, HEAD_DIM as i32, scale, pos,
                2, scs, scs,
                s.d_k.as_ptr(), s.d_v.as_ptr(), s.d_bt.as_ptr(), PAGE_SIZE as i32, 0, 0,
            )
        } else {
            attention::laiath_esimd_gqa_attention_bf16_kv_decode_chunked_paged(
                d_q.as_ptr(), d_out.as_mut_ptr(),
                d_po.as_mut_ptr(), d_pm.as_mut_ptr(), d_pl.as_mut_ptr(),
                1, seq_k, n_heads as i32, n_kv as i32, HEAD_DIM as i32, scale, pos, -scs,
                s.d_k.as_ptr(), s.d_v.as_ptr(), s.d_bt.as_ptr(), PAGE_SIZE as i32, 0, 0,
            )
        }
    };
    assert_eq!(rc, 0, "solo rc={rc} attend_len={} scs={scs}", s.attend_len);
    gpu.sync();
    let mut h = vec![0f32; row];
    d_out.copy_to_host(&mut h).unwrap();
    h
}

/// N-session decode-order SDP over `order` (indices into `sess`), as
/// `decode_order_sdp_nsess` launches it. `run_t0` / `run_t3` select the
/// launches (both for the production form; one for the negative control).
fn nsess(
    gpu: &GpuDevice, sess: &[Sess], order: &[usize], q_all: &[f32],
    n_heads: usize, n_kv: usize, scale: f32, run_t0: bool, run_t3: bool,
) -> Vec<f32> {
    let n = order.len();
    let row = n_heads * HEAD_DIM;
    let stride = part_session_stride(n_heads);
    let mut q = Vec::with_capacity(n * row);
    let (mut kp, mut vp, mut btp, mut att, mut cs) = (vec![], vec![], vec![], vec![], vec![]);
    let (mut max_t0, mut max_t3) = (0i32, 0i32);
    for &i in order {
        let s = &sess[i];
        q.extend_from_slice(&q_all[i * row..(i + 1) * row]);
        kp.push(s.d_k.as_ptr() as u64);
        vp.push(s.d_v.as_ptr() as u64);
        btp.push(s.d_bt.as_ptr() as u64);
        att.push(s.attend_len);
        let scs = signed_cs(s.attend_len, n_heads, n_kv);
        let cn = chunk_num(s.attend_len, scs);
        if scs > 0 { max_t0 = max_t0.max(cn) } else { max_t3 = max_t3.max(cn) }
        cs.push(scs);
    }
    let d_q = gpu.alloc::<f32>(n * row).unwrap();
    d_q.copy_from_host(&q).unwrap();
    let d_out = gpu.alloc::<f32>(n * row).unwrap();
    nan_fill(&d_out, n * row);
    let d_po = gpu.alloc::<f32>(n * stride * HEAD_DIM).unwrap();
    nan_fill(&d_po, n * stride * HEAD_DIM);
    let d_pm = gpu.alloc::<f32>(n * stride).unwrap();
    nan_fill(&d_pm, n * stride);
    let d_pl = gpu.alloc::<f32>(n * stride).unwrap();
    nan_fill(&d_pl, n * stride);
    let d_kp = gpu.alloc::<u64>(n).unwrap();
    d_kp.copy_from_host(&kp).unwrap();
    let d_vp = gpu.alloc::<u64>(n).unwrap();
    d_vp.copy_from_host(&vp).unwrap();
    let d_btp = gpu.alloc::<u64>(n).unwrap();
    d_btp.copy_from_host(&btp).unwrap();
    let d_att = gpu.alloc::<i32>(n).unwrap();
    d_att.copy_from_host(&att).unwrap();
    let d_cs = gpu.alloc::<i32>(n).unwrap();
    d_cs.copy_from_host(&cs).unwrap();
    if run_t0 && max_t0 > 0 {
        let rc = unsafe {
            attention::laiath_esimd_gqa_attention_bf16_kv_decode_v2_lgrf_paged_nsess(
                d_q.as_ptr(), d_out.as_mut_ptr(),
                d_po.as_mut_ptr(), d_pm.as_mut_ptr(), d_pl.as_mut_ptr(), stride as i32,
                n as i32, n_heads as i32, n_kv as i32, HEAD_DIM as i32, scale, 2, max_t0,
                d_kp.as_ptr() as *const *const u16, d_vp.as_ptr() as *const *const u16,
                d_btp.as_ptr() as *const *const i32, d_att.as_ptr(), d_cs.as_ptr(),
                PAGE_SIZE as i32,
            )
        };
        assert_eq!(rc, 0, "v2_lgrf nsess rc={rc}");
    }
    if run_t3 && max_t3 > 0 {
        let rc = unsafe {
            attention::laiath_esimd_gqa_attention_bf16_kv_decode_chunked_paged_nsess(
                d_q.as_ptr(), d_out.as_mut_ptr(),
                d_po.as_mut_ptr(), d_pm.as_mut_ptr(), d_pl.as_mut_ptr(), stride as i32,
                n as i32, n_heads as i32, n_kv as i32, HEAD_DIM as i32, scale, max_t3,
                d_kp.as_ptr() as *const *const u16, d_vp.as_ptr() as *const *const u16,
                d_btp.as_ptr() as *const *const i32, d_att.as_ptr(), d_cs.as_ptr(),
                PAGE_SIZE as i32,
            )
        };
        assert_eq!(rc, 0, "chunked_paged nsess rc={rc}");
    }
    gpu.sync();
    let mut h = vec![0f32; n * row];
    d_out.copy_to_host(&mut h).unwrap();
    h
}

fn run_shape(n_heads: usize, n_kv: usize, lens: &[i32], orders: &[Vec<usize>]) {
    let gpu = GpuDevice::init().expect("GPU init");
    let row = n_heads * HEAD_DIM;
    let scale = 1.0 / (HEAD_DIM as f32).sqrt();
    let sess: Vec<Sess> = lens.iter().enumerate()
        .map(|(i, &l)| make_sess(&gpu, l, n_kv, 0x9E37_79B9_7F4A_7C15 ^ ((i as u64 + 1) << 20) ^ l as u64))
        .collect();
    let mut rng = XorShift(0xC0FF_EE00_1234_5678 ^ n_heads as u64);
    let q_all: Vec<f32> = (0..lens.len() * row).map(|_| rng.f32()).collect();
    let solo_rows: Vec<Vec<f32>> = (0..lens.len())
        .map(|i| solo(&gpu, &sess[i], &q_all[i * row..(i + 1) * row], n_heads, n_kv, scale))
        .collect();
    for (i, r) in solo_rows.iter().enumerate() {
        assert!(r.iter().all(|x| x.is_finite()), "solo row {i} not finite");
        let scs = signed_cs(lens[i], n_heads, n_kv);
        println!("  {n_heads}/{n_kv} session {i}: attend_len={} tier={} cs={} chunks={}",
            lens[i], if scs > 0 { 0 } else { 3 }, scs.abs(), chunk_num(lens[i], scs));
    }
    for order in orders {
        for rep in 0..2 {
            let out = nsess(&gpu, &sess, order, &q_all, n_heads, n_kv, scale, true, true);
            for (slot, &i) in order.iter().enumerate() {
                let got = &out[slot * row..(slot + 1) * row];
                let n_diff = got.iter().zip(&solo_rows[i])
                    .filter(|(a, b)| a.to_bits() != b.to_bits()).count();
                assert_eq!(n_diff, 0,
                    "{n_heads}/{n_kv} order {order:?} rep {rep} slot {slot} (session {i}, attend_len {}): \
                     {n_diff}/{row} elements differ from solo", lens[i]);
            }
        }
        println!("  {n_heads}/{n_kv} order {order:?}: all rows bit-equal to solo (2 reps)");
        // Negative control: Tier-3 kernel alone leaves the Tier-0 rows unwritten
        // and still produces the Tier-3 rows.
        let out = nsess(&gpu, &sess, order, &q_all, n_heads, n_kv, scale, false, true);
        for (slot, &i) in order.iter().enumerate() {
            let got = &out[slot * row..(slot + 1) * row];
            if signed_cs(lens[i], n_heads, n_kv) > 0 {
                assert!(got.iter().all(|x| x.is_nan()),
                    "Tier-3 kernel wrote Tier-0 slot {slot} (session {i})");
            } else {
                assert!(got.iter().zip(&solo_rows[i]).all(|(a, b)| a.to_bits() == b.to_bits()),
                    "Tier-3-only launch: slot {slot} differs");
            }
        }
    }
}

#[laiath_test_macros::laiath_test(
    wl="ALL", suite="none", tier="T2", status="active", needs_gpu="inference",
    model="model-agnostic", feature="M3-batching", exe="none", api="none",
    judgment="deterministic-assert",
)]
#[test]
fn decode_order_nsess_sdp_qwen36_16_2() {
    // 140000: Tier 3 (v2 cs 2048 -> 69 chunks). 200, 70000: Tier 0.
    // 131072: last Tier-0 length; 131073: first Tier-3 length.
    let lens = [140000, 200, 70000, 131073, 131072];
    let orders = vec![
        vec![0, 1],          // N=2 mixed
        vec![1, 0],          // N=2 reversed
        vec![0, 1, 2],       // N=3
        vec![2, 0, 1, 3],    // N=4, two Tier-3
        vec![3, 4, 0, 1],    // N=4, boundary lengths
        vec![0],             // N=1 Tier-3 only
    ];
    run_shape(16, 2, &lens, &orders);
}

#[laiath_test_macros::laiath_test(
    wl="ALL", suite="none", tier="T2", status="active", needs_gpu="inference",
    model="model-agnostic", feature="M3-batching", exe="none", api="none",
    judgment="deterministic-assert",
)]
#[test]
fn decode_order_nsess_sdp_qwen38_24_4() {
    // 24/4 ladder tops at cs 4096: Tier 0 up to 262144, Tier 3 past it.
    let lens = [270000, 200, 140000, 262145];
    let orders = vec![
        vec![0, 1],
        vec![1, 2, 0],
        vec![3, 1, 0, 2],
        vec![0],
    ];
    run_shape(24, 4, &lens, &orders);
}

#[cfg(test)]
mod __laiath_dump {
    laiath_test_meta::dump_meta_test!();
}
