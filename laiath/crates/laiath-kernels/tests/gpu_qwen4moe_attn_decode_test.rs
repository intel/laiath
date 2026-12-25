// Copyright (C) 2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0

//! qwen4moe decode sparse FA (GQA 8) + combine in one launch (`laiath_qwen4moe_sparse_fa_gqa8_decode`,
//! sycl/esimd_qwen4moe_attn_decode.cpp) against the chain it replaces in forward/qwen4moe_attn.rs
//! fa_indexer_decode step (5): laiath_qwen4exp_idx_q_prep_m -> laiath_qwen4exp_idx_score_m ->
//! laiath_qwen4exp_idx_select_m -> laiath_qwen4moe_sparse_fa_m (m = 1, 16 q heads / 2 kv heads,
//! head dim 256, page 64, top_g 512). The first three calls are shared; the test compares fa_out of
//! the old sparse FA with the new kernel over the same selected list at ctx 2752, 5312, 32768, a
//! ctx < 2048 case (n_vis <= top_g selects every group) and every (pos + 1) % 4 tail, checks that
//! a second call is bit-identical (the arrival ticket resets itself) and the -4 contract.
//!
//! Needs a GPU (fails at `GpuDevice::init` otherwise, never self-skips).
//! Run:
//!   cargo test -p laiath-kernels --features sycl --release --test gpu_qwen4moe_attn_decode_test -- --nocapture

#![cfg(feature = "sycl")]

use laiath_kernels::gpu::{DeviceBuffer, GpuDevice};
use laiath_kernels::qwen4exp_indexer::{
    laiath_qwen4exp_idx_q_prep_m, laiath_qwen4exp_idx_score_m, laiath_qwen4exp_idx_select_m, sel_stride,
    sparse_fa_scratch_floats,
};
use laiath_kernels::qwen4moe::{
    laiath_qwen4moe_sparse_fa_gqa8_decode, laiath_qwen4moe_sparse_fa_m, sparse_fa_gqa8_decode_scratch,
};

const NH: usize = 16;
const NKV: usize = 2;
const HD: usize = 256;
const KVS: usize = NKV * HD;
const PAGE: usize = 64;
const TOP_G: usize = 512;
const MAX_CTX: usize = 32768;
const IDX_ROW: usize = 256;

struct Rng(u64);
impl Rng {
    fn new(seed: u64) -> Self { Rng(seed.wrapping_mul(0x9E37_79B9_7F4A_7C15) | 1) }
    fn next(&mut self) -> u64 {
        self.0 ^= self.0 >> 12;
        self.0 ^= self.0 << 25;
        self.0 ^= self.0 >> 27;
        self.0.wrapping_mul(0x2545_F491_4F6C_DD1D)
    }
    fn unit(&mut self) -> f32 { ((self.next() >> 40) as f32 / (1u64 << 24) as f32) * 2.0 - 1.0 }
}

fn bf16(v: f32) -> u16 { ((v.to_bits() + 0x7FFF + ((v.to_bits() >> 16) & 1)) >> 16) as u16 }

fn upload<T: Copy>(gpu: &GpuDevice, v: &[T]) -> DeviceBuffer<T> {
    let b = gpu.alloc::<T>(v.len()).unwrap();
    b.copy_from_host(v).unwrap();
    b
}

fn d2h<T: Copy + Default>(b: &DeviceBuffer<T>, n: usize) -> Vec<T> {
    let mut h = vec![T::default(); n];
    b.copy_to_host(&mut h).unwrap();
    h
}

#[laiath_test_macros::laiath_test(
    wl="ALL", suite="CI", tier="T2", status="active", needs_gpu="inference",
    model="model-agnostic", feature="M4-sparse-attn", exe="none", api="none",
    judgment="deterministic-assert",
)]
#[test]
fn qwen4moe_sparse_fa_gqa8_decode_matches_chain() {
    let gpu = GpuDevice::init().expect("GPU init");
    let mut rng = Rng::new(0x4A77_D3C0);
    let nb = MAX_CTX / PAGE;
    // Random page permutation (fa_rank 0).
    let mut bt: Vec<i32> = (0..nb as i32).collect();
    for i in (1..nb).rev() {
        let j = (rng.next() % (i as u64 + 1)) as usize;
        bt.swap(i, j);
    }
    let rows = nb * PAGE;
    let kp: Vec<u16> = (0..rows * KVS).map(|_| bf16(rng.unit())).collect();
    let vp: Vec<u16> = (0..rows * KVS).map(|_| bf16(rng.unit())).collect();
    let ip: Vec<u16> = (0..rows * IDX_ROW).map(|_| bf16(rng.unit())).collect();
    let d_bt = upload(&gpu, &bt);
    let d_k = upload(&gpu, &kp);
    let d_v = upload(&gpu, &vp);
    let d_ip = upload(&gpu, &ip);
    let q_norm: Vec<f32> = (0..128).map(|_| 1.0 + 0.25 * rng.unit()).collect();
    let d_qn = upload(&gpu, &q_norm);

    let ld_s = MAX_CTX / 4;
    let ld_sel = sel_stride(TOP_G);
    let d_scores = gpu.alloc::<f32>(ld_s).unwrap();
    let d_sel = gpu.alloc::<i32>(ld_sel).unwrap();
    let (pa, pm) = sparse_fa_scratch_floats(1, NH, TOP_G);
    let d_pa = gpu.alloc::<f32>(pa).unwrap();
    let d_pm = gpu.alloc::<f32>(pm).unwrap();
    let (fa_acc, fa_ml, fa_ctr) = sparse_fa_gqa8_decode_scratch(NH, NKV);
    let d_fpa = gpu.alloc::<f32>(fa_acc).unwrap();
    let d_fpm = gpu.alloc::<f32>(fa_ml).unwrap();
    let d_ctr = upload(&gpu, &vec![0u32; fa_ctr]);
    let d_ref = gpu.alloc::<f32>(NH * HD).unwrap();
    let d_out = gpu.alloc::<f32>(NH * HD).unwrap();
    let scale = 1.0 / (HD as f32).sqrt();
    let fused = |pos: usize, page: usize, nh: usize, top_g: usize, q: &DeviceBuffer<f32>| unsafe {
        laiath_qwen4moe_sparse_fa_gqa8_decode(
            q.as_ptr(), d_k.as_ptr(), d_v.as_ptr(), d_bt.as_ptr(), 0, nb as i32, page as i32, KVS as i32,
            d_sel.as_ptr(), pos as i32, top_g as i32, nh as i32, NKV as i32, scale,
            d_out.as_mut_ptr(), d_fpa.as_mut_ptr(), d_fpm.as_mut_ptr(), d_ctr.as_mut_ptr())
    };

    // ctx 2752 / 5312 / 32768 (pos = ctx - 1), ctx < 2048, and every (pos + 1) % 4 tail.
    let cases = [2751usize, 5311, 32767, 1000, 1001, 1002, 1003, 2752, 2753, 2754, 0, 1, 2, 3, 6];
    for &pos in &cases {
        let q_idx: Vec<f32> = (0..4 * 128).map(|_| 2.0 * rng.unit()).collect();
        let d_qi = upload(&gpu, &q_idx);
        let fa_q: Vec<f32> = (0..NH * HD).map(|_| 3.0 * rng.unit()).collect();
        let d_q = upload(&gpu, &fa_q);
        unsafe {
            assert_eq!(laiath_qwen4exp_idx_q_prep_m(d_qi.as_mut_ptr(), d_qn.as_ptr(), pos as i32, 1, 64, 1.0e7, 1e-6), 0);
            assert_eq!(laiath_qwen4exp_idx_score_m(
                d_qi.as_ptr(), d_ip.as_ptr(), d_bt.as_ptr(), 0, nb as i32, PAGE as i32, pos as i32, 1,
                d_scores.as_mut_ptr(), ld_s as i32), 0);
            assert_eq!(laiath_qwen4exp_idx_select_m(
                d_scores.as_ptr(), ld_s as i32, pos as i32, 1, TOP_G as i32, d_sel.as_mut_ptr(), ld_sel as i32), 0);
            assert_eq!(laiath_qwen4moe_sparse_fa_m(
                d_q.as_ptr(), d_k.as_ptr(), d_v.as_ptr(), d_bt.as_ptr(), 0, nb as i32, PAGE as i32, KVS as i32,
                d_sel.as_ptr(), ld_sel as i32, pos as i32, 1, TOP_G as i32, NH as i32, NKV as i32, scale,
                d_ref.as_mut_ptr(), d_pa.as_mut_ptr(), d_pm.as_mut_ptr()), 0);
        }
        assert_eq!(fused(pos, PAGE, NH, TOP_G, &d_q), 0);
        gpu.sync();
        let want = d2h(&d_ref, NH * HD);
        let got = d2h(&d_out, NH * HD);
        assert_eq!(fused(pos, PAGE, NH, TOP_G, &d_q), 0);
        gpu.sync();
        let again = d2h(&d_out, NH * HD);
        assert!(got.iter().zip(&again).all(|(a, b)| a.to_bits() == b.to_bits()),
            "pos {pos}: second fused call not bit-identical (arrival ticket not reset?)");
        let ctr = d2h(&d_ctr, fa_ctr);
        assert!(ctr.iter().all(|&c| c == 0), "pos {pos}: ticket counters not reset: {ctr:?}");
        let mut max_abs = 0f32;
        let mut max_ref = 0f32;
        for (a, b) in got.iter().zip(&want) {
            assert!(a.is_finite(), "pos {pos}: non-finite fused output");
            max_abs = max_abs.max((a - b).abs());
            max_ref = max_ref.max(b.abs());
        }
        let n_vis = (pos + 1) / 4;
        let n_sel = 4 * n_vis.min(TOP_G) + (pos + 1) % 4;
        println!("ATTN-DECODE pos={pos} n_sel={n_sel} max_abs={max_abs:e} max_ref={max_ref:e}");
        assert!(max_abs <= 1e-4 * max_ref.max(1.0), "pos {pos}: fused differs from chain: max_abs {max_abs}");
    }

    // Bad arguments: -4, no launch.
    let d_q = upload(&gpu, &vec![0f32; NH * HD]);
    assert_eq!(fused(2751, 32, NH, TOP_G, &d_q), -4);
    assert_eq!(fused(2751, PAGE, 12, TOP_G, &d_q), -4);
    assert_eq!(fused(2751, PAGE, NH, 513, &d_q), -4);
    assert_eq!(fused(2751, PAGE, NH, 0, &d_q), -4);
    assert_eq!(fused(MAX_CTX, PAGE, NH, TOP_G, &d_q), -4);
    println!("*** PASS (qwen4moe sparse fa gqa8 decode) ***");
}
