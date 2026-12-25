// Copyright (C) 2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0

//! qwen4moe FA decode glue in one launch (`laiath_qwen4moe_fa_decode_glue`,
//! sycl/esimd_qwen4moe_fa_decode_glue.cpp) against the six-launch chain it replaces in
//! forward/qwen4moe_attn.rs fa_indexer_decode (m = 1, 16 q heads / 2 kv heads, head dim 256, n_rot 64):
//!   laiath_interleaved_split -> laiath_rms_norm_rope_neox_per_head_mrope (Q) -> (K) ->
//!   laiath_kv_write_pos_bf16_paged (K) -> (V) -> laiath_qwen4exp_idx_kwrite_pool_m (m 1).
//! The fused side is the glue launch followed, when pos % 4 == 3, by the pool-only entry
//! laiath_qwen4exp_idx_pool_m. Compares q, gate, k (in place) and the whole K / V / index pools
//! byte for byte (max_abs_err 0) for pos % 4 in {0, 1, 2, 3}, page 64, page-boundary positions,
//! M-RoPE sections [11, 11, 10] with distinct per-axis positions, and checks the argument errors.
//!
//! Needs a GPU (fails at `GpuDevice::init` otherwise, never self-skips).
//! Run:
//!   cargo test -p laiath-kernels --features sycl --release --test gpu_qwen4moe_fa_decode_glue_test -- --ignored --nocapture

#![cfg(feature = "sycl")]

use laiath_kernels::elementwise_q4_0 as elementwise;
use laiath_kernels::gpu::{DeviceBuffer, GpuDevice};
use laiath_kernels::qwen4exp_indexer::{laiath_qwen4exp_idx_kwrite_pool_m, laiath_qwen4exp_idx_pool_m};
use laiath_kernels::qwen4moe::laiath_qwen4moe_fa_decode_glue;

const NH: usize = 16;
const NKV: usize = 2;
const HD: usize = 256;
const NROT: i32 = 64;
const KVS: usize = NKV * HD;
const PAGE: usize = 64;
const NB: usize = 8;
const IDX_ROW: usize = 256;
const IDX_D: usize = 128;
const THETA: f32 = 1.0e7;
const EPS: f32 = 1e-6;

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
    fn vec(&mut self, n: usize, s: f32) -> Vec<f32> { (0..n).map(|_| s * self.unit()).collect() }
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

/// Device state of one side (chain or fused); every buffer starts from the same host data.
struct Side {
    q: DeviceBuffer<f32>,
    gate: DeviceBuffer<f32>,
    k: DeviceBuffer<f32>,
    kp: DeviceBuffer<u16>,
    vp: DeviceBuffer<u16>,
    ip: DeviceBuffer<u16>,
}

struct Host {
    qg: Vec<f32>,
    k: Vec<f32>,
    v: Vec<f32>,
    q_norm: Vec<f32>,
    k_norm: Vec<f32>,
    idx_k_raw: Vec<f32>,
    idx_k_norm: Vec<f32>,
    kp: Vec<u16>,
    vp: Vec<u16>,
    ip: Vec<u16>,
    positions: [i32; 3],
}

fn host_case(rng: &mut Rng, pos: usize, mrope_pos: bool) -> Host {
    let rows = NB * PAGE;
    let positions = if mrope_pos { [pos as i32, pos as i32 / 2 + 7, pos as i32 / 3 + 1] } else { [pos as i32; 3] };
    Host {
        qg: rng.vec(NH * 2 * HD, 3.0),
        k: rng.vec(NKV * HD, 3.0),
        v: rng.vec(NKV * HD, 3.0),
        q_norm: rng.vec(HD, 0.25).iter().map(|x| 1.0 + x).collect(),
        k_norm: rng.vec(HD, 0.25).iter().map(|x| 1.0 + x).collect(),
        idx_k_raw: rng.vec(IDX_D, 2.0),
        idx_k_norm: rng.vec(IDX_D, 0.25).iter().map(|x| 1.0 + x).collect(),
        kp: rng.vec(rows * KVS, 1.0).into_iter().map(bf16).collect(),
        vp: rng.vec(rows * KVS, 1.0).into_iter().map(bf16).collect(),
        ip: rng.vec(rows * IDX_ROW, 1.0).into_iter().map(bf16).collect(),
        positions,
    }
}

fn side(gpu: &GpuDevice, h: &Host) -> Side {
    let q = gpu.alloc::<f32>(NH * HD).unwrap();
    let gate = gpu.alloc::<f32>(NH * HD).unwrap();
    // Poison the outputs identically on both sides (every element must be written).
    q.copy_from_host(&vec![f32::NAN; NH * HD]).unwrap();
    gate.copy_from_host(&vec![f32::NAN; NH * HD]).unwrap();
    Side { q, gate, k: upload(gpu, &h.k), kp: upload(gpu, &h.kp), vp: upload(gpu, &h.vp), ip: upload(gpu, &h.ip) }
}

fn f32_bits(v: &[f32]) -> Vec<u32> { v.iter().map(|x| x.to_bits()).collect() }

#[laiath_test_macros::laiath_test(
    wl="ALL", suite="CI", tier="T2", status="active", needs_gpu="inference",
    model="model-agnostic", feature="M4-sparse-attn", exe="none", api="none",
    judgment="deterministic-assert",
)]
#[test]
#[ignore]
fn qwen4moe_fa_decode_glue_matches_chain() {
    let gpu = GpuDevice::init().expect("GPU init");
    let mut rng = Rng::new(0xFA61_0E00);
    let bt: Vec<i32> = vec![5, 2, 7, 0, 3, 6, 1, 4];
    let d_bt = upload(&gpu, &bt);
    let d_sec = upload(&gpu, &[11i32, 11, 10][..]);
    let rows = NB * PAGE;

    // pos % 4 in {0,1,2,3} (324..327, incl. the contract fixture 326), page boundaries 63 / 64 / 127 / 128,
    // the first and last position, and distinct M-RoPE axis positions.
    let cases: [(usize, bool); 12] = [
        (324, false), (325, false), (326, false), (327, false),
        (63, false), (64, false), (127, false), (128, false),
        (0, false), (rows - 1, false), (326, true), (327, true),
    ];
    for &(pos, mrope_pos) in &cases {
        let h = host_case(&mut rng, pos, mrope_pos);
        let d_qg = upload(&gpu, &h.qg);
        let d_v = upload(&gpu, &h.v);
        let d_qn = upload(&gpu, &h.q_norm);
        let d_kn = upload(&gpu, &h.k_norm);
        let d_ikr = upload(&gpu, &h.idx_k_raw);
        let d_ikn = upload(&gpu, &h.idx_k_norm);
        let d_pos = upload(&gpu, &h.positions[..]);

        // Chain (today's fa_indexer_decode order).
        let c = side(&gpu, &h);
        unsafe {
            assert_eq!(elementwise::laiath_interleaved_split(
                d_qg.as_ptr(), c.q.as_mut_ptr(), c.gate.as_mut_ptr(), NH as i32, HD as i32), 0);
            assert_eq!(elementwise::laiath_rms_norm_rope_neox_per_head_mrope(
                c.q.as_ptr(), d_qn.as_ptr(), d_pos.as_ptr(), d_sec.as_ptr(), c.q.as_mut_ptr(),
                1, NH as i32, HD as i32, NROT, THETA, EPS), 0);
            assert_eq!(elementwise::laiath_rms_norm_rope_neox_per_head_mrope(
                c.k.as_ptr(), d_kn.as_ptr(), d_pos.as_ptr(), d_sec.as_ptr(), c.k.as_mut_ptr(),
                1, NKV as i32, HD as i32, NROT, THETA, EPS), 0);
            assert_eq!(elementwise::laiath_kv_write_pos_bf16_paged(
                c.kp.as_mut_ptr(), d_bt.as_ptr(), 0, NB as i32, PAGE as i32, pos as i32, KVS as i32, c.k.as_ptr()), 0);
            assert_eq!(elementwise::laiath_kv_write_pos_bf16_paged(
                c.vp.as_mut_ptr(), d_bt.as_ptr(), 0, NB as i32, PAGE as i32, pos as i32, KVS as i32, d_v.as_ptr()), 0);
            assert_eq!(laiath_qwen4exp_idx_kwrite_pool_m(
                c.ip.as_mut_ptr(), d_bt.as_ptr(), 0, NB as i32, PAGE as i32, pos as i32, 1,
                d_ikr.as_ptr(), d_ikn.as_ptr(), NROT, THETA, EPS), 0);
        }
        // Fused glue + pool-only at pos % 4 == 3.
        let f = side(&gpu, &h);
        unsafe {
            assert_eq!(laiath_qwen4moe_fa_decode_glue(
                d_qg.as_ptr(), f.q.as_mut_ptr(), f.gate.as_mut_ptr(), f.k.as_mut_ptr(), d_v.as_ptr(),
                d_qn.as_ptr(), d_kn.as_ptr(), d_pos.as_ptr(), d_sec.as_ptr(),
                f.kp.as_mut_ptr(), f.vp.as_mut_ptr(), d_bt.as_ptr(), 0, NB as i32, PAGE as i32, pos as i32,
                d_ikr.as_ptr(), f.ip.as_mut_ptr(), NH as i32, NKV as i32, HD as i32, NROT, THETA, EPS), 0);
            if pos % 4 == 3 {
                assert_eq!(laiath_qwen4exp_idx_pool_m(
                    f.ip.as_mut_ptr(), d_bt.as_ptr(), 0, NB as i32, PAGE as i32, pos as i32, 1,
                    d_ikn.as_ptr(), NROT, THETA, EPS), 0);
            }
        }
        gpu.sync();

        let tag = format!("pos {pos} mrope_pos {mrope_pos}");
        let (cq, fq) = (d2h(&c.q, NH * HD), d2h(&f.q, NH * HD));
        assert!(cq.iter().all(|x| x.is_finite()), "{tag}: chain q not finite");
        assert_eq!(f32_bits(&fq), f32_bits(&cq), "{tag}: q differs");
        assert_eq!(f32_bits(&d2h(&f.gate, NH * HD)), f32_bits(&d2h(&c.gate, NH * HD)), "{tag}: gate differs");
        assert_eq!(f32_bits(&d2h(&f.k, NKV * HD)), f32_bits(&d2h(&c.k, NKV * HD)), "{tag}: k differs");
        let (ckp, fkp) = (d2h(&c.kp, rows * KVS), d2h(&f.kp, rows * KVS));
        assert_ne!(ckp, h.kp, "{tag}: chain K pool unchanged");
        assert_eq!(fkp, ckp, "{tag}: K pool differs");
        let (cvp, fvp) = (d2h(&c.vp, rows * KVS), d2h(&f.vp, rows * KVS));
        assert_ne!(cvp, h.vp, "{tag}: chain V pool unchanged");
        assert_eq!(fvp, cvp, "{tag}: V pool differs");
        let (cip, fip) = (d2h(&c.ip, rows * IDX_ROW), d2h(&f.ip, rows * IDX_ROW));
        assert_eq!(fip, cip, "{tag}: index pool differs");
        // The pooled half of row(pos) changes only at pos % 4 == 3.
        let r = (bt[pos / PAGE] as usize) * PAGE + pos % PAGE;
        let pooled_changed = cip[r * IDX_ROW + IDX_D..(r + 1) * IDX_ROW] != h.ip[r * IDX_ROW + IDX_D..(r + 1) * IDX_ROW];
        assert_eq!(pooled_changed, pos % 4 == 3, "{tag}: pooled half change != (pos % 4 == 3)");
        println!("{tag}: q/gate/k/K/V/idx pools bit-identical");
    }

    // Argument errors launch nothing.
    let z = gpu.alloc::<f32>(16).unwrap();
    let zu = gpu.alloc::<u16>(16).unwrap();
    let call = |hd: i32, nrot: i32, page: i32, nb: i32, pos: i32| unsafe {
        laiath_qwen4moe_fa_decode_glue(
            z.as_ptr(), z.as_mut_ptr(), z.as_mut_ptr(), z.as_mut_ptr(), z.as_ptr(), z.as_ptr(), z.as_ptr(),
            d_bt.as_ptr(), d_sec.as_ptr(), zu.as_mut_ptr(), zu.as_mut_ptr(), d_bt.as_ptr(), 0, nb, page, pos,
            z.as_ptr(), zu.as_mut_ptr(), NH as i32, NKV as i32, hd, nrot, THETA, EPS)
    };
    assert_eq!(call(128, 64, 64, 8, 0), -1);
    assert_eq!(call(256, 32, 64, 8, 0), -1);
    assert_eq!(call(256, 64, 0, 8, 0), -2);
    assert_eq!(call(256, 64, 62, 8, 0), -2);
    assert_eq!(call(256, 64, 64, 8, -1), -3);
    assert_eq!(call(256, 64, 64, 8, 512), -4);
    println!("*** PASS (qwen4moe fa_decode_glue == six-launch chain, bit-identical) ***");
}
