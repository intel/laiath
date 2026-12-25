// Copyright (C) 2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0

//! qwen4moe decode GDN input projections fused kernel (`laiath_qwen4moe_gdn_inproj_decode`,
//! sycl/esimd_qwen4moe_gdn_inproj.cpp) against the four Q8_0 SOA matvec launches it replaces in
//! forward/qwen4moe_gdn.rs (`laiath_esimd_dequant_matvec_q8_0_soa_aosparity_esimd` for qkv 8192,
//! alpha 32, beta 32, gate 4096 rows over the same x[2048]), each projection in its own
//! allocation as in the model, plus the bad-argument contract (-4 without a launch).
//!
//! Needs a GPU (fails at `GpuDevice::init` otherwise, never self-skips).
//! Run:
//!   cargo test -p laiath-kernels --features sycl --release --test gpu_qwen4moe_gdn_inproj_test -- --nocapture

#![cfg(feature = "sycl")]

use laiath_kernels::dequant::laiath_esimd_dequant_matvec_q8_0_soa_aosparity_esimd;
use laiath_kernels::gpu::{DeviceBuffer, GpuDevice};
use laiath_kernels::qwen4moe::{laiath_qwen4moe_gdn_inproj_decode, GDN_INPROJ_DECODE_SHAPE};

const K: usize = 2048;
const NB: usize = K / 32;
const N_QKV: usize = 8192;
const N_AB: usize = 32;
const N_GATE: usize = 4096;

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

/// One Q8_0 SOA projection: fp16 scales [rows * 64] and int8 values [rows * 2048].
struct Proj {
    rows: usize,
    sc: DeviceBuffer<u16>,
    va: DeviceBuffer<i8>,
}

fn make_proj(gpu: &GpuDevice, rng: &mut Rng, rows: usize) -> Proj {
    // fp16 scales in [2^-8, 2^-5) with random sign: exponent field 7..10.
    let sc_h: Vec<u16> = (0..rows * NB)
        .map(|_| {
            let r = rng.next();
            let sign = ((r >> 63) as u16) << 15;
            let exp = (7 + ((r >> 32) % 3) as u16) << 10;
            sign | exp | ((r >> 8) as u16 & 0x3FF)
        })
        .collect();
    let va_h: Vec<i8> = (0..rows * K).map(|_| (rng.next() >> 56) as u8 as i8).collect();
    let sc = gpu.alloc::<u16>(rows * NB).unwrap();
    sc.copy_from_host(&sc_h).unwrap();
    let va = gpu.alloc::<i8>(rows * K).unwrap();
    va.copy_from_host(&va_h).unwrap();
    Proj { rows, sc, va }
}

fn compare(name: &str, got: &[f32], want: &[f32]) {
    let mut max_abs = 0f32;
    let mut max_rel = 0f32;
    for (a, b) in got.iter().zip(want) {
        assert!(a.is_finite(), "{name}: non-finite fused output");
        let d = (a - b).abs();
        max_abs = max_abs.max(d);
        max_rel = max_rel.max(d / b.abs().max(1e-3));
    }
    println!("GDN-INPROJ {name}: fused vs chain max_abs={max_abs:e} max_rel={max_rel:e}");
    assert!(max_rel <= 1e-3, "{name}: fused differs from chain: max_abs {max_abs} max_rel {max_rel}");
}

#[laiath_test_macros::laiath_test(
    wl="ALL", suite="CI", tier="T2", status="active", needs_gpu="inference",
    model="model-agnostic", feature="M3-batching", exe="none", api="none",
    judgment="deterministic-assert",
)]
#[test]
fn qwen4moe_gdn_inproj_fused_matches_four_q8_0_matvecs() {
    assert_eq!(GDN_INPROJ_DECODE_SHAPE, (N_QKV, N_AB, N_GATE, K));
    let gpu = GpuDevice::init().expect("GPU init");
    let mut rng = Rng::new(0x6D4E_1A9F);
    let x_h: Vec<f32> = (0..K).map(|_| rng.unit() * 2.0).collect();
    let x = gpu.alloc::<f32>(K).unwrap();
    x.copy_from_host(&x_h).unwrap();
    let qkv = make_proj(&gpu, &mut rng, N_QKV);
    let alpha = make_proj(&gpu, &mut rng, N_AB);
    let beta = make_proj(&gpu, &mut rng, N_AB);
    let gate = make_proj(&gpu, &mut rng, N_GATE);
    let projs = [&qkv, &alpha, &beta, &gate];

    // Reference: the four launches of the shared f32 GDN decode path.
    let refs: Vec<DeviceBuffer<f32>> = projs.iter().map(|p| gpu.alloc::<f32>(p.rows).unwrap()).collect();
    for (p, r) in projs.iter().zip(&refs) {
        let rc = unsafe {
            laiath_esimd_dequant_matvec_q8_0_soa_aosparity_esimd(
                p.sc.as_ptr() as *const u8, p.va.as_ptr() as *const u8, x.as_ptr(), r.as_mut_ptr(),
                p.rows as i32, K as i32)
        };
        assert_eq!(rc, 0);
    }
    gpu.sync();

    let outs: Vec<DeviceBuffer<f32>> = projs.iter().map(|p| gpu.alloc::<f32>(p.rows).unwrap()).collect();
    let call = |n_qkv: usize, n_ab: usize, n_gate: usize, k: usize, xp: *const f32| unsafe {
        laiath_qwen4moe_gdn_inproj_decode(
            xp,
            qkv.sc.as_ptr(), qkv.va.as_ptr(), alpha.sc.as_ptr(), alpha.va.as_ptr(),
            beta.sc.as_ptr(), beta.va.as_ptr(), gate.sc.as_ptr(), gate.va.as_ptr(),
            outs[0].as_mut_ptr(), outs[1].as_mut_ptr(), outs[2].as_mut_ptr(), outs[3].as_mut_ptr(),
            n_qkv as i32, n_ab as i32, n_gate as i32, k as i32)
    };
    assert_eq!(call(N_QKV, N_AB, N_GATE, K, x.as_ptr()), 0);
    gpu.sync();

    for ((name, r), o) in ["qkv", "alpha", "beta", "gate"].iter().zip(&refs).zip(&outs) {
        let n = r.len();
        let mut want = vec![0f32; n];
        r.copy_to_host(&mut want).unwrap();
        let mut got = vec![0f32; n];
        o.copy_to_host(&mut got).unwrap();
        compare(name, &got, &want);
    }

    // Bad arguments: -4, no launch.
    assert_eq!(call(4096, N_AB, N_GATE, K, x.as_ptr()), -4);
    assert_eq!(call(N_QKV, 16, N_GATE, K, x.as_ptr()), -4);
    assert_eq!(call(N_QKV, N_AB, 2048, K, x.as_ptr()), -4);
    assert_eq!(call(N_QKV, N_AB, N_GATE, 1024, x.as_ptr()), -4);
    assert_eq!(call(N_QKV, N_AB, N_GATE, K, std::ptr::null()), -4);
    // x misaligned by one f32 (4 B, not 16 B aligned).
    assert_eq!(call(N_QKV, N_AB, N_GATE, K, unsafe { x.as_ptr().add(1) }), -4);
    println!("*** PASS (qwen4moe gdn_inproj fused) ***");
}
