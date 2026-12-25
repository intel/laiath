// Copyright (C) 2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0

//! KD2 (task 12-11-qwen38-flash-iq2-mtp, plan.md s12): which qwen4exp (Qwen3.8-Flash-Next IQ2_XS) ops on the MTP
//! verify path give, for m = 2..5 rows, a per-row result bit-identical to the decode (m = 1) kernel, and with
//! which m-row launch. Every check runs the decode kernel once per row (the AR reference: the exact kernel
//! `decode_step_qwen4exp` reaches) and one m-row launch on the same rows, and compares f32 bits.
//!
//! Synthetic data at the trunk shapes (hidden 2560, hc 4 x 2560, low rank 320, GDN 16/48 heads x 128, conv 4,
//! MoE 512 / top-10 / ffn 640, vocab 248320). Each line `KD2-ROW op=<op> shape=<s> m=<m> cand=<launch>
//! identical=<bool> ndiff=<n> maxabs=<x>` is one cell of the KD2 table
//! (`.laiath/tasks/12-11-qwen38-flash-iq2-mtp/scope/kd2-verify-mrow.md`). Rows marked `ref=prefill` show the
//! route the prefill body takes today (informational, not asserted): they are why the variant is needed.
//!
//! Run (box with a GPU):
//!   cargo test --release -p laiath-kernels --features sycl --test gpu_qwen4exp_mrow_test -- --nocapture --test-threads=1

#![cfg(feature = "sycl")]

use laiath_kernels::bf16w::{laiath_bf16w_gemm_dpas_f32io, laiath_bf16w_matvec_f32io_m};
use laiath_kernels::dequant::{
    laiath_esimd_dequant_matvec_q6_k, laiath_esimd_dequant_matvec_q6_k_soa_aosparity,
    laiath_esimd_dequant_matvec_q6_k_soa_aosparity_m, laiath_esimd_dequant_matvec_q8_0,
    laiath_esimd_dequant_matvec_q8_0_soa_aosparity_esimd, laiath_esimd_dequant_matvec_q8_0_soa_aosparity_esimd_m,
};
use laiath_kernels::dequant_iq::{
    laiath_dequant_matvec_iq3_s, laiath_dequant_matvec_iq4_nl, laiath_dequant_matvec_iq4_xs,
    laiath_dequant_matvec_iq_m, laiath_onednn_prefill_dense_iq_f32in,
};
use laiath_kernels::dequant_iq2::laiath_esimd_moe_gate_up_swiglu_iq_grouped;
use laiath_kernels::dequant_q2_0::{
    laiath_esimd_dequant_matvec_q2_0, laiath_esimd_dequant_matvec_q2_0_m,
    laiath_esimd_dequant_matvec_q2_0_scattered_m,
};
use laiath_kernels::elementwise as ew;
use laiath_kernels::elementwise_q4_0 as ew4;
use laiath_kernels::gated_delta_net::laiath_esimd_gated_delta_net;
use laiath_kernels::gpu::{DeviceBuffer, GpuDevice};
use laiath_kernels::hc_mix as k5;
use laiath_kernels::ple::laiath_ple_mix_f32;
use laiath_kernels::qwen4exp_indexer::{
    laiath_qwen4exp_idx_kwrite_pool_m, laiath_qwen4exp_idx_q_prep_m, laiath_qwen4exp_idx_score2_m,
    laiath_qwen4exp_idx_score_m, laiath_qwen4exp_idx_select2_m, laiath_qwen4exp_idx_select_m,
    laiath_qwen4exp_sparse_fa_m, n_sel, sel_stride, sparse_fa_scratch_floats,
};
use std::time::Instant;

const HIDDEN: usize = 2560;
const HC: usize = 4;
const WIDE: usize = HC * HIDDEN;
const LOW: usize = 320;
const M_LIST: [usize; 4] = [2, 3, 4, 5];
/// Slack on the `KD2-TIME` sanity bound: the m-row time may exceed the m-launch loop by at most 15 %. The times are
/// host wall clock (best of 3 x 30 iterations) on shared CI GPUs, where a near-parity shape (sparse FA at ctx ~2100,
/// speedup 0.99-1.03) flips a strict `<` on noise; the bit-identity checks stay exact.
const KD2_TIME_SLACK: f64 = 1.15;

fn lcg(s: &mut u64) -> u64 {
    *s = s.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
    *s
}
fn unit(s: &mut u64) -> f32 {
    ((lcg(s) >> 11) as f64 / (1u64 << 53) as f64 * 2.0 - 1.0) as f32
}
fn f32s(n: usize, scale: f32, seed: u64) -> Vec<f32> {
    let mut s = seed | 1;
    (0..n).map(|_| unit(&mut s) * scale).collect()
}
fn bytes(n: usize, seed: u64) -> Vec<u8> {
    let mut s = seed | 1;
    (0..n).map(|_| (lcg(&mut s) >> 33) as u8).collect()
}
/// f16 bits in [1e-3, 1e-2] (non power of two).
fn f16_small(s: &mut u64) -> u16 {
    let v = 1e-3f32 + ((lcg(s) >> 40) as f32 / (1u64 << 24) as f32) * 9e-3;
    half::f16::from_f32(v).to_bits() | 1
}
fn bf16_bits(v: f32) -> u16 {
    let u = v.to_bits();
    ((u + 0x7FFF + ((u >> 16) & 1)) >> 16) as u16
}

fn up<T: Copy>(gpu: &GpuDevice, v: &[T]) -> DeviceBuffer<T> {
    let b = gpu.alloc::<T>(v.len().max(1)).expect("alloc");
    b.copy_from_host(v).expect("h2d");
    b
}
fn down(gpu: &GpuDevice, b: &DeviceBuffer<f32>, n: usize) -> Vec<f32> {
    gpu.sync();
    let mut v = vec![0f32; b.len()];
    b.copy_to_host(&mut v).expect("d2h");
    v.truncate(n);
    v
}
fn zeros(gpu: &GpuDevice, n: usize) -> DeviceBuffer<f32> {
    up(gpu, &vec![0f32; n])
}

/// Bit compare: (count of differing floats, max |a - b| over the finite pairs).
fn cmp(a: &[f32], b: &[f32]) -> (usize, f32) {
    assert_eq!(a.len(), b.len());
    let mut n = 0usize;
    let mut mx = 0f32;
    for (x, y) in a.iter().zip(b) {
        if x.to_bits() != y.to_bits() {
            n += 1;
            let d = (x - y).abs();
            if d.is_finite() && d > mx {
                mx = d;
            }
        }
    }
    (n, mx)
}

/// Collects the table rows of one test; `expect` rows that differ are failures.
struct Table {
    fails: Vec<String>,
}
impl Table {
    fn new() -> Self {
        Self { fails: Vec::new() }
    }
    #[allow(clippy::too_many_arguments)]
    fn row(&mut self, op: &str, shape: &str, m: usize, cand: &str, got: &[f32], want: &[f32], expect: bool) {
        assert!(want.iter().all(|v| v.is_finite()), "{op} {shape} m={m}: non-finite reference (bad synthetic data)");
        let (n, mx) = cmp(got, want);
        let tag = if expect { "" } else { " ref=prefill" };
        println!(
            "KD2-ROW op={op} shape={shape} m={m} cand={cand} identical={} ndiff={n}/{} maxabs={mx:e}{tag}",
            n == 0,
            want.len()
        );
        if expect && n != 0 {
            self.fails.push(format!("{op} {shape} m={m} cand={cand}: {n} floats differ (max {mx:e})"));
        }
    }
    fn finish(self, name: &str) {
        assert!(self.fails.is_empty(), "{name} failures:\n{}", self.fails.join("\n"));
    }
}

// ---------------------------------------------------------------------------------------------------------
// IQ4_XS / IQ3_S / IQ4_NL dense projections and the IQ4_XS LM head.
// ---------------------------------------------------------------------------------------------------------

/// Random IQ blocks with the leading f16 `d` of each block set small and finite.
fn iq_weight(dtype: i32, nrows: usize, ncols: usize, seed: u64) -> Vec<u8> {
    let (be, bb) = match dtype {
        20 => (32usize, 18usize),
        21 => (256, 110),
        23 => (256, 136),
        _ => unreachable!(),
    };
    let nblk = nrows * ncols / be;
    let mut w = bytes(nblk * bb, seed);
    let mut s = seed ^ 0x5555;
    for b in 0..nblk {
        let d = f16_small(&mut s).to_le_bytes();
        w[b * bb] = d[0];
        w[b * bb + 1] = d[1];
    }
    w
}

unsafe fn iq_decode(dtype: i32, w: *const u8, x: *const f32, y: *mut f32, nrows: i32, ncols: i32) -> i32 {
    match dtype {
        20 => unsafe { laiath_dequant_matvec_iq4_nl(w, x, y, nrows, ncols) },
        21 => unsafe { laiath_dequant_matvec_iq3_s(w, x, y, nrows, ncols) },
        _ => unsafe { laiath_dequant_matvec_iq4_xs(w, x, y, nrows, ncols) },
    }
}

fn dname(dtype: i32) -> &'static str {
    match dtype {
        20 => "IQ4_NL",
        21 => "IQ3_S",
        _ => "IQ4_XS",
    }
}

#[laiath_test_macros::laiath_test(
    wl = "ALL",
    suite = "CI",
    tier = "T2",
    status = "active",
    needs_gpu = "inference",
    model = "model-agnostic",
    feature = "M5-spec-decode",
    exe = "none",
    api = "none",
    judgment = "deterministic-assert"
)]
#[test]
fn kd2_iq_dense_mrow_bit_identical() {
    let gpu = GpuDevice::init().expect("GPU init");
    let mut t = Table::new();
    // (dtype, nrows, ncols, site)
    let shapes: &[(i32, usize, usize, &str)] = &[
        (23, 10240, 2560, "gdn.attn_qkv"),
        (23, 6144, 2560, "gdn.attn_gate"),
        (23, 2560, 6144, "gdn.ssm_out|fa.attn_output"),
        (23, 12288, 2560, "fa.attn_q"),
        (23, 512, 2560, "fa.attn_k|v"),
        (23, 640, 2560, "shexp.gate|up"),
        (21, 10240, 2560, "gdn.attn_qkv"),
        (21, 6144, 2560, "gdn.attn_gate"),
        (21, 2560, 6144, "gdn.ssm_out|fa.attn_output"),
        (21, 12288, 2560, "fa.attn_q"),
        (21, 512, 2560, "fa.attn_k"),
        (21, 640, 2560, "shexp.gate|up"),
        (20, 2560, 640, "shexp.down"),
        (23, 248320, 2560, "lm_head"),
    ];
    for (si, &(dt, nr, nc, site)) in shapes.iter().enumerate() {
        let w = up(&gpu, &iq_weight(dt, nr, nc, 0x1000 + si as u64));
        let x = up(&gpu, &f32s(5 * nc, 1.0, 0x2000 + si as u64));
        let yd = zeros(&gpu, 5 * nr);
        for r in 0..5 {
            let rc = unsafe { iq_decode(dt, w.as_ptr(), x.as_ptr().add(r * nc), yd.as_mut_ptr().add(r * nr), nr as i32, nc as i32) };
            assert_eq!(rc, 0, "decode rc {site}");
        }
        let want = down(&gpu, &yd, 5 * nr);
        let shape = format!("{}[{nr}x{nc}]:{site}", dname(dt));
        for &m in &M_LIST {
            let ym = zeros(&gpu, m * nr);
            let rc = unsafe { laiath_dequant_matvec_iq_m(dt, w.as_ptr(), x.as_ptr(), ym.as_mut_ptr(), m as i32, nr as i32, nc as i32) };
            assert_eq!(rc, 0, "iq_m rc {site} m={m}");
            t.row("iq_matvec", &shape, m, "laiath_dequant_matvec_iq_m", &down(&gpu, &ym, m * nr), &want[..m * nr], true);
            // Today's prefill route at m > 1 (quant_matvec_batched_g, grain 256): the oneDNN bf16 arm.
            if nr < 200_000 {
                let yo = zeros(&gpu, m * nr);
                let rc = unsafe {
                    laiath_onednn_prefill_dense_iq_f32in(dt, w.as_ptr(), x.as_ptr(), yo.as_mut_ptr(), m as i32, nr as i32, nc as i32, 256)
                };
                if rc == 0 {
                    t.row("iq_matvec", &shape, m, "onednn_iq_f32in_g256", &down(&gpu, &yo, m * nr), &want[..m * nr], false);
                } else {
                    println!("KD2-ROW op=iq_matvec shape={shape} m={m} cand=onednn_iq_f32in_g256 rc={rc} ref=prefill");
                }
            }
        }
        // m = 1 is the decode entry itself; m = 6 / 9 bounds.
        let y1 = zeros(&gpu, nr);
        assert_eq!(unsafe { laiath_dequant_matvec_iq_m(dt, w.as_ptr(), x.as_ptr(), y1.as_mut_ptr(), 1, nr as i32, nc as i32) }, 0);
        t.row("iq_matvec", &shape, 1, "laiath_dequant_matvec_iq_m", &down(&gpu, &y1, nr), &want[..nr], true);
        assert_eq!(unsafe { laiath_dequant_matvec_iq_m(dt, w.as_ptr(), x.as_ptr(), y1.as_mut_ptr(), 9, nr as i32, nc as i32) }, -4);
        assert_eq!(unsafe { laiath_dequant_matvec_iq_m(dt, w.as_ptr(), x.as_ptr(), y1.as_mut_ptr(), 0, nr as i32, nc as i32) }, -4);
    }
    // Bad dtype / shape guards.
    let w = up(&gpu, &iq_weight(23, 16, 256, 7));
    let x = up(&gpu, &f32s(2 * 256, 1.0, 8));
    let y = zeros(&gpu, 32);
    assert_eq!(unsafe { laiath_dequant_matvec_iq_m(22, w.as_ptr(), x.as_ptr(), y.as_mut_ptr(), 2, 16, 256) }, -4);
    assert_eq!(unsafe { laiath_dequant_matvec_iq_m(23, w.as_ptr(), x.as_ptr(), y.as_mut_ptr(), 2, 16, 255) }, -4);
    t.finish("kd2_iq_dense_mrow_bit_identical");
}

/// Micro-benchmark: one m = 5 launch vs 5 decode launches (weights rotated over 3 copies so a call does not
/// hit L2 from the previous one). Print-only plus a sanity bound (m-row must not be slower than the loop).
#[laiath_test_macros::laiath_test(
    wl = "ALL",
    suite = "CI",
    tier = "T2",
    status = "active",
    needs_gpu = "inference",
    model = "model-agnostic",
    feature = "M5-spec-decode",
    exe = "none",
    api = "none",
    judgment = "deterministic-assert"
)]
#[test]
fn kd2_iq_mrow_timing() {
    let gpu = GpuDevice::init().expect("GPU init");
    // Every per-layer IQ projection shape of the verify trunk (GDN attn_qkv / attn_gate / ssm_out, FA attn_q /
    // attn_output) plus the LM head, at m = 2, 3 (the k = 2 MTP verify) and 5.
    let shapes: &[(i32, usize, usize, &str)] = &[
        (23, 10240, 2560, "gdn.attn_qkv"),
        (23, 6144, 2560, "gdn.attn_gate"),
        (23, 2560, 6144, "gdn.ssm_out"),
        (23, 12288, 2560, "fa.attn_q"),
        (21, 10240, 2560, "gdn.attn_qkv"),
        (21, 6144, 2560, "gdn.attn_gate"),
        (21, 2560, 6144, "gdn.ssm_out"),
        (23, 248320, 2560, "lm_head"),
    ];
    for &(dt, nr, nc, site) in shapes {
        let copies = if nr > 100_000 { 2 } else { 3 };
        let ws: Vec<DeviceBuffer<u8>> = (0..copies).map(|c| up(&gpu, &iq_weight(dt, nr, nc, 0x3000 + c as u64))).collect();
        let x = up(&gpu, &f32s(5 * nc, 1.0, 0x4000));
        let y = zeros(&gpu, 5 * nr);
        let iters = 20usize;
        for m in [2usize, 3, 5] {
            let time = |mrow: bool| -> f64 {
                for _ in 0..3 {
                    for w in &ws {
                        unsafe {
                            if mrow {
                                laiath_dequant_matvec_iq_m(dt, w.as_ptr(), x.as_ptr(), y.as_mut_ptr(), m as i32, nr as i32, nc as i32);
                            } else {
                                for r in 0..m {
                                    iq_decode(dt, w.as_ptr(), x.as_ptr().add(r * nc), y.as_mut_ptr().add(r * nr), nr as i32, nc as i32);
                                }
                            }
                        }
                    }
                }
                gpu.sync();
                let t0 = Instant::now();
                for i in 0..iters {
                    let w = &ws[i % copies];
                    unsafe {
                        if mrow {
                            assert_eq!(laiath_dequant_matvec_iq_m(dt, w.as_ptr(), x.as_ptr(), y.as_mut_ptr(), m as i32, nr as i32, nc as i32), 0);
                        } else {
                            for r in 0..m {
                                assert_eq!(iq_decode(dt, w.as_ptr(), x.as_ptr().add(r * nc), y.as_mut_ptr().add(r * nr), nr as i32, nc as i32), 0);
                            }
                        }
                    }
                }
                gpu.sync();
                t0.elapsed().as_secs_f64() * 1e6 / iters as f64
            };
            // Best of 3 alternating trials (the first launches after an allocation are slow).
            let (mut loop_us, mut mrow_us) = (f64::MAX, f64::MAX);
            for _ in 0..3 {
                loop_us = loop_us.min(time(false));
                mrow_us = mrow_us.min(time(true));
            }
            println!(
                "KD2-TIME op=iq_matvec shape={}[{nr}x{nc}]:{site} m={m} loop_us={loop_us:.1} mrow_us={mrow_us:.1} speedup={:.2}",
                dname(dt),
                loop_us / mrow_us
            );
            assert!(
                mrow_us < loop_us * KD2_TIME_SLACK,
                "{site} m={m}: m-row ({mrow_us:.1} us) slower than {m} decode launches ({loop_us:.1} us) by more than the {slack} noise slack",
                slack = KD2_TIME_SLACK
            );
        }
    }
}

// ---------------------------------------------------------------------------------------------------------
// BF16 matvecs (hc down/up, PLE key/value, indexer q/k, ssm_alpha/beta), f32 router, Q2_0 / Q8_0 / Q6_K.
// ---------------------------------------------------------------------------------------------------------

#[laiath_test_macros::laiath_test(
    wl = "ALL",
    suite = "CI",
    tier = "T2",
    status = "active",
    needs_gpu = "inference",
    model = "model-agnostic",
    feature = "M5-spec-decode",
    exe = "none",
    api = "none",
    judgment = "deterministic-assert"
)]
#[test]
fn kd2_dense_reuse_mrow_bit_identical() {
    let gpu = GpuDevice::init().expect("GPU init");
    let mut t = Table::new();

    // BF16 weights: decode = laiath_bf16w_matvec_f32io_m(m = 1) (bf16_matvec_wrap / hc_bcde decode).
    for (si, &(nr, nc, site)) in [
        (LOW, WIDE, "hc.down"),
        (WIDE, LOW, "hc.up"),
        (WIDE, HIDDEN, "ple.key"),
        (HIDDEN, HIDDEN, "ple.value"),
        (512usize, HIDDEN, "idx.q_proj"),
        (128, HIDDEN, "idx.k_proj"),
        (48, HIDDEN, "gdn.ssm_alpha|beta"),
    ]
    .iter()
    .enumerate()
    {
        let wv: Vec<u16> = f32s(nr * nc, 0.05, 0x5000 + si as u64).iter().map(|&v| bf16_bits(v)).collect();
        let w = up(&gpu, &wv);
        let x = up(&gpu, &f32s(5 * nc, 1.0, 0x6000 + si as u64));
        let yd = zeros(&gpu, 5 * nr);
        for r in 0..5 {
            let rc = unsafe {
                laiath_bf16w_matvec_f32io_m(w.as_ptr(), x.as_ptr().add(r * nc), yd.as_mut_ptr().add(r * nr), 1, nr as i32, nc as i32)
            };
            assert_eq!(rc, 0, "bf16 decode {site}");
        }
        let want = down(&gpu, &yd, 5 * nr);
        let shape = format!("BF16[{nr}x{nc}]:{site}");
        for &m in &M_LIST {
            let ym = zeros(&gpu, m * nr);
            assert_eq!(unsafe { laiath_bf16w_matvec_f32io_m(w.as_ptr(), x.as_ptr(), ym.as_mut_ptr(), m as i32, nr as i32, nc as i32) }, 0);
            t.row("bf16_matvec", &shape, m, "laiath_bf16w_matvec_f32io_m", &down(&gpu, &ym, m * nr), &want[..m * nr], true);
            let yg = zeros(&gpu, m * nr);
            assert_eq!(unsafe { laiath_bf16w_gemm_dpas_f32io(w.as_ptr(), x.as_ptr(), yg.as_mut_ptr(), m as i32, nr as i32, nc as i32) }, 0);
            t.row("bf16_matvec", &shape, m, "bf16w_gemm_dpas_f32io", &down(&gpu, &yg, m * nr), &want[..m * nr], false);
        }
    }

    // f32 router (gate_inp + folded shexp gate row): decode = laiath_matvec_f32_batched(m = 1).
    {
        let (nr, nc) = (513usize, HIDDEN);
        let w = up(&gpu, &f32s(nr * nc, 0.05, 0x7000));
        let x = up(&gpu, &f32s(5 * nc, 1.0, 0x7001));
        let yd = zeros(&gpu, 5 * nr);
        for r in 0..5 {
            assert_eq!(unsafe { ew4::laiath_matvec_f32_batched(w.as_ptr(), x.as_ptr().add(r * nc), yd.as_mut_ptr().add(r * nr), 1, nr as i32, nc as i32) }, 0);
        }
        let want = down(&gpu, &yd, 5 * nr);
        for &m in &M_LIST {
            let ym = zeros(&gpu, m * nr);
            assert_eq!(unsafe { ew4::laiath_matvec_f32_batched(w.as_ptr(), x.as_ptr(), ym.as_mut_ptr(), m as i32, nr as i32, nc as i32) }, 0);
            t.row("router_f32", "F32[513x2560]:moe.gate_inp+shexp_row", m, "laiath_matvec_f32_batched", &down(&gpu, &ym, m * nr), &want[..m * nr], true);
        }
    }

    // Q2_0 shexp down [2560 x 640]: decode = laiath_esimd_dequant_matvec_q2_0.
    {
        let (nr, nc) = (HIDDEN, 640usize);
        let nb = nr * nc / 64;
        let mut wv = bytes(nb * 18, 0x8000);
        let mut s = 0x8001u64;
        for b in 0..nb {
            let d = f16_small(&mut s).to_le_bytes();
            wv[b * 18] = d[0];
            wv[b * 18 + 1] = d[1];
        }
        let w = up(&gpu, &wv);
        let x = up(&gpu, &f32s(5 * nc, 1.0, 0x8002));
        let yd = zeros(&gpu, 5 * nr);
        for r in 0..5 {
            assert_eq!(unsafe { laiath_esimd_dequant_matvec_q2_0(w.as_ptr(), x.as_ptr().add(r * nc), yd.as_mut_ptr().add(r * nr), nr as i32, nc as i32) }, 0);
        }
        let want = down(&gpu, &yd, 5 * nr);
        for &m in &M_LIST {
            let ym = zeros(&gpu, m * nr);
            assert_eq!(unsafe { laiath_esimd_dequant_matvec_q2_0_m(w.as_ptr(), x.as_ptr(), ym.as_mut_ptr(), m as i32, nr as i32, nc as i32) }, 0);
            t.row("q2_0_matvec", "Q2_0[2560x640]:shexp.down", m, "laiath_esimd_dequant_matvec_q2_0_m", &down(&gpu, &ym, m * nr), &want[..m * nr], true);
        }
    }

    // Q8_0 shexp down [2560 x 640]: decode = AOS esimd q8_0 (== SOA aosparity_esimd, the kq_soa route).
    {
        let (nr, nc) = (HIDDEN, 640usize);
        let nb = nr * nc / 32;
        let mut s = 0x9000u64;
        let sc: Vec<u16> = (0..nb).map(|_| f16_small(&mut s)).collect();
        let va = bytes(nr * nc, 0x9001);
        let mut aos = Vec::with_capacity(nb * 34);
        for b in 0..nb {
            aos.extend_from_slice(&sc[b].to_le_bytes());
            aos.extend_from_slice(&va[b * 32..b * 32 + 32]);
        }
        let sc_b: Vec<u8> = sc.iter().flat_map(|v| v.to_le_bytes()).collect();
        let (wa, ws, wq) = (up(&gpu, &aos), up(&gpu, &sc_b), up(&gpu, &va));
        let x = up(&gpu, &f32s(5 * nc, 1.0, 0x9002));
        let (yd, ys) = (zeros(&gpu, 5 * nr), zeros(&gpu, 5 * nr));
        for r in 0..5 {
            assert_eq!(unsafe { laiath_esimd_dequant_matvec_q8_0(wa.as_ptr(), x.as_ptr().add(r * nc), yd.as_mut_ptr().add(r * nr), nr as i32, nc as i32) }, 0);
            assert_eq!(unsafe { laiath_esimd_dequant_matvec_q8_0_soa_aosparity_esimd(ws.as_ptr(), wq.as_ptr(), x.as_ptr().add(r * nc), ys.as_mut_ptr().add(r * nr), nr as i32, nc as i32) }, 0);
        }
        let want = down(&gpu, &yd, 5 * nr);
        let want_soa = down(&gpu, &ys, 5 * nr);
        t.row("q8_0_matvec", "Q8_0[2560x640]:shexp.down", 1, "aosparity_esimd(m=1)_vs_aos", &want_soa, &want, true);
        for &m in &M_LIST {
            let ym = zeros(&gpu, m * nr);
            assert_eq!(unsafe { laiath_esimd_dequant_matvec_q8_0_soa_aosparity_esimd_m(ws.as_ptr(), wq.as_ptr(), x.as_ptr(), ym.as_mut_ptr(), nr as i32, nc as i32, m as i32) }, 0);
            t.row("q8_0_matvec", "Q8_0[2560x640]:shexp.down", m, "q8_0_soa_aosparity_esimd_m", &down(&gpu, &ym, m * nr), &want[..m * nr], true);
        }
    }

    // Q6_K: decode = AOS esimd q6_k (== SOA aosparity, the kq_soa route).
    for (si, &(nr, nc, site)) in [
        (6144usize, HIDDEN, "gdn.attn_gate"),
        (HIDDEN, 6144usize, "gdn.ssm_out|fa.attn_output"),
        (512, HIDDEN, "fa.attn_k|v"),
        (640, HIDDEN, "shexp.gate|up"),
    ]
    .iter()
    .enumerate()
    {
        let nb = nr * nc / 256;
        let ql = bytes(nb * 128, 0xA000 + si as u64);
        let qh = bytes(nb * 64, 0xA100 + si as u64);
        let scb = bytes(nb * 16, 0xA200 + si as u64);
        let mut s = 0xA300 + si as u64;
        let d: Vec<u8> = (0..nb).flat_map(|_| f16_small(&mut s).to_le_bytes()).collect();
        let mut aos = Vec::with_capacity(nb * 210);
        for b in 0..nb {
            aos.extend_from_slice(&ql[b * 128..b * 128 + 128]);
            aos.extend_from_slice(&qh[b * 64..b * 64 + 64]);
            aos.extend_from_slice(&scb[b * 16..b * 16 + 16]);
            aos.extend_from_slice(&d[b * 2..b * 2 + 2]);
        }
        let (wa, gql, gqh, gsc, gd) = (up(&gpu, &aos), up(&gpu, &ql), up(&gpu, &qh), up(&gpu, &scb), up(&gpu, &d));
        let x = up(&gpu, &f32s(5 * nc, 1.0, 0xA400 + si as u64));
        let (yd, ys) = (zeros(&gpu, 5 * nr), zeros(&gpu, 5 * nr));
        for r in 0..5 {
            assert_eq!(unsafe { laiath_esimd_dequant_matvec_q6_k(wa.as_ptr(), x.as_ptr().add(r * nc), yd.as_mut_ptr().add(r * nr), nr as i32, nc as i32) }, 0);
            assert_eq!(unsafe {
                laiath_esimd_dequant_matvec_q6_k_soa_aosparity(gql.as_ptr(), gqh.as_ptr(), gsc.as_ptr(), gd.as_ptr(), x.as_ptr().add(r * nc), ys.as_mut_ptr().add(r * nr), nr as i32, nc as i32)
            }, 0);
        }
        let want = down(&gpu, &yd, 5 * nr);
        let shape = format!("Q6_K[{nr}x{nc}]:{site}");
        t.row("q6_k_matvec", &shape, 1, "aosparity(m=1)_vs_aos", &down(&gpu, &ys, 5 * nr), &want, true);
        for &m in &M_LIST {
            // The _m entry is shape-gated to Qwen3.6 shapes (rc -2 elsewhere); the verify
            // route then loops the m1 aosparity entry per row (the decode kernel itself).
            let ym = zeros(&gpu, m * nr);
            let rc = unsafe {
                laiath_esimd_dequant_matvec_q6_k_soa_aosparity_m(gql.as_ptr(), gqh.as_ptr(), gsc.as_ptr(), gd.as_ptr(), x.as_ptr(), ym.as_mut_ptr(), nr as i32, nc as i32, m as i32)
            };
            if rc == 0 {
                t.row("q6_k_matvec", &shape, m, "q6_k_soa_aosparity_m", &down(&gpu, &ym, m * nr), &want[..m * nr], true);
            } else {
                assert_eq!(rc, -2, "q6_k_soa_aosparity_m: unexpected rc");
                for r in 0..m {
                    assert_eq!(unsafe {
                        laiath_esimd_dequant_matvec_q6_k_soa_aosparity(gql.as_ptr(), gqh.as_ptr(), gsc.as_ptr(), gd.as_ptr(), x.as_ptr().add(r * nc), ym.as_mut_ptr().add(r * nr), nr as i32, nc as i32)
                    }, 0);
                }
                t.row("q6_k_matvec", &shape, m, "m1_aosparity_loop(_m rc=-2)", &down(&gpu, &ym, m * nr), &want[..m * nr], true);
            }
        }
    }
    t.finish("kd2_dense_reuse_mrow_bit_identical");
}

// ---------------------------------------------------------------------------------------------------------
// Hyper-connection mix (K5), PLE mix (K7), elementwise MoE tail.
// ---------------------------------------------------------------------------------------------------------

#[laiath_test_macros::laiath_test(
    wl = "ALL",
    suite = "CI",
    tier = "T2",
    status = "active",
    needs_gpu = "inference",
    model = "model-agnostic",
    feature = "M5-spec-decode",
    exe = "none",
    api = "none",
    judgment = "deterministic-assert"
)]
#[test]
fn kd2_hc_ple_elementwise_mrow_bit_identical() {
    let gpu = GpuDevice::init().expect("GPU init");
    let mut t = Table::new();
    let eps = 1e-6f32;
    let gamma = up(&gpu, &f32s(WIDE, 0.5, 0xB000).iter().map(|v| 1.0 + v).collect::<Vec<_>>());
    let winj: Vec<u16> = f32s(WIDE * HC, 0.02, 0xB001).iter().map(|&v| bf16_bits(v)).collect();
    let winj = up(&gpu, &winj);
    for (mode, mname) in [(k5::HC_MODE_INIT, "INIT"), (k5::HC_MODE_COMBINE, "COMBINE"), (k5::HC_MODE_NORM_ONLY, "NORM_ONLY")] {
        let res0 = f32s(5 * WIDE, 1.0, 0xB010);
        let blk = up(&gpu, &f32s(5 * HIDDEN, 1.0, 0xB011));
        let inj = up(&gpu, &f32s(5 * HC, 0.5, 0xB012));
        let blk_p = if mode == k5::HC_MODE_NORM_ONLY { std::ptr::null() } else { blk.as_ptr() };
        // Decode: one row per launch.
        let (res_d, xn_d, io_d) = (up(&gpu, &res0), zeros(&gpu, 5 * WIDE), zeros(&gpu, 5 * HC));
        for r in 0..5 {
            let rc = unsafe {
                k5::laiath_esimd_hc_combine_norm(
                    mode, res_d.as_mut_ptr().add(r * WIDE), if blk_p.is_null() { blk_p } else { blk_p.add(r * HIDDEN) },
                    inj.as_ptr().add(r * HC), gamma.as_ptr(), winj.as_ptr(), xn_d.as_mut_ptr().add(r * WIDE),
                    std::ptr::null_mut(), io_d.as_mut_ptr().add(r * HC), 1, HC as i32, HIDDEN as i32, eps,
                )
            };
            assert_eq!(rc, 0, "hc_combine_norm decode {mname}");
        }
        let (wr, wx, wi) = (down(&gpu, &res_d, 5 * WIDE), down(&gpu, &xn_d, 5 * WIDE), down(&gpu, &io_d, 5 * HC));
        for &m in &M_LIST {
            let (res_m, xn_m, io_m) = (up(&gpu, &res0), zeros(&gpu, m * WIDE), zeros(&gpu, m * HC));
            let rc = unsafe {
                k5::laiath_esimd_hc_combine_norm(
                    mode, res_m.as_mut_ptr(), blk_p, inj.as_ptr(), gamma.as_ptr(), winj.as_ptr(), xn_m.as_mut_ptr(),
                    std::ptr::null_mut(), io_m.as_mut_ptr(), m as i32, HC as i32, HIDDEN as i32, eps,
                )
            };
            assert_eq!(rc, 0);
            let shape = format!("hc[{HC}x{HIDDEN}]:{mname}");
            t.row("hc_combine_norm.res", &shape, m, "laiath_esimd_hc_combine_norm(ntok=m)", &down(&gpu, &res_m, m * WIDE), &wr[..m * WIDE], true);
            t.row("hc_combine_norm.xn", &shape, m, "laiath_esimd_hc_combine_norm(ntok=m)", &down(&gpu, &xn_m, m * WIDE), &wx[..m * WIDE], true);
            t.row("hc_combine_norm.inj", &shape, m, "laiath_esimd_hc_combine_norm(ntok=m)", &down(&gpu, &io_m, m * HC), &wi[..m * HC], true);
        }
    }
    // Low-rank act (decode n = 320) and hc_pre (collapse).
    {
        let lo0 = f32s(5 * LOW, 2.0, 0xB020);
        let lo_d = up(&gpu, &lo0);
        for r in 0..5 {
            assert_eq!(unsafe { k5::laiath_esimd_hc_lowrank_act(lo_d.as_mut_ptr().add(r * LOW), std::ptr::null_mut(), LOW as i32, HC as i32) }, 0);
        }
        let want = down(&gpu, &lo_d, 5 * LOW);
        let xn = up(&gpu, &f32s(5 * WIDE, 1.0, 0xB021));
        let gate = up(&gpu, &f32s(5 * WIDE, 1.0, 0xB022));
        let od = zeros(&gpu, 5 * HIDDEN);
        for r in 0..5 {
            assert_eq!(unsafe {
                k5::laiath_esimd_hc_pre(xn.as_ptr().add(r * WIDE), gate.as_ptr().add(r * WIDE), od.as_mut_ptr().add(r * HIDDEN), std::ptr::null_mut(), 1, HC as i32, HIDDEN as i32)
            }, 0);
        }
        let want_pre = down(&gpu, &od, 5 * HIDDEN);
        for &m in &M_LIST {
            let lo_m = up(&gpu, &lo0);
            assert_eq!(unsafe { k5::laiath_esimd_hc_lowrank_act(lo_m.as_mut_ptr(), std::ptr::null_mut(), (m * LOW) as i32, HC as i32) }, 0);
            t.row("hc_lowrank_act", "lo[320]", m, "laiath_esimd_hc_lowrank_act(n=m*320)", &down(&gpu, &lo_m, m * LOW), &want[..m * LOW], true);
            let om = zeros(&gpu, m * HIDDEN);
            assert_eq!(unsafe { k5::laiath_esimd_hc_pre(xn.as_ptr(), gate.as_ptr(), om.as_mut_ptr(), std::ptr::null_mut(), m as i32, HC as i32, HIDDEN as i32) }, 0);
            t.row("hc_pre", "hc[4x2560]", m, "laiath_esimd_hc_pre(ntok=m)", &down(&gpu, &om, m * HIDDEN), &want_pre[..m * HIDDEN], true);
        }
    }
    // PLE mix (layer 1): m rows in one launch vs m launches in row order from the same conv state.
    {
        const CONV_K: i32 = 4;
        const DIL: i32 = 3;
        let state_n = WIDE * ((CONV_K as usize - 1) * DIL as usize);
        let key0 = f32s(5 * WIDE, 1.0, 0xB030);
        let val = up(&gpu, &f32s(5 * HIDDEN, 1.0, 0xB031));
        let res0 = f32s(5 * WIDE, 1.0, 0xB032);
        let (nk, nq, nc) = (
            up(&gpu, &f32s(WIDE, 0.3, 0xB033).iter().map(|v| 1.0 + v).collect::<Vec<_>>()),
            up(&gpu, &f32s(WIDE, 0.3, 0xB034).iter().map(|v| 1.0 + v).collect::<Vec<_>>()),
            up(&gpu, &f32s(WIDE, 0.3, 0xB035).iter().map(|v| 1.0 + v).collect::<Vec<_>>()),
        );
        let cw: Vec<u16> = f32s(WIDE * CONV_K as usize, 0.3, 0xB036).iter().map(|&v| half::f16::from_f32(v).to_bits()).collect();
        let cw = up(&gpu, &cw);
        let st0 = f32s(state_n, 1.0, 0xB037);
        let (kd, rd, sd, gd) = (up(&gpu, &key0), up(&gpu, &res0), up(&gpu, &st0), zeros(&gpu, 5 * HC));
        for r in 0..5 {
            assert_eq!(unsafe {
                laiath_ple_mix_f32(
                    kd.as_mut_ptr().add(r * WIDE), val.as_ptr().add(r * HIDDEN), rd.as_mut_ptr().add(r * WIDE),
                    nk.as_ptr(), nq.as_ptr(), nc.as_ptr(), cw.as_ptr(), sd.as_mut_ptr(), gd.as_mut_ptr().add(r * HC),
                    1, HC as i32, HIDDEN as i32, CONV_K, DIL, 1e-6,
                )
            }, 0, "ple decode");
        }
        let (wk, wr) = (down(&gpu, &kd, 5 * WIDE), down(&gpu, &rd, 5 * WIDE));
        // State after m decode rows, for each m.
        let mut wst = Vec::new();
        for m in 1..=5usize {
            let (k2, r2, s2, g2) = (up(&gpu, &key0), up(&gpu, &res0), up(&gpu, &st0), zeros(&gpu, 5 * HC));
            for r in 0..m {
                assert_eq!(unsafe {
                    laiath_ple_mix_f32(
                        k2.as_mut_ptr().add(r * WIDE), val.as_ptr().add(r * HIDDEN), r2.as_mut_ptr().add(r * WIDE),
                        nk.as_ptr(), nq.as_ptr(), nc.as_ptr(), cw.as_ptr(), s2.as_mut_ptr(), g2.as_mut_ptr().add(r * HC),
                        1, HC as i32, HIDDEN as i32, CONV_K, DIL, 1e-6,
                    )
                }, 0);
            }
            wst.push(down(&gpu, &s2, state_n));
        }
        for &m in &M_LIST {
            let (km, rm, sm, gm) = (up(&gpu, &key0), up(&gpu, &res0), up(&gpu, &st0), zeros(&gpu, m * HC));
            assert_eq!(unsafe {
                laiath_ple_mix_f32(
                    km.as_mut_ptr(), val.as_ptr(), rm.as_mut_ptr(), nk.as_ptr(), nq.as_ptr(), nc.as_ptr(), cw.as_ptr(),
                    sm.as_mut_ptr(), gm.as_mut_ptr(), m as i32, HC as i32, HIDDEN as i32, CONV_K, DIL, 1e-6,
                )
            }, 0);
            t.row("ple_mix.res", "ple[4x2560,k4,d3]", m, "laiath_ple_mix_f32(n_tokens=m)", &down(&gpu, &rm, m * WIDE), &wr[..m * WIDE], true);
            t.row("ple_mix.key", "ple[4x2560,k4,d3]", m, "laiath_ple_mix_f32(n_tokens=m)", &down(&gpu, &km, m * WIDE), &wk[..m * WIDE], true);
            t.row("ple_mix.state", "ple[4x2560,k4,d3]", m, "laiath_ple_mix_f32(n_tokens=m)", &down(&gpu, &sm, state_n), &wst[m - 1], true);
        }
    }
    // MoE / shexp tail elementwise: swiglu, sigmoid, scaled_add (m-row vs per row).
    {
        let f = 640usize;
        let g = up(&gpu, &f32s(5 * f, 3.0, 0xB040));
        let u = up(&gpu, &f32s(5 * f, 3.0, 0xB041));
        let od = zeros(&gpu, 5 * f);
        for r in 0..5 {
            assert_eq!(unsafe { ew4::laiath_esimd_swiglu(g.as_ptr().add(r * f), u.as_ptr().add(r * f), od.as_mut_ptr().add(r * f), f as i32) }, 0);
        }
        let want = down(&gpu, &od, 5 * f);
        let sv = up(&gpu, &f32s(5, 3.0, 0xB042));
        let sd = zeros(&gpu, 5);
        for r in 0..5 {
            assert_eq!(unsafe { ew4::laiath_sigmoid(sv.as_ptr().add(r), sd.as_mut_ptr().add(r), 1) }, 0);
        }
        let want_s = down(&gpu, &sd, 5);
        let base = f32s(5 * HIDDEN, 1.0, 0xB043);
        let src = up(&gpu, &f32s(5 * HIDDEN, 1.0, 0xB044));
        let ad = up(&gpu, &base);
        for r in 0..5 {
            assert_eq!(unsafe { ew4::laiath_scaled_add_ptr(ad.as_mut_ptr().add(r * HIDDEN), src.as_ptr().add(r * HIDDEN), sv.as_ptr().add(r), HIDDEN as i32) }, 0);
        }
        let want_a = down(&gpu, &ad, 5 * HIDDEN);
        for &m in &M_LIST {
            let om = zeros(&gpu, m * f);
            assert_eq!(unsafe { ew4::laiath_esimd_swiglu(g.as_ptr(), u.as_ptr(), om.as_mut_ptr(), (m * f) as i32) }, 0);
            t.row("swiglu", "shexp[640]", m, "laiath_esimd_swiglu(n=m*640)", &down(&gpu, &om, m * f), &want[..m * f], true);
            let sm = zeros(&gpu, m);
            assert_eq!(unsafe { ew4::laiath_sigmoid(sv.as_ptr(), sm.as_mut_ptr(), m as i32) }, 0);
            t.row("sigmoid", "shexp_gate[1]", m, "laiath_sigmoid(n=m)", &down(&gpu, &sm, m), &want_s[..m], true);
            let am = up(&gpu, &base);
            assert_eq!(unsafe { ew4::laiath_scaled_add_ptr_m(am.as_mut_ptr(), src.as_ptr(), sv.as_ptr(), m as i32, HIDDEN as i32) }, 0);
            t.row("scaled_add", "out[2560]", m, "laiath_scaled_add_ptr_m", &down(&gpu, &am, m * HIDDEN), &want_a[..m * HIDDEN], true);
        }
    }
    // Indexer q_prep (norm + RoPE of the 4 x 128 indexer q at pos0 + t).
    {
        let q0 = f32s(5 * 512, 1.0, 0xB050);
        let nrm = up(&gpu, &f32s(128, 0.3, 0xB051).iter().map(|v| 1.0 + v).collect::<Vec<_>>());
        let pos0 = 1234i32;
        let qd = up(&gpu, &q0);
        for r in 0..5 {
            assert_eq!(unsafe { laiath_qwen4exp_idx_q_prep_m(qd.as_mut_ptr().add(r * 512), nrm.as_ptr(), pos0 + r as i32, 1, 64, 1.0e7, 1e-6) }, 0);
        }
        let want = down(&gpu, &qd, 5 * 512);
        for &m in &M_LIST {
            let qm = up(&gpu, &q0);
            assert_eq!(unsafe { laiath_qwen4exp_idx_q_prep_m(qm.as_mut_ptr(), nrm.as_ptr(), pos0, m as i32, 64, 1.0e7, 1e-6) }, 0);
            t.row("idx_q_prep", "idx_q[4x128]", m, "laiath_qwen4exp_idx_q_prep_m(m)", &down(&gpu, &qm, m * 512), &want[..m * 512], true);
        }
    }
    t.finish("kd2_hc_ple_elementwise_mrow_bit_identical");
}

// ---------------------------------------------------------------------------------------------------------
// GDN core (36 layers): conv1d + SiLU + split/expand, gate/sigmoid, recurrence, gated RMSNorm.
// ---------------------------------------------------------------------------------------------------------

#[laiath_test_macros::laiath_test(
    wl = "ALL",
    suite = "CI",
    tier = "T2",
    status = "active",
    needs_gpu = "inference",
    model = "model-agnostic",
    feature = "M5-spec-decode",
    exe = "none",
    api = "none",
    judgment = "deterministic-assert"
)]
#[test]
fn kd2_gdn_core_mrow_bit_identical() {
    let gpu = GpuDevice::init().expect("GPU init");
    let mut t = Table::new();
    const NQK: usize = 16;
    const NV: usize = 48;
    const SK: usize = 128;
    const SV: usize = 128;
    const KC: usize = 4;
    let qkv_dim = 2 * NQK * SK + NV * SV; // 10240
    let vd = NV * SV; // 6144
    let qk_exp = NV * SK; // expanded q/k per row
    let w = up(&gpu, &f32s(qkv_dim * KC, 0.5, 0xC000));
    let qkv = up(&gpu, &f32s(5 * qkv_dim, 1.0, 0xC001));
    let st0 = f32s(qkv_dim * (KC - 1), 1.0, 0xC002);

    // Decode chain per row: conv1d_decode_silu (state ping-pong) + qkv_split_expand.
    let (sa, sb) = (up(&gpu, &st0), zeros(&gpu, qkv_dim * (KC - 1)));
    let conv = zeros(&gpu, qkv_dim);
    let (qd, kd, vdv) = (zeros(&gpu, 5 * qk_exp), zeros(&gpu, 5 * qk_exp), zeros(&gpu, 5 * vd));
    let mut states_after: Vec<Vec<f32>> = Vec::new();
    let (mut cur, mut nxt) = (&sa, &sb);
    for r in 0..5 {
        assert_eq!(unsafe { ew::laiath_conv1d_decode_silu(cur.as_ptr(), qkv.as_ptr().add(r * qkv_dim), w.as_ptr(), conv.as_mut_ptr(), nxt.as_mut_ptr(), qkv_dim as i32) }, 0);
        assert_eq!(unsafe {
            ew::laiath_qkv_split_expand(conv.as_ptr(), qd.as_mut_ptr().add(r * qk_exp), kd.as_mut_ptr().add(r * qk_exp), vdv.as_mut_ptr().add(r * vd), NQK as i32, NV as i32, SK as i32)
        }, 0);
        std::mem::swap(&mut cur, &mut nxt);
        states_after.push(down(&gpu, cur, qkv_dim * (KC - 1)));
    }
    let (wq, wk, wv) = (down(&gpu, &qd, 5 * qk_exp), down(&gpu, &kd, 5 * qk_exp), down(&gpu, &vdv, 5 * vd));
    // Prefill-body chain at m rows (gdn.rs use_conv_history arm): transpose, conv with state, SiLU, split v2.
    for &m in &M_LIST {
        {
            // Chosen verify route for every m: the decode chain per row (fresh state copy).
            // conv1d_depthwise_with_state refuses m = 2 and is not bit-identical at m >= 3.
            let (s1, s2) = (up(&gpu, &st0), zeros(&gpu, qkv_dim * (KC - 1)));
            let c2 = zeros(&gpu, qkv_dim);
            let (qm, km, vm) = (zeros(&gpu, m * qk_exp), zeros(&gpu, m * qk_exp), zeros(&gpu, m * vd));
            let (mut cu, mut nx) = (&s1, &s2);
            for r in 0..m {
                unsafe {
                    assert_eq!(ew::laiath_conv1d_decode_silu(cu.as_ptr(), qkv.as_ptr().add(r * qkv_dim), w.as_ptr(), c2.as_mut_ptr(), nx.as_mut_ptr(), qkv_dim as i32), 0);
                    assert_eq!(ew::laiath_qkv_split_expand(c2.as_ptr(), qm.as_mut_ptr().add(r * qk_exp), km.as_mut_ptr().add(r * qk_exp), vm.as_mut_ptr().add(r * vd), NQK as i32, NV as i32, SK as i32), 0);
                }
                std::mem::swap(&mut cu, &mut nx);
            }
            let sh = "gdn[conv 10240,k4]";
            let cand = "per_row_decode_conv+split";
            t.row("gdn_conv.q", sh, m, cand, &down(&gpu, &qm, m * qk_exp), &wq[..m * qk_exp], true);
            t.row("gdn_conv.k", sh, m, cand, &down(&gpu, &km, m * qk_exp), &wk[..m * qk_exp], true);
            t.row("gdn_conv.v", sh, m, cand, &down(&gpu, &vm, m * vd), &wv[..m * vd], true);
            t.row("gdn_conv.state", sh, m, cand, &down(&gpu, cu, qkv_dim * (KC - 1)), &states_after[m - 1], true);
        }
        if m < KC - 1 {
            continue;
        }
        let chf = zeros(&gpu, m * qkv_dim);
        let cout = zeros(&gpu, m * qkv_dim);
        let sm = up(&gpu, &st0);
        let (qm, km, vm) = (zeros(&gpu, m * qk_exp), zeros(&gpu, m * qk_exp), zeros(&gpu, m * vd));
        unsafe {
            assert_eq!(ew::laiath_esimd_transpose_seq_chfirst_f32(qkv.as_ptr(), chf.as_mut_ptr(), m as i32, qkv_dim as i32), 0);
            assert_eq!(ew::laiath_conv1d_depthwise_with_state(chf.as_ptr(), w.as_ptr(), cout.as_mut_ptr(), qkv_dim as i32, m as i32, KC as i32, sm.as_mut_ptr(), 1), 0);
            assert_eq!(ew::laiath_esimd_silu(cout.as_ptr(), cout.as_mut_ptr(), (m * qkv_dim) as i32), 0);
            assert_eq!(ew::laiath_esimd_qkv_split_expand_seq_v2(cout.as_ptr(), qm.as_mut_ptr(), km.as_mut_ptr(), vm.as_mut_ptr(), m as i32, NQK as i32, NV as i32, SK as i32), 0);
        }
        let sh = "gdn[conv 10240,k4]";
        t.row("gdn_conv.q", sh, m, "transpose+conv1d_with_state+silu+split_v2", &down(&gpu, &qm, m * qk_exp), &wq[..m * qk_exp], false);
        t.row("gdn_conv.k", sh, m, "transpose+conv1d_with_state+silu+split_v2", &down(&gpu, &km, m * qk_exp), &wk[..m * qk_exp], false);
        t.row("gdn_conv.v", sh, m, "transpose+conv1d_with_state+silu+split_v2", &down(&gpu, &vm, m * vd), &wv[..m * vd], false);
        t.row("gdn_conv.state", sh, m, "transpose+conv1d_with_state+silu+split_v2", &down(&gpu, &sm, qkv_dim * (KC - 1)), &states_after[m - 1], false);
    }

    // Gate (alpha -> g) + beta sigmoid, n = 48 per row.
    let ssm_a = up(&gpu, &f32s(NV, 1.0, 0xC010));
    let dt = up(&gpu, &f32s(NV, 1.0, 0xC011));
    let alpha = up(&gpu, &f32s(5 * NV, 2.0, 0xC012));
    let beta = up(&gpu, &f32s(5 * NV, 2.0, 0xC013));
    let (gdv, bdv) = (zeros(&gpu, 5 * NV), zeros(&gpu, 5 * NV));
    for r in 0..5 {
        unsafe {
            assert_eq!(ew::laiath_gdn_gate(alpha.as_ptr().add(r * NV), ssm_a.as_ptr(), dt.as_ptr(), gdv.as_mut_ptr().add(r * NV), NV as i32, NV as i32), 0);
            assert_eq!(ew::laiath_esimd_sigmoid(beta.as_ptr().add(r * NV), bdv.as_mut_ptr().add(r * NV), NV as i32), 0);
        }
    }
    let (wg, wb) = (down(&gpu, &gdv, 5 * NV), down(&gpu, &bdv, 5 * NV));
    for &m in &M_LIST {
        let (gm, bm) = (zeros(&gpu, m * NV), zeros(&gpu, m * NV));
        unsafe {
            assert_eq!(ew::laiath_gdn_gate(alpha.as_ptr(), ssm_a.as_ptr(), dt.as_ptr(), gm.as_mut_ptr(), (m * NV) as i32, NV as i32), 0);
            assert_eq!(ew::laiath_esimd_sigmoid(beta.as_ptr(), bm.as_mut_ptr(), (m * NV) as i32), 0);
        }
        t.row("gdn_gate", "g[48]", m, "laiath_gdn_gate(total=m*48)", &down(&gpu, &gm, m * NV), &wg[..m * NV], true);
        // esimd_sigmoid is length-dependent (n = m*48 differs from n = 48 per row): informational.
        t.row("gdn_beta_sigmoid", "beta[48]", m, "laiath_esimd_sigmoid(n=m*48)", &down(&gpu, &bm, m * NV), &wb[..m * NV], false);
        let (b4, bp) = (zeros(&gpu, m * NV), zeros(&gpu, m * NV));
        unsafe {
            assert_eq!(ew4::laiath_sigmoid(beta.as_ptr(), b4.as_mut_ptr(), (m * NV) as i32), 0);
        }
        t.row("gdn_beta_sigmoid", "beta[48]", m, "laiath_sigmoid(n=m*48)", &down(&gpu, &b4, m * NV), &wb[..m * NV], false);
        // Chosen verify route: the decode launch per row.
        for r in 0..m {
            unsafe {
                assert_eq!(ew::laiath_esimd_sigmoid(beta.as_ptr().add(r * NV), bp.as_mut_ptr().add(r * NV), NV as i32), 0);
            }
        }
        t.row("gdn_beta_sigmoid", "beta[48]", m, "per_row_esimd_sigmoid(n=48)", &down(&gpu, &bp, m * NV), &wb[..m * NV], true);
    }

    // Recurrence: n_tokens = m in one launch vs m launches of n_tokens = 1 (f32 state carrier).
    let scale = 1.0 / (SK as f32).sqrt();
    let qn = up(&gpu, &f32s(5 * qk_exp, 1.0, 0xC020));
    let kn = up(&gpu, &f32s(5 * qk_exp, 1.0, 0xC021));
    let vn = up(&gpu, &f32s(5 * vd, 1.0, 0xC022));
    let gn = up(&gpu, &f32s(5 * NV, 0.1, 0xC023).iter().map(|v| -0.2 + v).collect::<Vec<_>>());
    let bn = up(&gpu, &f32s(5 * NV, 0.4, 0xC024).iter().map(|v| 0.5 + v).collect::<Vec<_>>());
    let s0 = f32s(NV * SK * SV, 0.1, 0xC025);
    let sdv = up(&gpu, &s0);
    let ddv = zeros(&gpu, 5 * vd);
    let mut st_after: Vec<Vec<f32>> = Vec::new();
    for r in 0..5 {
        assert_eq!(unsafe {
            laiath_esimd_gated_delta_net(
                qn.as_ptr().add(r * qk_exp), kn.as_ptr().add(r * qk_exp), vn.as_ptr().add(r * vd), gn.as_ptr().add(r * NV), bn.as_ptr().add(r * NV),
                sdv.as_mut_ptr(), ddv.as_mut_ptr().add(r * vd), 1, NV as i32, NQK as i32, SK as i32, SV as i32, scale,
            )
        }, 0);
        st_after.push(down(&gpu, &sdv, NV * SK * SV));
    }
    let wd = down(&gpu, &ddv, 5 * vd);
    for &m in &M_LIST {
        let sm = up(&gpu, &s0);
        let dm = zeros(&gpu, m * vd);
        assert_eq!(unsafe {
            laiath_esimd_gated_delta_net(qn.as_ptr(), kn.as_ptr(), vn.as_ptr(), gn.as_ptr(), bn.as_ptr(), sm.as_mut_ptr(), dm.as_mut_ptr(), m as i32, NV as i32, NQK as i32, SK as i32, SV as i32, scale)
        }, 0);
        t.row("gdn_recurrence.out", "gdn[48x128x128]", m, "laiath_esimd_gated_delta_net(n_tokens=m)", &down(&gpu, &dm, m * vd), &wd[..m * vd], true);
        t.row("gdn_recurrence.state", "gdn[48x128x128]", m, "laiath_esimd_gated_delta_net(n_tokens=m)", &down(&gpu, &sm, NV * SK * SV), &st_after[m - 1], true);
    }

    // Gated RMSNorm: rms_norm over m*48 rows of 128, then sigmoid(z) * y over m*6144.
    let yin = up(&gpu, &f32s(5 * vd, 1.0, 0xC030));
    let nw = up(&gpu, &f32s(SV, 0.3, 0xC031).iter().map(|v| 1.0 + v).collect::<Vec<_>>());
    let z0 = f32s(5 * vd, 2.0, 0xC032);
    let (od, zd) = (zeros(&gpu, 5 * vd), up(&gpu, &z0));
    for r in 0..5 {
        unsafe {
            assert_eq!(ew::laiath_esimd_rms_norm(yin.as_ptr().add(r * vd), nw.as_ptr(), od.as_mut_ptr().add(r * vd), NV as i32, SV as i32, 1e-6), 0);
            assert_eq!(ew4::laiath_sigmoid(zd.as_ptr().add(r * vd), zd.as_mut_ptr().add(r * vd), vd as i32), 0);
            assert_eq!(ew4::laiath_esimd_mul(od.as_ptr().add(r * vd), zd.as_ptr().add(r * vd), od.as_mut_ptr().add(r * vd), vd as i32), 0);
        }
    }
    let wo = down(&gpu, &od, 5 * vd);
    for &m in &M_LIST {
        let (om, zm) = (zeros(&gpu, m * vd), up(&gpu, &z0));
        unsafe {
            assert_eq!(ew::laiath_esimd_rms_norm(yin.as_ptr(), nw.as_ptr(), om.as_mut_ptr(), (m * NV) as i32, SV as i32, 1e-6), 0);
            assert_eq!(ew4::laiath_sigmoid(zm.as_ptr(), zm.as_mut_ptr(), (m * vd) as i32), 0);
            assert_eq!(ew4::laiath_esimd_mul(om.as_ptr(), zm.as_ptr(), om.as_mut_ptr(), (m * vd) as i32), 0);
        }
        t.row("gdn_gated_norm", "y[48x128]", m, "rms_norm(m*48 rows)+sigmoid+mul(m*6144)", &down(&gpu, &om, m * vd), &wo[..m * vd], true);
    }
    t.finish("kd2_gdn_core_mrow_bit_identical");
}

// ---------------------------------------------------------------------------------------------------------
// Routed MoE: K2 gate/up/SwiGLU over IQ2_S / IQ2_XXS / IQ1_M, K1 Q2_0 down, weighted combine.
// ---------------------------------------------------------------------------------------------------------

/// Random IQ2 / IQ1 expert matrix `[nrows, ncols]` with finite block scales.
fn iq2_expert(dtype: i32, nrows: usize, ncols: usize, seed: u64) -> Vec<u8> {
    let bb = match dtype {
        16 => 66usize,
        22 => 82,
        29 => 56,
        _ => unreachable!(),
    };
    let nblk = nrows * ncols / 256;
    let mut w = bytes(nblk * bb, seed);
    let mut s = seed ^ 0x77;
    for b in 0..nblk {
        let o = b * bb;
        if dtype == 29 {
            // IQ1_M: f16 scale = top nibbles of the 4 u16 scales (bytes 48..56): 0x2C00 (0.0625) + jitter.
            let f = 0x2C00u16 | ((lcg(&mut s) >> 60) as u16 & 0x0003) << 8;
            for (j, sh) in [0u32, 4, 8, 12].iter().enumerate() {
                let nib = ((f >> sh) & 0xF) as u8;
                let hi = o + 48 + 2 * j + 1;
                w[hi] = (w[hi] & 0x0F) | (nib << 4);
            }
        } else {
            let d = f16_small(&mut s).to_le_bytes();
            w[o] = d[0];
            w[o + 1] = d[1];
        }
    }
    w
}

#[laiath_test_macros::laiath_test(
    wl = "ALL",
    suite = "CI",
    tier = "T2",
    status = "active",
    needs_gpu = "inference",
    model = "model-agnostic",
    feature = "M5-spec-decode",
    exe = "none",
    api = "none",
    judgment = "deterministic-assert"
)]
#[test]
fn kd2_moe_routed_mrow_bit_identical() {
    let gpu = GpuDevice::init().expect("GPU init");
    let mut t = Table::new();
    const E: usize = 14;
    const K: usize = 10;
    const F: usize = 640;
    let h = HIDDEN;
    for &(dt, dname) in &[(22i32, "IQ2_S"), (16, "IQ2_XXS"), (29, "IQ1_M")] {
        let gate: Vec<DeviceBuffer<u8>> = (0..E).map(|e| up(&gpu, &iq2_expert(dt, F, h, 0xD000 + e as u64 + 100 * dt as u64))).collect();
        let upw: Vec<DeviceBuffer<u8>> = (0..E).map(|e| up(&gpu, &iq2_expert(dt, F, h, 0xD800 + e as u64 + 100 * dt as u64))).collect();
        let downw: Vec<DeviceBuffer<u8>> = (0..E)
            .map(|e| {
                let nb = h * F / 64;
                let mut v = bytes(nb * 18, 0xE000 + e as u64);
                let mut s = 0xE100 + e as u64;
                for b in 0..nb {
                    let d = f16_small(&mut s).to_le_bytes();
                    v[b * 18] = d[0];
                    v[b * 18 + 1] = d[1];
                }
                up(&gpu, &v)
            })
            .collect();
        // Per row t: K distinct experts and softmax-like weights.
        let mut s = 0xE200u64 + dt as u64;
        let mut sel: Vec<Vec<usize>> = Vec::new();
        for _ in 0..5 {
            let mut v: Vec<usize> = (0..E).collect();
            for i in (1..E).rev() {
                let j = (lcg(&mut s) >> 33) as usize % (i + 1);
                v.swap(i, j);
            }
            v.truncate(K);
            sel.push(v);
        }
        let wts: Vec<f32> = f32s(5 * K, 0.4, 0xE300).iter().map(|v| 0.5 + v).collect();
        let x = up(&gpu, &f32s(5 * h, 1.0, 0xE400));
        // Decode per row (moe_decode table/host arm): chunks {i,0,i,1}, K1 (k, 1), weighted_sum_rows.
        let chunks_dec: Vec<i32> = (0..K as i32).flat_map(|i| [i, 0, i, 1]).collect();
        let chd = up(&gpu, &chunks_dec);
        let (gu_dec, dn_dec, out_dec) = (zeros(&gpu, 5 * K * F), zeros(&gpu, 5 * K * h), zeros(&gpu, 5 * h));
        let wdev = up(&gpu, &wts);
        let mut keep: Vec<DeviceBuffer<u64>> = Vec::new();
        for r in 0..5 {
            let gp: Vec<u64> = sel[r].iter().map(|&e| gate[e].as_ptr() as u64).collect();
            let upp: Vec<u64> = sel[r].iter().map(|&e| upw[e].as_ptr() as u64).collect();
            let dp: Vec<u64> = sel[r].iter().map(|&e| downw[e].as_ptr() as u64).collect();
            let (gpd, upd, dpd) = (up(&gpu, &gp), up(&gpu, &upp), up(&gpu, &dp));
            unsafe {
                assert_eq!(laiath_esimd_moe_gate_up_swiglu_iq_grouped(dt, gpd.as_ptr() as *const *const u8, upd.as_ptr() as *const *const u8, chd.as_ptr(), K as i32, x.as_ptr().add(r * h), gu_dec.as_mut_ptr().add(r * K * F), F as i32, h as i32), 0, "K2 decode {dname}");
                assert_eq!(laiath_esimd_dequant_matvec_q2_0_scattered_m(dpd.as_ptr() as *const *const u8, gu_dec.as_ptr().add(r * K * F), dn_dec.as_mut_ptr().add(r * K * h), h as i32, F as i32, K as i32, 1), 0, "K1 decode");
                assert_eq!(ew::laiath_weighted_sum_rows(out_dec.as_mut_ptr().add(r * h), dn_dec.as_ptr().add(r * K * h), wdev.as_ptr().add(r * K), K as i32, h as i32), 0, "combine decode");
            }
            gpu.sync();
            keep.extend([gpd, upd, dpd]);
        }
        let (wgu, wdn, wout) = (down(&gpu, &gu_dec, 5 * K * F), down(&gpu, &dn_dec, 5 * K * h), down(&gpu, &out_dec, 5 * h));
        let shape = format!("{dname}[640x2560]+Q2_0[2560x640],k=10");
        for &m in &M_LIST {
            // Verify: m*K slots in row-major order p = t*K + j, chunks {p, t, p, 1}; one K2, one K1 (1, m*K).
            let mk = m * K;
            let gp: Vec<u64> = (0..mk).map(|p| gate[sel[p / K][p % K]].as_ptr() as u64).collect();
            let upp: Vec<u64> = (0..mk).map(|p| upw[sel[p / K][p % K]].as_ptr() as u64).collect();
            let dp: Vec<u64> = (0..mk).map(|p| downw[sel[p / K][p % K]].as_ptr() as u64).collect();
            let chunks: Vec<i32> = (0..mk as i32).flat_map(|p| [p, p / K as i32, p, 1]).collect();
            let (gpd, upd, dpd, chm) = (up(&gpu, &gp), up(&gpu, &upp), up(&gpu, &dp), up(&gpu, &chunks));
            let (gum, dnm, outm) = (zeros(&gpu, mk * F), zeros(&gpu, mk * h), zeros(&gpu, m * h));
            unsafe {
                assert_eq!(laiath_esimd_moe_gate_up_swiglu_iq_grouped(dt, gpd.as_ptr() as *const *const u8, upd.as_ptr() as *const *const u8, chm.as_ptr(), mk as i32, x.as_ptr(), gum.as_mut_ptr(), F as i32, h as i32), 0);
                assert_eq!(laiath_esimd_dequant_matvec_q2_0_scattered_m(dpd.as_ptr() as *const *const u8, gum.as_ptr(), dnm.as_mut_ptr(), h as i32, F as i32, 1, mk as i32), 0);
                for r in 0..m {
                    assert_eq!(ew::laiath_weighted_sum_rows(outm.as_mut_ptr().add(r * h), dnm.as_ptr().add(r * K * h), wdev.as_ptr().add(r * K), K as i32, h as i32), 0);
                }
            }
            t.row("moe_k2_gate_up_swiglu", &shape, m, "iq_grouped(chunks{p,t,p,1},n=m*k)", &down(&gpu, &gum, mk * F), &wgu[..mk * F], true);
            t.row("moe_k1_down", &shape, m, "q2_0_scattered_m(1,m*k)", &down(&gpu, &dnm, mk * h), &wdn[..mk * h], true);
            t.row("moe_combine", &shape, m, "weighted_sum_rows per row", &down(&gpu, &outm, m * h), &wout[..m * h], true);
            gpu.sync();
        }
        drop(keep);
    }
    t.finish("kd2_moe_routed_mrow_bit_identical");
}

// ---------------------------------------------------------------------------------------------------------
// Perf K2: the FA-layer K6 chain (index write + pool, q prep, score, select, sparse FA) of the m verify rows
// as ONE launch per kernel vs the decode chain run once per row (the verify path before K2).
// ---------------------------------------------------------------------------------------------------------

/// Paged-pool geometry of the K6 test (24 / 2 heads x 256, page 64, top_k 2048).
const K6_PAGE: usize = 64;
const K6_NH: usize = 24;
const K6_NKV: usize = 2;
const K6_HD: usize = 256;
const K6_KVS: usize = K6_NKV * K6_HD;
const K6_TOPG: usize = 512;

/// One verify step's K6 inputs at context `p` (rows at `[p, p + m)`), device-resident.
struct K6Case {
    nb: usize,
    bt_h: Vec<i32>,
    bt: DeviceBuffer<i32>,
    kpool: DeviceBuffer<u16>,
    vpool: DeviceBuffer<u16>,
    ipool: DeviceBuffer<u16>,
    ik: DeviceBuffer<f32>,
    iq_raw: DeviceBuffer<f32>,
    iq: DeviceBuffer<f32>,
    knorm: DeviceBuffer<f32>,
    qnorm: DeviceBuffer<f32>,
    fq: DeviceBuffer<f32>,
}

impl K6Case {
    fn new(gpu: &GpuDevice, p: usize, m: usize, seed: u64) -> Self {
        let nb = (p + m).div_ceil(K6_PAGE) + 2;
        let bt: Vec<i32> = (0..nb).map(|i| ((i * 37 + 11) % nb) as i32).collect();
        let rows = nb * K6_PAGE;
        let kv: Vec<u16> = f32s(rows * K6_KVS, 1.0, seed).iter().map(|&v| bf16_bits(v)).collect();
        let vv: Vec<u16> = f32s(rows * K6_KVS, 1.0, seed ^ 1).iter().map(|&v| bf16_bits(v)).collect();
        let c = Self {
            nb,
            bt: up(gpu, &bt),
            bt_h: bt.clone(),
            kpool: up(gpu, &kv),
            vpool: up(gpu, &vv),
            ipool: up(gpu, &vec![0u16; rows * 256]),
            ik: up(gpu, &f32s(m * 128, 1.0, seed ^ 2)),
            iq_raw: up(gpu, &f32s(m * 512, 1.0, seed ^ 3)),
            iq: zeros(gpu, m * 512),
            knorm: up(gpu, &f32s(128, 1.0, seed ^ 4).iter().map(|v| 1.0 + 0.25 * v).collect::<Vec<f32>>()),
            qnorm: up(gpu, &f32s(128, 1.0, seed ^ 5).iter().map(|v| 1.0 + 0.25 * v).collect::<Vec<f32>>()),
            fq: up(gpu, &f32s(m * K6_NH * K6_HD, 2.0, seed ^ 6)),
        };
        // The prompt's index rows [0, p): raw keys + pooled keys, as prefill leaves them.
        let pk = up(gpu, &f32s(p.max(1) * 128, 1.0, seed ^ 7));
        let rc = unsafe {
            laiath_qwen4exp_idx_kwrite_pool_m(
                c.ipool.as_mut_ptr(), c.bt.as_ptr(), 0, nb as i32, K6_PAGE as i32, 0, p as i32, pk.as_ptr(),
                c.knorm.as_ptr(), 64, 1.0e7, 1e-6)
        };
        assert_eq!(rc, 0, "prompt index rows");
        gpu.sync();
        c
    }
}

/// Output buffers of one chain run (m rows).
struct K6Out {
    scores: DeviceBuffer<f32>,
    sel: DeviceBuffer<i32>,
    pa: DeviceBuffer<f32>,
    pm: DeviceBuffer<f32>,
    out: DeviceBuffer<f32>,
    ld_s: usize,
    ld_sel: usize,
}

impl K6Out {
    fn new(gpu: &GpuDevice, p: usize, m: usize) -> Self {
        let ld_s = (p + m) / 4 + 8;
        let ld_sel = sel_stride(K6_TOPG);
        let (na, nm) = sparse_fa_scratch_floats(m, K6_NH, K6_TOPG);
        Self {
            scores: zeros(gpu, m * ld_s),
            sel: up(gpu, &vec![-1i32; m * ld_sel]),
            pa: zeros(gpu, na),
            pm: zeros(gpu, nm),
            out: zeros(gpu, m * K6_NH * K6_HD),
            ld_s,
            ld_sel,
        }
    }
}

/// The K6 chain for rows `[r0, r0 + n)` of the case (`n` = 1: the decode form of row r0).
unsafe fn k6_chain(c: &K6Case, o: &K6Out, p: usize, r0: usize, n: usize, sparse_only: bool) {
    let (nb, pg, p0, n_i) = (c.nb as i32, K6_PAGE as i32, (p + r0) as i32, n as i32);
    let top_g = K6_TOPG as i32;
    unsafe {
        if !sparse_only {
            assert_eq!(laiath_qwen4exp_idx_kwrite_pool_m(
                c.ipool.as_mut_ptr(), c.bt.as_ptr(), 0, nb, pg, p0, n_i, c.ik.as_ptr().add(r0 * 128), c.knorm.as_ptr(), 64, 1.0e7, 1e-6), 0);
            assert_eq!(laiath_qwen4exp_idx_q_prep_m(c.iq.as_mut_ptr().add(r0 * 512), c.qnorm.as_ptr(), p0, n_i, 64, 1.0e7, 1e-6), 0);
            assert_eq!(laiath_qwen4exp_idx_score_m(
                c.iq.as_ptr().add(r0 * 512), c.ipool.as_ptr(), c.bt.as_ptr(), 0, nb, pg, p0, n_i, o.scores.as_mut_ptr().add(r0 * o.ld_s), o.ld_s as i32), 0);
            assert_eq!(laiath_qwen4exp_idx_select_m(
                o.scores.as_ptr().add(r0 * o.ld_s), o.ld_s as i32, p0, n_i, top_g, o.sel.as_mut_ptr().add(r0 * o.ld_sel), o.ld_sel as i32), 0);
        }
        assert_eq!(laiath_qwen4exp_sparse_fa_m(
            c.fq.as_ptr().add(r0 * K6_NH * K6_HD), c.kpool.as_ptr(), c.vpool.as_ptr(), c.bt.as_ptr(), 0, nb, pg, K6_KVS as i32,
            o.sel.as_ptr().add(r0 * o.ld_sel), o.ld_sel as i32, p0, n_i, top_g, K6_NH as i32, K6_NKV as i32, 1.0 / 16.0,
            o.out.as_mut_ptr().add(r0 * K6_NH * K6_HD), o.pa.as_mut_ptr(), o.pm.as_mut_ptr()), 0);
    }
}

/// Index-pool rows of positions `[p, p + m)` (256 bf16 each), host copy.
fn k6_pool_rows(c: &K6Case, gpu: &GpuDevice, p: usize, m: usize) -> Vec<u16> {
    gpu.sync();
    let mut v = vec![0u16; m * 256];
    for t in 0..m {
        let pos = p + t;
        let row = c.bt_h[pos / K6_PAGE] as usize * K6_PAGE + pos % K6_PAGE;
        unsafe {
            laiath_kernels::gpu::laiath_gpu_memcpy_d2h_raw(
                v.as_mut_ptr().add(t * 256) as *mut u8, c.ipool.as_ptr().add(row * 256) as *const u8, 512);
        }
    }
    v
}

/// Zero the index-pool rows of `[p, p + m)` (raw and pooled halves): a zero pooled key scores 0 and drops its
/// group in the sparse regime, so a chain that scores before writing / pooling the rows' keys fails.
fn k6_zero_rows(c: &K6Case, gpu: &GpuDevice, p: usize, m: usize) {
    gpu.sync();
    let z = vec![0u16; 256];
    for pos in p..p + m {
        let row = c.bt_h[pos / K6_PAGE] as usize * K6_PAGE + pos % K6_PAGE;
        unsafe {
            laiath_kernels::gpu::laiath_gpu_memcpy_h2d_raw(c.ipool.as_mut_ptr().add(row * 256) as *mut u8, z.as_ptr() as *const u8, 512);
        }
    }
}

/// Fresh indexer q (q prep is in place): one device copy of the m raw rows.
fn k6_reset_q(c: &K6Case, m: usize) {
    let rc = unsafe {
        laiath_kernels::gpu::laiath_gpu_memcpy_d2d_async(c.iq.as_mut_ptr() as *mut u8, c.iq_raw.as_ptr() as *const u8, (m * 512 * 4) as i64)
    };
    assert_eq!(rc, 0, "iq reset");
}

fn k6_sel_rows(o: &K6Out, gpu: &GpuDevice, p: usize, m: usize) -> Vec<Vec<i32>> {
    gpu.sync();
    let mut all = vec![0i32; m * o.ld_sel];
    o.sel.copy_to_host(&mut all).unwrap();
    (0..m).map(|t| all[t * o.ld_sel..t * o.ld_sel + n_sel(p + t, K6_TOPG)].to_vec()).collect()
}

/// Perf K2: at ctx ~300 (dense: every group selected) and ~2100 (sparse: top 512 groups of ~525), m = 2, 3, 5:
/// (1) identity: the m-row chain gives every row the decode chain's selected cells and output bits (decode chain
/// run per row in row order, index rows written by the rows themselves); (2) timing: host wall per verify step of
/// the chain and of sparse FA alone, m launches vs one (best of 3 x 30 iterations), report plus a loose bound
/// (m-row faster than m per-row chains). The m-row run starts from zeroed index rows [p, p + m) and must leave the
/// same index rows as the decode chain. Prints `KD2-ROW` / `KD2-TIME`.
#[laiath_test_macros::laiath_test(
    wl = "ALL",
    suite = "CI",
    tier = "T2",
    status = "active",
    needs_gpu = "inference",
    model = "model-agnostic",
    feature = "M5-spec-decode",
    exe = "none",
    api = "none",
    judgment = "deterministic-assert"
)]
#[test]
fn kd2_fa_k6_mrow_bit_identical_and_timing() {
    let gpu = GpuDevice::init().expect("GPU init");
    let mut t = Table::new();
    for ctx in [300usize, 2100] {
        let p = (ctx / 4) * 4 + 2; // rows straddle a KPOOL group boundary
        for m in [2usize, 3, 5] {
            let c = K6Case::new(&gpu, p, m, 0xF00D + (ctx * 10 + m) as u64);
            let (od, om) = (K6Out::new(&gpu, p, m), K6Out::new(&gpu, p, m));
            // Decode reference: the chain once per row, in row order (row r's index key written before row r's score).
            k6_reset_q(&c, m);
            for r in 0..m {
                unsafe { k6_chain(&c, &od, p, r, 1, false) };
            }
            let (sel_d, out_d) = (k6_sel_rows(&od, &gpu, p, m), down(&gpu, &od.out, m * K6_NH * K6_HD));
            let pool_d = k6_pool_rows(&c, &gpu, p, m);
            // m-row chain on the same case, from zeroed index rows [p, p + m) (it must write and pool them itself,
            // before it scores).
            k6_zero_rows(&c, &gpu, p, m);
            assert_ne!(k6_pool_rows(&c, &gpu, p, m), pool_d, "control: index rows not zeroed");
            k6_reset_q(&c, m);
            unsafe { k6_chain(&c, &om, p, 0, m, false) };
            let (sel_m, out_m) = (k6_sel_rows(&om, &gpu, p, m), down(&gpu, &om.out, m * K6_NH * K6_HD));
            assert_eq!(k6_pool_rows(&c, &gpu, p, m), pool_d, "ctx={p} m={m}: written index rows differ");
            let shape = format!("ctx={p}");
            let sparse = (p + m) / 4 > K6_TOPG;
            println!("KD2-ROW op=fa_k6_sel shape={shape} m={m} identical={} sparse={}", sel_d == sel_m, sparse as u8);
            assert_eq!(sel_d, sel_m, "{shape} m={m}: selected cells differ");
            t.row("fa_k6_chain", &shape, m, "k6 m-row launches", &out_m, &out_d, true);
            assert_ne!(&out_m[..K6_NH * K6_HD], &out_m[K6_NH * K6_HD..2 * K6_NH * K6_HD], "control: rows 0 and 1 equal");
            // Timing (host wall per verify step, queue drained at the end of each trial).
            let iters = 30usize;
            let time = |mrow: bool, sparse_only: bool| -> f64 {
                let o = if mrow { &om } else { &od };
                let run = || {
                    if !sparse_only {
                        k6_reset_q(&c, m);
                    }
                    if mrow {
                        unsafe { k6_chain(&c, o, p, 0, m, sparse_only) };
                    } else {
                        for r in 0..m {
                            unsafe { k6_chain(&c, o, p, r, 1, sparse_only) };
                        }
                    }
                };
                for _ in 0..3 {
                    run();
                }
                gpu.sync();
                let t0 = Instant::now();
                for _ in 0..iters {
                    run();
                }
                gpu.sync();
                t0.elapsed().as_secs_f64() * 1e6 / iters as f64
            };
            for (op, so) in [("fa_k6_chain", false), ("sparse_fa", true)] {
                let (mut loop_us, mut mrow_us) = (f64::MAX, f64::MAX);
                for _ in 0..3 {
                    loop_us = loop_us.min(time(false, so));
                    mrow_us = mrow_us.min(time(true, so));
                }
                println!(
                    "KD2-TIME op={op} shape={shape} m={m} sparse={} loop_us={loop_us:.1} mrow_us={mrow_us:.1} speedup={:.2}",
                    sparse as u8,
                    loop_us / mrow_us
                );
                // Loose sanity bound (the numbers above are the report): one m-row launch per kernel must not be
                // slower than m, within the shared-host wall-clock noise (sparse FA at ctx ~2100 sits near parity).
                assert!(
                    mrow_us < loop_us * KD2_TIME_SLACK,
                    "{op} {shape} m={m}: m-row ({mrow_us:.1} us) slower than {m} per-row chains ({loop_us:.1} us) by more than the {slack} noise slack",
                    slack = KD2_TIME_SLACK
                );
            }
            gpu.sync();
        }
    }
    t.finish("kd2_fa_k6_mrow_bit_identical_and_timing");
}

// ---------------------------------------------------------------------------------------------------------
// t521: idx_select_m SLM radix path and idx_score_m one-key-load-for-all-rows form, bit identity.
// ---------------------------------------------------------------------------------------------------------

/// = `Q4X_SELS_CAP` in `sycl/esimd_attention_qwen4exp_indexer.cpp`: the largest `(pos_start + m) / 4` that takes
/// the SLM select path (above it the global-memory path runs; both must give the same list).
const SEL_SLM_CAP: usize = 16384;

/// Order-mapped score bits (the kernels' key: -0 sorts below +0).
fn sel_okey(v: f32) -> u32 {
    let u = v.to_bits();
    if u & 0x8000_0000 != 0 { !u } else { u | 0x8000_0000 }
}

/// Exact host reference of the select contract for the token at position `p`: the `min(n_vis, top_g)` largest
/// keys (ties: lower group first) expanded to cells in ascending group order, then the `(p + 1) % 4` tail cells.
fn sel_ref(sc: &[f32], p: usize, top_g: usize) -> Vec<i32> {
    let n_vis = (p + 1) / 4;
    let tail = (p + 1) % 4;
    let gs: Vec<usize> = if n_vis <= top_g {
        (0..n_vis).collect()
    } else {
        let mut idx: Vec<usize> = (0..n_vis).collect();
        idx.sort_by(|&a, &b| sel_okey(sc[b]).cmp(&sel_okey(sc[a])).then(a.cmp(&b)));
        idx.truncate(top_g);
        idx.sort_unstable();
        idx
    };
    let mut out = Vec::with_capacity(4 * gs.len() + tail);
    for g in gs {
        for i in 0..4 {
            out.push((4 * g + i) as i32);
        }
    }
    for i in 0..tail {
        out.push((4 * n_vis + i) as i32);
    }
    out
}

fn fnv(h: &mut u64, w: u32) {
    for b in w.to_le_bytes() {
        *h ^= b as u64;
        *h = h.wrapping_mul(0x100_0000_01b3);
    }
}

/// Synthetic score row of `n` groups, pattern `pat`.
fn sel_scores(pat: usize, n: usize, top_g: usize, seed: u64) -> Vec<f32> {
    let mut s = seed | 1;
    (0..n)
        .map(|g| match pat {
            0 => 1.0 + 0.5 * unit(&mut s),                                       // narrow positive band (one top digit)
            1 => (lcg(&mut s) % 8) as f32 * 0.25,                               // 8 levels: heavy ties
            2 => 0.0,                                                           // all zero
            3 => if lcg(&mut s) % 97 == 0 { 2.0 + unit(&mut s) } else { 1.0 }, // all equal but a few
            4 => match lcg(&mut s) % 5 {                                        // mixed sign with +0 / -0
                0 => 0.0,
                1 => -0.0,
                _ => 2.0 * unit(&mut s),
            },
            5 => if g % 3 == 0 && g / 3 < top_g - 1 { 2.0 } else { 1.0 },     // top_g - 1 clear winners, rest tie
            6 => if lcg(&mut s) % 2 == 0 { 0.0 } else { 0.3 * (1.0 + unit(&mut s)) }, // relu-like: half zero
            _ => unreachable!(),
        })
        .collect()
}

/// G1 (select): for every pattern / position / m, `laiath_qwen4exp_idx_select_m` (SLM path up to
/// `SEL_SLM_CAP`, global path above) equals the exact host reference, `laiath_qwen4exp_idx_select2_m` (the
/// global-memory algorithm, unchanged) and the per-row m = 1 calls; entries past `n_sel` stay unwritten.
/// Prints one `KSEL-HASH` line per case and a `KSEL-TOTAL` line: equal totals between two builds = identical
/// lists (run on the build before and after a select change).
#[laiath_test_macros::laiath_test(
    wl = "ALL",
    suite = "CI",
    tier = "T2",
    status = "active",
    needs_gpu = "inference",
    model = "model-agnostic",
    feature = "M5-spec-decode",
    exe = "none",
    api = "none",
    judgment = "deterministic-assert"
)]
#[test]
fn t521_idx_select_slm_bit_identical() {
    let gpu = GpuDevice::init().expect("GPU init");
    let top_g = K6_TOPG;
    let ld_sel = sel_stride(top_g);
    let mut total = 0xcbf2_9ce4_8422_2325u64;
    let mut n_cases = 0usize;
    // Positions: n_vis < 512, the 512 / 513 boundary, ~8K and ~32K contexts (every tail (p + 1) % 4 at each), the
    // SLM capacity boundary and one past it (global path).
    let mut p0s: Vec<usize> = vec![2, 999];
    for base in [2044usize, 8188, 32764] {
        p0s.extend(base..base + 4);
    }
    for m in 1usize..=5 {
        for j in 0..5 {
            p0s.push(4 * SEL_SLM_CAP - m + j); // j = 0..3: n_vis_max = cap (SLM), j = 4: cap + 1 (global)
        }
    }
    p0s.sort_unstable();
    p0s.dedup();
    for &p0 in &p0s {
        for m in 1usize..=5 {
            let ld_s = (p0 + m) / 4 + 8;
            for pat in 0..7usize {
                if p0 > 40000 && !(pat == 0 || pat == 1 || pat == 6) {
                    continue; // capacity cases: three patterns keep the test short
                }
                let mut sc = vec![0f32; m * ld_s];
                for t in 0..m {
                    let row = sel_scores(pat, ld_s, top_g, 0x5E1 + (p0 * 131 + m * 17 + pat * 7 + t) as u64);
                    sc[t * ld_s..(t + 1) * ld_s].copy_from_slice(&row);
                }
                let d_sc = up(&gpu, &sc);
                let run = |which: u8| -> Vec<i32> {
                    let d_sel = up(&gpu, &vec![-1i32; m * ld_sel]);
                    let rc = unsafe {
                        match which {
                            0 => laiath_qwen4exp_idx_select_m(d_sc.as_ptr(), ld_s as i32, p0 as i32, m as i32, top_g as i32, d_sel.as_mut_ptr(), ld_sel as i32),
                            1 => laiath_qwen4exp_idx_select2_m(d_sc.as_ptr(), ld_s as i32, p0 as i32, m as i32, top_g as i32, d_sel.as_mut_ptr(), ld_sel as i32),
                            _ => {
                                let mut rc = 0;
                                for t in 0..m {
                                    rc |= laiath_qwen4exp_idx_select_m(
                                        d_sc.as_ptr().add(t * ld_s), ld_s as i32, (p0 + t) as i32, 1, top_g as i32,
                                        d_sel.as_mut_ptr().add(t * ld_sel), ld_sel as i32);
                                }
                                rc
                            }
                        }
                    };
                    assert_eq!(rc, 0, "select rc p0={p0} m={m} pat={pat} which={which}");
                    gpu.sync();
                    let mut v = vec![0i32; m * ld_sel];
                    d_sel.copy_to_host(&mut v).unwrap();
                    v
                };
                let (a, b, c) = (run(0), run(1), run(2));
                let mut h = 0xcbf2_9ce4_8422_2325u64;
                for t in 0..m {
                    let p = p0 + t;
                    let ns = n_sel(p, top_g);
                    let want = sel_ref(&sc[t * ld_s..(t + 1) * ld_s], p, top_g);
                    assert_eq!(want.len(), ns);
                    let row = |v: &[i32]| v[t * ld_sel..t * ld_sel + ns].to_vec();
                    assert_eq!(row(&a), want, "select_m vs host ref p={p} m={m} t={t} pat={pat}");
                    assert_eq!(row(&b), want, "select2_m vs host ref p={p} m={m} t={t} pat={pat}");
                    assert_eq!(row(&c), want, "select_m per-row vs host ref p={p} m={m} t={t} pat={pat}");
                    assert!(a[t * ld_sel + ns..(t + 1) * ld_sel].iter().all(|&x| x == -1), "select_m wrote past n_sel p={p} t={t}");
                    for &x in &a[t * ld_sel..t * ld_sel + ns] {
                        fnv(&mut h, x as u32);
                    }
                }
                let path = if (p0 + m) / 4 > SEL_SLM_CAP { "global" } else { "slm" };
                println!("KSEL-HASH p0={p0} m={m} pat={pat} path={path} h={h:016x}");
                fnv(&mut total, (h >> 32) as u32);
                fnv(&mut total, h as u32);
                n_cases += 1;
            }
        }
    }
    println!("KSEL-TOTAL cases={n_cases} h={total:016x}");
}

/// G1 (score): positions with every tail at n_vis ~1, ~250, 512, ~2K, ~8K and ~8.25K groups, m = 1..5: the
/// m-row `laiath_qwen4exp_idx_score_m` equals the per-row m = 1 calls and `laiath_qwen4exp_idx_score2_m` bit for
/// bit and writes nothing at g >= n_vis(t). `KSCORE-HASH` / `KSCORE-TOTAL` lines as for select.
#[laiath_test_macros::laiath_test(
    wl = "ALL",
    suite = "CI",
    tier = "T2",
    status = "active",
    needs_gpu = "inference",
    model = "model-agnostic",
    feature = "M5-spec-decode",
    exe = "none",
    api = "none",
    judgment = "deterministic-assert"
)]
#[test]
fn t521_idx_score_mrow_bit_identical() {
    let gpu = GpuDevice::init().expect("GPU init");
    const SENT: f32 = -7.5;
    let mut total = 0xcbf2_9ce4_8422_2325u64;
    let mut n_cases = 0usize;
    for base in [5usize, 999, 2046, 8189, 32765, 33029] {
        let c = K6Case::new(&gpu, base, 8, 0x5C0 + base as u64);
        // K6Case's block table (37 i + 11) % nb is a permutation only for nb coprime to 37 (nb = 518 at base 33001
        // aliased pages 11, 48, 85, ... and the pool raced run to run).
        assert_ne!(c.nb % 37, 0, "base={base}: block table not a permutation (nb={})", c.nb);
        // index rows of [base, base + 8) too (raw + pooled), so the rows' own groups carry real keys
        let ik8 = up(&gpu, &f32s(8 * 128, 1.0, base as u64 ^ 0x77));
        let rc = unsafe {
            laiath_qwen4exp_idx_kwrite_pool_m(
                c.ipool.as_mut_ptr(), c.bt.as_ptr(), 0, c.nb as i32, K6_PAGE as i32, base as i32, 8,
                ik8.as_ptr(), c.knorm.as_ptr(), 64, 1.0e7, 1e-6)
        };
        assert_eq!(rc, 0);
        {
            // setup fingerprint: the index pool the score kernels read (equal across runs = deterministic inputs)
            gpu.sync();
            let mut pool = vec![0u16; c.nb * K6_PAGE * 256];
            c.ipool.copy_to_host(&mut pool).unwrap();
            let mut hp = 0xcbf2_9ce4_8422_2325u64;
            for w in pool.chunks(2) {
                fnv(&mut hp, w[0] as u32 | (*w.get(1).unwrap_or(&0) as u32) << 16);
            }
            println!("KSCORE-POOL base={base} h={hp:016x}");
        }
        let q_raw = f32s(8 * 512, 1.0, 0x9A + base as u64);
        for off in 0..4usize {
            let p0 = base + off;
            for m in 1usize..=5 {
                let d_q = up(&gpu, &q_raw);
                assert_eq!(unsafe { laiath_qwen4exp_idx_q_prep_m(d_q.as_mut_ptr(), c.qnorm.as_ptr(), p0 as i32, m as i32, 64, 1.0e7, 1e-6) }, 0);
                let ld_s = (p0 + m) / 4 + 8;
                let run = |which: u8| -> Vec<f32> {
                    let d_s = up(&gpu, &vec![SENT; m * ld_s]);
                    let (nb, pg) = (c.nb as i32, K6_PAGE as i32);
                    let rc = unsafe {
                        match which {
                            0 => laiath_qwen4exp_idx_score_m(d_q.as_ptr(), c.ipool.as_ptr(), c.bt.as_ptr(), 0, nb, pg, p0 as i32, m as i32, d_s.as_mut_ptr(), ld_s as i32),
                            1 => laiath_qwen4exp_idx_score2_m(d_q.as_ptr(), c.ipool.as_ptr(), c.bt.as_ptr(), 0, nb, pg, p0 as i32, m as i32, d_s.as_mut_ptr(), ld_s as i32),
                            _ => {
                                let mut rc = 0;
                                for t in 0..m {
                                    rc |= laiath_qwen4exp_idx_score_m(
                                        d_q.as_ptr().add(t * 512), c.ipool.as_ptr(), c.bt.as_ptr(), 0, nb, pg, (p0 + t) as i32, 1,
                                        d_s.as_mut_ptr().add(t * ld_s), ld_s as i32);
                                }
                                rc
                            }
                        }
                    };
                    assert_eq!(rc, 0, "score rc p0={p0} m={m} which={which}");
                    down(&gpu, &d_s, m * ld_s)
                };
                let (a, b, cc) = (run(0), run(1), run(2));
                let mut h = 0xcbf2_9ce4_8422_2325u64;
                for t in 0..m {
                    let nv = (p0 + t + 1) / 4;
                    let r = |v: &[f32]| v[t * ld_s..t * ld_s + nv].iter().map(|x| x.to_bits()).collect::<Vec<u32>>();
                    assert_eq!(r(&a), r(&cc), "score_m m-row vs per-row p0={p0} m={m} t={t}");
                    assert_eq!(r(&a), r(&b), "score_m vs score2_m p0={p0} m={m} t={t}");
                    assert!(a[t * ld_s + nv..(t + 1) * ld_s].iter().all(|&x| x == SENT), "score_m wrote past n_vis p0={p0} t={t}");
                    assert!(nv == 0 || a[t * ld_s..t * ld_s + nv].iter().any(|&x| x > 0.0), "control: all-zero scores p0={p0}");
                    for w in r(&a) {
                        fnv(&mut h, w);
                    }
                }
                println!("KSCORE-HASH p0={p0} m={m} h={h:016x}");
                fnv(&mut total, (h >> 32) as u32);
                fnv(&mut total, h as u32);
                n_cases += 1;
            }
        }
    }
    println!("KSCORE-TOTAL cases={n_cases} h={total:016x}");
}

/// Kernel time (host wall per call, queue drained per trial, best of 3 x 50) of idx_select_m and idx_score_m at
/// n_vis ~2048 / 4096 / 8192 (8K / 16K / 32K contexts), m = 1 and 3. Report only (`KSEL-TIME` lines).
#[laiath_test_macros::laiath_test(
    wl = "ALL",
    suite = "CI",
    tier = "T2",
    status = "active",
    needs_gpu = "inference",
    model = "model-agnostic",
    feature = "M5-spec-decode",
    exe = "none",
    api = "none",
    judgment = "deterministic-assert"
)]
#[test]
fn t521_idx_select_score_timing() {
    let gpu = GpuDevice::init().expect("GPU init");
    let top_g = K6_TOPG;
    let ld_sel = sel_stride(top_g);
    for ctx in [8192usize, 16384, 32768] {
        let c = K6Case::new(&gpu, ctx, 70, 0x7171 + ctx as u64); // m 70: nb coprime to 37 at every ctx here
        assert_ne!(c.nb % 37, 0);
        for m in [1usize, 3] {
            let p0 = ctx - 1;
            let ld_s = (p0 + m) / 4 + 8;
            let mut sc = vec![0f32; m * ld_s];
            for t in 0..m {
                sc[t * ld_s..(t + 1) * ld_s].copy_from_slice(&sel_scores(0, ld_s, top_g, 0x11 + t as u64));
            }
            let d_sc = up(&gpu, &sc);
            let d_s2 = zeros(&gpu, m * ld_s);
            let d_sel = up(&gpu, &vec![-1i32; m * ld_sel]);
            let d_q = up(&gpu, &f32s(m * 512, 0.1, 0x33));
            let time = |f: &dyn Fn()| -> f64 {
                let mut best = f64::MAX;
                for _ in 0..3 {
                    f();
                    gpu.sync();
                    let t0 = Instant::now();
                    for _ in 0..50 {
                        f();
                    }
                    gpu.sync();
                    best = best.min(t0.elapsed().as_secs_f64() * 1e6 / 50.0);
                }
                best
            };
            let sel_us = time(&|| unsafe {
                assert_eq!(laiath_qwen4exp_idx_select_m(d_sc.as_ptr(), ld_s as i32, p0 as i32, m as i32, top_g as i32, d_sel.as_mut_ptr(), ld_sel as i32), 0);
            });
            let score_us = time(&|| unsafe {
                assert_eq!(laiath_qwen4exp_idx_score_m(d_q.as_ptr(), c.ipool.as_ptr(), c.bt.as_ptr(), 0, c.nb as i32, K6_PAGE as i32, p0 as i32, m as i32, d_s2.as_mut_ptr(), ld_s as i32), 0);
            });
            println!("KSEL-TIME ctx={ctx} n_vis={} m={m} select_us={sel_us:.1} score_us={score_us:.1}", (p0 + m) / 4);
        }
    }
}
