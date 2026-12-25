// Copyright (C) 2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0

//! R98 Round 7 — correctness gate for the STRIDE-AWARE weight-stationary Q4_K
//! DPAS GEMM (`laiath_esimd_dpas_ggemm_q4_k_soa_chunked_ws_strided_lgrf`).
//!
//! THE BUG THIS GATES: the non-strided Round-5 WS kernel computes each expert's
//! weight base as  eid * (N_total * blocks_per_row)  internally. Gemma4's
//! gate/up weight is a FUSED Q4_K SOA tensor: per-expert spacing is over
//! nrows_full = 2*intermediate = 1408 rows, and a single call addresses only one
//! half (N_total = intermediate = 704) via a row offset. So the hardcoded stride
//! advances eid*704*bpr while the real spacing is eid*1408*bpr → correct at
//! eid=0, SILENT CORRUPTION for eid≥1. The strided variant takes explicit
//! per-expert strides + row offset to address either half.
//!
//! Fixture: a FUSED [E, nrows_full=1408, K] Q4_K SOA tensor with E=3 experts,
//! each expert's 1408 rows = gate-half[0..704) + up-half[704..1408). seed varies
//! per super-block so gate-half ≠ up-half and expert e ≠ expert e±1 — a wrong
//! stride/offset reads a DIFFERENT expert/half and diverges loudly.
//!
//! TWO references, both per (expert × {gate,up}):
//!   (A) CPU dequant-then-matmul of the SAME fused tensor, indexed at the TRUE
//!       fused base (eid*nrows_full*bpr + row_off). This is the authoritative
//!       math (mirrors dequant_q4k_to_bf16) and is the real bug detector: if the
//!       kernel's stride math is wrong it reads the wrong weights and diverges
//!       from this CPU ref at eid≥1. Gated with the standard GEMM-numeric bar
//!       (cos≥0.9999 OR max_rel<1e-2), since DPAS f32-accumulate vs scalar f32
//!       differs only in low bf16 bits.
//!   (B) BIT-IDENTITY vs the NON-strided Round-5 WS kernel, for eid=0 gate-half
//!       ONLY (the one case where the non-strided kernel's hardcoded base equals
//!       the strided base, so both run identical compute). Proves the strided
//!       variant did not perturb the DPAS path — only the index math changed.
//!
//! CRITICAL: tested at E=3 with an EXPLICIT per-expert check INCLUDING eid≥1.
//! eid=0 is correct even with the broken stride, so a 1-expert test would miss
//! the exact bug being fixed.
//!
//! Run:
//!   . <path-to>/oneapi_env.sh
//!   cargo test --release -p laiath-kernels --features sycl \
//!     --test q4k_dpas_ws_strided_fused_ult -- --ignored --nocapture --test-threads=1

#![cfg(feature = "sycl")]

use laiath_kernels::dequant::laiath_esimd_dpas_ggemm_q4_k_soa_chunked_ws_lgrf;
use laiath_kernels::dequant::laiath_esimd_dpas_ggemm_q4_k_soa_chunked_ws_strided_lgrf;
use laiath_kernels::gpu::GpuDevice;

const QK_K: usize = 256;
const Q4K_BLK: usize = 144; // 2(d) + 2(dmin) + 12(sc) + 128(qs)

// ---- LCG + fp16/bf16 helpers ----
fn lcg(s: &mut u64) -> u64 {
    *s = s.wrapping_mul(2862933555777941757).wrapping_add(3037000493);
    *s
}
fn f16_to_f32(b: u16) -> f32 {
    half::f16::from_bits(b).to_f32()
}
fn f32_to_bf16(x: f32) -> u16 {
    half::bf16::from_f32(x).to_bits()
}
fn bf16_to_f32(b: u16) -> f32 {
    half::bf16::from_bits(b).to_f32()
}

// ---- Q4_K SOA fixture (the per-expert layout the oneDNN Q4_K MoE path consumes) ----
//
// AOS-packed buffer of n_blk = n_experts * nrows * bpr super-blocks, each
// [d(fp16) dmin(fp16) sc[12] qs[128]]. `nrows` is the FULL fused row count
// (nrows_full = 2*intermediate), so consecutive experts are spaced by the real
// fused stride and each super-block holds distinct weights.
fn make_q4k_packed(n_experts: usize, nrows: usize, ncols: usize, seed_base: u64) -> Vec<u8> {
    let bpr = ncols / QK_K;
    let n_blk = n_experts * nrows * bpr;
    let mut out = Vec::with_capacity(n_blk * Q4K_BLK);
    let mut s = seed_base;
    for _ in 0..n_blk {
        let dbits: u16 = 0x3000 + ((lcg(&mut s) as u16) & 0x01FF);
        let dmbits: u16 = 0x2E00 + ((lcg(&mut s) as u16) & 0x01FF);
        out.extend_from_slice(&dbits.to_le_bytes());
        out.extend_from_slice(&dmbits.to_le_bytes());
        for _ in 0..12 {
            out.push((lcg(&mut s) >> 33) as u8);
        }
        for _ in 0..128 {
            out.push((lcg(&mut s) >> 33) as u8);
        }
    }
    out
}

fn split_q4k_to_soa(packed: &[u8]) -> (Vec<u8>, Vec<u8>, Vec<u8>, Vec<u8>) {
    let n_blk = packed.len() / Q4K_BLK;
    let mut d = Vec::with_capacity(n_blk * 2);
    let mut dmin = Vec::with_capacity(n_blk * 2);
    let mut sc = Vec::with_capacity(n_blk * 12);
    let mut qs = Vec::with_capacity(n_blk * 128);
    for b in 0..n_blk {
        let src = &packed[b * Q4K_BLK..(b + 1) * Q4K_BLK];
        d.extend_from_slice(&src[0..2]);
        dmin.extend_from_slice(&src[2..4]);
        sc.extend_from_slice(&src[4..16]);
        qs.extend_from_slice(&src[16..144]);
    }
    (d, dmin, sc, qs)
}

fn decode_q4k_scales(scales: &[u8]) -> ([f32; 8], [f32; 8]) {
    let mut sc = [0f32; 8];
    let mut mn = [0f32; 8];
    for j in 0..4 {
        sc[j] = (scales[j] & 63) as f32;
        mn[j] = (scales[j + 4] & 63) as f32;
    }
    for j in 4..8 {
        let j4 = j - 4;
        sc[j] = (((scales[j + 4] & 0x0F) | ((scales[j4] >> 6) << 4)) & 0xFF) as f32;
        mn[j] = (((scales[j + 4] >> 4) | ((scales[j] >> 6) << 4)) & 0xFF) as f32;
    }
    (sc, mn)
}

/// CPU reference: dequant the FUSED Q4_K SOA for ONE (expert, half) at the TRUE
/// fused base block (`base_blk` super-blocks), then matmul
/// out[m,n] = sum_k input[m,k] * W[n,k]. Mirrors dequant_q4k_to_bf16 math.
/// The kernel must agree with this; a wrong stride reads from the wrong base.
#[allow(clippy::too_many_arguments)]
fn cpu_q4k_gemm_ref(
    d: &[u8],
    dmin: &[u8],
    sc_b: &[u8],
    qs: &[u8],
    base_blk: usize,
    input_bf16: &[u16],
    m: usize,
    n: usize,
    k: usize,
) -> Vec<f32> {
    let bpr = k / QK_K;
    let input: Vec<f32> = input_bf16.iter().map(|&b| bf16_to_f32(b)).collect();
    let mut out = vec![0f32; m * n];
    for row in 0..n {
        let row_blk_base = base_blk + row * bpr;
        for b in 0..bpr {
            let blk = row_blk_base + b;
            let dv = f16_to_f32(u16::from_le_bytes([d[blk * 2], d[blk * 2 + 1]]));
            let dmv = f16_to_f32(u16::from_le_bytes([dmin[blk * 2], dmin[blk * 2 + 1]]));
            let (s, mn) = decode_q4k_scales(&sc_b[blk * 12..blk * 12 + 12]);
            let qs_p = &qs[blk * 128..blk * 128 + 128];
            let col = b * QK_K;
            for chunk in 0..4usize {
                let is_lo = 2 * chunk;
                let is_hi = 2 * chunk + 1;
                let dsl = dv * s[is_lo];
                let dml = dmv * mn[is_lo];
                let dsh = dv * s[is_hi];
                let dmh = dmv * mn[is_hi];
                for l in 0..32 {
                    let byte = qs_p[chunk * 32 + l];
                    let w_lo = (byte & 0x0F) as f32 * dsl - dml;
                    let w_hi = (byte >> 4) as f32 * dsh - dmh;
                    let kl = col + is_lo * 32 + l;
                    let kh = col + is_hi * 32 + l;
                    for mrow in 0..m {
                        out[mrow * n + row] += w_lo * input[mrow * k + kl];
                        out[mrow * n + row] += w_hi * input[mrow * k + kh];
                    }
                }
            }
        }
    }
    out
}

struct Acc {
    cos: f64,
    max_rel: f32,
    rel_rms: f32,
}
fn acc_stats(a: &[f32], b: &[f32]) -> Acc {
    assert_eq!(a.len(), b.len());
    let mut dot = 0f64;
    let mut na = 0f64;
    let mut nb = 0f64;
    let mut max_rel = 0f32;
    let mut sum_sq = 0f64;
    let mut ref_sq = 0f64;
    for i in 0..a.len() {
        let (x, y) = (a[i] as f64, b[i] as f64);
        dot += x * y;
        na += x * x;
        nb += y * y;
        let diff = (a[i] - b[i]).abs();
        let rel = diff / b[i].abs().max(1e-6);
        if rel > max_rel {
            max_rel = rel;
        }
        sum_sq += (diff as f64).powi(2);
        ref_sq += y * y;
    }
    let cos = dot / (na.sqrt() * nb.sqrt() + 1e-30);
    let rel_rms = (sum_sq / (ref_sq + 1e-30)).sqrt() as f32;
    Acc { cos, max_rel, rel_rms }
}

#[laiath_test_macros::laiath_test(
    wl = "ALL",
    suite = "Nightly",
    tier = "T2",
    status = "active",
    needs_gpu = "inference",
    model = "model-agnostic",
    feature = "M3-batching",
    exe = "none",
    api = "none",
    judgment = "deterministic-assert"
)]
#[test]
#[ignore = "GPU correctness ULT; run on demand via --ignored. Not test-suite gated."]
fn q4k_dpas_ws_strided_fused_vs_ref() {
    let gpu = GpuDevice::init().expect("GPU init");
    eprintln!("[q4k_ws_strided_fused] device: {}", gpu.device_name());

    // Gemma4 gate/up shape, FUSED.
    let intermediate = 704usize; // N_total per half
    let hidden = 2816usize; // K
    let n = intermediate;
    let k = hidden;
    let bpr = k / QK_K; // 11
    let nrows_full = 2 * intermediate; // 1408 (gate-half + up-half)
    let n_experts = 3usize; // ≥3 — MUST exercise eid≥1
    let m = 64usize; // tokens

    // Fused per-expert SOA strides (mirrors moe_gemma4.rs and the strided GGEMV).
    let exp_stride_d_elems = (nrows_full * bpr) as i64; // fp16 elements
    let exp_stride_sc_bytes = (nrows_full * bpr * 12) as i64;
    let exp_stride_qs_bytes = (nrows_full * bpr * 128) as i64;
    let row_off_gate = 0i64;
    let row_off_up = (intermediate * bpr) as i64; // up-half row offset (super-blocks)

    eprintln!(
        "[q4k_ws_strided_fused] N(half)={n} K={k} bpr={bpr} nrows_full={nrows_full} \
         E={n_experts} M={m}  exp_stride_d={exp_stride_d_elems} row_off_up={row_off_up}"
    );

    // ---- ONE fused weight buffer holding all E experts ----
    let packed = make_q4k_packed(n_experts, nrows_full, k, 0xC0FFEE);
    let (hd, hdm, hsc, hqs) = split_q4k_to_soa(&packed);
    let d_d = gpu.alloc::<u8>(hd.len()).unwrap();
    d_d.copy_from_host(&hd).unwrap();
    let d_dm = gpu.alloc::<u8>(hdm.len()).unwrap();
    d_dm.copy_from_host(&hdm).unwrap();
    let d_sc = gpu.alloc::<u8>(hsc.len()).unwrap();
    d_sc.copy_from_host(&hsc).unwrap();
    let d_qs = gpu.alloc::<u8>(hqs.len()).unwrap();
    d_qs.copy_from_host(&hqs).unwrap();

    // ---- Activation [m, k] bf16 ----
    let input_bf16: Vec<u16> = (0..m * k)
        .map(|i| f32_to_bf16(((i as f32) * 0.0007).sin() * 0.5))
        .collect();
    let d_in = gpu.alloc::<u16>(input_bf16.len()).unwrap();
    d_in.copy_from_host(&input_bf16).unwrap();

    let d_out_ws = gpu.alloc::<u16>(m * n).unwrap();
    let d_out_nonstrided = gpu.alloc::<u16>(m * n).unwrap();

    let mut worst_cos = 1.0f64;
    let mut worst_rel = 0.0f32;
    let mut worst_rel_rms = 0.0f32;
    // Sanity: at least one eid≥1 case must be checked (the whole point).
    let mut checked_eid_ge1 = false;

    for eid in 0..n_experts {
        for (half_name, row_off) in [("gate", row_off_gate), ("up", row_off_up)] {
            if eid >= 1 {
                checked_eid_ge1 = true;
            }
            let chunk_host = vec![eid as i32, 0i32, m as i32];
            let chunk_dev = gpu.alloc::<i32>(3).unwrap();
            chunk_dev.copy_from_host(&chunk_host).unwrap();

            // ---- (A) strided WS kernel ----
            let rc_ws = unsafe {
                laiath_esimd_dpas_ggemm_q4_k_soa_chunked_ws_strided_lgrf(
                    chunk_dev.as_ptr(),
                    1,
                    d_d.as_ptr(),
                    d_dm.as_ptr(),
                    d_sc.as_ptr(),
                    d_qs.as_ptr(),
                    d_in.as_ptr(),
                    d_out_ws.as_mut_ptr(),
                    n as i32,
                    k as i32,
                    exp_stride_d_elems,
                    exp_stride_sc_bytes,
                    exp_stride_qs_bytes,
                    row_off,
                )
            };
            gpu.sync();
            assert_eq!(rc_ws, 0, "WS strided kernel rc != 0 (eid={eid} {half_name})");
            let mut out_ws = vec![0u16; m * n];
            d_out_ws.copy_to_host(&mut out_ws[..]).unwrap();
            let out_ws_f: Vec<f32> = out_ws.iter().map(|&b| bf16_to_f32(b)).collect();

            // ---- CPU dequant-then-matmul ref at the TRUE fused base ----
            let base_blk = eid * nrows_full * bpr + (row_off as usize);
            let cpu_ref = cpu_q4k_gemm_ref(&hd, &hdm, &hsc, &hqs, base_blk, &input_bf16, m, n, k);
            let acc = acc_stats(&out_ws_f, &cpu_ref);
            if acc.cos < worst_cos {
                worst_cos = acc.cos;
            }
            if acc.max_rel > worst_rel {
                worst_rel = acc.max_rel;
            }
            if acc.rel_rms > worst_rel_rms {
                worst_rel_rms = acc.rel_rms;
            }

            // ---- (B) bit-identity vs NON-strided WS kernel, eid=0 gate only.
            // For eid=0 gate-half the non-strided kernel's hardcoded base
            // (eid*N_total*bpr) == the strided base (0), so both run identical
            // compute → must be byte-identical. (For eid≥1 or up-half the
            // non-strided kernel reads the WRONG region — that's the bug — so we
            // do NOT compare against it there.)
            let mut bit_note = String::from("(no bit-id check)");
            if eid == 0 && half_name == "gate" {
                let rc_ns = unsafe {
                    laiath_esimd_dpas_ggemm_q4_k_soa_chunked_ws_lgrf(
                        chunk_dev.as_ptr(),
                        1,
                        d_d.as_ptr(),
                        d_dm.as_ptr(),
                        d_sc.as_ptr(),
                        d_qs.as_ptr(),
                        d_in.as_ptr(),
                        d_out_nonstrided.as_mut_ptr(),
                        n as i32,
                        k as i32,
                    )
                };
                gpu.sync();
                assert_eq!(rc_ns, 0, "non-strided WS kernel rc != 0");
                let mut out_ns = vec![0u16; m * n];
                d_out_nonstrided.copy_to_host(&mut out_ns[..]).unwrap();
                let n_diff = (0..m * n).filter(|&i| out_ws[i] != out_ns[i]).count();
                assert_eq!(
                    n_diff, 0,
                    "strided WS (row_off=0) NOT byte-identical to non-strided WS \
                     at eid=0 gate ({n_diff} u16 differ) — the index math perturbed \
                     the compute path"
                );
                bit_note = format!("bit-id vs non-strided OK ({n_diff} differ)");
            }

            eprintln!(
                "  eid={eid} {half_name:>4} (base_blk={base_blk}): vs-CPU \
                 cos={:.6} max_rel={:.3e} rel_rms={:.3e}  {bit_note}",
                acc.cos, acc.max_rel, acc.rel_rms
            );
        }
    }

    eprintln!(
        "[q4k_ws_strided_fused] worst over {n_experts} experts × {{gate,up}}: \
         cos={worst_cos:.6} max_rel={worst_rel:.3e} rel_rms={worst_rel_rms:.3e}"
    );
    eprintln!(
        "    (eid≥1 cases are the ones the non-strided WS kernel corrupts; if the \
         stride math were wrong, vs-CPU would diverge HARD there.)"
    );

    assert!(
        checked_eid_ge1,
        "test bug: never exercised eid>=1 — the whole point of this gate"
    );
    // GEMM-numeric bar vs the CPU reference (DPAS f32-accum vs scalar f32 only
    // differs in low bf16 bits). A wrong stride at eid≥1 reads the wrong weights
    // and blows this up (cos≪1), which is the bug detector.
    assert!(
        worst_cos >= 0.9999 || worst_rel < 1e-2,
        "strided WS Q4_K GEMM failed vs CPU ref at some (expert,half): \
         cos={worst_cos:.6} max_rel={worst_rel:.3e} rel_rms={worst_rel_rms:.3e} \
         — likely the eid>=1 fused-stride bug"
    );
}

#[cfg(test)]
mod __laiath_dump {
    laiath_test_meta::dump_meta_test!();
}
