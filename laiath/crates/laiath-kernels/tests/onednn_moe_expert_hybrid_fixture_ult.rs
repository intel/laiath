// Copyright (C) 2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0

//! Correctness ULT for all 6 oneDNN MoE expert FFI symbols.
//!
//! Covers all quant formats: Q4_0, Q4_K, Q5_K, Q5_1, Q6_K, Q8_0 plus the
//! pre-dequanted bf16 entry point. Uses CPU dequant + f32 GEMM reference
//! computed at test time from a deterministic seed.
//!
//! Shapes:
//!   - Gate/Up (5 quant formats + bf16_predequanted): N=704, K=2816 (Gemma4)
//!   - Down (Q5_1 + bf16_predequanted): N=2816, K=704 (Gemma4 down)
//!
//! Token counts: {32, 73, 128, 512} -- straddles the MOE_GROUP_GEMM_MIN_SEQ_LEN=65
//! dispatch threshold (Correction 4).
//!
//! Accuracy gate: rel_rms < 1e-2 AND max_rel < 1e-2 for f32 comparison of
//! GPU-bf16-round-tripped output vs CPU-f32 reference. This is the established
//! GEMM-numeric bar (oneDNN dequants to bf16 scratch then runs bf16xBf16 with
//! f32 accumulate internally, so the bf16 intermediate storage introduces
//! quantization noise vs pure f32 CPU reference).
//!
//! Run:
//!   . <path-to>/oneapi_env.sh
//!   cargo test -p laiath-kernels --release --features sycl \
//!     --test onednn_moe_expert_hybrid_fixture_ult -- --nocapture --test-threads=1

#![cfg(feature = "sycl")]

use laiath_kernels::gpu::GpuDevice;

// Include fixture helpers (seed, shapes, builders, CPU refs, accuracy check).
mod fixtures {
    include!("fixtures/onednn_moe_expert_fixture.rs");
}

use fixtures::{
    FIXTURE_SEED, N_GATE_UP, K_GATE_UP, N_DOWN, K_DOWN, TOKEN_COUNTS,
    accuracy_check_f32, bf16_to_f32, f32_to_bf16, f16_to_f32,
    generate_activations, decode_q4k_scales,
    cpu_q4k_gemm_ref, cpu_q5k_gemm_ref, cpu_q5_1_gemm_ref,
    cpu_q6k_gemm_ref, cpu_q8_0_gemm_ref, cpu_q4_0_gemm_ref, cpu_bf16_gemm_ref,
    QK_K, QK5_1,
};

// ============================================================================
//  Test 1: Q4_K
// ============================================================================
#[test]
fn onednn_moe_expert_q4_k() {
    let gpu = GpuDevice::init().expect("GPU init");
    let n = N_GATE_UP;
    let k = K_GATE_UP;
    let (d, dmin, sc, qs) = fixtures::make_q4k_soa(n, k, FIXTURE_SEED);
    let a_seed = FIXTURE_SEED + 1000;

    // Weight device buffers (one upload for all nt)
    let d_w_d    = gpu.alloc::<u8>(d.len()).unwrap();    d_w_d.copy_from_host(&d).unwrap();
    let d_w_dm   = gpu.alloc::<u8>(dmin.len()).unwrap();  d_w_dm.copy_from_host(&dmin).unwrap();
    let d_w_sc   = gpu.alloc::<u8>(sc.len()).unwrap();    d_w_sc.copy_from_host(&sc).unwrap();
    let d_w_qs   = gpu.alloc::<u8>(qs.len()).unwrap();    d_w_qs.copy_from_host(&qs).unwrap();

    // Max-nt activation device buffer (reuse by slicing via nt)
    let nt_max = *TOKEN_COUNTS.iter().max().unwrap();
    let act_max = generate_activations(a_seed, nt_max, k);
    let d_in = gpu.alloc::<u16>(act_max.len()).unwrap();
    d_in.copy_from_host(&act_max).unwrap();

    let d_out = gpu.alloc::<u16>(nt_max * n).unwrap();

    for &nt in &TOKEN_COUNTS {
        // CPU reference uses the first `nt` rows of same activation
        let cpu_ref = cpu_q4k_gemm_ref(&d, &dmin, &sc, &qs, &act_max[..nt * k], nt, n, k);

        let rc = unsafe {
            laiath_kernels::onednn::laiath_onednn_moe_expert_q4_k_bf16io(
                d_w_d.as_ptr() as *const u16,
                d_w_dm.as_ptr() as *const u16,
                d_w_sc.as_ptr(),
                d_w_qs.as_ptr(),
                d_in.as_ptr(),          // entire buffer; kernel reads first nt*k elements
                d_out.as_mut_ptr(),
                nt as i32, n as i32, k as i32,
            )
        };
        gpu.sync();
        assert_eq!(rc, 0, "[q4_k nt={nt}] FFI returned {rc}");

        let mut out = vec![0u16; nt * n];
        d_out.copy_to_host(&mut out).unwrap();
        let out_f32: Vec<f32> = out.iter().map(|&b| bf16_to_f32(b)).collect();
        accuracy_check_f32(&format!("q4_k nt={nt}"), &out_f32, &cpu_ref, 0.01, 2.0);
        eprintln!("  [q4_k nt={nt}] PASS");
    }
}

// ============================================================================
//  Test 2: Q5_K
// ============================================================================
#[test]
fn onednn_moe_expert_q5_k() {
    let gpu = GpuDevice::init().expect("GPU init");
    let n = N_GATE_UP;
    let k = K_GATE_UP;
    let (d, dmin, sc, qh, qs) = fixtures::make_q5k_soa(n, k, FIXTURE_SEED);
    let a_seed = FIXTURE_SEED + 2000;

    let d_w_d   = gpu.alloc::<u8>(d.len()).unwrap();    d_w_d.copy_from_host(&d).unwrap();
    let d_w_dm  = gpu.alloc::<u8>(dmin.len()).unwrap();  d_w_dm.copy_from_host(&dmin).unwrap();
    let d_w_sc  = gpu.alloc::<u8>(sc.len()).unwrap();    d_w_sc.copy_from_host(&sc).unwrap();
    let d_w_qh  = gpu.alloc::<u8>(qh.len()).unwrap();    d_w_qh.copy_from_host(&qh).unwrap();
    let d_w_qs  = gpu.alloc::<u8>(qs.len()).unwrap();    d_w_qs.copy_from_host(&qs).unwrap();

    let nt_max = *TOKEN_COUNTS.iter().max().unwrap();
    let act_max = generate_activations(a_seed, nt_max, k);
    let d_in = gpu.alloc::<u16>(act_max.len()).unwrap();
    d_in.copy_from_host(&act_max).unwrap();
    let d_out = gpu.alloc::<u16>(nt_max * n).unwrap();

    for &nt in &TOKEN_COUNTS {
        let cpu_ref = cpu_q5k_gemm_ref(&d, &dmin, &sc, &qh, &qs, &act_max[..nt * k], nt, n, k);

        let rc = unsafe {
            laiath_kernels::onednn::laiath_onednn_moe_expert_q5_k_bf16io(
                d_w_d.as_ptr() as *const u16,
                d_w_dm.as_ptr() as *const u16,
                d_w_sc.as_ptr(),
                d_w_qh.as_ptr(),
                d_w_qs.as_ptr(),
                d_in.as_ptr(),
                d_out.as_mut_ptr(),
                nt as i32, n as i32, k as i32,
            )
        };
        gpu.sync();
        assert_eq!(rc, 0, "[q5_k nt={nt}] FFI returned {rc}");

        let mut out = vec![0u16; nt * n];
        d_out.copy_to_host(&mut out).unwrap();
        let out_f32: Vec<f32> = out.iter().map(|&b| bf16_to_f32(b)).collect();
        accuracy_check_f32(&format!("q5_k nt={nt}"), &out_f32, &cpu_ref, 0.01, 2.0);
        eprintln!("  [q5_k nt={nt}] PASS");
    }
}

// ============================================================================
//  Test 3: Q5_1 (DOWN shape - N=2816, K=704)
// ============================================================================
#[test]
fn onednn_moe_expert_q5_1() {
    let gpu = GpuDevice::init().expect("GPU init");
    let n = N_DOWN;
    let k = K_DOWN;
    let (d, m, qh, qs) = fixtures::make_q5_1_soa(n, k, FIXTURE_SEED);
    let a_seed = FIXTURE_SEED + 3000;

    let d_w_d  = gpu.alloc::<u8>(d.len()).unwrap();   d_w_d.copy_from_host(&d).unwrap();
    let d_w_m  = gpu.alloc::<u8>(m.len()).unwrap();   d_w_m.copy_from_host(&m).unwrap();
    let d_w_qh = gpu.alloc::<u8>(qh.len()).unwrap();  d_w_qh.copy_from_host(&qh).unwrap();
    let d_w_qs = gpu.alloc::<u8>(qs.len()).unwrap();  d_w_qs.copy_from_host(&qs).unwrap();

    let nt_max = *TOKEN_COUNTS.iter().max().unwrap();
    let act_max = generate_activations(a_seed, nt_max, k);
    let d_in = gpu.alloc::<u16>(act_max.len()).unwrap();
    d_in.copy_from_host(&act_max).unwrap();
    let d_out = gpu.alloc::<u16>(nt_max * n).unwrap();

    for &nt in &TOKEN_COUNTS {
        let cpu_ref = cpu_q5_1_gemm_ref(&d, &m, &qh, &qs, &act_max[..nt * k], nt, n, k);

        let rc = unsafe {
            laiath_kernels::onednn::laiath_onednn_moe_expert_q5_1_bf16io(
                d_w_d.as_ptr() as *const u16,
                d_w_m.as_ptr() as *const u16,
                d_w_qh.as_ptr(),
                d_w_qs.as_ptr(),
                d_in.as_ptr(),
                d_out.as_mut_ptr(),
                nt as i32, n as i32, k as i32,
            )
        };
        gpu.sync();
        assert_eq!(rc, 0, "[q5_1 nt={nt}] FFI returned {rc}");

        let mut out = vec![0u16; nt * n];
        d_out.copy_to_host(&mut out).unwrap();
        let out_f32: Vec<f32> = out.iter().map(|&b| bf16_to_f32(b)).collect();
        accuracy_check_f32(&format!("q5_1 nt={nt}"), &out_f32, &cpu_ref, 0.01, 2.0);
        eprintln!("  [q5_1 nt={nt}] PASS");
    }
}

// ============================================================================
//  Test 4: Q6_K
// ============================================================================
#[test]
fn onednn_moe_expert_q6_k() {
    let gpu = GpuDevice::init().expect("GPU init");
    let n = N_GATE_UP;
    let k = K_GATE_UP;
    let (ql, qh, sc, d) = fixtures::make_q6k_soa(n, k, FIXTURE_SEED);
    let a_seed = FIXTURE_SEED + 4000;

    let d_w_ql = gpu.alloc::<u8>(ql.len()).unwrap();  d_w_ql.copy_from_host(&ql).unwrap();
    let d_w_qh = gpu.alloc::<u8>(qh.len()).unwrap();  d_w_qh.copy_from_host(&qh).unwrap();
    let d_w_sc = gpu.alloc::<u8>(sc.len()).unwrap();  d_w_sc.copy_from_host(&sc).unwrap();
    let d_w_d  = gpu.alloc::<u8>(d.len()).unwrap();   d_w_d.copy_from_host(&d).unwrap();

    let nt_max = *TOKEN_COUNTS.iter().max().unwrap();
    let act_max = generate_activations(a_seed, nt_max, k);
    let d_in = gpu.alloc::<u16>(act_max.len()).unwrap();
    d_in.copy_from_host(&act_max).unwrap();
    let d_out = gpu.alloc::<u16>(nt_max * n).unwrap();

    for &nt in &TOKEN_COUNTS {
        let cpu_ref = cpu_q6k_gemm_ref(&ql, &qh, &sc, &d, &act_max[..nt * k], nt, n, k);

        let rc = unsafe {
            laiath_kernels::onednn::laiath_onednn_moe_expert_q6_k_bf16io(
                d_w_ql.as_ptr(),
                d_w_qh.as_ptr(),
                d_w_sc.as_ptr() as *const i8,
                d_w_d.as_ptr() as *const u16,
                d_in.as_ptr(),
                d_out.as_mut_ptr(),
                nt as i32, n as i32, k as i32,
            )
        };
        gpu.sync();
        assert_eq!(rc, 0, "[q6_k nt={nt}] FFI returned {rc}");

        let mut out = vec![0u16; nt * n];
        d_out.copy_to_host(&mut out).unwrap();
        let out_f32: Vec<f32> = out.iter().map(|&b| bf16_to_f32(b)).collect();
        accuracy_check_f32(&format!("q6_k nt={nt}"), &out_f32, &cpu_ref, 0.01, 2.0);
        eprintln!("  [q6_k nt={nt}] PASS");
    }
}

// ============================================================================
//  Test 5: Q8_0
// ============================================================================
#[test]
fn onednn_moe_expert_q8_0() {
    let gpu = GpuDevice::init().expect("GPU init");
    let n = N_GATE_UP;
    let k = K_GATE_UP;
    let (scales, values) = fixtures::make_q8_0_soa(n, k, FIXTURE_SEED);
    let a_seed = FIXTURE_SEED + 5000;

    let d_w_sc = gpu.alloc::<u8>(scales.len()).unwrap();  d_w_sc.copy_from_host(&scales).unwrap();
    let d_w_vl = gpu.alloc::<u8>(values.len()).unwrap();  d_w_vl.copy_from_host(&values).unwrap();

    let nt_max = *TOKEN_COUNTS.iter().max().unwrap();
    let act_max = generate_activations(a_seed, nt_max, k);
    let d_in = gpu.alloc::<u16>(act_max.len()).unwrap();
    d_in.copy_from_host(&act_max).unwrap();
    let d_out = gpu.alloc::<u16>(nt_max * n).unwrap();

    for &nt in &TOKEN_COUNTS {
        let cpu_ref = cpu_q8_0_gemm_ref(&scales, &values, &act_max[..nt * k], nt, n, k);

        let rc = unsafe {
            laiath_kernels::onednn::laiath_onednn_moe_expert_q8_0_bf16io(
                d_w_sc.as_ptr() as *const u16,
                d_w_vl.as_ptr() as *const i8,
                d_in.as_ptr(),
                d_out.as_mut_ptr(),
                nt as i32, n as i32, k as i32,
            )
        };
        gpu.sync();
        assert_eq!(rc, 0, "[q8_0 nt={nt}] FFI returned {rc}");

        let mut out = vec![0u16; nt * n];
        d_out.copy_to_host(&mut out).unwrap();
        let out_f32: Vec<f32> = out.iter().map(|&b| bf16_to_f32(b)).collect();
        accuracy_check_f32(&format!("q8_0 nt={nt}"), &out_f32, &cpu_ref, 0.01, 2.0);
        eprintln!("  [q8_0 nt={nt}] PASS");
    }
}

// ============================================================================
//  Test 6: Q4_0
// ============================================================================
#[test]
fn onednn_moe_expert_q4_0() {
    let gpu = GpuDevice::init().expect("GPU init");
    let n = N_GATE_UP;
    let k = K_GATE_UP;
    let (scales, qs) = fixtures::make_q4_0_soa(n, k, FIXTURE_SEED);
    let a_seed = FIXTURE_SEED + 6000;

    let d_w_sc = gpu.alloc::<u8>(scales.len()).unwrap();  d_w_sc.copy_from_host(&scales).unwrap();
    let d_w_qs = gpu.alloc::<u8>(qs.len()).unwrap();      d_w_qs.copy_from_host(&qs).unwrap();

    let nt_max = *TOKEN_COUNTS.iter().max().unwrap();
    let act_max = generate_activations(a_seed, nt_max, k);
    let d_in = gpu.alloc::<u16>(act_max.len()).unwrap();
    d_in.copy_from_host(&act_max).unwrap();
    let d_out = gpu.alloc::<u16>(nt_max * n).unwrap();

    for &nt in &TOKEN_COUNTS {
        let cpu_ref = cpu_q4_0_gemm_ref(&scales, &qs, &act_max[..nt * k], nt, n, k);

        let rc = unsafe {
            laiath_kernels::onednn::laiath_onednn_moe_expert_q4_0_bf16io(
                d_w_sc.as_ptr() as *const u16,
                d_w_qs.as_ptr(),
                d_in.as_ptr(),
                d_out.as_mut_ptr(),
                nt as i32, n as i32, k as i32,
            )
        };
        gpu.sync();
        assert_eq!(rc, 0, "[q4_0 nt={nt}] FFI returned {rc}");

        let mut out = vec![0u16; nt * n];
        d_out.copy_to_host(&mut out).unwrap();
        let out_f32: Vec<f32> = out.iter().map(|&b| bf16_to_f32(b)).collect();
        accuracy_check_f32(&format!("q4_0 nt={nt}"), &out_f32, &cpu_ref, 0.01, 2.0);
        eprintln!("  [q4_0 nt={nt}] PASS");
    }
}


// ============================================================================
//  Test 7: bf16_predequanted at BOTH shapes
// ============================================================================

/// Dequant Q4_K weight matrix to bf16 (pre-dequanted format).
fn build_predeq_weight_gate_up() -> Vec<u16> {
    let n = N_GATE_UP;
    let k = K_GATE_UP;
    let (d, dmin, sc, qs) = fixtures::make_q4k_soa(n, k, FIXTURE_SEED);
    let bpr = k / QK_K;
    let mut w = Vec::with_capacity(n * k);
    for row in 0..n {
        for b in 0..bpr {
            let blk = row * bpr + b;
            let dv = f16_to_f32(u16::from_le_bytes([d[blk * 2], d[blk * 2 + 1]]));
            let dmv = f16_to_f32(u16::from_le_bytes([dmin[blk * 2], dmin[blk * 2 + 1]]));
            let (s, mn) = decode_q4k_scales(&sc[blk * 12..blk * 12 + 12]);
            let qs_p = &qs[blk * 128..blk * 128 + 128];
            for chunk in 0..4usize {
                let is_lo = 2 * chunk;
                let is_hi = 2 * chunk + 1;
                let dsl = dv * s[is_lo]; let dml = dmv * mn[is_lo];
                let dsh = dv * s[is_hi]; let dmh = dmv * mn[is_hi];
                for l in 0..32 {
                    let byte = qs_p[chunk * 32 + l];
                    let w_lo = (byte & 0x0F) as f32 * dsl - dml;
                    let w_hi = (byte >> 4) as f32 * dsh - dmh;
                    w.push(f32_to_bf16(w_lo));
                    w.push(f32_to_bf16(w_hi));
                }
            }
        }
    }
    w
}

/// Dequant Q5_1 weight matrix to bf16 (pre-dequanted format, down shape).
fn build_predeq_weight_down() -> Vec<u16> {
    let n = N_DOWN;
    let k = K_DOWN;
    let (d, m, qh, qs) = fixtures::make_q5_1_soa(n, k, FIXTURE_SEED);
    let bpr = k / QK5_1;
    let mut w = Vec::with_capacity(n * k);
    for row in 0..n {
        for b in 0..bpr {
            let blk = row * bpr + b;
            let dv = f16_to_f32(u16::from_le_bytes([d[blk * 2], d[blk * 2 + 1]]));
            let mv = f16_to_f32(u16::from_le_bytes([m[blk * 2], m[blk * 2 + 1]]));
            let qh_p = &qh[blk * 4..blk * 4 + 4];
            let qs_p = &qs[blk * 16..blk * 16 + 16];
            let qh_u32 = u32::from_le_bytes([qh_p[0], qh_p[1], qh_p[2], qh_p[3]]);
            for j in 0..16usize {
                let lo_n = (qs_p[j] & 0x0F) as i32;
                let hi_n = ((qs_p[j] >> 4) & 0x0F) as i32;
                let lo_bit = ((qh_u32 >> j) & 0x01) as i32;
                let hi_bit = ((qh_u32 >> (j + 16)) & 0x01) as i32;
                let q5_lo = (lo_n | (lo_bit << 4)) as f32;
                let q5_hi = (hi_n | (hi_bit << 4)) as f32;
                let w_lo = q5_lo * dv + mv;
                let w_hi = q5_hi * dv + mv;
                w.push(f32_to_bf16(w_lo));
                w.push(f32_to_bf16(w_hi));
            }
        }
    }
    w
}

#[test]
fn onednn_moe_expert_bf16_predequanted() {
    let gpu = GpuDevice::init().expect("GPU init");

    // --- Gate/Up shape ---
    let n = N_GATE_UP;
    let k = K_GATE_UP;
    let w_bf16 = build_predeq_weight_gate_up();
    let d_w = gpu.alloc::<u16>(w_bf16.len()).unwrap();
    d_w.copy_from_host(&w_bf16).unwrap();

    let nt_max = *TOKEN_COUNTS.iter().max().unwrap();
    let a_seed_gu = FIXTURE_SEED + 7000;
    let act_max_gu = generate_activations(a_seed_gu, nt_max, k);
    let d_in_gu = gpu.alloc::<u16>(act_max_gu.len()).unwrap();
    d_in_gu.copy_from_host(&act_max_gu).unwrap();
    let d_out_gu = gpu.alloc::<u16>(nt_max * n).unwrap();

    for &nt in &TOKEN_COUNTS {
        let cpu_ref = cpu_bf16_gemm_ref(&w_bf16, &act_max_gu[..nt * k], nt, n, k);

        let rc = unsafe {
            laiath_kernels::onednn::laiath_onednn_moe_expert_bf16_predequanted(
                d_w.as_ptr(),
                d_in_gu.as_ptr(),
                d_out_gu.as_mut_ptr(),
                nt as i32, n as i32, k as i32,
            )
        };
        gpu.sync();
        assert_eq!(rc, 0, "[bf16_predeq_gu nt={nt}] FFI returned {rc}");

        let mut out = vec![0u16; nt * n];
        d_out_gu.copy_to_host(&mut out).unwrap();
        let out_f32: Vec<f32> = out.iter().map(|&b| bf16_to_f32(b)).collect();
        accuracy_check_f32(&format!("bf16_predeq_gu nt={nt}"), &out_f32, &cpu_ref, 0.01, 2.0);
        eprintln!("  [bf16_predeq_gu nt={nt}] PASS");
    }

    // --- Down shape ---
    let n2 = N_DOWN;
    let k2 = K_DOWN;
    let w_bf16_down = build_predeq_weight_down();
    let d_w_down = gpu.alloc::<u16>(w_bf16_down.len()).unwrap();
    d_w_down.copy_from_host(&w_bf16_down).unwrap();

    let a_seed_down = FIXTURE_SEED + 8000;
    let act_max_down = generate_activations(a_seed_down, nt_max, k2);
    let d_in_down = gpu.alloc::<u16>(act_max_down.len()).unwrap();
    d_in_down.copy_from_host(&act_max_down).unwrap();
    let d_out_down = gpu.alloc::<u16>(nt_max * n2).unwrap();

    for &nt in &TOKEN_COUNTS {
        let cpu_ref = cpu_bf16_gemm_ref(&w_bf16_down, &act_max_down[..nt * k2], nt, n2, k2);

        let rc = unsafe {
            laiath_kernels::onednn::laiath_onednn_moe_expert_bf16_predequanted(
                d_w_down.as_ptr(),
                d_in_down.as_ptr(),
                d_out_down.as_mut_ptr(),
                nt as i32, n2 as i32, k2 as i32,
            )
        };
        gpu.sync();
        assert_eq!(rc, 0, "[bf16_predeq_down nt={nt}] FFI returned {rc}");

        let mut out = vec![0u16; nt * n2];
        d_out_down.copy_to_host(&mut out).unwrap();
        let out_f32: Vec<f32> = out.iter().map(|&b| bf16_to_f32(b)).collect();
        accuracy_check_f32(&format!("bf16_predeq_down nt={nt}"), &out_f32, &cpu_ref, 0.01, 2.0);
        eprintln!("  [bf16_predeq_down nt={nt}] PASS");
    }
}

#[cfg(test)]
mod __laiath_dump {
    laiath_test_meta::dump_meta_test!();
}
