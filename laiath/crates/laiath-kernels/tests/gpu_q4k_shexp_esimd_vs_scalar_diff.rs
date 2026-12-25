// Copyright (C) 2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0

//! Tier-1 differential micro-harness: ESIMD f32-in/f32-out Q4_K SOA matvec
//! vs the SCALAR SOA matvec it replaces (issue #1015).
//!
//! Context: `laiath_moe_fused_int4`'s Q4_K shared-expert branch
//! (`shexp_dtype==12`, `element_wise_int4.cpp:3982`) had a `use_bf16==false`
//! f32 fallback sub-path dispatching the bare scalar sub-group kernel
//! `laiath_dequant_matvec_q4_k_soa_aosparity` (`dequant_matvec.cpp:1110`) for
//! the gate/up/down GEMVs. That scalar kernel is replaced at the three call
//! sites by the new ESIMD kernel
//! `laiath_esimd_dequant_matvec_q4_k_soa_aosparity`
//! (`esimd_dequant_matvec.cpp`, clone of the proven bf16-in Q4_K ESIMD kernel
//! from PR #1014 with the input load retyped bf16->f32).
//!
//! Golden = the scalar kernel (f32 in / f32 out). Candidate = the new ESIMD
//! kernel. Both are fed byte-identical Q4_K SOA weights and the SAME f32
//! input (no bf16 upcast on either side => f32-vs-f32, tight tolerance).
//!
//! Tolerance (design doc Field 10, mirrors #1014's tightened f32 bound):
//!   max_rel < 1e-3   (per-row |cand-gold| / (|gold| + 1e-3))
//!   rel_rms < 1e-4   (sqrt(mean((cand-gold)^2)) / sqrt(mean(gold^2)))
//!
//! Shapes (M=1 each; nrows chosen to also stress the partial-last-group path
//! and the K_SPLIT/VL ladder branches -- design doc Field 10 shape table):
//!   shexp_gate_up  : nrows=512,  ncols=2048  (VL=512, K_SPLIT=2)
//!   shexp_down     : nrows=2048, ncols=512   (VL=512, K_SPLIT=1)
//!   ladder_ksplit4 : nrows=512,  ncols=4096  (VL=512, K_SPLIT=4)
//!   ladder_vl256   : nrows=512,  ncols=256   (VL=256, K_SPLIT=1)
//!   tail_partial   : nrows=6,    ncols=2048  (nrows%ROWS!=0, last group partial)
//!   tail_tiny      : nrows=2,    ncols=2048  (nrows<ROWS, early n<nrows guard)
//!
//! PASS => the ESIMD fallback kernel is numerically equivalent to the scalar
//!         golden it replaces, at the shexp shapes and every ladder branch.
//! FAIL => real dequant/layout bug (Field 10 tolerance is tight enough that
//!         fp re-association alone cannot explain a failure); do NOT loosen
//!         the tolerance, route back to kernel-design-impl D-1.
//!
//! Run: cargo test -p laiath-kernels --features sycl \
//!        --test gpu_q4k_shexp_esimd_vs_scalar_diff -- --nocapture

#![cfg(feature = "sycl")]

use laiath_kernels::dequant;
use laiath_kernels::gpu::GpuDevice;

const QK_K: usize = 256;

/// Deterministic splitmix64 -> uniform f32 in [0,1).
struct Rng(u64);
impl Rng {
    fn new(seed: u64) -> Self {
        Rng(seed)
    }
    fn next_u64(&mut self) -> u64 {
        self.0 = self.0.wrapping_add(0x9E3779B97F4A7C15);
        let mut z = self.0;
        z = (z ^ (z >> 30)).wrapping_mul(0xBF58476D1CE4E5B9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94D049BB133111EB);
        z ^ (z >> 31)
    }
    fn unit(&mut self) -> f32 {
        (self.next_u64() >> 40) as f32 / (1u64 << 24) as f32
    }
    fn byte(&mut self) -> u8 {
        (self.next_u64() & 0xFF) as u8
    }
}

/// Run the differential for one shape. Returns (max_rel, rel_rms).
fn run_shape(gpu: &GpuDevice, name: &str, nrows: usize, ncols: usize) -> (f32, f32) {
    assert_eq!(ncols % QK_K, 0, "ncols must be a multiple of QK_K=256");
    let bpr = ncols / QK_K; // blocks per row
    let mut rng = Rng::new(0x1015_0000 ^ (nrows as u64) ^ ((ncols as u64) << 20));

    // --- Build Q4_K SOA planes (byte-identical layout for BOTH kernels) ---
    let plane = nrows * bpr;
    let mut d = vec![0u16; plane];
    let mut dmin = vec![0u16; plane];
    for i in 0..plane {
        d[i] = half::f16::from_f32(0.003 + 0.012 * rng.unit()).to_bits();
        dmin[i] = half::f16::from_f32(0.001 + 0.006 * rng.unit()).to_bits();
    }
    let mut scales = vec![0u8; plane * 12];
    for b in &mut scales {
        *b = rng.byte();
    }
    let mut qs = vec![0u8; plane * 128];
    for b in &mut qs {
        *b = rng.byte();
    }

    // --- Input: f32 in [-1,1], IDENTICAL bytes fed to both kernels ---
    let mut input = vec![0f32; ncols];
    for v in &mut input {
        *v = 2.0 * rng.unit() - 1.0;
    }

    // --- Device buffers ---
    let d_d = gpu.alloc::<u16>(plane).expect("alloc d");
    let d_dmin = gpu.alloc::<u16>(plane).expect("alloc dmin");
    let d_sc = gpu.alloc::<u8>(plane * 12).expect("alloc scales");
    let d_qs = gpu.alloc::<u8>(plane * 128).expect("alloc qs");
    d_d.copy_from_host(&d).expect("h2d d");
    d_dmin.copy_from_host(&dmin).expect("h2d dmin");
    d_sc.copy_from_host(&scales).expect("h2d scales");
    d_qs.copy_from_host(&qs).expect("h2d qs");

    let d_in = gpu.alloc::<f32>(ncols).expect("alloc input");
    d_in.copy_from_host(&input).expect("h2d input");

    let d_out_gold = gpu.alloc::<f32>(nrows).expect("alloc out_gold");
    let d_out_cand = gpu.alloc::<f32>(nrows).expect("alloc out_cand");
    d_out_gold.copy_from_host(&vec![0f32; nrows]).expect("zero gold");
    d_out_cand.copy_from_host(&vec![0f32; nrows]).expect("zero cand");

    // --- GOLDEN: scalar SOA aosparity kernel (f32 in, f32 out) ---
    let rc_g = unsafe {
        dequant::laiath_dequant_matvec_q4_k_soa_aosparity(
            d_d.as_ptr() as *const u8,
            d_dmin.as_ptr() as *const u8,
            d_sc.as_ptr(),
            d_qs.as_ptr(),
            d_in.as_ptr(),
            d_out_gold.as_mut_ptr(),
            nrows as i32,
            ncols as i32,
        )
    };
    assert_eq!(rc_g, 0, "[{name}] golden scalar aosparity kernel rc={rc_g}");

    // --- CANDIDATE: new ESIMD SOA aosparity kernel (f32 in, f32 out) ---
    let rc_c = unsafe {
        dequant::laiath_esimd_dequant_matvec_q4_k_soa_aosparity(
            d_d.as_ptr() as *const u8,
            d_dmin.as_ptr() as *const u8,
            d_sc.as_ptr(),
            d_qs.as_ptr(),
            d_in.as_ptr(),
            d_out_cand.as_mut_ptr(),
            nrows as i32,
            ncols as i32,
        )
    };
    assert_eq!(rc_c, 0, "[{name}] candidate ESIMD aosparity kernel rc={rc_c}");

    gpu.sync();

    let mut out_gold = vec![0f32; nrows];
    let mut out_cand = vec![0f32; nrows];
    d_out_gold.copy_to_host(&mut out_gold).expect("d2h gold");
    d_out_cand.copy_to_host(&mut out_cand).expect("d2h cand");

    // --- Compare: candidate f32 vs golden f32 ---
    let mut max_rel = 0f32;
    let mut worst_row = 0usize;
    let mut sq_err_sum = 0f64;
    let mut sq_gold_sum = 0f64;
    for r in 0..nrows {
        let gold = out_gold[r];
        let cand = out_cand[r];
        let abs = (cand - gold).abs();
        let rel = abs / (gold.abs() + 1e-3);
        if rel > max_rel {
            max_rel = rel;
            worst_row = r;
        }
        sq_err_sum += ((cand - gold) as f64).powi(2);
        sq_gold_sum += (gold as f64).powi(2);
    }
    let rel_rms = ((sq_err_sum / nrows as f64).sqrt() / (sq_gold_sum / nrows as f64).sqrt().max(1e-30)) as f32;
    let wg = out_gold[worst_row];
    let wc = out_cand[worst_row];
    println!(
        "[{name}] nrows={nrows} ncols={ncols} bpr={bpr}  max_rel={max_rel:.4e}  rel_rms={rel_rms:.4e}  \
         worst row={worst_row} gold={wg:.6} cand={wc:.6}"
    );
    (max_rel, rel_rms)
}

#[test]
fn q4k_shexp_esimd_vs_scalar_diff() {
    let gpu = GpuDevice::init().expect("GPU init failed");
    println!("GPU: {}", gpu.device_name());

    // Design doc Field 10: f32-vs-f32, no bf16 upcast on either side -> much
    // tighter tolerance than the bf16io harnesses.
    const MAX_REL_TOL: f32 = 1e-3;
    const REL_RMS_TOL: f32 = 1e-4;

    let shapes: &[(&str, usize, usize)] = &[
        ("shexp_gate_up", 512, 2048),
        ("shexp_down", 2048, 512),
        ("ladder_ksplit4", 512, 4096),
        ("ladder_vl256", 512, 256),
        ("tail_partial", 6, 2048),
        ("tail_tiny", 2, 2048),
    ];

    let mut worst_max_rel = 0f32;
    let mut worst_rel_rms = 0f32;
    for &(name, nrows, ncols) in shapes {
        let (max_rel, rel_rms) = run_shape(&gpu, name, nrows, ncols);
        assert!(
            max_rel < MAX_REL_TOL,
            "[{name}] ESIMD Q4_K shexp matvec DIVERGES from scalar golden \
             (max_rel={max_rel:.4e} >= {MAX_REL_TOL:.1e}) -- real dequant/layout bug, do NOT loosen tolerance"
        );
        assert!(
            rel_rms < REL_RMS_TOL,
            "[{name}] ESIMD Q4_K shexp matvec DIVERGES from scalar golden \
             (rel_rms={rel_rms:.4e} >= {REL_RMS_TOL:.1e}) -- real dequant/layout bug, do NOT loosen tolerance"
        );
        if max_rel > worst_max_rel {
            worst_max_rel = max_rel;
        }
        if rel_rms > worst_rel_rms {
            worst_rel_rms = rel_rms;
        }
    }
    println!(
        "=== worst max_rel={worst_max_rel:.4e} (tol {MAX_REL_TOL:.1e}), worst rel_rms={worst_rel_rms:.4e} (tol {REL_RMS_TOL:.1e}) ==="
    );
    println!("PASS: ESIMD Q4_K shexp matvec matches scalar golden within f32-vs-f32 tolerance");
}

// Note: the mandatory >=2x R2R determinism gate for this kernel lives in
// `gpu_r2r_determinism_test.rs` (design doc Field 12(B)), which registers
// the same shape table against the repo's shared `r2r_util::assert_r2r_bitexact`
// (N=8 runs) harness rather than duplicating a bespoke 2-run check here.

#[cfg(test)]
mod __laiath_dump {
    laiath_test_meta::dump_meta_test!();
}
