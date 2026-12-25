// Copyright (C) 2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0

//! Tier-1 differential micro-harness: fused Q4_K shexp-DOWN + scaled_accum
//! kernel vs a bit-exact scalar (non-ESIMD) golden reference for the same
//! projection.
//!
//! Context: `.laiath/workspace/q4k-shexp-down-fused-design-2026-07-24.md`
//! (§13.3) added `laiath_esimd_moe_shexp_down_scaled_accum_q4_k_soa_bf16`
//! (+`_m`) so the pruned-v2 20 Q4_K-down-dtype shexp layers get a fused
//! decode/MTP-verify fast path instead of falling through to the scalar
//! `else` in `element_wise_int4.cpp` (`:3921-3997`), which for the Q4_K-down
//! sub-branch (`:3957-3968`) actually dispatches the ESIMD scalar SOA kernel
//! `laiath_esimd_dequant_matvec_q4_k_soa_aosparity` to get the raw down
//! projection dot product, then applies the scaled_accum-into-bf16 RMW on
//! the host/C side (`prev + scalar*dot`, RTE round to bf16) exactly as the
//! `cpu_q6k_down_scaled_accum`/`cpu_q4k_down_scaled_accum` CPU references in
//! `shexp_fused_harness.rs` already model for the fused kernels.
//!
//! `shexp_fused_harness.rs`'s existing `correctness_shexp_q4_k_down[_m]`
//! tests already diff the fused kernel against a CPU reference
//! (`cpu_q4k_down_scaled_accum`) that reimplements the affine Q4_K dequant in
//! Rust. This harness instead diffs against the non-ESIMD scalar GPU kernel
//! `laiath_dequant_matvec_q4_k_soa_aosparity` (NOT the ESIMD variant
//! production actually dispatches -- that one is separately proven within
//! tolerance of this same scalar golden by
//! `gpu_q4k_shexp_esimd_vs_scalar_diff.rs`), composing its raw dot-product
//! output with the SAME host-side scaled_accum combination the scalar
//! fallback performs, so any divergence is attributable to the fused
//! kernel's dequant/accumulate logic vs an independent bit-exact reference
//! implementation -- not just a from-scratch CPU model. Transitively (fused
//! == this scalar golden, and ESIMD-production == this same scalar golden
//! per the harness above), the fused kernel is within tolerance of the
//! actual production code path.
//!
//! Golden reference sequence (verified from
//! `laiath/crates/laiath-engine-base/src/model/layers/moe_qwen.rs`'s
//! Q4_K-down-dtype branch, which pairs with `element_wise_int4.cpp`'s scalar
//! `else`):
//!   1. `laiath_dequant_matvec_q4_k_soa_aosparity(d, dmin, scales, qs,
//!      input_f32, out_f32, nrows, ncols)` -> raw f32 dot product per row
//!      (NO scaled_accum, plain projection output).
//!   2. Host-side scaled_accum-into-bf16 RMW: `prev = bf16(accum_in)`;
//!      `result = prev + scalar*dot`; RTE round to bf16 (same bit-trick as
//!      the fused kernel's own epilogue and `cpu_q6k_down_scaled_accum`
//!      already in-tree).
//!      This composed value is compared against the fused kernel's own actual
//!      accumulated output using `accuracy_check_bf16` (design doc §7 / the exact
//!      bound `correctness_shexp_q6_k_down` in `shexp_fused_harness.rs:960` uses):
//!      <=0.5% 1-ULP diffs, max_abs < 1e-2. NOT bit-exact (`simd<32>` single-reduce
//!      vs the scalar kernel's own reduction order).
//!
//! Shapes: the real pruned-v2 shexp down projection
//! (nrows=hidden_size=2048, ncols=shared_intermediate=512, per
//! `moe_qwen.rs:184-185,1423-1424`), plus tail shapes (nrows=6, nrows=2)
//! mirroring `shexp_fused_harness.rs`'s own tail-shape coverage idiom.
//!
//! Run:
//!   cargo test -p laiath-kernels --features sycl --release --offline \
//!     --test q4k_shexp_down_fused_vs_scalar_golden_diff -- --nocapture

#![cfg(feature = "sycl")]

use laiath_kernels::dequant;
use laiath_kernels::gpu::GpuDevice;

const QK_K: usize = 256;

/// Deterministic splitmix64 -> uniform f32 in [0,1). (Same idiom as
/// `gpu_q4k_gdn_decode_vs_golden_diff.rs`.)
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

fn f16_bits(x: f32) -> u16 {
    half::f16::from_f32(x).to_bits()
}
fn bf16_bits(x: f32) -> u16 {
    half::bf16::from_f32(x).to_bits()
}
fn bf16_to_f32(bits: u16) -> f32 {
    half::bf16::from_bits(bits).to_f32()
}

/// Build byte-identical Q4_K SOA planes (d/dmin fp16, scales/qs packed
/// bytes), same layout/RNG idiom as `gpu_q4k_gdn_decode_vs_golden_diff.rs`.
fn make_q4k_soa(nrows: usize, ncols: usize, seed: u64) -> (Vec<u16>, Vec<u16>, Vec<u8>, Vec<u8>) {
    assert_eq!(ncols % QK_K, 0, "ncols must be a multiple of QK_K=256");
    let bpr = ncols / QK_K;
    let plane = nrows * bpr;
    let mut rng = Rng::new(seed);
    let mut d = vec![0u16; plane];
    let mut dmin = vec![0u16; plane];
    for i in 0..plane {
        d[i] = f16_bits(0.003 + 0.012 * rng.unit());
        dmin[i] = f16_bits(0.001 + 0.006 * rng.unit());
    }
    let mut scales = vec![0u8; plane * 12];
    for b in &mut scales {
        *b = rng.byte();
    }
    let mut qs = vec![0u8; plane * 128];
    for b in &mut qs {
        *b = rng.byte();
    }
    (d, dmin, scales, qs)
}

/// Apply the scaled_accum-into-bf16 RMW combination that the scalar-fallback
/// path performs after getting the raw dot product from the aosparity
/// kernel, and that the fused kernel performs internally. Bit-identical
/// RTE-round formula to the fused kernel's own epilogue (and to
/// `cpu_q6k_down_scaled_accum` / `cpu_q4k_down_scaled_accum` in
/// `shexp_fused_harness.rs`).
fn scaled_accum_bf16(prev_bits: u16, scalar: f32, dot: f32) -> u16 {
    let prev = bf16_to_f32(prev_bits);
    let result = prev + scalar * dot;
    let rbits = result.to_bits();
    let rounding = ((rbits >> 16) & 1) + 0x7FFF;
    ((rbits + rounding) >> 16) as u16
}

/// Run the differential for one down-projection shape. Returns
/// (max_abs_bf16_delta, bit_diff_rate).
fn run_shape(gpu: &GpuDevice, name: &str, nrows: usize, ncols: usize) -> (f32, f64) {
    let mut rng = Rng::new(0xC0DE_0000 ^ (nrows as u64) ^ ((ncols as u64) << 20));
    let (d, dmin, scales, qs) = make_q4k_soa(nrows, ncols, 0xD00D_0000 ^ (nrows as u64));

    // Input activation (f32, matches both kernels' `input` dtype for the down
    // projection -- the SwiGLU output is f32 on this path).
    let mut input = vec![0f32; ncols];
    for v in &mut input {
        *v = 2.0 * rng.unit() - 1.0;
    }

    // Pre-existing accumulator state (bf16) + the shared-expert gate scalar,
    // same fixture values both kernels/host combination must agree on.
    let mut accum_in = vec![0u16; nrows];
    for v in &mut accum_in {
        *v = bf16_bits(2.0 * rng.unit() - 1.0);
    }
    let scalar: f32 = 0.37 + 0.1 * rng.unit();

    // --- Device buffers (byte-identical planes fed to BOTH kernels) ---
    let d_d = gpu.alloc::<u16>(d.len()).expect("alloc d");
    let d_dmin = gpu.alloc::<u16>(dmin.len()).expect("alloc dmin");
    let d_sc = gpu.alloc::<u8>(scales.len()).expect("alloc scales");
    let d_qs = gpu.alloc::<u8>(qs.len()).expect("alloc qs");
    d_d.copy_from_host(&d).expect("h2d d");
    d_dmin.copy_from_host(&dmin).expect("h2d dmin");
    d_sc.copy_from_host(&scales).expect("h2d scales");
    d_qs.copy_from_host(&qs).expect("h2d qs");

    let d_in = gpu.alloc::<f32>(ncols).expect("alloc input");
    d_in.copy_from_host(&input).expect("h2d input");

    // --- GOLDEN: production scalar-fallback kernel (raw dot product, no
    // scaled_accum -- the scalar `else` branch composes the RMW on the host
    // side after this call). ---
    let d_out_gold = gpu.alloc::<f32>(nrows).expect("alloc out_gold");
    d_out_gold
        .copy_from_host(&vec![0f32; nrows])
        .expect("zero gold");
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
    assert_eq!(rc_g, 0, "[{name}] golden aosparity kernel rc={rc_g}");

    // --- NEW: fused Q4_K down+scaled_accum kernel under test ---
    let d_accum = gpu.alloc::<u16>(nrows).expect("alloc accum");
    d_accum.copy_from_host(&accum_in).expect("h2d accum");
    let d_scalar = gpu.alloc::<f32>(1).expect("alloc scalar");
    d_scalar.copy_from_host(&[scalar]).expect("h2d scalar");
    let rc_f = unsafe {
        dequant::laiath_esimd_moe_shexp_down_scaled_accum_q4_k_soa_bf16(
            d_d.as_ptr() as *const u8,
            d_dmin.as_ptr() as *const u8,
            d_sc.as_ptr(),
            d_qs.as_ptr(),
            d_in.as_ptr(),
            d_accum.as_mut_ptr(),
            d_scalar.as_ptr(),
            nrows as i32,
            ncols as i32,
        )
    };
    assert_eq!(rc_f, 0, "[{name}] fused Q4_K down kernel rc={rc_f}");

    gpu.sync();

    let mut out_gold = vec![0f32; nrows];
    let mut out_fused = vec![0u16; nrows];
    d_out_gold.copy_to_host(&mut out_gold).expect("d2h gold");
    d_accum.copy_to_host(&mut out_fused).expect("d2h fused");

    // Compose the golden "expected accumulated" value from the raw scalar
    // dot product using the exact same scaled_accum RMW combination the
    // scalar-fallback path performs on the host side.
    let expected: Vec<u16> = (0..nrows)
        .map(|r| scaled_accum_bf16(accum_in[r], scalar, out_gold[r]))
        .collect();

    let mut diffs = 0usize;
    let mut max_abs = 0f32;
    let mut max_idx = 0usize;
    for r in 0..nrows {
        if out_fused[r] != expected[r] {
            diffs += 1;
            let abs = (bf16_to_f32(out_fused[r]) - bf16_to_f32(expected[r])).abs();
            if abs > max_abs {
                max_abs = abs;
                max_idx = r;
            }
        }
    }
    let rate = diffs as f64 / nrows as f64;
    println!(
        "[{name}] nrows={nrows} ncols={ncols}  bf16 bit-diffs={diffs}/{nrows} ({:.4}%)  \
         max_abs={max_abs:.4e}  idx={max_idx} fused=0x{:04x} expected=0x{:04x}",
        rate * 100.0,
        out_fused[max_idx],
        expected[max_idx]
    );
    (max_abs, rate)
}

#[test]
fn q4k_shexp_down_fused_vs_scalar_golden_diff() {
    let gpu = GpuDevice::init().expect("GPU init failed");
    println!("GPU: {}", gpu.device_name());

    // Same tolerance as `correctness_shexp_q6_k_down`
    // (`shexp_fused_harness.rs:960`) / design doc §7:
    // <=0.5% 1-ULP bf16 bit-diffs, max_abs < 1e-2. NOT bit-exact (simd<32>
    // single-reduce vs the scalar aosparity kernel's own reduction order).
    const MAX_ABS_TOL: f32 = 1e-2;
    const BIT_DIFF_RATE_TOL: f64 = 0.005;

    // Real production shape (hidden_size=2048, shared_intermediate=512,
    // per moe_qwen.rs:184-185/1423-1424) plus tail shapes mirroring
    // shexp_fused_harness.rs's own tail-shape coverage (nrows=6, nrows=2).
    let shapes: &[(&str, usize, usize)] = &[
        ("prod_shape_hidden2048_inter512", 2048, 512),
        ("tail_nrows6", 6, 256),
        ("tail_nrows2", 2, 512),
    ];

    let mut worst_abs = 0f32;
    let mut worst_rate = 0f64;
    for &(name, nrows, ncols) in shapes {
        let (abs, rate) = run_shape(&gpu, name, nrows, ncols);
        if abs > worst_abs {
            worst_abs = abs;
        }
        if rate > worst_rate {
            worst_rate = rate;
        }
    }
    println!(
        "=== worst max_abs={worst_abs:.4e} (tol {MAX_ABS_TOL:.1e}), worst bit-diff rate={:.4}% (tol {:.2}%) ===",
        worst_rate * 100.0,
        BIT_DIFF_RATE_TOL * 100.0
    );
    assert!(
        worst_rate < BIT_DIFF_RATE_TOL,
        "fused Q4_K shexp-down kernel DIVERGES from the production scalar-fallback \
         (aosparity + host scaled_accum) golden: bit-diff rate {:.4}% >= {:.2}%",
        worst_rate * 100.0,
        BIT_DIFF_RATE_TOL * 100.0
    );
    assert!(
        worst_abs < MAX_ABS_TOL,
        "fused Q4_K shexp-down kernel DIVERGES from golden: max_abs={worst_abs:.4e} >= {MAX_ABS_TOL:.1e}"
    );
    println!(
        "PASS: fused Q4_K shexp-down+scaled_accum kernel matches the bit-exact scalar \
         golden within bf16 tolerance (transitively within tolerance of the ESIMD \
         production path, per gpu_q4k_shexp_esimd_vs_scalar_diff.rs)."
    );
}

#[cfg(test)]
mod __laiath_dump {
    laiath_test_meta::dump_meta_test!();
}
