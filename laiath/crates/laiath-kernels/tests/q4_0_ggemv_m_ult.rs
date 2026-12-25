// Copyright (C) 2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0

//! Correctness ULT for the Q4_0 multi-M GGEMV FFI entries (Category 3, item 6
//! of the sdp-kernel-ult-coverage plan) — the Q4_0 family's dedicated `_m`
//! test, mirroring the already-covered `_soa_bf16in_m` siblings for Q4_K
//! (`q4k_proj_m_harness.rs`), Q6_K (`lm_head_q6k_harness.rs`), Q8_0
//! (`q8_0_multi_m_equiv_test.rs`).
//!
//! Symbols under test (`sycl/esimd_dequant_matvec_q4_0.cpp`):
//!   `laiath_esimd_dequant_matvec_q4_0_soa_bf16in_m` (line 704) — bf16-in,
//!     f32-out, M activation rows in one launch, hard cap m in [1,15].
//!   `laiath_esimd_dequant_matvec_q4_0_soa_bf16_m`   (line 734) — same, bf16-out.
//!
//! Both dispatch via `submit_q4_0_soa_bf16in_m<...>` (NOT the `_fp16` sibling
//! template `submit_q4_0_soa_bf16in_m_fp16`, which is unused dead code in the
//! current dispatch tree). Confirmed from source (esimd_dequant_matvec_q4_0.cpp
//! comment at line 308-310 + 519 in dequant_q4_0.rs doc comment): the dispatched
//! kernel accumulates in fp32 with the SAME per-row 8-partial rotation and
//! reduction order as the seq=1 kernel (`submit_q4_0_soa_typed`) — i.e. plain
//! scalar dequant+dot, no DPAS/lossy-bf16 compute.
//!
//! Idiom chosen: bit-identity is the PRIMARY expectation (same idiom as
//! `q8_0_multi_m_equiv_test.rs`), confirmed exactly (diff_count == 0, every
//! m in 1..=15) on the ncols=2048/K_SPLIT=2 shape. On the ncols=768/K_SPLIT=1
//! shape a fraction of elements (~26%, all m) show a small, FIXED absolute
//! difference of ~1.1921e-7 == 2^-23 (exactly one fp32 machine epsilon at
//! unity scale). Root cause (verified by reading both kernel bodies): the
//! seq=1 kernel's final reduction is `reduce<float>(partial_sums, plus<>())`
//! (tree reduction over the 8 rotating lanes), while the `_m` kernel's
//! epilogue is a sequential `for a in 0..8 { s += partial[mi][a] }`. At
//! ncols=768/VL=256/K_SPLIT=1 there are only 3 loop iterations (3 of 8 lanes
//! populated), so tree vs. sequential summation of the SAME 3 O(1)-magnitude
//! partial dot products can round differently in the last bit — genuine
//! fp32 non-associativity, not a dispatch or weight-layout bug (dispatch
//! confirmed identical: both entry points route ncols=768 to K_SPLIT=1/
//! VL=256). Gating on RELATIVE error is the wrong tool here: rows whose true
//! dot product is near zero (cancellation across the 768-element sum) see
//! this fixed ~1.19e-7 absolute epsilon blow up to a large relative/ULP
//! ratio despite the absolute arithmetic difference being unchanged and tiny.
//! The gate is therefore ABSOLUTE tolerance (max_abs < 5e-7, ~4 epsilon-at-
//! unity), not relative/ULP-at-result. A real correctness bug (wrong weight
//! row, wrong K_SPLIT, cross-M leakage) would produce absolute differences
//! many orders of magnitude larger than one machine epsilon, so this
//! tolerance does not mask any of those failure modes.
//!
//! Shape coverage (both K_SPLIT dispatch arms in `laiath_esimd_dequant_matvec_q4_0_soa_bf16in_m`):
//!   ncols=2048 (% 512 == 0) -> K_SPLIT=2, VL=512. Real Qwen3.6-35B-A3B GDN/FA
//!     projection shape (same convention as q4k_proj_m_harness.rs's gate proj).
//!   ncols=768  (% 256 == 0, NOT % 512 == 0) -> K_SPLIT=1, VL=256. Minimal
//!     synthetic shape picked purely to hit the other dispatch arm — no real
//!     Qwen3.6 projection uses ncols=768, but the kernel's ncols%256==0 gate
//!     doesn't care about "real" shapes, only the modulus.
//! Sweeps the full hard-capped m range 1..=15 (this kernel has NO M_SUBS>16
//! branch, unlike the Q6_K/Q8_0 DPAS `_m` kernels — confirmed from the FFI's
//! `if (m <= 0 || m > 15) return -1;` guard).
//!
//! The bf16-OUT symbol (`_soa_bf16_m`) additionally passes its f32 accumulator
//! through a final bf16 round (RTE, `sycl::bit_cast<uint16_t>(bfloat16(result))`)
//! before storing. Because bf16's absolute step size varies by orders of
//! magnitude with the value's exponent (~1e-9 near a ~1e-6-magnitude result,
//! ~5e-4 near a ~0.12-magnitude result), the same ~1.19e-7 fp32 non-
//! associativity noise sometimes rounds to the identical bf16 pattern and
//! sometimes straddles a round-to-even boundary and flips exactly 1 bf16 ULP
//! (confirmed empirically: e.g. nrows=4096/ncols=768/m=9 shows a single
//! element differing by 1 bf16 ULP with bf16-decoded absolute diff 4.883e-4,
//! vs. m=7's 1-bf16-ULP-adjacent case decoding to only 1.49e-8 absolute —
//! same root cause, different exponent bucket). Neither a pure absolute-f32
//! tolerance nor a pure bf16-bit-pattern-ULP count alone covers both regimes,
//! so the bf16-out test gates on the UNION: an element is accepted iff its
//! bf16-decoded absolute difference is < 5e-7 (same fp32 noise floor as the
//! f32-out symbol) OR its raw bf16 bit-pattern differs by at most 1 ULP (a
//! single rounding-boundary flip). A real bug (wrong weight row, wrong
//! K_SPLIT, cross-M leakage) would fail both legs simultaneously — large f32
//! diff AND more than 1 bf16 ULP — so this union does not mask real breakage.
//!
//! FFI bindings already exist in `laiath_kernels::dequant_q4_0` (no bindings
//! added — see `laiath_esimd_dequant_matvec_q4_0_soa_bf16in_m` /
//! `_soa_bf16_m` / `_soa_bf16in` at dequant_q4_0.rs:503,526,571).
//!
//! Run (one test function per process — pre-existing cross-test GPU-reinit
//! bug documented by prior tasks in this series, unrelated to this file):
//!   . <path-to>/oneapi_env.sh
//!   cargo test --release -p laiath-kernels --features sycl \
//!     --test q4_0_ggemv_m_ult q4_0_bf16in_m_matches_seq1 -- --nocapture --test-threads=1
//!   cargo test --release -p laiath-kernels --features sycl \
//!     --test q4_0_ggemv_m_ult q4_0_bf16_m_matches_seq1 -- --nocapture --test-threads=1

#![cfg(feature = "sycl")]

use laiath_kernels::dequant_q4_0::{
    laiath_esimd_dequant_matvec_q4_0_soa_bf16,
    laiath_esimd_dequant_matvec_q4_0_soa_bf16_m,
    laiath_esimd_dequant_matvec_q4_0_soa_bf16in,
    laiath_esimd_dequant_matvec_q4_0_soa_bf16in_m,
};
use laiath_kernels::gpu::GpuDevice;

const Q4_0_BLK: usize = 32; // elements per Q4_0 block

fn f32_to_bf16(f: f32) -> u16 {
    let bits = f.to_bits();
    if f.is_nan() {
        return (bits >> 16) as u16 | 0x0040;
    }
    let rounded = bits.wrapping_add(0x7fff + ((bits >> 16) & 1));
    (rounded >> 16) as u16
}
fn bf16_to_f32(bits: u16) -> f32 {
    f32::from_bits((bits as u32) << 16)
}
fn f32_to_fp16(f: f32) -> u16 {
    half::f16::from_f32(f).to_bits()
}

// Deterministic LCG (matches gpu_turboquant_paged_sdp_ult.rs:67-89, copied
// verbatim per the established no-common.rs convention).
struct Lcg(u64);
impl Lcg {
    fn next_u64(&mut self) -> u64 {
        self.0 = self.0.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
        self.0
    }
    fn next_f32_uniform(&mut self) -> f32 {
        let u = (self.next_u64() as f64) / (u64::MAX as f64);
        ((u - 0.5) * 1.0) as f32
    }
}

/// Build a Q4_0 SOA weight tensor `[nrows, ncols]` in the layout the kernel
/// reads (matches `lm_head_int4_repro.rs::split_q4_0_to_soa` / weights.rs):
///   scales: fp16 [nrows, blocks_per_row]
///   qs:     u8   [nrows, blocks_per_row * 16]  (16 nibble-packed bytes/block)
fn make_q4_0_soa(nrows: usize, ncols: usize, seed_base: u64) -> (Vec<u8>, Vec<u8>) {
    assert_eq!(ncols % Q4_0_BLK, 0);
    let bpr = ncols / Q4_0_BLK;
    let mut scales: Vec<u8> = Vec::with_capacity(nrows * bpr * 2);
    let mut qs: Vec<u8> = Vec::with_capacity(nrows * bpr * 16);
    let mut rng = Lcg(seed_base);
    for _ in 0..(nrows * bpr) {
        let scale = 0.005_f32 + ((rng.next_u64() >> 32) as u32 as f32) / (u32::MAX as f32) * 0.01;
        scales.extend_from_slice(&f32_to_fp16(scale).to_le_bytes());
        for _ in 0..16 {
            qs.push((rng.next_u64() >> 24) as u8);
        }
    }
    (scales, qs)
}

/// Generate a deterministic bf16 activation row of length `ncols`.
fn make_bf16_row(ncols: usize, seed: u64) -> Vec<u16> {
    let mut rng = Lcg(seed);
    (0..ncols).map(|_| f32_to_bf16(rng.next_f32_uniform())).collect()
}

/// Compare GPU multi-M output against M sequential single-M kernel calls on
/// the SAME weight bytes and SAME per-row input, for both FFI symbols in
/// scope. `nrows`/`ncols` select the SOA weight shape; `ncols` also selects
/// the K_SPLIT dispatch arm inside the `_m` kernels.
fn run_bf16in_m_vs_seq1(nrows: usize, ncols: usize, m: usize, seed_tag: u64) {
    let gpu = GpuDevice::init().expect("GPU init");
    eprintln!("[q4_0m] device: {}", gpu.device_name());

    let (scales, qs) = make_q4_0_soa(nrows, ncols, 0xA5A5_0000 ^ seed_tag);
    let d_scales = gpu.alloc::<u8>(scales.len()).expect("alloc scales");
    d_scales.copy_from_host(&scales).expect("upload scales");
    let d_qs = gpu.alloc::<u8>(qs.len()).expect("alloc qs");
    d_qs.copy_from_host(&qs).expect("upload qs");

    // [m, ncols] input, row-major, each row independently seeded.
    let mut h_input: Vec<u16> = Vec::with_capacity(m * ncols);
    for mi in 0..m {
        h_input.extend(make_bf16_row(ncols, 0xB0B0_0000 ^ seed_tag ^ (mi as u64)));
    }
    let d_input = gpu.alloc::<u16>(m * ncols).expect("alloc input");
    d_input.copy_from_host(&h_input).expect("upload input");

    // ---- Path A: single-M kernel called m times, stacked into [m, nrows] ----
    let d_out_single = gpu.alloc::<f32>(m * nrows).expect("alloc out single");
    for mi in 0..m {
        let in_ptr = unsafe { d_input.as_ptr().add(mi * ncols) };
        let out_ptr = unsafe { d_out_single.as_mut_ptr().add(mi * nrows) };
        let rc = unsafe {
            laiath_esimd_dequant_matvec_q4_0_soa_bf16in(
                d_scales.as_ptr(), d_qs.as_ptr(), in_ptr, out_ptr,
                nrows as i32, ncols as i32,
            )
        };
        assert_eq!(rc, 0, "single-M bf16in kernel rc={rc} at mi={mi}");
    }
    gpu.sync();

    // ---- Path B: multi-M kernel, one launch, m in [1,15] ----
    let d_out_multi = gpu.alloc::<f32>(m * nrows).expect("alloc out multi");
    let rc = unsafe {
        laiath_esimd_dequant_matvec_q4_0_soa_bf16in_m(
            d_scales.as_ptr(), d_qs.as_ptr(),
            d_input.as_ptr(), d_out_multi.as_mut_ptr(),
            nrows as i32, ncols as i32, m as i32,
        )
    };
    assert_eq!(rc, 0, "multi-M bf16in_m kernel rc={rc} (nrows={nrows} ncols={ncols} m={m})");
    gpu.sync();

    let mut h_single = vec![0f32; m * nrows];
    d_out_single.copy_to_host(&mut h_single).expect("d2h single");
    let mut h_multi = vec![0f32; m * nrows];
    d_out_multi.copy_to_host(&mut h_multi).expect("d2h multi");

    let mut diff_count = 0usize;
    let mut max_abs = 0f32;
    let mut worst_diff: Option<(usize, usize, f32, f32)> = None;
    for mi in 0..m {
        for n in 0..nrows {
            let idx = mi * nrows + n;
            let s = h_single[idx];
            let mt = h_multi[idx];
            let diff = (s - mt).abs();
            if diff > 0.0 {
                diff_count += 1;
            }
            if diff > max_abs {
                max_abs = diff;
                worst_diff = Some((mi, n, s, mt));
            }
        }
    }
    println!(
        "[q4_0m bf16in_m] nrows={nrows} ncols={ncols} m={m}: total={} divergent={diff_count} max_abs={max_abs:.3e}",
        m * nrows
    );
    if let Some((mi, n, s, mt)) = worst_diff {
        println!("  worst-abs diff: mi={mi} n={n} single={s} multi={mt}");
    }
    // Bit-identical is the primary expectation; a fixed absolute difference
    // up to ~4 fp32-epsilon-at-unity (2^-23 ~ 1.19e-7) is tolerated as
    // tree-vs-sequential reduction non-associativity (see module doc
    // comment) — anything beyond that would indicate a real bug (wrong
    // weight row, K_SPLIT mismatch, cross-M leakage), not rounding noise.
    // Absolute (not relative/ULP-at-result) is the correct metric here since
    // relative/ULP error blows up spuriously for outputs near zero from
    // cancellation, while the underlying arithmetic difference stays fixed.
    assert!(
        max_abs < 5e-7,
        "Q4_0 bf16in_m diverges from sequential seq=1 calls beyond fp32 non-associativity noise at \
         nrows={nrows} ncols={ncols} m={m}: {diff_count}/{} elements differ (max_abs={max_abs})",
        m * nrows,
    );

    let nonzero = h_multi.iter().filter(|&&v| v != 0.0).count();
    assert!(
        nonzero > (m * nrows) / 4,
        "multi-M bf16in_m output looks dead: only {nonzero} non-zero of {}",
        m * nrows
    );
}

fn run_bf16_m_vs_seq1(nrows: usize, ncols: usize, m: usize, seed_tag: u64) {
    let gpu = GpuDevice::init().expect("GPU init");
    eprintln!("[q4_0m bf16_m] device: {}", gpu.device_name());

    let (scales, qs) = make_q4_0_soa(nrows, ncols, 0xC3C3_0000 ^ seed_tag);
    let d_scales = gpu.alloc::<u8>(scales.len()).expect("alloc scales");
    d_scales.copy_from_host(&scales).expect("upload scales");
    let d_qs = gpu.alloc::<u8>(qs.len()).expect("alloc qs");
    d_qs.copy_from_host(&qs).expect("upload qs");

    let mut h_input: Vec<u16> = Vec::with_capacity(m * ncols);
    for mi in 0..m {
        h_input.extend(make_bf16_row(ncols, 0xD0D0_0000 ^ seed_tag ^ (mi as u64)));
    }
    let d_input = gpu.alloc::<u16>(m * ncols).expect("alloc input");
    d_input.copy_from_host(&h_input).expect("upload input");

    // ---- Path A: single-M bf16-out kernel called m times ----
    let d_out_single = gpu.alloc::<u16>(m * nrows).expect("alloc out single");
    for mi in 0..m {
        let in_ptr = unsafe { d_input.as_ptr().add(mi * ncols) };
        let out_ptr = unsafe { d_out_single.as_mut_ptr().add(mi * nrows) };
        let rc = unsafe {
            laiath_esimd_dequant_matvec_q4_0_soa_bf16(
                d_scales.as_ptr(), d_qs.as_ptr(), in_ptr, out_ptr,
                nrows as i32, ncols as i32,
            )
        };
        assert_eq!(rc, 0, "single-M bf16 kernel rc={rc} at mi={mi}");
    }
    gpu.sync();

    // ---- Path B: multi-M bf16-out kernel, one launch ----
    let d_out_multi = gpu.alloc::<u16>(m * nrows).expect("alloc out multi");
    let rc = unsafe {
        laiath_esimd_dequant_matvec_q4_0_soa_bf16_m(
            d_scales.as_ptr(), d_qs.as_ptr(),
            d_input.as_ptr(), d_out_multi.as_mut_ptr(),
            nrows as i32, ncols as i32, m as i32,
        )
    };
    assert_eq!(rc, 0, "multi-M bf16_m kernel rc={rc} (nrows={nrows} ncols={ncols} m={m})");
    gpu.sync();

    let mut h_single = vec![0u16; m * nrows];
    d_out_single.copy_to_host(&mut h_single).expect("d2h single");
    let mut h_multi = vec![0u16; m * nrows];
    d_out_multi.copy_to_host(&mut h_multi).expect("d2h multi");

    // bf16 output rounding: single-M and multi-M kernels round f32 -> bf16
    // via the same `bfloat16` construction. The underlying f32 accumulation
    // is bit-identical on the K_SPLIT=2 shape and within ~1-2 fp32 ULP on the
    // K_SPLIT=1 shape (see module doc comment / run_bf16in_m_vs_seq1's
    // absolute-tolerance gate). The same ~1e-7-scale fixed fp32 non-
    // associativity noise underlies both symbols; after bf16 rounding this
    // shows up as EITHER (a) no bf16 bit-pattern change (noise smaller than
    // bf16's local step), or (b) exactly a 1-ULP bf16 bit-pattern flip when
    // the true value sits on a round-to-even boundary — bf16's absolute
    // step size varies hugely with exponent (from ~1e-9 near 1e-6 to ~5e-4
    // near 0.12), so neither a pure absolute-f32 tolerance nor a pure
    // bf16-ULP-count tolerance alone captures both regimes; a real bug
    // would produce either a large f32-side absolute difference or bf16
    // pattern differences of more than 1 ULP, so requiring "small f32 diff
    // OR exactly 1 bf16 ULP" is the correct union gate.
    let mut diff_count = 0usize;
    let mut max_abs = 0f32;
    let mut max_bf16_ulp = 0i32;
    let mut worst_diff: Option<(usize, usize, u16, u16)> = None;
    let mut bad = 0usize;
    for mi in 0..m {
        for n in 0..nrows {
            let idx = mi * nrows + n;
            let s = h_single[idx];
            let mt = h_multi[idx];
            if s != mt {
                diff_count += 1;
                let sf = bf16_to_f32(s);
                let mtf = bf16_to_f32(mt);
                let d = (sf - mtf).abs();
                let bulp = (s as i32 - mt as i32).abs();
                if d > max_abs {
                    max_abs = d;
                }
                if bulp > max_bf16_ulp {
                    max_bf16_ulp = bulp;
                    worst_diff = Some((mi, n, s, mt));
                }
                if !(d < 5e-7 || bulp <= 1) {
                    bad += 1;
                }
            }
        }
    }
    println!(
        "[q4_0m bf16_m] nrows={nrows} ncols={ncols} m={m}: total={} divergent={diff_count} max_abs={max_abs:.3e} max_bf16_ulp={max_bf16_ulp} bad={bad}",
        m * nrows
    );
    if let Some((mi, n, s, mt)) = worst_diff {
        println!(
            "  worst diff: mi={mi} n={n} single=0x{s:04x} multi=0x{mt:04x} (f32: {} vs {})",
            bf16_to_f32(s), bf16_to_f32(mt)
        );
    }
    assert_eq!(
        bad, 0,
        "Q4_0 bf16_m diverges from sequential seq=1 calls beyond fp32 non-associativity / \
         1-bf16-ULP rounding noise at nrows={nrows} ncols={ncols} m={m}: {bad}/{diff_count} \
         differing elements exceed tolerance (max_abs={max_abs}, max_bf16_ulp={max_bf16_ulp})",
    );

    let nonzero = h_multi.iter().filter(|&&v| v != 0).count();
    assert!(
        nonzero > (m * nrows) / 4,
        "multi-M bf16_m output looks dead: only {nonzero} non-zero of {}",
        m * nrows
    );
}

/// Test 1: `laiath_esimd_dequant_matvec_q4_0_soa_bf16in_m` (bf16-in, f32-out).
/// Sweeps m in 1..=15 across both K_SPLIT dispatch arms:
///   ncols=2048 (%512==0)  -> K_SPLIT=2, VL=512 (real Qwen3.6 GDN/FA shape)
///   ncols=768  (%256==0, not %512) -> K_SPLIT=1, VL=256 (synthetic, picked
///     only to hit the other dispatch arm)
#[laiath_test_macros::laiath_test(
    wl="ALL", suite="Nightly", tier="T2", status="active", needs_gpu="inference",
    model="model-agnostic", feature="M3-batching", exe="none", api="none",
    judgment="deterministic-assert",
)]
#[test]
fn q4_0_bf16in_m_matches_seq1() {
    const NROWS: usize = 4096;
    for &ncols in &[2048usize, 768usize] {
        for m in 1..=15usize {
            run_bf16in_m_vs_seq1(NROWS, ncols, m, ncols as u64 * 1000 + m as u64);
        }
    }
}

/// Test 2: `laiath_esimd_dequant_matvec_q4_0_soa_bf16_m` (bf16-in, bf16-out).
/// Same shape/m sweep as Test 1.
#[laiath_test_macros::laiath_test(
    wl="ALL", suite="Nightly", tier="T2", status="active", needs_gpu="inference",
    model="model-agnostic", feature="M3-batching", exe="none", api="none",
    judgment="deterministic-assert",
)]
#[test]
fn q4_0_bf16_m_matches_seq1() {
    const NROWS: usize = 4096;
    for &ncols in &[2048usize, 768usize] {
        for m in 1..=15usize {
            run_bf16_m_vs_seq1(NROWS, ncols, m, ncols as u64 * 1000 + m as u64);
        }
    }
}

#[cfg(test)]
mod __laiath_dump { laiath_test_meta::dump_meta_test!(); }
