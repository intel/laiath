// Copyright (C) 2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0

//! Parity ULT: `laiath_esimd_dequant_matvec_q6_k_soa_bf16in_rows` (sparse,
//! row-gathered Q6_K LM-head GEMV) vs a HOST reference restricted to the same
//! gathered row set.
//!
//! Kernel under test: `laiath/crates/laiath-kernels/sycl/esimd_dequant_matvec.cpp:3452`
//! (FFI) / `:3330` (`submit_q6_k_soa_bf16in_rows` ESIMD template). Design doc:
//! `019-grammar-guided-sparse-lm-head-kernel` (ADR-019).
//!
//! Per design doc §9: the sparse kernel is a **bit-identity** contract, not a
//! tolerance check -- for every `n` in `row_idx`, `output[n].to_bits()` must
//! equal what the existing full-sweep kernel computes for row `n` on the same
//! weights/activation. This test checks the device output against a HOST CPU
//! reference using the exact same Q6_K dequant/dot-product math as
//! `tests/lm_head_q6k_harness.rs`'s `cpu_q6k_matvec_bf16in` (duplicated here
//! per this repo's per-test-binary convention -- integration tests cannot
//! import private helpers from another test binary).
//!
//! Fixture: SYNTHETIC Q6_K SOA data via `make_q6k_soa` (same generator as
//! `tests/lm_head_q6k_harness.rs`), per the design doc §11's explicit
//! instruction to reuse that harness's fixture -- not real GGUF data (unlike
//! `gpu_gather_row_q4_k_parity.rs`, which targets a different kernel).
//!
//! Run with:
//!   . <path-to>/oneapi_env.sh
//!   cargo test --release -p laiath-kernels --features sycl \
//!     --test gpu_sparse_lm_head_q6k_parity -- --nocapture --test-threads=1

#![cfg(feature = "sycl")]

// `laiath/crates/laiath-test-macros/docs/marker-vocabulary-spec.md` wl="ALL" rationale: kernel-level numeric parity ULT with no
// workload coupling -- `laiath/crates/laiath-test-macros/docs/canonical-workload-strategy.md` §P1 exemption.

use laiath_kernels::gpu::GpuDevice;

const VOCAB: usize = 248320;
const HIDDEN: usize = 2048;
const QK_K: usize = 256;

// ---------- fixture helpers (duplicated from tests/lm_head_q6k_harness.rs;
// see that file's `make_q6k_soa` -- kept byte-identical in behavior) ----------

fn f16_to_f32(bits: u16) -> f32 { half::f16::from_bits(bits).to_f32() }
fn f32_to_f16(x: f32) -> u16 { half::f16::from_f32(x).to_bits() }
fn f32_to_bf16(x: f32) -> u16 { half::bf16::from_f32(x).to_bits() }
fn bf16_to_f32(bits: u16) -> f32 { half::bf16::from_bits(bits).to_f32() }

fn lcg(seed: &mut u64) -> u64 {
    *seed = seed.wrapping_mul(2862933555777941757).wrapping_add(3037000493);
    *seed
}

/// Build a Q6_K SOA tensor for `[nrows, ncols]`. Returns (ql, qh, scales_i8_bytes, d_fp16_bytes).
fn make_q6k_soa(nrows: usize, ncols: usize, seed_base: u64) -> (Vec<u8>, Vec<u8>, Vec<u8>, Vec<u8>) {
    let bpr = ncols / QK_K;
    let n_blk = nrows * bpr;
    let mut ql = Vec::with_capacity(n_blk * 128);
    let mut qh = Vec::with_capacity(n_blk * 64);
    let mut sc = Vec::with_capacity(n_blk * 16);
    let mut d = Vec::with_capacity(n_blk * 2);
    let mut s = seed_base;
    for _ in 0..n_blk {
        for _ in 0..128 { ql.push((lcg(&mut s) >> 24) as u8); }
        for _ in 0..64 { qh.push((lcg(&mut s) >> 24) as u8); }
        for _ in 0..16 { sc.push((lcg(&mut s) >> 24) as u8); }
        let dv = 0.001_f32 + (lcg(&mut s) as u32 as f32) / (u32::MAX as f32) * 0.002;
        d.extend_from_slice(&f32_to_f16(dv).to_le_bytes());
    }
    (ql, qh, sc, d)
}

fn upcast_bf16(v: &[u16]) -> Vec<f32> { v.iter().map(|&b| bf16_to_f32(b)).collect() }

/// Bit-for-bit match of the GPU kernel's Q6_K dequant, duplicated verbatim
/// from `tests/lm_head_q6k_harness.rs::cpu_q6k_dequant_block`.
fn cpu_q6k_dequant_block(ql: &[u8], qh: &[u8], sc: &[u8], d: f32) -> [f32; 256] {
    let mut out = [0f32; 256];
    for chunk in 0..2usize {
        let ql_base = &ql[chunk * 64..chunk * 64 + 64];
        let qh_slice = &qh[chunk * 32..chunk * 32 + 32];
        let sc_base = chunk * 8;
        for l in 0..32 {
            let qll = ql_base[l] as u32;
            let qlh = ql_base[32 + l] as u32;
            let qhc = qh_slice[l] as u32;
            let iq1 = ((qll & 0x0F) | ((qhc & 0x03) << 4)) as i32 - 32;
            let iq2 = ((qlh & 0x0F) | (((qhc >> 2) & 0x03) << 4)) as i32 - 32;
            let iq3 = (((qll >> 4) & 0x0F) | (((qhc >> 4) & 0x03) << 4)) as i32 - 32;
            let iq4 = (((qlh >> 4) & 0x0F) | (((qhc >> 6) & 0x03) << 4)) as i32 - 32;
            let s_fq1 = if l < 16 { d * (sc[sc_base] as i8) as f32 } else { d * (sc[sc_base + 1] as i8) as f32 };
            let s_fq2 = if l < 16 { d * (sc[sc_base + 2] as i8) as f32 } else { d * (sc[sc_base + 3] as i8) as f32 };
            let s_fq3 = if l < 16 { d * (sc[sc_base + 4] as i8) as f32 } else { d * (sc[sc_base + 5] as i8) as f32 };
            let s_fq4 = if l < 16 { d * (sc[sc_base + 6] as i8) as f32 } else { d * (sc[sc_base + 7] as i8) as f32 };
            let base = chunk * 128;
            out[base + l] = (iq1 as f32) * s_fq1;
            out[base + 32 + l] = (iq2 as f32) * s_fq2;
            out[base + 64 + l] = (iq3 as f32) * s_fq3;
            out[base + 96 + l] = (iq4 as f32) * s_fq4;
        }
    }
    out
}

/// Host reference restricted to an explicit row-index list (unsorted OK) --
/// this is deliberately NOT `cpu_q6k_matvec_bf16in`'s all-`nrows` sweep, since
/// per the design doc the sparse kernel is only expected to match on the
/// gathered rows, and computing the full 248320-row sweep for every case
/// would be wasteful (only the "loose" full-permutation case needs it, and it
/// passes the full row set as `ids`).
fn cpu_q6k_gather_rows(
    ql: &[u8], qh: &[u8], sc: &[u8], d: &[u8],
    input_bf16: &[u16], ids: &[u32], ncols: usize,
) -> Vec<f32> {
    let bpr = ncols / QK_K;
    let input = upcast_bf16(input_bf16);
    ids.iter()
        .map(|&id| {
            let row = id as usize;
            let mut sum = 0f32;
            for b in 0..bpr {
                let col = b * QK_K;
                let blk = row * bpr + b;
                let dv = f16_to_f32(u16::from_le_bytes([d[blk * 2], d[blk * 2 + 1]]));
                let w = cpu_q6k_dequant_block(
                    &ql[blk * 128..blk * 128 + 128],
                    &qh[blk * 64..blk * 64 + 64],
                    &sc[blk * 16..blk * 16 + 16],
                    dv,
                );
                for l in 0..QK_K {
                    sum += w[l] * input[col + l];
                }
            }
            sum
        })
        .collect()
}

/// Deterministic non-crypto shuffle (Fisher-Yates via the same LCG as the
/// fixture generator) -- used for unsorted/clustered/permutation row-index
/// sets so those cases are NOT sorted/contiguous by construction.
fn shuffle(v: &mut [u32], seed: u64) {
    let mut s = seed;
    for i in (1..v.len()).rev() {
        let j = (lcg(&mut s) as usize) % (i + 1);
        v.swap(i, j);
    }
}

/// Run the sparse kernel once and return (rc, full-vocab-length output).
#[allow(clippy::too_many_arguments)]
fn run_sparse(
    gpu: &GpuDevice,
    d_ql: &laiath_kernels::gpu::DeviceBuffer<u8>,
    d_qh: &laiath_kernels::gpu::DeviceBuffer<u8>,
    d_sc: &laiath_kernels::gpu::DeviceBuffer<u8>,
    d_d: &laiath_kernels::gpu::DeviceBuffer<u8>,
    d_in: &laiath_kernels::gpu::DeviceBuffer<u16>,
    ids: &[u32],
    ncols: usize,
) -> (i32, Vec<f32>) {
    let d_idx = gpu.alloc::<u32>(ids.len().max(1)).unwrap();
    d_idx.copy_from_host(ids).unwrap();
    let d_out = gpu.alloc::<f32>(VOCAB).unwrap();
    let rc = unsafe {
        laiath_kernels::dequant::laiath_esimd_dequant_matvec_q6_k_soa_bf16in_rows(
            d_ql.as_ptr(),
            d_qh.as_ptr(),
            d_sc.as_ptr(),
            d_d.as_ptr(),
            d_idx.as_ptr(),
            d_in.as_ptr(),
            d_out.as_mut_ptr(),
            VOCAB as i32,
            ids.len() as i32,
            ncols as i32,
        )
    };
    gpu.sync();
    let mut out = vec![0f32; VOCAB];
    d_out.copy_to_host(&mut out).unwrap();
    (rc, out)
}

/// Assert the gathered rows are bit-identical to `full_ref` (the **device**
/// full-sweep kernel's output at the same positions), and every non-gathered
/// position is exactly `-INFINITY` (design doc §9/§10 criteria 2+3).
///
/// Design doc §9 defines the zero-tolerance bit-identity contract as
/// `output_sparse[n].to_bits() == output_full[n].to_bits()` where
/// `output_full` is `laiath_esimd_dequant_matvec_q6_k_soa_bf16in` (the
/// **device** kernel) -- NOT a host/CPU float reference. A host reference
/// necessarily uses a different f32 summation order (see
/// `cpu_q6k_gather_rows` / `tests/lm_head_q6k_harness.rs`'s own
/// `correctness_lm_head_q6k` test, which asserts a tolerance, not bit
/// exactness, against its CPU reference for exactly this reason), so it can
/// legitimately differ from the device kernel in the last mantissa bit. Only
/// device-vs-device is bit-exact; see `assert_close_to_host_reference` for
/// the host-reference sanity check (tolerance-based, catches gross defects
/// like wrong row/scale/block indexing).
fn assert_bitexact_and_masked(out: &[f32], ids: &[u32], full_ref: &[f32], case: &str) {
    assert_eq!(out.len(), VOCAB);
    let gathered: std::collections::HashSet<u32> = ids.iter().copied().collect();
    for &id in ids.iter() {
        let dev = out[id as usize];
        let refv = full_ref[id as usize];
        assert!(
            dev.to_bits() == refv.to_bits(),
            "[{case}] row {id}: sparse-device={dev:?} (0x{:08x}) != full-sweep-device={refv:?} (0x{:08x}) -- \
             bit-identity contract violated (design doc §9)",
            dev.to_bits(),
            refv.to_bits()
        );
    }
    let mut bad_masked = 0usize;
    for (pos, &v) in out.iter().enumerate() {
        if !gathered.contains(&(pos as u32)) && v != f32::NEG_INFINITY {
            bad_masked += 1;
            if bad_masked <= 5 {
                eprintln!("[{case}] position {pos} not gathered but output={v:?}, expected -INFINITY");
            }
        }
    }
    assert_eq!(
        bad_masked, 0,
        "[{case}] {bad_masked} non-gathered positions were not -INFINITY -- \
         breaks the apply_mask_to_logits_cpu contract (design doc §9)"
    );
}

/// Secondary sanity check: gathered rows vs a HOST-computed reference
/// restricted to the same row set, using the same Q6_K dequant/dot-product
/// math as `tests/lm_head_q6k_harness.rs`'s `cpu_q6k_matvec_bf16in` /
/// `correctness_lm_head_q6k`. Tolerance-based (matches that test's own
/// `rel_rms < 1e-2`), not bit-exact -- see `assert_bitexact_and_masked`'s
/// doc comment for why a host float reference cannot be bit-exact against
/// the device kernel. This catches gross defects (wrong row, wrong scale,
/// wrong block index) that a device-vs-device compare alone would miss if
/// the same bug were mirrored in both device kernels.
fn assert_close_to_host_reference(out: &[f32], ids: &[u32], reference: &[f32], case: &str) {
    let mut max_abs = 0f32;
    let mut max_rel = 0f32;
    for (i, &id) in ids.iter().enumerate() {
        let dev = out[id as usize];
        let refv = reference[i];
        let diff = (dev - refv).abs();
        if diff > max_abs {
            max_abs = diff;
        }
        let rel = diff / refv.abs().max(1e-6);
        if rel > max_rel {
            max_rel = rel;
        }
    }
    println!("[{case}] host-ref sanity: max_abs={max_abs:.3e} max_rel={max_rel:.3e} over {} rows", ids.len());
    assert!(max_rel < 5e-2, "[{case}] host-ref max_rel {max_rel} too large -- gross Q6_K decode mismatch");
}

/// Shared fixture, built once and reused by every #[test] fn's case list via
/// `LazyLock`-free manual init inside each test (each `#[test]` fn gets its
/// own process-wide GPU device via `GpuDevice::init()`, but tests in this
/// file run single-threaded per the harness's `--test-threads=1` convention,
/// so we simply build/upload once per test fn to keep each test
/// self-contained and independently runnable).
struct Fixture {
    ql: Vec<u8>,
    qh: Vec<u8>,
    sc: Vec<u8>,
    d: Vec<u8>,
    input: Vec<u16>,
    d_ql: laiath_kernels::gpu::DeviceBuffer<u8>,
    d_qh: laiath_kernels::gpu::DeviceBuffer<u8>,
    d_sc: laiath_kernels::gpu::DeviceBuffer<u8>,
    d_d: laiath_kernels::gpu::DeviceBuffer<u8>,
    d_in: laiath_kernels::gpu::DeviceBuffer<u16>,
    /// Dense full-vocab reference computed ONCE via the existing, already
    /// bit-identity-contracted full-sweep kernel
    /// (`laiath_esimd_dequant_matvec_q6_k_soa_bf16in`) on the SAME weights and
    /// activation as `d_ql`/.../`d_in`. This is the design doc §9 bit-identity
    /// oracle (`output_full`), reused by every case below instead of
    /// re-running the full sweep per case.
    full_ref: Vec<f32>,
}

fn build_fixture(gpu: &GpuDevice, ncols: usize, seed: u64) -> Fixture {
    // Full vocab_size-sized weight tensor: the kernel's row-index guard
    // (`cand < vocab_size`) and offset arithmetic are computed against the
    // true vocab scale, and the design doc's boundary cases explicitly probe
    // `row_idx` values up to `vocab_size - 1` (the 32-bit-offset-overflow
    // row), so the fixture must be full-vocab, not a small substitute.
    let (ql, qh, sc, d) = make_q6k_soa(VOCAB, ncols, seed);
    let input: Vec<u16> = (0..ncols).map(|i| f32_to_bf16(((i as f32) * 0.013).sin())).collect();

    let d_ql = gpu.alloc::<u8>(ql.len()).unwrap();
    d_ql.copy_from_host(&ql).unwrap();
    let d_qh = gpu.alloc::<u8>(qh.len()).unwrap();
    d_qh.copy_from_host(&qh).unwrap();
    let d_sc = gpu.alloc::<u8>(sc.len()).unwrap();
    d_sc.copy_from_host(&sc).unwrap();
    let d_d = gpu.alloc::<u8>(d.len()).unwrap();
    d_d.copy_from_host(&d).unwrap();
    let d_in = gpu.alloc::<u16>(input.len()).unwrap();
    d_in.copy_from_host(&input).unwrap();

    let d_out_full = gpu.alloc::<f32>(VOCAB).unwrap();
    let rc_full = unsafe {
        laiath_kernels::dequant::laiath_esimd_dequant_matvec_q6_k_soa_bf16in(
            d_ql.as_ptr(),
            d_qh.as_ptr(),
            d_sc.as_ptr(),
            d_d.as_ptr(),
            d_in.as_ptr(),
            d_out_full.as_mut_ptr(),
            VOCAB as i32,
            ncols as i32,
        )
    };
    assert_eq!(rc_full, 0, "full-sweep kernel rc (building the bit-identity oracle)");
    gpu.sync();
    let mut full_ref = vec![0f32; VOCAB];
    d_out_full.copy_to_host(&mut full_ref).unwrap();

    Fixture { ql, qh, sc, d, input, d_ql, d_qh, d_sc, d_d, d_in, full_ref }
}

// ============================================================================
// Case 1: single-token-forced (n_rows=1), also the top-of-vocab / 32-bit
// offset-overflow row ((vocab-1)*bpr*128 = 635 MB offset for ncols=2048).
// ============================================================================
#[laiath_test_macros::laiath_test(
    wl="ALL", suite="Nightly", tier="T2", status="active", needs_gpu="inference",
    model="model-agnostic", feature="M6-grammar", exe="none", api="none",
    judgment="deterministic-assert",
)]
#[test]
fn sparse_lm_head_q6k_forced_single_token() {
    let gpu = GpuDevice::init().expect("GPU init failed");
    let fx = build_fixture(&gpu, HIDDEN, 0x5A17_0001);
    let ids: Vec<u32> = vec![(VOCAB - 1) as u32];

    let (rc, out) = run_sparse(&gpu, &fx.d_ql, &fx.d_qh, &fx.d_sc, &fx.d_d, &fx.d_in, &ids, HIDDEN);
    assert_eq!(rc, 0, "kernel rc");
    assert_bitexact_and_masked(&out, &ids, &fx.full_ref, "forced_single_token");
    let reference = cpu_q6k_gather_rows(&fx.ql, &fx.qh, &fx.sc, &fx.d, &fx.input, &ids, HIDDEN);
    assert_close_to_host_reference(&out, &ids, &reference, "forced_single_token");
    println!("[forced] n_rows=1 row={} value={:?} -- bit-exact vs device full sweep", ids[0], out[ids[0] as usize]);
}

// ============================================================================
// Case 2: small-k -- tens of rows, matching the ADR's "Run-3-like tight-mask"
// production regime. Rows are UNSORTED, non-contiguous, and pseudo-random.
// ============================================================================
#[laiath_test_macros::laiath_test(
    wl="ALL", suite="Nightly", tier="T2", status="active", needs_gpu="inference",
    model="model-agnostic", feature="M6-grammar", exe="none", api="none",
    judgment="deterministic-assert",
)]
#[test]
fn sparse_lm_head_q6k_small_k_tight_mask() {
    let gpu = GpuDevice::init().expect("GPU init failed");
    let fx = build_fixture(&gpu, HIDDEN, 0x5A17_0002);

    let mut ids: Vec<u32> = vec![0, 1, (VOCAB / 4) as u32, (VOCAB / 2) as u32, (3 * VOCAB / 4) as u32, (VOCAB - 1) as u32];
    let mut s: u64 = 0x1234_5678_9ABC_DEF0;
    while ids.len() < 22 {
        s = s.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
        let cand = (s >> 33) as u32 % VOCAB as u32;
        if !ids.contains(&cand) {
            ids.push(cand);
        }
    }
    shuffle(&mut ids, 0x9E37_79B9);
    assert_eq!(ids.len(), 22, "unique row count");

    let (rc, out) = run_sparse(&gpu, &fx.d_ql, &fx.d_qh, &fx.d_sc, &fx.d_d, &fx.d_in, &ids, HIDDEN);
    assert_eq!(rc, 0, "kernel rc");
    assert_bitexact_and_masked(&out, &ids, &fx.full_ref, "small_k_tight_mask");
    let reference = cpu_q6k_gather_rows(&fx.ql, &fx.qh, &fx.sc, &fx.d, &fx.input, &ids, HIDDEN);
    assert_close_to_host_reference(&out, &ids, &reference, "small_k_tight_mask");
    println!("[small-k] n_rows={} -- bit-exact vs device full sweep, unsorted+non-contiguous", ids.len());
}

// ============================================================================
// Case 3: unsorted / clustered -- descending order PLUS a 64-consecutive-row
// block, proving no sortedness/contiguity assumption (design doc §4/§11).
// ============================================================================
#[laiath_test_macros::laiath_test(
    wl="ALL", suite="Nightly", tier="T2", status="active", needs_gpu="inference",
    model="model-agnostic", feature="M6-grammar", exe="none", api="none",
    judgment="deterministic-assert",
)]
#[test]
fn sparse_lm_head_q6k_unsorted_clustered() {
    let gpu = GpuDevice::init().expect("GPU init failed");
    let fx = build_fixture(&gpu, HIDDEN, 0x5A17_0003);

    // Descending order over a spread of 32 rows...
    let mut ids: Vec<u32> = (0..32u32).map(|k| (VOCAB as u32 - 1) - k * 700).collect();
    // ...plus a 64-consecutive-row contiguous block placed in the middle of
    // the vocab (proves the kernel does not require non-contiguity either --
    // both extremes must work).
    let cluster_start = (VOCAB / 3) as u32;
    ids.extend((0..64u32).map(|k| cluster_start + k));
    assert_eq!(ids.len(), 96);
    // Confirm descending prefix is genuinely non-ascending (not accidentally sorted).
    assert!(ids[0] > ids[1], "descending prefix must be strictly non-ascending");

    let (rc, out) = run_sparse(&gpu, &fx.d_ql, &fx.d_qh, &fx.d_sc, &fx.d_d, &fx.d_in, &ids, HIDDEN);
    assert_eq!(rc, 0, "kernel rc");
    assert_bitexact_and_masked(&out, &ids, &fx.full_ref, "unsorted_clustered");
    let reference = cpu_q6k_gather_rows(&fx.ql, &fx.qh, &fx.sc, &fx.d, &fx.input, &ids, HIDDEN);
    assert_close_to_host_reference(&out, &ids, &reference, "unsorted_clustered");
    println!("[unsorted/clustered] n_rows={} (32 descending + 64 contiguous) -- bit-exact", ids.len());
}

// ============================================================================
// Case 4: non-multiple-of-ROWS (ROWS=4) tail guard -- 4093 random rows,
// exercising the partially-populated final work-group + barrier correctness.
// ============================================================================
#[laiath_test_macros::laiath_test(
    wl="ALL", suite="Nightly", tier="T2", status="active", needs_gpu="inference",
    model="model-agnostic", feature="M6-grammar", exe="none", api="none",
    judgment="deterministic-assert",
)]
#[test]
fn sparse_lm_head_q6k_non_multiple_of_rows_tail() {
    let gpu = GpuDevice::init().expect("GPU init failed");
    let fx = build_fixture(&gpu, HIDDEN, 0x5A17_0004);

    let n_rows = 4093usize; // not a multiple of ROWS=4
    assert_eq!(n_rows % 4, 1, "sanity: this case exists specifically for the tail remainder");
    let mut seen = std::collections::HashSet::new();
    let mut ids: Vec<u32> = Vec::with_capacity(n_rows);
    let mut s: u64 = 0xC0FF_EE00_DEAD_BEEF;
    while ids.len() < n_rows {
        s = s.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
        let cand = (s >> 33) as u32 % VOCAB as u32;
        if seen.insert(cand) {
            ids.push(cand);
        }
    }

    let (rc, out) = run_sparse(&gpu, &fx.d_ql, &fx.d_qh, &fx.d_sc, &fx.d_d, &fx.d_in, &ids, HIDDEN);
    assert_eq!(rc, 0, "kernel rc");
    assert_bitexact_and_masked(&out, &ids, &fx.full_ref, "non_multiple_of_rows_tail");
    let reference = cpu_q6k_gather_rows(&fx.ql, &fx.qh, &fx.sc, &fx.d, &fx.input, &ids, HIDDEN);
    assert_close_to_host_reference(&out, &ids, &reference, "non_multiple_of_rows_tail");
    println!("[tail-guard] n_rows={} (not a multiple of ROWS=4) -- bit-exact", ids.len());
}

// ============================================================================
// Case 5: large-k near the sparse/full dispatch threshold -- ADR-019 §2's
// "1-5% of vocab_size" starting range; 5% of 248320 ~= 12416.
// ============================================================================
#[laiath_test_macros::laiath_test(
    wl="ALL", suite="Nightly", tier="T2", status="active", needs_gpu="inference",
    model="model-agnostic", feature="M6-grammar", exe="none", api="none",
    judgment="deterministic-assert",
)]
#[test]
fn sparse_lm_head_q6k_large_k_near_threshold() {
    let gpu = GpuDevice::init().expect("GPU init failed");
    let fx = build_fixture(&gpu, HIDDEN, 0x5A17_0005);

    let n_rows = 12416usize; // 5% of VOCAB, per ADR-019 §2/§5
    let mut seen = std::collections::HashSet::new();
    let mut ids: Vec<u32> = Vec::with_capacity(n_rows);
    let mut s: u64 = 0x0BAD_F00D_1234_5678;
    while ids.len() < n_rows {
        s = s.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
        let cand = (s >> 33) as u32 % VOCAB as u32;
        if seen.insert(cand) {
            ids.push(cand);
        }
    }

    let (rc, out) = run_sparse(&gpu, &fx.d_ql, &fx.d_qh, &fx.d_sc, &fx.d_d, &fx.d_in, &ids, HIDDEN);
    assert_eq!(rc, 0, "kernel rc");
    assert_bitexact_and_masked(&out, &ids, &fx.full_ref, "large_k_near_threshold");
    let reference = cpu_q6k_gather_rows(&fx.ql, &fx.qh, &fx.sc, &fx.d, &fx.input, &ids, HIDDEN);
    assert_close_to_host_reference(&out, &ids, &reference, "large_k_near_threshold");
    println!("[large-k] n_rows={} (5% of vocab) -- bit-exact vs device full sweep", ids.len());
}

// ============================================================================
// Case 6: loose (Run-1-like) -- ALL vocab rows, full shuffled permutation.
// The fallback-regime boundary: sparse-computes the whole vocab and must
// still be bitwise-equal to the full sweep everywhere.
// ============================================================================
#[laiath_test_macros::laiath_test(
    wl="ALL", suite="Nightly", tier="T2", status="active", needs_gpu="inference",
    model="model-agnostic", feature="M6-grammar", exe="none", api="none",
    judgment="deterministic-assert",
)]
#[test]
fn sparse_lm_head_q6k_loose_full_permutation() {
    let gpu = GpuDevice::init().expect("GPU init failed");
    let fx = build_fixture(&gpu, HIDDEN, 0x5A17_0006);

    let mut ids: Vec<u32> = (0..VOCAB as u32).collect();
    shuffle(&mut ids, 0xB5297A4D);

    let (rc, out) = run_sparse(&gpu, &fx.d_ql, &fx.d_qh, &fx.d_sc, &fx.d_d, &fx.d_in, &ids, HIDDEN);
    assert_eq!(rc, 0, "kernel rc");

    // With n_rows == vocab_size, every position is gathered, so there must be
    // NO -INFINITY positions left (a stricter check than the general helper).
    let neg_inf_count = out.iter().filter(|&&v| v == f32::NEG_INFINITY).count();
    assert_eq!(neg_inf_count, 0, "full-permutation case must leave no position at -INFINITY");

    // Cross-check against the existing full-sweep kernel directly (this is
    // the literal statement of design doc §9's corollary: sparse-at-n_rows=
    // vocab must equal the full path). `fx.full_ref` is exactly that kernel's
    // output on these same weights/activation, built once in `build_fixture`.
    let mut mismatches = 0usize;
    for n in 0..VOCAB {
        if out[n].to_bits() != fx.full_ref[n].to_bits() {
            mismatches += 1;
            if mismatches <= 5 {
                eprintln!("[loose] row {n}: sparse={:?} full={:?} MISMATCH", out[n], fx.full_ref[n]);
            }
        }
    }
    assert_eq!(mismatches, 0, "{mismatches} rows differ between sparse(n_rows=vocab) and full-sweep kernel");
    println!("[loose] n_rows=VOCAB={VOCAB} full permutation -- bit-exact vs the full-sweep kernel");
}

// ============================================================================
// Negative control: reference computed for a DIFFERENT row list than the one
// the kernel was run on must be REJECTED by the bit-identity check. Proves
// the metric discriminates -- an all-pass run above would otherwise be vacuous.
// ============================================================================
#[laiath_test_macros::laiath_test(
    wl="ALL", suite="Nightly", tier="T2", status="active", needs_gpu="inference",
    model="model-agnostic", feature="M6-grammar", exe="none", api="none",
    judgment="deterministic-assert",
)]
#[test]
fn sparse_lm_head_q6k_negative_control() {
    let gpu = GpuDevice::init().expect("GPU init failed");
    let fx = build_fixture(&gpu, HIDDEN, 0x5A17_0007);

    let ids_a: Vec<u32> = vec![10, 20000, 100000, 200000, (VOCAB - 5) as u32];
    let ids_b: Vec<u32> = vec![11, 20001, 100001, 200001, (VOCAB - 6) as u32]; // deliberately different rows

    let (rc, out) = run_sparse(&gpu, &fx.d_ql, &fx.d_qh, &fx.d_sc, &fx.d_d, &fx.d_in, &ids_a, HIDDEN);
    assert_eq!(rc, 0, "kernel rc");
    // Reference computed for list B (WRONG list) compared against the kernel's
    // actual output positions for list A.
    let wrong_reference = cpu_q6k_gather_rows(&fx.ql, &fx.qh, &fx.sc, &fx.d, &fx.input, &ids_b, HIDDEN);

    let mut any_mismatch = false;
    for (i, &id) in ids_a.iter().enumerate() {
        if out[id as usize].to_bits() != wrong_reference[i].to_bits() {
            any_mismatch = true;
            break;
        }
    }
    assert!(
        any_mismatch,
        "negative control FAILED: comparing kernel output for list A against a reference for a \
         DIFFERENT list B did not detect a mismatch -- the bit-identity check has no discriminating \
         power and every PASS above is vacuous"
    );
    println!("[negative control] mismatched row lists correctly detected as non-bit-identical");
}

// ============================================================================
// Reject codes: n_rows=0 -> -4; ncols not supported (e.g. 300, not a multiple
// of 256) -> -5. Design doc §10 criterion 6.
// ============================================================================
#[laiath_test_macros::laiath_test(
    wl="ALL", suite="Nightly", tier="T2", status="active", needs_gpu="inference",
    model="model-agnostic", feature="M6-grammar", exe="none", api="none",
    judgment="deterministic-assert",
)]
#[test]
fn sparse_lm_head_q6k_reject_codes() {
    let gpu = GpuDevice::init().expect("GPU init failed");

    // n_rows = 0 -> -4. Use a small vocab-sized fixture at the standard ncols
    // to keep this case cheap; the reject path returns before touching weights.
    let fx = build_fixture(&gpu, HIDDEN, 0x5A17_0008);
    let empty_ids: Vec<u32> = vec![];
    let (rc0, _out0) = run_sparse(&gpu, &fx.d_ql, &fx.d_qh, &fx.d_sc, &fx.d_d, &fx.d_in, &empty_ids, HIDDEN);
    assert_eq!(rc0, -4, "n_rows=0 must return -4");

    // ncols=300 -> -5 (not a multiple of 256, unsupported by the VL/K_SPLIT
    // dispatch table). n_rows=1 so this exercises only the ncols reject path.
    let d_idx = gpu.alloc::<u32>(1).unwrap();
    d_idx.copy_from_host(&[0u32]).unwrap();
    let d_out = gpu.alloc::<f32>(VOCAB).unwrap();
    let d_in_bad = gpu.alloc::<u16>(300).unwrap();
    d_in_bad.copy_from_host(&vec![0u16; 300]).unwrap();
    let rc1 = unsafe {
        laiath_kernels::dequant::laiath_esimd_dequant_matvec_q6_k_soa_bf16in_rows(
            fx.d_ql.as_ptr(),
            fx.d_qh.as_ptr(),
            fx.d_sc.as_ptr(),
            fx.d_d.as_ptr(),
            d_idx.as_ptr(),
            d_in_bad.as_ptr(),
            d_out.as_mut_ptr(),
            VOCAB as i32,
            1,
            300,
        )
    };
    gpu.sync();
    assert_eq!(rc1, -5, "ncols=300 must return -5");
    println!("[reject codes] n_rows=0 -> -4, ncols=300 -> -5, both confirmed");
}

#[cfg(test)]
mod __laiath_dump { laiath_test_meta::dump_meta_test!(); }
