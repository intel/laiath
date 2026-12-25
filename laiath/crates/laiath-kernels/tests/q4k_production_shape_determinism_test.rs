// Copyright (C) 2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0

//! R2R DETERMINISM PROBE: `laiath_esimd_dequant_matvec_q4_k_soa_bf16in_m`
//! (the BASELINE, non-`_hoist` symbol — the one actually on the DFlash2
//! per-round incremental context-ingest path) at the real production shape
//! `nrows=5120, ncols=25600`.
//!
//! Context: DFlash2 speculative-decode non-determinism has been localized to
//! somewhere in the per-round incremental context-ingest path, and this
//! kernel is the prime suspect because it is the first thing that starts
//! executing exactly at the round where divergence first appears (absent at
//! round 1, present from round 2 onward). This shape was never covered by
//! the determinism grid of an earlier hoist test (now removed), which covered
//! nrows ∈ {17408, 17410}, ncols ∈ {5120, 4096, 512, 256} — not this one,
//! so this closes that coverage gap independent of what the investigation
//! concludes.
//!
//! `m` is swept over {2, 3, 5, 6, 7, 8} to span every M_SUB bucket boundary
//! (2/4/6/8) the kernel's dispatch logic uses, exercising both the
//! `m == M_SUB` and `m < M_SUB` (clamped/inert-row) cases.
//!
//! One fixed, seeded-pseudorandom Q4_K SOA weight buffer set and one fixed
//! bf16 input activation buffer are uploaded to the GPU ONCE per `m` and
//! reused for all 50 launches — this isolates kernel-dispatch determinism
//! from allocation/upload determinism.
//!
//! This test may legitimately FAIL — that is an expected possible outcome of
//! the investigation, not a sign of a test-authoring mistake. The per-`m`
//! unique-hash count is reported regardless of pass/fail for diagnosis.
//!
//! Run:
//!   . <path-to>/oneapi_env.sh
//!   cargo test --release -p laiath-kernels --features sycl \
//!     --test q4k_production_shape_determinism_test -- --nocapture --test-threads=1

#![cfg(feature = "sycl")]

use laiath_kernels::gpu::GpuDevice;
use std::collections::HashSet;

const QK_K: usize = 256;
const NROWS: usize = 5120;
const NCOLS: usize = 25600;
const LAUNCHES: usize = 50;

fn f32_to_f16(x: f32) -> u16 { half::f16::from_f32(x).to_bits() }
fn f32_to_bf16(x: f32) -> u16 { half::bf16::from_f32(x).to_bits() }

fn lcg(seed: &mut u64) -> u64 {
    *seed = seed.wrapping_mul(2862933555777941757).wrapping_add(3037000493);
    *seed
}

/// FNV-1a over the RAW BYTES of `v` — hash bytes, never format floats, so a
/// 1-ULP change is visible instead of being rounded away by float formatting.
fn fnv1a<T: Copy>(v: &[T]) -> u64 {
    let bytes = unsafe {
        std::slice::from_raw_parts(v.as_ptr() as *const u8, std::mem::size_of_val(v))
    };
    let mut h: u64 = 0xcbf2_9ce4_8422_2325;
    for &b in bytes { h ^= b as u64; h = h.wrapping_mul(0x0000_0100_0000_01b3); }
    h
}

/// Q4_K SOA tensor for `[nrows, ncols]` in the layout the kernel reads
/// (`split_q4k_to_soa` in weights.rs): per block d:fp16, dmin:fp16,
/// scales:12B (6-bit packed sc/mn x 8), qs:128B nibble-packed.
/// Q4_K SOA fixture generator.
fn make_q4k_soa(nrows: usize, ncols: usize, seed_base: u64)
    -> (Vec<u8>, Vec<u8>, Vec<u8>, Vec<u8>)
{
    let bpr = ncols / QK_K;
    let n_blk = nrows * bpr;
    let mut d  = Vec::with_capacity(n_blk * 2);
    let mut dm = Vec::with_capacity(n_blk * 2);
    let mut sc = Vec::with_capacity(n_blk * 12);
    let mut qs = Vec::with_capacity(n_blk * 128);
    let mut s = seed_base;
    for _ in 0..n_blk {
        let dv  = 0.001_f32 + (lcg(&mut s) as u32 as f32) / (u32::MAX as f32) * 0.002;
        let dmv = 0.0005_f32 + (lcg(&mut s) as u32 as f32) / (u32::MAX as f32) * 0.001;
        d.extend_from_slice(&f32_to_f16(dv).to_le_bytes());
        dm.extend_from_slice(&f32_to_f16(dmv).to_le_bytes());
        for _ in 0..12  { sc.push((lcg(&mut s) >> 24) as u8); }
        for _ in 0..128 { qs.push((lcg(&mut s) >> 24) as u8); }
    }
    (d, dm, sc, qs)
}

#[laiath_test_macros::laiath_test(
    wl="ALL", suite="Nightly", tier="T2", status="active", needs_gpu="inference",
    model="model-agnostic", feature="M5-spec-decode", exe="none", api="none",
    judgment="deterministic-assert",
)]
#[test]
fn q4k_soa_production_shape_determinism() {
    let gpu = GpuDevice::init().expect("GPU init");
    eprintln!("[q4k_prod_shape] device: {}", gpu.device_name());
    eprintln!("[q4k_prod_shape] shape: nrows={NROWS} ncols={NCOLS}, {LAUNCHES} launches/m");

    // ONE fixed weight buffer set, uploaded once, reused across all m and
    // all launches — isolates kernel-dispatch determinism from
    // allocation/upload determinism.
    let (d, dm, sc, qs) = make_q4k_soa(NROWS, NCOLS, 0xDF1A_5_2u64);
    let d_d  = gpu.alloc::<u8>(d.len()).unwrap();  d_d .copy_from_host(&d).unwrap();
    let d_dm = gpu.alloc::<u8>(dm.len()).unwrap(); d_dm.copy_from_host(&dm).unwrap();
    let d_sc = gpu.alloc::<u8>(sc.len()).unwrap(); d_sc.copy_from_host(&sc).unwrap();
    let d_qs = gpu.alloc::<u8>(qs.len()).unwrap(); d_qs.copy_from_host(&qs).unwrap();

    let mut failures: Vec<(usize, usize)> = Vec::new(); // (m, unique_count)

    for &m in &[2usize, 3, 5, 6, 7, 8] {
        // ONE fixed input activation buffer per m, uploaded once, reused
        // across all launches.
        let mut input: Vec<u16> = Vec::with_capacity(m * NCOLS);
        for mi in 0..m {
            for i in 0..NCOLS {
                input.push(f32_to_bf16((((i + mi * 7) as f32) * 0.013).sin()));
            }
        }
        let d_in = gpu.alloc::<u16>(m * NCOLS).unwrap();
        d_in.copy_from_host(&input).unwrap();

        let mut hashes: HashSet<u64> = HashSet::new();
        let mut out = vec![0f32; m * NROWS];
        for launch in 0..LAUNCHES {
            let d_out = gpu.alloc::<f32>(m * NROWS).unwrap();
            unsafe {
                let rc = laiath_kernels::dequant::laiath_esimd_dequant_matvec_q4_k_soa_bf16in_m(
                    d_d.as_ptr(), d_dm.as_ptr(), d_sc.as_ptr(), d_qs.as_ptr(),
                    d_in.as_ptr(), d_out.as_mut_ptr(),
                    NROWS as i32, NCOLS as i32, m as i32,
                );
                assert_eq!(rc, 0, "m={m} launch={launch}: kernel rc");
            }
            gpu.sync();
            d_out.copy_to_host(&mut out).unwrap();
            hashes.insert(fnv1a(&out));
        }

        let unique = hashes.len();
        println!("[q4k_prod_shape] m={m}: {unique} unique hash(es) across {LAUNCHES} launches \
                  ({status})",
                 status = if unique == 1 { "STABLE" } else { "NON-DETERMINISTIC" });
        if unique != 1 {
            failures.push((m, unique));
        }
    }

    assert!(failures.is_empty(),
        "laiath_esimd_dequant_matvec_q4_k_soa_bf16in_m NOT run-to-run deterministic at \
         nrows={NROWS} ncols={NCOLS} for m in {failures:?} (m, unique_hash_count) — \
         out of {LAUNCHES} launches per m");
}

#[cfg(test)]
mod __laiath_dump {
    laiath_test_meta::dump_meta_test!();
}
