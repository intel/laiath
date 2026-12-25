// Copyright (C) 2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0

//! Correctness ULT for the exported `laiath_dequant_q6k_to_bf16` FFI wrapper
//! (ADR-009 §5.3 — DFlash2's 4 Q6_K draft tensors need a standalone Q6_K→BF16
//! dequant; the wrapper exports the already-proven in-file SYCL static).
//!
//! Gate: the wrapper's bf16 output must match the host f64 reference
//! `laiath_model::reference::dequant::dequantize_q6_k` to within one bf16 ulp.
//! The kernel's arithmetic is exact in f32 (fp16 `d` × i8 scale × 6-bit q needs
//! ≤23 mantissa bits), so the only expected error is the single f32→bf16
//! rounding at the store — hence the tight bound, and hence bit-exactness
//! against `bf16::from_f32(reference)` is reported as an additional signal.
//!
//! Q6_K SOA per 256-element super-block (matches `split_q6k_to_soa` and the
//! kernel's pointer arithmetic):
//!   ql        u8[128]   low 4 bits
//!   qh        u8[64]    upper 2 bits, 4 weights per byte
//!   scales    i8[16]    signed, one per 16 weights (no dmin)
//!   d         fp16      super-block scale
//! Packed GGML order is ql, qh, scales, d at bytes [0,128,192,208] of 210.

#![cfg(feature = "sycl")]

use laiath_kernels::gpu::GpuDevice;
use laiath_kernels::onednn::laiath_dequant_q6k_to_bf16;
use laiath_model::reference::dequant::{dequantize_q6_k, BLOCK_Q6_K_SIZE};

const QK_K: usize = 256;

fn lcg(s: &mut u64) -> u64 {
    *s = s.wrapping_mul(2862933555777941757).wrapping_add(3037000493);
    *s
}

/// Build `n_blocks` random-but-valid packed 210-byte Q6_K super-blocks.
fn make_q6k_packed(n_blocks: usize, seed: u64) -> Vec<u8> {
    let mut out = Vec::<u8>::with_capacity(n_blocks * BLOCK_Q6_K_SIZE);
    let mut s = seed;
    for _ in 0..n_blocks {
        for _ in 0..192 {
            out.push((lcg(&mut s) >> 33) as u8);
        }
        // Signed i8 scales in a plausible range; avoid the -128 extreme so the
        // reference's f64 and the kernel's f32 stay far from any edge case.
        for _ in 0..16 {
            let v = ((lcg(&mut s) >> 33) as i32 % 127) as i8;
            out.push(v as u8);
        }
        let dv = 0.0005f32 + (lcg(&mut s) as u32 as f32) / (u32::MAX as f32) * 0.02;
        out.extend_from_slice(&half::f16::from_f32(dv).to_bits().to_le_bytes());
    }
    out
}

/// Packed → SOA (ql, qh, scales, d_le_bytes), mirroring `split_q6k_to_soa`.
fn split_q6k_to_soa(packed: &[u8]) -> (Vec<u8>, Vec<u8>, Vec<u8>, Vec<u16>) {
    let n_blocks = packed.len() / BLOCK_Q6_K_SIZE;
    let mut ql = Vec::with_capacity(n_blocks * 128);
    let mut qh = Vec::with_capacity(n_blocks * 64);
    let mut sc = Vec::with_capacity(n_blocks * 16);
    let mut d = Vec::with_capacity(n_blocks);
    for b in 0..n_blocks {
        let src = &packed[b * BLOCK_Q6_K_SIZE..(b + 1) * BLOCK_Q6_K_SIZE];
        ql.extend_from_slice(&src[0..128]);
        qh.extend_from_slice(&src[128..192]);
        sc.extend_from_slice(&src[192..208]);
        d.push(u16::from_le_bytes([src[208], src[209]]));
    }
    (ql, qh, sc, d)
}

#[laiath_test_macros::laiath_test(
    wl="ALL", suite="Nightly", tier="T2", status="active", needs_gpu="inference",
    model="model-agnostic", feature="M5-spec-decode", exe="none", api="none",
    judgment="deterministic-assert",
)]
#[test]
#[ignore = "GPU correctness ULT; run on demand via --ignored."]
fn dequant_q6k_export_matches_host_reference() {
    let gpu = GpuDevice::init().expect("GPU init");
    eprintln!("[q6k-export] device: {}", gpu.device_name());

    // DFlash2 `blk.2.ffn_down` is [5120, 17408]; use a small same-shaped-modulo
    // tile (K multiple of 256) so the ULT stays fast.
    const N: usize = 64;
    const K: usize = 1024;
    let bpr = K / QK_K;
    let n_blocks = N * bpr;
    let n_elems = N * K;

    let packed = make_q6k_packed(n_blocks, 0x0060_0001);
    let (h_ql, h_qh, h_sc, h_d) = split_q6k_to_soa(&packed);

    let ql_dev = gpu.alloc::<u8>(h_ql.len()).expect("alloc ql");
    let qh_dev = gpu.alloc::<u8>(h_qh.len()).expect("alloc qh");
    let sc_dev = gpu.alloc::<u8>(h_sc.len()).expect("alloc sc");
    let d_dev = gpu.alloc::<u16>(h_d.len()).expect("alloc d");
    let out_dev = gpu.alloc::<u16>(n_elems).expect("alloc out");
    ql_dev.copy_from_host(&h_ql).unwrap();
    qh_dev.copy_from_host(&h_qh).unwrap();
    sc_dev.copy_from_host(&h_sc).unwrap();
    d_dev.copy_from_host(&h_d).unwrap();

    let rc = unsafe {
        laiath_dequant_q6k_to_bf16(
            ql_dev.as_ptr(),
            qh_dev.as_ptr(),
            sc_dev.as_ptr() as *const i8,
            d_dev.as_ptr(),
            out_dev.as_mut_ptr(),
            N as i32,
            K as i32,
        )
    };
    assert_eq!(rc, 0, "laiath_dequant_q6k_to_bf16 rc={rc}");
    gpu.sync();

    let mut got = vec![0u16; n_elems];
    out_dev.copy_to_host(&mut got).unwrap();

    // ---- host f64 reference, laid out [N, K] row-major ----
    let mut ref_f64 = vec![0.0f64; n_elems];
    let mut tmp = vec![0.0f64; QK_K];
    for row in 0..N {
        for b in 0..bpr {
            let blk = row * bpr + b;
            dequantize_q6_k(
                &packed[blk * BLOCK_Q6_K_SIZE..(blk + 1) * BLOCK_Q6_K_SIZE],
                &mut tmp,
            );
            let base = row * K + b * QK_K;
            for i in 0..QK_K {
                ref_f64[base + i] = tmp[i];
            }
        }
    }

    // ---- compare ----
    // bf16 has 8 explicit mantissa bits => 1 ulp is 2^-8 relative; allow one.
    const REL_TOL: f64 = 1.0 / 256.0;
    let mut bit_diffs = 0usize;
    let mut max_rel = 0.0f64;
    let mut worst: Option<(usize, u16, u16, f64)> = None;
    for i in 0..n_elems {
        let want = ref_f64[i];
        let want_bits = half::bf16::from_f32(want as f32).to_bits();
        if got[i] != want_bits {
            bit_diffs += 1;
        }
        let g = half::bf16::from_bits(got[i]).to_f32() as f64;
        let denom = want.abs().max(1e-6);
        let rel = (g - want).abs() / denom;
        if rel > max_rel {
            max_rel = rel;
            worst = Some((i, got[i], want_bits, want));
        }
    }

    eprintln!(
        "[q6k-export] N={N} K={K} bpr={bpr} elems={n_elems} \
         bit_exact_diffs={bit_diffs} max_rel={max_rel:.3e} (tol {REL_TOL:.3e})"
    );
    if let Some((idx, g, w, wf)) = worst {
        eprintln!(
            "[q6k-export] worst elem {idx} (row={} col={}): got=0x{g:04x} ({}) \
             want=0x{w:04x} (f64 {wf})",
            idx / K,
            idx % K,
            half::bf16::from_bits(g).to_f32(),
        );
    }

    assert!(
        max_rel <= REL_TOL,
        "exported Q6_K dequant exceeds one bf16 ulp vs host reference: \
         max_rel={max_rel:.6e} > {REL_TOL:.6e}"
    );
    // Stronger gate: the f32 arithmetic is exact, so the only rounding is the
    // single RTNE bf16 store — output must equal bf16::from_f32(reference).
    assert_eq!(
        bit_diffs, 0,
        "exported Q6_K dequant is not bit-identical to bf16(host reference): \
         {bit_diffs} of {n_elems} elements differ"
    );
    eprintln!("[q6k-export] PASS — {n_elems} elems bit-identical to bf16(reference)");
}

#[cfg(test)]
mod __laiath_dump {
    laiath_test_meta::dump_meta_test!();
}
