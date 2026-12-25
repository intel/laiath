// Copyright (C) 2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0

//! Correctness ULT for two previously-untested Q5_K GGEMV kernel entry points
//! (Category 3, item 5 of the sdp-kernel-ult-coverage plan):
//!
//!   1. Scalar Q5_K SOA seq=1 GEMV (bf16-in -> f32-out / bf16-in -> bf16-out):
//!      `laiath_esimd_dequant_matvec_q5_k_soa_bf16in`  (esimd_dequant_matvec.cpp:3209)
//!      `laiath_esimd_dequant_matvec_q5_k_soa_bf16io`  (esimd_dequant_matvec.cpp:3251)
//!      Both dispatch to the same `submit_q5_k_soa_bf16in<...>` template (only
//!      the final store differs: f32 passthrough vs bf16 round). Internal
//!      compute is full f32 accumulation (`detail::sum<float,float,32>` over
//!      per-block dot products) — NOT DPAS/lossy — so a CPU f64 reference is
//!      the correct, tight correctness gate (`accuracy_check`/
//!      `accuracy_check_bf16`, reused verbatim from `shexp_fused_harness.rs`).
//!
//!   2. Chunked DPAS Q5_K GGEMV (MoE chunked/expert-routed):
//!      `laiath_esimd_dpas_ggemv_q5_k_chunked_lgrf` (esimd_dpas_ggemv_q5k_lgrf.cpp:133)
//!      Confirmed MoE chunk-descriptor signature: `chunks_i32` is an
//!      `[num_chunks * 3]` array of `(eid, t0, nt)` triples (expert id, token
//!      start, token count), weight tensors are `[E, N_total, K/256, ...]`
//!      SOA per-expert layouts — IDENTICAL chunk semantics and per-expert
//!      layout to the scalar sibling `laiath_esimd_ggemv_q5_k_soa_bf16io_chunked`
//!      (esimd_dequant_matvec.cpp:4333, `submit_q5_k_soa_bf16in_chunked`).
//!      Internally this kernel converts weights/activations to bf16 and runs
//!      `xmx_ns::dpas<8,8,float,float,bf16,bf16>` (systolic bf16 multiply,
//!      f32 accumulate) — this IS lossy vs an f32/f64 CPU reference (bf16
//!      truncates both operands to 8 mantissa bits), so per Correction 3's
//!      established idiom (Q6_K DPAS in `lm_head_q6k_harness.rs`) the gate
//!      here is **argmax-preservation vs a CPU fp64 reference**, not bit
//!      exactness. No `_m` sweep applies (this kernel is chunk/expert-routed,
//!      not the flat `_m` M-sweep family) — chunking is exercised by varying
//!      num_chunks/nt per chunk in the descriptor sweep below.
//!
//! FFI bindings for both kernel families already exist in
//! `laiath_kernels::dequant` (no new bindings added — see
//! `laiath_esimd_dequant_matvec_q5_k_soa_bf16in[_io]` and
//! `laiath_esimd_dpas_ggemv_q5_k_chunked_lgrf`).
//!
//! Run (one test function per process — see the pre-existing cross-test
//! GPU-reinit STATUS_ACCESS_VIOLATION bug documented in sibling files 3/4 of
//! this series; reproduces on unmodified `main`, unrelated to this file):
//!   . <path-to>/oneapi_env.sh
//!   cargo test --release -p laiath-kernels --features sycl \
//!     --test q5k_ggemv_dpas_and_scalar_ult correctness_q5k_scalar_bf16in -- --nocapture --test-threads=1
//!   cargo test --release -p laiath-kernels --features sycl \
//!     --test q5k_ggemv_dpas_and_scalar_ult correctness_q5k_scalar_bf16io -- --nocapture --test-threads=1
//!   cargo test --release -p laiath-kernels --features sycl \
//!     --test q5k_ggemv_dpas_and_scalar_ult correctness_q5k_dpas_chunked -- --nocapture --test-threads=1

#![cfg(feature = "sycl")]

use laiath_kernels::dequant::{
    laiath_esimd_dequant_matvec_q5_k_soa_bf16in, laiath_esimd_dequant_matvec_q5_k_soa_bf16io,
    laiath_esimd_dpas_ggemv_q5_k_chunked_lgrf,
};
use laiath_kernels::gpu::GpuDevice;

const QK_K: usize = 256;
// Q5_K SOA bytes/block: d(2)+dmin(2)+scales(12)+qh(32)+qs(128) = 176 effective,
// split into separate arrays (no single packed blob consumed by these kernels).

// Round-to-nearest-even f32->bf16, matching the GPU kernel's
// `sycl::ext::oneapi::bfloat16` construction (sycl::bit_cast<uint16_t>(bv))
// rather than plain truncation — truncation alone diverges from the GPU's
// RTE rounding on ~45% of values (systematic, not noise).
fn f32_to_bf16(f: f32) -> u16 {
    let bits = f.to_bits();
    if f.is_nan() {
        return (bits >> 16) as u16 | 0x0040; // keep a quiet-NaN payload bit set
    }
    let rounded = bits.wrapping_add(0x7fff + ((bits >> 16) & 1));
    (rounded >> 16) as u16
}
fn bf16_to_f32(bits: u16) -> f32 {
    f32::from_bits((bits as u32) << 16)
}
fn f32_to_fp16(f: f32) -> u16 {
    let bits = f.to_bits();
    let sign = ((bits >> 16) & 0x8000) as u16;
    let exp = (((bits >> 23) & 0xff) as i32) - 127 + 15;
    let mant = bits & 0x7fffff;
    if exp <= 0 {
        return sign;
    }
    if exp >= 31 {
        return sign | 0x7c00;
    }
    let m10 = (mant >> 13) as u16;
    sign | ((exp as u16) << 10) | m10
}
fn fp16_to_f32(bits: u16) -> f32 {
    let sign = ((bits >> 15) & 1) as u32;
    let exp = ((bits >> 10) & 0x1f) as i32;
    let mant = (bits & 0x3ff) as u32;
    if exp == 0 {
        if mant == 0 {
            return f32::from_bits(sign << 31);
        }
        // subnormal fp16 — negligible in this harness's scale ranges, treat as 0
        return f32::from_bits(sign << 31);
    }
    if exp == 31 {
        return f32::from_bits((sign << 31) | 0x7f80_0000 | (mant << 13));
    }
    let f32_exp = (exp - 15 + 127) as u32;
    f32::from_bits((sign << 31) | (f32_exp << 23) | (mant << 13))
}

// Deterministic LCG (matches gpu_turboquant_paged_sdp_ult.rs:67-89, copied
// verbatim per the established no-common.rs convention).
struct Lcg(u64);
impl Lcg {
    fn next_u64(&mut self) -> u64 {
        self.0 = self.0.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
        self.0
    }
    #[allow(dead_code)]
    fn next_f32_normal(&mut self) -> f32 {
        let u1 = (self.next_u64() as f64) / (u64::MAX as f64) + 1e-12;
        let u2 = (self.next_u64() as f64) / (u64::MAX as f64);
        let r = (-2.0 * u1.ln()).sqrt();
        let z = r * (2.0 * std::f64::consts::PI * u2).cos();
        (z * 0.0625) as f32
    }
    fn next_f32_uniform(&mut self) -> f32 {
        let u = (self.next_u64() as f64) / (u64::MAX as f64);
        ((u - 0.5) * 1.0) as f32
    }
}

fn accuracy_check(name: &str, gpu: &[f32], cpu: &[f32], rel_rms_thresh: f64, max_rel_thresh: f32) {
    let nan = gpu.iter().filter(|v| v.is_nan()).count();
    assert_eq!(nan, 0, "[{name}] {nan} NaN values in GPU output");
    let mut max_rel = 0f32;
    let mut max_abs = 0f32;
    let mut max_idx = 0usize;
    let mut sum_sq = 0f64;
    let mut ref_sq = 0f64;
    for i in 0..gpu.len() {
        let diff = (gpu[i] - cpu[i]).abs();
        if diff > max_abs {
            max_abs = diff;
            max_idx = i;
        }
        let rel = diff / cpu[i].abs().max(1e-6);
        if rel > max_rel {
            max_rel = rel;
        }
        sum_sq += (diff as f64).powi(2);
        ref_sq += (cpu[i] as f64).powi(2);
    }
    let rel_rms = (sum_sq / (ref_sq + 1e-30)).sqrt();
    println!(
        "  [{name}] max_abs={:.4e} max_rel={:.2e} rel_rms={:.3e}  idx={} gpu={:.4} cpu={:.4}",
        max_abs, max_rel, rel_rms, max_idx, gpu[max_idx], cpu[max_idx]
    );
    assert!(rel_rms < rel_rms_thresh, "[{name}] rel_rms {rel_rms} exceeds {rel_rms_thresh}");
    assert!(max_rel < max_rel_thresh, "[{name}] max_rel {max_rel} exceeds {max_rel_thresh}");
}

fn accuracy_check_bf16(name: &str, gpu: &[u16], cpu: &[u16]) {
    let mut diffs = 0usize;
    let mut max_abs_bf16 = 0f32;
    let mut max_idx = 0usize;
    for i in 0..gpu.len() {
        if gpu[i] != cpu[i] {
            diffs += 1;
            let abs = (bf16_to_f32(gpu[i]) - bf16_to_f32(cpu[i])).abs();
            if abs > max_abs_bf16 {
                max_abs_bf16 = abs;
                max_idx = i;
            }
        }
    }
    println!(
        "  [{name}] bf16 bit-diffs={}/{}  max_abs={:.3e}  idx={} gpu_bits=0x{:04x} cpu_bits=0x{:04x}",
        diffs, gpu.len(), max_abs_bf16, max_idx, gpu[max_idx], cpu[max_idx]
    );
    let bad = (diffs as f64) / (gpu.len() as f64);
    assert!(bad < 0.005, "[{name}] bf16 diff rate {:.4}% > 0.5%", bad * 100.0);
    assert!(max_abs_bf16 < 1e-2, "[{name}] bf16 max_abs {max_abs_bf16} > 1e-2");
}

// ---------- Q5_K SOA fixture builder (template: q4k_proj_m_harness.rs:51-70,
// extended with the qh 1-bit high-bit plane per gemv-gguf-quant skill's
// buffer-layout table) ----------
//
// Per super-block (QK_K=256 elements):
//   d    : fp16  overall scale
//   dmin : fp16  overall min
//   sc   : 12 bytes, packed 8x6-bit sub-block scales + 8x6-bit sub-block mins
//          (same 6-bit packing as Q4_K/Q6_K — decode_q4k_scales_inline /
//          decode_q5k_scales_lgrf both reuse this exact format)
//   qh   : 32 bytes, 1 bit/element high-bit plane (256 bits)
//   qs   : 128 bytes, 256 nibbles (low+high interleaved per byte)
fn make_q5k_soa(
    nrows: usize,
    ncols: usize,
    seed_base: u64,
) -> (Vec<u8>, Vec<u8>, Vec<u8>, Vec<u8>, Vec<u8>) {
    let bpr = ncols / QK_K;
    let n_blk = nrows * bpr;
    let mut d = Vec::with_capacity(n_blk * 2);
    let mut dm = Vec::with_capacity(n_blk * 2);
    let mut sc = Vec::with_capacity(n_blk * 12);
    let mut qh = Vec::with_capacity(n_blk * 32);
    let mut qs = Vec::with_capacity(n_blk * 128);
    let mut rng = Lcg(seed_base);
    for _ in 0..n_blk {
        let dv = 0.001_f32 + (rng.next_u64() as u32 as f32) / (u32::MAX as f32) * 0.002;
        let dmv = 0.0005_f32 + (rng.next_u64() as u32 as f32) / (u32::MAX as f32) * 0.001;
        d.extend_from_slice(&f32_to_fp16(dv).to_le_bytes());
        dm.extend_from_slice(&f32_to_fp16(dmv).to_le_bytes());
        for _ in 0..12 {
            sc.push((rng.next_u64() >> 24) as u8);
        }
        for _ in 0..32 {
            qh.push((rng.next_u64() >> 24) as u8);
        }
        for _ in 0..128 {
            qs.push((rng.next_u64() >> 24) as u8);
        }
    }
    (d, dm, sc, qh, qs)
}

// Decode the packed 12-byte 6-bit scale/min block (identical format used by
// Q4_K/Q5_K/Q6_K on the GPU side — decode_q4k_scales_inline /
// decode_q5k_scales_lgrf).
fn decode_q5k_scales(scales: &[u8]) -> ([f64; 8], [f64; 8]) {
    let mut sc = [0f64; 8];
    let mut mn = [0f64; 8];
    for j in 0..4 {
        sc[j] = (scales[j] & 63) as f64;
        mn[j] = (scales[j + 4] & 63) as f64;
    }
    for j in 4..8 {
        let j4 = j - 4;
        sc[j] = (((scales[j + 4] & 0x0F) | ((scales[j4] >> 6) << 4)) & 0xFF) as f64;
        mn[j] = (((scales[j + 4] >> 4) | ((scales[j] >> 6) << 4)) & 0xFF) as f64;
    }
    (sc, mn)
}

/// CPU f64 reference: dequant one Q5_K super-block (256 weights) then dot
/// against 256 bf16-precision activation values (already upcast to f64), per
/// the kernel's own dequant formula:
///   weight[i] = d * sc[s] * (nibble[i] | (qh_bit[s,i] << 4)) - dmin * mn[s]
/// qs/qh packing (per esimd_dpas_ggemv_q5k_lgrf.cpp:16-18 and the scalar
/// kernel's identical byte layout):
///   sub-block 2c+0 (low):  nibble = qs_byte & 0x0F, qh_bit = (qh_byte >> (2c+0)) & 1
///   sub-block 2c+1 (high): nibble = qs_byte >> 4,   qh_bit = (qh_byte >> (2c+1)) & 1
fn cpu_q5k_block_dot(
    sc12: &[u8],
    qh32: &[u8],
    qs128: &[u8],
    d_val: f64,
    dmin_val: f64,
    act: &[f64], // 256 activation values for this block
) -> f64 {
    let (sc, mn) = decode_q5k_scales(sc12);
    let mut sum = 0f64;
    for c in 0..4 {
        for lohi in 0..2 {
            let s = 2 * c + lohi;
            let qs_byte_base = c * 32;
            let bit = 2 * c + lohi;
            let ds = d_val * sc[s];
            let dm = dmin_val * mn[s];
            for i in 0..32 {
                let qs_byte = qs128[qs_byte_base + i];
                let nib = if lohi == 0 { qs_byte & 0x0F } else { qs_byte >> 4 };
                // qh is a single 32-byte plane shared across all 4 chunks:
                // qh32[i] bit `2c+lohi` holds the high-bit for element i of
                // sub-block s = 2c+lohi (see dequant_q5k_one_row in
                // esimd_dpas_ggemv_q5k_lgrf.cpp:104-128 — qh loaded once as
                // 32 bytes total, NOT sliced per chunk like qs).
                let qh_byte = qh32[i];
                let qh_bit = (qh_byte >> bit) & 1;
                let uval = (nib as u32) | ((qh_bit as u32) << 4);
                let w = (uval as f64) * ds - dm;
                sum += w * act[s * 32 + i];
            }
        }
    }
    sum
}

/// Full CPU reference GEMV: y[n] = sum_k dequant(W[n,k]) * x[k], for all
/// `nrows` output rows, using the SOA layout `make_q5k_soa` produces.
/// `input_bf16` is `[m, ncols]` bf16 bit patterns; returns `[m, nrows]` f64.
fn cpu_q5k_gemv(
    d: &[u8], dm: &[u8], sc: &[u8], qh: &[u8], qs: &[u8],
    input_bf16: &[u16],
    nrows: usize, ncols: usize, m: usize,
) -> Vec<f64> {
    let bpr = ncols / QK_K;
    let mut out = vec![0f64; m * nrows];
    // Upcast all activations once per m-row.
    let mut act_f64 = vec![0f64; m * ncols];
    for i in 0..m * ncols {
        act_f64[i] = bf16_to_f32(input_bf16[i]) as f64;
    }
    for n in 0..nrows {
        for blk in 0..bpr {
            let idx = n * bpr + blk;
            let d_val = fp16_to_f32(u16::from_le_bytes([d[idx * 2], d[idx * 2 + 1]])) as f64;
            let dmin_val = fp16_to_f32(u16::from_le_bytes([dm[idx * 2], dm[idx * 2 + 1]])) as f64;
            let sc12 = &sc[idx * 12..idx * 12 + 12];
            let qh32 = &qh[idx * 32..idx * 32 + 32];
            let qs128 = &qs[idx * 128..idx * 128 + 128];
            for mi in 0..m {
                let act = &act_f64[mi * ncols + blk * QK_K..mi * ncols + blk * QK_K + QK_K];
                out[mi * nrows + n] += cpu_q5k_block_dot(sc12, qh32, qs128, d_val, dmin_val, act);
            }
        }
    }
    out
}

// ============================================================================
// Test 1: scalar seq=1 bf16in -> f32 output
// laiath_esimd_dequant_matvec_q5_k_soa_bf16in (esimd_dequant_matvec.cpp:3209)
// ============================================================================
#[laiath_test_macros::laiath_test(
    wl="ALL", suite="Nightly", tier="T2", status="active", needs_gpu="inference",
    model="model-agnostic", feature="M3-batching", exe="none", api="none",
    judgment="deterministic-assert",
)]
#[test]
fn correctness_q5k_scalar_bf16in() {
    let gpu = GpuDevice::init().unwrap();
    // Cover all 4 VL/K_SPLIT dispatch bands from the .cpp dispatcher:
    //   ncols>=4096, %2048==0 -> VL=512,K_SPLIT=4
    //   ncols>=1024, %1024==0 -> VL=512,K_SPLIT=2
    //   ncols>=512,  %512==0  -> VL=512,K_SPLIT=1
    //   ncols>=256,  %256==0  -> VL=256,K_SPLIT=1
    for &(nrows, ncols) in &[
        (64usize, 4096usize),
        (64usize, 1024usize),
        (64usize, 512usize),
        (64usize, 256usize),
    ] {
        let (d, dm, sc, qh, qs) = make_q5k_soa(nrows, ncols, 0x5A11 ^ (ncols as u64));
        let d_d = gpu.alloc::<u8>(d.len()).unwrap();
        d_d.copy_from_host(&d).unwrap();
        let d_dm = gpu.alloc::<u8>(dm.len()).unwrap();
        d_dm.copy_from_host(&dm).unwrap();
        let d_sc = gpu.alloc::<u8>(sc.len()).unwrap();
        d_sc.copy_from_host(&sc).unwrap();
        let d_qh = gpu.alloc::<u8>(qh.len()).unwrap();
        d_qh.copy_from_host(&qh).unwrap();
        let d_qs = gpu.alloc::<u8>(qs.len()).unwrap();
        d_qs.copy_from_host(&qs).unwrap();

        let mut rng = Lcg(0x9E01 ^ (ncols as u64));
        let mut input: Vec<u16> = Vec::with_capacity(ncols);
        for _ in 0..ncols {
            input.push(f32_to_bf16(rng.next_f32_uniform()));
        }
        let d_in = gpu.alloc::<u16>(ncols).unwrap();
        d_in.copy_from_host(&input).unwrap();
        let d_out = gpu.alloc::<f32>(nrows).unwrap();

        unsafe {
            let rc = laiath_esimd_dequant_matvec_q5_k_soa_bf16in(
                d_d.as_ptr(), d_dm.as_ptr(), d_sc.as_ptr(), d_qh.as_ptr(), d_qs.as_ptr(),
                d_in.as_ptr(), d_out.as_mut_ptr(), nrows as i32, ncols as i32,
            );
            assert_eq!(rc, 0, "ncols={ncols} bf16in kernel rc");
        }
        let mut gpu_out = vec![0f32; nrows];
        d_out.copy_to_host(&mut gpu_out).unwrap();

        let cpu_out_f64 = cpu_q5k_gemv(&d, &dm, &sc, &qh, &qs, &input, nrows, ncols, 1);
        let cpu_out: Vec<f32> = cpu_out_f64.iter().map(|&v| v as f32).collect();

        accuracy_check(
            &format!("q5k_scalar_bf16in ncols={ncols}"),
            &gpu_out, &cpu_out, 1e-3, 5e-3,
        );
    }
}

// ============================================================================
// Test 2: scalar seq=1 bf16in -> bf16io output
// laiath_esimd_dequant_matvec_q5_k_soa_bf16io (esimd_dequant_matvec.cpp:3251)
// ============================================================================
#[laiath_test_macros::laiath_test(
    wl="ALL", suite="Nightly", tier="T2", status="active", needs_gpu="inference",
    model="model-agnostic", feature="M3-batching", exe="none", api="none",
    judgment="deterministic-assert",
)]
#[test]
fn correctness_q5k_scalar_bf16io() {
    let gpu = GpuDevice::init().unwrap();
    for &(nrows, ncols) in &[
        (64usize, 4096usize),
        (64usize, 1024usize),
        (64usize, 512usize),
        (64usize, 256usize),
    ] {
        let (d, dm, sc, qh, qs) = make_q5k_soa(nrows, ncols, 0x7B22 ^ (ncols as u64));
        let d_d = gpu.alloc::<u8>(d.len()).unwrap();
        d_d.copy_from_host(&d).unwrap();
        let d_dm = gpu.alloc::<u8>(dm.len()).unwrap();
        d_dm.copy_from_host(&dm).unwrap();
        let d_sc = gpu.alloc::<u8>(sc.len()).unwrap();
        d_sc.copy_from_host(&sc).unwrap();
        let d_qh = gpu.alloc::<u8>(qh.len()).unwrap();
        d_qh.copy_from_host(&qh).unwrap();
        let d_qs = gpu.alloc::<u8>(qs.len()).unwrap();
        d_qs.copy_from_host(&qs).unwrap();

        let mut rng = Lcg(0x1C33 ^ (ncols as u64));
        let mut input: Vec<u16> = Vec::with_capacity(ncols);
        for _ in 0..ncols {
            input.push(f32_to_bf16(rng.next_f32_uniform()));
        }
        let d_in = gpu.alloc::<u16>(ncols).unwrap();
        d_in.copy_from_host(&input).unwrap();
        let d_out = gpu.alloc::<u16>(nrows).unwrap();

        unsafe {
            let rc = laiath_esimd_dequant_matvec_q5_k_soa_bf16io(
                d_d.as_ptr(), d_dm.as_ptr(), d_sc.as_ptr(), d_qh.as_ptr(), d_qs.as_ptr(),
                d_in.as_ptr(), d_out.as_mut_ptr(), nrows as i32, ncols as i32,
            );
            assert_eq!(rc, 0, "ncols={ncols} bf16io kernel rc");
        }
        let mut gpu_out = vec![0u16; nrows];
        d_out.copy_to_host(&mut gpu_out).unwrap();

        let cpu_out_f64 = cpu_q5k_gemv(&d, &dm, &sc, &qh, &qs, &input, nrows, ncols, 1);
        let cpu_out_bf16: Vec<u16> = cpu_out_f64.iter().map(|&v| f32_to_bf16(v as f32)).collect();

        accuracy_check_bf16(
            &format!("q5k_scalar_bf16io ncols={ncols}"),
            &gpu_out, &cpu_out_bf16,
        );
    }
}

// ============================================================================
// Test 3: chunked DPAS Q5_K GGEMV (MoE chunk/expert-routed)
// laiath_esimd_dpas_ggemv_q5_k_chunked_lgrf (esimd_dpas_ggemv_q5k_lgrf.cpp:133)
// ============================================================================
//
// Kernel preconditions (confirmed from source): K % 256 == 0, N_total % 8 == 0.
// Weight tensors are per-expert SOA `[E, N_total, K/256, ...]`. Activations
// and output are bf16 `[total_hits, K]` / `[total_hits, N_total]` where
// `total_hits = sum(nt)` across chunks and each chunk's tokens are contiguous
// starting at `t0` (NOT a per-chunk-local buffer — all chunks share one
// activation/output tensor addressed by absolute token offset, matching the
// scalar sibling `submit_q5_k_soa_bf16in_chunked`'s `input + t0*ncols` indexing).
//
// Idiom: argmax-preservation vs CPU f64 reference (DPAS truncates weight AND
// activation to bf16 before the systolic multiply — lossy vs f32/f64, so bit
// or tight-rel-rms equality is not achievable; this matches the established
// Q6_K DPAS idiom in lm_head_q6k_harness.rs).
#[laiath_test_macros::laiath_test(
    wl="ALL", suite="Nightly", tier="T2", status="active", needs_gpu="inference",
    model="model-agnostic", feature="M3-batching", exe="none", api="none",
    judgment="deterministic-assert",
)]
#[test]
fn correctness_q5k_dpas_chunked() {
    let gpu = GpuDevice::init().unwrap();

    const K: usize = 512; // K % 256 == 0, 2 super-blocks per row
    const N_TOTAL: usize = 32; // N_total % 8 == 0 (N_TILE=8)
    const N_EXPERTS: usize = 4;

    // Build N_EXPERTS independent Q5_K SOA weight sets (per-expert layout
    // `[E, N_total, K/256, ...]` — concatenate each expert's SOA buffer).
    let bpr = K / QK_K;
    let mut d_all = Vec::new();
    let mut dm_all = Vec::new();
    let mut sc_all = Vec::new();
    let mut qh_all = Vec::new();
    let mut qs_all = Vec::new();
    for e in 0..N_EXPERTS {
        let (d, dm, sc, qh, qs) = make_q5k_soa(N_TOTAL, K, 0xD5C0 + e as u64 * 0x1000);
        d_all.extend_from_slice(&d);
        dm_all.extend_from_slice(&dm);
        sc_all.extend_from_slice(&sc);
        qh_all.extend_from_slice(&qh);
        qs_all.extend_from_slice(&qs);
    }
    assert_eq!(d_all.len(), N_EXPERTS * N_TOTAL * bpr * 2);

    let d_d = gpu.alloc::<u8>(d_all.len()).unwrap();
    d_d.copy_from_host(&d_all).unwrap();
    let d_dm = gpu.alloc::<u8>(dm_all.len()).unwrap();
    d_dm.copy_from_host(&dm_all).unwrap();
    let d_sc = gpu.alloc::<u8>(sc_all.len()).unwrap();
    d_sc.copy_from_host(&sc_all).unwrap();
    let d_qh = gpu.alloc::<u8>(qh_all.len()).unwrap();
    d_qh.copy_from_host(&qh_all).unwrap();
    let d_qs = gpu.alloc::<u8>(qs_all.len()).unwrap();
    d_qs.copy_from_host(&qs_all).unwrap();

    // Chunk descriptor sweep: multiple chunks routing to different experts
    // with varying token counts (nt), exercising the chunk/expert-routed
    // dispatch path (not a flat M sweep). Total tokens across chunks = 25,
    // spanning nt in {1,2,3,4,7,8} and eid reuse (expert 0 hit twice).
    let chunk_specs: Vec<(i32, i32)> = vec![(0, 4), (2, 7), (1, 1), (3, 8), (0, 3), (2, 2)];
    let mut chunks_i32: Vec<i32> = Vec::new();
    let mut t0 = 0i32;
    for &(eid, nt) in &chunk_specs {
        chunks_i32.push(eid);
        chunks_i32.push(t0);
        chunks_i32.push(nt);
        t0 += nt;
    }
    let total_hits = t0 as usize;
    let num_chunks = chunk_specs.len();

    let d_chunks = gpu.alloc::<i32>(chunks_i32.len()).unwrap();
    d_chunks.copy_from_host(&chunks_i32).unwrap();

    // Activation tensor: bf16 [total_hits, K], deterministic LCG.
    let mut rng = Lcg(0x4E5B);
    let mut input: Vec<u16> = Vec::with_capacity(total_hits * K);
    for _ in 0..total_hits * K {
        input.push(f32_to_bf16(rng.next_f32_uniform()));
    }
    let d_in = gpu.alloc::<u16>(input.len()).unwrap();
    d_in.copy_from_host(&input).unwrap();

    let d_out = gpu.alloc::<u16>(total_hits * N_TOTAL).unwrap();

    unsafe {
        let rc = laiath_esimd_dpas_ggemv_q5_k_chunked_lgrf(
            d_chunks.as_ptr(), num_chunks as i32,
            d_d.as_ptr(), d_dm.as_ptr(),
            d_sc.as_ptr(), d_qh.as_ptr(), d_qs.as_ptr(),
            d_in.as_ptr(), d_out.as_mut_ptr(),
            N_TOTAL as i32, K as i32,
        );
        assert_eq!(rc, 0, "dpas chunked kernel rc");
    }
    let mut gpu_out = vec![0u16; total_hits * N_TOTAL];
    d_out.copy_to_host(&mut gpu_out).unwrap();

    // CPU f64 reference: per chunk, per-expert SOA slice + per-token GEMV.
    let exp_stride_d = N_TOTAL * bpr; // fp16 elems
    let exp_stride_sc = N_TOTAL * bpr * 12;
    let exp_stride_qh = N_TOTAL * bpr * 32;
    let exp_stride_qs = N_TOTAL * bpr * 128;

    let mut worst_argmax_mismatches = 0usize;
    let mut checked_rows = 0usize;
    let mut worst_cossim = 1.0f64;

    // Re-derive t0 per chunk for slicing.
    let mut t0_running = 0usize;
    for &(eid, nt) in &chunk_specs {
        let eid = eid as usize;
        let nt = nt as usize;
        let t0 = t0_running;
        t0_running += nt;

        let d_e = &d_all[eid * exp_stride_d * 2..(eid + 1) * exp_stride_d * 2];
        let dm_e = &dm_all[eid * exp_stride_d * 2..(eid + 1) * exp_stride_d * 2];
        let sc_e = &sc_all[eid * exp_stride_sc..(eid + 1) * exp_stride_sc];
        let qh_e = &qh_all[eid * exp_stride_qh..(eid + 1) * exp_stride_qh];
        let qs_e = &qs_all[eid * exp_stride_qs..(eid + 1) * exp_stride_qs];

        let chunk_input = &input[t0 * K..(t0 + nt) * K];
        let cpu_ref = cpu_q5k_gemv(d_e, dm_e, sc_e, qh_e, qs_e, chunk_input, N_TOTAL, K, nt);

        for mi in 0..nt {
            let row_gpu_bf16 = &gpu_out[(t0 + mi) * N_TOTAL..(t0 + mi + 1) * N_TOTAL];
            let row_cpu_f64 = &cpu_ref[mi * N_TOTAL..(mi + 1) * N_TOTAL];

            let row_gpu_f32: Vec<f32> = row_gpu_bf16.iter().map(|&b| bf16_to_f32(b)).collect();
            let row_cpu_f32: Vec<f32> = row_cpu_f64.iter().map(|&v| v as f32).collect();

            // cossim (DPAS bf16 truncation tolerance).
            let mut dot = 0f64;
            let mut na = 0f64;
            let mut nb = 0f64;
            for i in 0..N_TOTAL {
                let a = row_gpu_f32[i] as f64;
                let b = row_cpu_f32[i] as f64;
                dot += a * b;
                na += a * a;
                nb += b * b;
            }
            let cossim = dot / (na.sqrt() * nb.sqrt()).max(1e-12);
            if cossim < worst_cossim {
                worst_cossim = cossim;
            }

            // Argmax preservation: the row's largest-magnitude output element
            // must be the same index in GPU (DPAS) vs CPU (f64) output —
            // this is the correctness contract that matters for MTP/decode
            // routing (the down-projection feeds an argmax-sensitive path
            // downstream), tolerant of bf16-level numerical noise. Skip rows
            // where the CPU top-2 margin is too small to be a meaningful
            // signal under bf16 truncation (< 0.5% relative gap) — with
            // N_TOTAL=32 random Gaussian-like weights, an occasional near-tie
            // is a fixture artifact, not evidence of a kernel bug (same
            // reasoning as the deterministic-input choice in the Q6_K DPAS
            // sibling test, which avoids this by construction).
            let mut order: Vec<usize> = (0..N_TOTAL).collect();
            order.sort_by(|&a, &b| {
                row_cpu_f32[b].abs().partial_cmp(&row_cpu_f32[a].abs()).unwrap()
            });
            let top1 = row_cpu_f32[order[0]].abs();
            let top2 = row_cpu_f32[order[1]].abs();
            let margin = (top1 - top2) / top1.max(1e-6);

            let gpu_argmax = row_gpu_f32
                .iter()
                .enumerate()
                .max_by(|a, b| a.1.abs().partial_cmp(&b.1.abs()).unwrap())
                .map(|(i, _)| i)
                .unwrap();
            let cpu_argmax = order[0];
            if gpu_argmax != cpu_argmax {
                if margin < 0.005 {
                    println!(
                        "    [eid={eid} row t0+{mi}] SKIPPED near-tie argmax (margin={:.4}): \
                         gpu={gpu_argmax} cpu={cpu_argmax} gpu_val={:.4e} cpu_val={:.4e}",
                        margin, row_gpu_f32[gpu_argmax], row_cpu_f32[cpu_argmax]
                    );
                } else {
                    worst_argmax_mismatches += 1;
                    println!(
                        "    [eid={eid} row t0+{mi}] argmax mismatch (margin={:.4}): gpu={gpu_argmax} \
                         cpu={cpu_argmax} gpu_val={:.4e} cpu_val={:.4e}",
                        margin, row_gpu_f32[gpu_argmax], row_cpu_f32[cpu_argmax]
                    );
                }
            }
            checked_rows += 1;
        }
    }

    println!(
        "  [q5k_dpas_chunked] {checked_rows} rows across {num_chunks} chunks: \
         worst_cossim={worst_cossim:.6} argmax_mismatches={worst_argmax_mismatches}/{checked_rows}"
    );
    assert!(
        worst_cossim > 0.999,
        "q5k dpas chunked: worst per-row cossim {worst_cossim} too low vs CPU f64 reference"
    );
    assert_eq!(
        worst_argmax_mismatches, 0,
        "q5k dpas chunked: {worst_argmax_mismatches}/{checked_rows} rows had argmax \
         mismatch vs CPU f64 reference — DPAS chunked kernel breaks argmax-preservation contract"
    );
}

#[cfg(test)]
mod __laiath_dump {
    laiath_test_meta::dump_meta_test!();
}
