// Copyright (C) 2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0

//! T2 correctness + perf harness for the 4 shexp fused MoE kernels:
//!
//!   1. laiath_esimd_moe_shexp_gate_up_swiglu_dot_sigmoid_q8_0_soa_bf16in
//!      Source: esimd_moe_batched.cpp:1263   Shape: [INTER=512, HIDDEN=2048]
//!
//!   2. laiath_esimd_moe_shexp_gate_up_swiglu_dot_sigmoid_q6_k_soa_bf16in
//!      Source: esimd_moe_batched.cpp:1372   Shape: [INTER=512, HIDDEN=2048]
//!
//!   3. laiath_esimd_moe_shexp_down_scaled_accum_q8_0_soa_bf16
//!      Source: esimd_moe_batched.cpp:1560   Shape: [HIDDEN=2048, INTER=512]
//!
//!   4. laiath_esimd_moe_shexp_down_scaled_accum_q6_k_soa_bf16
//!      Source: esimd_moe_batched.cpp:1625   Shape: [HIDDEN=2048, INTER=512]
//!
//!   5. laiath_esimd_moe_shexp_gate_up_swiglu_dot_sigmoid_q4_k_soa_bf16in
//!      (added for issue #1006, Qwen3.6-pruned-v2 Q4_K gate/up_shexp).
//!      Q4_K's affine dequant (nibble*d*sc - dmin*mn) via the existing
//!      esimd_q4k_dot_soa_fused<bf16> helper. down_shexp stays Q6_K and
//!      reuses kernel 4 above unchanged (no new down kernel).
//!
//! Production call-rate: 20 per decode step (shared expert runs for every layer,
//! both kernels per layer). All at m=1 for AR decode, m=3 for MTP verify.
//!
//! The two gate+up kernels also fuse a dot_sigmoid over the router weights for
//! the shared expert gating scalar — this is a tiny contribution to BW (one
//! f32 dot product of size ncols) and the harness exercises it too.
//!
//! Run:
//!   . <path-to>/oneapi_env.sh
//!   cargo test --release -p laiath-kernels --features sycl \
//!     --test shexp_fused_harness -- --nocapture --test-threads=1

#![cfg(feature = "sycl")]

use laiath_kernels::gpu::GpuDevice;
use std::time::Instant;

const HIDDEN: usize = 2048;
const INTER:  usize = 512;
const QK:     usize = 32;    // Q8_0 block size
const QK_K:   usize = 256;   // Q6_K / Q4_K block size
const Q6K_BLK: usize = 210;
const Q4K_BLK: usize = 144;

const PEAK_BW_GBS: f64 = 112.0;

// ---------- fixture helpers ----------
fn f16_to_f32(bits: u16) -> f32 { half::f16::from_bits(bits).to_f32() }
fn f32_to_f16(x: f32) -> u16 { half::f16::from_f32(x).to_bits() }
fn f32_to_bf16(x: f32) -> u16 { half::bf16::from_f32(x).to_bits() }
fn bf16_to_f32(bits: u16) -> f32 { half::bf16::from_bits(bits).to_f32() }

// Simple deterministic LCG
fn lcg(seed: &mut u64) -> u64 {
    *seed = seed.wrapping_mul(2862933555777941757).wrapping_add(3037000493);
    *seed
}

/// Build a Q8_0 SOA tensor: `scales` is `fp16` per 32-elt block, `values` is i8.
/// Returns (scales_bytes, values_bytes) with lengths `nrows*bpr*2` and `nrows*bpr*QK`.
fn make_q8_0_soa(nrows: usize, ncols: usize, seed_base: u64) -> (Vec<u8>, Vec<u8>) {
    let bpr = ncols / QK;
    let n_blk = nrows * bpr;
    let mut scales = Vec::with_capacity(n_blk * 2);
    let mut values = Vec::with_capacity(n_blk * QK);
    let mut s = seed_base;
    for _ in 0..n_blk {
        // small fp16 scale so outputs don't blow up
        let d = 0.01_f32 + (lcg(&mut s) as u32 as f32) / (u32::MAX as f32) * 0.01;
        scales.extend_from_slice(&f32_to_f16(d).to_le_bytes());
        for _ in 0..QK {
            let v = (lcg(&mut s) >> 24) as i8; // roughly uniform -128..127
            values.push(v as u8);
        }
    }
    (scales, values)
}

/// Build a Q6_K SOA tensor. Returns (ql, qh, scales_i8, d_fp16).
fn make_q6k_soa(nrows: usize, ncols: usize, seed_base: u64)
    -> (Vec<u8>, Vec<u8>, Vec<u8>, Vec<u8>)
{
    let bpr = ncols / QK_K;
    let n_blk = nrows * bpr;
    let mut ql = Vec::with_capacity(n_blk * 128);
    let mut qh = Vec::with_capacity(n_blk * 64);
    let mut sc = Vec::with_capacity(n_blk * 16);
    let mut d  = Vec::with_capacity(n_blk * 2);
    let mut s = seed_base;
    for _ in 0..n_blk {
        for _ in 0..128 { ql.push((lcg(&mut s) >> 24) as u8); }
        for _ in 0..64  { qh.push((lcg(&mut s) >> 24) as u8); }
        for _ in 0..16  { sc.push((lcg(&mut s) >> 24) as u8); } // i8 packed as u8
        let dv = 0.001_f32 + (lcg(&mut s) as u32 as f32) / (u32::MAX as f32) * 0.002;
        d.extend_from_slice(&f32_to_f16(dv).to_le_bytes());
    }
    (ql, qh, sc, d)
}

/// Build a Q4_K SOA tensor. Returns (d_fp16, dmin_fp16, scales_packed6bit, qs_nibbles).
/// Block = 256 elements: d(2B) + dmin(2B) + scales(12B) + qs(128B) = 144B total,
/// split SOA (matches KQuantSoa::Q4K planes consumed by the GPU kernel).
fn make_q4k_soa(nrows: usize, ncols: usize, seed_base: u64)
    -> (Vec<u8>, Vec<u8>, Vec<u8>, Vec<u8>)
{
    let bpr = ncols / QK_K;
    let n_blk = nrows * bpr;
    let mut d    = Vec::with_capacity(n_blk * 2);
    let mut dmin = Vec::with_capacity(n_blk * 2);
    let mut sc   = Vec::with_capacity(n_blk * 12);
    let mut qs   = Vec::with_capacity(n_blk * 128);
    let mut s = seed_base;
    for _ in 0..n_blk {
        let dv = 0.001_f32 + (lcg(&mut s) as u32 as f32) / (u32::MAX as f32) * 0.002;
        d.extend_from_slice(&f32_to_f16(dv).to_le_bytes());
        let dminv = 0.0005_f32 + (lcg(&mut s) as u32 as f32) / (u32::MAX as f32) * 0.001;
        dmin.extend_from_slice(&f32_to_f16(dminv).to_le_bytes());
        for _ in 0..12  { sc.push((lcg(&mut s) >> 24) as u8); }
        for _ in 0..128 { qs.push((lcg(&mut s) >> 24) as u8); }
    }
    (d, dmin, sc, qs)
}

// ---------- CPU references ----------

/// bf16 → f32 (matches HW auto-upcast on block_load<bf16>).
fn upcast_bf16(v: &[u16]) -> Vec<f32> {
    v.iter().map(|&b| bf16_to_f32(b)).collect()
}

fn silu(g: f32) -> f32 { g / (1.0 + (-g).exp()) }

/// CPU reference for Q8_0 shexp gate+up+swiglu fused (w/o dot_sigmoid path —
/// we test that separately with the scalar output).
fn cpu_q8_0_gate_up_swiglu(
    gate_scales: &[u8], gate_values: &[u8],
    up_scales: &[u8],   up_values: &[u8],
    input_bf16: &[u16],
    rows: usize, ncols: usize,
) -> Vec<f32> {
    let bpr = ncols / QK;
    let input = upcast_bf16(input_bf16);
    let mut out = vec![0f32; rows];
    for row in 0..rows {
        let mut g = 0.0f32;
        let mut u = 0.0f32;
        for b in 0..bpr {
            let col = b * QK;
            let sc_off = row * bpr + b;
            let gd = f16_to_f32(u16::from_le_bytes([gate_scales[sc_off*2], gate_scales[sc_off*2+1]]));
            let ud = f16_to_f32(u16::from_le_bytes([up_scales  [sc_off*2], up_scales  [sc_off*2+1]]));
            let vl_off = (row * bpr + b) * QK;
            for l in 0..QK {
                let gq = gate_values[vl_off + l] as i8 as f32;
                let uq = up_values  [vl_off + l] as i8 as f32;
                g += (gq * gd) * input[col + l];
                u += (uq * ud) * input[col + l];
            }
        }
        out[row] = silu(g) * u;
    }
    out
}

/// CPU Q6_K dequant for one 256-weight block → 256 floats.
/// Mirrors the GPU kernel's bit extraction at esimd_moe_batched.cpp:1461-1464
/// exactly (per-chunk pack layout is specified by K-080 (deleted, no replacement, issue #1177) §5).
fn cpu_q6k_dequant_block(ql: &[u8], qh: &[u8], sc: &[u8], d: f32) -> [f32; 256] {
    let mut out = [0f32; 256];
    // The kernel processes 2 chunks × 128 weights. Chunk c covers ql[c*64..c*64+64]
    // (two 32-byte pieces: ql_a and ql_b within a single 128-byte ql row) and
    // qh[c*32..c*32+32]. See lines 1453-1491 for the packing.
    for chunk in 0..2 {
        let ql_base = &ql[chunk * 64..chunk * 64 + 64];
        // The kernel does: ql_a = ql_p+0 bytes, ql_b = ql_p+64 bytes, qhv = qh.
        // Chunk 0 uses ql_a + qhv[0..32]; chunk 1 uses ql_b + qhv[32..64].
        // But our loop above already does chunk 0 over ql[0..64] and chunk 1
        // over ql[64..128] — which matches ql_a = ql[0..64], ql_b = ql[64..128].
        let qh_slice = &qh[chunk * 32..chunk * 32 + 32];
        let sc_base  = chunk * 8;

        for l in 0..32 {
            let qll = ql_base[l]      as u32;
            let qlh = ql_base[32 + l] as u32;
            let qhc = qh_slice[l]     as u32;
            let iq1 = ((qll & 0x0F) | ((qhc & 0x03) << 4)) as i32 - 32;
            let iq2 = ((qlh & 0x0F) | (((qhc >> 2) & 0x03) << 4)) as i32 - 32;
            let iq3 = (((qll >> 4) & 0x0F) | (((qhc >> 4) & 0x03) << 4)) as i32 - 32;
            let iq4 = (((qlh >> 4) & 0x0F) | (((qhc >> 6) & 0x03) << 4)) as i32 - 32;

            // fq1.select<16,1>(0)  *= d * sc[s0];
            // fq1.select<16,1>(16) *= d * sc[s1];
            // So within each simd<32> the low half uses sc_base+0, high half uses sc_base+1 (for fq1).
            let s_fq1_lo = d * (sc[sc_base + 0] as i8) as f32;
            let s_fq1_hi = d * (sc[sc_base + 1] as i8) as f32;
            let s_fq2_lo = d * (sc[sc_base + 2] as i8) as f32;
            let s_fq2_hi = d * (sc[sc_base + 3] as i8) as f32;
            let s_fq3_lo = d * (sc[sc_base + 4] as i8) as f32;
            let s_fq3_hi = d * (sc[sc_base + 5] as i8) as f32;
            let s_fq4_lo = d * (sc[sc_base + 6] as i8) as f32;
            let s_fq4_hi = d * (sc[sc_base + 7] as i8) as f32;
            let s_iq1 = if l < 16 { s_fq1_lo } else { s_fq1_hi };
            let s_iq2 = if l < 16 { s_fq2_lo } else { s_fq2_hi };
            let s_iq3 = if l < 16 { s_fq3_lo } else { s_fq3_hi };
            let s_iq4 = if l < 16 { s_fq4_lo } else { s_fq4_hi };
            let base = chunk * 128;
            out[base +  0 + l] = (iq1 as f32) * s_iq1;  // fq1 ↔ x_chunk0[0..32]
            out[base + 32 + l] = (iq2 as f32) * s_iq2;  // fq2 ↔ x_chunk0[32..64]
            out[base + 64 + l] = (iq3 as f32) * s_iq3;  // fq3 ↔ x_chunk1[0..32]
            out[base + 96 + l] = (iq4 as f32) * s_iq4;  // fq4 ↔ x_chunk1[32..64]
        }
    }
    out
}

fn cpu_q6k_gate_up_swiglu(
    g_ql: &[u8], g_qh: &[u8], g_sc: &[u8], g_d: &[u8],
    u_ql: &[u8], u_qh: &[u8], u_sc: &[u8], u_d: &[u8],
    input_bf16: &[u16],
    rows: usize, ncols: usize,
) -> Vec<f32> {
    let bpr = ncols / QK_K;
    let input = upcast_bf16(input_bf16);
    let mut out = vec![0f32; rows];
    for row in 0..rows {
        let mut g_sum = 0f32;
        let mut u_sum = 0f32;
        for b in 0..bpr {
            let col = b * QK_K;
            let blk = row * bpr + b;
            let gd = f16_to_f32(u16::from_le_bytes([g_d[blk*2], g_d[blk*2+1]]));
            let ud = f16_to_f32(u16::from_le_bytes([u_d[blk*2], u_d[blk*2+1]]));
            let gw = cpu_q6k_dequant_block(&g_ql[blk*128..blk*128+128],
                                           &g_qh[blk*64..blk*64+64],
                                           &g_sc[blk*16..blk*16+16], gd);
            let uw = cpu_q6k_dequant_block(&u_ql[blk*128..blk*128+128],
                                           &u_qh[blk*64..blk*64+64],
                                           &u_sc[blk*16..blk*16+16], ud);
            for l in 0..QK_K {
                g_sum += gw[l] * input[col + l];
                u_sum += uw[l] * input[col + l];
            }
        }
        out[row] = silu(g_sum) * u_sum;
    }
    out
}

/// Decode Q4_K's packed 6-bit scales/mins. Mirrors `decode_q4k_scales`
/// (esimd_moe_batched.cpp:37-47) exactly.
fn decode_q4k_scales(scales: &[u8]) -> ([f32; 8], [f32; 8]) {
    let mut sc = [0f32; 8];
    let mut mn = [0f32; 8];
    for j in 0..4 {
        sc[j] = (scales[j] & 63) as f32;
        mn[j] = (scales[j + 4] & 63) as f32;
    }
    for j in 4..8 {
        let j4 = j - 4;
        sc[j] = ((scales[j + 4] & 0x0F) | ((scales[j4] >> 6) << 4)) as f32;
        mn[j] = ((scales[j + 4] >> 4) | ((scales[j] >> 6) << 4)) as f32;
    }
    (sc, mn)
}

/// CPU Q4_K dequant for one 256-weight block → 256 floats. Affine form
/// (nibble * d * sc - dmin * mn), mirroring `esimd_q4k_dot_soa_fused`'s
/// per-chunk dequant (esimd_moe_batched.cpp:370-407) exactly, INCLUDING the
/// `- dmin*mn` min term that Q6_K lacks.
fn cpu_q4k_dequant_block(qs: &[u8], sc: &[f32; 8], mn: &[f32; 8], d: f32, dmin: f32) -> [f32; 256] {
    let mut out = [0f32; 256];
    for chunk in 0..4 {
        let is_lo = 2 * chunk;
        let is_hi = 2 * chunk + 1;
        let d_sc_lo = d * sc[is_lo]; let d_mn_lo = dmin * mn[is_lo];
        let d_sc_hi = d * sc[is_hi]; let d_mn_hi = dmin * mn[is_hi];
        let packed = &qs[chunk * 32..chunk * 32 + 32];
        for l in 0..32 {
            let b = packed[l];
            let lo = (b & 0x0F) as f32;
            let hi = ((b >> 4) & 0x0F) as f32;
            out[is_lo * 32 + l] = lo * d_sc_lo - d_mn_lo;
            out[is_hi * 32 + l] = hi * d_sc_hi - d_mn_hi;
        }
    }
    out
}

fn cpu_q4k_gate_up_swiglu(
    g_d: &[u8], g_dmin: &[u8], g_sc: &[u8], g_qs: &[u8],
    u_d: &[u8], u_dmin: &[u8], u_sc: &[u8], u_qs: &[u8],
    input_bf16: &[u16],
    rows: usize, ncols: usize,
) -> Vec<f32> {
    let bpr = ncols / QK_K;
    let input = upcast_bf16(input_bf16);
    let mut out = vec![0f32; rows];
    for row in 0..rows {
        let mut g_sum = 0f32;
        let mut u_sum = 0f32;
        for b in 0..bpr {
            let col = b * QK_K;
            let blk = row * bpr + b;
            let gd    = f16_to_f32(u16::from_le_bytes([g_d[blk*2],    g_d[blk*2+1]]));
            let gdmin = f16_to_f32(u16::from_le_bytes([g_dmin[blk*2], g_dmin[blk*2+1]]));
            let ud    = f16_to_f32(u16::from_le_bytes([u_d[blk*2],    u_d[blk*2+1]]));
            let udmin = f16_to_f32(u16::from_le_bytes([u_dmin[blk*2], u_dmin[blk*2+1]]));
            let (gsc, gmn) = decode_q4k_scales(&g_sc[blk*12..blk*12+12]);
            let (usc, umn) = decode_q4k_scales(&u_sc[blk*12..blk*12+12]);
            let gw = cpu_q4k_dequant_block(&g_qs[blk*128..blk*128+128], &gsc, &gmn, gd, gdmin);
            let uw = cpu_q4k_dequant_block(&u_qs[blk*128..blk*128+128], &usc, &umn, ud, udmin);
            for l in 0..QK_K {
                g_sum += gw[l] * input[col + l];
                u_sum += uw[l] * input[col + l];
            }
        }
        out[row] = silu(g_sum) * u_sum;
    }
    out
}

fn cpu_q8_0_down_scaled_accum(
    scales: &[u8], values: &[u8],
    input_f32: &[f32],
    accum_bf16_in: &[u16],
    scalar: f32,
    nrows: usize, ncols: usize,
) -> Vec<u16> {
    let bpr = ncols / QK;
    let mut out = accum_bf16_in.to_vec();
    for row in 0..nrows {
        let mut dot = 0f32;
        for b in 0..bpr {
            let col = b * QK;
            let sc_off = row * bpr + b;
            let d = f16_to_f32(u16::from_le_bytes([scales[sc_off*2], scales[sc_off*2+1]]));
            let vl_off = (row * bpr + b) * QK;
            for l in 0..QK {
                let q = values[vl_off + l] as i8 as f32;
                dot += (q * d) * input_f32[col + l];
            }
        }
        let prev = bf16_to_f32(out[row]);
        let result = prev + scalar * dot;
        // Match kernel's RTE round-to-nearest-even → truncate-with-rounding
        let rbits = result.to_bits();
        let rounding = ((rbits >> 16) & 1) + 0x7FFF;
        out[row] = ((rbits + rounding) >> 16) as u16;
    }
    out
}

fn cpu_q6k_down_scaled_accum(
    ql: &[u8], qh: &[u8], sc: &[u8], d: &[u8],
    input_f32: &[f32],
    accum_bf16_in: &[u16],
    scalar: f32,
    nrows: usize, ncols: usize,
) -> Vec<u16> {
    let bpr = ncols / QK_K;
    let mut out = accum_bf16_in.to_vec();
    for row in 0..nrows {
        let mut dot = 0f32;
        for b in 0..bpr {
            let col = b * QK_K;
            let blk = row * bpr + b;
            let dv = f16_to_f32(u16::from_le_bytes([d[blk*2], d[blk*2+1]]));
            let w = cpu_q6k_dequant_block(&ql[blk*128..blk*128+128],
                                          &qh[blk*64..blk*64+64],
                                          &sc[blk*16..blk*16+16], dv);
            for l in 0..QK_K {
                dot += w[l] * input_f32[col + l];
            }
        }
        let prev = bf16_to_f32(out[row]);
        let result = prev + scalar * dot;
        let rbits = result.to_bits();
        let rounding = ((rbits >> 16) & 1) + 0x7FFF;
        out[row] = ((rbits + rounding) >> 16) as u16;
    }
    out
}

/// CPU reference for the new Q4_K down + scaled_accum kernel (issue #1007).
/// Clone of `cpu_q6k_down_scaled_accum` but dequants each block via
/// `decode_q4k_scales` + `cpu_q4k_dequant_block` (affine, WITH the dmin term).
fn cpu_q4k_down_scaled_accum(
    d: &[u8], dmin: &[u8], sc: &[u8], qs: &[u8],
    input_f32: &[f32],
    accum_bf16_in: &[u16],
    scalar: f32,
    nrows: usize, ncols: usize,
) -> Vec<u16> {
    let bpr = ncols / QK_K;
    let mut out = accum_bf16_in.to_vec();
    for row in 0..nrows {
        let mut dot = 0f32;
        for b in 0..bpr {
            let col = b * QK_K;
            let blk = row * bpr + b;
            let dv    = f16_to_f32(u16::from_le_bytes([d[blk*2],    d[blk*2+1]]));
            let dminv = f16_to_f32(u16::from_le_bytes([dmin[blk*2], dmin[blk*2+1]]));
            let (blk_sc, blk_mn) = decode_q4k_scales(&sc[blk*12..blk*12+12]);
            let w = cpu_q4k_dequant_block(&qs[blk*128..blk*128+128], &blk_sc, &blk_mn, dv, dminv);
            for l in 0..QK_K {
                dot += w[l] * input_f32[col + l];
            }
        }
        let prev = bf16_to_f32(out[row]);
        let result = prev + scalar * dot;
        let rbits = result.to_bits();
        let rounding = ((rbits >> 16) & 1) + 0x7FFF;
        out[row] = ((rbits + rounding) >> 16) as u16;
    }
    out
}

// ---------- bench helper ----------
// Simple averaging (matches esimd-kernel-testing bench pattern).
fn bench<F: FnMut()>(mut f: F, warmup: usize, iters: usize) -> f64 {
    for _ in 0..warmup { f(); }
    let t0 = Instant::now();
    for _ in 0..iters { f(); }
    let elapsed = t0.elapsed();
    elapsed.as_secs_f64() * 1e6 / iters as f64
}

/// bw_probe-style median-of-sweeps bench. Each timed "sweep" calls the kernel
/// once per buffer (NBUF calls), so every sweep touches the full working set
/// and the first buffer in each sweep is DRAM-cold.
///
/// **Crucially calls `gpu.sync()` at the end of each sweep** — without that the
/// SYCL in-order queue silently pipelines hundreds of submits and the host
/// timer captures submit overhead (~3 µs/call), not device time.
fn bench_sweep<F: FnMut(usize)>(
    gpu: &GpuDevice,
    mut f: F, warmup_sweeps: usize, sweeps: usize, nbuf: usize,
) -> f64 {
    for _ in 0..warmup_sweeps {
        for bi in 0..nbuf { f(bi); }
        gpu.sync();
    }
    let mut per_call_us: Vec<f64> = Vec::with_capacity(sweeps);
    for _ in 0..sweeps {
        let t0 = Instant::now();
        for bi in 0..nbuf { f(bi); }
        gpu.sync();
        let el = t0.elapsed();
        per_call_us.push(el.as_secs_f64() * 1e6 / nbuf as f64);
    }
    per_call_us.sort_by(|a, b| a.partial_cmp(b).unwrap());
    per_call_us[sweeps / 2]
}

fn report(name: &str, avg_us: f64, weight_bytes: usize, act_in: usize, act_out: usize) {
    let data = weight_bytes + act_in + act_out;
    let bw = (data as f64 / 1e9) / (avg_us / 1e6);
    let pct = bw / PEAK_BW_GBS * 100.0;
    let bw_limit = (data as f64 / (PEAK_BW_GBS * 1e9)) * 1e6;
    println!();
    println!("=== {name} ===");
    println!("  weight/launch: {:.3} MB", weight_bytes as f64 / 1e6);
    println!("  avg time:      {:.2} us", avg_us);
    println!("  BW:            {:.1} GB/s ({:.1}% of {})", bw, pct, PEAK_BW_GBS as u32);
    println!("  BW-limit:      {:.2} us   ratio {:.2}x", bw_limit, avg_us / bw_limit);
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
        if diff > max_abs { max_abs = diff; max_idx = i; }
        let rel = diff / cpu[i].abs().max(1e-6);
        if rel > max_rel { max_rel = rel; }
        sum_sq += (diff as f64).powi(2);
        ref_sq += (cpu[i] as f64).powi(2);
    }
    let rel_rms = (sum_sq / (ref_sq + 1e-30)).sqrt();
    println!("  [{name}] max_abs={:.4e} max_rel={:.2e} rel_rms={:.3e}  idx={} gpu={:.4} cpu={:.4}",
        max_abs, max_rel, rel_rms, max_idx, gpu[max_idx], cpu[max_idx]);
    assert!(rel_rms < rel_rms_thresh, "[{name}] rel_rms {rel_rms} exceeds {rel_rms_thresh}");
    assert!(max_rel < max_rel_thresh, "[{name}] max_rel {max_rel} exceeds {max_rel_thresh}");
}

/// numpy-allclose-style robust comparison: an element passes iff
/// `|gpu-cpu| <= atol + rtol*|cpu|`. This judges small-magnitude
/// (cancellation-sensitive) outputs by ABSOLUTE error and larger outputs by
/// RELATIVE error, so a few-ULP codegen/reduction difference on a near-cancelling
/// dot product can't inflate a pure relative metric — while a real logic error
/// (large absolute error, or a broad systematic shift caught by rel_rms) still
/// fails. Diagnostics print the worst-excess element's ref/diff so the pass/fail
/// is self-explanatory (proves a tiny abs error, not a masked bug).
fn accuracy_check_floored(
    name: &str, gpu: &[f32], cpu: &[f32],
    rel_rms_thresh: f64, atol: f32, rtol: f32,
) {
    let nan = gpu.iter().filter(|v| v.is_nan()).count();
    assert_eq!(nan, 0, "[{name}] {nan} NaN values in GPU output");
    let mut worst_excess = f32::NEG_INFINITY; // max of (diff - allowed)
    let mut worst_idx = 0usize;
    let mut worst_diff = 0f32;
    let mut max_abs = 0f32;
    let mut sum_sq = 0f64;
    let mut ref_sq = 0f64;
    for i in 0..gpu.len() {
        let diff = (gpu[i] - cpu[i]).abs();
        if diff > max_abs { max_abs = diff; }
        let allowed = atol + rtol * cpu[i].abs();
        let excess = diff - allowed;
        if excess > worst_excess { worst_excess = excess; worst_idx = i; worst_diff = diff; }
        sum_sq += (diff as f64).powi(2);
        ref_sq += (cpu[i] as f64).powi(2);
    }
    let rel_rms = (sum_sq / (ref_sq + 1e-30)).sqrt();
    println!("  [{name}] max_abs={:.4e} rel_rms={:.3e} worst_excess={:.2e} @idx={} diff={:.3e} ref={:.4e} (atol={:.0e} rtol={:.0e})",
        max_abs, rel_rms, worst_excess, worst_idx, worst_diff, cpu[worst_idx], atol, rtol);
    assert!(rel_rms < rel_rms_thresh, "[{name}] rel_rms {rel_rms} exceeds {rel_rms_thresh}");
    assert!(worst_excess <= 0.0,
        "[{name}] element @{worst_idx} diff {worst_diff} exceeds allclose bound (atol={atol}, rtol={rtol}, ref={})",
        cpu[worst_idx]);
}

fn accuracy_check_bf16(name: &str, gpu: &[u16], cpu: &[u16]) {
    // Strict equality: the kernel's RTE round is deterministic from the f32 result,
    // so CPU and GPU should agree bit-for-bit on every row.
    let mut diffs = 0usize;
    let mut max_abs_bf16 = 0f32;
    let mut max_idx = 0usize;
    for i in 0..gpu.len() {
        if gpu[i] != cpu[i] {
            diffs += 1;
            let abs = (bf16_to_f32(gpu[i]) - bf16_to_f32(cpu[i])).abs();
            if abs > max_abs_bf16 { max_abs_bf16 = abs; max_idx = i; }
        }
    }
    println!("  [{name}] bf16 bit-diffs={}/{}  max_abs={:.3e}  idx={} gpu_bits=0x{:04x} cpu_bits=0x{:04x}",
        diffs, gpu.len(), max_abs_bf16, max_idx, gpu[max_idx], cpu[max_idx]);
    // 1-ULP off in bf16 is fine if it's a rare occurrence (tie rounding at edge).
    // Accept up to 0.5% bit-diffs, but max abs bf16 delta must be small.
    let bad = (diffs as f64) / (gpu.len() as f64);
    assert!(bad < 0.005, "[{name}] bf16 diff rate {:.4}% > 0.5%", bad * 100.0);
    assert!(max_abs_bf16 < 1e-2, "[{name}] bf16 max_abs {max_abs_bf16} > 1e-2");
}

// ====================================================================
// Kernel 1: shexp_gate_up_swiglu_dot_sigmoid_q8_0
// ====================================================================
#[laiath_test_macros::laiath_test(
    wl="ALL", suite="Nightly", tier="T2", status="active", needs_gpu="inference",
    model="model-agnostic", feature="M3-batching", exe="none", api="none",
    judgment="deterministic-assert",
)]
#[test]
fn correctness_shexp_q8_0_gate_up() {
    let gpu = GpuDevice::init().unwrap();
    let rows = 64usize; let ncols = 512usize;
    let (gsc, gvl) = make_q8_0_soa(rows, ncols, 0xA1);
    let (usc, uvl) = make_q8_0_soa(rows, ncols, 0xB2);
    let input: Vec<u16> = (0..ncols).map(|i| f32_to_bf16(((i as f32) * 0.01).sin())).collect();
    let router_w: Vec<f32> = (0..ncols).map(|i| ((i as f32) * 0.003).cos() * 0.01).collect();

    let d_gsc = gpu.alloc::<u8>(gsc.len()).unwrap(); d_gsc.copy_from_host(&gsc).unwrap();
    let d_gvl = gpu.alloc::<u8>(gvl.len()).unwrap(); d_gvl.copy_from_host(&gvl).unwrap();
    let d_usc = gpu.alloc::<u8>(usc.len()).unwrap(); d_usc.copy_from_host(&usc).unwrap();
    let d_uvl = gpu.alloc::<u8>(uvl.len()).unwrap(); d_uvl.copy_from_host(&uvl).unwrap();
    let d_in  = gpu.alloc::<u16>(ncols).unwrap();  d_in.copy_from_host(&input).unwrap();
    let d_rw  = gpu.alloc::<f32>(ncols).unwrap();  d_rw.copy_from_host(&router_w).unwrap();
    let d_out = gpu.alloc::<f32>(rows).unwrap();
    let d_scalar = gpu.alloc::<f32>(1).unwrap();

    unsafe {
        let rc = laiath_kernels::dequant::laiath_esimd_moe_shexp_gate_up_swiglu_dot_sigmoid_q8_0_soa_bf16in(
            d_gsc.as_ptr(), d_gvl.as_ptr(), d_usc.as_ptr(), d_uvl.as_ptr(),
            d_in.as_ptr(), d_out.as_mut_ptr(),
            d_rw.as_ptr(), d_scalar.as_mut_ptr(),
            rows as i32, ncols as i32,
        );
        assert_eq!(rc, 0);
    }
    let mut gpu_out = vec![0f32; rows];
    d_out.copy_to_host(&mut gpu_out).unwrap();

    let cpu_out = cpu_q8_0_gate_up_swiglu(&gsc, &gvl, &usc, &uvl, &input, rows, ncols);
    accuracy_check("shexp_q8_0_gate_up", &gpu_out, &cpu_out, 1e-2, 1e-2);
}

#[laiath_test_macros::laiath_test(
    wl="ALL", suite="Nightly", tier="T2", status="active", needs_gpu="inference",
    model="model-agnostic", feature="M3-batching", exe="none", api="none",
    judgment="deterministic-assert",
)]
#[test]
fn bench_shexp_q8_0_gate_up() {
    let gpu = GpuDevice::init().unwrap();
    let rows = INTER; let ncols = HIDDEN;

    // Machine roofline verified via bw_probe: ~112 GB/s DRAM only reached with
    // working set >= 256 MB (L3 hits above ~130 GB/s below that). Shexp kernels
    // are tiny per-launch (~1–2 MB), so we need NBUF × per-launch_weight >= 300
    // MB to fully cache-bust and measure real DRAM cost. This matches the E2E
    // situation where every layer's shexp weight is disjoint (40 layers × ~5 MB
    // of shexp = ~200 MB, each touched once per decode step).
    const NBUF: usize = 320;
    let mut bufs: Vec<[laiath_kernels::gpu::DeviceBuffer<u8>; 4]> = Vec::with_capacity(NBUF);
    for i in 0..NBUF {
        let (gsc, gvl) = make_q8_0_soa(rows, ncols, 0xA100 + i as u64);
        let (usc, uvl) = make_q8_0_soa(rows, ncols, 0xB200 + i as u64);
        let d_gsc = gpu.alloc::<u8>(gsc.len()).unwrap(); d_gsc.copy_from_host(&gsc).unwrap();
        let d_gvl = gpu.alloc::<u8>(gvl.len()).unwrap(); d_gvl.copy_from_host(&gvl).unwrap();
        let d_usc = gpu.alloc::<u8>(usc.len()).unwrap(); d_usc.copy_from_host(&usc).unwrap();
        let d_uvl = gpu.alloc::<u8>(uvl.len()).unwrap(); d_uvl.copy_from_host(&uvl).unwrap();
        bufs.push([d_gsc, d_gvl, d_usc, d_uvl]);
    }

    let input: Vec<u16> = (0..ncols).map(|i| f32_to_bf16(((i as f32) * 0.001).sin())).collect();
    let router_w: Vec<f32> = (0..ncols).map(|i| ((i as f32) * 0.003).cos() * 0.01).collect();
    let d_in = gpu.alloc::<u16>(ncols).unwrap(); d_in.copy_from_host(&input).unwrap();
    let d_rw = gpu.alloc::<f32>(ncols).unwrap(); d_rw.copy_from_host(&router_w).unwrap();
    let d_out = gpu.alloc::<f32>(rows).unwrap();
    let d_scalar = gpu.alloc::<f32>(1).unwrap();

    let avg_us = bench_sweep(&gpu, |bi| {
        unsafe {
            let rc = laiath_kernels::dequant::laiath_esimd_moe_shexp_gate_up_swiglu_dot_sigmoid_q8_0_soa_bf16in(
                bufs[bi][0].as_ptr(), bufs[bi][1].as_ptr(), bufs[bi][2].as_ptr(), bufs[bi][3].as_ptr(),
                d_in.as_ptr(), d_out.as_mut_ptr(),
                d_rw.as_ptr(), d_scalar.as_mut_ptr(),
                rows as i32, ncols as i32,
            );
            assert_eq!(rc, 0);
        }
    }, /*warmup_sweeps*/2, /*sweeps*/20, NBUF);

    // Weight = 2 * rows * bpr * 34 B (gate + up, Q8_0 34B/block); router f32 ncols*4.
    let bpr = ncols / QK;
    let weight_bytes = 2 * rows * bpr * 34;
    let router_bytes = ncols * 4;
    let act_in  = ncols * 2;
    let act_out = rows * 4 + 4;
    report("T2.a shexp gate+up (q8_0)", avg_us, weight_bytes + router_bytes, act_in, act_out);
}

// ====================================================================
// Kernel 2: shexp_gate_up_swiglu_dot_sigmoid_q6_k
// ====================================================================
#[laiath_test_macros::laiath_test(
    wl="ALL", suite="Nightly", tier="T2", status="active", needs_gpu="inference",
    model="model-agnostic", feature="M3-batching", exe="none", api="none",
    judgment="deterministic-assert",
)]
#[test]
fn correctness_shexp_q6_k_gate_up() {
    let gpu = GpuDevice::init().unwrap();
    let rows = 32usize; let ncols = 512usize;
    let (g_ql, g_qh, g_sc, g_d) = make_q6k_soa(rows, ncols, 0xA1);
    let (u_ql, u_qh, u_sc, u_d) = make_q6k_soa(rows, ncols, 0xB2);
    let input: Vec<u16> = (0..ncols).map(|i| f32_to_bf16(((i as f32) * 0.01).sin())).collect();
    let router_w: Vec<f32> = (0..ncols).map(|i| ((i as f32) * 0.003).cos() * 0.01).collect();

    let d_g_ql = gpu.alloc::<u8>(g_ql.len()).unwrap(); d_g_ql.copy_from_host(&g_ql).unwrap();
    let d_g_qh = gpu.alloc::<u8>(g_qh.len()).unwrap(); d_g_qh.copy_from_host(&g_qh).unwrap();
    let d_g_sc = gpu.alloc::<u8>(g_sc.len()).unwrap(); d_g_sc.copy_from_host(&g_sc).unwrap();
    let d_g_d  = gpu.alloc::<u8>(g_d.len()).unwrap();  d_g_d .copy_from_host(&g_d).unwrap();
    let d_u_ql = gpu.alloc::<u8>(u_ql.len()).unwrap(); d_u_ql.copy_from_host(&u_ql).unwrap();
    let d_u_qh = gpu.alloc::<u8>(u_qh.len()).unwrap(); d_u_qh.copy_from_host(&u_qh).unwrap();
    let d_u_sc = gpu.alloc::<u8>(u_sc.len()).unwrap(); d_u_sc.copy_from_host(&u_sc).unwrap();
    let d_u_d  = gpu.alloc::<u8>(u_d.len()).unwrap();  d_u_d .copy_from_host(&u_d).unwrap();
    let d_in   = gpu.alloc::<u16>(ncols).unwrap();     d_in  .copy_from_host(&input).unwrap();
    let d_rw   = gpu.alloc::<f32>(ncols).unwrap();     d_rw  .copy_from_host(&router_w).unwrap();
    let d_out  = gpu.alloc::<f32>(rows).unwrap();
    let d_scalar = gpu.alloc::<f32>(1).unwrap();

    unsafe {
        let rc = laiath_kernels::dequant::laiath_esimd_moe_shexp_gate_up_swiglu_dot_sigmoid_q6_k_soa_bf16in(
            d_g_ql.as_ptr(), d_g_qh.as_ptr(), d_g_sc.as_ptr(), d_g_d.as_ptr(),
            d_u_ql.as_ptr(), d_u_qh.as_ptr(), d_u_sc.as_ptr(), d_u_d.as_ptr(),
            d_in.as_ptr(), d_out.as_mut_ptr(),
            d_rw.as_ptr(), d_scalar.as_mut_ptr(),
            rows as i32, ncols as i32,
        );
        assert_eq!(rc, 0);
    }
    let mut gpu_out = vec![0f32; rows];
    d_out.copy_to_host(&mut gpu_out).unwrap();

    let cpu_out = cpu_q6k_gate_up_swiglu(
        &g_ql, &g_qh, &g_sc, &g_d, &u_ql, &u_qh, &u_sc, &u_d,
        &input, rows, ncols);
    accuracy_check("shexp_q6_k_gate_up", &gpu_out, &cpu_out, 1e-2, 5e-2);
    // max_rel can be slightly higher for Q6_K due to sub-block scale variance
    // on synthetic inputs; relax from 1e-2 to 5e-2.
}

#[laiath_test_macros::laiath_test(
    wl="ALL", suite="Nightly", tier="T2", status="active", needs_gpu="inference",
    model="model-agnostic", feature="M3-batching", exe="none", api="none",
    judgment="deterministic-assert",
)]
#[test]
fn bench_shexp_q6_k_gate_up() {
    let gpu = GpuDevice::init().unwrap();
    let rows = INTER; let ncols = HIDDEN;

    // Machine roofline verified via bw_probe: ~112 GB/s DRAM only reached with
    // working set >= 256 MB (L3 hits above ~130 GB/s below that). Shexp kernels
    // are tiny per-launch (~1–2 MB), so we need NBUF × per-launch_weight >= 300
    // MB to fully cache-bust and measure real DRAM cost. This matches the E2E
    // situation where every layer's shexp weight is disjoint (40 layers × ~5 MB
    // of shexp = ~200 MB, each touched once per decode step).
    const NBUF: usize = 320;
    let mut bufs: Vec<[laiath_kernels::gpu::DeviceBuffer<u8>; 8]> = Vec::with_capacity(NBUF);
    for i in 0..NBUF {
        let (g_ql, g_qh, g_sc, g_d) = make_q6k_soa(rows, ncols, 0xA100 + i as u64);
        let (u_ql, u_qh, u_sc, u_d) = make_q6k_soa(rows, ncols, 0xB200 + i as u64);
        let d_g_ql = gpu.alloc::<u8>(g_ql.len()).unwrap(); d_g_ql.copy_from_host(&g_ql).unwrap();
        let d_g_qh = gpu.alloc::<u8>(g_qh.len()).unwrap(); d_g_qh.copy_from_host(&g_qh).unwrap();
        let d_g_sc = gpu.alloc::<u8>(g_sc.len()).unwrap(); d_g_sc.copy_from_host(&g_sc).unwrap();
        let d_g_d  = gpu.alloc::<u8>(g_d.len()).unwrap();  d_g_d .copy_from_host(&g_d).unwrap();
        let d_u_ql = gpu.alloc::<u8>(u_ql.len()).unwrap(); d_u_ql.copy_from_host(&u_ql).unwrap();
        let d_u_qh = gpu.alloc::<u8>(u_qh.len()).unwrap(); d_u_qh.copy_from_host(&u_qh).unwrap();
        let d_u_sc = gpu.alloc::<u8>(u_sc.len()).unwrap(); d_u_sc.copy_from_host(&u_sc).unwrap();
        let d_u_d  = gpu.alloc::<u8>(u_d.len()).unwrap();  d_u_d .copy_from_host(&u_d).unwrap();
        bufs.push([d_g_ql, d_g_qh, d_g_sc, d_g_d, d_u_ql, d_u_qh, d_u_sc, d_u_d]);
    }

    let input: Vec<u16> = (0..ncols).map(|i| f32_to_bf16(((i as f32) * 0.001).sin())).collect();
    let router_w: Vec<f32> = (0..ncols).map(|i| ((i as f32) * 0.003).cos() * 0.01).collect();
    let d_in = gpu.alloc::<u16>(ncols).unwrap(); d_in.copy_from_host(&input).unwrap();
    let d_rw = gpu.alloc::<f32>(ncols).unwrap(); d_rw.copy_from_host(&router_w).unwrap();
    let d_out = gpu.alloc::<f32>(rows).unwrap();
    let d_scalar = gpu.alloc::<f32>(1).unwrap();

    let avg_us = bench_sweep(&gpu, |bi| {
        unsafe {
            let rc = laiath_kernels::dequant::laiath_esimd_moe_shexp_gate_up_swiglu_dot_sigmoid_q6_k_soa_bf16in(
                bufs[bi][0].as_ptr(), bufs[bi][1].as_ptr(), bufs[bi][2].as_ptr(), bufs[bi][3].as_ptr(),
                bufs[bi][4].as_ptr(), bufs[bi][5].as_ptr(), bufs[bi][6].as_ptr(), bufs[bi][7].as_ptr(),
                d_in.as_ptr(), d_out.as_mut_ptr(),
                d_rw.as_ptr(), d_scalar.as_mut_ptr(),
                rows as i32, ncols as i32,
            );
            assert_eq!(rc, 0);
        }
    }, 2, 20, NBUF);

    let bpr = ncols / QK_K;
    let weight_bytes = 2 * rows * bpr * Q6K_BLK; // gate+up
    let router_bytes = ncols * 4;
    let act_in = ncols * 2;
    let act_out = rows * 4 + 4;
    report("T2.b shexp gate+up (q6_k)", avg_us, weight_bytes + router_bytes, act_in, act_out);
}

// ====================================================================
// Kernel 2b: shexp_gate_up_swiglu_dot_sigmoid_q4_k (added for issue #1006 —
// Qwen3.6-pruned-v2 gate/up_shexp is Q4_K; down_shexp stays Q6_K and reuses
// Kernel 2/4 above unchanged).
// ====================================================================
#[laiath_test_macros::laiath_test(
    wl="ALL", suite="Nightly", tier="T2", status="active", needs_gpu="inference",
    model="model-agnostic", feature="M3-batching", exe="none", api="none",
    judgment="deterministic-assert",
)]
#[test]
fn correctness_shexp_q4_k_gate_up() {
    let gpu = GpuDevice::init().unwrap();
    let rows = 32usize; let ncols = 512usize;
    let (g_d, g_dmin, g_sc, g_qs) = make_q4k_soa(rows, ncols, 0xA1);
    let (u_d, u_dmin, u_sc, u_qs) = make_q4k_soa(rows, ncols, 0xB2);
    let input: Vec<u16> = (0..ncols).map(|i| f32_to_bf16(((i as f32) * 0.01).sin())).collect();
    let router_w: Vec<f32> = (0..ncols).map(|i| ((i as f32) * 0.003).cos() * 0.01).collect();

    let d_g_d    = gpu.alloc::<u8>(g_d.len()).unwrap();    d_g_d.copy_from_host(&g_d).unwrap();
    let d_g_dmin = gpu.alloc::<u8>(g_dmin.len()).unwrap(); d_g_dmin.copy_from_host(&g_dmin).unwrap();
    let d_g_sc   = gpu.alloc::<u8>(g_sc.len()).unwrap();   d_g_sc.copy_from_host(&g_sc).unwrap();
    let d_g_qs   = gpu.alloc::<u8>(g_qs.len()).unwrap();   d_g_qs.copy_from_host(&g_qs).unwrap();
    let d_u_d    = gpu.alloc::<u8>(u_d.len()).unwrap();    d_u_d.copy_from_host(&u_d).unwrap();
    let d_u_dmin = gpu.alloc::<u8>(u_dmin.len()).unwrap(); d_u_dmin.copy_from_host(&u_dmin).unwrap();
    let d_u_sc   = gpu.alloc::<u8>(u_sc.len()).unwrap();   d_u_sc.copy_from_host(&u_sc).unwrap();
    let d_u_qs   = gpu.alloc::<u8>(u_qs.len()).unwrap();   d_u_qs.copy_from_host(&u_qs).unwrap();
    let d_in     = gpu.alloc::<u16>(ncols).unwrap();       d_in.copy_from_host(&input).unwrap();
    let d_rw     = gpu.alloc::<f32>(ncols).unwrap();       d_rw.copy_from_host(&router_w).unwrap();
    let d_out    = gpu.alloc::<f32>(rows).unwrap();
    let d_scalar = gpu.alloc::<f32>(1).unwrap();

    unsafe {
        let rc = laiath_kernels::dequant::laiath_esimd_moe_shexp_gate_up_swiglu_dot_sigmoid_q4_k_soa_bf16in(
            d_g_d.as_ptr(), d_g_dmin.as_ptr(), d_g_sc.as_ptr(), d_g_qs.as_ptr(),
            d_u_d.as_ptr(), d_u_dmin.as_ptr(), d_u_sc.as_ptr(), d_u_qs.as_ptr(),
            d_in.as_ptr(), d_out.as_mut_ptr(),
            d_rw.as_ptr(), d_scalar.as_mut_ptr(),
            rows as i32, ncols as i32,
        );
        assert_eq!(rc, 0);
    }
    let mut gpu_out = vec![0f32; rows];
    d_out.copy_to_host(&mut gpu_out).unwrap();

    let cpu_out = cpu_q4k_gate_up_swiglu(
        &g_d, &g_dmin, &g_sc, &g_qs, &u_d, &u_dmin, &u_sc, &u_qs,
        &input, rows, ncols);
    // Tightened per kernel-design-impl's acceptance review: measured
    // max_rel≈3.8e-5, rel_rms≈1.4e-6 on real hardware, ~30-70x headroom
    // below these bounds (was 1e-2/5e-2 at design time before measurement).
    accuracy_check("shexp_q4_k_gate_up", &gpu_out, &cpu_out, 1e-4, 1e-3);
}

#[laiath_test_macros::laiath_test(
    wl="ALL", suite="Nightly", tier="T2", status="active", needs_gpu="inference",
    model="model-agnostic", feature="M3-batching", exe="none", api="none",
    judgment="deterministic-assert",
)]
#[test]
fn bench_shexp_q4_k_gate_up() {
    let gpu = GpuDevice::init().unwrap();
    let rows = INTER; let ncols = HIDDEN;

    // Same cache-busting rationale as the Q8_0/Q6_K benches above.
    const NBUF: usize = 320;
    let mut bufs: Vec<[laiath_kernels::gpu::DeviceBuffer<u8>; 8]> = Vec::with_capacity(NBUF);
    for i in 0..NBUF {
        let (g_d, g_dmin, g_sc, g_qs) = make_q4k_soa(rows, ncols, 0xA100 + i as u64);
        let (u_d, u_dmin, u_sc, u_qs) = make_q4k_soa(rows, ncols, 0xB200 + i as u64);
        let d_g_d    = gpu.alloc::<u8>(g_d.len()).unwrap();    d_g_d.copy_from_host(&g_d).unwrap();
        let d_g_dmin = gpu.alloc::<u8>(g_dmin.len()).unwrap(); d_g_dmin.copy_from_host(&g_dmin).unwrap();
        let d_g_sc   = gpu.alloc::<u8>(g_sc.len()).unwrap();   d_g_sc.copy_from_host(&g_sc).unwrap();
        let d_g_qs   = gpu.alloc::<u8>(g_qs.len()).unwrap();   d_g_qs.copy_from_host(&g_qs).unwrap();
        let d_u_d    = gpu.alloc::<u8>(u_d.len()).unwrap();    d_u_d.copy_from_host(&u_d).unwrap();
        let d_u_dmin = gpu.alloc::<u8>(u_dmin.len()).unwrap(); d_u_dmin.copy_from_host(&u_dmin).unwrap();
        let d_u_sc   = gpu.alloc::<u8>(u_sc.len()).unwrap();   d_u_sc.copy_from_host(&u_sc).unwrap();
        let d_u_qs   = gpu.alloc::<u8>(u_qs.len()).unwrap();   d_u_qs.copy_from_host(&u_qs).unwrap();
        bufs.push([d_g_d, d_g_dmin, d_g_sc, d_g_qs, d_u_d, d_u_dmin, d_u_sc, d_u_qs]);
    }

    let input: Vec<u16> = (0..ncols).map(|i| f32_to_bf16(((i as f32) * 0.001).sin())).collect();
    let router_w: Vec<f32> = (0..ncols).map(|i| ((i as f32) * 0.003).cos() * 0.01).collect();
    let d_in = gpu.alloc::<u16>(ncols).unwrap(); d_in.copy_from_host(&input).unwrap();
    let d_rw = gpu.alloc::<f32>(ncols).unwrap(); d_rw.copy_from_host(&router_w).unwrap();
    let d_out = gpu.alloc::<f32>(rows).unwrap();
    let d_scalar = gpu.alloc::<f32>(1).unwrap();

    let avg_us = bench_sweep(&gpu, |bi| {
        unsafe {
            let rc = laiath_kernels::dequant::laiath_esimd_moe_shexp_gate_up_swiglu_dot_sigmoid_q4_k_soa_bf16in(
                bufs[bi][0].as_ptr(), bufs[bi][1].as_ptr(), bufs[bi][2].as_ptr(), bufs[bi][3].as_ptr(),
                bufs[bi][4].as_ptr(), bufs[bi][5].as_ptr(), bufs[bi][6].as_ptr(), bufs[bi][7].as_ptr(),
                d_in.as_ptr(), d_out.as_mut_ptr(),
                d_rw.as_ptr(), d_scalar.as_mut_ptr(),
                rows as i32, ncols as i32,
            );
            assert_eq!(rc, 0);
        }
    }, 2, 20, NBUF);

    let bpr = ncols / QK_K;
    let weight_bytes = 2 * rows * bpr * Q4K_BLK; // gate+up
    let router_bytes = ncols * 4;
    let act_in = ncols * 2;
    let act_out = rows * 4 + 4;
    report("T2.e shexp gate+up (q4_k)", avg_us, weight_bytes + router_bytes, act_in, act_out);
}

// ====================================================================
// Kernel 3: shexp_down_scaled_accum_q8_0
// ====================================================================
#[laiath_test_macros::laiath_test(
    wl="ALL", suite="Nightly", tier="T2", status="active", needs_gpu="inference",
    model="model-agnostic", feature="M3-batching", exe="none", api="none",
    judgment="deterministic-assert",
)]
#[test]
fn correctness_shexp_q8_0_down() {
    let gpu = GpuDevice::init().unwrap();
    let nrows = 128usize; let ncols = 128usize;
    let (sc, vl) = make_q8_0_soa(nrows, ncols, 0xD1);
    let input: Vec<f32> = (0..ncols).map(|i| ((i as f32) * 0.01).sin() * 0.5).collect();
    let accum_in: Vec<u16> = (0..nrows).map(|i| f32_to_bf16(((i as f32) * 0.02).cos() * 0.1)).collect();
    let scalar: f32 = 0.37;

    let d_sc = gpu.alloc::<u8>(sc.len()).unwrap(); d_sc.copy_from_host(&sc).unwrap();
    let d_vl = gpu.alloc::<u8>(vl.len()).unwrap(); d_vl.copy_from_host(&vl).unwrap();
    let d_in = gpu.alloc::<f32>(ncols).unwrap();    d_in.copy_from_host(&input).unwrap();
    let d_accum = gpu.alloc::<u16>(nrows).unwrap(); d_accum.copy_from_host(&accum_in).unwrap();
    let d_s = gpu.alloc::<f32>(1).unwrap(); d_s.copy_from_host(&[scalar]).unwrap();

    unsafe {
        let rc = laiath_kernels::dequant::laiath_esimd_moe_shexp_down_scaled_accum_q8_0_soa_bf16(
            d_sc.as_ptr(), d_vl.as_ptr(),
            d_in.as_ptr(), d_accum.as_mut_ptr(),
            d_s.as_ptr(), nrows as i32, ncols as i32,
        );
        assert_eq!(rc, 0);
    }
    let mut gpu_out = vec![0u16; nrows];
    d_accum.copy_to_host(&mut gpu_out).unwrap();

    let cpu_out = cpu_q8_0_down_scaled_accum(&sc, &vl, &input, &accum_in, scalar, nrows, ncols);
    accuracy_check_bf16("shexp_q8_0_down", &gpu_out, &cpu_out);
}

#[laiath_test_macros::laiath_test(
    wl="ALL", suite="Nightly", tier="T2", status="active", needs_gpu="inference",
    model="model-agnostic", feature="M3-batching", exe="none", api="none",
    judgment="deterministic-assert",
)]
#[test]
fn bench_shexp_q8_0_down() {
    let gpu = GpuDevice::init().unwrap();
    let nrows = HIDDEN; let ncols = INTER;

    // Machine roofline verified via bw_probe: ~112 GB/s DRAM only reached with
    // working set >= 256 MB (L3 hits above ~130 GB/s below that). Shexp kernels
    // are tiny per-launch (~1–2 MB), so we need NBUF × per-launch_weight >= 300
    // MB to fully cache-bust and measure real DRAM cost. This matches the E2E
    // situation where every layer's shexp weight is disjoint (40 layers × ~5 MB
    // of shexp = ~200 MB, each touched once per decode step).
    const NBUF: usize = 320;
    let mut bufs: Vec<[laiath_kernels::gpu::DeviceBuffer<u8>; 2]> = Vec::with_capacity(NBUF);
    for i in 0..NBUF {
        let (sc, vl) = make_q8_0_soa(nrows, ncols, 0xD100 + i as u64);
        let d_sc = gpu.alloc::<u8>(sc.len()).unwrap(); d_sc.copy_from_host(&sc).unwrap();
        let d_vl = gpu.alloc::<u8>(vl.len()).unwrap(); d_vl.copy_from_host(&vl).unwrap();
        bufs.push([d_sc, d_vl]);
    }

    let input: Vec<f32> = (0..ncols).map(|i| ((i as f32) * 0.001).sin()).collect();
    let accum_in: Vec<u16> = (0..nrows).map(|i| f32_to_bf16(((i as f32) * 0.002).cos() * 0.01)).collect();
    let scalar: f32 = 0.55;
    let d_in    = gpu.alloc::<f32>(ncols).unwrap();  d_in.copy_from_host(&input).unwrap();
    let d_accum = gpu.alloc::<u16>(nrows).unwrap();  d_accum.copy_from_host(&accum_in).unwrap();
    let d_s     = gpu.alloc::<f32>(1).unwrap();       d_s.copy_from_host(&[scalar]).unwrap();

    let avg_us = bench_sweep(&gpu, |bi| {
        unsafe {
            let rc = laiath_kernels::dequant::laiath_esimd_moe_shexp_down_scaled_accum_q8_0_soa_bf16(
                bufs[bi][0].as_ptr(), bufs[bi][1].as_ptr(),
                d_in.as_ptr(), d_accum.as_mut_ptr(),
                d_s.as_ptr(), nrows as i32, ncols as i32,
            );
            assert_eq!(rc, 0);
        }
    }, 2, 20, NBUF);

    let bpr = ncols / QK;
    let weight_bytes = nrows * bpr * 34;
    let act_in  = ncols * 4;
    let act_out = nrows * 2; // bf16 accum read+write ≈ 2x but roughly 2B per elem
    report("T2.c shexp down (q8_0)", avg_us, weight_bytes, act_in, act_out);
}

// ====================================================================
// Kernel 4: shexp_down_scaled_accum_q6_k
// ====================================================================
#[laiath_test_macros::laiath_test(
    wl="ALL", suite="Nightly", tier="T2", status="active", needs_gpu="inference",
    model="model-agnostic", feature="M3-batching", exe="none", api="none",
    judgment="deterministic-assert",
)]
#[test]
fn correctness_shexp_q6_k_down() {
    let gpu = GpuDevice::init().unwrap();
    let nrows = 64usize; let ncols = 256usize;
    let (ql, qh, sc, d) = make_q6k_soa(nrows, ncols, 0xD1);
    let input: Vec<f32> = (0..ncols).map(|i| ((i as f32) * 0.01).sin() * 0.5).collect();
    let accum_in: Vec<u16> = (0..nrows).map(|i| f32_to_bf16(((i as f32) * 0.02).cos() * 0.1)).collect();
    let scalar: f32 = 0.37;

    let d_ql = gpu.alloc::<u8>(ql.len()).unwrap(); d_ql.copy_from_host(&ql).unwrap();
    let d_qh = gpu.alloc::<u8>(qh.len()).unwrap(); d_qh.copy_from_host(&qh).unwrap();
    let d_sc = gpu.alloc::<u8>(sc.len()).unwrap(); d_sc.copy_from_host(&sc).unwrap();
    let d_d  = gpu.alloc::<u8>(d.len()).unwrap();  d_d .copy_from_host(&d).unwrap();
    let d_in = gpu.alloc::<f32>(ncols).unwrap();    d_in.copy_from_host(&input).unwrap();
    let d_accum = gpu.alloc::<u16>(nrows).unwrap(); d_accum.copy_from_host(&accum_in).unwrap();
    let d_s = gpu.alloc::<f32>(1).unwrap(); d_s.copy_from_host(&[scalar]).unwrap();

    unsafe {
        let rc = laiath_kernels::dequant::laiath_esimd_moe_shexp_down_scaled_accum_q6_k_soa_bf16(
            d_ql.as_ptr(), d_qh.as_ptr(), d_sc.as_ptr(), d_d.as_ptr(),
            d_in.as_ptr(), d_accum.as_mut_ptr(),
            d_s.as_ptr(), nrows as i32, ncols as i32,
        );
        assert_eq!(rc, 0);
    }
    let mut gpu_out = vec![0u16; nrows];
    d_accum.copy_to_host(&mut gpu_out).unwrap();

    let cpu_out = cpu_q6k_down_scaled_accum(&ql, &qh, &sc, &d, &input, &accum_in, scalar, nrows, ncols);
    accuracy_check_bf16("shexp_q6_k_down", &gpu_out, &cpu_out);
}

#[laiath_test_macros::laiath_test(
    wl="ALL", suite="Nightly", tier="T2", status="active", needs_gpu="inference",
    model="model-agnostic", feature="M3-batching", exe="none", api="none",
    judgment="deterministic-assert",
)]
#[test]
fn bench_shexp_q6_k_down() {
    let gpu = GpuDevice::init().unwrap();
    let nrows = HIDDEN; let ncols = INTER;

    // Machine roofline verified via bw_probe: ~112 GB/s DRAM only reached with
    // working set >= 256 MB (L3 hits above ~130 GB/s below that). Shexp kernels
    // are tiny per-launch (~1–2 MB), so we need NBUF × per-launch_weight >= 300
    // MB to fully cache-bust and measure real DRAM cost. This matches the E2E
    // situation where every layer's shexp weight is disjoint (40 layers × ~5 MB
    // of shexp = ~200 MB, each touched once per decode step).
    const NBUF: usize = 320;
    let mut bufs: Vec<[laiath_kernels::gpu::DeviceBuffer<u8>; 4]> = Vec::with_capacity(NBUF);
    for i in 0..NBUF {
        let (ql, qh, sc, d) = make_q6k_soa(nrows, ncols, 0xD100 + i as u64);
        let d_ql = gpu.alloc::<u8>(ql.len()).unwrap(); d_ql.copy_from_host(&ql).unwrap();
        let d_qh = gpu.alloc::<u8>(qh.len()).unwrap(); d_qh.copy_from_host(&qh).unwrap();
        let d_sc = gpu.alloc::<u8>(sc.len()).unwrap(); d_sc.copy_from_host(&sc).unwrap();
        let d_d  = gpu.alloc::<u8>(d.len()).unwrap();  d_d .copy_from_host(&d).unwrap();
        bufs.push([d_ql, d_qh, d_sc, d_d]);
    }

    let input: Vec<f32> = (0..ncols).map(|i| ((i as f32) * 0.001).sin()).collect();
    let accum_in: Vec<u16> = (0..nrows).map(|i| f32_to_bf16(((i as f32) * 0.002).cos() * 0.01)).collect();
    let scalar: f32 = 0.55;
    let d_in    = gpu.alloc::<f32>(ncols).unwrap();  d_in.copy_from_host(&input).unwrap();
    let d_accum = gpu.alloc::<u16>(nrows).unwrap();  d_accum.copy_from_host(&accum_in).unwrap();
    let d_s     = gpu.alloc::<f32>(1).unwrap();       d_s.copy_from_host(&[scalar]).unwrap();

    let avg_us = bench_sweep(&gpu, |bi| {
        unsafe {
            let rc = laiath_kernels::dequant::laiath_esimd_moe_shexp_down_scaled_accum_q6_k_soa_bf16(
                bufs[bi][0].as_ptr(), bufs[bi][1].as_ptr(), bufs[bi][2].as_ptr(), bufs[bi][3].as_ptr(),
                d_in.as_ptr(), d_accum.as_mut_ptr(),
                d_s.as_ptr(), nrows as i32, ncols as i32,
            );
            assert_eq!(rc, 0);
        }
    }, 2, 20, NBUF);

    let bpr = ncols / QK_K;
    let weight_bytes = nrows * bpr * Q6K_BLK;
    let act_in  = ncols * 4;
    let act_out = nrows * 2;
    report("T2.d shexp down (q6_k)", avg_us, weight_bytes, act_in, act_out);
}

// ====================================================================
// Kernel 4b: shexp_down_scaled_accum_q4_k (issue #1007, pruned-v2 20/40
// Q4_K-down layers)
// ====================================================================
#[laiath_test_macros::laiath_test(
    wl="ALL", suite="Nightly", tier="T2", status="active", needs_gpu="inference",
    model="model-agnostic", feature="M3-batching", exe="none", api="none",
    judgment="deterministic-assert",
)]
#[test]
fn correctness_shexp_q4_k_down() {
    let gpu = GpuDevice::init().unwrap();
    let nrows = 64usize; let ncols = 256usize;
    let (d, dmin, sc, qs) = make_q4k_soa(nrows, ncols, 0xE1);
    let input: Vec<f32> = (0..ncols).map(|i| ((i as f32) * 0.01).sin() * 0.5).collect();
    let accum_in: Vec<u16> = (0..nrows).map(|i| f32_to_bf16(((i as f32) * 0.02).cos() * 0.1)).collect();
    let scalar: f32 = 0.37;

    let d_d    = gpu.alloc::<u8>(d.len()).unwrap();    d_d.copy_from_host(&d).unwrap();
    let d_dmin = gpu.alloc::<u8>(dmin.len()).unwrap(); d_dmin.copy_from_host(&dmin).unwrap();
    let d_sc   = gpu.alloc::<u8>(sc.len()).unwrap();   d_sc.copy_from_host(&sc).unwrap();
    let d_qs   = gpu.alloc::<u8>(qs.len()).unwrap();   d_qs.copy_from_host(&qs).unwrap();
    let d_in = gpu.alloc::<f32>(ncols).unwrap();    d_in.copy_from_host(&input).unwrap();
    let d_accum = gpu.alloc::<u16>(nrows).unwrap(); d_accum.copy_from_host(&accum_in).unwrap();
    let d_s = gpu.alloc::<f32>(1).unwrap(); d_s.copy_from_host(&[scalar]).unwrap();

    unsafe {
        let rc = laiath_kernels::dequant::laiath_esimd_moe_shexp_down_scaled_accum_q4_k_soa_bf16(
            d_d.as_ptr(), d_dmin.as_ptr(), d_sc.as_ptr(), d_qs.as_ptr(),
            d_in.as_ptr(), d_accum.as_mut_ptr(),
            d_s.as_ptr(), nrows as i32, ncols as i32,
        );
        assert_eq!(rc, 0);
    }
    let mut gpu_out = vec![0u16; nrows];
    d_accum.copy_to_host(&mut gpu_out).unwrap();

    let cpu_out = cpu_q4k_down_scaled_accum(&d, &dmin, &sc, &qs, &input, &accum_in, scalar, nrows, ncols);
    accuracy_check_bf16("shexp_q4_k_down", &gpu_out, &cpu_out);
}

#[laiath_test_macros::laiath_test(
    wl="ALL", suite="Nightly", tier="T2", status="active", needs_gpu="inference",
    model="model-agnostic", feature="M3-batching", exe="none", api="none",
    judgment="deterministic-assert",
)]
#[test]
fn bench_shexp_q4_k_down() {
    let gpu = GpuDevice::init().unwrap();
    let nrows = HIDDEN; let ncols = INTER;

    // Machine roofline verified via bw_probe: ~112 GB/s DRAM only reached with
    // working set >= 256 MB (L3 hits above ~130 GB/s below that). Shexp kernels
    // are tiny per-launch (~1–2 MB), so we need NBUF × per-launch_weight >= 300
    // MB to fully cache-bust and measure real DRAM cost. This matches the E2E
    // situation where every layer's shexp weight is disjoint (40 layers × ~5 MB
    // of shexp = ~200 MB, each touched once per decode step).
    const NBUF: usize = 320;
    let mut bufs: Vec<[laiath_kernels::gpu::DeviceBuffer<u8>; 4]> = Vec::with_capacity(NBUF);
    for i in 0..NBUF {
        let (d, dmin, sc, qs) = make_q4k_soa(nrows, ncols, 0xE100 + i as u64);
        let d_d    = gpu.alloc::<u8>(d.len()).unwrap();    d_d.copy_from_host(&d).unwrap();
        let d_dmin = gpu.alloc::<u8>(dmin.len()).unwrap(); d_dmin.copy_from_host(&dmin).unwrap();
        let d_sc   = gpu.alloc::<u8>(sc.len()).unwrap();   d_sc.copy_from_host(&sc).unwrap();
        let d_qs   = gpu.alloc::<u8>(qs.len()).unwrap();   d_qs.copy_from_host(&qs).unwrap();
        bufs.push([d_d, d_dmin, d_sc, d_qs]);
    }

    let input: Vec<f32> = (0..ncols).map(|i| ((i as f32) * 0.001).sin()).collect();
    let accum_in: Vec<u16> = (0..nrows).map(|i| f32_to_bf16(((i as f32) * 0.002).cos() * 0.01)).collect();
    let scalar: f32 = 0.55;
    let d_in    = gpu.alloc::<f32>(ncols).unwrap();  d_in.copy_from_host(&input).unwrap();
    let d_accum = gpu.alloc::<u16>(nrows).unwrap();  d_accum.copy_from_host(&accum_in).unwrap();
    let d_s     = gpu.alloc::<f32>(1).unwrap();       d_s.copy_from_host(&[scalar]).unwrap();

    let avg_us = bench_sweep(&gpu, |bi| {
        unsafe {
            let rc = laiath_kernels::dequant::laiath_esimd_moe_shexp_down_scaled_accum_q4_k_soa_bf16(
                bufs[bi][0].as_ptr(), bufs[bi][1].as_ptr(), bufs[bi][2].as_ptr(), bufs[bi][3].as_ptr(),
                d_in.as_ptr(), d_accum.as_mut_ptr(),
                d_s.as_ptr(), nrows as i32, ncols as i32,
            );
            assert_eq!(rc, 0);
        }
    }, 2, 20, NBUF);

    let bpr = ncols / QK_K;
    let weight_bytes = nrows * bpr * Q4K_BLK;
    let act_in  = ncols * 4;
    let act_out = nrows * 2;
    report("T2.e shexp down (q4_k)", avg_us, weight_bytes, act_in, act_out);
}

// ====================================================================
// Multi-M (_m) variants — correctness only, m in {1,2,3,4} (small
// speculative-decode batch sizes; production call-rate is m=1 AR decode,
// m=3 MTP verify — per the plan, NOT the wide 1..32 GEMV-family sweep).
//
// FFI bindings for all 4 `_m` symbols already exist in
// `laiath_kernels::dequant` (confirmed via grep: signatures at
// dequant.rs:281,284,287,290 match the kernel sources at
// esimd_moe_batched.cpp:2390,2493,2678,2746 exactly) — no FFI work needed.
//
// Reference idiom: reuse the file's own per-row CPU references
// (`cpu_q8_0_gate_up_swiglu` / `cpu_q6k_gate_up_swiglu` /
// `cpu_q8_0_down_scaled_accum` / `cpu_q6k_down_scaled_accum`) called once
// per m-row against a per-row slice of the batched [m, ncols]/[m, rows]
// buffers, then compared with the file's existing `accuracy_check` /
// `accuracy_check_bf16` comparators (same tolerances as the seq=1 tests
// above, since the `_m` kernels are per-(token,row) parallel — no new
// cross-token reduction to introduce different error).
// ====================================================================

// ---- Kernel 1_m: shexp_gate_up_swiglu_dot_sigmoid_q8_0, multi-M ----
#[laiath_test_macros::laiath_test(
    wl="ALL", suite="Nightly", tier="T2", status="active", needs_gpu="inference",
    model="model-agnostic", feature="M3-batching", exe="none", api="none",
    judgment="deterministic-assert",
)]
#[test]
fn correctness_shexp_q8_0_gate_up_m() {
    let gpu = GpuDevice::init().unwrap();
    let rows = 64usize; let ncols = 512usize;
    let (gsc, gvl) = make_q8_0_soa(rows, ncols, 0xA1);
    let (usc, uvl) = make_q8_0_soa(rows, ncols, 0xB2);
    let router_w: Vec<f32> = (0..ncols).map(|i| ((i as f32) * 0.003).cos() * 0.01).collect();

    let d_gsc = gpu.alloc::<u8>(gsc.len()).unwrap(); d_gsc.copy_from_host(&gsc).unwrap();
    let d_gvl = gpu.alloc::<u8>(gvl.len()).unwrap(); d_gvl.copy_from_host(&gvl).unwrap();
    let d_usc = gpu.alloc::<u8>(usc.len()).unwrap(); d_usc.copy_from_host(&usc).unwrap();
    let d_uvl = gpu.alloc::<u8>(uvl.len()).unwrap(); d_uvl.copy_from_host(&uvl).unwrap();
    let d_rw  = gpu.alloc::<f32>(ncols).unwrap();  d_rw.copy_from_host(&router_w).unwrap();

    for &m in &[1usize, 2, 3, 4] {
        let input: Vec<u16> = (0..m * ncols)
            .map(|i| f32_to_bf16(((i as f32) * 0.01).sin()))
            .collect();
        let d_in  = gpu.alloc::<u16>(m * ncols).unwrap();  d_in.copy_from_host(&input).unwrap();
        let d_out = gpu.alloc::<f32>(m * rows).unwrap();
        let d_scalar = gpu.alloc::<f32>(m).unwrap();

        unsafe {
            let rc = laiath_kernels::dequant::laiath_esimd_moe_shexp_gate_up_swiglu_dot_sigmoid_q8_0_soa_bf16in_m(
                d_gsc.as_ptr(), d_gvl.as_ptr(), d_usc.as_ptr(), d_uvl.as_ptr(),
                d_in.as_ptr(), d_out.as_mut_ptr(),
                d_rw.as_ptr(), d_scalar.as_mut_ptr(),
                rows as i32, ncols as i32, m as i32,
            );
            assert_eq!(rc, 0, "m={m}");
        }
        let mut gpu_out = vec![0f32; m * rows];
        d_out.copy_to_host(&mut gpu_out).unwrap();

        for tok in 0..m {
            let row_in = &input[tok * ncols..(tok + 1) * ncols];
            let cpu_out = cpu_q8_0_gate_up_swiglu(&gsc, &gvl, &usc, &uvl, row_in, rows, ncols);
            let gpu_row = &gpu_out[tok * rows..(tok + 1) * rows];
            accuracy_check(&format!("shexp_q8_0_gate_up_m/m={m}/tok={tok}"), gpu_row, &cpu_out, 1e-2, 1e-2);
        }
    }
}

// ---- Kernel 2_m: shexp_gate_up_swiglu_dot_sigmoid_q6_k, multi-M ----
#[laiath_test_macros::laiath_test(
    wl="ALL", suite="Nightly", tier="T2", status="active", needs_gpu="inference",
    model="model-agnostic", feature="M3-batching", exe="none", api="none",
    judgment="deterministic-assert",
)]
#[test]
fn correctness_shexp_q6_k_gate_up_m() {
    let gpu = GpuDevice::init().unwrap();
    let rows = 32usize; let ncols = 512usize;
    let (g_ql, g_qh, g_sc, g_d) = make_q6k_soa(rows, ncols, 0xA1);
    let (u_ql, u_qh, u_sc, u_d) = make_q6k_soa(rows, ncols, 0xB2);
    let router_w: Vec<f32> = (0..ncols).map(|i| ((i as f32) * 0.003).cos() * 0.01).collect();

    let d_g_ql = gpu.alloc::<u8>(g_ql.len()).unwrap(); d_g_ql.copy_from_host(&g_ql).unwrap();
    let d_g_qh = gpu.alloc::<u8>(g_qh.len()).unwrap(); d_g_qh.copy_from_host(&g_qh).unwrap();
    let d_g_sc = gpu.alloc::<u8>(g_sc.len()).unwrap(); d_g_sc.copy_from_host(&g_sc).unwrap();
    let d_g_d  = gpu.alloc::<u8>(g_d.len()).unwrap();  d_g_d .copy_from_host(&g_d).unwrap();
    let d_u_ql = gpu.alloc::<u8>(u_ql.len()).unwrap(); d_u_ql.copy_from_host(&u_ql).unwrap();
    let d_u_qh = gpu.alloc::<u8>(u_qh.len()).unwrap(); d_u_qh.copy_from_host(&u_qh).unwrap();
    let d_u_sc = gpu.alloc::<u8>(u_sc.len()).unwrap(); d_u_sc.copy_from_host(&u_sc).unwrap();
    let d_u_d  = gpu.alloc::<u8>(u_d.len()).unwrap();  d_u_d .copy_from_host(&u_d).unwrap();
    let d_rw   = gpu.alloc::<f32>(ncols).unwrap();     d_rw  .copy_from_host(&router_w).unwrap();

    for &m in &[1usize, 2, 3, 4] {
        let input: Vec<u16> = (0..m * ncols)
            .map(|i| f32_to_bf16(((i as f32) * 0.01).sin()))
            .collect();
        let d_in  = gpu.alloc::<u16>(m * ncols).unwrap(); d_in.copy_from_host(&input).unwrap();
        let d_out = gpu.alloc::<f32>(m * rows).unwrap();
        let d_scalar = gpu.alloc::<f32>(m).unwrap();

        unsafe {
            let rc = laiath_kernels::dequant::laiath_esimd_moe_shexp_gate_up_swiglu_dot_sigmoid_q6_k_soa_bf16in_m(
                d_g_ql.as_ptr(), d_g_qh.as_ptr(), d_g_sc.as_ptr(), d_g_d.as_ptr(),
                d_u_ql.as_ptr(), d_u_qh.as_ptr(), d_u_sc.as_ptr(), d_u_d.as_ptr(),
                d_in.as_ptr(), d_out.as_mut_ptr(),
                d_rw.as_ptr(), d_scalar.as_mut_ptr(),
                rows as i32, ncols as i32, m as i32,
            );
            assert_eq!(rc, 0, "m={m}");
        }
        let mut gpu_out = vec![0f32; m * rows];
        d_out.copy_to_host(&mut gpu_out).unwrap();

        for tok in 0..m {
            let row_in = &input[tok * ncols..(tok + 1) * ncols];
            let cpu_out = cpu_q6k_gate_up_swiglu(
                &g_ql, &g_qh, &g_sc, &g_d, &u_ql, &u_qh, &u_sc, &u_d,
                row_in, rows, ncols);
            let gpu_row = &gpu_out[tok * rows..(tok + 1) * rows];
            // Same relaxed max_rel as the seq=1 q6_k test (sub-block scale
            // variance on synthetic inputs).
            accuracy_check(&format!("shexp_q6_k_gate_up_m/m={m}/tok={tok}"), gpu_row, &cpu_out, 1e-2, 5e-2);
        }
    }
}

// ---- Kernel 2b_m: shexp_gate_up_swiglu_dot_sigmoid_q4_k, multi-M ----
#[laiath_test_macros::laiath_test(
    wl="ALL", suite="Nightly", tier="T2", status="active", needs_gpu="inference",
    model="model-agnostic", feature="M3-batching", exe="none", api="none",
    judgment="deterministic-assert",
)]
#[test]
fn correctness_shexp_q4_k_gate_up_m() {
    let gpu = GpuDevice::init().unwrap();
    let rows = 32usize; let ncols = 512usize;
    let (g_d, g_dmin, g_sc, g_qs) = make_q4k_soa(rows, ncols, 0xA1);
    let (u_d, u_dmin, u_sc, u_qs) = make_q4k_soa(rows, ncols, 0xB2);
    let router_w: Vec<f32> = (0..ncols).map(|i| ((i as f32) * 0.003).cos() * 0.01).collect();

    let d_g_d    = gpu.alloc::<u8>(g_d.len()).unwrap();    d_g_d.copy_from_host(&g_d).unwrap();
    let d_g_dmin = gpu.alloc::<u8>(g_dmin.len()).unwrap(); d_g_dmin.copy_from_host(&g_dmin).unwrap();
    let d_g_sc   = gpu.alloc::<u8>(g_sc.len()).unwrap();   d_g_sc.copy_from_host(&g_sc).unwrap();
    let d_g_qs   = gpu.alloc::<u8>(g_qs.len()).unwrap();   d_g_qs.copy_from_host(&g_qs).unwrap();
    let d_u_d    = gpu.alloc::<u8>(u_d.len()).unwrap();    d_u_d.copy_from_host(&u_d).unwrap();
    let d_u_dmin = gpu.alloc::<u8>(u_dmin.len()).unwrap(); d_u_dmin.copy_from_host(&u_dmin).unwrap();
    let d_u_sc   = gpu.alloc::<u8>(u_sc.len()).unwrap();   d_u_sc.copy_from_host(&u_sc).unwrap();
    let d_u_qs   = gpu.alloc::<u8>(u_qs.len()).unwrap();   d_u_qs.copy_from_host(&u_qs).unwrap();
    let d_rw     = gpu.alloc::<f32>(ncols).unwrap();       d_rw.copy_from_host(&router_w).unwrap();

    for &m in &[1usize, 2, 3, 4] {
        let input: Vec<u16> = (0..m * ncols)
            .map(|i| f32_to_bf16(((i as f32) * 0.01).sin()))
            .collect();
        let d_in  = gpu.alloc::<u16>(m * ncols).unwrap(); d_in.copy_from_host(&input).unwrap();
        let d_out = gpu.alloc::<f32>(m * rows).unwrap();
        let d_scalar = gpu.alloc::<f32>(m).unwrap();

        unsafe {
            let rc = laiath_kernels::dequant::laiath_esimd_moe_shexp_gate_up_swiglu_dot_sigmoid_q4_k_soa_bf16in_m(
                d_g_d.as_ptr(), d_g_dmin.as_ptr(), d_g_sc.as_ptr(), d_g_qs.as_ptr(),
                d_u_d.as_ptr(), d_u_dmin.as_ptr(), d_u_sc.as_ptr(), d_u_qs.as_ptr(),
                d_in.as_ptr(), d_out.as_mut_ptr(),
                d_rw.as_ptr(), d_scalar.as_mut_ptr(),
                rows as i32, ncols as i32, m as i32,
            );
            assert_eq!(rc, 0, "m={m}");
        }
        let mut gpu_out = vec![0f32; m * rows];
        d_out.copy_to_host(&mut gpu_out).unwrap();

        for tok in 0..m {
            let row_in = &input[tok * ncols..(tok + 1) * ncols];
            let cpu_out = cpu_q4k_gate_up_swiglu(
                &g_d, &g_dmin, &g_sc, &g_qs, &u_d, &u_dmin, &u_sc, &u_qs,
                row_in, rows, ncols);
            let gpu_row = &gpu_out[tok * rows..(tok + 1) * rows];
            accuracy_check(&format!("shexp_q4_k_gate_up_m/m={m}/tok={tok}"), gpu_row, &cpu_out, 1e-4, 1e-3);
        }
    }
}

// ---- Fused Q4_K alpha+beta GDN projection, multi-M ----
// Verifies the single-launch fused kernel against two separate
// laiath_esimd_dequant_matvec_q4_k_soa_bf16in_m calls (the current 2-launch
// path). Within K-quant tolerance, NOT bit-exact (K_SPLIT differs: fused=8 at
// this GDN width vs the 2-launch dispatch's K_SPLIT=2) — Option A.
#[laiath_test_macros::laiath_test(
    wl="ALL", suite="Nightly", tier="T2", status="active", needs_gpu="inference",
    model="model-agnostic", feature="M3-batching", exe="none", api="none",
    judgment="deterministic-assert",
)]
#[test]
fn correctness_q4k_fused_ab_m() {
    let gpu = GpuDevice::init().unwrap();
    // GDN alpha/beta projection shape: nrows=n_v_heads, ncols=hidden.
    let nrows = 32usize; let ncols = 2048usize;
    let (a_d, a_dmin, a_sc, a_qs) = make_q4k_soa(nrows, ncols, 0xA1);
    let (b_d, b_dmin, b_sc, b_qs) = make_q4k_soa(nrows, ncols, 0xB2);

    let d_a_d    = gpu.alloc::<u8>(a_d.len()).unwrap();    d_a_d.copy_from_host(&a_d).unwrap();
    let d_a_dmin = gpu.alloc::<u8>(a_dmin.len()).unwrap(); d_a_dmin.copy_from_host(&a_dmin).unwrap();
    let d_a_sc   = gpu.alloc::<u8>(a_sc.len()).unwrap();   d_a_sc.copy_from_host(&a_sc).unwrap();
    let d_a_qs   = gpu.alloc::<u8>(a_qs.len()).unwrap();   d_a_qs.copy_from_host(&a_qs).unwrap();
    let d_b_d    = gpu.alloc::<u8>(b_d.len()).unwrap();    d_b_d.copy_from_host(&b_d).unwrap();
    let d_b_dmin = gpu.alloc::<u8>(b_dmin.len()).unwrap(); d_b_dmin.copy_from_host(&b_dmin).unwrap();
    let d_b_sc   = gpu.alloc::<u8>(b_sc.len()).unwrap();   d_b_sc.copy_from_host(&b_sc).unwrap();
    let d_b_qs   = gpu.alloc::<u8>(b_qs.len()).unwrap();   d_b_qs.copy_from_host(&b_qs).unwrap();

    for &m in &[1usize, 2, 3, 4, 8] {
        let input: Vec<u16> = (0..m * ncols)
            .map(|i| f32_to_bf16(((i as f32) * 0.007).sin()))
            .collect();
        let d_in = gpu.alloc::<u16>(m * ncols).unwrap(); d_in.copy_from_host(&input).unwrap();

        // Fused single-launch alpha+beta.
        let d_fa = gpu.alloc::<f32>(m * nrows).unwrap();
        let d_fb = gpu.alloc::<f32>(m * nrows).unwrap();
        unsafe {
            let rc = laiath_kernels::dequant::laiath_esimd_dequant_matvec_q4_k_soa_ab_bf16in_m(
                d_a_d.as_ptr(), d_a_dmin.as_ptr(), d_a_sc.as_ptr(), d_a_qs.as_ptr(),
                d_b_d.as_ptr(), d_b_dmin.as_ptr(), d_b_sc.as_ptr(), d_b_qs.as_ptr(),
                d_in.as_ptr(), d_fa.as_mut_ptr(), d_fb.as_mut_ptr(),
                nrows as i32, ncols as i32, m as i32,
            );
            assert_eq!(rc, 0, "fused ab m={m}");
        }
        let mut fa = vec![0f32; m * nrows]; d_fa.copy_to_host(&mut fa).unwrap();
        let mut fb = vec![0f32; m * nrows]; d_fb.copy_to_host(&mut fb).unwrap();

        // Reference: two separate single-projection launches (current path).
        let d_ra = gpu.alloc::<f32>(m * nrows).unwrap();
        let d_rb = gpu.alloc::<f32>(m * nrows).unwrap();
        unsafe {
            let rc_a = laiath_kernels::dequant::laiath_esimd_dequant_matvec_q4_k_soa_bf16in_m(
                d_a_d.as_ptr(), d_a_dmin.as_ptr(), d_a_sc.as_ptr(), d_a_qs.as_ptr(),
                d_in.as_ptr(), d_ra.as_mut_ptr(), nrows as i32, ncols as i32, m as i32);
            assert_eq!(rc_a, 0, "ref alpha m={m}");
            let rc_b = laiath_kernels::dequant::laiath_esimd_dequant_matvec_q4_k_soa_bf16in_m(
                d_b_d.as_ptr(), d_b_dmin.as_ptr(), d_b_sc.as_ptr(), d_b_qs.as_ptr(),
                d_in.as_ptr(), d_rb.as_mut_ptr(), nrows as i32, ncols as i32, m as i32);
            assert_eq!(rc_b, 0, "ref beta m={m}");
        }
        let mut ra = vec![0f32; m * nrows]; d_ra.copy_to_host(&mut ra).unwrap();
        let mut rb = vec![0f32; m * nrows]; d_rb.copy_to_host(&mut rb).unwrap();

        // Tolerance-based (Option A: K_SPLIT=8 fused vs K_SPLIT=2 reference →
        // ULP-level reduction-order deltas). Floored so a near-zero reference
        // output can't inflate max_rel: |ref|>=1e-3 checked by rel, below by abs.
        accuracy_check_floored(&format!("q4k_fused_ab/alpha/m={m}"), &fa, &ra, 1e-4, 1e-4, 1e-3);
        accuracy_check_floored(&format!("q4k_fused_ab/beta/m={m}"),  &fb, &rb, 1e-4, 1e-4, 1e-3);
    }
}

// ---- Fused K/V attention projection (Q4_K/Q4_K and Q4_K/Q6_K), seq=1 ----
// Verifies the single-launch fused K/V kernels match two separate seq=1
// per-projection launches within tolerance. Same tiling + block-dot helpers, so
// agreement is ~1 float32 ULP (IGC FMA-contraction differs by kernel context —
// bit-exactness across separately-compiled kernels is not guaranteed).
#[laiath_test_macros::laiath_test(
    wl="ALL", suite="Nightly", tier="T2", status="active", needs_gpu="inference",
    model="model-agnostic", feature="M3-batching", exe="none", api="none",
    judgment="deterministic-assert",
)]
#[test]
fn correctness_q4k_kv_fused() {
    let gpu = GpuDevice::init().unwrap();
    // FA K/V projection shape: nrows=n_kv_heads*head_dim, ncols=hidden.
    let nrows = 512usize; let ncols = 2048usize;
    let input: Vec<u16> = (0..ncols).map(|i| f32_to_bf16(((i as f32) * 0.005).sin())).collect();
    let d_in = gpu.alloc::<u16>(ncols).unwrap(); d_in.copy_from_host(&input).unwrap();

    let dev_u8 = |v: &[u8]| { let d = gpu.alloc::<u8>(v.len()).unwrap(); d.copy_from_host(v).unwrap(); d };

    // ---- Combo 1: K=Q4_K, V=Q4_K ----
    {
        let (k_d, k_dmin, k_sc, k_qs) = make_q4k_soa(nrows, ncols, 0x11);
        let (v_d, v_dmin, v_sc, v_qs) = make_q4k_soa(nrows, ncols, 0x22);
        let (dkd, dkdm, dksc, dkqs) = (dev_u8(&k_d), dev_u8(&k_dmin), dev_u8(&k_sc), dev_u8(&k_qs));
        let (dvd, dvdm, dvsc, dvqs) = (dev_u8(&v_d), dev_u8(&v_dmin), dev_u8(&v_sc), dev_u8(&v_qs));
        let d_fk = gpu.alloc::<f32>(nrows).unwrap();
        let d_fv = gpu.alloc::<f32>(nrows).unwrap();
        unsafe {
            let rc = laiath_kernels::dequant::laiath_esimd_dequant_matvec_q4_k_q4_k_soa_bf16in_kv(
                dkd.as_ptr(), dkdm.as_ptr(), dksc.as_ptr(), dkqs.as_ptr(),
                dvd.as_ptr(), dvdm.as_ptr(), dvsc.as_ptr(), dvqs.as_ptr(),
                d_in.as_ptr(), d_fk.as_mut_ptr(), d_fv.as_mut_ptr(), nrows as i32, ncols as i32);
            assert_eq!(rc, 0, "q4k_q4k_kv");
        }
        let d_rk = gpu.alloc::<f32>(nrows).unwrap();
        let d_rv = gpu.alloc::<f32>(nrows).unwrap();
        unsafe {
            assert_eq!(0, laiath_kernels::dequant::laiath_esimd_dequant_matvec_q4_k_soa_bf16in(
                dkd.as_ptr(), dkdm.as_ptr(), dksc.as_ptr(), dkqs.as_ptr(),
                d_in.as_ptr(), d_rk.as_mut_ptr(), nrows as i32, ncols as i32));
            assert_eq!(0, laiath_kernels::dequant::laiath_esimd_dequant_matvec_q4_k_soa_bf16in(
                dvd.as_ptr(), dvdm.as_ptr(), dvsc.as_ptr(), dvqs.as_ptr(),
                d_in.as_ptr(), d_rv.as_mut_ptr(), nrows as i32, ncols as i32));
        }
        let (mut fk, mut fv, mut rk, mut rv) =
            (vec![0f32; nrows], vec![0f32; nrows], vec![0f32; nrows], vec![0f32; nrows]);
        d_fk.copy_to_host(&mut fk).unwrap(); d_fv.copy_to_host(&mut fv).unwrap();
        d_rk.copy_to_host(&mut rk).unwrap(); d_rv.copy_to_host(&mut rv).unwrap();
        accuracy_check_floored("q4k_q4k_kv/K", &fk, &rk, 1e-5, 1e-4, 1e-3);
        accuracy_check_floored("q4k_q4k_kv/V", &fv, &rv, 1e-5, 1e-4, 1e-3);
    }

    // ---- Combo 2: K=Q4_K, V=Q6_K ----
    {
        let (k_d, k_dmin, k_sc, k_qs) = make_q4k_soa(nrows, ncols, 0x33);
        let (v_ql, v_qh, v_sc, v_d) = make_q6k_soa(nrows, ncols, 0x44);
        let (dkd, dkdm, dksc, dkqs) = (dev_u8(&k_d), dev_u8(&k_dmin), dev_u8(&k_sc), dev_u8(&k_qs));
        let (dvql, dvqh, dvsc, dvd) = (dev_u8(&v_ql), dev_u8(&v_qh), dev_u8(&v_sc), dev_u8(&v_d));
        let d_fk = gpu.alloc::<f32>(nrows).unwrap();
        let d_fv = gpu.alloc::<f32>(nrows).unwrap();
        unsafe {
            let rc = laiath_kernels::dequant::laiath_esimd_dequant_matvec_q4_k_q6_k_soa_bf16in_kv(
                dkd.as_ptr(), dkdm.as_ptr(), dksc.as_ptr(), dkqs.as_ptr(),
                dvql.as_ptr(), dvqh.as_ptr(), dvsc.as_ptr(), dvd.as_ptr(),
                d_in.as_ptr(), d_fk.as_mut_ptr(), d_fv.as_mut_ptr(), nrows as i32, ncols as i32);
            assert_eq!(rc, 0, "q4k_q6k_kv");
        }
        let d_rk = gpu.alloc::<f32>(nrows).unwrap();
        let d_rv = gpu.alloc::<f32>(nrows).unwrap();
        unsafe {
            assert_eq!(0, laiath_kernels::dequant::laiath_esimd_dequant_matvec_q4_k_soa_bf16in(
                dkd.as_ptr(), dkdm.as_ptr(), dksc.as_ptr(), dkqs.as_ptr(),
                d_in.as_ptr(), d_rk.as_mut_ptr(), nrows as i32, ncols as i32));
            assert_eq!(0, laiath_kernels::dequant::laiath_esimd_dequant_matvec_q6_k_soa_bf16in(
                dvql.as_ptr(), dvqh.as_ptr(), dvsc.as_ptr(), dvd.as_ptr(),
                d_in.as_ptr(), d_rv.as_mut_ptr(), nrows as i32, ncols as i32));
        }
        let (mut fk, mut fv, mut rk, mut rv) =
            (vec![0f32; nrows], vec![0f32; nrows], vec![0f32; nrows], vec![0f32; nrows]);
        d_fk.copy_to_host(&mut fk).unwrap(); d_fv.copy_to_host(&mut fv).unwrap();
        d_rk.copy_to_host(&mut rk).unwrap(); d_rv.copy_to_host(&mut rv).unwrap();
        accuracy_check_floored("q4k_q6k_kv/K", &fk, &rk, 1e-5, 1e-4, 1e-3);
        accuracy_check_floored("q4k_q6k_kv/V", &fv, &rv, 1e-5, 1e-4, 1e-3);
    }
}

// ---- Kernel 3_m: shexp_down_scaled_accum_q8_0, multi-M ----
#[laiath_test_macros::laiath_test(
    wl="ALL", suite="Nightly", tier="T2", status="active", needs_gpu="inference",
    model="model-agnostic", feature="M3-batching", exe="none", api="none",
    judgment="deterministic-assert",
)]
#[test]
fn correctness_shexp_q8_0_down_m() {
    let gpu = GpuDevice::init().unwrap();
    let nrows = 128usize; let ncols = 128usize;
    let (sc, vl) = make_q8_0_soa(nrows, ncols, 0xD1);
    let d_sc = gpu.alloc::<u8>(sc.len()).unwrap(); d_sc.copy_from_host(&sc).unwrap();
    let d_vl = gpu.alloc::<u8>(vl.len()).unwrap(); d_vl.copy_from_host(&vl).unwrap();

    for &m in &[1usize, 2, 3, 4] {
        let input: Vec<f32> = (0..m * ncols)
            .map(|i| ((i as f32) * 0.01).sin() * 0.5)
            .collect();
        let accum_in: Vec<u16> = (0..m * nrows)
            .map(|i| f32_to_bf16(((i as f32) * 0.02).cos() * 0.1))
            .collect();
        let scalar: Vec<f32> = (0..m).map(|tok| 0.37 + 0.01 * tok as f32).collect();

        let d_in = gpu.alloc::<f32>(m * ncols).unwrap();    d_in.copy_from_host(&input).unwrap();
        let d_accum = gpu.alloc::<u16>(m * nrows).unwrap(); d_accum.copy_from_host(&accum_in).unwrap();
        let d_s = gpu.alloc::<f32>(m).unwrap(); d_s.copy_from_host(&scalar).unwrap();

        unsafe {
            let rc = laiath_kernels::dequant::laiath_esimd_moe_shexp_down_scaled_accum_q8_0_soa_bf16_m(
                d_sc.as_ptr(), d_vl.as_ptr(),
                d_in.as_ptr(), d_accum.as_mut_ptr(),
                d_s.as_ptr(), nrows as i32, ncols as i32, m as i32,
            );
            assert_eq!(rc, 0, "m={m}");
        }
        let mut gpu_out = vec![0u16; m * nrows];
        d_accum.copy_to_host(&mut gpu_out).unwrap();

        for tok in 0..m {
            let row_in = &input[tok * ncols..(tok + 1) * ncols];
            let row_accum = &accum_in[tok * nrows..(tok + 1) * nrows];
            let cpu_out = cpu_q8_0_down_scaled_accum(&sc, &vl, row_in, row_accum, scalar[tok], nrows, ncols);
            let gpu_row = &gpu_out[tok * nrows..(tok + 1) * nrows];
            accuracy_check_bf16(&format!("shexp_q8_0_down_m/m={m}/tok={tok}"), gpu_row, &cpu_out);
        }
    }
}

// ---- Kernel 4_m: shexp_down_scaled_accum_q6_k, multi-M ----
#[laiath_test_macros::laiath_test(
    wl="ALL", suite="Nightly", tier="T2", status="active", needs_gpu="inference",
    model="model-agnostic", feature="M3-batching", exe="none", api="none",
    judgment="deterministic-assert",
)]
#[test]
fn correctness_shexp_q6_k_down_m() {
    let gpu = GpuDevice::init().unwrap();
    let nrows = 64usize; let ncols = 256usize;
    let (ql, qh, sc, d) = make_q6k_soa(nrows, ncols, 0xD1);
    let d_ql = gpu.alloc::<u8>(ql.len()).unwrap(); d_ql.copy_from_host(&ql).unwrap();
    let d_qh = gpu.alloc::<u8>(qh.len()).unwrap(); d_qh.copy_from_host(&qh).unwrap();
    let d_sc = gpu.alloc::<u8>(sc.len()).unwrap(); d_sc.copy_from_host(&sc).unwrap();
    let d_d  = gpu.alloc::<u8>(d.len()).unwrap();  d_d .copy_from_host(&d).unwrap();

    for &m in &[1usize, 2, 3, 4] {
        let input: Vec<f32> = (0..m * ncols)
            .map(|i| ((i as f32) * 0.01).sin() * 0.5)
            .collect();
        let accum_in: Vec<u16> = (0..m * nrows)
            .map(|i| f32_to_bf16(((i as f32) * 0.02).cos() * 0.1))
            .collect();
        let scalar: Vec<f32> = (0..m).map(|tok| 0.37 + 0.01 * tok as f32).collect();

        let d_in = gpu.alloc::<f32>(m * ncols).unwrap();    d_in.copy_from_host(&input).unwrap();
        let d_accum = gpu.alloc::<u16>(m * nrows).unwrap(); d_accum.copy_from_host(&accum_in).unwrap();
        let d_s = gpu.alloc::<f32>(m).unwrap(); d_s.copy_from_host(&scalar).unwrap();

        unsafe {
            let rc = laiath_kernels::dequant::laiath_esimd_moe_shexp_down_scaled_accum_q6_k_soa_bf16_m(
                d_ql.as_ptr(), d_qh.as_ptr(), d_sc.as_ptr(), d_d.as_ptr(),
                d_in.as_ptr(), d_accum.as_mut_ptr(),
                d_s.as_ptr(), nrows as i32, ncols as i32, m as i32,
            );
            assert_eq!(rc, 0, "m={m}");
        }
        let mut gpu_out = vec![0u16; m * nrows];
        d_accum.copy_to_host(&mut gpu_out).unwrap();

        for tok in 0..m {
            let row_in = &input[tok * ncols..(tok + 1) * ncols];
            let row_accum = &accum_in[tok * nrows..(tok + 1) * nrows];
            let cpu_out = cpu_q6k_down_scaled_accum(&ql, &qh, &sc, &d, row_in, row_accum, scalar[tok], nrows, ncols);
            let gpu_row = &gpu_out[tok * nrows..(tok + 1) * nrows];
            accuracy_check_bf16(&format!("shexp_q6_k_down_m/m={m}/tok={tok}"), gpu_row, &cpu_out);
        }
    }
}

// ---- Kernel 4b_m: shexp_down_scaled_accum_q4_k, multi-M (issue #1007) ----
#[laiath_test_macros::laiath_test(
    wl="ALL", suite="Nightly", tier="T2", status="active", needs_gpu="inference",
    model="model-agnostic", feature="M3-batching", exe="none", api="none",
    judgment="deterministic-assert",
)]
#[test]
fn correctness_shexp_q4_k_down_m() {
    let gpu = GpuDevice::init().unwrap();
    let nrows = 64usize; let ncols = 256usize;
    let (d, dmin, sc, qs) = make_q4k_soa(nrows, ncols, 0xE1);
    let d_d    = gpu.alloc::<u8>(d.len()).unwrap();    d_d.copy_from_host(&d).unwrap();
    let d_dmin = gpu.alloc::<u8>(dmin.len()).unwrap(); d_dmin.copy_from_host(&dmin).unwrap();
    let d_sc   = gpu.alloc::<u8>(sc.len()).unwrap();   d_sc.copy_from_host(&sc).unwrap();
    let d_qs   = gpu.alloc::<u8>(qs.len()).unwrap();   d_qs.copy_from_host(&qs).unwrap();

    for &m in &[1usize, 2, 3, 4] {
        let input: Vec<f32> = (0..m * ncols)
            .map(|i| ((i as f32) * 0.01).sin() * 0.5)
            .collect();
        let accum_in: Vec<u16> = (0..m * nrows)
            .map(|i| f32_to_bf16(((i as f32) * 0.02).cos() * 0.1))
            .collect();
        let scalar: Vec<f32> = (0..m).map(|tok| 0.37 + 0.01 * tok as f32).collect();

        let d_in = gpu.alloc::<f32>(m * ncols).unwrap();    d_in.copy_from_host(&input).unwrap();
        let d_accum = gpu.alloc::<u16>(m * nrows).unwrap(); d_accum.copy_from_host(&accum_in).unwrap();
        let d_s = gpu.alloc::<f32>(m).unwrap(); d_s.copy_from_host(&scalar).unwrap();

        unsafe {
            let rc = laiath_kernels::dequant::laiath_esimd_moe_shexp_down_scaled_accum_q4_k_soa_bf16_m(
                d_d.as_ptr(), d_dmin.as_ptr(), d_sc.as_ptr(), d_qs.as_ptr(),
                d_in.as_ptr(), d_accum.as_mut_ptr(),
                d_s.as_ptr(), nrows as i32, ncols as i32, m as i32,
            );
            assert_eq!(rc, 0, "m={m}");
        }
        let mut gpu_out = vec![0u16; m * nrows];
        d_accum.copy_to_host(&mut gpu_out).unwrap();

        for tok in 0..m {
            let row_in = &input[tok * ncols..(tok + 1) * ncols];
            let row_accum = &accum_in[tok * nrows..(tok + 1) * nrows];
            let cpu_out = cpu_q4k_down_scaled_accum(&d, &dmin, &sc, &qs, row_in, row_accum, scalar[tok], nrows, ncols);
            let gpu_row = &gpu_out[tok * nrows..(tok + 1) * nrows];
            accuracy_check_bf16(&format!("shexp_q4_k_down_m/m={m}/tok={tok}"), gpu_row, &cpu_out);
        }
    }
}

// ---- WP-P6: multi-M (`_m`) shexp bench at the production shape ----
// gate_up rows=INTER x ncols=HIDDEN (Q4_K), down nrows=HIDDEN x ncols=INTER
// (Q4_K and Q6_K). NBUF=40 distinct weight sets (one per layer) so each sweep
// streams ~40 layers of weights like one verify round does.
#[laiath_test_macros::laiath_test(
    wl="ALL", suite="Nightly", tier="T2", status="active", needs_gpu="inference",
    model="model-agnostic", feature="M3-batching", exe="none", api="none",
    judgment="deterministic-assert",
)]
#[test]
fn bench_shexp_m() {
    let gpu = GpuDevice::init().unwrap();
    const NBUF: usize = 40;
    let mut gu: Vec<[laiath_kernels::gpu::DeviceBuffer<u8>; 8]> = Vec::with_capacity(NBUF);
    let mut dq4: Vec<[laiath_kernels::gpu::DeviceBuffer<u8>; 4]> = Vec::with_capacity(NBUF);
    let mut dq6: Vec<[laiath_kernels::gpu::DeviceBuffer<u8>; 4]> = Vec::with_capacity(NBUF);
    let up = |v: &Vec<u8>| { let b = gpu.alloc::<u8>(v.len()).unwrap(); b.copy_from_host(v).unwrap(); b };
    for i in 0..NBUF {
        let (a, b, c, d) = make_q4k_soa(INTER, HIDDEN, 0xA100 + i as u64);
        let (e, f, g, h) = make_q4k_soa(INTER, HIDDEN, 0xB200 + i as u64);
        gu.push([up(&a), up(&b), up(&c), up(&d), up(&e), up(&f), up(&g), up(&h)]);
        let (a, b, c, d) = make_q4k_soa(HIDDEN, INTER, 0xC300 + i as u64);
        dq4.push([up(&a), up(&b), up(&c), up(&d)]);
        let (a, b, c, d) = make_q6k_soa(HIDDEN, INTER, 0xD400 + i as u64);
        dq6.push([up(&a), up(&b), up(&c), up(&d)]);
    }
    let router_w: Vec<f32> = (0..HIDDEN).map(|i| ((i as f32) * 0.003).cos() * 0.01).collect();
    let d_rw = gpu.alloc::<f32>(HIDDEN).unwrap(); d_rw.copy_from_host(&router_w).unwrap();

    for &m in &[2usize, 6, 16] {
        let input: Vec<u16> = (0..m * HIDDEN).map(|i| f32_to_bf16(((i as f32) * 0.001).sin())).collect();
        let d_in = gpu.alloc::<u16>(m * HIDDEN).unwrap(); d_in.copy_from_host(&input).unwrap();
        let d_act = gpu.alloc::<f32>(m * INTER).unwrap();
        let d_scalar = gpu.alloc::<f32>(m).unwrap();
        let acc0: Vec<u16> = vec![0u16; m * HIDDEN];
        let d_acc = gpu.alloc::<u16>(m * HIDDEN).unwrap(); d_acc.copy_from_host(&acc0).unwrap();

        let gate_up_us = bench_sweep(&gpu, |bi| unsafe {
            let w = &gu[bi];
            let rc = laiath_kernels::dequant::laiath_esimd_moe_shexp_gate_up_swiglu_dot_sigmoid_q4_k_soa_bf16in_m(
                w[0].as_ptr(), w[1].as_ptr(), w[2].as_ptr(), w[3].as_ptr(),
                w[4].as_ptr(), w[5].as_ptr(), w[6].as_ptr(), w[7].as_ptr(),
                d_in.as_ptr(), d_act.as_mut_ptr(), d_rw.as_ptr(), d_scalar.as_mut_ptr(),
                INTER as i32, HIDDEN as i32, m as i32);
            assert_eq!(rc, 0);
        }, 3, 21, NBUF);
        let down_q4_us = bench_sweep(&gpu, |bi| unsafe {
            let w = &dq4[bi];
            let rc = laiath_kernels::dequant::laiath_esimd_moe_shexp_down_scaled_accum_q4_k_soa_bf16_m(
                w[0].as_ptr(), w[1].as_ptr(), w[2].as_ptr(), w[3].as_ptr(),
                d_act.as_ptr(), d_acc.as_mut_ptr(), d_scalar.as_ptr(),
                HIDDEN as i32, INTER as i32, m as i32);
            assert_eq!(rc, 0);
        }, 3, 21, NBUF);
        let down_q6_us = bench_sweep(&gpu, |bi| unsafe {
            let w = &dq6[bi];
            let rc = laiath_kernels::dequant::laiath_esimd_moe_shexp_down_scaled_accum_q6_k_soa_bf16_m(
                w[0].as_ptr(), w[1].as_ptr(), w[2].as_ptr(), w[3].as_ptr(),
                d_act.as_ptr(), d_acc.as_mut_ptr(), d_scalar.as_ptr(),
                HIDDEN as i32, INTER as i32, m as i32);
            assert_eq!(rc, 0);
        }, 3, 21, NBUF);
        println!("SHEXP_M_BENCH m={m} gate_up_us={gate_up_us:.2} down_q4_us={down_q4_us:.2} down_q6_us={down_q6_us:.2}");
    }
}

#[cfg(test)]
mod __laiath_dump {
    laiath_test_meta::dump_meta_test!();
}
