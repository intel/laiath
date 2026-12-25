// Copyright (C) 2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0

// Seed-only onednn_moe_expert_fixture
//
// This fixture stores only a seed and shape constants. All test data (weights,
// activations) is regenerated from the seed at test time using the deterministic
// Lcg. CPU reference outputs are computed at test time for comparison against
// the oneDNN GPU path.
//
// Rationale for seed-only: storing full pre-computed expected outputs (5 quant
// formats x 4 token counts x up to 512x704 elements each) exceeds 100 MB of
// hex const arrays. The seed-only approach is consistent with the SDP fixture
// (prefill_dpas_hd256_fixture.rs) and all existing per-test CPU references
// (shexp_fused_harness.rs, q4k_dpas_ws_strided_fused_ult.rs, etc.).
//
// Generator (single-run convenience, not checked-in):
//   tests/fixtures/generate_onednn_moe_fixture.py
// Run: python generate_onednn_moe_fixture.py
// (generates ~120 MB of hex arrays -- too large to check in, kept for
//  offline verification.)

// ---------- Seed and shapes ----------
pub const FIXTURE_SEED: u64 = 0x1D1E_1C1F_0D0E_0C0F;
pub const N_GATE_UP: usize = 704;
pub const K_GATE_UP: usize = 2816;
pub const N_DOWN: usize = 2816;
pub const K_DOWN: usize = 704;
pub const TOKEN_COUNTS: [usize; 4] = [32, 73, 128, 512];

// Block sizes
pub const QK_K: usize = 256;   // Q4_K, Q5_K, Q6_K
pub const QK8_0: usize = 32;
pub const QK5_1: usize = 32;
pub const QK4_0: usize = 32;

// ---------- Deterministic LCG (shexp / q4k style) ----------
pub fn lcg(seed: &mut u64) -> u64 {
    *seed = seed.wrapping_mul(2862933555777941757).wrapping_add(3037000493);
    *seed
}

// ---------- Float helpers ----------
pub fn f16_to_f32(bits: u16) -> f32 { half::f16::from_bits(bits).to_f32() }
pub fn f32_to_bf16(x: f32) -> u16 { half::bf16::from_f32(x).to_bits() }
pub fn bf16_to_f32(bits: u16) -> f32 { half::bf16::from_bits(bits).to_f32() }

// ---------- Activation generator ----------
pub fn generate_activations(seed_base: u64, nt: usize, k: usize) -> Vec<u16> {
    let mut s = seed_base;
    let mut act = Vec::with_capacity(nt * k);
    for _ in 0..nt * k {
        let u = (lcg(&mut s) as f64) / (u64::MAX as f64);
        let x = (u - 0.5) * 1.0; // uniform [-0.5, 0.5]
        act.push(f32_to_bf16(x as f32));
    }
    act
}

// ---------- Weight SOA builders ----------

/// Q4_K SOA: (d, dmin, sc, qs) per super-block (256 elts).
pub fn make_q4k_soa(nrows: usize, ncols: usize, seed_base: u64)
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
        let dv  = 0.001_f32 + (lcg(&mut s) as u32 as f32) / (u32::MAX as f32) * 0.002;
        let dmv = 0.0005_f32 + (lcg(&mut s) as u32 as f32) / (u32::MAX as f32) * 0.001;
        d   .extend_from_slice(&half::f16::from_f32(dv).to_bits().to_le_bytes());
        dmin.extend_from_slice(&half::f16::from_f32(dmv).to_bits().to_le_bytes());
        for _ in 0..12  { sc.push((lcg(&mut s) >> 33) as u8); }
        for _ in 0..128 { qs.push((lcg(&mut s) >> 33) as u8); }
    }
    (d, dmin, sc, qs)
}

/// Q5_K SOA: (d, dmin, sc, qh, qs) per super-block (256 elts).
pub fn make_q5k_soa(nrows: usize, ncols: usize, seed_base: u64)
    -> (Vec<u8>, Vec<u8>, Vec<u8>, Vec<u8>, Vec<u8>)
{
    let bpr = ncols / QK_K;
    let n_blk = nrows * bpr;
    let mut d    = Vec::with_capacity(n_blk * 2);
    let mut dmin = Vec::with_capacity(n_blk * 2);
    let mut sc   = Vec::with_capacity(n_blk * 12);
    let mut qh   = Vec::with_capacity(n_blk * 32);
    let mut qs   = Vec::with_capacity(n_blk * 128);
    let mut s = seed_base;
    for _ in 0..n_blk {
        let dv  = 0.001_f32 + (lcg(&mut s) as u32 as f32) / (u32::MAX as f32) * 0.002;
        let dmv = 0.0005_f32 + (lcg(&mut s) as u32 as f32) / (u32::MAX as f32) * 0.001;
        d   .extend_from_slice(&half::f16::from_f32(dv).to_bits().to_le_bytes());
        dmin.extend_from_slice(&half::f16::from_f32(dmv).to_bits().to_le_bytes());
        for _ in 0..12  { sc.push((lcg(&mut s) >> 33) as u8); }
        for _ in 0..32  { qh.push((lcg(&mut s) >> 33) as u8); }
        for _ in 0..128 { qs.push((lcg(&mut s) >> 33) as u8); }
    }
    (d, dmin, sc, qh, qs)
}

/// Q5_1 SOA: (d_fp16, m_fp16, qh, qs) -- block size 32.
pub fn make_q5_1_soa(nrows: usize, ncols: usize, seed_base: u64)
    -> (Vec<u8>, Vec<u8>, Vec<u8>, Vec<u8>)
{
    let bpr = ncols / QK5_1;
    let n_blk = nrows * bpr;
    let mut d  = Vec::with_capacity(n_blk * 2);
    let mut m  = Vec::with_capacity(n_blk * 2);
    let mut qh = Vec::with_capacity(n_blk * 4);
    let mut qs = Vec::with_capacity(n_blk * 16);
    let mut s = seed_base;
    for _ in 0..n_blk {
        let dv = 0.001f32 + (lcg(&mut s) as u32 as f32) / (u32::MAX as f32) * 0.05;
        let mv = -0.05f32 + (lcg(&mut s) as u32 as f32) / (u32::MAX as f32) * 0.10;
        d .extend_from_slice(&half::f16::from_f32(dv).to_bits().to_le_bytes());
        m .extend_from_slice(&half::f16::from_f32(mv).to_bits().to_le_bytes());
        for _ in 0..4  { qh.push((lcg(&mut s) >> 33) as u8); }
        for _ in 0..16 { qs.push((lcg(&mut s) >> 33) as u8); }
    }
    (d, m, qh, qs)
}

/// Q6_K SOA: (ql, qh, scales_i8_bytes, d_fp16_bytes).
pub fn make_q6k_soa(nrows: usize, ncols: usize, seed_base: u64)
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
        for _ in 0..16  { sc.push((lcg(&mut s) >> 24) as u8); }
        let dv = 0.001_f32 + (lcg(&mut s) as u32 as f32) / (u32::MAX as f32) * 0.002;
        d.extend_from_slice(&half::f16::from_f32(dv).to_bits().to_le_bytes());
    }
    (ql, qh, sc, d)
}

/// Q8_0 SOA: (scales_fp16_bytes, values_i8_bytes).
pub fn make_q8_0_soa(nrows: usize, ncols: usize, seed_base: u64) -> (Vec<u8>, Vec<u8>) {
    let bpr = ncols / QK8_0;
    let n_blk = nrows * bpr;
    let mut scales = Vec::with_capacity(n_blk * 2);
    let mut values = Vec::with_capacity(n_blk * QK8_0);
    let mut s = seed_base;
    for _ in 0..n_blk {
        let d = 0.01_f32 + (lcg(&mut s) as u32 as f32) / (u32::MAX as f32) * 0.01;
        scales.extend_from_slice(&half::f16::from_f32(d).to_bits().to_le_bytes());
        for _ in 0..QK8_0 { values.push((lcg(&mut s) >> 24) as u8); }
    }
    (scales, values)
}

/// Q4_0 SOA: (scales_fp16_bytes, qs_nibble_bytes).
pub fn make_q4_0_soa(nrows: usize, ncols: usize, seed_base: u64) -> (Vec<u8>, Vec<u8>) {
    let bpr = ncols / QK4_0;
    let n_blk = nrows * bpr;
    let mut scales = Vec::with_capacity(n_blk * 2);
    let mut qs = Vec::with_capacity(n_blk * (QK4_0 / 2));
    let mut s = seed_base;
    for _ in 0..n_blk {
        let d = 0.01_f32 + (lcg(&mut s) as u32 as f32) / (u32::MAX as f32) * 0.01;
        scales.extend_from_slice(&half::f16::from_f32(d).to_bits().to_le_bytes());
        for _ in 0..(QK4_0 / 2) { qs.push((lcg(&mut s) >> 24) as u8); }
    }
    (scales, qs)
}

// ---------- Scale decode ----------
/// Decode 6-bit packed scales/mins (Q4_K/Q5_K/Q6_K).
pub fn decode_q4k_scales(scales: &[u8]) -> ([f32; 8], [f32; 8]) {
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

// ---------- CPU reference (dequant + matmul) ----------

/// Q4_K CPU GEMM reference.
pub fn cpu_q4k_gemm_ref(
    d: &[u8], dmin: &[u8], sc_b: &[u8], qs: &[u8],
    input_bf16: &[u16], m: usize, n: usize, k: usize,
) -> Vec<f32> {
    let bpr = k / QK_K;
    let input: Vec<f32> = input_bf16.iter().map(|&b| bf16_to_f32(b)).collect();
    let mut out = vec![0f32; m * n];
    for row in 0..n {
        for b in 0..bpr {
            let blk = row * bpr + b;
            let dv = f16_to_f32(u16::from_le_bytes([d[blk * 2], d[blk * 2 + 1]]));
            let dmv = f16_to_f32(u16::from_le_bytes([dmin[blk * 2], dmin[blk * 2 + 1]]));
            let (s, mn) = decode_q4k_scales(&sc_b[blk * 12..blk * 12 + 12]);
            let qs_p = &qs[blk * 128..blk * 128 + 128];
            let col = b * QK_K;
            for chunk in 0..4usize {
                let is_lo = 2 * chunk;
                let is_hi = 2 * chunk + 1;
                let dsl = dv * s[is_lo]; let dml = dmv * mn[is_lo];
                let dsh = dv * s[is_hi]; let dmh = dmv * mn[is_hi];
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

/// Q5_K CPU GEMM reference.
pub fn cpu_q5k_gemm_ref(
    d: &[u8], dmin: &[u8], sc_b: &[u8], qh: &[u8], qs: &[u8],
    input_bf16: &[u16], m: usize, n: usize, k: usize,
) -> Vec<f32> {
    let bpr = k / QK_K;
    let input: Vec<f32> = input_bf16.iter().map(|&b| bf16_to_f32(b)).collect();
    let mut out = vec![0f32; m * n];
    for row in 0..n {
        for b in 0..bpr {
            let blk = row * bpr + b;
            let dv   = f16_to_f32(u16::from_le_bytes([d   [blk * 2], d   [blk * 2 + 1]]));
            let dmv  = f16_to_f32(u16::from_le_bytes([dmin[blk * 2], dmin[blk * 2 + 1]]));
            let (s, mn) = decode_q4k_scales(&sc_b[blk * 12..blk * 12 + 12]);
            let qh_p = &qh[blk * 32..blk * 32 + 32];
            let qs_p = &qs[blk * 128..blk * 128 + 128];
            let col = b * QK_K;
            for chunk in 0..4usize {
                let is_lo = 2 * chunk;
                let is_hi = 2 * chunk + 1;
                let d_sc_lo = dv * s[is_lo]; let d_mn_lo = dmv * mn[is_lo];
                let d_sc_hi = dv * s[is_hi]; let d_mn_hi = dmv * mn[is_hi];
                for l in 0..32 {
                    let byte = qs_p[chunk * 32 + l];
                    let lo_q = (byte & 0x0F) as i32;
                    let hi_q = ((byte >> 4) & 0x0F) as i32;
                    let qhc = qh_p[l] as i32;
                    let qh_lo = (qhc >> (chunk * 2)) & 0x01;
                    let qh_hi = (qhc >> (chunk * 2 + 1)) & 0x01;
                    let lo_v = (lo_q + qh_lo * 16) as f32;
                    let hi_v = (hi_q + qh_hi * 16) as f32;
                    for mrow in 0..m {
                        out[mrow * n + row] += (lo_v * d_sc_lo - d_mn_lo) * input[mrow * k + col + is_lo * 32 + l];
                        out[mrow * n + row] += (hi_v * d_sc_hi - d_mn_hi) * input[mrow * k + col + is_hi * 32 + l];
                    }
                }
            }
        }
    }
    out
}

/// Q5_1 CPU GEMM reference (down shape).
pub fn cpu_q5_1_gemm_ref(
    d: &[u8], m_f: &[u8], qh: &[u8], qs: &[u8],
    input_bf16: &[u16], mrows: usize, n: usize, k: usize,
) -> Vec<f32> {
    let bpr = k / QK5_1;
    let input: Vec<f32> = input_bf16.iter().map(|&b| bf16_to_f32(b)).collect();
    let mut out = vec![0f32; mrows * n];
    for row in 0..n {
        for b in 0..bpr {
            let blk = row * bpr + b;
            let dv = f16_to_f32(u16::from_le_bytes([d[blk * 2], d[blk * 2 + 1]]));
            let mv = f16_to_f32(u16::from_le_bytes([m_f[blk * 2], m_f[blk * 2 + 1]]));
            let qh_p = &qh[blk * 4..blk * 4 + 4];
            let qs_p = &qs[blk * 16..blk * 16 + 16];
            let qh_u32 = u32::from_le_bytes([qh_p[0], qh_p[1], qh_p[2], qh_p[3]]);
            let col = b * QK5_1;
            for j in 0..16usize {
                let lo_n = (qs_p[j] & 0x0F) as i32;
                let hi_n = ((qs_p[j] >> 4) & 0x0F) as i32;
                let lo_bit = ((qh_u32 >> j) & 0x01) as i32;
                let hi_bit = ((qh_u32 >> (j + 16)) & 0x01) as i32;
                let q5_lo = (lo_n | (lo_bit << 4)) as f32;
                let q5_hi = (hi_n | (hi_bit << 4)) as f32;
                let w_lo = q5_lo * dv + mv;
                let w_hi = q5_hi * dv + mv;
                for mrow in 0..mrows {
                    out[mrow * n + row] += w_lo * input[mrow * k + col + j];
                    out[mrow * n + row] += w_hi * input[mrow * k + col + j + 16];
                }
            }
        }
    }
    out
}

/// Q6_K dequant for one 256-weight block.
pub fn cpu_q6k_dequant_block(ql: &[u8], qh: &[u8], sc: &[u8], d: f32) -> [f32; 256] {
    let mut out = [0f32; 256];
    for chunk in 0..2usize {
        let ql_base = &ql[chunk * 64..chunk * 64 + 64];
        let qh_slice = &qh[chunk * 32..chunk * 32 + 32];
        let sc_base = chunk * 8;
        for l in 0..32 {
            let qll = ql_base[l]      as u32;
            let qlh = ql_base[32 + l] as u32;
            let qhc = qh_slice[l]     as u32;
            let iq1 = ((qll & 0x0F) | ((qhc & 0x03) << 4)) as i32 - 32;
            let iq2 = ((qlh & 0x0F) | (((qhc >> 2) & 0x03) << 4)) as i32 - 32;
            let iq3 = (((qll >> 4) & 0x0F) | (((qhc >> 4) & 0x03) << 4)) as i32 - 32;
            let iq4 = (((qlh >> 4) & 0x0F) | (((qhc >> 6) & 0x03) << 4)) as i32 - 32;
            let s8 = |v: u8| -> f32 { (if v > 127 { v as i32 - 256 } else { v as i32 }) as f32 };
            let s_fq1_lo = d * s8(sc[sc_base + 0]);
            let s_fq1_hi = d * s8(sc[sc_base + 1]);
            let s_fq2_lo = d * s8(sc[sc_base + 2]);
            let s_fq2_hi = d * s8(sc[sc_base + 3]);
            let s_fq3_lo = d * s8(sc[sc_base + 4]);
            let s_fq3_hi = d * s8(sc[sc_base + 5]);
            let s_fq4_lo = d * s8(sc[sc_base + 6]);
            let s_fq4_hi = d * s8(sc[sc_base + 7]);
            let s_iq1 = if l < 16 { s_fq1_lo } else { s_fq1_hi };
            let s_iq2 = if l < 16 { s_fq2_lo } else { s_fq2_hi };
            let s_iq3 = if l < 16 { s_fq3_lo } else { s_fq3_hi };
            let s_iq4 = if l < 16 { s_fq4_lo } else { s_fq4_hi };
            let base = chunk * 128;
            out[base +  0 + l] = (iq1 as f32) * s_iq1;
            out[base + 32 + l] = (iq2 as f32) * s_iq2;
            out[base + 64 + l] = (iq3 as f32) * s_iq3;
            out[base + 96 + l] = (iq4 as f32) * s_iq4;
        }
    }
    out
}

/// Q6_K CPU GEMM reference.
pub fn cpu_q6k_gemm_ref(
    ql: &[u8], qh: &[u8], sc: &[u8], d: &[u8],
    input_bf16: &[u16], m: usize, n: usize, k: usize,
) -> Vec<f32> {
    let bpr = k / QK_K;
    let input: Vec<f32> = input_bf16.iter().map(|&b| bf16_to_f32(b)).collect();
    let mut out = vec![0f32; m * n];
    for row in 0..n {
        for b in 0..bpr {
            let blk = row * bpr + b;
            let dv = f16_to_f32(u16::from_le_bytes([d[blk * 2], d[blk * 2 + 1]]));
            let w = cpu_q6k_dequant_block(
                &ql[blk * 128..blk * 128 + 128],
                &qh[blk * 64..blk * 64 + 64],
                &sc[blk * 16..blk * 16 + 16], dv);
            let col = b * QK_K;
            for l in 0..QK_K {
                for mrow in 0..m {
                    out[mrow * n + row] += w[l] * input[mrow * k + col + l];
                }
            }
        }
    }
    out
}

/// Q8_0 CPU GEMM reference.
pub fn cpu_q8_0_gemm_ref(
    scales: &[u8], values: &[u8],
    input_bf16: &[u16], m: usize, n: usize, k: usize,
) -> Vec<f32> {
    let bpr = k / QK8_0;
    let input: Vec<f32> = input_bf16.iter().map(|&b| bf16_to_f32(b)).collect();
    let mut out = vec![0f32; m * n];
    for row in 0..n {
        for b in 0..bpr {
            let col = b * QK8_0;
            let sc_off = row * bpr + b;
            let d_s = f16_to_f32(u16::from_le_bytes([scales[sc_off * 2], scales[sc_off * 2 + 1]]));
            let vl_off = (row * bpr + b) * QK8_0;
            for l in 0..QK8_0 {
                let q = values[vl_off + l] as i8 as f32;
                for mrow in 0..m {
                    out[mrow * n + row] += (q * d_s) * input[mrow * k + col + l];
                }
            }
        }
    }
    out
}

/// Q4_0 CPU GEMM reference.
///
/// The SOA nibble layout produced by `make_q4_0_soa` is in the "lo-lo-hi-hi"
/// format expected by `shuffle_q40` in `sycl/prefill_gemm_quant.cpp`:
///   - bytes[0..7]  = pairs of LOW  nibbles from even-indexed weights
///   - bytes[8..15] = pairs of HIGH nibbles from  odd-indexed weights
///
/// The kernel applies shuffle_q40 to convert this to oneDNN's "lo-hi" format,
/// then oneDNN dequantizes in standard sequential order.  This reference must
/// apply the SAME shuffle before dequantizing to match.
pub fn cpu_q4_0_gemm_ref(
    scales_fp16: &[u8], qs: &[u8],
    input_bf16: &[u16], m: usize, n: usize, k: usize,
) -> Vec<f32> {
    let bpr = k / QK4_0;
    let input: Vec<f32> = input_bf16.iter().map(|&b| bf16_to_f32(b)).collect();
    let mut out = vec![0f32; m * n];
    for row in 0..n {
        for b in 0..bpr {
            let col = b * QK4_0;
            let sc_off = row * bpr + b;
            let d_s = f16_to_f32(u16::from_le_bytes([scales_fp16[sc_off * 2], scales_fp16[sc_off * 2 + 1]]));
            let qs_off = (row * bpr + b) * 16;
            // Apply shuffle_q40 (lo-lo-hi-hi -> lo-hi) on the 16-byte block,
            // exactly matching `shuffle_q40` in the kernel.
            let mut shuffled = [0u8; 16];
            for j in 0..8 {
                let a = qs[qs_off + 2 * j] & 0x0F;
                let b = qs[qs_off + 2 * j + 1] & 0x0F;
                shuffled[j] = a | (b << 4);
            }
            for j in 0..8 {
                let a = qs[qs_off + 2 * j] >> 4;
                let b = qs[qs_off + 2 * j + 1] >> 4;
                shuffled[8 + j] = a | (b << 4);
            }
            // Now dequantize the shuffled (lo-hi interleaved) block in standard
            // sequential order — this is what oneDNN does internally.
            for l in 0..QK4_0 {
                let byte = shuffled[l / 2];
                let nibble = if l % 2 == 0 { byte & 0x0F } else { byte >> 4 };
                let w = d_s * (nibble as f32 - 8.0);
                for mrow in 0..m {
                    out[mrow * n + row] += w * input[mrow * k + col + l];
                }
            }
        }
    }
    out
}

/// bf16 x bf16 CPU GEMM reference (for the predequanted path).
pub fn cpu_bf16_gemm_ref(
    weight_bf16: &[u16],
    input_bf16: &[u16],
    m: usize, n: usize, k: usize,
) -> Vec<f32> {
    let input: Vec<f32> = input_bf16.iter().map(|&b| bf16_to_f32(b)).collect();
    let weight: Vec<f32> = weight_bf16.iter().map(|&b| bf16_to_f32(b)).collect();
    let mut out = vec![0f32; m * n];
    for mrow in 0..m {
        for row in 0..n {
            let mut sum = 0f32;
            for col in 0..k {
                sum += input[mrow * k + col] * weight[row * k + col];
            }
            out[mrow * n + row] = sum;
        }
    }
    out
}

// ---------- Accuracy check (f32 comparison) ----------
pub fn accuracy_check_f32(
    name: &str, gpu_f32: &[f32], cpu: &[f32],
    rel_rms_thresh: f64, max_abs_thresh: f32,
) {
    let nan = gpu_f32.iter().filter(|v| v.is_nan()).count();
    assert_eq!(nan, 0, "[{name}] {nan} NaN values in GPU output");
    let mut max_rel = 0f32;
    let mut max_abs = 0f32;
    let mut sum_sq = 0f64;
    let mut ref_sq = 0f64;
    for i in 0..gpu_f32.len() {
        let diff = (gpu_f32[i] - cpu[i]).abs();
        if diff > max_abs { max_abs = diff; }
        let rel = diff / cpu[i].abs().max(1e-6);
        if rel > max_rel { max_rel = rel; }
        sum_sq += (diff as f64).powi(2);
        ref_sq += (cpu[i] as f64).powi(2);
    }
    let rel_rms = (sum_sq / (ref_sq + 1e-30)).sqrt();
    println!("  [{name}] max_abs={:.4e} max_rel={:.2e} rel_rms={:.3e}",
        max_abs, max_rel, rel_rms);
    assert!(rel_rms < rel_rms_thresh,
        "[{name}] rel_rms {rel_rms:.3e} exceeds {rel_rms_thresh:.3e}");
    assert!(max_abs < max_abs_thresh,
        "[{name}] max_abs {max_abs:.4e} exceeds {max_abs_thresh:.4e}");
}
