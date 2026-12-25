// Copyright (C) 2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0

//! Correctness ULT for the FLAT wide-m DPAS GEMV kernels added for DFlash2
//! real-MxN continuous batching:
//!   `laiath_esimd_dpas_ggemv_q4_k_m_fp16_lgrf`
//!     (source: `laiath/crates/laiath-kernels/sycl/esimd_dpas_ggemv_q4_k_m_lgrf.cpp`)
//!   `laiath_esimd_dpas_ggemv_q5_k_m_fp16_lgrf`
//!     (source: `laiath/crates/laiath-kernels/sycl/esimd_dpas_ggemv_q5_k_m_lgrf.cpp`)
//! plus the relaxed-`ncols` route for the pre-existing
//!   `laiath_esimd_dpas_ggemv_q6_k_m_fp16_lgrf` at the lm_head width
//!   (ncols=5120 > the old `ncols<=4096` dispatch bound).
//!
//! WHY: `utils.rs::quant_matvec_bf16in_kq_m` used to have a wide-m (m>15)
//! single-dispatch DPAS arm only for Q8_0/Q6_K, and only for `ncols<=4096`.
//! Everything else recursively split into <=15-row SOA sub-calls, each
//! RE-READING the whole weight matrix. On DFlash2 (Qwen3.8-27B-Q4_K_M) that
//! made co-batched verify (N>=2 sessions x 8 rows => m_total>=16) read the
//! 16.9 GB weight set twice, cancelling the batching win. These kernels close
//! the gap; this file is their correctness gate.
//!
//! TWO GATES (the same split the Q6_K/Q8_0 `_m` kernels are held to):
//!
//!   Gate 1 — SELF-CONSISTENCY, BIT-EXACT.
//!     The `_m` dispatch must be bit-identical to running the SAME kernel at
//!     m=1 sequentially, for every m in 1..=32. This is what actually proves
//!     the M_SUBS=2 arm (m in 17..=32) is correct: the second M_TILE sub-tile
//!     SHARES the per-super-block `w_tile` dequant rather than re-deriving it,
//!     and the padding rows (row>=m are clamped to row 0) must not leak into
//!     any real row's accumulator. Any lane-order/dequant/padding divergence
//!     shows up here as a nonzero bit diff. Idiom copied from
//!     `q8_0_dpas_ggemv_m_ult.rs`.
//!
//!   Gate 2 — PARITY vs the SOA reference at DFlash2 PRODUCTION shapes.
//!     NOT bit-exact and cannot be: the SOA `_m` kernel accumulates f32 x f32
//!     in f32, the DPAS kernel feeds fp16 operands to XMX with f32 accumulate.
//!     Same irreducible situation as the already-shipped Q6_K/Q8_0 DPAS
//!     kernels (see their headers and `dpas_vs_soa_accuracy_prod.rs`). The
//!     reference here is deliberately the EXACT path the dispatcher took
//!     before this change — `soa_ref_split()` reproduces
//!     `quant_matvec_bf16in_kq_m`'s balanced recursive split into <=15-row
//!     sub-calls — so the numbers printed are literally "what changed for the
//!     caller". Metrics: rel_l2, max_abs, cos, argmax-flip fraction.
//!
//! Shapes are DFlash2's real production GEMV shapes:
//!   Q4_K  nrows=17408  ncols=5120   (per-layer weight-heavy projection)
//!   Q5_K  nrows=5120   ncols=6144
//!   Q6_K  nrows=248320 ncols=5120   (lm_head — the relaxed-ncols case)
//! m spans the co-batch range: 16 (N=2) .. 32 (N=4), plus m=8 (N=1) to show
//! the pre-existing narrow path is untouched.
//!
//! Run:
//!   export PATH="/c/Program Files (x86)/Intel/oneAPI/compiler/latest/bin:\
//!     /c/Program Files (x86)/Intel/oneAPI/2026.1/bin:$PATH"
//!   cargo test --release -p laiath-kernels --features sycl \
//!     --test q4k_q5k_dpas_m_ult -- --nocapture --test-threads=1

#![cfg(feature = "sycl")]

use laiath_kernels::dequant::{
    laiath_esimd_dequant_matvec_q4_k_soa_bf16in_m, laiath_esimd_dequant_matvec_q5_k_soa_bf16in_m,
    laiath_esimd_dequant_matvec_q6_k_soa_bf16in_m, laiath_esimd_dpas_ggemv_q4_k_m_fp16_lgrf,
    laiath_esimd_dpas_ggemv_q5_k_m_fp16_lgrf, laiath_esimd_dpas_ggemv_q6_k_m_fp16_lgrf,
};
use laiath_kernels::gpu::GpuDevice;

const QK_K: usize = 256;

// ---------------------------------------------------------------------------
// fixtures
// ---------------------------------------------------------------------------

fn f32_to_f16(x: f32) -> u16 {
    half::f16::from_f32(x).to_bits()
}
fn f32_to_bf16(x: f32) -> u16 {
    half::bf16::from_f32(x).to_bits()
}

fn lcg(seed: &mut u64) -> u64 {
    *seed = seed
        .wrapping_mul(2862933555777941757)
        .wrapping_add(3037000493);
    *seed
}
fn urand(seed: &mut u64) -> f32 {
    ((lcg(seed) >> 32) as u32 as f32) / (u32::MAX as f32)
}

/// Q4_K SOA planes for `[nrows, ncols]`, matching `weights.rs::split_q4k_to_soa`:
///   d fp16[nblk], dmin fp16[nblk], scales u8[nblk*12], qs u8[nblk*128].
fn make_q4k_soa(nrows: usize, ncols: usize, seed_base: u64) -> (Vec<u8>, Vec<u8>, Vec<u8>, Vec<u8>) {
    let nblk = nrows * (ncols / QK_K);
    let mut d = Vec::with_capacity(nblk * 2);
    let mut dmin = Vec::with_capacity(nblk * 2);
    let mut sc = Vec::with_capacity(nblk * 12);
    let mut qs = Vec::with_capacity(nblk * 128);
    let mut s = seed_base;
    for _ in 0..nblk {
        // Random bytes exercise every branch of the 6-bit sub-scale unpack.
        for _ in 0..12 {
            sc.push((lcg(&mut s) >> 24) as u8);
        }
        for _ in 0..128 {
            qs.push((lcg(&mut s) >> 24) as u8);
        }
        let dv = 0.001_f32 + urand(&mut s) * 0.002;
        let dmv = 0.0005_f32 + urand(&mut s) * 0.001;
        d.extend_from_slice(&f32_to_f16(dv).to_le_bytes());
        dmin.extend_from_slice(&f32_to_f16(dmv).to_le_bytes());
    }
    (d, dmin, sc, qs)
}

/// Q5_K SOA planes (adds the 32-byte 5th-bit plane), per `split_q5k_to_soa`.
fn make_q5k_soa(
    nrows: usize,
    ncols: usize,
    seed_base: u64,
) -> (Vec<u8>, Vec<u8>, Vec<u8>, Vec<u8>, Vec<u8>) {
    let nblk = nrows * (ncols / QK_K);
    let mut d = Vec::with_capacity(nblk * 2);
    let mut dmin = Vec::with_capacity(nblk * 2);
    let mut sc = Vec::with_capacity(nblk * 12);
    let mut qh = Vec::with_capacity(nblk * 32);
    let mut qs = Vec::with_capacity(nblk * 128);
    let mut s = seed_base;
    for _ in 0..nblk {
        for _ in 0..12 {
            sc.push((lcg(&mut s) >> 24) as u8);
        }
        for _ in 0..32 {
            qh.push((lcg(&mut s) >> 24) as u8);
        }
        for _ in 0..128 {
            qs.push((lcg(&mut s) >> 24) as u8);
        }
        let dv = 0.001_f32 + urand(&mut s) * 0.002;
        let dmv = 0.0005_f32 + urand(&mut s) * 0.001;
        d.extend_from_slice(&f32_to_f16(dv).to_le_bytes());
        dmin.extend_from_slice(&f32_to_f16(dmv).to_le_bytes());
    }
    (d, dmin, sc, qh, qs)
}

/// Q6_K SOA planes, per `split_q6k_to_soa`:
///   ql u8[nblk*128], qh u8[nblk*64], scales i8[nblk*16], d fp16[nblk].
fn make_q6k_soa(nrows: usize, ncols: usize, seed_base: u64) -> (Vec<u8>, Vec<u8>, Vec<u8>, Vec<u8>) {
    let nblk = nrows * (ncols / QK_K);
    let mut ql = Vec::with_capacity(nblk * 128);
    let mut qh = Vec::with_capacity(nblk * 64);
    let mut sc = Vec::with_capacity(nblk * 16);
    let mut d = Vec::with_capacity(nblk * 2);
    let mut s = seed_base;
    for _ in 0..nblk {
        for _ in 0..128 {
            ql.push((lcg(&mut s) >> 24) as u8);
        }
        for _ in 0..64 {
            qh.push((lcg(&mut s) >> 24) as u8);
        }
        // int8 sub-block scales, kept in a plausible ggml range.
        for _ in 0..16 {
            sc.push((((lcg(&mut s) >> 24) as u8) % 127) as i8 as u8);
        }
        let dv = 0.0008_f32 + urand(&mut s) * 0.002;
        d.extend_from_slice(&f32_to_f16(dv).to_le_bytes());
    }
    (ql, qh, sc, d)
}

/// Zero-mean bf16 activations `[m, ncols]`. Zero-mean matters: a DC-heavy
/// activation would let the weight's DC component dominate the dot product and
/// UNDERSTATE the fp16-operand relative error (same caveat the production
/// accuracy harness documents).
fn make_acts(m: usize, ncols: usize, seed_base: u64) -> Vec<u16> {
    let mut v = Vec::with_capacity(m * ncols);
    let mut s = seed_base;
    for _ in 0..(m * ncols) {
        // Sum of two uniforms -> roughly bell-shaped, exactly zero-mean.
        let x = (urand(&mut s) - 0.5) + (urand(&mut s) - 0.5);
        v.push(f32_to_bf16(x * 1.7));
    }
    v
}

// ---------------------------------------------------------------------------
// metrics
// ---------------------------------------------------------------------------

#[derive(Default)]
struct Acc {
    n: usize,
    se: f64,
    sr: f64,
    dot: f64,
    na: f64,
    nb: f64,
    max_abs: f64,
    flips: usize,
    rows: usize,
}

impl Acc {
    fn add_row(&mut self, r: &[f32], c: &[f32]) {
        let (mut ai, mut av) = (0usize, f32::NEG_INFINITY);
        let (mut bi, mut bv) = (0usize, f32::NEG_INFINITY);
        for i in 0..r.len() {
            let (x, y) = (r[i] as f64, c[i] as f64);
            let e = y - x;
            self.se += e * e;
            self.sr += x * x;
            self.dot += x * y;
            self.na += x * x;
            self.nb += y * y;
            if e.abs() > self.max_abs {
                self.max_abs = e.abs();
            }
            self.n += 1;
            if r[i] > av {
                av = r[i];
                ai = i;
            }
            if c[i] > bv {
                bv = c[i];
                bi = i;
            }
        }
        self.rows += 1;
        if ai != bi {
            self.flips += 1;
        }
    }
    fn rel_l2(&self) -> f64 {
        (self.se / self.sr.max(1e-300)).sqrt()
    }
    fn cos(&self) -> f64 {
        self.dot / (self.na.sqrt() * self.nb.sqrt()).max(1e-300)
    }
    fn line(&self, label: &str) -> String {
        format!(
            "{label}: rel_l2={:.3e} max_abs={:.3e} cos={:.9} argmax_flip={}/{}",
            self.rel_l2(),
            self.max_abs,
            self.cos(),
            self.flips,
            self.rows
        )
    }
}

// ---------------------------------------------------------------------------
// SOA reference: reproduces utils.rs `quant_matvec_bf16in_kq_m`'s pre-change
// balanced recursive split into <=15-row sub-calls.
// ---------------------------------------------------------------------------

// `which` is the ggml dtype id used everywhere else in the engine:
//   12 = Q4_K (planes d, dmin, scales, qs)
//   13 = Q5_K (planes d, dmin, scales, qh, qs)
//   14 = Q6_K (planes ql, qh, scales, d — note the DIFFERENT plane order,
//        which is the FFI order of the Q6_K kernels)

/// Device-side plane pointers, uploaded once per shape.
struct DevPlanes {
    bufs: Vec<laiath_kernels::gpu::DeviceBuffer<u8>>,
}

impl DevPlanes {
    fn upload(gpu: &GpuDevice, planes: &[&[u8]]) -> Self {
        let bufs = planes
            .iter()
            .map(|p| {
                let b = gpu.alloc::<u8>(p.len()).unwrap();
                b.copy_from_host(p).unwrap();
                b
            })
            .collect();
        Self { bufs }
    }
    fn p(&self, i: usize) -> *const u8 {
        self.bufs[i].as_ptr()
    }
}

/// One SOA `_m` dispatch (m must be <= 15, the kernels' hard cap).
#[allow(clippy::too_many_arguments)]
unsafe fn soa_call(
    which: u32,
    pl: &DevPlanes,
    input: *const u16,
    output: *mut f32,
    nrows: i32,
    ncols: i32,
    m: i32,
) -> i32 {
    unsafe {
        match which {
            12 => laiath_esimd_dequant_matvec_q4_k_soa_bf16in_m(
                pl.p(0),
                pl.p(1),
                pl.p(2),
                pl.p(3),
                input,
                output,
                nrows,
                ncols,
                m,
            ),
            13 => laiath_esimd_dequant_matvec_q5_k_soa_bf16in_m(
                pl.p(0),
                pl.p(1),
                pl.p(2),
                pl.p(3),
                pl.p(4),
                input,
                output,
                nrows,
                ncols,
                m,
            ),
            _ => laiath_esimd_dequant_matvec_q6_k_soa_bf16in_m(
                pl.p(0),
                pl.p(1),
                pl.p(2),
                pl.p(3),
                input,
                output,
                nrows,
                ncols,
                m,
            ),
        }
    }
}

/// Byte-for-byte the pre-change dispatch: balanced recursive halving until
/// m<=15, one SOA dispatch per leaf. Each leaf re-reads the entire weight
/// matrix — that re-read is exactly the cost this whole change removes.
/// Returns the number of leaf dispatches (= weight re-reads).
#[allow(clippy::too_many_arguments)]
unsafe fn soa_ref_split(
    which: u32,
    pl: &DevPlanes,
    input: *const u16,
    output: *mut f32,
    nrows: i32,
    ncols: i32,
    m: i32,
) -> (i32, usize) {
    if m <= 15 {
        return (unsafe { soa_call(which, pl, input, output, nrows, ncols, m) }, 1);
    }
    let half = m / 2;
    let row_in = ncols as usize * 2;
    let row_out = nrows as usize * 4;
    let (rc1, n1) = unsafe { soa_ref_split(which, pl, input, output, nrows, ncols, half) };
    if rc1 != 0 {
        return (rc1, n1);
    }
    let (rc2, n2) = unsafe {
        soa_ref_split(
            which,
            pl,
            (input as *const u8).add(half as usize * row_in) as *const u16,
            (output as *mut u8).add(half as usize * row_out) as *mut f32,
            nrows,
            ncols,
            m - half,
        )
    };
    (rc2, n1 + n2)
}

/// One flat wide-m DPAS dispatch.
#[allow(clippy::too_many_arguments)]
unsafe fn dpas_call(
    which: u32,
    pl: &DevPlanes,
    input: *const u16,
    output: *mut f32,
    nrows: i32,
    ncols: i32,
    m: i32,
) -> i32 {
    unsafe {
        match which {
            12 => laiath_esimd_dpas_ggemv_q4_k_m_fp16_lgrf(
                pl.p(0),
                pl.p(1),
                pl.p(2),
                pl.p(3),
                input,
                output,
                nrows,
                ncols,
                m,
            ),
            13 => laiath_esimd_dpas_ggemv_q5_k_m_fp16_lgrf(
                pl.p(0),
                pl.p(1),
                pl.p(2),
                pl.p(3),
                pl.p(4),
                input,
                output,
                nrows,
                ncols,
                m,
            ),
            // Q6_K FFI order is (ql, qh, scales, d).
            _ => laiath_esimd_dpas_ggemv_q6_k_m_fp16_lgrf(
                pl.p(0),
                pl.p(1),
                pl.p(2),
                pl.p(3),
                input,
                output,
                nrows,
                ncols,
                m,
            ),
        }
    }
}

// ===========================================================================
// Gate 1 — bit-identity of the `_m` dispatch vs m=1 sequential, m in 1..=32.
// ===========================================================================

fn bit_identity_sweep(gpu: &GpuDevice, which: u32, pl: &DevPlanes, nrows: usize, ncols: usize) {
    let label = match which {
        12 => "Q4_K",
        13 => "Q5_K",
        _ => "Q6_K",
    };
    let d_in = gpu.alloc::<u16>(32 * ncols).unwrap();
    let d_out_m = gpu.alloc::<f32>(32 * nrows).unwrap();
    let d_out_1 = gpu.alloc::<f32>(nrows).unwrap();

    for m in 1usize..=32 {
        let input = make_acts(m, ncols, 0x5EED ^ (m as u64) << 8 ^ ncols as u64);
        d_in.copy_from_host(&input).unwrap();
        let rc = unsafe {
            dpas_call(
                which,
                pl,
                d_in.as_ptr(),
                d_out_m.as_mut_ptr(),
                nrows as i32,
                ncols as i32,
                m as i32,
            )
        };
        assert_eq!(rc, 0, "{label} DPAS _m rc at m={m}");
        let mut out_m = vec![0f32; m * nrows];
        d_out_m.copy_to_host(&mut out_m[..]).unwrap();

        for mi in 0..m {
            let row = &input[mi * ncols..(mi + 1) * ncols];
            d_in.copy_from_host(row).unwrap();
            let rc = unsafe {
                dpas_call(
                    which,
                    pl,
                    d_in.as_ptr(),
                    d_out_1.as_mut_ptr(),
                    nrows as i32,
                    ncols as i32,
                    1,
                )
            };
            assert_eq!(rc, 0, "{label} DPAS m=1 rc");
            let mut out1 = vec![0f32; nrows];
            d_out_1.copy_to_host(&mut out1).unwrap();

            let mut mism = 0usize;
            let mut worst = 0f32;
            for n in 0..nrows {
                let a = out_m[mi * nrows + n];
                let b = out1[n];
                if a.to_bits() != b.to_bits() {
                    mism += 1;
                    worst = worst.max((a - b).abs());
                }
            }
            assert_eq!(
                mism, 0,
                "{label} nrows={nrows} ncols={ncols} m={m} row {mi}: {mism} bit-mismatches \
                 vs m=1 sequential (worst abs {worst:.3e}) — the _m dispatch is NOT \
                 bit-identical to m=1 sequential"
            );
        }
        // Restore the full-m input for the next iteration's buffer state.
    }
    println!("  [{label} nrows={nrows} ncols={ncols}] m=1..32 bit-identical to m=1 sequential");
}

#[laiath_test_macros::laiath_test(
    wl="ALL", suite="Nightly", tier="T2", status="active", needs_gpu="inference",
    model="model-agnostic", feature="M3-batching", exe="none", api="none",
    judgment="deterministic-assert",
)]
#[test]
fn correctness_q4k_q5k_dpas_m_bit_identity() {
    let gpu = GpuDevice::init().expect("GPU init");
    println!("device: {}", gpu.device_name());

    // nrows must be % N_TILE(8); ncols must be % QK_K(256). Two widths so the
    // blk-loop trip count differs (2 and 8 super-blocks).
    for &(nrows, ncols) in &[(64usize, 512usize), (1024usize, 2048usize)] {
        let (d, dmin, sc, qs) = make_q4k_soa(nrows, ncols, 0xC0FFEE ^ ncols as u64);
        let pl = DevPlanes::upload(&gpu, &[&d, &dmin, &sc, &qs]);
        bit_identity_sweep(&gpu, 12, &pl, nrows, ncols);

        let (d, dmin, sc, qh, qs) = make_q5k_soa(nrows, ncols, 0xBEEF ^ ncols as u64);
        let pl = DevPlanes::upload(&gpu, &[&d, &dmin, &sc, &qh, &qs]);
        bit_identity_sweep(&gpu, 13, &pl, nrows, ncols);
    }
}

// ===========================================================================
// Gate 2 — parity vs the pre-change <=15-row SOA split, at DFlash2's real
// production shapes and the real co-batch m range.
// ===========================================================================

/// rel_l2 acceptance bound for DPAS-fp16 vs SOA-f32. fp16 operands carry a
/// 10-bit mantissa (eps 4.9e-4); over a K-length cancelling dot product the
/// resulting relative L2 error lands ~1e-3. 5e-3 is a ~5x headroom band that
/// still fails loudly on a real bug (a dequant/index error moves rel_l2 to
/// O(1), never to 6e-3).
const REL_L2_MAX: f64 = 5e-3;

#[allow(clippy::too_many_arguments)]
fn parity_at_shape(
    gpu: &GpuDevice,
    which: u32,
    label: &str,
    pl: &DevPlanes,
    nrows: usize,
    ncols: usize,
    m_list: &[usize],
) {
    let m_max = *m_list.iter().max().unwrap();
    let d_in = gpu.alloc::<u16>(m_max * ncols).unwrap();
    let d_soa = gpu.alloc::<f32>(m_max * nrows).unwrap();
    let d_dpas = gpu.alloc::<f32>(m_max * nrows).unwrap();

    for &m in m_list {
        let input = make_acts(m, ncols, 0xA11CE ^ (m as u64) << 16 ^ ncols as u64);
        d_in.copy_from_host(&input).unwrap();

        let (rc, leaves) = unsafe {
            soa_ref_split(
                which,
                pl,
                d_in.as_ptr(),
                d_soa.as_mut_ptr(),
                nrows as i32,
                ncols as i32,
                m as i32,
            )
        };
        assert_eq!(rc, 0, "{label} SOA split rc at m={m}");
        let mut soa = vec![0f32; m * nrows];
        d_soa.copy_to_host(&mut soa).unwrap();

        let rc = unsafe {
            dpas_call(
                which,
                pl,
                d_in.as_ptr(),
                d_dpas.as_mut_ptr(),
                nrows as i32,
                ncols as i32,
                m as i32,
            )
        };
        assert_eq!(rc, 0, "{label} wide-m DPAS rc at m={m}");
        let mut dpas = vec![0f32; m * nrows];
        d_dpas.copy_to_host(&mut dpas).unwrap();

        let mut acc = Acc::default();
        for j in 0..m {
            acc.add_row(&soa[j * nrows..(j + 1) * nrows], &dpas[j * nrows..(j + 1) * nrows]);
        }
        println!(
            "  {}",
            acc.line(&format!(
                "{label} nrows={nrows} ncols={ncols} m={m:<2} \
                 (SOA leaves={leaves} weight-reads vs DPAS 1)"
            ))
        );
        assert!(
            acc.rel_l2() < REL_L2_MAX,
            "{label} m={m}: rel_l2 {:.3e} exceeds {REL_L2_MAX:.1e}",
            acc.rel_l2()
        );
        assert!(acc.rel_l2().is_finite(), "{label} m={m}: non-finite rel_l2");
    }
}

#[laiath_test_macros::laiath_test(
    wl="ALL", suite="Nightly", tier="T2", status="active", needs_gpu="inference",
    model="model-agnostic", feature="M3-batching", exe="none", api="none",
    judgment="deterministic-assert",
)]
#[test]
fn correctness_q4k_q5k_dpas_m_prod_shape_parity() {
    let gpu = GpuDevice::init().expect("GPU init");
    println!("device: {}", gpu.device_name());
    // m=8 = N=1 (unchanged narrow path, printed as the baseline error level);
    // m=16 = N=2; m=24 = N=3; m=32 = N=4.
    let m_list = [8usize, 16, 24, 32];

    // --- Q4_K per-layer projection: nrows=17408 ncols=5120 (~50 MiB) --------
    {
        let (nrows, ncols) = (17408usize, 5120usize);
        let (d, dmin, sc, qs) = make_q4k_soa(nrows, ncols, 0x4444);
        let pl = DevPlanes::upload(&gpu, &[&d, &dmin, &sc, &qs]);
        parity_at_shape(&gpu, 12, "Q4_K", &pl, nrows, ncols, &m_list);
    }
    // --- Q5_K projection: nrows=5120 ncols=6144 (~21 MiB) ------------------
    {
        let (nrows, ncols) = (5120usize, 6144usize);
        let (d, dmin, sc, qh, qs) = make_q5k_soa(nrows, ncols, 0x5555);
        let pl = DevPlanes::upload(&gpu, &[&d, &dmin, &sc, &qh, &qs]);
        parity_at_shape(&gpu, 13, "Q5_K", &pl, nrows, ncols, &m_list);
    }
}

/// The relaxed-`ncols` case in isolation: the Q6_K lm_head is ncols=5120,
/// which the old `ncols<=4096` dispatch bound excluded even though Q6_K
/// already had a wide-m DPAS kernel. The kernel itself only ever required
/// `ncols % 256 == 0`; this proves it at the real lm_head shape.
/// Separate test because the synthetic Q6_K weight for nrows=248320 is ~1 GiB
/// of host + device memory.
#[laiath_test_macros::laiath_test(
    wl="ALL", suite="Nightly", tier="T2", status="active", needs_gpu="inference",
    model="model-agnostic", feature="M3-batching", exe="none", api="none",
    judgment="deterministic-assert",
)]
#[test]
fn correctness_q6k_lm_head_relaxed_ncols_5120() {
    let gpu = GpuDevice::init().expect("GPU init");
    println!("device: {}", gpu.device_name());

    // First: the kernel accepts ncols=5120 at all, and is self-consistent,
    // on a cheap nrows so the bit-identity sweep is affordable.
    {
        let (nrows, ncols) = (1024usize, 5120usize);
        let (ql, qh, sc, d) = make_q6k_soa(nrows, ncols, 0x6161);
        let pl = DevPlanes::upload(&gpu, &[&ql, &qh, &sc, &d]);
        bit_identity_sweep(&gpu, 14, &pl, nrows, ncols);
    }

    // Then: the real lm_head shape, parity vs the <=15-row SOA split.
    let (nrows, ncols) = (248320usize, 5120usize);
    let (ql, qh, sc, d) = make_q6k_soa(nrows, ncols, 0x6666);
    let pl = DevPlanes::upload(&gpu, &[&ql, &qh, &sc, &d]);
    parity_at_shape(&gpu, 14, "Q6_K lm_head", &pl, nrows, ncols, &[8usize, 16, 32]);
}

#[cfg(test)]
mod __laiath_dump {
    laiath_test_meta::dump_meta_test!();
}
